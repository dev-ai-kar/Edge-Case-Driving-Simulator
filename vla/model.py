"""SimpleVLA in Keras, its training loop, and export to the simulator's in-browser format.

The architecture is the simulator's v1 SimpleVLA (simulation/js/inference.js, _forwardV1), unchanged:

    image 64x64x3 --conv3x3/2 (16) --conv3x3/2 (32) --conv3x3/2 (64) --global average pool--> 64   (vision)
    instruction id --embedding--> 32                                                            (language)
    concat 96 --dense 64, ReLU--> --dense 4--> one logit per key: forward, backward, left, right (action)

About 30K parameters. Independent sigmoids (not a softmax), because keys combine (forward + left).
PyTorch-style padding: the browser pads one pixel on every side before each stride-2 convolution. Keras
`padding="same"` pads only the bottom/right for stride 2, which would shift every feature map, so the model uses
an explicit ZeroPadding2D(1) and a "valid" convolution instead. tests/test_vla_export.py checks that the exported
model.json gives the same outputs in the browser code as in Keras.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .data import Frames

KEYS = ["forward", "backward", "left", "right"]
# Same defaults as the simulator (main.js window.inferenceThresholds), used by inference.js to turn
# probabilities into keys
THRESHOLDS = {"fwd": 0.50, "leftMin": 0.40, "rightMin": 0.35, "turnDiff": 0.10}


def build_simple_vla(num_intents: int, lang_dim: int = 32, name: str = "simple_vla") -> keras.Model:
    image = keras.Input((64, 64, 3), name="image")
    intent = keras.Input((), dtype="int32", name="intent")
    x = image
    for i, ch in enumerate([16, 32, 64], start=1):
        x = layers.ZeroPadding2D(1, name=f"pad{i}")(x)
        x = layers.Conv2D(ch, 3, strides=2, activation="relu", name=f"conv{i}")(x)
    vision = layers.GlobalAveragePooling2D(name="pool")(x)
    lang = layers.Embedding(num_intents, lang_dim, name="lang_embedding")(intent)
    h = layers.Concatenate(name="fuse")([vision, lang])
    h = layers.Dense(64, activation="relu", name="fc1")(h)
    logits = layers.Dense(4, name="fc2")(h)
    return keras.Model([image, intent], logits, name=name)


def pos_weights(keys: np.ndarray, cap: float = 10.0) -> np.ndarray:
    """Up-weight rare keys: weight = negatives / positives, capped (the proposal's "capped at 10")."""
    pos = keys.sum(0)
    neg = len(keys) - pos
    return np.clip(np.where(pos > 0, neg / np.maximum(pos, 1), 1.0), 1.0, cap).astype(np.float32)


def weighted_bce(pw: np.ndarray):
    pw = tf.constant(pw)

    def loss(y, z):
        y = tf.cast(y, z.dtype)
        # numerically stable BCE with logits, positives scaled by pw
        return tf.reduce_mean(pw * y * tf.nn.softplus(-z) + (1 - y) * tf.nn.softplus(z))
    return loss


def make_dataset(frames: Frames, batch: int, train: bool, flip: bool, seed: int = 0) -> tf.data.Dataset:
    """tf.data pipeline: images to [0, 1]; for training, +-20% brightness and contrast jitter, slight noise and
    (Curved Track only) left-right mirroring with the left/right keys swapped. A mirrored fork would contradict
    its instruction, so the fork is never flipped."""
    ds = tf.data.Dataset.from_tensor_slices(((frames.images, frames.intent), frames.soft))
    if train:
        ds = ds.shuffle(len(frames), seed=seed, reshuffle_each_iteration=True)

    def prep(inp, y):
        img, intent = inp
        img = tf.image.convert_image_dtype(img, tf.float32)
        if train:
            img = img * tf.random.uniform([], 0.8, 1.2)                                 # brightness
            mean = tf.reduce_mean(img)
            img = (img - mean) * tf.random.uniform([], 0.8, 1.2) + mean                 # contrast
            img = img + tf.random.normal(tf.shape(img), stddev=0.02)                    # noise
            if flip:
                do = tf.random.uniform([]) < 0.5
                img = tf.cond(do, lambda: tf.image.flip_left_right(img), lambda: img)
                y = tf.cond(do, lambda: tf.gather(y, [0, 1, 3, 2]), lambda: y)
            img = tf.clip_by_value(img, 0.0, 1.0)
        return (img, intent), y
    return ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)


def train(model: keras.Model, tr: Frames, va: Frames, *, epochs: int = 40, batch: int = 128, lr: float = 1e-3,
          flip: bool = False, patience: int = 8, min_epochs: int = 10, seed: int = 691, verbose: int = 0) -> dict:
    """Adam with cosine decay, weighted BCE, early stopping on validation loss (best weights restored). Early
    stopping only starts after `min_epochs`, so no recipe is judged on a barely trained network."""
    keras.utils.set_random_seed(seed)
    steps = int(np.ceil(len(tr) / batch)) * epochs
    opt = keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(lr, steps))
    model.compile(opt, loss=weighted_bce(pos_weights(tr.keys)),
                  metrics=[keras.metrics.BinaryAccuracy(threshold=0.0, name="key_acc")])
    t0 = time.time()
    hist = model.fit(make_dataset(tr, batch, True, flip, seed), validation_data=make_dataset(va, 512, False, False),
                     epochs=epochs, verbose=verbose,
                     callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=patience, restore_best_weights=True,
                                                              start_from_epoch=min_epochs)])
    h = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    h["seconds"] = time.time() - t0
    h["best_epoch"] = int(np.argmin(h["val_loss"])) + 1
    return h


def predict_probs(model: keras.Model, frames: Frames, batch: int = 1024) -> np.ndarray:
    logits = model.predict((frames.images.astype(np.float32) / 255.0, frames.intent), batch_size=batch, verbose=0)
    return 1 / (1 + np.exp(-np.clip(logits, -60, 60)))


def decide(probs: np.ndarray, t: dict = THRESHOLDS) -> np.ndarray:
    """Keys the simulator would press for these probabilities (inference.js _predictLocal + main.js default):
    forward if p > 0.5; left/right only if confident AND clearly above the other side; forward when nothing."""
    p = np.asarray(probs)
    fwd = p[:, 0] > t["fwd"]
    back = p[:, 1] > 0.5
    left = (p[:, 2] > t["leftMin"]) & (p[:, 2] > p[:, 3] + t["turnDiff"])
    right = ~left & (p[:, 3] > t["rightMin"]) & (p[:, 3] > p[:, 2] + t["turnDiff"])
    fwd = fwd | (~back & ~left & ~right)
    return np.stack([fwd, back, left, right], 1).astype(np.float32)


def steer_class(keys: np.ndarray) -> np.ndarray:
    """0 = straight, 1 = left, 2 = right (left wins if both, which never happens in the data)."""
    k = np.asarray(keys)
    return np.where(k[:, 2] > 0.5, 1, np.where(k[:, 3] > 0.5, 2, 0))


def export_js(model: keras.Model, path: Path, intents: list[str], extra: dict | None = None) -> dict:
    """Write the simulator's model.json ("simple_vla_js"): PyTorch weight layout, flattened row-major.
    conv kernels: Keras (kh, kw, in, out) -> [out][in][kh][kw]; dense: Keras (in, out) -> [out][in]."""
    w = {}
    for i in (1, 2, 3):
        k, b = model.get_layer(f"conv{i}").get_weights()
        w[f"conv{i}_weight"] = np.transpose(k, (3, 2, 0, 1)).ravel().tolist()
        w[f"conv{i}_bias"] = b.tolist()
    w["lang_embedding"] = model.get_layer("lang_embedding").get_weights()[0].ravel().tolist()
    for name in ("fc1", "fc2"):
        k, b = model.get_layer(name).get_weights()
        w[f"{name}_weight"] = k.T.ravel().tolist()
        w[f"{name}_bias"] = b.tolist()
    lang_dim = model.get_layer("lang_embedding").output_dim
    doc = {"format": "simple_vla_js", "num_intents": len(intents), "lang_dim": int(lang_dim),
           "intent_texts": intents, "num_params": int(model.count_params()), "weights": w, **(extra or {})}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return doc


def grad_cam(model: keras.Model, image: np.ndarray, intent: int, key: int, layer: str = "conv2") -> np.ndarray:
    """Grad-CAM (Selvaraju et al. 2017) for one key's logit: which parts of the frame push that key up.
    Returns a [64, 64] map in [0, 1]. conv2 (16x16) is used by default; conv3 is only 8x8."""
    sub = keras.Model(model.inputs, [model.get_layer(layer).output, model.output])
    x = tf.convert_to_tensor(image[None].astype(np.float32) / 255.0)
    with tf.GradientTape() as tape:
        fmap, logits = sub([x, tf.constant([intent], dtype=tf.int32)])
        target = logits[:, key]
    g = tape.gradient(target, fmap)[0]
    cam = tf.nn.relu(tf.reduce_sum(fmap[0] * tf.reduce_mean(g, axis=(0, 1)), axis=-1)).numpy()
    cam = tf.image.resize(cam[..., None], (64, 64), method="bilinear").numpy()[..., 0]
    return cam / (cam.max() + 1e-8)
