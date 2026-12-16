"""Load driving recordings into NumPy arrays and split them by episode.

Every source uses the simulator's own recording format (simulation/js/datacollector.js): a JSON file with
`metadata` and `samples`, one sample per frame with a 64x64 base64 PNG, the language instruction and the four
0/1 arrow keys (forward, backward, left, right).

Sources
  fork_human   884 human frames on Fork Road, bundled with the upstream simulator (an older version of the map)
  track_human  16,502 human frames on Curved Track, bundled with the upstream simulator
  fork_clean / fork_dart / track_clean / track_dart
               frames we recorded in the current simulator with a scripted expert (vla/harness), without and
               with DART-style steering noise (the label is always the expert's intended key)
"""
from __future__ import annotations

import base64
import gzip
import io
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RECORDINGS = HERE / "recordings"
CACHE = HERE / ".cache"
UPSTREAM = "https://raw.githubusercontent.com/dev-ai-kar/vla-driving-simulation/74da9d7"

SOURCES = {
    "fork_human": f"{UPSTREAM}/merged_dataset.json",
    "track_human": f"{UPSTREAM}/train_balanced.json",
    "fork_clean": RECORDINGS / "fork_expert_clean.json.gz",
    "fork_dart": RECORDINGS / "fork_expert_dart.json.gz",
    "track_clean": RECORDINGS / "track_expert_clean.json.gz",
    "track_dart": RECORDINGS / "track_expert_dart.json.gz",
}
KEYS = ["forward", "backward", "left", "right"]
# One instruction vocabulary per map. Fork uses the current simulator's dropdown order (main.js):
# 0 = "Always take left", 1 = "Always take right". The bundled fork file numbers them the other way round
# (its metadata says 0 = right), so instructions are mapped from their text, never from the stored id.
INTENTS = {"fork": ["Always take left", "Always take right"], "track": ["Drive"]}


@dataclass
class Frames:
    """A set of frames with labels. All arrays have the same first dimension."""
    images: np.ndarray      # uint8 [N, 64, 64, 3]
    keys: np.ndarray        # float32 [N, 4] in KEYS order
    intent: np.ndarray      # int32 [N]
    episode: np.ndarray     # str [N], unique per recorded run
    source: np.ndarray      # str [N]
    perturbed: np.ndarray   # uint8 [N], 1 while DART noise was steering the car (expert recordings only)
    xz: np.ndarray          # float32 [N, 2] car position (expert recordings only, NaN otherwise)
    soft: np.ndarray        # float32 [N, 4] training targets: keys averaged over 5 neighbouring frames (expert only)

    def __len__(self) -> int:
        return len(self.keys)

    def subset(self, mask) -> "Frames":
        return Frames(*(getattr(self, f)[mask] for f in self.__dataclass_fields__))

    @staticmethod
    def concat(parts: list["Frames"]) -> "Frames":
        return Frames(*(np.concatenate([getattr(p, f) for p in parts]) for f in Frames.__dataclass_fields__))


def read_json(src) -> dict:
    """Read a recording from a local path (.json or .json.gz) or a URL (cached under vla/.cache)."""
    if isinstance(src, str) and src.startswith("http"):
        CACHE.mkdir(exist_ok=True)
        local = CACHE / src.rsplit("/", 1)[-1]
        if not local.exists():
            print(f"downloading {src}")
            urllib.request.urlretrieve(src, local)
        src = local
    src = Path(src)
    opener = gzip.open if src.suffix == ".gz" else open
    with opener(src, "rt", encoding="utf-8") as f:
        return json.load(f)


def _decode(data_url: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1]))).convert("RGB"))


def _intent(map_name: str, text: str) -> int:
    if map_name == "track":
        return 0
    t = text.lower()
    if "left" in t:
        return 0
    if "right" in t:
        return 1
    raise ValueError(f"fork sample with unknown instruction text {text!r}")


def _time_blocks(ts: np.ndarray, speed: np.ndarray, name: str, block_ms: float = 8000.0) -> np.ndarray:
    """Human recordings carry no episode id, and the simulator's clock keeps running when the car is reset, so
    runs cannot be recovered exactly. Frames (already sorted by time) are cut into blocks instead: a new block
    starts after a pause of more than 1 s, a sudden speed drop (a reset), or 8 s of driving. Near-duplicate
    neighbouring frames then stay in the same block, which is what the episode split needs."""
    ep = np.zeros(len(ts), dtype=int)
    start = ts[0] if len(ts) else 0
    for i in range(1, len(ts)):
        new = ts[i] - ts[i - 1] > 1000 or speed[i] - speed[i - 1] < -0.25 or ts[i] - start > block_ms
        if new:
            start = ts[i]
        ep[i] = ep[i - 1] + int(new)
    return np.array([f"{name}-{e}" for e in ep])


def load_source(name: str, dedupe: bool = True) -> Frames:
    """Load one named source as Frames. dedupe=False keeps the bundled file as it is (only for the split test)."""
    map_name = name.split("_")[0]
    rec = read_json(SOURCES[name])
    s = rec["samples"]
    if "episode" not in s[0] and dedupe:
        # Human files: train_balanced.json repeats frames (16,502 rows, 10,109 distinct images; one image appears
        # 45 times) to balance turning keys. Exact copies are dropped (the loss weights rare keys instead),
        # otherwise copies of a test frame would also sit in training. Then frames are put back in time order.
        seen, uniq = set(), []
        for x in s:
            if x["image"] not in seen:
                seen.add(x["image"])
                uniq.append(x)
        s = sorted(uniq, key=lambda x: x["timestamp"])
    n = len(s)
    images = np.stack([_decode(x["image"]) for x in s]).astype(np.uint8)
    keys = np.array([[x["actions"][k] for k in KEYS] for x in s], dtype=np.float32)
    intent = np.array([_intent(map_name, x["language_text"]) for x in s], dtype=np.int32)
    if "episode" in s[0]:
        episode = np.array([x["episode"] for x in s])
    else:
        episode = _time_blocks(np.array([x["timestamp"] for x in s], dtype=float),
                               np.array([x.get("speed", 0) for x in s], dtype=float), name)
    perturbed = np.array([x.get("perturbed", 0) for x in s], dtype=np.uint8)
    xz = np.array([[x.get("x", np.nan), x.get("z", np.nan)] for x in s], dtype=np.float32)
    soft = smooth_keys(keys, episode) if "episode" in s[0] else keys.copy()
    return Frames(images, keys, intent, episode, np.array([name] * n), perturbed, xz, soft)


def smooth_keys(keys: np.ndarray, episode: np.ndarray, width: int = 5) -> np.ndarray:
    """Moving average of the keys over `width` neighbouring frames (0.25 s at the expert's 20 Hz) inside each
    episode. The expert taps left/right around a 1.7-degree dead zone, finer than a 64x64 frame can show, so a
    single frame's key is partly chance; its local average (how much it is steering) is what the image predicts.
    Used only as the training target; every score uses the raw keys."""
    out = keys.copy()
    k = np.ones(width) / width
    for e in np.unique(episode):
        idx = np.flatnonzero(episode == e)
        if len(idx) < width:
            continue
        for j in range(keys.shape[1]):
            pad = np.pad(keys[idx, j], width // 2, mode="edge")
            out[idx, j] = np.convolve(pad, k, mode="valid")
    return out


def load(names: list[str]) -> Frames:
    return Frames.concat([load_source(n) for n in names])


def episode_split(frames: Frames, val: float = 0.15, test: float = 0.15, seed: int = 42):
    """Split by episode, not by frame: consecutive frames are near-duplicates, so a random frame split leaks
    the test set into training. Each source is split on its own, so every split holds every source.
    Returns boolean masks (train, val, test)."""
    rng = np.random.default_rng(seed)
    split = np.empty(len(frames), dtype="U5")
    for src in np.unique(frames.source):
        eps = np.unique(frames.episode[frames.source == src])
        rng.shuffle(eps)
        n_test = max(1, round(len(eps) * test))
        n_val = max(1, round(len(eps) * val))
        for i, e in enumerate(eps):
            split[frames.episode == e] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return split == "train", split == "val", split == "test"


def random_split(frames: Frames, val: float = 0.15, test: float = 0.15, seed: int = 42):
    """Frame-level random split (what the proposal planned), kept to show how optimistic it is."""
    rng = np.random.default_rng(seed)
    u = rng.random(len(frames))
    return u >= val + test, (u >= test) & (u < val + test), u < test


def write_gz(json_path: Path, gz_path: Path | None = None) -> Path:
    """Compress a harness recording (run.mjs writes plain JSON) for the repo."""
    gz_path = gz_path or json_path.with_suffix(".json.gz")
    with open(json_path, "rb") as f, gzip.open(gz_path, "wb", compresslevel=9) as g:
        g.write(f.read())
    return gz_path
