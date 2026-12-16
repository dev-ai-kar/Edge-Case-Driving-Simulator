"""Train and score every data recipe, offline and in closed loop.

    python -m vla.experiments train   [--epochs 40] [--maps fork,track]
    python -m vla.experiments closed  (needs Node + `npm install` in vla/harness)

Recipes differ only in their training data; the architecture, loss and schedule are the same for all.
Every recipe of a map is tested on the same held-out episodes (all sources of that map), so their offline
numbers compare directly. Outputs go to vla/models/<map>_<recipe>/ and vla/results/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from . import data as D
from . import model as M

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
RESULTS = HERE / "results"

RECIPES = {
    "fork": {
        "human": ["fork_human"],                                   # the proposal's starting point: bundled data only
        "expert": ["fork_clean"],
        "dart_matched": ["fork_dart"],                             # noisy runs only, cut to the size of "expert"
        "expert_dart": ["fork_clean", "fork_dart"],
        "full": ["fork_human", "fork_clean", "fork_dart"],
    },
    "track": {
        "human": ["track_human"],
        "expert": ["track_clean"],
        "human_expert": ["track_human", "track_clean"],
        "dart_matched": ["track_dart"],
        "expert_dart": ["track_clean", "track_dart"],
        "full": ["track_human", "track_clean", "track_dart"],
    },
}
# "dart_matched" trains on a random subset of the noisy recordings with exactly as many frames as "expert", so
# clean vs noisy data is compared at equal size (is it the recovery data, or just more data?)
MATCH = {"dart_matched": "expert"}
FLIP = {"fork": False, "track": True}


def load_map(map_name: str):
    """All sources of a map plus one episode split shared by every recipe."""
    names = sorted({s for r in RECIPES[map_name].values() for s in r})
    frames = D.load(names)
    tr, va, te = D.episode_split(frames)
    return frames, tr, va, te


def offline_metrics(model, frames: D.Frames) -> dict:
    """Per-key AUROC, and the keys the simulator would actually press (inference.js thresholds) vs the labels."""
    p = M.predict_probs(model, frames)
    pressed = M.decide(p)
    out = {"n": int(len(frames))}
    for k, name in enumerate(M.KEYS):
        y = frames.keys[:, k]
        if 0 < y.sum() < len(y):
            out[f"auroc_{name}"] = float(roc_auc_score(y, p[:, k]))
    sc_true, sc_pred = M.steer_class(frames.keys), M.steer_class(pressed)
    out["steer_acc"] = float((sc_true == sc_pred).mean())
    out["steer_macro_f1"] = float(f1_score(sc_true, sc_pred, average="macro", labels=[0, 1, 2], zero_division=0))
    out["forward_acc"] = float((pressed[:, 0] == frames.keys[:, 0]).mean())
    out["exact_match"] = float((pressed == frames.keys).all(1).mean())
    return out


def train_all(epochs: int, maps: list[str], verbose: int = 0) -> dict:
    summary = {}
    for map_name in maps:
        frames, tr, va, te = load_map(map_name)
        test = frames.subset(te)
        for recipe, sources in RECIPES[map_name].items():
            name = f"{map_name}_{recipe}"
            keep = np.isin(frames.source, sources)
            trmask = tr & keep
            if recipe in MATCH:
                n_ref = int((tr & np.isin(frames.source, RECIPES[map_name][MATCH[recipe]])).sum())
                pick = np.random.default_rng(0).choice(np.flatnonzero(trmask), n_ref, replace=False)
                trmask = np.zeros_like(trmask)
                trmask[pick] = True
            trf, vaf = frames.subset(trmask), frames.subset(va & keep)
            model = M.build_simple_vla(len(D.INTENTS[map_name]), name=name)
            hist = M.train(model, trf, vaf, epochs=epochs, flip=FLIP[map_name], verbose=verbose)
            out = MODELS / name
            out.mkdir(parents=True, exist_ok=True)
            model.save(out / "model.keras")
            M.export_js(model, out / "model.json", D.INTENTS[map_name],
                        {"map": map_name, "recipe": recipe, "sources": sources})
            metrics = {"all": offline_metrics(model, test)}
            for src in np.unique(test.source):
                metrics[src] = offline_metrics(model, test.subset(test.source == src))
            rec = {"map": map_name, "recipe": recipe, "sources": sources, "train_frames": len(trf),
                   "val_frames": len(vaf), "test_frames": len(test), "train_seconds": hist["seconds"],
                   "best_epoch": hist["best_epoch"], "params": int(model.count_params()), "test": metrics}
            (out / "history.json").write_text(json.dumps(hist), encoding="utf-8")
            (out / "metrics.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
            summary[name] = rec
            print(f"{name:20s} train={len(trf):6d} best_epoch={hist['best_epoch']:3d} "
                  f"{hist['seconds']:6.1f}s  steer_acc={metrics['all']['steer_acc']:.3f} "
                  f"macroF1={metrics['all']['steer_macro_f1']:.3f}", flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "offline_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def split_optimism(epochs: int = 40) -> dict:
    """The proposal planned a random 85/15 frame split. On the bundled track file (16,502 rows, many exact copies)
    that lets copies and near-copies of validation frames sit in training. Train that way and record how good the
    validation numbers look; compare with the episode-split test numbers of the "track_human" recipe and with the
    closed-loop laps."""
    import hashlib
    raw = D.load_source("track_human", dedupe=False)
    tr, va, _ = D.random_split(raw, val=0.15, test=0.0)
    model = M.build_simple_vla(1, name="track_human_randomsplit")
    hist = M.train(model, raw.subset(tr), raw.subset(va), epochs=epochs, flip=True)
    h = np.array([hashlib.md5(im.tobytes()).hexdigest() for im in raw.images])
    leaked = float(np.isin(h[va], h[tr]).mean())
    rec = {"frames": int(len(raw)), "distinct_images": int(len(np.unique(h))), "val_frames": int(va.sum()),
           "val_with_exact_copy_in_train": leaked, "random_split_val": offline_metrics(model, raw.subset(va)),
           "best_epoch": hist["best_epoch"]}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "split_optimism.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def closed_loop(models: list[str] | None = None, trials: dict | None = None, parallel: int = 4) -> None:
    """Run every exported model in the real simulator through the harness (Node + Playwright), several models
    at a time (each in its own headless browser)."""
    trials = trials or {"fork": 20, "track": 10}
    harness = HERE / "harness"
    out_dir = RESULTS / "closed_loop"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [m for m in sorted(MODELS.iterdir())
            if (m / "model.json").exists() and (not models or m.name in models)]
    running = []
    t0 = time.time()
    while todo or running:
        while todo and len(running) < parallel:
            mdir = todo.pop(0)
            map_name = mdir.name.split("_")[0]
            cmd = ["node", "run.mjs", "eval", "--map", map_name, "--model", str(mdir / "model.json"),
                   "--trials", str(trials[map_name]), "--seed", "5000", "--out", str(out_dir / f"{mdir.name}.json")]
            running.append((mdir.name, subprocess.Popen(cmd, cwd=harness, stdout=subprocess.DEVNULL)))
        time.sleep(1)
        for name, proc in list(running):
            if proc.poll() is not None:
                running.remove((name, proc))
                if proc.returncode != 0:
                    raise RuntimeError(f"closed loop failed for {name}")
                print(f"closed loop {name} done at {time.time() - t0:.0f}s", flush=True)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a success rate."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarize_closed_loop() -> dict:
    """Success rate per model and instruction, plus the instruction-swap flip rate on the fork."""
    rows = {}
    for f in sorted((RESULTS / "closed_loop").glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        runs = r["runs"]
        row = {"map": r["map"], "runs": len(runs)}
        for instr in sorted({x["instruction"] for x in runs}):
            sub = [x for x in runs if x["instruction"] == instr]
            k = sum(x["success"] for x in sub)
            row[f"success_{instr}"] = k / len(sub)
            row[f"ci_{instr}"] = wilson(k, len(sub))
            row[f"n_{instr}"] = len(sub)
        k = sum(x["success"] for x in runs)
        row["success"] = k / len(runs)
        row["ci"] = wilson(k, len(runs))
        row["collisions"] = sum(x["collided"] for x in runs)
        row["lost"] = sum(x.get("lost", False) for x in runs)
        row["mean_offroad_frac"] = float(np.mean([x["offRoadFrac"] for x in runs]))
        row["mean_max_dev"] = float(np.mean([x["maxDev"] for x in runs]))
        row["ms_per_inference"] = float(np.mean([x["msPerInference"] for x in runs]))
        if r["map"] == "fork":
            pairs = {}
            for x in runs:
                pairs.setdefault(x["trial"], {})[x["instruction"]] = x["branch"]
            flips = [p.get(0) == "left" and p.get(1) == "right" for p in pairs.values()]
            row["flip_rate"] = float(np.mean(flips))
            row["branches"] = {i: {b: sum(1 for x in runs if x["instruction"] == i and x["branch"] == b)
                                   for b in ("left", "right", "none")} for i in (0, 1)}
        else:
            row["mean_lap_fraction"] = float(np.mean([x["lapFraction"] for x in runs]))
        rows[f.stem] = row
    (RESULTS / "closed_loop_summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "closed", "summary", "split"])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--maps", default="fork,track")
    ap.add_argument("--models", default="")
    a = ap.parse_args()
    if a.stage == "train":
        train_all(a.epochs, a.maps.split(","), verbose=0)
    elif a.stage == "closed":
        closed_loop(a.models.split(",") if a.models else None)
        print(json.dumps(summarize_closed_loop(), indent=1))
    elif a.stage == "split":
        print(json.dumps(split_optimism(a.epochs), indent=1))
    else:
        print(json.dumps(summarize_closed_loop(), indent=1))
