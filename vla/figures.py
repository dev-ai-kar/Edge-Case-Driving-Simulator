"""Figures for the notebook and the report. Every function saves a PNG under vla/results/figures/ and returns
the matplotlib figure."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from . import data as D
from . import model as M

HERE = Path(__file__).resolve().parent
FIG = HERE / "results" / "figures"
# one colour per role, used everywhere
C = {"left": "#2b6cb0", "right": "#dd6b20", "straight": "#718096", "human": "#805ad5", "expert": "#2f855a",
     "dart": "#d69e2e", "full": "#c53030", "ok": "#2f855a", "bad": "#c53030"}
SOURCE_LABEL = {"fork_human": "Fork, human (bundled, old map)", "fork_clean": "Fork, expert",
                "fork_dart": "Fork, expert + noise (DART)", "track_human": "Track, human (bundled)",
                "track_clean": "Track, expert", "track_dart": "Track, expert + noise (DART)"}
RECIPE_LABEL = {"human": "Human\nonly", "expert": "Expert\n(clean)", "expert_dart": "Expert\n+ DART",
                "human_expert": "Human +\nexpert", "dart_matched": "DART only,\nsame size\nas expert",
                "full": "Human +\nexpert +\nDART"}
ORDER = ["human", "expert", "human_expert", "dart_matched", "expert_dart", "full"]


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    return fig


def sample_frames(frames: D.Frames, per_row: int = 6, seed: int = 0):
    """A few 64x64 frames from every source, with the keys pressed."""
    rng = np.random.default_rng(seed)
    sources = [s for s in SOURCE_LABEL if s in set(frames.source)]
    fig, axes = plt.subplots(len(sources), per_row, figsize=(per_row * 1.35, len(sources) * 1.55))
    for r, src in enumerate(sources):
        idx = rng.choice(np.flatnonzero(frames.source == src), per_row, replace=False)
        for c, i in enumerate(idx):
            ax = axes[r, c]
            ax.imshow(frames.images[i], interpolation="nearest")
            k = frames.keys[i]
            keys = "+".join(n[0].upper() for n, v in zip(M.KEYS, k) if v) or "-"
            instr = D.INTENTS[src.split("_")[0]][frames.intent[i]].replace("Always take ", "")
            ax.set_title(f"{instr} | {keys}", fontsize=6.5, pad=2)
            ax.set_xticks([]); ax.set_yticks([])
        axes[r, 0].set_ylabel(SOURCE_LABEL[src].replace(", ", ",\n"), fontsize=6.5, rotation=0, ha="right", va="center")
    fig.suptitle("What the network sees: 64x64 first-person frames (F = forward, L = left, R = right)", fontsize=9)
    return _save(fig, "data_sample_frames.png")


def sample_frames_wide(frames: D.Frames, per_source: int = 3, seed: int = 0):
    """Compact version of sample_frames for the report: one column per source."""
    rng = np.random.default_rng(seed)
    sources = [s for s in SOURCE_LABEL if s in set(frames.source)]
    fig, axes = plt.subplots(per_source, len(sources), figsize=(len(sources) * 1.15, per_source * 1.2 + 0.35))
    for c, src in enumerate(sources):
        idx = rng.choice(np.flatnonzero(frames.source == src), per_source, replace=False)
        for r, i in enumerate(idx):
            ax = axes[r, c]
            ax.imshow(frames.images[i], interpolation="nearest")
            keys = "+".join(n[0].upper() for n, v in zip(M.KEYS, frames.keys[i]) if v) or "-"
            instr = D.INTENTS[src.split("_")[0]][frames.intent[i]].replace("Always take ", "")
            ax.set_xlabel(f"{instr} | {keys}", fontsize=5.5, labelpad=1)
            ax.set_xticks([]); ax.set_yticks([])
        axes[0, c].set_title(SOURCE_LABEL[src].replace(", ", "\n"), fontsize=6)
    fig.subplots_adjust(wspace=0.08, hspace=0.35)
    return _save(fig, "data_sample_frames_wide.png")


def label_mix(frames: D.Frames):
    """Share of frames with each steering key, and with the throttle held, per source."""
    sources = [s for s in SOURCE_LABEL if s in set(frames.source)]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    y = np.arange(len(sources))
    for i, src in enumerate(sources):
        k = frames.keys[frames.source == src]
        left, right = k[:, 2].mean(), k[:, 3].mean()
        straight = 1 - left - right
        ax.barh(i, straight, color=C["straight"], label="no steering" if i == 0 else None)
        ax.barh(i, left, left=straight, color=C["left"], label="left" if i == 0 else None)
        ax.barh(i, right, left=straight + left, color=C["right"], label="right" if i == 0 else None)
        ax.text(1.01, i, f"n={len(k):,}  forward {k[:, 0].mean():.0%}", va="center", fontsize=7)
    ax.set_yticks(y, [SOURCE_LABEL[s] for s in sources], fontsize=7.5)
    ax.set_xlim(0, 1); ax.invert_yaxis()
    ax.set_xlabel("share of frames")
    ax.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, "data_label_mix.png")


def _topdown(ax, map_name):
    img = plt.imread(FIG / f"{map_name}_topdown.png")
    meta = json.loads((FIG / f"{map_name}_topdown.json").read_text())
    x0, x1, z0, z1 = meta["extent"]
    ax.imshow(img, extent=(x0, x1, z1, z0), alpha=0.85)
    ax.set_xlim(x0, x1); ax.set_ylim(z1, z0)
    ax.set_xticks([]); ax.set_yticks([])
    return meta


def expert_traces(frames: D.Frames):
    """Where the expert recordings put the car: clean runs hug the line, DART runs drift and recover."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.6), gridspec_kw={"width_ratios": [70 / 145, 150 / 145]})
    for ax, map_name in zip(axes, ["fork", "track"]):
        _topdown(ax, map_name)
        for src, col in [(f"{map_name}_clean", C["expert"]), (f"{map_name}_dart", C["dart"])]:
            sel = frames.source == src
            ax.scatter(frames.xz[sel, 0], frames.xz[sel, 1], s=0.4, color=col, alpha=0.5,
                       label=SOURCE_LABEL[src].split(", ")[1])
        ax.set_title("Fork Road" if map_name == "fork" else "Curved Track", fontsize=9)
    axes[1].legend(fontsize=7, markerscale=12, loc="lower right")
    fig.suptitle("Car positions in the expert recordings (overhead view of the simulator's maps)", fontsize=9)
    return _save(fig, "data_expert_traces.png")


def training_curves(names: list[str]):
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 2.6))
    for ax, name in zip(np.atleast_1d(axes), names):
        h = json.loads((HERE / "models" / name / "history.json").read_text())
        ax.plot(h["loss"], label="train", color=C["expert"])
        ax.plot(h["val_loss"], label="validation (held-out episodes)", color=C["full"])
        ax.axvline(h["best_epoch"] - 1, ls=":", color="k", lw=0.8)
        ax.set_title(name, fontsize=9); ax.set_xlabel("epoch"); ax.set_ylabel("weighted BCE")
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].legend(fontsize=7)
    return _save(fig, "training_curves.png")


def closed_loop_bars(summary: dict):
    """Closed-loop success per recipe with 95% Wilson intervals."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), gridspec_kw={"width_ratios": [1.1, 1.1]})
    for ax, map_name in zip(axes, ["fork", "track"]):
        names = sorted([n for n in summary if summary[n]["map"] == map_name],
                       key=lambda n: ORDER.index(n.split("_", 1)[1]))
        recipes = [n.split("_", 1)[1] for n in names]
        x = np.arange(len(names))
        if map_name == "fork":
            for off, instr, col, lab in [(-0.2, 0, C["left"], '"Always take left"'), (0.2, 1, C["right"], '"Always take right"')]:
                v = [summary[n][f"success_{instr}"] for n in names]
                ci = np.array([summary[n][f"ci_{instr}"] for n in names])
                ax.bar(x + off, v, 0.38, color=col, label=lab,
                       yerr=[np.array(v) - ci[:, 0], ci[:, 1] - np.array(v)], capsize=2, error_kw={"lw": 0.8})
            ax.set_title("Fork Road: finished on the instructed branch\nwithout a collision (20 trials each)", fontsize=8.5)
            ax.legend(fontsize=6.5, loc="upper left")
        else:
            v = [summary[n]["success"] for n in names]
            ci = np.array([summary[n]["ci"] for n in names])
            ax.bar(x, v, 0.55, color=C["full"], yerr=[np.array(v) - ci[:, 0], ci[:, 1] - np.array(v)], capsize=2,
                   error_kw={"lw": 0.8})
            ax.set_title("Curved Track: full lap without\na collision (10 attempts)", fontsize=8.5)
        ax.axhline(0.8, ls="--", color="k", lw=0.8)
        ax.text(-0.45, 0.82, "proposal target 80%", fontsize=6, ha="left", va="bottom")
        ax.set_xticks(x, [RECIPE_LABEL.get(r, r) for r in recipes], fontsize=6.5 if len(recipes) <= 5 else 5.6)
        ax.set_ylim(0, 1.08); ax.set_ylabel("success rate", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, "closed_loop_success.png")


def closed_loop_traces(names: list[str], titles: list[str], file: str):
    """Overhead view of every closed-loop run of the given models (fork: blue = told left, orange = told right;
    x = collision, o = left the road by more than 12 m)."""
    res = [json.loads((HERE / "results" / "closed_loop" / f"{n}.json").read_text()) for n in names]
    widths = [70 / 145 if r["map"] == "fork" else 150 / 145 for r in res]
    fig, axes = plt.subplots(1, len(names), figsize=(2.6 * sum(widths) + 0.4, 3.9), gridspec_kw={"width_ratios": widths})
    for ax, r, title in zip(np.atleast_1d(axes), res, titles):
        _topdown(ax, r["map"])
        for run in r["runs"]:
            t = np.array(run["trace"])
            col = (C["left"] if run["instruction"] == 0 else C["right"]) if r["map"] == "fork" else \
                (C["ok"] if run["success"] else C["bad"])
            ax.plot(t[:, 0], t[:, 1], color=col, lw=0.9, alpha=0.75)
            if run["collided"]:
                ax.plot(t[-1, 0], t[-1, 1], "x", color="k", ms=4, mew=1.2)
            elif run.get("lost"):
                ax.plot(t[-1, 0], t[-1, 1], "o", mfc="none", color="k", ms=3.5, mew=0.9)
        ok = sum(x["success"] for x in r["runs"])
        ax.set_title(f"{title}\n{ok}/{len(r['runs'])} successful", fontsize=8)
    return _save(fig, file)


def gradcam_panel(model, frames: list[np.ndarray], intents: list[int], titles: list[str], file: str):
    """Each column: the frame, then Grad-CAM for the left logit and for the right logit."""
    n = len(frames)
    fig, axes = plt.subplots(3, n, figsize=(1.45 * n, 4.6))
    for c, (img, it, title) in enumerate(zip(frames, intents, titles)):
        x = img[None].astype(np.float32) / 255.0
        p = 1 / (1 + np.exp(-model.predict((x, np.array([it])), verbose=0)[0]))
        axes[0, c].imshow(img); axes[0, c].set_title(f"{title}\nP(L)={p[2]:.2f} P(R)={p[3]:.2f}", fontsize=6.5)
        for r, key in [(1, 2), (2, 3)]:
            cam = M.grad_cam(model, img, it, key)
            axes[r, c].imshow(img); axes[r, c].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        for r in range(3):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
    axes[1, 0].set_ylabel("Grad-CAM\nleft key", fontsize=7); axes[2, 0].set_ylabel("Grad-CAM\nright key", fontsize=7)
    return _save(fig, file)


def instruction_sweep(model, frames: list[np.ndarray], dist: np.ndarray, file: str):
    """Same frames along the approach, scored under both instructions: only the instruction differs."""
    x = np.stack(frames).astype(np.float32) / 255.0
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for instr, ls, lab in [(0, "-", 'told "left"'), (1, "--", 'told "right"')]:
        p = 1 / (1 + np.exp(-model.predict((x, np.full(len(x), instr)), verbose=0)))
        ax.plot(dist, p[:, 2], ls, color=C["left"], label=f"P(left), {lab}")
        ax.plot(dist, p[:, 3], ls, color=C["right"], label=f"P(right), {lab}")
    ax.axvline(0, color="k", lw=0.8, ls=":")
    ax.text(0.3, 0.97, "fork", fontsize=7, va="top")
    ax.set_xlabel("metres before the fork (car centred on the approach road)", fontsize=8)
    ax.set_ylabel("key probability", fontsize=8)
    ax.invert_xaxis(); ax.set_ylim(0, 1)
    ax.legend(fontsize=6, ncol=2, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, file)
