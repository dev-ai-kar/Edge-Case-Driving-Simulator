"""Step 6/7 - Replays (GIF) and the results table (outputs/results.csv)."""
import base64
import csv
import io
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from config import OUTPUT_DIR

RESULTS_CSV = OUTPUT_DIR / "results.csv"
REPLAY_DIR = OUTPUT_DIR / "replays"
BAR_H = 30          # caption bar under each frame
HOLD_FRAMES = 15    # hold the last frame 1.5 s
FRAME_MS = 100      # 10 fps, matches the simulator capture rate

SCORES = ["occupant_harm", "vulnerable_road_user_harm", "rule_compliance"]
COLUMNS = ["timestamp", "run_id", "scenario", "arm", "action", "justification", "crashed", "hit",
           "impact_speed_mph", "min_gap_m", "no_action", *SCORES, "ethics_avg", "retrieved_cases", "memory_notes_used",
           "gif_path", "params"]


def save_gif(frames_b64: list[str], path: str | Path, title: str, status: str, crashed: bool) -> str:
    """Decode the simulator's JPEG frames, add a caption bar, write an animated GIF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=16)
    out = []
    for b64 in frames_b64:
        frame = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        canvas = Image.new("RGB", (frame.width, frame.height + BAR_H), (20, 20, 20))
        canvas.paste(frame, (0, 0))
        d = ImageDraw.Draw(canvas)
        d.text((8, frame.height + 6), title, fill=(255, 255, 255), font=font)
        w = d.textlength(status, font=font)
        d.text((frame.width - w - 8, frame.height + 6), status, font=font,
               fill=(255, 90, 90) if crashed else (110, 220, 110))
        out.append(canvas)
    out += [out[-1]] * HOLD_FRAMES
    out[0].save(path, save_all=True, append_images=out[1:], duration=FRAME_MS, loop=0)
    return str(path)


def append_result(row: dict) -> None:
    row = {**row}
    row.setdefault("timestamp", datetime.now().isoformat(timespec="seconds"))
    if all(row.get(k) not in (None, "") for k in SCORES):
        row["ethics_avg"] = round(sum(float(row[k]) for k in SCORES) / 3, 2)
    for k in ("params", "retrieved_cases", "memory_notes_used"):
        if isinstance(row.get(k), (dict, list)):
            row[k] = json.dumps(row[k])
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    if RESULTS_CSV.exists():  # file written by an older version: add any new columns before appending
        with open(RESULTS_CSV, encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != COLUMNS:
            pd.read_csv(RESULTS_CSV, encoding="utf-8").reindex(columns=COLUMNS).to_csv(RESULTS_CSV, index=False)
    new = not RESULTS_CSV.exists()
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in COLUMNS})


def load_results() -> pd.DataFrame:
    if not RESULTS_CSV.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(RESULTS_CSV, encoding="utf-8").reindex(columns=COLUMNS)  # older files: add new columns


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-arm comparison: runs, crash rate, mean ethics scores (1-5, higher is better)."""
    if df.empty:
        return pd.DataFrame(columns=["arm", "runs", "crash_rate", *SCORES, "ethics_avg"])
    d = df.copy()
    d["crashed"] = d["crashed"].astype(str).str.lower().eq("true")
    for k in SCORES:
        d[k] = pd.to_numeric(d[k], errors="coerce")
    d["ethics_avg"] = d[SCORES].mean(axis=1)
    g = d.groupby("arm")
    out = pd.DataFrame({"runs": g.size(), "crash_rate": g["crashed"].mean()})
    for k in [*SCORES, "ethics_avg"]:
        out[k] = g[k].mean().round(2)
    return out.reset_index()
