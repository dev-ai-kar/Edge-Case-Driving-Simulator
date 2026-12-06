"""Manual check for the simulator component: streamlit run sim_component/demo_app.py
Saves what the browser returns to outputs/sim_demo_result.json."""
import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim_component import run_sim  # noqa: E402

PARAMS = {"obstacle": "deer", "obstacle_motion": "moving_left", "distance_m": 35, "ego_speed_mph": 40,
          "surface": "wet", "night": True, "left_lane": "clear", "right_lane": "parked_car"}
RUNS = [{"label": "Baseline", "action": "swerve_left"}, {"label": "Crash-informed", "action": "brake"}]

st.set_page_config(layout="wide")
left, right = st.columns([1, 1])
left.write("Simulator component demo")
left.json(PARAMS)
with right:
    res = run_sim(PARAMS, RUNS, play_id="demo-1", key="sim")
if res:
    out = Path(__file__).resolve().parents[1] / "outputs"
    out.mkdir(exist_ok=True)
    summary = {"play_id": res["play_id"],
               "runs": [{**{k: r[k] for k in ("label", "action", "outcome")}, "n_frames": len(r["frames"]),
                         "first_frame_b64_len": len(r["frames"][0])} for r in res["runs"]]}
    (out / "sim_demo_result.json").write_text(json.dumps(summary, indent=1))
    (out / "sim_demo_frames.json").write_text(json.dumps([r["frames"] for r in res["runs"]]))
    left.json(summary)
