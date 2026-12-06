"""Step 4 - three.js simulator as a bidirectional Streamlit component (plain HTML/JS, no npm build).

The browser runs the physics (frontend/physics.js), plays the runs, and returns for each run:
{"label", "action", "outcome": {crashed, hit, impact_speed_mph, min_gap_m, final_speed_mph, duration_s},
 "frames": [base64 JPEG, 10 fps]}.
"""
from pathlib import Path

import streamlit.components.v1 as components

_component = components.declare_component("edge_case_sim", path=str(Path(__file__).parent / "frontend"))


def run_sim(params: dict, runs: list[dict], play_id: str, key: str | None = None) -> dict | None:
    """Play `runs` ([{"label", "action"}]) for one scenario. Returns None until the browser finishes,
    then {"play_id", "runs": [...]}. A new `play_id` starts a new playback."""
    return _component(params=params, runs=runs, play_id=play_id, key=key, default=None)
