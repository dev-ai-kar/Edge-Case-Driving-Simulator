"""The prompt (llm._describe) and the simulator (physics.js) must describe the same world."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

import llm

PHYSICS = (Path(__file__).resolve().parents[1] / "sim_component" / "frontend" / "physics.js").as_uri()


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_hazard_speeds_and_lane_width_match_physics_js():
    js = (f"import('{PHYSICS}').then(m => console.log(JSON.stringify("
          "{lane: m.LANE_W, speeds: Object.fromEntries(Object.entries(m.HAZARDS).map(([k, v]) => [k, v.v]))})))")
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out["lane"] == llm.LANE_W
    assert out["speeds"] == llm.HAZARD_SPEED
