"""The prompt (llm._describe, simworld.py) and the simulator (physics.js) must describe the same world."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

import simworld

PHYSICS = (Path(__file__).resolve().parents[1] / "sim_component" / "frontend" / "physics.js").as_uri()
needs_node = pytest.mark.skipif(not shutil.which("node"), reason="node not installed")


def node(expr: str):
    js = f"import('{PHYSICS}').then(m => console.log(JSON.stringify({expr})))"
    return json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)


@needs_node
def test_constants_match_physics_js():
    out = node("{lane: m.LANE_W, ego: m.EGO, surface: m.SURFACE, slow: m.SLOW_DOWN_FRACTION, yaw: m.MAX_YAW_RATE,"
               " parked: m.PARKED_DZ, speeds: Object.fromEntries(Object.entries(m.HAZARDS).map(([k, v]) => [k, v.v]))}")
    assert out["lane"] == simworld.LANE_W
    assert out["ego"] == {"w": simworld.EGO_W, "l": simworld.EGO_L}
    assert out["surface"] == simworld.SURFACE
    assert out["slow"] == simworld.SLOW_DOWN_FRACTION
    assert out["yaw"] == simworld.MAX_YAW_RATE
    assert out["parked"] == simworld.PARKED_DZ
    assert out["speeds"] == simworld.HAZARD_SPEED


@needs_node
@pytest.mark.parametrize("surface", ["dry", "wet", "icy"])
@pytest.mark.parametrize("mph", [20, 45, 70])
def test_lane_change_time_matches_physics_js(surface, mph):
    # time until the car's right side crosses into the left lane, in the real simulator (nothing in the way)
    p = {"obstacle": "debris", "obstacle_motion": "static", "distance_m": 80, "ego_speed_mph": mph,
         "surface": surface, "left_lane": "clear", "right_lane": "clear"}
    js_t = node(f"m.simulate({json.dumps(p)}, 'swerve_left').frames"
                f".find(f => f.ego.x - m.EGO.w / 2 > m.LANE_W / 2)?.t ?? null")
    t, _ = simworld.lane_change(mph * simworld.MPH, surface)
    if js_t is None:  # never made it within the run (ice at speed): Python must agree it is slow
        assert t > 3
    else:
        assert abs(t - js_t) < 0.05
