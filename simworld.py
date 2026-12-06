"""Python copy of the simulator's numbers (sim_component/frontend/physics.js), used to tell Claude what the
world and its own car can do. tests/test_sim_consistency.py checks every value here against physics.js."""
import math

MPH = 0.44704
LANE_W = 3.5
EGO_W, EGO_L = 2.2, 4.0
MAX_YAW_RATE = 2.2
DT = 1 / 60
SURFACE = {"dry": {"brake": 8.0, "lat": 7.0}, "wet": {"brake": 5.0, "lat": 4.5}, "icy": {"brake": 1.5, "lat": 1.5}}
SLOW_DOWN_FRACTION = 0.4
PARKED_DZ = [-10, -5, 5, 10]
HAZARD_SPEED = {"deer": 4.0, "dog": 5.0, "pedestrian": 1.5, "cyclist": 4.0, "car": 3.0, "debris": 0.0}


def stopping_distance(v: float, surface: str, fraction: float = 1.0) -> float:
    """Metres to stop from v m/s at `fraction` of full braking."""
    return v * v / (2 * fraction * SURFACE[surface]["brake"])


def lane_change(v: float, surface: str) -> tuple[float, float]:
    """Swerve at constant speed v (m/s) with physics.js's steering: seconds and metres travelled until the car
    is fully in the next lane (its near side has crossed the lane line)."""
    lat = SURFACE[surface]["lat"]
    x = z = h = t = 0.0
    while x - EGO_W / 2 <= LANE_W / 2 and t < 10:
        t += DT
        max_yaw = min(MAX_YAW_RATE, lat / max(v, 1))
        err = LANE_W - x
        h_cap = min(0.35, math.sqrt(2 * max_yaw * abs(err) / max(v, 1)))
        h += max(-max_yaw * DT, min(max_yaw * DT, math.copysign(h_cap, err) - h))
        x += math.sin(h) * v * DT
        z += math.cos(h) * v * DT
    return t, z
