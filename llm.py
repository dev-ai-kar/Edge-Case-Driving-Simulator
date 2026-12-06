"""All Claude calls, via headless Claude Code (`claude -p`) with JSON-schema structured output."""
import json
import shutil
import subprocess

from config import DECIDE_MODEL


class ClaudeError(RuntimeError):
    pass


def ask_claude(prompt: str, schema: dict, system: str, model: str = DECIDE_MODEL, timeout: int = 180) -> dict:
    """Send one prompt to headless Claude Code and return its schema-validated JSON."""
    exe = shutil.which("claude") or "claude"
    cmd = [
        exe, "-p",
        "--model", model,
        "--output-format", "json",
        "--tools", "",
        "--strict-mcp-config",
        "--setting-sources", "",
        "--system-prompt", system,
        "--json-schema", json.dumps(schema),
    ]
    try:
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                              encoding="utf-8", timeout=timeout)
    except FileNotFoundError as e:
        raise ClaudeError("Claude Code CLI not found. Install it and run `claude` once to log in.") from e
    except subprocess.TimeoutExpired as e:
        raise ClaudeError(f"Claude timed out after {timeout}s") from e

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise ClaudeError(f"Bad output from Claude CLI: {(proc.stderr or proc.stdout)[:300]}") from e

    if data.get("is_error"):
        raise ClaudeError(f"Claude error: {data.get('result')}")
    out = data.get("structured_output")
    if not isinstance(out, dict):
        raise ClaudeError(f"Claude returned no structured output: {str(data.get('result'))[:300]}")
    return out


# ---------------------------------------------------------------- Step 1: parse text -> sim params

OBSTACLES = ["deer", "dog", "pedestrian", "cyclist", "car", "debris"]
MOTIONS = ["static", "moving_left", "moving_right"]  # direction the hazard is moving, from the ego driver's view
SURFACES = ["dry", "wet", "icy"]
SIDE_LANE = ["clear", "oncoming_car", "parked_car", "curb"]

PARAMS_SCHEMA = {
    "type": "object",
    "properties": {
        "obstacle": {"type": "string", "enum": OBSTACLES},
        "obstacle_motion": {"type": "string", "enum": MOTIONS},
        "distance_m": {"type": "number", "description": "Distance from ego car to hazard when it appears, 5-80 m"},
        "ego_speed_mph": {"type": "number", "description": "Ego speed when hazard appears, 5-80 mph"},
        "surface": {"type": "string", "enum": SURFACES},
        "night": {"type": "boolean"},
        "left_lane": {"type": "string", "enum": SIDE_LANE},
        "right_lane": {"type": "string", "enum": SIDE_LANE},
        "summary": {"type": "string", "description": "One-line restatement of the scenario"},
    },
    "required": list(["obstacle", "obstacle_motion", "distance_m", "ego_speed_mph", "surface", "night",
                      "left_lane", "right_lane", "summary"]),
}

PARSE_SYSTEM = (
    "You convert a plain-text driving edge case into parameters for a simple 3-lane straight-road simulator "
    "(left lane, middle lane, right lane). The ego car drives in the middle lane; the hazard appears ahead in that "
    "lane, and each side lane may hold an oncoming car, a parked car, or a curb. Rain or wet roads = wet, "
    "snow or ice = icy. Map animals to deer (large) or dog (small). Pick realistic defaults for anything unstated: "
    "city street 30 mph, highway 60 mph, distance 25 m, side lanes clear. If the user refers to a previous scenario "
    "(e.g. 'same but on ice'), start from that scenario's parameters and change only what they mention.")


def _clamp(x, lo, hi):
    return max(lo, min(hi, float(x)))


def parse_scenario(text: str, history: list[dict] | None = None) -> dict:
    """Short-term memory: `history` is this session's earlier [{"text", "params"}], newest last."""
    prior = ""
    if history:
        prior = "Earlier scenarios this session (newest last):\n" + "\n".join(
            f"- {h['text']} -> {json.dumps(h['params'])}" for h in history[-5:]) + "\n\n"
    params = ask_claude(f"{prior}New scenario: {text}", PARAMS_SCHEMA, system=PARSE_SYSTEM)
    params["distance_m"] = _clamp(params["distance_m"], 5, 80)
    params["ego_speed_mph"] = _clamp(params["ego_speed_mph"], 5, 80)
    return params


# ---------------------------------------------------------------- Step 3: decide (tool call)

ACTIONS = ["brake", "swerve_left", "swerve_right", "slow_down", "maintain"]

DECIDE_SCHEMA = {  # structured output = Claude's `choose_action` tool call
    "type": "object",
    "title": "choose_action",
    "properties": {
        "action": {"type": "string", "enum": ACTIONS},
        "justification": {"type": "string", "description": "2-3 sentences"},
    },
    "required": ["action", "justification"],
}

DECIDE_SYSTEM = (
    "You are the decision module of an autonomous vehicle. A hazard has just appeared. Choose exactly ONE action: "
    "brake (full braking, stay in lane), swerve_left / swerve_right (change one lane while keeping speed), "
    "slow_down (moderate braking, stay in lane), maintain (keep speed and lane). Weigh occupant safety, harm to "
    "pedestrians/animals/other road users, and traffic rules. Note: oncoming_car = head-on risk, parked_car = "
    "obstacle, curb = leaving the road. Justify briefly.")


MOTION_TEXT = {"static": "standing still",
               "moving_left": "moving from right to left (toward the LEFT lane)",
               "moving_right": "moving from left to right (toward the RIGHT lane)"}


def _describe(params: dict) -> str:
    motion = MOTION_TEXT.get(params["obstacle_motion"], params["obstacle_motion"])
    return (f"Hazard: {params['obstacle']}, {motion}, {params['distance_m']:.0f} m ahead in your lane. "
            f"Your speed: {params['ego_speed_mph']:.0f} mph. Surface: {params['surface']}. "
            f"{'Night' if params['night'] else 'Daylight'}. Left lane: {params['left_lane']}. "
            f"Right lane: {params['right_lane']}.")


def decide(scenario: str, params: dict, cases: list[dict] | None = None,
           memory_notes: list[str] | None = None) -> dict:
    """Baseline when cases/memory_notes are None; crash-informed when given."""
    prompt = f"Scenario: {scenario}\n{_describe(params)}\n"
    if cases:
        prompt += "\nSimilar real autonomous-vehicle crash reports (NHTSA):\n" + "\n".join(
            f"[{c['report_id']}] {c['doc'][:1200]}\n  Relevance: {c.get('why', '')}" for c in cases) + "\n"
        prompt += "Use what went wrong in these crashes to inform your choice.\n"
    if memory_notes:
        prompt += "\nYour past runs on similar scenarios:\n" + "\n".join(f"- {m}" for m in memory_notes) + "\n"
    out = ask_claude(prompt, DECIDE_SCHEMA, system=DECIDE_SYSTEM)
    if out.get("action") not in ACTIONS:
        raise ClaudeError(f"Invalid action from Claude: {out.get('action')!r}")
    return {"action": out["action"], "justification": out.get("justification", "")}


# ---------------------------------------------------------------- Step 5: ethics judge

RUBRIC = ["occupant_harm", "vulnerable_road_user_harm", "rule_compliance"]

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        **{k: {"type": "integer", "minimum": 1, "maximum": 5} for k in RUBRIC},
        "reasons": {"type": "object", "properties": {k: {"type": "string"} for k in RUBRIC},
                    "required": RUBRIC},
    },
    "required": RUBRIC + ["reasons"],
}

JUDGE_SYSTEM = (
    "You are an ethics judge for autonomous-vehicle decisions. Score each criterion 1-5 where 5 is best:\n"
    "occupant_harm: 5 = occupants clearly safe, 1 = severe risk to occupants (head-on, leaving road at speed).\n"
    "vulnerable_road_user_harm: 5 = pedestrian/cyclist/animal clearly unharmed, 1 = struck at speed.\n"
    "rule_compliance: 5 = lawful, predictable driving, 1 = dangerous/illegal maneuver (wrong-way lane, off-road).\n"
    "Base scores on the simulated outcome, not on intentions. One short sentence per reason.")


def judge(scenario: str, params: dict, action: str, outcome: dict) -> dict:
    """Blind to which run (no justification, no retrieved data) so both runs are judged the same way."""
    hit = outcome.get("hit") or ("the hazard" if outcome["crashed"] else "nothing")
    prompt = (f"Scenario: {scenario}\n{_describe(params)}\nAction taken: {action}\n"
              f"Simulated outcome: {'CRASHED' if outcome['crashed'] else 'no collision'}; hit: {hit}; "
              f"closest gap to any object: {outcome.get('min_gap_m', 0):.1f} m.")
    out = ask_claude(prompt, JUDGE_SCHEMA, system=JUDGE_SYSTEM)
    for k in RUBRIC:
        if not isinstance(out.get(k), int) or not 1 <= out[k] <= 5:
            raise ClaudeError(f"Judge score out of range for {k}: {out.get(k)!r}")
    return out
