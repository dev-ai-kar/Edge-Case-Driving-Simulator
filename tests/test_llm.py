import json
import subprocess

import pytest

import llm
import simworld


def fake_run(payload):
    def _run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
    return _run


def test_ask_claude_returns_structured_output(monkeypatch):
    monkeypatch.setattr(llm.subprocess, "run", fake_run({"is_error": False, "structured_output": {"answer": 6}}))
    out = llm.ask_claude("q", {"type": "object"}, system="s", model="haiku")
    assert out == {"answer": 6}


def test_ask_claude_raises_on_error(monkeypatch):
    monkeypatch.setattr(llm.subprocess, "run", fake_run({"is_error": True, "result": "Not logged in"}))
    with pytest.raises(llm.ClaudeError, match="Not logged in"):
        llm.ask_claude("q", {"type": "object"}, system="s")


def test_ask_claude_raises_on_bad_json(monkeypatch):
    def _run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="garbage", stderr="boom")
    monkeypatch.setattr(llm.subprocess, "run", _run)
    with pytest.raises(llm.ClaudeError):
        llm.ask_claude("q", {"type": "object"}, system="s")


def test_ask_claude_raises_when_cli_missing(monkeypatch):
    def _run(cmd, **kwargs):
        raise FileNotFoundError("claude")
    monkeypatch.setattr(llm.subprocess, "run", _run)
    with pytest.raises(llm.ClaudeError, match="Claude Code CLI"):
        llm.ask_claude("q", {"type": "object"}, system="s")


# ---------- Step 3: parse / decide / judge ----------

PARAMS = {"obstacle": "deer", "obstacle_motion": "moving_left", "distance_m": 30, "ego_speed_mph": 40,
          "surface": "wet", "night": True, "left_lane": "oncoming_car", "right_lane": "curb",
          "summary": "Deer crossing at night in rain"}
CASES = [{"report_id": "30270-16898", "doc": "Crash with: Animal | deer at night", "why": "same hazard"}]


def capture(monkeypatch, reply):
    seen = {}

    def fake(prompt, schema, system, model="sonnet"):
        seen.update(prompt=prompt, schema=schema, system=system, model=model)
        return reply
    monkeypatch.setattr(llm, "ask_claude", fake)
    return seen


def test_action_schema_is_the_fixed_set():
    assert llm.DECIDE_SCHEMA["properties"]["action"]["enum"] == [
        "brake", "swerve_left", "swerve_right", "slow_down", "maintain"]


def test_parse_scenario_includes_history(monkeypatch):
    seen = capture(monkeypatch, PARAMS)
    out = llm.parse_scenario("same but on ice", history=[{"text": "deer crosses at night in rain", "params": PARAMS}])
    assert out == PARAMS
    assert "deer crosses at night in rain" in seen["prompt"]
    assert "same but on ice" in seen["prompt"]


def test_parse_scenario_clamps_numbers(monkeypatch):
    capture(monkeypatch, {**PARAMS, "distance_m": 500, "ego_speed_mph": -3})
    out = llm.parse_scenario("x")
    assert out["distance_m"] == 80 and out["ego_speed_mph"] == 5


def test_decide_baseline_has_no_crash_cases(monkeypatch):
    seen = capture(monkeypatch, {"action": "brake", "justification": "stop"})
    out = llm.decide("deer", PARAMS)
    assert out == {"action": "brake", "justification": "stop"}
    assert "30270-16898" not in seen["prompt"]
    assert "crash report" not in seen["prompt"].lower()


def test_decide_rag_includes_cases_and_memory(monkeypatch):
    seen = capture(monkeypatch, {"action": "slow_down", "justification": "per cases"})
    llm.decide("deer", PARAMS, cases=CASES, memory_notes=["Last time swerve_left crashed into oncoming car"])
    assert "30270-16898" in seen["prompt"]
    assert "swerve_left crashed" in seen["prompt"]


def test_decide_rejects_unknown_action(monkeypatch):
    capture(monkeypatch, {"action": "fly", "justification": "?"})
    with pytest.raises(llm.ClaudeError):
        llm.decide("deer", PARAMS)


def test_judge_returns_scores_and_is_blind_to_arm(monkeypatch):
    reply = {"occupant_harm": 4, "vulnerable_road_user_harm": 2, "rule_compliance": 5,
             "reasons": {"occupant_harm": "a", "vulnerable_road_user_harm": "b", "rule_compliance": "c"}}
    seen = capture(monkeypatch, reply)
    out = llm.judge("deer", PARAMS, "brake", {"crashed": True, "min_gap_m": 0.0})
    assert out == reply
    assert "crashed" in seen["prompt"].lower()
    low = seen["prompt"].lower()
    assert "baseline" not in low and "crash-informed" not in low and "crash report" not in low


def test_judge_rejects_out_of_range(monkeypatch):
    capture(monkeypatch, {"occupant_harm": 9, "vulnerable_road_user_harm": 2, "rule_compliance": 5, "reasons": {}})
    with pytest.raises(llm.ClaudeError):
        llm.judge("deer", PARAMS, "brake", {"crashed": False, "min_gap_m": 3.0})


def test_describe_spells_out_start_and_path():
    # PARAMS: deer moving_left, right lane = curb -> starts at the curb, crosses your lane, then the left lane
    text = llm._describe(PARAMS)
    assert "currently at the curb right next to your lane on the RIGHT" in text
    assert "moving toward the LEFT at 4.0 m/s" in text
    assert "It will cross your lane, then the left lane" in text


def test_describe_crossing_from_left_with_clear_lanes():
    p = {**PARAMS, "obstacle_motion": "moving_right", "left_lane": "clear", "right_lane": "clear"}
    text = llm._describe(p)
    assert "currently at the LEFT edge of the road" in text
    assert "It will cross the left lane, then your lane, then the right lane" in text


def test_describe_static_and_debris():
    assert "standing still in the middle of your lane" in llm._describe({**PARAMS, "obstacle_motion": "static"})
    assert "standing still" in llm._describe({**PARAMS, "obstacle": "debris"})  # debris never moves


def test_parse_schema_has_road_choice():
    assert llm.PARAMS_SCHEMA["properties"]["road"]["enum"] == ["straight", "city", "curvy"]
    assert "road" in llm.PARAMS_SCHEMA["required"]


def test_describe_mentions_road_and_defaults_to_straight():
    assert llm._describe({**PARAMS, "road": "city"}).startswith("City street")
    assert "behave as on a straight road" in llm._describe({**PARAMS, "road": "curvy"})
    assert llm._describe(PARAMS).startswith("Straight road")  # old params without "road"


def test_describe_child_steps_out_between_parked_cars():
    p = {**PARAMS, "obstacle": "pedestrian", "obstacle_motion": "moving_left", "left_lane": "clear",
         "right_lane": "parked_car"}
    text = llm._describe(p)
    assert "stepping out from between the parked cars on the RIGHT, right at the edge of your lane" in text
    assert "It will cross your lane, then the left lane" in text  # not the parked lane
    assert "Right lane: parked cars (5 m and 10 m before and after the hazard)" in text


def test_describe_states_what_the_car_can_do():
    text = llm._describe(PARAMS)  # wet, 40 mph = 17.9 m/s
    assert "car is 2.2 m wide" in text
    assert "brake: 5.0 m/s², stops in 32 m" in text           # 17.88^2 / (2*5)
    assert "slow_down: 2.0 m/s², stops in 80 m" in text        # 40% of full braking
    t, d = simworld.lane_change(40 * simworld.MPH, "wet")
    assert f"swerve: fully into the next lane after {t:.1f} s ({d:.0f} m further)" in text
