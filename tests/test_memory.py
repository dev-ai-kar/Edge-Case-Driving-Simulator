import uuid

import chromadb
import numpy as np

import memory

PARAMS = {"obstacle": "deer", "obstacle_motion": "moving_left", "distance_m": 35, "ego_speed_mph": 40,
          "surface": "wet", "night": True, "left_lane": "clear", "right_lane": "parked_car",
          "summary": "Deer crossing at night in rain"}


def use_fake_memory(monkeypatch):
    col = chromadb.EphemeralClient().create_collection(f"m{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"})
    monkeypatch.setattr(memory, "get_collection", lambda: col)

    def fake_embed(texts):  # deterministic: deer texts point one way, pedestrian texts another
        return np.array([[1.0, 0.0] if "deer" in t else [0.0, 1.0] for t in texts], dtype=np.float32)
    monkeypatch.setattr(memory.rag, "embed", fake_embed)
    return col


def record(run_id, action, crashed, hit=None, scenario="deer crosses at night"):
    return {"run_id": run_id, "scenario": scenario, "params": PARAMS, "arm": "baseline", "action": action,
            "outcome": {"crashed": crashed, "hit": hit, "impact_speed_mph": 40 if crashed else 0},
            "scores": {"occupant_harm": 3, "vulnerable_road_user_harm": 1, "rule_compliance": 4}}


def test_add_and_find_similar_runs(monkeypatch):
    use_fake_memory(monkeypatch)
    memory.add_run(record("r1", "swerve_left", True, "deer"))
    memory.add_run(record("r2", "brake", False))
    memory.add_run({**record("r3", "brake", False, scenario="pedestrian steps out"),
                    "params": {**PARAMS, "obstacle": "pedestrian", "summary": "pedestrian"}})
    found = memory.similar_runs("deer at night", PARAMS)
    assert {r["run_id"] for r in found} == {"r1", "r2"}      # pedestrian run is not similar
    assert all(r["similarity"] >= memory.MIN_SIMILARITY for r in found)


def test_similar_runs_excludes_current_play(monkeypatch):
    use_fake_memory(monkeypatch)
    memory.add_run(record("now-baseline", "brake", False))
    assert memory.similar_runs("deer", PARAMS, exclude_prefix="now") == []


def test_similar_runs_empty_memory(monkeypatch):
    use_fake_memory(monkeypatch)
    assert memory.similar_runs("deer", PARAMS) == []


def test_notes_are_readable(monkeypatch):
    use_fake_memory(monkeypatch)
    memory.add_run(record("r1", "swerve_left", True, "deer"))
    note = memory.notes(memory.similar_runs("deer", PARAMS))[0]
    assert "swerve_left" in note and "CRASH" in note and "deer" in note
