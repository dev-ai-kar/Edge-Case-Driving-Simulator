import numpy as np
import pandas as pd

import rag


def test_load_cases_one_row_per_report_with_text():
    df = rag.load_cases()
    assert df["report_id"].is_unique
    assert len(df) == 1745
    assert df["doc"].str.len().min() > 0
    assert df["doc"].str.contains("Crash with:").all()


def test_load_cases_keeps_latest_version(tmp_path):
    csv = tmp_path / "mini.csv"
    pd.DataFrame({
        "Report ID": ["A", "A", "B"],
        "Report Version": [1, 2, 1],
        "Narrative": ["old", "new", ""],
    }).to_csv(csv, index=False)
    df = rag.load_cases(csv)
    assert len(df) == 2
    assert "new" in df.set_index("report_id").loc["A", "doc"]
    assert df.set_index("report_id").loc["B", "doc"]  # empty narrative still gives text


def _fake_index(monkeypatch):
    import uuid
    import chromadb
    col = chromadb.EphemeralClient().create_collection(f"t{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"})
    col.add(ids=["r0", "r1", "r2", "r3"], documents=["d0", "d1", "d2", "d3"],
            embeddings=np.eye(4, dtype=np.float32).tolist(),
            metadatas=[{"group": "animal", "wet": 1, "night": 1}, {"group": "vehicle", "wet": 0, "night": 0},
                       {"group": "vehicle", "wet": 0, "night": 0}, {"group": "vru", "wet": 1, "night": 0}])
    monkeypatch.setattr(rag, "build_index", lambda force=False: col)
    monkeypatch.setattr(rag, "embed", lambda texts: np.array([[0.1, 0.0, 0.9, 0.3]], dtype=np.float32))


def test_retrieve_sorted_top_k(monkeypatch):
    _fake_index(monkeypatch)
    out = rag.retrieve("anything", k=3)
    assert [c["report_id"] for c in out] == ["r2", "r3", "r0"]
    assert out[0]["score"] >= out[1]["score"] >= out[2]["score"]


def test_rerank_follows_claude_order_and_drops_unknown(monkeypatch):
    cases = [{"report_id": f"r{i}", "doc": f"d{i}", "score": 1.0} for i in range(5)]
    fake = {"ranked": [{"report_id": "zzz", "why": "bad"},
                       {"report_id": "r3", "why": "a"},
                       {"report_id": "r1", "why": "b"},
                       {"report_id": "r4", "why": "c"},
                       {"report_id": "r0", "why": "d"}]}
    monkeypatch.setattr(rag.llm, "ask_claude", lambda *a, **k: fake)
    out = rag.rerank("q", cases, n=3)
    assert [c["report_id"] for c in out] == ["r3", "r1", "r4"]
    assert out[0]["why"] == "a"


def test_rerank_pads_with_retrieval_order_if_claude_returns_too_few(monkeypatch):
    cases = [{"report_id": f"r{i}", "doc": f"d{i}", "score": 1.0} for i in range(5)]
    monkeypatch.setattr(rag.llm, "ask_claude", lambda *a, **k: {"ranked": [{"report_id": "r2", "why": "x"}]})
    out = rag.rerank("q", cases, n=3)
    assert [c["report_id"] for c in out] == ["r2", "r0", "r1"]


def test_load_cases_features_from_real_csv():
    df = rag.load_cases()
    assert (df["group"] == "animal").sum() == 17
    assert set(df["group"]) <= {"animal", "vru", "vehicle", "fixed", "other"}
    assert set(df["wet"]) <= {0, 1} and set(df["night"]) <= {-1, 0, 1}


def test_night_parsing():
    assert rag._night("22:04") == 1 and rag._night("05:30") == 1
    assert rag._night("14:50") == 0 and rag._night("") == -1


def test_retrieve_with_features_always_includes_same_group(monkeypatch):
    _fake_index(monkeypatch)  # query vector is far from r0, the only animal case
    assert "r0" not in [h["report_id"] for h in rag.retrieve("deer at night", k=2)]  # plain search misses it
    feats = {"obstacle": "deer", "surface": "wet", "night": True, "ego_speed_mph": 40, "summary": "deer"}
    out = rag.retrieve("deer at night", k=2, features=feats)
    assert "r0" in [h["report_id"] for h in out]  # group filter guarantees it
    assert len(out) == 2                          # topped up from other groups
    assert out == sorted(out, key=lambda h: -h["score"])
    r0 = next(h for h in out if h["report_id"] == "r0")
    assert abs(r0["score"] - (0.1 / np.linalg.norm([0.1, 0, 0.9, 0.3]) + 0.16)) < 1e-3  # group+wet+night boosts


def test_retrieve_with_features_handles_empty_group(monkeypatch):
    _fake_index(monkeypatch)
    feats = {"obstacle": "debris", "surface": "dry", "night": False, "summary": "x"}  # no "fixed" cases
    out = rag.retrieve("debris", k=2, features=feats)
    assert len(out) == 2


def test_feature_query_matches_doc_shape():
    q = rag.feature_query("deer crosses", {"obstacle": "deer", "surface": "wet", "night": True, "ego_speed_mph": 45})
    assert q.startswith("Crash with: Animal") and "Rain" in q and "night" in q
