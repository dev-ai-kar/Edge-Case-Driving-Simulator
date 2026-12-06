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
            embeddings=np.eye(4, dtype=np.float32).tolist())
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
