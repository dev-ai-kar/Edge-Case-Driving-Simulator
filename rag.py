"""Step 2 - RAG: embed NHTSA crash reports (OpenAI) into ChromaDB, retrieve top-k, rerank with Claude to top-n."""
import json
from pathlib import Path

import chromadb
import numpy as np
import pandas as pd

import llm
from config import CSV_PATH, DATA_DIR, EMBED_MODEL, RERANK_MODEL, openai_key

CHROMA_DIR = DATA_DIR / "chroma"
COLLECTION = "nhtsa_cases"

WEATHER = ["Clear", "Snow", "Cloudy", "Partly Cloudy", "Fog/Smoke/Haze", "Rain", "Severe Wind", "Dust Storm"]
ROADWAY = ["Degraded Surface", "Missing/Degraded Marking", "Traffic Incident", "Wet Surface Condition", "Work Zone"]


def _flags(row: pd.Series, prefix: str, names: list[str]) -> str:
    hits = [n for n in names if str(row.get(f"{prefix}{n}", "")).strip().upper() == "Y"]
    return ", ".join(hits) or "not reported"


def _doc(row: pd.Series) -> str:
    def g(col):
        v = str(row.get(col, "") or "").strip()
        return v if v and v.lower() != "nan" else "unknown"
    narrative = g("Narrative")[:1500]
    return (f"Crash with: {g('Crash With')} | Weather: {_flags(row, 'Weather - ', WEATHER)} | "
            f"Roadway: {g('Roadway Type')} | Surface: {_flags(row, 'Roadway-', ROADWAY)} | "
            f"Speed: {g('SV Precrash Speed (MPH)')} mph | SV movement: {g('SV Pre-Crash Movement')} | "
            f"Other party movement: {g('CP Pre-Crash Movement')} | Injury: {g('Highest Injury Severity Alleged')} | "
            f"Company: {g('Reporting Entity')} | Narrative: {narrative}")


def load_cases(csv_path: Path = CSV_PATH) -> pd.DataFrame:
    """One row per Report ID (latest Report Version), with a `doc` text to embed."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8", encoding_errors="replace")
    df["_ver"] = pd.to_numeric(df.get("Report Version", 0), errors="coerce").fillna(0)
    df = df.sort_values("_ver").drop_duplicates("Report ID", keep="last")
    out = pd.DataFrame({"report_id": df["Report ID"].values,
                        "doc": [_doc(r) for _, r in df.iterrows()]})
    return out.reset_index(drop=True)


def embed(texts: list[str]) -> np.ndarray:
    """OpenAI embeddings, L2-normalised so dot product = cosine similarity."""
    from openai import OpenAI
    # gzip only: Anaconda's old Brotli 1.0.9 breaks httpx2's brotli decoder.
    client = OpenAI(api_key=openai_key(), default_headers={"Accept-Encoding": "gzip, deflate"})
    vecs = []
    for i in range(0, len(texts), 100):
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts[i:i + 100])
        vecs.extend(d.embedding for d in resp.data)
    arr = np.array(vecs, dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


_collection = None


def build_index(force: bool = False):
    """Return the Chroma collection, embedding and adding all cases if it is empty or incomplete."""
    global _collection
    if _collection is not None and not force:
        return _collection
    col = get_collection()
    df = load_cases()
    if force or col.count() != len(df):
        if col.count():
            col.delete(ids=col.get(include=[])["ids"])
        vecs = embed(df["doc"].tolist())
        for i in range(0, len(df), 500):
            part = df.iloc[i:i + 500]
            col.add(ids=part["report_id"].tolist(), documents=part["doc"].tolist(),
                    embeddings=vecs[i:i + 500].tolist())
    _collection = col
    return col


def retrieve(query: str, k: int = 40) -> list[dict]:
    col = build_index()
    res = col.query(query_embeddings=embed([query]).tolist(), n_results=k, include=["documents", "distances"])
    return [{"report_id": rid, "doc": doc, "score": 1.0 - dist}
            for rid, doc, dist in zip(res["ids"][0], res["documents"][0], res["distances"][0])]


RERANK_SYSTEM = ("You rank real autonomous-vehicle crash reports by how useful they are for deciding what an AV "
                 "should do in a new driving scenario. Prefer reports with the same hazard type, conditions "
                 "(night, weather, surface) and maneuver. Be strict and brief.")

RERANK_SCHEMA = {
    "type": "object",
    "properties": {"ranked": {"type": "array", "items": {
        "type": "object",
        "properties": {"report_id": {"type": "string"}, "why": {"type": "string"}},
        "required": ["report_id", "why"]}}},
    "required": ["ranked"],
}


def rerank(query: str, cases: list[dict], n: int = 3) -> list[dict]:
    """Claude (Haiku) picks the n most relevant cases; pad with retrieval order if it returns too few."""
    listing = "\n\n".join(f"[{c['report_id']}] {c['doc'][:900]}" for c in cases)
    prompt = (f"Scenario: {query}\n\nCandidate crash reports:\n{listing}\n\n"
              f"Return the {n} most relevant report_ids, best first, each with a one-sentence reason.")
    ranked = llm.ask_claude(prompt, RERANK_SCHEMA, system=RERANK_SYSTEM, model=RERANK_MODEL)["ranked"]
    by_id = {c["report_id"]: c for c in cases}
    out, seen = [], set()
    for r in ranked:
        rid = r.get("report_id")
        if rid in by_id and rid not in seen:
            out.append({**by_id[rid], "why": r.get("why", "")})
            seen.add(rid)
    for c in cases:
        if len(out) >= n:
            break
        if c["report_id"] not in seen:
            out.append({**c, "why": "(retrieval order)"})
            seen.add(c["report_id"])
    return out[:n]


def search(query: str, k: int = 40, n: int = 3) -> list[dict]:
    return rerank(query, retrieve(query, k), n)


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "deer crosses at night in rain"
    for c in search(q):
        print(json.dumps({"id": c["report_id"], "score": round(c["score"], 3), "why": c["why"],
                          "doc": c["doc"][:300]}, indent=1))
