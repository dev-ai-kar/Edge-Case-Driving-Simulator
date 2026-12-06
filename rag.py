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


# ---- structured features stored as Chroma metadata (used for filtering / boosting)

OBSTACLE_GROUP = {"deer": "animal", "dog": "animal", "pedestrian": "vru", "cyclist": "vru",
                  "car": "vehicle", "debris": "fixed"}
GROUP_LABEL = {"animal": "Animal", "vru": "Non-Motorist", "vehicle": "Passenger Car",
               "fixed": "Other Fixed Object", "other": "Other"}
BOOST = {"group": 0.10, "wet": 0.03, "night": 0.03}


def _group(crash_with: str) -> str:
    c = crash_with.strip()
    if c == "Animal":
        return "animal"
    if c.startswith("Non-Motorist") or c == "Motorcycle":
        return "vru"  # vulnerable road users
    if c in ("Other Fixed Object", "Pole / Tree"):
        return "fixed"
    if c.startswith("Other") or not c:
        return "other"
    return "vehicle"


def _night(time_str: str) -> int:
    """1 = night (19:00-05:59), 0 = day, -1 = unknown."""
    try:
        hour = int(str(time_str).split(":")[0])
    except ValueError:
        return -1
    return int(hour >= 19 or hour < 6)


def _wet(row: pd.Series) -> int:
    cols = ["Roadway-Wet Surface Condition", "Weather - Rain", "Weather - Snow"]
    return int(any(str(row.get(c, "")).strip().upper() == "Y" for c in cols))


def load_cases(csv_path: Path = CSV_PATH) -> pd.DataFrame:
    """One row per Report ID (latest Report Version): `doc` text to embed + metadata features."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8", encoding_errors="replace")
    df["_ver"] = pd.to_numeric(df.get("Report Version", 0), errors="coerce").fillna(0)
    df = df.sort_values("_ver").drop_duplicates("Report ID", keep="last")
    rows = [r for _, r in df.iterrows()]
    out = pd.DataFrame({
        "report_id": df["Report ID"].values,
        "doc": [_doc(r) for r in rows],
        "group": [_group(str(r.get("Crash With", ""))) for r in rows],
        "wet": [_wet(r) for r in rows],
        "night": [_night(r.get("Incident Time (24:00)", "")) for r in rows],
    })
    return out.reset_index(drop=True)


def _metas(df: pd.DataFrame) -> list[dict]:
    return [{"group": g, "wet": int(w), "night": int(n)} for g, w, n in zip(df["group"], df["wet"], df["night"])]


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
                    embeddings=vecs[i:i + 500].tolist(), metadatas=_metas(part))
    elif not (col.get(limit=1, include=["metadatas"])["metadatas"] or [None])[0]:
        for i in range(0, len(df), 500):  # older index without features: add metadata, no re-embedding
            part = df.iloc[i:i + 500]
            col.update(ids=part["report_id"].tolist(), metadatas=_metas(part))
    _collection = col
    return col


def feature_query(text: str, features: dict) -> str:
    """Write the query in the same 'Crash with: ... | Weather: ...' shape as the stored reports."""
    wet = features.get("surface") in ("wet", "icy")
    return (f"Crash with: {GROUP_LABEL[OBSTACLE_GROUP.get(features.get('obstacle'), 'other')]} "
            f"({features.get('obstacle')}) | Weather: {'Rain' if wet else 'Clear'} | "
            f"Surface: {'Wet Surface Condition' if wet else 'not reported'} | "
            f"Speed: {features.get('ego_speed_mph', 'unknown')} mph | SV movement: Proceeding Straight | "
            f"Time: {'night' if features.get('night') else 'day'} | Narrative: {text}. {features.get('summary', '')}")


def _hits(res: dict) -> list[dict]:
    return [{"report_id": rid, "doc": doc, "meta": meta or {}, "score": 1.0 - dist}
            for rid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0],
                                            res["distances"][0])]


def retrieve(query: str, k: int = 40, features: dict | None = None) -> list[dict]:
    """Vector search. With `features` (parsed scenario params): search the same crash-partner group first,
    top up from all reports, and boost matches on group / wet / night."""
    col = build_index()
    inc = ["documents", "metadatas", "distances"]
    if not features:
        return _hits(col.query(query_embeddings=embed([query]).tolist(), n_results=k, include=inc))

    qvec = embed([feature_query(query, features)]).tolist()
    group = OBSTACLE_GROUP.get(features.get("obstacle"), "other")
    n_group = len(col.get(where={"group": group}, include=[])["ids"])
    hits = _hits(col.query(query_embeddings=qvec, n_results=min(k, n_group), where={"group": group},
                           include=inc)) if n_group else []
    seen = {h["report_id"] for h in hits}
    if len(hits) < k:
        extra = _hits(col.query(query_embeddings=qvec, n_results=min(col.count(), k + len(hits)), include=inc))
        hits += [h for h in extra if h["report_id"] not in seen][:k - len(hits)]

    want_wet = features.get("surface") in ("wet", "icy")
    for h in hits:
        m = h["meta"]
        h["score"] += (BOOST["group"] * (m.get("group") == group)
                       + BOOST["wet"] * (want_wet and m.get("wet") == 1)
                       + BOOST["night"] * (bool(features.get("night")) and m.get("night") == 1))
    return sorted(hits, key=lambda h: -h["score"])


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


def search(query: str, features: dict | None = None, k: int = 40, n: int = 3) -> list[dict]:
    rq = f"{query} ({features['summary']})" if features and features.get("summary") else query
    return rerank(rq, retrieve(query, k, features), n)


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "deer crosses at night in rain"
    for c in search(q):
        print(json.dumps({"id": c["report_id"], "score": round(c["score"], 3), "why": c["why"],
                          "doc": c["doc"][:300]}, indent=1))
