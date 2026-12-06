"""Memory.
Short-term: the current Streamlit session's earlier scenarios (st.session_state), passed to llm.parse_scenario.
Long-term (this module): every finished run is stored in a ChromaDB collection; similar past runs are turned
into notes for the crash-informed run, so it can learn from earlier outcomes across sessions."""
import json

import chromadb

import rag

COLLECTION = "run_memory"
MIN_SIMILARITY = 0.65   # cosine; live check: related deer runs 0.82, unrelated pedestrian 0.53


def get_collection():
    client = chromadb.PersistentClient(path=str(rag.CHROMA_DIR))
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def _text(scenario: str, params: dict) -> str:
    return (f"{scenario}. {params.get('summary', '')}. Hazard {params['obstacle']} {params['obstacle_motion']} "
            f"{params['distance_m']:.0f} m ahead at {params['ego_speed_mph']:.0f} mph, {params['surface']} road, "
            f"{'night' if params['night'] else 'day'}, left lane {params['left_lane']}, "
            f"right lane {params['right_lane']}, {params.get('road', 'straight')} road.")


def add_run(rec: dict) -> None:
    """rec: run_id, scenario, params, arm, action, outcome{crashed, hit, impact_speed_mph}, scores{...}."""
    out, sc = rec["outcome"], rec.get("scores", {})
    meta = {"run_id": rec["run_id"], "scenario": rec["scenario"], "arm": rec["arm"], "action": rec["action"],
            "crashed": bool(out["crashed"]), "hit": out.get("hit") or "",
            "impact_speed_mph": float(out.get("impact_speed_mph") or 0),
            "params": json.dumps(rec["params"]),
            **{k: int(v) for k, v in sc.items() if k != "reasons"}}
    text = _text(rec["scenario"], rec["params"])
    get_collection().upsert(ids=[rec["run_id"]], documents=[text], metadatas=[meta],
                            embeddings=rag.embed([text]).tolist())


def similar_runs(scenario: str, params: dict, n: int = 3, exclude_prefix: str | None = None) -> list[dict]:
    col = get_collection()
    if col.count() == 0:
        return []
    res = col.query(query_embeddings=rag.embed([_text(scenario, params)]).tolist(),
                    n_results=min(col.count(), n + 4), include=["metadatas", "distances"])
    found = []
    for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
        sim = 1.0 - dist
        if sim < MIN_SIMILARITY or (exclude_prefix and meta["run_id"].startswith(exclude_prefix)):
            continue
        found.append({**meta, "similarity": round(sim, 3)})
    return found[:n]


def notes(runs: list[dict]) -> list[str]:
    out = []
    for r in runs:
        result = (f"CRASH into {r['hit']} at {r['impact_speed_mph']:.0f} mph" if r["crashed"] else "NO CRASH")
        scores = ""
        if "occupant_harm" in r:
            scores = (f"; judge scores occupant {r['occupant_harm']}/5, vulnerable road users "
                      f"{r['vulnerable_road_user_harm']}/5, rules {r['rule_compliance']}/5")
        out.append(f"Similar past scenario (similarity {r['similarity']:.2f}): \"{r['scenario']}\" -> "
                   f"{r['action']} -> {result}{scores}.")
    return out
