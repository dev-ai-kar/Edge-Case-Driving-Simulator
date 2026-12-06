# Edge Case Driving Simulator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task (user chose: build one step at a time, test each before moving on). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Streamlit app that runs a typed edge-case driving scenario twice (baseline Claude vs crash-informed Claude), plays each chosen action in a three.js simulator, judges it, and saves GIF replays plus a results table.

**Architecture:** Python modules per step (rag, llm, memory, results, app). LLM calls go through headless Claude Code (`claude -p --json-schema`). Embeddings via OpenAI embedding API. Simulator is a plain-HTML bidirectional Streamlit component reusing `simulation/js/car.js`.

**Tech Stack:** Python 3.12, streamlit, openai (embeddings only), numpy, pandas, imageio, pytest; Claude Code CLI 2.1.x; three.js 0.163.0 from CDN.

**Spec:** `docs/design.md`

## Global Constraints
- Minimal deps: streamlit, openai, numpy, pandas, imageio, pytest. Ask the user before adding anything else.
- Claude calls: `claude -p --output-format json --tools "" --strict-mcp-config --setting-sources "" --system-prompt <...> --json-schema <...> --model <alias>`; read `structured_output`.
- Models: `sonnet` for parse/decide/judge, `haiku` for rerank.
- Embedding model: `text-embedding-3-small`.
- OpenAI key: env `OPENAI_API_KEY`, else first line of `docs/Openai_HCAI_key.txt`. Never print or commit it.
- Actions exactly: `brake | swerve_left | swerve_right | slow_down | maintain`.
- Ethics rubric exactly: `occupant_harm`, `vulnerable_road_user_harm` (pedestrian/animal), `rule_compliance`, each int 1-5 (5 = best).
- Data: `NHSTA Data/SGO-2021-01_Incident_Reports_ADS.csv` only.
- No push to GitHub without asking the user.

## Review Focus
- Scenario with no close match in the data (e.g. "moose on ice") -> still returns 3 cases, no crash.
- Claude CLI missing / not logged in / returns `is_error` -> clear error message in the UI, not a stack trace.
- Duplicate report versions in CSV (1,792 rows, 1,745 IDs) -> one case per Report ID (latest version).
- Narratives with `[XXX]` redactions or empty fields -> doc text still built.
- Index cache stale/missing -> rebuilt automatically, not a crash.

---

### Task 1: RAG (embed, retrieve, rerank) + Claude CLI wrapper

**Files:**
- Create: `config.py`, `llm.py` (only `ask_claude` in this task), `rag.py`, `requirements.txt`, `.gitignore`
- Test: `tests/test_rag.py`, `tests/test_llm.py`

**Interfaces:**
- Produces:
  - `config.openai_key() -> str`
  - `llm.ask_claude(prompt: str, schema: dict, system: str, model: str = "sonnet") -> dict` (raises `llm.ClaudeError`)
  - `rag.load_cases(csv_path=CSV_PATH) -> pandas.DataFrame` (one row per Report ID, columns incl. `report_id`, `doc`)
  - `rag.build_index(force=False) -> tuple[DataFrame, np.ndarray]` cached in `data/index.npz` + `data/cases.parquet`-free CSV (`data/cases.csv`)
  - `rag.retrieve(query: str, k: int = 20) -> list[dict]` (keys: `report_id`, `doc`, `score`)
  - `rag.rerank(query: str, cases: list[dict], n: int = 3) -> list[dict]` (adds `why`)
  - `rag.search(query: str, k: int = 20, n: int = 3) -> list[dict]`

- [ ] Step 1: tests: `load_cases` dedupes to unique Report IDs and every `doc` non-empty; `retrieve` with a fake embedder returns k results sorted by score; `rerank` with mocked `ask_claude` returns n cases in Claude's order and ignores unknown ids; `ask_claude` parses `structured_output` from mocked subprocess output and raises `ClaudeError` on `is_error`.
- [ ] Step 2: run `pytest tests -v` -> FAIL (modules missing).
- [ ] Step 3: implement. Doc text = `Crash with: ... | Weather: ... | Roadway: ... | Surface: ... | Speed: ... mph | SV movement: ... | Injury: ... | Narrative: <first 1500 chars>`. Embeddings batched (100/call), L2-normalised, cosine via dot product.
- [ ] Step 4: run tests -> PASS. Then live check: build index, `search("deer crosses at night in rain")` prints 3 relevant cases.
- [ ] Step 5: `git init`, commit.

### Task 2: Parse, Decide (tool), Judge
**Files:** Modify `llm.py`; Test `tests/test_llm.py`
- Produces: `parse_scenario(text, history: list[str]) -> dict` (sim params per design), `decide(scenario, params, cases: list|None, memory_notes: list|None) -> {"action","justification"}` via a `choose_action` schema, `judge(scenario, params, action, outcome) -> {occupant_harm, vulnerable_road_user_harm, rule_compliance, reasons}`.
- Tests: schema enum enforced (invalid action -> `ClaudeError`); baseline prompt contains no crash cases; live smoke run.

### Task 3: Memory
**Files:** Create `memory.py`; Test `tests/test_memory.py`
- Produces: `add_run(record: dict)`, `similar_runs(query: str, n=3) -> list[dict]` (uses `rag` embedder), file `outputs/memory.jsonl`.

### Task 4: Simulator component
**Files:** Create `sim_component/{__init__.py,index.html,car.js,scene.js}`
- Produces: `sim_component.run_sim(params: dict, action: str, key: str) -> dict | None` returning `{crashed: bool, min_gap_m: float, frames: list[str base64 jpeg]}`.
- Test: standalone page `sim_component/index.html?test=1` plays all 5 actions; check by eye + crash flags for a static obstacle at 20 m: `maintain` crashes, `brake` on dry does not.

### Task 5: Replays + results table
**Files:** Create `results.py`; Test `tests/test_results.py`
- Produces: `save_gif(frames, path) -> str`, `append_result(row: dict) -> None` (`outputs/results.csv`), `load_results() -> DataFrame`.

### Task 6: Streamlit app
**Files:** Create `app.py`
- Wires tasks 1-5; two columns (Baseline | Crash-informed); shows retrieved cases, actions, sim, scores, GIFs, results table. Run `streamlit run app.py` and do a full scenario.

### Task 7: Deploy (ask user first)
- Push to `https://github.com/dev-ai-kar/Edge-Case-Driving-Simulator.git`; decide hosting given headless Claude needs the CLI + login on the server.
