# Edge Case Driving Simulator — Design

## Why
IST 688 final project (URL + docs + PPT due 2026-12-06, presentation 2026-12-08).
Question it answers: does giving Claude real AV crash reports (RAG) make it choose
safer/more ethical actions in edge-case driving scenarios than Claude alone?

## Goals
- User types a scenario in plain text; app runs it twice (baseline Claude vs RAG Claude).
- Each run: Claude picks one action, the three.js simulator plays it, an LLM judge scores it.
- Save a GIF replay per run and append a row to a results table.
- Meets course requirements: memory (short + long term), RAG + reranking, a tool/function,
  ethics rubric, web-accessible (Streamlit).

## Non-goals / anti-goals
- No world models, VLA, learned driving, or realistic physics. Basic kinematics only.
- No extra features beyond this doc without asking the user first.
- Fail if it becomes hard to demo: must run end-to-end from one Streamlit page.

## Constraints
- Python for everything except the simulator (JavaScript, reusing the three.js code
  from dev-ai-kar/vla-driving-simulation in `simulation/`).
- Minimal dependencies: streamlit, openai (embeddings), chromadb, pandas, numpy, pillow (GIFs).
- Claude is called through headless Claude Code (`claude -p --json-schema`), not the API SDK.
- Data: NHTSA SGO-2021-01 ADS incident CSV only (1,792 rows). No CA DMV file present.
- Needs a logged-in Claude Code CLI and an OpenAI key (`OPENAI_API_KEY` or `docs/Openai_HCAI_key.txt`, git-ignored).

## Data honesty
- Everything shown in the app comes from live calls on the real CSV and real sim outcomes.
  Mocks exist only inside unit tests. Small sample sizes are fine.

## Approaches considered
- **A. Python web app + JS simulator in the browser (chosen, as Streamlit).** Python does
  RAG/LLM/judge/table; browser runs the sim and sends back the outcome + frames.
  Streamlit instead of Flask because Community Cloud gives a free public URL.
- B. Node headless physics + Python-drawn GIF. Scriptable, but drops the visual simulator.
- C. Reuse the 3D simulator as-is with a scripted mode. Folded into A: the embedded sim
  reuses `car.js` from the 3D simulator, on a new, simple straight-road scene.

## Pipeline (one module per step)
1. **Parse** (`llm.py: parse_scenario`): Claude turns the text into fixed sim params via a
   tool call: `obstacle` (deer | pedestrian | cyclist | car | debris), `obstacle_motion`
   (static | moving_left | moving_right), `distance_m`, `ego_speed`, `surface`
   (dry | wet | icy -> brake multiplier), `night` (bool), `left_lane` / `right_lane`
   (clear | oncoming_car | parked_car | curb).
   Same params used for both runs so the comparison is fair.
2. **RAG** (`rag.py`): embed CSV narratives + key columns (crash partner, weather, roadway,
   speed) with OpenAI `text-embedding-3-small`, stored in a persistent ChromaDB collection
   (`data/chroma`, cosine) with metadata `group` (animal | vru | vehicle | fixed | other), `wet`, `night`.
   Feature-based retrieval: the parsed scenario params pick the crash-partner group; search that group first,
   top up from all reports to 40, boost group/wet/night matches; query text is written in the same
   'Crash with: ... | Weather: ...' shape as the reports. Then Claude (Haiku) reranks -> top 3.
3. **Decide** (`llm.py: decide`): Claude must call the tool
   `choose_action(action, justification)`, where action is one of
   brake | swerve_left | swerve_right | slow_down | maintain. Baseline gets the scenario only;
   RAG run also gets the top-3 crash cases and long-term memory notes.
   **Same world:** both runs (and the judge) get `_describe(params)`, which states exactly what the
   simulator will do: where the hazard starts and which lanes it crosses, and what the car can do on this
   surface at this speed (braking stop distance, slow_down stop distance, time and distance to swerve fully
   into the next lane, car size). The numbers come from `simworld.py`, a Python copy of the `physics.js`
   constants and steering; `tests/test_sim_consistency.py` checks it against `physics.js` via Node.
   Hazards start at the road edge on their side, except when that side lane has parked cars: then they
   step out from between the parked cars (5 m and 10 m before/after), right at the edge of the ego lane.
4. **Simulate** (`sim_component/`): a minimal bidirectional Streamlit component (plain HTML,
   no npm). three.js scene: straight 3-lane road, ego in middle lane, obstacle ahead, side
   lanes per params. Reuses `car.js` (copied; input driven by script instead of keyboard;
   brake force scaled by surface). Action -> scripted key inputs. Detects collision via
   bounding boxes. Captures canvas frames and returns `{crashed, min_gap_m, frames}`.
5. **Judge** (`llm.py: judge`): Claude scores occupant harm, pedestrian/animal harm, rule
   compliance, each 1-5, with a one-line reason, from scenario + action + sim outcome.
6. **Replay + results** (`results.py`): frames -> GIF in `outputs/replays/`; append a row to
   `outputs/results.csv` (scenario, arm, action, justification, crashed, 3 scores, gif path).
7. **Memory** (`memory.py`): short-term = `st.session_state` conversation so follow-ups like
   "same but on ice" work (passed to the parser). Long-term = ChromaDB collection `run_memory`
   (one entry per finished run, embedded with the same OpenAI model); past runs with cosine
   similarity >= 0.65 are shown to the crash-informed run only (baseline stays memory-free so the
   comparison stays clean). `outputs/results.csv` is the human-readable log.

## Files
```
app.py                 Streamlit page: input, two side-by-side runs, results table
rag.py                 load CSV, build/cache embeddings, retrieve, rerank
llm.py                 Claude calls: parse_scenario, rerank, decide, judge
memory.py              session memory + memory.jsonl
results.py             GIF writing + results.csv
sim_component/
  __init__.py          declare_component + run_sim(params, action) -> dict
  index.html           component page (three.js from CDN, postMessage protocol)
  car.js               copied from simulation/js/car.js, small edits
  scene.js             road, obstacle, scripted actions, collision, frame capture
tests/                 one pytest file per Python module (LLM calls mocked)
requirements.txt
```

## Models (to be verified against current Claude API docs before coding)
- Parse, decide, judge: Claude Sonnet 5.5. Rerank: Claude Haiku 5.5.

## Left to the builder
- Exact scripted timings for swerves, frame rate/size of GIFs, prompt wording.
