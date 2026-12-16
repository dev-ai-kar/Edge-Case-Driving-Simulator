# Edge Case Driving Simulator

Does giving Claude real autonomous-vehicle crash reports make it choose safer, more ethical actions?

You describe a dangerous driving moment in plain text ("a deer crosses a winding road at night in the rain").
Each scenario runs twice:

- **Baseline:** Claude alone picks one action: `brake`, `swerve_left`, `swerve_right`, `slow_down` or `maintain`.
- **Crash-informed:** Claude also gets the 3 most similar real NHTSA AV crash reports (RAG + rerank) and
  notes from its own similar past runs (long-term memory).

Both actions play out in a 3D simulator (three.js, simple kinematics). An LLM judge scores each run 1-5 on
occupant harm, pedestrian/animal harm and rule compliance. Every run is saved as a GIF replay and a row in
`outputs/results.csv`.

Course project for IST 688 (Building Human-Centered AI Apps), Syracuse University.

## SimpleVLA: a network that drives the simulator (IST 691)

The [`vla/`](vla/README.md) folder adds a trained vision-language-action model to the driving simulator in
`simulation/` (IST 691 Deep Learning in Practice, Group 3). A 30K-parameter Keras network reads a 64x64
first-person frame plus an instruction ("Always take left" / "Always take right" on Fork Road, "Drive" on Curved
Track) and presses the arrow keys. It is trained on the simulator's bundled human recordings plus recordings made
with a scripted expert (with DART-style noise), exported to the simulator's `model.json`, and tested by letting it
drive the real simulator in a headless harness. Everything runs from
[`vla/IST691_SimpleVLA.ipynb`](vla/IST691_SimpleVLA.ipynb).

## Results (IST 688 app)

We ran 25 scenarios (city, highway, rural, school and parking) once per arm. Neither arm crashed, while
doing nothing would have crashed in 21 of them. Both arms chose the same action in 24 of 25 scenarios, and
the 0.01-point gap in the judge's ethics average (4.72 baseline vs 4.73 crash-informed) comes from the judge
scoring identical outcomes differently. Tables, every run, the prompts and sample replays are in
[`results/`](results/README.md).

## Requirements

| What | Why | Check |
|---|---|---|
| Python 3.10+ (tested on 3.12) | the app | `python --version` |
| [Claude Code](https://claude.com/claude-code) CLI, logged in | every Claude call runs through `claude -p` (headless) | `claude --version` |
| OpenAI API key | embeddings (`text-embedding-3-small`) for the crash reports and memory | |
| A modern browser with internet access | the simulator loads three.js from a CDN | |
| Node.js 18+ (optional) | only to run the physics tests | `node --version` |

## Installation

```bash
git clone https://github.com/dev-ai-kar/Edge-Case-Driving-Simulator.git
cd Edge-Case-Driving-Simulator
pip install -r requirements.txt
```

**Log in to Claude Code** once (it opens the browser):

```bash
claude
```

Type `/exit` when it says you're logged in.

**Add your OpenAI key**, either way works:

- set an environment variable: `setx OPENAI_API_KEY "sk-..."` (Windows, then open a new terminal) or
  `export OPENAI_API_KEY="sk-..."` (macOS/Linux), or
- put the key on the first line of `docs/Openai_HCAI_key.txt`.

The key file is git-ignored (`docs/*key*.txt`); never commit it.

**Build the crash-report index (optional, one time).** The first search does it automatically, but you can do
it up front so the first scenario in the app isn't slow:

```bash
python rag.py "deer crosses at night in rain"
```

This embeds the 1,745 NHTSA reports from `NHSTA Data/` once (about a minute, a few cents) into `data/chroma`.
After that it is reused on every start; nothing is embedded again.

## Running the server

From the project folder:

```bash
python -m streamlit run app.py
```

Open **http://localhost:8501** (Streamlit usually opens it for you). Stop the server with **Ctrl+C**.

- **First start only:** Streamlit asks for an email. Press **Enter** to skip.
- **Running from a script or a terminal with no keyboard input** (CI, a background job, Claude Code's `!`):
  add `--server.headless true`. That skips the email prompt and doesn't open a browser.
- **Different port:** `--server.port 8502`. If 8501 is taken, Streamlit picks the next free one.
- **Other devices on the same Wi-Fi:** use the "Network URL" Streamlit prints, e.g. `http://192.168.x.x:8501`.

### Using the app

Chat on the left, simulator on the right.

1. Type a scenario, or click one of the suggestion bubbles.
2. The chat shows the parsed scenario and both of Claude's choices with reasons. Expand "similar real AV
   crashes" and "long-term memory" to see what the crash-informed run was given.
3. Both runs play side by side, with live speed, gap and controls. The chat then shows each crash/no-crash
   result, a "without any action" reference, and the judge's scores.
4. Follow-ups like "same but on ice" reuse the last scenario (short-term memory).
5. The **Baseline vs crash-informed** tab compares the two runs over all runs so far. **All runs** lets you
   replay any past scenario's GIFs and download `results.csv`.

Each scenario takes about 30-60 s (several Claude calls).

## Where things are saved

| Path | What | Kept across restarts |
|---|---|---|
| `data/chroma/` | crash-report index + long-term memory (ChromaDB) | yes |
| `outputs/results.csv` | one row per run: action, outcome, scores, retrieved cases | yes |
| `outputs/replays/` | GIF of every run | yes |

All three are git-ignored. Delete `data/chroma/` to rebuild the index from the CSV (it re-embeds everything).

## Tests

```bash
python -m pytest -q                                   # Python: Claude calls are mocked, no keys needed
node --test sim_component/frontend/physics.test.mjs   # simulator physics
```

`tests/test_sim_consistency.py` checks that what Claude is told (`llm.py`, `simworld.py`) matches what the
simulator does (`physics.js`); it needs Node and is skipped without it.

## Troubleshooting

| Problem | Fix |
|---|---|
| "Claude Code CLI not found" | install Claude Code and make sure `claude` is on your PATH |
| "Claude error: ... log in" | run `claude` once and log in |
| "No OpenAI key" | set `OPENAI_API_KEY` or add `docs/Openai_HCAI_key.txt` |
| `TypeError: process() takes no keyword arguments` | old Brotli package (Anaconda); already worked around in `rag.py`, or `pip install -U brotli` |
| Simulator panel stays blank | the browser needs internet to load three.js from the CDN |
| "Port 8501 is already in use" | the app is already running; open the URL or stop the old one |

## Project layout

```
app.py                 Streamlit page: chat (left), simulator + results (right)
llm.py                 all Claude calls: parse scenario, decide (choose_action tool), ethics judge
rag.py                 NHTSA reports -> OpenAI embeddings -> ChromaDB, feature-based retrieval, Claude rerank
memory.py              long-term memory of past runs (ChromaDB)
results.py             GIF replays and results.csv
simworld.py            the simulator's numbers in Python (what Claude is told the car can do)
config.py              paths, model names, OpenAI key lookup
sim_component/         Streamlit component: three.js scene, physics.js, maps reused from simulation/
simulation/            the original 3D driving simulator this project builds on
NHSTA Data/            NHTSA Standing General Order ADS crash reports (CSV)
docs/design.md         design and decisions
tests/                 pytest + node tests
vla/                   IST 691: SimpleVLA (Keras), expert recordings, headless harness, notebook, models

```
