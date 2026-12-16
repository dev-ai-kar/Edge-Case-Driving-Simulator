# SimpleVLA: a vision-language-action model that drives the simulator

IST 691 (Deep Learning in Practice) final project, Group 3: Vaibhav Deokar, Ben Euto, Shahaan Khan,
Giordanna Rojas.

A vision-language-action (VLA) model picks an action from a camera frame plus a language instruction. We train
the simulator's own SimpleVLA (about 30K parameters) in Keras on 64x64 first-person frames and the arrow keys a
driver pressed, export it to the simulator's `model.json` format, and let it drive the browser simulator in
`simulation/` by itself:

- **Fork Road:** a tree splits the road. The camera sees the same road either way, so only the instruction
  ("Always take left" / "Always take right") decides the branch.
- **Curved Track:** a winding loop, instruction "Drive".

Everything runs from one notebook: [`IST691_SimpleVLA.ipynb`](IST691_SimpleVLA.ipynb) (Colab or local).

## Results

| Map | Training data | Train frames | Steer macro-F1 (held-out episodes) | Closed loop |
|---|---|---|---|---|
| Fork Road | human only (bundled data) | 569 | 0.20 | 0/20 told left, 0/20 told right |
| Fork Road | expert, clean | 4,186 | 0.40 | 0/20 told left, 0/20 told right |
| Fork Road | expert with noise only, same frame count as clean | 4,186 | 0.40 | 4/20 told left, 20/20 told right |
| Fork Road | expert, clean + noisy | 9,496 | 0.49 | 20/20 told left, 20/20 told right |
| Fork Road | human + clean + noisy expert | 10,065 | 0.50 | 20/20 told left, 20/20 told right |
| Curved Track | human only (bundled data) | 6,787 | 0.29 | 0/10 laps |
| Curved Track | expert, clean | 3,993 | 0.30 | 0/10 laps |
| Curved Track | human + expert (clean) | 10,780 | 0.37 | 0/10 laps |
| Curved Track | expert with noise only, same frame count as clean | 3,993 | 0.32 | 10/10 laps |
| Curved Track | expert, clean + noisy | 10,355 | 0.34 | 10/10 laps |
| Curved Track | human + clean + noisy expert | 17,142 | 0.36 | 10/10 laps |

At equal size, recordings with recovery examples (noise bursts and random starting points) took the fork from 0/40 to 24/40 and the track from 0/10 to 10/10; with the clean runs added, the fork reached 40/40. With the full fork model, swapping only the instruction from the same start pose flipped the branch in 100% of 20 pairs. A random 85/15 frame split (the original plan) puts an exact copy of 52% of the bundled track file's validation frames in training, which is why the splits here are by episode. Full numbers, figures and Grad-CAM are in the notebook and `results/`.

## What is here

| Path | What it does |
|---|---|
| `IST691_SimpleVLA.ipynb` | the whole project: data, splits, training of 11 models (data recipes), offline scores, closed-loop trials, Grad-CAM; prints its own wall-clock time |
| `data.py` | loads recordings (the simulator's JSON format) into arrays; episode split; removes duplicated frames; smoothed training targets |
| `model.py` | SimpleVLA in Keras (the browser's v1 architecture), weighted BCE, tf.data augmentation, training loop, export to `model.json`, Grad-CAM |
| `experiments.py` | the data recipes, training, offline metrics, closed-loop runs, Wilson intervals, the random-split test |
| `figures.py` | every figure in `results/figures/` |
| `harness/` | headless harness: the simulator's own car, maps and in-browser model, stepped at a fixed 1/60 s through Playwright. Records expert data and runs closed-loop trials |
| `recordings/` | our expert recordings (gzipped JSON, same format as the simulator's recorder) |
| `models/<map>_<recipe>/` | trained models: `model.keras`, `model.json` (drop it on the simulator's Autopilot panel), `history.json`, `metrics.json` |
| `results/` | offline and closed-loop results (JSON) and figures |

The bundled human recordings are downloaded on first use from the upstream simulator repository
(dev-ai-kar/vla-driving-simulation, commit 74da9d7) into `vla/.cache/` (git-ignored).

## Run it

**Notebook (Colab):** open `vla/IST691_SimpleVLA.ipynb` in Colab and choose Runtime > Run all. It clones this
repository, downloads the bundled data and trains all 11 models (a few minutes; a GPU is optional). The closed-loop
cells read the saved results in `results/closed_loop/`, because they need Node and a headless browser.

**Locally (everything, including closed loop):**

```bash
pip install -r vla/requirements.txt
cd vla/harness && npm install && npx playwright install chromium && cd ../..
python -m vla.experiments train       # 11 models, offline scores -> vla/models, vla/results
python -m vla.experiments closed      # closed-loop trials in the simulator -> vla/results/closed_loop
python -m vla.experiments split       # random frame split vs episode split
```

**Record more data** (scripted expert in the current simulator):

```bash
cd vla/harness
node run.mjs record --map fork --episodes 36 --noise 0   --every 3 --seed 11 --out ../recordings/fork_expert_clean.json
node run.mjs record --map fork --episodes 24 --noise 1.2 --every 3 --seed 12 --out fork_dart_a.json
node run.mjs record --map fork --episodes 48 --noise 1.2 --every 3 --seed 13 --random-start 1 --start-speed 12 --lateral 2.5 --heading 0.3 --out fork_dart_b.json
```

`--noise` is the DART rate (wrong-key bursts per second); the label is always the expert's intended key.

**Try a trained model in the simulator:** run `python -m http.server 3000` in `simulation/`, open
http://localhost:3000, pick the map, switch to Inference, drop `vla/models/fork_full/model.json` (or
`track_full`) on the panel and press Start Autopilot; on Fork Road the instruction menu picks the branch. The
reported results come from the harness, which runs the same model code with a fixed 1/60 s step; the live page
steps on the browser's clock, so a slow machine (low frame rate) can drive differently.

## Tests

```bash
python -m pytest -q tests/test_vla_export.py tests/test_vla_data.py
```

`test_vla_export.py` runs the exported `model.json` through the simulator's own JavaScript (Node) and checks it
matches Keras to 1e-4; it is skipped without Node.

## Notes

- The architecture is the browser's v1 SimpleVLA, unchanged. Keras's `padding="same"` pads stride-2 convolutions
  differently from the browser code, so the model uses explicit `ZeroPadding2D(1)` + `valid` convolutions.
- Fork instruction ids follow the simulator's menu (0 = left, 1 = right). The bundled fork file numbers them the
  other way round, so instructions are read from their text.
- The bundled Fork Road frames come from an older version of the fork map; the bundled Curved Track file repeats
  frames (16,502 rows, 10,109 distinct images). See the notebook's data section.
