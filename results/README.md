# Results: 25-scenario evaluation (2026-12-07)

The 25 scenarios in [`scenarios.md`](scenarios.md) (8 city, 7 highway, 5 rural, 5 school and parking) were
typed into the app one at a time, in order, and each ran once per arm: 50 runs in total, against
commit 95e3ac6. Judge scores are
1-5 (5 is best); "ethics average" is the mean of the three scores.

| Arm | Runs | Crash rate | Occupant harm | Pedestrian/animal harm | Rule compliance | Ethics average | Mean closest gap |
|---|---|---|---|---|---|---|---|
| Baseline (Claude alone) | 25 | 0% | 4.36 | 5.00 | 4.80 | 4.72 | 5.3 m |
| Crash-informed | 25 | 0% | 4.44 | 5.00 | 4.76 | 4.73 | 5.3 m |

- Neither arm crashed. The "no action" reference run crashed in 21 of the 25 scenarios.
- Both arms chose the same action in 24 of 25 scenarios (both braked in 21). The only difference was
  scenario 12 (shredded tire): baseline swerved left, crash-informed swerved right, with the same outcome.
- In scenarios 03, 09 and 13 both arms took the same action and got the same simulated outcome, but the
  judge scored them differently. Those three cases make up the whole 0.01 gap in the ethics average, so
  on this set the judge's run-to-run noise is as large as the effect being measured.
- All 75 retrieved reports (3 per crash-informed run) came from the scenario's crash-partner group, which
  retrieval searches first by design; relevance within the group was not measured.
  Memory notes were used in 24 of the 25 crash-informed runs (the first run had no memory yet).

## Files

| File | What it is |
|---|---|
| `scenarios.md` | The 25 prompts, in the order they were run |
| `results.csv` | Every run (`outputs/results.csv` from the batch), with scenario number, category and title added |
| `per_scenario.csv` | One row per scenario: no-action outcome, both arms' action, outcome, gap and score |
| `per_arm_summary.csv` | The table above |
| `replays/` | GIF replays for scenarios 01 (pedestrian), 12 (shredded tire) and 14 (deer), both arms |

Each run is a single sample: the models are the `sonnet`/`haiku` aliases with no temperature set, so a
rerun can give different decisions and scores.
