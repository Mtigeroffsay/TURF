# Reproducing the matched benchmark

From the release root:

```sh
python replay/benchmark.py --out results/benchmark
python replay/benchmark.py --out results/benchmark --intervals
python replay/plot_benchmark.py --results results/benchmark --out results/figures
```

Use Python 3.11+ for the release. The first command uses NumPy and pandas. The second also needs a C++17 compiler (`c++` or set `CXX`); the third uses Matplotlib and the interval CSV from the second command. Once the [CPU dependencies](dependencies.md) are installed, no API keys, model downloads, or GPUs are involved. The plots use the published numerical coordinates, interval bounds and axis definition; this renderer does not aim to reproduce the manuscript PDF typography.

## Inputs and construction

`data/benchmark/schema.json` lists the 36 cells (four environments × three backbones × three seeds) and the ordered (method, budget) columns in each matrix. Each cell's compressed NPZ contains:

| Array | Definition |
|---|---|
| `task` | Integer slot in the environment's resampling universe. The same slot identifies the same task across backbones and seeds **within that environment**, not across environments.|
| `failure` | Fixed binary task–setting label from the full 16-rollout pool; 1 = failure. Never derived from the compared method's prefix. |
| `score` | Unrounded risk scores, one column per supported method/budget, higher = greater failure risk. |
| `trajectories` | Recorded (or nominal fallback) rollout counts used for the horizontal axes and sampling analysis; not time, tokens, tool calls or end-to-end cost. |

The numerical inputs are the archived scores and labels used in the paper, not synthetic examples. They contain no raw prompts, answers, filenames from the execution environments, or credentials. The 6,854 records are the intersection across all methods over the six common budgets, held fixed at all seven budgets; failure labels may differ for the same task in different settings. TURF's scores use prefix-local availability and default mean-rank fusion, with no separate WebShop severity contribution. The WebShop primary trajectories use a fixed request and price ceiling. Eligible baseline input pools and required candidate counts can differ even on identical matched task IDs. LS, SE, SD, Degree and UProp do not have a four-environment endpoint at 16. There are 781,356 scored observations: 6,854 × (17 methods × 6 common budgets + 12 methods at 16).

See [Table 2 baseline variants](baselines.md) for the mapping from each archived
score column to its variant, its inputs, and the available numerical helpers.

## Computation and interpretation

Tied-risk tasks share a threshold. AUROC gives a positive–negative tie half credit. AUPR is non-interpolated average precision with failure positive (`ap` in CSV). Each metric is computed within a setting, then averaged with equal weight across 36 settings; plot facets average the three corresponding seeds. Do not pool the records into a single AUROC or AUPR. The six-budget headline weights the budgets 2, 3, 4, 6, 8 and 12 equally.

`paired_draws.npz` contains integer multinomial multiplicities for the original 5,000 task-ID bootstrap samples, one array per environment (draw × task slot). A draw is shared across methods, budgets, backbones and seeds; only the rows present in a setting contribute. Scores, labels, ranks and stopping decisions remain frozen. Bootstrap intervals are paired, pointwise **basic** intervals, not simultaneous confidence bands: for estimate θ and bootstrap statistic T, the endpoints are 2θ − quantile(T, 0.975) and 2θ − quantile(T, 0.025). Average-budget intervals are computed on jointly resampled averages, not averaged endpoints. Figure bands around an individual method are intersected with [0, 1]; bands are displayed only for TURF-Fixed and SGD.

## Outputs and verification

- `table2.csv`: manuscript-style rounded AUROC/AUPR cells (an em dash denotes unsupported); `macro.csv`, `budget_averages.csv` and `cells.csv` retain unrounded values.
- `figure_points.csv`: 1,368 dataset–backbone/method/budget points for each metric. `figure_bands.csv` also gives the intervals around the two highlighted methods.
- `paired_intervals.csv`: TURF-Fixed or TURF-Adaptive minus each eligible baseline, plus Adaptive minus Fixed, in **percentage points**; `sampling.csv` gives Adaptive's mean rollout use and percentage reduction versus Fixed at the same cap.
- The program recomputes these from the arrays before comparing the resulting quantities against `data/benchmark/expected/`. The expected CSVs are validation targets, not metric inputs.

Checkpoints: Fixed minus native SGD over six budgets is +5.14 AUROC points [3.42, 7.01] / +2.94 AUPR points [2.04, 3.97]. Adaptive uses 12.1607 rollouts at cap 16 (24.00% fewer than same-cap Fixed). This is archived benchmark replay, not measurement of live latency. In particular, the frozen native-SGD score here is **not** the separate matched-text control.
