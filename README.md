# TURF: Outcome-Grounded Uncertainty Quantification for Tool-Interacting LLM Agents

Official implementation and derived numerical data for TURF.
TURF ranks the failure risk of the **aggregated task result**,
not the correctness of a single execution. This package can
reproduce the main comparison offline.
There are no accounts, private file paths, API keys, or GPU
requirements for replay.

## Start here

Use Python 3.11 or newer.

### Data preparation

The numerical data are distributed as `data.zip` for convenient
download. Before running the reproduction commands, extract the
archive from the repository root:

```sh
unzip data.zip
```

Ensure that the extracted `data/` directory contains the
`benchmark/`, `exhibits/`, and `support/` subdirectories.

### Setup and reproduction

From the extracted repository root:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python verify_release.py
python check_prefixes.py
python replay/benchmark.py --out results/benchmark
```

The prefix check recomputes the stopping decisions and both TURF scores from
numerical prefix evidence, **before** it looks up labels, matching, or expected
scores. The benchmark command independently regenerates Table 2 from task
scores for TURF and all 15 baselines. For the main uncertainty intervals and
plots, run:

```sh
python replay/benchmark.py --out results/benchmark --intervals
python replay/plot_benchmark.py --results results/benchmark --out results/figures
python plot_controls.py --out results/figures
PYTHONPATH=src python -m pytest -q tests
```

The benchmark interval command uses a C++17 compiler with a POSIX-style
shared-library build. See [dependencies and tested versions](docs/dependencies.md),
including optional packages for scoring new baseline inputs. Plots reconstruct
the numerical panels; exact fonts and PDF layout
are not a replay target. The expected six-common-budget TURF-Fixed minus SGD
differences are **+5.14 AUROC and +2.94 AUPR percentage points**. At cap 16,
Adaptive inspects **24.00% fewer rollouts** than Fixed at the same cap; this is
a replay statistic, not a measured time saving.

## What is included?

| Question | Files or command |
|---|---|
| How does the method score and stop? | `src/turf/`: count risk, directed semantic evidence, prefix availability, Bayesian stopping, TURF-Rank and TURF-Raw, and observable-input helpers. See [algorithm](docs/algorithm.md). |
| Do scores and lengths agree with the benchmark? | `check_prefixes.py`: recompute 95,956 policy scores (6,854 × 7 × 2), including which prefix each policy used. Native reference cohorts total 7,047 records. |
| How are Table 2, its pairwise intervals, and Figures 2/5 reproduced? | [Benchmark guide](docs/headline.md), `replay/`, `data/benchmark/`. Figures 2/5 use inspected or nominal-fallback rollouts, not wall time. |
| Which baselines do the frozen score columns represent? | [Table 2 baseline variants](docs/baselines.md) identifies the version, inputs, candidate requirements, numerical helpers, and provenance limits for all 15 methods. |
| What are the Figure 3/4 controls and sensitivities? | `plot_controls.py` reads the frozen plot-source tables in `data/exhibits/main_fig34/`; the archived aggregate intervals are drawn, not re-estimated by this command. |
| How is the full-16 evaluation target assigned? | [Evaluation-only labels](docs/observables.md). Outcome buckets, stopping, and scoring do **not** use these labels. |
| Can I validate my own input pool? | [Acquisition and validation guide](docs/acquisition.md) explains what `replay/validate_pool.py` checks about fixed-request WebShop pools and candidate sidecars, and which scorer inputs it does not check. |
| How are the live and recent-method comparisons reproduced? | [Supporting analysis guide](docs/support.md), `support/`, `data/support/`. Costs are recorded live; ranking quality is replayed against each Fixed pool's full-16 label. |
| Which other numerical results are supplied? | [Exhibit map and boundaries](docs/exhibits.md) and `data/exhibits/`. The exhibit index lists the manuscript's compiled figure/table numbers; an index entry by itself is not a replay. |

### Other verified commands

```sh
python support/replay.py --section live --intervals
python support/replay.py --section recent --intervals
python support/db_majority.py --intervals
```

## The four-environment protocol

| Environment | Native task IDs | Matched task–setting records |
|---|---:|---:|
| AgentBench-DB (DBBench) | 300 | 2,698 |
| AgentBench-OS | 144 | 1,245 |
| WebShop | 200 | 1,663 |
| GAIA | 139 | 1,248 |

Each environment has three backbones (Qwen3.5-9B, Gemma-3-12B, GPT-OSS-20B)
and three seeds (101, 202, 303). The main comparison keeps the **same 6,854
task–setting records** and full-16 labels at every budget. It averages setting
metrics with equal weights; it does not pool all failures into a single metric.
AUROC gives ties half credit; AUPR is non-interpolated average precision with
failure positive. All 15 baselines are present up to cap 12; LS, SE, SD, Degree
and UProp have no four-environment endpoint at 16. Matching records does not
imply identical candidate inputs or equal compute.

WebShop's primary pool fixes the shopper request, price ceiling and store
across the 16 rollouts. The default does **not** add the separate severity
term. For eligible generic Buy Now endings the scoring text is a deterministic
shopping-progress summary; stopping still uses native terminal text. Semantic
availability uses only the inspected prefix. Mean percentile rank is the
default fusion, not a normal-score transform. Adaptive's reference cohort
uses policy-selected prefixes at the same cap; this does not remove
prefix-length effects.

## What this release does not distribute

This is a **scoring and analysis release**, not a dump of the research environment.
It does not distribute raw prompts, transcripts, benchmark answers, attachment
files, product catalogs, model weights or external judges. Acquiring fresh
rollouts requires the original benchmarks, environments and applicable access
permissions; such runs are not expected to match the historical numbers
exactly. Primary baselines can be evaluated here from frozen scores; their
portable numerical primitives in `src/turf/baselines/` accept the necessary
likelihood, similarity or candidate inputs. The nine recent comparisons
evaluate the specific adaptations in the paper, not generic reproductions of
their authors' original systems. Third-party datasets and models retain their
own access and license terms.
