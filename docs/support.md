# Replaying the live and recent-baseline comparisons

These analyses start at de-identified task-level scores or resource counters.
They recompute the reported statistics rather than reading the reference
tables as output. They do not rerun any agent, embedding model, likelihood
scorer, or judge. No accounts, API keys, GPUs, or network access are required.
Run the commands from the repository root (Python, NumPy, and pandas required).

```sh
python support/replay.py --section live --intervals --output live.csv
python support/replay.py --section recent --intervals --output recent.csv
```

Omit `--intervals` for a quick point-estimate check, or pass, e.g.,
`--section recent --method TRACER-Local --budgets 4 8 16 --intervals`.
Each command checks its computed output against the frozen numeric references
before writing; it refuses to overwrite an existing output. Percentages are
not rounded before comparison. AUPR is non-interpolated average precision,
with failure as the positive class.

## Table 3 and Appendix J: 999 completed Fixed/Adaptive pairs

`data/support/live_pairs.csv.gz` contains one row per completed pair. The
quality fields are two risk scores evaluated on the **same ordered Fixed
pool**, with its full-16 failure flag. Tokens (input plus output) and tool-call
counters are from the separately executed, observed policy arms. Neither
replay lengths nor replay runtime are used to infer measured cost.

- **DBBench:** 300 Qwen and 300 Gemma pairs. Draw 10,000 paired bootstrap
  samples, stratified within each backbone by acquisition cohort and public
  operation route (encoded jointly as an integer). Intervals are percentile
  intervals.
- **WebShop:** 199 Qwen and 200 Gemma pairs. One Qwen task did not finish both
  arms after a context-limit rejection and its retry; it is not scored or
  imputed. Draw 10,000 paired bootstrap samples of the completed tasks within
  backbone. Intervals are basic bootstrap intervals.
- Quality differences are **Adaptive minus Fixed**, in percentage points.
  Cost savings are **100 times one minus the ratio of the summed Adaptive
  costs to the summed Fixed costs**; this is not the mean of task-level
  percentage savings. Both arms and all measures share the task draws.
- For each dataset/backbone, the replay verifies six quality statistics (two
  absolute scores and their paired difference for each metric) and four cost
  statistics. The Fixed-16 cost comparison recomputes the generation-token
  and tool-call columns of Table 57, as well as the savings in Table 3. The
  extra Fixed-12 comparison uses the first 12 records of each measured
  Fixed-16 arm; it is **not** a new live Fixed-12 policy or latency measurement.
  Table 58's instrumented timing and NLI counters are not recomputed here.

## Appendix K, Tables 59–60: nine recent agent-UQ adaptations

The nine `.csv.gz` files named for methods contain, at each budget in
2, 3, 4, 6, 8, 12, 16, the fixed full-16 failure flag, TURF-Fixed score,
and comparator score. The WebShop inputs are from the fixed-request archive
and use no explicit severity term in the TURF score. Each method has its
own task intersection, held fixed across its budgets; these are not nine
comparisons on the main benchmark's single 6,854-record cohort. For example,
Progress Advantage only has matching base/policy models for Qwen and Gemma.

Within an environment, task ordinals are assigned once across settings and
methods (not independently per cell). A setting is one environment, backbone,
and seed. Calculate AUROC and AUPR **within each setting** and average across
settings with equal weight. The signed difference is **TURF-Fixed minus
baseline**, in percentage points.

The 5,000 pointwise paired bootstrap draws use the full environment task-ID
sampling frame (`sampling_frames.csv`), then select each supported subset.
The same task multiplicities are carried across arms, settings, and budgets.
Do not bootstrap individual rollout rows, pool datasets into one ROC curve,
or recompute the empirical reference ranks during these resamples. A missing
bound means fewer than 95% of replicates were defined.

`recent_reference.csv` covers four environment-specific summaries plus their
four-environment macro aggregate, seven budgets, two metrics, and nine methods
(630 rows). Tables 59–60 display only the macro rows at budgets 4, 8 and 16.
These reference tables are used only for numerical verification.

`support/recent_inputs.py` also exposes the label-free scoring stage for two
adaptations, for use with your own ordered rollouts:

- **AgentUQ–Obs-NLL:** pass the generating backbone's chosen-token log
  probabilities for each observed tool response to `observation_nll`; then
  apply `mean_prefix` to the resulting rollout totals. This is a sum over
  observation tokens followed by a mean over rollouts, not a token-normalized
  loss. Obtaining those inputs requires the observation-rescoring prompt
  builder and native-backbone inference.
- **TER–NativeJudge:** use `equivalence_flag` on the final JSON response for
  each comparison of rollout zero with a later rollout; use `ter_prefix` on
  the resulting ordered sequence. The numeric confidence must be valid but
  is not a weight. Obtaining the judgments requires the trajectory-pair
  prompts and the generating backbone acting as judge.

Neither function generates model outputs. The release contains comparator
scores, not raw judge conversations or token-level model caches. For the
other comparisons, replay begins with the saved task scores: it does not
run, for example, the TRACER embedding and scoring pipeline.

## Appendix R, Tables 75–77: alternative DBBench target

```sh
python support/db_majority.py --intervals --output db_majority.csv
```

This reuses the main panel's 2,698 matched DBBench records, scalar scores and
5,000 stored task-ID bootstrap resamples. Only the evaluation label changes.
The alternative label is a failure if fewer than eight of the 16 executions
succeeded; for an 8–8 tie it is a failure if the first execution failed.
The data contain the number of official successes and the first execution's
flag, sufficient to reconstruct this label without releasing a single answer
or query. The program verifies 33 ties and 141 changed labels. It recomputes
all 64 metric entries in the three tables, including the five-cap mean
and paired basic bootstrap limits. The first two tables contrast execution
buckets with final-response buckets; the last contrasts TURF-Fixed with SGD.
