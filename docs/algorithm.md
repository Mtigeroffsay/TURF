# From observations to an uncertainty score

TURF estimates risk for the **aggregated task result**, not the first execution. It never reads the evaluation label when scoring or stopping. The stable task ID is needed for reproducible WebShop Monte Carlo draws. Do not replace that ID before computing WebShop count risk.

## Interface

The commands below assume `src` is on `PYTHONPATH`. The numerical core needs NumPy and SciPy; it does not need a GPU or a model server.

```python
from turf import project, from_cache, score_cell

# Each group contains the observed trajectories for one task in a setting.
# lookup(left, right) returns the saved directed NLI probabilities
# [contradiction, neutral, entailment] for two exact question-conditioned texts.
records = [
    from_cache(project("webshop", stable_id, rollouts), lookup)
    for stable_id, rollouts in rollout_groups
]
result = score_cell(records, 8, environment="webshop", policy="Adaptive")
rank, raw, lengths = result["rank"], result["raw"], result["used"]
```

This is example wiring, not a downloader: `rollout_groups` and `lookup` must be supplied by the caller for their own replay. Select a single environment, backbone, seed, cap and policy per reference setting. Form ranks on the entire reference setting **before** restricting outputs to the shared comparison records. Ranking only the matched subset, or ranking all environments together, changes the benchmark. For a frozen disjoint reference, the ECDF utility in `turf.numerics.external_percentile` is provided; the reported primary ranks include the query.

## Observable inputs

| Environment key | Bucket used for the count view | Text used for the semantic view |
|---|---|---|
| `dbbench` | Read: stored normalized answer with explicit missing/error outcomes. Write: saved database-state signature when available, else operation/status fallback. The historical adapter uses the supplied read/write flag; it does not infer this from an unannotated user request. | Native terminal response |
| `os` | Answer canonicalized with its supplied task schema, with explicit invalid/missing outcomes. | Native terminal response |
| `gaia` | Case-folded, whitespace-normalized answer or a missing-answer bucket. | Native terminal response |
| `webshop` | Purchase/status pattern from visible request coverage, selected options and price status; nonpurchase fallbacks. All comparisons use the fixed shopper request. No extra severity-rank term. | Native terminal response unless the linked, executed checkout is the generic `click[buy now]`; then the deterministic shopping-progress summary |

`project` expects the benchmark-style trajectory dictionaries: a prompt, optional final answer, step list and metadata. The step's chosen-output fields determine whether a terminal response is usable. When hard finalization was used or no final answer is present, the rule may admit the last realized decision instead. The count tiebreaker uses mean finite full-token surprisal per step and then mean finite trajectory rates, not a terminal-token or total-trajectory likelihood.

The deterministic WebShop summary reports only observed milestones, in this order: search returned results, a listing was inspected, another distinct listing was inspected, a detail page was inspected, and an option click was acknowledged. It appends either “Ended on a completed Buy Now action.” or “Ended on a Buy Now attempt.” It never judges correctness, reads the terminal reward to write the summary, or replaces the native text used for stopping. `project` assumes historical native metadata or its equivalent; it does not rerun an answer normalizer, database, store or agent.

## Policies and scoring

1. **Allocate the prefix.** Fixed uses the first B rollouts. Adaptive compares each subsequent rollout with the first: exact observable bucket equality and minimum bidirectional native-text entailment of at least 0.75. Beginning at five rollouts it may stop when the posterior certificate reaches 0.8. If native text is unavailable on any observed rollout, only the count certificate applies for that prefix. A missing future terminal cannot change an earlier stop. The offline `from_cache` helper materializes available pairs; it does not measure live costs.
2. **Compute count risk.** `count_risk` uses the posterior lower entropy bound and the bounded trajectory-surprisal tiebreaker. WebShop uses a deterministic sample-keyed, hierarchical Dirichlet calculation. The penalty and random-number path are retained for numerical compatibility. Use original observable buckets, before censor recoding, for stop agreement.
3. **Compute semantic risk.** Condition texts on the same task with a single space, read both directions, take the minimum entailment, repair the Gram matrix to positive semidefinite with unit diagonal, and compute normalized von Neumann entropy with uniform rollout weights. Diagonal affinities are set to one. A missing NLI entry on an otherwise eligible prefix is an input error, not permission to switch to count-only.
4. **Fuse.** TURF-Rank averages the count and semantic empirical percentile ranks. Count ranks use the whole setting, semantic ranks only records with eligible selected prefixes. Ineligible records keep their count rank. The WebShop release stores a final midrank of the fused float32 values, with no explicit severity term. TURF-Raw averages the two native scores (count alone if semantics are unavailable). It does not need a cohort. Adaptive ranks compare policy-selected prefixes at a common cap; this does not remove prefix-length effects.

For efficient replay from precomputed feature matrices, use `decisions`, `lengths_at`, and `selected_scores`. Prefix column n describes exactly the first n rollouts; columns 0 and 1 are unused. Labels and reviewer baselines are separate from this API.

## Scope of checks

Before packaging, the raw WebShop projector was compared against the repaired archive on all 28,800 rollouts (nine settings). Ordered buckets, native texts, scoring texts, and finite/missing trajectory-surprisal rates matched, including 25,186 generic-checkout substitutions. A second check started from archived outcomes, rates, and full directed NLI for five semantically eligible tasks per environment (one backbone/seed). At caps 4, 8, and 16, both policies exactly reproduced the saved selected length, count score, and spectral score in all 120 comparisons. This is a spot check of directed-NLI processing, not a claim to have regenerated NLI. The included synthetic tests exercise unavailable prefixes and malformed inputs as well. See the release README for the scope of the distributed replay data.
