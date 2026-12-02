# Table 2 baseline variants

The short names in `data/benchmark/schema.json` identify the **15 archived
comparator variants** below. The replay evaluates those exact scores on
the shared 6,854 records. The helpers in `src/turf/baselines/` document
the corresponding numerical operations; they are not the original job
launchers. Replaying Table 2 does not call these helpers, regenerate the
baseline scores, or infer missing likelihoods.

**Final** scores an ordered prefix of native terminal responses, one per
admitted rollout. **StepAgg** combines eligible decision scores within a
rollout, then averages the available rollout scores in the prefix subject
to the evaluation's support rules. **Trajectory** keeps the baseline's
own within-rollout aggregation before combining the rollout scores.
LS, SE, SD, Degree, and UProp are reported only through `B=12` (†); the other
ten are also reported at `B=16`. The candidate rules below refer to
candidates per decision, not the number of rollouts.

| Score column | Table 2 variant | Inputs and corresponding released helper |
|---|---|---|
| PPL | PPL–StepAgg | Chosen-decision perplexity when valid and recorded, otherwise valid token log probability and token count. `multistep.compute_tdp_baseline(..., "ppl")`. |
| LS | LS–StepAgg † | Parsed decision candidates and fuzzy string similarity. `multistep.compute_tdp_baseline(..., "ls")`. |
| PE | PE–StepAgg | Candidate sequence likelihoods at eligible decisions. `multistep.compute_tdp_baseline(..., "pe")`. |
| SE | SE–StepAgg † | Candidate likelihoods and fuzzy-similarity groups. `multistep.compute_tdp_baseline(..., "se")`. |
| SNNE | SNNE–Final | Native responses with the ROUGE-L F1 `only_denom` variant, self-similarity included, temperature 1. `snne.compute_snne`. |
| SD | SD–StepAgg † | Candidate likelihoods and fuzzy similarity among decisions. `multistep.compute_tdp_baseline(..., "sd")`. |
| SGD | SGD–Final | Length-normalized terminal log probabilities and directed NLI entailment; the study uses the DeBERTa-v2-xlarge-MNLI cache. `adaptations._sgd_score` with `theta=0.5`. This is not matched-text SGD. |
| KLE | KLE–Final | Cached terminal-response NLI probabilities. `graph.kle_heat_score`, heat time 0.4, unweighted affinity. |
| SentSAR | SentSAR–StepAgg | Candidate sequence log probabilities and decision similarity. `multistep.compute_tdp_baseline(..., "sentsar")`. On single-candidate WebShop decisions it reduces to the likelihood term and ties with PE. |
| Degree | Degree–StepAgg † | Fuzzy decision-similarity graph. `multistep.compute_tdp_baseline(..., "deg")`. |
| EigV | EigV–Final | Symmetrized terminal entailment graph. `graph.eigv_score` with `graph.symmetrize`. |
| CoCoA-MaxProb | CoCoA-MaxProb–Final | First terminal response's sequence log probability and its similarities to the other responses. `graph.cocoa_score(..., confidence="maxprob")`. |
| CoCoA-PPL | CoCoA-PPL–Final | First terminal response's length-normalized log probability and its similarities to the other responses. `graph.cocoa_score(..., confidence="ppl")`. |
| UProp | UProp–trajectory † | Candidate decisions and step PE; the reported branch uses the final-step PMI-propagated uncertainty (`final_step_pmi_u`). The released `uprop.compute_tdp_uprop` is a related numerical helper, not a drop-in implementation of the exact archived branch. |
| SAUP | SAUP–trajectory | Trajectory steps, observations, logged step PE (`pe`), and frozen encoder distances. `saup.compute_saup_diagnostics`, generic-distance weighting with unit coefficients and an additive-one term; the study uses `deepset/roberta-base-squad2` with attention-mask mean pooling and a 512-token limit. |

The six Final operations are also grouped in
`native_final.score_native_final_response_set`. That helper accepts the
caller-supplied likelihoods and similarities. It is not the original
data-admission or missing-input policy.

## Where the archived scores came from

- **Rebuilt fixed-request WebShop.** PPL, PE, and SentSAR use primary
  decisions; none of the optional four-candidate SentSAR diagnostics enters
  Table 2. The six Final columns use native terminal responses, not TURF's
  progress summaries. The WebShop Final scoring bank admits an ordered
  prefix through the last contiguous aligned terminal text and likelihood.
  SNNE uses ROUGE-L; the other five Final columns use the frozen native
  terminal NLI bank. SAUP uses its separate frozen encoder and the recorded
  step `pe` field. The five † columns use verified same-context
  four-candidate sidecars: the original executed candidate plus three
  usable unexecuted alternatives. One-candidate LS, SE, and SD diagnostics
  are not the scores in these columns.
- **DBBench and AgentBench-OS.** The table retains the archived per-task
  scores. The original recorded decision candidates support the archived
  LS, SE, and SD reductions and need not have four entries at every
  decision. Degree and UProp use separately recorded strict candidate
  inputs. The original Final cache admitted tasks with aligned terminal
  likelihoods through the full 16-rollout pool, then evaluated the ordered
  prefixes. Matching task IDs does not mean every baseline used the same
  executed rollout pool or used the same input-admission rule.
- **GAIA.** The table retains the archived per-task scores, using ordered
  prefixes of the original candidate-bearing pool. The applicable Final
  methods use the native terminal-response cache; SNNE has its own ROUGE-L
  similarity calculation.

The four-environment evaluation uses a finite common score intersection;
the individual scored pools and method-specific eligibility can be larger
or smaller. These are the native method configurations, not the separate
same-input, severity-matched, or candidate-enriched appendix comparisons.

## Likelihood and fallback

The audited StepAgg scoring routes disable the generic
`token-probability-1.0` imputation with `fallback_strategy=None`.
That does not disable the use of valid, explicitly logged step statistics
where the method accepts them. Rebuilt WebShop's strict N4 Degree/UProp
route derives PE from valid candidate likelihoods without that imputation.
The archived Final routes use their recorded terminal support and required
likelihoods rather than fabricating a score for a missing response. Methods'
eligibility can differ even when the task IDs match.

Some reusable helpers have a different default from the evaluated
configuration. The included score matrices do not contain per-entry
likelihood or fallback audit logs. Do not infer a count of imputed entries
or recover a method's candidate set from a frozen score. See the
[dependency guide](dependencies.md) for optional helper backends.
