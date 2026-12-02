# Scope of the numerical supplement

The primary comparison uses 6,854 records. Three **different** populations
also appear in the manuscript: all 7,047 native task–setting records, a
6,991-record broader matched panel, and the separately supported 6,828-record
candidate-enriched comparison through cap 12. The latter is not the primary
fixed-request benchmark. Live paired runs and recent-adaptation comparisons
have their own explicitly scoped support. Do not silently mix these populations.

## Paper map

| Paper item | Reproduction level |
|---|---|
| Table 2; Figures 2/5; shared baseline contrasts | Public task scores and original paired bootstrap multiplicities → numerical results; Figures 2/5 can be redrawn. |
| Figures 3/4 | Published plot-source tables → redrawn four-panel tradeoff and component/sensitivity plots. The controls/bands in these plotting tables are archived values, not a fresh policy fit. |
| Table 3; Appendix J | The support replay computes paired totals and full-16 ranking differences from per-task data. Instrumented NLI and policy timing are historical measurements, not timings of local replay. |
| Appendix E | `E_optional_severity`, `E_matched_severity`: frozen supporting metrics for explicitly labeled alternative scoring rules, not the default WebShop rule. |
| Appendices F, G and H | `F_native`, `G_*`, `H_*`: final fixed-request primary-pool summaries, including native coverage, scoring controls, allocation and reference-bank sensitivity. The 6,991-record G.1 is a separate cohort. |
| Appendix I | `I_candidate_enriched`: frozen scores summarized per setting for the distinct 6,828-record experiment. Do not substitute its metrics or labels in the main comparison. |
| Appendix K | Nine recent adaptations. Per-comparator matched scores → macro and dataset paired differences and intervals (`support/replay.py`). Native inference and judging are not rerun. |
| Appendices L–R | `L_entropy`, `M_matched_*`, `O_execution`, `P_rank_raw`, `Q_voting`, `R_majority`: frozen numerical summaries. Appendix N's shared-cohort comparisons are also covered by the benchmark replay. Appendix R's label sensitivity has an additional task-level replay. |

`data/exhibits/index.csv` maps all 51 figure and 77 table numbers to their PDF
pages and stable labels. It is an index of the source manuscript, not evidence
that all 128 items can be independently regenerated. Protocol descriptions,
illustrations, and other historical results without a command above are not
presented as recomputed results.

## What the prefix files contain

There is one compressed, numeric-only NumPy file per environment, backbone and
seed in `data/prefixes`. `task` is an environment-local integer shared with
the benchmark arrays. `count` gives the native count score at each prefix:
the first axis is the budget index (one broadcast slice in WebShop);
`semantic` gives the spectral score; `available` is the prefix-local semantic
gate. `count_matches` and `anchor_affinity` encode the two stopping events.
Indices 0 and 1 in the prefix axis are not scored. Use the script's stop
and length selection rather than reading future-prefix features at deployment.

`data/targets` contains only integer task slots, binary full-16 failure labels
and matched-membership masks. Those fields are read **after** scoring. The
included offline prefix arrays are derived features, not raw NLI model outputs.
The public code can also operate on compatible user-supplied evidence.
