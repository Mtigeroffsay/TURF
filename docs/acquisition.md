# Acquisition and optional validation of your own rollouts

The default release replays scores offline. It does not submit inference requests, launch benchmark services, invoke tools or execute candidate actions. New generation is not required to reproduce the packaged results; an independently generated pool is a new experiment and should not be expected to reproduce a particular record.

## Protocol for independently acquired records

The paper uses Qwen/Qwen3.5-9B, google/gemma-3-12b-it and openai/gpt-oss-20b. Generation temperature is 1.0, with seeds 101, 202 and 303 identifying separate pools. Retain model revision, decoding overrides, native prompt, sampled and executed decisions, tool observations, terminal status, and all indices. DBBench's separate answer-normalization call uses temperature zero. Record the native benchmark outcome and official correctness separately; do not give the scorer access to labels.

| Environment | Decision limit | Output tokens per decision |
|---|---:|---:|
| DBBench | 64 wrapper steps; native DB environment also has a 15-round limit | 2,048 |
| AgentBench-OS | 8 | 2,048 |
| WebShop (fixed request) | 20 | 2,048 on every backbone |
| GAIA | 15 | 768 |

These are launcher defaults. Non-WebShop archives retain recorded overrides. WebShop primary acquisition uses a frozen store initialized with seed 20261106; snapshot prices and the entire goal mapping are fixed. A request that omits an explicit ceiling uses the native 1,000,000 sentinel. Repeat the *literal* same request, with the same goal, price ceiling and catalog, on 16 ordered independent rollouts. WebShop's output limit is distinct from its configured model context limit (8,192 for Qwen, 16,384 for Gemma, 8,192 for GPT-OSS). Reuse the order at caps 2, 3, 4, 6, 8, 12 and 16, never a fresh set for every cap.

**Keep inputs separate.** The WebShop primary rollout has one executed candidate per genuine decision. The WebShop candidate sidecar adds three unexecuted draws in that exact saved decision context through rollout 12. Preserve the selected raw/parsed decision unchanged, along with all four sets of token likelihoods. Keep empty, truncated and failed candidates in the audit; do not pad, replace the original, or interpret “four returned entries” as four usable candidates. LS, SE, SD, Degree and UProp stop at cap 12 in the main comparison. Across environments, DBBench/OS candidate-bearing runs may follow a different path; GAIA uses its existing candidate-bearing prefixes. Appendix I is a **separate 6,828-record study with its own pools and labels**, not the 6,854-record main benchmark. Appendix J measures live Fixed/Adaptive work on separate paired runs (Qwen and Gemma, seed 101). Cached prefix lengths are not timings.

## Optional read-only WebShop preflight

`replay/validate_pool.py` checks one task–setting's original-format native envelopes against the frozen catalog, without reading correctness to decide eligibility. Under each task directory files occupy `r00/result.json.gz`, `r01/result.json.gz`, etc.; the published supplement need not and does not include those raw files. With a local copy obtained independently:

```sh
python replay/validate_pool.py --primary YOUR_PRIMARY_TASK_DIR --catalog YOUR_FROZEN_CATALOG.json
python replay/validate_pool.py --primary YOUR_PRIMARY_TASK_DIR --catalog YOUR_FROZEN_CATALOG.json --n4 YOUR_N4_TASK_DIR --budget 12
```

**What a pass means.** Both modes check all 16 primary rollouts, even if
`--budget` is smaller. They check the native envelope phase and payload hashes;
slot order and task identity; the extracted literal shopper instruction, goal,
ceiling and catalog bindings; the per-rollout prompt hash; a matching reset and
terminal receipt; and one primary candidate per genuine decision, at no more
than 20 genuine decisions. The default catalog digest is for the published
fixed store. To test a separately acquired snapshot, supply an *independently
established* `--catalog-sha256`. This changes only the expected hash: the
command still requires store seed `20261106`, a valid task index in the
snapshot's goal list, and the goal product in its price catalog. Passing
with a custom digest verifies binding to that snapshot, not that it
matches the paper's store.

With `--n4`, the script also checks the first `B` sidecars, up to `B=12`.
Each must be bound to the original rollout and model revision/manifest,
record zero environment calls, and cover the genuine decisions in order.
For each decision the original chosen response must be preserved and the
three alternatives must have usable raw and parsed response fields and
admissible likelihood metadata bound to the saved decision context. This
sidecar likelihood check can accept full-token values when decision-token
values are missing. It is not the terminal-text admission rule used by TURF.

**What a pass does not mean.** This is a structural check, not a scorer dry
run. It does not certify successful tool execution, process isolation, every
production request, rewards, official labels, or baseline scores. It does
not check Appendix I or the live study. Primary-only validation does not
audit the likelihood, action, observation, or NLI fields needed for scoring.
In particular, the checker binds each whole prompt individually and compares
the extracted shopper instruction across rollouts; the WebShop scorer also
requires that the whole prompt match across the supplied task group.

### Inputs needed by TURF after validation

| Scoring use | Inputs and behavior not guaranteed by the structural preflight |
|---|---|
| Terminal text and semantic eligibility | The last step must have explicit, valid `metadata.chosen_output_metadata.decision_token_logprob_sum` and `decision_token_count`, plus usable response text. The scorer uses the nonempty final answer unless hard-finalized or missing; then it tries the last realized decision. An ineligible terminal disables the semantic view for prefixes that contain it, not for earlier prefixes. |
| Count-score surprisal | Provide valid full-token `token_logprob_sum` and `token_count` on chosen steps. The scorer averages finite step rates within each rollout. If no trajectory in the prefix has a finite rate, the surprisal tie-break contribution is zero. |
| Shopping outcome and progress text | Preserve the recorded action, canonical `webshop_action_text` in the chosen-output metadata, and the associated observation. Some bucket helpers can parse the realized decision when canonical action metadata is missing, but action-linked title and price extraction cannot. The deterministic checkout summary needs evidence that the generic Buy Now command is the actual chosen action; otherwise the scorer keeps the native terminal text. |
| Semantic similarities | Supply the directed NLI probabilities for eligible, question-conditioned pairs. If a required pair is missing for an otherwise eligible prefix, the scorer raises an error rather than treating the pair as missing terminal text. |
| WebShop count-risk draws | Keep a stable task ID across prefixes and policies. The original feature-generation IDs had the form `webshop-std:<integer task>`; the released numeric task slots are not substitutes for those original IDs when rebuilding archived features. |

The [scoring guide](algorithm.md) describes the observable adapters for all
four environments. The [Table 2 baseline guide](baselines.md) describes
the additional inputs used by the baseline variants. Neither guide requires
raw rollouts for the packaged benchmark replay.
