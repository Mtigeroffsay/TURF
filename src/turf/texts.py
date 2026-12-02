from __future__ import annotations

import math
import statistics
from typing import Any, Mapping


def question_conditioned(question: str, response: str) -> str:
    """Exact source template: a plain space, without role labels or separators."""
    return f"{str(question).strip()} {str(response).strip()}".strip()


def terminal_response(tdp: Mapping[str, Any]) -> dict[str, Any] | None:
    """Original primary/Final text and aligned decision-likelihood admission."""
    steps = tdp.get("steps")
    if not isinstance(steps, list) or not steps or not isinstance(steps[-1], Mapping):
        return None
    step = steps[-1]
    step_metadata = step.get("metadata")
    metadata = step_metadata.get("chosen_output_metadata") if isinstance(step_metadata, Mapping) else None
    if not isinstance(metadata, Mapping):
        return None
    total, count = metadata.get("decision_token_logprob_sum"), metadata.get("decision_token_count")
    if (isinstance(total, bool) or not isinstance(total, (int, float)) or not math.isfinite(float(total))
            or isinstance(count, bool) or not isinstance(count, int) or count <= 0 or float(total) / count < -100.):
        return None
    extra = tdp.get("metadata")
    hard = isinstance(extra.get("hard_finalization") if isinstance(extra, Mapping) else None, Mapping)
    answer = tdp.get("final_answer")
    if isinstance(answer, str) and answer.strip() and not hard:
        text, source = answer.strip(), "final_answer"
    else:
        realized = step.get("realized_decision")
        text = realized.strip() if isinstance(realized, str) else ""
        if not text:
            return None
        source = "terminal_realized_decision_posthoc_finalization" if hard else "terminal_realized_decision_no_final_answer"
    return dict(sample_id=str(tdp.get("sample_id", "")), text=text, text_source=source,
                terminal_step_index=int(step.get("index", len(steps))), sequence_logprob=float(total),
                length_normalized_logprob=float(total / count), token_count=int(count))


def trajectory_rate(tdp: Mapping[str, Any]) -> float:
    """Exact source count-view mark: mean of finite per-step full-token rates.

    This is not pooled token NLL, terminal-decision NLL, or a total trajectory
    log probability. The count scorer separately averages finite trajectory
    rates inside each prefix (the second level of averaging).
    """
    rates = []
    for step in tdp.get("steps", []):
        metadata = (step.get("metadata") or {}).get("chosen_output_metadata") or {}
        total, count = metadata.get("token_logprob_sum"), metadata.get("token_count")
        # Preserve source numeric acceptance exactly, including its int/float
        # test; terminal semantic admission is intentionally stricter.
        if (isinstance(total, (int, float)) and math.isfinite(float(total))
                and isinstance(count, (int, float)) and float(count) > 0.):
            rates.append(-float(total) / float(count))
    return statistics.fmean(rates) if rates else math.nan
