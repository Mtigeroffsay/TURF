"""The six original terminal-response baseline scorers.

The NLI tensor is ordered contradiction, neutral, entailment. Candidate zero
is the selected response for CoCoA; graph estimators use the entire set.
No model is loaded: callers supply cached NLI and ROUGE-L similarities.
"""

from collections.abc import Callable, Sequence

import numpy as np

from .adaptations import ResponseCandidate, _sgd_score
from .graph import cocoa_score, eigv_score, kle_heat_score, semantic_similarity, symmetrize
from .records import TrajectoryDependentDecisionProcess
from .snne import compute_snne


def score_native_final_response_set(
    candidates: Sequence[ResponseCandidate],
    *,
    rouge_similarity_fn: Callable[[str, str], float],
    nli_probabilities: np.ndarray,
) -> dict[str, float | None]:
    """Score the frozen ordered prefix, retaining its first selected output."""
    if len(candidates) < 2:
        raise ValueError('Final graph baselines require at least two responses.')
    nli = np.asarray(nli_probabilities, dtype=np.float64)
    size = len(candidates)
    if nli.shape != (size, size, 3) or not np.isfinite(nli).all():
        raise ValueError('NLI probabilities must have finite shape [responses, responses, 3].')
    contradiction, neutral, entailment = nli[:, :, 0], nli[:, :, 1], nli[:, :, 2]
    similarity = semantic_similarity(entailment, neutral, contradiction)
    normalized = [candidate.length_normalized_logprob for candidate in candidates]
    primary = candidates[0]
    tdps = [
        TrajectoryDependentDecisionProcess(sample_id=str(index), prompt='', final_answer=candidate.text)
        for index, candidate in enumerate(candidates)
    ]
    normalized_available = all(value is not None and np.isfinite(value) for value in normalized)
    return {
        'SNNE-Final': compute_snne(tdps, similarity_fn=rouge_similarity_fn),
        'SGD-Final': _sgd_score(entailment, normalized, 0.5) if normalized_available else None,
        'KLE-Final': kle_heat_score(entailment, neutral, contradiction, heat_time=0.4, weighted=False),
        'EigV-Final': eigv_score(symmetrize(entailment)),
        'CoCoA-MaxProb-Final': cocoa_score(primary.sequence_logprob, similarity[0, 1:], confidence='maxprob')
        if primary.sequence_logprob is not None and np.isfinite(primary.sequence_logprob) else None,
        'CoCoA-PPL-Final': cocoa_score(primary.length_normalized_logprob, similarity[0, 1:], confidence='ppl')
        if primary.length_normalized_logprob is not None and np.isfinite(primary.length_normalized_logprob) else None,
    }
