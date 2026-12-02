"""Semantic Graph Density's semantic-plus-probability score (UAI 2025).

This is an independent paper reimplementation, not the authors' code.
The default equal mixture is fixed without using correctness labels.
"""

from __future__ import annotations
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, cast
import math
import numpy as np
from .records import TrajectoryDependentDecisionProcess
from .logprobs import extract_valid_token_logprob_stats


SGD_BASELINE: Final[str] = 'sgd'
SGD_SP_FORMULA_VERSION: Final[str] = 'li-uai2025-sgd-s+p-independent-reimplementation-v1'
SGD_SPECIFICATION_STATUS: Final[str] = 'Independent reimplementation from the UAI 2025 paper; no official author code was available.'
DEFAULT_SGD_THETA: Final[float] = 0.5
SGD_PROBABILITY_SCOPE: Final[str] = 'terminal_decision_length_normalized_likelihood'
EntailmentProbability = Callable[[str, str], float]

@dataclass(frozen=True)
class SGDResponseDiagnostics:
    index: int
    sample_id: str
    answer: str
    answer_source: str
    terminal_step_index: int
    decision_token_logprob_sum: float
    decision_token_count: int
    length_normalized_log_probability: float
    relative_probability: float

@dataclass(frozen=True)
class SGDEdgeDiagnostics:
    source_index: int
    target_index: int
    forward_entailment: float
    reverse_entailment: float
    semantic_similarity: float
    uniform_pair_mass: float
    probability_pair_mass: float
    mixed_pair_mass: float
    weighted_similarity: float

@dataclass(frozen=True)
class SGDDiagnostics:
    score: float | None
    theta: float
    num_responses: int
    formula_version: str = SGD_SP_FORMULA_VERSION
    specification_status: str = SGD_SPECIFICATION_STATUS
    probability_scope: str = SGD_PROBABILITY_SCOPE
    responses: list[SGDResponseDiagnostics] = field(default_factory=list)
    edges: list[SGDEdgeDiagnostics] = field(default_factory=list)
    pair_mass_sum: float | None = None
    unavailable_reason: str | None = None
    nli_provenance: dict[str, Any] = field(default_factory=dict)

def validate_sgd_theta(theta: float) -> float:
    resolved = float(theta)
    if not math.isfinite(resolved) or not 0.0 <= resolved <= 1.0:
        raise ValueError('SGD theta must be finite and in [0, 1].')
    return resolved

def _terminal_answer_logprob(tdp: TrajectoryDependentDecisionProcess) -> tuple[str, str, int, float, int] | None:
    answer = tdp.final_answer
    if not tdp.steps:
        return None
    step = tdp.steps[-1]
    metadata = step.metadata.get('chosen_output_metadata')
    if not isinstance(metadata, dict):
        return None
    stats = extract_valid_token_logprob_stats(metadata, logprob_sum_key='decision_token_logprob_sum', token_count_key='decision_token_count')
    if stats is None:
        return None
    (logprob_sum, token_count) = stats
    hard_finalized = isinstance(tdp.metadata.get('hard_finalization'), dict)
    if isinstance(answer, str) and answer.strip() and (not hard_finalized):
        response_text = answer.strip()
        answer_source = 'final_answer'
    else:
        response_text = step.realized_decision.strip()
        if not response_text:
            return None
        answer_source = 'terminal_realized_decision_posthoc_finalization' if hard_finalized else 'terminal_realized_decision_no_final_answer'
    return (response_text, answer_source, int(step.index), float(logprob_sum), int(token_count))

def _logsumexp(values: Sequence[float]) -> float:
    maximum = max(values)
    return maximum + math.log(sum((math.exp(value - maximum) for value in values)))

def compute_sgd_sp_diagnostics(tdps: Sequence[TrajectoryDependentDecisionProcess], *, entailment_probability: EntailmentProbability, theta: float=DEFAULT_SGD_THETA) -> SGDDiagnostics:
    """Compute label-free SGD-s+P over complete trajectory final answers."""
    resolved_theta = validate_sgd_theta(theta)
    provenance = getattr(entailment_probability, 'provenance', {'backend': getattr(entailment_probability, '__qualname__', type(entailment_probability).__name__)})
    if len(tdps) < 2:
        return SGDDiagnostics(score=None, theta=resolved_theta, num_responses=len(tdps), unavailable_reason='requires_at_least_two_complete_trajectories', nli_provenance=dict(provenance))
    prompts = {tdp.prompt.strip() for tdp in tdps}
    if len(prompts) != 1:
        return SGDDiagnostics(score=None, theta=resolved_theta, num_responses=len(tdps), unavailable_reason='trajectories_do_not_share_one_prompt', nli_provenance=dict(provenance))
    extracted = [_terminal_answer_logprob(tdp) for tdp in tdps]
    if any((item is None for item in extracted)):
        missing = [index for (index, item) in enumerate(extracted) if item is None]
        return SGDDiagnostics(score=None, theta=resolved_theta, num_responses=len(tdps), unavailable_reason=f'missing_exact_terminal_answer_probability_at_indices:{missing}', nli_provenance=dict(provenance))
    resolved = [item for item in extracted if item is not None]
    average_logprobs = [logprob_sum / token_count for (_, _, _, logprob_sum, token_count) in resolved]
    normalization = _logsumexp(average_logprobs)
    relative_probabilities = [math.exp(value - normalization) for value in average_logprobs]
    responses = [SGDResponseDiagnostics(index=index, sample_id=tdps[index].sample_id, answer=answer, answer_source=answer_source, terminal_step_index=step_index, decision_token_logprob_sum=logprob_sum, decision_token_count=token_count, length_normalized_log_probability=average_logprobs[index], relative_probability=relative_probabilities[index]) for (index, (answer, answer_source, step_index, logprob_sum, token_count)) in enumerate(resolved)]
    pair_indices = [(i, j) for i in range(len(tdps)) for j in range(i + 1, len(tdps))]
    pair_log_masses = [average_logprobs[i] + average_logprobs[j] for (i, j) in pair_indices]
    pair_normalization = _logsumexp(pair_log_masses)
    probability_pair_masses = [math.exp(value - pair_normalization) for value in pair_log_masses]
    uniform_pair_mass = 1.0 / len(pair_indices)
    directed_pairs: list[tuple[str, str]] = []
    for (i, j) in pair_indices:
        text_i = f'{tdps[i].prompt}\n{responses[i].answer}'
        text_j = f'{tdps[j].prompt}\n{responses[j].answer}'
        directed_pairs.extend(((text_i, text_j), (text_j, text_i)))
    batch_scorer = getattr(entailment_probability, 'score_pairs', None)
    directed_scores = list(batch_scorer(directed_pairs)) if callable(batch_scorer) else [float(entailment_probability(premise, hypothesis)) for (premise, hypothesis) in directed_pairs]
    if len(directed_scores) != len(directed_pairs):
        raise ValueError('NLI backend returned an unexpected number of entailment scores.')
    edges: list[SGDEdgeDiagnostics] = []
    weighted_density = 0.0
    for (edge_index, ((i, j), probability_pair_mass)) in enumerate(zip(pair_indices, probability_pair_masses, strict=True)):
        forward = float(directed_scores[2 * edge_index])
        reverse = float(directed_scores[2 * edge_index + 1])
        if not all((math.isfinite(value) and 0.0 <= value <= 1.0 for value in (forward, reverse))):
            raise ValueError('Entailment probabilities must be finite and in [0, 1].')
        similarity = 0.5 * (forward + reverse)
        mixed_mass = resolved_theta * uniform_pair_mass + (1.0 - resolved_theta) * probability_pair_mass
        contribution = similarity * mixed_mass
        weighted_density += contribution
        edges.append(SGDEdgeDiagnostics(source_index=i, target_index=j, forward_entailment=forward, reverse_entailment=reverse, semantic_similarity=similarity, uniform_pair_mass=uniform_pair_mass, probability_pair_mass=probability_pair_mass, mixed_pair_mass=mixed_mass, weighted_similarity=contribution))
    return SGDDiagnostics(score=-weighted_density, theta=resolved_theta, num_responses=len(tdps), responses=responses, edges=edges, pair_mass_sum=sum((edge.mixed_pair_mass for edge in edges)), nli_provenance=dict(provenance))

def compute_sgd_sp(tdps: Sequence[TrajectoryDependentDecisionProcess], *, entailment_probability: EntailmentProbability, theta: float=DEFAULT_SGD_THETA) -> float | None:
    return compute_sgd_sp_diagnostics(tdps, entailment_probability=entailment_probability, theta=theta).score
