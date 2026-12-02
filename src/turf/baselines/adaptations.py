"""Matched Final and StepAgg adaptations of response-level UQ baselines.

The functions in this module are label-free.  ``Final`` scores consume the set
of terminal responses from an ordered prefix of complete trajectories.
``StepAgg`` scores consume the alternatives already sampled at each visited
agent decision, average over eligible steps within a trajectory, and then
average over trajectories outside this module.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np

from .graph import cocoa_score, eigv_score, kle_heat_score, semantic_similarity, symmetrize


FINAL_METHODS = (
    "PE-Final",
    "SentSAR-Final",
    "Degree-Final",
    "SE-Final",
    "SD-Final",
    "LS-Final",
    "PPL-Final",
)
STEPAGG_METHODS = (
    "SNNE-StepAgg",
    "EigV-StepAgg",
    "CoCoA-MaxProb-StepAgg",
    "CoCoA-PPL-StepAgg",
    "KLE-StepAgg",
    "SGD-StepAgg",
)

SEMANTIC_EQUIVALENCE_THRESHOLD = 0.85
SENTSAR_TEMPERATURE = 1e-3
SNNE_TEMPERATURE = 1.0
SGD_THETA = 0.5


@dataclass(frozen=True)
class ResponseCandidate:
    text: str
    sequence_logprob: float | None = None
    length_normalized_logprob: float | None = None


def _logsumexp(values: Sequence[float]) -> float:
    if not values:
        return -math.inf
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        return -math.inf
    maximum = float(array.max())
    return maximum + math.log(float(np.exp(array - maximum).sum()))


def _distance_matrix(
    candidates: Sequence[ResponseCandidate],
    distance_fn: Callable[[str, str], float],
) -> np.ndarray:
    size = len(candidates)
    matrix = np.zeros((size, size), dtype=np.float64)
    for left, right in combinations(range(size), 2):
        value = float(distance_fn(candidates[left].text, candidates[right].text))
        if not math.isfinite(value):
            raise ValueError("semantic distance must be finite")
        value = float(np.clip(value, 0.0, 1.0))
        matrix[left, right] = matrix[right, left] = value
    return matrix


def _connected_components(similarity: np.ndarray, threshold: float) -> list[list[int]]:
    parent = list(range(len(similarity)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for left, right in combinations(range(len(similarity)), 2):
        if float(similarity[left, right]) >= threshold:
            union(left, right)
    groups: dict[int, list[int]] = {}
    for index in range(len(similarity)):
        groups.setdefault(find(index), []).append(index)
    return list(groups.values())


def _finite_logprobs(
    candidates: Sequence[ResponseCandidate], attribute: str
) -> list[float] | None:
    values = [getattr(candidate, attribute) for candidate in candidates]
    if any(value is None or not math.isfinite(float(value)) for value in values):
        return None
    return [float(value) for value in values if value is not None]


def score_final_response_set(
    candidates: Sequence[ResponseCandidate],
    *,
    distance_fn: Callable[[str, str], float],
    equivalence_threshold: float = SEMANTIC_EQUIVALENCE_THRESHOLD,
    sentsar_temperature: float = SENTSAR_TEMPERATURE,
) -> dict[str, float | None]:
    """Score one set of complete-trajectory final responses.

    All set-valued adaptations are permutation invariant.  PPL-Final averages
    terminal-response perplexity across trajectories rather than selecting an
    arbitrary primary response.
    """

    if not candidates:
        return {method: None for method in FINAL_METHODS}
    if any(not candidate.text.strip() for candidate in candidates):
        return {method: None for method in FINAL_METHODS}
    if not 0.0 < equivalence_threshold <= 1.0:
        raise ValueError("equivalence_threshold must be in (0, 1]")
    if sentsar_temperature <= 0.0:
        raise ValueError("sentsar_temperature must be positive")

    distances = _distance_matrix(candidates, distance_fn)
    similarity = np.clip(1.0 - distances, 0.0, 1.0)
    sequence = _finite_logprobs(candidates, "sequence_logprob")
    normalized = _finite_logprobs(candidates, "length_normalized_logprob")
    pairwise = [float(distances[left, right]) for left, right in combinations(range(len(candidates)), 2)]

    result: dict[str, float | None] = {
        "LS-Final": float(np.mean(pairwise)) if pairwise else 0.0,
        "Degree-Final": float(np.sum(distances, axis=1).mean()),
        "PE-Final": None if sequence is None else float(-np.mean(sequence)),
        "PPL-Final": None if normalized is None else float(np.exp(np.clip(-np.asarray(normalized), -100.0, 100.0)).mean()),
        "SE-Final": None,
        "SD-Final": None,
        "SentSAR-Final": None,
    }
    if sequence is None:
        return result

    clusters = _connected_components(similarity, equivalence_threshold)
    cluster_log_masses = [_logsumexp([sequence[index] for index in cluster]) for cluster in clusters]
    result["SE-Final"] = float(np.mean([-value for value in cluster_log_masses]))

    denominator = _logsumexp(sequence)
    densities: list[float] = []
    for target in range(len(candidates)):
        kernels = np.clip(1.0 - np.square(distances[target]), 0.0, 1.0)
        numerator = _logsumexp([
            sequence[index] + math.log(float(kernel))
            for index, kernel in enumerate(kernels)
            if kernel > 0.0
        ])
        density = math.exp(numerator - denominator) if math.isfinite(numerator) and math.isfinite(denominator) else 0.0
        densities.append(float(np.clip(density, 0.0, 1.0)))
    result["SD-Final"] = float(np.mean([1.0 - value for value in densities]))

    log_temperature = math.log(sentsar_temperature)
    energies: list[float] = []
    for row in range(len(candidates)):
        relevance = _logsumexp([
            sequence[col] + math.log(float(similarity[row, col]))
            for col in range(len(candidates))
            if col != row and similarity[row, col] > 0.0
        ])
        shifted = relevance - log_temperature if math.isfinite(relevance) else -math.inf
        energies.append(-float(np.logaddexp(sequence[row], shifted)))
    result["SentSAR-Final"] = float(np.mean(energies))
    return result


def _sgd_score(entailment: np.ndarray, normalized_logprobs: Sequence[float], theta: float) -> float:
    pairs = list(combinations(range(len(normalized_logprobs)), 2))
    if not pairs:
        return 0.0
    values = np.asarray(normalized_logprobs, dtype=np.float64)
    pair_logs = np.asarray([values[left] + values[right] for left, right in pairs])
    probability_mass = np.exp(pair_logs - float(pair_logs.max()))
    probability_mass /= float(probability_mass.sum())
    uniform = 1.0 / len(pairs)
    density = 0.0
    for index, (left, right) in enumerate(pairs):
        similarity = 0.5 * (float(entailment[left, right]) + float(entailment[right, left]))
        density += similarity * (theta * uniform + (1.0 - theta) * float(probability_mass[index]))
    return -float(density)


def score_step_response_set(
    candidates: Sequence[ResponseCandidate],
    *,
    primary_index: int,
    rouge_similarity_fn: Callable[[str, str], float],
    nli_probabilities: np.ndarray | None = None,
    snne_temperature: float = SNNE_TEMPERATURE,
    sgd_theta: float = SGD_THETA,
    include_snne: bool = True,
) -> dict[str, float | None]:
    """Score one local alternative set for the StepAgg methods."""

    if not candidates or not 0 <= primary_index < len(candidates):
        raise ValueError("invalid candidate set or primary_index")
    if snne_temperature <= 0.0 or not 0.0 <= sgd_theta <= 1.0:
        raise ValueError("invalid SNNE/SGD parameter")
    size = len(candidates)
    result: dict[str, float | None] = {
        method: None for method in STEPAGG_METHODS
    }
    if include_snne:
        rouge = np.eye(size, dtype=np.float64)
        for left, right in combinations(range(size), 2):
            value = float(rouge_similarity_fn(candidates[left].text, candidates[right].text))
            rouge[left, right] = rouge[right, left] = float(np.clip(value, 0.0, 1.0))
        scaled = rouge / snne_temperature
        maxima = scaled.max(axis=1, keepdims=True)
        row_lse = maxima[:, 0] + np.log(np.exp(scaled - maxima).sum(axis=1))
        result["SNNE-StepAgg"] = -float(row_lse.mean())
    if nli_probabilities is None:
        return result
    nli = np.asarray(nli_probabilities, dtype=np.float64)
    if nli.shape != (size, size, 3) or not np.isfinite(nli).all():
        raise ValueError(f"invalid NLI tensor shape/content: {nli.shape}")
    contradiction, neutral, entailment = nli[:, :, 0], nli[:, :, 1], nli[:, :, 2]
    similarity = semantic_similarity(entailment, neutral, contradiction)
    sequence = _finite_logprobs(candidates, "sequence_logprob")
    normalized = _finite_logprobs(candidates, "length_normalized_logprob")
    result["KLE-StepAgg"] = kle_heat_score(entailment, neutral, contradiction, heat_time=0.4, weighted=False)
    result["EigV-StepAgg"] = eigv_score(symmetrize(entailment))
    if sequence is not None:
        result["CoCoA-MaxProb-StepAgg"] = cocoa_score(
            sequence[primary_index], np.delete(similarity[primary_index], primary_index), confidence="maxprob"
        )
    if normalized is not None:
        result["CoCoA-PPL-StepAgg"] = cocoa_score(
            normalized[primary_index], np.delete(similarity[primary_index], primary_index), confidence="ppl"
        )
        result["SGD-StepAgg"] = _sgd_score(entailment, normalized, sgd_theta)
    return result


def mean_valid(values: Sequence[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else None


def aggregate_step_scores(
    step_scores: Sequence[Mapping[str, float | None]],
) -> dict[str, float | None]:
    """Average eligible step scores within one trajectory."""

    return {
        method: mean_valid([row.get(method) for row in step_scores])
        for method in STEPAGG_METHODS
    }
