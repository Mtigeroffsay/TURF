"""Array-level KLE, EigV, and CoCoA published baseline definitions.

KLE uses the official unweighted heat-kernel construction; CoCoA combines
the selected response's confidence risk with its semantic consistency risk.
"""

from __future__ import annotations
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, cast
import math
import numpy as np
from scipy.linalg import expm


EPS = 1e-12

def _as_square(matrix: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(matrix, dtype=np.float64)
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise ValueError(f'{name} must be square, got shape={value.shape}.')
    if value.shape[0] == 0:
        raise ValueError(f'{name} cannot be empty.')
    if not np.all(np.isfinite(value)):
        raise ValueError(f'{name} contains non-finite values.')
    return value

def symmetrize(matrix: np.ndarray) -> np.ndarray:
    value = _as_square(matrix, 'matrix')
    return 0.5 * (value + value.T)

def semantic_similarity(entailment: np.ndarray, neutral: np.ndarray, contradiction: np.ndarray) -> np.ndarray:
    """Bidirectional graded semantic similarity used by Semantic Density.

    The paper defines distance as ``p(contra) + .5 p(neutral)``.  Similarity is
    therefore ``p(entail) + .5 p(neutral)``.  We average both NLI directions.
    """
    entailment = _as_square(entailment, 'entailment')
    neutral = _as_square(neutral, 'neutral')
    contradiction = _as_square(contradiction, 'contradiction')
    if not entailment.shape == neutral.shape == contradiction.shape:
        raise ValueError('NLI probability matrices must have identical shapes.')
    similarity = entailment + 0.5 * neutral
    similarity = np.clip(symmetrize(similarity), 0.0, 1.0)
    np.fill_diagonal(similarity, 1.0)
    return similarity

def normalized_laplacian(affinity: np.ndarray) -> np.ndarray:
    affinity = np.clip(symmetrize(affinity), 0.0, None)
    degree = affinity.sum(axis=1)
    inverse_sqrt = np.zeros_like(degree)
    positive = degree > EPS
    inverse_sqrt[positive] = 1.0 / np.sqrt(degree[positive])
    laplacian = np.eye(affinity.shape[0], dtype=np.float64)
    laplacian -= inverse_sqrt[:, None] * affinity * inverse_sqrt[None, :]
    return symmetrize(laplacian)

def eigv_score(affinity: np.ndarray) -> float:
    """Sum of clipped ``1-lambda`` values of the normalized Laplacian."""
    eigenvalues = np.linalg.eigvalsh(normalized_laplacian(affinity))
    return float(np.clip(1.0 - eigenvalues, 0.0, None).sum())

def _manual_kle_affinity(entailment: np.ndarray, neutral: np.ndarray, contradiction: np.ndarray, *, weighted: bool) -> np.ndarray:
    """Construct the graph used by the official KLE implementation.

    Each directed NLI decision contributes 1 for entailment, .5 for neutral,
    and 0 for contradiction.  The official unweighted graph keeps an edge when
    the two directed decisions sum to at least 1.5.
    """
    probs = np.stack([contradiction, neutral, entailment], axis=-1)
    decisions = np.argmax(probs, axis=-1)
    directed = np.choose(decisions, [0.0, 0.5, 1.0])
    pair_weight = directed + directed.T
    affinity = pair_weight if weighted else (pair_weight >= 1.5).astype(np.float64)
    np.fill_diagonal(affinity, 0.0)
    return affinity

def von_neumann_entropy(kernel: np.ndarray, *, scale: bool=True) -> float:
    kernel = _as_square(kernel, 'kernel')
    diagonal = np.sqrt(np.clip(np.diag(kernel), EPS, None))
    density = kernel / np.outer(diagonal, diagonal)
    density /= float(kernel.shape[0])
    density = symmetrize(density)
    eigenvalues = np.clip(np.linalg.eigvalsh(density), 0.0, None)
    eigenvalues = eigenvalues[eigenvalues > 1e-08]
    entropy = float(-np.sum(eigenvalues * np.log(eigenvalues)))
    if scale and kernel.shape[0] > 1:
        entropy /= float(np.log(kernel.shape[0]))
    return entropy

def kle_heat_score(entailment: np.ndarray, neutral: np.ndarray, contradiction: np.ndarray, *, heat_time: float=0.4, weighted: bool=False, normalized_graph_laplacian: bool=False, scale: bool=True) -> float:
    """KLE with the heat kernel from the official NeurIPS implementation."""
    if heat_time <= 0:
        raise ValueError('heat_time must be positive.')
    affinity = _manual_kle_affinity(entailment, neutral, contradiction, weighted=weighted)
    degree = affinity.sum(axis=1)
    if normalized_graph_laplacian:
        laplacian = normalized_laplacian(affinity)
    else:
        laplacian = np.diag(degree) - affinity
    kernel = expm(-float(heat_time) * laplacian)
    return von_neumann_entropy(kernel, scale=scale)

def cocoa_score(target_sequence_logprob: float, target_to_samples_similarity: Sequence[float], *, confidence: str='maxprob') -> float:
    """CoCoA risk for one selected output and its alternative samples."""
    similarities = np.asarray(target_to_samples_similarity, dtype=np.float64).reshape(-1)
    if similarities.size == 0:
        raise ValueError('CoCoA needs at least one alternative response.')
    if not np.all(np.isfinite(similarities)):
        raise ValueError('CoCoA similarities contain non-finite values.')
    consistency_risk = float(np.mean(1.0 - np.clip(similarities, 0.0, 1.0)))
    logprob = float(target_sequence_logprob)
    if confidence == 'maxprob':
        confidence_risk = -np.expm1(min(logprob, 0.0))
    elif confidence == 'ppl':
        confidence_risk = -np.expm1(min(logprob, 0.0))
    else:
        raise ValueError(f'Unsupported CoCoA confidence={confidence!r}.')
    return float(confidence_risk * consistency_risk)
