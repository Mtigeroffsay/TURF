"""Numerical primitives used by the four-environment TURF benchmark."""


from __future__ import annotations

import hashlib
import math
from collections import Counter
from functools import lru_cache
from typing import Any, Iterator, Sequence

import numpy as np
from scipy.special import digamma, polygamma
from scipy.stats import rankdata

ALPHA_SEEN = ALPHA_OTHER = 0.5
LCB95_Z = 1.959963984540054


def _normalized(value: Any) -> str:
    return " ".join(str(value or "").strip().split()).casefold()


def is_censored_bucket(value: Any) -> bool:
    bucket = _normalized(value)
    return bucket == "<no-answer>" or bucket.startswith("no-answer:") or bucket.startswith("no-purchase:")


def _reason_key(value: Any) -> str:
    bucket = _normalized(value)
    if bucket == "<no-answer>":
        return "no-answer:generic"
    family, _, remainder = bucket.partition(":")
    reason = remainder.partition(":")[0].strip().replace(" ", "_") or "generic"
    return f"{family}:{reason}"


def encode_outcomes(values: Sequence[Any]) -> list[str]:
    """Encode unknown no-answer events into two atoms; other censors are unique."""
    result: list[str] = []
    unknown_ordinal = 0
    for index, value in enumerate(values):
        bucket = str(value)
        if not is_censored_bucket(bucket):
            result.append(bucket)
        elif _reason_key(bucket) == "no-answer:unknown":
            result.append(f"<censored:no-answer:unknown:{unknown_ordinal % 2}>")
            unknown_ordinal += 1
        else:
            result.append(f"<censored:unique:{index}:{_normalized(bucket)}>")
    return result


def count_parameters(buckets: Sequence[str]) -> tuple[list[str], np.ndarray]:
    counts = Counter(map(str, buckets))
    support = sorted(counts)
    values = [counts[key] + ALPHA_SEEN for key in support]
    values.append(ALPHA_OTHER)
    return support, np.asarray(values, dtype=float)


def entropy_moments(params: Sequence[float]) -> tuple[float, float]:
    """Exact first two Shannon-entropy moments under a Dirichlet law."""
    a = np.asarray(params, dtype=float)
    total = float(np.sum(a))
    mean = float(digamma(total + 1.0) - np.sum((a / total) * digamma(a + 1.0)))
    second = 0.0
    for i, ai in enumerate(a):
        weight = ai * (ai + 1.0) / (total * (total + 1.0))
        location = float(digamma(ai + 2.0) - digamma(total + 2.0))
        second += weight * (
            location * location
            + float(polygamma(1, ai + 2.0) - polygamma(1, total + 2.0))
        )
        for j in range(i):
            aj = a[j]
            cross_weight = ai * aj / (total * (total + 1.0))
            left = float(digamma(ai + 1.0) - digamma(total + 2.0))
            right = float(digamma(aj + 1.0) - digamma(total + 2.0))
            cross = cross_weight * (left * right - float(polygamma(1, total + 2.0)))
            second += 2.0 * cross
    return mean, max(0.0, float(second - mean * mean))


def counts_lcb(buckets: Sequence[str]) -> float:
    _, params = count_parameters(buckets)
    mean, variance = entropy_moments(params)
    return mean - LCB95_Z * math.sqrt(max(variance, 1e-12))


def partitions(n: int, maximum: int | None = None) -> Iterator[tuple[int, ...]]:
    maximum = n if maximum is None else min(maximum, n)
    if n == 0:
        yield ()
        return
    for first in range(maximum, 0, -1):
        for rest in partitions(n - first, first):
            yield (first, *rest)


@lru_cache(maxsize=None)
def theoretical_epsilon(eligible: tuple[int, ...]) -> float:
    """One quarter of the minimum distinct count-LCB gap over prefix partitions."""
    values: list[float] = []
    for n in eligible:
        for part in partitions(n):
            params = np.asarray([x + ALPHA_SEEN for x in part] + [ALPHA_OTHER])
            mean, variance = entropy_moments(params)
            values.append(mean - LCB95_Z * math.sqrt(max(variance, 1e-12)))
    unique = np.unique(np.round(np.asarray(values), 14))
    gaps = np.diff(np.sort(unique))
    positive = gaps[gaps > 1e-12]
    return float(np.min(positive) / 4.0) if positive.size else 1e-12


def similarity(probabilities: np.ndarray, beta: float = 0.0, sym: str = "min") -> np.ndarray:
    """TURF uses beta=0 and minimum bidirectional entailment."""
    directed = np.clip(probabilities[:, :, 2] + beta * probabilities[:, :, 1], 0.0, 1.0)
    if sym == "mean":
        result = 0.5 * (directed + directed.T)
    elif sym == "geometric":
        result = np.sqrt(np.clip(directed * directed.T, 0.0, 1.0))
    elif sym == "min":
        result = np.minimum(directed, directed.T)
    else:
        raise ValueError(sym)
    np.fill_diagonal(result, 1.0)
    return result


def project_psd_correlation(similarity: np.ndarray) -> np.ndarray:
    """Eigenvalue clipping followed by diagonal correlation normalization."""
    matrix = np.asarray(similarity, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.shape[0]:
        raise ValueError("similarity must be a nonempty square matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("similarity contains non-finite values")
    value = np.clip(0.5 * (matrix + similarity.T), 0.0, 1.0)
    np.fill_diagonal(value, 1.0)
    eigenvalues, eigenvectors = np.linalg.eigh(value)
    projected = (eigenvectors * np.clip(eigenvalues, 0.0, None)) @ eigenvectors.T
    diagonal = np.sqrt(np.clip(np.diag(projected), 1e-12, None))
    projected /= np.outer(diagonal, diagonal)
    projected = np.clip(0.5 * (projected + projected.T), -1.0, 1.0)
    np.fill_diagonal(projected, 1.0)
    return projected


def spectral_values(kernel: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """Normalized von Neumann risk and spectral-functional ablation values."""
    value = project_psd_correlation(kernel)
    density = np.sqrt(weights)[:, None] * value * np.sqrt(weights)[None, :]
    density /= max(float(np.trace(density)), 1e-12)
    eigenvalues = np.clip(np.linalg.eigvalsh(0.5 * (density + density.T)), 0.0, None)
    eigenvalues /= max(float(np.sum(eigenvalues)), 1e-12)
    positive = eigenvalues[eigenvalues > 1e-12]
    scale = math.log(len(weights))

    def renyi(alpha: float) -> float:
        if alpha == 1.0:
            return -float(np.sum(positive * np.log(positive))) / scale
        return math.log(max(float(np.sum(positive ** alpha)), 1e-12)) / ((1.0 - alpha) * scale)

    purity = (1.0 - float(np.sum(np.square(positive)))) / (1.0 - 1.0 / len(weights))
    return {
        "renyi025": renyi(0.25), "renyi05": renyi(0.5),
        "renyi075": renyi(0.75), "vn": renyi(1.0),
        "renyi15": renyi(1.5), "renyi2": renyi(2.0),
        "renyi3": renyi(3.0), "purity": purity,
    }


def percentile(values: np.ndarray) -> np.ndarray:
    """Rounded, average-tie empirical midranks on the evaluation cohort."""
    return (rankdata(np.round(values, 12), method="average") - 0.5) / len(values)


def external_percentile(reference: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Held-out reference-cohort scoring ablation: (below + .5 equal) / N."""
    reference = np.round(np.asarray(reference, dtype=np.float64), 12)
    query = np.round(np.asarray(query, dtype=np.float64), 12)
    if reference.ndim != 1 or query.ndim != 1 or not len(reference):
        raise ValueError("empty or invalid ECDF input")
    ordered = np.sort(reference)
    below = np.searchsorted(ordered, query, side="left")
    at_most = np.searchsorted(ordered, query, side="right")
    return (below + 0.5 * (at_most - below)) / len(ordered)


def hierarchy_moments(buckets: list[str], sample_id: str, prefix: int, draws: int = 2048
                      ) -> dict[float, tuple[float, float]]:
    """WebShop conditional-entropy moments, including its gamma ablation values.

    The deterministic seed payload and population variance match the submitted
    implementation. TURF uses gamma=.125. The two unobserved atoms each have
    prior mass .25; observed atoms each have prior mass .5.
    """
    support = sorted(set(buckets)) + ["other:purchase", "other:no-purchase"]
    params = np.asarray([buckets.count(k) + .5 for k in support[:-2]] + [.25, .25])
    pmask = np.asarray([k.startswith("purchase:") or k == "other:purchase" for k in support])
    payload = f"webshop-hierarchical|{sample_id}|{prefix}|hierarchical-gamma=0.25|0.5"
    seed = int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "little") % (2**32)
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(params, size=draws)
    pp = p[:, pmask].sum(1)
    pf = 1 - pp
    root = -pp * np.log(np.maximum(pp, 1e-300)) - pf * np.log(np.maximum(pf, 1e-300))
    pt = -np.sum(p[:, pmask] * np.log(np.maximum(p[:, pmask] / np.maximum(pp[:, None], 1e-300), 1e-300)), 1)
    ft = -np.sum(p[:, ~pmask] * np.log(np.maximum(p[:, ~pmask] / np.maximum(pf[:, None], 1e-300), 1e-300)), 1)
    out = {}
    for gamma in (0., .125, .25, .5, 1.):
        x = root + gamma * pt + ft
        out[gamma] = (float(x.mean()), float(x.var()))
    return out
