"""Label-free TURF scoring and prefix-local allocation. NumPy/SciPy; no model service."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.special import betainc

from . import numerics as num

BUDGETS = (2, 3, 4, 6, 8, 12, 16)
ENVIRONMENTS = ("dbbench", "os", "webshop", "gaia")


def prefix_availability(valid):
    """Prefix indices 0 and 1 are unused. No future terminal can disable an earlier prefix."""
    valid = np.asarray(valid, dtype=bool)
    if valid.ndim != 2 or not 2 <= valid.shape[1] <= 16:
        raise ValueError("valid must have shape (records, 2..16 observed rollouts)")
    out = np.zeros((len(valid), valid.shape[1] + 1), bool)
    out[:, 2:] = np.logical_and.accumulate(valid, axis=1)[:, 1:]
    return out


def decisions(count_events, anchor_affinity, available_prefix, *, eta=.75, theta0=.5,
              a=.5, delta=.2, nmin=5):
    """Two-view Beta/union-bound certificate; when semantics are unavailable, use counts only."""
    c = np.asarray(count_events, dtype=bool)
    h = np.asarray(anchor_affinity, dtype=float)
    gate = np.asarray(available_prefix, dtype=bool)
    if c.ndim != 2 or not 3 <= c.shape[1] <= 17 or c.shape != h.shape or c.shape != gate.shape:
        raise ValueError("all inputs must have shape (records, max_prefix+1)")
    if c[:, :2].any() or gate[:, :2].any() or np.any(~np.isfinite(h[gate])):
        raise ValueError("invalid prefix events or missing NLI at an eligible prefix")
    if np.any(gate[:, 3:] & ~gate[:, 2:-1]):
        raise ValueError("prefix availability cannot resume after a missing terminal")
    cm = np.cumsum(c, axis=1)
    hm = np.cumsum(h >= eta, axis=1)
    out = np.zeros_like(c)
    for n in range(max(2, nmin), c.shape[1]):
        pc = betainc(2*a + cm[:,n], 2*a + n-1 - cm[:,n], theta0)
        ph = betainc(2*a + hm[:,n], 2*a + n-1 - hm[:,n], theta0)
        out[:,n] = np.maximum(0., 1-pc-np.where(gate[:,n], ph, 0.)) >= 1-delta
    return out


def lengths_at(accepted, budget):
    a = np.asarray(accepted, dtype=bool)
    if a.ndim != 2 or not isinstance(budget,(int,np.integer)) or not 2 <= budget < a.shape[1]:
        raise ValueError("budget must be covered by the prefix matrix")
    lengths = np.full(len(a), budget, np.int16)
    for n in range(2, budget):
        lengths[(lengths == budget) & a[:,n]] = n
    return lengths


def selected_scores(count_prefix, semantic_prefix, available_prefix, lengths, *, webshop=False):
    """Score the entire reference setting at its policy-selected prefixes; match tasks only afterward."""
    counts = np.asarray(count_prefix, dtype=float)
    sem = np.asarray(semantic_prefix, dtype=float)
    valid = np.asarray(available_prefix, dtype=bool)
    lengths = np.asarray(lengths)
    if (counts.ndim != 2 or counts.shape != sem.shape or counts.shape != valid.shape
            or not len(counts) or lengths.shape != (len(counts),) or lengths.dtype.kind not in "iu"
            or np.any(lengths < 2) or np.any(lengths >= counts.shape[1])):
        raise ValueError("incompatible feature matrices and selected prefix lengths")
    idx = np.arange(len(lengths))
    c, h, g = counts[idx,lengths], sem[idx,lengths], valid[idx,lengths]
    if not np.isfinite(c).all() or not np.isfinite(h[g]).all():
        raise ValueError("missing selected count or eligible semantic risk")
    rank = num.percentile(c)
    raw = c.copy()
    if g.any():
        rank[g] = .5 * (rank[g] + num.percentile(h[g]))
        raw[g] = .5 * (c[g] + h[g])
    # The benchmark stores this monotone midrank of the float32 mean on WebShop.
    # This is not a separate severity term. The cohort-free Raw has no such transform.
    stored = num.percentile(rank.astype(np.float32).astype(float)) if webshop else rank.copy()
    return dict(rank=stored, core_rank=rank, raw=raw, count_raw=c, semantic_raw=np.where(g,h,np.nan),
                available=g, used=lengths)


def count_risk(buckets, rates, budget, *, webshop=False, sample_id=None):
    """Risk from one observed prefix; stop events use original buckets, not the censor encoding."""
    n = len(buckets)
    if not 2 <= n <= budget <= 16 or n != len(rates) or any(not isinstance(x, str) for x in buckets):
        raise ValueError("need 2..budget aligned, explicitly named outcome buckets and rates")
    if webshop:
        if not isinstance(sample_id,str) or not sample_id:
            raise ValueError("WebShop needs its stable sample ID for deterministic Monte Carlo draws")
        mu, var = num.hierarchy_moments(list(buckets),sample_id,n)[.125]
        base = mu - num.LCB95_Z * math.sqrt(max(var,1e-12))
    else:
        base = num.counts_lcb(num.encode_outcomes(buckets))
    eps = num.theoretical_epsilon(tuple(range(2,(n if webshop else budget)+1)))
    finite = [float(x) for x in rates if x is not None and math.isfinite(x)]
    mean = float(np.mean(finite)) if finite else 0.
    return base + eps * (1-math.exp(-max(0.,mean)))


def spectral_risk(probabilities):
    """Normalized entropy of the PSD-repaired, minimum bidirectional entailment kernel."""
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 3 or not 2 <= len(p) <= 16 or p.shape != (len(p),len(p),3):
        raise ValueError("expected B × B × 3 probabilities: contradiction, neutral, entailment")
    non_diag = p[~np.eye(len(p),dtype=bool)]
    # Original NLI softmax coordinates may have been rounded to float16
    # before being stored as float32. Preserve their actual entailments.
    if (not np.isfinite(non_diag).all() or np.any(non_diag < 0) or np.any(non_diag > 1)
            or not np.allclose(non_diag.sum(axis=-1), 1., atol=5e-4, rtol=0.)):
        raise ValueError("incomplete or invalid directed NLI cache for this prefix")
    return num.spectral_values(num.similarity(p),np.full(len(p),1./len(p)))["vn"]


@dataclass(frozen=True)
class Record:
    """One task. Anchor affinities are min(two native-text directions), indexed by j-1 for j>0."""
    sample_id: str
    outcomes: Sequence[str]
    rates: Sequence[float | None]
    native_valid: Sequence[bool]
    anchor_affinity: Sequence[float]
    score_nli: np.ndarray | None


def score_cell(records, budget, *, environment, policy="Fixed"):
    """Label-free score for an entire reference setting; the only used suffixes are <= budget."""
    if environment not in ENVIRONMENTS or policy not in ("Fixed","Adaptive") or budget not in BUDGETS:
        raise ValueError("invalid environment, policy or benchmark budget")
    records = list(records)
    if not records or len({r.sample_id for r in records}) != len(records):
        raise ValueError("a nonempty setting with unique task identifiers is required")
    needed = budget+1
    g = np.zeros((len(records),needed), bool)
    counts = np.full(g.shape, np.nan)
    entropy = np.full(g.shape, np.nan)
    used = []
    for i,r in enumerate(records):
        lengths = (len(r.outcomes),len(r.native_valid),len(r.rates))
        if len(set(lengths)) != 1 or lengths[0] < 2:
            raise ValueError("outcomes, rates and per-rollout text validity must align")
        nmax = min(budget, lengths[0])
        raw = r.outcomes[:nmax]
        gate = prefix_availability([r.native_valid[:nmax]])
        g[i,:nmax+1] = gate[0]
        n = budget
        if policy == "Adaptive" and budget > 5:
            cm = 0
            hm = 0
            for k in range(2,min(nmax,budget-1)+1):
                cm += int(raw[k-1] == raw[0])
                if gate[0,k]:
                    if k-2 >= len(r.anchor_affinity) or not np.isfinite(r.anchor_affinity[k-2]):
                        raise ValueError("an eligible stop requires native anchor-to-rollout comparisons")
                    hm += int(r.anchor_affinity[k-2] >= .75)
                if k >= 5:
                    pc = betainc(1+cm,k-cm,.5)
                    ph = betainc(1+hm,k-hm,.5) if gate[0,k] else 0.
                    if max(0.,1.-pc-ph) >= .8:
                        n=k
                        break
        if n > nmax:
            raise ValueError("more rollouts are needed: the supplied prefix has not reached its stop/cap")
        used.append(n)
        counts[i,n] = count_risk(raw[:n],r.rates[:n],budget,webshop=environment=="webshop",sample_id=r.sample_id)
        if g[i,n]:
            if r.score_nli is None or len(r.score_nli) < n:
                raise ValueError("valid terminals require cached directed NLI; do not substitute count-only")
            entropy[i,n] = spectral_risk(r.score_nli[:n,:n])
    return selected_scores(counts,entropy,g,used,webshop=environment=="webshop")
