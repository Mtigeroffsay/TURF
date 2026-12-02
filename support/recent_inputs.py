"""Label-free numerical interfaces for native agent-UQ outputs.

No prompt, model, tool execution, correctness flag or reference bank is needed
by these functions. Missing input invalidates the affected prefix rather than
changing its denominator.
"""

import json
import math
from numbers import Real


def mean_prefix(risks, budget):
    """Equal-weight mean of the first B rollout risks, or None if incomplete."""
    if type(budget) is not int or budget < 1:
        raise ValueError("budget must be a positive integer")
    if len(risks) < budget:
        return None
    block = risks[:budget]
    if any(not isinstance(x, Real) or isinstance(x, bool) or not math.isfinite(x)
           for x in block):
        return None
    return math.fsum(block) / budget


def observation_nll(events):
    """AgentUQ: sum negative chosen-token log probabilities across observations.

    Each event is a sequence of log probabilities for its observation tokens
    (not its prompt). None denotes an event that could not be scored. An empty
    token sequence adds zero; at least one token in the rollout is required.
    """
    n_tokens = 0
    event_nll = []
    for tokens in events:
        if tokens is None:
            return None
        if any(not isinstance(x, Real) or isinstance(x, bool) or not math.isfinite(x)
               for x in tokens):
            return None
        n_tokens += len(tokens)
        event_nll.append(-math.fsum(tokens))
    return math.fsum(event_nll) if n_tokens else None


def equivalence_flag(raw):
    """TER: validate the two-field judge response; no repair or confidence weighting."""
    if not isinstance(raw, str) or len(raw) > 4096:
        return None

    def distinct(pairs):
        if len(pairs) != len(dict(pairs)):
            raise ValueError("duplicate key")
        return dict(pairs)

    try:
        obj = json.loads(raw, object_pairs_hook=distinct)
    except (RecursionError, ValueError):
        return None
    if not isinstance(obj, dict) or set(obj) != {"equivalent", "confidence"}:
        return None
    flag, certainty = obj["equivalent"], obj["confidence"]
    if type(flag) is not bool or type(certainty) not in (int, float) or not 0 <= certainty <= 1:
        return None
    return flag


def ter_prefix(flags, budget):
    """TER: disagreement rate versus rollout zero among the next B-1 rollouts."""
    if type(budget) is not int or budget < 2:
        raise ValueError("B includes the reference and must be at least two")
    block = flags[:budget-1]
    if len(block) != budget-1 or any(type(x) is not bool for x in block):
        return None
    return 1 - sum(block) / (budget-1)
