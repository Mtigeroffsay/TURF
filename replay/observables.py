"""Evaluation-only label reconstruction. Never import this module into scoring or stopping."""
from collections import Counter
from collections.abc import Mapping


def _full(values):
    values = list(values)
    if len(values) != 16:
        raise ValueError("The evaluation target requires an ordered, complete 16-slot pool")
    return values


def _flags(values):
    flags = _full(values)
    if any(x is not None and type(x) is not bool for x in flags):
        raise ValueError("Expected native Boolean correctness or None")
    return flags


def _mode(items):
    """Most frequent nonmissing item; Counter breaks ties by first occurrence."""
    counts = Counter(x for x in items if x is not None)
    return counts.most_common(1)[0][0] if counts else None


def _failure(correct):
    return None if correct is None else int(not correct)


def benchmark_failure(nullable_failure):
    """Primary archive convention: undefined aggregate correctness is coded as failure.

    Apply only to the primary archived benchmark target, never to scoring inputs
    or to separate analyses that exclude unevaluable live quality pairs.
    """
    if nullable_failure is None: return 1
    if type(nullable_failure) is not int or nullable_failure not in (0,1):
        raise ValueError("Expected 0, 1, or None from an evaluation-only label function")
    return nullable_failure


def official_flag_failure(flags):
    """OS / fixed-request WebShop: modal official flag, excluding missing flags."""
    return _failure(_mode(_flags(flags)))


def committed_db_answer(tdp):
    """Read only the committed raw answer; no postprocessing, reformatting or reward use."""
    meta = tdp.get("metadata")
    meta = meta if isinstance(meta,Mapping) else {}
    committed = [tdp.get("final_answer")]
    for key in ("hard_finalization","result"):
        block = meta.get(key)
        if isinstance(block,Mapping): committed.append(block.get("answer"))
    return next((x.strip() for x in committed if isinstance(x,str) and x.strip()),None)


def dbbench_failure(trajectories, flags):
    """Use any observed success for the *selected* raw answer; other answers' flags do not vote."""
    answers = [committed_db_answer(t) for t in _full(trajectories)]
    flags = _flags(flags)
    selected = _mode(answers)
    if selected is None: return None
    matches = [f for ans,f in zip(answers,flags) if ans == selected and f is not None]
    return _failure(any(matches) if matches else None)


def gaia_selected_answer(final_answers):
    """Group nonempty cleaned answers case-insensitively; retain first spelling of the mode."""
    first, keys = {}, []
    for answer in _full(final_answers):
        text = " ".join(str(answer or "").strip().split())
        if text:
            key = text.casefold()
            first.setdefault(key,text); keys.append(key)
    return first[_mode(keys)] if keys else ""


def gaia_failure(final_answers, ground_truth, question_scorer):
    """Pass the selected answer and official truth to the GAIA leaderboard's question_scorer."""
    selected = gaia_selected_answer(final_answers)
    return _failure(bool(question_scorer(selected,str(ground_truth))))
