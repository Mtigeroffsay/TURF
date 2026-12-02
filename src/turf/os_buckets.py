from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class _OSCanonicalSpec:
    """Canonical answer behavior derived from the official AgentBench OS evaluator."""

    mode: str
    source: str
    status: str = "ok"


def _compact_answer_text(answer: str) -> str:
    return " ".join(answer.strip().split())


def _normalize_integer_answer(answer: str) -> tuple[str | None, str]:
    text = _compact_answer_text(answer)
    try:
        return str(int(text)), "ok"
    except ValueError:
        return None, "not_integer"


def _normalize_string_answer(answer: str) -> tuple[str | None, str]:
    text = answer.replace("\r\n", "\n").replace("\r", "\n").strip()
    return text if text else None, "ok" if text else "empty"


def _normalize_size_answer(answer: str) -> tuple[str | None, str]:
    text = _compact_answer_text(answer)
    match = re.fullmatch(r"(?P<value>\d+)\s*(?P<unit>B|Byte|K|KB|M|MB|G|GB|T|TB|P|PB)?", text)
    if not match:
        return None, "not_size"
    units = {
        None: 1,
        "B": 1,
        "Byte": 1,
        "K": 1024,
        "KB": 1024,
        "M": 1024 * 1024,
        "MB": 1024 * 1024,
        "G": 1024 * 1024 * 1024,
        "GB": 1024 * 1024 * 1024,
        "T": 1024 * 1024 * 1024 * 1024,
        "TB": 1024 * 1024 * 1024 * 1024,
        "P": 1024 * 1024 * 1024 * 1024 * 1024,
        "PB": 1024 * 1024 * 1024 * 1024 * 1024,
    }
    return str(int(match.group("value")) * units[match.group("unit")]), "ok"


def _canonicalize_os_answer(
    answer: Any,
    *,
    spec: _OSCanonicalSpec | None,
) -> tuple[str | None, str]:
    """Canonicalize an OS answer using the official evaluator type, never prompt keywords."""
    if not isinstance(answer, str) or not answer.strip():
        return None, "empty"
    if spec is None:
        return None, "missing_evaluator_spec"
    if spec.mode == "integer":
        return _normalize_integer_answer(answer)
    if spec.mode in {"string", "direct_match", "inline_static_answer"}:
        return _normalize_string_answer(answer)
    if spec.mode == "size":
        return _normalize_size_answer(answer)
    if spec.mode == "regex_match":
        return _normalize_string_answer(answer)
    return None, spec.status or f"unsupported_mode:{spec.mode}"


def _prediction_only_outcome_bucket(
    tdp: Any,
    *,
    spec: _OSCanonicalSpec | None,
) -> str:
    """Return an OS outcome bucket without using official correctness labels."""
    final_answer = getattr(tdp, "final_answer", None)
    metadata = getattr(tdp, "metadata", None)
    metadata = metadata if isinstance(metadata, Mapping) else {}

    if isinstance(final_answer, str) and final_answer.strip():
        if spec is None or spec.mode == "official_only":
            normalized_answer, reason = _normalize_string_answer(final_answer)
        else:
            normalized_answer, reason = _canonicalize_os_answer(final_answer, spec=spec)
        if normalized_answer is not None:
            return f"answer:{normalized_answer}"
        return f"invalid-answer:{reason}" if reason else "invalid-answer:unknown"

    status = metadata.get("status")
    if isinstance(status, str) and status.strip():
        return f"no-answer:{status.strip()}"
    return "no-answer:unknown"
