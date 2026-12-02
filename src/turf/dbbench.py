from __future__ import annotations

import ast
import json
import re
from hashlib import sha1
from typing import Any, Mapping, Sequence


_DBBENCH_SQL_ERROR_RE = re.compile(
    r"\b(?:error|exception|syntax error|no such table|unknown column|failed|invalid)\b",
    flags=re.IGNORECASE,
)


_DBBENCH_NO_ANSWER = "NO_ANSWER"


_DBBENCH_AMBIGUOUS_ANSWER = "AMBIGUOUS"


_DBBENCH_STATE_CHANGING_SQL_RE = re.compile(
    r"^\s*(?:insert|update|delete|replace|create|drop|alter|truncate)\b",
    flags=re.IGNORECASE,
)


def _decode_dbbench_tool_arguments(function: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Decode DBBench tool-call arguments without depending on evaluator state."""
    arguments_text = function.get("arguments")
    if isinstance(arguments_text, Mapping):
        return dict(arguments_text)
    if not isinstance(arguments_text, str):
        return None
    try:
        arguments: Any = json.loads(arguments_text)
    except json.JSONDecodeError:
        return None
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    return dict(arguments) if isinstance(arguments, Mapping) else None


def _dbbench_tool_calls_from_formatted_action(action: str) -> list[dict[str, Any]]:
    """Recover simple Tool: name({...}) lines from older cached TDP records."""
    tool_calls: list[dict[str, Any]] = []
    for line in action.splitlines():
        line = line.strip()
        if not line.lower().startswith("tool:"):
            continue
        call_text = line[len("tool:") :].strip()
        match = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\((.*)\)", call_text)
        if match is None:
            continue
        name, arguments = match.groups()
        tool_calls.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": arguments,
                },
            }
        )
    return tool_calls


def _dbbench_step_tool_calls(step: Any) -> list[Mapping[str, Any]]:
    """Return preserved tool calls for a DBBench step, falling back to action text."""
    metadata = getattr(step, "metadata", None)
    metadata = metadata if isinstance(metadata, Mapping) else {}
    candidates: list[Any] = []
    raw_message = metadata.get("raw_assistant_message")
    if isinstance(raw_message, Mapping):
        candidates.append(raw_message.get("tool_calls"))
    candidates.append(metadata.get("tool_calls"))

    for candidate in candidates:
        if isinstance(candidate, list) and any(isinstance(item, Mapping) for item in candidate):
            return [item for item in candidate if isinstance(item, Mapping)]

    action = getattr(step, "realized_decision", None)
    if isinstance(action, str):
        return _dbbench_tool_calls_from_formatted_action(action)
    return []


def _dbbench_step_execute_sql_queries(step: Any) -> list[str]:
    queries: list[str] = []
    for tool_call in _dbbench_step_tool_calls(step):
        function = tool_call.get("function") if isinstance(tool_call, Mapping) else None
        if not isinstance(function, Mapping):
            continue
        if str(function.get("name", "")).strip() != "execute_sql":
            continue
        arguments = _decode_dbbench_tool_arguments(function)
        if not isinstance(arguments, Mapping):
            continue
        query = arguments.get("query")
        if isinstance(query, str) and query.strip():
            queries.append(query.strip())
    return queries


def _dbbench_sql_without_comments(sql: str) -> str:
    parts: list[str] = []
    quote: str | None = None
    index = 0
    while index < len(sql):
        char = sql[index]
        if quote is not None:
            parts.append(char)
            if char == quote:
                if index + 1 < len(sql) and sql[index + 1] == quote:
                    parts.append(sql[index + 1])
                    index += 2
                    continue
                quote = None
            index += 1
            continue
        if char in {"'", '"'}:
            quote = char
            parts.append(char)
            index += 1
            continue
        if char == "-" and index + 1 < len(sql) and sql[index + 1] == "-":
            index += 2
            while index < len(sql) and sql[index] not in {"\n", "\r"}:
                index += 1
            parts.append(" ")
            continue
        if char == "/" and index + 1 < len(sql) and sql[index + 1] == "*":
            index += 2
            while index + 1 < len(sql) and not (sql[index] == "*" and sql[index + 1] == "/"):
                index += 1
            index = min(index + 2, len(sql))
            parts.append(" ")
            continue
        parts.append(char)
        index += 1
    return "".join(parts)


def _dbbench_lower_unquoted_sql(sql: str) -> str:
    parts: list[str] = []
    quote: str | None = None
    index = 0
    while index < len(sql):
        char = sql[index]
        if quote is not None:
            parts.append(char)
            if char == quote:
                if index + 1 < len(sql) and sql[index + 1] == quote:
                    parts.append(sql[index + 1])
                    index += 2
                    continue
                quote = None
            index += 1
            continue
        if char in {"'", '"'}:
            quote = char
            parts.append(char)
        else:
            parts.append(char.lower())
        index += 1
    return "".join(parts)


def _dbbench_normalize_sql_signature(sql: str) -> str | None:
    """Normalize SQL enough for outcome buckets while preserving string values."""
    text = _dbbench_sql_without_comments(sql).strip()
    if not text:
        return None
    text = re.sub(r"\s+", " ", text)
    while text.endswith(";"):
        text = text[:-1].strip()
    if not text:
        return None
    return _dbbench_lower_unquoted_sql(text)


def _dbbench_compact_bucket_value(value: str, *, max_length: int = 400) -> str:
    if len(value) <= max_length:
        return value
    digest = sha1(value.encode("utf-8")).hexdigest()[:12]
    return f"{value[:max_length]}...#{digest}"


def _dbbench_step_observation_has_sql_error(step: Any) -> bool:
    metadata = getattr(step, "metadata", None)
    metadata = metadata if isinstance(metadata, Mapping) else {}
    observation = metadata.get("observation")
    if not isinstance(observation, str):
        observation = getattr(step, "observation", None)
    return isinstance(observation, str) and _DBBENCH_SQL_ERROR_RE.search(observation) is not None


def _dbbench_tdp_write_outcome_bucket(tdp: Any) -> str:
    """Bucket legacy state-changing DBBench trajectories by their executed write SQL."""
    operations: list[str] = []
    steps = getattr(tdp, "steps", None)
    if isinstance(steps, Sequence) and not isinstance(steps, (str, bytes, bytearray)):
        for step in steps:
            for query in _dbbench_step_execute_sql_queries(step):
                if not _DBBENCH_STATE_CHANGING_SQL_RE.match(_dbbench_sql_without_comments(query)):
                    continue
                signature = _dbbench_normalize_sql_signature(query)
                if signature is None:
                    continue
                prefix = "write-error" if _dbbench_step_observation_has_sql_error(step) else "write-sql"
                operations.append(f"{prefix}:{_dbbench_compact_bucket_value(signature)}")
    if operations:
        if len(operations) == 1:
            return operations[0]
        return f"write-sequence:{_dbbench_compact_bucket_value(' -> '.join(operations))}"

    metadata = getattr(tdp, "metadata", None)
    metadata = metadata if isinstance(metadata, Mapping) else {}
    status = metadata.get("status")
    if isinstance(status, str) and status.strip() and status.strip().lower() not in {"completed", "success"}:
        return f"no-answer:{status.strip()}"
    if _dbbench_tdp_answer(tdp) is not None:
        return "no-write:final_text"
    if isinstance(status, str) and status.strip():
        return f"no-answer:{status.strip()}"
    return "no-write:unknown"


def _dbbench_tdp_state_outcome_bucket(tdp: Any) -> str | None:
    """Return the prediction-only final-state bucket for DBBench write tasks."""
    metadata = getattr(tdp, "metadata", None)
    metadata = metadata if isinstance(metadata, Mapping) else {}
    result = metadata.get("result")
    result = result if isinstance(result, Mapping) else {}
    bucket = result.get("dbbench_state_bucket")
    if isinstance(bucket, str) and bucket.strip():
        return bucket.strip()
    canonicalization = result.get("dbbench_state_canonicalization")
    if isinstance(canonicalization, Mapping):
        bucket = canonicalization.get("bucket")
        if isinstance(bucket, str) and bucket.strip():
            return bucket.strip()
    return None


def _dbbench_tdp_answer(tdp: Any) -> str | None:
    """Return the committed DBBench answer for one TDP, if present."""
    answer = getattr(tdp, "final_answer", None)
    if isinstance(answer, str) and answer.strip():
        return answer.strip()
    metadata = getattr(tdp, "metadata", None)
    if not isinstance(metadata, Mapping):
        return None
    hard_finalization = metadata.get("hard_finalization")
    if isinstance(hard_finalization, Mapping):
        hard_answer = hard_finalization.get("answer")
        if isinstance(hard_answer, str) and hard_answer.strip():
            return hard_answer.strip()
    result = metadata.get("result")
    if isinstance(result, Mapping):
        result_answer = result.get("answer")
        if isinstance(result_answer, str) and result_answer.strip():
            return result_answer.strip()
    return None


def _dbbench_tdp_semantic_answer(tdp: Any) -> str | None:
    metadata = getattr(tdp, "metadata", None)
    if isinstance(metadata, Mapping):
        answer = metadata.get("semantic_answer")
        if isinstance(answer, str) and answer.strip():
            answer = answer.strip()
            if answer in {_DBBENCH_NO_ANSWER, _DBBENCH_AMBIGUOUS_ANSWER}:
                return None
            return answer
    return _dbbench_tdp_answer(tdp)


def _dbbench_tdp_outcome_bucket(tdp: Any) -> str:
    """Return the prediction-only DBBench outcome bucket used for outcome entropy."""
    metadata = getattr(tdp, "metadata", None)
    metadata = metadata if isinstance(metadata, Mapping) else {}
    if metadata.get("semantic_postprocessing_applies") is False:
        state_bucket = _dbbench_tdp_state_outcome_bucket(tdp)
        if state_bucket is not None:
            return state_bucket
        return _dbbench_tdp_write_outcome_bucket(tdp)
    normalized_answer = metadata.get("semantic_answer")
    if isinstance(normalized_answer, str) and normalized_answer.strip():
        normalized_answer = normalized_answer.strip()
        if normalized_answer == _DBBENCH_AMBIGUOUS_ANSWER:
            return "ambiguous-answer"
        if normalized_answer == _DBBENCH_NO_ANSWER:
            return "no-answer:normalizer"
        return f"answer:{normalized_answer}"
    semantic_answer = _dbbench_tdp_semantic_answer(tdp)
    if isinstance(semantic_answer, str) and semantic_answer.strip():
        return f"answer:{semantic_answer.strip()}"
    status = metadata.get("status")
    if isinstance(status, str) and status.strip():
        return f"no-answer:{status.strip()}"
    return "no-answer:unknown"
