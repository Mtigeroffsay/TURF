from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence
from types import SimpleNamespace


_WEBSHOP_PAGE_NAVIGATION_CLICKS = {
    "< prev",
    "back to search",
    "next >",
    "prev",
    "search",
}


_WEBSHOP_PRODUCT_DETAIL_CLICKS = {
    "description",
    "features",
    "reviews",
}


_WEBSHOP_NON_OPTION_CLICKS = {
    *_WEBSHOP_PAGE_NAVIGATION_CLICKS,
    *_WEBSHOP_PRODUCT_DETAIL_CLICKS,
    "buy now",
}


def _normalize_webshop_status(status: Any) -> str | None:
    """Normalize AgentBench/WebShop status variants to stable bucket suffixes."""
    if not isinstance(status, str):
        return None
    normalized = status.strip().lower().replace("-", "_").replace(" ", "_")
    return normalized or None


def _webshop_prediction_outcome_bucket(tdp: SimpleNamespace) -> str:
    """Return a prediction-only WebShop outcome bucket for fair OE scoring.

    This bucket intentionally ignores reward and official correctness. It only
    uses what the sampled trajectory produced: the purchased product/options,
    the last product reached without purchase, the last compact action, or the
    terminal status as a no-answer reason.
    """
    outcome = _webshop_prediction_outcome_state(tdp)
    if outcome:
        return outcome
    metadata = tdp.metadata if isinstance(tdp.metadata, Mapping) else {}
    status = _normalize_webshop_status(metadata.get("status"))
    final_answer = tdp.final_answer.strip() if isinstance(tdp.final_answer, str) else ""
    final_action = _normalize_webshop_action_text(final_answer) if final_answer else ""
    final_kind, final_value = _split_webshop_action(final_action)
    if final_kind == "click" and _is_webshop_buy_now_action(final_value):
        return "purchase:unknown_product|options:none"
    if final_answer:
        return f"answer:{final_action or final_answer}"
    if status:
        return f"no-answer:{status}"
    return "no-answer:unknown"


def _webshop_prediction_outcome_state(tdp: SimpleNamespace) -> str | None:
    """Infer the submitted WebShop product/options from prediction artifacts only."""
    current_product: str | None = None
    selected_options: list[str] = []
    last_action: str | None = None
    for step in tdp.steps:
        action = _webshop_step_action(step)
        if not action:
            continue
        last_action = action
        kind, value = _split_webshop_action(action)
        if kind == "search":
            current_product = None
            selected_options = []
            continue
        if kind == "click":
            normalized_value = value.strip()
            product_id = _normalize_webshop_product_id(normalized_value)
            if product_id is not None:
                current_product = product_id
                selected_options = []
                continue
            if _is_webshop_buy_now_action(normalized_value):
                if current_product is not None:
                    return _format_webshop_purchase_bucket(current_product, selected_options)
                return "purchase:unknown_product|options:none"
            if _is_webshop_page_navigation_click(normalized_value):
                current_product = None
                selected_options = []
                continue
            if current_product is not None and _is_webshop_option_click(normalized_value):
                option = _normalize_webshop_option(normalized_value)
                if option not in selected_options:
                    selected_options.append(option)
    if current_product is not None:
        return f"no-purchase:on_product:{current_product}"
    if last_action is not None:
        return f"no-purchase:last_action:{last_action}"
    return None


def _webshop_step_action(step: SimpleNamespace) -> str | None:
    """Return the normalized action chosen for a WebShop TDP step."""
    metadata = step.metadata if isinstance(step.metadata, Mapping) else {}
    chosen_metadata = metadata.get("chosen_output_metadata")
    if isinstance(chosen_metadata, Mapping):
        action = chosen_metadata.get("webshop_action_text")
        if isinstance(action, str) and action.strip():
            return _normalize_webshop_action_text(action)
    return _extract_webshop_action_text(step.realized_decision)


def _split_webshop_action(action: str) -> tuple[str, str]:
    match = re.fullmatch(r"\s*(search|click)\[([^\]]*)\]\s*", action, flags=re.IGNORECASE)
    if not match:
        return "", ""
    return match.group(1).lower(), match.group(2).strip()


def _normalize_webshop_product_id(value: str) -> str | None:
    normalized = value.strip().lower()
    if re.fullmatch(r"b[0-9a-z]{9}", normalized):
        return normalized
    return None


def _is_webshop_buy_now_action(value: str) -> bool:
    return value.strip().lower() == "buy now"


def _is_webshop_page_navigation_click(value: str) -> bool:
    return value.strip().lower() in _WEBSHOP_PAGE_NAVIGATION_CLICKS


def _is_webshop_option_click(value: str) -> bool:
    normalized = value.strip().lower()
    if not normalized:
        return False
    if normalized in _WEBSHOP_NON_OPTION_CLICKS:
        return False
    if _normalize_webshop_product_id(normalized) is not None:
        return False
    return True


def _normalize_webshop_option(value: str) -> str:
    return " ".join(value.strip().lower().split())


def _format_webshop_purchase_bucket(product_id: str, selected_options: Sequence[str]) -> str:
    options = ",".join(sorted(selected_options)) if selected_options else "none"
    return f"purchase:{product_id}|options:{options}"


def _extract_webshop_action_text(text: Any) -> str | None:
    """Extract a compact search[...] or click[...] action from model text."""
    if not isinstance(text, str):
        return None

    tool_matches = list(re.finditer(r"\b(search_action|click_action)\s*\((\{.*?\})\)", text, flags=re.DOTALL))
    for match in reversed(tool_matches):
        name = match.group(1)
        try:
            arguments = json.loads(match.group(2))
        except json.JSONDecodeError:
            continue
        if not isinstance(arguments, Mapping):
            continue
        if name == "search_action":
            keywords = arguments.get("keywords")
            if isinstance(keywords, str) and keywords.strip():
                return _normalize_webshop_action_text(f"search[{keywords.strip()}]")
            continue
        value = arguments.get("value")
        if isinstance(value, str) and value.strip():
            return _normalize_webshop_action_text(f"click[{value.strip()}]")

    direct_matches = list(re.finditer(r"\b(search|click)\[([^\]]+)\]", text, flags=re.IGNORECASE))
    for match in reversed(direct_matches):
        return _normalize_webshop_action_text(f"{match.group(1).lower()}[{match.group(2).strip()}]")
    return None


def _normalize_webshop_action_text(action: str) -> str:
    kind, value = _split_webshop_action(action)
    if not kind:
        return action.strip()
    if kind == "click":
        product_id = _normalize_webshop_product_id(value)
        if product_id is not None:
            value = product_id
        elif _is_webshop_buy_now_action(value):
            value = "Buy Now"
        else:
            value = " ".join(value.strip().split())
    else:
        value = " ".join(value.strip().split()).lower()
    return f"{kind}[{value}]"


TOKEN_RE = re.compile(r"[a-z0-9]+")


PRICE_RE = re.compile(r"price\s*:\s*\$\s*([0-9]+(?:\.[0-9]+)?)", re.I)


LIMIT_RE = re.compile(
    r"(?:under|below|less than|lower than|no more than|at most|max(?:imum)?)\s*\$?\s*([0-9]+(?:\.[0-9]+)?)",
    re.I,
)


STOPWORDS = frozenset(
    "a an and are as at be buy can for from get i in is it looking me my need of on or please "
    "product than that the this to want which with would price dollar dollars under below lower less".split()
)


def action(step: dict[str, Any]) -> str:
    meta = step.get("metadata") if isinstance(step, dict) else None
    chosen = meta.get("chosen_output_metadata") if isinstance(meta, dict) else None
    value = chosen.get("webshop_action_text") if isinstance(chosen, dict) else None
    return str(value or "").strip().lower()


def instruction(record: dict[str, Any], tdp: dict[str, Any]) -> str:
    text = str(tdp.get("prompt") or record.get("question") or "")
    match = re.search(r"Instruction:\s*\[SEP\]\s*(.*?)\s*\[SEP\]\s*Search", text, re.I | re.S)
    return (match.group(1) if match else text).strip().lower()


def product_metadata(tdp: dict[str, Any], asin: str) -> tuple[str, float | None]:
    asin = asin.lower()
    for step in tdp.get("steps") or []:
        if action(step) != f"click[{asin}]":
            continue
        meta = step.get("metadata") or {}
        observation = str(meta.get("observation") or "")
        pieces = [part.strip() for part in observation.split("[SEP]")]
        for index, part in enumerate(pieces):
            found = PRICE_RE.search(part)
            if found:
                title = pieces[index - 1] if index else "unknown"
                return title.lower(), float(found.group(1))
    return "unknown", None


def parse_purchase(bucket: str) -> tuple[str, tuple[str, ...]] | None:
    if not bucket.startswith("purchase:"):
        return None
    head, _, tail = bucket.partition("|options:")
    asin = head.removeprefix("purchase:").strip().lower()
    options = () if tail in ("", "none") else tuple(sorted(x.strip().lower() for x in tail.split(",") if x.strip()))
    return asin, options


def tokens(text: str) -> set[str]:
    return {value for value in TOKEN_RE.findall(text.lower()) if len(value) >= 3 and value not in STOPWORDS}


def price_relation(request: str, price: float | None) -> str:
    match = LIMIT_RE.search(request)
    if not match or price is None:
        return "price-unknown"
    return "price-pass" if price <= float(match.group(1)) else "price-fail"


def signatures(request: str, title: str, price: float | None, options: tuple[str, ...]) -> tuple[str, str]:
    wanted = tokens(request)
    observed = tokens(title + " " + " ".join(options))
    overlap = sorted(wanted & observed)
    option_overlap = bool(tokens(" ".join(options)) & wanted)
    relation = price_relation(request, price)
    attribute = f"tok={','.join(overlap) or 'none'}|opt={int(option_overlap)}|{relation}"
    coverage = len(overlap) / max(1, len(wanted))
    coverage_bin = "zero" if coverage == 0 else "low" if coverage < .25 else "mid" if coverage < .5 else "high"
    pattern = f"coverage={coverage_bin}|opt={int(option_overlap)}|{relation}"
    return attribute, pattern
