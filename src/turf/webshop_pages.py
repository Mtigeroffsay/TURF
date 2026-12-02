from __future__ import annotations

import ast
import json
import re
import unicodedata


SKU = re.compile(r"b[a-z0-9]{9}")


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", str(s)).casefold().split())


def canon(s):
    # Keep digits, units, hyphens and punctuation: do not infer synonyms.
    return re.sub(r"\s*-\s*", "-", norm(s))


def request(text):
    m = re.search(r"Instruction:\s*\[SEP\]\s*([^\n]*?)\s*\[SEP\]", text or "", re.I)
    return canon(m[1]) if m else None


def menu(text):
    if not isinstance(text, str) or text.count("Available Actions:") != 1:
        return set()
    tail = text.partition("Available Actions:")[2].strip()
    if len(tail) > 16000:
        return set()
    try:
        obj = ast.literal_eval(tail)
    except (ValueError, SyntaxError, RecursionError):
        return set()
    if isinstance(obj, dict) and isinstance(obj.get("clickables"), list) and all(isinstance(s, str) for s in obj["clickables"]):
        return {canon(s) for s in obj["clickables"]}
    return set()


def page(text):
    """Require unambiguous visible option field ownership and item title."""
    offered = menu(text)
    if "buy now" not in offered:
        return None
    parts = [canon(v) for v in text.partition("Available Actions:")[0].split("[SEP]")]
    prev = [i for i,v in enumerate(parts) if v == "< prev"]
    price = [i for i,v in enumerate(parts) if v.startswith("price:")]
    if len(prev) != 1 or len(price) != 1 or not prev[0]+1 < price[0]:
        return None
    title = parts[price[0]-1]
    if not title:
        return None
    groups = {}; field = None
    for entry in parts[prev[0]+1:price[0]-1]:
        if entry not in offered:
            field = entry
            if field in groups or not field:
                return None
            groups[field] = []
        elif field is None:
            return None
        else:
            groups[field].append(entry)
    return title, groups


def action(step):
    # Single executed tool name and arguments, never candidate thoughts.
    line = str(step.get("realized_decision") or "")
    calls = re.findall(r"(?m)^\s*Tool:\s*(click_action|search_action)\(([^\n]*)\)\s*$", line)
    if len(calls) != 1:
        return None
    name, raw = calls[0]
    try:
        args = json.loads(raw)
    except ValueError:
        return None
    key = "value" if name == "click_action" else "keywords"
    if not isinstance(args,dict) or not isinstance(args.get(key),str):
        return None
    return name,canon(args[key])
