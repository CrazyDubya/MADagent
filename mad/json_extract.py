"""Small JSON extraction helpers for LLM outputs."""

from __future__ import annotations

import json
from typing import Any


def extract_first_json_object(text: str) -> dict[str, Any] | None:
    """Extract and parse the first JSON object from text.

    This is intentionally forgiving for local-model outputs that may wrap JSON
    in prose/code fences.
    """
    if not text:
        return None
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    end = -1
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end < 0:
        return None
    snippet = text[start : end + 1]
    try:
        obj = json.loads(snippet)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None

