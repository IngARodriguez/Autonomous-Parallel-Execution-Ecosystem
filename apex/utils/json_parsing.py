"""Tolerant JSON extraction for model output.

Even capable cloud models occasionally wrap their responses in
``` ```json ... ``` ``` fences, leak a prose preamble, or emit
trailing commas before ``}`` / ``]``. Smaller / quantised models do
it constantly. The strict :func:`json.loads` rejects all of those.

This module exposes :func:`extract_json_object`, a defensive parser
that tries the cheap thing first and falls back through layers:

1. Strip an outermost ``` ``` ``` fence (with optional language tag).
2. Locate the first balanced ``{ ... }`` block via a brace counter
   that respects strings and escapes.
3. Strip trailing commas before ``}`` / ``]``.
4. ``json.loads`` the result.

Returns ``None`` only if every candidate substring fails to parse —
callers should treat that as a parse error and use a sensible fallback.
"""

from __future__ import annotations

import json
from typing import Any, Optional


def extract_json_object(text: str) -> Optional[dict[str, Any]]:
    """Return the first JSON object found in ``text``, or ``None``."""
    if not isinstance(text, str) or not text:
        return None

    candidates: list[str] = []
    stripped = text.strip()
    unfenced = _strip_outer_fence(stripped)
    if unfenced is not None and unfenced != stripped:
        candidates.append(unfenced)
    candidates.append(stripped)

    for candidate in candidates:
        block = _extract_first_object(candidate)
        if block is None:
            continue
        cleaned = _strip_trailing_commas(block)
        try:
            value = json.loads(cleaned)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _strip_outer_fence(text: str) -> Optional[str]:
    """Drop the outermost ``` ``` ``` fence if ``text`` starts with one."""
    if not text.startswith("```"):
        return None
    nl = text.find("\n")
    if nl == -1:
        return None
    body = text[nl + 1:]
    close = body.rfind("```")
    if close == -1:
        return body.rstrip()
    return body[:close].rstrip()


def _extract_first_object(text: str) -> Optional[str]:
    """Return the first balanced ``{ ... }`` substring, respecting strings."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def _strip_trailing_commas(text: str) -> str:
    """Remove trailing commas before ``}`` / ``]`` (outside strings)."""
    out: list[str] = []
    in_string = False
    escape = False
    for i, ch in enumerate(text):
        if escape:
            escape = False
            out.append(ch)
            continue
        if ch == "\\" and in_string:
            escape = True
            out.append(ch)
            continue
        if ch == '"':
            in_string = not in_string
            out.append(ch)
            continue
        if in_string:
            out.append(ch)
            continue
        if ch == ",":
            j = i + 1
            while j < len(text) and text[j] in " \t\r\n":
                j += 1
            if j < len(text) and text[j] in "}]":
                continue
        out.append(ch)
    return "".join(out)


__all__ = ["extract_json_object"]
