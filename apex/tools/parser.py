"""Parser for the Worker tool-call protocol.

The Worker emits JSON in one of two shapes during the tool loop:

* **Tool call**::

      {"tool_call": {"tool": "<name>", "args": {...}}}

* **Final answer** (the existing Worker output shape, used when the
  worker is done and ready to deliver)::

      {"output": "...", "lessons_learned": [...]}

Both are parsed via :func:`apex.utils.json_parsing.extract_json_object`
so fences, prose preamble and trailing commas are tolerated. The
parser does **no** schema validation on the tool call args — that's
the tool's responsibility (see :class:`apex.tools.Tool`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from apex.tools.base import ToolCall
from apex.utils.json_parsing import extract_json_object


@dataclass
class WorkerResponse:
    """Outcome of parsing one model turn during the tool loop.

    Exactly one of ``tool_call`` or ``final`` is set in the happy
    path. ``parse_error=True`` signals neither shape was recoverable
    — callers usually treat this as "deliver whatever raw text we got
    and stop the loop".
    """

    tool_call: Optional[ToolCall] = None
    final: Optional[dict[str, Any]] = None
    raw: str = ""
    parse_error: bool = False


def parse_worker_response(text: str) -> WorkerResponse:
    """Decide whether ``text`` carries a tool call, a final answer, or junk."""
    if not text:
        return WorkerResponse(raw="", parse_error=True)

    parsed = extract_json_object(text)
    if parsed is None:
        return WorkerResponse(raw=text, parse_error=True)

    # Tool call branch — must have a string tool name and a dict of args
    # (args may be missing; treat as empty).
    raw_tc = parsed.get("tool_call")
    if isinstance(raw_tc, dict):
        name = raw_tc.get("tool")
        args = raw_tc.get("args", {})
        if isinstance(name, str) and name and isinstance(args, dict):
            return WorkerResponse(tool_call=ToolCall(tool=name, args=args), raw=text)

    # Final answer branch — anything else parsable is treated as the
    # worker's terminal output. We keep the dict as-is so the existing
    # downstream code (lessons_learned, output, approach_used, ...)
    # works unchanged.
    return WorkerResponse(final=parsed, raw=text)


__all__ = ["WorkerResponse", "parse_worker_response"]
