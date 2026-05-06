"""Tool contract: the boundary between APEX's reasoning loop and capability code.

Every tool is a callable with a name, a schema and a ``run(args,
workspace)`` method. The schema is JSON-Schema-shaped enough for the
prompt that lists available tools to the worker — APEX does **not**
do strict schema validation; tools own their own arg parsing because
the LLM is approximate.

Tools never raise to the Worker — they wrap failures in
:class:`ToolResult` with ``ok=False``. The Worker feeds the textual
``output`` back into the model so the model can self-correct.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class ToolError(Exception):
    """Raised by tool implementations on programming bugs (not on
    user-facing failures — those go in :class:`ToolResult`)."""


@dataclass(frozen=True)
class ToolCall:
    """A single tool invocation parsed from a worker response."""

    tool: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResult:
    """Outcome of one :meth:`Tool.run` call.

    ``output`` is the human-readable text that gets folded into the
    next model turn. ``ok=False`` means the tool itself rejected the
    request (e.g. file not found, path escape) — the Worker still
    sees ``output`` and can try again with different args.

    ``truncated=True`` signals that the tool clipped a long output to
    fit token budgets; the worker can ask for a narrower call (e.g.
    ``read_file`` with line ranges in v2).
    """

    ok: bool
    output: str
    truncated: bool = False

    def to_message(self) -> str:
        """Render the result as it should appear in the worker's prompt."""
        status = "ok" if self.ok else "error"
        marker = "  [output truncated]" if self.truncated else ""
        return f"[tool_result status={status}]{marker}\n{self.output}"


class Tool(Protocol):
    """The minimal interface every concrete tool implements.

    A tool keeps no state across calls — workspace and any other
    runtime context is passed in per :meth:`run`. This makes tools
    trivially safe to share across agents and threads.
    """

    name: str
    description: str
    schema: dict[str, Any]

    def run(
        self, args: dict[str, Any], *, workspace: "WorkspaceRoot"
    ) -> ToolResult:
        """Execute the tool. Must NOT raise on user-facing errors."""
        ...


# Forward import to avoid a circular dependency at the module level.
from apex.tools.workspace import WorkspaceRoot  # noqa: E402

__all__ = [
    "Tool",
    "ToolCall",
    "ToolError",
    "ToolResult",
]
