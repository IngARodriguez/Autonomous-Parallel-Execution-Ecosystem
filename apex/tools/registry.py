"""Tool registry: name → :class:`Tool` lookup that runs calls safely.

The registry is the only object Workers talk to during the tool loop.
It owns the workspace boundary, normalises errors, and produces the
catalogue text injected into the Worker's user prompt so the model
knows what's available.
"""

from __future__ import annotations

import logging
from typing import Iterable, Optional

from apex.tools.base import Tool, ToolCall, ToolError, ToolResult
from apex.tools.workspace import WorkspaceRoot, WorkspaceSecurityError

_logger = logging.getLogger(__name__)

#: Cap on bytes returned by a single tool call. Long outputs are
#: truncated and ``ToolResult.truncated=True`` is set so the worker
#: can decide whether to re-call with a narrower scope.
DEFAULT_MAX_OUTPUT_BYTES: int = 4000


class ToolRegistry:
    """Holds a set of :class:`Tool` instances and runs calls on them.

    The registry is **immutable after construction** — re-create one
    if you need a different tool set. This avoids races when multiple
    workers share the same registry across an async batch.
    """

    def __init__(
        self,
        tools: Iterable[Tool],
        *,
        workspace: Optional[WorkspaceRoot] = None,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> None:
        self._tools: dict[str, Tool] = {}
        for t in tools:
            if t.name in self._tools:
                raise ValueError(f"duplicate tool name: {t.name!r}")
            self._tools[t.name] = t
        self._workspace = workspace or WorkspaceRoot.from_env()
        self._max_output_bytes = max(256, int(max_output_bytes))

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def names(self) -> list[str]:
        """Names of available tools, sorted."""
        return sorted(self._tools.keys())

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    @property
    def workspace(self) -> WorkspaceRoot:
        return self._workspace

    # ------------------------------------------------------------------
    # Catalogue rendering for the Worker prompt
    # ------------------------------------------------------------------
    def render_catalogue(self) -> str:
        """Build the human-readable tool list injected into the prompt.

        Format is plain bullet text — no JSON Schema dump. Models
        follow plain English better than nested schema in tests we
        ran during Phase 9 design.
        """
        lines = []
        for name in self.names():
            tool = self._tools[name]
            params = ", ".join(
                f"{p}: {props.get('type', 'any')}"
                for p, props in (tool.schema or {}).get("properties", {}).items()
            )
            lines.append(f"- {tool.name}({params}) — {tool.description}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def run(self, call: ToolCall) -> ToolResult:
        """Look up the tool and run it. Never raises."""
        tool = self._tools.get(call.tool)
        if tool is None:
            return ToolResult(
                ok=False,
                output=(
                    f"unknown tool {call.tool!r}; available: "
                    f"{', '.join(self.names()) or '(none)'}"
                ),
            )
        try:
            result = tool.run(call.args, workspace=self._workspace)
        except WorkspaceSecurityError as exc:
            return ToolResult(ok=False, output=f"workspace error: {exc}")
        except ToolError as exc:
            _logger.warning("tool %s raised ToolError: %s", call.tool, exc)
            return ToolResult(ok=False, output=f"tool error: {exc}")
        except Exception as exc:  # noqa: BLE001 — last-resort safety net
            _logger.exception("tool %s crashed", call.tool)
            return ToolResult(ok=False, output=f"unexpected tool failure: {exc!r}")

        return self._maybe_truncate(result)

    def _maybe_truncate(self, result: ToolResult) -> ToolResult:
        """Clip ``result.output`` to ``max_output_bytes`` for context budget."""
        text = result.output or ""
        encoded = text.encode("utf-8", errors="replace")
        if len(encoded) <= self._max_output_bytes:
            return result
        clipped = encoded[: self._max_output_bytes].decode("utf-8", errors="replace")
        return ToolResult(
            ok=result.ok,
            output=clipped + "\n... [truncated]",
            truncated=True,
        )


def build_default_registry(
    workspace: Optional[WorkspaceRoot] = None,
    *,
    include_writes: bool = False,
) -> ToolRegistry:
    """Construct a registry with the built-in tools.

    By default the registry holds the **read-only** tool surface:

    * Phase 9 file inspection — ``read_file``, ``list_directory``,
      ``search_text``.
    * Phase 10.1 security / static analysis — ``run_bandit``,
      ``run_ruff``, ``run_pip_audit``.
    * Phase 10.3 external research — ``web_search``.

    Phase 13 ``include_writes=True`` adds the write-capability
    tools — ``write_file`` and ``create_directory`` — to the
    returned registry. **The default is ``False``** because writing
    is a higher trust level than reading: a confused or adversarial
    worker can corrupt the operator's files. The opt-in is
    ``run_apex(enable_writes=True)`` or ``APEX_WRITE_ENABLED=1``.

    Phase 10.1 tools require their binaries to be installed in the
    APEX environment — when they aren't, the tool reports a clean
    "not installed" message at call time rather than failing here
    at construction.
    """
    from apex.tools.builtins import (
        create_directory,
        list_directory,
        read_file,
        run_bandit,
        run_pip_audit,
        run_ruff,
        search_text,
        web_search,
        write_file,
    )

    tools = [
        read_file.READ_FILE,
        list_directory.LIST_DIRECTORY,
        search_text.SEARCH_TEXT,
        run_bandit.RUN_BANDIT,
        run_ruff.RUN_RUFF,
        run_pip_audit.RUN_PIP_AUDIT,
        web_search.WEB_SEARCH,
    ]
    if include_writes:
        tools.extend(
            [write_file.WRITE_FILE, create_directory.CREATE_DIRECTORY]
        )
    return ToolRegistry(tools, workspace=workspace)


__all__ = [
    "DEFAULT_MAX_OUTPUT_BYTES",
    "ToolRegistry",
    "build_default_registry",
]
