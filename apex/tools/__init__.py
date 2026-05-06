"""Tool execution layer for APEX workers (Phase 9).

Tools are explicit, schema-described capabilities that a Worker can
invoke during ``_execute_task`` to gather information before producing
its final answer. The layer is **opt-in**: a Worker only sees and uses
tools when its factory was given a :class:`ToolRegistry`. Without one
(the default), Worker behaviour is identical to Phases 3-8.

Public API
----------

* :class:`Tool` — the protocol every concrete tool implements.
* :class:`ToolCall` — what the Worker emits when it wants a tool run.
* :class:`ToolResult` — what the registry returns to the Worker.
* :class:`ToolRegistry` — name → :class:`Tool` lookup; runs calls.
* :class:`WorkspaceRoot` — path-safety boundary; all builtins resolve
  paths against it and refuse to escape.
* :func:`build_default_registry` — constructs a registry with the v1
  read-only builtins (``read_file``, ``list_directory``, ``search_text``).

The Worker's tool-call loop, format and the prompt that describes
the catalogue to the model live in :mod:`apex.agents.worker`. Tools
themselves know nothing about the LLM.
"""

from __future__ import annotations

from apex.tools.base import Tool, ToolCall, ToolError, ToolResult
from apex.tools.parser import parse_worker_response
from apex.tools.registry import ToolRegistry, build_default_registry
from apex.tools.workspace import WorkspaceRoot, WorkspaceSecurityError

__all__ = [
    "Tool",
    "ToolCall",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "WorkspaceRoot",
    "WorkspaceSecurityError",
    "build_default_registry",
    "parse_worker_response",
]
