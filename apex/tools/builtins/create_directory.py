"""``create_directory(path)`` — create a directory tree inside the workspace.

Phase 13. Idempotent ``mkdir -p``: creating a directory that
already exists returns ``ok=True`` with a "already exists" note,
not an error. Workers building file trees should use this rather
than relying on ``write_file`` to materialise parents — clearer
intent in the audit log.

Like ``write_file`` this is a write-capability tool gated behind
``APEX_WRITE_ENABLED`` / ``run_apex(enable_writes=True)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from apex.tools.base import ToolResult
from apex.tools.workspace import WorkspaceRoot, WorkspaceSecurityError


@dataclass(frozen=True)
class _CreateDirectory:
    name: str = "create_directory"
    description: str = (
        "Create a directory inside the workspace, including any "
        "missing parent directories. Idempotent — succeeds silently "
        "if the directory already exists. Refuses if the path "
        "already exists as a regular file."
    )
    schema: dict[str, Any] = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "directory path, relative to workspace",
                },
            },
            "required": ["path"],
        }
    )

    def run(
        self, args: dict[str, Any], *, workspace: WorkspaceRoot
    ) -> ToolResult:
        path_arg = args.get("path")
        if not isinstance(path_arg, str) or not path_arg:
            return ToolResult(ok=False, output="missing required arg: path")

        try:
            target = workspace.resolve(path_arg)
        except WorkspaceSecurityError as exc:
            return ToolResult(ok=False, output=str(exc))

        if target.exists():
            if target.is_dir():
                return ToolResult(
                    ok=True,
                    output=f"directory already exists: {path_arg}",
                )
            return ToolResult(
                ok=False,
                output=(
                    f"path exists but is not a directory: {path_arg}. "
                    "Pick a different name or remove the conflicting file first."
                ),
            )

        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return ToolResult(
                ok=False, output=f"cannot create {path_arg}: {exc}"
            )

        try:
            relative = target.relative_to(workspace.root)
        except ValueError:
            return ToolResult(ok=True, output=f"created directory: {path_arg}")
        return ToolResult(
            ok=True, output=f"created directory: {relative.as_posix()}"
        )


CREATE_DIRECTORY = _CreateDirectory()

__all__ = ["CREATE_DIRECTORY"]
