"""``list_directory(path=".")`` — list entries of a directory.

Returns a one-entry-per-line text block; directories are suffixed
with ``/`` so the model can navigate without a second call. Hidden
entries (starting with ``.``) are included — APEX targets developer
workspaces where dotfiles often matter (``.env``, ``.github/``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from apex.tools.base import ToolResult
from apex.tools.workspace import WorkspaceRoot, WorkspaceSecurityError


#: Cap entries per call. Beyond this we truncate with a hint so the
#: model can call again with a sub-path.
_MAX_ENTRIES: int = 500


@dataclass(frozen=True)
class _ListDirectory:
    name: str = "list_directory"
    description: str = (
        "List entries of a directory inside the workspace. Pass '.' for "
        "the workspace root. Directories are returned with a trailing '/'."
    )
    schema: dict[str, Any] = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "directory path (default '.')",
                },
            },
        }
    )

    def run(
        self, args: dict[str, Any], *, workspace: WorkspaceRoot
    ) -> ToolResult:
        raw = args.get("path", ".")
        if not isinstance(raw, str) or not raw:
            raw = "."

        try:
            target = workspace.resolve(raw)
        except WorkspaceSecurityError as exc:
            return ToolResult(ok=False, output=str(exc))

        if not target.exists():
            return ToolResult(ok=False, output=f"directory not found: {raw}")
        if not target.is_dir():
            return ToolResult(
                ok=False, output=f"not a directory: {raw} (use read_file)"
            )

        try:
            entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name))
        except OSError as exc:
            return ToolResult(ok=False, output=f"cannot list {raw}: {exc}")

        truncated = len(entries) > _MAX_ENTRIES
        if truncated:
            entries = entries[:_MAX_ENTRIES]

        lines = [f"{e.name}/" if e.is_dir() else e.name for e in entries]
        if not lines:
            return ToolResult(ok=True, output=f"(empty directory: {raw})")

        body = "\n".join(lines)
        return ToolResult(ok=True, output=body, truncated=truncated)


LIST_DIRECTORY = _ListDirectory()

__all__ = ["LIST_DIRECTORY"]
