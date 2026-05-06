"""``read_file(path)`` — return the textual contents of a file.

Only files whose resolved path lies inside the workspace are
readable. Binary files are detected by null-byte heuristic and
refused — APEX agents are text-in-text-out, so a binary blob would
just bloat the context window with garbage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from apex.tools.base import ToolResult
from apex.tools.workspace import WorkspaceRoot, WorkspaceSecurityError


#: Hard cap so a worker can't accidentally suck a 100 MB log into context.
#: The registry's general truncation kicks in too, but this is a faster
#: rejection path for clearly-too-large files.
_MAX_FILE_BYTES: int = 200_000


@dataclass(frozen=True)
class _ReadFile:
    name: str = "read_file"
    description: str = (
        "Read the textual contents of a file inside the workspace. "
        "The path is relative to the workspace root."
    )
    schema: dict[str, Any] = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "file path"},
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

        if not target.exists():
            return ToolResult(ok=False, output=f"file not found: {path_arg}")
        if not target.is_file():
            return ToolResult(
                ok=False, output=f"not a file: {path_arg} (use list_directory)"
            )

        size = target.stat().st_size
        if size > _MAX_FILE_BYTES:
            return ToolResult(
                ok=False,
                output=(
                    f"file too large to read in one call: {size} bytes "
                    f"(limit {_MAX_FILE_BYTES})"
                ),
            )

        try:
            data = target.read_bytes()
        except OSError as exc:
            return ToolResult(ok=False, output=f"cannot read {path_arg}: {exc}")

        if b"\x00" in data[:4096]:
            return ToolResult(
                ok=False,
                output=f"file looks binary, refusing to feed bytes to the model: {path_arg}",
            )

        text = data.decode("utf-8", errors="replace")
        return ToolResult(ok=True, output=text)


READ_FILE = _ReadFile()

__all__ = ["READ_FILE"]
