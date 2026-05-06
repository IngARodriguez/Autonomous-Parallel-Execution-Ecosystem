"""``write_file(path, content, overwrite=False)`` — write text to disk.

Phase 13. The first APEX tool that **modifies** the workspace
(unlike Phase 9's read-only file tools or Phase 10.1's static
analysers). Lives behind a separate opt-in
(:data:`APEX_WRITE_ENABLED` / ``run_apex(enable_writes=True)``)
because granting an agent write capability is a higher trust level
than read-only inspection — the operator must explicitly turn it
on.

Security model (in order of severity protections):

1. **Workspace boundary**: every path resolves through
   :class:`apex.tools.WorkspaceRoot`. Symlinks pointing outside the
   workspace, ``..`` traversal, and absolute paths outside the root
   all raise :class:`WorkspaceSecurityError` and the tool refuses.

2. **Refuses to overwrite by default**: if the target exists,
   ``write_file`` returns ``ToolResult(ok=False, ...)`` unless the
   caller passes ``overwrite=True`` explicitly. This protects the
   operator's existing files from being replaced silently by an
   over-eager agent.

3. **Content size cap**: 200 KB matches the read_file limit. A worker
   that wants to write more than this is almost certainly producing
   binary or unwise output for context-window reasons.

4. **Atomic writes**: content is written to a sibling tempfile and
   then renamed into place via :meth:`pathlib.Path.replace`. A crash
   mid-write leaves the existing file (or no file) intact rather
   than a half-written corruption.

5. **Text-only**: ``content`` must be a Python ``str``. The tool
   does not accept bytes; image / binary asset writing is out of
   scope for v1.

What this tool does NOT do:

* Append (use a single ``write_file(overwrite=True)`` with the full
  new content instead — explicit > implicit).
* Delete files (a separate tool would be needed; deferred).
* Set permissions, ownership, mtime — files inherit the umask of
  the APEX process.
* Write outside the workspace, even with ``overwrite=True``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from apex.tools.base import ToolResult
from apex.tools.workspace import WorkspaceRoot, WorkspaceSecurityError


#: Per-call cap on content size. Mirrors the ``read_file`` cap so the
#: read/write surface is symmetric — anything larger than this is
#: probably the wrong abstraction (the worker should split into
#: multiple files).
_MAX_CONTENT_BYTES: int = 200_000


@dataclass(frozen=True)
class _WriteFile:
    name: str = "write_file"
    description: str = (
        "Write text content to a file inside the workspace. "
        "Refuses to overwrite an existing file unless you pass "
        "overwrite=true explicitly. The path is relative to the "
        "workspace root. Parent directories are created automatically. "
        "Content is text only (str), max 200KB per call. Writes "
        "atomically — a crash mid-write leaves the existing file intact."
    )
    schema: dict[str, Any] = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "destination file path, relative to workspace",
                },
                "content": {
                    "type": "string",
                    "description": "text to write (max 200KB)",
                },
                "overwrite": {
                    "type": "boolean",
                    "description": (
                        "if true, replace an existing file at ``path``; "
                        "default false refuses to overwrite"
                    ),
                },
            },
            "required": ["path", "content"],
        }
    )

    def run(
        self, args: dict[str, Any], *, workspace: WorkspaceRoot
    ) -> ToolResult:
        path_arg = args.get("path")
        content = args.get("content")
        overwrite = bool(args.get("overwrite", False))

        if not isinstance(path_arg, str) or not path_arg:
            return ToolResult(ok=False, output="missing required arg: path")
        if not isinstance(content, str):
            return ToolResult(
                ok=False,
                output="content must be a string (text only; binary writes "
                "are out of scope for v1)",
            )
        encoded = content.encode("utf-8")
        if len(encoded) > _MAX_CONTENT_BYTES:
            return ToolResult(
                ok=False,
                output=(
                    f"content too large: {len(encoded)} bytes "
                    f"(limit {_MAX_CONTENT_BYTES}). Split into multiple "
                    "smaller files instead."
                ),
            )

        try:
            target = workspace.resolve(path_arg)
        except WorkspaceSecurityError as exc:
            return ToolResult(ok=False, output=str(exc))

        if target.exists():
            if target.is_dir():
                return ToolResult(
                    ok=False,
                    output=f"path is a directory: {path_arg} (use create_directory or pick a file path)",
                )
            if not overwrite:
                return ToolResult(
                    ok=False,
                    output=(
                        f"refusing to overwrite existing file: {path_arg}. "
                        "Pass overwrite=true to force, or pick a new path."
                    ),
                )

        # Materialise parent directories. ``parents=True, exist_ok=True``
        # is idempotent so creating ``a/b/c.txt`` from a fresh
        # workspace works in one call.
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return ToolResult(
                ok=False, output=f"cannot create parent of {path_arg}: {exc}"
            )

        # Atomic write: create a sibling tempfile, write, fsync-ish via
        # ``replace`` (rename is atomic on POSIX and Windows when
        # source and destination are on the same filesystem).
        tmp = target.with_suffix(target.suffix + ".apex-tmp")
        try:
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(target)
        except OSError as exc:
            # Best-effort cleanup of the tempfile; ignore secondary
            # failures because the primary error is what matters.
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            return ToolResult(
                ok=False, output=f"write failed for {path_arg}: {exc}"
            )

        try:
            relative = target.relative_to(workspace.root)
        except ValueError:
            relative = Path(path_arg)
        action = "overwrote" if overwrite and target.exists() else "wrote"
        return ToolResult(
            ok=True,
            output=(
                f"{action} {len(encoded)} bytes to {relative.as_posix()}"
            ),
        )


WRITE_FILE = _WriteFile()

__all__ = ["WRITE_FILE"]
