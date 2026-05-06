"""``search_text(pattern, path=".", max_results=50)`` — grep-like search.

Walks the workspace from ``path`` and returns matching lines as
``relative/path:linenumber:line``. The implementation is a pure
Python ``re`` walk — no shelling out — so behaviour is identical
across operating systems and there's no command-injection risk
even if the pattern contains shell metacharacters.

Limitations:
* Skips directories named ``.git``, ``.venv``, ``node_modules``,
  ``__pycache__``, ``.pytest_cache``, ``dist``, ``build`` — these
  are noisy and not what the user typically asks about.
* Skips files larger than 1 MB (likely binary or a log; would
  blow the budget anyway).
* Stops at ``max_results`` matches (default 50).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from apex.tools.base import ToolResult
from apex.tools.workspace import WorkspaceRoot, WorkspaceSecurityError


_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
        ".apex",
    }
)

_FILE_SIZE_LIMIT: int = 1_000_000
_DEFAULT_MAX_RESULTS: int = 50
_HARD_MAX_RESULTS: int = 200


@dataclass(frozen=True)
class _SearchText:
    name: str = "search_text"
    description: str = (
        "Search for a regex pattern across files in the workspace. "
        "Returns lines as 'relative/path:lineno:matched_line'. "
        "Skips noisy directories (.git, .venv, node_modules, ...) and "
        "files larger than 1 MB."
    )
    schema: dict[str, Any] = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Python regex"},
                "path": {
                    "type": "string",
                    "description": "subdirectory to limit the search (default '.')",
                },
                "max_results": {
                    "type": "integer",
                    "description": f"max matches to return (default {_DEFAULT_MAX_RESULTS}, hard cap {_HARD_MAX_RESULTS})",
                },
            },
            "required": ["pattern"],
        }
    )

    def run(
        self, args: dict[str, Any], *, workspace: WorkspaceRoot
    ) -> ToolResult:
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            return ToolResult(ok=False, output="missing required arg: pattern")

        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return ToolResult(ok=False, output=f"invalid regex: {exc}")

        raw_path = args.get("path", ".")
        if not isinstance(raw_path, str) or not raw_path:
            raw_path = "."

        max_results_arg = args.get("max_results", _DEFAULT_MAX_RESULTS)
        try:
            max_results = min(int(max_results_arg), _HARD_MAX_RESULTS)
        except (TypeError, ValueError):
            max_results = _DEFAULT_MAX_RESULTS
        if max_results <= 0:
            max_results = _DEFAULT_MAX_RESULTS

        try:
            root = workspace.resolve(raw_path)
        except WorkspaceSecurityError as exc:
            return ToolResult(ok=False, output=str(exc))
        if not root.exists() or not root.is_dir():
            return ToolResult(
                ok=False, output=f"search root not a directory: {raw_path}"
            )

        matches: list[str] = []
        truncated = False
        workspace_root = workspace.root

        for file_path in _walk_files(root):
            if len(matches) >= max_results:
                truncated = True
                break
            try:
                if file_path.stat().st_size > _FILE_SIZE_LIMIT:
                    continue
                with file_path.open("r", encoding="utf-8", errors="replace") as fh:
                    for lineno, line in enumerate(fh, start=1):
                        if regex.search(line):
                            rel = file_path.relative_to(workspace_root)
                            matches.append(
                                f"{rel.as_posix()}:{lineno}:{line.rstrip()}"
                            )
                            if len(matches) >= max_results:
                                truncated = True
                                break
            except OSError:
                continue

        if not matches:
            return ToolResult(ok=True, output=f"(no matches for {pattern!r})")

        body = "\n".join(matches)
        return ToolResult(ok=True, output=body, truncated=truncated)


def _walk_files(root: Path):
    """Depth-first walk that skips noisy / large directories."""
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            entries = list(current.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.is_dir():
                if entry.name in _SKIP_DIRS:
                    continue
                stack.append(entry)
            elif entry.is_file():
                yield entry


SEARCH_TEXT = _SearchText()

__all__ = ["SEARCH_TEXT"]
