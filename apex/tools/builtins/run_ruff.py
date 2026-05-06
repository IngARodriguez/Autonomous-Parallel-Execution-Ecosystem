"""``run_ruff(path)`` — fast Python static analysis (ruff).

ruff covers the union of pylint + flake8 + isort + pyupgrade + many
more, executed as a single Rust binary that's typically 10-100×
faster than pylint. The output here is **lint diagnostics only** —
this tool deliberately never invokes ``ruff --fix`` because
auto-modifying source files would violate the v1 read-only
contract. The agent gets diagnostics; the human (or a future
write-tool) decides whether to apply fixes.

Invocation: ``ruff check <path> --output-format json``. Like
bandit, ruff exits with code 1 when it finds diagnostics — that's
expected, not a tool failure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from apex.tools.base import ToolResult
from apex.tools.builtins._subprocess import run_command_json
from apex.tools.workspace import WorkspaceRoot, WorkspaceSecurityError


_INSTALL_HINT: str = "install with: pip install ruff"

#: ruff can produce hundreds of diagnostics on a sloppy repo. Cap
#: the rendering to keep model context manageable; the agent can
#: re-call with a narrower path to drill in.
_MAX_FINDINGS_RENDERED: int = 80


@dataclass(frozen=True)
class _RunRuff:
    name: str = "run_ruff"
    description: str = (
        "Run ruff static analysis against a Python file or directory "
        "inside the workspace. Returns diagnostics with file, line, "
        "rule code and message. Read-only — never invokes --fix."
    )
    schema: dict[str, Any] = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "file or directory to lint, relative to the workspace",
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
        if not target.exists():
            return ToolResult(ok=False, output=f"path not found: {path_arg}")

        # ``check`` runs lint mode without modifying anything; the
        # explicit ``--no-fix`` is belt-and-braces in case a future
        # ruff default ever changes (also documents intent).
        result = run_command_json(
            "ruff",
            ["check", str(target), "--output-format", "json", "--no-fix"],
            cwd=str(workspace.root),
            install_hint=_INSTALL_HINT,
        )

        if result.status == "not_installed":
            return ToolResult(ok=False, output=result.message)
        if result.status == "timeout":
            return ToolResult(
                ok=False, output=f"ruff timed out: {result.message}"
            )
        if result.status == "crashed":
            return ToolResult(ok=False, output=result.message)
        if result.status == "non_json":
            return ToolResult(
                ok=False,
                output=(
                    f"{result.message}\n"
                    f"--- ruff stderr ---\n{result.raw_stderr[:2000]}"
                ),
            )

        return ToolResult(
            ok=True,
            output=_format_diagnostics(result.parsed),
        )


def _format_diagnostics(payload: Any) -> str:
    """Render ruff's JSON array as compact, model-readable text."""
    if not isinstance(payload, list):
        return f"unexpected ruff payload shape: {type(payload).__name__}"

    if not payload:
        return "(ruff: no issues found)"

    truncated = len(payload) > _MAX_FINDINGS_RENDERED
    rendered = payload[:_MAX_FINDINGS_RENDERED]

    lines: list[str] = [f"ruff diagnostics: {len(payload)} total"]
    if truncated:
        lines.append(
            f"(showing the first {_MAX_FINDINGS_RENDERED}; "
            "narrow the path to see the rest)"
        )

    # Track rule frequencies — useful summary for the model.
    by_code: dict[str, int] = {}

    for entry in rendered:
        if not isinstance(entry, dict):
            continue
        fname = entry.get("filename", "?")
        location = entry.get("location") or {}
        lineno = location.get("row", "?") if isinstance(location, dict) else "?"
        col = location.get("column", "?") if isinstance(location, dict) else "?"
        code = entry.get("code") or "?"
        message = (entry.get("message") or "").strip()
        url = entry.get("url")

        by_code[str(code)] = by_code.get(str(code), 0) + 1
        suffix = f"  ({url})" if url else ""
        lines.append(f"- {fname}:{lineno}:{col}  [{code}]  {message}{suffix}")

    if by_code:
        top = sorted(by_code.items(), key=lambda p: -p[1])[:5]
        lines.append("")
        lines.append("most frequent rules: " + ", ".join(
            f"{code}={count}" for code, count in top
        ))

    return "\n".join(lines)


RUN_RUFF = _RunRuff()

__all__ = ["RUN_RUFF"]
