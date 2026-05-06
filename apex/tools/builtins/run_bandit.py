"""``run_bandit(path)`` — Python security linter (bandit).

Detects common security smells in Python source: SQL injection
patterns, hardcoded passwords, weak crypto (MD5 for hashing,
DES/3DES), dangerous deserialisation (``pickle.loads`` on untrusted
input), ``eval`` / ``exec`` of user input, ``yaml.load`` without
``Loader``, and many more. Bandit is the de-facto security linter
in the Python ecosystem.

Invocation: ``bandit -r <path> -f json``. Bandit exits with a
non-zero status when it finds issues — that is **expected** and
not treated as a failure here; the JSON on stdout is the result.

The tool requires bandit to be installed in the environment running
APEX (``pip install bandit``). When it isn't, the call returns a
clean ``ToolResult(ok=False, output="bandit is not installed...")``
rather than crashing — operators see exactly what to install.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from apex.tools.base import ToolResult
from apex.tools.builtins._subprocess import run_command_json
from apex.tools.workspace import WorkspaceRoot, WorkspaceSecurityError


_INSTALL_HINT: str = "install with: pip install bandit"

#: Cap on findings rendered in the tool output. Long lists overflow
#: the model's context budget; the registry's general truncation
#: would cut the JSON mid-string, so we truncate semantically here.
_MAX_FINDINGS_RENDERED: int = 50


@dataclass(frozen=True)
class _RunBandit:
    name: str = "run_bandit"
    description: str = (
        "Run the bandit security linter against a Python file or "
        "directory inside the workspace. Reports security issues "
        "(injection, weak crypto, dangerous deserialisation, etc.) "
        "with severity, confidence, file and line."
    )
    schema: dict[str, Any] = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "file or directory to scan, relative to the workspace",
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

        # ``-r`` recurses into directories; bandit handles single
        # files transparently with the same flag, so we always pass it.
        result = run_command_json(
            "bandit",
            ["-r", str(target), "-f", "json"],
            cwd=str(workspace.root),
            install_hint=_INSTALL_HINT,
        )

        if result.status == "not_installed":
            return ToolResult(ok=False, output=result.message)
        if result.status == "timeout":
            return ToolResult(
                ok=False,
                output=f"bandit timed out: {result.message}",
            )
        if result.status == "crashed":
            return ToolResult(ok=False, output=result.message)
        if result.status == "non_json":
            return ToolResult(
                ok=False,
                output=(
                    f"{result.message}\n"
                    f"--- bandit stderr ---\n{result.raw_stderr[:2000]}"
                ),
            )

        return ToolResult(
            ok=True,
            output=_format_findings(result.parsed),
        )


def _format_findings(payload: Any) -> str:
    """Render bandit's JSON report as compact, model-readable text.

    Bandit's JSON has the shape
    ``{"results": [...], "metrics": {...}, "errors": [...]}``;
    each result has ``filename``, ``line_number``, ``test_id``,
    ``test_name``, ``issue_severity``, ``issue_confidence`` and
    ``issue_text``. We dump the fields the supervisor / red team
    needs to act on, nothing else — full JSON would balloon context.
    """
    if not isinstance(payload, dict):
        return f"unexpected bandit payload shape: {type(payload).__name__}"

    results = payload.get("results") or []
    errors = payload.get("errors") or []
    metrics = payload.get("metrics") or {}

    if not isinstance(results, list):
        return "bandit returned non-list results"

    truncated = len(results) > _MAX_FINDINGS_RENDERED
    rendered_results = results[:_MAX_FINDINGS_RENDERED]

    lines: list[str] = []
    if not rendered_results:
        lines.append("(no security issues found)")
    else:
        lines.append(f"Bandit findings: {len(results)} total")
        if truncated:
            lines.append(
                f"(showing the first {_MAX_FINDINGS_RENDERED}; "
                f"narrow the path to see the rest)"
            )
        for entry in rendered_results:
            if not isinstance(entry, dict):
                continue
            fname = entry.get("filename", "?")
            line_no = entry.get("line_number", "?")
            severity = entry.get("issue_severity", "?")
            confidence = entry.get("issue_confidence", "?")
            test_id = entry.get("test_id", "?")
            test_name = entry.get("test_name", "?")
            text = (entry.get("issue_text") or "").strip()
            lines.append(
                f"- {fname}:{line_no}  [{test_id} {test_name}]  "
                f"severity={severity}  confidence={confidence}\n"
                f"    {text}"
            )

    if errors:
        lines.append("")
        lines.append(f"errors during scan: {len(errors)}")
        for err in errors[:5]:
            if isinstance(err, dict):
                lines.append(
                    f"- {err.get('filename', '?')}: {err.get('reason', '?')}"
                )

    totals = metrics.get("_totals") if isinstance(metrics, dict) else None
    if isinstance(totals, dict):
        lines.append("")
        lines.append(
            f"summary: high={totals.get('SEVERITY.HIGH', 0)} "
            f"medium={totals.get('SEVERITY.MEDIUM', 0)} "
            f"low={totals.get('SEVERITY.LOW', 0)} "
            f"loc={totals.get('loc', 0)}"
        )

    return "\n".join(lines)


RUN_BANDIT = _RunBandit()

__all__ = ["RUN_BANDIT"]
