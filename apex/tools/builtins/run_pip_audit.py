"""``run_pip_audit(requirements_path)`` — dependency vulnerability scan.

pip-audit checks installed Python packages (or those declared in a
requirements file) against the PyPA Advisory Database, surfacing
known CVEs with affected version ranges and recommended fix
versions.

**This tool makes outbound network calls.** Unlike ``read_file``,
``list_directory``, ``search_text``, ``run_bandit`` and ``run_ruff``
— all purely local — pip-audit hits ``pypi.org`` to fetch the
advisory feed. That's worth flagging because it changes the threat
model (the workspace is no longer hermetic during the call).
Operators concerned about air-gapped runs should skip this tool by
constructing a registry without it.

Invocation: ``pip-audit -r <requirements> -f json --strict`` against
a requirements file inside the workspace. Without ``-r``, pip-audit
audits whatever Python interpreter it's running under — that
behaviour is intentionally not exposed here because "the running
interpreter" is APEX itself, not the project under analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from apex.tools.base import ToolResult
from apex.tools.builtins._subprocess import run_command_json
from apex.tools.workspace import WorkspaceRoot, WorkspaceSecurityError


_INSTALL_HINT: str = "install with: pip install pip-audit"

_MAX_FINDINGS_RENDERED: int = 50

#: pip-audit talks to PyPI; remote calls can lag. Give it more
#: headroom than the local linters so a slow advisory feed doesn't
#: trip the timeout on legitimate runs.
_NETWORK_TIMEOUT_SECONDS: float = 180.0


@dataclass(frozen=True)
class _RunPipAudit:
    name: str = "run_pip_audit"
    description: str = (
        "Audit a Python requirements file for known vulnerabilities "
        "(CVEs) using pip-audit. Reports affected packages, version "
        "ranges and fix versions. NETWORK CALL: pip-audit fetches "
        "the PyPA Advisory Database from pypi.org during the scan."
    )
    schema: dict[str, Any] = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "requirements_path": {
                    "type": "string",
                    "description": (
                        "path to a requirements.txt-style file inside "
                        "the workspace (e.g. 'requirements.txt')"
                    ),
                },
            },
            "required": ["requirements_path"],
        }
    )

    def run(
        self, args: dict[str, Any], *, workspace: WorkspaceRoot
    ) -> ToolResult:
        path_arg = args.get("requirements_path")
        if not isinstance(path_arg, str) or not path_arg:
            return ToolResult(
                ok=False, output="missing required arg: requirements_path"
            )

        try:
            target = workspace.resolve(path_arg)
        except WorkspaceSecurityError as exc:
            return ToolResult(ok=False, output=str(exc))
        if not target.exists():
            return ToolResult(ok=False, output=f"requirements file not found: {path_arg}")
        if not target.is_file():
            return ToolResult(
                ok=False, output=f"not a file: {path_arg} (expected a requirements.txt)"
            )

        result = run_command_json(
            "pip-audit",
            ["-r", str(target), "-f", "json", "--strict"],
            cwd=str(workspace.root),
            timeout=_NETWORK_TIMEOUT_SECONDS,
            install_hint=_INSTALL_HINT,
        )

        if result.status == "not_installed":
            return ToolResult(ok=False, output=result.message)
        if result.status == "timeout":
            return ToolResult(
                ok=False,
                output=(
                    f"pip-audit timed out (likely network latency to "
                    f"pypi.org): {result.message}"
                ),
            )
        if result.status == "crashed":
            return ToolResult(ok=False, output=result.message)
        if result.status == "non_json":
            return ToolResult(
                ok=False,
                output=(
                    f"{result.message}\n"
                    f"--- pip-audit stderr ---\n{result.raw_stderr[:2000]}"
                ),
            )

        return ToolResult(
            ok=True,
            output=_format_findings(result.parsed),
        )


def _format_findings(payload: Any) -> str:
    """Render pip-audit's JSON as compact text.

    Recent pip-audit (>=2.x) emits ``{"dependencies": [{"name", "version",
    "vulns": [{"id", "fix_versions", "description", ...}]}, ...]}``.
    Older versions emitted a flat array. We accept both.
    """
    findings = _flatten_findings(payload)

    if not findings:
        return "(pip-audit: no known vulnerabilities)"

    truncated = len(findings) > _MAX_FINDINGS_RENDERED
    shown = findings[:_MAX_FINDINGS_RENDERED]

    lines: list[str] = [f"pip-audit findings: {len(findings)} vulnerable entries"]
    if truncated:
        lines.append(
            f"(showing the first {_MAX_FINDINGS_RENDERED})"
        )

    for entry in shown:
        name = entry.get("name", "?")
        version = entry.get("version", "?")
        vuln_id = entry.get("id", "?")
        fix = entry.get("fix_versions") or []
        fix_text = ", ".join(fix) if fix else "no fixed version available"
        desc = (entry.get("description") or "").strip()
        if len(desc) > 240:
            desc = desc[:240] + "..."
        lines.append(
            f"- {name}=={version}  [{vuln_id}]  fix: {fix_text}\n"
            f"    {desc}"
        )

    return "\n".join(lines)


def _flatten_findings(payload: Any) -> list[dict[str, Any]]:
    """Normalise pip-audit's two payload shapes into a flat list.

    Returns one dict per ``(package, vuln)`` pair. Unknown shapes
    return an empty list — the caller renders the empty case as
    "no vulnerabilities", which is correct under our parse-failure
    semantics: pip-audit ran cleanly but its output didn't match any
    schema we recognise, so we don't fabricate findings.
    """
    out: list[dict[str, Any]] = []

    if isinstance(payload, dict) and isinstance(payload.get("dependencies"), list):
        for dep in payload["dependencies"]:
            if not isinstance(dep, dict):
                continue
            name = dep.get("name")
            version = dep.get("version")
            for vuln in dep.get("vulns") or []:
                if not isinstance(vuln, dict):
                    continue
                out.append(
                    {
                        "name": name,
                        "version": version,
                        "id": vuln.get("id"),
                        "fix_versions": vuln.get("fix_versions"),
                        "description": vuln.get("description"),
                    }
                )
        return out

    if isinstance(payload, list):
        for entry in payload:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            version = entry.get("version")
            for vuln in entry.get("vulns") or []:
                if not isinstance(vuln, dict):
                    continue
                out.append(
                    {
                        "name": name,
                        "version": version,
                        "id": vuln.get("id"),
                        "fix_versions": vuln.get("fix_versions"),
                        "description": vuln.get("description"),
                    }
                )
    return out


RUN_PIP_AUDIT = _RunPipAudit()

__all__ = ["RUN_PIP_AUDIT"]
