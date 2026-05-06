"""Tests for the Phase 10.1 security/analysis tools.

Each tool is exercised against a mocked ``subprocess.run`` — no
real bandit / ruff / pip-audit binary is invoked, so the suite runs
identically on contributors' machines regardless of whether they
have those tools installed.

What we cover per tool:

* binary not on PATH → ``ToolResult(ok=False)`` with install hint;
* successful invocation with realistic JSON output → findings
  rendered as expected;
* timeout → graceful failure;
* non-JSON stdout → graceful failure with stderr surfaced;
* path-escape rejection (the ``WorkspaceRoot`` guard).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from apex.tools import ToolCall, WorkspaceRoot
from apex.tools.builtins.run_bandit import RUN_BANDIT
from apex.tools.builtins.run_pip_audit import RUN_PIP_AUDIT
from apex.tools.builtins.run_ruff import RUN_RUFF


# ────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────


@pytest.fixture
def workspace(tmp_path: Path) -> WorkspaceRoot:
    """Workspace with one Python file and one requirements.txt."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text(
        "import pickle\n"
        "def load(b):\n"
        "    return pickle.loads(b)\n",
        encoding="utf-8",
    )
    (tmp_path / "requirements.txt").write_text(
        "requests==2.0.0\n", encoding="utf-8"
    )
    return WorkspaceRoot(tmp_path)


def _completed(stdout: str, stderr: str = "", returncode: int = 0):
    """Build the shape ``subprocess.run`` returns."""

    class _CP:
        pass

    cp = _CP()
    cp.stdout = stdout.encode("utf-8")
    cp.stderr = stderr.encode("utf-8")
    cp.returncode = returncode
    return cp


# ────────────────────────────────────────────────────────────────────
# bandit
# ────────────────────────────────────────────────────────────────────


_BANDIT_PAYLOAD = {
    "results": [
        {
            "filename": "src/main.py",
            "line_number": 3,
            "test_id": "B301",
            "test_name": "blacklist",
            "issue_severity": "MEDIUM",
            "issue_confidence": "HIGH",
            "issue_text": "Pickle library appears to be in use, "
            "possible security issue.",
        }
    ],
    "errors": [],
    "metrics": {
        "_totals": {"SEVERITY.HIGH": 0, "SEVERITY.MEDIUM": 1, "SEVERITY.LOW": 0, "loc": 3}
    },
}


class TestRunBandit:
    def test_not_installed_returns_clean_message(
        self, workspace: WorkspaceRoot
    ) -> None:
        with patch("apex.tools.builtins._subprocess.shutil.which", return_value=None):
            r = RUN_BANDIT.run({"path": "src"}, workspace=workspace)
        assert r.ok is False
        assert "bandit" in r.output and "install" in r.output

    def test_happy_path_renders_findings(
        self, workspace: WorkspaceRoot
    ) -> None:
        with patch(
            "apex.tools.builtins._subprocess.shutil.which",
            return_value="/usr/bin/bandit",
        ), patch(
            "apex.tools.builtins._subprocess.subprocess.run",
            return_value=_completed(
                json.dumps(_BANDIT_PAYLOAD), returncode=1
            ),
        ):
            r = RUN_BANDIT.run({"path": "src"}, workspace=workspace)

        assert r.ok is True
        assert "Bandit findings: 1 total" in r.output
        assert "B301" in r.output
        assert "MEDIUM" in r.output
        assert "Pickle library" in r.output
        assert "high=0" in r.output and "medium=1" in r.output

    def test_no_findings(self, workspace: WorkspaceRoot) -> None:
        empty = {"results": [], "errors": [], "metrics": {}}
        with patch(
            "apex.tools.builtins._subprocess.shutil.which",
            return_value="/x/bandit",
        ), patch(
            "apex.tools.builtins._subprocess.subprocess.run",
            return_value=_completed(json.dumps(empty), returncode=0),
        ):
            r = RUN_BANDIT.run({"path": "src"}, workspace=workspace)
        assert r.ok is True
        assert "no security issues" in r.output

    def test_timeout(self, workspace: WorkspaceRoot) -> None:
        with patch(
            "apex.tools.builtins._subprocess.shutil.which",
            return_value="/x/bandit",
        ), patch(
            "apex.tools.builtins._subprocess.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="bandit", timeout=1.0),
        ):
            r = RUN_BANDIT.run({"path": "src"}, workspace=workspace)
        assert r.ok is False
        assert "timed out" in r.output

    def test_non_json_stdout(self, workspace: WorkspaceRoot) -> None:
        with patch(
            "apex.tools.builtins._subprocess.shutil.which",
            return_value="/x/bandit",
        ), patch(
            "apex.tools.builtins._subprocess.subprocess.run",
            return_value=_completed(
                "not json at all", stderr="ERROR: usage", returncode=2
            ),
        ):
            r = RUN_BANDIT.run({"path": "src"}, workspace=workspace)
        assert r.ok is False
        assert "could not parse" in r.output
        assert "ERROR: usage" in r.output

    def test_path_escape_rejected(self, workspace: WorkspaceRoot) -> None:
        r = RUN_BANDIT.run({"path": "../../etc"}, workspace=workspace)
        assert r.ok is False
        assert "escape" in r.output.lower()

    def test_missing_path_arg(self, workspace: WorkspaceRoot) -> None:
        r = RUN_BANDIT.run({}, workspace=workspace)
        assert r.ok is False
        assert "path" in r.output


# ────────────────────────────────────────────────────────────────────
# ruff
# ────────────────────────────────────────────────────────────────────


_RUFF_PAYLOAD = [
    {
        "code": "F401",
        "message": "`os` imported but unused",
        "filename": "src/main.py",
        "location": {"row": 1, "column": 1},
        "url": "https://docs.astral.sh/ruff/rules/unused-import",
    },
    {
        "code": "E501",
        "message": "line too long (120 > 100)",
        "filename": "src/main.py",
        "location": {"row": 12, "column": 100},
    },
]


class TestRunRuff:
    def test_not_installed(self, workspace: WorkspaceRoot) -> None:
        with patch("apex.tools.builtins._subprocess.shutil.which", return_value=None):
            r = RUN_RUFF.run({"path": "src"}, workspace=workspace)
        assert r.ok is False
        assert "ruff" in r.output and "install" in r.output

    def test_happy_path(self, workspace: WorkspaceRoot) -> None:
        captured: dict[str, Any] = {}

        def _spy_run(argv, **kwargs):
            captured["argv"] = argv
            return _completed(json.dumps(_RUFF_PAYLOAD), returncode=1)

        with patch(
            "apex.tools.builtins._subprocess.shutil.which",
            return_value="/x/ruff",
        ), patch(
            "apex.tools.builtins._subprocess.subprocess.run", side_effect=_spy_run
        ):
            r = RUN_RUFF.run({"path": "src"}, workspace=workspace)

        assert r.ok is True
        assert "ruff diagnostics: 2 total" in r.output
        assert "F401" in r.output
        assert "E501" in r.output
        # Phase 10.1 promise: never --fix.
        assert "--fix" not in captured["argv"]
        assert "--no-fix" in captured["argv"]

    def test_no_diagnostics(self, workspace: WorkspaceRoot) -> None:
        with patch(
            "apex.tools.builtins._subprocess.shutil.which", return_value="/x/ruff"
        ), patch(
            "apex.tools.builtins._subprocess.subprocess.run",
            return_value=_completed("[]", returncode=0),
        ):
            r = RUN_RUFF.run({"path": "src"}, workspace=workspace)
        assert r.ok is True
        assert "no issues" in r.output


# ────────────────────────────────────────────────────────────────────
# pip-audit
# ────────────────────────────────────────────────────────────────────


_PIP_AUDIT_PAYLOAD = {
    "dependencies": [
        {
            "name": "requests",
            "version": "2.0.0",
            "vulns": [
                {
                    "id": "GHSA-9hjg-9r4m-mvj7",
                    "fix_versions": ["2.20.0"],
                    "description": "Requests <2.20.0 leaks Authorization "
                    "header on redirects.",
                }
            ],
        }
    ]
}


class TestRunPipAudit:
    def test_not_installed(self, workspace: WorkspaceRoot) -> None:
        with patch("apex.tools.builtins._subprocess.shutil.which", return_value=None):
            r = RUN_PIP_AUDIT.run(
                {"requirements_path": "requirements.txt"}, workspace=workspace
            )
        assert r.ok is False
        assert "pip-audit" in r.output

    def test_happy_path_modern_payload(
        self, workspace: WorkspaceRoot
    ) -> None:
        with patch(
            "apex.tools.builtins._subprocess.shutil.which",
            return_value="/x/pip-audit",
        ), patch(
            "apex.tools.builtins._subprocess.subprocess.run",
            return_value=_completed(
                json.dumps(_PIP_AUDIT_PAYLOAD), returncode=0
            ),
        ):
            r = RUN_PIP_AUDIT.run(
                {"requirements_path": "requirements.txt"}, workspace=workspace
            )
        assert r.ok is True
        assert "1 vulnerable" in r.output
        assert "requests==2.0.0" in r.output
        assert "GHSA-9hjg-9r4m-mvj7" in r.output
        assert "2.20.0" in r.output

    def test_legacy_flat_array_payload(
        self, workspace: WorkspaceRoot
    ) -> None:
        legacy = [_PIP_AUDIT_PAYLOAD["dependencies"][0]]
        with patch(
            "apex.tools.builtins._subprocess.shutil.which",
            return_value="/x/pip-audit",
        ), patch(
            "apex.tools.builtins._subprocess.subprocess.run",
            return_value=_completed(json.dumps(legacy), returncode=0),
        ):
            r = RUN_PIP_AUDIT.run(
                {"requirements_path": "requirements.txt"}, workspace=workspace
            )
        assert r.ok is True
        assert "requests==2.0.0" in r.output

    def test_no_vulnerabilities(self, workspace: WorkspaceRoot) -> None:
        with patch(
            "apex.tools.builtins._subprocess.shutil.which",
            return_value="/x/pip-audit",
        ), patch(
            "apex.tools.builtins._subprocess.subprocess.run",
            return_value=_completed(
                json.dumps({"dependencies": []}), returncode=0
            ),
        ):
            r = RUN_PIP_AUDIT.run(
                {"requirements_path": "requirements.txt"}, workspace=workspace
            )
        assert r.ok is True
        assert "no known vulnerabilities" in r.output

    def test_missing_requirements_file(
        self, workspace: WorkspaceRoot
    ) -> None:
        r = RUN_PIP_AUDIT.run(
            {"requirements_path": "nope.txt"}, workspace=workspace
        )
        assert r.ok is False
        assert "not found" in r.output

    def test_directory_rejected(self, workspace: WorkspaceRoot) -> None:
        r = RUN_PIP_AUDIT.run(
            {"requirements_path": "src"}, workspace=workspace
        )
        assert r.ok is False
        assert "not a file" in r.output

    def test_path_escape_rejected(
        self, workspace: WorkspaceRoot
    ) -> None:
        r = RUN_PIP_AUDIT.run(
            {"requirements_path": "../../etc/hosts"}, workspace=workspace
        )
        assert r.ok is False
        assert "escape" in r.output.lower()


# ────────────────────────────────────────────────────────────────────
# Subprocess helper — env safety
# ────────────────────────────────────────────────────────────────────


class TestSubprocessEnv:
    def test_secrets_not_passed_to_subprocess(
        self, workspace: WorkspaceRoot, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """API keys in the parent env must NOT leak into spawned tools."""
        monkeypatch.setenv("APEX_OPENAI_API_KEY", "sk-secret")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-secret")
        monkeypatch.setenv("PATH", "/usr/bin")

        captured: dict[str, Any] = {}

        def _spy(argv, **kwargs):
            captured["env"] = kwargs.get("env")
            return _completed(json.dumps(_BANDIT_PAYLOAD), returncode=0)

        with patch(
            "apex.tools.builtins._subprocess.shutil.which",
            return_value="/x/bandit",
        ), patch(
            "apex.tools.builtins._subprocess.subprocess.run", side_effect=_spy
        ):
            RUN_BANDIT.run({"path": "src"}, workspace=workspace)

        env = captured["env"]
        assert env is not None, "subprocess must receive an explicit env"
        # PATH gets through (the binary needs to find itself).
        assert "PATH" in env
        # Secrets do NOT.
        assert "APEX_OPENAI_API_KEY" not in env
        assert "ANTHROPIC_API_KEY" not in env
