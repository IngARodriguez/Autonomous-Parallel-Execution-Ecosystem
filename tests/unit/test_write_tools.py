"""Tests for the Phase 13 write-capability tools.

Covers:

* ``write_file`` — happy path, parent-dir auto-creation, refusal
  to overwrite by default, explicit overwrite, content size cap,
  string-only enforcement, atomicity (no leftover .apex-tmp on
  success), workspace-escape rejection, conflict with directory.
* ``create_directory`` — idempotent mkdir-p, conflict with file,
  workspace-escape rejection.
* Registry opt-in — ``build_default_registry`` excludes write
  tools by default and includes them when ``include_writes=True``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from apex.tools import (
    ToolCall,
    WorkspaceRoot,
    build_default_registry,
)
from apex.tools.builtins.create_directory import CREATE_DIRECTORY
from apex.tools.builtins.write_file import WRITE_FILE


# ────────────────────────────────────────────────────────────────────
# Fixtures
# ────────────────────────────────────────────────────────────────────


@pytest.fixture
def workspace(tmp_path: Path) -> WorkspaceRoot:
    return WorkspaceRoot(tmp_path)


# ────────────────────────────────────────────────────────────────────
# write_file
# ────────────────────────────────────────────────────────────────────


class TestWriteFile:
    def test_writes_a_new_file(
        self, workspace: WorkspaceRoot, tmp_path: Path
    ) -> None:
        r = WRITE_FILE.run(
            {"path": "hello.txt", "content": "world"}, workspace=workspace,
        )
        assert r.ok is True
        target = tmp_path / "hello.txt"
        assert target.read_text(encoding="utf-8") == "world"
        # Atomicity check: no leftover tempfile.
        assert not list(tmp_path.glob("*.apex-tmp"))

    def test_creates_missing_parent_directories(
        self, workspace: WorkspaceRoot, tmp_path: Path
    ) -> None:
        r = WRITE_FILE.run(
            {"path": "a/b/c/note.md", "content": "# hi"},
            workspace=workspace,
        )
        assert r.ok is True
        assert (tmp_path / "a/b/c/note.md").read_text(encoding="utf-8") == "# hi"

    def test_refuses_overwrite_by_default(
        self, workspace: WorkspaceRoot, tmp_path: Path
    ) -> None:
        (tmp_path / "x.txt").write_text("original", encoding="utf-8")
        r = WRITE_FILE.run(
            {"path": "x.txt", "content": "replacement"}, workspace=workspace,
        )
        assert r.ok is False
        assert "refusing to overwrite" in r.output
        # The file is unchanged.
        assert (tmp_path / "x.txt").read_text(encoding="utf-8") == "original"

    def test_overwrite_when_explicitly_requested(
        self, workspace: WorkspaceRoot, tmp_path: Path
    ) -> None:
        (tmp_path / "x.txt").write_text("original", encoding="utf-8")
        r = WRITE_FILE.run(
            {"path": "x.txt", "content": "replacement", "overwrite": True},
            workspace=workspace,
        )
        assert r.ok is True
        assert (tmp_path / "x.txt").read_text(encoding="utf-8") == "replacement"

    def test_path_escape_rejected(self, workspace: WorkspaceRoot) -> None:
        r = WRITE_FILE.run(
            {"path": "../../etc/passwd", "content": "owned"},
            workspace=workspace,
        )
        assert r.ok is False
        assert "escape" in r.output.lower()

    def test_string_only_content(
        self, workspace: WorkspaceRoot
    ) -> None:
        # bytes are not accepted in v1.
        r = WRITE_FILE.run(
            {"path": "x.bin", "content": b"not allowed"},  # type: ignore[arg-type]
            workspace=workspace,
        )
        assert r.ok is False
        assert "string" in r.output.lower()

    def test_size_cap_enforced(
        self, workspace: WorkspaceRoot
    ) -> None:
        # 200 KB + 1 char.
        big = "x" * (200_001)
        r = WRITE_FILE.run(
            {"path": "big.txt", "content": big}, workspace=workspace,
        )
        assert r.ok is False
        assert "too large" in r.output

    def test_directory_at_target_rejects(
        self, workspace: WorkspaceRoot, tmp_path: Path
    ) -> None:
        (tmp_path / "subdir").mkdir()
        r = WRITE_FILE.run(
            {"path": "subdir", "content": "x"}, workspace=workspace,
        )
        assert r.ok is False
        assert "directory" in r.output.lower()

    def test_missing_path_arg(self, workspace: WorkspaceRoot) -> None:
        r = WRITE_FILE.run(
            {"content": "x"}, workspace=workspace,
        )
        assert r.ok is False
        assert "path" in r.output

    def test_no_leftover_tempfile_on_failure(
        self, workspace: WorkspaceRoot, tmp_path: Path
    ) -> None:
        # An overwrite-refusal does NOT create a tempfile.
        (tmp_path / "x.txt").write_text("orig", encoding="utf-8")
        WRITE_FILE.run(
            {"path": "x.txt", "content": "new"}, workspace=workspace,
        )
        assert not list(tmp_path.glob("*.apex-tmp"))


# ────────────────────────────────────────────────────────────────────
# create_directory
# ────────────────────────────────────────────────────────────────────


class TestCreateDirectory:
    def test_creates_new_directory(
        self, workspace: WorkspaceRoot, tmp_path: Path
    ) -> None:
        r = CREATE_DIRECTORY.run(
            {"path": "src/utils"}, workspace=workspace,
        )
        assert r.ok is True
        assert (tmp_path / "src/utils").is_dir()

    def test_idempotent(self, workspace: WorkspaceRoot, tmp_path: Path) -> None:
        (tmp_path / "logs").mkdir()
        r = CREATE_DIRECTORY.run(
            {"path": "logs"}, workspace=workspace,
        )
        assert r.ok is True
        assert "already exists" in r.output

    def test_file_at_target_rejects(
        self, workspace: WorkspaceRoot, tmp_path: Path
    ) -> None:
        (tmp_path / "name").write_text("oops", encoding="utf-8")
        r = CREATE_DIRECTORY.run(
            {"path": "name"}, workspace=workspace,
        )
        assert r.ok is False
        assert "not a directory" in r.output

    def test_path_escape_rejected(self, workspace: WorkspaceRoot) -> None:
        r = CREATE_DIRECTORY.run(
            {"path": "../escape"}, workspace=workspace,
        )
        assert r.ok is False
        assert "escape" in r.output.lower()


# ────────────────────────────────────────────────────────────────────
# Registry opt-in
# ────────────────────────────────────────────────────────────────────


class TestRegistryOptIn:
    def test_default_excludes_writes(
        self, workspace: WorkspaceRoot
    ) -> None:
        reg = build_default_registry(workspace)
        names = reg.names()
        assert "write_file" not in names
        assert "create_directory" not in names

    def test_include_writes_adds_them(
        self, workspace: WorkspaceRoot
    ) -> None:
        reg = build_default_registry(workspace, include_writes=True)
        names = reg.names()
        assert "write_file" in names
        assert "create_directory" in names

    def test_writes_anchored_to_same_workspace(
        self, workspace: WorkspaceRoot, tmp_path: Path
    ) -> None:
        # When the registry is built with a workspace, writes via the
        # registry happen under that workspace — no env-var leakage
        # to a different APEX_WORKSPACE_ROOT.
        reg = build_default_registry(workspace, include_writes=True)
        result = reg.run(
            ToolCall(tool="write_file", args={"path": "a.txt", "content": "ok"})
        )
        assert result.ok is True
        assert (tmp_path / "a.txt").exists()
