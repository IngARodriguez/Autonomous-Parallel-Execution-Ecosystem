"""Tests for the Phase 9 tool execution layer.

Covers:

* :class:`apex.tools.WorkspaceRoot` — path safety, escape rejection.
* Each built-in tool — happy path + the error branches the worker
  needs to differentiate (missing file, wrong type, binary, oversize).
* :class:`apex.tools.ToolRegistry` — name lookup, unknown-tool handling,
  output truncation, catalogue rendering.
* :func:`apex.tools.parse_worker_response` — distinguishes tool calls
  from final answers and reports parse errors honestly.
* Worker tool loop — feeds a worker a sequence of mocked model
  responses and verifies tool_call → tool_result → final flow plus
  the ``MAX_TOOL_CALLS_PER_TASK`` fuse.

No real model calls are made anywhere; the backend client is mocked.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from apex.agents.factory import create_worker
from apex.agents.worker import MAX_TOOL_CALLS_PER_TASK
from apex.core.enums import TaskComplexity, TaskStatus
from apex.core.messages import TaskAssignment
from apex.memory import Blackboard
from apex.tools import (
    ToolCall,
    ToolRegistry,
    ToolResult,
    WorkspaceRoot,
    WorkspaceSecurityError,
    build_default_registry,
    parse_worker_response,
)
from apex.tools.builtins.list_directory import LIST_DIRECTORY
from apex.tools.builtins.read_file import READ_FILE
from apex.tools.builtins.search_text import SEARCH_TEXT


# ────────────────────────────────────────────────────────────────────
# Fixtures
# ────────────────────────────────────────────────────────────────────


@pytest.fixture
def workspace(tmp_path: Path) -> WorkspaceRoot:
    """Lay out a small project the tools can poke at."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text(
        "def hello():\n    return 'world'\n", encoding="utf-8"
    )
    (tmp_path / "README.md").write_text("# Demo\n", encoding="utf-8")
    (tmp_path / "binary.bin").write_bytes(b"\x00\x01\x02ZZZ")
    return WorkspaceRoot(tmp_path)


@pytest.fixture
def registry(workspace: WorkspaceRoot) -> ToolRegistry:
    return build_default_registry(workspace)


# ────────────────────────────────────────────────────────────────────
# WorkspaceRoot
# ────────────────────────────────────────────────────────────────────


class TestWorkspaceRoot:
    def test_resolves_relative_inside_root(self, workspace: WorkspaceRoot) -> None:
        resolved = workspace.resolve("src/main.py")
        assert resolved.is_file()
        assert resolved.is_relative_to(workspace.root)

    def test_rejects_dotdot_escape(self, workspace: WorkspaceRoot) -> None:
        with pytest.raises(WorkspaceSecurityError, match="escapes"):
            workspace.resolve("../outside.txt")

    def test_rejects_absolute_outside_root(
        self, workspace: WorkspaceRoot, tmp_path: Path
    ) -> None:
        outsider = tmp_path.parent  # one level above the workspace
        with pytest.raises(WorkspaceSecurityError, match="escapes"):
            workspace.resolve(str(outsider))

    def test_rejects_empty_path(self, workspace: WorkspaceRoot) -> None:
        with pytest.raises(WorkspaceSecurityError):
            workspace.resolve("")

    def test_from_env_uses_cwd_by_default(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.delenv("APEX_WORKSPACE_ROOT", raising=False)
        monkeypatch.chdir(tmp_path)
        ws = WorkspaceRoot.from_env()
        assert ws.root == tmp_path.resolve()

    def test_from_env_honours_var(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("APEX_WORKSPACE_ROOT", str(tmp_path))
        ws = WorkspaceRoot.from_env()
        assert ws.root == tmp_path.resolve()


# ────────────────────────────────────────────────────────────────────
# Built-in tools
# ────────────────────────────────────────────────────────────────────


class TestReadFile:
    def test_happy_path(self, workspace: WorkspaceRoot) -> None:
        r = READ_FILE.run({"path": "src/main.py"}, workspace=workspace)
        assert r.ok is True
        assert "def hello" in r.output

    def test_missing_file(self, workspace: WorkspaceRoot) -> None:
        r = READ_FILE.run({"path": "src/nope.py"}, workspace=workspace)
        assert r.ok is False
        assert "not found" in r.output

    def test_directory_rejected(self, workspace: WorkspaceRoot) -> None:
        r = READ_FILE.run({"path": "src"}, workspace=workspace)
        assert r.ok is False
        assert "not a file" in r.output

    def test_binary_rejected(self, workspace: WorkspaceRoot) -> None:
        r = READ_FILE.run({"path": "binary.bin"}, workspace=workspace)
        assert r.ok is False
        assert "binary" in r.output.lower()

    def test_missing_arg(self, workspace: WorkspaceRoot) -> None:
        r = READ_FILE.run({}, workspace=workspace)
        assert r.ok is False
        assert "path" in r.output


class TestListDirectory:
    def test_happy_path(self, workspace: WorkspaceRoot) -> None:
        r = LIST_DIRECTORY.run({"path": "."}, workspace=workspace)
        assert r.ok is True
        # Directories carry a trailing slash so the model can navigate.
        assert "src/" in r.output
        assert "README.md" in r.output

    def test_default_path_is_workspace_root(
        self, workspace: WorkspaceRoot
    ) -> None:
        r = LIST_DIRECTORY.run({}, workspace=workspace)
        assert r.ok is True
        assert "src/" in r.output

    def test_file_rejected(self, workspace: WorkspaceRoot) -> None:
        r = LIST_DIRECTORY.run(
            {"path": "src/main.py"}, workspace=workspace
        )
        assert r.ok is False
        assert "not a directory" in r.output

    def test_escape_attempt(self, workspace: WorkspaceRoot) -> None:
        r = LIST_DIRECTORY.run(
            {"path": "../"}, workspace=workspace
        )
        assert r.ok is False
        assert "escape" in r.output.lower()


class TestSearchText:
    def test_finds_match(self, workspace: WorkspaceRoot) -> None:
        r = SEARCH_TEXT.run(
            {"pattern": "hello"}, workspace=workspace
        )
        assert r.ok is True
        assert "src/main.py" in r.output
        assert "def hello" in r.output

    def test_no_match(self, workspace: WorkspaceRoot) -> None:
        r = SEARCH_TEXT.run(
            {"pattern": "thisstringneverappears"}, workspace=workspace
        )
        assert r.ok is True
        assert "no matches" in r.output.lower()

    def test_invalid_regex(self, workspace: WorkspaceRoot) -> None:
        r = SEARCH_TEXT.run({"pattern": "[unbalanced"}, workspace=workspace)
        assert r.ok is False
        assert "invalid regex" in r.output

    def test_skips_noisy_dirs(
        self, workspace: WorkspaceRoot, tmp_path: Path
    ) -> None:
        # Drop a file inside .git that contains the pattern; it must
        # NOT show up in results.
        git_dir = tmp_path / ".git"
        git_dir.mkdir()
        (git_dir / "config").write_text("hello world", encoding="utf-8")
        r = SEARCH_TEXT.run({"pattern": "hello"}, workspace=workspace)
        assert ".git/config" not in r.output


# ────────────────────────────────────────────────────────────────────
# ToolRegistry
# ────────────────────────────────────────────────────────────────────


class TestToolRegistry:
    def test_registers_default_builtins(
        self, registry: ToolRegistry
    ) -> None:
        names = registry.names()
        # Phase 9 file tools + Phase 10.1 security tools + Phase 10.3
        # web_search.
        assert names == [
            "list_directory",
            "read_file",
            "run_bandit",
            "run_pip_audit",
            "run_ruff",
            "search_text",
            "web_search",
        ]

    def test_unknown_tool(self, registry: ToolRegistry) -> None:
        r = registry.run(ToolCall(tool="rm_rf", args={}))
        assert r.ok is False
        assert "unknown tool" in r.output

    def test_workspace_error_normalised(
        self, registry: ToolRegistry
    ) -> None:
        r = registry.run(
            ToolCall(tool="read_file", args={"path": "../etc/passwd"})
        )
        assert r.ok is False
        assert (
            "escape" in r.output.lower()
            or "workspace" in r.output.lower()
        )

    def test_truncates_long_output(
        self, workspace: WorkspaceRoot, tmp_path: Path
    ) -> None:
        # Force a truncation by reading a file longer than the cap.
        # The registry enforces a 256-byte floor on ``max_output_bytes``
        # so we set 300 and feed it 5000 bytes — output should be 300
        # plus the "\n... [truncated]" marker (about 16 bytes).
        big = tmp_path / "big.txt"
        big.write_text("x" * 5000, encoding="utf-8")
        small_reg = ToolRegistry(
            [READ_FILE], workspace=workspace, max_output_bytes=300
        )
        r = small_reg.run(
            ToolCall(tool="read_file", args={"path": "big.txt"})
        )
        assert r.ok is True
        assert r.truncated is True
        # Cap (300) + truncation marker (≈16). Allow margin for the
        # exact suffix string; we only care that truncation happened.
        size = len(r.output.encode("utf-8"))
        assert 300 <= size <= 330, f"unexpected truncated size: {size}"

    def test_catalogue_lists_each_tool(
        self, registry: ToolRegistry
    ) -> None:
        cat = registry.render_catalogue()
        for name in registry.names():
            assert name in cat


# ────────────────────────────────────────────────────────────────────
# parse_worker_response
# ────────────────────────────────────────────────────────────────────


class TestParseWorkerResponse:
    def test_recognises_tool_call(self) -> None:
        text = '```json\n{"tool_call": {"tool": "read_file", "args": {"path": "x"}}}\n```'
        wr = parse_worker_response(text)
        assert wr.tool_call is not None
        assert wr.tool_call.tool == "read_file"
        assert wr.tool_call.args == {"path": "x"}
        assert wr.final is None
        assert wr.parse_error is False

    def test_recognises_final_answer(self) -> None:
        text = '```json\n{"result": "ok", "approach_used": "did it", "lessons_learned": []}\n```'
        wr = parse_worker_response(text)
        assert wr.tool_call is None
        assert wr.final is not None
        assert wr.final["result"] == "ok"

    def test_unparseable_returns_parse_error(self) -> None:
        wr = parse_worker_response("not json at all")
        assert wr.parse_error is True
        assert wr.tool_call is None
        assert wr.final is None

    def test_tool_call_with_bad_shape_falls_through(self) -> None:
        # A dict with a tool_call key but the wrong inner shape is
        # treated as a final answer (loose tolerance — the worker
        # delivers whatever JSON it produced).
        text = '{"tool_call": "not_a_dict"}'
        wr = parse_worker_response(text)
        assert wr.tool_call is None
        assert wr.final is not None


# ────────────────────────────────────────────────────────────────────
# Worker tool loop
# ────────────────────────────────────────────────────────────────────


def _mock_client_yielding(responses: list[str]) -> Any:
    """Build a mock client whose ``messages.create`` returns the given
    text strings in order, wrapped in the Anthropic-shaped envelope
    the adapter exposes."""

    state = {"i": 0}

    class _Block:
        def __init__(self, text: str) -> None:
            self.text = text
            self.type = "text"

    class _Resp:
        def __init__(self, text: str) -> None:
            self.content = [_Block(text)]
            self.stop_reason = "end_turn"
            self.model = "mock"
            usage = MagicMock()
            usage.input_tokens = 0
            usage.output_tokens = 0
            self.usage = usage

    def create(**_kwargs: Any) -> Any:
        i = state["i"]
        state["i"] = i + 1
        if i >= len(responses):
            return _Resp("{}")
        return _Resp(responses[i])

    client = MagicMock()
    client.messages.create = create
    return client


def _assignment(tmp_path: Path, description: str = "look at main.py") -> TaskAssignment:
    return TaskAssignment(
        sender_id="orch",
        sender_role="ORCHESTRATOR",
        receiver_id="worker",
        conversation_id="c1",
        task_id="t1",
        description=description,
        context={},
        expected_output="report",
        complexity=TaskComplexity.SIMPLE,
        parent_task_id=None,
        requires_supervisor=False,
    )


class TestWorkerToolLoop:
    def test_single_tool_call_then_final(
        self, tmp_path: Path, workspace: WorkspaceRoot
    ) -> None:
        # Layout the workspace the worker will inspect.
        (tmp_path / "main.py").write_text("print('hi')\n", encoding="utf-8")
        ws = WorkspaceRoot(tmp_path)

        responses = [
            '```json\n{"tool_call": {"tool": "read_file", "args": {"path": "main.py"}}}\n```',
            '```json\n{"result": "file prints hi", "approach_used": "read it", "lessons_learned": []}\n```',
        ]
        client = _mock_client_yielding(responses)

        bb = Blackboard(tmp_path / ".apex")
        worker = create_worker(
            bb,
            complexity=TaskComplexity.SIMPLE,
            client=client,
            tool_registry=build_default_registry(ws),
        )
        result = worker.execute(_assignment(tmp_path))
        assert result.status == TaskStatus.COMPLETED
        assert result.output["result"] == "file prints hi"
        assert result.output["tool_iterations"] == 1

    def test_max_tool_calls_fuse(
        self, tmp_path: Path
    ) -> None:
        ws = WorkspaceRoot(tmp_path)
        # The model wants tools FOREVER. We only let it have
        # MAX_TOOL_CALLS_PER_TASK before the registry stops feeding
        # results. The worker eventually returns its degraded output.
        loop_call = (
            '```json\n{"tool_call": {"tool": "list_directory", "args": {"path": "."}}}\n```'
        )
        # All MAX+2 responses are tool_call attempts; on the cap-reached
        # turn we tell the worker "deliver now", so it has one final
        # chance. We set the very last response to a final answer so the
        # test exercises the "after cap, deliver" branch.
        responses = [loop_call] * (MAX_TOOL_CALLS_PER_TASK + 1) + [
            '```json\n{"result": "gave up", "approach_used": "stopped", "lessons_learned": []}\n```'
        ]
        client = _mock_client_yielding(responses)

        bb = Blackboard(tmp_path / ".apex")
        worker = create_worker(
            bb,
            complexity=TaskComplexity.SIMPLE,
            client=client,
            tool_registry=build_default_registry(ws),
        )
        result = worker.execute(_assignment(tmp_path))
        assert result.status == TaskStatus.COMPLETED
        assert result.output["tool_iterations"] >= MAX_TOOL_CALLS_PER_TASK
        assert result.output["result"] == "gave up"

    def test_legacy_path_when_registry_none(
        self, tmp_path: Path
    ) -> None:
        # Without a registry the Worker MUST fall back to the original
        # single-call path — the rest of the suite relies on it.
        client = _mock_client_yielding(
            [
                '```json\n{"result": "ok", "approach_used": "did it", "lessons_learned": []}\n```'
            ]
        )
        bb = Blackboard(tmp_path / ".apex")
        worker = create_worker(
            bb,
            complexity=TaskComplexity.SIMPLE,
            client=client,
            tool_registry=None,
        )
        result = worker.execute(_assignment(tmp_path))
        assert result.status == TaskStatus.COMPLETED
        assert "tool_iterations" not in result.output
