"""
APEX — Fase 3: suite de tests de los agentes
============================================
Todo mockeado: ningún test toca un backend real (OpenAI ni Anthropic).
La suite cubre los 8 bloques de la spec; el
bloque 8 (anti-loop) es el más crítico y se asegura de que un cuarto
agente nunca exista para la misma tarea.

Ejecutar con:
    pytest tests/unit/test_phase3_complete.py -v --tb=short
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from apex.agents import (
    BaseAgent,
    Orchestrator,
    Supervisor,
    Worker,
    create_orchestrator,
    create_supervisor,
    create_worker,
)
from apex.agents.exceptions import AgentAPIError
from apex.core.enums import (
    AgentRole,
    MessageType,
    TaskComplexity,
    TaskStatus,
)
from apex.core.messages import TaskAssignment, TaskResult
from apex.entry import run_apex
from apex.memory import ActiveMemory, Blackboard
from apex.memory.models import TaskSnapshot


# ─────────────────────────────────────────────
# HELPERS / FIXTURES
# ─────────────────────────────────────────────


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _mock_response(text: str) -> MagicMock:
    """Build a response object whose first content block exposes ``.text``."""
    block = MagicMock()
    block.text = text
    response = MagicMock()
    response.content = [block]
    return response


class ScriptedClient:
    """Mock model client that picks a response per-call.

    ``responder`` is a callable ``(messages, system, model) -> str``
    that returns the text the model should produce. Tests use this to
    simulate state-dependent behaviour without dealing with mock
    side-effect lists.
    """

    def __init__(self, responder):
        self.responder = responder
        self.messages = MagicMock()
        self.messages.create = MagicMock(side_effect=self._create)
        self.call_log: list[dict[str, Any]] = []

    def _create(self, *, model, max_tokens, system, messages):
        text = self.responder(messages=messages, system=system, model=model)
        self.call_log.append(
            {"model": model, "system": system, "messages": messages, "reply": text}
        )
        return _mock_response(text)


@pytest.fixture
def bb(tmp_path: Path) -> Blackboard:
    return Blackboard(tmp_path / "apex")


@pytest.fixture
def mock_client() -> MagicMock:
    """Default mock client whose ``messages.create`` returns a fixed text."""
    client = MagicMock()
    client.messages = MagicMock()
    client.messages.create = MagicMock(return_value=_mock_response("ok"))
    return client


def _assignment(
    *,
    task_id: str = "t1",
    description: str = "Process the dataset",
    expected: str = "A summary",
    complexity: TaskComplexity = TaskComplexity.SIMPLE,
    conv_id: str = "conv-1",
    parent_task_id: str | None = None,
) -> TaskAssignment:
    return TaskAssignment(
        sender_id="orch",
        sender_role=AgentRole.ORCHESTRATOR,
        receiver_id="w1",
        conversation_id=conv_id,
        task_id=task_id,
        description=description,
        expected_output=expected,
        complexity=complexity,
        parent_task_id=parent_task_id,
    )


# ─────────────────────────────────────────────
# BLOQUE 1 — BaseAgent
# ─────────────────────────────────────────────


class _TinyAgent(BaseAgent):
    """Concrete subclass used for BaseAgent unit tests."""

    role = AgentRole.WORKER


class TestBaseAgent:
    def test_construction_defaults(self, bb: Blackboard, mock_client: MagicMock) -> None:
        agent = _TinyAgent(
            agent_id="a-1",
            model="gpt-4o-mini",
            blackboard=bb,
            client=mock_client,
        )
        assert agent.agent_id == "a-1"
        assert agent.role == AgentRole.WORKER
        assert agent.model == "gpt-4o-mini"
        assert agent.conversation_history == []
        assert agent.max_tokens == 1000

    def test_max_tokens_ceiling_via_env(
        self, bb: Blackboard, mock_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``APEX_MAX_TOKENS`` clamps the agent's budget at construction."""
        monkeypatch.setenv("APEX_MAX_TOKENS", "1500")

        clamped = _TinyAgent(
            agent_id="a-clamp",
            model="gpt-4o-mini",
            blackboard=bb,
            client=mock_client,
            max_tokens=8000,
        )
        assert clamped.max_tokens == 1500

        # Below the ceiling → unchanged.
        small = _TinyAgent(
            agent_id="a-small",
            model="gpt-4o-mini",
            blackboard=bb,
            client=mock_client,
            max_tokens=500,
        )
        assert small.max_tokens == 500

    def test_max_tokens_ceiling_ignored_if_invalid(
        self, bb: Blackboard, mock_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for bad in ("", "abc", "0", "-100"):
            monkeypatch.setenv("APEX_MAX_TOKENS", bad)
            agent = _TinyAgent(
                agent_id="a-bad",
                model="gpt-4o-mini",
                blackboard=bb,
                client=mock_client,
                max_tokens=8000,
            )
            assert agent.max_tokens == 8000, f"value {bad!r} should be ignored"

    def test_call_api_builds_messages(
        self, bb: Blackboard, mock_client: MagicMock
    ) -> None:
        mock_client.messages.create.return_value = _mock_response("hello there")
        agent = _TinyAgent(
            agent_id="a-1",
            model="gpt-4o-mini",
            blackboard=bb,
            client=mock_client,
        )

        result = agent._call_api("sys prompt", "user msg")

        assert result == "hello there"
        kwargs = mock_client.messages.create.call_args.kwargs
        assert kwargs["model"] == "gpt-4o-mini"
        assert kwargs["system"] == "sys prompt"
        assert kwargs["messages"] == [{"role": "user", "content": "user msg"}]

    def test_call_api_appends_to_history(
        self, bb: Blackboard, mock_client: MagicMock
    ) -> None:
        mock_client.messages.create.return_value = _mock_response("hi")
        agent = _TinyAgent(
            agent_id="a-1",
            model="gpt-4o-mini",
            blackboard=bb,
            client=mock_client,
        )
        agent._call_api("sys", "first")
        agent._call_api("sys", "second", include_history=True)

        # First exchange + second exchange = 4 entries.
        assert len(agent.conversation_history) == 4
        assert agent.conversation_history[0] == {"role": "user", "content": "first"}
        assert agent.conversation_history[1] == {"role": "assistant", "content": "hi"}
        assert agent.conversation_history[2] == {"role": "user", "content": "second"}

        # The second call MUST have included history in its messages.
        second_call = mock_client.messages.create.call_args_list[1].kwargs["messages"]
        assert second_call[0] == {"role": "user", "content": "first"}
        assert second_call[1] == {"role": "assistant", "content": "hi"}
        assert second_call[2] == {"role": "user", "content": "second"}

    def test_call_api_retries_then_succeeds(
        self, bb: Blackboard, mock_client: MagicMock
    ) -> None:
        # First call raises, second succeeds.
        mock_client.messages.create.side_effect = [
            RuntimeError("transient"),
            _mock_response("recovered"),
        ]
        agent = _TinyAgent(
            agent_id="a-1",
            model="gpt-4o-mini",
            blackboard=bb,
            client=mock_client,
        )
        with patch("apex.agents.base_agent.time.sleep"):  # don't actually wait
            result = agent._call_api("sys", "msg")
        assert result == "recovered"
        assert mock_client.messages.create.call_count == 2

    def test_call_api_raises_after_exhausted_retries(
        self, bb: Blackboard, mock_client: MagicMock
    ) -> None:
        mock_client.messages.create.side_effect = RuntimeError("boom")
        agent = _TinyAgent(
            agent_id="a-1",
            model="gpt-4o-mini",
            blackboard=bb,
            client=mock_client,
        )
        with patch("apex.agents.base_agent.time.sleep"):
            with pytest.raises(AgentAPIError):
                agent._call_api("sys", "msg")
        assert mock_client.messages.create.call_count == 3  # 1 + 2 retries

    def test_call_api_records_token_usage_to_blackboard(
        self, bb: Blackboard, mock_client: MagicMock
    ) -> None:
        """After a successful call, ``response.usage`` is forwarded to the
        blackboard's running totals so cost is observable per-execution."""
        # Build a response with explicit usage fields so the helper picks them up.
        from apex.utils.openai_client import _ContentBlock, _ChatResponse, _Usage
        mock_client.messages.create.return_value = _ChatResponse(
            content=[_ContentBlock(text="ok")],
            usage=_Usage(input_tokens=120, output_tokens=45, total_tokens=165),
        )
        agent = _TinyAgent(
            agent_id="a-tk", model="gpt-4.1-mini",
            blackboard=bb, client=mock_client,
        )

        agent._call_api("sys", "msg")
        agent._call_api("sys", "msg2")

        usage = bb.get_token_usage()
        assert usage["input"] == 240
        assert usage["output"] == 90
        assert usage["total"] == 330
        assert usage["by_model"]["gpt-4.1-mini"] == {
            "input": 240, "output": 90, "calls": 2,
        }

    def test_call_api_with_no_usage_does_not_crash(
        self, bb: Blackboard, mock_client: MagicMock
    ) -> None:
        """Bare-mock client (no ``response.usage``) still works."""
        mock_client.messages.create.return_value = _mock_response("ok")
        agent = _TinyAgent(
            agent_id="a-no-usage", model="gpt-4.1-mini",
            blackboard=bb, client=mock_client,
        )
        agent._call_api("sys", "msg")
        # No tokens recorded — blackboard counters stay at zero.
        assert bb.get_token_usage()["total"] == 0

    def test_parse_json_response_fenced(self) -> None:
        out = BaseAgent._parse_json_response('Some preamble\n```json\n{"a": 1}\n```\nDone')
        assert out == {"a": 1}

    def test_parse_json_response_unfenced(self) -> None:
        out = BaseAgent._parse_json_response('blah {"a": 2, "b": "x"} more')
        assert out == {"a": 2, "b": "x"}

    def test_parse_json_response_no_json(self) -> None:
        out = BaseAgent._parse_json_response("just plain text without braces")
        assert out["parse_error"] is True
        assert out["raw"] == "just plain text without braces"

    def test_parse_json_response_invalid_json_in_fence(self) -> None:
        out = BaseAgent._parse_json_response("```json\n{not valid}\n```")
        assert out["parse_error"] is True


# ─────────────────────────────────────────────
# BLOQUE 2 — TaskAttemptTracker
# ─────────────────────────────────────────────


class TestTaskAttemptTracker:
    def test_first_attempt_granted(self) -> None:
        mem = ActiveMemory()
        assert mem.attempt_task("t1", "a1") is True
        assert mem.get_attempts("t1") == 1

    def test_second_attempt_granted(self) -> None:
        mem = ActiveMemory()
        assert mem.attempt_task("t1", "a1") is True
        assert mem.attempt_task("t1", "a2") is True
        assert mem.get_attempts("t1") == 2

    def test_fourth_attempt_denied(self) -> None:
        mem = ActiveMemory()
        assert mem.attempt_task("t1", "a1") is True
        assert mem.attempt_task("t1", "a2") is True
        assert mem.attempt_task("t1", "a3") is True
        assert mem.attempt_task("t1", "a4") is False
        assert mem.get_attempts("t1") == 3

    def test_independent_tasks(self) -> None:
        mem = ActiveMemory()
        for _ in range(3):
            mem.attempt_task("t1", "x")
        # t2 still has all its slots.
        assert mem.attempt_task("t2", "y") is True
        assert mem.get_attempts("t2") == 1

    def test_clear_resets_attempts(self) -> None:
        mem = ActiveMemory()
        mem.attempt_task("t1", "a")
        mem.clear()
        assert mem.get_attempts("t1") == 0
        assert mem.attempt_task("t1", "b") is True


# ─────────────────────────────────────────────
# BLOQUE 3 — Worker
# ─────────────────────────────────────────────


class TestWorker:
    def _build_worker(self, bb: Blackboard, client: Any) -> Worker:
        return Worker(
            agent_id="worker-1",
            model="gpt-4o-mini",
            blackboard=bb,
            client=client,
        )

    def test_execute_calls_what_do_i_know_about(self, bb: Blackboard) -> None:
        client = ScriptedClient(
            lambda **_: '```json\n{"result": "done"}\n```'
        )
        worker = self._build_worker(bb, client)
        bb.active.register_task(
            TaskSnapshot(
                task_id="t1",
                description="Easy task",
                assigned_to="worker-1",
                started_at=_now(),
            )
        )
        worker.checkin("t1", "Easy task", TaskComplexity.SIMPLE)

        with patch.object(
            bb,
            "what_do_i_know_about",
            wraps=bb.what_do_i_know_about,
        ) as spy:
            worker.execute(_assignment(task_id="t1", complexity=TaskComplexity.SIMPLE))
        assert spy.call_count == 1
        assert spy.call_args.args[1] == AgentRole.WORKER

    def test_execute_returns_failed_when_attempts_maxed(self, bb: Blackboard) -> None:
        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(return_value=_mock_response("never used"))
        worker = self._build_worker(bb, client)

        # Burn all 3 attempts ahead of time.
        for i in range(3):
            assert bb.active.attempt_task("t1", f"earlier-{i}") is True

        result = worker.execute(_assignment(task_id="t1"))

        assert result.status == TaskStatus.FAILED
        assert result.output["reason"] == "MAX_ATTEMPTS_REACHED"
        # CRITICAL: the API must NOT have been called.
        client.messages.create.assert_not_called()

    def test_execute_calls_complete_on_success(self, bb: Blackboard) -> None:
        client = ScriptedClient(lambda **_: '```json\n{"result": "ok"}\n```')
        worker = self._build_worker(bb, client)
        bb.active.register_task(
            TaskSnapshot(
                task_id="t1",
                description="Easy",
                assigned_to="worker-1",
                started_at=_now(),
            )
        )
        worker.checkin("t1", "Easy", TaskComplexity.SIMPLE)

        with patch.object(bb, "agent_complete", wraps=bb.agent_complete) as spy:
            result = worker.execute(_assignment(task_id="t1", complexity=TaskComplexity.SIMPLE))
        assert result.status == TaskStatus.COMPLETED
        assert spy.call_count == 1

    def test_execute_calls_fail_on_api_error(self, bb: Blackboard) -> None:
        # API blows up persistently — Worker should mark failure.
        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(side_effect=RuntimeError("boom"))
        worker = self._build_worker(bb, client)
        bb.active.register_task(
            TaskSnapshot(
                task_id="t1",
                description="Hard",
                assigned_to="worker-1",
                started_at=_now(),
            )
        )
        worker.checkin("t1", "Hard", TaskComplexity.SIMPLE)

        with patch("apex.agents.base_agent.time.sleep"):
            with patch.object(bb, "agent_fail", wraps=bb.agent_fail) as spy:
                result = worker.execute(_assignment(task_id="t1", complexity=TaskComplexity.SIMPLE))
        assert result.status == TaskStatus.FAILED
        assert spy.call_count == 1

    def test_can_do_alone_simple(self, bb: Blackboard, mock_client: MagicMock) -> None:
        worker = self._build_worker(bb, mock_client)
        out = worker._can_do_alone(
            _assignment(complexity=TaskComplexity.SIMPLE), prior_knowledge={}
        )
        assert out is True
        # Rule-based decision MUST NOT call the API.
        mock_client.messages.create.assert_not_called()

    def test_can_do_alone_complex(self, bb: Blackboard, mock_client: MagicMock) -> None:
        worker = self._build_worker(bb, mock_client)
        out = worker._can_do_alone(
            _assignment(complexity=TaskComplexity.COMPLEX), prior_knowledge={}
        )
        assert out is False
        mock_client.messages.create.assert_not_called()

    def test_can_do_alone_moderate_uses_model(
        self, bb: Blackboard
    ) -> None:
        # Model says "yes".
        client = ScriptedClient(
            lambda **_: '```json\n{"can_alone": true, "reason": "small"}\n```'
        )
        worker = self._build_worker(bb, client)
        out = worker._can_do_alone(
            _assignment(complexity=TaskComplexity.MODERATE), prior_knowledge={}
        )
        assert out is True
        assert client.messages.create.call_count == 1


# ─────────────────────────────────────────────
# BLOQUE 4 — Supervisor
# ─────────────────────────────────────────────


def _make_review_responder(verdicts: list[str]):
    """A scripted responder that walks through ``verdicts`` for review calls.

    Non-review prompts (scope-think, etc.) get a generic OK reply.
    """
    state = {"i": 0}

    def respond(*, messages, system, model):
        # Detect a review call by looking at the user message structure.
        last_user = messages[-1]["content"] if messages else ""
        if "WORKER RESULT" in last_user and "Does the worker result fulfil" in last_user:
            verdict = verdicts[min(state["i"], len(verdicts) - 1)]
            state["i"] += 1
            return f'```json\n{{"verdict": "{verdict}", "reason": "test"}}\n```'
        return '```json\n{"note": "ok"}\n```'

    return respond


class TestSupervisor:
    def _completed_result(self, *, conv_id: str, task_id: str) -> TaskResult:
        return TaskResult(
            sender_id="worker-x",
            sender_role=AgentRole.WORKER,
            conversation_id=conv_id,
            task_id=task_id,
            status=TaskStatus.COMPLETED,
            output={"result": "stub"},
            quality_score=0.8,
        )

    def _failing_worker(self, conv_id: str, task_id: str) -> MagicMock:
        worker = MagicMock(spec=Worker)
        worker.agent_id = f"worker-{id(worker)}"
        worker.execute = MagicMock(
            return_value=self._completed_result(conv_id=conv_id, task_id=task_id)
        )
        return worker

    def test_oversee_calls_worker_execute(self, bb: Blackboard) -> None:
        client = ScriptedClient(_make_review_responder(["yes"]))
        sup = Supervisor(
            agent_id="sup-1",
            model="gpt-4o-mini",
            blackboard=bb,
            client=client,
        )
        assignment = _assignment(task_id="t1")
        worker = self._failing_worker(assignment.conversation_id, assignment.task_id)
        bb.active.register_task(
            TaskSnapshot(
                task_id="t1",
                description=assignment.description,
                assigned_to=worker.agent_id,
                supervisor_id="sup-1",
                started_at=_now(),
            )
        )

        result = sup.oversee(assignment, worker)
        worker.execute.assert_called_once()
        assert result.status == TaskStatus.COMPLETED

    def test_review_result_yes_returns_true(self, bb: Blackboard) -> None:
        client = ScriptedClient(_make_review_responder(["yes"]))
        sup = Supervisor(
            agent_id="sup-1",
            model="gpt-4o-mini",
            blackboard=bb,
            client=client,
        )
        assignment = _assignment(task_id="t1")
        result = self._completed_result(
            conv_id=assignment.conversation_id, task_id="t1"
        )
        assert sup._review_result(result, assignment) is True

    def test_review_result_no_returns_false(self, bb: Blackboard) -> None:
        client = ScriptedClient(_make_review_responder(["no"]))
        sup = Supervisor(
            agent_id="sup-1",
            model="gpt-4o-mini",
            blackboard=bb,
            client=client,
        )
        assignment = _assignment(task_id="t1")
        result = self._completed_result(
            conv_id=assignment.conversation_id, task_id="t1"
        )
        assert sup._review_result(result, assignment) is False

    def test_oversee_retries_with_new_worker_on_bad_result(
        self, bb: Blackboard
    ) -> None:
        """First review says 'no', second says 'yes' — supervisor should
        ask the factory for one new worker, get accepted, and stop."""
        client = ScriptedClient(_make_review_responder(["no", "yes"]))
        sup = Supervisor(
            agent_id="sup-1",
            model="gpt-4o-mini",
            blackboard=bb,
            client=client,
        )
        assignment = _assignment(task_id="t1")
        bb.active.register_task(
            TaskSnapshot(
                task_id="t1",
                description=assignment.description,
                assigned_to="initial-worker",
                supervisor_id="sup-1",
                started_at=_now(),
            )
        )

        workers_built: list[MagicMock] = []

        def factory() -> MagicMock:
            w = self._failing_worker(assignment.conversation_id, "t1")
            workers_built.append(w)
            return w

        initial = factory()  # first worker
        # Manually consume one attempt slot (since mock workers don't).
        bb.active.attempt_task("t1", initial.agent_id)

        # Wrap factory so we still count the calls done *during* oversee.
        retries: list[MagicMock] = []

        def retry_factory() -> MagicMock:
            w = factory()
            retries.append(w)
            bb.active.attempt_task("t1", w.agent_id)
            return w

        result = sup.oversee(assignment, initial, worker_factory=retry_factory)
        assert result.status == TaskStatus.COMPLETED
        assert len(retries) == 1  # one retry created

    def test_oversee_escalates_when_attempts_exhausted(
        self, bb: Blackboard
    ) -> None:
        """All reviews say 'no'; after 3 attempts supervisor escalates."""
        client = ScriptedClient(_make_review_responder(["no", "no", "no"]))
        sup = Supervisor(
            agent_id="sup-1",
            model="gpt-4o-mini",
            blackboard=bb,
            client=client,
        )
        assignment = _assignment(task_id="t1")
        bb.active.register_task(
            TaskSnapshot(
                task_id="t1",
                description=assignment.description,
                assigned_to="worker-initial",
                supervisor_id="sup-1",
                started_at=_now(),
            )
        )

        workers_built = 0

        def factory() -> MagicMock:
            nonlocal workers_built
            workers_built += 1
            w = self._failing_worker(assignment.conversation_id, "t1")
            bb.active.attempt_task("t1", w.agent_id)
            return w

        initial = factory()  # first worker, +1 attempt
        result = sup.oversee(assignment, initial, worker_factory=factory)

        assert result.status == TaskStatus.FAILED
        assert result.output.get("escalated") is True
        # Initial worker + 2 retries = 3 workers total. NEVER a 4th.
        assert workers_built == 3

    def test_intervene_constructs_intervention_message(
        self, bb: Blackboard, mock_client: MagicMock
    ) -> None:
        sup = Supervisor(
            agent_id="sup-1",
            model="gpt-4o-mini",
            blackboard=bb,
            client=mock_client,
        )
        assignment = _assignment(task_id="t1")
        worker = MagicMock()
        worker.agent_id = "worker-x"
        bad = self._completed_result(
            conv_id=assignment.conversation_id, task_id="t1"
        )

        intervention = sup._intervene(worker, assignment, bad_result=bad)
        assert intervention.message_type == MessageType.INTERVENTION
        assert intervention.task_id == "t1"
        assert intervention.receiver_id == "worker-x"


# ─────────────────────────────────────────────
# BLOQUE 5 — Orchestrator
# ─────────────────────────────────────────────


class TestOrchestrator:
    def _orchestrator_responder(self):
        """Return a responder that handles every prompt the orchestrator
        emits during an end-to-end run."""

        def respond(*, messages, system, model):
            user = messages[-1]["content"] if messages else ""
            # Analyse step.
            if "USER TASK" in user:
                return (
                    '```json\n'
                    '{"own_part": null, '
                    '"delegated_parts": [{'
                    '"description": "Subtask one description",'
                    '"complexity": "SIMPLE",'
                    '"expected_output": "A short answer"'
                    '}]}\n'
                    '```'
                )
            # Worker reasoning / can_do_alone — SIMPLE rule short-circuits.
            # Worker execute (rich JSON output).
            if "EXPECTED OUTPUT" in user and "TASK" in user:
                return '```json\n{"result": "subtask done", "lessons_learned": []}\n```'
            # Supervisor review.
            if "WORKER RESULT" in user:
                return '```json\n{"verdict": "yes", "reason": "fits"}\n```'
            # Synthesis.
            if "Synthesise" in user or "synthesise" in user.lower():
                return '```json\n{"final": "all good", "summary": "ok"}\n```'
            return '```json\n{"note": "stub"}\n```'

        return respond

    def test_run_calls_what_do_i_know_about(self, bb: Blackboard) -> None:
        client = ScriptedClient(self._orchestrator_responder())
        orch = create_orchestrator(bb, client=client)
        with patch.object(
            bb,
            "what_do_i_know_about",
            wraps=bb.what_do_i_know_about,
        ) as spy:
            orch.run("Some user task description")
        # At least one call from the orchestrator (worker also queries,
        # so >=1 is enough).
        assert spy.call_count >= 1
        assert spy.call_args_list[0].args[1] == AgentRole.ORCHESTRATOR

    def test_run_creates_worker_and_supervisor(self, bb: Blackboard) -> None:
        client = ScriptedClient(self._orchestrator_responder())
        orch = create_orchestrator(bb, client=client)
        orch.run("Some user task description")

        # The orchestrator's responder schedules exactly one delegated
        # part, so we expect at least one Worker and one Supervisor to
        # have been registered in active memory (plus the Orchestrator
        # itself).
        roles = [a.role for a in bb.active.get_all_agents()]
        # NOTE: close_execution clears active at the end, so check
        # via the persisted execution summary instead.
        history = bb.get_execution_history(limit=1)
        assert history, "expected one archived execution"
        assert history[0].total_agents_created >= 3

    def test_run_calls_close_execution(self, bb: Blackboard) -> None:
        client = ScriptedClient(self._orchestrator_responder())
        orch = create_orchestrator(bb, client=client)
        with patch.object(bb, "close_execution", wraps=bb.close_execution) as spy:
            orch.run("Some user task description")
        assert spy.call_count == 1

    def test_run_returns_dict(self, bb: Blackboard) -> None:
        client = ScriptedClient(self._orchestrator_responder())
        orch = create_orchestrator(bb, client=client)
        result = orch.run("Some user task description")
        assert isinstance(result, dict)
        assert "final" in result or "status" in result

    def test_run_close_execution_runs_even_on_error(
        self, bb: Blackboard
    ) -> None:
        # Every API call blows up.
        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(side_effect=RuntimeError("boom"))
        orch = create_orchestrator(bb, client=client)
        with patch("apex.agents.base_agent.time.sleep"):
            with patch.object(bb, "close_execution", wraps=bb.close_execution) as spy:
                orch.run("Some task")
        assert spy.call_count == 1


# ─────────────────────────────────────────────
# BLOQUE 6 — Factory
# ─────────────────────────────────────────────


class TestFactory:
    def test_create_worker_unique_ids(self, bb: Blackboard, mock_client: MagicMock) -> None:
        a = create_worker(bb, TaskComplexity.SIMPLE, client=mock_client)
        b = create_worker(bb, TaskComplexity.SIMPLE, client=mock_client)
        assert a.agent_id != b.agent_id

    def test_create_worker_picks_model_by_complexity(
        self, bb: Blackboard, mock_client: MagicMock
    ) -> None:
        from apex.utils.model_selector import (
            DEFAULT_MODEL_FAST,
            DEFAULT_MODEL_POWERFUL,
        )

        fast = create_worker(bb, TaskComplexity.SIMPLE, client=mock_client)
        powerful = create_worker(bb, TaskComplexity.CRITICAL, client=mock_client)
        # Per-tier mapping: SIMPLE → FAST tier, CRITICAL → POWERFUL tier.
        assert fast.model == DEFAULT_MODEL_FAST
        assert powerful.model == DEFAULT_MODEL_POWERFUL
        assert fast.model != powerful.model

    def test_create_supervisor_uses_balanced_model(
        self, bb: Blackboard, mock_client: MagicMock
    ) -> None:
        from apex.utils.model_selector import DEFAULT_MODEL_BALANCED

        # Supervisor factory uses MODERATE complexity → BALANCED tier.
        sup = create_supervisor(bb, client=mock_client)
        assert sup.model == DEFAULT_MODEL_BALANCED

    def test_create_orchestrator_returns_orchestrator(
        self, bb: Blackboard, mock_client: MagicMock
    ) -> None:
        orch = create_orchestrator(bb, client=mock_client)
        assert isinstance(orch, Orchestrator)
        assert orch.role == AgentRole.ORCHESTRATOR


# ─────────────────────────────────────────────
# BLOQUE 7 — Entry point
# ─────────────────────────────────────────────


class TestEntry:
    def _entry_responder(self):
        # Mirror the orchestrator one — the entry point just wires it.
        def respond(*, messages, system, model):
            user = messages[-1]["content"] if messages else ""
            if "USER TASK" in user:
                return (
                    '```json\n{"own_part": "Just summarise it.", '
                    '"delegated_parts": []}\n```'
                )
            if "OWN SLICE" in user:
                return '```json\n{"output": "summary text", "lessons_learned": []}\n```'
            if "Synthesise" in user or "synthesise" in user.lower():
                return '```json\n{"final": "summary text", "summary": "done"}\n```'
            return '```json\n{"note": "ok"}\n```'

        return respond

    def test_run_apex_returns_dict_on_success(self, tmp_path: Path) -> None:
        client = ScriptedClient(self._entry_responder())
        result = run_apex(
            "Summarise this short paragraph",
            storage_path=tmp_path / "apex",
            client=client,
        )
        assert isinstance(result, dict)
        assert "error" not in result

    def test_run_apex_returns_dict_on_error(self, tmp_path: Path) -> None:
        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(side_effect=RuntimeError("broken"))
        with patch("apex.agents.base_agent.time.sleep"):
            result = run_apex(
                "Some task",
                storage_path=tmp_path / "apex",
                client=client,
            )
        # Always a dict, never propagates.
        assert isinstance(result, dict)

    def test_run_apex_calls_close_execution_on_error(self, tmp_path: Path) -> None:
        # Build the blackboard ourselves so we can spy on close_execution.
        bb = Blackboard(tmp_path / "apex")
        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(side_effect=RuntimeError("broken"))

        # We'll inject our spy via patching Blackboard so run_apex uses it.
        with patch("apex.entry.Blackboard", return_value=bb), patch(
            "apex.agents.base_agent.time.sleep"
        ):
            with patch.object(bb, "close_execution", wraps=bb.close_execution) as spy:
                run_apex(
                    "Another task",
                    storage_path=tmp_path / "apex",
                    client=client,
                )
        assert spy.call_count >= 1

    def test_run_apex_rejects_empty_task(self, tmp_path: Path) -> None:
        result = run_apex("", storage_path=tmp_path / "apex")
        assert result.get("partial") is True
        assert "error" in result


# ─────────────────────────────────────────────
# BLOQUE 8 — Anti-loop (CRITICAL)
# ─────────────────────────────────────────────


class TestAntiLoop:
    def test_three_consecutive_failures_never_create_a_fourth_worker(
        self, bb: Blackboard
    ) -> None:
        """End-to-end: supervisor + factory + always-rejected reviews.

        Asserts that:
        * No 4th worker is ever created.
        * The supervisor's final result is FAILED with a clear reason.
        * The mocked model client never sees a 4th worker call.
        """
        review_responses = ["no", "no", "no", "this should never run"]

        client = ScriptedClient(_make_review_responder(review_responses))
        sup = Supervisor(
            agent_id="sup-anti-loop",
            model="gpt-4o-mini",
            blackboard=bb,
            client=client,
        )

        assignment = _assignment(task_id="t-loop")
        bb.active.register_task(
            TaskSnapshot(
                task_id="t-loop",
                description=assignment.description,
                assigned_to="initial-worker",
                supervisor_id="sup-anti-loop",
                started_at=_now(),
            )
        )

        workers_built: list[MagicMock] = []

        def make_worker() -> MagicMock:
            worker = MagicMock(spec=Worker)
            worker.agent_id = f"worker-{len(workers_built) + 1}"
            worker.execute = MagicMock(
                return_value=TaskResult(
                    sender_id=worker.agent_id,
                    sender_role=AgentRole.WORKER,
                    conversation_id=assignment.conversation_id,
                    task_id="t-loop",
                    status=TaskStatus.COMPLETED,
                    output={"result": "incomplete"},
                    quality_score=0.4,
                )
            )
            workers_built.append(worker)
            bb.active.attempt_task("t-loop", worker.agent_id)
            return worker

        initial = make_worker()
        result = sup.oversee(assignment, initial, worker_factory=make_worker)

        # 1. No fourth worker ever.
        assert len(workers_built) == 3, (
            f"Expected exactly 3 workers (initial + 2 retries), "
            f"got {len(workers_built)}"
        )

        # 2. Final result is FAILED with a clear reason.
        assert result.status == TaskStatus.FAILED
        assert result.output.get("escalated") is True
        assert "max attempts" in result.output["reason"].lower()

        # 3. The 3rd worker was the last to run; no 4th execute.
        assert workers_built[-1].execute.call_count == 1
        for w in workers_built:
            assert w.execute.call_count == 1

        # 4. attempts capped at 3.
        assert bb.active.get_attempts("t-loop") == 3

    def test_worker_directly_refuses_when_capped(self, bb: Blackboard) -> None:
        """Defence in depth: even if a worker is somehow created with
        the cap reached, its execute() returns FAILED without any API call."""
        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(return_value=_mock_response("never"))

        worker = Worker(
            agent_id="late-worker",
            model="gpt-4o-mini",
            blackboard=bb,
            client=client,
        )
        # Pre-fill attempts.
        for i in range(3):
            bb.active.attempt_task("t1", f"earlier-{i}")

        result = worker.execute(_assignment(task_id="t1"))

        assert result.status == TaskStatus.FAILED
        assert result.output["reason"] == "MAX_ATTEMPTS_REACHED"
        client.messages.create.assert_not_called()


# ─────────────────────────────────────────────
# BLOQUE 9 — POST-RED HARDENING
# ─────────────────────────────────────────────


class TestWorkerCheckin:
    """Worker.execute must associate its snapshot with the actual task_id."""

    def test_worker_snapshot_carries_task_id_after_execute(
        self, bb: Blackboard
    ) -> None:
        client = ScriptedClient(
            lambda **_: '```json\n{"result": "ok", "approach_used": "direct"}\n```'
        )
        worker = create_worker(bb, TaskComplexity.SIMPLE, client=client)
        bb.active.register_task(
            TaskSnapshot(
                task_id="t-checkin",
                description="A task that needs the snapshot updated",
                assigned_to=worker.agent_id,
                started_at=_now(),
            )
        )

        # Before execute, the factory snapshot has task_id=None.
        snap_before = bb.active.get_agent(worker.agent_id)
        assert snap_before is not None
        assert snap_before.task_id is None

        worker.execute(
            _assignment(
                task_id="t-checkin",
                description="A task that needs the snapshot updated",
                complexity=TaskComplexity.SIMPLE,
            )
        )

        # After execute, the snapshot is associated with the task.
        snap_after = bb.active.get_agent(worker.agent_id)
        assert snap_after is not None
        assert snap_after.task_id == "t-checkin"


class TestWorkerApproachUsed:
    """Worker should record approach in metadata so AgentStory has content."""

    def test_approach_used_persisted_in_story(self, bb: Blackboard) -> None:
        client = ScriptedClient(
            lambda **_: (
                '```json\n{'
                '"result": "summary computed", '
                '"approach_used": "scanned the dataset and applied the median rule", '
                '"lessons_learned": []'
                '}\n```'
            )
        )
        worker = create_worker(bb, TaskComplexity.SIMPLE, client=client)
        bb.active.register_task(
            TaskSnapshot(
                task_id="t-approach",
                description="Summarise a dataset",
                assigned_to=worker.agent_id,
                started_at=_now(),
            )
        )

        worker.execute(
            _assignment(
                task_id="t-approach",
                description="Summarise a dataset",
                complexity=TaskComplexity.SIMPLE,
            )
        )

        # The AgentStory in institutional memory should now carry the approach.
        stories = bb.institutional.memory.agent_stories
        assert len(stories) >= 1
        approaches = [s.approach_used for s in stories]
        assert any(
            "median rule" in a or "scanned" in a for a in approaches
        ), f"approaches={approaches}"


class TestWorkerPriorKnowledgeInPrompt:
    """`_execute_task` must serialise prior stories into the prompt."""

    def test_prior_story_content_reaches_prompt(self, bb: Blackboard) -> None:
        # Pre-seed institutional memory with one relevant story.
        from apex.memory.models import AgentStory

        bb.institutional.add_agent_story(
            AgentStory(
                agent_role=AgentRole.WORKER,
                task_description_summary="Summarise customer reviews",
                approach_used="Group by sentiment and rank by frequency",
                what_worked="Sentiment grouping reduced noise",
                tags=["customer", "reviews", "summarise"],
            )
        )

        captured: list[str] = []

        def responder(*, messages, system, model):
            user = messages[-1]["content"] if messages else ""
            captured.append(user)
            return '```json\n{"result": "ok", "approach_used": "x"}\n```'

        client = ScriptedClient(responder)
        worker = create_worker(bb, TaskComplexity.SIMPLE, client=client)
        bb.active.register_task(
            TaskSnapshot(
                task_id="t-prior",
                description="Summarise the customer reviews from Q1",
                assigned_to=worker.agent_id,
                started_at=_now(),
            )
        )

        worker.execute(
            _assignment(
                task_id="t-prior",
                description="Summarise the customer reviews from Q1",
                complexity=TaskComplexity.SIMPLE,
            )
        )

        # At least one prompt sent to the model contains the prior story.
        joined = "\n".join(captured)
        assert "PRIOR STORIES" in joined
        assert "Sentiment grouping" in joined or "sentiment" in joined.lower()


class TestDelegationConsistency:
    """Worker._do_delegate must mark the task DELEGATED, not COMPLETED."""

    def test_delegation_marks_task_status_delegated(self, bb: Blackboard) -> None:
        # Worker says "can't do alone" then provides subtasks.
        def responder(*, messages, system, model):
            user = messages[-1]["content"] if messages else ""
            if "can_alone" in user.lower() or "Decide whether" in user:
                return '```json\n{"can_alone": false, "reason": "too big"}\n```'
            if "Decompose" in user:
                return (
                    '```json\n{"subtasks": [{"description": "subtask alpha", '
                    '"complexity": "SIMPLE", "parallelizable": true}], '
                    '"reason": "split"}\n```'
                )
            return '```json\n{"note": "ok"}\n```'

        client = ScriptedClient(responder)
        worker = create_worker(bb, TaskComplexity.MODERATE, client=client)
        bb.active.register_task(
            TaskSnapshot(
                task_id="t-delegate",
                description="A complex task that should be split",
                assigned_to=worker.agent_id,
                started_at=_now(),
                complexity=TaskComplexity.MODERATE,
            )
        )

        result = worker.execute(
            _assignment(
                task_id="t-delegate",
                description="A complex task that should be split",
                complexity=TaskComplexity.MODERATE,
            )
        )

        assert result.status == TaskStatus.DELEGATED
        # Blackboard's view of the task must agree.
        task_after = bb.active.get_task("t-delegate")
        assert task_after is not None
        assert task_after.status == TaskStatus.DELEGATED


class TestRecursiveDelegation:
    """Orchestrator must dispatch subtasks when a worker delegates."""

    @staticmethod
    def _classify_prompt(user: str) -> str:
        """Identify which agent step a given user prompt comes from.

        ORDER MATTERS — review prompts contain TASK + EXPECTED OUTPUT
        too, so we must rule them out first.
        """
        if "WORKER RESULT" in user and "Does the worker result" in user:
            return "review"
        if "USER TASK" in user:
            return "analyse"
        if "Decide whether" in user:
            return "can_alone"
        if "Decompose" in user:
            return "decompose"
        if "Synthesise" in user.split("\n")[0:3].__str__() or (
            "Synthesise them" in user
        ):
            return "synthesise"
        if "EXPECTED OUTPUT" in user and "TASK" in user:
            return "execute"
        return "other"

    def test_orchestrator_recurses_on_delegation(self, bb: Blackboard) -> None:
        """First worker delegates two subtasks; sub-workers complete.

        End-to-end: orchestrator -> worker1 (delegates 2 subtasks) ->
        sub-worker A + sub-worker B (both complete) -> orchestrator
        synthesises. We verify recursive expansion happened by counting
        the agents created.
        """
        decomposition_calls = {"count": 0}
        can_alone_calls = {"count": 0}

        def responder(*, messages, system, model):
            user = messages[-1]["content"] if messages else ""
            kind = TestRecursiveDelegation._classify_prompt(user)

            if kind == "review":
                return '```json\n{"verdict": "yes", "reason": "ok"}\n```'
            if kind == "analyse":
                return (
                    '```json\n{"own_part": null, '
                    '"delegated_parts": [{'
                    '"description": "A big top-level task", '
                    '"complexity": "MODERATE", '
                    '"expected_output": "A coherent answer"'
                    '}]}\n```'
                )
            if kind == "can_alone":
                # The first worker says NO (must split). Subsequent
                # sub-workers can do their slice alone.
                can_alone_calls["count"] += 1
                if can_alone_calls["count"] == 1:
                    return (
                        '```json\n{"can_alone": false, '
                        '"reason": "too big"}\n```'
                    )
                return (
                    '```json\n{"can_alone": true, "reason": "ok"}\n```'
                )
            if kind == "decompose":
                decomposition_calls["count"] += 1
                return (
                    '```json\n{"subtasks": ['
                    '{"description": "subtask one", '
                    '"complexity": "SIMPLE", "parallelizable": true},'
                    '{"description": "subtask two", '
                    '"complexity": "SIMPLE", "parallelizable": true}'
                    '], "reason": "split"}\n```'
                )
            if kind == "execute":
                return (
                    '```json\n{"result": "subtask done", '
                    '"approach_used": "direct", '
                    '"lessons_learned": []}\n```'
                )
            if kind == "synthesise":
                return (
                    '```json\n{"final": "all combined", '
                    '"summary": "ok"}\n```'
                )
            return '```json\n{"note": "stub"}\n```'

        client = ScriptedClient(responder)
        orch = create_orchestrator(bb, client=client)
        result = orch.run("A big top-level task that needs splitting")

        assert isinstance(result, dict)
        assert "error" not in result
        # The decomposition prompt fired.
        assert decomposition_calls["count"] >= 1

        # Orchestrator + first (worker, supervisor) for top-level part +
        # at least one (worker, supervisor) per recursed subtask = >=5.
        history = bb.get_execution_history(limit=1)
        assert history, "expected one archived execution"
        assert history[0].total_agents_created >= 5, (
            f"expected recursive expansion to spawn >=5 agents, "
            f"got {history[0].total_agents_created}"
        )

    def test_orchestrator_caps_recursion_depth(self, bb: Blackboard) -> None:
        """Every worker keeps delegating; orchestrator must stop at MAX_DEPTH.

        If the cap is broken, this test hangs forever.
        """

        def responder(*, messages, system, model):
            user = messages[-1]["content"] if messages else ""
            kind = TestRecursiveDelegation._classify_prompt(user)

            if kind == "review":
                return '```json\n{"verdict": "yes", "reason": "ok"}\n```'
            if kind == "analyse":
                return (
                    '```json\n{"own_part": null, '
                    '"delegated_parts": [{'
                    '"description": "Recursive task forever", '
                    '"complexity": "MODERATE", '
                    '"expected_output": "Some answer"'
                    '}]}\n```'
                )
            if kind == "can_alone":
                return (
                    '```json\n{"can_alone": false, '
                    '"reason": "always split"}\n```'
                )
            if kind == "decompose":
                return (
                    '```json\n{"subtasks": [{'
                    '"description": "yet another nested subtask", '
                    '"complexity": "MODERATE", '
                    '"parallelizable": true}], '
                    '"reason": "endless split"}\n```'
                )
            if kind == "synthesise":
                return (
                    '```json\n{"final": "stopped", '
                    '"summary": "depth-capped"}\n```'
                )
            if kind == "execute":
                return (
                    '```json\n{"result": "leaf", '
                    '"approach_used": "x"}\n```'
                )
            return '```json\n{"note": "stub"}\n```'

        client = ScriptedClient(responder)
        orch = create_orchestrator(bb, client=client)
        result = orch.run("A task that recursively delegates forever")

        assert isinstance(result, dict)
        history = bb.get_execution_history(limit=1)
        assert history


class TestOrchestratorSynthesisRetry:
    """``_synthesize_results`` should retry once with a strict prompt
    when the first response cannot be parsed as JSON, before falling
    back to the degraded ``partial`` payload."""

    def _make_orchestrator(self, bb: Blackboard, client) -> "Orchestrator":
        return create_orchestrator(bb, client=client)

    def test_first_attempt_non_json_then_retry_succeeds(
        self, bb: Blackboard
    ) -> None:
        """Common real-world pattern: first call returns nested fences /
        non-JSON, retry with stricter prompt returns valid JSON."""
        calls: list[dict[str, Any]] = []

        def responder(*, messages, system, model):
            calls.append({"system": system, "user": messages[-1]["content"]})
            # The strict-retry system prompt explicitly mentions
            # "RAW JSON only" — when it fires, return valid JSON.
            if "RAW JSON only" in system:
                return '{"final": "recovered detail", "summary": "ok"}'
            # First attempt: nested fences that the tolerant parser
            # cannot rescue (Python triple-quotes inside JSON).
            return (
                "```json\n"
                '{"final": """nested\nbroken""", "summary": "x"}'
                "\n```"
            )

        client = ScriptedClient(responder)
        orch = self._make_orchestrator(bb, client)
        result = orch._synthesize_results(
            description="aggregate the parts",
            collected=[{"part": "p1", "output": "p1-text"}],
        )

        assert result["status"] == "ok"
        assert result["final"] == "recovered detail"
        assert result["summary"] == "ok"
        # Two calls expected: original + strict retry.
        assert len(calls) == 2
        assert "RAW JSON only" not in calls[0]["system"]
        assert "RAW JSON only" in calls[1]["system"]

    def test_both_attempts_non_json_falls_through_to_partial(
        self, bb: Blackboard
    ) -> None:
        """If even the strict retry returns garbage, the degraded
        ``partial`` payload is what the caller gets — both raws kept."""
        def responder(*, messages, system, model):
            return "I refuse to produce JSON, here is some prose instead."

        client = ScriptedClient(responder)
        orch = self._make_orchestrator(bb, client)
        result = orch._synthesize_results(
            description="aggregate",
            collected=[{"part": "p1", "output": "p1-text"}],
        )

        assert result["status"] == "ok"
        assert result["summary"] == "Synthesis returned non-JSON."
        # Both raw payloads preserved for forensics.
        assert "raw" in result
        assert "raw_retry" in result
        assert "I refuse" in result["raw"]
        assert "I refuse" in result["raw_retry"]

    def test_first_attempt_succeeds_no_retry(self, bb: Blackboard) -> None:
        """Happy path: clean JSON on first try means only one API call."""
        calls = []

        def responder(*, messages, system, model):
            calls.append(system)
            return '{"final": "detail", "summary": "done"}'

        client = ScriptedClient(responder)
        orch = self._make_orchestrator(bb, client)
        result = orch._synthesize_results(
            description="aggregate",
            collected=[{"part": "p1", "output": "p1-text"}],
        )

        assert result["status"] == "ok"
        assert result["final"] == "detail"
        assert len(calls) == 1, "no retry expected on clean parse"

    def test_retry_api_failure_falls_through_to_partial(
        self, bb: Blackboard
    ) -> None:
        """If the strict retry call itself fails (network, exhausted
        retries), the synthesis still returns a structured ``partial``
        instead of raising."""
        attempt = {"n": 0}

        def responder(*, messages, system, model):
            attempt["n"] += 1
            if "RAW JSON only" in system:
                # Second call (retry) — simulate API failure by raising.
                raise RuntimeError("transient network error")
            return "not JSON at all"

        client = ScriptedClient(responder)
        orch = self._make_orchestrator(bb, client)
        with patch("apex.agents.base_agent.time.sleep"):  # no real wait
            result = orch._synthesize_results(
                description="aggregate",
                collected=[{"part": "p1", "output": "p1-text"}],
            )

        assert result["status"] == "ok"
        assert result["summary"] == "Synthesis returned non-JSON."
        assert "raw" in result
        # raw_retry exists but is empty since the retry call raised.
        assert result.get("raw_retry") == ""
