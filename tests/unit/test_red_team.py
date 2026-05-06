"""Tests for the Phase 10.2 Red Team adversarial reviewer.

Five layers:

* **Schema** — :class:`RedTeamFinding`, :class:`RedTeamEvaluation`,
  :func:`derive_verdict`. The verdict-from-findings recomputation
  is the honesty gate that prevents fishing-for-importance
  rejections (no evidence → no block).
* **Agent** — :class:`RedTeam.review` parses model output, builds
  an evaluation, and returns a safe APPROVED on parse / API
  failures (failing-open is intentional for an adversarial
  reviewer; see the ``review`` docstring).
* **Supervisor integration** — when a ``red_team_factory`` is
  wired in, an APPROVED supervisor verdict gets challenged. A
  red-team REJECTED routes back through NEEDS_REVISION with
  merged gaps. The ``MAX_ATTEMPTS=3`` fuse still bounds retries.
* **Default-off** — without a ``red_team_factory``, the
  supervisor's flow is identical to the pre-Phase-10.2 baseline.
* **Factory** — :func:`create_red_team` registers an
  :class:`AgentSnapshot` so blackboard ops see the agent.

Backend client is mocked everywhere; no real model is hit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from apex.agents.factory import (
    create_orchestrator,
    create_red_team,
    create_supervisor,
    create_worker,
)
from apex.agents.red_team import RedTeam
from apex.core.enums import AgentRole, TaskComplexity, TaskStatus
from apex.core.messages import TaskAssignment
from apex.engine import (
    DecisionCoordinator,
    SupervisorEvaluation,
    SupervisorVerdict,
)
from apex.engine.decision_tracker import DecisionTracker
from apex.engine.red_team_eval import (
    RedTeamEvaluation,
    RedTeamFinding,
    RedTeamSeverity,
    RedTeamVerdict,
    derive_verdict,
)
from apex.memory import Blackboard


# ────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────


def _mock_client_yielding(responses: list[str]) -> Any:
    """Minimal client mock cycling through ``responses`` per call."""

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


def _assignment(task_id: str = "t1") -> TaskAssignment:
    return TaskAssignment(
        sender_id="orch",
        sender_role="ORCHESTRATOR",
        receiver_id="worker",
        conversation_id="c1",
        task_id=task_id,
        description="run X",
        context={},
        expected_output="result of X",
        complexity=TaskComplexity.SIMPLE,
        parent_task_id=None,
        requires_supervisor=False,
    )


# ────────────────────────────────────────────────────────────────────
# Schema + derive_verdict
# ────────────────────────────────────────────────────────────────────


class TestDeriveVerdict:
    def test_no_findings_is_approved(self) -> None:
        assert derive_verdict([]) == RedTeamVerdict.APPROVED

    def test_critical_with_evidence_and_fix_rejects(self) -> None:
        # Phase 12: blocking now requires evidence AND fix_suggestion.
        f = RedTeamFinding(
            severity=RedTeamSeverity.CRITICAL,
            description="auth bypass",
            evidence="src/auth.py:42",
            fix_suggestion="add `verify_token(request)` at the top of "
            "every protected endpoint",
        )
        assert derive_verdict([f]) == RedTeamVerdict.REJECTED

    def test_high_without_evidence_does_not_block(self) -> None:
        """Honesty gate: a finding with no evidence cannot block delivery."""
        f = RedTeamFinding(
            severity=RedTeamSeverity.HIGH,
            description="might be insecure",
            evidence="",
            fix_suggestion="add validation",
        )
        assert derive_verdict([f]) == RedTeamVerdict.APPROVED

    def test_high_without_fix_suggestion_does_not_block(self) -> None:
        """Phase 12 constructive gate: critic without a fix is useless."""
        f = RedTeamFinding(
            severity=RedTeamSeverity.HIGH,
            description="something is broken",
            evidence="src/x.py:1",
            fix_suggestion="",  # no fix → cannot block
        )
        assert derive_verdict([f]) == RedTeamVerdict.APPROVED

    def test_low_with_everything_does_not_block(self) -> None:
        f = RedTeamFinding(
            severity=RedTeamSeverity.LOW,
            description="style issue",
            evidence="x.py:1",
            fix_suggestion="rename variable",
        )
        assert derive_verdict([f]) == RedTeamVerdict.APPROVED

    def test_info_severity_never_blocks(self) -> None:
        f = RedTeamFinding(
            severity=RedTeamSeverity.INFO,
            description="cosmetic",
            evidence="x.py:1",
            fix_suggestion="rename to snake_case",
        )
        assert derive_verdict([f]) == RedTeamVerdict.APPROVED

    def test_medium_with_evidence_and_fix_blocks(self) -> None:
        f = RedTeamFinding(
            severity=RedTeamSeverity.MEDIUM,
            description="missing input validation",
            evidence="api.py:30",
            fix_suggestion="wrap user_input in `bleach.clean(...)` before "
            "passing to the template engine",
        )
        assert derive_verdict([f]) == RedTeamVerdict.REJECTED


class TestRedTeamEvaluation:
    def test_blocking_findings_filters_correctly(self) -> None:
        ev = RedTeamEvaluation(
            task_id="t",
            red_team_id="rt",
            findings=[
                RedTeamFinding(
                    severity=RedTeamSeverity.CRITICAL,
                    description="bug",
                    evidence="x:1",
                    fix_suggestion="add input validation",
                ),
                RedTeamFinding(
                    severity=RedTeamSeverity.LOW,
                    description="nit",
                    evidence="y:1",
                    fix_suggestion="rename variable",
                ),
                RedTeamFinding(
                    severity=RedTeamSeverity.HIGH,
                    description="no evidence",
                    evidence="",
                    fix_suggestion="add a check",
                ),
                RedTeamFinding(
                    severity=RedTeamSeverity.HIGH,
                    description="no fix",
                    evidence="z:1",
                    fix_suggestion="",  # phase 12: no fix → not blocking
                ),
            ],
        )
        blockers = ev.blocking_findings()
        assert len(blockers) == 1
        assert blockers[0].severity == RedTeamSeverity.CRITICAL

    def test_gaps_for_supervisor_retry_format_phase12(self) -> None:
        """Phase 12 rendering: numbered, severity-ordered, FIX prominent."""
        ev = RedTeamEvaluation(
            task_id="t",
            red_team_id="rt",
            findings=[
                RedTeamFinding(
                    severity=RedTeamSeverity.MEDIUM,
                    category="claim",
                    description="unverified claim about X",
                    evidence="output:line 5",
                    fix_suggestion="cite the source or remove the claim",
                ),
                RedTeamFinding(
                    severity=RedTeamSeverity.CRITICAL,
                    category="security",
                    description="hardcoded secret",
                    evidence="config.py:10",
                    fix_suggestion="move to env var SECRET_KEY",
                ),
            ],
        )
        gaps = ev.gaps_for_supervisor_retry()
        assert len(gaps) == 2
        # Severity ordering: critical first.
        assert "CRITICAL #1" in gaps[0]
        assert "MEDIUM #2" in gaps[1]
        # Each block carries the actionable triple.
        assert "ISSUE:" in gaps[0]
        assert "EVIDENCE: config.py:10" in gaps[0]
        assert "FIX: move to env var SECRET_KEY" in gaps[0]


# ────────────────────────────────────────────────────────────────────
# RedTeam.review
# ────────────────────────────────────────────────────────────────────


class TestRedTeamReview:
    def test_parses_findings_and_recomputes_verdict(
        self, tmp_path: Path
    ) -> None:
        bb = Blackboard(tmp_path / ".apex")
        # Even if the model claims APPROVED, we recompute from findings.
        payload = json.dumps({
            "findings": [
                {
                    "severity": "critical",
                    "category": "security",
                    "description": "SQL injection in login",
                    "evidence": "auth.py:55",
                    "fix_suggestion": "use parameterised query bindings",
                }
            ],
            "verdict": "APPROVED",  # model lying — we recompute
            "confidence_score": 0.9,
            "summary": "looks fine",
        })
        client = _mock_client_yielding([f"```json\n{payload}\n```"])
        rt = create_red_team(bb, client=client)
        evaluation = rt.review(_assignment(), {"result": "x"})
        assert evaluation.verdict == RedTeamVerdict.REJECTED
        assert len(evaluation.findings) == 1
        assert evaluation.findings[0].severity == RedTeamSeverity.CRITICAL
        # Phase 12: fix_suggestion preserved through parse.
        assert "parameterised" in evaluation.findings[0].fix_suggestion

    def test_approved_when_no_blocking_findings(
        self, tmp_path: Path
    ) -> None:
        bb = Blackboard(tmp_path / ".apex")
        client = _mock_client_yielding(
            [
                '```json\n{"findings": [], "verdict": "APPROVED", '
                '"confidence_score": 0.8, "summary": "clean"}\n```'
            ]
        )
        rt = create_red_team(bb, client=client)
        evaluation = rt.review(_assignment(), {"result": "x"})
        assert evaluation.verdict == RedTeamVerdict.APPROVED
        assert evaluation.findings == []

    def test_parse_error_falls_back_to_approved(
        self, tmp_path: Path
    ) -> None:
        bb = Blackboard(tmp_path / ".apex")
        client = _mock_client_yielding(["this is not json"])
        rt = create_red_team(bb, client=client)
        evaluation = rt.review(_assignment(), {"result": "x"})
        # Failing-open is intentional — see RedTeam.review docstring.
        assert evaluation.verdict == RedTeamVerdict.APPROVED
        assert any(
            f.severity == RedTeamSeverity.INFO for f in evaluation.findings
        )

    def test_attempt_context_appears_in_prompt(
        self, tmp_path: Path
    ) -> None:
        """Phase 12: the prompt the model sees mentions which attempt
        this is so it can adapt its severity threshold."""
        captured: dict[str, Any] = {}

        class _FakeClient:
            def __init__(self) -> None:
                self.messages = self

            def create(self, **kwargs: Any) -> Any:
                captured["messages"] = kwargs.get("messages")
                # Return a clean APPROVED so the test doesn't get
                # tangled in retry logic — we only care about the prompt.
                return _mock_client_yielding(
                    ['```json\n{"findings": [], "verdict": "APPROVED", '
                     '"confidence_score": 0.9, "summary": "ok"}\n```']
                ).messages.create(**kwargs)

        bb = Blackboard(tmp_path / ".apex")
        rt = create_red_team(bb, client=_FakeClient())
        rt.review(
            _assignment(), {"result": "x"},
            attempt_number=2, max_attempts=3,
        )
        prompt_text = " ".join(
            str(m.get("content", "")) for m in (captured.get("messages") or [])
        )
        assert "attempt 2 of 3" in prompt_text

    def test_final_attempt_invokes_leniency_hint(
        self, tmp_path: Path
    ) -> None:
        """Phase 12: on attempt N == max_attempts the prompt asks the
        Red Team to lean toward APPROVED unless there's a critical
        blocker — averts the ESCALATE spiral."""
        captured: dict[str, Any] = {}

        class _FakeClient:
            def __init__(self) -> None:
                self.messages = self

            def create(self, **kwargs: Any) -> Any:
                captured["messages"] = kwargs.get("messages")
                return _mock_client_yielding(
                    ['```json\n{"findings": [], "verdict": "APPROVED", '
                     '"confidence_score": 0.5, "summary": "ok"}\n```']
                ).messages.create(**kwargs)

        bb = Blackboard(tmp_path / ".apex")
        rt = create_red_team(bb, client=_FakeClient())
        rt.review(
            _assignment(), {"result": "x"},
            attempt_number=3, max_attempts=3,
        )
        prompt_text = " ".join(
            str(m.get("content", "")) for m in (captured.get("messages") or [])
        )
        assert "FINAL ATTEMPT" in prompt_text
        assert "Lean toward APPROVED" in prompt_text

    def test_drops_malformed_finding_entries(
        self, tmp_path: Path
    ) -> None:
        bb = Blackboard(tmp_path / ".apex")
        payload = json.dumps({
            "findings": [
                {
                    "severity": "high",
                    "description": "bug",
                    "evidence": "x.py:1",
                    "fix_suggestion": "add bounds check on the index",
                },
                {"severity": "high"},  # no description → dropped
                "not even a dict",
                {  # default INFO severity
                    "description": "minor bug",
                    "evidence": "y.py:1",
                    "fix_suggestion": "rename variable",
                },
            ],
            "verdict": "REJECTED",
            "confidence_score": 0.7,
            "summary": "x",
        })
        client = _mock_client_yielding([f"```json\n{payload}\n```"])
        rt = create_red_team(bb, client=client)
        evaluation = rt.review(_assignment(), {"result": "x"})
        # Two well-formed findings: one HIGH (blocks), one default INFO.
        assert len(evaluation.findings) == 2
        assert evaluation.verdict == RedTeamVerdict.REJECTED


# ────────────────────────────────────────────────────────────────────
# Supervisor integration — APPROVED + Red Team APPROVED → COMPLETED
# Supervisor integration — APPROVED + Red Team REJECTED → NEEDS_REVISION
# ────────────────────────────────────────────────────────────────────


def _coordinator_yielding(
    bb: Blackboard, supervisor_eval: SupervisorEvaluation
) -> DecisionCoordinator:
    """Build a real DecisionCoordinator whose ``supervisor_review`` is patched
    to return a canned :class:`SupervisorEvaluation`. Lets the supervisor's
    engine path run end-to-end while we control its verdict deterministically."""
    coord = DecisionCoordinator(tracker=DecisionTracker())
    coord.supervisor_review = MagicMock(return_value=supervisor_eval)  # type: ignore[method-assign]
    return coord


def _approved_supervisor_eval(task_id: str = "t1") -> SupervisorEvaluation:
    return SupervisorEvaluation(
        task_id=task_id,
        supervisor_id="sup",
        worker_result={"result": "ok"},
        expected_output="result of X",
        meets_requirements=True,
        quality_score=0.85,
        gaps=[],
        verdict=SupervisorVerdict.APPROVED,
    )


class TestSupervisorRedTeamIntegration:
    def test_red_team_approves_completes_task(
        self, tmp_path: Path
    ) -> None:
        bb = Blackboard(tmp_path / ".apex")
        coord = _coordinator_yielding(bb, _approved_supervisor_eval())

        # Worker delivers a good result.
        worker_client = _mock_client_yielding(
            [
                '```json\n{"result": "ok", "approach_used": "did it", '
                '"lessons_learned": []}\n```'
            ]
        )
        # Red Team approves with no findings.
        red_team_client = _mock_client_yielding(
            [
                '```json\n{"findings": [], "verdict": "APPROVED", '
                '"confidence_score": 0.8, "summary": "clean"}\n```'
            ]
        )

        worker = create_worker(
            bb, complexity=TaskComplexity.SIMPLE, client=worker_client,
            coordinator=coord,
        )
        rt_factory = lambda: create_red_team(bb, client=red_team_client)
        sup = create_supervisor(
            bb, client=worker_client, coordinator=coord,
            red_team_factory=rt_factory,
        )

        result = sup.oversee(_assignment(), worker)
        assert result.status == TaskStatus.COMPLETED

    def test_red_team_rejects_routes_to_revision(
        self, tmp_path: Path
    ) -> None:
        bb = Blackboard(tmp_path / ".apex")
        coord = _coordinator_yielding(bb, _approved_supervisor_eval())

        # Worker delivers twice — first iteration runs, red team rejects,
        # supervisor flips to NEEDS_REVISION, retry worker runs and
        # eventually we hit MAX_ATTEMPTS or red team approves.
        worker_responses = [
            # First worker output
            '```json\n{"result": "v1", "approach_used": "first", '
            '"lessons_learned": []}\n```',
            # Retry worker output
            '```json\n{"result": "v2 (with fix)", "approach_used": "retry", '
            '"lessons_learned": []}\n```',
        ] * 4  # plenty of attempts available
        worker_client = _mock_client_yielding(worker_responses)

        # Red Team rejects v1 with a critical finding, then approves v2.
        red_team_responses = [
            '```json\n{"findings": ['
            '{"severity": "critical", "category": "security", '
            '"description": "secret in result", "evidence": "result:1", '
            '"fix_suggestion": "remove the API key from the result, '
            'load it from env at runtime"}'
            '], "verdict": "REJECTED", "confidence_score": 0.9, '
            '"summary": "leak"}\n```',
            '```json\n{"findings": [], "verdict": "APPROVED", '
            '"confidence_score": 0.85, "summary": "clean now"}\n```',
        ] * 4
        red_team_client = _mock_client_yielding(red_team_responses)

        worker = create_worker(
            bb, complexity=TaskComplexity.SIMPLE, client=worker_client,
            coordinator=coord,
        )

        # Worker factory recreates a worker after rejection.
        def worker_factory():
            return create_worker(
                bb, complexity=TaskComplexity.SIMPLE, client=worker_client,
                coordinator=coord,
            )

        rt_factory = lambda: create_red_team(bb, client=red_team_client)
        sup = create_supervisor(
            bb, client=worker_client, coordinator=coord,
            red_team_factory=rt_factory,
        )

        result = sup.oversee(
            _assignment(), worker, worker_factory=worker_factory,
        )
        # After the second iteration the red team approves → COMPLETED.
        assert result.status == TaskStatus.COMPLETED

    def test_no_red_team_factory_legacy_path_unaffected(
        self, tmp_path: Path
    ) -> None:
        """Phase 10.2 must not perturb supervisors built without the
        ``red_team_factory`` kwarg — that's the contract for the prior
        409 tests in the suite."""
        bb = Blackboard(tmp_path / ".apex")
        coord = _coordinator_yielding(bb, _approved_supervisor_eval())
        worker_client = _mock_client_yielding(
            [
                '```json\n{"result": "ok", "approach_used": "did", '
                '"lessons_learned": []}\n```'
            ]
        )
        worker = create_worker(
            bb, complexity=TaskComplexity.SIMPLE, client=worker_client,
            coordinator=coord,
        )
        sup = create_supervisor(
            bb, client=worker_client, coordinator=coord,
            # red_team_factory NOT passed → legacy flow
        )
        result = sup.oversee(_assignment(), worker)
        assert result.status == TaskStatus.COMPLETED


# ────────────────────────────────────────────────────────────────────
# Factory + agent role registration
# ────────────────────────────────────────────────────────────────────


class TestCreateRedTeam:
    def test_registers_in_blackboard(self, tmp_path: Path) -> None:
        bb = Blackboard(tmp_path / ".apex")
        rt = create_red_team(bb, client=MagicMock())
        snap = bb.active.get_agent(rt.agent_id)
        assert snap is not None
        assert snap.role == AgentRole.RED_TEAM

    def test_runs_on_powerful_tier(self, tmp_path: Path) -> None:
        """Red Team is a critical reviewer — runs on the orchestrator's
        tier (POWERFUL) by default. Without this, a weak model produces
        shallow nitpicks that would not catch real issues."""
        from apex.utils.model_selector import ModelSelector

        bb = Blackboard(tmp_path / ".apex")
        rt = create_red_team(bb, client=MagicMock())
        powerful_model = ModelSelector.select_model(TaskComplexity.COMPLEX)
        assert rt.model == powerful_model


class TestOrchestratorWiring:
    def test_red_team_disabled_means_no_factory(
        self, tmp_path: Path
    ) -> None:
        bb = Blackboard(tmp_path / ".apex")
        orch = create_orchestrator(
            bb, client=MagicMock(), use_engine=True, red_team_enabled=False,
        )
        # Internal helper exposes whether a factory will be provided.
        assert orch._build_red_team_factory() is None

    def test_red_team_enabled_provides_factory(
        self, tmp_path: Path
    ) -> None:
        bb = Blackboard(tmp_path / ".apex")
        orch = create_orchestrator(
            bb, client=MagicMock(), use_engine=True, red_team_enabled=True,
        )
        factory = orch._build_red_team_factory()
        assert factory is not None
        rt = factory()
        assert isinstance(rt, RedTeam)
