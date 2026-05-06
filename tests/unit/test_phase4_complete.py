"""
APEX — Fase 4: suite de tests del motor de decisión.

Cubre los 8 bloques de la spec — planner, decomposer, evaluator,
tracker, coordinator, integración Worker/Supervisor con el engine, y
aprendizaje continuo. El cliente del backend se mockea por completo.

Ejecutar con:
    pytest tests/unit/test_phase4_complete.py -v --tb=short
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from apex.agents import (
    Supervisor,
    Worker,
    create_orchestrator,
    create_supervisor,
    create_worker,
)
from apex.core.enums import (
    AgentRole,
    TaskComplexity,
    TaskStatus,
)
from apex.core.messages import TaskAssignment, TaskResult
from apex.engine import (
    DecisionAction,
    DecisionContext,
    DecisionCoordinator,
    DecisionOutcome,
    DecisionTracker,
    DecomposedTask,
    EvalRecommendation,
    PlanStep,
    ResultEvaluator,
    SelfEvaluation,
    SubTask,
    SupervisorEvaluation,
    SupervisorVerdict,
    TaskDecomposer,
    TaskPlan,
    TaskPlanner,
)
from apex.memory import Blackboard
from apex.memory.models import AgentStory, TaskSnapshot


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _wrap_response(text: str) -> MagicMock:
    block = MagicMock()
    block.text = text
    response = MagicMock()
    response.content = [block]
    return response


def _scripted_caller(responder):
    """Build an `api_caller(system, user)` from a `responder(system, user)`."""

    def caller(system: str, user: str) -> str:
        return responder(system=system, user=user)

    return caller


def _classify(user: str) -> str:
    """Identify the engine step a given user prompt corresponds to.

    Order matters — review prompts contain TASK + EXPECTED OUTPUT too.
    """
    if "MY RESULT" in user:
        return "self_eval"
    if "WORKER RESULT" in user and "WORKER SELF-EVALUATION" in user:
        return "supervisor_eval"
    if "Decompose" in user or '"subtasks":' in user:
        # decomposer prompt template explicitly says "Decompose..." in
        # the system; user template does not. We rely on the decomposer
        # echoing the task description; safest is the system-side check
        # below. This branch handles other call sites.
        return "decompose"
    if "needs_clarification" in user or "clarification_questions" in user:
        return "plan"
    if "Synthesise" in user or "synthesise" in user:
        return "synthesise"
    if "USER TASK" in user:
        return "analyse"
    if "EXPECTED OUTPUT" in user and "TASK" in user:
        return "execute"
    return "other"


def _assignment(
    *,
    task_id: str = "t-1",
    description: str = "Process the dataset",
    expected: str = "A summary",
    complexity: TaskComplexity = TaskComplexity.SIMPLE,
    conv_id: str = "conv-1",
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
    )


@pytest.fixture
def bb(tmp_path: Path) -> Blackboard:
    return Blackboard(tmp_path / "apex")


@pytest.fixture
def tracker(tmp_path: Path) -> DecisionTracker:
    return DecisionTracker(storage_path=tmp_path / "decisions.json")


# ═════════════════════════════════════════════
# BLOQUE 1 — TaskPlanner
# ═════════════════════════════════════════════


class TestTaskPlanner:
    def test_create_plan_returns_complete_object(self) -> None:
        responder = lambda system, user: (
            '```json\n{"steps": [{"step_number":1,"description":"do it",'
            '"expected_output":"x","can_fail":false}],'
            '"estimated_complexity":"SIMPLE","confidence":0.8,'
            '"assumptions":[],"needs_clarification":false,'
            '"clarification_questions":[]}\n```'
        )
        plan = TaskPlanner.create_plan(
            task_description="Do something",
            context={},
            prior_knowledge={},
            agent_id="a1",
            task_id="t1",
            api_caller=_scripted_caller(responder),
        )
        assert isinstance(plan, TaskPlan)
        assert plan.agent_id == "a1"
        assert plan.task_id == "t1"
        assert len(plan.steps) == 1
        assert plan.confidence == 0.8

    def test_needs_clarification_when_ambiguous(self) -> None:
        responder = lambda system, user: (
            '```json\n{"steps": [],"estimated_complexity":"MODERATE",'
            '"confidence":0.3,"assumptions":[],'
            '"needs_clarification":true,'
            '"clarification_questions":["What dataset?"]}\n```'
        )
        plan = TaskPlanner.create_plan(
            "Something vague", {}, {}, "a1", "t1",
            _scripted_caller(responder),
        )
        assert plan.needs_clarification is True
        assert "What dataset?" in plan.clarification_questions

    def test_low_confidence_when_unsure(self) -> None:
        responder = lambda system, user: (
            '```json\n{"steps":[],"estimated_complexity":"COMPLEX",'
            '"confidence":0.2,"assumptions":["heavy assumption"],'
            '"needs_clarification":false,"clarification_questions":[]}\n```'
        )
        plan = TaskPlanner.create_plan(
            "Hard thing", {}, {}, "a1", "t1",
            _scripted_caller(responder),
        )
        assert plan.confidence < 0.5

    def test_should_clarify_below_threshold(self) -> None:
        plan = TaskPlan(
            task_id="t", agent_id="a",
            confidence=0.3, needs_clarification=False,
        )
        assert TaskPlanner.should_clarify(plan) is True
        # needs_clarification triggers it too:
        plan2 = TaskPlan(
            task_id="t", agent_id="a",
            confidence=0.9, needs_clarification=True,
        )
        assert TaskPlanner.should_clarify(plan2) is True

    def test_should_ask_supervisor_in_grey_zone(self) -> None:
        plan = TaskPlan(
            task_id="t", agent_id="a", confidence=0.5,
        )
        assert TaskPlanner.should_ask_supervisor(plan) is True
        plan_lo = TaskPlan(task_id="t", agent_id="a", confidence=0.39)
        assert TaskPlanner.should_ask_supervisor(plan_lo) is False
        plan_hi = TaskPlan(task_id="t", agent_id="a", confidence=0.65)
        assert TaskPlanner.should_ask_supervisor(plan_hi) is False

    def test_is_confident_at_or_above_threshold(self) -> None:
        plan = TaskPlan(task_id="t", agent_id="a", confidence=0.6)
        assert TaskPlanner.is_confident(plan) is True
        plan2 = TaskPlan(task_id="t", agent_id="a", confidence=0.59)
        assert TaskPlanner.is_confident(plan2) is False

    def test_assumptions_preserved(self) -> None:
        responder = lambda system, user: (
            '```json\n{"steps":[],"estimated_complexity":"MODERATE",'
            '"confidence":0.7,"assumptions":["assumed Q1 only"],'
            '"needs_clarification":false,"clarification_questions":[]}\n```'
        )
        plan = TaskPlanner.create_plan(
            "x", {}, {}, "a1", "t1", _scripted_caller(responder),
        )
        assert "assumed Q1 only" in plan.assumptions

    def test_degraded_plan_on_api_error(self) -> None:
        def boom(system, user):
            raise RuntimeError("api down")

        plan = TaskPlanner.create_plan(
            "x", {}, {}, "a1", "t1", _scripted_caller(boom),
        )
        # Degraded — confidence 0.5, no needs_clarification, has an
        # assumption explaining the degradation.
        assert plan.confidence == 0.5
        assert plan.needs_clarification is False
        assert any("degraded" in a.lower() for a in plan.assumptions)


# ═════════════════════════════════════════════
# BLOQUE 2 — TaskDecomposer
# ═════════════════════════════════════════════


class TestTaskDecomposer:
    def test_should_decompose_false_for_trivial_simple(self) -> None:
        assert TaskDecomposer.should_decompose(
            "x", TaskComplexity.TRIVIAL, {}
        ) is False
        assert TaskDecomposer.should_decompose(
            "x", TaskComplexity.SIMPLE, {}
        ) is False

    def test_should_decompose_true_for_complex_without_history(self) -> None:
        assert TaskDecomposer.should_decompose(
            "Big architectural refactor",
            TaskComplexity.COMPLEX,
            {},
        ) is True

    def test_should_decompose_false_when_solo_history_succeeded(self) -> None:
        prior = {
            "similar_stories": [
                {
                    "task_description_summary": "build a sales report",
                    "what_worked": "did it solo",
                    "what_failed": "",
                },
                {
                    "task_description_summary": "build a sales report Q2",
                    "what_worked": "another solo win",
                    "what_failed": "",
                },
            ]
        }
        assert TaskDecomposer.should_decompose(
            "Build a sales report", TaskComplexity.COMPLEX, prior,
        ) is False

    def test_should_decompose_true_when_solo_history_failed(self) -> None:
        prior = {
            "similar_stories": [
                {
                    "task_description_summary": "process the dataset",
                    "what_worked": "",
                    "what_failed": "ran out of memory",
                },
                {
                    "task_description_summary": "process the dataset again",
                    "what_worked": "",
                    "what_failed": "timed out",
                },
            ]
        }
        # MODERATE leans on history.
        assert TaskDecomposer.should_decompose(
            "Process the dataset", TaskComplexity.MODERATE, prior,
        ) is True

    def test_decompose_returns_at_most_max_subtasks(self) -> None:
        # Feed MAX_SUBTASKS+1 to verify the clamp.
        from apex.engine.decomposer import MAX_SUBTASKS

        entries = [
            f'{{"description":"part {i}","expected_output":"x{i}",'
            f'"complexity":"SIMPLE","depends_on":[]}}'
            for i in range(MAX_SUBTASKS + 1)
        ]
        responder = lambda system, user: (
            '```json\n{"subtasks":[' + ",".join(entries) + '],'
            '"division_reasoning":"natural split","can_parallelize":true}\n```'
        )
        result = TaskDecomposer.decompose(
            "Big task", {}, "a1", "t1", _scripted_caller(responder),
        )
        assert len(result.subtasks) == MAX_SUBTASKS

    def test_decompose_returns_one_subtask_when_no_split(self) -> None:
        responder = lambda system, user: (
            '```json\n{"subtasks":[{"description":"the whole task",'
            '"expected_output":"","complexity":"MODERATE","depends_on":[]}],'
            '"division_reasoning":"unsplittable","can_parallelize":false}\n```'
        )
        result = TaskDecomposer.decompose(
            "Indivisible thing", {}, "a1", "t1", _scripted_caller(responder),
        )
        assert len(result.subtasks) == 1

    def test_can_parallelize_true_when_independent(self) -> None:
        responder = lambda system, user: (
            '```json\n{"subtasks":['
            '{"description":"A","expected_output":"","complexity":"SIMPLE","depends_on":[]},'
            '{"description":"B","expected_output":"","complexity":"SIMPLE","depends_on":[]}'
            '],"division_reasoning":"independent","can_parallelize":true}\n```'
        )
        result = TaskDecomposer.decompose(
            "x", {}, "a1", "t1", _scripted_caller(responder),
        )
        assert result.can_parallelize is True

    def test_can_parallelize_false_when_dependent(self) -> None:
        responder = lambda system, user: (
            '```json\n{"subtasks":['
            '{"description":"A","expected_output":"","complexity":"SIMPLE","depends_on":[]},'
            '{"description":"B","expected_output":"","complexity":"SIMPLE","depends_on":["dep"]}'
            '],"division_reasoning":"sequential","can_parallelize":true}\n```'
        )
        result = TaskDecomposer.decompose(
            "x", {}, "a1", "t1", _scripted_caller(responder),
        )
        # B depends on something → must be sequential even if model says parallelisable.
        assert result.can_parallelize is False


# ═════════════════════════════════════════════
# BLOQUE 3 — ResultEvaluator
# ═════════════════════════════════════════════


class TestResultEvaluator:
    def test_self_evaluate_returns_recommendation(self) -> None:
        responder = lambda system, user: (
            '```json\n{"result_summary":"ok","confidence_score":0.9,'
            '"quality_assessment":"clean","what_went_well":["x"],'
            '"what_could_be_better":[],"recommendation":"DELIVER"}\n```'
        )
        ev = ResultEvaluator.self_evaluate(
            "task", "expected", {"result": "ok"}, "a1", "t1",
            _scripted_caller(responder),
        )
        assert isinstance(ev, SelfEvaluation)
        assert ev.recommendation == EvalRecommendation.DELIVER

    def test_deliver_when_quality_high(self) -> None:
        responder = lambda system, user: (
            '```json\n{"result_summary":"good","confidence_score":0.95,'
            '"quality_assessment":"strong","what_went_well":["x"],'
            '"what_could_be_better":[],"recommendation":"DELIVER"}\n```'
        )
        ev = ResultEvaluator.self_evaluate(
            "t", "e", {}, "a", "t1", _scripted_caller(responder),
        )
        assert ev.recommendation == EvalRecommendation.DELIVER

    def test_ask_supervisor_when_dubious(self) -> None:
        responder = lambda system, user: (
            '```json\n{"result_summary":"unsure","confidence_score":0.5,'
            '"quality_assessment":"some gaps","what_went_well":[],'
            '"what_could_be_better":["coverage"],'
            '"recommendation":"ASK_SUPERVISOR"}\n```'
        )
        ev = ResultEvaluator.self_evaluate(
            "t", "e", {}, "a", "t1", _scripted_caller(responder),
        )
        assert ev.recommendation == EvalRecommendation.ASK_SUPERVISOR

    def test_supervisor_evaluate_uses_self_eval_in_prompt(self) -> None:
        captured: list[str] = []

        def responder(system, user):
            captured.append(user)
            return (
                '```json\n{"meets_requirements":true,"quality_score":0.85,'
                '"gaps":[],"verdict":"APPROVED"}\n```'
            )

        worker_eval = SelfEvaluation(
            task_id="t1", agent_id="a1",
            result_summary="ok",
            confidence_score=0.7,
            recommendation=EvalRecommendation.DELIVER,
        )
        ev = ResultEvaluator.supervisor_evaluate(
            "task", "expected",
            {"result": "x"},
            worker_eval,
            "sup-1", "t1",
            _scripted_caller(responder),
        )
        # The self-eval JSON must have been embedded in the prompt.
        assert any('"recommendation":' in p or '"recommendation":' in p
                   for p in captured)
        assert ev.verdict == SupervisorVerdict.APPROVED

    def test_supervisor_approved_when_meets_requirements(self) -> None:
        responder = lambda system, user: (
            '```json\n{"meets_requirements":true,"quality_score":0.9,'
            '"gaps":[],"verdict":"APPROVED"}\n```'
        )
        ev = ResultEvaluator.supervisor_evaluate(
            "t", "e", {}, None, "s", "t1", _scripted_caller(responder),
        )
        assert ev.verdict == SupervisorVerdict.APPROVED

    def test_supervisor_reject_and_retry_when_unacceptable(self) -> None:
        responder = lambda system, user: (
            '```json\n{"meets_requirements":false,"quality_score":0.2,'
            '"gaps":["missing analysis"],"verdict":"REJECT_AND_RETRY"}\n```'
        )
        ev = ResultEvaluator.supervisor_evaluate(
            "t", "e", {}, None, "s", "t1", _scripted_caller(responder),
        )
        assert ev.verdict == SupervisorVerdict.REJECT_AND_RETRY

    def test_supervisor_escalate(self) -> None:
        responder = lambda system, user: (
            '```json\n{"meets_requirements":false,"quality_score":0.0,'
            '"gaps":["beyond my level"],"verdict":"ESCALATE"}\n```'
        )
        ev = ResultEvaluator.supervisor_evaluate(
            "t", "e", {}, None, "s", "t1", _scripted_caller(responder),
        )
        assert ev.verdict == SupervisorVerdict.ESCALATE


# ═════════════════════════════════════════════
# BLOQUE 4 — DecisionTracker
# ═════════════════════════════════════════════


class TestDecisionTracker:
    def test_record_outcome_persists_to_disk(self, tmp_path: Path) -> None:
        path = tmp_path / "decisions.json"
        tracker = DecisionTracker(storage_path=path)
        tracker.record_outcome(
            decision_id="d1",
            decision_type="EXECUTE_ALONE",
            was_correct=True,
            outcome="went well",
            lessons=["learn x"],
            keywords=["sales", "report"],
        )
        assert path.exists()
        # Reload from disk and verify persistence.
        tracker2 = DecisionTracker(storage_path=path)
        loaded = tracker2.load()
        assert len(loaded) == 1
        assert loaded[0].decision_id == "d1"

    def test_get_similar_decision_outcomes_filters_by_type(
        self, tmp_path: Path
    ) -> None:
        tracker = DecisionTracker(storage_path=tmp_path / "d.json")
        tracker.record_outcome(
            "d1", "EXECUTE_ALONE", True, "ok", keywords=["sales"],
        )
        tracker.record_outcome(
            "d2", "DELEGATE", True, "split it", keywords=["sales"],
        )
        out = tracker.get_similar_decision_outcomes(
            "EXECUTE_ALONE", ["sales"]
        )
        assert all(o.decision_type == "EXECUTE_ALONE" for o in out)
        assert len(out) == 1

    def test_get_similar_returns_relevant_first(self, tmp_path: Path) -> None:
        tracker = DecisionTracker(storage_path=tmp_path / "d.json")
        tracker.record_outcome(
            "d1", "EXECUTE_ALONE", True, "x", keywords=["unrelated"],
        )
        tracker.record_outcome(
            "d2", "EXECUTE_ALONE", True, "y",
            keywords=["customer", "reviews", "summarise"],
        )
        out = tracker.get_similar_decision_outcomes(
            "EXECUTE_ALONE", ["customer reviews"]
        )
        assert out[0].decision_id == "d2"

    def test_quality_stats_empty_below_threshold(
        self, tmp_path: Path
    ) -> None:
        tracker = DecisionTracker(storage_path=tmp_path / "d.json")
        for i in range(4):
            tracker.record_outcome(
                f"d{i}", "EXECUTE_ALONE", True, "ok",
            )
        assert tracker.get_decision_quality_stats() == {}

    def test_quality_stats_populated_at_threshold(
        self, tmp_path: Path
    ) -> None:
        tracker = DecisionTracker(storage_path=tmp_path / "d.json")
        for i in range(5):
            tracker.record_outcome(
                f"d{i}", "EXECUTE_ALONE", True, "ok",
            )
        stats = tracker.get_decision_quality_stats()
        assert stats != {}
        assert stats["total_outcomes"] == 5
        assert "EXECUTE_ALONE" in stats["per_type"]

    def test_quality_stats_isolate_types(self, tmp_path: Path) -> None:
        tracker = DecisionTracker(storage_path=tmp_path / "d.json")
        for i in range(3):
            tracker.record_outcome(
                f"a{i}", "EXECUTE_ALONE", True, "ok",
            )
        for i in range(3):
            tracker.record_outcome(
                f"b{i}", "DELEGATE", False, "bad",
            )
        stats = tracker.get_decision_quality_stats()
        assert "EXECUTE_ALONE" in stats["per_type"]
        assert "DELEGATE" in stats["per_type"]
        assert stats["per_type"]["EXECUTE_ALONE"]["correct"] == 3
        assert stats["per_type"]["DELEGATE"]["incorrect"] == 3

    def test_corrupt_json_quarantined_and_load_continues(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A truncated/garbled JSON file is moved aside and load returns []."""
        path = tmp_path / "d.json"
        path.write_text("{this is not valid json", encoding="utf-8")

        with caplog.at_level("WARNING", logger="apex.engine.decision_tracker"):
            tracker = DecisionTracker(storage_path=path)
            loaded = tracker.load()

        assert loaded == []
        assert not path.exists(), "corrupt file should have been moved aside"
        siblings = list(tmp_path.iterdir())
        assert any(
            s.name.startswith("d.json.corrupt-") for s in siblings
        ), f"expected a quarantine file in {tmp_path}, got {siblings}"
        # The warning explicitly mentions the quarantine.
        assert any(
            "could not be parsed" in r.message and "moved aside" in r.message
            for r in caplog.records
        ), caplog.records

        # The next save creates a fresh, valid file.
        tracker.record_outcome("d1", "EXECUTE_ALONE", True, "ok")
        assert path.exists()

    def test_invalid_entries_are_skipped_with_log(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Entries that don't validate against the schema are logged + skipped."""
        path = tmp_path / "d.json"
        path.write_text(
            json.dumps([
                {  # missing required ``decision_id`` / ``decision_type``
                    "outcome_description": "broken",
                },
                {  # valid
                    "decision_id": "good-1",
                    "decision_type": "EXECUTE_ALONE",
                    "outcome_description": "ok",
                },
                "not-an-object",  # wrong type entirely
            ]),
            encoding="utf-8",
        )

        with caplog.at_level("WARNING", logger="apex.engine.decision_tracker"):
            tracker = DecisionTracker(storage_path=path)
            loaded = tracker.load()

        assert len(loaded) == 1
        assert loaded[0].decision_id == "good-1"
        # The original file should NOT be quarantined — JSON parse OK.
        assert path.exists()
        # Two warnings expected: the dict that fails validation + the string.
        warnings = [
            r for r in caplog.records
            if "ignoring entry" in r.message
        ]
        assert len(warnings) == 2

    def test_non_list_payload_starts_empty_with_log(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A JSON object at the top level (not a list) starts empty + logs."""
        path = tmp_path / "d.json"
        path.write_text('{"oops": "not a list"}', encoding="utf-8")

        with caplog.at_level("WARNING", logger="apex.engine.decision_tracker"):
            tracker = DecisionTracker(storage_path=path)
            loaded = tracker.load()

        assert loaded == []
        assert any(
            "does not contain a JSON list" in r.message
            for r in caplog.records
        )


# ═════════════════════════════════════════════
# BLOQUE 5 — DecisionCoordinator
# ═════════════════════════════════════════════


class TestDecisionCoordinator:
    def _build_ctx(
        self,
        bb: Blackboard,
        complexity: TaskComplexity = TaskComplexity.MODERATE,
        description: str = "a moderate task to do",
    ) -> DecisionContext:
        return DecisionContext(
            task_id="t-decide",
            task_description=description,
            complexity=complexity,
            agent_id="a-1",
            agent_role=AgentRole.WORKER,
            prior_knowledge={},
            context={},
        )

    def test_decide_ask_clarification_when_plan_says_so(
        self, bb: Blackboard, tracker: DecisionTracker
    ) -> None:
        responder = lambda system, user: (
            '```json\n{"steps":[],"estimated_complexity":"MODERATE",'
            '"confidence":0.3,"assumptions":[],'
            '"needs_clarification":true,'
            '"clarification_questions":["clarify scope"]}\n```'
        )
        coord = DecisionCoordinator(tracker=tracker)
        result = coord.decide(
            self._build_ctx(bb), _scripted_caller(responder), bb,
        )
        assert result.action == DecisionAction.ASK_CLARIFICATION
        assert "clarify scope" in result.clarification_questions

    def test_decide_delegate_when_complex(
        self, bb: Blackboard, tracker: DecisionTracker
    ) -> None:
        def responder(system, user):
            if "subtasks" in user.lower() or "Decompose" in system:
                return (
                    '```json\n{"subtasks":['
                    '{"description":"part A","expected_output":"","complexity":"SIMPLE","depends_on":[]},'
                    '{"description":"part B","expected_output":"","complexity":"SIMPLE","depends_on":[]}'
                    '],"division_reasoning":"split","can_parallelize":true}\n```'
                )
            # Plan
            return (
                '```json\n{"steps":[],"estimated_complexity":"COMPLEX",'
                '"confidence":0.7,"assumptions":[],'
                '"needs_clarification":false,"clarification_questions":[]}\n```'
            )

        coord = DecisionCoordinator(tracker=tracker)
        ctx = self._build_ctx(bb, complexity=TaskComplexity.COMPLEX)
        result = coord.decide(ctx, _scripted_caller(responder), bb)
        assert result.action == DecisionAction.DELEGATE
        assert result.decomposition is not None

    def test_decide_execute_alone_when_simple(
        self, bb: Blackboard, tracker: DecisionTracker
    ) -> None:
        responder = lambda system, user: (
            '```json\n{"steps":[],"estimated_complexity":"SIMPLE",'
            '"confidence":0.9,"assumptions":[],'
            '"needs_clarification":false,"clarification_questions":[]}\n```'
        )
        coord = DecisionCoordinator(tracker=tracker)
        ctx = self._build_ctx(bb, complexity=TaskComplexity.SIMPLE)
        result = coord.decide(ctx, _scripted_caller(responder), bb)
        assert result.action == DecisionAction.EXECUTE_ALONE

    def test_decide_consults_history(
        self, bb: Blackboard, tracker: DecisionTracker
    ) -> None:
        # Pre-seed an outcome.
        tracker.record_outcome(
            "d-prev", "EXECUTION_PLAN", True,
            "did it solo last time", keywords=["sales report"],
        )
        responder = lambda system, user: (
            '```json\n{"steps":[],"estimated_complexity":"SIMPLE",'
            '"confidence":0.8,"assumptions":[],'
            '"needs_clarification":false,"clarification_questions":[]}\n```'
        )
        coord = DecisionCoordinator(tracker=tracker)
        ctx = self._build_ctx(
            bb, description="Build the sales report for Q2",
            complexity=TaskComplexity.SIMPLE,
        )
        result = coord.decide(ctx, _scripted_caller(responder), bb)
        # The reasoning text mentions prior outcomes when there were any.
        assert "prior outcomes" in result.reasoning.lower()

    def test_decide_records_decision_in_blackboard(
        self, bb: Blackboard, tracker: DecisionTracker
    ) -> None:
        responder = lambda system, user: (
            '```json\n{"steps":[],"estimated_complexity":"SIMPLE",'
            '"confidence":0.8,"assumptions":[],'
            '"needs_clarification":false,"clarification_questions":[]}\n```'
        )
        coord = DecisionCoordinator(tracker=tracker)
        coord.decide(
            self._build_ctx(bb, complexity=TaskComplexity.SIMPLE),
            _scripted_caller(responder),
            bb,
        )
        decisions = bb.active.get_decisions(task_id="t-decide")
        assert len(decisions) == 1
        assert decisions[0].decision_type == "EXECUTE_ALONE"

    def test_evaluate_and_recommend_records_outcome(
        self, bb: Blackboard, tracker: DecisionTracker
    ) -> None:
        responder = lambda system, user: (
            '```json\n{"result_summary":"ok","confidence_score":0.9,'
            '"quality_assessment":"good","what_went_well":[],'
            '"what_could_be_better":[],"recommendation":"DELIVER"}\n```'
        )
        coord = DecisionCoordinator(tracker=tracker)
        ev = coord.evaluate_and_recommend(
            "task", "expected", {"r": "ok"},
            agent_id="a", agent_role=AgentRole.WORKER, task_id="t",
            api_caller=_scripted_caller(responder),
        )
        assert ev.recommendation == EvalRecommendation.DELIVER
        assert any(
            o.decision_type == "SELF_EVALUATION" for o in tracker.outcomes
        )

    def test_supervisor_review_records_outcome(
        self, bb: Blackboard, tracker: DecisionTracker
    ) -> None:
        responder = lambda system, user: (
            '```json\n{"meets_requirements":true,"quality_score":0.9,'
            '"gaps":[],"verdict":"APPROVED"}\n```'
        )
        coord = DecisionCoordinator(tracker=tracker)
        ev = coord.supervisor_review(
            "task", "expected", {"r": "ok"}, None,
            supervisor_id="s", task_id="t",
            api_caller=_scripted_caller(responder),
        )
        assert ev.verdict == SupervisorVerdict.APPROVED
        assert any(
            o.decision_type == "SUPERVISOR_REVIEW" for o in tracker.outcomes
        )


# ═════════════════════════════════════════════
# BLOQUE 6 — Worker integration
# ═════════════════════════════════════════════


def _build_engine_responder(
    *,
    self_eval_recommendation: str = "DELIVER",
    plan_confidence: float = 0.8,
    plan_needs_clarification: bool = False,
    decompose_subtasks: int = 0,
):
    """Comprehensive responder for end-to-end Worker tests."""

    plan_questions = (
        '["clarify"]' if plan_needs_clarification else "[]"
    )
    plan_response = (
        '```json\n{"steps":[],"estimated_complexity":"SIMPLE",'
        f'"confidence":{plan_confidence},"assumptions":[],'
        f'"needs_clarification":{str(plan_needs_clarification).lower()},'
        f'"clarification_questions":{plan_questions}'
        '}\n```'
    )
    if decompose_subtasks == 2:
        decompose_response = (
            '```json\n{"subtasks":['
            '{"description":"A","expected_output":"","complexity":"SIMPLE","depends_on":[]},'
            '{"description":"B","expected_output":"","complexity":"SIMPLE","depends_on":[]}'
            '],"division_reasoning":"split","can_parallelize":true}\n```'
        )
    else:
        decompose_response = (
            '```json\n{"subtasks":[{"description":"the whole task",'
            '"expected_output":"","complexity":"MODERATE","depends_on":[]}],'
            '"division_reasoning":"unsplittable","can_parallelize":false}\n```'
        )

    execute_response = (
        '```json\n{"result":"task done","approach_used":"direct",'
        '"lessons_learned":[]}\n```'
    )
    self_eval_response = (
        '```json\n{"result_summary":"ok","confidence_score":0.85,'
        '"quality_assessment":"good","what_went_well":["x"],'
        '"what_could_be_better":[],'
        f'"recommendation":"{self_eval_recommendation}"}}\n```'
    )

    def responder(system, user):
        # Order matters.
        if "MY RESULT" in user:
            return self_eval_response
        if "WORKER RESULT" in user and "WORKER SELF-EVALUATION" in user:
            return (
                '```json\n{"meets_requirements":true,"quality_score":0.85,'
                '"gaps":[],"verdict":"APPROVED"}\n```'
            )
        if "Decompose" in system or "subtasks" in user.lower():
            return decompose_response
        # Planner system prompt is the only one that asks for the
        # plan-shaped JSON.
        if "honest APEX planner" in system:
            return plan_response
        # Worker execute prompt comes from the Worker's own system prompt.
        if "EXPECTED OUTPUT" in user and "TASK" in user and "MY RESULT" not in user:
            return execute_response
        return '```json\n{"note":"stub"}\n```'

    return responder


class TestWorkerIntegration:
    def _build(
        self,
        bb: Blackboard,
        responder,
        coordinator=None,
    ) -> Worker:
        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(
            side_effect=lambda **kwargs: _wrap_response(
                responder(system=kwargs["system"], user=kwargs["messages"][-1]["content"])
            )
        )
        coord = coordinator or DecisionCoordinator(
            tracker=DecisionTracker(storage_path=Path(bb._root) / "tracker.json")
        )
        return create_worker(
            bb,
            complexity=TaskComplexity.SIMPLE,
            client=client,
            coordinator=coord,
        )

    def test_worker_uses_coordinator_decide_at_start(
        self, bb: Blackboard
    ) -> None:
        responder = _build_engine_responder()
        coord = DecisionCoordinator()
        # Wrap decide to spy on it.
        original_decide = coord.decide
        spy_calls: list[Any] = []

        def spy_decide(ctx, api_caller, blackboard):
            spy_calls.append(ctx)
            return original_decide(ctx, api_caller, blackboard)

        coord.decide = spy_decide  # type: ignore[assignment]

        worker = self._build(bb, responder, coordinator=coord)
        bb.active.register_task(
            TaskSnapshot(
                task_id="t-worker",
                description="task description",
                assigned_to=worker.agent_id,
                started_at=_now(),
            )
        )
        worker.execute(_assignment(task_id="t-worker"))
        assert len(spy_calls) >= 1

    def test_clarification_pending_surfaces_in_output(
        self, bb: Blackboard
    ) -> None:
        responder = _build_engine_responder(
            plan_needs_clarification=True,
            plan_confidence=0.3,
        )
        worker = self._build(bb, responder)
        bb.active.register_task(
            TaskSnapshot(
                task_id="t-clarify",
                description="ambiguous task",
                assigned_to=worker.agent_id,
                started_at=_now(),
            )
        )
        result = worker.execute(_assignment(task_id="t-clarify"))
        assert isinstance(result.output, dict)
        assert result.output.get("clarification_pending") is True

    def test_ask_supervisor_recommendation_visible_in_output(
        self, bb: Blackboard
    ) -> None:
        responder = _build_engine_responder(
            self_eval_recommendation="ASK_SUPERVISOR"
        )
        worker = self._build(bb, responder)
        bb.active.register_task(
            TaskSnapshot(
                task_id="t-ask",
                description="dubious task",
                assigned_to=worker.agent_id,
                started_at=_now(),
            )
        )
        result = worker.execute(_assignment(task_id="t-ask"))
        assert isinstance(result.output, dict)
        embedded_eval = result.output.get("self_evaluation")
        assert embedded_eval is not None
        assert embedded_eval["recommendation"] == "ASK_SUPERVISOR"

    def test_worker_does_not_retry_when_attempts_exhausted(
        self, bb: Blackboard
    ) -> None:
        # Pre-fill all attempt slots.
        for i in range(3):
            bb.active.attempt_task("t-cap", f"prev-{i}")

        responder = _build_engine_responder()
        worker = self._build(bb, responder)
        # Don't even register the task — the worker bails before
        # touching the API.
        result = worker.execute(_assignment(task_id="t-cap"))
        assert result.status == TaskStatus.FAILED
        assert result.output["reason"] == "MAX_ATTEMPTS_REACHED"


# ═════════════════════════════════════════════
# BLOQUE 7 — Supervisor integration
# ═════════════════════════════════════════════


class TestSupervisorIntegration:
    def _completed_result(
        self,
        *,
        conv_id: str = "conv-1",
        task_id: str = "t-1",
        embed_self_eval: SelfEvaluation | None = None,
    ) -> TaskResult:
        output: dict[str, Any] = {"result": "stub output"}
        if embed_self_eval is not None:
            output["self_evaluation"] = embed_self_eval.to_dict()
        return TaskResult(
            sender_id="worker-x",
            sender_role=AgentRole.WORKER,
            conversation_id=conv_id,
            task_id=task_id,
            status=TaskStatus.COMPLETED,
            output=output,
            quality_score=0.7,
        )

    def _make_worker(
        self, conv_id: str, task_id: str, self_eval: SelfEvaluation | None = None
    ) -> MagicMock:
        worker = MagicMock(spec=Worker)
        worker.agent_id = f"worker-{id(worker)}"
        worker.execute = MagicMock(
            return_value=self._completed_result(
                conv_id=conv_id, task_id=task_id, embed_self_eval=self_eval,
            )
        )
        return worker

    def _build_supervisor(
        self, bb: Blackboard, verdict: str,
    ) -> Supervisor:
        def responder(system, user):
            if "WORKER RESULT" in user and "WORKER SELF-EVALUATION" in user:
                return (
                    '```json\n{"meets_requirements":'
                    f'{"true" if verdict == "APPROVED" else "false"},'
                    '"quality_score":0.7,"gaps":["a missing piece"],'
                    f'"verdict":"{verdict}"}}\n```'
                )
            return '```json\n{"note":"stub"}\n```'

        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(
            side_effect=lambda **kwargs: _wrap_response(
                responder(system=kwargs["system"], user=kwargs["messages"][-1]["content"])
            )
        )
        coord = DecisionCoordinator(
            tracker=DecisionTracker(storage_path=Path(bb._root) / "tracker.json")
        )
        return create_supervisor(bb, client=client, coordinator=coord)

    def test_supervisor_approved_returns_result(self, bb: Blackboard) -> None:
        sup = self._build_supervisor(bb, verdict="APPROVED")
        assignment = _assignment(task_id="t-1")
        worker = self._make_worker(
            assignment.conversation_id, assignment.task_id,
        )
        bb.active.register_task(
            TaskSnapshot(
                task_id="t-1", description=assignment.description,
                assigned_to=worker.agent_id,
                supervisor_id=sup.agent_id,
                started_at=_now(),
            )
        )
        result = sup.oversee(assignment, worker)
        assert result.status == TaskStatus.COMPLETED

    def test_supervisor_needs_revision_creates_new_worker(
        self, bb: Blackboard
    ) -> None:
        # Verdict NEEDS_REVISION first time, APPROVED second time.
        verdicts = ["NEEDS_REVISION", "APPROVED"]
        verdict_iter = iter(verdicts)

        def responder(system, user):
            if "WORKER RESULT" in user and "WORKER SELF-EVALUATION" in user:
                v = next(verdict_iter, "APPROVED")
                meets = "true" if v == "APPROVED" else "false"
                return (
                    '```json\n{"meets_requirements":' + meets +
                    ',"quality_score":0.6,"gaps":["a gap"],'
                    f'"verdict":"{v}"}}\n```'
                )
            return '```json\n{"note":"stub"}\n```'

        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(
            side_effect=lambda **kwargs: _wrap_response(
                responder(system=kwargs["system"], user=kwargs["messages"][-1]["content"])
            )
        )
        coord = DecisionCoordinator(
            tracker=DecisionTracker(storage_path=Path(bb._root) / "tracker.json")
        )
        sup = create_supervisor(bb, client=client, coordinator=coord)

        assignment = _assignment(task_id="t-needs-rev")
        bb.active.register_task(
            TaskSnapshot(
                task_id="t-needs-rev", description=assignment.description,
                assigned_to="worker-init",
                supervisor_id=sup.agent_id,
                started_at=_now(),
            )
        )
        workers_built: list[MagicMock] = []

        def factory():
            w = self._make_worker(
                assignment.conversation_id, "t-needs-rev",
            )
            workers_built.append(w)
            bb.active.attempt_task("t-needs-rev", w.agent_id)
            return w

        initial = factory()
        result = sup.oversee(assignment, initial, worker_factory=factory)

        assert result.status == TaskStatus.COMPLETED
        # Initial + one retry = 2 workers built.
        assert len(workers_built) == 2

    def test_supervisor_reject_and_retry_respects_attempt_cap(
        self, bb: Blackboard
    ) -> None:
        sup = self._build_supervisor(bb, verdict="REJECT_AND_RETRY")

        assignment = _assignment(task_id="t-rar")
        bb.active.register_task(
            TaskSnapshot(
                task_id="t-rar", description=assignment.description,
                assigned_to="initial",
                supervisor_id=sup.agent_id,
                started_at=_now(),
            )
        )
        workers_built: list[MagicMock] = []

        def factory():
            w = self._make_worker(
                assignment.conversation_id, "t-rar",
            )
            workers_built.append(w)
            bb.active.attempt_task("t-rar", w.agent_id)
            return w

        initial = factory()
        result = sup.oversee(assignment, initial, worker_factory=factory)

        # Three workers max — supervisor must escalate after that.
        assert len(workers_built) == 3
        assert result.status == TaskStatus.FAILED
        assert result.output.get("escalated") is True

    def test_supervisor_early_intervention_on_worker_caveat(
        self, bb: Blackboard
    ) -> None:
        # Worker self-eval flags ASK_SUPERVISOR; supervisor verdict APPROVED.
        worker_eval = SelfEvaluation(
            task_id="t-early", agent_id="w1",
            confidence_score=0.5,
            recommendation=EvalRecommendation.ASK_SUPERVISOR,
        )

        def responder(system, user):
            if "WORKER RESULT" in user and "WORKER SELF-EVALUATION" in user:
                return (
                    '```json\n{"meets_requirements":true,"quality_score":0.7,'
                    '"gaps":[],"verdict":"APPROVED"}\n```'
                )
            return '```json\n{"note":"stub"}\n```'

        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(
            side_effect=lambda **kwargs: _wrap_response(
                responder(system=kwargs["system"], user=kwargs["messages"][-1]["content"])
            )
        )
        coord = DecisionCoordinator(
            tracker=DecisionTracker(storage_path=Path(bb._root) / "tracker.json")
        )
        sup = create_supervisor(bb, client=client, coordinator=coord)

        assignment = _assignment(task_id="t-early")
        worker = self._make_worker(
            assignment.conversation_id, "t-early", self_eval=worker_eval,
        )
        bb.active.register_task(
            TaskSnapshot(
                task_id="t-early", description=assignment.description,
                assigned_to=worker.agent_id,
                supervisor_id=sup.agent_id,
                started_at=_now(),
            )
        )
        sup.oversee(assignment, worker)

        # An INTERVENE decision should have been recorded as part of
        # the early-intervention path.
        decisions = bb.active.get_decisions(task_id="t-early")
        intervene_decisions = [
            d for d in decisions
            if d.decision_type == "INTERVENE"
            and d.context.get("early_intervention") is True
        ]
        assert len(intervene_decisions) >= 1


# ═════════════════════════════════════════════
# BLOQUE 8 — Aprendizaje continuo
# ═════════════════════════════════════════════


class TestContinuousLearning:
    def test_stats_appear_after_five_outcomes_same_type(
        self, tmp_path: Path
    ) -> None:
        tracker = DecisionTracker(storage_path=tmp_path / "d.json")
        for i in range(5):
            tracker.record_outcome(
                f"d{i}", "EXECUTE_ALONE", True, "won", keywords=["alpha"],
            )
        stats = tracker.get_decision_quality_stats()
        assert stats["total_outcomes"] == 5

    def test_second_run_consults_first_runs_outcomes(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "d.json"
        # First "run" — record some outcomes.
        first_tracker = DecisionTracker(storage_path=path)
        first_tracker.record_outcome(
            "old-d-1", "EXECUTION_PLAN", True,
            "the salesreport approach worked",
            keywords=["sales", "report"],
        )

        # Second "run" — fresh tracker over the same path.
        second_tracker = DecisionTracker(storage_path=path)
        outcomes = second_tracker.get_similar_decision_outcomes(
            "EXECUTION_PLAN", ["sales report"],
        )
        assert len(outcomes) >= 1
        assert outcomes[0].outcome_description.startswith("the salesreport")

    def test_history_of_failures_increases_decompose_signal(self) -> None:
        # No history → MODERATE → not decompose.
        assert TaskDecomposer.should_decompose(
            "task X", TaskComplexity.MODERATE, {},
        ) is False
        # All-failure history → MODERATE → decompose.
        prior = {
            "similar_stories": [
                {
                    "task_description_summary": "task X attempt",
                    "what_failed": "failed badly",
                },
                {
                    "task_description_summary": "task X another attempt",
                    "what_failed": "ran out of memory",
                },
            ]
        }
        assert TaskDecomposer.should_decompose(
            "task X", TaskComplexity.MODERATE, prior,
        ) is True

    def test_quality_stats_reflect_real_improvement(
        self, tmp_path: Path
    ) -> None:
        tracker = DecisionTracker(storage_path=tmp_path / "d.json")
        # First batch: poor.
        for i in range(5):
            tracker.record_outcome(
                f"old{i}", "SUPERVISOR_REVIEW",
                was_correct=False,
                outcome="missed gaps",
            )
        # Second batch: better.
        for i in range(5):
            tracker.record_outcome(
                f"new{i}", "SUPERVISOR_REVIEW",
                was_correct=True,
                outcome="caught gaps",
            )
        stats = tracker.get_decision_quality_stats()
        # With ten evaluated outcomes split 50/50, trend should be improving.
        assert stats["trend"] == "improving"


# ═════════════════════════════════════════════
# BLOQUE 9 — POST-RED HARDENING
# ═════════════════════════════════════════════


class TestEngineApiCallerCentralised:
    """Red #5: every agent shares one BaseAgent._engine_api_caller."""

    def test_base_agent_provides_engine_api_caller(self, bb: Blackboard) -> None:
        from apex.agents.base_agent import BaseAgent

        # All three roles inherit from BaseAgent; the helper lives there.
        assert hasattr(BaseAgent, "_engine_api_caller")
        # Each concrete agent simply delegates — no override of its own.
        worker = create_worker(
            bb, complexity=TaskComplexity.SIMPLE, client=MagicMock(),
        )
        sup = create_supervisor(bb, client=MagicMock())
        orch = create_orchestrator(bb, client=MagicMock())
        for agent in (worker, sup, orch):
            assert agent._engine_api_caller.__func__ is BaseAgent._engine_api_caller


class TestPlanReachesExecutePrompt:
    """Red #1: the plan the planner produced must show up in the
    execute prompt, not be discarded after generation."""

    def test_plan_steps_in_execute_prompt(self, bb: Blackboard) -> None:
        execute_prompts: list[str] = []

        def responder(system, user):
            if "MY RESULT" in user:
                return (
                    '```json\n{"result_summary":"ok",'
                    '"confidence_score":0.9,"quality_assessment":"x",'
                    '"what_went_well":[],"what_could_be_better":[],'
                    '"recommendation":"DELIVER"}\n```'
                )
            if "honest APEX planner" in system:
                return (
                    '```json\n{"steps":['
                    '{"step_number":1,"description":"first step",'
                    '"expected_output":"intermediate","can_fail":false},'
                    '{"step_number":2,"description":"second step",'
                    '"expected_output":"final","can_fail":false}'
                    '],"estimated_complexity":"SIMPLE","confidence":0.8,'
                    '"assumptions":["assumed Q1 only"],'
                    '"needs_clarification":false,'
                    '"clarification_questions":[]}\n```'
                )
            if "EXPECTED OUTPUT" in user and "TASK" in user and "MY RESULT" not in user:
                execute_prompts.append(user)
                return (
                    '```json\n{"result":"done","approach_used":"x",'
                    '"lessons_learned":[]}\n```'
                )
            return '```json\n{"note":"stub"}\n```'

        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(
            side_effect=lambda **kw: _wrap_response(
                responder(system=kw["system"], user=kw["messages"][-1]["content"])
            )
        )
        coord = DecisionCoordinator(
            tracker=DecisionTracker(storage_path=Path(bb._root) / "tracker.json")
        )
        worker = create_worker(
            bb, complexity=TaskComplexity.SIMPLE, client=client, coordinator=coord,
        )
        bb.active.register_task(
            TaskSnapshot(
                task_id="t-plan-prompt", description="task",
                assigned_to=worker.agent_id, started_at=_now(),
            )
        )
        worker.execute(_assignment(task_id="t-plan-prompt"))

        assert execute_prompts, "the worker never reached execute"
        joined = "\n".join(execute_prompts)
        # Plan steps embedded.
        assert "PLANNED STEPS" in joined
        assert "first step" in joined
        assert "second step" in joined
        # Plan assumptions embedded.
        assert "PLAN ASSUMPTIONS" in joined
        assert "Q1 only" in joined


class TestPlannerSeesPriorContent:
    """Red #2: the planner prompt carries real story content, not only counts."""

    def test_planner_prompt_includes_story_text(self) -> None:
        captured: list[str] = []

        def caller(system: str, user: str) -> str:
            captured.append(user)
            return (
                '```json\n{"steps":[],"estimated_complexity":"MODERATE",'
                '"confidence":0.7,"assumptions":[],'
                '"needs_clarification":false,'
                '"clarification_questions":[]}\n```'
            )

        prior = {
            "similar_stories": [
                {
                    "task_description_summary": "process the customer dataset",
                    "approach_used": "chunked pandas reads",
                    "what_worked": "no memory blow-up",
                },
                {
                    "task_description_summary": "second similar task",
                    "approach_used": "second approach",
                    "what_failed": "ran out of memory",
                },
            ],
            "known_pitfalls": [
                {"description": "watch null revenue rows"},
            ],
        }
        TaskPlanner.create_plan(
            task_description="x", context={}, prior_knowledge=prior,
            agent_id="a1", task_id="t1", api_caller=caller,
        )
        assert captured
        prompt = captured[0]
        assert "chunked pandas reads" in prompt
        assert "no memory blow-up" in prompt
        assert "ran out of memory" in prompt
        assert "watch null revenue rows" in prompt


class TestSelfEvalDoesNotClaimCorrectness:
    """Red #3: evaluate_and_recommend never marks was_correct=True
    on the basis of the worker's own opinion."""

    def test_was_correct_none_for_deliver(self, tmp_path: Path) -> None:
        tracker = DecisionTracker(storage_path=tmp_path / "d.json")
        coord = DecisionCoordinator(tracker=tracker)
        responder = lambda system, user: (
            '```json\n{"result_summary":"ok","confidence_score":0.9,'
            '"quality_assessment":"good","what_went_well":[],'
            '"what_could_be_better":[],"recommendation":"DELIVER"}\n```'
        )
        coord.evaluate_and_recommend(
            "task", "expected", {"r": "ok"},
            agent_id="a", agent_role=AgentRole.WORKER, task_id="t",
            api_caller=_scripted_caller(responder),
        )
        # The recorded outcome must NOT claim correctness.
        outcomes = [
            o for o in tracker.outcomes
            if o.decision_type == "SELF_EVALUATION"
        ]
        assert len(outcomes) == 1
        assert outcomes[0].was_correct is None

    def test_was_correct_none_for_other_recommendations(self, tmp_path: Path) -> None:
        tracker = DecisionTracker(storage_path=tmp_path / "d.json")
        coord = DecisionCoordinator(tracker=tracker)
        for rec in ("DELIVER_WITH_CAVEAT", "RETRY", "ASK_SUPERVISOR"):
            responder = lambda system, user, rec=rec: (
                '```json\n{"result_summary":"ok","confidence_score":0.5,'
                '"quality_assessment":"x","what_went_well":[],'
                '"what_could_be_better":[],'
                f'"recommendation":"{rec}"}}\n```'
            )
            coord.evaluate_and_recommend(
                "task", "expected", {},
                agent_id="a", agent_role=AgentRole.WORKER, task_id="t",
                api_caller=_scripted_caller(responder),
            )
        for o in tracker.outcomes:
            if o.decision_type == "SELF_EVALUATION":
                assert o.was_correct is None

    def test_supervisor_review_still_records_truth(self, tmp_path: Path) -> None:
        tracker = DecisionTracker(storage_path=tmp_path / "d.json")
        coord = DecisionCoordinator(tracker=tracker)
        responder = lambda system, user: (
            '```json\n{"meets_requirements":true,"quality_score":0.9,'
            '"gaps":[],"verdict":"APPROVED"}\n```'
        )
        coord.supervisor_review(
            "task", "expected", {"r": "ok"}, None,
            supervisor_id="s", task_id="t",
            api_caller=_scripted_caller(responder),
        )
        sup_outcomes = [
            o for o in tracker.outcomes
            if o.decision_type == "SUPERVISOR_REVIEW"
        ]
        assert len(sup_outcomes) == 1
        assert sup_outcomes[0].was_correct is True


class TestRetryReRecordsApproach:
    """Red #4: when the self-eval RETRY path runs, the second attempt's
    approach replaces the first one in the AgentStory."""

    def test_second_attempt_approach_persisted(self, bb: Blackboard) -> None:
        attempt = {"count": 0}

        def responder(system, user):
            if "MY RESULT" in user:
                attempt["count"] += 1
                if attempt["count"] == 1:
                    return (
                        '```json\n{"result_summary":"first",'
                        '"confidence_score":0.4,"quality_assessment":"meh",'
                        '"what_went_well":[],"what_could_be_better":["redo"],'
                        '"recommendation":"RETRY"}\n```'
                    )
                return (
                    '```json\n{"result_summary":"second",'
                    '"confidence_score":0.9,"quality_assessment":"good",'
                    '"what_went_well":[],"what_could_be_better":[],'
                    '"recommendation":"DELIVER"}\n```'
                )
            if "honest APEX planner" in system:
                return (
                    '```json\n{"steps":[],"estimated_complexity":"SIMPLE",'
                    '"confidence":0.8,"assumptions":[],'
                    '"needs_clarification":false,'
                    '"clarification_questions":[]}\n```'
                )
            if "EXPECTED OUTPUT" in user and "TASK" in user and "MY RESULT" not in user:
                if attempt["count"] == 0:
                    return (
                        '```json\n{"result":"first attempt",'
                        '"approach_used":"approach A",'
                        '"lessons_learned":[]}\n```'
                    )
                return (
                    '```json\n{"result":"second attempt",'
                    '"approach_used":"approach B (retry)",'
                    '"lessons_learned":[]}\n```'
                )
            return '```json\n{"note":"stub"}\n```'

        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(
            side_effect=lambda **kw: _wrap_response(
                responder(system=kw["system"], user=kw["messages"][-1]["content"])
            )
        )
        coord = DecisionCoordinator(
            tracker=DecisionTracker(storage_path=Path(bb._root) / "tracker.json")
        )
        worker = create_worker(
            bb, complexity=TaskComplexity.SIMPLE, client=client, coordinator=coord,
        )
        bb.active.register_task(
            TaskSnapshot(
                task_id="t-retry-approach", description="task",
                assigned_to=worker.agent_id, started_at=_now(),
            )
        )
        worker.execute(_assignment(task_id="t-retry-approach"))

        # The story persisted in institutional memory should carry
        # approach B (the second attempt's approach), not approach A.
        stories = bb.institutional.memory.agent_stories
        assert stories, "no story recorded"
        approaches = [s.approach_used for s in stories]
        assert any("B" in a or "retry" in a for a in approaches), (
            f"second-attempt approach not recorded; saw: {approaches}"
        )


# ═════════════════════════════════════════════
# BLOQUE 9 — Supervisor feedback propagation
# ═════════════════════════════════════════════


class TestSupervisorFeedbackPropagation:
    """The retry worker must SEE the gaps the supervisor flagged.

    Without this, the loop "worker delivers → supervisor rejects with
    specific gaps → fresh worker tries again → same flaws → reject"
    burns through ``MAX_ATTEMPTS`` with no improvement, which is what
    we observed in real smoke runs before the fix.
    """

    def test_augment_assignment_for_retry_merges_context_immutably(self):
        """The helper must produce a new ``TaskAssignment`` (frozen
        original untouched) with the retry context merged in."""
        from apex.agents.supervisor import _augment_assignment_for_retry

        original = _assignment(task_id="t-fp")
        original_ctx_snapshot = dict(original.context)

        retry_ctx = {
            "supervisor_feedback": ["missing X", "wrong Y"],
            "supervisor_verdict": "NEEDS_REVISION",
            "previous_attempt_failed": True,
        }
        enriched = _augment_assignment_for_retry(original, retry_ctx)

        # Original frozen + untouched.
        assert original.context == original_ctx_snapshot
        assert enriched is not original
        # Merged.
        assert enriched.context["supervisor_feedback"] == ["missing X", "wrong Y"]
        assert enriched.context["supervisor_verdict"] == "NEEDS_REVISION"
        assert enriched.context["previous_attempt_failed"] is True

    def test_augment_preserves_existing_context_keys(self):
        from apex.agents.supervisor import _augment_assignment_for_retry

        original = TaskAssignment(
            sender_id="o", sender_role=AgentRole.ORCHESTRATOR,
            conversation_id="c", task_id="t",
            description="d", expected_output="e",
            complexity=TaskComplexity.SIMPLE,
            context={"shared": "keep me", "depends_on": ["x"]},
        )
        enriched = _augment_assignment_for_retry(
            original,
            {"supervisor_feedback": ["fix Z"]},
        )
        assert enriched.context["shared"] == "keep me"
        assert enriched.context["depends_on"] == ["x"]
        assert enriched.context["supervisor_feedback"] == ["fix Z"]

    def test_engine_review_returns_retry_context_with_gaps(
        self, bb: Blackboard, tracker: DecisionTracker
    ):
        """``_engine_review`` must surface the supervisor's gaps so
        the oversee loop can feed them to the next worker."""
        from apex.agents.supervisor import Supervisor as Sup
        from apex.engine import SupervisorVerdict

        # Mock the coordinator so the supervisor_review yields a
        # NEEDS_REVISION verdict with concrete gaps.
        coord = MagicMock(spec=DecisionCoordinator)
        coord.supervisor_review = MagicMock(
            return_value=SupervisorEvaluation(
                task_id="t-fp",
                supervisor_id="s-fp",
                meets_requirements=False,
                quality_score=0.4,
                gaps=["missing index on short_code", "no TTL strategy"],
                verdict=SupervisorVerdict.NEEDS_REVISION,
            )
        )

        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(return_value=_wrap_response(""))

        sup = Sup(
            agent_id="s-fp", model="gpt-4.1-mini",
            blackboard=bb, client=client, coordinator=coord,
        )
        # Register a task so attempts/auth checks resolve.
        bb.active.register_task(TaskSnapshot(
            task_id="t-fp", description="d",
            assigned_to="w-fp",
        ))

        result = TaskResult(
            sender_id="w-fp", sender_role=AgentRole.WORKER,
            conversation_id="c", task_id="t-fp",
            status=TaskStatus.COMPLETED, output={"result": "weak"},
            quality_score=0.4,
        )

        new_worker_sentinel = MagicMock()
        new_worker_sentinel.agent_id = "w-fp-2"
        worker_factory = MagicMock(return_value=new_worker_sentinel)

        final, next_worker, retry_ctx = sup._engine_review(
            assignment=_assignment(task_id="t-fp"),
            worker=MagicMock(agent_id="w-fp"),
            result=result,
            worker_factory=worker_factory,
            max_attempts=3,
        )

        assert final is None, "should not return final on NEEDS_REVISION"
        assert next_worker is new_worker_sentinel
        assert retry_ctx["supervisor_verdict"] == "NEEDS_REVISION"
        assert retry_ctx["previous_attempt_failed"] is True
        assert "missing index on short_code" in retry_ctx["supervisor_feedback"]
        assert "no TTL strategy" in retry_ctx["supervisor_feedback"]

    def test_worker_prompt_includes_feedback_when_retry(
        self, bb: Blackboard
    ):
        """``Worker._execute_task`` builds the user message with a
        ``PRIOR SUPERVISOR FEEDBACK`` block when the assignment carries
        retry context — that's the actual mechanism by which the gaps
        reach the model."""
        # Capture the prompt the worker sends.
        captured: dict[str, Any] = {}

        def _spy(**kwargs):
            captured["system"] = kwargs["system"]
            captured["user"] = kwargs["messages"][-1]["content"]
            return _wrap_response('```json\n{"result":"ok","approach_used":"a"}\n```')

        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = _spy

        worker = create_worker(
            bb, complexity=TaskComplexity.SIMPLE, client=client,
        )

        # Assignment WITH retry context (simulating a second attempt).
        assignment = TaskAssignment(
            sender_id="s", sender_role=AgentRole.SUPERVISOR,
            conversation_id="c", task_id="t-retry",
            description="Design the schema",
            expected_output="A schema",
            complexity=TaskComplexity.SIMPLE,
            context={
                "supervisor_feedback": [
                    "missing index on short_code",
                    "no TTL strategy",
                ],
                "supervisor_verdict": "NEEDS_REVISION",
                "previous_attempt_failed": True,
            },
        )
        bb.active.register_task(TaskSnapshot(
            task_id="t-retry", description="Design the schema",
            assigned_to=worker.agent_id,
        ))

        worker.execute(assignment)

        prompt = captured["user"]
        assert "PRIOR SUPERVISOR FEEDBACK" in prompt, (
            f"feedback block missing from prompt:\n{prompt[:500]}"
        )
        assert "missing index on short_code" in prompt
        assert "no TTL strategy" in prompt
        # The retry-context keys must NOT also appear under the
        # generic CONTEXT dump — that would duplicate them.
        # ``cleaned_context`` strips them out.
        # (We allow them under the dedicated block above only.)

    def test_worker_prompt_no_feedback_block_when_first_attempt(
        self, bb: Blackboard
    ):
        """First attempt (no retry context) → no feedback block at all."""
        captured: dict[str, Any] = {}

        def _spy(**kwargs):
            captured["user"] = kwargs["messages"][-1]["content"]
            return _wrap_response('```json\n{"result":"ok","approach_used":"a"}\n```')

        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = _spy

        worker = create_worker(
            bb, complexity=TaskComplexity.SIMPLE, client=client,
        )
        assignment = _assignment(task_id="t-first")
        bb.active.register_task(TaskSnapshot(
            task_id="t-first", description="d",
            assigned_to=worker.agent_id,
        ))
        worker.execute(assignment)

        assert "PRIOR SUPERVISOR FEEDBACK" not in captured["user"]


# ═════════════════════════════════════════════
# BLOQUE 10 — Audit fixes (4 real bugs caught + regressed)
# ═════════════════════════════════════════════


class TestAuditFixes:
    """Regression tests for the 4 bugs found during the deep audit:

    1. Worker hits anti-loop fuse → registered an orphan snapshot with
       ``task_id=None`` because ``checkin`` was skipped.
    2. ``self.complete()`` raised ``KeyError``/``PermissionError`` and
       the worker reported COMPLETED upstream anyway (structural lie).
    3. ``what_worked`` was the first lesson the model mentioned —
       arbitrary, polluting institutional memory.
    4. Malformed ``self_evaluation`` field silently bypassed the
       supervisor's early-intervene path.
    """

    def test_max_attempts_path_still_checks_in(self, bb: Blackboard):
        """When ``attempt_task`` returns False, the worker must still
        bind its snapshot to the task — without that the active memory
        keeps an orphan agent with ``task_id=None``."""
        from apex.memory.models import TaskSnapshot
        client = MagicMock()
        client.messages = MagicMock()
        # Should never be called — the anti-loop fuse fires first.
        client.messages.create = MagicMock(
            side_effect=AssertionError("API must not be called when fuse fires")
        )

        # Burn through MAX_ATTEMPTS (3) before the worker even tries.
        bb.active.register_task(TaskSnapshot(
            task_id="t-fuse", description="d", assigned_to=None,
        ))
        for ghost in ("g1", "g2", "g3"):
            bb.active.attempt_task("t-fuse", ghost)

        worker = create_worker(
            bb, complexity=TaskComplexity.SIMPLE, client=client,
        )
        assignment = _assignment(task_id="t-fuse")
        result = worker.execute(assignment)

        # Result is FAILED with the right reason — that part already worked.
        assert result.status == TaskStatus.FAILED
        assert result.output["reason"] == "MAX_ATTEMPTS_REACHED"

        # And the snapshot is bound to t-fuse, not orphaned.
        snap = bb.active.get_agent(worker.agent_id)
        assert snap is not None
        assert snap.task_id == "t-fuse", (
            f"snapshot still orphan; got task_id={snap.task_id!r}"
        )

    def test_complete_persistence_failure_returns_failed(self, bb: Blackboard):
        """If the blackboard refuses to persist (e.g. PermissionError
        from ownership check), the worker must NOT report COMPLETED."""
        from apex.memory.models import TaskSnapshot

        def _scripted(**kwargs):
            user = kwargs["messages"][-1]["content"]
            if "EXPECTED OUTPUT" in user and "TASK" in user and "MY RESULT" not in user:
                return _wrap_response(
                    '```json\n{"result":"work product","approach_used":"x",'
                    '"lessons_learned":[]}\n```'
                )
            if "MY RESULT" in user:  # self-eval
                return _wrap_response(
                    '```json\n{"result_summary":"ok","confidence_score":0.9,'
                    '"quality_assessment":"good","what_went_well":[],'
                    '"what_could_be_better":[],"recommendation":"DELIVER"}\n```'
                )
            if "needs_clarification" in user:  # planner
                return _wrap_response(
                    '```json\n{"steps":[],"estimated_complexity":"SIMPLE",'
                    '"confidence":0.9,"assumptions":[],"needs_clarification":false,'
                    '"clarification_questions":[]}\n```'
                )
            return _wrap_response('```json\n{"note":"stub"}\n```')

        client = MagicMock()
        client.messages = MagicMock()
        client.messages.create = MagicMock(side_effect=_scripted)

        worker = create_worker(
            bb, complexity=TaskComplexity.SIMPLE, client=client,
        )

        # Register the task as belonging to a DIFFERENT worker so
        # ``agent_complete`` raises PermissionError on the auth check.
        bb.active.register_task(TaskSnapshot(
            task_id="t-perm", description="d",
            assigned_to="someone-else",
        ))
        result = worker.execute(_assignment(task_id="t-perm"))

        # The worker MUST NOT lie: persistence failed → status FAILED.
        assert result.status == TaskStatus.FAILED, (
            f"expected FAILED on persistence error, got {result.status}"
        )
        assert "_persistence_error" in result.output

    def test_what_worked_keeps_all_lessons(self, bb: Blackboard):
        """The institutional memory must keep every lesson, not just
        the first one (which is whatever the LLM mentioned first)."""
        story = bb.agent_complete.__wrapped__ if hasattr(
            bb.agent_complete, "__wrapped__"
        ) else None
        # Build via the public path:
        from apex.memory.models import AgentSnapshot, TaskSnapshot
        bb.agent_checkin(AgentSnapshot(
            agent_id="w-many", role=AgentRole.WORKER,
            task_id="t-many", model_used="gpt-4.1-mini",
        ))
        bb.active.register_task(TaskSnapshot(
            task_id="t-many", description="task",
            assigned_to="w-many",
        ))
        result_story = bb.agent_complete(
            "w-many", "t-many",
            result={"r": "ok"},
            lessons=[
                "minor typo fixed",
                "architecture sound",
                "tests added",
            ],
        )
        # All three lessons survive.
        assert "minor typo fixed" in result_story.what_worked
        assert "architecture sound" in result_story.what_worked
        assert "tests added" in result_story.what_worked

    def test_malformed_self_eval_falls_back_to_ask_supervisor(self):
        """When the worker emits a ``self_evaluation`` field with the
        wrong shape, ``_extract_self_eval`` returns a synthetic
        ``ASK_SUPERVISOR`` rather than ``None`` — that keeps the
        early-intervene path active even on broken outputs."""
        from apex.agents.supervisor import Supervisor as Sup

        # Worker said something but its self_evaluation is the wrong type.
        bad_result = TaskResult(
            sender_id="w-bad", sender_role=AgentRole.WORKER,
            conversation_id="c", task_id="t-bad",
            status=TaskStatus.COMPLETED,
            output={
                "result": "some answer",
                "self_evaluation": "this should have been a dict",
            },
            quality_score=0.5,
        )
        eval_back = Sup._extract_self_eval(bad_result)
        assert eval_back is not None, (
            "malformed self_eval must NOT silently disappear"
        )
        assert eval_back.recommendation == EvalRecommendation.ASK_SUPERVISOR

        # Worker that genuinely did NOT self-evaluate (legacy path):
        # extract_self_eval returns None — that path stays as before.
        result_no_eval = TaskResult(
            sender_id="w-clean", sender_role=AgentRole.WORKER,
            conversation_id="c", task_id="t-clean",
            status=TaskStatus.COMPLETED,
            output={"result": "answer"},  # no self_evaluation key at all
            quality_score=0.8,
        )
        assert Sup._extract_self_eval(result_no_eval) is None

    def test_malformed_self_eval_dict_with_wrong_fields_falls_back(self):
        """A dict that doesn't validate against the schema (e.g. missing
        required fields) must also fall back to ASK_SUPERVISOR rather
        than disappear."""
        from apex.agents.supervisor import Supervisor as Sup

        bad_result = TaskResult(
            sender_id="w-x", sender_role=AgentRole.WORKER,
            conversation_id="c", task_id="t-x",
            status=TaskStatus.COMPLETED,
            output={
                "result": "answer",
                # Missing required ``task_id``/``agent_id`` etc.
                "self_evaluation": {"some_random_key": "value"},
            },
            quality_score=0.5,
        )
        eval_back = Sup._extract_self_eval(bad_result)
        assert eval_back is not None
        assert eval_back.recommendation == EvalRecommendation.ASK_SUPERVISOR
