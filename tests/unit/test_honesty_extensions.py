"""Tests for the Phase 10.0 honesty extensions.

Covers the three additions:

* **Citations** — when a tool registry is wired in, the worker's
  prompt asks for a ``citations`` list and the response shape is
  preserved through the parser into the worker's final output.
* **Confidence chain** — ``Orchestrator._build_confidence_chain``
  pulls the planner confidence (captured at analyze time) and the
  per-part data (worker self-evaluation confidence + supervisor
  status) together, leaving fields ``None`` when the source data
  is missing rather than padding with fake numbers.
* **Calibration** — :meth:`DecisionTracker.get_calibration` buckets
  outcomes by advertised confidence and reports the empirical
  success rate per bucket; outcomes without confidence or without
  ``was_correct`` are excluded; small buckets surface as ``None``
  rather than misleading high-variance percentages.

No real model calls are made; everything mocks the backend.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from apex.agents.factory import create_orchestrator, create_worker
from apex.core.enums import AgentRole, TaskComplexity, TaskStatus
from apex.core.messages import TaskAssignment
from apex.engine.decision_tracker import (
    DecisionOutcome,
    DecisionTracker,
)
from apex.memory import Blackboard
from apex.tools import WorkspaceRoot, build_default_registry


# ────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────


def _mock_client(responses: list[str]) -> Any:
    """Mock backend client whose ``messages.create`` cycles ``responses``."""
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


def _assignment(tmp_path: Path, description: str = "task") -> TaskAssignment:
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


# ────────────────────────────────────────────────────────────────────
# Citations in worker output
# ────────────────────────────────────────────────────────────────────


class TestCitations:
    def test_citations_preserved_through_tool_loop(
        self, tmp_path: Path
    ) -> None:
        """The worker's final-answer JSON keeps the ``citations`` list
        when the tool-loop path produces one."""
        ws = WorkspaceRoot(tmp_path)
        (tmp_path / "main.py").write_text("HELLO = 'world'\n", encoding="utf-8")

        responses = [
            '```json\n{"tool_call": {"tool": "read_file", "args": {"path": "main.py"}}}\n```',
            (
                "```json\n"
                "{"
                '"result": "HELLO equals \'world\'", '
                '"approach_used": "read main.py", '
                '"lessons_learned": [], '
                '"citations": [{"claim": "HELLO = \'world\'", '
                '"source": "read_file", "ref": "main.py:1"}]'
                "}\n```"
            ),
        ]
        client = _mock_client(responses)
        bb = Blackboard(tmp_path / ".apex")
        worker = create_worker(
            bb,
            complexity=TaskComplexity.SIMPLE,
            client=client,
            tool_registry=build_default_registry(ws),
        )
        result = worker.execute(_assignment(tmp_path))
        assert result.status == TaskStatus.COMPLETED
        assert "citations" in result.output
        cites = result.output["citations"]
        assert isinstance(cites, list) and len(cites) == 1
        assert cites[0]["source"] == "read_file"
        assert cites[0]["ref"] == "main.py:1"

    def test_legacy_path_unaffected_by_citations(
        self, tmp_path: Path
    ) -> None:
        """Without a tool registry the worker's prompt does NOT ask
        for citations and the legacy single-call path is unchanged."""
        client = _mock_client(
            ['```json\n{"result": "ok", "approach_used": "did", "lessons_learned": []}\n```']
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
        # Legacy output schema has no citations field.
        assert "citations" not in result.output


# ────────────────────────────────────────────────────────────────────
# Confidence chain
# ────────────────────────────────────────────────────────────────────


class TestConfidenceChain:
    def test_chain_collects_per_part_confidence(
        self, tmp_path: Path
    ) -> None:
        bb = Blackboard(tmp_path / ".apex")
        orch = create_orchestrator(bb, client=MagicMock(), use_engine=False)
        # Simulate what the orchestrator collects after delegated parts
        # complete: each entry has ``output`` carrying a ``self_evaluation``.
        collected = [
            {
                "part": "part-A",
                "status": "COMPLETED",
                "output": {
                    "result": "x",
                    "self_evaluation": {"confidence_score": 0.82},
                },
            },
            {
                "part": "part-B",
                "status": "FAILED",
                "output": {
                    "result": "y",
                    "self_evaluation": {"confidence_score": 0.30},
                },
            },
            {
                # Missing self_evaluation → confidence stays None,
                # not faked.
                "part": "part-C",
                "status": "COMPLETED",
                "output": {"result": "z"},
            },
        ]
        orch._last_planner_confidence = 0.75

        chain = orch._build_confidence_chain(collected)
        assert chain["planner"] == 0.75
        assert chain["parts"][0]["worker_self_eval_confidence"] == 0.82
        assert chain["parts"][0]["supervisor_status"] == "COMPLETED"
        assert chain["parts"][1]["worker_self_eval_confidence"] == 0.30
        assert chain["parts"][1]["supervisor_status"] == "FAILED"
        # Missing self_evaluation must surface as None — never invented.
        assert chain["parts"][2]["worker_self_eval_confidence"] is None

    def test_planner_confidence_none_when_unknown(
        self, tmp_path: Path
    ) -> None:
        bb = Blackboard(tmp_path / ".apex")
        orch = create_orchestrator(bb, client=MagicMock(), use_engine=False)
        # Default ``_last_planner_confidence`` is None; helper must
        # surface that honestly rather than padding with 0.5.
        chain = orch._build_confidence_chain([])
        assert chain["planner"] is None
        assert chain["parts"] == []


# ────────────────────────────────────────────────────────────────────
# Calibration tracking
# ────────────────────────────────────────────────────────────────────


class TestCalibration:
    def test_returns_empty_without_confidence_data(
        self, tmp_path: Path
    ) -> None:
        tracker = DecisionTracker(storage_path=tmp_path / "out.json")
        # Outcomes recorded without confidence cannot feed calibration.
        for i in range(5):
            tracker.record_outcome(
                decision_id=f"d{i}",
                decision_type="SUPERVISOR_REVIEW",
                was_correct=True,
                outcome="ok",
                # confidence intentionally omitted
            )
        assert tracker.get_calibration() == {}

    def test_buckets_populate_with_confidence_and_was_correct(
        self, tmp_path: Path
    ) -> None:
        tracker = DecisionTracker(storage_path=tmp_path / "out.json")
        # 4 entries in the high bucket, 3 correct → 0.75 success rate.
        for i, ok in enumerate([True, True, True, False]):
            tracker.record_outcome(
                decision_id=f"high{i}",
                decision_type="SUPERVISOR_REVIEW",
                was_correct=ok,
                confidence=0.92,
                outcome="x",
            )
        # 3 entries in the low bucket, 1 correct → 0.33 success rate.
        for i, ok in enumerate([False, False, True]):
            tracker.record_outcome(
                decision_id=f"low{i}",
                decision_type="SUPERVISOR_REVIEW",
                was_correct=ok,
                confidence=0.15,
                outcome="x",
            )

        calib = tracker.get_calibration()
        assert calib["evaluated_outcomes"] == 7
        high = calib["buckets"]["high"]
        assert high["total"] == 4
        assert high["correct"] == 3
        assert abs(high["success_rate"] - 0.75) < 1e-9

        low = calib["buckets"]["low"]
        assert low["total"] == 3
        assert abs(low["success_rate"] - (1 / 3)) < 1e-9

        # Empty bucket reports no success rate, not a fake number.
        medium = calib["buckets"]["medium_lo"]
        assert medium["total"] == 0
        assert medium["success_rate"] is None

    def test_small_bucket_returns_none_success_rate(
        self, tmp_path: Path
    ) -> None:
        tracker = DecisionTracker(storage_path=tmp_path / "out.json")
        # Only 2 entries — under the default min_per_bucket=3.
        for ok in (True, True):
            tracker.record_outcome(
                decision_id="x",
                decision_type="SUPERVISOR_REVIEW",
                was_correct=ok,
                confidence=0.9,
                outcome="x",
            )
        calib = tracker.get_calibration()
        assert calib["buckets"]["high"]["total"] == 2
        # 2/2 correct could be misleading — surface as None.
        assert calib["buckets"]["high"]["success_rate"] is None

    def test_outcomes_without_was_correct_excluded(
        self, tmp_path: Path
    ) -> None:
        tracker = DecisionTracker(storage_path=tmp_path / "out.json")
        # SELF_EVALUATION outcomes carry confidence but was_correct=None.
        for i in range(5):
            tracker.record_outcome(
                decision_id=f"se{i}",
                decision_type="SELF_EVALUATION",
                was_correct=None,
                confidence=0.7,
                outcome="x",
            )
        # No supervisor-reviewed outcomes → calibration empty.
        assert tracker.get_calibration() == {}

    def test_outcome_persists_confidence_to_disk(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "out.json"
        tracker = DecisionTracker(storage_path=path)
        tracker.record_outcome(
            decision_id="d1",
            decision_type="SUPERVISOR_REVIEW",
            was_correct=True,
            confidence=0.88,
            outcome="ok",
        )

        # Re-load from disk and verify the confidence survived
        # serialisation/deserialisation.
        fresh = DecisionTracker(storage_path=path)
        loaded = fresh.load()
        assert len(loaded) == 1
        assert loaded[0].confidence == 0.88
        assert loaded[0].was_correct is True
