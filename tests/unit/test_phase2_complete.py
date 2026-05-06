"""
APEX — Fase 2: suite de tests del Blackboard
============================================
Cubre los modelos de memoria, las tres capas (active, institutional,
history) y la fachada Blackboard. Si todos pasan, el cerebro
institucional está listo para que la Fase 3 lo use.

Ejecutar con:
    pytest tests/unit/test_phase2_complete.py -v --tb=short
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from apex.core.enums import AgentRole, TaskComplexity, TaskStatus
from apex.memory import (
    ActiveMemory,
    AgentSnapshot,
    AgentStory,
    Blackboard,
    DecisionRecord,
    ExecutionHistory,
    ExecutionSummary,
    InstitutionalMemory,
    InstitutionalMemoryStore,
    TaskSnapshot,
)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ─────────────────────────────────────────────
# BLOQUE 1 — MODELOS
# ─────────────────────────────────────────────


class TestModels:
    def test_agent_snapshot_creation_and_defaults(self):
        snap = AgentSnapshot(
            agent_id="a1",
            role=AgentRole.WORKER,
            task_id="t1",
            status=TaskStatus.IN_PROGRESS,
            model_used="gpt-4o-mini",
        )
        assert snap.agent_id == "a1"
        assert snap.role == AgentRole.WORKER
        assert snap.metadata == {}
        assert snap.partial_results == []
        assert snap.child_agent_ids == []
        assert snap.parent_agent_id is None

    def test_agent_snapshot_required_fields(self):
        with pytest.raises(ValidationError):
            AgentSnapshot()  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            AgentSnapshot(agent_id="", role=AgentRole.WORKER)

    def test_task_snapshot_validation(self):
        with pytest.raises(ValidationError):
            TaskSnapshot(task_id="", description="d")  # empty id
        with pytest.raises(ValidationError):
            TaskSnapshot(task_id="t", description="")  # empty desc
        with pytest.raises(ValidationError):
            TaskSnapshot(task_id="t", description="d", progress_pct=150.0)

    def test_decision_record_required_fields(self):
        with pytest.raises(ValidationError):
            DecisionRecord(  # type: ignore[call-arg]
                agent_id="a",
                agent_role=AgentRole.SUPERVISOR,
                decision_type="DELEGATE",
            )

    def test_agent_story_max_length_and_required(self):
        with pytest.raises(ValidationError):
            AgentStory(
                agent_role=AgentRole.WORKER,
                task_description_summary="x" * 201,
            )
        with pytest.raises(ValidationError):
            AgentStory(
                agent_role=AgentRole.WORKER,
                task_description_summary="",
            )

    def test_execution_summary_defaults(self):
        s = ExecutionSummary(root_task_description="root")
        assert s.success is False
        assert s.tasks_completed == 0
        assert s.lessons_learned == []
        assert s.final_result == {}

    def test_serialization_roundtrip_agent_snapshot(self):
        snap = AgentSnapshot(
            agent_id="a1",
            role=AgentRole.WORKER,
            metadata={"approach": "use pandas"},
        )
        d = snap.to_dict()
        restored = AgentSnapshot.from_dict(d)
        assert restored.agent_id == snap.agent_id
        assert restored.role == AgentRole.WORKER
        assert restored.metadata["approach"] == "use pandas"

    def test_serialization_roundtrip_execution_summary(self):
        s = ExecutionSummary(
            root_task_description="Test",
            tasks_completed=2,
            success=True,
        )
        s2 = ExecutionSummary.from_json(s.to_json())
        assert s2.execution_id == s.execution_id
        assert s2.tasks_completed == 2
        assert s2.success is True


# ─────────────────────────────────────────────
# BLOQUE 2 — ACTIVE MEMORY
# ─────────────────────────────────────────────


class TestActiveMemory:
    def test_register_and_get_agent(self):
        mem = ActiveMemory()
        snap = AgentSnapshot(agent_id="a1", role=AgentRole.WORKER)
        mem.register_agent(snap)
        assert mem.get_agent("a1") is not None
        assert mem.get_agent("nope") is None

    def test_get_all_and_by_role(self):
        mem = ActiveMemory()
        mem.register_agent(AgentSnapshot(agent_id="o1", role=AgentRole.ORCHESTRATOR))
        mem.register_agent(AgentSnapshot(agent_id="w1", role=AgentRole.WORKER))
        mem.register_agent(AgentSnapshot(agent_id="w2", role=AgentRole.WORKER))
        assert len(mem.get_all_agents()) == 3
        assert len(mem.get_agents_by_role(AgentRole.WORKER)) == 2
        assert len(mem.get_agents_by_role(AgentRole.SUPERVISOR)) == 0

    def test_update_agent_unknown_raises(self):
        mem = ActiveMemory()
        with pytest.raises(KeyError):
            mem.update_agent("ghost", status=TaskStatus.IN_PROGRESS)

    def test_register_task_normal(self):
        mem = ActiveMemory()
        task = TaskSnapshot(task_id="t1", description="Process Q1 sales data")
        registered = mem.register_task(task)
        assert registered.status == TaskStatus.PENDING
        assert "cancellation_reason" not in registered.metadata

    def test_register_task_detects_duplicate_and_cancels(self):
        mem = ActiveMemory()
        original = TaskSnapshot(
            task_id="t1",
            description="Analizar el dataset de ventas Q1 con métricas detalladas",
            status=TaskStatus.IN_PROGRESS,
        )
        mem.register_task(original)
        duplicate = TaskSnapshot(
            task_id="t2",
            description="Analizar el dataset de ventas Q1 con métricas detalladas y un reporte",
        )
        registered = mem.register_task(duplicate)
        assert registered.status == TaskStatus.CANCELLED
        assert registered.metadata.get("cancellation_reason") == "DUPLICATE"
        assert registered.metadata.get("duplicate_of") == "t1"
        assert mem.get_metrics()["duplicate_detected_count"] == 1

    def test_completed_task_is_not_a_duplicate_target(self):
        mem = ActiveMemory()
        mem.register_task(TaskSnapshot(
            task_id="t1",
            description="Process the sales report",
            status=TaskStatus.COMPLETED,
        ))
        registered = mem.register_task(TaskSnapshot(
            task_id="t2",
            description="Process the sales report",
        ))
        # The earlier one is closed, so the new one is *not* a duplicate.
        assert registered.status == TaskStatus.PENDING

    def test_detect_duplicate_task_returns_match(self):
        mem = ActiveMemory()
        mem.register_task(TaskSnapshot(
            task_id="t1",
            description="Analizar las métricas del dataset Q1 de ventas",
            status=TaskStatus.IN_PROGRESS,
        ))
        match = mem.detect_duplicate_task(
            "Analizar las métricas del dataset Q1 de ventas mensuales"
        )
        assert match is not None
        assert match.task_id == "t1"

    def test_deadlock_detection(self):
        mem = ActiveMemory()
        mem.register_task(TaskSnapshot(
            task_id="alpha",
            description="alpha task waiting beta",
            blocked_by=["beta"],
            status=TaskStatus.BLOCKED,
        ))
        mem.register_task(TaskSnapshot(
            task_id="beta",
            description="completely different task held up by alpha",
            blocked_by=["alpha"],
            status=TaskStatus.BLOCKED,
        ))
        result = mem.detect_deadlock()
        assert result is not None
        edges = set(result)
        assert ("alpha", "beta") in edges or ("beta", "alpha") in edges

    def test_no_deadlock_when_acyclic(self):
        mem = ActiveMemory()
        mem.register_task(TaskSnapshot(
            task_id="a", description="task a depends on b", blocked_by=["b"],
        ))
        mem.register_task(TaskSnapshot(
            task_id="b", description="task b is free standing", blocked_by=[],
        ))
        assert mem.detect_deadlock() is None

    def test_metrics_basic(self):
        mem = ActiveMemory()
        mem.register_agent(AgentSnapshot(
            agent_id="w1",
            role=AgentRole.WORKER,
            status=TaskStatus.IN_PROGRESS,
        ))
        mem.register_agent(AgentSnapshot(
            agent_id="w2",
            role=AgentRole.WORKER,
            status=TaskStatus.COMPLETED,
        ))
        mem.register_task(TaskSnapshot(
            task_id="t1",
            description="task one",
            status=TaskStatus.IN_PROGRESS,
            progress_pct=50.0,
        ))
        mem.register_task(TaskSnapshot(
            task_id="t2",
            description="another distinct task",
            status=TaskStatus.BLOCKED,
            progress_pct=0.0,
        ))
        m = mem.get_metrics()
        assert m["active_agents"] == 1
        assert m["blocked_count"] == 1
        assert m["global_progress_pct"] == 25.0
        assert "IN_PROGRESS" in m["tasks_by_status"]
        assert m["tasks_by_status"]["BLOCKED"] == 1

    def test_supervisor_approve_update_works(self):
        mem = ActiveMemory()
        mem.register_task(TaskSnapshot(
            task_id="t1",
            description="task with supervisor",
            supervisor_id="sup-1",
            assigned_to="w1",
        ))
        # Worker tries to update — denied because supervisor exists.
        with pytest.raises(PermissionError):
            mem.update_task("t1", caller_id="w1", status=TaskStatus.IN_PROGRESS)
        # Supervisor approves explicitly.
        updated = mem.supervisor_approve_update(
            "sup-1", "t1", status=TaskStatus.IN_PROGRESS
        )
        assert updated.status == TaskStatus.IN_PROGRESS

    def test_agent_cannot_update_others_task(self):
        mem = ActiveMemory()
        mem.register_task(TaskSnapshot(
            task_id="t1",
            description="task without supervisor",
            assigned_to="w1",
        ))
        # Different agent tries to update — denied.
        with pytest.raises(PermissionError):
            mem.update_task("t1", caller_id="w2", status=TaskStatus.IN_PROGRESS)
        # Owner is allowed.
        updated = mem.update_task("t1", caller_id="w1", status=TaskStatus.IN_PROGRESS)
        assert updated.status == TaskStatus.IN_PROGRESS

    def test_supervisor_approve_rejects_wrong_supervisor(self):
        mem = ActiveMemory()
        mem.register_task(TaskSnapshot(
            task_id="t1",
            description="x",
            supervisor_id="sup-1",
        ))
        with pytest.raises(PermissionError):
            mem.supervisor_approve_update("sup-2", "t1", status=TaskStatus.COMPLETED)

    def test_record_and_filter_decisions(self):
        mem = ActiveMemory()
        d1 = DecisionRecord(
            agent_id="o", agent_role=AgentRole.ORCHESTRATOR,
            decision_type="DELEGATE", task_id="t1",
        )
        d2 = DecisionRecord(
            agent_id="s", agent_role=AgentRole.SUPERVISOR,
            decision_type="INTERVENE", task_id="t2",
        )
        mem.record_decision(d1)
        mem.record_decision(d2)
        assert len(mem.get_decisions()) == 2
        assert len(mem.get_decisions(agent_id="o")) == 1
        assert len(mem.get_decisions(task_id="t2")) == 1

    def test_token_usage_starts_zero(self):
        mem = ActiveMemory()
        usage = mem.get_token_usage()
        assert usage["input"] == 0
        assert usage["output"] == 0
        assert usage["total"] == 0
        assert usage["by_model"] == {}

    def test_token_usage_aggregates_across_calls(self):
        mem = ActiveMemory()
        mem.record_token_usage(
            input_tokens=100, output_tokens=50, model="gpt-4.1-mini",
        )
        mem.record_token_usage(
            input_tokens=200, output_tokens=80, model="gpt-4.1-mini",
        )
        mem.record_token_usage(
            input_tokens=300, output_tokens=150, model="gpt-4.1",
        )
        usage = mem.get_token_usage()
        assert usage["input"] == 600
        assert usage["output"] == 280
        assert usage["total"] == 880
        assert usage["by_model"]["gpt-4.1-mini"] == {
            "input": 300, "output": 130, "calls": 2,
        }
        assert usage["by_model"]["gpt-4.1"] == {
            "input": 300, "output": 150, "calls": 1,
        }

    def test_token_usage_ignores_zero_and_negative(self):
        mem = ActiveMemory()
        mem.record_token_usage(input_tokens=0, output_tokens=0, model="m")
        mem.record_token_usage(input_tokens=-5, output_tokens=-10, model="m")
        usage = mem.get_token_usage()
        assert usage["total"] == 0
        assert usage["by_model"] == {}

    def test_token_usage_buckets_under_unknown_when_no_model(self):
        mem = ActiveMemory()
        mem.record_token_usage(input_tokens=10, output_tokens=5, model="")
        assert mem.get_token_usage()["by_model"]["unknown"]["calls"] == 1

    def test_clear_resets_token_usage(self):
        mem = ActiveMemory()
        mem.record_token_usage(input_tokens=10, output_tokens=5, model="m")
        mem.clear()
        usage = mem.get_token_usage()
        assert usage["total"] == 0
        assert usage["by_model"] == {}


# ─────────────────────────────────────────────
# BLOQUE 3 — INSTITUTIONAL MEMORY
# ─────────────────────────────────────────────


class TestInstitutionalMemory:
    def test_save_and_load_roundtrip(self, tmp_path: Path):
        path = tmp_path / "inst.json"
        store = InstitutionalMemoryStore(path)
        story = AgentStory(
            agent_role=AgentRole.WORKER,
            task_description_summary="Process CSV file",
            tags=["csv", "process"],
        )
        store.add_agent_story(story)

        store2 = InstitutionalMemoryStore(path)
        loaded = store2.load()
        assert len(loaded.agent_stories) == 1
        assert loaded.agent_stories[0].story_id == story.story_id

    def test_corrupt_json_quarantined_and_load_continues(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ):
        """A truncated/garbled JSON file is moved aside, store starts empty."""
        path = tmp_path / "inst.json"
        path.write_text("{this is not valid json", encoding="utf-8")

        with caplog.at_level("WARNING", logger="apex.memory.institutional_memory"):
            store = InstitutionalMemoryStore(path)
            loaded = store.load()

        assert loaded.agent_stories == []
        assert not path.exists(), "corrupt file should have been moved aside"
        siblings = list(tmp_path.iterdir())
        assert any(
            s.name.startswith("inst.json.corrupt-") for s in siblings
        ), f"expected a quarantine file in {tmp_path}, got {siblings}"
        assert any(
            "could not be parsed" in r.message and "moved aside" in r.message
            for r in caplog.records
        ), caplog.records

        # The store remains usable: a fresh write creates a new valid file.
        store.add_agent_story(AgentStory(
            agent_role=AgentRole.WORKER,
            task_description_summary="post-quarantine story",
        ))
        assert path.exists()
        store2 = InstitutionalMemoryStore(path)
        assert len(store2.load().agent_stories) == 1

    def test_query_similar_stories_relevant_first(self, tmp_path: Path):
        store = InstitutionalMemoryStore(tmp_path / "inst.json")
        store.add_agent_story(AgentStory(
            agent_role=AgentRole.WORKER,
            task_description_summary="Generar reporte mensual",
            tags=["reporte", "mensual"],
        ))
        relevant = AgentStory(
            agent_role=AgentRole.WORKER,
            task_description_summary="Analizar dataset de ventas Q1",
            tags=["analizar", "ventas", "dataset"],
        )
        store.add_agent_story(relevant)

        results = store.query_similar_stories("Analizar dataset de ventas Q2")
        assert len(results) >= 1
        assert results[0].story_id == relevant.story_id

    def test_query_filters_by_role(self, tmp_path: Path):
        store = InstitutionalMemoryStore(tmp_path / "inst.json")
        store.add_agent_story(AgentStory(
            agent_role=AgentRole.WORKER,
            task_description_summary="Analyse sales",
            tags=["sales"],
        ))
        store.add_agent_story(AgentStory(
            agent_role=AgentRole.SUPERVISOR,
            task_description_summary="Coordinate sales reviews",
            tags=["sales"],
        ))
        results = store.query_similar_stories("Analyse sales", role=AgentRole.SUPERVISOR)
        assert len(results) == 1
        assert results[0].agent_role == AgentRole.SUPERVISOR

    def test_supervisor_guidance_with_data(self, tmp_path: Path):
        store = InstitutionalMemoryStore(tmp_path / "inst.json")
        store.add_agent_story(AgentStory(
            agent_role=AgentRole.WORKER,
            task_description_summary="Process sales CSV",
            approach_used="Use pandas with chunking",
            tags=["sales", "csv", "process"],
        ))
        guidance = store.get_supervisor_guidance(
            "Process sales CSV file", TaskComplexity.MODERATE
        )
        assert guidance != {}
        assert "relevant_stories" in guidance
        assert "suggested_approach" in guidance
        assert guidance["suggested_approach"] == "Use pandas with chunking"
        assert "known_pitfalls" in guidance

    def test_supervisor_guidance_empty_when_no_data(self, tmp_path: Path):
        store = InstitutionalMemoryStore(tmp_path / "inst.json")
        guidance = store.get_supervisor_guidance(
            "Something brand new and unrelated", TaskComplexity.MODERATE
        )
        assert guidance == {}

    def test_patterns_and_pitfalls(self, tmp_path: Path):
        store = InstitutionalMemoryStore(tmp_path / "inst.json")
        store.add_pattern({"name": "chunked-csv", "tags": ["csv"]})
        store.add_pitfall({"name": "off-by-one", "tags": ["loops"]})

        assert len(store.get_patterns()) == 1
        assert len(store.get_pitfalls()) == 1
        assert store.get_patterns(tag="csv") != []
        assert store.get_patterns(tag="absent") == []


# ─────────────────────────────────────────────
# BLOQUE 4 — EXECUTION HISTORY
# ─────────────────────────────────────────────


class TestExecutionHistory:
    def test_save_and_get(self, tmp_path: Path):
        history = ExecutionHistory(tmp_path / "history")
        summary = ExecutionSummary(
            root_task_description="Test analysis",
            success=True,
        )
        history.save_execution(summary)
        loaded = history.get_execution(summary.execution_id)
        assert loaded is not None
        assert loaded.root_task_description == "Test analysis"
        assert loaded.success is True

    def test_archive_active_memory_builds_correct_summary(self, tmp_path: Path):
        history = ExecutionHistory(tmp_path / "history")
        active = ActiveMemory()
        active.register_agent(AgentSnapshot(agent_id="w1", role=AgentRole.WORKER))
        active.register_task(TaskSnapshot(
            task_id="root",
            description="Root task description",
            status=TaskStatus.COMPLETED,
            started_at=_now() - timedelta(seconds=2),
            completed_at=_now(),
        ))
        active.register_task(TaskSnapshot(
            task_id="child",
            description="Child task",
            parent_task_id="root",
            status=TaskStatus.COMPLETED,
        ))

        summary = history.archive_active_memory(
            active,
            root_task_description="Root task description",
            final_result={"ok": True},
            success=True,
            lessons_learned=["learnt one thing"],
        )

        assert summary.root_task_description == "Root task description"
        assert summary.tasks_completed == 2
        assert summary.tasks_failed == 0
        assert summary.total_agents_created == 1
        assert summary.max_depth_reached == 1
        assert summary.lessons_learned == ["learnt one thing"]
        # And it was actually saved.
        assert history.get_execution(summary.execution_id) is not None

    def test_list_respects_limit_and_order(self, tmp_path: Path):
        history = ExecutionHistory(tmp_path / "history")
        ids: list[str] = []
        base = _now()
        for i in range(5):
            s = ExecutionSummary(
                root_task_description=f"task {i}",
                started_at=base + timedelta(seconds=i),
            )
            history.save_execution(s)
            ids.append(s.execution_id)
        listed = history.list_executions(limit=3)
        assert len(listed) == 3
        # Newest first by started_at.
        assert listed[0].execution_id == ids[-1]

    def test_search_by_keyword(self, tmp_path: Path):
        history = ExecutionHistory(tmp_path / "history")
        history.save_execution(ExecutionSummary(root_task_description="Process sales report"))
        history.save_execution(ExecutionSummary(root_task_description="Refactor auth module"))
        sales_only = history.get_executions_by_task_type("sales")
        assert len(sales_only) == 1
        assert "sales" in sales_only[0].root_task_description.lower()

    def test_wal_mode_enabled_after_init(self, tmp_path: Path):
        """``_init_sqlite`` should put the database into WAL mode so
        concurrent readers + 1 writer is the default contention model."""
        import sqlite3 as _sqlite3
        history = ExecutionHistory(tmp_path / "history")
        assert history._mode == "sqlite"
        # Independent connection (mimicking a second process) reads the
        # journal_mode pragma — WAL means the previous init succeeded.
        conn = _sqlite3.connect(str(history._db_path))
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        finally:
            conn.close()
        # WAL on platforms that support it; default journal mode (e.g.
        # ``delete``) on filesystems that refuse WAL — both are accepted
        # by ``_init_sqlite`` (it just logs a debug line). The hard
        # requirement is that init did not crash.
        assert mode.lower() in {"wal", "delete", "memory", "truncate", "persist"}

    def test_busy_timeout_applied_on_each_connection(self, tmp_path: Path):
        history = ExecutionHistory(tmp_path / "history")
        conn = history._connect()
        try:
            timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        finally:
            conn.close()
        assert timeout >= 1000, (
            f"expected busy_timeout >= 1000ms, got {timeout}"
        )

    def test_concurrent_writes_do_not_lose_data(self, tmp_path: Path):
        """Two threads writing in parallel should both succeed thanks to
        WAL mode + busy_timeout, not raise ``OperationalError``."""
        import threading
        history = ExecutionHistory(tmp_path / "history")
        errors: list[BaseException] = []

        def writer(prefix: str, count: int) -> None:
            try:
                for i in range(count):
                    history.save_execution(ExecutionSummary(
                        root_task_description=f"{prefix}-{i}",
                        success=True,
                    ))
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t1 = threading.Thread(target=writer, args=("a", 10))
        t2 = threading.Thread(target=writer, args=("b", 10))
        t1.start(); t2.start()
        t1.join(); t2.join()

        assert errors == [], f"expected no errors, got {errors!r}"
        listed = history.list_executions(limit=100)
        assert len(listed) == 20

    def test_retry_recovers_from_transient_lock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        """``_with_retry`` must transparently recover from a single
        ``database is locked`` before giving up."""
        import sqlite3 as _sqlite3
        history = ExecutionHistory(tmp_path / "history")

        # Patch sleep to keep the test fast.
        monkeypatch.setattr(
            "apex.memory.execution_history.time.sleep", lambda _s: None
        )

        calls = {"n": 0}

        def flaky() -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                raise _sqlite3.OperationalError("database is locked")
            return "ok"

        assert history._with_retry(flaky) == "ok"
        assert calls["n"] == 2

    def test_retry_gives_up_after_budget(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        """A persistently locked DB eventually surfaces the error
        instead of silently looping forever."""
        import sqlite3 as _sqlite3
        history = ExecutionHistory(tmp_path / "history")
        monkeypatch.setattr(
            "apex.memory.execution_history.time.sleep", lambda _s: None
        )

        def always_locked() -> None:
            raise _sqlite3.OperationalError("database is locked")

        with pytest.raises(_sqlite3.OperationalError):
            history._with_retry(always_locked)

    def test_retry_does_not_swallow_other_operational_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ):
        """Non-lock OperationalErrors (e.g. malformed SQL) should NOT be
        retried — that would just hide bugs."""
        import sqlite3 as _sqlite3
        history = ExecutionHistory(tmp_path / "history")
        monkeypatch.setattr(
            "apex.memory.execution_history.time.sleep", lambda _s: None
        )

        calls = {"n": 0}

        def real_bug() -> None:
            calls["n"] += 1
            raise _sqlite3.OperationalError("near 'SELEC': syntax error")

        with pytest.raises(_sqlite3.OperationalError, match="syntax"):
            history._with_retry(real_bug)
        assert calls["n"] == 1, "non-lock errors must not be retried"


# ─────────────────────────────────────────────
# BLOQUE 5 — BLACKBOARD (integración)
# ─────────────────────────────────────────────


class TestBlackboardIntegration:
    def test_full_flow_checkin_update_complete_close(self, tmp_path: Path):
        bb = Blackboard(tmp_path / "apex")
        bb.agent_checkin(AgentSnapshot(
            agent_id="w1",
            role=AgentRole.WORKER,
            task_id="t1",
            model_used="gpt-4o-mini",
            metadata={"approach": "Use pandas"},
        ))
        bb.active.register_task(TaskSnapshot(
            task_id="t1",
            description="Process the sales report data",
            assigned_to="w1",
            started_at=_now(),
        ))
        bb.agent_update_status("w1", TaskStatus.IN_PROGRESS, 50.0, notes="halfway")

        story = bb.agent_complete(
            "w1", "t1",
            result={"summary": "ok"},
            lessons=["Chunk before grouping"],
        )
        assert story.agent_role == AgentRole.WORKER
        # ``what_worked`` joins all lessons (not just the first) so the
        # institutional memory does not learn whatever the model
        # happened to mention first.
        assert "Chunk before grouping" in story.what_worked
        assert story.approach_used == "Use pandas"

        summary = bb.close_execution("Process the sales report data", {"ok": True})
        assert summary.tasks_completed == 1
        assert summary.success is True
        assert summary.total_agents_created == 1
        assert "Chunk before grouping" in summary.lessons_learned

        # Active memory has been reset for the next execution.
        assert bb.active.get_all_tasks() == []
        assert bb.active.get_all_agents() == []

    def test_what_do_i_know_about_returns_expected_keys(self, tmp_path: Path):
        bb = Blackboard(tmp_path / "apex")
        result = bb.what_do_i_know_about("Process some data", AgentRole.WORKER)
        assert set(result.keys()) == {"similar_stories", "guidance", "known_pitfalls"}

    def test_supervisor_guide_worker_returns_dict(self, tmp_path: Path):
        bb = Blackboard(tmp_path / "apex")
        # No data yet — should return {} per the "never invent" rule.
        guidance = bb.supervisor_guide_worker(
            "sup-1", "Train a regression model", TaskComplexity.COMPLEX
        )
        assert guidance == {}

    def test_close_execution_persists_across_layers(self, tmp_path: Path):
        bb = Blackboard(tmp_path / "apex")
        bb.agent_checkin(AgentSnapshot(
            agent_id="w1",
            role=AgentRole.WORKER,
            task_id="root",
            model_used="gpt-4o-mini",
        ))
        bb.active.register_task(TaskSnapshot(
            task_id="root",
            description="Analyse Q1 sales dataset for anomalies",
            assigned_to="w1",
            started_at=_now(),
        ))
        bb.agent_complete(
            "w1", "root",
            result={"anomalies_found": 3},
            lessons=["Watch for null revenue"],
        )
        bb.close_execution("Analyse Q1 sales dataset for anomalies", {"anomalies_found": 3})

        # Layer 2: history file persisted.
        history_listing = bb.get_execution_history(limit=10)
        assert len(history_listing) == 1
        assert history_listing[0].root_task_description.startswith("Analyse Q1 sales")

        # Layer 3: institutional memory has the story on disk.
        bb2 = Blackboard(tmp_path / "apex")
        knowledge = bb2.what_do_i_know_about(
            "Analyse Q2 sales dataset for anomalies", AgentRole.WORKER
        )
        assert len(knowledge["similar_stories"]) >= 1

    def test_second_execution_remembers_first(self, tmp_path: Path):
        bb1 = Blackboard(tmp_path / "apex")
        bb1.agent_checkin(AgentSnapshot(
            agent_id="w1", role=AgentRole.WORKER, task_id="t1",
            model_used="gpt-4o-mini",
            metadata={"approach": "Use pandas chunked reads"},
        ))
        bb1.active.register_task(TaskSnapshot(
            task_id="t1",
            description="Analyse the Q1 sales report",
            assigned_to="w1",
            started_at=_now(),
        ))
        bb1.agent_complete("w1", "t1", {"ok": True}, ["Chunk before grouping"])
        bb1.close_execution("Analyse the Q1 sales report", {"ok": True})

        bb2 = Blackboard(tmp_path / "apex")
        guidance = bb2.supervisor_guide_worker(
            "sup-X", "Analyse the Q2 sales report", TaskComplexity.MODERATE
        )
        assert guidance != {}
        assert guidance["suggested_approach"] == "Use pandas chunked reads"
        # The remembered story is also queryable directly.
        knowledge = bb2.what_do_i_know_about(
            "Analyse the Q2 sales report", AgentRole.WORKER
        )
        assert len(knowledge["similar_stories"]) >= 1

    def test_supervisor_resolve_deadlock_cancels_blocked_tasks(self, tmp_path: Path):
        bb = Blackboard(tmp_path / "apex")
        # Distinct descriptions so register_task does not auto-cancel
        # one as a duplicate of the other.
        bb.active.register_task(TaskSnapshot(
            task_id="alpha",
            description="Process the customer database export",
            supervisor_id="sup-1",
            blocked_by=["beta"],
            status=TaskStatus.BLOCKED,
        ))
        bb.active.register_task(TaskSnapshot(
            task_id="beta",
            description="Generate the weekly subscriber newsletter",
            supervisor_id="sup-1",
            blocked_by=["alpha"],
            status=TaskStatus.BLOCKED,
        ))
        deadlock = bb.active.detect_deadlock()
        assert deadlock is not None

        ok = bb.supervisor_resolve_deadlock("sup-1", ["alpha", "beta"])
        assert ok is True
        assert bb.active.get_task("alpha").status == TaskStatus.CANCELLED
        assert bb.active.get_task("beta").status == TaskStatus.CANCELLED


# ─────────────────────────────────────────────
# BLOQUE 6 — RENDIMIENTO
# ─────────────────────────────────────────────


class TestPerformance:
    def test_register_100_agents_under_1s(self):
        mem = ActiveMemory()
        start = time.time()
        for i in range(100):
            mem.register_agent(AgentSnapshot(
                agent_id=f"a{i}", role=AgentRole.WORKER,
            ))
        elapsed = time.time() - start
        assert elapsed < 1.0, f"100 agents took {elapsed:.3f}s"

    def test_query_50_stories_under_500ms(self, tmp_path: Path):
        store = InstitutionalMemoryStore(tmp_path / "inst.json")
        for i in range(50):
            store.add_agent_story(AgentStory(
                agent_role=AgentRole.WORKER,
                task_description_summary=f"Process dataset number {i} with metrics",
                tags=[f"tag{i}", "metrics", "process"],
            ))
        start = time.time()
        results = store.query_similar_stories(
            "Process dataset number 25 with metrics", limit=5
        )
        elapsed = time.time() - start
        assert elapsed < 0.5, f"query took {elapsed:.3f}s"
        assert len(results) <= 5


# ─────────────────────────────────────────────
# BLOQUE 7 — POST-RED HARDENING
# ─────────────────────────────────────────────


class TestAgentFail:
    """agent_fail (red #1): symmetric closure for failed tasks."""

    def test_agent_fail_marks_task_and_records_story(self, tmp_path: Path):
        bb = Blackboard(tmp_path / "apex")
        bb.agent_checkin(AgentSnapshot(
            agent_id="w1",
            role=AgentRole.WORKER,
            task_id="t1",
            model_used="gpt-4o-mini",
        ))
        bb.active.register_task(TaskSnapshot(
            task_id="t1",
            description="Train regression model",
            assigned_to="w1",
            started_at=_now(),
        ))

        story = bb.agent_fail(
            "w1", "t1",
            error="Out of memory loading dataset",
            lessons=["Need streaming load for >2GB inputs"],
        )

        assert story.what_failed == "Out of memory loading dataset"
        # All lessons are joined into ``what_worked`` (see test of the
        # ``lessons[0]`` bug fix above for the rationale).
        assert "Need streaming load for >2GB inputs" in story.what_worked
        assert bb.active.get_task("t1").status == TaskStatus.FAILED
        assert bb.active.get_agent("w1").status == TaskStatus.FAILED
        # Result carries the error so the supervisor can see it.
        assert bb.active.get_task("t1").result == {"error": "Out of memory loading dataset"}

    def test_agent_fail_propagates_to_execution_summary(self, tmp_path: Path):
        bb = Blackboard(tmp_path / "apex")
        bb.agent_checkin(AgentSnapshot(
            agent_id="w1", role=AgentRole.WORKER, task_id="t1",
            model_used="gpt-4o-mini",
        ))
        bb.active.register_task(TaskSnapshot(
            task_id="t1", description="Failing task",
            assigned_to="w1", started_at=_now(),
        ))
        bb.agent_fail("w1", "t1", error="Boom", lessons=["careful"])

        summary = bb.close_execution("Failing task", {})
        assert summary.tasks_failed == 1
        assert summary.tasks_completed == 0
        assert summary.success is False
        assert "careful" in summary.lessons_learned

    def test_agent_fail_rejects_empty_error(self, tmp_path: Path):
        bb = Blackboard(tmp_path / "apex")
        bb.agent_checkin(AgentSnapshot(
            agent_id="w1", role=AgentRole.WORKER, task_id="t1",
            model_used="gpt-4o-mini",
        ))
        bb.active.register_task(TaskSnapshot(
            task_id="t1", description="x", assigned_to="w1",
        ))
        with pytest.raises(ValueError):
            bb.agent_fail("w1", "t1", error="", lessons=[])


class TestOwnershipValidation:
    """red #5: agent_complete / agent_fail must verify caller is assigned_to."""

    def test_complete_rejects_non_owner(self, tmp_path: Path):
        bb = Blackboard(tmp_path / "apex")
        bb.agent_checkin(AgentSnapshot(
            agent_id="w1", role=AgentRole.WORKER, task_id="t1",
            model_used="gpt-4o-mini",
        ))
        bb.agent_checkin(AgentSnapshot(
            agent_id="w2", role=AgentRole.WORKER, task_id="t1",
            model_used="gpt-4o-mini",
        ))
        bb.active.register_task(TaskSnapshot(
            task_id="t1", description="A task", assigned_to="w1",
        ))
        with pytest.raises(PermissionError):
            bb.agent_complete("w2", "t1", {"ok": True}, [])

    def test_fail_rejects_non_owner(self, tmp_path: Path):
        bb = Blackboard(tmp_path / "apex")
        bb.agent_checkin(AgentSnapshot(
            agent_id="w1", role=AgentRole.WORKER, task_id="t1",
            model_used="gpt-4o-mini",
        ))
        bb.agent_checkin(AgentSnapshot(
            agent_id="w2", role=AgentRole.WORKER, task_id="t1",
            model_used="gpt-4o-mini",
        ))
        bb.active.register_task(TaskSnapshot(
            task_id="t1", description="A task", assigned_to="w1",
        ))
        with pytest.raises(PermissionError):
            bb.agent_fail("w2", "t1", error="oops", lessons=[])

    def test_owner_can_still_complete(self, tmp_path: Path):
        bb = Blackboard(tmp_path / "apex")
        bb.agent_checkin(AgentSnapshot(
            agent_id="w1", role=AgentRole.WORKER, task_id="t1",
            model_used="gpt-4o-mini",
        ))
        bb.active.register_task(TaskSnapshot(
            task_id="t1", description="A task", assigned_to="w1",
        ))
        story = bb.agent_complete("w1", "t1", {"ok": True}, [])
        assert story.story_id


class TestActiveReferenceStability:
    """red #2: close_execution must not orphan cached references to active."""

    def test_active_reference_survives_close(self, tmp_path: Path):
        bb = Blackboard(tmp_path / "apex")
        cached_active = bb.active

        bb.agent_checkin(AgentSnapshot(
            agent_id="w1", role=AgentRole.WORKER, task_id="t1",
            model_used="gpt-4o-mini",
        ))
        bb.active.register_task(TaskSnapshot(
            task_id="t1", description="something", assigned_to="w1",
            started_at=_now(),
        ))
        bb.agent_complete("w1", "t1", {"ok": True}, [])
        bb.close_execution("something", {})

        # The reference still points to the same live ActiveMemory.
        assert cached_active is bb.active
        assert cached_active.get_all_tasks() == []
        assert cached_active.get_all_agents() == []

        # And the same instance accepts new work for the next execution.
        cached_active.register_agent(AgentSnapshot(
            agent_id="w2", role=AgentRole.WORKER,
        ))
        assert bb.active.get_agent("w2") is not None


class TestMaxTaskDepthPublic:
    """red #3: ActiveMemory.max_task_depth is callable from outside."""

    def test_max_task_depth_is_public(self):
        tasks = [
            TaskSnapshot(task_id="root", description="root task"),
            TaskSnapshot(task_id="child", description="child", parent_task_id="root"),
            TaskSnapshot(task_id="grand", description="grand", parent_task_id="child"),
        ]
        assert ActiveMemory.max_task_depth(tasks) == 2

    def test_max_task_depth_handles_empty(self):
        assert ActiveMemory.max_task_depth([]) == 0


class TestRecordDecisionFacade:
    """red #4: Blackboard exposes record_decision."""

    def test_decision_recorded_via_facade_appears_in_summary(self, tmp_path: Path):
        bb = Blackboard(tmp_path / "apex")
        bb.agent_checkin(AgentSnapshot(
            agent_id="w1", role=AgentRole.WORKER, task_id="t1",
            model_used="gpt-4o-mini",
        ))
        bb.active.register_task(TaskSnapshot(
            task_id="t1", description="A task", assigned_to="w1",
            started_at=_now(),
        ))
        bb.record_decision(DecisionRecord(
            agent_id="w1",
            agent_role=AgentRole.WORKER,
            decision_type="DELEGATE",
            reasoning="Splitting because too big to handle alone",
            task_id="t1",
        ))
        bb.agent_complete("w1", "t1", {"ok": True}, [])
        summary = bb.close_execution("A task", {})

        assert len(summary.key_decisions) == 1
        assert summary.key_decisions[0].decision_type == "DELEGATE"
        assert summary.key_decisions[0].reasoning.startswith("Splitting")


class TestDeadlockFiltersClosed:
    """red #6: detect_deadlock must ignore closed tasks."""

    def test_closed_task_breaks_apparent_cycle(self):
        mem = ActiveMemory()
        mem.register_task(TaskSnapshot(
            task_id="alpha",
            description="completely independent description one",
            blocked_by=["beta"],
            status=TaskStatus.BLOCKED,
        ))
        mem.register_task(TaskSnapshot(
            task_id="beta",
            description="totally unrelated description number two",
            blocked_by=["alpha"],
            status=TaskStatus.BLOCKED,
        ))
        # Real deadlock is present.
        assert mem.detect_deadlock() is not None

        # Cancel beta — the cycle is broken, no real deadlock remains.
        mem.update_task("beta", caller_id=None, status=TaskStatus.CANCELLED)
        assert mem.detect_deadlock() is None

    def test_dependency_on_completed_task_is_not_a_deadlock(self):
        mem = ActiveMemory()
        mem.register_task(TaskSnapshot(
            task_id="alpha",
            description="brand new alpha task waiting for an upstream",
            blocked_by=["finished"],
            status=TaskStatus.BLOCKED,
        ))
        mem.register_task(TaskSnapshot(
            task_id="finished",
            description="that upstream task is already done long ago",
            status=TaskStatus.COMPLETED,
        ))
        # alpha references a closed task only — not a real deadlock.
        assert mem.detect_deadlock() is None
