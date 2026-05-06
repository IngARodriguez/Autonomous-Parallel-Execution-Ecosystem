"""Layer 2 of the APEX blackboard — on-disk history of completed executions.

Each call to :meth:`ExecutionHistory.save_execution` writes one
:class:`ExecutionSummary` row. The default backend is SQLite; if the
``sqlite3`` module cannot be initialised (very rare on a normal Python
install but possible in stripped environments), the store falls back
to a plain ``.json`` file per execution under ``.apex/history/json/``.

The schema is intentionally small. The full :class:`ExecutionSummary`
is serialised as a JSON blob in ``summary_json``; the projected
columns (``root_task_description``, ``started_at``, ``success`` …)
exist only so we can index/sort/filter without parsing every row.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Optional, TypeVar

from apex.core.enums import TaskStatus
from apex.memory.active_memory import ActiveMemory
from apex.memory.models import ExecutionSummary

DEFAULT_HISTORY_DIR = Path(".apex/history")

# How long SQLite waits on a contended lock before raising
# ``OperationalError: database is locked``. With WAL mode + this
# timeout, two processes hitting the same DB reliably serialise
# instead of failing.
_SQLITE_BUSY_TIMEOUT_MS: int = 5000

# Retry budget for the rare case where ``busy_timeout`` is exceeded
# (e.g. during a long checkpoint with many concurrent writers).
_SQLITE_RETRY_ATTEMPTS: int = 3
_SQLITE_RETRY_BASE_BACKOFF_S: float = 0.1

# Stdlib logger to match the pattern used in
# :mod:`apex.engine.decision_tracker` and the message bus.
_logger = logging.getLogger(__name__)

_T = TypeVar("_T")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class ExecutionHistory:
    """Persistent archive of past executions.

    Methods are thread-safe via an internal ``RLock``; the SQLite
    connections are short-lived to avoid cross-thread sharing issues.
    """

    def __init__(self, storage_dir: Path | str = DEFAULT_HISTORY_DIR) -> None:
        self._dir = Path(storage_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._db_path = self._dir / "executions.db"
        self._json_dir = self._dir / "json"
        self._lock = RLock()
        self._mode = "sqlite"
        try:
            self._init_sqlite()
        except Exception:  # pragma: no cover — defensive fallback
            self._mode = "json"
            self._json_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Backend initialisation
    # ------------------------------------------------------------------
    def _init_sqlite(self) -> None:
        """Create the schema and switch the database into WAL mode.

        WAL is a per-database setting that persists across connections
        once enabled, so it is enough to do it once at init. WAL allows
        multiple concurrent readers and one writer, which is what we
        want when two ``run_apex`` processes share the same
        ``storage_path``. Combined with ``busy_timeout`` on every
        connection, the most common cross-process failure
        (``OperationalError: database is locked``) becomes a transient
        retry rather than a fatal error.
        """
        conn = self._connect()
        try:
            try:
                conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.OperationalError as exc:
                # Filesystems that do not support WAL (e.g. some
                # network mounts) fall back to the default journal
                # mode and we still benefit from busy_timeout.
                _logger.debug(
                    "ExecutionHistory: PRAGMA journal_mode=WAL refused (%s); "
                    "continuing with default journal mode",
                    exc,
                )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS executions (
                    execution_id TEXT PRIMARY KEY,
                    root_task_description TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    duration_seconds REAL DEFAULT 0,
                    success INTEGER DEFAULT 0,
                    summary_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_started_at "
                "ON executions(started_at DESC)"
            )
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Connection + retry helpers
    # ------------------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        """Return a fresh connection with ``busy_timeout`` applied.

        Using a short-lived connection per operation avoids cross-thread
        sharing issues (sqlite3 connections are not safe to share
        across threads by default). ``busy_timeout`` is applied per
        connection because the timeout is connection-scoped.
        """
        conn = sqlite3.connect(str(self._db_path))
        conn.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
        return conn

    @staticmethod
    def _with_retry(operation: Callable[[], _T]) -> _T:
        """Retry ``operation`` on transient ``OperationalError`` lock errors.

        ``busy_timeout`` already serialises most contention; this
        wrapper handles the rare case where the timeout itself is
        exceeded (e.g. during a long checkpoint with many concurrent
        writers). Backoff is exponential and short — the goal is to
        survive a checkpoint, not to mask an actual bug.
        """
        last_exc: Optional[BaseException] = None
        for attempt in range(_SQLITE_RETRY_ATTEMPTS):
            try:
                return operation()
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if "lock" not in msg and "busy" not in msg:
                    raise
                last_exc = exc
                if attempt + 1 < _SQLITE_RETRY_ATTEMPTS:
                    backoff = _SQLITE_RETRY_BASE_BACKOFF_S * (2 ** attempt)
                    _logger.debug(
                        "ExecutionHistory: SQLite lock contention on attempt "
                        "%d/%d (%s); retrying after %.2fs",
                        attempt + 1, _SQLITE_RETRY_ATTEMPTS, exc, backoff,
                    )
                    time.sleep(backoff)
        # All retries exhausted — re-raise the last error so the
        # caller sees a real failure rather than silent data loss.
        assert last_exc is not None
        raise last_exc

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------
    def save_execution(self, summary: ExecutionSummary) -> None:
        with self._lock:
            if self._mode == "sqlite":
                self._save_sqlite(summary)
            else:
                self._save_json(summary)

    def _save_sqlite(self, summary: ExecutionSummary) -> None:
        def _do() -> None:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO executions (
                        execution_id, root_task_description, started_at,
                        completed_at, duration_seconds, success, summary_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        summary.execution_id,
                        summary.root_task_description,
                        summary.started_at.isoformat(),
                        summary.completed_at.isoformat() if summary.completed_at else None,
                        float(summary.total_duration_seconds),
                        1 if summary.success else 0,
                        summary.to_json(),
                    ),
                )
                conn.commit()
            finally:
                conn.close()

        self._with_retry(_do)

    def _save_json(self, summary: ExecutionSummary) -> None:
        self._json_dir.mkdir(parents=True, exist_ok=True)
        path = self._json_dir / f"{summary.execution_id}.json"
        path.write_text(summary.to_json(), encoding="utf-8")

    def get_execution(self, execution_id: str) -> Optional[ExecutionSummary]:
        with self._lock:
            if self._mode == "sqlite":
                return self._get_sqlite(execution_id)
            return self._get_json(execution_id)

    def _get_sqlite(self, execution_id: str) -> Optional[ExecutionSummary]:
        def _do() -> Optional[ExecutionSummary]:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "SELECT summary_json FROM executions WHERE execution_id = ?",
                    (execution_id,),
                )
                row = cur.fetchone()
                if not row:
                    return None
                return ExecutionSummary.from_dict(json.loads(row[0]))
            finally:
                conn.close()

        return self._with_retry(_do)

    def _get_json(self, execution_id: str) -> Optional[ExecutionSummary]:
        path = self._json_dir / f"{execution_id}.json"
        if not path.exists():
            return None
        return ExecutionSummary.from_dict(
            json.loads(path.read_text(encoding="utf-8"))
        )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def list_executions(self, limit: int = 20) -> list[ExecutionSummary]:
        """Return the most recent ``limit`` executions, newest first."""
        with self._lock:
            if self._mode == "sqlite":
                def _do() -> list[ExecutionSummary]:
                    conn = self._connect()
                    try:
                        cur = conn.execute(
                            "SELECT summary_json FROM executions "
                            "ORDER BY started_at DESC LIMIT ?",
                            (int(limit),),
                        )
                        return [
                            ExecutionSummary.from_dict(json.loads(r[0]))
                            for r in cur.fetchall()
                        ]
                    finally:
                        conn.close()

                return self._with_retry(_do)
            else:
                paths = sorted(
                    self._json_dir.glob("*.json"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )[:limit]
                return [
                    ExecutionSummary.from_dict(
                        json.loads(p.read_text(encoding="utf-8"))
                    )
                    for p in paths
                ]

    def get_executions_by_task_type(self, keyword: str) -> list[ExecutionSummary]:
        """Naive text search over ``root_task_description`` (case-insensitive)."""
        keyword = keyword.lower()
        with self._lock:
            if self._mode == "sqlite":
                def _do() -> list[ExecutionSummary]:
                    conn = self._connect()
                    try:
                        cur = conn.execute(
                            "SELECT summary_json FROM executions "
                            "WHERE LOWER(root_task_description) LIKE ?",
                            (f"%{keyword}%",),
                        )
                        return [
                            ExecutionSummary.from_dict(json.loads(r[0]))
                            for r in cur.fetchall()
                        ]
                    finally:
                        conn.close()

                return self._with_retry(_do)
            else:
                results: list[ExecutionSummary] = []
                for path in self._json_dir.glob("*.json"):
                    summary = ExecutionSummary.from_dict(
                        json.loads(path.read_text(encoding="utf-8"))
                    )
                    if keyword in summary.root_task_description.lower():
                        results.append(summary)
                return results

    # ------------------------------------------------------------------
    # Archival
    # ------------------------------------------------------------------
    def archive_active_memory(
        self,
        active: ActiveMemory,
        *,
        root_task_description: str = "",
        final_result: Optional[dict[str, Any]] = None,
        started_at: Optional[datetime] = None,
        lessons_learned: Optional[list[str]] = None,
        success: Optional[bool] = None,
    ) -> ExecutionSummary:
        """Convert an :class:`ActiveMemory` into an :class:`ExecutionSummary`,
        save it, and return it.

        Optional kwargs let the :class:`Blackboard` enrich the summary
        with information that the active memory does not carry on its
        own (the original prompt, the final result, the moment the
        execution started, accumulated lessons). When omitted, sensible
        defaults are derived from the active memory itself.
        """
        agents = active.get_all_agents()
        tasks = active.get_all_tasks()
        decisions = active.get_decisions()

        if not root_task_description:
            root_task_description = _derive_root_description(tasks)

        if started_at is None:
            started_at = _derive_started_at(tasks) or _utcnow()

        completed_at = _utcnow()
        duration = max((completed_at - started_at).total_seconds(), 0.0)

        completed_count = sum(
            1 for t in tasks if t.status == TaskStatus.COMPLETED
        )
        failed_count = sum(1 for t in tasks if t.status == TaskStatus.FAILED)

        if success is None:
            success = failed_count == 0 and completed_count > 0

        summary = ExecutionSummary(
            root_task_description=root_task_description or "(unspecified)",
            started_at=started_at,
            completed_at=completed_at,
            total_duration_seconds=duration,
            total_agents_created=len(agents),
            max_depth_reached=ActiveMemory.max_task_depth(tasks),
            tasks_completed=completed_count,
            tasks_failed=failed_count,
            key_decisions=list(decisions),
            lessons_learned=list(lessons_learned or []),
            final_result=dict(final_result or {}),
            success=success,
        )
        self.save_execution(summary)
        return summary


def _derive_root_description(tasks: list[Any]) -> str:
    """Pick the description of the task with no parent, if any."""
    for task in tasks:
        if not task.parent_task_id:
            return task.description
    return ""


def _derive_started_at(tasks: list[Any]) -> Optional[datetime]:
    """Earliest non-``None`` ``started_at`` across the task set, if any."""
    starts = [t.started_at for t in tasks if t.started_at is not None]
    if not starts:
        return None
    return min(starts)


__all__ = ["DEFAULT_HISTORY_DIR", "ExecutionHistory"]
