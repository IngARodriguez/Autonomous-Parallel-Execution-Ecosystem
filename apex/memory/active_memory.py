"""Layer 1 of the APEX blackboard — live, in-RAM memory of an execution.

``ActiveMemory`` keeps the current state of every agent and task in a
single root execution: who exists, what they are doing, what is blocked
by what, and the chronological list of important decisions taken so far.
It is the only layer that mutates rapidly; the other two are written at
end-of-execution and at end-of-story.

Authorisation rules (Phase 2 minimum)
-------------------------------------
* An agent can freely update *its own* :class:`AgentSnapshot` via
  :meth:`update_agent`. Cross-agent updates are out of scope at this
  layer (the test suite enforces it via the supervisor checks below).
* A task can be updated by:

  - its supervisor (via :meth:`supervisor_approve_update` or
    :meth:`update_task` with ``caller_id == supervisor_id``);
  - the agent assigned to it, *only* if no supervisor is set;
  - any caller passing ``caller_id=None`` (trusted internal use; the
    :class:`Blackboard` facade uses this for housekeeping such as
    automatic completion).

Duplicate detection
-------------------
:meth:`register_task` runs a Jaccard keyword similarity (≥ 0.7 by
default, see :attr:`DUPLICATE_THRESHOLD`) against every other in-flight
task. If it finds a match the new task is registered with status
``CANCELLED`` and metadata ``{"cancellation_reason": "DUPLICATE",
"duplicate_of": <other_id>}``, and the duplicate counter ticks up.

Deadlock detection
------------------
:meth:`detect_deadlock` follows the ``blocked_by`` graph and returns
the edges that form cycles, or ``None`` when the graph is acyclic.
"""

from __future__ import annotations

from threading import RLock
from typing import Any, Optional

from apex.core.enums import AgentRole, TaskStatus
from apex.memory._text import keyword_similarity
from apex.memory.models import AgentSnapshot, DecisionRecord, TaskSnapshot

# Statuses that indicate a task is *no longer* in flight and therefore
# cannot be a duplicate target.
_CLOSED_STATUSES: frozenset[TaskStatus] = frozenset(
    {TaskStatus.COMPLETED, TaskStatus.CANCELLED, TaskStatus.FAILED}
)

# Statuses considered "still alive" for the active-agents metric.
_INACTIVE_STATUSES: frozenset[TaskStatus] = frozenset(
    {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}
)

# Statuses where a task is waiting on something else.
_BLOCKED_STATUSES: frozenset[TaskStatus] = frozenset(
    {TaskStatus.BLOCKED, TaskStatus.WAITING_DEPENDENCY}
)


class ActiveMemory:
    """In-RAM bookkeeping for a single root execution."""

    DUPLICATE_THRESHOLD: float = 0.7
    #: Hard cap on attempts per task across *all* agents that try it.
    #: This is the anti-loop fuse — when reached, agents must escalate
    #: or cancel rather than spawn yet another retry.
    MAX_ATTEMPTS: int = 3

    def __init__(self) -> None:
        self._agents: dict[str, AgentSnapshot] = {}
        self._tasks: dict[str, TaskSnapshot] = {}
        self._decisions: list[DecisionRecord] = []
        self._duplicate_count: int = 0
        self._attempts: dict[str, list[str]] = {}
        self._token_input: int = 0
        self._token_output: int = 0
        self._tokens_by_model: dict[str, dict[str, int]] = {}
        self._lock = RLock()

    def clear(self) -> None:
        """Empty all in-memory state without replacing the instance.

        Callers may keep references to this :class:`ActiveMemory` across
        execution boundaries; ``clear`` resets the contents in place so
        those references stay valid.
        """
        with self._lock:
            self._agents.clear()
            self._tasks.clear()
            self._decisions.clear()
            self._duplicate_count = 0
            self._attempts.clear()
            self._token_input = 0
            self._token_output = 0
            self._tokens_by_model.clear()

    # ------------------------------------------------------------------
    # Token usage aggregation
    # ------------------------------------------------------------------
    def record_token_usage(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        model: str = "",
    ) -> None:
        """Add an API call's reported usage to the running totals.

        Negative or zero values are ignored. ``model`` is recorded
        verbatim — the SDK already returns provider-specific ids
        (e.g. ``gpt-4.1-mini-2025-04-14``) which is what we want for
        cost attribution down the line.
        """
        i = max(0, int(input_tokens or 0))
        o = max(0, int(output_tokens or 0))
        if i == 0 and o == 0:
            return
        with self._lock:
            self._token_input += i
            self._token_output += o
            slot = self._tokens_by_model.setdefault(
                model or "unknown", {"input": 0, "output": 0, "calls": 0}
            )
            slot["input"] += i
            slot["output"] += o
            slot["calls"] += 1

    def get_token_usage(self) -> dict[str, Any]:
        """Snapshot of token consumption so far in this execution."""
        with self._lock:
            return {
                "input": self._token_input,
                "output": self._token_output,
                "total": self._token_input + self._token_output,
                "by_model": {
                    model: dict(stats)
                    for model, stats in self._tokens_by_model.items()
                },
            }

    # ------------------------------------------------------------------
    # Agents
    # ------------------------------------------------------------------
    def register_agent(self, snapshot: AgentSnapshot) -> AgentSnapshot:
        """Insert or replace the snapshot for ``snapshot.agent_id``."""
        with self._lock:
            self._agents[snapshot.agent_id] = snapshot
            return snapshot

    def update_agent(self, agent_id: str, **kwargs: Any) -> AgentSnapshot:
        """Mutate fields of an existing agent snapshot.

        Raises ``KeyError`` if ``agent_id`` is unknown.
        """
        with self._lock:
            existing = self._agents.get(agent_id)
            if existing is None:
                raise KeyError(f"Unknown agent: {agent_id!r}")
            for field, value in kwargs.items():
                setattr(existing, field, value)
            return existing

    def get_agent(self, agent_id: str) -> Optional[AgentSnapshot]:
        with self._lock:
            return self._agents.get(agent_id)

    def get_all_agents(self) -> list[AgentSnapshot]:
        with self._lock:
            return list(self._agents.values())

    def get_agents_by_role(self, role: AgentRole) -> list[AgentSnapshot]:
        with self._lock:
            return [a for a in self._agents.values() if a.role == role]

    # ------------------------------------------------------------------
    # Tasks
    # ------------------------------------------------------------------
    def register_task(self, snapshot: TaskSnapshot) -> TaskSnapshot:
        """Register a task, auto-cancelling it if it duplicates one in flight."""
        with self._lock:
            existing_dup = self._find_duplicate(
                snapshot.description,
                exclude_task_id=snapshot.task_id,
            )
            if (
                existing_dup is not None
                and snapshot.status not in _CLOSED_STATUSES
            ):
                snapshot.status = TaskStatus.CANCELLED
                snapshot.metadata = {
                    **(snapshot.metadata or {}),
                    "cancellation_reason": "DUPLICATE",
                    "duplicate_of": existing_dup.task_id,
                }
                self._duplicate_count += 1
            self._tasks[snapshot.task_id] = snapshot
            return snapshot

    def update_task(
        self,
        task_id: str,
        caller_id: Optional[str] = None,
        **kwargs: Any,
    ) -> TaskSnapshot:
        """Mutate fields of an existing task snapshot.

        ``caller_id`` controls authorisation:

        * ``None`` — trusted internal call (used by :class:`Blackboard`).
        * supervisor of the task — always allowed.
        * agent assigned to the task, when there is no supervisor — allowed.
        * anything else — :class:`PermissionError`.
        """
        with self._lock:
            existing = self._tasks.get(task_id)
            if existing is None:
                raise KeyError(f"Unknown task: {task_id!r}")

            if caller_id is not None:
                authorised = (
                    caller_id == existing.supervisor_id
                    or (
                        existing.supervisor_id is None
                        and caller_id == existing.assigned_to
                    )
                )
                if not authorised:
                    raise PermissionError(
                        f"Caller {caller_id!r} is not allowed to update "
                        f"task {task_id!r}"
                    )

            for field, value in kwargs.items():
                setattr(existing, field, value)
            return existing

    def supervisor_approve_update(
        self,
        supervisor_id: str,
        task_id: str,
        **kwargs: Any,
    ) -> TaskSnapshot:
        """Apply a supervisor-approved update to a task.

        Raises ``PermissionError`` if ``supervisor_id`` is not the
        supervisor on record (or if the task has no supervisor at all).
        """
        with self._lock:
            existing = self._tasks.get(task_id)
            if existing is None:
                raise KeyError(f"Unknown task: {task_id!r}")
            if existing.supervisor_id != supervisor_id:
                raise PermissionError(
                    f"{supervisor_id!r} is not the supervisor of "
                    f"task {task_id!r}"
                )
            for field, value in kwargs.items():
                setattr(existing, field, value)
            return existing

    def get_task(self, task_id: str) -> Optional[TaskSnapshot]:
        with self._lock:
            return self._tasks.get(task_id)

    def get_all_tasks(self) -> list[TaskSnapshot]:
        with self._lock:
            return list(self._tasks.values())

    def get_blocked_tasks(self) -> list[TaskSnapshot]:
        with self._lock:
            return [
                t for t in self._tasks.values()
                if t.status in _BLOCKED_STATUSES
            ]

    def detect_duplicate_task(self, description: str) -> Optional[TaskSnapshot]:
        """Return the in-flight task most similar to ``description``, or ``None``.

        Similarity is the Jaccard overlap of stopword-free keyword sets;
        the threshold is :attr:`DUPLICATE_THRESHOLD`.
        """
        with self._lock:
            return self._find_duplicate(description, exclude_task_id=None)

    def _find_duplicate(
        self,
        description: str,
        exclude_task_id: Optional[str],
    ) -> Optional[TaskSnapshot]:
        best: Optional[TaskSnapshot] = None
        best_sim = 0.0
        for task in self._tasks.values():
            if exclude_task_id is not None and task.task_id == exclude_task_id:
                continue
            if task.status in _CLOSED_STATUSES:
                continue
            sim = keyword_similarity(description, task.description)
            if sim > best_sim:
                best, best_sim = task, sim
        if best is not None and best_sim >= self.DUPLICATE_THRESHOLD:
            return best
        return None

    # ------------------------------------------------------------------
    # Decisions
    # ------------------------------------------------------------------
    def record_decision(self, record: DecisionRecord) -> None:
        with self._lock:
            self._decisions.append(record)

    def get_decisions(
        self,
        agent_id: Optional[str] = None,
        task_id: Optional[str] = None,
    ) -> list[DecisionRecord]:
        with self._lock:
            results = list(self._decisions)
        if agent_id is not None:
            results = [d for d in results if d.agent_id == agent_id]
        if task_id is not None:
            results = [d for d in results if d.task_id == task_id]
        return results

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    def get_metrics(self) -> dict[str, Any]:
        """Return a small dict of current metrics (blackboard-friendly)."""
        with self._lock:
            tasks = list(self._tasks.values())
            agents = list(self._agents.values())
            duplicate_count = self._duplicate_count

        active_agents = sum(
            1 for a in agents if a.status not in _INACTIVE_STATUSES
        )

        by_status: dict[str, int] = {}
        for task in tasks:
            key = (
                task.status.value
                if hasattr(task.status, "value")
                else str(task.status)
            )
            by_status[key] = by_status.get(key, 0) + 1

        progress = (
            sum(t.progress_pct for t in tasks) / len(tasks)
            if tasks
            else 0.0
        )

        blocked = sum(1 for t in tasks if t.status in _BLOCKED_STATUSES)
        max_depth = self.max_task_depth(tasks)

        return {
            "active_agents": active_agents,
            "tasks_by_status": by_status,
            "global_progress_pct": progress,
            "max_depth": max_depth,
            "blocked_count": blocked,
            "duplicate_detected_count": duplicate_count,
        }

    @staticmethod
    def max_task_depth(tasks: list[TaskSnapshot]) -> int:
        """Return the deepest nesting via ``parent_task_id`` chains.

        Public so callers outside the class (e.g. :class:`ExecutionHistory`)
        can use it without reaching into private members.
        """
        by_id = {t.task_id: t for t in tasks}
        memo: dict[str, int] = {}

        def depth(task_id: str, seen: frozenset[str]) -> int:
            if task_id in memo:
                return memo[task_id]
            if task_id in seen:
                # Cycle — cap depth here to avoid infinite recursion.
                return 0
            task = by_id.get(task_id)
            if task is None or not task.parent_task_id:
                memo[task_id] = 0
                return 0
            d = 1 + depth(task.parent_task_id, seen | {task_id})
            memo[task_id] = d
            return d

        return max((depth(t.task_id, frozenset()) for t in tasks), default=0)

    # ------------------------------------------------------------------
    # Deadlock detection
    # ------------------------------------------------------------------
    def detect_deadlock(self) -> Optional[list[tuple[str, str]]]:
        """Return the edges of every cycle in the ``blocked_by`` graph.

        Each edge ``(a, b)`` means task ``a`` is blocked by task ``b``.
        Returns ``None`` when the graph is acyclic.

        Tasks in a closed status (``COMPLETED``, ``CANCELLED``,
        ``FAILED``) are excluded from the graph entirely — they cannot
        cause a real deadlock — and references to them in ``blocked_by``
        are dropped silently. This avoids false positives after a
        supervisor cancels half of a cycle.
        """
        with self._lock:
            active_ids = {
                t.task_id for t in self._tasks.values()
                if t.status not in _CLOSED_STATUSES
            }
            graph: dict[str, list[str]] = {
                t.task_id: [b for b in t.blocked_by if b in active_ids]
                for t in self._tasks.values()
                if t.task_id in active_ids
            }

        edges_seen: set[tuple[str, str]] = set()
        result: list[tuple[str, str]] = []

        # Tri-color DFS — gray means "on current path".
        WHITE, GRAY, BLACK = 0, 1, 2
        color: dict[str, int] = {n: WHITE for n in graph}
        parent: dict[str, str] = {}

        def visit(start: str) -> None:
            stack: list[tuple[str, int]] = [(start, 0)]
            color[start] = GRAY
            while stack:
                node, idx = stack[-1]
                neighbours = graph.get(node, [])
                if idx >= len(neighbours):
                    color[node] = BLACK
                    stack.pop()
                    continue
                stack[-1] = (node, idx + 1)
                neighbour = neighbours[idx]
                if neighbour not in color:
                    # Reference to a task we don't track — skip silently.
                    continue
                if color[neighbour] == GRAY:
                    # Back-edge → cycle from neighbour back to node.
                    cycle = [node]
                    while cycle[-1] != neighbour:
                        prev = parent.get(cycle[-1])
                        if prev is None:
                            break
                        cycle.append(prev)
                    cycle.reverse()
                    cycle.append(node)
                    pair = (node, neighbour)
                    if pair not in edges_seen:
                        edges_seen.add(pair)
                        result.append(pair)
                    for i in range(len(cycle) - 1):
                        edge = (cycle[i], cycle[i + 1])
                        if edge not in edges_seen:
                            edges_seen.add(edge)
                            result.append(edge)
                elif color[neighbour] == WHITE:
                    parent[neighbour] = node
                    color[neighbour] = GRAY
                    stack.append((neighbour, 0))

        for node in graph:
            if color[node] == WHITE:
                visit(node)

        return result if result else None

    # ------------------------------------------------------------------
    # Anti-loop attempt tracking
    # ------------------------------------------------------------------
    def attempt_task(self, task_id: str, agent_id: str) -> bool:
        """Reserve one of the task's :attr:`MAX_ATTEMPTS` slots for ``agent_id``.

        Returns ``True`` when the slot was granted, ``False`` when the
        cap has already been reached. The contract is binary: a caller
        that gets ``False`` MUST escalate or cancel — never retry.

        The same ``agent_id`` calling twice consumes two slots; this is
        intentional, because each call typically corresponds to a fresh
        :meth:`Worker.execute` invocation.
        """
        if not task_id:
            raise ValueError("task_id must be non-empty")
        if not agent_id:
            raise ValueError("agent_id must be non-empty")
        with self._lock:
            attempts = self._attempts.setdefault(task_id, [])
            if len(attempts) >= self.MAX_ATTEMPTS:
                return False
            attempts.append(agent_id)
            return True

    def get_attempts(self, task_id: str) -> int:
        """Return how many attempts have been recorded for ``task_id``."""
        with self._lock:
            return len(self._attempts.get(task_id, ()))

    def get_attempt_agents(self, task_id: str) -> list[str]:
        """Return the ordered list of agent ids that have attempted ``task_id``."""
        with self._lock:
            return list(self._attempts.get(task_id, ()))


__all__ = ["ActiveMemory"]
