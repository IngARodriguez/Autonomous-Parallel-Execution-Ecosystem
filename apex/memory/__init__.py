"""APEX memory layer — the institutional brain of the ecosystem.

Phase 2 introduces three layers:

1. **Active memory** (RAM, :class:`ActiveMemory`) — live agent and task
   snapshots, in-flight decisions, duplicate and deadlock detection.
2. **Execution history** (disk, :class:`ExecutionHistory`) — archived
   :class:`ExecutionSummary` rows persisted in SQLite (with a JSON
   fallback) under ``.apex/history/``.
3. **Institutional memory** (disk, :class:`InstitutionalMemoryStore`) —
   ``AgentStory``, patterns, and pitfalls accumulated across runs and
   serialized to ``.apex/institutional_memory.json``.

The :class:`Blackboard` is the single entry point agents should use.
Direct access to the three layers is allowed for tests and tooling but
discouraged for normal application code.
"""

from apex.memory.active_memory import ActiveMemory
from apex.memory.blackboard import Blackboard
from apex.memory.execution_history import ExecutionHistory
from apex.memory.institutional_memory import InstitutionalMemoryStore
from apex.memory.models import (
    AgentSnapshot,
    AgentStory,
    DecisionRecord,
    ExecutionSummary,
    InstitutionalMemory,
    TaskSnapshot,
)

__all__ = [
    "ActiveMemory",
    "AgentSnapshot",
    "AgentStory",
    "Blackboard",
    "DecisionRecord",
    "ExecutionHistory",
    "ExecutionSummary",
    "InstitutionalMemory",
    "InstitutionalMemoryStore",
    "TaskSnapshot",
]
