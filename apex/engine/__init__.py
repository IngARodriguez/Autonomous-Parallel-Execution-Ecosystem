"""APEX decision engine — the brain each agent consults before acting.

Phase 4 separates *thinking* from *executing*: an agent that needs to
decide how to approach a task no longer reasons inline. It builds a
small, written plan, possibly decomposes the task, evaluates its own
output, and records the outcome so the next agent can learn.

The five components live in separate modules and depend only on:

* :mod:`apex.core.enums` — for shared vocabulary,
* :mod:`apex.memory` — to consult prior knowledge and persist outcomes,
* :mod:`apex.memory._text` — for stopword-free Jaccard similarity.

They never import :mod:`apex.agents` directly. The agents talk to the
engine through ``api_caller`` callables (signature
``(system: str, user: str) -> str``), which keeps the engine
testable in isolation.
"""

from apex.engine.coordinator import (
    DecisionAction,
    DecisionContext,
    DecisionCoordinator,
    DecisionResult,
)
from apex.engine.decision_tracker import DecisionOutcome, DecisionTracker
from apex.engine.decomposer import DecomposedTask, SubTask, TaskDecomposer
from apex.engine.evaluator import (
    EvalRecommendation,
    ResultEvaluator,
    SelfEvaluation,
    SupervisorEvaluation,
    SupervisorVerdict,
)
from apex.engine.parallel import (
    ParallelExecutor,
    ProgressCallback,
    ProgressEvent,
    ProgressEventType,
    SiblingFailureDecision,
)
from apex.engine.planner import PlanStep, TaskPlan, TaskPlanner
from apex.engine.supervisor_monitor import (
    MonitorVerdict,
    MonitorVerdictType,
    ProactiveAction,
    SupervisorMonitor,
    TroubleAssessment,
)

__all__ = [
    "DecisionAction",
    "DecisionContext",
    "DecisionCoordinator",
    "DecisionOutcome",
    "DecisionResult",
    "DecisionTracker",
    "DecomposedTask",
    "EvalRecommendation",
    "MonitorVerdict",
    "MonitorVerdictType",
    "ParallelExecutor",
    "PlanStep",
    "ProactiveAction",
    "ProgressCallback",
    "ProgressEvent",
    "ProgressEventType",
    "ResultEvaluator",
    "SelfEvaluation",
    "SiblingFailureDecision",
    "SubTask",
    "SupervisorEvaluation",
    "SupervisorMonitor",
    "SupervisorVerdict",
    "TaskDecomposer",
    "TaskPlan",
    "TaskPlanner",
    "TroubleAssessment",
]
