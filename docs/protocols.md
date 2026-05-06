# APEX Communication Protocol — Phase 1

This document specifies the message vocabulary every APEX agent speaks
and the canonical flows that combine those messages. It is the contract
agents in later phases must respect.

## Vocabulary

### Message types (`MessageType`)

| Type                  | Purpose                                                                  |
| --------------------- | ------------------------------------------------------------------------ |
| `TASK_ASSIGNMENT`     | Hand a unit of work to a worker (carried by `TaskAssignment`).           |
| `STATUS_UPDATE`       | Worker → supervisor periodic progress report (`StatusUpdate`).           |
| `DEPENDENCY_BLOCK`    | Task cannot proceed until other tasks deliver something.                 |
| `INTERVENTION`        | Supervisor redirects, assists, cancels or escalates an in-flight task.   |
| `TASK_COMPLETE`       | Final acknowledgement that a task has finished successfully.             |
| `ESCALATE`            | Worker escalates because it cannot solve the task alone.                 |
| `HEARTBEAT`           | "I'm alive" ping. Cheap, frequent, low-signal.                           |
| `RESULT_PARTIAL`      | Intermediate output worth sharing before completion.                     |
| `RESULT_FINAL`        | Final output payload — the canonical end of a task.                      |
| `REQUEST_HELP`        | Worker asks supervisor for guidance without escalating ownership.        |
| `DELEGATION_REQUEST`  | Worker asks the orchestrator to spawn subtasks on its behalf.            |

### Agent roles (`AgentRole`)

* **`ORCHESTRATOR`** — the single root agent. Receives the user's task,
  splits it, decides who runs what.
* **`SUPERVISOR`** — project manager for one task. Assigns it, watches
  status, intervenes when needed, certifies the result.
* **`WORKER`** — specialist that executes. May spawn its own
  supervisor/worker pair via a `DELEGATION_REQUEST`.

### Task lifecycle (`TaskStatus`)

```
PENDING ─▶ IN_PROGRESS ─┬─▶ COMPLETED
                        ├─▶ BLOCKED ─▶ WAITING_DEPENDENCY ─▶ IN_PROGRESS
                        ├─▶ DELEGATED ─▶ COMPLETED
                        ├─▶ FAILED
                        └─▶ CANCELLED
```

### Complexity → model

| Complexity | Tier       | Default model id  |
| ---------- | ---------- | ----------------- |
| TRIVIAL    | FAST       | `gpt-4.1-nano`    |
| SIMPLE     | FAST       | `gpt-4.1-nano`    |
| MODERATE   | BALANCED   | `gpt-4.1-mini`    |
| COMPLEX    | POWERFUL   | `gpt-4.1`         |
| CRITICAL   | POWERFUL   | `gpt-4.1`         |

Override per-tier with ``APEX_OPENAI_MODEL_FAST`` /
``APEX_OPENAI_MODEL_BALANCED`` / ``APEX_OPENAI_MODEL_POWERFUL``.
``APEX_MODEL`` is a universal pin that ignores tier. Use
``apex.utils.model_selector.select_model(complexity)``; never
hard-code model strings at the call site.

## Canonical flows

### Happy path

```
Orchestrator                Supervisor                 Worker
     │                           │                        │
     │ TASK_ASSIGNMENT  ────────▶│                        │
     │                           │ TASK_ASSIGNMENT ──────▶│
     │                           │◀────── STATUS_UPDATE   │ (IN_PROGRESS, 25%)
     │                           │◀────── STATUS_UPDATE   │ (IN_PROGRESS, 80%)
     │                           │◀────── RESULT_FINAL    │
     │◀────── TASK_COMPLETE ─────│
```

Every `STATUS_UPDATE` carries `progress_pct` (0..100) and optional
`blockers`. The final `RESULT_FINAL` carries the produced `output`,
`quality_score` (0..1) and any `lessons_learned` for the shared memory
that arrives in Phase 2.

### Blocking on a dependency

```
Worker             Supervisor          Orchestrator
   │                   │                    │
   │ DEPENDENCY_BLOCK ▶│                    │  (waiting_for=[task-7])
   │                   │  STATUS_UPDATE ───▶│  (BLOCKED, blockers=[…])
   │                   │                    │
   │                   │ ◀── (task-7 RESULT_FINAL arrives) ──
   │ ◀── INTERVENTION (REDIRECT, "you can resume; here's the data")
   │ STATUS_UPDATE ───▶│  (IN_PROGRESS resumed)
```

If `can_proceed_partial` is `True` on the `DependencyBlock`, the worker
keeps producing `RESULT_PARTIAL` outputs while it waits.

### Escalation and recursive delegation

```
Worker            Supervisor           Orchestrator
   │                  │                      │
   │ ESCALATE ───────▶│                      │   "I can't do this alone."
   │                  │ DELEGATION_REQUEST ─▶│   subtasks=[…]
   │                  │                      │
   │                  │ ◀── TASK_ASSIGNMENT ─┤   (one per subtask, in
   │                  │                      │    parallel when allowed)
```

`DelegationRequest.parallelizable=True` tells the orchestrator the
subtasks have no order dependency, so it may dispatch them
concurrently in Phase 5.

### Intervention

A supervisor can interject at any moment with an `Intervention` whose
`intervention_type` is one of:

* `REDIRECT` — change the instructions; keep the worker running.
* `ASSIST`   — supply context/data the worker was missing.
* `CANCEL`   — abort the task; status moves to `CANCELLED`.
* `ESCALATE` — bubble up to the orchestrator; status → `DELEGATED`.

`urgency` (1..5) is advisory; the bus does not enforce ordering by
urgency in Phase 1.

## Envelope rules

Every message carries:

* `id` — UUID4, unique per message.
* `timestamp` — UTC, set at construction.
* `sender_id`, `sender_role` — who is speaking.
* `receiver_id` — `None` means "broadcast to whoever the bus targets".
* `conversation_id` — typically the root task id; groups a flow.
* `metadata` — free-form bag for extensions that don't deserve a field
  yet.

Pydantic enforces required fields; the bus does not deliver messages
that fail validation.

## What Phase 1 deliberately does *not* cover

* **Shared memory** of in-flight tasks across agents (Phase 2).
* **Real agents** that talk to the Anthropic API (Phase 3).
* **Async / parallel execution** (Phase 5). The bus is single-threaded
  for now but uses an internal lock so the interface is stable.

When extending APEX, *add* message types and fields rather than
redefining existing ones — old agents must continue to understand the
envelope shape documented above.
