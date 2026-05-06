# APEX — Autonomous Parallel Execution Ecosystem

Hierarchical multi-agent system that runs on either the OpenAI Chat
Completions API (or any OpenAI-compatible proxy) **or** the Anthropic
Messages API (forced into streaming mode). Backend selection is a
single env var (``APEX_BACKEND``), see Phase 8 below. Agents organize
like a company:

- An **Orchestrator** analyzes the user's task and delegates work.
- Every delegation creates a pair: **Worker** (specialist) + **Supervisor** (project manager).
- Delegation is recursive — a worker that can't go alone spawns its own
  Supervisor + Worker pair via `DELEGATION_REQUEST`.
- Agents work in parallel when possible.
- Memory of in-flight tasks is shared across the ecosystem.
- Each agent picks its model based on the complexity of *its* task.

## Phased build — work strictly within the current phase

The project ships in phases with **explicit non-goals**. Do not anticipate
later phases. The spec for phase N arrives when phase N starts; until then,
do not introduce code that belongs to it.

| Phase | Status | Scope |
| ----- | ------ | ----- |
| 1 | ✅ Done | Communication core: enums, messages (Pydantic v2), `MessageBus`, model selector, logger |
| 2 | ✅ Done | Blackboard memory: live `ActiveMemory`, `ExecutionHistory` (SQLite + JSON fallback), persistent `InstitutionalMemoryStore` |
| 3 | ✅ Done | Live agents: `BaseAgent`, `Worker`, `Supervisor`, `Orchestrator`, factories, `run_apex` entry point, anti-loop fuse |
| 4 | ✅ Done | Decision engine: `TaskPlanner`, `TaskDecomposer`, `ResultEvaluator`, `DecisionTracker`, `DecisionCoordinator`; honesty-first prompts |
| 5 | ✅ Done | Async parallelism: `ParallelExecutor`, `SupervisorMonitor`, `_call_api_async`, `oversee_async`, `run_async`; sync `run_apex` keeps the public surface |
| 6 | ✅ Done | Backend migration to OpenAI + robustness pass: per-tier model routing, `APEX_MAX_TOKENS` ceiling, `APEX_TASK_TIMEOUT_SECONDS`, token usage aggregator, corruption quarantine, tolerant JSON parser, `OPERATIONS.md` runbook |
| 7 | ✅ Done | Hardening + audit fixes: SQLite WAL + retry, synthesis retry on parse_error, supervisor feedback propagation to retry worker, 4 audit-cazados (orphan snapshot on MAX_ATTEMPTS, structural lie when `complete()` fails, arbitrary `lessons[0]`, malformed `self_evaluation` bypass) |
| 8 | ✅ Done | Pluggable backend: `APEX_BACKEND={openai,anthropic}` dispatches in `apex.utils.client.build_apex_client`. Anthropic adapter (`apex/utils/anthropic_client.py`) forces streaming under the hood — same shape as the OpenAI adapter so no agent code changes. Per-tier Claude models added (haiku-4.5 / sonnet-4.6 / opus-4.7) with `APEX_ANTHROPIC_MODEL_*` overrides. **OpenAI adapter (`apex/utils/openai_client.py`) is also stream-only** — `chat.completions.create(stream=True, stream_options={"include_usage": True})` is forced; chunks are drained internally and assembled into the same `_ChatResponse` shape, with token usage read from the terminal usage chunk |
| 9 | ✅ Done | Tool execution layer (`apex/tools/`): workers can invoke read-only tools (`read_file`, `list_directory`, `search_text`) anchored at a `WorkspaceRoot`. Manual JSON tool-calling (`{"tool_call": {"tool": "...", "args": {...}}}`) parsed via `parse_worker_response`; symmetric across both backends. Per-task cap `MAX_TOOL_CALLS_PER_TASK=10`, per-call output truncation, path-escape rejection. Opt-in via `APEX_TOOLS_ENABLED=1` or `enable_tools=True` kwarg in `run_apex`; default off keeps prior behaviour intact. Only Workers use tools; orchestrator + supervisor stay tool-free by design. When tools are enabled, the orchestrator never picks `own_part` — it always delegates so the worker can use tools |
| 10.0 | ✅ Done | Honesty extensions: (a) **citations** — when tools are enabled the worker's final output includes a `citations` list mapping each factual claim to its source (`tool_name + ref` or `model_prior`); (b) **confidence chain** — final result carries `confidence_chain={"planner": ..., "parts": [{"worker_self_eval_confidence": ..., "supervisor_status": ...}, ...]}`, with `None` where data is missing rather than fake numbers; (c) **calibration** — `DecisionTracker.get_calibration()` buckets outcomes by advertised confidence and reports empirical success rate per bucket so over time the operator can tell if the supervisor is well calibrated. `DecisionOutcome` gained `confidence: Optional[float]`; `record_outcome` accepts the new kwarg; coordinator wires supervisor's `quality_score` and worker's `confidence_score` into outcomes |
| 10.1 | ✅ Done | Security & analysis tools: three new builtins via subprocess — `run_bandit` (Python security linter, local), `run_ruff` (static analysis, `--no-fix` enforced, local), `run_pip_audit` (CVE scan against PyPA Advisory DB, **outbound network call**). All anchored to `WorkspaceRoot`, hard 90 s timeout (180 s for pip-audit), env sanitised so secrets like `APEX_OPENAI_API_KEY`/`ANTHROPIC_API_KEY` are NOT passed to the subprocess. Missing binary returns clean "not installed" message with install hint. All registered in `build_default_registry`; opt-in via `APEX_TOOLS_ENABLED` is unchanged |
| 10.2 | ✅ Done | Red Team adversarial reviewer: new `AgentRole.RED_TEAM` + `RedTeam` agent + `RedTeamEvaluation`/`RedTeamFinding` schema. Runs **after** the supervisor APPROVES; a `REJECTED` verdict flips the supervisor's verdict to `NEEDS_REVISION` with red-team gaps merged into the worker's retry context (same channel as supervisor feedback). Verdict is **recomputed from structured findings** (`derive_verdict`) — a finding without evidence is downgraded so the model cannot block delivery on suspicion alone. `MAX_ATTEMPTS=3` fuse still bounds the retry loop. Opt-in via `APEX_RED_TEAM_ENABLED=1` or `enable_red_team=True` kwarg in `run_apex`; default off keeps the supervisor-only flow |
| 10.3 | ✅ Done | External web search tool (`web_search`): pluggable provider via `apex.tools.builtins._search_providers`. Three backends — Tavily (`APEX_TAVILY_API_KEY`, AI-agent friendly), Brave (`APEX_BRAVE_API_KEY`, independent index), DuckDuckGo HTML (no key, scrape-based fallback). Selection priority Tavily > Brave > DDG; force one via `APEX_SEARCH_PROVIDER=tavily|brave|ddg`. Stdlib `urllib` only — no new runtime dependency. 15 s per-request timeout. Network call documented prominently; second outbound caller after `run_pip_audit`. Bash execution explicitly **deferred** to a separate phase (10.4 or later) — out of scope for 10.3 |
| 11 | ✅ Done | Salience-gated capacity-limited workspace context (GWT-inspired). `apex/memory/salience.py` ranks each item in `prior_knowledge` by jaccard relevance × recency boost × supervisor-approval bonus, then trims to `APEX_WORKSPACE_CAPACITY` (default 7, the Miller / GWT bound). `Worker._execute_task` calls it before formatting the prompt — high-context tasks get the most relevant 4 stories + 3 pitfalls instead of the unranked top-N. Honest framing: this is engineering inspired by the GWT bottleneck principle (Baars 1988, Dehaene 2014, Bengio Consciousness Prior 2017), NOT a claim that APEX is conscious. Reduces token cost on knowledge-heavy runs and makes priors auditable (the score is logged at DEBUG) |
| 12 | ✅ Done | Constructive Red Team: `RedTeamFinding` gains `fix_suggestion: str` (one prescriptive sentence per finding). `derive_verdict` now blocks delivery only on findings with severity ≥ medium AND non-empty evidence AND non-empty fix_suggestion — a critic without a fix cannot block delivery. `gaps_for_supervisor_retry` renders findings as numbered, severity-ordered blocks with `ISSUE / EVIDENCE / FIX` so the worker sees the action, not just the complaint. `RedTeam.review` accepts `attempt_number` / `max_attempts`; on the final attempt the prompt switches to APPROVED-with-caveat unless a critical/high blocker exists, averting the "ESCALATE spiral" where a token-bound worker gets rejected forever for non-blocking issues |
| 13 | ✅ Done | Write capability: `write_file(path, content, overwrite=False)` and `create_directory(path)` builtins. Atomic writes via tempfile+rename; refuses to overwrite by default; 200KB content cap; workspace-anchored (path escapes rejected via `WorkspaceRoot.resolve`). **NOT in default registry** — `build_default_registry(include_writes=True)` or `APEX_WRITE_ENABLED=1` / `run_apex(enable_writes=True)` is required. The opt-in is separate from `APEX_TOOLS_ENABLED` because granting write capability is a higher trust level than read-only inspection — operator must consent explicitly. Logs a WARNING when writes are enabled |

**APEX is feature-complete.** The acceptance suite is **489 tests** —
must keep passing on every change. Adding new behaviour goes via a new
"Phase 14" spec from the user, not mid-flight.

## Repository layout

```
apex/
├── core/                    # Phase 1 — communication core
│   ├── enums.py             # MessageType, AgentRole, TaskStatus,
│   │                          TaskComplexity, ModelTier (all str-based)
│   ├── messages.py          # Pydantic v2 schemas; messages are frozen,
│   │                          MESSAGE_TYPE_REGISTRY drives polymorphic
│   │                          BaseMessage.from_dict / from_json
│   └── protocols.py         # MessageBus + ConversationContext
│                              (callbacks isolated via try/except + stdlib log)
├── memory/                  # Phase 2 — blackboard
│   ├── _text.py             # Stopword-aware tokenizer + Jaccard similarity
│   ├── models.py            # AgentSnapshot, TaskSnapshot, DecisionRecord,
│   │                          ExecutionSummary, AgentStory, InstitutionalMemory
│   ├── active_memory.py     # Layer 1: live agents/tasks, duplicate &
│   │                          deadlock detection, attempt_task fuse,
│   │                          token usage aggregator
│   ├── execution_history.py # Layer 2: SQLite (json fallback) for
│   │                          ExecutionSummary archives
│   ├── institutional_memory.py # Layer 3: JSON store of AgentStory,
│   │                            patterns, pitfalls; never invents;
│   │                            quarantines corrupt files
│   ├── blackboard.py        # Public façade — single entry point for agents
│   └── salience.py          # Phase 11 — rank_workspace_items: jaccard +
│                              recency + approval scoring, top-K cap. Inspired
│                              by GWT bottleneck principle, not consciousness theatre.
├── agents/                  # Phase 3 — live agents
│   ├── exceptions.py        # AgentAPIError, MaxAttemptsExceeded, ...
│   ├── base_agent.py        # BaseAgent: lazy OpenAI-shaped client,
│   │                          _call_api with retries + token tally,
│   │                          _think, _parse_json_response, blackboard glue,
│   │                          APEX_MAX_TOKENS ceiling
│   ├── worker.py            # Worker.execute: anti-loop fuse FIRST, then
│   │                          coordinator.decide() (Phase 4) or _can_do_alone
│   │                          (legacy Phase 3 path)
│   ├── supervisor.py        # Supervisor.oversee: engine-driven verdict via
│   │                          coordinator.supervisor_review() OR legacy review;
│   │                          Phase 10.2 — red_team_factory hook after APPROVED
│   ├── red_team.py          # Phase 10.2 — RedTeam adversarial reviewer.
│   │                          Runs once after supervisor approval; REJECTED
│   │                          → flip to NEEDS_REVISION with merged gaps.
│   ├── orchestrator.py      # Orchestrator.run: coordinator-driven analyse,
│   │                          own_part + delegate, synthesise (DETAILED),
│   │                          close_execution in finally
│   └── factory.py           # create_worker / create_supervisor / create_red_team /
│                              create_orchestrator with named *_DEFAULT_MAX_TOKENS
├── engine/                  # Phase 4 + 5 — decision engine + parallelism
│   ├── planner.py           # TaskPlanner / TaskPlan / PlanStep — honest plans
│   │                          with confidence + needs_clarification gates
│   ├── decomposer.py        # TaskDecomposer / DecomposedTask / SubTask — up to
│   │                          four natural subtasks; never split for convenience
│   ├── evaluator.py         # ResultEvaluator: SelfEvaluation (worker) +
│   │                          SupervisorEvaluation; essential-vs-polish prompts
│   ├── red_team_eval.py     # Phase 10.2 — RedTeamEvaluation + RedTeamFinding +
│   │                          derive_verdict (evidence-or-no-block honesty gate);
│   │                          adversarial prompts inverse to the supervisor's
│   ├── decision_tracker.py  # Persistent DecisionOutcome log; quarantines
│   │                          corrupt files; similarity search;
│   │                          quality stats once >=5 outcomes recorded
│   ├── coordinator.py       # DecisionCoordinator façade tying it all together
│   ├── parallel.py          # ParallelExecutor (semaphore-bounded concurrency),
│   │                          ProgressEvent stream, dependency DAG with
│   │                          prepare-while-waiting; propagates worker_factory
│   │                          to supervisors so retries actually happen
│   └── supervisor_monitor.py # SupervisorMonitor — periodic checks
│                              (stagnation, vague notes, attempts, time vs.
│                              complexity), proactive INTERVENE / CANCEL_AND_RESTART
├── entry.py                 # run_apex(task, ...) — single user-facing entry point;
│                              flips use_engine=True; honours APEX_TASK_TIMEOUT_SECONDS;
│                              injects token_usage into the returned dict
└── utils/
    ├── client.py            # build_apex_client — backend dispatcher
    │                          (APEX_BACKEND=openai|anthropic, default openai).
    │                          Returns whichever adapter is active; both expose
    │                          the same Anthropic-shaped surface.
    ├── openai_client.py     # OpenAIChatClient + build_openai_client —
    │                          openai SDK adapter. Anthropic-shaped surface
    │                          (messages.create) on top of chat.completions.create.
    │                          STREAM-ONLY: stream=True + stream_options.
    │                          Drains chunks; reads usage from terminal chunk.
    │                          Uses max_completion_tokens.
    ├── anthropic_client.py  # AnthropicStreamClient + build_anthropic_client —
    │                          anthropic SDK adapter. Forces stream=True under
    │                          the hood (drains stream.text_stream, returns
    │                          stream.get_final_message()) so the call hits the
    │                          proxy's streaming endpoint — only path that
    │                          stays available when the sync pool is exhausted.
    │                          Native Message shape already matches BaseAgent's
    │                          _extract_text / _record_token_usage expectations.
    ├── json_parsing.py      # extract_json_object — tolerant parser
    │                          (fences, prose preamble, trailing commas).
    ├── logger.py            # ApexLogger + get_logger / log_message (loguru)
    └── model_selector.py    # ModelSelector class (complexity → model id);
                               per-backend per-tier env-var overrides.
├── tools/                   # Phase 9 — opt-in tool execution layer for Workers
│   ├── __init__.py          # public API: Tool, ToolCall, ToolResult,
│   │                          ToolRegistry, WorkspaceRoot, parse_worker_response
│   ├── base.py              # Tool protocol + ToolCall/ToolResult dataclasses
│   ├── workspace.py         # WorkspaceRoot path-safety boundary; rejects
│   │                          paths that escape the configured root
│   ├── parser.py            # parse_worker_response — distinguishes tool_call
│   │                          from final answer; tolerant via extract_json_object
│   ├── registry.py          # ToolRegistry: name lookup, runs calls, truncates
│   │                          output, renders catalogue for the Worker prompt
│   └── builtins/            # v1 read-only tools + v2 security/analysis
│       ├── _subprocess.py   # private helper: run_command_json with timeout,
│       │                      env sanitisation (no secrets leak), JSON parse
│       ├── read_file.py     # read_file(path) — text only, refuses binary, 200KB cap
│       ├── list_directory.py# list_directory(path) — entries with trailing '/'
│       ├── search_text.py   # search_text(pattern, path, max_results) — pure-Python
│       │                      regex walk; skips .git/.venv/node_modules etc.
│       ├── run_bandit.py    # run_bandit(path) — bandit -r path -f json (security)
│       ├── run_ruff.py      # run_ruff(path) — ruff check --output-format json --no-fix
│       ├── run_pip_audit.py # run_pip_audit(requirements_path) — PyPA CVE scan,
│       │                      network call, 180 s timeout
│       ├── _search_providers.py  # Phase 10.3 — Tavily / Brave / DDG providers
│       │                      under one Protocol; select_provider() picks by env var
│       ├── web_search.py    # web_search(query, max_results) — second network-
│       │                      calling tool after pip-audit; 15 s per-request
│       ├── write_file.py    # Phase 13 — write_file(path, content, overwrite).
│       │                      Atomic via tempfile+rename, 200KB cap, refuses
│       │                      overwrite by default, workspace-anchored.
│       └── create_directory.py  # Phase 13 — create_directory(path). Idempotent
│                              mkdir -p; refuses if path exists as regular file.

scripts/local_smoke.py       # Manual end-to-end check (prints backend, URL,
                              # token usage)
docs/protocols.md            # Protocol reference (canonical flows)
OPERATIONS.md                # Operator runbook for the documented failure modes
tests/test_phase1_complete.py        # Phase 1 acceptance
tests/unit/test_phase2_complete.py   # Phase 2 acceptance + token aggregator
tests/unit/test_phase3_complete.py   # Phase 3 acceptance + APEX_MAX_TOKENS + token wiring
tests/unit/test_phase4_complete.py   # Phase 4 acceptance + tracker quarantine
tests/unit/test_phase5_complete.py   # Phase 5 acceptance + monitor signals + timeout
tests/unit/test_openai_client.py     # OpenAI adapter + ModelSelector multi-tier
tests/unit/test_anthropic_client.py  # Anthropic stream adapter + backend dispatcher
                                     # + ModelSelector under APEX_BACKEND=anthropic
tests/unit/test_tools.py             # Phase 9 — tool layer: WorkspaceRoot path
                                     # safety, builtins, ToolRegistry, parser,
                                     # Worker tool-call loop integration + MAX cap
tests/unit/test_honesty_extensions.py # Phase 10.0 — citations, confidence chain,
                                     # calibration buckets
tests/unit/test_security_tools.py    # Phase 10.1 — bandit/ruff/pip-audit with
                                     # mocked subprocess; binary-not-installed,
                                     # timeout, non-JSON, env-secret leakage paths
tests/unit/test_red_team.py          # Phase 10.2 — derive_verdict edge cases,
                                     # RedTeam.review parse + fallback,
                                     # supervisor integration approve/reject paths,
                                     # legacy-path-unaffected guarantee
tests/unit/test_web_search.py        # Phase 10.3 — provider selection, request
                                     # shapes, response parsing, network-error
                                     # paths, DDG redirect-URL unwrap, output rendering
tests/unit/test_salience.py          # Phase 11 — capacity resolution, jaccard
                                     # ranking, supervisor-approval bonus,
                                     # recency boost, slack reallocation,
                                     # determinism at fixed-now
tests/unit/test_write_tools.py       # Phase 13 — write_file (atomic, refuse-
                                     # overwrite, size cap, escape rejection,
                                     # parent auto-create), create_directory
                                     # (idempotent, file-conflict), registry
                                     # opt-in via include_writes
pyproject.toml               # Editable install config; package name "apex"
requirements.txt             # openai, anthropic, pydantic, loguru, pytest, pytest-asyncio, python-dotenv
```

## Architectural rules that hold across phases

### Foundations

- **Pydantic v2 with `extra="forbid"`** — schemas are tight; unknown fields are bugs.
- **Enums inherit from `(str, Enum)`** — JSON serialization is free, comparisons against bare strings work.
- **Timestamps are naive UTC** — they must compose with `datetime.utcnow()` in callers without `TypeError`.
- **Messages are immutable (`frozen=True`)** — produce variants with `model_copy(update={...})`; never mutate. Memory snapshots (`AgentSnapshot`, `TaskSnapshot`) are mutable on purpose because `ActiveMemory` rewrites them in place.
- **`MessageBus` is `RLock`-guarded** and callback exceptions are caught & logged via the stdlib `logging` module (the bus does not import `apex.utils` to avoid layering inversions). Same convention applies to `decision_tracker.py` and `institutional_memory.py`.
- **Model IDs live only in `model_selector.py`** — never hardcode model strings at call sites; route through `ModelSelector.select_model(complexity)`.
- **Public API surface for messages**: `BaseMessage`, `TaskAssignment`, `StatusUpdate`, `DependencyBlock`, `Intervention`, `TaskResult`, `DelegationRequest`. Add new kinds rather than redefining these. Decode untyped payloads with `BaseMessage.from_dict(...)` — it dispatches via `MESSAGE_TYPE_REGISTRY`.
- **`TaskAssignment.context` is a dict**, **`Intervention.urgency` is a free-form string** — both checked by the Phase 1 acceptance suite.

### Memory & blackboard

- **Blackboard is the single entry point for memory** — agents go through `Blackboard`, not the three layers directly. Anything written to memory must also be retrievable from a *fresh* `Blackboard(storage_path)` instance over the same `.apex/` directory; the Phase 2 suite enforces this round-trip.
- **Never invent in institutional queries** — when `InstitutionalMemoryStore` has no relevant stories, helpers return `{}` / `[]` rather than fabricating guidance.
- **Task closure goes through `agent_complete` / `agent_fail`** — both verify the caller is the task's `assigned_to` (or that no owner is set) and raise `PermissionError` otherwise. `agent_fail` is the symmetric path for failures and feeds `tasks_failed` / `success` in `ExecutionSummary`.
- **`Blackboard.close_execution` clears active memory in place** (`self.active.clear()`), it does NOT replace the instance. References cached by agents (`bb.active`) stay valid across executions. Right before `clear`, the close path **snapshots `_last_token_usage`** so callers can read it after.
- **Decisions go through the façade**: call `Blackboard.record_decision(record)` rather than `bb.active.record_decision(...)`.
- **`detect_deadlock` ignores closed tasks** (COMPLETED, CANCELLED, FAILED) and references to them. A supervisor cancelling half a cycle resolves it instantly.
- **Corruption quarantine, never silent loss**: `DecisionTracker` and `InstitutionalMemoryStore` rename a corrupt JSON file to `<file>.corrupt-<timestamp>` before falling back to an empty store. A `WARNING` is always logged. `OPERATIONS.md` documents the recovery flow.
- **`AgentStory.what_worked` keeps every lesson, not just the first.** `Blackboard._finalise_agent` joins `lessons` with newlines into a single bullet list rather than taking `lessons[0]`. Without this, the institutional memory was learning whatever the model happened to mention first — "minor typo fixed" outranking "architecture sound" by sheer ordering luck.
- **`ExecutionHistory` runs in SQLite WAL mode** with `PRAGMA busy_timeout=5000` per connection and a 3-attempt retry on transient `OperationalError: database is locked`. This handles the common case of two `run_apex` processes sharing a `storage_path` cleanly. Every SQLite operation goes through `self._connect()` (applies the timeout) and `self._with_retry()` (handles lock contention). Non-lock `OperationalError` (e.g. SQL syntax bugs) is NOT retried — that would mask real bugs.

### Anti-loop and budget caps

- **Anti-loop is absolute**: a task may be attempted at most `ActiveMemory.MAX_ATTEMPTS` (3) times across all agents. The first thing `Worker.execute` does is `bb.active.attempt_task(task_id, agent_id)` — if it returns `False`, the worker returns a `FAILED` `TaskResult` with `reason="MAX_ATTEMPTS_REACHED"` *without invoking the model*. The Supervisor checks `get_attempts() < MAX_ATTEMPTS` before creating a retry worker.
- **`_call_api` retries** up to 3 attempts total (1 initial + 2 retries) with exponential backoff, then raises `AgentAPIError`. This is API-level retry, **distinct** from the task-level anti-loop cap.
- **`MAX_DELEGATION_DEPTH = 3`** caps recursive delegation pyramids in both sync `_dispatch_part` and async `_run_delegated_batch_async`.
- **`MAX_INTERVENE_BEFORE_CANCEL = 5`** is the monitor's fail-safe — escalates to `CANCEL_AND_RESTART` after that many consecutive INTERVENE-grade ticks even if confidence never reached 0.9.
- **`APEX_MAX_TOKENS` ceiling** (env var, default unset) clamps every agent's `max_tokens` at construction time via `_apply_max_tokens_ceiling`. Useful when the proxy or account has a per-request cap below the role defaults.
- **`APEX_TASK_TIMEOUT_SECONDS` wall-clock timeout** (env var, default unset) wraps `orchestrator.run_async` with `asyncio.wait_for`. On timeout `run_apex` returns `{"error": "...", "partial": True, "timeout": True}` and seals the blackboard. Default behaviour without the env var is the project's original "tasks take the time they need".
- **`ParallelExecutor.MAX_CONCURRENT_DEFAULT = 10`** caps how many worker/supervisor pairs hit the model at once. The semaphore is **per-executor**.

### Agents and execution

- **`run_apex` always returns a dict**, never raises. Errors land in `{"error": "...", "partial": True}`. Token usage from the run is always exposed under `result["token_usage"]` (snapshotted before close). The orchestrator's `run_async` calls `close_execution` in a `finally` block so the blackboard is always sealed.
- **Workers do not lie about persistence.** If `self.complete(...)` or `self.delegate(...)` raises ``KeyError`` / ``PermissionError`` (auth check, missing task, state inconsistency), the worker returns ``status=FAILED`` with ``output["_persistence_error"]`` populated — **not** ``COMPLETED``. The orchestrator must never trust an unpersisted "success" result. The legacy ``_fail_and_result`` path is the exception (already FAILED, log-and-continue is fine).
- **Anti-loop path still binds the snapshot.** When `Worker.execute` short-circuits on `attempt_task() == False` (MAX_ATTEMPTS reached), it still calls `self.checkin(task_id, ...)` before returning the FAILED result. Otherwise the active memory holds an orphan agent with `task_id=None` and the supervisor monitor cannot tell which task that worker was on.
- **Malformed `self_evaluation` is treated as `ASK_SUPERVISOR`, not as "no signal".** `Supervisor._extract_self_eval` checks whether the field is *present* and falls back via `_malformed_self_eval_fallback` when the shape is wrong. Workers that genuinely never self-evaluate (legacy Phase 3 path, no `self_evaluation` key at all) still produce ``None`` so the legacy review keeps working unchanged.
- **Agent factories register in the blackboard**. `create_worker / create_supervisor / create_orchestrator` each stamp an initial `AgentSnapshot` so `agent_complete` / `agent_fail` find a known agent.
- **Workers `checkin` themselves** with the real `task_id` as the first thing after passing the attempt-task fuse. This is what associates the factory's bare snapshot with a live task — without it, `bb.active.get_agent(...)` shows orphan workers.
- **Worker output must include `approach_used`** (one short sentence). The Worker stashes it in `metadata['approach']` before calling `complete()`, so the resulting `AgentStory.approach_used` is non-empty and the institutional memory actually learns.
- **Worker delegations go through `Blackboard.agent_delegate`**, not `agent_complete`. Same façade pattern (`BaseAgent.delegate`) and same auth checks (caller must be `assigned_to`).
- **Worker prompts include real prior knowledge**: `_execute_task` serialises up to 3 relevant `AgentStory` summaries (with `approach_used` and `what_worked`) and 5 `known_pitfalls` directly into the user message. The blackboard knowledge actually reaches the model.
- **Engine is opt-in via `use_engine` / explicit `coordinator`**. `create_orchestrator(use_engine=False)` (the factory default) keeps the legacy Phase 3 flow so older test suites still pass; `run_apex` flips it on. When `coordinator` is set, `Worker.execute` calls `coordinator.decide()` first, then `_execute_task`, then `coordinator.evaluate_and_recommend()`. The Worker bundles the resulting `SelfEvaluation` inside `result.output["self_evaluation"]` so the supervisor sees it.

### Engine: planning, decomposition, evaluation

- **Honesty-first prompts, with an essential-vs-polish rubric**: planner ("never fake certainty you do not have"), self-evaluator ("essential gap = cannot be used as-is; polish = could be better but is usable"), supervisor evaluator ("approve when essentials are met, even if not perfect; block only when something essential is missing"). Workers under-rate themselves; the supervisor's prompt explicitly says self-criticism is a signal, not the ceiling.
- **Confidence gates**: `confidence < 0.4` or `needs_clarification=True` → `ASK_CLARIFICATION`; `0.4 <= confidence < 0.6` → grey zone (deliver with caveat); `confidence >= 0.6` → confident delivery. Constants live in `apex.engine.planner`.
- **Decomposition is capped at 4 subtasks per call** (`MAX_SUBTASKS`); if the task does not split into independent natural parts, the decomposer returns ONE subtask containing the whole task — never split for convenience.
- **Self-eval `RETRY` recommendation triggers ONE in-process retry within the same Worker** (does not consume a new `attempt_task` slot — that slot belongs to the Worker, not the API call). After the in-process retry, the Worker delivers regardless of the second self-eval. The internal RETRY path re-records `approach_used` so the eventual `AgentStory` reflects what was actually delivered.
- **Supervisor branches by `SupervisorVerdict`**: `APPROVED` → return result; `NEEDS_REVISION` / `REJECT_AND_RETRY` → intervene + new worker (subject to `MAX_ATTEMPTS`); `ESCALATE` → bubble up. Worker self-evaluations flagged `DELIVER_WITH_CAVEAT` or `ASK_SUPERVISOR` trigger an *early* `INTERVENE` decision before the formal review.
- **Supervisor feedback reaches the retry worker.** When `_engine_review` produces a NEEDS_REVISION verdict it returns a 3-tuple `(final, next_worker, retry_context)` where `retry_context` carries the supervisor's gaps. The `oversee` loop merges that context into the next iteration's assignment via `_augment_assignment_for_retry` (frozen-safe `model_copy`). `Worker._execute_task` then carves the retry keys out of `assignment.context` and renders them as a dedicated `PRIOR SUPERVISOR FEEDBACK` block in the user prompt — the gaps explicitly tell the new worker what to fix. Without this propagation, retries replay the original assignment and reproduce the rejected output, burning through `MAX_ATTEMPTS` with no improvement.
- **`DecisionTracker` persists at `<storage>/decision_outcomes.json`**. `get_decision_quality_stats` returns `{}` until ≥5 outcomes are recorded, then exposes per-type success rates plus an `improving` / `stable` / `declining` trend.
- **The plan reaches the executor**: `Worker._execute_task(plan=...)` serialises `plan.steps` and `plan.assumptions` into the user prompt. Without this, the planner's output was paid for and discarded.
- **`evaluate_and_recommend` always records `was_correct=None`**. A worker recommending DELIVER is its *own* assessment, not proof. Only the supervisor's verdict (`SUPERVISOR_REVIEW` outcomes) can mark `was_correct=True`. This keeps the decision-quality stats grounded in ground truth, not self-reports.
- **`BaseAgent._engine_api_caller`** is the single adapter every concrete agent uses to feed the engine. Worker / Supervisor / Orchestrator inherit it — there's no per-class duplicate.

### Security & analysis tools (Phase 10.1)

- **Three new builtins via subprocess**: `run_bandit` (Python security), `run_ruff` (static analysis), `run_pip_audit` (dependency CVEs). All registered in `build_default_registry`; the Phase 9 opt-in (``APEX_TOOLS_ENABLED``) is unchanged — when tools are off, none of these are exposed.
- **Subprocess plumbing lives in ``apex/tools/builtins/_subprocess.py``**. ``run_command_json`` enforces the contract every analysis tool needs: binary lookup via ``shutil.which`` (clean "not installed" message if missing), hard timeout (``DEFAULT_TIMEOUT_SECONDS=90``), ``stdin=DEVNULL``, sanitised env (only ``PATH``/``PATHEXT``/``SystemRoot``/``TEMP``/``TMP``/``HOME``/``USERPROFILE`` are forwarded — secrets like ``APEX_OPENAI_API_KEY``, ``ANTHROPIC_API_KEY`` are NOT inherited).
- **Exit code is NOT a failure signal.** ``bandit`` exits 1 when it finds issues, ``ruff`` exits 1 when it reports diagnostics — those are *expected* outcomes, not crashes. The helper parses stdout first and only treats unparseable JSON / timeout / OSError as failures.
- **No ``--fix`` mode, ever.** ``run_ruff`` invokes ``ruff check --no-fix`` explicitly. v2 may add a separate ``run_ruff_fix`` tool gated behind a write-tools flag, but the v1 contract is read-only.
- **pip-audit is the one network-calling tool.** The PyPA Advisory Database is fetched from ``pypi.org`` during the scan; this changes the threat model versus the purely-local file tools. Documented in the tool's ``description`` and in ``OPERATIONS.md``. Operators concerned about hermetic runs build their registry without ``RUN_PIP_AUDIT``.
- **Findings are formatted, not raw-dumped.** Each tool renders its JSON output as compact bulleted text (file:line, rule code, severity, message) with a per-tool cap (``50`` for bandit/pip-audit, ``80`` for ruff). Raw JSON would balloon model context; semantic truncation lets the worker re-call with a narrower scope when needed.

### Write capability (Phase 13)

- **Two builtins**: ``write_file(path, content, overwrite=False)`` and ``create_directory(path)``. Both anchored to ``WorkspaceRoot`` — the same path-safety guarantee as read-only tools applies.
- **Separate opt-in from ``APEX_TOOLS_ENABLED``.** Even with tools turned on, the write tools are NOT in ``build_default_registry`` unless the caller passes ``include_writes=True`` (or sets ``APEX_WRITE_ENABLED=1`` / ``run_apex(enable_writes=True)``). Reading is a different trust level than writing — an operator might want bandit/ruff scans without granting an agent the ability to overwrite files. ``run_apex`` logs a WARNING when writes are enabled so the operator sees it.
- **Refuses to overwrite by default.** ``write_file`` returns ``ToolResult(ok=False)`` if the target exists. ``overwrite=True`` is required to replace existing files — explicit > implicit. The check happens before the tempfile is materialised so a refused overwrite leaves nothing on disk.
- **Atomic writes via tempfile+rename.** ``write_file`` writes to ``<target>.apex-tmp`` and calls ``Path.replace`` to swap. A crash mid-write leaves the existing file intact (or no file if it was new). Empty / leftover ``*.apex-tmp`` files are a sign of a failed write.
- **Text-only, 200 KB cap.** ``content`` must be a Python ``str``; bytes are refused (binary writes are out of scope for v1). Content larger than 200 KB is rejected — workers should split into multiple files instead.
- **No append, no delete.** v1 deliberately omits these. Append is replaced by a single ``write_file(overwrite=True)`` with the full new content. Delete is deferred — destructive operations need their own threat model.
- **``create_directory`` is idempotent.** Creating an existing directory returns ``ok=True`` with "already exists". A regular file at the same path is refused so the worker doesn't accidentally clobber a file by misnaming a directory.

### Salience-gated workspace context (Phase 11)

- **GWT-inspired, not GWT-pretending.** The Worker's prior-knowledge bundle from ``Blackboard.what_do_i_know_about`` is filtered through ``apex.memory.salience.rank_workspace_items`` before being formatted into the prompt. The filter ranks each story / pitfall by ``jaccard(task, item) × (1 + recency_boost) × (1 + approved_bonus)`` and trims to ``APEX_WORKSPACE_CAPACITY`` (default 7 — the classical Miller's bound that GWT references). **APEX is not conscious; this is a token-cost-and-focus optimisation that happens to align with the bottleneck principle of Baars / Dehaene / Bengio.**
- **Capacity is configurable per run.** Set ``APEX_WORKSPACE_CAPACITY`` to a higher number for knowledge-heavy investigations or to a lower number when running on a token budget. Values below ``MIN_CAPACITY = 2`` are clamped — below that the worker is effectively cold and there's no reason to run salience filtering.
- **Stories and pitfalls share the budget proportionally.** Default split at cap=7 is 4 stories + 3 pitfalls. When one side has fewer items than its budget, the slack reallocates to the other side — a worker on a task with no relevant pitfalls still gets a full 7 items of stories.
- **Slack reallocation is deterministic.** Identical inputs at a fixed ``now`` produce identical orderings; the salience scores are logged at DEBUG so an operator can replay the decision and tune the capacity.
- **Honesty contract preserved.** ``guidance`` from institutional memory is passed through untouched (it's already a per-task summary, not a list to filter). Items with no relevance and no recency / approval signal still earn a tiny floor score so they are tie-broken by insertion order rather than reordered randomly.
- **What this is NOT:** an "ignition event" mechanism, a within-execution broadcast layer, or a "consciousness" implementation. Those are separate, possibly-future phases (11.B candidate). Phase 11 is intentionally narrow — the smallest engineering primitive that captures the GWT bottleneck idea, with clear boundaries.

### Web search (Phase 10.3)

- **Pluggable providers behind one tool surface.** ``web_search(query, max_results)`` calls one of three backends — Tavily, Brave, or DuckDuckGo HTML — selected by env-var presence. Priority: Tavily > Brave > DDG. ``APEX_SEARCH_PROVIDER`` forces a specific provider regardless of priority.
- **Stdlib only.** Implementation lives in :mod:`apex.tools.builtins._search_providers` and uses :mod:`urllib.request` — no new runtime dependency. Standard ``HTTP_PROXY`` / ``HTTPS_PROXY`` env vars are honoured natively. HTTPS verification is ON by default.
- **Network-call disclosure.** Tool description starts with ``NETWORK CALL`` so the model is aware (matters for honesty / threat-model reasoning); 15 s per-request timeout so a slow provider fails fast.
- **No-key fallback is brittle.** ``_DuckDuckGoProvider`` scrapes ``html.duckduckgo.com`` with a regex pair — if DDG changes its markup, the provider returns ``[]`` plus a warning log; the tool surface stays the same so the rest of APEX is unaffected. Use Tavily or Brave for production.
- **Citations: the URL is the source, not the snippet.** When the worker cites a search result it must reference the URL (``ref: "https://..."``), and the prompt makes clear that snippets are summaries, not authoritative quotes. The Red Team is expected to flag claims supported only by web_search citations as weaker than claims backed by ``read_file`` of a known-trusted source.
- **Bash is NOT in 10.3.** Arbitrary command execution on a headless multi-agent system is a footgun even with allowlists — deferred to Phase 10.4 (or never) with its own threat-model analysis. APEX prefers dedicated tools (``run_bandit``, ``run_ruff``, ``run_pip_audit``, ``web_search``, ...) over a generic ``run_bash``.

### Constructive Red Team (Phase 12 extends 10.2)

- **A finding without a fix cannot block delivery.** ``RedTeamFinding`` requires both ``evidence`` (Phase 10.2 honesty gate) AND ``fix_suggestion`` (Phase 12 constructive gate) for severity-≥-medium findings to count as blockers. ``derive_verdict`` enforces this — a critic that complains without telling the worker how to fix it is downgraded to advisory and cannot trigger NEEDS_REVISION. This was the engineering bug that produced the "ESCALATE spiral" failure mode in Phase 10.2.
- **Retry rendering is action-first.** ``gaps_for_supervisor_retry`` produces numbered, severity-ordered blocks: ``[red-team CRITICAL #1 — security]\n  ISSUE: ...\n  EVIDENCE: ...\n  FIX: ...``. The worker sees what to DO before what is wrong, in priority order.
- **Iteration awareness in the prompt.** ``RedTeam.review(attempt_number, max_attempts)`` propagates from ``Supervisor._engine_review`` so the prompt knows whether this is attempt 1, 2, or final. On non-final retries the prompt asks the model to compare findings against prior rejections (severity should drop if the worker improved). On the final attempt the prompt switches to APPROVED-with-caveat unless a critical/high blocker exists — a finite ESCALATE spiral is worse than a delivery with documented gaps.
- **Verdict still recomputed from findings.** ``derive_verdict`` is the source of truth, not the model's claim — Phase 12 just adds the fix_suggestion gate to the existing evidence gate. Both honesty gates compose: a model that fishes for importance with no evidence OR with no actionable fix gets its verdict overridden.

### Red Team (Phase 10.2)

- **Adversarial second reviewer.** When ``APEX_RED_TEAM_ENABLED=1`` (or ``run_apex(enable_red_team=True)``), every supervisor receives a ``red_team_factory``. After the supervisor's ``APPROVED`` verdict, ``Supervisor._run_red_team`` builds a fresh ``RedTeam`` and calls ``review`` once. A red-team ``REJECTED`` flips the supervisor's verdict to ``NEEDS_REVISION`` with red-team gaps merged into ``evaluation.gaps``; the existing retry path picks it up (subject to ``MAX_ATTEMPTS=3`` on the worker).
- **Verdict is recomputed from findings.** ``derive_verdict`` ignores the ``verdict`` field the model emits and computes ``REJECTED`` iff at least one finding has severity ``critical``/``high``/``medium`` AND non-empty ``evidence``. A finding with no evidence cannot block — this is the honesty gate that prevents fishing-for-importance rejections from slipping through.
- **Asymmetric prompts vs the supervisor.** Where the supervisor's mandate is "approve when essentials are met", the Red Team's is "find what breaks". The two opposing biases form a two-reviewer-with-opposing-incentives gate: output ships only when both approve.
- **Failure-open semantics on infra failure.** A Red Team that crashes (parse error, API exhaustion, factory exception) returns a synthetic ``APPROVED`` evaluation with one ``info``-severity finding noting the failure. A red team that blocks on its own crash would silently kill legitimate deliveries — that is the worst-case behaviour for an adversarial reviewer, so we deliberately fail open and surface the failure in the report instead.
- **Findings flow into the same retry channel as supervisor gaps.** ``RedTeamEvaluation.gaps_for_supervisor_retry`` renders blocking findings as ``[red-team <severity> — <category>] <description> (evidence: <ref>)`` strings; these get appended to ``SupervisorEvaluation.gaps``, which propagates via ``supervisor_feedback`` into the worker's ``PRIOR SUPERVISOR FEEDBACK`` block. The worker sees red-team and supervisor gaps in one place.
- **Red Team runs on the POWERFUL tier** (``ModelSelector.select_model(TaskComplexity.COMPLEX)``). Adversarial review needs to reason carefully across security, citations, and silent regressions; a weak model produces shallow nitpicks that miss real issues. Per-role ceiling: ``RED_TEAM_DEFAULT_MAX_TOKENS = 1200`` (its output is structured findings, not free-form essays).
- **Red Team is opt-in only.** Without the env var or kwarg, the supervisor's ``red_team_factory`` stays ``None`` and the supervisor flow is identical to the pre-Phase-10.2 baseline. The 409 prior tests rely on this — never silently activate.

### Honesty extensions (Phase 10.0)

- **Citations are required when tools are enabled.** The worker prompt in ``Worker._execute_with_tools`` instructs the model to include a ``citations`` list in its final answer: every concrete factual claim must be tied to a source (a tool name + reference like ``"apex/agents/factory.py:44"``, or ``"model_prior"`` if it came from training). Claims that cannot be backed must be removed, not invented. When tools are not wired in, the legacy single-shot prompt is unchanged — citations are noise without tools.
- **Confidence chain in every final result.** ``Orchestrator._build_confidence_chain`` collects three things at synthesis time: the planner's confidence (captured during ``_analyze_task_with_engine``), each delegated part's worker self-evaluation confidence, and the supervisor's terminal status. Surfaces under ``result["confidence_chain"]``. **Missing data is left as ``None``, never padded.** A consumer can tell at a glance whether to trust the result or treat it as caveated.
- **Calibration buckets** are computed by ``DecisionTracker.get_calibration``. Outcomes that have both a recorded ``confidence`` and a known ``was_correct`` are grouped into four bands (``low``, ``medium_lo``, ``medium_hi``, ``high``); each band reports the empirical success rate. Buckets with fewer than ``min_per_bucket=3`` evaluated entries return ``success_rate=None`` so a 2/2 streak can't masquerade as 100 %. Returns ``{}`` entirely when no confidence-tagged outcome exists — absence of data is reported as such.
- **Confidence is recorded on outcomes, not invented.** ``DecisionOutcome.confidence`` is ``Optional[float]``. ``Coordinator.evaluate_and_recommend`` passes ``SelfEvaluation.confidence_score``; ``Coordinator.supervisor_review`` passes ``SupervisorEvaluation.quality_score``. Any future call site that does not have a confidence number must pass ``None`` rather than a placeholder — calibration excludes those entries instead of treating "unknown" as "0.5".

### Tool execution (Phase 9)

- **Tools are opt-in** via ``APEX_TOOLS_ENABLED=1`` or ``run_apex(enable_tools=True)``. With the env var unset and the kwarg absent, every Worker stays in its Phase 3-8 single-shot mode and the 351 prior tests keep passing unchanged.
- **Only Workers use tools.** The orchestrator and supervisor have no tool access by design — orchestrator analyses + synthesises, supervisor judges. Letting them call tools would dissolve the role separation the rest of the system relies on.
- **Phase 9 short-circuit**: when a tool registry is wired in, ``Orchestrator._analyze_task_with_engine`` never returns ``own_part``. Even on engine ``EXECUTE_ALONE`` it delegates the whole task as a single subtask so a Worker (with tools) handles it. Without this, ``own_part`` runs in the orchestrator (which has no tools) and produces an honest-but-useless "I cannot read files" answer.
- **Manual JSON tool-calling**, not native function-calling. The Worker emits ``{"tool_call": {"tool": "<name>", "args": {...}}}`` inside a ``json`` fenced block; ``parse_worker_response`` distinguishes it from a final ``{"result": ..., "approach_used": ..., "lessons_learned": ...}``. This keeps the OpenAI ↔ Anthropic surface symmetric — both backends parse the same shape.
- **Tool loop is in ``Worker._execute_with_tools``** (legacy single-shot path is unchanged when ``tool_registry is None``). The loop:
  1. Sends the user message + tool catalogue.
  2. Receives a model turn.
  3. If tool_call → run via ``ToolRegistry``, append result as next user turn.
  4. If final → return.
  5. If parse error → degrade to ``{"output": raw, "structured": False}``.
- **Hard caps**: ``MAX_TOOL_CALLS_PER_TASK = 10`` (in ``apex.agents.worker``) — the Worker may run at most ten tools in one ``_execute_task``. After the cap is hit the Worker still gets one more model turn to emit a final answer with the "deliver now" instruction; the loop bound is ``MAX_TOOL_CALLS_PER_TASK + 2`` iterations to leave room for that final exchange.
- **Workspace boundary** — every tool resolves caller-supplied paths through ``WorkspaceRoot.resolve``. The single guarantee: a path either resolves inside the configured root or the call is refused with ``WorkspaceSecurityError``. This catches ``..`` traversal, absolute paths outside the root, and symlinks pointing out.
- **Output truncation** — ``ToolRegistry`` clips any tool output longer than ``DEFAULT_MAX_OUTPUT_BYTES = 4000`` and sets ``ToolResult.truncated=True`` so the worker can decide to re-call with a narrower scope.
- **Tools never raise to the Worker** — exceptions inside a tool become ``ToolResult(ok=False, output="...")`` so the Worker stays in the loop and can recover. ``WorkspaceSecurityError`` and ``ToolError`` are normalised by the registry; unexpected exceptions are caught with ``logger.exception`` and surfaced as a user-readable error.
- **Built-in v1 tools are READ-ONLY by construction.** ``read_file`` rejects binary files (null-byte heuristic) and oversized files (>200 KB). ``list_directory`` returns entries with a trailing ``/`` for directories so the model can navigate without a second probe. ``search_text`` uses pure-Python ``re`` (no shell), skips ``.git`` / ``.venv`` / ``node_modules`` / ``__pycache__`` / ``dist`` / ``build`` / ``.apex``, and skips files >1 MB.
- **Adding a new tool**: subclass nothing — implement the ``Tool`` protocol (a class with ``name``, ``description``, ``schema``, ``run(args, *, workspace)``) and pass it to ``ToolRegistry`` at construction. Tools must NOT keep state across calls; every workspace and runtime context is passed in per ``run``.

### Async, parallelism, monitoring

- **Async parallelism is opt-in via `run_async` / `oversee_async` / `execute_async`** — the sync methods (`run`, `oversee`, `execute`) still work and are still tested. `entry.run_apex` flips production over by calling `asyncio.run(orchestrator.run_async(...))`; the public `run_apex` signature stays sync.
- **`asyncio.to_thread` wraps the sync OpenAI SDK** — APEX never re-implements the model I/O loop. `_call_api_async` and `execute_async` push the sync flow onto a worker thread so the event loop drives many agents simultaneously.
- **Delegation is recursive in BOTH paths**: the sync `Orchestrator._dispatch_part` and the async `Orchestrator._run_delegated_batch_async` both expand `TaskResult.status=DELEGATED` into a sub-team that's dispatched in turn. Capped at `MAX_DELEGATION_DEPTH = 3`. Each level still respects the per-task `MAX_ATTEMPTS=3` fuse.
- **Agents that wait for dependencies do useful work meanwhile** via `BaseAgent._prepare_while_waiting`. `ParallelExecutor.run_with_dependencies` calls it in parallel with the upstream wait; whatever the agent prepared is merged into the prompt under a `PREPARED WHILE WAITING` section by `Worker._execute_task`.
- **`run_with_dependencies` validates the DAG up-front** — a cyclic graph raises `ValueError` *before* any worker is constructed. Without this guard, every worker would silently `await` a never-firing event.
- **`SupervisorMonitor` is the supervisor's "olfato"** — runs concurrently with `oversee_async`'s worker, polls the blackboard on a 3 s cadence by default, accumulates signals (stagnation, vague notes, multiple attempts, time-vs-complexity overrun) and decides between WAIT / INTERVENE / CANCEL_AND_RESTART. The heuristic is deterministic and does not call the API.
- **Cancelled workers stop at the next API boundary** via `BaseAgent._cancel_event` (a `threading.Event`). The supervisor's monitor path attaches the event before launching the worker thread; on `CANCEL_AND_RESTART` it sets the event so the worker raises `WorkerCancelled` at its next `_call_api` check.
- **Sibling-failure decisions go through `Supervisor.decide_on_sibling_failure`** — `CANCEL_ALL` when surviving tasks depend on the failed one (via `parent_task_id` chain or `context["depends_on"]`); `CONTINUE` otherwise. `REDIRECT` is reserved.
- **`_run_supervisor` propagates `worker_factory`** to `Supervisor.oversee_async` / `oversee`. Without this propagation, `NEEDS_REVISION` verdicts escalate with `"no worker factory; cannot retry"` instead of spawning a retry worker. The executor wraps the per-task factory in a no-arg closure (`lambda a=assignment: worker_factory(a)`) to match the supervisor's `Callable[[], Any]` signature.
- **`Supervisor.oversee` accepts `prepared_context`** so the sync fallback branch in `ParallelExecutor._run_supervisor` no longer drops it on the floor.
- **Async methods live inside the class body**, not as module-level attachments. `Supervisor.oversee_async`, `Orchestrator.run_async`, `Orchestrator._resolve_contradiction` are real methods — IDEs, mypy and subclass override all work normally.
- **Console progress comes from `_print_progress_event`** — one short ASCII-only line per `ProgressEvent`, written via `print()` so it doesn't tangle with the structured logger. Markers: `[start]`, `[done]`, `[fail]`, `[wait]`, `[resolved]`, `[interv]`, `[!]`, `[->]`, `[batch]`.

### Model client, JSON parsing, observability

- **The OpenAI adapter uses `max_completion_tokens`**, not the legacy `max_tokens`. Modern OpenAI models (gpt-4o*, gpt-4.1*, reasoning models) reject the legacy name. The adapter exposes `response.usage` as a `_Usage` dataclass — `BaseAgent._record_token_usage` forwards it to `Blackboard.record_token_usage` after every successful call so cost is observable per-execution.
- **`extract_json_object` is the single source of truth for parsing model output** (`apex/utils/json_parsing.py`). Strips outermost ``` ``` ``` fences, finds the first balanced `{ ... }` via a brace counter that respects strings, removes trailing commas. Used by `BaseAgent._parse_json_response`, `TaskPlanner._parse_json`, `TaskDecomposer._parse_json`, `ResultEvaluator._parse_json`. Returns `None` only when every candidate fails; callers wrap in `{"raw": text, "parse_error": True}`.
- **Synthesis retries once with a strict prompt** if the first response cannot be parsed. `Orchestrator._synthesize_results` calls `_retry_synthesis_strict` with a system prompt that explicitly forbids fences, prose preamble, and triple-quoted strings. Only if BOTH attempts fail does the orchestrator return the degraded `{"status": "ok", "summary": "Synthesis returned non-JSON.", "raw": ..., "raw_retry": ..., "parts": ...}` payload — both raws preserved for forensics.
- **Token usage is observable per-execution**: `Blackboard.get_token_usage()` while running, `Blackboard.get_last_token_usage()` after `close_execution`. `run_apex` inserts the snapshot into the returned dict under `result["token_usage"]` (`{input, output, total, by_model}`). MagicMock-friendly: bare mocks without explicit `usage` are correctly counted as zero.

## Model and backend

APEX runs against the OpenAI Chat Completions API (or any
OpenAI-compatible proxy) via the `openai` SDK. The adapter in
`apex/utils/openai_client.py` exposes the Anthropic-shaped surface
(`client.messages.create(...) -> response.content[0].text`) so every
agent calls the same boundary regardless of provider.

### Tier → model

The active model id resolves on every call, so env-var changes take
effect immediately for the next agent constructed:

| Tier      | Default id        | Used for                       |
| --------- | ----------------- | ------------------------------ |
| FAST      | `gpt-4.1-nano`    | TRIVIAL, SIMPLE                |
| BALANCED  | `gpt-4.1-mini`    | MODERATE                       |
| POWERFUL  | `gpt-4.1`         | COMPLEX, CRITICAL              |

The gpt-4.1 family is **non-reasoning**: no hidden "thinking" tokens,
so the `max_completion_tokens` budget is spent entirely on visible
output and the supervisor never receives truncated answers caused by
the model burning its budget on internal reasoning.

Each `Worker` / `Supervisor` / `Orchestrator` is constructed with the
model that matches its task's complexity, so cheap tasks never land
on the expensive model and vice-versa.

Override priority (highest wins):

1. `APEX_MODEL` — universal pin; ignores tier and backend (useful for benchmarks).
2. Per-backend per-tier env var: `APEX_OPENAI_MODEL_FAST` / `..._BALANCED` / `..._POWERFUL` (or `APEX_ANTHROPIC_MODEL_FAST` / ... when on the Anthropic backend).
3. Per-backend legacy single override: `APEX_OPENAI_MODEL` or `APEX_ANTHROPIC_MODEL`.
4. The hard-coded default for the active backend's tier.

### Anthropic backend (Phase 8 — streaming-only)

Set `APEX_BACKEND=anthropic` to dispatch every call through
`apex/utils/anthropic_client.py`. The adapter forces streaming under
the hood: `messages.stream(...)` is opened, `text_stream` is drained,
and `get_final_message()` is returned — all callers above
`BaseAgent._call_api` see the same Anthropic-shaped response with
`content[0].text`, `stop_reason`, and `usage.input_tokens /
output_tokens`. No agent code changes.

| Tier | Default Claude model |
| --- | --- |
| FAST | `claude-haiku-4-5-20251001` |
| BALANCED | `claude-sonnet-4-6` |
| POWERFUL | `claude-opus-4-7` |

**Why streaming only.** The deployment proxy meters its quota only on
non-stream calls — Claude Code (the operator's own client) hits the
streaming endpoint exclusively, and that path stays available even
when the daily sync pool is exhausted. Pinning the Anthropic adapter
to streaming lets APEX share the same upstream pool that Claude Code
already uses.

### Operator env vars

Common (apply to both backends):

| Env var | Default | Effect |
|---|---|---|
| `APEX_BACKEND` | `openai` | Selects the active backend (`openai` or `anthropic`). |
| `APEX_MODEL` | unset | Universal pin; ignores tier and backend. |
| `APEX_MAX_TOKENS` | unset | Ceiling for every agent's `max_tokens` at construction. Useful for proxies / accounts with per-request caps. |
| `APEX_TASK_TIMEOUT_SECONDS` | unset | Wall-clock timeout for the root task. On timeout `run_apex` returns a structured `{"timeout": True, "partial": True, "error": ...}` dict. |
| `APEX_TOOLS_ENABLED` | unset (off) | Phase 9. When set to ``1``/``true``/``yes``/``on``, every Worker spawned in this run gets a default :class:`ToolRegistry` with the read-only builtins. Off by default — keeps the legacy single-shot Worker behaviour. The kwarg ``run_apex(enable_tools=True)`` overrides the env var. |
| `APEX_WORKSPACE_ROOT` | cwd | Phase 9. Directory the tools are allowed to read. Ignored when tools are disabled. The kwarg ``run_apex(workspace_path=...)`` overrides it. |
| `APEX_RED_TEAM_ENABLED` | unset (off) | Phase 10.2. When set to ``1``/``true``/``yes``/``on``, every Supervisor's APPROVED verdict is challenged by a Red Team adversarial review; a ``REJECTED`` red-team verdict routes back through ``NEEDS_REVISION`` (subject to ``MAX_ATTEMPTS``). The kwarg ``run_apex(enable_red_team=True)`` overrides the env var. |
| `APEX_TAVILY_API_KEY` | unset | Phase 10.3. When set, ``web_search`` uses Tavily as its provider (highest priority). |
| `APEX_BRAVE_API_KEY` | unset | Phase 10.3. When set (and no Tavily key), ``web_search`` uses Brave Search. |
| `APEX_SEARCH_PROVIDER` | unset | Phase 10.3. ``tavily``/``brave``/``ddg`` to force a specific provider. Without this env var, selection follows the priority Tavily > Brave > DDG. |
| `APEX_WORKSPACE_CAPACITY` | 7 | Phase 11. Total stories + pitfalls each Worker prompt receives, after salience ranking. Lower values cut tokens / sharpen focus; higher values give the worker more context. Clamped at 2 minimum. |
| `APEX_WRITE_ENABLED` | unset (off) | Phase 13. When set to ``1``/``true``/``yes``/``on`` AND tools are enabled, the registry exposes ``write_file`` and ``create_directory`` so workers can materialise files inside the workspace. Off by default — granting write capability is a separate trust decision from read-only tool access. The kwarg ``run_apex(enable_writes=True)`` overrides the env var. |

OpenAI backend (default):

| Env var | Default | Effect |
|---|---|---|
| `APEX_OPENAI_BASE_URL` | proxy baked in `openai_client.py` | Endpoint for the OpenAI-compatible API. |
| `APEX_OPENAI_API_KEY` | `"admin"` (proxy) | Bearer key. |
| `APEX_OPENAI_MODEL_FAST` / `_BALANCED` / `_POWERFUL` | tier defaults | Per-tier model override. |
| `APEX_OPENAI_MODEL` | unset | Legacy blanket override (replaces every OpenAI tier). |

Anthropic backend (`APEX_BACKEND=anthropic`):

| Env var | Default | Effect |
|---|---|---|
| `APEX_ANTHROPIC_BASE_URL` | deployment ngrok proxy `/anthropic` | Endpoint for the Anthropic API. Falls back to `ANTHROPIC_BASE_URL`. |
| `APEX_ANTHROPIC_API_KEY` | `"admin"` (proxy) | Bearer key. Falls back to `ANTHROPIC_API_KEY`. |
| `APEX_ANTHROPIC_MODEL_FAST` / `_BALANCED` / `_POWERFUL` | claude haiku / sonnet / opus | Per-tier model override. |
| `APEX_ANTHROPIC_MODEL` | unset | Legacy blanket override (replaces every Anthropic tier). |

### Configuration examples

```powershell
# OpenAI backend (default) — point at your proxy or api.openai.com
$env:APEX_OPENAI_BASE_URL = "https://api.openai.com/v1"
$env:APEX_OPENAI_API_KEY  = "sk-..."
$env:APEX_OPENAI_MODEL    = "gpt-4o"
$env:APEX_MAX_TOKENS      = "4000"   # if your account caps requests
$env:APEX_TASK_TIMEOUT_SECONDS = "300"  # 5 min wall-clock
python scripts/local_smoke.py

# Anthropic backend — use streaming through the deployment proxy
$env:APEX_BACKEND          = "anthropic"
$env:APEX_ANTHROPIC_API_KEY = "admin"          # proxy bearer
# APEX_ANTHROPIC_BASE_URL defaults to the proxy's /anthropic route.
python scripts/local_smoke.py "tu tarea aquí"

# Phase 9 — enable tools so Workers can read files in the workspace
$env:APEX_TOOLS_ENABLED    = "1"
$env:APEX_WORKSPACE_ROOT   = "C:\path\to\project"
python scripts/local_smoke.py "Lee X.py y reporta los valores de Y."

# Phase 10.2 — add adversarial Red Team review on top of tools
$env:APEX_RED_TEAM_ENABLED = "1"
python scripts/local_smoke.py "Audita la seguridad de src/ con bandit y reporta hallazgos."

# Phase 10.3 — give workers web search. Pick a provider:
$env:APEX_TAVILY_API_KEY = "tvly-..."  # AI-agent friendly, recommended
# or
$env:APEX_BRAVE_API_KEY  = "..."        # alternative
# or leave both unset to use the DuckDuckGo HTML fallback.
python scripts/local_smoke.py "Investiga las CVEs publicadas en 2026 para FastAPI."

# Phase 13 — let workers write files into the workspace.
$env:APEX_WRITE_ENABLED  = "1"
$env:APEX_WORKSPACE_ROOT = "C:\path\to\target-dir"
python scripts/local_smoke.py "Crea backend/main.py con un servidor FastAPI minimo."
```

Tests must continue to pass an explicit mock `client=...` (or use a
`MagicMock`'d SDK) — they never hit `build_openai_client` /
`build_anthropic_client` against a real server.

## Code conventions

- Python 3.11+ (developed on 3.13).
- Type hints on every signature.
- Docstrings on every public class and method.
- `pytest` for tests; the success bar is **every** acceptance suite passing 100% (currently Phase 1 + Phase 2 + Phase 3 + Phase 4 + Phase 5).
- `loguru` for logs (role-colored: orchestrator=blue, supervisor=yellow, worker=green).
- Async lives behind `*_async` methods; the sync versions are first-class peers, not legacy. Don't remove sync entry points.
- Use `asyncio.to_thread` to wrap the sync OpenAI SDK; never re-implement the I/O loop. Never use `time.sleep` in an async path — `asyncio.sleep` is the correct primitive.
- Keep dependencies to what is in `requirements.txt`.
- Edit existing files in preference to creating new ones.
- Do not write Markdown docs unless the user asks for them. (`OPERATIONS.md` exists because it was explicitly requested.)
- **Tests must never hit a real model API.** Pass a mock client via `client=...` (factories accept it) or build an `OpenAIChatClient` over a `MagicMock`'d `openai` SDK. The Phase 3 suite mocks `client.messages.create` end-to-end.
- **Per-role token budgets are named constants in `factory.py`**: `WORKER_DEFAULT_MAX_TOKENS = 4000`, `SUPERVISOR_DEFAULT_MAX_TOKENS = 1000`, `ORCHESTRATOR_DEFAULT_MAX_TOKENS = 8000`. Edit them there, not at call sites. They are ceilings, not targets — the model uses what it needs.
- **`logging` (stdlib), not `apex.utils.logger`, in core / engine / memory layers.** Avoids cyclic imports and matches the pattern already used by `MessageBus`. Only `apex.agents.*` and `apex.entry` use `ApexLogger` directly.

## How to verify the project still works

```powershell
pip install -e ".[dev]"
pytest tests/ -v --tb=short
# Manual end-to-end (hits the OpenAI proxy configured in apex/utils/openai_client.py):
python scripts/local_smoke.py
# Custom task:
python scripts/local_smoke.py "tu tarea aquí"
```

The acceptance suite is **489 tests**. Treat any failure as a
regression to fix before moving on. Phase 2-5 suites use `tmp_path`
exclusively — they do not touch the real `.apex/` directory, and both
the `openai` and `anthropic` SDKs are mocked everywhere so tests
never reach the network. Phase 5 tests rely on `pytest-asyncio` with
`asyncio_mode=auto` (set in `pyproject.toml`).

`scripts/local_smoke.py` prints the resulting dict plus a token-usage
breakdown by model — useful for spotting when tier routing did not
fire as expected (e.g. zero `gpt-4.1-nano` calls on a simple task
suggests the orchestrator handled it as `own_part` instead of
delegating).

## When something fails

`OPERATIONS.md` (in the repo root) is the operator runbook. It
documents — symptom-first, not component-first — what each failure
mode looks like and what to do:

- `result["timeout"] is True` → raise the timeout or split the task.
- `AgentAPIError` with `429` / `402` → quota / per-request cap.
- `result["summary"] == "Synthesis returned non-JSON."` → read `result["raw"]`; consider a stronger model.
- `status: FAILED, reason: "max attempts reached"` → token budget too tight or supervisor too strict for this task class.
- Quarantined `decision_outcomes.json.corrupt-*` / `institutional_memory.json.corrupt-*` → recovery from the quarantine file.
- SQLite `database is locked` → don't run two `run_apex` against the same `storage_path` simultaneously.

It also lists the hard caps APEX enforces and how to read
`bb.get_token_usage()` from outside `run_apex`.

## Communication style

- The user writes in Spanish — respond in Spanish.
- Code, identifiers, comments, docstrings, and log messages stay in English.
- Diffs should be clean, minimal, and avoid speculative abstractions.
- When in doubt about scope, prefer asking over building speculative features.
