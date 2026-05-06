# OPERATIONS — APEX runtime troubleshooting

Quick reference for the failure modes APEX is designed to survive but
that operators still need to know about. APEX never crashes — every
problem reported here will surface as a structured `dict` from
`run_apex` or as a `WARNING` in the logs.

---

## Symptoms by signal

### `result["timeout"] is True`

**Meaning.** `APEX_TASK_TIMEOUT_SECONDS` was set and the orchestrator
exceeded it. The task was cancelled mid-flight.

**What APEX did.** Returned
`{"error": "task timed out after Ns", "partial": True, "timeout": True}`,
called `Blackboard.close_execution` so the storage is sealed, and
left whatever partial state the agents had produced in
`<storage>/history/executions.db`.

**What to do.** Either raise the timeout, drop it (`unset
APEX_TASK_TIMEOUT_SECONDS`), or split the task into smaller chunks.
Inspect the partial decisions in
`<storage>/decision_outcomes.json` to see how far the engine got.

---

### `result["error"]` mentions "model call failed" or `AgentAPIError`

**Meaning.** The active backend client raised on every retry of a
single API call (3 attempts with exponential backoff).

**Common causes.**
1. `429 - You have exceeded your usage quota` — your proxy or API
   key is rate-limited / out of credit.
2. `402 - This request requires more credits` (OpenRouter free) —
   the request size is above your per-call cap. Set
   `APEX_MAX_TOKENS=4000` (or lower) so every agent stays under the
   cap.
3. `Invalid 'max_completion_tokens'` — the model expects a different
   parameter; check the proxy's allowlist for that model id.
4. Transient network blips — the 3-attempt retry usually masks them.
5. **Proxy returns HTTP 200 with body `{"error": "exceeded usage
   quota for ... api.anthropic.com for the day"}`** — the
   deployment proxy meters its sync pool separately from streaming.
   When sync is exhausted you can switch to the Anthropic streaming
   path (which the proxy keeps serving) by exporting
   `APEX_BACKEND=anthropic`. APEX's Anthropic adapter forces
   streaming under the hood, so it shares the same pool that Claude
   Code itself uses. Defaults are in `apex/utils/anthropic_client.py`.

**What to do.** Check the failing model id and the proxy's
allowlist. The `last_output` of each part is preserved on the
blackboard even when the synthesis call fails, so usable content
survives downstream.

---

### `result["summary"] == "Synthesis returned non-JSON."`

**Meaning.** The orchestrator's final synthesis call produced output
that the tolerant JSON parser
(`apex.utils.json_parsing.extract_json_object`) could not recover —
**twice**: once with the normal system prompt, and once with a
strict "raw JSON only" retry. The raw model response from the first
attempt is preserved in `result["raw"]`, the retry's response in
`result["raw_retry"]`, and per-part deliverables in `result["parts"]`.

**What to do.** Read `result["raw"]` (or `result["raw_retry"]`)
directly — at least one of them usually contains the answer wrapped
in non-recoverable formatting (nested fences, Python triple-quotes,
etc.). For a permanent fix, switch to a more JSON-disciplined model:
`gpt-4.1-mini` and `gpt-4o-mini` rarely hit this; smaller / quantised
models do.

---

### A part's `status: "FAILED"` with `output["_persistence_error"]`

**Meaning.** The worker tried to mark the task as `COMPLETED` (or
`DELEGATED`) but the blackboard refused — the auth check on
`agent_complete` saw a different `assigned_to`, the task vanished
between `attempt_task` and `complete`, or the storage layer raised.
The worker correctly returned `FAILED` instead of lying upstream
(this is a hardening rule from the audit pass — see CLAUDE.md).

**What to do.** The error string under
`output["_persistence_error"]` tells you which exception was
raised. Most common cases:

- `PermissionError: agent X is not the assigned_to of task Y` —
  two workers picked up the same task. Check the task's
  `assigned_to` history in `<storage>/history/executions.db`.
- `KeyError: <task_id>` — task was cancelled or never registered.
  Look for race conditions in your dispatcher.

The work the model produced is preserved as the rest of `output`
(without the `_persistence_error` key), so the operator can still
recover the answer.

### A part's output has `tool_iterations` but `error: "tool loop exhausted without final answer"`

**Meaning.** Phase 9. The Worker had tools enabled, but the model
kept calling tools past `MAX_TOOL_CALLS_PER_TASK = 10` and the
forced "deliver now" turn even past the cap was ignored — at the
end of the loop no final answer arrived. APEX returned the
exhaustion error instead of pretending success.

**Common causes.**
1. The task is genuinely too big to fit in 10 tool calls — typically
   "summarise this entire repo" against a large codebase.
2. The model is confused by repeated tool errors and keeps
   re-calling the same tool with the same broken args. Look at the
   `decision_outcomes.json` for the run; you'll see the same
   `tool_call` repeated.
3. The output budget is too small (`APEX_MAX_TOKENS` clipped the
   final answer below what the JSON envelope needed).

**What to do.**
* Inspect the conversation history saved under
  `<storage>/history/executions.db` — every tool call the worker
  made is in the worker's `last_output`.
* Either narrow the task, raise `MAX_TOOL_CALLS_PER_TASK` (it is a
  code constant in `apex/agents/worker.py`), or pre-bundle the
  context the worker needs into the prompt instead of asking it to
  fetch every piece via tools.

---

### Tool returns `error: "<binary> is not installed or not on PATH"`

**Meaning.** Phase 10.1. The Worker tried to run `run_bandit`,
`run_ruff` or `run_pip_audit` but the underlying binary isn't
installed in the APEX environment. The tool refused cleanly
(`ToolResult(ok=False)`) instead of crashing the agent.

**What to do.** Install whatever the message names:

```powershell
pip install bandit ruff pip-audit
```

The Worker re-attempts naturally — the registry doesn't need to be
rebuilt. If you intentionally want to run APEX without these tools
(e.g. an air-gapped environment without `pip-audit`'s network
access), construct a custom `ToolRegistry` with only the tools you
trust instead of using `build_default_registry`.

---

### `run_pip_audit` returns `timed out (likely network latency to pypi.org)`

**Meaning.** Phase 10.1. `pip-audit` makes outbound HTTP calls to
fetch the PyPA Advisory Database. Slow / blocked networks cause it
to hang past the 180-second timeout.

**What to do.**
1. Confirm the APEX host can reach `pypi.org` and `osv.dev`.
2. If you're behind a corporate proxy, set `HTTPS_PROXY` in the
   shell that launches APEX — the subprocess inherits it because
   the helper forwards the standard proxy env vars.
3. If pypi is intentionally unreachable (air-gapped run), exclude
   `RUN_PIP_AUDIT` from your registry. Building one without it
   keeps the other security tools (bandit, ruff) which are
   purely local.

---

### Tool returns `error: "path '<x>' escapes workspace root"`

**Meaning.** Phase 9. The model asked the registry to read a path
that resolves outside `APEX_WORKSPACE_ROOT`. The registry refused
and the worker received the error message instead of file contents.
This is **a feature**, not a bug — the boundary is the only
guarantee tools have against accidental data exfiltration via
`../../../etc/passwd` style paths.

**What to do.**
* If the path was correct but the workspace was set wrong, raise
  `APEX_WORKSPACE_ROOT` to the directory that actually contains it.
* If you want APEX to inspect a different repo each run, pass
  `workspace_path=...` to `run_apex` instead of relying on the env
  var.
* If the tool keeps trying the wrong path, the prompt is
  insufficient — make sure the worker's task description tells it
  what the workspace root contains (an initial `list_directory`
  call usually fixes the next iteration).

---

### A part's output ends in `MAX_ATTEMPTS_REACHED` with `RED_TEAM_REJECT` decisions in the log

**Meaning.** Phase 10.2. The Red Team kept rejecting the worker's
output across all 3 supervisor attempts. The supervisor flipped
each APPROVED into a NEEDS_REVISION with red-team gaps, the worker
retried, and eventually the anti-loop fuse fired.

**What this tells you.** Look at the
`<storage>/decision_outcomes.json` for the run; the entries with
`decision_type: "RED_TEAM_REJECT"` carry the findings (severity,
category, description, evidence) that kept rejecting the work. If
the same finding repeats across attempts:
1. The worker really cannot fix it (possibly out of scope).
2. The Red Team is right and the task needs human review.

**What to do.**
* Read the findings in `decision_outcomes.json`. Each one cites
  evidence (file:line, tool output, quoted excerpt).
* If the finding is real and the worker can't fix it, **the Red
  Team did its job** — that's a true vulnerability the supervisor
  was about to ship.
* If the finding is a false positive (Red Team being too
  aggressive), tune the prompt in
  `apex/engine/red_team_eval.py:RED_TEAM_USER_TEMPLATE` or pass
  `enable_red_team=False` for tasks where adversarial review is
  not the right tool.

---

### `write_file` returns `refusing to overwrite existing file`

**Meaning.** Phase 13. The worker tried to write to a path that
already exists, and the call did not include ``overwrite=true``.
The tool refused so existing files don't get clobbered silently.

**What to do.**
* If the worker is intentionally replacing a generated artifact,
  rerun the call with ``overwrite=True`` in the args.
* If the path is unexpected, the workspace may contain leftover
  files from a previous run; clear the workspace or pick a fresh
  ``APEX_WORKSPACE_ROOT``.
* The default-deny is the safety guarantee — never disable it
  globally; pass ``overwrite=True`` per call.

---

### `*.apex-tmp` files left behind in the workspace

**Meaning.** Phase 13. ``write_file`` writes atomically by
materialising a sibling tempfile then renaming. A crash *between*
the write and the rename (e.g. SIGKILL, disk full) can leave the
tempfile in place — the original target is intact, but the
tempfile is orphaned.

**What to do.**
* Safe to delete: the tempfile carries an unfinished write that
  the system already abandoned.
* If they show up regularly, check disk space and worker
  cancellation paths — frequent crashes during writes signal a
  broader problem.

---

### Worker delivers shallow output despite a rich blackboard

**Meaning.** Phase 11. ``APEX_WORKSPACE_CAPACITY`` may be set
too low — the salience filter is dropping useful prior stories
or known pitfalls before the worker sees them. The worker is
running cold without realising it; its self-evaluation
``confidence_score`` will usually be in the grey zone (~0.4-0.6)
and the supervisor will start NEEDS_REVISION cycles.

**What to do.**
* Check the runtime log at DEBUG level — `apex.memory.salience`
  emits one line per call: `salience: stories X->Y, pitfalls A->B
  (capacity=N)`. If the trimmed numbers are zero or near-zero on
  a workspace that has many stories, the capacity is too tight.
* Raise `APEX_WORKSPACE_CAPACITY` to 10-15 for knowledge-heavy
  investigations.
* Default (7) is tuned for general use; the lower bound (2) is
  clamped automatically — values below it are silently raised.

---

### `web_search` returns `no search provider configured`

**Meaning.** Phase 10.3. The worker called `web_search` but
`APEX_SEARCH_PROVIDER` is set to a provider that needs an API
key (`tavily` or `brave`) and that key is not in the environment.
The tool refused cleanly rather than silently falling back to
DuckDuckGo, because the explicit override means the operator
intends a specific provider.

**What to do.**
* Set `APEX_TAVILY_API_KEY` (preferred — Tavily's free tier is
  generous and AI-friendly) or `APEX_BRAVE_API_KEY`.
* Or remove `APEX_SEARCH_PROVIDER` entirely so the dispatcher
  falls back to DuckDuckGo.
* The keys are bearer tokens — keep them out of source control;
  inject via shell or a secrets manager.

---

### `web_search` returns `failed (tavily): tavily HTTP 401`

**Meaning.** Phase 10.3. The configured provider rejected the
request — usually an invalid / expired API key or a quota
exceeded.

**What to do.**
* Verify the key in your provider's dashboard.
* Some providers return 401 for "free tier exhausted this
  month" — switch providers via `APEX_SEARCH_PROVIDER` or wait
  for the quota window to reset.

---

### `web_search` via DDG suddenly returns no results

**Meaning.** Phase 10.3. `_DuckDuckGoProvider` scrapes HTML —
when DuckDuckGo changes its markup, the regex stops matching and
the provider returns an empty list. It logs a warning at WARNING
level: `duckduckgo HTML scrape produced 0 hits — markup may have
changed`.

**What to do.**
* For production usage, configure a real provider
  (`APEX_TAVILY_API_KEY` / `APEX_BRAVE_API_KEY`) — DDG HTML
  scraping is a development convenience, not a guarantee.
* The regex pair lives in `apex/tools/builtins/_search_providers.py`
  (`_RESULT_RE`, `_SNIPPET_RE`); update it if the markup change
  is small.

---

### `decision_type: "RED_TEAM_REJECT"` but the worker keeps retrying without progress

**Meaning.** Phase 12. Pre-Phase-12, this was the "ESCALATE
spiral": Red Team rejected, worker re-tried blind, Red Team
rejected again with the same finding, MAX_ATTEMPTS hit, task
escalated. Phase 12 changes this so each blocking finding now
carries a `fix_suggestion`. If you still see this pattern after
Phase 12:

1. Inspect the findings in `<storage>/decision_outcomes.json` —
   if `fix_suggestion` is empty across attempts, the model is
   skipping the field. Check the worker logs to see what raw
   response the Red Team produced; the prompt asks for it
   explicitly so a missing field means the model is ignoring the
   instruction.
2. If `fix_suggestion` is present but the worker is still
   producing the same broken output, the worker prompt is not
   surfacing the FIX block. Verify the retry assignment context
   contains `supervisor_feedback` populated by
   `gaps_for_supervisor_retry`.
3. Final-attempt leniency should normally absorb non-critical
   blockers — if the third attempt still escalates with only
   medium-severity findings, the prompt's leniency hint isn't
   reaching the model. Inspect `RED_TEAM_USER_TEMPLATE` and the
   `_format_attempt_context` helper.

---

### `decision_type: "RED_TEAM_REJECT"` but no findings have evidence

**Meaning.** Phase 10.2. The Red Team's verdict was REJECTED, but
when `derive_verdict` recomputed it from the structured findings,
nothing actually had `evidence` populated — meaning the model
flagged things without backing them. This SHOULD have been
filtered to APPROVED automatically, so seeing this entry means
either:

1. The Red Team produced a malformed payload that bypassed
   `_coerce_findings` (rare; check the raw response in the
   archived execution).
2. A finding had its evidence stripped by some downstream
   formatter.

**What to do.** Open the execution archive at
`<storage>/history/executions.db` and inspect the raw red-team
response for the rejected task. If the model is consistently
rejecting without evidence, the prompt needs strengthening — the
"evidence is required" rule should hold.

---

### A part's `status: "FAILED"` with `reason: "max attempts reached"`

**Meaning.** The supervisor rejected the worker's output 3 times in
a row (`MAX_ATTEMPTS=3`). The last produced output is kept in
`output.last_output`.

**Common causes.**
1. `max_tokens` budget too low — the worker keeps truncating, the
   supervisor keeps seeing incomplete output. **Fix:** raise the
   ceiling or increase the relevant `*_DEFAULT_MAX_TOKENS` constant
   in `apex/agents/factory.py`.
2. The supervisor evaluator is too strict for an open-ended task —
   its prompt distinguishes "essential gaps" from "polish" but a
   weak model may flag everything as missing. **Fix:** consider
   raising the tier (`APEX_OPENAI_MODEL_BALANCED=gpt-4.1`) or
   loosening the supervisor prompt for this specific kind of task.
3. The task genuinely needs more iterations than 3. `MAX_ATTEMPTS`
   is hard-coded as a defensive ceiling — raising it requires a code
   change in `apex.memory.ActiveMemory`.

**What to do.** Inspect `decision_outcomes.json` to read the
supervisor's `gaps[]` for that task. If they keep saying "missing
detail X", the worker really did keep missing it. If they keep
asking for "more polish", relax the criteria.

---

### `WARNING: DecisionTracker: ...could not be parsed... moved aside to ...corrupt-...`

**Meaning.** `<storage>/decision_outcomes.json` was unreadable. APEX
renamed it to `decision_outcomes.json.corrupt-<timestamp>` and
started with an empty store. **No data was overwritten.**

**What to do.**
1. Inspect the `.corrupt-<timestamp>` file — usually a truncated
   write from a crashed process or a manual edit gone wrong.
2. If you need the lost outcomes, recover what you can from the
   quarantine file by hand and re-write a valid JSON list.
3. Otherwise, delete the quarantine file once you're satisfied.
   APEX's next decision will create a fresh `decision_outcomes.json`.

---

### `WARNING: InstitutionalMemoryStore: ...could not be parsed...`

**Meaning.** Same pattern, but for `<storage>/institutional_memory.json`.
APEX quarantined it, started empty, and will keep functioning. The
agents lose their accumulated `AgentStory[]` and `known_pitfalls[]`
for new sessions until they re-populate.

**What to do.** Same as above. The quarantine file is your only
chance to recover history; don't delete it without checking.

---

### `database is locked` from SQLite (history layer)

**Meaning.** SQLite contention surfaced past APEX's defenses. The
history layer enables WAL mode (concurrent readers + 1 writer),
applies `PRAGMA busy_timeout=5000` per connection, and retries
transient lock errors up to 3 times with exponential backoff. This
combination handles the common case of two `run_apex` processes
sharing a `storage_path` cleanly. If you still see this error, one
of the following is happening:

- **Long-running write transaction held by a third process** (e.g.
  a forgotten `sqlite3` shell, a backup tool with a locking
  scanner, or a stale `WAL`/`SHM` file from a crashed run). Kill it
  or close it; check for leftover `executions.db-wal` /
  `executions.db-shm` files.
- **Filesystem refused WAL** (some network mounts do — APEX logs
  this at debug level on init). Default journal mode does not
  allow concurrent writers; serialise the processes.
- **A genuinely high-contention workload**: more than ~10 parallel
  writers on the same DB. The layer is not designed for that;
  give each process its own `storage_path` and consolidate later.

**What to do.**
1. Check the `_logger.debug` output from
   `apex.memory.execution_history` — it will say if WAL was
   refused on init.
2. List `<storage>/history/` for leftover `*.db-wal` / `*.db-shm`
   files. If they exist with no live process, delete them.
3. If you need true horizontal scaling, replace the SQLite backend
   with something server-side (Postgres, MySQL). That's a Phase 7+
   change; not blocking for typical usage.

---

## Cost / quota surveillance

Every successful API call is tallied on the active blackboard. From
inside Python::

    from apex.entry import run_apex
    from apex.memory import Blackboard
    bb = Blackboard("./.apex")
    run_apex("...", storage_path="./.apex")
    print(bb.get_token_usage())
    # {"input": 12480, "output": 3450, "total": 15930,
    #  "by_model": {"gpt-4.1-mini": {"input": 9000, "output": 2400, "calls": 12},
    #               "gpt-4.1":      {"input": 3480, "output": 1050, "calls":  3}}}

The counters reset every time `Blackboard.close_execution` runs
(end of each `run_apex`). To track cumulative cost across runs,
post-process `<storage>/history/executions.db` — every
`ExecutionSummary` archived there is one run.

---

## Hard caps APEX enforces

| Cap | Where | Default | What it prevents |
|---|---|---|---|
| `MAX_ATTEMPTS` | `apex.memory.ActiveMemory` | 3 | Same task being retried forever. |
| `MAX_DELEGATION_DEPTH` | `apex.agents.orchestrator` | 3 | Pyramid blow-up of recursive delegation. |
| `_API_CALL_ATTEMPTS` | `apex.agents.base_agent` | 3 | Single API call retried forever. |
| `MAX_INTERVENE_BEFORE_CANCEL` | `apex.engine.supervisor_monitor` | 5 | Monitor stuck on a "consistently troubled" worker. |
| `MAX_CONCURRENT_DEFAULT` | `apex.engine.parallel.ParallelExecutor` | 10 | Too many simultaneous API calls. |
| `_SQLITE_BUSY_TIMEOUT_MS` | `apex.memory.execution_history` | 5000 | Cross-process lock contention failing immediately. |
| `_SQLITE_RETRY_ATTEMPTS` | `apex.memory.execution_history` | 3 | Transient locks during long checkpoints. |
| Synthesis retry | `apex.agents.orchestrator._synthesize_results` | 1 | First non-JSON synthesis being the final answer (retried with strict prompt). |
| `APEX_MAX_TOKENS` | env var | unset | Per-agent budget ceiling. |
| `APEX_TASK_TIMEOUT_SECONDS` | env var | unset | Wall-clock timeout for the root task. |

Three of those are env vars and one is a code constant
(`MAX_INTERVENE_BEFORE_CANCEL` is also configurable per-instance via
`SupervisorMonitor(max_intervene_before_cancel=...)`). The rest are
code constants by design — they are last-resort safety rails, not
configuration knobs.

---

## When in doubt

1. Read `<storage>/history/executions.db` — every run leaves an
   `ExecutionSummary` with timing, agent counts, decisions and
   final result.
2. Read `<storage>/decision_outcomes.json` — chronological list of
   self-evaluations and supervisor reviews per run, with full
   reasoning.
3. Read `<storage>/institutional_memory.json` — what APEX believes
   it has learned across runs.
4. Run the suite (`pytest tests/ -q`). If the 310 tests are green,
   the architecture is intact; the issue is configuration / data /
   provider-side, not the code.
