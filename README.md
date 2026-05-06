# APEX — Autonomous Parallel Execution Ecosystem

Hierarchical multi-agent orchestration framework written in Python. Agents
delegate work like a small company — an **Orchestrator** decomposes the
user's task; each delegated piece runs on a **Worker** + **Supervisor**
pair; an optional **Red Team** challenges every supervisor approval before
delivery.

The headline of this codebase isn't a feature list — it's a stance:
**honesty-first engineering**. Where most multi-agent frameworks let
agents agree with themselves, APEX makes it structurally expensive to
ship work that isn't backed by evidence. That has trade-offs (it's
slower and more expensive than a single-shot LLM call), and the docs
are honest about when to use it and when not to.

> **Project status — portfolio / educational artefact.** This is not a
> production replacement for [LangGraph](https://github.com/langchain-ai/langgraph),
> [CrewAI](https://github.com/crewAIInc/crewAI), or
> [AutoGen](https://github.com/microsoft/autogen). It is a 489-test,
> ~30-file Python repo built to study multi-agent orchestration with
> defensive engineering and explicit honesty contracts. Read this README
> as "what the design tries to be", not "what it beats".

---

## What's interesting in here

The honest pitch: of the dozen-plus multi-agent frameworks I read while
building this, very few enforce these properties simultaneously.

### 1. Honesty contracts at the schema level

- **Citations required for tool-derived claims.** When tools are enabled,
  the worker's final output carries a `citations: [{claim, source, ref}]`
  list. `source: "model_prior"` is allowed but *visibly* untrusted —
  the Red Team flags claims supported only by `model_prior` as weaker
  than tool-grounded ones. The model can't pretend it read a file it
  didn't read.

- **Confidence chain in every result.** `confidence_chain` is computed
  at synthesis time from the planner confidence, each worker's
  self-evaluation confidence, and each supervisor's verdict. **Missing
  data is left as `None`, never padded with a placeholder 0.5.**

- **Calibration tracking.** `DecisionTracker.get_calibration()` buckets
  outcomes by advertised confidence and reports the empirical success
  rate per band. Buckets with too few datapoints surface as
  `success_rate: None` rather than misleading high-variance percentages.

- **Worker doesn't lie about persistence.** If `complete()` fails on the
  blackboard (auth check, race, missing task), the worker returns
  `status=FAILED` with `_persistence_error` populated — never
  `COMPLETED` with a fabricated tail.

### 2. Constructive Red Team (Phase 12)

A second adversarial reviewer runs *after* the supervisor's APPROVED
verdict. Asymmetric prompts:

- **Supervisor**: "approve when essentials are met"
- **Red Team**: "find what breaks; for every finding tell the worker how to fix it"

Two hard gates make findings actionable:

1. **Evidence required** — file:line, tool excerpt, or quoted claim.
   Without it the finding is downgraded to advisory and cannot block.
2. **Fix suggestion required** — one prescriptive sentence telling the
   worker what to do. A critic without a fix cannot block delivery
   (otherwise the worker re-tries blind and the system spirals into
   ESCALATE without convergence — a real bug we found and fixed).

Final attempt has progressive leniency: on the third pass the prompt
asks the Red Team to lean toward APPROVED-with-caveat unless the
finding is critical/high. Better to deliver with documented gaps than
escalate with nothing.

### 3. Salience-gated workspace context (Phase 11)

Inspired by Global Workspace Theory's bottleneck principle (Baars,
Dehaene, Bengio's Consciousness Prior). **Not** a claim that APEX is
conscious — it's engineering: each worker receives only the top-K most
salient items from the blackboard, ranked by `jaccard × recency ×
supervisor_approval_bonus`. Default capacity 7 (the Miller bound that
GWT references). Reduces token cost and sharpens focus on knowledge-
heavy runs; the score is logged at DEBUG so the operator can audit it.

### 4. Defensive engineering depth

For a project this size (~30 files), the defensive-coding bar is
unusually high:

- **Anti-loop fuse**: `MAX_ATTEMPTS=3` per task,
  `MAX_DELEGATION_DEPTH=3`, `MAX_TOOL_CALLS_PER_TASK=10`,
  `_API_CALL_ATTEMPTS=3`, plus a `MAX_INTERVENE_BEFORE_CANCEL=5` on the
  supervisor monitor.
- **Corruption quarantine**: `decision_outcomes.json` /
  `institutional_memory.json` get renamed to `*.corrupt-<ts>` when
  unreadable, never silently lost.
- **SQLite WAL + retry**: history layer enables WAL mode, applies
  `PRAGMA busy_timeout=5000`, retries transient `database is locked`
  up to 3 times.
- **Synthesis non-JSON retry**: orchestrator retries once with a strict
  "raw JSON only" prompt before degrading to
  `"Synthesis returned non-JSON"`.
- **Tolerant JSON parser** (`extract_json_object`): handles fences,
  prose preamble, trailing commas, triple-quoted strings.

### 5. Tool execution layer with workspace boundary

- Read-only by default: `read_file`, `list_directory`, `search_text`.
- Security analysis (subprocess): `run_bandit`, `run_ruff`,
  `run_pip_audit`. Env passed to subprocesses is sanitised — API keys
  in the parent process are not inherited.
- External research: `web_search` with pluggable Tavily / Brave /
  DuckDuckGo HTML providers (selected by env var).
- **Write capability is opt-in separately** (`APEX_WRITE_ENABLED=1`):
  `write_file` is atomic via tempfile+rename, refuses overwrites by
  default, content cap 200 KB, workspace-anchored.

All paths resolve through `WorkspaceRoot` — `..` traversal, absolute
paths outside the configured root, and symlinks pointing out are
refused.

### 6. Backend-agnostic, streaming-only

Two adapters with the same Anthropic-shaped surface
(`client.messages.create(...)` → `response.content[0].text`):

- `apex/utils/openai_client.py` — OpenAI Chat Completions, **forces
  `stream=True` + `stream_options.include_usage`** under the hood.
- `apex/utils/anthropic_client.py` — Anthropic Messages, **forces
  `messages.stream(...)`** under the hood.

Streaming-only because the deployment proxy meters its quota only on
non-stream calls (verified empirically). Selection via
`APEX_BACKEND={openai,anthropic}`.

---

## Architecture in one diagram

```
                    user task
                       │
                       ▼
         ┌───── Orchestrator ─────┐
         │  • analyse + decompose │
         │  • synthesise          │
         └───┬──────────────┬─────┘
             │              │
       (delegated_parts in parallel)
             │              │
        ┌────▼────┐     ┌───▼─────┐
        │ Worker  │     │ Worker  │ ... up to MAX_CONCURRENT
        │ + tools │     │ + tools │
        └────┬────┘     └────┬────┘
             │              │
        ┌────▼────┐     ┌───▼─────┐
        │Supervis.│     │Supervis.│
        │ approve │     │ approve │
        └────┬────┘     └────┬────┘
             │              │
        ┌────▼────┐     ┌───▼─────┐
        │Red Team │     │Red Team │   (opt-in; rejection routes
        │challenge│     │challenge│   back through NEEDS_REVISION)
        └────┬────┘     └────┬────┘
             ▼              ▼
              shared Blackboard
       ┌─────────────────────────────┐
       │  ActiveMemory (RAM)         │
       │  ExecutionHistory (SQLite)  │
       │  InstitutionalMemoryStore   │
       │     (cross-run JSON)        │
       └─────────────────────────────┘
```

---

## Quick start

```bash
pip install -e ".[dev]"
pytest tests/ -q
# 489 passed
```

```bash
# Manual smoke against your configured proxy / API
python scripts/local_smoke.py
python scripts/local_smoke.py "your task here"
```

Configuration is via env vars (full list in
[`CLAUDE.md`](./CLAUDE.md)). The most useful ones to know:

```bash
# Backend
APEX_BACKEND=openai         # or "anthropic" — both stream-only
APEX_OPENAI_API_KEY=...
APEX_OPENAI_BASE_URL=...    # any OpenAI-compatible proxy

# Cap every agent's max_tokens (when your account caps requests)
APEX_MAX_TOKENS=4000

# Wall-clock timeout
APEX_TASK_TIMEOUT_SECONDS=300

# Enable the tool layer (opt-in, default off)
APEX_TOOLS_ENABLED=1
APEX_WORKSPACE_ROOT=/path/to/sandbox

# Enable Red Team adversarial review (opt-in)
APEX_RED_TEAM_ENABLED=1

# Enable file-write capability (separate trust step from read-only tools)
APEX_WRITE_ENABLED=1

# Salience capacity
APEX_WORKSPACE_CAPACITY=7   # Miller / GWT bound; raise for context-heavy runs

# Web search providers (optional; DDG fallback otherwise)
APEX_TAVILY_API_KEY=tvly-...
APEX_BRAVE_API_KEY=...
```

---

## When APEX is the right tool — and when it isn't

**Honest answer first.** APEX is **not** competitive with single-shot
Claude / GPT for "write me X" tasks. A single-shot to a strong model
delivers a small project in 30 s with ~10 k tokens; APEX delivers the
same (often partially) in 3+ minutes with 100 k+ tokens, because the
Red Team rejects unverified claims and forces re-work.

**Where APEX does fit:**

- **Code review of unfamiliar code.** Worker reads files, supervisor
  approves on essentials, Red Team flags fabrication / unverified
  claims / security holes. The asymmetric two-reviewer setup catches
  things a single approver misses.
- **Compliance / audit / regulated domains** where every assertion
  needs an evidence link. The `citations` contract is enforced at
  schema level — the agent literally can't deliver without backing
  its claims.
- **Multi-stakeholder synthesis** where parallel decomposition + late
  honest synthesis matters more than minimal latency.
- **Research baseline** — small enough (~30 files) to read end-to-end,
  modify, fork, instrument. Useful for studying multi-agent behaviour
  without LangGraph's surface area.

**Where APEX is the wrong tool:**

- One-shot code generation ("build me a backend"). Use
  [Claude Code](https://www.anthropic.com/claude-code), Cursor, or
  Aider — they're 5-10× cheaper for the same artifact.
- Real-time chat with the user. APEX is request-response over batch
  decomposition; not designed for low-latency dialogue.
- Anything involving binary I/O, persistent stateful sessions, or
  destructive operations beyond write-with-overwrite. None of those
  are wired in.

---

## Repository layout

```
apex/
├── core/         # messages, enums, in-memory MessageBus
├── memory/       # blackboard (ActiveMemory + ExecutionHistory + Institutional)
│                 # + salience.py (Phase 11 GWT-inspired capacity filter)
├── agents/       # BaseAgent, Worker, Supervisor, RedTeam, Orchestrator
├── engine/       # planner, decomposer, evaluator, decision_tracker,
│                 # red_team_eval, coordinator, parallel executor, monitor
├── tools/        # ToolRegistry, WorkspaceRoot, parser
│   └── builtins/ # read/list/search + bandit/ruff/pip-audit + web_search
│                 # + write_file/create_directory (opt-in)
├── utils/        # openai_client, anthropic_client (both stream-only),
│                 # client dispatcher, model_selector, json_parsing, logger
└── entry.py      # public run_apex() entry point

tests/            # 489 tests across 11 acceptance suites
docs/             # protocol reference (Phase 1 contract)
scripts/          # local_smoke.py — manual end-to-end test
CLAUDE.md         # full architectural rules (single source of truth)
OPERATIONS.md     # operator runbook — symptom-first failure modes
```

---

## Phased build

The codebase grew through a sequence of phases. Each phase has explicit
non-goals; later phases never silently changed earlier contracts.

| Phase | Adds |
|-------|------|
| 1 | Communication core: enums, messages (Pydantic v2), MessageBus, model selector |
| 2 | Blackboard memory (live + SQLite history + institutional JSON) |
| 3 | Live agents: BaseAgent, Worker, Supervisor, Orchestrator + anti-loop fuse |
| 4 | Decision engine: planner, decomposer, evaluator, decision tracker, coordinator |
| 5 | Async parallelism: `ParallelExecutor`, supervisor monitor, async paths |
| 6 | OpenAI backend, per-tier model routing, `APEX_MAX_TOKENS`, timeout, JSON parser |
| 7 | Hardening pass: SQLite WAL+retry, synthesis retry, 4 audit-cazados |
| 8 | Pluggable backend (OpenAI ↔ Anthropic), both forced to streaming |
| 9 | Tool execution layer (read-only): `read_file`, `list_directory`, `search_text` |
| 10.0 | Honesty extensions: citations, confidence chain, calibration buckets |
| 10.1 | Security tools: `run_bandit`, `run_ruff`, `run_pip_audit` |
| 10.2 | Red Team adversarial reviewer (opt-in) |
| 10.3 | `web_search` (Tavily / Brave / DuckDuckGo) |
| 11 | Salience-gated capacity-limited workspace context (GWT-inspired) |
| 12 | Constructive Red Team: `fix_suggestion` required, attempt-aware leniency |
| 13 | Write capability: `write_file`, `create_directory` (separate opt-in) |

Each phase has a one-line entry in [`CLAUDE.md`](./CLAUDE.md) describing
its scope and architectural rules.

---

## Honest verdict

This is a **portfolio artefact**, not a product. It demonstrates:

- That you can build a multi-agent system with explicit honesty
  contracts, not just inspirational prompt suffixes.
- That defensive engineering (corruption quarantine, anti-loop fuses,
  retry layering, calibration tracking) is implementable in a side-
  project sized codebase.
- That GWT-inspired bottleneck attention can be a one-day token-cost
  optimisation when framed as engineering rather than consciousness.

What it does **not** demonstrate is product-market fit. Multi-agent
orchestration is a crowded category; APEX's differentiator is its
honesty contracts, but those don't translate to direct competitive
advantage against incumbents that have 100× the integrations.

If you're reading this as a hiring signal: this is what code looks
like when someone takes correctness seriously, accepts trade-offs out
loud, and writes runbooks before the bugs happen.

---

## License

MIT — do whatever you like, attribution appreciated.
