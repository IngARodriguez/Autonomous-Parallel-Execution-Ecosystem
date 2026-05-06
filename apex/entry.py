"""Single user-facing entry point: :func:`run_apex`.

Wires up a :class:`apex.memory.Blackboard`, an :class:`Orchestrator`,
and runs the whole show. Always returns a dict — never propagates
exceptions to the caller; agent failures are reflected in the dict.

Agents talk to the OpenAI Chat API (or any OpenAI-compatible proxy)
through :func:`apex.utils.openai_client.build_openai_client`.
Override the endpoint and model via ``APEX_OPENAI_BASE_URL``,
``APEX_OPENAI_API_KEY``, and ``APEX_OPENAI_MODEL_*`` env vars; clamp
every agent's token budget with ``APEX_MAX_TOKENS``.

Optional wall-clock timeout: set ``APEX_TASK_TIMEOUT_SECONDS`` to a
positive number and the root task is cancelled if it runs longer
than that. Default behaviour (no env var, or invalid value) is the
project's original "tasks take the time they need".
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Optional

from apex.agents.exceptions import AgentError
from apex.agents.factory import create_orchestrator
from apex.memory import Blackboard
from apex.utils.logger import ApexLogger


def _resolve_timeout_seconds() -> Optional[float]:
    """Return the wall-clock timeout from ``APEX_TASK_TIMEOUT_SECONDS``.

    Behaviour:
    * unset / empty / non-numeric / ``<= 0`` → ``None`` (no timeout, default).
    * positive number → that many seconds.
    """
    raw = os.environ.get("APEX_TASK_TIMEOUT_SECONDS")
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        return None
    if seconds <= 0:
        return None
    return seconds


def _resolve_tools_enabled(explicit: Optional[bool]) -> bool:
    """``enable_tools`` kwarg wins; otherwise ``APEX_TOOLS_ENABLED`` env."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("APEX_TOOLS_ENABLED", "")
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _resolve_red_team_enabled(explicit: Optional[bool]) -> bool:
    """``enable_red_team`` kwarg wins; otherwise ``APEX_RED_TEAM_ENABLED`` env."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("APEX_RED_TEAM_ENABLED", "")
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _resolve_writes_enabled(explicit: Optional[bool]) -> bool:
    """``enable_writes`` kwarg wins; otherwise ``APEX_WRITE_ENABLED`` env."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("APEX_WRITE_ENABLED", "")
    return raw.strip().lower() in ("1", "true", "yes", "on")


def run_apex(
    task: str,
    storage_path: str | Path = ".apex",
    *,
    client: Any = None,
    enable_tools: Optional[bool] = None,
    workspace_path: Optional[str | Path] = None,
    enable_red_team: Optional[bool] = None,
    enable_writes: Optional[bool] = None,
) -> dict[str, Any]:
    """Run APEX on ``task`` and return the orchestrator's final dict.

    Parameters
    ----------
    task:
        Natural-language task description.
    storage_path:
        Where the blackboard's ``.apex/`` directory lives. Defaults to
        the current working directory.
    client:
        Optional pre-built OpenAI-shaped client (or test mock). When
        ``None`` the orchestrator and its sub-agents lazily construct
        one through :func:`apex.utils.client.build_apex_client`.
    enable_tools:
        Phase 9. When ``True``, every Worker spawned in this run gets
        a default :class:`apex.tools.ToolRegistry` with the read-only
        builtins (``read_file``, ``list_directory``, ``search_text``).
        Default ``None`` reads ``APEX_TOOLS_ENABLED`` from the
        environment (off by default to keep prior behaviour).
    workspace_path:
        Phase 9. Directory the tools are allowed to read. Defaults
        to ``APEX_WORKSPACE_ROOT`` env var or the current working
        directory. Ignored when tools are disabled.
    enable_red_team:
        Phase 10.2. When ``True``, every Supervisor the orchestrator
        spawns receives a ``red_team_factory`` so a Red Team agent
        runs an adversarial review after each APPROVED verdict; a
        REJECTED red-team verdict routes back through NEEDS_REVISION
        (subject to ``MAX_ATTEMPTS``). Default ``None`` reads
        ``APEX_RED_TEAM_ENABLED`` env var; off by default.
    enable_writes:
        Phase 13. When ``True`` AND tools are enabled, the registry
        exposes ``write_file`` and ``create_directory`` so workers
        can materialise files / directory trees inside the workspace.
        Off by default (read-only tool surface) — granting an agent
        write capability is a higher trust level than read-only.
        Honoured via ``APEX_WRITE_ENABLED`` env var when ``None``.

    Returns
    -------
    dict
        On success, the orchestrator's synthesised response. On any
        failure, ``{"error": "<msg>", "partial": True}`` (still a dict,
        never a raised exception).
    """
    logger = ApexLogger.get(agent_id="entry", role="ORCHESTRATOR")

    if not isinstance(task, str) or not task.strip():
        return {"error": "task must be a non-empty string", "partial": True}

    try:
        blackboard = Blackboard(storage_path)
    except Exception as exc:  # noqa: BLE001 — reported to the caller
        logger.error(f"failed to initialise blackboard: {exc}")
        return {
            "error": f"blackboard initialisation failed: {exc}",
            "partial": True,
        }

    # Phase 9: build a tool registry only when explicitly enabled.
    # With ``enable_tools`` left at the default ``None`` and no env var
    # set, the registry stays ``None`` and Worker behaviour is identical
    # to Phases 3-8.
    tool_registry: Any = None
    if _resolve_tools_enabled(enable_tools):
        try:
            from apex.tools import WorkspaceRoot, build_default_registry

            workspace = (
                WorkspaceRoot(Path(workspace_path))
                if workspace_path is not None
                else WorkspaceRoot.from_env()
            )
            include_writes = _resolve_writes_enabled(enable_writes)
            tool_registry = build_default_registry(
                workspace, include_writes=include_writes,
            )
            logger.info(
                f"tools enabled; workspace={workspace.root} "
                f"writes={'on' if include_writes else 'off'} "
                f"available={tool_registry.names()}"
            )
            if include_writes:
                logger.warning(
                    "write capability is ENABLED — workers can create / "
                    "overwrite files inside the workspace. Make sure the "
                    "workspace path is intentional."
                )
        except Exception as exc:  # noqa: BLE001 — surfaced to caller
            logger.error(f"failed to initialise tool registry: {exc}")
            return {
                "error": f"tool registry initialisation failed: {exc}",
                "partial": True,
            }

    red_team_on = _resolve_red_team_enabled(enable_red_team)
    if red_team_on:
        logger.info(
            "red-team enabled — every supervisor APPROVED verdict will "
            "be challenged by an adversarial reviewer"
        )

    try:
        # Phase 4: engine on by default in production. Tests that want
        # the Phase 3 path pass an orchestrator pre-built without one.
        orchestrator = create_orchestrator(
            blackboard,
            client=client,
            use_engine=True,
            tool_registry=tool_registry,
            red_team_enabled=red_team_on,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error(f"failed to create orchestrator: {exc}")
        return {
            "error": f"orchestrator creation failed: {exc}",
            "partial": True,
        }

    timeout = _resolve_timeout_seconds()

    async def _run_with_optional_timeout() -> Any:
        coro = orchestrator.run_async(task)
        if timeout is None:
            return await coro
        return await asyncio.wait_for(coro, timeout=timeout)

    try:
        # Phase 5: drive the async orchestrator. The public API stays
        # synchronous — callers don't need to know about the event loop.
        result = asyncio.run(_run_with_optional_timeout())
        if not isinstance(result, dict):
            result = {"result": result}
        # Surface cost / token info captured before active memory was
        # cleared inside the orchestrator's finally. Mutate in place
        # rather than return early so callers always get the same key.
        result.setdefault("token_usage", blackboard.get_last_token_usage())
        return result
    except asyncio.TimeoutError:
        logger.error(
            f"task exceeded APEX_TASK_TIMEOUT_SECONDS={timeout}s; cancelled"
        )
        try:
            blackboard.close_execution(
                task,
                {"error": "task timed out", "timeout_seconds": timeout},
            )
        except Exception:  # noqa: BLE001
            pass
        return {
            "error": f"task timed out after {timeout}s",
            "partial": True,
            "timeout": True,
        }
    except AgentError as exc:
        logger.error(f"agent error: {exc}")
        return {"error": str(exc), "partial": True}
    except Exception as exc:  # noqa: BLE001 — last-resort safety net
        logger.error(f"unexpected error: {exc}")
        # Defensive close in case orchestrator.run_async did not reach its finally.
        try:
            blackboard.close_execution(task, {"error": str(exc)})
        except Exception:  # noqa: BLE001
            pass
        return {"error": str(exc), "partial": True}


__all__ = ["run_apex"]
