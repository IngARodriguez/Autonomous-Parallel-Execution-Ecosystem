"""Shared subprocess plumbing for the analysis-tool builtins.

bandit, ruff and pip-audit are invoked the same way:

1. Confirm the binary is on ``PATH`` — return a clean
   ``binary not installed`` message if not (no Python traceback to
   the operator).
2. Run with a hard timeout, sanitised environment (no inherited
   secrets), and stdin closed.
3. Parse stdout as JSON. Some tools exit with a non-zero status
   even on a successful run (``bandit`` exits 1 if it finds any
   issues), so the parse comes first and the exit code is a
   secondary signal.
4. Return structured data via :func:`SubprocessResult` so each
   builtin can format findings cleanly without re-doing the
   error-path bookkeeping.

This module is private to :mod:`apex.tools.builtins` — no public API
beyond the helper, no imports outside the standard library.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional

#: Hard cap on how long any single security tool can run. Most
#: linters complete in seconds on a normal repo; 90 s is a generous
#: ceiling that protects the agent from a hung subprocess.
DEFAULT_TIMEOUT_SECONDS: float = 90.0


@dataclass
class SubprocessResult:
    """Outcome of one tool invocation.

    ``status`` is one of:

    * ``"ok"`` — the binary ran and produced parseable JSON in
      ``parsed``.
    * ``"not_installed"`` — the binary isn't on PATH; ``message``
      explains how to install it. Treat as ``ok=False`` to the agent.
    * ``"timeout"`` — the binary exceeded :data:`DEFAULT_TIMEOUT_SECONDS`.
    * ``"non_json"`` — the binary ran but stdout could not be
      decoded as JSON. ``raw_stdout`` is preserved for the agent
      to feed back to the model.
    * ``"crashed"`` — the binary raised a non-timeout OSError
      (rare; usually a misconfigured environment).
    """

    status: str
    parsed: Optional[object] = None
    raw_stdout: str = ""
    raw_stderr: str = ""
    exit_code: Optional[int] = None
    message: str = ""


def run_command_json(
    binary: str,
    args: list[str],
    *,
    cwd: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    install_hint: str = "",
) -> SubprocessResult:
    """Run ``binary args...`` and return its stdout parsed as JSON.

    Parameters
    ----------
    binary:
        The executable name (e.g. ``"bandit"``). Looked up via
        :func:`shutil.which` to keep error messages clean when the
        operator hasn't installed the tool yet.
    args:
        Argument list. Joined into the subprocess argv as-is — no
        shell, so spaces and special chars in elements are safe.
    cwd:
        Working directory for the subprocess. Defaults to the
        process cwd. Always pass an absolute path resolved through
        :class:`apex.tools.WorkspaceRoot`.
    timeout:
        Wall-clock seconds; ``subprocess.TimeoutExpired`` is
        translated into ``status="timeout"``.
    install_hint:
        Free-form text shown in ``message`` when the binary is not
        installed (e.g. ``"pip install bandit"``).

    The subprocess is launched with ``stdin=DEVNULL`` and only the
    minimum environment variables needed for the binary to find
    itself (``PATH``, ``SystemRoot`` on Windows). Inherited env vars
    are NOT passed through — this prevents accidental leakage of
    API keys or session tokens into a third-party process.
    """
    resolved = shutil.which(binary)
    if resolved is None:
        msg = f"{binary!r} is not installed or not on PATH"
        if install_hint:
            msg += f" ({install_hint})"
        return SubprocessResult(status="not_installed", message=msg)

    sanitised_env = _build_safe_env()

    try:
        completed = subprocess.run(
            [resolved, *args],
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            env=sanitised_env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return SubprocessResult(
            status="timeout",
            raw_stdout=(exc.stdout or b"").decode("utf-8", errors="replace"),
            raw_stderr=(exc.stderr or b"").decode("utf-8", errors="replace"),
            message=f"{binary} did not finish within {timeout:.0f} s",
        )
    except OSError as exc:
        return SubprocessResult(
            status="crashed",
            message=f"{binary} could not be launched: {exc}",
        )

    raw_stdout = completed.stdout.decode("utf-8", errors="replace")
    raw_stderr = completed.stderr.decode("utf-8", errors="replace")

    # ``bandit`` exits 1 when it finds issues, ``ruff`` exits 1 when
    # it reports diagnostics — both are NOT errors. Parse first and
    # use exit code only as supporting context.
    if not raw_stdout.strip():
        return SubprocessResult(
            status="non_json",
            raw_stdout=raw_stdout,
            raw_stderr=raw_stderr,
            exit_code=completed.returncode,
            message=f"{binary} produced no stdout",
        )

    try:
        parsed = json.loads(raw_stdout)
    except json.JSONDecodeError as exc:
        return SubprocessResult(
            status="non_json",
            raw_stdout=raw_stdout,
            raw_stderr=raw_stderr,
            exit_code=completed.returncode,
            message=f"could not parse {binary} stdout as JSON: {exc}",
        )

    return SubprocessResult(
        status="ok",
        parsed=parsed,
        raw_stdout=raw_stdout,
        raw_stderr=raw_stderr,
        exit_code=completed.returncode,
    )


def _build_safe_env() -> dict[str, str]:
    """Minimal env: PATH plus a couple of OS basics — nothing else.

    Inherited env vars from the APEX process can include API keys
    (``APEX_OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``, ...) — even
    well-behaved third-party tools occasionally log their env on
    crash, so we don't share. The subprocess only sees what it
    needs to locate itself and the standard system paths.
    """
    env: dict[str, str] = {}
    for var in ("PATH", "PATHEXT", "SystemRoot", "TEMP", "TMP", "HOME", "USERPROFILE"):
        value = os.environ.get(var)
        if value is not None:
            env[var] = value
    return env


__all__ = [
    "DEFAULT_TIMEOUT_SECONDS",
    "SubprocessResult",
    "run_command_json",
]
