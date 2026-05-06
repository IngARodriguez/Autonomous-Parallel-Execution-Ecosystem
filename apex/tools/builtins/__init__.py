"""Built-in tools.

Each tool is exposed as a module-level constant of type
:class:`apex.tools.Tool` so the registry can import it without
instantiating side effects.

Phase 9 — read-only file inspection (no execution, no network):

* :data:`read_file.READ_FILE`
* :data:`list_directory.LIST_DIRECTORY`
* :data:`search_text.SEARCH_TEXT`

Phase 10.1 — security & static analysis (subprocess invocations):

* :data:`run_bandit.RUN_BANDIT` — Python security linter (local).
* :data:`run_ruff.RUN_RUFF` — fast static analysis (local, no --fix).
* :data:`run_pip_audit.RUN_PIP_AUDIT` — dependency vulnerability scan
  (NETWORK CALL — fetches the PyPA Advisory Database).

Phase 10.3 — external research (network call, no subprocess):

* :data:`web_search.WEB_SEARCH` — pluggable Tavily / Brave / DuckDuckGo
  search; provider selected at call time by env-var presence.

Phase 13 — write capability (NOT in default registry by default;
requires explicit opt-in via ``include_writes=True`` on
``build_default_registry`` or ``APEX_WRITE_ENABLED=1``):

* :data:`write_file.WRITE_FILE` — atomic, refuses overwrite by
  default, workspace-anchored, 200KB cap.
* :data:`create_directory.CREATE_DIRECTORY` — idempotent ``mkdir -p``.

The Phase 10.1 tools require their underlying binaries to be
installed in the APEX environment (``pip install bandit ruff
pip-audit``). When a binary is missing, the tool returns a clean
``ToolResult(ok=False, output="bandit is not installed...")`` so the
operator sees exactly what to install — no traceback, no agent
crash.
"""

from apex.tools.builtins import (
    create_directory,
    list_directory,
    read_file,
    run_bandit,
    run_pip_audit,
    run_ruff,
    search_text,
    web_search,
    write_file,
)

__all__ = [
    "create_directory",
    "list_directory",
    "read_file",
    "run_bandit",
    "run_pip_audit",
    "run_ruff",
    "search_text",
    "web_search",
    "write_file",
]
