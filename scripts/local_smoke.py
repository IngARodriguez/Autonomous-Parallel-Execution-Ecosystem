"""Manual smoke test for APEX end-to-end.

Usage (from the repo root, in PowerShell)::

    python scripts/local_smoke.py
    python scripts/local_smoke.py "tu propia tarea aquí"

The script targets the OpenAI Chat API. Defaults are baked into
``apex/utils/openai_client.py`` (api key, base URL, model). Override
per-environment::

    $env:APEX_OPENAI_BASE_URL = "https://api.openai.com/v1"
    $env:APEX_OPENAI_API_KEY  = "sk-..."
    $env:APEX_OPENAI_MODEL    = "gpt-4o"
    $env:APEX_MODEL           = "gpt-4o"   # universal override

Runs a single task, prints the resulting dict, and exits with a
non-zero code if APEX reported an error. Wiring validation, not
quality benchmarking.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

# Windows consoles default to cp1252 which cannot encode many characters
# the model uses (arrows, em-dashes, accented letters in some setups).
# Reconfigure stdout to UTF-8 so ``print(json.dumps(...))`` never crashes.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from apex.entry import run_apex


DEFAULT_TASK = "Escribe en una sola frase qué es Python."


def main() -> int:
    task = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TASK
    storage = Path(tempfile.mkdtemp(prefix="apex-smoke-"))

    from apex.utils.client import BACKEND_ANTHROPIC, resolve_backend
    from apex.utils.model_selector import _model_for_runtime

    backend = resolve_backend()
    if backend == BACKEND_ANTHROPIC:
        from apex.utils.anthropic_client import resolve_anthropic_base_url

        url = resolve_anthropic_base_url()
    else:
        from apex.utils.openai_client import resolve_openai_base_url

        url = resolve_openai_base_url()

    print(f"task:    {task}")
    print(f"storage: {storage}")
    print(f"backend: {backend}")
    print(f"model:   {_model_for_runtime()}  (BALANCED tier; orch uses POWERFUL)")
    print(f"url:     {url}")
    print("---")

    started = time.monotonic()
    result = run_apex(task, storage_path=storage)
    elapsed = time.monotonic() - started

    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    print(f"--- elapsed: {elapsed:.1f}s")

    usage = result.get("token_usage") or {}
    if usage.get("total"):
        print(
            f"--- tokens: input={usage['input']}  output={usage['output']}  "
            f"total={usage['total']}"
        )
        for model, stats in (usage.get("by_model") or {}).items():
            print(
                f"      {model}: input={stats['input']}  "
                f"output={stats['output']}  calls={stats['calls']}"
            )

    return 1 if "error" in result else 0


if __name__ == "__main__":
    sys.exit(main())
