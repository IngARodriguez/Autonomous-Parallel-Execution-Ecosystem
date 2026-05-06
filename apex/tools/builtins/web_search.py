"""``web_search(query, max_results=5)`` — external web search.

The second tool in APEX that makes outbound network calls (the
first is ``run_pip_audit``). The provider is chosen at call time
based on env-var configuration; see
:mod:`apex.tools.builtins._search_providers` for the dispatch
rules.

Output format mirrors the local tools — bulleted plain text with
``[title](url)`` followed by a snippet — so the model can cite the
URL directly under the citations contract:

    {"claim": "...", "source": "web_search", "ref": "https://..."}

Honesty notes the agent should follow:

* The snippet is a *summary*, not the source of truth. Citations
  must point at the URL, not at "the snippet said X".
* Search results may be wrong, outdated or adversarial (SEO spam).
  Treat the URL as a lead, not a verdict.
* Verifying a claim by web_search alone is weaker than verifying
  it by ``read_file`` of a known-trusted source — the Red Team is
  expected to flag claims supported only by web_search citations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from apex.tools.base import ToolResult
from apex.tools.builtins._search_providers import (
    SearchProviderError,
    SearchResult,
    select_provider,
)
from apex.tools.workspace import WorkspaceRoot


_DEFAULT_MAX_RESULTS: int = 5
_HARD_MAX_RESULTS: int = 10


@dataclass(frozen=True)
class _WebSearch:
    name: str = "web_search"
    description: str = (
        "Search the web for information. NETWORK CALL: hits an external "
        "search provider (Tavily / Brave / DuckDuckGo) configured via "
        "APEX_SEARCH_PROVIDER + the corresponding API key env var, with "
        "DuckDuckGo HTML as the no-key fallback. Returns up to 10 hits "
        "per query (default 5)."
    )
    schema: dict[str, Any] = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {
                    "type": "integer",
                    "description": (
                        f"max hits to return (default {_DEFAULT_MAX_RESULTS}, "
                        f"hard cap {_HARD_MAX_RESULTS})"
                    ),
                },
            },
            "required": ["query"],
        }
    )

    def run(
        self, args: dict[str, Any], *, workspace: WorkspaceRoot
    ) -> ToolResult:
        # ``workspace`` is unused — web_search is external by design,
        # not anchored to the filesystem. Keeping the signature
        # uniform with the other builtins lets ``ToolRegistry`` treat
        # every tool the same way.
        del workspace

        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(ok=False, output="missing required arg: query")

        try:
            max_results = min(
                int(args.get("max_results", _DEFAULT_MAX_RESULTS)),
                _HARD_MAX_RESULTS,
            )
        except (TypeError, ValueError):
            max_results = _DEFAULT_MAX_RESULTS
        if max_results <= 0:
            max_results = _DEFAULT_MAX_RESULTS

        provider = select_provider()
        if provider is None:
            return ToolResult(
                ok=False,
                output=(
                    "no search provider configured. Set "
                    "APEX_TAVILY_API_KEY or APEX_BRAVE_API_KEY, or remove "
                    "APEX_SEARCH_PROVIDER to fall back to DuckDuckGo."
                ),
            )

        try:
            results = provider.search(query.strip(), max_results)
        except SearchProviderError as exc:
            return ToolResult(
                ok=False,
                output=f"web_search failed ({provider.name}): {exc}",
            )
        except Exception as exc:  # noqa: BLE001 — last-resort safety net
            return ToolResult(
                ok=False,
                output=f"web_search crashed ({provider.name}): {exc!r}",
            )

        return ToolResult(
            ok=True,
            output=_format_results(query, provider.name, results),
        )


def _format_results(
    query: str, provider_name: str, results: list[SearchResult]
) -> str:
    """Render a search response as compact, model-readable text."""
    if not results:
        return f"({provider_name}: no results for {query!r})"

    lines: list[str] = [
        f"web_search results from {provider_name} for {query!r}: "
        f"{len(results)} hits"
    ]
    for index, hit in enumerate(results, start=1):
        title = hit.title or "(no title)"
        url = hit.url or "(no url)"
        snippet = hit.snippet or "(no snippet)"
        lines.append(f"{index}. {title}")
        lines.append(f"   {url}")
        lines.append(f"   {snippet}")
    return "\n".join(lines)


WEB_SEARCH = _WebSearch()

__all__ = ["WEB_SEARCH"]
