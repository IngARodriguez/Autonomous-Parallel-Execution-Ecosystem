"""Pluggable search-provider backends for the ``web_search`` tool.

Three providers, selected at runtime by env-var presence:

1. **Tavily** — purpose-built API for AI agents, returns clean
   snippets and an optional synthesised answer. Activated by
   ``APEX_TAVILY_API_KEY``.
2. **Brave Search** — independent index with a free tier and no
   ML-summarisation surface. Activated by ``APEX_BRAVE_API_KEY``.
3. **DuckDuckGo HTML** — fallback that scrapes the public HTML
   page; no API key needed but brittle (depends on DDG markup).

The selection priority is Tavily > Brave > DDG. Operators with
multiple keys configured pick implicitly via the order; force a
specific provider by unsetting the others or by using
``APEX_SEARCH_PROVIDER`` (``tavily`` | ``brave`` | ``ddg``) which
overrides the order entirely.

All providers go through stdlib :mod:`urllib.request` — no new
runtime dependencies. HTTPS verification stays on by default;
``HTTP_PROXY`` / ``HTTPS_PROXY`` env vars are honoured natively.
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Optional, Protocol

_logger = logging.getLogger(__name__)

#: Hard timeout per HTTP request. Web search is interactive — the
#: model is waiting on the result before it can produce its next
#: turn — so a slow provider should fail fast and let the worker
#: try again with a narrower query.
_REQUEST_TIMEOUT_SECONDS: float = 15.0

#: User-Agent string sent on every request. DuckDuckGo HTML rejects
#: requests without a UA; using a plain non-empty string keeps the
#: scrape working without pretending to be a real browser.
_USER_AGENT: str = "APEX-WebSearch/1.0 (+https://example.invalid/apex)"


@dataclass(frozen=True)
class SearchResult:
    """One search hit returned to the worker.

    ``snippet`` is clipped at the provider boundary (~300 chars per
    hit) so the eventual rendered output stays well under the
    registry's general truncation cap.
    """

    title: str
    url: str
    snippet: str


class SearchProviderError(Exception):
    """Raised by a provider when the request itself failed.

    Distinct from "no results" (which is a normal empty list); this
    signals a network / auth / parse failure that the tool layer
    surfaces as ``ToolResult(ok=False, ...)``.
    """


class _SearchProvider(Protocol):
    """Provider contract — name + ``search``."""

    name: str

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        ...


# ---------------------------------------------------------------------------
# Tavily
# ---------------------------------------------------------------------------


class _TavilyProvider:
    """Tavily Search API client (https://tavily.com/).

    Sends POST to ``https://api.tavily.com/search`` with the API key
    in the body (Tavily's documented auth pattern). Response shape:
    ``{"results": [{"title", "url", "content", "score"}, ...]}``.
    """

    name: str = "tavily"
    _ENDPOINT: str = "https://api.tavily.com/search"

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise SearchProviderError("tavily: empty api key")
        self._api_key = api_key

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        payload = json.dumps(
            {
                "api_key": self._api_key,
                "query": query,
                "max_results": max(1, min(int(max_results), 10)),
                "search_depth": "basic",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self._ENDPOINT,
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "User-Agent": _USER_AGENT,
            },
        )
        try:
            with urllib.request.urlopen(
                req, timeout=_REQUEST_TIMEOUT_SECONDS
            ) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            body = (
                (exc.read() or b"").decode("utf-8", errors="replace")
                if hasattr(exc, "read")
                else ""
            )
            raise SearchProviderError(
                f"tavily HTTP {exc.code}: {body[:300]}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SearchProviderError(f"tavily network error: {exc}") from exc

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise SearchProviderError(
                f"tavily: response was not JSON ({exc})"
            ) from exc

        results = data.get("results")
        if not isinstance(results, list):
            return []
        out: list[SearchResult] = []
        for entry in results[: int(max_results)]:
            if not isinstance(entry, dict):
                continue
            out.append(
                SearchResult(
                    title=str(entry.get("title") or "").strip(),
                    url=str(entry.get("url") or "").strip(),
                    snippet=str(entry.get("content") or "").strip()[:400],
                )
            )
        return out


# ---------------------------------------------------------------------------
# Brave
# ---------------------------------------------------------------------------


class _BraveProvider:
    """Brave Search API client (https://brave.com/search/api/).

    GET to ``https://api.search.brave.com/res/v1/web/search`` with
    ``X-Subscription-Token`` header. Response shape contains
    ``web.results[]`` with ``title``, ``url``, ``description``.
    """

    name: str = "brave"
    _ENDPOINT: str = "https://api.search.brave.com/res/v1/web/search"

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise SearchProviderError("brave: empty api key")
        self._api_key = api_key

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        params = urllib.parse.urlencode(
            {"q": query, "count": max(1, min(int(max_results), 20))}
        )
        url = f"{self._ENDPOINT}?{params}"
        req = urllib.request.Request(
            url,
            method="GET",
            headers={
                "Accept": "application/json",
                "User-Agent": _USER_AGENT,
                "X-Subscription-Token": self._api_key,
            },
        )
        try:
            with urllib.request.urlopen(
                req, timeout=_REQUEST_TIMEOUT_SECONDS
            ) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            body = (
                (exc.read() or b"").decode("utf-8", errors="replace")
                if hasattr(exc, "read")
                else ""
            )
            raise SearchProviderError(
                f"brave HTTP {exc.code}: {body[:300]}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SearchProviderError(f"brave network error: {exc}") from exc

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise SearchProviderError(
                f"brave: response was not JSON ({exc})"
            ) from exc

        web = data.get("web") if isinstance(data, dict) else None
        results = web.get("results") if isinstance(web, dict) else None
        if not isinstance(results, list):
            return []
        out: list[SearchResult] = []
        for entry in results[: int(max_results)]:
            if not isinstance(entry, dict):
                continue
            out.append(
                SearchResult(
                    title=str(entry.get("title") or "").strip(),
                    url=str(entry.get("url") or "").strip(),
                    snippet=str(entry.get("description") or "").strip()[:400],
                )
            )
        return out


# ---------------------------------------------------------------------------
# DuckDuckGo HTML scrape (no API key)
# ---------------------------------------------------------------------------


class _DuckDuckGoProvider:
    """DuckDuckGo HTML page scraper.

    Fallback for operators without a paid search key. Sends a POST
    to ``https://html.duckduckgo.com/html/`` and pulls hits out of
    the resulting HTML with a small regex pair. The markup is
    relatively stable but **not a contract** — DDG can change it any
    time. When parsing breaks, the provider returns ``[]`` plus a
    warning log; the tool surface stays the same so the rest of the
    system is unaffected.
    """

    name: str = "ddg"
    _ENDPOINT: str = "https://html.duckduckgo.com/html/"

    # Each result lives inside <a class="result__a" href="<encoded>">title</a>
    # with the snippet a little later in <a class="result__snippet">snippet</a>.
    # Two regexes chained — pragmatic for v1.
    _RESULT_RE = re.compile(
        r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        re.DOTALL | re.IGNORECASE,
    )
    _SNIPPET_RE = re.compile(
        r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>',
        re.DOTALL | re.IGNORECASE,
    )

    def search(self, query: str, max_results: int) -> list[SearchResult]:
        payload = urllib.parse.urlencode({"q": query}).encode("utf-8")
        req = urllib.request.Request(
            self._ENDPOINT,
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": _USER_AGENT,
            },
        )
        try:
            with urllib.request.urlopen(
                req, timeout=_REQUEST_TIMEOUT_SECONDS
            ) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            raise SearchProviderError(
                f"duckduckgo HTTP {exc.code}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SearchProviderError(
                f"duckduckgo network error: {exc}"
            ) from exc

        titles_urls = self._RESULT_RE.findall(raw)
        snippets = self._SNIPPET_RE.findall(raw)

        if not titles_urls:
            _logger.warning(
                "duckduckgo HTML scrape produced 0 hits — markup may have changed"
            )
            return []

        results: list[SearchResult] = []
        for index, (raw_url, raw_title) in enumerate(titles_urls[: int(max_results)]):
            url = self._unwrap_ddg_url(raw_url)
            title = _strip_html(raw_title)
            snippet = _strip_html(snippets[index]) if index < len(snippets) else ""
            results.append(
                SearchResult(
                    title=title,
                    url=url,
                    snippet=snippet[:400],
                )
            )
        return results

    @staticmethod
    def _unwrap_ddg_url(raw: str) -> str:
        """DDG wraps result URLs in a redirect like ``//duckduckgo.com/l/?...&uddg=<encoded>``.

        Pull the actual destination out of ``uddg`` when present;
        otherwise return the raw href so we don't break on the few
        result kinds that aren't wrapped (e.g. instant answers).
        """
        if "uddg=" not in raw:
            return raw if raw.startswith("http") else f"https:{raw}"
        try:
            qs = raw.split("?", 1)[1]
            params = urllib.parse.parse_qs(qs)
            uddg = params.get("uddg", [""])[0]
            return urllib.parse.unquote(uddg) or raw
        except Exception:  # noqa: BLE001 — fallback to raw on any parse issue
            return raw


_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(text: str) -> str:
    """Remove HTML tags and collapse whitespace.

    DDG's title field embeds ``<b>...</b>`` highlight tags; the
    snippet field too. We don't need a full HTML parser for that —
    a tag stripper plus ``html.unescape`` for entities is enough.
    """
    import html

    cleaned = _HTML_TAG_RE.sub("", text)
    cleaned = html.unescape(cleaned)
    return " ".join(cleaned.split())


# ---------------------------------------------------------------------------
# Provider selection
# ---------------------------------------------------------------------------


def select_provider() -> Optional[_SearchProvider]:
    """Return the active search provider based on env vars.

    Priority:

    1. ``APEX_SEARCH_PROVIDER`` set to ``tavily`` | ``brave`` | ``ddg``
       — explicit override; if the chosen provider needs an API key
       and that key is missing, return ``None``.
    2. ``APEX_TAVILY_API_KEY`` set → Tavily.
    3. ``APEX_BRAVE_API_KEY`` set → Brave.
    4. Fallback → DuckDuckGo HTML.

    Returns ``None`` only when the explicit override picks a paid
    provider with no key. The DDG fallback always returns a real
    instance, so callers under default config never see ``None``.
    """
    explicit = os.environ.get("APEX_SEARCH_PROVIDER", "").strip().lower()

    if explicit == "tavily":
        key = os.environ.get("APEX_TAVILY_API_KEY", "")
        return _TavilyProvider(key) if key else None
    if explicit == "brave":
        key = os.environ.get("APEX_BRAVE_API_KEY", "")
        return _BraveProvider(key) if key else None
    if explicit == "ddg":
        return _DuckDuckGoProvider()

    tavily_key = os.environ.get("APEX_TAVILY_API_KEY", "")
    if tavily_key:
        return _TavilyProvider(tavily_key)
    brave_key = os.environ.get("APEX_BRAVE_API_KEY", "")
    if brave_key:
        return _BraveProvider(brave_key)
    return _DuckDuckGoProvider()


__all__ = [
    "SearchProviderError",
    "SearchResult",
    "select_provider",
]
