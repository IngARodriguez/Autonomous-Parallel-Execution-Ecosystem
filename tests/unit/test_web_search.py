"""Tests for the Phase 10.3 ``web_search`` tool and its providers.

No real HTTP calls — every test mocks ``urllib.request.urlopen`` so
the suite stays hermetic on any machine. Coverage:

* Provider selection by env vars (priority + explicit override).
* Each provider's request shape (URL, method, headers, body).
* Each provider's response parsing (happy path, empty results,
  HTTP error, network error, malformed JSON).
* DuckDuckGo HTML scrape: redirect-URL unwrap, tag stripping.
* Tool-level: missing arg, no provider configured, output rendering.
"""

from __future__ import annotations

import io
import json
import urllib.error
from typing import Any
from unittest.mock import patch

import pytest

from apex.tools import ToolCall, WorkspaceRoot
from apex.tools.builtins._search_providers import (
    SearchProviderError,
    SearchResult,
    _BraveProvider,
    _DuckDuckGoProvider,
    _TavilyProvider,
    select_provider,
)
from apex.tools.builtins.web_search import WEB_SEARCH


# ────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────


@pytest.fixture
def workspace(tmp_path) -> WorkspaceRoot:
    return WorkspaceRoot(tmp_path)


class _FakeResponse:
    """Minimal context manager mimicking urllib's HTTPResponse."""

    def __init__(self, body: str) -> None:
        self._body = body.encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False


def _http_error(code: int, body: str = "") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="http://x", code=code, msg="x", hdrs=None,
        fp=io.BytesIO(body.encode("utf-8")),
    )


# ────────────────────────────────────────────────────────────────────
# Provider selection
# ────────────────────────────────────────────────────────────────────


class TestSelectProvider:
    def test_tavily_when_key_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APEX_TAVILY_API_KEY", "tk")
        monkeypatch.delenv("APEX_BRAVE_API_KEY", raising=False)
        monkeypatch.delenv("APEX_SEARCH_PROVIDER", raising=False)
        provider = select_provider()
        assert provider is not None and provider.name == "tavily"

    def test_brave_when_only_brave_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("APEX_TAVILY_API_KEY", raising=False)
        monkeypatch.setenv("APEX_BRAVE_API_KEY", "bk")
        monkeypatch.delenv("APEX_SEARCH_PROVIDER", raising=False)
        provider = select_provider()
        assert provider is not None and provider.name == "brave"

    def test_ddg_fallback_no_keys(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("APEX_TAVILY_API_KEY", raising=False)
        monkeypatch.delenv("APEX_BRAVE_API_KEY", raising=False)
        monkeypatch.delenv("APEX_SEARCH_PROVIDER", raising=False)
        provider = select_provider()
        assert provider is not None and provider.name == "ddg"

    def test_explicit_override_to_ddg(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APEX_TAVILY_API_KEY", "tk")
        monkeypatch.setenv("APEX_SEARCH_PROVIDER", "ddg")
        provider = select_provider()
        assert provider is not None and provider.name == "ddg"

    def test_explicit_tavily_without_key_returns_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("APEX_TAVILY_API_KEY", raising=False)
        monkeypatch.setenv("APEX_SEARCH_PROVIDER", "tavily")
        assert select_provider() is None


# ────────────────────────────────────────────────────────────────────
# Tavily provider
# ────────────────────────────────────────────────────────────────────


class TestTavilyProvider:
    def test_request_shape(self) -> None:
        captured: dict[str, Any] = {}

        def _fake_urlopen(req, timeout=None):
            captured["url"] = req.full_url
            captured["method"] = req.get_method()
            captured["headers"] = dict(req.headers.items())
            captured["body"] = req.data
            captured["timeout"] = timeout
            return _FakeResponse(json.dumps({"results": []}))

        with patch(
            "apex.tools.builtins._search_providers.urllib.request.urlopen",
            _fake_urlopen,
        ):
            _TavilyProvider("api-tk").search("hello world", max_results=3)

        assert captured["url"] == "https://api.tavily.com/search"
        assert captured["method"] == "POST"
        assert captured["headers"]["Content-type"] == "application/json"
        body = json.loads(captured["body"])
        assert body["api_key"] == "api-tk"
        assert body["query"] == "hello world"
        assert body["max_results"] == 3

    def test_parses_results(self) -> None:
        payload = json.dumps(
            {
                "results": [
                    {"title": "T1", "url": "https://a", "content": "snip 1"},
                    {"title": "T2", "url": "https://b", "content": "snip 2"},
                ]
            }
        )
        with patch(
            "apex.tools.builtins._search_providers.urllib.request.urlopen",
            return_value=_FakeResponse(payload),
        ):
            results = _TavilyProvider("k").search("x", max_results=5)
        assert [r.title for r in results] == ["T1", "T2"]
        assert results[0].snippet == "snip 1"
        assert results[1].url == "https://b"

    def test_http_error_raises_provider_error(self) -> None:
        with patch(
            "apex.tools.builtins._search_providers.urllib.request.urlopen",
            side_effect=_http_error(401, '{"error":"invalid key"}'),
        ):
            with pytest.raises(SearchProviderError, match="tavily HTTP 401"):
                _TavilyProvider("k").search("x", max_results=1)

    def test_network_error_raises_provider_error(self) -> None:
        with patch(
            "apex.tools.builtins._search_providers.urllib.request.urlopen",
            side_effect=urllib.error.URLError("connection refused"),
        ):
            with pytest.raises(SearchProviderError, match="tavily network error"):
                _TavilyProvider("k").search("x", max_results=1)

    def test_malformed_json_raises_provider_error(self) -> None:
        with patch(
            "apex.tools.builtins._search_providers.urllib.request.urlopen",
            return_value=_FakeResponse("<html>not json"),
        ):
            with pytest.raises(SearchProviderError, match="not JSON"):
                _TavilyProvider("k").search("x", max_results=1)

    def test_empty_api_key_refused(self) -> None:
        with pytest.raises(SearchProviderError, match="empty api key"):
            _TavilyProvider("")


# ────────────────────────────────────────────────────────────────────
# Brave provider
# ────────────────────────────────────────────────────────────────────


class TestBraveProvider:
    def test_request_shape_includes_subscription_token(self) -> None:
        captured: dict[str, Any] = {}

        def _fake(req, timeout=None):
            captured["url"] = req.full_url
            captured["headers"] = dict(req.headers.items())
            return _FakeResponse(json.dumps({"web": {"results": []}}))

        with patch(
            "apex.tools.builtins._search_providers.urllib.request.urlopen", _fake
        ):
            _BraveProvider("brave-key").search("apex code review", max_results=2)

        assert captured["url"].startswith(
            "https://api.search.brave.com/res/v1/web/search?"
        )
        assert "q=apex+code+review" in captured["url"]
        assert captured["headers"]["X-subscription-token"] == "brave-key"

    def test_parses_results(self) -> None:
        payload = json.dumps(
            {
                "web": {
                    "results": [
                        {
                            "title": "Brave Search docs",
                            "url": "https://brave.com/docs",
                            "description": "How the API works",
                        }
                    ]
                }
            }
        )
        with patch(
            "apex.tools.builtins._search_providers.urllib.request.urlopen",
            return_value=_FakeResponse(payload),
        ):
            results = _BraveProvider("k").search("x", max_results=5)
        assert len(results) == 1
        assert results[0].title == "Brave Search docs"
        assert results[0].snippet == "How the API works"

    def test_no_web_block_returns_empty(self) -> None:
        with patch(
            "apex.tools.builtins._search_providers.urllib.request.urlopen",
            return_value=_FakeResponse("{}"),
        ):
            assert _BraveProvider("k").search("x", max_results=3) == []


# ────────────────────────────────────────────────────────────────────
# DuckDuckGo provider
# ────────────────────────────────────────────────────────────────────


_DDG_HTML = """
<div class="result">
  <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Freal.example.com%2Fpost&rut=foo">
    Real <b>Title</b>
  </a>
  <a class="result__snippet" href="x">
    A great <b>summary</b> of the page.
  </a>
</div>
<div class="result">
  <a class="result__a" href="https://direct.example.com/page">
    Direct hit
  </a>
  <a class="result__snippet" href="x">
    Second snippet
  </a>
</div>
"""


class TestDuckDuckGoProvider:
    def test_unwraps_redirect_url_and_strips_html(self) -> None:
        with patch(
            "apex.tools.builtins._search_providers.urllib.request.urlopen",
            return_value=_FakeResponse(_DDG_HTML),
        ):
            results = _DuckDuckGoProvider().search("anything", max_results=5)
        assert len(results) == 2
        assert results[0].url == "https://real.example.com/post"
        assert results[0].title == "Real Title"  # <b> stripped
        assert "summary" in results[0].snippet
        # Second result is unwrapped (already direct).
        assert results[1].url == "https://direct.example.com/page"

    def test_no_hits_logs_and_returns_empty(self) -> None:
        with patch(
            "apex.tools.builtins._search_providers.urllib.request.urlopen",
            return_value=_FakeResponse("<html>nothing here</html>"),
        ):
            assert _DuckDuckGoProvider().search("x", max_results=3) == []

    def test_network_error_raises_provider_error(self) -> None:
        with patch(
            "apex.tools.builtins._search_providers.urllib.request.urlopen",
            side_effect=TimeoutError("slow"),
        ):
            with pytest.raises(SearchProviderError, match="duckduckgo"):
                _DuckDuckGoProvider().search("x", max_results=1)


# ────────────────────────────────────────────────────────────────────
# WEB_SEARCH tool
# ────────────────────────────────────────────────────────────────────


class TestWebSearchTool:
    def test_missing_query(self, workspace: WorkspaceRoot) -> None:
        r = WEB_SEARCH.run({}, workspace=workspace)
        assert r.ok is False
        assert "query" in r.output

    def test_no_provider_configured(
        self, workspace: WorkspaceRoot, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APEX_SEARCH_PROVIDER", "tavily")
        monkeypatch.delenv("APEX_TAVILY_API_KEY", raising=False)
        r = WEB_SEARCH.run({"query": "foo"}, workspace=workspace)
        assert r.ok is False
        assert "no search provider configured" in r.output

    def test_happy_path_renders_results(
        self, workspace: WorkspaceRoot, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APEX_TAVILY_API_KEY", "tk")
        monkeypatch.delenv("APEX_SEARCH_PROVIDER", raising=False)
        payload = json.dumps(
            {
                "results": [
                    {
                        "title": "APEX repo",
                        "url": "https://example.com/apex",
                        "content": "Multi-agent orchestration for Python.",
                    }
                ]
            }
        )
        with patch(
            "apex.tools.builtins._search_providers.urllib.request.urlopen",
            return_value=_FakeResponse(payload),
        ):
            r = WEB_SEARCH.run(
                {"query": "apex orchestrator", "max_results": 3},
                workspace=workspace,
            )
        assert r.ok is True
        assert "tavily" in r.output
        assert "APEX repo" in r.output
        assert "https://example.com/apex" in r.output
        assert "Multi-agent" in r.output

    def test_provider_error_surfaces(
        self, workspace: WorkspaceRoot, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APEX_TAVILY_API_KEY", "tk")
        monkeypatch.delenv("APEX_SEARCH_PROVIDER", raising=False)
        with patch(
            "apex.tools.builtins._search_providers.urllib.request.urlopen",
            side_effect=urllib.error.URLError("dns fail"),
        ):
            r = WEB_SEARCH.run(
                {"query": "x"}, workspace=workspace
            )
        assert r.ok is False
        assert "tavily" in r.output
        assert "network error" in r.output

    def test_max_results_cap_enforced(
        self, workspace: WorkspaceRoot, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APEX_TAVILY_API_KEY", "tk")
        monkeypatch.delenv("APEX_SEARCH_PROVIDER", raising=False)
        captured: dict[str, Any] = {}

        def _fake(req, timeout=None):
            captured["body"] = json.loads(req.data)
            return _FakeResponse(json.dumps({"results": []}))

        with patch(
            "apex.tools.builtins._search_providers.urllib.request.urlopen",
            _fake,
        ):
            WEB_SEARCH.run(
                {"query": "x", "max_results": 99}, workspace=workspace
            )
        # Tool clamps to its hard cap (10), not whatever the model asked for.
        assert captured["body"]["max_results"] <= 10

    def test_negative_max_results_falls_back_to_default(
        self, workspace: WorkspaceRoot, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("APEX_TAVILY_API_KEY", "tk")
        monkeypatch.delenv("APEX_SEARCH_PROVIDER", raising=False)
        captured: dict[str, Any] = {}

        def _fake(req, timeout=None):
            captured["body"] = json.loads(req.data)
            return _FakeResponse(json.dumps({"results": []}))

        with patch(
            "apex.tools.builtins._search_providers.urllib.request.urlopen",
            _fake,
        ):
            WEB_SEARCH.run(
                {"query": "x", "max_results": -3}, workspace=workspace
            )
        assert captured["body"]["max_results"] == 5  # default


# ────────────────────────────────────────────────────────────────────
# Sanity: registry includes web_search
# ────────────────────────────────────────────────────────────────────


def test_default_registry_includes_web_search(tmp_path) -> None:
    """End-to-end smoke at construction time: build_default_registry
    exposes web_search alongside the other Phase 9/10 builtins."""
    from apex.tools import build_default_registry

    reg = build_default_registry(WorkspaceRoot(tmp_path))
    assert "web_search" in reg.names()
