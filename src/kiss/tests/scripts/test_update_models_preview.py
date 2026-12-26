# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for preview model handling in update_models.py compute_changes."""

import json
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest

import kiss.scripts.update_models as mod
from kiss.core.config import DEFAULT_CONFIG
from kiss.scripts.update_models import (
    _add_codex_candidates,
    _assume_untested_capabilities,
    apply_updates_to_file,
    compute_changes,
    fetch_anthropic,
    fetch_bedrock,
    fetch_gemini,
    fetch_openai,
    find_deprecated_models,
)
from kiss.tests.scripts.test_update_models_decisions import _loopback_server


def _make_current() -> dict[str, dict]:
    """Minimal current MODEL_INFO for testing."""
    return {
        "openrouter/google/gemini-2.5-flash": {
            "context_length": 1048576,
            "input_price_per_1M": 0.30,
            "output_price_per_1M": 2.50,
            "fc": True,
            "emb": False,
            "gen": True,
        },
    }


def test_openrouter_preview_with_zero_pricing_is_added():
    """Free preview models from OpenRouter should be added."""
    current = _make_current()
    openrouter = {
        "openrouter/acme/cool-model-preview": {
            "context_length": 128000,
            "input_price_per_1M": 0.0,
            "output_price_per_1M": 0.0,
            "source": "openrouter",
        },
    }
    _, new_models = compute_changes(current, openrouter, {}, {}, {})
    names = [m["name"] for m in new_models]
    assert "openrouter/acme/cool-model-preview" in names
    model = next(m for m in new_models if m["name"] == "openrouter/acme/cool-model-preview")
    assert model["needs_pricing"] is True


def test_openrouter_variant_endpoints_still_skipped():
    """Variant endpoints (:free, :thinking) should still be skipped."""
    current = _make_current()
    openrouter = {
        "openrouter/acme/model-preview:free": {
            "context_length": 128000,
            "input_price_per_1M": 0.0,
            "output_price_per_1M": 0.0,
            "source": "openrouter",
        },
    }
    _, new_models = compute_changes(current, openrouter, {}, {}, {})
    names = [m["name"] for m in new_models]
    assert "openrouter/acme/model-preview:free" not in names


def test_gemini_preview_model_is_added():
    """Preview models from Gemini should be added (they always have needs_pricing)."""
    current = _make_current()
    gemini = {
        "gemini-99-flash-preview": {
            "context_length": 1048576,
            "source": "gemini",
            "is_embedding": False,
            "is_generation": True,
        },
    }
    _, new_models = compute_changes(current, {}, gemini, {}, {})
    names = [m["name"] for m in new_models]
    assert "gemini-99-flash-preview" in names
    model = next(m for m in new_models if m["name"] == "gemini-99-flash-preview")
    assert model["needs_pricing"] is True


def test_existing_model_not_duplicated():
    """Models already in current should not be added as new."""
    current = _make_current()
    openrouter = {
        "openrouter/google/gemini-2.5-flash": {
            "context_length": 1048576,
            "input_price_per_1M": 0.30,
            "output_price_per_1M": 2.50,
            "source": "openrouter",
        },
    }
    updates, new_models = compute_changes(current, openrouter, {}, {}, {})
    new_names = [m["name"] for m in new_models]
    assert "openrouter/google/gemini-2.5-flash" not in new_names
    assert len(updates) == 0


def test_codex_candidates_added_from_codex_models_json():
    """Only models in the Codex CLI models.json get codex/ entries."""
    current = _make_current()
    codex_slugs = {"gpt-5.5", "gpt-5.4", "gpt-5.4-mini"}
    _, new_models = compute_changes(
        current, {}, {}, {}, {}, codex_slugs=codex_slugs
    )
    names = {m["name"] for m in new_models}
    for expected in (
        "codex/gpt-5.5",
        "codex/gpt-5.4",
        "codex/gpt-5.4-mini",
    ):
        assert expected in names
    assert "codex/gpt-5.5-pro" not in names
    for nm in new_models:
        if nm["name"].startswith("codex/"):
            assert nm["input_price_per_1M"] == 0.0
            assert nm["output_price_per_1M"] == 0.0
            assert nm["source"] == "codex"
            assert nm["needs_pricing"] is False
            assert nm["gen"] is True
            assert nm["fc"] is True
            assert nm["emb"] is False
            assert nm["context_length"] >= 400000


def test_codex_candidate_uses_openrouter_context_when_available():
    """Context length for codex/<name> should come from OpenRouter when present."""
    current: dict[str, dict] = {}
    codex_slugs = {"gpt-5.5"}
    openrouter = {
        "openrouter/openai/gpt-5.5": {
            "context_length": 900000,
            "input_price_per_1M": 5.0,
            "output_price_per_1M": 30.0,
            "source": "openrouter",
        },
    }
    new_models: list[dict] = []
    _add_codex_candidates(codex_slugs, current, openrouter, new_models)
    [entry] = [m for m in new_models if m["name"] == "codex/gpt-5.5"]
    assert entry["context_length"] == 900000


def test_codex_candidate_only_adds_supported_slugs():
    """Only slugs from the Codex CLI models.json should get entries."""
    current: dict[str, dict] = {}
    codex_slugs = {"gpt-5.5", "gpt-5.4"}
    new_models: list[dict] = []
    _add_codex_candidates(codex_slugs, current, {}, new_models)
    names = {m["name"] for m in new_models}
    assert names == {"codex/gpt-5.5", "codex/gpt-5.4"}


def test_codex_candidate_skips_unsupported_models():
    """Models not in the Codex models.json must not get codex/ entries."""
    current: dict[str, dict] = {}
    codex_slugs: set[str] = set()
    new_models: list[dict] = []
    _add_codex_candidates(codex_slugs, current, {}, new_models)
    assert new_models == []


def test_codex_candidate_not_added_when_already_present():
    """codex/<name> already in current MODEL_INFO must not be re-added."""
    current = {
        "codex/gpt-5.4": {
            "context_length": 400000,
            "input_price_per_1M": 0.0,
            "output_price_per_1M": 0.0,
            "fc": True,
            "emb": False,
            "gen": True,
        },
    }
    codex_slugs = {"gpt-5.4", "gpt-5.5"}
    new_models: list[dict] = []
    _add_codex_candidates(codex_slugs, current, {}, new_models)
    names = {m["name"] for m in new_models}
    assert "codex/gpt-5.4" not in names
    assert "codex/gpt-5.5" in names


def test_openrouter_preview_zero_context_not_added():
    """Preview models with zero context length should not be added."""
    current = _make_current()
    openrouter = {
        "openrouter/acme/cool-model-preview": {
            "context_length": 0,
            "input_price_per_1M": 0.0,
            "output_price_per_1M": 0.0,
            "source": "openrouter",
        },
    }
    _, new_models = compute_changes(current, openrouter, {}, {}, {})
    names = [m["name"] for m in new_models]
    assert "openrouter/acme/cool-model-preview" not in names


def test_find_deprecated_codex_entries_with_slugs():
    """codex/* models not in the Codex CLI models.json should be deprecated.

    codex/default is always kept. When codex_slugs is provided, only models
    whose slug appears in the set are kept; all others are deprecated.
    When codex_slugs is None (fetch failed), no codex models are deprecated.
    """
    current = {
        "codex/default": {"source": "codex"},
        "codex/gpt-5.5": {"source": "codex"},
        "codex/gpt-5.5-pro": {"source": "codex"},
        "codex/gpt-5.4": {"source": "codex"},
        "codex/gpt-5.3": {"source": "codex"},
        "gpt-foo-removed": {"source": "openai"},
    }
    codex_slugs = {"gpt-5.5", "gpt-5.4"}
    openai = {"gpt-5": {"source": "openai"}, "gpt-5-2025-08-07": {"source": "openai"}}
    deprecated = find_deprecated_models(
        current, {}, {}, {}, openai, codex_slugs=codex_slugs
    )
    reasons = {d["name"]: d["reason"] for d in deprecated}
    assert "codex/default" not in reasons
    assert "codex/gpt-5.5" not in reasons
    assert "codex/gpt-5.4" not in reasons
    assert reasons["codex/gpt-5.3"] == "not in Codex CLI models.json"
    assert reasons["codex/gpt-5.5-pro"] == "excluded model"


def test_find_deprecated_codex_entries_without_slugs():
    """When codex_slugs is None (fetch failed), no codex models are deprecated."""
    current = {
        "codex/default": {"source": "codex"},
        "codex/gpt-5.5": {"source": "codex"},
    }
    deprecated = find_deprecated_models(
        current, {}, {}, {}, {}, codex_slugs=None
    )
    names = {d["name"] for d in deprecated}
    assert "codex/default" not in names
    assert "codex/gpt-5.5" not in names


def _gemini_model(model_id: str, *methods: str) -> dict[str, Any]:
    return {
        "name": f"models/{model_id}",
        "inputTokenLimit": 8192,
        "supportedGenerationMethods": list(methods),
    }


class _PagedListingHandler(BaseHTTPRequestHandler):
    """Serve two-page Gemini (``/gemini``) and Anthropic (``/anthropic``) listings.

    ``/openai`` is OpenAI's one-page listing of ids.

    Page two of each vendor is only reachable through the cursor page one
    returned (Gemini's ``nextPageToken`` as ``pageToken``, Anthropic's
    ``last_id`` as ``after_id``) and answers HTTP 500 when
    ``fail_second_page`` is set.  Every request's path and Anthropic key
    header are recorded.
    """

    fail_second_page: bool
    requests: list[str]
    anthropic_keys: list[str | None]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, D102
        return

    def do_GET(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        self.requests.append(self.path)
        query = parse_qs(urlsplit(self.path).query)
        if self.path.startswith("/gemini"):
            if "pageToken" in query:
                assert query["pageToken"] == ["page two/tok+en"]
                second = True
                listing: dict[str, Any] = {
                    "models": [_gemini_model("gemini-2.5-flash", "generateContent")]
                }
            else:
                second = False
                listing = {
                    "models": [
                        _gemini_model("gemini-3.8-flash", "generateContent"),
                        _gemini_model("gemini-embedding-001", "embedContent"),
                    ],
                    "nextPageToken": "page two/tok+en",
                }
        elif self.path.startswith("/openai"):
            second = False
            listing = {"data": [{"id": "gpt-7"}, {"id": "text-embedding-4-large"}]}
        else:
            self.anthropic_keys.append(self.headers.get("x-api-key"))
            if "after_id" in query:
                assert query["after_id"] == ["claude-opus-4-6"]
                second = True
                listing = {"data": [{"id": "claude-sonnet-4-5-20250929"}], "has_more": False}
            else:
                second = False
                listing = {
                    "data": [{"id": "claude-opus-4-6"}],
                    "has_more": True,
                    "last_id": "claude-opus-4-6",
                }
        status = 500 if second and self.fail_second_page else 200
        payload = json.dumps(listing).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@contextmanager
def _listing_server(
    monkeypatch: pytest.MonkeyPatch, handler: type[BaseHTTPRequestHandler]
) -> Iterator[str]:
    """Serve *handler* on loopback as the vendors' id listings; yield its base URL.

    The URLs and keys are the vendors' own again when the context ends.
    """
    with _loopback_server(handler) as base, monkeypatch.context() as local:
        local.setattr(mod, "GEMINI_MODELS_URL", f"{base}/gemini")
        local.setattr(mod, "ANTHROPIC_MODELS_URL", f"{base}/anthropic")
        local.setattr(mod, "OPENAI_MODELS_URL", f"{base}/openai")
        local.setenv("GEMINI_API_KEY", "gemini-key")
        local.setenv("ANTHROPIC_API_KEY", "anthropic-key")
        local.setenv("OPENAI_API_KEY", "openai-key")
        yield base


@contextmanager
def _paged_listings(
    monkeypatch: pytest.MonkeyPatch, fail_second_page: bool = False
) -> Iterator[type[_PagedListingHandler]]:
    """Point both vendor listing URLs at a local two-page server; yield its handler class."""
    state = {"fail_second_page": fail_second_page, "requests": [], "anthropic_keys": []}
    handler = type("_TwoPages", (_PagedListingHandler,), state)
    with _listing_server(monkeypatch, handler):
        yield handler


def _later_page_entries() -> dict[str, dict]:
    """Catalog entries that only page two of the listings vouches for."""
    entry = {
        "context_length": 8192,
        "input_price_per_1M": 1.0,
        "output_price_per_1M": 2.0,
        "fc": True,
        "emb": False,
        "gen": True,
    }
    return {
        name: dict(entry)
        for name in (
            "claude-sonnet-4-5-20250929",
            "cc/claude-sonnet-4-5-20250929",
            "gemini-2.5-flash",
        )
    }


def test_gemini_and_anthropic_listings_follow_every_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both fetchers walk the cursor chain, so page-two models are neither missed nor retired."""
    with _paged_listings(monkeypatch) as handler:
        gemini = fetch_gemini()
        anthropic = fetch_anthropic()
    assert set(gemini) == {"gemini-3.8-flash", "gemini-embedding-001", "gemini-2.5-flash"}
    assert gemini["gemini-embedding-001"] == {
        "context_length": 8192,
        "source": "gemini",
        "is_embedding": True,
        "is_generation": False,
    }
    assert set(anthropic) == {"claude-opus-4-6", "claude-sonnet-4-5-20250929"}
    # One request per page, the Gemini key on every page, the Anthropic
    # auth header repeated on the cursor page.
    assert len(handler.requests) == 4
    assert all("key=gemini-key" in p for p in handler.requests if p.startswith("/gemini"))
    assert handler.anthropic_keys == ["anthropic-key", "anthropic-key"]
    assert find_deprecated_models(_later_page_entries(), {}, anthropic, gemini, {}) == []


def test_skip_test_records_gemini_embedding_as_embedder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Gemini ``embedContent``-only model is catalogued as an embedder, not a tool caller.

    So is an OpenAI ``text-embedding-*`` id, which the listing of ids left unmarked.
    """
    catalog = tmp_path / "MODEL_INFO.json"
    catalog.write_text("{}\n")
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", catalog)
    with _paged_listings(monkeypatch):
        gemini = fetch_gemini()
        openai = fetch_openai()
    _, candidates = compute_changes({}, {}, gemini, {}, openai)
    by_name = {c["name"]: c for c in candidates}
    assert by_name["gemini-embedding-001"]["is_embedding"] is True
    assert by_name["gemini-embedding-001"]["is_generation"] is False
    assert by_name["gemini-3.8-flash"]["is_generation"] is True

    kept = _assume_untested_capabilities(candidates)
    apply_updates_to_file([], kept, [], {}, dry_run=False)
    written = json.loads(catalog.read_text())
    assert (
        written["gemini-embedding-001"]["gen"],
        written["gemini-embedding-001"]["emb"],
        written["gemini-embedding-001"]["fc"],
    ) == (False, True, False)
    assert (
        written["gemini-3.8-flash"]["gen"],
        written["gemini-3.8-flash"]["emb"],
        written["gemini-3.8-flash"]["fc"],
    ) == (True, False, True)
    flags = {name: tuple(written[name][flag] for flag in ("gen", "emb", "fc")) for name in openai}
    assert flags == {"gpt-7": (True, False, True), "text-embedding-4-large": (False, True, False)}


def test_failed_later_page_publishes_no_partial_listing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A page-two failure raises instead of returning page one as the whole listing.

    Each fetch sleeps api_get's real retry pauses (three seconds).
    """
    with _paged_listings(monkeypatch, fail_second_page=True) as handler:
        with pytest.raises(HTTPError):
            fetch_gemini()
        with pytest.raises(HTTPError):
            fetch_anthropic()
    assert sum("pageToken=" in path for path in handler.requests) == 3  # api_get's attempts
    # Nothing was returned, so nothing can be handed to find_deprecated_models;
    # an empty listing retires no one.
    assert find_deprecated_models(_later_page_entries(), {}, {}, {}, {}) == []


class _EndlessListingHandler(BaseHTTPRequestHandler):
    """Serve the pages of a Gemini, Anthropic or Bedrock listing that goes on.

    One body holds every vendor's fields.  Page *n* of a vendor (``admitted``
    holds the ``time.monotonic()`` moment each request of a vendor, named by
    its first path segment, reached the server) names ``cursors[n]`` as the
    cursor of the next page; past the end of ``cursors`` the listing is
    over, so a fetcher that follows whatever it is handed returns (and
    fails its test) instead of hanging.  Each answer waits ``delay`` seconds,
    or until ``released`` is set: :func:`_endless_listings` sets it on exit.
    """

    cursors: list[str | None]
    delay: float
    admitted: dict[str, list[float]]
    released: threading.Event

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, D102
        return

    def do_GET(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        vendor = urlsplit(self.path).path.split("/")[1]
        page = len(self.admitted.setdefault(vendor, []))
        self.admitted[vendor].append(time.monotonic())
        more = page < len(self.cursors)
        cursor = self.cursors[page] if more else None
        self.released.wait(self.delay)
        profile = {"inferenceProfileId": "us.anthropic.claude-opus-4-6-v1"}
        listing = {
            "models": [_gemini_model("gemini-3.8-flash", "generateContent")],
            "nextPageToken": cursor,
            "data": [{"id": "claude-opus-4-6"}],
            "has_more": more,
            "last_id": cursor,
            "modelSummaries": [],
            "inferenceProfileSummaries": [profile],
            "nextToken": cursor,
        }
        payload = json.dumps(listing).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@contextmanager
def _endless_listings(
    monkeypatch: pytest.MonkeyPatch, cursors: list[str | None], delay: float = 0.0
) -> Iterator[type[_EndlessListingHandler]]:
    """Point the Gemini, Anthropic and Bedrock listings at a local server handing out *cursors*.

    Yields the server's handler class; its answers still waiting are sent on exit, and the
    endpoint and keys are the caller's again.
    """
    released = threading.Event()
    state = {"cursors": cursors, "delay": delay, "admitted": {}, "released": released}
    handler = type("_Endless", (_EndlessListingHandler,), state)
    with _listing_server(monkeypatch, handler) as base, monkeypatch.context() as local:
        local.setenv("AWS_ENDPOINT_URL_BEDROCK", base)
        # botocore skips a configured endpoint URL when this is true.
        local.setenv("AWS_IGNORE_CONFIGURED_ENDPOINT_URLS", "false")
        key_pair = {
            "AWS_BEARER_TOKEN_BEDROCK": "",
            "AWS_ACCESS_KEY_ID": "AKIAIOSFODNN7EXAMPLE",
            "AWS_SECRET_ACCESS_KEY": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            "AWS_SESSION_TOKEN": "",
            "AWS_REGION": "us-east-1",
        }
        for field, value in key_pair.items():
            local.setattr(DEFAULT_CONFIG, field, value)
        try:
            yield handler
        finally:
            released.set()


def _await_request(handler: type[_EndlessListingHandler], vendor: str) -> None:
    """Return once *handler* was asked for a page of *vendor*.

    A request given up at its deadline is left running on its thread, which may not have
    reached the server yet; the bound of sixty seconds only keeps a lost one from hanging.
    """
    patience = time.monotonic() + 60
    while vendor not in handler.admitted and time.monotonic() < patience:
        time.sleep(0.01)


def _pages_before_cut(
    monkeypatch: pytest.MonkeyPatch,
    fetch: Any,
    vendor: str,
    cursors: list[str | None],
    delay: float,
    pages: int,
) -> tuple[int, int]:
    """Cut *fetch* of an :func:`_endless_listings` listing at its deadline.

    Return how many of *vendor*'s pages reached the server before the deadline, and in all.
    The deadline counts from the listing's start, which is after ``started``, so a request
    admitted before ``started + seconds`` was in flight, or answered, when the deadline
    fired.  The requests run on threads that a loaded machine may start late: a run in
    which fewer than *pages* of them got there in time proves nothing about the cut, and is
    repeated, on a server of its own, with a deadline four times longer.  The bound of
    thirty seconds only keeps a broken fetch from hanging.
    """
    cut = "still has pages at its deadline|did not finish within|still arriving at its deadline"
    for seconds in (0.2, 0.8, 3.2):
        monkeypatch.setattr(mod, "_PAGED_LISTING_DEADLINE_SECONDS", seconds)
        with _endless_listings(monkeypatch, cursors, delay) as handler:
            started = time.monotonic()
            with pytest.raises(TimeoutError, match=cut):
                fetch()
            assert time.monotonic() - started < seconds + 30
            times = list(handler.admitted.get(vendor, []))
        early = sum(t < started + seconds for t in times)
        if early >= pages:
            return early, len(times)
    pytest.fail(f"setup: fewer than {pages} {vendor} requests reached the server in time")


def test_a_listing_that_repeats_its_cursor_is_abandoned(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Audit SC1: a vendor that answered a cursor with that cursor was asked for the page forever.

    Each fetcher asks for the repeated page once and gives up with nothing returned (Bedrock's
    with its warning): a partial listing would retire the models on the pages not read.
    """
    with _endless_listings(monkeypatch, ["again"] * 8) as handler:
        for fetch in (fetch_gemini, fetch_anthropic):
            with pytest.raises(RuntimeError, match="repeats its page cursor 'again'"):
                fetch()
        assert fetch_bedrock() == {}
    warning = "Bedrock listing failed (the listing repeats its page cursor 'again')"
    assert warning in capsys.readouterr().out
    vendors = ("gemini", "anthropic", "inference-profiles")
    assert [len(handler.admitted[v]) for v in vendors] == [2, 2, 2]


def test_a_listing_that_never_ends_meets_its_deadline(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Audit SC1: fresh cursors without end kept the updater reading; the whole listing is timed.

    So is Bedrock's, whose SDK calls were waited for however long one answer took: the listing
    is given up at the deadline and retires nothing.  The deadline also cuts the page in
    flight, the last one too: a listing that ends after its deadline is no listing either.
    The last page is held (sixty seconds) until the test is done with it, so a fetch that
    returns at all was cut by its deadline.
    """
    monkeypatch.setenv("AWS_ENDPOINT_URL_BEDROCK", "http://outer.invalid")
    # 400 pages of 0.05 s outlast every deadline tried: a cursor was served and followed
    # before the cut, and the listing never got to its end.
    early, total = _pages_before_cut(
        monkeypatch, fetch_gemini, "gemini", [str(n) for n in range(400)], 0.05, 2
    )
    assert early >= 2
    assert total < 400
    for fetch, vendor in ((fetch_gemini, "gemini"), (fetch_anthropic, "anthropic")):
        # Its one page reached the server before the deadline and was held there still.
        assert _pages_before_cut(monkeypatch, fetch, vendor, [], 60, 1) == (1, 1)
    monkeypatch.setattr(mod, "_PAGED_LISTING_DEADLINE_SECONDS", 0.2)
    with _endless_listings(monkeypatch, [], delay=1.0) as handler:
        assert fetch_bedrock() == {}
        # The call left behind still reads: the server stays until it has asked for its last page.
        _await_request(handler, "inference-profiles")
    assert {v: len(t) for v, t in handler.admitted.items()} == {
        "foundation-models": 1,
        "inference-profiles": 1,
    }
    assert os.environ["AWS_ENDPOINT_URL_BEDROCK"] == "http://outer.invalid"
    assert "Bedrock listing failed (_bedrock_listings did not finish within 0.2s)" in (
        capsys.readouterr().out
    )


def test_anthropic_listing_with_more_pages_and_no_cursor_is_abandoned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``has_more`` without a ``last_id`` ended the listing at the pages read: a partial one."""
    with _endless_listings(monkeypatch, [None]):
        with pytest.raises(RuntimeError, match="names no cursor"):
            fetch_anthropic()
