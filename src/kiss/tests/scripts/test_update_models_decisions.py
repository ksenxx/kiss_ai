# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: update_models discovers, probes and records decisions models.

OpenRouter lists ``text->decisions`` models (TypeSafe Jev) only under
``/api/v1/models?output_modalities=decisions``.  These tests serve both
listings from a local HTTP server and drive the real fetch → compute →
apply → README-sync pipeline, checking that such a model is fetched with
``decisions=True``, probed with the decisions probe instead of the text
probes, written with ``"dec": true`` and never mistaken for a deprecated
model.  The live probe itself runs against OpenRouter when
``OPENROUTER_API_KEY`` is set.
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import httpx2
import pytest

import kiss.scripts.update_models as mod
from kiss.core.kiss_error import KISSError
from kiss.core.models.decisions_model import DecisionsModel, noul
from kiss.scripts.update_models import (
    _assume_untested_capabilities,
    _build_entry,
    _probe_new_models,
    apply_updates_to_file,
    compute_changes,
    fetch_openrouter,
    find_deprecated_models,
    get_current_model_info,
    sync_readme_catalog,
)

# Imported under non-test names so pytest does not collect the script's
# ``test_*`` probe helpers as test functions.
probe_decisions = mod.test_decisions
probe_capabilities = mod.test_model_capabilities

_REPO_ROOT = Path(__file__).resolve().parents[4]
_MODELS = _REPO_ROOT / "MODELS.md"

JEV = "openrouter/~typesafe/jev-latest"
JEV_PINNED = "openrouter/typesafe/jev-1.13"


def _or_model(model_id: str, prompt: str, completion: str, **extra: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": model_id,
        "context_length": 32000,
        "pricing": {"prompt": prompt, "completion": completion},
        "expiration_date": None,
    }
    entry.update(extra)
    return entry


TEXT_LISTING = {
    "data": [
        _or_model("openai/gpt-4o", "0.0000025", "0.00001"),
        _or_model("openai/o3-pro", "0.00002", "0.00008"),
    ]
}
DECISIONS_LISTING = {
    "data": [
        _or_model("~typesafe/jev-latest", "0.000000042", "0"),
        _or_model("typesafe/jev-1.13", "0.000000042", "0"),
        _or_model("typesafe/jev-0.9", "0.000000042", "0", expiration_date="2025-01-01"),
    ]
}


class _LoopbackServer(ThreadingHTTPServer):
    """A loopback HTTP server whose requests can neither stall it nor its shutdown.

    Each request runs on a daemon thread of its own, under a socket
    timeout: a client that stops in the middle of a request costs that
    thread its timeout, not the serving loop or the test's cleanup.
    """

    daemon_threads = True

    def get_request(self) -> tuple[socket.socket, Any]:
        """Accept a connection and bound every read and write on it to ten seconds."""
        connection, address = super().get_request()
        connection.settimeout(10)
        return connection, address


@contextmanager
def _loopback_server(handler: type[BaseHTTPRequestHandler]) -> Iterator[str]:
    """Serve *handler* on a free loopback port; yield ``http://127.0.0.1:<port>``."""
    with _LoopbackServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join(timeout=5)


class _ModelsListingHandler(BaseHTTPRequestHandler):
    """Serve ``/api/v1/models`` and its ``?output_modalities=decisions`` variant.

    :func:`_listing_server` gives each server a subclass of its own that
    holds its two listings.
    """

    text_listing: dict[str, Any]
    decisions_listing: dict[str, Any]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, D102
        return

    def do_GET(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        if "output_modalities=decisions" in self.path:
            listing = self.decisions_listing
        else:
            listing = self.text_listing
        payload = json.dumps(listing).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@contextmanager
def _listing_server(
    text_listing: dict[str, Any] = TEXT_LISTING,
    decisions_listing: dict[str, Any] = DECISIONS_LISTING,
) -> Iterator[str]:
    """Serve the two OpenRouter listings on loopback; yield the text listing's URL."""
    listings = {"text_listing": text_listing, "decisions_listing": decisions_listing}
    with _loopback_server(type("_Listings", (_ModelsListingHandler,), listings)) as base:
        yield f"{base}/api/v1/models"


def _loopback_bypass() -> dict[str, str]:
    """The ``NO_PROXY`` variables that exempt loopback from every proxy of the environment.

    An ambient ``HTTP_PROXY`` would otherwise carry the loopback requests
    to a proxy; a refused one turns the expected listing or 401 into a
    connection error, which a probe reports as the same "no verdict".
    """
    hosts = ("127.0.0.1,localhost", os.environ.get("no_proxy"), os.environ.get("NO_PROXY"))
    bypass = ",".join(filter(None, hosts))
    return {"NO_PROXY": bypass, "no_proxy": bypass}


def _point_fetch_at(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    for name, value in _loopback_bypass().items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(mod, "OPENROUTER_MODELS_URL", url)
    monkeypatch.setattr(
        mod, "OPENROUTER_DECISIONS_MODELS_URL", f"{url}?output_modalities=decisions"
    )


def _fetch_from_local_listing(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict]:
    with _listing_server() as url:
        _point_fetch_at(monkeypatch, url)
        return fetch_openrouter(verbose=True)


def test_fetch_openrouter_merges_decisions_listing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both listings merge; decisions entries are flagged, expired/excluded/id-less ones dropped."""
    fetched = _fetch_from_local_listing(monkeypatch)
    assert set(fetched) == {"openrouter/openai/gpt-4o", JEV, JEV_PINNED}
    assert fetched["openrouter/openai/gpt-4o"]["decisions"] is False
    assert fetched[JEV] == {
        "context_length": 32000,
        "input_price_per_1M": 0.042,
        "output_price_per_1M": 0.0,
        "source": "openrouter",
        "decisions": True,
    }
    assert fetched[JEV_PINNED]["decisions"] is True


def test_compute_changes_marks_new_decisions_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """An uncatalogued decisions model becomes a priced candidate carrying ``is_decisions``."""
    fetched = _fetch_from_local_listing(monkeypatch)
    current = {
        "openrouter/openai/gpt-4o": {
            "context_length": 32000,
            "input_price_per_1M": 2.5,
            "output_price_per_1M": 10.0,
            "fc": True,
            "emb": False,
            "gen": True,
            "dec": False,
        },
        JEV_PINNED: {
            "context_length": 32000,
            "input_price_per_1M": 0.03,
            "output_price_per_1M": 0.0,
            "fc": False,
            "emb": False,
            "gen": False,
            "dec": True,
        },
    }
    updates, new_models = compute_changes(current, fetched, {}, {}, {})
    [candidate] = new_models
    assert candidate["name"] == JEV
    assert candidate["is_decisions"] is True
    assert candidate["needs_pricing"] is False
    assert candidate["input_price_per_1M"] == 0.042
    [update] = updates
    assert update["name"] == JEV_PINNED
    assert update["changes"] == {"input_price_per_1M": 0.042}


def test_catalogued_decisions_model_is_not_deprecated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Merging the decisions listing keeps a catalogued Jev off the deprecation list."""
    fetched = _fetch_from_local_listing(monkeypatch)
    current = {
        JEV: {"context_length": 32000, "input_price_per_1M": 0.042, "output_price_per_1M": 0.0},
        "openrouter/typesafe/jev-0.9": {
            "context_length": 32000,
            "input_price_per_1M": 0.042,
            "output_price_per_1M": 0.0,
        },
    }
    deprecated = find_deprecated_models(current, fetched, {}, {}, {})
    assert deprecated == [
        {"name": "openrouter/typesafe/jev-0.9", "reason": "not in OpenRouter API"}
    ]

    # A decisions model whose probe failed has every capability off and no ``dec``: it
    # read as a text model, so the text listing alone retired it while the decisions
    # listing was down.  Such a row is retired only when both listings are up.
    disabled = {JEV: {**current[JEV], "gen": False, "emb": False, "fc": False, "dec": False}}
    text_only = {"openrouter/openai/gpt-4o": {"decisions": False}}
    assert find_deprecated_models(disabled, text_only, {}, {}, {}) == []
    both = {**text_only, JEV_PINNED: {"decisions": True}}
    assert find_deprecated_models(disabled, both, {}, {}, {}) == [
        {"name": JEV, "reason": "not in OpenRouter API"}
    ]


_GONE_TEXT, _GONE_DECISIONS = "openrouter/openai/gpt-3", "openrouter/typesafe/jev-0.9"
"""The catalogued model each healthy listing of ``_listing_server`` no longer serves."""
_UNAVAILABLE = {"error": {"message": "unavailable"}}


@pytest.mark.parametrize(
    ("listing", "answer", "retired"),
    [
        ("text", _UNAVAILABLE, {_GONE_DECISIONS}),
        ("text", {"data": []}, {_GONE_DECISIONS}),
        ("decisions", _UNAVAILABLE, {_GONE_TEXT}),
        ("decisions", {"data": []}, {_GONE_TEXT}),
        # Rows that come with an error are what could be read of a listing, not the listing.
        ("decisions", {**_UNAVAILABLE, "data": DECISIONS_LISTING["data"][:1]}, {_GONE_TEXT}),
        # A listing of nothing but an expired model is one: that model and the unnamed one go.
        (
            "decisions",
            {"data": DECISIONS_LISTING["data"][2:]},
            {_GONE_TEXT, _GONE_DECISIONS, JEV_PINNED},
        ),
        # A row that names no model makes a listing unreadable, whatever its other rows name.
        ("decisions", {"data": [{}]}, {_GONE_TEXT}),
        ("decisions", {"data": [*DECISIONS_LISTING["data"][:1], {"id": " "}]}, {_GONE_TEXT}),
        ("decisions", {"data": [*DECISIONS_LISTING["data"][:1], JEV_PINNED]}, {_GONE_TEXT}),
        ("text", {"data": [*TEXT_LISTING["data"], {"id": ""}]}, {_GONE_DECISIONS}),
        ("neither", {}, {_GONE_TEXT, _GONE_DECISIONS}),
    ],
)
def test_a_listing_without_models_retires_nothing_of_its_modality(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    listing: str,
    answer: dict[str, Any],
    retired: set[str],
) -> None:
    """OpenRouter's two listings fail separately: the one that arrived cannot vouch for the other.

    A listing answered (HTTP 200) with an error object, with no rows or
    with a row that names no model says nothing about its models, so they
    and their generated aliases stay in the catalog.  The union of both listings used to be asked
    instead, and one failed request retired every model of its modality.
    A model gone from a listing that did arrive is still retired, also
    from one whose every row has expired.
    """
    text_model = _build_entry(ctx=32000, inp=2.5, out=10.0)
    catalog = tmp_path / "MODEL_INFO.json"
    catalog.write_text(
        json.dumps(
            {
                "openrouter/openai/gpt-4o": {**text_model, "thinking": "high"},
                _GONE_TEXT: text_model,
                JEV_PINNED: _JEV_ENTRY,
                _GONE_DECISIONS: _JEV_ENTRY,
            }
        )
    )
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", catalog)
    apply_updates_to_file([], [], [], {})  # publishing generates gpt-4o's aliases
    before = set(json.loads(catalog.read_text()))
    assert "openrouter/openai/gpt-4o-high" in before
    listings = {"text": TEXT_LISTING, "decisions": DECISIONS_LISTING, listing: answer}
    with _listing_server(listings["text"], listings["decisions"]) as url:
        _point_fetch_at(monkeypatch, url)
        fetched = fetch_openrouter()
    current = get_current_model_info()
    apply_updates_to_file([], [], find_deprecated_models(current, fetched, {}, {}, {}), current)
    assert before - set(json.loads(catalog.read_text())) == retired


def test_build_entry_writes_dec_only_when_set() -> None:
    """``dec`` is a compact optional key, like ``use_responses_api``."""
    plain = _build_entry(ctx=1, inp=1.0, out=2.0)
    assert "dec" not in plain
    decisions = _build_entry(ctx=32000, inp=0.042, out=0.0, fc=False, gen=False, dec=True)
    assert decisions == {
        "context_length": 32000,
        "input_price_per_1M": 0.042,
        "output_price_per_1M": 0.0,
        "fc": False,
        "emb": False,
        "gen": False,
        "dec": True,
    }


def test_apply_and_readme_sync_record_decisions_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A probed decisions model is written with ``dec: true`` and counted in the README totals."""
    catalog = tmp_path / "MODEL_INFO.json"
    catalog.write_text(
        json.dumps(
            {
                "openrouter/openai/gpt-4o": {
                    "context_length": 128000,
                    "input_price_per_1M": 2.5,
                    "output_price_per_1M": 10.0,
                    "fc": True,
                    "emb": False,
                    "gen": True,
                },
                JEV_PINNED: {
                    "context_length": 32000,
                    "input_price_per_1M": 0.03,
                    "output_price_per_1M": 0.0,
                    "fc": False,
                    "emb": False,
                    "gen": False,
                    "dec": True,
                },
            }
        )
    )
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", catalog)
    # The pinned Jev is repriced in place and must keep its ``dec``.  (It
    # used to be absent from disk and rebuilt from ``current``; an update
    # whose entry an existing catalog lacks is now skipped as stale.)
    current = {
        JEV_PINNED: {
            "context_length": 32000,
            "input_price_per_1M": 0.03,
            "output_price_per_1M": 0.0,
            "fc": False,
            "emb": False,
            "gen": False,
            "dec": True,
            "thinking": None,
            "use_responses_api": None,
        }
    }
    new_models = [
        {
            "name": JEV,
            "context_length": 32000,
            "input_price_per_1M": 0.042,
            "output_price_per_1M": 0.0,
            "source": "openrouter",
            "needs_pricing": False,
            "is_decisions": True,
            "gen": False,
            "emb": False,
            "fc": False,
            "dec": True,
            "thinking": None,
            "use_responses_api": False,
        }
    ]
    updates = [
        {"name": JEV_PINNED, "changes": {"input_price_per_1M": 0.042}, "source": "openrouter"}
    ]
    apply_updates_to_file(updates, new_models, [], current)
    written = json.loads(catalog.read_text())
    assert written[JEV] == {
        "context_length": 32000,
        "input_price_per_1M": 0.042,
        "output_price_per_1M": 0.0,
        "fc": False,
        "emb": False,
        "gen": False,
        "dec": True,
        "comment": "NEW",
    }
    assert written[JEV_PINNED]["dec"] is True
    assert written[JEV_PINNED]["input_price_per_1M"] == 0.042
    assert "dec" not in written["openrouter/openai/gpt-4o"]

    readme = tmp_path / "MODELS.md"
    shutil.copy(_MODELS, readme)
    assert sync_readme_catalog(readme, catalog) is True
    text = readme.read_text(encoding="utf-8")  # MODELS.md is UTF-8, not the Windows code page
    assert "- **1** generation-capable models" in text
    assert "- **0** embedding models" in text
    assert "- **2** decision models" in text
    assert "| OpenRouter | 3 |" in text
    assert f"- `{JEV}`\n" in text


def test_skip_test_assumes_flags_from_listing() -> None:
    """--skip-test derives gen/emb/fc/dec from the listing markers without probing.

    Only a candidate assumed to generate text is assumed to call tools:
    embedding-only (OpenAI or Gemini) and decisions-only candidates get
    ``fc=False``, and a Gemini candidate advertising neither
    ``generateContent`` nor ``embedContent`` is dropped like a candidate
    that fails every live probe.
    """
    candidates: list[dict[str, Any]] = [
        {"name": JEV, "is_decisions": True},
        {"name": "text-embedding-3-small", "is_embedding": True},
        {"name": "openrouter/openai/gpt-4o"},
        {"name": "gemini-embedding-001", "is_embedding": True, "is_generation": False},
        {"name": "gemini-9-flash", "is_embedding": False, "is_generation": True},
        {"name": "gemini-9-flash-live", "is_embedding": False, "is_generation": False},
    ]
    kept = _assume_untested_capabilities(candidates)
    flags = [(c["gen"], c["emb"], c["fc"], c["dec"]) for c in candidates]
    assert flags == [
        (False, False, False, True),
        (False, True, False, False),
        (True, False, True, False),
        (False, True, False, False),
        (True, False, True, False),
        (False, False, False, False),
    ]
    assert all(c["thinking"] is None and c["use_responses_api"] is False for c in candidates)
    assert [c["name"] for c in kept] == [c["name"] for c in candidates[:-1]]


def test_current_model_info_exposes_dec_flag() -> None:
    """The snapshot the script diffs against carries ``dec`` for both Jev entries."""
    current = get_current_model_info()
    assert current[JEV]["dec"] is True
    assert current[JEV_PINNED]["dec"] is True
    assert current["openrouter/openai/gpt-4o"]["dec"] is False
    assert current[JEV]["gen"] is False


_needs_openrouter_key = pytest.mark.skipif(
    not os.environ.get("OPENROUTER_API_KEY"), reason="OPENROUTER_API_KEY not set"
)


class _RejectedKeyHandler(BaseHTTPRequestHandler):
    """Answer every decisions request as OpenRouter answers an unknown key (HTTP 401).

    :func:`_rejecting_endpoint` gives each server a subclass of its own whose
    ``seen`` collects the path and ``Authorization`` header of every request.
    """

    seen: list[tuple[str, str]]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, D102
        return

    def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        self.seen.append((self.path, self.headers.get("Authorization", "")))
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        payload = b'{"error": {"message": "User not found.", "code": 401}}'
        self.send_response(401)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@contextmanager
def _rejecting_endpoint() -> Iterator[tuple[str, list[tuple[str, str]]]]:
    """Serve :class:`_RejectedKeyHandler` on loopback; yield its URL and its ``seen`` list."""
    seen: list[tuple[str, str]] = []
    with _loopback_server(type("_Rejecting", (_RejectedKeyHandler,), {"seen": seen})) as base:
        yield base, seen


_INVALID_KEY = "sk-or-invalid"
# What the rejecting endpoint sees of one decisions probe sent with the invalid key.
_REJECTED_PROBE = ("/alpha/decisions", f"Bearer {_INVALID_KEY}")


@contextmanager
def _openrouter_rejecting_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[list[tuple[str, str]]]:
    """Configure a key OpenRouter does not know and send the decisions probe to a local 401.

    ``test_decisions`` builds the real adapter at OpenRouter's fixed URL;
    it is pointed at a loopback server instead, with everything else of
    the probe (key lookup, adapter, error classification) real.  Yields the
    server's ``seen`` list.
    """
    from kiss.core.models import decisions_model

    for name, value in _loopback_bypass().items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("OPENROUTER_API_KEY", _INVALID_KEY)
    with _rejecting_endpoint() as (base, seen), monkeypatch.context() as local:
        local.setattr(
            decisions_model, "DecisionsModel", functools.partial(DecisionsModel, base_url=base)
        )
        yield seen


@pytest.mark.live_api
@_needs_openrouter_key
def test_live_decisions_probe_drives_capabilities(capsys: pytest.CaptureFixture[str]) -> None:
    """The decisions probe passes against OpenRouter and short-circuits the text probes."""
    caps = probe_capabilities(JEV_PINNED, verbose=True, decisions=True)
    assert caps == {
        "gen": False,
        "emb": False,
        "fc": False,
        "thinking": None,
        "use_responses_api": None,
        "dec": True,
    }
    assert "dec=Y" in capsys.readouterr().out


@pytest.mark.live_api
@_needs_openrouter_key
def test_live_decisions_probe_fails_an_unknown_model() -> None:
    """An unknown model (HTTP 400 from OpenRouter) is a failed probe, not endpoint trouble."""
    assert probe_decisions("openrouter/typesafe/does-not-exist-0.0") is False


def test_a_rejected_key_is_no_verdict_on_a_decisions_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejected key (HTTP 401) says nothing about the model: the probe answers None."""
    with _openrouter_rejecting_the_key(monkeypatch) as seen:
        assert probe_decisions(JEV) is None
    assert seen == [_REJECTED_PROBE]


def test_a_refused_connection_is_no_verdict_on_a_decisions_model(refusing_port: int) -> None:
    """The adapter wraps httpx's connection error in a ``KISSError``; the probe looks through it.

    The endpoint is a loopback port held by an established connection
    (``refusing_port``), so the real transport is refused at once: no
    HTTP status, no vendor reply, nothing about the model -- ``dec``
    must keep its stored value.
    """
    down = DecisionsModel(JEV, base_url=f"http://127.0.0.1:{refusing_port}", api_key="k")
    try:
        with pytest.raises(KISSError) as caught:
            down.decide("The parcel arrived crushed.", {"damaged": noul("Was it damaged?")})
    finally:
        down.close()
    assert isinstance(caught.value.__cause__, httpx.ConnectError)
    assert mod._is_inconclusive_probe_error(caught.value) is True

    # OpenRouter's "Provider returned error" arrives as its own HTTP 400, wrapped by the
    # adapter: the upstream failed, so it is no verdict either.  Any other 400 is one.
    import openai

    request = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    for message, inconclusive in (("Provider returned error", True), ("bad schema", False)):
        reply = httpx2.Response(400, request=request, json={"error": {"message": message}})
        try:
            try:
                raise openai.BadRequestError(message, response=reply, body=None)
            except openai.BadRequestError as err:
                raise KISSError("decide failed") from err
        except KISSError as wrapped:
            assert mod._is_inconclusive_probe_error(wrapped) is inconclusive, message


@pytest.mark.live_api
@_needs_openrouter_key
def test_live_probe_new_models_keeps_decisions_and_drops_dead_candidates() -> None:
    """The new-model gate keeps Jev, skips CLI candidates, and drops one that answers nothing."""
    candidates: list[dict[str, Any]] = [
        {"name": JEV_PINNED, "is_decisions": True},
        {"name": "cc/opus"},
        {"name": "openrouter/typesafe/does-not-exist-0.0"},
    ]
    kept = _probe_new_models(candidates)
    assert [c["name"] for c in kept] == [JEV_PINNED, "cc/opus"]
    assert kept[0]["dec"] is True
    assert (kept[0]["gen"], kept[0]["emb"], kept[0]["fc"]) == (False, False, False)
    assert kept[0]["use_responses_api"] is False
    assert "gen" not in kept[1]
    assert (candidates[2]["gen"], candidates[2]["emb"], candidates[2]["dec"]) == (False,) * 3


_JEV_ENTRY = {
    "context_length": 32000,
    "input_price_per_1M": 0.042,
    "output_price_per_1M": 0.0,
    "fc": False,
    "emb": False,
    "gen": False,
    "dec": True,
}


# The real ``main()`` in a fresh interpreter, because the runtime catalog is read at import.
# It sets URLs only: the OpenRouter and Codex listings', and, when a probe endpoint is given,
# the decisions probe's (its adapter has OpenRouter's URL as a fixed default).
_RETEST_DECISIONS_CHILD = """
import functools, sys
import kiss.scripts.update_models as mod
from kiss.core.models import decisions_model

probe_endpoint, listing = sys.argv.pop(), sys.argv.pop()
mod.OPENROUTER_MODELS_URL = mod._CODEX_MODELS_JSON_URL = listing
mod.OPENROUTER_DECISIONS_MODELS_URL = listing + "?output_modalities=decisions"
if probe_endpoint:
    decisions_model.DecisionsModel = functools.partial(
        decisions_model.DecisionsModel, base_url=probe_endpoint
    )
mod.main()
"""


def _retest_decisions_catalog(
    tmp_path: Path,
    names: tuple[str, ...],
    entry: dict[str, Any] = _JEV_ENTRY,
    kind: str = "decisions",
    key: str = "",
    probe_endpoint: str = "",
) -> tuple[Path, str]:
    """Run the real ``--test-existing --verbose`` on a catalog file of decisions entries.

    The updater runs in a child with no vendor key but *key* as its
    ``OPENROUTER_API_KEY``, a home of its own, no AWS credentials and
    loopback exempt from proxies.  It loads the catalog file, lists
    OpenRouter from a loopback server that names exactly those entries in
    its *kind* listing (so none is new or retired), and sends the decisions
    probe to *probe_endpoint* (default: OpenRouter).  Only decisions entries
    are in the catalog, so no text model is probed.

    Returns:
        The catalog's path and the updater's output.
    """
    from kiss.tests.scripts.test_update_models_responses_api import _keyless_env

    target = tmp_path / "MODEL_INFO.json"
    target.write_text(json.dumps(dict.fromkeys(names, entry)))
    listing = {
        "data": [_or_model(name.removeprefix("openrouter/"), "0.000000042", "0") for name in names]
    }
    listings: dict[str, dict[str, Any]] = {
        "text_listing": {"data": []},
        "decisions_listing": {"data": []},
    }
    listings[f"{kind}_listing"] = listing
    env = {
        **_keyless_env(tmp_path / "home", target),
        **_loopback_bypass(),
        "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "aws-credentials"),
        "AWS_CONFIG_FILE": str(tmp_path / "aws-config"),
    }
    if key:
        env["OPENROUTER_API_KEY"] = key
    with _listing_server(**listings) as url:
        done = subprocess.run(
            [
                *(sys.executable, "-c", _RETEST_DECISIONS_CHILD, "--model-info", str(target)),
                *("--test-existing", "--verbose", url, probe_endpoint),
            ],
            env=env,
            check=True,
            timeout=300,
            capture_output=True,
            text=True,
        )
    return target, done.stdout


@pytest.mark.live_api
@_needs_openrouter_key
def test_main_test_existing_drops_dec_when_probe_fails(tmp_path: Path) -> None:
    """``--test-existing`` clears ``dec`` from an entry OpenRouter rejects for good (HTTP 400)."""
    gone = "openrouter/typesafe/does-not-exist-0.0"
    target, out = _retest_decisions_catalog(tmp_path, (gone,), key=os.environ["OPENROUTER_API_KEY"])
    assert f"{gone}: dec changed True -> False" in out
    assert "dec=N" in out
    written = json.loads(target.read_text())
    assert set(written) == {gone}
    assert "dec" not in written[gone]
    assert written[gone]["gen"] is False


def test_main_test_existing_keeps_dec_when_the_key_is_rejected(tmp_path: Path) -> None:
    """A rejected key (HTTP 401) says nothing about the models: ``dec`` survives the retest."""
    with _rejecting_endpoint() as (endpoint, seen):
        target, out = _retest_decisions_catalog(
            tmp_path, (JEV, JEV_PINNED), key=_INVALID_KEY, probe_endpoint=endpoint
        )
    assert seen == [_REJECTED_PROBE] * 2
    assert f"{JEV}: probe inconclusive, stored capabilities kept" in out
    assert "dec=?" in out
    assert "changed" not in out
    written = json.loads(target.read_text())
    assert written[JEV]["dec"] is True and written[JEV_PINNED]["dec"] is True


def test_main_test_existing_keeps_dec_without_a_key(tmp_path: Path) -> None:
    """With no OpenRouter key configured the decisions probe never runs and ``dec`` is kept.

    An entry whose ``dec`` an earlier retest cleared still gets the decisions probe while
    the decisions listing names it: the text probe cannot reach it, so the flag would
    never come back.
    """
    target, out = _retest_decisions_catalog(tmp_path, (JEV,))
    assert f"{JEV}: probe inconclusive, stored capabilities kept" in out
    assert "changed" not in out
    assert json.loads(target.read_text())[JEV]["dec"] is True
    cleared = {k: v for k, v in _JEV_ENTRY.items() if k != "dec"}
    target, out = _retest_decisions_catalog(tmp_path, (JEV,), cleared)
    assert "dec=?" in out
    assert f"{JEV}: probe inconclusive, stored capabilities kept" in out
    assert "dec" not in json.loads(target.read_text())[JEV]
    # The listing decides, the stale flag does not: a model OpenRouter now lists as a
    # text model gets the text probe although its row still says ``dec``, whose answer
    # (no decisions model) needs no key.
    target, out = _retest_decisions_catalog(tmp_path, (JEV,), kind="text")
    assert "dec=N gen=?" in out and f"{JEV}: dec changed True -> False" in out
    assert "dec" not in json.loads(target.read_text())[JEV]


def test_a_model_without_a_key_is_reported_untested_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit SC1: with no key to send no probe runs, yet the pauses between the probes were
    slept all the same: a second per model, minutes for a listing of another vendor's models.

    Ten models used to take at least ten seconds; the bound leaves half of
    that to a loaded machine, after a first call has loaded every lookup.
    """
    from kiss.core import config as config_module

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "OPENROUTER_API_KEY", "")
    caps = mod.test_model_capabilities("openrouter/openai/gpt-5.5")
    started = time.monotonic()
    for _ in range(10):
        assert mod.test_model_capabilities("openrouter/openai/gpt-5.5") == caps
    assert time.monotonic() - started < 5
    assert caps == {
        "dec": False,
        "gen": None,
        "emb": None,
        "fc": None,
        "thinking": mod.UNVERIFIED,
        "use_responses_api": None,
    }
