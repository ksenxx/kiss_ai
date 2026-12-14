# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""The ``max`` rung of OpenAI's effort ladder in update_models.py.

GPT-5.6 and the GPT-6 family take ``reasoning.effort = "max"`` above
``xhigh``; ``gpt-5.5`` and older do not.  The updater learns the rung in
two ways:

* a direct ``gpt-*`` model is probed on the route its entry uses, and
  ``max`` exists over ``/v1/responses`` only;
* an OpenRouter OpenAI slug answers 200 at every level, so it is not
  probed: its ladder is what the listing names in
  ``reasoning.supported_efforts``.

The listing test drives the real ``fetch_openrouter`` against a local HTTP
server and writes a real catalog file: only the listing URLs and the
catalog path are redirected.  The probe test calls OpenAI and is skipped
without ``OPENAI_API_KEY``.  The capability probe and the retest of both
families are covered in ``test_update_models_responses_api.py``.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

import kiss.scripts.update_models as mod
from kiss.tests.conftest import requires_openai_api_key

_LEVELS = ("low", "medium", "high", "xhigh", "max")
_PREFIX = "openrouter/openai/"
_ALL = {"supported_efforts": ["max", "xhigh", "high", "medium", "low"]}
_TO_XHIGH = {"supported_efforts": ["xhigh", "high", "medium", "low", "none"]}
_UNNAMED = {"mandatory": True}  # a reasoning model whose listing names no efforts
# slug -> (ladder top in the catalog, the listing's ``reasoning``, ladder top after the run).
# A top of None is an entry without a ladder.
_SLUGS: dict[str, tuple[str | None, dict[str, Any] | None, str | None]] = {
    "gpt-6.3-astra": ("xhigh", _ALL, "max"),
    "gpt-5.5": ("xhigh", _TO_XHIGH, "xhigh"),
    "gpt-6-sol": ("max", _TO_XHIGH, "xhigh"),  # OpenRouter stopped listing max for it
    # No listed efforts: the ladder stays, but nothing vouches for a max.
    "gpt-oss-safeguard-20b": ("max", _UNNAMED, "xhigh"),
    "gpt-oss-20b": ("high", None, "high"),
    # Listed efforts, none of them on the ladder: its default effort goes, and its flag with it.
    "gpt-5-nano": ("high", {"supported_efforts": ["minimal"]}, None),
    # An entry without a ladder is given none, whatever the listing names.
    "gpt-5.4": (None, _TO_XHIGH, None),
}
_UNLISTED = "gpt-retired"  # in the catalog at max, gone from the listing: left as it is
# In the listing only, candidates of the run: slug -> (the listing's ``reasoning``, ladder top).
_NEW: dict[str, tuple[dict[str, Any] | None, str | None]] = {
    "gpt-oss-120b": ({"supported_efforts": ["high", "medium", "low"]}, "high"),
    "gpt-4.2": (None, None),
}


def _entry(
    thinking: str | None = None, alias_of: str | None = None, v2: bool = True
) -> dict[str, Any]:
    """Build a catalog entry as ``get_current_model_info`` returns it."""
    return {
        "context_length": 400000,
        "input_price_per_1M": 5.0,
        "output_price_per_1M": 30.0,
        "fc": True,
        "emb": False,
        "gen": True,
        "thinking": thinking,
        "alias_of": alias_of,
        "use_responses_api": v2,
    }


def _catalog(tops: dict[str, str | None], unflagged: tuple[str, ...] = ()) -> dict[str, dict]:
    """A catalog of OpenRouter slugs, each with its ladder up to its top and the Responses flag."""
    current: dict[str, dict] = {}
    for slug, top in tops.items():
        name, v2 = _PREFIX + slug, slug not in unflagged
        ladder = _LEVELS[: _LEVELS.index(top) + 1] if top else ()
        current[name] = _entry(min(top, "high", key=_LEVELS.index) if top else None, v2=v2)
        current.update({f"{name}-{level}": _entry(level, name, v2) for level in ladder})
    return current


def _on_disk(current: dict[str, dict]) -> dict[str, dict]:
    """The JSON form of ``current``: no ``None`` values, no false ``use_responses_api``."""
    return {
        k: {f: v for f, v in e.items() if v is not None and (f != "use_responses_api" or v)}
        for k, e in current.items()
    }


def _listing_entry(slug: str, reasoning: dict[str, Any] | None) -> dict[str, Any]:
    """One model of OpenRouter's listing, priced and sized as ``_entry``."""
    return {
        "id": f"openai/{slug}",
        "context_length": 400000,
        "pricing": {"prompt": "0.000005", "completion": "0.00003"},
        "reasoning": reasoning,
    }


_LISTING = {
    "data": [
        *(_listing_entry(slug, reasoning) for slug, (_, reasoning, _) in _SLUGS.items()),
        *(_listing_entry(slug, reasoning) for slug, (reasoning, _) in _NEW.items()),
    ]
}


class _ListingHandler(BaseHTTPRequestHandler):
    """Serve ``_LISTING``; the decisions listing is empty."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, D102
        return

    def do_GET(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        listing = {"data": []} if "output_modalities=decisions" in self.path else _LISTING
        payload = json.dumps(listing).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@contextmanager
def _listing_server() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _ListingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/api/v1/models"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_openrouter_listing_decides_the_ladder_top(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each OpenRouter OpenAI slug ends with the ladder its listing names, ``-max`` included.

    A slug that moves between ``xhigh`` and ``max`` keeps its Responses flag: its default
    effort is ``high`` either way.
    """
    with _listing_server() as url:
        monkeypatch.setattr(mod, "OPENROUTER_MODELS_URL", url)
        monkeypatch.setattr(
            mod, "OPENROUTER_DECISIONS_MODELS_URL", f"{url}?output_modalities=decisions"
        )
        fetched = mod.fetch_openrouter()
    assert fetched[_PREFIX + "gpt-6.3-astra"]["efforts"][0] == "max"
    assert "efforts" not in fetched[_PREFIX + "gpt-oss-20b"]
    assert "efforts" not in fetched[_PREFIX + "gpt-oss-safeguard-20b"]

    before = {slug: top for slug, (top, _, _) in _SLUGS.items()} | {_UNLISTED: "max"}
    current = _catalog(before)
    target = tmp_path / "MODEL_INFO.json"
    target.write_text(json.dumps(_on_disk(current)), encoding="utf-8")
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", target)

    updates, new_models = mod.compute_changes(current, fetched, {}, {}, {})
    # The slugs new this run get the capabilities main() gives them under
    # --skip-test, and the ladder verdict of the real probe: none, unasked.
    candidates = mod._assume_untested_capabilities(new_models)
    assert {nm["name"].removeprefix(_PREFIX) for nm in candidates} == set(_NEW)
    for candidate in candidates:
        candidate["thinking"] = mod.detect_thinking_level(candidate["name"])
        assert candidate["thinking"] is None
    mod._sync_openrouter_openai_thinking(fetched, current, updates, new_models)
    mod.apply_updates_to_file(updates, new_models, [], current)

    data = json.loads(target.read_text(encoding="utf-8"))
    after = {slug: top for slug, (_, _, top) in _SLUGS.items()} | {_UNLISTED: "max"}
    new_names = tuple(_PREFIX + slug for slug in _NEW)
    existing = {k: v for k, v in data.items() if not k.startswith(new_names)}
    assert existing == _on_disk(_catalog(after, unflagged=("gpt-5-nano",)))
    for slug, (_, top) in _NEW.items():
        ladder = _LEVELS[: _LEVELS.index(top) + 1] if top else ()
        names = {k for k in data if k.startswith(_PREFIX + slug)}
        assert names == {_PREFIX + slug, *(f"{_PREFIX}{slug}-{level}" for level in ladder)}
        assert data[_PREFIX + slug].get("thinking") == top

    # The written catalog is where the listing wants it: a second run changes no entry.
    rerun = {name: {**_entry(v2=False), **entry} for name, entry in data.items()}
    assert mod.compute_changes(rerun, fetched, {}, {}, {}) == ([], [])


@requires_openai_api_key
def test_direct_openai_max_is_found_on_the_responses_route_only() -> None:
    """``gpt-6.3-astra`` takes ``max`` over ``/v1/responses`` and ``xhigh`` on Chat Completions.

    ``gpt-5.5`` answers 400 to ``max`` on its Responses route too and tops out at ``xhigh``.
    """
    assert mod.detect_thinking_level("gpt-6.3-astra") == "max"
    assert mod.detect_thinking_level("gpt-6.3-astra", {"use_responses_api": False}) == "xhigh"
    assert mod.detect_thinking_level("gpt-5.5") == "xhigh"
