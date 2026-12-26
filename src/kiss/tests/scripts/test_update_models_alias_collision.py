"""A model listed under the name of a generated effort alias is a model of its own.

The catalog generates ``<base>-<level>`` aliases for a model with effort levels, and a vendor
may list a real model under such a name (``openrouter/openai/o3-mini-high`` beside
``o3-mini``).  Reviews P187-9 (the alias is generated in the same pass as the model is
admitted) and P187-20 (the alias was published before the vendor listed the model).
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import kiss.scripts.update_models as mod
from kiss.tests.scripts.test_update_models_responses_api import _CHAT_OK, _keyless_env

_BASE = "openrouter/acme/gpt-x"
_REAL = f"{_BASE}-high"
_ROW = {"context_length": 1000, "fc": True, "emb": False, "gen": True}


def _candidate(name: str, price: float, **fields: object) -> dict:
    """An accepted candidate for *name* at *price* per 1M input tokens."""
    prices = {"input_price_per_1M": price, "output_price_per_1M": 4 * price}
    return {"name": name, **_ROW, **prices, **fields}


@pytest.fixture
def catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The path of the catalog the updater writes; the file does not exist yet."""
    path = tmp_path / "MODEL_INFO.json"
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", path)
    return path


def _assert_real_model_beside_its_base(catalog: Path) -> None:
    """The ``-high`` name is the listed model's, at its price; the base keeps its other aliases."""
    data = json.loads(catalog.read_text())
    assert "alias_of" not in data[_REAL] and data[_REAL]["input_price_per_1M"] == 9.0
    aliases = {name: entry.get("alias_of") for name, entry in data.items()}
    assert aliases == {
        _BASE: None,
        _REAL: None,
        f"{_BASE}-low": _BASE,
        f"{_BASE}-medium": _BASE,
    }


@pytest.mark.parametrize("base_first", [True, False])
def test_a_new_model_keeps_its_name_from_the_alias_generated_in_the_same_pass(
    catalog: Path, base_first: bool
) -> None:
    """P187-9: the base and the ``-high`` model are new in one run.  Whichever is written
    first, the listed id is no alias, and the next write, which regenerates the aliases,
    leaves it so."""
    candidates = [_candidate(_BASE, 1.0, thinking="high"), _candidate(_REAL, 9.0)]
    mod.apply_updates_to_file([], candidates if base_first else candidates[::-1], [], {})
    _assert_real_model_beside_its_base(catalog)
    mod.apply_updates_to_file([], [], [], mod.get_current_model_info())
    _assert_real_model_beside_its_base(catalog)


def _listed(price: float) -> dict:
    """One row of :func:`mod.fetch_openrouter`'s result at *price* per 1M input tokens."""
    prices = {"input_price_per_1M": price, "output_price_per_1M": 4 * price}
    return {"context_length": 1000, "source": "openrouter", "decisions": False, **prices}


def test_a_model_listed_under_a_published_alias_is_admitted_on_its_own(catalog: Path) -> None:
    """P187-20: the catalog holds the base with its generated ``-high`` alias, then the vendor
    lists a model of that name at another price.  It is a candidate, not a price update of
    the alias, and the writer puts it in the alias's place for good."""
    mod.apply_updates_to_file([], [_candidate(_BASE, 1.0, thinking="high")], [], {})
    snapshot = mod.get_current_model_info()
    assert snapshot[_REAL]["alias_of"] == _BASE
    listing = {_BASE: _listed(1.0), _REAL: _listed(9.0)}
    updates, candidates = mod.compute_changes(snapshot, listing, {}, {}, {})
    assert updates == [] and [candidate["name"] for candidate in candidates] == [_REAL]
    mod.apply_updates_to_file(updates, mod._assume_untested_capabilities(candidates), [], snapshot)
    _assert_real_model_beside_its_base(catalog)
    mod.apply_updates_to_file([], [], [], mod.get_current_model_info())
    _assert_real_model_beside_its_base(catalog)


class _OpenRouter(BaseHTTPRequestHandler):
    """A loopback OpenRouter: its listing, an empty one, a streamed chat answer, else 404."""

    timeout = 30  # a client that stops mid-request costs its handler thread this, no more
    listing: bytes
    asked: list[str]  # the model each chat request named

    def do_POST(self) -> None:  # noqa: N802
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        status, reply = 404, b'{"error": {"message": "no such route"}}'
        if self.path == "/listing":
            status, reply = 200, self.listing
        elif self.path == "/none":
            status, reply = 200, b'{"data": []}'
        elif self.path == "/v1/chat/completions":
            self.asked.append(json.loads(body)["model"])
            status, reply = 200, _CHAT_OK
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(reply)

    do_GET = do_POST  # noqa: N815 — BaseHTTPRequestHandler API

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


# The real ``main()`` in a fresh interpreter, whose runtime table is loaded from the target
# catalog.  It sets values only: OpenRouter's URL and a dummy key, and the unkeyed listings.
_CHILD = """
import dataclasses, sys
import kiss.scripts.update_models as mod
from kiss.core import config
from kiss.core.models import model_info

endpoint = sys.argv.pop()
model_info.OPENAI_COMPATIBLE_PROVIDERS = tuple(
    dataclasses.replace(p, base_url=endpoint + "/v1") if p.name == "openrouter" else p
    for p in model_info.OPENAI_COMPATIBLE_PROVIDERS
)
config.DEFAULT_CONFIG.OPENROUTER_API_KEY = "sk-or-test"
mod.OPENROUTER_MODELS_URL = endpoint + "/listing"
mod.OPENROUTER_DECISIONS_MODELS_URL = mod._CODEX_MODELS_JSON_URL = endpoint + "/none"
mod.main()
"""


def test_the_updater_probes_the_listed_model_not_the_alias_it_loaded(catalog: Path) -> None:
    """P187-20, a whole run: the updater's runtime table holds the ``-high`` alias, which sends
    the base's id.  The probes of the newly listed model name that model, and it is written."""
    mod.apply_updates_to_file([], [_candidate(_BASE, 1.0, thinking="high")], [], {})
    rows = [
        {"id": name.removeprefix("openrouter/"), "context_length": 1000, "pricing": pricing}
        for name, pricing in (
            (_BASE, {"prompt": "0.000001", "completion": "0.000004"}),
            (_REAL, {"prompt": "0.000009", "completion": "0.000036"}),
        )
    ]
    asked: list[str] = []
    fields = {"listing": json.dumps({"data": rows}).encode(), "asked": asked}
    handler = type("Handler", (_OpenRouter,), fields)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_address[1]}"
            done = subprocess.run(
                [sys.executable, "-c", _CHILD, "--model-info", str(catalog), endpoint],
                env=_keyless_env(catalog.parent / "home", catalog),
                capture_output=True,
                text=True,
                timeout=300,
            )
        finally:
            server.shutdown()
            thread.join(timeout=5)
    assert done.returncode == 0, done.stderr
    assert set(asked) == {"acme/gpt-x-high"}, done.stdout
    data = json.loads(catalog.read_text())
    assert "alias_of" not in data[_REAL] and data[_REAL]["input_price_per_1M"] == 9.0
    assert data[f"{_BASE}-low"]["alias_of"] == _BASE and data[_BASE]["input_price_per_1M"] == 1.0
