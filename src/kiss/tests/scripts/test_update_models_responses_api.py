# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for OpenAI v2 (Responses API) support in update_models.py.

``update_models.py`` live-probes every tested model through
``/v1/responses`` (via ``update_responses_api_support.probe_responses_support``)
and records the verdict as ``"use_responses_api": true`` on passing entries:

* new models carry the probed flag into their catalog entry, and every
  generated ``-{level}`` thinking alias inherits it;
* ``--test-existing`` re-probes and flips the stored flag in either
  direction (a falsy verdict removes the key entirely);
* ``--skip-test`` models stay unverified and therefore unflagged.

These tests run end-to-end through ``apply_updates_to_file`` / ``main``,
writing real JSON files in ``tmp_path`` and re-reading them.  Only module
path constants and network-fetch entry points are redirected.
"""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import IO, Any

import pytest

from kiss.tests.conftest import posix_only, source_pinned_env
from kiss.tests.core.models import openai_sse_harness as sse

ALL_LEVELS = ("low", "medium", "high", "xhigh")


def _read(target: Path) -> dict[str, dict]:
    return json.loads(target.read_text())  # type: ignore[no-any-return]


def _entry(use_responses_api: bool | None = None, thinking: str | None = None) -> dict:
    e: dict = {
        "context_length": 400_000,
        "input_price_per_1M": 5.0,
        "output_price_per_1M": 30.0,
        "fc": True,
        "emb": False,
        "gen": True,
    }
    if thinking is not None:
        e["thinking"] = thinking
    if use_responses_api is not None:
        e["use_responses_api"] = use_responses_api
    return e


def _new_model(name: str, use_responses_api: bool, thinking: str | None = None) -> dict:
    return {
        "name": name,
        "context_length": 400_000,
        "input_price_per_1M": 5.0,
        "output_price_per_1M": 30.0,
        "source": "openai",
        "fc": True,
        "emb": False,
        "gen": True,
        "thinking": thinking,
        "use_responses_api": use_responses_api,
        "needs_pricing": False,
    }


class TestApplyNewModels:
    """New-model entries must carry the probed flag (and aliases inherit)."""

    def test_probed_flag_is_written_and_inherited_by_aliases(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A passing probe writes the flag on the base and all aliases."""
        target = tmp_path / "MODEL_INFO.json"
        target.write_text("{}\n")
        import kiss.scripts.update_models as mod

        monkeypatch.setattr(mod, "MODEL_INFO_PATH", target)
        mod.apply_updates_to_file(
            [], [_new_model("gpt-7", True, thinking="xhigh")], [], {}, dry_run=False
        )
        data = _read(target)
        assert data["gpt-7"]["use_responses_api"] is True
        for level in ALL_LEVELS:
            assert data[f"gpt-7-{level}"]["use_responses_api"] is True
            assert data[f"gpt-7-{level}"]["alias_of"] == "gpt-7"

    def test_failed_probe_leaves_the_entry_unflagged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failing probe must not write the key at all (compact catalog)."""
        target = tmp_path / "MODEL_INFO.json"
        target.write_text("{}\n")
        import kiss.scripts.update_models as mod

        monkeypatch.setattr(mod, "MODEL_INFO_PATH", target)
        mod.apply_updates_to_file(
            [], [_new_model("chat-only-model", False)], [], {}, dry_run=False
        )
        data = _read(target)
        assert "use_responses_api" not in data["chat-only-model"]


class TestApplyUpdates:
    """Flag flips arriving as ``changes`` must be applied in both directions."""

    def test_true_change_adds_the_flag(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """changes={'use_responses_api': True} writes the key."""
        target = tmp_path / "MODEL_INFO.json"
        initial = {"gpt-7": _entry()}
        target.write_text(json.dumps(initial) + "\n")
        import kiss.scripts.update_models as mod

        monkeypatch.setattr(mod, "MODEL_INFO_PATH", target)
        mod.apply_updates_to_file(
            [{"name": "gpt-7", "changes": {"use_responses_api": True}}],
            [],
            [],
            dict(initial),
            dry_run=False,
        )
        assert _read(target)["gpt-7"]["use_responses_api"] is True

    def test_false_change_removes_the_flag(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """changes={'use_responses_api': False} removes the key entirely."""
        target = tmp_path / "MODEL_INFO.json"
        initial = {"gpt-7": _entry(use_responses_api=True)}
        target.write_text(json.dumps(initial) + "\n")
        import kiss.scripts.update_models as mod

        monkeypatch.setattr(mod, "MODEL_INFO_PATH", target)
        mod.apply_updates_to_file(
            [{"name": "gpt-7", "changes": {"use_responses_api": False}}],
            [],
            [],
            dict(initial),
            dry_run=False,
        )
        assert "use_responses_api" not in _read(target)["gpt-7"]


def _answer_without_effort(request: sse.Request, responses: sse.Reply | None = None) -> sse.Reply:
    """Refuse every reasoning effort; answer ``/v1/responses`` with ``responses`` when given.

    The rest is :func:`_answer_probe`'s: an entry without a level keeps none.
    """
    body = request.body
    if (body.get("reasoning") or {}).get("effort") or body.get("reasoning_effort"):
        return sse.Reply(status=400, json_body=_UNSUPPORTED_EFFORT)
    if responses is not None and request.path.endswith("/responses"):
        return responses
    return _answer_probe(request)


def test_main_test_existing_flips_the_flag_from_probe_verdict(tmp_path: Path) -> None:
    """``--test-existing`` records a v2-support change and updates the entry.

    The real retest: Responses serves ``gpt-7`` and refuses ``gpt-8`` (404).
    """
    target = tmp_path / "MODEL_INFO.json"
    initial = {"gpt-7": _entry(), "gpt-8": _entry(use_responses_api=True)}
    target.write_text(json.dumps(initial, indent=2) + "\n")
    refused = sse.Reply(status=404, json_body={"error": {"message": "refused"}})

    def answer(request: sse.Request) -> sse.Reply:
        served = request.body["model"] == "gpt-7"
        return _answer_without_effort(request, None if served else refused)

    done = _retest(target, answer)
    assert done.returncode == 0, done.stderr
    assert "gpt-7: use_responses_api changed False -> True" in done.stdout
    assert "gpt-8: use_responses_api changed True -> False" in done.stdout
    data = _read(target)
    assert data["gpt-7"]["use_responses_api"] is True
    assert "use_responses_api" not in data["gpt-8"]


class TestSafeArithmetic:
    """The probe calculator must never execute model-controlled code."""

    def test_plain_arithmetic_is_evaluated(self) -> None:
        """Simple numeric expressions produce their value."""
        from kiss.scripts.update_models import safe_arithmetic

        assert safe_arithmetic("25*4") == "100"
        assert safe_arithmetic("2+3") == "5"
        assert safe_arithmetic("-3 + 5") == "2"
        assert safe_arithmetic("7 // 2") == "3"
        assert safe_arithmetic("7 % 2") == "1"
        assert safe_arithmetic("1/4") == "0.25"

    def test_executable_expressions_are_rejected(self) -> None:
        """Imports, calls, names, attributes, strings and ** all fail."""
        from kiss.scripts.update_models import safe_arithmetic

        hostile = [
            "__import__('os').system('echo pwned')",
            "().__class__.__mro__",
            "open('/etc/passwd').read()",
            "os.environ",
            "'a' * 10",
            "2**10",
            "9**9**9**9",
            "[1,2][0]",
            "(lambda: 1)()",
            "",
        ]
        for expression in hostile:
            assert safe_arithmetic(expression) == "error", expression


class TestInconclusiveVerdicts:
    """Inconclusive probe outcomes must never flip a stored catalog flag."""

    def test_apply_results_preserves_flag_on_inconclusive(self) -> None:
        """An exhausted-transient verdict keeps an existing flag (and aliases)."""
        from kiss.scripts.update_responses_api_support import (
            ProbeResult,
            _apply_results,
        )

        data = {
            "gpt-7": _entry(use_responses_api=True, thinking="high"),
            "gpt-7-low": {
                **_entry(use_responses_api=True, thinking="low"),
                "alias_of": "gpt-7",
            },
            "gpt-8": _entry(),
        }
        results = [
            ProbeResult(
                "gpt-7",
                supported=False,
                detail="generation failed: TimeoutError",
                conclusive=False,
            ),
            ProbeResult(
                "gpt-8", supported=False, detail="probe timed out", conclusive=False
            ),
        ]
        flagged, unflagged = _apply_results(data, results)
        assert (flagged, unflagged) == (0, 0)
        assert data["gpt-7"]["use_responses_api"] is True
        assert data["gpt-7-low"]["use_responses_api"] is True
        assert "use_responses_api" not in data["gpt-8"]

    def test_apply_results_acts_on_conclusive_verdicts(self) -> None:
        """Definitive verdicts still add and remove flags, aliases included."""
        from kiss.scripts.update_responses_api_support import (
            ProbeResult,
            _apply_results,
        )

        data = {
            "gpt-7": _entry(use_responses_api=True, thinking="high"),
            "gpt-7-low": {
                **_entry(use_responses_api=True, thinking="low"),
                "alias_of": "gpt-7",
            },
            "gpt-8": _entry(),
        }
        results = [
            ProbeResult("gpt-7", supported=False, detail="400 not supported"),
            ProbeResult("gpt-8", supported=True, detail="ok"),
        ]
        flagged, unflagged = _apply_results(data, results)
        assert (flagged, unflagged) == (1, 2)
        assert "use_responses_api" not in data["gpt-7"]
        assert "use_responses_api" not in data["gpt-7-low"]
        assert data["gpt-8"]["use_responses_api"] is True

    def test_main_test_existing_ignores_inconclusive_verdict(self, tmp_path: Path) -> None:
        """A ``None`` capability verdict must not schedule a flag change.

        The real retest: every other probe is answered, ``/v1/responses`` only with 503s.
        """
        target = tmp_path / "MODEL_INFO.json"
        initial = {"gpt-7": _entry(use_responses_api=True)}
        target.write_text(json.dumps(initial, indent=2) + "\n")
        overloaded = sse.Reply(status=503, json_body={"error": {"message": "overloaded"}})

        def answer(request: sse.Request) -> sse.Reply:
            return _answer_without_effort(request, overloaded)

        done = _retest(target, answer)
        assert done.returncode == 0, done.stderr
        assert _read(target) == initial

    def test_main_test_existing_keeps_capabilities_through_endpoint_trouble(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusing_port: int
    ) -> None:
        """A vendor 5xx, a refused connection or a missing key changes nothing in the catalog.

        ``gpt-7`` is routed to a local endpoint that answers 503 to every
        request; ``claude-7`` to a local port nobody listens on, so the
        Anthropic SDK's own connection error (not a builtin one) is what
        the probe catches; ``openrouter/z-ai/glm-7`` has no
        ``OPENROUTER_API_KEY``.  None of the failures says anything about
        the models, so ``fc``, ``thinking``, the v2 flag, every generated
        effort alias and ``openrouter/z-ai/glm-7``'s ``emb`` must survive
        the run.
        """
        import kiss.scripts.update_models as mod

        target = tmp_path / "MODEL_INFO.json"
        target.write_text("{}\n")
        monkeypatch.setattr(mod, "MODEL_INFO_PATH", target)
        monkeypatch.setattr(mod, "README_PATH", tmp_path / "README.md")
        mod.apply_updates_to_file(
            [],
            [
                _new_model("gpt-7", True, thinking="xhigh"),
                _new_model("claude-7", False, thinking="high"),
                {**_new_model("openrouter/z-ai/glm-7", True), "emb": True},
            ],
            [],
            {},
        )
        before = _read(target)
        assert {
            "gpt-7",
            "gpt-7-low",
            "gpt-7-xhigh",
            "claude-7",
            "claude-7-low",
            "openrouter/z-ai/glm-7",
        } <= set(before)

        def answer(_request: sse.Request) -> sse.Reply:
            return sse.Reply(status=503, json_body={"error": {"message": "overloaded"}})

        # The Anthropic key is the probes' only: without it in the environment the Anthropic
        # listing is skipped, as the others are.
        done = _retest(
            target,
            answer,
            setup="config.DEFAULT_CONFIG.ANTHROPIC_API_KEY = 'sk-ant-test'",
            ANTHROPIC_BASE_URL=f"http://127.0.0.1:{refusing_port}",
        )
        assert done.returncode == 0, done.stderr
        assert _read(target) == before
        out = done.stdout
        assert "changed" not in out
        assert "gpt-7: probe inconclusive" in out
        assert "claude-7: probe inconclusive" in out
        assert "openrouter/z-ai/glm-7: probe inconclusive" in out

    @pytest.mark.parametrize(
        ("status", "kept"), [(401, True), (402, True), (403, True), (404, False)]
    )
    def test_scan_keeps_flags_when_the_vendor_rejects_the_key(
        self, status: int, kept: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The real scan clears no flag on a rejected key (401 / 403), every flag on a 404.

        Audit SC1: nor on a 402, the answer of an account out of credits (OpenRouter's
        ``payment_required``, Anthropic's ``billing_error``), which cleared them all.
        """
        import kiss.scripts.update_models as mod

        catalog = tmp_path / "MODEL_INFO.json"
        monkeypatch.setattr(mod, "MODEL_INFO_PATH", catalog)
        mod.apply_updates_to_file([], [_new_model("gpt-7", True, thinking="high")], [], {})
        before = _read(catalog)
        with _http_status_server(status) as endpoint:
            done = _scan(catalog, endpoint=endpoint)
        assert done.returncode == 0, done.stderr
        flagged = [name for name, entry in _read(catalog).items() if "use_responses_api" in entry]
        assert flagged == (list(before) if kept else [])


class _StatusOnlyHandler(BaseHTTPRequestHandler):
    """Answer every request with one fixed HTTP status (a vendor outage stand-in)."""

    timeout = 30  # a client that stops mid-request costs its handler thread this, no more
    status = 503
    replies: dict[str, tuple[int, bytes]] = {}  # a path's own (status, body)
    seen: list[str]  # the path of every request, in arrival order

    def do_POST(self) -> None:  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.seen.append(self.path)
        default = (self.status, b'{"error": {"message": "overloaded"}}')
        status, body = self.replies.get(self.path, default)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST  # noqa: N815 — BaseHTTPRequestHandler API

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@contextmanager
def _http_status_server(
    status: int, replies: dict | None = None, seen: list[str] | None = None
) -> Iterator[str]:
    """Serve ``status`` (a path in ``replies``: its entry) on a loopback port; yield the URL.

    ``seen``, when given, collects the path of every request.
    """
    fields = {"status": status, "replies": replies or {}, "seen": [] if seen is None else seen}
    handler = type("Handler", (_StatusOnlyHandler,), fields)
    # Each request on a daemon thread of its own: an idle or half-sent client holds no other
    # request, nor the shutdown below, which waits only for the accept loop.
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}"
        finally:
            server.shutdown()
            thread.join(timeout=5)


def _use_local_openai(
    monkeypatch: pytest.MonkeyPatch, endpoint: str, vendor: str = "openai"
) -> None:
    """Route the OpenAI vendor (or ``vendor``), with a dummy key, to the local ``endpoint``.

    The registry fixes the vendor URL and OpenAI answers no 401, 403 or 503 on
    request; the SDK, adapters, probes and catalog writer stay the real ones.
    """
    import dataclasses

    from kiss.core import config as config_module
    from kiss.core.models import model_info

    providers = tuple(
        dataclasses.replace(p, base_url=f"{endpoint}/v1") if p.name == vendor else p
        for p in model_info.OPENAI_COMPATIBLE_PROVIDERS
    )
    monkeypatch.setattr(model_info, "OPENAI_COMPATIBLE_PROVIDERS", providers)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, f"{vendor.upper()}_API_KEY", "sk-test")


_CHAT_OK = b'data: {"choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":"stop"}]}\n\n'
_EMB_OK = b'{"data":[{"index":0,"embedding":[0.5]}]}'

# The real ``main()`` in a fresh interpreter, because the runtime catalog is read at import.
# It sets values only: the probes' URL and dummy key, and the URL of the three unkeyed listings.
_RETEST_SETUP = """
import dataclasses, sys
import kiss.scripts.update_models as mod
from kiss.core import config
from kiss.core.models import model_info

endpoint = sys.argv.pop()
model_info.OPENAI_COMPATIBLE_PROVIDERS = tuple(
    dataclasses.replace(p, base_url=endpoint + "/v1") if p.name == "openai" else p
    for p in model_info.OPENAI_COMPATIBLE_PROVIDERS
)
config.DEFAULT_CONFIG.OPENAI_API_KEY = "sk-test"
mod.OPENROUTER_MODELS_URL = mod.OPENROUTER_DECISIONS_MODELS_URL = endpoint + "/listing"
mod._CODEX_MODELS_JSON_URL = endpoint + "/listing"
"""
_RETEST_CHILD = _RETEST_SETUP + "mod.main()\n"


def _retest_child(setup: str) -> str:
    """The code of :data:`_RETEST_CHILD` with the lines ``setup`` run just before ``main()``."""
    return f"{_RETEST_SETUP}{setup}\nmod.main()\n"


def _keyless_env(home: Path, target: Path) -> dict[str, str]:
    """The environment of a ``_RETEST_CHILD`` run: no vendor key, its own home and catalog."""
    from kiss.core.user_config import API_KEY_ENV_VARS

    env = {name: val for name, val in source_pinned_env().items() if name not in API_KEY_ENV_VARS}
    return {**env, "KISS_HOME": str(home), "KISS_MODEL_INFO_PATH": str(target)}


def _reap(child: subprocess.Popen) -> None:
    """Kill ``child`` unless it has exited, then reap it and close its pipes."""
    if child.poll() is None:
        child.kill()
    child.communicate(timeout=10)


def _retest(
    target: Path,
    answer: Callable[[sse.Request], sse.Reply],
    *args: str,
    setup: str = "",
    **env: str,
) -> subprocess.CompletedProcess[str]:
    """Run the real ``--test-existing`` retest of ``target`` against ``answer``'s endpoint.

    The scripted endpoint answers POST only, so the unkeyed listings come from a loopback
    server of their own that lists nothing.  The Responses probe retries without its waits;
    ``setup`` runs just before ``main()``, ``env`` is added to the child's environment.

    Returns:
        The finished updater, its output captured.
    """
    child = _retest_child(
        "mod.OPENROUTER_MODELS_URL = mod.OPENROUTER_DECISIONS_MODELS_URL = sys.argv.pop()\n"
        "mod._CODEX_MODELS_JSON_URL = mod.OPENROUTER_MODELS_URL\n"
        "from kiss.scripts import update_responses_api_support as scan\n"
        f"{_NO_RETRY_WAITS}\n{setup}"
    )
    with (
        _http_status_server(404, {"/listing": (200, b"{}")}) as listing,
        sse.ScriptedOpenAIServer(answer) as server,
    ):
        return subprocess.run(
            [
                *(sys.executable, "-c", child, "--model-info", str(target), "--test-existing"),
                *args,
                f"{listing}/listing",
                server.base_url.removesuffix("/v1"),
            ],
            env={**_keyless_env(target.parent / "home", target), **env},
            capture_output=True,
            text=True,
            timeout=300,
        )


# The real Responses scan in a fresh interpreter: its ``main()`` ends the process with
# ``os._exit`` when a publication fails or a probe worker is stuck, which in the pytest process
# would end the whole worker.  It sets values only: the probes' URL and dummy key (an empty
# endpoint routes nothing).
_SCAN_SETUP = """
import dataclasses, sys
import kiss.scripts.update_responses_api_support as scan
from kiss.core import config
from kiss.core.models import model_info

endpoint = sys.argv.pop()
if endpoint:
    model_info.OPENAI_COMPATIBLE_PROVIDERS = tuple(
        dataclasses.replace(p, base_url=endpoint + "/v1") if p.name == "openai" else p
        for p in model_info.OPENAI_COMPATIBLE_PROVIDERS
    )
    config.DEFAULT_CONFIG.OPENAI_API_KEY = "sk-test"
"""
_NO_RETRY_WAITS = "scan._RETRY_DELAYS_SECONDS = (0.0, 0.0)"  # a scan's setup: retries at once


def _scan(
    catalog: Path,
    *args: str,
    endpoint: str = "",
    setup: str = "",
    runtime: Path | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run the real scan of ``catalog`` with ``args``, its OpenAI probes sent to ``endpoint``.

    The child has no vendor key in its environment, a home of its own beside ``catalog`` and
    ``runtime`` (default: ``catalog``) as its runtime catalog; ``setup`` runs just before
    ``main()``, which runs in ``cwd``.

    Returns:
        The finished scan, its output captured.
    """
    return subprocess.run(
        [
            *(sys.executable, "-c", f"{_SCAN_SETUP}{setup}\nscan.main()\n"),
            *("--model-info", str(catalog), *args, endpoint),
        ],
        env=_keyless_env(catalog.parent / "home", runtime or catalog),
        capture_output=True,
        text=True,
        timeout=300,
        cwd=cwd,
    )


@pytest.mark.parametrize(
    ("chat", "embeddings", "stored", "expected", "v2"),
    [
        (404, 200, (True, False), (False, True), None),
        (200, 404, (False, True), (True, False), None),
        (503, 200, (True, False), (True, True), None),
        (200, 503, (False, True), (True, True), None),
        (200, 404, (True, False), (True, False), True),
        # Audit SC1: an account out of credits (402) is no verdict on the model either.
        (402, 200, (True, False), (True, True), None),
    ],
)
def test_main_test_existing_applies_generation_and_embedding_verdicts(
    chat: int,
    embeddings: int,
    stored: tuple[bool, bool],
    expected: tuple[bool, bool],
    v2: bool | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real retest writes each answered ``(gen, emb)`` probe; a 503 keeps the stored flag.

    The updater (``_RETEST_CHILD``) has no vendor key in its environment, so its keyed
    listings skip.  A new candidate whose embedding probe went unanswered gets false, never null.
    ``/v1/responses`` answers 404 throughout: a model stored on that route (``v2``) that Chat
    Completions still serves stays a generator and loses only its ``use_responses_api`` flag.
    Its tool-calling and thinking probes go over Chat too: the refused route gets one request.
    """
    import kiss.scripts.update_models as mod

    target = tmp_path / "MODEL_INFO.json"
    initial = {"gpt-7": {**_entry(v2), "gen": stored[0], "emb": stored[1], "fc": False}}
    target.write_text(json.dumps(initial))
    env = _keyless_env(tmp_path / "home", target)
    retest = [sys.executable, "-c", _RETEST_CHILD, "--model-info", str(target), "--test-existing"]
    replies = {"/v1/chat/completions": (chat, _CHAT_OK), "/v1/embeddings": (embeddings, _EMB_OK)}
    seen: list[str] = []
    with _http_status_server(404, {**replies, "/listing": (200, b"{}")}, seen) as endpoint:
        subprocess.run([*retest, endpoint], env=env, check=True, timeout=300)
        if v2:
            assert seen.count("/v1/responses") == 1
        if embeddings == 503:
            _use_local_openai(monkeypatch, endpoint)
            candidates = mod._probe_new_models([_new_model("gpt-8", False)])
            assert [type(nm["emb"]) for nm in candidates] == [bool]
    written = _read(target)["gpt-7"]
    assert (written["gen"], written["emb"]) == expected
    assert "use_responses_api" not in written


@pytest.mark.parametrize(
    ("effort", "theirs", "flagged"),
    [
        ("low", {"input_price_per_1M": 9.0}, True),  # a price is no capability: the verdict stands
        ("low", {"fc": True, "thinking": "high"}, False),  # probed without tools, at ``low``
        ("low", {"gen": False}, False),
        ("low", {"alias_of": "gpt-8"}, False),
        ("low", None, False),  # the model was retired
        # A level above ``high`` is recorded by its alias alone: the base row is as it was probed.
        ("high", {"thinking": "xhigh"}, False),
    ],
)
def test_responses_scan_keeps_an_update_committed_during_its_probes(
    effort: str,
    theirs: dict | None,
    flagged: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A change and a new model committed mid-scan survive the scan's publish.

    The update is committed while the endpoint answers the scan's one probe.  A verdict
    probed on the row's earlier capabilities is dropped: it flagged the row that calls tools
    at ``high`` now, and its new aliases, which no probe had passed.
    """
    import kiss.scripts.update_models as mod

    seed = {"gpt-7": {**_entry(thinking=effort), "fc": False}}
    catalog = tmp_path / "MODEL_INFO.json"
    catalog.write_text(json.dumps(seed, indent=2) + "\n")
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", catalog)
    monkeypatch.setattr(mod, "README_PATH", tmp_path / "README.md")

    committed: list[dict] = []

    def answer(request: sse.Request) -> sse.Reply:
        updates = [{"name": "gpt-7", "changes": theirs, "source": "openai"}] if theirs else []
        retired = [] if theirs else [{"name": "gpt-7", "reason": "removed upstream"}]
        mod.apply_updates_to_file(updates, [_new_model("gpt-8", False)], retired, seed)
        committed.append(_read(catalog))
        return _answer_probe(request)

    with sse.ScriptedOpenAIServer(answer) as server:
        done = _scan(catalog, endpoint=server.base_url.removesuffix("/v1"))
    assert done.returncode == 0, done.stderr
    written = _read(catalog)
    with_flag = {name for name, row in written.items() if row.pop("use_responses_api", False)}
    assert [written] == committed and "gpt-8" in written
    family = {name for name in written if name.startswith("gpt-7")}
    assert with_flag == (family if flagged else set())
    stale = "\nProbes inconclusive (flags unchanged):\n  - gpt-7\n"
    assert (stale in done.stdout) is not flagged


def test_responses_scan_drops_a_refusal_at_an_effort_the_base_row_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refusal at ``max`` leaves the flag of a base row an update moved to ``high`` (K3-RR1).

    The price edit committed during the probe splits the flagged row stored at ``max`` into
    ``high`` and a ``-max`` alias.  The family's highest level is as it was probed, the base
    row's is not: the refusal unflagged the whole family and deleted the alias.
    """
    import kiss.scripts.update_models as mod

    seed = {"gpt-7": {**_entry(True, thinking="max"), "fc": False}}
    catalog = tmp_path / "MODEL_INFO.json"
    catalog.write_text(json.dumps(seed, indent=2) + "\n")
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", catalog)
    monkeypatch.setattr(mod, "README_PATH", tmp_path / "README.md")
    committed: list[dict] = []

    def refuse(request: sse.Request) -> sse.Reply:
        if not committed:
            price = {"name": "gpt-7", "changes": {"input_price_per_1M": 9.0}, "source": "openai"}
            mod.apply_updates_to_file([price], [], [], seed)
            committed.append(_read(catalog))
        return sse.Reply(status=404, json_body={"error": {"message": "refused"}})

    with sse.ScriptedOpenAIServer(refuse) as server:
        done = _scan(catalog, endpoint=server.base_url.removesuffix("/v1"))
    assert done.returncode == 0, done.stderr
    assert [_read(catalog)] == committed
    levels = {name: row["thinking"] for name, row in committed[0].items() if "-" not in name[4:]}
    assert levels == {"gpt-7": "high"} and committed[0]["gpt-7-max"]["use_responses_api"]
    assert "\nProbes inconclusive (flags unchanged):\n  - gpt-7\n" in done.stdout


_OWN_EFFORT = {"gpt-7": "low", "gpt-8": None}  # the only reasoning effort each model takes
_TEXT_ITEM = {"type": "message", "content": [{"type": "output_text", "text": "ok"}]}
_CALL_ITEM = {"type": "function_call", "call_id": "c", "name": "calculator", "arguments": "{}"}
_UNSUPPORTED_EFFORT = {"error": {"message": "unsupported effort"}}


def _answer_probe(request: sse.Request) -> sse.Reply:
    """Serve one probe over Chat Completions or Responses; any other route answers 404.

    The answer is text, or the ``calculator`` call while offered tools are not answered yet.
    """
    body = request.body
    if request.path.endswith("/responses"):
        answered = any(item.get("type") == "function_call_output" for item in body["input"])
        item = _CALL_ITEM if "tools" in body and not answered else _TEXT_ITEM
        done = sse.responses_event("response.completed", {"response": {"output": [item]}})
        return sse.Reply(sse_chunks=[done])
    if not request.path.endswith("/chat/completions"):
        return sse.Reply(status=404, json_body={"error": {"message": "no such route"}})
    if "tools" not in body:
        return sse.Reply(sse_chunks=[_CHAT_OK])
    function = {"name": "calculator", "arguments": "{}"}
    call = {"index": 0, "id": "c", "type": "function", "function": function}
    choice = {"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}
    return sse.Reply(sse_chunks=[sse.chat_chunk({"choices": [choice]})])


def test_scan_probes_each_row_at_its_own_default_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scan requests each target row's own effort (none when it has none), not the runtime's.

    The endpoint takes a model at its own effort only, as a vendor does.  The runtime catalog
    says ``high`` for both models, which a probe that is given no row still requests
    (``update_models.py``'s, where its own run left the model's level unverified).
    """
    import kiss.scripts.update_responses_api_support as scan
    from kiss.core.models import model_info

    sent: set[tuple[str, str | None]] = set()

    def answer(request: sse.Request) -> sse.Reply:
        body = request.body
        effort = body.get("reasoning", {}).get("effort")
        sent.add((body["model"], effort))
        if effort != _OWN_EFFORT[body["model"]]:
            return sse.Reply(status=400, json_body=_UNSUPPORTED_EFFORT)
        return _answer_probe(request)

    catalog = tmp_path / "MODEL_INFO.json"
    catalog.write_text(json.dumps({"gpt-7": _entry(thinking="low"), "gpt-8": _entry()}))
    runtime = tmp_path / "runtime.json"
    runtime.write_text(json.dumps(dict.fromkeys(_OWN_EFFORT, _entry(thinking="high"))))
    runtime_row = model_info._build_model_info_entry(_entry(thinking="high"))
    for name in _OWN_EFFORT:
        monkeypatch.setitem(model_info.MODEL_INFO, name, runtime_row)
    with sse.ScriptedOpenAIServer(answer) as server:
        endpoint = server.base_url.removesuffix("/v1")
        done = _scan(catalog, endpoint=endpoint, runtime=runtime)
        assert done.returncode == 0, done.stderr
        assert sent == set(_OWN_EFFORT.items())
        _use_local_openai(monkeypatch, endpoint)
        assert not scan.probe_responses_support("gpt-8").supported
        assert ("gpt-8", "high") in sent
    assert [row.get("use_responses_api") for row in _read(catalog).values()] == [True, True]
    assert f"Written to {catalog}" in done.stdout


def test_capability_probe_verifies_responses_at_the_effort_it_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit X3-1: Responses is asked for the effort the probed entry is about to be written with.

    Chat Completions takes the models up to ``high``; Responses takes them at ``low`` or with
    no effort.  It was asked for the runtime catalog's effort (the stored ``low`` of ``gpt-7``,
    none for the new ``gpt-8``), so both entries got the flag beside a default of ``high``.
    """
    import kiss.scripts.update_models as mod
    from kiss.core.models import model_info

    v2_efforts: list[tuple[str, str | None]] = []

    def answer(request: sse.Request) -> sse.Reply:
        body = request.body
        v2 = request.path.endswith("/responses")
        effort = body.get("reasoning", {}).get("effort") if v2 else body.get("reasoning_effort")
        if v2:
            v2_efforts.append((body["model"], effort))
        if effort == "xhigh" or (v2 and effort == "high"):
            return sse.Reply(status=400, json_body=_UNSUPPORTED_EFFORT)
        return _answer_probe(request)

    catalog = tmp_path / "MODEL_INFO.json"
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", catalog)
    for name, level in (("gpt-7", "low"), ("openrouter/anthropic/claude-9", "high")):
        row = model_info._build_model_info_entry(_entry(thinking=level))
        monkeypatch.setitem(model_info.MODEL_INFO, name, row)
    with sse.ScriptedOpenAIServer(answer) as server:
        endpoint = server.base_url.removesuffix("/v1")
        _use_local_openai(monkeypatch, endpoint)
        _use_local_openai(monkeypatch, endpoint, vendor="openrouter")
        known = mod.test_model_capabilities("gpt-7")
        new = mod._probe_new_models([_new_model("gpt-8", use_responses_api=True)])
        mod.apply_updates_to_file([], new, [], {})
        assert (known["thinking"], known["use_responses_api"]) == ("high", False)
        assert _read(catalog)["gpt-8"] == {**_entry(thinking="high"), "comment": "NEW"}
        # No ladder: no effort.  A top above ``high``: the ``high`` the base entry stores.  A
        # ladder probe left unanswered: the stored level, which the probe of a slug asks for
        # too (its level is its Claude twin's, and the sync that changes it settles the flag).
        assert mod.test_responses_api("gpt-7", False, None) is True
        assert mod.test_responses_api("gpt-7", False, "xhigh") is False
        assert mod.test_responses_api("gpt-7", False, mod.UNVERIFIED) is True
        slug = mod.test_model_capabilities("openrouter/anthropic/claude-9")
        assert (slug["thinking"], slug["use_responses_api"]) == (None, False)
    assert v2_efforts == [
        ("gpt-7", "high"),
        ("gpt-8", "high"),
        ("gpt-7", None),
        ("gpt-7", "high"),
        ("gpt-7", "low"),
        ("anthropic/claude-9", "high"),
    ]


def test_capability_probe_asks_for_max_on_the_route_the_entry_is_written_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new OpenAI model is asked for ``max`` over Responses, once it is known to work there.

    The endpoint takes efforts as OpenAI does: Chat Completions up to ``xhigh``, Responses
    ``max`` too for ``gpt-9`` and not for ``gpt-8``.  A new model is probed on Chat
    Completions, which is never asked for ``max``; an entry that loses its Responses flag
    loses the ``-max`` alias with it, whichever pass withdrew the flag.
    """
    import kiss.scripts.update_models as mod

    asked: set[tuple[str, str | None]] = set()

    def answer(request: sse.Request) -> sse.Reply:
        body = request.body
        v2 = request.path.endswith("/responses")
        effort = body.get("reasoning", {}).get("effort") if v2 else body.get("reasoning_effort")
        asked.add(("responses" if v2 else "chat", effort))
        if effort == "max" and not (v2 and body["model"] == "gpt-9"):
            return sse.Reply(status=400, json_body=_UNSUPPORTED_EFFORT)
        return _answer_probe(request)

    catalog = tmp_path / "MODEL_INFO.json"
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", catalog)
    with sse.ScriptedOpenAIServer(answer) as server:
        _use_local_openai(monkeypatch, server.base_url.removesuffix("/v1"))
        new = mod._probe_new_models([_new_model("gpt-9", True), _new_model("gpt-8", True)])
    tops = [(nm["thinking"], nm["use_responses_api"]) for nm in new]
    assert tops == [("max", True), ("xhigh", True)]
    assert ("responses", "max") in asked and ("chat", "max") not in asked
    mod.apply_updates_to_file([], new, [], {})
    written = _read(catalog)
    assert "gpt-9-max" in written and "gpt-8-xhigh" in written and "gpt-8-max" not in written
    withdrawn = {"name": "gpt-9", "changes": {"use_responses_api": False}, "source": "retest"}
    mod.apply_updates_to_file([withdrawn], [], [], mod.get_current_model_info())
    written = _read(catalog)
    assert "gpt-9-xhigh" in written and "gpt-9-max" not in written
    assert not written["gpt-9"].get("use_responses_api")


def test_a_scan_of_the_bundled_catalog_syncs_the_docs_it_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scan that withdraws a Responses flag drops the ``-max`` alias from the model lists too.

    The standalone scan published the catalog and left ``MODELS.md`` listing the alias it had
    just removed, with the old count, until the next updater run.
    """
    import kiss.scripts.update_models as mod

    def answer(request: sse.Request) -> sse.Reply:
        if request.path.endswith("/responses"):
            return sse.Reply(status=400, json_body=_UNSUPPORTED_EFFORT)
        return _answer_probe(request)

    catalog, models_md = tmp_path / "MODEL_INFO.json", tmp_path / "MODELS.md"
    paths = {
        "MODEL_INFO_PATH": catalog,
        "DEFAULT_MODEL_INFO_PATH": catalog,
        "README_PATH": tmp_path / "README.md",
        "MODELS_PATH": models_md,
    }
    for name, path in paths.items():
        monkeypatch.setattr(mod, name, path)
    mod.apply_updates_to_file([], [{**_new_model("gpt-9", True), "thinking": "max"}], [], {})
    models_md.write_text("<details>\n<summary><strong>OpenAI (0)</strong></summary>\n</details>\n")
    assert mod.sync_readme_catalog(models_md, catalog) is True
    assert "- `gpt-9-max`\n" in models_md.read_text()
    # The scan's updater module takes the same paths: the catalog is the bundled one there.
    setup = "from pathlib import Path\nfrom kiss.scripts import update_models as mod\n" + "".join(
        f"mod.{name} = Path({str(path)!r})\n" for name, path in paths.items()
    )
    with sse.ScriptedOpenAIServer(answer) as server:
        done = _scan(catalog, endpoint=server.base_url.removesuffix("/v1"), setup=setup)
    assert done.returncode == 0, done.stderr
    assert "gpt-9-max" not in _read(catalog)
    assert f"MODELS.md updated: True ({models_md})" in done.stdout
    synced = models_md.read_text()
    assert "gpt-9-max" not in synced and "- `gpt-9-xhigh`\n" in synced
    assert mod.sync_readme_catalog(models_md, catalog) is False


_TOOLS_ONLY_OVER_RESPONSES = {
    "error": {
        "message": (
            "Function tools with reasoning_effort are not supported for gpt-8 in "
            "/v1/chat/completions. To use function tools, use /v1/responses or set "
            "reasoning_effort to 'none'."
        ),
        "type": "invalid_request_error",
        "param": "reasoning_effort",
    }
}


def test_tools_refused_on_chat_completions_are_settled_on_the_responses_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new model whose tools only ``/v1/responses`` serves is written as a function caller.

    OpenAI answers the tool probe of a reasoning model on Chat Completions with the 400 above
    (2026-12-11, ``gpt-6.3-astra``).  A model without a catalog entry is probed there, so it was
    written ``fc: false`` beside ``use_responses_api: true`` and the picker did not offer it
    (``gpt-6.2-astra`` from 2026-11-18 until it was corrected by hand on 2026-12-01).  ``gpt-9``
    calls no tool on either route.  ``gpt-7`` is catalogued on the Responses route, which has
    then already answered its tool probe and is not asked again.  An OpenRouter Claude slug
    gets its default effort from its direct twin after this probe, and Responses may refuse it
    there (``_set_mirror_thinking`` then withdraws the flag): its tools stay the verdict of
    Chat Completions, the route it would be left on, though Responses would serve them here.
    """
    import kiss.scripts.update_models as mod
    from kiss.core.models import model_info

    mirror = "openrouter/anthropic/claude-opus-9"
    tool_requests: list[tuple[str, str]] = []

    def answer(request: sse.Request) -> sse.Reply:
        body = request.body
        if "tools" not in body:
            return _answer_probe(request)
        v2 = request.path.endswith("/responses")
        tool_requests.append((body["model"], "responses" if v2 else "chat"))
        if not v2:
            return sse.Reply(status=400, json_body=_TOOLS_ONLY_OVER_RESPONSES)
        if body["model"] in ("gpt-8", mirror.removeprefix("openrouter/")):
            return _answer_probe(request)
        done = sse.responses_event("response.completed", {"response": {"output": [_TEXT_ITEM]}})
        return sse.Reply(sse_chunks=[done])

    catalog = tmp_path / "MODEL_INFO.json"
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", catalog)
    row = model_info._build_model_info_entry(_entry(use_responses_api=True))
    monkeypatch.setitem(model_info.MODEL_INFO, "gpt-7", row)
    names = ("gpt-8", "gpt-9", mirror)
    candidates = [_new_model(name, use_responses_api=False) for name in names]
    with sse.ScriptedOpenAIServer(answer) as server:
        for vendor in ("openai", "openrouter"):
            _use_local_openai(monkeypatch, server.base_url.removesuffix("/v1"), vendor)
        new = mod._probe_new_models(candidates)
        known = mod.test_model_capabilities("gpt-7")
    mod.apply_updates_to_file([], new, [], {})
    written = _read(catalog)
    assert (written["gpt-8"]["fc"], written["gpt-8"].get("use_responses_api")) == (True, True)
    assert (written["gpt-9"]["fc"], written["gpt-9"].get("use_responses_api")) == (False, True)
    assert (written[mirror]["fc"], written[mirror].get("use_responses_api")) == (False, True)
    assert (known["fc"], known["use_responses_api"]) == (False, True)
    assert tool_requests == [
        ("gpt-8", "chat"),
        ("gpt-8", "responses"),  # the call
        ("gpt-8", "responses"),  # the answer to its result
        ("gpt-9", "chat"),
        ("gpt-9", "responses"),
        ("anthropic/claude-opus-9", "chat"),
        ("gpt-7", "responses"),
    ]


def test_new_claude_slug_is_flagged_only_where_responses_passes_at_its_twins_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Audit X3-1: a new OpenRouter Claude slug's flag is a verdict at the level its twin gives it.

    The slug's own probes carry no effort (its ladder probe is gated off).  The sync then gives
    it its ``claude-*`` twin's level, and the flag was published beside a default of ``high``
    that Responses had never been asked for.  Responses refuses ``opus`` at ``high``, takes
    ``sonnet`` there and takes ``haiku`` too, but only once the updater has given up on it.
    """
    import kiss.scripts.update_models as mod

    held, release = threading.Event(), threading.Event()
    v2_efforts: list[tuple[str, str | None]] = []

    def answer(request: sse.Request) -> sse.Reply:
        reply = _answer_probe(request)
        if not request.path.endswith("/responses"):
            return reply
        body = request.body
        asked = (body["model"].split("-")[1], body.get("reasoning", {}).get("effort"))
        v2_efforts.append(asked)
        if asked == ("opus", "high"):
            return sse.Reply(status=400, json_body=_UNSUPPORTED_EFFORT)
        if asked == ("haiku", "high"):
            held.set()
            reply.headers_gate = release
        return reply

    families = ("opus", "sonnet", "haiku")
    twins = {f"claude-{family}-9": _entry(thinking="high") for family in families}
    twins["claude-sonnet-9-max"] = {**_entry(thinking="max"), "alias_of": "claude-sonnet-9"}
    catalog = tmp_path / "MODEL_INFO.json"
    catalog.write_text(json.dumps(twins))
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", catalog)
    current = mod.get_current_model_info()
    opus, sonnet, haiku = (f"openrouter/anthropic/claude-{family}-9" for family in families)
    updates, new = mod.compute_changes(current, dict.fromkeys((opus, sonnet), _entry()), {}, {}, {})
    # As its own probes leave a slug that calls no tools: one Responses request decides.
    unanswered = {**_new_model(haiku, use_responses_api=True), "fc": False}
    with sse.ScriptedOpenAIServer(answer) as server:
        _use_local_openai(monkeypatch, server.base_url.removesuffix("/v1"), vendor="openrouter")
        new = mod._probe_new_models(new)
        assert [(nm["thinking"], nm["use_responses_api"]) for nm in new] == [(None, True)] * 2
        mod._sync_openrouter_claude_thinking(current, updates, new)
        # Each flag is now a verdict at its entry's level: syncing again asks nothing.
        mod._sync_openrouter_claude_thinking(current, updates, new)
        monkeypatch.setattr(mod, "_CAPABILITY_DEADLINE_SECONDS", 1.0)
        mod._sync_openrouter_claude_thinking(current, updates, [unanswered])
        held.wait(timeout=30)  # the abandoned probe's request is in before its answer goes out
        release.set()
    mod.apply_updates_to_file(updates, [*new, unanswered], [], current)
    written = _read(catalog)
    flags = {name: written[name].get("use_responses_api") for name in (opus, sonnet, haiku)}
    assert flags == {opus: None, sonnet: True, haiku: None}
    assert [written[name]["thinking"] for name in flags] == ["high"] * 3
    assert written[f"{sonnet}-max"]["use_responses_api"] is True
    assert "use_responses_api" not in written[f"{opus}-high"]
    own_probes = [("opus", None)] * 3 + [("sonnet", None)] * 3
    at_twins_level = [("opus", "high")] + [("sonnet", "high")] * 3 + [("haiku", "high")]
    assert v2_efforts == own_probes + at_twins_level
    out = capsys.readouterr().out
    assert f"{opus}: use_responses_api=N at its default effort 'high'" in out
    assert f"{sonnet}: use_responses_api=Y at its default effort 'high'" in out


def test_main_test_existing_withdraws_a_flag_it_could_not_verify_at_the_new_effort(
    tmp_path: Path,
) -> None:
    """Audit X3-1: a retest that moves an entry's default effort keeps no flag unverified there.

    The real updater against an endpoint that answers tool requests at ``high`` with 503.
    ``gpt-7``, stored at ``low``, takes ``high`` now, Responses gives no verdict on its tools
    there, and the flag verified at ``low`` was published beside the new default.  ``gpt-8``
    rises from ``high`` to ``xhigh`` with its tool probe unanswered: its default effort is
    still ``high``, where its flag was verified, so the flag stays.  Neither takes ``max``.
    """

    def answer(request: sse.Request) -> sse.Reply:
        body = request.body
        effort = body.get("reasoning", {}).get("effort")
        if effort == "max" or (body.get("model"), effort) == ("gpt-7", "xhigh"):
            return sse.Reply(status=400, json_body=_UNSUPPORTED_EFFORT)
        if effort == "high" and "tools" in body:
            return sse.Reply(status=503, json_body={"error": {"message": "overloaded"}})
        return _answer_probe(request)

    target = tmp_path / "MODEL_INFO.json"
    target.write_text(json.dumps({"gpt-7": _entry(True, "low"), "gpt-8": _entry(True, "high")}))
    done = _retest(target, answer, "-v")
    assert done.returncode == 0, done.stderr
    # Both ladders moved on answered probes; neither model got a Responses verdict.
    assert "gpt-7... dec=N gen=Y emb=N fc=Y thinking=high use_responses_api=?" in done.stdout
    assert "gpt-8... dec=N gen=Y emb=N fc=? thinking=xhigh use_responses_api=?" in done.stdout
    assert "gpt-7: use_responses_api changed True -> False" in done.stdout
    written = _read(target)
    assert written["gpt-7"] == _entry(thinking="high")
    assert written["gpt-8"] == _entry(True, "high")
    flagged = sorted(name for name, row in written.items() if row.get("use_responses_api"))
    assert flagged == ["gpt-8", *(f"gpt-8-{level}" for level in sorted(ALL_LEVELS))]


def test_main_test_existing_reads_an_openrouter_openai_ladder_off_the_listing(
    tmp_path: Path,
) -> None:
    """The retest probes no ladder on an OpenRouter OpenAI slug: the listing names it.

    The endpoint answers every effort on every route, as OpenRouter does for every OpenAI
    model.  ``gpt-9``, stored up to ``xhigh`` and listed with ``max``, gains that alias and
    keeps its flag; ``gpt-4.2``, listed without reasoning, stays without a ladder.
    ``gpt-oss-9``, stored at ``low`` without the flag and listed up to ``high``, rises to
    ``high``: the first run verified Responses at ``low`` and writes no flag beside the new
    default, the second verifies it at ``high`` and sets it.  On each route a run asks only
    for the effort an entry is stored with, and a third run changes nothing.
    """
    asked: list[set[tuple[str, str | None, str | None]]] = []  # per run: (route, model, effort)

    def answer(request: sse.Request) -> sse.Reply:
        body = request.body
        effort = (body.get("reasoning") or {}).get("effort") or body.get("reasoning_effort")
        asked[-1].add((request.path.removeprefix("/v1/"), body.get("model"), effort))
        return _answer_probe(request)

    slug, plain, oss = (f"openrouter/openai/{model}" for model in ("gpt-9", "gpt-4.2", "gpt-oss-9"))
    stored = {
        slug: _entry(True, "high"),
        f"{slug}-xhigh": {**_entry(True, "xhigh"), "alias_of": slug},
        plain: _entry(True),
        oss: _entry(thinking="low"),
    }
    target = tmp_path / "MODEL_INFO.json"
    target.write_text(json.dumps(stored))
    listed = {"context_length": 400_000, "pricing": {"prompt": "0.000005", "completion": "0.00003"}}
    efforts = ["max", "xhigh", "high", "medium", "low"]
    models = [
        {"id": "openai/gpt-9", **listed, "reasoning": {"supported_efforts": efforts}},
        {"id": "openai/gpt-4.2", **listed, "reasoning": None},
        {"id": "openai/gpt-oss-9", **listed, "reasoning": {"supported_efforts": efforts[2:]}},
    ]
    replies = {"/models": (200, json.dumps({"data": models}).encode()), "/listing": (200, b"{}")}
    child = _retest_child(
        "listing = sys.argv.pop()\n"
        "mod.OPENROUTER_MODELS_URL = listing + '/models'\n"
        "mod.OPENROUTER_DECISIONS_MODELS_URL = mod._CODEX_MODELS_JSON_URL = listing + '/listing'\n"
        "model_info.OPENAI_COMPATIBLE_PROVIDERS = tuple(\n"
        "    dataclasses.replace(p, base_url=endpoint + '/v1') if p.name == 'openrouter' else p\n"
        "    for p in model_info.OPENAI_COMPATIBLE_PROVIDERS\n"
        ")\n"
        "config.DEFAULT_CONFIG.OPENROUTER_API_KEY = 'sk-test'"
    )
    retest = [sys.executable, "-c", child, "--model-info", str(target), "--test-existing"]
    runs = []
    with (
        _http_status_server(404, replies) as listing,
        sse.ScriptedOpenAIServer(answer) as server,
    ):
        for _ in range(3):
            asked.append(set())
            subprocess.run(
                [*retest, listing, server.base_url.removesuffix("/v1")],
                env=_keyless_env(tmp_path / "home", target),
                check=True,
                timeout=300,
            )
            runs.append(_read(target))
    first, second, third = runs
    assert first[slug] == _entry(True, "high")
    assert first[f"{slug}-max"] == {**_entry(True, "max"), "alias_of": slug}
    assert [name for name in first if name.startswith(plain)] == [plain]
    assert first[oss] == _entry(thinking="high")
    assert first[f"{oss}-high"] == {**_entry(thinking="high"), "alias_of": oss}
    assert f"{oss}-xhigh" not in first
    # The second run adds the flag it verified at ``high``, and nothing else.
    assert second == {name: {**row, "use_responses_api": True} for name, row in first.items()}
    assert third == second
    chat, v2 = "chat/completions", "responses"
    always = {(v2, "openai/gpt-9", "high"), (v2, "openai/gpt-4.2", None)} | {
        ("embeddings", f"openai/{model}", None) for model in ("gpt-9", "gpt-4.2", "gpt-oss-9")
    }
    oss_probes = [{(chat, "low"), (v2, "low")}, {(chat, "high"), (v2, "high")}, {(v2, "high")}]
    assert asked == [
        always | {(route, "openai/gpt-oss-9", effort) for route, effort in probes}
        for probes in oss_probes
    ]


def test_new_model_the_user_registry_defines_is_not_probed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Audit X3-3: a new vendor model that ``MY_MODELS.json`` defines too is left for a later run.

    Its probes ran with the settings of the user's entry (the effort ``low`` here) and their
    verdict was published as the vendor model's; the retest of a known model skips such a name.
    """
    import kiss.scripts.update_models as mod
    from kiss.core.models import model_info

    registry = tmp_path / "MY_MODELS.json"
    registry.write_text(json.dumps({"gpt-8": _entry(thinking="low")}))
    monkeypatch.setattr(model_info, "USER_MY_MODELS_PATH", registry)
    candidates = [_new_model(name, use_responses_api=False) for name in ("gpt-8", "gpt-9")]
    with sse.ScriptedOpenAIServer(_answer_probe) as server:
        _use_local_openai(monkeypatch, server.base_url.removesuffix("/v1"))
        kept = mod._probe_new_models(candidates)
        probed = {request.body["model"] for request in server.requests}
    assert [nm["name"] for nm in kept] == ["gpt-9"]
    assert probed == {"gpt-9"}
    assert "gpt-8: defined in MY_MODELS.json, not probed" in capsys.readouterr().out


_STREAM_ERRORS = {  # the error each model's stream ends in
    "gpt-7": {"code": "server_error", "message": "An error occurred. You can retry your request."},
    "gpt-8": {"code": "rate_limit_exceeded", "message": "Rate limit reached for gpt-8."},
    "gpt-9": {"code": "invalid_prompt", "message": "The prompt is not valid."},
}
_STREAM_ENDINGS = ("response.failed", "error", "error-object")
"""Where a stream reports its error: in the failed response of ``response.failed``, in the
bare ``error`` event itself, or in a gateway's ``error`` object, which the SDK raises."""


def _stream_ending(shape: str, error: dict[str, Any]) -> bytes:
    """Render the last event of a Responses stream that reports *error* as *shape* does."""
    if shape == "response.failed":
        failed = {"status": "failed", "error": error, "output": []}
        return sse.responses_event(shape, {"response": failed})
    return sse.responses_event("error", error if shape == "error" else {"error": error})


@pytest.mark.parametrize("shape", _STREAM_ENDINGS)
def test_scan_keeps_the_flag_of_a_model_whose_stream_failed_on_the_server(
    shape: str, tmp_path: Path
) -> None:
    """A stream the server fails is retried, then inconclusive; any other failure is a verdict.

    A ``server_error`` or a rate limit inside the stream cleared the flag like a rejection of
    the model, and the summary and the ``--results-json`` dump listed a kept flag as a model
    staying on Chat Completions.  Reported outside a failed response it still did.
    """

    def answer(request: sse.Request) -> sse.Reply:
        return sse.Reply(sse_chunks=[_stream_ending(shape, _STREAM_ERRORS[request.body["model"]])])

    catalog = tmp_path / "MODEL_INFO.json"
    flagged_entries = {name: _entry(use_responses_api=True) for name in _STREAM_ERRORS}
    catalog.write_text(json.dumps(flagged_entries))
    dump = tmp_path / "results.json"
    with sse.ScriptedOpenAIServer(answer) as server:
        done = _scan(
            catalog,
            *("--results-json", str(dump)),
            endpoint=server.base_url.removesuffix("/v1"),
            setup=_NO_RETRY_WAITS,
        )
        asked = [request.body["model"] for request in server.requests]
    assert done.returncode == 0, done.stderr
    assert [asked.count(name) for name in _STREAM_ERRORS] == [3, 3, 1]
    flagged = [name for name, row in _read(catalog).items() if row.get("use_responses_api")]
    assert flagged == ["gpt-7", "gpt-8"]
    verdicts = {name: (r["supported"], r["conclusive"]) for name, r in _read(dump).items()}
    assert verdicts == {"gpt-7": (False, False), "gpt-8": (False, False), "gpt-9": (False, True)}
    out = done.stdout
    assert "\nModels staying on Chat Completions (probe failed):\n  - gpt-9\n" in out
    assert "\nProbes inconclusive (flags unchanged):\n  - gpt-7\n  - gpt-8\n" in out


def _gateway_error(shape: str, code: int) -> sse.Reply:
    """A stream that ends in a gateway's numeric *code*, reported where *shape* puts it."""
    return sse.Reply(sse_chunks=[_stream_ending(shape, {"code": code, "message": "upstream"})])


_DELTA = sse.responses_event("response.output_text.delta", {"delta": "o"})
_ENDPOINT_TROUBLE = {  # the answer every probe of a model gets, and the requests the scan makes
    # The connection drops after one delta, short of the announced Content-Length.
    "gpt-dropped": (sse.Reply(sse_chunks=[_DELTA, _DELTA], truncate_after=1), 3),
    # The body ends cleanly after one delta, without ``response.completed``.
    "gpt-cut": (sse.Reply(sse_chunks=[_DELTA]), 3),
    "gpt-429": (_gateway_error("error-object", 429), 3),
    "gpt-502": (_gateway_error("response.failed", 502), 3),
    "gpt-503": (_gateway_error("error", 503), 3),
    # Refused credentials or no credits: never retry, even if the SDK
    # presents the numeric code of an in-stream error object as a string.
    "gpt-401": (_gateway_error("error-object", 401), 1),
    "gpt-402": (_gateway_error("response.failed", 402), 1),
    "gpt-403": (_gateway_error("error", 403), 1),
    # The SDK sends a request answered 408 a second time.
    "gpt-408": (sse.Reply(status=408, json_body={"error": {"message": "request timeout"}}), 6),
    # OpenRouter's own 400 around a failure of the provider it asked: retried as it always was.
    "gpt-upstream": (
        sse.Reply(
            status=400, json_body={"error": {"message": "Provider returned error", "code": 400}}
        ),
        3,
    ),
}


def test_scan_keeps_the_flag_through_endpoint_trouble_of_every_shape(tmp_path: Path) -> None:
    """A dropped or cut-short stream, a 408 and a numeric gateway code are no verdict on a model.

    Each cleared the verified flag of the model and of its alias after a single request.  A
    model that answers on a later attempt is flagged, and a 404 still removes the flag.
    """
    recovering: list[str] = []

    def answer(request: sse.Request) -> sse.Reply:
        name = request.body["model"]
        if name == "gpt-recovers" and not recovering:
            recovering.append(name)
            name = "gpt-dropped"
        if name == "gpt-404":
            return sse.Reply(status=404, json_body={"error": {"message": "no such model"}})
        return _ENDPOINT_TROUBLE[name][0] if name in _ENDPOINT_TROUBLE else _answer_probe(request)

    rows = {name: _entry(use_responses_api=True) for name in (*_ENDPOINT_TROUBLE, "gpt-404")}
    rows["gpt-dropped-low"] = {**_entry(use_responses_api=True), "alias_of": "gpt-dropped"}
    rows["gpt-recovers"] = _entry()
    catalog = tmp_path / "MODEL_INFO.json"
    catalog.write_text(json.dumps(rows))
    dump = tmp_path / "results.json"
    with sse.ScriptedOpenAIServer(answer) as server:
        done = _scan(
            catalog,
            *("--results-json", str(dump)),
            endpoint=server.base_url.removesuffix("/v1"),
            setup=_NO_RETRY_WAITS,
        )
        asked = [request.body["model"] for request in server.requests]
    assert done.returncode == 0, done.stderr
    assert {name: asked.count(name) for name in _ENDPOINT_TROUBLE} == {
        name: requests for name, (_reply, requests) in _ENDPOINT_TROUBLE.items()
    }
    verdicts = {name: (r["supported"], r["conclusive"]) for name, r in _read(dump).items()}
    assert verdicts == {
        **dict.fromkeys(_ENDPOINT_TROUBLE, (False, False)),
        "gpt-404": (False, True),
        "gpt-recovers": (True, True),
    }
    flagged = {name for name, row in _read(catalog).items() if row.get("use_responses_api")}
    assert flagged == set(rows) - {"gpt-404"}


@pytest.mark.parametrize("shape", _STREAM_ENDINGS)
def test_main_test_existing_keeps_the_flags_of_a_model_whose_stream_failed_on_the_server(
    shape: str, tmp_path: Path
) -> None:
    """The retest reads a ``server_error`` inside the Responses stream as endpoint trouble.

    It took it for the route's refusal: the model generated over Chat Completions, which serves
    no tool call here, and lost ``use_responses_api`` and ``fc`` to a failure on OpenAI's side.
    """
    target = tmp_path / "MODEL_INFO.json"
    target.write_text(json.dumps({"gpt-7": _entry(True)}))
    replies = {
        "/v1/responses": (200, _stream_ending(shape, _STREAM_ERRORS["gpt-7"])),
        "/v1/chat/completions": (200, _CHAT_OK),
        "/listing": (200, b"{}"),
    }
    retest = [sys.executable, "-c", _RETEST_CHILD, "--model-info", str(target), "--test-existing"]
    with _http_status_server(404, replies) as endpoint:
        subprocess.run(
            [*retest, endpoint],
            env=_keyless_env(tmp_path / "home", target),
            check=True,
            timeout=300,
        )
    assert _read(target) == {"gpt-7": _entry(True)}


def test_scan_writes_no_catalog_it_did_not_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing catalog is refused, not created; a scan that flips no flag rewrites nothing."""
    import kiss.scripts.update_responses_api_support as scan

    missing = tmp_path / "typo" / "MODEL_INFO.json"
    monkeypatch.setattr(sys, "argv", ["responses", "--model-info", str(missing)])
    with pytest.raises(SystemExit, match="does not exist"):
        scan.main()
    assert not missing.parent.exists()
    # No worker would run the probes: the deadline then reported them all as timed out.
    monkeypatch.setattr(sys, "argv", ["responses", "--model-info", str(missing), "--workers", "0"])
    with pytest.raises(SystemExit, match="--workers 0 must be at least 1"):
        scan.main()
    # A catalog an updater is replacing is waited for instead: its name is absent for an
    # instant on Windows only, so no test on POSIX can open that gap.

    catalog = tmp_path / "MODEL_INFO.json"
    catalog.write_text(compact := json.dumps({"claude-7": _entry()}))  # a rewrite would indent it
    done = _scan(catalog)
    assert done.returncode == 0, done.stderr
    assert catalog.read_text() == compact
    assert "Written to" not in done.stdout


def test_results_dump_is_never_the_catalog_and_is_published_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--results-json`` naming the catalog is refused; a dump is replaced, not rewritten.

    The dump was written over the catalog, in a dry run too, and it truncated its file in
    place: two scans dumping to one file could leave their documents interleaved there.
    """
    import kiss.scripts.update_responses_api_support as scan

    catalog = tmp_path / "MODEL_INFO.json"
    catalog.write_text(compact := json.dumps({"claude-7": _entry()}))
    os.link(catalog, tmp_path / "twin.json")
    spellings = [str(catalog), "MODEL_INFO.json", "twin.json"]
    if os.name != "nt":  # creating a symlink needs no privilege
        (tmp_path / "link.json").symlink_to(catalog)
        spellings.append("link.json")
    monkeypatch.chdir(tmp_path)
    argv = ["responses", "--model-info", str(catalog), "--results-json"]
    for dump in spellings:
        for dry_run in (["--dry-run"], []):
            monkeypatch.setattr(sys, "argv", [*argv, dump, *dry_run])
            with pytest.raises(SystemExit, match="is the catalog"):
                scan.main()
            assert catalog.read_text() == compact

    results = tmp_path / "results.json"
    results.write_text("stale")
    os.link(results, held := tmp_path / "held.json")  # the file a reader of the dump has open
    dry_dump = ("--results-json", "results.json", "--dry-run")
    done = _scan(catalog, *dry_dump, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert (_read(results), held.read_text(), catalog.read_text()) == ({}, "stale", compact)
    assert "(dry-run, catalog not modified)" in done.stdout
    results.unlink()
    done = _scan(catalog, *dry_dump, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    (plain := tmp_path / "plain.json").write_text("{}")  # a new dump has an ordinary file's mode
    assert (_read(results), results.stat().st_mode) == ({}, plain.stat().st_mode)


def test_results_dump_stays_off_a_catalog_that_changes_during_the_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dump is refused under the catalog's name, and written where its name pointed at first.

    ``samefile`` reads the two inodes one after the other: an updater that replaced the catalog
    in between hid that the dump was the catalog, which a dry run that probed nothing then
    emptied.  A link turned towards the catalog while the probes ran was followed by the write.
    """
    import kiss.scripts.update_responses_api_support as scan

    catalog = tmp_path / "MODEL_INFO.json"
    catalog.write_text(seed := json.dumps({"gpt-7": {**_entry(thinking="low"), "fc": False}}))
    argv = ["responses", "--model-info", str(catalog), "--results-json"]

    previous = sys.getprofile()  # the caller's own profiler, put back when the race is staged

    def replace_between_the_stats(frame: Any, event: str, _arg: object) -> None:
        caller = frame.f_back.f_code.co_name if frame.f_back else ""
        if (event, frame.f_code.co_name, caller) == ("return", "stat", "samefile"):
            sys.setprofile(previous)
            (tmp_path / "newer.json").write_text(seed)
            os.replace(tmp_path / "newer.json", catalog)

    monkeypatch.setattr(sys, "argv", [*argv, str(catalog), "--dry-run", "--only", "no-such"])
    sys.setprofile(replace_between_the_stats)
    try:
        with pytest.raises(SystemExit, match="is the catalog"):
            scan.main()
    finally:
        sys.setprofile(previous)
    assert catalog.read_text() == seed
    if os.name == "nt":  # creating a symlink needs a privilege there
        return

    link, dump = tmp_path / "link.json", tmp_path / "results.json"
    link.symlink_to(dump)

    def answer(request: sse.Request) -> sse.Reply:
        link.unlink()
        link.symlink_to(catalog)
        return _answer_probe(request)

    with sse.ScriptedOpenAIServer(answer) as server:
        endpoint = server.base_url.removesuffix("/v1")
        done = _scan(catalog, "--results-json", str(link), endpoint=endpoint)
    assert done.returncode == 0, done.stderr
    assert _read(dump) == {"gpt-7": {"supported": True, "conclusive": True, "detail": "ok"}}
    assert _read(catalog)["gpt-7"]["use_responses_api"] is True


def test_scan_takes_the_max_alias_off_a_family_it_moves_to_chat_completions(
    tmp_path: Path,
) -> None:
    """A model the Responses API refuses loses the flag and the ``-max`` alias that needs it.

    Chat Completions has no ``max`` effort for OpenAI's own models; the alias stayed, without
    the flag.  A probe that reaches no verdict (``gpt-8``'s) removes neither.  Aliases, rows
    that do not generate, have no such endpoint or no key are skipped, and counted as such.
    """
    import kiss.scripts.update_models as mod

    def answer(request: sse.Request) -> sse.Reply:
        status = 404 if request.body["model"] == "gpt-7" else 401
        return sse.Reply(status=status, json_body={"error": {"message": "refused"}})

    rows: dict[str, dict] = {
        "gpt-emb": {**_entry(), "gen": False},
        "claude-7": _entry(),
        "openrouter/z-ai/glm-7": _entry(),
        "o3-pro": _entry(),  # not asked for
    }
    for name in ("gpt-7", "gpt-8"):
        mod._write_entry_with_thinking_split(rows, name, _entry(True, thinking="max"))
    catalog = tmp_path / "MODEL_INFO.json"
    catalog.write_text(json.dumps(rows))
    only = "gpt-,claude-,openrouter/"  # the child has no OpenRouter key
    with sse.ScriptedOpenAIServer(answer) as server:
        done = _scan(catalog, "--only", only, endpoint=server.base_url.removesuffix("/v1"))
        assert {request.body["model"] for request in server.requests} == {"gpt-7", "gpt-8"}
    assert done.returncode == 0, done.stderr
    assert "gpt-7-max" in rows
    mod._write_entry_with_thinking_split(rows, "gpt-7", _entry(thinking="max"))  # as an update
    assert "gpt-7-max" not in rows and "gpt-7-xhigh" in rows
    assert _read(catalog) == rows
    out = done.stdout
    assert "Probing 2 models (13 skipped) ..." in out
    assert "Entries flagged: 0, flags removed: 6 (aliases included)." in out


def test_stale_new_candidate_keeps_the_entry_another_updater_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A verified entry published while a slower updater probed the model survives its candidate."""
    import kiss.scripts.update_models as mod

    catalog = tmp_path / "MODEL_INFO.json"
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", catalog)
    mod.apply_updates_to_file([], [_new_model("gpt-8", True, thinking="xhigh")], [], {})
    published = _read(catalog)
    stale = {**_new_model("gpt-8", False), "input_price_per_1M": 0.0, "needs_pricing": True}
    mod.apply_updates_to_file([], [stale, _new_model("gpt-9", False)], [], {})
    assert _read(catalog) == {**published, "gpt-9": {**_entry(), "comment": "NEW"}}


def test_stale_update_does_not_resurrect_a_model_another_updater_retired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An update computed before another updater retired the model, committed after, is dropped.

    The other way round, a retirement computed before another updater republished the model
    (other prices, capabilities or window) keeps it: the listing that dropped it is the older one.
    An excluded model is removed whatever was published since.
    """
    import kiss.scripts.update_models as mod

    catalog = tmp_path / "MODEL_INFO.json"
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", catalog)
    mod.apply_updates_to_file(
        [], [_new_model("gpt-7", True, thinking="xhigh"), _new_model("gpt-9", False)], [], {}
    )
    snapshot = _read(catalog)  # what the slower updater computed its update from
    mod.apply_updates_to_file([], [], [{"name": "gpt-7", "reason": "removed upstream"}], snapshot)
    retired = _read(catalog)
    assert list(retired) == ["gpt-9"]
    stale = {"name": "gpt-7", "changes": {"input_price_per_1M": 7.0, "thinking": "high"}}
    mod.apply_updates_to_file([stale], [], [], snapshot)
    assert _read(catalog) == retired

    for changes in ({"input_price_per_1M": 3.0}, {"fc": False}, {"context_length": 32768}):
        snapshot = _read(catalog)
        mod.apply_updates_to_file([{"name": "gpt-9", "changes": changes}], [], [], snapshot)
        republished = _read(catalog)
        gone = [{"name": "gpt-9", "reason": "removed upstream"}]
        mod.apply_updates_to_file([], [], gone, snapshot)
        assert _read(catalog) == republished
    mod.apply_updates_to_file([], [], [{"name": "gpt-9", "reason": "excluded model"}], snapshot)
    assert _read(catalog) == {}


@pytest.mark.parametrize(
    ("theirs", "late", "applied"),
    [
        # A flag verified without tools at ``high`` reached the row that now calls them at ``low``,
        ({"fc": True, "thinking": "low"}, {"use_responses_api": True}, False),
        # and a new effort kept the flag the other updater had verified at the old one.
        ({"use_responses_api": True}, {"thinking": "low"}, False),
        # A level above ``high`` is recorded by its alias alone: the base row is as it was probed.
        ({"thinking": "xhigh"}, {"thinking": "low"}, False),
        # Their price is no capability: it does not block the verdicts.  It is newer than the
        # late price, which is dropped: half of each sheet would be a sheet no vendor listed.
        ({"output_price_per_1M": 31.0}, {"thinking": "low", "use_responses_api": True}, True),
    ],
)
def test_stale_capability_verdicts_skip_the_row_another_updater_republished(
    theirs: dict, late: dict, applied: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verdicts probed on the snapshot's capabilities are dropped once the row has others.

    The price of the same update is the vendor's and is still written, to the aliases too,
    unless the other updater published another price sheet meanwhile.
    """
    import kiss.scripts.update_models as mod

    catalog = tmp_path / "MODEL_INFO.json"
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", catalog)
    seed = {**_new_model("gpt-7", False, thinking="high"), "fc": False}
    mod.apply_updates_to_file([], [seed], [], {})
    snapshot = mod.get_current_model_info()  # the row the slower updater probed
    mod.apply_updates_to_file([{"name": "gpt-7", "changes": theirs}], [], [], snapshot)
    republished = _read(catalog)
    changes = {**late, "input_price_per_1M": 7.0}
    mod.apply_updates_to_file([{"name": "gpt-7", "changes": changes}], [], [], snapshot)
    price = {} if "output_price_per_1M" in theirs else {"input_price_per_1M": 7.0}
    family = {name: {**row, **price} for name, row in republished.items()}
    if applied:  # the late verdicts: one effort, the flag on the base and on its one alias
        base = {**family["gpt-7"], **late}
        family = {"gpt-7": base, "gpt-7-low": {**base, "alias_of": "gpt-7"}}
    assert _read(catalog) == family


def test_stale_verdicts_skip_a_row_that_became_an_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A row another updater made an alias, every flag as it was, is no longer the one probed.

    Only the family's highest level was compared, so the late effort landed on the alias.
    """
    import kiss.scripts.update_models as mod

    catalog = tmp_path / "MODEL_INFO.json"
    monkeypatch.setattr(mod, "MODEL_INFO_PATH", catalog)
    seeds = [{**_new_model(n, False, thinking="high"), "fc": False} for n in ("gpt-6", "gpt-7")]
    mod.apply_updates_to_file([], seeds, [], {})
    snapshot = mod.get_current_model_info()
    for changes in ({"alias_of": "gpt-6"}, {"thinking": "low"}):  # theirs, then the late one
        mod.apply_updates_to_file([{"name": "gpt-7", "changes": changes}], [], [], snapshot)
    assert "gpt-7: capabilities changed since they were probed, verdicts skipped" in (
        capsys.readouterr().out
    )
    row = _read(catalog)["gpt-7"]
    assert (row["alias_of"], row["thinking"]) == ("gpt-6", "high")

    # A row stored at ``max`` that another write split into ``high`` and its aliases keeps
    # the family's highest level, so only the base row's own level shows the reshape: the
    # late withdrawal of a flag probed at ``max`` reaches neither the base nor ``-max``.
    flagged = _new_model("gpt-8", True, thinking="max")
    flagged.pop("name")
    catalog.write_text(json.dumps({"gpt-8": flagged}))
    snapshot = mod.get_current_model_info()
    mod.apply_updates_to_file([], [], [], snapshot)  # the second writer normalizes the row
    split = _read(catalog)
    assert split["gpt-8"]["thinking"] == "high" and split["gpt-8-max"]["use_responses_api"]
    late = {"name": "gpt-8", "changes": {"use_responses_api": False}}
    mod.apply_updates_to_file([late], [], [], snapshot)
    assert _read(catalog) == split


# One writer of the catalog ``target``.  "hold" is a read-modify-write cycle under the catalog
# lock that pauses after its read until a line arrives on stdin; "add" is an ordinary update
# that first finds that lock taken (a short wait for it times out), then, after a line on stdin,
# waits for it as usual.
_CATALOG_WRITER_CHILD = """
import faulthandler
import sys
from pathlib import Path

faulthandler.dump_traceback_later(300, exit=True)  # bounds the test's reads of this child's pipe
import kiss.scripts.update_models as mod

mode, target = sys.argv[1:]
mod.MODEL_INFO_PATH = Path(target)
entry = {"context_length": 1, "input_price_per_1M": 1.0, "output_price_per_1M": 1.0}
if mode == "hold":
    with mod.catalog_lock(mod.MODEL_INFO_PATH):
        data = mod._read_model_info_json(mod.MODEL_INFO_PATH)
        print("READ", flush=True)
        sys.stdin.readline()
        mod._write_model_info_json(mod.MODEL_INFO_PATH, {**data, "gpt-A": entry})
else:
    mod.CATALOG_LOCK_TIMEOUT = 0.2
    try:
        mod.apply_updates_to_file([], [{"name": "gpt-B", **entry}], [], {})
        print("NOT CONTENDED", flush=True)
    except TimeoutError:
        print("CONTENDED", flush=True)
        sys.stdin.readline()
        mod.CATALOG_LOCK_TIMEOUT = 120.0
        mod.apply_updates_to_file([], [{"name": "gpt-B", **entry}], [], {})
"""


def test_writers_under_different_homes_share_the_catalog_lock(tmp_path: Path) -> None:
    """A writer with another ``KISS_HOME`` sits out the holder's cycle: both models survive."""
    target = tmp_path / "MODEL_INFO.json"
    target.write_text("{}")
    command = [sys.executable, "-c", _CATALOG_WRITER_CHILD]
    with ExitStack() as cleanup:
        holder = subprocess.Popen(
            [*command, "hold", str(target)],
            env=source_pinned_env(KISS_HOME=str(tmp_path / "a")),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        cleanup.callback(_reap, holder)
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "READ"
        writer = subprocess.Popen(
            [*command, "add", str(target)],
            env=source_pinned_env(KISS_HOME=str(tmp_path / "b")),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        cleanup.callback(_reap, writer)
        assert writer.stdout is not None
        assert writer.stdout.readline().strip() == "CONTENDED"  # the lock under another home
        holder.communicate("\n", timeout=60)
        writer.communicate("\n", timeout=60)
        assert (holder.returncode, writer.returncode) == (0, 0)
    assert set(_read(target)) == {"gpt-A", "gpt-B"}


class _EndlessHandler(BaseHTTPRequestHandler):
    """A peer that never finishes: listing body bytes, header bytes or SSE deltas until released."""

    release: threading.Event

    def _send_until_released(self, piece: bytes) -> None:
        with suppress(OSError):  # the client hung up
            while not self.release.wait(0.01):
                self.wfile.write(piece)
                self.wfile.flush()

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/slow-headers":
            self.wfile.write(b"HTTP/1.0 200 OK\r\nX-Pad: ")
            self._send_until_released(b"a")
            return
        self.send_response(200)
        self.end_headers()
        if self.path == "/listing":
            self.wfile.write(b"{}")
        else:
            self._send_until_released(b" ")

    def do_POST(self) -> None:  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self._send_until_released(b'data: {"choices":[{"index":0,"delta":{"content":"x"}}]}\n\n')

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@contextmanager
def _endless_server() -> Iterator[str]:
    """Serve :class:`_EndlessHandler` on a loopback port for the block; yield its URL."""
    release = threading.Event()
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), type("Handler", (_EndlessHandler,), {"release": release})
    )
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


_LISTING_CHILD = """
import sys
import time
from urllib.request import Request

import kiss.scripts.update_models as mod

mod._LISTING_DEADLINE_SECONDS = 0.5
url = sys.argv[1]
try:
    if url.endswith("/reader"):
        mod._fetch_json(Request(url), time.monotonic() + 0.5)
    else:
        mod.api_get(url)
except TimeoutError:
    print("LISTING CUT OFF")
"""


@pytest.mark.parametrize("path", ["/slow-body", "/slow-headers", "/reader"])
def test_listing_that_never_ends_is_cut_off(path: str, tmp_path: Path) -> None:
    """A listing peer trickling body or header bytes costs three bounded attempts, not forever.

    ``/reader`` is the body reader without its caller: left behind, it stops at the deadline too.
    """
    env = source_pinned_env(KISS_HOME=str(tmp_path / "home"))
    with _endless_server() as endpoint:
        child = subprocess.run(
            [sys.executable, "-c", _LISTING_CHILD, endpoint + path],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
    assert (child.returncode, child.stdout.strip()) == (0, "LISTING CUT OFF"), child.stderr


def test_main_test_existing_survives_a_probe_stream_that_never_ends(tmp_path: Path) -> None:
    """The real updater against a vendor streaming deltas forever: cut off, capabilities kept."""
    target = tmp_path / "MODEL_INFO.json"
    target.write_text(json.dumps({"gpt-7": _entry()}))
    child = _retest_child("mod._CAPABILITY_DEADLINE_SECONDS = 1")
    with _endless_server() as endpoint:
        done = subprocess.run(
            [sys.executable, "-c", child, "--model-info", str(target), "--test-existing", endpoint],
            env=_keyless_env(tmp_path / "home", target),
            capture_output=True,
            text=True,
            timeout=120,
        )
    assert done.returncode == 0, done.stderr
    assert "gpt-7: probe inconclusive, stored capabilities kept" in done.stdout
    assert _read(target) == {"gpt-7": _entry()}


_STUCK_BATCH_CHILD = """
import signal, sys, threading, time
from kiss.scripts import update_responses_api_support as scan

mode, target = sys.argv[1:3]
# A test run started in the background of a non-interactive shell
# inherits SIGINT ignored, and Python then installs no handler for it;
# the Ctrl-C under test needs the one an interactive run has.
signal.signal(signal.SIGINT, signal.default_int_handler)

def interrupt_per_stdin_line():
    # Windows: the test cannot send SIGINT (Popen.send_signal refuses it,
    # and a console Ctrl-C event reaches every process of the console),
    # so each line it writes here raises the SIGINT from a thread, which
    # lands in the main thread as a console Ctrl-C does.
    for _line in sys.stdin:
        signal.raise_signal(signal.SIGINT)

if sys.platform == "win32" and mode.startswith("interrupt"):
    threading.Thread(target=interrupt_per_stdin_line, daemon=True).start()
if mode == "control":
    # More than a pipe holds, before the probe starts (a warning, a debug log):
    # the test must not stall on a stderr nobody reads yet.
    sys.stderr.write("noise\\n" * 40000)

started = threading.Event()

def stuck(name, fc=True, thinking=None):
    print("PROBE_STARTED", flush=True)
    started.set()
    if mode == "dump-error":
        return scan.ProbeResult(name, True, "ok")
    threading.Event().wait()

finished_in_time = scan._finished_in_time

def deadline_once_started(futures, deadline):
    # The batch deadline falls once the probe is stuck and, with "broken-pipe",
    # the test has closed the pipe (a line on stdin says so): not on a timer
    # that a late worker or a slow test could miss.
    started.wait()
    if mode == "broken-pipe":
        sys.stdin.readline()
    return finished_in_time(futures, time.monotonic())

def interrupt_at_shutdown(frame, event, arg):
    # A real SIGINT the moment main() enters _shutdown_pool, i.e. after
    # the batch was published and before the stuck worker is dealt with.
    if frame.f_code is scan._shutdown_pool.__code__:
        sys.settrace(None)
        signal.raise_signal(signal.SIGINT)
    return None

class Candidates(list):
    # Yields its one name, then never ends: main() is still inside its
    # submission loop, the first probe already running, when the
    # interrupt lands.
    def __iter__(self):
        yield from list.__iter__(self)
        threading.Event().wait()

candidates = Candidates(["gpt-7"]) if mode == "interrupt-submit" else ["gpt-7"]
scan.probe_responses_support = stuck
scan._candidate_names = lambda data, only: (candidates, 0)
if not mode.startswith(("interrupt", "dump")):
    scan._finished_in_time = deadline_once_started
sys.argv = ["responses", "--model-info", target, "--workers", "1"]
if mode in ("write-error", "dump-error"):
    sys.argv += ["--results-json", target + "-no-such-dir/results.json"]
if mode == "shutdown-interrupt":
    sys.settrace(interrupt_at_shutdown)
scan.main()
"""


class TestStuckBatchTerminates:
    """A worker stuck in a vendor stream must never keep the process alive.

    The pool's workers are non-daemon threads, so interpreter shutdown
    would join a stuck one forever; every exit path, not just the happy
    one, has to bypass that join.  Each scenario runs the real ``main`` in
    a subprocess with a probe that blocks forever.
    """

    def _run(self, tmp_path: Path, mode: str) -> tuple[int, str, str]:
        catalog = tmp_path / f"{mode}.json"
        catalog.write_text(json.dumps({"gpt-7": _entry()}) + "\n")
        env = source_pinned_env(KISS_HOME=str(tmp_path / "home"))
        with ExitStack() as cleanup:
            # A file, not a pipe: the child may write any amount to it before its probe starts.
            err = cleanup.enter_context(open(tmp_path / f"{mode}.err", "w+b"))
            # The child's stdin, written by hand: a line on it is the Ctrl-C on
            # Windows or the closed pipe (see the script), and ``communicate``
            # would close a ``stdin=PIPE`` on its first call, before a second
            # line is due.
            trigger_read, trigger_write = os.pipe()
            cleanup.callback(os.close, trigger_write)
            try:
                # No -u: stdout is a block-buffered pipe, as in a real piped run;
                # what the test reads is flushed explicitly or by the hard exits.
                child = subprocess.Popen(
                    [sys.executable, "-c", _STUCK_BATCH_CHILD, mode, str(catalog)],
                    stdin=trigger_read,
                    stdout=subprocess.PIPE,
                    stderr=err,
                    # Unbuffered bytes: ``readline`` below reads up to the line and no further,
                    # while ``communicate`` reads the pipe itself, never a buffer of it.
                    bufsize=0,
                    env=env,
                )
            finally:
                os.close(trigger_read)
            cleanup.callback(_reap, child)
            watchdog = threading.Timer(_DEADLINE_TEST_SECONDS, child.kill)  # bounds every read
            cleanup.callback(watchdog.cancel)
            watchdog.start()
            code, out = self._observe(child, mode, trigger_write, err)
            err.seek(0)
            return code, out, err.read().decode()

    @staticmethod
    def _observe(
        child: subprocess.Popen, mode: str, trigger_write: int, err: IO[bytes]
    ) -> tuple[int, str]:
        """Drive ``child`` through ``mode`` once its probe started; return its status and stdout.

        ``err`` is the file of its stderr, quoted when the child does not exit.
        """
        assert child.stdout is not None
        while True:
            line = child.stdout.readline()
            assert line, "child exited before its probe started"
            if b"PROBE_STARTED" in line:
                break
        if mode == "broken-pipe":
            child.stdout.close()
            # ``communicate`` reads the pipes left: its Windows reader
            # thread would fail on the closed one.
            child.stdout = None
            os.write(trigger_write, b"\n")  # the pipe is gone: the deadline may fall
        # CPython acts on a signal only when the main thread next runs
        # bytecode; one that lands in the moment between its last
        # bytecode and the futex wait of the batch deadline is noticed
        # when that wait returns (observed in about 4% of runs under
        # load).  So a Ctrl-C the child did not act on within a second
        # is sent again, as a user would press it again.  On Windows
        # the child raises it per line on its stdin (see the script).
        interrupt = mode.startswith("interrupt")
        for _ in range(20 if interrupt else 1):
            if interrupt and sys.platform == "win32":
                os.write(trigger_write, b"\n")
            elif interrupt:
                child.send_signal(signal.SIGINT)
            with suppress(subprocess.TimeoutExpired):
                out, _ = child.communicate(timeout=1 if interrupt else 20)
                return child.returncode, (out or b"").decode()
        child.kill()
        out, _ = child.communicate(timeout=10)
        err.seek(0)
        stuck = f"{mode}: process still alive with a stuck worker"
        pytest.fail(f"{stuck}\n{(out or b'').decode()}\n{err.read().decode()}")

    def test_deadline_exits_partial(self, tmp_path: Path) -> None:
        """Deadline reached, publish fine: status 2 after the report (no verdict, no write)."""
        code, out, err = self._run(tmp_path, "control")
        # All of it, written before the probe started; by lines, as Windows ends them in "\r\n".
        assert err.splitlines().count("noise") == 40000
        assert code == 2
        assert "probe timed out (inconclusive)" in out
        assert "Entries flagged: 0, flags removed: 0" in out

    def test_publication_failure_after_deadline_exits(self, tmp_path: Path) -> None:
        """A failed --results-json write after the deadline still exits, traceback included."""
        code, out, err = self._run(tmp_path, "write-error")
        assert code == 1
        assert "FileNotFoundError" in err
        assert "Written to" not in out

    def test_failed_results_dump_keeps_the_published_verdict(self, tmp_path: Path) -> None:
        """A ``--results-json`` that cannot be written costs the dump, not the catalog update."""
        code, _out, err = self._run(tmp_path, "dump-error")
        assert code == 1
        assert "FileNotFoundError" in err
        assert _read(tmp_path / "dump-error.json")["gpt-7"]["use_responses_api"] is True

    def test_interrupt_during_stuck_probe_exits(self, tmp_path: Path) -> None:
        """Ctrl-C while a probe is stuck ends the process with the interrupt visible."""
        code, _out, err = self._run(tmp_path, "interrupt")
        assert code == 1
        assert "KeyboardInterrupt" in err

    def test_interrupt_during_submission_exits(self, tmp_path: Path) -> None:
        """Ctrl-C while probes are still being submitted, the first already stuck, ends too.

        Submission starts workers before the batch is waited on, so an
        interrupt that lands there has a running worker to abandon as
        well.
        """
        code, _out, err = self._run(tmp_path, "interrupt-submit")
        assert code == 1
        assert "KeyboardInterrupt" in err

    def test_interrupt_after_publication_exits(self, tmp_path: Path) -> None:
        """Ctrl-C after the batch was published, as the pool is shut down, ends too.

        The child raises the SIGINT itself the moment ``_shutdown_pool`` is
        entered, so it lands deterministically after publication and
        before the stuck worker is abandoned.
        """
        code, out, err = self._run(tmp_path, "shutdown-interrupt")
        assert code == 1
        assert "KeyboardInterrupt" in err
        assert "Entries flagged: 0, flags removed: 0" in out

    def test_broken_stdout_pipe_still_exits(self, tmp_path: Path) -> None:
        """A stdout reader that went away must not keep the process alive.

        The publication print fails with ``BrokenPipeError`` (on Windows
        the C runtime reports the dead pipe as ``EINVAL``); the failed
        flush keeps the buffered bytes, so the error path's own
        ``sys.stdout.flush()`` raises again and must not get in the way
        of the hard exit.
        """
        code, _out, err = self._run(tmp_path, "broken-pipe")
        assert code == 1
        dead_pipe = "BrokenPipeError"
        if sys.platform == "win32":
            dead_pipe = "OSError: [Errno 22] Invalid argument"
        assert dead_pipe in err, err


# The scan of :data:`_SCAN_SETUP` whose batch deadline falls a number of seconds after its worker
# admits a given probe (both given before the endpoint), not after main() started: a worker that a
# loaded machine starts late finds the deadline as far ahead as one on time.  The real
# ``_probe_before`` and ``_finished_in_time`` get that deadline; the probes admitted before the
# given one have none, and the report waits for it to be set.
_DEADLINE_CHILD = _SCAN_SETUP + """
import math, threading, time
held = sys.argv.pop()
seconds = float(sys.argv.pop())
admitted = threading.Event()
deadline = math.inf
probe_before, finished_in_time = scan._probe_before, scan._finished_in_time

def probe_before_deadline(_unset, name, fc, thinking):
    global deadline
    if name == held:  # one worker: no other probe is admitted meanwhile
        deadline = time.monotonic() + seconds
        admitted.set()
    return probe_before(deadline, name, fc, thinking)

def finished_before_deadline(futures, _unset):
    admitted.wait()
    return finished_in_time(futures, deadline)

scan._probe_before, scan._finished_in_time = probe_before_deadline, finished_before_deadline
scan.main()
"""
_DEADLINE_TEST_SECONDS = 120.0  # past it the scan under test is killed: no wait below is unbounded


def _wait_while_running(event: threading.Event, child: subprocess.Popen) -> bool:
    """Wait for ``event`` while ``child`` runs, at most :data:`_DEADLINE_TEST_SECONDS`.

    Returns:
        Whether ``event`` was set: a child that exited first ends the wait at once.
    """
    end = time.monotonic() + _DEADLINE_TEST_SECONDS
    while not event.wait(0.05):
        if child.poll() is not None or time.monotonic() > end:
            return event.is_set()
    return True


def _read_line_while_running(fd: int, child: subprocess.Popen) -> bytes:
    """Read the non-blocking ``fd`` up to a newline, while ``child`` runs; return what came."""
    got = b""
    end = time.monotonic() + _DEADLINE_TEST_SECONDS
    while b"\n" not in got and child.poll() is None and time.monotonic() < end:
        if select.select([fd], [], [], 0.05)[0]:
            chunk = os.read(fd, 65536)
            if not chunk:  # the scan closed its output
                break
            got += chunk
    return got


@posix_only("a FIFO that is full stands for the reader that holds the scan's report")
@pytest.mark.parametrize("held", ["catalog", "report"])
def test_deadline_keeps_the_probes_still_queued_unsent(held: str, tmp_path: Path) -> None:
    """A probe still queued at the deadline is never sent, nor reported twice.

    The one worker is inside a probe at the deadline.  When that probe ended, the worker went on
    to the queued ones: they were sent to the vendor, and paid for, below the lines that timed
    them out.  Cancelling them at the deadline was the reporting loop's to do, so they were
    still sent while that loop was held printing a verdict (``report``: nobody reads the full
    FIFO that is the scan's output); in ``catalog`` the loop is free and another updater holds
    the catalog instead.
    """
    in_time = 1 if held == "report" else 0  # the probes answered before the deadline
    asked, out = _queued_probe_scan(tmp_path, in_time)
    assert asked == _QUEUED_NAMES[: in_time + 1], out
    assert out.count("[PASS]") == in_time, out
    assert out.count("probe timed out (inconclusive)") == 3 - in_time, out


_QUEUED_NAMES = ["gpt-7", "gpt-8", "gpt-9"]


def _queued_probe_scan(root: Path, in_time: int) -> tuple[list[str], str]:
    """Run the scan of :data:`_QUEUED_NAMES` by one worker, its batch deadline set as it starts
    the probe that is in flight at it, the one after the ``in_time`` first.

    That probe is held past the deadline; with ``in_time`` (``report``), the one before it is
    answered first, the print of its verdict held by the full FIFO.  The catalog is locked by
    this test until the deadline has passed.

    Returns:
        The models the vendor was asked about and the scan's output.
    """
    import kiss.scripts.update_models as mod

    seconds = 2.0  # from the start of the held probe to the deadline: time for the report to block
    catalog, fifo, err_path = root / "MODEL_INFO.json", root / "out", root / "err"
    names = _QUEUED_NAMES  # the order the scan probes them in
    catalog.write_text(json.dumps({name: {**_entry(), "fc": False} for name in names}))
    sent = [threading.Event() for _ in names]
    may_end = [threading.Event() for _ in names]
    asked: list[str] = []

    def answer(request: sse.Request) -> sse.Reply:
        asked.append(request.body["model"])
        sent[len(asked) - 1].set()
        may_end[len(asked) - 1].wait(_DEADLINE_TEST_SECONDS)
        return _answer_probe(request)

    os.mkfifo(fifo)
    argv = ["--model-info", str(catalog), "--workers", "1", str(seconds), names[in_time]]
    # Undone in reverse: the watchdog, the scan, the catalog lock, the held probes (before the
    # server joins their handlers), the server, the FIFO's read end.
    with ExitStack() as cleanup:
        output = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
        cleanup.callback(os.close, output)
        server = cleanup.enter_context(sse.ScriptedOpenAIServer(answer))
        for gate in may_end:
            cleanup.callback(gate.set)
        err = cleanup.enter_context(open(err_path, "w"))
        catalog_held = cleanup.enter_context(ExitStack())
        catalog_held.enter_context(mod.catalog_lock(catalog))
        endpoint = server.base_url.removesuffix("/v1")
        with open(fifo, "wb") as report:  # closed here: the scan's end is the end of its output
            child = subprocess.Popen(
                [sys.executable, "-u", "-c", _DEADLINE_CHILD, *argv, endpoint],
                stdout=report,
                stderr=err,
                env=_keyless_env(root / "home", catalog),
            )
        cleanup.callback(_reap, child)
        watchdog = threading.Timer(_DEADLINE_TEST_SECONDS, child.kill)
        cleanup.callback(watchdog.cancel)
        watchdog.start()
        started = _read_line_while_running(output, child)  # "Probing 3 models ..."
        _expect_sent(sent[0], child, started, err_path)
        in_flight = time.monotonic()  # with no `in_time`, the deadline is less than `seconds` away
        if in_time:
            filler = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
            try:
                for chunk in (b"\n" * 65536, b"\n"):  # until not one more byte fits
                    with suppress(BlockingIOError):
                        while True:
                            os.write(filler, chunk)
            finally:
                os.close(filler)
            may_end[0].set()  # its verdict is the print that is held
            _expect_sent(sent[1], child, started, err_path)
            in_flight = time.monotonic()  # the deadline is less than `seconds` away
        time.sleep(max(0.0, in_flight + seconds - time.monotonic()))
        may_end[in_time].set()  # the probe in flight at the deadline ends: the worker is free
        # The head start a wrongly sent queued probe gets before the scan may end; whether one
        # was sent is read from the server's trace once its handlers are joined, below.
        sent[in_time + 1].wait(1.0)
        catalog_held.close()
        os.set_blocking(output, True)
        with open(output, "rb", closefd=False) as reader:
            out = (started + reader.read()).replace(b"\n\n", b"").decode()  # without the filler
        assert child.wait(timeout=_DEADLINE_TEST_SECONDS) == 2, out + err_path.read_text()
    return asked, out


def _expect_sent(sent: threading.Event, child: subprocess.Popen, out: bytes, err: Path) -> None:
    """Wait for the probe ``sent`` to reach the vendor; fail with the scan's output if it never is.

    ``err`` is the file of the scan's stderr, read by path: the scan's writes moved the offset of
    the handle it shares with this test to the end of the file.
    """
    if not _wait_while_running(sent, child):
        status = child.poll()
        pytest.fail(f"probe not sent, scan status {status}:\n{out!r}\n{err.read_text()}")


def test_verdicts_that_came_in_time_survive_a_slow_reader() -> None:
    """A verdict that finished before the deadline is reported even when it is read after it.

    The reader was held on the first verdict past the deadline; the wait then timed out
    and dropped the second one, which had come in time.  A probe still running at the
    deadline is not reported.
    """
    import concurrent.futures

    import kiss.scripts.update_responses_api_support as scan

    # Futures completed by hand, no pool: each probe finishes exactly where the test says.
    first, second, running = (concurrent.futures.Future[Any]() for _ in range(3))
    first.set_result("first")
    running.set_running_or_notify_cancel()  # a running probe cannot be cancelled
    deadline = time.monotonic() + 0.1
    reader = scan._finished_in_time({first: "a", second: "b", running: "c"}, deadline)
    verdicts = [next(reader)]
    second.set_result(True)  # the second verdict comes, while the reader is held
    time.sleep(max(0.0, deadline - time.monotonic()))  # the reader is held past the deadline
    verdicts += list(reader)
    assert verdicts == ["first", True]
    assert not running.cancelled()


class TestResponsesApiProbe:
    """test_responses_api / probe_responses_support end-to-end behavior."""

    def test_model_without_openai_compatible_endpoint_reports_false(self) -> None:
        """Anthropic/Gemini-native names have no /v1/responses to probe."""
        from kiss.scripts.update_models import test_responses_api
        from kiss.scripts.update_responses_api_support import probe_responses_support

        assert test_responses_api("claude-test-model", fc=True) is False
        result = probe_responses_support("gemini-test-model")
        assert result.supported is False
        assert result.detail == "no OpenAI-compatible endpoint"

    @pytest.mark.live_api
    @pytest.mark.skipif(
        not os.environ.get("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set"
    )
    def test_live_probe_matches_documented_support(self) -> None:
        """Live: a Responses-capable model passes, a chat-only model fails."""
        from kiss.scripts.update_models import test_responses_api

        assert test_responses_api("gpt-4o-mini", fc=True) is True
        assert test_responses_api("gpt-4o-mini-search-preview", fc=False) is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
