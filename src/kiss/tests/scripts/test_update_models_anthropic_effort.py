# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``update_models.py`` effort ladders and alias generation for direct Claude.

Anthropic exposes ``output_config.effort`` (``low`` / ``medium`` / ``high``
/ ``xhigh`` / ``max``, https://platform.claude.com/docs/en/build-with-claude/effort).
``AnthropicModel`` maps the framework-wide ``reasoning_effort`` key onto it,
so ``update_models.py`` probes direct ``claude-*`` keys exactly like the
OpenAI family and writes ``-{level}`` aliases.  The per-generation ladders
pinned here were verified live on 2026-10-07:

* Opus 4.5 → ``low`` / ``medium`` / ``high`` (``xhigh`` / ``max`` → HTTP 400);
* Opus 4.6, Sonnet 4.6 → ``low`` / ``medium`` / ``high`` / ``max``
  (``xhigh`` → HTTP 400);
* Opus 4.7+, Sonnet 5+, Fable → all five levels;
* Haiku 4.5, Sonnet 4.5 → "This model does not support the effort parameter".
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

import kiss.scripts.update_models as mod
from kiss.core import config as config_module
from kiss.tests.core.models.anthropic_sse_harness import text_message_stream

FULL = ("low", "medium", "high", "xhigh", "max")


class _EffortHandler(BaseHTTPRequestHandler):
    """A Messages endpoint that answers HTTP 400 to an ``output_config.effort`` it does not take.

    The server carries ``accepted`` (the levels it takes) and ``efforts`` (the
    level of every request, in arrival order).
    """

    def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        """Record the request's effort and answer it."""
        server: _EffortServer = self.server  # type: ignore[assignment]
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        effort = body.get("output_config", {}).get("effort")
        server.efforts.append(effort)
        if effort in server.accepted:
            status, ctype, reply = 200, "text/event-stream", b"".join(text_message_stream())
        else:
            error = {"type": "invalid_request_error", "message": "unsupported effort"}
            status, ctype = 400, "application/json"
            reply = json.dumps({"type": "error", "error": error}).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Silence the default stderr access log."""


class _EffortServer(ThreadingHTTPServer):
    """The loopback server :class:`_EffortHandler` answers on."""

    def __init__(self, accepted: set[str]) -> None:
        super().__init__(("127.0.0.1", 0), _EffortHandler)
        self.accepted = accepted
        self.efforts: list[str | None] = []


@contextmanager
def _claude_endpoint(
    accepted: set[str], monkeypatch: pytest.MonkeyPatch
) -> Iterator[_EffortServer]:
    """Point the real Anthropic client at an :class:`_EffortServer` taking *accepted*."""
    server = _EffortServer(accepted)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize(
    ("name", "ladder"),
    [
        ("claude-opus-4-5", ("low", "medium", "high")),
        ("claude-opus-4-5-20251101", ("low", "medium", "high")),
        ("claude-opus-4-6", ("low", "medium", "high", "max")),
        ("claude-sonnet-4-6", ("low", "medium", "high", "max")),
        ("claude-opus-4-7", FULL),
        ("claude-opus-4-8", FULL),
        ("claude-opus-5", FULL),
        ("claude-opus-5-5", FULL),
        ("claude-sonnet-5", FULL),
        ("claude-sonnet-5-5", FULL),
        ("claude-fable-5", FULL),
        ("claude-fable-5-1", FULL),
    ],
)
def test_anthropic_ladder_per_generation(name: str, ladder: tuple[str, ...]) -> None:
    assert mod._thinking_scale_for(name) == ladder
    assert "high" in ladder  # required by _write_entry_with_thinking_split


def test_non_claude_keys_keep_their_own_ladders() -> None:
    assert mod._thinking_scale_for("gpt-6.1-sol") == (*mod._THINKING_LEVELS, "max")
    assert mod._thinking_scale_for("codex/gpt-6.1") == mod._THINKING_LEVELS
    assert mod._thinking_scale_for("cc/claude-opus-4-6") == ("low", "medium", "high", "max")
    rolling = "openrouter/~anthropic/claude-opus-latest"  # no fixed Claude model behind it
    assert mod._thinking_scale_for(rolling) == mod._THINKING_LEVELS


def test_openrouter_claude_slugs_use_the_twin_ladder() -> None:
    """A dotted OpenRouter slug gets the ladder of the hyphenated Claude id behind it."""
    assert mod._thinking_scale_for("openrouter/anthropic/claude-opus-5.5") == FULL
    assert mod._thinking_scale_for("openrouter/anthropic/claude-opus-4.5") == (
        "low",
        "medium",
        "high",
    )
    assert mod._thinking_scale_for("openrouter/anthropic/claude-sonnet-4.6") == (
        "low",
        "medium",
        "high",
        "max",
    )


@pytest.mark.parametrize(
    ("name", "accepted", "verdict", "wire"),
    [
        ("claude-opus-5-5", set(FULL), "max", ["max"]),
        # Opus 4.6's ladder has no ``xhigh``: below ``max`` the next probe is ``high``.
        ("claude-opus-4-6", {"low", "medium", "high"}, "high", ["max", "high"]),
        ("claude-opus-4-5", {"low", "medium", "high"}, "high", ["high"]),
        # Haiku 4.5 / Sonnet 4.5 reject the parameter at every level.
        ("claude-haiku-4-5", set(), None, ["max", "xhigh", "high", "medium", "low"]),
    ],
)
def test_detect_probes_direct_claude_descending(
    name: str,
    accepted: set[str],
    verdict: str | None,
    wire: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real client sends each rung of the model's ladder as ``output_config.effort``."""
    with _claude_endpoint(accepted, monkeypatch) as server:
        assert mod.detect_thinking_level(name) == verdict
    assert server.efforts == wire


def test_cc_and_openrouter_claude_stay_gated(monkeypatch: pytest.MonkeyPatch) -> None:
    """``cc/`` and OpenRouter Claude keys are mirrored from their twin, never probed."""
    with _claude_endpoint(set(FULL), monkeypatch) as server:
        assert mod.detect_thinking_level("cc/claude-opus-5-5") is None
        assert mod.detect_thinking_level("openrouter/anthropic/claude-opus-5.5") is None
    assert server.efforts == []


def test_split_writes_five_claude_aliases_and_high_base() -> None:
    """A ``max`` verdict materializes all five siblings; base keeps ``high``."""
    data: dict[str, dict[str, Any]] = {}
    entry = mod._build_entry(ctx=500000, inp=5.0, out=25.0, fc=True, thinking="max")
    mod._write_entry_with_thinking_split(data, "claude-opus-5-5", entry)
    assert data["claude-opus-5-5"]["thinking"] == "high"
    assert "alias_of" not in data["claude-opus-5-5"]
    for level in FULL:
        alias = data[f"claude-opus-5-5-{level}"]
        assert alias["alias_of"] == "claude-opus-5-5"
        assert alias["thinking"] == level
        assert alias["input_price_per_1M"] == 5.0
        assert alias["output_price_per_1M"] == 25.0


def test_split_skips_xhigh_for_opus_4_6() -> None:
    data: dict[str, dict[str, Any]] = {}
    entry = mod._build_entry(ctx=200000, inp=5.0, out=25.0, fc=True, thinking="max")
    mod._write_entry_with_thinking_split(data, "claude-opus-4-6", entry)
    assert "claude-opus-4-6-xhigh" not in data
    assert set(data) == {"claude-opus-4-6"} | {
        f"claude-opus-4-6-{lvl}" for lvl in ("low", "medium", "high", "max")
    }


def test_split_writes_three_aliases_for_opus_4_5() -> None:
    data: dict[str, dict[str, Any]] = {}
    entry = mod._build_entry(ctx=200000, inp=5.0, out=25.0, fc=True, thinking="high")
    mod._write_entry_with_thinking_split(data, "claude-opus-4-5", entry)
    assert set(data) == {"claude-opus-4-5"} | {
        f"claude-opus-4-5-{lvl}" for lvl in ("low", "medium", "high")
    }


def test_xhigh_top_without_max_sibling_survives_normalization() -> None:
    """A five-level ladder whose live top is ``xhigh`` has no ``-max`` sibling.

    The recorded maximum must be reconstructed from the highest generated
    sibling, not from the ladder's last rung, or normalization would read
    the base's ``high`` cap marker as the real top and drop ``-xhigh``.
    """
    data: dict[str, dict[str, Any]] = {}
    entry = mod._build_entry(ctx=500000, inp=5.0, out=25.0, fc=True, thinking="xhigh")
    mod._write_entry_with_thinking_split(data, "claude-opus-5-5", entry)
    assert data["claude-opus-5-5"]["thinking"] == "high"
    assert "claude-opus-5-5-xhigh" in data
    assert "claude-opus-5-5-max" not in data
    assert (
        mod._stored_max_thinking_level(data, "claude-opus-5-5", data["claude-opus-5-5"]) == "xhigh"
    )

    mod._normalize_thinking_splits(data)
    assert "claude-opus-5-5-xhigh" in data
    assert "claude-opus-5-5-max" not in data

    # A price-only rewrite (remove_stale_siblings=False) keeps the top too.
    mod._write_entry_with_thinking_split(
        data, "claude-opus-5-5", data["claude-opus-5-5"], remove_stale_siblings=False
    )
    assert "claude-opus-5-5-xhigh" in data
    assert "claude-opus-5-5-max" not in data


def test_recorded_max_level_scans_all_levels_above_stored() -> None:
    scale = ("low", "medium", "high", "xhigh", "max")
    data = {
        "m": {"thinking": "high"},
        "m-xhigh": {"thinking": "xhigh", "alias_of": "m"},
    }
    assert mod._recorded_max_level(data, "m", scale, "high") == "xhigh"
    data["m-max"] = {"thinking": "max", "alias_of": "m"}
    assert mod._recorded_max_level(data, "m", scale, "high") == "max"
    assert mod._recorded_max_level({"m": {"thinking": "high"}}, "m", scale, "high") == "high"
    # A foreign entry occupying the sibling name is not a generated alias.
    foreign = {"m": {"thinking": "high"}, "m-max": {"thinking": "max"}}
    assert mod._recorded_max_level(foreign, "m", scale, "high") == "high"
