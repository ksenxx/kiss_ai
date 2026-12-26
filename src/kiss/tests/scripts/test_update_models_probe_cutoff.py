"""A capability check the updater gave up on sends the vendor no further probe.

``test_model_capabilities`` waits ``_CAPABILITY_DEADLINE_SECONDS`` for a model's probes and
then answers "unknown"; the thread that runs them cannot be interrupted while a request is
under way, but it must not go on to the embedding, tool, effort and Responses probes, whose
results nobody reads.  Review P187-11.
"""

from __future__ import annotations

import threading
from typing import Any

import pytest

import kiss.scripts.update_models as mod
from kiss.tests.core.models import openai_sse_harness as sse
from kiss.tests.scripts.test_update_models_responses_api import (
    _CHAT_OK,
    _UNSUPPORTED_EFFORT,
    _use_local_openai,
)
from kiss.tests.server.pause import Pause


def test_an_abandoned_capability_check_starts_no_further_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first probe's answer is held past the deadline.  Once it arrives, the probes' thread
    ends without another request (it used to send the embedding probe and the rest)."""
    release = threading.Event()

    def answer(_request: sse.Request) -> sse.Reply:
        return sse.Reply(sse_chunks=[_CHAT_OK], headers_gate=release)

    with sse.ScriptedOpenAIServer(answer) as server:
        _use_local_openai(monkeypatch, server.base_url.removesuffix("/v1"))
        monkeypatch.setattr(mod, "_CAPABILITY_DEADLINE_SECONDS", 1.0)
        earlier = set(threading.enumerate())
        try:
            capabilities = mod.test_model_capabilities("gpt-8")
            probing = [t for t in set(threading.enumerate()) - earlier if "_settle" in t.name]
        finally:
            release.set()
        assert capabilities["gen"] is None and capabilities["thinking"] == mod.UNVERIFIED
        assert len(probing) == 1
        probing[0].join(timeout=120)
        assert not probing[0].is_alive()
        assert [request.path for request in server.requests] == ["/v1/chat/completions"]


def _any_call(_locals: dict[str, Any]) -> bool:
    return True


def _chat_ok(_request: sse.Request) -> sse.Reply:
    return sse.Reply(sse_chunks=[_CHAT_OK])


def test_a_check_abandoned_during_the_key_lookup_sends_no_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The lookup of the probes' key is held past the deadline.  Once it returns, the probes'
    thread ends without a request (it used to send the generation probe)."""
    with sse.ScriptedOpenAIServer(_chat_ok) as server:
        _use_local_openai(monkeypatch, server.base_url.removesuffix("/v1"))
        monkeypatch.setattr(mod, "_CAPABILITY_DEADLINE_SECONDS", 1.0)
        earlier = set(threading.enumerate())
        with Pause(mod._probe_credential_configured.__code__, _any_call) as lookup:
            capabilities = mod.test_model_capabilities("gpt-8")
            assert lookup.paused.is_set()
            probing = [t for t in set(threading.enumerate()) - earlier if "_settle" in t.name]
        assert capabilities["gen"] is None and capabilities["thinking"] == mod.UNVERIFIED
        assert len(probing) == 1
        probing[0].join(timeout=120)
        assert not probing[0].is_alive()
        assert server.requests == []


def test_an_abandoned_effort_probe_asks_for_no_further_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The check is abandoned while the top level's request is under way; the vendor refuses
    that level, and the lower ones are not asked for: the ladder stays unverified."""
    abandoned = threading.Event()

    def answer(_request: sse.Request) -> sse.Reply:
        abandoned.set()
        return sse.Reply(status=400, json_body=_UNSUPPORTED_EFFORT)

    with sse.ScriptedOpenAIServer(answer) as server:
        _use_local_openai(monkeypatch, server.base_url.removesuffix("/v1"))
        assert mod.detect_thinking_level("gpt-8", None, abandoned) == mod.UNVERIFIED
        assert len(server.requests) == 1
