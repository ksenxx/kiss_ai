# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-12 (core-models-a): a keep-alive ping under a ``timeout`` model_config.

``timeout`` is a request parameter the Anthropic SDK accepts, so a
``model_config`` carrying it survives into the ping's kwargs.  The ping
used to pass its own bound as a second ``timeout=`` keyword, which raised
``TypeError`` on every ping; the keep-alive thread swallowed that as a
failed ping and the prompt cache silently went cold.  Same harness as
:mod:`kiss.tests.core.test_prompt_cache_keepalive`: a real
:class:`~kiss.core.kiss_agent.KISSAgent` on the native Anthropic adapter
against the scripted local Messages server.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

import kiss.core.prompt_cache_keepalive as keepalive
from kiss.core.models.anthropic_model import KEEP_ALIVE_TIMEOUT_SECONDS
from kiss.tests.core import local_anthropic_server as anthropic_server
from kiss.tests.core.test_prompt_cache_keepalive import _run_anthropic_agent

# The requests the stand-in recorded, for ``wait_for_a_ping`` to watch.
_RECORDED: list[dict[str, Any]] = []


def wait_for_a_ping(timeout_seconds: int) -> str:
    """Run (standing in for a long build) until the first keep-alive ping reached the server.

    Args:
        timeout_seconds: Declared timeout; only its size matters to the keep-alive.
    """
    deadline = time.monotonic() + 30
    while not any(not request.get("stream") for request in _RECORDED):
        if time.monotonic() > deadline:
            return "no ping arrived"
        time.sleep(0.01)
    return f"pinged with timeout {timeout_seconds}"


def test_ping_keeps_its_own_timeout_when_model_config_sets_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.3)
    script = [
        anthropic_server.tool_use_message(
            "wait_for_a_ping", {"timeout_seconds": 600}, 20_000, "toolu_1"
        ),
        anthropic_server.tool_use_message("finish", {"result": "<p>done</p>"}, 21_000, "toolu_2"),
    ]
    with anthropic_server.serve(script) as (url, requests):
        monkeypatch.setitem(globals(), "_RECORDED", requests)
        agent = _run_anthropic_agent(
            monkeypatch, url, len(script), tools=[wait_for_a_ping], model_config={"timeout": 60}
        )
    steps = [r for r in requests if r.get("stream")]
    pings = [r for r in requests if not r.get("stream")]
    # The tool runs until a ping arrives (none was sent before the fix).
    # A per-request timeout is a client option the SDK sends as a header,
    # never in the body: the steps carry the caller's, the pings their own.
    assert "pinged with timeout 600" in str(agent.model.conversation)
    assert len(steps) == 2 and pings
    assert all("timeout" not in request for request in requests)
    assert [float(step["_read_timeout"]) for step in steps] == [60.0, 60.0]
    assert {float(ping["_read_timeout"]) for ping in pings} == {KEEP_ALIVE_TIMEOUT_SECONDS}
    assert KEEP_ALIVE_TIMEOUT_SECONDS != 60
