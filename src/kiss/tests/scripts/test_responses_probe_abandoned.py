# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""An abandoned capability check sends the vendor no further Responses request.

``test_model_capabilities`` sets an event once it has stopped waiting for a model's probes
(``_CAPABILITY_DEADLINE_SECONDS``).  The thread that runs them looked at the event between its
stages only: the Responses probe it was inside went on to its tool round trip, to that round
trip's next turn and to its retries, each a request the vendor charges for and whose answer
nobody reads.  Review P187-11.
"""

from __future__ import annotations

import functools
import threading
from typing import Any

import pytest

import kiss.scripts.update_models as mod
import kiss.scripts.update_responses_api_support as scan
from kiss.tests.core.models import openai_sse_harness as sse
from kiss.tests.scripts.test_update_models_responses_api import (
    _answer_probe,
    _gateway_error,
    _use_local_openai,
)
from kiss.tests.server.pause import Pause, noted


def _responses_requests(
    monkeypatch: pytest.MonkeyPatch,
    abandoned_at: int,
    failing: int,
    abandoned: threading.Event | None = None,
) -> int:
    """Run the capability probes of ``gpt-8`` until they are abandoned.

    The ``/v1/responses`` request number *abandoned_at* sets the check's event while it is under
    way (0: none does), and number *failing* ends in a 503 inside its stream, which the probe
    retries (0: none does).  *abandoned* is the check's event, for a caller that sets it.

    Returns:
        How many ``/v1/responses`` requests the probes sent.
    """
    abandoned = abandoned or threading.Event()
    sent = 0

    def answer(request: sse.Request) -> sse.Reply:
        nonlocal sent
        if not request.path.endswith("/responses"):
            return _answer_probe(request)
        sent += 1
        if sent == abandoned_at:
            abandoned.set()
        return _gateway_error("error", 503) if sent == failing else _answer_probe(request)

    with sse.ScriptedOpenAIServer(answer) as server:
        _use_local_openai(monkeypatch, server.base_url.removesuffix("/v1"))
        with pytest.raises(TimeoutError, match="abandoned"):
            mod._probe_capabilities("gpt-8", False, abandoned)
    return sent


@pytest.mark.parametrize(
    ("abandoned_at", "failing"),
    [
        pytest.param(1, 0, id="generation-answered"),  # the tool round trip was sent: 3 requests
        pytest.param(2, 0, id="tool-call-answered"),  # the tool results were sent: 3 requests
        pytest.param(1, 1, id="generation-failed"),  # it was retried, and the round trip sent: 4
    ],
)
def test_an_abandoned_responses_probe_sends_no_further_request(
    monkeypatch: pytest.MonkeyPatch, abandoned_at: int, failing: int
) -> None:
    """The request under way when the check is abandoned is the Responses probe's last one."""
    assert _responses_requests(monkeypatch, abandoned_at, failing) == abandoned_at


def test_a_responses_probe_abandoned_while_it_builds_its_adapter_sends_no_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The check is abandoned while the probe builds the adapter of its first attempt: the
    event is looked at once the adapter is ready, and the request is not sent (it was)."""
    abandoned = threading.Event()
    with Pause(scan._build_v2_model.__code__, functools.partial(noted, abandoned)):
        assert _responses_requests(monkeypatch, 0, 0, abandoned) == 0


def _abandon_at_the_retry_wait(frame_locals: dict[str, Any]) -> bool:
    """Set the check's event as the probe starts to wait before its first retry.

    A *matching* of :class:`Pause` on ``_pause``, which holds no thread.
    """
    if frame_locals["seconds"] == scan._RETRY_DELAYS_SECONDS[0]:
        frame_locals["abandoned"].set()
    return False


def test_a_responses_probe_abandoned_while_it_waits_to_retry_sends_no_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first request fails in a way that is retried, and the check is abandoned during the
    wait before the retry: the wait ends at once and the retry is not sent (the probe slept the
    whole delay, then sent it)."""
    with Pause(mod._pause.__code__, _abandon_at_the_retry_wait):
        assert _responses_requests(monkeypatch, abandoned_at=0, failing=1) == 1
