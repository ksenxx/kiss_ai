# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: a failed Responses stream must not leak its watchdog.

Audit finding 02/C2.  ``stop_aware_events`` is a generator whose cleanup
— stopping the abort watchdog thread and releasing the HTTP response —
lives in a ``finally`` that runs only when the generator is exhausted,
closed, or garbage collected.  ``_consume_stream`` raised ``KISSError``
from *inside* its ``for event in stop_aware_events(...)`` loop on the two
most common provider failures (``response.failed`` / ``error`` and
``response.incomplete``), abandoning the generator.  The propagating
exception's traceback keeps the generator frame alive, so until the
traceback is released a daemon watchdog thread keeps polling every 0.1 s
— still armed, still holding the stream — and the connection is never
returned to httpx's pool.

No mocks: a real ``ThreadingHTTPServer`` streams genuine Responses-API
SSE events to the real OpenAI SDK, then holds the connection open with
keep-alive comments so the leak is observable both as a live thread and
as a connection the server never sees closed.
"""

from __future__ import annotations

import functools
import threading
from typing import Any

import pytest

from kiss.core.kiss_error import KISSError
from kiss.core.models.openai_compatible_model2 import OpenAICompatibleModel2
from kiss.core.models.stream_abort import StreamAbortWatchdog
from kiss.tests.core.models.openai_sse_harness import (
    Reply,
    Request,
    ScriptedOpenAIServer,
    responses_event,
)
from kiss.tests.server.pause import Pause

_MODEL = "gpt-responses-failure-under-test"
# The name OpenAICompatibleModel2 gives its stream watchdog thread.
_WATCHDOG_NAME = "openai-responses-stream-abort-watchdog"

_PREFIX = [
    responses_event(
        "response.created",
        {"response": {"id": "resp_fail", "status": "in_progress", "output": []}},
    ),
    responses_event(
        "response.output_text.delta",
        {
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "partial",
        },
    ),
]

_FAILED = responses_event(
    "response.failed",
    {
        "response": {
            "id": "resp_fail",
            "status": "failed",
            "error": {"code": "server_error", "message": "upstream exploded"},
            "output": [],
        }
    },
)

_INCOMPLETE = responses_event(
    "response.incomplete",
    {
        "response": {
            "id": "resp_fail",
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [],
        }
    },
)


class _WedgedFailurePolicy:
    """Streams a partial response, a terminal failure, then goes quiet."""

    def __init__(self, terminal: bytes) -> None:
        self.chunks = [*_PREFIX, terminal]
        self.release = threading.Event()

    def __call__(self, request: Request) -> Reply:
        """Return the scripted failing stream, holding the socket open."""
        return Reply(sse_chunks=self.chunks, hold=self.release)


def _note_started_on(
    caller: threading.Thread,
    started: list[threading.Thread],
    frame_locals: dict[str, Any],
) -> bool:
    """Note the thread of a watchdog *caller* starts and let it go on.

    A *matching* of :class:`Pause` on ``StreamAbortWatchdog.start``, bound
    with ``partial``: only this test's own stream counts, never the
    watchdog of another model streaming in the same process.
    """
    if threading.current_thread() is caller:
        started.append(frame_locals["self"]._thread)
    return False


def _make_model(base_url: str) -> OpenAICompatibleModel2:
    """Build a real streaming Responses model pointed at *base_url*.

    Args:
        base_url: The scripted server's ``/v1`` root.

    Returns:
        An initialized model whose ``token_callback`` forces streaming.
    """
    model = OpenAICompatibleModel2(
        _MODEL,
        base_url=base_url,
        api_key="test-key",
        # Far above the test's own bound: only the failure event may end
        # these calls, never the stall watchdog.
        model_config={"stream_stall_timeout": 120.0},
        token_callback=lambda _t: None,
    )
    model.initialize("Say something.")
    return model


@pytest.mark.parametrize(
    ("terminal", "message"),
    [(_FAILED, "upstream exploded"), (_INCOMPLETE, "max_output_tokens")],
    ids=["response.failed", "response.incomplete"],
)
def test_failed_stream_leaves_no_watchdog_thread(terminal: bytes, message: str) -> None:
    """A terminal failure event must not strand the watchdog or the socket.

    The assertions run while ``excinfo`` still holds the traceback —
    exactly the state the agent's retry logic is in when it catches
    the error and issues the next request.  Only the watchdog this call
    started counts: another model's may start or end at any moment.
    """
    policy = _WedgedFailurePolicy(terminal)
    started: list[threading.Thread] = []
    noting = Pause(
        StreamAbortWatchdog.start.__code__,
        functools.partial(_note_started_on, threading.current_thread(), started),
    )
    with ScriptedOpenAIServer(policy) as server:
        try:
            model = _make_model(server.base_url)

            with noting, pytest.raises(KISSError) as excinfo:
                model.generate()

            assert message in str(excinfo.value)
            assert [thread.name for thread in started] == [_WATCHDOG_NAME]
            assert not started[0].is_alive(), (
                "a stream-abort watchdog outlived the failed stream while its "
                "traceback was still referenced"
            )
            assert server.client_disconnected.wait(timeout=5.0), (
                "the failed stream was never closed, so its connection was "
                "never returned to the pool"
            )
        finally:
            policy.release.set()
