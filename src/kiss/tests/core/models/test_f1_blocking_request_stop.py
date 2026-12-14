# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A Stop pressed during a non-streamed request ends the turn at once.

Without a token callback the OpenAI-compatible transports issue one
blocking ``create`` call.  No stream watchdog can cover it (there is no
response, hence no socket, until the provider answers) and the client's
30-minute timeout is kept on purpose: a non-streamed reasoning turn
legitimately sends nothing for minutes (see
``test_non_streaming_call_keeps_the_long_client_timeout``).  So a Stop
pressed while the provider was silent used to leave the agent parked in
``recv()`` until the reply or the timeout, and the reply then came back
as a finished turn.

``_blocking_request`` now runs the call on a worker thread, watches the
stop event meanwhile and, on a Stop, shuts the pending connection down
and raises the user's ``KeyboardInterrupt`` within a poll interval.  The
server here accepts the connection and never answers the first request,
which is exactly the case nothing else bounds.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from typing import Any

import httpcore
import httpx
import openai
import pytest

from kiss.core import stop_signal
from kiss.core.kiss_error import KISSError
from kiss.core.models.openai_compatible_model import (
    _ADAPTIVE_TOOL_EFFORT_LOCK,
    OpenAICompatibleModel,
    _tool_effort_verdict,
)
from kiss.core.models.openai_compatible_model2 import OpenAICompatibleModel2
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer
from kiss.tests.server.pause import Pause, Pauses

_MODEL = "gpt-blocking-under-test"
_STOP_AFTER = 0.3
# Generous next to the 0.1 s stop poll; far below the 1800 s client timeout.
_UNWIND_WITHIN = 3.0
_WORKER_THREAD = "model-blocking-request"
_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {"name": "finish", "description": "Finish.", "parameters": {}},
    }
]


def _json_reply(path: str) -> dict[str, Any]:
    """Return a complete (non-streamed) reply body for the Chat Completions or Responses path."""
    if path == "/v1/responses":
        return {
            "id": "resp_slow",
            "object": "response",
            "status": "completed",
            "model": _MODEL,
            "output": [
                {
                    "type": "message",
                    "id": "msg_slow",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": "late but complete", "annotations": []}
                    ],
                }
            ],
            "usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
        }
    return {
        "id": "chatcmpl-slow",
        "object": "chat.completion",
        "created": 0,
        "model": _MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "late but complete"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }


class _SilentThenPromptGateway:
    """Never answer the first request (not even a status line); answer every later one at once.

    ``release`` lets the fixture free the handler thread parked on the
    first request when the test is over.
    """

    def __init__(self) -> None:
        self.release = threading.Event()
        self._first = True

    def __call__(self, request: Request) -> Reply:
        """Return the held reply for the first request, an immediate one afterwards."""
        assert not request.body.get("stream"), "the callback-less path must not stream"
        body = _json_reply(request.path)
        if self._first:
            self._first = False
            return Reply(headers_gate=self.release, json_body=body)
        return Reply(json_body=body)


class _TricklingGateway:
    """Answer every request with its headers at once and a body that never ends.

    One JSON space every 20 ms until ``release``: each read timeout is
    reset before it can fire, and no stream watchdog exists for a reply
    the SDK hands back whole.
    """

    def __init__(self) -> None:
        self.release = threading.Event()

    def __call__(self, request: Request) -> Reply:
        """Return the trickling reply."""
        assert not request.body.get("stream"), "the callback-less path must not stream"
        return Reply(json_body=_json_reply(request.path), trickle=self.release)


class _StopAsReplyLandsGateway:
    """Fire *stop* right before writing a complete reply.

    The reply then races the 0.1 s stop poll: the turn is either aborted
    just before the reply lands, or finishes the call with the Stop set
    and must bill the reply.  Both are a correct Stop.
    """

    def __init__(self, stop: threading.Event) -> None:
        self._stop = stop

    def __call__(self, request: Request) -> Reply:
        """Set the Stop and return the immediate reply."""
        self._stop.set()
        return Reply(json_body=_json_reply(request.path))


class _HeldEffortRejectionGateway:
    """Answer the first request with a 400 ``reasoning_effort`` rejection whose handling is held.

    The rejection is the one ``_create_chat_completion_adaptive`` retries
    without the effort.  Its bytes cannot be held back until after the
    Stop (the abort shuts the socket down, so a later reply never reaches
    the worker); instead the verdict-cache lock the worker takes right
    after receiving the 400 is held, which parks the worker between the
    rejection and its retry.  ``release`` lets the test choose when the
    retry may proceed.
    """

    def __init__(self) -> None:
        self.release = threading.Event()
        self._held = threading.Event()
        self._first = True

    def _hold_verdict_lock(self) -> None:
        """Own the verdict-cache lock until ``release`` fires."""
        with _ADAPTIVE_TOOL_EFFORT_LOCK:
            self._held.set()
            self.release.wait(_UNWIND_WITHIN * 3)

    def __call__(self, request: Request) -> Reply:
        """Return the 400 (once the lock is held) for the first request, a prompt reply later."""
        if self._first:
            self._first = False
            assert "reasoning_effort" in request.body, "the probe must carry the effort"
            threading.Thread(target=self._hold_verdict_lock, daemon=True).start()
            assert self._held.wait(_UNWIND_WITHIN)
            error = {
                "error": {
                    "message": "reasoning_effort is not supported with tools",
                    "type": "invalid_request_error",
                }
            }
            return Reply(status=400, json_body=error)
        return Reply(json_body=_json_reply(request.path))


class _TimedStop(threading.Event):
    """A stop event that records when it was set (``set_at``, a monotonic time)."""

    set_at: float | None = None

    def set(self) -> None:
        """Record the time, then set the event."""
        self.set_at = time.monotonic()
        super().set()


def _run_with_stop(
    call: Callable[[], Any], stop: threading.Event, stop_after: float | None
) -> tuple[BaseException | None, float]:
    """Run *call* under *stop*, fired *stop_after* seconds in if given; return (error, elapsed).

    *elapsed* runs from the Stop when *stop* is a :class:`_TimedStop`
    that fired (how long the request took to reach the server is not
    the Stop's latency), else from the start of *call*.
    """
    stop_signal.set_thread_stop_event(stop)
    started = time.monotonic()
    error: BaseException | None = None
    try:
        if stop_after is not None:
            threading.Timer(stop_after, stop.set).start()
        call()
    except BaseException as caught:  # noqa: BLE001 - the error is the result
        error = caught
    finally:
        stop_signal.set_thread_stop_event(None)
    if isinstance(stop, _TimedStop) and stop.set_at is not None:
        started = stop.set_at
    return error, time.monotonic() - started


def _worker_threads() -> list[threading.Thread]:
    """Return the live worker threads carrying a blocking model request."""
    return [t for t in threading.enumerate() if t.name == _WORKER_THREAD]


def _stop_when(condition: Callable[[], bool]) -> threading.Event:
    """Return a stop event that a thread sets as soon as *condition* holds.

    The pending-request tests stop once the server holds the request, not
    after a fixed delay: on a loaded machine the worker may still be
    connecting by then, which is the case of
    ``test_a_stop_while_the_connection_is_set_up_never_sends_the_request``.
    """
    stop = _TimedStop()
    threading.Thread(target=_set_when, args=(condition, stop), daemon=True).start()
    return stop


def _set_when(condition: Callable[[], bool], event: threading.Event) -> None:
    """Set *event* once *condition* holds, polling every 10 ms for at most 10 s."""
    deadline = time.monotonic() + 10
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    event.set()


def _on_the_worker(_frame_locals: dict[str, Any]) -> bool:
    """Whether the thread entering a :class:`Pause` hook is the request's worker."""
    return threading.current_thread().name == _WORKER_THREAD


def _first_entry(_frame_locals: dict[str, Any]) -> bool:
    """A :class:`Pause` matcher: hold the first thread that enters the hooked function."""
    return True


class _WorkerEntry:
    """A :class:`Pause` matcher that never pauses: ``entered`` is set once the worker enters."""

    def __init__(self) -> None:
        self.entered = threading.Event()

    def __call__(self, frame_locals: dict[str, Any]) -> bool:
        """Note the request's worker entering the hooked code, and let it go on."""
        if _on_the_worker(frame_locals):
            self.entered.set()
        return False


def _assert_unwound_promptly(server: Any, error: BaseException | None, elapsed: float) -> None:
    """The pending request was torn down as the user's Stop, within seconds, and not retried."""
    assert isinstance(error, KeyboardInterrupt), f"the stopped turn returned {error!r}"
    assert elapsed < _UNWIND_WITHIN, f"Stop took {elapsed:.2f}s to unwind the pending request"
    deadline = time.monotonic() + _UNWIND_WITHIN
    while _worker_threads() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _worker_threads(), "the aborted request is still blocked on its worker thread"
    assert len(server.requests) == 1, "the SDK retried the request the user stopped"


@pytest.fixture
def silent_server() -> Any:
    """A scripted server that never answers its first request and answers the rest at once."""
    gateway = _SilentThenPromptGateway()
    with ScriptedOpenAIServer(gateway) as scripted:
        yield scripted
    gateway.release.set()


def test_chat_completions_text_turn_unwinds_while_the_request_is_pending(
    silent_server: Any,
) -> None:
    """``_stream_text`` without a callback: the Stop interrupts the silent request."""
    model = OpenAICompatibleModel(_MODEL, base_url=silent_server.base_url, api_key="k")
    model.initialize("Say something.")
    error, elapsed = _run_with_stop(
        model.generate, _stop_when(lambda: bool(silent_server.requests)), None
    )
    _assert_unwound_promptly(silent_server, error, elapsed)
    assert model.take_partial_usage_response() is None, "nothing arrived, nothing to bill"
    # The transport is still usable: the next turn gets a fresh connection.
    assert model.generate()[0] == "late but complete"
    assert len(silent_server.requests) == 2


def test_chat_completions_tools_turn_unwinds_while_the_request_is_pending(
    silent_server: Any,
) -> None:
    """The adaptive tools path without a callback is interrupted the same way."""
    model = OpenAICompatibleModel(_MODEL, base_url=silent_server.base_url, api_key="k")
    model.initialize("Use the finish tool.")
    error, elapsed = _run_with_stop(
        lambda: model.generate_and_process_with_tools({}, tools_schema=_TOOLS_SCHEMA),
        _stop_when(lambda: bool(silent_server.requests)),
        None,
    )
    _assert_unwound_promptly(silent_server, error, elapsed)


def test_responses_turn_unwinds_while_the_request_is_pending(silent_server: Any) -> None:
    """v2's ``_request_response`` without a callback is interrupted the same way."""
    model = OpenAICompatibleModel2(_MODEL, base_url=silent_server.base_url, api_key="k")
    model.initialize("Say something.")
    error, elapsed = _run_with_stop(
        model.generate, _stop_when(lambda: bool(silent_server.requests)), None
    )
    _assert_unwound_promptly(silent_server, error, elapsed)
    assert model.generate()[0] == "late but complete"
    assert len(silent_server.requests) == 2


def test_a_stop_while_the_connection_is_set_up_never_sends_the_request(
    silent_server: Any,
) -> None:
    """A Stop that lands before the request's connection is up: the request never goes out.

    The request's TCP connect is held at its entry (as a slow address
    lookup or handshake holds it; the pool's abortable backend runs it
    on a thread of its own) until the Stop has unwound the turn and
    aborted the client.  The connection it then opens was not in the
    pool the abort walked; the backend closes it with nothing written
    on it, so the provider never sees (nor bills) the stopped request
    and the worker ends at once instead of waiting on the provider until
    the client timeout.
    """
    model = OpenAICompatibleModel2(_MODEL, base_url=silent_server.base_url, api_key="k")
    model.initialize("Say something.")
    with Pause(httpcore.SyncBackend.connect_tcp.__code__, _first_entry) as connecting:
        error, _elapsed = _run_with_stop(
            model.generate, _stop_when(connecting.paused.is_set), None
        )
    assert isinstance(error, KeyboardInterrupt), f"the stopped turn returned {error!r}"
    deadline = time.monotonic() + _UNWIND_WITHIN
    while _worker_threads() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _worker_threads(), "the stopped request's worker still waits on the provider"
    assert silent_server.requests == [], "the stopped request reached the provider"


def _ignore_token(_token: str) -> None:
    """A token callback: having one makes the turn a streamed one."""


@pytest.mark.parametrize("streamed", [False, True], ids=["blocking", "streamed"])
@pytest.mark.parametrize("transport", [OpenAICompatibleModel, OpenAICompatibleModel2])
def test_a_turn_stopped_before_its_request_is_dispatched_sends_nothing(
    transport: type[OpenAICompatibleModel] | type[OpenAICompatibleModel2], streamed: bool
) -> None:
    """A Stop that landed while the request was being built: nothing is sent, so nothing billed.

    The agent looks at the Stop before it calls the model, not after the
    conversation was normalized and the request built; the transport
    used to dispatch the request first and look at the Stop afterwards,
    so the provider got (and billed) a request of a stopped turn.
    """
    stop = threading.Event()
    stop.set()
    with ScriptedOpenAIServer(lambda request: Reply(json_body=_json_reply(request.path))) as server:
        model = transport(
            _MODEL,
            base_url=server.base_url,
            api_key="k",
            token_callback=_ignore_token if streamed else None,
        )
        model.initialize("Say something.")
        error, _elapsed = _run_with_stop(model.generate, stop, None)
    assert isinstance(error, KeyboardInterrupt), f"the stopped turn returned {error!r}"
    assert server.requests == [], "the stopped turn's request was sent"
    assert model.take_partial_usage_response() is None, "nothing was sent, nothing to bill"


def test_a_stop_landing_with_the_reply_is_still_a_stop() -> None:
    """A Stop set as the reply is written never comes back as a finished turn.

    When the reply wins the race with the stop poll it was billed, so it
    must be kept for the usage drain.
    """
    stop = threading.Event()
    with ScriptedOpenAIServer(_StopAsReplyLandsGateway(stop)) as server:
        model = OpenAICompatibleModel(_MODEL, base_url=server.base_url, api_key="k")
        model.initialize("Say something.")
        error, _elapsed = _run_with_stop(model.generate, stop, None)
        assert isinstance(error, KeyboardInterrupt), f"the stopped turn returned {error!r}"
        assert len(server.requests) == 1
        billed = model.take_partial_usage_response()
        if billed is not None:
            assert model.extract_input_output_token_counts_from_response(billed)[0] == 5


def test_a_reply_landing_as_the_stop_wakes_the_waiter_is_billed() -> None:
    """The reply written the instant the Stop fires is recorded for the usage drain.

    The server sets the Stop and writes the reply right after it, so the
    worker stores the reply while the waiting thread is waking up.  The
    turn is still a Stop, but the provider billed the reply, so it must
    come back from ``take_partial_usage_response`` instead of being
    dropped by a waiter that never looked at the finished worker.
    """
    stop = threading.Event()
    with ScriptedOpenAIServer(_StopAsReplyLandsGateway(stop)) as server:
        model = OpenAICompatibleModel(_MODEL, base_url=server.base_url, api_key="k")
        model.initialize("Say something.")
        error, _elapsed = _run_with_stop(model.generate, stop, None)
        assert isinstance(error, KeyboardInterrupt), f"the stopped turn returned {error!r}"
        assert len(server.requests) == 1
        assert not _worker_threads(), "the worker that stored the reply is still around"
        billed = model.take_partial_usage_response()
        assert billed is not None, "the reply that landed with the Stop was billed but lost"
        assert model.extract_input_output_token_counts_from_response(billed)[0] == 5


def test_an_abandoned_adaptive_probe_never_retries_through_the_next_turns_client() -> None:
    """A stopped tools turn whose 400 is handled later does not re-send itself.

    The adaptive tools path probes with ``reasoning_effort`` attached and
    retries once without it when the endpoint answers 400.  Here the
    worker is parked on the 400 until after the Stop unwound the turn and
    the next turn built a fresh client: the abandoned worker must not run
    its retry through that client, so the server sees the probe, the
    next turn and nothing else.  The Stop lands once the worker holds
    the 400 (it builds the SDK's status error), not merely once the
    server got the probe: a Stop before the 400 arrives would skip the
    rejection path this test is about.
    """
    gateway = _HeldEffortRejectionGateway()
    with ScriptedOpenAIServer(gateway) as server:
        model = OpenAICompatibleModel(
            _MODEL,
            base_url=server.base_url,
            api_key="k",
            model_config={"reasoning_effort": "high"},
        )
        model.initialize("Use the finish tool.")
        rejected = _WorkerEntry()
        with Pause(openai.APIStatusError.__init__.__code__, rejected):
            error, elapsed = _run_with_stop(
                lambda: model.generate_and_process_with_tools({}, tools_schema=_TOOLS_SCHEMA),
                _stop_when(rejected.entered.is_set),
                None,
            )
        assert rejected.entered.is_set(), "the worker never got the 400"
        assert isinstance(error, KeyboardInterrupt), f"the stopped turn returned {error!r}"
        assert elapsed < _UNWIND_WITHIN
        assert len(server.requests) == 1
        # The next turn rebuilds the client and completes normally.
        assert model.generate()[0] == "late but complete"
        assert len(server.requests) == 2
        # Now the stopped turn's worker gets to act on its 400.
        gateway.release.set()
        deadline = time.monotonic() + _UNWIND_WITHIN
        while _worker_threads() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _worker_threads(), "the abandoned probe is still running"
        assert len(server.requests) == 2, "the stopped turn retried through the next turn's client"
        assert all("reasoning_effort" in r.body for r in server.requests if r.body.get("tools")), (
            "a retry without the effort was sent"
        )


def test_an_abandoned_probe_records_its_verdict_under_its_own_endpoint() -> None:
    """A stopped probe's 400 is a verdict on the endpoint it was sent to, not the next one.

    The worker is parked on the old endpoint's 400 until the Stop unwound
    the turn and the model was moved to a new endpoint (what a model
    switch does before the next turn).  The verdict the worker then
    records must be the old endpoint's: the new endpoint, never probed,
    must get its first tools turn with the effort attached.
    """
    rejection = {"error": {"message": "reasoning_effort is not supported with tools"}}
    with (
        ScriptedOpenAIServer(lambda request: Reply(status=400, json_body=rejection)) as old,
        ScriptedOpenAIServer(lambda request: Reply(json_body=_json_reply(request.path))) as new,
    ):
        model = OpenAICompatibleModel(
            _MODEL,
            base_url=old.base_url,
            api_key="k",
            model_config={"reasoning_effort": "high"},
        )
        model.initialize("Use the finish tool.")
        # The worker is held as it builds the 400's error, before the
        # adaptive wrapper acts on it.
        with Pause(openai.APIStatusError.__init__.__code__, _on_the_worker) as held:
            error, _elapsed = _run_with_stop(
                lambda: model.generate_and_process_with_tools({}, tools_schema=_TOOLS_SCHEMA),
                _stop_when(held.paused.is_set),
                None,
            )
            assert isinstance(error, KeyboardInterrupt), f"the stopped turn returned {error!r}"
            model.base_url = new.base_url
        deadline = time.monotonic() + _UNWIND_WITHIN
        while _worker_threads() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _worker_threads(), "the abandoned probe is still running"
        assert _tool_effort_verdict((old.base_url, model._api_model_name)) is False
        assert _tool_effort_verdict((new.base_url, model._api_model_name)) is None
        model.generate_and_process_with_tools({}, tools_schema=_TOOLS_SCHEMA)
        assert len(new.requests) == 1
        assert new.requests[0].body.get("reasoning_effort") == "high", (
            "the new endpoint inherited the old endpoint's rejection"
        )


def test_a_turn_nobody_can_stop_still_completes() -> None:
    """Control: outside a stoppable task (no stop event) the call runs inline and returns."""
    with ScriptedOpenAIServer(_StopAsReplyLandsGateway(threading.Event())) as server:
        model = OpenAICompatibleModel(_MODEL, base_url=server.base_url, api_key="k")
        model.initialize("Say something.")
        assert model.generate()[0] == "late but complete"
        assert model.take_partial_usage_response() is None
        assert not _worker_threads()


def test_a_turn_nobody_stopped_still_completes() -> None:
    """Control: with a stop event nobody fires, the worker-thread call returns the reply."""
    with ScriptedOpenAIServer(_StopAsReplyLandsGateway(threading.Event())) as server:
        model = OpenAICompatibleModel(_MODEL, base_url=server.base_url, api_key="k")
        model.initialize("Say something.")
        error, _elapsed = _run_with_stop(model.generate, threading.Event(), None)
        assert error is None, f"the unstopped turn failed: {error!r}"
        assert model.conversation[-1]["content"] == "late but complete"
        assert model.take_partial_usage_response() is None


@pytest.mark.parametrize(
    ("send_once", "timeout", "cut_by"),
    [(False, 0.3, _UNWIND_WITHIN), (True, 1.0, 2.5)],
    ids=["retried", "sent-once"],
)
def test_a_trickling_reply_is_cut_at_the_request_deadline(
    send_once: bool, timeout: float, cut_by: float
) -> None:
    """A peer sending a byte before every read timeout is cut at the whole-request deadline.

    The per-request ``timeout`` bounds the silence between two reads
    only, so a trickling body resets it for ever (audit 2026-11-07,
    A05-2 / L4-F3): the request is cut from outside the SDK call, in a
    task nobody stops and outside any task alike, as a retryable stall;
    the cut reaches the peer, so no reader or socket outlives the call,
    and the next turn gets a fresh connection.

    The deadline is the read timeout over the attempts the SDK makes:
    two and the backoff between them (1.1 s here), but one for a request
    sent once (``Model.send_once``), which is cut at its 1.0 s and not
    at the 2.5 s a retry that is never made would add up to.
    """
    gateway = _TricklingGateway()
    with ScriptedOpenAIServer(gateway) as server:
        model = OpenAICompatibleModel(
            _MODEL, base_url=server.base_url, api_key="k", model_config={"timeout": timeout}
        )
        model.send_once = send_once
        model.initialize("Say something.")
        for stop in (threading.Event(), None):
            server.client_disconnected.clear()
            started = time.monotonic()
            if stop is None:
                try:
                    model.generate()
                    error: BaseException | None = None
                except BaseException as caught:  # noqa: BLE001 - the error is the result
                    error = caught
            else:
                error, _ = _run_with_stop(model.generate, stop, None)
            elapsed = time.monotonic() - started
            assert isinstance(error, TimeoutError) and "exceeded" in str(error), repr(error)
            assert timeout <= elapsed < cut_by, f"the trickling request ran {elapsed:.2f}s"
            assert server.client_disconnected.wait(_UNWIND_WITHIN), "the cut request kept reading"
            deadline = time.monotonic() + _UNWIND_WITHIN
            while _worker_threads() and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not _worker_threads(), "the cut request is still blocked on its worker thread"
            assert model.take_partial_usage_response() is None, "nothing arrived, nothing to bill"
        assert len(server.requests) == 2, "the SDK retried the cut request"
    gateway.release.set()


@pytest.mark.parametrize("read", [math.nan, math.inf, 1e308], ids=["nan", "infinity", "overflow"])
@pytest.mark.parametrize("streamed", [False, True], ids=["blocking", "streamed"])
def test_a_timeout_that_gives_no_finite_deadline_is_refused(streamed: bool, read: float) -> None:
    """A read timeout that is not a finite number of seconds is an error, not an endless request.

    No clock ever reaches a ``nan`` or infinite deadline (a huge timeout
    overflows to one over the SDK's attempts), neither the whole
    request's nor the read's own: a silent peer held such a turn for
    good.  It is refused before anything is sent.
    """
    with ScriptedOpenAIServer(lambda request: Reply(json_body=_json_reply(request.path))) as server:
        model = OpenAICompatibleModel(
            _MODEL,
            base_url=server.base_url,
            api_key="k",
            model_config={
                "timeout": httpx.Timeout(2.0, read=read),
                "stream_stall_timeout": read,
            },
            token_callback=_ignore_token if streamed else None,
        )
        model.initialize("Say something.")
        with pytest.raises(KISSError, match="finite"):
            model.generate()
    assert server.requests == [], "the request without a deadline was sent"
    assert not _worker_threads()


class _ReplyStoredInTheStopCheck:
    """A :class:`Pause` matcher that never pauses: it lets the worker *held* store its reply.

    The turn's own thread enters ``stop_signal.stop_requested`` between
    ``_blocking_request``'s look for a billed reply and its decision on
    what to return: the held worker is released there, and has stored
    its reply and ended before the check returns (``stored``).
    """

    def __init__(self, held: Pause) -> None:
        self._held = held
        self._caller = threading.current_thread()
        self.stored = False

    def __call__(self, _frame_locals: dict[str, Any]) -> bool:
        """Release the held worker and wait for it to end; never pause the caller."""
        if threading.current_thread() is self._caller and self._held.paused.is_set():
            self._held.release()
            deadline = time.monotonic() + _UNWIND_WITHIN
            while _worker_threads() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.stored = not _worker_threads()
        return False


def test_a_reply_stored_after_the_request_was_given_up_is_not_handed_out_unbilled() -> None:
    """A reply the worker stores after the deadline's look at the outcome is not consumed.

    The worker has the whole reply in hand (no choices, with usage: one
    the turn rejects) but is held before it stores it, past the
    deadline, the abort and its bounded join; it stores the reply while
    the caller is between recording a billed reply and deciding what to
    return.  The request was given up, so the turn ends as the stall: it
    used to take the reply after all, reject it, and leave no usage for
    the drain.
    """
    body = {**_json_reply("/v1/chat/completions"), "choices": []}
    with ScriptedOpenAIServer(lambda request: Reply(json_body=body)) as server:
        model = OpenAICompatibleModel(
            _MODEL, base_url=server.base_url, api_key="k", model_config={"timeout": 0.3}
        )
        model.initialize("Say something.")
        held = Pause(openai.OpenAI._process_response.__code__, _on_the_worker)
        check = _ReplyStoredInTheStopCheck(held)
        with Pauses(held, Pause(stop_signal.stop_requested.__code__, check)):
            with pytest.raises(TimeoutError, match="exceeded"):
                model.generate()
        assert check.stored, "the reply was not stored inside the caller's stop check"
        assert len(server.requests) == 1


def test_a_reply_landing_as_the_abort_runs_is_billed() -> None:
    """A reply that lands between the liveness check and the abort is kept for the bill.

    The Stop poll found the worker alive and tore the client down; the
    worker, which had the whole reply in hand, stores it a moment later.
    The provider billed that reply, so it must come back from
    ``take_partial_usage_response`` rather than be dropped because the
    waiter only looked at the outcome when the worker had already exited.
    """
    model = OpenAICompatibleModel(_MODEL, base_url="http://127.0.0.1:9", api_key="k")
    aborted = threading.Event()
    original_abort = model._abort_pending_request

    def abort_then_let_the_reply_land() -> None:
        original_abort()
        aborted.set()

    reply = object()

    def create(**_kwargs: Any) -> Any:
        assert aborted.wait(_UNWIND_WITHIN), "the Stop never aborted the pending request"
        return reply

    model._abort_pending_request = abort_then_let_the_reply_land  # type: ignore[method-assign]
    error, elapsed = _run_with_stop(
        lambda: model._blocking_request(create, {}), threading.Event(), _STOP_AFTER
    )
    assert isinstance(error, KeyboardInterrupt), f"the stopped turn returned {error!r}"
    assert elapsed < _UNWIND_WITHIN
    assert model.take_partial_usage_response() is reply, (
        "the reply that landed as the abort ran was billed but lost"
    )


def test_a_stopped_delegated_responses_turn_leaves_a_usable_client(silent_server: Any) -> None:
    """Stopping a tools turn delegated to the Responses API does not poison the next turn.

    The delegate sends through this model's own SDK client.  The abort
    closes that shared client and drops the delegate's reference; the
    parent must drop its reference too, or ``_reuse_client`` keeps the
    closed pool (its inputs did not change) and the next turn fails with
    ``APIConnectionError`` before any request reaches the server.
    """
    model = OpenAICompatibleModel(
        _MODEL,
        base_url=silent_server.base_url,
        api_key="k",
        model_config={"use_responses_api": True, "reasoning_effort": "high"},
    )
    model.initialize("Use the finish tool.")
    error, elapsed = _run_with_stop(
        lambda: model.generate_and_process_with_tools({}, tools_schema=_TOOLS_SCHEMA),
        _stop_when(lambda: bool(silent_server.requests)),
        None,
    )
    _assert_unwound_promptly(silent_server, error, elapsed)
    assert silent_server.requests[0].path == "/v1/responses", "the turn was not delegated"
    assert model.client is None, "the parent kept the shared client the abort closed"
    # The next delegated turn rebuilds the shared client and completes.
    _calls, content, _response = model.generate_and_process_with_tools(
        {}, tools_schema=_TOOLS_SCHEMA
    )
    assert content == "late but complete"
    assert len(silent_server.requests) == 2


def test_a_delegated_reply_kept_at_the_deadline_leaves_a_usable_client() -> None:
    """A delegated turn that keeps the reply its deadline's abort raced with leaves the next usable.

    The deadline found the worker alive; the worker, which had the whole
    reply in hand, stored it as the abort tore the shared client down, so
    the turn returns that reply (it was billed) instead of raising.  The
    delegate dropped its reference to the closed client on that normal
    return too, and the parent must follow, or every later turn fails
    with ``APIConnectionError``.
    """
    gateway = _TricklingGateway()
    gateway.release.set()  # the first turn, which creates the delegate, is answered at once
    with ScriptedOpenAIServer(gateway) as server:
        model = OpenAICompatibleModel(
            _MODEL,
            base_url=server.base_url,
            api_key="k",
            model_config={"use_responses_api": True, "reasoning_effort": "high", "timeout": 0.3},
        )
        model.initialize("Use the finish tool.")
        model.generate_and_process_with_tools({}, tools_schema=_TOOLS_SCHEMA)
        delegate = model._responses_delegate
        assert delegate is not None, "the turn was not delegated"
        abort = delegate._abort_pending_request

        def land_the_reply_then_abort() -> None:
            gateway.release.set()
            deadline = time.monotonic() + _UNWIND_WITHIN
            while _worker_threads() and time.monotonic() < deadline:
                time.sleep(0.01)
            abort()

        delegate._abort_pending_request = land_the_reply_then_abort  # type: ignore[method-assign]
        gateway.release.clear()
        _calls, content, _response = model.generate_and_process_with_tools(
            {}, tools_schema=_TOOLS_SCHEMA
        )
        assert content == "late but complete", "the reply that landed as the abort ran was dropped"
        assert model.client is None, "the parent kept the shared client the abort closed"
        _calls, content, _response = model.generate_and_process_with_tools(
            {}, tools_schema=_TOOLS_SCHEMA
        )
        assert content == "late but complete"
        assert len(server.requests) == 3


def test_a_reply_stored_before_a_forced_interrupt_is_billed() -> None:
    """A ``KeyboardInterrupt`` raised into the waiting thread keeps the stored reply.

    The runner's forced stop raises ``KeyboardInterrupt`` asynchronously
    in the task thread when the cooperative stop event is not honoured
    in time.  Here it lands in the waiter's poll right after the worker
    stored the reply: the turn unwinds as a Stop, and the reply, billed
    by the provider, is kept for the usage drain.
    """
    reply = object()
    waiting = threading.Event()

    class _InterruptedPoll(threading.Event):
        def is_set(self) -> bool:
            if not _worker_threads():  # the look before the request is dispatched
                return False
            # Let the worker finish (it stores the reply and exits), then
            # interrupt the waiter in its poll.
            waiting.set()
            deadline = time.monotonic() + _UNWIND_WITHIN
            while _worker_threads() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not _worker_threads(), "the worker never stored its reply"
            raise KeyboardInterrupt

    def create(**_kwargs: Any) -> Any:
        assert waiting.wait(_UNWIND_WITHIN), "the waiter never polled the stop event"
        return reply

    model = OpenAICompatibleModel(_MODEL, base_url="http://127.0.0.1:9", api_key="k")
    stop_signal.set_thread_stop_event(_InterruptedPoll())
    try:
        with pytest.raises(KeyboardInterrupt):
            model._blocking_request(create, {})
    finally:
        stop_signal.set_thread_stop_event(None)
    deadline = time.monotonic() + _UNWIND_WITHIN
    while _worker_threads() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert model.take_partial_usage_response() is reply, (
        "the reply stored before the forced interrupt was billed but lost"
    )
