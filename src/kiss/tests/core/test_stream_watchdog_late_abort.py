# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: ``watchdog.stop()`` must guarantee no later abort.

Audit finding 01/F9.  ``StreamAbortWatchdog.stop()`` only set an
``Event``; it never joined the thread, and ``_watch`` re-checked the stop
condition *after* returning from ``self._done.wait(poll)``.  A watchdog
descheduled just before that check therefore woke up after the caller had
already finished with the stream — by which point the SDK has released
the response and httpx has returned the keep-alive socket to its pool —
and called ``sock.shutdown(SHUT_RDWR)`` on it anyway, concurrently with
the caller's own teardown.  The next request that picked that socket out
of the pool failed with a transport error.

Reproducing that window with sleeps would be flaky, so it is forced
exactly: the stop event handed to the watchdog is a **real**
``threading.Event`` whose ``is_set()`` additionally rendezvouses with the
test, parking the watchdog thread precisely inside the check.  The
server, in turn, withholds the rest of the stream until the watchdog is
parked, and the test lets the watchdog go on only once the calling thread
is inside ``watchdog.stop()``, so the ordering is deterministic on every
run.  Everything else is real — real SDK, real sockets, real SSE, real
threads.
"""

from __future__ import annotations

import functools
import sys
import threading
import time
from collections.abc import Generator

import pytest

from kiss.core import stop_signal
from kiss.core.models.openai_compatible_model import OpenAICompatibleModel
from kiss.core.models.stream_abort import StreamAbortWatchdog
from kiss.tests.core.models.openai_sse_harness import ScriptedOpenAIServer
from kiss.tests.core.models.test_stream_watchdog_late_abort import (
    _MODEL,
    _content_chunk,
    _GatedStreamPolicy,
)
from kiss.tests.core.test_openai_responses_stream_cleanup import _note_started_on
from kiss.tests.server.pause import Pause

_WATCHDOG_MARKER = "abort-watchdog"


_DEADLINE = 30.0


class RendezvousStopEvent(threading.Event):
    """A real stop event that parks the watchdog inside its stop check.

    ``is_set()`` is what ``StreamAbortWatchdog._watch`` calls right after
    waking from its poll — the exact point the audit describes the
    watchdog being descheduled at.  The first observation of a set event
    by a watchdog thread records that thread in :attr:`parked`, announces
    itself on :attr:`reached` and then blocks on :attr:`proceed`, which
    hands the test control of the interleaving without changing what the
    event *means* to any reader.  :attr:`caller_stopping` is set only when
    the releaser saw the caller inside ``watchdog.stop()`` while the
    watchdog was still parked, and :attr:`released_in_time` records
    whether the parked watchdog was let go before its own timeout: an
    emergency release (a timeout or the fixture's teardown) sets neither.
    """

    def __init__(self) -> None:
        """Create the event together with its rendezvous flags."""
        super().__init__()
        self.reached = threading.Event()
        self.proceed = threading.Event()
        self.caller_stopping = threading.Event()
        self.parked: threading.Thread | None = None
        self.released_in_time = False

    def is_set(self) -> bool:
        """Return the real flag, parking the first watchdog that sees it set.

        Returns:
            Whether a stop has been requested.
        """
        value = super().is_set()
        thread = threading.current_thread()
        if value and self.parked is None and _WATCHDOG_MARKER in thread.name:
            self.parked = thread
            self.reached.set()
            self.released_in_time = self.proceed.wait(timeout=_DEADLINE)
        return value

    def assert_ordered_rendezvous(self) -> None:
        """Assert the watchdog parked, the caller then entered ``stop()``, and it was let go."""
        assert self.parked is not None, "the watchdog never reached its stop check"
        assert self.caller_stopping.is_set(), (
            "the caller was never seen inside watchdog.stop() while the watchdog was parked"
        )
        assert self.released_in_time, "the parked watchdog was released by its own timeout"


class _PressStop:
    """Presses Stop when a streamed token arrives.

    ``token_callback`` is the hook production code already invokes for
    every delta, so the stop lands at a real, deterministic point in the
    stream rather than after an arbitrary sleep.
    """

    def __init__(self, event: RendezvousStopEvent) -> None:
        """Remember the event to set.

        Args:
            event: The stop event bound to the calling thread.
        """
        self.event = event

    def __call__(self, _token: str) -> None:
        """Request a stop."""
        self.event.set()


def _in_watchdog_stop(thread_id: int) -> bool:
    """Return whether the thread *thread_id* is executing ``StreamAbortWatchdog.stop``.

    Args:
        thread_id: The ``ident`` of the thread to inspect.
    """
    frame = sys._current_frames().get(thread_id)
    while frame is not None:
        if frame.f_code is StreamAbortWatchdog.stop.__code__:
            return True
        frame = frame.f_back
    return False


def _release_once_caller_stops(event: RendezvousStopEvent, caller: int) -> None:
    """Let the parked watchdog go on once *caller* is inside ``watchdog.stop()``.

    A ``stop()`` that neither serialises with the abort decision nor joins
    the thread returns before this ever sees it, so the caller unwinds
    while the watchdog is still parked; the test's fixture then releases
    the watchdog on teardown.  Only a sighting of the caller in ``stop()``
    sets ``caller_stopping``; a timeout releases the watchdog without it.

    Args:
        event: The stop event the watchdog parks in.
        caller: The ``ident`` of the thread running the request.
    """
    if event.reached.wait(timeout=_DEADLINE):
        deadline = time.monotonic() + _DEADLINE
        while not event.proceed.is_set() and time.monotonic() < deadline:
            if _in_watchdog_stop(caller):
                event.caller_stopping.set()
                break
            time.sleep(0.005)
    event.proceed.set()


@pytest.fixture
def rendezvous() -> Generator[RendezvousStopEvent]:
    """A stop event bound to this thread, with its releaser running.

    Teardown releases a still-parked watchdog and joins the releaser.
    """
    event = RendezvousStopEvent()
    stop_signal.set_thread_stop_event(event)
    releaser = threading.Thread(
        target=_release_once_caller_stops,
        args=(event, threading.get_ident()),
        daemon=True,
    )
    releaser.start()
    try:
        yield event
    finally:
        event.proceed.set()
        releaser.join(timeout=_DEADLINE)
        stop_signal.set_thread_stop_event(None)


def _stopped_request(
    server: ScriptedOpenAIServer, event: RendezvousStopEvent
) -> OpenAICompatibleModel:
    """Run one streamed request that the user stops on its first token.

    Args:
        server: The scripted endpoint serving a :class:`_GatedStreamPolicy`.
        event: The calling thread's stop event.

    Returns:
        The model, for a follow-up request.
    """
    model = OpenAICompatibleModel(
        _MODEL,
        base_url=server.base_url,
        api_key="test-key",
        model_config={"stream_stall_timeout": 120.0},
        token_callback=_PressStop(event),
    )
    model.initialize("Say something.")
    with pytest.raises(KeyboardInterrupt):
        model.generate()
    return model


class TestWatchdogStopIsFinal:
    """``stop()`` must not leave an armed watchdog behind."""

    def test_no_watchdog_survives_the_call(self, rendezvous: RendezvousStopEvent) -> None:
        """The watchdog parked in its stop check must be gone when the call unwinds."""
        with ScriptedOpenAIServer(_GatedStreamPolicy(rendezvous.reached)) as server:
            _stopped_request(server, rendezvous)

            rendezvous.assert_ordered_rendezvous()
            assert rendezvous.parked is not None
            assert not rendezvous.parked.is_alive(), (
                "the watchdog outlived stop(): it is still parked in its "
                "stop check and can still shut down a pooled socket"
            )

    def test_follow_up_request_after_a_stopped_request(
        self, rendezvous: RendezvousStopEvent
    ) -> None:
        """The next request on the same model succeeds after a stopped one.

        A follow-up test only: the abort shuts the stopped stream's socket
        down, so the follow-up opens a new connection.  This pins that the
        abort stays confined to the stopped request and that the request
        is sent exactly once; reuse of a pooled socket is the next test's.
        """
        with ScriptedOpenAIServer(_GatedStreamPolicy(rendezvous.reached)) as server:
            model = _stopped_request(server, rendezvous)
            rendezvous.assert_ordered_rendezvous()

            rendezvous.clear()
            stop_signal.set_thread_stop_event(None)
            model.token_callback = None
            model.conversation = [{"role": "user", "content": "again"}]
            content, _response = model.generate()
            assert content == "ok"
            assert len(server.requests) == 2

    def test_a_fully_read_stream_returns_its_socket_to_the_pool_unharmed(self) -> None:
        """A stream read to its end leaves its keep-alive socket fit for the next request.

        The stream ends at its ``Content-Length`` right after
        ``finish_reason``, with no usage chunk or ``[DONE]`` (after which
        the model stops reading early and the socket is not pooled), so
        the SDK reads it to EOF and httpx pools the socket.  The watchdog
        is disarmed by then: a late shutdown of that socket fails the
        follow-up, which must travel on the same connection.
        """
        policy = _GatedStreamPolicy(threading.Event())
        policy.gate.set()
        policy.chunks = [_content_chunk("first"), _content_chunk(" rest", finish_reason="stop")]
        tokens: list[str] = []
        # Only the watchdog this call starts counts: another model's may run.
        started: list[threading.Thread] = []
        noting = Pause(
            StreamAbortWatchdog.start.__code__,
            functools.partial(_note_started_on, threading.current_thread(), started),
        )
        with ScriptedOpenAIServer(policy) as server:
            model = OpenAICompatibleModel(
                _MODEL,
                base_url=server.base_url,
                api_key="test-key",
                model_config={"stream_stall_timeout": 120.0},
                token_callback=tokens.append,
            )
            model.initialize("Say something.")
            with noting:
                content, _response = model.generate()
            assert content == "first rest" and "".join(tokens) == "first rest"
            assert [t.name for t in started] == ["openai-stream-abort-watchdog"]
            assert not started[0].is_alive()

            model.token_callback = None
            model.conversation = [{"role": "user", "content": "again"}]
            content, _response = model.generate()
            assert content == "ok"
            assert len(server.requests) == 2
            assert len(server.connection_keys) == 1
