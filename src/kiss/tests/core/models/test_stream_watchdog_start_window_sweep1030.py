# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A Stop landing anywhere in ``stop_aware_events``'s set-up leaves no watchdog running.

The runner's Stop raises ``KeyboardInterrupt`` in the task thread at the
next check point of the bytecode (``PyThreadState_SetAsyncExc``).  The
watchdog thread used to be started by ``StreamAbortWatchdog.__init__``,
before ``stop_aware_events`` entered the ``try`` whose ``finally``
disarms it, so an interrupt landing in between left a watchdog nobody
would stop: on a Gemini stream (no response yet) it polled forever and
then shut down the socket of the model's next request.  The thread is
now started inside the ``try``.

The interrupt is raised by a line tracer, the same delivery model as
``PyThreadState_SetAsyncExc``, at every line ``stop_aware_events`` runs
before it yields its first event, one run per line.

The tear-down has two steps, the watchdog's disarm and the stream's
close, and a Stop ending the first used to skip the second: the
generator was finished, so nothing closed the HTTP response any more.
One landing on the disarm's entry skipped the disarm itself, and one
landing where the disarm sets its event left that event's lock held.
"""

from __future__ import annotations

import functools
import sys
import threading
import time
from types import FrameType
from typing import Any

import pytest

from kiss.core.models.stream_abort import StreamAbortWatchdog, stop_aware_events
from kiss.tests.lock_injection import stop_as_it_takes_its_lock

_NAME = "sweep1030-start-window-watchdog"
# Far beyond the test: an orphaned watchdog would still be polling.
_STALL = 600.0


class _Stream:
    """Two events from a stream that records whether it was closed."""

    def __init__(self) -> None:
        self._events = iter(["first", "second"])
        self.closed = False

    def __iter__(self) -> _Stream:
        return self

    def __next__(self) -> str:
        return next(self._events)

    def close(self) -> None:
        self.closed = True


class _StopAtLine:
    """Line tracer raising ``KeyboardInterrupt`` at line number *target* of ``stop_aware_events``.

    Lines are counted in execution order from 0, in the generator's own frame only.
    """

    def __init__(self, target: int) -> None:
        self.target = target
        self.lines = 0
        self.injected = False

    def __call__(self, frame: FrameType, event: str, arg: Any) -> _StopAtLine | None:
        if frame.f_code is not stop_aware_events.__code__:
            return None
        if event == "line" and not self.injected:
            if self.lines == self.target:
                self.injected = True
                raise KeyboardInterrupt("injected stop")
            self.lines += 1
        return self


def _watchdogs() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == _NAME]


def _no_watchdog_within(seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while _watchdogs():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def _first_event_with_stop_at(target: int) -> tuple[_StopAtLine, _Stream, str | None]:
    """Ask a fresh wrapped stream for its first event, stopping it at line *target*."""
    stream = _Stream()
    events = stop_aware_events(stream, stall_timeout=_STALL, name=_NAME)
    tracer = _StopAtLine(target)
    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        first: str | None = next(events)
    except KeyboardInterrupt:
        first = None
    finally:
        sys.settrace(previous)
    if first is not None:
        events.close()
    return tracer, stream, first


def test_a_stop_at_any_line_before_the_first_event_leaves_no_watchdog() -> None:
    """Wherever the Stop lands, the watchdog is never left running, and a started one is stopped."""
    assert not _watchdogs()
    for target in range(100):
        tracer, stream, first = _first_event_with_stop_at(target)
        assert _no_watchdog_within(5.0), f"a Stop at line {target} orphaned the watchdog"
        if not tracer.injected:
            # Every line up to the first ``yield`` was interrupted once.
            assert target > 3, "the sweep never reached the stream loop"
            assert first == "first"
            assert stream.closed
            return
        assert first is None
    raise AssertionError("stop_aware_events never yielded its first event")


def _stop_at_the_disarm(at: str, frame: FrameType, event: str, arg: Any) -> None:
    """Profile hook: a Stop lands at the ``call`` or the ``return`` (*at*) of the disarm."""
    if event == at and frame.f_code is StreamAbortWatchdog.stop.__code__:
        sys.setprofile(None)
        raise KeyboardInterrupt("injected stop")


@pytest.mark.parametrize(
    "hook",
    [
        functools.partial(_stop_at_the_disarm, "call"),
        stop_as_it_takes_its_lock(threading.Event.set, StreamAbortWatchdog.stop),
        functools.partial(_stop_at_the_disarm, "return"),
    ],
    ids=["entering-it", "setting-its-event", "leaving-it"],
)
def test_a_stop_as_the_watchdog_is_disarmed_still_closes_the_stream(hook: Any) -> None:
    """A Stop landing in the disarm of a stream being closed skips neither the disarm nor the
    stream's close.  On the disarm's entry it left the watchdog polling (for good on a stream
    with no response yet); where the disarm had taken the lock of its event it left that lock
    held and the watchdog blocked on it."""
    stream = _Stream()
    events = stop_aware_events(stream, stall_timeout=_STALL, name=_NAME)
    assert next(events) == "first"
    previous = sys.getprofile()
    sys.setprofile(hook)
    try:
        with pytest.raises(KeyboardInterrupt):
            events.close()
    finally:
        sys.setprofile(previous)
    assert stream.closed, "the Stop in the disarm skipped the stream's close"
    assert _no_watchdog_within(5.0), "the Stop in the disarm left the watchdog running"
