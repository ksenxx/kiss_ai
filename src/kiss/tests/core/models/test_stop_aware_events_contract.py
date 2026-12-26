# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Contract tests for ``stop_aware_events`` when the iterator ends at EOF.

Audit finding 01/F1.  ``stop_aware_events`` reports a stop *twice* — once
from the ``except`` arm, for the common case where the aborted socket
surfaces as a transport error, and once after the loop, because "an
aborted socket usually just ends the iterator" at EOF instead of raising.
Only the first arm knew about stalls, so a stall that ended the iterator
cleanly was returned to the caller as a successful (silently truncated)
completion.  Both arms now report both conditions, and this suite covers
the EOF half of that contract.

The stream here is a genuine Python iterator rather than a provider
socket: ``stop_aware_events`` is a public wrapper over *any* event
iterable, and iterating one that simply runs out is the only way to
reproduce EOF deterministically — a real HTTP stream aborted mid-body
always raises instead.  Nothing is mocked, patched or faked: the
watchdog, its thread, the stop event and the timings are all real, and
the abort genuinely runs against the object it was given.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator

import pytest

from kiss.core.models.stream_abort import stop_aware_events

_EVENTS = ["alpha", "beta", "gamma"]


def _failing_events() -> Iterator[str]:
    """Yield one event and then fail the way a dropped socket does.

    Yields:
        A single event before the failure.
    """
    yield _EVENTS[0]
    raise ConnectionResetError("peer went away")


class _AbortableEvents:
    """Yield ``_EVENTS`` until closed, then end at EOF or fail with *error*.

    It has no socket, so a watchdog that claims a stall aborts it through
    the ``close()`` fallback; ``closed`` lets the consumer wait for that
    abort instead of sleeping and hoping the watchdog thread ran.  The
    first event is always delivered, even when the watchdog closed the
    stream before the consumer's first ``next()``.
    """

    def __init__(self, error: Exception | None = None) -> None:
        self.closed = threading.Event()
        self._error = error
        self._events = iter(_EVENTS)
        self._delivered = False

    def __iter__(self) -> _AbortableEvents:
        return self

    def __next__(self) -> str:
        if not (self._delivered and self.closed.is_set()):
            self._delivered = True
            return next(self._events)
        if self._error is not None:
            raise self._error
        raise StopIteration

    def close(self) -> None:
        """Abort the stream, as the watchdog's close fallback does."""
        self.closed.set()


class TestFailingStreams:
    """A stream that raises must be classified, not blindly re-raised."""

    def test_stall_wins_over_the_transport_error(self) -> None:
        """A stalled stream that then fails is still a retryable stall."""
        stream = _AbortableEvents(ConnectionResetError("peer went away"))
        with pytest.raises(TimeoutError, match="stream_stall_timeout"):
            for _event in stop_aware_events(stream, stall_timeout=0.3):
                assert stream.closed.wait(30.0)

    def test_an_unrelated_failure_propagates(self) -> None:
        """Without a stop or a stall the original error must survive."""
        with pytest.raises(ConnectionResetError, match="peer went away"):
            for _event in stop_aware_events(_failing_events()):
                pass


class TestStallReportedAfterAQuietEnd:
    """A stall must not be reported as a truncated success."""

    def test_stall_detected_while_the_consumer_is_busy(self) -> None:
        """A consumer slower than the stall window loses the stream."""
        stream = _AbortableEvents()
        seen: list[str] = []
        with pytest.raises(TimeoutError, match="stream_stall_timeout"):
            for event in stop_aware_events(stream, stall_timeout=0.3):
                seen.append(event)
                assert stream.closed.wait(30.0)
        assert seen == _EVENTS[:1]

    def test_a_prompt_consumer_is_left_alone(self) -> None:
        """Heartbeats from a keeping-up consumer prevent any stall."""
        seen = list(stop_aware_events(iter(_EVENTS), stall_timeout=5.0))
        assert seen == _EVENTS
