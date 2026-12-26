# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End the step an agent is in without stopping its task.

The Force button of a message typed into a running task wants the agent
to read the message now: the agent drops the model call or the tool
calls it is in and starts its next step, which begins by reading what
the user sent (``KISSAgent.pre_step_hook``).

Each agent loop marks its thread for its length (:func:`scope`).  A
request names the thread (:func:`request`) and reaches the loop where
it is:

* **In a model call.**  The call runs under a stop event of its own
  (:func:`model_call`), bound as the thread's stop event
  (:mod:`kiss.core.stop_signal`), which reports the request as well as
  the run's Stop.  What ends a model call on a Stop (the stream
  watchdogs, the printer's check at each token, the wait of a backoff)
  therefore ends it on a request, the usage so far is billed as for a
  stopped call, and :class:`StepInterrupted` is raised in place of the
  Stop's ``KeyboardInterrupt``.
* **Between the tool calls of a reply.**  The loop asks before each
  call (:func:`requested`), and again once the call has registered
  itself as interruptible, and answers the calls it does not run.  The
  tool call in progress is not this module's: whoever makes the request
  interrupts it (:func:`kiss.core.tool_interrupt.interrupt_tool_call`)
  before the request, and again after it: a call that registered too
  late for the first interrupt and asked too early to see the request
  is registered by then.

A request stands until its loop withdraws it (:func:`withdraw`), which
it does as each step begins: by then the step the request was for is
over.  An agent run inline in a tool call of another shares the thread;
each loop has a mark of its own, and a request sets them all.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Iterator

from kiss.core import stop_signal
from kiss.core.tool_interrupt import call_without_injection

_POLL_SECONDS = 0.05
"""One slice of a wait on a model call's stop event (:meth:`_CallStop.wait`)."""

# Thread ident -> the marks of the agent loops running on it, innermost
# last.  A thread changes only its own entry, in single list and dict
# operations; :func:`request` reads another thread's.
_SCOPES: dict[int, list[threading.Event]] = {}


class StepInterrupted(BaseException):
    """Raised in place of a model call that a request ended.

    A ``BaseException`` so that nothing between the model call and the
    agent loop that catches ``Exception`` takes it for a failed call.
    """


class _CallStop(threading.Event):
    """The stop event of one model call: its step's request, or the run's Stop.

    Args:
        request: The mark of the loop making the call.
        run: The stop event the thread had before the call, or ``None``.
    """

    def __init__(self, request: threading.Event, run: threading.Event | None) -> None:
        super().__init__()
        self._request = request
        self._run = run

    def is_set(self) -> bool:
        """Return whether the step was asked to end, the run to stop, or this event was set."""
        return (
            super().is_set()
            or self._request.is_set()
            or (self._run is not None and self._run.is_set())
        )

    def wait(self, timeout: float | None = None) -> bool:
        """Block until :meth:`is_set`, or *timeout* seconds pass.

        Polls in slices of :data:`_POLL_SECONDS`: setting one of the
        other two events wakes no waiter of this one.

        Args:
            timeout: Seconds to wait at most; ``None`` waits until set.

        Returns:
            Whether the event is set.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self.is_set():
            slice_s = _POLL_SECONDS
            if deadline is not None:
                slice_s = min(slice_s, deadline - time.monotonic())
                if slice_s <= 0:
                    return False
            # The task's thread waits here and its Stop is injected:
            # raised as a slice takes the event's lock, it would leave
            # that lock held.
            call_without_injection(super().wait, slice_s)
        return True


def _mark() -> threading.Event | None:
    """The mark of the innermost agent loop on the calling thread, if one runs."""
    marks = _SCOPES.get(threading.get_ident())
    return marks[-1] if marks else None


@contextlib.contextmanager
def scope() -> Iterator[None]:
    """Mark the calling thread as running an agent loop, for the length of the block."""
    ident = threading.get_ident()
    marks = _SCOPES.setdefault(ident, [])
    marks.append(threading.Event())
    try:
        yield
    finally:
        marks.pop()
        if not marks:
            _SCOPES.pop(ident, None)


def request(thread_ident: int) -> bool:
    """Ask the agent loops running on thread *thread_ident* to end the step they are in.

    Args:
        thread_ident: The ``ident`` of the agent's thread.

    Returns:
        Whether an agent loop runs on that thread.
    """
    marks = list(_SCOPES.get(thread_ident, ()))
    for mark in marks:
        mark.set()  # by a command handler, a thread no Stop is injected into
    return bool(marks)


def requested() -> bool:
    """Return whether the calling thread's agent loop was asked to end its step."""
    mark = _mark()
    return mark is not None and mark.is_set()


def stop_event() -> threading.Event:
    """Return the event that ends a wait of the calling thread between two model calls.

    The run's Stop and, in an agent loop, a request to end its step: a
    wait for a provider to take a request again ends on either, and the
    loop's next step reads what the user typed (a Force) or raises the
    Stop.  An event nobody sets when there is neither.
    """
    run = stop_signal.get_thread_stop_event()
    mark = _mark()
    if mark is None:
        return run or threading.Event()
    return _CallStop(mark, run)


def withdraw() -> None:
    """Forget a request made of the calling thread's agent loop."""
    mark = _mark()
    if mark is not None:
        # The task's thread makes this call and its Stop is injected:
        # raised as ``clear`` takes the mark's lock, it would leave that
        # lock held and the next :func:`request` blocked on it.
        call_without_injection(mark.clear)


@contextlib.contextmanager
def model_call() -> Iterator[None]:
    """Run the block, one model call, so that a request ends it.

    Raises:
        StepInterrupted: A request stood when the block began (the call
            is not made), or ended the call.  A ``KeyboardInterrupt``
            that leaves the block for any other reason (the run's Stop)
            is raised as it is.
    """
    mark = _mark()
    if mark is None:
        yield
        return
    if mark.is_set():
        raise StepInterrupted
    run = stop_signal.get_thread_stop_event()
    stop_signal.set_thread_stop_event(_CallStop(mark, run))
    try:
        yield
    except KeyboardInterrupt as stop:
        if mark.is_set() and not (run is not None and run.is_set()):
            raise StepInterrupted from stop
        raise
    finally:
        stop_signal.set_thread_stop_event(run)
