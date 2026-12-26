# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Hold a daemon thread at the entry of a function, to land a race inside the window.

:class:`LineStep` holds one between two lines instead, for a window that no call opens.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Iterable
from types import CodeType, FrameType
from typing import Any

from kiss.core.tool_interrupt import ToolCallInterrupted, inject_async_exception

# A ``sys.monitoring`` tool id of this helper's own: debuggers hold 0,
# coverage 1, profilers 2, so the hooks they installed stay untouched.
_TOOL = 3
_EVENTS = sys.monitoring.events
_ENTRY = (_EVENTS.PY_START, _EVENTS.PY_RESUME)  # a call, and a generator resumed


def _watch(codes: Iterable[CodeType], on_entry: Callable[[CodeType, int], None]) -> None:
    """Call *on_entry* on the thread that starts or resumes any of *codes*."""
    sys.monitoring.use_tool_id(_TOOL, "kiss.tests.server.pause")
    for event in _ENTRY:
        sys.monitoring.register_callback(_TOOL, event, on_entry)
    for code in codes:
        sys.monitoring.set_local_events(_TOOL, code, _EVENTS.PY_START | _EVENTS.PY_RESUME)


def _unwatch(codes: Iterable[CodeType]) -> None:
    """Undo :func:`_watch`: ``free_tool_id`` alone keeps the events and callbacks."""
    for code in codes:
        sys.monitoring.set_local_events(_TOOL, code, 0)
    for event in _ENTRY:
        sys.monitoring.register_callback(_TOOL, event, None)
    sys.monitoring.free_tool_id(_TOOL)


class Pause:
    """Hold the thread that enters *code* with locals *matching* until :meth:`release`.

    A ``sys.monitoring`` tool of its own, told of every start or resumption
    of *code* on any thread: an instrumentation of the real code path,
    nothing is replaced, and the ``sys.settrace`` hooks of a debugger or
    a coverage run keep tracing (the held thread included).  It widens
    the window between two steps of the daemon (a decision recorded and
    the command sent, a snapshot copied and delivered) so a second
    client's command lands inside it for sure.  ``paused`` is set once
    the thread is held, and ``expired`` once a hold ended after *hold*
    seconds without a release: the window closed on its own.  A
    *matching* that returns False never pauses, and may act at the
    entry instead (run a real step of the daemon on the entering
    thread).
    """

    def __init__(
        self,
        code: CodeType,
        matching: Callable[[dict[str, Any]], bool],
        hold: float = 60.0,
    ) -> None:
        self._code = code
        self._matching = matching
        self._hold_seconds = hold
        self.paused = threading.Event()
        self.expired = False
        self._go = threading.Event()
        self._claim = threading.Lock()  # two threads matching at once: only one is held

    def __enter__(self) -> Pause:
        _watch([self._code], self._on_entry)
        return self

    def __exit__(self, *exc: object) -> None:
        _unwatch([self._code])
        self.release()

    def release(self) -> None:
        """Let the held thread go on."""
        self._go.set()

    def _on_entry(self, code: CodeType, offset: int) -> None:
        self._hold(sys._getframe(1))

    def _hold(self, frame: FrameType) -> None:
        if frame.f_code is not self._code or self.paused.is_set():
            return
        if not self._matching(dict(frame.f_locals)):
            return
        with self._claim:
            if self.paused.is_set():
                return
            self.paused.set()
        self.expired = not self._go.wait(self._hold_seconds)


def on_thread(thread: threading.Thread, _frame_locals: dict[str, Any]) -> bool:
    """Match *thread* alone: a *matching* of :class:`Pause`, bound to it with ``partial``."""
    return threading.current_thread() is thread


def noted(called: threading.Event, _frame_locals: dict[str, Any]) -> bool:
    """Note the call and let it go on: a *matching* of :class:`Pause`, bound with ``partial``."""
    called.set()
    return False


def noted_on(
    thread: threading.Thread, called: threading.Event, _frame_locals: dict[str, Any]
) -> bool:
    """Note *thread*'s call and let it go on: a *matching* of :class:`Pause`, with ``partial``."""
    if threading.current_thread() is thread:
        called.set()
    return False


def noted_taking(
    thread: threading.Thread,
    lock: object,
    called: threading.Event,
    frame_locals: dict[str, Any],
) -> bool:
    """Note *thread* asking ``locked_call`` for *lock*, and let it go on.

    A *matching* of :class:`Pause` on ``locked_call.__code__``, bound with
    ``partial``: ``called`` is set just before the thread's acquisition.
    """
    if threading.current_thread() is thread and frame_locals.get("lock") is lock:
        called.set()
    return False


def logged(calls: list[dict[str, Any]], frame_locals: dict[str, Any]) -> bool:
    """Log a call's arguments and let it go on: a *matching* of :class:`Pause`, with ``partial``."""
    calls.append(frame_locals)
    return False


def any_call(_frame_locals: dict[str, Any]) -> bool:
    """Match the first call, on whichever thread: a *matching* of :class:`Pause`."""
    return True


def stop_once(fired: threading.Event, _frame_locals: dict[str, Any]) -> bool:
    """Stop the first entering thread: a *matching* of :class:`Pause`, bound with ``partial``."""
    if not fired.is_set():
        fired.set()
        inject_async_exception(threading.get_ident(), ToolCallInterrupted)
    return False


class LineStep:
    """Hold the thread of a call before the line it starts as number *step* (0 is the first).

    Where no function is entered between the two steps of a race,
    a test runs the call once for every *step* from 0 on, another
    thread's step landing before that line each time, until
    :attr:`reached` says that the call ended first: every boundary
    between two lines was tried.  The lines counted are those of the
    frames of *code*, or of every frame the call enters when *code*
    is None.  A ``sys.settrace`` hook of the calling thread alone,
    removed when the call ends.  ``expired`` is set once the hold
    ended after 60 seconds without a release.
    """

    def __init__(self, step: int, code: CodeType | None = None) -> None:
        self._step = step
        self._code = code
        self._seen = 0  # the lines started
        self.held = threading.Event()  # the thread is held, or the call ended before the step
        self.expired = False
        self._go = threading.Event()

    @property
    def reached(self) -> bool:
        """Whether the call got as far as the line it was to be held before."""
        return self._seen > self._step

    def run(self, call: Callable[[], Any]) -> Any:
        """Return what *call* returns, made on this thread and held before the line.

        ``held`` is set once it ended.
        """
        previous = sys.gettrace()
        sys.settrace(self._trace)
        try:
            return call()
        finally:
            sys.settrace(previous)
            self.held.set()

    def release(self) -> None:
        """Let the held thread go on."""
        self._go.set()

    def _trace(self, frame: FrameType, event: str, arg: object) -> Any:
        if self._code is not None and frame.f_code is not self._code:
            return None
        if event == "line":
            if self._seen == self._step:
                self.held.set()
                self.expired = not self._go.wait(60)
            self._seen += 1
        return self._trace


class Pauses:
    """Install several :class:`Pause` hooks at once (the helper holds one tool id).

    Each hook holds its own thread; leaving the block releases them all.
    """

    def __init__(self, *pauses: Pause) -> None:
        self._pauses = pauses

    def __enter__(self) -> Pauses:
        _watch([pause._code for pause in self._pauses], self._on_entry)
        return self

    def __exit__(self, *exc: object) -> None:
        _unwatch([pause._code for pause in self._pauses])
        for pause in self._pauses:
            pause.release()

    def _on_entry(self, code: CodeType, offset: int) -> None:
        frame = sys._getframe(1)
        for pause in self._pauses:
            pause._hold(frame)


class CallSeen:
    """Set ``seen`` once thread *ident* calls the method *callee* of *receiver* in *code*.

    An *ident* of None stands for any thread.

    *callee* is the method as its type holds it (``type(lock).acquire``).
    A ``sys.monitoring`` CALL hook of a tool id of its own (beside
    :class:`Pause`'s), on *code* alone: ``seen`` is set just before the
    call is made, and the caller is not held, so a test can land a
    signal or an injection in the call's blocking wait.
    """

    _TOOL = 4

    def __init__(
        self, code: CodeType, callee: object, receiver: object, ident: int | None = None
    ) -> None:
        self._code = code
        self._callee = callee
        self._receiver = receiver
        self._ident = ident
        self.seen = threading.Event()

    def __enter__(self) -> CallSeen:
        sys.monitoring.use_tool_id(self._TOOL, "kiss.tests.server.pause.CallSeen")
        sys.monitoring.register_callback(self._TOOL, _EVENTS.CALL, self._on_call)
        sys.monitoring.set_local_events(self._TOOL, self._code, _EVENTS.CALL)
        return self

    def __exit__(self, *exc: object) -> None:
        sys.monitoring.set_local_events(self._TOOL, self._code, 0)
        sys.monitoring.register_callback(self._TOOL, _EVENTS.CALL, None)
        sys.monitoring.free_tool_id(self._TOOL)

    def _on_call(self, code: CodeType, offset: int, callee: object, arg0: object) -> None:
        if (
            callee is self._callee
            and arg0 is self._receiver
            and self._ident in (None, threading.get_ident())
        ):
            self.seen.set()
