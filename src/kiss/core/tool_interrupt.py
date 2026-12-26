# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Interrupt ONE running tool call without stopping its task.

The per-panel Stop button in the chat UI stops the tool call the user is
looking at; the task itself carries on and the model sees the string
:data:`USER_INTERRUPTED_MESSAGE` as that tool's result.

A tool runs synchronously on its agent's thread
(``KISSAgent._execute_tool``), so the interrupt has to reach that thread
while it is inside arbitrary tool code.  It is delivered in two stages:

1. **Cooperative.**  :func:`interrupt_tool_call` marks the call
   interrupted and sets its :class:`threading.Event`.  Tools that own a
   blocking wait watch that event (the Bash tool's output loop, the
   ``ask_user_question`` answer wait, the ``run_parallel`` fan-out wait,
   the ``run_agent`` daemon-client loop) and call
   :func:`raise_if_interrupted` at a point of their choosing, which
   raises :class:`ToolCallInterrupted` with no lock held and nothing
   half-done.
2. **Forced.**  A tool that has not returned :data:`_INJECT_AFTER_SECONDS`
   later is not watching the event, so :class:`ToolCallInterrupted` is
   raised asynchronously in its thread (``PyThreadState_SetAsyncExc``).
   CPython delivers it at the next bytecode boundary, which is immediate
   for tools running Python code but never inside a blocking C call.

Asynchronous delivery has one hazard that shapes this module: the
exception may land right after a ``lock.__enter__`` returned and before
the ``with`` body's exception range begins, so ``__exit__`` never runs
and the lock stays held.  Therefore the tool's own thread NEVER takes a
lock here with a ``with`` — its registry operations are single dict
stores and pops, atomic under the GIL — and the interrupting side
decides under :data:`_INJECT_LOCK`, which the tool thread never touches.
The ``closing`` flag on the token orders the two sides: a tool that has
begun returning is never injected, and an injection that raced the
return is drained by :func:`end_tool_call` so it cannot surface later
in the agent loop.  The standard library's waits and ``Event.set`` take
their locks the unsafe way, so a thread that can be injected makes each
``set`` here and each slice of a wait through
:func:`call_without_injection`, which holds the exception back until
that call has returned (the one lock both sides take for that is taken
through :func:`~kiss.core.locked.locked_call`).

A call made while the thread already runs one (the ``Write`` a tool's
:class:`~kiss.core.tool_verdict.ToolRedirect` stands for, its follow-up)
is registered UNDER the running call: its token names the enclosing
call as ``parent``, the registry holds the innermost call, and ending
the nested call puts the enclosing one back.  A Stop on the enclosing
call's panel finds it through that chain and signals the nested call
running at the time as well; a nested call that starts under an
interrupted one (at any depth) starts interrupted and is not run
(``KISSAgent._execute_tool``), and the agent checks the enclosing
call's interrupt between the nested calls
(``KISSAgent._execute_redirected``).
"""

from __future__ import annotations

import ctypes
import itertools
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future

from kiss.core.locked import locked, locked_call

logger = logging.getLogger(__name__)

USER_INTERRUPTED_MESSAGE = "User interrupted the tool call."
"""The tool result the model sees for an interrupted tool call."""

_INJECT_AFTER_SECONDS = 1.0
"""Grace given to a tool to honor the cooperative signal before injection."""

_WAIT_SLICE_SECONDS = 0.1
"""One blocking slice of :func:`result_interruptible` and :func:`wait_interruptible`.

One ``future.result(timeout)`` or ``Event.wait(timeout)`` over the whole
deadline blocks in C for all of it, where an injected Stop
(:class:`ToolCallInterrupted` from the tool panel, ``KeyboardInterrupt``
from the task's stop watchdog) cannot land; short slices return to
Python between them, and the tool panel's Stop is honoured cooperatively
there too.  A Stop injected into a slice is raised as the slice ends
(:func:`call_without_injection`).
"""

_DRAIN_SECONDS = 1.0
"""How long :func:`drain_pending_interrupt` waits for an injected exception.

Delivery normally takes under a millisecond: the return from the wait
loop's ``sleep`` and its backward jump are eval-breaker checks.
"""


class ToolCallInterrupted(BaseException):
    """Raised inside a tool call the user interrupted.

    A ``BaseException`` (like ``KeyboardInterrupt``) so tool code that
    catches ``Exception`` cannot swallow it; ``KISSAgent._execute_tool``
    catches it and turns it into :data:`USER_INTERRUPTED_MESSAGE`.
    """


# Private handle on PyThreadState_SetAsyncExc.  ``pythonapi[...]`` builds a
# fresh function object; ``pythonapi.PyThreadState_SetAsyncExc`` would hand
# back the one cached on the shared PyDLL, whose ``argtypes`` any other
# module may set.  This handle's ``argtypes`` stay unset on purpose: the
# arguments are wrapped explicitly, and the rollback's ``None`` must reach C
# as NULL (``argtypes = [..., py_object]`` marshals it as a pointer to
# ``Py_None``, which SETS a pending ``SystemError`` instead of clearing).
_SET_ASYNC_EXC = ctypes.pythonapi["PyThreadState_SetAsyncExc"]

# Ident of each thread inside :func:`call_without_injection` -> its one-item
# list: the exception class an injector left for that call, or None.
_HELD: dict[int, list[type[BaseException] | None]] = {}
# Orders a thread's mark in ``_HELD`` against an injector's look at it.
# Taken through ``locked_call``: both sides can be a thread under a Stop.
_HELD_LOCK = threading.RLock()


def inject_async_exception(tid: int, exc_type: type[BaseException]) -> int:
    """Raise *exc_type* asynchronously in thread *tid*.

    Wraps ``PyThreadState_SetAsyncExc`` through a private handle, so
    ``argtypes`` set on ``ctypes.pythonapi``'s shared handle elsewhere in
    the process cannot change how the arguments are marshalled.  When
    the call reports the exception was set in more than one thread state
    (``rc > 1``), the injection is undone as CPython's documentation
    requires.  A thread inside :func:`call_without_injection` (a slice
    of a wait, the start of a thread or of a child process) raises the
    exception itself as that call ends.

    Args:
        tid: The target thread's ``ident``.
        exc_type: The exception class to raise in that thread.

    Returns:
        The number of thread states modified: ``0`` when *tid* no
        longer names a live thread, ``1`` on success or when the
        exception was left to the thread (values above 1 have already
        been rolled back here).
    """
    return locked_call(_HELD_LOCK, _hold_or_set, tid, exc_type)


def _hold_or_set(tid: int, exc_type: type[BaseException]) -> int:
    """Under ``_HELD_LOCK``: leave *exc_type* to the call thread *tid* is in, else set it."""
    held = _HELD.get(tid)
    if held is not None:
        held[0] = exc_type
        return 1
    rc: int = _SET_ASYNC_EXC(ctypes.c_ulong(tid), ctypes.py_object(exc_type))
    if rc > 1:  # pragma: no cover — rare: exception set in multiple states
        _SET_ASYNC_EXC(ctypes.c_ulong(tid), None)
    return rc


def call_without_injection[**P, T](fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
    """Call ``fn(*args, **kwargs)``; an exception injected meanwhile is raised as it ends.

    For a call that takes a lock the unsafe way on a thread a Stop can
    be injected into, above all the standard library's waits:
    ``Event.wait``, ``Future.result`` and ``queue.Queue.get`` enter a
    ``threading.Condition``, whose ``__enter__`` is a Python function.
    An exception raised at the check that follows its acquire (a thread
    blocked on a contended acquire receives a pending one exactly there)
    leaves the lock held by a thread that unwinds, and whoever publishes
    under that lock (``set``, ``set_result``, ``put``) blocks for good.
    The calling thread is therefore marked for the length of the call:
    :func:`inject_async_exception` leaves the exception class with the
    mark instead of setting it, and this thread raises it itself once
    *fn* has returned or raised, outside every lock *fn* took.  The
    exception waits for *fn* to end, so *fn* is one short step (a slice
    of a wait, the start of a thread or of a child process), never a
    whole wait.  A call made through here inside *fn* joins this hold.

    Args:
        fn: The call to protect.
        *args: Its positional arguments.
        **kwargs: Its keyword arguments.

    Returns:
        ``fn``'s return value.

    Raises:
        BaseException: The exception class injected during the call, in
            place of ``fn``'s own outcome.
    """
    ident = threading.get_ident()
    if ident in _HELD:
        return fn(*args, **kwargs)
    held: list[type[BaseException] | None] = [None]
    try:
        # An exception set before the mark is raised at the check that
        # follows this acquire: none is pending when ``fn`` starts.
        locked_call(_HELD_LOCK, _HELD.__setitem__, ident, held)
        return fn(*args, **kwargs)
    finally:
        # The mark goes first, in one C call.  An injector that found it
        # fills ``held`` before it releases the lock, so the take under
        # that lock misses nothing.
        _HELD.pop(ident, None)
        exc_type = locked_call(_HELD_LOCK, held.pop)
        if exc_type is not None:
            raise exc_type


def hold_injection(tid: int) -> None:
    """Hold what is injected into thread *tid* until it calls :func:`release_injection`.

    For a thread no injection may reach before its cleanup guarantee is
    in place: its starter marks it, as :func:`call_without_injection`
    marks the calling thread, while holding a lock that every injector
    of that thread takes and that the thread itself takes before it
    calls :func:`release_injection` (``_cmd_run`` and the task
    worker's ``STATE_LOCK``).

    Args:
        tid: The ``ident`` of the thread, started and not yet released.
    """
    locked_call(_HELD_LOCK, _HELD.__setitem__, tid, [None])


def release_injection() -> None:
    """End this thread's :func:`hold_injection`, raising what was injected meanwhile.

    Does nothing on a thread that holds nothing.

    Raises:
        BaseException: The exception class injected during the hold.
    """
    held = _HELD.pop(threading.get_ident(), None)
    if held is not None:
        exc_type = locked_call(_HELD_LOCK, held.pop)
        if exc_type is not None:
            raise exc_type


_call_ids = itertools.count(1)


class ToolCallToken:
    """One tool call in progress on one thread.

    Attributes:
        name: The tool's name, as the model called it.
        call_id: Process-wide unique id of this call; the ``tool_call``
            event carries it so a Stop click names exactly this call.
        thread_ident: The ``ident`` of the thread running the tool.
        thread: That thread; injection is refused once it is no longer
            alive, because a dead thread's ident is reused by the next
            thread the process starts.
        event: Set when the call is interrupted; blocking tools poll it.
        interrupted: ``True`` once a Stop was accepted for this call.
        armed: ``True`` once the watchdog that forces that Stop has
            started.  A Stop cut short in between (its sender was
            stopped itself) leaves the call ``interrupted`` and not
            ``armed``; the next Stop starts the watchdog.
        injected: ``True`` once :class:`ToolCallInterrupted` has been
            injected into ``thread_ident`` for this call.
        injecting: ``True`` while the interrupting side is between its
            ``closing`` check and its ``injected`` verdict; the tool
            thread waits it out (see :func:`unregister_tool_call`).
        closing: Set by the tool's thread the moment the tool returned
            (or raised an ordinary error); an interrupt arriving after
            that never injects.
        parent: The call this one was registered under (the thread's
            running call at the time, still in progress), or ``None``.
        response: ``(agent, step)``: the id of the agent that made the
            call and the number of the model response the call came in,
            which the calls of one response share.  The step is ``None``
            for a call a model ran inside its own turn, whose responses
            the agent does not see apart; both are ``None`` on a token
            no agent stamped.
    """

    __slots__ = (
        "armed",
        "call_id",
        "closing",
        "event",
        "injected",
        "injecting",
        "interrupted",
        "name",
        "parent",
        "response",
        "thread",
        "thread_ident",
    )

    def __init__(self, name: str) -> None:
        self.name = name
        self.call_id = next(_call_ids)
        self.thread = threading.current_thread()
        self.thread_ident = threading.get_ident()
        self.event = threading.Event()
        self.interrupted = False
        self.armed = False
        self.injected = False
        self.injecting = False
        self.closing = False
        self.parent: ToolCallToken | None = None
        self.response: tuple[int | None, int | None] = (None, None)


# Serializes the interrupting side only; the tool's own thread never
# acquires it (see the module docstring).  An RLock, as every lock a
# task thread can take under an injected Stop (``locked_call``).
_INJECT_LOCK = threading.RLock()
# thread ident -> the tool call that thread is running right now.  Only
# the owning thread writes its own key.
_RUNNING: dict[int, ToolCallToken] = {}


new_tool_call = ToolCallToken
"""Create the (unregistered) token for a tool call about to start on this
thread.  Creating it apart from :func:`register_tool_call` lets the caller
hold the token BEFORE the call becomes interruptible: an exception
injected after registration then always has a token to unregister."""


def register_tool_call(token: ToolCallToken) -> None:
    """Make *token*'s call interruptible: publish it for its thread.

    A call the thread is already running (a redirecting call) becomes
    the token's ``parent``: it stays in progress underneath and is put
    back by :func:`unregister_tool_call`.  A Stop already accepted on
    that call, or on any call it is nested in (it landed before this
    call started: between the agent's checks around the nested calls)
    makes this call start interrupted: the agent does not run it
    (``KISSAgent._execute_tool``), so no watchdog is needed, and none is
    armed here, on the tool thread (see the module docstring); the
    enclosing call ends the chain once this one returns.  The registry
    entry is stored BEFORE the enclosing calls' interrupts are read, and
    :func:`interrupt_tool_call` stores its mark before it reads the
    registry: whichever side runs first, one of them sees the other's
    store, so a Stop landing while this call registers is never lost.
    Every enclosing call is read, not the parent alone, because the
    click marks the calls nested in the clicked one AFTER it reads the
    registry: a call registering meanwhile is in neither that snapshot
    nor its parent's mark, and only the clicked call's mark reaches it.
    Plain reads and stores but for the event's ``set``, made with a Stop
    held back (:func:`call_without_injection`): one injected here leaves
    no lock held on the tool thread.

    Args:
        token: The token :func:`new_tool_call` returned on this thread.
    """
    parent = _RUNNING.get(token.thread_ident)
    token.parent = parent
    _RUNNING[token.thread_ident] = token
    enclosing = parent
    while enclosing is not None:
        if enclosing.interrupted and not enclosing.closing:
            token.interrupted = True
            call_without_injection(token.event.set)
            return
        enclosing = enclosing.parent


def drain_pending_interrupt() -> None:
    """Give an already-injected :class:`ToolCallInterrupted` a place to land.

    Called on the tool's own thread when an injection is known to have
    happened (``token.injected``) but the exception has not been raised
    yet: the tool returned in the window between the injection and
    :func:`end_tool_call`, or a blocking wait was woken by the event.
    Left alone, the exception would surface at some later bytecode
    boundary — inside the agent loop, the next model call, or an
    ``except`` handler an explicit raise entered — and be misattributed.
    The return from each 1 ms ``sleep`` (a C call) and the loop's
    backward jump are eval-breaker checks, so the exception lands here
    within a millisecond; if it does not (a tool that swallowed it with
    ``except BaseException``), the loop idles out :data:`_DRAIN_SECONDS`
    without burning a core and the same exception is raised explicitly,
    so the user's Stop is honored either way.  No lock is held while
    waiting.

    Raises:
        ToolCallInterrupted: Always — asynchronously or explicitly.
    """
    deadline = time.monotonic() + _DRAIN_SECONDS
    while time.monotonic() < deadline:
        time.sleep(0.001)
    raise ToolCallInterrupted(USER_INTERRUPTED_MESSAGE)


def unregister_tool_call(token: ToolCallToken) -> None:
    """Forget *token* without raising; safe to call more than once.

    Marks the call closing first, so an interrupt that arrives from now
    on never injects; then waits out an injection that is in progress
    (the interrupting side read ``closing`` before it was set), so
    ``token.injected`` is final when this returns; then drops the
    registry entry.  The wait has no deadline: the verdict is a few
    statements away on the interrupting side, which holds nothing this
    thread waits on, and a return that gave up waiting would let the
    injection land in whatever this thread runs next.  Plain stores,
    reads and a short sleep loop — no lock is taken on the tool thread.
    Used from the ``except ToolCallInterrupted`` handler and as the
    ``finally`` safety net on every other exit path of the tool call.

    Args:
        token: The token of the call on this thread.
    """
    token.closing = True
    while token.injecting:
        time.sleep(0.001)
    if _RUNNING.get(token.thread_ident) is token:
        if token.parent is None:
            _RUNNING.pop(token.thread_ident, None)
        else:
            _RUNNING[token.thread_ident] = token.parent


def end_tool_call(token: ToolCallToken) -> None:
    """Unregister *token* after its tool returned (or raised an ordinary error).

    Must be called on the tool's own thread, with no exception in
    flight.  When an interrupt was already injected for this call, the
    injected exception is drained here (see :func:`drain_pending_interrupt`)
    so it is raised inside the caller's ``except ToolCallInterrupted``
    rather than somewhere later.  A Stop that was accepted but only
    signalled cooperatively (the tool returned on its own before the
    grace period) leaves the tool's real result alone.

    Args:
        token: The token of the call on this thread.

    Raises:
        ToolCallInterrupted: When an injection raced the tool's return.
    """
    unregister_tool_call(token)
    if token.injected:
        drain_pending_interrupt()


def current_tool_call() -> ToolCallToken | None:
    """Return the tool call the calling thread is running, if any.

    Returns:
        The current thread's registered token, or ``None`` when no tool
        call is in progress on it.
    """
    return _RUNNING.get(threading.get_ident())


def current_tool_interrupt_event() -> threading.Event | None:
    """Return the interrupt event of the calling thread's running tool call.

    Blocking tools (a subprocess wait, an answer-queue wait) watch this
    event alongside the task's stop event so an interrupt unblocks
    them; it is set before any injection.

    Returns:
        The event, or ``None`` when this thread is not inside a tool
        call.
    """
    token = current_tool_call()
    return token.event if token is not None else None


def raise_if_interrupted() -> None:
    """Cooperative check for tools: raise when the current call was interrupted.

    Tools that watch :func:`current_tool_interrupt_event` call this once
    they are back at a safe point (child process killed, wait released).
    If the grace period already passed and the exception was injected,
    it is drained first so exactly one :class:`ToolCallInterrupted`
    surfaces.

    Raises:
        ToolCallInterrupted: When the calling thread's tool call was
            interrupted.
    """
    token = current_tool_call()
    if token is None or not token.interrupted:
        return
    # Closing first: the raise below unwinds through the agent's
    # handler, and the watchdog must not inject into that.
    end_tool_call(token)
    raise ToolCallInterrupted(USER_INTERRUPTED_MESSAGE)


def result_interruptible[T](future: Future[T], timeout: float | None = None) -> T:
    """Return *future*'s result, waiting in :data:`_WAIT_SLICE_SECONDS` slices.

    ``concurrent.futures.TimeoutError`` is ``builtins.TimeoutError``, so
    a slice that raises it means "keep waiting" only while the future is
    still running.  A future that is done by then has its outcome
    returned or raised: it finished right after the slice expired, or
    its worker's own failure is a ``TimeoutError``.

    Args:
        future: A ``concurrent.futures.Future``.
        timeout: Seconds to wait at most; ``None`` waits until it is done.

    Returns:
        The future's result.

    Raises:
        TimeoutError: When *timeout* passes first, or the worker raised it.
        ToolCallInterrupted: When the calling thread's tool call was
            interrupted meanwhile.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        wait = _WAIT_SLICE_SECONDS
        if deadline is not None:
            wait = min(max(deadline - time.monotonic(), 0.0), wait)
        try:
            return call_without_injection(future.result, timeout=wait)
        except TimeoutError:
            if call_without_injection(future.done):
                return call_without_injection(future.result)
            if deadline is not None and time.monotonic() >= deadline:
                raise
            raise_if_interrupted()


def wait_interruptible(event: threading.Event, timeout: float, cooperative: bool = True) -> bool:
    """Wait for *event* in :data:`_WAIT_SLICE_SECONDS` slices.

    Args:
        event: The event to wait for.
        timeout: Seconds to wait at most.
        cooperative: Whether an interrupt of the calling thread's tool
            call ends the wait.  ``False`` for a wait of the cleanup that
            interrupt begins, and where only an injected Stop ended the
            wait so far: the Stop is still raised between two slices.

    Returns:
        Whether *event* was set before *timeout* passed.

    Raises:
        ToolCallInterrupted: When the calling thread's tool call was
            interrupted meanwhile, for a *cooperative* wait.
    """
    deadline = time.monotonic() + timeout
    while not call_without_injection(
        event.wait, min(max(deadline - time.monotonic(), 0.0), _WAIT_SLICE_SECONDS)
    ):
        if time.monotonic() >= deadline:
            return False
        if cooperative:
            raise_if_interrupted()
    return True


def _inject_unless_closing(token: ToolCallToken) -> bool:
    """Inject :class:`ToolCallInterrupted` into *token*'s thread if it still runs the call.

    Args:
        token: The interrupted call.

    Returns:
        ``True`` when the exception was set in the thread.
    """
    with _INJECT_LOCK:
        if token.injected:
            return True
        # ``injecting`` brackets the closing check and the verdict: a
        # tool thread that sets ``closing`` after the check waits for
        # the verdict, so it cannot return with an injection pending.
        token.injecting = True
        try:
            if token.closing or _RUNNING.get(token.thread_ident) is not token:
                return False
            if not token.thread.is_alive():
                # The ident may already name a NEW thread; never inject
                # into that.  A thread cannot die inside a tool call
                # without unregistering, so this is a stale entry.
                logger.info(
                    "Tool call %s (#%d) could not be interrupted: thread %s is gone",
                    token.name,
                    token.call_id,
                    token.thread_ident,
                )
                return False
            rc = inject_async_exception(token.thread_ident, ToolCallInterrupted)
            if rc == 0:  # pragma: no cover — alive thread always has a state
                return False
            token.injected = True
        finally:
            token.injecting = False
    logger.info(
        "Injected ToolCallInterrupted into tool call %s (#%d) on thread %s",
        token.name,
        token.call_id,
        token.thread_ident,
    )
    return True


def _inject_after_grace(token: ToolCallToken) -> None:
    """Watchdog body: force the interrupt once the cooperative grace expires.

    Polls the token's ``closing`` flag instead of waiting on an Event so
    the tool thread has nothing to signal (and no lock to leak) when it
    returns in time.

    Args:
        token: The interrupted call.
    """
    deadline = time.monotonic() + _INJECT_AFTER_SECONDS
    while time.monotonic() < deadline:
        if token.closing or _RUNNING.get(token.thread_ident) is not token:
            return
        time.sleep(0.02)
    _inject_unless_closing(token)


def _calls_in_progress() -> list[ToolCallToken]:
    """Every registered call and, through ``parent``, every call one is nested in."""
    calls: list[ToolCallToken] = []
    # ``list()`` snapshots the dict atomically; a tool thread may be
    # storing its own key meanwhile.
    for registered in list(_RUNNING.values()):
        token: ToolCallToken | None = registered
        while token is not None:
            calls.append(token)
            token = token.parent
    return calls


def _running_call(thread_ident: int, call_id: int | None) -> ToolCallToken | None:
    """Return the call thread *thread_ident* runs, or the one *call_id* names.

    The thread is tried first; when *call_id* is given and that thread
    runs some other call (or none), the id is searched for among the
    calls in progress, the enclosing ones included: a redirecting call
    is in progress while the call it redirected to runs, and a tool
    Codex calls over the MCP bridge runs on a bridge thread the caller
    does not know, while the id, process-unique, still names exactly
    that call.
    """
    token = _RUNNING.get(thread_ident)
    if call_id is not None and (token is None or token.call_id != call_id):
        token = next((t for t in _calls_in_progress() if t.call_id == call_id), None)
    return token


@locked(_INJECT_LOCK)
def interrupt_tool_call(
    thread_ident: int,
    tool_name: str = "",
    call_id: int | None = None,
    thread: threading.Thread | None = None,
) -> bool:
    """Interrupt the tool call thread *thread_ident* is running.

    Marks the call interrupted and sets its event at once (the
    cooperative signal), then arms a watchdog thread that injects
    :class:`ToolCallInterrupted` if the tool is still running after
    :data:`_INJECT_AFTER_SECONDS`.  Runs under :data:`_INJECT_LOCK`
    through :func:`~kiss.core.locked.locked`, because a task thread
    leaving the Codex tool bridge calls this during its own Stop, when
    a ``KeyboardInterrupt`` can land on it at any check point; the
    watchdog takes the lock only after its grace period, so arming it
    under the lock cannot deadlock.  A Stop cut short that way is
    completed by the next one: every step is repeated, and
    :func:`_signal` skips only a watchdog that has started.

    Args:
        thread_ident: The ``ident`` of the task thread.
        tool_name: When non-empty, the interrupt only applies if the
            thread is running a tool of that name.
        call_id: When given, the interrupt only applies to the call with
            that id (the one the clicked panel shows): a click that
            arrives after that call returned must not hit the next
            call, even one of the same name.  The id also finds a call
            running on another thread than *thread_ident* (a tool
            served to Codex over the MCP bridge).
        thread: When given, the thread *thread_ident* was read from:
            the interrupt only applies to a call that thread runs.  It
            may have ended since, and its ident names the next thread
            the process starts.

    Returns:
        ``True`` when a matching tool call was (or already is)
        interrupted; ``False`` when the thread is not inside a tool
        call, runs a different tool, or has already begun returning.
    """
    token = _running_call(thread_ident, call_id)
    if token is None or token.closing:
        return False
    if thread is not None and token.thread is not thread:
        return False
    if tool_name and token.name != tool_name:
        return False
    # The mark is stored before the registry is read below: a call
    # registering itself under this one meanwhile (at any depth) stores
    # its registry entry before it reads the marks of the calls it is
    # nested in (register_tool_call), so one side or the other sees the
    # nested call interrupted.
    _signal(token)
    # A call nested in the interrupted one (the thread's registered
    # call, down from the interrupted one through ``parent``) is what
    # runs now: it is signalled too, so the Stop lands in it and the
    # interrupted call ends once it returns.  One whose watchdog is
    # armed (by its own panel, or by an earlier Stop on this call) is
    # left as it is; one that started interrupted (the agent does not
    # run it: it ends at once) gets a watchdog that finds it closed.
    nested: list[ToolCallToken] = []
    running = _RUNNING.get(token.thread_ident)
    while running is not None and running is not token:
        nested.append(running)
        running = running.parent
    if running is token:
        for call in nested:
            _signal(call)
    return True


def _signal(call: ToolCallToken) -> None:
    """Mark *call* interrupted, set its event and arm its watchdog.  Called under the lock.

    A task thread under its own Stop makes this call too (see
    :func:`interrupt_tool_call`): the event's ``set`` and the watchdog's
    start, which take a lock of the standard library, are made with
    that Stop held back.  ``armed`` is stored once the watchdog runs,
    never before: a Stop cut short around that store costs a second
    watchdog, which finds the call injected or closing and does nothing;
    one stored early would leave a call no later Stop can force.
    """
    call.interrupted = True
    call_without_injection(call.event.set)
    if call.armed:
        return  # a repeated Stop must not arm a second watchdog
    watchdog = threading.Thread(
        target=_inject_after_grace,
        args=(call,),
        name=f"tool-interrupt-{call.call_id}",
        daemon=True,
    )
    try:
        call_without_injection(watchdog.start)
    except RuntimeError:  # pragma: no cover — thread exhaustion
        # No forced fallback here: the caller may hold a lock the tool
        # thread is waiting for, and an injection landing right after
        # that acquire would leak it.  The cooperative signal stands.
        logger.warning(
            "Tool interrupt watchdog for %s could not start; the call is "
            "signalled cooperatively only",
            call.name,
            exc_info=True,
        )
        return
    call.armed = True
    logger.info(
        "Interrupting tool call %s (#%d) on thread %s",
        call.name,
        call.call_id,
        call.thread_ident,
    )
