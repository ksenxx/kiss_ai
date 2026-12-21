# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The guest context: which user of this machine the calling code runs for.

A machine has one owner and the guests the owner lets in.  Each guest has
a private KISS home, their **store**, and a private ``HOME`` for the
programs run for them (:mod:`kiss.server.user_store`).  Code that runs for
a guest (the handler of a guest's command, the thread of a guest's task)
runs in that guest's context: there :func:`kiss.core.config.kiss_home` is
the guest's store, so everything that keeps its files under the KISS home
reads and writes the guest's files, never the owner's and never another
guest's.  Outside a guest context (the owner, the scheduler, the daemon
itself) nothing changes.

The context is a :class:`contextvars.ContextVar`.  It follows the calling
thread and every copy of its context (``contextvars.copy_context()``, an
asyncio task), but a plain :class:`threading.Thread` starts without it.  A
thread that must work for the guest of the code that starts it is started
through :func:`run_in`::

    threading.Thread(target=run_in, args=(current(), poll, session)).start()

A daemon that serves guests calls :func:`inherit_in_threads` once (through
:func:`kiss.core.guest.install`): from then on a thread started, a job
submitted to a :class:`~concurrent.futures.ThreadPoolExecutor` and a
callback given to a :class:`~concurrent.futures.Future`, by code in a
guest context run for that guest without the code saying so, and a
callback of the owner's code runs for the owner, whoever ends or cancels
the job.  What that cannot cover is a thread that outlives the code that
started it and takes work of several users (a worker that reads a queue,
a service started on first use): it is started for nobody (``with
use(None):``) and runs each piece of work with :func:`run_in` for the
user the piece belongs to.

This module imports nothing of ``kiss``, so every module may import it.
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class UserContext:
    """A guest and where their files are.

    Attributes:
        user: The guest's e-mail address, lower-cased.
        store: The guest's private KISS home (``users/<slug>/store`` of the machine home).
        home: ``HOME`` of the programs run for the guest (``users/<slug>/home``).
    """

    user: str
    store: Path
    home: Path


_current: ContextVar[UserContext | None] = ContextVar("kiss_user_context", default=None)
"""The guest the calling context runs for; ``None`` for the owner and for nobody."""


def current() -> UserContext | None:
    """Return the guest the calling code runs for; ``None`` for the owner or no user."""
    return _current.get()


def log_text(text: str, limit: int = 200) -> str:
    """Return what the machine's log may say of *text*, a text of the task at hand.

    Its first characters for the owner.  For a guest only how long it
    is: the log is the machine's, the text is the guest's, and it has
    no other place on the machine while that guest's files are locked.

    Args:
        text: A prompt, a result, a model's answer.
        limit: How many characters of it the owner's log gets.
    """
    return text[:limit] if current() is None else f"<{len(text)} characters of a guest's task>"


@contextmanager
def use(ctx: UserContext | None) -> Iterator[None]:
    """Run the block for *ctx* and give the previous context back afterwards.

    Blocks nest: inside a guest's block, ``use(None)`` runs a part for the
    owner (machine-level work the daemon does on a guest's behalf), and
    the guest's context is back when that part ends.

    Args:
        ctx: The guest to run for, or ``None`` for the owner.
    """
    token = _current.set(ctx)
    try:
        yield
    finally:
        _current.reset(token)


def run_in[T](ctx: UserContext | None, fn: Callable[..., T], *args: Any) -> T:
    """Call ``fn(*args)`` for *ctx*; the way a thread carries the context of its starter.

    Args:
        ctx: The context to run in: what :func:`current` returned where
            the thread was created, or ``None`` for the owner.
        fn: What to call.
        *args: Its arguments.

    Returns:
        What *fn* returned.
    """
    with use(ctx):
        return fn(*args)


_thread_start = threading.Thread.start
"""``threading.Thread.start`` as the standard library defines it."""

_executor_submit = ThreadPoolExecutor.submit
"""``ThreadPoolExecutor.submit`` as the standard library defines it."""

_future_add_done_callback = Future.add_done_callback
"""``Future.add_done_callback`` as the standard library defines it."""


def _run_for(ctx: UserContext, thread: threading.Thread, run: Callable[[], None]) -> None:
    """Run *thread* (its own *run*) for *ctx*, then take the stand-in off the thread again."""
    try:
        run_in(ctx, run)
    finally:
        # The stand-in refers to the thread: left in place, only the cycle
        # collector would free a finished thread.
        vars(thread).pop("run", None)


def _start_for_starter(self: threading.Thread) -> None:
    """Start the thread *self*; it runs for the guest of the calling code, when there is one.

    The thread's ``run`` gets a stand-in on the instance, which covers a
    ``target=`` as well as a subclass that overrides ``run`` (a
    :class:`threading.Timer`).  Outside a guest context nothing is
    touched.  The parameter has the name it has in
    ``threading.Thread.start``, which this function stands in for: a
    debugger or a test that looks at the frame of a thread start finds
    the thread where it always was.
    """
    ctx = _current.get()
    if ctx is not None:
        setattr(self, "run", functools.partial(_run_for, ctx, self, self.run))
    _thread_start(self)


def _submit_for_submitter(
    self: ThreadPoolExecutor, fn: Callable[..., Any], /, *args: Any, **kwargs: Any
) -> Future[Any]:
    """Submit ``fn(*args, **kwargs)`` to the executor *self*; it runs for the calling code's guest.

    A worker thread serves the jobs of whoever submits next, so the job
    carries the context and the worker this call may start is started for
    nobody.  Outside a guest context nothing is touched.
    """
    ctx = _current.get()
    if ctx is None:
        return _executor_submit(self, fn, *args, **kwargs)
    job = functools.partial(fn, *args, **kwargs)
    with use(None):
        return _executor_submit(self, run_in, ctx, job)


def _add_done_callback_for_caller(self: Future[Any], fn: Callable[[Future[Any]], object]) -> None:
    """Have *fn* called with the future *self* once it is done, in the context of the calling code.

    A callback is called by whoever ends the job, in the context of that
    code.  The thread of a pool ends it for nobody: a guest's callback
    would find the machine home where its job found the guest's store.
    Code that cancels it calls the callbacks for whom it runs itself: in
    a guest's callback, the owner's callback of the cancelled job would
    find that guest's store.  So every callback takes the context it was
    registered in along, the owner's (``None``) like a guest's.
    """
    _future_add_done_callback(self, functools.partial(run_in, _current.get(), fn))


def inherit_in_threads() -> None:
    """Make threads, executor jobs and their callbacks run for the guest of the code behind them.

    Replaces ``threading.Thread.start``, ``ThreadPoolExecutor.submit`` and
    ``Future.add_done_callback`` for the whole process, once (a second
    call changes nothing): a thread started, a job submitted or a
    callback registered while :func:`current` is a guest runs in that
    guest's context, as if it had been started through :func:`run_in`.
    Threads and jobs of code that runs for the owner are started exactly
    as before: a new thread has no guest, and neither has the thread of
    a pool, which is started for nobody.  A callback of such code is
    called through :func:`run_in` as well, for the owner: whoever ends
    or cancels its job calls it, and that can be a guest's code.

    Not covered: a thread started with the low-level ``_thread`` module,
    and work handed to a thread that already runs (module docstring).
    """
    setattr(threading.Thread, "start", _start_for_starter)
    setattr(ThreadPoolExecutor, "submit", _submit_for_submitter)
    setattr(Future, "add_done_callback", _add_done_callback_for_caller)
