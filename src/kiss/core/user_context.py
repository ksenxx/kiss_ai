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
import logging
import sys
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


def log_error(error: object) -> str:
    """Return what the machine's log may say of *error*, met by work on the task at hand.

    Its text for the owner.  For a guest only what kind of error it
    is: the text of an error can quote what it was raised over (the
    answer of a model to what the guest wrote or said, a line of a
    file of theirs), and the log is the machine's.

    Args:
        error: An exception, or what a service reported as its error.
    """
    return str(error) if current() is None else f"<{type(error).__name__} of a guest's task>"


def log_value(value: object) -> object:
    """Return what the machine's log may say of *value*, a field of a provider's answer.

    The value itself for the owner.  For a guest only its type: a
    field that is to hold a number or a fixed code holds whatever the
    provider wrote there, and the log is the machine's.  So it is with
    a field of the request that the guest's page filled in, such as
    the type of an attachment.

    Args:
        value: What the answer, or the request, holds where a number or
            a code belongs.
    """
    return value if current() is None else f"<{type(value).__name__} of a guest's task>"


def log_failure(
    log: logging.Logger, message: str, *args: object, level: int = logging.WARNING,
) -> None:
    """Log that work on the task at hand failed; called while its exception is handled.

    For the owner the message and the traceback, as
    ``log.warning(message, *args, exc_info=True)`` writes them.  For a
    guest the message and what :func:`log_error` says of the
    exception: a traceback ends with the text of the exception and of
    every one it was raised from.

    Args:
        log: The logger of the calling module.
        message: What failed, a ``%`` format string.
        *args: The arguments of *message*.
        level: The level to log at.
    """
    if current() is None:
        log.log(level, message, *args, exc_info=True, stacklevel=2)
    else:
        # The kind of the error is an identifier: no "%" for *args* to fill.
        log.log(level, f"{message}: {log_error(sys.exception())}", *args, stacklevel=2)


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


def quoting_provider[E: BaseException](error: E) -> E:
    """Mark *error* as one whose text holds a provider's own words, and return it.

    The adapter of a model writes most of its errors itself: a stream
    that ended early, a model the caller may not use.  Into some it puts
    what the provider answered (the message of a failed response, the
    body of an HTTP error) or the address the request went to.  Such an
    error is marked where it is made, and :func:`model_error` then
    treats it like an error of the provider's SDK.

    Args:
        error: The error the adapter is about to raise.
    """
    setattr(error, "quotes_provider", True)
    return error


def handed_out(config: dict[str, Any]) -> dict[str, Any]:
    """Return *config*, which hands the caller the address and the key of a custom model.

    A custom model of the machine is its owner's.  The run of a guest
    whom the owner shares it with is handed its configuration, keeps it,
    and builds its models on it later.  So what is lent is noted here,
    where it is handed out, and not where a model is first built on it:
    the owner may have removed the model, or taken the share back, in
    between (``multiuser.model_access.lend``).  Nothing is noted on a
    machine of one user.

    Args:
        config: The configuration, as
            :func:`kiss.core.models.model_info.custom_model_config` and
            :func:`kiss.core.user_config.build_model_config` make it.
    """
    # Here only: this module imports nothing of ``kiss`` when it is loaded.
    from kiss.core import singularity

    private = singularity.module("multiuser.model_access")
    if private is not None:
        private.lend(config)
    return config


def model_error(error: BaseException, model: Any, text: str = "") -> str:
    """Return what the user of the task at hand may read of *error*, which a model call raised.

    The error's text for the owner, and for a guest whose call was made
    with credentials of their own.  A guest's call on a key or a custom
    model that the owner shared is answered for the owner's account:
    what the provider writes of a failure can name the owner's
    organisation, limits and use, and part of the key.  Of such an
    error the guest reads its kind and its HTTP status alone.  That
    holds for whatever is not a :class:`~kiss.core.kiss_error.KISSError`
    (the error of a provider's SDK), and for a ``KISSError`` that is
    marked as holding the provider's words (:func:`quoting_provider`).
    Any other ``KISSError`` is in the daemon's own words (why the guest
    may not use a model, a stream that ended early) and is the guest's
    to read.

    Args:
        error: What the model call raised: the provider's answer, as
            its SDK or the model's adapter reports it.
        model: The model that made the call.  Whose credentials the
            call carried is what is noted on it where it takes them
            (``Model.built_for``), whatever the guest holds by now.
            ``None`` when no model is known: a guest's call then
            counts as made with the owner's credentials, as does one of
            a model the factory did not build.
        text: The error as the caller words it; ``str(error)`` when empty.
    """
    text = text or str(error)
    if current() is None:
        return text
    # Here only: this module imports nothing of ``kiss`` when it is loaded.
    from kiss.core import singularity
    from kiss.core.kiss_error import KISSError

    if isinstance(error, KISSError) and not getattr(error, "quotes_provider", False):
        return text
    private = singularity.module("multiuser.model_access")
    built = getattr(model, "built_for", None)
    if private is not None and not private.on_owners_credentials(built):
        return text
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    answered = f" (HTTP {status})" if isinstance(status, int) and 100 <= status < 600 else ""
    return (
        f"{type(error).__name__}{answered} on a key or an endpoint that the owner of this "
        "machine shared with you; the provider's message is about the owner's account and "
        "is not shown"
    )
