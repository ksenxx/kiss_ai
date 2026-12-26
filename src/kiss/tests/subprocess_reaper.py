# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Pytest plugin that terminates subprocesses tests leave running.

Why
---
A test run once left 529 detached ``muse_auth.daemon`` processes behind:
tests started a daemon through the product's ``subprocess.Popen(...,
start_new_session=True)`` and never stopped it, so every daemon outlived
its test, the pytest process, and eventually the worktree it was started
from.  This plugin makes that impossible to repeat without anyone having
to remember a finalizer.

How
---
Every :class:`subprocess.Popen` constructed after this module is imported
is recorded by wrapping ``Popen.__init__`` (``subprocess.run``,
``check_output``, and asyncio's subprocess transports all build a
``Popen``, so they are covered too).  Each process is attributed to the
innermost *bucket* open at the time it starts:

* the **test** being set up, run or torn down -- swept in
  :func:`pytest_runtest_teardown` after the test's own fixtures and
  ``tearDown`` have run, so a daemon a test forgets is gone before the
  next test starts.  Only processes *nothing references any more* are
  terminated there (see :func:`_sweep_test`): one a shared fixture's
  object started on first use and still holds is that object's to stop,
  and is deferred to the end of the run;
* a **class/module/package/session-scoped fixture** (``setUpClass`` and
  ``setUpModule`` are such fixtures in pytest) while it is being set up,
  for what the thread setting it up starts -- swept by a finalizer that
  runs right after the fixture's own teardown, so a shared server lives
  exactly as long as its fixture;
* the **process** for anything else (conftest import, collection) --
  swept when the outermost session finishes (a nested in-process
  ``pytest.main`` leaves its leftovers to the enclosing test); an
  ``atexit`` sweep of every bucket is the last resort for a run cut
  short by ``pytest.exit`` or Ctrl-C (an interrupted sweep hands its
  processes on to it) and for anything a background thread started
  after that.  A fork child starts with an empty stack and no session:
  its parent's children and sessions are not its own.

A sweep sends ``SIGTERM`` to everything still alive, waits up to
:data:`_TERM_GRACE_SECONDS`, then ``SIGKILL``s the stubborn ones.  A child
that leads its own process group (``start_new_session=True``,
``process_group=0``) is signalled as a group and counts as alive while
*any* member of the group exists, so its descendants die with it even
when the leader itself has already exited (the double-fork daemon
pattern).  A group has no name but its leader's pid, and that number is
the group's only while the leader is this process's unreaped child (the
kernel gives it to nobody else until then): the sweep reaps an exited
leader once its group is empty, and neither probes nor signals the old
group id of a leader something else has reaped.  On Windows
:func:`kiss.core.processes.kill_process_group` terminates the child's
Job Object or process tree instead (``taskkill /F`` knows no graceful
phase there).  Each sweep that had to terminate something reports a
:class:`LeakedSubprocessWarning` naming the test or fixture and the
commands, so the leak can be fixed at its source.

Effects and limits
------------------
A recorded ``Popen`` is referenced until its bucket is swept, so a pipe
the test neither reads nor closes stays open until the test ends
(``subprocess.run`` and ``with Popen(...)`` close theirs).  Processes
created without a ``Popen`` (``os.fork``, ``os.posix_spawn``,
:mod:`multiprocessing`) are not tracked, and a non-leader child's own
children cannot be found from the parent alone.  Neither can what a
group leader left running once the test itself has reaped that leader
(``wait()``, ``subprocess.run``): its pid may be a stranger's group by
then, and nothing tells the two apart.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import gc
import os
import signal
import subprocess
import sys
import threading
import time
import types
import warnings
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from typing import Any

import pytest

from kiss.core.processes import (
    IS_WINDOWS,
    _other_group_members,
    exited_unreaped,
    kill_process_group,
    waitid_exited,
)

_TERM_GRACE_SECONDS = 5.0
_KILL_GRACE_SECONDS = 3.0
_POLL_INTERVAL_SECONDS = 0.02
_FORCE_SIGNAL = getattr(signal, "SIGKILL", signal.SIGTERM)


# slots: ``gc.get_referrers`` then names the entry itself, not a dict; eq=False: an
# entry is compared and hashed by identity, so a sweep collapses duplicates of it.
@dataclass(slots=True, eq=False)
class _Tracked:
    proc: subprocess.Popen[Any]
    # Whether the child leads its own process group (decided once, right
    # after it starts, because a dead leader can no longer be asked).
    leads_group: bool


class Bucket(list[_Tracked]):
    """The processes recorded for one test, fixture or the process.

    A fixture's bucket takes only the launches of the thread that sets the
    fixture up (``thread``): its sweep terminates everything it holds, and
    a child some other thread starts meanwhile (a wider fixture's worker)
    is not the fixture's.  The buckets of tests and of the process
    (``thread`` None) take every thread's: their sweeps spare what is
    still owned.
    """

    __slots__ = ("thread",)

    def __init__(self, thread: int | None = None) -> None:
        super().__init__()
        self.thread = thread


# Innermost bucket last.  The bottom bucket belongs to the process.
_stack: list[Bucket] = [Bucket()]
_stack_lock = threading.Lock()
# The pytest sessions running in this process, outermost first.
_sessions: list[pytest.Session] = []
_BUCKET_KEY: pytest.StashKey[Bucket] = pytest.StashKey()
_original_popen_init = subprocess.Popen.__init__


class LeakedSubprocessWarning(pytest.PytestWarning):
    """A test, fixture or session left subprocesses running and they were terminated."""


def _leads_own_group(proc: subprocess.Popen[Any]) -> bool:
    """Return whether *proc* should be signalled as a whole process group.

    Windows children are always handled by :func:`kill_process_group`
    (Job Object or ``taskkill /T``), which reaches their descendants.
    On POSIX only a child that leads its own group (``start_new_session``
    or ``process_group=0``) is safe to ``killpg``: every other child
    shares *our* group.
    """
    if IS_WINDOWS:  # pragma: no cover — Windows-only branch
        return True
    try:
        return os.getpgid(proc.pid) == proc.pid
    except ProcessLookupError:  # pragma: no cover — the child died before we could ask
        return False


@functools.wraps(_original_popen_init)
def _tracking_popen_init(self: subprocess.Popen[Any], *args: Any, **kwargs: Any) -> None:
    _original_popen_init(self, *args, **kwargs)
    entry = _Tracked(self, _leads_own_group(self))
    thread = threading.get_ident()
    with _stack_lock:
        next(bucket for bucket in reversed(_stack) if bucket.thread in (None, thread)).append(entry)


# Installed at import rather than in ``pytest_configure``: the root
# conftest that registers this plugin is imported *before* configure, and
# a process a conftest starts at import time must be tracked too.  The
# wrapper stays for the life of the process; restoring it would blind an
# outer session whenever a test runs ``pytest.main`` in-process.
subprocess.Popen.__init__ = _tracking_popen_init  # type: ignore[method-assign]


def _forget_parent_after_fork() -> None:
    # The parent's children are not a fork child's to wait for or signal,
    # and a lock another parent thread held at the fork stays held forever;
    # nor are its sessions the child's, which must sweep its own at their end.
    global _stack, _stack_lock, _sessions
    _stack = [Bucket()]
    _stack_lock = threading.Lock()
    _sessions = []


if sys.platform != "win32":
    os.register_at_fork(after_in_child=_forget_parent_after_fork)


def _open_bucket(thread: int | None = None) -> Bucket:
    bucket = Bucket(thread)
    with _stack_lock:
        _stack.append(bucket)
    return bucket


def _close_bucket(bucket: Bucket) -> None:
    """Take *bucket* off the stack, with any bucket a phase cut short left above it.

    Buckets nest: a fixture's setup happens inside a test's setup phase,
    so *bucket* is normally the innermost.  One above it was abandoned (a
    nested session stopped by ``pytest.exit`` skips its test's teardown),
    and its processes join the nearest test's or the process's bucket at
    or below *bucket*, whose sweep spares what is still owned (a fixture's
    spares nothing).  A bucket not on the stack (a fork child's copy of
    its parent's) is left alone.
    """
    with _stack_lock:
        for index in range(len(_stack) - 1, 0, -1):
            if _stack[index] is bucket:
                heir = next(b for b in reversed(_stack[: index + 1]) if b.thread is None)
                for abandoned in _stack[index + 1 :]:
                    heir.extend(abandoned)
                    abandoned.clear()
                del _stack[index:]
                return


def _unreaped(proc: subprocess.Popen[Any]) -> bool:
    """Return whether *proc* is still this process's unreaped child, running or exited (POSIX).

    Only then is its pid the id of the group it leads: once a leader is
    reaped and its group is empty, the kernel may give the number to a
    new process, and the group that one leads or leaves behind is a
    stranger's.  ``waitid`` is asked as well as ``returncode``, which a
    reap that bypassed the ``Popen`` (``os.waitpid``, as asyncio's child
    watchers call it) leaves unset.  A parent can know no more without
    a descriptor held since the child started: after such a reap, a
    later child of this very process that got the same pid passes for
    the leader.
    """
    if proc.returncode is not None:
        return False
    try:
        waitid_exited(proc.pid)
    except ChildProcessError:
        return False
    return True


def _alive(entry: _Tracked) -> bool:
    """Return whether the child, or any member of the group it leads, still exists.

    Nothing is reaped here: an exited child's status stays for whoever
    waits for it (its owner, asyncio's child watcher), and an exited
    leader's pid stays its group's name for as long as the sweep signals
    the group.  A leader something else has reaped (the test's own
    ``wait()``) took the group's name with it (see :func:`_unreaped`):
    whatever runs under that number now is left alone.
    """
    proc = entry.proc
    if IS_WINDOWS:  # descendants die with the Job Object; nothing to reap
        return proc.poll() is None
    if not _unreaped(proc):
        return False
    if not exited_unreaped(proc):
        return True
    return entry.leads_group and _other_group_members(proc.pid)


def _unwaited(entry: _Tracked) -> bool:
    """Return whether nobody has waited for the child yet: it runs, or exited unreaped."""
    return entry.proc.poll() is None if IS_WINDOWS else _unreaped(entry.proc)


@contextlib.contextmanager
def _retried_at_exit_if_interrupted(entries: list[_Tracked]) -> Iterator[None]:
    """Move what *entries* still holds to the process's bucket when the block is interrupted.

    *entries* is the sweep's pending list: a block removes an entry from it
    only once the entry is handed on or reaped, so nothing is lost, and a
    nested block's handover leaves it empty for the enclosing one.  An
    entry interrupted between being copied on and being removed here may
    so be tracked twice; :func:`terminate_leftovers` handles it once.
    """
    try:
        yield
    except BaseException:
        with _stack_lock:
            _stack[0].extend(entries)
            entries.clear()
        raise


def _signal(entry: _Tracked, force: bool) -> None:
    sig = _FORCE_SIGNAL if force else signal.SIGTERM
    proc = entry.proc
    try:
        if not entry.leads_group:
            proc.send_signal(sig)
        elif IS_WINDOWS or _unreaped(proc):  # reaped since the liveness check: not its group's id
            kill_process_group(proc.pid, sig)
    except ProcessLookupError:  # pragma: no cover — exited since the liveness check
        pass
    except OSError:  # pragma: no cover — tree kill refused (Windows, EPERM member)
        # ``send_signal`` is a no-op for an already reaped child and
        # raises ``ProcessLookupError`` for one that died meanwhile.
        try:
            proc.send_signal(sig)
        except ProcessLookupError:
            pass


def _wait_all(entries: list[_Tracked], grace: float) -> None:
    deadline = time.monotonic() + grace
    for entry in entries:
        while _alive(entry) and time.monotonic() < deadline:
            time.sleep(_POLL_INTERVAL_SECONDS)


def _describe(entry: _Tracked) -> str:
    args = str(entry.proc.args)
    if len(args) > 200:
        args = args[:197] + "..."
    suffix = " (still running)" if _alive(entry) else ""
    return f"pid {entry.proc.pid}: {args}{suffix}"


def terminate_leftovers(bucket: list[_Tracked]) -> list[str]:
    """Terminate every process in *bucket* that is still running, reap them all, empty it.

    A sweep interrupted midway (Ctrl-C in a grace period) hands the
    processes to the process's bucket, for the exit sweep to retry.

    Args:
        bucket: Processes recorded for one test, fixture or the process.

    Returns:
        A description of each process that had to be terminated (empty
        when everything had already exited on its own).
    """
    with _retried_at_exit_if_interrupted(bucket):
        alive = [entry for entry in dict.fromkeys(bucket) if _alive(entry)]
        for entry in alive:
            _signal(entry, force=False)
        _wait_all(alive, _TERM_GRACE_SECONDS)
        stubborn = [entry for entry in alive if _alive(entry)]
        for entry in stubborn:
            _signal(entry, force=True)
        _wait_all(stubborn, _KILL_GRACE_SECONDS)
        terminated = [_describe(entry) for entry in alive]
        for entry in bucket:
            entry.proc.poll()  # reaped: nobody else is left to wait for it
    bucket.clear()
    return terminated


def _report(owner: str, terminated: list[str]) -> str:
    return f"{owner} left {len(terminated)} subprocess(es) running; terminated: " + "; ".join(
        terminated
    )


def _warn_about(owner: str, terminated: list[str]) -> None:
    if not terminated:
        return
    # A test that leaves ``simplefilter("error")`` behind must not turn
    # this report into a teardown error; pytest's per-test recorder still
    # receives the warning because only the filters are overridden here.
    with warnings.catch_warnings():
        warnings.simplefilter("always", LeakedSubprocessWarning)
        warnings.warn(_report(owner, terminated), LeakedSubprocessWarning, stacklevel=2)


def _sweep_fixture(bucket: Bucket, owner: str) -> None:
    _warn_about(owner, terminate_leftovers(bucket))


def _owned(entry: _Tracked) -> bool:
    """Return whether anything besides this plugin still references the ``Popen``.

    The garbage collector's referrers are asked, and the frames other
    threads are running: a running function's local variable is no
    object the collector sees (CPython 3.11+), and a worker thread that
    holds the child it started in a local owns it.  This thread's frames
    are ignored: by teardown they are pytest's and this plugin's.  Plain
    loops, not generator expressions, compare against the ``Popen``: a
    generator closing over it would hold it in a cell, a referrer of its own.
    """
    if any(
        referrer is not entry and not isinstance(referrer, types.FrameType)
        for referrer in gc.get_referrers(entry.proc)
    ):
        return True
    this_thread = threading.get_ident()
    for thread, top in sys._current_frames().items():
        frame: types.FrameType | None = None if thread == this_thread else top
        while frame is not None:
            for value in frame.f_locals.values():
                if value is entry.proc:
                    return True
            frame = frame.f_back
    return False


def _sweep_test(bucket: Bucket, owner: str) -> None:
    """Terminate what the test left running *and dropped*; defer what is still owned.

    A ``Popen`` some live object still holds -- a browser driver a
    module-scoped tool started on first use, a server kept in a module
    global -- belongs to that owner and moves to the enclosing bucket, to
    be swept when the run ends if the owner never stops it.  A ``Popen``
    nothing references any more is a leak and is terminated now.  The
    collection first frees the test's garbage (a ``TestCase`` instance in
    a reference cycle, an asyncio transport, ...) so that a process only
    such garbage referenced counts as dropped.  Ownership is decided
    before anything is reaped: an owned child that has exited keeps its
    status for the owner's own wait.  The caller retries *bucket* at exit
    if this is interrupted.
    """
    unwaited = [entry for entry in bucket if _unwaited(entry)]
    if unwaited:
        gc.collect()
    owned = [entry for entry in unwaited if _owned(entry)]
    deferred = [entry for entry in owned if _alive(entry)]
    # not around ``_alive``: its ``ps`` is a ``Popen`` that takes the lock
    with _stack_lock:
        # To the nearest test's bucket (whose sweep asks ownership again) or
        # the process's, never to a fixture's that a nested session runs in:
        # a fixture's sweep spares nothing.
        next(outer for outer in reversed(_stack) if outer.thread is None).extend(deferred)
        bucket[:] = [entry for entry in unwaited if entry not in owned]
    _warn_about(owner, terminate_leftovers(bucket))


def _sweep_buckets(buckets: list[Bucket]) -> list[str]:
    leftovers: list[_Tracked] = []
    with _retried_at_exit_if_interrupted(leftovers):
        with _stack_lock:
            for bucket in buckets:
                leftovers.extend(bucket)
                bucket.clear()
        return terminate_leftovers(leftovers)


def _sweep_at_exit() -> None:
    """Last resort: everything still tracked when the interpreter exits.

    Covers a process a background thread started after the session
    ended, and the test bucket of a run cut short by ``pytest.exit`` or
    Ctrl-C, whose teardown phase never ran.
    """
    terminated = _sweep_buckets(_stack[:])
    if terminated:
        print(_report("subprocess_reaper: the process", terminated), file=sys.stderr)


atexit.register(_sweep_at_exit)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None, object, object]:
    """Open the test's bucket before any of its fixtures run.

    Args:
        item: The test about to be set up.

    Returns:
        Generator required by the pytest hookwrapper protocol.
    """
    item.stash[_BUCKET_KEY] = _open_bucket()
    return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None, object, object]:
    """Terminate what the test left running once all its finalizers ran.

    Args:
        item: The test being torn down.

    Returns:
        Generator required by the pytest hookwrapper protocol.
    """
    try:
        return (yield)
    finally:
        bucket = item.stash.setdefault(_BUCKET_KEY, Bucket())
        # Around the close too: once off the stack, only this scope still reaches it.
        with _retried_at_exit_if_interrupted(bucket):
            _close_bucket(bucket)
            _sweep_test(bucket, f"test {item.nodeid}")


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(
    fixturedef: pytest.FixtureDef[Any], request: pytest.FixtureRequest
) -> Generator[None, object, object]:
    """Give a class/module/package/session fixture its own bucket while it sets up.

    Processes it starts are terminated by a finalizer registered *before*
    the fixture's own teardown, so (finalizers run last-in-first-out)
    they are swept right after the fixture has had its chance to stop
    them cleanly.  Function-scoped fixtures belong to the test's bucket.

    Args:
        fixturedef: The fixture being set up.
        request: The request for it, used to register the finalizer.

    Returns:
        Generator required by the pytest hookwrapper protocol.
    """
    if fixturedef.scope == "function":
        return (yield)
    bucket = _open_bucket(threading.get_ident())
    owner = f"{fixturedef.scope}-scoped fixture {fixturedef.argname!r} ({fixturedef.baseid})"
    request.addfinalizer(functools.partial(_sweep_fixture, bucket, owner))
    try:
        return (yield)
    finally:
        _close_bucket(bucket)


def pytest_sessionstart(session: pytest.Session) -> None:
    """Record the session, so that only the outermost one sweeps the process's bucket.

    It is forgotten at its finish, or at its configuration's cleanup when
    the start was aborted (``pytest.exit`` in a later hook) and no finish runs.

    Args:
        session: The starting session.
    """
    _sessions.append(session)
    session.config.add_cleanup(functools.partial(_forget_session, session))


def _forget_session(session: pytest.Session) -> None:
    if session in _sessions:
        _sessions.remove(session)


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Terminate every process started outside tests that is still alive at the end.

    A nested in-process ``pytest.main`` sweeps nothing here: the
    process's bucket holds what the enclosing session still uses, and
    the nested session's own leftovers sit in the enclosing test's bucket.

    Args:
        session: The finishing session; its terminal writer reports what
            had to be terminated (warnings recorded this late are not
            shown in the summary).
    """
    _forget_session(session)
    if _sessions:
        return
    # Only the bottom bucket: a bucket above it is a test's or fixture's
    # that ``pytest.exit`` left open, swept at interpreter exit.
    terminated = _sweep_buckets(_stack[:1])
    if terminated:
        writer = session.config.get_terminal_writer()
        writer.line("")
        writer.line(_report("subprocess_reaper: the session", terminated), yellow=True)
