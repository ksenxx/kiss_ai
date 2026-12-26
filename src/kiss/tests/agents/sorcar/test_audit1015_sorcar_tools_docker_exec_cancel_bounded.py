# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Real-container regressions: the docker ``Bash`` cancel path is bounded.

Audit 2026-10-15 (docker-fix, second round).  A review of the unified
``DockerManager._exec`` against a real daemon showed four ways the task
thread could still block past its deadline or leak a reaper:

1. The cancel path ran the kill sweep (one ``exec_run``) synchronously
   on the task thread; a daemon slow to answer it held ``Bash`` for as
   long as the sweep took.  The sweep now runs on the reaper thread and
   the task thread waits for it a bounded, sliced time.
2. The reaper was installed only after that sweep, so a forced
   ``ToolCallInterrupted`` landing during the sweep left a start that
   the daemon had delayed past the deadline with nobody to kill it.
   The reaper is installed before any wait.
3. After the stream ended, the task thread polled ``exec_inspect`` for
   the exit code; one inspect blocks as long as the daemon likes and a
   non-null exit code was accepted without rechecking the deadline or
   the stop event.  The worker thread polls now; the task thread only
   waits on the queue in slices.
4. An ``exec_start`` the daemon refused (``409`` for a paused container)
   was treated as an in-flight start: the cancel path installed a reaper
   that polled an exec that never started until the container closed.
   A refusal is recorded and no reaper is kept for it.
5. (audit 2026-11-07, A08 astra-1 / fable-2) A reaper whose ``exec_inspect``
   failed transiently (a dropped daemon connection) while the start was
   still delayed gave up, and the start that then landed ran unwatched.
   Only a ``NotFound`` (the exec or container gone) ends the watch.
6. (audit 2026-11-21, S4/F1) A kill sweep the daemon refused (every exec
   into a paused container is) counted as a sweep that ran: the reaper of
   an exec whose shell had already exited retired, and the background
   children of that shell ran on once the container was unpaused.  The
   reaper retires only after a sweep that ran to its end, or once the
   container is stopped, which leaves nothing to sweep.
7. (audit 2026-11-21, FX07 open item) A Stop raised where the wait for
   the output (``Queue.get``) or for the first sweep (``Event.wait``)
   had just taken its lock left that lock held: the worker never got
   out of its ``put``, the reaper never past ``swept.set()``.  Each
   slice now holds the Stop until it has returned.
8. (audit 2026-11-21, FX44 review) A Stop raised by the wait for the
   first sweep while ``_exec`` cleaned up after an ordinary error (a
   failing output callback) was caught for the retry of the
   cancellation and then dropped: ``Bash`` raised the error, not the
   Stop.  A Stop that cuts the cleanup short is the one raised.
9. (audit S3-3) The reaper waited for the end of a kill sweep however
   long that took, ahead of its watch for a start that comes late.  A
   sweep is an exec nobody attaches to now, given up as one that did not
   run to its end after ``_KILL_SWEEP_S``; the reaper waits for it again
   at its next round and starts no other beside it (review S3-R2).

Each test runs a real exec in a real container; the latency shims
replace a method on the real docker-py client or container object,
exactly as the other timeout tests in this directory do, and the
interrupt is the real ``tool_interrupt.inject_async_exception``.
"""

import functools
import queue
import sys
import threading
import time
import unittest
from types import FrameType
from typing import Any, cast

import docker.errors
import requests

from kiss.agents.sorcar.docker_manager import (
    _EXEC_TOKEN_VAR,
    _KILL_SWEEP_S,
    _KILL_WAIT_S,
    DockerManager,
    _ExecRun,
    kill_tagged_tree_script,
)
from kiss.core import tool_interrupt
from kiss.core.tool_interrupt import ToolCallInterrupted
from kiss.tests.agents.sorcar.docker_test_containers import (
    count_processes_script,
    is_docker_available,
    wait_until_no_process,
)
from kiss.tests.agents.sorcar.test_audit1015_sorcar_tools_docker_stream_start_bounded import (
    _HELD_S,
)


def _run_bash_profiled(
    env: DockerManager, command: str, outcome: dict[str, Any], profile: Any,
    timeout_seconds: int = 30,
) -> None:
    """Thread body: run ``env.Bash`` under *profile* (``sys.setprofile``), record the outcome."""
    sys.setprofile(profile)
    try:
        outcome["result"] = env.Bash(command, "stopped", timeout_seconds=timeout_seconds)
    except BaseException as exc:
        outcome["error"] = exc
    finally:
        sys.setprofile(None)


def _stop_at_worker_start(frame: FrameType, event: str, arg: Any) -> None:
    """Profile hook: inject the task Stop as the exec worker's ``Thread.start()`` returns.

    The start is made with the Stop held back, which is raised as that hold ends.
    """
    held = frame.f_back
    if (
        event == "return" and frame.f_code is threading.Thread.start.__code__
        and held is not None and held.f_code is tool_interrupt.call_without_injection.__code__
        and cast(FrameType, held.f_back).f_code is DockerManager._exec.__code__
    ):
        sys.setprofile(None)
        tool_interrupt.inject_async_exception(threading.get_ident(), KeyboardInterrupt)


def _stop_inside_cancel(frame: FrameType, event: str, arg: Any) -> None:
    """Profile hook: inject the task Stop once the run is marked cancelled, before its reaper."""
    if event == "return" and frame.f_code is _ExecRun._mark_cancelled.__code__ and arg:
        sys.setprofile(None)
        tool_interrupt.inject_async_exception(threading.get_ident(), KeyboardInterrupt)


def _stop_as_a_wait_takes_its_lock(
    wait: Any, frame: FrameType, event: str, arg: Any,
    stop: type[BaseException] = KeyboardInterrupt, then: Any = None,
) -> None:
    """Profile hook: inject *stop* where *wait* (``Queue.get``, ``Event.wait``) has its lock.

    ``Condition.__enter__`` has just returned to *wait* with the lock, ahead
    of the ``with`` block that releases it (CPython gh-74174).  A second
    passes first, so whoever publishes for the wait (the worker its output,
    the reaper its first sweep) is waiting for that lock by then.  The
    event ``Thread.start()`` waits on is not one of the exec's: a wait
    called from ``threading`` itself is skipped, which also covers the
    original ``start`` that ``inherit_in_threads``' wrapper calls.  *then* is
    the profile hook that takes over, for a second Stop.
    """
    waiter = frame.f_back
    if (
        event == "return" and frame.f_code is threading.Condition.__enter__.__code__
        and waiter is not None and waiter.f_code is wait.__code__
        and cast(FrameType, waiter.f_back).f_code.co_filename != threading.__file__
    ):
        sys.setprofile(then)
        time.sleep(1)
        tool_interrupt.inject_async_exception(threading.get_ident(), stop)


class _Held:
    """One daemon call a shim holds until the test lets it go.

    A test sees the call arrive (``entered``, made by ``thread``), lets
    it go ahead (``release``; it goes by itself after *seconds*) and sees
    the real call come back (``returned``), instead of guessing each from
    the clock.
    """

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.entered = threading.Event()
        self.release = threading.Event()
        self.returned = threading.Event()
        self.thread: threading.Thread | None = None  # the thread that made the held call

    def hold(self) -> None:
        """Shim side, on the calling thread: note the arrival and wait for the release."""
        self.thread = threading.current_thread()
        self.entered.set()
        self.release.wait(self.seconds)


class _WatchedExec:
    """Shims on *api* that act on one exec only: the first token-tagged one created from now on.

    That is the exec of the command the test runs next.  The reaper of
    an earlier command outlives its ``Bash`` call: it keeps polling
    ``exec_inspect`` and sweeping through ``exec_create`` and a detached
    ``exec_start`` on the same ``api`` object, and the previous test's
    last reaper is still at it when this test's shims go in
    (deterministic for the sweep that follows a timed-out ``sleep 1.1``;
    wider on a loaded machine, where the polls back off up to 5 s).  A
    shim that acted on its first call, whoever made it, was spent by
    that reaper: the delay or the pause meant for this test's start,
    kill sweep or exit-code fetch never happened, or the Stop fired
    before the output was queued.  A sweep carries no token of its own
    and its exec has its own id, so neither is taken for the watched
    exec; a sweep is the watched exec's when its script names the token.
    """

    def __init__(self, api: Any) -> None:
        self.exec_id = ""  # the watched exec, once its real create has answered
        self.token = ""
        self.start: _Held | None = None  # holds the watched exec's start
        self.sweep: _Held | None = None  # holds the watched exec's first kill sweep
        self.paused: Any = None  # the container paused around the real start, if any
        self.refusal: BaseException | None = None  # what the real start raised
        self._api = api
        self._real_create, self._real_start = api.exec_create, api.exec_start
        api.exec_create, api.exec_start = self._exec_create, self._exec_start

    def hold_start(self, seconds: float = _HELD_S, paused: Any = None) -> _Held:
        """Hold the watched exec's ``exec_start`` until released, *seconds* at most.

        *paused* is a container to pause around the real start, which
        the daemon then refuses (``409``).
        """
        self.start, self.paused = _Held(seconds), paused
        return self.start

    def hold_sweep(self, seconds: float = _HELD_S) -> _Held:
        """Hold the watched exec's first kill sweep (its ``exec_create``) the same way."""
        self.sweep = _Held(seconds)
        return self.sweep

    def settle(self) -> None:
        """Let the held calls go, wait for the real calls to come back and take the shims out."""
        holds = [held for held in (self.start, self.sweep) if held is not None]
        for held in holds:
            held.release.set()
        for held in holds:
            if held.entered.is_set():
                held.returned.wait(_HELD_S)
        for name in ("exec_create", "exec_start"):
            vars(self._api).pop(name, None)

    def _exec_create(self, container: Any, cmd: Any, *args: Any, **kwargs: Any) -> Any:
        held = self.sweep
        if held is None or held.entered.is_set() or not self.token or self.token not in str(cmd):
            resp = self._real_create(container, cmd, *args, **kwargs)
            token = (kwargs.get("environment") or {}).get(_EXEC_TOKEN_VAR)
            if token and not self.exec_id:
                self.exec_id, self.token = resp["Id"], token
            return resp
        held.hold()
        try:
            return self._real_create(container, cmd, *args, **kwargs)
        finally:
            held.returned.set()

    def _exec_start(self, exec_id: str, *args: Any, **kwargs: Any) -> Any:
        held = self.start
        if held is None or exec_id != self.exec_id:
            return self._real_start(exec_id, *args, **kwargs)
        held.hold()
        if self.paused is not None:
            self.paused.pause()
        try:
            return self._real_start(exec_id, *args, **kwargs)
        except BaseException as exc:
            self.refusal = exc
            raise
        finally:
            if self.paused is not None:
                self.paused.unpause()
            held.returned.set()


def _interrupt_in_the_kill_wait(sweep: _Held, frame: FrameType, event: str, arg: Any) -> None:
    """Profile hook: force a tool-call interrupt on this thread as it waits for its kill sweep.

    The thread enters a slice of ``cancel()``'s wait for the first
    sweep.  It is kept here until that sweep, the reaper's, has arrived
    at the ``exec_create`` the shim holds, and raises the interrupt
    itself as the slice ends: no other thread guesses where it is.
    """
    del arg
    slice_of = frame.f_back
    if (
        event == "call" and frame.f_code is threading.Event.wait.__code__
        and slice_of is not None
        and slice_of.f_code is tool_interrupt.call_without_injection.__code__
        and cast(FrameType, slice_of.f_back).f_code is _ExecRun.cancel.__code__
    ):
        sys.setprofile(None)
        if sweep.entered.wait(_HELD_S):
            tool_interrupt.inject_async_exception(threading.get_ident(), ToolCallInterrupted)


class _StopOnceOutputIsQueued(threading.Event):
    """A stop event that fires, during the task thread's check, once the output is queued.

    A two-way handoff with the worker.  ``is_set()`` answers False until
    the worker has arrived at the held ``exec_start`` (*start*).  The
    check that finds it there lets the start go, so the command prints
    only while the task thread is inside this check and not in a queue
    slice, and waits for ``output_queued`` (set by the ``exec_inspect``
    shim, which the worker reaches only after it queued every piece of
    the command's output) before it answers True.  The Stop therefore
    lands between two queue slices with the output still sitting in the
    queue, the interleaving a loaded host produced by chance.
    ``handed_over`` tells whether the output was queued in time.
    """

    def __init__(self, start: _Held) -> None:
        super().__init__()
        self.start = start
        self.output_queued = threading.Event()
        self.handed_over = False

    def is_set(self) -> bool:
        if not self.start.entered.is_set():
            return False
        self.start.release.set()
        self.handed_over = self.output_queued.wait(_HELD_S)
        return True


@unittest.skipUnless(is_docker_available(), "Docker daemon is not running")
class TestExecCancelBounded(unittest.TestCase):
    """Timeout, Stop and a refused start never block or leak past the deadline."""

    env: DockerManager

    @classmethod
    def setUpClass(cls) -> None:
        cls.env = DockerManager("python:3.11-slim")
        cls.env.open()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.close()

    def setUp(self) -> None:
        self.api = cast(Any, self.env.client.api)
        self.container = cast(Any, self.env.container)
        self.watched: _WatchedExec | None = None

    def tearDown(self) -> None:
        self.env.stop_event = None
        self._end_watch()

    def _wait_until_no_process(self, needle_head: str, needle_tail: str) -> None:
        """Fail unless no process of the container matches the needle within 20 s."""
        count = wait_until_no_process(self.env, needle_head, needle_tail)
        self.assertEqual(count, "0", "command still running in the container")

    def _watch_next_exec(self) -> _WatchedExec:
        """The watch for the exec the next ``Bash`` creates, begun by the first call.

        Every shim of a test acts on that exec only (:class:`_WatchedExec`).
        """
        if self.watched is None:
            self.watched = _WatchedExec(self.api)
        return self.watched

    def _end_watch(self) -> None:
        """Settle the watch and take every shim out; the next watch begins anew.

        The held calls are let go and have come back before the shims
        go, so none pauses the container or starts its exec under the
        next test.
        """
        if self.watched is not None:
            self.watched.settle()
            self.watched = None
        for name in ("exec_create", "exec_start", "exec_inspect"):
            vars(self.api).pop(name, None)

    def _assert_exec_threads_end(self, watched: _WatchedExec, seconds: float) -> None:
        """The worker and the reapers of the watched exec, and no other thread, end in *seconds*.

        Asked once ``Bash`` has returned: a run starts no thread later.
        """
        names = {f"docker-exec-{kind}-{watched.token[:8]}" for kind in ("worker", "reaper")}
        left = [thread for thread in threading.enumerate() if thread.name in names]
        deadline = time.monotonic() + seconds
        for thread in left:
            thread.join(max(0.0, deadline - time.monotonic()))
        self.assertEqual([thread.name for thread in left if thread.is_alive()], [])

    def _slow_exec_inspect(self, seconds: float, stop: threading.Event | None = None) -> None:
        """Delay the first ``exec_inspect`` of the next ``Bash`` exec by *seconds*.

        *stop* is set first when given.
        """
        real_exec_inspect = self.api.exec_inspect
        first_call = threading.Event()

        def delayed_exec_inspect(exec_id: str, *args: Any, **kwargs: Any) -> Any:
            if exec_id == watched.exec_id and not first_call.is_set():
                first_call.set()
                if stop is not None:
                    stop.set()
                time.sleep(seconds)
            return real_exec_inspect(exec_id, *args, **kwargs)

        watched = self._watch_next_exec()
        self.api.exec_inspect = delayed_exec_inspect

    def _dropped_reaper_inspect(self) -> None:
        """Make the reaper's first ``exec_inspect`` of the watched exec a dropped connection.

        ``self.reaper_inspect_failed`` is set once it did.
        """
        real_exec_inspect = self.api.exec_inspect
        failed = threading.Event()
        self.reaper_inspect_failed = failed

        def dropped_exec_inspect(exec_id: str, *args: Any, **kwargs: Any) -> Any:
            if (
                exec_id == watched.exec_id and not failed.is_set()
                and threading.current_thread().name.startswith("docker-exec-reaper-")
            ):
                failed.set()
                raise requests.exceptions.ConnectionError("connection reset by the daemon")
            return real_exec_inspect(exec_id, *args, **kwargs)

        watched = self._watch_next_exec()
        self.api.exec_inspect = dropped_exec_inspect

    def _wait_until_exec_finished(self, exec_id: str) -> None:
        """Poll ``exec_inspect`` until *exec_id* has had a pid and is no longer running."""
        deadline = time.monotonic() + 20
        info: dict[str, Any] = {}
        while time.monotonic() < deadline:
            info = self.api.exec_inspect(exec_id)
            if info.get("Pid") and not info.get("Running"):
                return
            time.sleep(0.2)
        self.fail(f"the delayed exec did not start and die: {info}")

    def test_timeout_returns_before_a_slow_kill_sweep_finishes(self) -> None:
        """(1) A kill sweep the daemon withholds does not hold ``Bash`` past its deadline."""
        self._watch_next_exec().hold_sweep(5)
        start = time.monotonic()
        result = self.env.Bash("sleep 60", "hang", timeout_seconds=1)
        elapsed = time.monotonic() - start
        self.assertIn("timed out", result)
        self.assertLess(elapsed, 4.5)  # returned while the 5 s sweep was still pending
        self._wait_until_no_process("sle", "ep 60")  # the sweep still happened

    def test_forced_interrupt_during_the_kill_still_reaps_a_delayed_start(self) -> None:
        """(2) A Stop forced during the kill leaves a reaper behind for a start delayed past it."""
        watched = self._watch_next_exec()
        start, sweep = watched.hold_start(), watched.hold_sweep()
        outcome: dict[str, Any] = {}
        # The deadline passes at 1 s under the held start.  The thread
        # raises the interrupt itself, in its wait for the held sweep.
        profile = functools.partial(_interrupt_in_the_kill_wait, sweep)
        thread = threading.Thread(
            target=_run_bash_profiled, args=(self.env, "sleep 47", outcome, profile, 1),
        )
        thread.start()
        try:
            thread.join(_HELD_S)
            self.assertFalse(thread.is_alive())
            self.assertIsInstance(outcome.get("error"), ToolCallInterrupted, outcome)
            self.assertIsNotNone(sweep.thread, "no kill sweep had begun")
            assert sweep.thread is not None
            self.assertTrue(sweep.thread.is_alive(), "the interrupt left no reaper")
            self.assertFalse(sweep.returned.is_set())  # interrupted under a sweep still held
            self.assertFalse(start.returned.is_set())  # and ahead of the delayed start
        finally:
            sweep.release.set()
            start.release.set()
            thread.join(_HELD_S)
        # The interrupt's retried cancellation may start a second reaper
        # thread, which exits at once (the first holds the claim and
        # sweeps): within a moment the run has at most one.
        name = f"docker-exec-reaper-{watched.token[:8]}"
        deadline = time.monotonic() + 2
        reapers = [t.name for t in threading.enumerate() if t.name == name]
        while len(reapers) > 1 and time.monotonic() < deadline:
            time.sleep(0.05)
            reapers = [t.name for t in threading.enumerate() if t.name == name]
        self.assertLessEqual(len(reapers), 1, reapers)
        # ``Bash`` was interrupted while the start was still held; a
        # process count taken then would be 0 without proving anything.
        # Wait for the late start to have happened, then for the daemon
        # to report that exec as started and finished (it would run 47 s
        # unless the reaper killed it), then for its tree.
        self.assertTrue(start.returned.wait(_HELD_S), "the delayed exec_start never returned")
        self._wait_until_exec_finished(watched.exec_id)
        self._wait_until_no_process("sle", "ep 47")

    def test_a_dropped_inspect_does_not_end_the_reaper_of_a_delayed_start(self) -> None:
        """(5) The reaper outlives a transient inspect failure and kills the start landing later."""
        watched = self._watch_next_exec()
        start = watched.hold_start(3)
        self._dropped_reaper_inspect()
        result = self.env.Bash("sleep 47", "hang", timeout_seconds=1)
        self.assertIn("timed out", result)
        self.assertTrue(self.reaper_inspect_failed.wait(10), "the reaper never inspected the exec")
        self.assertTrue(start.returned.wait(10), "the delayed exec_start never returned")
        self._wait_until_exec_finished(watched.exec_id)
        self._wait_until_no_process("sle", "ep 47")

    def _stop_once_output_arrives(self, text: str) -> None:
        """Stream callback: fire the task Stop as soon as the command has printed."""
        del text
        self.stop_armed_at = time.monotonic()
        self.stop.set()

    def _fail_on_output(self, text: str) -> None:
        """Stream callback: an ordinary error on the task thread once the command has printed."""
        raise ValueError(f"cannot show {text!r}")

    def _pause_then_stop(self, text: str) -> None:
        """Stream callback: once the exec's shell has exited, pause the container and stop."""
        del text
        if not self.stop.is_set():
            self._wait_until_exec_finished(self._watch_next_exec().exec_id)
            self.container.pause()
            self.stop.set()

    def test_a_sweep_a_paused_container_refused_is_repeated_after_the_unpause(self) -> None:
        """(6) The reaper of a finished exec sweeps again once the paused container runs.

        The shell has exited and left ``sleep 49`` behind; the container
        is paused when the Stop arrives, so the daemon refuses both of
        the reaper's sweeps.  The container stays paused for 2 s more,
        long after the old reaper had taken the second refusal for a
        sweep and retired; unpaused, the child must still be killed,
        and the reaper must end once it is.
        """
        self._watch_next_exec()
        self.stop = threading.Event()
        self.env.stop_event = self.stop
        self.env.stream_callback = self._pause_then_stop
        try:
            result = self.env.Bash("sleep 49 & echo started", "orphan, paused", timeout_seconds=30)
            self.assertIn("Killed: the task was stopped.", result)
            time.sleep(2)
        finally:
            self.env.stream_callback = None
            self.env.stop_event = None
            if self.api.inspect_container(self.container.id)["State"]["Paused"]:
                self.container.unpause()
        self._wait_until_no_process("sle", "ep 49")
        reaper = f"docker-exec-reaper-{self._watch_next_exec().token[:8]}"
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and any(t.name == reaper for t in threading.enumerate()):
            time.sleep(0.1)
        self.assertNotIn(reaper, [t.name for t in threading.enumerate()])

    def test_a_failed_sweep_is_repeated_until_the_container_is_stopped(self) -> None:
        """(6) A sweep that failed in a running container is no sweep; a stopped container ends it.

        ``/bin/sh``, which runs the sweep, fails in this test's own
        container: every sweep exits 1 and has killed nothing.  The
        reaper keeps at it while the container runs, and ends once the
        container is stopped: its processes are gone with it, and no
        sweep ever runs there again.
        """
        env = DockerManager("python:3.11-slim", workdir="/tmp", mount_shared_volume=False)
        env.open()
        self.addCleanup(env.close)
        env.Bash("ln -sf /bin/false /bin/sh", "make every sweep fail")
        self.stop = threading.Event()
        env.stop_event = self.stop
        env.stream_callback = self._stop_once_output_arrives
        before = set(threading.enumerate())
        result = env.Bash("sleep 48 & echo started", "orphan, failed sweeps", timeout_seconds=30)
        self.assertIn("Killed: the task was stopped.", result)
        reapers = [
            thread for thread in threading.enumerate()
            if thread not in before and thread.name.startswith("docker-exec-reaper-")
        ]
        self.assertEqual(len(reapers), 1, reapers)
        time.sleep(3)  # past the 2 s the daemon may hold the inspect of the exited shell
        self.assertTrue(reapers[0].is_alive(), "the reaper took a failed sweep for a sweep")
        cast(Any, env.container).kill()
        reapers[0].join(timeout=15)
        self.assertFalse(reapers[0].is_alive(), "the reaper outlived its container's processes")

    def _lose_sweep_start_answers(self) -> None:
        """Let the daemon start every detached exec (a kill sweep) and lose its answer."""
        real_exec_start = self.api.exec_start

        def unanswered_exec_start(exec_id: str, *args: Any, **kwargs: Any) -> Any:
            stream = real_exec_start(exec_id, *args, **kwargs)
            if kwargs.get("detach"):
                raise ConnectionError("the answer to the start was lost")
            return stream

        self.api.exec_start = unanswered_exec_start

    def _assert_stalled_sweeps_stay_two(self, lost_answers: bool) -> None:
        """The sweeps of one timed-out command, in a container whose sweeps do not end.

        ``/bin/sh``, which runs the sweep, sleeps in this test's own
        container while ``/hang`` exists, and the daemon starts the
        command 13 s late.  The reaper is back at its watch within
        ``_KILL_SWEEP_S`` of its first sweep, which stays the only one
        until the exec has started; the one sweep begun on that news
        joins it and no third follows in the rounds after (one more per
        round piled up, review S3-R2).  Once the second has ended
        (killed, the shell working again) the next sweeps kill the
        command and the reaper retires while the first is still stalled.
        """
        env = DockerManager("python:3.11-slim", workdir="/tmp", mount_shared_volume=False)
        env.open()
        self.addCleanup(env.close)
        env.Bash(
            "printf '#!/bin/bash\\n[ -e /hang ] && exec sleep 143\\nexec %s \"$@\"\\n'"
            ' "$(readlink -f /bin/sh)" > /bin/hang && chmod +x /bin/hang'
            " && touch /hang && ln -sf /bin/hang /bin/sh",
            "make every sweep hang",
        )
        self.api = cast(Any, env.client.api)  # the shims go on this container's client
        if lost_answers:
            self._lose_sweep_start_answers()
        start = self._watch_next_exec().hold_start(13)
        before = set(threading.enumerate())
        result = env.Bash("sleep 480", "late start, hung sweeps", timeout_seconds=1)
        self.assertIn("timed out", result)
        (reaper,) = (
            thread
            for thread in threading.enumerate()
            if thread not in before and thread.name.startswith("docker-exec-reaper-")
        )
        count_sweeps = count_processes_script("sle", "ep 143")
        sweeps: list[str] = []
        deadline = time.monotonic() + 3 * _KILL_SWEEP_S + 3
        while time.monotonic() < deadline:
            sweeps.append(env.Bash(count_sweeps, "count the sweeps").strip().splitlines()[-1])
            time.sleep(0.5)
        self.assertEqual(set(sweeps), {"1", "2"}, sweeps)
        self.assertTrue(start.returned.is_set(), "the delayed exec_start never returned")
        env.Bash(
            "rm /hang; newest=0; for d in /proc/[0-9]*; do"
            " case \"$(tr '\\0' ' ' < $d/cmdline 2>/dev/null)\" in"
            ' *"sle""ep 143"*) [ "${d#/proc/}" -gt "$newest" ] && newest="${d#/proc/}";;'
            ' esac; done; kill -9 "$newest"',
            "end the newer hung sweep",
        )
        reaper.join(timeout=30)
        self.assertFalse(reaper.is_alive(), "the reaper did not sweep again after the hung sweep")
        late = env.Bash(count_processes_script("sle", "ep 480"), "count the late command")
        self.assertEqual(late.strip().splitlines()[-1], "0")
        stalled = env.Bash(count_sweeps, "count the sweeps")
        self.assertEqual(stalled.strip().splitlines()[-1], "1")

    def test_a_sweep_stalled_before_a_late_start_is_joined_by_one_that_kills_it(self) -> None:
        """(9) A sweep that does not end is waited for; the exec's start gets one more (S3-RR3)."""
        self._assert_stalled_sweeps_stay_two(lost_answers=False)

    def test_sweeps_whose_start_went_unanswered_are_not_started_over(self) -> None:
        """(9b) A sweep the daemon started stays the run's sweep though no answer came (S3-RR2)."""
        self._assert_stalled_sweeps_stay_two(lost_answers=True)

    def test_timeout_wins_over_a_slow_exit_code_inspect(self) -> None:
        """(3) A deadline that expires while the exit code is awaited is a timeout.

        ``echo done`` finishes within milliseconds of starting; the 3 s
        deadline leaves room for a busy daemon's startup latency and is
        still well inside the 6 s the first inspect takes.
        """
        self._slow_exec_inspect(6)
        start = time.monotonic()
        result = self.env.Bash("echo done", "finished before its exit code", timeout_seconds=3)
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 5.5)
        self.assertIn("timed out", result)
        self.assertIn("done", result)

    def test_stop_wins_over_a_slow_exit_code_inspect(self) -> None:
        """(3) A Stop that lands while the exit code is awaited ends the command."""
        self._slow_exec_inspect(3)
        self.stop = threading.Event()
        self.stop_armed_at = 0.0
        self.env.stop_event = self.stop
        self.env.stream_callback = self._stop_once_output_arrives
        try:
            result = self.env.Bash("echo done", "finished before its exit code", timeout_seconds=30)
        finally:
            self.env.stream_callback = None
        elapsed = time.monotonic() - self.stop_armed_at
        self.assertLess(elapsed, 2.5)
        self.assertIn("Killed: the task was stopped.", result)
        self.assertIn("done", result)

    def test_stop_during_the_final_inspect_wins_over_the_exit_code(self) -> None:
        """(3) A Stop set while the worker fetches the exit code beats the exit code.

        The Stop is set inside the inspect that fetches ``echo done``'s
        exit code, 0.1 s before it answers: the task thread is already
        waiting on the queue and the worker's final item lands in that
        same slice.  A verdict taken from "the worker finished" instead
        of from the stop event returned ``done`` as a success.
        """
        self.stop = threading.Event()
        self.env.stop_event = self.stop
        for _ in range(3):
            self.stop.clear()
            self._slow_exec_inspect(0.1, stop=self.stop)
            result = self.env.Bash("echo done", "stopped as it finishes", timeout_seconds=30)
            self.assertIn("Killed: the task was stopped.", result)
            self.assertIn("done", result)
            # The next round watches its own exec and shims the real methods again.
            self._end_watch()

    def test_stop_between_two_slices_keeps_the_output_already_queued(self) -> None:
        """(3) Output the worker queued before a Stop landed is part of the result.

        ``exec_start`` is held until a stop check of the task thread
        finds it held; that check lets it go and answers only once the
        worker has queued ``done`` and moved on to the exit code, so no
        queue slice can have taken ``done`` before the Stop.  The wait
        used to end right there, leaving ``done`` in the queue: the
        result was a bare ``Killed: the task was stopped.`` (the
        2026-10-15 full run hit this interleaving under load).
        """
        watched = self._watch_next_exec()
        stop = _StopOnceOutputIsQueued(watched.hold_start())
        self.env.stop_event = stop
        real_exec_inspect = self.api.exec_inspect

        def exec_inspect_after_output(exec_id: str, *args: Any, **kwargs: Any) -> Any:
            if exec_id == watched.exec_id:
                stop.output_queued.set()
            return real_exec_inspect(exec_id, *args, **kwargs)

        self.api.exec_inspect = exec_inspect_after_output
        result = self.env.Bash("echo done", "stopped between slices", timeout_seconds=30)
        self.assertTrue(stop.start.release.is_set(), "no stop check found the start held")
        self.assertTrue(stop.handed_over, "the output was not queued during the stop check")
        self.assertIn("Killed: the task was stopped.", result)
        self.assertIn("done", result)

    def test_a_command_that_outlives_its_deadline_is_always_a_timeout(self) -> None:
        """(3) ``sleep 1.1`` under a 1 s deadline reports the timeout, however the wait ends.

        The verdict must come from the clock, not from whether the
        worker's final item happened to be taken: a task thread held
        between its deadline check and the queue wait once accepted the
        exit code of a command that finished after the deadline.
        """
        for _ in range(5):
            start = time.monotonic()
            result = self.env.Bash("sleep 1.1", "just past the deadline", timeout_seconds=1)
            elapsed = time.monotonic() - start
            self.assertIn("timed out", result)
            self.assertLess(elapsed, 1 + _KILL_WAIT_S + 1)

    def _assert_stop_kills_the_command(
        self, profile: Any, marker: str, sleep: str,
        raised: type[BaseException] = KeyboardInterrupt,
    ) -> None:
        """Run a command whose side effect lands at 3 s; a Stop placed by *profile* must prevent it.

        The Stop is the real injected exception; ``Bash`` must propagate
        it as *raised*, and neither the command (``sleep <sleep>`` after
        the marker) nor its side effect may outlive the call.
        """
        outcome: dict[str, Any] = {}
        command = f"printf ready; sleep 3; touch /tmp/{marker}; sleep {sleep}"
        thread = threading.Thread(
            target=_run_bash_profiled, args=(self.env, command, outcome, profile),
        )
        thread.start()
        thread.join(30)
        # The checks below run their own commands: no Stop for them.
        self.env.stop_event = None
        self.env.stream_callback = None
        self.assertFalse(thread.is_alive())
        self.assertIs(type(outcome.get("error")), raised, outcome)
        self._wait_until_no_process("sle", "ep " + sleep)
        present = self.env.Bash(f"test -e /tmp/{marker} && echo present || echo absent", "")
        self.assertEqual(present.strip(), "absent", "the command's side effect outlived the Stop")

    def test_stop_as_the_worker_starts_still_kills_the_command(self) -> None:
        """A Stop landing as the worker's ``Thread.start()`` returns cancels the exec.

        The worker was started before ``_exec`` entered its protected
        region, so a Stop delivered right there propagated without
        ``run.cancel()``: the worker went on to create and start the
        exec, which ran to completion with its side effects.
        """
        self._assert_stop_kills_the_command(_stop_at_worker_start, "s11-start-marker", "45")

    def test_stop_inside_the_cancellation_still_installs_the_reaper(self) -> None:
        """A Stop landing inside ``cancel()`` after the mark, before the reaper, is retried.

        The task Stop fires once the command has printed; the verdict's
        ``run.cancel()`` marks the run cancelled and a second injection
        lands before the reaper thread is started.  ``cancelled`` alone
        kills nothing: the exec kept running until the cancellation was
        retried by the handler.
        """
        self.stop = threading.Event()
        self.env.stop_event = self.stop
        self.env.stream_callback = self._stop_once_output_arrives
        self._assert_stop_kills_the_command(_stop_inside_cancel, "s11-reaper-marker", "46")

    def test_stop_as_a_wait_takes_its_lock_strands_neither_worker_nor_reaper(self) -> None:
        """(7) A Stop landing as the output wait or the kill wait takes its lock leaves it free.

        The output wait is the first thing ``_exec`` does; the kill wait
        is reached through the task Stop that fires once the command has
        printed.  Raised right there, the injected Stop left the lock
        held: the worker stayed in ``put`` with its thread and the exec's
        connection, or the reaper in ``swept.set()``, ahead of the watch
        that kills a start the daemon delayed.
        """
        for wait, marker in ((queue.Queue.get, "output"), (threading.Event.wait, "sweep")):
            with self.subTest(wait=wait.__qualname__):
                self.stop = threading.Event()
                self.env.stop_event = self.stop
                self.env.stream_callback = self._stop_once_output_arrives
                before = set(threading.enumerate())
                profile = functools.partial(_stop_as_a_wait_takes_its_lock, wait)
                self._assert_stop_kills_the_command(profile, f"s44-{marker}-marker", "44")
                left = [
                    thread for thread in threading.enumerate()
                    if thread not in before and thread.name.startswith("docker-exec-")
                ]
                for thread in left:
                    thread.join(15)
                self.assertEqual([thread.name for thread in left if thread.is_alive()], [])

    def test_stop_cutting_the_cleanup_short_is_raised_unless_a_task_stop_began_it(self) -> None:
        """(8) A Stop raised by the kill wait of ``_exec``'s cleanup is not dropped.

        The cleanup begins for an ordinary error (the output callback
        fails on the task thread) or for the task Stop (raised by the
        output wait), and a Stop lands in its wait for the first sweep.
        The handler retried the cancellation and then raised what it had
        begun for: after an error, the Stop was gone.  The task Stop
        still outranks the tool call's that follows it.
        """
        for begun_by, cut, raised in (
            (ValueError, KeyboardInterrupt, KeyboardInterrupt),
            (ValueError, ToolCallInterrupted, ToolCallInterrupted),
            (KeyboardInterrupt, ToolCallInterrupted, KeyboardInterrupt),
        ):
            with self.subTest(begun_by=begun_by.__name__, cut=cut.__name__):
                profile = functools.partial(
                    _stop_as_a_wait_takes_its_lock, threading.Event.wait, stop=cut,
                )
                if begun_by is ValueError:
                    self.env.stream_callback = self._fail_on_output
                else:
                    profile = functools.partial(
                        _stop_as_a_wait_takes_its_lock, queue.Queue.get, then=profile,
                    )
                marker = f"s44b-{begun_by.__name__}-{cut.__name__}-marker"
                self._assert_stop_kills_the_command(profile, marker, "43", raised)

    def test_refused_start_creates_no_reaper(self) -> None:
        """(4) An ``exec_start`` the daemon rejects is propagated and leaves no reaper thread."""
        for _ in range(3):
            watched = self._watch_next_exec()
            watched.hold_start(0, paused=self.container)
            with self.assertRaises(docker.errors.APIError) as raised:
                self.env.Bash("echo never", "refused start", timeout_seconds=10)
            self.assertEqual(raised.exception.status_code, 409)
            self.assertIsInstance(watched.refusal, docker.errors.APIError)  # of this exec's start
            self._assert_exec_threads_end(watched, 5)
            self._end_watch()
        self.assertEqual(self.env.Bash("echo back", "container works").strip(), "back")

    def test_refusal_after_a_timeout_ends_the_reaper(self) -> None:
        """(4) A reaper installed before the refusal arrived exits once it does."""
        watched = self._watch_next_exec()
        start = watched.hold_start(paused=self.container)
        result = self.env.Bash("sleep 48", "refused after the deadline", timeout_seconds=1)
        self.assertIn("timed out", result)
        # The start is still held: its reaper watches for it.
        self.assertFalse(start.returned.is_set())
        reaper = f"docker-exec-reaper-{watched.token[:8]}"
        self.assertIn(reaper, [thread.name for thread in threading.enumerate()])
        start.release.set()
        self.assertTrue(start.returned.wait(_HELD_S), "the held start did not come back")
        self.assertEqual(cast(Any, watched.refusal).status_code, 409, watched.refusal)
        self._assert_exec_threads_end(watched, 15)


class _RecordedApi:
    """Stands in for the docker-py client and container in the shims' own test: a call record."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    def exec_create(self, container: str, cmd: Any, **kwargs: Any) -> dict[str, str]:
        del container, kwargs
        self.calls.append(("exec_create", str(cmd)))
        return {"Id": f"exec-{len(self.calls)}"}

    def exec_start(self, exec_id: str, **kwargs: Any) -> str:
        del kwargs
        self.calls.append(("exec_start", exec_id))
        return f"stream of {exec_id}"

    def pause(self) -> None:
        self.calls.append(("pause",))

    def unpause(self) -> None:
        self.calls.append(("unpause",))


class TestWatchedExecMatching(unittest.TestCase):
    """Which calls :class:`_WatchedExec` takes for its exec's, without Docker.

    The calls are made as ``DockerManager`` makes them: a command's
    exec carries its token in the environment, a kill sweep names the
    token of its tree in its script and is started detached.
    """

    def setUp(self) -> None:
        self.api = _RecordedApi()
        self.watched = _WatchedExec(self.api)
        self.addCleanup(self.watched.settle)

    def _create_command(self, command: str, token: str) -> str:
        resp = self.api.exec_create("box", command, environment={_EXEC_TOKEN_VAR: token})
        return resp["Id"]

    def _create_sweep(self, token: str) -> str:
        script = ["/bin/sh", "-c", kill_tagged_tree_script(token)]
        return self.api.exec_create("box", script, stdout=False, stderr=False)["Id"]

    def _assert_held_until_released(self, held: _Held, call: tuple[str, ...], *args: Any) -> None:
        """The api call *call*, made with *args* on a thread, waits in *held* for its release."""
        made = len(self.api.calls)
        caller = threading.Thread(target=getattr(self.api, call[0]), args=args)
        caller.start()
        self.addCleanup(caller.join, _HELD_S)
        self.assertTrue(held.entered.wait(_HELD_S), "the call was not held")
        self.assertIs(held.thread, caller)
        self.assertEqual(len(self.api.calls), made)  # the real call is not made yet
        self.assertFalse(held.returned.is_set())
        held.release.set()
        self.assertTrue(held.returned.wait(_HELD_S), "the released call did not come back")
        self.assertEqual(self.api.calls[made][: len(call)], call)

    def test_the_first_token_tagged_exec_is_the_watched_one(self) -> None:
        """An earlier reaper's sweep is not the watched exec, nor is a later command."""
        self._create_sweep("earlier")
        self.assertEqual((self.watched.exec_id, self.watched.token), ("", ""))
        mine = self._create_command("/bin/bash -c 'sleep 47'", "mine")
        self._create_command("/bin/bash -c 'echo later'", "later")
        self.assertEqual((self.watched.exec_id, self.watched.token), (mine, "mine"))

    def test_only_the_start_of_the_watched_exec_is_held(self) -> None:
        """A sweep's detached start and another command's start pass; neither spends the hold."""
        start = self.watched.hold_start()
        sweep = self._create_sweep("earlier")
        self.assertEqual(self.api.exec_start(sweep, detach=True), f"stream of {sweep}")
        mine = self._create_command("/bin/bash -c 'sleep 47'", "mine")
        later = self._create_command("/bin/bash -c 'echo later'", "later")
        self.assertEqual(self.api.exec_start(later, stream=True), f"stream of {later}")
        self.assertFalse(start.entered.is_set())
        self._assert_held_until_released(start, ("exec_start", mine), mine)
        self.assertIsNone(self.watched.refusal)

    def test_only_the_first_sweep_of_the_watched_token_is_held(self) -> None:
        """Sweeps of other tokens pass, before and after the watched exec exists."""
        held = self.watched.hold_sweep()
        self._create_sweep("earlier")
        self._create_command("/bin/bash -c 'sleep 47'", "mine")
        self._create_sweep("earlier")
        self.assertFalse(held.entered.is_set())
        script = kill_tagged_tree_script("mine")
        self._assert_held_until_released(held, ("exec_create",), "box", script)
        self._create_sweep("mine")  # the second one is not held: this call returns
        self.assertEqual(len(self.api.calls), 5)

    def test_the_container_is_paused_around_the_real_start_only(self) -> None:
        """A hold of no seconds passes at once; the pause brackets the watched start alone."""
        self.watched.hold_start(0, paused=self.api)
        mine = self._create_command("/bin/bash -c 'echo never'", "mine")
        sweep = self._create_sweep("mine")
        self.api.exec_start(sweep, detach=True)
        self.api.exec_start(mine, stream=True)
        self.assertEqual(
            self.api.calls[2:],
            [("exec_start", sweep), ("pause",), ("exec_start", mine), ("unpause",)],
        )

    def test_settle_lets_a_held_call_go_and_takes_the_shims_out(self) -> None:
        """The held call has come back when ``settle`` returns, and the api is as it was."""
        start = self.watched.hold_start()
        mine = self._create_command("/bin/bash -c 'sleep 47'", "mine")
        caller = threading.Thread(target=self.api.exec_start, args=(mine,))
        caller.start()
        self.addCleanup(caller.join, _HELD_S)
        self.assertTrue(start.entered.wait(_HELD_S), "the call was not held")
        self.watched.settle()
        self.assertTrue(start.returned.is_set())
        self.assertEqual(self.api.calls[-1], ("exec_start", mine))
        self.assertEqual(vars(self.api), {"calls": self.api.calls})


if __name__ == "__main__":
    unittest.main()
