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
)
from kiss.core import tool_interrupt
from kiss.core.tool_interrupt import ToolCallInterrupted
from kiss.tests.agents.sorcar.docker_test_containers import is_docker_available
from kiss.tests.agents.sorcar.test_docker_nonstream_timeout_kill import (
    _count_processes_script,
)


def _run_bash_recording(
    env: DockerManager, command: str, timeout_seconds: int, outcome: dict[str, Any],
) -> None:
    """Thread body: run ``env.Bash`` and record its result or exception."""
    try:
        outcome["result"] = env.Bash(command, "interrupted", timeout_seconds=timeout_seconds)
    except BaseException as exc:
        outcome["error"] = exc


def _run_bash_profiled(
    env: DockerManager, command: str, outcome: dict[str, Any], profile: Any,
) -> None:
    """Thread body: run ``env.Bash`` under *profile* (``sys.setprofile``), record the outcome."""
    sys.setprofile(profile)
    try:
        outcome["result"] = env.Bash(command, "stopped", timeout_seconds=30)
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
    event ``Thread.start()`` waits on is not one of the exec's.  *then* is
    the profile hook that takes over, for a second Stop.
    """
    waiter = frame.f_back
    if (
        event == "return" and frame.f_code is threading.Condition.__enter__.__code__
        and waiter is not None and waiter.f_code is wait.__code__
        and cast(FrameType, waiter.f_back).f_code is not threading.Thread.start.__code__
    ):
        sys.setprofile(then)
        time.sleep(1)
        tool_interrupt.inject_async_exception(threading.get_ident(), stop)


def _wait_for_thread_count(expected: int, seconds: float) -> int:
    """Return the thread count once it drops to *expected*, or the last seen count."""
    deadline = time.monotonic() + seconds
    count = threading.active_count()
    while count > expected and time.monotonic() < deadline:
        time.sleep(0.2)
        count = threading.active_count()
    return count


class _StopOnceOutputIsQueued(threading.Event):
    """A stop event that fires, during the task thread's check, once the output is queued.

    ``is_set()`` answers False until ``armed`` (set by the ``exec_start``
    shim), then waits for ``output_queued`` (set by the ``exec_inspect``
    shim, which the worker reaches only after it queued every piece of
    the command's output) and answers True.  The Stop therefore lands
    between two queue slices with the output still sitting in the
    queue, the interleaving a loaded host produced by chance.
    """

    def __init__(self) -> None:
        super().__init__()
        self.armed = threading.Event()
        self.output_queued = threading.Event()

    def is_set(self) -> bool:
        if not self.armed.is_set():
            return False
        self.output_queued.wait(10)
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
        self.first_call = threading.Event()
        self.real_exec_create = self.api.exec_create
        self.watched_exec_id = ""
        self.watched_token = ""

    def tearDown(self) -> None:
        self.env.stop_event = None
        for name in ("exec_create", "exec_start", "exec_inspect"):
            if name in vars(self.api):
                delattr(self.api, name)

    def _wait_until_no_process(self, needle_head: str, needle_tail: str) -> None:
        """Poll the container until no process matches the needle."""
        script = _count_processes_script(needle_head, needle_tail)
        deadline = time.monotonic() + 20
        count = ""
        while time.monotonic() < deadline:
            count = self.env.Bash(script, "count leftover processes")
            count = count.strip().splitlines()[-1]
            if count == "0":
                return
            time.sleep(0.5)
        self.fail(f"command still running in the container ({count} processes)")

    def _watch_next_exec(self) -> None:
        """Record the id and token of the token-tagged exec the next ``Bash`` creates.

        The shims below act on that exec only.  The reaper of an earlier
        command outlives its ``Bash`` call: it keeps polling
        ``exec_inspect`` and sweeping through ``exec_create`` on the same
        ``api`` object, and the previous test's last reaper is still at
        it when this test's shims go in (deterministic
        for the sweep that follows a timed-out ``sleep 1.1``; wider on a
        loaded machine, where the polls back off up to 5 s).  A shim that
        acted on its first call, whoever made it, was spent by that
        reaper: the delay meant for this test's kill sweep or exit-code
        fetch never happened, or the Stop fired before the output was
        queued.
        """
        self.watched_exec_id = ""
        self.watched_token = ""

        def recording_exec_create(*args: Any, **kwargs: Any) -> Any:
            resp = self.real_exec_create(*args, **kwargs)
            token = (kwargs.get("environment") or {}).get(_EXEC_TOKEN_VAR)
            if token and not self.watched_exec_id:
                self.watched_exec_id = resp["Id"]
                self.watched_token = token
            return resp

        self.api.exec_create = recording_exec_create

    def _slow_kill_sweep(self, seconds: float) -> None:
        """Make the watched exec's first kill sweep (its ``exec_create``) take *seconds*."""
        self._watch_next_exec()
        recording_exec_create = self.api.exec_create
        first_call = self.first_call

        def delayed_exec_create(container: Any, cmd: Any, *args: Any, **kwargs: Any) -> Any:
            # The sweep script names the token of the tree it kills.
            token = self.watched_token
            if token and token in str(cmd) and not first_call.is_set():
                first_call.set()
                time.sleep(seconds)
            return recording_exec_create(container, cmd, *args, **kwargs)

        self.api.exec_create = delayed_exec_create

    def _slow_exec_start(self, seconds: float, pause_container: bool = False) -> None:
        """Delay the first ``exec_start`` by *seconds*; optionally pause the container first.

        Once the delayed real start has returned, ``self.started`` is set
        and ``self.started_exec_id`` names the exec, so a test can wait
        for the late start to have happened before checking that the
        reaper killed it.
        """
        real_exec_start = self.api.exec_start
        first_call = threading.Event()
        container = self.container
        self.started = threading.Event()
        self.started_exec_id = ""

        def delayed_exec_start(exec_id: str, *args: Any, **kwargs: Any) -> Any:
            if first_call.is_set():
                return real_exec_start(exec_id, *args, **kwargs)
            first_call.set()
            time.sleep(seconds)
            if pause_container:
                container.pause()
            try:
                stream = real_exec_start(exec_id, *args, **kwargs)
            finally:
                if pause_container:
                    container.unpause()
            self.started_exec_id = exec_id
            self.started.set()
            return stream

        self.api.exec_start = delayed_exec_start

    def _slow_exec_inspect(self, seconds: float, stop: threading.Event | None = None) -> None:
        """Delay the first ``exec_inspect`` of the next ``Bash`` exec by *seconds*.

        *stop* is set first when given.
        """
        real_exec_inspect = self.api.exec_inspect
        first_call = threading.Event()

        def delayed_exec_inspect(exec_id: str, *args: Any, **kwargs: Any) -> Any:
            if exec_id == self.watched_exec_id and not first_call.is_set():
                first_call.set()
                if stop is not None:
                    stop.set()
                time.sleep(seconds)
            return real_exec_inspect(exec_id, *args, **kwargs)

        self._watch_next_exec()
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
                exec_id == self.watched_exec_id and not failed.is_set()
                and threading.current_thread().name.startswith("docker-exec-reaper-")
            ):
                failed.set()
                raise requests.exceptions.ConnectionError("connection reset by the daemon")
            return real_exec_inspect(exec_id, *args, **kwargs)

        self._watch_next_exec()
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
        self._slow_kill_sweep(5)
        start = time.monotonic()
        result = self.env.Bash("sleep 60", "hang", timeout_seconds=1)
        elapsed = time.monotonic() - start
        self.assertIn("timed out", result)
        self.assertLess(elapsed, 4.5)  # returned while the 5 s sweep was still pending
        self._wait_until_no_process("sle", "ep 60")  # the sweep still happened

    def test_forced_interrupt_during_the_kill_still_reaps_a_delayed_start(self) -> None:
        """(2) A Stop forced during the kill leaves a reaper behind for a start delayed past it."""
        self._slow_exec_start(3)
        self._slow_kill_sweep(3)
        outcome: dict[str, Any] = {}
        thread = threading.Thread(
            target=_run_bash_recording, args=(self.env, "sleep 47", 1, outcome),
        )
        thread.start()
        assert thread.ident is not None
        # The deadline passes at 1 s and the sweep is in flight until 4 s:
        # the forced interrupt lands in between.
        time.sleep(2)
        tool_interrupt.inject_async_exception(thread.ident, ToolCallInterrupted)
        thread.join(30)
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(outcome.get("error"), ToolCallInterrupted)
        # The interrupt's retried cancellation may start a second reaper
        # thread, which exits at once (the first holds the claim and
        # sweeps): within a moment the run has at most one.
        name = f"docker-exec-reaper-{self.watched_token[:8]}"
        deadline = time.monotonic() + 2
        reapers = [t.name for t in threading.enumerate() if t.name == name]
        while len(reapers) > 1 and time.monotonic() < deadline:
            time.sleep(0.05)
            reapers = [t.name for t in threading.enumerate() if t.name == name]
        self.assertLessEqual(len(reapers), 1, reapers)
        # ``Bash`` returned at ~2 s while the start is still delayed until
        # 3 s; a process count taken now would be 0 without proving
        # anything.  Wait for the late start to have happened, then for
        # the daemon to report that exec as started and finished (it
        # would run 47 s unless the reaper killed it), then for its tree.
        self.assertTrue(self.started.wait(10), "the delayed exec_start never returned")
        self._wait_until_exec_finished(self.started_exec_id)
        self._wait_until_no_process("sle", "ep 47")

    def test_a_dropped_inspect_does_not_end_the_reaper_of_a_delayed_start(self) -> None:
        """(5) The reaper outlives a transient inspect failure and kills the start landing later."""
        self._slow_exec_start(3)
        self._dropped_reaper_inspect()
        result = self.env.Bash("sleep 47", "hang", timeout_seconds=1)
        self.assertIn("timed out", result)
        self.assertTrue(self.reaper_inspect_failed.wait(10), "the reaper never inspected the exec")
        self.assertTrue(self.started.wait(10), "the delayed exec_start never returned")
        self._wait_until_exec_finished(self.started_exec_id)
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
            self._wait_until_exec_finished(self.watched_exec_id)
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
        reaper = f"docker-exec-reaper-{self.watched_token[:8]}"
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
        self._slow_exec_start(13)
        before = set(threading.enumerate())
        result = env.Bash("sleep 480", "late start, hung sweeps", timeout_seconds=1)
        self.assertIn("timed out", result)
        (reaper,) = (
            thread
            for thread in threading.enumerate()
            if thread not in before and thread.name.startswith("docker-exec-reaper-")
        )
        count_sweeps = _count_processes_script("sle", "ep 143")
        sweeps: list[str] = []
        deadline = time.monotonic() + 3 * _KILL_SWEEP_S + 3
        while time.monotonic() < deadline:
            sweeps.append(env.Bash(count_sweeps, "count the sweeps").strip().splitlines()[-1])
            time.sleep(0.5)
        self.assertEqual(set(sweeps), {"1", "2"}, sweeps)
        self.assertTrue(self.started.is_set(), "the delayed exec_start never returned")
        env.Bash(
            "rm /hang; newest=0; for d in /proc/[0-9]*; do"
            " case \"$(tr '\\0' ' ' < $d/cmdline 2>/dev/null)\" in"
            ' *"sle""ep 143"*) [ "${d#/proc/}" -gt "$newest" ] && newest="${d#/proc/}";;'
            ' esac; done; kill -9 "$newest"',
            "end the newer hung sweep",
        )
        reaper.join(timeout=30)
        self.assertFalse(reaper.is_alive(), "the reaper did not sweep again after the hung sweep")
        late = env.Bash(_count_processes_script("sle", "ep 480"), "count the late command")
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
            # The next round shims the real methods again.
            del self.api.exec_create, self.api.exec_inspect

    def test_stop_between_two_slices_keeps_the_output_already_queued(self) -> None:
        """(3) Output the worker queued before a Stop landed is part of the result.

        ``exec_start`` is held for 0.3 s so the task thread's first 0.2 s
        slice is empty; the stop event then answers its next check only
        once the worker has queued ``done`` and moved on to the exit
        code.  The wait used to end right there, leaving ``done`` in the
        queue: the result was a bare ``Killed: the task was stopped.``
        (the 2026-10-15 full run hit this interleaving under load).
        """
        stop = _StopOnceOutputIsQueued()
        self.env.stop_event = stop
        real_exec_start = self.api.exec_start
        real_exec_inspect = self.api.exec_inspect

        def held_exec_start(exec_id: str, *args: Any, **kwargs: Any) -> Any:
            if exec_id == self.watched_exec_id:
                stop.armed.set()
                time.sleep(0.3)
            return real_exec_start(exec_id, *args, **kwargs)

        def exec_inspect_after_output(exec_id: str, *args: Any, **kwargs: Any) -> Any:
            if exec_id == self.watched_exec_id:
                stop.output_queued.set()
            return real_exec_inspect(exec_id, *args, **kwargs)

        self._watch_next_exec()
        self.api.exec_start = held_exec_start
        self.api.exec_inspect = exec_inspect_after_output
        result = self.env.Bash("echo done", "stopped between slices", timeout_seconds=30)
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
        threads_before = threading.active_count()
        for _ in range(3):
            self._slow_exec_start(0, pause_container=True)
            with self.assertRaises(docker.errors.APIError) as raised:
                self.env.Bash("echo never", "refused start", timeout_seconds=10)
            self.assertEqual(raised.exception.status_code, 409)
        threads_after = _wait_for_thread_count(threads_before, 5)
        self.assertLessEqual(
            threads_after, threads_before, [t.name for t in threading.enumerate()],
        )
        self.assertEqual(self.env.Bash("echo back", "container works").strip(), "back")

    def test_refusal_after_a_timeout_ends_the_reaper(self) -> None:
        """(4) A reaper installed before the refusal arrived exits once it does."""
        threads_before = threading.active_count()
        self._slow_exec_start(3, pause_container=True)
        result = self.env.Bash("sleep 48", "refused after the deadline", timeout_seconds=1)
        self.assertIn("timed out", result)
        threads_after = _wait_for_thread_count(threads_before, 15)
        self.assertLessEqual(
            threads_after, threads_before, [t.name for t in threading.enumerate()],
        )


if __name__ == "__main__":
    unittest.main()
