# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of :func:`kiss.core.processes.run_capped`.

``run_capped`` replaced two copies of "run a command, keep at most N
bytes of stdout, kill on timeout" (``fs_actions._run_capped`` and
``git_worktree._git_stdout_head``'s body).  The cap/timeout/grandchild
behaviour the old copies pinned is still tested where it was
(``tests/server/test_fs_actions_cap_vs_timeout.py``,
``tests/server/test_fixes3_explorer_fs_file_index.py``,
``tests/agents/sorcar/test_staged_diff_bounded.py``); this file covers
the options the merged helper added and the branches those suites do
not reach.  Every child is a real subprocess.

Not reproducible end to end: ``returncode == -1`` (a ``SIGKILL``ed
child that is still not reaped 5 s later needs a process stuck in the
kernel) and, anywhere but on Windows, the Windows poll of a pipe.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import CodeType, FrameType
from typing import IO, Any

import pytest

from kiss.core import processes
from kiss.core.locked import locked_call
from kiss.core.processes import (
    IS_WINDOWS,
    PIPE_GIVE_UP_SECONDS,
    CappedOutput,
    _capped_timeout,
    _read_some,
    kill_process_group,
    kill_process_tree,
    pid_alive,
    pin_process,
    popen_process_group,
    process_identity,
    run_capped,
    run_process_group,
    start_process_group,
    terminate_process_group,
)
from kiss.core.tool_interrupt import inject_async_exception
from kiss.tests.conftest import posix_only
from kiss.tests.lock_injection import inject
from kiss.tests.server.pause import Pause, on_thread


def _py(code: str) -> list[str]:
    """A bare interpreter (no site) running *code*, writing ``\\n`` for a newline on every OS.

    Windows opens ``sys.stdout`` with ``\\r\\n`` translation; the tests pin
    the bytes ``run_capped`` keeps, so the child turns it off.
    """
    newline_as_is = 'import sys; sys.stdout.reconfigure(newline="\\n"); '
    return [sys.executable, "-I", "-S", "-c", newline_as_is + code]


def test_output_under_the_cap_is_complete() -> None:
    out = run_capped(_py("print('a'); print('b')"), limit=1000, timeout=10)
    assert (out.stdout, out.truncated, out.timed_out) == (b"a\nb\n", False, False)
    assert (out.returncode, out.stderr) == (0, "")


def test_output_of_exactly_the_cap_is_not_truncated() -> None:
    """The probe read after *limit* bytes sees EOF, so nothing was lost."""
    out = run_capped(_py("import sys; sys.stdout.write('x' * 10)"), limit=10, timeout=10)
    assert out.stdout == b"x" * 10
    assert out.truncated is False


def test_longer_output_is_capped_and_the_child_killed() -> None:
    """One byte past the cap decides ``truncated`` and the child dies early."""
    code = "import sys, time; sys.stdout.write('y' * 11); sys.stdout.flush(); time.sleep(30)"
    started = time.monotonic()
    out = run_capped(_py(code), limit=10, timeout=60)
    assert time.monotonic() - started < 10
    assert out.stdout == b"y" * 10
    assert out.truncated is True
    assert out.timed_out is False
    assert out.returncode != 0


def test_stderr_is_discarded_without_keep_stderr() -> None:
    out = run_capped(_py("import sys; sys.stderr.write('oops')"), limit=100, timeout=10)
    assert out.stderr == ""
    assert out.returncode == 0


def test_stderr_is_kept_up_to_keep_stderr() -> None:
    """Stderr is read to the end but only its first *keep_stderr* bytes are kept."""
    out = run_capped(
        _py("import sys; sys.stderr.write('e' * 300000)"),
        limit=100,
        timeout=10,
        keep_stderr=7,
    )
    assert out.stderr == "e" * 7
    assert out.returncode == 0
    short = run_capped(
        _py("import sys; sys.stderr.write('short')"),
        limit=100,
        timeout=10,
        keep_stderr=65536,
    )
    assert short.stderr == "short"


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        # A complete line is kept, the partial one after it dropped.
        ("import sys; sys.stdout.write('line1\\nline2\\nrest')", b"line1\nline2"),
        # No newline in the head: the raw head is kept.
        ("import sys; sys.stdout.write('x' * 50)", b"x" * 15),
    ],
)
def test_last_full_line_cuts_a_capped_head(code: str, expected: bytes) -> None:
    out = run_capped(_py(code), limit=15, timeout=10, last_full_line=True)
    assert out.truncated is True
    assert out.stdout == expected


def test_last_full_line_leaves_complete_output_alone() -> None:
    out = run_capped(_py("print('a'); print('b')"), limit=1000, timeout=10, last_full_line=True)
    assert out.stdout == b"a\nb\n"
    assert out.truncated is False


def test_without_last_full_line_the_capped_head_is_raw() -> None:
    code = "import sys; sys.stdout.write('line1\\nline2\\nrest')"
    out = run_capped(_py(code), limit=8, timeout=10)
    assert out.stdout == b"line1\nli"
    assert out.truncated is True


def test_last_full_line_also_cuts_a_timed_out_head() -> None:
    """The head read by the deadline is cut at its last newline.

    The child writes its head in one flush; a run that timed out before
    the interpreter got that far read nothing, and is played again with
    a longer timeout.
    """
    code = "import sys, time; sys.stdout.write('done\\npart'); sys.stdout.flush(); time.sleep(30)"
    for timeout in (0.5, 2.0, 8.0):
        out = run_capped(_py(code), limit=1000, timeout=timeout, last_full_line=True)
        if out.stdout:
            break
    assert out.timed_out is True
    assert out.truncated is False
    assert out.stdout == b"done"


def test_cwd_and_env_reach_the_child(tmp_path: Path) -> None:
    out = run_capped(
        _py("import os; print(os.getcwd()); print(os.environ.get('SWEEP1026', '-'))"),
        limit=10_000,
        timeout=10,
        cwd=tmp_path,
        env={**os.environ, "SWEEP1026": "set"},
    )
    cwd_line, env_line = out.stdout.decode().splitlines()
    assert Path(cwd_line).resolve() == tmp_path.resolve()
    assert env_line == "set"


def test_a_command_that_cannot_start_raises() -> None:
    with pytest.raises(OSError):
        run_capped(["kiss-sweep1026-no-such-command"], limit=10, timeout=10)


def test_a_child_that_closed_its_pipes_still_times_out() -> None:
    """A child past its timeout with both pipes closed raises, not reports success.

    With no pipe left to read, the wait for the exit took fixed sleeps
    that could run past the deadline, and the exit seen after the last
    one was accepted as an in-time success.  The hook below holds the
    first such sleep until the deadline has passed and the child has
    exited, as a long sleep or a descheduled thread would.
    """
    hook = _ExitAfterTheDeadline()
    # The base interpreter: a venv's launcher on Windows keeps open the pipes its child closed.
    python = getattr(sys, "_base_executable", sys.executable)
    closes_its_pipes = _py("import os, time; os.close(1); os.close(2); time.sleep(30)")[1:]
    with _profiled(hook), pytest.raises(subprocess.TimeoutExpired):
        run_process_group([python, *closes_its_pipes], timeout=2)
    assert hook.fired, "the wait for the exit took no sleep"


class _ExitAfterTheDeadline:
    """Profile hook: at ``_read_until_exit``'s first sleep, outwait the deadline, kill the child."""

    def __init__(self) -> None:
        self.fired = False

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        if event != "c_return" or arg is not time.sleep:
            return
        if frame.f_code is not processes._read_until_exit.__code__ or self.fired:
            return
        self.fired = True
        sys.setprofile(None)
        proc = frame.f_locals["proc"]
        time.sleep(max(0.0, frame.f_locals["deadline"] - time.monotonic()) + 0.05)
        proc.kill()
        assert processes._wait_exited(proc, time.monotonic() + 10), "the killed child lived on"


@contextlib.contextmanager
def _profiled(hook: Callable[[FrameType, str, Any], object]) -> Iterator[None]:
    """*hook* profiles this thread for the block; the profiler in place before is put back."""
    previous = sys.getprofile()
    sys.setprofile(hook)
    try:
        yield
    finally:
        sys.setprofile(previous)


# Waits until the file named by its argument exists (a minute at most), then exits.
_WAITS_FOR_FILE = (
    "import os, sys, time\n"
    "end = time.monotonic() + 60\n"
    "while not os.path.exists(sys.argv[1]) and time.monotonic() < end:\n"
    "    time.sleep(0.01)\n"
)


def test_between_slices_runs_only_while_the_child_is_pending(tmp_path: Path) -> None:
    """*between_slices* is called once per poll slice while the child runs, never after.

    It was called after every read and once more after the exit, so a
    callback that raises on a Stop of the caller (a git sync's) failed a
    command that had already succeeded.  The second child ends only
    once the callback has run three times; the third run's callback
    outlasts the deadline.
    """
    calls: list[float] = []
    started = time.monotonic()
    result = run_process_group(
        _py("import sys; sys.stdout.write('x' * 300000)"),
        timeout=10,
        between_slices=partial(_append_now, calls),
    )
    assert len(result.stdout) == 300000
    assert [t for t in calls if t - started < 0.1] == [], "called before a slice elapsed"
    release = tmp_path / "release"
    released = _ReleasesOnTheThirdCall(release)
    run_process_group(
        [*_py(_WAITS_FOR_FILE), str(release)], timeout=60, between_slices=released
    )
    assert released.calls >= 3
    slow = _SlowCallbackThenWaits()
    with _profiled(slow), pytest.raises(subprocess.TimeoutExpired):
        run_process_group(_py("import time; time.sleep(30)"), timeout=2, between_slices=slow)
    assert slow.called, "the callback never ran"
    assert slow.waits_after == 0, "the pipes were waited on past the deadline the callback used up"


def _append_now(calls: list[float]) -> None:
    calls.append(time.monotonic())


class _ReleasesOnTheThirdCall:
    """A *between_slices* that creates *release* (the child's cue to exit) on its third call."""

    def __init__(self, release: Path) -> None:
        self.release = release
        self.calls = 0

    def __call__(self) -> None:
        self.calls += 1
        if self.calls == 3:
            self.release.touch()


class _SlowCallbackThenWaits:
    """A *between_slices* that outlasts the timeout, also a profile hook counting later waits.

    Called, it sleeps until just past the deadline of the wait calling
    it (``_read_until_exit``'s ``deadline``).
    """

    def __init__(self) -> None:
        self.called = False
        self.waits_after = 0

    def __call__(self, *hook_args: Any) -> None:
        if not hook_args:
            deadline = sys._getframe(1).f_locals["deadline"]
            time.sleep(max(0.0, deadline - time.monotonic()) + 0.05)
            self.called = True
        elif self.called and hook_args[1] == "call":
            self.waits_after += hook_args[0].f_code is processes._readable_pipes.__code__


def test_a_timed_out_run_process_group_closes_the_pipes_it_opened() -> None:
    """The pipes of a killed child are closed with it, not left to the garbage collector.

    ``run_process_group`` killed and reaped a child that outlived its
    timeout but closed neither of its pipes, so the two descriptors
    stayed open for as long as the ``Popen`` lived: the ``TimeoutExpired``
    it raises keeps the frame (and the ``Popen``) alive through its
    traceback, and a caller that stores the error (a future, an error
    list) kept both descriptors with it, one pair per failed probe.
    """
    with pytest.raises(subprocess.TimeoutExpired) as raised:
        run_process_group(_py("import time; time.sleep(60)"), timeout=0.2)
    assert raised.value.timeout == 0.2, "the error names a slice of the wait, not the timeout"
    frame = raised.value.__traceback__
    while frame is not None and frame.tb_frame.f_code.co_name != "run_process_group":
        frame = frame.tb_next
    assert frame is not None
    proc = frame.tb_frame.f_locals["proc"]
    assert proc.returncode is not None, "the child was not reaped"
    assert proc.stdout.closed and proc.stderr.closed, "the child's pipes were left open"


# The child of the test below: it tells its pid and the handle of its
# stdout in the file that is its first argument, and sleeps.  The note is
# written whole and then renamed, so it is never read half-written.
_TELLS_ITS_STDOUT = """
import msvcrt, os, sys, time
with open(sys.argv[1] + ".part", "w") as told:
    told.write(f"{os.getpid()} {msvcrt.get_osfhandle(1)}")
os.replace(sys.argv[1] + ".part", sys.argv[1])
time.sleep(60)
"""


def _take_the_stdout_told_at(told: Path, kept: list[int], over: threading.Event) -> None:
    """Duplicate into this process the stdout handle a child names in *told*; keep it in *kept*.

    The pipe then has a writer that no kill of the child's Job Object ends.
    The test makes the duplicate itself, so it knows every handle it holds:
    one that a child put here and then died before naming could not be
    closed.  Nothing is kept when the child names nothing before *over* is
    set, or is gone by then.
    """
    if sys.platform == "win32":
        import _winapi

        while not told.exists():
            if over.wait(0.01):
                return
        pid, handle = map(int, told.read_text().split())
        try:
            child = _winapi.OpenProcess(_winapi.PROCESS_DUP_HANDLE, False, pid)
            try:
                kept.append(_winapi.DuplicateHandle(
                    child, handle, _winapi.GetCurrentProcess(), 0, False,
                    _winapi.DUPLICATE_SAME_ACCESS,
                ))
            finally:
                _winapi.CloseHandle(child)
        except OSError:
            pass  # the child is gone: the test reports that nothing was taken


def _started_by(family: list[threading.Thread], frame_locals: dict[str, Any]) -> bool:
    """Note in *family* the thread that one of *family* starts; a *matching* that holds none.

    On ``Thread.start``: what a call left is what it started, as in ``test_claude_code_usage``.
    """
    if threading.current_thread() in family:
        family.append(frame_locals["self"])
    return False


@pytest.mark.skipif(not IS_WINDOWS, reason="DuplicateHandle is Windows'")
def test_a_timed_out_run_process_group_leaves_no_reader_on_a_pipe_held_elsewhere(
    tmp_path: Path,
) -> None:
    """A pipe held open outside the killed group is closed at the timeout, and no reader is left.

    ``run_process_group`` read a Windows child's pipes on the two threads
    of ``Popen.communicate``, each blocked in ``pipe.read()`` until the
    end of its pipe.  A write handle held outside the child's Job Object
    (here: a duplicate in this process) kept that end from coming, so the
    reader stayed parked, with the pipe open, long after the timeout had
    killed the child.

    A reader the call left is a thread the call started, itself or
    through one it started (the test below shows that the watch sees
    one).  The threads of the whole process say something else in a
    process that ran other tests first: during the five seconds of the
    call a daemon of an earlier test starts workers of its pools and a
    thread for a request.

    Written on Linux, where it is skipped: Windows CI is its first run.
    """
    told = tmp_path / "told"
    kept: list[int] = []
    over = threading.Event()
    taker = threading.Thread(
        target=_take_the_stdout_told_at, args=(told, kept, over), daemon=True
    )
    taker.start()
    family = [threading.current_thread()]
    try:
        with (
            Pause(threading.Thread.start.__code__, partial(_started_by, family)),
            pytest.raises(subprocess.TimeoutExpired) as raised,
        ):
            run_process_group([*_py(_TELLS_ITS_STDOUT), str(told)], timeout=5)
        over.set()
        taker.join(30)
        assert kept, "the child's stdout was not taken over within the timeout"
        frame = raised.value.__traceback__
        while frame is not None and frame.tb_frame.f_code.co_name != "run_process_group":
            frame = frame.tb_next
        assert frame is not None
        proc = frame.tb_frame.f_locals["proc"]
        assert proc.returncode is not None, "the child was not reaped"
        assert proc.stdout.closed and proc.stderr.closed, "a held pipe was left open"
        left = [thread for thread in family[1:] if thread.is_alive()]
        assert not left, "a reader of the held pipe was left"
    finally:
        over.set()
        taker.join(30)
        kernel32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined]
        for handle in kept:
            kernel32.CloseHandle(ctypes.c_void_p(handle))


def _starts_when_told(told: threading.Event, thread: threading.Thread) -> None:
    """Start *thread* once *told* is set, as a daemon of another test starts one meanwhile."""
    if told.wait(30):
        thread.start()


def test_a_reader_that_a_call_leaves_is_seen_and_a_thread_of_another_is_not() -> None:
    """The watch of the test above sees the reader it is there for, and nobody else's thread.

    A call that reads a pipe on a thread it starts and does not wait for, as
    ``Popen.communicate`` reads a Windows child's at its timeout: the thread is of the
    call's family, and alive for as long as the pipe has a writer.  A thread that another
    thread starts meanwhile is alive as well, and is none of the family.
    """
    reading, writing = os.pipe()
    reader = threading.Thread(target=os.read, args=(reading, 1), daemon=True)
    told, release = threading.Event(), threading.Event()
    stranger = threading.Thread(target=release.wait, args=(30,), daemon=True)
    other = threading.Thread(target=_starts_when_told, args=(told, stranger), daemon=True)
    family = [threading.current_thread()]
    started: list[threading.Thread] = []
    try:
        other.start()
        started.append(other)
        with Pause(threading.Thread.start.__code__, partial(_started_by, family)):
            reader.start()
            started.append(reader)
            told.set()
            other.join(30)
        left = [thread for thread in family[1:] if thread.is_alive()]
        meanwhile = stranger.is_alive()
    finally:
        # On every way out, a helper that was told too late among them (it starts no
        # stranger then): the threads end and the pipe is closed, its writer first.
        told.set()
        release.set()
        os.close(writing)  # the pipe ends, and its reader with it
        for thread in started:
            thread.join(30)
        if stranger.ident is not None:
            stranger.join(30)
        os.close(reading)
    assert meanwhile, "no thread of another was running when the family was looked at"
    assert left == [reader]
    assert not reader.is_alive(), "the reader outlived its pipe"


# A child interpreter in which no thread can be started: a tebibyte of
# stack per thread under a 64 GiB address-space limit makes
# ``pthread_create`` fail.  Both settings are process-wide, hence the
# child.  It reports the state of the child ``run_capped`` had spawned,
# read from the raised error's traceback (which keeps the ``Popen`` and
# so any open pipe alive, exactly as a caller storing the error would).
_NO_THREADS = """
import json, resource, sys, threading
from kiss.core.processes import run_capped
soft, hard = resource.getrlimit(resource.RLIMIT_AS)
cap = 1 << 36 if hard == resource.RLIM_INFINITY else min(1 << 36, hard)
resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
threading.stack_size(1 << 40)
try:
    run_capped(
        [sys.executable, "-I", "-S", "-c", "import time; time.sleep(60)"],
        limit=100, timeout=60, keep_stderr=100,
    )
except RuntimeError as exc:
    tb = exc.__traceback__
    while tb.tb_frame.f_code.co_name != "run_capped":
        tb = tb.tb_next
    proc = tb.tb_frame.f_locals["proc"]
    print(json.dumps({
        "error": str(exc), "reaped": proc.returncode is not None,
        "stdout_closed": proc.stdout.closed, "stderr_closed": proc.stderr.closed,
    }))
"""


@posix_only("RLIMIT_AS")
@pytest.mark.skipif(
    sys.platform == "darwin", reason="macOS refuses to lower RLIMIT_AS from unlimited"
)
def test_a_drain_thread_that_cannot_start_leaves_no_pipe_open() -> None:
    """``run_capped`` closes the child's stderr itself when its drain thread cannot be started.

    The handler of ``run_capped`` left every non-null stderr pipe to its
    drain thread, which closes it at EOF or on the stop event; a
    ``Thread.start`` that raised (no thread to be had, or a Stop landing
    before the thread ran) left no drain, so the child was killed and
    reaped but its stderr pipe stayed open for as long as the error
    lived.  The pipe is the caller's until the drain has taken it.
    """
    result = subprocess.run(
        [sys.executable, "-c", _NO_THREADS], capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert "can't start new thread" in report.pop("error")
    assert report == {"reaped": True, "stdout_closed": True, "stderr_closed": True}


def test_timeout_fired_after_the_result_is_decided_is_ignored() -> None:
    """The watchdog finds ``_finished`` set and leaves the child alone.

    The timer thread reaches :func:`_capped_timeout` between the
    reader's verdict and ``timer.cancel()`` only in a window a few
    bytecodes wide, so the callback is driven here directly against a
    live child.
    """
    proc = popen_process_group(_py("import time; time.sleep(30)"))
    try:
        out = CappedOutput()
        out._finished = True
        _capped_timeout(proc, out)
        assert out.timed_out is False
        assert proc.poll() is None, "a decided result must not kill the child"
        out._finished = False
        _capped_timeout(proc, out)
        assert out.timed_out is True
        proc.wait(timeout=10)
    finally:
        with contextlib.suppress(OSError):
            proc.kill()
        proc.wait(timeout=10)


# Publishes its pid atomically (rename) and sleeps; the pid file tells the
# test when the child is up and which process must be gone afterwards.
_PID_SLEEPER = """
import os, sys, time
with open(sys.argv[1] + ".tmp", "w") as f:
    f.write(str(os.getpid()))
os.replace(sys.argv[1] + ".tmp", sys.argv[1])
time.sleep(60)
"""


def _wait_for_pid_file(pid_file: Path) -> int:
    deadline = time.monotonic() + 20
    while not pid_file.exists():
        assert time.monotonic() < deadline, "the child never published its pid"
        time.sleep(0.02)
    return int(pid_file.read_text())


@pytest.mark.parametrize("pid", [2**31, 2**32, 2**64])
def test_a_number_too_large_for_a_pid_names_no_process(pid: int) -> None:
    """A number beyond the OS's pid type (a corrupt pidfile's) names no process and no group.

    The system calls refuse such a number with an error that is no
    ``OSError`` (``OverflowError`` from ``os.kill`` and ``os.killpg``,
    ``ctypes.ArgumentError`` from ``OpenProcess`` past a DWORD): it went
    through every caller's handler, and the daemon's sweep of an
    orphaned tunnel raised instead of finding the pidfile stale.
    """
    assert pid_alive(pid) is False
    assert process_identity(pid) is None
    assert pin_process(pid) is None
    with pytest.raises(ProcessLookupError):
        kill_process_group(pid, 0)


@pytest.fixture
def sigint_raises_keyboard_interrupt() -> Iterator[None]:
    """Python's SIGINT handler installed for the test, whatever the launcher left.

    A runner started as a background job of a non-interactive shell
    inherits SIGINT ignored, and Python then installs no handler for
    it at start-up: a SIGINT sent to the process would be dropped.
    """
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


@posix_only("SIGINT is delivered to the waiting thread with pthread_kill")
def test_an_interrupted_wait_kills_and_reaps_the_child(
    tmp_path: Path, sigint_raises_keyboard_interrupt: None
) -> None:
    """A ``KeyboardInterrupt`` while reading the pipe does not leak the child.

    A real ``SIGINT`` reaches this (main) thread while ``run_capped``
    is blocked on the child's stdout, as a Stop landing in a task
    thread does; the exception propagates, and the child (which never
    writes and would sleep for 60 s) must have been killed and reaped
    by then, with its stdout pipe closed, as the git runner this helper
    replaced guaranteed in its ``finally``.
    """
    pid_file = tmp_path / "sleeper.pid"
    sender = _SigintOnceTheChildIsUp(pid_file)
    sending = threading.Thread(target=sender.run, daemon=True)
    sending.start()
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        try:
            run_capped(
                [sys.executable, "-I", "-S", "-c", _PID_SLEEPER, str(pid_file)],
                limit=1000,
                timeout=60,
                keep_stderr=1000,
            )
        finally:
            sender.disarm()  # a SIGINT sent up to here is raised inside the block
    elapsed = time.monotonic() - started
    sending.join(30)
    assert not sending.is_alive() and sender.error is None, sender.error
    pid = int(pid_file.read_text())
    assert elapsed < 20, "the interrupt must not wait out the timeout"
    assert not pid_alive(pid), "the child outlived the interrupted wait"
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)


class _SigintOnceTheChildIsUp:
    """Sends the main thread one ``SIGINT`` once *pid_file* exists, unless disarmed first.

    The send and :meth:`disarm` exclude each other: no ``SIGINT`` is
    sent once the test has left the call it is meant to interrupt, so
    none can reach a later test (or end the pytest worker).  What the
    sender raised is kept in ``error`` for the test thread.
    """

    def __init__(self, pid_file: Path) -> None:
        self.pid_file = pid_file
        self.main = threading.main_thread().ident or 0
        self.lock = threading.Lock()
        self.armed = True
        self.disarmed = threading.Event()
        self.error: BaseException | None = None

    def run(self) -> None:
        """Wait (20 s at most) for the pid file, then send the ``SIGINT`` if still armed."""
        try:
            deadline = time.monotonic() + 20
            while not self.pid_file.exists():
                assert time.monotonic() < deadline, "the child never published its pid"
                if self.disarmed.wait(0.02):
                    return
            with self.lock:
                if self.armed:
                    self.armed = False
                    signal.pthread_kill(self.main, signal.SIGINT)
        except BaseException as exc:  # reported by the test thread
            self.error = exc

    def disarm(self) -> None:
        """Send nothing from now on."""
        with self.lock:
            self.armed = False
        self.disarmed.set()


class _InterruptsAsTheChildIsCreated:
    """Profile hook: a real ``SIGINT`` inside ``Popen``, its child created and not yet published.

    POSIX: as ``_fork_exec`` returns the pid that ``Popen`` has yet to
    store.  Windows: as ``_close_pipe_fds`` returns to
    ``_execute_child``, whose locals alone hold the handles of the child
    that ``CreateProcess`` made; ``handles`` keeps them (process, thread)
    for the test to end a child the spawn lost.
    """

    def __init__(self) -> None:
        self.handles: tuple[int, int] | None = None

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if IS_WINDOWS:
            if event != "return" or frame.f_code.co_name != "_close_pipe_fds":
                return
            created = frame.f_back.f_locals if frame.f_back is not None else {}
            if "hp" not in created:
                return
            self.handles = (created["hp"], created["ht"])
        elif event != "c_return" or getattr(arg, "__name__", None) != "fork_exec":
            return
        sys.setprofile(None)
        signal.raise_signal(signal.SIGINT)


def test_an_interrupt_while_the_child_is_created_is_raised_with_the_child_in_hand(
    sigint_raises_keyboard_interrupt: None,
) -> None:
    """A ``KeyboardInterrupt`` arriving while ``Popen`` creates the child does not lose the child.

    Python raises the interrupt of a ``SIGINT`` on the main thread at
    its next check, and the deferral of the Stop injector does not hold
    it back: raised inside ``Popen.__init__`` between the call that
    creates the child and the statement that stores its pid, it left a
    child nobody could kill or reap, and on Windows, where the child is
    created suspended, one that never ran and never ended.  The spawn
    now has the signal recorded until the child is published (in its
    job and resumed, on Windows) and calls the handler then: the
    interrupt is raised where the child (which exits at once, so a
    survivor is a lost one) is killed and reaped.
    """
    proc: subprocess.Popen[bytes] = object.__new__(subprocess.Popen)
    hook = _InterruptsAsTheChildIsCreated()
    try:
        with _profiled(hook), pytest.raises(KeyboardInterrupt):
            start_process_group(proc, _py("pass"))
    finally:
        lost = getattr(proc, "pid", None) is None
        if lost and hook.handles is not None:  # Windows: suspended for good unless ended here
            kernel32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined]
            kernel32.TerminateProcess(ctypes.c_void_p(hook.handles[0]), 1)
            for handle in hook.handles:
                kernel32.CloseHandle(ctypes.c_void_p(handle))
    assert not lost, "the interrupt was raised before the spawn held its child"
    assert proc.returncode is not None, "the child was not reaped"
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def _raise_system_exit(signum: int, frame: FrameType | None) -> None:
    """A signal handler that raises, as Python's own ``SIGINT`` handler does."""
    raise SystemExit(signum)


class _InterruptedStdin:
    """A stdin for the child: ``Popen`` gets its descriptor with a real ``SIGINT`` raised first."""

    def __init__(self, file: IO[bytes]) -> None:
        self.file = file

    def fileno(self) -> int:
        signal.raise_signal(signal.SIGINT)
        return self.file.fileno()


class _TerminatedAsSigintIsReinstalled:
    """:class:`Pause` hook that never holds: a real ``SIGTERM`` as ``signal.signal`` starts.

    Not at its first call, which keeps the ``SIGINT`` handler from
    running, but at the *failures* next ones, which are to put it back.
    (Such a hook stays in place when it raises, which a profile function
    does not.)
    """

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    def __call__(self, _locals: dict[str, Any]) -> bool:
        self.calls += 1
        if 1 < self.calls <= 1 + self.failures:
            signal.raise_signal(signal.SIGTERM)
        return False


@pytest.mark.parametrize("failures", [1, 2])
def test_sigint_is_handled_again_whatever_interrupts_the_reinstallation_of_its_handler(
    failures: int, sigint_raises_keyboard_interrupt: None
) -> None:
    """What other signals' handlers raise as the spawn ends leaves ``SIGINT`` handled.

    The spawn keeps the ``SIGINT`` handler from running until its child
    is published, then puts it back.  ``signal.signal`` first runs the
    handlers of pending signals, and what one of them raises ends the
    call before it has installed anything: the spawn calls it once
    more, and a ``SIGINT`` is handled again even where that fails as
    well (the stand-in, still installed, hands it on), or every later
    one would only be noted.  The ``SIGINT`` noted during the spawn is
    handled too, and the child killed and reaped as on any other
    exception.
    """
    proc: subprocess.Popen[bytes] = object.__new__(subprocess.Popen)
    sigterm = signal.signal(signal.SIGTERM, _raise_system_exit)
    try:
        with (
            open(os.devnull, "rb") as null,
            Pause(signal.signal.__code__, _TerminatedAsSigintIsReinstalled(failures)),
            pytest.raises(KeyboardInterrupt) as interrupt,
        ):
            start_process_group(proc, _py("pass"), stdin=_InterruptedStdin(null))
    finally:
        signal.signal(signal.SIGTERM, sigterm)
    assert isinstance(interrupt.value.__context__, SystemExit), "SIGTERM's handler did not run"
    assert (signal.getsignal(signal.SIGINT) is signal.default_int_handler) == (failures == 1)
    with pytest.raises(KeyboardInterrupt):
        signal.raise_signal(signal.SIGINT)
    assert proc.returncode is not None, "the child was not reaped"


# Starts the escapee (argv[2], run with argv[3] and an ack file) in a session of its own,
# which the group kill misses, and waits (a minute at most) for the escapee to create the
# ack file, which it does once it holds what the test needs (the pipes, its first write).
# The launcher then writes whatever the test needs and flushes it, touches argv[1], and
# exits (:func:`_run_once_published` starts the deadline only then).  The escapee ends
# itself once the file argv[3] names exists, or a minute has passed: the test owns its
# end without signalling a pid that may have passed to a stranger.
_LAUNCHES = """
import os, subprocess, sys, time
ack = sys.argv[1] + ".ack"
subprocess.Popen(
    [sys.executable, "-I", "-S", "-c", *sys.argv[2:], ack], start_new_session=True,
)
end = time.monotonic() + 60
while not os.path.exists(ack) and time.monotonic() < end:
    time.sleep(0.01)
"""
_PUBLISHES = 'sys.stdout.flush()\nsys.stderr.flush()\nopen(sys.argv[1], "w").close()\n'
_ESCAPES = _LAUNCHES + _PUBLISHES
_ESCAPED_HOLDER = _LAUNCHES + 'sys.stdout.write("hi\\n")\nsys.stderr.write("err\\n")\n' + _PUBLISHES

# The escapee: acknowledges at once (it holds the pipes from its fork), then waits for the file.
_HOLDS_UNTIL_THE_FILE = "import sys\nopen(sys.argv[2], 'w').close()\n" + _WAITS_FOR_FILE

# The escapee: writes and flushes a line, acknowledges, then keeps writing until the file.
_SPEWS_UNTIL_THE_FILE = (
    "import os, sys, time\n"
    "end = time.monotonic() + 60\n"
    "acked = False\n"
    "while not os.path.exists(sys.argv[1]) and time.monotonic() < end:\n"
    "    sys.stdout.write('x' * 100 + '\\n'); sys.stdout.flush()\n"
    "    if not acked:\n"
    "        open(sys.argv[2], 'w').close(); acked = True\n"
    "    time.sleep(0.2)\n"
)

# The timeout of a command whose launcher has published before its deadline starts.
_ESCAPE_TIMEOUT = 1.0


def _release_once_published(pause: Pause, marker: Path, released: list[float]) -> None:
    """Release *pause* once *marker* exists (a minute at most), noting the time in *released*."""
    end = time.monotonic() + 60
    while not marker.exists() and time.monotonic() < end:
        time.sleep(0.01)
    released.append(time.monotonic())
    pause.release()


def _run_once_published(
    command: list[str], marker: Path, **kwargs: Any
) -> tuple[CappedOutput, float]:
    """``run_capped(command, **kwargs)`` with its deadline started once *marker* exists.

    The spawn is held just after the fork (the parent closing its copies
    of the child's pipe ends) until the launcher has published, so
    however slowly two interpreters start, the deadline cannot kill the
    launcher first.  Returns the result and the seconds the call took
    from the release, when its deadline was armed.
    """
    spawn = subprocess.Popen._close_pipe_fds.__code__  # type: ignore[attr-defined]
    released: list[float] = []
    with Pause(spawn, partial(on_thread, threading.current_thread())) as pause:
        releaser = threading.Thread(
            target=_release_once_published, args=(pause, marker, released), daemon=True,
        )
        releaser.start()
        out = run_capped(command, **kwargs)
        ended = time.monotonic()
    releaser.join(70)
    assert pause.paused.is_set() and not pause.expired, "the spawn was not held to the end"
    assert marker.exists(), "the launcher never published"
    return out, ended - released[0]


@contextlib.contextmanager
def _escaping(tmp_path: Path, launcher: str, escapee: str) -> Iterator[tuple[list[str], Path]]:
    """The command running *launcher* with *escapee*, and the file it touches once that runs.

    The escapee is told to end on leaving the block.
    """
    started, end = tmp_path / "escaped", tmp_path / "end"
    try:
        yield [sys.executable, "-I", "-S", "-c", launcher, str(started), escapee, str(end)], started
    finally:
        end.touch()


@pytest.mark.parametrize(("give_up_in", "stopped"), [(-1.0, False), (60.0, True)])
def test_a_silent_open_pipe_is_not_read_past_the_deadline_or_a_stop(
    give_up_in: float, stopped: bool
) -> None:
    """A pipe that stays open and silent is given up at once past the deadline or on a stop.

    The Windows branch read it plainly, whatever the two said: behind
    a writer that outlived the kill (a child the Job Object never held)
    the caller, or the stderr drain, sat in that read until the writer
    left.  Both platforms share the loop now; this is the regression on
    Windows, whose own part (the poll of the pipe) only Windows runs.
    """
    read_fd, write_fd = os.pipe()
    stop = threading.Event()
    if stopped:
        stop.set()
    with open(read_fd, "rb") as stream, ThreadPoolExecutor(1) as pool:
        read = pool.submit(_read_some, stream, 1, time.monotonic() + give_up_in, stop)
        try:
            assert read.result(timeout=10) == b""
        finally:
            os.close(write_fd)  # EOF releases a read that heeded neither


@posix_only("a descendant in its own session survives the group kill")
def test_pipes_held_by_an_escaped_descendant_are_given_up(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Stdout and stderr both stop waiting ``PIPE_GIVE_UP_SECONDS`` after the kill.

    The command itself exits at once, so the deadline is what sets
    ``timed_out``; the reads end when the shared give-up deadline
    passes, not when the holder (waiting a minute for its end) exits.
    """
    with (
        _escaping(tmp_path, _ESCAPED_HOLDER, _HOLDS_UNTIL_THE_FILE) as (command, escaped),
        caplog.at_level(logging.WARNING, logger="kiss.core.processes"),
    ):
        out, elapsed = _run_once_published(
            command, escaped, limit=1000, timeout=_ESCAPE_TIMEOUT, keep_stderr=65536
        )
    floor = _ESCAPE_TIMEOUT + PIPE_GIVE_UP_SECONDS
    assert floor <= elapsed < floor + 4.0
    assert out.stdout == b"hi\n"
    assert out.stderr == "err\n"
    assert out.timed_out is True
    assert out.truncated is False
    assert sum("giving up" in r.getMessage() for r in caplog.records) >= 2


# Writes to stderr, hands only stderr to its escapee (see ``_ESCAPES``),
# and exits at once: the command is done while a stray still holds stderr.
_ESCAPED_STDERR_HOLDER = """
import subprocess, sys
sys.stderr.write("err\\n")
sys.stderr.flush()
subprocess.Popen(
    [sys.executable, "-I", "-S", "-c", *sys.argv[2:]],
    start_new_session=True, stdout=subprocess.DEVNULL,
)
open(sys.argv[1], "w").close()
"""


@posix_only("a descendant in its own session survives the group kill")
def test_stderr_read_before_a_stray_holder_stalls_the_drain_is_kept(tmp_path: Path) -> None:
    """Stderr written by the command is kept even when its drain never reaches EOF.

    The command exits at once, so the result is decided long before
    the timeout; only its stderr pipe stays open, in a descendant that
    escaped the group.  The caller stops waiting for the drain thread
    after ``PIPE_GIVE_UP_SECONDS`` and must still report the stderr
    read so far, not an empty string.  The drain thread is told to stop
    at that point: left to its own deadline (the command's timeout plus
    the give-up), it would keep the pipe and the returned result for
    another 25 s and overwrite ``stderr`` with whatever the stray wrote
    meanwhile.  The drain is checked while the stray still holds the
    pipe: its end would let the drain finish at EOF.
    """
    with _escaping(tmp_path, _ESCAPED_STDERR_HOLDER, _WAITS_FOR_FILE) as (command, escaped):
        started = time.monotonic()
        out = run_capped(command, limit=1000, timeout=30, keep_stderr=65536)
        elapsed = time.monotonic() - started
        assert escaped.exists(), "the escapee never ran"
        drains = _drains_of(out)
        for drain in drains:
            drain.join(5)  # told to stop: on its way out, not reading on to its deadline
        assert not any(drain.is_alive() for drain in drains), "the drain outlived the call"
    assert elapsed < 30, "the finished command must not wait out the timeout"
    assert out.stderr == "err\n"
    assert out.returncode == 0
    assert out.timed_out is False
    assert out.truncated is False


def _drains_of(out: CappedOutput) -> list[threading.Thread]:
    """The stderr drain threads still running for the ``run_capped`` call that returned *out*.

    The drain is handed the call's own result (its second argument),
    so a drain of another call running meanwhile is not counted.
    ``Thread.run`` drops its target and arguments once it returns: a
    thread still holding :func:`processes._drain_stderr` is inside it.
    """
    return [
        thread for thread in threading.enumerate()
        if getattr(thread, "_target", None) is processes._drain_stderr
        and getattr(thread, "_args", (None, None))[1] is out  # dropped as the drain returns
    ]


@posix_only("a descendant in its own session survives the group kill")
def test_an_escaped_descendant_that_keeps_writing_cannot_extend_the_read(
    tmp_path: Path,
) -> None:
    """The give-up deadline is absolute: a read past it returns nothing even
    though output is ready, so a chatty escapee cannot hold the caller."""
    with _escaping(tmp_path, _ESCAPES, _SPEWS_UNTIL_THE_FILE) as (command, escaped):
        out, elapsed = _run_once_published(
            command, escaped, limit=10_000_000, timeout=_ESCAPE_TIMEOUT
        )
    floor = _ESCAPE_TIMEOUT + PIPE_GIVE_UP_SECONDS
    assert floor <= elapsed < floor + 4.0
    assert out.timed_out is True
    assert out.stdout.startswith(b"x" * 100 + b"\n")
    assert len(out.stdout) < 10_000_000


windows_only = pytest.mark.skipif(not IS_WINDOWS, reason="Job Objects are Windows'")

# Starts a grandchild (``_PID_SLEEPER``) as its first act, then sleeps.
_SPAWNS_AT_ONCE = """
import subprocess, sys, time
subprocess.Popen([sys.executable, "-I", "-S", "-c", sys.argv[1], sys.argv[2]])
time.sleep(60)
"""


class _RunsBeforeItsJob:
    """Profile hook: as the spawn goes on to put its child in a Job Object, let the child run.

    The child's first act is a grandchild that publishes *pid_file*;
    ``ran`` tells whether it did in the two seconds waited here.
    """

    def __init__(self, pid_file: Path) -> None:
        self.pid_file = pid_file
        self.ran: bool | None = None

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is processes._windows_enrol_in_job.__code__:
            deadline = time.monotonic() + 2
            while not self.pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.ran = self.pid_file.exists()


@windows_only
def test_a_child_starts_no_descendant_before_it_is_in_its_job(tmp_path: Path) -> None:
    """A child runs only once it is in its Job Object, so a kill takes every descendant.

    Windows puts a new process in the jobs of its parent, and in none
    its parent joins later.  The child used to run from its creation
    and was put in its job afterwards: a launcher quick to start its
    worker (it has two seconds here, the spawn held at that point) left
    it outside the job, where the kill of the group did not reach it.
    The child is now created suspended and resumed once it is in the job.
    """
    pid_file = tmp_path / "grandchild.pid"
    hook = _RunsBeforeItsJob(pid_file)
    with _profiled(hook):
        proc = popen_process_group(
            [sys.executable, "-I", "-S", "-c", _SPAWNS_AT_ONCE, _PID_SLEEPER, str(pid_file)]
        )
    try:
        assert hook.ran is False, "the child ran before it was in its Job Object"
        grandchild = _wait_for_pid_file(pid_file)
        kill_process_tree(proc)
        proc.wait(timeout=10)
        deadline = time.monotonic() + 10
        while pid_alive(grandchild) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not pid_alive(grandchild), "a descendant outlived the kill of its group"
    finally:
        # A grandchild the job missed sleeps out its minute: its bare pid is never signalled.
        if proc.returncode is None:
            kill_process_tree(proc)
            proc.wait(timeout=10)


class _Spawner(threading.Thread):
    """Start a minute's sleeper with :func:`popen_process_group`, keeping what the call raised."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.raised: BaseException | None = None

    def run(self) -> None:
        try:
            popen_process_group(_py("import time; time.sleep(60)"))
        except BaseException as exc:  # the injected Stop is the expected outcome
            self.raised = exc


def _registering_its_job(worker: threading.Thread) -> FrameType:
    """Wait until *worker* waits for the job registry's lock; its frame enrolling the child."""
    deadline = time.monotonic() + 30
    while True:
        frame = sys._current_frames().get(worker.ident or 0)
        if frame is not None and frame.f_code is locked_call.__code__:
            caller = frame.f_back
            if caller is not None and caller.f_code is processes._windows_enrol_in_job.__code__:
                return caller
        assert time.monotonic() < deadline, "the spawn never reached the job registry"
        time.sleep(0.005)


def _is_open_job(handle: int) -> bool:
    """Whether *handle* is an open handle on a Job Object."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    accounting = ctypes.create_string_buffer(48)  # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION
    return bool(
        kernel32.QueryInformationJobObject(
            ctypes.c_void_p(handle), 1, accounting, len(accounting), None
        )
    )


@windows_only
@pytest.mark.parametrize("deferred", [True, False], ids=["the task's Stop", "another exception"])
def test_a_stop_while_the_job_is_registered_leaves_its_handle_owned_or_closed(
    deferred: bool,
) -> None:
    """A Stop landing while the child's Job Object is registered does not leak the job's handle.

    The registration waits for the registry's lock (held here, as by
    another task's spawn or kill) with the child already in the job.
    The spawn stopped deferring the Stop once ``Popen`` had returned,
    so it was raised in that wait: the child was killed, and the handle,
    which the registry did not hold yet, stayed open for good.  The Stop
    is now deferred until the job is registered and the child killed
    with it; any other exception raised in the wait (set here the way
    the interpreter sets one, past the deferral) closes the handle it
    leaves unregistered.
    """
    worker = _Spawner()
    processes._WINDOWS_JOBS_LOCK.acquire()
    try:
        worker.start()
        enrolment = _registering_its_job(worker)
        job, proc = enrolment.f_locals["job"], enrolment.f_locals["proc"]
        if deferred:
            assert inject_async_exception(worker.ident or 0, KeyboardInterrupt) == 1
        else:
            assert inject(worker) == 1
    finally:
        processes._WINDOWS_JOBS_LOCK.release()
    try:
        worker.join(30)
        assert isinstance(worker.raised, KeyboardInterrupt)
        assert proc.returncode is not None, "the child was left running after the Stop"
        assert processes._WINDOWS_JOBS.get(proc.pid) == job or not _is_open_job(job), (
            "the job's handle is open and nothing owns it"
        )
    finally:
        if proc.returncode is None:
            kill_process_tree(proc)
            proc.wait(timeout=10)


class _RaisesOnceTheJobExists:
    """Trace function: has *raise_here* raise in the spawning thread once its job exists.

    That is the first line of ``_windows_enrol_in_job`` reached with the
    new job's handle in a local (``jobs``, or ``job``): the child is not
    in the job yet, and no registry holds the handle (kept in ``job``).
    With *registered*, it is the return of the function that registers
    the job instead.
    """

    def __init__(self, raise_here: Callable[[], object], registered: bool) -> None:
        self.raise_here = raise_here
        where = processes._windows_record_job if registered else processes._windows_enrol_in_job
        self.code = where.__code__
        self.event = "return" if registered else "line"
        self.job: int | None = None

    def __call__(self, frame: FrameType, event: str, arg: object) -> Any:
        if frame.f_code is not self.code:
            return None
        if event == self.event and self.job is None:
            made = [*frame.f_locals.get("jobs", ()), frame.f_locals.get("job")]
            if made[0]:
                self.job = made[0]
                self.raise_here()
        return self


@windows_only
@pytest.mark.parametrize(
    ("deferred", "registered"),
    [(True, False), (False, False), (False, True)],
    ids=["an interrupt", "another exception", "another exception, the job registered"],
)
def test_an_exception_once_the_job_exists_leaves_its_handle_owned_or_closed(
    deferred: bool, registered: bool, sigint_raises_keyboard_interrupt: None
) -> None:
    """An exception raised once the child's Job Object exists does not leak the job's handle.

    The handler that closes an unregistered handle covered the
    registration only: an exception raised between the call that
    creates the job and that registration (the interrupt of a
    ``SIGINT``, which the Stop injector's deferral does not hold back)
    killed the child and left the handle open with no owner.  The
    interrupt is now raised once the job is registered, and the handle
    is owned from the call that creates it, so any other exception
    raised from there on (set here the way the interpreter sets one)
    closes it, unless the registry holds it by then: a registered job
    stays open for the kill of the child's group.
    """
    proc: subprocess.Popen[bytes] = object.__new__(subprocess.Popen)
    raise_here = (
        partial(signal.raise_signal, signal.SIGINT)
        if deferred
        else partial(inject, threading.main_thread())
    )
    hook = _RaisesOnceTheJobExists(raise_here, registered)
    tracing = sys.gettrace()
    sys.settrace(hook)
    try:
        with pytest.raises(KeyboardInterrupt):
            start_process_group(proc, _py("pass"))
    finally:
        sys.settrace(tracing)
    try:
        assert hook.job is not None, "the spawn made no Job Object"
        assert proc.returncode is not None, "the child was left running after the exception"
        assert (processes._WINDOWS_JOBS.get(proc.pid) == hook.job) == _is_open_job(hook.job), (
            "the job's handle is open with no owner, or closed with one"
        )
    finally:
        if proc.returncode is None:
            kill_process_tree(proc)
            proc.wait(timeout=10)


# Starts as many sleeping threads as its argument says (fewer where the OS has no room for
# them all), then prints how many: Windows takes longer to end such a process than one with
# a single thread.  No thread is waited for (``threading.Thread.start`` waits for its thread
# to run: minutes for 2000 of them while every core is busy).
_SLEEPS_IN_THREADS = """
import _thread, sys, time
threads = 0
try:
    while threads < int(sys.argv[1]):
        _thread.start_new_thread(time.sleep, (60,))
        threads += 1
except RuntimeError:
    pass
print(threads, flush=True)
time.sleep(60)
"""


@windows_only
def test_a_file_a_group_held_can_be_deleted_once_the_group_is_terminated(tmp_path: Path) -> None:
    """``terminate_process_group`` returns once every process of the group has exited.

    Windows ends the processes of a terminated Job Object one after another, and a process
    holds its files until it has exited.  The wait was for the leader alone: a member that
    takes longer to end (2000 threads here; the JVM behind a launcher script) still had the
    file it prints into open when the call returned, and the file could not be deleted (the
    empty capture of a signal-cli stopped at its deadline stayed in ``received/``).
    """
    held = tmp_path / "held"
    with held.open("xb") as out:
        proc = popen_process_group(
            [sys.executable, "-I", "-S", "-c", _SPAWNS_AT_ONCE, _SLEEPS_IN_THREADS, "2000"],
            stdin=subprocess.DEVNULL, stdout=out,
        )
    try:
        deadline = time.monotonic() + 60
        while not held.stat().st_size:
            assert time.monotonic() < deadline, "the member did not start its threads"
            time.sleep(0.05)
        # A wait for the leader alone left the file of a member with 500 threads undeletable.
        assert int(held.read_text()) >= 500, "the OS had no room for the member's threads"
        terminate_process_group(proc, grace=30)  # the wait is under test, not its length
        held.unlink()  # refused (``PermissionError``) while a process of the group has it open
    finally:
        if proc.returncode is None:
            kill_process_tree(proc)
            proc.wait(timeout=10)


class _StopsHoldingHandles:
    """Trace function: injects a Stop into its thread once the function of *code* holds a handle.

    That is the first line of it reached with a process handle in ``handle``
    (opened, not listed yet), in ``pinned`` (listed, not closed yet) or in the
    list it is to call ``_windows_unpin_members`` with (on the way to the closing).
    """

    def __init__(self, code: CodeType) -> None:
        self.code = code
        self.handles: list[int] = []

    def __call__(self, frame: FrameType, event: str, arg: object) -> Any:
        if frame.f_code is not self.code:
            return None
        if event == "line" and not self.handles:
            names = frame.f_locals
            if names.get("fn") is processes._windows_unpin_members:
                held = names["args"][0]
            else:
                held = [names.get("handle"), *names.get("pinned", [])]
            self.handles = [handle for handle in held if handle]
            if self.handles:
                inject_async_exception(threading.get_ident(), KeyboardInterrupt)
        return self


def _is_open_process(handle: int) -> bool:
    """Whether *handle* is an open handle on a process."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    return bool(kernel32.GetProcessId(ctypes.c_void_p(handle)))


@windows_only
@pytest.mark.parametrize(
    "where",
    ["_windows_pin_job_members", "_windows_unpin_members", "call_without_injection"],
    ids=["opened, not listed", "listed, not closed", "on the way to the closing"],
)
def test_a_stop_while_a_groups_processes_are_held_open_leaves_no_handle_open(
    where: str, tmp_path: Path
) -> None:
    """A Stop landing while ``terminate_process_group`` holds process handles closes them all.

    It opens a handle on each process of the group's Job Object to wait for its end.  A
    Stop raised between the opening of a handle and its entry in the list, between two
    closings, or on the way into the call that keeps a Stop out of the closing, left a
    handle open for good, and the number of its process taken with it.  The Stop is now
    raised once the handles are all listed, or all closed.
    """
    pid_file = tmp_path / "pid"
    proc = popen_process_group(
        [sys.executable, "-I", "-S", "-c", _SPAWNS_AT_ONCE, _PID_SLEEPER, str(pid_file)]
    )
    try:
        _wait_for_pid_file(pid_file)
        hook = _StopsHoldingHandles(getattr(processes, where).__code__)
        tracing = sys.gettrace()
        sys.settrace(hook)
        try:
            with pytest.raises(KeyboardInterrupt):
                terminate_process_group(proc)
        finally:
            sys.settrace(tracing)
        assert hook.handles, "no process of the group was held open"
        assert [handle for handle in hook.handles if _is_open_process(handle)] == []
    finally:
        if proc.returncode is None:
            kill_process_tree(proc)
            proc.wait(timeout=10)
