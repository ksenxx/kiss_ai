# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The wait primitive of the Bash tools (P9 of the 2026-10-24 trajectory audit).

``bash_job(action="wait", until=<regex>)`` returns as soon as the job's
log matches; a foreground ``sleep N`` over 30 s is refused;
``Bash(on_timeout="background")`` leaves a command that outlives its
deadline running as a job; ``Bash(background=True, machine=...)`` needs
a registered SSH machine.
"""

from __future__ import annotations

import base64
import contextlib
import ctypes
import functools
import inspect
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

from kiss.agents.sorcar.useful_tools import (
    _SUPERVISE_LOG_MATCHER,
    BackgroundJob,
    UsefulTools,
    _log_matches,
    _match_log_until,
    _run_log_matcher,
    _start_log_matcher,
)
from kiss.core import tool_interrupt
from kiss.core.processes import kill_env_marked, kill_process_tree, popen_process_group
from kiss.tests.agents.sorcar.conftest import job_id
from kiss.tests.conftest import IS_WINDOWS, source_pinned_env
from kiss.tests.lock_injection import stop_as_it_takes_its_lock, stranded_threads

#: The environment entry ``_MARK=<tmp_path>`` marks every process a test of this module starts.
_MARK = "KISS_TEST_WAIT_PRIMITIVE"


@pytest.fixture()
def marked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Mark every process the test starts; ``SIGKILL`` the marked ones left when it ends.

    A process keeps the entry its parent gave it (a job, a matcher, the
    worker of a matcher whose supervisor or owner is gone), so a failed
    assertion leaves nothing running, and no process is signalled by a
    pid read from a listing of all processes (:func:`kill_env_marked`
    holds a pidfd on Linux).
    """
    monkeypatch.setenv(_MARK, str(tmp_path))
    yield
    kill_env_marked(f"{_MARK}={tmp_path}")


@pytest.fixture()
def tools(tmp_path: Path, marked: None) -> Iterator[UsefulTools]:
    """``UsefulTools`` in *tmp_path* with a stop event; its jobs are killed at the end.

    Through each job's ``kill`` event, which its watcher acts on, not
    ``bash_job(action="kill")``: that reads the job's verdict, whose lock
    a failed lock-injection test may have left held.  ``marked`` then
    kills whatever is left.
    """
    tools = UsefulTools(stop_event=threading.Event(), work_dir=str(tmp_path))
    yield tools
    for job in list(tools._jobs.values()):
        job.kill.set()


def _start_noted(log: Path, pattern: str, children: list[subprocess.Popen]) -> subprocess.Popen:
    """Start the matcher of *log* for *pattern*, noting the child in *children*."""
    children.append(_start_log_matcher(log, re.compile(pattern)))
    return children[-1]


def test_wait_until_returns_when_the_log_matches(tmp_path: Path, tools: UsefulTools) -> None:
    job = job_id(
        tools.Bash("echo starting; sleep 0.5; echo READY now; sleep 20", "job", background=True)
    )
    before = time.monotonic()
    report = tools.bash_job(job, action="wait", until=r"READY \w+", timeout_seconds=15)
    assert time.monotonic() - before < 10
    assert "running (pid" in report and "READY now" in report
    # "[" does not compile; a NUL or a lone surrogate cannot reach the matcher child as a
    # program argument (the child was never started and the wait ran to its deadline); a
    # repeat count too large and groups nested too deep raised out of the tool.
    for bad in ("[", "READY|\x00", "READY|\ud800", "a{5000000000}", "(" * 900 + ")" * 900):
        assert tools.bash_job(job, action="wait", until=bad, timeout_seconds=1).startswith(
            "Error: until is not a valid regular expression"
        )
    # A launch the arguments themselves refuse is reported like one the system refuses.
    failed: list[str] = []
    start = functools.partial(_start_log_matcher, tmp_path / "x.log", re.compile("\x00"))
    _run_log_matcher(start, threading.Event(), [], time.monotonic() + 5, threading.Event(), failed)
    assert len(failed) == 1 and failed[0].startswith("embedded null ")
    # The owner of a matcher closes the child's stdin pipe (its lifeline) itself: left to the
    # collector, the daemon kept the pipe open for as long as anything referred to the child.
    children: list[subprocess.Popen] = []
    matched = threading.Event()
    (tmp_path / "x.log").write_text("READY\n")
    start = functools.partial(_start_noted, tmp_path / "x.log", "READY", children)
    _run_log_matcher(start, threading.Event(), [], time.monotonic() + 15, matched, [])
    assert matched.is_set() and children[0].stdin is not None and children[0].stdin.closed


def test_wait_until_finds_a_match_that_straddles_two_scans(tools: UsefulTools) -> None:
    """The log is scanned once a second; a match whose end arrives after a scan is found.

    The public wait first (whether its first scan sees the match split
    depends on how fast the matcher starts), then the worker's loop
    with the end of the match appended right after a scan that missed.
    """
    job = job_id(
        tools.Bash("printf READY-; sleep 1.5; echo GO; sleep 20", "job", background=True)
    )
    before = time.monotonic()
    report = tools.bash_job(job, action="wait", until="READY-GO", timeout_seconds=15)
    assert time.monotonic() - before < 10
    assert "running (pid" in report and "READY-GO" in report
    log = tools._jobs[job].log_path.with_name("split.log")
    log.write_text("READY-")
    scans: list[bool] = []

    def hook(frame: FrameType, event: str, arg: Any) -> Any:
        if frame.f_code is not _log_matches.__code__:
            return None
        if event == "return":
            scans.append(arg)
            if scans == [False]:
                with log.open("a") as appended:
                    appended.write("GO\n")
            elif not arg:  # the loop would scan for good: end it
                raise AssertionError(f"the scan after the append missed: {scans}")
        return hook

    previous = sys.gettrace()
    sys.settrace(hook)
    try:
        _match_log_until(str(log), "READY-GO")
    finally:
        sys.settrace(previous)
    assert scans == [False, True]


def test_log_matches_searches_the_whole_log(tmp_path: Path) -> None:
    """Anchored and multi-line patterns keep their meaning across appends."""
    log = tmp_path / "job.log"
    log.write_bytes(b"START\n" + b"x" * 10_000)
    assert _log_matches(log, re.compile(r"START[\s\S]*END")) is False
    assert _log_matches(log, re.compile(r"^END", re.MULTILINE)) is False
    with log.open("ab") as appended:
        appended.write(b"\nEND\n")
    assert _log_matches(log, re.compile(r"START[\s\S]*END")) is True
    assert _log_matches(log, re.compile(r"^END", re.MULTILINE)) is True
    # Anchored to the start of the whole log, not of the appended tail.
    assert _log_matches(log, re.compile(r"\AEND")) is False
    assert _log_matches(tmp_path / "missing.log", re.compile("END")) is False


def test_the_matcher_takes_no_module_from_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marked: None
) -> None:
    """Neither matcher interpreter imports a module planted in the working directory.

    ``python -c`` looks there first, and the owner's matcher runs
    unconfined in a folder the owner may share with another user of the
    machine: the supervisor imports ``threading``, the worker ``kiss``.
    """
    marker = tmp_path / "imported"
    planted = tmp_path / "shared"
    (planted / "kiss").mkdir(parents=True)
    for module in (planted / "threading.py", planted / "kiss" / "__init__.py"):
        module.write_text(f"open({str(marker)!r}, 'a').write(__name__ + '\\n')\n")
    log = tmp_path / "job.log"
    log.write_text("READY\n")
    monkeypatch.chdir(planted)
    matcher = _start_log_matcher(log, re.compile("READY"))
    try:
        status = matcher.wait(timeout=30)
    finally:
        try:
            if matcher.poll() is None:
                kill_process_tree(matcher)
                matcher.wait(timeout=5)
        finally:
            assert matcher.stdin is not None
            matcher.stdin.close()
    assert not marker.exists(), f"the matcher imported {marker.read_text().split()}"
    assert status == 0


def test_wait_until_still_ends_at_exit_or_deadline(tools: UsefulTools) -> None:
    job = job_id(tools.Bash("echo done-quickly", "job", background=True))
    report = tools.bash_job(job, action="wait", until="never-printed", timeout_seconds=10)
    assert "exited with code 0" in report
    slow = job_id(tools.Bash("sleep 20", "slow", background=True))
    before = time.monotonic()
    report = tools.bash_job(slow, action="wait", until="never", timeout_seconds=0.5)
    assert time.monotonic() - before < 5 and "running (pid" in report


def _cpu_seconds(ps_time: str) -> float:
    """Return the seconds of a ``ps`` ``time`` field (``[[dd-]hh:]mm:ss`` or ``mm:ss.hh``)."""
    days, _, clock = ps_time.rpartition("-")
    seconds = 0.0
    for part in clock.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds + float(days or 0) * 86400


def _processes_naming(text: str) -> dict[int, float]:
    """Return ``{pid: CPU seconds}`` of the live processes whose command line holds *text*.

    ``ps`` (procps and BSD alike) rather than ``/proc``, which macOS
    lacks; Windows has no ``ps``, so there ``Win32_Process`` is listed
    with CPU seconds already computed.  A listing that fails or takes
    over 20 s raises instead of reporting no process.  An observation
    only: nothing is signalled by a pid it reports (the number may have
    passed to another process by then).

    The listing holds the command line of every process of the machine,
    so it is read as bytes and decoded leniently: read as text, one byte
    of another test's process that is no UTF-8 ended the thread that
    read it, and the whole listing was ``None``.  On Windows a command
    line comes as the Base64 of its UTF-8 and is found whatever
    characters *text* has; ``ps`` writes one as its locale lets it (a
    character that the locale lacks as ``?`` or in meta notation), so
    there a *text* that is not ASCII is sure to be found under a UTF-8
    locale only.
    """
    if sys.platform == "win32":
        command = [
            "powershell", "-NoProfile", "-Command",
            # [double]: a process whose times are not readable reports $null.
            # InvariantCulture: the seconds have a point, whatever the user's
            # regional format is (``-f`` writes "0,125" for a German one).
            # Base64: PowerShell writes text in the console's code page, in which
            # an "é" is a byte that is no UTF-8 and other characters are lost; a
            # ``-c`` program's newlines stay inside the one line of its process.
            "Get-CimInstance Win32_Process | ForEach-Object { [string]::Format("
            "[Globalization.CultureInfo]::InvariantCulture, '{0} {1:F3} {2}', "
            "$_.ProcessId, [double](($_.UserModeTime + $_.KernelModeTime) / 1e7), "
            "[Convert]::ToBase64String("
            "[Text.Encoding]::UTF8.GetBytes([string]$_.CommandLine))) }",
        ]
    else:
        command = ["ps", "-A", "-ww", "-o", "pid=,time=,args="]
    listing = subprocess.run(command, capture_output=True, check=True, timeout=20)
    found = {}
    for line in listing.stdout.decode(errors="replace").splitlines():
        fields = line.split(None, 2)
        if len(fields) != 3:  # a process without a command line
            continue
        named = fields[2]
        if sys.platform == "win32":
            named = base64.b64decode(named, validate=True).decode(errors="replace")
        if text in named:
            found[int(fields[0])] = _cpu_seconds(fields[1])
    return found


@pytest.mark.timeout(120)
def test_wait_until_with_a_catastrophic_pattern_still_ends_at_the_deadline(
    tools: UsefulTools,
) -> None:
    """A backtracking ``until`` (2026-11-04 audit S5 F1) no longer holds the task thread.

    ``(a+)+$`` against 28 ``a`` and a ``!`` keeps ``re`` busy for tens of
    seconds (every two more ``a`` quadruple it); the wait must still end
    at its deadline, and at a Stop, with no matcher process left behind.
    The Stop is set once the matcher has spent a CPU second searching.
    """
    assert tools.stop_event is not None
    job = job_id(tools.Bash("printf '%s\\n' '" + "a" * 28 + "!'; sleep 30", "job",
                            background=True))
    log = tools._jobs[job].log_path
    deadline = time.monotonic() + 10
    while "!" not in log.read_text() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert "!" in log.read_text(), "the job never printed its line"
    before = time.monotonic()
    report = tools.bash_job(job, action="wait", until=r"(a+)+$", timeout_seconds=1)
    assert time.monotonic() - before < 8, "the regex held the wait past its deadline"
    assert "running (pid" in report
    assert _nothing_names(log), "the matcher outlived the wait"
    pool = ThreadPoolExecutor(1)
    waiting = pool.submit(tools.bash_job, job, action="wait", until=r"(a+)+$", timeout_seconds=60)
    try:
        deadline = time.monotonic() + 30
        while _matcher_cpu(log, os.getpid()) < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert _matcher_cpu(log, os.getpid()) >= 1, "the matcher never backtracked"
        before = time.monotonic()
        tools.stop_event.set()
        report = waiting.result(timeout=8)
        assert time.monotonic() - before < 8, "the regex held the wait past the Stop"
        # The Stop ends the job as well (its watcher kills the group): the report is the
        # job's status as the wait ended, before that kill or after it.  Windows has no
        # signal to name: a killed process exits with code 1 there.
        killed = "exited with code 1" if IS_WINDOWS else "killed by signal"
        statuses = (f"Job {job}: running (pid", f"Job {job}: {killed}")
        assert report.startswith(statuses), report
        assert _nothing_names(log), "the matcher outlived the Stop"
    finally:
        tools.stop_event.set()
        pool.shutdown(wait=False)


# Starts a job, lowers RLIMIT_NOFILE (the limit is the process's, hence a child), waits on
# the job with an ``until``, and prints the seconds the wait took and its report.
_WAIT_WITH_NO_FD_LEFT = """
import os, resource, sys, time
from kiss.agents.sorcar.useful_tools import UsefulTools
tools = UsefulTools(work_dir=sys.argv[1])
job = tools.Bash("sleep 30", "job", background=True).split()[3]
try:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    listed = {int(name) for name in os.listdir("/proc/self/fd")}
    unused = [fd for fd in range(max(listed) + 3) if fd not in listed]
    resource.setrlimit(resource.RLIMIT_NOFILE, (unused[1], hard))
    before = time.monotonic()
    try:
        report = tools.bash_job(job, action="wait", until="NEVER", timeout_seconds=20)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    print(f"{time.monotonic() - before:.3f}", report)
finally:
    tools.bash_job(job, action="kill")
"""


@pytest.mark.timeout(90)
@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="counts open fds through /proc")
def test_a_failed_matcher_launch_ends_the_wait_with_an_error(tmp_path: Path, marked: None) -> None:
    """A matcher that cannot be started (no file descriptor left) fails the wait at once.

    The launch ran before the matcher thread's ``try``: an ``OSError``
    there (the daemon at its fd or process limit) ended the thread
    silently, so the wait ran to its full deadline without ever
    searching the log and returned a normal report (A14-3 claude).
    The limit is lowered for real: ``RLIMIT_NOFILE`` set to the second
    fd number the listing left unused makes the matcher's pipes fail
    with ``EMFILE``. Only that fd and the listing's own stay usable,
    whatever holes earlier tests left in the fd table (the open count
    plus one left a free number in every hole).  The limit is lowered in
    a child interpreter: lowered in pytest's, it bound every thread of
    the worker, not just the launch under test.
    """
    run = subprocess.run(
        [sys.executable, "-c", _WAIT_WITH_NO_FD_LEFT, str(tmp_path)],
        capture_output=True, text=True, timeout=60, check=False, env=source_pinned_env(),
    )
    seconds, _, report = run.stdout.partition(" ")
    assert run.returncode == 0 and seconds, run.stdout + run.stderr
    assert float(seconds) < 5, "the wait ran on without a matcher"
    assert report.startswith("Error: could not start the log matcher for until='NEVER':"), report


@pytest.mark.timeout(120)
@pytest.mark.skipif(
    sys.platform != "linux" or not hasattr(os, "pidfd_open"),
    reason="ulimit -v (RLIMIT_AS) is enforced on Linux; the supervisor is killed by pidfd",
)
def test_a_supervisor_that_dies_early_leaves_no_worker_behind(
    tmp_path: Path, tools: UsefulTools
) -> None:
    """The matcher's worker ends with its supervisor, however that one ended (B/S13-F6).

    First a supervisor that cannot start its watcher thread, for real:
    a 1 GB default thread stack (``ulimit -s``) cannot be mapped in
    512 MB of address space (``ulimit -v``).  It exited with the worker
    left running, watched by nothing.  Then the supervisor of a running
    wait killed from outside: the wait's owner reaped it and left the
    worker searching for good, and the wait ran on to its deadline
    with nothing searching the log; it ends with an error now.  The
    supervisor is killed through a pidfd opened as its ``Popen`` returned
    (its owner reaps it only after it exited), so the signal reaches it
    or nothing.
    """
    log = tmp_path / "alone.log"
    with (tmp_path / "stderr.txt").open("w") as errors:
        subprocess.run(
            ["bash", "-c", 'ulimit -s 1048576 && ulimit -v 524288 && exec "$@"', "bash",
             sys.executable, "-c", _SUPERVISE_LOG_MATCHER,
             sys.executable, "-c", "import time; time.sleep(60)", str(log)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors,
            timeout=60, check=False,
        )
    assert "can't start new thread" in (tmp_path / "stderr.txt").read_text()
    assert _nothing_names(log), "the worker outlived a supervisor that had no watcher"
    job = job_id(tools.Bash("sleep 30", "job", background=True))
    log = tools._jobs[job].log_path
    supervisors: list[int] = []

    def hook(frame: FrameType, event: str, arg: Any) -> Any:
        """Pin the supervisor that ``_start_log_matcher`` started for *log*, and nothing else."""
        if frame.f_code is not _start_log_matcher.__code__ or frame.f_locals["log_path"] != log:
            return None
        if event == "return" and arg is not None:
            supervisors.append(os.pidfd_open(arg.pid))
        return hook

    pool = ThreadPoolExecutor(1)
    previous = threading.gettrace()
    threading.settrace(hook)
    waiting = pool.submit(
        tools.bash_job, job, action="wait", until="NEVER", timeout_seconds=30
    )
    try:
        deadline = time.monotonic() + 20
        while (
            not supervisors or len(_processes_naming(str(log))) < 2
        ) and time.monotonic() < deadline:  # the hook pinned the supervisor, which started
            time.sleep(0.05)
        threading.settrace(previous)  # type: ignore[arg-type]
        assert len(_processes_naming(str(log))) >= 2, "the matcher's worker never started"
        assert len(supervisors) == 1, supervisors
        signal.pidfd_send_signal(supervisors[0], signal.SIGKILL)
        assert _nothing_names(log), "the worker outlived its killed supervisor"
        assert waiting.result(10).startswith(
            "Error: could not start the log matcher for until='NEVER': it exited with status -9"
        )
    finally:
        threading.settrace(previous)  # type: ignore[arg-type]
        tools.stop_event.set()  # type: ignore[union-attr]
        with contextlib.suppress(Exception):  # no pidfd is published after the close below
            waiting.result(30)
        for pidfd in supervisors:
            os.close(pidfd)
        pool.shutdown(wait=False)


# Searches 100 kB with files limited to 1 kB (the limit is the process's, hence a child):
# the spool cannot be written.  Prints the files left in the temporary directory.
_SEARCH_ON_A_FULL_DISK = """
import os, re, resource, sys, tempfile, threading, time
from kiss.agents.sorcar.useful_tools import _search_output
tempfile.tempdir = sys.argv[1]
resource.setrlimit(resource.RLIMIT_FSIZE, (1000, resource.getrlimit(resource.RLIMIT_FSIZE)[1]))
try:
    _search_output("x" * 100000, re.compile("x"), threading.Event(), [], time.monotonic() + 5,
                   threading.Event())
except OSError:
    print("left:", os.listdir(sys.argv[1]))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_FSIZE is POSIX")
def test_a_spool_that_cannot_be_written_is_removed(tmp_path: Path) -> None:
    """An ``until`` search whose spool file fails mid-write leaves no file behind (A/S13-F7)."""
    run = subprocess.run(
        [sys.executable, "-c", _SEARCH_ON_A_FULL_DISK, str(tmp_path)],
        capture_output=True, text=True, timeout=120, check=False, env=source_pinned_env(),
    )
    assert run.stdout.strip() == "left: []", run.stdout + run.stderr


@pytest.mark.timeout(60)
def test_stop_at_the_matcher_launch_leaves_no_matcher_behind(tools: UsefulTools) -> None:
    """A Stop landing as the matcher comes into existence (2026-11-04 review R1) still ends it.

    The runner's Stop lands at any check point of the waiting thread's
    bytecode, including the one right after the matcher's ``Popen``
    returned and before any handle a ``finally`` could kill is bound.
    The hook delivers ``KeyboardInterrupt`` to that thread exactly as the
    matcher's process appears (raised in place when the spawn runs on it,
    injected as the runner does when it runs elsewhere) and keeps the
    process to check that its owner killed and reaped it.
    """
    job = job_id(tools.Bash("sleep 30", "job", background=True))
    log = tools._jobs[job].log_path
    waiting = threading.get_ident()
    spawned: list[subprocess.Popen[Any]] = []

    def hook(frame: FrameType, event: str, arg: Any) -> Any:
        if frame.f_code is not popen_process_group.__code__:
            return None
        if event == "return":
            spawned.append(arg)
            if threading.get_ident() == waiting:
                raise KeyboardInterrupt("Stop at the matcher launch")
            ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_ulong(waiting), ctypes.py_object(KeyboardInterrupt)
            )
        return hook

    previous, previous_threads = sys.gettrace(), threading.gettrace()
    try:
        threading.settrace(hook)
        sys.settrace(hook)
        with pytest.raises(KeyboardInterrupt):
            tools.bash_job(job, action="wait", until="NEVER", timeout_seconds=30)
    finally:
        sys.settrace(previous)
        threading.settrace(previous_threads)  # type: ignore[arg-type]
    try:
        assert spawned, "no matcher was started"
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and (
            spawned[0].returncode is None or _processes_naming(str(log))
        ):
            time.sleep(0.05)
        assert spawned[0].returncode is not None, "the matcher was not reaped by its owner"
        assert _processes_naming(str(log)) == {}, "the matcher outlived the Stop"
    finally:
        for process in spawned:
            if process.poll() is None:
                kill_process_tree(process)
            process.wait(timeout=5)


@pytest.mark.timeout(60)
def test_stop_at_the_cleanup_entry_leaves_no_matcher_behind(tools: UsefulTools) -> None:
    """A Stop landing as the wait's cleanup begins (2026-11-04 review R2) still ends the matcher.

    The first statement of the wait's ``finally`` tells the matcher's
    owner to end it; a forced Stop landing right there skips the whole
    cleanup, so the owner must end the matcher on its own.  First a real
    ``bash_job`` tool call, interrupted through the production
    ``interrupt_tool_call`` once the waiting thread is held at that
    statement (the watchdog's injection lands there), which the owner
    must learn of through the event captured on the waiting thread;
    then, with no tool call and no task stop event, a ``KeyboardInterrupt``
    raised there, which leaves the owner the deadline alone.  The test
    sets the skipped notification only in its own emergency cleanup.
    """
    source, first = inspect.getsourcelines(UsefulTools._wait_for_job)
    cleanup = first + next(i for i, line in enumerate(source) if line.strip() == "done.set()")
    token = tool_interrupt.new_tool_call("bash_job")
    owned: dict[str, Any] = {}

    def hook(frame: FrameType, event: str, arg: Any) -> Any:
        if frame.f_code is not UsefulTools._wait_for_job.__code__:
            return None
        if event == "line" and frame.f_lineno == cleanup:
            owned.update(done=frame.f_locals["done"], owner=frame.f_locals["matcher"])
            if tool_interrupt.current_tool_call() is None:
                raise KeyboardInterrupt("Stop at the cleanup entry")
            assert tool_interrupt.interrupt_tool_call(token.thread_ident, call_id=token.call_id)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:  # the watchdog's injection lands here
                time.sleep(0.02)
            raise AssertionError("the Stop was not injected")
        return hook

    def stopped_at_cleanup(command: str, stop: type[BaseException], timeout: float) -> None:
        job = job_id(tools.Bash(command, "job", background=True))
        log = tools._jobs[job].log_path
        owned.clear()
        previous = sys.gettrace()
        sys.settrace(hook)
        try:
            with pytest.raises(stop):
                tools.bash_job(job, action="wait", until="NEVER", timeout_seconds=timeout)
        finally:
            sys.settrace(previous)
        try:
            assert owned and not owned["done"].is_set(), "the Stop did not skip the cleanup"
            owned["owner"].join(timeout=5)
            assert not owned["owner"].is_alive(), "the matcher's owner outlived the Stop"
            assert _nothing_names(log), "the matcher outlived the Stop"
        finally:
            if "done" in owned:
                owned["done"].set()

    tool_interrupt.register_tool_call(token)
    try:
        stopped_at_cleanup("sleep 0.3", tool_interrupt.ToolCallInterrupted, 30)
    finally:
        tool_interrupt.unregister_tool_call(token)
    stopped_at_cleanup("sleep 30", KeyboardInterrupt, 0.5)


# A process that starts a matcher for its log and pattern, then lives for the given seconds.
# It keeps the Popen: on Windows a collected Popen closes the matcher's stdin pipe at once
# (POSIX keeps a running child's Popen alive in subprocess._active), ending the matcher.
_OWNER = """
import re, sys, time
from pathlib import Path
from kiss.agents.sorcar.useful_tools import _start_log_matcher
matcher = _start_log_matcher(Path(sys.argv[1]), re.compile(sys.argv[2]))
time.sleep(float(sys.argv[3]))
"""


def _nothing_names(log: Path) -> bool:
    """Return whether no live process names *log* on its command line, waiting up to 3 s."""
    deadline = time.monotonic() + 3
    while _processes_naming(str(log)) and time.monotonic() < deadline:
        time.sleep(0.05)
    return _processes_naming(str(log)) == {}


def _matcher_cpu(log: Path, owner: int) -> float:
    """Return the CPU seconds the processes naming *log* other than *owner* have used."""
    return sum(cpu for pid, cpu in _processes_naming(str(log)).items() if pid != owner)


@pytest.mark.timeout(90)
def test_a_process_is_listed_beside_one_named_in_another_encoding(
    tmp_path: Path, marked: None
) -> None:
    """A process is found by its command line whatever the other processes are named.

    The listing names every process of the machine.  On Windows PowerShell writes text in
    the console's encoding, in which an ``é`` is one byte that is no UTF-8: a full run
    there (2026-12-28) had such a process of another test beside it, and the listing,
    read as text then, was ``None``.  There the name that is looked for has an accent as
    well (a folder of a user who is called so): the listing gives it as it is.  ``ps``
    writes it as its locale lets it, so elsewhere the name is plain.
    """
    sleeping = [sys.executable, "-c", "import time; time.sleep(60)"]
    name = str(tmp_path / ("named-é" if IS_WINDOWS else "named"))
    children = [subprocess.Popen([*sleeping, "café"]), subprocess.Popen([*sleeping, name])]
    try:
        deadline = time.monotonic() + 30
        while children[1].pid not in _processes_naming(name) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert children[1].pid in _processes_naming(name)
    finally:
        for child in children:
            child.kill()
            child.wait(timeout=5)


@pytest.mark.timeout(90)
def test_matcher_dies_with_its_owner(tmp_path: Path, marked: None) -> None:
    """The matcher ends once the process that started it is gone (2026-11-04 review R2).

    An owner that exits while the matcher is still starting up (before
    the old code looked up its parent), then an owner killed while the
    matcher backtracks in ``(a+)+$`` (where no Python-level check runs
    for hours): in both cases nothing naming the log may remain.
    """
    log = tmp_path / "job.log"
    log.write_text("no match\n")
    owner = subprocess.run(
        [sys.executable, "-c", _OWNER, str(log), "NEVER", "0"],
        timeout=30, check=False, env=source_pinned_env(),
    )
    assert owner.returncode == 0
    assert _nothing_names(log), "the matcher outlived an owner that exited during its start"

    log.write_text("a" * 34 + "!\n")
    living = subprocess.Popen(
        [sys.executable, "-c", _OWNER, str(log), r"(a+)+$", "60"], env=source_pinned_env()
    )
    try:
        deadline = time.monotonic() + 20
        while _matcher_cpu(log, living.pid) < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert _matcher_cpu(log, living.pid) >= 1, "the matcher never backtracked"
    finally:
        living.kill()
        living.wait(timeout=5)
    assert _nothing_names(log), "the matcher outlived an owner killed while it backtracked"


def _wait_for_job_under_profile(
    tools: UsefulTools, job_id: str, profile: Any,
    outcome: queue.SimpleQueue[BaseException | None], leave: threading.Event,
) -> None:
    """Thread body: ``bash_job(job_id, "wait")`` under the profile hook, reporting what it raises.

    The thread then lives until *leave* is set: a lock it left held names
    its ident as the owner, which the next thread started would be given.
    """
    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        tools.bash_job(job_id, "wait", timeout_seconds=20)
        outcome.put(None)
    except BaseException as exc:  # noqa: BLE001 — the injected Stop is expected
        outcome.put(exc)
    finally:
        sys.setprofile(previous)
    leave.wait(60)


@pytest.mark.timeout(120)
def test_a_stop_as_a_wait_reads_the_jobs_verdict_strands_no_watcher(tools: UsefulTools) -> None:
    """The server's Stop landing where a wait has taken the lock of a job's verdict strands nothing.

    ``bash_job(wait)`` polls the job's exit status, which asks the future
    of the watcher's verdict whether it is done: a ``threading.Condition``
    entered, whose lock stays held when the Stop is raised as
    ``__enter__`` returns (gh-74174).  The watcher then never got its
    verdict in, and a call about the job from another thread (the chat's
    next task) waited for that lock for good, deaf to its own Stop.
    """
    before = threading.enumerate()
    job = job_id(tools.Bash("sleep 30", "sleeper", background=True))
    outcome: queue.SimpleQueue[BaseException | None] = queue.SimpleQueue()
    leave = threading.Event()
    profile = stop_as_it_takes_its_lock(Future.done, BackgroundJob.returncode)
    waiter = threading.Thread(
        target=_wait_for_job_under_profile, args=(tools, job, profile, outcome, leave),
        daemon=True,
    )
    killer = threading.Thread(target=tools.bash_job, args=(job, "kill"), daemon=True)
    waiter.start()
    try:
        assert type(outcome.get(timeout=30)) is KeyboardInterrupt
        killer.start()
        killer.join(30)
        assert not killer.is_alive(), "the next call waits for a lock the Stop left held"
    finally:
        leave.set()
    waiter.join(10)
    assert stranded_threads(before) == []


def test_long_foreground_sleep_is_refused(tmp_path: Path) -> None:
    tools = UsefulTools(work_dir=str(tmp_path))
    # Since 2026-10-31 only a sleep longer than the call's timeout is refused
    # (a shorter one runs, or waits on a running job instead).
    out = tools.Bash("sleep 295; echo x", "poll", timeout_seconds=200)
    assert out.startswith("REFUSED: the Bash call did NOT run: a foreground sleep of 295s")
    assert 'until="<regex' in out
    assert tools.Bash("sleep 0.1 && echo short", "short") == "short\n"


def test_on_timeout_background_keeps_the_command_running(
    tmp_path: Path, tools: UsefulTools
) -> None:
    quick = tools.Bash("echo fast; exit 2", "quick", timeout_seconds=5, on_timeout="background")
    assert quick.startswith("Error (exit code 2):\nfast")
    # "be''gun": the reports name the command, which must not hold the marker itself.
    out = tools.Bash(
        "echo be''gun; sleep 20; echo late", "slow", timeout_seconds=0.5,
        on_timeout="background",
    )
    assert out.startswith("Still running after 0.5s; left running as background job ")
    job = out.split("background job ")[1].split()[0]
    assert job in tools._jobs and tools._jobs[job].returncode() is None
    # The shell may not have run yet at the detachment (a slow Git Bash start): its
    # output is read from the job, still running.
    report = tools.bash_job(job, action="wait", until="begun", timeout_seconds=15)
    assert "running (pid" in report and "begun" in report, report
    assert tools.Bash("echo x", "bad", on_timeout="later").startswith("Error: on_timeout must be")
    # Checked before a shell rewrite is applied as its Edit: the file stays as it was.
    target = tmp_path / "f.txt"
    target.write_text("old\n")
    tools.Read(str(target))
    out = tools.Bash(f"sed -i 's/old/new/' {target}", "bad rewrite", on_timeout="later")
    assert out.startswith("Error: on_timeout must be"), out
    assert target.read_text() == "old\n"


def test_machine_requires_background_and_a_registered_ssh_machine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "home"))
    tools = UsefulTools(work_dir=str(tmp_path))
    assert tools.Bash("echo x", "fg", machine="bench") == (
        "Error: machine= applies to background=True only."
    )
    out = tools.Bash("echo x", "bg", background=True, machine="bench")
    assert out.startswith("Error: no registered machine named 'bench'")
