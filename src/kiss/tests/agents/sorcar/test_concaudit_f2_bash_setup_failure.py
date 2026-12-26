# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``_bash_streaming`` must kill the shell when its helper threads fail to start.

``UsefulTools._bash_streaming`` (useful_tools.py) spawned the shell,
then started the stop-monitor thread and the stdout reader thread
BEFORE entering the ``try`` whose ``except BaseException`` kills the
process group and whose ``finally`` sets ``done``.  A ``Thread.start()``
that raises there — ``RuntimeError: can't start new thread`` under
thread exhaustion, or a stop injected by the server while
``Thread.start`` waits for the new thread to come up — therefore left
the just-spawned command running unowned, and an already-started stop
monitor polling ``done`` forever.

Reproduced for real: the command is a live ``sleep`` with a unique tag,
and a ``sys.settrace`` tracer raises ``KeyboardInterrupt`` at the exact
``self._started.wait()`` line of ``threading.Thread.start`` for the
helper thread under test — the same arbitrary-boundary delivery the
server's ``PyThreadState_SetAsyncExc`` stop performs, made
deterministic.  Afterwards no process carrying the tag may survive and
every helper thread the call started must have exited.

Thread exhaustion itself (``RLIMIT_NPROC``) is not used: the limit
counts processes and threads alike, so a value low enough to fail
``Thread.start`` also fails the ``fork`` in ``_spawn`` that has to
succeed first, and a value tuned to the live process count is racy on
a shared host.  The injected exception takes the identical code path.

Audit 2026-11-21 (FX44b): the stop the server really injects can also
land where a wait of the standard library has just taken its lock (the
wait that ends ``Thread.start()``, a slice of ``Queue.get``): the lock
stayed held, so the started thread never ran and the output's reader
never got out of its ``put``.  ``Bash`` now makes those calls with the
Stop held back until they have returned.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import queue
import shlex
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from types import CodeType
from typing import Any

import pytest

from kiss.agents.sorcar import useful_tools
from kiss.agents.sorcar.useful_tools import UsefulTools
from kiss.core import tool_interrupt
from kiss.core.config import DEFAULT_CONFIG
from kiss.core.processes import exited_unreaped, kill_process_tree, popen_process_group
from kiss.tests.lock_injection import stop_as_it_takes_its_lock, stranded_threads
from kiss.tests.server.pause import Pause, Pauses

# The standard library's ``Thread.start``, named before any test runs: a daemon
# started in this process leaves a stand-in on ``threading.Thread.start`` for
# good (``kiss.core.user_context.inherit_in_threads``), which calls this one.
_THREAD_START = threading.Thread.start

_WAIT_LINE = [
    first + i
    for (lines, first) in [inspect.getsourcelines(_THREAD_START)]
    for i, text in enumerate(lines)
    if "self._started.wait()" in text
]


def _tagged_processes(tag: str) -> list[str]:
    """Return the command lines of live processes whose arguments carry *tag*.

    ``ps`` rather than ``pgrep -af``: macOS's pgrep prints bare pids for ``-a``
    (there it means "include ancestors"), so no process was ever found there.
    """
    result = subprocess.run(
        ["ps", "-ww", "-e", "-o", "args="],
        capture_output=True, text=True, errors="replace", check=True, timeout=30,
    )
    return [line for line in result.stdout.splitlines() if tag in line]


def _kill_tagged(tag: str) -> None:
    """Kill every process whose arguments carry *tag*; none matching is fine."""
    result = subprocess.run(["pkill", "-f", tag], check=False, timeout=30)
    assert result.returncode in (0, 1), f"pkill failed: {result.returncode}"


# A ``sys.monitoring`` tool id for :func:`_monitored`, beside :class:`Pause`'s (3);
# ``CallSeen`` of the same helper module, which takes it too, is not used here.
_MONITOR_TOOL = 4


@contextlib.contextmanager
def _traced(tracer: Any) -> Iterator[None]:
    """Have *tracer* trace this thread, and no other, for the block.

    The tracer in place before (pytest's, coverage's, a debugger's) is put back.
    """
    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        yield
    finally:
        sys.settrace(previous)


@contextlib.contextmanager
def _monitored(code: CodeType, event: int, callback: Callable[..., object]) -> Iterator[None]:
    """Call *callback* at each *event* of *code*, on whichever thread, for the block.

    ``sys.monitoring`` on that code alone, for what a thread started by the call
    under test does: no thread is given a trace function, so one that outlives
    the block keeps the tracer it inherited and carries none of this module's.
    """
    sys.monitoring.use_tool_id(_MONITOR_TOOL, __name__)
    try:
        sys.monitoring.register_callback(_MONITOR_TOOL, event, callback)
        sys.monitoring.set_local_events(_MONITOR_TOOL, code, event)
        yield
    finally:
        sys.monitoring.set_local_events(_MONITOR_TOOL, code, 0)
        sys.monitoring.register_callback(_MONITOR_TOOL, event, None)
        sys.monitoring.free_tool_id(_MONITOR_TOOL)


def _note(noted: threading.Event, *_event: object) -> None:
    """A callback of :func:`_monitored`: note that the event came."""
    noted.set()


def _note_event_wait(
    waits: list[threading.Thread], second: threading.Event,
    code: CodeType, offset: int, callee: object, arg0: object,
) -> None:
    """A ``CALL`` callback of :func:`_monitored`: note the thread starting an ``Event.wait``.

    *second* is set at the second one.
    """
    if callee is threading.Event.wait:
        waits.append(threading.current_thread())
        if len(waits) == 2:
            second.set()


def _run_bash_with_injection(
    tools: UsefulTools, command: str, helper_target_name: str, background: bool = False,
) -> dict[str, Any]:
    """Run ``tools.Bash(command)`` interrupting the start of one helper thread.

    Args:
        tools: The tools instance under test.
        command: The shell command to run.
        helper_target_name: ``__name__`` of the helper thread's target
            (``_drain_stdout`` for the reader, ``_own_child`` for the
            owner thread that spawns the shell and runs its stop
            monitor) whose ``Thread.start`` is interrupted.
        background: Run the command as a background job.

    Returns:
        ``{"injected": bool, "exc": BaseException | None, "result": str | None}``.
    """
    start_code = _THREAD_START.__code__
    outcome: dict[str, Any] = {"injected": False, "exc": None, "result": None}

    def tracer(frame: Any, event: str, arg: Any) -> Any:
        if (
            event == "line"
            and not outcome["injected"]
            and frame.f_code is start_code
            and frame.f_lineno == _WAIT_LINE[0]
            and getattr(frame.f_locals["self"]._target, "__name__", "")
            == helper_target_name
        ):
            outcome["injected"] = True
            raise KeyboardInterrupt("injected stop inside Thread.start")
        return tracer

    try:
        with _traced(tracer):
            outcome["result"] = tools.Bash(
                command, "tagged sleep", timeout_seconds=30, background=background,
            )
    except BaseException as exc:  # noqa: BLE001 — the injected stop is expected
        outcome["exc"] = exc
    return outcome


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
@pytest.mark.parametrize(
    "helper,background", [("_drain_stdout", False), ("_own_child", False), ("_own_child", True)],
    ids=["_drain_stdout", "_own_child", "job"],
)
def test_interrupted_helper_start_kills_the_spawned_shell(
    tmp_path: Path, helper: str, background: bool,
) -> None:
    """A stop landing inside a helper ``Thread.start`` leaves no shell behind.

    Nor does a job whose launch it unwinds leave an entry or a log: the
    log, made by the owner thread after the launch was gone, stayed (S14-R2).
    """
    assert len(_WAIT_LINE) == 1, "threading.Thread.start changed shape"
    tag = f"concaudit-f2-{uuid.uuid4().hex}"
    # The tag is the name ``sleep`` runs under (``exec -a``): the probe finds it
    # in the shell's command line and, once the shell has exec'd, in ``sleep``'s
    # (a tag in a shell comment vanished there, hiding a ``sleep`` left running).
    # 30 s is the longest foreground sleep the sleep guard lets run.
    command = f"exec -a {tag} sleep 30"
    stop_event = threading.Event()
    tools = UsefulTools(stop_event=stop_event, scratch_dir=str(tmp_path))
    before = set(threading.enumerate())
    try:
        outcome = _run_bash_with_injection(tools, command, helper, background)
        assert outcome["injected"], f"{helper}'s Thread.start was never traced"
        assert isinstance(outcome["exc"], KeyboardInterrupt), outcome
        # The helper that did start (if any) must exit: ``done`` is set.  A
        # thread cut inside its own start is listed but never alive: it counts.
        assert stranded_threads(before, 5) == [], "helper threads leaked"
        # The shell's command line carries the tag before and after its exec.
        _assert_no_survivor(tag, tools)
        assert tools._jobs == {} and list(tmp_path.rglob("*.log")) == []
    finally:
        stop_event.set()
        _kill_tagged(tag)


def _run_with_injection_after_spawn(
    run: Callable[[], str],
    nth_line: int,
    make_exc: Callable[[], BaseException],
    stop_event: threading.Event | None,
) -> dict[str, Any]:
    """Run *run* raising ``make_exc()`` at the *nth_line*-th line start after the shell exists.

    The return of :func:`popen_process_group`, the moment the child
    process exists, is noted on whichever thread spawns it
    (:func:`_monitored`); the tracer, on the calling thread alone,
    then raises at its *nth_line*-th following line event of the tool's own code
    (``useful_tools``, ``tool_interrupt``): the check-point delivery of
    the server's injected Stop, made deterministic (a trace event comes
    BEFORE its line runs, so the stdlib's lock-restoring ``finally``
    bodies, which a real injection lands after, are left alone).  A
    line run with the Stop held back
    (``tool_interrupt.call_without_injection``) is no check point and
    is not counted: raised at the first line of that call's ``finally``,
    the exception left the thread marked as holding Stops back for the
    rest of the process, and no later test's Stop reached it.
    *stop_event* is set first when given, as ``_signal_stop`` sets the
    task's event before its watchdog injects.

    Returns:
        ``{"injected": bool, "exc": BaseException | None, "result": str | None}``.
    """
    tool_files = {useful_tools.__file__, tool_interrupt.__file__}
    task_tid = threading.get_ident()
    outcome: dict[str, Any] = {"injected": False, "exc": None, "result": None}
    spawned = threading.Event()
    state = {"lines": 0}

    def tracer(frame: Any, event: str, arg: Any) -> Any:
        if (
            event == "line"
            and spawned.is_set()
            and not outcome["injected"]
            and frame.f_code.co_filename in tool_files
            and task_tid not in tool_interrupt._HELD
        ):
            state["lines"] += 1
            if state["lines"] == nth_line:
                outcome["injected"] = True
                if stop_event is not None:
                    stop_event.set()
                raise make_exc()
        return tracer

    spawn_returns = _monitored(
        popen_process_group.__code__, sys.monitoring.events.PY_RETURN,
        functools.partial(_note, spawned),
    )
    try:
        with spawn_returns, _traced(tracer):
            outcome["result"] = run()
    except BaseException as exc:  # noqa: BLE001 — the injected stop is expected
        outcome["exc"] = exc
    return outcome


def _assert_no_survivor(tag: str, tools: UsefulTools) -> None:
    """Assert that no shell carrying *tag* outlives the interrupted launch for long."""
    deadline = time.monotonic() + 5
    survivors = _tagged_processes(tag)
    while survivors and time.monotonic() < deadline:
        time.sleep(0.1)
        survivors = _tagged_processes(tag)
    assert survivors == [], f"the shell survived the interrupted launch: {survivors}"
    for job in tools._jobs.values():
        assert job.returncode() is not None, f"job {job.job_id} was left running"


_INJECTIONS = [
    ("task-stop", lambda: KeyboardInterrupt("injected task Stop")),
    ("setup-failure", lambda: RuntimeError("can't start new thread")),
]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
@pytest.mark.parametrize("kind,make_exc", _INJECTIONS, ids=[k for k, _ in _INJECTIONS])
@pytest.mark.parametrize("nth_line", [1, 2, 3])
def test_stop_right_after_the_foreground_spawn_leaves_no_shell(
    nth_line: int, kind: str, make_exc: Callable[[], BaseException],
) -> None:
    """A Stop landing at any check point after the shell was spawned still kills it.

    The shell used to be spawned before its ``done`` event, output queue
    and cleanup region existed, so an exception at the first check
    points after ``_spawn`` returned left it running with no monitor
    and nothing to kill it by.
    """
    tag = f"concaudit-f2-fg-{uuid.uuid4().hex}"
    stop_event = threading.Event()
    tools = UsefulTools(stop_event=stop_event)
    try:
        outcome = _run_with_injection_after_spawn(
            lambda: tools.Bash(f"exec -a {tag} sleep 30", "tagged sleep", timeout_seconds=30),
            nth_line,
            make_exc,
            stop_event if kind == "task-stop" else None,
        )
        assert outcome["injected"], "the shell was never spawned under the tracer"
        # A setup failure is reported as an ``Error:`` result; a Stop propagates.
        if kind == "task-stop":
            assert isinstance(outcome["exc"], KeyboardInterrupt), outcome
        else:
            assert outcome["exc"] is None, outcome
            assert str(outcome["result"]).startswith("Error:"), outcome
            assert "can't start new thread" in str(outcome["result"]), outcome
        _assert_no_survivor(tag, tools)
    finally:
        stop_event.set()
        _kill_tagged(tag)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
@pytest.mark.parametrize("kind,make_exc", _INJECTIONS, ids=[k for k, _ in _INJECTIONS])
@pytest.mark.parametrize("nth_line", [1, 2, 3])
def test_stop_right_after_the_background_spawn_leaves_no_job(
    tmp_path: Path, nth_line: int, kind: str, make_exc: Callable[[], BaseException],
) -> None:
    """A Stop landing after a background job's shell was spawned kills it.

    The job's shell used to be spawned, its log context left and its
    watcher started in separate regions, so an exception at the check
    points between them left the shell running unregistered, with no
    watcher and no job id anyone could kill it by.
    """
    tag = f"concaudit-f2-bg-{uuid.uuid4().hex}"
    stop_event = threading.Event()
    tools = UsefulTools(stop_event=stop_event, work_dir=str(tmp_path))
    try:
        outcome = _run_with_injection_after_spawn(
            lambda: tools.Bash(f"exec -a {tag} sleep 30", "tagged sleep", background=True),
            nth_line,
            make_exc,
            stop_event if kind == "task-stop" else None,
        )
        assert outcome["injected"], "the shell was never spawned under the tracer"
        expected = KeyboardInterrupt if kind == "task-stop" else RuntimeError
        assert type(outcome["exc"]) is expected, outcome
        assert str(outcome["exc"]) == str(make_exc()), outcome
        _assert_no_survivor(tag, tools)
    finally:
        stop_event.set()
        _kill_tagged(tag)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
def test_tool_stop_at_the_background_launch_cleanup_ends_job_and_watcher(tmp_path: Path) -> None:
    """A tool-panel Stop unwinding a launch before its ``settled`` signal still ends the job.

    The watcher waited for that signal watching the task's Stop alone
    (audit 2026-11-10, S13-F1): a ``ToolCallInterrupted`` landing on
    entry to the ``Event.set`` of the launch's ``finally`` (its second,
    after ``registered``) left the shell running under an id the model
    never got, and the watcher waiting for good.  The Stop is a real
    one, on a registered call; its forced injection, which lands at any
    check point, is raised at that entry.  A launch merely slow to
    settle (held at its first ``Event.set`` until the watcher is back at
    its wait) is no Stop: the job runs on.
    """
    tag = f"concaudit-f2-tool-stop-{uuid.uuid4().hex}"
    stop_event = threading.Event()
    tools = UsefulTools(stop_event=stop_event, work_dir=str(tmp_path))
    launch_code = UsefulTools._start_background_job.__code__
    watch_code = useful_tools._watch_job.__code__
    token = tool_interrupt.new_tool_call("Bash")
    signals: list[threading.Event] = []
    waits: list[threading.Thread] = []  # the watcher's thread, once per wait it starts
    back_at_wait = threading.Event()
    slow_launch: list[bool] = []
    alive_unstopped: list[bool] = []

    def tracer(frame: Any, event: str, arg: Any) -> Any:
        if (
            event == "call"
            and frame.f_code is threading.Event.set.__code__
            and _called_from(frame, launch_code)
        ):
            signals.append(frame.f_locals["self"])
            if len(signals) == 1:
                # Held until the watcher starts its second wait: a whole slice and its
                # look at the Stops went by with none of them set.
                slow_launch.append(back_at_wait.wait(20))
                alive_unstopped.extend(j.returncode() is None for j in tools._jobs.values())
            else:
                tool_interrupt.interrupt_tool_call(token.thread_ident, call_id=token.call_id)
                raise tool_interrupt.ToolCallInterrupted("injected tool Stop")
        return None

    tool_interrupt.register_tool_call(token)
    try:
        try:
            # The watcher's waits are noted on its own thread, which is given no tracer.
            watcher_waits = _monitored(
                watch_code, sys.monitoring.events.CALL,
                functools.partial(_note_event_wait, waits, back_at_wait),
            )
            with watcher_waits, _traced(tracer):
                with pytest.raises(tool_interrupt.ToolCallInterrupted):
                    tools.Bash(f"exec -a {tag} sleep 30", "tagged sleep", background=True)
        finally:
            tool_interrupt.unregister_tool_call(token)
        assert len(signals) == 2 and not signals[1].is_set(), "the launch settled"
        assert slow_launch == [True], "the watcher never came back to its wait"
        assert alive_unstopped == [True], "the watcher killed a launch no Stop had reached"
        # The watcher ends once it has killed and reaped the job, within a slice of its wait.
        waits[0].join(5)
        assert not waits[0].is_alive(), "the watcher is still waiting"
        _assert_no_survivor(tag, tools)
        # The job no result names has left no entry either (S14-R2).
        assert tools._jobs == {} and not stop_event.is_set()
    finally:
        stop_event.set()
        _kill_tagged(tag)


def _called_from(frame: Any, code: Any) -> bool:
    """Whether *frame* was called by *code*, directly or with the Stop held back."""
    caller = frame.f_back
    if caller is not None and caller.f_code is tool_interrupt.call_without_injection.__code__:
        caller = caller.f_back
    return caller is not None and caller.f_code is code


def _settled(local: dict[str, Any]) -> bool:
    """Whether the launch whose locals these are has set its ``settled`` event."""
    return "settled" in local and local["settled"].is_set()


def _launched(local: dict[str, Any]) -> bool:
    """Whether the wait whose locals these are has its job: the launch returned."""
    return local.get("job") is not None


def _stop_tool_call_at(
    code: Any, ready: Callable[[dict[str, Any]], bool], token: tool_interrupt.ToolCallToken,
    jobs: list[Any], frame: Any, event: str, arg: Any, at: str = "line",
) -> Any:
    """Trace function: the tool panel's Stop of *token*'s call at the first *ready* line of *code*.

    A real Stop (the call's interrupt event set, its watchdog armed), whose forced
    injection, which lands at any check point, is raised at that line, or as
    *code* returns (*at* ``"return"``): after its last statement, where the
    caller is the first to see it.  *jobs* receives the job the frame or its
    caller holds by then, if one does.
    """
    if frame.f_code is not code:
        return None
    if event == at and not jobs and ready(frame.f_locals):
        jobs.append(frame.f_locals.get("job") or frame.f_back.f_locals.get("job"))
        tool_interrupt.interrupt_tool_call(token.thread_ident, call_id=token.call_id)
        raise tool_interrupt.ToolCallInterrupted("injected tool Stop")
    return functools.partial(_stop_tool_call_at, code, ready, token, jobs, at=at)


def _counts_looks(process: Any, looks: threading.Semaphore, local: dict[str, Any]) -> bool:
    """A *matching* of :class:`Pause` that holds nobody: count the looks at *process*."""
    if local["proc"] is process:
        looks.release()
    return False


def _watcher_looked(job: Any) -> bool:
    """Whether the watcher of *job* makes a whole look at it from now on, within 20 s.

    Each look begins by asking whether the shell has exited: between two that begin
    from now on lies a whole one, with its look at the Stops and at ``kill``.
    """
    looks = threading.Semaphore(0)
    with Pause(exited_unreaped.__code__, functools.partial(_counts_looks, job.process, looks)):
        return looks.acquire(timeout=10) and looks.acquire(timeout=10)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
@pytest.mark.parametrize(
    "arguments,grace,site,outlives",
    [
        ({"background": True}, 0, "launch", False),
        ({}, 5, "launch", False),
        ({}, 5, "wait", False),
        ({"on_timeout": "background"}, 0, "launch", True),
        ({"background": True}, 0, "launch-return", False),
        ({}, 5, "launch-return", False),
        ({}, 1, "result", False),
    ],
    ids=["background-launch", "foreground-grace-launch", "foreground-grace-wait",
         "on-timeout-background-launch", "background-launch-return",
         "foreground-grace-launch-return", "foreground-grace-result"],
)
def test_tool_stop_between_a_settled_launch_and_its_result_ends_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: dict[str, Any], grace: int,
    site: str, outlives: bool,
) -> None:
    """A tool-panel Stop unwinding a call whose launch has settled still ends the job.

    The watcher stopped looking at the call's Stop once the launch settled, and the
    wait that kills a foreground command's job on a Stop began two statements after
    the launch: a Stop raised before the result with the id was returned, or between
    the launch and that wait, left the command running with nobody to name it.  The
    job no result names leaves neither an entry nor a log: a Stop raised in the launch
    itself, once it had settled, left both (S14-R2), and so did one raised as the
    launch returned to its caller or while the result of a command still running after
    its grace was made (S14-RR2).  The job of an
    ``on_timeout="background"`` wait is left running, as a Stop during that wait leaves it.
    """
    monkeypatch.setattr(DEFAULT_CONFIG, "bash_detach_seconds", grace)
    tag = f"concaudit-f2-settled-{uuid.uuid4().hex}"
    stop_event = threading.Event()
    tools = UsefulTools(stop_event=stop_event, work_dir=str(tmp_path))
    token = tool_interrupt.new_tool_call("Bash")
    jobs: list[Any] = []
    sites = {
        "launch": (UsefulTools._start_background_job.__code__, _settled, "line"),
        "wait": (UsefulTools._run_then_detach.__code__, _launched, "line"),
        "launch-return": (UsefulTools._start_background_job.__code__, _settled, "return"),
        "result": (useful_tools._Capture.text.__code__, _at_once, "return"),
    }
    code, ready, at = sites[site]
    tool_interrupt.register_tool_call(token)
    try:
        try:
            with _traced(functools.partial(_stop_tool_call_at, code, ready, token, jobs, at=at)):
                with pytest.raises(tool_interrupt.ToolCallInterrupted):
                    tools.Bash(f"exec -a {tag} sleep 30", "tagged sleep", 30, **arguments)
        finally:
            tool_interrupt.unregister_tool_call(token)
        assert len(jobs) == 1 and jobs[0] is not None, "the Stop never landed"
        if outlives:
            assert _watcher_looked(jobs[0]), "the watcher is gone"
            assert jobs[0].returncode() is None and jobs[0].log_path.exists()
            assert tools._jobs == {jobs[0].job_id: jobs[0]}
        else:
            _assert_no_survivor(tag, tools)
            assert tools._jobs == {} and not jobs[0].log_path.exists()
    finally:
        stop_event.set()
        _kill_tagged(tag)


def _at_once(local: dict[str, Any]) -> bool:
    """A *ready* of :func:`_stop_tool_call_at` that takes the first line of the frame."""
    return True


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
def test_tool_stop_before_the_launch_has_a_log_stays_that_stop(tmp_path: Path) -> None:
    """A tool-panel Stop raised as the launch makes its log folder unwinds as itself.

    The launch has neither a shell nor a log path by then: its cleanup finds nothing
    to end and nothing to delete (S14-R2).
    """
    tag = f"concaudit-f2-early-{uuid.uuid4().hex}"
    tools = UsefulTools(stop_event=threading.Event(), scratch_dir=str(tmp_path))
    token = tool_interrupt.new_tool_call("Bash")
    tracer = functools.partial(
        _stop_tool_call_at, useful_tools._tools_dir.__code__, _at_once, token, [],
    )
    tool_interrupt.register_tool_call(token)
    try:
        try:
            with _traced(tracer), pytest.raises(tool_interrupt.ToolCallInterrupted):
                tools.Bash(f"exec -a {tag} sleep 30", "tagged sleep", background=True)
        finally:
            # The call has ended, as its caller would record: the Stop's watchdog must
            # not force the interrupt into the checks below once its grace period runs out.
            tool_interrupt.unregister_tool_call(token)
        assert tools._jobs == {} and list(tmp_path.rglob("*.log")) == []
        assert _tagged_processes(tag) == []
    finally:
        _kill_tagged(tag)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
def test_a_job_outlives_the_stop_of_a_later_call(tmp_path: Path) -> None:
    """A job whose launching call returned its id is not the next call's to stop."""
    tag = f"concaudit-f2-later-{uuid.uuid4().hex}"
    tools = UsefulTools(stop_event=threading.Event(), work_dir=str(tmp_path))
    launch, later = (tool_interrupt.new_tool_call("Bash") for _ in range(2))
    try:
        tool_interrupt.register_tool_call(launch)
        started = tools.Bash(f"exec -a {tag} sleep 30", "tagged sleep", background=True)
        tool_interrupt.end_tool_call(launch)
        tool_interrupt.register_tool_call(later)
        assert tool_interrupt.interrupt_tool_call(later.thread_ident, call_id=later.call_id)
        tool_interrupt.unregister_tool_call(later)
        job_id = started.split()[3]
        assert _watcher_looked(tools._jobs[job_id]), "the watcher made no look after the Stop"
        assert len(_tagged_processes(tag)) == 1
        assert "killed by signal 9" in tools.bash_job(job_id, action="kill")
    finally:
        for token in (later, launch):
            tool_interrupt.unregister_tool_call(token)
        _kill_tagged(tag)


def _stop_in_a_set(
    under: Any, nth: int, stop_event: threading.Event, seen: list[Any],
    frame: Any, event: str, arg: Any,
) -> None:
    """Profile hook: the server's Stop where the *nth* ``Event.set`` under *under* took its lock.

    As the server stops a task: its stop event is set, then ``KeyboardInterrupt``
    is delivered with the product's injector, here to the calling thread itself.
    Unheld, CPython raises it as ``Condition.__enter__`` returns, the event's lock
    taken and no ``with`` block to release it (gh-74174).
    """
    setter = frame.f_back
    if event != "return" or frame.f_code is not threading.Condition.__enter__.__code__:
        return
    if setter is None or setter.f_code is not threading.Event.set.__code__:
        return
    if not _called_from(setter, under.__code__):
        return
    seen.append(setter.f_locals["self"])
    if len(seen) == nth:
        sys.setprofile(None)
        stop_event.set()
        tool_interrupt.inject_async_exception(threading.get_ident(), KeyboardInterrupt)


def _call_under_profile(
    call: Callable[[], object], profile: Any, raised: list[BaseException],
) -> None:
    """Thread body: make *call* under the profile hook, noting what it raises.

    The hook the thread inherited (a profiler's) is put back.
    """
    inherited = sys.getprofile()
    sys.setprofile(profile)
    try:
        call()
    except BaseException as exc:  # noqa: BLE001 — the injected Stop is expected
        raised.append(exc)
    finally:
        sys.setprofile(inherited)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
@pytest.mark.parametrize("site", ["deadline-of-a-foreground-shell", "settled-launch", "kill"])
def test_a_stop_as_bash_sets_an_event_its_shells_owner_waits_on_strands_nothing(
    tmp_path: Path, site: str,
) -> None:
    """The server's Stop landing where an ``Event.set`` of ``Bash`` took its lock strands no owner.

    The owner of a shell waits in slices on an event the task thread sets: the end
    of a foreground wait (set at the deadline to have the shell killed), the launch
    of a job settling (its second ``set``, after ``registered``) and the kill a
    ``bash_job`` asks for.  ``Event.set`` enters the event's ``threading.Condition``,
    whose lock stays held when the Stop is raised as ``__enter__`` returns: the owner
    blocked on that lock for good at its next slice and the shell ran on, whatever
    was stopped or asked to be killed (a foreground call hung setting the event again).
    """
    tag = f"concaudit-f2-set-{uuid.uuid4().hex}"
    stop_event = threading.Event()
    tools = UsefulTools(stop_event=stop_event, work_dir=str(tmp_path))
    sleep = f"exec -a {tag} sleep 30"
    before = threading.enumerate()
    call: Callable[[], object]
    under: Callable[..., object]
    if site == "kill":
        job_id = tools.Bash(sleep, "tagged sleep", background=True).split()[3]
        call = functools.partial(tools.bash_job, job_id, "kill")
        under, nth = UsefulTools.bash_job, 1
    elif site == "settled-launch":
        call = functools.partial(tools.Bash, sleep, "tagged sleep", background=True)
        under, nth = UsefulTools._start_background_job, 2
    else:
        call = functools.partial(tools.Bash, sleep, "tagged sleep", timeout_seconds=1)
        under, nth = UsefulTools._bash_streaming, 1
    seen: list[Any] = []
    raised: list[BaseException] = []
    profile = functools.partial(_stop_in_a_set, under, nth, stop_event, seen)
    worker = threading.Thread(
        target=_call_under_profile, args=(call, profile, raised), daemon=True,
    )
    try:
        worker.start()
        worker.join(20)
        assert not worker.is_alive(), "the call waits for a lock the Stop left held"
        assert [type(exc) for exc in raised] == [KeyboardInterrupt] and len(seen) == nth
        assert seen[-1].is_set(), "the event the owner waits on was not set"
        _assert_no_survivor(tag, tools)
        assert stranded_threads(before) == []
    finally:
        _kill_tagged(tag)


def _sets_an_event(
    thread: threading.Thread, events: list[threading.Event], local: dict[str, Any],
) -> bool:
    """Match *thread* about to set an event through ``call_without_injection``; keep the event.

    A *matching* of :class:`Pause` on that function.
    """
    fn = local["fn"]
    if threading.current_thread() is not thread:
        return False
    if getattr(fn, "__func__", None) is not threading.Event.set:
        return False
    events.append(fn.__self__)
    return True


def _watches_after_asking(
    thread: threading.Thread, requests: list[threading.Event], local: dict[str, Any],
) -> bool:
    """Match *thread* starting to watch the output once its request in *requests* is made.

    A *matching* of :class:`Pause` on ``UsefulTools._consume_stream``.
    """
    return threading.current_thread() is thread and bool(requests) and requests[0].is_set()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
def test_simultaneous_cleanups_never_signal_a_reaped_shell() -> None:
    """The cleanup of a timeout and that of a Stop reach one shell: it is signalled unreaped.

    Each used to check the shell (``poll``), signal its group and reap
    it, on its own thread: the one held between its check and its
    signal (here at the signal's entry) sent it after the other had
    reaped the shell, to a pid the kernel may have handed to a
    stranger's group by then (audit 2026-11-10, B/S13-F5).  Only the
    thread that owns the shell signals it now, and reaps it afterwards.

    Both cleanups are pending at once, each seen and none timed: the
    wait is held where it has decided on a timeout and is about to ask
    for the kill, the Stop is set and its kill held at the signal's
    entry, then the wait goes on and is held again once it has made its
    request and starts to watch the output.  The shell is then alive
    and unreaped: the wait neither signalled nor reaped it.
    """
    tag = f"concaudit-f2-race-{uuid.uuid4().hex}"
    stop_event = threading.Event()
    tools = UsefulTools(stop_event=stop_event)
    shells: list[subprocess.Popen[Any]] = []
    results: list[str] = []
    requests: list[threading.Event] = []  # the event the wait asks the shell's owner with

    def is_the_shell(local: dict[str, Any]) -> bool:
        if tag not in str(local["proc"].args):
            return False
        shells.append(local["proc"])
        return True

    call = threading.Thread(
        target=lambda: results.append(
            tools.Bash(f"exec -a {tag} sleep 30", "tagged sleep", timeout_seconds=1)
        ),
        daemon=True,
    )
    at_deadline = Pause(
        tool_interrupt.call_without_injection.__code__,
        functools.partial(_sets_an_event, call, requests),
    )
    at_signal = Pause(kill_process_tree.__code__, is_the_shell)
    at_watch = Pause(
        UsefulTools._consume_stream.__code__,
        functools.partial(_watches_after_asking, call, requests),
    )
    try:
        with Pauses(at_deadline, at_signal, at_watch):
            call.start()
            assert at_deadline.paused.wait(20), "the wait never reached its deadline"
            stop_event.set()
            assert at_signal.paused.wait(20), "the Stop's cleanup never reached the group signal"
            at_deadline.release()
            assert at_watch.paused.wait(20), "the timeout's cleanup never asked for the kill"
            assert shells[0].returncode is None, "the shell was reaped under a pending signal"
            assert not exited_unreaped(shells[0]), "a thread that does not own the shell killed it"
        assert not (at_deadline.expired or at_signal.expired or at_watch.expired)
        call.join(20)
        assert results and "timeout" in results[0], results
        _assert_no_survivor(tag, tools)
    finally:
        stop_event.set()
        _kill_tagged(tag)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
def test_a_status_read_does_not_reap_a_job_shell_under_a_pending_stop(tmp_path: Path) -> None:
    """A job's shell that exits while the Stop's signal is pending stays unreaped until it is sent.

    A status read reaped it (``poll``): the signal, due to end the
    child the shell left in its group, then went to a pid that was no
    longer the job's (audit 2026-11-10, B/S13-F5).
    """
    tag = f"concaudit-f2-exit-{uuid.uuid4().hex}"
    stop_event = threading.Event()
    tools = UsefulTools(stop_event=stop_event, work_dir=str(tmp_path))
    release = tmp_path / "release"
    # The shell exits once released (or after 30 s on its own), its child left behind.
    command = (
        f"(exec -a {tag} sleep 30) & i=0; "
        f"while [ ! -e {shlex.quote(str(release))} ] && [ $i -lt 300 ]; "
        "do sleep 0.1; i=$((i+1)); done"
    )
    try:
        tools.Bash(command, "leaves a child", background=True)
        (job,) = tools._jobs.values()
        with Pause(kill_process_tree.__code__, lambda local: local["proc"] is job.process) as pause:
            stop_event.set()
            assert pause.paused.wait(20), "the Stop never reached the group signal"
            assert not exited_unreaped(job.process), (
                "the shell exited before the signal was pending"
            )
            release.touch()
            deadline = time.monotonic() + 20
            while "exited with code 0" not in tools.bash_job(job.job_id):
                assert time.monotonic() < deadline, "the shell never exited"
                time.sleep(0.05)
            assert job.process.returncode is None, "a status read reaped the shell"
        assert not pause.expired
        _assert_no_survivor(tag, tools)
    finally:
        stop_event.set()
        release.touch()
        _kill_tagged(tag)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
@pytest.mark.parametrize(
    "program,profile",
    [
        (
            "sleep 30",
            stop_as_it_takes_its_lock(
                threading.Event.wait, threading.Thread.start, useful_tools._spawn_owned,
            ),
        ),
        (
            "yes",
            stop_as_it_takes_its_lock(queue.Queue.get, UsefulTools._consume_stream, settle=1),
        ),
    ],
    ids=["owner-start", "output-wait"],
)
def test_a_stop_as_a_wait_of_bash_takes_its_lock_strands_nothing(
    program: str, profile: Any,
) -> None:
    """The server's Stop landing where a stdlib wait of ``Bash`` has taken its lock strands nothing.

    The start of the shell's owner ends in a wait for the thread to come
    up, and the output is waited for in slices of ``Queue.get``: each
    enters a ``threading.Condition``, whose lock stays held when the
    Stop is raised as ``__enter__`` returns (gh-74174).  The owner then
    never ran, and the reader of a command that keeps printing never got
    out of its ``put``: a thread and the command's pipe, kept for good.
    """
    tag = f"concaudit-f2-lock-{uuid.uuid4().hex}"
    tools = UsefulTools(stop_event=threading.Event())
    raised: list[BaseException] = []
    before = threading.enumerate()
    call = functools.partial(
        tools.Bash, f"exec -a {tag} {program}", "tagged sleep", timeout_seconds=30,
    )
    worker = threading.Thread(
        target=_call_under_profile, args=(call, profile, raised), daemon=True,
    )
    try:
        worker.start()
        worker.join(20)
        assert not worker.is_alive(), "Bash waits for a lock the Stop left held"
        assert [type(exc) for exc in raised] == [KeyboardInterrupt]
        _assert_no_survivor(tag, tools)
        assert stranded_threads(before) == []
    finally:
        _kill_tagged(tag)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")
def test_bash_still_runs_normally_after_the_reorder() -> None:
    """The moved helper-thread starts keep the ordinary path intact."""
    tools = UsefulTools(stop_event=threading.Event())
    assert tools.Bash("echo f2-ok", "echo", timeout_seconds=30).strip() == "f2-ok"
    lines: list[str] = []
    streaming = UsefulTools(stream_callback=lines.append)
    assert "f2-stream" in streaming.Bash("echo f2-stream", "echo", timeout_seconds=30)
    assert lines == ["f2-stream\n"]
