# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A Stop landing anywhere in a job's start or kill leaves no job uncancelled and unreachable.

Audit 2026-10-30 (S6), two RACE findings:

* ``kill_jobs_of`` dropped each job from the registry before setting
  its cancel, so a Stop landing between the two left a job no later
  ``kill_jobs_of``, ``agent_job`` or finish gate could reach, running
  to completion.
* ``run_agent`` / ``run_parallel`` learned of their job only when
  ``start_agent_job`` returned, so a Stop landing after the job thread
  started but before that left their cleanup with nothing to cancel;
  for a job without an owner (a cron ``run_now`` dispatch) nothing
  ever stopped it.

A task's Stop is a ``KeyboardInterrupt`` injected between bytecodes;
trace functions raise one at exact line boundaries of REAL dispatches
to a local daemon stand-in that never finishes a task and confirms
every stop.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

import pytest

from kiss.agents.sorcar import agent_dispatch, cron_agent
from kiss.agents.sorcar.agent_dispatch import (
    DEFAULT_AGENT_PATH,
    make_agent_job_tool,
    make_run_agent_tool,
    make_run_parallel_tool,
)
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core import tool_interrupt
from kiss.core.tool_interrupt import ToolCallInterrupted
from kiss.server.task_runner import inject_keyboard_interrupt
from kiss.tests.agents.sorcar.test_dispatch_timeout import _StopConfirmingDaemon


@pytest.fixture()
def daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_StopConfirmingDaemon]:
    """A daemon stand-in that runs every sub-task until it is stopped."""
    stand_in = _StopConfirmingDaemon()
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(stand_in.endpoint_file))
    monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", None)
    try:
        yield stand_in
    finally:
        stand_in.close()


def _job_kwargs(tmp_path: Path) -> dict[str, Any]:
    return {
        "name": "sorcar",
        "prompt": "never finishes",
        "sea_path": DEFAULT_AGENT_PATH,
        "work_dir": str(tmp_path),
        "model_name": "",
        "budget": None,
        "timeout": 30.0,
        "alias": "",
    }


def _interrupted(call: Callable[[], object], trace: Any) -> bool:
    """Run *call* on a worker thread traced by *trace*; return whether a Stop interrupted it.

    Any other exception of *call* is re-raised here, so it fails the test
    instead of reading as a sweep that ran to its end.
    """
    outcome: list[object] = []

    def body() -> None:
        sys.settrace(trace)
        try:
            call()
            outcome.append("returned")
        except (KeyboardInterrupt, ToolCallInterrupted):
            outcome.append("interrupted")
        except BaseException as exc:  # noqa: BLE001 - re-raised on the test thread
            outcome.append(exc)
        finally:
            sys.settrace(None)

    worker = threading.Thread(target=body, name="stopped-caller")
    worker.start()
    worker.join(60)
    assert not worker.is_alive()
    assert len(outcome) == 1, outcome
    if isinstance(outcome[0], BaseException):
        raise outcome[0]
    return outcome[0] == "interrupted"


class _StopAtLine:
    """Trace function: raise KeyboardInterrupt at the *n*-th line event of *code*'s own frame."""

    def __init__(self, code: CodeType, n: int) -> None:
        self.code = code
        self.n = n
        self.seen = 0

    def __call__(self, frame: FrameType, event: str, arg: Any) -> Any:
        if frame.f_code is not self.code:
            return None
        if event == "line":
            self.seen += 1
            if self.seen == self.n:
                sys.settrace(None)
                raise KeyboardInterrupt
        return self


def test_a_stop_anywhere_in_kill_jobs_of_leaves_every_job_cancelled_or_registered(
    tmp_path: Path, daemon: _StopConfirmingDaemon,
) -> None:
    line = 0
    interrupted = True
    while interrupted:  # one Stop per line event, until kill_jobs_of runs to its end
        line += 1
        owner = object()
        jobs = [
            agent_dispatch.new_agent_job("sorcar", _job_kwargs(tmp_path), owner)
            for _ in range(2)
        ]
        try:
            for job in jobs:
                agent_dispatch.launch_agent_job(job)
                assert job.running.wait(30), job.job_id
            stop = _StopAtLine(agent_dispatch.kill_jobs_of.__code__, line)
            interrupted = _interrupted(partial(agent_dispatch.kill_jobs_of, owner), stop)
            registered = agent_dispatch.agent_jobs_of(owner)
            for job in jobs:
                assert job.cancel.is_set() or job.job_id in registered, (
                    f"a Stop at line event {line} of kill_jobs_of left {job.job_id} "
                    "out of the registry and never cancelled"
                )
        finally:
            agent_dispatch.kill_jobs_of(owner)
            for job in jobs:
                job.cancel.set()
                assert agent_dispatch.join_agent_job(job, 30.0), job.job_id
    assert line > 4, "kill_jobs_of ran too few lines for the race to be exercised"


def _job_threads() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if t.name.startswith("agent-job-")}


class _StopOnceANewJobRuns:
    """Trace function: raise KeyboardInterrupt once a new job thread runs.

    Fires at the first line of an ``agent_dispatch`` frame that runs
    with the registry lock free (a Stop inside the lock is out of
    scope: ``locked_call`` releases it either way) after a job thread
    that did not exist at construction is alive, and records those new
    threads in ``started``: a job the Stop's cleanup cancels at once
    may be gone from ``threading.enumerate()`` by the time the test
    looks.
    """

    def __init__(self) -> None:
        self.existing = _job_threads()
        self.started: set[threading.Thread] = set()

    def __call__(self, frame: FrameType, event: str, arg: Any) -> Any:
        if frame.f_code.co_filename != agent_dispatch.__file__:
            return None
        if (
            event == "line"
            and not agent_dispatch._AGENT_JOBS_LOCK._is_owned()  # type: ignore[attr-defined]
            and (started := _job_threads() - self.existing)
        ):
            self.started = started
            sys.settrace(None)
            raise KeyboardInterrupt
        return self


def _assert_the_ownerless_job_was_abandoned(stop: _StopOnceANewJobRuns) -> None:
    threads = stop.started
    assert threads, "no job thread started: the race was not exercised"
    registered = agent_dispatch.agent_jobs_of(None)
    try:
        for thread in threads:
            assert thread.name.removeprefix("agent-job-") not in registered, (
                f"{thread.name} has no owner and was left registered and running"
            )
            thread.join(30)
            assert not thread.is_alive(), f"{thread.name} was never cancelled"
    finally:
        for job in registered.values():
            if job.thread in threads:
                job.cancel.set()
                agent_dispatch.forget_agent_job(job)


def test_a_stop_inside_an_ownerless_run_agent_start_cancels_its_job(
    tmp_path: Path, daemon: _StopConfirmingDaemon,
) -> None:
    run_agent = make_run_agent_tool(str(tmp_path))
    stop = _StopOnceANewJobRuns()
    call = partial(run_agent, "never finishes", DEFAULT_AGENT_PATH, timeout="30")
    assert _interrupted(call, stop)
    _assert_the_ownerless_job_was_abandoned(stop)


def test_a_stop_inside_an_ownerless_run_parallel_start_cancels_its_job(
    tmp_path: Path, daemon: _StopConfirmingDaemon,
) -> None:
    run_parallel = make_run_parallel_tool(str(tmp_path))
    stop = _StopOnceANewJobRuns()
    tasks = json.dumps(["never finishes", "never finishes either"])
    assert _interrupted(partial(run_parallel, tasks, DEFAULT_AGENT_PATH, timeout="30"), stop)
    _assert_the_ownerless_job_was_abandoned(stop)


class _StopInTheLaunch:
    """Trace function: raise a tool call's Stop at the *n*-th point of a launch where one lands.

    Those are the line events of ``_register_and_start``'s own frame and the entry of the
    shield it starts the thread under (``call_without_injection``, its mark not yet
    published); inside the shield an injected Stop waits for the call to end.
    """

    def __init__(self, n: int) -> None:
        self.n = n
        self.seen = 0

    def __call__(self, frame: FrameType, event: str, arg: Any) -> Any:
        launch = agent_dispatch._register_and_start.__code__
        shielded = frame.f_code is tool_interrupt.call_without_injection.__code__ and (
            frame.f_back is not None and frame.f_back.f_code is launch)
        if frame.f_code is not launch and not shielded:
            return None
        if event == ("call" if shielded else "line"):
            self.seen += 1
            if self.seen == self.n:
                sys.settrace(None)
                raise ToolCallInterrupted
        return None if shielded else self


@pytest.mark.parametrize("parallel", [False, True], ids=["run_agent", "run_parallel"])
def test_a_tool_stop_inside_a_launch_leaves_no_job_that_never_runs(
    tmp_path: Path, daemon: _StopConfirmingDaemon, parallel: bool,
) -> None:
    """Audit 2026-12-13 (S1-3): a job was registered before the shield of its start began.

    A Stop of the tool call raised in between (the calling task runs on) left its owner a
    job whose thread never started: it never finished, ``agent_job`` could not kill it and
    a ``wait_any`` without a bound polled for good.
    """
    owner = SorcarAgent("launch-owner")
    tool = make_agent_job_tool(owner)
    if parallel:
        tasks = json.dumps(["never finishes", "never finishes either"])
        run_parallel = make_run_parallel_tool(str(tmp_path), owner)
        call = partial(run_parallel, tasks, DEFAULT_AGENT_PATH, timeout="1")
    else:
        run_agent = make_run_agent_tool(str(tmp_path), owner)
        call = partial(run_agent, "never finishes", DEFAULT_AGENT_PATH, wait="false")
    point = 0
    interrupted = True
    try:
        while interrupted:  # one Stop per point, until a launch goes through
            point += 1
            interrupted = _interrupted(call, _StopInTheLaunch(point))
            for job in agent_dispatch.agent_jobs_of(owner).values():
                assert "is still running" not in tool(job.job_id, "kill"), (
                    f"a Stop at point {point} of the launch left {job.job_id} registered "
                    "with a thread that never started"
                )
        assert point > 3, "the launch had too few points for the race to be exercised"
    finally:
        agent_dispatch.kill_jobs_of(owner)


def _inside(tid: int | None, method: str, event: threading.Event) -> bool:
    """Whether thread *tid* is inside *event*'s *method* (``wait`` or ``set``)."""
    frame = sys._current_frames().get(tid or -1)
    while frame is not None:
        if frame.f_code.co_name == method and frame.f_locals.get("self") is event:
            return True
        frame = frame.f_back
    return False


def _stopped_on_the_events_lock(
    call: Callable[[], object], event: threading.Event, method: str,
) -> bool:
    """Run *call* on a worker and Stop it while it waits for *event*'s own lock in *method*.

    The test holds the lock behind the event's ``set`` / ``wait`` (the
    job thread's ``running.set()``, another kill's ``cancel.set()``),
    injects the Stop once the worker is blocked on it, and releases it:
    the Stop then lands as the worker takes the lock.  Returns whether
    the worker ended with the ``KeyboardInterrupt``.
    """
    outcome: list[str] = []

    def body() -> None:
        try:
            call()
            outcome.append("returned")
        except KeyboardInterrupt:
            outcome.append("interrupted")

    worker = threading.Thread(target=body, name="stopped-caller", daemon=True)
    with event._cond:  # type: ignore[attr-defined]
        worker.start()
        deadline = time.monotonic() + 5
        while not _inside(worker.ident, method, event) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert _inside(worker.ident, method, event), f"the worker never reached {method}"
        assert inject_keyboard_interrupt(worker.ident or 0) == 1
    worker.join(30)
    assert not worker.is_alive()
    return outcome == ["interrupted"]


def _launch_and_wait(job: agent_dispatch.AgentJob) -> None:
    """A ``run_agent(wait="false")`` call's launch and startup wait."""
    agent_dispatch.launch_agent_job(job)
    agent_dispatch.wait_until_started(job)


def test_a_stop_on_a_job_events_lock_leaves_the_lock_free(
    tmp_path: Path, daemon: _StopConfirmingDaemon,
) -> None:
    """Audit 2026-11-04 (S6, P1): a Stop landing as ``running.wait`` / ``cancel.set``
    took the event's lock left it held for good (CPython gh-74174): the job thread's
    own ``running.set()`` then never returned, and a later kill of the job hung."""
    owner = object()
    job = agent_dispatch.new_agent_job("sorcar", _job_kwargs(tmp_path), owner)
    try:
        # The lock is held before the launch, so the job thread's running.set()
        # (the sub-task's tab) and the caller's startup wait contend for it.
        assert _stopped_on_the_events_lock(partial(_launch_and_wait, job), job.running, "wait")
        job.cancel.set()
        assert agent_dispatch.join_agent_job(job, 10.0), (
            "the stopped job thread never ended; it is at:\n"
            + "".join(traceback.format_stack(sys._current_frames()[job.thread.ident or 0]))
        )
        # A kill of the finished job, stopped while another setter holds
        # the cancel's lock, must not leave the run's end hanging on it.
        assert _stopped_on_the_events_lock(
            partial(agent_dispatch.kill_agent_job, job), job.cancel, "set",
        )
        ended = threading.Thread(
            target=agent_dispatch.kill_jobs_of, args=(owner,), name="run-end", daemon=True,
        )
        ended.start()
        ended.join(5.0)
        assert not ended.is_alive(), "kill_jobs_of hung on the finished job's cancel"
    finally:
        # is_set() reads the flag without the lock a failed case may have stranded.
        if not job.cancel.is_set():
            job.cancel.set()
        agent_dispatch.forget_agent_job(job)
