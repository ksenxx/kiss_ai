# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A daemon connection lost after the ``run`` was sent is not a task that "could not run".

Audit 2026-10-30 (S6), BUG: ``dispatch_result``'s generic branch turned
every ``ConnectionError`` into "the task could not run", including the
ones ``daemon_client.run`` raises after the ``run`` frame went out (the
daemon closing the socket mid-run, a frame over the client limit, a
kill whose ``stop`` could not be written).  The task may still be
running on the daemon then.  ``run`` now raises those as
``ConnectionLostError`` and ``dispatch_result`` reports the sub-task
as possibly still running; a failure before the ``run`` went out stays
a plain ``ConnectionError``, "could not run".

Real dispatches against local-WSS daemon stand-ins; nothing is mocked.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
import yaml
from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosed
from websockets.protocol import State

from kiss.agents.sorcar import agent_dispatch, cron_agent, daemon_client
from kiss.agents.sorcar.agent_dispatch import (
    DEFAULT_AGENT_PATH,
    kill_jobs_of,
    live_agent_jobs,
    make_agent_job_tool,
    make_run_agent_tool,
)
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core import tool_interrupt
from kiss.tests.agents.sorcar.test_dispatch_stop_cascade import _RecordingDaemon
from kiss.tests.agents.sorcar.test_dispatch_timeout import _LocalDaemon


def test_a_daemon_dropping_a_running_sub_task_reports_that_it_may_still_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    daemon = _RecordingDaemon(mode="drop")
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", None)
    try:
        out = make_run_agent_tool(str(tmp_path))("dropped child", DEFAULT_AGENT_PATH, timeout="30")
    finally:
        daemon.close()
    assert daemon.run_cmd is not None, "the run never reached the daemon"
    assert out.startswith(
        "Error: the connection to the daemon failed while the sorcar agent task ran",
    ), out
    assert "closed the connection" in out
    assert out.endswith("it MAY STILL BE RUNNING (and spending) on the daemon."), out


def test_a_sub_task_that_may_still_run_stays_a_live_job_of_its_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit 2026-11-12 (B4): the lost connection ended all that stood for the sub-task.

    The job was finished and forgotten: the caller's finish gate named
    no job before a merge removed the worktree under a sub-task that
    may still write there, and the budget it may still spend, which
    nothing charges any more, was shared out again.
    """
    daemon = _RecordingDaemon(mode="drop")
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", None)
    parent = SorcarAgent("lost-parent")
    parent.max_budget = 10.0
    parent.budget_used = 0.0
    parent._current_executor = None
    run_agent = make_run_agent_tool(str(tmp_path), parent)
    try:
        out = run_agent("dropped child", DEFAULT_AGENT_PATH, max_budget="4", timeout="30")
        assert out.endswith("it MAY STILL BE RUNNING (and spending) on the daemon."), out
        (job,) = live_agent_jobs(parent)
        assert job.finished and job.reported and job.result == out
        refusal = parent._block_finish_with_live_jobs("commit_and_merge", {})
        assert refusal is not None and job.job_id in refusal
        # Its $4 stay reserved: the next sub-task's share is half of the $6 left.
        run_agent("next child", DEFAULT_AGENT_PATH, timeout="30")
        assert daemon.run_cmd is not None
        assert float(daemon.run_cmd["maxBudget"]) == pytest.approx(3.0)
    finally:
        daemon.close()
        kill_jobs_of(parent)


def test_only_a_failure_after_the_run_was_sent_is_a_lost_connection(tmp_path: Path) -> None:
    with pytest.raises(ConnectionError, match="Cannot connect") as unreachable:
        daemon_client.run(
            "never sent", endpoint_file=str(tmp_path / "no-daemon.json"), timeout=5.0,
        )
    assert not isinstance(unreachable.value, daemon_client.ConnectionLostError)
    daemon = _RecordingDaemon(mode="drop")
    try:
        with pytest.raises(daemon_client.ConnectionLostError, match="closed the connection"):
            daemon_client.run("dropped child", endpoint_file=daemon.endpoint_file, timeout=10.0)
    finally:
        daemon.close()


class _ClosingDaemon(_LocalDaemon):
    """A daemon stand-in that closes every connection right after the ``auth`` handshake."""

    def __init__(self) -> None:
        super().__init__("kiss_connection_lost_")

    async def _handle(self, ws: ServerConnection) -> None:
        return  # returning closes the connection


class _HoldTheRunUntilTheSocketIsClosed:
    """Trace hook on ``daemon_client.run``: hold the ``run`` frame until the connection is dead.

    Fires at the first line of ``run``'s frame once the command is
    built, i.e. just before it is sent.
    """

    def __init__(self) -> None:
        self.fired = False

    def __call__(self, frame: FrameType, event: str, arg: Any) -> Any:
        if frame.f_code is not daemon_client.run.__code__:
            return None
        if event == "line" and frame.f_locals.get("cmd") is not None and not self.fired:
            self.fired = True
            _wait_until_closed(frame.f_locals["inbox"].ws)
        return self


def _wait_until_closed(ws: Any) -> None:
    deadline = time.monotonic() + 10
    while ws.state is not State.CLOSED and time.monotonic() < deadline:
        time.sleep(0.01)


def _run_traced(trace: Any, **kwargs: Any) -> BaseException | None:
    """Call ``daemon_client.run`` on a worker thread traced by *trace*; return what it raised."""
    outcome: list[BaseException | None] = []

    def call() -> None:
        sys.settrace(trace)
        try:
            daemon_client.run("dropped child", timeout=30.0, **kwargs)
            outcome.append(None)
        except BaseException as exc:  # noqa: BLE001 - captured for the assertions
            outcome.append(exc)
        finally:
            sys.settrace(None)

    worker = threading.Thread(target=call, name="traced-caller")
    worker.start()
    worker.join(60)
    assert not worker.is_alive()
    return outcome[0]


def test_a_run_the_daemon_closed_on_before_it_was_sent_could_not_run() -> None:
    daemon = _ClosingDaemon()
    trace = _HoldTheRunUntilTheSocketIsClosed()
    try:
        error = _run_traced(trace, endpoint_file=daemon.endpoint_file)
    finally:
        daemon.close()
    assert trace.fired, "the run was never built: the race was not exercised"
    assert type(error) is ConnectionError, repr(error)
    assert "before the task was sent" in str(error)


class _CancelOnceTheSocketIsClosed:
    """Trace hook on ``daemon_client.run``: cancel once the started task's connection is dead.

    At the first line of ``run``'s frame after the task's ``running=true``
    arrived, waits (bounded) until the daemon's close has been processed
    on the client's connection, then sets the cancel: the loop's next
    turn tries to send the ``stop`` on the closed connection.
    """

    def __init__(self, cancel: threading.Event) -> None:
        self.cancel = cancel
        self.fired = False

    def __call__(self, frame: FrameType, event: str, arg: Any) -> Any:
        if frame.f_code is not daemon_client.run.__code__:
            return None
        if event == "line" and frame.f_locals.get("started") and not self.fired:
            self.fired = True
            _wait_until_closed(frame.f_locals["inbox"].ws)
            self.cancel.set()
        return self


def test_a_cancel_whose_stop_cannot_be_sent_is_a_lost_connection() -> None:
    daemon = _RecordingDaemon(mode="drop")
    cancel = threading.Event()
    trace = _CancelOnceTheSocketIsClosed(cancel)
    try:
        error = _run_traced(trace, endpoint_file=daemon.endpoint_file, cancel=cancel)
    finally:
        daemon.close()
    assert trace.fired, "the task never started: the race was not exercised"
    assert isinstance(error, daemon_client.ConnectionLostError), repr(error)
    assert "failed while stopping the cancelled task" in str(error)


class _LosingDaemon(_LocalDaemon):
    """A daemon stand-in that loses the runs named ``dropped`` and says later how they ended.

    A ``dropped`` run starts, reports $0.50 of spend and is dropped
    with nothing to resume it by; any other run finishes at once and
    for nothing.  A recovery ``resumeSession`` is answered as a daemon
    answers one: the tab attached to the running task until :attr:`over`
    is set, then the run's row ($2.00 in all, with its result) and no
    running task.
    """

    def __init__(self) -> None:
        self.over = threading.Event()
        self.recoveries = 0
        # Once armed, set by the second recovery to arrive: the two get their answers then.
        self.paired: asyncio.Event | None = None
        self._pair_arrivals = 0
        super().__init__("kiss_losing_daemon_")

    def arm_pair(self) -> None:
        """Hold the next recoveries until two of them have arrived (30 s at most).

        Called with no recovery in flight; arrivals are counted from here.
        """
        self._pair_arrivals = 0
        self.paired = asyncio.Event()

    async def _handle(self, ws: ServerConnection) -> None:
        try:
            cmd: dict[str, Any] = json.loads(await ws.recv())
            tab = {"tabId": cmd.get("tabId", "")}
            if cmd["type"] == "resumeSession":
                await self._recover(ws, {**tab, "replayId": cmd["replayId"]})
                return
            self.run_cmd = cmd
            await ws.send(json.dumps({"type": "status", "running": True, **tab}))
            if cmd["prompt"].startswith("dropped"):
                await ws.send(json.dumps(_spend(0.5, 100, 1, "usage_info") | tab))
                return  # returning closes the connection
            await ws.send(json.dumps(_spend(0.0, 0, 0, "result") | tab))
            await ws.send(json.dumps({"type": "status", "running": False, **tab}))
            async for _ in ws:  # the client's closeTab, then its close
                pass
        except ConnectionClosed:
            pass

    async def _recover(self, ws: ServerConnection, scope: dict[str, Any]) -> None:
        self.recoveries += 1
        if self.paired is not None:
            self._pair_arrivals += 1
            if self._pair_arrivals == 2:
                self.paired.set()
            try:
                await asyncio.wait_for(self.paired.wait(), 30)
            except TimeoutError:
                pass  # the other never came: the test's count fails, not its join
        if self.over.is_set():
            events = [_spend(2.0, 400, 4, "usage_info"), _spend(2.0, 400, 4, "result")]
            await ws.send(json.dumps({"type": "task_events", "events": events, **scope}))
        else:
            await ws.send(json.dumps({"type": "status", "running": True, **scope}))
        await ws.send(json.dumps(
            {"type": "replayDone", "attached": not self.over.is_set(), **scope},
        ))


def _ask_catching(agent_job: Any, job_id: str, errors: list[BaseException]) -> None:
    """Thread target: one ``agent_job`` call, what it raised kept for the test."""
    try:
        agent_job(job_id)
    except BaseException as e:
        errors.append(e)


def _spend(cost: float, tokens: int, steps: int, kind: str) -> dict[str, Any]:
    """A ``usage_info`` or ``result`` event of a task that has spent this much so far."""
    event = {
        "type": kind, "cost": f"{cost:.4f}", "cost_usd": cost, "total_tokens": tokens,
        "step_count": steps,
    }
    if kind == "result":
        event |= {"success": True, "summary": "the child's own result"}
    return event


def test_a_lost_sub_task_is_settled_once_the_daemon_says_it_is_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sweep 2026-12-13: a lost sub-task's budget stayed reserved for the rest of its caller's run.

    49 sub-tasks of two launches lost their daemon connections, ran to
    their ends on the daemon, and $1,613 stayed reserved: every later
    ``run_agent`` was refused.  The daemon is now asked how such a run
    ended before the caller's remainder is shared again, at its finish
    gate and by ``agent_job``; once it is over the caller is charged
    the rest once, the reservation lapses and the job has the result.
    """
    daemon = _LosingDaemon()
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", None)
    parent = SorcarAgent("lost-parent")
    parent.max_budget = 10.0
    parent.budget_used = 0.0
    parent._current_executor = None
    run_agent = make_run_agent_tool(str(tmp_path), parent)
    agent_job = make_agent_job_tool(parent)
    try:
        out = run_agent("dropped child", DEFAULT_AGENT_PATH, max_budget="4", timeout="30")
        assert out.endswith("it MAY STILL BE RUNNING (and spending) on the daemon."), out
        (job,) = live_agent_jobs(parent)
        assert parent.budget_used == pytest.approx(0.5)
        # No time to ask in, then asked once and not again so soon after
        # ("soon" is an hour here, however slow the machine).  The first
        # ask has no pause: a never-asked job counts as asked at time 0,
        # and a host booted less than an hour ago would skip it.
        monkeypatch.setattr(agent_dispatch, "_SETTLE_PAUSE_SECONDS", 0.0)
        with monkeypatch.context() as no_time:
            no_time.setattr(daemon_client, "_OUTCOME_SECONDS", 0.0)
            assert agent_job(job.job_id) == out and daemon.recoveries == 0
        assert agent_job(job.job_id) == out and daemon.recoveries == 1
        monkeypatch.setattr(agent_dispatch, "_SETTLE_PAUSE_SECONDS", 3600.0)
        assert agent_job(job.job_id) == out and daemon.recoveries == 1
        monkeypatch.setattr(agent_dispatch, "_SETTLE_PAUSE_SECONDS", 0.0)
        # Still running, says the daemon: the job, its gate and its $3.50 stay.
        assert parent._block_finish_with_live_jobs("commit_and_merge", {}) is not None
        run_agent("a child that finishes", DEFAULT_AGENT_PATH, timeout="30")
        assert daemon.run_cmd is not None
        assert float(daemon.run_cmd["maxBudget"]) == pytest.approx(3.0)
        assert daemon.recoveries == 3 and live_agent_jobs(parent) == [job]
        # Over, and two calls learn it at once: one of them charges the $1.50 since.
        daemon.over.set()
        daemon.arm_pair()
        errors: list[BaseException] = []
        askers = [
            threading.Thread(target=_ask_catching, args=(agent_job, job.job_id, errors))
            for _ in range(2)
        ]
        for asker in askers:
            asker.start()
        for asker in askers:
            asker.join(60)
        assert not any(asker.is_alive() for asker in askers) and errors == []
        assert daemon.recoveries == 5 and parent.budget_used == pytest.approx(2.0)
        assert live_agent_jobs(parent) == []
        assert parent._block_finish_with_live_jobs("finish", {}) is None
        recovered = yaml.safe_load(agent_job(job.job_id))
        assert recovered["success"] is True and recovered["summary"] == "the child's own result"
        # The next share is half of what is left, and the daemon is not asked again.
        run_agent("a child that finishes", DEFAULT_AGENT_PATH, timeout="30")
        assert float(daemon.run_cmd["maxBudget"]) == pytest.approx(4.0)
        assert daemon.recoveries == 5 and parent.budget_used == pytest.approx(2.0)
    finally:
        daemon.close()
        kill_jobs_of(parent)


class _StopTheCallerAt:
    """Trace hook: a Stop injected into the calling tool's thread at the first line of *step*.

    Fires in the frame of *step*, on whichever thread runs it.
    """

    def __init__(self, step: Any) -> None:
        self.code = step.__code__
        self.caller = 0
        self.fired = False

    def __call__(self, frame: FrameType, event: str, arg: Any) -> Any:
        if frame.f_code is not self.code:
            return None
        if event == "line" and not self.fired:
            self.fired = True
            tool_interrupt.inject_async_exception(self.caller, KeyboardInterrupt)
        return self


def _call_as_the_stopped_caller(
    trace: _StopTheCallerAt, raised: list[BaseException], call: Any, *args: Any,
) -> None:
    """Call ``call(*args)`` with *trace* on this thread and on those started meanwhile.

    What the call raised is appended to *raised*.
    """
    trace.caller = threading.get_ident()
    previous_trace = threading.gettrace()  # a coverage or debugger tracer, put back below
    threading.settrace(trace)
    sys.settrace(trace)
    try:
        call(*args)
    except BaseException as exc:  # noqa: BLE001 - captured for the assertions
        raised.append(exc)
    finally:
        sys.settrace(None)
        threading.settrace(previous_trace)


@pytest.mark.parametrize(
    "stopped_at", [daemon_client.outcome_of, agent_dispatch._attribute_dispatch_usage],
)
def test_a_stop_during_the_settlement_of_a_lost_sub_task_keeps_its_charge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stopped_at: Any,
) -> None:
    """Cost audit 2026-12-14: a Stop during the settlement lost the rest of the sub-task's spend.

    The settlement ran on the thread of the calling tool.  A Stop
    injected as the daemon was asked left the job unsettled, for good
    once the caller's run ended; one injected as the charge started
    left it claimed, with nothing to retry the charge by.  Either way
    $1.50 of a $2.00 sub-task never reached its caller.  The round now
    runs to its end on a thread of its own; the Stop ends the caller's
    wait for it.
    """
    daemon = _LosingDaemon()
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", None)
    monkeypatch.setattr(agent_dispatch, "_SETTLE_PAUSE_SECONDS", 0.0)
    parent = SorcarAgent("stopped-parent")
    parent.max_budget = 10.0
    parent.budget_used = 0.0
    parent._current_executor = None
    run_agent = make_run_agent_tool(str(tmp_path), parent)
    agent_job = make_agent_job_tool(parent)
    trace = _StopTheCallerAt(stopped_at)
    raised: list[BaseException] = []
    try:
        out = run_agent("dropped child", DEFAULT_AGENT_PATH, max_budget="4", timeout="30")
        assert out.endswith("it MAY STILL BE RUNNING (and spending) on the daemon."), out
        (job,) = live_agent_jobs(parent)
        assert parent.budget_used == pytest.approx(0.5)
        daemon.over.set()
        caller = threading.Thread(
            target=_call_as_the_stopped_caller, args=(trace, raised, agent_job, job.job_id),
            name="stopped-caller",
        )
        caller.start()
        caller.join(60)
        assert not caller.is_alive()
        assert trace.fired, "the settlement never got there: the race was not exercised"
        assert [type(exc) for exc in raised] == [KeyboardInterrupt]
        # The Stop is raised, and the $1.50 since the wait ended are charged all the same.
        deadline = time.monotonic() + 10
        while live_agent_jobs(parent) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert live_agent_jobs(parent) == []
        assert parent.budget_used == pytest.approx(2.0)
        recovered = yaml.safe_load(agent_job(job.job_id))
        assert recovered["success"] is True and recovered["summary"] == "the child's own result"
        assert daemon.recoveries == 1 and parent.budget_used == pytest.approx(2.0)
    finally:
        daemon.close()
        kill_jobs_of(parent)
