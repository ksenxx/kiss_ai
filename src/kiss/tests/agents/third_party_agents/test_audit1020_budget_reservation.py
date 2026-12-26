# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Budgets handed to still-running sub-tasks are reserved against the caller.

Audit 2026-10-20, finding B4-F1: a ``run_agent(wait="false")`` child's
budget share was computed from the caller's remainder alone, so three
overlapping non-blocking calls on a $10 parent each got $5 ($15 against
a $10 remainder) and the parent could die of budget exhaustion caused
by budgets it handed out.  Now each dispatched job records the budget
it was given (:attr:`AgentJob.budget`) and a later call takes what
the caller's still-running jobs hold off the remainder before
splitting it.

The children run against a daemon stand-in that keeps every sub-task
running until the test releases it, so the reservations are live while
the next calls plan.  Real threads and a real local-WSS daemon
connection; nothing is mocked.
"""

from __future__ import annotations

import contextlib
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from kiss.agents.sorcar import agent_dispatch, cron_agent, sea_apply
from kiss.agents.sorcar.agent_dispatch import (
    DEFAULT_AGENT_PATH,
    live_agent_jobs,
    make_run_agent_tool,
    make_run_parallel_tool,
)
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core.tool_interrupt import ToolCallInterrupted
from kiss.tests.agents.third_party_agents.muse_test_utils import ended_or_stopped, wait_until
from kiss.tests.agents.third_party_agents.recording_daemon import (
    HoldingDaemon,
    serve_recording_daemon,
)
from kiss.tests.server.pause import Pause


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(tmp_path / "no-daemon.json"))
    monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", None)


@pytest.fixture()
def daemon() -> Iterator[HoldingDaemon]:
    with serve_recording_daemon(cron_agent, "_daemon_endpoint_file", HoldingDaemon) as stand_in:
        assert isinstance(stand_in, HoldingDaemon)
        yield stand_in


def _parent(budget: float) -> SorcarAgent:
    """A parent with *budget* to spend and nothing spent yet."""
    parent = SorcarAgent("reserve-parent")
    parent.max_budget = budget
    parent.budget_used = 0.0
    parent._current_executor = None
    return parent


def _settle(
    parent: SorcarAgent, daemon: HoldingDaemon, *callers: threading.Thread, patience: float = 30.0
) -> None:
    """Release the held sub-tasks and wait for every job of *parent* to finish.

    *callers* (threads that may still register a child) are joined
    first, so no child registers after the jobs were drained.  One
    still running after *patience* seconds gets the Stop of its tool
    call, which launches nothing more, and fails the test; the jobs
    are removed from the registry even then.
    """
    daemon.release()
    try:
        late = [
            caller.name for caller in callers
            if caller.ident is not None and not ended_or_stopped(caller, patience)
        ]
        assert not late, late
        unfinished = [
            job.job_id for job in live_agent_jobs(parent)
            if not agent_dispatch.join_agent_job(job, 30.0)
        ]
        assert not unfinished, unfinished
    finally:
        agent_dispatch.kill_jobs_of(parent)


def _budgets(daemon: HoldingDaemon) -> list[float]:
    return [float(command["maxBudget"]) for command in daemon.run_commands]


def _granted(daemon: HoldingDaemon) -> list[float]:
    """What each sub-task may spend once the daemon applied the cap it was sent."""
    commands = [dict(command) for command in daemon.run_commands]
    for command in commands:
        sea_apply.cap_budget(command)
    return [float(command["maxBudget"]) for command in commands]


def test_overlapping_non_blocking_children_split_what_is_left(
    tmp_path: Path,
    daemon: HoldingDaemon,
) -> None:
    """Three live ``wait="false"`` children of a $10 parent get 5, 2.5 and 1.25, not 5, 5, 5."""
    parent = _parent(10.0)
    run_agent = make_run_agent_tool(str(tmp_path), parent)
    try:
        notices = [
            run_agent(task, DEFAULT_AGENT_PATH, wait="false", timeout="60")
            for task in ("first", "second", "third")
        ]
        assert all(notice.startswith("Started the ") for notice in notices), notices
        jobs = live_agent_jobs(parent)
        assert len(jobs) == 3
        assert _budgets(daemon) == pytest.approx([5.0, 2.5, 1.25])
        assert sorted(job.budget or 0.0 for job in jobs) == pytest.approx([1.25, 2.5, 5.0])
        assert sum(_budgets(daemon)) < parent.max_budget
    finally:
        _settle(parent, daemon)
    # The reservations are released with the jobs: a child dispatched
    # after they finished (their stand-in spend is $0) gets half of the
    # whole remainder again.
    assert live_agent_jobs(parent) == []
    daemon.gate.clear()
    try:
        run_agent("fourth", DEFAULT_AGENT_PATH, wait="false", timeout="60")
        assert _budgets(daemon)[-1] == pytest.approx(5.0)
    finally:
        _settle(parent, daemon)


def _plan(parent: SorcarAgent, work_dir: Path, task: str, max_budget: str = "") -> dict[str, Any]:
    """Plan a ``run_agent`` call of *parent* without starting it."""
    plan = agent_dispatch.plan_run_agent(
        str(work_dir), task, DEFAULT_AGENT_PATH, max_budget=max_budget, parent_agent=parent
    )
    assert isinstance(plan, dict), plan
    return plan


def _start(plan: dict[str, Any], parent: SorcarAgent) -> agent_dispatch.AgentJob:
    """Build the job of *plan* and launch it, as ``run_agent`` does."""
    job = agent_dispatch.new_agent_job(plan["name"], plan, parent)
    agent_dispatch.launch_agent_job(job)
    return job


def test_calls_planned_concurrently_still_see_each_others_reservation(
    tmp_path: Path,
    daemon: HoldingDaemon,
) -> None:
    """Two ``run_agent`` calls of one owner that overlap do not both take half.

    Two tool calls executing at the same time (the Codex MCP bridge
    runs each on its own thread) both plan before either job exists,
    so a snapshot of the owner's live jobs taken at plan time is
    empty for both and each would get half of the $10 remainder.
    The reservation is read where the budget is resolved, under the
    job registry's lock, so whichever job resolves second sees the
    first one's $5 and gets half of the $5 left.
    """
    parent = _parent(10.0)
    plans = [_plan(parent, tmp_path, task) for task in ("first", "second")]
    try:
        jobs = [_start(plan, parent) for plan in plans]
        for job in jobs:
            agent_dispatch.wait_until_started(job)
            assert not job.finished, job.result
        assert sorted(_budgets(daemon)) == pytest.approx([2.5, 5.0])
    finally:
        _settle(parent, daemon)


def test_an_explicit_budget_is_reserved_from_registration(
    tmp_path: Path,
    daemon: HoldingDaemon,
) -> None:
    """A concurrent call with its own ``max_budget`` holds it before its job thread runs.

    The explicit $1 child of a $1 parent is registered, and an
    inherited sibling planned at the same time is started right after
    it: the sibling's resolution finds the $1 already held and gets
    the exhaustion error, not half of a remainder that is spoken for.
    """
    parent = _parent(1.0)
    greedy = _plan(parent, tmp_path, "greedy", max_budget="1")
    starved = _plan(parent, tmp_path, "starved")
    try:
        greedy_job = _start(greedy, parent)
        assert greedy_job.budget == pytest.approx(1.0)
        starved_job = _start(starved, parent)
        assert agent_dispatch.join_agent_job(starved_job, 30.0)
        assert "reserve-parent has no remaining budget" in starved_job.result, starved_job.result
        assert "$1.0000 of its remainder is reserved" in starved_job.result, starved_job.result
        agent_dispatch.wait_until_started(greedy_job)
        assert _budgets(daemon) == pytest.approx([1.0])
    finally:
        _settle(parent, daemon)


def test_concurrent_explicit_budget_calls_do_not_refuse_each_other(
    tmp_path: Path,
    daemon: HoldingDaemon,
) -> None:
    """Audit 2026-11-08 S1/F3: two concurrent explicit-budget calls are admitted in order.

    Two ``run_agent`` calls of a $10 parent each ask for the whole $10
    and both register before either job thread resolves its cap (two
    tool calls on two threads).  An explicit budget was published as a
    reservation at registration but admitted only on the job's thread,
    so each thread found the other's $10 held and both failed with the
    exhaustion error while the parent's $10 sat unspent.  A request is
    now admitted in the registration's critical section (lowered to the
    unreserved remainder, or refused): the first call runs with the
    $10, the second is refused at once and holds nothing.
    """
    parent = _parent(10.0)
    plans = [_plan(parent, tmp_path, task, max_budget="10") for task in ("first", "second")]
    first, second = [agent_dispatch.new_agent_job(plan["name"], plan, parent) for plan in plans]
    try:
        # Both registered before either job thread can take the registry lock.
        with agent_dispatch._AGENT_JOBS_LOCK:
            agent_dispatch.launch_agent_job(first)
            agent_dispatch.launch_agent_job(second)
            assert first.budget == pytest.approx(10.0) and not first.finished
            assert second.finished, "the second request was not refused at registration"
            assert second.running.is_set(), "no thread will signal a refused job's result"
            assert second.result.startswith("Error: the sorcar agent task could not run: ")
            assert "reserve-parent has no remaining budget" in second.result, second.result
            assert "$10.0000 of its remainder is reserved" in second.result, second.result
            assert live_agent_jobs(parent) == [first]
        agent_dispatch.wait_until_started(first)
        assert not first.finished, first.result
        assert _budgets(daemon) == pytest.approx([10.0])
    finally:
        _settle(parent, daemon)

    # A request that fits partly is admitted for what is left, at
    # registration: a call registered meanwhile sees $4 + $6 held, not
    # $4 + $10, and the daemon is sent each job's bound ($4 and $6).
    daemon.gate.clear()
    small = _plan(parent, tmp_path, "small", max_budget="4")
    large = _plan(parent, tmp_path, "large", max_budget="10")
    try:
        with agent_dispatch._AGENT_JOBS_LOCK:
            jobs = [_start(plan, parent) for plan in (small, large)]
            assert [job.budget for job in jobs] == pytest.approx([4.0, 6.0])
        for job in jobs:
            agent_dispatch.wait_until_started(job)
            assert not job.finished, job.result
        sent = sorted((c["maxBudget"], c["budgetCap"]) for c in daemon.run_commands[-2:])
        assert sent == [(4.0, 4.0), (10.0, 6.0)], daemon.run_commands
    finally:
        _settle(parent, daemon)

    # Review R8: the admitted bound holds when the remainder grows before
    # the dispatch.  A $10 request admitted for the $6 beside a live $4
    # job is dispatched only after that job finished at no cost: the $10
    # is unspent again, but the bound sent is still the $6, since a $4
    # call registered meanwhile was granted against the $6 reservation
    # (the dispatch used to send the grown remainder: $10 + $4 of a $10
    # parent).  The second job's thread is held before its dispatch by
    # an instrumentation of the real code path; nothing is replaced.
    daemon.gate.clear()
    try:
        first = _start(_plan(parent, tmp_path, "first", max_budget="4"), parent)
        agent_dispatch.wait_until_started(first)
        assert not first.finished, first.result
        second = agent_dispatch.new_agent_job(
            "sorcar", _plan(parent, tmp_path, "second", max_budget="10"), parent,
        )
        with Pause(
            agent_dispatch._finish_agent_job.__code__, lambda loc: loc["job"] is second,
        ) as held:
            agent_dispatch.launch_agent_job(second)
            assert held.paused.wait(30.0)
            assert second.budget == pytest.approx(6.0)
            daemon.release()
            assert agent_dispatch.join_agent_job(first, 30.0), first.result
            assert parent._live_budget_used() == pytest.approx(0.0)
            daemon.gate.clear()
            held.release()
            agent_dispatch.wait_until_started(second)
            assert not second.finished, second.result
            third = _start(_plan(parent, tmp_path, "third", max_budget="4"), parent)
            agent_dispatch.wait_until_started(third)
            assert not third.finished, third.result
        sent = [(c["maxBudget"], c["budgetCap"]) for c in daemon.run_commands[-2:]]
        assert sent == [(10.0, 6.0), (4.0, 4.0)], daemon.run_commands
        assert [second.budget, third.budget] == pytest.approx([6.0, 4.0])
    finally:
        _settle(parent, daemon)


def test_a_child_that_finished_between_planning_and_dispatch_is_not_charged_twice(
    tmp_path: Path,
    daemon: HoldingDaemon,
) -> None:
    """R4 review issue 1: a reservation lapses once the child's spend is on the ledger.

    A $10 parent starts a $5 child; a second call is planned while the
    first runs (so the plan holds its $5 reservation); the first then
    finishes spending its whole $5 before the second is dispatched.
    The ledger says $5 spent and nothing is held any more, so the
    second child gets half of the $5 left — not ``BudgetExceededError``
    from the stale reservation being taken off the remainder a second
    time.
    """
    parent = _parent(10.0)
    run_agent = make_run_agent_tool(str(tmp_path), parent)
    daemon.result["cost"] = "5.000000"
    try:
        run_agent("first", DEFAULT_AGENT_PATH, wait="false", timeout="60")
        first = live_agent_jobs(parent)
        assert [job.budget for job in first] == pytest.approx([5.0])
        plan = _plan(parent, tmp_path, "second")
    finally:
        _settle(parent, daemon)
    assert parent._live_budget_used() == pytest.approx(5.0)
    assert all(job.finished for job in first)
    daemon.gate.clear()
    try:
        job = _start(plan, parent)
        agent_dispatch.wait_until_started(job)
        assert not job.finished, job.result
        assert _budgets(daemon) == pytest.approx([5.0, 2.5])
    finally:
        _settle(parent, daemon)


class PausingParent(SorcarAgent):
    """A parent whose ledger read for a sub-task's share can be held open.

    The real ``SorcarAgent`` ledger and share arithmetic are used; the
    override only adds a synchronization point right after the ledger
    was read, so a test can let another child settle in that window.
    """

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.pause = False
        self.ledger_read = threading.Event()
        self.resume = threading.Event()

    def _subagent_budget_share(self, num_tasks: int) -> float | None:
        share = super()._subagent_budget_share(num_tasks)
        if self.pause:
            self.ledger_read.set()
            assert self.resume.wait(30.0)
        return share


def test_a_child_settling_between_the_ledger_and_reservation_reads_is_counted(
    tmp_path: Path,
    daemon: HoldingDaemon,
) -> None:
    """Review round 1, item 2: a child that finishes mid-resolution is never dropped from both.

    A $10 parent runs a $5 child.  A second child resolves its share
    while the first still runs; the first then finishes (its $8 spend
    arrives) before the second child's resolution is done.  Reading the
    ledger first and the reservations second saw the old ledger ($0
    spent) and no reservation, and handed the second child $5 of the
    $2 actually left.  A child's spend now lands, and its reservation
    lapses, in the critical section the resolution holds (audit
    2026-10-30 S6), so the first child settles only after the second
    child's share was resolved against its live $5 reservation:
    (10 - 5) / 2 = $2.50.
    """
    parent = PausingParent("reserve-parent")
    parent.max_budget = 10.0
    parent.budget_used = 0.0
    parent._current_executor = None
    run_agent = make_run_agent_tool(str(tmp_path), parent)
    daemon.result["cost"] = "8.000000"
    try:
        run_agent("first", DEFAULT_AGENT_PATH, wait="false", timeout="60")
        first = live_agent_jobs(parent)
        assert [job.budget for job in first] == pytest.approx([5.0])
        plan = _plan(parent, tmp_path, "second")
        parent.pause = True
        second = _start(plan, parent)
        assert parent.ledger_read.wait(30.0)
        daemon.release()
        # The first child's spend waits for the resolution in progress.
        assert not agent_dispatch.join_agent_job(first[0], 0.5)
        assert parent._live_budget_used() == pytest.approx(0.0)
        parent.resume.set()
        assert agent_dispatch.join_agent_job(first[0], 30.0)
        assert agent_dispatch.join_agent_job(second, 30.0)
        assert _budgets(daemon) == pytest.approx([5.0, 2.5])
    finally:
        parent.resume.set()
        _settle(parent, daemon)


def test_fan_out_siblings_split_the_unreserved_remainder_equally(
    tmp_path: Path,
    daemon: HoldingDaemon,
) -> None:
    """A ``run_parallel`` after a live child splits (remainder - reserved) evenly, N+1 ways."""
    parent = _parent(10.0)
    run_agent = make_run_agent_tool(str(tmp_path), parent)
    run_parallel = make_run_parallel_tool(str(tmp_path), parent)
    try:
        run_agent("first", DEFAULT_AGENT_PATH, wait="false", timeout="60")
        # The call blocks for its timeout: short, so the two children are
        # still held when it returns their notices.
        out = run_parallel(json.dumps(["second", "third"]), DEFAULT_AGENT_PATH, timeout="0.5")
        entries = yaml.safe_load(out)
        assert len(entries) == 2 and all("still running" in e for e in entries), out
        assert wait_until(lambda: len(daemon.run_commands) == 3, 10.0), daemon.run_commands
        # (10 - 5) / (2 + 1) each, whichever thread resolves its budget
        # first: the other takes that share off and splits the rest
        # with the caller alone.
        assert _budgets(daemon) == pytest.approx([5.0, 5.0 / 3, 5.0 / 3])
    finally:
        _settle(parent, daemon)


def _fan_out(run_parallel: Any, tasks: list[str], max_budget: str, out: list[str]) -> None:
    """Thread body: one ``run_parallel`` call whose children are still held when it returns.

    A call that :func:`_settle` stopped adds nothing to *out*.
    """
    with contextlib.suppress(ToolCallInterrupted):
        out.append(run_parallel(
            json.dumps(tasks), DEFAULT_AGENT_PATH, max_budget=max_budget, timeout="0.5",
        ))


def _builds_a2(frame_locals: dict[str, Any]) -> bool:
    """Match the ``new_agent_job`` call of the task A2: a *matching* of :class:`Pause`."""
    return "A2" in frame_locals["kwargs"]["prompt"]


def test_settling_stops_a_fan_out_before_it_launches_another_child(
    tmp_path: Path,
    daemon: HoldingDaemon,
) -> None:
    """A fan-out still between two children when its test gives up launches none afterwards.

    ``_settle`` only waited for the fan-out's thread: one that outlived
    the wait registered and launched its next child after the parent's
    jobs were purged, towards whatever daemon the next test served.
    """
    parent = _parent(9.0)
    run_parallel = make_run_parallel_tool(str(tmp_path), parent)
    out: list[str] = []
    call = threading.Thread(
        target=_fan_out, args=(run_parallel, ["A1", "A2"], "", out), name="fan-out"
    )
    try:
        with Pause(agent_dispatch.new_agent_job.__code__, _builds_a2) as held:
            call.start()
            assert held.paused.wait(30.0)
            assert wait_until(lambda: len(daemon.run_commands) == 1, 10.0), daemon.run_commands
            # Held inside one blocking call, the thread cannot meet its Stop yet.
            with pytest.raises(RuntimeError, match="fan-out is still running after its Stop"):
                _settle(parent, daemon, call, patience=0.2)
        # Let go only now, the fan-out meets its Stop before it builds A2.
        call.join(30.0)
        assert not call.is_alive() and out == []
        assert len(daemon.run_commands) == 1 and not agent_dispatch.agent_jobs_of(parent)
    finally:
        _settle(parent, daemon, call)


def test_the_children_of_one_fan_out_reserve_against_each_other(
    tmp_path: Path,
    daemon: HoldingDaemon,
) -> None:
    """Audit 2026-11-21 S1/F1: a fan-out's children never counted each other's budget.

    That is safe only while nothing else changes between their
    resolutions.  A $9 parent starts a fan-out of two; the first child
    resolves its $3 share; another call then takes the $6 left with an
    explicit budget; the second child, launched after it, saw that $6
    alone and was handed (9 - 6) / 3 = $1 more: $10 against $9.  And
    two children given ``max_budget="9"`` were each admitted for the
    whole $9.  Every budget now comes out of what all the other live
    jobs leave: the late child gets the exhaustion error, and the two
    explicit ones share the $9.
    """
    parent = _parent(9.0)
    run_agent = make_run_agent_tool(str(tmp_path), parent)
    run_parallel = make_run_parallel_tool(str(tmp_path), parent)
    out: list[str] = []
    call = threading.Thread(target=_fan_out, args=(run_parallel, ["A1", "A2"], "", out))
    try:
        # The launch loop of the fan-out, held between its two children.
        with Pause(
            agent_dispatch.new_agent_job.__code__, lambda loc: "A2" in loc["kwargs"]["prompt"],
        ) as held:
            call.start()
            assert held.paused.wait(30.0)
            assert wait_until(lambda: len(daemon.run_commands) == 1, 10.0), daemon.run_commands
            notice = run_agent("B", DEFAULT_AGENT_PATH, max_budget="6", wait="false", timeout="60")
            assert notice.startswith("Started the "), notice
        call.join(30.0)
        assert not call.is_alive()
        entries = yaml.safe_load(out[0])
        assert "still running" in entries[0], out
        assert "reserve-parent has no remaining budget" in entries[1], out
        assert "$9.0000 of its remainder is reserved" in entries[1], out
        assert _granted(daemon) == pytest.approx([3.0, 6.0])
        assert agent_dispatch.reserved_budget(live_agent_jobs(parent)) == pytest.approx(9.0)
    finally:
        # The fan-out first: released by an early exit, it may still
        # register its second child.
        _settle(parent, daemon, call)

    # Two children that each ask for the whole remainder share it; a
    # request the remainder covers for both is granted as asked.
    for asked, granted in (("9", 4.5), ("2", 2.0)):
        daemon.gate.clear()
        sent = len(daemon.run_commands)
        try:
            _fan_out(run_parallel, ["first", "second"], asked, out)
            entries = yaml.safe_load(out[-1])
            assert len(entries) == 2 and all("still running" in e for e in entries), out
            assert wait_until(lambda: len(daemon.run_commands) == sent + 2, 10.0)
            assert _budgets(daemon)[sent:] == pytest.approx([float(asked)] * 2)
            assert _granted(daemon)[sent:] == pytest.approx([granted] * 2)
            assert agent_dispatch.reserved_budget(live_agent_jobs(parent)) == pytest.approx(
                2 * granted)
        finally:
            _settle(parent, daemon)

    # What a sibling's cap leaves (a review holds $10 of its $30 share)
    # stays with the caller: the other child gets the call's even split,
    # (90 - 0) / 3, not (90 - 10) / 2, whichever of them resolves first.
    parent = _parent(90.0)
    run_parallel = make_run_parallel_tool(str(tmp_path), parent)
    daemon.gate.clear()
    sent = len(daemon.run_commands)
    tasks = ["Review the diff for bugs", "Implement the feature"]
    call = threading.Thread(target=_fan_out, args=(run_parallel, tasks, "", out))
    try:
        with Pause(
            agent_dispatch.new_agent_job.__code__,
            lambda loc: "Implement" in loc["kwargs"]["prompt"],
        ) as held:
            call.start()
            assert held.paused.wait(30.0)
            assert wait_until(lambda: len(daemon.run_commands) == sent + 1, 10.0)
        call.join(30.0)
        assert not call.is_alive()
        assert wait_until(lambda: len(daemon.run_commands) == sent + 2, 10.0), out
        assert _granted(daemon)[sent:] == pytest.approx([10.0, 30.0])
    finally:
        _settle(parent, daemon, call)


def test_child_whose_reservations_exhaust_the_caller_gets_the_error(
    tmp_path: Path,
    daemon: HoldingDaemon,
) -> None:
    """An explicit child budget as large as the remainder leaves the next child nothing."""
    parent = _parent(1.0)
    run_agent = make_run_agent_tool(str(tmp_path), parent)
    try:
        run_agent("greedy", DEFAULT_AGENT_PATH, max_budget="1", wait="false", timeout="60")
        out = run_agent("starved", DEFAULT_AGENT_PATH, wait="false", timeout="60")
        assert out.startswith("Error: the sorcar agent task could not run: "), out
        assert "reserve-parent has no remaining budget" in out, out
        assert "$1.0000 of its remainder is reserved" in out, out
        assert len(daemon.run_commands) == 1
        assert len(live_agent_jobs(parent)) == 1
    finally:
        _settle(parent, daemon)
