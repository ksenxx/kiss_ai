# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A settling ``run_agent`` job is counted once in a sibling's budget share.

Audit 2026-10-30 (S6), RACE: a job's spend reached its caller's ledger
(``_attribute_dispatch_usage``) before its result was recorded, and its
budget reservation lapsed only with the result.  A job of another call
resolving its inherited share in between saw the settling job both as
a reservation and as spend: with a $10 caller, a $5 job that spent
$4.90 left the next job $0.05 instead of half of the $5.10 left.

The test pauses the settling job's thread right after its dispatch
returned (at its call of ``format_dispatch_result``, the step that
precedes the result write) and dispatches the next job meanwhile.  Real
job threads, a real local-WSS daemon stand-in and a real caller ledger;
nothing is mocked.

2026-11-10: the spend landed and the reservation lapsed in one hold of
the job registry's lock, and landing the spend flushes the caller's
queued events.  With the event writer blocked, one settling job kept
the registry from every ``finish()``, ``agent_job`` call and job
completion of the daemon.  The spend now lands outside that lock,
between two short holds that mark the job as settling and lapse its
reservation; the second and the last test hold a settling job's thread
in between and check that the registry answers and that a share
resolved meanwhile waits for the spend, so the job is still counted once.

The landed spend has a second reader, which the third test checks: a
read-only review dispatched without a budget holds an eighth of what is
on the caller's ledger and $10 at least (``fanout_guard.review_budget``),
an ended sub-agent's spend included.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import agent_dispatch, cron_agent, persistence, sorcar_agent
from kiss.agents.sorcar.agent_dispatch import (
    DEFAULT_AGENT_PATH,
    live_agent_jobs,
    make_run_agent_tool,
)
from kiss.agents.sorcar.daemon_client import TaskResult
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.tests.agents.third_party_agents.muse_test_utils import wait_until
from kiss.tests.agents.third_party_agents.recording_daemon import RecordingDaemon
from kiss.tests.persistence_helpers import close_db
from kiss.tests.server.pause import Pause, Pauses, any_call, on_thread


@pytest.fixture()
def daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[RecordingDaemon]:
    """A daemon stand-in whose every sub-task reports a $4.90 spend."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(tmp_path / "no-daemon.json"))
    stand_in = RecordingDaemon(cost=4.9)
    monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", str(stand_in.endpoint_file))
    try:
        yield stand_in
    finally:
        stand_in.close()


def _waits_on(
    condition: threading.Condition, called: threading.Event, frame_locals: dict[str, Any]
) -> bool:
    """Note a wait on *condition* and let it go on: a :class:`Pause` *matching*, via ``partial``."""
    if frame_locals.get("self") is condition:
        called.set()
    return False


def _catching(errors: list[BaseException], target: Callable[..., object], *args: Any) -> None:
    """Thread target: call ``target(*args)``, keeping what it raised for the test to re-raise."""
    try:
        target(*args)
    except BaseException as e:
        errors.append(e)


def _end_jobs(parent: SorcarAgent) -> None:
    """Join every live job of *parent*, and kill whatever is left even when a join fails."""
    try:
        for job in live_agent_jobs(parent):
            assert agent_dispatch.join_agent_job(job, 30.0), job.job_id
    finally:
        agent_dispatch.kill_jobs_of(parent)


def _parent() -> SorcarAgent:
    """A caller with a $10 budget and nothing spent."""
    parent = SorcarAgent("settle-parent")
    parent.max_budget = 10.0
    parent.budget_used = 0.0
    parent._current_executor = None
    return parent


def test_a_settling_job_is_counted_once_in_the_next_share(
    tmp_path: Path, daemon: RecordingDaemon,
) -> None:
    parent = _parent()
    run_agent = make_run_agent_tool(str(tmp_path), parent)
    try:
        # ``_finish_agent_job`` records a job's result right after
        # ``format_dispatch_result`` returns: a thread held at that call has
        # settled its spend but not yet recorded its result.
        with Pause(agent_dispatch.format_dispatch_result.__code__, any_call) as pause:
            first = run_agent(
                "first", DEFAULT_AGENT_PATH, max_budget="5", wait="false", timeout="60"
            )
            assert pause.paused.wait(30), first
            (settling,) = live_agent_jobs(parent)
            assert not settling.finished
            assert parent._live_budget_used() == pytest.approx(4.9)
            run_agent("second", DEFAULT_AGENT_PATH, wait="false", timeout="60")
            assert wait_until(lambda: len(daemon.run_commands) == 2, 30.0), daemon.run_commands
            # The first job holds nothing any more: its $4.90 is on the ledger,
            # so the second gets half of the $5.10 left.
            assert float(daemon.run_commands[1]["maxBudget"]) == pytest.approx(2.55)
        assert not pause.expired
    finally:
        _end_jobs(parent)


def test_a_share_resolved_during_a_settle_waits_for_the_spend(
    tmp_path: Path, daemon: RecordingDaemon,
) -> None:
    """A job of another call is not given its share while the first job's spend is landing.

    The first job's thread is held at its ledger bank: the job is marked
    settling, its $5 is still reserved and its $4.90 is not on the ledger.
    A share resolved now would count the $5, and one resolved right after
    the bank both.  The second call's job waits instead, with the registry
    free, and gets half of the $5.10 left once the first has settled.
    """
    parent = _parent()
    run_agent = make_run_agent_tool(str(tmp_path), parent)
    second = threading.Thread(
        target=run_agent, args=("second", DEFAULT_AGENT_PATH),
        kwargs={"wait": "false", "timeout": "60"}, name="second-call", daemon=True,
    )
    share_waits = threading.Event()
    held = Pause(sorcar_agent._attribute_sub_usage.__code__, any_call)
    waiting = Pause(
        threading.Condition.wait.__code__,
        partial(_waits_on, agent_dispatch._JOB_SETTLED, share_waits),
    )
    try:
        with Pauses(held, waiting):
            run_agent("first", DEFAULT_AGENT_PATH, max_budget="5", wait="false", timeout="60")
            assert held.paused.wait(30), "the first job never banked its spend"
            (settling,) = live_agent_jobs(parent)
            assert settling.settling and settling.budget == pytest.approx(5.0)
            second.start()
            assert share_waits.wait(30), "the second job's share did not wait for the settle"
            assert len(daemon.run_commands) == 1, daemon.run_commands
        assert not held.expired
        assert wait_until(lambda: len(daemon.run_commands) == 2, 30.0), daemon.run_commands
        assert float(daemon.run_commands[1]["maxBudget"]) == pytest.approx(2.55)
        assert not settling.settling and settling.budget is None
    finally:
        try:
            if second.ident is not None:  # started
                second.join(60)
                assert not second.is_alive(), "the second call did not return"
        finally:
            _end_jobs(parent)


def test_a_review_holds_an_eighth_of_what_its_caller_and_ended_sub_agents_spent(
    tmp_path: Path, daemon: RecordingDaemon,
) -> None:
    """A review's budget follows the spend on the caller's ledger, an ended sub-agent's included.

    The caller has $1,000 and has spent $76 itself.  An eighth of that
    is under $10, so its first review holds $10, not half of the $924
    left.  The review's own $4.90 is spend like any other, and so is
    the $4.90 of the sub-agent that runs next: with $85.80 on the
    ledger the second review holds an eighth of it.
    """
    parent = _parent()
    parent.max_budget = 1000.0
    parent.budget_used = 76.0
    run_agent = make_run_agent_tool(str(tmp_path), parent)

    def review() -> None:
        out = run_agent(
            "Verify the listed changes", DEFAULT_AGENT_PATH, tool_profile="review", timeout="60",
        )
        assert "success: true" in out, out

    try:
        review()
        assert parent._live_budget_used() == pytest.approx(80.9)
        run_agent("first", DEFAULT_AGENT_PATH, timeout="60")
        assert parent._live_budget_used() == pytest.approx(85.8)
        review()
        budgets = [float(command["maxBudget"]) for command in daemon.run_commands]
        assert budgets == pytest.approx([10.0, 459.55, 10.725])
    finally:
        _end_jobs(parent)


@pytest.fixture()
def history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point persistence at a fresh database under *tmp_path*."""
    monkeypatch.setattr(persistence, "_KISS_DIR", tmp_path)
    monkeypatch.setattr(persistence, "_DB_PATH", tmp_path / "history.db")
    close_db()
    yield
    close_db()


def test_a_settling_job_frees_the_registry_while_its_charge_flushes(history: None) -> None:
    """The registry answers while a finished sub-task's charge waits for the database.

    The caller has a persisted row, so the charge flushes its queued
    events first.  The settling thread is held at that flush: another
    thread still lists the caller's jobs, and the job's $5 stays reserved
    until its $4.90 is on the ledger.
    """
    parent = _parent()
    task_id, _chat = persistence._add_task("caller of the settling job")
    job = agent_dispatch.new_agent_job("sorcar", {"timeout": 60.0, "budget": 5.0}, parent)
    result = TaskResult(text="done", success=True, cost=4.9, tokens=7, steps=1)
    errors: list[BaseException] = []
    fold = threading.Thread(
        target=_catching,
        args=(errors, agent_dispatch._attribute_dispatch_usage, parent, result, None, task_id, job),
        name="settling-fold", daemon=True,
    )
    listing = threading.Thread(
        target=_catching, args=(errors, agent_dispatch.agent_jobs_of, parent),
        name="registry-reader", daemon=True,
    )
    flushing = persistence._flush_chat_events.__code__
    try:
        with Pause(flushing, partial(on_thread, fold)) as held:
            fold.start()
            assert held.paused.wait(30), "the charge never flushed the caller's events"
            listing.start()
            listing.join(5)
            assert not listing.is_alive(), "the job registry is locked while the charge flushes"
            assert job.settling and job.budget == pytest.approx(5.0)
    finally:
        # Both threads end before the ``history`` fixture closes their database.
        for thread in (fold, listing):
            if thread.ident is not None:
                thread.join(30)
    assert not fold.is_alive() and not listing.is_alive(), "a worker did not finish"
    if errors:
        raise errors[0]
    assert parent._live_budget_used() == pytest.approx(4.9)
    assert not job.settling and job.budget is None
