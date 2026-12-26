# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-05 (scope D): a ``run_agent`` job is finished once its result is recorded.

``_finish_agent_job`` writes the job's ``result``, then sets its
``running`` event (its ``finally``), and only then does the thread
exit.  ``run_agent(wait="false")`` returns as soon as ``running`` is
set and ``agent_job`` used to decide "still running" by
``thread.is_alive()``, so a dispatch that failed before any tab existed
(no daemon reachable) was reported as "Started ... its tab is open",
and an immediate ``agent_job(id, "tail")`` could still say "is still
running" although the error was already on the job.  ``AgentJob.finished``
(the result is recorded) is now the one predicate.
"""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import agent_dispatch, cron_agent
from kiss.agents.sorcar.agent_dispatch import (
    DEFAULT_AGENT_PATH,
    make_agent_job_tool,
    make_run_agent_tool,
)
from kiss.core.locked import locked_call
from kiss.tests.agents.sorcar.test_dispatch_timeout import _detached_job, _StopConfirmingDaemon
from kiss.tests.server.pause import Pause


@pytest.fixture(autouse=True)
def _no_daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point the dispatch at a missing endpoint file and drop leftover jobs."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(tmp_path / "no-daemon.json"))
    monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", None)
    yield
    agent_dispatch.kill_jobs_of(None)


def test_wait_false_returns_the_error_when_the_dispatch_already_failed(tmp_path: Path) -> None:
    started = time.monotonic()
    out = make_run_agent_tool(str(tmp_path))("say hi", wait="false")
    assert time.monotonic() - started < 10
    assert out.startswith("Error: the sorcar agent task could not run: Cannot connect"), out
    assert "its tab is open" not in out
    # Nothing is left for ``agent_job``: the error was the answer.
    assert agent_dispatch.agent_jobs_of(None) == {}


def _job(tmp_path: Path, owner: object = None) -> agent_dispatch.AgentJob:
    """An unlaunched job of *owner* whose dispatch finds no daemon."""
    return agent_dispatch.new_agent_job(
        "sorcar",
        {
            "name": "sorcar", "prompt": "say hi", "sea_path": DEFAULT_AGENT_PATH,
            "work_dir": str(tmp_path), "model_name": "", "budget": None, "timeout": 5.0,
            "alias": "",
        },
        owner,
    )


def _job_thread_waking_waiters(frame_locals: dict[str, Any]) -> bool:
    """``Pause`` matcher: a job thread in ``running.set`` after the flag is published."""
    fn = frame_locals.get("fn")
    return getattr(fn, "__name__", "") == "notify_all" and (
        threading.current_thread().name.startswith("agent-job-")
    )


def test_a_recorded_result_is_never_reported_as_still_running(tmp_path: Path) -> None:
    job = _job(tmp_path)
    tool = make_agent_job_tool()
    # Hold the job's thread alive between publishing ``running`` and
    # waking its waiters: the result is recorded, the thread not done.
    with Pause(locked_call.__code__, _job_thread_waking_waiters) as hold:
        agent_dispatch.launch_agent_job(job)
        try:
            assert hold.paused.wait(10)
            assert job.running.wait(10) and job.thread.is_alive()
            assert job.finished
            assert job.result.startswith(
                "Error: the sorcar agent task could not run: Cannot connect"
            )
            assert tool(job.job_id, "tail") == job.result
        finally:
            hold.release()
            job.thread.join(10)
    assert tool(job.job_id, "kill") == job.result


def test_wait_false_keeps_its_notice_for_a_task_that_is_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    daemon = _StopConfirmingDaemon()
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    try:
        out = make_run_agent_tool(str(tmp_path))("never finishes", wait="false")
        assert out.startswith("Started the sorcar agent task as job agent-"), out
        assert "its tab is open" in out
        job = _detached_job(out)
        assert not job.finished
        tool = make_agent_job_tool()
        assert tool(job.job_id, "tail") == f"Job {job.job_id} (sorcar agent task) is still running."
        killed = tool(job.job_id, "kill")
        assert "was stopped before it finished" in killed, killed
        assert job.finished and tool(job.job_id, "tail") == killed
    finally:
        daemon.close()


class _Sets:
    """``Pause`` matcher that never holds: counts the ``set`` calls of *event*."""

    def __init__(self, event: threading.Event) -> None:
        self.event = event
        self.count = 0

    def __call__(self, frame_locals: dict[str, Any]) -> bool:
        self.count += frame_locals.get("self") is self.event
        return False


def test_a_dispatch_that_raises_signals_its_error_once() -> None:
    """Audit 2026-12-13 (S1-9): the failure set ``running`` itself, then the thread's end again."""
    job = agent_dispatch.new_agent_job("sorcar", {"timeout": 5.0}, None)  # no prompt: a TypeError
    sets = _Sets(job.running)
    with Pause(agent_dispatch._JobEvent.set.__code__, sets):
        agent_dispatch.launch_agent_job(job)
        job.thread.join(10)
    assert job.result.startswith("Error: the sorcar agent task could not run: "), job.result
    assert job.outcome == job.result and job.running.is_set()
    assert sets.count == 1


def test_a_job_id_in_use_is_drawn_again_and_a_stale_forget_drops_nothing(tmp_path: Path) -> None:
    """Audit 2026-12-13 (S1-8): a job id is 32 random bits for every task of the daemon.

    A job that drew a registered job's id took its place, which hid the first job from its
    owner's kill, budget and finish gate; the first job's cleanup then dropped the second.
    """
    one, other = object(), object()
    first, second, third = _job(tmp_path, one), _job(tmp_path, other), _job(tmp_path, other)
    try:
        agent_dispatch.launch_agent_job(first)
        assert first.running.wait(10)  # still registered: its result is not taken
        second.job_id = first.job_id  # the same draw, forced
        agent_dispatch.launch_agent_job(second)
        assert re.fullmatch(r"agent-[0-9a-f]{8}", second.job_id) and second.job_id != first.job_id
        assert second.thread.name == f"agent-job-{second.job_id}"
        assert agent_dispatch.agent_jobs_of(one) == {first.job_id: first}
        assert agent_dispatch.agent_jobs_of(other) == {second.job_id: second}
        # The first job's result is taken, a later job draws its id, and a
        # second cleanup of the first (an interrupted call's) comes late.
        agent_dispatch.forget_agent_job(first)
        third.job_id = first.job_id
        agent_dispatch.launch_agent_job(third)
        agent_dispatch.forget_agent_job(first)
        assert agent_dispatch.agent_jobs_of(one) == {}
        assert agent_dispatch.agent_jobs_of(other) == {second.job_id: second, first.job_id: third}
    finally:
        agent_dispatch.kill_jobs_of(one)
        agent_dispatch.kill_jobs_of(other)
        launched = [job.thread for job in (first, second, third) if job.thread.ident]
        for thread in launched:  # a never-launched job's thread cannot be joined
            thread.join(10)
    assert not any(thread.is_alive() for thread in launched)
