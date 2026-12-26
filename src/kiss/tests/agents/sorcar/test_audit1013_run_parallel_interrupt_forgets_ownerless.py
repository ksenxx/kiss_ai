# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-13 (R4): an interrupted ``run_agents_parallel`` drops its owner-less jobs.

``_run_agent`` forgets a job without an owner when the call is
interrupted (no run end ever collects it); ``run_agents_parallel``
cancelled its jobs on an interrupt but left owner-less ones in the
daemon-wide registry for good.  Both now behave the same.

The interrupt is injected with a trace function the moment the call
reaches ``join_agent_job``, i.e. once every child is started and
registered; the daemon stand-in confirms the cancellation's stop.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

from kiss.agents.sorcar import agent_dispatch, cron_agent
from kiss.tests.agents.sorcar.test_dispatch_timeout import _StopConfirmingDaemon


class _StopAtTheJoin:
    """Trace function: raise KeyboardInterrupt on entering ``join_agent_job``.

    :attr:`jobs` keeps the jobs the interrupted call had started by then,
    read from its ``started`` list: the test checks and cleans up these
    and no job of another caller.
    """

    def __init__(self) -> None:
        self.jobs: list[agent_dispatch.AgentJob] = []

    def __call__(self, frame: FrameType, event: str, arg: Any) -> Any:
        if frame.f_code is agent_dispatch.join_agent_job.__code__:
            sys.settrace(None)
            assert frame.f_back is not None
            self.jobs = list(frame.f_back.f_locals["started"])
            raise KeyboardInterrupt
        return self


def test_interrupted_parallel_call_forgets_its_ownerless_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    daemon = _StopConfirmingDaemon()
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", None)
    stop = _StopAtTheJoin()
    outcome: list[str] = []

    def call() -> None:
        sys.settrace(stop)
        try:
            agent_dispatch.run_agents_parallel(
                str(tmp_path), ["never finishes", "never finishes either"], timeout="30",
            )
            outcome.append("returned")
        except KeyboardInterrupt:
            outcome.append("interrupted")
        finally:
            sys.settrace(None)

    try:
        worker = threading.Thread(target=call, name="stopped-caller")
        worker.start()
        worker.join(30)
        assert not worker.is_alive()
        assert outcome == ["interrupted"], outcome
        assert len(stop.jobs) == 2, stop.jobs
        registered = agent_dispatch.agent_jobs_of(None)
        leaked = [job.job_id for job in stop.jobs if registered.get(job.job_id) is job]
        assert leaked == [], "owner-less jobs stayed registered after the interrupt"
        # The children were cancelled: their threads end once the daemon confirms the stop.
        for job in stop.jobs:
            job.thread.join(30)
            assert not job.thread.is_alive()
    finally:
        for job in stop.jobs:
            job.cancel.set()
            agent_dispatch.forget_agent_job(job)
            thread = getattr(job, "thread", None)
            if thread is not None and thread.ident is not None:
                thread.join(30)
        daemon.close()
