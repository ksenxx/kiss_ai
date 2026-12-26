# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-12 (sorcar-core): a Stop inside a job's launch cannot orphan the job.

A task's Stop is a ``KeyboardInterrupt`` injected into the agent
thread between two bytecodes.  The launch used to start the
job thread and only then insert the job into the registry, so a Stop
landing in between left a running sub-task that ``kill_jobs_of`` could
not find: it outlived its caller and kept its tab open.

Registering first closed that window but not the one inside
``Thread.start()`` itself: the native thread exists before the parent
observes ``is_alive()``, so a Stop landing there leaves a registered
job whose thread looks unstarted yet runs later.  ``kill_jobs_of``
used to cancel only the observably alive threads, so that job was
forgotten uncancelled and dispatched a sub-task nobody could kill.

Both tests reproduce their race on a REAL dispatch to a local daemon
stand-in: a trace function raises ``KeyboardInterrupt`` at the exact
line boundary where the injected Stop lands.
"""
from __future__ import annotations

import contextlib
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

from kiss.agents.sorcar import agent_dispatch, cron_agent
from kiss.agents.sorcar.agent_dispatch import DEFAULT_AGENT_PATH, AgentJob
from kiss.core import user_context
from kiss.tests.agents.sorcar.test_dispatch_timeout import _StopConfirmingDaemon


def _start_job(kwargs: dict[str, Any], owner: object) -> agent_dispatch.AgentJob:
    """Build a job and launch it, as every caller does (``_run_agent``, ``run_agents_parallel``)."""
    job = agent_dispatch.new_agent_job("sorcar", kwargs, owner)
    agent_dispatch.launch_agent_job(job)
    return job


def _right_after_thread_start(frame: FrameType, event: str, owner: object) -> Any:
    """The thread of *owner*'s job when *frame* is at the first line where it is alive.

    Every line of the launch counts (:func:`_start_job` and all of
    ``agent_dispatch``), so a launch that registered the job only after
    starting its thread is interrupted between the two steps.
    """
    job = frame.f_locals.get("job")
    if event == "line" and isinstance(job, AgentJob) and job.owner is owner:
        thread = getattr(job, "thread", None)  # None while the job is being built
        if thread is not None and thread.is_alive():
            return thread
    return None


def _inside_thread_start(frame: FrameType, event: str, owner: object) -> Any:
    """The job thread when *frame* is the ``_started.wait()`` its ``Thread.start()`` enters.

    The native thread has been created but has not yet reported itself
    started, so the caller sees ``is_alive()`` false although the
    thread will run.  Only the traced caller's own starts are seen.
    """
    if event != "call" or frame.f_code is not threading.Event.wait.__code__:
        return None
    caller = frame.f_back
    if caller is None or caller.f_code is not user_context._thread_start.__code__:
        return None
    thread = caller.f_locals["self"]
    if thread._started is frame.f_locals["self"] and thread.name.startswith("agent-job-"):
        return thread
    return None


class _StopTracer:
    """Trace function: raise KeyboardInterrupt once, where *target* finds the job thread.

    The thread found is kept in :attr:`thread`, so the test checks the
    one job this launch started rather than every job of the process.
    """

    def __init__(self, target: Callable[[FrameType, str, object], Any], owner: object) -> None:
        self.target = target
        self.owner = owner
        self.thread: threading.Thread | None = None

    def __call__(self, frame: FrameType, event: str, arg: Any) -> Any:
        if self.thread is not None:
            return None
        thread = self.target(frame, event, self.owner)
        if thread is not None:
            self.thread = thread
            sys.settrace(None)
            raise KeyboardInterrupt
        traced = frame.f_globals is vars(agent_dispatch) or frame.f_code is _start_job.__code__
        return self if traced else None


@contextlib.contextmanager
def _interrupted_launch(
    target: Callable[[FrameType, str, object], Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[_StopConfirmingDaemon, object, threading.Thread]]:
    """Run :func:`_start_job` on a worker interrupted where *target* fires.

    Yields (daemon, owner, job thread).  The worker must have been
    interrupted (not returned) for the race to count as exercised.  On
    every exit, a failed setup included, the owner's jobs are killed,
    the job thread joined and the daemon closed.
    """
    daemon = _StopConfirmingDaemon()
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", None)
    owner = object()
    tracer = _StopTracer(target, owner)
    kwargs = {
        "name": "sorcar",
        "prompt": "never finishes",
        "sea_path": DEFAULT_AGENT_PATH,
        "work_dir": str(tmp_path),
        "model_name": "",
        "budget": None,
        "timeout": 30.0,
        "alias": "",
    }
    outcome: list[str] = []

    def call() -> None:
        sys.settrace(tracer)
        try:
            _start_job(kwargs, owner)
            outcome.append("returned")
        except KeyboardInterrupt:
            outcome.append("interrupted")
        finally:
            sys.settrace(None)

    try:
        worker = threading.Thread(target=call, name="stopped-caller", daemon=True)
        worker.start()
        worker.join(30)
        assert not worker.is_alive()
        assert outcome == ["interrupted"], outcome
        assert tracer.thread is not None
        yield daemon, owner, tracer.thread
    finally:
        agent_dispatch.kill_jobs_of(owner)
        thread: Any = tracer.thread  # ``_started`` is CPython's private start event
        if thread is not None and thread._started.wait(30):
            thread.join(30)
        daemon.close()


def test_stop_landing_right_after_thread_start_cannot_orphan_the_sub_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _interrupted_launch(_right_after_thread_start, tmp_path, monkeypatch) as (
        _daemon,
        owner,
        thread,
    ):
        registered = agent_dispatch.agent_jobs_of(owner)
        assert [job.thread for job in registered.values()] == [thread], (
            f"{thread.name} runs a sub-task its owner cannot kill (unregistered)"
        )
        # The owner's run ending stops it, as for every registered job.
        killed = agent_dispatch.kill_jobs_of(owner)
        assert killed == list(registered)
        thread.join(30)
        assert not thread.is_alive()
        assert agent_dispatch.agent_jobs_of(owner) == {}


def test_stop_landing_inside_thread_start_cannot_orphan_the_sub_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _interrupted_launch(_inside_thread_start, tmp_path, monkeypatch) as (
        daemon,
        owner,
        thread,
    ):
        registered = agent_dispatch.agent_jobs_of(owner)
        assert len(registered) == 1
        (job,) = registered.values()
        assert job.thread is thread
        # The owner's run ends right away: the job is cancelled although
        # its thread is not (yet) observably alive ...
        killed = agent_dispatch.kill_jobs_of(owner)
        assert killed == [job.job_id]
        assert job.cancel.is_set()
        assert agent_dispatch.agent_jobs_of(owner) == {}
        # ... and when the thread does run it dispatches nothing: the
        # daemon never receives a run and the job records the stop.
        assert job.running.wait(30), "the job thread never ran"
        if job.thread.is_alive():
            job.thread.join(30)
        assert not job.thread.is_alive()
        assert job.finished
        if "stopped before it started" in job.result:
            assert getattr(daemon, "run_cmd", None) is None, daemon.run_cmd
            assert daemon.commands == []
        else:
            # Under load the thread can reach its dispatch before
            # kill_jobs_of runs; the stop then lands mid-flight, which is
            # the same guarantee (cancelled, never orphaned).
            assert "stopped before it finished" in job.result, job.result
