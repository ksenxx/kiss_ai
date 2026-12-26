# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the cron scheduler race and leak fixes.

- ``run_now`` registers its run in ``cron_agent._running`` like a tick
  does, so a tick skips the job meanwhile and a second ``run_now`` is
  refused instead of overlapping the run.
- ``stop_scheduler_thread`` joins the scheduler thread before it
  forgets the daemon endpoint, so a tick in flight finishes with the
  endpoint still recorded.
- A command job whose timed-out tree left a double-detached straggler
  holding the output pipes is still reaped (no zombie shell, no
  ``ResourceWarning``) once the bounded drain gives up.

Not covered: the ``finally`` that forgets a detached prompt job after
``kill_agent_job`` is only reached when the kill itself is interrupted
(a Stop landing during its bounded join), which needs an interrupt
injected into the thread — a test double — to reproduce.
"""

from __future__ import annotations

import os
import shlex
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any

import pytest
import yaml

from kiss.agents.sorcar import cron_agent
from kiss.agents.sorcar.cron_agent import cron_job, load_jobs, save_jobs
from kiss.tests.persistence_helpers import use_home


@pytest.fixture(autouse=True)
def _isolated_kiss_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    use_home(monkeypatch, tmp_path)
    monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", None)
    with cron_agent._running_lock:
        cron_agent._running.clear()
    return tmp_path


def _wait_for(path: Path, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert path.exists(), f"{path.name} never appeared"


def _gated_command(tmp_path: Path) -> tuple[str, Path, Path, Path]:
    """Return a job command whose first run waits for a release file, and its paths.

    Every run appends to ``runs.log``.  Only the run that creates the
    ``claim`` directory (``mkdir`` is atomic) touches ``started`` and
    waits, for at most 30 s, for ``release``: a duplicate run wrongly
    admitted while the first one waits records itself and exits, so it
    can never hold the test's controller away from its release.

    Returns:
        ``(command, started, release, runs)``.
    """
    started, release, runs = tmp_path / "started", tmp_path / "release", tmp_path / "runs.log"
    claim = shlex.quote(str(tmp_path / "claim"))
    command = (
        f"echo run >> {shlex.quote(str(runs))}; "
        f"if mkdir {claim} 2>/dev/null; then touch {shlex.quote(str(started))}; i=0; "
        f"while [ ! -f {shlex.quote(str(release))} ] && [ $i -lt 600 ]; "
        f"do sleep 0.05; i=$((i+1)); done; fi; echo done"
    )
    return command, started, release, runs


def test_run_now_is_registered_and_refused_while_running(tmp_path: Path) -> None:
    """A run_now run blocks a tick and a second run_now of the same job."""
    command, started, release, runs = _gated_command(tmp_path)
    created = yaml.safe_load(
        cron_job(
            "create",
            name="slow",
            command=command,
            schedule="every 1h",
            deliver="local",
            timeout="60",
        )
    )
    job_id = created["created"]["id"]
    # Make the job due so a tick during the run would launch it again.
    jobs = load_jobs()
    jobs[0]["next_run_at"] = time.time() - 1
    save_jobs(jobs)

    results: list[str] = []
    runner = threading.Thread(target=lambda: results.append(cron_job("run_now", job_id=job_id)))
    runner.start()
    try:
        _wait_for(started)
        assert job_id in cron_agent.running_job_ids()
        refused = yaml.safe_load(cron_job("run_now", job_id=job_id))
        assert refused == {"error": f"job {job_id!r} is already running"}
        assert cron_agent.tick(wait=True) == 0
        assert runs.read_text().count("run") == 1
    finally:
        release.touch()
        runner.join(timeout=20)
    assert not runner.is_alive()
    assert yaml.safe_load(results[0])["ran"]["last_status"] == "ok"
    # The entry is gone, so the job can run again.
    assert job_id not in cron_agent.running_job_ids()
    assert cron_agent.tick(wait=True) == 1
    assert runs.read_text().count("run") == 2


def test_run_now_forgets_its_registration_when_the_run_fails(tmp_path: Path) -> None:
    """A run that fails before it runs anything is recorded and unregistered.

    The job is not stuck as running, and the next ``run_now`` runs it.
    """
    created = yaml.safe_load(
        cron_job(
            "create",
            name="x",
            command="echo hi",
            schedule="every 1h",
            deliver="local",
        )
    )
    job_id = created["created"]["id"]
    # A file where the runs directory belongs makes _execute_job fail
    # before it runs anything.
    cron_agent._runs_dir().write_text("")
    assert yaml.safe_load(cron_job("run_now", job_id=job_id))["ran"]["last_status"] == "error"
    assert load_jobs()[0]["last_summary"].startswith("FileExistsError:")
    assert job_id not in cron_agent.running_job_ids()
    cron_agent._runs_dir().unlink()
    assert yaml.safe_load(cron_job("run_now", job_id=job_id))["ran"]["last_status"] == "ok"
    assert load_jobs()[0]["last_summary"] == "hi"


def test_run_now_stopped_between_registration_and_run_is_unregistered(tmp_path: Path) -> None:
    """A stop landing after the ``_running`` store but before the run leaves no stale entry.

    The server's stop watchdog injects ``KeyboardInterrupt`` at an
    arbitrary bytecode; this test delivers one at exactly the first
    line of ``cron_job`` that runs once this thread is registered,
    through ``sys.settrace`` (which only traces this thread), then
    checks the job is not stuck as "already running" for the next
    ``run_now``.
    """
    created = yaml.safe_load(
        cron_job("create", name="x", command="echo hi", schedule="every 1h", deliver="local")
    )
    job_id = created["created"]["id"]
    me = threading.current_thread()

    def interrupt_after_registration(frame: Any, event: str, _arg: Any) -> Any:
        if frame.f_code is not cron_job.__code__:
            return None  # no line events inside the locked registration call
        # The first line event in ``cron_job``'s own frame once this
        # thread is registered: the ``locked_call`` of ``_claim_run``
        # has returned, so ``_running_lock`` is released again.
        if event == "line" and cron_agent._running.get(job_id) is me:
            raise KeyboardInterrupt
        return interrupt_after_registration

    previous = sys.gettrace()
    sys.settrace(interrupt_after_registration)
    try:
        with pytest.raises(KeyboardInterrupt):
            cron_job("run_now", job_id=job_id)
    finally:
        sys.settrace(previous)
    assert job_id not in cron_agent.running_job_ids()
    assert yaml.safe_load(cron_job("run_now", job_id=job_id))["ran"]["last_status"] == "ok"


def test_run_now_from_a_dispatched_cron_session_registers_canonically(tmp_path: Path) -> None:
    """A run_now through the SEA's module copy is visible to the canonical tick.

    A ``run_agent(agent="cron")`` session gets its ``cron_job`` tool from a
    synthetic copy of the module (the way ``load_sea`` builds it), whose
    own ``_running`` dict the daemon's scheduler never reads; the copy
    must register in the canonical registry.
    """
    from kiss.agents.sorcar.sea_commands import load_sea

    loaded_cron_job = load_sea(Path(cron_agent.__file__)).tools([])[0]
    assert loaded_cron_job is not cron_job
    command, started, release, runs = _gated_command(tmp_path)
    created = yaml.safe_load(
        loaded_cron_job(
            "create", name="slow", command=command, schedule="every 1h", timeout="60",
        )
    )
    job_id = created["created"]["id"]
    jobs = load_jobs()
    jobs[0]["next_run_at"] = time.time() - 1
    save_jobs(jobs)
    runner = threading.Thread(target=loaded_cron_job, args=("run_now",), kwargs={"job_id": job_id})
    runner.start()
    try:
        _wait_for(started)
        assert job_id in cron_agent.running_job_ids()
        assert "already running" in cron_job("run_now", job_id=job_id)
        assert cron_agent.tick(wait=True) == 0
        assert runs.read_text().count("run") == 1
    finally:
        release.touch()
        runner.join(timeout=20)
    assert not runner.is_alive()
    assert job_id not in cron_agent.running_job_ids()


def test_malformed_stored_timeout_is_recorded_not_raised(tmp_path: Path) -> None:
    """A hand-edited store with a non-numeric timeout records the error and cleans up."""
    created = yaml.safe_load(
        cron_job(
            "create",
            name="x",
            command="echo hi",
            schedule="every 1h",
            deliver="local",
        )
    )
    jobs = load_jobs()
    jobs[0]["timeout"] = "1h"
    save_jobs(jobs)
    cron_agent._execute_job(load_jobs()[0])
    stored = load_jobs()[0]
    assert stored["id"] == created["created"]["id"]
    assert stored["last_status"] == "error"
    assert stored["last_summary"] == "ValueError: timeout '1h' is not a number"
    assert not list(cron_agent._runs_dir().iterdir())


def test_stop_scheduler_thread_joins_the_loop_before_forgetting_the_endpoint(
    tmp_path: Path,
) -> None:
    """After stop returns the scheduler thread has exited and the endpoint is cleared."""
    endpoint = tmp_path / "sorcar-local.json"
    for _ in range(10):
        stop = cron_agent.start_scheduler_thread(interval=0.01, endpoint_file=str(endpoint))
        try:
            assert stop.thread.name == "kiss-cron-scheduler"
            assert cron_agent._daemon_endpoint_file == str(endpoint)
        finally:
            cron_agent.stop_scheduler_thread(stop)
        assert not stop.thread.is_alive()
        assert cron_agent._daemon_endpoint_file is None


def _is_zombie(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as f:
            fields = f.read().rpartition(")")[2].split()
    except OSError:
        return False  # gone (reaped)
    return bool(fields) and fields[0] == "Z"


def test_timed_out_command_with_pipe_holding_straggler_is_reaped(tmp_path: Path) -> None:
    """A straggler that keeps the pipes open does not leave the shell unreaped.

    The command double-detaches a child (``( setsid sh -c ... & )``: the
    subshell exits at once, so the child re-parents away from the tree
    before the kill's ``/proc`` walk and escapes it, as documented for
    :func:`cron_agent._kill_command_tree`) that inherits the job's
    stdout/stderr pipes.  The bounded drain after the kill then times
    out; the runner must close its pipe ends and reap the killed shell
    instead of leaving it a zombie with a ``ResourceWarning``.  The
    straggler ends itself once ``release`` appears (the ``finally``
    touches it however the test ends) or after 60 s.
    """
    if os.name == "nt" or not Path("/usr/bin/setsid").exists() or not os.path.isdir("/proc"):
        pytest.skip("POSIX setsid and /proc required")
    shell_pid_file = tmp_path / "shell.pid"
    ready = tmp_path / "straggler.ready"
    release = tmp_path / "release"
    inner = (
        f"touch {shlex.quote(str(ready))}; i=0; "
        f"while [ ! -f {shlex.quote(str(release))} ] && [ $i -lt 1200 ]; "
        f"do sleep 0.05; i=$((i+1)); done"
    )
    # shell.pid is complete before the straggler is forked, so before ``ready``.
    command = (
        f"echo $$ > {shlex.quote(str(shell_pid_file))}; "
        f"( setsid sh -c {shlex.quote(inner)} & ); sleep 300"
    )
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start = time.monotonic()
            # 2 s: room for the shell and setsid to start the straggler first.
            status, text = cron_agent._run_command_job(
                {"id": "t-straggler", "command": command},
                tmp_path,
                2.0,
            )
            elapsed = time.monotonic() - start
        assert status == "error"
        assert text == "command timed out after 2s"
        assert elapsed < 30
        _wait_for(ready)  # started within the 2 s, so it outlived the kill
        assert not _is_zombie(int(shell_pid_file.read_text().strip()))
        assert not [w for w in caught if issubclass(w.category, ResourceWarning)]
    finally:
        release.touch()
