# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A prompt job whose daemon connection fails while its task runs keeps its scratch directory.

A prompt job's task runs on the daemon in the run's scratch directory.
When the connection to the daemon fails after the ``run`` was sent, the
task MAY still be running there, exactly as when the daemon never
confirms a stop.  ``_run_prompt_job`` raised the keep-the-directory
``TimeoutError`` only for the unconfirmed stop; a connection lost while
the call waited, or while cron stopped the job (a prompt job has no
time limit: its host stopping is what ends a run early), came back as
an ordinary error and ``_execute_job`` deleted the directory under the
task.  Real dispatches against local-WSS daemon stand-ins; nothing is
mocked.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import pytest
import yaml
from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosed

from kiss.agents.sorcar import cron_agent
from kiss.agents.sorcar.cron_agent import cron_job, load_jobs, tick
from kiss.tests.agents.sorcar.test_dispatch_stop_cascade import _RecordingDaemon
from kiss.tests.conftest import wait_for
from kiss.tests.persistence_helpers import use_home


class _DropOnStopDaemon(_RecordingDaemon):
    """Runs the task silently; closes the connection when the client sends ``stop``."""

    def __init__(self) -> None:
        super().__init__("silent")

    async def _handle(self, ws: ServerConnection) -> None:
        """Serve one client: report the task running, never confirm a stop."""
        try:
            run_cmd = json.loads(await ws.recv())
            self.run_cmd = run_cmd
            await ws.send(json.dumps(
                {"type": "status", "running": True, "tabId": run_cmd.get("tabId", "")}
            ))
            async for message in ws:
                command = json.loads(message)
                self.commands.append(command)
                if command.get("type") == "stop":
                    return  # Returning from the handler closes the connection.
        except ConnectionClosed:
            return


def _run_job(
    daemon: _RecordingDaemon, monkeypatch: pytest.MonkeyPatch, name: str, prompt: str,
    in_chat: bool = False,
) -> dict:
    """Create the prompt job *name*, run it once against *daemon*; return its record."""
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", None)
    try:
        created = yaml.safe_load(cron_job(
            "create", name=name, prompt=prompt, schedule="every 1d", in_chat=in_chat,
        ))["created"]
        jobs = load_jobs()
        for job in jobs:
            if job["id"] == created["id"]:
                job["next_run_at"] = 1.0
        cron_agent.save_jobs(jobs)
        assert tick(2.0) == 1
    finally:
        daemon.close()
    assert daemon.run_cmd is not None, "the run never reached the daemon"
    (stored,) = load_jobs()
    return stored


def _kept_run_dirs(home: Path) -> list[Path]:
    """Return the run scratch directories left under ``$KISS_HOME/cron/runs``."""
    runs = home / "cron" / "runs"
    return [p for p in runs.iterdir() if p.is_dir()] if runs.is_dir() else []


def test_connection_lost_while_the_task_runs_keeps_the_scratch_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_home(monkeypatch, tmp_path)
    stored = _run_job(_RecordingDaemon(mode="drop"), monkeypatch, name="dropped", prompt="say hi")

    (kept,) = _kept_run_dirs(tmp_path)
    assert stored["last_status"] == "error"
    summary = stored["last_summary"]
    assert f"may still be running in {kept} (its scratch directory {kept} is kept)" in summary
    assert "the connection to the daemon failed while the" in summary
    assert "MAY STILL BE RUNNING" in summary


def test_in_chat_job_connection_lost_while_the_task_runs_says_it_may_still_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ``in_chat`` job's lost connection is recorded as a task that may still be running."""
    use_home(monkeypatch, tmp_path)
    stored = _run_job(
        _RecordingDaemon(mode="drop"), monkeypatch, name="dropped-chat", prompt="say hi",
        in_chat=True,
    )

    assert stored["last_status"] == "error"
    summary = stored["last_summary"]
    chat_dir = tmp_path / "cron" / "chats" / stored["id"]
    assert summary.startswith("in-chat job lost its connection to the daemon")
    assert f"MAY STILL BE RUNNING (and spending) in {chat_dir}" in summary
    assert summary.endswith("The sorcar daemon closed the connection before the task finished")


def test_connection_lost_while_cron_stops_the_interrupted_task_keeps_the_scratch_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scheduler's host stops while a prompt job runs, and the stop loses the daemon.

    The daemon closes the connection on the stop instead of confirming
    it: the task may still be running, so the scratch directory is kept.
    """
    use_home(monkeypatch, tmp_path)
    # Closes the daemon last, also when the scheduler's stop raises.
    with contextlib.ExitStack() as cleanup:
        daemon = _DropOnStopDaemon()
        cleanup.callback(daemon.close)
        monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
        monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", None)
        created = yaml.safe_load(cron_job(
            "create", name="slow", prompt="think hard", schedule="every 1d",
        ))["created"]
        stop_event = cron_agent.start_scheduler_thread(interval=3600)
        cleanup.callback(cron_agent.stop_scheduler_thread, stop_event)
        assert cron_agent.apply_job_action("run_now", created["id"]) == ""
        assert wait_for(lambda: daemon.run_cmd is not None), "the run never reached the daemon"

    assert [c for c in daemon.commands if c.get("type") == "stop"], "cron never stopped the task"
    (kept,) = _kept_run_dirs(tmp_path)
    (stored,) = load_jobs()
    assert stored["last_status"] == "error"
    summary = stored["last_summary"]
    assert summary.startswith("prompt job was interrupted; the stop was not confirmed")
    assert f"scratch directory {kept} is kept" in summary
    assert "MAY STILL BE RUNNING" in summary
