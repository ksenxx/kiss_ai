"""A cron prompt job whose prompt is a CHANNEL slash command must run.

Sweep 2026-10-26, slice ``sorcar-cron-sea``, finding F1: ``_run_prompt_job``
passed the run's scratch directory as an *explicit* ``work_dir`` option on
every prompt job.  A slash-command SEA deriving from ``ChannelSea`` locks
``work_dir`` to ``$KISS_HOME/channel_work``, so a scheduled ``/slack …`` /
``/gmail …`` / any ``/<channel> …`` prompt was refused on every run with
"the script locks work_dir=…".  The scratch directory is already the
dispatcher's default (``make_run_agent_tool(scratch_dir)``), so the option is
only needed when the job names its own ``work_dir``.

End-to-end against the real SEA registry (a ``ChannelSea`` registered through
``$KISS_HOME/SEAS.md``), the real dispatcher and the real ``daemon_client.run``,
which submits over a real local WSS connection to a daemon stand-in that
records the ``run`` command it is sent and ends the task (a real daemon would
need a paid model to end it).
"""

from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import cron_agent, daemon_client, sea_commands
from kiss.tests.agents.sorcar.conftest import reset_sea_registry
from kiss.tests.agents.sorcar.test_dispatch_stop_cascade import _RecordingDaemon
from kiss.tests.server.pause import Pause

CHANNEL_SEA = (
    "from kiss.agents.seas.base.base_sea import ChannelSea\n"
    "\n"
    "class MychanSea(ChannelSea):\n"
    "    def description(self) -> str:\n"
    "        return 'a channel'\n"
)


@pytest.fixture(autouse=True)
def _home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Isolate KISS_HOME and register a ``/mychan`` channel SEA through SEAS.md."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("KISS_HOME", str(home))
    monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", None)
    seas = tmp_path / "seas" / "mychan"
    seas.mkdir(parents=True)
    (seas / "mychan_sea.py").write_text(CHANNEL_SEA)
    (home / "SEAS.md").write_text(str(tmp_path / "seas") + "\n")
    reset_sea_registry()
    try:
        assert sea_commands.get_command("mychan") is not None
        yield home
    finally:
        reset_sea_registry()


@pytest.fixture
def daemon(monkeypatch: pytest.MonkeyPatch) -> Iterator[_RecordingDaemon]:
    """The daemon the jobs submit to: it records each ``run`` command and ends it with ``done``."""
    stand_in = _RecordingDaemon("finish")
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(stand_in.endpoint_file))
    try:
        yield stand_in
    finally:
        stand_in.close()


def _submitted(daemon: _RecordingDaemon) -> dict[str, Any]:
    """The last ``run`` command *daemon* was sent."""
    assert daemon.run_cmd is not None, "the job submitted no run to the daemon"
    return daemon.run_cmd


def _note_run(work_dirs: list[str], frame_locals: dict[str, Any]) -> bool:
    """Record the ``work_dir`` of one real ``daemon_client.run`` call and let it go on.

    A *matching* of :class:`Pause`, bound with ``partial``.
    """
    work_dirs.append(frame_locals["work_dir"])
    return False


def test_channel_slash_prompt_job_runs_in_the_channel_work_dir(
    tmp_path: Path, daemon: _RecordingDaemon, _home: Path,
) -> None:
    """A ``/mychan …`` prompt job runs the channel SEA in its locked work dir."""
    scratch = tmp_path / "run"
    scratch.mkdir()
    job = {"id": "abcd1234", "name": "chan", "prompt": "/mychan post the daily digest"}
    status, text = cron_agent._run_prompt_job(
        job, scratch, cron_agent._job_work_dir(job, scratch),
    )
    assert (status, text) == ("ok", "done")
    assert _submitted(daemon)["workDir"] == str(_home / "channel_work")
    # Cron overrides no classification setting: the SEA's own decides, as in the chat.
    assert _submitted(daemon)["classifyTasks"] is None


def test_plain_prompt_job_still_runs_in_the_scratch_dir(
    tmp_path: Path, daemon: _RecordingDaemon,
) -> None:
    """Without a job ``work_dir`` a plain prompt runs in the scratch directory (the default)."""
    scratch = tmp_path / "run"
    scratch.mkdir()
    job = {"id": "abcd1234", "name": "plain", "prompt": "summarise the day"}
    status, _ = cron_agent._run_prompt_job(
        job, scratch, cron_agent._job_work_dir(job, scratch),
    )
    assert status == "ok"
    assert _submitted(daemon)["workDir"] == str(scratch)


def test_job_work_dir_is_still_passed_and_still_clashes_with_a_channel_sea(
    tmp_path: Path, daemon: _RecordingDaemon,
) -> None:
    """A job that names a ``work_dir`` keeps it; a channel command then clashes (clearly)."""
    scratch = tmp_path / "run"
    scratch.mkdir()
    project = tmp_path / "project"
    project.mkdir()
    job = {"id": "abcd1234", "name": "proj", "prompt": "lint it", "work_dir": str(project)}
    submitted: list[str] = []  # the work_dir of every real ``daemon_client.run`` call
    with Pause(daemon_client.run.__code__, partial(_note_run, submitted)):
        status, _ = cron_agent._run_prompt_job(
            job, scratch, cron_agent._job_work_dir(job, scratch),
        )
        assert status == "ok"
        project_run = _submitted(daemon)
        assert project_run["workDir"] == str(project)

        job["prompt"] = "/mychan post"
        status, text = cron_agent._run_prompt_job(
            job, scratch, cron_agent._job_work_dir(job, scratch),
        )
    assert status == "error"
    assert "locks work_dir=" in str(text)
    # Exactly one submission, the project's: the refused job reached no daemon, and the
    # last run the daemon was sent is still that one.
    assert submitted == [str(project)]
    assert _submitted(daemon) is project_run
