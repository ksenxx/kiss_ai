# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end test: starting a container background job returns at once.

``ContainerJobs.start`` sends one script that launches the job detached
and then polls for its pid file.  The launch used to be
``mkdir ... && printf ... && env ... setsid nohup sh -c ... > /dev/null &``:
bash backgrounds that whole AND-list as a subshell whose stdout is still
the exec's pipe (only the last command's own redirections point at
``/dev/null``), and the subshell waits for the job.  A reader that waits
for EOF on the exec's output (the exec bridge's providers) then blocked
until the job ended or the start timed out, and Docker paid its 2 s
stream-drain timeout on every start.

The host's bash runs the start script exactly as a container shell does,
and :func:`_bash_to_eof` reads its output to EOF like a provider's exec.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

from kiss.agents.sorcar.container_jobs import PRIVATE_DIR, QUICK_TIMEOUT, ContainerJobs
from kiss.agents.sorcar.useful_tools import SUBAGENT_DIR_ENV

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("setsid") is None,
    reason="needs bash and setsid",
)


class _HostBash:
    """The host's bash as a container's, with *folder* as the caller's private folder."""

    def __init__(self, folder: Path) -> None:
        self.env = {**os.environ, SUBAGENT_DIR_ENV: str(folder)}

    def __call__(
        self, command: str, description: str, timeout_seconds: int, max_chars: int,
    ) -> str:
        """Run *command* and return its output once stdout and stderr hit EOF."""
        try:
            done = subprocess.run(
                ["bash", "-c", command], capture_output=True, text=True,
                timeout=timeout_seconds, check=False, env=self.env,
            )
        except subprocess.TimeoutExpired:
            return f"Error: {description} timed out after {timeout_seconds}s"
        return (done.stdout + done.stderr)[-max_chars:]


def _owned_live_leaders(jobs_dir: Path) -> list[int]:
    """The pids of the job shells in *jobs_dir* still alive as the processes that wrote them.

    A pid counts only while ``/proc/<pid>/stat`` shows the start time the job's
    shell recorded in its ``.born`` file, so a recycled pid is never signalled.
    """
    live = []
    for pid_file in jobs_dir.glob("*.pid"):
        with contextlib.suppress(OSError, ValueError):
            pid = int(pid_file.read_text())
            born = pid_file.with_suffix(".born").read_text().strip()
            stat = Path(f"/proc/{pid}/stat").read_text()
            if stat.rpartition(") ")[2].split()[19] == born:
                live.append(pid)
    return live


def _release_jobs(jobs_dir: Path, keep: Path) -> None:
    """Let every job of the test end on its own, then kill the groups still owned after 30 s.

    Each job runs only while *keep* exists (and gives up by itself after five minutes),
    so a job whose shell starts only after this returns, even after its folder is
    removed, ends at its first poll.
    """
    keep.unlink(missing_ok=True)
    deadline = time.monotonic() + 30
    while live := _owned_live_leaders(jobs_dir):
        if time.monotonic() > deadline:
            # Each job's shell leads its own session (setsid), so its group is its pid.
            for pid in live:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(pid, signal.SIGKILL)
            return
        time.sleep(0.1)


def test_start_returns_while_the_job_still_runs() -> None:
    """The start's output reaches EOF as soon as the pid is printed, not when the job ends."""
    # The job files go to the caller's private folder only when its path matches
    # PRIVATE_DIR, which a pytest tmp_path with a space would not: a folder of known shape.
    with tempfile.TemporaryDirectory(prefix="kiss-cj-", dir="/tmp") as name:
        folder = Path(name)
        jobs_dir = folder / "kiss-jobs"
        keep = folder / "keep-running"
        keep.touch()
        assert PRIVATE_DIR.fullmatch(name), name
        jobs = ContainerJobs(_HostBash(folder))
        try:
            started = time.monotonic()
            job_id, report = jobs.start(
                f"for i in $(seq 3000); do [ -e {keep} ] || exit 0; sleep 0.1; done")
            elapsed = time.monotonic() - started
            assert job_id is not None, report
            assert f"log: {jobs_dir}/{job_id}.log" in report
            assert elapsed < QUICK_TIMEOUT / 2, report
            assert "status: running" in jobs.bash_job(job_id, "tail")
            assert "status: exited killed" in jobs.bash_job(job_id, "kill")
        finally:
            _release_jobs(jobs_dir, keep)
