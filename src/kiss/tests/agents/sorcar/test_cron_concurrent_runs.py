# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for concurrent cron runs, per-run scratch dirs, and gateways.

Covers the scheduler behaviour added on top of the base cron agent:

- jobs due at the same tick run concurrently, each in its own scratch
  directory under ``~/.kiss/cron/runs/`` that is removed when the run
  ends (also on failure and when the run left files behind);
- a tick that overlaps runs from a previous tick is not skipped: it
  starts the due jobs that are idle and leaves the still-running one
  alone, which runs again on the first tick after it finishes;
- a scheduler in another process over the same store (``kiss-cron
  --tick`` beside the daemon's scheduler) finds the run by the lock it
  holds and leaves the job alone too; nothing but the end of the run,
  or of the process running it, frees the job, not even a Stop raised
  as the run's thread starts;
- the scheduler thread never blocks on a long job;
- ``gateway_command`` turns a channel + chat into the channel CLI's
  tick command so an always-on gateway is scheduled as a command job,
  ``gateway_target`` reads the channel and the chat back from a stored
  job, and a command job reaches the console scripts of the scheduler's
  interpreter (the bare ``kiss-<channel>`` launcher of such a tick).

Everything runs against the real job store (the ``cron`` table of
``history.db``) of an isolated ``KISS_HOME`` (fixture reused from
``test_cron_agent``); a prompt job goes through the real daemon
client to a local daemon stand-in.

Not covered, and why: ``_launch`` refusing a job whose run lock or
registry entry is taken.  Its callers rule both out under the store
lock just before, so only a process that takes the run lock without
the store lock in that instant gets there.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import sysconfig
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
import yaml
from websockets.sync.server import ServerConnection

from kiss.agents.sorcar import cron_agent
from kiss.agents.sorcar.agent_dispatch import available_channels
from kiss.agents.sorcar.cron_agent import (
    cron_job,
    gateway_command,
    load_jobs,
    running_job_ids,
    start_scheduler_thread,
    tick,
)
from kiss.tests.agents.sorcar.test_cron_agent import (  # noqa: F401
    _AnsweringDaemon,
    _create,
    _gated,
    _isolated_kiss_home,
    _set_job_fields,
    _stop_scheduler,
)
from kiss.tests.conftest import IS_WINDOWS, source_pinned_env


@pytest.fixture(autouse=True)
def _join_job_threads() -> Iterator[None]:
    """Wait for every job thread this test launched, even after a failure.

    Runs launched with ``tick(wait=False)`` or by the scheduler thread
    write to the job store through the ``KISS_HOME`` environment; they
    must be over before the isolated-home fixture is torn down: one
    still alive after a while gets the host's Stop, and fails the test.
    """
    yield
    with cron_agent._running_lock:
        threads = list(cron_agent._running.values())
    for thread in threads:
        thread.join(timeout=30)
    stragglers = [thread.name for thread in threads if thread.is_alive()]
    if stragglers:
        cron_agent._stop_runs(cron_agent._HostStopping)
    cron_agent.running_job_ids()  # prunes the ended runs from the registry
    assert not stragglers, f"job threads outlived the test: {stragglers}"


def _runs_dir(tmp_path: Path) -> Path:
    return tmp_path / "cron" / "runs"


def _stored(job_id: str) -> dict:
    return next(job for job in load_jobs() if job["id"] == job_id)


def _wait_until(predicate, timeout: float = 5.0) -> None:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.02)


def _lines(path: Path) -> int:
    """The number of lines of *path*, 0 when it does not exist."""
    return len(path.read_text().splitlines()) if path.exists() else 0


def _due_command_job(name: str, command: str) -> dict:
    job = _create(cron_job(
        "create", name=name, command=command, schedule="every 1m", deliver="none",
    ))
    _set_job_fields(job["id"], next_run_at=1.0)
    return job


# Command jobs run under Git bash on Windows, whose plain ``pwd`` prints the
# MSYS view of the directory (``/tmp/...`` for ``%TEMP%``); ``pwd -W`` prints
# the native path the test compares against.
_PWD = "pwd -W" if IS_WINDOWS else "pwd"


def _meets(mine: Path, other: Path) -> str:
    """A command that writes *mine* as it starts and ends well once *other* exists.

    It waits 30 s at most, then fails.  Two jobs that run this command
    with the two files swapped both end well only if their runs
    overlapped, however long a shell takes to start on a loaded machine.
    """
    mine_file, other_file = shlex.quote(mine.as_posix()), shlex.quote(other.as_posix())
    wait = f"for i in $(seq 300); do [ -f {other_file} ] && break; sleep 0.1; done"
    return f"touch {mine_file}; {wait}; [ -f {other_file} ] && {_PWD}"


def test_due_jobs_run_concurrently_in_private_work_dirs(tmp_path: Path) -> None:
    # Distinct commands: an identical command on the same schedule would be
    # rejected by cron_job("create") as a duplicate.
    up = [tmp_path / "first-up", tmp_path / "second-up"]
    first = _due_command_job("first", _meets(up[0], up[1]))
    second = _due_command_job("second", _meets(up[1], up[0]))
    assert tick(2.0) == 2
    # Each job ended well only because it saw the other one running.
    assert [_stored(job["id"])["last_status"] for job in (first, second)] == ["ok", "ok"]
    cwds = [Path(_stored(job["id"])["last_summary"]) for job in (first, second)]
    assert cwds[0] != cwds[1]
    for job, cwd in zip((first, second), cwds, strict=True):
        assert cwd.parent.resolve() == _runs_dir(tmp_path).resolve()
        assert cwd.name.startswith(job["id"] + "-")
        assert not cwd.exists()
    assert list(_runs_dir(tmp_path).iterdir()) == []


def test_work_dir_removed_after_failure_and_leftover_files(tmp_path: Path) -> None:
    failing = _due_command_job("fails", "touch leftover; echo boom >&2; exit 3")
    assert tick(2.0) == 1
    stored = _stored(failing["id"])
    assert stored["last_status"] == "error"
    assert "boom" in stored["last_summary"]
    assert list(_runs_dir(tmp_path).iterdir()) == []


_STORED_TIMEOUT = 0.2
"""A ``timeout``, in seconds, that an older version stored on a prompt job."""


class _HoldsSecondRunDaemon(_AnsweringDaemon):
    """A daemon stand-in that ends its first run at once and holds its second.

    The runs end with ``hello 1`` and ``hello 2``.  :attr:`dirs_seen`
    tells, per run, whether its work directory existed when the run
    arrived.  The second run sets :attr:`held` and ends once
    :attr:`release` is set; it is dropped after a minute, so a test
    that never releases it fails instead of hanging.
    """

    def __init__(self) -> None:
        self.dirs_seen: list[bool] = []
        self.held = threading.Event()
        self.release = threading.Event()
        super().__init__()

    def _handle(self, ws: ServerConnection, tab_id: str) -> None:
        number = len(self.runs)
        self.dirs_seen.append(Path(self.runs[-1]["workDir"]).is_dir())
        self.result = (f"hello {number}", True)
        if number == 2:
            self.held.set()
            if not self.release.wait(60):
                return
        super()._handle(ws, tab_id)


def test_prompt_job_runs_in_private_work_dir_without_a_time_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prompt job's scratch directory lives as long as its run, which has no time limit.

    Both runs go through the real daemon client to a daemon stand-in.
    The scratch directory is the work directory the run is sent with,
    exists while the daemon has the run and is removed once the run
    ends.  A ``timeout`` an older version stored on the job is not
    applied: a run the daemon holds well past it is still waited for
    and recorded like any other.
    """
    daemon = _HoldsSecondRunDaemon()
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    job = _create(cron_job(
        "create", name="llm", prompt="say hi", schedule="every 1m", deliver="none",
    ))
    try:
        _set_job_fields(job["id"], next_run_at=1.0)
        assert tick(2.0, wait=False) == 1
        _wait_until(lambda: running_job_ids() == set(), timeout=30)
        work_dir = Path(daemon.runs[0]["workDir"])
        assert work_dir.parent.resolve() == _runs_dir(tmp_path).resolve()
        assert work_dir.name.startswith(job["id"] + "-")
        assert daemon.dirs_seen == [True]
        assert not work_dir.exists()
        assert daemon.runs[0]["timeout"] is None
        assert _stored(job["id"])["last_summary"] == "hello 1"

        _set_job_fields(job["id"], next_run_at=1.0, timeout=_STORED_TIMEOUT)
        assert tick(3.0, wait=False) == 1
        assert daemon.held.wait(30), "the second run never reached the daemon"
        with cron_agent._running_lock:
            run_thread = cron_agent._running[job["id"]]
        run_thread.join(timeout=3 * _STORED_TIMEOUT)
        assert run_thread.is_alive(), "the stored timeout ended the wait for the run"
        held_dir = Path(daemon.runs[1]["workDir"])
        assert held_dir != work_dir and held_dir.is_dir()
        assert daemon.runs[1]["timeout"] is None
    finally:
        daemon.release.set()
        try:
            _wait_until(lambda: running_job_ids() == set(), timeout=30)
        finally:
            daemon.close()
    stored = _stored(job["id"])
    assert (stored["last_status"], stored["last_summary"]) == ("ok", "hello 2")
    assert daemon.dirs_seen == [True, True]
    assert list(_runs_dir(tmp_path).iterdir()) == []


def test_overlapping_tick_runs_idle_jobs_and_skips_the_running_one(tmp_path: Path) -> None:
    release = tmp_path / "release"
    slow = _due_command_job("slow", _gated(release, "echo slow-done"))
    quick = _due_command_job("quick", "echo quick-done")
    try:
        assert tick(2.0, wait=False) == 2
        # Without ``wait`` the tick returns while the slow job is still running.
        assert slow["id"] in running_job_ids()
        _wait_until(lambda: running_job_ids() == {slow["id"]}, timeout=30)
        assert _stored(quick["id"])["last_summary"] == "quick-done"

        # Both jobs are due again; the overlapping tick is not skipped: it
        # runs the quick job and leaves the still-running slow job alone.
        for job in (slow, quick):
            _set_job_fields(job["id"], next_run_at=1.0)
        assert tick(3.0) == 1
        assert _stored(quick["id"])["last_run_at"] == 3.0
        assert _stored(slow["id"])["last_run_at"] == 2.0
        assert _stored(slow["id"])["next_run_at"] == 1.0
        assert running_job_ids() == {slow["id"]}
    finally:
        release.touch()

    # Once the slow job finishes it is due again and the next tick runs it.
    _wait_until(lambda: running_job_ids() == set(), timeout=30)
    assert _stored(slow["id"])["last_summary"] == "slow-done"
    assert tick(4.0) == 1
    assert _stored(slow["id"])["last_run_at"] == 4.0
    assert list(_runs_dir(tmp_path).iterdir()) == []


def _tick_in_another_process(now: float) -> int:
    """Run one scheduler tick in a second process over the same ``KISS_HOME``."""
    completed = subprocess.run(
        [sys.executable, "-c",
         f"from kiss.agents.sorcar.cron_agent import tick; print(tick({now!r}))"],
        env=source_pinned_env(), capture_output=True, text=True, timeout=120, check=True,
    )
    return int(completed.stdout.strip().splitlines()[-1])


def _run_now_in_another_process(job_id: str, reply: Path) -> subprocess.Popen[bytes]:
    """Start ``cron_job("run_now")`` of *job_id* in a second process; its reply goes to *reply*."""
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from kiss.agents.sorcar.cron_agent import cron_job\n"
        "Path(sys.argv[2]).write_text(cron_job('run_now', job_id=sys.argv[1]))\n"
    )
    return subprocess.Popen(
        [sys.executable, "-c", code, job_id, str(reply)], env=source_pinned_env(),
    )


def test_a_tick_in_another_process_leaves_the_running_job_alone(tmp_path: Path) -> None:
    """The run's lock, not a process's own registry, says a job is running.

    A second scheduler over the same store cannot see this process's
    threads: it must find the run by the lock it holds and skip the job.
    What an older version recorded on the job instead, the pid of the
    process running it, claims nothing: such a record was trusted for as
    long as some process had that pid, so after a reboot the job was
    skipped by every tick and refused by every "run now".
    """
    release = tmp_path / "release"
    slow = _due_command_job("slow", _gated(release, "echo slow-done"))
    assert tick(2.0, wait=False) == 1
    try:
        _wait_until(lambda: running_job_ids() == {slow["id"]})
        # Due again for the other process: it leaves the job alone.
        _set_job_fields(slow["id"], next_run_at=1.0)
        assert _tick_in_another_process(3.0) == 0
        assert _stored(slow["id"])["last_run_at"] == 2.0
        assert running_job_ids() == {slow["id"]}
    finally:
        release.touch()
    _wait_until(lambda: running_job_ids() == set())
    assert _stored(slow["id"])["last_summary"] == "slow-done"

    # An older version's record of a live process (this one): the job runs.
    _set_job_fields(slow["id"], next_run_at=1.0, running_pid=os.getpid())
    assert _tick_in_another_process(4.0) == 1
    assert _stored(slow["id"])["last_run_at"] == 4.0


def test_only_the_end_of_a_run_or_of_its_process_frees_the_job(tmp_path: Path) -> None:
    """A run in another process is not overlapped, whatever the store says of it.

    The claim was a record on the stored job, the runner's pid and the
    time: older than the job's timeout plus ten minutes it was dropped
    as stale, so a step of the wall clock let a second process start the
    job beside a first one still inside its timeout, and the first one's
    outcome then removed the second one's record for a third to start.
    The stored job is rewritten here while the run is on, as that expiry
    and that outcome left it: without a record.  A process killed
    mid-run frees the job at once, not when its pid is nobody's.
    """
    started = tmp_path / "started"
    release = tmp_path / "release"
    # Each released command notes its end before its last word: the killed runner's
    # command has no reader left for that word, and its shell then dies of SIGPIPE.
    ended = tmp_path / "ended"
    job = _due_command_job(
        "gated",
        f"echo started >> {shlex.quote(started.as_posix())}; "
        + _gated(release, f"echo ended >> {shlex.quote(ended.as_posix())}; echo done"),
    )
    unclaimed = load_jobs()
    refusal = tmp_path / "refusal"
    runners = [_run_now_in_another_process(job["id"], tmp_path / "unfinished")]
    try:
        _wait_until(started.exists, timeout=60.0)
        cron_agent.save_jobs(unclaimed)
        second = _run_now_in_another_process(job["id"], refusal)
        runners.append(second)
        _wait_until(
            lambda: second.poll() is not None or len(started.read_text().split()) > 1,
            timeout=60.0,
        )
        assert started.read_text().split() == ["started"], "the job ran twice at once"
        assert "already running" in refusal.read_text()
        assert "already running" in cron_agent.apply_job_action("run_now", job["id"])
        assert _tick_in_another_process(2.0) == 0
        # The first process dies mid-run; its command, in its own
        # session, runs on until released (or its gate's minute is up).
        assert runners[0].poll() is None
        runners[0].kill()
        runners[0].wait(30)
        release.touch()
        _wait_until(ended.exists, timeout=60.0)  # before the next run, not beside it
        assert _tick_in_another_process(3.0) == 1
        assert _stored(job["id"])["last_summary"] == "done"
    finally:
        release.touch()
        for runner in runners:
            runner.kill()
            runner.wait(30)
        # Every released command is over with the temporary home before it goes.
        _wait_until(lambda: _lines(ended) >= _lines(started), timeout=60.0)


@pytest.mark.parametrize("taker", ["thread", "launcher"])
def test_a_stop_as_the_run_thread_starts_leaves_the_run_lock_one_owner(
    tmp_path: Path, taker: str,
) -> None:
    """A Stop raised as ``Thread.start`` returns must not take the lock of a thread that runs.

    The launcher gave the run lock and the registration back unless the
    line after ``start()`` had run.  An interrupt raised as that call
    returns (Ctrl-C on ``kiss-cron --tick``) skips the line with the
    thread started: the job ran on, unlocked and unregistered, so a
    second process started it too and the interrupted scheduler did not
    stop its command.  The lock has one owner either way: the thread,
    whose run stays locked and registered, or the launcher, when the
    thread had not taken the lock yet (it is held back here until the
    launcher is done) and then runs nothing.
    """
    started = tmp_path / "started"
    release = tmp_path / "release"
    job = _due_command_job(
        "gated",
        f"echo started >> {shlex.quote(started.as_posix())}; {_gated(release, 'echo done')}",
    )
    threads: list[threading.Thread] = []
    launcher_done = threading.Event()

    def stop_as_start_returns(frame: FrameType, event: str, arg: Any) -> Any:
        if frame.f_code is not threading.Thread.start.__code__:
            return None
        if event == "return" and frame.f_locals["self"].name == f"kiss-cron-job-{job['id']}":
            sys.settrace(None)
            threads.append(frame.f_locals["self"])
            if taker == "thread":
                _wait_until(started.exists)
            raise KeyboardInterrupt
        return stop_as_start_returns

    def hold_the_run_thread(frame: FrameType, event: str, arg: Any) -> Any:
        if frame.f_code is cron_agent._run_locked.__code__:
            launcher_done.wait(10)

    traces = (sys.gettrace(), threading.gettrace())
    try:
        if taker == "launcher":
            threading.settrace(hold_the_run_thread)
        sys.settrace(stop_as_start_returns)
        try:
            with pytest.raises(KeyboardInterrupt):
                cron_agent.apply_job_action("run_now", job["id"])
        finally:
            sys.settrace(traces[0])
            threading.settrace(traces[1])  # type: ignore[arg-type]
            launcher_done.set()
        if taker == "thread":
            second = _run_now_in_another_process(job["id"], tmp_path / "refusal")
            try:
                _wait_until(
                    lambda: second.poll() is not None or len(started.read_text().split()) > 1,
                    timeout=60.0,
                )
                assert started.read_text().split() == ["started"], "the job ran twice at once"
                assert "already running" in (tmp_path / "refusal").read_text()
            finally:
                second.kill()
                second.wait(30)
            assert running_job_ids() == {job["id"]}
            assert "already running" in cron_agent.apply_job_action("run_now", job["id"])
        else:
            threads[0].join(5)
            assert not started.exists(), "the job ran without its run lock"
            assert running_job_ids() == set()
            assert cron_agent.apply_job_action("run_now", job["id"]) == ""
    finally:
        release.touch()
        for thread in threads:
            thread.join(30)
    _wait_until(lambda: running_job_ids() == set())
    assert started.read_text().split() == ["started"]
    assert _stored(job["id"])["last_summary"] == "done"


def test_scheduler_thread_does_not_block_on_long_job(tmp_path: Path) -> None:
    release = tmp_path / "release"
    slow = _due_command_job("slow", _gated(release, "echo slow-done"))
    # The scheduler thread ticks with the real clock: a job due in 1970
    # would count as missed, so make it due a second ago.
    _set_job_fields(slow["id"], next_run_at=time.time() - 1)
    stop_event = start_scheduler_thread(interval=0.05)
    try:
        _wait_until(lambda: running_job_ids() == {slow["id"]}, timeout=30)
        # Created while the slow job runs: the scheduler must still pick it
        # up on its next tick instead of waiting for the slow job.
        quick = _create(cron_job(
            "create", name="quick", command="echo quick-done", schedule="every 1m",
            deliver="none",
        ))
        with cron_agent._jobs_lock(blocking=True):
            _set_job_fields(quick["id"], next_run_at=time.time() - 1)
        _wait_until(lambda: _stored(quick["id"]).get("last_status") == "ok", timeout=30)
        assert slow["id"] in running_job_ids()
        release.touch()
        _wait_until(lambda: _stored(slow["id"]).get("last_status") == "ok", timeout=30)
    finally:
        release.touch()
        _stop_scheduler(stop_event)
    _wait_until(lambda: running_job_ids() == set())
    assert list(_runs_dir(tmp_path).iterdir()) == []


def test_running_registry_prunes_finished_threads() -> None:
    job = _due_command_job("fast", "echo done")
    assert tick(2.0) == 1
    assert running_job_ids() == set()
    assert job["id"] not in cron_agent._running
    # A registered thread that already exited is treated as not running.
    finished = threading.Thread(target=lambda: None)
    finished.start()
    finished.join()
    cron_agent._running["deadbeef"] = finished
    assert running_job_ids() == set()
    assert "deadbeef" not in cron_agent._running


def test_gateway_command_builds_channel_cli_tick() -> None:
    assert gateway_command("Telegram", "-100123") == (
        "kiss-telegram --channel=-100123 --pairing --quiet"
    )
    # Console-script names differ from module names for some channels; the
    # chat and workspace are shell-quoted.
    assert gateway_command("google chat", "spaces/AAA", pairing=False, workspace="w s") == (
        "kiss-gchat --channel=spaces/AAA --workspace='w s' --quiet"
    )
    # An allow list is handed on: with pairing off those senders only are
    # served, with pairing on everyone else gets the approval code.
    assert gateway_command("slack", "#eng", pairing=False, allow_users=" U1,U2 ") == (
        "kiss-slack --channel='#eng' --allow-users=U1,U2 --quiet"
    )
    assert gateway_command("telegram", "-100123", allow_users="first last") == (
        "kiss-telegram --channel=-100123 --allow-users='first last' --pairing --quiet"
    )
    assert gateway_command("nosuchchannel", "x").startswith("error: unknown channel")
    assert gateway_command("slack", "   ") == "error: chat is required (a chat id or channel name)"
    # A channel without a poll backend has no gateway mode.
    assert gateway_command("homeassistant", "x") == (
        "error: channel 'homeassistant' has no gateway (poll) mode"
    )
    assert cron_agent._channel_cli_name("notinstalled") == "kiss-notinstalled"
    assert "gateway_command" in cron_agent.CRON_DISPATCH_PREAMBLE
    assert "gateway_command" in str(cron_job.__doc__)


def test_gateway_command_is_schedulable_as_command_job() -> None:
    # The produced command is a plain shell line that cron_job("create")
    # accepts as a command job (the form a gateway costs no tokens in).  The real tick of that
    # command is exercised in
    # tests/agents/third_party_agents/test_cron_agent.py.
    command = gateway_command("telegram", "-100123")
    job = _create(cron_job("create", name="gw", command=command, schedule="every 2m"))
    assert _stored(job["id"])["command"] == command
    assert _stored(job["id"]).get("prompt", "") == ""


def test_gateway_target_names_the_channel_and_chat_a_tick_serves() -> None:
    # The Connectors panel finds an app's task channel among the stored
    # jobs: the inverse of gateway_command, in the forms real jobs have.
    assert cron_agent.gateway_target(
        gateway_command("slack", "#eng", pairing=False, allow_users="U1")
    ) == ("slack", "#eng")
    # The launcher names the channel, whose own name differs for some.
    assert cron_agent.gateway_target(gateway_command("google chat", "spaces/AAA")) == (
        "googlechat", "spaces/AAA",
    )
    assert cron_agent.gateway_target(
        "/opt/kiss/.venv/bin/kiss-slack --workspace w --channel C0AKYSNLB7W --quiet"
    ) == ("slack", "C0AKYSNLB7W")
    assert cron_agent.gateway_target(
        '"$(ls -d "$HOME"/ext/kiss-sorcar-*/.venv/bin/kiss-slack | sort -V | tail -n1)" '
        "--channel=seamless-loop --pairing --quiet"
    ) == ("slack", "seamless-loop")
    assert cron_agent.gateway_target(
        '"$(ls -d "C:/Users/First Last"/ext/kiss-sorcar-*/.venv/Scripts/kiss-slack.exe '
        '| sort -V | tail -n1)" --channel=C0AKYSNLB7W --quiet'
    ) == ("slack", "C0AKYSNLB7W")
    assert cron_agent.gateway_target("kiss-slack --channel") == ("slack", "")
    # No gateway tick, the launcher of no installed channel, a prompt job.
    assert cron_agent.gateway_target("curl -s https://example.com/channel") is None
    assert cron_agent.gateway_target("kiss-fakechat --channel=C0AKYSNLB7W") is None
    assert cron_agent.gateway_target("") is None
    # Another program whose name, or whose folder, begins like a
    # launcher: stopping the Slack channel must leave its job alone.
    assert cron_agent.gateway_target("kiss-slack-export --channel=C1") is None
    assert cron_agent.gateway_target("/opt/kiss-slack/bin/backup --channel=C1") is None
    assert cron_agent.gateway_target('"$(command -v kiss-slack-export)" --channel=C1') is None
    # Every installed channel's launcher is read back.
    for channel in available_channels():
        command = f"{cron_agent._channel_cli_name(channel)} --channel=C1"
        assert cron_agent.gateway_target(command) == (channel, "C1")
    # The program is a whole shell word as bash reads it, quotes removed,
    # or a lookup that is given the launcher and nothing else to find.
    for command in (
        '"/Users/First Last/.venv/bin/kiss-slack" --channel=C1',
        "'/Users/First Last/.venv/bin/kiss-slack' --channel=C1",
        "/opt/my\\ tools/kiss-slack --workspace w --channel C1 --quiet",
        '\n  "${HOME}/bin/kiss-slack.exe" --channel=C1',
        "$HOME/.venv/bin/kiss-slack --channel=C1",
        # An = in a path makes no assignment.
        "/opt/a=b/kiss-slack --channel=C1",
        "$(/opt/which=local kiss-slack) --channel=C1",
        "$(command -v kiss-slack 2>/dev/null) --channel=C1",
        '"$( ls -d ~/a/kiss-slack "$HOME/b c"/kiss-slack.exe 2>/dev/null | sort -V | tail -n1 )" '
        "--channel=C1",
        # What follows the --channel word is not read.
        'kiss-slack --channel=C1 --quiet >>"$HOME/gw.log" 2>&1',
        'kiss-slack --channel=C1 --workspace="$(cat ws)" || true',
    ):
        assert cron_agent.gateway_target(command) == ("slack", "C1"), command
    assert cron_agent.gateway_target("kiss-slack --channel=#eng") == ("slack", "#eng")
    # No chat: bash takes the next word for a comment, a redirection.
    for command in (
        "kiss-slack --channel #eng",
        "kiss-slack --channel 2>/dev/null",
        "kiss-slack --channel {log}>/dev/null",
    ):
        assert cron_agent.gateway_target(command) == ("slack", ""), command
    for command in (
        # A folder that begins like the launcher and holds a blank,
        # however the blank is quoted, also where a lookup names it.
        '"/opt/kiss-slack archive/bin/backup" --channel=C1',
        "'/opt/kiss-slack archive/bin/backup' --channel=C1",
        "/opt/kiss-slack\\ archive/bin/backup --channel=C1",
        '$(ls "/opt/kiss-slack archive/bin/backup") --channel=C1',
        '"$(ls -d "/opt/kiss-slack archive"/bin/backup)" --channel=C1',
        # An assignment, not a program; bash reads the subscript of
        # one up to its ], blanks and parentheses included.
        "TOOL=/opt/kiss-slack backup --channel=C1",
        "a[1/1]=/opt/kiss-slack backup --channel=C1",
        "a[1?1:2/kiss-slack ]=x backup --channel=C1",
        "$(command -v kiss-slack | a[1 ) --channel=C1 ]=x cat)",
        # --channel is no argument of the launcher: it is another
        # command's, a comment, a part of a quoted argument.
        "kiss-slack --version; backup --channel=C1",
        "kiss-slack --version && backup --channel=C1",
        "kiss-slack --version | backup --channel=C1",
        "kiss-slack -t hi\nbackup --channel=C1",
        "kiss-slack -t hi # --channel=C1",
        'kiss-slack -t "post to --channel=C1"',
        'kiss-slack -t "$(echo "x --channel=C1 y")"',
        # Text up to the --channel word whose words only bash can tell.
        "${X:-/opt/kiss-slack archive}/bin/backup --channel=C1",
        'kiss-slack --workspace "$(cat ws)" --channel=C1',
        "kiss-slack -t $'a\\' --channel=C1 b'\\'",
        'kiss-slack -t "5\\$ a day" --channel=C1',
        "kiss-slack --channel=C1>(tee log)",
        "kiss-slack \\\n--channel=C1",
        "`which kiss-slack` --channel=C1",
        # A tick inside another command, a launcher in other letters
        # or behind a backslash (no path separator to bash).
        "env X=1 kiss-slack --channel=C1",
        "cd /x && kiss-slack --channel=C1",
        "sh -c 'kiss-slack --channel=C1'",
        "KISS-SLACK --channel=C1",
        "C:\\kiss\\kiss-slack.exe --channel=C1",
        # A lookup that is not the whole word, is given another path
        # too, runs the launcher, or is more than one pipeline.
        '"$(command -v kiss-slack)-export" --channel=C1',
        "$(dirname /opt/kiss-slack)/backup --channel=C1",
        "$(ls /none/kiss-slack /usr/bin/backup) --channel=C1",
        "$(ls -d /none/kiss-slack 2>/dev/null /usr/bin/backup) --channel=C1",
        "$(ls -d /a/kiss-telegram /b/kiss-slack | head -n1) --channel=C1",
        "$(TOOL=x /opt/kiss-slack) --channel=C1",
        "$(kiss-slack --where) --channel=C1",
        '$(cd /opt/kiss-slack && echo "$PWD/backup") --channel=C1',
        "$(ls /opt/kiss-slack || echo /usr/bin/backup) --channel=C1",
        '"$(command -v kiss-slack | head -n1 || echo /usr/bin/backup)" --channel=C1',
        # A lookup bash refuses to parse: a pipe or a redirection to
        # nothing, a reserved word for a command.
        "$(command -v kiss-slack |) --channel=C1",
        "$(command -v kiss-slack | >) --channel=C1",
        "$(command -v kiss-slack ><x) --channel=C1",
        "$(command -v kiss-slack | { cat) --channel=C1",
        "$(if /opt/kiss-slack) --channel=C1",
        # An unquoted lookup: bash splits what it prints at a blank and,
        # when it prints nothing, runs the next word.
        '$(echo "/usr/bin/backup /opt/kiss-slack") --channel=C1',
        "$(command -v kiss-slack) backup --channel=C1",
        "$(case /x/kiss-slack in /x/kiss-slack) echo --channel=C1 /bin/backup;; esac)",
        '"$(ls -d "$(brew --prefix)"/bin/kiss-slack)" --channel=C1',
        '$(ls /x/kiss-slack ") --channel=C1 " /bin/backup)',
        '"$(command -v kiss-slack)"\nbackup --channel=C1',
        '"$(command -v kiss-slack)"',
    ):
        assert cron_agent.gateway_target(command) is None, command


def test_command_job_reaches_the_console_scripts_of_its_interpreter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A gateway job names its launcher bare (``kiss-slack``), and a daemon
    # started by its full path has the scripts folder of its environment
    # on no PATH: a command job searches the scheduler's own path, then
    # that folder.
    python = shlex.quote(Path(sys.executable).as_posix())
    job = _due_command_job(
        "path", f"""{python} -c 'import os; print(os.environ["PATH"].split(os.pathsep)[-1])'""",
    )
    assert tick(2.0) == 1
    assert Path(_stored(job["id"])["last_summary"]) == Path(sysconfig.get_path("scripts"))
    # A scheduler with no PATH at all searches the system's default one first.
    monkeypatch.delenv("PATH")
    assert cron_agent._command_path().split(os.pathsep) == [
        *os.defpath.split(os.pathsep), sysconfig.get_path("scripts"),
    ]


def test_gateway_described_as_prompt_job_is_scheduled_as_asked() -> None:
    # A gateway tick is best a command job (gateway_command), and the cron
    # agent is told so, but a prompt that describes one is not refused:
    # the user who asks for an LLM session on every tick gets that job,
    # with the delivery targets as given, from create and from ensure.
    prompt = (
        "Run one Slack gateway tick on #sorcar with pairing enabled and "
        "report whether any user messages are waiting."
    )
    created = _create(cron_job(
        "create", name="gw-prompt", prompt=prompt, schedule="every 5m",
        deliver="slack:C0AKYSNLB7W",
    ))
    stored = _stored(created["id"])
    assert (stored["prompt"], stored["command"]) == (prompt, "")
    assert stored["deliver"] == "slack:C0AKYSNLB7W"
    ensured = yaml.safe_load(cron_job(
        "ensure", name="gw-prompt", prompt=prompt, schedule="every 5m",
        deliver="slack:C0AKYSNLB7W",
    ))
    assert ensured["exists"]["id"] == created["id"]
    assert len(load_jobs()) == 1
    assert "explicitly asks for a prompt job" in cron_agent.CRON_DISPATCH_PREAMBLE


_CHATTY_GATEWAY_CLI = """#!/usr/bin/env python3
print("Processed 1 message(s).")
"""


def test_gateway_command_job_never_delivers_to_a_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A gateway tick that served messages (or failed) prints a line; with a
    # channel delivery target that line would be posted into the very chat
    # the gateway serves.  cron_job stores the job with deliver "none"
    # instead, says so, and the run is logged locally only.
    from kiss.tests.conftest import install_cli_script

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    install_cli_script(bin_dir / "kiss-fakechat", _CHATTY_GATEWAY_CLI)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])

    command = "kiss-fakechat --channel=C0AKYSNLB7W --pairing --quiet"
    parsed = yaml.safe_load(cron_job(
        "create", name="gw", command=command, schedule="every 1m",
        deliver="slack:C0AKYSNLB7W,local",
    ))
    assert "delivery set to none" in parsed["note"]
    job = parsed["created"]
    assert _stored(job["id"])["deliver"] == "none"
    # The absolute-path, $(...) and quoted-option forms real gateways use
    # are recognised too; a command that only mentions a launcher as data,
    # or has none, keeps its delivery targets.
    assert cron_agent._is_gateway_command(
        "/opt/kiss/.venv/bin/kiss-slack --workspace w --channel C0AKYSNLB7W --quiet"
    )
    assert cron_agent._is_gateway_command(
        '"$(ls -d "$HOME"/ext/kiss-sorcar-*/.venv/bin/kiss-slack | sort -V | tail -n1)" '
        "--channel=seamless-loop --pairing --quiet --allow-users=ksen"
    )
    assert cron_agent._is_gateway_command(
        '"$(ls -d "C:/Users/First Last"/ext/kiss-sorcar-*/.venv/Scripts/kiss-slack.exe '
        '| sort -V | tail -n1)" --channel=C0AKYSNLB7W --quiet'
    )
    assert cron_agent._is_gateway_command('kiss-slack "--channel=C0AKYSNLB7W" --quiet')
    # A lookup by name has no path in front of the launcher.
    assert cron_agent._is_gateway_command('"$(command -v kiss-slack)" --channel=C0AKYSNLB7W')
    assert cron_agent._is_gateway_command("$(which kiss-slack) --channel C0AKYSNLB7W --quiet")
    assert not cron_agent._is_gateway_command('echo "$(date) kiss-slack" --channel=C0AKYSNLB7W')
    assert not cron_agent._is_gateway_command("kiss-slack --channels C0AKYSNLB7W")
    assert not cron_agent._is_gateway_command("echo 'unbalanced")
    other = _create(cron_job(
        "create", name="poll", command="curl -s https://example.com/channel",
        schedule="every 1m", deliver="slack:C0AKYSNLB7W",
    ))
    assert _stored(other["id"])["deliver"] == "slack:C0AKYSNLB7W"
    reminder = _create(cron_job(
        "create", name="reminder",
        command="printf '%s\\n' 'Run kiss-slack --channel=C0AKYSNLB7W --quiet'",
        schedule="every 1m", deliver="slack:C0AKYSNLB7W",
    ))
    assert _stored(reminder["id"])["deliver"] == "slack:C0AKYSNLB7W"
    _set_job_fields(reminder["id"], enabled=False)

    # A gateway job stored by a version without this rule (channel delivery
    # on disk) is normalised on load, so it is listed with deliver none,
    # recognised as the duplicate of a fresh create, and found by ensure.
    _set_job_fields(job["id"], deliver="slack:C0AKYSNLB7W")
    assert _stored(job["id"])["deliver"] == "none"
    duplicate = yaml.safe_load(cron_job(
        "create", name="gw-again", command=command, schedule="every 1m",
        deliver="slack:C0AKYSNLB7W",
    ))
    assert duplicate["error"].startswith(f"duplicate: job {job['id']!r}")
    ensured = yaml.safe_load(cron_job(
        "ensure", name="gw", command=command, schedule="every 1m", deliver="none",
    ))
    assert ensured["exists"]["id"] == job["id"]
    assert ensured["exists"]["deliver"] == "none"

    _set_job_fields(job["id"], next_run_at=1.0)
    _set_job_fields(other["id"], enabled=False)
    assert tick(2.0) == 1
    stored = _stored(job["id"])
    assert stored["last_status"] == "ok"
    assert stored["last_summary"] == "Processed 1 message(s)."
    # With a slack target the run would have recorded a delivery note
    # (sent or error); none was attempted.
    assert stored["last_delivery"] == []
    log = (tmp_path / "cron" / "output" / f"{job['id']}.md").read_text(encoding="utf-8")
    assert "Processed 1 message(s)." in log
