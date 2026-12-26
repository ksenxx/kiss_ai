# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end tests of the Terminal-Bench harness (daemon home, launcher, scoring).

``SeaHarborAgent.run`` itself needs Harbor's Docker environment, a running
benchmark daemon and a paid model, so it is exercised by a real ``harbor run``
smoke trial rather than here; :func:`trial.run_trial` is covered on its
failure path (no daemon), which runs the same client code.  The agent class
test needs the ``harbor`` package and is skipped without it.
``main_container`` (Compose-label lookup of the ``main`` service) and
``skills_note`` need a running Harbor environment: they were verified with
smoke trials on ``nextjs-performance`` (a ``network_mode: service:`` task)
and ``cumulative-layout-shift`` (a task with a ``skills_dir``).
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from websockets.asyncio.server import ServerConnection

from kiss.agents.seas.coding import coding_sea
from kiss.agents.sorcar import cron_agent
from kiss.agents.sorcar.sea_apply import SETTING_FIELDS
from kiss.benchmarks.terminal_bench import daemon, run, summarize, trial
from kiss.core import key_store
from kiss.core.file_lock import exclusive_file_lock, lock_exclusive
from kiss.tests.agents.sorcar.test_dispatch_stop_cascade import _RecordingDaemon
from kiss.tests.conftest import IS_WINDOWS, posix_only, source_pinned_env, wait_for
from kiss.tests.persistence_helpers import use_home


def write_trial(job_dir: Path, task: str, suffix: str, reward: float | None, cost: float | None,
                exception: str | None = None, minutes: float = 10.0) -> Path:
    """Write a Harbor-style ``result.json`` for one trial and return its directory."""
    start = datetime(2026, 10, 25, 12, 0, tzinfo=UTC)
    trial = job_dir / f"{task}__{suffix}"
    trial.mkdir(parents=True)
    result = {
        "trial_name": trial.name,
        "task_name": f"terminal-bench/{task}",
        "agent_result": None if cost is None else {"cost_usd": cost, "metadata": {"tokens": 1000}},
        "verifier_result": None if reward is None else {"rewards": {"reward": reward}},
        "exception_info": None if exception is None else {"exception_type": exception},
        "agent_execution": {
            "started_at": start.isoformat(),
            "finished_at": (start + timedelta(minutes=minutes)).isoformat(),
        },
    }
    (trial / "result.json").write_text(json.dumps(result))
    return trial


def test_summarize_scores_job_against_dataset(tmp_path: Path) -> None:
    job = tmp_path / "job"
    dataset = tmp_path / "dataset"
    for name in ("alpha", "beta", "gamma"):
        (dataset / name).mkdir(parents=True)
        (dataset / name / "task.toml").write_text("schema_version = '1.0'\n")
    (dataset / "not-a-task").mkdir()  # no task.toml: ignored
    write_trial(job, "alpha", "a1", 1.0, 2.5)
    write_trial(job, "alpha", "a2", 0.0, 1.5, exception="AgentTimeoutError")
    write_trial(job, "beta", "b1", None, None, exception="EnvironmentStartError", minutes=0)
    (job / "config.json").write_text("{}")  # not a trial directory
    (job / "no-result__x").mkdir()  # unfinished trial: no result.json
    (job / "weird__y").mkdir()
    (job / "weird__y" / "result.json").write_text(json.dumps({"other": 1}))  # not a trial

    summary = summarize.summarize([job], dataset, attempts=2)

    assert list(summary["tasks"]) == ["alpha", "beta", "gamma"]
    alpha = summary["tasks"]["alpha"]
    assert (alpha["attempts"], alpha["passed"], alpha["mean_reward"]) == (2, 1, 0.5)
    assert alpha["cost_usd"] == 4.0 and alpha["tokens"] == 2000
    assert alpha["errors"] == ["AgentTimeoutError"] and alpha["seconds"] == [600.0, 600.0]
    beta = summary["tasks"]["beta"]
    assert (beta["attempts"], beta["passed"]) == (1, 0)
    assert (beta["cost_usd"], beta["seconds"]) == (0.0, [0.0])
    gamma = summary["tasks"]["gamma"]
    assert (gamma["attempts"], gamma["passed"], gamma["mean_reward"]) == (0, 0, 0.0)
    overall = summary["overall"]
    assert overall["tasks"] == 3 and overall["tasks_with_trials"] == 2
    assert overall["attempts_run"] == 3 and overall["attempts_passed"] == 1
    assert overall["mean_reward"] == pytest.approx(1 / 6)
    assert overall["tasks_solved_at_least_once"] == 1 and overall["errors"] == 2
    assert overall["cost_usd"] == 4.0 and overall["tokens"] == 2000

    assert summarize.job_attempts(job) == 1  # Harbor leaves out n_attempts at its default

    markdown = summarize.to_markdown(summary)
    assert "**16.7%** (1 of 6 attempts passed, 3 tasks x 2 attempts)" in markdown
    assert "| alpha | 1 | 2 | 4.00 | 10, 10 | AgentTimeoutError |" in markdown
    assert "| gamma | 0 | 0 | 0.00 | - |  |" in markdown


def test_summarize_scores_partial_rewards_over_the_trials_run(tmp_path: Path) -> None:
    """The overall score sums the rewards (a partial one too) like the per-task means, and a
    task with more trials than ``attempts`` is scored over all of them."""
    job = tmp_path / "job"
    assert summarize.summarize([job], None, attempts=0)["overall"]["mean_reward"] == 0.0
    write_trial(job, "alpha", "a1", 1.0, 0.25)
    write_trial(job, "beta", "b1", 0.5, 0.25)
    write_trial(job, "beta", "b2", 0.0, 0.25)
    summary = summarize.summarize([job], None, attempts=1)
    assert list(summary["tasks"]) == ["alpha", "beta"]
    assert summary["tasks"]["beta"]["mean_reward"] == 0.25
    assert summary["overall"]["attempts_scored"] == 3
    assert summary["overall"]["mean_reward"] == pytest.approx(1.5 / 3)
    # no config.json: the largest number of trials of one task
    assert summarize.job_attempts(job) == 2


def test_summarize_rerun_job_replaces_a_task(tmp_path: Path) -> None:
    job = tmp_path / "job"
    rerun = tmp_path / "rerun"
    write_trial(job, "alpha", "a1", 1.0, 1.0)
    write_trial(job, "beta", "b1", None, None, exception="ValueError")
    write_trial(job, "beta", "b2", None, None, exception="ValueError")
    write_trial(rerun, "beta", "b3", 1.0, 3.0)
    write_trial(rerun, "beta", "b4", 0.0, 2.0)
    summary = summarize.summarize([job, rerun], None, attempts=2)
    beta = summary["tasks"]["beta"]
    assert (beta["attempts"], beta["passed"], beta["cost_usd"], beta["errors"]) == (2, 1, 5.0, [])
    assert summary["overall"]["job"] == "job + rerun"
    assert summary["overall"]["attempts_passed"] == 2 and summary["overall"]["errors"] == 0


def test_summarize_cli_writes_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    job = tmp_path / "job"
    write_trial(job, "alpha", "a1", 1.0, 0.25)
    assert summarize.main([str(job), "--attempts", "1"]) == 0
    assert json.loads((job / "summary.json").read_text())["overall"]["attempts_passed"] == 1
    assert (job / "summary.md").read_text().startswith("# job\n")
    assert "**100.0%**" in capsys.readouterr().out
    # without --attempts, the -k the job was launched with (Harbor's config.json)
    (job / "config.json").write_text(json.dumps({"n_attempts": 4}))
    assert summarize.main([str(job)]) == 0
    assert json.loads((job / "summary.json").read_text())["overall"]["attempts_per_task"] == 4
    assert "**25.0%**" in (job / "summary.md").read_text()
    # A reader holding .summary.lock sees one run's pair: the writer waits for it.
    with exclusive_file_lock(job / ".summary.lock"):
        writer = threading.Thread(target=summarize.main, args=([str(job), "--attempts", "1"],))
        writer.start()
        writer.join(timeout=1)
        assert writer.is_alive()
        assert "**25.0%**" in (job / "summary.md").read_text()
        assert json.loads((job / "summary.json").read_text())["overall"]["attempts_per_task"] == 4
    writer.join(timeout=60)
    assert "**100.0%**" in (job / "summary.md").read_text()
    assert json.loads((job / "summary.json").read_text())["overall"]["attempts_per_task"] == 1


def test_harbor_command_for_kiss_agent_and_oracle(tmp_path: Path) -> None:
    parser_args = ["--job-name", "j", "--jobs-dir", str(tmp_path), "-x", "gpu-task",
                   "-x", "other/full-name", "--budget-usd", "12.5", "--home", "/h"]
    with pytest.raises(SystemExit):
        run.main(["--jobs-dir", str(tmp_path)])  # --job-name is required

    cmd = run.harbor_command(run.build_parser().parse_args(parser_args))
    assert cmd[:4] == ["uv", "run", "harbor", "run"]
    assert cmd[cmd.index("-a") + 1] == run.KISS_AGENT
    assert cmd[cmd.index("-m") + 1] == "claude-opus-5-5"
    assert "budget_usd=12.5" in cmd and "home=/h" in cmd
    assert cmd[cmd.index("--cpus") + 1] == "limit" and cmd[cmd.index("--memory") + 1] == "limit"
    excluded = [cmd[i + 1] for i, a in enumerate(cmd) if a == "-x"]
    assert excluded == ["terminal-bench/gpu-task", "other/full-name"]
    # the defaults: highest effort, a reviewer and a reading check of another
    # family than the trial's model, no blind verifier, local Docker
    assert "reasoning_effort=max" in cmd and "reviewer=other" in cmd
    assert "reading_check=other" in cmd and "blind_verifier=none" in cmd
    assert "-e" not in cmd and "-i" not in cmd

    gpu = run.harbor_command(run.build_parser().parse_args([
        "--job-name", "g", "--env", "modal", "-i", "gpu-task", "-i", "org/t",
        "--effort", "", "--reviewer", "none", "--blind-verifier", "claude-haiku-5",
        "--reading-check", "same"]))
    assert gpu[gpu.index("-e") + 1] == "modal"
    # the Modal environment needs Harbor's ``modal`` extra at the installed version
    assert gpu[:5] == ["uv", "run", "--with", f"harbor[modal]=={run.harbor_version()}", "harbor"]
    assert run.harbor_version()[0].isdigit()
    assert [gpu[i + 1] for i, a in enumerate(gpu) if a == "-i"] == [
        "terminal-bench/gpu-task", "org/t"]
    assert "reviewer=none" in gpu and not any(a.startswith("reasoning_effort") for a in gpu)
    assert "blind_verifier=claude-haiku-5" in gpu and "reading_check=same" in gpu
    assert [gpu[i - 1] for i, a in enumerate(gpu) if a.startswith("reading_check=")] == ["--ak"]

    oracle_args = run.build_parser().parse_args(["--job-name", "o", "--agent", "oracle"])
    oracle = run.harbor_command(oracle_args)
    assert "-m" not in oracle and "--ak" not in oracle
    assert oracle[oracle.index("-a") + 1] == "oracle"


@posix_only("CreateProcess resolves only uv.exe on PATH; the fake uv is a sh script")
def test_run_main_launches_oracle_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``main`` runs the built command; a fake ``uv`` on PATH records the argv it received."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    argv_file = tmp_path / "argv"
    (fake_bin / "uv").write_text(
        f"#!/bin/sh\nprintf '%s\\n' \"$@\" > {shlex.quote(str(argv_file))}\nexit 7\n")
    (fake_bin / "uv").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")
    # The KISS agent needs a running daemon: none at all, or a dead one whose endpoint
    # file nothing answers on, stops the launcher before it runs Harbor.
    kiss_args = ["--job-name", "k", "--jobs-dir", str(tmp_path)]
    assert run.main([*kiss_args, "--home", str(tmp_path / "no-home")]) == 2
    stale = tmp_path / "stale-home"
    stale.mkdir()
    stand_in = _RecordingDaemon(mode="drop")
    (stale / daemon.ENDPOINT_FILE).write_text(stand_in.endpoint_file.read_text())
    stand_in.close()
    assert run.main([*kiss_args, "--home", str(stale)]) == 2
    assert not argv_file.exists()

    assert run.main(["--job-name", "o", "--agent", "oracle", "--jobs-dir", str(tmp_path)]) == 7
    argv = argv_file.read_text().splitlines()
    assert argv[:3] == ["run", "harbor", "run"]
    assert "--job-name" in argv and argv[argv.index("-a") + 1] == "oracle"


def test_prepare_home_copies_keys_and_writes_config(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # what Path.home() reads on Windows
    # Without keys in ~/.kiss the private home gets none.
    daemon.prepare_home(tmp_path / "keyless")
    assert not (tmp_path / "keyless" / "api_keys.env").exists()
    # The keys of ~/.kiss are sealed there, with a line added by hand: both are copied,
    # as the plain text that the private daemon seals with keys of its own.
    key_store.write(tmp_path / ".kiss", "export X=1\n")
    with (tmp_path / ".kiss" / "api_keys.env").open("a") as plain:
        plain.write("Y=2\n")
    (tmp_path / ".kiss" / "MODEL_INFO.json").write_text("{}")
    home = tmp_path / "bench-home"
    work_dir = daemon.prepare_home(home)
    assert work_dir == home / "scratch" and (work_dir / ".git").is_dir()
    assert (home / "api_keys.env").read_text() == "export X=1\nY=2\n"
    assert IS_WINDOWS or (home / "api_keys.env").stat().st_mode & 0o777 == 0o600
    assert (home / "MODEL_INFO.json").read_text() == "{}"
    assert not (home / "MY_MODELS.json").exists()
    config = json.loads((home / "config.json").read_text())
    assert config["use_web_browser"] is False and config["use_memory"] is False
    assert config["classify_tasks"] is False and config["work_dir"] == str(work_dir)
    assert "auto_commit_mode" not in config and "is_worktree" not in config
    # A second call keeps the existing copies, repository and settings it does not set.
    (home / "api_keys.env").write_text("X=2\n")
    (home / "config.json").write_text(json.dumps({**config, "custom": 1, "use_memory": True}))
    if not IS_WINDOWS:  # the private catalog is kept without reading the source again
        (tmp_path / ".kiss" / "MODEL_INFO.json").chmod(0)
    assert daemon.prepare_home(home) == work_dir
    assert (home / "api_keys.env").read_text() == "X=2\n"
    config = json.loads((home / "config.json").read_text())
    assert config["custom"] == 1 and config["use_memory"] is False
    (tmp_path / ".kiss" / "MODEL_INFO.json").chmod(0o644)


@posix_only("the gating git is a sh script")
def test_concurrent_prepare_home_initialises_git_once(tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """A second start on a home whose first start is inside ``git init`` waits for it."""
    monkeypatch.setenv("HOME", str(tmp_path))
    real_git = shutil.which("git")
    assert real_git
    fake_bin, inits, release = tmp_path / "bin", tmp_path / "inits", tmp_path / "release"
    fake_bin.mkdir()
    # The held init gives up after 120 s on its own: a test that fails before
    # its release leaves no git waiting for ever.
    (fake_bin / "git").write_text(
        "#!/bin/sh\n"
        f'if [ "$3" = init ]; then echo init >> {shlex.quote(str(inits))}\n'  # git -C <dir> init
        f"  i=0; while [ ! -e {shlex.quote(str(release))} ] && [ $i -lt 2400 ]; do\n"
        "    sleep 0.05; i=$((i + 1)); done; fi\n"
        f'exec {shlex.quote(real_git)} "$@"\n')
    (fake_bin / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")
    home = tmp_path / "bench home"
    heads: list[bool] = []
    workers = [threading.Thread(target=_prepare_into, args=(home, heads), daemon=True)
               for _ in range(2)]
    try:
        workers[0].start()
        # the first start is inside git init, before .git exists
        assert wait_for(inits.exists, timeout=60)
        workers[1].start()
        # unguarded, the second start would find no .git and init as well
        assert wait_for(lambda: _waits_for_lock(workers[1], home / ".prepare_home.lock"),
                        timeout=60)
        assert inits.read_text() == "init\n"
    finally:
        release.touch()
        for worker in workers:
            if worker.is_alive():
                worker.join(timeout=60)
    assert not any(worker.is_alive() for worker in workers)
    assert heads == [True, True] and inits.read_text() == "init\n"


def _waits_for_lock(thread: threading.Thread, lock_path: Path) -> bool:
    """Whether *thread* is in ``lock_exclusive`` for the lock file at *lock_path*."""
    frame = sys._current_frames().get(thread.ident or 0)
    while frame is not None:
        if frame.f_code is lock_exclusive.__code__ and (
                Path(frame.f_locals["target"].name) == lock_path):
            return True
        frame = frame.f_back
    return False


def _prepare_into(home: Path, heads: list[bool]) -> None:
    """Prepare *home*; record whether its scratch repository has a usable HEAD on return."""
    work_dir = daemon.prepare_home(home)
    head = subprocess.run(["git", "-C", str(work_dir), "rev-parse", "HEAD"], capture_output=True)
    heads.append(head.returncode == 0)


def _parent_pid(pid: int) -> int:
    """Return the parent pid of *pid* on Windows.

    The venv's ``python.exe`` there is uv's trampoline, which runs the
    interpreter as a child, so the daemon's own pid is that child's.
    """
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').ParentProcessId"],
        capture_output=True, text=True, check=True, timeout=60,
    ).stdout.strip()
    return int(out)


def test_daemon_runs_no_cron_scheduler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The benchmark daemon neither adopts the user's cron jobs nor seeds the defaults.

    The user's daemon home (``~/.kiss``) holds a scheduled job and is named
    by the ``~/.kiss-web-home`` hand-over marker; a kiss-web daemon started
    from a sibling home would adopt that job and seed the default ones.
    The benchmark daemon must do neither (they would spend money mid-run)
    and must leave the marker alone, so the user's next daemon start does
    not adopt from the benchmark home.
    """
    user_home = tmp_path / ".kiss"
    job = {"id": "abcd1234", "name": "Run the tests", "prompt": "", "command": "pytest -q",
           "schedule": "every 2h", "deliver": "none", "model_name": "", "max_budget": "",
           "work_dir": "", "timeout": "", "enabled": True, "one_shot": False,
           "until_delivered": False, "in_chat": False, "created_at": 1.0,
           "next_run_at": 4e9, "failure_streak": 0}
    use_home(monkeypatch, user_home)
    cron_agent.save_jobs([job])
    marker = tmp_path / ".kiss-web-home"
    marker.write_text(f"{user_home}\n")
    home = tmp_path / ".kiss-tb"
    env = source_pinned_env(HOME=str(tmp_path), USERPROFILE=str(tmp_path))
    env.pop("KISS_HOME", None)
    log = tmp_path / "daemon.log"
    with log.open("w") as log_file:
        proc = subprocess.Popen(
            [sys.executable, "-m", "kiss.benchmarks.terminal_bench.daemon",
             "--home", str(home), "--port", "0"],  # the port the OS picks
            env=env, stdout=subprocess.DEVNULL, stderr=log_file, text=True,
        )
    try:
        # The ready line is logged after the cron decision (the endpoint
        # file is published before it), so it is the milestone to wait for.
        deadline = time.monotonic() + 120
        while proc.poll() is None and time.monotonic() < deadline:
            if "daemon ready: cron scheduler off" in log.read_text():
                break
            time.sleep(0.2)
        assert proc.poll() is None and "daemon ready: cron scheduler off" in log.read_text(), (
            log.read_text())
        daemon_pid = json.loads((home / daemon.ENDPOINT_FILE).read_text())["pid"]
        assert daemon_pid == proc.pid or (IS_WINDOWS and _parent_pid(daemon_pid) == proc.pid), (
            f"endpoint pid {daemon_pid} is not the daemon started as pid {proc.pid}")
        assert not (home / "cron").exists()
        assert cron_agent.load_jobs(strict=True, home=home) == []
        assert marker.read_text() == f"{user_home}\n"
        assert cron_agent.load_jobs() == [job]
    finally:
        proc.terminate()
        proc.wait(timeout=60)
    assert "adopted" not in log.read_text() and "seeded" not in log.read_text()


def test_run_trial_records_daemon_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         refusing_port: int) -> None:
    """Without a daemon the client raises; the trial records the error and no spend."""
    config = {"container": "c0ffee", "workdir": "/app", "prompt": "do it",
              "model": "claude-opus-5-5", "max_budget": 1.0}
    metrics = trial.run_trial(tmp_path, config, tmp_path / "missing.json", threading.Event())
    assert metrics["model"] == "claude-opus-5-5" and metrics["container"] == "c0ffee"
    assert metrics["agent_success"] is False and metrics["cost_usd"] == 0.0
    assert metrics["error"] and metrics["seconds"] >= 0
    assert metrics["review_cost_usd"] == 0.0
    # finish reviews an earlier run logged in the same directory are not charged to
    # this run: only records appended after the run starts count
    # (review_usage(path, since) sums them, see test_coding_sea_evidence_gate)
    (tmp_path / "trajectory.jsonl").write_text(
        'not json\n{"event": "review", "cost_usd": 0.25, "tokens": 1200}\n'
        '{"event": "review", "cost_usd": 0.5, "tokens": 300}\n{"event": "llm_call"}\n')
    metrics = trial.run_trial(tmp_path, config, tmp_path / "missing.json", threading.Event())
    assert metrics["review_cost_usd"] == 0.0
    assert metrics["cost_usd"] == 0.0 and metrics["tokens"] == 0
    # no verified checkpoint was logged by this run: nothing to submit
    assert metrics["submitted"] == "none"
    written = json.loads((tmp_path / "config.json").read_text())
    assert written["prompt"] == "do it" and written["max_budget"] == 1.0
    assert (tmp_path / "sea.py").is_file()
    # a verified checkpoint of a gone container: the restore is attempted and fails closed
    (tmp_path / "trajectory.jsonl").write_text(
        '{"event": "checkpoint", "name": "verified", "verified": true, "exit_code": 0}\n')
    metrics = trial.run_trial(tmp_path, config, tmp_path / "missing.json", threading.Event())
    assert metrics["submitted"] == "none"  # the checkpoint predates this run's offset
    config_path = tmp_path / "config.json"
    # No docker on PATH: the job sweep before the checks must reach no real container.
    monkeypatch.setenv("PATH", "")
    assert coding_sea.submit_best_checkpoint(config_path) == "kept"  # no verifier to run
    bridge = f"exec:http://127.0.0.1:{refusing_port}/"
    config_path.write_text(json.dumps({**config, "container": bridge,
                                       "trajectory": str(tmp_path / "trajectory.jsonl")}))
    assert coding_sea.submit_best_checkpoint(config_path) == "kept"  # unreachable bridge


@posix_only("the fake docker is a sh script")
def test_main_container_reaps_a_hung_docker_lookup(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``docker ps`` that hangs is killed and reaped, on its timeout and on a cancellation."""
    harbor_agent = pytest.importorskip("kiss.benchmarks.terminal_bench.harbor_agent")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    pid_file = tmp_path / "pid"
    (fake_bin / "docker").write_text(
        f"#!/bin/sh\necho $$ > {shlex.quote(str(pid_file))}\nexec sleep 60\n")
    (fake_bin / "docker").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")
    environment = SimpleNamespace(session_id="trial-1")

    # Long enough for a loaded host to start the fake and have it write its pid.
    monkeypatch.setattr(harbor_agent, "DOCKER_PS_TIMEOUT_S", 3)
    with pytest.raises(TimeoutError):
        asyncio.run(harbor_agent.main_container(environment))
    with pytest.raises(ProcessLookupError):  # gone, not a zombie
        os.kill(int(pid_file.read_text()), 0)

    monkeypatch.setattr(harbor_agent, "DOCKER_PS_TIMEOUT_S", 60)
    pid_file.unlink()

    async def cancelled_lookup() -> None:
        lookup = asyncio.ensure_future(harbor_agent.main_container(environment))
        try:
            async with asyncio.timeout(60):
                while not pid_file.exists() or not pid_file.read_text().strip():
                    if lookup.done():  # it failed before the fake started: say why
                        lookup.result()
                        pytest.fail("the lookup ended without running docker")
                    await asyncio.sleep(0.02)
        except BaseException:
            lookup.cancel()
            await asyncio.gather(lookup, return_exceptions=True)
            raise
        lookup.cancel()
        for _ in range(3):  # the lookup reaches its cleanup wait ...
            await asyncio.sleep(0)
        assert lookup.cancel()  # ... and is cancelled again there
        with pytest.raises(asyncio.CancelledError):
            await lookup
        with pytest.raises(ProcessLookupError):  # reaped before the lookup returned
            os.kill(int(pid_file.read_text()), 0)

    asyncio.run(cancelled_lookup())


def test_harbor_agent_declares_name_version_and_options() -> None:
    harbor_agent = pytest.importorskip("kiss.benchmarks.terminal_bench.harbor_agent")
    agent = harbor_agent.SeaHarborAgent(logs_dir=Path("/tmp/x"), model_name="m",
                                        budget_usd="3", home="/h")
    assert harbor_agent.SeaHarborAgent.name() == "kiss-sorcar"
    assert agent.version() == harbor_agent.AGENT_VERSION == "2026.11.04"
    assert agent.options.budget_usd == 3.0 and agent.options.home == "/h"
    assert agent.capabilities.skills is True and agent.capabilities.mcp_servers is True
    from harbor.models.task.config import MCPServerConfig  # type: ignore[import-untyped]

    assert harbor_agent.mcp_note([]) == ""
    note = harbor_agent.mcp_note([
        MCPServerConfig(name="playwright", transport="sse", url="http://playwright-mcp:3080/sse"),
        MCPServerConfig(name="fs", transport="stdio", command="npx", args=["server-fs", "/app"]),
    ])
    assert "- playwright (transport sse): http://playwright-mcp:3080/sse" in note
    assert "- fs (transport stdio): npx server-fs /app" in note
    spaced = harbor_agent.mcp_note([
        MCPServerConfig(name="s", transport="stdio", command="node", args=["/my dir/s.js"])])
    assert "- s (transport stdio): node '/my dir/s.js'" in spaced
    skills = asyncio.run(harbor_agent.skills_note(_FindEnvironment(), "/skills"))
    assert skills.endswith("\n- /skills/my skill/SKILL.md\n- /skills/z/SKILL.md")
    defaults = harbor_agent.SeaHarborAgent(logs_dir=Path("/tmp/x"), model_name="m")
    assert defaults.options.home == str(daemon.DEFAULT_HOME)
    assert defaults.options.finish_gate is True and defaults.options.budget_usd == 100.0
    assert defaults.options.reviewer == harbor_agent.OTHER_FAMILY == "other"
    assert defaults.options.reading_check == harbor_agent.OTHER_FAMILY
    assert defaults.options.blind_verifier == harbor_agent.NO_REVIEW == "none"
    assert defaults.options.reasoning_effort == ""
    gated_off = harbor_agent.SeaHarborAgent(logs_dir=Path("/tmp/x"), model_name="m",
                                            finish_gate="false", reviewer="none",
                                            blind_verifier="none", reading_check="none",
                                            reasoning_effort="max")
    assert gated_off.options.finish_gate is False
    assert gated_off.options.reviewer == "none" and gated_off.options.reasoning_effort == "max"
    assert gated_off.options.blind_verifier == "none" and gated_off.options.reading_check == "none"


def test_vanilla_agent_options_and_daemon_failure(tmp_path: Path) -> None:
    """The vanilla agent's defaults, and a trial without a daemon records the error."""
    vanilla = pytest.importorskip("kiss.benchmarks.terminal_bench.vanilla_agent")
    agent = vanilla.VanillaSorcarAgent(logs_dir=tmp_path, model_name="m", budget_usd="3")
    assert vanilla.VanillaSorcarAgent.name() == "kiss-sorcar-vanilla"
    assert agent.version() == vanilla.AGENT_VERSION
    assert agent.options.budget_usd == 3.0 and agent.options.home == str(daemon.DEFAULT_HOME)
    metrics = vanilla.run_vanilla_trial("do it", "c0ffee", "m", 1.0,
                                        tmp_path / "missing.json", threading.Event())
    assert metrics["agent_success"] is False and metrics["cost_usd"] == 0.0
    assert metrics["container"] == "c0ffee" and metrics["error"]
    from harbor.models.agent.context import AgentContext  # type: ignore[import-untyped]

    context = AgentContext()
    trial.record_metrics(context, tmp_path, metrics)
    assert context.cost_usd == 0.0 and context.metadata == metrics
    assert json.loads((tmp_path / "result.json").read_text())["error"] == metrics["error"]


class _SpendThenDropDaemon(_RecordingDaemon):
    """A local-WSS daemon stand-in that reports spend for the run, then drops the connection."""

    async def _handle(self, ws: ServerConnection) -> None:
        run_cmd = json.loads(await ws.recv())
        if run_cmd.get("type") == "run":  # not the client's later ``resumeSession`` question
            self.run_cmd = run_cmd
        tab_id = run_cmd.get("tabId", "")
        await ws.send(json.dumps({"type": "status", "running": True, "tabId": tab_id}))
        await ws.send(json.dumps({"type": "usage_info", "tabId": tab_id, "cost": "$1.2500",
                                  "total_tokens": 1234, "step_count": 7}))


def test_vanilla_trial_sends_its_restrictions_and_keeps_the_spend_of_a_lost_run() -> None:
    """The run command carries the model, the container and the tool restrictions; a
    connection the daemon drops mid-run is recorded with the spend reported so far."""
    vanilla = pytest.importorskip("kiss.benchmarks.terminal_bench.vanilla_agent")
    stand_in = _SpendThenDropDaemon(mode="drop")
    try:
        metrics = vanilla.run_vanilla_trial("do it", "c0ffee", "m", 2.0,
                                            stand_in.endpoint_file, threading.Event())
    finally:
        stand_in.close()
    assert stand_in.run_cmd is not None
    assert stand_in.run_cmd["prompt"] == "do it" and not stand_in.run_cmd["seaPath"]
    sent = {key: stand_in.run_cmd[field] for key, field in SETTING_FIELDS.items()}
    assert sent["model"] == "m" and sent["max_budget"] == 2.0
    assert sent["docker_image"] == "container:c0ffee"
    assert sent["tool_profile"] == vanilla.TOOL_PROFILE == "shell+edit+agents+control"
    assert sent["use_web_tools"] is False and sent["use_memory"] is False
    assert sent["auto_classify"] is False
    assert metrics["error"].startswith("ConnectionLostError") and metrics["agent_success"] is False
    assert metrics["cost_usd"] == 1.25 and metrics["tokens"] == 1234 and metrics["steps"] == 7


def test_sea_trial_of_a_lost_run_keeps_its_spend_and_restores_nothing(tmp_path: Path) -> None:
    """A lost connection whose run the daemon cannot say is over keeps the spend so far, and
    no checkpoint is restored under a task that may still be writing the work tree."""
    (tmp_path / "trajectory.jsonl").write_text("")
    config = {"container": "c0ffee", "workdir": "/app", "prompt": "do it",
              "model": "claude-opus-5-5", "max_budget": 1.0}
    stand_in = _SpendThenDropDaemon(mode="drop")
    try:
        metrics = trial.run_trial(tmp_path, config, stand_in.endpoint_file, threading.Event())
    finally:
        stand_in.close()
    assert metrics["error"].startswith("ConnectionLostError") and metrics["cost_usd"] == 1.25
    assert metrics["submitted"] == "none: the task may still be running"


def _report_once_cancelled(cancel: threading.Event, confirmed: threading.Event) -> dict[str, Any]:
    """A trial body: wait for *cancel* and the stop's *confirmed*, then report the spend and
    the thread it ran on."""
    assert cancel.wait(60) and confirmed.wait(60)
    return {"cost_usd": 0.5, "thread": threading.current_thread().name}


def test_stopped_trial_records_its_spend_through_a_second_cancellation() -> None:
    """Trials run on threads of their own; a cancelled agent's wait for the stopped trial
    absorbs a further cancellation and returns the trial's metrics."""

    cancel, confirmed = threading.Event(), threading.Event()

    async def main() -> dict[str, Any]:
        job = trial.in_trial_thread(_report_once_cancelled, cancel, confirmed)
        waiter = asyncio.ensure_future(trial.stopped_metrics(job, cancel))
        async with asyncio.timeout(60):
            while not cancel.is_set():  # the waiter stopped the trial and waits for it
                await asyncio.sleep(0.01)
        assert waiter.cancel()  # Harbor cancels again while the stop is confirmed
        confirmed.set()
        async with asyncio.timeout(60):
            return await waiter

    try:
        metrics = asyncio.run(main())
    finally:
        confirmed.set()  # the trial thread never outlives a failed test
    assert metrics["cost_usd"] == 0.5 and metrics["thread"].startswith("kiss-trial")


def _wait_with_peers(started: list[int], release: threading.Event) -> int:
    """A trial body: count itself started, then block until *release*."""
    started.append(1)
    assert release.wait(60)
    return 1


def test_every_admitted_trial_starts_while_its_peers_still_run() -> None:
    """More trials than the loop's default pool can run at once all reach the daemon at once."""
    pool_cap = 4
    trials = 4 * pool_cap

    async def main() -> int:
        # A default pool of a known cap stands for any pool a trial might queue on.
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(pool_cap))
        started: list[int] = []
        release = threading.Event()
        jobs: list[asyncio.Future[int]] = []
        try:
            for _ in range(trials):
                jobs.append(trial.in_trial_thread(_wait_with_peers, started, release))
            assert wait_for(lambda: len(started) == trials, timeout=60)  # none waits for a peer
        finally:
            release.set()
            async with asyncio.timeout(60):
                ended = await asyncio.gather(*jobs, return_exceptions=True)
        return sum(ended)  # type: ignore[arg-type]

    assert asyncio.run(main()) == trials


class _FindEnvironment:
    """An environment whose ``find`` lists two skills, one with a space in its path."""

    async def exec(self, command: str, timeout_sec: int | None = None) -> Any:
        return SimpleNamespace(stdout="/skills/my skill/SKILL.md\n/skills/z/SKILL.md\n",
                               return_code=0)


def test_daemon_module_help_runs() -> None:
    out = subprocess.run([sys.executable, "-m", "kiss.benchmarks.terminal_bench.daemon", "--help"],
                         capture_output=True, text=True, check=True, timeout=120,
                         env=source_pinned_env())
    assert "--home" in out.stdout and "--port" in out.stdout
