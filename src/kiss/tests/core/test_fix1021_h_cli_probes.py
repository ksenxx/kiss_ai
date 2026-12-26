# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit H fixes: the CLI auth probes are bounded, and the Codex child
environment is built from one reading of the subscription switch.

F1/F2 -- ``claude_auth_status`` and ``codex_auth_status`` run the CLI
through :func:`kiss.core.processes.run_process_group`: a CLI that hangs
past the timeout is killed with its whole process group (so a grandchild
holding the pipes dies too) and reaped with a bounded wait.  A stand-in
``claude`` / ``codex`` on a temporary PATH spawns a grandchild that
inherits the output pipes and sleeps for a minute; the probe must still
return within the timeout plus a small grace, and the grandchild must be
gone.  Before the fix the Claude probe was a plain ``subprocess.run``,
whose timeout kills the direct child only: the grandchild lived on.

F2 (detached) -- a grandchild that moved into its own session is beyond
the group's reach and keeps the pipes open.  The probe must still return
once the stand-in itself is reaped: ``subprocess.run`` parked until the
grandchild closed the pipes, a minute later.  The test then releases
that grandchild (every grandchild waits on a release file).

Stop -- ``run_process_group`` kills the child on *any* exception raised
while it waits, not only on the timeout: a Stop (KeyboardInterrupt, an
injected exception) that landed in the wait used to propagate with the
child still running.  The ``between_slices`` callback raises once the
sleeping child is up; the exception propagates and the child is dead
and reaped.

F3 -- ``codex_cli_env`` read ``DEFAULT_CONFIG.codex_use_subscription``
twice; a settings save flipping it between the reads produced an
environment with the API key variables kept *and* ``CODEX_ACCESS_TOKEN``
added.  A thread flips the switch while the environment is built in a
loop; no environment may hold both.

Liveness is judged by *termination*, not by ``pid_alive``: a killed
grandchild is a zombie until its new parent waits for it, and under a
``PR_SET_CHILD_SUBREAPER`` ancestor that never does, ``os.kill(pid, 0)``
reports it alive forever.  Each probe runs in a throwaway Python process
that, on Linux, makes itself the subreaper: every orphan of the probe,
including a grandchild the timeout killed before anyone recorded its
pid, becomes that process's child, and it reaps all of its children,
bounded, before it reports.
"""

import json
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.core.config import DEFAULT_CONFIG
from kiss.core.models.codex_model import codex_cli_env
from kiss.core.processes import pid_alive, run_process_group
from kiss.tests.conftest import install_cli_script, posix_only

# The probe's first timeout; the grandchild sleeps 60 s.  A loaded machine may
# need longer than this to start the stand-in's two Pythons (0.5 s was not
# enough on any, 2 s not on a Windows box running the whole suite): the timeout
# then kills the stand-in before it has a grandchild, and the probe is repeated
# with twice the time, up to MAX_PROBE_TIMEOUT.
PROBE_TIMEOUT = 2.0
MAX_PROBE_TIMEOUT = 16.0
# Slack for the kill and the reap of the stand-in after the timeout.
RETURN_GRACE = 2.0
# A killed grandchild is a zombie until its new parent reaps it; a released
# one exits within a poll.
REAP_WAIT = 3.0
# The probe process's whole run: every attempt, the checks and the reaping.
RUNNER_TIMEOUT = 120.0

# The stand-in CLI: starts a grandchild that inherits stdout/stderr,
# records the grandchild's pid, and waits for it (so the stand-in
# itself never answers the probe).  ``detached`` moves the grandchild
# into its own session, out of the stand-in's process group.
_HANGING_CLI = """#!/usr/bin/env python3
import pathlib, subprocess, sys
child = subprocess.Popen([sys.executable, "-c", {grandchild!r}], start_new_session={detached!r})
pathlib.Path({pid_path!r}).write_text(str(child.pid))
child.wait()
"""

# The grandchild runs until the probe process creates the release file, at
# most 60 s: nothing ever signals a pid.
_GRANDCHILD = (
    "import pathlib, time\n"
    "deadline = time.monotonic() + 60\n"
    "while time.monotonic() < deadline and not pathlib.Path({release!r}).exists():\n"
    "    time.sleep(0.05)\n"
)

# The probe process: argv is the CLI name, the stand-in's bin dir, the
# grandchild pid file, the release file, "detached" or "", and the report
# file.  It probes with a doubling timeout until the stand-in recorded its
# grandchild, checks that grandchild, releases every grandchild and reaps
# all of its children (on Linux every orphan below it is one), then writes
# a JSON report for the test to assert on.
_PROBE_RUNNER = """
import ctypes, json, os, sys, time
from pathlib import Path

from kiss.core.config import DEFAULT_CONFIG
from kiss.core.models import codex_model
from kiss.core.models.claude_code_model import claude_auth_status
from kiss.core.processes import pid_alive

name, bin_dir, pid_file, release, detached, report = sys.argv[1:7]
if sys.platform == "linux":
    ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)  # PR_SET_CHILD_SUBREAPER
os.environ["PATH"] = bin_dir + os.pathsep + os.environ["PATH"]
DEFAULT_CONFIG.claude_code_use_subscription = True
codex_model._UI_CANDIDATE_PATHS = ()
probe = claude_auth_status if name == "claude" else codex_model.codex_auth_status


def terminated(pid):
    if not pid_alive(pid):
        return True
    try:
        with open(f"/proc/{{pid}}/stat") as stat:  # Linux; elsewhere a zombie reads as alive
            return stat.read().rpartition(")")[2].split()[0] == "Z"
    except OSError:
        return False


def reap_all(deadline):
    if sys.platform == "win32":
        return True  # no orphan is adopted there; a released grandchild exits on its own
    while True:
        try:
            if os.waitpid(-1, os.WNOHANG)[0]:
                continue
        except ChildProcessError:
            return True
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)


out = {{"attempts": []}}
try:
    timeout = {first_timeout!r}
    while True:
        started = time.monotonic()
        out["status"] = probe(timeout)
        out["attempts"].append([timeout, time.monotonic() - started])
        if Path(pid_file).exists() and Path(pid_file).read_text():
            break
        if timeout >= {max_timeout!r}:
            break
        timeout *= 2
    if Path(pid_file).exists() and Path(pid_file).read_text():
        pid = int(Path(pid_file).read_text())
        if detached:
            out["grandchild_alive"] = pid_alive(pid)
        else:
            deadline = time.monotonic() + {reap_wait!r}
            while not terminated(pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            out["grandchild_alive"] = not terminated(pid)
finally:
    Path(release).touch()
    out["all_reaped"] = reap_all(time.monotonic() + {reap_wait!r})
    Path(report).write_text(json.dumps(out))
"""


def _probe_with_hanging_cli(name: str, tmp_path: Path, detached: bool = False) -> dict[str, Any]:
    """Probe *name* against a hanging stand-in; assert it is bounded and leaves nothing behind."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pid_path = tmp_path / "grandchild.pid"
    release_path = tmp_path / "release"
    report_path = tmp_path / "report.json"
    grandchild = _GRANDCHILD.format(release=str(release_path))
    source = _HANGING_CLI.format(grandchild=grandchild, pid_path=str(pid_path), detached=detached)
    install_cli_script(bin_dir / name, source)
    runner = _PROBE_RUNNER.format(
        first_timeout=PROBE_TIMEOUT, max_timeout=MAX_PROBE_TIMEOUT, reap_wait=REAP_WAIT
    )
    args = [name, str(bin_dir), str(pid_path), str(release_path), "detached" if detached else ""]
    done = subprocess.run(
        [sys.executable, "-c", runner, *args, str(report_path)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=RUNNER_TIMEOUT,
    )
    assert done.returncode == 0, done.stderr
    report = json.loads(report_path.read_text())
    for timeout, elapsed in report["attempts"]:
        assert elapsed < timeout + RETURN_GRACE, f"probe took {elapsed:.2f}s"
    assert "grandchild_alive" in report, "the stand-in never recorded its grandchild"
    if detached:
        assert report["grandchild_alive"], "a detached grandchild is beyond the group"
    else:
        assert not report["grandchild_alive"], "the grandchild holding the pipes survived"
    assert report["all_reaped"], "a grandchild of the probe was left unreaped"
    status: dict[str, Any] = report["status"]
    assert status["installed"] is True
    assert "error" in status
    return status


def test_claude_auth_status_kills_the_grandchild_holding_the_pipes(tmp_path: Path) -> None:
    """F1: the Claude probe returns within its timeout and its whole group is gone."""
    status = _probe_with_hanging_cli("claude", tmp_path)
    assert "failed" in status["error"]
    assert "timed out" in status["error"]


def test_codex_auth_status_kills_the_grandchild_holding_the_pipes(tmp_path: Path) -> None:
    """F2: the Codex probe returns within its timeout and its whole group is gone."""
    status = _probe_with_hanging_cli("codex", tmp_path)
    assert "timed out" in status["error"]


@posix_only("start_new_session moves the grandchild out of the group")
def test_codex_auth_status_returns_while_a_detached_grandchild_holds_the_pipes(
    tmp_path: Path,
) -> None:
    """F2 (detached): the probe does not wait for pipes a grandchild outside the group keeps."""
    status = _probe_with_hanging_cli("codex", tmp_path, detached=True)
    assert "timed out" in status["error"]


class _StopError(Exception):
    """Stands in for the exception a Stop raises in a waiting task thread."""


class _StopOnceReady:
    """``between_slices`` callback: raises a Stop once the child has published its pid."""

    def __init__(self, pid_path: Path) -> None:
        self.pid_path = pid_path
        self.raised_at = 0.0

    def __call__(self) -> None:
        if self.pid_path.exists():  # published by a rename: complete once it exists
            self.raised_at = time.monotonic()
            raise _StopError


@posix_only("the reaped child's pid is checked with POSIX semantics")
def test_run_process_group_kills_the_child_when_its_wait_is_interrupted(tmp_path: Path) -> None:
    """Stop: an exception raised while the call waits leaves no running child behind.

    The Stop is raised only once the child is up and waiting, so the
    interruption always lands in the wait under test, never in the spawn.
    """
    pid_path = tmp_path / "child.pid"
    program = (
        "import os, pathlib, time\n"
        f"staged = pathlib.Path({str(pid_path) + '.tmp'!r})\n"
        "staged.write_text(str(os.getpid()))\n"
        f"staged.replace({str(pid_path)!r})\n"
        "time.sleep(60)\n"
    )
    stop = _StopOnceReady(pid_path)
    # run_process_group owns the child on every path: it returns or raises
    # only once the child is reaped, so nothing is left to kill here.
    with pytest.raises(_StopError):
        run_process_group([sys.executable, "-c", program], timeout=30, between_slices=stop)
    elapsed = time.monotonic() - stop.raised_at
    assert elapsed < RETURN_GRACE, f"the teardown took {elapsed:.2f}s"
    assert not pid_alive(int(pid_path.read_text())), "the child outlived the interrupted wait"


@pytest.fixture
def switch_flipper(monkeypatch: pytest.MonkeyPatch) -> Iterator[threading.Event]:
    """A thread flipping ``codex_use_subscription`` as fast as it can until the event is set."""
    stop = threading.Event()

    def flip() -> None:
        while not stop.is_set():
            DEFAULT_CONFIG.codex_use_subscription = not DEFAULT_CONFIG.codex_use_subscription

    monkeypatch.setattr(DEFAULT_CONFIG, "codex_use_subscription", True)
    thread = threading.Thread(target=flip, name="switch-flipper", daemon=True)
    thread.start()
    try:
        yield stop
    finally:
        stop.set()
        thread.join(timeout=5)


def test_codex_cli_env_never_mixes_key_and_token_while_the_switch_flips(
    switch_flipper: threading.Event, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F3: one reading of the switch per build -- keys or token, never both."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setenv("CODEX_API_KEY", "sk-codex-test")
    monkeypatch.delenv("CODEX_ACCESS_TOKEN", raising=False)
    monkeypatch.setattr(DEFAULT_CONFIG, "CODEX_ACCESS_TOKEN", "codex-token-panel")
    deadline = time.monotonic() + 1.5
    seen_on = seen_off = False
    while time.monotonic() < deadline:
        env = codex_cli_env()
        has_key = "CODEX_API_KEY" in env or "OPENAI_API_KEY" in env
        has_token = "CODEX_ACCESS_TOKEN" in env
        assert not (has_key and has_token), "environment built from two switch states"
        assert has_key or has_token, "environment has neither credential"
        seen_on |= has_token
        seen_off |= has_key
    switch_flipper.set()
    assert seen_on and seen_off, "the flipper never exposed both states"
