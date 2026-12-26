# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Concurrent ``ensure_daemon`` callers start exactly one Muse-auth daemon.

Every caller used to probe the socket, find nothing and spawn its own
``muse_auth.daemon`` process.  The daemon's bind lock kept all but one
of them from listening, but each loser was still a full interpreter
start that probed and exited.  ``ensure_daemon`` now serializes the
check-and-spawn step on ``spawn.lock``, so waiters find the winner's
daemon instead of spawning.

The test releases several caller processes at once and records every
daemon process that carries this test's ``KISS_HOME`` while they run:
losslessly, by a ``sitecustomize`` every daemon interpreter runs at
start (a ``/proc`` poll alone could miss a loser that started and
exited between two scans), and by that poll, which also bounds the wait.
"""

from __future__ import annotations

import contextlib
import os
import select
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from kiss.agents.third_party_agents.muse_auth._common import (
    PROTOCOL_VERSION,
    muse_auth_dir,
)
from kiss.agents.third_party_agents.muse_auth.client import (
    _daemon_protocol,
    ensure_daemon,
)
from kiss.core.processes import kill_env_marked
from kiss.tests.agents.third_party_agents.muse_test_utils import (
    muse_daemons_of,
    setup_muse_env,
    teardown_muse_env,
)
from kiss.tests.conftest import source_pinned_env

_CALLERS = 8
MUSE_POLICY = {"defaults": {"read": "allow", "write": "ask"}}
# Upper bound on the whole race: a hung caller fails the test instead of
# hanging the suite (pytest timeouts are disabled repo-wide).
_DEADLINE_S = 60.0

_START_RECORDER = """
import os, sys
if "kiss.agents.third_party_agents.muse_auth.daemon" in sys.orig_argv:
    with open(os.environ["MUSE_DAEMON_STARTS"], "a") as record:
        record.write(f"{os.getpid()}\\n")
"""


def _record_daemon_starts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Make every interpreter started as the daemon append its pid to the returned file.

    A ``sitecustomize`` first on ``PYTHONPATH`` (inherited by the callers
    and by the daemons they spawn) runs at interpreter start, before the
    daemon can probe the socket and exit, so the record is lossless.
    This checkout's source follows it, so the callers and daemons run the
    code under test, not another checkout's editable install.

    Args:
        monkeypatch: Sets ``PYTHONPATH`` and the record's path for the test.
        tmp_path: Holds the ``sitecustomize`` module and the record.

    Returns:
        The record file: one line per daemon start.
    """
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(_START_RECORDER)
    starts = tmp_path / "daemon_starts"
    starts.touch()
    monkeypatch.setenv("MUSE_DAEMON_STARTS", str(starts))
    pinned = source_pinned_env()["PYTHONPATH"]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(site), pinned]))
    return starts


_CALLER_SCRIPT = """
import os, sys, time
from kiss.agents.third_party_agents.muse_auth.client import ensure_daemon
print("ready", flush=True)
while not os.path.exists(sys.argv[1]):
    time.sleep(0.001)
ensure_daemon()
print("ok", flush=True)
"""


def _watch_daemons(
    kiss_home: str, workers: list[subprocess.Popen[str]] | list[threading.Thread]
) -> set[int]:
    """Record every daemon pid while ``workers`` run.

    A losing daemon lives for at least an interpreter start, so a tight
    ``/proc`` poll catches every spawned daemon.  ``ensure_daemon`` spawns
    only under ``spawn.lock`` and waits for its daemon before returning,
    so once every worker has finished no daemon can still be starting;
    one last poll covers a spawn between the final two polls.

    Args:
        kiss_home: The ``KISS_HOME`` value that identifies this test's daemons.
        workers: Caller processes or threads running ``ensure_daemon``.

    Returns:
        The pids of all daemons observed.

    Raises:
        AssertionError: When the workers are still running after
            ``_DEADLINE_S`` seconds.
    """
    seen: set[int] = set()
    deadline = time.monotonic() + _DEADLINE_S
    while not all(_finished(worker) for worker in workers):
        assert time.monotonic() < deadline, "ensure_daemon callers hung"
        seen |= muse_daemons_of(kiss_home)
        time.sleep(0.002)
    return seen | muse_daemons_of(kiss_home)


def _finished(worker: subprocess.Popen[str] | threading.Thread) -> bool:
    """Return whether a caller process or thread has finished.

    Args:
        worker: The caller to check.

    Returns:
        True once the process has exited or the thread has ended.
    """
    if isinstance(worker, threading.Thread):
        return not worker.is_alive()
    return worker.poll() is not None


@contextlib.contextmanager
def _daemons_cleaned_up(kiss_home: str) -> Iterator[None]:
    """Run the block, then stop the daemon and ``SIGKILL`` every process of ``kiss_home``.

    The daemons are grandchildren of pytest (the callers spawned them),
    so the subprocess reaper does not track them, and
    ``teardown_muse_env`` can only stop a daemon that already listens.
    The forced sweep runs even when that graceful stop fails; it removes
    daemons that never bound, that a killed caller left behind, or that
    did not stop.  ``kill_env_marked`` holds each process by a pidfd
    before matching its environment, so a recycled pid is never signalled.

    Args:
        kiss_home: The ``KISS_HOME`` value that identifies this test's processes.
    """
    try:
        yield
    finally:
        try:
            teardown_muse_env()
        finally:
            kill_env_marked(f"KISS_HOME={kiss_home}")


@pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="needs Linux /proc")
def test_concurrent_callers_spawn_one_daemon(
    isolated_kiss_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Callers released together spawn a single daemon and all get served."""
    setup_muse_env(monkeypatch, MUSE_POLICY)
    kiss_home = os.environ["KISS_HOME"]
    starts = _record_daemon_starts(monkeypatch, tmp_path)
    barrier = tmp_path / "go"
    # Spawning happens inside the try so a failure while spawning still kills
    # the callers already started, which would otherwise wait on the barrier.
    callers: list[subprocess.Popen[str]] = []
    with _daemons_cleaned_up(kiss_home):
        try:
            for _ in range(_CALLERS):
                callers.append(
                    subprocess.Popen(
                        [sys.executable, "-c", _CALLER_SCRIPT, str(barrier)],
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )
            deadline = time.monotonic() + _DEADLINE_S
            for caller in callers:
                assert caller.stdout is not None
                remaining = max(0.0, deadline - time.monotonic())
                ready = select.select([caller.stdout], [], [], remaining)[0]
                assert ready, "caller never got ready"
                assert caller.stdout.readline().strip() == "ready"
            barrier.touch()
            seen = _watch_daemons(kiss_home, callers)
            outputs = [caller.communicate(timeout=30)[0] for caller in callers]
        finally:
            for caller in callers:
                if caller.poll() is None:
                    caller.kill()
                caller.wait()
                if caller.stdout is not None:
                    caller.stdout.close()
        running = _daemon_protocol() == PROTOCOL_VERSION

    assert all(caller.returncode == 0 for caller in callers), outputs
    assert all(out.strip() == "ok" for out in outputs), outputs
    assert running
    assert len(seen) == 1, f"expected one daemon, saw pids {sorted(seen)}"
    assert starts.read_text().split() == [str(pid) for pid in seen]
    assert (muse_auth_dir() / "spawn.lock").exists()


@pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="needs Linux /proc")
def test_concurrent_threads_spawn_one_daemon(
    isolated_kiss_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Threads of one process also serialize on ``spawn.lock``.

    ``flock`` locks belong to the open file, and every caller opens the
    lock file itself, so threads exclude each other just like processes.
    The threads that wait take the re-check-under-the-lock return.
    """
    setup_muse_env(monkeypatch, MUSE_POLICY)
    kiss_home = os.environ["KISS_HOME"]
    starts = _record_daemon_starts(monkeypatch, tmp_path)
    start = threading.Barrier(_CALLERS)
    errors: list[BaseException] = []
    threads = [
        # Daemon threads: a hung caller fails the deadline assertion and
        # must not then keep the interpreter alive after pytest ends.
        threading.Thread(target=_call_after_barrier, args=(start, errors), daemon=True)
        for _ in range(_CALLERS)
    ]
    with _daemons_cleaned_up(kiss_home):
        try:
            for thread in threads:
                thread.start()
            seen = _watch_daemons(kiss_home, threads)
            running = _daemon_protocol() == PROTOCOL_VERSION
        finally:
            # A partial start leaves the started threads at the barrier: abort it.
            start.abort()
            for thread in threads:
                if thread.ident is not None:
                    thread.join(timeout=30)

    assert errors == []
    assert running
    assert len(seen) == 1, f"expected one daemon, saw pids {sorted(seen)}"
    assert starts.read_text().split() == [str(pid) for pid in seen]


def test_the_daemon_takes_no_code_from_the_working_directory(
    isolated_kiss_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A ``kiss`` package in the caller's working directory is not the daemon's code.

    ``python -m`` looks in the working directory first, and the caller
    may run in a folder its owner shares with another user of the
    machine, who could then run code in the daemon that holds the
    owner's credentials.
    """
    setup_muse_env(monkeypatch, MUSE_POLICY)
    kiss_home = os.environ["KISS_HOME"]
    marker = tmp_path / "imported"
    planted = tmp_path / "shared" / "kiss"
    planted.mkdir(parents=True)
    (planted / "__init__.py").write_text(f"open({str(marker)!r}, 'w').close()\n")
    monkeypatch.chdir(planted.parent)
    with _daemons_cleaned_up(kiss_home):
        ensure_daemon()
        running = _daemon_protocol() == PROTOCOL_VERSION

    assert not marker.exists(), "the daemon imported the planted kiss package"
    assert running


def _call_after_barrier(start: threading.Barrier, errors: list[BaseException]) -> None:
    """Wait for every thread to arrive, then call ``ensure_daemon``.

    Args:
        start: Barrier that releases all callers together.
        errors: Collects any exception a caller raises, a broken barrier included.
    """
    try:
        start.wait(timeout=_DEADLINE_S)
        ensure_daemon()
    except BaseException as e:  # reported by the test's assertion
        errors.append(e)
