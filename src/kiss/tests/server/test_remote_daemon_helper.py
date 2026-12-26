# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the :mod:`kiss.tests.remote_daemon` helper itself.

The helper starts a real second daemon in a subprocess; these tests
check that the parent learns the port from the child's own endpoint
record (not from a stale one left by an earlier daemon of the same
home), that a child dying before it seeds the database is reported,
that a child which does not start is reaped by the helper and that the
helper cannot be imported by a script that runs on a real KISS home.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

from kiss.agents.sorcar import local_endpoint
from kiss.tests.remote_daemon import _STDERR_FILE, start_remote_daemon


def test_port_comes_from_the_child_endpoint_record(tmp_path: Path) -> None:
    """A stale endpoint file of another pid is ignored; the child's own port is used."""
    home = tmp_path / "home"
    home.mkdir()
    stale = home / local_endpoint.LOCAL_ENDPOINT_FILE
    stale.write_text(json.dumps(
        {"url": "wss://127.0.0.1:1/ws", "token": "stale", "ca": None, "pid": 1},
    ))
    remote = start_remote_daemon(home, password="pw", timeout=60)
    try:
        assert remote.port != 1
        assert remote.url == f"https://127.0.0.1:{remote.port}"
        endpoint = local_endpoint.read_endpoint(stale)
        assert endpoint is not None
        # The daemon's own pid; on Windows Popen.pid is the venv launcher's.
        assert endpoint.pid == remote.pid
        if os.name != "nt":
            assert remote.pid == remote.process.pid
        assert endpoint.url == f"ws://127.0.0.1:{remote.port}/ws"
        with socket.create_connection(("127.0.0.1", remote.port), timeout=5):
            pass
    finally:
        remote.stop()
    assert remote.process.poll() is not None


def test_import_is_refused_outside_a_test_home() -> None:
    """A script whose ``KISS_HOME`` is not under the temp directory cannot import the helper.

    A probe script copied a test's set-up, imported the helper, ran
    ``save_machines([])`` and wiped the machines list of the daemon it
    ran on: the import now fails before such a script reaches that line.
    """
    script = (
        "import kiss.tests.remote_daemon\n"
        "import kiss.agents.sorcar.machines as mach\n"
        "mach.save_machines([])\n"
    )
    real_home = Path("/kiss-home-that-is-not-a-test-home")
    # ``-O`` too: the check is raised, not asserted.
    for flags in ([], ["-O"]):
        refused = subprocess.run(
            [sys.executable, *flags, "-c", script],
            env=dict(os.environ, KISS_HOME=str(real_home)), capture_output=True, text=True,
            timeout=120,
        )
        assert refused.returncode == 1, flags
        assert f"{real_home} is not a test home" in refused.stderr
        assert not real_home.exists()
    # Under the temp directory itself: ``tmp_path`` is not when ``--basetemp`` moves it.
    test_home = Path(tempfile.mkdtemp()) / "home"
    allowed = subprocess.run(
        [sys.executable, "-c", script], env=dict(os.environ, KISS_HOME=str(test_home)),
        capture_output=True, text=True, timeout=120,
    )
    assert allowed.returncode == 0, allowed.stderr
    assert (test_home / "machines.json").exists()
    shutil.rmtree(test_home.parent)


def test_child_that_dies_before_seeding_is_reported(tmp_path: Path) -> None:
    """Two seed rows forcing the same task id break the child before it prints."""
    home = tmp_path / "home"
    seed = [
        {"chat_id": "c", "task": "a", "task_id": "dup"},
        {"chat_id": "c", "task": "b", "task_id": "dup"},
    ]
    # The exit code and the reason are in the error: the child's stderr was not kept, and
    # a child that died on a loaded machine ("exited with None") left nothing to tell why.
    with pytest.raises(RuntimeError, match="exited with 1 before seeding") as error:
        start_remote_daemon(home, seed=seed, timeout=60)
    assert "IntegrityError" in str(error.value)
    # A child whose output is no text, then dies, is reported as dying, at once.
    garbled = tmp_path / "garbled"
    garbled.mkdir()
    (garbled / "sitecustomize.py").write_text(
        "import os\nos.write(1, bytes([255, 10]))\nos._exit(7)\n", encoding="utf-8",
    )
    path = os.pathsep.join([str(garbled), os.environ.get("PYTHONPATH", "")])
    with pytest.raises(RuntimeError, match="exited with 7 before seeding"):
        start_remote_daemon(home, env={"PYTHONPATH": path}, timeout=60)


def _start_stalled(home: Path, pythonpath: str, errors: list[BaseException]) -> None:
    """Start a daemon of *home* that never seeds; keep the error its start raises."""
    try:
        start_remote_daemon(home, env={"PYTHONPATH": pythonpath}, timeout=30)
    except BaseException as exc:
        errors.append(exc)


def test_a_child_that_never_seeds_is_reaped_within_the_timeout(tmp_path: Path) -> None:
    """A child stuck before it seeds fails the start within *timeout*, and is killed.

    It does so while another launch of the same home starts and seeds.
    """
    stall = tmp_path / "stall"
    stall.mkdir()
    ready, stop, gone = (tmp_path / name for name in ("ready", "stop", "gone"))
    # The descendant names the file its output goes to (whole, by a rename), then
    # runs until told to stop (two minutes at most) and says that it stopped.
    descendant = (
        "import os, time\n"
        f"with open({str(ready)!r} + '.tmp', 'w') as f:\n"
        "    f.write(str(os.fstat(1).st_ino))\n"
        f"os.replace({str(ready)!r} + '.tmp', {str(ready)!r})\n"
        "deadline = time.monotonic() + 120\n"
        f"while not os.path.exists({str(stop)!r}) and time.monotonic() < deadline:\n"
        "    time.sleep(0.05)\n"
        f"open({str(gone)!r}, 'w').close()\n"
    )
    # Imported by the child's interpreter at start-up, before it seeds anything.  It
    # first starts a descendant that inherits the child's output and outlives it.
    (stall / "sitecustomize.py").write_text(
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-S', '-c', {descendant!r}])\n"
        "time.sleep(600)\n",
        encoding="utf-8",
    )
    path = os.pathsep.join([str(stall), os.environ.get("PYTHONPATH", "")])
    home = tmp_path / "home"
    started = time.monotonic()
    errors: list[BaseException] = []
    stalled = threading.Thread(target=_start_stalled, args=(home, path, errors))
    stalled.start()
    try:
        # The descendant is up: the first launch wrote its seed file and waits.  Only
        # now may the other launch write that file (the two share it).
        deadline = time.monotonic() + 30
        while not ready.exists() and stalled.is_alive() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready.exists(), "the descendant never started: the test exercised nothing"
        # Another launch of the same home seeds while the first one waits: what it
        # names is its own daemon, not the first launch's.
        other = start_remote_daemon(home, timeout=60)
        try:
            assert stalled.is_alive(), "the first launch ended before the other seeded"
        finally:
            other.stop()
    finally:
        stalled.join(60)
        stop.touch()
        deadline = time.monotonic() + 30
        while ready.exists() and not gone.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
    assert gone.exists(), "the descendant did not stop"
    assert not stalled.is_alive(), "the first launch outlived its own timeout"
    assert len(errors) == 1 and "did not announce itself within 30" in str(errors[0]), errors
    assert time.monotonic() - started < 70
    log = home / _STDERR_FILE
    assert ready.read_text() == str(log.stat().st_ino), "the descendant had other output"
    children = [
        child for child in gc.get_objects()
        if isinstance(child, subprocess.Popen) and isinstance(child.args, list)
        and str(home / "seed.json") in child.args
    ]
    assert children and all(child.returncode is not None for child in children)


def test_a_child_that_does_not_start_is_reaped(tmp_path: Path) -> None:
    """The port is taken: the child exits at its bind and the helper leaves nothing of it.

    The caller gets no handle to stop, so the child was left to the
    garbage collector, its pipe open.
    """
    home = tmp_path / "home"
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        with pytest.raises(RuntimeError, match="remote daemon exited with") as error:
            start_remote_daemon(home, port=taken.getsockname()[1], timeout=60)
    assert "cannot bind to 127.0.0.1" in str(error.value), "the error ends with the child's stderr"
    children = [
        child for child in gc.get_objects()
        if isinstance(child, subprocess.Popen) and isinstance(child.args, list)
        and str(home / "seed.json") in child.args
    ]
    assert children, "the test no longer finds the child it is about"
    for child in children:
        assert child.returncode is not None
        assert child.stdout is None, "no pipe is left to close"
