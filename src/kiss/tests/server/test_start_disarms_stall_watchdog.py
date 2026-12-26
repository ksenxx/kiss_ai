# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``RemoteAccessServer.start()`` must give the process back as it found it.

``start()`` arms :func:`kiss.server.stall_watchdog.start_stall_watchdog`
so a GIL-holding stall still leaves a stack dump on stderr.  Before the
fix the heartbeat thread outlived the server: every in-process
``start()`` in the test suite leaked one, and when pytest closed its
captured stderr at session end each leaked thread died with
``ValueError: I/O operation on closed file``.

While it serves, ``start()`` also watches its event loop
(:func:`kiss.server.stall_watchdog.start_loop_watchdog`) and runs the
interpreter with a short thread switch interval, so that the loop's
thread is not kept from the GIL by busy agent threads (a daemon whose
loop fell behind was shown as unreachable on the other machines).  The
watch and the interval are the process's too, and end with the server.
"""

from __future__ import annotations

import signal
import subprocess
import sys
import threading
import time
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.core.user_config import save_config
from kiss.server import web_server
from kiss.server.file_index import FileIndexRegistry
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import posix_only
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_blocking_start_releases_port import (
    _make_server,
    _run_start,
    _stop_thread,
    _wait_until_up,
)

_WATCHDOGS = ["loop-watchdog", "stall-watchdog"]


def _watchdog_threads() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if t.name in _WATCHDOGS}


def _armed_since(before: set[threading.Thread]) -> set[threading.Thread]:
    """Return the watchdog threads started since *before*, once there are two (or 30 s passed).

    The loop is watched from the moment it serves, which is a little
    after the endpoint file that ``_wait_until_up`` waits for.
    """
    deadline = time.monotonic() + 30
    while True:
        armed = _watchdog_threads() - before
        if len(armed) >= len(_WATCHDOGS) or time.monotonic() > deadline:
            return armed
        time.sleep(0.05)


def test_stopped_start_leaves_no_watchdog_thread_and_the_switch_interval_it_found(
    tmp_path: Path,
) -> None:
    save_config({"remote_password": ""})
    before = _watchdog_threads()
    found = sys.getswitchinterval()
    server = _make_server(tmp_path, "watched", 0)
    errors: list[BaseException] = []
    thread = threading.Thread(target=_run_start, args=(server, errors), daemon=True)
    thread.start()
    try:
        _wait_until_up(server, thread, errors)
        armed = _armed_since(before)
        serving = sys.getswitchinterval()
    finally:
        _stop_thread(server, thread)

    assert errors == []
    assert sorted(t.name for t in armed) == _WATCHDOGS, "start() did not arm one watchdog of each"
    # ``start()`` has waited for the heartbeat of the stall watchdog.  The watch of the
    # loop was only told to end, which it does at its next look, within a second.
    assert [t.name for t in armed if t.is_alive()] in ([], ["loop-watchdog"])
    for watchdog in armed:
        watchdog.join(timeout=30)
    assert [t.name for t in armed if t.is_alive()] == [], "start() left a watchdog thread running"
    # A read of the interval is exact to a microsecond, not to the last bit.
    assert serving == pytest.approx(web_server._SWITCH_INTERVAL, abs=2e-6)
    assert serving <= 0.001, "start() serves with the interpreter's long switch interval"
    assert sys.getswitchinterval() == pytest.approx(found, abs=2e-6)


def _deliver_sigterm(
    server: RemoteAccessServer, thread: threading.Thread, _frame_locals: dict[str, Any],
) -> bool:
    """Run SIGTERM's handler on *thread* where it stands, as the interpreter does."""
    if threading.current_thread() is thread:
        server._handle_shutdown_signal(signal.SIGTERM)
    return False


def _start_and_record(server: RemoteAccessServer, raised: list[BaseException]) -> None:
    """Thread body: ``server.start()``, with what it raised appended to *raised*."""
    try:
        server.start()
    except BaseException as exc:  # noqa: BLE001 - the test asserts on it
        raised.append(exc)


def test_signal_while_start_prepares_still_disarms_the_watchdog(tmp_path: Path) -> None:
    """P201-15: a SIGTERM before ``start()`` runs its loop gets the cleanup of its ``finally``.

    With no loop yet the handler raises ``KeyboardInterrupt`` where the
    main thread stands: here at the file-index warm-up, which ran
    after the watchdog was armed and before the ``try`` of ``start()``.
    The thread switch interval is the one ``start()`` found, as after a
    start that served.
    """
    save_config({"remote_password": ""})
    before = _watchdog_threads()
    found = sys.getswitchinterval()
    server = _make_server(tmp_path, "early", 0)
    raised: list[BaseException] = []
    thread = threading.Thread(target=_start_and_record, args=(server, raised), daemon=True)
    try:
        with Pause(FileIndexRegistry.ensure.__code__, partial(_deliver_sigterm, server, thread)):
            thread.start()
            thread.join(timeout=60)
        assert not thread.is_alive(), "start() kept serving: the signal was not delivered"
    finally:
        # A missed injection leaves the server running: stop it, bounded.
        _stop_thread(server, thread)
    assert raised == [], "start() let the signal's KeyboardInterrupt out"
    assert server._loop is None, "the signal landed after the loop started"
    armed = [t for t in _watchdog_threads() if t not in before]
    assert armed == [], "start() left its stall watchdog armed"
    assert sys.getswitchinterval() == pytest.approx(found, abs=2e-6)


# ``start()`` on the main thread of a process of its own, where its signal
# handlers are really installed (on another thread ``signal.signal``
# refuses), with a SIGTERM the process sends itself at the file-index
# warm-up, before the loop runs.
_EARLY_SIGTERM_DRIVER = r"""
import os, signal, sys
from pathlib import Path

from kiss.server.file_index import FileIndexRegistry
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.server.pause import Pause


class Embedder(list):
    # The embedder's handler: a callable that is false until it has handled a signal.
    def __call__(self, signum, frame):
        self.append(signum)
        print("EMBEDDER", signal.Signals(signum).name, flush=True)


embedder = Embedder()


def send_sigterm(_frame_locals):
    os.kill(os.getpid(), signal.SIGTERM)
    return False


for sig in (signal.SIGTERM, signal.SIGHUP):
    signal.signal(sig, embedder)
tmp = Path(sys.argv[1])
server = RemoteAccessServer(
    host="127.0.0.1", port=int(sys.argv[2]), use_tunnel=False, work_dir=str(tmp),
    url_file=tmp / "url.json", local_endpoint_file=tmp / "sorcar-local.json",
)
with Pause(FileIndexRegistry.ensure.__code__, send_sigterm):
    server.start()
print("LOOP", server._loop, flush=True)
for sig in (signal.SIGTERM, signal.SIGHUP):
    os.kill(os.getpid(), sig)
print("DONE", flush=True)
"""


@posix_only("a process sends itself SIGTERM and SIGHUP and handles them")
def test_start_gives_the_signals_back_to_what_handled_them(tmp_path: Path) -> None:
    """P201-15: after ``start()`` returned, SIGTERM and SIGHUP are the embedder's again.

    Left with the stopped server they were ignored for the rest of the
    process's life: its handler only logs once the shutdown began.
    """
    ran = subprocess.run(
        [sys.executable, "-c", _EARLY_SIGTERM_DRIVER, str(tmp_path), "0"],
        capture_output=True, text=True, timeout=120,
    )
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.splitlines() == [
        "LOOP None", "EMBEDDER SIGTERM", "EMBEDDER SIGHUP", "DONE",
    ], ran.stdout + ran.stderr
