# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The stand-in model server of the parallel-agent harness stops whatever its accept finds.

Linux full run 2026-11-22 (load average 85): ``ClosedTabKeepsApiClient`` hung in its
cleanup until the 300 s timeout of its module killed the whole split.  The serving loop
had been told by ``select`` that a connection waited and then blocked in ``accept``: the
connection was gone by then (accept(2): "the connection might have been removed by an
asynchronous network error or another thread before accept() is called").  ``shutdown``
waits for the serving loop, so :meth:`StandInModelServer.stop` never returned.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import os
import socket
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import kiss
from kiss.server import web_server
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.persistence_helpers import keep_leftover_worker
from kiss.tests.server.parallel_agent_harness import (
    IsolatedKissHome,
    StandInModelServer,
    run_on_loop,
    shutdown_server,
    stop_loop,
    wait_for,
)
from kiss.tests.server.pause import Pause

# Fails the second mkdir of the ``.kiss`` folder (the one in redirect_db), once
# KISS_HOME and the config paths already point into the new home.  Run in its
# own interpreter: an audit hook cannot be removed.
_FAIL_THE_LAST_STEP = """
import os, sys
import kiss.agents.sorcar.persistence as persistence
from kiss.core import user_config
from kiss.tests.server.parallel_agent_harness import IsolatedKissHome

def state():
    cfg = vars(user_config)
    return (os.environ.get('KISS_HOME'), cfg.get('CONFIG_DIR'), cfg.get('CONFIG_PATH'),
            persistence._DB_PATH, persistence._KISS_DIR)

made = []
def deny_the_second_kiss_mkdir(event, args):
    if event == 'os.mkdir' and os.path.basename(str(args[0])) == '.kiss':
        made.append(str(args[0]))
        if len(made) == 2:
            raise RuntimeError('denied')

before = state()
sys.addaudithook(deny_the_second_kiss_mkdir)
try:
    IsolatedKissHome()
except RuntimeError:
    pass
assert len(made) == 2, made
assert state() == before, (state(), before)
assert not os.path.exists(os.path.dirname(made[0])), made[0]
"""


def test_a_failed_construction_of_an_isolated_home_changes_nothing() -> None:
    """A step of ``IsolatedKissHome()`` that raises undoes the steps before it.

    The caller gets no object to clean up, so the home folder, ``KISS_HOME``,
    the config paths and the history DB path must all be as they were.
    """
    env = {**os.environ, "PYTHONPATH": str(Path(kiss.__file__).parents[1])}
    done = subprocess.run(
        [sys.executable, "-c", _FAIL_THE_LAST_STEP],
        env=env, capture_output=True, text=True, timeout=120,
    )
    assert done.returncode == 0, done.stderr


def _given_up(server: RemoteAccessServer, port: int) -> bool:
    """Whether *server* has left the live servers and nothing listens on its *port*."""
    with socket.socket() as probe:
        listens = probe.connect_ex(("127.0.0.1", port)) == 0
    return not listens and server not in web_server._live_servers


def _joined(server: RemoteAccessServer) -> bool:
    """Whether *server*'s start has joined the live servers (its next step is the teardown wait)."""
    return server in web_server._live_servers


async def _awaiting(started: concurrent.futures.Future[None]) -> None:
    """Await on the loop a coroutine already running there; cancelled, it cancels that run."""
    await asyncio.wrap_future(started)


def test_a_start_that_times_out_is_cancelled_and_leaves_nothing_behind() -> None:
    """A start stuck behind a process teardown is cancelled at its timeout.

    Left waiting it held the server's lifecycle lock, its listener and its place among
    the live servers while the teardown lasted, and the shutdown waited behind it.
    Cancelled, it gives them up at once, the teardown still in flight; the shutdown
    then needs only that teardown's end (it takes the same lock).
    """
    home = IsolatedKissHome(prefix="kiss-harness-start-")
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    endpoint_file = str(home.tmpdir / "sorcar-local.json")
    server = RemoteAccessServer(local_endpoint_file=endpoint_file, work_dir=str(home.repo))
    start: concurrent.futures.Future[None] | None = None
    try:
        with web_server._process_teardown_lock:  # a teardown in flight: the start waits
            start = asyncio.run_coroutine_threadsafe(server.start_private_async(), loop)
            # Joined, the start has nothing left before the teardown wait it
            # cannot pass, so the timeout below cancels it there and nowhere else.
            assert wait_for(functools.partial(_joined, server), timeout=30), (
                "the start never reached its wait for the teardown"
            )
            with pytest.raises(TimeoutError):
                run_on_loop(loop, _awaiting(start), timeout=1)
            with pytest.raises(concurrent.futures.CancelledError):
                start.result(timeout=10)
            assert server.port
            assert wait_for(functools.partial(_given_up, server, server.port), timeout=10)
    finally:
        try:
            if start is not None:  # a check above failed while the start still ran
                start.cancel()
            began = time.monotonic()
            shutdown_server(server, loop)
            took = time.monotonic() - began
        finally:
            try:
                stop_loop(loop, thread)
            finally:
                # A loop thread stop_loop could not join may still use the
                # home: its retirement then waits for that thread.
                if thread.is_alive():
                    keep_leftover_worker(thread)
                home.cleanup()
    assert took < 10
    assert not os.path.exists(endpoint_file)


def _take_it_first(taken: threading.Event, entered: dict[str, Any]) -> bool:
    """At the entry of ``get_request``: take and close the connection ``select`` announced.

    Run on the serving thread right before its own ``accept``, which then finds no
    connection, as after the removal accept(2) describes.  Never pauses the thread.
    """
    if not taken.is_set():
        entered["self"].socket.accept()[0].close()
        taken.set()
    return False


def test_stop_returns_when_the_announced_connection_is_gone_at_accept() -> None:
    """``stop`` ends a serving loop whose ``accept`` found the announced connection gone."""
    server = StandInModelServer(dict)
    taken = threading.Event()
    stopper = threading.Thread(target=server.stop, daemon=True)
    get_request = socketserver.TCPServer.get_request.__code__
    try:
        with Pause(get_request, functools.partial(_take_it_first, taken)):
            address = ("127.0.0.1", server._server.server_port)
            with socket.create_connection(address, timeout=10):
                assert taken.wait(10), "the serving loop never reached its accept"
                stopper.start()
                stopper.join(10)
    finally:
        # An early failure must not leave the server behind: the one stopper
        # stops it, and a stop that outlives its bound fails the test.
        if stopper.ident is None:
            stopper.start()
        stopper.join(10)
        assert not stopper.is_alive(), "stop() hangs on a serving loop blocked in accept"
