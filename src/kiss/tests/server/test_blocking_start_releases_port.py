"""A blocking ``start()`` stopped in-process must not stall the next server.

Regression test for the per-test stall in the server suite:
``TestStartMethodLifecycle`` ran ``RemoteAccessServer.start()`` on a
thread, stopped its loop, and left the WSS listener open in the test
process whenever the stop landed while the cron store was prepared.
Every later test that bound the same port then saw ``EADDRINUSE`` and
walked the whole bind-retry backoff, and the leaked endpoint file kept
advertising a daemon no loop served.  ``start()`` closes its listeners
and withdraws its endpoint file wherever the stop lands; this test
checks that both are free for a successor.

Both servers here share a test-local port, ``local_endpoint_file`` and
``url_file`` under ``tmp_path`` so the test never touches the
session-wide endpoint file or URL marker other tests rely on.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
import threading
import time
from pathlib import Path

import pytest

from kiss.agents.sorcar import local_endpoint
from kiss.core.user_config import save_config
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.server.conftest import find_free_port


def _make_server(tmp_path: Path, name: str, port: int) -> RemoteAccessServer:
    """Build a tunnel-less server on *port* whose files all live under ``tmp_path``."""
    work_dir = tmp_path / name
    work_dir.mkdir()
    return RemoteAccessServer(
        host="127.0.0.1", port=port, use_tunnel=False,
        work_dir=str(work_dir), url_file=tmp_path / f"{name}-url.json",
        local_endpoint_file=tmp_path / "sorcar-local.json",
    )


def _run_start(server: RemoteAccessServer, errors: list[BaseException]) -> None:
    """Thread body: run ``server.start()``; add to *errors* what it raised but the stop's error.

    ``loop.stop()`` makes ``asyncio.run`` raise ``RuntimeError`` ("Event
    loop stopped before Future completed.").
    """
    try:
        server.start()
    except RuntimeError as exc:
        if "Event loop stopped" not in str(exc):
            errors.append(exc)
    except BaseException as exc:
        errors.append(exc)


def _wait_until_up(
    server: RemoteAccessServer, thread: threading.Thread, errors: list[BaseException],
) -> None:
    """Wait until ``server.start()``, run on *thread*, is up.

    ``start()`` binds the WSS listener first and publishes the endpoint
    file only after the loopback alias is bound, so accepting TCP alone
    does not mean the startup is complete: wait for the file as well.
    """
    deadline = time.monotonic() + 30
    accepted = False
    while time.monotonic() < deadline:
        time.sleep(0.1)
        assert thread.is_alive(), f"server.start() returned during its startup: {errors}"
        if not accepted:
            try:
                with socket.create_connection(("127.0.0.1", server.port), timeout=1):
                    accepted = True
            except OSError:
                continue
        if server._local_endpoint_file.exists():
            return
    raise AssertionError(
        "server.start() never opened its TCP port"
        if not accepted
        else "server.start() never published its endpoint file"
    )


def _stop_thread(server: RemoteAccessServer, thread: threading.Thread) -> None:
    """Stop the loop the way the lifecycle tests do, wherever the startup got, and join."""
    deadline = time.monotonic() + 10
    while thread.is_alive() and server._loop is None and time.monotonic() < deadline:
        time.sleep(0.05)
    loop = server._loop
    if thread.is_alive() and loop is not None:
        with contextlib.suppress(RuntimeError):  # the loop closed meanwhile
            loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=10)
    assert not thread.is_alive()


async def _bind_successor(successor: RemoteAccessServer) -> str:
    """Start ``successor``; return the token its endpoint file advertises."""
    await successor.start_async()
    try:
        endpoint = local_endpoint.read_endpoint(successor._local_endpoint_file)
        assert endpoint is not None, "successor published no endpoint file"
        return endpoint.token
    finally:
        await successor.stop_async()


def test_stopped_blocking_start_releases_port_for_successor(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    save_config({"remote_password": ""})
    port = find_free_port()
    server = _make_server(tmp_path, "first", port)
    errors: list[BaseException] = []
    thread = threading.Thread(target=_run_start, args=(server, errors), daemon=True)
    thread.start()
    try:
        _wait_until_up(server, thread, errors)
        assert server._ws_server is not None, "start() did not bind the WSS listener"
        endpoint_file = server._local_endpoint_file
        assert endpoint_file.exists(), "start() did not publish the endpoint file"
    finally:
        # Stop the server even when the assertion fails: a server left
        # running keeps its cron scheduler thread alive and breaks the
        # cron tests that run later in the same pytest process.
        _stop_thread(server, thread)

    assert errors == []
    assert not endpoint_file.exists(), "stopped server left its endpoint file behind"
    # ``server`` is still referenced here, so a listener it had left
    # open would still hold the port and the successor would walk the
    # bind-retry backoff (0.5 s + 1 s + 2 s + ...), logging each retry.
    successor = _make_server(tmp_path, "second", port)
    caplog.set_level(logging.WARNING, logger="kiss.server.web_server")
    token = asyncio.run(_bind_successor(successor))
    assert token == successor._local_token, "endpoint file does not name the successor"
    assert token != server._local_token
    retries = [
        record.getMessage() for record in caplog.records
        if record.getMessage().startswith(f"WSS bind to 127.0.0.1:{port} failed")
    ]
    assert retries == [], "successor waited on a dead predecessor's port"
    del server
