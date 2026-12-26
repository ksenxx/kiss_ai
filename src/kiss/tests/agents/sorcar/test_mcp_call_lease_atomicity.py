# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the atomic in-flight lease in ``MCPManager.call_tool``.

``call_tool`` used to look up the connection under the manager lock,
RELEASE the lock, and only then increment ``in_flight`` under a second
acquisition.  In that window a concurrent :meth:`MCPManager.connect`'s
``_evict_surplus`` saw ``in_flight == 0``, evicted the connection, and
unwound the session underneath the call about to run on it.  The lease
is now taken atomically with the lookup (``MCPManager._lease``).

These tests spawn REAL FastMCP stdio servers and speak the real
protocol over real pipes; no mocks, patches or doubles of the system
under test.
"""

from __future__ import annotations

import sys
import threading
import time
from functools import partial
from pathlib import Path

from kiss.agents.sorcar.mcp_servers import (
    MCPManager,
    MCPServerConfig,
    _connection_key,
)
from kiss.core.locked import locked_call
from kiss.tests.agents.sorcar.test_mcp_connection_lifecycle import (
    _PauseAtReturn,
    _run_under_hook,
)

_SERVER_SCRIPT = '''
import os
import time

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("leasesrv")


@mcp.tool()
def hold(release: str) -> str:
    """Wait (at most 60 s) until the file *release* exists, then return "done"."""
    deadline = time.monotonic() + 60
    while not os.path.exists(release) and time.monotonic() < deadline:
        time.sleep(0.02)
    return "done"


@mcp.tool()
def ping() -> str:
    """Return the string "pong"."""
    return "pong"


if __name__ == "__main__":
    mcp.run()
'''


def _stdio_config(tmp_path: Path, name: str) -> MCPServerConfig:
    """Return a stdio config running the FastMCP lease-test server."""
    script = tmp_path / f"{name}.py"
    script.write_text(_SERVER_SCRIPT, encoding="utf-8")
    return MCPServerConfig(
        name=name,
        transport="stdio",
        command=sys.executable,
        args=(str(script),),
    )


def test_lease_is_atomic_with_lookup_under_forced_eviction(
    real_stdin: None, tmp_path: Path,
) -> None:
    """A connect() landing right after call_tool's lookup cannot evict its connection.

    The calling thread is parked as the lookup's critical section
    returns, its lock released.  The old split-lock ``call_tool`` was
    then between the lookup and the ``in_flight`` increment, so a real
    ``connect()`` of a second server past the cap evicted the
    connection and the call failed.  With the atomic ``_lease`` the
    connection is already leased there: it stays pooled, idle-expired
    and over the cap as it is, and the call returns the real result.
    """
    manager = MCPManager(idle_timeout_s=0.05, max_connections=1)
    pause = _PauseAtReturn(locked_call.__code__, manager._lease_locked)
    results: list[str] = []
    errors: list[BaseException] = []
    caller: threading.Thread | None = None
    try:
        config_a = _stdio_config(tmp_path, "srv_a")
        conn_a = manager.connect(config_a)
        assert conn_a.error == "", conn_a.error
        key_a = _connection_key(config_a)

        work = partial(_append_call, results, manager, key_a)
        caller = threading.Thread(target=_run_under_hook, args=(pause, work, errors))
        caller.start()
        assert pause.reached.wait(30), "call_tool never finished its lookup"
        # The lease refreshed ``last_used``: outlive the idle timeout.
        time.sleep(0.2)
        conn_b = manager.connect(_stdio_config(tmp_path, "srv_b"))
        assert conn_b.error == "", conn_b.error
        with manager._lock:
            assert manager._connections.get(key_a) is conn_a, "a leased connection was evicted"
            assert conn_a.in_flight == 1, conn_a.in_flight

        pause.resume.set()
        caller.join(30)
        assert not caller.is_alive() and not errors, errors
        assert results == ["pong"], results
        assert conn_a.in_flight == 0, "the lease was not released"
    finally:
        pause.resume.set()
        if caller is not None:
            caller.join(30)
        manager.shutdown()


def _append_call(results: list[str], manager: MCPManager, key: str) -> None:
    """Call the ``ping`` tool on *key* and append its answer to *results*."""
    results.append(manager.call_tool(key, "ping", {}))


def test_inflight_call_survives_eviction_pressure(
    real_stdin: None, tmp_path: Path,
) -> None:
    """A leased connection is never evicted, even when idle-expired.

    The pool is capped at one connection and the idle timeout is tiny,
    so the second ``connect`` puts maximal eviction pressure on the
    first server — which by then is BOTH over the cap and idle-expired,
    but has a tool call in flight, held open until the test releases
    it.  The connection must stay pooled and the call must complete.
    """
    manager = MCPManager(idle_timeout_s=0.05, max_connections=1)
    release = tmp_path / "release"
    worker: threading.Thread | None = None
    try:
        config_a = _stdio_config(tmp_path, "srv_a")
        conn_a = manager.connect(config_a)
        assert conn_a.error == "", conn_a.error
        key_a = _connection_key(config_a)

        results: list[str] = []

        def _held_call() -> None:
            results.append(manager.call_tool(key_a, "hold", {"release": str(release)}))

        worker = threading.Thread(target=_held_call, daemon=True)
        worker.start()
        # Let the call get in flight AND the idle timeout expire.
        observed_lease = False
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with manager._lock:
                conn = manager._connections.get(key_a)
                if conn is not None and conn.in_flight > 0:
                    observed_lease = True
                    break
            time.sleep(0.01)
        assert observed_lease, "never saw the call's lease on the connection"
        # The lease refreshed ``last_used``: outlive the idle timeout.
        time.sleep(0.2)

        config_b = _stdio_config(tmp_path, "srv_b")
        conn_b = manager.connect(config_b)
        assert conn_b.error == "", conn_b.error
        with manager._lock:
            conn = manager._connections.get(key_a)
            assert conn is not None, "the leased connection was evicted"
            assert conn.in_flight > 0, "the held call ended before the eviction ran"

        release.write_text("go", encoding="utf-8")
        worker.join(timeout=30)
        assert not worker.is_alive(), "held tool call never returned"
        assert results == ["done"], results
    finally:
        release.write_text("go", encoding="utf-8")
        if worker is not None:
            worker.join(timeout=30)
        manager.shutdown()


def test_call_after_eviction_reconnects_and_leases(
    real_stdin: None, tmp_path: Path,
) -> None:
    """A call on an evicted connection transparently reconnects."""
    manager = MCPManager(idle_timeout_s=0.05, max_connections=1)
    try:
        config_a = _stdio_config(tmp_path, "srv_a")
        conn_a = manager.connect(config_a)
        assert conn_a.error == "", conn_a.error
        key_a = _connection_key(config_a)

        time.sleep(0.1)
        config_b = _stdio_config(tmp_path, "srv_b")
        conn_b = manager.connect(config_b)
        assert conn_b.error == "", conn_b.error
        # srv_a was idle beyond the timeout with nothing in flight: the
        # second connect must have evicted it.
        with manager._lock:
            assert key_a not in manager._connections

        # The next call rebuilds the connection and runs for real.
        assert manager.call_tool(key_a, "ping", {}) == "pong"
        with manager._lock:
            releases = manager._connections[key_a].in_flight
        assert releases == 0, "the lease was not released"
    finally:
        manager.shutdown()
