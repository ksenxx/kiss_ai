# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Review round: a timed-out connect() must not leak the server child.

``MCPManager.connect`` removes a connection that missed CONNECT_TIMEOUT
from ``_connections`` and sets its ``stop`` event.  But a task stuck
mid-handshake (a stdio child that never speaks MCP) is not parked on
``stop.wait()``, so setting the event never unwinds it — and because
the record was just deleted, ``disconnect_all`` / ``shutdown`` can no
longer see it either.  The frozen task keeps the transport's child
process alive FOREVER: even after ``manager.shutdown()`` the silent
MCP server subprocess survives, leaking a process per timed-out
connect.

The fix tracks such stragglers in an orphan list that
``disconnect_all`` also tears down, and schedules a cancellation of
the stuck task after a short grace period so the child dies even
without an explicit shutdown.

Real end-to-end tests: a real subprocess child is spawned through the
real MCP stdio transport; no mocks.
"""

from __future__ import annotations

import sys
import threading
import time
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

from kiss.agents.sorcar import mcp_servers
from kiss.agents.sorcar.mcp_servers import MCPManager, MCPServerConfig
from kiss.core import tool_interrupt
from kiss.core.processes import pid_alive as _pid_alive
from kiss.tests.agents.sorcar.test_mcp_connection_lifecycle import (
    _run_under_hook,
    _stop_at_the_orphan_append,
)

# A child the manager failed to reap is left to ``kiss.tests.subprocess_reaper``,
# which holds its ``Popen``: killing a bare pid number here could hit an
# unrelated process that reused it.


def _wait_pid_dead(pid: int, deadline_s: float) -> bool:
    deadline = time.monotonic() + deadline_s
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.2)
    return not _pid_alive(pid)


def _spawn_silent_config(pidfile: Path, name: str) -> MCPServerConfig:
    """A real child that records its pid, then hangs without speaking MCP."""
    code = (
        "import os,time; "
        f"open({str(pidfile)!r},'w').write(str(os.getpid())); "
        "time.sleep(300)"
    )
    return MCPServerConfig(
        name=name,
        transport="stdio",
        command=sys.executable,
        args=("-c", code),
    )


def _read_child_pid(pidfile: Path, deadline_s: float = 10.0) -> int:
    deadline = time.monotonic() + deadline_s
    while time.monotonic() < deadline:
        try:
            text = pidfile.read_text()
            if text:
                return int(text)
        except (OSError, ValueError):
            pass
        time.sleep(0.1)
    raise AssertionError("silent MCP child never wrote its pidfile")


@pytest.mark.slow
def test_connect_timeout_straggler_killed_on_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """shutdown() must reap a child orphaned by a connect() timeout."""
    monkeypatch.setattr(mcp_servers, "CONNECT_TIMEOUT", 1.0)
    pidfile = tmp_path / "child.pid"
    manager = MCPManager()
    try:
        conn = manager.connect(_spawn_silent_config(pidfile, "silent-shutdown"))
        assert conn.error, "timed-out connect must stamp an error"
        child_pid = _read_child_pid(pidfile)
        assert _pid_alive(child_pid), "child should still be mid-handshake"
        manager.shutdown()
        assert _wait_pid_dead(child_pid, 20.0), (
            "silent MCP child survived manager.shutdown() — the "
            "timed-out connection's task leaked out of disconnect_all"
        )
    finally:
        manager.shutdown()


@pytest.mark.slow
def test_stopped_connect_waiter_leaves_the_handshake_its_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A silent child whose connect() waiter was stopped still dies at the deadline.

    CONNECT_TIMEOUT was enforced by the waiting ``connect()`` alone: a
    Stop injected into that thread took the only deadline with it, and
    the silent child sat in the pool for ever, unready and so never
    evicted, its task never cancelled.  The handshake now carries its
    own deadline on the manager loop.  The waiter stops itself as it
    enters its wait for the handshake, so the Stop always lands while
    ``connect()`` still waits.
    """
    timeout = 5.0
    monkeypatch.setattr(mcp_servers, "CONNECT_TIMEOUT", timeout)
    pidfile = tmp_path / "child.pid"
    config = _spawn_silent_config(pidfile, "silent-stopped-waiter")
    manager = MCPManager(max_connections=1)
    errors: list[BaseException] = []
    waiter = threading.Thread(
        target=_run_under_hook,
        args=(_stop_as_the_wait_starts, partial(manager.connect, config), errors),
    )
    try:
        waiter.start()
        waiter.join(30)
        assert not waiter.is_alive(), "the stopped connect() never returned"
        assert len(errors) == 1 and isinstance(errors[0], KeyboardInterrupt), errors
        child_pid = _read_child_pid(pidfile)
        grace = mcp_servers._CONNECT_STRAGGLER_GRACE_S
        assert _wait_pid_dead(child_pid, timeout + grace + 15.0), (
            "silent MCP child survived its stopped connect() waiter — the "
            "handshake had no deadline of its own"
        )
        conn = manager._connections[mcp_servers._connection_key(config)]
        assert conn.finished.wait(10) and conn.error and conn.session is None
        # The failed record is evictable again: a healthy connection takes
        # its place under the pool cap instead of joining it above the cap.
        # A real server's start (importing FastMCP) can take well over the
        # 1 s used for the silent one on a loaded machine.
        monkeypatch.setattr(mcp_servers, "CONNECT_TIMEOUT", 60.0)
        healthy = MCPServerConfig(
            name="healthy", transport="stdio", command=sys.executable,
            args=("-c", "from mcp.server.fastmcp import FastMCP; FastMCP('healthy').run()"),
        )
        good = manager.connect(healthy)
        assert good.session is not None, good.error
        assert list(manager._connections.values()) == [good]
    finally:
        manager.shutdown()
        if waiter.ident is not None:
            waiter.join(30)


def _stop_as_the_wait_starts(frame: FrameType, event: str, arg: Any) -> None:
    """Profile hook: inject the task Stop as ``connect()`` starts waiting for the handshake."""
    if event == "call" and frame.f_code is tool_interrupt.wait_interruptible.__code__:
        sys.setprofile(None)
        tool_interrupt.inject_async_exception(threading.get_ident(), KeyboardInterrupt)


def _spawn_gated_config(pidfile: Path, go: Path, name: str) -> MCPServerConfig:
    """A real FastMCP child that records its pid, then serves tool ``sentinel`` once *go* exists."""
    code = (
        "import os, time\n"
        "from mcp.server.fastmcp import FastMCP\n"
        "mcp = FastMCP('gated')\n"
        "mcp.tool(name='sentinel')(lambda: 'ok')\n"
        f"open({str(pidfile)!r}, 'w').write(str(os.getpid()))\n"
        "deadline = time.monotonic() + 120\n"
        f"while not os.path.exists({str(go)!r}) and time.monotonic() < deadline:\n"
        "    time.sleep(0.02)\n"
        "mcp.run()\n"
    )
    return MCPServerConfig(
        name=name, transport="stdio", command=sys.executable, args=("-c", code),
    )


def _stop_as_the_orphaning_returns(frame: FrameType, event: str, arg: Any) -> None:
    """Profile hook: inject the task Stop as ``_orphan_timed_out`` has just orphaned the record."""
    if (event == "return" and frame.f_code is MCPManager._orphan_timed_out.__code__
            and frame.f_locals["conn"] in frame.f_locals["self"]._orphans):
        sys.setprofile(None)
        tool_interrupt.inject_async_exception(threading.get_ident(), KeyboardInterrupt)


@pytest.mark.slow
@pytest.mark.parametrize(
    "hook",
    [
        _stop_as_the_orphaning_returns,
        partial(_stop_at_the_orphan_append, MCPManager._orphan_timed_out),
    ],
    ids=["once-orphaned", "before-it-is-an-orphan"],
)
def test_stop_as_the_timed_out_connection_is_orphaned_still_stops_it(
    hook: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Stop landing right after the orphaning must not leave a live, never-stopped connection.

    ``_await_ready`` orphaned the timed-out record under the lock and
    only then, on the task thread, told it to stop.  A Stop delivered
    in between left a connection in no pool whose ``stop`` was never
    set: a server slower than CONNECT_TIMEOUT but faster than the
    handshake's own deadline then connected and parked for ever, its
    child alive until the daemon's shutdown, since no eviction looks at
    the orphans.  The stop is now signalled under the lock, as the
    eviction does, and the record leaves the pool for the orphans in
    one step no Stop splits.
    """
    monkeypatch.setattr(mcp_servers, "CONNECT_TIMEOUT", 1.0)
    # A generous grace: neither the straggler reaper nor the handshake's
    # own deadline may end the connection before the handshake lands.
    monkeypatch.setattr(mcp_servers, "_CONNECT_STRAGGLER_GRACE_S", 60.0)
    pidfile, go = tmp_path / "child.pid", tmp_path / "go"
    config = _spawn_gated_config(pidfile, go, "gated-orphan")
    manager = MCPManager()
    errors: list[BaseException] = []
    waiter = threading.Thread(
        target=_run_under_hook,
        args=(hook, partial(manager.connect, config), errors),
    )
    try:
        waiter.start()
        waiter.join(30)
        assert not waiter.is_alive(), "the stopped connect() never returned"
        assert len(errors) == 1 and isinstance(errors[0], KeyboardInterrupt), errors
        child_pid = _read_child_pid(pidfile)
        assert _pid_alive(child_pid), "child should still be waiting to serve"
        [conn] = manager._orphans
        assert conn.error == "connection timed out"
        # The handshake lands now, before the maintainer's own deadline.
        go.write_text("go", encoding="utf-8")
        assert conn.finished.wait(20), (
            "the orphaned connection parked for ever: its stop was never signalled"
        )
        assert [tool.name for tool in conn.tools] == ["sentinel"], (
            f"the handshake never landed, so nothing was parked: {conn.error}"
        )
        assert _wait_pid_dead(child_pid, 20.0), "the orphaned connection's child survived"
        deadline = time.monotonic() + 10
        while manager._orphans and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not manager._orphans, "the finished orphan was kept until the shutdown"
    finally:
        go.write_text("go", encoding="utf-8")
        manager.shutdown()
        if waiter.ident is not None:
            waiter.join(30)


@pytest.mark.slow
def test_connect_timeout_straggler_killed_after_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even without shutdown, the stuck task is cancelled after a grace."""
    monkeypatch.setattr(mcp_servers, "CONNECT_TIMEOUT", 1.0)
    pidfile = tmp_path / "child.pid"
    manager = MCPManager()
    try:
        conn = manager.connect(_spawn_silent_config(pidfile, "silent-grace"))
        assert conn.error, "timed-out connect must stamp an error"
        child_pid = _read_child_pid(pidfile)
        grace = mcp_servers._CONNECT_STRAGGLER_GRACE_S
        assert _wait_pid_dead(child_pid, grace + 15.0), (
            "silent MCP child survived past the straggler grace period — "
            "the stuck handshake task was never cancelled"
        )
    finally:
        manager.shutdown()
