# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-16 (sorcar-tools): ``make_mcp_tools`` must not connect serially.

``make_mcp_tools`` runs on the task thread while the agent builds its
tools.  It used to call ``MCPManager.connect`` once per configured
server, and each call blocks for up to ``CONNECT_TIMEOUT`` (60 s) when
the server accepts the transport but never finishes the MCP handshake
(a stdio child that does not speak MCP, a URL that accepts TCP and
never answers).  With N such servers every task start stalled for
N x 60 s even though the handshakes are independent tasks on the
manager's loop.  ``MCPManager.connect_all`` now starts every
connection first and waits for all of them under one shared deadline.

Real end-to-end: two real stdio children are spawned through the real
MCP transport; ``CONNECT_TIMEOUT`` is shortened so the serial cost is
measurable (>= 2 x timeout) against the fixed one (~1 x timeout).
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

from kiss.agents.sorcar import mcp_servers
from kiss.agents.sorcar.mcp_servers import (
    MCPManager,
    MCPServerConfig,
    make_mcp_tools,
)
from kiss.tests.agents.sorcar.mcp_config_seed import seed_mcp_server

_TIMEOUT_S = 2.0


_SILENT_CHILD = (
    "import pathlib, sys, time\n"
    "for marker in sys.argv[2:]:\n"
    "    pathlib.Path(marker).touch()\n"
    "time.sleep(float(sys.argv[1]))\n"
)


def silent_config(
    name: str, lifetime: float = 300.0, started: Path | None = None,
) -> MCPServerConfig:
    """A real stdio child that never speaks MCP, so its handshake never ends.

    The one silent server of the MCP tests of this group; the other
    modules import it.

    Args:
        name: The server's name.
        lifetime: Seconds the child lives when nothing ends it sooner.
        started: A file the child creates as it starts, or ``None``.

    Returns:
        The server's configuration.
    """
    markers = () if started is None else (str(started),)
    return MCPServerConfig(
        name=name,
        transport="stdio",
        command=sys.executable,
        args=("-c", _SILENT_CHILD, str(lifetime), *markers),
    )


_START_CODE = MCPManager._start.__code__
_AWAIT_CODE = MCPManager._await_ready.__code__


class _ConnectPhases:
    """Profile hook recording, in order, each connection start and each wait's deadline."""

    def __init__(self) -> None:
        self.phases: list[tuple[str, float | None]] = []

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        if event != "call":
            return
        if frame.f_code is _START_CODE:
            self.phases.append(("start", None))
        elif frame.f_code is _AWAIT_CODE:
            self.phases.append(("await", frame.f_locals["deadline"]))


def _record_phases(call: Any, *args: Any) -> tuple[Any, list[tuple[str, float | None]]]:
    """Run ``call(*args)`` on this thread under :class:`_ConnectPhases`; restore the profiler."""
    hook = _ConnectPhases()
    previous = sys.getprofile()
    sys.setprofile(hook)
    try:
        result = call(*args)
    finally:
        sys.setprofile(previous)
    return result, hook.phases


def _assert_shared_deadline(phases: list[tuple[str, float | None]], count: int) -> None:
    """Every connection started before any wait, and every wait got one deadline."""
    assert [kind for kind, _ in phases] == ["start"] * count + ["await"] * count, phases
    deadlines = {deadline for kind, deadline in phases if kind == "await"}
    assert len(deadlines) == 1, f"each handshake got its own deadline: {phases}"


@pytest.fixture
def isolated_homes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point every user-level config location into *tmp_path*, which gets a ``project``.

    The servers a test connected through a manager ``MCPManager.instance``
    keeps (``make_mcp_tools``) are disconnected afterwards, also when the
    test failed before its own ``shutdown``: a manager keeps its children
    for the idle timeout, so they would outlive the test.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path / ".kisshome"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / ".claudehome"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    (tmp_path / "project").mkdir()
    yield tmp_path
    MCPManager.disconnect_existing()


def test_make_mcp_tools_waits_for_silent_servers_concurrently(
    isolated_homes: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two servers stuck mid-handshake cost one CONNECT_TIMEOUT, not two."""
    monkeypatch.setattr(mcp_servers, "CONNECT_TIMEOUT", _TIMEOUT_S)
    project = isolated_homes / "project"
    seed_mcp_server(silent_config("silent_one"), "user", str(project))
    seed_mcp_server(silent_config("silent_two"), "user", str(project))
    manager = MCPManager.instance()
    try:
        started = time.monotonic()
        tools, phases = _record_phases(make_mcp_tools, str(project))
        elapsed = time.monotonic() - started
    finally:
        manager.shutdown()
    assert tools == []
    assert elapsed >= _TIMEOUT_S, "a silent server must still cost its handshake deadline"
    _assert_shared_deadline(phases, 2)
    assert elapsed < 60, elapsed  # a deadlock guard; the overlap is checked above


def test_connect_all_returns_one_connection_per_config(
    isolated_homes: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``connect_all`` keeps the input order and stamps every timed-out connection."""
    monkeypatch.setattr(mcp_servers, "CONNECT_TIMEOUT", _TIMEOUT_S)
    manager = MCPManager()
    try:
        configs = [silent_config("silent_a"), silent_config("silent_b")]
        conns, phases = _record_phases(manager.connect_all, configs)
        _assert_shared_deadline(phases, 2)
        assert [conn.config.name for conn in conns] == ["silent_a", "silent_b"]
        assert all(conn.session is None for conn in conns)
        assert all(conn.error == "connection timed out" for conn in conns)
        # A shut-down manager answers at once with failed records.
        manager.shutdown()
        conns = manager.connect_all(configs)
        assert [conn.error for conn in conns] == ["manager shut down"] * 2
    finally:
        manager.shutdown()


_FASTMCP_SCRIPT = '''
import sys

from mcp.server.fastmcp import FastMCP

mcp = FastMCP(sys.argv[1])


@mcp.tool()
def ping() -> str:
    """Return this server's name."""
    return sys.argv[1]


if __name__ == "__main__":
    mcp.run()
'''


def _fastmcp_config(script: Path, name: str) -> MCPServerConfig:
    """A real FastMCP stdio server exposing one ``ping`` tool."""
    return MCPServerConfig(
        name=name, transport="stdio", command=sys.executable, args=(str(script), name),
    )


def test_batch_larger_than_the_pool_cap_keeps_every_member_until_its_tools_are_read(
    isolated_homes: Path,
) -> None:
    """Nine healthy servers (cap 8) all yield their tools; none is evicted mid-batch.

    Regression: ``connect_all`` evicted once per started connection,
    sparing only that connection, so once nine connections existed the
    already-ready ``srv0`` was torn down before ``make_mcp_tools`` read
    its tools and the run lost a configured server ("evicted").
    """
    project = isolated_homes / "project"
    script = project / "srv.py"
    script.write_text(_FASTMCP_SCRIPT, encoding="utf-8")
    names = [f"srv{i}" for i in range(9)]
    for name in names:
        seed_mcp_server(_fastmcp_config(script, name), "user", str(project))
    manager = MCPManager.instance()
    try:
        # srv0 is ready (and therefore evictable) before the batch starts.
        first = manager.connect(_fastmcp_config(script, "srv0"))
        assert first.session is not None, first.error
        tools = make_mcp_tools(str(project))
        assert sorted(tool.__name__ for tool in tools) == sorted(f"{n}_ping" for n in names)
        assert first.error == "", first.error
        srv0_ping = next(tool for tool in tools if tool.__name__ == "srv0_ping")
        assert "srv0" in str(srv0_ping())
    finally:
        manager.shutdown()


class _EvictAsTheBatchReturns:
    """Profile hook: as ``connect_all`` returns its batch, another startup evicts it."""

    def __init__(self, manager: MCPManager, other: MCPServerConfig) -> None:
        self.manager = manager
        self.other = other

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        if event == "return" and frame.f_code is MCPManager.connect_all.__code__:
            sys.setprofile(None)
            assert self.manager.connect(self.other).session is not None
            for conn in arg:
                assert conn.finished.wait(20), "the batch was not evicted"


def test_a_server_evicted_before_its_tools_are_registered_still_yields_them(
    isolated_homes: Path,
) -> None:
    """A ready server another task's startup evicts right after the batch still gets its wrappers.

    ``make_mcp_tools`` skipped a server whose ``session`` was gone by
    the time it read the batch, although its tools had been discovered:
    a concurrent startup enforcing the pool cap evicted the idle, ready
    connection in that window, and the task ran without the server for
    good (no wrapper, so nothing to reconnect on call).  The wrappers
    are now built from the discovered tools; a call reconnects.
    """
    project = isolated_homes / "project"
    script = project / "srv.py"
    script.write_text(_FASTMCP_SCRIPT, encoding="utf-8")
    seed_mcp_server(_fastmcp_config(script, "srva"), "user", str(project))
    stale = MCPManager._instance
    if stale is not None:
        stale.shutdown()
    manager = MCPManager(max_connections=1)
    MCPManager._instance = manager
    try:
        previous = sys.getprofile()
        sys.setprofile(_EvictAsTheBatchReturns(manager, _fastmcp_config(script, "srvb")))
        try:
            tools = make_mcp_tools(str(project))
        finally:
            sys.setprofile(previous)
        assert [tool.__name__ for tool in tools] == ["srva_ping"]
        assert "srva" in str(tools[0]())
    finally:
        manager.shutdown()
