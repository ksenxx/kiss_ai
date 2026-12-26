# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``MCPManager.connect`` never returns a connection that is still pending.

``connect`` registers the connection under the manager lock, then
checks ``_shut_down`` outside it.  A shutdown that began in between
(after ``_connection_for`` returned, before the check) used to make
``connect`` return the brand-new record at once, with ``ready`` clear,
``error`` empty and ``session`` ``None``: the caller saw neither a
session nor a failure.  ``disconnect_all`` stamps every registered
connection a moment later, so ``connect`` must keep waiting on
``ready`` and let that stamp (or the handshake) decide; only the
shut-down manager's never-started failure record returns at once.

The interleaving is forced with a profile hook on the two real
threads (only on them): the connecting thread parks as ``_connection_for``
returns until the shutdown thread has raised the flag, and the shutdown
thread parks at ``disconnect_all`` until the connecting thread has
either entered its wait on ``ready`` or returned.  The MCP child is a
real stdio subprocess that never speaks MCP, so the handshake cannot
finish on its own; it ends when the transport closes its stdin.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from types import FrameType
from typing import Any

import pytest

from kiss.agents.sorcar import mcp_servers
from kiss.agents.sorcar.mcp_servers import MCPManager, MCPServerConfig
from kiss.core import tool_interrupt

# Lives until the transport closes its stdin, at most 60 s: a leaked child ends on its own.
_SILENT = (
    "import os, sys, threading\n"
    "reader = threading.Thread(target=sys.stdin.read, daemon=True)\n"
    "reader.start()\nreader.join(60)\nos._exit(0)\n"
)


def _silent_config(name: str) -> MCPServerConfig:
    """A real stdio child that never speaks MCP."""
    return MCPServerConfig(
        name=name, transport="stdio", command=sys.executable, args=("-c", _SILENT),
    )


class _Interleaver:
    """Profile hook that sequences the connecting and the shutdown thread."""

    def __init__(self) -> None:
        self.connection_registered = threading.Event()
        self.shutdown_flagged = threading.Event()
        self.connector_settling = threading.Event()  # in its ``ready`` wait, or returned
        self.held: list[bool] = []

    def __call__(self, frame: FrameType, event: str, _arg: Any) -> None:
        code = frame.f_code
        if event == "return" and code is MCPManager._connection_for.__code__:
            self.connection_registered.set()
            self.shutdown_flagged.wait(10)
        elif event == "call" and code is MCPManager.disconnect_all.__code__:
            self.shutdown_flagged.set()
            self.held.append(self.connector_settling.wait(10))
        elif (
            event == "call"
            and code is tool_interrupt.wait_interruptible.__code__
            and self.shutdown_flagged.is_set()
            and threading.current_thread().name == "connector"
        ):
            self.connector_settling.set()


def _profiled(gates: _Interleaver, body: Callable[[], object]) -> None:
    """Thread body: run *body* under the profile hook *gates*, on this thread only."""
    sys.setprofile(gates)
    try:
        body()
    finally:
        sys.setprofile(None)
        gates.connector_settling.set()  # a thread that is done holds nobody up


def test_connect_during_shutdown_returns_a_settled_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mcp_servers, "CONNECT_TIMEOUT", 30.0)
    monkeypatch.setattr(mcp_servers, "_DISCONNECT_WAIT_S", 1.0)
    manager = MCPManager()
    gates = _Interleaver()
    result: dict[str, Any] = {}

    def connect() -> None:
        conn = manager.connect(_silent_config("silent-race"))
        # Snapshot at the moment of return: disconnect_all stamps the
        # record a little later, which would hide a premature return.
        result["ready"] = conn.ready.is_set()
        result["error"] = conn.error
        result["session"] = conn.session

    connector = threading.Thread(target=_profiled, args=(gates, connect), name="connector")
    shutter = threading.Thread(
        target=_profiled, args=(gates, manager.shutdown), name="shutter",
    )
    try:
        connector.start()
        assert gates.connection_registered.wait(10), "connect never registered"
        shutter.start()
        connector.join(30)
        shutter.join(30)
    finally:
        gates.shutdown_flagged.set()
        gates.connector_settling.set()
        manager.shutdown()
        for thread in (connector, shutter):
            if thread.ident is not None:
                thread.join(30)
    assert not connector.is_alive() and not shutter.is_alive()
    # The shutdown went on only once the connector waited on ``ready`` or had returned.
    assert gates.held == [True], gates.held
    assert result["ready"], "connect returned a still-pending connection"
    assert result["error"] and result["session"] is None


if __name__ == "__main__":
    pytest.main([__file__])
