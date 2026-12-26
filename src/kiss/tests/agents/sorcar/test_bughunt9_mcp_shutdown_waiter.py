# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bughunt 9 (SORCAR-EXT): shutdown must unblock stuck connect() waiters.

``MCPManager.connect`` blocks on ``conn.ready.wait(CONNECT_TIMEOUT)``
(60 s) and relies on ``_maintain_connection``'s ``finally`` clause to
set ``ready``.  But when ``disconnect_all``/``shutdown`` tears the
manager down while a connection task is still stuck mid-handshake
(e.g. a stdio child that never speaks MCP, so ``session.initialize()``
never returns), setting the ``stop`` event does nothing — the task is
not parked on ``stop.wait()`` — and once ``shutdown`` stops the event
loop the frozen task's ``finally`` can never run.  ``conn.ready`` is
therefore never set and every thread blocked in ``connect()`` burns
the full 60-second CONNECT_TIMEOUT even though the manager already
knows the connection is dead.

The fix makes ``disconnect_all`` cancel a task that did not unwind in
time and always stamp ``conn.error`` + set ``conn.ready`` itself, so
waiters return promptly with a proper error.

Real end-to-end test: a real subprocess child is spawned through the
real MCP stdio transport; no mocks.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

from kiss.agents.sorcar.mcp_servers import MCPManager, MCPServerConfig

_PROMPT_DEADLINE = 30.0


@pytest.mark.slow
def test_shutdown_unblocks_stuck_connect_waiter(tmp_path: Path) -> None:
    """A connect() blocked on a silent server returns promptly on shutdown."""
    spawned = tmp_path / "spawned"
    config = MCPServerConfig(
        name="silent",
        transport="stdio",
        command=sys.executable,
        args=(
            "-c",
            "import pathlib, sys, time; pathlib.Path(sys.argv[1]).touch(); time.sleep(120)",
            str(spawned),
        ),
    )
    manager = MCPManager()
    elapsed: list[float] = []
    errors: list[str] = []
    sessions: list[object] = []

    def do_connect() -> None:
        started = time.monotonic()
        conn = manager.connect(config)
        elapsed.append(time.monotonic() - started)
        errors.append(conn.error)
        sessions.append(conn.session)

    waiter = threading.Thread(target=do_connect, daemon=True)
    waiter.start()
    try:
        # The silent child exists, so connect() is mid-handshake.
        deadline = time.monotonic() + _PROMPT_DEADLINE
        while not spawned.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert spawned.exists(), "the silent server was never spawned"
        assert waiter.is_alive(), "connect() should still be blocked mid-handshake"
    finally:
        # Always kills the silent child, even when an assertion above fails.
        manager.shutdown()
    waiter.join(timeout=_PROMPT_DEADLINE)
    assert not waiter.is_alive(), (
        "connect() stayed blocked after shutdown — the waiter was left to "
        "burn the full CONNECT_TIMEOUT"
    )
    assert sessions == [None]
    assert errors[0], "a torn-down connection must carry an error"
    assert elapsed[0] < _PROMPT_DEADLINE
