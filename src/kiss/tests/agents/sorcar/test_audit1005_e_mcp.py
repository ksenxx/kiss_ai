# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-05 scope E: the MCP health ping and in-flight tool calls.

``_park_until_stopped`` skips the idle ping while a call is in flight,
but a call that starts AFTER the ping was sent and before the server
answers it is not protected: a server busy in a sync handler cannot
answer, the ping times out, and the session is unwound under the live
call.  A ping that times out while a call is in flight is now
inconclusive (the server is busy, not dead) and the task keeps parking;
a dead server is caught by the call's own timeout.

Real FastMCP stdio subprocess, no signal and no pid.  The server's loop
is kept busy by a handler that returns once the test creates a file; it
is called on the session itself, past the manager, so the manager counts
no call in flight and its health loop pings a server that cannot answer.
The loop thread is held as the deadline of that ping fires, the manager's
call is leased while it is held, and only then is the timeout decided:
the interleaving is placed, not left to the scheduler.
"""

from __future__ import annotations

import asyncio
import sys
import threading
from asyncio.timeouts import Timeout
from functools import partial
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.mcp_servers import MCPManager, MCPServerConfig, _connection_key
from kiss.tests.conftest import wait_for
from kiss.tests.server.pause import Pause, Pauses

_SERVER_SCRIPT = '''
import os, time

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("psrv")


@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two integers and return the sum."""
    return a + b


@mcp.tool()
async def busy_until(path: str) -> str:
    """Keep the server's loop busy, no request answered, until *path* exists."""
    deadline = time.monotonic() + 120  # a server whose test died frees itself
    while not os.path.exists(path) and time.monotonic() < deadline:
        time.sleep(0.01)
    return "free"


if __name__ == "__main__":
    mcp.run()
'''

_HEALTH_INTERVAL = 3.0  # also the ping timeout


class _HealthLoop:
    """What the health loop on *loop_thread* does, noted at the waits it starts.

    Its two methods are matchers of a :class:`Pause`, run on the entering thread.
    """

    def __init__(self, loop_thread: threading.Thread) -> None:
        self._loop_thread = loop_thread
        self._pinging = False  # the wait the loop is in is a ping's, not a park
        self._ping_expired = False
        self.parked_busy = threading.Event()  # parked again after a ping that expired

    def starts_wait(self, frame_locals: dict[str, Any]) -> bool:
        """Note the wait the loop starts, a ping or a park; never hold it.

        A park that follows the expired ping is the busy branch: a ping
        that times out with no call in flight raises instead.
        """
        if threading.current_thread() is self._loop_thread:
            awaited = getattr(frame_locals.get("fut"), "__qualname__", "")
            if awaited == "ClientSession.send_ping":
                self._pinging = True
            elif awaited == "Event.wait":
                self._pinging = False
                if self._ping_expired:
                    self.parked_busy.set()
        return False

    def ping_expires(self, _frame_locals: dict[str, Any]) -> bool:
        """Hold the loop thread as the deadline of its outstanding ping fires."""
        if threading.current_thread() is self._loop_thread and self._pinging:
            self._ping_expired = True
            return True
        return False


def _leased(conn: Any) -> bool:
    """Whether the manager counts a call in flight on *conn*."""
    return bool(conn.in_flight == 1)


def _add(manager: MCPManager, key: str, answer: list[str]) -> None:
    """Call the server's ``add`` through the manager, as an agent's tool call does."""
    answer.append(manager.call_tool(key, "add", {"a": 1, "b": 2}))


def test_a_ping_outstanding_when_a_call_starts_does_not_tear_down_the_session(
    tmp_path: Path, real_stdin: None,
) -> None:
    """Placed order: ping unanswered; its deadline fires; call leased; timeout decided."""
    script = tmp_path / "psrv.py"
    script.write_text(_SERVER_SCRIPT, encoding="utf-8")
    free = tmp_path / "free"
    config = MCPServerConfig(
        name="psrv", transport="stdio", command=sys.executable, args=(str(script),),
    )
    key = _connection_key(config)
    manager = MCPManager(
        idle_timeout_s=3600, max_connections=2, health_interval_s=_HEALTH_INTERVAL,
    )
    answer: list[str] = []
    caller = threading.Thread(target=_add, args=(manager, key, answer), daemon=True)
    health = _HealthLoop(manager._thread)
    # vars(): the type stubs do not declare the private deadline callback.
    expiry = Pause(vars(Timeout)["_on_timeout"].__code__, health.ping_expires)
    try:
        with Pauses(expiry, Pause(asyncio.wait_for.__code__, health.starts_wait)):
            conn = manager.connect(config)
            assert conn.session is not None, conn.error
            # Past the manager: nothing is in flight for it, so its health loop pings.
            busy = asyncio.run_coroutine_threadsafe(
                conn.session.call_tool("busy_until", {"path": str(free)}), manager._loop,
            )
            assert expiry.paused.wait(30), "no ping of the busy server expired"
            caller.start()
            assert wait_for(partial(_leased, conn)), "the call never leased the connection"
            expiry.release()  # the timeout is decided with the call in flight
            assert health.parked_busy.wait(30), (
                f"the ping timeout unwound the session: {conn.error}"
            )
            assert not expiry.expired, "the timeout was decided before the call was leased"
        free.touch()
        caller.join(timeout=60)
        assert not caller.is_alive(), "the in-flight call was stranded by the ping timeout"
        assert answer == ["3"], f"the in-flight call was broken by the ping: {answer}"
        assert not busy.result(timeout=30).isError
        assert not conn.error, conn.error
        assert conn.session is not None, "the busy connection was torn down"
        assert manager._connections.get(key) is conn
        assert manager.call_tool(key, "add", {"a": 2, "b": 2}) == "4"
    finally:
        free.touch()  # a failed run frees the server too
        try:
            manager.shutdown()
        finally:
            if caller.ident is not None:
                caller.join(timeout=10)
