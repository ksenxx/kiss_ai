# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-20, slice B6 (mcp_servers / mcp_oauth).

F1: a connection whose handshake lands in the instant its connect
deadline passes was orphaned under a live lease (the session closed
under another task's tool call, the healthy child killed).
F2: ``FileTokenStorage.clear`` unlinked outside the inter-process lock
``put`` holds, so a concurrent refresh re-created the stale file.
F3: ``MCPLoginSession.start`` ignored the cooperative tool interrupt
while waiting for the authorization URL.

Real manager, real FastMCP stdio child, real file locks and real
sockets; no mocks of the code under test.
"""

from __future__ import annotations

import asyncio
import socket
import sys
import threading
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

import pytest

from kiss.agents.sorcar import mcp_servers
from kiss.agents.sorcar.mcp_oauth import MCPLoginSession
from kiss.agents.sorcar.mcp_servers import FileTokenStorage, MCPManager, MCPServerConfig
from kiss.core import file_lock, tool_interrupt
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.locked import locked_call
from kiss.core.processes import pid_alive
from kiss.tests.agents.sorcar.test_mcp_connection_lifecycle import (
    _config,
    _wait_for_pid_file,
    server_script,  # noqa: F401  (fixture)
)

_WAIT = 30.0


class _CallProbe:
    """Profile hook that sets ``seen`` when *code* is called from *caller*.

    Installed by :func:`_run_probed` on one worker thread only, so the
    test knows that worker reached a real point of the code under test.
    """

    def __init__(self, code: CodeType, caller: CodeType) -> None:
        self.code = code
        self.caller = caller
        self.seen = threading.Event()

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        """Set ``seen`` at the probed call."""
        back = frame.f_back
        if (
            event == "call"
            and frame.f_code is self.code
            and back is not None
            and back.f_code is self.caller
        ):
            self.seen.set()


def _run_probed(
    probe: _CallProbe, fn: Callable[[], object], errors: list[BaseException],
) -> None:
    """Run *fn* with *probe* as this thread's profile hook; record what it raises."""
    previous = sys.getprofile()
    sys.setprofile(probe)
    try:
        fn()
    except BaseException as exc:  # noqa: BLE001
        errors.append(exc)
    finally:
        sys.setprofile(previous)


def _hold_loop(held: threading.Event, gate: threading.Event) -> None:
    """Loop-thread callback: block the manager's loop until *gate* opens."""
    held.set()
    gate.wait(_WAIT)


@pytest.fixture
def manager() -> Iterator[MCPManager]:
    """A private manager, always shut down."""
    mgr = MCPManager(idle_timeout_s=60.0, max_connections=4, health_interval_s=5.0)
    try:
        yield mgr
    finally:
        mgr.shutdown()


def test_handshake_landing_at_the_deadline_keeps_the_leased_connection(
    manager: MCPManager,
    server_script: Path,  # noqa: F811
    tmp_path: Path,
    real_stdin: None,
) -> None:
    """F1: ``_await_ready`` past its deadline must keep a connection that just became ready."""
    pid_file = tmp_path / "pid"
    # The manager's loop is held, so the handshake cannot land before
    # the waiter has found its deadline over with the connection unready.
    held, gate = threading.Event(), threading.Event()
    manager._loop.call_soon_threadsafe(_hold_loop, held, gate)
    waiter_error: list[BaseException] = []
    try:
        assert held.wait(_WAIT)
        key, conn = manager._start(_config(server_script, pid_file))
        # The deadline is already over: the wait returns at once and the
        # orphaning step queues on the manager lock the test holds.
        timed_out = _CallProbe(locked_call.__code__, MCPManager._await_ready.__code__)
        waiter = threading.Thread(
            target=_run_probed,
            args=(timed_out, lambda: manager._await_ready(key, conn, 0.0), waiter_error),
            name="late-waiter",
        )
        with manager._lock:
            waiter.start()
            assert timed_out.seen.wait(_WAIT), "the waiter never took the timeout path"
            assert not conn.ready.is_set()
            # The handshake lands while the waiter is queued on the lock ...
            gate.set()
            assert conn.ready.wait(_WAIT) and conn.error == ""
            # ... and another task leases the connection before it gets in.
            leased, session = manager._lease(key, [])
            assert leased is conn and session is not None
    finally:
        gate.set()
    waiter.join(_WAIT)
    assert not waiter.is_alive() and waiter_error == []
    try:
        assert manager._connections.get(key) is conn
        assert conn.error == ""
        assert not conn.stop.is_set()
        future = asyncio.run_coroutine_threadsafe(
            session.call_tool("add", {"a": 2, "b": 3}, read_timeout_seconds=timedelta(seconds=20)),
            manager._loop,
        )
        assert mcp_servers._result_text(future.result(30.0)) == "5"
    finally:
        locked_call(manager._lock, mcp_servers._release_lease, conn)
    assert pid_alive(_wait_for_pid_file(pid_file))
    assert manager.call_tool(key, "add", {"a": 1, "b": 1}) == "2"
    assert manager._orphans == []


def test_clear_waits_for_a_concurrent_token_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F2: ``clear`` takes the store lock, so a paused read-modify-write cannot undo it."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "home"))
    storage = FileTokenStorage("srv")
    storage.put("client_info", {"client_id": "stale"})
    tokens = {"access_token": "t", "token_type": "bearer"}
    cleared: list[bool] = []
    written = threading.Event()
    errors: list[BaseException] = []

    def refresh() -> None:
        # The real writer: a token refresh queued behind the lock holder.
        storage.put("tokens", tokens)
        written.set()

    # Each probe fires as its worker makes a real attempt at the store
    # lock, which fails while the test holds it.
    probes = [
        _CallProbe(file_lock._try_lock.__code__, file_lock.lock_exclusive.__code__)
        for _ in range(2)
    ]
    threads = [
        threading.Thread(
            target=_run_probed,
            args=(probes[0], lambda: cleared.append(storage.clear()), errors),
            name="clearer",
        ),
        threading.Thread(
            target=_run_probed, args=(probes[1], refresh, errors), name="refresher",
        ),
    ]
    # A refresh in another kiss process holds the store lock: neither
    # the clear nor a further write may land until it lets go.
    try:
        with exclusive_file_lock(storage._lock_path):
            for thread in threads:
                thread.start()
            for probe, thread in zip(probes, threads, strict=True):
                assert probe.seen.wait(_WAIT), f"{thread.name} never tried the lock"
            assert cleared == [], "clear did not wait for the lock holder"
            assert not written.is_set()
            assert storage.path.exists()
    finally:
        for thread in threads:
            if thread.ident is not None:
                thread.join(_WAIT)
    assert not any(thread.is_alive() for thread in threads)
    assert errors == []
    assert cleared == [True] and written.is_set()
    # The two land in either order once the holder is gone; the write
    # starts from the stored data of its turn, so the stale client
    # registration never survives the clear by riding on a refresh.
    if storage.path.exists():
        assert storage._read() == {"tokens": tokens, "expires_at": None}
        assert storage.clear() is True
    assert not storage.path.exists()
    assert storage.clear() is False


def test_start_url_wait_stops_within_a_slice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mcp_redirect_port: int,
) -> None:
    """F3: a Stop during ``start``'s URL wait is honoured in the next 0.1 s slice."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("KISS_MCP_CLIENT_METADATA_URL", raising=False)
    # Accepts the connection and never answers: no URL, no finish.
    mute = socket.socket()
    mute.bind(("127.0.0.1", 0))
    mute.listen()
    cfg = MCPServerConfig(
        name="mute",
        transport="http",
        url=f"http://127.0.0.1:{mute.getsockname()[1]}/mcp",
    )
    previous = MCPLoginSession._active
    calls: list[tool_interrupt.ToolCallToken] = []
    errors: list[BaseException] = []

    def connect() -> None:
        token = tool_interrupt.new_tool_call("connect_mcp_server")
        calls.append(token)
        tool_interrupt.register_tool_call(token)
        try:
            MCPLoginSession.start(cfg, wait_seconds=_WAIT)
        finally:
            tool_interrupt.unregister_tool_call(token)

    # Fires as ``start`` enters a slice of its URL wait.
    in_url_wait = _CallProbe(
        tool_interrupt.call_without_injection.__code__, MCPLoginSession.start.__code__,
    )
    worker = threading.Thread(
        target=_run_probed, args=(in_url_wait, connect, errors), daemon=True,
    )
    try:
        worker.start()
        assert in_url_wait.seen.wait(_WAIT), "start never reached its URL wait"
        assert worker.ident is not None
        assert tool_interrupt.interrupt_tool_call(worker.ident, "connect_mcp_server")
        worker.join(_WAIT)
        assert not worker.is_alive(), "the wait ignored the Stop"
        assert [type(exc) for exc in errors] == [tool_interrupt.ToolCallInterrupted]
        # The cooperative check ended the wait: the watchdog's injected
        # interrupt (the only exit before the fix) never fired.
        assert not calls[0].injected
        session = MCPLoginSession.active("mute")
        assert session is not None and not session.ready and not session.done
    finally:
        session = MCPLoginSession._active
        if session is not None and session is not previous:
            session.cancel()
            session.wait(5.0)
        MCPLoginSession._active = previous
        mute.close()
