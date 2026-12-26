# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regression tests for Wave2-Fixer-4's bug fixes.

Covers findings #2, #3, #7, #14, and #17 of ``tmp/findings-4.md``:

* #2 — ``MCPManager.call_tool`` snapshots ``conn.session`` once, so the
  manager-loop thread nulling the session between the check and the use
  (TOCTOU) yields the friendly ``"Error: ..."`` string instead of an
  ``AttributeError`` escaping the tool wrapper.
* #3 — a ``connect()`` timeout tears the straggler connection down
  (removed from the manager, stop signalled) instead of leaving a
  poisoned record that a late success turns into contradictory
  session-set-but-error-marked state with a leaked server task.
* #7 — ``_bash_streaming``'s timeout timer racing a naturally finishing
  command no longer discards a completed command's output (a natural
  exit status is trusted over the spurious ``timed_out`` flag); genuine
  timeouts are still reported.
* #14 — ``Write`` writes content verbatim (``newline=""``), matching
  ``Edit``, so a Write-then-read round trip is byte-identical.
* #17 — ``MCPServerConfig`` carries no bookkeeping about which config
  file it came from, so re-discovering the same server from a different
  file yields an equal config and reuses the healthy connection instead
  of reconnecting.

No mocks, patches, or fakes: a real FastMCP stdio server subprocess and
real shell subprocesses are used throughout.  (The #2 test drives the
race by performing, from a plain thread, the exact ``conn.session``
transitions ``_maintain_connection``'s ``finally`` performs on the
manager loop, with a tiny GIL switch interval so the two-bytecode
check-to-use window is actually hit.)
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest

import kiss.agents.sorcar.mcp_servers as mcp_servers_module
from kiss.agents.sorcar.mcp_servers import (
    MCPManager,
    MCPServerConfig,
    claude_project_mcp_config_path,
    load_mcp_servers,
    project_mcp_config_path,
)
from kiss.agents.sorcar.useful_tools import UsefulTools

_SERVER_SCRIPT = '''
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("testsrv")


@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two integers and return the sum."""
    return a + b


if __name__ == "__main__":
    mcp.run()
'''

_SLOW_SERVER_SCRIPT = '''
import time

time.sleep(6)

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("slowsrv")


@mcp.tool()
def ping() -> str:
    """Return pong."""
    return "pong"


if __name__ == "__main__":
    mcp.run()
'''


def _stdio_config(
    tmp_path: Path, name: str = "testsrv", script_body: str = _SERVER_SCRIPT,
) -> MCPServerConfig:
    """Return a stdio server config running a real FastMCP test server."""
    script = tmp_path / f"{name}.py"
    script.write_text(script_body, encoding="utf-8")
    return MCPServerConfig(
        name=name,
        transport="stdio",
        command=sys.executable,
        args=(str(script),),
    )


def test_source_change_reuses_live_connection(
    tmp_path: Path, real_stdin: None,
) -> None:
    """The same server re-discovered from another file is not reconnected.

    Pre-fix ``MCPServerConfig`` carried a bookkeeping ``source`` label
    that took part in equality, so an identical server whose config
    moved (e.g. from ``.mcp.json`` to ``.kiss/mcp.json``) compared
    unequal and the healthy connection was torn down and re-established.
    """
    script = _stdio_config(tmp_path)
    entry = {"mcpServers": {"testsrv": {"command": script.command, "args": list(script.args)}}}
    claude_file = claude_project_mcp_config_path(str(tmp_path))
    claude_file.write_text(json.dumps(entry), encoding="utf-8")
    cfg = load_mcp_servers(str(tmp_path))["testsrv"]
    claude_file.unlink()
    native_file = project_mcp_config_path(str(tmp_path))
    native_file.parent.mkdir()
    native_file.write_text(json.dumps(entry), encoding="utf-8")
    moved = load_mcp_servers(str(tmp_path))["testsrv"]
    assert moved == cfg
    manager = MCPManager()
    try:
        conn1 = manager.connect(cfg)
        assert conn1.error == ""
        assert conn1.session is not None
        conn2 = manager.connect(moved)
        assert conn2 is conn1, "healthy connection was torn down on a source change"
        assert manager.call_tool("testsrv", "add", {"a": 2, "b": 3}) == "5"
    finally:
        manager.shutdown()



@pytest.mark.slow
def test_call_tool_session_nulled_between_check_and_use(
    tmp_path: Path, real_stdin: None,
) -> None:
    """``call_tool`` never leaks an ``AttributeError`` when the session dies.

    A plain thread performs the exact write ``_maintain_connection``'s
    ``finally`` performs on the manager loop (``conn.session = None``,
    here alternated with the live session so the loop can keep making
    real calls) while the caller thread invokes ``call_tool``.  A tiny
    GIL switch interval makes the two-bytecode window between the
    ``conn.session is None`` check and the ``conn.session.call_tool``
    attribute access get hit.  Pre-fix this raised ``AttributeError``
    out of the tool wrapper; post-fix every call returns a string (the
    result or the friendly not-connected error).
    """
    manager = MCPManager()
    try:
        cfg = _stdio_config(tmp_path)
        conn = manager.connect(cfg)
        assert conn.error == ""
        assert conn.session is not None
        real_session = conn.session
        stop = threading.Event()
        escaped: list[BaseException] = []

        def flipper() -> None:
            while not stop.is_set():
                conn.session = None
                conn.session = real_session

        def caller() -> None:
            deadline = time.monotonic() + 25
            while time.monotonic() < deadline and not stop.is_set() and not escaped:
                try:
                    result = manager.call_tool("testsrv", "add", {"a": 1, "b": 2})
                except BaseException as exc:  # noqa: BLE001 - recorded for assertion
                    escaped.append(exc)
                    return
                if not isinstance(result, str):
                    escaped.append(TypeError(f"non-string result: {result!r}"))
                    return

        flip_threads = [threading.Thread(target=flipper, daemon=True) for _ in range(3)]
        call_threads = [threading.Thread(target=caller, daemon=True) for _ in range(4)]
        started: list[threading.Thread] = []
        old_interval = sys.getswitchinterval()
        try:
            sys.setswitchinterval(1e-6)
            for thread in flip_threads + call_threads:
                thread.start()
                started.append(thread)
            for thread in call_threads:
                thread.join(timeout=60)
        finally:
            sys.setswitchinterval(old_interval)
            stop.set()
            for thread in started:
                thread.join(timeout=10)
            conn.session = real_session
        assert not [t for t in started if t.is_alive()], "a worker thread never ended"
        assert not escaped, f"call_tool leaked an exception: {escaped[0]!r}"
    finally:
        manager.shutdown()



@pytest.mark.slow
def test_connect_timeout_straggler_is_torn_down_not_poisoned(
    tmp_path: Path,
    real_stdin: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timed-out connection that succeeds late is unwound, not poisoned.

    Pre-fix the record stayed in the manager: once the slow server came
    up the record was live (``session`` set) yet marked
    ``"connection timed out"`` — contradictory state — and its task
    parked on ``stop.wait()`` forever, leaking the server subprocess.
    Post-fix the timeout removes the record and signals stop, so the
    late success immediately unwinds, and a fresh connect works.
    """
    manager = MCPManager()
    try:
        cfg = _stdio_config(tmp_path, name="slowsrv", script_body=_SLOW_SERVER_SCRIPT)
        monkeypatch.setattr(mcp_servers_module, "CONNECT_TIMEOUT", 2.0)
        start = time.monotonic()
        conn = manager.connect(cfg)
        assert time.monotonic() - start < 5.5
        assert conn.error == "connection timed out"
        key = mcp_servers_module._connection_key(cfg)
        with manager._lock:
            assert key not in manager._connections, "timed-out record left in the pool"

        deadline = time.monotonic() + 60
        while not conn.task.done():
            assert time.monotonic() < deadline, (
                "timed-out connection's task leaked (never unwound)"
            )
            time.sleep(0.1)
        assert conn.session is None
        with manager._lock:
            assert key not in manager._connections, "late handshake re-published the record"

        monkeypatch.setattr(mcp_servers_module, "CONNECT_TIMEOUT", 45.0)
        fresh = manager.connect(cfg)
        assert fresh.error == ""
        assert fresh.session is not None
        assert manager.call_tool("slowsrv", "ping", {}) == "pong"
    finally:
        manager.shutdown()



def test_bash_streaming_genuine_timeout_still_reported(tmp_path: Path) -> None:
    """A command that really overruns its timeout reports the timeout."""
    lines: list[str] = []
    tools = UsefulTools(stream_callback=lines.append, work_dir=str(tmp_path))
    out = tools.Bash("echo started; sleep 30", "timeout case", timeout_seconds=1)
    assert out.startswith("Error: Command execution timeout after 1s. Output before the timeout:")
    assert "started" in out


def test_bash_streaming_completed_command_returns_output(tmp_path: Path) -> None:
    """A completed streaming command returns its full output, not a timeout."""
    lines: list[str] = []
    tools = UsefulTools(stream_callback=lines.append, work_dir=str(tmp_path))
    out = tools.Bash("echo done-quickly", "fast case", timeout_seconds=10)
    assert "done-quickly" in out
    assert "timeout" not in out.lower()
    assert "done-quickly\n" in lines



def test_write_round_trip_is_byte_identical(tmp_path: Path) -> None:
    """``Write`` stores *content* verbatim — no newline translation.

    Locks the ``newline=""`` contract shared with ``Edit``: the bytes
    on disk equal the content exactly (on Windows the pre-fix default
    translation would CRLF-ify every LF; on POSIX the translation is an
    identity, so this test guards the contract rather than reproducing
    a POSIX-visible failure).
    """
    tools = UsefulTools(work_dir=str(tmp_path))
    target = tmp_path / "mixed.txt"
    content = "unix\nwindows\r\nold-mac\rend"
    out = tools.Write(str(target), content)
    assert out.startswith("Successfully wrote")
    assert target.read_bytes() == content.encode()
