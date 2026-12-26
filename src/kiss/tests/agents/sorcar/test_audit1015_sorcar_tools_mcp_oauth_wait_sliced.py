# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``MCPLoginSession.wait`` is sliced and honours the tool-panel Stop.

Audit 2026-10-15 (sorcar-tools).  ``finish_mcp_server_connect`` waited
for the sign-in with one ``Event.wait(timeout=5.0)`` on the task
thread, and ``MCPLoginSession.start`` waited the same way for the
session it replaces.  A single C-level wait defers both an injected
Stop and the tool-panel interrupt by up to the whole 5 s; the repo's
rule is 0.2 s slices with a cooperative check.  Real sessions, real
tool-call registration; no mocks.
"""

from __future__ import annotations

import functools
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from kiss.agents.sorcar.mcp_oauth import MCPLoginSession, make_mcp_auth_tools
from kiss.agents.sorcar.mcp_servers import MCPServerConfig, add_mcp_server
from kiss.tests.agents.sorcar.test_audit1012_sorcar_tools_mcp_call_stop import (
    run_interrupted,
    waits_in,
)

# The ``ready`` of the Stop tests: the calling thread is inside the session's sliced wait.
_IN_SESSION_WAIT = functools.partial(waits_in, MCPLoginSession.wait.__code__)


@pytest.fixture
def pending_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[MCPLoginSession]:
    """A session whose sign-in never finishes, published as the active one.

    The server is saved for an empty project under *tmp_path*
    (:func:`_project`): a project file of the checkout, loaded last, could
    name another ``slow`` and make finish refuse before it waits.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "home"))
    cfg = MCPServerConfig(name="slow", transport="http", url="http://127.0.0.1:9/mcp")
    # As connect_mcp_server does: finish answers for it only.
    add_mcp_server(cfg, _project(tmp_path))
    session = MCPLoginSession(cfg)
    previous = MCPLoginSession._active
    MCPLoginSession._active = session
    yield session
    MCPLoginSession._active = previous


def _project(tmp_path: Path) -> str:
    """The test's own empty project directory."""
    project = tmp_path / "project"
    project.mkdir(exist_ok=True)
    return str(project)


def test_wait_times_out_and_returns_true_once_finished(pending_session: MCPLoginSession) -> None:
    started = time.monotonic()
    assert pending_session.wait(0.5) is False
    assert 0.4 <= time.monotonic() - started < 2.0
    threading.Timer(0.3, pending_session._finished.set).start()
    started = time.monotonic()
    assert pending_session.wait(10.0) is True
    assert time.monotonic() - started < 2.0


def test_finish_tool_stops_within_a_slice(
    pending_session: MCPLoginSession, tmp_path: Path,
) -> None:
    """The Stop ends the wait through its cooperative check, not the watchdog's injection."""
    finish = make_mcp_auth_tools(_project(tmp_path))[1]
    outcome, elapsed = run_interrupted(
        "finish_mcp_server_connect",
        functools.partial(finish, "slow"),
        _IN_SESSION_WAIT,
        pending_session._finished.set,
    )
    assert outcome == {"interrupted": True}
    assert elapsed < 2.0, elapsed


def test_replacing_a_stuck_session_stops_within_a_slice(
    pending_session: MCPLoginSession, mcp_redirect_port: int,
) -> None:
    """``start`` waits for the session it replaces through the sliced wait."""
    cfg = MCPServerConfig(name="next", transport="http", url="http://127.0.0.1:9/mcp")
    outcome, elapsed = run_interrupted(
        "connect_mcp_server",
        functools.partial(MCPLoginSession.start, cfg, wait_seconds=1.0),
        _IN_SESSION_WAIT,
        pending_session._finished.set,
    )
    assert outcome == {"interrupted": True}
    assert elapsed < 2.0, elapsed
    # The Stop landed inside ``_replace_active``; the stuck session is cancelled
    # and the replacement was never published or started.
    assert pending_session._cancelled
    assert MCPLoginSession._active is pending_session
