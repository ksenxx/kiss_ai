# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regression tests for Fixer-5's MCP / web / skills bug fixes.

Covers findings #1, #4, #5, #6, #9, #11 of ``tmp/findings-4.md``:

* #1 — a stop request racing the connection task's start is never lost
  (``_Connection.stop`` is created eagerly), so ``disconnect_all``
  actually terminates a just-scheduled stdio server task.
* #4 — ``MCPManager.shutdown`` resets the singleton, so a later
  ``MCPManager.instance().connect(...)`` gets a live loop instead of
  blocking ``CONNECT_TIMEOUT`` on a dead one; ``shutdown`` is
  idempotent.
* #5 — the accounts.google.com abort route is installed on
  non-persistent contexts too.
* #6 — pages adopted via ``go_to_url("tab:N")`` get the crash handler,
  so a renderer crash on such a page is recovered from.
* #11 — the skill name is XML-escaped in ``load_skill_content`` output
  (consistent with the catalog).

No mocks, patches, or fakes: a real FastMCP stdio server subprocess, a
real headless Chromium via Playwright, real HTTP servers and threads,
and real skill directories are used throughout.
"""

from __future__ import annotations

import functools
import sys
import threading
import time
from pathlib import Path
from types import FrameType
from typing import Any

from kiss.agents.sorcar.mcp_servers import MCPManager, _connection_key
from kiss.agents.sorcar.skills import discover_skills, load_skill_content
from kiss.agents.sorcar.web_use_tool import WebUseTool, _abort_route
from kiss.tests.agents.sorcar.test_sorcar_mcp import _stdio_config
from kiss.tests.conftest import posix_only, wait_for


def _record_abort(routed: list[Any], frame: FrameType, event: str, arg: object) -> None:
    """Profile hook: append the route of every call of the product's ``_abort_route``."""
    if event == "call" and frame.f_code is _abort_route.__code__:
        routed.append(frame.f_locals["route"])


def _parked_in(thread: threading.Thread, function: str) -> bool:
    """Return whether *thread*'s live stack has a frame running *function*."""
    frame = sys._current_frames().get(thread.ident or 0)
    while frame is not None:
        if frame.f_code.co_name == function:
            return True
        frame = frame.f_back
    return False


def test_disconnect_racing_connection_start_stops_task(
    tmp_path: Path, real_stdin: None,
) -> None:
    """A stop arriving before the connection coroutine runs is honoured.

    The manager loop is stalled so ``connect()`` schedules the
    connection task but the coroutine cannot start; ``disconnect_all``
    is called inside that window.  The stop must not be dropped: the
    task has to finish (unwinding its transport and terminating the
    server subprocess) instead of parking on ``stop.wait()`` forever.
    """
    manager = MCPManager()
    loop_gate = threading.Event()
    cfg = _stdio_config(tmp_path)
    connect_thread = threading.Thread(target=manager.connect, args=(cfg,), daemon=True)
    disconnect_thread = threading.Thread(target=manager.disconnect_all, daemon=True)
    try:
        # The loop runs nothing else until the gate opens: the maintainer
        # ``connect`` queues cannot start before the stop is queued.
        manager._loop.call_soon_threadsafe(loop_gate.wait, 60)
        connect_thread.start()
        # Connections are keyed by name + config digest (so same-named
        # servers of different agents stay isolated).
        key = _connection_key(cfg)
        assert wait_for(lambda: key in manager._connections, 10), "connect never registered"
        conn = manager._connections[key]

        disconnect_thread.start()
        # ``disconnect_all`` queued the stop and waits on the maintainer.
        assert wait_for(lambda: _parked_in(disconnect_thread, "result"), 10)
        loop_gate.set()
        disconnect_thread.join(30)
        assert not disconnect_thread.is_alive()
        connect_thread.join(30)
        assert not connect_thread.is_alive()

        assert conn.finished.is_set(), "connection task leaked: stop signal was dropped"
        assert not conn.task.cancelled(), "disconnect_all had to cancel the maintainer"
        assert conn.session is None
    finally:
        loop_gate.set()
        manager.shutdown()
        for thread in (connect_thread, disconnect_thread):
            if thread.ident is not None:
                thread.join(30)



def test_shutdown_resets_singleton_and_reconnect_is_prompt(
    tmp_path: Path, real_stdin: None,
) -> None:
    """After ``shutdown``, ``instance()`` yields a fresh, working manager.

    Pre-fix the singleton kept pointing at the dead manager, so the
    ``connect`` below would block ``CONNECT_TIMEOUT`` (60 s) and report
    "connection timed out" instead of connecting.
    """
    m1 = MCPManager.instance()
    m1.shutdown()
    m1.shutdown()

    m2 = MCPManager.instance()
    assert m2 is not m1
    try:
        conn = m2.connect(_stdio_config(tmp_path))
        assert conn.error == ""
        assert conn.session is not None
        out = m2.call_tool("testsrv", "add", {"a": 2, "b": 3})
        assert out == "5"
    finally:
        m2.shutdown()



def test_accounts_google_blocked_in_non_persistent_context() -> None:
    """The accounts.google.com abort route also covers user_data_dir=None.

    Pre-fix the route was installed only on the persistent-context
    branch, so a non-persistent context loaded the page successfully
    and this navigation returned an accessibility tree, not an error.
    """
    tool = WebUseTool(headless=True, user_data_dir=None)
    routed: list[Any] = []
    try:
        assert not tool.go_to_url("data:text/html,<h1>blank</h1>").startswith("Error")
        # Offline, a missing product route fails the navigation without a
        # real request, and with net::ERR_INTERNET_DISCONNECTED instead.
        tool._context.set_offline(True)
        previous = sys.getprofile()
        sys.setprofile(functools.partial(_record_abort, routed))
        try:
            result = tool.go_to_url("https://accounts.google.com/")
        finally:
            sys.setprofile(previous)
        assert result.startswith("Error navigating to"), result
        assert "net::ERR_FAILED" in result, result
        assert [r.request.url for r in routed] == ["https://accounts.google.com/"]
    finally:
        tool.close()


def test_renderer_crash_on_tab_switched_page_recovers() -> None:
    """A crash on a page adopted via ``tab:N`` is detected and recovered.

    Pre-fix the ``tab:N`` branch never registered the crash handler, so
    after the crash ``_page`` still pointed at a crashed-but-open page
    (``_is_alive`` is True for it) and every later call failed forever.
    """
    tool = WebUseTool(headless=True, user_data_dir=None)
    try:
        first = tool.go_to_url("data:text/html,<title>one</title><h1>one</h1>")
        assert not first.startswith("Error"), first
        page1 = tool._page
        page2 = tool._context.new_page()
        page2.goto("data:text/html,<title>two</title><h1>two</h1>")
        switched = tool.go_to_url("tab:1")
        assert not switched.startswith("Error"), switched
        assert tool._page is page2

        crash = tool.go_to_url("chrome://crash")
        assert crash.startswith("Error navigating to"), crash
        # Playwright delivers the crash event while a sync call runs: pump
        # it on the healthy first page until the handler marked page2.
        deadline = time.monotonic() + 30
        while page2 not in tool._crashed:
            assert time.monotonic() < deadline, "page2's crash event never arrived"
            page1.wait_for_timeout(50)

        out = tool.go_to_url("data:text/html,<title>ok</title><h1>recovered-ok</h1>")
        assert "recovered-ok" in out, f"tool never recovered from adopted-tab crash: {out}"
        assert tool._page is not None and tool._page is not page2
    finally:
        tool.close()



@posix_only("'\"' and '<' are illegal in Windows file names")
def test_skill_name_xml_escaped_in_content(tmp_path: Path) -> None:
    """A skill whose directory name needs escaping renders valid XML."""
    weird = 'a"b<c&d'
    skill_dir = tmp_path / "project" / ".kiss" / "skills" / weird
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\ndescription: Weird-named test skill.\n---\nUse it wisely.\n",
        encoding="utf-8",
    )
    skills = discover_skills(str(tmp_path / "project"))
    assert weird in skills
    content = load_skill_content(skills[weird])
    assert '<skill_content name="a&quot;b&lt;c&amp;d">' in content
    assert "Use it wisely." in content
