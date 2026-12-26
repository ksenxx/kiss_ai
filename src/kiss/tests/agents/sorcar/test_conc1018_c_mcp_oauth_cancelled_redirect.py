# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A superseded MCP sign-in must not open its consent page for the user.

``MCPLoginSession.start`` replaces the active session: it cancels the
previous one and waits at most five seconds for its thread.  That thread
may still be on its way to ``_on_redirect`` (its first HTTP request to
the MCP server in flight); when it gets there, the OAuth flow -- before
the fix -- opened the dead session's sign-in page next to the
replacement's, although its redirect listener was already closed.

The server is the real OAuth-protected FastMCP server of
``test_mcp_oauth_login``.  The first session's thread is held as it
enters ``_on_redirect`` (a ``sys.monitoring`` pause, nothing replaced)
until the replacement session has taken over and published its page.
"""

from __future__ import annotations

import time

import httpx

from kiss.agents.sorcar.mcp_oauth import MCPLoginSession
from kiss.agents.sorcar.mcp_servers import MCPServerConfig
from kiss.core.browser_handoff import set_browser_tab_opener
from kiss.tests.agents.sorcar.test_mcp_oauth_login import (  # noqa: F401 - shared fixtures
    _AuthMCPServer,
    _own_redirect_port,
    home,
    server,
)
from kiss.tests.server.pause import Pause, any_call


def test_superseded_session_does_not_open_its_page(server: _AuthMCPServer) -> None:  # noqa: F811
    opened: list[str] = []

    def open_tab(url: str) -> bool:
        opened.append(url)
        return True

    set_browser_tab_opener(open_tab)
    cfg = MCPServerConfig(name="authdemo", transport="http", url=server.url)
    at_redirect = Pause(MCPLoginSession._on_redirect.__code__, any_call)
    try:
        with at_redirect:
            # The first session is held on its way into ``_on_redirect`` ...
            first = MCPLoginSession.start(cfg, wait_seconds=0)
            assert at_redirect.paused.wait(30), first.error
            # ... so the replacement finds it still running, cancels it, and
            # starts its own flow, which opens the only page the user gets.
            second = MCPLoginSession.start(cfg)
            assert second.auth_url, second.error
            assert opened == [second.auth_url]
            assert MCPLoginSession.active("authdemo") is second
            assert first.auth_url == "" and not first.wait(0)
            at_redirect.release()
            # The first session's flow now reaches ``_on_redirect`` and ends
            # as cancelled without putting a dead sign-in page in front of
            # the user.
            assert first.wait(10)
        assert not at_redirect.expired
        time.sleep(0.5)  # an opener thread spawned anyway would have landed by now
        assert opened == [second.auth_url]
        assert first.auth_url == ""
        assert first.done is False
        assert first.error == "sign-in cancelled"
        # The surviving session still completes.
        httpx.get(second.auth_url, follow_redirects=True, trust_env=False, timeout=20)
        assert second.wait(30)
        assert second.done, second.error
    finally:
        set_browser_tab_opener(None)
