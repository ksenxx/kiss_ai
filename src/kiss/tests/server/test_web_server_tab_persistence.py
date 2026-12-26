# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for server-side tab persistence across disconnects.

All frontend clients are mirror copies of each other: every client
shows the same tabs and their contents, so a tab is GLOBAL server
state that no single connection owns.  A client disconnect (browser
window closed, laptop lid shut, network blip) therefore must NOT tear
down any tab's backend state — the tab persists server-side until an
explicit ``closeTab`` command arrives from some client.

The tests pin this contract end-to-end against a real running
:class:`RemoteAccessServer` over real ``wss://`` connections (no
mocks):

* a connection that touches a tab and then drops leaves the tab's
  ``AgentState`` fully intact, and dispatches no ``closeTab``;
* an explicit ``closeTab`` command still tears the tab down.
"""

from __future__ import annotations

import asyncio
import json
import unittest
from typing import Any

from kiss.server import agent_state
from kiss.tests.server.test_web_server_tab_mirroring import TabMirroringBase


class TestTabPersistence(TabMirroringBase):
    """Tabs are global server state: only ``closeTab`` disposes them."""

    async def _start_server(self) -> None:
        """Start the daemon, recording every backend command it dispatches.

        Every command is still forwarded, so the tests can assert that
        no ``closeTab`` is ever issued on behalf of a mere disconnect.
        """
        await super()._start_server()
        assert self.server is not None
        self.dispatched: list[dict[str, Any]] = []
        orig_run_cmd = self.server._run_cmd

        async def recording_run_cmd(cmd: dict[str, Any]) -> None:
            self.dispatched.append(dict(cmd))
            await orig_run_cmd(cmd)

        self.server._run_cmd = recording_run_cmd  # type: ignore[assignment]

    def _close_tabs_dispatched(self) -> list[str]:
        """Return the tab ids of every dispatched ``closeTab`` command."""
        return [
            str(cmd.get("tabId", ""))
            for cmd in list(self.dispatched)
            if cmd.get("type") == "closeTab"
        ]

    async def test_disconnect_does_not_tear_down_idle_tab(self) -> None:
        """A dropped connection leaves the touched tab's state intact."""
        tab_id = "tab-persist-idle"
        agent_state.register(
            agent_state.AgentState(
                f"task-{tab_id}", tab_id=tab_id, server_owned=True,
            ),
        )

        ws = await self._connect_ok()
        await self._ready(ws, tab_id=tab_id)
        # The ready handler's tab-registry sync has run.
        self.assertIsNotNone(await self._wait_for_event(ws, "tabs_state"))
        await ws.close()
        assert self.server is not None
        printer = self.server._printer
        async with asyncio.timeout(30):
            # Until the daemon dropped the connection's registration:
            # its whole close path has run.
            while printer._pending_sends:
                await asyncio.sleep(0.05)
        state = agent_state.find_by_tab(tab_id)
        self.assertIsNotNone(
            state,
            "a client disconnect must not tear down the shared tab — "
            "tabs are global server state under the mirror-clients "
            "model and persist until an explicit closeTab",
        )
        assert state is not None
        self.assertFalse(state.frontend_closed)
        self.assertEqual(
            self._close_tabs_dispatched(), [],
            "no closeTab may be dispatched on behalf of a disconnect",
        )

    async def test_explicit_close_tab_tears_down_idle_tab(self) -> None:
        """An explicit ``closeTab`` command still disposes the tab."""
        tab_id = "tab-explicit-close-idle"
        agent_state.register(
            agent_state.AgentState(
                f"task-{tab_id}", tab_id=tab_id, server_owned=True,
            ),
        )

        ws = await self._connect_ok()
        await self._ready(ws, tab_id=tab_id)
        self.assertIsNotNone(await self._wait_for_event(ws, "focusInput"))

        await ws.send(json.dumps({"type": "closeTab", "tabId": tab_id}))

        async with asyncio.timeout(30):
            while agent_state.find_by_tab(tab_id) is not None:
                await asyncio.sleep(0.05)


if __name__ == "__main__":
    unittest.main()
