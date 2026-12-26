# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt round 2 (rewritten): restored tabs persist across reloads.

Tabs are global server state shared by all (mirror-copy) clients: no
connection owns a tab, so neither the disconnect of the connection
that claimed a tab via ``ready.tabId`` nor the disconnect of a
later connection that re-claimed it via ``ready.restoredTabs`` may
tear the tab's backend state down.  Teardown happens only through an
explicit ``closeTab`` command.

The test below drives a real :class:`RemoteAccessServer` over real
``wss://`` connections (no mocks) and asserts that, after a
reload-style sequence (connection A claims the tab and drops;
connection B restores it and drops too), the backend
:class:`AgentState` for both the restored tab and the tab claimed via
``ready.tabId`` simply persist.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import time
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

from websockets.asyncio.client import ClientConnection, connect

import kiss.agents.sorcar.persistence as th
import kiss.core.user_config as vc
from kiss.server import agent_state
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import _generate_self_signed_cert
from kiss.tests.server.conftest import (
    clear_agent_states,
    no_verify_ssl,
    redirect_persistence,
    restore_persistence,
)


class TestRestoredTabPersistence(IsolatedAsyncioTestCase):
    """Restored tabs persist across disconnects like any other tab."""

    async def asyncSetUp(self) -> None:
        # Every resource gets its cleanup as soon as it exists: cleanups
        # run (last first) even when asyncSetUp raises, which
        # asyncTearDown does not.  The CONFIG_DIR/CONFIG_PATH overrides
        # are dropped by the autouse ``_isolated_shared_config`` fixture.
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-bughunt-web2-")
        self.addCleanup(shutil.rmtree, self.tmpdir, True)
        self.saved = redirect_persistence(self.tmpdir)
        self.addCleanup(restore_persistence, self.saved)
        self.addCleanup(th._close_thread_db)
        self.addCleanup(clear_agent_states)
        vc.CONFIG_DIR = Path(self.tmpdir) / "config"
        vc.CONFIG_PATH = vc.CONFIG_DIR / "config.json"

        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)

        self.ctx = no_verify_ssl()
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        self.url = f"wss://127.0.0.1:{self.server.port}/ws"

    async def _until_handlers_done(self) -> None:
        """Wait until the server has finished the handler of every connection.

        A handler awaits each command before it reads the next, and its
        ``finally`` (the disconnect teardown) ends by unbinding the
        connection id without awaiting in between: an empty binding
        table means every ``ready`` sent was handled and every closed
        connection was torn down.
        """
        deadline = time.monotonic() + 30
        while self.server._printer._conn_endpoints:
            self.assertLess(time.monotonic(), deadline, "a connection handler never ended")
            await asyncio.sleep(0.01)

    async def _connect_ok(self) -> ClientConnection:
        """Open + successfully authenticate one WSS connection."""
        ws = await connect(self.url, ssl=self.ctx)
        self.addAsyncCleanup(ws.close)
        await ws.send(json.dumps({"type": "auth", "password": ""}))
        resp = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
        self.assertEqual(resp["type"], "auth_ok")
        return ws

    async def _ready(self, ws: ClientConnection, frame: dict[str, object]) -> None:
        """Send the ``ready`` *frame* and return once the server has handled it.

        The handler runs a connection's commands one after the other, so
        the ``pong`` of a ``ping`` sent next arrives after the ``ready``
        (tab claim, registry sync and replays) is done.
        """
        await ws.send(json.dumps({"type": "ready", **frame}))
        await ws.send(json.dumps({"type": "ping"}))
        while json.loads(await asyncio.wait_for(ws.recv(), timeout=30))["type"] != "pong":
            pass

    async def test_restored_tab_persists_across_disconnects(self) -> None:
        """A tab claimed directly or via ``restoredTabs`` survives drops.

        Sequence (a page reload): connection A claims ``tab-x`` and
        drops; connection B reconnects with
        ``ready.restoredTabs=[tab-x]`` (plus its own ``tab-other``)
        and then drops too.  Neither disconnect may tear down either
        tab's backend state: tabs are global server state and persist
        until an explicit ``closeTab``.
        """
        for tab_id in ("tab-x", "tab-other"):
            agent_state.register(
                agent_state.AgentState(
                    f"task-{tab_id}", tab_id=tab_id, server_owned=True,
                ),
            )

        ws1 = await self._connect_ok()
        await self._ready(ws1, {"tabId": "tab-x"})
        await ws1.close()
        await self._until_handlers_done()
        state_x = agent_state.find_by_tab("tab-x")
        self.assertIsNotNone(
            state_x,
            "conn A's disconnect must not tear down the tab it claimed "
            "via ready.tabId",
        )

        ws2 = await self._connect_ok()
        await self._ready(ws2, {
            "tabId": "tab-other",
            "restoredTabs": [{"tabId": "tab-x", "chatId": ""}],
        })
        await ws2.close()
        await self._until_handlers_done()

        for tab_id in ("tab-x", "tab-other"):
            state = agent_state.find_by_tab(tab_id)
            self.assertIsNotNone(
                state,
                f"conn B's disconnect tore down {tab_id!r} — tabs are "
                "global server state and must persist until an explicit "
                "closeTab",
            )
            assert state is not None
            self.assertFalse(
                state.frontend_closed,
                f"{tab_id!r} must not be flagged frontend_closed by a "
                "mere disconnect",
            )
