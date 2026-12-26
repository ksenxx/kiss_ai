# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here


"""Live-server routing tests that assert on the real webapp media assets.

Split from ``kiss.tests.server.test_simplify_web_server_regr``: these
tests assert that the real ``/media/main.css`` file (bundled under
``src/kiss/webapp/media``) is served over the bound HTTPS listener, so
they live in tests/webapp while the server-only majority of the
original file lives in tests/server.  The other routes are covered over
real HTTP there: ``/`` and 404 by
``kiss.tests.server.test_simplification_lockdown_web_server``,
``/trajectories`` by ``kiss.tests.server.test_web_server_trajectories``.
"""


from __future__ import annotations

import asyncio
import json

from websockets.asyncio.client import connect

from kiss.server.helpers import media_bytes
from kiss.tests.server.conftest import no_verify_ssl
from kiss.tests.server.test_simplification_lockdown_web_server import _ServerTestBase


class TestLiveServerPaths(_ServerTestBase):
    """E2E tests over a real running RemoteAccessServer (WSS)."""

    async def test_media_with_version_query_and_websocket_upgrade(self) -> None:
        """A ``?v=`` query is ignored for media, and ``/ws`` is a WebSocket endpoint."""
        status, _, body = await self._http_get("/media/main.css?v=abc")
        self.assertEqual(status, 200)
        self.assertEqual(body, media_bytes("main.css"))
        async with connect(f"wss://127.0.0.1:{self.port}/ws", ssl=no_verify_ssl()) as ws:
            await ws.send(json.dumps({"type": "auth", "password": ""}))
            reply = json.loads(await asyncio.wait_for(ws.recv(), 10))
        self.assertEqual(reply["type"], "auth_ok")
