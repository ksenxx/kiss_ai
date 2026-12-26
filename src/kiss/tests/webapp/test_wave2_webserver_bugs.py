# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here


"""Webserver bug regressions that assert on the real webapp media assets.

Split from ``kiss.tests.server.test_wave2_webserver_bugs``: these tests
assert on assets outside kiss.core/kiss.agents.sorcar/kiss.server (the
real main.js media content served through ``MEDIA_DIR``), so they live
in tests/webapp while the server-only majority of the original
file lives in tests/server.  A ``/media/..`` traversal is refused by
``kiss.tests.server.test_simplification_lockdown_web_server``.
"""


from __future__ import annotations

import os

import kiss.server.web_server as ws_mod
from kiss.server.helpers import media_bytes
from kiss.tests.server.conftest import environ
from kiss.tests.server.test_simplification_lockdown_web_server import _ServerTestBase


class TestF5AndF10LiveServer(_ServerTestBase):
    """E2E tests over a real running RemoteAccessServer."""

    async def test_f5_media_and_voice_model_served_correctly(self) -> None:
        """F5: HTTP branches serve correct bytes (reads off the loop)."""
        status, _, body = await self._http_get("/media/main.js")
        self.assertEqual(status, 200)
        self.assertEqual(body, media_bytes("main.js"))

        payload = os.urandom(256 * 1024)
        with environ(KISS_HOME=self.tmpdir):  # the archive of a home of this test's own
            cache = ws_mod._voice_model_cache_path()
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(payload)
            status, _, body = await self._http_get("/voice-model.tar.gz")
        self.assertEqual(status, 200)
        self.assertEqual(body, payload)
