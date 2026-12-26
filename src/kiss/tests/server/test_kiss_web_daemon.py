# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for kiss-web daemon lifecycle.

Verifies that the kiss-web remote server publishes its own
``remote-url.json`` marker file on start and removes it on stop, that
a second client detects the running daemon through that file, and that
a restart replaces a running server with a fresh instance on the same
port.  Every server binds port 0 (the OS picks a free port, recorded
in ``server.port``) and writes a URL file of the test's own temporary
directory, so concurrent test workers never share a port or a file.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

from kiss.core.brand import PRODUCT_NAME
from kiss.server.web_server import (
    RemoteAccessServer,
    _read_url_from_file,
    _remove_url_file,
    _save_url_file,
)
from kiss.tests.server.conftest import https_get


class _DaemonCase(IsolatedAsyncioTestCase):
    """Base: a private URL file and servers stopped by cleanup."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.url_file = Path(tmp.name) / "remote-url.json"

    async def _start(self, port: int = 0) -> RemoteAccessServer:
        """Start a server on *port* publishing ``self.url_file``; stop it at cleanup.

        ``stop_async`` is idempotent, so a test may stop the server
        itself first.
        """
        server = RemoteAccessServer(
            host="127.0.0.1", port=port, use_tunnel=False, url_file=self.url_file,
        )
        await server.start_async()
        self.addAsyncCleanup(server.stop_async)
        return server

    def _published(self) -> dict[str, object]:
        """The URL file's content as the running daemon wrote it."""
        data: dict[str, object] = json.loads(self.url_file.read_text())
        return data

    async def _assert_serves_chat_page(self, port: int) -> None:
        """The daemon on *port* answers ``/`` with the chat page."""
        status, html = await https_get(port, "/")
        self.assertEqual(status, 200)
        self.assertIn(f"<title>{PRODUCT_NAME}: ", html)


class TestDaemonUrlFileLifecycle(_DaemonCase):
    """The server writes and removes its URL file on start/stop."""

    async def test_server_writes_url_file_on_start(self) -> None:
        """Starting the server publishes its own local URL, without a tunnel."""
        self.assertFalse(self.url_file.is_file())
        server = await self._start()
        data = self._published()
        self.assertEqual(data["local"], f"http://localhost:{server.port}")
        self.assertNotIn("tunnel", data)

    async def test_url_file_includes_tunnel(self) -> None:
        """When a tunnel URL is saved, it appears in remote-url.json."""
        _save_url_file(
            self.url_file, "https://localhost:8787", "https://example.trycloudflare.com",
        )
        data = self._published()
        self.assertEqual(data["local"], "https://localhost:8787")
        self.assertEqual(data["tunnel"], "https://example.trycloudflare.com")
        _remove_url_file(self.url_file)
        self.assertFalse(self.url_file.is_file())

    async def test_stop_removes_url_file(self) -> None:
        """Stopping the server removes the URL file it published."""
        server = await self._start()
        self.assertTrue(self.url_file.is_file())
        await server.stop_async()
        self.assertFalse(self.url_file.is_file())


class TestDaemonDetection(_DaemonCase):
    """A second client detects the running daemon."""

    async def test_second_client_detects_running_daemon(self) -> None:
        """The URL a second client reads from the file reaches the running daemon."""
        server = await self._start()
        url = _read_url_from_file(self.url_file)
        self.assertEqual(url, f"http://localhost:{server.port}")
        await self._assert_serves_chat_page(server.port)
        await server.stop_async()
        self.assertIsNone(_read_url_from_file(self.url_file))


class TestDaemonRestart(_DaemonCase):
    """Restarting the daemon replaces the running server."""

    async def test_restart_replaces_running_server(self) -> None:
        """Stopping and restarting a server on the same port works correctly.

        This mirrors what ``install.sh`` does on a daemon restart (kill
        the old process, start a new one): the old server removes its
        URL file on stop, the new one binds the same port, republishes
        the file and serves the chat page.
        """
        server1 = await self._start()
        port = server1.port
        await self._assert_serves_chat_page(port)
        await server1.stop_async()
        self.assertFalse(self.url_file.is_file())

        server2 = await self._start(port)
        await self._assert_serves_chat_page(port)
        self.assertEqual(self._published()["local"], f"http://localhost:{port}")
        await server2.stop_async()
        self.assertFalse(self.url_file.is_file())
