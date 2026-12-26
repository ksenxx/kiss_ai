# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The daemon of the per-window tests: one local connection is one browser window."""

from __future__ import annotations

import asyncio
import json
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import LocalReader, LocalWriter, make_test_tls, open_local_connection
from kiss.tests.server.conftest import redirect_persistence, restore_persistence


async def _close_writer(writer: LocalWriter) -> None:
    """Close one local connection, whatever state it is in."""
    writer.close()
    try:
        await writer.wait_closed()
    except Exception:  # noqa: BLE001 - the connection may be gone already
        pass


class PerWindowDaemonTestCase(IsolatedAsyncioTestCase):
    """A ``wss://`` daemon on an ephemeral loopback port with a private history database.

    Every step of the setup registers its undo as it succeeds (they run
    after ``asyncTearDown``, last first), so a setup that fails half way
    still restores the persistence paths and removes the directory.
    """

    event_timeout = 10.0
    """Seconds one :meth:`_recv_until` may take in all, whatever the frames it skips."""

    async def asyncSetUp(self) -> None:
        self.tmpdir = self.enterContext(
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True),
        )
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        certfile, keyfile, _ = make_test_tls(Path(self.tmpdir))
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

    async def _connect(self) -> tuple[LocalReader, LocalWriter]:
        """Open one local connection (one browser window), closed when the test ends."""
        reader, writer = await open_local_connection(
            self.server, limit=16 * 1024 * 1024,
        )
        self.addAsyncCleanup(_close_writer, writer)
        return reader, writer

    async def _send(self, writer: LocalWriter, cmd: dict[str, Any]) -> None:
        """Send *cmd* as one frame on *writer*."""
        writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await writer.drain()

    async def _recv_until(
        self,
        recv: Callable[[], Awaitable[str | bytes]],
        predicate: Callable[[dict[str, Any]], bool],
    ) -> dict[str, Any]:
        """Return the first frame of ``recv()`` that *predicate* accepts.

        One deadline, :attr:`event_timeout`, covers the whole wait.
        """
        async with asyncio.timeout(self.event_timeout):
            while True:
                frame = await recv()
                self.assertTrue(frame, "the connection closed unexpectedly")
                msg = json.loads(frame)
                self.assertIsInstance(msg, dict)
                if predicate(msg):
                    return dict(msg)

    async def _drain_until(
        self, reader: LocalReader, predicate: Callable[[dict[str, Any]], bool],
    ) -> dict[str, Any]:
        """Read *reader*'s events until *predicate* matches (:meth:`_recv_until`)."""
        return await self._recv_until(reader.readline, predicate)
