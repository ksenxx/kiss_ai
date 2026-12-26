# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the "restart complete" toast fires only for a marker actually consumed.

``_maybe_schedule_server_reset_complete`` promised an at-most-once
"KISS Sorcar web server restart complete" toast, but it scheduled the
broadcast whenever the marker path merely *existed*: an unlinkable
marker (read-only parent) or a directory at the path re-announced a
successful restart on EVERY daemon start, and a marker holding junk
instead of the JSON ``_write_server_reset_flag`` wrote was consumed
and announced too.  The consumer must claim the marker atomically,
validate its JSON and only then schedule the toast.

Each test starts a real daemon, connects a real local client, then puts
a marker of one kind next to the daemon's url file and runs the real
consumer (the call ``_setup_server`` makes at startup), and observes on
the already connected client whether the toast is broadcast (a probe
command bounds the wait).  The toast goes only to the connections
present when its 0.1 s delay expires, and a handshake (0.09 s at best
on Windows, 2 s on a loaded machine) loses that race against a daemon
that consumes the marker at startup: a wrongly scheduled toast would be
sent to nobody and the negative cases would pass vacuously.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase, skipIf

import kiss.server.web_server as web_server_mod
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import is_root, posix_only
from kiss.tests.local_ws import (
    LocalReader,
    LocalWriter,
    _generate_self_signed_cert,
    open_local_connection,
)
from kiss.tests.persistence_helpers import redirect_db, restore_db
from kiss.tests.server.conftest import find_free_port

_VALID_MARKER = json.dumps({"requested_at": 0.0, "conn_id": ""})


class TestResetMarkerClaim(IsolatedAsyncioTestCase):
    """Only a claimed, valid marker produces the restart-complete toast."""

    async def asyncSetUp(self) -> None:
        # Cleanups run last-registered first, also when this setup fails.
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-reset-claim-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(restore_db, redirect_db(Path(self.tmpdir) / ".kiss"))
        self.addCleanup(
            setattr, web_server_mod, "_SERVER_RESET_COMPLETE_DELAY",
            web_server_mod._SERVER_RESET_COMPLETE_DELAY,
        )
        web_server_mod._SERVER_RESET_COMPLETE_DELAY = 0.1
        self.url_dir = Path(self.tmpdir) / "url"
        self.url_dir.mkdir()
        self.addCleanup(os.chmod, self.url_dir, stat.S_IRWXU)
        self.flag_path = self.url_dir / web_server_mod._SERVER_RESET_FLAG_NAME
        self.certfile = Path(self.tmpdir) / "cert.pem"
        self.keyfile = Path(self.tmpdir) / "key.pem"
        _generate_self_signed_cert(self.certfile, self.keyfile)
        self.endpoint_file = Path(self.tmpdir) / "sorcar-local.json"
        self._writers: list[LocalWriter] = []
        self.addAsyncCleanup(self._close_writers)

    async def _close_writers(self) -> None:
        for writer in self._writers:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def _start(self) -> RemoteAccessServer:
        server = RemoteAccessServer(
            host="127.0.0.1",
            port=find_free_port(),
            certfile=str(self.certfile),
            keyfile=str(self.keyfile),
            url_file=self.url_dir / "remote-url.json",
            local_endpoint_file=self.endpoint_file,
        )
        # Registered later, so it runs before _close_writers: the stop
        # closes the daemon's side of every connection first.
        self.addAsyncCleanup(server.stop_async)
        await server.start_async()
        return server

    async def _connect(self) -> tuple[LocalReader, LocalWriter]:
        """Open a local client connection that teardown closes."""
        reader, writer = await open_local_connection(
            self.endpoint_file, limit=16 * 1024 * 1024,
        )
        self._writers.append(writer)
        return reader, writer

    async def _toast_before_probe_reply(
        self, reader: LocalReader, writer: LocalWriter,
    ) -> bool:
        """Probe with ``activeTasksQuery``; True when the toast precedes its reply.

        The reply bounds the read loop.  It also shows that the daemon
        reads this connection's commands, which it does only once the
        connection is registered for broadcasts.
        """
        writer.write(
            json.dumps({"type": "activeTasksQuery"}).encode("utf-8") + b"\n",
        )
        await writer.drain()
        for _ in range(200):
            line = await asyncio.wait_for(reader.readline(), timeout=10.0)
            self.assertTrue(line, "local connection closed unexpectedly")
            msg: dict[str, Any] = json.loads(line.decode("utf-8"))
            if (
                msg.get("type") == "notification"
                and msg.get("id") == "server-reset-complete"
            ):
                return True
            if msg.get("type") == "activeTasksResponse":
                return False
        self.fail("probe reply never arrived")

    async def _connected_server(self) -> tuple[RemoteAccessServer, LocalReader, LocalWriter]:
        """Start a daemon with no marker and connect a client, fenced by a probe."""
        server = await self._start()
        reader, writer = await self._connect()
        self.assertFalse(await self._toast_before_probe_reply(reader, writer))
        return server, reader, writer

    async def _consume_and_probe(
        self, server: RemoteAccessServer, reader: LocalReader, writer: LocalWriter,
    ) -> bool:
        """Run the real consumer, outwait its (shrunk) toast delay, then probe."""
        server._maybe_schedule_server_reset_complete()
        await asyncio.sleep(0.6)
        return await self._toast_before_probe_reply(reader, writer)

    def _url_dir_entries(self) -> list[str]:
        """The directory's entries besides the URL file and its publication lock."""
        url_file = self.url_dir / "remote-url.json"
        own = {url_file.name, web_server_mod._url_file_lock_path(url_file).name}
        return sorted(p.name for p in self.url_dir.iterdir() if p.name not in own)

    async def test_valid_marker_is_claimed_once_and_announced(self) -> None:
        server, reader, writer = await self._connected_server()
        self.flag_path.write_text(_VALID_MARKER, encoding="utf-8")
        self.assertTrue(await self._consume_and_probe(server, reader, writer))
        # Marker consumed; no claimed-copy residue either.
        self.assertEqual(self._url_dir_entries(), [])

    async def test_directory_at_marker_path_is_not_announced(self) -> None:
        server, reader, writer = await self._connected_server()
        self.flag_path.mkdir()
        (self.flag_path / "occupant").write_text("x", encoding="utf-8")
        self.assertFalse(
            await self._consume_and_probe(server, reader, writer),
            "BUG: a directory at the marker path (never consumable) "
            "announced 'restart complete'",
        )
        self.assertTrue((self.flag_path / "occupant").is_file(), "not ours to delete")

    async def test_malformed_marker_is_removed_but_not_announced(self) -> None:
        server, reader, writer = await self._connected_server()
        self.flag_path.write_text("{not json", encoding="utf-8")
        self.assertFalse(
            await self._consume_and_probe(server, reader, writer),
            "BUG: a marker that is not the JSON the daemon writes was "
            "announced as a completed restart",
        )
        self.assertEqual(self._url_dir_entries(), [], "junk marker must be consumed")

    async def test_non_object_json_marker_is_not_announced(self) -> None:
        server, reader, writer = await self._connected_server()
        self.flag_path.write_text("[1, 2]", encoding="utf-8")
        self.assertFalse(await self._consume_and_probe(server, reader, writer))
        self.assertEqual(self._url_dir_entries(), [])

    @posix_only("chmod permission bits")
    @skipIf(is_root(), "root bypasses directory write permission")
    async def test_unclaimable_marker_is_not_announced(self) -> None:
        # The url file shares the marker's directory and is written at
        # startup, so the directory is made read-only AFTER the daemon
        # is up.
        server, reader, writer = await self._connected_server()
        self.flag_path.write_text(_VALID_MARKER, encoding="utf-8")
        os.chmod(self.url_dir, stat.S_IRUSR | stat.S_IXUSR)
        try:
            self.assertFalse(
                await self._consume_and_probe(server, reader, writer),
                "BUG: a marker the daemon could not consume announced "
                "'restart complete' (and would again on every start)",
            )
            self.assertTrue(self.flag_path.is_file())
        finally:
            os.chmod(self.url_dir, stat.S_IRWXU)
