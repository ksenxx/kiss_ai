# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for the daemon's local channel on RemoteAccessServer.

``RemoteAccessServer`` serves same-machine clients (the ``sorcar``
CLI, ``run_agent`` sub-agents) over the same
WSS listener browsers use.  It publishes an endpoint file (mode 0o600)
carrying its URL, CA certificate path and a per-start token; a loopback
client that presents the token in its ``auth`` frame is admitted as a
local client and speaks the SAME newline-delimited JSON protocol as
remote WSS clients.  The endpoint file's mode gates access the way the
former Unix socket's 0o600 mode did.

These tests write a temporary endpoint file under ``tmp_path`` (not the
production ``~/.kiss/sorcar-local.json``) by passing
``local_endpoint_file=`` so concurrent test runs do not race on the
shared default path.
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
import tempfile
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

from websockets.asyncio.client import connect

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import local_endpoint
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import posix_only
from kiss.tests.local_ws import _generate_self_signed_cert, open_local_connection
from kiss.tests.server.conftest import (
    recv_until,
    redirect_persistence,
    restore_persistence,
)


class TestLocalListener(IsolatedAsyncioTestCase):
    """End-to-end tests for the local channel."""

    async def asyncSetUp(self) -> None:
        self.tmpdir = self.enterContext(
            tempfile.TemporaryDirectory(ignore_cleanup_errors=True),
        )
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        self.addCleanup(th._close_thread_db)
        self.endpoint_file = Path(self.tmpdir) / "sorcar-local.json"
        self.server = self._make_server("", self.endpoint_file)
        await self.server.start_async()

    def _make_server(self, suffix: str, endpoint_file: Path) -> RemoteAccessServer:
        """Return a daemon (not started) whose ``stop_async`` is registered as a cleanup."""
        certfile = Path(self.tmpdir) / f"cert{suffix}.pem"
        keyfile = Path(self.tmpdir) / f"key{suffix}.pem"
        _generate_self_signed_cert(certfile, keyfile)
        server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=Path(self.tmpdir) / f"remote-url{suffix}.json",
            local_endpoint_file=endpoint_file,
        )
        self.addAsyncCleanup(server.stop_async)
        return server

    async def test_endpoint_file_describes_this_daemon(self) -> None:
        """The endpoint file names this daemon's port, token, CA and pid."""
        self.assertTrue(self.endpoint_file.exists())
        self.assertTrue(stat.S_ISREG(self.endpoint_file.stat().st_mode))
        endpoint = local_endpoint.read_endpoint(self.endpoint_file)
        assert endpoint is not None
        self.assertEqual(endpoint.token, self.server.local_token)
        self.assertEqual(endpoint.pid, os.getpid())
        self.assertEqual(endpoint.url, f"ws://127.0.0.1:{self.server.port}/ws")
        self.assertIsNone(local_endpoint.client_ssl_context(endpoint))
        assert endpoint.ca is not None
        self.assertTrue(Path(endpoint.ca).is_file())

    @posix_only("chmod-based 0600 file mode")
    async def test_endpoint_file_has_owner_only_permissions(self) -> None:
        """The endpoint file is 0o600 so only the owner learns the token."""
        mode = self.endpoint_file.stat().st_mode & 0o777
        self.assertEqual(mode, 0o600)

    async def test_wrong_token_is_not_admitted_as_local(self) -> None:
        """A loopback peer with a wrong token is not treated as local."""
        endpoint = local_endpoint.read_endpoint(self.endpoint_file)
        assert endpoint is not None
        async with connect(
            endpoint.url,
            ssl=local_endpoint.client_ssl_context(endpoint),
            open_timeout=10,
            close_timeout=2.0,
            compression=None,
        ) as ws:
            await ws.send(json.dumps({"type": "auth", "token": "not-the-token"}))
            reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
        self.assertEqual(reply.get("type"), "auth_required")

    async def test_ready_yields_focusinput_to_local_client(self) -> None:
        """A ``ready`` command over the local channel produces a ``focusInput`` reply."""
        reader, writer = await open_local_connection(self.server)
        try:
            writer.write(
                json.dumps(
                    {"type": "ready", "tabId": "tab-local-1",
                     "restoredTabs": []},
                ).encode("utf-8") + b"\n",
            )
            await writer.drain()
            focus = await recv_until(reader.readline, "focusInput", 10.0)
            self.assertEqual(focus.get("tabId"), "tab-local-1")
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def test_broadcast_fans_out_to_local_client(self) -> None:
        """Backend broadcasts reach local clients via the WebPrinter fan-out."""
        reader, writer = await open_local_connection(self.server)
        try:
            writer.write(
                json.dumps(
                    {"type": "ready", "tabId": "tab-local-3",
                     "restoredTabs": []},
                ).encode("utf-8") + b"\n",
            )
            await writer.drain()
            await recv_until(reader.readline, "focusInput", 10.0)

            self.server._printer.broadcast(
                {"type": "ping", "tabId": "tab-local-3", "value": 42},
            )
            ping = await recv_until(reader.readline, "ping", 10.0)
            self.assertEqual(ping.get("value"), 42)
            self.assertEqual(ping.get("tabId"), "tab-local-3")
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def test_submit_with_large_attachment_is_processed(self) -> None:
        """A ``submit`` whose JSON frame exceeds 64 KiB (e.g. a
        base64-encoded image attachment) must still be parsed and
        produce a ``setTaskText`` broadcast.  Regression test for the
        bug where any task with an attached image/PDF was silently
        dropped because the local channel's line reader capped a frame
        at 64 KiB and the handler's outer ``except Exception`` closed
        the connection.
        """
        reader, writer = await open_local_connection(self.server)
        try:
            writer.write(
                json.dumps(
                    {"type": "ready", "tabId": "tab-local-att",
                     "restoredTabs": []},
                ).encode("utf-8") + b"\n",
            )
            await writer.drain()
            await recv_until(reader.readline, "focusInput", 10.0)

            big_b64 = "A" * (200 * 1024)
            submit = {
                "type": "submit",
                "tabId": "tab-local-att",
                "prompt": "look at this image",
                # Unavailable on purpose: the run is refused, no provider is called.
                "model": "no-such-model-local-att",
                "workDir": self.tmpdir,
                "attachments": [
                    {
                        "name": "screenshot.png",
                        "mimeType": "image/png",
                        "data": big_b64,
                    },
                ],
                "useWorktree": False,
                "isParallel": False,
            }
            line = json.dumps(submit).encode("utf-8") + b"\n"
            self.assertGreater(len(line), 64 * 1024)
            writer.write(line)
            await writer.drain()

            echo = await recv_until(reader.readline, "setTaskText", 5.0)
            self.assertEqual(echo.get("text"), "look at this image")
            self.assertEqual(echo.get("tabId"), "tab-local-att")
            async with asyncio.timeout(30):
                while True:
                    msg = json.loads(await reader.readline())
                    if msg.get("type") == "status" and msg.get("running") is False:
                        break
            self.assertEqual(msg.get("tabId"), "tab-local-att")
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def test_active_tasks_query_idle_daemon_returns_zero(self) -> None:
        """``activeTasksQuery`` returns count=0 when no agent is running.

        Locks in the wire format ``install.sh`` relies on to decide
        whether to SIGTERM the daemon after an install.  An idle
        daemon must return ``{type: "activeTasksResponse", count: 0,
        tabs: []}`` so the installer is allowed to restart it on a
        fingerprint change.
        """
        reader, writer = await open_local_connection(self.server)
        try:
            query = json.dumps({"type": "activeTasksQuery"}).encode("utf-8")
            writer.write(query + b"\n")
            await writer.drain()
            msg = await recv_until(reader.readline, "activeTasksResponse", 10.0)
            self.assertEqual(msg.get("count"), 0)
            self.assertEqual(msg.get("tabs"), [])
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def test_active_tasks_query_reports_running_tab(self) -> None:
        """When a tab claims to be running a task, the query reports it.

        Reproduces the SIGTERM regression by registering an active
        ``AgentState`` in the registry and verifying the local query
        returns ``count=1`` plus a ``"<tab_id>(task=<id>)"``
        descriptor — the same shape the SIGTERM log line prints.  This
        is the signal the installer uses to defer the restart.
        """
        from kiss.server import agent_state
        from kiss.server.agent_state import AgentState

        fake_tab_id = "ad4ecb65-2878-4c2c-9736-3bb9be18814a"
        state = AgentState(
            "74",
            tab_id=fake_tab_id,
            server_owned=True,
            is_task_active=True,
        )
        agent_state.register(state)
        try:
            reader, writer = await open_local_connection(self.server)
            try:
                writer.write(
                    json.dumps({"type": "activeTasksQuery"}).encode("utf-8")
                    + b"\n",
                )
                await writer.drain()
                msg = await recv_until(reader.readline, "activeTasksResponse", 10.0)
                self.assertEqual(msg.get("count"), 1)
                tabs = msg.get("tabs")
                self.assertIsInstance(tabs, list)
                assert isinstance(tabs, list)
                self.assertEqual(len(tabs), 1)
                self.assertEqual(tabs[0], f"{fake_tab_id}(task=74)")
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
        finally:
            agent_state.unregister("74", state)

    async def test_stop_async_removes_endpoint_file(self) -> None:
        """``stop_async`` removes the endpoint file it wrote on shutdown."""
        extra_endpoint = Path(self.tmpdir) / "sorcar-local-extra.json"
        srv = self._make_server("2", extra_endpoint)
        await srv.start_async()
        self.assertTrue(extra_endpoint.exists())
        await srv.stop_async()
        self.assertFalse(extra_endpoint.exists())

    async def test_stop_async_keeps_a_successors_endpoint_file(self) -> None:
        """A daemon stopping after a successor took over must not delete
        the successor's endpoint file: the token in the file is the
        ownership witness."""
        shared = Path(self.tmpdir) / "sorcar-local-shared.json"
        first = self._make_server("3", shared)
        await first.start_async()
        second = self._make_server("4", shared)
        await second.start_async()
        written = local_endpoint.read_endpoint(shared)
        assert written is not None
        self.assertEqual(written.token, second.local_token)
        await first.stop_async()
        still = local_endpoint.read_endpoint(shared)
        assert still is not None
        self.assertEqual(still.token, second.local_token)
        await second.stop_async()
        self.assertFalse(shared.exists())
