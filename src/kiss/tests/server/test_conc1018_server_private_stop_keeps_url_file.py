# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: stopping a private (loopback-only) daemon leaves the canonical
daemon's ``remote-url.json`` alone, and builds no MCP manager.

The channel-agent launcher's in-process daemon shares the Sorcar home
with the canonical ``kiss-web`` daemon and never writes the URL file
(``start_private_async``), yet ``stop_async`` unlinked it
unconditionally, so ``kiss-web --url`` and the machine probes lost the
live daemon's URL until its watchdog rewrote it (findings I2-F2).

A real :class:`RemoteAccessServer` is started on its private loopback
endpoint and stopped; the URL file it is given (standing in for the
canonical daemon's) must survive with its content.  A daemon that is
not private still removes the file it owns on stop.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

from kiss.agents.sorcar import local_endpoint, sea_commands
from kiss.agents.sorcar.mcp_servers import MCPManager, MCPServerConfig
from kiss.core import browser_handoff
from kiss.core.processes import pid_alive
from kiss.server import user_browser
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.agents.sorcar.conftest import reset_sea_registry
from kiss.tests.server.conftest import redirect_persistence, restore_persistence
from kiss.tests.server.pause import Pause

URL_CONTENT = '{"local": "http://localhost:1", "remote": "https://canonical.example"}\n'

# A real stdio MCP server that records its pid, so the test can prove
# the child the daemon shutdown must reap is gone afterwards.
MCP_SERVER_SCRIPT = """
import os, sys
from mcp.server.fastmcp import FastMCP

open(sys.argv[1], "w").write(str(os.getpid()))
mcp = FastMCP("stopsrv")


@mcp.tool()
def ping() -> str:
    return "pong"


mcp.run(transport="stdio")
"""


class PrivateStopKeepsUrlFileTest(IsolatedAsyncioTestCase):
    """``stop_async`` removes only a URL file the server itself owns."""

    async def asyncSetUp(self) -> None:
        reset_sea_registry()  # no subscriber that an earlier test of the process left
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss-conc1018-urlfile-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmp))
        self.url_file = self.tmp / "remote-url.json"
        self.url_file.write_text(URL_CONTENT, encoding="utf-8")

    def _server(self) -> RemoteAccessServer:
        """A server on this test's files, stopped by the cleanup even when the test fails.

        The cleanups run last registered first, so its stop comes before
        the persistence restore and the removal of the directory.
        """
        server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            url_file=self.url_file,
            local_endpoint_file=self.tmp / "sorcar-local.json",
            work_dir=str(self.tmp),
        )
        self.addAsyncCleanup(server.stop_async)
        self.assertEqual(server._url_file, self.url_file)
        return server

    async def test_private_daemon_stop_keeps_the_canonical_url_file(self) -> None:
        server = self._server()
        await server.start_private_async()
        self.assertTrue(server._local_only)
        self.assertEqual(self.url_file.read_text(encoding="utf-8"), URL_CONTENT)
        await server.stop_async()
        self.assertTrue(self.url_file.exists(), "the private daemon unlinked the URL file")
        self.assertEqual(self.url_file.read_text(encoding="utf-8"), URL_CONTENT)

    async def test_public_daemon_stop_removes_its_own_url_file(self) -> None:
        # Its own: the file it published, not one another daemon wrote
        # (a successor's, or here the pre-seeded one it never replaced).
        server = self._server()
        self.assertFalse(server._local_only)
        await server.stop_async()
        self.assertTrue(self.url_file.exists(), "a file this daemon never wrote is not its own")
        server = self._server()
        await server.start_async()
        self.assertNotEqual(self.url_file.read_text(encoding="utf-8"), URL_CONTENT)
        await server.stop_async()
        self.assertFalse(self.url_file.exists())

    async def test_a_second_start_binds_no_second_listener(self) -> None:
        """A server that serves is started once: a stop leaves no listener of it.

        Every start bound a listener of its own and kept the handle of
        the last one alone, so the stop closed that one and the others
        served on, on ports nothing knew any more.
        """
        for start, other in (
            ("start_private_async", "start_async"), ("start_async", "start_private_async"),
        ):
            server = self._server()
            await getattr(server, start)()
            listener, port, private = server._ws_server, server.port, server._local_only
            # Again, and as the other kind of server: it stays the one it is.
            await asyncio.gather(getattr(server, start)(), getattr(server, other)())
            self.assertIs(server._ws_server, listener, start)
            self.assertEqual((server.port, server._local_only), (port, private), start)
            await server.stop_async()
            with self.assertRaises(OSError, msg=start):
                socket.create_connection(("127.0.0.1", port), timeout=2).close()

    async def test_stop_keeps_what_another_daemon_installed_for_the_process(self) -> None:
        """A server that installed nothing for the process takes nothing of it down.

        The browser hand-offs and the SEA-registry watcher are the
        process's, installed by the start of the public daemon.  The
        stop of a private daemon, and of a server never started, took
        them down with the public daemon still serving: its sign-in
        pages went to the default browser and it noticed no new SEA
        command any more.  So did a public start on the serving
        daemon's port, which registered its own before it bound nothing.
        """
        public = self._server()
        await public.start_async()
        try:
            for started in (True, False):
                other = RemoteAccessServer(
                    host="127.0.0.1",
                    port=0,
                    url_file=self.tmp / "other-url.json",
                    local_endpoint_file=self.tmp / "other-local.json",
                    work_dir=str(self.tmp),
                )
                if started:
                    await other.start_private_async()
                await other.stop_async()
                self.assertIs(user_browser._daemon, public.user_browser, started)
                self.assertIsNotNone(browser_handoff._browser_tab_opener, started)
                watcher = sea_commands._watcher_thread
                self.assertTrue(watcher is not None and watcher.is_alive(), started)
            late = RemoteAccessServer(
                host="127.0.0.1",
                port=public.port,
                url_file=self.tmp / "other-url.json",
                local_endpoint_file=self.tmp / "other-local.json",
                work_dir=str(self.tmp),
            )
            with self.assertRaises(SystemExit):  # "cannot bind": the port is the public daemon's
                await late.start_async()
            self.assertIs(user_browser._daemon, public.user_browser)
            self.assertEqual(
                browser_handoff._browser_tab_opener,
                public._agent_server.browser_tabs.open_for_user,
            )
            watcher = sea_commands._watcher_thread
            self.assertTrue(watcher is not None and watcher.is_alive())
        finally:
            await public.stop_async()
        # The daemon that installed them takes them down.
        self.assertIsNone(user_browser._daemon)
        self.assertIsNone(browser_handoff._browser_tab_opener)
        self.assertIsNone(sea_commands._watcher_thread)

    async def test_stop_overtaken_by_the_next_daemon_keeps_that_daemons_handoffs(self) -> None:
        """A daemon whose stop the next daemon on its port overtook unregisters nothing of it.

        The stopping daemon has closed its listener and is about to
        remove its endpoint file (held there by a :class:`Pause` hook)
        when the process's next daemon binds the port and registers
        its own browser hand-offs.  The first one, which had registered
        some once, then took them down, and stopped the SEA-registry
        poller that the next daemon had subscribed to.
        """
        first = self._server()
        await first.start_async()
        with Pause(local_endpoint.remove_endpoint_if_owned.__code__, lambda local: True) as held:
            stopping = asyncio.ensure_future(first.stop_async())
            self.assertTrue(await asyncio.to_thread(held.paused.wait, 30))
            successor = RemoteAccessServer(
                host="127.0.0.1",
                port=first.port,
                url_file=self.tmp / "other-url.json",
                local_endpoint_file=self.tmp / "other-local.json",
                work_dir=str(self.tmp),
            )
            await successor.start_async()
            try:
                held.release()
                await stopping
                self.assertIs(user_browser._daemon, successor.user_browser)
                self.assertEqual(
                    browser_handoff._browser_tab_opener,
                    successor._agent_server.browser_tabs.open_for_user,
                )
                watcher = sea_commands._watcher_thread
                self.assertTrue(watcher is not None and watcher.is_alive())
            finally:
                await successor.stop_async()
        self.assertIsNone(user_browser._daemon)
        self.assertIsNone(browser_handoff._browser_tab_opener)
        self.assertIsNone(sea_commands._watcher_thread)

    async def test_stop_without_mcp_use_builds_no_mcp_manager(self) -> None:
        """D1-F2: the shutdown path disconnects only an EXISTING MCP manager.

        A daemon that never used an MCP server used to build one (a
        loop thread plus an ``atexit`` hook) on shutdown just to
        disconnect an empty pool.
        """
        if MCPManager._instance is not None:
            self.skipTest("an earlier test in this process already built the MCP manager")
        server = self._server()
        await server.start_private_async()
        await server.stop_async()
        self.assertIsNone(MCPManager._instance)
        self.assertNotIn("mcp-manager", [t.name for t in threading.enumerate()])

    async def test_stop_disconnects_an_existing_mcp_manager(self) -> None:
        """An existing manager's live connection is torn down on stop.

        A real stdio MCP server is connected (handshake complete, its
        tool listed) before the daemon stops; afterwards the manager
        survives for an embedder, but its pool is empty and the child
        process is gone.
        """
        script = self.tmp / "mcp_server.py"
        script.write_text(MCP_SERVER_SCRIPT, encoding="utf-8")
        pid_file = self.tmp / "mcp_server.pid"
        config = MCPServerConfig(
            name="stopsrv",
            command=sys.executable,
            args=(str(script), str(pid_file)),
        )
        manager = MCPManager.instance()
        saved_streams = (sys.stdin, sys.stderr)
        # pytest's capture replaces the streams with objects that have no
        # file descriptor; the stdio transport hands real ones to the child.
        sys.stdin = open(os.devnull, encoding="utf-8")  # noqa: SIM115
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
        try:
            conn = await asyncio.to_thread(manager.connect, config)
            self.assertEqual(conn.error, "", conn.error)
            self.assertIn("ping", [t.name for t in conn.tools])
            self.assertEqual(len(manager._connections), 1)
            pid = int(pid_file.read_text(encoding="utf-8"))
            self.assertTrue(pid_alive(pid))

            server = self._server()
            await server.start_private_async()
            await server.stop_async()

            self.assertIs(MCPManager._instance, manager)
            self.assertEqual(manager._connections, {})
            self.assertTrue(self._wait_dead(pid), f"MCP child {pid} survived the stop")
        finally:
            manager.shutdown()
            sys.stdin.close()
            sys.stderr.close()
            sys.stdin, sys.stderr = saved_streams

    @staticmethod
    def _wait_dead(pid: int) -> bool:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if not pid_alive(pid):
                return True
            time.sleep(0.05)
        return False
