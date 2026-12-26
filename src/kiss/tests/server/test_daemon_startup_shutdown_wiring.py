# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Daemon start-up and shutdown obligations.

Both tests drive a **real** :class:`~kiss.server.web_server.RemoteAccessServer`
bound to a temporary Unix-domain socket and an ephemeral TCP port, with
an isolated ``KISS_HOME`` and a scratch history database.  Nothing is
mocked, patched or doubled.

* **K2-5** — ``apply_config_to_env`` had exactly one caller repo-wide,
  the ``saveConfig`` command handler.  A freshly started ``kiss-web``
  daemon therefore never applied the *persisted* ``max_budget`` to the
  process config: it kept the declared default until the user happened
  to open and close the settings panel.

* **K2-6** — no module under ``kiss/server/`` referenced MCP at all, so
  the stdio **child processes** ``MCPManager`` spawns were reaped only
  by its ``atexit`` hook — which does not run when the daemon is
  killed.  Every shutdown that was not a clean interpreter exit
  orphaned them.

* **L2-2** — only the synchronous ``start()`` finalizer stopped the
  ``@``-picker's file-index worker thread; ``stop_async`` ran
  ``_shutdown_children`` without it, so an embedder that stops the
  daemon through the async API kept a worker blocked on its queue for
  the life of the process, with the server graph it retains.

* **L2-1** — the ghost-text autocomplete worker had no stop at all:
  neither shutdown API joined it, so every daemon that served one
  ``complete`` command left a thread blocked on its queue, retaining the
  server graph and still answering requests queued behind it.

* **P201-4** — the endpoint file a login finds the daemon by was
  written before the daemon made the inbox the login leaves its
  enrolment request in; a login in between was told the daemon is too
  old to have one.

* **P201-5** — a request is out of the inbox once the daemon took it.
  A stop that cancelled the watcher then left it without a reply, and
  no later daemon could find it.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from kiss.agents.sorcar import machine_inbox, tab_mirror
from kiss.agents.sorcar.mcp_servers import MCPManager, MCPServerConfig
from kiss.core import browser_handoff, user_config
from kiss.core import config as config_module
from kiss.core.processes import pid_alive
from kiss.server import autocomplete, talk_player, web_server
from kiss.server.browser_tab import BrowserTabService
from kiss.server.server import AgentServer
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import wait_for
from kiss.tests.local_ws import _generate_self_signed_cert, open_local_connection
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.conftest import (
    clear_agent_states,
    environ,
    find_free_port,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.pause import Pause, Pauses, any_call, noted

#: A real MCP server: it records its pid, then serves the stdio
#: transport for real.  Used to prove the daemon reaps its children.
_MCP_SERVER_SOURCE = """
import os
import sys

from mcp.server.fastmcp import FastMCP

with open(sys.argv[1], "w", encoding="utf-8") as handle:
    handle.write(str(os.getpid()))

server = FastMCP("k2-probe")


@server.tool()
def ping() -> str:
    \"\"\"Return a constant so the handshake has something to advertise.\"\"\"
    return "pong"


server.run()
"""


def _pid_gone(pid: int) -> bool:
    """Whether *pid* has exited: a predicate for :func:`wait_for`."""
    return not pid_alive(pid)


def _shutdown_mcp() -> None:
    """Close the process's MCP connections; the manager reaps the children it spawned."""
    MCPManager.instance().shutdown()


class _DaemonHarness(IsolatedAsyncioTestCase):
    """A real daemon with a temp local endpoint, fully isolated from ``~/.kiss``."""

    #: Config written before the server is constructed.
    config: dict[str, Any] = {}

    async def asyncSetUp(self) -> None:
        # Every acquisition registers its undo at once (LIFO cleanups): a
        # set-up or a server stop that fails still restores the rest.
        self.tmpdir = Path(self.enterContext(tempfile.TemporaryDirectory(
            prefix="kiss-k2-daemon-", ignore_cleanup_errors=True,
        )))
        self.kiss_home = self.tmpdir / ".kiss"
        self.work_dir = self.tmpdir / "repo"
        self.work_dir.mkdir()
        for name in ("CONFIG_DIR", "CONFIG_PATH"):
            self.addCleanup(setattr, user_config, name, getattr(user_config, name))
        self.enterContext(environ(KISS_HOME=str(self.kiss_home)))
        user_config.CONFIG_DIR = self.kiss_home
        user_config.CONFIG_PATH = self.kiss_home / "config.json"
        defaults = config_module.DEFAULT_CONFIG
        self.addCleanup(setattr, defaults, "max_budget", defaults.max_budget)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        self.addCleanup(clear_agent_states)
        (self.kiss_home / "config.json").write_text(
            json.dumps({"work_dir": str(self.work_dir), **self.config}),
            encoding="utf-8",
        )
        _generate_self_signed_cert(self.tmpdir / "cert.pem", self.tmpdir / "key.pem")
        self.server = self._daemon("")
        self._stopped = False
        self.addAsyncCleanup(self._stop_unless_stopped)

    def _daemon(self, name: str, port: int = 0) -> RemoteAccessServer:
        """A daemon of this home, its URL and endpoint files prefixed with *name*."""
        return RemoteAccessServer(
            host="127.0.0.1",
            port=port or find_free_port(),
            certfile=str(self.tmpdir / "cert.pem"),
            keyfile=str(self.tmpdir / "key.pem"),
            url_file=self.tmpdir / f"{name}remote-url.json",
            local_endpoint_file=self.tmpdir / f"{name}sorcar-local.json",
            work_dir=str(self.work_dir),
        )

    async def _stop_unless_stopped(self) -> None:
        if not self._stopped:
            await self.server.stop_async()

    async def _stop(self) -> None:
        """Stop the daemon exactly once."""
        await self.server.stop_async()
        self._stopped = True


class TestStartupAppliesPersistedConfig(_DaemonHarness):
    """K2-5: a fresh daemon must honour the saved budget immediately."""

    config = {"max_budget": 42.5}

    async def test_persisted_budget_reaches_the_process_config(self) -> None:
        """Starting the daemon applies the saved ``max_budget``."""
        self.assertAlmostEqual(
            config_module.DEFAULT_CONFIG.max_budget,
            42.5,
            msg="a freshly started daemon kept the declared default "
            "budget: the persisted config was never applied to the "
            "process, so it took effect only once the user opened and "
            "closed the settings panel",
        )

    async def test_startup_and_save_config_agree(self) -> None:
        """The start-up path and the ``saveConfig`` path apply the same value."""
        await self.server.start_async()
        reader, writer = await open_local_connection(self.server, limit=1 << 20)
        try:
            writer.write(
                json.dumps(
                    {
                        "type": "saveConfig",
                        "config": {"max_budget": 55.25},
                    },
                ).encode("utf-8")
                + b"\n",
            )
            await writer.drain()
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if config_module.DEFAULT_CONFIG.max_budget == 55.25:
                    break
                await asyncio.sleep(0.05)
        finally:
            writer.close()
        self.assertAlmostEqual(config_module.DEFAULT_CONFIG.max_budget, 55.25)
        del reader

        # Restarting the daemon in this process must land on the value
        # saveConfig just persisted, with no settings panel involved.
        config_module.DEFAULT_CONFIG.max_budget = 1.0
        await self._stop()
        restarted = self._daemon("restarted-")
        self.addAsyncCleanup(restarted.stop_async)
        self.assertAlmostEqual(
            config_module.DEFAULT_CONFIG.max_budget,
            55.25,
            msg="a restarted daemon ignored the budget saveConfig persisted",
        )


class TestShutdownReapsMcpChildren(_DaemonHarness):
    """K2-6: the daemon must not orphan MCP stdio children."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        # The manager reaps the children it spawned; a raw kill of the
        # recorded pid could hit an unrelated process once it was reused.
        self.addCleanup(_shutdown_mcp)
        self._mcp_pid = 0

    async def test_stop_async_kills_the_stdio_child(self) -> None:
        """Stopping the daemon terminates the MCP server it hosted."""
        script = self.tmpdir / "k2_mcp_server.py"
        script.write_text(_MCP_SERVER_SOURCE, encoding="utf-8")
        pidfile = self.tmpdir / "mcp.pid"

        await self.server.start_async()
        conn = await asyncio.to_thread(
            MCPManager.instance().connect,
            MCPServerConfig(
                name="k2-probe",
                transport="stdio",
                command=sys.executable,
                args=(str(script), str(pidfile)),
            ),
        )
        self.assertFalse(conn.error, f"MCP handshake failed: {conn.error}")
        self._mcp_pid = int(pidfile.read_text(encoding="utf-8"))
        self.assertTrue(
            pid_alive(self._mcp_pid), "the MCP child died before shutdown",
        )
        player = talk_player.shared_player()
        self.addCleanup(talk_player.shutdown)

        # Another server of the process, which serves nothing, stops
        # meanwhile: the connections and the talk player are the
        # process's, and the daemon that serves still uses them.
        idle = self._daemon("idle-")
        await idle.stop_async()
        self.assertTrue(
            pid_alive(self._mcp_pid),
            "an idle server's stop ended the serving daemon's MCP child",
        )
        self.assertIs(
            talk_player.shared_player(), player,
            "an idle server's stop shut the serving daemon's talk player down",
        )

        # The daemon stops, the last of the process that serves, and ends
        # them.  A server that binds meanwhile takes no request until it
        # has: its tasks would connect through what is being ended.
        successor = self._daemon("next-")
        self.addAsyncCleanup(successor.stop_async)
        waited = threading.Event()
        ending = Pause(RemoteAccessServer._disconnect_mcp_servers.__code__, any_call)
        # Entered after the successor joined the live servers: from then
        # on it may take no request before the teardown has ended.
        waiting = Pause(web_server._await_process_teardown.__code__, partial(noted, waited))
        with Pauses(ending, waiting):
            stopping = asyncio.ensure_future(self._stop())
            starting: asyncio.Future[None] | None = None
            try:
                self.assertTrue(await asyncio.to_thread(ending.paused.wait, 30))
                starting = asyncio.ensure_future(successor.start_async())
                self.assertTrue(
                    await asyncio.to_thread(waited.wait, 30),
                    "the successor never waited for the process's teardown",
                )
                self.assertFalse(
                    starting.done(),
                    "a server served while the process's MCP connections were being ended",
                )
                ending.release()
                async with asyncio.timeout(60):
                    await stopping
                    await starting
            finally:
                ending.release()
                await asyncio.wait([t for t in (stopping, starting) if t is not None], timeout=60)

        self.assertTrue(
            await asyncio.to_thread(wait_for, partial(_pid_gone, self._mcp_pid), 30.0),
            "the MCP stdio child outlived the daemon: no server module "
            "ever disconnected the MCP manager, so its children were "
            "left to an atexit hook that a killed daemon never runs",
        )
        self.assertIs(
            talk_player.shared_player(), player,
            "the daemon's stop shut down the talk player of the server that serves after it",
        )
        await successor.stop_async()
        self.assertIsNot(talk_player.shared_player(), player)


class TestMachineInbox(_DaemonHarness):
    """P201-4, P201-5: the inbox a login leaves its enrolment request in, at start and at stop."""

    async def test_the_inbox_is_made_before_the_daemon_is_advertised(self) -> None:
        """A login finds the daemon by its endpoint file, and expects the inbox beside it."""
        endpoint = self.tmpdir / "sorcar-local.json"
        with Pause(machine_inbox.inbox.__code__, any_call) as making:
            starting = asyncio.ensure_future(self.server.start_async())
            self.assertTrue(await asyncio.to_thread(making.paused.wait, 30))
            self.assertFalse(endpoint.exists(), "the daemon was advertised before it had an inbox")
            making.release()
            await asyncio.wait_for(starting, 30)
        self.assertTrue((self.kiss_home / machine_inbox.INBOX_DIR).is_dir())
        self.assertTrue(endpoint.exists())

    async def test_a_stop_answers_the_request_it_took_out_of_the_inbox(self) -> None:
        """The stop lands while the daemon carries a request out: its login still gets the reply.

        Two requests wait in the inbox.  The one the daemon took is
        carried out to its reply, with the listeners closed and the
        endpoint withdrawn meanwhile: the stop used to wait first, a
        daemon that still took commands, and for every request that
        waited.  The other one is left in the inbox, where the next
        daemon finds it.

        The loop is an embedder's, whose executor has one worker: the
        request carried out held it, and the stop stayed advertised
        until the request was through.
        """
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        await self.server.start_async()
        inbox = machine_inbox.inbox(self.kiss_home)
        now = time.time()
        first, second = uuid.uuid4().hex, uuid.uuid4().hex
        endpoint = self.tmpdir / "sorcar-local.json"
        with Pause(RemoteAccessServer._admit_enrolment.__code__, any_call) as admitting:
            # Staged outside the inbox and renamed in, timestamp and all:
            # a watcher that takes the request at once sees it complete.
            for request_id, written in ((first, now - 2), (second, now - 1)):
                staged = self.tmpdir / f"{request_id}.staged"
                staged.write_bytes(b"no request")
                os.utime(staged, (written, written))
                os.replace(staged, inbox / f"{request_id}.request")
            async with asyncio.timeout(30):
                while not admitting.paused.is_set():
                    await asyncio.sleep(0.01)
            listener = self.server._ws_server
            stopping = asyncio.ensure_future(self._stop())
            deadline = time.monotonic() + 15
            while (listener.is_serving() or endpoint.exists()) and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            self.assertFalse(
                listener.is_serving(), "the stop waited for the inbox, still listening",
            )
            self.assertFalse(endpoint.exists(), "the stop waited for the inbox, still advertised")
            self.assertFalse(stopping.done(), "the stop did not wait for the request carried out")
            admitting.release()
            await asyncio.wait_for(stopping, 60)
        self.assertTrue(
            (inbox / f"{first}.reply").is_file(),
            "the daemon took the request and stopped without a reply",
        )
        self.assertEqual(
            json.loads((inbox / f"{first}.reply").read_text(encoding="utf-8")),
            {"error": "the enrolment request is not an object"},
        )
        self.assertEqual(
            sorted(path.name for path in inbox.iterdir()),
            sorted([f"{first}.reply", f"{second}.request"]),
            "the stopping daemon took a request it did not carry out",
        )


class TestShutdownStopsFileIndexWorker(_DaemonHarness):
    """L2-2: ``stop_async`` stops the file-index worker like ``start()`` does."""

    config: dict[str, Any] = {}

    async def test_stop_async_stops_the_file_index_worker(self) -> None:
        """The worker thread a picker request started is joined by stop_async."""
        await self.server.start_async()
        registry = self.server._agent_server._file_index
        ready = threading.Event()
        self.assertTrue(registry.ensure(str(self.work_dir), ready.set))
        self.assertTrue(ready.wait(30.0), "the file-index build never called back")
        worker = registry._worker
        assert worker is not None
        self.assertTrue(worker.is_alive())

        await self._stop()

        worker.join(timeout=5.0)
        self.assertFalse(
            worker.is_alive(),
            "stop_async left the file-index worker blocked on its queue: only "
            "start()'s finalizer stopped it, _shutdown_children never did",
        )
        self.assertFalse(
            registry.ensure(str(self.work_dir), None),
            "a stopped daemon's index registry must refuse new builds",
        )


class TestShutdownStopsAutocompleteWorker(_DaemonHarness):
    """L2-1: ``stop_async`` stops the ghost-text autocomplete worker."""

    config: dict[str, Any] = {}

    async def test_stop_async_stops_the_autocomplete_worker(self) -> None:
        """The worker a ``complete`` command started is joined; none starts after."""
        await self.server.start_async()
        agent = self.server._agent_server
        agent._cmd_complete(
            {"type": "complete", "query": "he", "connId": "c1", "tabId": "t1"},
        )
        worker = agent._complete_worker
        assert worker is not None
        self.assertTrue(worker.is_alive())

        await self._stop()

        worker.join(timeout=5.0)
        self.assertFalse(
            worker.is_alive(),
            "stop_async left the autocomplete worker blocked on its queue: "
            "_shutdown_children never stopped it",
        )
        agent._cmd_complete(
            {"type": "complete", "query": "hel", "connId": "c1", "tabId": "t1"},
        )
        self.assertIs(
            agent._complete_worker, worker,
            "a stopped daemon must not start a new autocomplete worker",
        )
        assert agent._complete_queue is not None
        self.assertTrue(agent._complete_queue.empty(), "a stopped daemon queues no request")


class TestAutocompleteWorkerStop(unittest.TestCase):
    """L2-1: the stop drops queued requests and silences a late completion."""

    def test_stop_drops_the_queue_and_a_late_completion_publishes_nothing(self) -> None:
        """A completion computing at the stop publishes nothing; the queue is dropped."""
        printer = MemoryPrinter()
        server = AgentServer(printer=printer)
        # Hold the worker between computing the completions of the first
        # request and publishing them (``_ghost_suffix`` is the first
        # call after ``_complete_many``).  Cleanups run LIFO: the worker
        # is let go before the stop that joins it, whatever failed.
        self.addCleanup(server._stop_complete_worker)
        computed = self.enterContext(Pause(autocomplete._ghost_suffix.__code__, any_call))
        server._cmd_complete(
            {"type": "complete", "query": "hel", "connId": "c1", "tabId": "t1"},
        )
        self.assertTrue(computed.paused.wait(10), "the worker never computed a completion")
        worker = server._complete_worker
        assert worker is not None
        # Queued behind the held request.
        server._cmd_complete(
            {"type": "complete", "query": "hello", "connId": "c2", "tabId": "t2"},
        )

        stopper = threading.Thread(target=server._stop_complete_worker, daemon=True)
        stopper.start()
        self.addCleanup(stopper.join, 10)
        self.addCleanup(computed.release)  # before the join, should an assertion fail
        self.assertTrue(
            wait_for(partial(getattr, server, "_complete_stopped"), 10),
            "the stop never marked the worker",
        )
        computed.release()
        stopper.join(10)
        self.assertFalse(stopper.is_alive(), "the stop did not return")
        worker.join(5)
        self.assertFalse(worker.is_alive(), "the worker outlived the stop")

        published = [
            e for e in printer.emitted if e.get("type") in ("ghost", "completions")
        ]
        self.assertEqual(published, [], "a completion finishing after the stop published")
        # After the stop: no new worker, nothing queued, a second stop is a no-op.
        server._cmd_complete(
            {"type": "complete", "query": "help", "connId": "c3", "tabId": "t3"},
        )
        self.assertIs(server._complete_worker, worker)
        assert server._complete_queue is not None
        self.assertTrue(server._complete_queue.empty())
        server._stop_complete_worker()


class TestBrowserTabHandoffRegistration(_DaemonHarness):
    """Sign-in pages and the user's Chrome tabs reach the Browser tab only while it serves."""

    config: dict[str, Any] = {}

    async def test_opener_is_registered_while_serving_and_cleared_on_stop(self) -> None:
        """start_async registers the Browser-tab opener and the mirror service; stop_async
        clears them, the mirror service only when no later daemon has registered its own."""
        self._keep_handoffs()
        browser_tabs = self.server._agent_server.browser_tabs
        self.assertIsNot(
            tab_mirror._mirrors, browser_tabs, "a daemon that was only made shows no tabs"
        )
        await self.server.start_async()
        self.assertIs(
            tab_mirror._mirrors,
            browser_tabs,
            "a served daemon shows the tabs its tools drive in the user's Chrome",
        )
        opener = browser_handoff._browser_tab_opener
        self.assertIsNotNone(opener, "a served daemon must hand sign-in pages to its tab")
        assert opener is not None
        self.assertEqual(
            opener.__func__,  # type: ignore[attr-defined]
            type(self.server._agent_server.browser_tabs).open_for_user,
        )
        self.assertIs(
            opener.__self__,  # type: ignore[attr-defined]
            self.server._agent_server.browser_tabs,
        )
        self.assertEqual(
            browser_handoff._browser_tab_waits,
            self.server._agent_server.browser_tabs.waits_for_user,
            "and must say when the tab of a page it opened no longer waits",
        )
        later = BrowserTabService(MemoryPrinter(), self.tmpdir / "later-profile")
        self.addCleanup(later.shutdown)
        self.addCleanup(tab_mirror.unset_mirrors, later)
        tab_mirror.set_mirrors(later)
        await self._stop()
        self.assertIsNone(
            browser_handoff._browser_tab_opener,
            "a stopped daemon's tab has no surfaces: hand-offs must fall back",
        )
        self.assertIsNone(browser_handoff._browser_tab_waits)
        self.assertIs(tab_mirror._mirrors, later, "a stopping daemon unregisters itself alone")
        tab_mirror.unset_mirrors(later)
        self.assertIsNone(tab_mirror._mirrors)

    async def test_failed_setup_leaves_no_opener_behind(self) -> None:
        """A setup that binds no port leaves no registration behind."""
        opener, waits, mirrors = self._keep_handoffs()
        # Occupy the daemon's port so binding the WSS listener fails at once.
        blocker = socket.socket()
        blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        blocker.bind(("127.0.0.1", self.server.port))
        blocker.listen(1)
        try:
            with self.assertRaises(SystemExit):  # "cannot bind" is fatal for the daemon
                await self.server.start_async()
        finally:
            blocker.close()
        self._stopped = True
        self.assertIsNone(self.server._ws_server)
        self.assertIs(browser_handoff._browser_tab_opener, opener)
        self.assertIs(browser_handoff._browser_tab_waits, waits)
        self.assertIs(tab_mirror._mirrors, mirrors)

    def _keep_handoffs(self) -> tuple[Any, Any, Any]:
        """Give the process back its hand-off registrations at the end; return them.

        Process-global: a daemon an earlier test of this process left
        serving (or still stopping) may have registered its own.  The
        daemon is stopped first, since its stop clears the opener.
        """
        saved = (
            browser_handoff._browser_tab_opener,
            browser_handoff._browser_tab_waits,
            tab_mirror._mirrors,
        )
        self.addCleanup(browser_handoff.set_browser_tab_opener, saved[0], saved[1])
        if saved[2] is not None:
            self.addCleanup(tab_mirror.set_mirrors, saved[2])
        self.addAsyncCleanup(self._stop_unless_stopped)
        return saved


class TestTabsFileTakeover(_DaemonHarness):
    """V7-1: ``tabs.json`` has one writer, the daemon that listens."""

    def _tabs_on_disk(self) -> list[str]:
        doc = json.loads((self.kiss_home / "tabs.json").read_text(encoding="utf-8"))
        return [row["tabId"] for row in doc["tabs"]]

    async def test_a_daemon_serves_the_tabs_the_one_before_it_left(self) -> None:
        """A daemon built while the last one still served reads the tabs again at its bind.

        It kept the tabs read at construction: its views named a tab
        closed since, and its first save put that tab back and dropped
        the one opened meanwhile.
        """
        await self.server.start_async()
        tabs = self.server._agent_server.tab_registry
        tabs.update_tab("old", chat_id="chat-old", create=True)
        successor = self._daemon("second-", self.server.port)  # reads ["old"], cannot bind yet
        tabs.close_tab("old")
        tabs.update_tab("between", chat_id="chat-between", create=True)
        await self._stop()
        await successor.start_async()
        try:
            agent = successor._agent_server
            self.assertEqual(
                agent._tab_chat_views,
                {"between": "chat-between"},
                "the views are those of the tabs read before the last daemon's changes",
            )
            agent.tab_registry.open_tab("after")
            self.assertEqual(
                self._tabs_on_disk(),
                ["between", "after"],
                "the first save published the tabs read before the last daemon's changes",
            )
        finally:
            await successor.stop_async()

    async def test_a_second_listener_does_not_write_the_served_tabs(self) -> None:
        """Two daemons of one home listen at once: the file stays the first one's (V7-R1).

        The second served the file without its lock: its first save, and
        the flush of its shutdown, put the rows it had read over those
        the first had written since.
        """
        await self.server.start_async()
        first = self.server._agent_server.tab_registry
        first.open_tab("old")
        second = self._daemon("second-")
        await second.start_async()
        try:
            first.close_tab("old")
            first.open_tab("current")
            second._agent_server.tab_registry.open_tab("second")
            self.assertTrue(second._agent_server.tab_registry.has_tab("second"))
            self.assertEqual(self._tabs_on_disk(), ["current"])
        finally:
            await second.stop_async()
        self.assertEqual(self._tabs_on_disk(), ["current"])

    async def test_a_daemon_that_never_listened_writes_no_tabs(self) -> None:
        """The shutdown of a daemon whose bind failed leaves the file to the one serving.

        The blocking ``start`` runs ``_shutdown_children`` whether the
        bind succeeded or not, and its flush wrote the rows read at
        construction when the load had completed one of them.
        """
        tabs_file = self.kiss_home / "tabs.json"
        tabs_file.write_text('{"tabs": [{"tabId": "old"}]}', encoding="utf-8")
        loser = self._daemon("second-")  # reads ["old"], a row to complete
        await self.server.start_async()
        self.server._agent_server.tab_registry.open_tab("served")
        await asyncio.to_thread(loser._shutdown_children)
        self.assertEqual(
            self._tabs_on_disk(),
            ["old", "served"],
            "a daemon that never listened wrote the tabs it had read over the served ones",
        )


if __name__ == "__main__":  # pragma: no cover — manual runs
    unittest.main()
