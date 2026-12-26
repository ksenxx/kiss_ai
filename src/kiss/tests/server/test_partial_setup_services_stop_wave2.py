# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A cancelled startup stops the ``services.d`` helpers without freezing the event loop.

``_bind_listeners`` starts the brand's ``services.d`` helpers right after
the local endpoint file is written, before the up-to-30 s wait for a
``remote_password``.  A startup cancelled during that wait rolls back in
``_setup_server``'s ``except`` branch, and stopping a helper that ignores
SIGTERM takes ``STOP_GRACE_SECONDS`` (5 s) before the SIGKILL.  That stop
used to run inline on the event loop (``_close_partial_setup``), so every
other coroutine of an embedder's loop stood still for those 5 s.

The server runs in a child process with its own empty ``KISS_HOME`` (no
password, so the startup waits) holding one helper that ignores SIGTERM.
A ticker coroutine on the same loop records how long the loop stalls
while the cancelled startup unwinds.

V11-R2: a page that asked for a restart (``serverReset``) just before the
cancel had its timer run out during those 5 s, on a server that had not
yet been marked as stopping, and the ``SIGTERM`` ended the embedder's
process.  The child asks for one over a real connection and has no
handler for the signal: it must live to print its report.

A22-4 (audit 2026-11-07): the same rollback after a LATE failure.
``_bind_listeners`` arms the watchdog, version-check, machine-registry
and deferred-restart loops and subscribes to the SEA registry, then
claims the server-reset flag; a failure there used to roll back the
listeners and services only, leaving four loops and the subscriber
running in an embedder that caught the failed start.  The claim raises
``PermissionError`` in a server subclass: Python 3.14's ``Path.is_file``
no longer re-raises the ``EACCES`` of a flag in an unreadable directory.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from kiss.agents.sorcar import local_endpoint
from kiss.core import browser_handoff
from kiss.server import agent_state, user_browser
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import posix_only, source_pinned_env
from kiss.tests.server.conftest import find_free_port
from kiss.tests.server.pause import Pause, any_call

# Ends by itself once its home is gone: a child that died left it running for good.
STUBBORN = """#!/bin/sh
trap '' TERM
echo $$ > "$KISS_HOME/stubborn.tmp"
mv "$KISS_HOME/stubborn.tmp" "$KISS_HOME/stubborn.pid"
while [ -d "$KISS_HOME" ]; do sleep 0.1; done
"""

CHILD = """
import asyncio, json, os, sys, time
from pathlib import Path
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import connect_local

tmp, home = Path(sys.argv[1]), Path(sys.argv[2])


async def tick(stamps):
    while True:
        stamps.append(time.monotonic())
        await asyncio.sleep(0.02)


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class CancelOnResetServer(RemoteAccessServer):
    # Cancels the start in the loop turn that arms the restart's timer (0.4 s):
    # the rollback's first step is queued before that timer can be due.
    async def _handle_server_reset(self, conn_id=""):
        await super()._handle_server_reset(conn_id)
        self.cancelled_at = time.monotonic()
        self.setup.cancel()


async def main():
    server = CancelOnResetServer(
        host="127.0.0.1", port=0, use_tunnel=True,
        url_file=tmp / "remote-url.json", local_endpoint_file=tmp / "sorcar-local.json",
        scheduler=False,
    )
    setup = server.setup = asyncio.create_task(server.start_async())
    marker = home / "stubborn.pid"
    deadline = time.monotonic() + 60.0
    while not marker.exists():
        assert not setup.done(), "the startup ended before its services started"
        assert time.monotonic() < deadline, "the stubborn service never started"
        await asyncio.sleep(0.02)
    pid = int(marker.read_text())
    page = await connect_local(server)
    stamps = []
    ticker = asyncio.create_task(tick(stamps))
    await asyncio.sleep(0.3)
    await page.send(json.dumps({"type": "serverReset"}))
    try:
        await setup
    except asyncio.CancelledError:
        pass
    cancelled_at = server.cancelled_at
    took = time.monotonic() - cancelled_at
    await asyncio.sleep(0.1)
    ticker.cancel()
    gaps = [b - a for a, b in zip(stamps, stamps[1:]) if b >= cancelled_at]
    print(json.dumps({
        "max_gap": max(gaps), "ticks": len(gaps), "took": took, "service_alive": alive(pid),
    }), flush=True)
    os._exit(0)


asyncio.run(main())
"""


@posix_only("a services.d helper that ignores SIGTERM")
class TestCancelledStartupStopsServicesOffTheLoop(unittest.TestCase):
    """The loop keeps running while a cancelled startup stops its services."""

    def test_cancelled_startup_does_not_block_the_loop_on_services_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            services = home / "services.d"
            services.mkdir(parents=True)
            helper = services / "stubborn"
            helper.write_text(STUBBORN)
            helper.chmod(0o755)
            env = source_pinned_env(KISS_HOME=str(home), HOME=tmp)
            result = subprocess.run(
                [sys.executable, "-c", CHILD, tmp, str(home)],
                env=env, capture_output=True, text=True, timeout=120,
            )
            # The restart the page asked for was called off with the start
            # (-15: its SIGTERM ended the child while the helper was stopped).
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
            self.assertTrue(lines, result.stdout + result.stderr)
            report = json.loads(lines[-1])
            # The helper ignores SIGTERM: its stop waits STOP_GRACE_SECONDS
            # (5 s), so the cancelled startup takes that long to unwind...
            self.assertGreater(report["took"], 4.0, report)
            # ...but off the loop: the ticker goes on through the grace (an
            # inline stop froze it for all of it), whatever one pause of the
            # scheduler on a busy machine costs.
            self.assertGreater(report["ticks"], 10, report)
            self.assertLess(report["max_gap"], report["took"] / 2, report)
            # And the helper is gone once the startup has unwound.
            self.assertFalse(report["service_alive"], report)


RESULT = "task-result"
"""The file a task writes into the server's work dir as it ends."""


class _GuestServer(RemoteAccessServer):
    """A server with guests' services: each stop of them notes whether the task's result is there.

    They are stopped once nothing works for a user any more: a guest's
    store is sealed there, and what a task writes into it later is lost.
    The guests are simulated (these two hooks are what a server that has
    guests overrides); the task's thread, its stop and its write are real.
    """

    def _start_guest_services(self) -> None:
        self.result_at_guest_stop: list[bool] = []

    def _stop_guest_services(self) -> None:
        self.result_at_guest_stop.append(Path(self.work_dir, RESULT).exists())


class _FlagClaimFailingServer(_GuestServer):
    """A server whose reset-flag claim, the last step of setup, raises.

    The claim runs after every background loop is armed.  No filesystem
    state makes it raise on Python 3.14, whose ``Path.is_file`` returns
    False instead of re-raising ``EACCES``, so the failure is injected here.

    The setup waits, once it has told its address, until ``go_on`` is set.
    Left alone it may get from the bind to the claim in one step of the
    loop: ``await asyncio.to_thread(...)`` does not yield when the thread's
    job is done before its future is wrapped, as on a busy machine.  A
    command taken "while the setup goes on" then came after the rollback.
    """

    go_on: asyncio.Event

    async def _publish_tunnel_url(self, tunnel_url: str | None) -> None:
        await super()._publish_tunnel_url(tunnel_url)
        await self.go_on.wait()

    def _maybe_schedule_server_reset_complete(self) -> None:
        raise PermissionError("reset flag unreadable")


class TestLateSetupFailureRollsBackTheLoops(unittest.IsolatedAsyncioTestCase):
    """A setup failing after its loops are armed cancels them and unsubscribes.

    It also stops the agent tasks: the listeners take commands from the
    moment the endpoint file is written, long before the setup ends, and
    a task started meanwhile used to keep running on a server that is
    done for (a failed ``start_async`` cannot be started again).
    """

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss-late-setup-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        # A registered agent task that runs until it is told to stop, then writes its result.
        self.stop = threading.Event()
        state = agent_state.AgentState(
            "late-setup-task", chat_id="late-setup-chat", tab_id="late-setup-tab",
            server_owned=True, stop_event=self.stop, is_task_active=True,
        )
        state.task_thread = self.worker = threading.Thread(target=self._work, daemon=True)
        agent_state.register(state)
        self.addCleanup(agent_state.unregister, "late-setup-task", state)
        self.addCleanup(self.worker.join, 10)
        self.addCleanup(self.stop.set)
        self.worker.start()

    def _work(self) -> None:
        """Run until told to stop, then write the result: the last write takes a while."""
        self.stop.wait()
        time.sleep(0.3)
        (self.tmp / RESULT).write_text("done")

    def _server(self, cls: type[RemoteAccessServer], port: int) -> RemoteAccessServer:
        return cls(
            host="127.0.0.1", port=port, work_dir=str(self.tmp),
            url_file=self.tmp / "remote-url.json",
            local_endpoint_file=self.tmp / "sorcar-local.json",
        )

    async def test_start_that_never_listened_leaves_the_tasks_alone(self) -> None:
        # The task registry is the process's: a server whose port is taken
        # admitted no task, and those in it are the serving server's.
        busy = socket.socket()
        self.addCleanup(busy.close)
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        server = self._server(_GuestServer, busy.getsockname()[1])
        with self.assertRaises(SystemExit):
            await server.start_async()
        self.assertFalse(self.stop.is_set(), "a server that never listened stopped a task")
        # Its guests' services, started before the bind, are stopped all the same.
        assert isinstance(server, _GuestServer)
        self.assertEqual(server.result_at_guest_stop, [False])

    async def test_failed_startup_leaves_no_loop_or_subscriber_behind(self) -> None:
        server = self._server(_FlagClaimFailingServer, find_free_port())
        assert isinstance(server, _FlagClaimFailingServer)
        server.go_on = asyncio.Event()
        starting = asyncio.ensure_future(server.start_async())
        # The setup listens, then waits for ``go_on`` before the step that fails.
        async with asyncio.timeout(60):
            while not (server._listened or starting.done()):
                await asyncio.sleep(0)
        self.assertFalse(starting.done(), "the start ended before its listener took a command")
        self.assertIs(user_browser._daemon, server.user_browser)
        # A page's "Update when idle", taken while the setup goes on: it waits for the task.
        await server._handle_update_when_idle()
        self.assertIsNotNone(server._update_when_idle_task)
        server.go_on.set()
        with self.assertRaises(PermissionError):
            await starting
        self.assertIsNone(server._update_when_idle_task)
        self.assertTrue(self.stop.is_set(), "the failed start left an agent task running")
        self.worker.join(5)
        self.assertFalse(self.worker.is_alive())
        await asyncio.sleep(0.1)
        self.assertIsNone(server._ws_server)
        self.assertEqual(
            [
                server._watchdog_task, server._version_check_task,
                server._machines_watch_task, server._user_settings_watch_task,
                server._deferred_restart_task,
            ],
            [None] * 5,
        )
        live = sorted(
            getattr(t.get_coro(), "__qualname__", "?") for t in asyncio.all_tasks()
            if not t.done() and t is not asyncio.current_task()
        )
        self.assertEqual(live, [], "background loops survived the failed start")
        self.assertFalse(server._sea_command_subscribed, "the SEA subscriber was left behind")
        self.assertIsNone(user_browser._daemon, "the browser hand-offs were left behind")
        self.assertIsNone(browser_handoff._browser_tab_opener)
        # The guests' services went last, once, after the task's last write: stopped by
        # the setup's own rollback first, a store was sealed under a task still writing.
        self.assertEqual(server.result_at_guest_stop, [True])

    async def _cancel_in(self, held: Pause, starting: asyncio.Future[None]) -> None:
        """Cancel *starting* once its rollback is held in *held*, then let the rollback go on."""
        async with asyncio.timeout(60):
            while not held.paused.is_set():
                self.assertFalse(starting.done(), "the start ended before its rollback got there")
                await asyncio.sleep(0.01)
        starting.cancel()
        await asyncio.sleep(0.05)  # the cancellation lands while the step is held
        held.release()
        with self.assertRaises(asyncio.CancelledError):
            await starting

    async def test_a_rollback_cancelled_meanwhile_stops_the_guests_services(self) -> None:
        # P201-9: the rollback of the setup waits off the loop (first for the lock of the
        # endpoint file), and a cancellation that landed in such a wait ended it there.
        # The certificate is missing: this server fails before it listens.
        server = _GuestServer(
            host="127.0.0.1", port=0, work_dir=str(self.tmp),
            certfile=str(self.tmp / "no-cert.pem"), keyfile=str(self.tmp / "no-key.pem"),
            url_file=self.tmp / "remote-url.json",
            local_endpoint_file=self.tmp / "sorcar-local.json",
        )
        with Pause(local_endpoint.remove_endpoint_if_owned.__code__, any_call) as removing:
            await self._cancel_in(removing, asyncio.ensure_future(server.start_async()))
        self.assertFalse(server._listened)
        self.assertEqual(server.result_at_guest_stop, [False])

    async def test_a_rollback_cancelled_meanwhile_removes_the_url_file(self) -> None:
        # The same for the steps a failed start_async adds once its setup has rolled back:
        # cancelled while it stopped its children, it left the URL file of a closed listener.
        server = self._server(_FlagClaimFailingServer, find_free_port())
        assert isinstance(server, _FlagClaimFailingServer)
        server.go_on = asyncio.Event()
        url_file = self.tmp / "remote-url.json"
        with Pause(RemoteAccessServer._shutdown_children.__code__, any_call) as stopping:
            starting = asyncio.ensure_future(server.start_async())
            async with asyncio.timeout(60):
                while not url_file.exists():
                    self.assertFalse(starting.done(), "the start ended before it published")
                    await asyncio.sleep(0.01)
            server.go_on.set()
            await self._cancel_in(stopping, starting)
        self.assertFalse(url_file.exists(), "the URL file of a closed listener was left")
        self.assertEqual(server.result_at_guest_stop, [True])


if __name__ == "__main__":
    unittest.main()
