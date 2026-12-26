# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``stop_async`` must not leak a cloudflared whose start was in flight.

Concurrency audit (F3, reviewer R3 finding 6): the tunnel watchdog
starts cloudflared through ``run_in_executor(self._start_tunnel)``.
``stop_async`` cancels the watchdog *task*, but cancelling an asyncio
future never stops the executor function: ``_stop_tunnel`` then saw
``_tunnel_proc is None`` and returned, and a moment later the executor
published a fresh, live cloudflared into ``_tunnel_proc`` — after the
server had promised it was down — while the cancelled coroutine never
reached its post-await cleanup.

The test runs a real fake ``cloudflared`` (a long-lived child that
records its pid) and calls ``stop_async`` while the spawn is inside its
fail-fast window, i.e. before the process is published.  No mocks.
The window (``_SPAWN_FAILFAST_WINDOW``, 1 s in production) is widened
for the test: the fake is a Python interpreter whose start-up alone
takes seconds under load, and a stop that arrives after the window has
elapsed meets a published tunnel instead of an in-flight spawn.

A22-2 (audit 2026-11-07): the converse window.  ``stop_async`` latches
``_shutdown_initiated`` and yields while the watchdog unwinds, before
it cancels the tunnel-check task; a start that completes meanwhile
resumed ``_restart_tunnel_url`` past its await, which saw the flag and
*detached* the fresh cloudflared (drain shim, ``_tunnel_proc`` cleared)
so ``_stop_tunnel`` later found nothing to kill: the process the
docstring promises not to leak outlived the stopped server.  The
second test holds the fake at its URL line until the watchdog stand-in
is being cancelled, i.e. inside that window.

The fake exits on its own once the test's cleanup writes its ``quit``
marker: no cleanup signals a bare pid that may have been reused.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import time
import unittest
from pathlib import Path

from kiss.core.processes import pid_alive
from kiss.server import web_server
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import install_fake_cloudflared

# Seconds the spawn keeps waiting for an early exit before it publishes.
_FAILFAST_WINDOW = 10.0


def _fake_body(tmp_dir: Path, held: bool) -> str:
    """Source of a fake cloudflared that records its pid and runs until ``quit``.

    The pid is written to a temporary name and renamed, so a reader never
    sees a partly written file.  A *held* fake prints its URL line only
    once ``release`` (or ``quit``) exists; otherwise it prints no URL.
    """
    gate = (
        "while not (d / 'release').exists() and not (d / 'quit').exists():\n"
        "    time.sleep(0.02)\n"
        "sys.stderr.write('INF https://held-start.trycloudflare.com\\n')\n"
        if held else
        "sys.stderr.write('INF registering, no url yet\\n')\n"
    )
    return (
        "import os, pathlib, sys, time\n"
        f"d = pathlib.Path({str(tmp_dir)!r})\n"
        "(d / 'pid.tmp').write_text(str(os.getpid()))\n"
        "os.replace(d / 'pid.tmp', d / 'fake-cloudflared.pid')\n"
        + gate
        + "sys.stderr.flush()\n"
        "deadline = time.monotonic() + 300\n"
        "while not (d / 'quit').exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.05)\n"
    )


class TestStopAsyncInFlightTunnelStart(unittest.IsolatedAsyncioTestCase):
    """A cloudflared started around ``stop_async`` is killed, never leaked."""

    def _server_with_fake(self, held: bool) -> tuple[RemoteAccessServer, Path]:
        """Install the fake on PATH and return a server with its temp dir.

        The cleanups run in reverse: the fake is told to quit first (its
        start thread then returns), then the test's tasks are cancelled
        and awaited and a tunnel the server still owns is stopped.
        """
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_dir = Path(tmp.name)
        install_fake_cloudflared(tmp_dir, _fake_body(tmp_dir, held))
        old_path = os.environ.get("PATH", "")
        os.environ["PATH"] = f"{tmp_dir}{os.pathsep}{old_path}"
        self.addCleanup(os.environ.__setitem__, "PATH", old_path)
        old_pidfile = web_server._CLOUDFLARED_PIDFILE
        web_server._CLOUDFLARED_PIDFILE = tmp_dir / "cloudflared.pid"
        self.addCleanup(setattr, web_server, "_CLOUDFLARED_PIDFILE", old_pidfile)
        server = RemoteAccessServer(
            use_tunnel=False,
            url_file=tmp_dir / "remote-url.json",
            local_endpoint_file=tmp_dir / "sorcar-local.json",
        )
        server._agent_server.use_private_tab_registry(tmp_dir / "tabs.json")
        server._loop = asyncio.get_running_loop()
        self._tasks: list[asyncio.Task[None]] = []
        self.addAsyncCleanup(self._settle, server)
        self.addCleanup((tmp_dir / "quit").write_text, "")
        return server, tmp_dir

    async def _settle(self, server: RemoteAccessServer) -> None:
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.wait(self._tasks, timeout=30)
        if server._tunnel_proc is not None:
            await asyncio.to_thread(server._stop_tunnel)

    async def _child_pid(self, tmp_dir: Path) -> int:
        """Wait until the fake runs and return its pid."""
        pid_marker = tmp_dir / "fake-cloudflared.pid"
        deadline = time.monotonic() + 10
        while not pid_marker.exists():
            self.assertLess(time.monotonic(), deadline, "fake cloudflared never started")
            await asyncio.sleep(0.02)
        return int(pid_marker.read_text())

    async def test_no_tunnel_published_or_alive_after_stop(self) -> None:
        server, tmp_dir = self._server_with_fake(held=False)
        production_window = web_server._SPAWN_FAILFAST_WINDOW
        web_server._SPAWN_FAILFAST_WINDOW = _FAILFAST_WINDOW
        self.addCleanup(
            setattr, web_server, "_SPAWN_FAILFAST_WINDOW", production_window,
        )
        # Stand in for the watchdog tick that (re)starts the tunnel;
        # stop_async cancels this task exactly like the real watchdog.
        server._watchdog_task = asyncio.create_task(server._restart_tunnel_url())
        self._tasks.append(server._watchdog_task)
        # The fake runs: the spawn is inside its fail-fast window and
        # _tunnel_proc is still unset.
        child_pid = await self._child_pid(tmp_dir)
        self.assertIsNone(server._tunnel_proc)

        await asyncio.wait_for(server.stop_async(), 60)

        # Give the still-running start time to finish its fail-fast
        # window and reach the publish point.
        deadline = time.monotonic() + _FAILFAST_WINDOW + 5
        while pid_alive(child_pid) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        self.assertIsNone(
            server._tunnel_proc,
            "a cloudflared started before stop_async was published after it",
        )
        self.assertFalse(
            pid_alive(child_pid),
            "cloudflared spawned during shutdown must be killed, not leaked",
        )

    async def test_tunnel_published_during_stop_is_killed(self) -> None:
        server, tmp_dir = self._server_with_fake(held=True)
        # The watchdog's tunnel check, mid-start.
        restart = asyncio.create_task(server._restart_tunnel_url())
        server._tunnel_check_task = restart
        self._tasks.append(restart)
        published_in_window: list[bool] = []

        async def _watchdog_stand_in() -> None:
            try:
                await asyncio.sleep(300)
            except asyncio.CancelledError:
                # stop_async has latched the flag and awaits this
                # unwinding: the held start completes now and the check
                # task runs past its await before stop_async resumes.
                (tmp_dir / "release").write_text("")
                await asyncio.wait({restart}, timeout=30)
                published_in_window.append(
                    restart.done() and server._tunnel_proc is not None,
                )
                raise

        server._watchdog_task = asyncio.create_task(_watchdog_stand_in())
        self._tasks.append(server._watchdog_task)
        child_pid = await self._child_pid(tmp_dir)

        await asyncio.wait_for(server.stop_async(), 60)

        self.assertEqual(
            published_in_window, [True],
            "the held start did not publish its tunnel inside stop_async's window",
        )
        self.assertIsNone(restart.exception())
        self.assertIsNone(server._tunnel_proc)
        self.assertFalse(
            pid_alive(child_pid),
            "a cloudflared published during stop_async was detached instead of stopped",
        )


if __name__ == "__main__":
    unittest.main()
