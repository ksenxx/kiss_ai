# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-20, finding C2-01: a slow tunnel restart must not starve the watchdog tick.

The watchdog used to await :meth:`RemoteAccessServer._check_and_restart_tunnel`
inline, first thing in its tick, ahead of the client pings that end
it.  A restart spawns ``cloudflared`` and waits up to 30 s for its URL,
so one slow restart pushed the next ``heartbeat`` frame past the 45 s
after which every idle page drops its socket and reconnects, each
reconnect a full ``ready``, while the daemon was already busy.  The
restart is now a single-flight background task of the tick.

A real TLS daemon with one browser peer; the tunnel subprocess has died
and the ``cloudflared`` on PATH is a fake that never names a URL and
exits only once the test releases it, so the restart is surely in
flight while the heartbeats are awaited.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import pytest

import kiss.server.web_server as ws
from kiss.tests.server.test_f9_web_server_audit import _LoopbackServerCase
from kiss.tests.server.test_tunnel_grace_and_backoff import (
    _FAKE_CLOUDFLARED_IS_A_SHELL_SCRIPT,
)

_GATED_CLOUDFLARED = """#!/bin/sh
touch {entered}
i=0
while [ ! -f {release} ] && [ $i -lt 600 ]; do sleep 0.05; i=$((i+1)); done
exit 1
"""
"""A ``cloudflared`` that fails, but only once released (or after 30 s)."""


@_FAKE_CLOUDFLARED_IS_A_SHELL_SCRIPT
@pytest.mark.usefixtures("signed_in")
class TestHungTunnelRestartKeepsTheHeartbeat(_LoopbackServerCase):
    """Pings go out on every tick while a tunnel restart is in flight."""

    password = "watchdog-pw"

    async def asyncSetUp(self) -> None:
        # Cleanups run last-in first-out: these, registered before the base
        # class registers its server stop, run after it.
        fake_dir = tempfile.TemporaryDirectory(prefix="kiss-fake-cloudflared-")
        self.addCleanup(fake_dir.cleanup)
        self.entered = Path(fake_dir.name) / "entered"
        self.release = Path(fake_dir.name) / "release"
        fake = Path(fake_dir.name) / "cloudflared"
        fake.write_text(_GATED_CLOUDFLARED.format(
            entered=shlex.quote(str(self.entered)), release=shlex.quote(str(self.release)),
        ))
        fake.chmod(0o755)
        self.addCleanup(os.environ.__setitem__, "PATH", os.environ.get("PATH", ""))
        os.environ["PATH"] = f"{fake_dir.name}{os.pathsep}{os.environ.get('PATH', '')}"
        self.addCleanup(setattr, ws, "TUNNEL_CHECK_INTERVAL", ws.TUNNEL_CHECK_INTERVAL)
        ws.TUNNEL_CHECK_INTERVAL = 0.5
        await super().asyncSetUp()
        self.addCleanup(self.release.touch)  # first of all: the fake exits

    async def _tunnel_has_died(self) -> None:
        """Put the server in tunnel mode with a tunnel subprocess that has exited."""
        proc = subprocess.Popen(["sh", "-c", "exit 1"], stdout=subprocess.DEVNULL, text=True)
        try:
            await asyncio.to_thread(proc.wait, 30)
        except subprocess.TimeoutExpired:
            proc.kill()
            await asyncio.to_thread(proc.wait)
            raise
        self.server.use_tunnel = True
        self.server._tunnel_proc = proc
        self.server._tunnel_metrics_port = 1
        self.server._tunnel_started_at = time.monotonic() - 600

    async def test_heartbeat_arrives_while_the_restart_runs(self) -> None:
        client, _endpoint = await self._connect()
        await self._tunnel_has_died()
        self.server._watchdog_task = asyncio.create_task(self.server._watchdog())
        # The first tick (0.5 s) starts the restart, which now waits for
        # the gated fake...
        deadline = time.monotonic() + 30
        while not self.entered.exists():
            self.assertLess(time.monotonic(), deadline, "the restart never ran cloudflared")
            await asyncio.sleep(0.02)
        task = self.server._tunnel_check_task
        assert task is not None
        # ...and the pings go on meanwhile: at most one of these two was
        # sent before the restart began, and the fake cannot exit yet.
        for _ in range(2):
            self.assertEqual(await self._recv(client), {"type": "heartbeat"})
        # The restart is in flight, on its own task; a tick meanwhile does
        # not start a second one.  Released, it records the fake's failure.
        self.assertFalse(task.done())
        self.assertIs(self.server._tunnel_check_task, task)
        self.release.touch()
        await asyncio.wait_for(task, 60)
        self.assertEqual(self.server._tunnel_failure_count, 1)
        self.assertGreater(self.server._tunnel_next_retry, time.monotonic())
        # ``stop_async`` cancels the restart task along with the watchdog.
        await self.server.stop_async()
        self.stopped = True
        self.assertIsNone(self.server._tunnel_check_task)
        self.assertIsNone(self.server._watchdog_task)


if __name__ == "__main__":
    unittest.main()
