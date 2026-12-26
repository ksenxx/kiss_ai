# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: a healthy cloudflared must survive install-triggered restarts.

``./install.sh`` restarts the kiss-web daemon (fingerprint change).
Two timing-dependent bugs rotated the public tunnel URL on such
restarts even though the running cloudflared was perfectly recoverable:

1. **Late detach.**  ``_detach_tunnel`` (which spawns the stderr drain
   shim keeping the detached cloudflared alive) ran only at the END of
   the shutdown path.  The installer escalates its SIGTERM to SIGKILL
   after only a few seconds; when kiss-web's cleanup (agent-task
   joins, MCP disconnects, a wedged event loop) outlived that grace,
   the shim was never spawned, cloudflared died of SIGPIPE on its next
   stderr write, and the next kiss-web logged "cloudflared pidfile
   points to dead pid" and minted a fresh URL.  The fix detaches the
   tunnel FIRST, before any slow cleanup.

2. **Shutdown-window tunnel spawn.**  A watchdog tick landing after
   the early detach but before the loop unwound saw "no tunnel" and
   would spawn a fresh cloudflared mid-shutdown — orphaning it or
   rotating the URL.  The fix makes ``_check_and_restart_tunnel`` and
   ``_restart_tunnel_url`` no-ops once ``_shutdown_initiated`` is set.

These tests use real subprocesses, real signals, real pipes, and a
real (deliberately wedged) asyncio event loop.  No mocks.
"""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from functools import partial
from pathlib import Path

from kiss.core.user_config import save_config
from kiss.server import web_server as ws
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import (
    install_fake_cloudflared,
    posix_only,
    serve_http,
    source_pinned_env,
    wait_for,
)
from kiss.tests.server import test_cloudflared_survives_shutdown as survives_shutdown

# Driver process: stands in for a kiss-web daemon whose event loop is
# wedged (a callback blocking the loop thread — the exact scenario the
# 30s ``_SHUTDOWN_EXIT_FAILSAFE`` exists for).  It wires a noisy
# stderr=PIPE child into ``_tunnel_proc`` (standing in for cloudflared,
# which logs to stderr continuously), installs the REAL signal
# handlers, and waits.  On SIGTERM the real ``_shutdown_on_sigterm``
# thread runs; the test then SIGKILLs the driver shortly after —
# exactly like the installer's SIGTERM->SIGKILL escalation —
# and asserts the child survived.  Without the early detach the drain
# shim is not spawned within that window (the failsafe would only
# reach ``_detach_tunnel`` after 30s), the SIGKILL closes the pipe's
# only read end, and the child dies of EPIPE on its next stderr write.
# The child appends one byte to the heartbeat file (argv[1]) after every
# stderr write that went through and exits once the stop file (argv[2])
# exists: the test watches it make progress and ends it without a signal.
_DRIVER = r"""
import asyncio, subprocess, sys, threading, time

from kiss.server.web_server import RemoteAccessServer

server = RemoteAccessServer(use_tunnel=False)

child = subprocess.Popen(
    [
        sys.executable, "-u", "-c",
        "import os, sys, time\n"
        "beat, stop = sys.argv[1:3]\n"
        "while not os.path.exists(stop):\n"
        "    sys.stderr.write('x' * 200 + '\\n')\n"
        "    sys.stderr.flush()\n"
        "    with open(beat, 'a') as f:\n"
        "        f.write('.')\n"
        "    time.sleep(0.005)\n",
        *sys.argv[1:3],
    ],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.PIPE,
    text=True,
    start_new_session=True,
)

server._tunnel_proc = child
server._tunnel_metrics_port = 19999
server._tunnel_started_at = time.monotonic()
server._active_url = "https://example.trycloudflare.com"

# A real event loop, wedged by a blocking callback: loop.is_running()
# is True (so the SIGTERM handler takes the _shutdown_on_sigterm
# thread path), but call_soon_threadsafe callbacks never run.
loop = asyncio.new_event_loop()
server._loop = loop
loop.call_soon(time.sleep, 600)
threading.Thread(target=loop.run_forever, daemon=True).start()
for _ in range(200):
    if loop.is_running():
        break
    time.sleep(0.01)

server._install_signal_handlers()
print("READY", flush=True)
# Short turns, as the daemon's main thread wakes for its 2 s polls: Python
# runs a signal handler only when the main thread next executes bytecode,
# and a SIGTERM that lands between the interpreter's last signal check and
# the sleep's system call does not interrupt that sleep.  One long sleep
# then never ran the handler (1 of 2 and 1 of 96 drivers on an idle
# machine, 2026-11-10), and the test blamed the missing shim on the product.
while True:
    time.sleep(0.05)
"""


def _beats(heartbeat: Path) -> int:
    """Return how many stderr writes the driver's child has completed."""
    try:
        return heartbeat.stat().st_size
    except FileNotFoundError:
        return 0


def _beating_past(heartbeat: Path, seen: int) -> bool:
    """Return whether the child completed more than *seen* stderr writes."""
    return _beats(heartbeat) > seen


class TestEarlyDetachOnSigterm(unittest.TestCase):
    """cloudflared survives SIGTERM->SIGKILL even with a wedged loop."""

    @posix_only("SIGTERM handler, start_new_session and SIGPIPE detach shim")
    def test_child_survives_sigterm_then_sigkill(self) -> None:
        """The drain shim must exist BEFORE slow cleanup, not after."""
        with tempfile.TemporaryDirectory() as tmp:
            heartbeat = Path(tmp) / "child.beat"
            stop = Path(tmp) / "child.stop"
            driver_path = Path(tmp) / "driver.py"
            driver_path.write_text(_DRIVER)

            proc = subprocess.Popen(
                [sys.executable, str(driver_path), str(heartbeat), str(stop)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                start_new_session=True,
                env=source_pinned_env(),
            )
            try:
                self.assertTrue(
                    survives_shutdown.TestCloudflaredSurvivesKissWebShutdown._wait_for_line(
                        proc, "READY", timeout=30.0,
                    ),
                    "driver never reached READY",
                )
                self.assertTrue(wait_for(partial(_beating_past, heartbeat, 0), 10.0))

                # The installer's escalation, compressed: SIGTERM, a
                # short grace (far below the 30s loop-unwind failsafe,
                # with room for the shim's fork under a full-suite
                # load), then SIGKILL.
                proc.send_signal(signal.SIGTERM)
                time.sleep(5.0)
                proc.kill()
                proc.wait(timeout=10.0)

                # The child writes stderr every 5ms; without the drain
                # shim its next pipe write fails with EPIPE and it beats
                # at most once more.  A hundred more writes prove it lives.
                seen = _beats(heartbeat)
                self.assertTrue(
                    wait_for(partial(_beating_past, heartbeat, seen + 100), 30.0),
                    "cloudflared stand-in died after SIGTERM->SIGKILL: "
                    "the tunnel was NOT detached before slow cleanup",
                )
            finally:
                stop.touch()
                proc.kill()
                proc.wait(timeout=10.0)
                proc.stdout.close()  # type: ignore[union-attr]


class TestNoTunnelSpawnDuringShutdown(unittest.TestCase):
    """Once shutdown starts, the watchdog must never (re)start a tunnel."""

    def setUp(self) -> None:
        self._tmp = self.enterContext(tempfile.TemporaryDirectory())
        # A remote password is what normally authorizes tunnel spawns
        # (the shared config.json is put back by ``_isolated_shared_config``).
        save_config({"remote_password": "secret"})
        # Point PATH at an empty dir so that even a regression cannot
        # spawn a real cloudflared on the machine running the tests.
        self.addCleanup(os.environ.__setitem__, "PATH", os.environ.get("PATH", ""))
        os.environ["PATH"] = self._tmp

    def _make_server(self) -> RemoteAccessServer:
        server = RemoteAccessServer(use_tunnel=True)
        server._shutdown_initiated = True
        server._url_file = Path(self._tmp) / "remote-url.json"
        return server

    def test_check_and_restart_tunnel_noop_during_shutdown(self) -> None:
        """The watchdog tick is a no-op once shutdown has started.

        Its tracked tunnel process has exited: any tick that gets past
        the shutdown guard at its top reaps it and clears the record.
        """
        server = self._make_server()
        dead = subprocess.Popen([sys.executable, "-c", "pass"], text=True)
        dead.wait(timeout=30)
        server._tunnel_proc = dead

        async def run() -> None:
            server._loop = asyncio.get_running_loop()
            await server._check_and_restart_tunnel()

        asyncio.run(run())
        self.assertIs(server._tunnel_proc, dead, "the tick ran during shutdown")
        self.assertFalse(
            server._url_file.exists(),
            "watchdog tick during shutdown attempted a tunnel restart "
            "(URL file was rewritten)",
        )

    def test_restart_tunnel_url_noop_during_shutdown(self) -> None:
        """The tunnel (re)starter itself refuses to run during shutdown."""
        server = self._make_server()

        async def run() -> None:
            server._loop = asyncio.get_running_loop()
            await server._restart_tunnel_url()

        asyncio.run(run())
        self.assertIsNone(server._tunnel_proc)
        self.assertFalse(
            server._url_file.exists(),
            "tunnel restart during shutdown rewrote the URL file",
        )


class TestAdoptionPreservesUrlAcrossRestart(unittest.TestCase):
    """The full pidfile round-trip preserves one URL across two 'daemons'."""

    def test_url_identical_across_two_adoptions(self) -> None:
        """Two successive adoptions of one healthy cloudflared agree."""

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 (http.server API)
                if self.path.startswith("/ready"):
                    body = json.dumps({"readyConnections": 2})
                elif self.path.startswith("/quicktunnel"):
                    body = json.dumps(
                        {"hostname": "stable.trycloudflare.com"},
                    )
                else:
                    body = ""
                data = body.encode()
                self.send_response(200 if body else 404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: object) -> None:
                pass

        port = serve_http(self, Handler)
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(setattr, ws, "_CLOUDFLARED_PIDFILE", ws._CLOUDFLARED_PIDFILE)
        ws._CLOUDFLARED_PIDFILE = tmp / "cloudflared.pid"
        # The adoption path verifies the recorded pid's identity by
        # executable name, so the stand-in is the interpreter installed
        # under the name ``cloudflared`` (a symlink would do on POSIX,
        # but Windows reports its *target* as the process image).  It
        # leaves a file once it runs: a healthy cloudflared is one that
        # is up, and Windows keeps the DLL of a process killed while it
        # was still being loaded in use for a moment after the process
        # has ended, so the folder could not be removed.
        up = tmp / "up"
        fake = install_fake_cloudflared(
            tmp, f"import time\nopen({str(up)!r}, 'w').close()\ntime.sleep(60)\n",
        )
        proc = self.enterContext(
            subprocess.Popen([str(fake)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        )
        self.addCleanup(proc.kill)  # before the context's exit waits for it
        self.assertTrue(wait_for(up.exists, 30.0), "the stand-in cloudflared did not start")
        ws._save_cloudflared_pidfile(proc.pid, port, None)

        first = ws._try_adopt_existing_cloudflared()
        self.assertIsNotNone(first)
        pid1, port1, url1 = first  # type: ignore[misc]
        # Mirror what _setup_server does after a successful adoption.
        ws._save_cloudflared_pidfile(pid1, port1, url1)

        second = ws._try_adopt_existing_cloudflared()
        self.assertEqual(
            second, first,
            "a second kiss-web adoption changed the public URL",
        )
        self.assertEqual(url1, "https://stable.trycloudflare.com")
        self.assertIsNone(proc.poll())


if __name__ == "__main__":
    unittest.main()
