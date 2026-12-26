# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Restarting the cloudflared tunnel must never restart the WSS server.

When :mod:`kiss.server.web_server` restarts the ``cloudflared``
tunnel — whether because the tunnel subprocess died, because the
Cloudflare edge deregistered it (``readyConnections == 0``), or because
:meth:`RemoteAccessServer._restart_tunnel_url` is invoked directly — it
must only respawn ``cloudflared``.  The long-lived HTTPS/WSS listener
(``_ws_server``) that every chat client is connected
to MUST stay up: tearing it down would drop every in-flight chat
session and force every client to reconnect for a problem that lives
entirely on the public-tunnel side.

These are real integration tests: the daemon starts as it does in use,
in a signed-in KISS home with a remote password, and runs a stand-in
``cloudflared`` (:func:`kiss.tests.conftest.install_fake_cloudflared`)
that announces a quick-tunnel URL numbered by its start and serves its
``--metrics`` ``/ready`` endpoint, always with zero ready connections
(what the edge's deregistration looks like).  Each tunnel-restart path
is driven, and the same server object is asserted to still be serving
afterwards.
"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

import pytest

from kiss.core.user_config import save_config
from kiss.server.web_server import (
    _TUNNEL_STARTUP_GRACE,
    _TUNNEL_UNHEALTHY_LIMIT_QUICK,
    RemoteAccessServer,
)
from kiss.tests.conftest import install_fake_cloudflared
from kiss.tests.server._ntfy_emulator import unroutable_base_url
from kiss.tests.server.conftest import find_free_port, sign_in

DEREGISTERED_TUNNEL = """\
import http.server, json, sys
from pathlib import Path
starts = Path(sys.argv[0]).with_name("cloudflared.starts")
n = int(starts.read_text()) + 1 if starts.exists() else 1
starts.write_text(str(n))
host, port = sys.argv[sys.argv.index("--metrics") + 1].rsplit(":", 1)

class Ready(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"status": 503, "readyConnections": 0}).encode()
        self.send_response(503)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

metrics = http.server.ThreadingHTTPServer((host, int(port)), Ready)
sys.stderr.write(f"https://fake-{n}.trycloudflare.com\\n")
sys.stderr.flush()
metrics.serve_forever()
"""
"""A ``cloudflared`` whose quick tunnel ``https://fake-<n>.trycloudflare.com`` (its *n*-th
start) is up at once, and whose ``/ready`` reports zero ready connections, as real
``cloudflared`` does: HTTP 503 with a JSON body."""


class TestTunnelRestartKeepsServer(IsolatedAsyncioTestCase):
    """Every tunnel-restart code path must leave ``_ws_server`` serving."""

    @pytest.fixture(autouse=True)
    def _fixtures(
        self, kiss_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A signed-in KISS home with a remote password; the stand-in ``cloudflared`` on PATH."""
        for name in ("KISS_TUNNEL_PROVIDER", "CLOUDFLARE_TUNNEL_TOKEN", "CLOUDFLARE_TUNNEL_URL"):
            monkeypatch.delenv(name, raising=False)
        sign_in(kiss_home)
        save_config({"remote_password": "test-pw"})
        self.bin_dir = tmp_path / "bin"
        self.bin_dir.mkdir()
        install_fake_cloudflared(self.bin_dir, DEREGISTERED_TUNNEL)
        monkeypatch.setenv("PATH", f"{self.bin_dir}{os.pathsep}{os.environ['PATH']}")
        self.tmp_path = tmp_path

    async def asyncSetUp(self) -> None:
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=find_free_port(),
            work_dir=str(self.tmp_path),
            use_tunnel=True,
            url_file=self.tmp_path / "remote-url.json",
            local_endpoint_file=self.tmp_path / "sorcar-local.json",
            ntfy_base_url=unroutable_base_url(),
            scheduler=False,
        )
        await self.server.start_async()
        self.addAsyncCleanup(self.server.stop_async)
        # The test drives each tunnel check itself: no watchdog tick between.
        for task in (self.server._watchdog_task, self.server._version_check_task):
            if task is not None:
                task.cancel()
        self.assertEqual(self._started(), 1)
        self.assertEqual(self.server._active_url, "https://fake-1.trycloudflare.com")
        self._ws_server = self.server._ws_server
        self.assertIsNotNone(self._ws_server)
        self.assertTrue(self._ws_server.is_serving())

    def _started(self) -> int:
        """How many times the stand-in ``cloudflared`` has been started."""
        starts = self.bin_dir / "cloudflared.starts"
        return int(starts.read_text()) if starts.exists() else 0

    def _assert_restarted_and_server_alive(self) -> None:
        """A second ``cloudflared`` publishes its URL; the WSS server object is unchanged."""
        self.assertEqual(self._started(), 2)
        self.assertEqual(self.server._active_url, "https://fake-2.trycloudflare.com")
        self.assertIs(self.server._ws_server, self._ws_server)
        self.assertTrue(self._ws_server.is_serving())

    async def test_direct_restart_tunnel_url_keeps_server(self) -> None:
        """``_restart_tunnel_url`` respawns the tunnel, not the server.

        It starts a tunnel where none runs: its callers end the one
        before, as this does.
        """
        await asyncio.to_thread(self.server._terminate_tunnel_proc, True)
        await self.server._restart_tunnel_url()
        self._assert_restarted_and_server_alive()

    async def test_dead_tunnel_process_restart_keeps_server(self) -> None:
        """A dead cloudflared subprocess triggers a tunnel-only restart."""
        dead = self.server._tunnel_proc
        assert dead is not None
        dead.kill()
        dead.wait(timeout=30)

        await self.server._check_and_restart_tunnel()

        self.assertIsNot(self.server._tunnel_proc, dead)
        self._assert_restarted_and_server_alive()

    async def test_deregistered_force_restart_keeps_server(self) -> None:
        """A confirmed ``readyConnections == 0`` force-restart spares the server."""
        first = self.server._tunnel_proc
        assert first is not None
        # Past the start-up grace, in which zero ready connections is expected.
        self.server._tunnel_started_at = time.monotonic() - _TUNNEL_STARTUP_GRACE - 1
        for _ in range(_TUNNEL_UNHEALTHY_LIMIT_QUICK):
            await self.server._check_and_restart_tunnel()

        self.assertIsNotNone(first.poll())
        self.assertEqual(self.server._tunnel_force_restart_count, 1)
        self._assert_restarted_and_server_alive()
