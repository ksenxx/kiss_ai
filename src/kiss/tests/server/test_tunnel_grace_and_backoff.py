# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for the tunnel watchdog startup-grace period and restart backoff.

Two failure modes burned through trycloudflare.com quick-tunnels and
triggered HTTP 429 rate-limits:

1.  The watchdog killed healthy-but-slow-to-register tunnels because
    ``readyConnections=0`` during the registration window counted as
    "unhealthy".  After three ticks (90 s) the tunnel was force-restarted
    even though it would have registered shortly.
2.  When ``cloudflared`` exited with a 429, the watchdog immediately
    spawned a replacement, which also got 429, in a tight loop.

These tests verify the fixes:

*  A startup grace period (:data:`_TUNNEL_STARTUP_GRACE`) suppresses
   metrics-based unhealthy counting for the first N seconds after a
   tunnel process starts.
*  Failed restarts schedule an exponential backoff
   (:data:`_TUNNEL_BACKOFF_INITIAL` doubling up to
   :data:`_TUNNEL_BACKOFF_MAX`) so the watchdog stops hammering
   Cloudflare when rate-limited.

Every test runs with a fake ``cloudflared`` first on ``PATH`` (so a
regression can never start the real one) and its server's URL file in
the test's own folder; the session's ``config.json`` the tests write is
put back by the autouse ``_isolated_shared_config`` fixture.
"""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, ClassVar

import pytest

from kiss.core.user_config import save_config
from kiss.server.web_server import (
    _TUNNEL_BACKOFF_INITIAL,
    _TUNNEL_BACKOFF_MAX,
    _TUNNEL_STARTUP_GRACE,
    RemoteAccessServer,
    _tunnel_backoff_delay,
)
from kiss.tests.conftest import install_fake_cloudflared, posix_only, serve_http


class _ZeroReady(http.server.BaseHTTPRequestHandler):
    """cloudflared's metrics endpoint with no connection ready: ``/ready`` answers 503.

    Each test serves a subclass whose ``asked`` lists the paths requested.
    """

    asked: ClassVar[list[str]]

    def do_GET(self) -> None:  # noqa: N802
        self.asked.append(self.path)
        payload = json.dumps({"status": 503, "readyConnections": 0}).encode()
        self.send_response(503)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        pass


# The marker of test_audit1020_c12_watchdog_tunnel.py, whose fake is a shell script.
_FAKE_CLOUDFLARED_IS_A_SHELL_SCRIPT = posix_only(
    "the fake cloudflared on PATH is a /bin/sh script"
)


def _fake_cloudflared(
    test: unittest.TestCase, stderr_lines: list[str], exit_code: int = 0,
    sleep_after: float = 0.0,
) -> Path:
    """Put a fake ``cloudflared`` first on ``PATH`` for the rest of *test*.

    The fake creates ``launched`` in its folder, writes *stderr_lines* to
    stderr (one per line), sleeps *sleep_after* seconds and exits with
    *exit_code*.  Returns the folder, which *test* owns.
    """
    folder = Path(test.enterContext(tempfile.TemporaryDirectory()))
    body = f"import sys, time\nopen({json.dumps(str(folder / 'launched'))}, 'w').close()\n"
    for line in stderr_lines:
        body += f"sys.stderr.write({json.dumps(line)} + '\\n')\n"
    body += f"sys.stderr.flush()\ntime.sleep({sleep_after})\nsys.exit({exit_code})\n"
    install_fake_cloudflared(folder, body)
    test.addCleanup(os.environ.__setitem__, "PATH", os.environ.get("PATH", ""))
    os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ.get('PATH', '')}"
    return folder


def _server(folder: Path, **kwargs: Any) -> RemoteAccessServer:
    """A server without its own tunnel whose URL file is in *folder*."""
    return RemoteAccessServer(use_tunnel=False, url_file=folder / "remote-url.json", **kwargs)


class TestBackoffDelaySchedule(unittest.TestCase):
    """The pure ``_tunnel_backoff_delay`` helper grows exponentially."""

    def test_zero_failures_returns_zero(self) -> None:
        """With no recorded failures the watchdog can retry immediately."""
        self.assertEqual(_tunnel_backoff_delay(0), 0)

    def test_first_failure_uses_initial_delay(self) -> None:
        """After a single failure the delay equals the initial constant."""
        self.assertEqual(_tunnel_backoff_delay(1), _TUNNEL_BACKOFF_INITIAL)

    def test_doubles_on_each_failure(self) -> None:
        """Each subsequent failure doubles the delay."""
        self.assertEqual(
            _tunnel_backoff_delay(2), _TUNNEL_BACKOFF_INITIAL * 2,
        )
        self.assertEqual(
            _tunnel_backoff_delay(3), _TUNNEL_BACKOFF_INITIAL * 4,
        )
        self.assertEqual(
            _tunnel_backoff_delay(4), _TUNNEL_BACKOFF_INITIAL * 8,
        )

    def test_caps_at_max(self) -> None:
        """The delay never exceeds the max-backoff constant."""
        self.assertEqual(
            _tunnel_backoff_delay(20), _TUNNEL_BACKOFF_MAX,
        )


@pytest.mark.usefixtures("signed_in")
class TestStartupGracePeriod(unittest.IsolatedAsyncioTestCase):
    """During the startup grace window, the metrics probe must not run.

    The watchdog probes ``cloudflared``'s ``/ready`` endpoint to detect
    edge deregistration (``readyConnections=0``).  During the first few
    seconds after the subprocess starts, the tunnel is still registering
    and that probe legitimately reports zero ready connections.  The
    watchdog must not treat that as a failure.  The endpoint here is a
    real one that reports zero ready connections and counts its requests.
    """

    async def asyncSetUp(self) -> None:
        self.folder = _fake_cloudflared(self, [], exit_code=1)
        # A live tunnel implies a configured password: the watchdog
        # TERMINATES a tracked tunnel when remote_password is empty,
        # which would short-circuit the grace/tick logic under test.
        save_config({"remote_password": "test-secret-tunnel"})

        class _Metrics(_ZeroReady):
            asked: ClassVar[list[str]] = []

        self.metrics = _Metrics
        # The tracked tunnel lives until the test closes its stdin.
        proc = self.enterContext(subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.read()"],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            text=True,
        ))
        self.addCleanup(proc.kill)  # before the context's exit waits for it
        self.server = _server(self.folder)
        self.addCleanup(self.server._stop_tunnel)
        self.server._loop = asyncio.get_running_loop()  # it runs the probe
        self.server._tunnel_proc = proc
        self.server._tunnel_metrics_port = serve_http(self, self.metrics)

    async def test_grace_period_skips_metrics_check(self) -> None:
        """Within the grace window the endpoint is not asked and no tick counts."""
        self.server._tunnel_started_at = time.monotonic()
        await self.server._check_and_restart_tunnel()
        self.assertEqual(self.metrics.asked.count("/ready"), 0)
        self.assertEqual(self.server._tunnel_unhealthy_ticks, 0)

    async def test_after_grace_period_metrics_check_runs(self) -> None:
        """Outside the grace window the zero-ready reply counts one unhealthy tick."""
        self.server._tunnel_started_at = (
            time.monotonic() - _TUNNEL_STARTUP_GRACE - 1
        )
        await self.server._check_and_restart_tunnel()
        self.assertEqual(self.metrics.asked.count("/ready"), 1)
        self.assertEqual(self.server._tunnel_unhealthy_ticks, 1)
        self.assertFalse((self.folder / "launched").exists())


@pytest.mark.usefixtures("signed_in")
class TestRestartBackoff(unittest.IsolatedAsyncioTestCase):
    """Failed restarts must schedule exponentially-growing retry delays.

    When the local ``cloudflared`` subprocess dies and the replacement
    immediately fails to start (e.g. trycloudflare.com returned 429),
    the watchdog must stop retrying for an exponentially-growing window
    so the IP is not banned indefinitely.
    """

    def setUp(self) -> None:
        self.folder = _fake_cloudflared(self, ["ERR connect: 429"], exit_code=1)
        save_config({"remote_password": "test-secret-tunnel"})
        # Waited for here, not on the running event loop of a test.
        self.dead = subprocess.Popen([sys.executable, "-c", "raise SystemExit(1)"], text=True)
        try:
            self.dead.wait(timeout=30)
        finally:
            self.dead.kill()  # a no-op once it exited
            self.dead.wait(timeout=10)

    def _make_server_with_dead_proc(self) -> RemoteAccessServer:
        """Build a server whose tunnel subprocess has already exited."""
        srv = _server(self.folder)
        self.addCleanup(srv._stop_tunnel)
        srv._tunnel_proc = self.dead
        srv._tunnel_metrics_port = 1
        srv._tunnel_started_at = time.monotonic() - 600
        return srv

    @pytest.mark.slow
    async def test_failed_restart_sets_backoff_window(self) -> None:
        """When _start_tunnel returns None, _tunnel_next_retry is set."""
        srv = self._make_server_with_dead_proc()
        before = time.monotonic()
        await srv._check_and_restart_tunnel()
        self.assertTrue((self.folder / "launched").exists())
        self.assertEqual(srv._tunnel_failure_count, 1)
        self.assertGreaterEqual(
            srv._tunnel_next_retry, before + _TUNNEL_BACKOFF_INITIAL - 0.5,
        )

    @pytest.mark.slow
    async def test_consecutive_failures_grow_backoff(self) -> None:
        """Repeated failures double the delay each time."""
        srv = self._make_server_with_dead_proc()
        srv._tunnel_failure_count = 2
        srv._tunnel_next_retry = 0.0
        before = time.monotonic()
        await srv._check_and_restart_tunnel()
        self.assertEqual(srv._tunnel_failure_count, 3)
        self.assertGreaterEqual(
            srv._tunnel_next_retry,
            before + _TUNNEL_BACKOFF_INITIAL * 4 - 0.5,
        )

    async def test_in_backoff_window_skips_restart(self) -> None:
        """While inside the backoff window, no cloudflared is launched."""
        srv = _server(self.folder)
        self.addCleanup(srv._stop_tunnel)
        srv._tunnel_failure_count = 1
        retry_at = time.monotonic() + 600
        srv._tunnel_next_retry = retry_at
        await srv._check_and_restart_tunnel()
        self.assertFalse((self.folder / "launched").exists())
        self.assertEqual(srv._tunnel_failure_count, 1)
        self.assertEqual(srv._tunnel_next_retry, retry_at)
        self.assertIsNone(srv._tunnel_proc)


@pytest.mark.usefixtures("signed_in")
class TestSuccessfulRestartResetsBackoff(unittest.IsolatedAsyncioTestCase):
    """A successful restart must reset the failure counter."""

    async def test_success_resets_failure_count(self) -> None:
        """After a successful tunnel start, failure count returns to 0."""
        folder = _fake_cloudflared(
            self,
            [
                "INF Starting tunnel",
                "https://test-success.trycloudflare.com",
            ],
            sleep_after=10,
        )
        save_config({"remote_password": "test-secret-tunnel"})
        srv = _server(folder)
        self.addCleanup(srv._stop_tunnel)
        srv._tunnel_failure_count = 3
        srv._local_url = "http://localhost:8787"
        await srv._check_and_restart_tunnel()
        self.assertEqual(srv._tunnel_failure_count, 0)
        self.assertEqual(srv._tunnel_next_retry, 0.0)
        self.assertEqual(
            srv._active_url, "https://test-success.trycloudflare.com",
        )


class TestStartedAtSetByStartHelpers(unittest.TestCase):
    """``_start_quick_tunnel`` and ``_start_named_tunnel`` must record start time."""

    def test_quick_tunnel_records_start_time(self) -> None:
        """_start_quick_tunnel sets _tunnel_started_at to a recent time."""
        folder = _fake_cloudflared(
            self, ["https://recorded-start.trycloudflare.com"], sleep_after=10,
        )
        srv = _server(folder)
        self.addCleanup(srv._stop_tunnel)
        before = time.monotonic()
        url = srv._start_quick_tunnel()
        after = time.monotonic()
        self.assertEqual(url, "https://recorded-start.trycloudflare.com")
        assert srv._tunnel_started_at is not None
        self.assertGreaterEqual(srv._tunnel_started_at, before)
        self.assertLessEqual(srv._tunnel_started_at, after)

    def test_named_tunnel_records_start_time(self) -> None:
        """_start_named_tunnel sets _tunnel_started_at to a recent time."""
        folder = _fake_cloudflared(
            self,
            [
                "INF Starting tunnel",
                "INF Registered tunnel connection connIndex=0",
            ],
            sleep_after=10,
        )
        srv = _server(folder, tunnel_token="dummy", tunnel_url="https://named.example.com")
        self.addCleanup(srv._stop_tunnel)
        before = time.monotonic()
        url = srv._start_named_tunnel()
        after = time.monotonic()
        self.assertEqual(url, "https://named.example.com")
        assert srv._tunnel_started_at is not None
        self.assertGreaterEqual(srv._tunnel_started_at, before)
        self.assertLessEqual(srv._tunnel_started_at, after)


if __name__ == "__main__":
    unittest.main()
