# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests for cloudflared adoption decline handling.

Two real bugs in ``_try_adopt_existing_cloudflared``:

1. A cloudflared whose adoption is declined (unreachable metrics or no
   discoverable URL) was left running forever — an orphan process leak,
   since the caller then spawns a fresh cloudflared (rotating the
   public URL) while the old one keeps a metrics port bound.  (A live
   cloudflared with reachable metrics reporting zero ready connections
   and a known URL is no longer declined at all: it is adopted
   tentatively so a mid-reconnect tunnel keeps its public URL.)
2. ``_probe_tunnel_ready`` is 3-valued (``None`` = "no information",
   e.g. metrics endpoint slow to bind after wake) but the adoption path
   treated ``None`` like ``False`` and declined immediately, needlessly
   rotating the public tunnel URL.

These tests use a real HTTP metrics server, a real subprocess standing
in for cloudflared, and a real pidfile (module-constant monkeypatch,
same pattern as the other web_server tests).  No mocks.
"""

from __future__ import annotations

import http.server
import json
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

from kiss.server import web_server as ws
from kiss.tests.conftest import install_fake_cloudflared


class _MetricsHandler(http.server.BaseHTTPRequestHandler):
    """Serves /ready and /quicktunnel with per-server scripted replies."""

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        srv = self.server
        if self.path.startswith("/ready"):
            replies: list[tuple[int, str]] = srv.ready_replies  # type: ignore[attr-defined]
            status, body = replies.pop(0) if len(replies) > 1 else replies[0]
        elif self.path.startswith("/quicktunnel"):
            status, body = 200, json.dumps(
                {"hostname": "adopted.trycloudflare.com"},
            )
        else:
            status, body = 404, ""
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        pass


def _stop_metrics_server(httpd: http.server.HTTPServer, thread: threading.Thread) -> None:
    """Stop *httpd*'s serving loop, close its socket and join *thread*."""
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)
    assert not thread.is_alive(), "metrics server thread did not stop"


def _start_metrics_server(
    test: unittest.TestCase, ready_replies: list[tuple[int, str]],
) -> int:
    """Start a real metrics HTTP server that *test*'s cleanup stops; return its port."""
    httpd = http.server.HTTPServer(("127.0.0.1", 0), _MetricsHandler)
    test.addCleanup(httpd.server_close)
    httpd.ready_replies = ready_replies  # type: ignore[attr-defined]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    test.addCleanup(_stop_metrics_server, httpd, thread)
    return httpd.server_address[1]


class TestAdoptDecline(unittest.TestCase):
    """Declined adoption must terminate the old cloudflared; None re-probes."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._old_pidfile = ws._CLOUDFLARED_PIDFILE
        ws._CLOUDFLARED_PIDFILE = Path(self._tmp.name) / "cloudflared.pid"
        self._procs: list[subprocess.Popen[bytes]] = []

    def tearDown(self) -> None:
        ws._CLOUDFLARED_PIDFILE = self._old_pidfile
        for p in self._procs:
            if p.poll() is None:
                p.kill()
                p.wait()
        self._tmp.cleanup()

    def _spawn_fake_cloudflared(self) -> subprocess.Popen[bytes]:
        """Spawn a real long-lived subprocess standing in for cloudflared.

        Run through an interpreter *named* ``cloudflared`` so the process
        presents the same identity a real cloudflared binary does — the
        decline path verifies identity before signalling (stale-pidfile
        PID-reuse protection).
        """
        fake = install_fake_cloudflared(
            Path(self._tmp.name), "import time; time.sleep(60)\n",
        )
        proc = subprocess.Popen(
            [str(fake)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._procs.append(proc)
        return proc

    def _write_pidfile(self, pid: int, metrics_port: int) -> None:
        ws._cloudflared_pidfile().write_text(json.dumps({
            "pid": pid,
            "metrics_port": metrics_port,
            "url": "https://saved.trycloudflare.com",
        }))

    def test_zero_ready_with_known_url_adopts_tentatively(self) -> None:
        """readyConnections=0 with a discoverable URL -> tentative adoption.

        Zero ready connections on a reachable metrics endpoint is the
        mid-reconnect signature; the watchdog tolerates it for minutes
        before rotating the URL, so the adoption path adopts the
        process tentatively (URL discovered via ``/quicktunnel`` here)
        instead of killing a recoverable tunnel.
        """
        port = _start_metrics_server(
            self, [(200, json.dumps({"readyConnections": 0}))],
        )
        proc = self._spawn_fake_cloudflared()
        self._write_pidfile(proc.pid, port)

        result = ws._try_adopt_existing_cloudflared()

        self.assertEqual(
            result,
            (proc.pid, port, "https://adopted.trycloudflare.com"),
            "0-ready cloudflared with a known URL must be adopted "
            "tentatively so the public URL is preserved",
        )
        self.assertIsNone(
            proc.poll(),
            "mid-reconnect cloudflared was killed by the adoption path",
        )

    def test_unreachable_metrics_cloudflared_is_terminated(self) -> None:
        """Persistently unreachable metrics -> decline AND terminate.

        When every probe returns ``None`` (endpoint unreachable) the
        watchdog could never monitor the adopted tunnel (it skips
        ``None`` ticks), so the decline path must still reap the
        process — no orphan leak — and unlink its pidfile.
        """
        proc = self._spawn_fake_cloudflared()
        # A port with no listener: connection refused -> probe None.
        self._write_pidfile(proc.pid, 1)

        result = ws._try_adopt_existing_cloudflared()

        self.assertIsNone(result)
        deadline = time.monotonic() + 4.0
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertIsNotNone(
            proc.poll(),
            "declined cloudflared was left running (orphan process leak)",
        )
        self.assertFalse(
            ws._cloudflared_pidfile().exists(),
            "pidfile of the declined cloudflared was not unlinked",
        )

    def test_none_probe_reprobes_then_adopts(self) -> None:
        """Transient no-information probes re-probe; adoption succeeds.

        A *non-503* HTTP error is the "no information" reply: real
        cloudflared answers ``/ready`` with 503 + a JSON body exactly
        when the tunnel has zero ready connections, so a 503 is a
        *confirmed* not-ready signal (see
        ``test_probe_ready_http_503.py``), not a transient one.
        """
        port = _start_metrics_server(self, [
            (500, "not json"),
            (500, "not json"),
            (200, json.dumps({"readyConnections": 4})),
        ])
        proc = self._spawn_fake_cloudflared()
        self._write_pidfile(proc.pid, port)

        result = ws._try_adopt_existing_cloudflared()

        self.assertIsNotNone(
            result,
            "adoption was declined on a transient no-information probe",
        )
        pid, metrics_port, url = result  # type: ignore[misc]
        self.assertEqual(pid, proc.pid)
        self.assertEqual(metrics_port, port)
        self.assertEqual(url, "https://adopted.trycloudflare.com")
        self.assertIsNone(proc.poll(), "adopted cloudflared must stay alive")


if __name__ == "__main__":
    unittest.main()
