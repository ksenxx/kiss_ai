# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E test: the quick-tunnel metrics fallback must query OUR cloudflared.

When ``_start_quick_tunnel`` fails to parse the URL from stderr, it
falls back to the metrics ``/quicktunnel`` endpoint.  Pre-fix it went
straight to a machine-wide scan of ALL running cloudflared processes
plus a hardcoded port range (20240-20259) — and could therefore adopt
a FOREIGN tunnel's URL.  Post-fix only the just-spawned process's own
``--metrics`` port is queried (the scan is gone).

A fake ``cloudflared`` (prepended to PATH, same pattern as
``test_named_tunnel_url.py``) parses its ``--metrics`` argument, closes
stderr (so no URL is ever parsed from logs), and serves a real
``/quicktunnel`` endpoint reporting ``own.trycloudflare.com``.  A
second, FOREIGN metrics server on a port in the hardcoded scan range
reports ``foreign.trycloudflare.com``.
"""

from __future__ import annotations

import http.server
import json
import os
import stat
import tempfile
import threading
import unittest
from pathlib import Path

import pytest

from kiss.server import web_server as ws
from kiss.tests.conftest import posix_only

_FAKE_CLOUDFLARED = """#!/bin/sh
port=""
prev=""
for a in "$@"; do
  if [ "$prev" = "--metrics" ]; then port="${a##*:}"; fi
  prev="$a"
done
exec python3 -c '
import http.server, json, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"hostname": "own.trycloudflare.com"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a):
        pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
' "$port" 2>/dev/null
"""

# Same fake, but its own ``/quicktunnel`` reports cloudflared's
# pre-registration ``api.trycloudflare.com`` hostname for the first two
# polls (what a slow or rate-limited cloudflared really answers) before
# the real one.
_FAKE_CLOUDFLARED_SLOW = _FAKE_CLOUDFLARED.replace(
    "class H(http.server.BaseHTTPRequestHandler):\n",
    "class H(http.server.BaseHTTPRequestHandler):\n    polls = 0\n",
).replace(
    '        body = json.dumps({"hostname": "own.trycloudflare.com"}).encode()\n',
    '        H.polls += 1\n'
    '        host = "api.trycloudflare.com" if H.polls <= 2 else "own.trycloudflare.com"\n'
    '        body = json.dumps({"hostname": host}).encode()\n',
)
assert _FAKE_CLOUDFLARED_SLOW != _FAKE_CLOUDFLARED


class _ForeignHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        body = json.dumps({"hostname": "foreign.trycloudflare.com"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


def _stop_server(httpd: http.server.HTTPServer, thread: threading.Thread) -> None:
    """Stop *httpd*'s serving loop, close its socket and join *thread*."""
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)
    assert not thread.is_alive(), "foreign metrics server thread did not stop"


class TestQuickTunnelPrefersOwnMetricsPort(unittest.TestCase):
    """The stderr-less fallback must return OUR URL, not a foreign one."""

    fake_cloudflared = _FAKE_CLOUDFLARED

    def setUp(self) -> None:
        # Bind the foreign server first so a skip leaves nothing changed.
        foreign: http.server.HTTPServer | None = None
        for port in range(20240, 20260):
            try:
                foreign = http.server.HTTPServer(
                    ("127.0.0.1", port), _ForeignHandler,
                )
                break
            except OSError:
                continue
        if foreign is None:
            self.skipTest("no free port in the 20240-20259 scan range")
        self.addCleanup(foreign.server_close)
        thread = threading.Thread(target=foreign.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(_stop_server, foreign, thread)

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmpdir = Path(tmp.name)
        script = tmpdir / "cloudflared"
        script.write_text(self.fake_cloudflared)
        script.chmod(
            script.stat().st_mode
            | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH,
        )
        old_path = os.environ.get("PATH", "")
        self.addCleanup(os.environ.__setitem__, "PATH", old_path)
        os.environ["PATH"] = f"{tmpdir}{os.pathsep}{old_path}"
        self.addCleanup(setattr, ws, "_CLOUDFLARED_PIDFILE", ws._CLOUDFLARED_PIDFILE)
        ws._CLOUDFLARED_PIDFILE = tmpdir / "cloudflared.pid"

    @pytest.mark.slow
    @posix_only("fake cloudflared is a bash script")
    def test_fallback_returns_own_url_not_foreign(self) -> None:
        """_start_quick_tunnel adopts OUR /quicktunnel hostname."""
        with tempfile.TemporaryDirectory() as tmp:
            srv = ws.RemoteAccessServer(
                host="127.0.0.1",
                use_tunnel=False,
                url_file=Path(tmp) / "remote-url.json",
                local_endpoint_file=Path(tmp) / "sorcar-local.json",
            )
            try:
                url = srv._start_quick_tunnel()
            finally:
                srv._stop_tunnel()
        self.assertEqual(
            url,
            "https://own.trycloudflare.com",
            "quick-tunnel fallback adopted a foreign tunnel's URL "
            "instead of querying the just-spawned cloudflared's own "
            "metrics port",
        )


class TestQuickTunnelWaitsForOwnMetricsPort(TestQuickTunnelPrefersOwnMetricsPort):
    """An own port that is not ready yet must not fall back to the scan.

    Pre-fix the polling loop asked the own port and, when that had no
    hostname yet, ran the machine-wide scan in the same iteration, so
    the first poll returned the FOREIGN tunnel's URL; post-fix only the
    own port is polled until it answers.
    """

    fake_cloudflared = _FAKE_CLOUDFLARED_SLOW


if __name__ == "__main__":
    unittest.main()
