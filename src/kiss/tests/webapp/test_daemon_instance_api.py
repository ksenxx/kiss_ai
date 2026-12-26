# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` module fixture is imported from a
#   sibling test module and shadowed by the test parameter name)
"""End-to-end tests: ``GET /api/daemon`` names the daemon process.

The webapp asks this endpoint on every ``auth_ok`` (``media/transport.js``)
and reloads itself when a reconnect reaches a daemon process other than
the one it first authenticated with: ``install.sh`` replaced the package
and restarted the daemon, so the page's JavaScript is older than the
daemon it is talking to.  The token must therefore be stable for the
life of one process and differ between processes, and the answer must
never be cached.
"""

from __future__ import annotations

import json
import subprocess
import sys

from kiss.server import web_server
from kiss.tests.server.test_content_tab_file_links import (
    _http_get,
    _ServerHarness,
    harness,  # noqa: F401  (module fixture used by param name)
)


def _instance(server: _ServerHarness) -> str:
    """The process token the daemon of *server* answers over HTTPS."""
    status, _headers, body = _http_get(server, web_server.DAEMON_API)
    assert status == 200
    instance: str = json.loads(body)["instance"]
    return instance


def test_api_daemon_names_this_process_and_its_version(harness) -> None:
    """The endpoint answers JSON with the process token and the version, uncached."""
    status, headers, body = _http_get(harness, web_server.DAEMON_API)
    headers = {name.lower(): value for name, value in headers.items()}
    assert web_server.DAEMON_API == "/api/daemon"
    assert status == 200
    assert headers["content-type"] == "application/json; charset=utf-8"
    assert headers["cache-control"] == "no-cache, no-store, must-revalidate"
    info = json.loads(body)
    assert set(info) == {"instance", "version"}
    assert info["instance"] == web_server.DAEMON_INSTANCE
    assert len(info["instance"]) == 16 and int(info["instance"], 16) >= 0
    assert info["version"] == web_server._read_version() != ""


def test_settings_header_shows_checkout_commit() -> None:
    """Run from a git checkout (no ``_commit.txt``), Settings shows ``version (HEAD)``."""
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=web_server.MEDIA_DIR, check=True, capture_output=True, text=True,
        timeout=30,
    ).stdout.strip()
    assert web_server._read_commit() == head != ""
    version = web_server._read_version()
    assert f"Configuration {version} ({head})<" in web_server._build_html()


def test_api_daemon_token_is_stable_per_process_and_differs_between_processes(
    harness,
) -> None:
    """Two servers of one process agree; a daemon in another process answers another token."""
    first = _instance(harness)
    own = _ServerHarness()
    try:
        second = _instance(own)
    finally:
        own.stop()
    assert first == second == web_server.DAEMON_INSTANCE
    script = (
        "from kiss.server import web_server\n"
        "print(web_server.DAEMON_INSTANCE)\n"
    )
    other = subprocess.run(
        [sys.executable, "-c", script], check=True, capture_output=True, text=True,
        timeout=120,
    ).stdout.strip()
    assert len(other) == 16
    assert other != first
