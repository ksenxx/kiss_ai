# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test of an installation that ships without its optional modules.

``kiss-web`` runs without the private features of a checkout
(:mod:`kiss.core.singularity`): the daemon of the test is started as a
release runs, with ``KISS_SINGULARITY=0``, so the test runs in every
installation.
"""

from __future__ import annotations

import http.client
from pathlib import Path

from kiss.tests.remote_daemon import start_remote_daemon


def _status(port: int, path: str) -> tuple[int, str]:
    """GET *path* of the daemon at *port*: the status and the body."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request("GET", path)
        reply = conn.getresponse()
        return reply.status, reply.read().decode("utf-8", "replace")
    finally:
        conn.close()


def test_web_app_without_the_view_it_can_switch_to(tmp_path: Path) -> None:
    """The page has no button that leaves it, and the other view's address is no page."""
    daemon = start_remote_daemon(
        tmp_path / "kiss-home", env={"HOME": str(tmp_path), "KISS_SINGULARITY": "0"},
    )
    try:
        status, page = _status(daemon.port, "/")
        assert status == 200 and 'id="create-pr-btn"' in page
        assert 'data-href="' not in page and "{{" not in page
        for path in ("/simpleapp", "/simpleapp/", "/simpleapp/ws", "/simpleapp/app.js"):
            assert _status(daemon.port, path)[0] == 404, path
    finally:
        daemon.stop()
