# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of an installation that ships without its optional modules.

``kiss.core.utils.optional_module`` loads a module that a release may leave
out, and ``kiss-web`` runs without the ones it loads that way.  The tests of
a daemon without them run where the modules are absent, and are skipped in
an installation that has them, whose own tests cover the daemon with them.
"""

from __future__ import annotations

import http.client
from pathlib import Path

import pytest

from kiss.core.utils import optional_module
from kiss.server import web_server
from kiss.tests.remote_daemon import start_remote_daemon


def test_optional_module_tells_absent_from_broken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A module that is not there is None; one that is there and fails to import raises."""
    package = tmp_path / "optional_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "there.py").write_text("VALUE = 7\n")
    (package / "needs_more.py").write_text("import optional_pkg_needs_this_one\n")
    (package / "refuses.py").write_text("raise ModuleNotFoundError('not on this machine')\n")
    monkeypatch.syspath_prepend(tmp_path)
    assert optional_module("optional_pkg.there").VALUE == 7
    assert optional_module("optional_pkg.absent") is None
    assert optional_module("optional_pkg.absent.deeper") is None
    assert optional_module("optional_absent_pkg.module") is None
    with pytest.raises(ModuleNotFoundError, match="optional_pkg_needs_this_one"):
        optional_module("optional_pkg.needs_more")
    with pytest.raises(ModuleNotFoundError, match="not on this machine"):
        optional_module("optional_pkg.refuses")


def _status(port: int, path: str) -> tuple[int, str]:
    """GET *path* of the daemon at *port*: the status and the body."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request("GET", path)
        reply = conn.getresponse()
        return reply.status, reply.read().decode("utf-8", "replace")
    finally:
        conn.close()


@pytest.mark.skipif(web_server.simpleapp is not None, reason="this installation has the app")
def test_web_app_without_the_view_it_can_switch_to(tmp_path: Path) -> None:
    """The page has no button that leaves it, and the other view's address is no page."""
    daemon = start_remote_daemon(tmp_path / "kiss-home", env={"HOME": str(tmp_path)})
    try:
        status, page = _status(daemon.port, "/")
        assert status == 200 and 'id="create-pr-btn"' in page
        assert 'data-href="' not in page and "{{" not in page
        for path in ("/simpleapp", "/simpleapp/", "/simpleapp/ws", "/simpleapp/app.js"):
            assert _status(daemon.port, path)[0] == 404, path
    finally:
        daemon.stop()


@pytest.mark.skipif(
    optional_module("kiss.server.tunnel_backends") is not None,
    reason="this installation has other tunnel providers",
)
def test_tunnel_is_cloudflared_whatever_provider_is_asked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without other providers ``kiss-web`` runs ``cloudflared``, whatever the settings name."""
    for provider in ("", "cloudflare", "another-provider"):
        monkeypatch.setenv("KISS_TUNNEL_PROVIDER", provider)
        assert web_server._configured_tunnel_backend() is None, provider
