# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Real Chromium: a failed xterm.js load leaves no stylesheet behind.

``media/terminalTab.js`` downloads xterm.js's stylesheet and its two
UMD bundles from jsDelivr when the first terminal opens.  When the
bundles do not initialise (the CDN, or a proxy in front of it, answers
with a page that is not xterm.js), the tab shows its load note and the
next show of the tab downloads again.  The stylesheet used to go into
the page before the bundles ran, so every failed attempt left a copy
behind (the proxy's page parsed as CSS); it now goes in once the
bundles initialised: failed attempts add none, the attempt that
succeeds adds exactly one, and the terminal it opens is styled.

Chromium resolves cdn.jsdelivr.net to a local HTTPS server
(``--host-resolver-rules``) that plays the CDN: first a block page,
then the real xterm.js files, downloaded from jsDelivr at the URLs the
page asked for.  The test page itself comes from the same server, so
the CDN requests stay inside the loopback address space.
"""

from __future__ import annotations

import ssl
import threading
import time
import urllib.request
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import certifi
import pytest
from playwright.sync_api import Page, Request, sync_playwright

from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.local_ws import _generate_self_signed_cert

_TERMINAL_JS = (
    Path(__file__).resolve().parents[2] / "webapp" / "media" / "terminalTab.js"
).read_text(encoding="utf-8")

_BLOCK_PAGE = b"<!DOCTYPE html><title>Blocked</title><p>This site is blocked.</p>"
_BLANK_PAGE = b"<!DOCTYPE html><html><head></head><body></body></html>"
_CDN_HOST = "cdn.jsdelivr.net"


def _download(url: str) -> bytes:
    """*url*'s bytes from jsDelivr, three attempts in all.

    Verified against certifi's roots, as the daemon's own HTTPS client
    (httpx) does: a Windows VM's certificate store may lack the CDN's
    root until Windows has fetched it, and OpenSSL does not fetch it.
    """
    context = ssl.create_default_context(cafile=certifi.where())
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30, context=context) as response:
                return bytes(response.read())
        except OSError:
            if attempt == 2:
                raise
    raise AssertionError("unreachable")


class _Cdn(ThreadingHTTPServer):
    """The stand-in for cdn.jsdelivr.net: the block page while
    ``broken``, else the real ``files`` (by path, set by the test before
    it mends the CDN); ``/`` is the blank test page."""

    files: dict[str, bytes]
    broken = True


class _CdnHandler(BaseHTTPRequestHandler):
    # The TLS handshake and every read of a request run under it: a
    # connection that sends nothing ends instead of holding its thread.
    timeout = 10

    def do_GET(self) -> None:  # noqa: N802  (http.server's name)
        cdn = self.server
        assert isinstance(cdn, _Cdn)
        if self.path == "/":
            body, ctype = _BLANK_PAGE, "text/html"
        else:
            if cdn.broken:
                body, ctype = _BLOCK_PAGE, "text/html"
            else:
                body = cdn.files[self.path]
                ctype = "text/css" if self.path.endswith(".css") else "text/javascript"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the test output free of request lines."""


@pytest.fixture(scope="module")
def cdn(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Cdn]:
    """The local CDN over TLS, serving on a free loopback port."""
    tls = tmp_path_factory.mktemp("cdn-tls")
    _generate_self_signed_cert(tls / "cert.pem", tls / "key.pem")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(tls / "cert.pem", tls / "key.pem")
    server = _Cdn(("127.0.0.1", 0), _CdnHandler)
    try:
        # The handshake runs on the handler's first read, under its timeout, not in
        # accept() on the serving thread, where a silent client blocked every request.
        server.socket = context.wrap_socket(
            server.socket, server_side=True, do_handshake_on_connect=False,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
    except BaseException:
        server.server_close()
        raise
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
        assert not thread.is_alive(), "the local CDN did not stop"


@pytest.fixture(scope="module")
def page(cdn: _Cdn) -> Iterator[Page]:
    """A Chromium page whose cdn.jsdelivr.net is the local CDN."""
    port = cdn.server_address[1]
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=[
            f"--host-resolver-rules=MAP cdn.jsdelivr.net 127.0.0.1:{port}",
        ])
        page = browser.new_page(ignore_https_errors=True)
        # Other jobs' Docker containers change the host's interfaces, and Chromium
        # aborts a navigation in flight then (``net::ERR_NETWORK_CHANGED``).
        goto_retrying_network_change(page, f"https://localhost:{port}/")
        page.add_script_tag(content=_TERMINAL_JS)
        yield page
        browser.close()


# The shell is asked for over the live connection (``sendLive``), which is up here.
_OPEN_TERMINAL_JS = """() => {
  window.__sent = [];
  const view = TerminalTabView.create('tab-1', {
    send: m => window.__sent.push(m),
    sendLive: m => window.__sent.push(m) > 0,
  });
  view.el.style.cssText = 'width: 640px; height: 320px';
  document.body.appendChild(view.el);
  window.__view = view;
  view.setVisible(true);
}"""

# Switch to another tab and back: the retry the load note asks for.
_SHOW_AGAIN_JS = """() => {
  document.querySelector('.terminal-load-error').dataset.seen = '1';
  window.__view.setVisible(false);
  window.__view.setVisible(true);
}"""

_HEAD_STYLES_JS = "[...document.head.querySelectorAll('style')].map(s => s.textContent)"

# The load note of the latest show: ``_SHOW_AGAIN_JS`` marks the note it answers as seen.
_NOTE = ".terminal-load-error:not([data-seen])"
_TERMINAL = ".terminal-view .xterm"


class _Downloads:
    """The CDN downloads of one show of the tab, as Chromium reports them."""

    def __init__(self) -> None:
        self.started: list[Request] = []
        self.settled: list[Request] = []

    def note_started(self, request: Request) -> None:
        """Record *request* when it goes to the CDN."""
        if urlsplit(request.url).hostname == _CDN_HOST:
            self.started.append(request)

    def note_settled(self, request: Request) -> None:
        """Record that *request* finished or failed."""
        self.settled.append(request)

    def wait(self, page: Page) -> None:
        """Wait until the show's three downloads have all finished or failed."""
        deadline = time.monotonic() + 30
        while len(self.started) < 3 or any(r not in self.settled for r in self.started):
            assert time.monotonic() < deadline, f"downloads unsettled: {self.started}"
            page.wait_for_timeout(50)


def _show(page: Page, show_js: str, shown: str) -> list[str]:
    """Run *show_js*, wait for *shown*, and return the URLs of the CDN downloads of that show.

    Other jobs' Docker containers change the host's interfaces, and
    Chromium then fails the downloads it is still connecting for
    (``net::ERR_NETWORK_CHANGED``): ``fetch`` rejects and the tab shows
    its load note, whatever the CDN would have answered and after fewer
    than three requests reached it (one, in the full-suite run of
    2026-11-15).  Such a show is a failed load too, so it must leave no
    stylesheet behind; the tab is then shown again, three times at
    most.  A download that fails for any other reason fails the test,
    naming it.

    Args:
        page: The page under test.
        show_js: ``_OPEN_TERMINAL_JS`` or ``_SHOW_AGAIN_JS``.
        shown: What the show must end on: ``_NOTE`` or ``_TERMINAL``.
    """
    cut: list[str] = []
    for _ in range(3):
        downloads = _Downloads()
        page.on("request", downloads.note_started)
        page.on("requestfinished", downloads.note_settled)
        page.on("requestfailed", downloads.note_settled)
        try:
            page.evaluate(show_js)
            page.wait_for_selector(f"{shown}, {_NOTE}", timeout=30000)
            downloads.wait(page)
        finally:
            page.remove_listener("request", downloads.note_started)
            page.remove_listener("requestfinished", downloads.note_settled)
            page.remove_listener("requestfailed", downloads.note_settled)
        cut = [f"{r.url}: {r.failure}" for r in downloads.started if r.failure]
        if not cut:
            assert page.query_selector(shown), page.inner_text(_NOTE)
            return [r.url for r in downloads.started]
        assert all(c.endswith(": net::ERR_NETWORK_CHANGED") for c in cut), cut
        assert page.query_selector(_NOTE), cut
        assert page.evaluate(_HEAD_STYLES_JS) == []
        show_js = _SHOW_AGAIN_JS
    raise AssertionError(f"the host's network changed during three shows in a row: {cut}")


def test_failed_xterm_loads_leave_no_stylesheet_and_the_retry_adds_one(
    cdn: _Cdn, page: Page,
) -> None:
    urls = sorted(_show(page, _OPEN_TERMINAL_JS, _NOTE))
    names = [urlsplit(url).path.rsplit("/", 1)[-1] for url in urls]
    assert names == ["addon-fit.js", "xterm.css", "xterm.js"], urls
    assert page.evaluate(_HEAD_STYLES_JS) == []
    cdn.files = {urlsplit(url).path: _download(url) for url in urls}

    assert sorted(_show(page, _SHOW_AGAIN_JS, _NOTE)) == urls
    assert page.evaluate(_HEAD_STYLES_JS) == []

    cdn.broken = False
    assert sorted(_show(page, _SHOW_AGAIN_JS, _TERMINAL)) == urls
    css = cdn.files[urlsplit(urls[1]).path].decode("utf-8")
    assert page.evaluate(_HEAD_STYLES_JS) == [css]
    assert page.evaluate(
        "getComputedStyle(document.querySelector('.terminal-view .xterm')).position",
    ) == "relative"
    assert page.evaluate("window.__sent.map(m => m.type)") == ["terminalOpen"]
