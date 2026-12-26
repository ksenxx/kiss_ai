# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Fixtures of the suites that load the REAL remote page from a static server.

The page is the one :func:`kiss.server.web_server._build_html` returns,
served with this installation's media files by a real HTTP server to a
real headless Chromium.  A suite imports the fixtures it uses
(``remote_url``, ``browser``) by name; each importing module gets its own
module-scoped server and browser.
"""

from __future__ import annotations

import functools
import http.server
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, sync_playwright

from kiss.server.web_server import _build_html
from kiss.tests.conftest import (
    PageServer,
    goto_retrying_network_change,
    mark_version_seen,
    write_media,
)

# main.js only reveals #app once the websocket handshake succeeds,
# which never happens against a static server: the shim keeps
# retrying and re-hiding #app behind the "server is starting" veil.
# An !important stylesheet rule beats those inline styles, so the
# layout stays stable while every real main.js handler and every real
# CSS rule still applies.  The rule names the display the stylesheet
# gives #app: a column, and on the desktop page the grid whose columns
# are the panes.
PREPARE_JS = """
() => {
  const style = document.createElement('style');
  style.textContent = `
    #app { display: flex !important; }
    @media (width >= 900px) {
      body.remote-chat.remote-desktop #app { display: grid !important; }
    }
    #kiss-server-loading { display: none !important; }
    #auth-modal { display: none !important; }
  `;
  document.head.appendChild(style);
}
"""


@pytest.fixture(scope="module")
def remote_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """Serve the real remote HTML page plus the real media assets on an
    ephemeral port; yield the page's URL."""
    root = tmp_path_factory.mktemp("remote-webapp")
    (root / "index.html").write_text(_build_html(), encoding="utf-8")
    write_media(root)
    yield from serve_directory(root)


def serve_directory(directory: Path) -> Iterator[str]:
    """Serve *directory* over HTTP on an ephemeral port; yield the URL of
    its ``index.html`` and stop the server when resumed."""
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(directory)
    )
    httpd = PageServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}/index.html"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    """Launch one headless Chromium for the whole module.

    ``--ignore-certificate-errors`` is for the modules that open a real
    daemon's page, whose certificate is self-signed (the static server
    of ``remote_url`` is plain HTTP).  With only a page's
    ``ignore_https_errors`` Chromium rejects the certificate on the
    handshake and restarts the request, most requests once and some
    many times; a request restarted 32 times fails with
    ``net::ERR_TOO_MANY_RETRIES``, which 20 loads of a daemon's page
    showed once on ``/api/daemon``.  With the flag no request restarts.
    """
    with sync_playwright() as pw:
        chromium = pw.chromium.launch(args=["--ignore-certificate-errors"])
        try:
            yield chromium
        finally:
            chromium.close()


def load_desktop_page(page: Page, url: str, ready: str) -> None:
    """Load the remote page at *url* into *page* in desktop mode, #app
    shown, and wait until the element *ready* is visible."""
    goto_retrying_network_change(page, url)
    page.wait_for_selector("body.remote-desktop", state="attached")
    page.evaluate(PREPARE_JS)
    page.wait_for_selector(ready, state="visible")


def open_desktop_page(
    browser: Browser,
    url: str,
    width: int,
    ready: str,
    *,
    seen: bool = False,
) -> Page:
    """Open the remote page *width* by 900 pixels in desktop mode (see
    :func:`load_desktop_page`) and return it; the caller closes it.

    Args:
        browser: The browser that opens the page.
        url: The page's URL.
        width: The width of the viewport.
        ready: The selector of the element whose visibility means the
            page is laid out.
        seen: True opens it as a profile that already saw the running
            version (every section expanded).

    Returns:
        The page.  A failed load closes it instead.
    """
    page = browser.new_page(viewport={"width": width, "height": 900})
    try:
        if seen:
            mark_version_seen(page)
        load_desktop_page(page, url, ready)
    except BaseException:
        page.close()
        raise
    return page
