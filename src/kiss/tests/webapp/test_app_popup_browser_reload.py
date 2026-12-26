"""The app's popup stays the only one when the browser itself reloads it.

Of two app pages that start together one opens the popup and the other
waits for it to connect, for as long as the popup is noted as being
opened (``media/appWindow.html``).  A popup that reloads notes itself
anew as its page leaves (``media/appWindow.js``).  A reload the browser
makes by itself, the user's Ctrl+R, raises no ``navigate`` event in the
page: it was taken for the window closing, the note was taken back, and
the page that waited opened a second popup.

Real Chromium against the stand-in daemon of
:mod:`kiss.tests.webapp.test_app_start_page`, which serves the packaged
``appWindow.html`` and ``appWindow.js`` and says that no popup is
connected.
"""

from __future__ import annotations

from functools import partial

from kiss.server import standalone_app
from kiss.tests.conftest import wait_for
from kiss.tests.webapp.test_app_start_page import _NOTED_JS, _serving, _SiteServer


def _asked_thrice_more(site: _SiteServer, asked: int) -> bool:
    """Whether the page that waits has asked about the popup three more times than *asked*."""
    return len(site.asked) >= asked + 3


def _holds_a_script(site: _SiteServer, held: int) -> bool:
    """Whether a page of the webapp waits for its scripts beyond the *held* ones before."""
    return len(site.held) > held


def test_a_reload_the_browser_makes_keeps_the_popup_noted() -> None:
    """The popup is reloaded by the browser while its next page waits for its scripts: it
    is noted anew, and the page that waits asks on and opens no second popup."""
    from playwright.sync_api import sync_playwright

    site = _SiteServer()
    daemon = f"127.0.0.1:{site.server_address[1]}"
    app = (daemon, "/app")
    url = standalone_app.app_window_url(f"http://{daemon}/app")
    with _serving(site), sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            context = browser.new_context()  # one browser profile: every page is of it
            starts = [context.new_page(), context.new_page()]
            with context.expect_page() as opened:
                for start in starts:
                    start.goto(url, wait_until="commit")
            popup = opened.value
            popup.wait_for_load_state()
            noted = int(popup.evaluate(_NOTED_JS))
            site.release.clear()
            held = len(site.held)
            popup.reload(wait_until="commit")
            assert wait_for(partial(_holds_a_script, site, held)), "the reload never came"
            waiting = next(page for page in context.pages if page is not popup)
            renoted = waiting.evaluate(_NOTED_JS)
            assert renoted is not None and int(renoted) >= noted, "the reload took back the note"
            # Each question is a look at the note by the page that waits.
            assert wait_for(partial(_asked_thrice_more, site, len(site.asked)))
            assert [page for page in context.pages if page.url.endswith("/app")] == [popup]
            assert site.requested.count(app) == 2, "a second popup was opened"
        finally:
            browser.close()
