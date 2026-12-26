# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""In Chromium: the server's refusal ends the outage that came before it.

A pre-auth ``error`` frame ("Remote access is turned off.", "Wrong
password.") is the server's answer, so the outage is over: the overlay
shows the explanation, the "Retry now" button goes, and the overlay's
one-second clock, which wrote "Still trying to reach the KISS Sorcar
server (N s) ..." once the outage had lasted eight seconds, writes
nothing more.  The clock used to run on and put its text and the button
back within a second.  The refusal also leaves nothing for the next
session: its first drop is reported like any other.

The page is the one the daemon serves, with every script it names, in
Chromium, over a real WebSocket to :class:`LoopbackPeer`, which is down
for the outage (it turns the socket away for the real ten seconds the
escalation takes) and then answers what the test tells it to.  The user
presses the real "Retry now" and types into the real password view.

The one interleaving a browser cannot be held in (a wake-up replacing a
socket that is closed but whose close event has not run) stays in the
jsdom suite ``src/kiss/webapp/test/conc1018_l1_transport_error_tick.test.js``.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from playwright.sync_api import Page

from kiss.tests.webapp.loopback_ws_peer import RECORD_MESSAGES_JS, LoopbackPeer

_OFF = "Remote access is turned off."
_STILL_OFF = "Remote access is still turned off."
_OVERLAY_TEXT_JS = "() => document.getElementById('kiss-server-loading-msg').textContent"
_HAS_RETRY_JS = "() => document.getElementById('kiss-server-loading-action') !== null"
_OVERLAY_GONE_JS = (
    "() => getComputedStyle(document.getElementById('kiss-server-loading')).display === 'none'"
)
# No fade runs on the overlay.  One that was put away is drawn for the 100 ms it fades
# out (KissPresence.leave of main.js holds its ``display`` meanwhile), hidden only then.
_OVERLAY_AT_REST_JS = (
    "() => document.getElementById('kiss-server-loading').getAnimations().length === 0"
)
# Remember every text the overlay shows from now on.
_WATCH_OVERLAY_JS = """() => {
  const node = document.getElementById('kiss-server-loading-msg');
  window.__overlayTexts = [];
  new MutationObserver(() => window.__overlayTexts.push(node.textContent))
    .observe(node, {childList: true, characterData: true, subtree: true});
}"""
# Two turns of the overlay's one-second clock, and a little more.
_TWO_TICKS_MS = 2300


@pytest.fixture
def peer() -> Iterator[LoopbackPeer]:
    """A loopback daemon the test answers for."""
    with LoopbackPeer() as serving:
        yield serving


@pytest.fixture
def page(_browser) -> Iterator[Page]:
    """A fresh page of the module's Chromium."""
    context = _browser.new_context(viewport={"width": 900, "height": 700})
    try:
        opened = context.new_page()
        opened.add_init_script(RECORD_MESSAGES_JS)
        yield opened
    finally:
        context.close()


def _sit_through_an_outage(page: Page, peer: LoopbackPeer) -> None:
    """Open the page on a server that is down until the overlay offers "Retry now"."""
    peer.refusing = True
    page.goto(peer.url)
    page.wait_for_function(
        "() => document.getElementById('kiss-server-loading-msg')"
        ".textContent.startsWith('Still trying')",
        timeout=30_000,
    )
    assert page.evaluate(_HAS_RETRY_JS), "the escalated overlay offers no Retry now"
    peer.refusing = False


def _assert_the_clock_writes_nothing(page: Page, shown: str) -> None:
    """Over two turns of the overlay's clock its text stays *shown* and no button returns."""
    page.evaluate(_WATCH_OVERLAY_JS)
    page.wait_for_timeout(_TWO_TICKS_MS)
    assert page.evaluate("() => window.__overlayTexts") == [], "the overlay was rewritten"
    assert page.evaluate(_OVERLAY_TEXT_JS) == shown
    assert not page.evaluate(_HAS_RETRY_JS), "Retry now came back"


def test_a_refusal_after_a_long_outage_stays_on_the_overlay(page: Page, peer: LoopbackPeer) -> None:
    """The server comes back and says remote access is off: its words replace "Still
    trying ..." and the button for good, through a quiet reconnect and a second refusal."""
    refusal = {"type": "error", "code": "remote_disabled", "text": _OFF}
    _sit_through_an_outage(page, peer)

    page.click("#kiss-server-loading-action")
    peer.accept(0).send(refusal)

    page.wait_for_function(f"{_OVERLAY_TEXT_JS[6:]} === {_OFF!r}")
    assert not page.evaluate(_HAS_RETRY_JS), "the stale Retry now stayed with the refusal"
    _assert_the_clock_writes_nothing(page, _OFF)

    peer.connections[0].drop()
    peer.reconnect(page, 1).send({**refusal, "text": _STILL_OFF})
    page.wait_for_function(f"{_OVERLAY_TEXT_JS[6:]} === {_STILL_OFF!r}")
    _assert_the_clock_writes_nothing(page, _STILL_OFF)


def test_a_wrong_password_after_a_long_outage_is_told_in_the_password_view(
    page: Page, peer: LoopbackPeer,
) -> None:
    """The server comes back and asks for the password: a wrong one is refused inside the
    password view, the outage's overlay is put away and its clock and button are gone."""
    _sit_through_an_outage(page, peer)

    page.click("#kiss-server-loading-action")
    connection = peer.accept(0)
    connection.send({"type": "auth_required"})
    page.fill("#auth-modal-input", "wrong")
    page.click("#auth-modal-ok")
    assert connection.frame("auth", 2)["password"] == "wrong"
    connection.send({"type": "error", "code": "auth_failed", "text": "Wrong password."})

    page.wait_for_function(
        "() => document.getElementById('auth-modal-error').textContent === 'Wrong password.'"
    )
    page.wait_for_function(_OVERLAY_AT_REST_JS)
    # The overlay was hidden when the server asked for the password, and is drawn for the
    # 100 ms it fades out (KissPresence.leave of main.js): an answer as quick as this
    # one's comes within them.
    page.wait_for_function(_OVERLAY_GONE_JS)
    _assert_the_clock_writes_nothing(page, page.evaluate(_OVERLAY_TEXT_JS))
    assert page.evaluate(_OVERLAY_GONE_JS), "the outage's overlay is back over the password view"


def test_the_session_after_a_refusal_reports_its_first_drop(
    page: Page, peer: LoopbackPeer,
) -> None:
    """Remote access is turned off while the user sits at the password view; the session
    that follows is up, and its drop is told to the app as a reconnect."""
    page.goto(peer.url)
    first = peer.accept(0)
    first.send({"type": "auth_required"})
    page.fill("#auth-modal-input", "pw")
    page.click("#auth-modal-ok")
    first.frame("auth", 2)
    first.send({"type": "error", "text": _OFF})
    first.drop()

    session = peer.reconnect(page, 1)
    session.send({"type": "auth_ok"})
    page.wait_for_function("() => window.__statuses.some(status => status[0])")
    page.evaluate("() => { window.__statuses.length = 0; }")
    session.drop()

    page.wait_for_function("() => window.__statuses.length > 0")
    assert page.evaluate("() => window.__statuses") == [[False, True]]
