# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from other test modules)
"""End-to-end test of a phone without the composer's drawer buttons, in a
REAL headless Chromium against a REAL :class:`RemoteAccessServer`.

A phone (mobile user agent, 390px wide): the composer's chats (burger)
and task-info buttons are hidden.  The screen switcher along the bottom of
the window (``#phone-nav``; its pill and its presses:
test_mobile_cards.py) is the map of the cards, so no notice tells the
user to swipe.  A drawer that a swipe or the switcher brought in has
the focus, and hands it to the chat bubble of the folded composer
when it closes.  A desktop browser at the same width keeps both buttons (it
cannot swipe) and has the switcher as well.  Each button brings its
card in alone: the card that was on show goes, the switcher's pill
stands under the one that came, which has the keyboard, and a turn
between the chat and the file that is under way ends first.
"""

from __future__ import annotations

import functools
import json

from kiss.tests.conftest import goto_retrying_network_change, mark_version_seen
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_mobile_swipe_screens import (
    _open_file_from_drawer,
    _swipe_left,
    _swipe_right,
    _touch_session,
    _wait_screen,
)
from kiss.tests.webapp.test_projects_page import _wait_for_connect_focus
from kiss.tests.webapp.test_workspace_sections import (
    browser,  # noqa: F401  (module fixture used by param name)
)

PHONE_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148 Safari/604.1"
)


def _open_phone_page(browser, harness, user_agent: str | None):
    """Open the remote page 390px wide, under *user_agent* when given.

    Returns ``(context, page, sent_frames)``; *sent_frames* is a live
    list of the JSON frames the page sent over its WebSocket.
    """
    kwargs = {"ignore_https_errors": True, "viewport": {"width": 390, "height": 844}}
    if user_agent:
        kwargs["user_agent"] = user_agent
        kwargs["has_touch"] = True
        kwargs["is_mobile"] = True
    context = browser.new_context(**kwargs)
    try:
        mark_version_seen(context)
        page = context.new_page()
        sent_frames: list[dict] = []
        page.on("websocket", functools.partial(_record_sent, sent_frames))
        goto_retrying_network_change(page, harness.base_url + "/")
        page.wait_for_selector("#input-drawer-btn", state="visible", timeout=30000)
        page.wait_for_function(
            "!document.body.classList.contains('remote-desktop')", timeout=15000
        )
    except BaseException:
        context.close()
        raise
    return context, page, sent_frames


def _record_sent(frames: list[dict], ws) -> None:
    """Append every JSON frame the page sends on *ws* to *frames*."""
    ws.on("framesent", functools.partial(_append_json, frames))


def _append_json(frames: list[dict], payload) -> None:
    try:
        frames.append(json.loads(payload))
    except Exception:
        pass


def test_phone_hides_drawer_buttons_and_shows_the_screen_switcher(browser, harness):
    context, page, _ = _open_phone_page(browser, harness, PHONE_UA)
    try:
        assert page.evaluate("document.body.classList.contains('remote-mobile')")
        assert page.locator("#menu-btn").is_visible() is False
        assert page.locator("#meta-drawer-btn").is_visible() is False
        # The switcher says where the cards are: no notice about
        # swiping comes up.
        assert page.locator("#phone-nav").is_visible()
        page.wait_for_timeout(1500)
        assert page.locator(".kiss-notification", has_text="wipe").count() == 0

        # Closing the task-info drawer (a finger opened it, focus sits on
        # the drawer, whose close button a phone hides) hands focus to
        # the chat bubble, not to a hidden toggle or the textbox.
        cdp = _touch_session(page)
        _swipe_left(cdp)
        _wait_screen(page, "info")
        assert page.locator("#meta-close").is_visible() is False
        assert page.evaluate("document.activeElement.id") == "meta-panel"
        page.keyboard.press("Escape")
        _wait_screen(page, "chat")
        assert page.evaluate("document.activeElement.id") == "input-drawer-btn"

        # A swipe sends the drawer back as one brought it, and the
        # focus with it.
        _swipe_left(cdp)
        _wait_screen(page, "info")
        assert page.evaluate("document.activeElement.id") == "meta-panel"
        _swipe_right(cdp)
        _wait_screen(page, "chat")
        assert page.evaluate("document.activeElement.id") == "input-drawer-btn"

        # The chats take the focus the same way: their card itself,
        # which wears no ring around the window when a keyboard brought
        # it in through the switcher.
        page.locator('#phone-nav [data-screen="chats"]').focus()
        page.keyboard.press("Enter")
        assert page.evaluate(_FOCUSED_CARD_JS) == ["sidebar", True, "none"]
        page.keyboard.press("Escape")
        assert page.evaluate("document.activeElement.id") == "input-drawer-btn"

        # The phone is turned to its wide side under the open drawer:
        # the docked panel is given the focus and does not take it.
        _swipe_left(cdp)
        _wait_screen(page, "info")
        page.set_viewport_size({"width": 1000, "height": 700})
        page.wait_for_selector("body.remote-desktop", state="attached")
        page.evaluate("document.getElementById('meta-panel').focus()")
        assert page.evaluate("document.activeElement.id") != "meta-panel"
    finally:
        context.close()


def test_desktop_browser_at_phone_width_keeps_the_buttons(browser, harness):
    context, page, _ = _open_phone_page(browser, harness, None)
    try:
        assert not page.evaluate("document.body.classList.contains('remote-mobile')")
        page.wait_for_selector("#menu-btn", state="visible", timeout=15000)
        assert page.locator("#meta-drawer-btn").is_visible()
        assert page.locator("#phone-nav").is_visible()
    finally:
        context.close()


# What has the focus, whether a keyboard gave it, and the ring it wears.
_FOCUSED_CARD_JS = """() => {
  const el = document.activeElement;
  return [el.id, el.matches(':focus-visible'), getComputedStyle(el).outlineStyle];
}"""

# The cards that are on show, the button the screen switcher marks as
# the one on view and where its pill stands (--nav-pos, in buttons from
# the left).
_CARDS_JS = """() => {
  const cards = {chats: 'sidebar', info: 'meta-panel'};
  const nav = document.getElementById('phone-nav');
  return {
    open: Object.keys(cards).filter(
      name => document.getElementById(cards[name]).classList.contains('open')),
    on: Array.from(
      nav.querySelectorAll('.phone-nav-btn[aria-current="page"]'), btn => btn.dataset.screen),
    pos: document.getElementById('phone-nav-pill').style.getPropertyValue('--nav-pos'),
  };
}"""


def test_a_button_of_a_desktop_browser_brings_its_card_in_alone(browser, harness):
    """The burger, then the task-info button, then the burger again: one
    card is on show each time, the switcher says which, and the card
    that comes takes the keyboard.  A button pressed before the cover
    that turns between the chat and the file is in keeps its card,
    where the cover slides and where nothing moves (reduced motion)."""
    context, page, _ = _open_phone_page(browser, harness, None)
    try:
        page.set_viewport_size({"width": 710, "height": 787})
        # The composer has had the keyboard its connection gives it,
        # retries included: the focus stays where the keys below put it.
        _wait_for_connect_focus(page)
        chats = {"open": ["chats"], "on": ["chats"], "pos": "0"}
        info = {"open": ["info"], "on": ["info"], "pos": "3"}
        page.locator("#menu-btn").focus()
        page.keyboard.press("Enter")
        assert page.evaluate(_CARDS_JS) == chats
        # The chats have the keyboard, on their close button, and give
        # it back to the burger, whose next stop is the task-info button.
        assert page.evaluate("document.activeElement.id") == "sidebar-close"
        page.keyboard.press("Escape")
        assert page.evaluate("document.activeElement.id") == "menu-btn"
        page.keyboard.press("Tab")
        assert page.evaluate("document.activeElement.id") == "meta-drawer-btn"
        page.keyboard.press("Enter")
        assert page.evaluate(_CARDS_JS) == info
        assert page.evaluate("document.activeElement.id") == "meta-close"
        # The burger is pressed while the task info has the keyboard (a
        # press that moves no focus): it goes to the chats that come.
        page.evaluate("document.getElementById('menu-btn').click()")
        assert page.evaluate(_CARDS_JS) == chats
        assert page.evaluate("document.activeElement.id") == "sidebar-close"

        page.keyboard.press("Escape")
        _open_file_from_drawer(page, "feature.txt")
        press = "sels => sels.forEach(sel => document.querySelector(sel).click())"
        for motion in ("no-preference", "reduce"):
            page.emulate_media(reduced_motion=motion)
            # The switcher turns from the file to the chat, and the
            # burger is pressed at once.
            page.evaluate(press, ['#phone-nav [data-screen="chat"]', "#menu-btn"])
            assert page.evaluate(_CARDS_JS) == chats, motion
            page.wait_for_timeout(700)
            assert page.evaluate(_CARDS_JS) == chats, motion
            # The chats go, the switcher turns from the chat to the
            # file, and the task-info button is pressed at once.
            page.evaluate(
                press, ["#menu-btn", '#phone-nav [data-screen="file"]', "#meta-drawer-btn"]
            )
            assert page.evaluate(_CARDS_JS) == info, motion
            page.wait_for_timeout(700)
            assert page.evaluate(_CARDS_JS) == info, motion
            # The file that turn went to is under the task info.
            page.evaluate(press, ["#meta-drawer-btn"])
            _wait_screen(page, "file")
    finally:
        context.close()


def test_long_sticky_notice_scrolls_on_a_phone(browser, harness):
    """A notice longer than the screen (the guests' sandbox limits) keeps
    its title, its close button and its opt-out box in view: the message
    scrolls inside the toast."""
    context, page, _ = _open_phone_page(browser, harness, PHONE_UA)
    try:
        page.evaluate(
            """() => window.dispatchEvent(new MessageEvent('message', {data: {
              type: 'notification',
              id: 'long-notice',
              severity: 'warning',
              sticky: true,
              title: 'What the sandbox cannot prevent',
              message: Array.from({length: 60},
                (_, i) => '\\u2022 Limit number ' + i + ' of the sandbox.').join('\\n'),
              dontShowAgain: true,
            }}))"""
        )
        toast = '.kiss-notification[data-notification-id="long-notice"]'
        page.wait_for_selector(toast, state="visible", timeout=5000)
        box = page.evaluate(
            """(sel) => {
              const t = document.querySelector(sel);
              const m = t.querySelector('.kiss-notification-message');
              const r = t.getBoundingClientRect();
              const before = m.scrollTop;
              m.scrollTop = m.scrollHeight;
              return {
                overflowY: getComputedStyle(m).overflowY,
                scrolls: m.scrollHeight > m.clientHeight,
                moved: m.scrollTop > before,
                top: r.top, bottom: r.bottom, vh: window.innerHeight,
              };
            }""",
            toast,
        )
        assert box["overflowY"] == "auto"
        assert box["scrolls"] and box["moved"], box
        assert box["top"] >= 0 and box["bottom"] <= box["vh"], box
        assert page.locator(toast + " .kiss-notification-title").is_visible()
        assert page.locator(toast + " .kiss-notification-close").is_visible()
        assert page.locator(toast + " .kiss-notification-opt-out").is_visible()
    finally:
        context.close()
