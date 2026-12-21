# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: the last thing on an iPhone's screen follows its display corners.

``media/displayCorners.js`` (inlined in ``<head>`` by ``_build_html``) acts
only on a listed iPhone that runs the page from its Home Screen icon
(``navigator.standalone``).  Held upright, the page asks for the whole
screen (``viewport-fit=cover``) and ``<html>`` carries ``display-corners``.

Under a chat the strip along the bottom of the window is the last thing
on the screen: a band from edge to edge whose line of names ends above
the home indicator, inside the glass's corners.  The composer above it
is the ordinary one.

While a file is shown in the chat's place the strip is gone and the
composer, which is its button row there, is the last thing:
``remote-codex.css`` then keeps ONE gap between the composer box and the
left, right and bottom edge of the glass and rounds the box's bottom
corners by the display's radius less that gap, so the two curves share a
centre.  Held sideways, in a browser tab or on a screen that is not
listed, the page is left as it was.  The box keeps its corners while a
task of the chat runs.

Folded away by the user under a chat, the composer leaves one round
button and the strip goes with it: the button floats over the lower
right corner of the transcript, inside the glass's corner and above the
home indicator.  Folded away under a file it leaves nothing over the
file, which ends above the home indicator.

Real ``RemoteAccessServer`` + headless Chromium made to look like the
phone: its screen size and pixel ratio, an iPhone user agent,
``navigator.standalone`` defined by an init script (only iOS has it) and
the home indicator's 34px bottom safe-area inset set through the DevTools
protocol.  What Chromium cannot show is WebKit's own answer to
``viewport-fit=cover``; the tests check that the page asks for it.
"""

from __future__ import annotations

import math

import pytest

from kiss.tests.conftest import goto_retrying_network_change, mark_version_seen
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_mobile_swipe_screens import (
    _open_file_from_drawer,
    _swipe_left,
    _touch_session,
    _wait_screen,
)
from kiss.tests.webapp.test_phone_machine_dropdown import _IPHONE_UA
from kiss.tests.webapp.test_workspace_sections import (
    browser,  # noqa: F401  (module fixture used by param name)
)

_HOME_INDICATOR_INSET = 34
_STANDALONE_JS = (
    "Object.defineProperty(Navigator.prototype, 'standalone', {get() { return true; }});"
)
_FOLLOWS_JS = "() => document.documentElement.classList.contains('display-corners')"
_GEOMETRY_JS = """() => {
  const box = document.getElementById('input-container');
  const style = getComputedStyle(box);
  const rect = box.getBoundingClientRect();
  const footer = document.getElementById('input-footer').getBoundingClientRect();
  return {
    viewport: document.querySelector('meta[name=viewport]').content,
    follows: document.documentElement.classList.contains('display-corners'),
    left: rect.left,
    right: innerWidth - rect.right,
    bottom: innerHeight - rect.bottom,
    height: rect.height,
    top: [parseFloat(style.borderTopLeftRadius), parseFloat(style.borderTopRightRadius)],
    low: [parseFloat(style.borderBottomLeftRadius), parseFloat(style.borderBottomRightRadius)],
    footerAbove: innerHeight - footer.bottom,
  };
}"""
# The strip under a chat: how far its box is from the left, right and
# bottom edge of the screen, the box of its line (the icon, the names
# and what parts them) and how far under the composer it begins.
_STRIP_JS = """() => {
  const strip = document.getElementById('bottom-strip');
  const box = strip.getBoundingClientRect();
  const line = Array.from(strip.children, el => el.getBoundingClientRect())
    .filter(rect => rect.width > 0);
  const composer = document.getElementById('input-area').getBoundingClientRect();
  return {
    edges: [box.left, innerWidth - box.right, innerHeight - box.bottom],
    line: {left: Math.min(...line.map(rect => rect.left)),
           right: Math.max(...line.map(rect => rect.right)),
           bottom: Math.max(...line.map(rect => rect.bottom))},
    underComposer: box.top - composer.bottom,
  };
}"""
# A task of the chat in the tab starts or ends, as the daemon tells of it.
_TASK_JS = """([tabId, running]) => {
  const send = data => window.dispatchEvent(new MessageEvent('message', {data}));
  send({type: 'status', running, tabId});
  if (!running) return;
  send({type: 'clear', tabId, chat_id: 'chat-' + tabId});
  send({type: 'prompt', text: 'Convert the files', tabId});
}"""
# The composer's controls that show, and the box of its fold button.
_FOLD_BUTTON_JS = """() => {
  const shown = Array.from(
    document.querySelectorAll('#input-area :is(button, textarea, select, input)'))
    .filter(el => el.checkVisibility({checkVisibilityCSS: true, checkOpacity: true})
      && el.getBoundingClientRect().width > 0);
  const r = document.getElementById('input-drawer-btn').getBoundingClientRect();
  return {shown: shown.map(el => el.id), left: r.left, top: r.top, right: r.right,
          bottom: r.bottom};
}"""


def _inside_display_corner(button: dict, width: float, height: float, radius: float) -> bool:
    """Whether the round *button* lies inside a display of that *width*
    and *height* whose two bottom corners have that *radius*."""
    own = (button["right"] - button["left"]) / 2
    centre = button["left"] + own
    across = radius - min(centre, width - centre)
    down = button["top"] + own - (height - radius)
    if across <= 0 or down <= 0:
        # Beside or above the arc: the display's straight edges bound it.
        return bool(button["left"] >= 0 and button["right"] <= width
                    and button["bottom"] <= height)
    return bool(math.hypot(across, down) + own <= radius)


def _inside_glass(x: float, y: float, width: float, height: float, radius: float) -> bool:
    """Whether the point lies inside a display of that *width* and
    *height* whose two bottom corners have that *radius*."""
    across = radius - min(x, width - x)
    down = y - (height - radius)
    return across <= 0 or down <= 0 or math.hypot(across, down) <= radius


def _open_phone(browser, harness, width, height, ratio, standalone):  # noqa: F811
    """The page as an iPhone with that screen shows it, held upright;
    returns ``(context, page)``."""
    context = browser.new_context(
        ignore_https_errors=True,
        viewport={"width": width, "height": height},
        screen={"width": width, "height": height},
        device_scale_factor=ratio, is_mobile=True, has_touch=True, user_agent=_IPHONE_UA,
    )
    mark_version_seen(context)
    if standalone:
        context.add_init_script(_STANDALONE_JS)
    page = context.new_page()
    context.new_cdp_session(page).send(
        "Emulation.setSafeAreaInsetsOverride", {"insets": {"bottom": _HOME_INDICATOR_INSET}}
    )
    goto_retrying_network_change(page, harness.base_url + "/")
    page.wait_for_selector("#task-input", state="visible", timeout=30000)
    # The strip under the chat names the machine and the working
    # directory once the daemon has told of them: its line is longer then.
    page.wait_for_function(
        "() => document.getElementById('chat-machine').options.length > 0"
        " && document.getElementById('chat-workdir').value !== ''",
        timeout=30000,
    )
    return context, page


def _show_file(page) -> None:
    """Show a file in the chat's place, as the phone's user does: a
    swipe to the task info, then a tap on the file in its Explorer."""
    _dismiss_toasts(page)
    _swipe_left(_touch_session(page))
    _wait_screen(page, "info")
    _open_file_from_drawer(page, "feature.txt")


def _assert_folded_button_is_inside_the_glass(
    page, width: float, height: float, radius: float
) -> None:
    """Fold the composer on screen away by its button and check what
    stays: no strip and one round button, 16px from the right edge of
    the screen and 8px above the home indicator, inside the corner of
    a display of that *width* and *height* whose corners have that
    *radius*; then bring the composer back by the same button."""
    page.click("#input-drawer-btn")
    # Folded, the composer's area has no height: it is in the page, not on show.
    page.wait_for_selector("#input-area.drawer-folded", state="attached")
    alone = page.evaluate(_FOLD_BUTTON_JS)
    assert alone["shown"] == ["input-drawer-btn"], alone
    assert not page.locator("#bottom-strip").is_visible()
    assert width - alone["right"] == pytest.approx(16, abs=0.01), alone
    assert height - alone["bottom"] == pytest.approx(_HOME_INDICATOR_INSET + 8, abs=0.01), alone
    assert _inside_display_corner(alone, width, height, radius), alone
    page.click("#input-drawer-btn")
    page.wait_for_selector("#input-area:not(.drawer-collapsed)")


def _assert_strip_is_last_on_screen(page, height: float) -> dict:
    """Check that the strip under the chat on screen is a band from edge
    to edge at the bottom of a screen of that *height*, right under the
    composer, and that its line ends above the home indicator; returns
    the ``_STRIP_JS`` measurement."""
    strip = dict(page.evaluate(_STRIP_JS))
    assert strip["edges"] == [0, 0, 0], strip
    assert strip["underComposer"] == pytest.approx(0, abs=0.01), strip
    assert height - strip["line"]["bottom"] >= _HOME_INDICATOR_INSET, strip
    return strip


@pytest.mark.parametrize(
    ("width", "height", "ratio", "radius"),
    [(402, 874, 3, 62), (414, 896, 2, 41.5)],
    ids=["iphone-17", "iphone-11"],
)
def test_composer_follows_display_corners_of_home_screen_app(
    browser, harness, width, height, ratio, radius  # noqa: F811
):
    """Upright, the strip under a chat lies inside the glass under an
    ordinary composer, and the box under a file is concentric with the
    glass; folded away under a chat, the composer is one button inside
    the glass's corner, and under a file nothing; sideways the box is
    ordinary."""
    context, page = _open_phone(browser, harness, width, height, ratio, standalone=True)
    try:
        # Under a chat the strip is the last thing on the screen.  Its
        # line ends above the home indicator and both ends of it are
        # inside the glass's corners; the composer above it has its
        # ordinary corners.
        chat = page.evaluate(_GEOMETRY_JS)
        assert chat["follows"] is True, chat
        assert chat["viewport"].endswith(",viewport-fit=cover"), chat
        assert chat["low"] == chat["top"], chat
        line = _assert_strip_is_last_on_screen(page, height)["line"]
        for x in (line["left"], line["right"]):
            assert _inside_glass(x, line["bottom"], width, height, radius), line
        chat_tab = page.evaluate("window._testApi.getActiveTabId()")

        # The user folds the composer away: the strip goes with it, and
        # the button that stays is the last thing on the screen.
        _assert_folded_button_is_inside_the_glass(page, width, height, radius)
        assert page.evaluate(_GEOMETRY_JS) == chat
        assert _assert_strip_is_last_on_screen(page, height)["line"] == line

        # A file is shown in the chat's place: the strip is gone and the
        # composer, its button row, is the last thing on the screen.
        _show_file(page)
        assert not page.locator("#bottom-strip").is_visible()
        upright = page.evaluate(_GEOMETRY_JS)
        assert upright["follows"] is True, upright
        assert upright["viewport"].endswith(",viewport-fit=cover"), upright
        gap = upright["left"]
        assert gap > 0, upright
        assert upright["right"] == pytest.approx(gap, abs=0.01), upright
        assert upright["bottom"] == pytest.approx(gap, abs=0.01), upright
        assert upright["low"] == pytest.approx([radius - gap] * 2, abs=0.01), upright
        assert upright["footerAbove"] >= _HOME_INDICATOR_INSET, upright

        # Only the button row shows under a file, and a task of the
        # chat adds Stop to it.  The box stays tall enough for its
        # corners (a lower box gets all its radii scaled down), and the
        # buttons stay above the home indicator.
        assert upright["height"] >= upright["low"][0] + upright["top"][0], upright
        page.evaluate(_TASK_JS, [chat_tab, True])
        page.wait_for_selector("#stop-btn", state="visible")
        running = page.evaluate(_GEOMETRY_JS)
        assert running["low"] == upright["low"], running
        assert running["height"] >= running["low"][0] + running["top"][0], running
        assert running["bottom"] == pytest.approx(gap, abs=0.01), running
        assert running["footerAbove"] >= _HOME_INDICATOR_INSET, running
        in_row = page.evaluate(_FOLD_BUTTON_JS)
        assert len(in_row["shown"]) > 1, in_row
        page.evaluate(_TASK_JS, [chat_tab, False])
        page.wait_for_selector("#stop-btn", state="hidden")

        page.set_viewport_size({"width": height, "height": width})
        page.wait_for_function(f"() => !({_FOLLOWS_JS})()")
        sideways = page.evaluate(_GEOMETRY_JS)
        assert sideways["viewport"] + ",viewport-fit=cover" == upright["viewport"], sideways
        assert sideways["low"] == sideways["top"] == upright["top"], sideways

        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function(_FOLLOWS_JS)
        assert page.evaluate(_GEOMETRY_JS) == upright

        # The user folds the composer away: the box goes with the row
        # and no button floats over the file, which ends above the
        # home indicator.
        page.click("#input-drawer-btn")
        page.wait_for_selector("#input-area.drawer-folded", state="attached")
        folded = page.evaluate(_GEOMETRY_JS)
        assert page.evaluate(_FOLD_BUTTON_JS)["shown"] == [] and folded["height"] == 0, folded
        assert folded["bottom"] == pytest.approx(_HOME_INDICATOR_INSET, abs=0.01), folded
    finally:
        context.close()


@pytest.mark.parametrize(
    ("width", "height", "standalone"),
    [(402, 874, False), (360, 800, True)],
    ids=["browser-tab", "unlisted-screen"],
)
def test_page_is_left_alone_elsewhere(browser, harness, width, height, standalone):  # noqa: F811
    """A browser tab and an unlisted screen keep the ordinary composer,
    which stays above the home indicator as a whole: over the strip
    under a chat, and as the last thing on the screen under a file."""
    context, page = _open_phone(browser, harness, width, height, 3, standalone)
    try:
        seen = page.evaluate(_GEOMETRY_JS)
        assert seen["follows"] is False, seen
        assert "viewport-fit" not in seen["viewport"], seen
        assert seen["low"] == seen["top"], seen
        assert seen["bottom"] >= _HOME_INDICATOR_INSET, seen
        _assert_strip_is_last_on_screen(page, height)

        _show_file(page)
        assert not page.locator("#bottom-strip").is_visible()
        under_file = page.evaluate(_GEOMETRY_JS)
        assert under_file["follows"] is False, under_file
        assert under_file["low"] == under_file["top"] == seen["top"], under_file
        assert under_file["bottom"] >= _HOME_INDICATOR_INSET, under_file
    finally:
        context.close()
