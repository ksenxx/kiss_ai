# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: the last thing on an iPhone's screen follows its display corners.

``media/displayCorners.js`` (inlined in ``<head>`` by ``_build_html``) acts
only on a listed iPhone that runs the page from its Home Screen icon
(``navigator.standalone``).  Held upright, the page asks for the whole
screen (``viewport-fit=cover``) and ``<html>`` carries ``display-corners``.

The chat's composer ends on the switcher. The switcher ends above the
home indicator, inside the glass's corners. The strip that names the
machine, the working directory and the project spans the top edge of
the screen, far from those corners.

A file takes the whole screen above the switcher. Neither the
composer nor its buttons may appear over it, even on the first frame,
during a task, or when the phone turns sideways.  The task is a real
daemon task, which waits for a file the test writes: it runs in the chat
the page opens on, and ends while the file is shown.

Folded away by the user under a chat, the composer leaves one round
button: it floats over the lower right corner of the transcript, inside
the glass's corner and above the switcher. Folded away under a file it
leaves nothing over the file. The strip stays where it is through both.

Real ``RemoteAccessServer`` + headless Chromium made to look like the
phone: its screen size and pixel ratio, an iPhone user agent,
``navigator.standalone`` defined by an init script (only iOS has it) and
the home indicator's 34px bottom safe-area inset set through the DevTools
protocol.  What Chromium cannot show is WebKit's own answer to
``viewport-fit=cover``; the tests check that the page asks for it.
"""

from __future__ import annotations

import contextlib
import math
import threading
from collections.abc import Iterator
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import pytest

from kiss.tests.conftest import goto_retrying_network_change, mark_version_seen
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_history_running_section import _assert_live, _start_live_task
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
_BELOW_CARD = _HOME_INDICATOR_INSET + 44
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
# The strip over a chat: how far its box is from the left, right and
# top edge of the screen, the box of its line (the icon, the names
# and what parts them), and how far above the screen's bottom edge the
# composer under the chat ends.
_STRIP_JS = """() => {
  const strip = document.getElementById('top-strip');
  const box = strip.getBoundingClientRect();
  const line = Array.from(strip.children, el => el.getBoundingClientRect())
    .filter(rect => rect.width > 0);
  const composer = document.getElementById('input-area').getBoundingClientRect();
  return {
    edges: [box.left, innerWidth - box.right, box.top],
    line: {left: Math.min(...line.map(rect => rect.left)),
           right: Math.max(...line.map(rect => rect.right)),
           bottom: Math.max(...line.map(rect => rect.bottom))},
    composerEnd: innerHeight - composer.bottom,
  };
}"""
# A task of the chat in the tab starts or ends, as the daemon tells of it:
# for a task started while the phone shows a file, where it has no composer
# to start one with (and for test_remote_composer_button_gap).  The task
# the phone's own chat runs is a real one (``held_task``).
_TASK_JS = """([tabId, running]) => {
  const send = data => window.dispatchEvent(new MessageEvent('message', {data}));
  send({type: 'status', running, tabId});
  if (!running) return;
  send({type: 'clear', tabId, chat_id: 'chat-' + tabId});
  send({type: 'prompt', text: 'Convert the files', tabId});
}"""
# Whether a task runs in the tab (none named: the tab on screen), as the page knows it.
_TAB_RUNS_JS = """tabId => {
  const api = window._testApi, id = tabId ?? api.getActiveTabId();
  return api.openTabs().some(tab => tab.id === id && tab.isRunning);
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
# The composer takes and gives its room in steps (main.js moveRow),
# and so does the row of the composer's text field where the composer
# keeps its row of buttons (main.css #input-wrap); the button of a
# phone's folded composer fades in once the composer has left
# (remote-codex.css).  The composer is at rest when none of the three
# is animated.
_COMPOSER_AT_REST_JS = """() => ['input-area', 'input-wrap', 'input-drawer-btn']
  .every(id => !document.getElementById(id).getAnimations().length)"""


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
    if not (0 <= x <= width and 0 <= y <= height):
        return False
    across = radius - min(x, width - x)
    down = y - (height - radius)
    return across <= 0 or down <= 0 or math.hypot(across, down) <= radius


@pytest.fixture
def held_task(harness) -> Iterator[tuple[Future[Any], Path]]:  # noqa: F811
    """A real daemon task that runs until the test writes its release file (or ends);
    a page opened meanwhile opens on its chat.  Returns the task and that file.
    (*harness* is the module's ``ExplorerHarness``: it has the ``work_dir`` and
    ``tmpdir`` that ``_start_live_task`` reads.)"""
    started = threading.Event()
    with contextlib.ExitStack() as stack:
        task, release = _start_live_task(
            stack, harness, "display corners: wait for the release file",
            "display-corners-chat", started,
        )
        assert started.wait(60), "the real daemon task must start"
        yield task, release
    # The daemon and its work dir are the module's: the next task waits anew.
    release.unlink(missing_ok=True)


def _open_phone(browser, harness, width, height, ratio, standalone, running=False):  # noqa: F811
    """The page as an iPhone with that screen shows it, held upright,
    its composer unfolded; returns ``(context, page)``.

    *running*: a task runs on the daemon, and the page is on its chat
    before the composer is unfolded.  A page moves to the chat of a
    running task while it launches, which folds the composer, and the
    tap that unfolds it ends the launch.
    """
    context = browser.new_context(
        ignore_https_errors=True,
        viewport={"width": width, "height": height},
        screen={"width": width, "height": height},
        device_scale_factor=ratio, is_mobile=True, has_touch=True, user_agent=_IPHONE_UA,
    )
    try:
        mark_version_seen(context)
        if standalone:
            context.add_init_script(_STANDALONE_JS)
        page = context.new_page()
        context.new_cdp_session(page).send(
            "Emulation.setSafeAreaInsetsOverride",
            {"insets": {"bottom": _HOME_INDICATOR_INSET}},
        )
        goto_retrying_network_change(page, harness.base_url + "/")
        page.wait_for_selector("body.remote-mobile #input-drawer-btn")
        if running:
            page.wait_for_function(_TAB_RUNS_JS, timeout=60000)
        if not page.locator("#task-input").is_visible():
            page.click("#input-drawer-btn")
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        # The strip over the chat names the machine and the working
        # directory once the daemon has told of them: its line is shown then.
        page.wait_for_function(
            "() => document.getElementById('chat-machine').options.length > 0"
            " && document.getElementById('chat-workdir').value !== ''"
            " && document.body.classList.contains('settings-known')",
            timeout=30000,
        )
        # The composer a phone starts without comes back in steps.
        page.wait_for_function(_COMPOSER_AT_REST_JS)
    except BaseException:
        context.close()
        raise
    return context, page


def _show_file(page) -> None:
    """Show a file in the chat's place, as the phone's user does: a
    swipe to the task info, then a tap on the file in its Explorer.
    The composer gives up its room in steps: return once it is at
    rest."""
    _dismiss_toasts(page)
    _swipe_left(_touch_session(page))
    _wait_screen(page, "info")
    _open_file_from_drawer(page, "feature.txt")
    page.wait_for_function(_COMPOSER_AT_REST_JS)


def _assert_folded_button_is_inside_the_glass(
    page, width: float, height: float, radius: float
) -> None:
    """Fold the composer on screen away by its button and check what
    stays: the strip along the top of the screen as it was, and one
    round button, 16px from the right edge of the screen and 8px above
    the switcher, inside the corner of a display of that *width* and
    *height* whose corners have that *radius*; then bring the composer
    back by the same button."""
    strip = page.evaluate(_STRIP_JS)
    page.click("#input-drawer-btn")
    # Folded, the composer's area has no height: it is in the page, not on show.
    page.wait_for_selector("#input-area.drawer-folded", state="attached")
    # It leaves in steps, and comes back in steps.
    page.wait_for_function(_COMPOSER_AT_REST_JS)
    alone = page.evaluate(_FOLD_BUTTON_JS)
    assert alone["shown"] == ["input-drawer-btn"], alone
    assert page.evaluate(_STRIP_JS) == strip
    assert width - alone["right"] == pytest.approx(16, abs=0.01), alone
    assert height - alone["bottom"] == pytest.approx(_BELOW_CARD + 8, abs=0.01), alone
    assert _inside_display_corner(alone, width, height, radius), alone
    page.click("#input-drawer-btn")
    page.wait_for_selector("#input-area:not(.drawer-collapsed)")
    page.wait_for_function(_COMPOSER_AT_REST_JS)


def _assert_composer_on_switcher_and_strip_at_top(page, height: float) -> dict:
    """Check the composer ends on the switcher, with the home indicator
    below the switcher, and the strip spans the top edge of the screen
    with its line inside it."""
    nav = page.locator("#phone-nav").bounding_box()
    assert nav["y"] == height - _BELOW_CARD and nav["height"] == 44, nav
    strip = dict(page.evaluate(_STRIP_JS))
    assert strip["edges"] == [0, 0, 0], strip
    assert strip["composerEnd"] == pytest.approx(_BELOW_CARD, abs=0.01), strip
    box = page.locator("#top-strip").bounding_box()
    assert 0 < strip["line"]["bottom"] <= box["height"], (strip, box)
    return strip


@pytest.mark.parametrize(
    ("width", "height", "ratio", "radius"),
    [(402, 874, 3, 62), (414, 896, 2, 41.5)],
    ids=["iphone-17", "iphone-11"],
)
def test_composer_follows_display_corners_of_home_screen_app(
    browser, harness, held_task, width, height, ratio, radius  # noqa: F811
):
    """Chat controls stay inside the glass, and never appear over a file:
    not while the chat's task runs, nor once it has ended."""
    task, release = held_task
    context, page = _open_phone(
        browser, harness, width, height, ratio, standalone=True, running=True
    )
    try:
        _assert_live(task)
        page.wait_for_selector("#stop-btn", state="visible", timeout=60000)
        # The composer ends on the switcher, inside the glass's corners,
        # and has its ordinary corners. The strip spans the top edge.
        chat = page.evaluate(_GEOMETRY_JS)
        assert chat["follows"] is True, chat
        assert chat["viewport"].endswith(",viewport-fit=cover"), chat
        assert chat["low"] == chat["top"], chat
        strip = _assert_composer_on_switcher_and_strip_at_top(page, height)
        composer = page.locator("#input-area").bounding_box()
        for x in (composer["x"], composer["x"] + composer["width"]):
            assert _inside_glass(
                x, composer["y"] + composer["height"], width, height, radius), composer
        chat_tab = page.evaluate("window._testApi.getActiveTabId()")

        # The user folds the composer away: the strip stays, and the
        # button that is left floats above the switcher.
        _assert_folded_button_is_inside_the_glass(page, width, height, radius)
        assert page.evaluate(_GEOMETRY_JS) == chat
        assert _assert_composer_on_switcher_and_strip_at_top(page, height) == strip

        # Watch the transition as well as the steady state.
        page.evaluate("""() => {
          window.exposedControls = [];
          function check() {
            if (document.getElementById('content-tab-area')?.offsetHeight) {
              const shown = document.querySelectorAll('#input-area :is(button, textarea)');
              for (const el of shown) if (el.offsetWidth) window.exposedControls.push(el.id);
            }
            requestAnimationFrame(check);
          }
          requestAnimationFrame(check);
        }""")
        _show_file(page)
        assert page.evaluate(_STRIP_JS)["line"] == strip["line"]
        # The chat's task runs still, and then ends: nothing of the
        # composer shows over the file in either state.
        running = page.evaluate(_GEOMETRY_JS)
        assert running["height"] == 0 and page.evaluate(_FOLD_BUTTON_JS)["shown"] == [], running
        _assert_live(task)
        release.touch()
        task.result(timeout=120)
        page.wait_for_function(f"tab => !({_TAB_RUNS_JS})(tab)", arg=chat_tab, timeout=60000)
        upright = page.evaluate(_GEOMETRY_JS)
        assert upright["follows"] is True, upright
        assert upright["viewport"].endswith(",viewport-fit=cover"), upright
        assert upright["height"] == 0 and page.evaluate(_FOLD_BUTTON_JS)["shown"] == []
        # Nor does a task that starts in the chat while the file is shown.
        page.evaluate(_TASK_JS, [chat_tab, True])
        assert page.evaluate(_FOLD_BUTTON_JS)["shown"] == []
        page.evaluate(_TASK_JS, [chat_tab, False])

        page.set_viewport_size({"width": height, "height": width})
        page.wait_for_function(f"() => !({_FOLLOWS_JS})()")
        sideways = page.evaluate(_GEOMETRY_JS)
        assert sideways["viewport"] + ",viewport-fit=cover" == upright["viewport"], sideways
        assert sideways["height"] == 0 and page.evaluate(_FOLD_BUTTON_JS)["shown"] == []

        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function(_FOLLOWS_JS)
        assert page.evaluate(_GEOMETRY_JS) == upright

        assert page.evaluate("window.exposedControls") == []
        bottom = page.locator("#content-tab-area").evaluate(
            "el => el.getBoundingClientRect().bottom"
        )
        assert height - bottom == pytest.approx(_BELOW_CARD, abs=0.01)
    finally:
        context.close()


@pytest.mark.parametrize(
    ("width", "height", "standalone"),
    [(402, 874, False), (360, 800, True)],
    ids=["browser-tab", "unlisted-screen"],
)
def test_page_is_left_alone_elsewhere(browser, harness, width, height, standalone):  # noqa: F811
    """A browser tab and an unlisted screen also keep the composer in chats only."""
    context, page = _open_phone(browser, harness, width, height, 3, standalone)
    try:
        seen = page.evaluate(_GEOMETRY_JS)
        assert seen["follows"] is False, seen
        assert "viewport-fit" not in seen["viewport"], seen
        assert seen["low"] == seen["top"], seen
        assert seen["bottom"] >= _BELOW_CARD, seen
        strip = _assert_composer_on_switcher_and_strip_at_top(page, height)

        _show_file(page)
        assert page.evaluate(_STRIP_JS)["line"] == strip["line"]
        under_file = page.evaluate(_GEOMETRY_JS)
        assert under_file["follows"] is False, under_file
        assert under_file["height"] == 0 and page.evaluate(_FOLD_BUTTON_JS)["shown"] == []
        bottom = page.locator("#content-tab-area").evaluate(
            "el => el.getBoundingClientRect().bottom"
        )
        assert height - bottom == pytest.approx(_BELOW_CARD, abs=0.01)
    finally:
        context.close()
