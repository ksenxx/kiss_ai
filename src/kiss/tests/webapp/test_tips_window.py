# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from other test modules
#   are used by param name)


"""Tests that stay behind from ``kiss.tests.webapp.test_tips_window``
(now ``kiss.tests.server.test_tips_window``): they assert on assets outside
kiss.core/kiss.agents.sorcar/kiss.server (e.g. the real
chat.html/main.js media content), so they keep their original
location while the server-only majority of the file moved to
tests/server.

The last four tests drive the real page in a REAL headless Chromium
(Playwright) against a REAL :class:`RemoteAccessServer` -- no mocks.
The tips (``media/tips.js``) are a region in the flow of the page, not
a window over it: a row at the top of the chat pane when the daemon opens
them at load, a box under the row of the Tips button inside the
Settings when the button opens them.  Nothing is a dialog, nothing
covers the page, and the composer takes typing meanwhile.  In a window
too short for them they shrink with the chat pane and scroll.  They come
and leave by a fade, and the rows of the Settings glide around them.
Under a finger each of their buttons takes a press over 44px each way.

The test of the welcome page opens the page of a daemon in a process
of its own (``daemon_page`` of ``test_history_failed_red_cross.py``),
in a browser that has not seen its tips: they open over the welcome
block of a new chat, which stays in sight under them.
"""


from __future__ import annotations

import functools
import json
import re
import time
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from playwright.sync_api import Browser, ConsoleMessage, Page, Route, expect

from kiss.core.config import machine_home
from kiss.server import web_server
from kiss.server.tips import TIPS_OPT_OUT_MARKER, read_tips
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.server.test_explorer_scm_commands import (
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_chat_presence import BEFORE_START_JS
from kiss.tests.webapp.test_history_failed_red_cross import daemon_page, open_window
from kiss.tests.webapp.test_remote_tricks_sheet_chat_pane import _ROW_AT_REST_JS
from kiss.tests.webapp.test_remote_webapp_script_load_recovery import (
    _PARSER_AWAITS_JS,
    _Held,
    _run_unless_network_churn,
    _stall_a_minute,
    _wait_for_commits,
)
from kiss.tests.webapp.test_welcome_logo_html import _AT_REST_JS
from kiss.tests.webapp.test_workspace_sections import (
    _open_page,
    _open_page_mobile,
    browser,  # noqa: F401  (module fixture used by param name)
)

_TIPS = "kiss-tips-panel"

_RECT_JS = "sel => document.querySelector(sel).getBoundingClientRect().toJSON()"

# The fill and text colour of parts of the open tips, each beside those
# of a box of the page painted with the theme tokens the part should
# follow: [fill, text] as the part draws it, then as the theme does.
_TIPS_COLORS_JS = """
async () => {
  const root = document.querySelector('kiss-tips-panel').shadowRoot;
  // A colour still in its transition is neither the old nor the new one.
  await Promise.all(root.getAnimations().map(a => a.finished));
  const parts = {
    '.tips-panel': ['--surface2', '--fg'],
    '.tips-icon': ['--hover-strong', '--icon'],
    '.tips-progress-bar': ['--fg', null],
    '.tips-next': ['--primary-bg', '--primary-fg'],
  };
  const colors = {};
  for (const [sel, [fill, text]] of Object.entries(parts)) {
    const probe = document.createElement('div');
    probe.style.background = 'var(' + fill + ')';
    if (text) probe.style.color = 'var(' + text + ')';
    document.body.appendChild(probe);
    const [s, p] = [getComputedStyle(root.querySelector(sel)), getComputedStyle(probe)];
    colors[sel] = [
      [s.backgroundColor, text ? s.color : null],
      [p.backgroundColor, text ? p.color : null],
    ];
    probe.remove();
  }
  return colors;
}
"""
# The class of ``<body>`` on the light palette, and whether the view
# transition that shows a change of palette has ended.
_LIGHT_THEME = re.compile(r"\blight-theme\b")
_REVEAL_OVER_JS = "() => !document.documentElement.matches(':active-view-transition')"

# What would make the tips a dialog over the page, in the page and in
# their shadow root: an element on screen that is a dialog or says it
# is modal, or a positioned box as large as the window.  The page's own
# full-window boxes are in the list with the tips closed as well, so the
# test compares the list with the tips open against the one without.
_OVER_THE_PAGE_JS = """
() => {
  const tips = document.querySelector('kiss-tips-panel');
  const all = [...document.querySelectorAll('*')];
  if (tips) all.push(...tips.shadowRoot.querySelectorAll('*'));
  const name = el => el.tagName.toLowerCase() + (el.id ? '#' + el.id : '')
    + (typeof el.className === 'string' && el.className
      ? '.' + el.className.trim().split(/\\s+/).join('.') : '');
  const found = [];
  for (const el of all) {
    if (!el.checkVisibility({checkVisibilityCSS: true})) continue;
    if (el.matches('dialog, [role="dialog"], [role="alertdialog"], [aria-modal="true"]'))
      found.push('dialog: ' + name(el));
    const position = getComputedStyle(el).position;
    const box = el.getBoundingClientRect();
    if ((position === 'fixed' || position === 'absolute')
        && box.width >= innerWidth * 0.9 && box.height >= innerHeight * 0.9)
      found.push('covers the page: ' + name(el));
  }
  return found;
}
"""

# The open tips as the test reads them: where they are, their box, what
# they say they are, the state of their button and where the focus is.
_TIPS_STATE_JS = """
() => {
  const btn = document.getElementById('tips-btn');
  const tips = document.querySelector('kiss-tips-panel');
  const expanded = btn.getAttribute('aria-expanded');
  if (!tips) return {open: false, expanded};
  const region = tips.shadowRoot.querySelector('.tips-panel');
  const focused = tips.shadowRoot.activeElement;
  const row = btn.closest('.config-update-row');
  return {
    open: true,
    expanded,
    controlled: btn.getAttribute('aria-controls') === tips.id,
    host: tips.parentElement.id,
    inSettings: document.getElementById('settings-panel').contains(tips),
    box: tips.getBoundingClientRect().toJSON(),
    row: row.getBoundingClientRect().toJSON(),
    gaps: [getComputedStyle(row).marginBottom, getComputedStyle(tips).marginBottom],
    role: region.getAttribute('role'),
    label: region.getAttribute('aria-label'),
    positions: [getComputedStyle(tips).position, getComputedStyle(region).position],
    counter: tips.shadowRoot.querySelector('.tips-counter').textContent,
    focusInside: document.activeElement === tips,
    focused: focused ? focused.className : '',
  };
}
"""


# The region of the open tips as a scroller: its box, how far it still
# scrolls, how many lines of the tip's text its body shows (its height
# without the padding) and the boxes of its header and of Next.
_TIPS_SCROLL_JS = """
() => {
  const root = document.querySelector('kiss-tips-panel').shadowRoot;
  const region = root.querySelector('.tips-panel');
  const body = root.querySelector('.tips-body');
  const style = getComputedStyle(body);
  const box = el => el.getBoundingClientRect().toJSON();
  return {
    region: box(region),
    toScroll: region.scrollHeight - region.clientHeight - region.scrollTop,
    lines: (body.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom))
      / parseFloat(style.lineHeight),
    header: box(root.querySelector('.tips-header')),
    next: box(root.querySelector('.tips-next')),
  };
}
"""


@contextmanager
def _tips_due() -> Iterator[None]:
    """Have the daemon open the tips in the pages that load meanwhile.

    The test session opts out of the tips (``tests/conftest.py`` writes
    the marker in its ``$KISS_HOME``): the marker is lifted for the
    block and put back for the tests that follow.
    """
    marker = machine_home() / TIPS_OPT_OUT_MARKER
    opted_out = marker.read_text()
    marker.unlink()
    try:
        yield
    finally:
        marker.write_text(opted_out)


def _open_page_once_with_tips(browser, harness, phone: bool = False):
    """``_open_page`` on a page load for which the daemon opens the tips (``_tips_due``).

    *phone* opens a touch phone's page instead of the desktop's.
    """
    with _tips_due():
        if phone:
            return _open_page_mobile(browser, harness, phone=True)
        return _open_page(browser, harness)


def _rect(page, selector: str) -> dict:
    """The viewport box of the first element that matches *selector*."""
    return dict(page.evaluate(_RECT_JS, selector))


def _tips_state(page) -> dict:
    """The tips of *page* as ``_TIPS_STATE_JS`` reads them (``open`` says whether they show)."""
    return dict(page.evaluate(_TIPS_STATE_JS))


def _wait_tips(page, shown: bool) -> dict:
    """Wait until the tips of *page* show (or are gone) and return their state."""
    page.wait_for_selector(_TIPS, state="attached" if shown else "detached", timeout=15000)
    return _tips_state(page)


def _wait_startup_focus(page) -> None:
    """Wait until the daemon's start-up focus of the composer has passed.

    The daemon answers the page's ``ready`` with ``focusInput``, after
    the config reply ``_open_page`` waits for, and ``main.js``
    (``focusInputWithRetry``) focuses the composer at once and again
    100 ms and 300 ms later, taking the focus from any button that holds
    it then.  Nothing else focuses the composer of an untouched page, so
    the keys the test presses inside the tips do not race with that once
    the composer has the focus and a later 400 ms timer of the page has
    fired.
    """
    page.wait_for_function(
        "document.activeElement === document.getElementById('task-input')", timeout=15000,
    )
    page.evaluate("() => new Promise(resolve => setTimeout(resolve, 400))")


def _type_in_composer(page, text: str) -> None:
    """Click the composer of *page*, type *text* over what it holds, and check it arrived."""
    composer = page.locator("#task-input")
    composer.click()
    composer.fill("")
    page.keyboard.type(text)
    assert composer.input_value() == text, "the composer must take typing beside the tips"


class TestTipsInRemoteHtml(unittest.TestCase):
    """``web_server._build_html`` wires the tips surface into the page."""

    def test_html_injects_tips_config_and_script(self) -> None:
        """The served page defines ``window.__TIPS__`` and loads
        ``tips.js`` with a content-hash cache-buster; no ``{{TIPS...}}``
        placeholder survives substitution."""
        html = web_server._build_html()  # type: ignore[attr-defined]
        m = re.search(r"window\.__TIPS__\s*=\s*(\{.*?\});</script>", html)
        self.assertIsNotNone(m, "window.__TIPS__ must be defined")
        assert m is not None
        cfg = json.loads(m.group(1).replace("<\\/", "</"))
        self.assertEqual(sorted(cfg), ["optOut", "show", "tips", "version"])
        # The test session's $KISS_HOME carries the TIPS_DISABLED opt-out
        # (conftest), so the page must not auto-open; the per-version
        # auto-open itself is covered by tests/server/test_tips_window.py.
        self.assertFalse(cfg["show"], "a persisted opt-out holds on the remote page")
        self.assertTrue(cfg["optOut"], "the page carries the persisted opt-out")
        self.assertEqual(cfg["version"], web_server._read_version())  # type: ignore[attr-defined]
        self.assertEqual(cfg["tips"], read_tips())
        self.assertRegex(html, r'src="/media/tips\.js\?v=[0-9a-f]{16}"')
        self.assertNotIn("{{TIPS", html)


class TestReadTips(unittest.TestCase):
    """``read_tips`` against the real bundled ``src/kiss/TIPS.md``.

    Reads the actual package data file (outside the server layer), so it
    lives here rather than in ``kiss.tests.server.test_tips_window``.
    """

    def test_bundled_tips_md_yields_tips(self) -> None:
        """The bundled ``src/kiss/TIPS.md`` produces non-empty tips."""
        tips = read_tips()
        self.assertGreater(len(tips), 0)
        for tip in tips:
            self.assertTrue(tip.strip())


def test_tips_open_in_the_flow_of_the_page_where_they_were_asked_for(browser, harness):
    """The daemon's tips are a row between the top of the chat pane and
    the transcript, the button's tips a box under its row inside the
    Settings; neither is a dialog or covers the page, the composer takes
    typing beside both, Escape and the arrows are theirs only inside
    them, and the tips unfolded in the Settings fold with them."""
    total = len(read_tips())
    assert total >= 2, "the bundled tips must page"
    context, page, _ = _open_page_once_with_tips(browser, harness)
    try:
        # ---- Opened at load by the daemon: a row at the top of the chat
        # pane, which starts under the row of the panes' grips.
        _wait_tips(page, shown=True)
        _wait_startup_focus(page)
        # A page that was drawn before the tips came gives their row its
        # room in steps (main.js moveRow): the page is read once the row
        # is at rest.
        page.wait_for_function(_ROW_AT_REST_JS, arg="chat-panels")
        tips = _tips_state(page)
        box = tips["box"]
        pane_top = _rect(page, '.pane-grip[data-pane="chat"]')["bottom"]
        transcript = _rect(page, "#output")
        assert tips["host"] == "chat-panels"
        assert pane_top <= box["top"] + 1, f"under the pane's top: {pane_top} vs {box}"
        assert box["bottom"] <= transcript["top"] + 1, (
            f"above the transcript: {box} vs {transcript}"
        )
        assert transcript["left"] - 1 <= box["left"] and box["right"] <= transcript["right"] + 1, (
            f"in the chat pane's column: {box} vs {transcript}"
        )
        assert box["width"] > 300 and 100 < box["height"] <= 450, (
            f"a usable box, at most half the window: {box}"
        )
        assert transcript["height"] >= 90, f"the transcript keeps a strip of its own: {transcript}"
        # A box of its own in the pane, clear of the pane's edges and of
        # the transcript: the page's reset of every margin (main.css
        # ``*``) does not flatten the row's.  The row is the pane's first.
        pane = _rect(page, "#chat-panels")
        assert pane["top"] == pytest.approx(pane_top, abs=1), f"{pane} vs {pane_top}"
        assert box["top"] - pane_top >= 8 and transcript["top"] - box["bottom"] >= 8, (
            f"clear of the pane's top and of the transcript: {pane_top} vs {box} vs {transcript}"
        )
        assert box["left"] - pane["left"] >= 8 and pane["right"] - box["right"] >= 8, (
            f"clear of the pane's edges: {box} vs {pane}"
        )
        assert (tips["role"], tips["label"]) == ("region", "Tips")
        assert tips["positions"] == ["static", "static"], "in the flow of the page"
        assert not tips["focusInside"], "the daemon's tips leave the focus to the composer"
        assert tips["expanded"] == "true" and tips["controlled"], "the Tips button says they show"
        over_the_page = page.evaluate(_OVER_THE_PAGE_JS)
        assert not any("tips" in found for found in over_the_page), over_the_page
        # The composer takes typing, and the keys pressed there are its
        # own: the arrow moves its caret, Escape closes no tips.
        _type_in_composer(page, "helo")
        page.keyboard.press("ArrowLeft")
        page.keyboard.type("l")
        assert page.locator("#task-input").input_value() == "hello"
        page.keyboard.press("Escape")
        tips = _tips_state(page)
        assert tips["open"] and tips["counter"] == f"1 / {total}", tips
        # Inside them the arrows page and Escape closes; the transcript
        # takes the room back and the page is as it was without them.
        page.locator(f"{_TIPS} .tips-next").click()
        paged = _tips_state(page)
        assert paged["counter"] == f"2 / {total}"
        # A longer or shorter tip moves nothing: the region keeps its box.
        assert paged["box"] == pytest.approx(box, abs=0.5), f"{paged['box']} vs {box}"
        # The tips are painted from the theme, in both themes: the
        # region, its neutral icon and progress bar, its Next button
        # (with the pointer off it: a hovered button shows its hover fill).
        page.mouse.move(0, 0)
        light = page.evaluate(_TIPS_COLORS_JS)
        # A press on the theme button brings the other palette inside a
        # view transition (main.js revealRemoteTheme): the colours are
        # read once it is on the page, and the test goes on once its
        # reveal has ended.
        body = page.locator("body")
        page.evaluate("() => document.getElementById('theme-btn').click()")
        expect(body).not_to_have_class(_LIGHT_THEME)
        page.wait_for_function(_REVEAL_OVER_JS)
        dark = page.evaluate(_TIPS_COLORS_JS)
        page.evaluate("() => document.getElementById('theme-btn').click()")
        expect(body).to_have_class(_LIGHT_THEME)
        page.wait_for_function(_REVEAL_OVER_JS)
        for colors in (light, dark):
            for part, (drawn, theme) in colors.items():
                assert drawn == theme, (part, colors)
        assert light[".tips-panel"] != dark[".tips-panel"], (light, dark)
        page.keyboard.press("ArrowLeft")
        assert _tips_state(page)["counter"] == f"1 / {total}"
        # Escape right after the press that makes them fill the window
        # is the window's, as it is a frame later: they go back and stay.
        page.locator(f"{_TIPS} .kiss-expand-btn").focus()
        page.keyboard.press("Enter")
        page.keyboard.press("Escape")
        page.wait_for_function("() => !document.querySelector('[data-leaving]')")
        tips = _tips_state(page)
        assert tips["open"] and tips["counter"] == f"1 / {total}", tips
        assert page.evaluate("window.PanelExpand.expanded()") is None
        page.keyboard.press("Escape")
        tips = _wait_tips(page, shown=False)
        assert tips["expanded"] == "false"
        # The row gives the room back in steps: the page is read once it has.
        page.wait_for_function(_ROW_AT_REST_JS, arg="chat-panels")
        assert _rect(page, "#chat-panels")["height"] == 0, "the empty host takes no room"
        assert _rect(page, "#output")["top"] <= transcript["top"] - box["height"]
        assert page.evaluate(_OVER_THE_PAGE_JS) == over_the_page, "the tips added no layer"

        # ---- Opened by the Tips button: a box under its row, in the Settings.
        page.locator("#settings-row").click()
        page.wait_for_selector("#settings-panel.open", state="visible", timeout=5000)
        over_the_page = page.evaluate(_OVER_THE_PAGE_JS)
        page.locator("#tips-btn").click()
        _wait_tips(page, shown=True)
        # The tips fade in and glide into view with their row: the page
        # is read once they rest.
        page.wait_for_function(f"() => !document.querySelector('{_TIPS}').getAnimations().length")
        tips = _tips_state(page)
        box, row = tips["box"], tips["row"]
        settings = _rect(page, "#settings-panel")
        assert tips["inSettings"], "the tips are part of the Settings panel"
        assert 0 <= box["top"] - row["bottom"] <= 16, (
            f"right under the button's row: {row} vs {box}"
        )
        assert box["left"] == pytest.approx(row["left"], abs=1), f"{row} vs {box}"
        assert box["width"] == pytest.approx(row["width"], abs=1), (
            f"as wide as the row: {row} vs {box}"
        )
        # What follows them (the question a button of the row asks, the
        # divider) is as far from them as it was from the row.
        assert tips["gaps"][0] == tips["gaps"][1] != "0px", tips["gaps"]
        assert settings["top"] <= box["top"] and box["bottom"] <= settings["bottom"] + 1, (
            f"all of the tips are in view inside the Settings panel: {box} vs {settings}"
        )
        assert settings["left"] <= box["left"] and box["right"] <= settings["right"], (
            f"{box} vs {settings}"
        )
        assert tips["positions"] == ["static", "static"], "in the flow of the Settings"
        assert tips["expanded"] == "true" and tips["controlled"]
        assert tips["focusInside"] and tips["focused"] == "tips-close", (
            "the press moves the focus into the tips"
        )
        assert page.evaluate(_OVER_THE_PAGE_JS) == over_the_page, "the tips added no layer"
        # The page beside them stays in use: the composer takes typing,
        # and neither the tips nor the Settings close for it.
        _type_in_composer(page, "typed beside the tips")
        assert _tips_state(page)["open"]
        assert page.locator("#settings-panel.open").count() == 1
        # Escape inside the tips closes them and nothing else: the
        # Settings stay, and the focus is back on the button.
        page.locator(f"{_TIPS} .tips-next").click()
        page.keyboard.press("Escape")
        tips = _wait_tips(page, shown=False)
        assert tips["expanded"] == "false"
        assert page.locator("#settings-panel.open").count() == 1, "the Settings stay open"
        assert page.evaluate("document.activeElement.id") == "tips-btn"
        # The button toggles them, and they fold with the Settings: the
        # Settings reopen with no tips and a button that says so.
        page.locator("#tips-btn").click()
        assert _wait_tips(page, shown=True)["expanded"] == "true"
        page.locator("#tips-btn").click()
        assert _wait_tips(page, shown=False)["expanded"] == "false"
        page.locator("#tips-btn").click()
        _wait_tips(page, shown=True)
        page.locator("#settings-row").click()
        page.wait_for_selector("#settings-panel:not(.open)", state="attached", timeout=5000)
        _wait_tips(page, shown=False)
        page.locator("#settings-row").click()
        page.wait_for_selector("#settings-panel.open", state="visible", timeout=5000)
        assert _tips_state(page) == {"open": False, "expanded": "false"}
    finally:
        context.close()


# Apply a tips config of a version the profile has not seen, as the
# daemon's `tipsData` does.
_APPLY_JS = """version => window.__kissApplyTipsConfig(
  {tips: ['one', 'two'], show: true, version, optOut: false})"""
# Notes on the window that the daemon's `tipsData` bootstrap reached
# the page (media/transport.js delivers every event as a `message`):
# a bootstrap applied after the test's version would replace it.
_NOTE_TIPS_DATA_JS = """
window.addEventListener('message', event => {
  if (event.data && event.data.type === 'tipsData') window.__tipsData = true;
});
"""
# Takes the windows' lock and keeps it until `window.__releaseTips()`.
_HOLD_TIPS_LOCK_JS = """
() => {
  navigator.locks.request('kiss-tips-auto-open',
    () => new Promise(release => { window.__releaseTips = release; }))
    .catch(error => { window.__tipsLockError = String(error); });
}
"""
_PENDING_TIPS_LOCKS_JS = """
async () => (await navigator.locks.query()).pending
  .filter(lock => lock.name === 'kiss-tips-auto-open').length
"""
# Asks for the windows' lock and notes its grant: whoever asked for it
# before has had it by then, and has opened the tips or left them.
_NOTE_TIPS_LOCK_GRANT_JS = """
() => {
  navigator.locks.request('kiss-tips-auto-open',
    () => { window.__tipsDone = true; })
    .catch(error => { window.__tipsLockError = String(error); });
}
"""


def test_two_windows_given_a_new_version_at_once_open_its_tips_in_one(browser, harness):
    """The tips of a version open once per browser profile: two windows
    (each in its own renderer) both waiting for the lock when handed the
    same new version open them in one of the two, not in both."""
    context, _, _ = _open_page(browser, harness)
    try:
        context.add_init_script(_NOTE_TIPS_DATA_JS)
        windows = [context.new_page(), context.new_page()]
        for window in windows:
            goto_retrying_network_change(window, harness.base_url + "/")
            window.wait_for_function("window.__tipsData === true", timeout=30000)
        holder = windows[0]
        try:
            # evaluate has no timeout for returned promises: poll explicit state instead.
            holder.evaluate(_HOLD_TIPS_LOCK_JS)
            holder.wait_for_function(
                "() => Boolean(window.__releaseTips || window.__tipsLockError)", timeout=10000,
            )
            assert holder.evaluate("window.__tipsLockError") is None
            for window in windows:
                window.evaluate(_APPLY_JS, "9.9.9")
            holder.wait_for_function(
                f"({_PENDING_TIPS_LOCKS_JS})().then(n => n === 2)", timeout=10000,
            )
            assert [w.locator(_TIPS).count() for w in windows] == [0, 0]
            # Granted after both windows' requests: their checks have run.
            holder.evaluate(_NOTE_TIPS_LOCK_GRANT_JS)
            holder.evaluate("() => { window.__releaseTips(); }")
            holder.wait_for_function(
                "window.__tipsDone || window.__tipsLockError", timeout=10000,
            )
            assert holder.evaluate("window.__tipsLockError") is None
            opened = [w.locator(_TIPS).count() for w in windows]
            assert sorted(opened) == [0, 1], f"tips opened in {opened}"
        finally:
            holder.evaluate("() => { window.__releaseTips?.(); }")
    finally:
        context.close()


# A frame of the page with no site data of its own (a sandboxed frame:
# an opaque origin, where storage and the Web Locks API refuse, as on a
# page whose cookies are blocked) running the page's own tips scripts.
_STORAGELESS_FRAME_JS = """
() => {
  const src = name => document.querySelector(`script[src*="/${name}"]`).src;
  const frame = document.createElement('iframe');
  frame.name = 'storageless';
  frame.setAttribute('sandbox', 'allow-scripts');
  frame.srcdoc = ['marked', 'panelCopy.js', 'tips.js']
    .map(name => `<script src="${src(name)}"></` + 'script>').join('');
  document.body.appendChild(frame);
}
"""


def test_tips_of_a_version_open_once_where_site_data_is_blocked(browser, harness):
    """Where the browser keeps no site data for the page, the lock that
    makes the windows take turns is refused: the tips of a new version
    still open, once (the page itself remembers the version shown)."""
    context, page, _ = _open_page(browser, harness)
    try:
        page.evaluate(_STORAGELESS_FRAME_JS)
        frame = page.locator("iframe[name=storageless]").element_handle().content_frame()
        assert frame is not None
        frame.wait_for_function(
            "typeof window.__kissApplyTipsConfig === 'function'", timeout=15000,
        )
        assert frame.evaluate(
            "navigator.locks.request('probe', () => 0).then(() => 'granted', e => e.name)"
        ) == "SecurityError"
        apply = ("() => window.__kissApplyTipsConfig("
                 "{tips: ['one', 'two'], show: true, version: '9.9.9', optOut: false})")
        frame.evaluate(apply)
        frame.wait_for_selector(_TIPS)
        frame.evaluate("() => document.querySelector('kiss-tips-panel').close()")
        frame.evaluate(apply)
        page.wait_for_timeout(300)
        assert frame.locator(_TIPS).count() == 0, "the version shown opens once"
    finally:
        context.close()


class _FirstDocumentWaits(_Held):
    """Leaves the first document's request of the asset unanswered; a later one gets its asset."""

    def reset(self) -> None:
        """Forget every request seen so far, the unanswered one too, and what the page said."""
        super().reset()
        self.unanswered: list[Route] = []
        self.said: list[str] = []

    def route(self, route: Route) -> None:
        self.asset_requests += 1
        if self.documents == 1:
            self.unanswered.append(route)
        else:
            route.continue_()

    def hear(self, message: ConsoleMessage) -> None:
        """Keep what the page says on its console."""
        self.said.append(message.text)


def _fail_the_script(page: Page, loads: _FirstDocumentWaits) -> None:
    """The script the first document waits for fails, as when the network changes."""
    deadline = time.monotonic() + 30
    # Playwright hands a request over only while one of its calls is in progress.
    while not loads.unanswered and time.monotonic() < deadline:
        page.wait_for_timeout(50)
    assert loads.unanswered, "the first document asked for the script"
    loads.unanswered.pop().abort("connectionaborted")


# As the document is asked to go (after tips.js heard of it: listeners
# run in the order they were added), its tips are closed and the daemon
# sends tips again, here without a version (nothing to mark as seen).
# The page says whether its Tips button then tells that tips show.
_TIPS_SENT_AS_THE_DOCUMENT_GOES_JS = """
() => window.addEventListener('beforeunload', () => {
  document.querySelector('kiss-tips-panel').close();
  window.__kissApplyTipsConfig({tips: ['one'], show: true, optOut: false});
  const shows = document.getElementById('tips-btn').getAttribute('aria-expanded');
  console.log('tips sent as the document goes show: ' + shows);
})
"""


def _check_tips_open_again(lose, page: Page, loads: _FirstDocumentWaits) -> None:
    """The first document loses its last script (*lose*) with its tips
    open; the page that takes its place opens them, once."""
    # The parser waits for the script the test keeps: tips.js has run.
    page.wait_for_function(_PARSER_AWAITS_JS, arg=loads.asset, timeout=30000)
    _wait_tips(page, shown=True)
    page.on("console", loads.hear)
    page.evaluate(_TIPS_SENT_AS_THE_DOCUMENT_GOES_JS)
    assert loads.commits == 1, f"the first document is still the page: {loads.host_failures}"
    lose(page, loads)
    _wait_for_commits(page, loads, 2)
    # The page that takes its place has parsed: its tips.js has run, and
    # the guard no longer counts it.
    page.wait_for_load_state("domcontentloaded")
    _wait_tips(page, shown=True)
    # Tips opened by a document that is being replaced are shown to nobody too.
    assert "tips sent as the document goes show: false" in loads.said, loads.said
    # Loaded again, the page that showed them opens none: not once the daemon's tips have
    # reached it and the lock, asked for after them, was granted (its own check has run).
    page.add_init_script(_NOTE_TIPS_DATA_JS)
    page.reload()
    page.wait_for_function("window.__tipsData === true", timeout=30000)
    page.evaluate(_NOTE_TIPS_LOCK_GRANT_JS)
    page.wait_for_function("window.__tipsDone || window.__tipsLockError", timeout=10000)
    assert page.evaluate("window.__tipsLockError") is None
    assert page.locator(_TIPS).count() == 0, "the version shown opens once"


@pytest.mark.parametrize("lose", [_fail_the_script, _stall_a_minute], ids=["failed", "stalled"])
def test_tips_open_again_in_the_page_that_replaces_one_that_lost_a_script(browser, harness, lose):
    """A page one of whose scripts fails, or does not arrive for a
    minute, while it loads is loaded again by itself
    (``media/assetLoadGuard.js``).  The tips of a new version that the
    document it gives up had opened were shown to nobody: they open in
    the page that replaces it."""
    with _tips_due():
        _run_unless_network_churn(
            browser, harness, _FirstDocumentWaits("voice.js"),
            functools.partial(_check_tips_open_again, lose),
        )


def test_tips_squeezed_by_a_short_window_scroll_as_one(browser, harness):
    """In a window too short for the daemon's tips (a phone on its side)
    they shrink with the chat pane, which keeps its transcript and its
    composer, and scroll as one: the tip keeps a few lines of text, and
    Next is a turn of the wheel away."""
    total = len(read_tips())
    height = 390
    context, page, _ = _open_page_once_with_tips(browser, harness)
    try:
        _wait_tips(page, shown=True)
        page.set_viewport_size({"width": 1400, "height": height})
        box = _rect(page, _TIPS)
        transcript = _rect(page, "#output")
        assert box["bottom"] <= transcript["top"] + 1, f"above the transcript: {box}, {transcript}"
        assert transcript["height"] >= 40, f"the transcript keeps a strip of its own: {transcript}"
        assert _rect(page, "#task-input")["bottom"] <= height, "the composer stays in the window"
        tips = page.evaluate(_TIPS_SCROLL_JS)
        region, header = tips["region"], tips["header"]
        assert tips["lines"] >= 2.9, f"the tip keeps three lines of text: {tips}"
        assert tips["toScroll"] > 0 and tips["next"]["bottom"] > region["bottom"], (
            f"test setup: the region is squeezed under its content, Next out of sight: {tips}"
        )
        # The wheel over the tips scrolls them to their last row.
        page.mouse.move(header["x"] + header["width"] / 2, header["y"] + header["height"] / 2)
        page.mouse.wheel(0, 2 * height)
        page.wait_for_function(f"({_TIPS_SCROLL_JS})().toScroll < 1", timeout=5000)
        shown = page.evaluate(_TIPS_SCROLL_JS)["next"]
        assert region["top"] <= shown["top"] and shown["bottom"] <= region["bottom"], (
            f"Next is in view: {shown} vs {region}"
        )
        page.locator(f"{_TIPS} .tips-next").click()
        assert _tips_state(page)["counter"] == f"2 / {total}"
    finally:
        context.close()


# The welcome block of a new chat as its transcript shows it: whether
# the transcript scrolls, its box, the block's own (the one its rows
# share out), the box of the logo on show (a logo whose row has no
# height is not drawn) and those of the greeting, of the supporting
# line under it and of the starters.
_WELCOME_JS = """
() => {
  const box = el => el.getBoundingClientRect().toJSON();
  const transcript = document.getElementById('output');
  const welcome = document.getElementById('welcome');
  const logo = Array.from(welcome.querySelectorAll('.welcome-logo'))
    .find(img => getComputedStyle(img).display !== 'none');
  return {
    scrolls: transcript.scrollHeight > transcript.clientHeight,
    transcript: box(transcript),
    block: box(welcome),
    logo: box(logo),
    greeting: box(welcome.querySelector(':scope > h2')),
    lede: box(welcome.querySelector(':scope > .welcome-lede')),
    starters: box(document.getElementById('welcome-chips')),
  };
}
"""


def _welcome_under_tips(page: Page) -> tuple[dict, dict]:
    """The welcome block of *page* under the tips its daemon opened, and once they are closed.

    The row of the tips takes and gives its room in steps, and the
    parts of the block glide to their places meanwhile (main.js
    moveRow): the block is read once the pane is at rest
    (``_AT_REST_JS``).
    """
    tips = page.locator(_TIPS)
    expect(tips).to_be_visible(timeout=30000)
    page.wait_for_function(_AT_REST_JS)
    under = page.evaluate(_WELCOME_JS)
    tips.locator(".tips-close").click()
    expect(tips).to_have_count(0, timeout=30000)
    page.wait_for_function(_AT_REST_JS)
    return under, page.evaluate(_WELCOME_JS)


def _welcome_in_window(browser: Browser, url: str, width: int, height: int) -> tuple[dict, dict]:
    """Like :func:`_welcome_under_tips`, in one more window, *width* x *height*, of the daemon."""
    page, _sent, _received = open_window(browser, url, width, height)
    try:
        return _welcome_under_tips(page)
    finally:
        page.close()


def test_the_welcome_page_is_in_sight_under_the_tips_of_a_first_visit(
    browser: Browser, tmp_path: Path,
) -> None:
    """A daemon opens its tips in every browser that has not seen them,
    as a row at the top of the chat pane: the transcript under them is
    384px shorter (their 360px and the 12px they keep clear above and
    below).  The welcome block of the new chat makes do with the room
    left (main.css, ``#welcome``): it gives up its logo, then its
    supporting line, so the greeting and the six starters under it are
    in sight without scrolling, in a desktop window and on a phone.
    Over a desktop's taller starters the logo has its room from 501px
    of welcome box on and the line from 417px, which a window 1020px
    high leaves it and one 900px high does not; over a phone's they
    have it from 396px and from 288px.  Once the tips are closed the
    logo is back, 23% of a desktop window's height tall and 18% of a
    phone's."""
    with daemon_page(
        browser, tmp_path / "daemon", [], width=1440, height=900
    ) as (page, _sent):
        desktop, desktop_alone = _welcome_under_tips(page)
        tall, tall_alone = _welcome_in_window(browser, page.url, 1440, 1020)
        phone, phone_alone = _welcome_in_window(browser, page.url, 390, 844)
    for under, alone, logo_room in (
        (desktop, desktop_alone, 501), (tall, tall_alone, 501), (phone, phone_alone, 396),
    ):
        transcript = under["transcript"]
        assert abs(alone["transcript"]["height"] - transcript["height"] - 384) < 0.5, (under, alone)
        assert not under["scrolls"], f"the welcome block fits under the tips: {under}"
        assert under["block"]["height"] < logo_room and under["logo"]["height"] == 0, (
            f"a box this low draws no logo: {under}"
        )
        assert under["greeting"]["height"] > 0 and under["starters"]["height"] > 0, under
        assert transcript["top"] <= under["greeting"]["top"], f"the greeting is in sight: {under}"
        assert under["starters"]["bottom"] <= transcript["bottom"], (
            f"the starters are in sight: {under}"
        )
    # The supporting line is the next to give: the tall window's box has
    # the room for it, the lower window's and the phone's have not.
    assert tall["block"]["height"] >= 417 and tall["lede"]["height"] > 0, tall
    assert desktop["block"]["height"] < 417 and desktop["lede"]["height"] == 0, desktop
    assert phone["block"]["height"] < 288 and phone["lede"]["height"] == 0, phone
    # The art is 840 x 657, 1.28 times as wide as it is high.
    for height, share, alone in (
        (900, 0.23, desktop_alone), (1020, 0.23, tall_alone), (844, 0.18, phone_alone),
    ):
        logo = alone["logo"]
        assert abs(logo["height"] - share * height) < 0.5, alone
        assert abs(logo["width"] / logo["height"] - 840 / 657) < 0.01, alone
        assert not alone["scrolls"]


# From now on, in every frame: when it is drawn, the tips of the page (how
# opaque each is drawn, whether it is leaving, has its id and is out of
# reach, how far under the top of their button it is), what their button
# says, where the focus is, and how far down the window the transcript
# and, while the Settings are drawn, the button and the divider under its
# row are drawn.  The tips and what moves them are remembered weakly.
_WATCH_TIPS_JS = """
() => {
  const frames = window.__tipsFrames = [];
  const kept = window.__tipsKept = {panels: [], moves: []};
  const known = new WeakSet();
  const keep = (list, thing) => {
    if (!known.has(thing)) list.push(new WeakRef(thing));
    known.add(thing);
  };
  const btn = document.getElementById('tips-btn');
  const under = document.querySelector('.config-update-row ~ .config-divider');
  const transcript = document.getElementById('output');
  const top = el => el.getClientRects().length ? el.getBoundingClientRect().top : null;
  const look = at => {
    const all = [...document.querySelectorAll('kiss-tips-panel')];
    for (const tips of all) {
      keep(kept.panels, tips);
      for (const move of tips.getAnimations()) keep(kept.moves, move);
    }
    frames.push({
      at,
      tips: all.map(tips => ({
        opacity: Number(getComputedStyle(tips).opacity),
        leaving: tips.hasAttribute('data-leaving'),
        named: tips.id !== '',
        inert: tips.inert,
        under: tips.getBoundingClientRect().top - btn.getBoundingClientRect().top,
      })),
      expanded: btn.getAttribute('aria-expanded'),
      focus: document.activeElement.id,
      button: top(btn),
      under: top(under),
      transcript: top(transcript),
    });
    requestAnimationFrame(look);
  };
  requestAnimationFrame(look);
}
"""
# Whether the frames from *since* on have come to rest: the last six are
# alike but for their time, and tips that are left show whole.
_TIPS_AT_REST_JS = """
since => {
  const frames = window.__tipsFrames.slice(since).map(frame => JSON.stringify({...frame, at: 0}));
  const last = window.__tipsFrames.at(-1);
  return frames.length >= 12 && frames.slice(-6).every(frame => frame === frames.at(-1))
    && last.tips.every(tips => tips.opacity === 1 && !tips.leaving);
}
"""


def _tips_frames(page, press) -> list[dict]:
    """Call *press*, which presses something of the *page* at rest, and
    return the page's frames (``_WATCH_TIPS_JS``) from then until it rests
    again.  In each of them one set of tips shows at most and the Tips
    button says whether one does; tips that are leaving do not show: they
    have given their id up and are out of reach."""
    page.wait_for_function(_TIPS_AT_REST_JS, arg=0)
    since = page.evaluate("window.__tipsFrames.length")
    press()
    page.wait_for_function(_TIPS_AT_REST_JS, arg=since)
    frames = list(page.evaluate("since => window.__tipsFrames.slice(since)", since))
    for frame in frames:
        shown = [tips for tips in frame["tips"] if not tips["leaving"]]
        assert len(shown) <= 1 and (frame["expanded"] == "true") == bool(shown), frame
        for tips in frame["tips"]:
            assert tips["named"] != tips["leaving"] and tips["inert"] == tips["leaving"], frame
    return frames


def _faded_out(frames: list[dict]) -> bool:
    """Whether the tips of *frames* left by a fade: over three frames or
    more their picture paled, and it is gone in the last."""
    faded = [
        frame["tips"][0]["opacity"]
        for frame in frames
        if frame["expanded"] == "false" and frame["tips"]
    ]
    paled = len(faded) >= 3 and faded == sorted(faded, reverse=True) and faded[-1] < faded[0]
    return paled and not frames[-1]["tips"]


def _glided(tops: list[float]) -> bool:
    """Whether a box whose top was *tops* in the frames of a change went
    from the first to the last of them by steps, never back."""
    low, high = sorted((tops[0], tops[-1]))
    return tops == sorted(tops, reverse=tops[0] > tops[-1]) and any(
        low + 2 < top < high - 2 for top in tops
    )


def _no_leap(frames: list[dict], box: str) -> bool:
    """Whether the *box* of *frames* (a key of theirs) went its way no faster
    than a glide does: a 40th of the way in a millisecond at most.  The
    page's fastest glide (main.js moveRow) starts at a 57th; a box that
    takes the whole way in one frame covers a 17th."""
    way = abs(frames[-1][box] - frames[0][box])
    return all(
        abs(after[box] - before[box]) <= way * (after["at"] - before["at"]) / 40 + 1
        for before, after in zip(frames, frames[1:])
    )


# How many of the tips, and of the animations seen on them, are alive.
_KEPT_JS = """
() => Object.fromEntries(Object.entries(window.__tipsKept).map(
  ([what, refs]) => [what, refs.filter(ref => ref.deref()).length]))
"""


def _kept(page, devtools) -> dict:
    """How many tips of *page*, and how many of the animations that moved
    them (``_WATCH_TIPS_JS``), are alive after the garbage collections that
    *devtools*, a DevTools session of the page, asks for."""
    for _ in range(2):
        devtools.send("HeapProfiler.collectGarbage")
    return dict(page.evaluate(_KEPT_JS))


@pytest.mark.timeout(180)
def test_tips_come_and_leave_by_a_fade_and_the_rows_of_the_settings_glide(browser, harness):
    """Nothing of the tips is there in one frame and gone in the next.
    Closed, they are closed for the page with the press and their picture
    fades where it stood; under the Tips button they fade in, and the rows
    of the Settings glide to where the tips, and the scroll that shows
    them, put them.  A press that finds them on their way finds one set of
    tips, Settings that close over them take them along with no late
    move, and nothing that moved them is kept.  A frame a hair before
    the start of a fade or a glide draws what that sets out from.  Where
    motion is unwanted all of it is at once."""
    context, page, _ = _open_page_once_with_tips(browser, harness)
    try:
        # (Waited for without a handle of them: one would keep them alive.)
        page.wait_for_function(f"!!document.querySelector('{_TIPS}')", timeout=15000)
        page.evaluate(_WATCH_TIPS_JS)
        page.evaluate(BEFORE_START_JS)
        frames = _tips_frames(page, page.locator(f"{_TIPS} .tips-close").click)
        assert _faded_out(frames), f"the daemon's tips fade out: {frames}"
        tops = [frame["transcript"] for frame in frames]
        assert tops[0] - tops[-1] > 100, f"test setup: the transcript takes their room: {tops}"
        assert _glided(tops) and _no_leap(frames, "transcript"), (
            f"the transcript glides into the room of the tips: {tops}"
        )

        # In the Settings, with the button at the foot of what shows of
        # them: the tips unfold out of sight and are scrolled into it.
        page.locator("#settings-row").click()
        page.wait_for_selector("#settings-panel.open", state="visible", timeout=5000)
        button = page.locator("#tips-btn")
        button.evaluate("btn => btn.scrollIntoView({block: 'end', behavior: 'instant'})")
        frames = _tips_frames(page, button.click)
        came = [frame["tips"][0] for frame in frames if frame["tips"]]
        faded = [tips["opacity"] for tips in came]
        assert faded[0] < 1 and faded == sorted(faded), f"the tips fade in: {faded}"
        assert all(
            abs(tips["under"] - came[0]["under"]) < 1.5 for tips in came
        ), f"under their row all the way: {came}"
        tops = [frame["button"] for frame in frames]
        assert tops[0] - tops[-1] > 100, f"test setup: the Settings scroll to show the tips: {tops}"
        assert _glided(tops), f"the button glides with the scroll: {tops}"

        frames = _tips_frames(page, button.click)
        assert _faded_out(frames), f"the button's tips fade out: {frames}"
        tops = [frame["under"] for frame in frames]
        assert tops[0] - tops[-1] > 100, (
            f"test setup: the divider takes the place of the tips: {tops}"
        )
        assert _glided(tops), f"the divider glides to the row: {tops}"
        tops = [frame["button"] for frame in frames]
        assert abs(tops[0] - tops[-1]) < 4 or _glided(tops), (
            f"the button glides if it moves: {tops}"
        )

        # Presses that find the tips on their way (the page moves at a fifth
        # of its pace meanwhile): Escape while they come, then Enter on their
        # button, which has the focus back, while they leave.
        motion = context.new_cdp_session(page)
        motion.send("Animation.setPlaybackRate", {"playbackRate": 0.2})

        def come_leave_come() -> None:
            button.click()
            page.keyboard.press("Escape")
            page.keyboard.press("Enter")

        frames = _tips_frames(page, come_leave_come)
        motion.send("Animation.setPlaybackRate", {"playbackRate": 1})
        left = [frame["tips"] for frame in frames if any(tips["leaving"] for tips in frame["tips"])]
        assert left and max(tips["opacity"] for tips in left[0]) < 0.9 and len(left[-1]) == 2, (
            f"test setup: Escape found the tips coming, Enter found them leaving: {frames}"
        )
        assert all(
            frame["focus"] == ("tips-region" if frame["expanded"] == "true" else "tips-btn")
            for frame in frames
        ), f"the focus is in the tips that show, else back on their button: {frames}"
        assert _kept(page, motion) == {"panels": 1, "moves": 0}, (
            "only the tips that show are alive, and nothing that moved them or the ones that left"
        )

        # The Settings close over the unfolded tips: in the picture they
        # leave with, the tips fade where they stood and the divider glides
        # to the row.  Nothing moves late in it.
        frames = _tips_frames(page, page.locator("#settings-panel-close").click)
        assert _faded_out(frames), f"the tips fade in the Settings that leave: {frames}"
        tops = [frame["under"] for frame in frames if frame["under"] is not None]
        assert tops[0] - tops[-1] > 100 and _glided(tops), (
            f"the divider glides to the row in the Settings that leave: {tops}"
        )
        page.locator("#settings-row").click()
        page.wait_for_selector("#settings-panel.open", state="visible", timeout=5000)
        assert page.evaluate("window.__before") == []

        page.emulate_media(reduced_motion="reduce")
        for _ in range(2):  # unfolded, then folded
            frames = _tips_frames(page, button.click)
            seen = [tips for frame in frames for tips in frame["tips"]]
            assert all(tips["opacity"] == 1 and not tips["leaving"] for tips in seen), seen
            assert len({round(frame["button"]) for frame in frames}) <= 2, frames
        assert not frames[-1]["tips"]
    finally:
        context.close()


# How far a press reaches around each button of the open tips and
# around the button that has them fill the window: the runs of points
# through the button's centre, across and down the page, at which the
# page's topmost element (looked up in the shadow tree where the tips
# are hit) is the button or in it, a quarter of a pixel a step.
_TIPS_PRESS_BOXES_JS = """
() => {
  const tips = document.querySelector('kiss-tips-panel');
  const topmost = (x, y) => {
    const hit = document.elementFromPoint(x, y);
    return hit === tips ? tips.shadowRoot.elementFromPoint(x, y) : hit;
  };
  const reach = (el, x, y, dx, dy) => {
    let steps = 0;
    while (el.contains(topmost(x + dx * (steps + 1) / 4, y + dy * (steps + 1) / 4))) steps += 1;
    return steps / 4;
  };
  const boxes = {};
  const buttons = [...tips.shadowRoot.querySelectorAll(
    '.tips-close, .tips-copy, .tips-prev, .tips-next, .tips-optout')];
  for (const el of [...buttons, tips.querySelector('.kiss-expand-btn')]) {
    const box = el.getBoundingClientRect();
    const x = box.left + box.width / 2, y = box.top + box.height / 2;
    boxes[el.classList[0]] = [
      reach(el, x, y, -1, 0) + reach(el, x, y, 1, 0),
      reach(el, x, y, 0, -1) + reach(el, x, y, 0, 1),
    ];
  }
  return boxes;
}
"""


def test_under_a_finger_each_button_of_the_tips_takes_a_press_over_44px(browser, harness):
    """On a phone the tips' small buttons (their "x", Copy, Previous,
    Next), the row of their checkbox and the button that has them fill
    the window each take a press over 44px across and down, and none
    takes a press from another."""
    context, page, _ = _open_page_once_with_tips(browser, harness, phone=True)
    try:
        _wait_tips(page, shown=True)
        page.wait_for_function(_ROW_AT_REST_JS, arg="chat-panels")
        boxes = page.evaluate(_TIPS_PRESS_BOXES_JS)
        assert sorted(boxes) == [
            "kiss-expand-btn", "tips-close", "tips-copy", "tips-next", "tips-optout", "tips-prev",
        ], f"test setup: the first tip has code to copy: {boxes}"
        # A run is read to half a pixel (a quarter at each end).
        small = {name: box for name, box in boxes.items() if min(box) < 43.5}
        assert not small, f"each takes a press over 44px each way: {small} of {boxes}"
    finally:
        context.close()
