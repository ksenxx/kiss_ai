# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.server.test_explorer_scm_commands are used by param name)
"""End-to-end browser tests for the strip along the top of the window.

``#top-strip`` names the machine, the working directory and the project
of the chat on screen in one line in the middle of the window's top
edge, over every pane of the desktop page and over every screen of a
phone, at the same place whatever the page shows.  The chat starts
under it with the transcript, the chat's expand button in its top right
corner, and nothing of the strip is left at the bottom of the window.
Each name is a button that opens a list with a search box under itself;
the ``<select>`` behind it is never shown.  The Apps icon that the side
panel of the desktop page is collapsed to stands at the strip's right
end, past that line, which stays where it is.

Every test drives a REAL headless Chromium (Playwright) against a REAL
:class:`RemoteAccessServer` over ``wss://`` whose work dir is a REAL git
repository, in a 1280x900 window ("desktop") and a 390x844 one ("phone")
unless it names its windows (``_SIZES``); the strip's place is measured
in a REAL headless WebKit as well, the engine of every browser of an
iPhone.  The numbers are element boxes (``getBoundingClientRect``).  No
mocks.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from kiss.agents.seas.recommendations.recommendations_sea import recommendations_file
from kiss.tests.conftest import pick_in_strip, wait_for
from kiss.tests.server.test_explorer_scm_commands import (
    _request,
    harness,  # noqa: F401  (module fixture used by param name)
    inside_dir,  # noqa: F401  (fixture used by param name)
)
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_content_tab_file_links import _inject_file_link
from kiss.tests.webapp.test_loading_cover import _window
from kiss.tests.webapp.test_mobile_cards import (
    _lift_finger,
    _put_finger,
    browser,  # noqa: F401  (module fixture used by param name)
    engines,  # noqa: F401  (module fixture the two browsers come from)
    webkit,  # noqa: F401  (module fixture used by name: request.getfixturevalue)
)
from kiss.tests.webapp.test_mobile_swipe_screens import _wait_screen
from kiss.tests.webapp.test_pane_layout import _grip, _open_file, _rect
from kiss.tests.webapp.test_phone_machine_dropdown import _open_phone_page, _wait_for_boot
from kiss.tests.webapp.test_remote_contrast_and_phone_header import _STRIP_JS
from kiss.tests.webapp.test_remote_tricks_sheet_chat_pane import _TAKES_PRESS_JS
from kiss.tests.webapp.test_sidebar_footer_strip import _FRAME
from kiss.tests.webapp.test_workspace_sections import (
    _explorer_row,
    _open_page,
    _open_page_mobile,
    _sent,
    _set_work_dir,
    _show_view,
)

_LAYOUTS = ["desktop", "phone"]
# The windows the strip's place is measured in: three of the desktop
# page, three phones held upright and one held sideways.
_SIZES = [
    ("desktop", 1280, 800), ("desktop", 1920, 1080), ("desktop", 2560, 1440),
    ("phone", 320, 568), ("phone", 390, 844), ("phone", 430, 932), ("phone", 844, 390),
]
_STRIP = "#top-strip"
_MACHINE_BTN = "#chat-machine-wrap .strip-select-btn"
_FOLDER_BTN = "#chat-workdir-wrap .strip-select-btn"
_FOLDER_LIST = "#chat-workdir-wrap .search-select"
_PROJECT_BTN = "#chat-project-wrap .strip-select-btn"
_PROJECT_LIST = "#chat-project-wrap .search-select"
_EXPAND_BTN = "#app > .kiss-expand-btn"
# How far from the transcript's top right corner the expand button may be.
_CORNER = 24

_WINDOW_JS = "[innerWidth, innerHeight]"
# Whether the strip's folder drop-down has folder *dir* as its pick.
_FOLDER_IS_JS = "dir => document.getElementById('chat-workdir').value === dir"
_FOCUS_IS_ON_JS = "sel => document.activeElement === document.querySelector(sel)"
# A select of the strip: its tag, how many boxes it has, and whether it
# takes the focus when it is given it.
_SELECT_JS = """id => {
  const select = document.getElementById(id);
  select.focus();
  return [select.tagName, select.getClientRects().length, document.activeElement === select];
}"""
# Where the first thing the transcript shows begins.
_TRANSCRIPT_STARTS_JS = """() => Array.from(document.getElementById('output').children)
  .find(el => el.getClientRects().length).getBoundingClientRect().top"""
# The folder list: whether it is open, whether the keyboard is in its
# search box, its entries, the ones marked as the entry in use, and what
# it says when nothing matches.
_LIST_JS = """() => {
  const wrap = document.getElementById('chat-workdir-wrap');
  const popup = wrap.querySelector('.search-select');
  const button = wrap.querySelector('.strip-select-btn');
  const text = el => el.textContent.replace(/\\u200e/g, '');
  const items = Array.from(popup.querySelectorAll('.search-select-item'));
  const none = popup.querySelector('.search-select-none');
  return {
    open: !popup.hidden && button.getAttribute('aria-expanded') === 'true',
    typing: document.activeElement === popup.querySelector('.search-select-search'),
    entries: items.map(text),
    inUse: items.filter(el => el.getAttribute('aria-selected') === 'true').map(text),
    none: none.hidden ? '' : none.textContent,
  };
}"""
# The project list: its box, the box of the part of it that scrolls, how
# much that part holds and how much of it shows, and the marked entry:
# its text and its box.
_MARKED_JS = """() => {
  const popup = document.querySelector('#chat-project-wrap .search-select');
  const list = popup.querySelector('.search-select-list');
  const marked = list.querySelector('.search-select-item.marked');
  const box = el => {
    const r = el.getBoundingClientRect();
    return {top: r.top, bottom: r.bottom};
  };
  return {
    popup: box(popup), list: box(list),
    holds: list.scrollHeight, shows: list.clientHeight,
    marked: marked.textContent, at: box(marked),
  };
}"""
# The page's room under a drop-down, in px (--dropdown-gap: 16px, or the
# home indicator's inset where that is more).
_DROPDOWN_GAP_JS = """() => parseFloat(
  getComputedStyle(document.documentElement).getPropertyValue('--dropdown-gap'))"""
# Whether the project list ends inside the window, over that room.
_LIST_ENDS_INSIDE_JS = f"""() => document.querySelector('#chat-project-wrap .search-select')
  .getBoundingClientRect().bottom <= innerHeight - ({_DROPDOWN_GAP_JS})()"""
# How much the part of the project list that scrolls holds and shows.
_LIST_ROOM_JS = """() => {
  const list = document.querySelector('#chat-project-wrap .search-select-list');
  return [list.scrollHeight, list.clientHeight];
}"""
# Where the strip stands: its box, the boxes of what is seen on its line
# from left to right (the icon, the names' buttons, the separators) and
# of the buttons alone, what a press meets at 21 points along that line
# that is not the strip's (ids or classes; nothing when all is well), how
# wide the page is and how large the window.
_PLACE_JS = """() => {
  const strip = document.getElementById('top-strip');
  const box = el => {
    const r = el.getBoundingClientRect();
    return {left: r.left, top: r.top, right: r.right, bottom: r.bottom};
  };
  const seen = el => el.getClientRects().length && getComputedStyle(el).visibility === 'visible';
  const line = Array.from(strip.querySelectorAll(
    '#top-strip-icon, .strip-select-btn, #top-strip-sep, #chat-project-sep')).filter(seen).map(box);
  const at = box(strip);
  const y = (Math.max(...line.map(part => part.top)) + Math.min(...line.map(p => p.bottom))) / 2;
  const covered = [];
  for (let n = 0; n <= 20; n++) {
    const hit = document.elementFromPoint(at.left + (at.right - at.left - 1) * n / 20, y);
    if (!strip.contains(hit)) covered.push(hit ? hit.id || String(hit.className) : null);
  }
  return {
    strip: at, line, covered,
    buttons: Array.from(strip.querySelectorAll('.strip-select-btn')).filter(seen).map(box),
    page: document.documentElement.scrollWidth,
    window: [innerWidth, innerHeight],
  };
}"""
# A notice, handed over as the transport hands the daemon's over.
_NOTICE_JS = """() => window.dispatchEvent(new MessageEvent('message', {data: {
  type: 'notification', id: 'strip-test', title: 'A notice', severity: 'error',
  message: 'Words enough to make a notice as wide as the notices of the page are.',
}}))"""
# Whether the notice is on show at its place: nothing of it is on its way.
_NOTICE_IS_STILL_JS = """() => {
  const notice = document.querySelector('.kiss-notification:not([data-leaving])');
  return !!notice && notice.getAnimations().every(a => a.playState === 'finished');
}"""
# The open folder list against the notice: whether their boxes cross, and
# what a press meets at 81 points inside the list that is no part of it
# (ids or classes; nothing when the list lies over every other layer).
_OVER_THE_LIST_JS = """() => {
  const list = document.querySelector('#chat-workdir-wrap .search-select');
  const box = list.getBoundingClientRect();
  const notice = document.querySelector('.kiss-notification').getBoundingClientRect();
  const over = [];
  for (let i = 1; i < 10; i++) for (let j = 1; j < 10; j++) {
    const hit = document.elementFromPoint(
      box.left + box.width * i / 10, box.top + box.height * j / 10);
    if (!list.contains(hit)) over.push(hit ? hit.id || String(hit.className) : null);
  }
  return {
    crossed: notice.left < box.right && box.left < notice.right
      && notice.top < box.bottom && box.top < notice.bottom,
    over,
  };
}"""
# The transport's news of a socket lost after the app was on screen;
# returns where the bar that tells of it begins.
_LOST_CONNECTION_BAR_TOP_JS = """() => {
  window.dispatchEvent(new MessageEvent('message', {
    data: {type: 'daemonStatus', connected: false, reconnecting: true},
  }));
  return document.querySelector('#kiss-server-loading.kiss-server-loading--banner')
    .getBoundingClientRect().top;
}"""
# How far above the window's lower edge each of these ends: the composer,
# the two side panels and the phone's screen switcher (null for one that
# has no box).
_ABOVE_THE_LOWER_EDGE_JS = """() => ['input-area', 'sidebar', 'meta-panel', 'phone-nav'].map(id => {
  const el = document.getElementById(id);
  return el.getClientRects().length ? innerHeight - el.getBoundingClientRect().bottom : null;
})"""
# Sets the status bar's inset (main.css --safe-top), in px.
_SET_SAFE_TOP_JS = "px => document.documentElement.style.setProperty('--safe-top', px + 'px')"
# The computed font size, in px, of the first element matching a selector.
_FONT_PX_JS = """sel => parseFloat(getComputedStyle(document.querySelector(sel)).fontSize)"""
# The folder's name on the strip's line, in px: how wide the whole of
# it is, and how much room the line has for it: what its label has and
# what the line, from the icon to the last name's button, leaves free
# between the strip's paddings.
_FOLDER_NAME_ROOM_JS = """() => {
  const strip = document.getElementById('top-strip');
  const label = strip.querySelector('#chat-workdir-wrap .strip-select-label');
  const style = getComputedStyle(strip);
  const buttons = Array.from(strip.querySelectorAll('.strip-select-btn'))
    .filter(button => button.getClientRects().length);
  const line = buttons[buttons.length - 1].getBoundingClientRect().right
    - document.getElementById('top-strip-icon').getBoundingClientRect().left;
  const free = strip.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight)
    - line;
  return [label.scrollWidth, label.clientWidth + free];
}"""
# Press the strip's button *sel* in the instant in which the daemon's
# news that no project is left reaches the page, before the page acts
# on it; ``window.pressOpened`` then says whether the press opened the
# button's list.
_PRESS_AS_THE_LAST_PROJECT_GOES_JS = """sel => {
  function press(event) {
    const ev = event.data;
    if (!ev || ev.type !== 'projects' || ev.projects.length) return;
    window.removeEventListener('message', press, true);
    const button = document.querySelector(sel);
    button.click();
    window.pressOpened = button.getAttribute('aria-expanded') === 'true';
  }
  window.addEventListener('message', press, true);
}"""
# The task the daemon suggests to the page of a test that asks for one
# (``suggested``), in a sentence that no task of the tests asks for:
# the daemon drops a suggestion that the user ran.
_SUGGESTED = "Check the folder list of the top strip"
# The fold button over the corner of the Recommendations' card, which
# comes with the card.
_CARD_BTN = "#meta-recommendations .meta-section-toggle"


@pytest.fixture
def suggested():
    """A task the daemon suggests to the page of the test, in each of
    its answers: the Recommendations show its card, whose corner holds
    their two buttons, the one that folds it and the one that has the
    section fill the window (neither shows while there is no card).
    The page asks the daemon again at every news of a task and every
    half minute, and an answer without a task takes away a card that
    only the test handed to the page."""
    stored = recommendations_file()
    stored.write_text(json.dumps({"generatedAt": 5.0, "tasks": [_SUGGESTED]}), encoding="utf-8")
    yield
    stored.unlink(missing_ok=True)


def _open(
    browser, harness, layout: str, width: int = 0, height: int = 0, touch: bool = False,
    owner: bool = False,
):
    """The page in a 1280x900 window (*layout* ``desktop``) or a 390x844
    one (``phone``), or in one of *width* x *height*, on a chat of its
    own in the repository: a page starts on the chat an earlier test
    left, with the folder picked there.  *touch* makes the phone one a
    finger drives; *owner* is as for ``_open_page``.  Returns
    ``(context, page, sent_frames)``."""
    if layout == "desktop":
        opened = _open_page(browser, harness, width or 1280, owner=owner)
        if height:
            opened[1].set_viewport_size({"width": width, "height": height})
    else:
        opened = _open_page_mobile(
            browser, harness, width or 390, height or 844, phone=touch, owner=owner
        )
    page = opened[1]
    page.evaluate("() => window._testApi.createNewTab()")
    page.wait_for_function(_FOLDER_IS_JS, arg=str(harness.work_dir), timeout=15000)
    page.wait_for_selector(_MACHINE_BTN + " .strip-select-label:not(:empty)", timeout=15000)
    return opened


def _folder_list(page) -> dict:
    """The folder list as ``_LIST_JS`` reads it."""
    return dict(page.evaluate(_LIST_JS))


def _make_projects(harness, names: list[str]) -> list[str]:
    """Create a project called each of *names* at the daemon, from a
    connection of its own; returns their ids, in that order."""
    for name in names:
        _request(harness, {"type": "saveProject", "project": {"name": name}}, "projectSaved")
    stored = _request(harness, {"type": "getProjects"}, "projects")["projects"]
    ids = {project["name"]: project["id"] for project in stored}
    return [ids[name] for name in names]


def _delete_projects(harness, ids: list[str]) -> None:
    """Delete the projects *ids* at the daemon, from a connection of its own."""
    for project_id in ids:
        _request(harness, {"type": "deleteProject", "projectId": project_id}, "projects")


def _place(page, touch: bool = False, inset: float = 0) -> dict:
    """The strip's place (``_PLACE_JS``), after asserting that it is the
    top middle of the window: the strip spans the window's top edge,
    one line high under *inset* px of status bar (a row a finger
    presses where *touch*), its line's parts follow one another inside
    it with their middle at the middle of the window's width, nothing
    lies over the line and the page is no wider than the window.  It
    is read once the window's pictures of a pane that came or left have
    blended: the window answers no hit test while they do."""
    page.wait_for_function("() => !document.documentElement.matches(':active-view-transition')")
    seen = dict(page.evaluate(_PLACE_JS))
    width = seen["window"][0]
    strip, line = seen["strip"], seen["line"]
    assert [strip["left"], strip["top"], strip["right"]] == [0, 0, width], seen
    tall = strip["bottom"] - inset
    assert (44 <= tall <= 46) if touch else (0 < tall < 32), seen
    for part in line:
        assert part["right"] > part["left"], seen
        assert inset <= part["top"] and part["bottom"] <= strip["bottom"], seen
    for left, right in zip(line, line[1:]):
        assert left["right"] <= right["left"] + 0.01, seen
    assert 0 <= line[0]["left"] and line[-1]["right"] <= width, seen
    assert (line[0]["left"] + line[-1]["right"]) / 2 == pytest.approx(width / 2, abs=0.5), seen
    assert seen["covered"] == [], seen
    assert seen["page"] <= width, seen
    if touch:
        for button in seen["buttons"]:
            assert button["bottom"] - button["top"] >= 44, seen
            assert button["right"] - button["left"] >= 44, seen
    return seen


def _assert_marked_in_sight(page, name: str) -> None:
    """The project list holds more than it shows, lies inside the
    window, over the page's room under a drop-down (16px or more above
    the window's lower edge), and shows the whole of its marked entry,
    which is *name*."""
    seen = page.evaluate(_MARKED_JS)
    gap = page.evaluate(_DROPDOWN_GAP_JS)
    assert seen["holds"] > seen["shows"] > 0, seen
    assert seen["marked"] == name, seen
    assert seen["list"]["top"] - 0.5 <= seen["at"]["top"], seen
    assert seen["at"]["bottom"] <= seen["list"]["bottom"] + 0.5, seen
    assert seen["popup"]["top"] >= 0, seen
    assert gap >= 16, gap
    assert seen["popup"]["bottom"] <= page.evaluate(_WINDOW_JS)[1] - gap, seen


@pytest.mark.parametrize(
    "layout, width, height", _SIZES, ids=[f"{width}x{height}" for _, width, height in _SIZES]
)
@pytest.mark.parametrize("engine", ["browser", "webkit"])
def test_strip_is_one_line_at_the_top_middle_of_the_window(
    request, harness, inside_dir, engine, layout, width, height  # noqa: F811
):
    """In Chromium and in WebKit the strip spans the window's top edge
    and holds the icon, the machine, ">" and the folder on one line
    whose middle is the middle of the window's width; a phone's names
    are rows a finger presses.  Nothing lies over the line, what the
    page shows begins under the strip and ends at the window's lower
    edge, where nothing of the strip is left.  A folder longer than the
    line is cut at its beginning, one that the line has room for is
    shown whole; nothing wraps or scrolls sideways.  The names are set
    in the page's base font size."""
    touch = layout == "phone"
    context, page, _ = _open(
        request.getfixturevalue(engine), harness, layout, width, height, touch, owner=True
    )
    try:
        _dismiss_toasts(page)
        assert page.evaluate(_FONT_PX_JS, _FOLDER_BTN + " .strip-select-label") == page.evaluate(
            _FONT_PX_JS, "html"
        )
        seen = _place(page, touch)
        strip = seen["strip"]
        assert seen["window"] == [width, height], seen
        assert len(seen["line"]) == 4 and page.inner_text("#top-strip-sep") == ">", seen
        lowest = page.evaluate(_ABOVE_THE_LOWER_EDGE_JS)
        if layout == "desktop":
            assert lowest == [0, 0, 0, None], lowest
            for pane in ("sidebar", "chat", "meta"):
                assert _rect(page, _grip(pane))["top"] == strip["bottom"], pane
        else:
            assert lowest[3] == 0, lowest
            assert _rect(page, "#output")["top"] == pytest.approx(strip["bottom"], abs=0.5)

        # A real folder whose path is longer than the window is wide.
        # Windows creates no folder whose path has 248 characters or
        # more (MAX_PATH less the room for a file name): the nesting
        # stops short of that there, at a path that the line of a wide
        # window has room for.
        long_dir = str(inside_dir)
        # Allow for narrow fonts and a short temporary path even at 2560 px.
        for n in range(20):
            deeper = os.path.join(long_dir, f"a-folder-with-a-long-name-{n}")
            if sys.platform == "win32" and len(deeper) >= 248:
                break
            long_dir = deeper
        os.makedirs(long_dir, exist_ok=True)
        _set_work_dir(page, long_dir)
        page.wait_for_function(_FOLDER_IS_JS, arg=long_dir, timeout=15000)
        name = page.evaluate(_STRIP_JS)["workdir"]
        assert name["shown"] == f"\u200e{long_dir}\u200e", name
        needs, room = page.evaluate(_FOLDER_NAME_ROOM_JS)
        if needs > room:
            assert name["cut"] and name["endShown"] and not name["startShown"], (name, needs, room)
        else:
            # Only Windows stops the nesting at a path that a line has room for.
            assert sys.platform == "win32", (name, needs, room)
            assert not name["cut"] and name["startShown"] and name["endShown"], (name, needs, room)
        assert _place(page, touch)["strip"] == strip
    finally:
        context.close()


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_the_chat_starts_under_the_strip_with_its_transcript(browser, harness, layout):
    """The chat pane starts under the strip with the transcript (under
    the row of the panes' grips on the desktop page), and the selects
    behind the strip's names are neither shown nor focusable."""
    context, page, _ = _open(browser, harness, layout)
    try:
        assert page.locator("#chat-header").count() == 0
        pane_top = _rect(page, _STRIP)["bottom"]
        assert pane_top > 0
        if layout == "desktop":
            assert _rect(page, _grip("chat"))["top"] == pane_top
            pane_top = _rect(page, _grip("chat"))["bottom"]
        assert _rect(page, "#output")["top"] == pytest.approx(pane_top, abs=0.5)
        for select in ("chat-machine", "chat-workdir", "chat-project"):
            assert page.evaluate(_SELECT_JS, select) == ["SELECT", 0, False], select
    finally:
        context.close()


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_expand_button_stands_in_the_top_right_corner_of_the_transcript(browser, harness, layout):
    """The chat's expand button lies inside the transcript's top right
    corner, over nothing the transcript shows at rest, and takes the
    press at its centre."""
    context, page, _ = _open(browser, harness, layout)
    try:
        button, chat = _rect(page, _EXPAND_BTN), _rect(page, "#output")
        assert button["width"] > 0 and button["height"] > 0, button
        assert 0 <= button["top"] - chat["top"] <= _CORNER, (button, chat)
        assert 0 <= chat["right"] - button["right"] <= _CORNER, (button, chat)
        assert page.evaluate(_TRANSCRIPT_STARTS_JS) >= button["bottom"]
        assert page.evaluate(_TAKES_PRESS_JS, _EXPAND_BTN)
    finally:
        context.close()


def test_file_beside_the_chat_leaves_the_strip_over_every_pane(browser, harness):
    """With the content pane open its tab row heads its column; the row
    beside it in the chat's column is as high and holds the expand
    button, the transcript starts under it, and the strip still spans
    the window over every pane, each of which ends at the window's
    lower edge."""
    context, page, _ = _open(browser, harness, "desktop")
    try:
        _open_file(page)
        width, height = page.evaluate(_WINDOW_JS)
        tabs, chat = _rect(page, "#content-tab-bar"), _rect(page, "#output")
        button = _rect(page, _EXPAND_BTN)
        # Both columns begin under the grips' row, and the transcript
        # starts where the tab row ends.
        for pane in ("content", "chat"):
            assert _rect(page, _grip(pane))["bottom"] == pytest.approx(tabs["top"], abs=0.5), pane
        assert chat["top"] == pytest.approx(tabs["bottom"], abs=0.5), (tabs, chat)
        assert tabs["top"] <= button["top"] and button["bottom"] <= tabs["bottom"], (tabs, button)
        assert chat["left"] <= button["left"] and button["right"] <= chat["right"], (chat, button)
        strip = _rect(page, _STRIP)
        assert [strip["left"], strip["top"], strip["right"]] == [0, 0, width], strip
        for pane in ("sidebar", "content", "chat", "meta"):
            assert _rect(page, _grip(pane))["top"] == strip["bottom"], pane
        for pane in ("#sidebar", "#meta-panel", "#content-tab-area", "#input-area"):
            assert _rect(page, pane)["bottom"] == pytest.approx(height, abs=0.5), pane
    finally:
        context.close()


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_folder_list_opens_under_its_button_and_searches(
    browser, harness, inside_dir, layout  # noqa: F811
):
    """A click on the folder's name opens its list downward, inside the
    window and over everything else, with the keyboard in the search
    box and the folder in use marked.  Typing narrows the folders and
    leaves "Choose ...".  Escape, Tab and a press elsewhere close the
    list."""
    repo, plain = str(harness.work_dir), str(inside_dir / "plain")
    context, page, _ = _open(browser, harness, layout, owner=True)
    try:
        _set_work_dir(page, plain)
        page.wait_for_function(_FOLDER_IS_JS, arg=plain, timeout=15000)
        width, height = page.evaluate(_WINDOW_JS)
        page.click(_FOLDER_BTN)
        popup, button = _rect(page, _FOLDER_LIST), _rect(page, _FOLDER_BTN)
        assert popup["height"] > 0 and popup["top"] >= button["bottom"], (popup, button)
        assert popup["left"] >= 0 and popup["right"] <= width, popup
        assert popup["bottom"] <= height - 8, popup
        assert page.evaluate(_TAKES_PRESS_JS, _FOLDER_LIST)
        if layout == "phone":
            assert popup["width"] >= 300, popup
        seen = _folder_list(page)
        assert seen["open"] and seen["typing"], seen
        assert seen["inUse"] == [plain], seen
        assert repo in seen["entries"] and seen["entries"][-1] == "Choose ...", seen

        # What is typed narrows the folders, whatever its case (the name
        # of the plain folder: the repository's is part of its path too) ...
        page.keyboard.type(os.sep + os.path.basename(plain).upper())
        assert _folder_list(page)["entries"] == [plain, "Choose ..."]
        # ... and a text that no folder holds leaves the action alone.
        page.fill(_FOLDER_LIST + " .search-select-search", "no folder is called this")
        seen = _folder_list(page)
        assert (seen["entries"], seen["none"]) == (["Choose ..."], "No match"), seen

        # Escape closes the list and gives the keyboard back to the button.
        page.keyboard.press("Escape")
        assert not _folder_list(page)["open"]
        assert page.evaluate(_FOCUS_IS_ON_JS, _FOLDER_BTN)
        # Tab closes it and moves on; so does a press elsewhere.
        for close in ("Tab", "press"):
            page.click(_FOLDER_BTN)
            assert _folder_list(page)["open"], close
            if close == "Tab":
                page.keyboard.press("Tab")
            else:
                page.click("#top-strip-icon")
            assert not _folder_list(page)["open"], close
    finally:
        context.close()


def test_a_pick_in_the_folder_list_reaches_the_daemon(browser, harness, inside_dir):  # noqa: F811
    """"Choose ..." opens the folder picker.  A folder picked by typing
    part of its name and pressing Enter is sent to the daemon, and the
    strip names it."""
    repo, plain = str(harness.work_dir), str(inside_dir / "plain")
    context, page, frames = _open(browser, harness, "desktop", owner=True)
    try:
        page.click(_FOLDER_BTN)
        page.locator(_FOLDER_LIST + " .search-select-item", has_text="Choose ...").click()
        page.wait_for_selector("#folder-picker", state="visible", timeout=15000)
        assert not _folder_list(page)["open"]
        # The picker takes the plain folder inside the repository's: the
        # chat is in it now, and the list offers both.
        page.fill("#folder-picker .folder-picker-input", plain)
        _dismiss_toasts(page)
        page.click("#folder-picker .folder-picker-select")
        page.wait_for_function(_FOLDER_IS_JS, arg=plain, timeout=15000)
        assert wait_for(lambda: [f["workDir"] for f in _sent(frames, "pickWorkDir")] == [plain])

        # Back on the repository, whose name is part of the path of every
        # folder inside it: the plain folder's own narrows the list to one.
        pick_in_strip(page, "chat-workdir", repo)
        page.wait_for_function(_FOLDER_IS_JS, arg=repo, timeout=15000)
        page.click(_FOLDER_BTN)
        page.keyboard.type(os.sep + os.path.basename(plain))
        assert _folder_list(page)["entries"] == [plain, "Choose ..."]
        page.keyboard.press("Enter")
        assert not _folder_list(page)["open"]
        page.wait_for_function(_FOLDER_IS_JS, arg=plain, timeout=15000)
        assert wait_for(
            lambda: [f["workDir"] for f in _sent(frames, "pickWorkDir")] == [plain, repo, plain]
        )
        assert page.evaluate(_STRIP_JS)["workdir"]["shown"] == f"\u200e{plain}\u200e"
    finally:
        context.close()


def test_narrow_window_composer_ends_at_the_switcher_and_a_file_leaves_the_strip(browser, harness):
    """In a narrow window a mouse drives, the composer ends where the
    screen switcher begins, with no strip between them; a file shown in
    the chat's place leaves the strip where it is."""
    context, page, _ = _open(browser, harness, "phone")
    try:
        _dismiss_toasts(page)
        home = _place(page)
        composer, switcher = _rect(page, "#input-area"), _rect(page, "#phone-nav")
        assert composer["height"] > 0 and switcher["height"] > 0, (composer, switcher)
        assert composer["bottom"] == pytest.approx(switcher["top"], abs=0.5), (composer, switcher)
        # A file of the Explorer, in the task-info drawer, takes the chat's place.
        page.click("#meta-drawer-btn")
        page.wait_for_selector("#meta-panel.open", timeout=15000)
        _show_view(page, "explorer")
        _explorer_row(page, "feature.txt").click()
        page.wait_for_selector("body.content-tab-open", state="attached", timeout=15000)
        _wait_screen(page, "file")
        assert _place(page) == home
        assert _rect(page, "#content-tab-bar")["top"] == pytest.approx(
            home["strip"]["bottom"], abs=0.5
        )
    finally:
        context.close()


@pytest.mark.parametrize("top, bottom", [(0, 0), (47, 34)])
def test_on_a_touch_phone_the_strip_stands_under_the_status_bar(browser, harness, top, bottom):
    """On a phone the strip's line begins under the status bar's inset
    and each name is a row a finger presses.  A tap on the lowest part
    of the folder's row opens the folder list, which hangs under the
    strip, ends inside the window and sets its entries larger than the
    names on the strip.  A list of more projects than the window has
    room for ends over the page's room under a drop-down: 16px, or the
    home indicator's inset where that is more."""
    ids = _make_projects(harness, [f"Project {n:02d}" for n in range(1, 41)])
    context, page, _, received = _open_phone_page(browser, harness)
    try:
        context.new_cdp_session(page).send(
            "Emulation.setSafeAreaInsetsOverride", {"insets": {"top": top, "bottom": bottom}}
        )
        _wait_for_boot(page, received)
        page.wait_for_selector(_FOLDER_BTN + " .strip-select-label:not(:empty)", timeout=15000)
        _dismiss_toasts(page)
        seen = _place(page, touch=True, inset=top)
        row = seen["buttons"][1]
        page.touchscreen.tap((row["left"] + row["right"]) / 2, row["bottom"] - 2)
        page.wait_for_selector(_FOLDER_BTN + '[aria-expanded="true"]', timeout=15000)
        assert _folder_list(page)["open"]
        popup = _rect(page, _FOLDER_LIST)
        assert popup["top"] >= seen["strip"]["bottom"], (popup, seen)
        assert popup["bottom"] <= seen["window"][1] - 8, (popup, seen)
        assert page.evaluate(_FONT_PX_JS, _FOLDER_LIST + " .search-select-item") > page.evaluate(
            _FONT_PX_JS, _FOLDER_BTN + " .strip-select-label"
        )
        gap = page.evaluate(_DROPDOWN_GAP_JS)
        assert gap == max(16, bottom)
        page.keyboard.press("Escape")
        page.wait_for_selector(_FOLDER_BTN + '[aria-expanded="false"]', timeout=15000)
        row = seen["buttons"][2]
        page.touchscreen.tap((row["left"] + row["right"]) / 2, row["bottom"] - 2)
        page.wait_for_selector(_PROJECT_BTN + '[aria-expanded="true"]', timeout=15000)
        holds, shows = page.evaluate(_LIST_ROOM_JS)
        assert holds > shows > 0, (holds, shows)
        assert _rect(page, _PROJECT_LIST)["bottom"] <= seen["window"][1] - gap, seen
    finally:
        context.close()
        _delete_projects(harness, ids)


# The panel that fills the window: its id and its box (left, top, right,
# bottom).
_EXPANDED_JS = """() => {
  const panel = document.querySelector('.kiss-expanded');
  const r = panel.getBoundingClientRect();
  return [panel.id, r.left, r.top, r.right, r.bottom];
}"""
# The expand buttons a press reaches whose panel does not fill the
# window, by a selector each: the buttons carry no id.
_EXPAND_BUTTONS_JS = """() => Array.from(
  document.querySelectorAll('.kiss-expand-btn[aria-expanded="false"]'))
  .filter(button => {
    const r = button.getBoundingClientRect();
    return button.contains(document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2));
  })
  .map(button => {
    button.dataset.stripTest = button.getAttribute('aria-label');
    return `.kiss-expand-btn[data-strip-test="${button.dataset.stripTest}"]`;
  })"""
# The notice in which KISS Office says that it cannot open the app of a
# tile (the app as the tile's data-office-app names it): the machine of
# the test is signed in to no tunnel server and has no Office.
_OFFICE_NOTICE = (
    '.kiss-notification[data-notification-id="office-open-error-{}"]:not([data-leaving])'
)


def test_strip_keeps_its_place_whatever_the_desktop_page_shows(browser, harness, suggested):
    """A file, the side panel collapsed to its Apps icon at the strip's
    end, every app of the Apps panel that opens in this page (the Baby
    TV is a page of its own), the settings and the Projects page, a
    pane that is moved and one that is sized leave the strip where it
    is, and so does each panel that fills the window (the content
    pane, the Recommendations and the chat), which begins under the
    strip and ends at the window's edges (the content pane at the
    handle of the side panel, which stays beside it)."""
    context, page, _ = _open(browser, harness, "desktop", 1280, 800)
    try:
        _dismiss_toasts(page)
        home = _place(page)
        width, height = home["window"]
        _open_file(page)
        assert _place(page) == home
        # The side panel collapses to the Apps icon at the strip's end,
        # past the strip's line, and the icon brings it back.  (Before
        # the tiles: what some of them say, an error that stays, lies
        # over the panel's corner, where the "_" is.)
        page.click("#meta-collapse-btn")
        assert _place(page) == home
        assert home["line"][-1]["right"] <= _rect(page, "#meta-apps-btn")["left"]
        page.click("#meta-apps-btn")
        assert _place(page) == home
        # The Explorer the file came from stands in the place of the
        # tiles: its back button brings them back.
        _show_view(page, "launcher")
        assert _place(page) == home
        tiles = page.locator("#meta-launcher .launcher-tile:visible:not(#simpleapp-btn)")
        ids = tiles.evaluate_all("tiles => tiles.map(tile => tile.id)")
        assert len(ids) > 3, ids
        for tile in ids:
            # What an app says as it opens lies over the tiles' corner.
            _dismiss_toasts(page)
            page.click("#" + tile)
            assert _place(page) == home, tile
            # An app opens in the place of the tiles too.
            if tile.endswith("-app-btn"):
                page.click("#meta-app-back")
            # KISS Office is asked for one app at a time and answers
            # later, in a notice that stays over the window's corner:
            # each is up before the next press, so none comes after
            # the last of them is closed.
            office = page.get_attribute("#" + tile, "data-office-app")
            if office:
                page.wait_for_selector(_OFFICE_NOTICE.format(office))
        _dismiss_toasts(page)
        page.click("#projects-row")
        page.wait_for_selector(".projects-tab-view .projects-new-btn", state="visible")
        assert _place(page) == home
        page.click("#settings-row")
        page.wait_for_selector("#settings-panel.open")
        assert _place(page) == home
        page.keyboard.press("Escape")
        page.wait_for_selector("#settings-panel:not(.open)", state="attached")
        # The Chats pane goes one place to the right; the content pane gets narrower.
        page.focus(_grip("sidebar"))
        page.keyboard.press("ArrowRight")
        page.focus("#pane-resizer")
        page.keyboard.press("ArrowLeft")
        assert _place(page) == home
        # The Recommendations have their button with the card of the
        # task the daemon suggests.
        page.wait_for_selector(_CARD_BTN, state="visible", timeout=30000)
        filled = []
        for button in page.evaluate(_EXPAND_BUTTONS_JS):
            page.click(button)
            page.wait_for_selector(".kiss-expanded", state="attached")
            assert _place(page) == home, button
            panel = page.evaluate(_EXPANDED_JS)
            filled.append(panel[0])
            if panel[0] != "app":
                # The side panel stays beside the content pane, which
                # ends at the panel's handle.
                beside = panel[0] == "content-pane"
                right = _rect(page, "#meta-resizer")["left"] if beside else width
                assert 0 < right <= width, (button, right)
                assert panel[1:] == [0, home["strip"]["bottom"], right, height], (button, panel)
            page.keyboard.press("Escape")
            page.wait_for_selector(".kiss-expanded", state="detached")
        assert sorted(filled) == ["app", "content-pane", "meta-recommendations"]
    finally:
        context.close()


def test_strip_keeps_its_place_on_every_screen_of_a_phone(browser, harness, suggested):
    """The strip stands at the same place on the Chats, the Agent, the
    Content and the Apps screen, under a card a finger holds half way,
    with the composer open, with the keyboard up and under a sub panel
    that fills the window; the cards and that panel begin under it.
    Held sideways and under a status bar it is the top middle still."""
    context, page, _ = _open(browser, harness, "phone", 390, 844, touch=True)
    try:
        _dismiss_toasts(page)
        home = _place(page, touch=True)
        under = home["strip"]["bottom"]
        for screen, card in (("chats", "#sidebar"), ("info", "#meta-panel")):
            page.tap(f"#phone-nav [data-screen={screen}]")
            _wait_screen(page, screen)
            assert _place(page, touch=True) == home, screen
            assert _rect(page, card)["top"] == under, screen
        # A file of the Explorer is the Content screen.
        _show_view(page, "explorer")
        _explorer_row(page, "feature.txt").tap()
        _wait_screen(page, "file")
        assert _place(page, touch=True) == home
        assert _rect(page, "#content-tab-bar")["top"] == pytest.approx(under, abs=0.5)
        page.tap("#phone-nav [data-screen=chat]")
        _wait_screen(page, "chat")
        # The Chats card follows a finger part of the way over the chat.
        _put_finger(page, 60, 200)
        assert 100 < _rect(page, "#sidebar")["right"] < 200
        assert _place(page, touch=True) == home
        _lift_finger(page, 200)
        page.tap("#phone-nav [data-screen=chat]")
        _wait_screen(page, "chat")
        # The composer a phone starts without, then the keyboard: Chromium
        # has none, so the layout keeps its height and the display
        # shrinks.  A layout of that height is wider there than the
        # phone's (650px): the strip is the top middle of it, as tall.
        page.tap("#input-drawer-btn")
        page.wait_for_selector("#task-input", state="visible")
        assert _place(page, touch=True) == home
        viewport = page.locator('meta[name="viewport"]')
        was = viewport.get_attribute("content")
        viewport.evaluate(
            "meta => { meta.content = 'height=844,initial-scale=1,maximum-scale=1'; }"
        )
        page.tap("#task-input")
        page.set_viewport_size({"width": 390, "height": 506})
        page.wait_for_function(
            "document.body.style.getPropertyValue('--phone-keyboard') === '338px'", timeout=5000
        )
        assert _place(page, touch=True)["strip"]["bottom"] == under
        page.set_viewport_size({"width": 390, "height": 844})
        viewport.evaluate("(meta, content) => { meta.content = content; }", was)
        page.wait_for_function(
            "document.body.style.getPropertyValue('--phone-keyboard') === '0px'", timeout=5000
        )
        page.evaluate("document.activeElement.blur()")
        assert _place(page, touch=True) == home
        # The Recommendations, which have a card, fill the window under the strip.
        page.wait_for_selector(_CARD_BTN, state="visible", timeout=30000)
        page.evaluate("PanelExpand.expand(document.getElementById('meta-recommendations'))")
        page.wait_for_selector("#meta-recommendations.kiss-expanded", state="attached")
        assert _place(page, touch=True) == home
        assert page.evaluate(_EXPANDED_JS) == ["meta-recommendations", 0, under, 390, 844]
        page.keyboard.press("Escape")
        page.wait_for_selector(".kiss-expanded", state="detached")
        # Held sideways, and under the status bar of a Home Screen app.
        page.set_viewport_size({"width": 844, "height": 390})
        assert _place(page, touch=True)["window"] == [844, 390]
        page.evaluate(_SET_SAFE_TOP_JS, 47)
        assert _place(page, touch=True, inset=47)["strip"]["bottom"] == under + 47
    finally:
        context.close()


# In these windows the folder list reaches the notices wherever the
# names of the machine and the folder put its button: in the narrowest
# window of the desktop page the list (420 px from its button's left
# edge on) ends inside the notices' 450 px at the right edge, and in a
# phone's both are as wide as the window.  In a wider window a long
# folder moves the button so far left that the list ends short of the
# notices: so the temp folder of macOS does at 1280 px.
@pytest.mark.parametrize(
    "layout, width, height", [("desktop", 900, 800), ("phone", 320, 568)], ids=_LAYOUTS
)
def test_an_open_list_lies_over_every_other_layer_and_the_reconnect_bar_hangs_under_the_strip(
    browser, harness, suggested, layout, width, height
):
    """A notice comes up under the strip where the folder list hangs:
    the open list lies over it, also while the chat or a sub panel
    fills the window (the Recommendations have a card, whose corner
    holds their button).  The bar that tells of a lost connection hangs
    under the strip, which keeps its place and is covered by nothing."""
    context, page, _ = _open(browser, harness, layout, width, height)
    try:
        page.wait_for_selector(_CARD_BTN, state="visible", timeout=30000)
        _dismiss_toasts(page)
        home = _place(page)
        screens = ["chat", "info"] if layout == "phone" else ["chat"]
        filled = []
        for screen in screens:
            if layout == "phone":
                page.click(f"#phone-nav [data-screen={screen}]")
                _wait_screen(page, screen)
            # None of the window's panels first, then each that fills it.
            for button in [None, *page.evaluate(_EXPAND_BUTTONS_JS)]:
                if button:
                    page.click(button)
                    page.wait_for_selector(".kiss-expanded", state="attached")
                    filled.append(page.evaluate(_EXPANDED_JS)[0])
                page.evaluate(_NOTICE_JS)
                page.wait_for_function(_NOTICE_IS_STILL_JS)
                page.click(_FOLDER_BTN)
                assert page.evaluate(_OVER_THE_LIST_JS) == {"crossed": True, "over": []}, button
                page.keyboard.press("Escape")
                assert not _folder_list(page)["open"], button
                _dismiss_toasts(page)
                if button:
                    page.keyboard.press("Escape")
                    page.wait_for_selector(".kiss-expanded", state="detached")
        assert {"app", "meta-recommendations"} <= set(filled), filled
        assert page.evaluate(_LOST_CONNECTION_BAR_TOP_JS) >= home["strip"]["bottom"]
        assert _place(page) == home
    finally:
        context.close()


def test_a_press_inside_a_frame_closes_an_open_list(browser, harness):
    """A press inside the frame of a page shown beside the chat, of
    which this page hears nothing, closes the open folder list.  The
    page keeps the chat it started on: a new chat's welcome, drawn when
    the daemon answers, would take the link of the file with it."""
    shown = Path(harness.work_dir) / "strip_frame.html"
    shown.write_text('<!DOCTYPE html><p id="text">A page of its own</p>', encoding="utf-8")
    context, page, _ = _open_page(browser, harness, 1280)
    try:
        _inject_file_link(page, str(shown), "lnk-strip-frame")
        page.click("#lnk-strip-frame")
        page.wait_for_selector(_FRAME, timeout=30000)
        page.click(_FOLDER_BTN)
        assert _folder_list(page)["open"]
        # The press lands in the frame's lower left corner, clear of the list.
        frame = _rect(page, _FRAME)
        assert frame["bottom"] - 20 > _rect(page, _FOLDER_LIST)["bottom"], frame
        page.mouse.click(frame["left"] + 20, frame["bottom"] - 20)
        page.wait_for_selector(_FOLDER_BTN + '[aria-expanded="false"]', timeout=15000)
        assert not _folder_list(page)["open"]
    finally:
        context.close()
        shown.unlink()


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_marked_entry_stays_in_sight_in_a_list_longer_than_the_window(browser, harness, layout):
    """A list of more projects than fit under the strip scrolls.  The
    entry in use is in sight when the list opens, the mark is in sight
    after it went all the way up and all the way down again, and a
    window made lower keeps the list inside it, the mark in sight."""
    names = [f"Project {n:02d}" for n in range(1, 41)]
    ids = _make_projects(harness, names)
    context, page, _ = _open(browser, harness, layout)
    try:
        pick_in_strip(page, "chat-project", ids[-1])
        page.click(_PROJECT_BTN)
        _assert_marked_in_sight(page, names[-1])
        for key, name in (("ArrowUp", "Default"), ("ArrowDown", names[-1])):
            for _ in names:
                page.keyboard.press(key)
            _assert_marked_in_sight(page, name)
        page.set_viewport_size({"width": page.evaluate(_WINDOW_JS)[0], "height": 448})
        page.wait_for_function(_LIST_ENDS_INSIDE_JS, timeout=15000)
        _assert_marked_in_sight(page, names[-1])
    finally:
        context.close()
        _delete_projects(harness, ids)


def test_a_list_closes_when_the_page_hides_its_drop_down(browser, harness):
    """A list on the page stays open when the keyboard leaves its search
    box.  When the last project is deleted elsewhere the project
    drop-down leaves the strip and its open list closes, the keyboard
    still elsewhere: Escape then closes the settings, and a project
    made later brings the drop-down back with its list closed.  A list
    opened in the instant the news arrives, which the browser never
    laid out, closes too."""
    ids = _make_projects(harness, ["Paper"])
    context, page, _ = _open(browser, harness, "desktop")
    try:
        page.wait_for_selector(_PROJECT_BTN, state="visible", timeout=15000)
        page.click("#settings-row")
        page.wait_for_selector("#settings-panel.open")
        page.click(_PROJECT_BTN)
        page.focus("#settings-panel-close")
        assert page.evaluate(_FOCUS_IS_ON_JS, "#settings-panel-close")
        assert page.get_attribute(_PROJECT_BTN, "aria-expanded") == "true"
        assert page.locator(_PROJECT_LIST).is_visible()

        _delete_projects(harness, ids)
        ids = []
        page.wait_for_selector(
            _PROJECT_BTN + '[aria-expanded="false"]', state="attached", timeout=15000
        )
        assert page.locator(_PROJECT_BTN).is_hidden()
        page.keyboard.press("Escape")
        page.wait_for_selector("#settings-panel:not(.open)", state="attached")

        ids = _make_projects(harness, ["Paper"])
        page.wait_for_selector(_PROJECT_BTN, state="visible", timeout=15000)
        assert page.get_attribute(_PROJECT_BTN, "aria-expanded") == "false"
        assert page.locator(_PROJECT_LIST).is_hidden()

        page.evaluate(_PRESS_AS_THE_LAST_PROJECT_GOES_JS, _PROJECT_BTN)
        _delete_projects(harness, ids)
        ids = []
        page.wait_for_function("window.pressOpened === true", timeout=15000)
        page.wait_for_selector(
            _PROJECT_BTN + '[aria-expanded="false"]', state="attached", timeout=15000
        )
    finally:
        context.close()
        _delete_projects(harness, ids)


# How many boxes the strip has, and whether the top middle of the window,
# where its line stands in the app, is the loading cover's.
_UNDER_THE_COVER_JS = """() => ({
  boxes: document.getElementById('top-strip').getClientRects().length,
  cover: !!document.elementFromPoint(innerWidth / 2, 4)?.closest('#kiss-server-loading'),
})"""


def test_the_strip_is_not_drawn_over_the_loading_cover(browser):
    """While the page waits for a daemon that does not answer, the cover
    is the window: the strip has no box, and the top middle of the
    window, where the strip's line stands in the app, is the cover's.
    (The password view is the page in the same way:
    ``test_inline_dialogs.py`` finds no child of the app laid out
    beside it.)"""
    with _window(browser) as (page, url):
        page.goto(url)
        page.wait_for_selector("#kiss-server-loading", state="visible")
        assert page.evaluate(_UNDER_THE_COVER_JS) == {"boxes": 0, "cover": True}
