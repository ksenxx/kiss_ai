# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.server.test_explorer_scm_commands are used by param name)
"""End-to-end browser tests for the strip along the bottom of the window.

``#bottom-strip`` names the machine and the working directory of the chat
on screen in one line under every pane of the page.  Nothing of them is
left at the top of the chat, which starts with the transcript, the
chat's expand button in its top right corner.  Each name is a button
that opens a list with a search box over itself; the ``<select>`` behind
it is never shown.  On a phone the strip lies under the composer, and a
file shown in the chat's place takes it away.

Every test drives a REAL headless Chromium (Playwright) against a REAL
:class:`RemoteAccessServer` over ``wss://`` whose work dir is a REAL git
repository, in a 1280x900 window ("desktop") and a 390x844 one ("phone").
The numbers are element boxes (``getBoundingClientRect``).  No mocks.
"""

from __future__ import annotations

import os
import sys

import pytest

from kiss.tests.conftest import pick_in_strip, wait_for
from kiss.tests.server.test_explorer_scm_commands import (
    _request,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_pane_layout import _grip, _open_file, _rect
from kiss.tests.webapp.test_phone_machine_dropdown import _open_phone_page, _wait_for_boot
from kiss.tests.webapp.test_remote_contrast_and_phone_header import _STRIP_JS
from kiss.tests.webapp.test_remote_tricks_sheet_chat_pane import (
    _APP_PADDING_TOP_JS,
    _TAKES_PRESS_JS,
)
from kiss.tests.webapp.test_workspace_sections import (
    _explorer_row,
    _open_page,
    _open_page_mobile,
    _sent,
    _set_work_dir,
    _show_view,
    browser,  # noqa: F401  (module fixture used by param name)
)

_LAYOUTS = ["desktop", "phone"]
_STRIP = "#bottom-strip"
_MACHINE_BTN = "#chat-machine-wrap .strip-select-btn"
_FOLDER_BTN = "#chat-workdir-wrap .strip-select-btn"
_FOLDER_LIST = "#chat-workdir-wrap .search-select"
_PROJECT_BTN = "#chat-project-wrap .strip-select-btn"
_PROJECT_LIST = "#chat-project-wrap .search-select"
_EXPAND_BTN = "#app > .kiss-expand-btn"
# How far from the transcript's top right corner the expand button may be.
_CORNER = 24

_WINDOW_JS = "[innerWidth, innerHeight]"
_PAGE_WIDTH_JS = "document.documentElement.scrollWidth"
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
# Whether the project list begins inside the window.
_LIST_BEGINS_INSIDE_JS = """() => document.querySelector('#chat-project-wrap .search-select')
  .getBoundingClientRect().top >= 0"""
# On a phone: how far above the window's lower edge the strip ends, how
# far above it the lowest thing on the strip's line ends, and the room the
# page keeps under a drop-down (--dropdown-gap of main.css), in px.
_CLEARANCE_JS = """() => {
  const strip = document.getElementById('bottom-strip');
  const line = Array.from(
    strip.querySelectorAll('#bottom-strip-icon, #bottom-strip-sep, .strip-select-label'),
    part => part.getBoundingClientRect().bottom);
  return {
    phone: document.body.classList.contains('remote-mobile'),
    strip: innerHeight - strip.getBoundingClientRect().bottom,
    line: innerHeight - Math.max(...line),
    gap: parseFloat(
      getComputedStyle(document.documentElement).getPropertyValue('--dropdown-gap')),
  };
}"""
# The computed font size, in px, of the first element matching a selector.
_FONT_PX_JS = """sel => parseFloat(getComputedStyle(document.querySelector(sel)).fontSize)"""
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


def _open(browser, harness, layout: str):
    """The page in a 1280x900 window (*layout* ``desktop``) or a 390x844
    one (``phone``), on a chat of its own in the repository: a page
    starts on the chat an earlier test left, with the folder picked
    there.  Returns ``(context, page, sent_frames)``."""
    if layout == "desktop":
        opened = _open_page(browser, harness, 1280)
    else:
        opened = _open_page_mobile(browser, harness, 390, 844)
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


def _assert_marked_in_sight(page, name: str) -> None:
    """The project list holds more than it shows, lies inside the
    window, 8px or more above its lower edge, and shows the whole of
    its marked entry, which is *name*."""
    seen = page.evaluate(_MARKED_JS)
    assert seen["holds"] > seen["shows"] > 0, seen
    assert seen["marked"] == name, seen
    assert seen["list"]["top"] - 0.5 <= seen["at"]["top"], seen
    assert seen["at"]["bottom"] <= seen["list"]["bottom"] + 0.5, seen
    assert seen["popup"]["top"] >= 0, seen
    assert seen["popup"]["bottom"] <= page.evaluate(_WINDOW_JS)[1] - 8, seen


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_strip_is_one_line_along_the_bottom_edge_of_the_window(browser, harness, layout):
    """The strip spans the window's bottom edge and holds the icon, the
    machine, ">" and the folder on one line.  A folder longer than the
    line is cut at its beginning; nothing wraps or scrolls sideways.
    The names are set in the page's base font size."""
    context, page, _ = _open(browser, harness, layout)
    try:
        width, height = page.evaluate(_WINDOW_JS)
        assert page.evaluate(_FONT_PX_JS, _FOLDER_BTN + " .strip-select-label") == page.evaluate(
            _FONT_PX_JS, "html"
        )
        strip = _rect(page, _STRIP)
        assert [strip["left"], strip["right"], strip["bottom"]] == [0, width, height], strip
        assert 0 < strip["height"] < 32, strip
        line = [
            _rect(page, part)
            for part in ("#bottom-strip-icon", _MACHINE_BTN, "#bottom-strip-sep", _FOLDER_BTN)
        ]
        for part in line:
            assert part["width"] > 0, line
            assert strip["top"] <= part["top"] and part["bottom"] <= strip["bottom"], line
        for left, right in zip(line, line[1:]):
            assert left["right"] <= right["left"], line
        assert page.inner_text("#bottom-strip-sep") == ">"
        assert page.evaluate(_PAGE_WIDTH_JS) <= width

        # A real folder whose path is longer than the window is wide.
        # Windows creates no folder whose path has 248 characters or
        # more (MAX_PATH less the room for a file name): the nesting
        # stops short of that there.
        long_dir = harness.tmpdir
        for n in range(12):
            deeper = os.path.join(long_dir, f"a-folder-with-a-long-name-{n}")
            if sys.platform == "win32" and len(deeper) >= 248:
                break
            long_dir = deeper
        os.makedirs(long_dir, exist_ok=True)
        _set_work_dir(page, long_dir)
        page.wait_for_function(_FOLDER_IS_JS, arg=long_dir, timeout=15000)
        name = page.evaluate(_STRIP_JS)["workdir"]
        assert name["shown"] == f"\u200e{long_dir}\u200e", name
        assert name["cut"] and name["endShown"] and not name["startShown"], name
        assert _rect(page, _STRIP) == strip
        assert _rect(page, _FOLDER_BTN)["right"] <= width
        assert page.evaluate(_PAGE_WIDTH_JS) <= width
    finally:
        context.close()


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_nothing_of_the_header_is_left_at_the_top_of_the_chat(browser, harness, layout):
    """The chat pane starts with the transcript, and the selects behind
    the strip's names are neither shown nor focusable."""
    context, page, _ = _open(browser, harness, layout)
    try:
        assert page.locator("#chat-header").count() == 0
        if layout == "desktop":
            pane_top = _rect(page, _grip("chat"))["bottom"]
        else:
            pane_top = page.evaluate(_APP_PADDING_TOP_JS)
        assert pane_top > 0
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


def test_file_beside_the_chat_leaves_the_strip_under_every_pane(browser, harness):
    """With the content pane open its tab row heads its column; the row
    beside it in the chat's column is as high and holds the expand
    button, the transcript starts under it, and the strip still spans
    the window under every pane."""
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
        assert [strip["left"], strip["right"], strip["bottom"]] == [0, width, height], strip
        for pane in ("#sidebar", "#meta-panel", "#content-tab-area", "#input-area"):
            assert _rect(page, pane)["bottom"] == pytest.approx(strip["top"], abs=0.5), pane
    finally:
        context.close()


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_folder_list_opens_over_its_button_and_searches(browser, harness, layout):
    """A click on the folder's name opens its list upward, inside the
    window, with the keyboard in the search box and the folder in use
    marked.  Typing narrows the folders and leaves "Choose ...".
    Escape, Tab and a press elsewhere close the list."""
    repo, plain = str(harness.work_dir), str(harness.plain_dir)
    context, page, _ = _open(browser, harness, layout)
    try:
        _set_work_dir(page, plain)
        page.wait_for_function(_FOLDER_IS_JS, arg=plain, timeout=15000)
        width, _height = page.evaluate(_WINDOW_JS)
        page.click(_FOLDER_BTN)
        popup, button = _rect(page, _FOLDER_LIST), _rect(page, _FOLDER_BTN)
        assert popup["height"] > 0 and popup["bottom"] <= button["top"], (popup, button)
        assert popup["left"] >= 0 and popup["top"] >= 0 and popup["right"] <= width, popup
        if layout == "phone":
            assert popup["width"] >= 300, popup
        seen = _folder_list(page)
        assert seen["open"] and seen["typing"], seen
        assert seen["inUse"] == [plain], seen
        assert repo in seen["entries"] and seen["entries"][-1] == "Choose ...", seen

        # What is typed narrows the folders, whatever its case ...
        page.keyboard.type(os.sep + os.path.basename(repo).upper())
        assert _folder_list(page)["entries"] == [repo, "Choose ..."]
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
                page.click("#bottom-strip-icon")
            assert not _folder_list(page)["open"], close
    finally:
        context.close()


def test_a_pick_in_the_folder_list_reaches_the_daemon(browser, harness):
    """"Choose ..." opens the folder picker.  A folder picked by typing
    part of its name and pressing Enter is sent to the daemon, and the
    strip names it."""
    repo, plain = str(harness.work_dir), str(harness.plain_dir)
    context, page, frames = _open(browser, harness, "desktop")
    try:
        page.click(_FOLDER_BTN)
        page.locator(_FOLDER_LIST + " .search-select-item", has_text="Choose ...").click()
        page.wait_for_selector("#folder-picker", state="visible", timeout=15000)
        assert not _folder_list(page)["open"]
        # The picker takes the plain folder beside the repository: the
        # chat is in it now, and the list offers both.
        page.fill("#folder-picker .folder-picker-input", plain)
        _dismiss_toasts(page)
        page.click("#folder-picker .folder-picker-select")
        page.wait_for_function(_FOLDER_IS_JS, arg=plain, timeout=15000)
        assert wait_for(lambda: [f["workDir"] for f in _sent(frames, "pickWorkDir")] == [plain])

        page.click(_FOLDER_BTN)
        page.keyboard.type(os.sep + os.path.basename(repo))
        assert _folder_list(page)["entries"] == [repo, "Choose ..."]
        page.keyboard.press("Enter")
        assert not _folder_list(page)["open"]
        page.wait_for_function(_FOLDER_IS_JS, arg=repo, timeout=15000)
        assert wait_for(
            lambda: [f["workDir"] for f in _sent(frames, "pickWorkDir")] == [plain, repo]
        )
        assert page.evaluate(_STRIP_JS)["workdir"]["shown"] == f"\u200e{repo}\u200e"
    finally:
        context.close()


def test_phone_composer_ends_at_the_strip_and_a_file_takes_the_strip_away(browser, harness):
    """On a phone the composer ends where the strip begins; a file shown
    in the chat's place leaves no strip."""
    context, page, _ = _open(browser, harness, "phone")
    try:
        composer, strip = _rect(page, "#input-area"), _rect(page, _STRIP)
        assert composer["height"] > 0 and strip["height"] > 0, (composer, strip)
        assert composer["bottom"] == pytest.approx(strip["top"], abs=0.5), (composer, strip)
        # A file of the Explorer, in the task-info drawer, takes the chat's place.
        _dismiss_toasts(page)
        page.click("#meta-drawer-btn")
        page.wait_for_selector("#meta-panel.open", timeout=15000)
        _show_view(page, "explorer")
        _explorer_row(page, "feature.txt").click()
        page.wait_for_selector("body.content-tab-open", state="attached", timeout=15000)
        assert _rect(page, _STRIP)["height"] == 0
    finally:
        context.close()


@pytest.mark.parametrize("inset", [0, 34])
def test_on_a_touch_phone_the_drop_downs_stand_clear_of_the_lower_edge(browser, harness, inset):
    """On a phone with a touch screen the strip still ends at the window's
    lower edge, and what its line shows ends a gap above that edge: 16px,
    or the bottom safe-area inset of a phone with a home indicator.  A
    tap in the gap under the folder's name opens the folder list, which
    ends above the gap as well and sets its entries larger than the
    names on the strip."""
    context, page, _, received = _open_phone_page(browser, harness)
    try:
        context.new_cdp_session(page).send(
            "Emulation.setSafeAreaInsetsOverride", {"insets": {"bottom": inset}}
        )
        _wait_for_boot(page, received)
        page.wait_for_selector(_FOLDER_BTN + " .strip-select-label:not(:empty)", timeout=15000)
        _dismiss_toasts(page)
        height = page.evaluate(_WINDOW_JS)[1]
        seen = page.evaluate(_CLEARANCE_JS)
        assert seen["phone"], seen
        assert seen["gap"] == max(16, inset), seen
        assert seen["strip"] == 0 and seen["line"] >= seen["gap"], seen
        name = _rect(page, _FOLDER_BTN + " .strip-select-label")
        page.touchscreen.tap(name["left"] + name["width"] / 2, height - 2)
        page.wait_for_selector(_FOLDER_BTN + '[aria-expanded="true"]', timeout=15000)
        assert _folder_list(page)["open"]
        assert height - _rect(page, _FOLDER_LIST)["bottom"] >= seen["gap"]
        assert page.evaluate(_FONT_PX_JS, _FOLDER_LIST + " .search-select-item") > page.evaluate(
            _FONT_PX_JS, _FOLDER_BTN + " .strip-select-label"
        )
    finally:
        context.close()


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_marked_entry_stays_in_sight_in_a_list_longer_than_the_window(browser, harness, layout):
    """A list of more projects than fit over the strip scrolls.  The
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
        page.wait_for_function(_LIST_BEGINS_INSIDE_JS, timeout=15000)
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
