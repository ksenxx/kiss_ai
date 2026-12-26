# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.webapp.test_history_pinned are re-exported for pytest by
#   name)
"""A chat moved between projects in the Chats sidebar, against a real daemon in a real Chromium.

A chat of the user's own is dragged by its header onto a project's
panel, which takes it into that project, and -- a chat that is in a
project -- onto the "Remove from project" bar under the list, which
takes it out.  On a touch screen a finger held on the header lifts the
chat and drags it likewise.  "Move to project" of the chat's "…" menu
lists the same places, for the keyboard and for a project that is out
of sight.  The daemon keeps the move in its history database
(``setChatProject``) and tells every page, so another browser lists
the chat where it went.  A move the daemon refuses is undone on the
page, which says why.

Real daemon (``RemoteAccessServer``) with its own history database,
real Chromium (Playwright) driven with the real mouse: the drag and
the drop are the browser's own, its ``DataTransfer`` included.  The
finger is the browser's too: its touches are put in through the
DevTools protocol, and the browser makes the pointer and touch events
of them.  What the page does before the daemon answers, and every
place where a drop moves nothing, is tested in jsdom:
``webapp/test/historyProjects.test.js``.
"""

from __future__ import annotations

import contextlib
import functools
import re
import time

import pytest
from playwright.sync_api import CDPSession, Locator, Page, expect

from kiss.agents.sorcar import persistence
from kiss.tests.webapp.test_history_filter_menu import _after_frames, _after_page_timers
from kiss.tests.webapp.test_history_panel_tints import _var_color
from kiss.tests.webapp.test_history_pinned import (
    _DAY,
    _FOLD,
    _MORE,
    _TIMEOUT,
    _expect_list,
    _header,
    _noon_today,
    _open,
    _project,
    _seed,
    _seed_project,
    browser,  # noqa: F401  (module fixture used by param name)
    harness,  # noqa: F401  (module fixture used by param name)
)

pytestmark = pytest.mark.timeout(240)

_DESKTOP = {"viewport": {"width": 1280, "height": 800}}
_PHONE = {"viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True}
_DROP_TARGET = re.compile(r"\bhistory-drop-target\b")


def _panel(page: Page, project_id: str) -> Locator:
    """The panel of project *project_id*."""
    return page.locator(f'#history-list .history-project[data-project-id="{project_id}"]')


# Whether no row of the Chats list is on its way: what still runs there
# is the stylesheet's (the mark of a running task).
_LIST_AT_REST_JS = """() => document.querySelector('#history-list')
  .getAnimations({subtree: true}).every(run => run.animationName || run.transitionProperty)"""


def _centre(locator: Locator) -> tuple[float, float]:
    """The middle of *locator*, which is on screen.

    Playwright finds the element, then asks the browser for its box.
    The list is built anew when rows come from the daemon -- after a
    move, those of every unfolded project, which the page asks for
    again -- and an element the list has replaced in between has no
    box: the one that took its place, in the same spot, is measured.
    The rows of a list built anew glide to their places
    (``settleHistoryRows`` of main.js): the box is read where they rest.
    """
    deadline = time.monotonic() + _TIMEOUT / 1000
    while True:
        left_ms = (deadline - time.monotonic()) * 1000
        assert left_ms > 0, locator
        locator.page.wait_for_function(_LIST_AT_REST_JS, timeout=left_ms)
        box = locator.bounding_box(timeout=left_ms)
        assert time.monotonic() < deadline, locator
        if box is not None:
            return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def _drag(page: Page, header: Locator, target: Locator, shows: Locator, steps: int = 10) -> None:
    """Drag a chat by its header onto *target* with the mouse and drop it there.

    The pointer goes to *target* in *steps* moves.  In one move it
    comes over the target and the chat is dropped at once: the browser
    has said ``dragenter`` alone by then, no ``dragover`` yet.  The
    drop is made once *shows* -- the panel of the project under the
    pointer, or the bar -- says that it would move the chat.
    """
    x, y = _centre(header.locator(".history-chat-title"))
    page.mouse.move(x, y)
    page.mouse.down()
    # The browser begins a drag once the pressed mouse has moved.
    page.mouse.move(x + 8, y + 8, steps=4)
    expect(target).to_be_visible()
    over_x, over_y = _centre(target)
    page.mouse.move(over_x, over_y, steps=steps)
    expect(shows).to_have_class(_DROP_TARGET)
    page.mouse.up()


def _touch(session: CDPSession, kind: str, x: float, y: float) -> None:
    """The finger's *kind* (``touchStart``, ``touchMove`` or ``touchEnd``) at (*x*, *y*)."""
    points = [] if kind == "touchEnd" else [{"x": x, "y": y}]
    session.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": points})


def _expect_project(chat_id: str, project_id: str) -> None:
    """Wait until the daemon's database has *chat_id* in *project_id* ("" for none)."""
    deadline = time.monotonic() + _TIMEOUT / 1000
    while persistence._chat_project(chat_id) != project_id:
        assert time.monotonic() < deadline, persistence._chat_project(chat_id)
        time.sleep(0.05)


def test_a_chat_is_dragged_into_a_project_and_out_of_it(browser, harness) -> None:
    """A chat dragged onto a folded project is in it at once, on the
    page, in the database and in another browser.  Dragged on to an
    unfolded project it is listed there with the project's own chat,
    and dropped on the bar that shows under the list meanwhile it is
    back under its day.  Nothing shows a drop once the drag is over,
    and a press that drags nothing still opens the chat.  The project
    of the chat on screen is filled as the chat's header is, folded or
    not."""
    today = _noon_today()
    paper = _seed_project("Paper", today - 30 * _DAY)
    site = _seed_project("Site", today - 20 * _DAY)
    chat_a = _seed("alpha one", "", today)
    chat_b = _seed("beta one", "", today - 600)
    persistence._set_chat_project(chat_b, paper)
    with contextlib.ExitStack() as windows:
        context, page = _open(browser, harness, **_DESKTOP)
        windows.callback(context.close)
        watching_context, watching = _open(browser, harness, **_DESKTOP)
        windows.callback(watching_context.close)
        errors: list[object] = []
        page.on("pageerror", functools.partial(errors.append))
        alpha = "chat:alpha one (Pin chat)"
        loose = ["sep:Today", alpha]
        folded = ["sep:Projects", "project:Paper (Pin project)", "project:Site (Pin project)"]
        _expect_list(page, folded + loose)
        bar = page.locator(".history-drop-bar")
        expect(bar).to_be_hidden()

        # Onto Site, which is folded, and dropped as soon as the pointer
        # is over it.  A project is listed by its newest task: Site,
        # which has the chat now, comes first.
        _drag(page, _header(page, chat_a), _project(page, site), _panel(page, site), steps=1)
        in_site = ["sep:Projects", "project:Site (Pin project)", "project:Paper (Pin project)"]
        _expect_list(page, in_site)
        expect(page.locator(".history-drop-target")).to_have_count(0)
        _expect_project(chat_a, site)
        _expect_list(watching, in_site)

        # On to Paper, both unfolded: listed with Paper's own chat.
        _project(page, site).locator(_FOLD).click()
        _project(page, paper).locator(_FOLD).click()
        _expect_list(
            page,
            [
                "sep:Projects",
                f"project:Site (Pin project){{{alpha}}}",
                "project:Paper (Pin project){chat:beta one (Pin chat)}",
            ],
        )
        _drag(page, _header(page, chat_a), _project(page, paper), _panel(page, paper))
        _expect_list(
            page,
            [
                "sep:Projects",
                f"project:Paper (Pin project){{{alpha} chat:beta one (Pin chat)}}",
                "project:Site (Pin project){No chats yet}",
            ],
        )
        _expect_project(chat_a, paper)

        # Out of its project: the bar shows while the chat is dragged,
        # and takes the drop.
        _drag(page, _header(page, chat_a), bar, bar)
        _expect_list(
            page,
            [
                "sep:Projects",
                "project:Paper (Pin project){chat:beta one (Pin chat)}",
                "project:Site (Pin project){No chats yet}",
            ]
            + loose,
        )
        expect(bar).to_be_hidden()
        _expect_project(chat_a, "")
        _expect_list(watching, folded + loose)

        # A press that drags nothing is a click: it opens the chat,
        # whose panel is then the one of the chat on screen.
        _header(page, chat_a).locator(".history-chat-title").click()
        expect(_header(page, chat_a).locator("xpath=..")).to_have_class(
            re.compile(r"\bhistory-active-chat\b")
        )

        # The chat on screen carries the brand's wash behind its bar,
        # and its project the selected row's fill, whether its panel is
        # folded or not; another project has none.
        _header(page, chat_b).locator(".history-chat-title").click()
        selected = _var_color(page, "--selected")
        expect(_header(page, chat_b)).to_have_css(
            "background-image", re.compile(r"^linear-gradient\(.*, linear-gradient\(")
        )
        expect(_project(page, paper)).to_have_css("background-color", selected)
        expect(_project(page, site)).not_to_have_css("background-color", selected)
        _project(page, paper).locator(_FOLD).click()
        expect(_panel(page, paper)).to_have_class(re.compile(r"\bcollapsed\b"))
        expect(_project(page, paper)).to_have_css("background-color", selected)
        assert not errors, errors


def test_the_menu_of_a_chat_moves_it_on_a_phone(browser, harness) -> None:
    """On a touch screen "Move to project" of a chat's menu lists the
    projects under it; a line moves the chat there and closes the
    menu.  For a chat that is in a project the list ends with "Remove
    from project", which takes it out."""
    today = _noon_today()
    paper = _seed_project("Paper", today - 30 * _DAY)
    _seed_project("Site", today - 20 * _DAY)
    chat_a = _seed("alpha one", "", today)
    context, page = _open(browser, harness, **_PHONE)
    try:
        page.click("#menu-btn")
        loose = ["sep:Today", "chat:alpha one (Pin chat)"]
        site_row = "project:Site (Pin project)"
        _expect_list(page, ["sep:Projects", site_row, "project:Paper (Pin project)"] + loose)
        header = _header(page, chat_a)
        menu = header.locator(":scope > .sidebar-item-actions")
        move = menu.locator(".history-chat-move")
        lines = menu.locator(".history-chat-move-target")
        labels = "lines => lines.map(line => line.getAttribute('aria-label'))"

        header.locator(_MORE).click()
        expect(move).to_have_attribute("aria-label", "Move to project")
        move.click()
        expect(menu).to_be_visible()
        expect(lines.first).to_be_focused()
        assert lines.evaluate_all(labels) == ["Move to Paper", "Move to Site"]
        lines.first.click()
        expect(menu).to_be_hidden()
        _expect_list(page, ["sep:Projects", "project:Paper (Pin project)", site_row])
        _expect_project(chat_a, paper)

        _project(page, paper).locator(_FOLD).click()
        header.locator(_MORE).click()
        move.click()
        assert lines.evaluate_all(labels) == ["Move to Site", "Remove from project"]
        lines.nth(1).click()
        _expect_list(
            page, ["sep:Projects", site_row, "project:Paper (Pin project){No chats yet}"] + loose
        )
        _expect_project(chat_a, "")
    finally:
        context.close()


# How a chat's menu lies once its last place has been brought into
# sight: inside the window, off the "…" button that opened it, and with
# that place in its box.
_PLACED_JS = """menu => {
  const places = menu.querySelectorAll('.history-chat-move-target');
  const place = places[places.length - 1];
  place.scrollIntoView({block: 'nearest'});
  const card = menu.getBoundingClientRect();
  const more = menu.previousElementSibling.getBoundingClientRect();
  const last = place.getBoundingClientRect();
  return {
    inWindow: card.top >= 0 && card.left >= 0
      && card.bottom <= innerHeight && card.right <= innerWidth,
    offButton: card.bottom <= more.top || card.top >= more.bottom,
    lastPlaceShown: last.top >= card.top && last.bottom <= card.bottom,
  };
}"""


def test_the_menu_that_lists_many_places_stays_in_the_window_and_off_its_button(
    browser, harness
) -> None:
    """With eight projects "Move to project" makes a chat's menu twice
    as long.  The longer menu is placed again: in a window where it
    hung under its "…" button and in one where it hung over it, it is
    inside the window, not over the button, and shows its last place.
    In a window too short for it on either side it is cut, and scrolls
    to that place.  There a double click on "Move to project" lists the
    places and moves nothing, though the second click finds a place
    where the pointer rests; a press on the last place moves the chat."""
    today = _noon_today()
    names = ["Paper", "Site", "List", "TV", "Wiki", "Reader", "Work", "Books"]
    projects = [_seed_project(name, today - (30 - n) * _DAY) for n, name in enumerate(names)]
    chat_a = _seed("alpha one", "", today)
    context, page = _open(browser, harness, **_DESKTOP)
    errors: list[object] = []
    page.on("pageerror", functools.partial(errors.append))
    try:
        header = _header(page, chat_a)
        menu = header.locator(":scope > .sidebar-item-actions")
        move = menu.locator(".history-chat-move")
        lines = menu.locator(".history-chat-move-target")
        placed = {"inWindow": True, "offButton": True, "lastPlaceShown": True}
        for height in (800, 720):
            page.set_viewport_size({"width": 1280, "height": height})
            _after_frames(page)
            header.locator(_MORE).click()
            move.click()
            expect(lines).to_have_count(len(names))
            assert menu.evaluate(_PLACED_JS) == placed, height
            page.keyboard.press("Escape")
            expect(menu).to_be_hidden()

        # A window that shows a few rows of the list.  The chat's row is
        # scrolled into it before its menu opens: the list closes a
        # menu when it scrolls.
        page.set_viewport_size({"width": 1280, "height": 440})
        header.scroll_into_view_if_needed()
        _after_frames(page)
        header.locator(_MORE).click()
        x, y = _centre(move)
        page.mouse.dblclick(x, y)
        expect(lines).to_have_count(len(names))
        assert page.evaluate(
            "([x, y]) => !!document.elementFromPoint(x, y).closest('.history-chat-move-target')",
            [x, y],
        )
        assert menu.evaluate("menu => menu.scrollHeight > menu.clientHeight")
        assert menu.evaluate(_PLACED_JS) == placed
        expect(lines.last).to_have_attribute("aria-label", "Move to Books")
        lines.last.click()
        _expect_project(chat_a, projects[-1])
        assert not errors, errors
    finally:
        context.close()


def test_a_finger_held_on_a_chat_drags_it_on_a_phone(browser, harness) -> None:
    """On a touch screen a finger that moves at once scrolls the list,
    which is longer than the screen, and lifts no chat.  Held on a
    chat's header, it lifts the chat: the chat's title shows above the
    finger and follows it, the project under the finger shows the
    drop, and the finger lifted there moves the chat.  That release is
    no tap: the chat is not opened.  A chat held near the bottom or the
    top edge of the list scrolls the list under the finger, which so
    reaches a project that is out of sight."""
    today = _noon_today()
    paper = _seed_project("Paper", today - 30 * _DAY)
    chat_a = _seed("alpha one", "", today)
    chat_b = _seed("old 0", "", today - 600)
    for n in range(1, 35):
        _seed(f"old {n}", "", today - 600 * (n + 1))
    context, page = _open(browser, harness, **_PHONE)
    errors: list[object] = []
    page.on("pageerror", functools.partial(errors.append))
    try:
        page.click("#menu-btn")
        listed = ["sep:Projects", "project:Paper (Pin project)", "sep:Today"]
        old = [f"chat:old {n} (Pin chat)" for n in range(35)]
        _expect_list(page, listed + ["chat:alpha one (Pin chat)"] + old)
        header = _header(page, chat_a)
        # A long press there selects nothing of the title.
        expect(header).to_have_css("user-select", "none")
        ghost = page.locator(".history-drag-ghost")
        session = context.new_cdp_session(page)
        # The finger goes where the title is once the drawer has slid
        # in: a trial click waits until the title has stopped moving.
        # Waiting, it may scroll the list, which starts at its top.
        header.locator(".history-chat-title").click(trial=True)
        scrolled = "() => document.getElementById('history-list').scrollTop"
        to_top = "() => document.getElementById('history-list').scrollTo(0, 0)"
        page.evaluate(to_top)
        x, y = _centre(header.locator(".history-chat-title"))
        over_x, over_y = _centre(_project(page, paper))

        # A swipe: the browser takes the press and scrolls the list,
        # and nothing is lifted however long the finger stays down.
        assert page.evaluate(scrolled) == 0
        _touch(session, "touchStart", x, y)
        for step in range(1, 6):
            _touch(session, "touchMove", x, y - 12 * step)
        page.wait_for_function(f"({scrolled})() > 0")
        _after_page_timers(page, 700)
        expect(ghost).to_have_count(0)
        _touch(session, "touchEnd", x, y - 60)
        page.evaluate(to_top)
        assert page.evaluate(scrolled) == 0

        # A long press: the title shows above the finger.
        _touch(session, "touchStart", x, y)
        expect(ghost).to_have_text("alpha one")
        box = ghost.bounding_box()
        assert box is not None
        assert abs(box["x"] + box["width"] / 2 - x) <= 1, box
        assert abs(box["y"] + box["height"] - (y - 20)) <= 1, box
        for step in range(1, 9):
            _touch(session, "touchMove", x + (over_x - x) * step / 8, y + (over_y - y) * step / 8)
        expect(_panel(page, paper)).to_have_class(_DROP_TARGET)
        _touch(session, "touchEnd", over_x, over_y)
        expect(ghost).to_have_count(0)
        _expect_list(page, listed + old)
        expect(page.locator(".history-drop-target")).to_have_count(0)
        _expect_project(chat_a, paper)
        # A tap would have opened the chat, and its project would be
        # that of the chat on screen.
        expect(_panel(page, paper)).not_to_have_class(re.compile(r"\bhistory-active-project\b"))

        # A chat held near the bottom edge of the list: the list scrolls
        # down under the resting finger, to its end, and the project is
        # out of sight.  Held near the top edge, the list scrolls back
        # up to the project, which takes the chat.
        edges = page.locator("#history-list").bounding_box()
        assert edges is not None
        at_end = (
            "() => { const list = document.getElementById('history-list');"
            " return list.scrollTop > 0"
            " && list.scrollTop >= list.scrollHeight - list.clientHeight - 1; }"
        )
        x, y = _centre(_header(page, chat_b).locator(".history-chat-title"))
        _touch(session, "touchStart", x, y)
        expect(ghost).to_have_text("old 0")
        assert page.evaluate(scrolled) == 0, "lifting a chat scrolls nothing"
        _touch(session, "touchMove", x, edges["y"] + edges["height"] - 10)
        page.wait_for_function(at_end)
        expect(_project(page, paper)).not_to_be_in_viewport()
        _touch(session, "touchMove", x, edges["y"] + 10)
        page.wait_for_function(f"({scrolled})() === 0")
        over_x, over_y = _centre(_project(page, paper))
        _touch(session, "touchMove", over_x, over_y)
        expect(_panel(page, paper)).to_have_class(_DROP_TARGET)
        _touch(session, "touchEnd", over_x, over_y)
        _expect_list(page, listed + old[1:])
        _expect_project(chat_b, paper)
        assert not errors, errors
    finally:
        context.close()


def test_a_move_the_daemon_refuses_is_undone(browser, harness) -> None:
    """The project a chat is dropped on was deleted behind the page's
    back.  The daemon refuses the move: a notification says why, and
    the page lists what the daemon has -- the chat under its day, and
    no such project."""
    today = _noon_today()
    paper = _seed_project("Paper", today - 30 * _DAY)
    chat_a = _seed("alpha one", "", today)
    context, page = _open(browser, harness, **_DESKTOP)
    try:
        loose = ["sep:Today", "chat:alpha one (Pin chat)"]
        _expect_list(page, ["sep:Projects", "project:Paper (Pin project)"] + loose)
        # In the database alone: no page is told.
        assert persistence._delete_project(paper)
        _drag(page, _header(page, chat_a), _project(page, paper), _panel(page, paper))
        expect(page.locator(".kiss-notification-error .kiss-notification-message")).to_have_text(
            "The chat was not moved: This project no longer exists."
        )
        _expect_list(page, loose)
        assert persistence._chat_project(chat_a) == ""
    finally:
        context.close()
