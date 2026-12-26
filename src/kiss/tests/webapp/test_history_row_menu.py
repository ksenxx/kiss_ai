# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""The buttons on the line of a Chats-panel row, in a real Chromium: a
header's fold button and the "…" button with the menu it opens.

A chat panel's header shows one line of text that ends in a fold
button and a "…" button, a task panel one line that ends in the "…"
button alone; the row's other buttons, its "... ago" label and its
machine are the lines of a menu that the "…" button opens as a popover
(``makeSidebarRowMenu`` in ``media/main.js``).  jsdom lays nothing out
and has no Popover API, so where the buttons sit and what the page
does while a menu is open is tested here:

* a header's fold button sits immediately left of its "…" button in a
  box of the same size, after the ellipsized title, and folds the
  chat's tasks without a command to the daemon, at a desktop's and a
  phone's width;
* a task panel has no fold button and keeps the time and machine
  under its title at both widths;
* one menu is open at a time, and its own button or a press elsewhere
  closes it without a command to the daemon;
* the arrow keys, Home and End walk its lines and Enter chooses one;
  Tab closes the menu and moves on; Escape closes the menu alone and
  gives the keyboard back to the button;
* copy and the delete question answer inside the menu;
* an open menu holds a changed list back until it closes;
* the menu opens above a row that is too near the window's bottom;
* it closes when its list scrolls or the window changes size;
* no tooltip shows over it.

What a row looks like with its menu closed and what the menu lists is
pinned by ``test_codex_task_panel_style.py``; that the menu closes
with the phone layout's Chats drawer, by ``test_mobile_swipe_screens.py``.

A browser without the Popover API (Firefox before 125, Safari before
17) cannot open a menu.  There ``main.js`` asks for no open menu (the
``POPOVERS`` check, the path every jsdom suite takes) and ``main.css``
leaves the "…" buttons and the menus out
(``@supports not selector(:popover-open)``), so a row is its title
and the smaller line under it, and a header keeps its fold button.
Every browser Playwright installs has popovers, so the last test puts
the rules of those stylesheet blocks in force itself; no such browser
was run.

The page is a real daemon's own, listing the tasks the daemon was
seeded with (``daemon_window`` of ``test_history_failed_red_cross.py``);
what a menu's line asks of the daemon, and that a fold or a menu asks
nothing of it, is read off the commands the page sends it, and the
list that changes under an open menu is the daemon's, after another
window of it retyped a chat's summary.
"""

from __future__ import annotations

import contextlib
import functools
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Browser, Locator, Page, expect

from kiss.tests.webapp.test_history_failed_red_cross import (
    await_frame,
    daemon_browser,  # noqa: F401  (module fixture used by param name)
    daemon_window,
    open_window,
    received_so_far,
    sent_so_far,
    show_chats,
)
from kiss.tests.webapp.test_history_filter_menu import _after_page_timers
from kiss.tests.webapp.test_history_pinned import _FOLD, _MORE, _header

_MENU = ":scope > .sidebar-item-actions"

# The commands a daemon's page sends on its own timers (``media/main.js``), with nobody
# at it and no news from its daemon.  An idle page sent these and no other in 70 s, at
# 1280x800, 480x900 and 390x844.
_POLLS = frozenset({
    # ``pollScmBadge``, every ``SCM_BADGE_POLL_MS`` (5 s) while the task-info panel shows
    # the workspace: an idle page polls so in a desktop's window and not in a phone's.
    # It asks for the ``gitStatus``; its first tick loads the workspace whole
    # (``requestSourceControl``), the ``gitLog`` with it.
    "gitStatus",
    "gitLog",
    # The timer of ``ensureSidebarPanelsPoll``, every ``SIDEBAR_PANELS_POLL_MS`` (30 s) at
    # every width: ``requestSidebarPanels`` asks for what each side panel shows, the
    # skills, the extensions and the plugins through ``requestSkillsPanes``.
    "getCronJobs",
    "getMachines",
    "getAppsStatus",
    "getSkills",
    "getPackages",
    "getSpendReport",
    "getRecommendations",
})

# How the fold button and the "…" button of a chat's header sit on the
# first line of its title, how many lines the title has, and whether
# it has more text than they show.
_LINE_BUTTONS_JS = """row => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return {left: r.left, right: r.right, middle: (r.top + r.bottom) / 2,
            width: r.width, height: r.height};
  };
  const fold = row.querySelector(':scope > .sidebar-item-collapse');
  const text = row.querySelector(':scope > .history-chat-title');
  const line = parseFloat(getComputedStyle(text).lineHeight);
  return {
    foldThenMore: fold.nextElementSibling.matches('.sidebar-item-more'),
    fold: box(fold),
    more: box(fold.nextElementSibling),
    text: box(text),
    firstLine: text.getBoundingClientRect().top + line / 2,
    textLines: text.getBoundingClientRect().height / line,
    textIsCut: text.scrollHeight > text.clientHeight,
  };
}"""

# A task panel: its fold buttons, its children by their first class,
# how its "…" button sits on the line of its text, and how much taller
# the panel is than both lines with its own padding and border.
_TASK_LINE_JS = """row => {
  const text = row.querySelector(':scope > .sidebar-item-text');
  const line = text.getBoundingClientRect();
  const sub = row.querySelector(':scope > .sidebar-item-sub').getBoundingClientRect();
  const more = row.querySelector(':scope > .sidebar-item-more').getBoundingClientRect();
  const style = getComputedStyle(row);
  const frame = ['paddingTop', 'paddingBottom', 'borderTopWidth', 'borderBottomWidth']
    .reduce((sum, side) => sum + parseFloat(style[side]), 0);
  return {
    foldButtons: row.querySelectorAll('.sidebar-item-collapse').length,
    children: Array.from(row.children, child => child.classList[0]),
    textLines: line.height / parseFloat(getComputedStyle(text).lineHeight),
    textWidth: line.width,
    textIsCut: text.scrollWidth > text.clientWidth,
    textOverflow: getComputedStyle(text).textOverflow,
    moreAfterText: more.left - line.right,
    moreOffTextMiddle: (more.top + more.bottom - line.top - line.bottom) / 2,
    aligned: sub.top >= line.bottom && sub.left === line.left && sub.height > 0,
    extraSpace: row.getBoundingClientRect().height - line.height - sub.height - frame,
  };
}"""

# Put in force, at their place in the sheet, the rules main.css keeps for
# a browser without popovers; returns how many blocks of them there are.
_APPLY_NO_POPOVER_RULES_JS = """() => {
  let blocks = 0;
  for (const sheet of document.styleSheets) {
    for (let i = sheet.cssRules.length - 1; i >= 0; i--) {
      const rule = sheet.cssRules[i];
      if (!(rule instanceof CSSSupportsRule)) continue;
      if (!/not\\s+selector\\(:popover-open\\)/.test(rule.conditionText)) continue;
      blocks++;
      Array.from(rule.cssRules).forEach((inner, k) => {
        sheet.insertRule(inner.cssText, i + 1 + k);
      });
    }
  }
  return blocks;
}"""

_A_MENU_IS_OPEN_JS = (
    "() => !!document.querySelector('#history-list .sidebar-item-actions:popover-open')"
)
_SIDEBAR_IS_OPEN_JS = "() => document.getElementById('sidebar').classList.contains('open')"
_TOOLTIP_SHOWS_JS = (
    "() => document.getElementById('custom-tooltip').classList.contains('visible')"
)

# Whether the keyboard is on a control after the "…" button *more*, and in no menu.
_KEYBOARD_MOVED_ON_JS = """more => {
  const focused = document.activeElement;
  return focused !== document.body && !focused.closest('.sidebar-item-actions')
    && !!(more.compareDocumentPosition(focused) & Node.DOCUMENT_POSITION_FOLLOWING);
}"""

# Where the open menu of a row hangs: from its "…" button, and in the window.
_MENU_PLACE_JS = """row => {
  const more = row.querySelector(':scope > .sidebar-item-more').getBoundingClientRect();
  const menu = row.querySelector(':scope > .sidebar-item-actions').getBoundingClientRect();
  return {
    below: menu.top - more.bottom,
    above: more.top - menu.bottom,
    rightEdges: menu.right - more.right,
    top: menu.top,
    left: menu.left,
  };
}"""

# The chat whose header is the last one wholly inside the list's box.
_LOWEST_HEADER_IN_VIEW_JS = """() => {
  const bottom = document.getElementById('history-list').getBoundingClientRect().bottom;
  const inView = [...document.querySelectorAll('#history-list .history-chat-header')]
    .filter(header => header.getBoundingClientRect().bottom <= bottom);
  return inView[inView.length - 1].parentElement.dataset.chatId;
}"""


def _sample_chats(finished: str = "successful task") -> list[dict[str, Any]]:
    """A daemon's tasks, a chat each: a failed one, one that runs and a finished one.

    The finished task, the newest, reads *finished*.
    """
    now = time.time()
    return [
        {"chat_id": "chat-fail", "task": "failing task", "result": "Task stopped by user",
         "timestamp": now - 300},
        {"chat_id": "chat-run", "task": "running task", "running": True, "timestamp": now - 200},
        {"chat_id": "chat-ok", "task": finished, "result": "done", "timestamp": now - 100},
    ]


def _long_task_chats() -> list[dict[str, Any]]:
    """The sample chats, the text of the finished one far too long for a line of the list."""
    return _sample_chats("a task whose text is far too long for one line of the Chats list " * 12)


def _finished_chats(count: int) -> list[dict[str, Any]]:
    """*count* finished one-task chats, ``chat-0`` the newest: more than the list's box holds."""
    now = time.time()
    return [
        {"chat_id": f"chat-{n}", "task": f"task {n}", "result": "done", "timestamp": now - 100 - n}
        for n in reversed(range(count))
    ]


@contextlib.contextmanager
def _chats_window(
    browser: Browser, home: Path, tasks: list[dict[str, Any]], width: int = 480, height: int = 900,
) -> Iterator[tuple[Page, list[dict[str, Any]], list[str]]]:
    """The Chats list of a daemon that holds *tasks*, every chat unfolded.

    The window is a phone's unless *width* and *height* say otherwise:
    the list is then the drawer the page's button opened.  Yields the
    page, the commands it has sent its daemon and the frames the
    daemon has sent it.
    """
    with daemon_window(browser, home, tasks, width=width, height=height) as (
        page, sent, received,
    ):
        show_chats(page, len(tasks))
        yield page, sent, received


@contextlib.contextmanager
def _chats_page(
    browser: Browser, home: Path, tasks: list[dict[str, Any]], width: int = 480, height: int = 900,
) -> Iterator[tuple[Page, list[dict[str, Any]]]]:
    """Like :func:`_chats_window`, for a test that reads no frame of the daemon's."""
    with _chats_window(browser, home, tasks, width, height) as (page, sent, _received):
        yield page, sent


def _commands_beyond_polls(
    page: Page, sent: list[dict[str, Any]], before: int
) -> list[dict[str, Any]]:
    """The commands *page* has sent after its first *before* that none of its timers sends.

    Each answers a reader's action or news of the daemon's: with
    neither, there is none.
    """
    return [
        frame for frame in sent[before:sent_so_far(page, sent)] if frame["type"] not in _POLLS
    ]


def _lists_summary(chat_id: str, summary: str, event: dict[str, Any]) -> bool:
    """Whether the ``history`` *event* lists the chat *chat_id* under *summary*."""
    return any(
        row["id"] == chat_id and row["chat_summary"] == summary for row in event["sessions"]
    )


def _lists_no_chat(chat_id: str, event: dict[str, Any]) -> bool:
    """Whether the ``history`` *event* lists no task of the chat *chat_id*."""
    return all(row["id"] != chat_id for row in event["sessions"])


def _retype_summary_elsewhere(
    page: Page, received: list[str], chat_id: str, summary: str
) -> None:
    """Retype the summary of *chat_id* in another window of the daemon of *page*.

    Returns once the daemon has sent *page* itself, whose frames are
    *received*, the list that carries *summary*: the other window
    stays open until then and is closed on return.
    """
    browser = page.context.browser
    assert browser is not None
    other, _sent, other_received = open_window(browser, page.url, 1280, 800)
    try:
        # The daemon's part: its list for the other window, whose row the steps below press.
        await_frame(other, other_received, "history")
        header = _header(other, chat_id)
        header.hover()
        header.locator(_MORE).click()
        header.locator(f"{_MENU} > .history-chat-rename").click()
        box = header.locator(".history-chat-title-input")
        box.fill(summary)
        seen = received_so_far(page, received)
        box.press("Enter")
        # The daemon's part: it stores the summary, tells its windows that the tasks have
        # changed and answers the getHistory that *page* then sends with the list.
        await_frame(
            page, received, "history", seen,
            where=functools.partial(_lists_summary, chat_id, summary),
        )
    finally:
        other.close()


def _task(page: Page, chat_id: str) -> Locator:
    """The task panel of the one task of *chat_id*."""
    return page.locator(
        f'#history-list .history-chat-group[data-chat-id="{chat_id}"] .running-item'
    )


def _is_open(row: Locator) -> bool:
    """Whether the menu of *row* is open."""
    return bool(row.locator(_MENU).evaluate("menu => menu.matches(':popover-open')"))


@pytest.mark.parametrize(("width", "height"), [(1280, 800), (390, 844)])
def test_fold_button_sits_left_of_the_menu_button_and_folds(
    daemon_browser: Browser, tmp_path: Path, width: int, height: int,  # noqa: F811
) -> None:
    """On a chat's header the fold button comes right before the "…"
    button, on the first line of the title and in a box of the same
    size; a title too long for the line goes on on a second one,
    before the two, and is cut after that.  Both come into sight
    with the pointer on the header.  A click
    on the fold button folds or unfolds the chat's tasks, renames the
    button, with the tooltip the click brought up, and sends the
    daemon no command: it opens no chat."""
    with _chats_page(
        daemon_browser, tmp_path / "daemon", _long_task_chats(), width, height
    ) as (page, sent):
        before = sent_so_far(page, sent)
        header, task = _header(page, "chat-ok"), _task(page, "chat-ok")
        place = header.evaluate(_LINE_BUTTONS_JS)
        fold, more, text = place["fold"], place["more"], place["text"]
        assert place["foldThenMore"], place
        assert fold["right"] <= more["left"] + 0.5, place
        assert fold["width"] == pytest.approx(more["width"], abs=0.5), place
        assert fold["height"] == pytest.approx(more["height"], abs=0.5), place
        assert fold["middle"] == pytest.approx(more["middle"], abs=0.5), place
        assert fold["middle"] == pytest.approx(place["firstLine"], abs=1), place
        assert place["textLines"] == pytest.approx(2, abs=0.1) and place["textIsCut"], place
        assert text["right"] <= fold["left"] + 0.5, place
        header.hover()
        expect(header.locator(_FOLD)).to_have_css("opacity", "1")
        expect(header.locator(_MORE)).to_have_css("opacity", "1")

        tooltip = page.locator("#custom-tooltip.visible")
        header.locator(_FOLD).click()
        expect(task).to_be_hidden()
        expect(header.locator(_FOLD)).to_have_attribute("aria-label", "Show the chat's tasks")
        expect(tooltip).to_have_text("Show details")
        header.locator(_FOLD).click()
        expect(task).to_be_visible()
        expect(header.locator(_FOLD)).to_have_attribute("aria-label", "Hide the chat's tasks")
        expect(tooltip).to_have_text("Hide details")
        commands = _commands_beyond_polls(page, sent, before)
        assert commands == [], f"a fold sends the daemon no command, opens no chat: {commands}"


@pytest.mark.parametrize(("width", "height"), [(1280, 800), (390, 844)])
def test_task_panel_keeps_its_menu_on_the_title_line(
    daemon_browser: Browser, tmp_path: Path, width: int, height: int,  # noqa: F811
) -> None:
    """The title ends in the menu button. Only the smaller line is below it."""
    with _chats_page(
        daemon_browser, tmp_path / "daemon", _long_task_chats(), width, height
    ) as (page, _sent):
        task = _task(page, "chat-ok")
        line = task.evaluate(_TASK_LINE_JS)
        assert line["foldButtons"] == 0, line
        assert line["children"] == [
            "sidebar-item-completed",
            "sidebar-item-text",
            "sidebar-item-sub",
            "sidebar-item-more",
            "sidebar-item-actions",
        ], line
        assert line["textLines"] == pytest.approx(1, abs=0.1), line
        assert line["textIsCut"] and line["textOverflow"] == "ellipsis", line
        assert line["moreAfterText"] >= -0.5, line
        assert line["moreOffTextMiddle"] == pytest.approx(0, abs=1), line
        assert line["aligned"], line
        assert line["extraSpace"] == pytest.approx(0, abs=0.5), line
        expect(task.locator(_MENU)).to_be_hidden()
        task.hover()
        expect(task.locator(_MORE)).to_have_css("opacity", "1")


def test_one_menu_at_a_time_and_a_press_elsewhere_closes_it(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A row's "…" button opens its menu and closes the menu of another
    row; the button of the open menu closes it, and so does a press
    anywhere else.  None of it sends the daemon a command: no chat
    opens."""
    with _chats_page(daemon_browser, tmp_path / "daemon", _sample_chats()) as (page, sent):
        before = sent_so_far(page, sent)
        failed, done = _header(page, "chat-fail"), _header(page, "chat-ok")
        failed.locator(_MORE).click()
        assert _is_open(failed)
        done.locator(_MORE).click()
        assert _is_open(done) and not _is_open(failed)
        done.locator(_MORE).click()
        assert not _is_open(done)
        done.locator(_MORE).click()
        assert _is_open(done)
        page.locator("#history-list .history-day-sep").first.click()
        assert not _is_open(done)
        commands = _commands_beyond_polls(page, sent, before)
        assert commands == [], f"a menu's button and a press elsewhere send no command: {commands}"


def test_keys_walk_the_menu_and_escape_closes_it_alone(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """Enter on the "…" button opens the menu with the keyboard on its
    first line; Down, Up, Home and End walk the lines round and Enter
    chooses the focused one.  Tab closes the menu and moves on to the
    control after the button.  Escape closes the menu, gives the
    keyboard back to the button and leaves the Chats drawer open: the
    next Escape closes that."""
    with _chats_page(daemon_browser, tmp_path / "daemon", _sample_chats()) as (page, sent):
        header = _header(page, "chat-ok")
        labels = header.locator(f"{_MENU} > button").evaluate_all(
            "buttons => buttons.map(button => button.getAttribute('aria-label'))"
        )
        # There is no project to move the chat to: "Move to project" is
        # not on show, and the keys pass it over.
        labels.remove("Move to project")
        assert len(labels) == 4, labels
        on_first_line = "() => document.activeElement.matches('.history-chat-favorite')"
        on_more_button = (
            "() => document.activeElement.matches('.history-chat-header > .sidebar-item-more')"
        )
        header.locator(_MORE).focus()
        page.keyboard.press("Enter")
        page.wait_for_function(on_first_line)
        for key, label in [
            ("ArrowDown", labels[1]),
            ("End", labels[3]),
            ("ArrowDown", labels[0]),
            ("ArrowUp", labels[3]),
            ("ArrowUp", labels[2]),
            ("Home", labels[0]),
        ]:
            page.keyboard.press(key)
            assert page.evaluate("document.activeElement.getAttribute('aria-label')") == label, key
        # The first line stars the chat.
        page.keyboard.press("Enter")
        starred = sent[:sent_so_far(page, sent)]
        assert [
            frame["chatId"] for frame in starred if frame["type"] == "setChatFavorite"
        ] == ["chat-ok"]
        assert not _is_open(header)
        page.wait_for_function(on_more_button, timeout=5000)

        page.keyboard.press("Enter")
        page.wait_for_function(on_first_line)
        page.keyboard.press("Tab")
        assert not _is_open(header)
        assert header.locator(_MORE).evaluate(_KEYBOARD_MOVED_ON_JS)

        header.locator(_MORE).focus()
        page.keyboard.press("Enter")
        page.wait_for_function(on_first_line)
        page.keyboard.press("Escape")
        assert not _is_open(header)
        assert page.evaluate(on_more_button)
        assert page.evaluate(_SIDEBAR_IS_OPEN_JS)
        page.keyboard.press("Escape")
        assert not page.evaluate(_SIDEBAR_IS_OPEN_JS)


# Note, from now on, every picture of a row menu that the page puts in its body: whether
# the picture is on its way out (``data-leaving``) when the turn that put it there ends.
# The daemon's list lands in a turn of the page's own, so the page takes the look itself.
_NOTE_MENU_PICTURES_JS = """() => {
  window.__menuPictures = [];
  new MutationObserver(records => {
    for (const record of records) {
      for (const node of record.addedNodes) {
        if (node instanceof Element && node.matches('.sidebar-item-actions')) {
          window.__menuPictures.push(node.hasAttribute('data-leaving'));
        }
      }
    }
  }).observe(document.body, {childList: true});
}"""

# The pictures noted since the last look (``_NOTE_MENU_PICTURES_JS``).
_MENU_PICTURES_NOTED_JS = "() => window.__menuPictures.splice(0)"


def test_copy_and_delete_answer_inside_the_menu(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """Copy shows its tick and the trash asks its Delete / Cancel
    question in the menu, which stays open for both.  Escape answers
    an open question (Cancel) before it closes the menu, and a
    question left open goes with its menu.  After Delete, the list the
    daemon sends without the chat lands although the menu is open:
    the menu goes with its row and is seen to go, where things move."""
    with _chats_window(daemon_browser, tmp_path / "daemon", _sample_chats()) as (
        page, sent, received,
    ):
        task = _task(page, "chat-ok")
        copy = task.locator(f"{_MENU} > .sidebar-item-copy")
        task.locator(_MORE).click()
        copy.click()
        expect(copy).to_have_class(re.compile(r"\bcopied\b"))
        assert _is_open(task)

        header = _header(page, "chat-ok")
        trash = header.locator(f"{_MENU} > .sidebar-item-delete")
        question = header.locator(f"{_MENU} > .sidebar-item-confirm")
        header.locator(_MORE).click()
        assert not _is_open(task)
        trash.click()
        expect(question).to_be_visible()
        expect(trash).to_be_hidden()
        page.keyboard.press("Escape")
        expect(question).to_be_hidden()
        expect(trash).to_be_visible()
        assert _is_open(header)

        trash.click()
        page.locator("#history-list .history-day-sep").first.click()
        assert not _is_open(header)
        header.locator(_MORE).click()
        expect(question).to_be_hidden()
        expect(trash).to_be_visible()

        trash.click()
        seen = received_so_far(page, received)
        page.evaluate(_NOTE_MENU_PICTURES_JS)
        # The daemon's answer closes the menu, so the look at the menu is taken in the
        # turn of the press: by a listener added to the button here, which runs after
        # the button's own (``makeSidebarDeleteConfirm`` listens on the button itself).
        yes = question.locator(".sidebar-confirm-yes")
        yes.evaluate(
            "yes => yes.addEventListener('click', () => { window.__menuOpenAtPress ="
            " yes.closest('.sidebar-item-actions').matches(':popover-open'); })"
        )
        yes.click()
        assert page.evaluate("() => window.__menuOpenAtPress") is True, (
            "the menu stays open until the daemon's list lands"
        )
        # The daemon's part: it deletes the chat, tells its windows that the tasks have
        # changed and answers the getHistory that the page then sends with the list.
        await_frame(
            page, received, "history", seen, where=functools.partial(_lists_no_chat, "chat-ok")
        )
        expect(header).to_have_count(0)
        assert not page.evaluate(_A_MENU_IS_OPEN_JS)
        # The menu went with its row: one picture of it, on its way out, and then none.
        assert page.evaluate(_MENU_PICTURES_NOTED_JS) == [True]
        expect(page.locator("body > .sidebar-item-actions")).to_have_count(0)
        deleted = sent[:sent_so_far(page, sent)]
        assert [
            frame["chatId"] for frame in deleted if frame["type"] == "deleteChat"
        ] == ["chat-ok"]

        # Where nothing moves the menu is gone with its row: no picture of it is shown.
        page.emulate_media(reduced_motion="reduce")
        header = _header(page, "chat-fail")
        header.locator(_MORE).click()
        header.locator(f"{_MENU} > .sidebar-item-delete").click()
        seen = received_so_far(page, received)
        header.locator(f"{_MENU} .sidebar-confirm-yes").click()
        await_frame(
            page, received, "history", seen, where=functools.partial(_lists_no_chat, "chat-fail")
        )
        expect(header).to_have_count(0)
        assert page.evaluate(_MENU_PICTURES_NOTED_JS) == []


def test_open_menu_holds_a_changed_list_back_until_it_closes(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A changed list that arrives while a menu is open would take the
    menu from under the pointer.  It waits, for longer than the page
    waits for the release of a stale press (5 s), and lands when the
    menu closes, the keyboard still on the row's "…" button.  The
    list that lands is the one that waited: the page asks its daemon
    for no other."""
    with _chats_window(daemon_browser, tmp_path / "daemon", _sample_chats()) as (
        page, sent, received,
    ):
        header = _header(page, "chat-ok")
        title = header.locator(".history-chat-title")
        header.locator(_MORE).click()
        # Back from this, the window with the open menu has the daemon's list that carries
        # the summary: what follows is the page holding it back.
        _retype_summary_elsewhere(page, received, "chat-ok", "renamed elsewhere")
        asked = sent_so_far(page, sent)
        _after_page_timers(page, 5500)
        expect(title).to_have_text("successful task")
        assert _is_open(header)
        page.keyboard.press("Escape")
        expect(title).to_have_text("renamed elsewhere")
        assert header.locator(_MORE).evaluate("more => more === document.activeElement")
        lists_asked_for = [
            frame for frame in sent[asked:sent_so_far(page, sent)] if frame["type"] == "getHistory"
        ]
        assert lists_asked_for == [], lists_asked_for


# Close the open *menu*, two frames after it has come in (the browser
# starts no fade for a menu closed in the frame its entrance ends),
# and note the title its chat has in the list two frames later, then,
# frame after frame (sixty at most) for as long as a menu is drawn
# (the menu itself, or the picture that stands for it once the list
# has replaced its row), how opaque it is drawn and whether its
# delete question shows; `left` counts the pictures that stay.
_LEAVE_JS = """async menu => {
  const seen = [];
  const frame = () => new Promise(requestAnimationFrame);
  const pictures = () => document.querySelectorAll('body > .sidebar-item-actions');
  const chat = menu.closest('.history-chat-group').dataset.chatId;
  await Promise.all(menu.getAnimations().map(coming => coming.finished));
  await frame();
  await frame();
  menu.hidePopover();
  await frame();
  await frame();
  const title = document.querySelector(
    `#history-list [data-chat-id="${chat}"] .history-chat-title`).textContent;
  while (seen.length < 60) {
    const drawn = menu.isConnected ? menu : pictures()[0];
    if (!drawn || getComputedStyle(drawn).display === 'none') break;
    const question = drawn.querySelector('.sidebar-item-confirm');
    seen.push([Number(getComputedStyle(drawn).opacity),
      !!question && question.getClientRects().length > 0]);
    await frame();
  }
  return {title, seen, left: pictures().length};
}"""


def test_the_list_that_waited_lands_as_the_menu_closes_and_the_menu_is_seen_to_go(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """The changed list lands when the menu starts to go, not when it
    is gone: nothing waits for what leaves.  The menu is drawn after
    that, less and less, with the delete question it was closed with,
    although the list has replaced its row; nothing of it stays."""
    with _chats_window(daemon_browser, tmp_path / "daemon", _sample_chats()) as (
        page, _sent, received,
    ):
        header = _header(page, "chat-ok")
        header.locator(_MORE).click()
        header.locator(f"{_MENU} > .sidebar-item-delete").click()
        # Back from this, the window with the open menu has the daemon's list that carries
        # the summary, and holds it back.
        _retype_summary_elsewhere(page, received, "chat-ok", "renamed elsewhere")
        result = header.locator(_MENU).evaluate(_LEAVE_JS)
    assert result["title"] == "renamed elsewhere"
    seen = result["seen"]
    assert len(seen) >= 3 and all(shows for _, shows in seen), seen
    opacities = [opacity for opacity, _ in seen]
    assert opacities == sorted(opacities, reverse=True) and opacities[-1] < opacities[0], seen
    assert result["left"] == 0


def test_menu_opens_above_a_row_too_near_the_window_bottom(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """The menu hangs 4px under its button, their right edges in line;
    where the window ends too soon below the row, it stands 4px above
    the button instead, inside the window."""
    with _chats_page(daemon_browser, tmp_path / "daemon", _finished_chats(40)) as (page, _sent):
        high = _header(page, "chat-0")
        high.locator(_MORE).click()
        place = high.evaluate(_MENU_PLACE_JS)
        assert place["below"] == pytest.approx(4, abs=0.5), place
        assert place["rightEdges"] == pytest.approx(0, abs=0.5), place

        low = _header(page, page.evaluate(_LOWEST_HEADER_IN_VIEW_JS))
        low.locator(_MORE).click()
        assert _is_open(low) and not _is_open(high)
        place = low.evaluate(_MENU_PLACE_JS)
        assert place["above"] == pytest.approx(4, abs=0.5), place
        assert place["rightEdges"] == pytest.approx(0, abs=0.5), place
        assert place["top"] >= 8 and place["left"] >= 8, place


def test_menu_closes_when_its_list_scrolls_or_the_window_resizes(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A menu hangs from its row: it closes when the list scrolls the
    row away and when the window changes size."""
    with _chats_page(daemon_browser, tmp_path / "daemon", _finished_chats(40)) as (page, _sent):
        header = _header(page, "chat-0")
        header.locator(_MORE).click()
        assert _is_open(header)
        box = page.locator("#history-list").bounding_box()
        assert box is not None
        page.mouse.move(box["x"] + 40, box["y"] + box["height"] - 40)
        page.mouse.wheel(0, 200)
        page.wait_for_function(f"() => !({_A_MENU_IS_OPEN_JS})()", timeout=5000)
        assert page.evaluate("document.getElementById('history-list').scrollTop") > 0

        header = _header(page, page.evaluate(_LOWEST_HEADER_IN_VIEW_JS))
        header.locator(_MORE).click()
        assert _is_open(header)
        page.set_viewport_size({"width": 470, "height": 880})
        page.wait_for_function(f"() => !({_A_MENU_IS_OPEN_JS})()", timeout=5000)


def test_no_tooltip_shows_over_an_open_menu(daemon_browser: Browser, tmp_path: Path) -> None:  # noqa: F811
    """The row's tooltip goes when its menu opens and none comes while
    the menu is open, neither for the line the keyboard lands on nor
    for the line under the pointer: the menu names its own lines.
    The keyboard's return to the "…" button as the menu closes brings
    no tooltip either."""
    with _chats_page(daemon_browser, tmp_path / "daemon", _sample_chats()) as (page, _sent):
        task = _task(page, "chat-ok")
        task.locator(".sidebar-item-text").hover()
        page.wait_for_function(_TOOLTIP_SHOWS_JS, timeout=5000)
        task.locator(_MORE).click()
        page.wait_for_function(
            "() => document.activeElement.matches('.sidebar-item-actions > .sidebar-item-favorite')"
        )
        assert not page.evaluate(_TOOLTIP_SHOWS_JS)
        task.locator(f"{_MENU} > .sidebar-item-delete").hover()
        # A tooltip comes 400 ms after the pointer.
        _after_page_timers(page, 700)
        assert not page.evaluate(_TOOLTIP_SHOWS_JS)
        # The pointer off every row, Escape closes the menu.
        page.mouse.move(5, 5)
        page.keyboard.press("Escape")
        assert not _is_open(task)
        assert task.locator(_MORE).evaluate("more => more === document.activeElement")
        page.wait_for_function(f"() => !({_TOOLTIP_SHOWS_JS})()", timeout=5000)


def test_fold_button_stays_where_the_browser_has_no_popovers(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """Under the rules main.css keeps for a browser without popovers a
    row has no "…" button, a task panel still has its title on one
    line with the smaller line under it, and a header's fold button is
    still there and still folds."""
    with _chats_page(daemon_browser, tmp_path / "daemon", _sample_chats()) as (page, _sent):
        assert page.evaluate(_APPLY_NO_POPOVER_RULES_JS) >= 1
        header, task = _header(page, "chat-ok"), _task(page, "chat-ok")
        for row in (header, task):
            expect(row.locator(_MORE)).to_be_hidden()
        line = task.evaluate(_TASK_LINE_JS)
        assert line["textWidth"] > 0, line
        assert line["textLines"] == pytest.approx(1, abs=0.1), line
        assert line["aligned"], line
        assert line["extraSpace"] == pytest.approx(0, abs=0.5), line
        expect(header.locator(_FOLD)).to_be_visible()
        header.locator(_FOLD).click()
        expect(task).to_be_hidden()
        header.locator(_FOLD).click()
        expect(task).to_be_visible()
