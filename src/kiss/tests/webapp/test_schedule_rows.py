# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.webapp.test_meta_panel_sections are used by param name)
"""The rows of the Schedule pane of the right sidebar, in a real Chromium.

A row is the job's name, a running or paused badge, a fold button and a
"…" button; the row's buttons (edit, run now, pause or resume, copy,
delete) are the lines of the menu that the "…" button opens as a
popover, the menu of a Chats row (``makeSidebarRowMenu`` in
``media/main.js``).  Unfolded, the row shows the job's prompt or shell
command and when it runs next; folded or not, its last line says
whether the last run succeeded or failed, with a link that shows that
run's chat in the chat pane.

``webapp/test/sidebarPanels.test.js`` covers what a row holds and what
its buttons send; jsdom lays nothing out and opens no popover, so the
layout and what the page does while a menu is open are tested here: a
reply of the daemon waits for the menu to close, the fold and the
keyboard survive the rebuild that follows, and on a phone the link
closes the sidebar's card over the chat.
"""

from __future__ import annotations

import time
from typing import Any

import pytest
from playwright.sync_api import Browser, Locator, Page, expect

from kiss.tests.conftest import goto_retrying_network_change, mark_version_seen
from kiss.tests.webapp.test_meta_panel_sections import (  # noqa: F401
    _HIDE_WORKSPACE_SECTIONS_JS,
    _HOLD_DAEMON_UP_JS,
    _PREPARE_JS,
    _RECORD_POSTS_JS,
    _deliver,
    _hold_the_daemon_up,
    _pick_tab,
    browser,
    remote_url,
)
from kiss.tests.webapp.test_phone_machine_dropdown import _IPHONE_UA

_LONG_PROMPT = "\n".join(
    f"Step {n}: read the inbox, label what matters and write a summary line."
    for n in range(1, 31)
)

# A row's parts: which of them have a box, and where.
_ROW_JS = """row => {
  const shown = el => !!el && el.getClientRects().length > 0;
  const box = el => {
    const r = el.getBoundingClientRect();
    return {left: r.left, right: r.right, top: r.top, bottom: r.bottom, height: r.height};
  };
  const top = row.querySelector('.sidebar-panel-row-top');
  const last = row.querySelector('.sched-last');
  const what = row.querySelector('.sched-what');
  const mark = row.querySelector('.sched-last-mark');
  return {
    line: Array.from(top.children).filter(shown).map(el => el.classList[0]),
    badge: top.querySelector('.sidebar-panel-badge')?.textContent ?? '',
    buttons: Array.from(row.querySelectorAll('button')).filter(shown)
      .map(el => el.getAttribute('aria-label') || el.textContent),
    folded: row.querySelector('.sched-fold').getAttribute('aria-expanded') === 'false',
    details: shown(row.querySelector('.sched-details')),
    what: what.textContent,
    whatBox: box(what),
    whatScrolls: what.scrollHeight > what.clientHeight,
    detailLines: Array.from(row.querySelectorAll('.sched-details > .sidebar-panel-sub'),
      el => el.textContent),
    last: last.textContent,
    lastBox: box(last),
    lastLineHeight: parseFloat(getComputedStyle(last).lineHeight),
    mark: mark ? [mark.classList[1], getComputedStyle(mark).color, shown(mark)] : null,
    row: box(row),
    list: box(row.parentElement),
  };
}"""

_MENU_JS = """row => {
  const menu = row.querySelector('.sidebar-item-actions');
  const r = menu.getBoundingClientRect();
  return {
    open: menu.matches(':popover-open'),
    lines: Array.from(menu.children).filter(el => el.getClientRects().length > 0)
      .map(el => [el.getAttribute('aria-label'), el.disabled === true]),
    left: r.left, right: r.right, top: r.top, bottom: r.bottom,
    focus: document.activeElement.getAttribute('aria-label'),
  };
}"""

_POSTED_JS = "type => window.__posted.filter(m => m.type === type)"

# Note on the page's body that the menu of a row has closed: the page's
# own listeners, which were there first, have heard of it by then.
_NOTE_CLOSED_JS = """row => row.querySelector('.sidebar-item-actions').addEventListener(
  'toggle', e => {
    if (e.newState === 'closed') document.body.dataset.closedMenu = row.dataset.rowKey;
  })"""


def _jobs(suffix: str = "", without: str = "") -> dict[str, object]:
    """The daemon's ``cronJobs`` reply: four jobs, their names ending in
    *suffix*, the job with the id *without* left out.

    ``a`` succeeded and has a chat, ``b`` is a shell command that
    failed and is running again, ``c`` has a prompt of thirty lines and
    ``d`` is paused and has never run."""
    now = int(time.time() * 1000)
    hour = 3_600_000
    rows: list[dict[str, Any]] = [
        {"id": "a", "name": "Morning digest", "schedule": "0 9 * * *", "kind": "prompt",
         "what": "Summarize my unread email\nand post the summary to #general",
         "enabled": True, "running": False, "nextRunAt": now + 5 * hour,
         "lastRunAt": now - 19 * hour, "lastEndedAt": now - 2 * hour, "lastStatus": "ok",
         "lastTaskId": "task-7", "lastChatId": "chat-3"},
        {"id": "b", "name": "Nightly backup of the home directory to the NAS",
         "schedule": "0 2 * * *", "kind": "command",
         "what": "rsync -a --delete /home/me/ nas:/backups/me/",
         "enabled": True, "running": True, "nextRunAt": now + 9 * hour,
         "lastRunAt": now - 15 * hour, "lastEndedAt": now - 15 * hour, "lastStatus": "error",
         "lastTaskId": "", "lastChatId": ""},
        {"id": "c", "name": "Inbox triage", "schedule": "every 2h", "kind": "prompt",
         "what": _LONG_PROMPT, "enabled": True, "running": False, "nextRunAt": now + hour,
         "lastRunAt": now - hour, "lastEndedAt": now - hour, "lastStatus": "silent",
         "lastTaskId": "task-9", "lastChatId": "chat-9"},
        {"id": "d", "name": "Weekly report", "schedule": "0 8 * * 1", "kind": "prompt",
         "what": "Write the weekly report", "enabled": False, "running": False,
         "nextRunAt": 0, "lastRunAt": 0, "lastEndedAt": 0, "lastStatus": "",
         "lastTaskId": "", "lastChatId": ""},
    ]
    return {
        "type": "cronJobs",
        "jobs": [
            {**row, "name": row["name"] + suffix, "workDir": ""}
            for row in rows if row["id"] != without
        ],
    }


def _open_schedule(browser: Browser, url: str, width: int, height: int, phone: bool) -> Page:
    """The page at *width* by *height* with the Schedule pane on show
    and the four jobs listed.

    The page records what it posts (``window.__posted``) and has the
    daemon held up, as the pages of ``test_meta_panel_sections.py``.
    ``phone`` makes it an iPhone's page (``body.remote-mobile``), whose
    right sidebar is a card over the chat: the user swipes to it, and
    the test opens it through the button the swipe stands for."""
    options: dict[str, Any] = {"viewport": {"width": width, "height": height}}
    if phone:
        options.update(is_mobile=True, has_touch=True, user_agent=_IPHONE_UA)
    page = browser.new_page(**options)
    page.add_init_script(_RECORD_POSTS_JS)
    page.add_init_script(_HOLD_DAEMON_UP_JS)
    page.add_init_script("localStorage.setItem('kiss-swipe-hint-dismissed', '1');")
    mark_version_seen(page)
    goto_retrying_network_change(page, url)
    page.wait_for_selector("body.remote-chat", state="attached")
    page.evaluate(_PREPARE_JS)
    page.evaluate(_HIDE_WORKSPACE_SECTIONS_JS)
    _hold_the_daemon_up(page)
    if phone:
        assert page.locator("body.remote-mobile").count() == 1
        page.evaluate("() => document.getElementById('meta-drawer-btn').click()")
        page.wait_for_selector("#meta-panel.open", state="attached")
    _pick_tab(page, "meta-schedule-tab")
    _deliver(page, _jobs())
    return page


def _row(page: Page, job_id: str) -> Locator:
    """The row of the job *job_id*."""
    return page.locator(f'#meta-schedule-list > li[data-row-key="{job_id}"]')


def _look(page: Page, job_id: str) -> dict[str, Any]:
    """The parts of the row of *job_id* (``_ROW_JS``)."""
    look: dict[str, Any] = _row(page, job_id).evaluate(_ROW_JS)
    return look


def _menu(page: Page, job_id: str) -> dict[str, Any]:
    """The menu of the row of *job_id* (``_MENU_JS``)."""
    menu: dict[str, Any] = _row(page, job_id).evaluate(_MENU_JS)
    return menu


def test_a_row_shows_its_last_run_and_keeps_its_details_behind_a_fold(
    browser: Browser, remote_url: str
) -> None:
    """A folded row is two lines: the name with its badge, its fold
    button and its "…" button, then the outcome of the last run.  The
    fold button shows the prompt or the command, verbatim, and when the
    job runs next; a long prompt scrolls in a box of its own.  The
    daemon's next reply builds the rows again as the user set them."""
    page = _open_schedule(browser, remote_url, 1400, 900, phone=False)
    try:
        a, b, c, d = (_look(page, job_id) for job_id in "abcd")
        name, fold, more = "sidebar-panel-name", "sidebar-item-collapse", "sidebar-item-more"
        assert a["line"] == [name, fold, more]
        assert b["line"] == [name, "sidebar-panel-badge", fold, more]
        assert (b["badge"], d["badge"]) == ("running", "paused")
        # The row's other buttons are in its closed menu.
        assert a["buttons"] == ["Details", "Job actions", "Show chat"]
        assert b["buttons"] == ["Details", "Job actions"]
        for look in (a, b, c, d):
            assert look["folded"] and not look["details"], look
            # The last line is one line of the row, in the sidebar's width.
            assert look["lastBox"]["height"] <= look["lastLineHeight"] + 1, look
            assert look["lastBox"]["right"] <= look["list"]["right"], look
            assert look["lastBox"]["bottom"] <= look["row"]["bottom"], look
        assert a["last"] == "Last run succeededShow chat"
        assert b["last"] == "Last run failed"
        # A run that had nothing to report succeeded too.
        assert c["last"] == "Last run succeededShow chat"
        assert (d["last"], d["mark"]) == ("No finished run yet", None)
        assert (a["mark"][0], b["mark"][0]) == ("status-tick", "status-cross")
        assert a["mark"][2] and b["mark"][2] and a["mark"][1] != b["mark"][1]

        for job_id in "abcd":
            _row(page, job_id).locator(".sched-fold").click()
        a, b, c, d = (_look(page, job_id) for job_id in "abcd")
        for look in (a, b, c, d):
            assert not look["folded"] and look["details"], look
        assert a["what"] == "Summarize my unread email\nand post the summary to #general"
        assert b["what"] == "$ rsync -a --delete /home/me/ nas:/backups/me/"
        assert [line.split(":")[0] for line in a["detailLines"]] == ["Next run", "Last run"]
        assert d["detailLines"] == ["Next run: none, the job is paused"]
        # The thirty lines of a prompt scroll in a box of their own.
        assert c["what"] == _LONG_PROMPT and c["whatScrolls"]
        assert c["whatBox"]["height"] < 12 * 20, c["whatBox"]
        assert a["whatBox"]["height"] < c["whatBox"]["height"] and not a["whatScrolls"]
        # The outcome of the last run stays under the details.
        assert a["last"] == "Last run succeededShow chat"
        assert a["lastBox"]["top"] >= a["whatBox"]["bottom"]

        _row(page, "b").locator(".sched-fold").click()
        _deliver(page, _jobs(" (2)"))
        expect(_row(page, "a").locator(".sidebar-panel-name")).to_have_text("Morning digest (2)")
        assert [_look(page, job_id)["folded"] for job_id in "abcd"] == [False, True, False, False]
    finally:
        page.close()


def test_the_menu_holds_the_row_buttons_and_a_reply_waits_for_it_to_close(
    browser: Browser, remote_url: str
) -> None:
    """The "…" button opens the row's buttons as a menu, the keyboard on
    its first line.  A reply of the daemon that arrives meanwhile waits
    for the menu to close, and for the menu of another row that the
    user opens instead; the keyboard is then on the "…" button of the
    row built again.  Delete is asked in the menu, and the answer to
    the removal lands though the menu is still open."""
    page = _open_schedule(browser, remote_url, 1400, 900, phone=False)
    try:
        _row(page, "b").locator(".sidebar-item-more").click()
        expect(_row(page, "b").locator(".sidebar-item-actions > button").first).to_be_focused()
        menu = _menu(page, "b")
        assert menu["open"]
        assert menu["lines"] == [
            ["Edit the job", False],
            ["Run the job now", True],  # it is running
            ["Disable the job", False],
            ["Copy the scheduled command to clipboard", False],
            ["Delete the job", False],
        ]
        assert menu["focus"] == "Edit the job"
        assert menu["left"] >= 0 and menu["right"] <= 1400 and menu["bottom"] <= 900, menu

        name = _row(page, "b").locator(".sidebar-panel-name")
        _deliver(page, _jobs(" (2)"))
        expect(name).to_have_text("Nightly backup of the home directory to the NAS")
        assert _menu(page, "b")["open"]

        # The user opens the menu of the next row (this menu, which opens
        # upwards here, covers the row above), and the browser, which
        # shows one menu at a time, closes this one: the reply waits on.
        _row(page, "b").evaluate(_NOTE_CLOSED_JS)
        _row(page, "c").locator(".sidebar-item-more").click()
        page.wait_for_function("() => document.body.dataset.closedMenu === 'b'")
        assert _menu(page, "c")["open"]
        expect(name).to_have_text("Nightly backup of the home directory to the NAS")

        trash = _row(page, "c").locator(".sidebar-item-actions > .sidebar-item-delete")
        question = _row(page, "c").locator(".sidebar-item-actions > .sidebar-item-confirm")
        trash.click()
        expect(question).to_be_visible()
        page.keyboard.press("Escape")
        expect(question).to_be_hidden()
        assert _menu(page, "c")["open"]
        page.keyboard.press("Escape")
        expect(name).to_have_text("Nightly backup of the home directory to the NAS (2)")
        assert not _menu(page, "c")["open"]
        assert _row(page, "c").locator(".sidebar-item-more").evaluate(
            "more => more === document.activeElement"
        )

        # A line of the menu acts and closes the menu.
        _row(page, "a").locator(".sidebar-item-more").click()
        _row(page, "a").locator(".sidebar-item-actions > .sched-toggle").click()
        assert not _menu(page, "a")["open"]
        assert page.evaluate(_POSTED_JS, "cronAction") == [
            {"type": "cronAction", "action": "pause", "jobId": "a"},
        ]
        _row(page, "a").locator(".sidebar-item-more").click()
        _row(page, "a").locator(".sidebar-item-actions > .sidebar-item-edit").first.click()
        assert not _menu(page, "a")["open"]
        expect(_row(page, "a").locator("form")).to_be_visible()
        assert page.evaluate("() => document.activeElement.closest('form') !== null")

        _row(page, "d").locator(".sidebar-item-more").click()
        _row(page, "d").locator(".sidebar-item-actions > .sidebar-item-delete").click()
        _row(page, "d").locator(".sidebar-confirm-yes").click()
        assert page.evaluate(_POSTED_JS, "cronAction")[-1] == {
            "type": "cronAction", "action": "remove", "jobId": "d",
        }
        assert _menu(page, "d")["open"]
        _deliver(page, {**_jobs(" (3)", without="d"), "action": "remove", "jobId": "d"})
        expect(_row(page, "d")).to_have_count(0)
        expect(_row(page, "c").locator(".sidebar-panel-name")).to_have_text("Inbox triage (3)")
        assert page.locator("#meta-schedule-list .sidebar-item-actions:popover-open").count() == 0
    finally:
        page.close()


@pytest.mark.parametrize(("width", "height", "phone"), [(1400, 900, False), (390, 844, True)])
def test_show_chat_opens_the_chat_of_the_last_run_in_the_chat_pane(
    browser: Browser, remote_url: str, width: int, height: int, phone: bool
) -> None:
    """The link of the last line asks for the chat of the job's last
    run, at that run's task, and the chat pane shows it.  On a phone
    the row's menu opens inside the window, and the link closes the
    sidebar's card that covers the chat."""
    page = _open_schedule(browser, remote_url, width, height, phone)
    try:
        if phone:
            more = _row(page, "a").locator(".sidebar-item-more")
            more.tap()
            menu = _menu(page, "a")
            assert menu["open"] and len(menu["lines"]) == 5, menu
            assert menu["left"] >= 0 and menu["right"] <= width, menu
            assert menu["top"] >= 0 and menu["bottom"] <= height, menu
            more.tap()
            assert not _menu(page, "a")["open"]
        link = _row(page, "a").locator(".sched-last-chat")
        if phone:
            link.tap()
        else:
            link.click()
        resume = page.evaluate(_POSTED_JS, "resumeSession")
        assert [(m["chatId"], m["taskId"]) for m in resume] == [("chat-3", "task-7")]
        expect(page.locator("#output .task-panel-text")).to_have_text(
            "Summarize my unread email and post the summary to #general"
        )
        if phone:
            expect(page.locator("#meta-panel.open")).to_have_count(0)
            expect(page.locator("#output .task-panel-text")).to_be_in_viewport()
        else:
            # The docked sidebar stays beside the chat.
            expect(_row(page, "a")).to_be_in_viewport()
    finally:
        page.close()
