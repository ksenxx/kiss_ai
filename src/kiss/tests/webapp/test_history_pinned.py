# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.webapp.test_history_filter_menu are re-exported for pytest
#   by name)
"""Pins in the Chats sidebar, against a real daemon in a real Chromium.

A task is pinned from the "…" menu of its row, a chat from the menu of
its header and a project from the menu of its row (``Pin task`` /
``Pin chat`` / ``Pin project``).  What is pinned is listed itself under
a "Pinned" separator ahead of the days -- the task's row on its own,
the chat's panel, the project's panel -- so the menu of every item
listed there reads ``Unpin ...``.  The daemon keeps the pins in its
history database (``setPinned`` / ``setChatPinned`` /
``setProjectPinned``), so a daemon that was restarted, a browser that
has nothing cached and a reloaded page list them there too; unpinned
from its menu, an item is back where it was.

Real daemon (``RemoteAccessServer``) with its own history database,
real Chromium (Playwright), at a desktop's size and on a phone.  What
a press does before the daemon answers (the move at once, a refetch
that predates the write, the filters) is tested in jsdom:
``webapp/test/historyPinned.test.js`` and, for the chats of a project,
``webapp/test/historyProjects.test.js``.
"""

from __future__ import annotations

import datetime
import functools
from collections.abc import Callable
from pathlib import Path

import pytest
from playwright.sync_api import BrowserContext, Locator, Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from kiss.agents.sorcar import persistence
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import goto_retrying_network_change, reload_retrying_network_change
from kiss.tests.persistence_helpers import close_db
from kiss.tests.server.test_content_tab_file_links import _ServerHarness
from kiss.tests.webapp.test_history_filter_menu import (
    _settle,
    _watch,
    _Window,
    browser,  # noqa: F401  (module fixture used by param name)
    harness,  # noqa: F401  (fixture used by param name)
)

pytestmark = pytest.mark.timeout(240)

_TIMEOUT = 30000
_DAY = 86400.0
_FOLD = ":scope > .sidebar-item-collapse"
_MORE = ":scope > .sidebar-item-more"
_PINNED_SEP = '#history-list .history-day-sep[data-day="pinned"]'
_DESKTOP = {"viewport": {"width": 1280, "height": 800}}

# What the Chats list shows from top to bottom: its separators and,
# for every item of the list, what it is, the tasks it lists and, in
# brackets, what the pin line of its own menu reads -- a task's row
# (``task:``), a chat's panel (``chat:``) or a project's (``project:``,
# followed by what its panel lists when it is unfolded).  Anything
# else (the list's "Loading..." line) reads ``other:``.
_LIST_JS = """() => {
  const shown = el => el.style.display !== 'none';
  const tasks = el => Array.from(el.querySelectorAll('.sidebar-item-text'),
    text => text.textContent).join(',');
  const pin = (el, button) => ' (' + el.querySelector(button).getAttribute('aria-label') + ')';
  const item = el => {
    if (el.classList.contains('history-day-sep')) return 'sep:' + el.textContent;
    if (el.classList.contains('sidebar-item')) {
      return 'task:' + tasks(el) + pin(el, '.sidebar-item-pin');
    }
    if (el.classList.contains('history-chat-group')) {
      return 'chat:' + tasks(el) + pin(el, ':scope > .history-chat-header .history-chat-pin');
    }
    if (!el.classList.contains('history-project')) return 'other:' + el.textContent;
    const name = el.querySelector('.history-project-title').textContent
      + pin(el, ':scope > .history-project-header .history-project-pin');
    if (el.classList.contains('collapsed')) return 'project:' + name;
    const body = el.querySelector(':scope > .history-project-body');
    const note = body.querySelector(':scope > .history-project-note');
    const chats = Array.from(body.querySelectorAll(':scope > .history-chat-group')).filter(shown);
    return 'project:' + name + '{' + (getComputedStyle(note).display === 'none'
      ? chats.map(item).join(' ') : note.textContent) + '}';
  };
  return Array.from(document.getElementById('history-list').children).filter(shown).map(item);
}"""

# The name and the pressed state of every pin button, in the list's order.
_PINS_JS = """() => Array.from(
  document.querySelectorAll('#history-list .sidebar-item-pin'),
).map(pin => pin.getAttribute('aria-label') + ':' + pin.getAttribute('aria-pressed'))"""

# The left and right edges of buttons of a chat's header, read in one
# turn of the page: the refetch that follows a pin rebuilds the rows,
# so a button measured on its own may be gone before it is measured.
_EDGES_JS = """([chatId, ...buttons]) => {
  const header = document.querySelector(
    `#history-list .history-chat-group[data-chat-id="${chatId}"] > .history-chat-header`);
  return header && buttons.map(button => {
    const box = header.querySelector(button).getBoundingClientRect();
    return {left: box.left, right: box.right};
  });
}"""


def _noon_offset() -> int:
    """The UTC offset, in hours, of a zone where it is now between noon and 1 pm.

    The pages run in that zone (``_open``) and the tasks are dated from
    its noon (``_noon_today``): a test that spans the local midnight of
    the machine would see its "Today" turn into "Yesterday".
    """
    return 12 - datetime.datetime.now(datetime.UTC).hour


def _noon_today() -> float:
    """Noon of the day in the zone of ``_noon_offset``: the launch of a task of today."""
    zone = datetime.timezone(datetime.timedelta(hours=_noon_offset()))
    noon = datetime.datetime.now(zone).replace(hour=12, minute=0, second=0, microsecond=0)
    return noon.timestamp()


def _seed(task: str, chat_id: str, launched: float) -> str:
    """Persist a finished task of *chat_id* ("" starts a chat) launched
    at *launched*; returns its chat's id."""
    task_id, chat = persistence._add_task(task, chat_id)
    persistence._save_task_result("done", task_id=task_id)
    with persistence._rw_lock.write_lock():
        persistence._get_db().execute(
            "UPDATE task_history SET timestamp = ? WHERE id = ?", (launched, task_id)
        )
    return chat


def _seed_project(name: str, created: float) -> str:
    """Persist a project created at *created* (a project is listed by
    its newest task, or by its own age when that is later); returns
    its id."""
    project_id = persistence._save_project("", name, "", None)
    with persistence._rw_lock.write_lock():
        persistence._get_db().execute(
            "UPDATE projects SET created_at = ? WHERE id = ?", (created, project_id)
        )
    return project_id


async def _restarted(harness: _ServerHarness) -> dict:
    """Stop *harness*'s daemon and start another on the same port and files."""
    await harness.server.stop_async()
    # The process's database connections go with the daemon: the next
    # one reads the pins from the file.
    close_db()
    tmp = Path(harness.tmpdir)
    harness.server = RemoteAccessServer(
        host="127.0.0.1",
        port=harness.port,
        certfile=str(tmp / "cert.pem"),
        keyfile=str(tmp / "key.pem"),
        url_file=tmp / "remote-url.json",
        local_endpoint_file=tmp / "sorcar-local.json",
        work_dir=str(harness.work_dir),
    )
    await harness.server.start_async()
    return {}


def _load(page: Page, load: Callable[[], object]) -> None:
    """Run *load*, which loads the daemon's page in *page*, and wait until the page has settled.

    The daemon answers the page's ``ready`` with ``focusInput``, which
    puts the keyboard into the composer at once and again 100 and 300
    ms later.  On a busy machine that answer came a second after the
    page was up, and a header a press had given the keyboard by then
    lost it to the composer: ``_settle`` waits for the answer of this
    load and for both repeats.
    """
    window = _Window(page, [], [])
    watch = functools.partial(_watch, window)
    page.on("websocket", watch)
    load()
    _settle(window, 0)
    page.remove_listener("websocket", watch)


def _open(browser, harness: _ServerHarness, **device) -> tuple[BrowserContext, Page]:
    """The daemon's page in a browser context of its own: nothing is cached.

    The page's clock is in the zone of ``_noon_offset`` (``Etc/GMT-5``
    is UTC+5).  A page that fails to load closes its context.
    """
    offset = _noon_offset()
    zone = f"Etc/GMT{-offset:+d}" if offset else "Etc/GMT"
    context = browser.new_context(ignore_https_errors=True, timezone_id=zone, **device)
    try:
        page = context.new_page()
        _load(page, functools.partial(goto_retrying_network_change, page, harness.base_url + "/"))
    except BaseException:
        context.close()
        raise
    return context, page


def _expect_fresh(browser, harness: _ServerHarness, expected: list[str]) -> None:
    """Wait until the Chats list of a desktop browser with nothing cached shows *expected*."""
    context, page = _open(browser, harness, **_DESKTOP)
    try:
        _expect_list(page, expected)
    finally:
        context.close()


def _expect_list(page: Page, expected: list[str]) -> None:
    """Wait until the Chats list shows *expected* (what ``_LIST_JS`` reads)."""
    try:
        page.wait_for_function(
            f"expected => JSON.stringify(({_LIST_JS})()) === JSON.stringify(expected)",
            arg=expected,
            timeout=_TIMEOUT,
        )
    except PlaywrightTimeoutError:
        assert page.evaluate(_LIST_JS) == expected
        raise


def _header(page: Page, chat_id: str) -> Locator:
    """The header of the chat panel of *chat_id*."""
    return page.locator(
        f'#history-list .history-chat-group[data-chat-id="{chat_id}"] > .history-chat-header'
    )


def _task(page: Page, text: str) -> Locator:
    """The task panel of the task *text*."""
    return page.locator("#history-list .running-item").filter(has_text=text)


def _project(page: Page, project_id: str) -> Locator:
    """The header of the panel of project *project_id*."""
    return page.locator(
        f'#history-list .history-project[data-project-id="{project_id}"] > .history-project-header'
    )


def _by_day(page: Page, old: float) -> list[str]:
    """The Chats list of the first test before anything is pinned, its
    three-day-old chat launched at *old* and dated in *page*'s zone.

    Each page gets the zone of ``_open``'s own call: one opened after
    the UTC midnight has the next zone, in which *old* may fall on
    another date.  Three days ago is in last year on January 1 to 3:
    its date then has the year.
    """
    old_day = page.evaluate(
        """ts => {
          const day = new Date(ts * 1000);
          const opts = {weekday: 'short', month: 'short', day: 'numeric'};
          if (day.getFullYear() !== new Date().getFullYear()) opts.year = 'numeric';
          return day.toLocaleDateString(undefined, opts);
        }""",
        old,
    )
    return [
        "sep:Today",
        "chat:alpha two,alpha one (Pin chat)",
        "sep:Yesterday",
        "chat:beta one (Pin chat)",
        f"sep:{old_day}",
        "chat:gamma one (Pin chat)",
    ]


_AT_REST_JS = """() => !document.getElementById('history-list')
  .getAnimations({subtree: true})
  .some(move => !(move instanceof CSSTransition) && !(move instanceof CSSAnimation))"""


def _press_pin(row: Locator, reads: str) -> None:
    """Open the "…" menu of *row* -- a task's panel, a chat's header or
    a project's -- and press its pin line, which is on screen and
    reads *reads* (a line shows its button's ``aria-label``).

    The rows are at rest first.  A press takes its row to another
    section and the list shows that as a glide (``settleHistoryRows``
    of main.js), which draws a row that got wider past the list's
    right edge for its first frames.  Playwright scrolls what it
    clicks into view, which a pointer does not: on a row that still
    glides that is a few pixels sideways, and the list closes a row's
    menu when it scrolls (``closeHistoryRowMenu``)."""
    row.page.wait_for_function(_AT_REST_JS)
    row.locator(_MORE).click()
    pin = row.locator(":scope > .sidebar-item-actions .sidebar-item-pin")
    expect(pin).to_be_visible()
    expect(pin).to_have_attribute("aria-label", reads)
    pin.click()


def test_pinned_tasks_and_chats_are_listed_and_unpinned_across_a_restart(
    browser, harness
) -> None:
    """A chat pinned from its header's menu and a task pinned from its
    row's menu are each listed under "Pinned", newest first, ahead of
    the days: the chat's panel, and the task's row on its own, out of
    its chat's panel (a chat left without a task is not listed, nor is
    a day left without a chat).  The menu of each reads "Unpin ...",
    and the task's pin does not pin its chat, nor the chat's pin its
    tasks.  After a restart of the daemon a browser with nothing
    cached and the reloaded page show the same list and the same
    menus.  Unpinned from its menu, each item is back under its day,
    for another browser too.  The keyboard stays with what a press
    moved: on the "…" button of the row, or on the header of the
    row's chat when the row went back into a folded one."""
    today = _noon_today()
    chat_a = _seed("alpha one", "", today - 600)
    _seed("alpha two", chat_a, today)
    chat_b = _seed("beta one", "", today - _DAY)
    chat_c = _seed("gamma one", "", today - 3 * _DAY)
    context, page = _open(browser, harness, **_DESKTOP)
    try:
        by_day = _by_day(page, today - 3 * _DAY)
        _expect_list(page, by_day)
        assert page.locator(_PINNED_SEP).count() == 0
        # The daemon's finished tasks carry the green tick.
        expect(
            _header(page, chat_a).locator(":scope > .history-chat-status.status-tick")
        ).to_be_visible()
        # Away from the pointer a header's two buttons are out of sight.
        page.mouse.move(900, 400)
        for button in (_FOLD, _MORE):
            expect(_header(page, chat_a).locator(button)).to_have_css("opacity", "0")

        _press_pin(_header(page, chat_c), "Pin chat")
        _expect_list(
            page,
            [
                "sep:Pinned",
                "chat:gamma one (Unpin chat)",
                "sep:Today",
                "chat:alpha two,alpha one (Pin chat)",
                "sep:Yesterday",
                "chat:beta one (Pin chat)",
            ],
        )
        # A task of a chat with another task, then the one task of a chat.
        _header(page, chat_a).locator(_FOLD).click()
        _press_pin(_task(page, "alpha one"), "Pin task")
        _header(page, chat_b).locator(_FOLD).click()
        _press_pin(_task(page, "beta one"), "Pin task")
        # The keyboard is on the "…" button of the row that moved: out
        # of its chat and, unpinned, back in it (the chat, left without
        # a task, was not listed meanwhile).
        beta_more = _task(page, "beta one").locator(_MORE)
        expect(beta_more).to_be_focused()
        _press_pin(_task(page, "beta one"), "Unpin task")
        expect(_header(page, chat_b)).to_be_visible()
        expect(beta_more).to_be_focused()
        _press_pin(_task(page, "beta one"), "Pin task")
        pinned = [
            "sep:Pinned",
            "task:alpha one (Unpin task)",
            "task:beta one (Unpin task)",
            "chat:gamma one (Unpin chat)",
            "sep:Today",
            "chat:alpha two (Pin chat)",
        ]
        _expect_list(page, pinned)
        expect(page.locator(_PINNED_SEP)).to_be_visible()
        expect(_task(page, "gamma one").locator(".sidebar-item-pin")).to_have_attribute(
            "aria-label", "Pin task"
        )

        _expect_fresh(browser, harness, pinned)

        harness.run(_restarted(harness))
        _expect_fresh(browser, harness, pinned)
        _load(page, functools.partial(reload_retrying_network_change, page))
        _expect_list(page, pinned)

        # Every chat is folded again: what is pinned is in sight, and
        # its menu unpins it.
        _press_pin(_task(page, "alpha one"), "Unpin task")
        _expect_list(
            page,
            [
                "sep:Pinned",
                "task:beta one (Unpin task)",
                "chat:gamma one (Unpin chat)",
                "sep:Today",
                "chat:alpha two,alpha one (Pin chat)",
            ],
        )
        # The row is out of sight in its folded chat, whose header has
        # the keyboard: a chat that was listed, and one that was not.
        expect(_header(page, chat_a)).to_be_focused()
        _press_pin(_header(page, chat_c), "Unpin chat")
        _press_pin(_task(page, "beta one"), "Unpin task")
        _expect_list(page, by_day)
        expect(_header(page, chat_b)).to_be_focused()
        assert page.locator(_PINNED_SEP).count() == 0

        other_context, other = _open(browser, harness, **_DESKTOP)
        try:
            _expect_list(other, _by_day(other, today - 3 * _DAY))
            assert set(other.evaluate(_PINS_JS)) == {"Pin chat:false", "Pin task:false"}
        finally:
            other_context.close()
    finally:
        context.close()


def test_a_project_and_what_is_pinned_in_one_are_listed_and_unpinned_across_a_restart(
    browser, harness
) -> None:
    """A project pinned from the menu of its row is listed under
    "Pinned" and its menu reads "Unpin project".  A pinned chat of a
    project leaves the project's panel for "Pinned", and so does the
    row of a pinned task of a project's chat; an unfolded project left
    with nothing to list says where its chats are.  After a restart of
    the daemon a browser with nothing cached and the reloaded page
    list all three under "Pinned", every panel folded.  Unpinned from
    its menu, the project is back under "Projects", the chat under its
    project and the task in its chat; the header of the folded project
    that took either back has the keyboard."""
    today = _noon_today()
    paper = _seed_project("Paper", today - 30 * _DAY)
    site = _seed_project("Site", today - 20 * _DAY)
    chat_d = _seed("delta one", "", today - 2 * _DAY - 600)
    _seed("delta two", chat_d, today - 2 * _DAY)
    chat_e = _seed("epsilon one", "", today - 600)
    _seed("epsilon two", chat_e, today)
    _seed("zeta one", "", today - _DAY)
    persistence._set_chat_project(chat_d, paper)
    persistence._set_chat_project(chat_e, site)
    context, page = _open(browser, harness, **_DESKTOP)
    try:
        # A project is listed by its newest task; both are folded.
        days = ["sep:Yesterday", "chat:zeta one (Pin chat)"]
        unpinned = ["sep:Projects", "project:Site (Pin project)", "project:Paper (Pin project)"]
        _expect_list(page, unpinned + days)

        _press_pin(_project(page, paper), "Pin project")
        _expect_list(
            page,
            [
                "sep:Pinned",
                "project:Paper (Unpin project)",
                "sep:Projects",
                "project:Site (Pin project)",
            ]
            + days,
        )
        # The one chat of Site, then a task of Paper's chat.
        _project(page, site).locator(_FOLD).click()
        _press_pin(_header(page, chat_e), "Pin chat")
        _project(page, paper).locator(_FOLD).click()
        _header(page, chat_d).locator(_FOLD).click()
        _press_pin(_task(page, "delta one"), "Pin task")
        _expect_list(
            page,
            [
                "sep:Pinned",
                "chat:epsilon two,epsilon one (Unpin chat)",
                "project:Paper (Unpin project){chat:delta two (Pin chat)}",
                "task:delta one (Unpin task)",
                "sep:Projects",
                "project:Site (Pin project){Listed under Pinned}",
            ]
            + days,
        )

        pinned = [
            "sep:Pinned",
            "chat:epsilon two,epsilon one (Unpin chat)",
            "project:Paper (Unpin project)",
            "task:delta one (Unpin task)",
            "sep:Projects",
            "project:Site (Pin project)",
        ] + days
        # The pins are in the database before the daemon stops: the
        # page lists a press before its write reaches the daemon.
        _expect_fresh(browser, harness, pinned)
        harness.run(_restarted(harness))
        _expect_fresh(browser, harness, pinned)
        _load(page, functools.partial(reload_retrying_network_change, page))
        _expect_list(page, pinned)

        _press_pin(_project(page, paper), "Unpin project")
        _press_pin(_header(page, chat_e), "Unpin chat")
        expect(_project(page, site)).to_be_focused()
        _press_pin(_task(page, "delta one"), "Unpin task")
        expect(_project(page, paper)).to_be_focused()
        _expect_list(page, unpinned + days)
        assert page.locator(_PINNED_SEP).count() == 0
        # Unfolded, each project lists its chat with every task of it.
        _project(page, site).locator(_FOLD).click()
        _project(page, paper).locator(_FOLD).click()
        _expect_list(
            page,
            [
                "sep:Projects",
                "project:Site (Pin project){chat:epsilon two,epsilon one (Pin chat)}",
                "project:Paper (Pin project){chat:delta two,delta one (Pin chat)}",
            ]
            + days,
        )

        _expect_fresh(browser, harness, unpinned + days)
    finally:
        context.close()


def test_the_restarted_daemon_is_stopped_with_its_harness() -> None:
    """The daemon ``_restarted`` started in place of the harness's own
    stops with the harness: its own listener stops serving and is
    released (the freed port is not probed: another test may bind it)."""
    harness = _ServerHarness()
    try:
        harness.run(_restarted(harness))
        replacement = harness.server
        listener = replacement._ws_server
        assert listener.is_serving()
    finally:
        harness.stop()
    assert not listener.is_serving()
    assert replacement._ws_server is None


def test_a_chat_is_pinned_on_a_phone(browser, harness) -> None:
    """In the phone's Chats drawer a chat pinned from its menu goes
    under "Pinned" as on a desktop.  A touch screen has no hover: the
    fold button and the "…" button of a chat's header show at rest,
    inside the screen."""
    today = _noon_today()
    chat_a = _seed("alpha one", "", today)
    chat_b = _seed("beta one", "", today - _DAY)
    phone = {"viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True}
    context, page = _open(browser, harness, **phone)
    try:
        page.click("#menu-btn")
        _expect_list(
            page,
            [
                "sep:Today",
                "chat:alpha one (Pin chat)",
                "sep:Yesterday",
                "chat:beta one (Pin chat)",
            ],
        )
        _press_pin(_header(page, chat_b), "Pin chat")
        _expect_list(
            page,
            [
                "sep:Pinned",
                "chat:beta one (Unpin chat)",
                "sep:Today",
                "chat:alpha one (Pin chat)",
            ],
        )
        expect(page.locator(_PINNED_SEP)).to_be_visible()
        untouched = _header(page, chat_a)
        for button in (_FOLD, _MORE):
            expect(untouched.locator(button)).to_have_css("opacity", "1")
        edges = page.wait_for_function(_EDGES_JS, arg=[chat_a, _FOLD, _MORE], timeout=_TIMEOUT)
        fold, more = edges.json_value()
        assert 0 < fold["left"] < fold["right"] <= more["left"] + 0.5, (fold, more)
        assert more["left"] < more["right"] <= 390, (fold, more)
    finally:
        context.close()
