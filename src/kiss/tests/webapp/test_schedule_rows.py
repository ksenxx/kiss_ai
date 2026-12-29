# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (imported browser fixture is used by parameter name)
"""The rows of the Schedule pane of the right sidebar, in a real Chromium.

A row is the job's name, a running or paused badge, a fold button and a
"…" button; the row's buttons (edit, run now, pause or resume, copy,
delete) are the lines of the menu that the "…" button opens as a
popover, like the menu of a Chats row (``makeSidebarRowMenu`` in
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

The page talks to a real daemon with a private history database. Jobs
are persisted before loading the page, automatic scheduling is off,
and delivery is disabled. The only job run by these tests is a bounded
local command waiting for a file in that private home. WebSocket frames
are observed, never replaced; pause and delete must change the store.

The phone's page of this module is a finger's page (an iPhone's user
agent, which ``test_meta_panel_sections.py`` cannot import without a
cycle), so the last test also checks there what a finger needs of the
launcher's tiles and of the apps they open, Schedule among them: a
press box of 44px each way for every control.  Its controls include the
accounts of connectors and a found skill, which a private daemon has
none of: that test alone opens the served page of
``test_meta_panel_sections.py``, which has no daemon behind it, and
delivers the replies as the tests there do.
"""

from __future__ import annotations

import contextlib
import functools
import json
import shlex
import sqlite3
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Browser, Locator, Page, expect

from kiss.agents.sorcar.local_endpoint import bundle_frames
from kiss.tests.conftest import goto_retrying_network_change, mark_version_seen
from kiss.tests.remote_daemon import RemoteDaemon, start_remote_daemon
from kiss.tests.webapp.test_meta_panel_sections import (  # noqa: F401
    _FEW_APPS,
    _HOLD_DAEMON_UP_JS,
    _PREPARE_JS,
    _RECORD_POSTS_JS,
    _SKILLS,
    _deliver,
    _hold_the_daemon_up,
    _open_app,
    _search_skills,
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

# Count, in ``window.__builtRows``, the rows added to the Schedule list.
_COUNT_BUILT_ROWS_JS = """() => {
  window.__builtRows = 0;
  new MutationObserver(records => {
    for (const r of records) window.__builtRows += r.addedNodes.length;
  }).observe(document.getElementById('meta-schedule-list'), {childList: true});
}"""

# Note on the page's body that the menu of a row has closed: the page's
# own listeners, which were there first, have heard of it by then.
_NOTE_CLOSED_JS = """row => row.querySelector('.sidebar-item-actions').addEventListener(
  'toggle', e => {
    if (e.newState === 'closed') document.body.dataset.closedMenu = row.dataset.rowKey;
  })"""

# Note, in ``window.__removalReply``, what the page shows when the
# daemon's reply to a job's removal reaches it.  transport.js hands
# every frame to the app as a ``message`` event of the window, and the
# listener of an init script hears it before the app's own: the menu is
# looked at before the app takes the reply in, the row once it has (the
# microtask runs when transport.js's dispatch has returned).
_NOTE_REMOVAL_REPLY_JS = """
window.addEventListener('message', event => {
  const reply = event.data;
  if (!reply || reply.type !== 'cronJobs' || reply.action !== 'remove') return;
  const row = () => document.querySelector(
    `#meta-schedule-list > li[data-row-key="${reply.jobId}"]`);
  const menu = row()?.querySelector('.sidebar-item-actions');
  const seen = {job: reply.jobId, menuOpen: !!menu && menu.matches(':popover-open')};
  queueMicrotask(() => {
    seen.rowGone = row() === null;
    window.__removalReply = seen;
  });
});
"""

# Count, from now on, the pictures of a row menu that the page shows
# (`window.__pictures`): a copy of the menu in the body, which fades
# where the menu hung once the list has dropped the menu's row.
_COUNT_PICTURES_JS = """() => {
  window.__pictures = 0;
  new MutationObserver(records => {
    for (const record of records)
      for (const node of record.addedNodes)
        if (node.nodeType === 1 && node.matches('.sidebar-item-actions')) window.__pictures += 1;
  }).observe(document.body, {childList: true});
}"""

_PROMPT = "Summarize these sample lines\nand write the summary below"
_BACKUP_NAME = "Nightly backup of the home directory to the NAS"


class Schedule:
    """A disposable daemon's schedule and its browser's unmodified WebSocket frames."""

    def __init__(self, daemon: RemoteDaemon, command: str) -> None:
        self.daemon = daemon
        self.command = command
        self.sent: list[dict[str, Any]] = []
        self.received: list[dict[str, Any]] = []

    def observe(self, socket: Any) -> None:
        """Observe the socket without wrapping or replacing the browser transport."""
        socket.on("framesent", functools.partial(self.record, self.sent))
        socket.on("framereceived", functools.partial(self.record, self.received))

    @staticmethod
    def record(frames: list[dict[str, Any]], payload: str | bytes) -> None:
        """Keep JSON objects sent or received by the real WebSocket.

        The frames a daemon sends as one, a bundle of those that queued
        for the page behind a send (``bundle_frame``), are kept each on
        its own.
        """
        for text in bundle_frames(payload):
            try:
                frame = json.loads(text)
            except (ValueError, UnicodeDecodeError):
                continue
            if isinstance(frame, dict):
                frames.append(frame)

    def jobs(self) -> dict[str, dict[str, Any]]:
        """Read the daemon's persisted schedule with a separate SQLite connection."""
        with contextlib.closing(sqlite3.connect(self.daemon.home / "history.db")) as db:
            return {key: json.loads(job) for key, job in db.execute("SELECT id, job FROM cron")}

    def rename(self, suffix: str) -> None:
        """Change persisted names externally while the page keeps its row menu open."""
        with contextlib.closing(sqlite3.connect(self.daemon.home / "history.db")) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for key, text in db.execute("SELECT id, job FROM cron").fetchall():
                job = json.loads(text)
                job["name"] = job["name"].split(" (")[0] + suffix
                db.execute("UPDATE cron SET job = ? WHERE id = ?", (json.dumps(job), key))

    def reply(self, page: Page, since: int, *, kind: str = "cronJobs", suffix: str = "",
              **fields: Any) -> dict[str, Any]:
        """Wait at most 30 seconds for a real reply matching *kind*, *suffix* and *fields*."""
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            for frame in self.received[since:]:
                if frame.get("type") == kind and all(
                    frame.get(key) == value for key, value in fields.items()
                ) and (not suffix or all(
                    job["name"].endswith(suffix) for job in frame["jobs"]
                )):
                    assert not frame.get("error"), frame
                    return frame
            page.wait_for_timeout(25)
        raise AssertionError(f"No {kind} reply matching {fields}: {self.received[since:]}")


def _stored_jobs(daemon: RemoteDaemon, command: str) -> list[dict[str, Any]]:
    """Four persisted jobs; their only executable command waits for a private file."""
    now = time.time()
    jobs = [
        {"id": "a", "name": "Morning digest", "schedule": "0 9 * * *",
         "prompt": _PROMPT, "next_run_at": now + 5 * 3600,
         "last_status": "ok", "last_task_id": daemon.task_ids[f"chat-3/{_PROMPT}"]},
        {"id": "b", "name": _BACKUP_NAME, "schedule": "0 2 * * *",
         "command": command, "next_run_at": now + 9 * 3600, "last_status": "error"},
        {"id": "c", "name": "Inbox triage", "schedule": "every 2h",
         "prompt": _LONG_PROMPT, "next_run_at": now + 3600,
         "last_status": "silent", "last_task_id": daemon.task_ids["chat-9/Inbox triage"]},
        {"id": "d", "name": "Weekly report", "schedule": "0 8 * * 1",
         "prompt": "Write a sample report", "enabled": False, "next_run_at": None},
    ]
    return [
        {"enabled": True, "deliver": "none", "work_dir": str(daemon.home),
         "last_run_at": now - 19 * 3600 if job["id"] != "d" else None,
         "last_finished_at": now - 2 * 3600 if job["id"] != "d" else None,
         "timeout": 180, **job}
        for job in jobs
    ]


@pytest.fixture
def schedule(tmp_path: Path) -> Iterator[Schedule]:
    """Serve an isolated real schedule, with automatic scheduling and delivery disabled."""
    home = tmp_path / "daemon"
    release = home / "release-command"
    command = shlex.join([
        sys.executable, "-c",
        "import pathlib,time; "
        f"release=pathlib.Path({str(release)!r}); deadline=time.monotonic()+120; "
        "exec('while not release.exists() and time.monotonic()<deadline: time.sleep(0.05)')",
    ])
    daemon = start_remote_daemon(
        home, scheduler=False, env={"HOME": str(home), "KISS_SINGULARITY": "0"},
        seed=[{"chat_id": "chat-3", "task": _PROMPT, "result": "Sample summary"},
              {"chat_id": "chat-9", "task": "Inbox triage", "result": "[SILENT]"}],
    )
    state = Schedule(daemon, command)
    try:
        with contextlib.closing(sqlite3.connect(home / "history.db")) as db, db:
            assert db.execute("SELECT count(*) FROM cron").fetchone()[0] == 0
            db.executemany("INSERT INTO cron (id, job) VALUES (?, ?)", [
                (job["id"], json.dumps(job)) for job in _stored_jobs(daemon, command)
            ])
        yield state
    finally:
        try:
            release.touch()
            # Let the command exit before killing its daemon, even after an assertion fails.
            deadline = time.monotonic() + 15
            while any(frame.get("action") == "run_now" for frame in state.sent):
                if state.jobs().get("b", {}).get("last_status") != "error":
                    break
                if time.monotonic() >= deadline:
                    raise AssertionError(
                        f"The private scheduled command did not finish: {state.jobs().get('b')}"
                    )
                time.sleep(0.025)
        finally:
            daemon.stop()


def _refresh(page: Page, schedule: Schedule, suffix: str) -> None:
    """Rename stored jobs and activate the real refresh button without pointer dismissal."""
    schedule.rename(suffix)
    since = len(schedule.received)
    # Keyboard/programmatic activation does not light-dismiss a row's popover.
    page.locator("#meta-schedule-refresh").evaluate("button => button.click()")
    reply = schedule.reply(page, since, suffix=suffix)
    assert all(job["name"].endswith(suffix) for job in reply["jobs"]), reply
    # Flush the browser's message handler before inspecting the held-back render.
    page.evaluate("() => new Promise(requestAnimationFrame)")


def _open_schedule(browser: Browser, schedule: Schedule,
                   width: int, height: int, phone: bool) -> Page:
    """Open the real daemon page and start the one inert command through its menu."""
    options: dict[str, Any] = {
        "viewport": {"width": width, "height": height},
        "ignore_https_errors": True, "service_workers": "block",
    }
    if phone:
        options.update(is_mobile=True, has_touch=True, user_agent=_IPHONE_UA)
    page = browser.new_page(**options)
    try:
        page.on("websocket", schedule.observe)
        page.add_init_script(_NOTE_REMOVAL_REPLY_JS)
        mark_version_seen(page)
        goto_retrying_network_change(page, schedule.daemon.url)
        # A phone starts with the composer folded to its button.
        ready = "#input-drawer-btn" if phone else "#task-input"
        expect(page.locator(ready)).to_be_visible(timeout=30000)
        if phone:
            assert page.locator("body.remote-mobile").count() == 1
            page.locator("#meta-drawer-btn").evaluate("button => button.click()")
            expect(page.locator("#meta-panel.open")).to_be_visible()
        _open_app(page, "schedule")
        # The rows come with the daemon's answer, which has the time of any of its answers.
        rows = page.locator("#meta-schedule-list > li[data-row-key]")
        expect(rows).to_have_count(4, timeout=30000)
        _row(page, "b").locator(".sidebar-item-more").click()
        since = len(schedule.received)
        _row(page, "b").get_by_label("Run the job now", exact=True).click()
        reply = schedule.reply(page, since, action="run_now", jobId="b")
        assert next(job for job in reply["jobs"] if job["id"] == "b")["running"]
        expect(_row(page, "b").locator(".sidebar-panel-badge")).to_have_text("running")
    except BaseException:
        page.close()
        raise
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
    browser: Browser, schedule: Schedule
) -> None:
    """A folded row is two lines: the name with its badge, its fold
    button and its "…" button, then the outcome of the last run.  The
    fold button shows the prompt or the command, verbatim, and when the
    job runs next; a long prompt scrolls in a box of its own.  The
    daemon's next reply builds the rows again as the user set them."""
    page = _open_schedule(browser, schedule, 1400, 900, phone=False)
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
        assert a["what"] == _PROMPT
        assert b["what"] == "$ " + schedule.command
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
        _refresh(page, schedule, " (2)")
        expect(_row(page, "a").locator(".sidebar-panel-name")).to_have_text("Morning digest (2)")
        assert [_look(page, job_id)["folded"] for job_id in "abcd"] == [False, True, False, False]
    finally:
        page.close()


def test_the_menu_holds_the_row_buttons_and_a_reply_waits_for_it_to_close(
    browser: Browser, schedule: Schedule
) -> None:
    """The "…" button opens the row's buttons as a menu, the keyboard on
    its first line.  A reply of the daemon that arrives meanwhile waits
    for the menu to close, and for the menu of another row that the
    user opens instead; the keyboard is then on the "…" button of the
    row built again.  Delete is asked in the menu, and the answer to
    the removal lands though the menu is still open.  A menu that is
    still drawn when the list drops its row is seen to fade."""
    page = _open_schedule(browser, schedule, 1400, 900, phone=False)
    try:
        page.evaluate(_COUNT_PICTURES_JS)
        # The menu drops down in the side panel. Open it below the
        # row whose menu will replace it, leaving that button exposed.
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
        # Count the rows built from here on: the replies held back are
        # painted as one list, the newest, once the menu closes.
        page.evaluate(_COUNT_BUILT_ROWS_JS)
        _refresh(page, schedule, " (1)")
        _refresh(page, schedule, " (2)")
        expect(name).to_have_text("Nightly backup of the home directory to the NAS")
        assert _menu(page, "b")["open"]

        # At most one menu may stay open; the reply still waits while
        # the user switches to the menu of the row above.
        _row(page, "b").evaluate(_NOTE_CLOSED_JS)
        _row(page, "a").locator(".sidebar-item-more").click()
        page.wait_for_function("() => document.body.dataset.closedMenu === 'b'")
        assert _menu(page, "a")["open"]
        expect(name).to_have_text("Nightly backup of the home directory to the NAS")

        trash = _row(page, "a").locator(".sidebar-item-actions > .sidebar-item-delete")
        question = _row(page, "a").locator(".sidebar-item-actions > .sidebar-item-confirm")
        trash.click()
        expect(question).to_be_visible()
        page.keyboard.press("Escape")
        expect(question).to_be_hidden()
        assert _menu(page, "a")["open"]
        page.keyboard.press("Escape")
        expect(name).to_have_text("Nightly backup of the home directory to the NAS (2)")
        assert page.evaluate("() => window.__builtRows") == 4
        assert not _menu(page, "a")["open"]
        # The menu that closed went with its row: a picture of it fades.
        assert page.evaluate("() => window.__pictures") == 1
        assert _row(page, "a").locator(".sidebar-item-more").evaluate(
            "more => more === document.activeElement"
        )

        # A line of the menu acts and closes the menu.
        _row(page, "a").locator(".sidebar-item-more").click()
        _row(page, "a").locator(".sidebar-item-actions > .sched-toggle").click()
        assert not _menu(page, "a")["open"]
        schedule.reply(page, 0, action="pause", jobId="a")
        assert schedule.jobs()["a"]["enabled"] is False
        assert [(m["action"], m["jobId"]) for m in schedule.sent
                if m.get("type") == "cronAction"] == [("run_now", "b"), ("pause", "a")]
        expect(_row(page, "a").locator(".sidebar-panel-badge")).to_have_text("paused")
        _row(page, "a").locator(".sidebar-item-more").click()
        _row(page, "a").locator(".sidebar-item-actions > .sidebar-item-edit").first.click()
        assert not _menu(page, "a")["open"]
        expect(_row(page, "a").locator("form")).to_be_visible()
        assert page.evaluate("() => document.activeElement.closest('form') !== null")

        _row(page, "d").locator(".sidebar-item-more").click()
        _row(page, "d").locator(".sidebar-item-actions > .sidebar-item-delete").click()
        # The daemon's answer to the pause drew a picture too if the menu
        # of "a" was still fading then; no answer lands while this menu
        # asks its question.
        pictures = page.evaluate("() => window.__pictures")
        _row(page, "d").locator(".sidebar-confirm-yes").click()
        schedule.reply(page, 0, action="remove", jobId="d")
        # The reply found the menu still open, and the app that took it
        # in removed the row under it.
        seen = page.wait_for_function("() => window.__removalReply").json_value()
        assert seen == {"job": "d", "menuOpen": True, "rowGone": True}
        assert "d" not in schedule.jobs()
        actions = [m for m in schedule.sent if m.get("type") == "cronAction"]
        assert (actions[-1]["action"], actions[-1]["jobId"]) == ("remove", "d")
        expect(_row(page, "d")).to_have_count(0)
        expect(_row(page, "c").locator(".sidebar-panel-name")).to_have_text("Inbox triage (2)")
        assert page.locator("#meta-schedule-list .sidebar-item-actions:popover-open").count() == 0
        # So does a picture of the open menu of the job that was removed.
        assert page.evaluate("() => window.__pictures") == pictures + 1
    finally:
        page.close()


@pytest.mark.parametrize(("width", "height", "phone"), [(1400, 900, False), (390, 844, True)])
def test_show_chat_opens_the_chat_of_the_last_run_in_the_chat_pane(
    browser: Browser, schedule: Schedule, width: int, height: int, phone: bool
) -> None:
    """The link of the last line asks for the chat of the job's last
    run, at that run's task, and the chat pane shows it.  On a phone
    the row's menu opens inside the window, and the link closes the
    Schedule card to return to the chat."""
    page = _open_schedule(browser, schedule, width, height, phone)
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
        since = len(schedule.received)
        if phone:
            link.tap()
        else:
            link.click()
        task_id = schedule.daemon.task_ids[f"chat-3/{_PROMPT}"]
        replay = schedule.reply(page, since, kind="task_events", task_id=task_id, chat_id="chat-3")
        assert replay["task"] == _PROMPT
        expect(page.locator("#output .task-panel-text")).to_have_text(_PROMPT)
        resume = [m for m in schedule.sent if m.get("type") == "resumeSession"]
        assert [(m["chatId"], m["taskId"]) for m in resume] == [("chat-3", task_id)]
        if phone:
            expect(page.locator("#meta-panel.open")).to_have_count(0)
            expect(page.locator("#output .task-panel-text")).to_be_in_viewport()
        else:
            # Schedule stays visible beside the chat.
            expect(_row(page, "a")).to_be_in_viewport()
    finally:
        page.close()


# The box in which a press reaches a control: how far from its middle,
# each way, the topmost element is still the control or a part of it,
# in steps of half a pixel.
_PRESS_BOX_JS = """el => {
  el.scrollIntoView({block: 'center'});
  const r = el.getBoundingClientRect();
  const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
  const mine = (x, y) => el.contains(document.elementFromPoint(x, y));
  const reach = (dx, dy) => {
    let n = 0;
    while (n < 400 && mine(cx + dx * (n + 1) / 2, cy + dy * (n + 1) / 2)) n += 1;
    return n / 2;
  };
  return [reach(-1, 0) + reach(1, 0), reach(0, -1) + reach(0, 1)];
}"""


def _small_press_boxes(scope: Page | Locator, *selectors: str) -> dict[str, list[float]]:
    """Those of the controls (the first match of each selector under
    *scope*) that a finger's press reaches over less than 44px one way,
    with their press box; the measure steps by half a pixel at each
    end."""
    boxes = {
        selector: scope.locator(selector).first.evaluate(_PRESS_BOX_JS) for selector in selectors
    }
    return {selector: box for selector, box in boxes.items() if min(box) < 43}


def _jobs() -> dict[str, object]:
    """A daemon's ``cronJobs`` reply, for the page that has no daemon:
    four jobs.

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
        {"id": "b", "name": _BACKUP_NAME, "schedule": "0 2 * * *", "kind": "command",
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
    return {"type": "cronJobs", "jobs": [{**row, "workDir": ""} for row in rows]}


def _open_fingers_page(browser: Browser, url: str) -> Page:
    """An iPhone's page (``body.remote-mobile``) of the app served at
    *url*, with the Schedule pane on show and the four jobs listed.

    The page records what it posts (``window.__posted``) and has the
    daemon held up, as the pages of ``test_meta_panel_sections.py``.
    Its right sidebar is a card over the chat: the user swipes to it,
    and the test opens it through the button the swipe stands for."""
    page = browser.new_page(
        viewport={"width": 390, "height": 844},
        is_mobile=True, has_touch=True, user_agent=_IPHONE_UA,
    )
    try:
        page.add_init_script(_RECORD_POSTS_JS)
        page.add_init_script(_HOLD_DAEMON_UP_JS)
        mark_version_seen(page)
        goto_retrying_network_change(page, url)
        page.wait_for_selector("body.remote-chat", state="attached")
        page.evaluate(_PREPARE_JS)
        _hold_the_daemon_up(page)
        assert page.locator("body.remote-mobile").count() == 1
        page.evaluate("() => document.getElementById('meta-drawer-btn').click()")
        page.wait_for_selector("#meta-panel.open", state="attached")
        _open_app(page, "schedule")
        _deliver(page, _jobs())
    except BaseException:
        page.close()
        raise
    return page


def test_on_a_phone_each_app_control_takes_a_fingers_press(
    browser: Browser, remote_url: str
) -> None:
    """On a finger's page a press reaches each control over 44px each
    way: the launcher tiles and the back button of an open app, which
    brings them back; in Schedule the example, a row's
    two buttons side by side and its link; in Connectors the search
    field, the buttons of an app's window of accounts, the two buttons
    of the question a trash asks and the button of an account's task
    channel; in Skills the search field and the button at its
    end, the head of the results with its Clear, a found skill's link
    and its +, and a skill's trash with its question.  A row's trash
    stands where the row's line ends, in the middle of the line."""
    page = _open_fingers_page(browser, remote_url)
    try:
        assert _small_press_boxes(page, "#meta-schedule-body .meta-example-cmd") == {}
        assert _small_press_boxes(
            _row(page, "a"), ".sched-fold", ".sidebar-item-more", ".sched-last-chat"
        ) == {}

        # Schedule stands in the place of the tiles, in the side panel's
        # card: its back button brings them back there.
        assert _small_press_boxes(page, "#meta-app-back") == {}
        page.tap("#meta-app-back")
        expect(page.locator("#schedule-app-btn")).to_be_visible()
        expect(page.locator("#meta-panel.open")).to_be_in_viewport(ratio=1)
        assert _small_press_boxes(
            page, "#connectors-app-btn", "#schedule-app-btn", "#spend-app-btn",
            "#skills-app-btn", "#extensions-app-btn", "#plugins-app-btn",
        ) == {}
        _open_app(page, "connectors")
        _deliver(page, {"type": "appsStatus", "apps": _FEW_APPS, "checkedAt": 1})
        window = page.locator("#meta-apps-list > .app-accounts")
        page.locator('.app-tile[data-app="github"]').tap()
        assert _small_press_boxes(page, "#meta-apps-query") == {}
        assert _small_press_boxes(
            window, ".app-accounts-close", ".app-accounts-add", ".sidebar-item-delete"
        ) == {}
        window.locator(".sidebar-item-delete").first.tap()
        assert _small_press_boxes(window, ".sidebar-confirm-yes", ".sidebar-confirm-no") == {}
        page.locator('.app-tile[data-app="whatsapp"]').tap()
        assert _small_press_boxes(window, ".app-account-channel") == {}

        _open_app(page, "skills")
        mine = {"name": "notes", "source": "user", "description": "My notes.", "deletable": True}
        _deliver(page, {**_SKILLS, "skills": [mine]})
        _search_skills(page)
        assert _small_press_boxes(
            page, "#meta-skills-query", "#meta-skills-search-btn", "#meta-skills-clear",
            "#meta-skills-results a.sidebar-panel-name", "#meta-skills-results .skill-add",
            "#meta-skills-list .sidebar-item-delete",
        ) == {}
        row = page.locator("#meta-skills-list > li")
        line, trash = (
            row.locator(selector).bounding_box()
            for selector in (".sidebar-panel-row-top", ".sidebar-item-delete")
        )
        assert line is not None and trash is not None
        assert trash["x"] + trash["width"] == pytest.approx(line["x"] + line["width"], abs=0.5)
        assert trash["y"] + trash["height"] / 2 == pytest.approx(
            line["y"] + line["height"] / 2, abs=0.5
        )
        row.locator(".sidebar-item-delete").tap()
        assert _small_press_boxes(row, ".sidebar-confirm-yes", ".sidebar-confirm-no") == {}
    finally:
        page.close()
