# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test of the Chats sidebar's green tick:

    Every task that finished successfully shows the green tick
    (``.sidebar-item-completed.status-tick``) on its row, as a failed
    task shows the red cross, whether or not the page saw the task
    run: on the first page of the list, on a later page, and after a
    live running→completed transition.  A chat's header shows the mark
    of the chat's last task.  A row carries exactly one mark: the
    spinner while the task runs, the cross once it failed, the tick
    otherwise, and the rows the tick marks are the rows the
    "Succeeded" filter counts.

The rows are a real daemon's, shown by the daemon's own page in a
headless Chromium (``daemon_window`` of
``test_history_failed_red_cross.py``): the daemon holds the tasks a
test seeds it with, and the task that finishes while the page is open
is one the page starts, on a stand-in model the test releases.  Each
step waits for the ``history`` frame the daemon answers it with
(``await_frame``, ``DAEMON_S``) and then gives the page ``PAGE_MS`` to
draw it.

A daemon stamps the ``remote-chat`` class on the body of every page it
serves.  The page without that class, as the VS Code panel lays it
out, is one no daemon shows: the ``*_without_remote_chat`` tests hand
that page the same rows as ``history`` events (the static page of
``test_history_failed_red_cross.py``).
"""

from __future__ import annotations

import functools
import time
from pathlib import Path
from threading import Event
from typing import Any

from playwright.sync_api import Browser, Page, expect

from kiss.tests.conftest import reload_retrying_network_change
from kiss.tests.webapp.test_history_failed_red_cross import (
    PAGE_MS,
    _open_history_page,
    _post_history,
    await_frame,
    daemon_browser,  # noqa: F401  (module fixture used by param name)
    daemon_window,
    held_model,  # noqa: F401  (module fixture used by param name)
    received_so_far,
    sent_so_far,
    start_task,
    unfold_chat,
)

# The result a stopped task leaves in the database: the daemon lists it as failed.
_STOPPED = "Task stopped by user"
_TICK = "sidebar-item-completed status-tick"


def _two_pages() -> list[dict[str, Any]]:
    """The daemon's tasks, oldest first: one more than fills a page of the list.

    A page is 50 rows.  "done 2" is the list's last row, alone on its
    second page; the 47 tasks between it and the three newest ones
    were stopped, so the "Succeeded" filter counts none of them.
    """
    now = time.time()
    fillers = [{"chat_id": f"filler-{n:02d}", "task": f"filler {n:02d}", "result": _STOPPED,
                "timestamp": now - 8000 + n} for n in range(47)]
    return [
        {"chat_id": "done-2", "task": "done 2", "result": "done", "timestamp": now - 9000},
        *fillers,
        {"chat_id": "busy", "task": "busy", "running": True, "timestamp": now - 300},
        {"chat_id": "broken", "task": "broken", "result": _STOPPED, "timestamp": now - 200},
        {"chat_id": "done-1", "task": "done 1", "result": "done", "timestamp": now - 100},
    ]


def _make_session(
    *,
    task_id: int,
    title: str,
    is_running: bool = False,
    failed: bool = False,
    timestamp: int = 1700000000,
) -> dict:
    """A row of a ``history`` event, for the page no daemon serves."""
    return {
        "id": f"chat-{task_id}",
        "task_id": task_id,
        "title": title,
        "preview": title,
        "timestamp": timestamp,
        "has_events": True,
        "failed": failed,
        "is_running": is_running,
        "tokens": 0,
        "cost": 0.0,
        "steps": 0,
        "is_favorite": False,
        "work_dir": "",
        "model": "",
        "is_worktree": False,
        "is_parallel": False,
        "auto_commit_mode": False,
        "startTs": timestamp * 1000,
        "endTs": 0 if is_running else timestamp * 1000 + 1000,
    }


def _lists_live_task(running: bool, event: dict[str, Any]) -> bool:
    """Whether the ``history`` *event* lists one task alone, running or ended as *running* says."""
    return [session["is_running"] for session in event["sessions"]] == [running]


def _search(
    page: Page, sent: list[dict[str, Any]], received: list[str], text: str
) -> dict[str, Any]:
    """Type *text* into the search box of the CHATS list; return the daemon's answer to it.

    The page asks for its rows afresh on every change of the box, with
    a ``generation`` of its own, and draws the answer that carries the
    newest one only.  The answer returned is the ``history`` frame with
    the generation of the request made for *text*: the one the page
    draws, whatever answers to earlier requests arrive behind it.
    """
    asked = sent_so_far(page, sent)
    seen = received_so_far(page, received)
    page.fill("#history-search", text, timeout=PAGE_MS)
    sent_so_far(page, sent)
    requests = [
        command for command in sent[asked:]
        if command.get("type") == "getHistory" and command.get("query") == text
    ]
    assert requests, f"the page asked for no rows that match {text!r}: {sent[asked:]}"
    # The daemon's part: it searches its tasks and answers.
    return await_frame(
        page, received, "history", seen, offset=0, generation=requests[-1]["generation"]
    )


def _row_states(page: Page) -> list[dict]:
    """Return a per-row snapshot of which status dots are rendered."""
    result: list[dict] = page.evaluate(
        """
        () => Array.from(
          document.querySelectorAll('#history-list .sidebar-item'),
        ).map(r => ({
          hasRunning: !!r.querySelector('.sidebar-item-running'),
          hasCompleted: !!r.querySelector('.sidebar-item-completed'),
          hasFailed: !!r.querySelector('.sidebar-item-failed'),
        }))
        """
    )
    return result


_CHAT_MARKS_JS = """
() => Array.from(
  document.querySelectorAll('#history-list .history-chat-group'),
).map(group => {
  const row = group.querySelector('.sidebar-item');
  const header = group.querySelector(':scope > .history-chat-header');
  const mark = header.querySelector(':scope > .history-chat-status');
  const cs = getComputedStyle(mark);
  return {
    text: row.querySelector('.sidebar-item-text').textContent,
    rowMark: row.firstElementChild.className,
    headerMark: mark.className,
    shown: header.offsetParent !== null,
    folded: group.classList.contains('collapsed'),
    box: [mark.offsetWidth, mark.offsetHeight],
    color: cs.backgroundColor,
    mask: cs.maskImage || cs.webkitMaskImage,
    animation: cs.animationName,
    label: mark.getAttribute('aria-label'),
    tooltip: mark.dataset.tooltip,
  };
})
"""


def _chat_marks(page: Page) -> dict[str, dict]:
    """Return what each chat shows, by the title of its one task: the
    status mark of the task's row, and that of the chat's header with
    how it is drawn and whether the header is on screen."""
    return {chat["text"]: chat for chat in page.evaluate(_CHAT_MARKS_JS)}


def _assert_tick_is_the_cross_in_green(page: Page, done: dict, broken: dict) -> None:
    """The header tick *done* is drawn as the header cross *broken* is,
    in its own glyph and in the page's ``--status-ok`` colour, and stands still."""
    assert done["shown"], "the header that carries the tick is on screen"
    assert done["box"] == broken["box"] == [12, 12], (done["box"], broken["box"])
    assert "svg" in done["mask"] and done["mask"] != broken["mask"], done["mask"]
    status_ok = page.evaluate(
        "() => { const probe = document.createElement('i');"
        " probe.style.color = 'var(--status-ok)';"
        " document.body.appendChild(probe);"
        " const color = getComputedStyle(probe).color;"
        " probe.remove(); return color; }"
    )
    assert done["color"] == status_ok, (done["color"], status_ok)
    assert done["color"] != broken["color"]
    assert done["animation"] == "none", done["animation"]
    assert done["label"] == done["tooltip"] == "Task completed"


def test_every_finished_task_shows_the_green_tick(daemon_browser: Browser, tmp_path: Path) -> None:  # noqa: F811
    """A task that finished before the page loaded shows the green
    tick on its row and on its chat's header, on the first page and on
    a later one, every chat folded as the page draws them; the
    tick is the cross in another glyph and colour, and it marks the
    rows the "Succeeded" filter counts."""
    with daemon_window(daemon_browser, tmp_path / "daemon", _two_pages()) as (
        page, _sent, received
    ):
        rows = page.locator("#history-list .sidebar-item")
        # Each page of the list is awaited as a frame of the daemon's, then shown in time.
        await_frame(page, received, "history", offset=0)
        expect(rows).to_have_count(50, timeout=PAGE_MS)
        assert "done 2" not in _chat_marks(page), "the first page ends before the oldest task"
        seen = received_so_far(page, received)
        page.locator("#history-list").hover(timeout=PAGE_MS)
        page.mouse.wheel(0, 100000)
        await_frame(page, received, "history", seen, offset=50)
        expect(rows).to_have_count(51, timeout=PAGE_MS)
        chats = _chat_marks(page)
        assert all(chat["folded"] for chat in chats.values()), chats
        cross = "sidebar-item-failed status-cross"
        assert {title: chat["rowMark"] for title, chat in chats.items()} == {
            "done 1": _TICK,
            "broken": cross,
            "busy": "sidebar-item-running status-spinner",
            "done 2": _TICK,
            **{f"filler {n:02d}": cross for n in range(47)},
        }
        for title, chat in chats.items():
            assert chat["headerMark"] == chat["rowMark"] + " history-chat-status", title
        _assert_tick_is_the_cross_in_green(page, chats["done 1"], chats["broken"])

        # The reader clears the filter menu's "Succeeded" line.
        page.locator("#history-filter-btn").click(timeout=PAGE_MS)
        page.locator('#history-filter-menu .fg-row[data-fg="status"]').click(timeout=PAGE_MS)
        page.locator('#fg-status .fg-option[data-for="hf-completed"]').click(timeout=PAGE_MS)
        expect(page.locator(
            '#history-list .history-chat-group[data-chat-id="done-1"] > .history-chat-header'
        )).to_be_hidden(timeout=PAGE_MS)
        hidden = {title for title, chat in _chat_marks(page).items() if not chat["shown"]}
        assert hidden == {"done 1", "done 2"}, (
            f"the Succeeded filter must hide exactly the ticked chats: {hidden}"
        )


def test_every_finished_task_shows_the_green_tick_without_remote_chat(_browser) -> None:
    """The ticks of the first page and of a later one, their drawing
    and the "Succeeded" filter, on the page without the ``remote-chat``
    body class.

    No daemon serves that page, so the rows are handed to it as two
    ``history`` events, the second at offset 3."""
    context, page = _open_history_page(_browser, remote=False)
    try:
        _post_history(page, [
            _make_session(task_id=501, title="done 1", timestamp=1700000500),
            _make_session(task_id=502, title="broken", failed=True,
                          timestamp=1700000400),
            _make_session(task_id=503, title="busy", is_running=True,
                          timestamp=1700000300),
        ], expand=False)
        _post_history(page, [
            _make_session(task_id=504, title="done 2", timestamp=1700000200),
        ], offset=3, expand=False)
        chats = _chat_marks(page)
        assert all(chat["folded"] for chat in chats.values()), chats
        assert {title: chat["rowMark"] for title, chat in chats.items()} == {
            "done 1": _TICK,
            "broken": "sidebar-item-failed status-cross",
            "busy": "sidebar-item-running status-spinner",
            "done 2": _TICK,
        }
        for title, chat in chats.items():
            assert chat["headerMark"] == chat["rowMark"] + " history-chat-status", title
        _assert_tick_is_the_cross_in_green(page, chats["done 1"], chats["broken"])

        page.evaluate(
            "() => { const c = document.getElementById('hf-completed');"
            " c.checked = false; c.dispatchEvent(new Event('change')); }"
        )
        hidden = {title for title, chat in _chat_marks(page).items() if not chat["shown"]}
        assert hidden == {"done 1", "done 2"}, (
            f"the Succeeded filter must hide exactly the ticked chats: {hidden}"
        )
    finally:
        context.close()


def test_failed_row_still_renders_red_cross(daemon_browser: Browser, tmp_path: Path) -> None:  # noqa: F811
    """A failed row renders its red cross and no tick."""
    seed = [{"chat_id": "failed", "task": "failed task", "result": _STOPPED}]
    with daemon_window(daemon_browser, tmp_path / "daemon", seed) as (page, _sent, received):
        # The daemon's answer to the page's request for its rows, then the row in time.
        await_frame(page, received, "history", offset=0)
        expect(page.locator("#history-list .sidebar-item")).to_have_count(1, timeout=PAGE_MS)
        unfold_chat(page, "failed")
        rows = _row_states(page)
        assert rows[0]["hasFailed"] is True, rows
        assert rows[0]["hasCompleted"] is False, rows
        assert rows[0]["hasRunning"] is False, rows


def test_failed_row_still_renders_red_cross_without_remote_chat(_browser) -> None:
    """A failed row renders its red cross and no tick on the page
    without the ``remote-chat`` body class, which no daemon serves:
    the row is handed to it as a ``history`` event."""
    context, page = _open_history_page(_browser, remote=False)
    try:
        _post_history(page, [
            _make_session(task_id=701, title="failed task", failed=True)
        ])
        rows = _row_states(page)
        assert rows[0]["hasFailed"] is True, rows
        assert rows[0]["hasCompleted"] is False, rows
        assert rows[0]["hasRunning"] is False, rows
    finally:
        context.close()


def test_live_running_to_completed_transition_shows_green_tick(
    daemon_browser: Browser, tmp_path: Path, held_model: tuple[str, Event],  # noqa: F811
) -> None:
    """A row first drawn while its task runs and drawn again once the
    task has finished (a task that finishes while the page is open)
    swaps its spinner for the green ``.sidebar-item-completed`` tick,
    which does not spin, stays when the daemon lists the ended task a
    second time while its row is on screen, is drawn again when a
    later listing brings the row back to the same document, and is
    there when the page is loaded again.

    The task is the only one the daemon has: the reader starts it in
    the page, and it runs until the test lets the stand-in model answer.
    The listings to the same document are the daemon's answers to the
    search box: to a word of the task's title, which lists the task
    again while its row is on screen (the page keeps its rows until an
    answer is in); to a text no task has, which empties the list; and
    to the box being cleared, whose answer brings the row on screen
    then.
    """
    model_url, release = held_model
    with daemon_window(daemon_browser, tmp_path / "daemon", [], model_url=model_url) as (
        page, sent, received
    ):
        row = page.locator("#history-list .sidebar-item")
        seen = received_so_far(page, received)
        start_task(page, "live task")
        # The daemon lists the task as running once it has started it.
        await_frame(
            page, received, "history", seen, where=functools.partial(_lists_live_task, True)
        )
        expect(row.locator(".sidebar-item-running")).to_have_count(1, timeout=PAGE_MS)
        rows = _row_states(page)
        assert rows[0]["hasRunning"] is True, rows
        assert rows[0]["hasCompleted"] is False, rows

        seen = received_so_far(page, received)
        release.set()
        # The daemon lists the task as ended once the stand-in model has answered.
        ended = functools.partial(_lists_live_task, False)
        await_frame(page, received, "history", seen, where=ended)
        expect(row.locator(".sidebar-item-completed")).to_have_count(1, timeout=PAGE_MS)
        rows = _row_states(page)
        assert rows[0]["hasRunning"] is False, rows
        assert rows[0]["hasCompleted"] is True, (
            "after a live running→completed transition the row MUST "
            f"render the green tick; rows: {rows}"
        )
        anim = page.evaluate(
            "() => getComputedStyle("
            "document.querySelector('#history-list .sidebar-item-completed')"
            ").animationName"
        )
        assert anim == "none", (
            "the completed tick must NOT inherit the spinner animation; "
            f"got animation-name={anim!r}"
        )

        # The reader searches for the task by a word of its title: the daemon lists the
        # ended task a second time while its row is on screen.  The page has the answer;
        # for half a second (the static page read the row at once) the row keeps its mark.
        ticked = [{"hasRunning": False, "hasCompleted": True, "hasFailed": False}]
        again = _search(page, sent, received, "live")
        assert ended(again), again["sessions"]
        page.wait_for_timeout(500)
        rows = _row_states(page)
        assert rows == ticked, (
            "green tick MUST persist across subsequent history "
            f"refreshes once the task has completed; rows: {rows}"
        )

        # The reader searches for a task there is none of: the daemon answers with no row.
        none = _search(page, sent, received, "no such task")
        assert none["sessions"] == [], none["sessions"]
        expect(row).to_have_count(0, timeout=PAGE_MS)
        # The reader clears the box: the daemon lists the ended task again, to this document.
        again = _search(page, sent, received, "")
        assert ended(again), again["sessions"]
        expect(row.locator(".sidebar-item-completed")).to_have_count(1, timeout=PAGE_MS)
        rows = _row_states(page)
        assert rows == ticked, (
            "green tick MUST be drawn again from a later history "
            f"answer to the same document; rows: {rows}"
        )

        # The reader loads the page again: the daemon lists the task to a document
        # that never saw it run.
        seen = received_so_far(page, received)
        reload_retrying_network_change(page)
        await_frame(page, received, "history", seen, offset=0, where=ended)
        expect(row.locator(".sidebar-item-completed")).to_have_count(1, timeout=PAGE_MS)
        rows = _row_states(page)
        assert rows[0]["hasCompleted"] is True, (
            f"the tick of a task that ended MUST show after a reload; rows: {rows}"
        )


def test_live_running_to_completed_transition_shows_green_tick_without_remote_chat(
    _browser,
) -> None:
    """A row first rendered as ``is_running:true`` and then
    re-rendered as ``is_running:false, failed:false`` swaps its
    spinner for the green ``.sidebar-item-completed`` tick, which does
    not spin and stays when a second ``history`` event lists the ended
    task while its row is on screen, on the page without the
    ``remote-chat`` body class.

    No daemon serves that page, so the three listings are handed to
    it as ``history`` events, the third equal to the second."""
    context, page = _open_history_page(_browser, remote=False)
    try:
        _post_history(page, [
            _make_session(task_id=801, title="live task", is_running=True)
        ])
        rows = _row_states(page)
        assert rows[0]["hasRunning"] is True, rows
        assert rows[0]["hasCompleted"] is False, rows

        _post_history(page, [
            _make_session(task_id=801, title="live task", is_running=False)
        ])
        rows = _row_states(page)
        assert rows[0]["hasRunning"] is False, rows
        assert rows[0]["hasCompleted"] is True, (
            "after a live running→completed transition the row MUST "
            f"render the green tick; rows: {rows}"
        )
        anim = page.evaluate(
            "() => getComputedStyle("
            "document.querySelector('#history-list .sidebar-item-completed')"
            ").animationName"
        )
        assert anim == "none", (
            "the completed tick must NOT inherit the spinner animation; "
            f"got animation-name={anim!r}"
        )

        _post_history(page, [
            _make_session(task_id=801, title="live task", is_running=False)
        ])
        rows = _row_states(page)
        assert rows[0]["hasCompleted"] is True, (
            "green tick MUST persist across subsequent history "
            f"refreshes once the task has completed; rows: {rows}"
        )
    finally:
        context.close()
