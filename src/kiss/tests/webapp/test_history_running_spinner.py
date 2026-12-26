# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: the task history panel renders a cyan spinner
circle next to every task that is currently running.

This is the running-indicator counterpart to
``test_history_failed_red_cross.py``.  A daemon in a process of its own
(``daemon_window`` of that module) holds the seeded tasks, some of them
as running, and Chromium shows the daemon's own page, so the tests
exercise the full pipeline that surfaces the
``.sidebar-item-running`` cyan spinner:

* The **backend** half -- the daemon lists the row of a task whose
  worker is alive as ``is_running`` (and not ``failed``) in the
  ``history`` it sends, EVEN when the persisted ``result`` is the
  "Agent Failed Abruptly" sentinel left behind by a prior crashed
  task on the same row.

* The **frontend** half -- ``renderHistory`` in ``media/main.js``
  must render a visible ``.sidebar-item-running`` spinner as the FIRST
  child of every row whose ``is_running`` is ``True``: a 12x12 ring,
  an arc of the brand gradient (violet, blue, cyan: ``--brand-a/b/c``)
  that fades out behind its cyan head,
  rotated by the ``status-spin`` keyframe animation -- the same ring,
  same animation as the composer's ``#wait-spinner``.
  Rows whose ``is_running`` is ``False`` must NOT render the spinner.

* A **live update** half -- a task the reader starts makes the page
  ask its daemon for the list again, and the spinner appears on the
  task's row WITHOUT a full page reload.  Likewise for the end of the
  task, which drops the spinner, and for a task the page lists as
  completed when the daemon's ``status`` says that it runs: the
  spinner appears on the row the task has.

Two cases no daemon sends are shown on that module's static page
(``_open_history_page``), where the test hands the page each event: a
``status`` that ends a task with no ``tasks_updated`` ahead of it, and
a running row in a later page of a list whose first page holds a
completed row.

The same review checklist as the red cross's applies (visible
offsetParent, real viewport, real CSS).
"""

from __future__ import annotations

import functools
import time
from pathlib import Path
from threading import Event
from typing import Any

from playwright.sync_api import Browser, Page, expect

from kiss.tests.webapp.test_history_failed_red_cross import (
    DAEMON_S,
    PAGE_MS,
    _open_history_page,
    _post_history,
    _sample_sessions,
    await_frame,
    daemon_browser,  # noqa: F401  (module fixture used by param name)
    daemon_page,
    daemon_window,
    held_model,  # noqa: F401  (module fixture used by param name)
    received_so_far,
    sent_so_far,
    show_chats,
    start_task,
)

# The paint of every running indicator's ring: one turn that starts
# clear and runs through main.css's brand hues, violet, blue and cyan.
# The page follows the browser's light colour scheme (main.js
# sets body.light-theme), so they are the light theme's
# (``--brand-a/b/c-light``: #7c3aed, #1f6fe5, #0891b2).
_RING = (
    "conic-gradient(from 90deg, rgba(0, 0, 0, 0) 6%, rgb(124, 58, 237) 40%, "
    "rgb(31, 111, 229) 72%, rgb(8, 145, 178))"
)
# The result a task that crashed leaves on its row.
_ABRUPT = "Agent Failed Abruptly"
# The id of the seeded task that a daemon holds as running once told to (``_hold_as_running``).
_HELD_TASK = "ab" * 16
# The rows of the list in order: title, section, spinner, laid out or not.
_ROWS_JS = """
() => Array.from(
  document.querySelectorAll('#history-list .sidebar-item'),
).map(row => ({
  text: row.querySelector('.sidebar-item-text').textContent,
  category: row.dataset.category,
  hasRunningDot: !!row.querySelector('.sidebar-item-running'),
  visible: row.offsetParent !== null,
}))
"""
# Whether the list's running row is laid out.
_RUNNING_ROW_SHOWN_JS = (
    "() => document.querySelector("
    "'#history-list .sidebar-item[data-category=\"running\"]'"
    ").offsetParent !== null"
)
# Whether the list's running row shows its spinning ring, painted *ring*.
_RUNNING_DOT_SHOWN_JS = """
(ring) => {
  const row = document.querySelector(
    '#history-list .sidebar-item[data-category="running"]',
  );
  const dot = row && row.querySelector('.sidebar-item-running');
  if (!row || !dot) return false;
  const cs = getComputedStyle(dot);
  return row.offsetParent !== null &&
    dot.offsetParent !== null &&
    cs.backgroundImage === ring &&
    cs.animationName === 'status-spin';
}
"""


def _tasks() -> list[dict[str, Any]]:
    """Return one running, one failed and one completed task, each in a chat of its own."""
    now = time.time()
    return [
        {"chat_id": "chat-ok", "task": "successful task", "result": "done",
         "timestamp": now - 300},
        {"chat_id": "chat-fail", "task": "failing task", "result": "Task stopped by user",
         "timestamp": now - 200},
        {"chat_id": "chat-run", "task": "running task", "running": True, "timestamp": now - 100},
    ]


def _lists(title: str, running: bool, event: dict[str, Any]) -> bool:
    """Whether the ``history`` *event* lists the task *title* with ``is_running`` *running*."""
    return any(
        row["title"] == title and row["is_running"] is running for row in event["sessions"]
    )


def _list_answered(page: Page, sent: list[dict[str, Any]], received: list[str]) -> None:
    """Return once the daemon has answered every request for its list that *page*, loaded, sends.

    A daemon answers the page's ``ready`` with a ``tasks_updated``, at
    which the page asks for its list once more.  With the answer to its
    last request the page has the rows the daemon holds and no request
    of its own is on the way or due: it sends one the moment a frame
    asks for the list, where it would fold it into a request still in
    flight (``refreshHistory`` of ``main.js``).
    """
    await_frame(page, received, "tasks_updated")
    answered = None
    while True:
        asked = [frame["generation"] for frame in sent[:sent_so_far(page, sent)]
                 if frame["type"] == "getHistory"][-1]
        if asked == answered:
            return
        await_frame(page, received, "history", generation=asked)
        answered = asked


def _asks_for_its_list(page: Page, sent: list[dict[str, Any]], before: int) -> bool:
    """Whether *page* asks its daemon for the list within :data:`PAGE_MS` of this call.

    A test calls this once the daemon's frame that must make the page
    ask has reached the browser (``await_frame``).  The request is one
    of the commands the page sends after its first *before*.
    """
    deadline = time.monotonic() + PAGE_MS / 1000
    while True:
        # The commands sent so far are counted before the clock is read: a request
        # that left after the deadline never counts.
        upto = sent_so_far(page, sent)
        if time.monotonic() >= deadline:
            return False
        if any(frame["type"] == "getHistory" for frame in sent[before:upto]):
            return True
        page.wait_for_timeout(50)


def _hold_as_running(home: Path, task_id: str) -> None:
    """Have the daemon in *home* hold its seeded task *task_id* as running.

    The task is seeded with ``running: "later"``: the daemon registers
    its run once the file ``run-<task id>`` is in its home and answers
    with ``run-<task id>.done`` (``start_remote_daemon``).  It sends no
    page a frame about it.
    """
    (home / f"run-{task_id}").touch()
    # The daemon looks for the file every 20 ms and registers the run: its own part of the step.
    deadline = time.monotonic() + DAEMON_S
    while not (home / f"run-{task_id}.done").exists():
        assert time.monotonic() < deadline, f"the daemon does not hold the task {task_id}"
        time.sleep(0.02)


def test_running_session_renders_spinner(daemon_browser: Browser, tmp_path: Path) -> None:  # noqa: F811
    """Every running task must render exactly one visible
    cyan spinner inside its row.

    Asserts the element exists, is painted, and matches the intended
    geometry / colour / animation from ``main.css``.
    """
    with daemon_page(daemon_browser, tmp_path / "daemon", _tasks()) as (page, _sent):
        show_chats(page, 3)
        info = page.evaluate(
            """
            () => {
              const rows = Array.from(
                document.querySelectorAll('#history-list .sidebar-item'),
              );
              return rows.map(r => {
                const dot = r.querySelector('.sidebar-item-running');
                const txt = r.querySelector('.sidebar-item-text');
                const out = {
                  text: txt ? txt.textContent : null,
                  category: r.dataset.category || null,
                  hasRunningDot: !!dot,
                  hasFailedDot: !!r.querySelector('.sidebar-item-failed'),
                  dotIsFirst: !!dot && r.firstElementChild === dot,
                };
                if (dot) {
                  const cs = getComputedStyle(dot);
                  out.dot = {
                    width: cs.width,
                    height: cs.height,
                    isSpinner: dot.classList.contains('status-spinner'),
                    borderRadius: cs.borderRadius,
                    ringPaint: cs.backgroundImage,
                    ringCut: cs.maskImage,
                    animationName: cs.animationName,
                    animationDuration: cs.animationDuration,
                    animationIterationCount: cs.animationIterationCount,
                    visibility: cs.visibility,
                    display: cs.display,
                    opacity: cs.opacity,
                    offsetWidth: dot.offsetWidth,
                    offsetHeight: dot.offsetHeight,
                    tooltip: dot.dataset.tooltip,
                    ariaLabel: dot.getAttribute('aria-label'),
                  };
                }
                return out;
              });
            }
            """,
        )
        by_text = {r["text"]: r for r in info}

        run = by_text["running task"]
        assert run["category"] == "running", (
            f"running row miscategorised: {run['category']!r}"
        )
        assert run["hasRunningDot"], (
            "running task did not render a .sidebar-item-running element; "
            f"row info: {run}"
        )
        assert run["dotIsFirst"], (
            "running dot must be the FIRST child of the row so it sits "
            "to the left of the title"
        )
        dot = run["dot"]
        assert dot["isSpinner"], "running indicator must be the .status-spinner icon"
        assert dot["width"] == "12px" and dot["height"] == "12px", (
            f"running spinner is not 12x12: {dot['width']} x {dot['height']}"
        )
        assert dot["borderRadius"] in ("5px", "50%"), (
            f"running spinner is not a ring: border-radius={dot['borderRadius']}"
        )
        assert dot["ringCut"].startswith("radial-gradient(") and (
            "calc(100% - 2px)" in dot["ringCut"]
        ), f"running spinner ring must be 2px thick; got {dot['ringCut']!r}"
        assert dot["ringPaint"] == _RING, (
            "running spinner is not the brand's arc: "
            f"background-image={dot['ringPaint']!r}; expected {_RING}"
        )
        assert dot["animationName"] == "status-spin", (
            "running spinner must animate via 'status-spin'; "
            f"animation-name={dot['animationName']!r}"
        )
        assert dot["animationDuration"] == "0.8s", (
            f"running spinner animation duration must be 0.8s; "
            f"got: {dot['animationDuration']!r}"
        )
        assert dot["animationIterationCount"] == "infinite", (
            "running spinner must spin indefinitely; "
            f"iteration-count={dot['animationIterationCount']!r}"
        )
        assert dot["visibility"] == "visible", (
            f"running dot is hidden: visibility={dot['visibility']!r}"
        )
        assert dot["display"] != "none", (
            f"running dot is display:none: display={dot['display']!r}"
        )
        assert float(dot["opacity"]) > 0.0, (
            f"running dot is fully transparent: opacity={dot['opacity']!r}"
        )
        assert dot["offsetWidth"] > 0 and dot["offsetHeight"] > 0, (
            f"running dot has zero box: "
            f"offset={dot['offsetWidth']}x{dot['offsetHeight']}"
        )
        assert dot["tooltip"] == "Task running", (
            f"running dot has wrong tooltip: {dot['tooltip']!r}"
        )
        assert dot["ariaLabel"] == "Task running", (
            f"running dot has wrong aria-label: {dot['ariaLabel']!r}"
        )

        fail = by_text["failing task"]
        assert not fail["hasRunningDot"], (
            "failed task should not render a .sidebar-item-running element"
        )
        assert fail["hasFailedDot"], (
            "failed task should render a .sidebar-item-failed element"
        )

        ok = by_text["successful task"]
        assert not ok["hasRunningDot"], (
            "completed task should not render a .sidebar-item-running element"
        )
        assert not ok["hasFailedDot"], (
            "completed task should not render a .sidebar-item-failed element"
        )


def test_running_filter_is_checked_by_default(daemon_browser: Browser, tmp_path: Path) -> None:  # noqa: F811
    """The History sidebar's #hf-running checkbox must default to
    checked so running rows show as soon as the user unfolds their
    chat's panel (``show_chats`` opens the panels through their
    chevrons; a running task does not unfold its panel on its own).

    A default-unchecked running filter would make the feature appear
    broken even though the dot DOM exists.
    """
    with daemon_page(daemon_browser, tmp_path / "daemon", _tasks()) as (page, _sent):
        defaults = page.evaluate(
            """
            () => ({
              running: document.getElementById('hf-running').checked,
              errors: document.getElementById('hf-errors').checked,
              completed: document.getElementById('hf-completed').checked,
            })
            """
        )
        assert defaults == {"running": True, "errors": True, "completed": True}

        show_chats(page, 3)
        visible_running_dot = page.evaluate(
            """
            () => {
              const row = document.querySelector(
                '#history-list .sidebar-item[data-category="running"]',
              );
              const dot = row && row.querySelector('.sidebar-item-running');
              return !!row && row.offsetParent !== null &&
                !!dot && dot.offsetParent !== null;
            }
            """
        )
        assert visible_running_dot, (
            "running task spinner should be visible with default filters"
        )


def test_running_filter_toggle_hides_and_shows_running_row(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """Unchecking the "Running" filter must hide the running row;
    re-checking it must restore it.  The reader does both on the
    "Running" line of the filter menu."""
    with daemon_page(daemon_browser, tmp_path / "daemon", _tasks()) as (page, _sent):
        show_chats(page, 3)
        assert page.evaluate(_RUNNING_ROW_SHOWN_JS), (
            "running row should be visible before any filter change"
        )

        page.locator("#history-filter-btn").click()
        page.locator('#history-filter-menu .fg-row[data-fg="status"]').click()
        running = page.locator('#fg-status .fg-option[data-for="hf-running"]')
        running.click()
        assert not page.evaluate("() => document.getElementById('hf-running').checked")
        assert not page.evaluate(_RUNNING_ROW_SHOWN_JS), (
            "running row should hide when Running filter is unchecked"
        )

        running.click()
        assert page.evaluate("() => document.getElementById('hf-running').checked")
        assert page.evaluate(_RUNNING_ROW_SHOWN_JS), (
            "running row should reappear when Running filter is re-checked"
        )


def test_status_running_true_event_triggers_history_refresh(
    daemon_browser: Browser, tmp_path: Path, held_model: tuple[str, Event],  # noqa: F811
) -> None:
    """A task that starts running must make the page ask its daemon
    for the list again; the daemon's answer must then make the spinner
    appear on the task's row WITHOUT a full page reload.  The end of
    the task does the same and drops the spinner.

    The reader starts the task in the page; it runs until the test
    lets the stand-in model answer.  The daemon sends ``tasks_updated``
    next to the ``status`` of the task's start and of its end, and the
    page asks at either: the two tests below show that a ``status``
    alone makes it ask.
    """
    model_url, release = held_model
    seed = [{"chat_id": "chat-ok", "task": "successful task", "result": "done",
             "timestamp": time.time() - 300}]
    with daemon_window(
        daemon_browser, tmp_path / "daemon", seed, model_url=model_url
    ) as (page, sent, received):
        rows = page.locator("#history-list .sidebar-item")
        spinners = rows.locator(".sidebar-item-running")
        _list_answered(page, sent, received)
        expect(rows).to_have_count(1, timeout=PAGE_MS)
        assert spinners.count() == 0, "no running dot expected before the task starts running"

        tab_id = page.evaluate("() => window._testApi.getActiveTabId()")
        seen, before = received_so_far(page, received), sent_so_far(page, sent)
        start_task(page, "live task")
        await_frame(page, received, "status", seen, tabId=tab_id, running=True)
        assert _asks_for_its_list(page, sent, before), (
            "a task that starts running must make the page ask for its list again"
        )
        await_frame(
            page, received, "history", seen, where=functools.partial(_lists, "live task", True)
        )
        live = rows.filter(has_text="live task")
        expect(live.locator(".sidebar-item-running")).to_have_count(1, timeout=PAGE_MS)

        seen, before = received_so_far(page, received), sent_so_far(page, sent)
        release.set()
        await_frame(page, received, "status", seen, tabId=tab_id, running=False)
        assert _asks_for_its_list(page, sent, before), (
            "a task that ends must make the page ask for its list again"
        )
        await_frame(
            page, received, "history", seen, where=functools.partial(_lists, "live task", False)
        )
        expect(spinners).to_have_count(0, timeout=PAGE_MS)
        expect(rows).to_have_count(2, timeout=PAGE_MS)


def test_status_alone_puts_the_spinner_on_a_row_listed_as_completed(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A ``status: running=true`` alone must make the page ask its
    daemon for the list again, and the answer must put the spinner on
    the row the page lists as completed: the task keeps its one row.

    The daemon holds a task of its history as running from the moment
    the test says so and tells no page (``_hold_as_running``), so the
    row stays as listed.  The reader then opens the task's chat, and
    the daemon's answer says that the task runs: a ``status`` for the
    chat's tab and no ``tasks_updated``, which leaves the ``status``
    as the one frame that makes the page ask.
    """
    home = tmp_path / "daemon"
    seed = [{"chat_id": "chat-live", "task": "live task", "task_id": _HELD_TASK,
             "events": [{"type": "text", "text": "live task worked"}], "result": "done",
             "running": "later", "timestamp": time.time() - 100}]
    with daemon_window(daemon_browser, home, seed) as (page, sent, received):
        row = page.locator("#history-list .sidebar-item")
        spinner = row.locator(".sidebar-item-running")
        _list_answered(page, sent, received)
        show_chats(page, 1)
        expect(row).to_have_attribute("data-category", "completed", timeout=PAGE_MS)
        assert spinner.count() == 0, "no running dot expected before the task starts running"

        _hold_as_running(home, _HELD_TASK)
        seen, before = received_so_far(page, received), sent_so_far(page, sent)
        row.click()
        await_frame(page, received, "status", seen, running=True)
        assert _asks_for_its_list(page, sent, before), (
            "a status that says a task runs must make the page ask for its list again"
        )
        assert not any(
            '"tasks_updated"' in frame for frame in received[seen:received_so_far(page, received)]
        ), "the daemon sent tasks_updated as well: the status was not alone in making the page ask"
        await_frame(
            page, received, "history", seen, where=functools.partial(_lists, "live task", True)
        )
        expect(spinner).to_have_count(1, timeout=PAGE_MS)
        expect(row).to_have_attribute("data-category", "running", timeout=PAGE_MS)
        expect(row).to_have_count(1, timeout=PAGE_MS)


def test_each_status_event_alone_triggers_history_refresh_on_static_page(
    _browser: Browser,
) -> None:
    """A backend ``status: running=true`` event must trigger the
    frontend to refetch history.  The follow-up ``history`` reply
    with ``is_running=true`` must then make the spinner
    appear on the matching row WITHOUT a full page reload.  A
    ``status: running=false`` must do the same and drop the spinner:
    the task goes from completed to running and back on its one row.

    On the static page, where each ``status`` is the only event the
    page is handed.  No daemon sends the ``status`` that ends a task
    alone: the ``tasks_updated`` of the task's end goes ahead of it,
    and the page asks at that one already.  A task that a daemon
    holds as running (``_hold_as_running``) ends with no frame at all,
    so its row's way back to completed is not a daemon's to show.
    """
    context, page = _open_history_page(_browser, remote=False)
    try:
        finished_sample = dict(_sample_sessions()[2])
        finished_sample["task_id"] = 4001
        finished_sample["id"] = "chat-live"
        finished_sample["title"] = "live task"
        finished_sample["preview"] = "live task"
        _post_history(page, [finished_sample], expected_total=1)
        assert page.evaluate(
            "() => !document.querySelector("
            "'#history-list .sidebar-item .sidebar-item-running'"
            ")"
        ), "no running dot expected before the task starts running"

        page.evaluate(
            "() => { window.__postedMessages.length = 0; }"
        )
        page.evaluate(
            "() => window.__post({"
            " type: 'status', running: true,"
            " startTs: Date.now() - 5000"
            " })"
        )
        page.wait_for_function(
            "() => window.__postedMessages.some("
            "m => m && m.type === 'getHistory'"
            ")",
            timeout=PAGE_MS,
        )
        generation = page.evaluate(
            "() => {"
            " const m = window.__postedMessages.slice().reverse().find("
            " x => x && x.type === 'getHistory'"
            " );"
            " return m ? m.generation : 0;"
            " }"
        )

        live = dict(finished_sample)
        live["is_running"] = True
        live["endTs"] = 0
        _post_history(
            page, [live], generation=int(generation), expected_total=1
        )
        assert page.evaluate(
            "() => !!document.querySelector("
            "'#history-list .sidebar-item .sidebar-item-running'"
            ")"
        ), "running dot must appear after status running=true refresh"

        page.evaluate("() => { window.__postedMessages.length = 0; }")
        page.evaluate(
            "() => window.__post({ type: 'status', running: false })"
        )
        page.wait_for_function(
            "() => window.__postedMessages.some("
            "m => m && m.type === 'getHistory'"
            ")",
            timeout=PAGE_MS,
        )
        generation2 = page.evaluate(
            "() => {"
            " const m = window.__postedMessages.slice().reverse().find("
            " x => x && x.type === 'getHistory'"
            " );"
            " return m ? m.generation : 0;"
            " }"
        )
        finished = dict(finished_sample)
        finished["is_running"] = False
        finished["endTs"] = finished_sample["startTs"] + 1000
        _post_history(
            page, [finished], generation=int(generation2), expected_total=1
        )
        assert page.evaluate(
            "() => !document.querySelector("
            "'#history-list .sidebar-item .sidebar-item-running'"
            ")"
        ), "running dot must disappear after status running=false refresh"
    finally:
        context.close()


def test_running_spinner_is_centered_middle_left_in_history_task_panel(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """At a narrow viewport the running marker must remain at the
    middle-left of the task panel's line of text.

    The History sidebar renders each task as one line: its status
    marker, then its title, cut with an ellipsis.  The cyan running
    marker should stay on the left edge, vertically centered on that
    line.
    """
    seed = [{"chat_id": "chat-run", "task": "a deliberately long running history task title",
             "running": True, "timestamp": time.time() - 100}]
    with daemon_page(
        daemon_browser, tmp_path / "daemon", seed, width=180, height=900
    ) as (page, _sent):
        show_chats(page, 1)
        geometry = page.evaluate(
            """
            () => {
              const row = document.querySelector('#history-list .sidebar-item');
              const dot = row.querySelector('.sidebar-item-running');
              const text = row.querySelector('.sidebar-item-text');
              const rowRect = row.getBoundingClientRect();
              const dotRect = dot.getBoundingClientRect();
              const textRect = text.getBoundingClientRect();
              return {
                rowWidth: rowRect.width,
                firstLineMiddle: (() => {
                  const probe = document.createElement('span');
                  probe.textContent = 'x';
                  text.appendChild(probe);
                  const lineHeight = probe.getBoundingClientRect().height;
                  probe.remove();
                  return textRect.top + lineHeight / 2;
                })(),
                dotMiddle: dotRect.top + dotRect.height / 2,
                textLeft: textRect.left,
                dotLeft: dotRect.left,
              };
            }
            """
        )
        assert 0 < geometry["rowWidth"] < 170, geometry
        assert abs(geometry["dotMiddle"] - geometry["firstLineMiddle"]) <= 2, (
            geometry
        )
        assert geometry["dotLeft"] < geometry["textLeft"], geometry


def test_search_results_can_render_running_spinner(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """Search-triggered history results must use the same running-dot
    rendering path as normal history loads."""
    with daemon_page(daemon_browser, tmp_path / "daemon", _tasks()) as (page, sent):
        page.fill("#history-search", "running")
        show_chats(page, 1)
        searched = [frame for frame in sent[:sent_so_far(page, sent)]
                    if frame["type"] == "getHistory" and frame.get("query") == "running"]
        assert searched, "the search box must ask the daemon for the matching tasks"
        dot_visible = page.evaluate(
            """
            (ring) => {
              const row = document.querySelector('#history-list .sidebar-item');
              const dot = row && row.querySelector('.sidebar-item-running');
              return !!row && row.offsetParent !== null &&
                row.querySelector('.sidebar-item-text').textContent ===
                  'running task' &&
                !!dot && dot.offsetParent !== null &&
                getComputedStyle(dot).backgroundImage === ring &&
                getComputedStyle(dot).animationName === 'status-spin';
            }
            """,
            _RING,
        )
        assert dot_visible, (
            "running search result did not show a visible spinner"
        )


def test_paginated_history_batch_can_append_running_spinner(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A running task arriving in an ``offset > 0`` pagination batch
    must still get a visible spinner when appended to existing
    rows.

    A daemon lists its running tasks first, so one of them is in a
    later page only when more of them run than a page holds (50): this
    daemon runs 51, and its one completed task follows them.  The next
    test shows a later page's running row go ahead of a completed row
    that the list holds from its first page.
    """
    now = time.time()
    seed = [
        {"chat_id": "chat-ok", "task": "successful task", "result": "done",
         "timestamp": now - 500},
        *({"chat_id": f"chat-run-{n:02d}", "task": f"running task {n:02d}", "running": True,
           "timestamp": now - 400 + n} for n in range(51)),
    ]
    with daemon_window(daemon_browser, tmp_path / "daemon", seed) as (page, sent, received):
        rows = page.locator("#history-list .sidebar-item")
        _list_answered(page, sent, received)
        expect(rows).to_have_count(50, timeout=PAGE_MS)
        first_page = set(rows.locator(".sidebar-item-text").all_text_contents())
        seen = received_so_far(page, received)
        page.locator("#history-list").hover()
        page.mouse.wheel(0, 100000)
        await_frame(page, received, "history", seen, offset=50)
        show_chats(page, 52)
        asked = [frame["offset"] for frame in sent[:sent_so_far(page, sent)]
                 if frame["type"] == "getHistory"]
        assert asked.count(50) == 1, asked
        state = page.evaluate(_ROWS_JS)
        appended = [row for row in state if row["text"] not in first_page]
        late = next(iter({f"running task {n:02d}" for n in range(51)} - first_page))
        assert appended == [
            {
                "text": late,
                "category": "running",
                "hasRunningDot": True,
                "visible": True,
            },
            {
                "text": "successful task",
                "category": "completed",
                "hasRunningDot": False,
                "visible": True,
            },
        ]


def test_running_row_of_a_later_page_goes_ahead_of_a_completed_row_on_static_page(
    _browser: Browser,
) -> None:
    """A running task arriving in an ``offset > 0`` pagination batch
    must still get a visible spinner when appended to existing
    rows: it is placed ahead of the completed row that the list holds
    from its first page.

    On the static page: a daemon lists its running tasks first, its
    own and other machines' alike (``_history_order_sql``,
    ``merged_history``), so none sends a running row in a page behind
    one that holds a completed row.
    """
    context, page = _open_history_page(_browser, remote=False)
    try:
        completed = _sample_sessions()[2]
        running = _sample_sessions()[1]
        _post_history(page, [completed], offset=0, expected_total=1)
        _post_history(page, [running], offset=1, expected_total=2)
        state = page.evaluate(_ROWS_JS)
        assert state == [
            {
                "text": "running task",
                "category": "running",
                "hasRunningDot": True,
                "visible": True,
            },
            {
                "text": "successful task",
                "category": "completed",
                "hasRunningDot": False,
                "visible": True,
            },
        ]
    finally:
        context.close()


def test_backend_history_event_renders_spinner_end_to_end(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A daemon whose worker for a task is alive lists the task as
    running, and its page shows the cyan spinner on the task's row:
    the row is the daemon's own, and it still holds the result of a
    run that crashed, which must not turn the spinner into a cross."""
    seed = [{"chat_id": "chat-run", "task": "running task from real backend",
             "running": True, "result": _ABRUPT, "timestamp": time.time() - 100}]
    with daemon_window(daemon_browser, tmp_path / "daemon", seed) as (page, _sent, received):
        event = await_frame(page, received, "history")
        listed = next(
            row for row in event["sessions"] if row["title"] == "running task from real backend"
        )
        assert listed["is_running"] is True and listed["failed"] is False, (
            f"a daemon whose worker for a task is alive lists the task as running: {listed}"
        )
        # A running task does not unfold its chat's panel: the user
        # opens it through the "Show details" chevron.
        show_chats(page, 1)
        row = page.locator("#history-list .sidebar-item")
        expect(row.locator(".sidebar-item-text")).to_have_text("running task from real backend")
        assert page.evaluate(_RUNNING_DOT_SHOWN_JS, _RING), (
            "real backend → frontend pipeline did not render a visible "
            "spinner on the running row"
        )
        assert row.locator(".sidebar-item-failed").count() == 0, (
            "a running row must not show the cross of its earlier, crashed run"
        )
