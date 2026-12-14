# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Running history sections through real SQLite, daemon tasks, WSS and Chromium.

The live task is a real daemon task that waits in the real Bash tool for a
release file. Its model is the tests' local stand-in endpoint
(``StandInModelServer``), so the run needs no API key and no network. No
worker, transport, clock or browser API is replaced. Completed rows and
historical dates are fixture data in the isolated test database.

The daemon writes finite timestamps and chat IDs. Missing/invalid timestamp and
ID compatibility branches require legacy or malformed protocol payloads; the
existing renderer regressions cover them without replacing the real daemon here.
Set HISTORY_JS_COVERAGE to a directory under tmp/ to collect Chromium coverage.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, cast

import pytest
from playwright.sync_api import expect, sync_playwright

from kiss.agents.sorcar import persistence
from kiss.agents.sorcar.daemon_client import run
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    StandInModelServer,
    finish_response,
    tool_call_response,
)
from kiss.tests.server.test_content_tab_file_links import _ServerHarness
from kiss.tests.webapp.test_content_tab_file_links import _open_page
from kiss.tests.webapp.test_history_filter_menu import open_filter_options, pick_filter_option


def _seed(harness: _ServerHarness, title: str, chat: str, timestamp: float) -> str:
    """Persist a completed task with a historical launch time."""
    task_id, _ = persistence._add_task(
        title,
        chat,
        {"work_dir": str(harness.work_dir)},
    )
    persistence._save_task_result("done", task_id=task_id)
    _date(task_id, timestamp)
    return task_id


def _date(task_id: str, timestamp: float) -> None:
    """Set fixture chronology without replacing the real clock."""
    with persistence._rw_lock.write_lock():
        persistence._get_db().execute(
            "UPDATE task_history SET timestamp = ? WHERE id = ?",
            (timestamp, task_id),
        )


def _respond(release: Path, _request: dict[str, Any]) -> dict[str, Any]:
    """Answer the live task's model calls: wait in Bash for *release*, then finish.

    The wait is asked for again until the test releases the task: one
    wait cannot span the UI steps of a loaded run, because a foreground
    Bash call longer than ``bash_detach_seconds`` (120 s) goes on as a
    background job and returns.
    """
    if release.exists():
        return finish_response("released")
    return tool_call_response(
        "Bash",
        {
            "command": f"while [ ! -f '{release}' ]; do sleep 0.2; done",
            "description": "Wait for the release file",
            "timeout_seconds": 60,
        },
    )


def _start_live_task(
    pool: ThreadPoolExecutor,
    harness: _ServerHarness,
    model: StandInModelServer,
    prompt: str,
    chat_id: str,
    started: threading.Event,
    cancel: threading.Event,
) -> Future[Any]:
    """Start a real daemon task of *chat_id* that waits for the release file (``_respond``)."""
    return pool.submit(
        run,
        prompt,
        chat_id=chat_id,
        model=STANDIN_MODEL,
        model_config=model.model_config,
        work_dir=str(harness.work_dir),
        auto_classify=False,
        use_memory=False,
        use_web_tools=False,
        is_parallel=False,
        tool_profile="bash",
        max_budget=2,
        endpoint_file=Path(harness.tmpdir) / "sorcar-local.json",
        running=started,
        cancel=cancel,
        # The task must outlive every UI step of its test: a parallel
        # full-suite run stretches them well past 180 s, and a task
        # stopped early drops out of the Running section before the
        # test releases it.
        timeout=600,
        stop_on_timeout=True,
    )


def _assert_live(task: Future[Any]) -> None:
    """Fail with the live task's own result when it ended before the test released it."""
    assert not task.done(), f"the live task ended early: {task.result().text}"


def _record_error(errors: list[str], error: Exception) -> None:
    """Keep browser errors without replacing any application behavior."""
    errors.append(str(error))


def _shape(page) -> list[str]:
    """Describe visible sections and top-level rows/chats in DOM order."""
    return cast(
        list[str],
        page.locator("#history-list > :visible").evaluate_all(
            """els => els.map(el => {
            if (el.classList.contains('history-day-sep')) return el.textContent;
            if (el.classList.contains('history-chat-group')) return el.dataset.chatId;
            return el.querySelector('.sidebar-item-text')?.textContent || el.textContent;
        })""",
        ),
    )


def _load_more(page, count: int) -> None:
    """Keep scrolling through concurrent real status refreshes until the page arrives."""
    page.wait_for_function(
        """count => {
            const list = document.getElementById('history-list');
            if (list.querySelectorAll('.sidebar-item').length === count) return true;
            list.scrollTop = list.scrollHeight;
            list.dispatchEvent(new Event('scroll'));
            return false;
        }""",
        arg=count,
        timeout=10000,
    )


@pytest.mark.parametrize("flat", [False, True], ids=["grouped", "flat"])
def test_running_history_section_lifecycle(flat: bool) -> None:
    """An old live task is pinned, survives paging, and returns on completion."""
    harness = _ServerHarness()
    release = harness.work_dir / "release-history-task"
    started = threading.Event()
    cancel = threading.Event()
    today = dt.datetime.now().replace(hour=12, minute=0, second=0, microsecond=0)
    yesterday = (today - dt.timedelta(days=1)).timestamp()
    prompt = "section-live: wait for the release file"
    model = StandInModelServer(partial(_respond, release))
    pool = ThreadPoolExecutor(max_workers=1)
    task = _start_live_task(
        pool, harness, model, prompt, "running-section-chat", started, cancel,
    )
    try:
        assert started.wait(60), "the real daemon task must start"
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                headless=True, args=["--ignore-certificate-errors"]
            )
            context, page, _ = _open_page(browser, harness)
            coverage_dir = os.environ.get("HISTORY_JS_COVERAGE")
            profiler = context.new_cdp_session(page) if coverage_dir else None
            if profiler:
                profiler.send("Profiler.enable")
                profiler.send(
                    "Profiler.startPreciseCoverage", {"callCount": True, "detailed": True},
                )
            errors: list[str] = []
            page.on("pageerror", partial(_record_error, errors))
            try:
                # Wait for the task runner's actual persisted history row.
                live = page.locator("#history-list .sidebar-item").filter(has_text=prompt)
                expect(live).to_have_count(1, timeout=60000)
                live_id = next(
                    str(row["id"]) for row in persistence._load_history() if row["task"] == prompt
                )
                _date(live_id, yesterday)
                _seed(
                    harness,
                    "section-live companion",
                    "running-section-chat",
                    today.timestamp() - 60,
                )
                _seed(harness, "section-live newest", "newest-chat", today.timestamp())
                for i in range(52):
                    _seed(
                        harness, f"other completed {i}", "other-chat", today.timestamp() - 120 - i
                    )
                _seed(harness, "older completed", "older-chat", yesterday - 60)
                # This is the production refresh signal for changed persisted history.
                harness.server._printer.broadcast({"type": "tasks_updated"})
                # 56 rows: the live task plus the 55 seeded above.  The
                # first page holds 50, but folded chat groups leave the
                # list unfilled, so the panel pages the rest in at once
                # (applyHistoryFilterVisibility -> loadMoreHistory).
                expect(page.locator("#history-list .sidebar-item")).to_have_count(56)
                if flat:
                    pick_filter_option(page, "group", "None")
                # A task that died at start (its model import, say) is
                # dated history, not "Running": name the real cause.
                _assert_live(task)
                expect(page.locator("#history-list > .history-day-sep").first).to_have_text(
                    "Running"
                )
                expect(live.locator(".status-spinner")).to_have_count(1)
                assert _shape(page)[1] == (prompt if flat else "running-section-chat")
                assert "Today" in _shape(page)

                # Expand the completed chat so grouped mode has enough visible
                # rows to scroll and request its next real page.
                if not flat:
                    page.click('[data-chat-id="other-chat"] .history-chat-collapse')
                _load_more(page, 56)
                # Every task has a text of its own: a text listed twice
                # is a task listed twice.
                texts = page.locator("#history-list .sidebar-item-text").all_text_contents()
                assert len(texts) == len(set(texts)) == 56
                assert _shape(page)[0] == "Running"
                # Visibility/midnight relabeling must not turn Running into a date.
                page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
                assert _shape(page)[0] == "Running"

                # Every layout switch keeps the pinned section and date boundary.
                _assert_live(task)
                pick_filter_option(page, "group", "Chat" if flat else "None")
                assert _shape(page)[0] == "Running"
                pick_filter_option(page, "group", "None" if flat else "Chat")
                assert _shape(page)[0] == "Running"

                # Search/tag predicates must apply before running-first paging.
                # More than 50 matches means client-only sorting cannot pass.
                with persistence._rw_lock.write_lock():
                    persistence._get_db().execute(
                        "UPDATE task_history SET tags = 'testing' WHERE task != 'older completed'",
                    )
                page.fill("#history-search", "e")
                expect(page.locator("#history-list .sidebar-item")).to_have_count(50)
                expect(live).to_have_count(1)
                pick_filter_option(page, "tag", "testing")
                expect(page.locator("#history-list > .history-day-sep").first).to_have_text(
                    "Running"
                )
                expect(live).to_be_visible()
                _load_more(page, 55)
                expect(
                    page.locator("#history-list .sidebar-item").filter(has_text="older completed")
                ).to_have_count(0)
                texts = page.locator("#history-list .sidebar-item-text").all_text_contents()
                assert len(texts) == len(set(texts)) == 55
                pick_filter_option(page, "tag", "All")

                # The newer companion shares the running chat: its date and row
                # order must remain correct when the prioritized row arrived first.
                page.fill("#history-search", "section-live")
                expect(page.locator("#history-list .sidebar-item")).to_have_count(3)
                assert _shape(page) == (
                    ["Running", prompt, "Today", "section-live newest", "section-live companion"]
                    if flat
                    else ["Running", "running-section-chat", "Today", "newest-chat"]
                )
                if not flat:
                    titles = page.locator(
                        '[data-chat-id="running-section-chat"] .sidebar-item-text',
                    ).all_text_contents()
                    assert titles == ["section-live companion", prompt]

                # Empty filters hide the Running label as well as dated sections.
                # The Status options are unticked in one visit to the menu,
                # which stays open until its button is clicked again.
                statuses = open_filter_options(page, "status")
                expect(statuses).to_have_text(["Running", "Errored", "Succeeded"])
                for status in statuses.all():
                    status.click()
                    expect(status).to_have_attribute("aria-checked", "false")
                expect(page.locator("#history-list .sidebar-empty-filter")).to_be_visible()
                expect(page.locator("#history-list > .history-day-sep:visible")).to_have_count(0)
                for status in statuses.all():
                    status.click()
                    expect(status).to_have_attribute("aria-checked", "true")
                page.click("#history-filter-btn")
                # The list re-renders after the Status options change, so
                # wait for the Running label instead of snapshotting at once.
                _assert_live(task)
                expect(page.locator("#history-list > :visible").first).to_have_text("Running")

                # Natural task-runner completion must update the already-open
                # history, without reload, manual refresh or injected UI messages.
                release.touch()
                result = task.result(timeout=120)
                assert result.success, result.text
                expect(
                    page.locator("#history-list > .history-day-sep").filter(has_text="Running")
                ).to_have_count(0)
                expect(live).to_be_visible()
                expect(page.locator("#history-list .sidebar-item")).to_have_count(3)
                # Launched yesterday but completed just now: the panel sorts
                # by completion time, so the live task lands in Today, placed
                # by when it finished relative to the seeded noon rows.
                end_ms = persistence._get_db().execute(
                    "SELECT end_ts FROM task_history WHERE id = ?", (live_id,),
                ).fetchone()[0]
                assert end_ms > 0
                done = end_ms / 1000.0
                if flat:
                    expected = ["Today", "section-live newest", "section-live companion"]
                    expected.insert(
                        sum(done < ts for ts in (today.timestamp(), today.timestamp() - 60)) + 1,
                        prompt,
                    )
                elif done > today.timestamp():
                    expected = ["Today", "running-section-chat", "newest-chat"]
                else:
                    expected = ["Today", "newest-chat", "running-section-chat"]
                assert _shape(page) == expected
                assert not errors, json.dumps([str(error) for error in errors])
            finally:
                if profiler and coverage_dir:
                    output = Path(coverage_dir)
                    output.mkdir(parents=True, exist_ok=True)
                    (output / ("flat.json" if flat else "grouped.json")).write_text(
                        json.dumps(profiler.send("Profiler.takePreciseCoverage")),
                    )
                context.close()
                browser.close()
    finally:
        release.touch()
        cancel.set()
        pool.shutdown(wait=True, cancel_futures=True)
        harness.stop()
        model.stop()


def test_running_task_on_screen_is_marked_and_found_in_the_list() -> None:
    """The project, the chat and the row of the task the chat on screen runs carry the running mark.

    The task's project and chat are unfolded for it, so its row is on
    screen, and the keyboard stays where it was: in the composer.  A
    panel the user folds stays folded, through a refresh of
    the list too, and its header keeps the mark.  When another chat
    comes on screen the marks go and the chat's panel, which the task
    had unfolded, folds again; back on screen, the running chat is
    marked and unfolded anew.  Nothing is marked once the task is over.
    """
    harness = _ServerHarness()
    release = harness.work_dir / "release-history-task"
    started = threading.Event()
    cancel = threading.Event()
    now = dt.datetime.now().timestamp()
    chat = "marked-live-chat"
    prompt = "marked-live: wait for the release file"
    paper = persistence._save_project("", "Paper", "", None)
    _seed(harness, "marked-live earlier", chat, now - 500)
    _seed(harness, "marked idle", "marked-idle-chat", now - 400)
    persistence._set_chat_project(chat, paper)
    model = StandInModelServer(partial(_respond, release))
    pool = ThreadPoolExecutor(max_workers=1)
    task = _start_live_task(pool, harness, model, prompt, chat, started, cancel)
    try:
        assert started.wait(60), "the real daemon task must start"
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                headless=True, args=["--ignore-certificate-errors"]
            )
            context, page, _ = _open_page(browser, harness)
            errors: list[str] = []
            page.on("pageerror", partial(_record_error, errors))
            try:
                running = re.compile(r"\bhistory-active-running\b")
                folded = re.compile(r"\bcollapsed\b")
                project = page.locator(
                    f'#history-list .history-project[data-project-id="{paper}"]'
                )
                project_header = project.locator(":scope > .history-project-header")
                group = page.locator(f'#history-list .history-chat-group[data-chat-id="{chat}"]')
                header = group.locator(":scope > .history-chat-header")
                idle = page.locator(
                    '#history-list .history-chat-group[data-chat-id="marked-idle-chat"]'
                )
                live = page.locator("#history-list .sidebar-item").filter(has_text=prompt)

                # The page opens on the chat of the running task, which
                # is in a project: both panels are unfolded for it.
                expect(live).to_be_visible(timeout=60000)
                _assert_live(task)
                for marked in (project, group, live):
                    expect(marked).to_have_class(running)
                expect(live).to_be_in_viewport()
                # The list unfolded and scrolled on its own: the keyboard
                # stays in the composer.
                expect(page.locator("#task-input")).to_be_focused()
                # The mark: a bar at the left edge of each of the three.
                for bar in (project_header, header, live):
                    expect(bar).to_have_css("box-shadow", re.compile(r"inset"))
                expect(group.locator(".sidebar-item.history-active-running")).to_have_count(1)

                # The user folds the project: the fold is theirs, through
                # a refresh that brings a new chat, and keeps the mark.
                project_header.locator(".history-project-collapse").click()
                expect(project).to_have_class(folded)
                _seed(harness, "marked newcomer", "marked-new-chat", now)
                harness.server._printer.broadcast({"type": "tasks_updated"})
                expect(
                    page.locator("#history-list .sidebar-item").filter(has_text="marked newcomer")
                ).to_have_count(1)
                expect(project).to_have_class(folded)
                expect(project).to_have_class(running)
                project_header.locator(".history-project-collapse").click()
                expect(live).to_be_visible()

                # Another chat comes on screen: nothing carries the mark,
                # and the panel the task unfolded is folded again.
                idle.locator(".history-chat-title").click()
                expect(idle).to_have_class(re.compile(r"\bhistory-active-chat\b"))
                expect(page.locator("#history-list .history-active-running")).to_have_count(0)
                expect(group).to_have_class(folded)
                expect(project).not_to_have_class(folded)

                # The running chat is opened from the list again.
                header.locator(".history-chat-title").click()
                for marked in (project, group, live):
                    expect(marked).to_have_class(running)
                expect(group).not_to_have_class(folded)
                expect(live).to_be_in_viewport()
                _assert_live(task)

                release.touch()
                result = task.result(timeout=120)
                assert result.success, result.text
                expect(page.locator("#history-list .history-active-running")).to_have_count(0)
                assert not errors, json.dumps(errors)
            finally:
                context.close()
                browser.close()
    finally:
        release.touch()
        cancel.set()
        pool.shutdown(wait=True, cancel_futures=True)
        harness.stop()
        model.stop()
