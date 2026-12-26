# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A deleted task, chat or project leaves the Chats list of every page and the database.

Real daemon (``RemoteAccessServer``) with a real history database and
two real Chromium pages (Playwright) on it: one deletes through the
sidebar and the Projects page, the other watches, with a row menu open
or its sidebar closed.
"""

from __future__ import annotations

import contextlib
import sqlite3

import pytest
from playwright.sync_api import Page, sync_playwright

from kiss.agents.sorcar import persistence
from kiss.tests.conftest import goto_retrying_network_change, reload_retrying_network_change
from kiss.tests.server.test_content_tab_file_links import _ServerHarness
from kiss.tests.webapp.test_content_tab_file_links import _wait_ready

# The chats of the plain list and of each project panel, as chat ids.
_SIDEBAR_JS = """() => {
  const out = {chats: [], projects: {}};
  for (const p of document.querySelectorAll('#history-list .history-project')) {
    out.projects[p.querySelector('.history-project-title').textContent] =
      Array.from(p.querySelectorAll('[data-chat-id]'), g => g.dataset.chatId);
  }
  for (const g of document.querySelectorAll('#history-list [data-chat-id]')) {
    if (!g.closest('.history-project')) out.chats.push(g.dataset.chatId);
  }
  return out;
}"""


@pytest.fixture(scope="module")
def harness():
    """One real daemon for the module."""
    h = _ServerHarness()
    yield h
    h.stop()


def _chat(harness: _ServerHarness, title: str, tasks: int = 1) -> tuple[str, list[str]]:
    work_dir: dict[str, object] = {"work_dir": str(harness.work_dir)}
    ids: list[str] = []
    chat_id = ""
    for i in range(tasks):
        task_id, chat_id = persistence._add_task(f"{title} {i + 1}", chat_id, work_dir)
        persistence._save_task_result("done", task_id)
        ids.append(task_id)
    return chat_id, ids


def _db_count(sql: str, *params: object) -> int:
    with contextlib.closing(sqlite3.connect(str(persistence._DB_PATH))) as db:
        return int(db.execute(sql, params).fetchone()[0])


def _sidebar(page: Page) -> dict:
    state: dict = page.evaluate(_SIDEBAR_JS)
    return state


def _wait_sidebar(page: Page, check) -> dict:
    """Poll the page's list until *check* holds of it (10 s at most)."""
    state: dict = {}
    for _ in range(100):
        state = _sidebar(page)
        if check(state):
            return state
        page.wait_for_timeout(100)
    raise AssertionError(f"sidebar never matched: {state}")


def _confirm_delete(page: Page, row_js: str, arg: str) -> None:
    """Press the delete button of the row *row_js* finds, then its Yes."""
    page.evaluate(
        "([find, arg]) => { const row = (new Function('arg', 'return ' + find))(arg);"
        " row.querySelector('.sidebar-item-delete').click();"
        " row.querySelector('.sidebar-confirm-yes').click(); }",
        [row_js, arg],
    )


_CHAT_HEADER = (
    "document.querySelector('#history-list [data-chat-id=\"' + arg + '\"]')"
    ".querySelector('.history-chat-header')"
)
_TASK_ROW = (
    "Array.from(document.querySelectorAll('#history-list .running-item'))"
    ".find(r => r.innerText.includes(arg))"
)


def test_deletes_leave_every_sidebar_and_the_database(harness) -> None:
    lone, _ = _chat(harness, "lone")
    pair, _ = _chat(harness, "pair", 2)
    in_x, _ = _chat(harness, "inx")
    in_y, _ = _chat(harness, "iny")
    watched, _ = _chat(harness, "watched")
    hidden, _ = _chat(harness, "hidden")
    persistence._set_chat_summary(lone, "Lone titled")
    proj_x = persistence._save_project("", "ProjX", "", None)
    proj_y = persistence._save_project("", "ProjY", "", None)
    persistence._set_chat_project(in_x, proj_x)
    persistence._set_chat_project(in_y, proj_y)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--ignore-certificate-errors"])
        context = browser.new_context(
            ignore_https_errors=True, viewport={"width": 1400, "height": 900},
        )
        doer, watcher = context.new_page(), context.new_page()
        for page in (doer, watcher):
            goto_retrying_network_change(page, harness.base_url + "/")
            _wait_ready(page)
            _wait_sidebar(page, lambda s: lone in s["chats"] and len(s["projects"]) == 2)
            page.evaluate(
                "() => document.querySelectorAll('#history-list .history-project"
                " .history-project-collapse').forEach(b => b.click())"
            )
            _wait_sidebar(page, lambda s: s["projects"] == {"ProjX": [in_x], "ProjY": [in_y]})

        # The last task of a chat: the chat goes from the lists and from
        # the database (its titled summary row too), tombstoned for sync.
        _confirm_delete(doer, _TASK_ROW, "lone 1")
        for page in (doer, watcher):
            _wait_sidebar(page, lambda s: lone not in s["chats"] and pair in s["chats"])
        assert _db_count("SELECT COUNT(*) FROM task_history WHERE chat_id = ?", lone) == 0
        assert _db_count("SELECT COUNT(*) FROM chat_summaries WHERE chat_id = ?", lone) == 0
        assert _db_count("SELECT COUNT(*) FROM deleted_chats WHERE chat_id = ?", lone) == 1

        # A chat inside an unfolded project panel.
        _confirm_delete(doer, _CHAT_HEADER, in_x)
        for page in (doer, watcher):
            _wait_sidebar(page, lambda s: s["projects"].get("ProjX") == [])
        assert _db_count("SELECT COUNT(*) FROM task_history WHERE chat_id = ?", in_x) == 0

        # A project, from the Projects page its settings open: its panel
        # goes, its chat stays, in no project.
        doer.evaluate(
            "pid => document.querySelector('#history-list .history-project[data-project-id=\"'"
            " + pid + '\"] button[aria-label=\"Project settings\"]').click()",
            proj_y,
        )
        doer.wait_for_function(
            "() => Array.from(document.querySelectorAll('.project-delete'))"
            ".some(b => b.getClientRects().length > 0)"
        )
        doer.evaluate(
            "() => { const panel = Array.from(document.querySelectorAll('.project-panel'))"
            ".find(el => Array.from(el.querySelectorAll('input')).some(i => i.value === 'ProjY'));"
            " panel.querySelector('.project-delete').click();"
            " panel.querySelector('.project-delete-yes').click(); }"
        )
        doer.evaluate("() => { if (!document.getElementById('sidebar').classList"
                      ".contains('open')) document.getElementById('menu-btn').click(); }")
        for page in (doer, watcher):
            _wait_sidebar(page, lambda s: "ProjY" not in s["projects"] and in_y in s["chats"])
        assert _db_count("SELECT COUNT(*) FROM projects WHERE id = ?", proj_y) == 0

        # The watcher's "…" menu is open on the chat: its rebuild waits for
        # the menu to close, then the chat goes.
        watcher.evaluate(
            "cid => document.querySelector('#history-list [data-chat-id=\"' + cid + '\"]"
            " .sidebar-item-more').click()",
            watched,
        )
        _confirm_delete(doer, _CHAT_HEADER, watched)
        _wait_sidebar(doer, lambda s: watched not in s["chats"])
        watcher.keyboard.press("Escape")
        _wait_sidebar(watcher, lambda s: watched not in s["chats"])

        # The watcher's sidebar is closed: reopened, it lists what is left.
        watcher.evaluate("() => document.getElementById('sidebar-close').click()")
        _confirm_delete(doer, _CHAT_HEADER, hidden)
        _wait_sidebar(doer, lambda s: hidden not in s["chats"])
        watcher.evaluate("() => document.getElementById('menu-btn').click()")
        _wait_sidebar(watcher, lambda s: hidden not in s["chats"] and pair in s["chats"])

        # A reload paints the kept page one first (paintCachedHistory):
        # none of the deleted chats or projects is in it, nor in the
        # list the reply paints over it.
        deleted = {lone, in_x, watched, hidden}
        cached = watcher.evaluate("() => localStorage.getItem('sorcar-history-page1')")
        assert in_y in cached and pair in cached
        assert not [c for c in deleted if c in cached] and "ProjY" not in cached
        reload_retrying_network_change(watcher)
        _wait_ready(watcher)
        state = _wait_sidebar(watcher, lambda s: pair in s["chats"])
        listed = set(state["chats"]).union(*state["projects"].values())
        assert not deleted & listed and "ProjY" not in state["projects"]
        browser.close()
