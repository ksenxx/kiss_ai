# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end check that a chat tab's title names the task the reader
is looking at.

Every task of the thread opens with its own task panel in the
transcript, so the tab's title is what follows the reader: the tab's
own task, a neighbouring task scrolled into from history, or a history
row's task shown read-only in a fresh tab.  The title is the tab
strip's ``.chat-tab-label`` (``renderTabBar``), checked both on the
bare page and under ``remote-codex.css``, which restyles the tabs.

Only the ACTIVE top-level chat tab follows the reader: a background
chat keeps its own task's title, and a sub-agent tab keeps its
numbered description.

The title follows what the reader unfolds as it follows a scroll: a
Trajectory panel opened in a chat that does not scroll (on a daemon's
own page, ``daemon_page``) retitles the tab to the task that then
fills the chat.

There is no row of chat tabs any more: the strip ``#tab-list`` draws
the chat on screen and its sub-agents only, so a background chat's
title is read from ``window._testApi.openTabs()`` (what the Chats
panel's pick restores) and chats are switched with
``window._testApi.switchToTab``.
"""

from __future__ import annotations

import time

import pytest
from playwright.sync_api import expect

from kiss.tests.webapp.test_history_failed_red_cross import (
    _open_history_page,
    _open_remote_page,
    daemon_browser,  # noqa: F401  (module fixture used by param name)
    daemon_page,
    show_chats,
)

_OWN_TASK = "Refactor the payment service to use the new ledger API"
_PREV_TASK = "Write the migration guide for the ledger"
_PREVIEW_TASK = "Investigate the flaky nightly build on arm64"


def _clip(text: str) -> str:
    """``clipTabTitle``: 30 characters plus an ellipsis."""
    return text if len(text) <= 30 else text[:30] + "\u2026"


def _post(page, event: dict) -> None:
    page.evaluate("(ev) => window.__post(ev)", event)


def _active_tab_id(page) -> str:
    return str(page.evaluate("() => window._testApi.getActiveTabId()"))


def _own_panel_text(page) -> str:
    """The task text the transcript on screen opens with."""
    return str(page.evaluate(
        "() => document.querySelector('#output .task-panel-text').textContent"))


def _active_label(page) -> str:
    return str(page.evaluate(
        "() => document.querySelector("
        "'.chat-tab[aria-selected=\"true\"] .chat-tab-label').textContent"))


def _label(page, tab_id: str) -> str:
    """The text the tab strip shows for *tab_id* (also its aria-label),
    or, for a chat not in the group on screen (no strip entry), the
    title ``openTabs()`` records for it."""
    out = page.evaluate(
        """(tabId) => {
          const tab = document.querySelector(
            '#tab-list .chat-tab[data-tab-id=' + JSON.stringify(tabId) + ']');
          if (tab)
            return {label: tab.querySelector('.chat-tab-label').textContent,
                    aria: tab.getAttribute('aria-label')};
          const rec = window._testApi.openTabs().find(t => t.id === tabId);
          if (!rec) return {error: 'no tab ' + tabId};
          return {label: rec.title, aria: rec.title};
        }""",
        tab_id,
    )
    assert "error" not in out, out
    assert out["aria"] == out["label"], out
    return str(out["label"])


def _click_tab(page, tab_id: str) -> None:
    """Bring *tab_id* on screen: a click on its strip entry when it is
    in the shown group (a sub-agent), else the Chats panel's pick."""
    page.evaluate(
        """(id) => {
          const el = document.querySelector(
            '#tab-list .chat-tab[data-tab-id=' + JSON.stringify(id) + ']');
          if (el) el.click(); else window._testApi.switchToTab(id);
        }""",
        tab_id,
    )
    assert _active_tab_id(page) == tab_id


def _long_events(task: str, n: int = 40) -> list[dict]:
    """A transcript tall enough to scroll in a 900px viewport once its
    Trajectory panel is opened (a finished task replays folded)."""
    events: list[dict] = [{"type": "task_start", "task": task}]
    for i in range(n):
        events.append({"type": "system_output",
                       "text": f"{task}: line {i} of output\n"})
    return events


def _open_trajectories(page) -> None:
    """Open every folded Trajectory panel, as a reader of a finished
    task does: its event panels then give the transcript its height."""
    page.evaluate(
        """() => {
          for (const t of document.querySelectorAll('#output .trajectory.collapsed'))
            t.querySelector(':scope > .trajectory-h').click();
        }"""
    )
    assert page.evaluate(
        "() => document.querySelectorAll('#output .trajectory.collapsed').length") == 0


def _replay_own_task(page, tab_id: str) -> None:
    _post(page, {
        "type": "task_events", "tabId": tab_id, "chat_id": "chat-" + tab_id,
        "task_id": "42", "task": _OWN_TASK, "events": _long_events(_OWN_TASK),
    })
    assert _own_panel_text(page) == _OWN_TASK
    _open_trajectories(page)


def _splice_prev_task(page, tab_id: str) -> None:
    """Splice the previous task above the own task, as the daemon's
    answer to an overscroll does."""
    _post(page, {
        "type": "adjacent_task_events", "tabId": tab_id, "direction": "prev",
        "task": _PREV_TASK, "task_id": "41", "events": _long_events(_PREV_TASK),
    })
    assert page.evaluate(
        "() => document.querySelector('.adjacent-task[data-task-id=\"41\"]')"
        " !== null")
    _open_trajectories(page)


def _scroll_output(page, where: str) -> None:
    """Scroll the transcript to its ``top`` or ``bottom`` and let the
    scroll handler re-derive the shown task."""
    page.evaluate(
        """(where) => {
          const O = document.getElementById('output');
          O.scrollTop = where === 'top' ? 0 : O.scrollHeight;
        }""",
        where,
    )
    page.wait_for_function(
        "(t) => document.querySelector("
        "'.chat-tab[aria-selected=\"true\"] .chat-tab-label').textContent === t",
        arg=_clip(_PREV_TASK if where == "top" else _OWN_TASK),
        timeout=5000,
    )


def _check_strip_follows_reader(page) -> None:
    """The strip's label for the active tab tracks the reader through
    a neighbour scroll."""
    tab_id = _active_tab_id(page)
    _replay_own_task(page, tab_id)
    assert _label(page, tab_id) == _clip(_OWN_TASK)

    _splice_prev_task(page, tab_id)
    # The neighbour opens with its own task panel, above the own task's.
    assert page.evaluate(
        "() => Array.from(document.querySelectorAll('#output .task-panel-text'))"
        ".map(el => el.textContent)") == [_PREV_TASK, _OWN_TASK]
    _scroll_output(page, "top")
    assert _label(page, tab_id) == _clip(_PREV_TASK)

    _scroll_output(page, "bottom")
    assert _label(page, tab_id) == _clip(_OWN_TASK)


def test_label_follows_neighbour_scroll(_browser) -> None:
    """Scrolling into the previous task retitles the active tab to
    that task; scrolling back restores its own."""
    context, page = _open_history_page(_browser)
    try:
        _check_strip_follows_reader(page)
    finally:
        context.close()


def _said(lines: list[str], result: str) -> list[dict]:
    """The events a task stored that said each of *lines* as a
    paragraph and ended with *result*."""
    events: list[dict] = []
    for line in lines:
        events += [{"type": "text_delta", "text": line}, {"type": "text_end"}]
    return [*events, {"type": "result", "success": True, "text": result}]


# Where the chat rests, the label of the tab on screen and the first
# 20 characters of each row the Chats panel highlights.
_SHOWN_JS = """() => ({
  top: document.getElementById('output').scrollTop,
  label: document.querySelector(
    '.chat-tab[aria-selected="true"] .chat-tab-label').textContent,
  rows: [...document.querySelectorAll('#history-list .history-active-task')]
    .map(row => row.textContent.trim().slice(0, 20)),
})"""


def test_label_follows_a_panel_the_reader_unfolds(daemon_browser, tmp_path) -> None:  # noqa: F811
    """What the reader unfolds retitles the tab as a scroll does.

    On a daemon's own page: a chat of two finished tasks, opened from
    the Chats panel in a window its transcript fits, so that nothing
    scrolls.  The previous task, loaded above by a turn of the wheel,
    is a few folded lines there, and the tab names its own task.  With
    its Trajectory panel unfolded, and filled by the daemon, the
    previous task takes the chat over: the label and the highlight of
    the Chats panel name it, and the chat still rests at its top.
    """
    now = time.time()
    guide = [f"Line {n} of the guide." for n in range(60)]
    report = "\n\n".join(f"Paragraph {n} of the report." for n in range(8))
    seed = [
        {"chat_id": "ledger", "task": _PREV_TASK, "timestamp": now - 200,
         "events": _said(guide, "Guide written."), "result": "Guide written."},
        {"chat_id": "ledger", "task": _OWN_TASK, "timestamp": now - 100,
         "events": _said(["Refactored."], report), "result": report},
    ]
    with daemon_page(daemon_browser, tmp_path / "daemon", seed, height=1600) as (page, _sent):
        show_chats(page, 2)
        page.locator("#history-list .sidebar-item", has_text=_OWN_TASK[:20]).click()
        expect(page.locator("#output > .rc")).to_be_visible(timeout=30000)
        # A turn of the wheel past the top of a transcript that fits
        # its chat loads the previous task.
        page.locator("#output").hover()
        page.mouse.wheel(0, -100)
        trajectory = page.locator("#output > .adjacent-task > .trajectory")
        expect(trajectory).to_be_visible(timeout=30000)
        assert page.evaluate(_SHOWN_JS) == {
            "top": 0, "label": _clip(_OWN_TASK), "rows": [_OWN_TASK[:20]]}

        trajectory.locator("> .trajectory-h").click()
        expect(trajectory.locator("> .trajectory-sub > *").first).to_be_visible(timeout=30000)
        assert page.evaluate(_SHOWN_JS) == {
            "top": 0, "label": _clip(_PREV_TASK), "rows": [_PREV_TASK[:20]]}


def test_background_tab_keeps_own_title(_browser) -> None:
    """Only the tab on screen follows the reader: a background chat's
    label stays its own task while the active tab reads a neighbour,
    and the tab's OWN title is what comes back after a tab switch."""
    context, page = _open_history_page(_browser)
    try:
        first = _active_tab_id(page)
        _replay_own_task(page, first)
        _splice_prev_task(page, first)
        _scroll_output(page, "top")
        assert _label(page, first) == _clip(_PREV_TASK)

        page.evaluate("() => window._testApi.createNewTab()")
        second = _active_tab_id(page)
        assert second != first
        _post(page, {"type": "setTaskText", "text": _PREVIEW_TASK,
                     "tabId": second})
        assert _label(page, second) == _clip(_PREVIEW_TASK)
        # The hidden tab is labelled by its own task, not by the
        # neighbour it was parked on.
        assert _label(page, first) == _clip(_OWN_TASK)

        _click_tab(page, first)
        # Back on screen, the label names the task the restored
        # transcript shows (one of the tab's own thread), never the
        # other tab's.
        assert _label(page, first) in (_clip(_OWN_TASK), _clip(_PREV_TASK))
        assert _label(page, first) == _active_label(page)
        assert _label(page, second) == _clip(_PREVIEW_TASK)
    finally:
        context.close()


def test_history_preview_tab_is_titled(_browser) -> None:
    """Clicking a history row whose task has nothing to resume (no
    persisted events, not running) opens a fresh tab showing the task
    read-only: the tab is titled by that task, not "new chat"."""
    context, page = _open_history_page(_browser)
    try:
        before = _active_tab_id(page)
        _post(page, {
            "type": "history", "offset": 0, "generation": 0,
            "sessions": [{
                "id": "chat-preview", "task_id": 7, "title": _PREVIEW_TASK,
                "preview": _PREVIEW_TASK, "timestamp": 1700000000,
                "has_events": False, "failed": False, "is_running": False,
                "tokens": 0, "cost": 0.0, "steps": 0, "is_favorite": False,
                "work_dir": "", "model": "", "is_worktree": False,
                "is_parallel": False, "auto_commit_mode": False,
                "startTs": 1700000000000, "endTs": 1700000001000,
            }],
        })
        page.wait_for_function(
            "() => document.querySelectorAll('#history-list .sidebar-item')"
            ".length === 1",
            timeout=5000,
        )
        page.evaluate(
            "() => document.querySelector('#history-list .sidebar-item').click()")
        tab_id = _active_tab_id(page)
        assert tab_id != before
        assert _own_panel_text(page) == _PREVIEW_TASK
        assert _label(page, tab_id) == _clip(_PREVIEW_TASK)
    finally:
        context.close()


@pytest.mark.parametrize(("task_index", "prefix"), [(2, "3. "), (None, "")])
def test_subagent_tab_keeps_numbered_title(
    _browser, task_index: int | None, prefix: str
) -> None:
    """A sub-agent tab's transcript opens with its description and its
    title is the description (its first 40 characters), numbered by the
    daemon's 0-based ``taskIndex`` when it sends one; the title does not
    follow the reader the way a chat's does."""
    context, page = _open_history_page(_browser)
    try:
        parent = _active_tab_id(page)
        _replay_own_task(page, parent)
        sub_id = parent + "__sub_7"
        event: dict[str, object] = {"type": "openSubagentTab", "tab_id": sub_id,
                 "parent_tab_id": parent, "task_id": "7",
                 "description": _PREVIEW_TASK}
        if task_index is not None:
            event["taskIndex"] = task_index
        _post(page, event)
        _click_tab(page, sub_id)
        assert _own_panel_text(page) == _PREVIEW_TASK
        assert _label(page, sub_id) == prefix + _PREVIEW_TASK[:40]
    finally:
        context.close()


def test_remote_label_follows_neighbour_scroll(_browser) -> None:
    """Remote webapp pills: same rule under ``remote-codex.css``."""
    context, page = _open_remote_page(_browser, 480, 900)
    try:
        assert "remote-chat" in page.evaluate(
            "() => document.body.className").split()
        _check_strip_follows_reader(page)
    finally:
        context.close()
