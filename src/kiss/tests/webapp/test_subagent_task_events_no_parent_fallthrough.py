# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end checks, in Chromium, that a sub-agent's transcript never
lands in its parent's.

``_open_persisted_subagent_tabs`` once sent ``task_events`` for each
sub-agent tab of a chat, and it could reach the page before the
``openSubagentTab`` that creates the tab.  The ``task_events`` handler
of ``media/main.js`` then fell through to the active tab's replay path
and rendered the sub-agent's events under the parent's result.

A daemon no longer sends a page that: the walk of a stored chat
(``_open_persisted_subagent_tabs`` of ``server.py``) sends per
sub-agent ``openSubagentTab`` and ``replay_deferred`` while it runs and
``subagentDone`` once it is over, and the transcript of a sub-agent's
tab is sent to a page that asked for the tab by name only, behind the
``openSubagentTab`` of the same replay (``_replay_session`` calls
``_announce_or_end_subagent_tab`` before it builds the ``task_events``
frame).  Two tests run on a real daemon's page: one opens a stored
chat with finished sub-agents from the Chats list, the other starts a
sub-agent and reads the parent's transcript while the sub-agent's
arrives.

One case stays on the static copy of the page
(``test_history_failed_red_cross._build_test_page``): ``task_events``
for a sub-agent tab the page does not have.  The one way a daemon can
send it is a replay that the sub-agent's end overtakes, between the
check that the tab still shows the sub-agent and the send
(``_replay_session``, the ``_tab_bound_to`` check behind the send
reservation, against ``_end_subagent_view_locked``, which sends
``subagentDone`` and drops the tab's pin): the page then closes the tab
and gets the transcript.  Both ends of that window are inside the
daemon, so no test can put a page there by acting on it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from threading import Event
from typing import Any

from playwright.sync_api import Browser, Page, expect

from kiss.tests.webapp.test_history_failed_red_cross import (
    PAGE_MS,
    SUBAGENT_TASK,
    _open_history_page,
    await_frame,
    daemon_browser,  # noqa: F401  (module fixture used by param name)
    daemon_page,
    daemon_window,
    open_window,
    received_so_far,
    show_chats,
    start_subagents,
    subagent_model,  # noqa: F401  (fixture used by param name)
    subagent_seed,
)

_PARENT_TASK = "Parent task that owns the chat"
_SUB_TEXT = "SUB-AGENT OUTPUT THAT MUST NOT LEAK"
_NEXT_TASK = "Second parent task replayed later"
_STORED_TASK = "start sub-agents"

# Milliseconds a page is watched for a frame the daemon must not send after its last one.
_WATCH_MS = 500


def _replay(page, tab_id: str, task_id: str, task: str, text: str) -> None:
    """Deliver the daemon's ``task_events`` replay of *task* to *tab_id*."""
    page.evaluate(
        "(ev) => window.__post(ev)",
        {
            "type": "task_events", "tabId": tab_id, "chat_id": "chat-1",
            "task_id": task_id, "task": task,
            "events": [
                {"type": "task_start", "task": task},
                {"type": "system_output", "text": text + "\n"},
            ],
        },
    )


def _screen(page) -> dict:
    """What the reader sees: the active tab, the transcript's text, the
    task panels it opens with, and every open tab's title."""
    return dict(page.evaluate(
        """() => ({
          active: window._testApi.getActiveTabId(),
          text: document.getElementById('output').textContent,
          panels: Array.from(document.querySelectorAll('#output .task-panel-text'))
            .map(el => el.textContent),
          tabs: window._testApi.openTabs().map(t => [t.id, t.title]),
        })"""
    ))


def _frames(received: list[str], kind: str) -> list[dict[str, Any]]:
    """The frames of type *kind* among the frames *received* from the daemon."""
    named = [json.loads(text) for text in list(received) if f'"{kind}"' in text]
    return [frame for frame in named if frame.get("type") == kind]


def _open_stored_chat(page: Page, received: list[str]) -> str:
    """Pick the stored parent task in the Chats list of *page*; return the tab it opens in.

    The page asks the daemon for the chat (``resumeSession``) and draws
    the transcript the daemon answers with (``task_events``).
    """
    show_chats(page, 1)
    seen = received_so_far(page, received)
    page.locator("#history-list .sidebar-item", has_text=_STORED_TASK).click()
    await_frame(page, received, "task_events", seen)
    expect(page.locator("#output .task-panel-text")).to_have_text([_STORED_TASK], timeout=PAGE_MS)
    return str(page.evaluate("() => window._testApi.getActiveTabId()"))


def test_stored_chat_opens_without_its_finished_subagents(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A stored chat whose task started two sub-agents: the daemon ends each sub-agent's tab
    and sends no transcript for it; the parent's transcript is all the reader sees."""
    with daemon_page(daemon_browser, tmp_path, subagent_seed(2)) as (other_window, _):
        page, _sent, received = open_window(daemon_browser, other_window.url, 1400, 900)
        try:
            tab = _open_stored_chat(page, received)

            # The daemon's answer ends with one ``subagentDone`` per sub-agent; a frame it
            # sent after them is in within the watch.
            subagent_tabs = [f"{tab}__sub_{number:032x}" for number in (1, 2)]
            for subagent_tab in subagent_tabs:
                await_frame(page, received, "subagentDone", tab_id=subagent_tab)
            page.wait_for_timeout(_WATCH_MS)
            ended = _frames(received, "subagentDone")
            assert sorted(f["tab_id"] for f in ended) == subagent_tabs, ended
            screen = _screen(page)
            assert screen["active"] == tab, screen
            assert screen["panels"] == [_STORED_TASK], screen
            assert [opened[0] for opened in screen["tabs"]] == [tab], screen
            assert "sub-agent 1 worked" not in screen["text"], screen
            assert SUBAGENT_TASK not in screen["text"], screen
            replays = _frames(received, "task_events")
            assert [f["tabId"] for f in replays] == [tab], [f["tabId"] for f in replays]
            assert not _frames(received, "openSubagentTab")
        finally:
            page.close()


def test_running_subagent_replays_into_its_own_tab(
    daemon_browser: Browser, subagent_model: tuple[str, Event], tmp_path: Path,  # noqa: F811
) -> None:
    """The transcript of a running sub-agent arrives once in each window that asked, while the
    parent is on screen: it is drawn in the sub-agent's tab and the parent's stays as it was."""
    url, _release = subagent_model
    panels = "#output .task-panel-text"
    with daemon_window(daemon_browser, tmp_path, [], model_url=url) as (
        other_window, _, other_received,
    ):
        page, _sent, received = open_window(daemon_browser, other_window.url, 1400, 900)
        try:
            parent = page.evaluate("() => window._testApi.getActiveTabId()")
            [sub] = start_subagents(page)
            # Each window asked the daemon for the sub-agent's replay, and the daemon sends
            # each answer to the window that asked alone: the other window's answer, in by
            # the end of the watch, is not sent here.
            await_frame(page, received, "task_events", tabId=sub)
            await_frame(other_window, other_received, "task_events", tabId=sub)
            page.wait_for_timeout(_WATCH_MS)
            replays = [f["tabId"] for f in _frames(received, "task_events")]
            assert replays.count(sub) == 1, replays
            before = _screen(page)
            assert before["active"] == parent, before
            assert before["panels"] == ["start 1 sub-agents"], before

            # Both transcripts are in their tabs: a press on an entry redraws from the page.
            seen = received_so_far(page, received)
            page.locator(f'.chat-tab.subagent-tab[data-tab-id="{sub}"]').click()
            expect(page.locator(panels).last).to_have_text(f"{SUBAGENT_TASK} 1", timeout=PAGE_MS)
            page.locator(f'.chat-tab[data-tab-id="{parent}"]').click()
            expect(page.locator(panels)).to_have_text(["start 1 sub-agents"], timeout=PAGE_MS)
            # The sub-agent's tab on screen had the daemon's progress helper run for the
            # sub-agent, in a tab under the sub-agent's (``new_tab``) that closes when the
            # helper's one model call is answered (``subagentDone``).
            helper = await_frame(page, received, "new_tab", seen, parent_tab_id=sub)
            await_frame(page, received, "subagentDone", seen,
                        tab_id=f"{sub}__sub_{helper['task_id']}")
            deadline = time.monotonic() + PAGE_MS / 1000
            while _screen(page)["tabs"] != before["tabs"]:
                assert time.monotonic() < deadline, (before, _screen(page))
                page.wait_for_timeout(50)
            after = _screen(page)
            assert (after["active"], after["panels"]) == (before["active"], before["panels"]), (
                before, after,
            )
        finally:
            page.close()


def test_replay_for_unknown_subagent_tab_leaves_parent_untouched(_browser) -> None:
    """A replay addressed to a tab the page does not have changes nothing
    on screen; a later replay for the active tab still renders.

    Static: a daemon sends this only when a sub-agent ends inside its
    own replay (see the module's docstring), which no test can time.
    """
    context, page = _open_history_page(_browser)
    try:
        parent = page.evaluate("() => window._testApi.getActiveTabId()")
        _replay(page, parent, "1", _PARENT_TASK, "parent line")
        before = _screen(page)
        assert before["panels"] == [_PARENT_TASK], before
        assert "parent line" in before["text"], before

        _replay(page, parent + "__sub_9", "9", "sub-agent task", _SUB_TEXT)
        after = _screen(page)
        assert after == before, (before, after)
        assert _SUB_TEXT not in after["text"]

        _replay(page, parent, "2", _NEXT_TASK, "next line")
        shown = _screen(page)
        assert shown["active"] == parent, shown
        assert shown["panels"] == [_NEXT_TASK], shown
        assert "next line" in shown["text"], shown
        assert _SUB_TEXT not in shown["text"]
    finally:
        context.close()
