# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression test, in Chromium: a sub-agent tab opens in the background.

When the daemon starts a sub-agent it sends ``new_tab`` so the page
opens a tab for it under the parent's chat.  The tab used to be made
with ``createNewTab()``, which showed it for a frame, minted a new
backend chat (``newChat``), asked for the welcome screen
(``getWelcomeInfo``) and took keyboard focus from the composer the user
types in.  The tab must instead open without being shown: the parent
stays on screen with the composer focused, the new tab sits right of
the parent under the id the daemon derives from the task, the page asks
once for what the sub-agent did so far, and a second announcement of
the same sub-agent opens nothing more.

A daemon sends the ``new_tab`` of a sub-agent that runs on it once
(``ChatSorcarAgent.run``): a window that connects later is told
``openSubagentTab`` instead (``_open_persisted_subagent_tabs`` of
``server.py``).  What a page does get twice from it is that
``openSubagentTab``: every window answers the ``new_tab`` by asking for
the sub-agent's replay, and the daemon's answer to each
(``_announce_or_end_subagent_tab``) reaches every window.  The first
test therefore has two windows of a real daemon.  A task that is to
start a sub-agent is started in one of them, on a model that holds
that start back until the other window has opened a "New chat": the
open chats are the daemon's (``tabs_state``), so that chat stands after
the parent in the first window's tab list as well, where a tab added
at the end and one put next to its parent land in different places.
The test reads the first window's tab list, the frames its daemon sent
it and the commands it sent back.

The same ``new_tab`` twice is the subject of the second test, on the
static page (``main.js`` through
``test_history_failed_red_cross._build_test_page``): its docstring says
when a daemon sends that.
"""

from __future__ import annotations

import functools
import json
import time
from collections.abc import Iterator
from pathlib import Path
from threading import Event
from typing import Any

import pytest
from playwright.sync_api import Browser, Page

from kiss.tests.server.parallel_agent_harness import StandInModelServer
from kiss.tests.webapp.test_history_failed_red_cross import (
    DAEMON_S,
    PAGE_MS,
    SUBAGENT_TASK,
    SubagentModel,
    _open_history_page,
    await_frame,
    daemon_browser,  # noqa: F401  (module fixture used by param name)
    daemon_window,
    open_window,
    received_so_far,
    sent_so_far,
    start_task,
    subagents_asked,
)
from kiss.tests.webapp.test_tab_switch_race_regression import open_new_chat

# Record the shown tab at every class change and node insertion, as it
# happens (a MutationObserver would only report after the event is
# handled, when a brief switch to the new tab is already undone).
_ACTIVE_WATCH = """() => {
  window.__activeSeen = [];
  const record = () => window.__activeSeen.push(window._testApi.getActiveTabId());
  for (const [proto, names] of [
    [DOMTokenList.prototype, ['add', 'remove', 'toggle', 'replace']],
    [Node.prototype, ['appendChild', 'insertBefore', 'replaceChild']],
    [Element.prototype, ['replaceChildren', 'setAttribute']],
  ]) {
    for (const name of names) {
      const real = proto[name];
      proto[name] = function (...args) { record(); return real.apply(this, args); };
    }
  }
}"""

_ON_SCREEN_JS = "id => window._testApi.getActiveTabId() === id"
_TABS_ARE_JS = """ids =>
  JSON.stringify(window._testApi.openTabs().map(tab => tab.id)) === JSON.stringify(ids)"""


def _start_subagents_when_let(
    model: SubagentModel, fan_out: Event, request: dict[str, Any],
) -> dict[str, Any]:
    """Answer the model call *request* as *model* does, a task's fan-out once *fan_out* is set.

    The call that starts a task's sub-agents waits a minute at most, as
    a held sub-agent's does.
    """
    if subagents_asked(request):
        fan_out.wait(60)
    return model.answer(request)


@pytest.fixture
def held_fan_out() -> Iterator[tuple[str, Event]]:
    """A stand-in model server (:class:`SubagentModel`) whose tasks start sub-agents when told.

    Yields:
        Its address, for :func:`daemon_window`, and the event that lets
        a task ``start N sub-agents`` start them: until it is set the
        task runs with the daemon's progress helper as its only
        sub-agent.  The sub-agents then run until the test ends.
    """
    model = SubagentModel()
    fan_out = Event()
    server = StandInModelServer(functools.partial(_start_subagents_when_let, model, fan_out))
    try:
        yield server.url, fan_out
    finally:
        fan_out.set()
        model.release.set()
        server.stop()


def _frames(received: list[str], kind: str) -> list[dict[str, Any]]:
    """The frames of type *kind* among the frames *received* from the daemon."""
    named = [json.loads(text) for text in list(received) if f'"{kind}"' in text]
    return [frame for frame in named if frame.get("type") == kind]


def _await_frames(
    page: Page, received: list[str], kind: str, count: int, **fields: Any,
) -> list[dict[str, Any]]:
    """Wait until the daemon has sent *page* *count* events of type *kind* with *fields*.

    As :func:`await_frame`, for an event that the daemon sends more
    than once: it has :data:`DAEMON_S` to send them.
    """
    deadline = time.monotonic() + DAEMON_S
    while True:
        found = [
            frame for frame in _frames(received, kind)
            if all(frame.get(key) == value for key, value in fields.items())
        ]
        if len(found) >= count:
            return found
        assert time.monotonic() < deadline, (
            f"the daemon sent the page {len(found)} {kind} with {fields}, not {count}"
        )
        page.wait_for_timeout(20)


def _lists_tab(tab_id: str, snapshot: dict[str, Any]) -> bool:
    """Whether the ``tabs_state`` event *snapshot* lists the chat tab *tab_id*."""
    return any(tab.get("tabId") == tab_id for tab in snapshot.get("tabs", []))


def _announces_held_subagent(event: dict[str, Any]) -> bool:
    """Whether the ``openSubagentTab`` event *event* is for a sub-agent the task started."""
    return str(event.get("description", "")).startswith(SUBAGENT_TASK)


def test_new_tab_opens_subagent_in_background(
    daemon_browser: Browser, held_fan_out: tuple[str, Event], tmp_path: Path,  # noqa: F811
) -> None:
    """One ``new_tab`` for one sub-agent opens one background tab between its parent and the
    chat after it and asks for one replay, answered to this window alone (one
    ``openSubagentTab``, though another window asked too); nothing on screen or in focus
    moves off the parent."""
    url, fan_out = held_fan_out
    with daemon_window(daemon_browser, tmp_path, [], model_url=url) as (
        other_window, _, other_received,
    ):
        page, sent, received = open_window(daemon_browser, other_window.url, 1400, 900)
        try:
            parent = page.evaluate("() => window._testApi.getActiveTabId()")
            start_task(page, "start 1 sub-agents")
            # The daemon lists the task's tab to the other window, where it takes the place
            # of that window's idle chat.
            await_frame(
                other_window, other_received, "tabs_state",
                where=functools.partial(_lists_tab, parent),
            )
            other_window.wait_for_function(_ON_SCREEN_JS, arg=parent, timeout=PAGE_MS)
            # The daemon's progress helper, the task's only sub-agent so far, has ended: its
            # tab is closed.
            await_frame(page, received, "subagentDone")
            before_other = received_so_far(page, received)
            other = open_new_chat(other_window)
            await_frame(
                page, received, "tabs_state", before_other,
                where=functools.partial(_lists_tab, other),
            )
            page.wait_for_function(_TABS_ARE_JS, arg=[parent, other], timeout=PAGE_MS)
            page.evaluate(_ACTIVE_WATCH)
            asked_before = sent_so_far(page, sent)
            before_fan_out = received_so_far(page, received)

            fan_out.set()

            announced = await_frame(
                page, received, "openSubagentTab", before_fan_out, where=_announces_held_subagent,
            )
            sub, task_id = announced["tab_id"], announced["task_id"]
            assert sub == f"{parent}__sub_{task_id}"
            # Both windows asked for the sub-agent's replay; each answer goes to its asker
            # alone, so the other window's answer never reaches this one.
            _await_frames(other_window, other_received, "openSubagentTab", 1, tab_id=sub)
            # A page that showed the tab only on what follows an announcement (the tab's
            # ``status``, its ``task_events``) has done so by now.
            page.wait_for_timeout(500)
            announcements = [f for f in _frames(received, "openSubagentTab") if f["tab_id"] == sub]
            assert len(announcements) == 1, announcements
            spawns = [f for f in _frames(received, "new_tab") if f["task_id"] == task_id]
            assert len(spawns) == 1, spawns
            assert spawns[0]["parent_tab_id"] == parent, spawns
            seen = page.evaluate("() => window.__activeSeen")
            assert seen and set(seen) == {parent}, seen
            assert page.evaluate("() => window._testApi.getActiveTabId()") == parent
            assert page.evaluate("() => document.activeElement.id") == "task-input"
            tabs = page.evaluate("() => window._testApi.openTabs()")
            assert [t["id"] for t in tabs] == [parent, sub, other], tabs
            assert tabs[1]["isSubagentTab"] is True
            assert tabs[1]["isRunning"] is True
            posted = sent[asked_before:]
            kinds = [m.get("type") for m in posted]
            assert "newChat" not in kinds and "getWelcomeInfo" not in kinds, kinds
            replays = [m for m in posted if m.get("type") == "resumeSession"
                       and m.get("taskId") == task_id]
            assert len(replays) == 1, posted
            assert replays[0]["tabId"] == sub, replays
        finally:
            page.close()


def test_a_new_tab_delivered_twice_opens_one_background_tab(_browser) -> None:
    """Two deliveries of one ``new_tab`` open one background tab and ask
    for one replay; nothing on screen or in focus moves off the parent.

    On the static page, the event handed to it twice.  A daemon sends a
    page the ``new_tab`` of a sub-agent again in one case: the sub-agent
    runs on a registered machine (``run_agent`` with ``machine``) and
    the page says ``ready`` a second time while it runs, which a page
    does when its socket was lost and is open again
    (``RemoteTabs.replay_to``).  A page's socket to a daemon that stays
    up is lost when the network drops it or, the page hearing nothing,
    after 45 s of silence (``_STALE_AFTER_MS`` of ``transport.js``);
    with the browser's network taken down and brought back the socket
    stays open and the page says no second ``ready``.  For a sub-agent
    that runs on the daemon itself no further window and no such outage
    brings a second ``new_tab``.
    """
    context, page = _open_history_page(_browser)
    try:
        parent = page.evaluate("() => window._testApi.getActiveTabId()")
        page.evaluate("(id) => window.__post({type: 'status', running: true, tabId: id})",
                      parent)
        page.evaluate("() => window._testApi.createNewTab()")
        other = page.evaluate("() => window._testApi.getActiveTabId()")
        assert other != parent
        page.evaluate("(id) => window._testApi.switchToTab(id)", parent)
        page.focus("#task-input")
        page.evaluate("() => { window.__postedMessages.length = 0; }")
        page.evaluate(_ACTIVE_WATCH)
        spawn = {"type": "new_tab", "parent_tab_id": parent, "task_id": "t42"}

        page.evaluate("(ev) => window.__post(ev)", spawn)
        page.evaluate("(ev) => window.__post(ev)", spawn)

        seen = page.evaluate("() => window.__activeSeen")
        assert seen and set(seen) == {parent}, seen
        assert page.evaluate("() => window._testApi.getActiveTabId()") == parent
        assert page.evaluate("() => document.activeElement.id") == "task-input"
        tabs = page.evaluate("() => window._testApi.openTabs()")
        assert [t["id"] for t in tabs] == [parent, f"{parent}__sub_t42", other], tabs
        assert tabs[1]["isSubagentTab"] is True
        assert tabs[1]["isRunning"] is True
        posted = page.evaluate("() => window.__postedMessages")
        kinds = [m.get("type") for m in posted]
        assert "newChat" not in kinds and "getWelcomeInfo" not in kinds, posted
        replays = [m for m in posted if m.get("type") == "resumeSession"]
        assert len(replays) == 1, posted
        assert replays[0]["taskId"] == "t42", replays
        assert replays[0]["tabId"] == f"{parent}__sub_t42", replays
    finally:
        context.close()
