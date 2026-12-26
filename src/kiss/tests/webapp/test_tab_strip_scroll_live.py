# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""In Chromium: the group strip moves only when the tab on show changes.

The strip (``#tab-list``: the chat on screen and its sub-agent tabs) is
redrawn for many reasons that are no tab switch: a task starts or ends,
a snapshot renames a tab, a background sub-agent finishes, the daemon
re-announces a sub-agent under a new id.  None of them may move a strip
the user scrolled.  A real switch (a press on another entry, the
successor taking over when the entry on show closes) brings the new
entry into view, and a lone chat has no strip at all.

The first two tests run on the page a daemon of their own serves
(``daemon_window``), in a window narrow enough for a group of thirteen to
overflow.  The group is real: a task started in the page starts twelve
sub-agents on a stand-in model server (:class:`_HeldByTask`), each with
its tab, and each runs until the test ends it.  The reader's part is
done with the mouse (the wheel scrolls the strip, a press lands on the
piece of an entry that peeks in at an edge) and every redraw comes from
what the daemon sends: to a second window opened late, for a task of
another chat, for a sub-agent that ends.  Each redraw is awaited by
the frame that causes it, as the page's socket received it
(``await_frame``, the daemon's part); the page then has ``PAGE_MS`` to
show what the frame says, and a strip that must stay where it is is
watched for :data:`_WATCH_MS` before it is measured.  What is measured
is the strip's own ``scrollLeft`` and the boxes of its entries.

Two cases stay on the static copy of the page
(``test_history_failed_red_cross._open_history_page``, events handed to
it by ``window.__post``), each with the reason in its docstring: the
tab on show ending its task and staying, or being renamed, while its
strip overflows, and a sub-agent announced again under a new id.
"""

from __future__ import annotations

import functools
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Browser, Page, expect

from kiss.tests.server.parallel_agent_harness import StandInModelServer, finish_response
from kiss.tests.webapp.test_history_failed_red_cross import (
    PAGE_MS,
    SUBAGENT_TASK,
    SubagentModel,
    _open_history_page,
    _own_task,
    await_frame,
    daemon_browser,  # noqa: F401  (module fixture used by param name)
    daemon_window,
    open_window,
    received_so_far,
    show_chats,
    start_subagents,
    start_task,
)

_CHATS = [{"tabId": tab, "chatId": f"chat-{tab}", "title": tab, "workDir": ""}
          for tab in ("t1", "t2", "t3")]
_SUBAGENTS = [f"s{n}" for n in range(1, 13)]

_LONE_CHAT = "a lone chat"
_OTHER_CHAT = "a task of another chat"

# Milliseconds a strip is watched after the page got a frame that must not move it.  The
# page draws on a frame as it handles it, so a move the frame caused shows within this.
_WATCH_MS = 500

# The measures of the strip: its scroll position, its entries in order,
# the one on show and which of them lie wholly inside the strip's box.
_STRIP_JS = """() => {
  const strip = document.getElementById('tab-list');
  const box = strip.getBoundingClientRect();
  const entries = Array.from(strip.querySelectorAll('.chat-tab'));
  const active = strip.querySelector('.chat-tab.active');
  return {
    shown: document.getElementById('tab-bar').style.display !== 'none',
    left: strip.scrollLeft,
    most: strip.scrollWidth - strip.clientWidth,
    ids: entries.map(el => el.dataset.tabId),
    active: active ? active.dataset.tabId : null,
    inView: entries
      .filter(el => {
        const r = el.getBoundingClientRect();
        return r.left >= box.left - 0.5 && r.right <= box.right + 0.5;
      })
      .map(el => el.dataset.tabId),
  };
}"""

# Where the strip must be scrolled to for entry *id* to show *visible*
# pixels of itself at the strip's *edge*, and the point in the middle of
# that piece.
_PEEK_JS = """([id, edge, visible]) => {
  const strip = document.getElementById('tab-list');
  const el = strip.querySelector('.chat-tab[data-tab-id="' + id + '"]');
  const box = strip.getBoundingClientRect();
  const r = el.getBoundingClientRect();
  const by = edge === 'right'
    ? r.left + visible - box.right
    : r.right - visible - box.left;
  return {
    left: strip.scrollLeft + Math.round(by),
    x: edge === 'right' ? box.right - visible / 2 : box.left + visible / 2,
    y: r.top + r.height / 2,
  };
}"""

_SCROLLED_TO_JS = "left => document.getElementById('tab-list').scrollLeft === left"

# The row of the strip opens in steps (main.js moveRow), from no height
# to its own, and its entries glide to their places when one comes,
# leaves or is retitled: the strip and its entries are where the mouse
# finds them once that is over.  A spinner of an entry turns for ever.
_ROW_AT_REST_JS = """() => !document.getElementById('tab-bar')
  .getAnimations({subtree: true})
  .some(moving => moving.effect.getComputedTiming().iterations !== Infinity)"""

_ENTRIES_JS = """ids => {
  const shown = Array.from(
    document.querySelectorAll('#tab-list .chat-tab'), el => el.dataset.tabId);
  return shown.length === ids.length && shown.every((id, at) => id === ids[at]);
}"""

_SHOWS_NONE_OF_JS = """known => {
  const id = window._testApi.getActiveTabId();
  return !!id && !known.includes(id);
}"""

_TITLED_JS = """([id, title]) => window._testApi.openTabs().some(
  tab => tab.id === id && tab.title === title)"""


class _HeldByTask:
    """The answers of a stand-in model whose held sub-agents the test ends one at a time.

    Every call is answered as a :class:`SubagentModel` answers it (a
    task whose text starts with ``start N sub-agents`` starts N of
    them, any other task finishes at once), except a sub-agent's own:
    ``held sub-agent 3`` gets its ``finish`` once the test has ended
    that task by name (:meth:`end`) or all of them (:meth:`end_all`),
    after a minute at the latest.
    """

    def __init__(self) -> None:
        self._others = SubagentModel()
        self._change = threading.Condition()
        self._ended: set[str] = set()
        self._all_ended = False

    def answer(self, request: dict[str, Any]) -> dict[str, Any]:
        """Answer the model call *request* with the one tool call described above."""
        task = _own_task(request).partition("\n")[0].strip()
        if not task.startswith(SUBAGENT_TASK):
            return self._others.answer(request)
        with self._change:
            self._change.wait_for(functools.partial(self._is_ended, task), 60)
        return finish_response("sub-agent done")

    def end(self, task: str) -> None:
        """Let the sub-agent whose task is *task* (``held sub-agent 3``) finish."""
        with self._change:
            self._ended.add(task)
            self._change.notify_all()

    def end_all(self) -> None:
        """Let every sub-agent finish, those not started yet included."""
        with self._change:
            self._all_ended = True
            self._change.notify_all()

    def _is_ended(self, task: str) -> bool:
        """Whether the sub-agent of *task* may finish (read under ``_change``)."""
        return self._all_ended or task in self._ended


@pytest.fixture
def held_by_task() -> Iterator[tuple[str, _HeldByTask]]:
    """A stand-in model server (:class:`_HeldByTask`) for a task that starts sub-agents.

    Yields:
        Its address, for ``daemon_window``, and the model, by which the
        test ends a sub-agent.  All of them are ended and the server is
        stopped when the test is over.
    """
    model = _HeldByTask()
    server = StandInModelServer(model.answer)
    try:
        yield server.url, model
    finally:
        model.end_all()
        server.stop()


def _post(page: Page, event: dict[str, Any]) -> None:
    """Deliver *event* to the static page as the daemon's message."""
    page.evaluate("(ev) => window.__post(ev)", event)


def _strip(page: Page) -> dict[str, Any]:
    """The strip's scroll position, entries, entry on show and entries in view."""
    measured: dict[str, Any] = page.evaluate(_STRIP_JS)
    return measured


def _active(page: Page) -> str:
    """The id of the tab on screen."""
    return str(page.evaluate("() => window._testApi.getActiveTabId()"))


def _watched(page: Page) -> dict[str, Any]:
    """The strip of *page* once it had :data:`_WATCH_MS` to move on the frame just received."""
    page.wait_for_timeout(_WATCH_MS)
    return _strip(page)


def _scroll_to(page: Page, left: float) -> float:
    """Turn the mouse wheel over the strip until it is scrolled to *left*; return where it is.

    The scroll is the browser's answer to the wheel: no daemon has a part in it.
    """
    page.wait_for_function(_ROW_AT_REST_JS, timeout=PAGE_MS)
    box = page.locator("#tab-list").bounding_box()
    assert box, "the strip is not laid out"
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.wheel(left - _strip(page)["left"], 0)
    page.wait_for_function(_SCROLLED_TO_JS, arg=left, timeout=PAGE_MS)
    return float(_strip(page)["left"])


def _press_peeking(page: Page, tab: str, edge: str) -> None:
    """Press the mouse on the piece of entry *tab* that peeks in at the strip's *edge*."""
    page.wait_for_function(_ROW_AT_REST_JS, timeout=PAGE_MS)
    point = page.evaluate(_PEEK_JS, [tab, edge, 14])
    _scroll_to(page, point["left"])
    assert tab not in _strip(page)["inView"], f"setup: {tab} is cut off by the {edge} edge"
    page.mouse.click(point["x"], point["y"])


def _open_group(page: Page) -> None:
    """On the static page: chat ``t1`` with twelve sub-agent tabs, a strip of thirteen."""
    page.evaluate("() => document.getElementById('sidebar').classList.remove('open')")
    # The drawer slides out for 200 ms across the strip's left edge, where a test presses.
    page.wait_for_function(
        "() => document.getElementById('sidebar').getAnimations().length === 0", timeout=PAGE_MS)
    _post(page, {"type": "tabs_state", "tabs": _CHATS})
    for index, tab in enumerate(_SUBAGENTS):
        _post(page, {
            "type": "openSubagentTab",
            "tab_id": tab,
            "parent_tab_id": "t1",
            "description": f"sub-agent {tab}",
            "task_id": f"task-{tab}",
            "taskIndex": index,
            "isSubagentTab": True,
        })
    strip = _strip(page)
    assert strip["shown"] and strip["active"] == "t1", strip
    assert strip["ids"] == ["t1", *_SUBAGENTS], strip
    assert strip["most"] > 300, f"setup: the strip must overflow: {strip}"


def _start_group(page: Page) -> tuple[str, list[str]]:
    """On a daemon's page: start a task with twelve sub-agents, a strip of thirteen.

    The task is typed into the chat on screen, which stays on screen.
    Its sub-agents' entries follow the chat's in the order their tabs
    opened, which is not that of their numbers.

    The strip is handed over at rest.  The daemon's progress helper
    has an entry too, the first after the chat's, and
    ``start_subagents`` returns as soon as that entry is closed: on a
    busy machine after the twelve have their titles.  The twelve then
    glide into its room for 200 ms (main.js ``glideTabs``), drawn up
    to its width to the right of where they lie, and the strip
    scrolls that much further than it does once they are there.  A
    test that read ``most`` meanwhile asked the wheel for a place
    past the strip's end.

    Returns:
        The chat's tab id and the sub-agents' tab ids, that of ``held
        sub-agent 1`` first.
    """
    root = _active(page)
    subs = start_subagents(page, 12)
    page.wait_for_function(_ROW_AT_REST_JS, timeout=PAGE_MS)
    strip = _strip(page)
    assert strip["shown"] and strip["active"] == root, strip
    assert strip["ids"][0] == root and sorted(strip["ids"][1:]) == sorted(subs), strip
    assert strip["most"] > 300, f"setup: the strip must overflow: {strip}"
    return root, subs


def _task_of(subs: list[str], tab: str) -> str:
    """The task of the sub-agent whose tab is *tab*, one of *subs* of :func:`_start_group`."""
    return f"{SUBAGENT_TASK} {subs.index(tab) + 1}"


def _lists(tab_id: str, title: str, snapshot: dict[str, Any]) -> bool:
    """Whether the daemon's *snapshot* (``tabs_state``) lists the tab *tab_id* under *title*."""
    return any(tab.get("tabId") == tab_id and tab.get("title") == title
               for tab in snapshot["tabs"])


def _close_chat_finished_notice(page: Page) -> None:
    """Close the "Chat finished" notice of *page* with its button, as a reader does.

    The page raises it on the daemon's ``task_done`` for a chat that is
    not on screen, which the daemon sends before that chat's ``status``
    with ``running: false``: the caller has seen that ``status``.  In a
    narrow window the notice lies over the strip, and it goes by itself
    after five seconds, so it is closed as soon as it shows.
    """
    notice = page.locator("#kiss-notification-container .kiss-notification").filter(
        has_text="Chat finished")
    expect(notice).to_be_visible(timeout=PAGE_MS)
    notice.locator(".kiss-notification-close").click(timeout=PAGE_MS)
    expect(notice).to_have_count(0, timeout=PAGE_MS)


def test_redraws_that_switch_nothing_leave_a_scrolled_strip_where_it_is(
    daemon_browser: Browser, held_by_task: tuple[str, _HeldByTask], tmp_path: Path,  # noqa: F811
) -> None:
    """Status events, a snapshot that renames a tab, a press on the entry on show and a
    background entry closing each redraw the strip and move it by nothing.

    The redraws are a daemon's: a window opened late has it say again
    that the chat on show runs (``status``), a task that starts and
    ends in a new chat of that window brings that chat's ``status``
    twice and the snapshots (``tabs_state``) that list and rename its
    tab, and a sub-agent that ends closes its entry (``subagentDone``).
    """
    url, model = held_by_task
    with daemon_window(
        daemon_browser, tmp_path / "home", [], model_url=url, width=480, height=900,
    ) as (page, _sent, received):
        root, subs = _start_group(page)
        most = _strip(page)["most"]
        away = _scroll_to(page, most - 40)
        assert away > 300 and root not in _strip(page)["inView"]

        seen = received_so_far(page, received)
        late, _late_sent, _late_received = open_window(daemon_browser, page.url, 480, 900)
        try:
            await_frame(page, received, "status", seen, tabId=root, running=True)
            late.click("#new-chat-btn")
            # The late window opens its new chat by itself, then tells the daemon of it.
            late.wait_for_function(_SHOWS_NONE_OF_JS, arg=[root, *subs], timeout=PAGE_MS)
            other = _active(late)
            await_frame(page, received, "tabs_state", seen,
                        where=functools.partial(_lists, other, "new chat"))
            page.wait_for_function(_TITLED_JS, arg=[other, "new chat"], timeout=PAGE_MS)
            start_task(late, _OTHER_CHAT)
            await_frame(page, received, "status", seen, tabId=other, running=True)
            await_frame(page, received, "tabs_state", seen,
                        where=functools.partial(_lists, other, _OTHER_CHAT))
            await_frame(page, received, "status", seen, tabId=other, running=False)
        finally:
            late.close()
        _close_chat_finished_notice(page)
        assert _watched(page)["left"] == away, "a status event moved the strip"

        page.wait_for_function(_TITLED_JS, arg=[other, _OTHER_CHAT], timeout=PAGE_MS)
        assert _strip(page)["left"] == away, "a rename moved the strip"

        # The last entry, off to the right of what is shown, finishes: the daemon ends its
        # tab (``subagentDone``) once the sub-agent's run, one model call, is over.
        _scroll_to(page, 60)
        ids = _strip(page)["ids"]
        seen = received_so_far(page, received)
        model.end(_task_of(subs, ids[-1]))
        await_frame(page, received, "subagentDone", seen, tab_id=ids[-1])
        page.wait_for_function(_ENTRIES_JS, arg=ids[:-1], timeout=PAGE_MS)
        strip = _watched(page)
        assert strip["ids"] == ids[:-1] and strip["active"] == root, strip
        assert strip["left"] == 60, "a background entry closing moved the strip"

        # A press on the entry on show, half of it cut off by the left edge.
        _press_peeking(page, root, "left")
        strip = _strip(page)
        assert strip["active"] == root and root not in strip["inView"], strip
        assert strip["left"] > 0, "a press on the entry on show moved the strip"


def test_a_task_end_and_a_rename_of_the_tab_on_show_move_nothing(_browser) -> None:
    """The chat on show starts a task and ends it, then is renamed, under a scrolled
    strip; a sub-agent on show ends its task and keeps its entry.

    On the static page: a daemon sends neither the end nor the rename
    while a strip overflows.  A task's ``status`` with ``running:
    false`` is sent when its run is over
    (``server/task_runner.py:2232``), after its ``run_parallel``
    returned and so after every sub-agent's tab closed; the one tab
    that can outlive it is the progress helper's, and a strip of two
    does not overflow.  A tab is titled when a task starts in it
    (``_cmd_run``, ``server/commands.py:2093``) or a chat is replayed
    into it (``server/server.py:4040``), both before its task has
    sub-agents.  A sub-agent's ``status`` with ``running: false``
    names its tab on the daemon (``api-...``), not the page's entry,
    and the ``subagentDone`` that closes the entry follows it at once
    (``agents/sorcar/sorcar_agent.py:961``).
    """
    context, page = _open_history_page(_browser)
    try:
        _open_group(page)
        away = _scroll_to(page, _strip(page)["most"] - 40)
        assert away > 300 and "t1" not in _strip(page)["inView"]

        for running in (True, False):
            _post(page, {"type": "status", "running": running, "tabId": "t1", "startTs": 1000})
        assert _strip(page)["left"] == away, "a status event moved the strip"

        renamed = [dict(_CHATS[0], title="renamed one"), *_CHATS[1:]]
        _post(page, {"type": "tabs_state", "tabs": renamed})
        assert "renamed one" in page.inner_text('#tab-list .chat-tab[data-tab-id="t1"]')
        assert _strip(page)["left"] == away, "a rename moved the strip"

        _press_peeking(page, "s6", "right")
        assert _strip(page)["active"] == "s6"
        _scroll_to(page, 0)
        _post(page, {"type": "status", "running": True, "tabId": "s6", "startTs": 2000})
        _post(page, {"type": "status", "running": False, "tabId": "s6"})
        strip = _strip(page)
        assert strip["left"] == 0 and "s6" not in strip["inView"], strip
    finally:
        context.close()


def test_a_switch_brings_the_new_entry_into_view_and_a_lone_chat_has_no_strip(
    daemon_browser: Browser, held_by_task: tuple[str, _HeldByTask], tmp_path: Path,  # noqa: F811
) -> None:
    """A press on a cut-off entry and the successor of a closed entry are scrolled into
    view; redraws after the switch stay quiet; a lone chat shows no strip.

    The redraws after the switch are a daemon's: a second window opens
    and its reader presses the same sub-agent's entry, on which the
    daemon tells every window that this sub-agent runs (``status`` for
    the entry on show).  The lone chat is one of the daemon's history,
    opened from the Chats list.
    """
    url, model = held_by_task
    lone_chat = {"chat_id": "lone", "task": _LONE_CHAT, "task_id": "ab" * 16,
                 "events": [{"type": "text", "text": "lone worked"}], "result": "done",
                 "timestamp": time.time() - 600}
    with daemon_window(
        daemon_browser, tmp_path / "home", [lone_chat], model_url=url, width=480, height=900,
    ) as (page, _sent, received):
        root, subs = _start_group(page)
        ids = _strip(page)["ids"]
        shown = ids[6]
        seen = received_so_far(page, received)
        _press_peeking(page, shown, "right")
        strip = _strip(page)
        assert strip["active"] == shown and shown in strip["inView"], strip
        # The daemon runs its progress helper for the sub-agent put on show: the helper's
        # tab opens under the entry (``new_tab``) and closes when the helper's one model
        # call is answered (``subagentDone``).
        helper = await_frame(page, received, "new_tab", seen, parent_tab_id=shown)
        await_frame(page, received, "subagentDone", seen,
                    tab_id=f"{shown}__sub_{helper['task_id']}")
        page.wait_for_function(_ENTRIES_JS, arg=ids, timeout=PAGE_MS)

        # Redraws after the switch move nothing: the entry stays out of view.
        _scroll_to(page, 0)
        late, _late_sent, late_received = open_window(daemon_browser, page.url, 480, 900)
        try:
            # The daemon announces every running sub-agent to a window that opens.
            await_frame(late, late_received, "openSubagentTab", tab_id=shown)
            seen = received_so_far(page, received)
            late.locator(f'#tab-list .chat-tab[data-tab-id="{shown}"]').click(timeout=PAGE_MS)
            await_frame(page, received, "status", seen, tabId=shown, running=True)
        finally:
            late.close()
        strip = _watched(page)
        assert strip["ids"] == ids, strip
        assert strip["left"] == 0 and shown not in strip["inView"], strip

        # The entry on show closes while the strip shows the far end: its
        # successor, out of view until then, is brought in.  The daemon ends the
        # entry's tab (``subagentDone``) once the sub-agent's run is over.
        _scroll_to(page, strip["most"])
        before = _strip(page)
        seen = received_so_far(page, received)
        model.end(_task_of(subs, shown))
        await_frame(page, received, "subagentDone", seen, tab_id=shown)
        expect(page.locator(f'#tab-list .chat-tab[data-tab-id="{shown}"]')).to_have_count(
            0, timeout=PAGE_MS)
        page.wait_for_function(_ROW_AT_REST_JS, timeout=PAGE_MS)
        after = _strip(page)
        successor = after["active"]
        assert successor not in (None, shown) and shown not in after["ids"], after
        assert successor not in before["inView"], f"setup: {successor} was in view: {before}"
        assert successor in after["inView"], f"the successor stayed out of view: {after}"

        # The page opens the row's chat in a tab of its own making; the daemon's answer
        # ends with the transcript of the lone chat's task for that tab (``task_events``).
        show_chats(page, 2)
        seen = received_so_far(page, received)
        page.locator("#history-list .sidebar-item").filter(has_text=_LONE_CHAT).click()
        page.wait_for_function(_SHOWS_NONE_OF_JS, arg=[root, *subs], timeout=PAGE_MS)
        lone = _active(page)
        assert lone not in (root, *subs)
        await_frame(page, received, "task_events", seen, tabId=lone,
                    task_id=lone_chat["task_id"])
        assert not _watched(page)["shown"], "a lone chat shows a strip"

        # A new chat is the page's own doing; the daemon then lists its tab.
        seen = received_so_far(page, received)
        page.click("#new-chat-btn")
        page.wait_for_function(_SHOWS_NONE_OF_JS, arg=[root, lone, *subs], timeout=PAGE_MS)
        fresh = _active(page)
        assert fresh not in (root, lone, *subs)
        await_frame(page, received, "tabs_state", seen,
                    where=functools.partial(_lists, fresh, "new chat"))
        assert not _watched(page)["shown"], "a new chat shows a strip"


def test_a_sub_agent_announced_again_under_a_new_id_moves_nothing(_browser) -> None:
    """The entry on show is renamed onto the new id in place: the id on show changes,
    yet nobody switched, so the strip the user scrolled away stays put.

    On the static page: a daemon announces a running sub-agent to a
    page under the id the page asked for (``server/server.py:4600``) or
    under ``<parent tab>__sub_<task>`` (``server/server.py:4937``), and
    the page gave the tab that same id when the sub-agent started
    (``subagentTabIdFor``, ``webapp/media/main.js:11396``).  A second
    window has the same tab ids, so neither it nor a reconnect brings a
    new one, and a reloaded page starts with a strip nobody scrolled.
    """
    context, page = _open_history_page(_browser)
    try:
        _open_group(page)
        _press_peeking(page, "s3", "left")
        assert _strip(page)["active"] == "s3"
        away = _scroll_to(page, _strip(page)["most"])
        assert "s3" not in _strip(page)["inView"]

        _post(page, {
            "type": "openSubagentTab",
            "tab_id": "s3-again",
            "parent_tab_id": "t1",
            "description": "sub-agent s3",
            "task_id": "task-s3",
            "taskIndex": 2,
            "isSubagentTab": True,
        })

        strip = _strip(page)
        assert strip["active"] == "s3-again" and "s3" not in strip["ids"], strip
        assert len(strip["ids"]) == 13, strip
        assert strip["left"] == away, "the rename moved the strip"
    finally:
        context.close()
