# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The CHATS panel loads the rows that fill it without a "Loading..." row.

``webapp/test/historyFill.test.js`` covers the requests the list sends as
its panel fills; JSDOM has no layout, so the heights there are stand-ins.
Here the page a real daemon serves runs in a headless Chromium: a first
page whose tasks do not fill the docked panel pulls in more rows with no
"Loading..." row in sight, a refresh asks once for every row the list
holds, the rows of a refresh that come in two pages replace the list's
when both are in, and a list the user scrolls asks for its next rows
while less than a panel's height of tasks is left under the view.  The
list also stays where the user scrolled it: a refresh, or the task on
screen starting to run, does not bring it back to that task's row while
the user is at the list.  Once the user is elsewhere it goes to the row
of the task on screen, up or down the list, also when that row only
arrives with the next refresh.

A daemon answers in some 30 ms, and what the list shows while an answer
is on its way is half of what is checked here.  So the first test's
window talks to its daemon over a line that stops at every answer
(:class:`_SlowLine`): the daemon's own frames, unchanged and in the
daemon's order, some of them later.

Every step gives the daemon ``DAEMON_S`` for the frame it is to send
and the page ``PAGE_MS`` for what it makes of the frame, of a turn of
the wheel or of a click.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, Locator, Page, WebSocketRoute, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from kiss.agents.sorcar.local_endpoint import FrameJoiner, bundle_frames
from kiss.agents.sorcar.machines import HISTORY_MAX_PAGE
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.webapp.test_history_failed_red_cross import (
    DAEMON_S,
    PAGE_MS,
    _open_remote_page,
    _sample_sessions,
    await_frame,
    daemon_browser,  # noqa: F401
    daemon_window,
    held_model,  # noqa: F401
    open_window,
    received_so_far,
    start_task,
)

# What the list shows and holds, and how many panels' heights of rows
# lie under the view.  The "Loading..." row counts when it is drawn: it
# has a box.
_STATE_JS = """() => {
  const list = document.getElementById('history-list');
  const loader = document.getElementById('history-loader');
  return {
    rows: list.querySelectorAll('.sidebar-item').length,
    top: list.querySelector('.history-chat-title')?.textContent,
    loader: !!loader && loader.getClientRects().length > 0,
    filled: list.scrollHeight > list.clientHeight,
    height: list.clientHeight,
    under: (list.scrollHeight - list.scrollTop - list.clientHeight) / list.clientHeight,
  };
}"""

# Where the list stands, and whether the chat of the task on screen has
# its header in the list's box.
_PLACE_JS = """() => {
  const list = document.getElementById('history-list');
  const box = list.getBoundingClientRect();
  const chat = list.querySelector('.history-active-chat');
  const head = chat && chat.querySelector('.history-chat-header').getBoundingClientRect();
  return {
    top: list.scrollTop,
    id: chat ? chat.dataset.chatId : null,
    chat: chat ? chat.querySelector('.history-chat-title').textContent : null,
    running: !!chat && chat.classList.contains('history-active-running'),
    inView: !!head && head.bottom > box.top && head.top < box.bottom,
    titles: Array.from(list.querySelectorAll('.history-chat-title'), t => t.textContent),
  };
}"""

# Whether the list stands 400 px down or further, where a wheel took it.
_WHEELED_JS = "() => document.getElementById('history-list').scrollTop >= 400"

# Whether the list holds more task rows than *rows*.
_MORE_ROWS_JS = "rows => document.querySelectorAll('#history-list .sidebar-item').length > rows"

# Resolves in the frame after the next one.
_NEXT_FRAME_JS = (
    "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"
)

# Whether no tab of the window runs a task.
_IDLE_JS = "() => !window._testApi.openTabs().some(tab => tab.isRunning)"

# The tasks the cron scheduler launched in the first test's history,
# newest task first: all but four of the first page, and a whole page
# further down.  The list hides them.
_CRON = (*range(4, 50), *range(100, 150))


def _seed(count: int, cron: tuple[int, ...] = ()) -> list[dict[str, Any]]:
    """Return *count* finished tasks, each in a chat of its own: "task 0" is the newest.

    Args:
        count: How many tasks.
        cron: The tasks, by number, that the cron scheduler launched.
    """
    now = time.time()
    return [
        {"chat_id": f"chat-{index}", "task": f"task {index}", "result": "done",
         "timestamp": now - 1000 - index, "cron": index in cron}
        for index in reversed(range(count))
    ]


def _decoded(message: str | bytes) -> object:
    """Return the JSON frame *message* holds, or ``None`` when it holds none."""
    try:
        return json.loads(message)
    except ValueError:
        return None


class _SlowLine:
    """The line between a window and its daemon, which stops at every ``history`` answer.

    Every frame goes on unchanged and in order, both ways.  The
    daemon's frames stop at its next ``history`` answer: the answer and
    whatever the daemon sends behind it wait in the order they came,
    until the test lets the answer through (:meth:`release`).
    The frames behind an answer wait with it because the page reads
    them in the daemon's order: task news (``tasks_updated``) starts
    the list afresh, and an answer the news came after is another
    list's than one it came before.

    The line tells the two parts of a step apart.  What the daemon
    sends has ``DAEMON_S`` to reach the line (:meth:`wait`,
    :meth:`await_news`); what the page asks on a frame the line let
    through, or on a gesture, has ``PAGE_MS`` (:meth:`await_asks`).

    A frame of more than 64 KiB comes as ``part`` frames
    (``local_endpoint.frame_parts``): the line joins them as the page
    does to tell what they carry, and they go on together.
    """

    def __init__(self) -> None:
        """Start with a line that has carried nothing."""
        self.asks: list[list[int]] = []
        """Every ``getHistory`` the page has sent: its offset and limit."""
        self.news = 0
        """How many times the daemon has sent its task news (``tasks_updated``)."""
        self._page: WebSocketRoute | None = None
        self._parts: list[str | bytes] = []
        self._joiner = FrameJoiner()
        # The frames stopped on the line, oldest first: whether they
        # carry a ``history`` answer, and the frames as the daemon sent them.
        self._waiting: list[tuple[bool, list[str | bytes]]] = []

    def route(self, socket: WebSocketRoute) -> None:
        """Carry the frames of *socket*, the page's connection, to its daemon and back."""
        daemon = socket.connect_to_server()
        self._page = socket
        socket.on_message(functools.partial(self._from_page, daemon))
        daemon.on_message(self._from_daemon)

    def _from_page(self, daemon: WebSocketRoute, message: str | bytes) -> None:
        """Note a ``getHistory`` among the page's frames and send *message* on."""
        frame = _decoded(message)
        if isinstance(frame, dict) and frame.get("type") == "getHistory":
            self.asks.append([frame["offset"], frame["limit"]])
        daemon.send(message)

    def _from_daemon(self, message: str | bytes) -> None:
        """Send the daemon's *message* on, or keep it while the line is stopped.

        A bundle goes on as the frames it carries, one by one: an answer among them stops
        the line as any other does.
        """
        for frame in bundle_frames(message):
            self._parts.append(frame)
            whole = self._joiner.feed(_decoded(frame))
            if whole is None:
                continue
            frames, self._parts = self._parts, []
            kind = whole[0].get("type") if isinstance(whole[0], dict) else None
            self.news += kind == "tasks_updated"
            if self._waiting or kind == "history":
                self._waiting.append((kind == "history", frames))
            else:
                self._pass(frames)

    def _pass(self, frames: list[str | bytes]) -> None:
        """Hand the page *frames*, the parts of one frame of the daemon."""
        assert self._page is not None
        for frame in frames:
            self._page.send(frame)

    def wait(self, page: Page, answers: int = 1) -> None:
        """Return once *answers* ``history`` answers to *page* wait on the line.

        The daemon has ``DAEMON_S`` to send them.
        """
        deadline = time.monotonic() + DAEMON_S
        while sum(answer for answer, _frames in self._waiting) < answers:
            assert time.monotonic() < deadline, f"no {answers} answers to {self.asks}"
            page.wait_for_timeout(20)

    def await_news(self, page: Page, count: int) -> None:
        """Return once the daemon has sent *page* its task news *count* times in all.

        News that finds an answer waiting on the line waits behind it and
        goes on with it; other news goes on at once.  The daemon has
        ``DAEMON_S`` to send it.
        """
        deadline = time.monotonic() + DAEMON_S
        while self.news < count:
            assert time.monotonic() < deadline, f"the daemon sent no task news number {count}"
            page.wait_for_timeout(20)

    def await_asks(self, page: Page, count: int) -> None:
        """Return once *page* has sent *count* ``getHistory`` requests in all.

        The page asks on what it has been handed, an answer or news the
        line let through, a turn of the wheel or a search: it has
        ``PAGE_MS``, whatever the daemon then takes to answer.
        """
        # The deadline is looked at before the requests: one that came after it never counts.
        deadline = time.monotonic() + PAGE_MS / 1000
        while time.monotonic() < deadline:
            if len(self.asks) >= count:
                return
            page.wait_for_timeout(20)
        raise AssertionError(f"no {count} requests: {self.asks}")

    def release(self) -> None:
        """Let the answer the line stopped at through, and the frames up to the next answer."""
        assert self._waiting, "no answer waits on the line"
        self._pass(self._waiting.pop(0)[1])
        while self._waiting and not self._waiting[0][0]:
            self._pass(self._waiting.pop(0)[1])


@contextlib.contextmanager
def _slow_page(
    browser: Browser, home: Path, seed: list[dict[str, Any]],
) -> Iterator[tuple[Page, _SlowLine]]:
    """Start a daemon that holds the tasks of *seed* and open its page over a :class:`_SlowLine`.

    The line is to carry the page's first request, so the window is
    routed before it loads; ``daemon_window`` opens one that is not.

    Yields:
        The page, loading in a window of 1200 x 700, and its line, on
        which the daemon's first ``history`` answer stops.  The page is
        closed and the daemon stopped when the block ends: the daemon
        also when opening or closing the page raises.
    """
    home.mkdir()
    keys = {name: "" for name in os.environ if name.endswith("_API_KEY")}
    daemon = start_remote_daemon(
        home, scheduler=False, seed=seed,
        env={**keys, "HOME": str(home), "KISS_SINGULARITY": "0"},
    )
    try:
        page = browser.new_page(
            ignore_https_errors=True, viewport={"width": 1200, "height": 700},
        )
        try:
            line = _SlowLine()
            page.route_web_socket("**/ws*", line.route)
            goto_retrying_network_change(page, daemon.url)
            yield page, line
        finally:
            page.close()
    finally:
        daemon.stop()


def _state(page: Page) -> dict[str, Any]:
    """Return what the list of *page* shows and holds (``_STATE_JS``)."""
    state: dict[str, Any] = page.evaluate(_STATE_JS)
    return state


def _wait_for_rows(page: Page, rows: int) -> None:
    """Return once the list of *page* holds *rows* task rows, of an answer the page has."""
    expect(page.locator("#history-list .sidebar-item")).to_have_count(rows, timeout=PAGE_MS)


def _lists(text: str, event: dict[str, Any]) -> bool:
    """Whether a row of the ``history`` answer *event* carries *text*."""
    return text in json.dumps(event["sessions"])


def _stopped_after(ts: int, event: dict[str, Any]) -> bool:
    """Whether the ``status`` *event* tells of a task that stopped after *ts*, a daemon's time."""
    return event.get("running") is False and event.get("ts", 0) > ts


def _wheel(page: Page, pixels: float) -> None:
    """Turn the wheel *pixels* down over the CHATS list of *page*, as a user who scrolls it."""
    box = page.locator("#history-list").bounding_box()
    assert box is not None
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.wheel(0, pixels)


def _header(page: Page, chat_id: str) -> Locator:
    """The header of the chat *chat_id* in the list of *page*."""
    return page.locator(
        f'#history-list .history-chat-group[data-chat-id="{chat_id}"] > .history-chat-header'
    )


def _retitle(page: Page, chat_id: str, title: str) -> None:
    """Retype the title of the chat *chat_id* through its row menu in *page*.

    A row menu closes when the list scrolls, and Playwright scrolls the
    list to reach a row under its box: the row is brought into the box
    first, and the menu opened once the page has heard of that scroll
    (a frame dispatches its ``scroll`` events before its callbacks).

    *page* is a window a test has just opened to have the daemon tell
    of a change, and not the window under test.  While its sidebar
    still settles around the list, the list can move once more and
    close the menu that was just opened (seen once in some ten runs:
    the item to press stayed hidden): the menu is then opened again,
    as a user would, three times at most.
    """
    header = _header(page, chat_id)
    rename = header.locator(":scope > .sidebar-item-actions > .history-chat-rename")
    for attempts_left in (2, 1, 0):
        header.scroll_into_view_if_needed()
        page.evaluate(_NEXT_FRAME_JS)
        header.hover()
        header.locator(":scope > .sidebar-item-more").click()
        try:
            rename.click(timeout=PAGE_MS)
            break
        except PlaywrightTimeoutError:
            if not attempts_left:
                raise
    box = header.locator(".history-chat-title-input")
    box.fill(title)
    box.press("Enter")


def test_a_docked_panel_fills_without_a_loading_row_and_refreshes_in_one_request(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """Four tasks among 46 hidden cron tasks leave the panel short: the rest comes unannounced."""
    total = HISTORY_MAX_PAGE + 60
    with _slow_page(daemon_browser, tmp_path / "home", _seed(total, _CRON)) as (page, line):
        # The daemon's first answer stops on the line, and behind it the task
        # news a daemon answers a page's `ready` with.
        line.wait(page)
        line.await_news(page, 1)
        assert line.asks == [[0, 50]]

        # The first page lands, and the news behind it: the next page is asked
        # for unannounced, then the news has the list ask once for the rows
        # asked for so far.
        line.release()
        line.await_asks(page, 3)
        assert line.asks == [[0, 50], [50, 50], [0, 100]]
        line.wait(page, 2)
        state = _state(page)
        assert (state["rows"], state["filled"], state["loader"]) == (50, False, False)
        # The page the news overtook, then the answer to the news: nothing after it.
        line.release()
        line.release()
        _wait_for_rows(page, 100)
        state = _state(page)
        assert (state["rows"], state["filled"], state["loader"]) == (100, True, False)
        assert len(line.asks) == 3

        # The list starts over with no news on its way, as the user searches and
        # then clears the box: each time a first page that leaves the panel short
        # is followed by a second that fills it, with no "Loading..." row.
        for query in ("task", ""):
            asked = len(line.asks)
            page.locator("#history-search").fill(query)
            line.await_asks(page, asked + 1)
            line.wait(page)
            line.release()
            line.await_asks(page, asked + 2)
            line.wait(page)
            state = _state(page)
            assert (state["rows"], state["filled"], state["loader"]) == (50, False, False)
            assert line.asks[asked:] == [[0, 50], [50, 50]]
            line.release()
            _wait_for_rows(page, 100)
            state = _state(page)
            assert (state["rows"], state["filled"], state["loader"]) == (100, True, False)
            assert line.asks[asked:] == [[0, 50], [50, 50]]

        # The user scrolls.  With half a panel's height of tasks left under the view,
        # well before the list's end, the next rows are asked for under a "Loading..."
        # row: a page at least.  The page asks as it hears of the scroll, before any
        # answer of the daemon's.  A page that shows no task (cron tasks only) is followed
        # by the next, and the asking stops with a panel's height of tasks under the view.
        assert state["under"] > 1
        asked = len(line.asks)
        _wheel(page, (state["under"] - 0.5) * state["height"])
        line.await_asks(page, asked + 1)
        offset, limit = line.asks[-1]
        assert (len(line.asks), offset) == (asked + 1, 100)
        page.wait_for_function(f"() => ({_STATE_JS})().under < 0.7", timeout=PAGE_MS)
        state = _state(page)
        assert (len(line.asks), offset, state["loader"]) == (asked + 1, 100, True)
        assert limit >= 50 and 0.4 < state["under"] < 0.7, state
        line.wait(page)
        line.release()
        line.await_asks(page, asked + 2)
        state = _state(page)
        offset, more = line.asks[-1]
        assert (len(line.asks), offset, state["loader"]) == (asked + 2, 100 + limit, True)
        line.wait(page)
        line.release()
        page.wait_for_function(
            "() => !document.getElementById('history-loader')", timeout=PAGE_MS,
        )
        state = _state(page)
        assert (state["rows"], state["loader"]) == (100 + limit + more, False)
        assert len(line.asks) == asked + 2 and state["under"] >= 1, state

        # The user scrolls to the end of the list: each turn of the wheel to the
        # end of the rows the list holds brings the next ones.
        while state["rows"] < total:
            asked = len(line.asks)
            _wheel(page, state["under"] * state["height"])
            line.await_asks(page, asked + 1)
            line.wait(page)
            line.release()
            page.wait_for_function(_MORE_ROWS_JS, arg=state["rows"], timeout=PAGE_MS)
            state = _state(page)

        # A chat gets another title in another window, and the daemon tells this
        # one.  It grants a page of HISTORY_MAX_PAGE rows at most: the list stays
        # as it is, full, until the rows of the second page are in too.
        asked = len(line.asks)
        wanted = sum(line.asks[-1])
        assert wanted > HISTORY_MAX_PAGE
        other, _sent, _received = open_window(daemon_browser, page.url, 1200, 700)
        try:
            news = line.news
            _retitle(other, "chat-0", "new title")
            line.await_news(page, news + 1)
        finally:
            other.close()
        line.await_asks(page, asked + 1)
        line.wait(page)
        line.release()
        line.await_asks(page, asked + 2)
        line.wait(page)
        state = _state(page)
        assert line.asks[asked:] == [
            [0, wanted], [HISTORY_MAX_PAGE, wanted - HISTORY_MAX_PAGE],
        ], line.asks
        assert (state["rows"], state["filled"], state["loader"]) == (total, True, False)
        assert state["top"] == "task 0"
        line.release()
        page.wait_for_function(f"() => ({_STATE_JS})().top === 'new title'", timeout=PAGE_MS)
        state = _state(page)
        assert (state["rows"], state["filled"], state["loader"]) == (total, True, False)
        assert len(line.asks) == asked + 2, line.asks


def test_the_list_stays_where_the_user_scrolled_it(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
    held_model: tuple[str, threading.Event],  # noqa: F811
) -> None:
    """A refresh and a run leave a list the user is scrolling alone; elsewhere, it follows."""
    with daemon_window(
        daemon_browser, tmp_path / "home", _seed(50), model_url=held_model[0],
        width=1200, height=700,
    ) as (page, _sent, received):
        _wait_for_rows(page, 50)
        assert _state(page)["filled"] is True

        # The tab on screen shows the task of a chat at the list's top, which
        # the daemon hands the page on the user's pick.
        seen = received_so_far(page, received)
        _header(page, "chat-2").locator(".history-chat-title").click()
        await_frame(page, received, "task_events", seen, chat_id="chat-2")
        page.wait_for_function(f"() => ({_PLACE_JS})().chat === 'task 2'", timeout=PAGE_MS)
        place: dict[str, Any] = page.evaluate(_PLACE_JS)
        assert (place["chat"], place["inView"], place["top"]) == ("task 2", True, 0)

        # The user wheels the list down: that chat leaves the view.
        _wheel(page, 400)
        page.wait_for_function(_WHEELED_JS, timeout=PAGE_MS)
        left: dict[str, Any] = page.evaluate(_PLACE_JS)
        assert left["inView"] is False

        other, _other_sent, other_received = open_window(daemon_browser, page.url, 1200, 700)
        try:
            # Task news: the list is asked for again and built again from
            # the answer (a chat has another title, typed in another
            # window), where the user left it.
            seen = received_so_far(page, received)
            _retitle(other, "chat-45", "renamed")
            await_frame(
                page, received, "history", seen, where=functools.partial(_lists, "renamed"),
            )
            page.wait_for_function(
                f"() => ({_PLACE_JS})().titles.includes('renamed')", timeout=PAGE_MS,
            )
            place = page.evaluate(_PLACE_JS)
            assert "renamed" in place["titles"] and "task 45" not in place["titles"]
            assert (place["top"], place["inView"]) == (left["top"], False), place

            # The task on screen starts to run, sent from the other window, which
            # shows the chat too: its chat takes the running mark, and the list
            # stays with the user.
            _header(other, "chat-2").locator(".history-chat-title").click()
            expect(other.locator(".chat-tab.active")).to_contain_text("task 2")
            seen = received_so_far(page, received)
            start_task(other, "go on")
            await_frame(page, received, "status", seen, running=True)
            page.wait_for_function(f"() => ({_PLACE_JS})().running", timeout=PAGE_MS)
            place = page.evaluate(_PLACE_JS)
            assert (place["chat"], place["running"]) == ("task 2", True)
            assert place["top"] >= left["top"] and place["inView"] is False, place

            # That task ends, and the list is still the user's.  The user turns to
            # the composer and sends the chat on screen its next task: the list
            # follows the task on screen again, here to a chat over the rows in
            # view (a chat's newest task took it to the top of the list, and the
            # daemon titles a chat of several tasks after them all).
            seen = received_so_far(page, received)
            held_model[1].set()
            await_frame(page, received, "status", seen, running=False)
            page.wait_for_function(f"() => !({_PLACE_JS})().running", timeout=PAGE_MS)
            assert page.evaluate(_PLACE_JS)["inView"] is False
            seen = received_so_far(page, received)
            other_seen = received_so_far(other, other_received)
            start_task(page, "once more")
            await_frame(page, received, "status", seen, running=True)
            page.wait_for_function(f"() => ({_PLACE_JS})().inView", timeout=PAGE_MS)
            place = page.evaluate(_PLACE_JS)
            assert place["id"] == "chat-2" and place["top"] < left["top"], place

            # That task ends too, as the other window hears.  The user scrolls the
            # list down again and turns to the composer.  The other window picks a
            # chat far down the list: the daemon closes the tab of the idle chat
            # both windows showed and hands them the picked chat's.  The list
            # follows the task on screen again, here to a chat under the rows in view.
            started = await_frame(other, other_received, "status", other_seen, running=True)
            await_frame(
                other, other_received, "status", other_seen,
                where=functools.partial(_stopped_after, started["ts"]),
            )
            other.wait_for_function(_IDLE_JS, timeout=PAGE_MS)
            _wheel(page, 400)
            page.wait_for_function(_WHEELED_JS, timeout=PAGE_MS)
            left = page.evaluate(_PLACE_JS)
            assert left["inView"] is False
            page.click("#task-input")
            seen = received_so_far(page, received)
            _header(other, "chat-40").locator(".history-chat-title").click()
            await_frame(page, received, "task_events", seen, chat_id="chat-40")
            page.wait_for_function(f"() => ({_PLACE_JS})().inView", timeout=PAGE_MS)
            place = page.evaluate(_PLACE_JS)
            assert place["chat"] == "task 40" and place["top"] > left["top"], place
        finally:
            other.close()

        # The user scrolls the list down again and starts a new chat, whose
        # first task is of a chat the list does not hold yet: its row arrives
        # with the refresh, at the top of the list, and the list goes to it.
        _wheel(page, 400)
        page.wait_for_function(_WHEELED_JS, timeout=PAGE_MS)
        page.click("#new-chat-btn")
        seen = received_so_far(page, received)
        start_task(page, "new task")
        await_frame(page, received, "history", seen, where=functools.partial(_lists, "new task"))
        page.wait_for_function(f"() => ({_PLACE_JS})().chat === 'new task'", timeout=PAGE_MS)
        page.wait_for_function(f"() => ({_PLACE_JS})().inView", timeout=PAGE_MS)
        place = page.evaluate(_PLACE_JS)
        assert (place["chat"], place["inView"], place["top"]) == ("new task", True, 0), place


# The static page.  A daemon grants a page of HISTORY_MAX_PAGE rows and cannot be told
# to grant fewer, and the list of the first test above is at its end when its refresh
# comes in two parts.  The case of a refresh that comes in two parts with a new task on
# top, and of the list's next page asked for after it, is handed to the page event by event.

# What the list of the static page shows and holds, every getHistory the page has
# posted, and how many panels' heights of rows lie under the view.  The "Loading..."
# row counts when it is drawn: it has a box.
_STATIC_STATE_JS = """() => {
  const list = document.getElementById('history-list');
  const loader = document.getElementById('history-loader');
  return {
    asks: window.__postedMessages.filter(m => m.type === 'getHistory')
      .map(m => [m.offset, m.limit]),
    generation: window.__postedMessages.filter(m => m.type === 'getHistory')
      .at(-1).generation,
    rows: list.querySelectorAll('.sidebar-item').length,
    top: list.querySelector('.sidebar-item')?.dataset.tooltip,
    loader: !!loader && loader.getClientRects().length > 0,
    filled: list.scrollHeight > list.clientHeight,
    under: (list.scrollHeight - list.scrollTop - list.clientHeight) / list.clientHeight,
  };
}"""

# Scroll the list until half a panel's height of rows is left under the view.
_SCROLL_JS = """() => {
  const list = document.getElementById('history-list');
  list.scrollTop = list.scrollHeight - 1.5 * list.clientHeight;
}"""


def _rows(first: int, count: int, cron: bool) -> list[dict[str, Any]]:
    """Return *count* finished tasks, each in a chat of its own, the newest first."""
    finished = _sample_sessions()[2]
    return [
        dict(finished, id=f"chat-{index}", task_id=index, title=f"task {index}",
             timestamp=1_700_000_000 - index, is_cron=cron)
        for index in range(first, first + count)
    ]


def _deliver(page: Page, event: dict[str, Any]) -> dict[str, Any]:
    """Hand the static *page* *event* as its daemon would and return the list's state."""
    page.evaluate("event => window.__post(event)", event)
    state: dict[str, Any] = page.evaluate(_STATIC_STATE_JS)
    return state


def test_a_refresh_in_two_parts_with_a_new_task_is_followed_by_the_next_page_on_static_page(
    _browser: Browser,
) -> None:
    """Four tasks among 46 hidden cron tasks leave the panel short: the rest comes unannounced.

    A refresh then brings a new task in two parts of 60 and 40 rows, and
    the user's scroll after it asks for the rows from offset 100 on.
    """
    first = _rows(0, 4, cron=False) + _rows(4, 46, cron=True)
    second = _rows(50, 50, cron=False)
    context, page = _open_remote_page(_browser, 1200, 700)
    try:
        state: dict[str, Any] = page.evaluate(_STATIC_STATE_JS)
        assert state["asks"] == [[0, 50]]
        page_of = {"type": "history", "generation": state["generation"]}

        state = _deliver(page, {**page_of, "sessions": first, "offset": 0, "limit": 50})
        assert (state["rows"], state["filled"], state["loader"]) == (50, False, False)
        assert state["asks"] == [[0, 50], [50, 50]]
        state = _deliver(page, {**page_of, "sessions": second, "offset": 50, "limit": 50})
        assert (state["rows"], state["filled"], state["loader"]) == (100, True, False)
        assert state["asks"] == [[0, 50], [50, 50]]

        # Task news: one request for the rows asked for so far, and nothing after its answer.
        state = _deliver(page, {"type": "tasks_updated"})
        assert state["asks"][2:] == [[0, 100]]
        state = _deliver(page, {
            "type": "history", "generation": state["generation"],
            "sessions": first + second, "offset": 0, "limit": 100,
        })
        assert (state["rows"], state["filled"], state["loader"]) == (100, True, False)
        assert len(state["asks"]) == 3

        # A new task, and a daemon that grants 60 rows a page: the list stays as it is,
        # full, until the rows of the second page are in too.
        now = [dict(first[0], id="chat-new", task_id=1000, title="new task")] + first + second
        state = _deliver(page, {"type": "tasks_updated"})
        page_of = {"type": "history", "generation": state["generation"]}
        state = _deliver(page, {**page_of, "sessions": now[:60], "offset": 0, "limit": 60})
        assert state["asks"][3:] == [[0, 100], [60, 40]]
        assert (state["rows"], state["filled"], state["loader"]) == (100, True, False)
        assert state["top"] == "task 0"
        state = _deliver(page, {**page_of, "sessions": now[60:100], "offset": 60, "limit": 40})
        assert (state["rows"], state["filled"], state["loader"]) == (100, True, False)
        assert state["top"] == "new task"
        assert len(state["asks"]) == 5

        # The user scrolls.  With half a panel's height of tasks left under the view,
        # well before the list's end, the next rows are asked for under a "Loading..."
        # row: a page at least.  A page that shows no task (cron tasks only) is followed
        # by the next, and the asking stops with a panel's height of tasks under the view.
        assert state["under"] > 1
        page.evaluate(_SCROLL_JS)
        # The page heard of the scroll: it asked for its sixth page.
        page.wait_for_function(
            "() => window.__postedMessages.filter(m => m.type === 'getHistory').length >= 6",
            timeout=PAGE_MS,
        )
        state = page.evaluate(_STATIC_STATE_JS)
        offset, limit = state["asks"][-1]
        assert (len(state["asks"]), offset, state["loader"]) == (6, 100, True)
        assert limit >= 50 and 0.4 < state["under"] < 0.7, state
        page_of = {"type": "history", "generation": state["generation"]}
        state = _deliver(page, {
            **page_of, "sessions": _rows(100, limit, cron=True), "offset": 100, "limit": limit,
        })
        offset, more = state["asks"][-1]
        assert (len(state["asks"]), offset, state["loader"]) == (7, 100 + limit, True)
        state = _deliver(page, {
            **page_of, "sessions": _rows(offset, more, cron=False), "offset": offset,
            "limit": more,
        })
        assert (state["rows"], state["loader"]) == (100 + limit + more, False)
        assert len(state["asks"]) == 7 and state["under"] >= 1, state
    finally:
        context.close()
