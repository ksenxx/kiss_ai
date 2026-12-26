# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: the chat tab strip marks task state with a spinner,
a green tick or a red cross (never a coloured circle).

The tests run on the page a real daemon serves, in headless Chromium:
the daemon runs in a process of its own, a task is typed into the
page's composer and runs on a local stand-in model server, and every
event the page gets is one the daemon sent (``status`` / ``result`` /
``task_done`` for a task, ``openSubagentTab`` / ``subagentDone`` for a
sub-agent).  For each state the test
asserts the tab strip's icon element and its *computed* style, so a
regression in the class wiring (``main.js``) or in the shared
``.status-spinner`` / ``.status-tick`` / ``.status-cross`` rules
(``main.css``) both fail here:

* running root tab   -> ``.chat-tab-spinner.status-spinner``: a 12x12
  ring rotated by ``status-spin``, an arc of the brand gradient that
  fades out behind its head (the same ring as the composer's
  ``#wait-spinner``);
* succeeded root tab -> ``.chat-tab-ok.status-tick``: SVG-masked box
  filled ``--green``;
* failed root tab    -> ``.chat-tab-fail.status-cross``: SVG-masked box
  filled ``--red``;
* sub-agent tab      -> ``.subagent-indicator.status-spinner`` (an arc
  of purple alone, the sub-agent tab's colour): a sub-agent has a tab
  only while it runs, and its ``subagentDone`` closes the tab.

There is no row of chat tabs any more: the group strip ``#tab-list``
lists the chat on screen plus its sub-agent tabs and is displayed only
when it has more than one entry.  A lone chat's entry is rendered but
hidden.  The root-tab tests get the strip on screen as a reader does:
for every running task a page shows, the daemon starts a progress
helper (``kiss.server.task_update``), a sub-agent of the task with a
tab of its own, and a task that ends while its helper still works
leaves the strip on screen with the chat's verdict on it.  The
stand-in model of these tests (:class:`_HeldRuns`) keeps the helper at
work until the test is over.

A daemon sends some frames back to back: a task's ``result``, then its
``task_done`` and the ``status`` that ends the run; a sub-agent's
``openSubagentTab``, then its tab's ``status``.  The tests read the
strip between the two: the window's connection goes through a
:class:`_Line`, which hands every frame of the daemon on unchanged and
in order, and on which a test can make the frames behind a given one
wait.

Two tests run on a static copy of the page instead (the harness of
``test_history_failed_red_cross.py``: ``main.js`` and ``main.css``
without a daemon, the test hands the page each event): they hold what
the page does with a ``task_done`` that names no verdict.  A daemon of
this version copies the ``success`` of a task's ``result`` onto its
``task_done`` (``TaskRunner`` reads both from the text the agent
returned), so its page never gets a failed ``result`` followed by a
``task_done`` without one.  A daemon from before ``task_done`` carried
``success`` sends exactly that, and so does a remote machine that runs
one: its frames reach the page as they are
(``kiss.server.remote_tabs``).  The verdict of the ``result`` has to
stay on the tab then.
"""

from __future__ import annotations

import contextlib
import functools
import json
import re
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Browser, Page, WebSocketRoute, expect

from kiss.agents.sorcar.local_endpoint import bundle_frames
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.server.parallel_agent_harness import (
    StandInModelServer,
    finish_response,
    tool_call_response,
)
from kiss.tests.webapp.test_history_failed_red_cross import (
    DAEMON_S,
    PAGE_MS,
    SUBAGENT_TASK,
    _open_history_page,
    _own_task,
    daemon_browser,  # noqa: F401  (module fixture used by param name)
    daemon_page,
    open_window,
    start_task,
    subagent_model,  # noqa: F401  (fixture used by param name)
)

# The colours as the page a daemon serves computes them in this
# Chromium.  A chat's ring is painted with main.css's own brand hues,
# violet, blue and cyan: the page follows the browser's light colour
# scheme (main.js sets body.light-theme), so they are the light theme's
# (--brand-a/b/c-light: #7c3aed, #1f6fe5, #0891b2).  The rest are its
# theme's --purple and its --green and --red, which the light palette
# draws with a fifth of the ink for contrast (main.css .light-theme:
# color-mix(in srgb, var(--fg) 20%, <hue>), computed in the mix's own
# notation): #2d8a4e and #e5484d with the ink #0b0f14.
_BRAND = ["rgb(124, 58, 237)", "rgb(31, 111, 229)", "rgb(8, 145, 178)"]
_GREEN = "color(srgb 0.149804 0.444706 0.260392)"
_RED = "color(srgb 0.727059 0.237647 0.257255)"
_PURPLE = "rgb(142, 107, 217)"

# The green and the red of the static page: its :root defines
# --theme-charts-green: #6a9955 and --theme-charts-red: #f44747, which
# main.css aliases as --green and --red.  Its brand hues are main.css's
# own, the light theme's as well.
_STATIC_GREEN = "rgb(106, 153, 85)"
_STATIC_RED = "rgb(244, 71, 71)"

_ICON_PROBE = """
(tabId) => {
  const tab = document.querySelector(
    '#tab-list .chat-tab[data-tab-id=' + JSON.stringify(tabId) + ']');
  if (!tab) return {error: 'no tab ' + tabId};
  const icon = tab.querySelector(
    '.chat-tab-spinner, .chat-tab-status, .subagent-indicator');
  if (!icon) return {icon: null};
  const cs = getComputedStyle(icon);
  return {
    icon: icon.className,
    text: icon.textContent,
    width: cs.width,
    height: cs.height,
    borderRadius: cs.borderRadius,
    ringPaint: cs.backgroundImage,
    backgroundColor: cs.backgroundColor,
    maskImage: cs.maskImage || cs.webkitMaskImage,
    animationName: cs.animationName,
    animationIterationCount: cs.animationIterationCount,
    visible: icon.offsetWidth > 0 && icon.offsetHeight > 0,
  };
}
"""

# Whether the strip is displayed with the entry *tabId* in it and that
# entry's icon has the class *marker*.
_SHOWS_ICON_JS = """([tabId, marker]) => {
  const tab = document.querySelector(
    '#tab-list .chat-tab[data-tab-id=' + JSON.stringify(tabId) + ']');
  return getComputedStyle(document.getElementById('tab-bar')).display !== 'none'
    && !!tab && !!tab.querySelector('.' + marker);
}"""

# Whether the page lists a chat tab other than *rootId* whose task runs.
_RUNS_ANOTHER_CHAT_JS = """rootId => window._testApi.openTabs().some(
  tab => !tab.isSubagentTab && tab.id !== rootId && tab.isRunning)"""

_SHOWS_ANOTHER_CHAT_JS = "rootId => window._testApi.getActiveTabId() !== rootId"

# Whether the strip has an entry for the tab *tabId*.
_HAS_TAB_JS = """tabId => !!document.querySelector(
  '#tab-list .chat-tab[data-tab-id=' + JSON.stringify(tabId) + ']')"""

_NO_TAB_JS = """tabId => !document.querySelector(
  '#tab-list .chat-tab[data-tab-id=' + JSON.stringify(tabId) + ']')"""


class _HeldRuns:
    """The answers of a stand-in model on which a task ends as its text says, when the test says.

    * The call of a task whose text starts with ``end well`` is
      answered with ``finish`` and ``success: true`` once
      :attr:`end_well` is set; that of one starting with ``end badly``
      with ``finish`` and ``success: false`` (the daemon then sends the
      task's ``result`` with ``success: false``) once :attr:`end_badly`
      is set.
    * Every other call is answered with ``finish`` once :attr:`rest` is
      set: the call of any other task, which runs until then, and the
      call of the progress helper that a daemon starts by itself for
      every running task a page shows.  The helper is a sub-agent of
      the task: its tab stands on the strip, beside the chat's, until
      its call is answered, also after the task itself has ended.

    Each call waits a minute at most.
    """

    def __init__(self) -> None:
        self.end_well = threading.Event()
        self.end_badly = threading.Event()
        self.rest = threading.Event()

    def answer(self, request: dict[str, Any]) -> dict[str, Any]:
        """Answer the model call *request* with the one tool call described above."""
        task = _own_task(request)
        if task.startswith("end well"):
            self.end_well.wait(60)
            return finish_response("done")
        if task.startswith("end badly"):
            self.end_badly.wait(60)
            return tool_call_response("finish", {"success": "false", "summary_in_html": "it broke"})
        self.rest.wait(60)
        return finish_response("done")

    def release(self) -> None:
        """Let every call that waits, and every later one, be answered at once."""
        for event in (self.end_well, self.end_badly, self.rest):
            event.set()


@pytest.fixture
def held_runs() -> Iterator[tuple[str, _HeldRuns]]:
    """A stand-in model server (:class:`_HeldRuns`) for tasks that end when the test says.

    Yields:
        Its address, for :func:`daemon_page`, and the model, whose
        events let the tasks end.  Teardown releases every call and
        stops the server.
    """
    model = _HeldRuns()
    server = StandInModelServer(model.answer)
    try:
        yield server.url, model
    finally:
        model.release()
        server.stop()


class _Line:
    """The line between a window and its daemon, on which a test can stop the daemon's frames.

    Every frame goes on unchanged and in order, both ways; the frames
    a daemon sends as one, a bundle of those that queued for the page
    behind a send (``bundle_frame``), go on each as a message of its
    own, as they come when nothing queued.  Once the daemon's frame
    that the test waits for (:meth:`stop_behind`) has gone on to the
    page, the frames the daemon sends behind it wait in the order they
    came until the test lets the line flow again (:meth:`flow`): the
    page is then in the state between two frames that a daemon sends
    back to back.
    """

    def __init__(self) -> None:
        """Start with a line that flows and has carried nothing."""
        self.passed: list[dict[str, Any]] = []
        """The daemon's JSON frames handed on to the page, in order."""
        self.stopped_behind: dict[str, Any] | None = None
        """The frame the line has stopped behind; ``None`` while the line flows."""
        self._page: WebSocketRoute | None = None
        self._stops_at: Callable[[dict[str, Any]], bool] | None = None
        self._waiting: list[str | bytes] = []

    def route(self, socket: WebSocketRoute) -> None:
        """Carry the frames of *socket*, the page's connection, to its daemon and back."""
        daemon = socket.connect_to_server()
        self._page = socket
        socket.on_message(daemon.send)
        daemon.on_message(self._from_daemon)

    def stop_behind(self, matches: Callable[[dict[str, Any]], bool]) -> None:
        """Stop the daemon's frames behind its next frame for which *matches* is true."""
        self._stops_at = matches

    def flow(self) -> None:
        """Let every frame that waits through, in order, and stop the line no more."""
        self._stops_at = None
        # A frame that comes while these go on waits behind them: the line is stopped still.
        while self._waiting:
            self._pass(self._waiting.pop(0))
        self.stopped_behind = None

    def _from_daemon(self, message: str | bytes) -> None:
        """Send each frame of the daemon's *message* on, or keep it while the line is stopped."""
        for frame in bundle_frames(message):
            if self.stopped_behind is None:
                self._pass(frame)
            else:
                self._waiting.append(frame)

    def _pass(self, message: str | bytes) -> None:
        """Hand the page *message*, and stop the line behind it when the test waits for it.

        The line is stopped before the frame goes on: the next frame of
        the daemon may come while this one is on its way to the page.
        """
        try:
            frame = json.loads(message)
        except ValueError:
            frame = None
        if isinstance(frame, dict):
            self.passed.append(frame)
            if self._stops_at is not None and self._stops_at(frame):
                self._stops_at = None
                self.stopped_behind = frame
        assert self._page is not None
        self._page.send(message)


def _passed_frame(
    page: Page, line: _Line, matches: Callable[[dict[str, Any]], bool], after: int = 0,
) -> dict[str, Any]:
    """Return the first frame for which *matches* is true once *line* has handed it to *page*.

    The first *after* frames of the line are not looked at: they are
    the frames of earlier steps (``len(line.passed)`` before the step
    that brings the frame).  The frame is one the daemon is to send:
    the daemon has :data:`DAEMON_S` for it.
    """
    deadline = time.monotonic() + DAEMON_S
    while True:
        found = next(filter(matches, line.passed[after:]), None)
        if found is not None:
            # The page has read it: frames and this round trip reach the page in order.
            page.evaluate("0")
            return found
        assert time.monotonic() < deadline, f"no such frame among {line.passed[after:]}"
        page.wait_for_timeout(20)


def _frame_stopped_behind(page: Page, line: _Line) -> dict[str, Any]:
    """Return the frame *line* stopped behind, once it has stopped and *page* has read it.

    The frame is one the daemon is to send: the daemon has :data:`DAEMON_S` for it.
    """
    deadline = time.monotonic() + DAEMON_S
    while line.stopped_behind is None:
        assert time.monotonic() < deadline, f"the line did not stop: {line.passed}"
        page.wait_for_timeout(20)
    # The page has read it: frames and this round trip reach the page in order.
    page.evaluate("0")
    return line.stopped_behind


def _is_focus_request(frame: dict[str, Any]) -> bool:
    """Whether *frame* is the daemon's ``focusInput``, its answer to a page's ``ready``."""
    return frame.get("type") == "focusInput"


def _names_models(frame: dict[str, Any]) -> bool:
    """Whether *frame* is the daemon's ``models``, which names the model its tasks run on."""
    return frame.get("type") == "models"


def _announces_held_subagent(frame: dict[str, Any]) -> bool:
    """Whether *frame* is the ``openSubagentTab`` of a sub-agent that runs until released."""
    return (
        frame.get("type") == "openSubagentTab"
        and str(frame.get("description")).startswith(SUBAGENT_TASK)
    )


def _is_status_of(tab_id: str, frame: dict[str, Any]) -> bool:
    """Whether *frame* is a ``status`` for the tab *tab_id*."""
    return frame.get("type") == "status" and frame.get("tabId") == tab_id


def _starts_run_of(tab_id: str, frame: dict[str, Any]) -> bool:
    """Whether *frame* is the ``status`` with which a run of the tab *tab_id* starts.

    A daemon sends two for a task a page submits: one at once, and one
    with the run's start (``startTs``) behind the ``clear`` that empties
    the tab for the task.  This is the second.
    """
    return _is_status_of(tab_id, frame) and frame.get("running") is True and "startTs" in frame


def _ends_run_of(tab_id: str, frame: dict[str, Any]) -> bool:
    """Whether *frame* is the ``status`` that says the tab *tab_id* runs no task."""
    return _is_status_of(tab_id, frame) and frame.get("running") is False


def _announces_subagent_of(tab_id: str, frame: dict[str, Any]) -> bool:
    """Whether *frame* is the ``openSubagentTab`` of a sub-agent of the chat *tab_id*."""
    return frame.get("type") == "openSubagentTab" and frame.get("parent_tab_id") == tab_id


def _ends_subagent(sub_id: str, frame: dict[str, Any]) -> bool:
    """Whether *frame* is the ``subagentDone`` of the sub-agent tab *sub_id*."""
    return frame.get("type") == "subagentDone" and frame.get("tab_id") == sub_id


def _is_result_of(tab_id: str, frame: dict[str, Any]) -> bool:
    """Whether *frame* is the ``result`` of a task of the tab *tab_id*."""
    return frame.get("type") == "result" and frame.get("tabId") == tab_id


@contextlib.contextmanager
def _lined_window(browser: Browser, first: Page) -> Iterator[tuple[Page, _Line]]:
    """Open one more window of the daemon of *first*, its connection carried by a :class:`_Line`.

    The line has to stand before the page opens its socket, so the
    window is not one of :func:`open_window`.  It is handed over
    settled as that one's are: the daemon has answered the page's
    ``ready`` (``focusInput``), the page's focus timers have run (300
    ms on its clock), the daemon has named its models (``models``) and
    the page shows the one its tasks run on, as *first* does.

    Yields:
        The page, 480 x 900, and its line.  The page is closed when
        the block ends.
    """
    line = _Line()
    page = browser.new_page(ignore_https_errors=True, viewport={"width": 480, "height": 900})
    try:
        page.route_web_socket("**/ws*", line.route)
        goto_retrying_network_change(page, first.url)
        _passed_frame(page, line, _is_focus_request)
        page.evaluate("() => new Promise(resolve => setTimeout(resolve, 300))")
        _passed_frame(page, line, _names_models)
        expect(page.locator("#model-name")).to_have_text(
            first.locator("#model-name").inner_text(), timeout=PAGE_MS,
        )
        yield page, line
    finally:
        page.close()


def _icon(page: Page, tab_id: str) -> dict:
    """The status icon of the strip's entry *tab_id*: its classes and computed style."""
    return dict(page.evaluate(_ICON_PROBE, tab_id))


def _root_tab_id(page: Page) -> str:
    """The id of the tab on screen."""
    return str(page.evaluate("() => window._testApi.getActiveTabId()"))


def _wait_for_icon(page: Page, tab_id: str, marker: str) -> None:
    """Return once the strip is displayed and its entry *tab_id* has an icon of class *marker*.

    For a caller that has waited for the daemon's frame that brings the
    icon (:func:`_passed_frame`): the page has :data:`PAGE_MS` to draw it.
    """
    page.wait_for_function(_SHOWS_ICON_JS, arg=[tab_id, marker], timeout=PAGE_MS)


def _run_task(
    page: Page, line: _Line, tab_id: str, text: str, answer: threading.Event
) -> dict[str, Any]:
    """Run the task *text* in the chat *tab_id* of *page* up to its result, still marked running.

    The task is typed into the composer.  Once the daemon has started
    the run (its ``status`` with the run's start) and announced a
    helper of the chat (``openSubagentTab``), whose tab stands beside
    the chat's (the strip is displayed), the model answers (*answer*)
    and *line* stops behind the task's ``result``: the page shows the
    result's panel, while the task's ``task_done`` and the ``status``
    that ends the run wait on the line.

    The panel is looked for in the task's own transcript (the children
    of ``#output``), which the run's start emptied.  The page brings an
    earlier task of the chat back above it, in an ``.adjacent-task``
    with that task's result panel, whenever it has loaded it: before
    the new result or after it.

    Returns:
        The ``result`` frame the daemon sent.
    """
    seen = len(line.passed)
    start_task(page, text)
    _passed_frame(page, line, functools.partial(_starts_run_of, tab_id), seen)
    # The helper of an earlier task of the chat is still at work: its tab keeps the strip up.
    _passed_frame(page, line, functools.partial(_announces_subagent_of, tab_id))
    _wait_for_icon(page, tab_id, "chat-tab-spinner")
    results = page.locator("#output > .rc")
    expect(results).to_have_count(0, timeout=PAGE_MS)
    line.stop_behind(functools.partial(_is_result_of, tab_id))
    answer.set()
    result = _frame_stopped_behind(page, line)
    expect(results).to_have_count(1, timeout=PAGE_MS)
    return result


def _finish_task(page: Page, line: _Line, tab_id: str) -> None:
    """Let the ``task_done`` and the ``status`` behind the task's result reach *page*.

    The daemon sends ``task_done`` first: the ``status`` that says the
    tab runs no task is the last frame of the run's end.
    """
    seen = len(line.passed)
    line.flow()
    _passed_frame(page, line, functools.partial(_ends_run_of, tab_id), seen)
    _wait_for_icon(page, tab_id, "chat-tab-status")


def _start_in_another_chat(browser: Browser, page: Page, line: _Line, text: str) -> None:
    """Start the task *text* in a new chat, from one more window of the daemon of *page*.

    A window opens on the chat the daemon's other windows show, so
    this one first opens a chat of its own ("New chat").  A daemon
    sends every window the frames of every tab: *page* gets, over
    *line*, the registry's snapshot with the new chat's tab
    (``tabs_state``) and the ``status`` frames of that tab's run, and
    redraws its strip for each.  Returns once *page* lists the new chat
    as running.
    """
    root_id = _root_tab_id(page)
    other, _sent, _received = open_window(browser, page.url, 480, 900)
    try:
        other.click("#new-chat-btn")
        other.wait_for_function(_SHOWS_ANOTHER_CHAT_JS, arg=root_id, timeout=PAGE_MS)
        seen = len(line.passed)
        start_task(other, text)
        _passed_frame(page, line, functools.partial(_starts_run_of, _root_tab_id(other)), seen)
        page.wait_for_function(_RUNS_ANOTHER_CHAT_JS, arg=root_id, timeout=PAGE_MS)
    finally:
        other.close()


def _post(page: Page, event: dict[str, Any]) -> None:
    """Hand the static page *event*, as a frame of its daemon."""
    page.evaluate("(ev) => window.__post(ev)", event)


def _show_strip(page: Page, root_id: str) -> None:
    """Attach a sub-agent to *root_id* so the group strip (the chat's
    header) is displayed; the chat stays the active tab."""
    _post(page, {"type": "openSubagentTab", "tab_id": root_id + "__sub_child",
                 "parent_tab_id": root_id, "description": "child",
                 "task_id": "task-child", "isSubagentTab": True})
    assert _root_tab_id(page) == root_id
    assert page.evaluate(
        "() => getComputedStyle(document.getElementById('tab-bar')).display"
    ) != "none", "the strip must be displayed once the chat has a sub-agent"


def _post_task(page: Page, tab_id: str, task_id: str, success: bool) -> None:
    """Replay one task's daemon broadcast into *tab_id* up to the
    result, leaving the task still marked running."""
    _post(page, {"type": "setTaskText", "text": "do the thing", "tabId": tab_id})
    _post(page, {"type": "clear", "chat_id": "chat-" + tab_id, "tabId": tab_id})
    _post(page, {"type": "status", "running": True, "tabId": tab_id,
                 "startTs": 1700000000000, "taskId": task_id})
    _post(page, {"type": "text_delta", "text": "working", "tabId": tab_id,
                 "taskId": task_id})
    _post(page, {"type": "text_end", "tabId": tab_id, "taskId": task_id})
    _post(page, {"type": "result", "text": "done" if success else "it broke",
                 "summary": "<p>done</p>" if success else "<p>it broke</p>",
                 "success": success, "is_continue": False, "total_tokens": 10,
                 "cost": "$0.0001", "step_count": 1, "tabId": tab_id,
                 "taskId": task_id})


def _post_end_without_verdict(page: Page, tab_id: str, task_id: str) -> None:
    """End the task of *tab_id*: a ``task_done`` that has no ``success``, then its ``status``."""
    _post(page, {"type": "task_done", "tabId": tab_id,
                 "startTs": 1700000000000, "endTs": 1700000001000})
    _post(page, {"type": "status", "running": False, "tabId": tab_id,
                 "taskId": task_id})


def _assert_spinner(icon: dict, colours: list[str], marker: str) -> None:
    """The icon is the shared ring: the outer 2px of a disc (a radial
    mask cuts the rest away), painted with one arc that starts clear
    and runs through *colours* to its head, and turning."""
    assert marker in icon["icon"].split() and "status-spinner" in icon["icon"].split(), icon
    assert icon["text"] == "", f"the spinner is drawn by CSS, not a glyph: {icon}"
    assert icon["visible"], icon
    assert icon["width"] == "12px" and icon["height"] == "12px", icon
    assert icon["borderRadius"] in ("5px", "50%"), f"not a ring: {icon}"
    assert icon["maskImage"].startswith("radial-gradient("), icon
    assert "calc(100% - 2px)" in icon["maskImage"], f"the ring is 2px thick: {icon}"
    assert icon["ringPaint"].startswith("conic-gradient("), icon
    assert re.findall(r"rgba?\([^)]*\)", icon["ringPaint"]) == [
        "rgba(0, 0, 0, 0)", *colours,
    ], icon
    assert icon["animationName"] == "status-spin", icon
    assert icon["animationIterationCount"] == "infinite", icon
    assert "svg" not in icon["maskImage"], f"a spinner is no masked picture: {icon}"


def _assert_mask_icon(icon: dict, shape: str, colour: str, marker: str) -> None:
    classes = icon["icon"].split()
    assert marker in classes and shape in classes, icon
    assert "status-spinner" not in classes, icon
    assert icon["text"] == "", f"the {shape} is drawn by CSS, not a glyph: {icon}"
    assert icon["visible"], icon
    assert icon["width"] == "12px" and icon["height"] == "12px", icon
    assert "svg" in (icon["maskImage"] or ""), f"{shape} must be SVG-masked: {icon}"
    assert icon["backgroundColor"] == colour, icon
    assert icon["animationName"] == "none", f"a {shape} must not animate: {icon}"


def test_root_tab_spinner_then_green_tick(
    daemon_browser: Browser, held_runs: tuple[str, _HeldRuns], tmp_path: Path,  # noqa: F811
) -> None:
    """A running task shows the brand's spinner; once it succeeds the tab
    shows the green tick, and the tick stays put across a re-render."""
    url, model = held_runs
    with (
        daemon_page(
            daemon_browser, tmp_path / "home", [], model_url=url, width=480, height=900,
        ) as (first, _sent),
        _lined_window(daemon_browser, first) as (page, line),
    ):
        tab_id = _root_tab_id(page)
        assert _icon(page, tab_id)["icon"] is None, "no icon before any task"

        assert _run_task(page, line, tab_id, "end well", model.end_well)["success"] is True
        _assert_spinner(_icon(page, tab_id), _BRAND, "chat-tab-spinner")

        _finish_task(page, line, tab_id)
        tick = _icon(page, tab_id)
        _assert_mask_icon(tick, "status-tick", _GREEN, "chat-tab-ok")
        assert "chat-tab-status" in tick["icon"].split(), tick
        assert "chat-tab-fail" not in tick["icon"].split(), tick

        # A later, unrelated re-render must not lose the verdict.
        _start_in_another_chat(daemon_browser, page, line, "a task of another chat")
        assert _root_tab_id(page) == tab_id
        _assert_mask_icon(_icon(page, tab_id), "status-tick", _GREEN, "chat-tab-ok")


def test_root_tab_green_tick_after_a_task_done_without_a_verdict(_browser: Browser) -> None:
    """A running task shows the brand's spinner; once it succeeds the tab
    shows the green tick, and the tick stays put across a re-render.

    On the static page: the task ends with a ``task_done`` that names
    no verdict, which no daemon of this version sends behind a
    ``result`` (see the module's docstring).
    """
    context, page = _open_history_page(_browser)
    try:
        tab_id = _root_tab_id(page)
        _show_strip(page, tab_id)
        assert _icon(page, tab_id)["icon"] is None, "no icon before any task"

        _post_task(page, tab_id, "task-ok", success=True)
        _assert_spinner(_icon(page, tab_id), _BRAND, "chat-tab-spinner")

        _post_end_without_verdict(page, tab_id, "task-ok")
        tick = _icon(page, tab_id)
        _assert_mask_icon(tick, "status-tick", _STATIC_GREEN, "chat-tab-ok")
        assert "chat-tab-status" in tick["icon"].split(), tick
        assert "chat-tab-fail" not in tick["icon"].split(), tick

        # A later, unrelated re-render must not lose the verdict.
        _post(page, {"type": "status", "running": False, "tabId": tab_id})
        _assert_mask_icon(_icon(page, tab_id), "status-tick", _STATIC_GREEN, "chat-tab-ok")
    finally:
        context.close()


def test_root_tab_red_cross_survives_a_task_done_without_a_verdict(_browser: Browser) -> None:
    """A task whose result is ``success:false`` leaves a red cross on
    the tab; the next successful run replaces it with the green tick.

    On the static page: each task ends with a ``task_done`` that names
    no verdict, which no daemon of this version sends behind a
    ``result`` (see the module's docstring).  The ``result`` alone says
    that the first task failed, and the cross has to outlive the
    ``task_done``.
    """
    context, page = _open_history_page(_browser)
    try:
        tab_id = _root_tab_id(page)
        _show_strip(page, tab_id)
        _post_task(page, tab_id, "task-fail", success=False)
        _assert_spinner(_icon(page, tab_id), _BRAND, "chat-tab-spinner")
        _post_end_without_verdict(page, tab_id, "task-fail")
        cross = _icon(page, tab_id)
        _assert_mask_icon(cross, "status-cross", _STATIC_RED, "chat-tab-fail")
        assert "chat-tab-ok" not in cross["icon"].split(), cross

        _post_task(page, tab_id, "task-retry", success=True)
        _assert_spinner(_icon(page, tab_id), _BRAND, "chat-tab-spinner")
        _post_end_without_verdict(page, tab_id, "task-retry")
        _assert_mask_icon(_icon(page, tab_id), "status-tick", _STATIC_GREEN, "chat-tab-ok")
    finally:
        context.close()


def test_root_tab_failed_task_shows_red_cross(
    daemon_browser: Browser, held_runs: tuple[str, _HeldRuns], tmp_path: Path,  # noqa: F811
) -> None:
    """A task whose result is ``success:false`` leaves a red cross on
    the tab; the next successful run replaces it with the green tick."""
    url, model = held_runs
    with (
        daemon_page(
            daemon_browser, tmp_path / "home", [], model_url=url, width=480, height=900,
        ) as (first, _sent),
        _lined_window(daemon_browser, first) as (page, line),
    ):
        tab_id = _root_tab_id(page)
        assert _run_task(page, line, tab_id, "end badly", model.end_badly)["success"] is False
        _assert_spinner(_icon(page, tab_id), _BRAND, "chat-tab-spinner")
        _finish_task(page, line, tab_id)
        cross = _icon(page, tab_id)
        _assert_mask_icon(cross, "status-cross", _RED, "chat-tab-fail")
        assert "chat-tab-ok" not in cross["icon"].split(), cross

        assert _run_task(page, line, tab_id, "end well", model.end_well)["success"] is True
        _assert_spinner(_icon(page, tab_id), _BRAND, "chat-tab-spinner")
        _finish_task(page, line, tab_id)
        _assert_mask_icon(_icon(page, tab_id), "status-tick", _GREEN, "chat-tab-ok")


def test_subagent_tab_spins_in_purple(
    daemon_browser: Browser, subagent_model: tuple[str, threading.Event],  # noqa: F811
    tmp_path: Path,
) -> None:
    """A sub-agent tab spins in purple from its announcement on, and its
    ``subagentDone`` takes the tab off the strip.

    The line stops behind the sub-agent's ``openSubagentTab`` for the
    first look: its tab's ``status`` has not reached the page yet.
    The first window has left the daemon by then: one that stays asks
    for the sub-agent's replay too, and the ``status`` the daemon sends
    every window for that request can come before this page's own
    announcement.
    """
    url, release = subagent_model
    with (
        daemon_page(
            daemon_browser, tmp_path / "home", [], model_url=url, width=480, height=900,
        ) as (first, _sent),
        _lined_window(daemon_browser, first) as (page, line),
    ):
        first.goto("about:blank")
        line.stop_behind(_announces_held_subagent)
        start_task(page, "start 1 sub-agents")
        sub_id = str(_frame_stopped_behind(page, line)["tab_id"])
        is_status = functools.partial(_is_status_of, sub_id)
        assert not any(map(is_status, line.passed)), "the tab's status came first"
        page.wait_for_function(_HAS_TAB_JS, arg=sub_id, timeout=PAGE_MS)
        _assert_spinner(_icon(page, sub_id), [_PURPLE], "subagent-indicator")
        line.flow()
        assert _passed_frame(page, line, is_status)["running"] is True
        _assert_spinner(_icon(page, sub_id), [_PURPLE], "subagent-indicator")

        release.set()
        _passed_frame(page, line, functools.partial(_ends_subagent, sub_id))
        page.wait_for_function(_NO_TAB_JS, arg=sub_id, timeout=PAGE_MS)
        assert _icon(page, sub_id) == {"error": "no tab " + sub_id}
