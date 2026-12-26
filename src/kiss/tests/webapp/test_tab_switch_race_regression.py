# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression tests, in Chromium, for switching chats while a task runs.

The daemon tags every event with the chat tab it belongs to.  While the
user looks at another chat, the events of the running one must be
routed to that tab (not to the transcript on screen), and the running
tab must show all of them once the user switches back.

The tests run on the page a real daemon serves (``daemon_window`` of
``test_history_failed_red_cross.py``), at a phone's width: the user
starts a task in one chat, opens a second chat with the page's "New
chat" button and goes back through the CHATS list, while the task runs
on a stand-in model server that follows a script (:class:`ScriptedModel`)
and holds the task wherever the test wants to look.  A test looks at
the page once the browser has received the daemon's frames its step
is about (``await_frame``).  What is on screen is read from the DOM and
the page's tab list (``window._testApi.openTabs()``).

The cases at the end of the module stay on the static copy of the page
(``_open_history_page``), fed hand-made events, because no daemon of
``daemon_window`` brings their situation about in a bounded run; each
says why in its docstring.

The helpers of the scripted model and of the two-chat page are shared
with ``test_task_done_switches_to_tab.py``.
"""

from __future__ import annotations

import contextlib
import json
import math
import re
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Browser, Page, expect

from kiss.tests.server.parallel_agent_harness import (
    StandInModelServer,
    _StandInHandler,
    finish_response,
    request_text,
    tool_call_response,
    tool_names,
)
from kiss.tests.webapp.test_history_failed_red_cross import (
    DAEMON_S,
    PAGE_MS,
    _open_history_page,
    await_frame,
    daemon_browser,  # noqa: F401
    daemon_window,
    received_so_far,
    start_task,
)

Step = tuple[str, str]
"""One step of a scripted task, as ``(kind, argument)``: ``("bash", command)`` runs a shell
command, ``("say", text)`` streams *text* as the model's answer, ``("hold", gate)`` keeps the
task waiting until the test releases *gate*, ``("finish", summary)`` ends the task well,
``("fail", summary)`` ends it with ``success: false`` and ``("refuse", "")`` has the model
endpoint answer HTTP 401, which the daemon ends the task on as failed."""

_REFUSAL = {"error": {"message": "Incorrect API key provided", "type": "invalid_request_error",
                      "code": "invalid_api_key"}}
"""The body of the HTTP 401 a refused request is answered with."""


class ModelRefusalError(Exception):
    """Raised by a ``refuse`` step: the model endpoint answers this request with HTTP 401."""


def _bash(command: str) -> dict[str, Any]:
    """The model's call of the shell *command*."""
    return tool_call_response("Bash", {"command": command, "description": "scripted step"})


def _say(text: str) -> dict[str, Any]:
    """The model's answer *text*, streamed before a shell command that prints nothing."""
    answer = _bash("true")
    answer["choices"][0]["message"]["content"] = text
    return answer


def _fail(summary: str) -> dict[str, Any]:
    """The model's ``finish`` call that says the task failed."""
    return tool_call_response("finish", {"success": "false", "summary_in_html": summary})


def _refuse(_argument: str) -> dict[str, Any]:
    """No answer: the endpoint refuses the request."""
    raise ModelRefusalError


_ANSWERS: dict[str, Callable[[str], dict[str, Any]]] = {
    "bash": _bash, "say": _say, "finish": finish_response, "fail": _fail, "refuse": _refuse,
}
"""What the model answers for each kind of step but ``hold``."""


class ScriptedModel:
    """The answers of a stand-in model server: every task follows the script its text names.

    A script is found by its name, which the task's text holds: the name
    that stands last in a request wins, because a chat's earlier tasks
    are quoted before the task at hand.  Each request of a task is
    answered with the task's next step; a ``hold`` step answers nothing
    and keeps the request waiting for the test instead, so the task
    runs until then.  A task whose script is used up finishes, and so
    does the daemon's own task updater at once.
    """

    def __init__(self, scripts: dict[str, list[Step]]) -> None:
        """Take the scripts, by the name a task's text holds."""
        self._scripts = scripts
        self._next = dict.fromkeys(scripts, 0)
        gates = [gate for script in scripts.values() for kind, gate in script if kind == "hold"]
        self._reached = {gate: threading.Event() for gate in gates}
        self._released = {gate: threading.Event() for gate in gates}
        self._lock = threading.Lock()

    def _take_step(self, name: str) -> Step:
        """Return the next step of the script *name*, ``finish`` once it is used up."""
        script = self._scripts[name]
        with self._lock:
            position = self._next[name]
            self._next[name] = position + 1
        return script[position] if position < len(script) else ("finish", "done")

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        """Answer one chat-completions *request* of the daemon.

        Raises:
            ModelRefusalError: For a ``refuse`` step.
        """
        text = request_text(request)
        if "task_context" in tool_names(request):
            return finish_response("an update")
        name = max(self._scripts, key=text.rfind)
        if text.rfind(name) < 0:
            return finish_response("done")
        kind, argument = self._take_step(name)
        while kind == "hold":
            self._reached[argument].set()
            # A minute at most, so that a test that never releases the
            # gate keeps no request open for longer.
            self._released[argument].wait(60)
            kind, argument = self._take_step(name)
        return _ANSWERS[kind](argument)

    def wait_held(self, gate: str) -> None:
        """Wait until a task is held at *gate*: its steps before ran.

        Running a started task up to its gate is the daemon's part alone, so
        the wait has ``DAEMON_S``.
        """
        assert self._reached[gate].wait(DAEMON_S), f"no task reached the gate {gate!r}"

    def release(self, gate: str) -> None:
        """Let the task held at *gate* go on."""
        self._released[gate].set()

    def release_all(self) -> None:
        """Let every held task go on (the end of a test)."""
        for released in self._released.values():
            released.set()


class _RefusingHandler(_StandInHandler):
    """The stand-in's handler, which answers a request its responder refuses with HTTP 401."""

    def do_POST(self) -> None:  # noqa: N802 -- BaseHTTPRequestHandler API
        """Answer a request as the stand-in does, or with HTTP 401 when it is refused."""
        try:
            super().do_POST()
        except ModelRefusalError:
            body = json.dumps(_REFUSAL).encode("utf-8")
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # The daemon stopped the task whose request was held: nobody reads the answer.
            pass


class _RefusingModelServer(StandInModelServer):
    """A stand-in model server whose responder may refuse a request (:class:`ModelRefusalError`)."""

    handler_class = _RefusingHandler


@contextlib.contextmanager
def scripted_model(scripts: dict[str, list[Step]]) -> Iterator[tuple[str, ScriptedModel]]:
    """Run a stand-in model server whose tasks follow *scripts* (:class:`ScriptedModel`).

    Yields:
        Its address, for ``daemon_page``, and the model, whose gates
        the test releases.  Every held task is let go and the server
        stopped when the block ends.
    """
    model = ScriptedModel(scripts)
    server = _RefusingModelServer(model)
    try:
        yield server.url, model
    finally:
        model.release_all()
        server.stop()


def active_tab(page: Page) -> str:
    """The id of the tab on screen."""
    return str(page.evaluate("() => window._testApi.getActiveTabId()"))


def tab_record(page: Page, tab_id: str) -> dict[str, Any]:
    """The page's record of *tab_id* in its open-tab list."""
    record = page.evaluate("id => window._testApi.openTabs().find(tab => tab.id === id)", tab_id)
    assert record, f"the page has no tab {tab_id}"
    return dict(record)


def wait_for_tab(page: Page, tab_id: str, running: bool) -> None:
    """Wait until the page's record of *tab_id* says *running*.

    This is the page's part of the step (``PAGE_MS``, the bound the
    static page gave the same predicate): the caller has first waited
    for the daemon's ``status`` of the tab (``await_frame``).
    """
    page.wait_for_function(
        """([id, running]) => {
          const tab = window._testApi.openTabs().find(tab => tab.id === id);
          return !!tab && tab.isRunning === running;
        }""",
        arg=[tab_id, running], timeout=PAGE_MS,
    )


def open_new_chat(page: Page) -> str:
    """Open a second chat with the page's "New chat" button; return its tab id.

    The click is the user's own move: a task that ends in the chat left
    behind leaves them where they went.
    """
    left = active_tab(page)
    page.click("#new-chat-btn")
    # The page opens the chat by itself, before it tells its daemon.
    page.wait_for_function(
        "id => window._testApi.getActiveTabId() !== id", arg=left, timeout=PAGE_MS,
    )
    return active_tab(page)


def show_chat(page: Page, title: str, tab_id: str) -> None:
    """Go back to the chat titled *title* through the CHATS list; its tab *tab_id* is on screen.

    A window narrower than 900 px keeps the list in a drawer, which the
    "Show or hide chats" button opens; the pick is made once it rests.
    """
    if not page.evaluate("matchMedia('(min-width: 900px)').matches"):
        page.click("#menu-btn")
        page.wait_for_function(
            "() => document.getElementById('sidebar').getAnimations().length === 0",
            timeout=PAGE_MS,
        )
    page.locator("#history-list .history-chat-header", has_text=title).click()
    # The chat's tab is open in this page: the click puts it on screen without the daemon.
    page.wait_for_function(
        "id => window._testApi.getActiveTabId() === id", arg=tab_id, timeout=PAGE_MS,
    )


_LONG_TASK = "Rewrite the billing exporter so that it streams rows to S3"
_DURATION = re.compile(r"(?:(\d+)m )?(\d+)s")
"""The time an ended task took, as the status line words it: ``4s``, ``1m 4s``."""
_WORKER_LINES = ["worker first line", "worker bg line", "worker answer", "worker last line"]
"""What the long task prints and answers, in order."""
_SHOWS_ALL_JS = """lines => {
  const shown = document.getElementById('output').textContent;
  return lines.every(line => shown.includes(line));
}"""
"""Whether the transcript on screen holds every one of the lines handed in."""
_NOTE_HANDED_JS = """tabId => {
  window.__handed = [];
  window.addEventListener('message', event => {
    if (event.data && event.data.tabId === tabId) window.__handed.push(event.data);
  });
}"""
"""Keep, from now on, the daemon's events for the tab handed in that the page's code is handed:
``transport.js`` hands ``main.js`` every frame as a ``message`` event of the window.  This
listener stands behind the page's own, so the page has dealt with an event that it holds.  A
chat off screen keeps its transcript out of the document (``tab.outputFragment``), where no
test reads it: this is how a test knows that the page was handed that chat's events."""
_HANDED_JS = """events => events.every(([kind, text]) => window.__handed.some(
  event => event.type === kind && event.text === text))"""
"""Whether the page's code was handed every one of the events ``[type, text]`` handed in."""
_HELD_S = 2.1
"""Seconds a held task waits before its release: its run then took two whole seconds at
least, and a status line that says ``0s`` or ``1s`` whatever a run took is not its time."""
_WATCH_MS = 500
"""Milliseconds a test watches the page after frames that must change nothing on it."""


def _screen(page: Page) -> dict[str, str]:
    """The transcript and status line on screen."""
    return dict(page.evaluate(
        """() => ({
          output: document.getElementById('output').innerHTML,
          status: document.getElementById('status-text').textContent,
        })"""
    ))


def _rested_screen(page: Page) -> dict[str, str]:
    """The screen once it rests: read twice, 300 ms apart, with one result (``PAGE_MS`` at most).

    A chat just opened fills in what the daemon answers its first queries with: the
    caller has waited for those answers (:func:`_open_viewer`).
    """
    deadline = time.monotonic() + PAGE_MS / 1000
    last = _screen(page)
    while True:
        page.wait_for_timeout(300)
        screen = _screen(page)
        if screen == last:
            return screen
        assert time.monotonic() < deadline, "the screen never came to rest"
        last = screen


def _output_text(page: Page) -> str:
    return str(page.evaluate("() => document.getElementById('output').textContent"))


def _shown_seconds(page: Page) -> int:
    """The time the status line shows for the ended task on screen, in seconds."""
    status = _screen(page)["status"]
    match = _DURATION.fullmatch(status)
    assert match, f"the status line shows no duration: {status!r}"
    return int(match.group(1) or 0) * 60 + int(match.group(2))


def _time_label(done: dict[str, Any]) -> str:
    """The time of the run that the daemon's event *done* ends, as the page words it
    (``doneLabelFor`` of ``main.js``): the whole seconds from ``startTs`` to ``endTs``."""
    seconds = (done["endTs"] - done["startTs"]) // 1000
    return f"{seconds // 60}m {seconds % 60}s" if seconds >= 60 else f"{seconds}s"


def _start_worker(
    page: Page, received: list[str], model: ScriptedModel, task: str, gate: str,
) -> str:
    """Start *task* in the chat on screen and wait until it is held at *gate*, its first
    line of output on screen; return the chat's tab id."""
    worker = active_tab(page)
    seen = received_so_far(page, received)
    start_task(page, task)
    # The daemon starts the run, has its first command run and sends the page what it printed.
    await_frame(page, received, "system_output", seen, tabId=worker, text="worker first line\n")
    expect(page.locator("#output")).to_contain_text("worker first line", timeout=PAGE_MS)
    model.wait_held(gate)
    return worker


def _open_viewer(page: Page, received: list[str]) -> str:
    """Open a second chat (:func:`open_new_chat`) and return its tab id, once the daemon has
    answered what the page asks about it: ``showWelcome`` for the tab, which names its
    model, then ``remote_url`` for its welcome screen."""
    seen = received_so_far(page, received)
    viewer = open_new_chat(page)
    await_frame(page, received, "showWelcome", seen, tabId=viewer)
    await_frame(page, received, "remote_url", seen)
    return viewer


def _keep_held(page: Page, since: float) -> None:
    """Keep the task held since *since* (``time.monotonic()``) waiting until ``_HELD_S`` passed."""
    page.wait_for_timeout(max(0.0, _HELD_S - (time.monotonic() - since)) * 1000)


# A point of the transcript's box that none of its rows is drawn at, from
# its lower left corner on, measured from the box's corner.  Where the
# rows stand depends on the fonts of the machine, and the header of a
# step's panel takes the keyboard when it is pressed.
_EMPTY_SPOT_JS = """() => {
  const output = document.getElementById('output'), box = output.getBoundingClientRect();
  for (let y = box.bottom - 2; y > box.top; y -= 4) {
    for (let x = box.left + 2; x < box.right; x += 4) {
      if (document.elementFromPoint(x, y) === output) return {x: x - box.left, y: y - box.top};
    }
  }
  return null;
}"""


def test_background_events_reach_their_tab_only(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """Output and an answer of the running chat change nothing on the chat on screen;
    the running chat shows all of its output once the user switches back to it."""
    script = [("bash", "echo worker first line"), ("hold", "output"),
              ("bash", "echo worker bg line"), ("say", "worker answer"),
              ("bash", "echo worker last line"), ("hold", "end"), ("finish", "worker done")]
    with scripted_model({_LONG_TASK: script}) as (url, model), daemon_window(
        daemon_browser, tmp_path / "home", [], model_url=url, width=480, height=900,
    ) as (page, sent, received):
        worker = _start_worker(page, received, model, _LONG_TASK, "output")
        viewer = _open_viewer(page, received)
        before = _rested_screen(page)

        page.evaluate(_NOTE_HANDED_JS, worker)
        seen = received_so_far(page, received)
        model.release("output")
        # The daemon has the task's next steps run and sends the page, in order, what they
        # print and answer: the ``text_end`` of the answer lies before the last line.
        events = [["system_output", "worker bg line\n"], ["text_delta", "worker answer"],
                  ["system_output", "worker last line\n"]]
        for kind, text in events:
            await_frame(page, received, kind, seen, tabId=worker, text=text)
        # The browser's socket has them; the page's code is handed them and deals with them.
        page.wait_for_function(_HANDED_JS, arg=events, timeout=PAGE_MS)
        page.wait_for_timeout(_WATCH_MS)

        assert _screen(page) == before
        assert active_tab(page) == viewer
        assert tab_record(page, worker)["isRunning"] is True
        assert tab_record(page, viewer)["isRunning"] is False
        assert tab_record(page, worker)["title"] == _LONG_TASK[:30] + "\u2026"
        assert tab_record(page, viewer)["title"] != tab_record(page, worker)["title"]

        show_chat(page, _LONG_TASK[:30], worker)
        # The transcript is the one the tab kept while it was off screen, where a running
        # task shows its latest step: the page has asked its daemon for no replay of it.
        shown = _output_text(page)
        assert _WORKER_LINES[-1] in shown, shown
        assert [command for command in sent
                if command.get("type") == "resumeSession" and command.get("tabId") == worker] == []
        # The header of the Trajectory panel unfolds the earlier steps, which the page asks
        # its daemon for: the daemon reads the task's events and sends them (``task_events``).
        seen = received_so_far(page, received)
        page.click("#output .trajectory.collapsed > .trajectory-h")
        await_frame(page, received, "task_events", seen, tabId=worker)
        page.wait_for_function(_SHOWS_ALL_JS, arg=_WORKER_LINES, timeout=PAGE_MS)
        shown = _output_text(page)
        for line in _WORKER_LINES:
            assert line in shown, (line, shown)


@pytest.mark.parametrize(
    "ending", [("finish", "worker done"), ("refuse", "")], ids=["finished", "failed"],
)
def test_background_task_end_leaves_viewer_alone(
    daemon_browser: Browser, tmp_path: Path, ending: Step,  # noqa: F811
) -> None:
    """A task that ends in the chat the user moved away from stops that
    chat's run and records the time it took on it; the chat on screen, its
    status line and its run state are untouched.

    The task ends well (the daemon's ``task_done``) or fails on a model
    endpoint that answers HTTP 401 (``task_done`` with ``success: false``,
    the event a daemon ends a failed task with).
    """
    script = [("bash", "echo worker first line"), ("hold", "end"), ending]
    with scripted_model({"worker task": script}) as (url, model), daemon_window(
        daemon_browser, tmp_path / "home", [], model_url=url, width=480, height=900,
    ) as (page, _sent, received):
        submitted = time.monotonic()
        worker = _start_worker(page, received, model, "worker task", "end")
        held = time.monotonic()
        viewer = _open_viewer(page, received)
        before = _rested_screen(page)
        _keep_held(page, held)

        seen = received_so_far(page, received)
        released = time.monotonic()
        model.release("end")
        # The daemon ends the run: ``task_done`` with the run's stamps, then ``status``.
        done = await_frame(page, received, "task_done", seen, tabId=worker)
        await_frame(page, received, "status", seen, tabId=worker, running=False)
        ended = time.monotonic()
        wait_for_tab(page, worker, running=False)
        page.wait_for_timeout(_WATCH_MS)

        assert done["success"] is (ending[0] == "finish")
        assert active_tab(page) == viewer
        assert _screen(page) == before
        assert tab_record(page, worker)["isRunning"] is False
        assert tab_record(page, viewer)["isRunning"] is False

        show_chat(page, "worker task", worker)
        # The status line says the time between the stamps of the daemon's event.  The
        # daemon measured the run: no shorter than the test saw it held, no longer than
        # from the submit to its end.
        assert _screen(page)["status"] == _time_label(done)
        assert int(released - held) <= _shown_seconds(page) <= math.ceil(ended - submitted)
        assert "worker first line" in _output_text(page)


def test_active_task_end_shows_time_and_refocuses_composer(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A task that ends in the chat on screen shows the time the daemon
    measured and gives the keyboard back to the composer, unless the user
    is typing in another field."""
    scripts = {
        "first worker task": [("bash", "echo worker first line"), ("hold", "first"),
                              ("finish", "first done")],
        "second worker task": [("hold", "second"), ("finish", "second done")],
    }
    with scripted_model(scripts) as (url, model), daemon_window(
        daemon_browser, tmp_path / "home", [], model_url=url, width=480, height=900,
    ) as (page, _sent, received):
        submitted = time.monotonic()
        worker = _start_worker(page, received, model, "first worker task", "first")
        held = time.monotonic()
        # A click on the transcript, where it shows nothing, takes the keyboard from the composer.
        page.click("#output", position=page.evaluate(_EMPTY_SPOT_JS))
        assert page.evaluate("() => document.activeElement === document.body")
        _keep_held(page, held)
        seen = received_so_far(page, received)
        released = time.monotonic()
        model.release("first")
        # The daemon ends the run: ``task_done`` with the run's stamps, then ``status``.
        done = await_frame(page, received, "task_done", seen, tabId=worker)
        ended = time.monotonic()
        # The page handles a frame as it receives it: the time and the keyboard are there.
        assert _screen(page)["status"] == _time_label(done)
        assert int(released - held) <= _shown_seconds(page) <= math.ceil(ended - submitted)
        assert page.evaluate("() => document.activeElement.id") == "task-input"
        await_frame(page, received, "status", seen, tabId=worker, running=False)
        wait_for_tab(page, worker, running=False)

        seen = received_so_far(page, received)
        start_task(page, "second worker task")
        # The daemon starts the run (``status``) and asks the model, which holds the task.
        await_frame(page, received, "status", seen, tabId=worker, running=True)
        model.wait_held("second")
        wait_for_tab(page, worker, running=True)
        # The user types in another field: the search box of the CHATS drawer.
        page.click("#menu-btn")
        page.click("#history-search")
        assert page.evaluate("() => document.activeElement.id") == "history-search"
        seen = received_so_far(page, received)
        model.release("second")
        done = await_frame(page, received, "task_done", seen, tabId=worker)
        await_frame(page, received, "status", seen, tabId=worker, running=False)
        wait_for_tab(page, worker, running=False)
        page.wait_for_timeout(_WATCH_MS)
        assert page.evaluate("() => document.activeElement.id") == "history-search"
        assert _screen(page)["status"] == _time_label(done)


# --- The static copy of the page ----------------------------------------


def _post(page, event: dict) -> None:
    page.evaluate("(ev) => window.__post(ev)", event)


def _static_worker(page) -> str:
    """Start a task in the chat on screen of the static page, as the
    daemon reports one, and return the chat's tab id."""
    worker = active_tab(page)
    _post(page, {"type": "status", "running": True, "tabId": worker})
    _post(page, {"type": "system_output", "text": "worker first line\n", "tabId": worker})
    assert "worker first line" in _output_text(page)
    return worker


def _static_viewer(page, worker: str) -> str:
    """Open a second chat on the static page the way the user does (a key
    press first, so a task end leaves them there) and return its tab id."""
    page.keyboard.press("Shift")
    page.evaluate("() => window._testApi.createNewTab()")
    viewer = active_tab(page)
    assert viewer != worker
    return viewer


def _static_switch(page, tab_id: str) -> None:
    page.evaluate("(id) => window._testApi.switchToTab(id)", tab_id)
    assert active_tab(page) == tab_id


def test_background_title_and_clear_reach_their_tab_only(_browser) -> None:
    """Output, a task title and a ``clear`` for the running chat change
    nothing on the chat on screen; the running chat shows its output once
    the user switches back to it, and starts over after the ``clear``.

    On the static page, for the title and the ``clear`` that reach a chat
    off screen (``test_background_events_reach_their_tab_only`` has a
    daemon send the output and the answer): a daemon sends a tab
    ``setTaskText`` and
    ``clear`` when a run starts in it (``_cmd_run`` of ``commands.py``,
    ``_announce_chat_override_locked`` of ``task_runner.py``), which is
    when its user has just submitted there.  The page keeps a chat in
    the background only while its task runs, and the next run of such
    a tab is a queued ``/command`` follow-up
    (``_drain_followup_subtasks`` of ``task_runner.py``: a ``<task>``
    follow-up runs as a block of the same run, which sends neither
    event), for which the daemon of ``daemon_page`` has no command
    registered.
    """
    context, page = _open_history_page(_browser)
    try:
        worker = _static_worker(page)
        viewer = _static_viewer(page, worker)
        before = _screen(page)

        _post(page, {"type": "setTaskText", "text": _LONG_TASK, "tabId": worker})
        _post(page, {"type": "system_output", "text": "worker bg line\n", "tabId": worker})
        _post(page, {"type": "text_delta", "text": "worker answer", "tabId": worker})
        _post(page, {"type": "text_end", "tabId": worker})
        _post(page, {"type": "status", "running": True, "tabId": worker})

        assert _screen(page) == before
        assert active_tab(page) == viewer
        assert tab_record(page, worker)["isRunning"] is True
        assert tab_record(page, viewer)["isRunning"] is False
        assert tab_record(page, worker)["title"] == _LONG_TASK[:30] + "\u2026"
        assert tab_record(page, viewer)["title"] != tab_record(page, worker)["title"]

        _static_switch(page, worker)
        shown = _output_text(page)
        for line in ("worker first line", "worker bg line", "worker answer"):
            assert line in shown, (line, shown)

        _static_switch(page, viewer)
        before = _screen(page)
        _post(page, {"type": "clear", "tabId": worker})
        assert _screen(page) == before
        _static_switch(page, worker)
        assert "worker bg line" not in _output_text(page)
    finally:
        context.close()


def _static_background_end(browser: Browser, end: str) -> None:
    """Have the event *end*, of a run of 4 s, end the task of the chat the user moved away
    from on the static page: that chat's run stops and it shows ``4s`` once it is back on
    screen; the chat on screen, its status line and its run state are untouched."""
    context, page = _open_history_page(browser)
    try:
        worker = _static_worker(page)
        viewer = _static_viewer(page, worker)
        before = _screen(page)

        _post(page, {"type": end, "tabId": worker, "success": True,
                     "startTs": 1000, "endTs": 5000})

        assert active_tab(page) == viewer
        assert _screen(page) == before
        assert tab_record(page, worker)["isRunning"] is False
        assert tab_record(page, viewer)["isRunning"] is False

        _static_switch(page, worker)
        assert _screen(page)["status"] == "4s"
        assert "worker first line" in _output_text(page)
    finally:
        context.close()


def test_background_task_done_of_four_seconds_leaves_viewer_alone(_browser) -> None:
    """A ``task_done`` whose stamps are 4 s apart, for the chat the user moved away from,
    records exactly ``4s`` on that chat and leaves the chat on screen alone.

    On the static page: a daemon's run takes the time it takes, so
    ``test_background_task_end_leaves_viewer_alone`` holds the status line to the stamps
    of the daemon's own event, whatever they are; a time of exactly 4 s needs stamps that
    are given.
    """
    _static_background_end(_browser, "task_done")


def test_background_task_error_leaves_viewer_alone(_browser) -> None:
    """A task that ends in ``task_error`` in the chat the user moved away
    from stops that chat's run and records the time it took on it; the
    chat on screen, its status line and its run state are untouched.

    On the static page: the daemon of ``daemon_page`` ends a failed task
    with ``task_done`` (``test_background_task_end_leaves_viewer_alone``).
    ``task_error`` is what a run ends with when an exception leaves the
    agent (``_run_task_inner`` of ``task_runner.py``), and the agent
    turns an exception of the model or a tool into a failed result of
    its own (``perform_task`` of ``relentless_agent.py``); what does
    leave it is a spent budget, and the stand-in model costs nothing
    (``_CUSTOM_MODEL_DEFAULTS`` of ``model_info.py``), or a ``/command``
    that fails to load, and that daemon has none.  A daemon whose home
    holds a command that raises does send it (``/boom`` of
    ``test_tab_header_spinner_lifecycle.py``): this case can move onto
    such a daemon.
    """
    _static_background_end(_browser, "task_error")


def test_active_task_end_of_over_a_minute_shows_minutes_and_refocuses_composer(_browser) -> None:
    """A task that ends after 1 min 4 s in the chat on screen shows ``1m 4s`` and gives the
    keyboard back to the composer, unless the user is typing in another field; the end of
    a task whose event has no stamps shows the time the page measured.

    On the static page: a run of over a minute is no bounded run of a daemon, and a daemon
    stamps every end event it sends (``_run_task_inner`` of ``task_runner.py``).
    ``test_active_task_end_shows_time_and_refocuses_composer`` holds a daemon's page to
    the stamps of its daemon's runs, of a few seconds each.
    """
    context, page = _open_history_page(_browser)
    try:
        worker = _static_worker(page)
        page.evaluate("() => document.body.focus()")
        _post(page, {"type": "task_done", "tabId": worker, "startTs": 1000,
                     "endTs": 65000})
        assert _screen(page)["status"] == "1m 4s"
        assert page.evaluate("() => document.activeElement.id") == "task-input"
        assert tab_record(page, worker)["isRunning"] is False

        _post(page, {"type": "status", "running": True, "tabId": worker})
        page.evaluate(
            """() => {
              const field = document.createElement('input');
              field.id = 'other-field';
              document.body.appendChild(field);
              field.focus();
            }"""
        )
        _post(page, {"type": "task_done", "tabId": worker})
        assert page.evaluate("() => document.activeElement.id") == "other-field"
        assert tab_record(page, worker)["isRunning"] is False
        assert _screen(page)["status"].endswith("s")
    finally:
        context.close()


def test_background_completion_discards_only_its_pending_budget(_browser) -> None:
    """An unnamed run's completion drops its budget request, not another tab's.

    On the static page: a run is unnamed from its ``status`` until the
    daemon names it with ``task_settings``, and a budget typed meanwhile
    waits for the name.  The only step of a daemon in between that a
    test could hold is the task's classification by a model
    (``_run_task_inner`` of ``task_runner.py``, the launch phase
    "Classifying task…"), which
    the daemon of ``daemon_page`` does not run (``classify_tasks`` is
    off in its config, and the suite's ``KISS_DISABLE_TASK_CLASSIFIER``):
    its runs are named within milliseconds, before their first model
    call, so no budget can be typed into one.
    """
    context, page = _open_history_page(_browser, width=1200)
    try:
        page.click("#sidebar-close")
        worker = _static_worker(page)
        viewer = _static_viewer(page, worker)
        _post(page, {"type": "status", "running": True, "tabId": viewer})
        _post(page, {"type": "system_output", "text": "viewer first line\n", "tabId": viewer})
        for tab_id, amount in ((worker, "7"), (viewer, "8")):
            _static_switch(page, tab_id)
            _post(page, {"type": "setTaskText", "text": "Starting a task", "tabId": tab_id})
            if not page.locator("#meta-max-budget .meta-budget-value").is_visible():
                page.click("#task-info > .collapse-header")
            page.click("#meta-max-budget .meta-budget-value")
            box = page.get_by_role("textbox", name="Max budget in dollars")
            box.fill(amount)
            box.press("Enter")
        assert page.evaluate(
            "() => window.__postedMessages.filter(m => m.type === 'setTaskBudget')"
        ) == []

        _post(page, {"type": "task_done", "tabId": worker, "success": True})
        assert active_tab(page) == viewer
        assert tab_record(page, worker)["isRunning"] is False
        assert tab_record(page, viewer)["isRunning"] is True
        # Naming the viewer must flush its request; the worker's next run
        # must not inherit the completed run's pending change.
        _post(page, {"type": "status", "running": True, "tabId": worker})
        for tab_id, task_id in ((viewer, "viewer-task"), (worker, "worker-next")):
            _post(page, {"type": "task_settings", "tabId": tab_id, "taskId": task_id,
                         "settings": {"task_id": task_id, "max_budget": 5}})
        assert page.evaluate(
            "() => window.__postedMessages.filter(m => m.type === 'setTaskBudget')"
        ) == [{"type": "setTaskBudget", "taskId": "viewer-task", "maxBudget": 8}]
    finally:
        context.close()
