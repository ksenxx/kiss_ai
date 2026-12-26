# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: the CHATS list marks every failed task with a red cross.

The backend half (``getHistory`` sets ``session.failed`` for every
failed task category) is covered by ``test_history_failed_flag.py``.
Here the rows are shown by the real page, in headless Chromium:

* a real daemon (``start_remote_daemon``) holds a running task, two
  stopped ones and enough successful ones for two pages of the list,
  and its page is driven as a reader drives it: the first page marks
  each row by its state with the default filters, and the failed
  marker is painted (12 x 12 px, the masked cross in the theme's
  failure red ``--status-fail``, labelled "Task failed"); the wheel
  fetches the second page; the search box asks the daemon for the
  failed rows, and the menu's "Errored" line hides them and shows
  them again; the page of a second daemon, 180 px wide, shows the
  marker's place on a narrow row;
* one case stays on a static copy of the page (``_build_test_page``,
  whose helpers other suites import), fed a ``history`` event by the
  test: a row that is running and failed at once, which no daemon
  sends.

The suites of the list's other markers and menus share the real path:
``daemon_browser``, ``daemon_page`` and ``daemon_window`` (a seeded
daemon and its page), ``held_model`` (a task that runs until the test
ends it), ``show_chats`` and ``await_frame``.  They share the static
path too (``_open_history_page``, ``_sample_sessions``,
``_post_history``), for what no daemon sends by itself: one event
without the events a daemon sends with it, or a row in a state a
daemon's database never holds.

Two bounds tell the daemon's part of a step from the page's:
:data:`DAEMON_S` for a frame the daemon is to send, :data:`PAGE_MS`
for what the page makes of a frame it has got.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import re
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Browser, BrowserContext, Locator, Page, WebSocket, expect

from kiss.agents.sorcar.local_endpoint import bundle_frames
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.parallel_agent_harness import (
    StandInModelServer,
    finish_response,
    tool_call_response,
)
from kiss.tests.webapp.apps_markup import (
    chat_body_without_scripts,
    inline_app_scripts,
    inline_app_styles,
)
from kiss.tests.webapp.test_meta_panel_round_trips import _MODEL, register_model

_MEDIA_DIR = (
    Path(__file__).resolve().parents[3]
    / "kiss"
    / "webapp"
    / "media"
)


PAGE_MS = 5000
"""Milliseconds the page has to show what it was handed.

What it was handed is a frame that its daemon has sent it
(:func:`await_frame` has returned it), a list a running daemon holds
and the page asks for (:func:`show_chats`), a reader's click or key,
or, on the static page, an event the test injected.  It is the bound
the static-page suites gave every injected event.
"""

DAEMON_S = 30.0
"""Seconds a daemon has for its own part of a step, which its start delays.

Every daemon of these suites is started for one test and used in its
first seconds: its first page, the first task it starts and that
task's model calls still pay for its start (a second task starts in a
fifth of the time of the first), and a loaded machine stretches them:
with 36 such tests at once the end of a task took up to 3.6 s to reach
the page.  A wait this long is for something the daemon does, seen
from outside the page: a frame it sends (:func:`await_frame`), a call
it makes to the stand-in model, its page loading.  What the page makes
of a frame has :data:`PAGE_MS` once the frame is there.
"""


def _released_text(name: str) -> str:
    """Return the text of the released media file *name*."""
    return (_MEDIA_DIR / name).read_text(encoding="utf-8")


def _build_test_page(read: Callable[[str], str] = _released_text) -> str:
    """Return a self-contained HTML page that loads the real CSS+JS.

    The page mirrors the production ``media/chat.html`` body so the
    ``main.js`` IIFE finds every ``getElementById`` it issues during
    ``setupEventListeners`` and ``init``.  ``acquireTransport``,
    ``hljs``, ``marked`` and ``__TRICKS__`` are stubbed
    because they are provided by sibling scripts that are not loaded
    here.  Once the IIFE finishes, ``window.__post(ev)`` dispatches a
    ``message`` event identical to what the page receives from the
    daemon.

    Args:
        read: Returns the text of a media file by its name: the released
            file, or the file as a daemon serves it
            (``kiss.server.helpers.media_text``).
    """
    css = read("main.css")
    panel_copy_js = read("panelCopy.js")
    api_js = read("api.js")
    js = read("main.js")
    body = chat_body_without_scripts(read("chat.html"))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <style>
    :root {{
      --theme-font-size: 13px;
      --theme-font-family: -apple-system, BlinkMacSystemFont,
        'Segoe UI', Roboto, sans-serif;
      --theme-editor-background: #1e1e1e;
      --theme-editor-foreground: #cccccc;
      --theme-input-background: #3c3c3c;
      --theme-input-foreground: #cccccc;
      --theme-input-border: #3c3c3c;
      --theme-sideBar-background: #252526;
      --theme-panel-border: #80808059;
      --theme-descriptionForeground: #8b8b8b;
      --theme-textLink-foreground: #3794ff;
      --theme-charts-red: #f44747;
      --theme-charts-green: #6a9955;
      --theme-charts-yellow: #d7ba7d;
      --theme-charts-purple: #c586c0;
      --theme-terminal-ansiCyan: #4ec9b0;
    }}
    html, body {{ height: 100%; margin: 0; padding: 0; }}
  </style>
  <style>{css}</style>
  {inline_app_styles()}
  <title>history failed red cross test</title>
</head>
<body class="remote-chat">
{body}
  <script>
    // Stub the globals main.js depends on at IIFE setup time.
    // None of these are exercised by the history-rendering pipeline,
    // they only need to exist so the IIFE runs to completion and
    // registers the ``message`` listener.
    window.__postedMessages = [];
    window.acquireTransport = function () {{
      return {{
        postMessage: function (msg) {{ window.__postedMessages.push(msg); }},
        setState: function () {{}},
        getState: function () {{ return null; }},
      }};
    }};
    window.hljs = {{
      highlightElement: function () {{}},
      highlightAll: function () {{}},
    }};
    window.marked = {{ parse: function (s) {{ return s; }} }};
    window.__TRICKS__ = [];
    // Dispatch a ``message`` event identical to what the page
    // receives from the daemon.
    window.__post = function (ev) {{
      window.dispatchEvent(new MessageEvent('message', {{ data: ev }}));
    }};
    // Capture any IIFE-time error so a future regression that breaks
    // setup is reported with a precise message rather than as a
    // silent "rows never appear" timeout.
    window.__iifeError = null;
    window.addEventListener('error', function (ev) {{
      if (!window.__iifeError) window.__iifeError = String(ev.error || ev.message);
    }});
  </script>
  <script>{panel_copy_js}</script>
  <script>{api_js}</script>
  {inline_app_scripts()}
  <script>{js}</script>
</body>
</html>
"""


def _open_history_page(_browser, width: int = 480, height: int = 900, remote: bool = True):
    """Open the test harness and return ``(context, page)``.

    The viewport defaults to a tall layout where all sample rows fit
    without overflow, so per-row visibility checks reflect the feature
    under test and not viewport clipping.  Individual tests may pass a
    narrower viewport to exercise responsive/wrapping behaviour.  With
    *remote* False the body has no ``remote-chat`` class: the page as
    the VS Code panel lays it out.  A page that fails to open closes
    its context.
    """
    html = _build_test_page()
    if not remote:
        html = html.replace('<body class="remote-chat">', "<body>", 1)
    context = _browser.new_context(viewport={"width": width, "height": height})
    try:
        page = context.new_page()
        page.set_content(html, wait_until="load")
        page.wait_for_function(
            "document.getElementById('history-list') !== null",
            timeout=PAGE_MS,
        )
        page.evaluate(
            "() => {"
            " document.getElementById('app').style.display = '';"
            " const ov = document.getElementById('kiss-server-loading');"
            " if (ov) ov.style.display = 'none';"
            " document.getElementById('sidebar').classList.add('open');"
            " }"
        )
        iife_err = page.evaluate("() => window.__iifeError")
        if iife_err:
            pytest.fail(f"main.js IIFE setup raised: {iife_err}")
    except BaseException:
        context.close()
        raise
    return context, page


def _open_remote_page(browser: Browser, width: int, height: int) -> tuple[BrowserContext, Page]:
    """Open the page as the daemon serves it, laid out in a *width* x *height* window.

    The shipped body with ``main.css``, ``remote-codex.css`` and
    ``main.js``, revealed as it is once its daemon has answered (there
    is none here).  At a desktop width the page docks its CHATS panel
    and asks for its first rows.  Returns ``(context, page)``.
    """
    remote_css = (_MEDIA_DIR / "remote-codex.css").read_text(encoding="utf-8")
    context = browser.new_context(viewport={"width": width, "height": height})
    try:
        page = context.new_page()
        page.set_content(
            _build_test_page().replace("</head>", f"<style>{remote_css}</style></head>", 1),
            wait_until="load",
        )
        page.evaluate(
            "() => { document.getElementById('app').style.display = '';"
            " document.getElementById('kiss-server-loading').style.display = 'none'; }"
        )
        assert page.evaluate("() => window.__iifeError") is None
    except BaseException:
        context.close()
        raise
    return context, page


def _sample_sessions() -> list[dict]:
    """Return a mixed batch of one failed, one running and one
    completed session as the server would emit them."""
    return [
        {
            "id": "chat-fail",
            "task_id": 1001,
            "title": "failing task",
            "preview": "failing task",
            "timestamp": 1700000000,
            "has_events": True,
            "failed": True,
            "is_running": False,
            "tokens": 0, "cost": 0.0, "steps": 0,
            "is_favorite": False, "work_dir": "",
            "model": "", "is_worktree": False,
            "is_parallel": False, "auto_commit_mode": False,
            "startTs": 1700000000000, "endTs": 1700000001000,
        },
        {
            "id": "chat-run",
            "task_id": 1002,
            "title": "running task",
            "preview": "running task",
            "timestamp": 1700000100,
            "has_events": True,
            "failed": False,
            "is_running": True,
            "tokens": 0, "cost": 0.0, "steps": 0,
            "is_favorite": False, "work_dir": "",
            "model": "", "is_worktree": False,
            "is_parallel": False, "auto_commit_mode": False,
            "startTs": 1700000100000, "endTs": 0,
        },
        {
            "id": "chat-ok",
            "task_id": 1003,
            "title": "successful task",
            "preview": "successful task",
            "timestamp": 1700000200,
            "has_events": True,
            "failed": False,
            "is_running": False,
            "tokens": 0, "cost": 0.0, "steps": 0,
            "is_favorite": False, "work_dir": "",
            "model": "", "is_worktree": False,
            "is_parallel": False, "auto_commit_mode": False,
            "startTs": 1700000200000, "endTs": 1700000201000,
        },
    ]


def _post_history(
    page,
    sessions: list[dict],
    offset: int = 0,
    generation: int = 0,
    expected_total: int | None = None,
    expand: bool = True,
) -> None:
    """Dispatch a ``message`` event with a ``history`` payload and wait
    for ``renderHistory`` to materialise the rows in the DOM (and, with
    *expand*, open every folded chat panel)."""
    ev = {
        "type": "history",
        "sessions": sessions,
        "offset": offset,
        "generation": generation,
    }
    _post_history_event(page, ev, offset=offset, expected_total=expected_total, expand=expand)


def _post_history_event(
    page,
    ev: dict[str, Any],
    offset: int = 0,
    expected_total: int | None = None,
    expand: bool = True,
) -> None:
    """Dispatch a ``history`` event as a daemon sends it and wait for rendered rows.

    With *expand* False the chat panels stay as the page drew them.
    """
    sessions = ev.get("sessions", [])
    if expected_total is None:
        expected_total = len(sessions) if offset == 0 else None
    if expected_total is None:
        before = page.evaluate(
            "() => document.querySelectorAll('#history-list .sidebar-item').length"
        )
        expected_total = int(before) + len(sessions)
    page.evaluate("event => window.__post(event)", ev)
    page.wait_for_function(
        "expected => document.querySelectorAll("
        "'#history-list .sidebar-item'"
        ").length === expected",
        arg=expected_total,
        timeout=PAGE_MS,
    )
    if not expand:
        return
    # Chat panels are collapsed by default (no chat here is running):
    # open them all through their "Show details" chevrons, as a user
    # inspecting the rows would, so the rows and their status icons lay
    # out. The explicit expands are remembered per chat across the
    # later re-renders.
    page.evaluate(
        "() => document.querySelectorAll('#history-list "
        ".history-chat-group.collapsed .history-chat-collapse')"
        ".forEach(h => h.click())"
    )


def test_live_running_failed_task_does_not_render_red_cross(_browser) -> None:
    """A session that is both ``is_running=True`` and ``failed=True``
    must render the **green** running dot, not the red failed dot.

    The backend already guards this by setting
    ``failed = _is_failed_result(result) and not is_running`` so this
    is the frontend belt-and-braces check: even if a future backend
    change accidentally surfaces ``failed=True`` for a running row,
    ``renderHistory`` must still pick the running marker because the
    task is alive.

    No daemon sends this row, so no seeded daemon can show it (the
    running row of the real-daemon test below arrives with
    ``failed: false``): the session is handed to ``renderHistory`` on
    the static page.
    """
    context, page = _open_history_page(_browser)
    try:
        _post_history(page, [
            {
                "id": "chat-live-fail",
                "task_id": 2001,
                "title": "still running task",
                "preview": "still running task",
                "timestamp": 1700000300,
                "has_events": True,
                "failed": True,
                "is_running": True,
                "tokens": 0, "cost": 0.0, "steps": 0,
                "is_favorite": False, "work_dir": "",
                "model": "", "is_worktree": False,
                "is_parallel": False, "auto_commit_mode": False,
                "startTs": 1700000300000, "endTs": 0,
            },
        ])
        flags = page.evaluate(
            """
            () => {
              const row = document.querySelector('#history-list .sidebar-item');
              return {
                category: row.dataset.category,
                hasFailedDot: !!row.querySelector('.sidebar-item-failed'),
                hasRunningDot: !!row.querySelector('.sidebar-item-running'),
              };
            }
            """,
        )
        assert flags["category"] == "running", (
            f"running+failed row miscategorised: {flags['category']!r}"
        )
        assert not flags["hasFailedDot"], (
            "running task must not render the .sidebar-item-failed red dot"
        )
        assert flags["hasRunningDot"], (
            "running task must render the .sidebar-item-running green dot"
        )
    finally:
        context.close()


# --------------------------------------------------------------------------
# The rows of a real daemon, through its real page
# --------------------------------------------------------------------------

# The result a stopped task leaves in the database: the daemon lists it as failed.
_STOPPED = "Task stopped by user"
# The rows of the CHATS list that are not fillers, in order, with their markers.
_ROWS_JS = """() => Array.from(
  document.querySelectorAll('#history-list .sidebar-item')).map(row => ({
  text: row.querySelector('.sidebar-item-text').textContent,
  category: row.dataset.category,
  failed: !!row.querySelector('.sidebar-item-failed'),
  running: !!row.querySelector('.sidebar-item-running'),
})).filter(row => !row.text.startsWith('filler'))"""
# The failed marker of a row: its box, its drawing, whether its colour is
# the theme's failure red and a red at all (the theme names the shade: the
# red channel is over twice the others), whether it is painted, and its labels.
# The channels are read off a canvas: a red the theme mixes (color-mix) is
# written "color(srgb 0.73 0.24 0.26)", not "rgb(...)".
_CROSS_JS = """row => {
  const dot = row.querySelector('.sidebar-item-failed');
  const cs = getComputedStyle(dot);
  const paint = document.createElement('canvas').getContext('2d');
  paint.fillStyle = cs.backgroundColor;
  paint.fillRect(0, 0, 1, 1);
  const [r, g, b] = paint.getImageData(0, 0, 1, 1).data;
  const probe = document.createElement('span');
  probe.style.backgroundColor = 'var(--status-fail)';
  document.body.appendChild(probe);
  const red = getComputedStyle(probe).backgroundColor;
  probe.remove();
  return {
    size: [cs.width, cs.height],
    isCross: dot.classList.contains('status-cross'),
    masked: (cs.maskImage || cs.webkitMaskImage).includes('svg'),
    red: cs.backgroundColor === red && r > 2 * g && r > 2 * b,
    painted: cs.visibility === 'visible' && cs.display !== 'none' &&
      parseFloat(cs.opacity) > 0 && dot.offsetWidth > 0 && dot.offsetHeight > 0 &&
      dot.offsetParent !== null,
    tooltip: dot.dataset.tooltip,
    ariaLabel: dot.getAttribute('aria-label'),
  };
}"""
_CROSS = {
    "size": ["12px", "12px"], "isCross": True, "masked": True, "red": True, "painted": True,
    "tooltip": "Task failed", "ariaLabel": "Task failed",
}
_FAILING = {"text": "failing task", "category": "errors", "failed": True, "running": False}
_OLD_FAILING = {**_FAILING, "text": "old failing task"}
_FILTERS_JS = """() => ['hf-running', 'hf-errors', 'hf-completed'].map(
  id => document.getElementById(id).checked)"""


def _note_frames(sent: list[dict[str, Any]], received: list[str], socket: WebSocket) -> None:
    """Collect the commands the page sends over *socket* into *sent*, its daemon's frames
    into *received*."""
    socket.on("framesent", functools.partial(_note_sent_frame, sent))
    socket.on("framereceived", functools.partial(_note_received_frame, received))


def _note_sent_frame(sent: list[dict[str, Any]], payload: str | bytes) -> None:
    """Append the command in the frame *payload*, a JSON object, to *sent*."""
    if isinstance(payload, str):
        sent.append(json.loads(payload))


def _note_received_frame(received: list[str], payload: str | bytes) -> None:
    """Append the frames a daemon sent in *payload*, when it is text, to *received*: the
    frame itself, or each frame of a bundle (the page says ``bundle`` in its ``auth``)."""
    if isinstance(payload, str):
        received.extend(str(frame) for frame in bundle_frames(payload))


def _is_focus_request(frame: str) -> bool:
    """Whether *frame*, sent by a daemon, is its ``focusInput`` (a short JSON object)."""
    return (
        len(frame) < 200 and frame.startswith("{")
        and json.loads(frame).get("type") == "focusInput"
    )


def _seeded_rows() -> list[dict[str, Any]]:
    """The daemon's tasks, oldest first: one more than fills two pages of the list.

    A page is 50 rows.  The stopped task of long ago is the list's
    last row, on its second page; the first page holds the running
    task, the task stopped a moment ago and a successful one.
    """
    now = time.time()
    old = {"chat_id": "old-fail", "task": "old failing task", "result": _STOPPED,
           "timestamp": now - 9000}
    fillers = [{"chat_id": f"filler-{n:02d}", "task": f"filler {n:02d}", "result": "done",
                "timestamp": now - 8000 + n} for n in range(50)]
    return [
        old,
        *fillers,
        {"chat_id": "ok", "task": "successful task", "result": "done", "timestamp": now - 300},
        {"chat_id": "fail", "task": "failing task", "result": _STOPPED, "timestamp": now - 200},
        {"chat_id": "run", "task": "running task", "running": True, "timestamp": now - 100},
    ]


@pytest.fixture
def daemon_browser(_browser: Browser) -> Iterator[Browser]:
    """A Chromium for a daemon's own page, launched by the module's Playwright driver.

    The daemon's certificate is self-signed: without
    ``--ignore-certificate-errors`` Chromium restarts each request on
    the certificate and gives up on some (see the ``browser`` fixture
    of ``remote_static_page.py``).  The driver of ``_browser`` launches
    it, because a thread runs one Playwright driver at a time.
    """
    chromium = _browser.browser_type.launch(args=["--ignore-certificate-errors"])
    try:
        yield chromium
    finally:
        chromium.close()


def _finish_when_released(release: threading.Event, _request: dict[str, Any]) -> dict[str, Any]:
    """The stand-in model's answer to every request: ``finish``, once *release* is set.

    It waits a minute at most, so a test that never sets the event
    keeps no request open for longer.
    """
    release.wait(60)
    return finish_response("done")


@pytest.fixture
def held_model() -> Iterator[tuple[str, threading.Event]]:
    """A stand-in model server that ends a task in one step, once the test says so.

    Yields:
        Its address, for :func:`daemon_page`, and the event that lets it
        answer: a task a page starts on it runs until the event is set.
    """
    release = threading.Event()
    server = StandInModelServer(functools.partial(_finish_when_released, release))
    try:
        yield server.url, release
    finally:
        release.set()
        server.stop()


SUBAGENT_TASK = "held sub-agent"
"""How the task of every sub-agent a :class:`SubagentModel` starts begins: ``held sub-agent 1``,
``held sub-agent 2`` ...  A live sub-agent tab is titled so."""

SUBAGENT_PARENT = "fa" * 16
"""The task id of the parent task of :func:`subagent_seed`."""

_FAN_OUT = re.compile(r"start (\d+) sub-agents?")
"""The words a task text starts with to make a :class:`SubagentModel` start sub-agents."""

_SUBAGENT_TABS_JS = """parent => window._testApi.openTabs()
  .filter(tab => tab.isSubagentTab && tab.rootId === parent)
  .map(tab => ({id: tab.id, title: tab.title, running: tab.isRunning}))"""


def _own_task(request: dict[str, Any]) -> str:
    """The task that the run making the model call *request* works on.

    A run's first user message ends with its own task, under the last
    ``# Task`` heading; the earlier tasks of its chat stand above it,
    which for a sub-agent include its parent's.  The daemon's progress
    helper quotes the parent's task inside its own, so a task is told
    by how it starts.
    """
    messages = request.get("messages", [])
    prompt = next((str(m.get("content")) for m in messages if m.get("role") == "user"), "")
    return prompt.rsplit("# Task", 1)[-1].partition("\n")[2].strip()


def subagents_asked(request: dict[str, Any]) -> int:
    """How many sub-agents a :class:`SubagentModel` starts in answer to the model call *request*.

    ``N`` for the first call of a task whose text starts with ``start
    N sub-agents``; 0 for every other call: that task's later ones, a
    sub-agent's and those of the daemon's own progress helper.  A
    module that holds the fan-out back (one more event before
    :meth:`SubagentModel.answer`) tells the call to hold by it.
    """
    asked = _FAN_OUT.match(_own_task(request))
    answered = any(message.get("role") == "tool" for message in request.get("messages", []))
    return int(asked.group(1)) if asked and not answered else 0


class SubagentModel:
    """The answers of a stand-in model on which a task starts sub-agents that run until released.

    * The first model call of a task whose text starts with ``start N
      sub-agents`` is answered with ``run_parallel`` of N tasks,
      ``held sub-agent 1`` to ``held sub-agent N`` (:data:`SUBAGENT_TASK`).
      The daemon runs each as a sub-agent of the task, in the task's
      chat, and the task waits for them.
    * A sub-agent's call is answered with ``finish`` once
      :attr:`release` is set (it waits a minute at most).
    * Every other call is answered with ``finish`` at once: the task's
      next call, after its sub-agents, and the calls of the progress
      helper that a daemon starts by itself for every running task a
      page shows (``kiss.server.task_update``, the ``/eta`` agent).
      That helper is a sub-agent of the task too, with a tab of its
      own that opens and closes within the task's first second.  The
      fan-out waits for the helper's call (ten seconds at most, for a
      page that asks for no progress), so the helper's tab opens
      before the held sub-agents' tabs and no later.
    """

    def __init__(self) -> None:
        self.release = threading.Event()
        self._helper_called = threading.Event()

    def answer(self, request: dict[str, Any]) -> dict[str, Any]:
        """Answer the model call *request* with the one tool call described above."""
        if _own_task(request).startswith(SUBAGENT_TASK):
            self.release.wait(60)
            return finish_response("sub-agent done")
        count = subagents_asked(request)
        if not count:
            self._helper_called.set()
            return finish_response("done")
        self._helper_called.wait(10)
        tasks = [f"{SUBAGENT_TASK} {number}" for number in range(1, count + 1)]
        return tool_call_response("run_parallel", {"tasks": json.dumps(tasks)})


@pytest.fixture
def subagent_model() -> Iterator[tuple[str, threading.Event]]:
    """A stand-in model server (:class:`SubagentModel`) for tasks that start sub-agents.

    Yields:
        Its address, for :func:`daemon_page`, and the event that lets
        the sub-agents finish: the sub-agents that :func:`start_subagents`
        starts run, with their tabs open, until the event is set.  Each
        then ends (the daemon sends ``result`` to its tab, then
        ``subagentDone``, on which the page closes the tab), and the
        parent task ends after them (``tool_result``, ``result``,
        ``task_done``, ``status`` with ``running: false``).
    """
    model = SubagentModel()
    server = StandInModelServer(model.answer)
    try:
        yield server.url, model.release
    finally:
        model.release.set()
        server.stop()


def _subagent_number(tab: dict[str, Any]) -> int:
    """The number that ends the title of the sub-agent tab *tab* (``held sub-agent 2``: 2)."""
    return int(tab["title"].rsplit(" ", 1)[-1])


def start_subagents(page: Page, count: int = 1, timeout: float = 2 * DAEMON_S) -> list[str]:
    """Start a task in *page* that starts *count* sub-agents; return their tabs' ids once shown.

    The page is one of a daemon whose model is a :class:`SubagentModel`
    (:func:`subagent_model`).  The task ``start <count> sub-agents`` is
    typed into the composer of the tab on screen, which becomes the
    parent's tab and stays on screen.  What the page gets from the
    daemon, in this order:

    1. For the parent's tab ``status`` with ``running: true``, then its
       live events (``prompt``, ``tool_call`` of ``run_parallel`` ...).
    2. For the daemon's progress helper (see :class:`SubagentModel`)
       what a sub-agent gets, 3 and 4 below, and its ``subagentDone``
       when it ends: one more sub-agent tab, titled ``What has this
       task done so far...``, that closes by itself.
    3. Per sub-agent one ``new_tab`` (``task_id``, ``parent_tab_id``),
       sent once: the page opens the background tab
       ``<parent tab id>__sub_<task id>`` and asks for the sub-agent's
       replay (``resumeSession`` with ``taskId`` and ``tabId``).
    4. The daemon's answer, for every window alike: ``openSubagentTab``
       (``tab_id``, ``parent_tab_id``, ``description``, ``task_id``,
       ``parent_task_id``, no ``taskIndex``: the title has no number),
       ``status`` with ``running: true`` and ``task_events`` for the
       sub-agent's tab, then the sub-agent's live events.  With two
       windows open each gets the three once per window that asked.

    A window opened while the sub-agents run (:func:`open_window` on
    ``page.url``) gets no ``new_tab``: after the parent's ``status``
    and ``replay_deferred`` it gets per running sub-agent
    ``openSubagentTab`` with a ``taskIndex`` (its title has a number:
    ``2. held sub-agent 1``, the helper being the first sub-agent) and
    a ``replay_deferred`` for its tab, and ``subagentDone`` for the
    finished helper.  One opened after the task ended gets only a
    ``subagentDone`` per sub-agent.

    This returns once the sub-agent tabs of the parent are the *count*
    held ones, each titled by the daemon (``openSubagentTab`` arrived)
    and running, and the helper's tab is closed.  A tab is the element
    ``.chat-tab.subagent-tab[data-tab-id="<id>"]`` of the tab strip; a
    click on it puts the sub-agent's transcript on screen, and has the
    daemon run the helper for that sub-agent: a tab ``<sub-agent's tab
    id>__sub_<helper's task id>`` opens under it and closes within a
    second.  For the parent the helper runs again two minutes into the
    task at the earliest (``eta_aging.SHORTEST_FRESH_S``), or at once
    when the reader puts the parent's chat on screen in place of
    another one (``TaskUpdateRunner.poll``).  A test that does either
    waits for the strip it expects.

    Args:
        page: The daemon's page, an idle chat tab on screen.
        count: How many sub-agents the task starts.
        timeout: Seconds the daemon has to start the task, its helper
            and the sub-agents (:data:`DAEMON_S` for the task and as
            long again for what it starts: the model holds the
            fan-out back for the helper, ten seconds at most).

    Returns:
        The ids of the sub-agents' tabs, the tab of ``held sub-agent 1`` first.
    """
    parent = page.evaluate("window._testApi.getActiveTabId()")
    start_task(page, f"start {count} sub-agents")
    deadline = time.monotonic() + timeout
    while True:
        tabs = page.evaluate(_SUBAGENT_TABS_JS, parent)
        held = [tab for tab in tabs if tab["title"].startswith(SUBAGENT_TASK) and tab["running"]]
        if len(held) == len(tabs) == count:
            return [tab["id"] for tab in sorted(held, key=_subagent_number)]
        assert time.monotonic() < deadline, f"not {count} held sub-agent tabs: {tabs}"
        page.wait_for_timeout(50)


def subagent_seed(count: int = 1) -> list[dict[str, Any]]:
    """The seed rows of the chat ``fan-out``: a finished task and its *count* finished sub-agents.

    The parent, ``start sub-agents``, has the id :data:`SUBAGENT_PARENT`,
    the result ``done`` and one stored event, the text ``parent
    worked`` (a row without events is not replayed); sub-agent ``n`` is
    the task ``held sub-agent n`` with the id ``f"{n:032x}"``, the
    result ``sub-agent done`` and the event ``sub-agent n worked``,
    stored in the parent's chat under the parent's id (the
    ``parent_task_id`` seed key), as a daemon stores them.

    The Chats list shows one row, the parent's (``show_chats(page,
    1)``).  A click on it opens the chat in a new tab that takes the
    idle tab's place: the page sends ``resumeSession`` (``chatId``,
    ``tabId``, ``taskId``) and gets, for that tab, ``status`` with
    ``running: false`` and ``task_events`` (the parent's transcript,
    drawn compact: the task's panel with its events folded away), then
    per sub-agent one ``subagentDone`` (``tab_id`` ``<tab
    id>__sub_<task id>``, ``task_id``) and nothing else.  A daemon
    opens no tab for a finished sub-agent and sends no ``task_events``
    for one (``_open_persisted_subagent_tabs`` of ``server.py``): a
    sub-agent tab exists only while its sub-agent runs
    (:func:`start_subagents`).  A seed row cannot stand for a running
    sub-agent: held as ``running`` it is taken for the running task of
    the chat itself, and the chat opens on it.

    Args:
        count: How many sub-agents the parent started.

    Returns:
        The rows, the parent's first, for :func:`daemon_page`.
    """
    now = time.time()
    parent = {"chat_id": "fan-out", "task": "start sub-agents", "task_id": SUBAGENT_PARENT,
              "events": [{"type": "text", "text": "parent worked"}],
              "result": "done", "timestamp": now - 600}
    subagents = [
        {"chat_id": "fan-out", "task": f"{SUBAGENT_TASK} {number}", "task_id": f"{number:032x}",
         "events": [{"type": "text", "text": f"sub-agent {number} worked"}],
         "parent_task_id": SUBAGENT_PARENT, "result": "sub-agent done",
         "timestamp": now - 600 + number}
        for number in range(1, count + 1)
    ]
    return [parent, *subagents]


def open_window(
    browser: Browser, url: str, width: int, height: int
) -> tuple[Page, list[dict[str, Any]], list[str]]:
    """Open the page the daemon at *url* serves in a new window of *browser*, settled.

    A daemon answers the page's ``ready`` with ``focusInput``, and the
    page then puts the keyboard in its composer, at once and again 100
    and 300 ms later (``focusInputWithRetry`` of ``main.js``), while a
    second answer fills in the rows' machine names.  A test that acted
    in between would lose the focus it has just set, and the tooltip
    that focus hides.  The window is handed over once those timers
    have run: 300 ms on the page's clock after the daemon's answer.

    Returns:
        The page, the commands it has sent its daemon and the text
        frames the daemon has sent it (both lists grow).  The caller
        closes the page.
    """
    page = browser.new_page(ignore_https_errors=True, viewport={"width": width, "height": height})
    sent: list[dict[str, Any]] = []
    received: list[str] = []
    page.on("websocket", functools.partial(_note_frames, sent, received))
    try:
        goto_retrying_network_change(page, url)
        # The daemon's first answer to this window: often the first of a daemon just started.
        deadline = time.monotonic() + DAEMON_S
        while not any(map(_is_focus_request, received)):
            assert time.monotonic() < deadline, "the daemon sent the page no focusInput"
            page.wait_for_timeout(20)
        page.evaluate("() => new Promise(resolve => setTimeout(resolve, 300))")
    except BaseException:
        page.close()
        raise
    return page, sent, received


@contextlib.contextmanager
def daemon_window(
    browser: Browser, home: Path, seed: list[dict[str, Any]], *,
    model_url: str = "", width: int = 1400, height: int = 900,
) -> Iterator[tuple[Page, list[dict[str, Any]], list[str]]]:
    """Start a daemon that holds the tasks of *seed* and open its own page in *browser*.

    The daemon runs in a process of its own (``start_remote_daemon``) as
    a release does, without the cron scheduler and with every vendor's
    key of this environment blank: a task its page starts runs on the
    stand-in model server at *model_url* (:func:`held_model`), which
    the daemon's home registers as its default model, and reaches no
    vendor when there is none.  The page is the one the daemon serves,
    in a window of *width* x *height*, settled (:func:`open_window`): at
    a desktop width it docks its CHATS panel and asks the daemon for
    its first rows.

    Args:
        browser: A Chromium that accepts the daemon's certificate (:func:`daemon_browser`).
        home: The daemon's home, a directory of the test's own.
        seed: The rows of its history (``start_remote_daemon``).
        model_url: The address of the model server its tasks run on.
        width: The width of the page's window.
        height: The height of the page's window.

    Yields:
        The daemon's page, the commands the page has sent the daemon
        and the text frames the daemon has sent the page (both lists
        grow; :func:`await_frame` reads the second).  The page is
        closed and the daemon stopped when the block ends, however it
        ends.
    """
    home.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {}
    if model_url:
        register_model(home, model_url)
        config = {"last_model": _MODEL, "classify_tasks": False, "auto_commit_mode": False,
                  "max_budget": 100}
    keys = {name: "" for name in os.environ if name.endswith("_API_KEY")}
    daemon = start_remote_daemon(
        home, scheduler=False, seed=seed, config=config,
        env={**keys, "HOME": str(home), "KISS_SINGULARITY": "0"},
    )
    try:
        page, sent, received = open_window(browser, daemon.url, width, height)
        try:
            if model_url:
                # The daemon has answered: the page names the stand-in as its model.  The
                # answer is among the first of a daemon just started (DAEMON_S).
                expect(page.locator("#model-name")).to_contain_text(
                    _MODEL, timeout=DAEMON_S * 1000)
            yield page, sent, received
        finally:
            page.close()
    finally:
        daemon.stop()


@contextlib.contextmanager
def daemon_page(
    browser: Browser, home: Path, seed: list[dict[str, Any]], *,
    model_url: str = "", width: int = 1400, height: int = 900,
) -> Iterator[tuple[Page, list[dict[str, Any]]]]:
    """Like :func:`daemon_window`, for a test that reads no frame of the daemon's.

    Yields:
        The daemon's page and the commands the page has sent the daemon
        (the list grows).  The page is closed and the daemon stopped
        when the block ends.
    """
    with daemon_window(
        browser, home, seed, model_url=model_url, width=width, height=height
    ) as (page, sent, _received):
        yield page, sent


def start_task(page: Page, text: str) -> None:
    """Type *text* into the composer of *page* and send it, as a reader starts a task."""
    page.click("#task-input")
    page.keyboard.type(text)
    page.keyboard.press("Enter")


def show_chats(page: Page, rows: int) -> None:
    """Have *page* show its CHATS list with its *rows* task rows, every chat unfolded.

    A window at least 900 px wide docks the list by itself; a narrower
    one keeps it in a drawer that the "Show or hide chats" button opens.
    The chats, folded as the page draws them, are unfolded through
    their chevrons so that the task rows lay out.

    The drawer slides in for 200 ms, and inside it the rows glide to
    their places while their chats fade in (main.js settleHistoryRows):
    the rows may be there before any of it rests.  The page is handed
    over at rest (a spinner turns for ever and is not waited for), for
    a test measures the list, and Playwright tries a click on
    a row that still moves again, and from its fourth try on it first
    scrolls the row to the start of the list (its retries cycle through
    the alignments of ``scrollIntoView``), which moves the list by the
    day label over its first chat.  The scroll's event reaches the page
    after the click, and a row menu the click opened closes on it.

    The rows have :data:`PAGE_MS` to show, as the rows of an injected
    ``history`` event had on the static page: they are rows the daemon
    holds when this is called, which it lists at once.  A test whose
    step adds a row (a task it starts) waits for the daemon's word of
    it first (:func:`await_frame`).
    """
    if not page.evaluate("matchMedia('(min-width: 900px)').matches"):
        page.click("#menu-btn")
    expect(page.locator("#history-list .sidebar-item")).to_have_count(rows, timeout=PAGE_MS)
    page.locator("#history-list .history-chat-group.collapsed .history-chat-collapse").evaluate_all(
        "chevrons => chevrons.forEach(chevron => chevron.click())"
    )
    page.wait_for_function(
        "() => !document.getElementById('sidebar').getAnimations({subtree: true})"
        ".some(moving => moving.effect.getComputedTiming().iterations !== Infinity)",
        timeout=PAGE_MS,
    )


def sent_so_far(page: Page, sent: list[dict[str, Any]]) -> int:
    """Return how many commands *page* has sent its daemon by now (*sent* of :func:`daemon_page`).

    Playwright reports the frames in order with the answer to the round
    trip made here, so every frame the page sent before is counted.
    """
    page.evaluate("0")
    return len(sent)


def received_so_far(page: Page, received: list[str]) -> int:
    """Return how many frames the daemon has sent *page* by now (*received* of its window).

    As :func:`sent_so_far`: a frame the browser got before the round
    trip made here is counted.  The count is where :func:`await_frame`
    starts reading for a frame that a later step brings.
    """
    page.evaluate("0")
    return len(received)


def await_frame(
    page: Page, received: list[str], kind: str, after: int = 0, *,
    where: Callable[[dict[str, Any]], bool] | None = None, **fields: Any,
) -> dict[str, Any]:
    """Wait until the daemon has sent *page* an event of type *kind* with *fields*; return it.

    This is the point at which a step of the daemon's has reached the
    browser: the frame is one the browser's socket received
    (Playwright's ``framereceived``), whatever the page makes of it.
    The daemon has :data:`DAEMON_S` to send it; a test then gives the
    page :data:`PAGE_MS` to show what the frame says, or watches for
    half a second that the page does not do what the frame must not
    make it do, as the static-page suites did after injecting the
    event.

    Args:
        page: The window the frame is for.
        received: The frames its daemon has sent it (:func:`daemon_window`, :func:`open_window`).
        kind: The event's ``type``.
        after: How many of *received* to skip, the frames of earlier
            steps (:func:`received_so_far`).
        where: What else must hold of the event (a ``history`` that
            lists a given row), when its keys alone do not tell.
        fields: Keys of the event and the values they must have.

    Returns:
        The first such event.
    """
    deadline = time.monotonic() + DAEMON_S
    seen = after
    while True:
        while seen < len(received):
            frame = received[seen]
            seen += 1
            if f'"{kind}"' not in frame:
                continue
            event = json.loads(frame)
            if (
                isinstance(event, dict) and event.get("type") == kind
                and all(event.get(key) == value for key, value in fields.items())
                and (where is None or where(event))
            ):
                return event
        assert time.monotonic() < deadline, (
            f"the daemon sent the page no {kind} with {fields}"
            + (f" and {where}" if where else "")
        )
        page.wait_for_timeout(20)


def unfold_chat(page: Page, chat_id: str) -> Locator:
    """Unfold the chat *chat_id* of the CHATS list by its chevron; return the chat's panel.

    A chat's rows sit folded under its header as the page draws them.
    The chat is one the list shows when this is called.
    """
    group = page.locator(f'#history-list .history-chat-group[data-chat-id="{chat_id}"]')
    group.locator(".history-chat-header > .history-chat-collapse").click(timeout=PAGE_MS)
    return group


def test_a_real_daemons_failed_rows_are_listed_paged_searched_and_filtered(
    daemon_browser: Browser, tmp_path: Path
) -> None:
    """A daemon's stopped tasks carry the red cross wherever its page lists them.

    The rows are the daemon's own: it holds one task as running, two
    stopped ones and 51 that succeeded.  The first page of the CHATS
    list marks each by its state, with the default filters; the wheel
    at the list's end fetches the second page, whose last row is the
    old stopped task; the search box asks the daemon for the two
    stopped tasks and shows both crosses; and the menu's "Errored"
    line hides them, leaving the empty-filter line, and shows them again.
    """
    with daemon_window(daemon_browser, tmp_path / "daemon", _seeded_rows()) as (
        page, sent, received
    ):
        rows = page.locator("#history-list .sidebar-item")
        # Each page of the list is awaited as a frame of the daemon's, then shown in time.
        await_frame(page, received, "history", offset=0)
        expect(rows).to_have_count(50, timeout=PAGE_MS)
        assert page.evaluate(_FILTERS_JS) == [True, True, True]
        assert page.evaluate(_ROWS_JS) == [
            {"text": "running task", "category": "running", "failed": False, "running": True},
            _FAILING,
            {"text": "successful task", "category": "completed", "failed": False,
             "running": False},
        ]
        assert unfold_chat(page, "fail").locator(".sidebar-item").evaluate(_CROSS_JS) == _CROSS

        seen = received_so_far(page, received)
        page.locator("#history-list").hover()
        page.mouse.wheel(0, 100000)
        await_frame(page, received, "history", seen, offset=50)
        expect(rows).to_have_count(54, timeout=PAGE_MS)
        asked = [frame for frame in sent if frame["type"] == "getHistory"]
        assert [frame["offset"] for frame in asked if not frame["query"]].count(50) == 1, asked
        assert page.evaluate(_ROWS_JS)[-1] == _OLD_FAILING
        # The page appended holds a chat like the first: unfolded, its row shows the cross.
        older = unfold_chat(page, "old-fail")
        assert older.locator(".sidebar-item").evaluate(_CROSS_JS) == _CROSS

        seen = received_so_far(page, received)
        page.fill("#history-search", "failing")
        await_frame(page, received, "history", seen, offset=0)
        expect(rows).to_have_count(2, timeout=PAGE_MS)
        searched = [frame for frame in sent if frame.get("query") == "failing"]
        assert [frame["offset"] for frame in searched] == [0], searched
        assert page.evaluate(_ROWS_JS) == [_FAILING, _OLD_FAILING]
        assert rows.evaluate_all(f"rows => rows.map({_CROSS_JS})") == [_CROSS, _CROSS]

        page.locator("#history-filter-btn").click()
        page.locator('#history-filter-menu .fg-row[data-fg="status"]').click()
        errored = page.locator('#fg-status .fg-option[data-for="hf-errors"]')
        errored.click()
        empty = page.locator("#history-list .sidebar-empty-filter")
        expect(empty).to_have_text("No tasks match the filter")
        expect(empty).to_be_visible()
        expect(rows.first).to_be_hidden()
        expect(rows.last).to_be_hidden()
        errored.click()
        expect(rows.first).to_be_visible()
        expect(rows.last).to_be_visible()
        expect(empty).to_be_hidden()


def test_failed_cross_is_centered_middle_left_in_history_task_panel(
    daemon_browser: Browser, tmp_path: Path
) -> None:
    """At a narrow viewport the failed marker must remain at the
    middle-left of the task panel's line of text.

    The History sidebar renders each task as one line: its status
    marker, then its title, cut with an ellipsis.  The red failed
    marker should stay on the left edge, vertically centered on that
    line.  The row is a stopped task of a daemon, in the drawer of the
    daemon's page 180 px wide.
    """
    seed = [{"chat_id": "fail", "task": "a deliberately long failing history task title",
             "result": _STOPPED, "timestamp": time.time() - 100}]
    with daemon_page(
        daemon_browser, tmp_path / "daemon", seed, width=180, height=900
    ) as (page, _sent):
        show_chats(page, 1)
        geometry = page.evaluate(
            """
            () => {
              const row = document.querySelector('#history-list .sidebar-item');
              const dot = row.querySelector('.sidebar-item-failed');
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
