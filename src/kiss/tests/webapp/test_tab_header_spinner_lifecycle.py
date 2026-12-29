# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end check of the chat tab HEADER spinner, on a real daemon's page.

Rule under test: while a task in a chat runs, the tab of that chat
shows a spinner in its header, and the spinner disappears the moment
the task finishes -- whether it finished, failed, errored or was
stopped, and whether the chat is the one on screen or a background one.

The header is the chat's entry on the strip ``#tab-list`` drawn by
``media/main.js``: the chat on screen plus its sub-agent tabs
(``.chat-tab-spinner.status-spinner`` built by ``buildTabElement`` for
``renderTabBar``).  There is no row of chat tabs: a background chat is
not drawn at all (its state lives in the ``tabs`` array, read here
through ``window._testApi.openTabs()``), and the strip is hidden while
the chat on screen has no sub-agent.

Every case runs in a window of a real daemon, at a phone's width (the
stacked layout) and at a desktop's (``body.remote-desktop``), and every
message the page gets is the daemon's own:

* A daemon starts a progress helper, a sub-agent, for every running
  task.  The stand-in model (``held_runs``) keeps the helper's call
  open, so the helper's tab stands beside the chat's and the header is
  displayed while the task runs.
* The task ends as its case says: the model answers ``finish`` with
  success (``task_done``, ``success: true``) or without
  (``success: false``); the command ``/boom`` of the daemon's home
  raises in its ``tools()`` hook, inside the agent's run, which the
  daemon reports as ``task_error`` (``_run_task_inner`` in
  ``server/task_runner.py``); or Stop is pressed (``task_stopped``).
* The daemon sends that terminal event FOLLOWED by
  ``status running:false``.  Each of the two must drop the spinner on
  its own, so the window's connection runs over a line that stops the
  daemon's frames behind the terminal event: the header is asserted
  with the terminal event alone, and again once the status has come.
* A run that fails before its agent loop ends with a failed ``result``
  and ``status running:false`` and NO terminal event
  (``_broadcast_early_failure``, called by ``_run_task_as_sender``):
  the command ``/bad`` raises in its ``settings()`` hook, which the
  daemon calls while it sets the run up.  That is the status-only end.
* A background chat is one the reader left with "New chat"; they go
  back to it through the CHATS list.  A task that starts in a chat
  ALREADY left is started in that chat from the daemon's other window:
  the daemon's ``status running:true`` is then all that tells the page.

Two things stay on the static page (``_open_history_page`` /
``_open_remote_page``), where the messages are posted as a daemon sends
them, as before these tests ran on a daemon:

* A daemon's page always loads ``remote-codex.css`` (``web_server.py``
  links it for every page it serves), so no daemon shows the strip
  under ``main.css`` alone, the styling of the VS Code sidebar.  That
  surface keeps its ``test_sidebar_*`` cases: the chat on screen, a
  chat already in the background when its ``status`` comes, and the
  status-only end.
* A BARE ``status running:false``, with no ``result`` and no terminal
  event before it, for a tab that shows a running task.  Every end of a
  run that a daemon broadcasts carries a ``result`` or a terminal event
  first (the ``/bad`` runs above: a failed ``result``).  The bare
  status is a daemon's answer to a ``run`` it refuses (``_refuse_run``
  of ``server/commands.py``), and the one refusal these tests could
  reach from the page, a pasted prompt over the daemon's 1,000,000
  bytes, did not leave the tab running in the page for the status to
  lower.  ``test_sidebar_status_only_end_drops_spinner`` and
  ``test_remote_webapp_status_only_end_drops_spinner`` hold it.
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Browser, BrowserContext, Page, expect

from kiss.tests.webapp.test_history_failed_red_cross import (
    PAGE_MS,
    _open_history_page,
    _open_remote_page,
    await_frame,
    daemon_browser,  # noqa: F401
    daemon_window,
    start_task,
)
from kiss.tests.webapp.test_tab_status_icons import (
    _announces_subagent_of,
    _frame_stopped_behind,
    _HeldRuns,
    _Line,
    _lined_window,
    _passed_frame,
    held_runs,  # noqa: F401
)
from kiss.tests.webapp.test_tab_switch_race_regression import (
    active_tab,
    open_new_chat,
    show_chat,
    tab_record,
    wait_for_tab,
)

_ENDS = ["done", "failed", "error", "stopped"]
_TASKS = {
    "done": "end well",
    "failed": "end badly",
    "error": "/boom go",
    "stopped": "run until stopped",
}
"""The task of each end: what ``held_runs`` and the daemon's commands make of its text."""
_TERMINAL_EVENTS: dict[str, dict[str, Any]] = {
    "done": {"type": "task_done", "success": True},
    "failed": {"type": "task_done", "success": False},
    "error": {"type": "task_error"},
    "stopped": {"type": "task_stopped"},
}
"""The terminal event a daemon sends for each end."""
_WIDTHS = pytest.mark.parametrize("width", [480, 1400], ids=["phone", "desktop"])

_FAILING_COMMAND = '''
"""A command of the test's daemon that fails in its hook ``{hook}`` when the test says."""

import os
import time
from pathlib import Path

from kiss.agents.seas.base.base_sea import BaseSea


class Sea(BaseSea):
    """Fail in ``{hook}`` once the gate file stands in the daemon's home (a minute at most)."""

    def {hook}(self, value):
        """Wait for the gate file, then raise."""
        gate = Path(os.environ["KISS_HOME"]) / "{name}-gate"
        deadline = time.monotonic() + 60
        while not gate.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        raise RuntimeError("{name} failed")
'''

_HEADER_PROBE = """
(tabId) => {
  const tab = document.querySelector(
    '#tab-list .chat-tab[data-tab-id=' + JSON.stringify(tabId) + ']');
  if (!tab) return {error: 'no tab ' + tabId};
  const spinner = tab.querySelector('.chat-tab-spinner');
  const bar = document.getElementById('tab-bar');
  const out = {
    bodyClass: document.body.className,
    tabVisible: tab.offsetWidth > 0 && tab.offsetHeight > 0,
    barDisplay: getComputedStyle(bar).display,
    spinner: null,
    tick: tab.querySelector('.chat-tab-ok') !== null,
    cross: tab.querySelector('.chat-tab-fail') !== null,
    stopped: tab.querySelector('.chat-tab-stopped') !== null,
  };
  if (spinner) {
    const cs = getComputedStyle(spinner);
    out.spinner = {
      classes: spinner.className,
      visible: spinner.offsetWidth > 0 && spinner.offsetHeight > 0,
      animationName: cs.animationName,
      animationIterationCount: cs.animationIterationCount,
      animationPlayState: cs.animationPlayState,
    };
  }
  return out;
}
"""

# Whether the strip is displayed with the entry *tabId* laid out in it.
_STRIP_SHOWN_JS = """tabId => {
  const tab = document.querySelector(
    '#tab-list .chat-tab[data-tab-id=' + JSON.stringify(tabId) + ']');
  return getComputedStyle(document.getElementById('tab-bar')).display !== 'none'
    && !!tab && tab.offsetWidth > 0 && tab.offsetHeight > 0;
}"""

# Whether the page is laid out as the daemon's page is at a desktop's width, or at a phone's.
_LAYOUT_JS = """desktop => {
  const classes = document.body.classList;
  return classes.contains('remote-chat') && classes.contains('remote-desktop') === desktop;
}"""


def _gate(home: Path, name: str) -> Path:
    """The file in the daemon's *home* that lets its command *name* fail once it stands."""
    return home / f"{name}-gate"


def _home_with_commands(tmp_path: Path) -> Path:
    """Make the home of a daemon that knows the commands ``/boom`` and ``/bad``.

    Both wait for their gate file (:func:`_gate`) and then raise:
    ``/boom`` in ``tools()``, which the agent calls inside its run (the
    daemon ends the task with ``task_error``), ``/bad`` in
    ``settings()``, which the daemon calls while it sets the run up
    (the run ends with a failed result and ``status running:false``).
    """
    home = tmp_path / "home"
    commands = home / "seas"
    for name, hook in (("boom", "tools"), ("bad", "settings")):
        folder = commands / name
        folder.mkdir(parents=True)
        (folder / f"{name}_sea.py").write_text(_FAILING_COMMAND.format(hook=hook, name=name))
    (home / "SEAS.md").write_text(f"{commands}\n")
    return home


@contextlib.contextmanager
def _windows(
    browser: Browser, home: Path, model_url: str, width: int
) -> Iterator[tuple[Page, _Line, Page, list[str]]]:
    """Start a daemon in *home* and open two windows of it, *width* px wide.

    Yields:
        The window under test, whose connection runs over a line that
        can stop the daemon's frames; that line; the daemon's other
        window; and the frames the daemon has sent that one.  The first
        is laid out for its width: stacked below 900 px,
        ``remote-desktop`` from there on.
    """
    first_window = daemon_window(browser, home, [], model_url=model_url, width=width, height=900)
    with first_window as (other, _sent, received), _lined_window(browser, other) as (page, line):
        page.set_viewport_size({"width": width, "height": 900})
        # The page lays itself out for its width by itself: no frame of the daemon's is due.
        page.wait_for_function(_LAYOUT_JS, arg=width >= 900, timeout=PAGE_MS)
        yield page, line, other, received


def _header(page: Page, tab_id: str) -> dict[str, Any]:
    """The strip entry of *tab_id*: it must be in the group on screen."""
    probe = dict(page.evaluate(_HEADER_PROBE, tab_id))
    assert "error" not in probe, probe
    return probe


def _shown_header(page: Page, tab_id: str) -> dict[str, Any]:
    """The strip entry of *tab_id*, which must be displayed, and the strip with it."""
    header = _header(page, tab_id)
    assert header["barDisplay"] != "none", header
    assert header["tabVisible"], header
    return header


def _running(page: Page, tab_id: str) -> bool:
    """The page's running flag for *tab_id* (``openTabs()``), the
    state a background chat -- drawn nowhere -- carries."""
    return bool(tab_record(page, tab_id)["isRunning"])


def _is_terminal(tab_id: str, frame: dict[str, Any]) -> bool:
    """Whether *frame* is the terminal event of a task of the tab *tab_id*."""
    return (
        frame.get("type") in ("task_done", "task_error", "task_stopped")
        and frame.get("tabId") == tab_id
    )


def _is_status_off(tab_id: str, frame: dict[str, Any]) -> bool:
    """Whether *frame* is the ``status running:false`` that ends a run of the tab *tab_id*."""
    return (
        frame.get("type") == "status"
        and frame.get("tabId") == tab_id
        and frame.get("running") is False
    )


def _is_status_on(tab_id: str, frame: dict[str, Any]) -> bool:
    """Whether *frame* is a ``status running:true`` of the tab *tab_id*."""
    return (
        frame.get("type") == "status"
        and frame.get("tabId") == tab_id
        and frame.get("running") is True
    )


def _names_task_of(tab_id: str, frame: dict[str, Any]) -> bool:
    """Whether *frame* is the ``task_settings`` of a task of the tab *tab_id*.

    A daemon sends it once the task is on record (``ChatSorcarAgent.run``
    publishes it after the task's row is allocated); its first
    ``status running:true`` of the tab comes before, while the run is
    still being set up.
    """
    return frame.get("type") == "task_settings" and frame.get("tabId") == tab_id


def _listed_as_running(page: Page, title: str) -> None:
    """Return once the CHATS list of *page* marks the chat titled *title* as running.

    A chat's mark is that of its last task, the one a click on the chat
    opens (``updateHistoryGroupLastTask`` in ``main.js``): the list then
    names the task that runs as the chat's last.  The list is one the
    daemon has been asked for with that task on record, so the page has
    ``PAGE_MS``; a phone keeps it in its closed drawer.
    """
    chat = page.locator("#history-list .history-chat-header", has_text=title)
    expect(chat.locator(".history-chat-status.sidebar-item-running")).to_have_count(
        1, timeout=PAGE_MS,
    )


def _start(page: Page, line: _Line, tab_id: str, text: str, helper: bool = True) -> None:
    """Start the task *text* in *tab_id*, the chat on screen; return once it runs in sight.

    The page then knows that the task runs and displays the strip (a
    sub-agent's tab stands beside the chat's, which stays the tab on
    screen).  The frames of earlier runs are forgotten:
    ``line.passed`` holds this run's alone.

    The daemon's part is waited for on the line (``_passed_frame``, the
    daemon's bound): its ``status running:true`` of the tab and, with
    *helper*, the ``openSubagentTab`` of the run's progress helper (a
    run of ``/bad`` starts none: an earlier run's stands).  The page's
    part, what it makes of those frames, has ``PAGE_MS``.
    """
    line.passed.clear()
    start_task(page, text)
    _passed_frame(page, line, functools.partial(_is_status_on, tab_id))
    wait_for_tab(page, tab_id, True)
    if helper:
        _passed_frame(page, line, functools.partial(_announces_subagent_of, tab_id))
    page.wait_for_function(_STRIP_SHOWN_JS, arg=tab_id, timeout=PAGE_MS)
    assert active_tab(page) == tab_id


def _shown_in_other(other: Page, received: list[str], tab_id: str) -> None:
    """Return once the daemon's *other* window shows the chat of *tab_id*, whose task runs.

    A window follows the task a daemon tells it of while nobody has
    taken it over: the daemon's ``status running:true`` of the tab is
    waited for among *received* (``await_frame``, the daemon's bound),
    the page's switch has ``PAGE_MS``.
    """
    await_frame(other, received, "status", tabId=tab_id, running=True)
    other.wait_for_function(
        "id => window._testApi.getActiveTabId() === id", arg=tab_id, timeout=PAGE_MS,
    )


def _end(how: str, model: _HeldRuns, home: Path, window: Page) -> None:
    """Have the running task end as *how* says; a stop is pressed in *window*."""
    if how == "done":
        model.end_well.set()
    elif how == "failed":
        model.end_badly.set()
    elif how == "error":
        _gate(home, "boom").write_text("fail now")
    else:
        window.click("#stop-btn")


def _terminal_event(page: Page, line: _Line, tab_id: str, how: str) -> None:
    """Return once *page* has read the terminal event for *how*, and NOT the status behind it."""
    frame = _frame_stopped_behind(page, line)
    expected = _TERMINAL_EVENTS[how]
    assert {key: frame.get(key) for key in expected} == expected, frame
    assert not any(_is_status_off(tab_id, passed) for passed in line.passed), line.passed


def _status_off(page: Page, line: _Line, tab_id: str) -> None:
    """Let the line flow; return once *page* has read the ``status running:false`` of the run."""
    line.flow()
    _passed_frame(page, line, functools.partial(_is_status_off, tab_id))


def _assert_spinning(header: dict[str, Any]) -> None:
    """The header shows the spinner, turning, and no verdict icon."""
    sp = header["spinner"]
    assert sp is not None, f"running task must show the header spinner: {header}"
    assert "status-spinner" in sp["classes"].split(), sp
    assert sp["visible"], sp
    assert sp["animationName"] == "status-spin", sp
    assert sp["animationIterationCount"] == "infinite", sp
    assert sp["animationPlayState"] == "running", sp
    assert not header["tick"] and not header["cross"], header


def _assert_idle(header: dict[str, Any]) -> None:
    """The header shows no spinner."""
    assert header["spinner"] is None, f"finished task must drop the spinner: {header}"


def _assert_verdict(header: dict[str, Any], how: str) -> None:
    """The icon that replaces the spinner matches the outcome: a task
    the user stopped neither succeeded nor failed."""
    _assert_idle(header)
    assert header["tick"] == (how == "done"), header
    assert header["cross"] == (how in ("failed", "error")), header
    assert header["stopped"] == (how == "stopped"), header


@_WIDTHS
@pytest.mark.parametrize("how", _ENDS)
def test_active_tab_spinner_until_task_ends(
    daemon_browser: Browser,  # noqa: F811
    held_runs: tuple[str, _HeldRuns],  # noqa: F811
    tmp_path: Path,
    how: str,
    width: int,
) -> None:
    """The header of the chat on screen spins from the task's start until the task ends in
    any way: gone with the terminal event alone, still gone after the trailing status, the
    verdict icon in its place both times."""
    model_url, model = held_runs
    home = _home_with_commands(tmp_path)
    with _windows(daemon_browser, home, model_url, width) as (page, line, _other, _received):
        tab_id = active_tab(page)
        _assert_idle(_header(page, tab_id))
        _start(page, line, tab_id, _TASKS[how])
        _assert_spinning(_shown_header(page, tab_id))

        line.stop_behind(functools.partial(_is_terminal, tab_id))
        _end(how, model, home, page)
        _terminal_event(page, line, tab_id, how)
        _assert_verdict(_header(page, tab_id), how)
        _status_off(page, line, tab_id)
        _assert_verdict(_header(page, tab_id), how)


@_WIDTHS
@pytest.mark.parametrize("how", _ENDS)
def test_background_tab_spinner_until_task_ends(
    daemon_browser: Browser,  # noqa: F811
    held_runs: tuple[str, _HeldRuns],  # noqa: F811
    tmp_path: Path,
    how: str,
    width: int,
) -> None:
    """A task running in a chat the reader is NOT looking at keeps that chat's running flag
    (and only that one), spins its header whenever the chat is brought on screen, survives
    switching chats, and stops when it ends: the flag drops on the terminal event alone, and
    the chat, brought on screen, shows the verdict before and after the trailing status.

    A stop is pressed in the daemon's other window, which shows the chat.
    """
    model_url, model = held_runs
    home = _home_with_commands(tmp_path)
    with _windows(daemon_browser, home, model_url, width) as (page, line, other, received):
        worker_id = active_tab(page)
        _start(page, line, worker_id, _TASKS[how])
        viewer_id = open_new_chat(page)
        assert viewer_id != worker_id
        assert _running(page, worker_id)
        assert not _running(page, viewer_id)
        _assert_idle(_header(page, viewer_id))

        show_chat(page, _TASKS[how], worker_id)
        _assert_spinning(_shown_header(page, worker_id))
        viewer_id = open_new_chat(page)
        assert _running(page, worker_id)
        _assert_idle(_header(page, viewer_id))

        # The daemon's other window shows the worker's chat: its Stop button is that task's.
        _shown_in_other(other, received, worker_id)
        line.stop_behind(functools.partial(_is_terminal, worker_id))
        _end(how, model, home, other)
        _terminal_event(page, line, worker_id, how)
        assert active_tab(page) == viewer_id
        assert not _running(page, worker_id), how
        show_chat(page, _TASKS[how], worker_id)
        _assert_verdict(_header(page, worker_id), how)
        _status_off(page, line, worker_id)
        assert not _running(page, worker_id), how
        _assert_verdict(_header(page, worker_id), how)

        viewer_id = open_new_chat(page)
        assert not _running(page, viewer_id)
        _assert_idle(_header(page, viewer_id))


@_WIDTHS
def test_status_only_end_drops_spinner(
    daemon_browser: Browser,  # noqa: F811
    held_runs: tuple[str, _HeldRuns],  # noqa: F811
    tmp_path: Path,
    width: int,
) -> None:
    """A run that ends with ``status running:false`` and no terminal event (it failed while
    the daemon set it up) drops the spinner of the chat on screen and the running flag of a
    background chat alike, and leaves the failure's cross.

    A first task ends well: its helper, whose call stays open, keeps the strip displayed
    for the runs of ``/bad`` that follow, which start no helper.

    The click in the CHATS list that brings the background chat back on screen also asks the
    daemon for the chat's last task on record, which is the first one (a run that fails in
    its setup leaves no task), and that task's replay puts its tick in the place of the
    cross.  The cross is therefore read with the line stopped behind the ``status`` that
    opens the daemon's answer, ahead of the replay.
    """
    model_url, model = held_runs
    home = _home_with_commands(tmp_path)
    gate = _gate(home, "bad")
    with _windows(daemon_browser, home, model_url, width) as (page, line, _other, _received):
        tab_id = active_tab(page)
        _start(page, line, tab_id, _TASKS["done"])
        model.end_well.set()
        _passed_frame(page, line, functools.partial(_is_status_off, tab_id))
        _assert_verdict(_shown_header(page, tab_id), "done")

        _start(page, line, tab_id, "/bad go", helper=False)
        _assert_spinning(_shown_header(page, tab_id))
        gate.write_text("fail now")
        _passed_frame(page, line, functools.partial(_is_status_off, tab_id))
        assert not any(_is_terminal(tab_id, frame) for frame in line.passed), line.passed
        _assert_verdict(_shown_header(page, tab_id), "failed")

        gate.unlink()
        _start(page, line, tab_id, "/bad go", helper=False)
        viewer_id = open_new_chat(page)
        assert _running(page, tab_id)
        assert not _running(page, viewer_id)
        _assert_idle(_header(page, viewer_id))
        gate.write_text("fail now")
        _passed_frame(page, line, functools.partial(_is_status_off, tab_id))
        assert not any(_is_terminal(tab_id, frame) for frame in line.passed), line.passed
        assert not _running(page, tab_id)
        line.stop_behind(functools.partial(_is_status_off, tab_id))
        show_chat(page, _TASKS["done"], tab_id)
        _frame_stopped_behind(page, line)
        _assert_verdict(_shown_header(page, tab_id), "failed")


@_WIDTHS
@pytest.mark.parametrize("how", _ENDS)
def test_tab_already_in_the_background_spins_from_its_status(
    daemon_browser: Browser,  # noqa: F811
    held_runs: tuple[str, _HeldRuns],  # noqa: F811
    tmp_path: Path,
    how: str,
    width: int,
) -> None:
    """The chat is ALREADY behind the reader when the daemon's ``status running:true`` of its
    task arrives: that status alone raises the chat's running flag (and only that one) and
    leaves the reader where they went; the chat spins once it is brought on screen, and the
    flag and the spinner drop when the task ends, in each way of ending.

    The task is started in the chat from the daemon's other window, which shows that chat
    since a first task ran in it; that first task has ended well, and its helper's tab
    keeps the strip displayed.  A stop is pressed in the other window too.

    A click on the chat in the CHATS list opens the chat's last task as the list knows it,
    and a task that the tab does not show is replayed into it, its verdict with it.  The
    daemon's first ``status running:true`` comes before the task is on record, and a phone
    asks for the list only as its drawer opens: a list asked for that early ends in the
    FIRST task, whose tick the click made after the terminal event, with the line stopped,
    would put in the place of the second task's verdict.  The chat is therefore picked
    once the daemon has named the task (``task_settings``), and the line stops once the
    list marks the chat as running.
    """
    model_url, model = held_runs
    home = _home_with_commands(tmp_path)
    first = f"end well, then: {_TASKS[how]}"
    with _windows(daemon_browser, home, model_url, width) as (page, line, other, received):
        worker_id = active_tab(page)
        _start(page, line, worker_id, first)
        _shown_in_other(other, received, worker_id)
        model.end_well.set()
        _passed_frame(page, line, functools.partial(_is_status_off, worker_id))
        model.end_well.clear()
        viewer_id = open_new_chat(page)
        assert viewer_id != worker_id
        assert not _running(page, worker_id)

        line.passed.clear()
        start_task(other, _TASKS[how])
        _passed_frame(page, line, functools.partial(_is_status_on, worker_id))
        wait_for_tab(page, worker_id, True)
        assert active_tab(page) == viewer_id
        assert _running(page, worker_id)
        assert not _running(page, viewer_id)
        _assert_idle(_header(page, viewer_id))

        _passed_frame(page, line, functools.partial(_names_task_of, worker_id))
        show_chat(page, _TASKS[how], worker_id)
        _assert_spinning(_shown_header(page, worker_id))
        viewer_id = open_new_chat(page)
        assert _running(page, worker_id)
        _assert_idle(_header(page, viewer_id))

        _listed_as_running(page, _TASKS[how])
        line.stop_behind(functools.partial(_is_terminal, worker_id))
        _end(how, model, home, other)
        _terminal_event(page, line, worker_id, how)
        assert active_tab(page) == viewer_id
        assert not _running(page, worker_id), how
        show_chat(page, _TASKS[how], worker_id)
        _assert_verdict(_header(page, worker_id), how)
        _status_off(page, line, worker_id)
        assert not _running(page, worker_id), how
        _assert_verdict(_header(page, worker_id), how)

        viewer_id = open_new_chat(page)
        assert not _running(page, viewer_id)
        _assert_idle(_header(page, viewer_id))


# --- The static page: main.css only, and the bare status at both surfaces ---
#
# No daemon shows these (see the module docstring): the messages are
# posted to the static page as a daemon sends them, as before the migration.

_START_TS = 1700000000000
_END_TS = 1700000001000


def _post(page: Page, event: dict[str, Any]) -> None:
    """Hand the static *page* the message *event*, as its backend would."""
    page.evaluate("(ev) => window.__post(ev)", event)


def _post_strip(page: Page, tab_id: str) -> None:
    """Attach a sub-agent to *tab_id* so its group strip (the chat's
    header) is displayed; the chat stays the active tab."""
    _post(page, {"type": "openSubagentTab", "tab_id": tab_id + "__sub_child",
                 "parent_tab_id": tab_id, "description": "child",
                 "task_id": "task-child", "isSubagentTab": True})
    assert active_tab(page) == tab_id
    _shown_header(page, tab_id)


def _post_task_start(page: Page, tab_id: str, task_id: str) -> None:
    """Replay the daemon's task-start broadcast into *tab_id*."""
    _post(page, {"type": "setTaskText", "text": "do the thing", "tabId": tab_id})
    _post(page, {"type": "clear", "chat_id": "chat-" + tab_id, "tabId": tab_id})
    _post(page, {"type": "status", "running": True, "tabId": tab_id,
                 "startTs": _START_TS, "taskId": task_id})
    _post(page, {"type": "text_delta", "text": "working", "tabId": tab_id,
                 "taskId": task_id})
    _post(page, {"type": "text_end", "tabId": tab_id, "taskId": task_id})


def _post_result(page: Page, tab_id: str, task_id: str, ok: bool) -> None:
    """Post the ``result`` of the task *task_id*: a success when *ok*, else a failure."""
    _post(page, {"type": "result", "text": "done" if ok else "it broke",
                 "summary": "<p>done</p>" if ok else "<p>it broke</p>",
                 "success": ok, "is_continue": False, "total_tokens": 10,
                 "cost": "$0.0001", "step_count": 1, "tabId": tab_id,
                 "taskId": task_id})


def _post_terminal_event(page: Page, tab_id: str, task_id: str, how: str) -> None:
    """Replay the daemon's terminal broadcast for *how* WITHOUT the
    trailing ``status running:false``.

    ``"done"``: successful ``result`` + ``task_done``; ``"failed"``:
    ``success:false`` result + ``task_done``; ``"error"``: the failure
    ``result`` the daemon broadcasts first, then ``task_error`` with
    its ``text``; ``"stopped"``: ``task_stopped``.
    """
    if how in ("done", "failed"):
        ok = how == "done"
        _post_result(page, tab_id, task_id, ok)
        _post(page, {"type": "task_done", "tabId": tab_id, "success": ok,
                     "startTs": _START_TS, "endTs": _END_TS})
    elif how == "error":
        _post_result(page, tab_id, task_id, False)
        _post(page, {"type": "task_error", "text": "boom", "tabId": tab_id,
                     "startTs": _START_TS, "endTs": _END_TS})
    else:
        _post(page, {"type": "task_stopped", "tabId": tab_id,
                     "startTs": _START_TS, "endTs": _END_TS})


def _post_status_off(page: Page, tab_id: str, task_id: str) -> None:
    """Post the ``status running:false`` of the task *task_id*."""
    _post(page, {"type": "status", "running": False, "tabId": tab_id,
                 "taskId": task_id})


def _switch_to(page: Page, tab_id: str) -> None:
    """Show *tab_id*, as the Chats panel's pick does."""
    page.evaluate("(id) => window._testApi.switchToTab(id)", tab_id)
    assert active_tab(page) == tab_id


def _check_posted_end(page: Page, tab_id: str, task_id: str, how: str) -> None:
    """Spinner gone right after the terminal event, still gone after
    the trailing status, with the right verdict icon both times."""
    _post_terminal_event(page, tab_id, task_id, how)
    _assert_verdict(_header(page, tab_id), how)
    _post_status_off(page, tab_id, task_id)
    _assert_verdict(_header(page, tab_id), how)


def _check_posted_background_end(page: Page, worker_id: str, task_id: str, how: str) -> None:
    """A background chat's task ends: its running flag drops on the
    terminal event alone; brought on screen, its header shows the
    verdict icon and no spinner, before and after the trailing status."""
    _post_terminal_event(page, worker_id, task_id, how)
    assert not _running(page, worker_id), how
    _switch_to(page, worker_id)
    _assert_verdict(_header(page, worker_id), how)
    _post_status_off(page, worker_id, task_id)
    assert not _running(page, worker_id), how
    _assert_verdict(_header(page, worker_id), how)


@pytest.mark.parametrize("how", _ENDS)
def test_sidebar_active_tab_spinner_until_task_ends(_browser: Browser, how: str) -> None:
    """Bare page: the active chat's header spins from the daemon's
    ``status running`` until the task ends in any way."""
    context, page = _open_history_page(_browser)
    try:
        tab_id = active_tab(page)
        _post_strip(page, tab_id)
        _assert_idle(_header(page, tab_id))
        _post_task_start(page, tab_id, "task-" + how)
        _assert_spinning(_header(page, tab_id))
        _check_posted_end(page, tab_id, "task-" + how, how)
    finally:
        context.close()


_STOPPED_RESULT = {"type": "result", "text": "Task stopped by user",
                   "success": False, "total_tokens": 1220, "cost": "$0.0006",
                   "step_count": 2, "taskId": "task-stop"}

_RESULT_CARDS = """
() => Array.from(document.querySelectorAll('#output .ev.rc'), card => ({
  status: card.querySelector('.rc-status').textContent,
  red: card.querySelector('.rc-status-fail') !== null,
  copied: card.dataset.rawText,
}))
"""


@pytest.mark.parametrize("replayed", [False, True])
def test_a_task_the_user_stopped_reads_stopped_not_failed(
    _browser: Browser, replayed: bool,
) -> None:
    """The daemon sends the result of a stopped task as a failure
    (``success: false``, the text ``Task stopped by user``) before the
    ``task_stopped`` that ends the task, and replays a stored task
    without that end.  The card says "Stopped", not "FAILED", from the
    moment it is drawn, and the tab wears the stopped mark: live, and
    when the stored task is replayed."""
    context, page = _open_history_page(_browser)
    try:
        tab_id = active_tab(page)
        _post_strip(page, tab_id)
        stopped = [{"status": "Status: Stopped", "red": False,
                    "copied": "Status: Stopped\n\nTask stopped by user"}]
        if replayed:
            _post(page, {"type": "task_events", "tabId": tab_id,
                         "chat_id": "chat-" + tab_id, "task_id": "task-stop",
                         "task": "do the thing",
                         "events": [_STOPPED_RESULT,
                                    {"type": "lazy_steps", "steps": 2}]})
        else:
            _post_task_start(page, tab_id, "task-stop")
            _post(page, {**_STOPPED_RESULT, "tabId": tab_id})
            assert page.evaluate(_RESULT_CARDS) == stopped
            _post(page, {"type": "task_stopped", "tabId": tab_id,
                         "startTs": _START_TS, "endTs": _END_TS})
        assert page.evaluate(_RESULT_CARDS) == stopped
        _post_status_off(page, tab_id, "task-stop")
        _assert_verdict(_header(page, tab_id), "stopped")
    finally:
        context.close()


@pytest.mark.parametrize("how", _ENDS)
def test_sidebar_background_tab_spinner_until_task_ends(_browser: Browser, how: str) -> None:
    """A task running in a chat the user is NOT looking at keeps that
    chat's running flag (and only that one), spins its header whenever
    the chat is brought on screen, survives switching chats, and stops
    when it ends.  The chat is in the background when its ``status`` comes."""
    context, page = _open_history_page(_browser)
    try:
        worker_id = active_tab(page)
        _post_strip(page, worker_id)
        page.evaluate("() => window._testApi.createNewTab()")
        viewer_id = active_tab(page)
        assert viewer_id != worker_id

        _post_task_start(page, worker_id, "bg-" + how)
        assert _running(page, worker_id)
        assert not _running(page, viewer_id)
        _assert_idle(_header(page, viewer_id))

        _switch_to(page, worker_id)
        _assert_spinning(_header(page, worker_id))
        _switch_to(page, viewer_id)
        assert _running(page, worker_id)
        _assert_idle(_header(page, viewer_id))

        _check_posted_background_end(page, worker_id, "bg-" + how, how)
        _switch_to(page, viewer_id)
        assert not _running(page, viewer_id)
        _assert_idle(_header(page, viewer_id))
    finally:
        context.close()


def test_sidebar_status_only_end_drops_spinner(_browser: Browser) -> None:
    """A bare ``status running:false`` (no terminal event, as when a
    viewer attaches to a chat whose task just ended) drops the spinner
    on the active tab and the running flag of a background tab alike."""
    context, page = _open_history_page(_browser)
    try:
        first_id = active_tab(page)
        _post_strip(page, first_id)
        _post_task_start(page, first_id, "status-only-active")
        _assert_spinning(_header(page, first_id))
        _post_status_off(page, first_id, "status-only-active")
        _assert_idle(_header(page, first_id))

        page.evaluate("() => window._testApi.createNewTab()")
        second_id = active_tab(page)
        _post_task_start(page, first_id, "status-only-bg")
        assert _running(page, first_id)
        assert not _running(page, second_id)
        _assert_idle(_header(page, second_id))
        _post_status_off(page, first_id, "status-only-bg")
        assert not _running(page, first_id)
        _switch_to(page, first_id)
        _assert_idle(_header(page, first_id))
    finally:
        context.close()


def _open_remote_webapp(_browser: Browser) -> tuple[BrowserContext, Page]:
    """Open the static page as ``web_server.py`` serves the remote webapp:
    ``<body class="remote-chat">`` plus ``remote-codex.css`` (at 480 px
    the stacked layout, whose strip is ``#tab-list``)."""
    context, page = _open_remote_page(_browser, 480, 900)
    try:
        body_class = page.evaluate("() => document.body.className").split()
        assert "remote-chat" in body_class and "remote-desktop" not in body_class, (
            f"not the stacked remote layout: {body_class}"
        )
    except BaseException:
        context.close()
        raise
    return context, page


@pytest.mark.parametrize("how", _ENDS)
def test_remote_webapp_background_tab_spinner_with_the_viewer_kept(
    _browser: Browser, how: str,
) -> None:
    """Remote webapp: a background chat keeps the running flag for its
    own task only, its chip spins once it is shown, and the flag and
    spinner drop when that task ends.  The reader goes back to the
    same idle chat during and after the worker's run, and its header
    stays idle.

    A daemon's page closes an idle chat that the reader leaves, so on a
    daemon the reader comes back to a new chat each time (the daemon
    tests above): the idle chat that stays is the static page's.
    """
    context, page = _open_remote_webapp(_browser)
    try:
        worker_id = active_tab(page)
        _post_strip(page, worker_id)
        page.evaluate("() => window._testApi.createNewTab()")
        viewer_id = active_tab(page)
        assert viewer_id != worker_id
        _post_task_start(page, worker_id, "remote-bg-" + how)
        assert _running(page, worker_id)
        assert not _running(page, viewer_id)
        _assert_idle(_header(page, viewer_id))
        _switch_to(page, worker_id)
        _assert_spinning(_header(page, worker_id))
        _switch_to(page, viewer_id)
        _check_posted_background_end(page, worker_id, "remote-bg-" + how, how)
        _switch_to(page, viewer_id)
        _assert_idle(_header(page, viewer_id))
    finally:
        context.close()


def test_remote_webapp_status_only_end_drops_spinner(_browser: Browser) -> None:
    """Remote webapp (``<body class="remote-chat">`` plus ``remote-codex.css``, the stacked
    layout at 480 px): a bare ``status running:false`` drops the spinner."""
    context, page = _open_remote_webapp(_browser)
    try:
        tab_id = active_tab(page)
        _post_strip(page, tab_id)
        _post_task_start(page, tab_id, "remote-status-only")
        _assert_spinning(_header(page, tab_id))
        _post_status_off(page, tab_id, "remote-status-only")
        _assert_idle(_header(page, tab_id))
    finally:
        context.close()
