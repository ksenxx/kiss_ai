# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: when a task completes in a chat tab, the page
must automatically switch focus to that tab so the user immediately
sees the result panel.

Several chats can each run their own task in parallel, one of them on
screen.  The user-facing contract (``focusFinishedTab`` in
``main.js``): **when a task completes in a tab, the page switches
to that tab, unless the user themselves moved away (clicked, typed or
scrolled) since submitting** -- their own place is theirs to keep.

The tests run on the page a real daemon serves (``daemon_window`` of
``test_history_failed_red_cross.py``) in a window 800 px wide.  The
user starts a task in a first chat, and a second chat takes the screen
in one of two ways:

* the user opens it with the page's "New chat" button and submits a
  task there too: that submit is their last move;
* the user opens it in a second window of the daemon and runs a task
  there to its end: the window under test, where nothing was pressed
  since the first chat's submit, switches to it by itself and shows a
  chat that runs nothing.

The first chat's task then ends, and the page must bring its chat
back, or leave the user where they went themselves.  The tasks run on
a stand-in model server that holds each one until the test lets it end
(``scripted_model`` of ``test_tab_switch_race_regression.py``); a task
that ends with ``task_error`` is a command of the daemon's home that
raises when the test says.

Every step is taken in two parts: the daemon's frame reaches the
browser (``await_frame``), then the page has ``PAGE_MS`` to show it, or
is watched for ``_WATCH_MS`` not to move.

Three cases stay on a static copy of the page (the shipped JS and CSS
with a bare ``<body>``), fed hand-made events; each says why in its
docstring.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Browser, Page

from kiss.tests.webapp.test_history_failed_red_cross import (
    PAGE_MS,
    _build_test_page,
    await_frame,
    daemon_browser,  # noqa: F401
    daemon_window,
    open_window,
    received_so_far,
    sent_so_far,
    start_task,
)
from kiss.tests.webapp.test_tab_switch_race_regression import (
    ScriptedModel,
    Step,
    active_tab,
    open_new_chat,
    scripted_model,
    show_chat,
    wait_for_tab,
)

_FIRST = "first chat task"
_SECOND = "second chat task"
_BOOM = "/boom go"
"""A task that runs the command ``/boom`` of the daemon's home (:func:`_home_with_boom`)."""
_WATCH_MS = 500
"""Milliseconds a test watches the page after frames that must not move it."""

_BOOM_COMMAND = '''
"""A command of the test's daemon that fails in the middle of its run when the test says."""

import os
import time
from pathlib import Path

from kiss.agents.seas.base.base_sea import BaseSea


class Sea(BaseSea):
    """Fail in ``tools`` once the gate file stands in the daemon's home (a minute at most)."""

    def tools(self, value):
        """Wait for the gate file, then raise."""
        gate = Path(os.environ["KISS_HOME"]) / "boom-gate"
        deadline = time.monotonic() + 60
        while not gate.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        raise RuntimeError("boom failed")
'''

_ENDS: dict[str, tuple[str, Step, dict[str, Any]]] = {
    "done": (_FIRST, ("finish", "first done"), {"type": "task_done", "success": True}),
    "failed": (_FIRST, ("refuse", ""), {"type": "task_done", "success": False}),
    "error": (_BOOM, ("finish", "first done"), {"type": "task_error"}),
    "stopped": (_FIRST, ("finish", "first done"), {"type": "task_stopped"}),
}
"""The ways a daemon ends the first chat's task: the task's text, the step its script ends
with (``/boom`` runs no script: its gate file holds it, and it raises by itself) and the
terminal event the daemon sends."""


def _scripts(ending: Step) -> dict[str, list[Step]]:
    """Both chats' tasks are held; the first chat's then ends with *ending*."""
    return {
        _FIRST: [("hold", "first"), ending],
        _SECOND: [("hold", "second"), ("finish", "second done")],
    }


def _home_with_boom(tmp_path: Path) -> Path:
    """Make the home of a daemon that knows the command ``/boom``.

    The command waits for its gate file (:func:`_boom_gate`) and then
    raises in ``tools()``, which the agent calls inside its run: the
    daemon ends the task with ``task_error``.
    """
    home = tmp_path / "home"
    folder = home / "seas" / "boom"
    folder.mkdir(parents=True)
    (folder / "boom_sea.py").write_text(_BOOM_COMMAND)
    (home / "SEAS.md").write_text(f"{home / 'seas'}\n")
    return home


def _boom_gate(home: Path) -> Path:
    """The file in the daemon's *home* that lets its command ``/boom`` fail once it stands."""
    return home / "boom-gate"


def _has_start(event: dict[str, Any]) -> bool:
    """Whether a ``status`` of the daemon's carries the task's start time."""
    return "startTs" in event


def _await_started(page: Page, received: list[str], seen: int, tab_id: str) -> None:
    """Wait until the daemon has told *page* that the task in *tab_id* runs, and *page* records it.

    A daemon says so twice, after the frame count *seen*: at once, and,
    with the task's start time, after the ``tabs_state`` that lists the
    tab for the windows that did not open it.  The second one is the
    last frame a page needs to record the tab as running.
    """
    await_frame(page, received, "status", seen, where=_has_start, tabId=tab_id, running=True)
    wait_for_tab(page, tab_id, running=True)


def _await_idle(page: Page, received: list[str], seen: int, tab_id: str) -> None:
    """Wait until the daemon has told *page* that *tab_id* runs nothing, and *page* records it.

    A daemon ends a task with its terminal event and a ``status`` that
    says the tab runs nothing, in that order, both after the frame
    count *seen*: the ``status`` is the last frame of a task's end.
    """
    await_frame(page, received, "status", seen, tabId=tab_id, running=False)
    wait_for_tab(page, tab_id, running=False)


# The frames that the page of a running first chat has sent its daemon, while that
# chat's block lasts (:func:`_running_first_chat`): :func:`_send_with_clicks` reads them.
_SENT: dict[Page, list[dict[str, Any]]] = {}


def _send_with_clicks(page: Page, text: str) -> None:
    """Send the task *text* after clicks of the user's: on the page, in the composer and on Send.

    The page has ``PAGE_MS`` from the press on Send to send its daemon
    the ``submit``, whatever the daemon then takes to start the task.
    """
    sent = _SENT[page]
    before = sent_so_far(page, sent)
    page.mouse.click(400, 450)
    page.click("#task-input")
    page.keyboard.type(text)
    page.click("#send-btn")
    # The deadline is looked at before the frames: a ``submit`` that left after it never counts.
    deadline = time.monotonic() + PAGE_MS / 1000
    while time.monotonic() < deadline:
        if any(frame.get("type") == "submit" for frame in sent[before:]):
            return
        page.wait_for_timeout(20)
    raise AssertionError("no submit within 5 s of the press on Send")


@contextlib.contextmanager
def _running_first_chat(
    browser: Browser, home: Path, ending: Step = ("finish", "first done"), *,
    task: str = _FIRST, submit: Callable[[Page, str], None] = start_task,
) -> Iterator[tuple[Page, list[str], ScriptedModel, str]]:
    """Open a daemon's page and start *task*, which does not end by itself, in its chat.

    The page has recorded the chat as running when it is handed over,
    so a later ``status`` that it runs nothing is the task's end.

    Yields:
        The page, the frames its daemon has sent it, the model that
        holds :data:`_FIRST` (gate ``first``; the task then ends with
        *ending*) and the chat's tab id.
    """
    with scripted_model(_scripts(ending)) as (url, model), daemon_window(
        browser, home, [], model_url=url, width=800, height=900,
    ) as (page, sent, received):
        _SENT[page] = sent
        try:
            tab_a = active_tab(page)
            seen = received_so_far(page, received)
            submit(page, task)
            _await_started(page, received, seen, tab_a)
            if task == _FIRST:
                # The daemon asks the model for the task's first step, which holds it;
                # ``/boom`` is held by its gate file.
                model.wait_held("first")
            yield page, received, model, tab_a
        finally:
            del _SENT[page]


def _start_second_chat(
    page: Page, received: list[str], model: ScriptedModel,
    submit: Callable[[Page, str], None] = start_task,
) -> str:
    """Open a second chat with "New chat" and start a task, held, there; return its tab id.

    The submit is the user's last move: nothing they did before it
    counts as moving away from a task that ends later.
    """
    seen = received_so_far(page, received)
    tab_b = open_new_chat(page)
    submit(page, _SECOND)
    _await_started(page, received, seen, tab_b)
    # The daemon asks the model for the task's first step, which holds it.
    model.wait_held("second")
    assert active_tab(page) == tab_b
    return tab_b


@contextlib.contextmanager
def _idle_chat_opened_elsewhere(
    browser: Browser, page: Page, received: list[str], model: ScriptedModel,
    first: str, tab_a: str,
) -> Iterator[tuple[Page, str]]:
    """Put a second chat, which runs nothing, on the screen of *page* with no gesture made there.

    The user opens the chat in a second window of the daemon, starts a
    task in it and goes back, in that window, to the first chat (its
    row in the CHATS list says *first*): the second chat is busy, so
    its tab stays open.  The daemon tells *page* of the chat, which it
    holds in the background.  The task then ends, and *page*, where
    nothing was pressed since the first chat's submit, switches to the
    chat by itself.

    Yields:
        The second window, which shows the first chat, and the second
        chat's tab id.
    """
    other, _sent, _received = open_window(browser, page.url, 800, 900)
    try:
        seen = received_so_far(page, received)
        tab_b = open_new_chat(other)
        start_task(other, _SECOND)
        _await_started(page, received, seen, tab_b)
        # The daemon asks the model for the task's first step, which holds it.
        model.wait_held("second")
        show_chat(other, first, tab_a)
        assert active_tab(page) == tab_a
        seen = received_so_far(page, received)
        model.release("second")
        await_frame(page, received, "task_done", seen, tabId=tab_b)
        _wait_on_screen(page, tab_b)
        _await_idle(page, received, seen, tab_b)
        yield other, tab_b
    finally:
        other.close()


def _end_first_chat(how: str, model: ScriptedModel, home: Path, other: Page) -> None:
    """End the first chat's task as *how* says; *other*, which shows the chat, presses Stop."""
    if how == "stopped":
        other.click("#stop-btn")
    elif how == "error":
        _boom_gate(home).write_text("fail now")
    else:
        model.release("first")


def _wait_on_screen(page: Page, tab_id: str) -> None:
    """Wait, ``PAGE_MS`` at most, until the tab *tab_id* is on screen.

    The caller has first waited for the frame that makes the page
    switch (``await_frame``), or has made the switch on the page.
    """
    page.wait_for_function(
        "id => window._testApi.getActiveTabId() === id", arg=tab_id, timeout=PAGE_MS,
    )


def _tab_runs(page: Page, tab_id: str) -> bool | None:
    """Whether the page's tab *tab_id* runs a task; ``None`` when the page holds no such tab."""
    record = page.evaluate(
        "id => window._testApi.openTabs().find(tab => tab.id === id) || null", tab_id,
    )
    return None if record is None else bool(record["isRunning"])


def _active_dom_tab_id(page: Page) -> str | None:
    """Return the ``data-tab-id`` of the ``.chat-tab.active`` DOM node.

    The on-screen tab is the ``.active`` entry of the group strip
    (``#tab-list``, rendered even while hidden for a lone chat); no
    other row draws chat tabs, so exactly one entry may be active.
    """
    result = page.evaluate(
        "() => Array.from(document.querySelectorAll("
        "'#tab-list .chat-tab.active[data-tab-id]'"
        ")).map(el => el.dataset.tabId)"
    )
    assert len(result) <= 1, f"more than one active strip entry: {result!r}"
    assert not result or isinstance(result[0], str)
    return result[0] if result else None


def test_task_done_switches_to_target_tab(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A task that ends well in the chat the user left for another task
    must bring that chat back on screen.

    Steps:
      1. A task runs in chat A.
      2. The user opens chat B and submits a task there: chat B is on
         screen, chat A in the background.
      3. Chat A's task finishes (the daemon's ``task_done``).
      4. The page switched: both its active tab and the
         ``.chat-tab.active`` DOM class moved back to chat A.
    """
    with _running_first_chat(daemon_browser, tmp_path / "home") as (
        page, received, model, tab_a,
    ):
        tab_b = _start_second_chat(page, received, model)
        seen = received_so_far(page, received)
        model.release("first")
        await_frame(page, received, "task_done", seen, tabId=tab_a, success=True)
        _wait_on_screen(page, tab_a)
        assert active_tab(page) == tab_a, (
            "Page must switch the active tab to the tab whose task "
            f"just completed (tab_a), but stayed at {tab_b}."
        )
        assert _active_dom_tab_id(page) == tab_a, (
            "The .chat-tab.active DOM class must also move to the "
            "tab whose task just completed."
        )


def test_failed_task_switches_to_target_tab(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A task that fails must bring its chat back like one that ends well.

    The model endpoint answers the task's next request with HTTP 401,
    which a daemon ends the task on with ``task_done`` and ``success:
    false``: the user must see the failure.
    """
    with _running_first_chat(daemon_browser, tmp_path / "home", ("refuse", "")) as (
        page, received, model, tab_a,
    ):
        _start_second_chat(page, received, model)
        seen = received_so_far(page, received)
        model.release("first")
        await_frame(page, received, "task_done", seen, tabId=tab_a, success=False)
        _wait_on_screen(page, tab_a)
        assert _active_dom_tab_id(page) == tab_a


def test_stopped_task_switches_to_target_tab(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A task that is stopped (the daemon's ``task_stopped``) must bring its chat back.

    The Stop button stops the task of the chat on screen, and pressing
    it is a move of the user's own.  So the task is stopped in a second
    window on the same daemon, where the user goes back to the first
    chat through the CHATS list; the window under test, where the
    user's last move was the submit in the second chat, must switch to
    the stopped chat.
    """
    with _running_first_chat(daemon_browser, tmp_path / "home") as (
        page, received, model, tab_a,
    ):
        other, _sent, other_received = open_window(daemon_browser, page.url, 800, 900)
        try:
            seen_other = received_so_far(other, other_received)
            tab_b = _start_second_chat(page, received, model)
            # A window nobody has touched follows the task started last.
            await_frame(
                other, other_received, "status", seen_other,
                where=_has_start, tabId=tab_b, running=True,
            )
            _wait_on_screen(other, tab_b)
            show_chat(other, _FIRST, tab_a)
            seen = received_so_far(page, received)
            other.click("#stop-btn")
            await_frame(page, received, "task_stopped", seen, tabId=tab_a)
            _wait_on_screen(page, tab_a)
            _await_idle(page, received, seen, tab_a)
            assert _active_dom_tab_id(page) == tab_a
        finally:
            other.close()


@pytest.mark.parametrize("how", ["done", "failed", "error", "stopped"])
def test_task_end_switches_from_chat_opened_elsewhere(
    daemon_browser: Browser, tmp_path: Path, how: str,  # noqa: F811
) -> None:
    """Every end of a task must bring its chat back over a chat the user did not open here.

    Chat B took the screen with no gesture in this window and runs
    nothing (:func:`_idle_chat_opened_elsewhere`); chat A's task still
    runs in the background.  It then ends well, fails, raises out of
    the agent (the daemon's ``task_error``) or is stopped in the other
    window, and the page must switch to chat A to show the final
    banner, both in its active tab and in the ``.chat-tab.active`` DOM
    class.  Chat B stays open behind it: chat A came back for its
    task's end, not because chat B closed.
    """
    task, ending, expected = _ENDS[how]
    home = _home_with_boom(tmp_path)
    with _running_first_chat(daemon_browser, home, ending, task=task) as (
        page, received, model, tab_a,
    ), _idle_chat_opened_elsewhere(
        daemon_browser, page, received, model, task, tab_a,
    ) as (other, tab_b):
        assert active_tab(page) == tab_b
        assert _active_dom_tab_id(page) == tab_b
        assert _tab_runs(page, tab_a) is True

        seen = received_so_far(page, received)
        _end_first_chat(how, model, home, other)
        event = await_frame(page, received, expected["type"], seen, tabId=tab_a)
        assert {key: event.get(key) for key in expected} == expected, event
        _wait_on_screen(page, tab_a)
        assert active_tab(page) == tab_a, (
            f"Page must switch the active tab to the tab whose "
            f"task just ended via {expected['type']!r}, but activeTabId stayed "
            f"at the tab opened in the other window."
        )
        assert _active_dom_tab_id(page) == tab_a, (
            "The .chat-tab.active DOM class must also move to the "
            "tab whose task just ended."
        )
        assert _tab_runs(page, tab_b) is False


def test_task_done_keeps_user_chosen_tab(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A tab the user clicked to since submitting is theirs to keep.

    The user ran a task in chat A, then clicked over to a new chat B
    themselves.  Chat A finishing must not yank them back.
    """
    with _running_first_chat(daemon_browser, tmp_path / "home") as (
        page, received, model, tab_a,
    ):
        tab_b = open_new_chat(page)
        seen = received_so_far(page, received)
        model.release("first")
        await_frame(page, received, "task_done", seen, tabId=tab_a)
        _await_idle(page, received, seen, tab_a)
        page.wait_for_timeout(_WATCH_MS)
        assert active_tab(page) == tab_b, (
            "task_done must not pull the user off a tab they clicked "
            "to themselves."
        )
        assert _active_dom_tab_id(page) == tab_b


def test_task_done_keeps_chat_picked_among_open_ones(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A chat the user picked among the open ones since submitting is theirs to keep.

    Chats A and B both run a task, and the submit in chat B was the
    user's last move: chat A finishing would bring it back
    (``test_task_done_switches_to_target_tab``).  The user then goes to
    chat A and back to chat B through the CHATS list, which switches
    between the two open tabs.  Chat A finishing must leave them on
    chat B.
    """
    with _running_first_chat(daemon_browser, tmp_path / "home") as (
        page, received, model, tab_a,
    ):
        tab_b = _start_second_chat(page, received, model)
        show_chat(page, _FIRST, tab_a)
        show_chat(page, _SECOND, tab_b)
        assert active_tab(page) == tab_b
        assert _tab_runs(page, tab_a) is True

        seen = received_so_far(page, received)
        model.release("first")
        await_frame(page, received, "task_done", seen, tabId=tab_a)
        _await_idle(page, received, seen, tab_a)
        page.wait_for_timeout(_WATCH_MS)
        assert active_tab(page) == tab_b, (
            "task_done must not pull the user off a tab they clicked "
            "to themselves."
        )
        assert _active_dom_tab_id(page) == tab_b


def test_real_submit_resets_earlier_interaction(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A submit through the composer forgets the clicks made before it.

    The user clicks over to a new chat, clicks on the page and in its
    composer, types a prompt and presses Send while chat A's task runs.
    The clicks predate the submit, the last of them being the one on
    Send itself, so when chat A finishes the page must pull the user
    back to it -- ``sendMessage`` has to clear the interaction flag,
    otherwise those clicks would count as the user choosing the second
    chat.
    """
    with _running_first_chat(daemon_browser, tmp_path / "home") as (
        page, received, model, tab_a,
    ):
        _start_second_chat(page, received, model, submit=_send_with_clicks)
        seen = received_so_far(page, received)
        model.release("first")
        await_frame(page, received, "task_done", seen, tabId=tab_a)
        _wait_on_screen(page, tab_a)
        assert _active_dom_tab_id(page) == tab_a


def test_real_submit_resets_clicks_before_chat_opened_elsewhere(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A submit through the composer forgets the clicks made before it.

    The user clicks around, then types a prompt and presses Send in
    chat A; a chat opened in another window takes the screen while the
    task runs (:func:`_idle_chat_opened_elsewhere`, which a page whose
    user has moved since the submit does not let happen).  The clicks
    predate the submit, so when chat A finishes the page must pull the
    user back to it -- ``sendMessage`` has to clear the interaction
    flag, otherwise those earlier clicks would count as the user
    choosing the other chat.
    """
    with _running_first_chat(
        daemon_browser, tmp_path / "home", submit=_send_with_clicks,
    ) as (page, received, model, tab_a), _idle_chat_opened_elsewhere(
        daemon_browser, page, received, model, _FIRST, tab_a,
    ) as (_other, tab_b):
        assert active_tab(page) == tab_b

        seen = received_so_far(page, received)
        model.release("first")
        await_frame(page, received, "task_done", seen, tabId=tab_a)
        _wait_on_screen(page, tab_a)
        assert _active_dom_tab_id(page) == tab_a


def test_task_done_on_active_tab_keeps_focus(
    daemon_browser: Browser, tmp_path: Path,  # noqa: F811
) -> None:
    """A task that ends in the chat on screen leaves the active tab
    alone -- the user must not be torn away from the tab they are
    already viewing, here to the first chat, whose task still runs.
    """
    with _running_first_chat(daemon_browser, tmp_path / "home") as (
        page, received, model, tab_a,
    ):
        tab_b = _start_second_chat(page, received, model)
        seen = received_so_far(page, received)
        model.release("second")
        await_frame(page, received, "task_done", seen, tabId=tab_b)
        _await_idle(page, received, seen, tab_b)
        page.wait_for_timeout(_WATCH_MS)
        assert active_tab(page) == tab_b, (
            "task_done for the already-active tab must not switch "
            "the active tab away."
        )
        assert _active_dom_tab_id(page) == tab_b
        assert _tab_runs(page, tab_a) is True


# --- The static copy of the page ----------------------------------------

_REMOTE_BODY = '<body class="remote-chat">'

# There is no row of chat tabs: the group strip ``#tab-list`` renders
# the on-screen chat plus its sub-agents / files only, and a background
# chat is not drawn at all.  The number of open tabs is therefore the
# size of the page's tab list, as ``window._testApi.openTabs()``
# reports it; chats are switched with ``window._testApi.switchToTab``
# (the Chats panel's pick).
_OPEN_TAB_COUNT_JS = "window._testApi.openTabs().length"


def _open_page(_browser):
    """Open the bare-body harness, 800 x 900, and return ``(context, page)``."""
    html = _build_test_page()
    assert _REMOTE_BODY in html
    context = _browser.new_context(viewport={"width": 800, "height": 900})
    try:
        page = context.new_page()
        page.set_content(html.replace(_REMOTE_BODY, "<body>", 1), wait_until="load")
        page.evaluate(
            "() => {"
            " document.getElementById('app').style.display = '';"
            " const ov = document.getElementById('kiss-server-loading');"
            " if (ov) ov.style.display = 'none';"
            " }"
        )
        assert page.evaluate("() => window.__iifeError") is None
        assert "remote-chat" not in page.evaluate("() => document.body.className")
        page.wait_for_function(f"{_OPEN_TAB_COUNT_JS} >= 1", timeout=PAGE_MS)
    except BaseException:
        context.close()
        raise
    return context, page


def _open_agent_tab(page) -> str:
    """Open a second tab the way the agent does (programmatically, not
    by a user click) and return its id; it becomes the active tab.

    This is the "agent-made switch" ``focusFinishedTab`` undoes: a tab
    opening on top of the user's running tab.
    """
    before = active_tab(page)
    page.evaluate("() => window._testApi.createNewTab()")
    # A second chat is a new top-level tab: it takes the screen (and the
    # strip) over from the first chat.
    page.wait_for_function(f"{_OPEN_TAB_COUNT_JS} === 2", timeout=PAGE_MS)
    after = active_tab(page)
    assert after != before
    assert _active_dom_tab_id(page) == after
    return after


def _click_tab(page, tab_id: str) -> None:
    """Pick the chat the way the user does, so it becomes the active tab.

    A background chat has no tab element to click: the user picks it in
    the sidebar's Chats panel, which is a real click (main.js records
    it as the user's own interaction, so a later task end must leave
    them where they are) followed by the switch the panel performs
    (``window._testApi.switchToTab``, which never retires a chat).
    """
    page.mouse.click(400, 450)
    page.evaluate("(id) => window._testApi.switchToTab(id)", tab_id)
    _wait_on_screen(page, tab_id)


def _mark_tab_running(page, tab_id: str) -> None:
    """Drive ``status: running=true`` for ``tab_id`` via main.js's
    real event handler so the tab transitions into the live state
    the daemon would put it in just before a terminal event arrives.
    """
    page.evaluate(
        "id => window.__post({type: 'status', tabId: id, running: true})", tab_id,
    )


def _post_terminal_event(page, ev_type: str, tab_id: str) -> None:
    """Dispatch ``task_done`` (a success) or one of ``task_error`` /
    ``task_stopped`` / ``task_interrupted`` for ``tab_id``.
    """
    event = {"type": ev_type, "tabId": tab_id, "startTs": 0, "endTs": 0}
    if ev_type == "task_done":
        event["success"] = True
    page.evaluate("event => window.__post(event)", event)


@pytest.mark.parametrize(
    "ev_type",
    ["task_done", "task_error", "task_stopped", "task_interrupted"],
)
def test_terminal_event_switches_to_target_tab(_browser, ev_type) -> None:
    """Every terminal task event must switch to the target tab the agent
    switched away from.

    ``task_done`` is the success path; ``task_error``,
    ``task_stopped`` and ``task_interrupted`` are the failure /
    cancellation / shutdown paths.  All four end the task in the
    target tab so the user must be switched to that tab to see the
    final status banner.

    On the static page, for two reasons:

    * Tab B here is a chat tab that opens over the running chat with
      nobody's gesture (``createNewTab`` called by the test).  A
      daemon's page opens a chat tab on a gesture of the user ("New
      chat", a row of the CHATS list) or when no tab is left, and takes
      the chats of other windows over in the background;
      ``test_task_end_switches_from_chat_opened_elsewhere`` is the
      nearest a daemon's page comes, for the ends a daemon sends on
      demand.
    * ``task_interrupted`` ends the tasks a daemon is shut down with
      (``_cancel_outcome`` of ``task_runner.py``).  ``daemon_window``
      stops its daemon after it has closed the page, and the page has
      no control that shuts a daemon down.
    """
    context, page = _open_page(_browser)
    try:
        tab_a = active_tab(page)
        _mark_tab_running(page, tab_a)
        tab_b = _open_agent_tab(page)
        assert active_tab(page) == tab_b

        _post_terminal_event(page, ev_type, tab_a)
        _wait_on_screen(page, tab_a)
        assert active_tab(page) == tab_a, (
            f"Page must switch the active tab to the tab whose "
            f"task just ended via {ev_type!r}, but activeTabId stayed "
            f"at the agent-opened tab."
        )
        assert _active_dom_tab_id(page) == tab_a, (
            "The .chat-tab.active DOM class must also move to the "
            "tab whose task just ended."
        )
    finally:
        context.close()


def test_task_done_keeps_user_chosen_tab_over_agent_opened_one(_browser) -> None:
    """A tab the user clicked to since submitting is theirs to keep.

    The user ran a task in tab A, then clicked over to tab B
    themselves.  Tab A finishing must not yank them back: only an
    agent-made switch (see :func:`_open_agent_tab`) is undone.

    On the static page: the user goes from the agent-opened tab B,
    which runs nothing, to tab A and back, and tab B is still open
    when they come back.  A daemon's page closes a chat that runs
    nothing when the user leaves it (``retireIdleChat`` of
    ``main.js``); two chats that both run a task are switched on a
    daemon's page in
    ``test_task_done_keeps_chat_picked_among_open_ones``.
    """
    context, page = _open_page(_browser)
    try:
        tab_a = active_tab(page)
        _mark_tab_running(page, tab_a)
        tab_b = _open_agent_tab(page)
        _click_tab(page, tab_a)
        _click_tab(page, tab_b)
        assert active_tab(page) == tab_b

        _post_terminal_event(page, "task_done", tab_a)
        page.wait_for_timeout(_WATCH_MS)
        assert active_tab(page) == tab_b, (
            "task_done must not pull the user off a tab they clicked "
            "to themselves."
        )
        assert _active_dom_tab_id(page) == tab_b
    finally:
        context.close()


def test_task_done_for_unknown_tab_id_is_safe(_browser) -> None:
    """A ``task_done`` whose ``tabId`` is not in this page's tab
    list must not switch focus and must not raise.

    On the static page.  The page's own code names the real situation,
    a tab "closed while its task ran" (the ``status`` case of
    ``main.js``); a task started in another window does not make it,
    because a daemon tells every window of its user about the chat a
    task starts in (:func:`_idle_chat_opened_elsewhere`), and the
    daemon's page has no control that closes a chat whose task still
    runs.
    """
    context, page = _open_page(_browser)
    try:
        tab_b = _open_agent_tab(page)

        _post_terminal_event(page, "task_done", "this-tab-does-not-exist")
        page.wait_for_timeout(_WATCH_MS)
        assert active_tab(page) == tab_b, (
            "task_done for an unknown tab must not change the "
            "active tab."
        )
        iife_err = page.evaluate("() => window.__iifeError")
        assert iife_err is None, (
            f"task_done for an unknown tab must not raise; got "
            f"{iife_err!r}"
        )
    finally:
        context.close()
