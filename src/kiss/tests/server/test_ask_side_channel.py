# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the live ``/ask`` side-channel dispatch.

The user's task description names one specific interaction: while a
task is running in a tab, the user types ``/ask <question>`` in the
same chat page.  The framework MUST NOT hand the message to the
outer agent's ``pending_user_messages`` queue (which is drained only
at the top of the next model step, so a blocked outer tool call would
delay the answer indefinitely).  Instead the daemon MUST dispatch
``ask_sea`` on a background worker with the running task's id already
substituted into ``append_to_prompt`` and ``append_to_system_prompt``
set verbatim, so the answering session runs independently and the
answer arrives in the same tab.

The tests exercise:

* which typed messages are ``/ask`` — the SEA slash-command parser
  decides (word-boundary strict, empty-question rejecting).
* ``_cmd_append_user_message`` — an ``/ask`` prompt on a live tab
  MUST NOT touch ``pending_user_messages`` and MUST fire
  ``_dispatch_ask_side_channel`` with the owner task id, tab id,
  chat id, and the trimmed question.  A NON-``/ask`` prompt MUST
  still queue.
* ``_dispatch_ask_side_channel`` — the background worker calls
  ``daemon_client.run`` with the ask_sea path, the OWNER's task id
  substituted into ``append_to_prompt``, the fixed
  ``append_to_system_prompt`` (read from ``ask_sea``),
  and ``parent_task_id`` / ``parent_tab_id`` / ``chat_id`` propagated
  (this is a read-only Q&A run: ``AskSea`` is a worker, so it has no
  worktree tools).
* ``_broadcast_ask_answer`` — once ``daemon_client.run`` returns
  (or raises) the worker broadcasts ONE ``ask_answer`` event carrying
  the question, the answer text, the success flag and the owner task
  id, so the running task's transcript shows the answer after the
  answering sub-agent's tab is gone.  The event is routed by the
  OWNER task (the tabs showing it now), not by the tab the question
  was typed into: that tab may have been closed meanwhile.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.agents.seas.ask import ask_sea
from kiss.agents.sorcar import cron_agent, sea_commands
from kiss.agents.sorcar.sea_apply import apply_sea
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.server import AgentServer
from kiss.server.web_server import Payload, WebPrinter
from kiss.tests.agents.sorcar.conftest import reset_sea_registry
from kiss.tests.conftest import wait_for
from kiss.tests.local_ws import ThreadedFakeDaemon
from kiss.tests.server.conftest import (
    clear_agent_states,
    make_capturing_server,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.pause import Pause

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _AgentStub:
    """State-stub carrying a ``last_task_id`` for ``_persisted_task_id``.

    ``_persisted_task_id`` reads ``state.agent.last_task_id``; nothing
    else on the agent object is touched by the code paths under
    test, so this two-attribute stub is enough.
    """

    def __init__(self, task_id: str) -> None:
        self.last_task_id = task_id


def _register_running_task(
    task_id: str, tab_id: str, chat_id: str = "chat-xyz",
) -> AgentState:
    """Register a state with a live task and an attached agent stub."""
    st = AgentState(
        task_id, tab_id=tab_id, chat_id=chat_id, server_owned=True,
    )
    st.is_task_active = True
    # ``_persisted_task_id`` reads only ``last_task_id`` off the agent; the
    # stub is not a ChatSorcarAgent and the annotation says so.
    st.agent = _AgentStub(task_id)  # type: ignore[assignment]
    agent_state.register(st)
    return st


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    clear_agent_states()
    reset_sea_registry()
    yield
    clear_agent_states()
    reset_sea_registry()


# ---------------------------------------------------------------------------
# _cmd_append_user_message routing
# ---------------------------------------------------------------------------


class _AskDaemon(ThreadedFakeDaemon):
    """A local-endpoint daemon stand-in that answers every ``/ask`` run it is sent.

    The real ``_dispatch_ask_side_channel`` worker and the real
    ``daemon_client.run`` connect to it; :attr:`frames` holds the ``run``
    command each connection really sent.  The answer is a running status,
    a successful ``result`` (no spend) and the terminal status.
    """

    ANSWER = "<p>Step 3 failed because the file was missing.</p>"

    def __init__(self) -> None:
        """Serve from a thread with its own loop."""
        self.frames: list[dict[str, Any]] = []
        super().__init__("kiss_ask_side_")

    async def _handle(self, ws: Any) -> None:
        frame = json.loads(await ws.recv())
        self.frames.append(frame)
        for event in (
            {"type": "status", "running": True},
            {
                "type": "result", "taskId": "ask-child", "success": True,
                "text": self.ANSWER, "cost": "$0.0000", "total_tokens": 0, "step_count": 0,
            },
            {"type": "status", "running": False},
        ):
            await ws.send(json.dumps({**event, "tabId": frame.get("tabId", "")}))
        try:
            await ws.recv()
        except Exception:  # the client hung up: the run is over
            pass


def _ask_workers() -> list[threading.Thread]:
    """Return the live side-channel worker threads of this process."""
    return [t for t in threading.enumerate() if t.name == "kiss-ask-sidechannel"]


@pytest.fixture
def ask_daemon(monkeypatch: pytest.MonkeyPatch) -> Iterator[_AskDaemon]:
    """Serve the stand-in as the daemon the side channel dispatches to."""
    daemon = _AskDaemon()
    monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", None)
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    try:
        yield daemon
    finally:
        try:
            assert wait_for(lambda: not _ask_workers()), "an /ask worker never ended"
        finally:
            daemon.close()


def _dispatched(daemon: _AskDaemon, count: int) -> list[dict[str, Any]]:
    """Return the *count* ``run`` frames the daemon was sent, once every worker ended.

    A worker ends after it broadcast its answer, so with no worker alive
    the frame list is final: ``count == 0`` proves nothing was dispatched.
    """
    assert wait_for(lambda: len(daemon.frames) >= count and not _ask_workers())
    assert len(daemon.frames) == count, daemon.frames
    assert all(frame["type"] == "run" for frame in daemon.frames)
    return daemon.frames


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("/ask why did the last step fail?", "why did the last step fail?"),
        ("/ask  multiple   spaces   inside  ",
         "multiple   spaces   inside"),
        ("/ask\twith\ttabs", "with\ttabs"),
        ("/ask\nnewline start", "newline start"),
        ("/ask\u00a0after a no-break space", "after a no-break space"),
    ],
)
def test_ask_routing_accepts_word_boundary(
    prompt: str, expected: str, ask_daemon: _AskDaemon,
) -> None:
    """``/ask`` followed by whitespace and a non-empty tail is dispatched, stripped."""
    server, _events = make_capturing_server()
    st = _register_running_task("task-abc", "tab-1")

    server._cmd_append_user_message({"tabId": "tab-1", "prompt": prompt})

    assert [f["prompt"] for f in _dispatched(ask_daemon, 1)] == [expected]
    assert st.pending_user_messages == []


@pytest.mark.parametrize(
    "prompt",
    [
        "/ask",
        "/ask ",
        "/ask   \t\n",
        "/askme why did this fail",  # glued suffix — not /ask
        "/askreally?",
        "/ASK upper case",
        "hey /ask no leading",
        " /ask leading whitespace",  # leading space — not a slash cmd
        "?ask alternate prefix",
    ],
)
def test_ask_routing_rejects_non_matches(prompt: str, ask_daemon: _AskDaemon) -> None:
    """A non-``/ask`` (or empty-question) prompt is queued for the agent, never dispatched."""
    server, _events = make_capturing_server()
    st = _register_running_task("task-abc", "tab-1")

    server._cmd_append_user_message({"tabId": "tab-1", "prompt": prompt})

    assert _dispatched(ask_daemon, 0) == []
    assert st.pending_user_messages == [prompt]


def test_ask_message_bypasses_pending_queue_and_dispatches(ask_daemon: _AskDaemon) -> None:
    """``/ask`` on a live tab MUST fire the side channel, not queue.

    ``pending_user_messages`` MUST be empty afterwards — the whole
    point of the side channel is that the outer agent (blocked in a
    tool call) never sees the question.  The dispatch call MUST
    carry the OWNER's task id, tab id, chat id, and the stripped
    question.
    """
    server, events = make_capturing_server()
    _register_running_task("task-abc", "tab-1", chat_id="chat-1")

    server._cmd_append_user_message({
        "tabId": "tab-1",
        "prompt": "/ask why did the last step fail?",
    })

    st = agent_state.find_by_tab("tab-1")
    assert st is not None
    assert st.pending_user_messages == []
    assert st.unattributed_prompt_echoes == []
    (frame,) = _dispatched(ask_daemon, 1)
    assert frame["prompt"] == "why did the last step fail?"
    assert (frame["parentTaskId"], frame["parentTabId"], frame["chatId"]) == (
        "task-abc", "tab-1", "chat-1",
    )
    assert frame["sideChannel"] is True
    # No file was sent with the question.
    assert not frame.get("attachments")
    # The user's typed line is echoed into the tab so it shows up in
    # the transcript above where the answer will land.  The echo is
    # routed by the owning task (the printer records it and stamps one
    # copy per tab subscribed to that task), not by the typing tab: a
    # tab rebound to another chat meanwhile must not receive it.
    prompt_echoes = [e for e in events if e.get("type") == "prompt"]
    assert prompt_echoes == [{
        "type": "prompt",
        "text": "/ask why did the last step fail?",
        "steer": True,
        "taskId": "task-abc",
    }]


def test_ask_help_answers_with_the_description_without_dispatch(ask_daemon: _AskDaemon) -> None:
    """``/ask help`` on a live tab is answered with the ask SEA's ``description()``.

    Like every ``/xxx help``, it never launches the answering agent:
    the echo and ONE ``ask_answer`` carrying the bundled ``ask`` SEA's
    description (stamped with the owner task) are broadcast, and the
    steering queue stays empty.  ``/ask help me`` is a real question
    and is dispatched as before.
    """
    from kiss.agents.seas.ask import ask_sea

    server, events = make_capturing_server()
    _register_running_task("task-abc", "tab-1", chat_id="chat-1")
    sea_commands.refresh_registry()

    server._cmd_append_user_message({"tabId": "tab-1", "prompt": "/ask HELP"})

    st = agent_state.find_by_tab("tab-1")
    assert st is not None
    assert st.pending_user_messages == []
    assert _dispatched(ask_daemon, 0) == []
    assert [e for e in events if e.get("type") == "prompt"] == [{
        "type": "prompt", "text": "/ask HELP", "steer": True, "taskId": "task-abc",
    }]
    assert [e for e in events if e.get("type") == "ask_answer"] == [{
        "type": "ask_answer",
        "question": "HELP",
        "text": ask_sea.AskSea().description(),
        "success": True,
        "taskId": "task-abc",
    }]

    # ``/ask help me`` is a real question: dispatched as before.
    server._cmd_append_user_message({"tabId": "tab-1", "prompt": "/ask help me"})
    assert [f["prompt"] for f in _dispatched(ask_daemon, 1)] == ["help me"]


def test_ask_check_answers_with_the_dry_run_report_without_dispatch(
    ask_daemon: _AskDaemon,
) -> None:
    """``/ask check`` on a live tab is the daemon's dry-run report, not a dispatch.

    ``check`` is reserved like ``help`` (``sea_commands.RESERVED_SUBCOMMANDS``):
    the report of ``sea_commands.sea_check`` is broadcast as the
    ``ask_answer`` and no answering agent is launched.
    """
    from kiss.agents.seas.ask import ask_sea

    server, events = make_capturing_server()
    _register_running_task("task-abc", "tab-1", chat_id="chat-1")
    sea_commands.refresh_registry()

    server._cmd_append_user_message({"tabId": "tab-1", "prompt": "/ask check"})

    assert _dispatched(ask_daemon, 0) == []
    (answer,) = [e for e in events if e.get("type") == "ask_answer"]
    assert answer["success"] is True and answer["question"] == "check"
    assert answer["text"] == sea_commands.sea_check("ask", Path(ask_sea.__file__))
    assert answer["text"].startswith("/ask: " + ask_sea.AskSea().description())
    assert "tools added: task_context" in answer["text"]


def test_ask_through_a_run_on_a_busy_tab_is_the_side_channel_too() -> None:
    """A ``run`` that lands on a tab whose task is live routes ``/ask`` like ``appendUserMessage``.

    The page switches to ``appendUserMessage`` once it knows the tab
    is busy; a ``run`` sent before that (the startup window) or by an
    API client is the same user action, so its ``/ask …`` line is the
    side channel (here ``/ask help``, answered locally with the ask
    SEA's description), not steering text handed to the running
    agent.  A plain line still steers.
    """
    server, events = make_capturing_server()
    st = _register_running_task("task-abc", "tab-1", chat_id="chat-1")
    st.task_thread = threading.Thread(target=lambda: None, daemon=True)
    sea_commands.refresh_registry()

    server._cmd_run({"tabId": "tab-1", "prompt": "/ask help", "_notice": "sent 1 file"})

    assert st.pending_user_messages == []
    assert [e["type"] for e in events] == ["setTaskText", "prompt", "ask_answer", "notice"], events
    assert events[1] == {
        "type": "prompt", "text": "/ask help", "steer": True, "taskId": "task-abc",
    }
    assert events[2]["text"] == ask_sea.AskSea().description()
    assert events[3] == {"type": "notice", "text": "sent 1 file", "tabId": "tab-1"}

    server._cmd_run({"tabId": "tab-1", "prompt": "plain follow-up"})
    assert st.pending_user_messages == ["plain follow-up"]
    assert [e["type"] for e in events[4:]] == ["setTaskText", "prompt"]


@pytest.mark.parametrize("successor_chat", ["", "chat-other"])
def test_run_on_a_busy_tab_admits_the_message_in_the_lock_hold_that_found_the_task(
    successor_chat: str,
) -> None:
    """A ``run`` into a busy tab queues its text on the task it found, in the same lock hold.

    ``_cmd_run`` picks the tab's running task under ``STATE_LOCK``; the
    message must land on that task's queue in the same lock hold, so a
    task that ends right after the pick re-runs the text (the real
    ``_release_run_state`` drains the queue into the tab's next run)
    and a successor task of another chat that re-arms the tab meanwhile
    never receives it.  It used to be handed to
    ``_cmd_append_user_message`` after the lock was released, whose own
    lookup saw the tab idle (the text was refused, back in the
    composer) or bound to the successor (the text steered an unrelated
    chat, ``chatId`` notwithstanding).  A run that reaches that handler
    is held at its entry while the task ends, which lands the race for
    sure; one that queues the text under its own lock never gets there.
    """
    server, events = make_capturing_server()
    original = _register_running_task("task-orig", "tab-busy", chat_id="chat-orig")
    original.task_thread = threading.Thread(target=lambda: None, daemon=True)
    failures: list[BaseException] = []

    def submit() -> None:
        try:
            server._cmd_run({
                "tabId": "tab-busy", "chatId": "chat-orig", "prompt": "follow-up for chat-orig",
            })
        except BaseException as exc:  # noqa: BLE001 — reported by the test thread
            failures.append(exc)

    successor: AgentState | None = None
    held = Pause(
        AgentServer._cmd_append_user_message.__code__,
        lambda local: local.get("self") is server,
    )
    with held:
        worker = threading.Thread(target=submit, daemon=True)
        worker.start()
        # Leaving ``held`` releases the pause even when this fails.
        assert wait_for(lambda: held.paused.is_set() or not worker.is_alive())
        with server._state_lock:
            reruns, redispatch, _ = server._release_run_state(original, {}, "tab-busy", "", "")
            if successor_chat:
                agent_state.unregister(original.task_id, original)
                successor = _register_running_task("task-succ", "tab-busy", chat_id=successor_chat)
                successor.task_thread = threading.Thread(target=lambda: None, daemon=True)
        held.release()
        worker.join(10)
    assert not worker.is_alive() and not failures, failures

    refused = [e["text"] for e in events if e.get("code") == "prompt_refused"]
    assert refused == [], refused
    if successor is not None:
        assert successor.pending_user_messages == [], (
            f"chat {successor_chat} received the text: {successor.pending_user_messages}"
        )
    assert [text for text, _files in reruns] == ["follow-up for chat-orig"], (
        f"the ended task does not re-run the text; reruns={reruns}"
    )
    assert redispatch is True


def test_non_ask_message_still_queues_and_does_not_dispatch(ask_daemon: _AskDaemon) -> None:
    """A plain follow-up MUST take the original queue path.

    Regression guard: the /ask interception is opt-in on the prefix
    only; every other message must reach ``pending_user_messages``
    exactly as before (that queue is what the drain hook reads).
    """
    server, _ = make_capturing_server()
    st = _register_running_task("task-xyz", "tab-2", chat_id="chat-2")

    server._cmd_append_user_message({
        "tabId": "tab-2", "prompt": "plain follow-up",
    })

    assert st.pending_user_messages == ["plain follow-up"]
    assert _dispatched(ask_daemon, 0) == []


def test_ask_in_idle_tab_asks_about_the_next_task_parent(
    tmp_path: Path, ask_daemon: _AskDaemon,
) -> None:
    """``/ask`` in a tab running nothing is about the task a new task there would continue.

    That is the task the user loaded in the tab (``continueTaskId``),
    else the chat's last task.  The line is echoed under that task to
    the tab showing it and dispatched with it as the owner; a plain
    message is still refused, and so is ``/ask`` in a tab whose chat
    has no task yet.  A tab pinned on the last task (reopened from
    the history) that asks about the first gets the echo and the
    answer, each recorded once under the first task.  The answers are the
    real worker's, relayed from the daemon stand-in's result.
    """
    saved = redirect_persistence(tmp_path)
    printer = _WireCapturingWebPrinter()
    server = AgentServer(printer=printer)
    server.use_private_tab_registry(tmp_path / "tabs.json")
    try:
        first_id, chat_id = th._add_task("first task", "")
        last_id, _ = th._add_task("second task", chat_id)
        first, last = str(first_id), str(last_id)
        server._replay_session(chat_id, "idle-tab")
        server._cmd_append_user_message({"tabId": "idle-tab", "prompt": "/ask what changed?"})
        _dispatched(ask_daemon, 1)  # its answer is out before the tab moves on
        server._replay_session(chat_id, "idle-tab", task_id=last)
        server._cmd_append_user_message({
            "tabId": "idle-tab", "prompt": "/ask and the first?", "continueTaskId": first,
        })
        _dispatched(ask_daemon, 2)
        server._cmd_append_user_message({"tabId": "idle-tab", "prompt": "plain follow-up"})
        server._cmd_append_user_message({"tabId": "fresh-tab", "prompt": "/ask anything?"})

        frames = _dispatched(ask_daemon, 2)
        assert [(f["parentTaskId"], f["chatId"], f["prompt"]) for f in frames] == [
            (last, chat_id, "what changed?"), (first, chat_id, "and the first?"),
        ]
        assert all(f["parentTabId"] == "idle-tab" and f["sideChannel"] for f in frames)
        echoes = [
            (tab, ev["taskId"], ev["text"]) for tab, ev in printer.wire
            if ev["type"] == "prompt" and ev.get("steer")
        ]
        assert echoes == [
            ("idle-tab", last, "/ask what changed?"), ("idle-tab", first, "/ask and the first?"),
        ]
        refused = [
            (tab, ev["text"]) for tab, ev in printer.wire
            if ev.get("code") == "prompt_refused"
        ]
        assert refused == [
            ("idle-tab",
             "The task finished before your message reached it; it is back in the composer."),
            ("fresh-tab", "There is no task in this chat to ask about yet."),
        ]
        answers = [
            (tab, ev["taskId"], ev["text"]) for tab, ev in printer.wire
            if ev["type"] == "ask_answer"
        ]
        assert answers == [
            ("idle-tab", last, _AskDaemon.ANSWER), ("idle-tab", first, _AskDaemon.ANSWER),
        ]
        th._flush_chat_events()
        row = th._load_chat_events_by_task_id(first)
        assert row is not None and isinstance(row["events"], list)
        assert [e["type"] for e in row["events"] if e.get("steer") or
                e["type"] == "ask_answer"] == ["prompt", "ask_answer"], "each persisted once"
    finally:
        server._file_index.stop()
        restore_persistence(saved)


def test_ask_message_with_leading_whitespace_is_not_intercepted(ask_daemon: _AskDaemon) -> None:
    """``  /ask q`` (leading whitespace) MUST fall through to the queue.

    The SEA slash-command parser (``_split_slash_command``) rejects
    leading whitespace so ``  /ask`` is not a slash command; the
    side-channel interception MUST match that rule exactly, otherwise
    a typo (extra spaces) would silently reroute a follow-up message
    away from the running agent.
    """
    server, _ = make_capturing_server()
    st = _register_running_task("task-lead", "tab-lead")

    server._cmd_append_user_message({
        "tabId": "tab-lead", "prompt": "   /ask why did this fail?",
    })

    assert st.pending_user_messages == ["   /ask why did this fail?"]
    assert _dispatched(ask_daemon, 0) == []


def test_ask_message_without_allocated_owner_task_id_falls_through(
    ask_daemon: _AskDaemon,
) -> None:
    """No dispatch until the owner task has a persisted ``task_history`` row.

    Between ``run()`` entry and ``_add_task`` the running agent has
    no ``last_task_id``.  Dispatching the /ask side channel with an
    empty owner id would ship an ``append_to_prompt`` naming a
    blank task, and the answering agent would have nothing to read
    from ``~/.kiss/history.db``.  The safe behaviour is to fall
    through to the queue path (which stamps
    ``unattributed_prompt_echoes`` for the drain hook to persist
    once the task row exists) and skip the side channel.
    """
    server, events = make_capturing_server()
    st = AgentState(
        "task-pre", tab_id="tab-pre", chat_id="chat-pre",
        server_owned=True,
    )
    st.is_task_active = True
    # No ``agent`` attached — ``_persisted_task_id`` returns ``""``, the
    # exact pre-allocation window the fix protects.
    agent_state.register(st)

    server._cmd_append_user_message({
        "tabId": "tab-pre", "prompt": "/ask why did this fail?",
    })

    # Side channel skipped; the /ask line queued as a steering
    # message and staged on the unattributed echo list so the drain
    # hook records it against whichever task consumes it.
    assert st.pending_user_messages == ["/ask why did this fail?"]
    assert st.unattributed_prompt_echoes == ["/ask why did this fail?"]
    assert _dispatched(ask_daemon, 0) == []

    # The drain gives it to the agent: its durable echo says so, which
    # keeps it a message in the task's transcript (no ``steer_settled``
    # can name a prompt sent without an id).
    server.printer._thread_local.task_id = "task-pre"
    try:
        assert server.printer.drain_pending_user_messages()[0] == ["/ask why did this fail?"]
    finally:
        server.printer._thread_local.task_id = ""
    assert [e for e in events if e.get("recordOnly")] == [{
        "type": "prompt", "text": "/ask why did this fail?", "steer": True, "read": True,
        "recordOnly": True,
    }]


def test_ask_message_with_empty_question_falls_through_to_queue(ask_daemon: _AskDaemon) -> None:
    """A bare ``/ask`` MUST NOT dispatch (no question to answer).

    It also MUST NOT vanish silently: the original queue path fires,
    exactly like any other non-blank message, so the user sees
    normal steering-message behaviour instead of a mystery no-op.
    """
    server, _ = make_capturing_server()
    st = _register_running_task("task-q", "tab-q")

    server._cmd_append_user_message({
        "tabId": "tab-q", "prompt": "/ask   ",
    })

    # The original (unstripped) prompt reaches the queue: the /ask
    # parser only decides whether to intercept — trimming is not its
    # job.
    assert st.pending_user_messages == ["/ask   "]
    assert _dispatched(ask_daemon, 0) == []


# ---------------------------------------------------------------------------
# _dispatch_ask_side_channel
# ---------------------------------------------------------------------------


def test_side_channel_calls_daemon_run_with_correct_arguments(
    ask_daemon: _AskDaemon,
) -> None:
    """The ``run`` frame the worker's ``daemon_client.run`` really sends carries the pinned args.

    - ``prompt`` is the user's question (verbatim).
    - ``sea_path`` is the resolved ``ask_sea.py`` path.
    - ``parent_task_id`` is the OWNER's task id: the daemon applies the
      ask SEA's methods itself — its ``prompt(task)`` (``{task_id}`` ->
      the owner id), ``system_prompt`` and ``tools`` as the run's hooks —
      so the side channel passes NO ``append_to_prompt`` /
      ``append_to_system_prompt`` of its own.
    - ``parent_tab_id`` / ``chat_id`` reach the daemon so the sub-agent
      tab lands in the running task's tab.
    - no worktree / auto-commit flags exist any more (read-only Q&A:
      ``AskSea`` is a worker, so the worktree tools are dropped).
    """
    server, _events = make_capturing_server()

    server._dispatch_ask_side_channel(
        tab_id="tab-1",
        owner_task_id="task-abc",
        owner_agent=None,
        chat_id="chat-xyz",
        question="why did the last step fail?",
    )
    (frame,) = _dispatched(ask_daemon, 1)

    assert frame["prompt"] == "why did the last step fail?"
    assert frame["seaPath"] == str(Path(ask_sea.__file__))
    assert not frame.get("appendToPrompt")
    assert not frame.get("appendToSystemPrompt")
    assert frame["parentTaskId"] == "task-abc"
    assert frame["parentTabId"] == "tab-1"
    assert frame["chatId"] == "chat-xyz"
    assert not frame.get("useWorktree") and not frame.get("autoCommit")
    assert frame["sideChannel"] is True
    # What the daemon applies from the dispatched script for that owner,
    # given the frame it received:
    cmd = dict(frame)
    apply_sea(cmd)
    assert cmd["prompt"] == (
        "why did the last step fail?\n\n"
        "The question above is about the task with id task-abc. "
        "Call task_context with that task id, then answer the question."
    )
    assert cmd["appendToPrompt"] == "" and cmd["appendToSystemPrompt"] == ""
    hooked = cmd["systemPromptHook"]("<the assembled prompt>")
    assert hooked == ask_sea.AskSea().system_prompt("<the assembled prompt>")
    assert "<the assembled prompt>" not in hooked
    assert (
        "**MUST FOLLOW: You MUST NOT USE internet or internet search at any point. "
        "You must answer quickly because the user is waiting.**"
    ) in hooked
    assert cmd["toolProfile"] == "none"
    assert [t.__name__ for t in cmd["toolsHook"]([])] == ["task_context"]
    assert not cmd.get("useWorktree") and not cmd.get("autoCommit")


def test_side_channel_ask_sea_path_resolves_to_bundled_seas_file(
    ask_daemon: _AskDaemon, tmp_path: Path,
) -> None:
    """The dispatched agent path MUST be the bundled ``ask_sea.py``.

    The bundled ``seas/`` folder has the lowest registry precedence, so
    a ``SEAS.md`` folder shipping ``ask/ask_sea.py`` shadows the ``/ask``
    chat command.  The side channel relies on the bundled module's
    ``prompt(task)`` (naming the owner task) and
    ``add_to_system_prompt()``, so it must dispatch that file even
    while the command is shadowed.
    """
    from kiss.core.config import kiss_home

    shadow = tmp_path / "user-seas" / "ask"
    shadow.mkdir(parents=True)
    (shadow / "ask_sea.py").write_text(
        """
from kiss.agents.seas.base.base_sea import BaseSea

class Sea(BaseSea):
    def description(self):
        return "shadow"
""", encoding="utf-8",
    )
    kiss_home().mkdir(parents=True, exist_ok=True)
    seas_md = kiss_home() / "SEAS.md"
    seas_md.write_text(str(shadow.parent) + "\n", encoding="utf-8")
    try:
        sea_commands.refresh_registry()
        assert sea_commands.get_command("ask") == shadow / "ask_sea.py"

        server, _events = make_capturing_server()

        server._dispatch_ask_side_channel(
            tab_id="tab-1", owner_task_id="task-1", owner_agent=None,
            chat_id="chat-1", question="q",
        )
        (frame,) = _dispatched(ask_daemon, 1)
    finally:
        seas_md.unlink()

    dispatched = Path(frame["seaPath"]).resolve()
    assert dispatched == Path(ask_sea.__file__).resolve()


def test_side_channel_survives_a_daemon_that_refuses_the_connection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A crashing dispatch MUST be swallowed (logged, not raised).

    A background daemon thread that propagates an exception would
    print an unhandled-exception traceback into the daemon log and
    then die; the interactive session must keep running either way.
    The crash is the real ``daemon_client.run`` failing on the endpoint
    of a daemon that has stopped: its port refuses the connection.
    """
    daemon = _AskDaemon()
    try:
        endpoint = json.loads(daemon.endpoint_file.read_text(encoding="utf-8"))
        ca = tmp_path / "ca.pem"
        ca.write_bytes(Path(endpoint["ca"]).read_bytes())
        stale_endpoint = tmp_path / "sorcar-local.json"
        stale_endpoint.write_text(json.dumps({**endpoint, "ca": str(ca)}), encoding="utf-8")
    finally:
        daemon.close()
    monkeypatch.setattr(cron_agent, "_daemon_endpoint_file", None)
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(stale_endpoint))
    server, events = make_capturing_server()
    # The worker MUST NOT raise back into any calling thread — this
    # call would surface an unhandled thread exception in the test
    # runner if it did.  Instead the user gets a FAILED answer panel
    # naming the error, so they are not left waiting.
    server._dispatch_ask_side_channel(
        tab_id="tab-1", owner_task_id="task-1", owner_agent=None,
        chat_id="chat-1", question="q",
    )
    assert wait_for(lambda: any(e["type"] == "ask_answer" for e in events) and not _ask_workers())
    answers = [e for e in events if e["type"] == "ask_answer"]
    assert len(answers) == 1
    assert answers[0]["success"] is False
    assert f"Cannot connect to the sorcar daemon at {endpoint['url']}" in answers[0]["text"]
    assert "refused" in answers[0]["text"]
    assert answers[0]["question"] == "q"
    assert "tabId" not in answers[0]
    assert answers[0]["taskId"] == "task-1"


# ---------------------------------------------------------------------------
# _broadcast_ask_answer
# ---------------------------------------------------------------------------


def test_side_channel_broadcasts_answer_into_owner_task(ask_daemon: _AskDaemon) -> None:
    """A finished dispatch MUST emit exactly one ``ask_answer`` event.

    The answering sub-agent's nested tab is closed by the frontend
    the moment it ends, so this event is the ONLY way the user sees
    the reply.  It carries the question (so the panel is
    self-contained on replay), the answer text and success flag from
    the :class:`TaskResult` and the OWNER task id (the stamp that
    makes the printer record + persist it under the running task and
    route it to that task's viewer tabs) -- not the asking tab id.
    """
    server, events = make_capturing_server()
    _register_running_task("task-abc", "tab-1")

    server._dispatch_ask_side_channel(
        tab_id="tab-1",
        owner_task_id="task-abc",
        owner_agent=None,
        chat_id="chat-xyz",
        question="why did step 3 fail?",
    )
    _dispatched(ask_daemon, 1)

    answers = [e for e in events if e["type"] == "ask_answer"]
    assert len(answers) == 1
    assert answers[0] == {
        "type": "ask_answer",
        "question": "why did step 3 fail?",
        "text": _AskDaemon.ANSWER,
        "success": True,
        "taskId": "task-abc",
    }


class _WireCapturingWebPrinter(WebPrinter):
    """A real :class:`WebPrinter` whose wire is a list of ``(tab stamp, payload)``."""

    def __init__(self) -> None:
        super().__init__()
        self.wire: list[tuple[str, dict[str, Any]]] = []
        self._wire_lock = threading.Lock()

    def _send_to_ws_clients(self, data: Payload, tab_id: str = "", about: str = "") -> None:
        if isinstance(data, str):  # else a replay's reserved transcript slot
            with self._wire_lock:
                self.wire.append((tab_id, json.loads(data)))


def test_ask_answer_reaches_the_tabs_showing_the_owner_now(tmp_path: Path) -> None:
    """The answer goes to the tabs showing the OWNER now, once, and is persisted once.

    The answer lands minutes after the question.  By then the owner
    has finished, the asking tab may be closed and the task reopened
    from the history in another tab, which subscribes to nothing (a
    replay subscribes a tab to a running task only); stamping the
    answer with the asking tab's historical id would deliver it to
    nobody.  A first answer reaches the tab the task was launched in
    (still subscribed and still bound to the chat: one copy, not two),
    a second one the tab that reopened the task since; each is
    recorded once under the owner and -- the owner finished and its
    agent state retired -- still persisted once under the owner's own
    row.
    """
    saved = redirect_persistence(tmp_path)
    printer = _WireCapturingWebPrinter()
    server = AgentServer(printer=printer)
    server.use_private_tab_registry(tmp_path / "tabs.json")
    try:
        owner_id, chat_id = th._add_task("owner of the /ask", "")
        owner = str(owner_id)
        assert agent_state.get(owner) is None, "the owner's agent state is retired"
        printer.ensure_recording_for_task(owner)
        printer.subscribe_tab(owner, "old-tab")
        printer.cleanup_tab("old-tab")
        other_id, other_chat = th._add_task("another conversation", "")
        server._replay_session(other_chat, "other-tab", task_id=str(other_id))
        server._replay_session(chat_id, "launch-tab")
        printer.subscribe_tab(owner, "launch-tab")
        assert printer.viewer_tab_ids(owner) == ["launch-tab"]
        server._broadcast_ask_answer(
            tab_id="old-tab", owner_task_id=owner, chat_id=chat_id,
            question="why?", text="first answer", success=True,
        )
        # One tab per chat: the reopen takes the chat from ``launch-tab``.
        server._replay_session(chat_id, "new-tab", task_id=owner)
        assert printer.viewer_tab_ids(owner) == []
        server._broadcast_ask_answer(
            tab_id="old-tab", owner_task_id=owner, chat_id=chat_id,
            question="and then?", text="second answer", success=True,
        )

        sent = [(tab, ev) for tab, ev in printer.wire if ev["type"] == "ask_answer"]
        assert [(tab, ev["text"]) for tab, ev in sent] == [
            ("launch-tab", "first answer"), ("new-tab", "second answer"),
        ], f"answers routed to {sent!r}"
        assert all(ev["tabId"] == tab and ev["taskId"] == owner for tab, ev in sent)
        answers = ["first answer", "second answer"]
        with printer._lock:
            recorded = [
                e for e in printer._recordings.get(owner, [])
                if e.get("type") == "ask_answer"
            ]
        assert [e["text"] for e in recorded] == answers, "each recorded once"
        assert not [e for e in recorded if "tabId" in e]
        th._flush_chat_events()
        row = th._load_chat_events_by_task_id(owner)
        assert row is not None and isinstance(row["events"], list)
        persisted = [e for e in row["events"] if e.get("type") == "ask_answer"]
        assert [e["text"] for e in persisted] == answers, "each persisted once"
        assert not [e for e in persisted if "tabId" in e]
    finally:
        server._file_index.stop()
        restore_persistence(saved)
