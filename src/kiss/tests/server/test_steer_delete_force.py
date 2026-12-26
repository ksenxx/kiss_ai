# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""A message typed into a running task can be edited, deleted or forced while it waits.

The daemon queues such a message (``AgentState.pending_user_messages``)
until the agent's next model step reads it.  While it waits the chat
page shows an Edit, a Delete and a Force button on it, so the daemon
tells the page which messages wait and when one stops waiting:

* the steering echo of a message that is in the queue when it is echoed
  carries ``queued: True``;
* a ``steer_settled`` event names the messages (``promptIds``) the agent
  has read, or, with ``deleted: True``, the ones a ``deleteSteerMessage``
  command took out of the queue.  It is recorded and persisted with the
  task, so a replayed transcript ends in the same state.

An ``editSteerMessage`` command gives a message that still waits a new
text: the agent reads that one, and a ``steer_edited`` event, recorded
and persisted like ``steer_settled``, gives it to every page.

A ``forceSteerMessage`` command ends the step the agent is in (the
model call in flight, or the tool call in progress and the calls after
it), so that the agent's next step reads the message at once.

The tests drive a real server, printer and history database
(``_Harness``); the drain is the agent's own pre-step hook.  The Force
tests run a real agent loop against the scripted local Messages server.
``TestEditOverTheDaemon`` sends the edit to a real daemon over its local
WebSocket and plays the frames its pages received into the real chat
page (jsdom).
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import threading
import time
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas.timeline import history as timeline_history
from kiss.core import step_interrupt, tool_interrupt
from kiss.core.config import DEFAULT_CONFIG
from kiss.core.kiss_agent import STEP_INTERRUPTED_NOTE, KISSAgent
from kiss.core.models.anthropic_model import AnthropicModel
from kiss.server import agent_state, commands
from kiss.server.agent_state import AgentState
from kiss.server.json_printer import owed_files, prompt_ids_of
from kiss.server.server import AgentServer
from kiss.server.web_server import WebPrinter
from kiss.tests.core import local_anthropic_server as anthropic_server
from kiss.tests.persistence_helpers import keep_leftover_worker
from kiss.tests.server.conftest import _runs, join_run_workers
from kiss.tests.server.parallel_agent_harness import tool_call_response
from kiss.tests.server.pause import Pause, Pauses, on_thread
from kiss.tests.server.test_sent_file_previews import _Daemon, _page_shows
from kiss.tests.server.test_subagent_prompt_inject_stop import (
    _Harness,
    isolated_db,  # noqa: F401 - pytest fixture
)

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
DEADLINE_S = 15.0

# The two tests of TestQueuedEchoAndSettle's leftover-worker scenario.
_LEFTOVER_TESTS = '''
import threading

import pytest

from kiss.agents.sorcar import persistence
from kiss.server import agent_state
from kiss.tests.persistence_helpers import keep_leftover_worker
from kiss.tests.server.test_subagent_prompt_inject_stop import isolated_db  # noqa: F401

seen = {}
release = threading.Event()


def admit_late():
    release.wait(30)
    seen["late"] = persistence._DB_PATH
    agent_state.register(agent_state.AgentState("late-admission"))


@pytest.mark.usefixtures("isolated_db")
def test_leaves_a_worker():
    seen["own"] = persistence._DB_PATH
    worker = threading.Thread(target=admit_late, daemon=True)
    worker.start()
    keep_leftover_worker(worker)
    threading.Timer(1.0, release.set).start()


def test_after_it():
    assert seen["late"] == seen["own"] != persistence._DB_PATH
    assert agent_state.get("late-admission") is None
'''


def _steer(h: _Harness, text: str, prompt_id: str = "", **extra: Any) -> None:
    """Type *text* into the running parent task's tab."""
    cmd: dict[str, Any] = {"type": "appendUserMessage", "prompt": text, "tabId": "tab-parent"}
    if prompt_id:
        cmd["promptId"] = prompt_id
    h.server._handle_command({**cmd, **extra})


def _steer_tab(server: AgentServer, tab_id: str, text: str, prompt_id: str) -> None:
    """Type *text* into the running task of *tab_id*."""
    server._handle_command({
        "type": "appendUserMessage", "prompt": text, "tabId": tab_id, "promptId": prompt_id,
    })


def _drain(h: _Harness) -> list[str]:
    """Run the parent agent's pre-step hook; return the user messages it gave the model."""
    model = AnthropicModel("claude-steer-test", api_key="test-key")
    model.initialize("the task")
    h.parent.printer = h.printer
    h.printer._thread_local.task_id = h.parent_task_id
    try:
        h.parent._drain_pending_user_messages(model)
    finally:
        h.printer._thread_local.task_id = ""
    return [str(m["content"]) for m in model.conversation[1:]]


def _events(rows: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [e for e in rows if e.get("type") == kind]


def _echo(rows: list[dict[str, Any]], text: str) -> dict[str, Any]:
    echoes = [e for e in _events(rows, "prompt") if e.get("text") == text]
    assert len(echoes) == 1, f"one echo of {text!r} expected, got {echoes}"
    return echoes[0]


class _Heard(WebPrinter):
    """A printer that also keeps what it is asked to send.

    The echo of a message typed into a task that has no row yet goes
    to the tab and is recorded nowhere, and neither is the refusal of
    an edit, which goes to its sender's connection.
    """

    def __init__(self) -> None:
        super().__init__()
        self.heard: list[dict[str, Any]] = []

    def broadcast(self, event: dict[str, Any]) -> None:
        """Keep a copy of *event*, then send it."""
        self.heard.append(dict(event))
        super().broadcast(event)


def _type_before_the_row(server: AgentServer, printer: _Heard, state: AgentState) -> None:
    """Type a message into tab ``t-start`` before its run has a row; delete and edit them.

    *state* is the admitted run's, its worker held at ``_run_task``;
    "before the announcement" was typed while its dispatch was held.
    """
    _steer_tab(server, "t-start", "before the row", "p-2")
    for text in ("before the announcement", "before the row"):
        echo = _echo(printer.heard, text)
        assert echo.get("queued") is True, f"no buttons on {text!r}: {echo}"
        assert "taskId" not in echo
    # Such a message is deleted like any other; the durable echo
    # the run owed it goes with it, and its tab is told.
    server._handle_command({
        "type": "deleteSteerMessage", "tabId": "t-start", "promptIds": ["p-1"],
    })
    assert state.pending_user_messages == ["before the row"]
    assert state.unattributed_prompt_echoes == ["before the row"]
    settled = _events(printer.heard, "steer_settled")
    assert [(e["promptIds"], e.get("deleted"), e.get("tabId")) for e in settled] == [
        (["p-1"], True, "t-start"),
    ]
    # And edited like any other: the echo the run owes it reads
    # the new text, and its tab is told.
    server._handle_command({
        "type": "editSteerMessage", "tabId": "t-start", "promptIds": ["p-2"],
        "text": "before the row, reworded",
    })
    assert state.pending_user_messages == ["before the row, reworded"]
    [owed] = state.unattributed_prompt_echoes
    assert (str(owed), prompt_ids_of(owed), owed_files(owed)) == (
        "before the row, reworded", ["p-2"], [],
    )
    edited = _events(printer.heard, "steer_edited")
    assert [(e["promptIds"], e["text"], e.get("tabId"), "taskId" in e) for e in edited] == [
        (["p-2"], "before the row, reworded", "t-start", False),
    ]


@pytest.mark.usefixtures("isolated_db")
class TestQueuedEchoAndSettle:
    def test_waiting_message_is_flagged_and_settled_by_the_drain(self) -> None:
        h = _Harness()
        _steer(h, "FOCUS ON THE LOGIN BUG", "p-1")
        assert _echo(h.recording(h.parent_task_id), "FOCUS ON THE LOGIN BUG")["queued"] is True
        assert not _events(h.recording(h.parent_task_id), "steer_settled")

        said = _drain(h)
        assert said == [
            "User says: FOCUS ON THE LOGIN BUG. "
            "Take the message into account and finish your task."
        ]
        for rows in (h.recording(h.parent_task_id), h.persisted_events(h.parent_task_id)):
            assert _echo(rows, "FOCUS ON THE LOGIN BUG")["queued"] is True
            settled = _events(rows, "steer_settled")
            assert [(e["promptIds"], e.get("deleted")) for e in settled] == [(["p-1"], None)]
            kinds = [e["type"] for e in rows if e.get("type") in ("prompt", "steer_settled")]
            assert kinds[-2:] == ["prompt", "steer_settled"], "the echo comes first"
        # Nothing waits any more: a second drain settles nothing.
        assert _drain(h) == []
        assert len(_events(h.recording(h.parent_task_id), "steer_settled")) == 1

    def test_message_without_an_id_cannot_be_addressed(self) -> None:
        h = _Harness()
        _steer(h, "no id on this one")
        assert "queued" not in _echo(h.recording(h.parent_task_id), "no id on this one")
        assert len(_drain(h)) == 1
        assert not _events(h.recording(h.parent_task_id), "steer_settled")

    def test_message_typed_while_the_run_starts_waits_with_its_buttons(
        self, tmp_path: Path,
    ) -> None:
        """Typed before the run announced itself, or before its task has a row.

        The real ``_cmd_run``, parked by a ``Pause`` (which replaces no
        code) where each of the two messages is typed: its dispatch
        before the run is announced, its worker before the task's row.
        """
        printer = _Heard()
        server = AgentServer(printer)
        cmd = {
            "type": "run", "tabId": "t-start", "chatId": "", "prompt": "the task",
            "workDir": str(tmp_path), "seaPath": str(tmp_path / "does-not-exist.py"),
        }
        earlier = set(threading.enumerate())
        dispatch = threading.Thread(target=server._cmd_run, args=(cmd,), daemon=True)
        announcing = Pause(
            server._registry_update_tab.__func__.__code__,  # type: ignore[attr-defined]
            partial(on_thread, dispatch),
        )
        starting = Pause(
            server._run_task.__func__.__code__, partial(_runs, cmd),  # type: ignore[attr-defined]
        )
        try:
            with Pauses(announcing, starting):
                try:
                    dispatch.start()
                    assert announcing.paused.wait(DEADLINE_S), "the dispatch never published it"
                    _steer_tab(server, "t-start", "before the announcement", "p-1")
                    assert not _events(printer.heard, "prompt"), "the announcement echoes it"
                    announcing.release()
                    assert starting.paused.wait(DEADLINE_S), "the worker never reached _run_task"
                    dispatch.join(DEADLINE_S)
                    assert not dispatch.is_alive() and not announcing.expired
                    state = agent_state.agent_states[cmd["_state_key"]]
                    _type_before_the_row(server, printer, state)
                    assert not starting.expired, "the worker went on before the test ended"
                finally:
                    # As the daemon's shutdown does: a dispatch the gates
                    # still hold (or that is late to them) admits no worker
                    # once they open.
                    with server._state_lock:
                        server._shutdown_stopping = True
                    # Stop the parked run: its waiting message starts no run of its own.
                    admitted = agent_state.get(cmd.get("_state_key", ""))
                    if admitted is not None and admitted.stop_event is not None:
                        admitted.stop_event.set()
        finally:
            if dispatch.ident is not None:
                dispatch.join(DEADLINE_S)
                if dispatch.is_alive():
                    # The test's database and registry (isolated_db) are
                    # kept, and its late admission removed, once it has ended.
                    keep_leftover_worker(dispatch)
            join_run_workers(earlier, timeout=DEADLINE_S)
        assert not dispatch.is_alive()

    def test_a_dispatch_left_running_keeps_its_database_and_registry(
        self, tmp_path: Path,
    ) -> None:
        """``isolated_db`` is retired only once a worker its test left has ended.

        Two tests run in a pytest of their own: the first leaves a worker,
        held on an event, that later reads the database path and admits a
        state; the second, once it has ended, sees that the worker wrote to
        the first test's database and that its admission was removed.
        """
        tests = tmp_path / "test_leftover.py"
        tests.write_text(_LEFTOVER_TESTS)
        env = {**os.environ, "KISS_HOME": str(tmp_path / "home")}
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
             "-p", "kiss.tests.conftest", "-p", "kiss.tests.server.conftest", str(tests)],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
        )
        assert done.returncode == 0, done.stdout + done.stderr
        assert "2 passed" in done.stdout, done.stdout

    def test_follow_up_task_is_not_a_waiting_message(self) -> None:
        """A ``<task>`` message is a later task of its own, not steering."""
        h = _Harness()
        _steer(h, "<task>write the changelog</task>", "p-task")
        assert h.parent_state.pending_user_messages == []
        assert h.parent_state.queued_followup_tasks == ["write the changelog"]
        echo = _echo(h.recording(h.parent_task_id), "<task>write the changelog</task>")
        assert "queued" not in echo


@pytest.mark.usefixtures("isolated_db")
class TestDeleteSteerMessage:
    def test_delete_takes_the_message_and_its_files_out_of_the_queue(self) -> None:
        h = _Harness()
        wire = {
            "name": "shot.png", "mimeType": "image/png",
            "data": base64.b64encode(PNG).decode("ascii"),
        }
        _steer(h, "use this screenshot", "p-1", attachments=[wire])
        _steer(h, "and mind the tests", "p-2")
        h.server._handle_command({
            "type": "deleteSteerMessage", "tabId": "tab-parent", "promptIds": ["p-1"],
        })
        state = h.parent_state
        assert state.pending_user_messages == ["and mind the tests"]
        assert state.pending_user_attachments == [[]], "the files went with their message"
        for rows in (h.recording(h.parent_task_id), h.persisted_events(h.parent_task_id)):
            settled = _events(rows, "steer_settled")
            assert [(e["promptIds"], e.get("deleted")) for e in settled] == [(["p-1"], True)]
        # The agent reads the message that stayed, and only that one.
        assert _drain(h) == [
            "User says: and mind the tests. Take the message into account and finish your task."
        ]
        settled = _events(h.recording(h.parent_task_id), "steer_settled")
        assert [(e["promptIds"], e.get("deleted")) for e in settled] == [
            (["p-1"], True), (["p-2"], None),
        ]

    def test_delete_of_a_message_the_agent_has_read_changes_nothing(self) -> None:
        h = _Harness()
        _steer(h, "already on its way", "p-1")
        assert len(_drain(h)) == 1
        before = h.recording(h.parent_task_id)
        h.server._handle_command({
            "type": "deleteSteerMessage", "tabId": "tab-parent", "promptIds": ["p-1"],
        })
        assert h.recording(h.parent_task_id) == before
        assert not [e for e in before if e.get("deleted")]

    def test_delete_from_a_viewer_tab_reaches_the_task_it_shows(self) -> None:
        """A tab that views a sub-agent's running task deletes from that task's queue."""
        h = _Harness()
        h.server._handle_command({
            "type": "appendUserMessage", "prompt": "for the sub-agent",
            "promptId": "p-sub", "tabId": h.viewer_tab,
        })
        assert h.sub_state.pending_user_messages == ["for the sub-agent"]
        h.server._handle_command({
            "type": "deleteSteerMessage", "tabId": h.viewer_tab, "promptIds": ["p-sub"],
        })
        assert h.sub_state.pending_user_messages == []
        settled = _events(h.recording(h.sub_task_id), "steer_settled")
        assert [(e["promptIds"], e.get("deleted")) for e in settled] == [(["p-sub"], True)]
        assert not _events(h.recording(h.parent_task_id), "steer_settled")

    @pytest.mark.parametrize("cmd", [
        {"tabId": "tab-parent"},
        {"tabId": "tab-parent", "promptIds": "p-1"},
        {"tabId": "tab-parent", "promptIds": [7, None]},
        {"tabId": "tab-parent", "promptIds": ["someone-else"]},
        {"tabId": "tab-idle", "promptIds": ["p-1"]},
    ])
    def test_delete_that_names_no_waiting_message_is_ignored(self, cmd: dict[str, Any]) -> None:
        h = _Harness()
        _steer(h, "stay where you are", "p-1")
        h.server._handle_command({"type": "deleteSteerMessage", **cmd})
        assert h.parent_state.pending_user_messages == ["stay where you are"]
        assert not _events(h.recording(h.parent_task_id), "steer_settled")


@pytest.mark.usefixtures("isolated_db")
class TestEditSteerMessage:
    def test_edit_gives_the_waiting_message_its_new_text(self) -> None:
        h = _Harness()
        wire = {
            "name": "shot.png", "mimeType": "image/png",
            "data": base64.b64encode(PNG).decode("ascii"),
        }
        _steer(h, "fix the logn bug", "p-1", attachments=[wire])
        _steer(h, "and mind the tests", "p-2")
        h.server._handle_command({
            "type": "editSteerMessage", "tabId": "tab-parent", "promptIds": ["p-1"],
            "text": "fix the login bug", "editId": "e-1",
        })
        state = h.parent_state
        assert state.pending_user_messages == ["fix the login bug", "and mind the tests"]
        # The message is the one that was sent, reworded: its id and its file stay.
        assert [prompt_ids_of(m) for m in state.pending_user_messages] == [["p-1"], ["p-2"]]
        assert [len(files) for files in state.pending_user_attachments] == [1, 0]
        for rows in (h.recording(h.parent_task_id), h.persisted_events(h.parent_task_id)):
            # The event names the edit as the page that sent it did.
            edited = _events(rows, "steer_edited")
            assert [(e["promptIds"], e["text"], e["editId"]) for e in edited] == [
                (["p-1"], "fix the login bug", "e-1"),
            ]
            assert rows.index(edited[0]) > rows.index(_echo(rows, "fix the logn bug"))
        # A second edit rewords it again, and the agent reads the last text.
        h.server._handle_command({
            "type": "editSteerMessage", "tabId": "tab-parent", "promptIds": ["p-1"],
            "text": "fix the login bug first",
        })
        *said, files = _drain(h)
        assert said == [
            "User says: fix the login bug first. "
            "Take the message into account and finish your task.",
            "User says: and mind the tests. Take the message into account and finish your task.",
        ]
        assert files.startswith("[files the user attached") and ".png" in files
        kinds = [
            (e["type"], e.get("text", ""))
            for e in h.persisted_events(h.parent_task_id)
            if e["type"] in ("steer_edited", "steer_settled")
        ]
        assert kinds == [
            ("steer_edited", "fix the login bug"),
            ("steer_edited", "fix the login bug first"),
            ("steer_settled", ""),
        ]

    def test_edit_from_a_viewer_tab_reaches_the_task_it_shows(self) -> None:
        h = _Harness()
        h.server._handle_command({
            "type": "appendUserMessage", "prompt": "for the sub-agent",
            "promptId": "p-sub", "tabId": h.viewer_tab,
        })
        h.server._handle_command({
            "type": "editSteerMessage", "tabId": h.viewer_tab, "promptIds": ["p-sub"],
            "text": "for the sub-agent alone",
        })
        assert h.sub_state.pending_user_messages == ["for the sub-agent alone"]
        edited = _events(h.recording(h.sub_task_id), "steer_edited")
        assert [(e["promptIds"], e["text"]) for e in edited] == [
            (["p-sub"], "for the sub-agent alone"),
        ]
        assert not _events(h.recording(h.parent_task_id), "steer_edited")

    @pytest.mark.parametrize(("cmd", "reason"), [
        ({"tabId": "tab-parent", "promptIds": ["p-1"], "text": " \n"}, commands.STEER_EDIT_EMPTY),
        ({"tabId": "tab-parent", "promptIds": ["p-1"], "text": 7}, commands.STEER_EDIT_EMPTY),
        ({"tabId": "tab-parent", "promptIds": ["p-1"]}, commands.STEER_EDIT_EMPTY),
        ({"tabId": "tab-parent", "promptIds": ["p-read"], "text": "x"}, commands.STEER_EDIT_GONE),
        ({"tabId": "tab-parent", "promptIds": ["nobody"], "text": "x"}, commands.STEER_EDIT_GONE),
        ({"tabId": "tab-parent", "promptIds": "p-1", "text": "x"}, commands.STEER_EDIT_GONE),
        ({"tabId": "tab-idle", "promptIds": ["p-1"], "text": "x"}, commands.STEER_EDIT_GONE),
    ])
    def test_edit_that_changes_no_waiting_message_is_refused(
        self, cmd: dict[str, Any], reason: str,
    ) -> None:
        """No text, or no message that waits: the sender is told why, and nothing changes."""
        printer = _Heard()
        h = _Harness(printer)
        _steer(h, "read by now", "p-read")
        assert len(_drain(h)) == 1
        _steer(h, "stay as you are", "p-1")
        before = h.recording(h.parent_task_id)
        sent = {"type": "editSteerMessage", "connId": "conn-1", "editId": "e-9", **cmd}
        h.server._handle_command(sent)
        assert h.parent_state.pending_user_messages == ["stay as you are"]
        assert h.recording(h.parent_task_id) == before, "a refusal is no event of the task"
        # The refusal names the message and the edit, and goes to the connection that
        # sent the edit.
        refusal = {
            "type": "error", "text": reason, "code": "steer_edit_refused", "editId": "e-9",
            "tabId": cmd["tabId"], "connId": "conn-1",
        }
        if isinstance(cmd.get("promptIds"), list):
            refusal["promptIds"] = cmd["promptIds"]
        assert _events(printer.heard, "error") == [refusal]


class _Loop:
    """A real agent loop on a thread of its own, as the harness's parent task.

    Its model is the scripted local Messages server at *url* and its
    pre-step hook the parent agent's own drain of the task's queue,
    after *before_drain* when given.  The loop runs for the ``with``
    block; leaving it lets a reply held on *hold* and a waiting tool
    go, joins the loop (20 s) and raises what the loop raised.
    """

    def __init__(
        self, h: _Harness, monkeypatch: pytest.MonkeyPatch, url: str, before_drain: Any = None,
        hold: threading.Event | None = None,
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
        monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
        self.h = h
        self.before_drain = before_drain
        self.hold = hold
        self.waiting = threading.Event()
        self.ending = threading.Event()
        self.errors: list[BaseException] = []
        self.marks: list[str] = []
        self.agent = KISSAgent("forced")
        self.agent.pre_step_hook = self.read_queue
        h.parent.printer = h.printer
        self.thread = threading.Thread(target=self.run, daemon=True)
        h.parent_state.task_thread = self.thread

    def __enter__(self) -> _Loop:
        self.thread.start()
        return self

    def __exit__(self, exc_type: object, *_exc: object) -> None:
        self.ending.set()
        if self.hold is not None:
            self.hold.set()
        self.thread.join(20)
        assert not self.thread.is_alive(), "the agent loop did not end"
        if self.errors and exc_type is None:
            raise self.errors[0]

    def read_queue(self, model: Any) -> None:
        """The pre-step hook."""
        if self.before_drain is not None:
            self.before_drain()
        self.h.parent._drain_pending_user_messages(model)

    def wait_tool(self) -> str:
        """Wait for a minute, as a long command does."""
        self.waiting.set()
        tool_interrupt.wait_interruptible(self.ending, 60)
        return "waited"

    def mark(self, note: str) -> str:
        """Leave a mark.

        Args:
            note: The mark.
        """
        self.marks.append(note)
        return "marked"

    def run(self) -> None:
        """The thread's body: the run, as the parent task, with what it raised kept."""
        self.h.printer._thread_local.task_id = self.h.parent_task_id
        try:
            self.agent.run(
                model_name=anthropic_server.MODEL,
                prompt_template="Wait, leave a mark, then finish.",
                tools=[self.wait_tool, self.mark],
                max_steps=5,
                max_budget=50.0,
                verbose=False,
            )
        except BaseException as exc:  # noqa: BLE001 - raised in the test's thread
            self.errors.append(exc)


_FINISH = anthropic_server.tool_use_message("finish", {"result": "<p>done</p>"}, 21_000, "toolu_9")
_FORCE = {"type": "forceSteerMessage", "tabId": "tab-parent", "promptIds": ["p-1"]}


def _streamed(requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [request for request in requests if request.get("stream")]


@pytest.mark.usefixtures("isolated_db")
class TestForceSteerMessage:
    @pytest.mark.parametrize("thinking", [False, True])
    def test_force_ends_the_step_and_the_agent_reads_the_message_next(
        self, monkeypatch: pytest.MonkeyPatch, thinking: bool,
    ) -> None:
        """Forced while the model thinks, or while the first of two tool calls runs."""
        h = _Harness()
        hold = threading.Event()
        first = anthropic_server.tool_use_message("wait_tool", {}, 20_000, "toolu_1")
        then = anthropic_server.tool_use_message("mark", {"note": "after"}, 0, "toolu_2")
        script = [{**first, "then": [then], **({"hold": hold} if thinking else {})}, _FINISH]
        with (
            anthropic_server.serve(script) as (url, requests),
            _Loop(h, monkeypatch, url, hold=hold) as loop,
        ):
            if thinking:
                deadline = time.monotonic() + 20
                while not _streamed(requests):
                    assert loop.thread.is_alive(), f"the loop ended unasked: {loop.errors}"
                    assert time.monotonic() < deadline, "the loop never asked the model"
                    time.sleep(0.01)
            else:
                assert loop.waiting.wait(20)
            _steer(h, "look at this first", "p-1")
            h.server._handle_command(dict(_FORCE))
            loop.thread.join(20)
            assert not loop.thread.is_alive()
            sent = _streamed(requests)
        # Neither call of the first reply ran to its end, and the next
        # request carries the message.
        assert loop.marks == []
        assert loop.waiting.is_set() is not thinking
        assert len(sent) == 2 and loop.agent.step_count == 2
        assert "User says: look at this first" in json.dumps(sent[1]["messages"][-1])
        assert (STEP_INTERRUPTED_NOTE in json.dumps(sent[1]["messages"])) is not thinking
        # The drain settled the message: its buttons go.
        settled = _events(h.recording(h.parent_task_id), "steer_settled")
        assert [(e["promptIds"], e.get("deleted")) for e in settled] == [(["p-1"], None)]

    def test_request_made_before_the_drain_does_not_outlive_it(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The step that reads the message is not the one a Force for it ends."""
        h = _Harness()
        _steer(h, "look at this first", "p-1")

        def force() -> None:
            h.server._handle_command(dict(_FORCE))
            assert step_interrupt.requested()

        with anthropic_server.serve([_FINISH]) as (url, requests):
            with _Loop(h, monkeypatch, url, before_drain=force) as loop:
                loop.thread.join(20)
            sent = _streamed(requests)
        assert len(sent) == 1 and loop.agent.step_count == 1
        assert "User says: look at this first" in json.dumps(sent[0]["messages"])

    @pytest.mark.parametrize("cmd", [
        {"tabId": "tab-parent", "promptIds": ["someone-else"]},
        {"tabId": "tab-idle", "promptIds": ["p-1"]},
        # The task's thread has not started: there is no step to end.
        {"tabId": "tab-parent", "promptIds": ["p-1"]},
    ])
    def test_force_that_reaches_no_step_changes_nothing(self, cmd: dict[str, Any]) -> None:
        h = _Harness()
        _steer(h, "stay where you are", "p-1")
        h.server._handle_command({"type": "forceSteerMessage", **cmd})
        assert h.parent_state.pending_user_messages == ["stay where you are"]
        assert not _events(h.recording(h.parent_task_id), "steer_settled")


class TestEditOverTheDaemon(_Daemon):
    """``editSteerMessage`` sent to a real daemon by the pages of two devices."""

    def test_an_edit_reaches_the_agent_every_page_and_a_reload(self) -> None:
        a = self.page("a")
        self.model.hold()
        self.model.script = [tool_call_response("Bash", {"command": "true", "description": "Wait"})]
        self.send(a, "submit", "long task", [])
        self.until(lambda: len(self.model.requests) == 1, "the held model call")
        task = self.row("long task")
        b = self.second_device("b", a)
        self.send(a, "appendUserMessage", "fix the logn bug", [], promptId="p-1")
        for page in (a, b):
            self.assertIs(self.wait(page, "prompt", text="fix the logn bug")["queued"], True)
        # The other device edits the message: both are given its new text.
        edit = {"type": "editSteerMessage", "tabId": a.tab_id, "promptIds": ["p-1"]}
        b.send({**edit, "text": "fix the login bug", "editId": "e-1"})
        for page in (a, b):
            edited = self.wait(page, "steer_edited")
            self.assertEqual(
                (edited["promptIds"], edited["text"], edited["taskId"], edited["editId"]),
                (["p-1"], "fix the login bug", task, "e-1"),
            )
        # An edit to no text is refused, and only who asked is told, of which edit.
        b.send({**edit, "text": " \n", "editId": "e-2"})
        refused = self.wait(b, "error", code="steer_edit_refused")
        self.assertEqual(
            (refused["text"], refused["promptIds"], refused["editId"]),
            (commands.STEER_EDIT_EMPTY, ["p-1"], "e-2"),
        )
        # The agent reads the new text, and a message it has read is edited no more.
        self.model.step()
        self.until(lambda: len(self.model.requests) == 2, "the agent's next step")
        read = json.dumps(self.model.requests[1])
        self.assertEqual(("User says: fix the login bug." in read, "logn" in read), (True, False))
        for page in (a, b):
            self.wait(page, "steer_settled", promptIds=["p-1"])
        a.send({**edit, "text": "too late"})
        late = self.wait(a, "error", code="steer_edit_refused")
        self.assertEqual((late["text"], late["promptIds"]), (commands.STEER_EDIT_GONE, ["p-1"]))
        self.model.release()
        for page in (a, b):
            self.wait(page, "task_done")
        self.assertEqual([e["text"] for e in b.of_type("error")], [commands.STEER_EDIT_EMPTY])
        self.assertEqual(
            [(e["promptIds"], e["text"]) for e in self.persisted(task, "steer_edited")],
            [(["p-1"], "fix the login bug")],
        )
        # The /timeline of the task marks the message as it was left.
        stored = timeline_history.find_task(task)
        assert isinstance(stored, dict), stored
        marked = [text for _, text in timeline_history.read_run(stored).inputs]
        self.assertEqual(marked, ["fix the login bug"])
        # The page of each device shows the new text, and so does a reload
        # (read first: a reload takes the chat to another tab).
        frames = {page.name: (a.tab_id, list(page.events)) for page in (a, b)}
        d = self.page("d")
        chat_id = self.wait(a, "clear")["chat_id"]
        d.send({"type": "resumeSession", "chatId": chat_id, "taskId": task, "tabId": d.tab_id})
        self.wait(d, "task_events", task_id=task)
        frames["d"] = (d.tab_id, list(d.events))
        shown = [["long task", [], []], ["fix the login bug", [], []]]
        for name, (tab_id, received) in frames.items():
            self.assertEqual(_page_shows(tab_id, received), shown, name)
