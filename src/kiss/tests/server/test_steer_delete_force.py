# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""A message typed into a running task can be deleted or forced while it waits.

The daemon queues such a message (``AgentState.pending_user_messages``)
until the agent's next model step reads it.  While it waits the chat
page shows a Delete and a Force button on it, so the daemon tells the
page which messages wait and when one stops waiting:

* the steering echo of a message that is in the queue when it is echoed
  carries ``queued: True``;
* a ``steer_settled`` event names the messages (``promptIds``) the agent
  has read, or, with ``deleted: True``, the ones a ``deleteSteerMessage``
  command took out of the queue.  It is recorded and persisted with the
  task, so a replayed transcript ends in the same state.

A ``forceSteerMessage`` command ends the step the agent is in (the
model call in flight, or the tool call in progress and the calls after
it), so that the agent's next step reads the message at once.

The tests drive a real server, printer and history database
(``_Harness``); the drain is the agent's own pre-step hook.  The Force
tests run a real agent loop against the scripted local Messages server.
"""

from __future__ import annotations

import base64
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kiss.core import step_interrupt, tool_interrupt
from kiss.core.config import DEFAULT_CONFIG
from kiss.core.kiss_agent import STEP_INTERRUPTED_NOTE, KISSAgent
from kiss.core.models.anthropic_model import AnthropicModel
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.server.web_server import WebPrinter
from kiss.tests.core import local_anthropic_server as anthropic_server
from kiss.tests.server.test_audit1101_v6_queued_prompt_attribution import (
    DEADLINE_S,
    _EntryGate,
    _finish_gated,
)
from kiss.tests.server.test_subagent_prompt_inject_stop import (
    _Harness,
    isolated_db,  # noqa: F401 - pytest fixture
)

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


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
    to the tab and is recorded nowhere.
    """

    def __init__(self) -> None:
        super().__init__()
        self.heard: list[dict[str, Any]] = []

    def broadcast(self, event: dict[str, Any]) -> None:
        """Keep a copy of *event*, then send it."""
        self.heard.append(dict(event))
        super().broadcast(event)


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

        The real ``_cmd_run``, parked by a profile hook (which replaces
        no code) where each of the two messages is typed: its dispatch
        before the run is announced, its worker before the task's row.
        """
        printer = _Heard()
        server = AgentServer(printer)
        cmd = {
            "type": "run", "tabId": "t-start", "chatId": "", "prompt": "the task",
            "workDir": str(tmp_path), "seaPath": str(tmp_path / "does-not-exist.py"),
        }
        announcing = _EntryGate(server._registry_update_tab.__func__.__code__)  # type: ignore[attr-defined]
        starting = _EntryGate(server._run_task.__func__.__code__)  # type: ignore[attr-defined]
        threading.setprofile(announcing)
        dispatch = threading.Thread(target=server._cmd_run, args=(cmd,), daemon=True)
        try:
            dispatch.start()
            assert announcing.entered.wait(DEADLINE_S), "the dispatch never published the tab"
            threading.setprofile(starting)
            _steer_tab(server, "t-start", "before the announcement", "p-1")
            assert not _events(printer.heard, "prompt"), "the announcement echoes it"
            announcing.release.set()
            assert starting.entered.wait(DEADLINE_S), "the worker never reached _run_task"
        finally:
            threading.setprofile(None)
            announcing.release.set()
        dispatch.join(DEADLINE_S)
        state = agent_state.agent_states[cmd["_state_key"]]
        try:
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
        finally:
            _finish_gated(starting, state)
            for leftover in agent_state.snapshot():
                agent_state.unregister(leftover.task_id, leftover)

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


class _Loop:
    """A real agent loop on a thread of its own, as the harness's parent task.

    Its model is the scripted local Messages server at *url* and its
    pre-step hook the parent agent's own drain of the task's queue,
    after *before_drain* when given.
    """

    def __init__(
        self, h: _Harness, monkeypatch: pytest.MonkeyPatch, url: str, before_drain: Any = None,
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
        monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
        self.h = h
        self.before_drain = before_drain
        self.waiting = threading.Event()
        self.marks: list[str] = []
        self.agent = KISSAgent("forced")
        self.agent.pre_step_hook = self.read_queue
        h.parent.printer = h.printer
        self.thread = threading.Thread(target=self.run, daemon=True)
        h.parent_state.task_thread = self.thread
        self.thread.start()

    def read_queue(self, model: Any) -> None:
        """The pre-step hook."""
        if self.before_drain is not None:
            self.before_drain()
        self.h.parent._drain_pending_user_messages(model)

    def wait_tool(self) -> str:
        """Wait for a minute, as a long command does."""
        self.waiting.set()
        tool_interrupt.wait_interruptible(threading.Event(), 60)
        return "waited"

    def mark(self, note: str) -> str:
        """Leave a mark.

        Args:
            note: The mark.
        """
        self.marks.append(note)
        return "marked"

    def run(self) -> None:
        """The thread's body: the run, as the parent task."""
        self.h.printer._thread_local.task_id = self.h.parent_task_id
        self.agent.run(
            model_name=anthropic_server.MODEL,
            prompt_template="Wait, leave a mark, then finish.",
            tools=[self.wait_tool, self.mark],
            max_steps=5,
            max_budget=50.0,
            verbose=False,
        )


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
        with anthropic_server.serve(script) as (url, requests):
            loop = _Loop(h, monkeypatch, url)
            try:
                if thinking:
                    while not _streamed(requests):
                        assert loop.thread.is_alive()
                        time.sleep(0.01)
                else:
                    assert loop.waiting.wait(20)
                _steer(h, "look at this first", "p-1")
                h.server._handle_command(dict(_FORCE))
                loop.thread.join(20)
            finally:
                hold.set()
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
            loop = _Loop(h, monkeypatch, url, before_drain=force)
            loop.thread.join(20)
            assert not loop.thread.is_alive()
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
