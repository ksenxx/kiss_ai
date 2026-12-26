# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""A message typed into a running task is echoed as a ``steer`` prompt.

The chat page shows the task's text in the accent "Task" panel and
must show every message the user types into the RUNNING task in a
panel like it (the "Message" panel): both are the user's words.  The
daemon tells the two apart by stamping the steering echo with
``steer: True`` — on the live echo (``_echo_injected_prompt``) and on
the durable ``recordOnly`` copy the drain hook emits for a message
queued before the task row existed — so the flag is persisted with the
event and a replay renders the same panel.

Both echoes also name the message they answer (``promptIds``, the
``promptId`` the page sent it under), so the page does not take the
echo of another message with the same text for its own.
"""

from __future__ import annotations

import os
import threading
from typing import Any

import pytest

from kiss.agents.sorcar.persistence import _record_steer_input
from kiss.core.models.anthropic_model import AnthropicModel
from kiss.server import agent_state
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_subagent_prompt_inject_stop import (
    _Harness,
    _persisted_prompts,
    isolated_db,  # noqa: F401 - pytest fixture
)


def _steer_prompts(rows: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    return [e for e in _persisted_prompts(rows, text) if e.get("steer") is True]


def _send(h: _Harness, cmd: dict[str, Any], errors: list[BaseException]) -> None:
    """Thread body: ``h.server._handle_command(cmd)``, with what it raised added to *errors*."""
    try:
        h.server._handle_command(cmd)
    except BaseException as exc:  # noqa: BLE001 - the test asserts on it
        errors.append(exc)


@pytest.mark.usefixtures("isolated_db")
class TestSteerPromptEchoFlag:
    def test_live_echo_and_persisted_event_carry_steer(self) -> None:
        h = _Harness()
        h.server._handle_command({
            "type": "appendUserMessage",
            "prompt": "FOCUS ON THE LOGIN BUG",
            "promptId": "p-live",
            "tabId": "tab-parent",
        })
        rec = [
            e for e in h.recording(h.parent_task_id)
            if e.get("type") == "prompt"
            and "FOCUS ON THE LOGIN BUG" in str(e.get("text", ""))
        ]
        assert rec, "the steering echo was not recorded"
        assert rec[0].get("steer") is True
        assert rec[0].get("promptIds") == ["p-live"]
        assert _steer_prompts(
            h.persisted_events(h.parent_task_id), "FOCUS ON THE LOGIN BUG",
        ), "the persisted echo lost its steer flag"

    def test_deferred_record_only_echo_carries_steer(self) -> None:
        h = _Harness()
        h.parent._last_task_id = None
        h.server._handle_command({
            "type": "appendUserMessage",
            "prompt": "QUEUED BEFORE THE ROW",
            "promptId": "p-queued",
            "tabId": "tab-parent",
        })
        assert h.parent_state.unattributed_prompt_echoes == ["QUEUED BEFORE THE ROW"]
        h.parent._last_task_id = h.parent_task_id
        h.parent.printer = h.printer
        h.parent._tab_id = "tab-parent"  # type: ignore[attr-defined]
        model = AnthropicModel(
            "claude-haiku-4-5",
            os.environ.get("ANTHROPIC_API_KEY", "test-key"),
        )
        h.printer._thread_local.task_id = h.parent_task_id
        try:
            h.parent._drain_pending_user_messages(model)
        finally:
            h.printer._thread_local.task_id = ""
        persisted = _steer_prompts(
            h.persisted_events(h.parent_task_id), "QUEUED BEFORE THE ROW",
        )
        assert persisted, "the durable copy lost its steer flag"
        assert "recordOnly" not in persisted[0]
        assert persisted[0].get("promptIds") == ["p-queued"]

    def test_task_own_prompt_is_not_steer(self) -> None:
        """The task's own ``prompt`` event (the agent's print) has no flag."""
        h = _Harness()
        h.printer._thread_local.task_id = h.parent_task_id
        try:
            h.printer.print("the task text", "prompt")
        finally:
            h.printer._thread_local.task_id = ""
        rec = [
            e for e in h.recording(h.parent_task_id)
            if e.get("type") == "prompt" and e.get("text") == "the task text"
        ]
        assert rec and "steer" not in rec[0] and "promptIds" not in rec[0]

    @pytest.mark.parametrize("rebound", [True, False])
    def test_late_echo_of_an_ended_task_is_sent_only_while_the_tab_shows_it(
        self, rebound: bool,
    ) -> None:
        """The echo is written to the input history before it is sent.

        Held there while its task took the message and ended and the
        tab was given another conversation, it was sent to the tab all
        the same: the page took the ended task for the one it shows and
        put the old message into the new conversation.  It is recorded
        under its task either way.
        """
        printer = MemoryPrinter()
        h = _Harness(printer)  # type: ignore[arg-type]
        gate = Pause(_record_steer_input.__code__, bool)
        cmd = {
            "type": "appendUserMessage",
            "prompt": "LATE ECHO",
            "promptId": "p-late",
            "tabId": "tab-parent",
        }
        errors: list[BaseException] = []
        sender = threading.Thread(target=_send, args=(h, cmd, errors), daemon=True)
        try:
            with gate:
                sender.start()
                assert gate.paused.wait(10), "the echo never reached the input history"
                with agent_state.STATE_LOCK:
                    h.parent_state.is_task_active = False
                if rebound:
                    h.server._registry_update_tab(
                        "tab-parent", chat_id="another-chat", create=True,
                    )
        finally:
            gate.release()
            if sender.ident is not None:
                sender.join(10)
        assert not sender.is_alive(), "the sender did not finish"
        assert not gate.expired, "the sender went on before the tab changed"
        assert errors == []
        echoes = [
            e for e in printer.emitted if e.get("type") == "prompt" and e.get("text") == "LATE ECHO"
        ]
        assert [(e["tabId"], e["taskId"]) for e in echoes] == [("tab-parent", h.parent_task_id)]
        assert bool(echoes[0].get("recordOnly")) is rebound
        assert len(_steer_prompts(h.persisted_events(h.parent_task_id), "LATE ECHO")) == 1
