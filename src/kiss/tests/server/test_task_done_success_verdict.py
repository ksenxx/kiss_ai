# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The terminal ``task_done`` event carries the agent's own ``success`` verdict.

A run that ends with ``finish(success=False)`` — a sub-agent's partial
result on budget exhaustion, or any task the agent gave up on — used to
end in a bare ``{"type": "task_done"}``; the frontend's ``markTabDone``
reads ``ev.success === false`` from that event, so nothing on the
terminal event said the task had failed.  Now the parsed verdict rides
on the event; an unparsable result adds nothing.

The verdict cases are real ``ChatSorcarAgent`` runs of a real
:class:`AgentServer` against the loopback stand-in model, whose
``finish`` call carries the verdict the prompt names.  A real agent
always returns a ``finish`` YAML, so the unparsable-result case alone
runs an agent whose ``run`` returns raw text.
"""

from __future__ import annotations

from typing import Any

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.persistence import _add_task
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.tests.server.conftest import allocate_row, clear_tab_states
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    request_text,
    tool_call_response,
)
from kiss.tests.server.test_suggested_next_task_e2e import _GatedRunHarness

_FAIL = "TDV-GAVE-UP"


class _RawResultAgent(ChatSorcarAgent):
    """An agent whose ``run`` allocates its row and returns non-YAML text."""

    def run(self, *args: Any, **kwargs: Any) -> str:
        """Allocate the run's row and return a result no YAML parser accepts."""
        allocate_row(self, kwargs.get("prompt_template", ""))
        return "not yaml at all: [unbalanced"


class TestTaskDoneVerdict(_GatedRunHarness):
    """``task_done`` says whether the agent's ``finish`` succeeded."""

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        self.started.wait(30)
        success = _FAIL not in request_text(request)
        return tool_call_response(
            "finish",
            {"success": str(success).lower(), "summary_in_html": "<p>tdv</p>"},
        )

    def _task_done(self, tab_id: str, prompt: str, **extra: Any) -> dict[str, Any]:
        """Run *prompt* on *tab_id*; return its one ``task_done`` event."""
        self._finish(self._start(tab_id, f"chat-{tab_id}", prompt, **extra))
        done = self.printer.events_of_type("task_done")
        self.assertEqual(len(done), 1, [e.get("type") for e in self.printer.captured])
        return done[0]

    def test_failed_finish_marks_task_done_unsuccessful(self) -> None:
        ev = self._task_done("tdv-fail-tab", f"tdv {_FAIL}")
        self.assertIs(ev["success"], False)
        self.assertEqual(ev["tabId"], "tdv-fail-tab")

    def test_successful_finish_marks_task_done_successful(self) -> None:
        ev = self._task_done("tdv-ok-tab", "tdv all good")
        self.assertIs(ev["success"], True)
        self.assertIs(ev["subagent"], False)

    def test_dispatched_subagent_task_done_is_marked(self) -> None:
        """A ``run_agent`` child's end says so: its synthetic ``api-…`` tab
        reaches every remote page, which must not play the "received" sound."""
        parent_id, _ = _add_task("tdv parent", chat_id="")
        ev = self._task_done("api-tdv-child", "tdv child", parentTaskId=str(parent_id))
        self.assertIs(ev["subagent"], True)

    def test_unparsable_result_carries_no_verdict_and_no_suggestion(self) -> None:
        tab_id = "tdv-raw-tab"
        state = AgentState(
            f"pre-{tab_id}",
            agent=_RawResultAgent("Sorcar"),
            tab_id=tab_id,
            server_owned=True,
        )
        agent_state.register(state)
        try:
            self.server._run_task(
                {
                    "tabId": tab_id,
                    "prompt": "tdv raw",
                    "workDir": str(self.home.repo),
                    "model": STANDIN_MODEL,
                    "modelConfig": self.standin.model_config,
                    "_state_key": state.task_id,
                }
            )
        finally:
            clear_tab_states(tab_id)
        (ev,) = self.printer.events_of_type("task_done")
        self.assertNotIn("success", ev)
        self.assertEqual(self.printer.events_of_type("followup_suggestion"), [])
