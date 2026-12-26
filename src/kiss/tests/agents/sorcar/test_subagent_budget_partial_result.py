# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A sub-agent that exhausts its budget returns a partial result.

Before: ``BudgetExceededError`` propagated out of the child, the fan-out
engine turned it into ``Unhandled exception: … budget exceeded`` and
the child's history row read ``Task failed`` — every step the child
took was lost to the parent (51 such sub-agents in one week).

Now: a sub-agent (``_subagent_info`` set) returns
``finish(success=False, is_continue=False, summary=<what it did>)``.
A top-level task keeps raising, because the server, the CLI and the
result panel all report the failure from the exception.

Every test talks to a real local OpenAI-compatible HTTP server and
runs the real agents; no mocks.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Iterator
from typing import Any

import pytest
import yaml

from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import BudgetExceededError
from kiss.tests.agents.sorcar.local_model_server import serve, tool_call_body
from kiss.tests.agents.sorcar.test_multi_session_final_result_event import (
    RecordingPrinter,
)

_MODEL = "gpt-4o-mini"  # $0.15/M input, $0.60/M output


def note(text: str) -> str:
    """Record a note and keep going.

    Args:
        text: The note to record.

    Returns:
        A confirmation string.
    """
    return f"noted: {text}"


def _tool_call_body(name: str, arguments: dict[str, Any], prompt_tokens: int) -> bytes:
    """One model turn calling *name*, narrated as the trajectory assertions expect."""
    return tool_call_body(name, arguments, prompt_tokens, text=f"Working on it: calling {name}.")


@pytest.fixture
def note_forever() -> Iterator[str]:
    """Endpoint that calls ``note`` on every turn; ~$0.0011 per step."""
    with serve([_tool_call_body("note", {"text": "still working"}, 7000)]) as (url, _):
        yield url


@pytest.fixture
def continue_expensively() -> Iterator[str]:
    """Endpoint that ends every session with ``is_continue=True`` for ~$0.30."""
    with serve([_tool_call_body(
        "finish",
        {"success": False, "is_continue": True, "summary_in_html": "<p>did part A</p>"},
        2_000_000,
    )]) as (url, _):
        yield url


def _run(agent: RelentlessAgent, base_url: str, max_budget: float, **kwargs: Any) -> str:
    with tempfile.TemporaryDirectory() as td:
        return agent.run(
            model_name=_MODEL,
            prompt_template="Keep taking notes; never finish.",
            tools=[note],
            max_steps=50,
            max_budget=max_budget,
            work_dir=td,
            verbose=False,
            model_config={"base_url": base_url, "api_key": "local"},
            **kwargs,
        )


class TestSubagentPartialResult:
    """A budget-exhausted sub-agent returns what it did instead of raising."""

    def test_subagent_returns_partial_result(self, note_forever: str) -> None:
        printer = RecordingPrinter()
        agent = RelentlessAgent("sub")
        agent._subagent_info = {"parent_task_id": "parent-1"}  # type: ignore[attr-defined]
        result = _run(agent, note_forever, max_budget=0.0025, printer=printer)

        payload = yaml.safe_load(result)
        assert payload["success"] is False
        assert payload["is_continue"] is False
        summary = payload["summary"]
        assert summary.startswith("<h3>Partial result: ")
        assert "budget exceeded" in summary
        assert f"in {agent.total_steps} steps" in summary
        assert agent.total_steps == 3, agent.total_steps
        # The trajectory tail: the model's narration and its tool calls.
        # Step 3's response pushed the spend over the cap, so its tool
        # never ran and it is not recorded; steps 1 and 2 are.
        assert summary.count("<li><pre>") == 2
        assert "Working on it: calling note." in summary
        assert "note(text=&#x27;still working&#x27;)" in summary
        # The usage block the agentic loop appends is stripped.
        assert "```text" not in summary
        # The parent-facing result event carries the same payload.
        results = printer.result_events()
        assert len(results) == 1
        assert yaml.safe_load(str(results[0][0]))["summary"] == summary
        assert agent.budget_used >= 0.0025

    def test_top_level_task_still_raises(self, note_forever: str) -> None:
        agent = RelentlessAgent("top")
        with pytest.raises(BudgetExceededError, match="budget exceeded"):
            _run(agent, note_forever, max_budget=0.0025)
        assert agent.total_steps == 3

    def test_exhausted_between_sessions_keeps_prior_summaries(
        self, continue_expensively: str,
    ) -> None:
        agent = RelentlessAgent("sub-sessions")
        agent._subagent_info = {"parent_task_id": "parent-2"}  # type: ignore[attr-defined]
        result = _run(agent, continue_expensively, max_budget=0.10, max_sub_sessions=5)

        payload = yaml.safe_load(result)
        assert payload["success"] is False
        assert payload["is_continue"] is False
        summary = payload["summary"]
        assert "<h3>Previous Session 1</h3>" in summary
        assert "<p>did part A</p>" in summary
        assert "\n\n---\n\n<h3>Partial result: " in summary
        assert "budget exhausted" in summary
        assert "between sessions" in summary
        # The chat page shows the part after the separator alone, so it
        # must not point at summaries "above" it.
        assert "above" not in summary.rsplit("\n\n---\n\n", 1)[1]
        assert agent.total_steps == 1

    def test_top_level_exhausted_between_sessions_still_raises(
        self, continue_expensively: str,
    ) -> None:
        agent = RelentlessAgent("top-sessions")
        with pytest.raises(BudgetExceededError, match="budget exhausted"):
            _run(agent, continue_expensively, max_budget=0.10, max_sub_sessions=5)


def _spend_tool(agent: KISSAgent) -> Callable[[str], str]:
    def spend(note: str) -> str:
        """Do work that costs the agent budget (like a run_parallel fan-out).

        Args:
            note: What the spend is for.

        Returns:
            A confirmation string.
        """
        agent.budget_used += 1.0
        return f"spent on {note}"

    return spend


class TestLimitHitAfterToolRanIsRecorded:
    """A step whose tool pushed the spend over the cap stays in the trajectory."""

    def test_step_recorded_before_budget_error(self) -> None:
        body = _tool_call_body("spend", {"note": "children"}, 10)
        with serve([body]) as (base_url, _):
            agent = KISSAgent("spender")
            with pytest.raises(BudgetExceededError):
                agent.run(
                    _MODEL,
                    "Spend once.",
                    tools=[_spend_tool(agent)],
                    max_steps=5,
                    max_budget=0.5,
                    model_config={"base_url": base_url, "api_key": "local"},
                    verbose=False,
                )
        assert agent.step_count == 1
        model_messages = [m for m in agent.messages if m["role"] == "model"]
        assert len(model_messages) == 1
        assert "spend(note='children')" in model_messages[0]["content"]
        assert "[spend]: spent on children" in agent.messages[-1]["content"]
