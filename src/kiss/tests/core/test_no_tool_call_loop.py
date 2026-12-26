# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: KISSAgent must not loop forever when the model never calls tools.

Bug: when a model (especially text-based tool-calling models like CodexModel)
responds with plain text but zero tool calls, ``_execute_step`` sends a retry
message and returns ``None``.  The agentic loop continues, the model responds
again without tool calls, and this repeats for up to ``max_steps`` iterations.
For example, sending "hi" to a codex model causes ~100 sequential CLI
invocations before the step limit is hit.

Fix: track consecutive no-tool-call responses.  After
``MAX_CONSECUTIVE_NO_TOOL_CALLS`` consecutive text-only responses (currently
2), treat the last response as an implicit finish and return it.
"""

from __future__ import annotations

from typing import Any

from kiss.core.kiss_agent import MAX_CONSECUTIVE_NO_TOOL_CALLS, KISSAgent
from kiss.tests.core.test_audit0902_fix_core_implicit_finish import (
    _run,
    _serve,
    _text_per_turn,
    _text_response,
)
from kiss.tests.core.test_hook_ends_run import _LoggedResponder, _tool_calls_response

_TEXT_RUN = MAX_CONSECUTIVE_NO_TOOL_CALLS - 1
"""Text-only replies one short of the implicit finish."""


def note(text: str) -> str:
    """Record *text* (a non-terminal tool).

    Args:
        text: What to record.

    Returns:
        The acknowledgement the model reads next.
    """
    return f"noted: {text}"


def _text_tool_text_finish(turn: int, request: dict[str, Any]) -> dict[str, Any]:
    """Scripted replies: text, one ``note`` call, text again, then an explicit finish."""
    del request
    if turn < _TEXT_RUN or _TEXT_RUN < turn <= 2 * _TEXT_RUN:
        return _text_response(f"Thinking {turn}.")
    if turn == _TEXT_RUN:
        return _tool_calls_response("", [("note", {"text": "ping"})])
    return _tool_calls_response("", [("finish", {"result": "Done after reset!"})])


class TestNoToolCallLoop:
    """KISSAgent must return quickly when the model never calls tools."""

    def test_agent_returns_after_consecutive_no_tool_call_responses(self) -> None:
        """A text-only model ends the run at exactly the threshold, with its last reply."""
        agent = KISSAgent("test-no-tool-loop")
        with _serve(_text_per_turn) as server:
            result = _run(server, agent)
        assert agent.step_count == MAX_CONSECUTIVE_NO_TOOL_CALLS
        assert f"Text {MAX_CONSECUTIVE_NO_TOOL_CALLS - 1}." in result

    def test_tool_call_resets_no_tool_call_counter(self) -> None:
        """A successful tool call between text-only replies restarts the count.

        Text runs one short of the threshold surround a ``note`` call; without
        the reset the second run would end the task through an implicit
        finish instead of reaching the explicit one.
        """
        requests: list[dict[str, Any]] = []
        agent = KISSAgent("test-mixed-calls")
        with _serve(_LoggedResponder(_text_tool_text_finish, requests)) as server:
            result = _run(server, agent, tools=[note])
        assert result == "Done after reset!"
        assert agent.step_count == 2 * _TEXT_RUN + 2
        after_tool = requests[_TEXT_RUN + 1]["messages"]
        assert any("noted: ping" in str(m.get("content")) for m in after_tool), after_tool
