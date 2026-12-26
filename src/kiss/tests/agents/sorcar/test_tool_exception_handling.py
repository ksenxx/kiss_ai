# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for tool exception handling.

The failed-session summarizer's result parsing is driven through the real
summarizer in ``test_summarizer_prompt_leak.py``.
"""

from kiss.agents.sorcar.relentless_agent import finish
from kiss.core.kiss_agent import KISSAgent


def _make_agent() -> KISSAgent:
    agent = KISSAgent("Test")
    agent._reset(
        model_name="claude-haiku-4-5",
        is_agentic=True,
        max_steps=5,
        max_budget=0.01,
        model_config=None,
    )
    return agent


def test_keyboard_interrupt_propagates() -> None:
    def interrupt_tool(x: str) -> str:
        """Tool that raises KeyboardInterrupt.

        Args:
            x: Input.
        """
        raise KeyboardInterrupt()

    agent = _make_agent()
    agent._add_functions([finish, interrupt_tool])
    caught = False
    try:
        agent._execute_tool({"name": "interrupt_tool", "arguments": {"x": "a"}})
    except KeyboardInterrupt:
        caught = True
    assert caught, "KeyboardInterrupt should propagate"
