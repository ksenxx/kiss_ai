# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for SorcarAgent's no-op ``summary`` tool.

Core-only tests (depending only on ``kiss.core``) moved here from
``kiss.tests.agents.sorcar.test_summary_tool``; the non-core tests remain there.
"""

from __future__ import annotations

from typing import Any

from kiss.tests.core.test_failover_other_family_2026_10_31 import CapturePrinter


def test_blocked_tool_is_not_executed_and_prints_error() -> None:
    """A guard-blocked tool is not executed; blocked finish not terminal.

    Drives the real ``KISSAgent._execute_tool`` dispatch with a guard
    rejection (the generic mechanism still used by
    ``SorcarAgent._block_finish_when_user_message_pending``): the tool
    function must NOT run, the rejection must be returned as the
    result, and the printed ``tool_result`` event must carry
    ``is_error=True`` so the chat page renders the red FAILED panel (a
    plain-string rejection would otherwise be hidden inside a streamed
    Bash panel).
    """
    from kiss.core.kiss_agent import KISSAgent

    printer = CapturePrinter()
    executor: Any = KISSAgent("guard-dispatch-executor")
    executor.printer = printer
    calls: list[str] = []

    def finish(result: str) -> str:
        """Terminal finish stand-in recording invocations.

        Args:
            result: The final result.

        Returns:
            The result unchanged.
        """
        calls.append(result)
        return result

    executor.function_map = {"finish": finish}
    name, response = executor._execute_tool(
        {"name": "finish", "arguments": {"result": "done"}},
        blocked="Error: a queued user message is pending.",
    )
    assert name == "finish"
    # The result the model reads, and the one the UI shows, both open
    # by saying the call did not run; the guard's reason follows.
    assert response == (
        "REFUSED: the finish call did NOT run and had no effect. "
        "Error: a queued user message is pending."
    )
    assert calls == [], "a blocked tool must not execute"
    results = [e for e in printer.events if e["type"] == "tool_result"]
    assert len(results) == 1
    assert results[0]["content"] == response
    assert results[0].get("is_error") is True

    name, response = executor._execute_tool(
        {"name": "finish", "arguments": {"result": "done"}}
    )
    assert (name, response) == ("finish", "done")
    assert calls == ["done"]
