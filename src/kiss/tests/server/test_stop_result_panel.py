# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests: stopped/killed agent emits a result-panel event.

When a user stops an agent (KeyboardInterrupt) or the agent crashes
(Exception), the backend must broadcast a ``result`` event with
``success=False`` so the frontend displays the error/stop message in
the result panel — the same rich panel used for successful completions.

Previously, stop/error only emitted ``task_stopped`` / ``task_error``
banner events, which rendered as small inline banners rather than the
full result panel with tokens, cost, and step count.
"""

from __future__ import annotations

import functools
import queue
import threading
import uuid
from typing import Any

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.core.kiss_error import KISSError
from kiss.server import agent_state
from kiss.tests.persistence_helpers import keep_leftover_worker, retire_when_drained
from kiss.tests.server.conftest import make_capturing_server, run_recording


def _run_ending_with(
    tab_id: str, ending: BaseException | None,
) -> list[dict[str, Any]]:
    """Run one task on *tab_id* whose agent run ends with *ending*; return its events.

    The agent's run sets known usage counters (1234 tokens, $0.05, 7
    steps) and then raises *ending*, or, when it is ``None``, prints a
    successful result the way a finished agent does.  The run's
    AgentState is pre-registered the way ``_cmd_run`` does it and
    unregistered (that exact state) once the run has ended.

    Raises:
        AssertionError: The task did not end within 30 s (it is then
            stopped, kept as a leftover worker and unregistered only once
            it has ended), or
            ``_run_task`` itself raised.
    """
    server, events = make_capturing_server()
    agent = ChatSorcarAgent("Sorcar")

    def scripted_run(**kwargs: Any) -> None:
        agent.total_tokens_used = 1234
        agent.budget_used = 0.05
        agent.step_count = 7
        if ending is not None:
            raise ending
        kwargs.get("printer", server.printer).print(
            "success: true\nsummary: Task completed successfully",
            type="result",
            total_tokens=1234,
            cost="$0.0500",
            step_count=7,
        )

    agent.run = scripted_run  # type: ignore[assignment]
    stop_event = threading.Event()
    state = agent_state.AgentState(
        uuid.uuid4().hex,
        agent=agent,
        tab_id=tab_id,
        server_owned=True,
        stop_event=stop_event,
    )
    state.user_answer_queue = queue.Queue(maxsize=1)
    agent_state.register(state)
    errors: list[BaseException] = []
    command = {"type": "run", "prompt": "test task", "tabId": tab_id}
    worker = threading.Thread(
        target=run_recording, args=(functools.partial(server._run_task, command), errors),
        daemon=True,
    )
    try:
        worker.start()
        worker.join(30)
        overran = worker.is_alive()
    finally:
        stop_event.set()  # a late worker is told to stop, then drained
        if worker.is_alive():
            worker.join(30)
        if worker.is_alive():  # the next test waits for it, its database kept
            keep_leftover_worker(worker)
        retire_when_drained(functools.partial(_unregister, state))
    assert not overran, (
        f"_run_task did not end within 30 s (still running after Stop: {worker.is_alive()})"
    )
    assert errors == [], f"_run_task raised: {errors!r}"
    return list(events)


def _unregister(state: agent_state.AgentState) -> None:
    """Unregister *state* (that exact state) under the task id its run left it with."""
    agent_state.unregister(state.task_id, state)


def _only_result(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the one ``result`` event of *events*, failing unless there is exactly one."""
    results = [e for e in events if e.get("type") == "result"]
    assert len(results) == 1, (
        f"Expected exactly one result event, got {len(results)}. "
        f"All events: {[e.get('type') for e in events]}"
    )
    return results[0]


def _types(events: list[dict[str, Any]]) -> list[str]:
    """Return the event types of *events*, in order."""
    return [str(e.get("type")) for e in events]


def _assert_failure_panel(result: dict[str, Any], text: str) -> None:
    """Assert *result* is a failure panel mentioning *text* with the run's usage."""
    assert result.get("success") is False, result
    assert text in (result.get("text") or "").lower(), result
    assert result.get("total_tokens") == 1234, result
    assert "$0.05" in str(result.get("cost", "")), result
    assert result.get("step_count") == 7, result


def test_keyboard_interrupt_produces_result_event() -> None:
    """A stopped task shows a failure panel and a ``task_stopped`` banner."""
    events = _run_ending_with("stop-test-1", KeyboardInterrupt("Stopped by user"))
    _assert_failure_panel(_only_result(events), "stopped")
    assert "task_stopped" in _types(events), _types(events)


def test_exception_produces_result_event() -> None:
    """A crashed task shows a failure panel with the error and a ``task_error`` banner."""
    events = _run_ending_with(
        "error-test-1", RuntimeError("Model API connection failed"),
    )
    _assert_failure_panel(_only_result(events), "model api connection failed")
    assert "task_error" in _types(events), _types(events)


def test_successful_task_still_works() -> None:
    """A successful task emits its own result event and no second one from the error path."""
    events = _run_ending_with("success-test-1", None)
    assert _only_result(events).get("success") is not False
    assert "task_error" not in _types(events), _types(events)


def test_budget_exceeded_produces_result_event() -> None:
    """A task over its budget stops with a 'budget exceeded' failure panel."""
    events = _run_ending_with(
        "budget-test-1", KISSError("Agent budget-test budget exceeded."),
    )
    _assert_failure_panel(_only_result(events), "budget exceeded")
    assert "task_error" in _types(events), _types(events)
