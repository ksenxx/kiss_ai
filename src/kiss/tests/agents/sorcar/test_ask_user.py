# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""An ``ask_user_question`` answer reaches the agent thread verbatim, empty and multiline ones too.

The answer goes the production way: a ``userAnswer`` command through
``AgentServer._handle_command`` into the task's answer queue, which
``_await_user_response`` reads.  The command is sent first, so the wait
returns at once on the test's own thread (latency and Stop are covered
in ``tests/server/test_ask_user_immediate_response.py``).
"""

from __future__ import annotations

import queue
import threading

import pytest

from kiss.server import agent_state
from kiss.server.server import AgentServer


@pytest.mark.parametrize("answer", ["sk-abc123", "", "Line 1\nLine 2\nLine 3"])
def test_user_answer_reaches_the_waiting_agent_verbatim(answer: str) -> None:
    server = AgentServer()
    answers: queue.Queue[str] = queue.Queue(maxsize=1)
    state = agent_state.AgentState(
        "task-ask", tab_id="tab-ask", server_owned=True, is_task_active=True,
    )
    state.user_answer_queue = answers
    agent_state.register(state)
    server.printer.subscribe_tab("task-ask", "tab-ask")
    local = server.printer._thread_local
    try:
        server._handle_command({"type": "userAnswer", "tabId": "tab-ask", "answer": answer})
        # Delivery is synchronous: checking it first keeps the wait below from
        # polling forever on this thread when a regression drops the answer.
        assert answers.full()
        local.task_id = "task-ask"
        local.stop_event = threading.Event()
        assert server._await_user_response(answers) == answer
    finally:
        local.task_id = None
        local.stop_event = None
        agent_state.unregister("task-ask", state)
