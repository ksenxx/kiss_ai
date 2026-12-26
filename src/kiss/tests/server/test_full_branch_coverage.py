# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for 100% branch coverage of sorcar/ and server/ modules.

No mocks, patches, fakes, or test doubles. All tests use real objects.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import persistence as th
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.server.conftest import (
    admitted,
    make_capturing_server,
    redirect_persistence,
    restore_persistence,
    run_recording,
)
from kiss.tests.server.pause import Pause


@pytest.fixture
def private_db(tmp_path: Path) -> Iterator[None]:
    """Run the test against a private history database, restored after the call phase."""
    saved = redirect_persistence(tmp_path)
    try:
        yield
    finally:
        restore_persistence(saved)


class TestUserAnswerDrain:
    """Cover drain-stale-answers path in userAnswer handler (lines 169-170)."""

    def test_user_answer_drains_stale(self) -> None:
        """Pre-filling a task queue before userAnswer should drain stale item."""
        server = AgentServer()
        q: queue.Queue[str] = queue.Queue(maxsize=1)
        q.put("stale")
        state = agent_state.AgentState(
            "task-7", tab_id="7", server_owned=True, is_task_active=True,
        )
        state.user_answer_queue = q
        agent_state.register(state)
        try:
            server._handle_command(
                {"type": "userAnswer", "answer": "new", "tabId": "7"}
            )
            answer = q.get_nowait()
        finally:
            agent_state.unregister(state.task_id, state)
        assert answer == "new"


@pytest.mark.usefixtures("private_db")
class TestResumeSessionWithEvents:
    """Cover the resumeSession command replaying a recorded session (lines 554-555)."""

    def test_resume_session_replays_recorded_events(self) -> None:
        """resumeSession with a chatId and a tabId broadcasts the task's recorded events."""
        task_id, chat_id = th._add_task("test-replay-session-task", chat_id="0")
        test_events: list[dict[str, Any]] = [
            {"type": "text_delta", "text": "hello"},
            {"type": "result", "summary": "done"},
        ]
        for ev in test_events:
            th._append_chat_event(ev, task_id=task_id)

        server, captured = make_capturing_server()
        server._handle_command(
            {"type": "resumeSession", "chatId": chat_id, "tabId": "tab-replay"}
        )

        task_ev = [e for e in captured if e.get("type") == "task_events"]
        assert len(task_ev) == 1
        assert str(task_ev[0].get("task_id")) == str(task_id)
        ev_list = task_ev[0].get("events", [])
        assert isinstance(ev_list, list)
        # The synthesized task_settings event leads the replay.
        assert ev_list[0].get("type") == "task_settings"
        assert [
            {k: e.get(k) for k in recorded} for e, recorded in zip(ev_list[1:], test_events)
        ] == test_events
        assert len(ev_list) == 3
        assert not [e for e in captured if e.get("type") == "error"]


class TestAwaitUserResponseLoop:
    """Cover _await_user_response loop continuing (466->462)."""

    def test_await_user_response_delayed(self) -> None:
        """An answer put only after a timed-out ``get`` is returned by the next one."""
        server = AgentServer()
        stop_event = threading.Event()
        q: queue.Queue[str] = queue.Queue(maxsize=1)
        gets: list[None] = []
        result: list[str] = []
        errors: list[BaseException] = []

        def second_get(frame_locals: dict[str, Any]) -> bool:
            if frame_locals.get("self") is q:
                gets.append(None)
            return len(gets) == 2

        def wait_for_answer() -> None:
            server.printer._thread_local.stop_event = stop_event
            result.append(server._await_user_response(q))

        with Pause(queue.Queue.get.__code__, second_get) as pause:
            worker = threading.Thread(
                target=run_recording, args=(wait_for_answer, errors), daemon=True,
            )
            worker.start()
            try:
                assert pause.paused.wait(30), "the wait never polled the queue twice"
                q.put_nowait("delayed")
                pause.release()
                worker.join(30)
            finally:
                stop_event.set()
                pause.release()
                worker.join(30)
        assert not worker.is_alive()
        assert not pause.expired
        assert errors == []
        assert result == ["delayed"]


class TestRunTaskDrain:
    """Cover the fresh answer queue at start of a run (lines 268-269)."""

    def test_run_task_creates_fresh_queue(self) -> None:
        """Each task gets a fresh, empty user_answer queue (RC8 fix)."""
        server, captured = make_capturing_server()
        tab_id = "1"
        stale_q: queue.Queue[str] = queue.Queue(maxsize=1)
        stale_q.put("stale-answer")
        prev = agent_state.AgentState(
            "task-stale", tab_id=tab_id, server_owned=True,
        )
        prev.user_answer_queue = stale_q
        agent_state.register(prev)

        cmd = {
            "type": "run",
            "prompt": "test drain",
            "model": "nonexistent-model",
            "tabId": tab_id,
        }
        try:
            # The run's own state is taken right after admission; on exit,
            # pass or fail, its worker is released, joined and its state
            # unregistered (the failing model ends the run at once).
            with admitted(server, cmd, stop=False) as state:
                fresh = state.user_answer_queue
                assert fresh is not None and fresh is not stale_q
                assert fresh.empty()
                assert stale_q.get_nowait() == "stale-answer"
        finally:
            agent_state.unregister(prev.task_id, prev)

        status_events = [
            e for e in captured
            if e.get("type") == "status" and e.get("running") is False
        ]
        assert len(status_events) >= 1
