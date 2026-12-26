# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end: a prompt queued while a new run is admitted is not filed under the previous task.

A finished task keeps its ``ChatSorcarAgent`` on the tab's state (it
may hold a pending worktree), and ``_cmd_run`` carries that agent
into the next run's fresh state.  Until the worker allocates the new
``task_history`` row, ``agent.last_task_id`` still names the PREVIOUS
task.  ``_admit_steer`` stamped the echo of a prompt queued
in that window with that id, so the prompt — queued on the NEW run —
was recorded and persisted as a turn of the OLD task, and because the
id was nonempty the deferred-attribution path
(``unattributed_prompt_echoes``) never repaired it.

The queuing code now trusts the agent's id only when it is the
registered owner's own (the state is re-keyed to its row on
allocation); otherwise the echo is deferred to the run that consumes
the prompt.

Real pieces throughout: the production ``_cmd_run`` admission (a
nonexistent agent script makes the worker fail at setup without a
model call), the real registry, ``_cmd_append_user_message`` and the
real sqlite event store.  A profile hook holds the worker thread at
``_run_task``'s entry so the admission window is open for the duration
of the test; it replaces no code.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import persistence
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.persistence import _add_task
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.server import AgentServer
from kiss.tests.server.conftest import admitted


def _persisted_prompt_texts(task_id: str) -> list[str]:
    """The ``prompt`` events persisted under *task_id*."""
    persistence._flush_chat_events(task_id)
    rows = persistence._get_db().execute(
        "SELECT event_json FROM events WHERE task_id = ? ORDER BY seq", (task_id,),
    ).fetchall()
    events = [json.loads(row[0]) for row in rows]
    return [e["text"] for e in events if e.get("type") == "prompt"]


def test_prompt_queued_during_admission_is_not_filed_under_the_previous_task(
    tmp_path: Path,
) -> None:
    """The echo carries no stale task id and nothing lands in the old task's events."""
    server = AgentServer()
    events: list[dict[str, Any]] = []
    lock = threading.Lock()

    def capture(event: dict[str, Any]) -> None:
        with lock:
            events.append(event)

    server.printer.broadcast = capture  # type: ignore[assignment]
    old_id, chat_id = _add_task("previous task", chat_id="")
    agent = ChatSorcarAgent("carried-agent")
    with agent._task_id_lock:
        agent._last_task_id = old_id
    agent.work_dir = str(tmp_path)
    # The finished task's state, retained on the tab with its agent.
    old = AgentState(old_id, chat_id=chat_id, tab_id="carry-tab", agent=agent, server_owned=True)
    agent_state.register(old)
    cmd = {
        "type": "run", "tabId": "carry-tab", "chatId": chat_id, "prompt": "new task",
        "workDir": str(tmp_path), "seaPath": str(tmp_path / "does-not-exist.py"),
    }
    try:
        with admitted(server, cmd) as state:
            assert state.agent is agent, "the previous task's agent is carried into the new run"
            assert state.task_id != old_id

            server._cmd_append_user_message({"tabId": "carry-tab", "prompt": "steer NEW task"})

            assert state.pending_user_messages == ["steer NEW task"]
            with lock:
                echoes = [e for e in events if e.get("type") == "prompt"]
            assert len(echoes) == 1
            assert echoes[0]["text"] == "steer NEW task"
            assert echoes[0].get("taskId", "") != old_id, "the echo was filed under the old task"
            # Deferred to the run that consumes the prompt, not stamped stale.
            assert state.unattributed_prompt_echoes == ["steer NEW task"]
            assert _persisted_prompt_texts(old_id) == []

            # ``/ask`` takes the side channel only once the run has its own
            # row; in this window it is a steering message like any other
            # (the old task gets neither the echo nor an ``ask_answer``).
            server._cmd_append_user_message({"tabId": "carry-tab", "prompt": "/ask help"})

            with lock:
                stamped = [
                    (e["type"], e.get("taskId", ""))
                    for e in events if e.get("type") in ("prompt", "ask_answer")
                ]
            assert stamped == [("prompt", ""), ("prompt", "")], f"stale stamp: {stamped}"
            assert state.pending_user_messages == ["steer NEW task", "/ask help"]
            assert state.unattributed_prompt_echoes == ["steer NEW task", "/ask help"]
            assert _persisted_prompt_texts(old_id) == []
    finally:
        agent_state.unregister(old.task_id, old)
