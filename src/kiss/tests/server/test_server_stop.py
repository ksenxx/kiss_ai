# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Test that the daemon's stop button works.

The stop command must be processed while a task is running: ``_cmd_run``
starts ``_run_task`` in a background thread, so the command dispatcher
(``_handle_command``) stays free to process a subsequent ``stop``.  The
tests drive :class:`AgentServer` in-process through ``_handle_command``,
the entry point the daemon's transports call.

Also tests the force-stop watchdog, which raises ``KeyboardInterrupt``
in a task thread (``PyThreadState_SetAsyncExc``) that never checks its
stop event.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from kiss.server import agent_state
from kiss.tests.agents.sorcar.local_model_server import (
    MODEL,
    ScriptedHandler,
    serve,
    tool_call_body,
)
from kiss.tests.server.conftest import join_run_workers, make_capturing_server

STOPPED = "Task stopped by user"


class _GatedHandler(ScriptedHandler):
    """Hold every model request until ``gate`` is set; ``entered`` says one arrived."""

    entered = threading.Event()
    gate = threading.Event()

    def do_POST(self) -> None:  # noqa: N802
        """Note the request, wait for the gate, then answer from the script."""
        type(self).entered.set()
        type(self).gate.wait(60)
        super().do_POST()


def _gated_handler() -> type[_GatedHandler]:
    """Return a :class:`_GatedHandler` with events of its own."""
    return type(
        "Gated", (_GatedHandler,), {"entered": threading.Event(), "gate": threading.Event()},
    )


def _tab_events(events: list[dict[str, Any]], tab_id: str, kind: str) -> list[dict[str, Any]]:
    """Return the captured events of type *kind* stamped with *tab_id*."""
    return [e for e in list(events) if e.get("type") == kind and e.get("tabId") == tab_id]


def _run_state(tab_id: str) -> tuple[threading.Event | None, threading.Thread | None]:
    """Return the stop event and worker of the run on *tab_id*, read under the state lock."""
    with agent_state.STATE_LOCK:
        state = agent_state.find_by_tab(tab_id)
        if state is None:
            return None, None
        return state.stop_event, state.task_thread


def test_stop_command_interrupts_running_task(tmp_path: Path) -> None:
    """A Stop sent while the run waits on its model ends that run as stopped."""
    earlier = set(threading.enumerate())
    server, events = make_capturing_server()
    tab_id = "daemon-stop-e2e"
    handler = _gated_handler()
    worker: threading.Thread | None = None
    try:
        with serve([tool_call_body("Bash", {"command": "sleep 30"}, 500)], handler) as (
            url,
            requests,
        ):
            try:
                server._handle_command({
                    "type": "run",
                    "tabId": tab_id,
                    "prompt": "Count to one trillion very slowly",
                    "model": MODEL,
                    "modelConfig": {"base_url": url, "api_key": "local"},
                    "classifyTasks": False,
                    "workDir": str(tmp_path),
                    "useWorktree": False,
                })
                assert handler.entered.wait(60), "the run never asked its model"
                stop_event, worker = _run_state(tab_id)
                assert stop_event is not None and worker is not None
                assert not stop_event.is_set()

                server._handle_command({"type": "stop", "tabId": tab_id})

                assert stop_event.is_set(), "stop command did not set the run's stop_event"
            finally:
                handler.gate.set()
            if worker is not None:
                worker.join(60)
            assert worker is not None and not worker.is_alive(), "the stopped run never ended"
        assert _tab_events(events, tab_id, "task_stopped")
        state = agent_state.find_by_tab(tab_id)
        assert state is not None
        # The run's own result is attributed to its task, not to the tab.
        results = [
            e for e in list(events)
            if e.get("type") == "result" and e.get("taskId") == state.task_id
        ]
        assert [r["text"] for r in results] == [STOPPED]
        assert _tab_events(events, tab_id, "status")[-1]["running"] is False
        assert len(requests) <= 2, "the stopped run went on asking its model"
    finally:
        join_run_workers(earlier)
        agent_state.agent_states.clear()


def test_status_running_false_after_force_stop() -> None:
    """A run that ignores its stop event is interrupted by the watchdog and ends stopped."""
    earlier = set(threading.enumerate())
    server, events = make_capturing_server()
    tab_id = "force-stop-tab"
    entered = threading.Event()
    interrupted = threading.Event()
    release = threading.Event()

    def uncooperative(cmd: dict[str, Any]) -> None:
        try:
            entered.set()
            while not release.wait(0.05):
                pass  # never looks at the stop event
        except KeyboardInterrupt:
            interrupted.set()
            raise

    server._run_task_inner = uncooperative  # type: ignore[method-assign]
    try:
        server._handle_command({"type": "run", "prompt": "x", "model": "m", "tabId": tab_id})
        assert entered.wait(30), "the run never started"
        stop_event, worker = _run_state(tab_id)
        assert stop_event is not None and worker is not None

        server._handle_command({"type": "stop", "tabId": tab_id})

        assert interrupted.wait(30), "the watchdog never interrupted the run"
        worker.join(30)
        assert not worker.is_alive()
        assert not release.is_set()
        results = _tab_events(events, tab_id, "result")
        assert [r["text"] for r in results] == [STOPPED]
        assert _tab_events(events, tab_id, "status")[-1]["running"] is False
    finally:
        release.set()
        join_run_workers(earlier)
        state = agent_state.find_by_tab(tab_id)
        if state is not None:
            agent_state.unregister(state.task_id, state)
