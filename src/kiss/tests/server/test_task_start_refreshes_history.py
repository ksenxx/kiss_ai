# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: starting a task must refresh the History sidebar.

User-visible bug
----------------
When a task is started from the chat page, the task's panel
does not appear in the History sidebar until the task FINISHES.

Root cause (pre-fix)
--------------------
The frontend's ``refreshHistory()`` is triggered by a ``tasks_updated``
broadcast or by ``status running=True``.  The status is sent before
``ChatSorcarAgent.run`` inserts the ``task_history`` row, and the only
``tasks_updated`` came at the END of the task, so the sidebar's one
refresh at start found no row.

Fix under test
--------------
``ChatSorcarAgent.run`` emits ``{"type": "tasks_updated"}`` right after
``_add_task`` has committed the row.

The run is real: a real ``AgentServer`` and agent whose model is a
loopback endpoint (no API key needed) that holds the agent's first call,
so the task is provably still running while the test looks.
"""

from __future__ import annotations

import functools
import shutil
import tempfile
import threading
import unittest
from typing import Any, cast

import kiss.agents.sorcar.persistence as th
from kiss.server import agent_state
from kiss.server.json_printer import JsonPrinter
from kiss.server.server import AgentServer
from kiss.tests.conftest import wait_for
from kiss.tests.persistence_helpers import keep_leftover_worker, retire_when_drained
from kiss.tests.server.conftest import (
    PersistenceState,
    clear_agent_states,
    init_repo,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.parallel_agent_harness import STANDIN_MODEL
from kiss.tests.server.test_sent_file_previews import _GatedModel


class HeldRunCase(unittest.TestCase):
    """A real task run whose first model call is held until cleanup."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        try:
            saved = redirect_persistence(self.tmpdir)
        except BaseException:
            shutil.rmtree(self.tmpdir)
            raise
        # Deferred while a worker that outlived its join runs (see _join).
        self.addCleanup(retire_when_drained, functools.partial(_retire, saved, self.tmpdir))
        init_repo(self.tmpdir)
        self.model = _GatedModel()
        self.addCleanup(self.model.stop)
        self.model.hold()

    def start_held_run(self, server: AgentServer, tab_id: str, prompt: str) -> None:
        """Start a run on *tab_id* and return once its model call is held.

        Cleanups registered here release the model and join the worker,
        asserting it ended, before the model and persistence are torn down.
        """
        server._handle_command({
            "type": "run",
            "prompt": prompt,
            "model": STANDIN_MODEL,
            "modelConfig": self.model.model_config,
            "workDir": self.tmpdir,
            "tabId": tab_id,
        })
        state = agent_state.find_by_tab(tab_id)
        assert state is not None
        # Read once: the worker clears its slot as it ends.
        thread = state.task_thread
        assert thread is not None
        self.addCleanup(self._join, thread)
        self.addCleanup(self.model.release)
        assert wait_for(self._model_called), "the run never called the model"

    def _model_called(self) -> bool:
        return bool(self.model.requests)

    @staticmethod
    def _join(thread: threading.Thread) -> None:
        thread.join(timeout=30)
        if thread.is_alive():
            keep_leftover_worker(thread)
            raise AssertionError("task worker did not end after the model was released")


def _retire(saved: PersistenceState, tmpdir: str) -> None:
    """Empty the registry, restore persistence and delete *tmpdir*."""
    clear_agent_states()
    try:
        restore_persistence(saved)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


class _CapturingPrinter(JsonPrinter):
    """Real :class:`JsonPrinter` that also keeps every broadcast event."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []
        self.events_lock = threading.Lock()

    def broadcast(self, event: dict[str, Any]) -> None:
        """Keep *event*, then broadcast it."""
        with self.events_lock:
            self.events.append(event)
        super().broadcast(event)

    def of_type(self, ev_type: str) -> list[dict[str, Any]]:
        """Return the events of *ev_type* broadcast so far."""
        with self.events_lock:
            return [e for e in self.events if e.get("type") == ev_type]


class TestTaskStartRefreshesHistory(HeldRunCase):
    """Starting a task must broadcast ``tasks_updated`` so the History
    sidebar refreshes while the task is still running."""

    def test_starting_task_broadcasts_tasks_updated_before_finish(self) -> None:
        """While the agent is RUNNING, ``tasks_updated`` must have been
        broadcast AND the new row must be present in ``task_history``.
        """
        printer = _CapturingPrinter()
        server = AgentServer(printer=printer)
        prompt = "starting task that should appear in history"
        self.start_held_run(server, "tab-start", prompt)

        rows = th._load_history(limit=10)
        assert rows, "expected at least one task_history row at start"
        assert rows[0]["task"] == prompt, f"unexpected task text in row: {rows[0]}"
        running_task_id = cast(str, rows[0]["id"])

        assert printer.of_type("tasks_updated"), (
            "no ``tasks_updated`` broadcast while the agent is running, so the "
            "History sidebar cannot show the task until it ENDS.  Broadcasts: "
            f"{[e.get('type') for e in printer.events]}"
        )

        before = len(printer.of_type("history"))
        server._get_history(query=None, offset=0)
        history_events = printer.of_type("history")
        assert len(history_events) > before, (
            "_get_history did not emit a fresh ``history`` broadcast"
        )
        sessions = history_events[-1].get("sessions") or []
        assert any(
            isinstance(s, dict) and s.get("task_id") == running_task_id
            for s in sessions
        ), (
            f"running task {running_task_id} missing from history "
            f"sidebar response while task is running: {sessions}"
        )


if __name__ == "__main__":
    unittest.main()
