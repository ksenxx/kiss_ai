# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression: server-shutdown cancellation must not masquerade as a user stop.

Production failure (task 3025 in the bundled ``history.db``): a task was
running in its worker thread (step 3 of 100) when ``kiss-web`` received a
routine restart ``SIGTERM`` — a daemon / LaunchAgent restart triggered by
an in-progress KISS Sorcar update.  The graceful-shutdown path
(:meth:`RemoteAccessServer._stop_active_agent_tasks`) injects a
``KeyboardInterrupt`` into the worker exactly like the user clicking
"Stop".  Both paths were therefore indistinguishable and the row was
persisted as ``"Task stopped by user"`` (event ``task_stopped``) — so the
post-mortem analysis wrongly told the user that *they* stopped the task.

The fix marks the task's state with
:attr:`AgentState.interrupted_by_shutdown` before the shutdown
helper injects the interrupt; the task-runner's ``except KeyboardInterrupt``
handler then persists ``"Task interrupted by server restart/shutdown"``
(event ``task_interrupted``) for the shutdown path while leaving the
genuine "Stop" button path at ``"Task stopped by user"`` (event
``task_stopped``).

Both tests run a real ``ChatSorcarAgent`` task of the remote server's
:class:`AgentServer` against the loopback stand-in model.  The model
asks for a tool call, and the run's SEA guard of that call parks in a
non-cooperative ``sleep`` loop (an agent wedged in a slow call: it never
polls the stop event), so only the injected ``KeyboardInterrupt`` ends
it.  The tests then drive the two cancellation paths and assert the
persisted ``task_history.result`` AND the lifecycle event type of the
run's own row.
"""

from __future__ import annotations

import textwrap
import threading
from pathlib import Path
from typing import Any, cast

from kiss.agents.sorcar import persistence as _persistence
from kiss.server import agent_state
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.server.conftest import join_run_workers, stop_task
from kiss.tests.server.parallel_agent_harness import (
    finish_response,
    tool_call_response,
    wait_for,
)
from kiss.tests.server.test_chat_viewer_fanout_sweep1030 import _rows_of, _RunHarness

_PARKING_SEA = textwrap.dedent(
    """
    import time
    from pathlib import Path

    from kiss.agents.seas.base.base_sea import ALLOW, BaseSea


    class Sea(BaseSea):
        def tool_call_hook(self, name, args):
            Path({entered!r}).touch()
            deadline = time.monotonic() + 30.0
            while not Path({release!r}).exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            return ALLOW
    """
)


class TestTaskInterruptedVsStopped(_RunHarness):
    """SIGTERM-shutdown cancellation and a user "Stop" must be distinct."""

    def setUp(self) -> None:
        super().setUp()
        self.remote = RemoteAccessServer(
            use_tunnel=False,
            work_dir=str(self.home.repo),
            url_file=self.home.tmpdir / "url.json",
            local_endpoint_file=self.home.tmpdir / "sorcar-local.json",
        )
        # The run belongs to the remote server, as in production, so its
        # shutdown sweep finds the worker in the registry.
        self.server = self.remote._agent_server
        self.server.work_dir = str(self.home.repo)
        self.winding_down = threading.Event()

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        if self.winding_down.is_set():
            return finish_response("unparked")
        return tool_call_response("Bash", {"command": "true", "description": "park"})

    def _unpark(self, earlier: set[threading.Thread], release: Path) -> None:
        """End a run a failed test left parked, before its model and home go.

        The model's next answer finishes the run, the guard is released,
        and every worker started since *earlier* is joined; a survivor is
        kept as a leftover so the home outlives it (``join_run_workers``).
        """
        self.winding_down.set()
        release.touch()
        join_run_workers(earlier, timeout=30)

    def _start_parked(self, tab_id: str) -> tuple[Any, str]:
        """Start a run on *tab_id* and wait until its SEA guard has parked it.

        Returns:
            ``(worker_thread, task_id)`` of the run's own row, once the
            worker is in the guard and ``is_task_active`` is set.
        """
        entered = self.home.tmpdir / f"{tab_id}.entered"
        release = self.home.tmpdir / f"{tab_id}.release"
        sea = self.home.tmpdir / f"{tab_id}_sea.py"
        sea.write_text(
            _PARKING_SEA.format(entered=str(entered), release=str(release)),
            encoding="utf-8",
        )
        # Runs before the harness stops the model and removes the home.
        self.addCleanup(self._unpark, set(threading.enumerate()), release)
        chat_id = f"chat-{tab_id}"
        worker = self._start(tab_id, chat_id, f"cancel-while-running-{tab_id}", seaPath=str(sea))
        self.assertTrue(wait_for(entered.exists, 30), "the run never reached its tool call")
        state = agent_state.find_by_tab(tab_id)
        assert state is not None
        self.assertTrue(state.is_task_active, "is_task_active was never set on the state")
        (task_id,) = _rows_of(chat_id)
        return worker, task_id

    def _persisted(self, task_id: str) -> tuple[str, list[str]]:
        """Return ``(result, event_types)`` persisted for the row *task_id*."""
        _persistence._flush_chat_events()
        row = (
            _persistence._get_db()
            .execute("SELECT result FROM task_history WHERE id = ?", (task_id,))
            .fetchone()
        )
        assert row is not None
        loaded = _persistence._load_chat_events_by_task_id(task_id)
        events = cast(list[dict[str, Any]], loaded["events"]) if loaded else []
        return str(row["result"]), [str(e.get("type")) for e in events]

    def test_shutdown_persists_task_interrupted_label(self) -> None:
        """The shutdown path persists the restart/shutdown-specific outcome.

        ``_stop_active_agent_tasks`` (reached only on ``SIGTERM`` / daemon
        restart) must persist ``"Task interrupted by server
        restart/shutdown"`` and emit a ``task_interrupted`` lifecycle
        event — NOT the user-stop label.
        """
        worker, task_id = self._start_parked("interrupt-shutdown-1")

        self.remote._stop_active_agent_tasks(timeout=12.0)
        worker.join(timeout=5)
        self.assertFalse(worker.is_alive(), "shutdown left the worker running")

        result, types = self._persisted(task_id)
        self.assertEqual(result, "Task interrupted by server restart/shutdown")
        self.assertIn("task_interrupted", types)
        self.assertNotIn("task_stopped", types)

    def test_manual_stop_persists_task_stopped_label(self) -> None:
        """The user "Stop" button keeps the original stopped outcome.

        A Stop must persist ``"Task stopped by user"`` and emit a
        ``task_stopped`` event — unchanged by the shutdown-labelling fix.
        """
        tab_id = "interrupt-userstop-1"
        worker, task_id = self._start_parked(tab_id)

        stop_task(self.server, tab_id)
        worker.join(timeout=10)
        self.assertFalse(worker.is_alive(), "manual stop left the worker running")

        result, types = self._persisted(task_id)
        self.assertEqual(result, "Task stopped by user")
        self.assertIn("task_stopped", types)
        self.assertNotIn("task_interrupted", types)
