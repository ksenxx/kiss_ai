# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt 6: exceptions escaping ``_run_task_inner`` killed the task
thread SILENTLY (group E).

``_TaskRunnerMixin._run_task`` had no exception handler around
``_run_task_inner``: any exception raised BEFORE the inner method's
big ``try`` block (or re-raised from its pre-snapshot guard, e.g. a
git failure in ``_capture_pre_snapshot``) unwound straight through
the worker thread.  The spinner stopped (``status running=False`` is
broadcast in the ``finally``) but NO ``result`` / ``task_error`` /
``task_done`` event was ever broadcast or persisted — the user saw
the task simply vanish with no explanation.

Two deterministic triggers:

* ``attachments`` that is not a list (e.g. an int from a malformed
  client): ``for att in raw_attachments`` raised ``TypeError`` at the
  very top of ``_run_task_inner``, before even the model check.
  (Iteration 3 fixed malformed attachment *entries*; a non-iterable
  attachments *field* still killed the thread.)
* a non-string ``prompt``: ``prompt[:200]`` in the "Task started"
  log call raised ``TypeError`` after the pre-task snapshot, outside
  the inner ``try``.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from kiss.server.server import AgentServer
from kiss.tests.server.conftest import clear_agent_states, join_run_workers
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    StandInModelServer,
    finish_response,
)

_END_EVENT_TYPES = ("result", "task_done", "task_error", "task_stopped")


def _finish(_request: dict[str, Any]) -> dict[str, Any]:
    """Should a crash not happen, the run finishes at once."""
    return finish_response("ok")


class TestSilentTaskDeath(unittest.TestCase):
    """A crash before the agent runs must surface a user-visible event."""

    def setUp(self) -> None:
        self._earlier_threads = set(threading.enumerate())
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-bughunt6-silent-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(clear_agent_states)
        self.work_dir = str(Path(self.tmpdir) / "wd")
        Path(self.work_dir).mkdir()
        self.standin = StandInModelServer(_finish)
        self.addCleanup(self.standin.stop)
        self.server = AgentServer()
        self.events: list[dict[str, Any]] = []
        self.server.printer.broadcast = self.events.append  # type: ignore[assignment]
        # Runs first: no worker outlives the test into the cleanups above.
        self.addCleanup(join_run_workers, self._earlier_threads)

    def _run_and_collect(self, cmd: dict[str, Any]) -> list[dict[str, Any]]:
        """Dispatch a run command, join its worker and return every event."""
        self.server._handle_command(
            {**cmd, "model": STANDIN_MODEL, "modelConfig": self.standin.model_config}
        )
        join_run_workers(self._earlier_threads)
        events = list(self.events)
        assert {"type": "status", "running": False} in [
            {"type": e.get("type"), "running": e.get("running")} for e in events
        ], f"the task never reported its end: {events!r}"
        return events

    def test_noniterable_attachments_not_silent(self) -> None:
        events = self._run_and_collect({
            "type": "run",
            "prompt": "bughunt6 silent death",
            "tabId": "bh6-att",
            "workDir": self.work_dir,
            "attachments": 5,
        })
        end_events = [e for e in events if e.get("type") in _END_EVENT_TYPES]
        assert end_events, (
            "task thread died silently on a non-iterable attachments "
            f"field — no result/task_done/task_error event: {events!r}"
        )

    def test_nonstring_prompt_not_silent(self) -> None:
        events = self._run_and_collect({
            "type": "run",
            "prompt": 5,
            "tabId": "bh6-prompt",
            "workDir": self.work_dir,
        })
        end_events = [e for e in events if e.get("type") in _END_EVENT_TYPES]
        assert end_events, (
            "task thread died silently on a non-string prompt — no "
            f"result/task_done/task_error event: {events!r}"
        )


if __name__ == "__main__":
    unittest.main()
