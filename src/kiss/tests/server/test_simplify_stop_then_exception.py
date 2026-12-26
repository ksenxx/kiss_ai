# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: an agent that raises while a Stop is pending ends with ONE result.

When the user pressed Stop and the agent then raised a plain
``Exception`` (a tool aborted by the stop, say), the per-subtask
``except Exception`` branch broadcast ``Task failed: …`` without
acknowledging the stop.  The watchdog armed by ``_signal_stop`` therefore
still owned the thread and, one second later, injected
``KeyboardInterrupt`` into whatever the runner was doing — when that
was the failure broadcast itself, the outer handler ran
``_cancel_outcome`` and broadcast a SECOND terminal result ("Task
stopped by user"), both recorded under the same row.

The fix reports a stop that was pending when the agent raised as the
stop (``_cancel_outcome``), which also acknowledges it so the watchdog
has nothing left to inject.

The test drives the REAL ``_run_task`` worker, the REAL stop watchdog
and the REAL SQLite persistence.  The agent's LLM loop presses Stop
and raises at once; the printer holds the terminal ``result`` broadcast,
where an injection would land before the fix, until the real watchdog
has finished.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.server.server import AgentServer
from kiss.tests.server.conftest import (
    CapturePrinter,
    StopWatchdogProbe,
    allocate_row,
    clear_tab_states,
    launch_run,
    row_result,
    stop_task,
)


class _SlowResultPrinter(CapturePrinter):
    """Capture printer that holds the worker's first ``result`` until the watchdog is done."""

    worker: threading.Thread | None = None
    watchdog: StopWatchdogProbe | None = None
    watchdog_done = False

    def broadcast(self, event: dict[str, Any]) -> None:
        """Record *event*; on the worker's first ``result``, wait out the Stop watchdog."""
        first_result = event.get("type") == "result" and not self.result_texts()
        worker = threading.current_thread()
        if first_result and worker is self.worker and self.watchdog is not None:
            self.watchdog_done = self.watchdog.join(30)
        super().broadcast(event)


class _StopThenRaiseAgent(ChatSorcarAgent):
    """Agent whose loop presses Stop and then raises a plain exception."""

    server: AgentServer
    tab_id: str
    task_id: str = ""

    def run(self, *args: Any, **kwargs: Any) -> str:
        """Allocate the task row, press Stop, raise."""
        self.task_id = allocate_row(self, kwargs.get("prompt_template", ""))
        stop_task(self.server, self.tab_id)
        raise RuntimeError("tool aborted")


def test_exception_with_pending_stop_yields_one_result(tmp_path: Path) -> None:
    tab_id = "stop-then-raise-tab"
    printer = _SlowResultPrinter()
    agent = _StopThenRaiseAgent("Sorcar")
    agent.server, _state, worker = launch_run(
        tab_id, agent, printer, tmp_path, prompt="stop then raise",
    )
    agent.tab_id = tab_id
    printer.worker = worker
    try:
        with StopWatchdogProbe(worker) as printer.watchdog:
            worker.start()
            worker.join(timeout=60)
        assert not worker.is_alive(), "worker never finished"
    finally:
        clear_tab_states(tab_id)

    assert printer.watchdog_done, "the Stop watchdog did not finish"
    results = [e for e in printer.events if e.get("type") == "result"]
    assert len(results) == 1, [e.get("text") for e in results]
    assert results[0]["text"] == "Task stopped by user"
    assert results[0]["success"] is False
    ends = [e for e in printer.events if e.get("type") == "task_stopped"]
    assert len(ends) == 1, [e.get("type") for e in printer.events]
    assert row_result(agent.task_id) == "Task stopped by user"
