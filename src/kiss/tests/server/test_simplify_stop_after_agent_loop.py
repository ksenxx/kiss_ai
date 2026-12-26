# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a Stop clicked after the agent loop ended is not force-injected.

After the last ``agent.run`` returns, ``_run_task_inner``'s post-run
``finally`` still persists the row, auto-commits and presents the
worktree.  During that cleanup ``state.task_thread`` and
``state.stop_event`` are still set, so ``_signal_stop`` accepts a Stop
click and arms the watchdog; and because the run completed normally
``_cancel_outcome`` never raised ``stop_acknowledged``, so one second
later ``_force_stop_thread`` injected ``KeyboardInterrupt`` into the
cleanup: the row stayed at the abrupt-failure sentinel and the runner
logged "Cleanup interrupted".

The fix acknowledges the stop at the top of the post-run ``finally``
(there is nothing left to interrupt), exactly as ``_cancel_outcome``
does for a stop caught inside the loop.

The acknowledgement takes ``STATE_LOCK``, the lock the watchdog injects
under, so an interrupt injected just before it lands on the worker as
it takes the lock: before the stop is acknowledged.  Raised out of the
post-run ``finally`` it skipped the whole cleanup (the row kept no
result and a "stopped" result followed the failure's); raised out of
``_run_task``'s setup-failure handler it skipped the failure ``result``.
The acknowledgement is therefore repeated until it has run.

The tests drive the REAL ``_run_task`` worker, the REAL stop watchdog
(or its injection step, ``inject_if_owned``) and the REAL SQLite
persistence.  The only substitution is the agent's LLM loop (``run``
returns or fails at once) and one hook per test that places the Stop:
``_flush_warnings``, the first call of the post-run cleanup, presses
Stop and waits until the real watchdog has finished; a gate parks the
worker until the test holds ``STATE_LOCK``, the interrupt is injected
once the worker waits for the lock in ``_end_run``'s acknowledgement.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.core.locked import locked_call
from kiss.core.utils import finish
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.server import AgentServer
from kiss.server.task_runner import (
    _end_agent_loop,
    _end_run,
    _end_run_before_loop,
    _state_owns_thread,
    inject_if_owned,
)
from kiss.tests.server.conftest import (
    CapturePrinter,
    allocate_row,
    clear_tab_states,
    launch_run,
    row_result,
    stop_from_worker,
)

_RESULT_TEXT = "stop-after-loop finished"
_LOOP_FAILURE = "boom at the end of the loop"
_SETUP_FAILURE = "boom during setup"


class _Gate:
    """Parks the worker once, until the test holds ``STATE_LOCK``."""

    def __init__(self) -> None:
        self.parked = threading.Event()
        self.resume = threading.Event()
        self.resumed = False

    def park(self) -> None:
        """Block the calling worker until the test resumes it (first call only)."""
        if not self.parked.is_set():
            self.parked.set()
            self.resumed = self.resume.wait(30)


class _GatedPrinter(CapturePrinter):
    """Capture printer that parks the worker right after the loop's failure ``result``."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = _Gate()

    def broadcast(self, event: dict[str, Any]) -> None:
        """Broadcast *event*; park once it was the failed subtask's ``result``."""
        super().broadcast(event)
        if event.get("type") == "result" and _LOOP_FAILURE in str(event.get("text")):
            self.gate.park()


class _StopDuringCleanupAgent(ChatSorcarAgent):
    """Agent that finishes at once and presses Stop from inside the cleanup."""

    server: AgentServer
    tab_id: str
    task_id: str = ""
    watchdog_done = False

    def run(self, *args: Any, **kwargs: Any) -> str:
        """Allocate the task row and return a successful result."""
        self.task_id = allocate_row(self, kwargs.get("prompt_template", ""))
        return finish(True, summary_in_html=f"<p>{_RESULT_TEXT}</p>")

    def _flush_warnings(self, printer: Any) -> None:
        """Press Stop, then wait until the watchdog has finished (an injection lands here)."""
        super()._flush_warnings(printer)
        self.watchdog_done = stop_from_worker(self.server, self.tab_id)


class _LoopFailureAgent(ChatSorcarAgent):
    """Agent whose run allocates its row and fails."""

    task_id: str = ""

    def run(self, *args: Any, **kwargs: Any) -> str:
        """Allocate the task row, then raise."""
        self.task_id = allocate_row(self, kwargs.get("prompt_template", ""))
        raise RuntimeError(_LOOP_FAILURE)


class _SetupFailureAgent(ChatSorcarAgent):
    """Agent whose pre-run classification parks at its gate, then fails the setup."""

    gate: _Gate

    def classify_task_for_run(self, *args: Any, **kwargs: Any) -> None:
        """Park, then raise before the run's agent loop starts."""
        self.gate.park()
        raise RuntimeError(_SETUP_FAILURE)


def _acknowledging(
    worker: threading.Thread, state: AgentState, end: Callable[[AgentState], None],
) -> bool:
    """True when *worker* is in ``_end_run``'s ``locked_call(STATE_LOCK, end, state)``."""
    frame = sys._current_frames().get(worker.ident or 0)
    if frame is None or frame.f_code is not locked_call.__code__:
        return False
    call = frame.f_locals
    return (
        frame.f_back is not None
        and frame.f_back.f_code is _end_run.__code__
        and call.get("lock") is agent_state.STATE_LOCK
        and call.get("fn") is end
        and call.get("args", (None,))[0] is state
    )


def _stop_at_acknowledgement(
    state: AgentState,
    worker: threading.Thread,
    gate: _Gate,
    end: Callable[[AgentState], None],
) -> None:
    """Run *worker* and land a Stop's interrupt in its acknowledgement *end*.

    The worker parks at *gate*; holding ``STATE_LOCK``, the test sets the
    stop event (as ``_signal_stop`` does), lets the worker run on until
    it is in ``_end_run``'s take of the lock for *end*, and injects
    through the watchdog's own guarded step.  Releasing the lock hands
    it to the worker together with the pending interrupt.
    """
    worker.start()
    try:
        assert gate.parked.wait(30), "worker never reached the gate"
        with agent_state.STATE_LOCK:
            assert state.stop_event is not None
            state.stop_event.set()
            gate.resume.set()
            deadline = time.monotonic() + 30
            while not _acknowledging(worker, state, end):
                assert time.monotonic() < deadline, "worker never reached the acknowledgement"
                time.sleep(0.01)
            assert inject_if_owned(worker, partial(_state_owns_thread, state, worker)) == 1
    finally:
        gate.resume.set()
        worker.join(timeout=30)
    assert not worker.is_alive(), "worker never finished"
    assert gate.resumed, "the gate timed out instead of being resumed"


def test_stop_after_agent_loop_does_not_interrupt_cleanup(
    caplog: pytest.LogCaptureFixture, tmp_path: Path,
) -> None:
    tab_id = "stop-after-loop-tab"
    printer = CapturePrinter()
    agent = _StopDuringCleanupAgent("Sorcar")
    agent.server, _state, worker = launch_run(tab_id, agent, printer, tmp_path)
    agent.tab_id = tab_id
    try:
        with caplog.at_level(logging.DEBUG, logger="kiss.server.task_runner"):
            worker.start()
            worker.join(timeout=30)
            assert not worker.is_alive(), "worker never finished"
    finally:
        clear_tab_states(tab_id)

    # The worker waited out the whole watchdog in the cleanup, so no
    # later injection can reach it.
    assert agent.watchdog_done, "the Stop watchdog did not finish"
    assert agent.task_id, "agent.run never allocated a row"
    assert "Cleanup interrupted" not in caplog.text
    assert _RESULT_TEXT in row_result(agent.task_id)
    types = [e.get("type") for e in printer.events]
    assert types.count("task_done") == 1, types
    assert {"type": "status", "running": False, "tabId": tab_id} in printer.events


def test_interrupt_in_the_loop_end_acknowledgement_keeps_the_cleanup(tmp_path: Path) -> None:
    """The failed subtask's row and terminal event survive an interrupt landing in the ack."""
    tab_id = "stop-at-loop-ack-tab"
    printer = _GatedPrinter()
    agent = _LoopFailureAgent("Sorcar")
    _server, state, worker = launch_run(tab_id, agent, printer, tmp_path)
    try:
        _stop_at_acknowledgement(state, worker, printer.gate, _end_agent_loop)
    finally:
        clear_tab_states(tab_id)

    assert printer.result_texts() == [f"Task failed: {_LOOP_FAILURE}"]
    assert _LOOP_FAILURE in row_result(agent.task_id)
    types = [e.get("type") for e in printer.events]
    assert types.count("task_error") == 1, types
    assert {"type": "status", "running": False, "tabId": tab_id} in printer.events


def test_interrupt_in_the_setup_failure_acknowledgement_keeps_the_result(
    tmp_path: Path,
) -> None:
    """A setup failure is still reported when an interrupt lands in its acknowledgement."""
    tab_id = "stop-at-setup-ack-tab"
    printer = CapturePrinter()
    agent = _SetupFailureAgent("Sorcar")
    agent.gate = _Gate()
    _server, state, worker = launch_run(tab_id, agent, printer, tmp_path)
    try:
        _stop_at_acknowledgement(state, worker, agent.gate, _end_run_before_loop)
    finally:
        clear_tab_states(tab_id)

    assert printer.result_texts() == [f"Task failed: RuntimeError: {_SETUP_FAILURE}"]
    assert {"type": "status", "running": False, "tabId": tab_id} in printer.events
