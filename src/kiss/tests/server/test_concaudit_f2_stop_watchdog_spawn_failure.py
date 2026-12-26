# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""An accepted Stop must be enforced even when its watchdog thread cannot start.

``_TaskRunnerMixin._signal_stop`` (task_runner.py) acknowledges the Stop
to the UI (``stop_ack accepted=True``) and sets the cooperative stop
event; ``_enforce_stop`` then starts the watchdog thread that injects
``KeyboardInterrupt`` into a task thread which does not honour the
event.  That ``Thread.start()`` was unguarded: under thread exhaustion
it raised ``RuntimeError: can't start new thread`` out of the command
handler, and a task blocked in a non-cooperative call — which is
exactly the case the watchdog exists for — was never interrupted,
although the user had already been told the click landed.

Reproduced for real: a registered task whose worker thread ignores the
stop event, and ``RLIMIT_NPROC`` lowered to 1 around the ``stop_task``
call so the watchdog's ``Thread.start`` genuinely fails (threads count
against the limit for a non-root uid).  With the fix the stop is
enforced inline: the worker receives the interrupt and exits.
"""

from __future__ import annotations

import threading
import time
from functools import partial
from typing import Any

import pytest

from kiss.core.locked import locked_call
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.server import AgentServer
from kiss.server.task_runner import _TaskRunnerMixin
from kiss.tests.conftest import (
    nproc_limit_lowered_to_one,
    thread_start_can_be_starved,
)
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.conftest import stop_task
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_conc2026_shutdown_sweep_injection import _StubbornWorker

_WATCHDOG = _TaskRunnerMixin._force_stop_thread.__code__


def _note_thread(threads: list[threading.Thread], _frame_locals: dict[str, Any]) -> bool:
    """Record the thread entering the watchdog and let it go on: a *matching* of Pause."""
    threads.append(threading.current_thread())
    return False


def test_stop_is_enforced_inline_when_watchdog_thread_cannot_start(
    clean_registry: None,
) -> None:
    """A watchdog spawn failure still interrupts the non-cooperative worker."""
    if not thread_start_can_be_starved():
        pytest.skip("RLIMIT_NPROC cannot starve Thread.start on this host")
    printer = MemoryPrinter()
    server = AgentServer(printer=printer)
    tab_id = "TAB-F2-STOP"
    worker = _StubbornWorker()
    state = AgentState(
        "f2-stop-task",
        tab_id=tab_id,
        server_owned=True,
        stop_event=threading.Event(),
        task_thread=worker.thread,
    )
    agent_state.register(state)
    watchdog_threads: list[threading.Thread] = []
    try:
        worker.thread.start()
        with Pause(_WATCHDOG, partial(_note_thread, watchdog_threads)):
            with nproc_limit_lowered_to_one():
                stop_task(server, tab_id)

            assert state.stop_event is not None and state.stop_event.is_set()
            assert worker.finished.wait(15), "the worker was never interrupted"
    finally:
        worker.stop()
    assert worker.interrupted.is_set(), "the worker exited without an interrupt"
    # The watchdog ran once, inline on the commanding thread.
    assert watchdog_threads == [threading.current_thread()], watchdog_threads
    acks = [e for e in printer.emitted if e.get("type") == "stop_ack"]
    assert acks and acks[-1].get("accepted") is True, printer.emitted


class _CooperativeRun:
    """A real thread that honours the stop event and then ends its run under ``STATE_LOCK``.

    As the runner ends a stopped run, it acknowledges the stop and
    gives up the task thread under the lock (``_end_run`` and
    ``_release_run_state``).  A started run is the task thread itself;
    an unstarted one is ``_cmd_run``'s dispatcher, whose pre-start
    handshake finds the stop flagged and never starts the task thread.
    Every ``KeyboardInterrupt`` injected meanwhile is counted.
    """

    def __init__(self, tab_id: str, started: bool) -> None:
        self.injections = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.stop_event = threading.Event()
        self.state = AgentState(
            f"task-of-{tab_id}",
            tab_id=tab_id,
            server_owned=True,
            stop_event=self.stop_event,
            task_thread=self.thread if started else threading.Thread(daemon=True),
        )
        agent_state.register(self.state)
        self.thread.start()

    def _run(self) -> None:
        self.stop_event.wait(60)
        while self.state.task_thread is not None:
            try:
                locked_call(agent_state.STATE_LOCK, self._end)
            except KeyboardInterrupt:
                self.injections += 1

    def _end(self) -> None:
        self.state.stop_acknowledged = True
        self.state.task_thread = None


@pytest.mark.parametrize("started", [True, False])
def test_stop_command_enforces_inline_outside_the_state_lock(
    clean_registry: None, started: bool,
) -> None:
    """The ``stop`` command whose watchdog cannot start lets the run end meanwhile.

    ``_cmd_stop`` checks and signals the Stop in one hold of
    ``STATE_LOCK``.  The inline watchdog used to run inside that hold:
    a task that had seen the Stop could not take the lock to
    acknowledge it, so it sat out the watchdog's 11 s of joins and was
    injected twice, and the pre-start handshake of a run not started
    yet was shut out for the watchdog's 30 s wait for that start.
    """
    if not thread_start_can_be_starved():
        pytest.skip("RLIMIT_NPROC cannot starve Thread.start on this host")
    printer = MemoryPrinter()
    server = AgentServer(printer=printer)
    tab_id = f"TAB-F2-CMD-{started}"
    run = _CooperativeRun(tab_id, started)

    with nproc_limit_lowered_to_one():
        t0 = time.monotonic()
        server._cmd_stop({"type": "stop", "tabId": tab_id})
        elapsed = time.monotonic() - t0

    run.thread.join(15)
    assert not run.thread.is_alive()
    assert run.stop_event.is_set()
    assert run.state.stop_acknowledged
    assert run.injections == 0, "the run was injected while it waited to acknowledge"
    assert elapsed < 5, elapsed
    acks = [e for e in printer.emitted if e.get("type") == "stop_ack"]
    assert [(a["tabId"], a["accepted"]) for a in acks] == [(tab_id, True)]


def test_stop_uses_the_watchdog_thread_when_it_can_start(
    clean_registry: None,
) -> None:
    """The ordinary path still enforces the stop asynchronously."""
    printer = MemoryPrinter()
    server = AgentServer(printer=printer)
    tab_id = "TAB-F2-STOP-OK"
    worker = _StubbornWorker()
    state = AgentState(
        "f2-stop-task-ok",
        tab_id=tab_id,
        server_owned=True,
        stop_event=threading.Event(),
        task_thread=worker.thread,
    )
    agent_state.register(state)
    watchdog_threads: list[threading.Thread] = []
    try:
        worker.thread.start()
        with Pause(_WATCHDOG, partial(_note_thread, watchdog_threads)):
            stop_task(server, tab_id)
            assert worker.finished.wait(15), "the worker was never interrupted"
    finally:
        worker.stop()
    assert worker.interrupted.is_set()
    # The command handler did not wait: a thread of its own ran the watchdog.
    assert len(watchdog_threads) == 1, watchdog_threads
    assert watchdog_threads[0] is not threading.current_thread()
