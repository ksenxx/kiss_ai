# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: ``IsolatedKissHome.cleanup`` keeps the state of a run that has not started its worker.

A run registers its worker thread, sets its project up and only then
starts the thread; a Stop that lands in between makes the run's
dispatcher drop the worker, through the registry.  The cleanup used to
empty the registry at once: the dispatcher then found a replacement
state, the registered one kept owning a worker that never starts, and
no later test could have a home of its own.
"""

from __future__ import annotations

import functools
import threading

from kiss.agents.sorcar import persistence
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.persistence_helpers import drain_leftover_workers
from kiss.tests.server.parallel_agent_harness import (
    CapturePrinter,
    IsolatedKissHome,
    join_task_threads,
)
from kiss.tests.server.pause import Pause, on_thread

_TAB = "tab-stopped-before-start"


def test_a_run_stopped_before_its_start_releases_the_home() -> None:
    """A real Stop between the worker's registration and its start ends the run and frees the home.

    The dispatcher is held in its project setup, after it registered the
    unstarted worker; the Stop, the join that times out on the pending
    start and the home's cleanup all land there.
    """
    db_path_before = persistence._DB_PATH
    home = IsolatedKissHome(prefix="kiss-pending-start-")
    cleaned = False
    dispatcher: threading.Thread | None = None
    state = None
    try:
        printer = CapturePrinter()
        server = AgentServer(printer=printer)
        server.use_private_tab_registry(home.tmpdir / "tabs.json")
        run = {"type": "run", "tabId": _TAB, "prompt": "never runs", "workDir": str(home.repo)}
        dispatcher = threading.Thread(target=server._cmd_run, args=(run,), daemon=True)
        with Pause(
            AgentServer._apply_project_defaults.__code__, functools.partial(on_thread, dispatcher),
        ) as held:
            dispatcher.start()
            assert held.paused.wait(30), "the run never reached its project setup"
            state = agent_state.find_by_tab(_TAB)
            assert state is not None
            worker = state.task_thread
            assert worker is not None and worker.ident is None
            threads_before_stop = set(threading.enumerate())
            server._cmd_stop({"type": "stop", "tabId": _TAB})
            stop_watchdogs = set(threading.enumerate()) - threads_before_stop
            assert join_task_threads(0.0) == [(_TAB, worker)]
            cleaned = True
            home.cleanup()
            assert home.tmpdir.exists(), "the home of a pending start was removed"
        dispatcher.join(30)
        assert not dispatcher.is_alive()
        assert not held.expired
        # The dispatcher ended the run on the state it had registered: the
        # worker was never started and nothing owns it any more.
        assert worker.ident is None
        assert state.task_thread is None
        assert [e["tabId"] for e in printer.events_of_type("result")] == [_TAB]
        for watchdog in stop_watchdogs:
            watchdog.join(30)
            assert not watchdog.is_alive()
        drain_leftover_workers(5.0)
    finally:
        # A failure above must not keep every later test from its home: the
        # dispatcher, released when the pause ended, is joined, the state gives
        # up its worker and the home is retired.
        if dispatcher is not None and dispatcher.ident is not None:
            dispatcher.join(30)
        if state is not None:
            with agent_state.STATE_LOCK:
                state.task_thread = None
        if not cleaned:
            home.cleanup()
        drain_leftover_workers(5.0)
    assert not home.tmpdir.exists()
    assert persistence._DB_PATH == db_path_before
    assert agent_state.snapshot() == []
