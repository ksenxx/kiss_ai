# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The shutdown sweep re-checks ownership before injecting an interrupt.

Concurrency audit 2026 (C2): ``RemoteAccessServer._stop_active_agent_tasks``
— the graceful SIGTERM sweep — set every active state's stop event,
joined each worker for one second and then injected
``KeyboardInterrupt`` with NO re-check, unlike the user-Stop watchdog
(``_force_stop_thread``), which evaluates ``_state_owns_thread`` under
``STATE_LOCK`` immediately before every injection.  Consequences:

* a worker that honoured the cooperative stop and was already inside
  its legitimate cleanup ``finally`` (persisting the interrupted row,
  presenting the worktree — the very work the sweep's docstring says
  it exists to let finish) was interrupted AGAIN, aborting that
  cleanup;
* a worker performing the state's post-task merge was interrupted
  mid-merge, violating the "a merge is awaited, never stopped"
  invariant the sibling ``_await_active_merges`` enforces;
* in a narrow window a recycled thread ident could route the interrupt
  into an unrelated freshly spawned thread (closed by the
  ``task_thread is thread`` re-check under the lock, since the run's
  ``finally`` clears ``task_thread`` under the same lock before the
  thread can exit).

The fix guards the sweep's injection with the same
``_state_owns_thread`` predicate.  Tested with a REAL
``RemoteAccessServer``, real registered states and real threads; the
only substitution is the worker body itself, which stands in for an
agent run (external to the code under test).
"""

from __future__ import annotations

import threading
import time
from functools import partial
from pathlib import Path
from typing import Any

from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.task_runner import inject_if_owned
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_shutdown_persists_uninterruptible_worker import (
    _swallow_interrupts_until,
)


def _make_remote_server(tmp: Path) -> Any:
    from kiss.server.web_server import RemoteAccessServer

    return RemoteAccessServer(
        use_tunnel=False,
        url_file=str(tmp / "url.json"),
        local_endpoint_file=str(tmp / "sorcar-local.json"),
    )


class _CooperativeWorker:
    """Stands in for a run that honours the stop, then cleans up.

    On the stop event it acknowledges the cancellation through the
    REAL ``_cancel_outcome`` (exactly what ``_run_task_inner``'s
    interrupt handlers do) and then spends *cleanup_seconds* in its
    "cleanup finally" — longer than the sweep's 1 s pre-injection
    join, like a SQLite persist waiting out the busy timeout.  Records
    any ``KeyboardInterrupt`` landing in that cleanup.  ``acked`` is set
    once the stop is acknowledged.
    """

    def __init__(
        self, daemon: Any, state: AgentState, cleanup_seconds: float,
    ) -> None:
        self.daemon = daemon
        self.state = state
        self.cleanup_seconds = cleanup_seconds
        self.acked = threading.Event()
        self.interrupted = threading.Event()
        self.finished = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        try:
            stop = self.state.stop_event
            assert stop is not None
            stop.wait(30)
            self.daemon._cancel_outcome(self.state)  # acknowledges the stop
            self.acked.set()
            deadline = time.monotonic() + self.cleanup_seconds
            while time.monotonic() < deadline:
                time.sleep(0.005)
        except KeyboardInterrupt:
            self.interrupted.set()
        finally:
            self.finished.set()


class _StubbornWorker:
    """Stands in for a run wedged in a call that ignores the stop event.

    It spins in Python (so an injected ``KeyboardInterrupt`` lands at the
    next bytecode) for *lifetime* seconds or until :meth:`stop`.  An
    interrupt ends it, after *cleanup_seconds* in its "cleanup finally".
    """

    def __init__(self, lifetime: float = 60.0, cleanup_seconds: float = 0.0) -> None:
        self.lifetime = lifetime
        self.cleanup_seconds = cleanup_seconds
        self.release = threading.Event()
        self.interrupted = threading.Event()
        self.finished = threading.Event()
        self.thread = threading.Thread(target=self._spin, daemon=True)

    def _spin(self) -> None:
        try:
            deadline = time.monotonic() + self.lifetime
            while time.monotonic() < deadline and not self.release.is_set():
                time.sleep(0.005)
        except KeyboardInterrupt:
            self.interrupted.set()
            time.sleep(self.cleanup_seconds)
        finally:
            self.finished.set()

    def stop(self) -> None:
        """Release the worker and, when it was started, join it: it must have ended."""
        self.release.set()
        if self.thread.ident is not None:
            self.thread.join(10)
            assert not self.thread.is_alive(), "the worker outlived its release"


def _after(event: threading.Event, _frame_locals: dict[str, Any]) -> bool:
    """Hold the call until *event* (10 s at most), then let it go on: a *matching* of Pause."""
    event.wait(10)
    return False


def _register(task_id: str, tab_id: str, thread: threading.Thread) -> AgentState:
    state = AgentState(
        task_id,
        tab_id=tab_id,
        server_owned=True,
        stop_event=threading.Event(),
        task_thread=thread,
        is_task_active=True,
    )
    agent_state.register(state)
    return state


def test_sweep_does_not_reinterrupt_acknowledged_cleanup(
    clean_registry: None, tmp_path: Path,
) -> None:
    """A cooperatively stopped worker's slow cleanup runs to completion."""
    remote = _make_remote_server(tmp_path)
    daemon = remote._agent_server
    state = _register("sweep-acked", "TAB-SWEEP-ACKED", threading.Thread())
    worker = _CooperativeWorker(daemon, state, cleanup_seconds=3.0)
    state.task_thread = worker.thread
    try:
        # The guarded injection is reached only after the worker acknowledged.
        with Pause(inject_if_owned.__code__, partial(_after, worker.acked)):
            worker.thread.start()
            remote._stop_active_agent_tasks(timeout=10.0)

        assert worker.finished.is_set(), "the sweep returned before the worker's cleanup"
        assert not worker.interrupted.is_set(), (
            "BUG: the shutdown sweep injected KeyboardInterrupt into the "
            "cleanup of an already-acknowledged stop"
        )
        assert state.stop_acknowledged, "the cooperative ack must have happened"
    finally:
        assert state.stop_event is not None
        state.stop_event.set()
        if worker.thread.ident is not None:
            worker.thread.join(15)
            assert not worker.thread.is_alive()


def test_sweep_still_interrupts_a_wedged_worker(
    clean_registry: None, tmp_path: Path,
) -> None:
    """The guarded injection still stops a worker ignoring the event."""
    remote = _make_remote_server(tmp_path)
    state = _register("sweep-wedged", "TAB-SWEEP-WEDGED", threading.Thread())
    worker = _StubbornWorker(lifetime=60.0)
    state.task_thread = worker.thread
    try:
        worker.thread.start()
        t0 = time.monotonic()
        remote._stop_active_agent_tasks(timeout=10.0)
        elapsed = time.monotonic() - t0

        assert worker.finished.is_set(), "the wedged worker was not stopped by the sweep"
        assert worker.interrupted.is_set(), (
            "BUG: the guarded sweep no longer interrupts a wedged worker"
        )
        assert elapsed < 10.5, elapsed
    finally:
        worker.stop()


def test_sweep_awaits_a_merging_task_thread(
    clean_registry: None, tmp_path: Path,
) -> None:
    """A task thread inside its post-task merge is joined, not injected."""
    remote = _make_remote_server(tmp_path)
    state = _register("sweep-merge", "TAB-SWEEP-MERGE", threading.Thread())
    worker = _StubbornWorker(lifetime=3.0)  # the "merge": outlives the 1 s join
    state.task_thread = worker.thread
    with agent_state.STATE_LOCK:
        state.is_merging = True
        state.merge_thread = worker.thread
    try:
        worker.thread.start()
        remote._stop_active_agent_tasks(timeout=10.0)

        assert worker.finished.is_set(), "the sweep returned before the merge finished"
        assert not worker.interrupted.is_set(), (
            "BUG: the shutdown sweep interrupted an in-flight merge"
        )
    finally:
        worker.stop()


def test_sweep_interrupts_the_worker_behind_one_that_swallows_its_interrupt(
    clean_registry: None, tmp_path: Path,
) -> None:
    """V15-F2 (audit 2026-11-21): a worker is interrupted whatever the ones before it do.

    The sweep joined each worker against the whole deadline before it turned
    to the next.  Behind one that swallowed its interrupt, a worker that stops
    at once was interrupted only as the deadline passed: the sweep returned,
    and the process exited, with that worker's cleanup still running.  So it
    was behind one ``_cmd_run`` had registered and not started yet (the state
    it leaves while it writes the tab registry): the sweep waited for that
    start until the deadline before it turned to the workers already running.
    """
    remote = _make_remote_server(tmp_path)
    _register("sweep-unstarted", "TAB-SWEEP-UNSTARTED", threading.Thread()).is_task_active = False
    release = threading.Event()
    deaf = threading.Thread(target=_swallow_interrupts_until, args=(release,), daemon=True)
    _register("sweep-deaf", "TAB-SWEEP-DEAF", deaf)
    worker = _StubbornWorker(lifetime=60.0, cleanup_seconds=0.3)
    _register("sweep-behind", "TAB-SWEEP-BEHIND", worker.thread)
    try:
        deaf.start()
        worker.thread.start()
        remote._stop_active_agent_tasks(timeout=3.0)
        assert worker.finished.is_set(), (
            "the worker behind an unstarted and a deaf one was interrupted too late "
            "to finish its cleanup"
        )
    finally:
        release.set()
        worker.stop()
        if deaf.ident is not None:
            deaf.join(10)
            assert not deaf.is_alive()
