# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Intermittent "agent was killed" — root cause + safety-net fix.

User-visible symptom (intermittent, hard to reproduce in dev):

    Running an agent on a task occasionally ends with the task row
    re-written to ``"Task terminated unexpectedly (process killed)"``
    on the next ``kiss-web`` startup, even though no SIGKILL / OOM
    actually fired.  The user perceives the agent as "killed" mid-run.

Root cause traced through the codebase:

1. :meth:`ChatSorcarAgent.run` inserts the ``task_history`` row via
   :func:`_persistence._add_task` with the sentinel
   ``result = "Agent Failed Abruptly"`` BEFORE the agent's main work
   loop starts.
2. :meth:`_TaskRunnerMixin._run_task_inner`'s cleanup ``finally``
   normally overwrites that sentinel with a meaningful result via
   :func:`_save_task_result`.
3. When the daemon is shut down (SIGTERM / install restart / IP
   change in :meth:`RemoteAccessServer._watchdog`),
   :meth:`RemoteAccessServer._stop_active_agent_tasks` signals each
   worker thread to stop and joins it with a bounded *timeout*.
4. If the worker is wedged inside an LLM API call (a blocking C-level
   socket read that does not honour ``KeyboardInterrupt``), the join
   times out, the daemon worker is killed at process exit, and the
   cleanup ``finally`` never runs.  The sentinel survives in the DB.
5. On the next process startup,
   :func:`_persistence._recover_orphaned_tasks` (invoked from
   :meth:`AgentServer.__init__`) rewrites every surviving sentinel
   row to ``"Task terminated unexpectedly (process killed)"`` —
   silently, several seconds after the fact, after the user has
   already reopened the browser.

The fix is a pre-emptive persistence safety net:
:func:`_persistence._shutdown_persist_in_flight_results`, invoked from
:meth:`RemoteAccessServer._stop_active_agent_tasks` beside the joins
(on a thread of its own, so a stuck history writer cannot hold the
shutdown).  It rewrites the sentinel row to
``"Task interrupted by server restart/shutdown"`` so that even if the
worker is wedged and the daemon thread is killed at process exit, the
DB already carries the truthful, non-alarming result.

This module spins up a real worker thread that *ignores*
``KeyboardInterrupt`` and drives the shutdown through a real
:class:`RemoteAccessServer`.  The helper's scoping rules (only the
supplied ids, never a completed row, empty set is a no-op), which
depend only on ``kiss.core`` and ``kiss.agents.sorcar``, live in
``kiss.tests.agents.sorcar.test_shutdown_persists_uninterruptible_worker``
together with the row helpers imported below.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from typing import Any
from unittest import TestCase

from kiss.agents.sorcar import persistence
from kiss.server import agent_state
from kiss.tests.agents.sorcar.test_shutdown_persists_uninterruptible_worker import (
    _insert_sentinel_row,
    _row_result,
)
from kiss.tests.conftest import nproc_limit_lowered_to_one, thread_start_can_be_starved
from kiss.tests.server.conftest import make_unstarted_remote_server

_INTERRUPTED = "Task interrupted by server restart/shutdown"


def _swallow_interrupts_until(
    cleanup: threading.Event, entered: threading.Event | None = None,
) -> None:
    """Worker body: ignore ``KeyboardInterrupt`` until *cleanup*, like an
    LLM call wedged in a C-level socket read; *entered* is set once it does.

    The interrupt is raised asynchronously, at whichever bytecode the
    worker is at, so the whole wait loop (its test and its back edge)
    sits inside the ``try``: the sweep raises it once per worker.
    """
    while True:
        try:
            if entered is not None:
                entered.set()
            while not cleanup.wait(0.02):
                pass
            return
        except KeyboardInterrupt:
            pass


def _wait_for_rewrite(task_id: str) -> str:
    """Return the result of row *task_id* once it left the sentinel (10 s at most)."""
    deadline = time.monotonic() + 10
    while _row_result(task_id) == "Agent Failed Abruptly" and time.monotonic() < deadline:
        time.sleep(0.02)
    return _row_result(task_id)


def _end_on_interrupt(cleanup: threading.Event) -> None:
    """Worker body: deaf to its stop event, ended by ``KeyboardInterrupt`` (or *cleanup*)."""
    try:
        while not cleanup.wait(0.02):
            pass
    except KeyboardInterrupt:
        pass


def _starve_thread_starts_while_alive(starving: threading.Event, cleanup: threading.Event) -> None:
    """Worker body: :func:`_end_on_interrupt` in a process that can start no thread until it ends.

    The limit is the worker's for its whole life, as the thread it occupies
    is in a process at its thread limit; *starving* is set once it holds.
    """
    with nproc_limit_lowered_to_one():
        starving.set()
        _end_on_interrupt(cleanup)


@contextmanager
def _wedged_task(
    test: TestCase,
    body: Callable[[threading.Event], None] = _swallow_interrupts_until,
) -> Iterator[tuple[Any, str]]:
    """A real server and one registered task whose worker, running *body*, ignores its stop event.

    Yields the server and the id of the task's history row, still at
    the creation sentinel; checks on exit that the sweep flagged the task.
    """
    remote = make_unstarted_remote_server(test)
    chat_id = "shutdown-uninterruptible-chat-1"
    task_id = _insert_sentinel_row(chat_id)
    assert _row_result(task_id) == "Agent Failed Abruptly", (
        "precondition: row must start with the sentinel"
    )
    cleanup = threading.Event()
    state = agent_state.AgentState(
        str(task_id),
        chat_id=chat_id,
        tab_id="shutdown-uninterruptible-1",
        server_owned=True,
        stop_event=threading.Event(),
        is_task_active=True,
    )
    state.user_answer_queue = queue.Queue()
    worker = threading.Thread(target=body, args=(cleanup,), daemon=True)
    state.task_thread = worker
    agent_state.register(state)
    worker.start()
    try:
        yield remote, task_id
        assert state.interrupted_by_shutdown is True, (
            "shutdown helper must set interrupted_by_shutdown on in-flight states"
        )
    finally:
        cleanup.set()
        worker.join(timeout=2)
        agent_state.unregister(str(task_id), state)


def _hold_history_write_lock(held: threading.Event, release: threading.Event) -> None:
    """Writer body: keep the history write lock until *release* (5 s at most)."""
    with persistence._rw_lock.write_lock():
        held.set()
        release.wait(5)


class TestShutdownPersistsUninterruptibleWorker(TestCase):
    """Pre-emptive persistence must guard against truly-wedged workers."""

    def test_uninterruptible_worker_row_is_rewritten_before_timeout(
        self,
    ) -> None:
        """Without the pre-emptive save, ``_stop_active_agent_tasks``
        would return after its join timeout with the row still at the
        sentinel — so the next startup's orphan sweep rewrites it to
        "process killed" and the user perceives the agent as killed.
        With the safety net, the row carries the truthful "Task
        interrupted by server restart/shutdown" by the time the helper
        returns, regardless of whether the worker ever unwinds.
        """
        entered = threading.Event()
        body = partial(_swallow_interrupts_until, entered=entered)
        with _wedged_task(self, body) as (remote, task_id):
            assert entered.wait(5), "the worker never reached its guarded wait"
            start = time.monotonic()
            remote._stop_active_agent_tasks(timeout=0.5)
            elapsed = time.monotonic() - start

            assert elapsed < 3.0, (
                f"helper hung past its timeout: {elapsed:.2f}s"
            )

            # The rewrite runs on a thread of its own, started before the
            # sweep's joins; the wedged worker can use up the whole
            # deadline, so the row is read once that thread is done.
            result = _wait_for_rewrite(task_id)
            assert result == _INTERRUPTED, (
                "regression: pre-emptive shutdown persistence did not "
                "rewrite the sentinel; the next startup's orphan sweep "
                "would rewrite it to 'process killed' and the user "
                f"would perceive the agent as killed; got {result!r}"
            )

            # The sweep keeps the worker it could not stop on record for
            # ``start()``, which force-exits on the main thread only,
            # where the process is the daemon's.  Called on any other
            # thread (the main one here is pytest's) it returns.
            assert [thread.is_alive() for _, thread in remote._stuck_workers] == [True]
            caller = threading.Thread(target=remote._force_exit_if_worker_stuck)
            caller.start()
            caller.join(5)
            assert not caller.is_alive()

    def test_stuck_history_writer_does_not_hold_the_shutdown(self) -> None:
        """Another history writer keeps the write lock: the sweep still
        returns within its timeout, and the rewrite, which goes on
        waiting for the lock, lands once that writer is done."""
        held, release = threading.Event(), threading.Event()
        writer = threading.Thread(
            target=_hold_history_write_lock, args=(held, release), daemon=True,
        )
        with _wedged_task(self) as (remote, task_id):
            writer.start()
            try:
                assert held.wait(5)
                start = time.monotonic()
                remote._stop_active_agent_tasks(timeout=0.5)
                elapsed = time.monotonic() - start
            finally:
                release.set()
                writer.join(10)
            assert elapsed < 3.0, f"sweep waited for the history writer: {elapsed:.2f}s"
            assert _wait_for_rewrite(task_id) == _INTERRUPTED

    def test_a_sweep_that_cannot_start_its_persist_thread_still_stops_and_persists(self) -> None:
        """V15-F3 (audit 2026-11-21): thread exhaustion costs the sweep its helper thread only.

        The failed start of the persistence thread raised out of the sweep with
        every task already flagged as swept: no worker was interrupted or
        joined, no row rewritten, and the sweep ``start()`` makes afterwards
        skipped the flagged tasks.  The workers are now stopped all the same,
        and the rewrite gets its thread once a worker that ended has given
        one back.
        """
        if not thread_start_can_be_starved():
            self.skipTest("RLIMIT_NPROC cannot starve Thread.start on this host")
        starving = threading.Event()
        body = partial(_starve_thread_starts_while_alive, starving)
        with _wedged_task(self, body) as (remote, task_id):
            assert starving.wait(5), "the worker never lowered the thread limit"
            worker = agent_state.agent_states[str(task_id)].task_thread
            assert worker is not None
            remote._stop_active_agent_tasks(timeout=5.0)
            assert not worker.is_alive(), "the worker was never interrupted"
            assert _row_result(task_id) == _INTERRUPTED

    def test_a_sweep_that_can_start_no_thread_does_not_wait_for_a_stuck_history_writer(
        self,
    ) -> None:
        """V15-F3 review: the sweep never makes the rewrite itself.

        Where its persistence thread could not start, the sweep made the
        rewrite inline once it had joined the workers, and waited there for
        the history write lock, which nothing bounds: behind a stuck writer
        the shutdown hung.  A sweep that gets no thread at all leaves the
        rewrite out, and the workers are stopped all the same.
        """
        if not thread_start_can_be_starved():
            self.skipTest("RLIMIT_NPROC cannot starve Thread.start on this host")
        held, release = threading.Event(), threading.Event()
        writer = threading.Thread(
            target=_hold_history_write_lock, args=(held, release), daemon=True,
        )
        with _wedged_task(self, _end_on_interrupt) as (remote, task_id):
            worker = agent_state.agent_states[str(task_id)].task_thread
            assert worker is not None
            writer.start()
            try:
                assert held.wait(5)
                start = time.monotonic()
                with nproc_limit_lowered_to_one():
                    remote._stop_active_agent_tasks(timeout=0.3)
                elapsed = time.monotonic() - start
            finally:
                release.set()
                writer.join(10)
            assert elapsed < 3.0, f"sweep waited for the history writer: {elapsed:.2f}s"
            worker.join(10)
            assert not worker.is_alive(), "the worker was never interrupted"
