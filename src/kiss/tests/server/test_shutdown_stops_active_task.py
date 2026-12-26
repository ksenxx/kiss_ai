# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Reproduction + fix: shutdown must not silently kill an in-flight task.

Production failure (task 2968 in the bundled ``history.db``): a task was
running in its worker thread (step 9 of 100) when ``kiss-web`` received
a routine restart ``SIGTERM``.  The signal handler raised
``KeyboardInterrupt`` in the *main* thread, ``asyncio.run`` unwound, and
:meth:`RemoteAccessServer.start` returned — terminating the process.

The agent ran in a **daemon worker thread**, which the interpreter kills
abruptly on process exit.  That thread therefore never ran the cleanup
``finally`` in :meth:`AgentServer._run_task` that persists a real
``task_history.result`` and broadcasts the outcome.  The row was left at
the ``"Agent Failed Abruptly"`` sentinel and the next startup's orphan
sweep rewrote it to ``"Task terminated unexpectedly (process killed)"`` —
a *silent* failure: the user saw the task simply stop with no error.

The log proof::

    Signal SIGTERM received: pid=35487 active_tasks=[df7d8ef8...(task=None)]
    Server shutting down: pid=35487 (KeyboardInterrupt)
    Server stopped: pid=35487
    Orphaned task recovered: id=2968 ... last_events=[seq=44 ...]

The fix adds :meth:`RemoteAccessServer._stop_active_agent_tasks`, invoked
from ``start()``'s shutdown ``finally``.  It mirrors the user-facing
"stop" button — set the cooperative stop event, then inject a
``KeyboardInterrupt`` into the worker thread — but **joins** each worker
so its cleanup ``finally`` runs to completion before the process exits.

This test stands up a real worker thread running :meth:`_run_task` with a
stub agent that blocks in an uninterruptible-style ``sleep`` loop (it does
NOT poll the stop event, mimicking an agent wedged in an LLM API call),
then verifies that ``_stop_active_agent_tasks`` (a) joins the worker and
(b) leaves a meaningful result — never the sentinel.
"""

from __future__ import annotations

import gc
import queue
import signal
import threading
import time
import weakref
from typing import Any
from unittest import TestCase

from kiss.agents.sorcar import persistence as _persistence
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.tests.server.conftest import make_unstarted_remote_server


def _unregister(state: AgentState) -> None:
    """Take *state* out of the registry, under the id it has by then."""
    agent_state.unregister(state.task_id, state)


def _end_run(released: threading.Event, state: AgentState, worker: threading.Thread) -> None:
    """End the stub run of *state* on *worker*, and its cleanup, before the test is done."""
    released.set()
    stop_event = state.stop_event  # a run that ended has dropped it
    if stop_event is not None:
        stop_event.set()
    worker.join(timeout=30)
    assert not worker.is_alive(), "the task worker outlived its test"


def _hold_registry(holds: threading.Event, release: threading.Event) -> None:
    """Worker body: hold ``STATE_LOCK`` until *release* (30 s at most)."""
    with agent_state.STATE_LOCK:
        holds.set()
        release.wait(timeout=30)


def _signal_inside_ws_lock(remote: Any, returned: threading.Event) -> None:
    """Run the SIGTERM handler as the loop thread would, inside a ``_ws_lock`` section."""
    with remote._printer._ws_lock:
        try:
            remote._handle_shutdown_signal(int(signal.SIGTERM))
        except KeyboardInterrupt:
            pass  # No loop is running: the documented fallback.
        returned.set()


def _run_until_stopped(daemon: Any, tab_id: str, admitted: queue.Queue[AgentState]) -> None:
    """Admit a run of *tab_id* on this thread, as ``_run_task`` does, and wait for its stop."""
    with daemon._state_lock:
        state = daemon._resolve_run_state_locked({"tabId": tab_id}, "")
    admitted.put(state)
    assert state.stop_event is not None
    state.stop_event.wait(30)


class TestShutdownStopsActiveTask(TestCase):
    """The shutdown path must stop in-flight workers, not abandon them."""

    def test_shutdown_stops_blocked_worker_without_sentinel(self) -> None:
        """An agent blocked in a non-cooperative ``sleep`` (standing in for
        a wedged LLM call) must be stopped and joined by
        ``_stop_active_agent_tasks``, leaving a meaningful result rather
        than the ``"Agent Failed Abruptly"`` sentinel.
        """
        tab_id = "shutdown-active-1"
        remote = make_unstarted_remote_server(self)
        daemon = remote._agent_server
        agent = ChatSorcarAgent("Sorcar")
        state = AgentState(
            f"pre-{tab_id}",
            agent=agent,
            tab_id=tab_id,
            server_owned=True,
            stop_event=threading.Event(),
        )
        state.user_answer_queue = queue.Queue()
        agent_state.register(state)
        self.addCleanup(_unregister, state)

        captured: dict[str, str] = {}
        entered = threading.Event()
        released = threading.Event()  # by the test's cleanup only

        def fake_run(**kwargs: Any) -> None:
            agent.total_tokens_used = 123
            agent.budget_used = 0.01
            agent.step_count = 9
            agent._chat_id = agent._chat_id or "shutdown-chat-id"
            task_id, _ = _persistence._add_task(
                kwargs.get("prompt_template", ""),
                chat_id=agent._chat_id,
                extra={
                    "model": kwargs.get("model_name", ""),
                    "work_dir": kwargs.get("work_dir", ""),
                    "version": "test",
                    "is_parallel": False,
                    "is_worktree": False,
                },
            )
            agent._last_task_id = task_id
            captured["id"] = task_id
            entered.set()
            # Deaf to the stop event, as a wedged LLM call is; the sleep
            # lets the sweep's KeyboardInterrupt land.
            deadline = time.monotonic() + 30.0
            while not released.is_set() and time.monotonic() < deadline:
                time.sleep(0.05)

        agent.run = fake_run  # type: ignore[assignment]

        worker = threading.Thread(
            target=daemon._run_task,
            args=({
                "type": "run",
                "prompt": "shutdown-while-running",
                "tabId": tab_id,
                "workDir": "/tmp",
                "isParallel": False,
                "useWorktree": False,
                "autoCommit": False,
            },),
            daemon=True,
        )
        state.task_thread = worker
        worker.start()
        self.addCleanup(_end_run, released, state, worker)

        assert entered.wait(timeout=10), "worker never entered agent.run"
        for _ in range(100):
            if state.is_task_active:
                break
            time.sleep(0.02)
        assert state.is_task_active, (
            "is_task_active was never set on the state"
        )

        remote._stop_active_agent_tasks(timeout=12.0)

        worker.join(timeout=5)
        assert not worker.is_alive(), (
            "regression: shutdown left the agent worker thread running — "
            "the in-flight task would be killed abruptly on process exit"
        )

        task_id = captured["id"]
        _persistence._flush_chat_events()
        db = _persistence._get_db()
        row = db.execute(
            "SELECT result FROM task_history WHERE id = ?",
            (task_id,),
        ).fetchone()
        assert row is not None
        assert row["result"] != "Agent Failed Abruptly", (
            "regression: shutdown left the task at the sentinel result; "
            f"got {row['result']!r}"
        )
        assert row["result"] == "Task interrupted by server restart/shutdown", (
            "shutdown should persist the restart/shutdown-specific result, "
            "not the user-stop label; "
            f"got {row['result']!r}"
        )

    def test_signal_handler_does_not_block_on_the_registry_lock(self) -> None:
        """The SIGTERM handler must return while a worker holds ``STATE_LOCK``.

        Lock inversion: the handler runs on the event-loop thread, which
        can be inside a ``WebPrinter._ws_lock`` section when the signal
        lands; a task worker that holds ``agent_state.STATE_LOCK`` while
        broadcasting a status (``AgentServer._broadcast_replay_status``)
        blocks on that same ``_ws_lock``.  A handler that then takes
        ``STATE_LOCK`` (the registry snapshot) waits for the worker, the
        worker waits for the handler's thread, and the daemon never
        shuts down.  The handler must not block on the registry lock.
        """
        remote = make_unstarted_remote_server(self)
        holds, release, returned = threading.Event(), threading.Event(), threading.Event()
        holder = threading.Thread(target=_hold_registry, args=(holds, release), daemon=True)
        handler = threading.Thread(
            target=_signal_inside_ws_lock, args=(remote, returned), daemon=True,
        )
        # The worker holds the registry for as long as the handler is
        # given (a broadcasting worker would wait for the handler's
        # ``_ws_lock``); a handler that waits for the registry returns
        # only once the worker lets go of it, after the deadline, so
        # neither thread is left holding a lock.
        holder.start()
        try:
            assert holds.wait(timeout=10)
            handler.start()
            in_time = returned.wait(timeout=5)
        finally:
            release.set()
            holder.join(timeout=10)
        handler.join(timeout=10)
        assert not holder.is_alive() and not handler.is_alive()
        assert in_time, (
            "regression: the signal handler, inside a _ws_lock section, "
            "blocked on STATE_LOCK held by a worker"
        )
        assert remote._shutdown_initiated

    def test_workers_are_signalled_before_the_shutdown_persistence(self) -> None:
        """The sweep sets the stop events before its pre-emptive persistence.

        That persistence takes the history write lock and a ``BEGIN
        IMMEDIATE`` transaction, so behind another writer it waits out
        the in-process lock and SQLite's 30 s busy timeout; a cooperative
        worker must already be stopping during that wait, not running on
        unsignalled until the write goes through.
        """
        remote = make_unstarted_remote_server(self)
        stop_event = threading.Event()
        state = AgentState(
            "signalled-before-persist",
            agent=ChatSorcarAgent("Sorcar"),
            tab_id="tab-signalled-before-persist",
            server_owned=True,
            stop_event=stop_event,
        )
        worker = threading.Thread(target=stop_event.wait, args=(30,), daemon=True)
        state.task_thread = worker
        agent_state.register(state)
        self.addCleanup(agent_state.agent_states.clear)
        worker.start()
        sweep = threading.Thread(
            target=remote._stop_active_agent_tasks, kwargs={"timeout": 2.0}, daemon=True,
        )
        with _persistence._rw_lock.write_lock():  # another history-DB writer
            sweep.start()
            assert stop_event.wait(timeout=5), (
                "regression: the shutdown sweep waited for the history DB "
                "before signalling the in-flight worker to stop"
            )
        sweep.join(timeout=30)
        worker.join(timeout=5)
        assert not sweep.is_alive() and not worker.is_alive()

    def test_a_stopping_server_leaves_the_runs_of_another_server(self) -> None:
        """The sweep stops the runs its own server admitted, not those of another one.

        The servers of one process share the registry of the runs.  One
        that stopped (an embedder's ``stop_async``) flagged and
        interrupted the runs another had admitted and still served, the
        sub-agents of those runs included.
        """
        stopping, serving = make_unstarted_remote_server(self), make_unstarted_remote_server(self)
        self.addCleanup(agent_state.agent_states.clear)
        admitted: queue.Queue[AgentState] = queue.Queue()
        runs = []
        for remote, tab_id in ((stopping, "tab-stopping"), (serving, "tab-serving")):
            worker = threading.Thread(
                target=_run_until_stopped,
                args=(remote._agent_server, tab_id, admitted),
                daemon=True,
            )
            worker.start()
            runs.append((admitted.get(timeout=10), worker))
        (ours, our_worker), (theirs, their_worker) = runs
        # A sub-agent of the other server's run, as its printer registers
        # it: the run of no command, known by its parent.
        child_stop = threading.Event()
        child = AgentState("child-of-serving", parent_task_id=theirs.task_id, stop_event=child_stop)
        child_worker = threading.Thread(target=child_stop.wait, args=(30,), daemon=True)
        child.task_thread = child_worker
        agent_state.register(child)
        child_worker.start()

        stopping._stop_active_agent_tasks(timeout=5.0)
        our_worker.join(timeout=5)
        self.assertFalse(our_worker.is_alive())
        self.assertTrue(ours.interrupted_by_shutdown)
        for state in (theirs, child):
            assert state.stop_event is not None
            self.assertFalse(
                state.interrupted_by_shutdown or state.stop_event.is_set(),
                state.task_id,
            )
        self.assertFalse(serving._agent_server._shutdown_stopping)

        serving._stop_active_agent_tasks(timeout=5.0)
        their_worker.join(timeout=5)
        child_worker.join(timeout=5)
        self.assertFalse(their_worker.is_alive() or child_worker.is_alive())

    def test_a_finished_run_does_not_keep_its_server(self) -> None:
        """A tab's state, which outlives its run, does not keep the server that admitted the run.

        The registry of the runs is the process's.  A state named the
        admitting server itself, so a server that an embedder had
        stopped stayed in memory, its printer and its remote server
        with it, for as long as one of its tabs stayed open.
        """
        remote = make_unstarted_remote_server(self)
        self.addCleanup(agent_state.agent_states.clear)
        admitted: queue.Queue[AgentState] = queue.Queue()
        worker = threading.Thread(
            target=_run_until_stopped, args=(remote._agent_server, "tab-finished", admitted),
        )
        worker.start()
        state = admitted.get(timeout=10)
        assert state.stop_event is not None
        state.stop_event.set()  # the run ends; its tab stays open
        worker.join(timeout=10)
        server = weakref.ref(remote)
        del remote
        gc.collect()
        self.assertIs(agent_state.agent_states.get(state.task_id), state)
        self.assertIsNone(server(), "the state of a finished run kept its server")

    def test_stop_active_agent_tasks_is_noop_without_active_tasks(self) -> None:
        """With no active worker the shutdown helper must be a safe no-op."""
        with agent_state.STATE_LOCK:
            for st in agent_state.agent_states.values():
                thread = st.task_thread
                if thread is not None and thread.is_alive():
                    self.skipTest("another test left an active worker running")
        remote = make_unstarted_remote_server(self)
        remote._stop_active_agent_tasks(timeout=1.0)
