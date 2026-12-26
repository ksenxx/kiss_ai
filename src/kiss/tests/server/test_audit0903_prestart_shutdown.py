# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-09-03 (server, fix round): shutdown/stop racing ``thread.start()``.

``_cmd_run`` registers the run's :class:`AgentState` (worker thread
installed, not started) under ``STATE_LOCK``, releases the lock,
publishes the tab in the shared registry (a disk write), broadcasts
``clear``, and only then calls ``thread.start()``.  Two callers race
that window:

* ``RemoteAccessServer._stop_active_agent_tasks`` (SIGTERM graceful
  shutdown, ``stop_async``) selects the state via ``busy()`` — which
  deliberately counts a created-but-unstarted worker as live — and
  used to call ``thread.join()`` unconditionally, which raises
  ``RuntimeError: cannot join thread before it is started``.  Worse,
  the in-flight ``_cmd_run`` then reached ``thread.start()`` AFTER the
  shutdown sweep, so the run's untrusted setup executed with no
  watchdog and its history row was abandoned (review Finding 1).
* ``_signal_stop`` accepts the stop and arms a start-waiting watchdog,
  but the watchdog gives up after 30 s; a ``_cmd_run`` stalled longer
  than that in the registry write then started the run with nothing
  left to enforce the accepted stop (review Finding 2).

The fix is a start/cancel handshake owned by ``_cmd_run``: immediately
before ``thread.start()`` it atomically (under ``STATE_LOCK``, the
same lock the sweep and ``_signal_stop`` flag under) observes the
stop/shutdown state and routes a pre-cancelled run straight through
terminal cancellation — the worker thread is never started and the
run's untrusted setup never executes.

Everything here is real: a ``RemoteAccessServer`` serving its local
endpoint, TWO independent client connections, real ``run`` /
``stop`` commands, the real shutdown sweep.  The pre-start window is
held open deterministically by parking the production registry
publication (:class:`TabRegistry` subclass whose ``update_tab`` parks
then delegates) — the disk write that keeps the window open in
production.  The SEA's getter writes a marker file on entry,
so "user setup never executed" is directly observable.  No LLM is ever
invoked: a run that does slip through blocks in the getter and raises
when the test releases it.

Branch-coverage notes:

* ``wait_for_thread_start``'s deadline give-up remains unreachable
  without stalling ``thread.start()`` for the full deadline; with the
  handshake in place the give-up is harmless (the accepted stop is
  honored by ``_cmd_run`` itself) and the arm stays uncovered by
  design (``pragma: no cover`` at the call sites).
* The handshake's normal arm (no stop pending → ``thread.start()``)
  is exercised by every other run test in this suite.

A third reader of that window is the stop watchdog itself.  CPython
publishes a starting thread's ``ident`` before its started flag
(``Thread._bootstrap_inner``), so a watchdog that read ``ident``
outside ``STATE_LOCK`` could take a worker for started while
``join()`` still raised ``RuntimeError``: the watchdog died and the
accepted stop was never enforced.  ``_cmd_run`` starts the worker
under ``STATE_LOCK``, so read under that lock the worker is either
unstarted or fully started.  The last test holds the window open with
a real thread whose bootstrap dwells between the two steps.
"""

from __future__ import annotations

import os
import threading
import time
from functools import partial
from pathlib import Path
from typing import Any

from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.tab_registry import TabRegistry
from kiss.server.task_runner import (
    _state_owns_thread,
    _TaskRunnerMixin,
    wait_for_thread_start,
)
from kiss.tests.server.parallel_agent_harness import (
    LocalDaemonTestCase,
    LocalJsonClient,
    blocking_sea_script,
)
from kiss.tests.server.pause import Pause, noted_on

_STOP_LABEL = "Task stopped by user"
_SHUTDOWN_LABEL = "Task interrupted by server restart/shutdown"


class _ParkingTabRegistry(TabRegistry):
    """Real registry that parks the FIRST ``update_tab`` of one tab.

    ``_cmd_run`` publishes the tab in the registry between registering
    the run's state (unstarted worker installed) and
    ``thread.start()`` — parking here holds the production pre-start
    window open without rebuilding any state by hand.
    """

    def __init__(self, path: Path, park_tab: str) -> None:
        super().__init__(path)
        self.park_tab = park_tab
        self.parked = threading.Event()
        self.unpark = threading.Event()

    def update_tab(
        self, tab_id: str, **kwargs: Any,
    ) -> tuple[bool, list[tuple[str, int]], int]:
        """Park the designated tab's first update, then delegate."""
        if tab_id == self.park_tab and not self.parked.is_set():
            self.parked.set()
            if not self.unpark.wait(timeout=60):
                raise TimeoutError("parked too long in update_tab")
        return super().update_tab(tab_id, **kwargs)


class _RaisingTabRegistry(TabRegistry):
    """Real registry whose ``update_tab`` fails for one tab.

    A registry disk write can genuinely fail (unwritable KISS dir);
    ``_cmd_run`` must then disown the registered-but-unstarted worker
    so the tab is not bricked by a phantom ``task_thread``.
    """

    def __init__(self, path: Path, fail_tab: str) -> None:
        super().__init__(path)
        self.fail_tab = fail_tab

    def update_tab(
        self, tab_id: str, **kwargs: Any,
    ) -> tuple[bool, list[tuple[str, int]], int]:
        """Raise for the designated tab, else delegate."""
        if tab_id == self.fail_tab:
            raise RuntimeError("registry write failed")
        return super().update_tab(tab_id, **kwargs)


class TestPrestartShutdownAndStopHandshake(LocalDaemonTestCase):
    """A run must never start after a shutdown sweep or an accepted stop."""

    home_prefix = "kiss-audit0903-prestart-"

    def setUp(self) -> None:
        os.environ.setdefault("KISS_WORKDIR", "/tmp")
        agent_state.agent_states.clear()
        super().setUp()
        self.tmp = Path(self.tmpdir)
        self.work_dir = self.tmp / "wd"
        self.work_dir.mkdir()
        self.script = self.tmp / "agent.py"
        self.script.write_text(blocking_sea_script(), encoding="utf-8")
        self.registry: _ParkingTabRegistry | None = None
        # The daemon's cleanups (task join, shutdown, loop stop and close)
        # are registered as each resource is acquired; the gates are
        # released first, before the task threads are joined.
        self.start_daemon()
        self.addCleanup(self._release_gates)
        self.client1 = LocalJsonClient(self.endpoint_file)
        self.addCleanup(self.client1.close)
        self.client2 = LocalJsonClient(self.endpoint_file)
        self.addCleanup(self.client2.close)

    def _release_gates(self) -> None:
        (self.tmp / "release").write_text("1", encoding="utf-8")
        if self.registry is not None:
            self.registry.unpark.set()

    def _park_registry(self, tab_id: str) -> _ParkingTabRegistry:
        """Swap in a registry that parks *tab_id*'s run publication."""
        registry = _ParkingTabRegistry(self.tmp / "tabs.json", tab_id)
        self.registry = registry
        self.server._agent_server.tab_registry = registry
        return registry

    def _send_run(self, tab_id: str, run_token: str) -> None:
        self.client1.send({
            "type": "run",
            "prompt": f"prestart {tab_id}",
            "tabId": tab_id,
            "taskId": run_token,
            "workDir": str(self.work_dir),
            "useWorktree": False,
            "isParallel": False,
            "autoCommit": False,
            "seaPath": str(self.script),
        })

    def test_shutdown_sweep_prestart_run_never_starts(self) -> None:
        """Finding 1: the sweep must neither crash nor let the run start."""
        tab_id = "prestart-shutdown-tab"
        registry = self._park_registry(tab_id)
        self._send_run(tab_id, "tok-shutdown")
        self.assertTrue(
            registry.parked.wait(timeout=30),
            "the run never reached the registry publication window",
        )

        sweep_error: list[BaseException] = []

        def _sweep() -> None:
            try:
                self.server._stop_active_agent_tasks()
            except BaseException as exc:  # noqa: BLE001 — recorded for assertion
                sweep_error.append(exc)

        sweeper = threading.Thread(target=_sweep, daemon=True)
        sweeper.start()

        # The sweep must have flagged the pre-start state before the
        # window is released, so the handshake decides against start.
        deadline = time.monotonic() + 30
        state = None
        while time.monotonic() < deadline:
            with agent_state.STATE_LOCK:
                state = agent_state.find_by_tab(tab_id)
                if state is not None and state.interrupted_by_shutdown:
                    break
            time.sleep(0.02)
        self.assertIsNotNone(state, "the run's state was never registered")
        assert state is not None
        self.assertTrue(
            state.interrupted_by_shutdown,
            "the shutdown sweep never flagged the pre-start run",
        )

        registry.unpark.set()
        sweeper.join(timeout=30)
        self.assertFalse(sweeper.is_alive(), "shutdown sweep never returned")
        self.assertEqual(
            sweep_error,
            [],
            "BUG: the shutdown sweep crashed on the not-yet-started "
            f"worker thread: {sweep_error!r}",
        )

        # BOTH clients see the terminal cancellation of the swept run.
        for client in (self.client1, self.client2):
            result = client.wait_for("result", tab_id)
            self.assertEqual(result["text"], _SHUTDOWN_LABEL)
            self.assertFalse(result["success"])
            client.wait_for("status", tab_id, running=False)

        # The run's untrusted setup never executed: no watchdog-free
        # start slipped through after the sweep.
        self.assertFalse(
            (self.tmp / "entered").exists(),
            "BUG: the run started AFTER the shutdown sweep and executed "
            "its untrusted setup with no watchdog",
        )
        self.assertFalse(state.thread_alive())

    def test_registry_failure_disowns_the_unstarted_worker(self) -> None:
        """A pre-start crash still releases the tab's phantom thread.

        The handshake sits inside ``_cmd_run``'s existing try; a
        registry failure before it must keep unwinding through the
        disown cleanup (``task_thread``/``stop_event`` cleared) so the
        tab accepts the next run instead of queueing behind a thread
        that will never start.
        """
        tab_id = "prestart-raise-tab"
        server = self.server._agent_server
        server.tab_registry = _RaisingTabRegistry(
            self.tmp / "tabs-raise.json", tab_id,
        )
        with self.assertRaises(RuntimeError):
            server._cmd_run({
                "type": "run",
                "prompt": "raising registry",
                "tabId": tab_id,
                "workDir": str(self.work_dir),
                "useWorktree": False,
                "isParallel": False,
                "autoCommit": False,
                "seaPath": str(self.script),
            })
        with agent_state.STATE_LOCK:
            state = agent_state.find_by_tab(tab_id)
        self.assertIsNotNone(state)
        assert state is not None
        self.assertIsNone(state.task_thread)
        self.assertIsNone(state.stop_event)
        self.assertFalse((self.tmp / "entered").exists())

    def test_accepted_prestart_stop_is_honored_without_starting(self) -> None:
        """Finding 2: an accepted stop is honored by the handshake itself."""
        tab_id = "prestart-stop-tab"
        run_token = "tok-stop"
        registry = self._park_registry(tab_id)
        self._send_run(tab_id, run_token)
        self.assertTrue(
            registry.parked.wait(timeout=30),
            "the run never reached the registry publication window",
        )

        # The stop arrives on the SECOND connection (the launcher's
        # handler is busy inside the parked run command) — exactly how
        # daemon_client's abort-cascade stop reaches the daemon.
        self.client2.send({
            "type": "stop", "tabId": tab_id, "taskId": run_token,
        })
        ack = self.client2.wait_for("stop_ack", tab_id)
        self.assertTrue(ack["accepted"], "pre-start stop was not accepted")

        registry.unpark.set()
        result = self.client1.wait_for("result", tab_id)
        self.assertEqual(result["text"], _STOP_LABEL)
        self.assertFalse(result["success"])
        self.client1.wait_for("status", tab_id, running=False)

        # The accepted stop was honored by _cmd_run's handshake: the
        # worker never started, so the untrusted getter never ran —
        # this holds even when the stop watchdog's start-wait gave up.
        self.assertFalse(
            (self.tmp / "entered").exists(),
            "BUG: the accepted stop was only enforced by the watchdog's "
            "injection INSIDE the untrusted setup; the run must never "
            "have started",
        )


class _SlowStartThread(threading.Thread):
    """Real thread that parks between publishing its ident and its started flag."""

    def __init__(self) -> None:
        super().__init__(target=time.sleep, args=(0,), daemon=True)
        self.parked = threading.Event()
        self.go = threading.Event()

    def _set_native_id(self) -> None:
        """Park in the step ``_bootstrap_inner`` runs between the two until *go*."""
        self.parked.set()
        self.go.wait(timeout=30)
        super()._set_native_id()  # type: ignore[misc]


def _start_under_state_lock(thread: threading.Thread) -> None:
    """Start *thread* as ``_cmd_run``'s handshake does: under ``STATE_LOCK``."""
    with agent_state.STATE_LOCK:
        thread.start()


def _run_watchdog(
    worker: threading.Thread, state: AgentState, errors: list[BaseException],
) -> None:
    try:
        _TaskRunnerMixin._force_stop_thread(worker, partial(_state_owns_thread, state, worker))
    except BaseException as exc:  # noqa: BLE001 — recorded for assertion
        errors.append(exc)


def test_stop_watchdog_waits_out_a_worker_that_is_still_starting() -> None:
    """The watchdog joins a starting worker only once ``start()`` has returned."""
    worker = _SlowStartThread()
    state = AgentState(
        "slow-start-task",
        tab_id="slow-start-tab",
        server_owned=True,
        stop_event=threading.Event(),
        task_thread=worker,
    )
    agent_state.register(state)
    starter = threading.Thread(target=_start_under_state_lock, args=(worker,), daemon=True)
    errors: list[BaseException] = []
    watchdog = threading.Thread(target=_run_watchdog, args=(worker, state, errors), daemon=True)
    entered = threading.Event()
    try:
        starter.start()
        assert worker.parked.wait(timeout=30), "the worker never reached its bootstrap"
        # Inside the window: the ident is published, ``start()`` has not returned.
        assert worker.ident is not None
        assert starter.is_alive()
        with Pause(wait_for_thread_start.__code__, partial(noted_on, watchdog, entered)):
            watchdog.start()
            assert entered.wait(timeout=30), "the watchdog never entered its start check"
        worker.go.set()
        watchdog.join(timeout=30)
        assert not watchdog.is_alive(), "the watchdog never returned"
        # Raised "cannot join thread before it is started" before the fix.
        assert errors == []
        worker.join(timeout=30)
        assert not worker.is_alive()
    finally:
        worker.go.set()
        starter.join(timeout=30)
        if watchdog.ident is not None:
            watchdog.join(timeout=30)
        agent_state.unregister(state.task_id)
    assert not starter.is_alive()
