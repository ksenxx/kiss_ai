# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a stop that lands during task SETUP is acknowledged and labelled.

``_run_task`` wraps the whole run in an outer ``try``; a
``KeyboardInterrupt`` injected before the run reaches
``_run_task_inner``'s own ``try`` (SEA overrides, state
resolution, the ``status`` broadcast, the inner prologue up to the
``Task started`` log line) is caught by that OUTER catch.  It used to
hard-code ``"Task stopped by user"`` there without calling
``_cancel_outcome``:

* the stop was never ACKNOWLEDGED (``AgentState.stop_acknowledged``
  stayed ``False``), so the Stop watchdog (``_force_stop_thread``)
  re-injected a second ``KeyboardInterrupt`` five seconds later into
  the cancellation handling itself, aborting the ``result`` broadcast;
* ``AgentState.interrupted_by_shutdown`` was ignored, so a graceful
  daemon shutdown was reported to the user as a user stop.

Everything here is real: a ``RemoteAccessServer`` serving its local
WSS endpoint, ``run`` / ``stop`` commands sent as a client would, the
real worker thread, the real watchdog, the real shutdown routine
(``_stop_active_agent_tasks``).  The interrupt is made to land in the
prologue deterministically with a real :class:`logging.Handler` on the
runner's logger that parks the worker inside the production
``Task started`` log call; the same handler then parks the worker
inside the outer catch's own log call, holding the cancellation
handling until the watchdog has made its retry's ownership check and
returned.

Why the interrupt cannot be aimed at ``apply_sea`` itself:
``execute_python_file`` and every getter call wrap ``BaseException``
into ``SeaError``, so an interrupt landing inside user script
code never reaches the outer catch as a ``KeyboardInterrupt``.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import TestCase

from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.task_runner import _state_owns_thread
from kiss.tests.server.conftest import StopWatchdogProbe
from kiss.tests.server.parallel_agent_harness import LocalJsonClient, serve_local_daemon

_USER_STOP_LABEL = "Task stopped by user"
_SHUTDOWN_LABEL = "Task interrupted by server restart/shutdown"
_PARK_LIMIT = 60.0


class _ParkingHandler(logging.Handler):
    """Real logging handler that parks the emitting thread on two records.

    1. The prologue's ``Task started: tab_id=<tab> ...`` record: the
       worker is parked here (with no release) so the stop's
       ``KeyboardInterrupt`` lands in the prologue, i.e. in
       ``_run_task``'s outer catch.
    2. The first record the outer catch logs for the tab after that:
       the worker is parked until :attr:`release_cancel` is set, which
       holds the cancellation handling past the watchdog's retry.

    Every ``KeyboardInterrupt`` that lands while parked is recorded in
    :attr:`interrupts` and re-raised, so the test can count injections.
    Setting :attr:`abort` (the test's cleanup) makes every park raise,
    so a failed test never leaves the worker parked.
    """

    def __init__(self, tab_id: str) -> None:
        super().__init__(level=logging.DEBUG)
        self.tab_id = tab_id
        self.started = threading.Event()
        self.cancel_logged = threading.Event()
        self.release_cancel = threading.Event()
        self.abort = threading.Event()
        self.cancel_message = ""
        self.interrupts: list[str] = []
        self.messages: list[str] = []

    def handle(self, record: logging.LogRecord) -> bool:
        # No per-handler lock around emit(): the dispatch loop logs
        # "Stop requested" while the worker is parked inside emit(), and
        # the base class's lock would deadlock it.
        self.emit(record)
        return True

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if f"tab_id={self.tab_id}" not in msg:
            return
        self.messages.append(msg)
        if not self.started.is_set():
            if msg.startswith("Task started:"):
                self._park("Task started", self.started, threading.Event())
            return
        if not self.cancel_logged.is_set():
            self.cancel_message = msg
            self._park("cancellation handling", self.cancel_logged, self.release_cancel)

    def _park(
        self, where: str, arrived: threading.Event, release: threading.Event,
    ) -> None:
        arrived.set()
        deadline = time.monotonic() + _PARK_LIMIT
        try:
            while not release.wait(0.05):
                if self.abort.is_set():
                    raise RuntimeError(f"test aborted while parked in {where}")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"parked too long in {where}")
        except KeyboardInterrupt:
            self.interrupts.append(where)
            raise


class _ThreadRecorder:
    """A ``threading.setprofile`` hook installed before a probe: it records each thread it sees."""

    def __init__(self) -> None:
        self.threads: list[threading.Thread] = []

    def __call__(self, _frame: object, _event: str, _arg: object) -> None:
        sys.setprofile(None)
        self.threads.append(threading.current_thread())


class TestSetupStopIsAcknowledgedAndLabelled(TestCase):
    """One injection, correct label, for a stop landing in setup."""

    def setUp(self) -> None:
        os.environ.setdefault("KISS_WORKDIR", "/tmp")
        agent_state.agent_states.clear()
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss-setup-stop-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.addCleanup(agent_state.agent_states.clear)
        self.work_dir = self.tmp / "wd"
        self.work_dir.mkdir()
        self.endpoint_file = self.tmp / "sorcar-local.json"
        # Joins the task threads, stops the server and its loop, also
        # when the start failed.
        self.remote = self.enterContext(
            serve_local_daemon(str(self.endpoint_file), str(self.work_dir)),
        )
        self.client = LocalJsonClient(self.endpoint_file)
        self.addCleanup(self.client.close)
        self.logger = logging.getLogger("kiss.server.task_runner")
        self.addCleanup(self.logger.setLevel, self.logger.level)
        self.logger.setLevel(logging.DEBUG)

    def _install_handler(self, tab_id: str) -> _ParkingHandler:
        """Add a parking handler for *tab_id*; the cleanup unparks and removes it."""
        handler = _ParkingHandler(tab_id)
        self.addCleanup(self.logger.removeHandler, handler)
        self.addCleanup(handler.abort.set)
        self.logger.addHandler(handler)
        return handler

    def _start_parked_run(
        self, tab_id: str,
    ) -> tuple[_ParkingHandler, AgentState, threading.Thread]:
        """Send a real ``run`` and park its worker in the setup prologue."""
        handler = self._install_handler(tab_id)
        self.client.send({
            "type": "run",
            "prompt": f"setup-stop {tab_id}",
            "tabId": tab_id,
            "workDir": str(self.work_dir),
            "useWorktree": False,
            "isParallel": False,
            "autoCommit": False,
        })
        self.assertTrue(
            handler.started.wait(timeout=30), "worker never reached the prologue",
        )
        with agent_state.STATE_LOCK:
            state = agent_state.find_by_tab(tab_id)
            self.assertIsNotNone(state)
            assert state is not None
            thread = state.task_thread
            self.assertIsNotNone(thread)
            assert thread is not None
        self.assertTrue(state.is_task_active)
        return handler, state, thread

    def _assert_run_ended(
        self,
        handler: _ParkingHandler,
        state: AgentState,
        thread: threading.Thread,
        tab_id: str,
        label: str,
    ) -> None:
        thread.join(timeout=30)
        self.assertFalse(thread.is_alive(), "worker never finished")
        result = self.client.wait_for("result", tab_id)
        self.assertEqual(result["text"], label)
        self.assertFalse(result["success"])
        self.client.wait_for("status", tab_id, running=True)
        self.client.wait_for("status", tab_id, running=False)
        self.assertTrue(handler.cancel_message.startswith(label), handler.cancel_message)
        self.assertNotIn("Task setup failed", "\n".join(handler.messages))
        self.assertEqual(handler.interrupts, ["Task started"], "exactly one injection")
        self.assertFalse(state.stop_acknowledged, "flag is per run and reset")
        self.assertIsNone(state.task_thread)

    def test_user_stop_in_setup_is_acknowledged_once(self) -> None:
        tab_id = "setup-stop-user"
        handler, state, thread = self._start_parked_run(tab_id)
        # A profiler that was already installed keeps seeing new threads
        # through the probe and is put back after it.
        recorder = _ThreadRecorder()
        previous_profile = threading.getprofile()
        threading.setprofile(recorder)
        self.addCleanup(threading.setprofile, previous_profile)

        with StopWatchdogProbe(thread) as watchdog:
            self.client.send({"type": "stop", "tabId": tab_id})
            ack = self.client.wait_for("stop_ack", tab_id)
            self.assertTrue(ack["accepted"])
            # The watchdog's first injection (1 s) lands in the prologue;
            # the outer catch then logs and is parked by the handler.
            self.assertTrue(
                handler.cancel_logged.wait(timeout=15),
                "the outer catch never logged the cancellation",
            )
            self.assertEqual(handler.interrupts, ["Task started"])
            # Hold the (parked) cancellation handling until the watchdog has
            # made its retry's ownership check and returned.
            self.assertTrue(watchdog.join(30), "the watchdog never returned")
        self.assertIs(threading.getprofile(), recorder)
        self.assertIn(watchdog._thread, recorder.threads)
        sentinel = threading.Thread(target=int)
        sentinel.start()
        sentinel.join(5)
        self.assertIn(sentinel, recorder.threads)
        self.assertTrue(thread.is_alive(), "cancellation handling was aborted")
        self.assertTrue(
            state.stop_acknowledged,
            "the outer catch must acknowledge the stop before anything "
            "that can block",
        )
        with agent_state.STATE_LOCK:
            self.assertFalse(_state_owns_thread(state, thread))
        self.assertEqual(
            handler.interrupts, ["Task started"],
            "BUG: the watchdog re-injected into the cancellation handling",
        )
        handler.release_cancel.set()
        self._assert_run_ended(handler, state, thread, tab_id, _USER_STOP_LABEL)

    def test_a_stop_for_an_earlier_run_of_the_tab_stops_nothing(self) -> None:
        """A Stop names the run it was pressed for: one for a run that is over stops none.

        Held back by a dropped connection, the Stop of the task that
        ran in the tab before arrived once another task ran there, and
        stopped that one (W6-2).  The page names the run by the start
        its status announced; the answer to a Stop for another run says
        so and names the run the tab shows, which the next Stop is for.
        """
        tab_id = "setup-stop-earlier-run"
        handler, state, thread = self._start_parked_run(tab_id)
        started = self.client.wait_for("status", tab_id, running=True)["startTs"]

        self.client.send({"type": "stop", "tabId": tab_id, "runStartTs": started - 1})
        ack = self.client.wait_for("stop_ack", tab_id)
        self.assertEqual((ack["accepted"], ack.get("stale")), (False, True))
        self.assertEqual(state.run_start_ms, started)
        deadline = time.monotonic() + 30
        while len([
            event for event in list(self.client.events)
            if (event.get("type"), event.get("tabId"), event.get("startTs"))
            == ("status", tab_id, started)
        ]) < 2:  # the run's own status, then the one that answers the Stop
            self.assertLess(time.monotonic(), deadline, "no status after the refused Stop")
            time.sleep(0.05)
        assert state.stop_event is not None
        self.assertFalse(state.stop_event.is_set(), "the Stop of another run stopped this one")

        self.client.send({"type": "stop", "tabId": tab_id, "runStartTs": started})
        self.client.wait_for("stop_ack", tab_id, accepted=True)
        self.assertTrue(handler.cancel_logged.wait(timeout=15), "the run was not stopped")
        handler.release_cancel.set()
        self._assert_run_ended(handler, state, thread, tab_id, _USER_STOP_LABEL)

    def test_setup_error_is_still_reported_as_failure(self) -> None:
        """A non-interrupt setup failure keeps its diagnostic label."""
        tab_id = "setup-error"
        handler = self._install_handler(tab_id)
        self.client.send({
            "type": "run",
            "prompt": "broken SEA",
            "tabId": tab_id,
            "workDir": str(self.work_dir),
            "seaPath": str(self.tmp / "missing_agent.py"),
            "useWorktree": False,
            "isParallel": False,
            "autoCommit": False,
        })
        result = self.client.wait_for("result", tab_id)
        self.assertTrue(
            result["text"].startswith("Task failed: SeaError: "), result["text"],
        )
        self.client.wait_for("status", tab_id, running=False)
        self.assertIn("Task setup failed", "\n".join(handler.messages))
        self.assertEqual(handler.interrupts, [])

    def test_shutdown_in_setup_is_labelled_as_shutdown(self) -> None:
        tab_id = "setup-stop-shutdown"
        handler, state, thread = self._start_parked_run(tab_id)

        # The real graceful-shutdown routine: flags the state, sets the
        # stop event, injects once and joins the worker.
        shutdown = threading.Thread(
            target=self.remote._stop_active_agent_tasks,
            kwargs={"timeout": 40.0},
            daemon=True,
        )
        shutdown.start()
        # Unpark first, then join: a failed assertion below must not
        # leave the shutdown routine waiting on a parked worker.
        self.addCleanup(shutdown.join, 45)
        self.addCleanup(handler.abort.set)
        self.assertTrue(
            handler.cancel_logged.wait(timeout=15),
            "the outer catch never logged the cancellation",
        )
        self.assertTrue(state.interrupted_by_shutdown)
        self.assertTrue(state.stop_acknowledged)
        handler.release_cancel.set()
        shutdown.join(timeout=40)
        self.assertFalse(shutdown.is_alive(), "shutdown routine did not return")
        self._assert_run_ended(handler, state, thread, tab_id, _SHUTDOWN_LABEL)
