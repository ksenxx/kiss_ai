# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""C-RC2: ``_run_task``'s try/finally must cover the ENTIRE body.

Before the fix, the SEA override, ``_resolve_run_state``,
the registry re-pin, and the ``clear`` re-announcement all executed
BEFORE the ``try:`` in ``_run_task``.  ``_signal_stop``'s watchdog
injects a ``KeyboardInterrupt`` into the worker thread after a 1s
join, so a KI landing in that pre-try window unwound the worker
without broadcasting ``running=False`` and without clearing
``state.task_thread``.  ``_cmd_run`` gates on ``task_thread is not
None`` (S3-05 prompt queueing), so the tab was bricked — every later
submit was queued as steering for a task that no longer existed —
until a daemon restart.

The test makes the race deterministic with a hold:
``_registry_update_tab`` — a step that ran pre-try before the fix —
is instrumented (:class:`Pause`, nothing is replaced) so the worker is
held as it enters it until the test has injected the
KeyboardInterrupt via ``PyThreadState_SetAsyncExc`` (what the stop
watchdog does); it is raised there as the hold ends.

The worker's first step, the lookup of its admitted state, takes the
state lock and so can wait as long as other commands hold it: an
interrupt raised there has to end the run the same way.  The second
test holds the lock, waits for the worker to queue on it and injects.

No mocks: a real ``AgentServer``, a real SEA file, a real
worker thread, real KI injection, and a real follow-up run whose
model is a local stand-in that calls ``finish`` at once.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import threading
import time
import unittest
from functools import partial
from pathlib import Path
from typing import Any

from kiss.core.tool_interrupt import inject_async_exception
from kiss.server import agent_state
from kiss.tests.server.conftest import (
    clear_agent_states,
    join_run_workers,
    make_capturing_server,
)
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    StandInModelServer,
    finish_response,
)
from kiss.tests.server.pause import Pause


def _finish_at_once(_request: dict[str, Any]) -> dict[str, Any]:
    """Answer every stand-in model request with a ``finish`` call."""
    return finish_response("ok")


def _off_thread(thread: threading.Thread, _frame_locals: dict[str, Any]) -> bool:
    """Match any thread but *thread*: a *matching* of :class:`Pause`, bound with ``partial``."""
    return threading.current_thread() is not thread


def _is_running(thread: threading.Thread, function: str) -> bool:
    """Return whether *function* is on the stack of *thread*."""
    frame = sys._current_frames().get(thread.ident or 0)
    while frame is not None and frame.f_code.co_name != function:
        frame = frame.f_back
    return frame is not None


class _StallOnEntry:
    """A profile hook that parks the first thread entering *function* until released."""

    def __init__(self, function: str) -> None:
        self.function = function
        self.arrived = threading.Event()
        self.release = threading.Event()

    def profile(self, frame: Any, event: str, arg: object) -> None:
        """Park on the ``call`` of :attr:`function`, then stop profiling this thread."""
        if event == "call" and frame.f_code.co_name == self.function:
            sys.setprofile(None)
            self.arrived.set()
            self.release.wait(timeout=30)


class TestRunTaskGuardCoversWholeBody(unittest.TestCase):
    """A KI during run setup must still clear task_thread + broadcast."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-rr-c-rc2-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.server, self.events = make_capturing_server()
        self.standin = StandInModelServer(_finish_at_once)
        self.addCleanup(self.standin.stop)
        self.addCleanup(clear_agent_states)
        # Runs before the cleanups above: no worker outlives the test.
        self.addCleanup(join_run_workers, set(threading.enumerate()))

    def _events_of_type(self, etype: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e.get("type") == etype]

    def test_ki_during_setup_unbricks_tab(self) -> None:
        """KI in the setup region → running=False + task_thread cleared."""
        work_dir = str(Path(self.tmpdir) / "plain")
        Path(work_dir).mkdir()
        # A real SEA whose prompt(task) override forces the
        # registry re-pin (the instrumented setup step) to run.
        script = Path(self.tmpdir) / "agent_script.py"
        script.write_text(
            "from kiss.agents.seas.base.base_sea import BaseSea\n\n\n"
            "class Sea(BaseSea):\n"
            "    def prompt(self, task):\n"
            "        return 'overridden prompt'\n",
            encoding="utf-8",
        )
        tab_id = "rc2-tab"
        cmd = {
            "type": "run",
            "prompt": "original prompt",
            "tabId": tab_id,
            "workDir": work_dir,
            "useWorktree": False,
            "autoCommit": False,
            "model": STANDIN_MODEL,
            "modelConfig": self.standin.model_config,
            "classifyTasks": False,
            "seaPath": str(script),
        }
        # The hold: the worker is held as it enters the registry re-pin of
        # the run-setup region (pre-try before the fix) until the test has
        # injected its KI.  ``_cmd_run`` also pins the registry on the
        # dispatching (test) thread before it starts the worker; only the
        # worker's call is held, otherwise the KI lands wherever the worker
        # happens to be (e.g. on a ``with STATE_LOCK`` boundary, leaking the
        # lock and hanging the test on the next ``find_by_tab``).
        with Pause(
            self.server._registry_update_tab.__code__,
            partial(_off_thread, threading.current_thread()),
        ) as setup_region:
            self.server._cmd_run(dict(cmd))
            assert setup_region.paused.wait(timeout=30), (
                "worker never reached the run-setup region"
            )
            state = agent_state.find_by_tab(tab_id)
            assert state is not None and state.task_thread is not None
            worker = state.task_thread
            tid = worker.ident
            assert tid is not None
            # What _signal_stop's watchdog does after its 1s join.  An
            # asynchronous exception is raised only when the thread returns
            # to the interpreter loop: as the hold ends, leaving the block.
            rc = inject_async_exception(tid, KeyboardInterrupt)
        assert rc == 1, f"KI injection modified {rc} thread states"
        assert not setup_region.expired
        self._assert_tab_usable(worker, tab_id, cmd)

    def test_ki_at_the_first_lock_unbricks_tab(self) -> None:
        """KI while the worker queues for the state lock → the same cleanup."""
        tab_id = "rc2-early-tab"
        cmd = {
            "type": "run",
            "prompt": "original prompt",
            "tabId": tab_id,
            "workDir": self.tmpdir,
            "useWorktree": False,
            "autoCommit": False,
            "model": STANDIN_MODEL,
            "modelConfig": self.standin.model_config,
            "classifyTasks": False,
        }
        with agent_state.STATE_LOCK:
            self.server._cmd_run(dict(cmd))
            state = agent_state.find_by_tab(tab_id)
            assert state is not None and state.task_thread is not None
            worker = state.task_thread
            deadline = time.monotonic() + 30
            while not _is_running(worker, "locked_call"):
                assert time.monotonic() < deadline, "worker never asked for the state lock"
                time.sleep(0.01)
            assert worker.ident is not None
            assert inject_async_exception(worker.ident, KeyboardInterrupt) == 1
        self._assert_tab_usable(worker, tab_id, cmd)

    def test_ki_before_the_guard_is_raised_inside_it(self) -> None:
        """KI while the worker is parked on entering ``_run_task`` → the same cleanup.

        No statement of the worker before its guarded ``try`` may take a
        Stop (a descheduled thread can sit on any of them past the
        watchdog's one-second grace): the injection is held until the
        guard is in place and raised there.
        """
        tab_id = "rc2-entry-tab"
        cmd = {
            "type": "run",
            "prompt": "original prompt",
            "tabId": tab_id,
            "workDir": self.tmpdir,
            "useWorktree": False,
            "autoCommit": False,
            "model": STANDIN_MODEL,
            "modelConfig": self.standin.model_config,
            "classifyTasks": False,
        }
        stall = _StallOnEntry("_run_task")
        # Runs before the worker join of setUp's cleanups.
        self.addCleanup(stall.release.set)
        previous_profile = threading.getprofile()
        threading.setprofile(stall.profile)
        try:
            self.server._cmd_run(dict(cmd))
            assert stall.arrived.wait(timeout=30), "worker never entered _run_task"
        finally:
            threading.setprofile(previous_profile)
        state = agent_state.find_by_tab(tab_id)
        assert state is not None and state.task_thread is not None
        worker = state.task_thread
        assert worker.ident is not None
        assert inject_async_exception(worker.ident, KeyboardInterrupt) == 1
        stall.release.set()
        self._assert_tab_usable(worker, tab_id, cmd)

    def _assert_tab_usable(
        self, worker: threading.Thread, tab_id: str, cmd: dict[str, Any],
    ) -> None:
        """The interrupted *worker* ended its run of *cmd*: *tab_id* takes the next one."""
        worker.join(timeout=30)
        assert not worker.is_alive(), "worker thread did not unwind"

        # The tab must NOT be bricked: task_thread cleared ...
        state_after = agent_state.find_by_tab(tab_id)
        assert state_after is None or state_after.task_thread is None, (
            "BUG C-RC2: KeyboardInterrupt during run setup left "
            "state.task_thread installed — the tab is bricked until "
            "daemon restart"
        )
        # ... and running=False broadcast exactly once for the tab.
        end_events = [
            e
            for e in self._events_of_type("status")
            if e.get("running") is False and e.get("tabId") == tab_id
        ]
        assert len(end_events) == 1, (
            f"BUG C-RC2: expected exactly one running=False status for "
            f"the tab, got {len(end_events)}"
        )
        # The interrupted setup must surface as a stopped-task result.
        results = [e for e in self._events_of_type("result") if e.get("tabId") == tab_id]
        assert len(results) == 1 and results[0].get("success") is False

        # A follow-up submit on the same tab must START (not queue), and
        # its run, a real one on the stand-in model, must end.
        cmd2 = dict(cmd)
        cmd2.pop("seaPath", None)
        # Held across the submit, the state lock keeps the new worker
        # from finishing (and leaving its slot) before it is read.
        with agent_state.STATE_LOCK:
            self.server._cmd_run(cmd2)
            state2 = agent_state.find_by_tab(tab_id)
            assert state2 is not None, "second submit created no state"
            assert not state2.pending_user_messages, (
                "BUG C-RC2: second submit was queued as steering for a "
                "dead task instead of starting a fresh run"
            )
            thread2 = state2.task_thread
        assert thread2 is not None, "second submit started no worker"
        thread2.join(timeout=30)
        assert not thread2.is_alive(), "second run never finished"
        assert self._events_of_type("result")[-1].get("success") is True, (
            "the follow-up run on the tab did not succeed"
        )


if __name__ == "__main__":
    unittest.main()
