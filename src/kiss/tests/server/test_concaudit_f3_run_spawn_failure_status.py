# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A ``run`` whose worker thread cannot start must still end the tab's run.

Concurrency audit (F3, reviewer R3 finding 9): both frontends raise a
tab's "running" state the moment the user hits Enter and only a
terminal ``result`` + ``status running:false`` ever lower it — normally
emitted by ``_run_task``.  When ``Thread.start()`` itself raised
(``RuntimeError: can't start new thread`` under thread exhaustion),
``_cmd_run`` rolled the state back and re-raised without emitting
either event, so the tab stayed "running" until a daemon restart.

Thread exhaustion is produced for real by lowering ``RLIMIT_NPROC``
to 1 around the command (threads count against the limit for a
non-root uid).  No mocks or patches.
"""

from __future__ import annotations

import contextlib
import shutil
import sys
import tempfile
import threading
import unittest
from collections.abc import Callable, Iterator
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

import pytest

import kiss.agents.sorcar.persistence as persistence
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.conftest import (
    join_orphan_sweeps,
    nproc_limit_lowered_to_one,
    thread_start_can_be_starved,
)
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.conftest import redirect_persistence, restore_persistence
from kiss.tests.server.pause import Pause, any_call


class TestRunSpawnFailureEndsRun(unittest.TestCase):
    """The spawn failure emits the terminal result/status pair."""

    def setUp(self) -> None:
        agent_state.agent_states.clear()
        self.addCleanup(agent_state.agent_states.clear)

    def test_failed_thread_start_emits_result_and_status_end(self) -> None:
        if not thread_start_can_be_starved():
            pytest.skip("RLIMIT_NPROC cannot starve Thread.start on this host")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        printer = MemoryPrinter()
        server = AgentServer(printer=printer)
        server.use_private_tab_registry(Path(tmp.name) / "tabs.json")
        tab_id = "TAB-F3-SPAWN"
        cmd = {
            "type": "run", "tabId": tab_id, "prompt": "hello",
            "workDir": tmp.name, "taskId": "client-run-token-1",
        }
        reporting = threading.Event()
        disposing = threading.Event()
        probed = threading.Event()
        disposal_probed = threading.Event()
        aborted = threading.Event()
        admission_open: list[bool] = []

        def try_admission() -> None:
            for entering, checked in ((reporting, probed), (disposing, disposal_probed)):
                entered = entering.wait(10)
                if entered and not aborted.is_set():
                    acquired = server._state_lock.acquire(blocking=False)
                    admission_open.append(acquired)
                    if acquired:
                        server._state_lock.release()
                    checked.set()

        def at_failure_report(frame: FrameType, event: str, arg: Any) -> None:
            if event == "call" and frame.f_code is server._report_run_start_failure.__code__:
                reporting.set()
                assert probed.wait(10)
            elif event == "call" and frame.f_code is server._dispose_if_closed.__code__:
                disposing.set()
                assert disposal_probed.wait(10)

        probe = threading.Thread(target=try_admission)
        probe.start()
        prior_profile = sys.getprofile()
        sys.setprofile(at_failure_report)
        try:
            with nproc_limit_lowered_to_one(), self.assertRaises(RuntimeError):
                server._cmd_run(cmd)
        finally:
            sys.setprofile(prior_profile)
            # Wake a probe still waiting for an entry that never came,
            # without letting it record a lock observation from cleanup.
            aborted.set()
            reporting.set()
            disposing.set()
            probe.join(10)
        self.assertFalse(probe.is_alive())
        # Publish before admitting a successor, but release STATE_LOCK
        # before disposal can acquire the worktree's repo_lock.
        assert admission_open == [False, True], admission_open

        results = [
            e for e in printer.emitted
            if e.get("type") == "result" and e.get("tabId") == tab_id
        ]
        self.assertEqual(len(results), 1, printer.emitted)
        self.assertFalse(results[0]["success"])
        self.assertIn("can't start new thread", results[0]["text"])
        status_ends = [
            e for e in printer.emitted
            if e.get("type") == "status" and e.get("tabId") == tab_id
            and e.get("running") is False
        ]
        self.assertEqual(len(status_ends), 1, printer.emitted)
        self.assertEqual(status_ends[0].get("taskId"), "client-run-token-1")
        # The tab is idle again, so a later run is not queued behind a
        # thread that never existed.
        state = agent_state.find_by_tab(tab_id)
        assert state is not None
        self.assertIsNone(state.task_thread)
        self.assertFalse(state.busy())


@contextlib.contextmanager
def _home_replaced_by_a_file() -> Iterator[None]:
    """Make the daemon's home a file for the block: no history can be opened there.

    The server's startup threads are joined first: they write into the
    home for a while after ``AgentServer()`` has returned, and a file one
    of them creates while the tree is removed fails its ``rmdir``.
    """
    home = persistence._KISS_DIR
    join_orphan_sweeps()
    shutil.rmtree(home)
    home.write_text("")
    try:
        yield
    finally:
        home.unlink()
        home.mkdir()


class TestMessageTypedIntoARunThatFailsToStart(unittest.TestCase):
    """A message typed into a run before its announcement is settled when the start fails.

    The run registers its state, then settles its folder and publishes
    its tab outside the lock: a message typed meanwhile is queued on
    that state, and only the run's announcement echoes it.  The failed
    start left it queued on a state no agent reads, and one not echoed
    yet got neither an echo nor a refusal: its page waited for good.
    Both failures are real: no thread can be spawned (after the
    announcement), or the history cannot be opened (before it).
    """

    def setUp(self) -> None:
        agent_state.agent_states.clear()
        self.addCleanup(agent_state.agent_states.clear)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmp.name))
        self.printer = MemoryPrinter()
        self.server = AgentServer(printer=self.printer)
        self.server.use_private_tab_registry(Path(self.tmp.name) / "tabs.json")
        self.failures: list[Exception] = []

    def _start(self) -> None:
        """Send the run, keeping the error its failed start raises."""
        run = {"type": "run", "tabId": "TAB", "prompt": "start", "promptId": "p-start"}
        try:
            self.server._cmd_run({**run, "workDir": self.tmp.name})
        except Exception as exc:
            self.failures.append(exc)

    def _type_into_a_failing_start(
        self, held_at: CodeType, failing: Callable[[], contextlib.AbstractContextManager[None]],
    ) -> None:
        """Type a message into the run held at *held_at*, whose start fails under *failing*."""
        starter = threading.Thread(target=self._start, daemon=True)
        with Pause(held_at, any_call) as pause:
            starter.start()
            self.assertTrue(pause.paused.wait(10))
            self.server._cmd_run(
                {"type": "run", "tabId": "TAB", "prompt": "typed", "promptId": "p-typed"},
            )
            with failing():
                pause.release()
                starter.join(30)
        self.assertEqual(len(self.failures), 1, self.printer.emitted)
        state = agent_state.find_by_tab("TAB")
        assert state is not None
        self.assertFalse(state.pending_user_messages or state.unattributed_prompt_echoes)

    def _named(self, **fields: object) -> list[Any]:
        """The prompts named by the events sent with *fields*, in order."""
        return [
            e.get("promptIds") for e in self.printer.emitted
            if all(e.get(key) == value for key, value in fields.items())
        ]

    def test_a_message_the_announcement_echoed_is_not_refused(self) -> None:
        if not thread_start_can_be_starved():
            pytest.skip("RLIMIT_NPROC cannot starve Thread.start on this host")
        self._type_into_a_failing_start(
            AgentServer._registry_update_tab.__code__, nproc_limit_lowered_to_one,
        )
        self.assertIsInstance(self.failures[0], RuntimeError)
        self.assertEqual(self._named(type="prompt"), [["p-typed"]])
        self.assertEqual(self._named(code="prompt_refused"), [])

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX unlinks a file others hold open")
    def test_a_message_not_echoed_yet_goes_back_to_its_composer(self) -> None:
        self._type_into_a_failing_start(
            AgentServer._apply_project_defaults.__code__, _home_replaced_by_a_file,
        )
        self.assertIsInstance(self.failures[0], OSError)
        self.assertEqual(self._named(type="prompt"), [])
        self.assertEqual(self._named(code="prompt_refused"), [["p-typed"]])
        self.assertEqual(len(self._named(type="result")), 1)


if __name__ == "__main__":
    unittest.main()
