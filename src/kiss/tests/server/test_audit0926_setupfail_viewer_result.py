# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-09-26 (setupfail): a setup failure's result reaches viewers.

A run that fails during setup (before ``ChatSorcarAgent.run`` allocates
a task id) broadcasts its terminal ``result`` from the run wrapper's
setup-failure handler.  That event used to be stamped with the
launching tab's ``tabId`` only, so a viewer tab that attached to the
running chat during setup (``_replay_session`` subscribes it to the
run's provisional task id) received ``running=true`` and later
``running=false`` through the per-subscriber fan-out, but never the
live failure result: it appeared only on a later replay of the
recording.  The normal end-of-run result is fanned out to every
subscribed tab, so the setup-failure result must be too — delivered
live exactly once per watching tab, and recorded exactly once.

Everything is real: a real ``AgentServer``, a run submitted through
``_cmd_run`` whose SEA ``settings()`` parks on a file
and then raises (a real setup failure, no LLM call), and a real
history-click attach through ``_replay_session``.
"""

from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path
from typing import Any
from unittest import TestCase

from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.conftest import wait_for
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.parallel_agent_harness import (
    blocking_sea_script,
    join_workers,
    parked_worker,
    rmtree_when_drained,
)


class TestSetupFailureResultReachesViewer(TestCase):
    """A viewer attached during setup gets the live failure result once."""

    def setUp(self) -> None:
        os.environ.setdefault("KISS_WORKDIR", "/tmp")
        agent_state.agent_states.clear()
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss-audit0926-setupfail-"))
        self.work_dir = self.tmp / "wd"
        self.work_dir.mkdir()
        self.script = self.tmp / "agent.py"
        self.script.write_text(
            blocking_sea_script(on_release='raise RuntimeError("setup exploded")'),
            encoding="utf-8",
        )
        self.printer = MemoryPrinter()
        self.server = AgentServer(printer=self.printer)
        self.server.work_dir = str(self.work_dir)
        # Cleanups run last-first: release the getter, then join the
        # worker pinned while parked (failing before the registry is
        # cleared), then remove the directory.
        self.addCleanup(rmtree_when_drained, self.tmp)
        self.workers: list[threading.Thread] = []
        self.addCleanup(join_workers, self.workers, 60.0)
        self.addCleanup((self.tmp / "release").write_text, "1", encoding="utf-8")

    def _events(self, tab_id: str, type_: str) -> list[dict[str, Any]]:
        return [
            ev
            for ev in list(self.printer.emitted)
            if ev.get("type") == type_ and ev.get("tabId") == tab_id
        ]

    def test_viewer_attached_during_setup_gets_live_failure_result(
        self,
    ) -> None:
        launcher, viewer, chat_id = "sf-launcher", "sf-viewer", "chat-sf"
        self.server._cmd_run({
            "type": "run",
            "prompt": "setup failure viewer",
            "tabId": launcher,
            "taskId": f"tok-{launcher}",
            "chatId": chat_id,
            "workDir": str(self.work_dir),
            "useWorktree": False,
            "isParallel": False,
            "autoCommit": False,
            "seaPath": str(self.script),
        })
        self.assertTrue(
            wait_for((self.tmp / "entered").exists, 30.0),
            "the run never reached the SEA getter",
        )
        self.workers.append(parked_worker(launcher))
        # Every surface must show the launcher running during SEA setup,
        # not only after the (possibly unbounded) getters finish.
        started = self._events(launcher, "status")
        self.assertEqual([ev.get("running") for ev in started], [True])
        self.assertEqual(started[0]["taskId"], f"tok-{launcher}")
        self.assertGreater(started[0]["startTs"], 0)
        self.assertEqual(self._events(launcher, "result"), [])
        state = agent_state.find_by_tab(launcher)
        assert state is not None
        provisional_id = state.task_id

        # A history click on the running chat, fully completed while the
        # run is still in setup: the viewer is subscribed to the run's
        # provisional task id and flipped to running.
        self.server._replay_session(chat_id, viewer)
        self.assertIn(viewer, self.printer._fanout_targets(provisional_id))
        self.assertEqual(
            [bool(ev.get("running")) for ev in self._events(viewer, "status")],
            [True],
        )

        (self.tmp / "release").write_text("1", encoding="utf-8")
        self.assertTrue(
            wait_for(
                lambda: any(
                    ev.get("running") is False
                    for ev in self._events(viewer, "status")
                ),
                30.0,
            ),
            "the viewer never received the terminal running=false",
        )

        launcher_results = self._events(launcher, "result")
        viewer_results = self._events(viewer, "result")
        self.assertEqual(len(launcher_results), 1, launcher_results)
        self.assertEqual(
            len(viewer_results),
            1,
            "BUG: the viewer attached during setup never received the "
            "live setup-failure result (or received it more than once): "
            f"{viewer_results}",
        )
        for ev in (launcher_results[0], viewer_results[0]):
            self.assertIs(ev.get("success"), False)
            self.assertIn("setup exploded", ev.get("text", ""))
        # The result reaches the viewer BEFORE its running=false, like
        # the normal end-of-run fan-out.
        viewer_seq = [
            ev.get("type")
            for ev in list(self.printer.emitted)
            if ev.get("tabId") == viewer
            and ev.get("type") in ("result", "status")
        ]
        self.assertEqual(viewer_seq[-2:], ["result", "status"], viewer_seq)
        # Recorded exactly once under the provisional id for replay.
        recorded = [
            ev
            for ev in self.printer.peek_recording_for_task(provisional_id)
            if ev.get("type") == "result"
        ]
        self.assertEqual(len(recorded), 1, recorded)
