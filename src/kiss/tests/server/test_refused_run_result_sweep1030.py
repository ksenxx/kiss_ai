# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A run refused for want of a model shows why, to viewers and on replay (sweep 2026-10-30, V4).

A run that fails in setup records its ``result`` under the run's
provisional task id and delivers it to the launcher and every viewer
(``_run_task``'s setup-failure path).  The "No model available" refusal
in ``_run_task_inner`` returned normally instead, broadcasting a
launcher-only, unrecorded ``result``: a viewer that attached during
setup got only ``running=False``, and a later replay of the run had
no explanation.

Reproduced end to end: a real run through ``_cmd_run`` whose SEA
parks in ``settings()`` until released (so a viewer can attach through
the real history-click path) and that names a model no provider
serves.  No mocks, patches or test doubles.

Coverage note: the ``except RuntimeError`` arm of
``_broadcast_early_failure`` (the linger timer failing to start) needs
thread exhaustion, which cannot be produced without a test double, so
it stays uncovered.
"""

from __future__ import annotations

import shutil
import tempfile
import textwrap
import threading
import time
from pathlib import Path
from typing import Any
from unittest import TestCase

from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.conftest import clear_agent_states

_PARKING_SCRIPT = textwrap.dedent(
    """
    import pathlib
    import time

    from kiss.agents.seas.base.base_sea import BaseSea

    _DIR = pathlib.Path(__file__).resolve().parent


    class Sea(BaseSea):
        def settings(self, settings):
            \"\"\"Park until released, then keep the run's settings.\"\"\"
            (_DIR / "entered").write_text("1", encoding="utf-8")
            deadline = time.time() + 60
            while time.time() < deadline and not (_DIR / "release").exists():
                time.sleep(0.02)
            return settings
    """
)

# The start of both refusal texts: the rest depends on whether another
# model is usable on this machine (``test_no_model_available.py`` pins both).
_REFUSAL = "No model available"


class TestNoModelRefusalReachesViewers(TestCase):
    """The refusal is delivered and recorded like a setup failure."""

    def setUp(self) -> None:
        clear_agent_states()
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss-sweep1030-refusal-"))
        # Cleanups run after tearDown, so the run has ended before this.
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.work_dir = self.tmp / "wd"
        self.work_dir.mkdir()
        self.script = self.tmp / "agent.py"
        self.script.write_text(_PARKING_SCRIPT, encoding="utf-8")
        self.printer = MemoryPrinter()
        self.server = AgentServer(printer=self.printer)
        self.server.work_dir = str(self.work_dir)
        # The test stores the run's worker here while it is parked.
        self.worker: threading.Thread | None = None

    def tearDown(self) -> None:
        # The worker the test took while the run was parked (it clears
        # its ``task_thread`` slot before it has finished); a test that
        # failed before that reads each slot once, still parked.
        if self.worker is not None:
            threads = [self.worker]
        else:
            slots = [s.task_thread for s in agent_state.snapshot()]
            threads = [t for t in slots if t is not None]
        (self.tmp / "release").write_text("1", encoding="utf-8")
        for thread in threads:
            if thread.ident is not None:
                thread.join(timeout=60)
        clear_agent_states()
        self.assertFalse([t for t in threads if t.is_alive()], "a run outlived its release")

    def _wait(self, predicate: Any, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.02)
        return False

    def _refusals(self, tab_id: str) -> list[dict[str, Any]]:
        return [
            ev
            for ev in list(self.printer.emitted)
            if ev.get("type") == "result"
            and ev.get("tabId") == tab_id
            and str(ev.get("text")).startswith(_REFUSAL)
        ]

    def test_viewer_attached_during_setup_gets_the_refusal_and_it_is_recorded(self) -> None:
        launcher, viewer, chat_id = (
            "sweep1030-nm-launcher",
            "sweep1030-nm-viewer",
            "chat-sweep1030-nm",
        )
        self.server._cmd_run(
            {
                "type": "run",
                "prompt": "sweep1030 refused run",
                "tabId": launcher,
                "chatId": chat_id,
                "model": "sweep1030-no-such-model",
                "workDir": str(self.work_dir),
                "useWorktree": False,
                "isParallel": False,
                "autoCommit": False,
                "seaPath": str(self.script),
            }
        )
        self.assertTrue(
            self._wait((self.tmp / "entered").exists, 30.0), "the run never reached the SEA"
        )
        state = agent_state.find_by_tab(launcher)
        assert state is not None
        provisional_id = state.task_id
        self.worker = state.task_thread
        self.assertIsNotNone(self.worker, "the parked run has no worker thread")
        self.server._replay_session(chat_id, viewer)
        self.assertIn(viewer, self.printer._fanout_targets(provisional_id))

        (self.tmp / "release").write_text("1", encoding="utf-8")
        self.assertTrue(
            self._wait(
                lambda: any(
                    ev.get("type") == "status"
                    and ev.get("tabId") == viewer
                    and ev.get("running") is False
                    for ev in list(self.printer.emitted)
                ),
                30.0,
            ),
            "the viewer never received the terminal running=false",
        )
        self.assertEqual(len(self._refusals(launcher)), 1)
        self.assertEqual(
            len(self._refusals(viewer)), 1, "BUG: the viewer never learned why the run ended"
        )
        recorded = [
            ev
            for ev in self.printer.peek_recording_for_task(provisional_id)
            if ev.get("type") == "result" and str(ev.get("text")).startswith(_REFUSAL)
        ]
        self.assertEqual(len(recorded), 1, "BUG: a replay of the refused run has no explanation")
