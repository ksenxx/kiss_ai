# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: "Update when idle" Cancel leaves a poller that already
owns the run-admission barrier alone.

:meth:`RemoteAccessServer._arm_update_barrier_if_idle` raises
``AgentServer._update_installing`` under ``STATE_LOCK`` the moment it
finds no active task.  The poller then used to clear
``_update_when_idle_armed`` only later.  A Cancel that ran in between
read the flag as still armed and cancelled the poller although it was
already launching the installer: the cancel landed inside
``_handle_run_update`` — at the spawn ``await`` it left a started
installer with the barrier lowered and no exit watcher (findings
I2-F1).

The fix consumes the armed flag inside the same critical section that
raises the barrier, so the later disarm sees ``False`` and stands down,
exactly as :meth:`_cancel_update_when_idle` documents.

Driven through the real daemon (local WSS transport, fake PyPI
endpoint).  The test gates the installer spawn's executor thread: the
real idle check has raised the barrier and consumed the flag, and the
poller waits at the spawn ``await`` of :meth:`_handle_run_update`.
(The idle check itself runs on the event loop, in the step that enters
:meth:`_handle_run_update`, so this await is where a Cancel can land.)
The Cancel is sent and fully processed (its ``update_available``
rebroadcast arrives) inside that window; it must find nothing to
cancel.  Then the gate opens and the installer (a script that records
its launch and sleeps) must run exactly once with the barrier up until
its exit watcher lowers it.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import kiss.server.agent_state as agent_state
from kiss.tests.server.test_audit0924_runpath_update_barrier import _UpdateBarrierTestBase

INSTALL_SH = """#!/bin/bash
echo launched >> "{marker}"
sleep 1
exit 0
"""


class TestUpdateIdleCancelLeavesBarrierOwnerAlone(_UpdateBarrierTestBase):
    """A Cancel that loses to the idle verdict does not cancel the launch."""

    TAB = "tab-conc1018-idle-owner"
    IDLE_POLL_S = 0.3

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.marker = Path(self.tmpdir) / "launched"
        self._install_stub(INSTALL_SH.format(marker=self.marker))
        self.busy = agent_state.AgentState(
            "conc1018-idle-owner-busy",
            tab_id="tab-conc1018-busy",
            is_task_active=True,
        )
        self.addCleanup(agent_state.unregister, self.busy.task_id, self.busy)
        self.verdict_reached = threading.Event()
        self.release_verdict = threading.Event()
        self._real_spawn = self.server._spawn_update_script
        self.server._spawn_update_script = self._gated_spawn  # type: ignore[method-assign]

    async def asyncTearDown(self) -> None:
        # The gate first: a spawn parked behind it hands its installer over, and the
        # poller is disarmed before the busy task is dropped, so nothing starts later.
        self.release_verdict.set()
        await self._end_updates(self.release)
        await super().asyncTearDown()

    def _gated_spawn(
        self, script: Path | None, conn_id: str = "",
    ) -> tuple[Any, int] | None:
        """Executor thread: park, then run the real installer spawn.

        The park sits after the idle check raised the barrier and
        consumed the armed generation, while the poller waits at the
        spawn ``await``: the window the Cancel must land in.
        """
        self.verdict_reached.set()
        self.release_verdict.wait(timeout=30)
        return self._real_spawn(script, conn_id)

    def _installer_alive(self) -> bool:
        proc = self.server._update_proc
        return proc is not None and proc.poll() is None

    async def test_cancel_after_idle_verdict_does_not_cancel_the_launch(self) -> None:
        agent_state.register(self.busy)
        reader, writer = await self._client()
        await self._wait_pending_idle(reader, False)
        await self._send(writer, {"type": "updateWhenIdle"})
        await self._wait_pending_idle(reader, True)
        self.assertFalse(self.verdict_reached.is_set())

        # Retire the busy task: the next idle check raises the barrier,
        # consumes the flag, and the poller parks at the spawn await.
        self.busy.is_task_active = False
        await self._wait_until(
            self.verdict_reached.is_set,
            "the idle check to take ownership of the launch",
        )
        self.assertTrue(self._barrier_up())
        self.assertFalse(self.server._update_when_idle_armed)
        self.assertFalse(self.marker.exists())
        poller = self.server._update_when_idle_task
        self.assertIsNotNone(poller)

        # The Cancel lands inside the handoff window and is processed to
        # completion (its rebroadcast arrives) while the gate is closed.
        await self._send(writer, {"type": "updateWhenIdle", "cancel": True})
        await self._wait_pending_idle(reader, False)
        self.assertFalse(self.release_verdict.is_set())
        self.assertIs(self.server._update_when_idle_task, poller, "the Cancel cancelled the poller")
        assert poller is not None
        self.assertFalse(poller.cancelled())
        self.assertTrue(self._barrier_up(), "the Cancel lowered the barrier")
        self.assertFalse(self.marker.exists())

        # Open the gate: the spawn launches the installer.
        self.release_verdict.set()
        await self._wait_until(self.marker.exists, "the installer to be launched")
        await self._wait_until(
            lambda: self.server._update_watch_task is not None,
            "the installer's exit watcher",
        )
        self.assertTrue(self._installer_alive())
        self.assertTrue(self._barrier_up(), "the live installer owns the barrier")
        self.assertFalse(self.server._update_when_idle_armed)

        # The installer exits (sleep 1) and its watcher lowers the barrier.
        await self._wait_until(
            lambda: not self._installer_alive(),
            "the installer to exit",
            timeout=10,
        )
        await self._wait_until(
            lambda: not self._barrier_up(),
            "the exit watcher to lower the barrier",
        )
        self.assertEqual(self.marker.read_text().count("launched"), 1)
        self.assertIsNone(self.server._update_when_idle_task)
