# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: a Cancel and a re-arm of "Update when idle" launch exactly once.

The idle poller's check (:meth:`RemoteAccessServer._arm_update_barrier_if_idle`)
raises ``AgentServer._update_installing`` under ``STATE_LOCK`` the moment
it sees no active task, and consumes the armed generation
(``_update_when_idle_armed``) in the same section.  A Cancel followed by
a fresh "Update when idle" arms a NEW poller: the cancelled one must not
consume that arming (its verdict would go to a cancelled task, so the
barrier would stay up and the new poller would wait forever).

The check used to run in an executor thread, where it could park on
``STATE_LOCK`` while the Cancel ran; this file then also covered a
Cancel landing during that wait.  The check now runs on the event loop,
in the step that hands over to :meth:`_handle_run_update`, so a Cancel
lands either while the poller sleeps (it is cancelled there and never
checks again; ``test_update_when_idle.py`` covers that) or after the
verdict (``test_conc1018_server_update_idle_cancel_owner.py``).

Driven through the real daemon (local WSS transport, fake PyPI
endpoint).  The admitted ``run`` that proves the barrier is down uses a
model name that is not configured, so the runner exits at its own "No
model available" check and nothing is patched.
"""

from __future__ import annotations

from pathlib import Path

import kiss.server.agent_state as agent_state
from kiss.tests.local_ws import LocalReader, LocalWriter
from kiss.tests.server.test_audit0924_runpath_update_barrier import _UpdateBarrierTestBase

# Records every launch so a wrong (or a missing) one is visible.
INSTALL_SH = """#!/bin/bash
echo launched >> "{marker}"
exit 0
"""


class TestUpdateIdleCancelBarrier(_UpdateBarrierTestBase):
    """A Cancel and a re-arm leave one launch and a daemon accepting runs."""

    TAB = "tab-a1013-idle-cancel"
    IDLE_POLL_S = 0.5

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.marker = Path(self.tmpdir) / "launched"
        self._install_stub(INSTALL_SH.format(marker=self.marker))
        self.busy = agent_state.AgentState(
            "a1013-idle-cancel-busy", tab_id="tab-a1013-busy", is_task_active=True,
        )
        self.addCleanup(agent_state.unregister, self.busy.task_id, self.busy)

    async def _arm(self) -> tuple[LocalReader, LocalWriter]:
        agent_state.register(self.busy)
        reader, writer = await self._client()
        await self._wait_pending_idle(reader, False)
        await self._send(writer, {"type": "updateWhenIdle"})
        await self._wait_pending_idle(reader, True)
        return reader, writer

    async def test_rearm_after_cancel_belongs_to_the_new_poller(self) -> None:
        reader, writer = await self._arm()
        first_gen = self.server._update_when_idle_armed
        self.assertTrue(first_gen)

        # Cancel, then arm again, both while the first poller waits
        # for the busy task: the arming now belongs to a second poller.
        await self._send(writer, {"type": "updateWhenIdle", "cancel": True})
        await self._wait_pending_idle(reader, False)
        await self._send(writer, {"type": "updateWhenIdle"})
        await self._wait_pending_idle(reader, True)
        self.assertNotEqual(self.server._update_when_idle_armed, first_gen)
        second_task = self.server._update_when_idle_task
        self.assertIsNotNone(second_task)

        # Retire the task: the second poller's check must find idle and
        # launch the installer, exactly once; its exit watcher lowers
        # the barrier again.
        self.busy.is_task_active = False
        await self._wait_until(
            lambda: self.marker.exists() and not self._barrier_up(),
            "the second poller to launch the installer and the barrier to drop",
            timeout=15.0,
        )
        self.assertEqual(self.marker.read_text().count("launched"), 1)
        await self._wait_until(
            lambda: self.server._update_when_idle_task is None, "the second poller to finish",
        )
        # The real consumer: a fresh run reaches the runner's own model check.
        await self._run_and_expect(
            reader, writer, "after the cancelled idle update", admitted=True,
        )
