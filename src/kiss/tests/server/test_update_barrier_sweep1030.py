# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the self-update run-admission barrier (sweep 10/30).

* The shutdown sweep (``_stop_active_agent_tasks``) stops every task, so
  the daemon looks idle right before it exits.  Neither the
  deferred-restart loop nor an armed "Update when idle" may take that
  for idle: an installer spawned then would restart the daemon the user
  just stopped.
* A deferred-restart record whose environment ``subprocess.Popen``
  rejects (``ValueError: embedded null byte``) is dropped like any
  other unusable record; the loop keeps finishing later records.
  The loop also logs and survives any other exception of one poll,
  but nothing in a real poll raises any more (``claim`` turns an
  unreadable record into ``None``, ``_spawn_detached`` reports
  ``OSError`` and ``ValueError``), so that branch cannot be reached
  end to end without a test double and is not tested here.
* The idle poller raises the barrier and takes the installer's
  single-flight guard (``_update_starting``) in one event-loop step.
  An installer's exit watcher, a loop callback, lowers the barrier
  whenever no installer is in progress, so a loop step that saw the
  poller's barrier up with nothing in progress would let a watcher drop
  it and admit a run right before the update.  Waking a watcher at that
  exact moment cannot be scheduled from outside the event loop, so the
  test checks the invariant the watcher relies on: each entry of the
  idle check queues a loop callback, which runs at the first step
  boundary after the check, where a watcher would run, and records
  the barrier and the guard there.

The daemon is a real ``RemoteAccessServer`` (``_UpdateCheckTestBase``);
the installers are bash scripts that write a mark and wait for the test
to release them.  A running task is an ``AgentState`` registered as
active.  Only the poll interval is shortened.
"""

from __future__ import annotations

import asyncio
import json
import os
from functools import partial
from pathlib import Path
from typing import Any

import kiss.server.web_server as ws
from kiss.server import agent_state
from kiss.tests.server.parallel_agent_harness import override_attribute
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_update_available_check import _UpdateCheckTestBase

# Writes its arguments to {mark}, then holds until {release} exists.  It
# runs detached and outlives a killed pytest worker, so it also gives up
# once {tmpdir} is gone or after two minutes.
INSTALLER_STUB = """#!/bin/bash
printf '%s\\n' "$*" > "{mark}.tmp" && mv "{mark}.tmp" "{mark}"
while [ ! -e "{release}" ]; do
    [ -d "{tmpdir}" ] || exit 5
    [ "$SECONDS" -lt 120 ] || exit 6
    sleep 0.05
done
exit 0
"""


def after_the_check(
    loop: asyncio.AbstractEventLoop, deferred: bool, record: Any, frame_locals: dict[str, Any],
) -> bool:
    """Queue *record* behind an idle check of the deferred-restart loop or the idle poller.

    A *matching* of :class:`Pause` on ``_arm_update_barrier_if_idle``,
    bound with ``partial``: it never holds.  The check runs on the loop,
    so *record* runs at the first loop step after the caller's step.
    """
    if (frame_locals["gen"] == 0) == deferred:
        loop.call_soon(record)
    return False


class UpdateBarrierTest(_UpdateCheckTestBase):
    """The barrier is raised only for an installer that really starts."""

    async def asyncSetUp(self) -> None:
        # Before the server starts: its pollers read the interval per sleep.
        override_attribute(self, ws, "_IDLE_UPDATE_POLL_S", 0.05)
        await super().asyncSetUp()
        tmp = Path(self.tmpdir)
        self.release = tmp / "release"
        self.record = tmp / ".kiss-web.restart-pending"
        self.restart_mark = tmp / "restart-started"
        self.restart_installer = tmp / "checkout" / "install.sh"
        self._write_stub(self.restart_installer, self.restart_mark)
        self.update_mark = tmp / "update-started"
        root = tmp / "kiss_ai"
        self._write_stub(root / "install.sh", self.update_mark)
        self.server._install_root = root
        self.server._update_log_path = tmp / "update.log"
        self.workdir = tmp / "work"
        self.workdir.mkdir()
        # (barrier up, installer in progress) after each observed check.
        self.states: list[tuple[bool, bool]] = []

    async def asyncTearDown(self) -> None:
        # The tasks are dropped by cleanups, after this.
        await self._end_updates(self.release)
        await super().asyncTearDown()

    # -- helpers --------------------------------------------------------

    def _write_stub(self, path: Path, mark: Path) -> None:
        path.parent.mkdir()
        path.write_text(
            INSTALLER_STUB.format(mark=mark, release=self.release, tmpdir=self.tmpdir),
        )
        path.chmod(0o755)

    def _start_task(self, name: str) -> agent_state.AgentState:
        """Register an in-flight task, as a running agent run does."""
        task = agent_state.AgentState(
            f"barrier-sweep-{name}", tab_id=f"tab-{name}", server_owned=True,
            is_task_active=True,
        )
        agent_state.register(task)
        self.addCleanup(agent_state.unregister, task.task_id, task)
        return task

    def _write_record(self, **overrides: Any) -> None:
        fields = {
            "installer": str(self.restart_installer),
            "home": str(Path(self.tmpdir) / "home"),
            "workdir": str(self.workdir),
        }
        fields.update(overrides)
        tmp = self.record.with_name(self.record.name + ".tmp")
        tmp.write_text(json.dumps(fields) + "\n")
        os.replace(tmp, self.record)

    def _barrier_up(self) -> bool:
        with agent_state.STATE_LOCK:
            return bool(self.server._agent_server._update_installing)

    def _record_state(self) -> None:
        self.states.append((self._barrier_up(), self.server._update_in_progress()))

    def _observe_checks(self, deferred: bool) -> Pause:
        """Record the state after every idle check of one poller (:func:`after_the_check`)."""
        loop = asyncio.get_running_loop()
        code = type(self.server)._arm_update_barrier_if_idle.__code__
        return Pause(code, partial(after_the_check, loop, deferred, self._record_state))

    async def _next_check(self) -> tuple[bool, bool]:
        """Return the state after the observed poller's next idle check."""
        seen = len(self.states)
        await self._wait_until(lambda: len(self.states) > seen, "the next idle check")
        return self.states[seen]

    async def _checks_across_the_sweep(self, task: agent_state.AgentState) -> None:
        """Assert that the poller under observation starts nothing, busy or swept.

        One idle check sees *task* busy; then the shutdown sweep ends it,
        the task leaves the registry, and a later check sees the daemon
        idle: neither may raise the barrier or start an installer.
        """
        self.assertEqual(await self._next_check(), (False, False))
        await asyncio.to_thread(self.server._stop_active_agent_tasks, 2.0)
        agent_state.unregister(task.task_id, task)
        await self._next_check()
        self.assertEqual(await self._next_check(), (False, False))

    # -- tests ----------------------------------------------------------

    async def test_shutdown_sweep_does_not_start_a_deferred_restart(self) -> None:
        task = self._start_task("deferred")
        with self._observe_checks(deferred=True):
            self._write_record()
            await self._checks_across_the_sweep(task)

        self.assertFalse(
            self.restart_mark.exists(),
            "the deferred restart started while the daemon was shutting down",
        )
        self.assertTrue(self.record.exists(), "the record was taken on a stopping daemon")
        self.assertIsNone(self.server._update_proc)

    async def test_shutdown_sweep_does_not_start_an_update_when_idle(self) -> None:
        task = self._start_task("idle-update")
        with self._observe_checks(deferred=False):
            await self.server._handle_update_when_idle()
            await self._checks_across_the_sweep(task)

        self.assertFalse(
            self.update_mark.exists(),
            "the idle update started its installer while the daemon was shutting down",
        )
        self.assertIsNone(self.server._update_proc)

    async def test_a_record_popen_rejects_is_dropped_and_the_loop_lives_on(self) -> None:
        # claim() accepts any non-empty home; Popen refuses the NUL in
        # the child's environment with ValueError, not OSError.
        self._write_record(home="bad\x00home")
        await self._wait_until(lambda: not self.record.exists(), "the bad record to be taken")
        await self._wait_until(
            lambda: not self.server._update_in_progress(), "the failed spawn to settle",
        )
        self.assertFalse(self._barrier_up())
        self.assertFalse(self.restart_mark.exists())

        self._write_record()
        await self._wait_until(self.restart_mark.exists, "the next restart to start")
        self.assertEqual(
            self.restart_mark.read_text().split(), ["--restart-only", "--non-interactive"],
        )
        self.assertTrue(self._barrier_up())
        self.assertTrue(self.server._update_in_progress())

    async def test_idle_poller_takes_the_installer_guard_with_the_barrier(self) -> None:
        with self._observe_checks(deferred=False):
            await self.server._handle_update_when_idle()
            # The daemon is idle: the first check raises the barrier.
            self.assertEqual(
                await self._next_check(), (True, True),
                "the poller's barrier was up with no installer in progress",
            )
        await self._wait_until(self.update_mark.exists, "the update installer to start")
