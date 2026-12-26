# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: a finished installer's watcher leaves the barrier to the next installer.

``_watch_update_exit`` polls the detached installer every 0.2 s and, once
it is gone, lowered the run-admission barrier (``AgentServer._update_installing``)
unconditionally.  An Update click or the idle poller landing in the gap
between the installer's exit and the poll that notices it finds
``_update_in_progress()`` false, raises the barrier for ITS installer and
spawns it; the stale watcher then wakes, lowers the barrier, and the
second installer runs with task submits admitted: the daemon restart it
ends with kills them mid-run, which is what the barrier exists to prevent.

The fix: the watcher lowers the barrier only while no installer is
being spawned or running (``_update_in_progress()``), as the idle
poller's cancellation path already did.

The daemon is real (local transport, fake PyPI endpoint, a stub
``install.sh`` that blocks on a release file); the admitted run uses a
model name that is not configured, so ``_run_task`` exits by itself
after registering the run.  Nothing is patched.  The second update is
started by calling the daemon's own ``_handle_run_update`` from the test
coroutine, which shares the event loop: that is the only way to land in
the 0.2 s gap deterministically (a message over the socket would add a
loop hop the stale watcher can win), and it is exactly the call the
``runUpdate`` command and the idle poller make.
"""

from __future__ import annotations

import asyncio

import kiss.server.agent_state as agent_state
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.server.pause import Pause, any_call
from kiss.tests.server.test_audit0924_runpath_update_barrier import _UpdateBarrierTestBase


class TestStaleWatcherLeavesBarrierToNextInstaller(_UpdateBarrierTestBase):
    """The barrier stays up for installer B although installer A's watcher wakes under it."""

    TAB = "tab-a1017-barrier"

    async def test_stale_watcher_keeps_the_barrier_of_the_next_installer(self) -> None:
        reader, writer = await self._client()
        await self._wait_for_event(reader, "update_available")

        # Land in the gap: installer A has exited but its watcher, asleep
        # between two polls, has not seen it yet.  The watcher wins the
        # gap only when its 0.2 s timer fires within the few ms the exit
        # takes to reach us, so a handful of attempts always finds one.
        for _attempt in range(20):
            await self._send(writer, {"type": "runUpdate"})
            await self._wait_until(self._installer_running, "installer A to be running")
            self.assertTrue(self._barrier_up())
            proc_a = self.server._update_proc
            watcher_a = self.server._update_watch_task
            assert proc_a is not None and watcher_a is not None
            self.release.write_text("")
            await asyncio.to_thread(proc_a.wait, 5)
            self.release.unlink()  # the next installer blocks again
            # Not done is not enough: a watcher past its exit check has
            # already lowered the barrier (in the same loop step) and only
            # awaits the problems notice.  Barrier still up = no verdict yet.
            if not watcher_a.done() and self._barrier_up():
                break
            await asyncio.wait_for(watcher_a, 5)
            self.assertFalse(self._barrier_up())
        else:
            self.fail("installer A's watcher noticed every exit before the test did")

        # No await between the ``not done()`` check and this call: the
        # handler raises the barrier for installer B before the stale
        # watcher can run.  The watcher then wakes during or after B's
        # spawn and must leave the barrier alone.
        await self.server._handle_run_update("")
        await self._wait_until(self._installer_running, "installer B to be running")
        await asyncio.wait_for(watcher_a, 5)
        self.assertTrue(self._barrier_up())
        await self._run_and_expect(reader, writer, "started during update B", admitted=False)

        # B exits: its own watcher lowers the barrier and runs are admitted.
        self.release.write_text("")
        await self._wait_until(lambda: not self._barrier_up(), "the barrier to drop")
        installer_b = self.server._update_proc
        assert installer_b is not None
        self.assertIsNotNone(installer_b.poll())
        await self._run_and_expect(reader, writer, "started after update B", admitted=True)


class TestSpawnLandingAfterShutdown(_UpdateBarrierTestBase):
    """A22-3 (audit 2026-11-07): a spawn that completes after ``stop_async`` starts no watcher.

    ``stop_async`` cancels the exit watcher that exists when it runs;
    an installer spawn still in the executor completed afterwards and
    its done-callback (``_update_spawned``) created a new
    ``_watch_update_exit`` task on the stopped server's loop, which
    polled the detached installer and broadcast through the stopped
    printer.  The executor thread is held at the entry of the real
    ``_spawn_update_script`` by a :class:`Pause` until ``stop_async`` has
    returned; nothing is replaced.
    """

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self._install_stub("#!/bin/bash\nexit 0\n")

    async def test_spawn_completing_after_stop_starts_no_watcher(self) -> None:
        with Pause(RemoteAccessServer._spawn_update_script.__code__, any_call) as held:
            handler = asyncio.ensure_future(self.server._handle_run_update(""))
            self.assertTrue(await asyncio.to_thread(held.paused.wait, 5), "the spawn never ran")
            self.assertTrue(self.server._update_starting)
            await self.server.stop_async()
            self.assertTrue(self.server._update_starting, "the spawn completed before the stop")
            held.release()
        self.assertFalse(held.expired, "the spawn's hold expired before the stop returned")
        try:
            await asyncio.wait_for(handler, 10)
            watcher = self.server._update_watch_task
            self.assertIsNotNone(self.server._update_proc, "the detached installer is kept")
            self.assertFalse(self.server._update_starting)
            self.assertIsNone(watcher, "an exit watcher was started on the stopped server")
            with agent_state.STATE_LOCK:
                self.assertFalse(self.server._agent_server._update_installing)
        finally:
            leaked = self.server._update_watch_task
            if leaked is not None:
                leaked.cancel()
                await asyncio.gather(leaked, return_exceptions=True)
