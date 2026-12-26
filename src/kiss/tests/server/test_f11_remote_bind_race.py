# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: two concurrent re-binds of one tab to the same machine (F11).

``RemoteTabs._bind`` snapshotted the tab's stand-down counter
(``_unbinds``) and then detached the tab's old stream OUTSIDE the lock,
through ``_unbind``, which bumps that very counter for every bind in
flight.  Two binds of a tab bound to ``box`` that both name ``box2``
each bumped the counter once after both had taken their snapshot, so
each found it moved and stood down: neither bound the tab and both
commands vanished.  Now a bind detaches the old stream inside its first
critical section and snapshots the counter after that, so the loser of
the race finds the winner's stream and joins it.  Nor does the winner's
taking the tab over stand down a bind the daemon expects but whose
thread has not run (``expect_bind``): only a command's unbind does.

Three real daemons (the remote ones are registered as ``box`` and
``box2``: a machine has one entry in the registry, so a second name
needs a second daemon) and the local daemon's real ``RemoteTabs``.
The race is forced: the first bind to open its stream to ``box2`` is
held at the stream's construction (outside the lock) until the other
bind has registered its own, so the held one must join the winner.
"""

from __future__ import annotations

import asyncio
from functools import partial
from pathlib import Path
from typing import Any

from kiss.server.remote_tabs import RemoteTab
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.pause import Pause
from kiss.tests.server.remote_tabs_probe import machine_of
from kiss.tests.server.test_remote_tabs import RemoteTabsHarness


def _opens_stream_of(tab_id: str, frame_locals: dict[str, Any]) -> bool:
    """Pause matcher at ``RemoteTab.__init__``: a stream of the tab *tab_id*."""
    return bool(frame_locals.get("tab_id") == tab_id)


class TestConcurrentRebindsToOneMachine(RemoteTabsHarness):
    """Both binds end with the tab bound to the new machine; neither stands down."""

    async def test_both_binds_return_the_new_machines_stream(self) -> None:
        other = await asyncio.to_thread(
            start_remote_daemon, Path(self.tmpdir) / "remote2-home", password="pw-remote2",
        )
        self.addCleanup(other.stop)
        added = await self._ask({
            "type": "machineAction", "action": "add", "name": "box2",
            "address": other.url, "machinePassword": "pw-remote2",
        }, "machines")
        self.assertEqual(added["error"], "")
        remote_tabs = self.server._server_api.remote_tabs
        cmd = {"workDir": self.tmpdir}
        tab = "tab-rebind-race"
        first = await asyncio.to_thread(remote_tabs._bind, tab, "box", cmd, "first")
        assert first is not None
        self.assertEqual(machine_of(remote_tabs, tab), "box")
        # Each bind is expected before either thread runs, as dispatched commands' are.
        racing = [dict(cmd), dict(cmd)]
        for raced in racing:
            remote_tabs.expect_bind(tab, raced)
        jobs: list[asyncio.Future[Any]] = []
        try:
            with Pause(RemoteTab.__init__.__code__, partial(_opens_stream_of, tab)) as held:
                jobs = [
                    asyncio.ensure_future(asyncio.to_thread(
                        remote_tabs._bind, tab, "box2", raced, f"race {i}",
                    ))
                    for i, raced in enumerate(racing)
                ]
                self.assertTrue(
                    await asyncio.to_thread(held.paused.wait, 30),
                    "no bind opened a stream to box2",
                )
                # The other bind opens its own stream and registers it.
                done, _pending = await asyncio.wait(
                    jobs, timeout=60, return_when=asyncio.FIRST_COMPLETED,
                )
                self.assertEqual(len(done), 1, "the bind that was not held never returned")
                winner = done.pop().result()
                self.assertIsNotNone(winner, "the winning bind stood down")
                self.assertEqual(machine_of(remote_tabs, tab), "box2")
            # Released by the block's end: the held bind now finds the winner.
            async with asyncio.timeout(60):
                results = await asyncio.gather(*jobs)
            self.assertFalse(held.expired, "the held bind was released by the fail-safe")
            self.assertTrue(
                all(result is not None for result in results), f"a bind stood down: {results}",
            )
            self.assertIs(results[0], results[1], "the loser joined the winner's stream")
            self.assertIs(results[0], winner)
            self.assertTrue(first.retired, "the old stream was retired")
        finally:
            # Both jobs end (the Pause is released) before the tab is unbound.
            if jobs:
                await asyncio.wait(jobs, timeout=60)
            await asyncio.to_thread(remote_tabs._unbind, tab)
        self.assertEqual(machine_of(remote_tabs, tab), "")
        self.assertEqual(remote_tabs._unbinds, {})
        self.assertEqual(remote_tabs._connecting, {})
        self.assertEqual(remote_tabs._expected, {})
