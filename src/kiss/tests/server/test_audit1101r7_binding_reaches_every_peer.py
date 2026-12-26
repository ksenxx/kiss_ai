# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-11-01 round 7: a tab's machine binding reaches every peer, before the tab's frames.

Under a 98-way parallel run a sub-agent tab's frames reached a client
before the tab's binding (``KeyError: 'tabMachine'`` in a test that
read both).  Two windows in :mod:`kiss.server.remote_tabs` allowed it:

* ``_resume`` made the sub-agent tab one of its parent's stream
  (``tab_ids.add``) and announced the binding only after releasing the
  locks; a frame of the tab already on the stream (the
  ``replay_deferred`` offer of a sub-agent, which a history click's
  replay sends to every window after the parent's) was relayed in
  between.  The binding is now delivered under the stream's lock,
  with the join.
* ``tabMachine`` was a tab-stamped copy, withheld from a local peer
  that had addressed only other tabs (``_local_clients_for_tab``): a
  sub-agent tab adopted by the parent's replay announced its binding
  before the client ever addressed it, so the client never got it, and
  its own resume re-announced only after the tab's frames could reach
  it.  A binding is now a registry event, delivered to every client as
  ``new_tab`` and ``subagentDone`` are.

The first window is timing (the probe that widened it failed 4 of 5
runs on the old code, none on the new); the second is deterministic
and pinned here.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from kiss.tests.local_ws import open_local_connection
from kiss.tests.server.remote_tabs_probe import machine_of
from kiss.tests.server.test_remote_tabs import RemoteTabsHarness, _FinishingModel


class TestBindingReachesEveryPeer(RemoteTabsHarness):
    """A ``tabMachine`` is not narrowed to the peers that addressed the tab."""

    async def test_a_binding_reaches_a_peer_that_addressed_only_other_tabs(self) -> None:
        """A second local peer, busy with its own tab, still learns a tab bound by this one."""
        reader, writer = await open_local_connection(self.server)
        try:
            writer.write(
                json.dumps({"type": "openTab", "tabId": "tab-other", "title": "other"}).encode()
                + b"\n",
            )
            await writer.drain()
            async with asyncio.timeout(30.0):  # the snapshot that has the opened tab
                while True:
                    told: dict[str, Any] = json.loads((await reader.readline()).decode())
                    if told.get("type") == "tabs_state" and "tab-other" in {
                        t["tabId"] for t in told["tabs"]
                    }:
                        break
            await self._submit("tab-p", "Say hello", "box")
            await self._run_until_idle("tab-p")
            try:
                async with asyncio.timeout(30.0):
                    while True:
                        msg: dict[str, Any] = json.loads((await reader.readline()).decode())
                        if msg.get("type") == "tabMachine" and msg.get("tabId") == "tab-p":
                            break
            except TimeoutError:
                self.fail("the binding of tab-p never reached the peer busy with tab-other")
            self.assertEqual(msg["machine"], "box")
        finally:
            writer.close()
            await writer.wait_closed()

    async def test_a_sub_agent_tab_adopted_by_the_parents_replay_is_bound_before_its_frames(
        self,
    ) -> None:
        """A history click's replay announces a running sub-agent's tab; its binding comes first.

        The clicking peer never addressed the sub-agent tab: the binding
        must reach it all the same, ahead of the ``openSubagentTab``
        that adopts the tab onto the parent's stream.
        """
        tab = "tab-click"
        seen: list[tuple[str, str]] = []
        try:
            # From the submit on, all of it runs below the 120 s fan-out hold, which
            # starts after the submit.
            async with asyncio.timeout(100.0):
                child_task = (await self._fan_out("tab-p", hold=120.0))["task_id"]
                sub = f"{tab}__sub_{child_task}"
                await self._send({"type": "closeTab", "tabId": "tab-p"})
                while "tab-p" in {
                    t["tabId"] for t in (await self._until("tabs_state"))["tabs"]
                }:
                    pass  # an earlier snapshot, taken before the close
                await self._send({
                    "type": "openTab", "tabId": tab, "title": "Fan out to a sub-agent",
                })
                history = await self._ask({"type": "getHistory", "machine": "box"}, "history")
                row = next(
                    s for s in history["sessions"] if s["title"] == "Fan out to a sub-agent"
                )
                await self._send({
                    "type": "resumeSession", "id": row["id"], "taskId": row["task_id"],
                    "tabId": tab, "machine": "box", "title": row["title"],
                })
                while True:
                    msg = await self._next()
                    if msg.get("type") == "tabMachine" and msg.get("tabId") == sub:
                        seen.append(("tabMachine", str(msg.get("machine"))))
                    elif msg.get("type") == "openSubagentTab" and msg.get("tab_id") == sub:
                        seen.append(("openSubagentTab", ""))
                        break
        except TimeoutError:
            self.fail(f"the fan-out, close, history and replay outlasted 100 s: {seen}")
        self.assertFalse(_FinishingModel.sub_agent_expired, "the sub-agent's hold ran out")
        self.assertEqual(seen[0], ("tabMachine", "box"), seen)
        self.assertEqual(machine_of(self.server._server_api.remote_tabs, sub), "box")
