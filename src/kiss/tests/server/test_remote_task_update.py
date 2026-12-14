# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: the task progress of a tab whose task runs on a machine.

A real local daemon, a real remote daemon ("box") answering a fake
OpenAI endpoint and a real local client (the harness of
:mod:`kiss.tests.server.test_remote_tabs`).  The task-info panel polls
``getTaskUpdate`` for the task running in the visible tab; a tab bound
to a registered machine runs its task there, so the page stamps the
poll ``machine`` and the daemon forwards it to that machine's daemon
(:func:`kiss.server.sidebar_panels.machine_task_update_reply`), which
owns the update.  Checked here:

* a poll stamped with the machine answers ``exists: true`` for the
  task running there (before the fix, only the local lookup ran and the
  progress stayed hidden for every remote task); the reply keeps the
  poll's ``tabId`` and ``token`` and is stamped ``machine``;
* the task's first poll has the machine's daemon run its first update
  at once (``running: true``), and the next one is due five minutes
  after that one ended (the model answers the update while it holds
  the task's own call, so its endpoint serves calls side by side);
* the full protocol round-trips: a poll naming the ``sig`` of the
  finished update is answered ``unchanged: true``;
* a poll without the stamp stays local and answers ``exists: false``
  (the local daemon runs no task in that tab), so the client's stamp is
  what shows the progress;
* a poll naming an unregistered machine is refused with an
  ``exists: false`` reply carrying ``tabId``, ``token`` and the error;
* a ``refresh: true`` poll (the panel's button) makes the machine's
  daemon run its update agent for the task again (``running: true``).

The bound on forwards in flight (a repeated timer poll of one tab is
dropped while its predecessor waits on the machine, a refresh never) is
:mod:`kiss.tests.server.test_audit1018_panel_forward_dedup`.
"""

from __future__ import annotations

import asyncio
import threading
from http.server import ThreadingHTTPServer

from kiss.tests.server.test_remote_tabs import SUMMARY, RemoteTabsHarness, _FinishingModel


class TestRemoteTaskUpdate(RemoteTabsHarness):
    """``getTaskUpdate`` of a tab bound to "box"."""

    model_server_class = ThreadingHTTPServer

    async def test_poll_of_a_bound_tab_is_answered_by_its_machine(self) -> None:
        tab = "tab-upd"
        _FinishingModel.released = threading.Event()
        # The root task on box keeps running: its sub-agent's call is held
        # until the release below.
        await self._fan_out(tab, hold=180.0)
        try:
            # The model holds its second call, the sub-agent's: the call of
            # the update that the task's first poll starts must come after it.
            async with asyncio.timeout(60):
                while _FinishingModel.calls < 2:
                    await asyncio.sleep(0.05)
            reply = await self._ask({
                "type": "getTaskUpdate", "tabId": tab, "token": "t1", "machine": "box",
            }, "taskUpdate")
            self.assertEqual(reply["machine"], "box")
            self.assertEqual(reply["tabId"], tab)
            self.assertEqual(reply["token"], "t1")
            self.assertEqual(reply["error"], "")
            self.assertTrue(reply["exists"], reply)
            self.assertTrue(reply["taskId"])
            self.assertTrue(reply["sig"])
            # The task's first poll: box runs its first update at once.
            self.assertTrue(reply["running"], reply)
            self.assertEqual((reply["updatedAt"], reply["dueAt"]), (0, 0))

            # The update's one model call is answered at once, beside the
            # held one; the next update is due five minutes after it ended.
            done = reply
            async with asyncio.timeout(90):
                while done["running"]:
                    await asyncio.sleep(0.1)
                    done = await self._ask({
                        "type": "getTaskUpdate", "tabId": tab, "token": "t1", "machine": "box",
                    }, "taskUpdate")
            self.assertEqual((done["content"], done["error"]), (SUMMARY, ""))
            self.assertAlmostEqual(done["dueAt"] - done["updatedAt"], 300_000, delta=1)

            again = await self._ask({
                "type": "getTaskUpdate", "tabId": tab, "token": "t2",
                "knownSig": done["sig"], "machine": "box",
            }, "taskUpdate")
            self.assertEqual(again["machine"], "box")
            self.assertEqual(again["token"], "t2")
            self.assertTrue(again["exists"])
            self.assertTrue(again.get("unchanged"), again)

            local = await self._ask({
                "type": "getTaskUpdate", "tabId": tab, "token": "t3",
            }, "taskUpdate")
            self.assertNotIn("machine", local)
            self.assertEqual(local["token"], "t3")
            self.assertFalse(local["exists"], "this daemon runs no task in the tab")

            unknown = await self._ask({
                "type": "getTaskUpdate", "tabId": tab, "token": "t4", "machine": "nowhere",
            }, "taskUpdate")
            self.assertEqual(unknown["machine"], "nowhere")
            self.assertEqual(unknown["tabId"], tab)
            self.assertEqual(unknown["token"], "t4")
            self.assertFalse(unknown["exists"])
            self.assertEqual(unknown["sig"], "")
            self.assertEqual(unknown["content"], "")
            self.assertIn("nowhere", unknown["error"])

            # The refresh button: the machine's daemon starts its update
            # agent for the task again and reports it running.
            forced = await self._ask({
                "type": "getTaskUpdate", "tabId": tab, "token": "t5", "refresh": True,
                "machine": "box",
            }, "taskUpdate")
            self.assertEqual(forced["machine"], "box")
            self.assertEqual(forced["token"], "t5")
            self.assertTrue(forced["exists"])
            self.assertTrue(forced["running"], forced)
        finally:
            _FinishingModel.released.set()
        await self._run_until_idle(tab)
