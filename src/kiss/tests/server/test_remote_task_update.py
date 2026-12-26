# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: the task progress of a tab whose task runs on a machine.

A real local daemon, a real remote daemon ("box") answering a fake
OpenAI endpoint and a real local client (the harness of
:mod:`kiss.tests.server.test_remote_tabs`).  The Task Info line polls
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
  at once (``running: true``), and the next one is due two minutes
  after that one ended, the task having just started (the model answers the update while it holds
  the task's own call, so its endpoint serves calls side by side);
* an hour into the task an update (here a refreshed one, the task's
  row on the machine set back by that hour) is fresh for half an hour;
* the page's word about its screen (``visible``) is forwarded like the
  poll: the next update is due five minutes after the last while the
  tab's chat is on a screen, and thirty again once the last page that
  showed it has said that the chat left it, which the answer to that
  word already tells (the machine keeps the word of each page of this
  daemon apart);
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
dropped while its predecessor waits on the machine, a refresh and the
page's word about its screen never) is
:mod:`kiss.tests.server.test_audit1018_panel_forward_dedup`.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from http.server import ThreadingHTTPServer
from typing import Any

from kiss.tests.local_ws import open_local_connection
from kiss.tests.server.test_remote_tabs import SUMMARY, RemoteTabsHarness, _FinishingModel


class TestRemoteTaskUpdate(RemoteTabsHarness):
    """``getTaskUpdate`` of a tab bound to "box"."""

    model_server_class = ThreadingHTTPServer

    async def _ended(self, tab: str, reply: dict[str, Any]) -> dict[str, Any]:
        """Poll box until the update run *reply* tells of has ended; return that poll's reply."""
        async with asyncio.timeout(90):
            while reply["running"]:
                await asyncio.sleep(0.1)
                reply = await self._ask({
                    "type": "getTaskUpdate", "tabId": tab, "token": "t1", "machine": "box",
                }, "taskUpdate")
        return reply

    async def test_poll_of_a_bound_tab_is_answered_by_its_machine(self) -> None:
        tab = "tab-upd"
        # The root task on box keeps running: its sub-agent's call is held
        # until the release below.
        await self._fan_out(tab, hold=180.0)
        try:
            # The model holds its second call, the sub-agent's: the call of
            # the update that the task's first poll starts must come after it.
            self.assertTrue(await asyncio.to_thread(_FinishingModel.sub_agent_held.wait, 60))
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
            # held one; the next automatic update is due two minutes later
            # (whole milliseconds): the task has just started.
            done = await self._ended(tab, reply)
            self.assertEqual((done["content"], done["error"]), (SUMMARY, ""))
            self.assertLessEqual(abs(done["dueAt"] - done["updatedAt"] - 2 * 60_000), 1)

            # An hour into the task (its row on box says so from here on)
            # an update, here one the refresh button asks for, is fresh
            # for as long as the screens allow: half an hour on none.
            box_db = sqlite3.connect(self.remote.home / "history.db", timeout=30)
            self.addCleanup(box_db.close)
            with box_db:
                box_db.execute(
                    "UPDATE task_history SET start_ts = ? WHERE id = ?",
                    (int((time.time() - 3600) * 1000), done["taskId"]),
                )
            again = await self._ask({
                "type": "getTaskUpdate", "tabId": tab, "token": "t1", "refresh": True,
                "machine": "box",
            }, "taskUpdate")
            self.assertTrue(again["running"], again)
            done = await self._ended(tab, again)
            self.assertEqual((done["content"], done["error"]), (SUMMARY, ""))
            self.assertEqual(done["dueAt"] - done["updatedAt"], 30 * 60_000)

            # The page says that the tab's chat is on its screen: box, told
            # so, holds the update fresh for five minutes only.  Told that
            # the chat has left the screen, it holds it for the half hour
            # again, as the next poll shows.
            seen = await self._ask({
                "type": "getTaskUpdate", "tabId": tab, "token": "t1", "visible": True,
                "machine": "box",
            }, "taskUpdate")
            self.assertEqual(seen["dueAt"] - seen["updatedAt"], 5 * 60_000)
            # A second page of this daemon shows the chat as well, and
            # leaves it.  Box gets every page's word over this daemon's
            # one link, and still holds the first page's.
            reader, writer = await open_local_connection(self.server)
            self.addCleanup(writer.close)
            parted: dict[str, Any] = {}
            for visible in (True, False):
                word = {"type": "getTaskUpdate", "tabId": tab, "visible": visible, "machine": "box"}
                writer.write(json.dumps(word).encode("utf-8") + b"\n")
                await writer.drain()
                parted = {}
                async with asyncio.timeout(90):  # the answer, however many frames come first
                    while parted.get("type") != "taskUpdate":
                        line = await reader.readline()
                        assert line, "the second page's connection closed"
                        parted = json.loads(line)
            self.assertEqual(parted["dueAt"] - parted["updatedAt"], 5 * 60_000)
            still = await self._ask({
                "type": "getTaskUpdate", "tabId": tab, "token": "t1", "machine": "box",
            }, "taskUpdate")
            self.assertEqual(still["dueAt"] - still["updatedAt"], 5 * 60_000)
            # The chat leaves the last screen: the answer to that word
            # says the half hour already.
            left = await self._ask({
                "type": "getTaskUpdate", "tabId": tab, "visible": False, "machine": "box",
            }, "taskUpdate")
            self.assertEqual(left["dueAt"] - left["updatedAt"], 30 * 60_000)
            unseen = await self._ask({
                "type": "getTaskUpdate", "tabId": tab, "token": "t1", "machine": "box",
            }, "taskUpdate")
            self.assertEqual(unseen["dueAt"] - unseen["updatedAt"], 30 * 60_000)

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
