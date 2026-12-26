# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: the working directories of a registered machine.

A real local daemon and a real remote daemon (:mod:`kiss.tests.remote_daemon`)
registered as machine ``box``, and a client on the local connection:

* ``getMachineWorkDirs`` answers with the machine's working directory
  and the directories selected there so far (those that still exist);
* ``setWorkDir`` with ``machine`` makes the directory the machine's
  working directory -- persisted there, listed first there -- and
  leaves this daemon's own working directory alone (no
  ``workDirChanged`` here);
* ``listDir`` with ``machine`` lists the machine's folder, even from a
  local connection, with the reply stamped ``machine``;
* an unknown or unreachable machine answers with ``error`` on every
  one of them;
* ``getMachines`` notices a machine registered behind the daemon's
  back (``/machine add``, the CLI) without a ``refresh``.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import machines as mach
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.test_remote_machine_settings import RemoteMachineCase


class TestRemoteWorkDirs(RemoteMachineCase):
    """One local daemon, one remote daemon seeded with work dirs, one client."""

    def seed(self, root: Path) -> dict[str, Any]:
        """Give the box two folders in its work dir and a recent list of three."""
        self.box_other = root / "box-other"
        (self.box_work / "sub-a").mkdir()
        (self.box_work / "sub-b").mkdir()
        self.box_other.mkdir()
        now = time.time()
        return {
            "config": {
                "work_dir": str(self.box_work),
                "max_budget": 123.5,
                "recent_work_dirs": [
                    {"path": str(self.box_work), "ts": now},
                    {"path": str(self.box_other), "ts": now - 60},
                    {"path": str(root / "box-gone"), "ts": now - 120},
                ],
            },
        }

    def _remote_config(self) -> dict[str, Any]:
        text = (Path(self.tmpdir) / "remote-home" / "config.json").read_text(encoding="utf-8")
        config: dict[str, Any] = json.loads(text)
        return config

    async def test_get_machine_work_dirs_reports_the_machines_directories(self) -> None:
        reply = await self._ask({"type": "getMachineWorkDirs", "machine": "box"}, "machineWorkDirs")
        self.assertEqual(reply["error"], "")
        self.assertEqual(reply["machine"], "box")
        self.assertEqual(reply["workDir"], str(self.box_work))
        # Most recent first; the directory that no longer exists is left out.
        self.assertEqual(
            [row["path"] for row in reply["recentWorkDirs"]],
            [str(self.box_work), str(self.box_other)],
        )
        # The machine's configured default task budget, for the
        # Task Info line of a chat headed there (not this daemon's).
        self.assertEqual(reply["maxBudget"], 123.5)
        self.assertNotIn("set", reply)

    async def test_set_work_dir_with_machine_adopts_on_the_machine_only(self) -> None:
        reply = await self._ask({
            "type": "setWorkDir", "workDir": str(self.box_other), "machine": "box",
            "token": "workdir:7",
        }, "machineWorkDirs")
        self.assertEqual(reply["error"], "")
        self.assertTrue(reply["set"])
        # Audit 2026-12-13 (W4-1): the reply names the pick it answers, so
        # the page can tell it from the reply to another pick or a read.
        self.assertEqual(reply["token"], "workdir:7")
        self.assertEqual(reply["workDir"], str(self.box_other))
        self.assertEqual(
            [row["path"] for row in reply["recentWorkDirs"]],
            [str(self.box_other), str(self.box_work)],
        )
        # The machine persisted it; this daemon's own directory is untouched
        # and no client here was told to re-scope.
        self.assertEqual(self._remote_config()["work_dir"], str(self.box_other))
        self.assertNotIn("workDirChanged", [m.get("type") for m in self.skipped])
        config = await self._ask({"type": "getConfig"}, "configData")
        self.assertEqual(config["config"]["work_dir"], str(self.home_work))
        self.assertEqual(
            [row["path"] for row in config["config"]["recent_work_dirs"]],
            [str(self.home_work)],
        )
        # A later read agrees with the pick.
        again = await self._ask({"type": "getMachineWorkDirs", "machine": "box"}, "machineWorkDirs")
        self.assertEqual(again["workDir"], str(self.box_other))

    async def test_set_work_dir_without_machine_still_adopts_here(self) -> None:
        other = Path(self.tmpdir) / "home-other"
        other.mkdir()
        changed = await self._ask({"type": "setWorkDir", "workDir": str(other)}, "workDirChanged")
        self.assertEqual(changed["workDir"], str(other))
        self.assertEqual(self._remote_config()["work_dir"], str(self.box_work))

    async def test_list_dir_with_machine_lists_the_machines_folder(self) -> None:
        # The connection is a local peer, whose own listDir the
        # daemon drops: a machine's listing is answered all the same.
        reply = await self._ask({
            "type": "listDir", "path": str(self.box_work), "token": "picker:7",
            "machine": "box", "workDir": str(self.home_work), "tabId": "tab-1",
        }, "dirListing")
        self.assertEqual(reply.get("error", ""), "")
        self.assertEqual(reply["machine"], "box")
        self.assertEqual(reply["token"], "picker:7")
        self.assertEqual(reply["path"], str(self.box_work))
        self.assertEqual(
            sorted(e["name"] for e in reply["entries"] if e["isDir"]), ["sub-a", "sub-b"],
        )
        missing = await self._ask({
            "type": "listDir", "path": str(self.box_work / "nope"), "token": "workdir:3",
            "machine": "box",
        }, "dirListing")
        self.assertEqual(missing["machine"], "box")
        self.assertEqual(missing["token"], "workdir:3")
        self.assertTrue(missing["error"])

    async def test_unknown_machine_is_an_error(self) -> None:
        dirs = await self._ask({"type": "getMachineWorkDirs", "machine": "nope"}, "machineWorkDirs")
        self.assertIn("no machine named 'nope'", dirs["error"])
        self.assertEqual(dirs["workDir"], "")
        self.assertEqual(dirs["recentWorkDirs"], [])
        self.assertIsNone(dirs["maxBudget"])
        picked = await self._ask({
            "type": "setWorkDir", "workDir": str(self.box_other), "machine": "nope",
            "token": "workdir:8",
        }, "machineWorkDirs")
        self.assertIn("no machine named 'nope'", picked["error"])
        self.assertTrue(picked["set"])
        self.assertEqual(picked["token"], "workdir:8")
        self.assertEqual(self._remote_config()["work_dir"], str(self.box_work))
        listing = await self._ask({
            "type": "listDir", "path": str(self.box_work), "token": "picker:1", "machine": "nope",
        }, "dirListing")
        self.assertIn("no machine named 'nope'", listing["error"])
        self.assertEqual(listing["machine"], "nope")
        self.assertEqual(listing["token"], "picker:1")
        self.assertEqual(listing["entries"], [])

    async def test_unreachable_machine_is_an_error(self) -> None:
        self.remote.stop()
        dirs = await self._ask({"type": "getMachineWorkDirs", "machine": "box"}, "machineWorkDirs")
        self.assertTrue(dirs["error"])
        self.assertEqual(dirs["machine"], "box")
        listing = await self._ask({
            "type": "listDir", "path": str(self.box_work), "token": "picker:2", "machine": "box",
        }, "dirListing")
        self.assertTrue(listing["error"])
        self.assertEqual(listing["entries"], [])

    async def test_get_machines_notices_a_registry_change_without_refresh(self) -> None:
        await self._machines_listing(1, ["box"])
        # Registered behind the daemon's back, as `/machine add` or the
        # CLI does: the cached report is stale and is rebuilt.  (A second
        # daemon: a machine has one entry in the registry, whatever it is
        # named.)
        other = await asyncio.to_thread(
            start_remote_daemon, Path(self.tmpdir) / "remote2-home", password="pw-remote2",
        )
        self.addCleanup(other.stop)
        await asyncio.to_thread(mach.add_and_introduce, "box2", other.url, "pw-remote2")
        await self._machines_listing(2, ["box", "box2"])
        await asyncio.to_thread(mach.remove_and_tell, "box2")
        await self._machines_listing(3, ["box"])

    async def _machines_listing(self, generation: int, expected: list[str]) -> None:
        """Ask ``getMachines`` stamped *generation*; its reply must name *expected* machines.

        The daemon's registry watcher also pushes unsolicited ``machines``
        frames, and an earlier request's reply may land late: only the
        frame echoing *generation* is the answer.
        """
        await self._send({"type": "getMachines", "generation": generation})
        async with asyncio.timeout(60):
            while True:
                msg = await self._next("machines")
                if msg.get("generation") == generation:
                    break
        self.assertEqual(msg["action"], "")
        self.assertEqual([m["name"] for m in msg["machines"] if not m["local"]], expected)
