# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: the file links of a tab bound to a registered machine.

A real local daemon and a real remote daemon (:mod:`kiss.tests.remote_daemon`)
registered as machine ``box``, and a client on the local connection:

* a ``checkPaths`` stamped ``machine`` is answered by the machine's
  daemon against the machine's files (a file that exists only there
  is reported present, one that exists only here absent), with the
  ``pathsExist`` reply stamped ``machine`` and the ``tabId`` /
  ``workDir`` echoed;
* an ``openFile`` stamped ``machine`` (a click on such a link) answers
  with the machine's file content;
* a ``checkPaths`` without ``machine`` is answered here, so the same
  paths resolve the other way round;
* an unknown machine answers with a ``pathsExist`` carrying ``error``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kiss.tests.server.test_remote_machine_settings import RemoteMachineCase


class TestRemoteCheckPaths(RemoteMachineCase):
    """One local daemon, one remote daemon with a file of its own."""

    def seed(self, root: Path) -> dict[str, Any]:
        """Give the box and this daemon a file each."""
        (self.box_work / "box-file.txt").write_text("on the box\n", newline="\n")
        (self.home_work / "home-file.txt").write_text("at home\n", newline="\n")
        return {"config": {"work_dir": str(self.box_work)}}

    def _check(self, machine: str | None, work_dir: Path) -> dict[str, Any]:
        cmd: dict[str, Any] = {
            "type": "checkPaths", "paths": ["box-file.txt", "home-file.txt"],
            "workDir": str(work_dir), "tabId": "tab-box",
        }
        if machine is not None:
            cmd["machine"] = machine
        return cmd

    async def test_check_paths_of_a_bound_tab_are_the_machines(self) -> None:
        reply = await self._ask(self._check("box", self.box_work), "pathsExist")
        self.assertEqual(reply.get("error", ""), "")
        self.assertEqual(reply["machine"], "box")
        self.assertEqual(reply["tabId"], "tab-box")
        self.assertEqual(reply["workDir"], str(self.box_work))
        self.assertEqual(
            reply["results"], {"box-file.txt": True, "home-file.txt": False},
        )
        opened = await self._ask({
            "type": "openFile", "path": "box-file.txt", "workDir": str(self.box_work),
            "tabId": "tab-box", "machine": "box",
        }, "fileContent")
        self.assertEqual(opened.get("error", ""), "")
        self.assertEqual(opened["machine"], "box")
        self.assertEqual(opened["content"], "on the box\n")

    async def test_check_paths_without_a_machine_are_answered_here(self) -> None:
        reply = await self._ask(self._check(None, self.home_work), "pathsExist")
        self.assertNotIn("machine", reply)
        self.assertEqual(
            reply["results"], {"box-file.txt": False, "home-file.txt": True},
        )

    async def test_unknown_machine_answers_with_an_error(self) -> None:
        reply = await self._ask(self._check("nowhere", self.box_work), "pathsExist")
        self.assertEqual(reply["machine"], "nowhere")
        self.assertEqual(reply["tabId"], "tab-box")
        self.assertIn("no machine named 'nowhere'", reply["error"])
