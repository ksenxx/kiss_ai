# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: the model picker of a registered machine.

The fixture of :mod:`kiss.tests.server.test_remote_machine_settings`: a
real local daemon, a real remote daemon registered as ``box``, a client
on the local connection.  The chat input's model picker shows the
machine the chat header's drop-down has picked:

* ``getModels`` stamped ``machine`` is answered by the machine's daemon
  -- its model list (its custom models too) and its default model --
  with the reply stamped ``machine`` and ``forwarded``;
* ``selectModel`` stamped ``machine`` is the machine's to record (its
  picker counts the pick, which a list asked at the same moment may
  not show yet) and changes no default model, neither the machine's
  nor this daemon's;
* a ``models`` reply echoes its ``getModels``' ``generation`` (the
  page's own, never the machine link's), so the page tells a reply
  asked before its latest pick;
* an unknown machine answers either with an empty ``models`` reply
  carrying the ``error``.
"""

from __future__ import annotations

import asyncio

from kiss.tests.server.test_remote_machine_settings import REPLY_SECONDS, RemoteMachineCase


class TestRemoteMachineModels(RemoteMachineCase):
    """The model picker's commands stamped ``machine`` are the machine's."""

    async def test_a_pick_is_the_machines_to_count_and_changes_no_default(self) -> None:
        # A model only box lists: one of its custom models.
        await self._ask_box(
            {"type": "saveMyModel", "name": "box-model", "endpoint": "http://box:1/v1"},
            "myModelsData",
        )
        listed = await self._ask_box({"type": "getModels"}, "models")
        self.assertEqual(listed.get("error", ""), "")
        self.assertEqual(listed["machine"], "box")
        self.assertIn("box-model", [m["name"] for m in listed["models"]])
        await self._send({"type": "getModels"})
        mine = await self._next("models", forwarded=False)
        self.assertNotIn("box-model", [m["name"] for m in mine["models"]])

        # The pick has no reply of its own, and reaches box on another connection than
        # the list is asked on: a list of box's counts it once box has, at once or a
        # moment later (its count waits for a turn at box's history).
        await self._send(
            {"type": "selectModel", "model": "box-model", "tabId": "t1", "machine": "box"},
        )
        async with asyncio.timeout(REPLY_SECONDS):
            while True:
                again = await self._ask_box({"type": "getModels"}, "models")
                uses = {m["name"]: m["uses"] for m in again["models"]}["box-model"]
                if uses:
                    break
                await asyncio.sleep(0.05)
        self.assertEqual(uses, 1)
        self.assertEqual(again["selected"], listed["selected"])
        await self._send({"type": "getModels"})
        after = await self._next("models", forwarded=False)
        self.assertEqual(after["selected"], mine["selected"])
        self.assertEqual(after["models"], mine["models"])

    async def test_a_reply_echoes_the_pages_generation(self) -> None:
        box = await self._ask_box({"type": "getModels", "generation": 9}, "models")
        self.assertEqual(box.get("error", ""), "")
        self.assertEqual(box["generation"], 9)
        await self._send({"type": "getModels", "generation": 7})
        mine = await self._next("models", forwarded=False)
        self.assertEqual(mine["generation"], 7)
        # Unnumbered (another client): the reply carries none.
        await self._send({"type": "getModels"})
        plain = await self._next("models", forwarded=False)
        self.assertNotIn("generation", plain)

    async def test_an_unknown_machine_answers_with_the_error(self) -> None:
        for cmd, generation in (
            ({"type": "getModels", "generation": 5}, 5),
            ({"type": "selectModel", "model": "box-model", "tabId": "t1"}, 0),
        ):
            await self._send({**cmd, "machine": "nowhere"})
            reply = await self._next("models", forwarded=True)
            self.assertEqual(reply["machine"], "nowhere")
            self.assertIn("no machine named 'nowhere'", reply["error"])
            self.assertEqual(reply["models"], [])
            self.assertEqual(reply["selected"], "")
            self.assertEqual(reply["generation"], generation)
