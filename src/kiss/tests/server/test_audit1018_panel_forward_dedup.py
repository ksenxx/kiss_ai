# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: subpanel forwards to a machine stay bounded (audit 2026-10-18).

A real local daemon, a real remote daemon registered as ``box``, and a
"black hole" machine ``hole`` whose port accepts the connection and
never answers (a host that drops packets; its entry holds a key, as
that of every machine that was added does, which is no daemon's: an
entry without a key is an older version's, which a link enrols before
it dials):

* a subpanel poll repeated while its predecessor is still waiting on
  the machine is dropped -- one reply per in-flight poll, so the
  executor threads the forwards hold stay bounded by the number of
  connections -- and the next poll after the reply is forwarded again;
* a list of the Skills subpanel asked again meanwhile is asked of the
  machine after the one in flight, the last of those waiting only: the
  list asked after an install or a delete is not the one from before it;
* a ``cronAction`` (a user's action) is never dropped;
* the daemon's stop does not wait for a forward still in flight.
"""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from functools import partial
from typing import Any

from kiss.agents.sorcar import machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.server.sidebar_panels import machine_task_update_reply
from kiss.tests.server.pause import Pause, Pauses
from kiss.tests.server.test_remote_machine_settings import RemoteMachineCase


def _token_is(token: str, frame_locals: dict[str, Any]) -> bool:
    """Hold the forward of the ``getTaskUpdate`` stamped *token*: a *matching* of ``Pause``."""
    return bool(frame_locals["cmd"].get("token") == token)


def _noted_token(token: str, called: threading.Event, frame_locals: dict[str, Any]) -> bool:
    """Note the forward of the ``getTaskUpdate`` stamped *token* and let it go on."""
    if _token_is(token, frame_locals):
        called.set()
    return False


def _noted_spawn(
    command: str, seen: list[bool], called: threading.Event, frame_locals: dict[str, Any],
) -> bool:
    """Note whether the daemon was closing when it dispatched *command*'s panel forward."""
    if frame_locals["key"][1] == command:
        seen.append(frame_locals["self"]._closing)
        called.set()
    return False


async def _cancellation_waits_for(called: threading.Event) -> None:
    """A background reply whose cancellation waits (10 s at most) for *called*.

    Put among the daemon's background replies, it holds its stop in
    ``cancel_background_replies`` until *called* is set.
    """
    try:
        await asyncio.Event().wait()
    finally:
        async with asyncio.timeout(10):
            while not called.is_set():
                await asyncio.sleep(0.01)


class TestPanelForwardDedup(RemoteMachineCase):
    """One forward in flight per (connection, poll, machine)."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        # Cleanups, each registered as its resource is acquired: unittest
        # skips the tear-down when the set-up fails.
        self.listener = socket.socket()
        self.addCleanup(self.listener.close)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(8)
        self.listener.settimeout(0.2)
        self.accepted: list[socket.socket] = []
        self.dialled = threading.Event()  # set at every connection the hole accepts
        self.stop_accepting = threading.Event()
        self.acceptor = threading.Thread(target=self._accept_forever, daemon=True)
        self.acceptor.start()
        self.addCleanup(self._stop_acceptor)
        hole = mach.Machine(
            name="hole", url=f"https://127.0.0.1:{self.listener.getsockname()[1]}",
            key=machine_channel.encoded(b"the key of no daemon"),
        )
        self.hole_cert = hole.cert_file()
        self.addCleanup(self.hole_cert.unlink, missing_ok=True)
        self.hole_cert.parent.mkdir(parents=True, exist_ok=True)
        (box,) = [m for m in mach.load_machines() if m.name == "box"]
        self.hole_cert.write_bytes(box.cert_file().read_bytes())
        mach.save_machines([box, hole])

    def _accept_forever(self) -> None:
        while not self.stop_accepting.is_set():
            try:
                self.accepted.append(self.listener.accept()[0])
            except TimeoutError:
                continue
            self.dialled.set()

    def _stop_acceptor(self) -> None:
        """End the accept loop, then close the connections it accepted."""
        self.stop_accepting.set()
        self.acceptor.join(5)
        self.assertFalse(self.acceptor.is_alive(), "the hole's accept loop did not end")
        for conn in self.accepted:
            conn.close()

    async def _forward_on_the_hole(self, command: str) -> asyncio.Task[None]:
        """Send *command* for ``hole``; return its forward's task once the hole was dialled."""
        self.dialled.clear()
        await self._send({"type": command, "machine": "hole"})
        self.assertTrue(await asyncio.to_thread(self.dialled.wait, 30), "the hole was not dialled")
        replies = self.server._server_api._panel_replies
        async with asyncio.timeout(10):
            while not (tasks := [t for k, t in replies.items() if k[1:] == (command, "hole")]):
                await asyncio.sleep(0.02)
        (task,) = tasks
        self.assertFalse(task.done())
        return task

    async def _hole_replies(self, reply_type: str, within: float) -> list[dict[str, object]]:
        """The forwarded *reply_type* replies for ``hole`` arriving within *within* seconds."""
        replies: list[dict[str, object]] = []
        deadline = time.monotonic() + within
        while True:
            try:
                reply = await asyncio.wait_for(
                    self._next(reply_type, forwarded=True), max(0.01, deadline - time.monotonic()),
                )
            except TimeoutError:
                return replies
            if reply["machine"] == "hole":
                replies.append(reply)

    async def test_a_repeated_poll_waits_for_the_one_in_flight(self) -> None:
        for _ in range(3):
            await self._send({"type": "getSpendReport", "machine": "hole"})
        # The first poll's dial gives up after REQUEST_TIMEOUT; its reply
        # is the one answer, the two repeats were dropped (without the
        # de-dup they queue on the link and answer right behind it).
        replies = await self._hole_replies("spendReport", mach.REQUEST_TIMEOUT + 6)
        self.assertEqual(len(replies), 1, replies)
        self.assertIn("unreachable", str(replies[0]["error"]))
        # Answered: the next poll is forwarded again (the machine is backed off).
        started = time.monotonic()
        again = await self._ask({"type": "getSpendReport", "machine": "hole"}, "spendReport")
        self.assertLess(time.monotonic() - started, 3.0)
        self.assertEqual(again["machine"], "hole")
        self.assertIn("unreachable", again["error"])

    async def test_a_repeated_skills_panel_list_is_asked_again_after_the_one_in_flight(
        self,
    ) -> None:
        for _ in range(3):
            await self._send({"type": "getPackages", "kind": "plugin", "machine": "hole"})
        # The first waits on the hole until its dial gives up.  The third is asked once
        # that one is answered (and refused at once, the machine being backed off); the
        # second, which the third superseded while both waited, is not asked at all.
        replies = await self._hole_replies("packages", mach.REQUEST_TIMEOUT + 6)
        self.assertEqual(len(replies), 2, replies)
        for reply in replies:
            self.assertEqual((reply["kind"], reply["packages"]), ("plugin", []))
            self.assertIn("unreachable", str(reply["error"]))

    async def test_cron_actions_are_never_dropped(self) -> None:
        for name in ("box one", "box two"):
            await self._send({
                "type": "cronAction", "action": "create", "name": name, "machine": "box",
                "schedule": "every 1d", "what": f"echo {name}", "kind": "command",
            })
        first = await self._next("cronJobs", forwarded=True)
        second = await self._next("cronJobs", forwarded=True)
        self.assertEqual((first.get("error", ""), second.get("error", "")), ("", ""))
        names = [j["name"] for j in second["jobs"]]
        self.assertIn("box one", names)
        self.assertIn("box two", names)

    async def test_task_update_polls_dedup_per_tab_and_refreshes_pass(self) -> None:
        # Two timer polls of tab A, one of tab B, A's refresh and the
        # page's word that A's chat has left its screen, all
        # while the first waits on the hole: the repeat of A's timer
        # poll is the one dropped.  B (another tab running there, the
        # user switched to it) is polled at once, and the refresh (the
        # panel's button) and the word (said once) are never dropped.
        for tab, token, refresh in (("A", "a1", False), ("A", "a2", False),
                                    ("B", "b1", False), ("A", "a3", True)):
            await self._send({
                "type": "getTaskUpdate", "tabId": tab, "token": token,
                "refresh": refresh, "machine": "hole",
            })
        await self._send({
            "type": "getTaskUpdate", "tabId": "A", "token": "a4", "visible": False,
            "machine": "hole",
        })
        replies: list[dict[str, object]] = []
        deadline = time.monotonic() + mach.REQUEST_TIMEOUT + 6
        while time.monotonic() < deadline:
            try:
                replies.append(await asyncio.wait_for(
                    self._next("taskUpdate"), deadline - time.monotonic(),
                ))
            except TimeoutError:
                break
        self.assertEqual(sorted(str(r["token"]) for r in replies), ["a1", "a3", "a4", "b1"])
        # The first dial gives the machine up as unreachable; those
        # that waited behind it on the link are refused as busy.
        for reply in replies:
            self.assertEqual(reply["tabId"], "A" if reply["token"] != "b1" else "B")
            self.assertFalse(reply["exists"])
            self.assertRegex(str(reply["error"]), "unreachable|busy")

    async def test_a_chat_said_on_screen_is_not_overtaken_by_its_leaving(self) -> None:
        # The page's word that tab A's chat is on its screen is held on
        # its way to box: the word that it left, said after it, waits.
        left = threading.Event()
        on_screen = Pause(machine_task_update_reply.__code__, partial(_token_is, "on"))
        noting = Pause(machine_task_update_reply.__code__, partial(_noted_token, "left", left))
        with Pauses(on_screen, noting):
            for token, visible in (("on", True), ("left", False)):
                await self._send({
                    "type": "getTaskUpdate", "tabId": "A", "token": token,
                    "visible": visible, "machine": "box",
                })
            self.assertTrue(await asyncio.to_thread(on_screen.paused.wait, 30))
            self.assertFalse(await asyncio.to_thread(left.wait, 1.0), "overtaken")
            on_screen.release()
            tokens = [str((await self._next("taskUpdate"))["token"]) for _ in range(2)]
        self.assertTrue(left.is_set())
        self.assertEqual(tokens, ["on", "left"])

    async def test_stop_does_not_wait_for_a_forward_in_flight(self) -> None:
        pending = await self._forward_on_the_hole("getSpendReport")
        api = self.server._server_api
        started = time.monotonic()
        await self.server.stop_async()
        self.assertLess(time.monotonic() - started, mach.REQUEST_TIMEOUT - 1)
        self.assertTrue(pending.cancelled())
        self.assertEqual(api._background_replies, set())

    async def test_a_poll_received_during_the_stop_spawns_no_reply(self) -> None:
        pending = await self._forward_on_the_hole("getSpendReport")
        api = self.server._server_api
        # A frame arriving while the stop awaits the cancelled replies:
        # the done callback of the reply being cancelled sends it, and a
        # reply of the test's own holds the stop there until the daemon
        # has dispatched it.
        closing_at_dispatch: list[bool] = []
        dispatched = threading.Event()
        gate = asyncio.create_task(_cancellation_waits_for(dispatched))
        api._background_replies.add(gate)
        gate.add_done_callback(api._background_replies.discard)

        def send_at_cancellation(task: asyncio.Task[None]) -> None:
            if task.cancelled():
                self.writer.write(b'{"type":"getRecommendations","machine":"hole"}\n')

        pending.add_done_callback(send_at_cancellation)
        noting = Pause(
            api._spawn_panel_reply.__code__,
            partial(_noted_spawn, "getRecommendations", closing_at_dispatch, dispatched),
        )
        with noting:
            await self.server.stop_async()
        self.assertTrue(pending.cancelled())
        self.assertEqual(closing_at_dispatch, [True], "dispatched during the stop")
        self.assertEqual(api._background_replies, set())
        self.assertEqual(api._panel_replies, {})
