# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-11-01 V8 F1: a local chat resumed into a joined sub-agent tab leaves the stream.

A sub-agent tab of a run on machine ``box`` joined its parent's stream
(``resumeSession {taskId}``).  A ``resumeSession`` naming a LOCAL chat
(``chatId``) into that tab is handled here: the daemon replays the
local chat into it and publishes the tab with that chat.  The tab must
leave the machine's stream first, or the remote sub-agent's later
``result`` is relayed, stamped with the tab, into the local chat's
view, while the header's drop-down still names the machine.

A ``taskId``-only resume of a task the stream never saw still leaves a
sub-agent tab on its stream (``test_remote_tab_binding_sweep1030``):
that is the sub-agent tab's own fetch, not a chat click.

Audit 2026-11-04 V8: the tab that left must be gone for good.  The
remote sub-agent's ``subagentDone`` names the tab (the stream had
kept the task it was derived from), and the webapp closes the tab it
names: the local chat vanished from every surface.  And a frame of the
tab the relay thread had already found eligible (the remote's replay
of the sub-agent's transcript, held between the relay's two lock
holds) was delivered after the tab left and after the local chat's
replay, replacing it on screen.  The same for the sub-agent's
``subagentDone``, a global frame naming the tab in ``tab_id``: found
to be the stream's, then held, it closed the tab the local chat had
taken meanwhile.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import sys
import threading
from collections.abc import Callable
from types import CodeType
from typing import Any

from kiss.agents.sorcar import persistence
from kiss.server.remote_tabs import RemoteTab
from kiss.tests.server.remote_tabs_probe import machine_of
from kiss.tests.server.test_remote_tabs import (
    RemoteTabsHarness,
    _FinishingModel,
    _frames_of,
    _frames_to,
)

_HELD = 20.0
"""Seconds a wait made under a 60 s hold (the sub-agent's model call, a relay) may take."""


def _is_frame_of(kind: str, tab_id: str, msg: dict[str, Any]) -> bool:
    """Whether *msg* is a *kind* frame of the tab *tab_id*, however the frame names its tab."""
    return msg.get("type") == kind and tab_id in (msg.get("tabId"), msg.get("tab_id"))


class _HoldBetweenLockHolds:
    """Hold the thread relaying a *kind* frame of *tab_id* between the two lock holds.

    A ``sys.monitoring`` tool of its own, told of the lines and returns
    of the real :meth:`RemoteTab._relay_frame` (nothing is replaced, and
    no thread's own tracer is touched), as
    :class:`kiss.tests.server.pause.Pause`: the relay thread is held
    at the line of the second ``with self.lock:``, after the frame's
    eligibility was decided and the lock released, so a local resume
    of the tab lands inside that window for sure.  A ``subagentDone``
    that ends one of the stream's tabs leaves in that window for the
    owner's locks (:meth:`RemoteTabs.end_sub_tab`), and is held at
    that call.  ``held`` is set once the thread is held, ``passed``
    once it returned, and ``expired`` once the hold ended after 60
    seconds without a release.
    """

    _TOOL = 4  # a ``sys.monitoring`` id of its own (``kiss.tests.server.pause``: 3)
    _EVENTS = sys.monitoring.events.LINE | sys.monitoring.events.PY_RETURN

    def __init__(self, tab_id: str, kind: str = "task_events") -> None:
        self._tab_id = tab_id
        self._kind = kind
        self._code = RemoteTab._relay_frame.__code__
        lines, first = inspect.getsourcelines(RemoteTab._relay_frame)
        at = "self._owner.end_sub_tab(" if kind == "subagentDone" else "with self.lock:"
        self._line = [first + i for i, s in enumerate(lines) if s.strip().startswith(at)][-1]
        self._holder: int | None = None  # the ident of the held thread
        self.held = threading.Event()
        self.passed = threading.Event()
        self.expired = False
        self._go = threading.Event()

    def __enter__(self) -> _HoldBetweenLockHolds:
        mon = sys.monitoring
        mon.use_tool_id(self._TOOL, "kiss.tests hold a relay between its lock holds")
        mon.register_callback(self._TOOL, mon.events.LINE, self._on_line)
        mon.register_callback(self._TOOL, mon.events.PY_RETURN, self._on_return)
        mon.set_local_events(self._TOOL, self._code, self._EVENTS)
        return self

    def __exit__(self, *exc: object) -> None:
        mon = sys.monitoring
        mon.set_local_events(self._TOOL, self._code, 0)
        mon.register_callback(self._TOOL, mon.events.LINE, None)
        mon.register_callback(self._TOOL, mon.events.PY_RETURN, None)
        mon.free_tool_id(self._TOOL)
        self.release()

    def release(self) -> None:
        """Let the held thread go on."""
        self._go.set()

    def _on_line(self, code: CodeType, line: int) -> None:
        if line != self._line or self.held.is_set() or not self._relays_the_frame():
            return
        self._holder = threading.get_ident()
        self.held.set()
        self.expired = not self._go.wait(60)

    def _on_return(self, code: CodeType, offset: int, retval: object) -> None:
        if self._holder == threading.get_ident() and self._relays_the_frame():
            self.passed.set()

    def _relays_the_frame(self) -> bool:
        """Whether the monitored call (two frames up) relays a *kind* frame of the tab."""
        msg = sys._getframe(2).f_locals.get("msg") or {}
        return msg.get("type") == self._kind and self._tab_id in (
            msg.get("tabId"), msg.get("tab_id"),
        )


class TestLocalChatResumeLeavesTheStream(RemoteTabsHarness):
    """The remote child's output never reaches the tab that shows a local chat."""

    async def _local_takeover(
        self,
        child: str,
        hold: _HoldBetweenLockHolds,
        forbidden: Callable[[dict[str, Any]], bool],
    ) -> list[dict[str, Any]]:
        """Resume a local chat into *child* while *hold* holds the relay; return what leaked.

        The caller triggered the frame *hold* waits for.  Once its
        relay is held, a local chat is resumed into the tab, which
        leaves the stream (one wait, ended well within the hold), and
        the relay is released and waited out.  What it delivered was
        sent before the reply to a request made after its return, so
        the frames up to the reply of a ``getHistory`` made then hold
        every frame it let through: the *forbidden* ones among them are
        returned.
        """
        local_task, local_chat = persistence._add_task("ONLY LOCAL CHAT CONTENT")
        tabs = self.server._server_api.remote_tabs
        self.assertTrue(await asyncio.to_thread(hold.held.wait, 30), "the frame was never relayed")
        self.assertEqual(machine_of(tabs, child), "box", "the sub-agent tab joined the stream")
        await self._send({
            "type": "resumeSession", "taskId": local_task, "chatId": local_chat, "tabId": child,
        })
        async with asyncio.timeout(_HELD):
            local = await self._until("task_events", child)
        self.assertEqual(local.get("chat_id"), local_chat)
        self.assertEqual(machine_of(tabs, child), "", "the tab left the stream")
        hold.release()
        self.assertTrue(await asyncio.to_thread(hold.passed.wait, 30), "relay stuck")
        self.assertFalse(hold.expired, "the hold ended on its own, not on the release")
        await self._send({"type": "getHistory"})
        return [msg for msg in await _frames_to(self.reader, "history") if forbidden(msg)]

    async def test_local_chat_resume_unbinds_a_joined_sub_agent_tab(self) -> None:
        root = "root-for-local-takeover"
        spawned = await self._fan_out(root)
        remote_task = str(spawned["task_id"])
        child = f"{root}__sub_{remote_task}"
        await self._send({"type": "resumeSession", "taskId": remote_task, "tabId": child})
        # The sub-agent is held for 60 s: each wait made meanwhile has its own short deadline.
        async with asyncio.timeout(_HELD):
            await self._until("task_events", child)
        tabs = self.server._server_api.remote_tabs
        self.assertEqual(machine_of(tabs, child), "box", "the sub-agent tab joined the stream")

        local_task, local_chat = persistence._add_task("ONLY LOCAL CHAT CONTENT")
        persistence._save_task_result("<p>Only local result</p>", task_id=local_task)
        await self._send({
            "type": "resumeSession", "taskId": local_task, "chatId": local_chat, "tabId": child,
        })
        async with asyncio.timeout(_HELD):
            frames = await _frames_to(self.reader, "task_events", child)
        self.assertEqual(frames[-1].get("chat_id"), local_chat)
        # The binding is told gone before the transcript, as a bound
        # tab's unbinding is: the drop-down shows this machine.
        self.assertIn(
            {"type": "tabMachine", "tabId": child, "machine": ""},
            [{k: m.get(k) for k in ("type", "tabId", "machine")} for m in frames],
        )
        self.assertEqual(machine_of(tabs, child), "")
        self.assertEqual(machine_of(tabs, root), "box", "the parent stays bound")
        self.assertNotIn(child, tabs._tabs[root].tab_ids)

        # The remote sub-agent finishes: its result is the machine's
        # chat's, not the local chat's, and its ``subagentDone`` (which
        # closes the tab it names on every surface) is not the local
        # chat's tab's either.  The parent's run ends after it.
        _FinishingModel.released.set()
        leaked: list[dict[str, Any]] = []
        async for msg in _frames_of(self.reader):
            if msg.get("tabId") == child and msg.get("type") in ("result", "status"):
                leaked.append(msg)
            if msg.get("type") == "subagentDone" and msg.get("tab_id") == child:
                leaked.append(msg)
            if (
                msg.get("tabId") == root
                and msg.get("type") == "status"
                and not msg.get("running")
                and not msg.get("replayId")
            ):
                break
        else:
            raise AssertionError("the parent's run never ended")
        self.assertFalse(_FinishingModel.sub_agent_expired, "the sub-agent ended on its own")
        self.assertEqual(
            [m for m in leaked if str(m.get("taskId")) != local_task],
            [],
            "no frame of the remote sub-agent reached the local chat's tab",
        )

    async def test_frame_in_flight_is_dropped_once_the_tab_left_the_stream(self) -> None:
        root = "root-for-late-replay"
        spawned = await self._fan_out(root)
        remote_task = str(spawned["task_id"])
        child = f"{root}__sub_{remote_task}"
        with _HoldBetweenLockHolds(child) as hold:
            # The join's replay of the remote transcript is found
            # eligible, then held with the stream's lock released.
            await self._send({"type": "resumeSession", "taskId": remote_task, "tabId": child})
            stale = await self._local_takeover(
                child, hold, functools.partial(_is_frame_of, "task_events", child),
            )
        self.assertEqual(
            [str(m.get("task_id")) for m in stale],
            [],
            "the remote transcript reached the tab after the local chat's",
        )
        self.assertFalse(_FinishingModel.sub_agent_expired, "the sub-agent ended on its own")

    async def test_a_done_in_flight_cannot_close_the_tab_that_left_the_stream(self) -> None:
        root = "root-for-late-done"
        spawned = await self._fan_out(root)
        remote_task = str(spawned["task_id"])
        child = f"{root}__sub_{remote_task}"
        await self._send({"type": "resumeSession", "taskId": remote_task, "tabId": child})
        async with asyncio.timeout(_HELD):  # the sub-agent is held for 60 s
            await self._until("task_events", child)
        with _HoldBetweenLockHolds(child, "subagentDone") as hold:
            # The sub-agent's end is found to be the stream's to relay,
            # then held with the stream's lock released.
            _FinishingModel.released.set()
            stale = await self._local_takeover(
                child, hold, functools.partial(_is_frame_of, "subagentDone", child),
            )
        self.assertEqual(stale, [], "the sub-agent's end closed the tab the local chat had taken")
        self.assertFalse(_FinishingModel.sub_agent_expired, "the sub-agent ended on its own")


if __name__ == "__main__":
    import unittest

    unittest.main()
