# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: a finished task's replay settles the tab as idle.

A replay of a finished task (a history row with nothing live attached)
used to carry no ``status`` at all, so the chat page kept whatever
running flag the tab had.  A tab that saw its task's ``running:true``,
lost its connection and missed the task's end got the finished
transcript on reconnect while still marked running: it kept a Stop
button and landed at the end of the transcript instead of on its task
panel (``main.js`` ``landOpenedTranscript`` lands a running tab at the
end, a finished one on its task panel).

``AgentServer._replay_session`` now sends ``status running:false``
BEFORE the ``task_events`` of a finished task
(:meth:`AgentServer._broadcast_replay_status`), scoped like the
transcript; a tab that meanwhile owns a live run of its own gets its
``running:true`` re-asserted instead.

A chat that is asked for its transcript and has none is answered with
the status alone, and that status says so (``latestTaskId: ""``): the
chat page keeps a restored chat blank until the daemon has said
whether it has a task (``main.js`` ``showTasklessChat``), and waited
for a transcript that never came.

A ``ready`` settles the tabs that have no replay too: its answer tells
the connecting client the run state of every tab on no chat
(``RemoteTabs.replay_bindings``).  That status is decided in the
``_state_lock`` section that reads the registry, so it never follows
the ``running:true`` of a history click that made the tab a viewer of
a running chat meanwhile.

The first class drives a real :class:`RemoteAccessServer` over real
``wss://`` connections (the harness of ``test_web_server_tab_mirroring``);
the last drives :class:`AgentServer` in-process with a real registered
:class:`AgentState`, the only way to hold a tab busy without an LLM.
"""

from __future__ import annotations

import asyncio
import json
import linecache
import shutil
import sys
import tempfile
import threading
import time
import unittest
from functools import partial
from typing import Any

from websockets.asyncio.client import ClientConnection

import kiss.agents.sorcar.persistence as th
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.server import AgentServer
from kiss.tests.conftest import wait_for
from kiss.tests.server.conftest import (
    clear_agent_states,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.pause import Pause, Pauses
from kiss.tests.server.test_web_server_tab_mirroring import TabMirroringBase

_TAB = "tab-a"


def _of_tab(frame_locals: dict[str, Any]) -> bool:
    """Match a call for the tab: a *matching* of :class:`Pause`."""
    return bool(frame_locals["tab_id"] == _TAB)


def _ready_status_of_tab(frame_locals: dict[str, Any]) -> bool:
    """Match the tab's status in a ``ready``'s answer (scoped to its connection)."""
    return _of_tab(frame_locals) and "connId" in frame_locals["replay_scope"]


def _click_of_tab(threads: list[threading.Thread], frame_locals: dict[str, Any]) -> bool:
    """Match the tab's replay, noting its thread: a *matching* of :class:`Pause`."""
    if _of_tab(frame_locals):
        threads.append(threading.current_thread())
        return True
    return False


def _waits_for_state_lock(thread: threading.Thread) -> bool:
    """Return whether *thread* stands at a ``with`` of the daemon's state lock.

    The lock is a C ``RLock``: a thread blocked acquiring it stays on the
    ``with`` line of its innermost Python frame.
    """
    frame = sys._current_frames().get(thread.ident or 0)
    if frame is None:
        return False
    line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
    return line.startswith("with ") and ("_state_lock" in line or "STATE_LOCK" in line)


class TestReplayFinishedTaskSettlesStatus(TabMirroringBase):
    """``status running:false`` precedes a finished task's transcript.

    And the idle status of a ``ready`` never follows a replay's ``running:true``.
    """

    async def _frames_until_replay(
        self, ws: ClientConnection, timeout: float = 8.0,
    ) -> list[dict[str, Any]]:
        """Return the ``status``/``task_events`` frames of the tab up to its replay.

        Collection stops at the first ``task_events`` of the tab (it is
        included) or at *timeout*, whichever comes first.
        """
        got: list[dict[str, Any]] = []
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return got
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            except TimeoutError:
                return got
            ev = json.loads(raw)
            if ev.get("tabId") != _TAB or ev.get("type") not in ("status", "task_events"):
                continue
            got.append(dict(ev))
            if ev["type"] == "task_events":
                return got

    def _assert_idle_then_transcript(
        self, frames: list[dict[str, Any]], task_id: str, label: str,
    ) -> None:
        """*frames* must be exactly ``status running:false`` then the transcript."""
        self.assertEqual(
            [f["type"] for f in frames], ["status", "task_events"],
            label + ": frames " + str([f["type"] for f in frames]),
        )
        self.assertIs(frames[0]["running"], False, label + ": the status is idle")
        self.assertEqual(str(frames[1]["task_id"]), task_id, label + ": wrong task")

    async def _ready_answered(self, ws: ClientConnection) -> None:
        """Send *ws*'s ``ready`` and wait until the daemon has answered it.

        The answer tells the client the run state of every tab on no
        chat (``RemoteTabs.replay_bindings``): a tab opened while the
        handshake is under way gets a ``status`` of its own from it,
        next to a replay's.  A connection's commands are handled one
        after another, so the ``pong`` follows the whole answer.
        """
        await self._ready(ws)
        await self._send(ws, {"type": "ping"})
        self.assertIsNotNone(await self._wait_for_event(ws, "pong", timeout=30.0))

    async def _open_tab(self, ws: ClientConnection) -> None:
        """Open the tab on *ws* and wait for its registry snapshot."""
        await self._send(ws, {"type": "openTab", "tabId": _TAB, "title": "new chat"})
        self.assertIsNotNone(await self._wait_for_snapshot_with(ws, present={_TAB}))

    async def _says_no_transcript(self, ws: ClientConnection, label: str) -> None:
        """The next ``status`` of the tab on *ws* is idle and names no latest task."""
        while True:
            ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
            if ev.get("tabId") == _TAB and ev.get("type") == "status":
                break
        self.assertEqual((ev["running"], ev.get("latestTaskId")), (False, ""), label)

    async def test_the_answer_for_a_chat_with_no_transcript_says_so(self) -> None:
        """Only the status that answers for a chat with no transcript names no latest task.

        A history click is answered in every window, the page's own
        request for the transcript (its answer to a ``replay_deferred``
        offer) and a ``ready`` that names the tab in the asking window.
        The status that precedes a transcript says nothing of the
        chat's tasks.
        """
        ws_a = await self._connect_ok()
        ws_b = await self._connect_ok()
        await self._ready_answered(ws_a)
        await self._ready_answered(ws_b)
        await self._open_tab(ws_a)
        self.assertIsNotNone(await self._wait_for_snapshot_with(ws_b, present={_TAB}))
        empty = {"type": "resumeSession", "chatId": "chat-with-no-task", "tabId": _TAB}
        await self._send(ws_a, empty)
        await self._says_no_transcript(ws_a, "clicking window")
        await self._says_no_transcript(ws_b, "mirroring window")
        await self._send(ws_a, {**empty, "scoped": True, "lazy": True, "compact": True})
        await self._says_no_transcript(ws_a, "the page's own request")
        ws_c = await self._connect_ok()
        await self._ready(ws_c, tab_id=_TAB)
        await self._says_no_transcript(ws_c, "reconnecting window")
        task_id, chat_id = self._seed_chat("Finished task", [{"type": "prompt", "text": "p"}])
        await self._send(ws_a, {"type": "resumeSession", "chatId": chat_id, "tabId": _TAB})
        frames = await self._frames_until_replay(ws_a)
        self._assert_idle_then_transcript(frames, task_id, "a chat with a transcript")
        self.assertNotIn("latestTaskId", frames[0])

    async def test_history_click_sends_idle_status_before_transcript(self) -> None:
        """A user's resume (broadcast) settles the tab idle in every window."""
        task_id, chat_id = self._seed_chat("Finished task", [
            {"type": "prompt", "text": "the prompt"},
            {"type": "text", "text": "the answer"},
        ])
        ws_a = await self._connect_ok()
        ws_b = await self._connect_ok()
        await self._ready_answered(ws_a)
        await self._ready_answered(ws_b)
        await self._open_tab(ws_a)
        self.assertIsNotNone(await self._wait_for_snapshot_with(ws_b, present={_TAB}))
        await self._send(ws_a, {"type": "resumeSession", "chatId": chat_id, "tabId": _TAB})
        for label, ws in (("clicking window", ws_a), ("mirroring window", ws_b)):
            self._assert_idle_then_transcript(
                await self._frames_until_replay(ws), task_id, label,
            )

    async def test_ready_replay_idle_status_is_scoped_to_the_reconnecting_client(
        self,
    ) -> None:
        """A reconnect's replay carries the idle status to that client alone."""
        task_id, chat_id = self._seed_chat("Finished task", [
            {"type": "prompt", "text": "the prompt"},
            {"type": "text", "text": "the answer"},
        ])
        ws_a = await self._connect_ok()
        await self._ready(ws_a)
        await self._open_tab(ws_a)
        await self._send(ws_a, {"type": "resumeSession", "chatId": chat_id, "tabId": _TAB})
        self._assert_idle_then_transcript(
            await self._frames_until_replay(ws_a), task_id, "history click",
        )
        # A window that missed the task's end reconnects showing the tab.
        ws_c = await self._connect_ok()
        await self._ready(ws_c, tab_id=_TAB)
        self._assert_idle_then_transcript(
            await self._frames_until_replay(ws_c), task_id, "reconnecting window",
        )
        leaked = await self._frames_until_replay(ws_a, timeout=1.5)
        self.assertEqual(leaked, [], "a conn-scoped replay reached another window")

    async def test_ready_idle_status_never_follows_a_replays_running_true(self) -> None:
        """A connecting window is not told a tab is idle after a click made it a viewer.

        While window B's ``ready`` decides the status of a tab on no
        chat, window A's history click binds the tab to a RUNNING chat.
        The idle status, read from the registry before the click, used
        to follow the click's ``running:true``: window B showed the
        running chat with no spinner and no Stop button.  The click is
        held at the start of its replay until the ``ready`` is about to
        send the status, which is held in turn while the click replays
        until the released click is seen waiting for the state lock the
        ``ready`` holds as it sends the status.
        """
        task_id, chat_id = th._add_task("Running task")
        live = AgentState(task_id, chat_id=chat_id, tab_id="tab-owner", server_owned=True)
        live.is_task_active = True
        agent_state.register(live)
        ws_a = await self._connect_ok()
        await self._ready_answered(ws_a)
        await self._open_tab(ws_a)
        ws_b = await self._connect_ok()
        clicks: list[threading.Thread] = []
        click = Pause(AgentServer._replay_session.__code__, partial(_click_of_tab, clicks))
        status = Pause(AgentServer._broadcast_replay_status.__code__, _ready_status_of_tab)
        statuses: list[bool] = []
        pending = {"pong", "task_events"}  # the end of the ready's answer, and of the click's
        with Pauses(click, status):
            await self._send(ws_a, {"type": "resumeSession", "chatId": chat_id, "tabId": _TAB})
            self.assertTrue(
                await asyncio.to_thread(click.paused.wait, 30), "the click never replayed",
            )
            await self._ready(ws_b)
            await self._send(ws_b, {"type": "ping"})
            self.assertTrue(
                await asyncio.to_thread(status.paused.wait, 30), "the ready told nothing",
            )
            self.assertFalse(click.expired, "the click was let go before the ready's status")
            click.release()
            self.assertTrue(
                await asyncio.to_thread(wait_for, partial(_waits_for_state_lock, clicks[0])),
                "the click never contended with the ready for the state lock",
            )
            self.assertFalse(status.expired, "the ready's status was let go before the click")
            status.release()
            async with asyncio.timeout(30):
                while pending:
                    ev = json.loads(await ws_b.recv())
                    if ev.get("type") == "pong":
                        pending.discard("pong")
                    elif ev.get("tabId") == _TAB and ev.get("type") == "status":
                        statuses.append(ev["running"])
                    elif ev.get("tabId") == _TAB and ev.get("type") == "task_events":
                        pending.discard("task_events")
        self.assertIs(statuses[-1], True, f"window B ends on a stale idle status: {statuses}")


class TestReplayIdleStatusSuppressedForBusyTab(unittest.TestCase):
    """A tab that owns a live run keeps its spinner through a replay.

    The owner decides the status that precedes a transcript with
    nothing live attached: a running owner is re-asserted
    (``running:true``, ``attached``), never told ``running:false``.
    """

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-replay-idle-")
        self.saved = redirect_persistence(self.tmpdir)
        clear_agent_states()

    def tearDown(self) -> None:
        clear_agent_states()
        restore_persistence(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_busy_owner_gets_the_transcript_but_no_idle_status(self) -> None:
        """The replay delivers the transcript; the status re-asserts the live run."""
        task_id, chat_id = th._add_task("Finished task")
        th._append_chat_event({"type": "text", "text": "the answer"}, task_id=task_id)
        th._save_task_result("success: done", task_id)
        server = AgentServer()
        events: list[dict[str, Any]] = []
        lock = threading.Lock()

        def capture(event: dict[str, Any]) -> None:
            with lock:
                events.append(event)

        server.printer.broadcast = capture  # type: ignore[assignment]
        # The tab's own run (of another chat) is live: `_cmd_run`
        # installs exactly such a state before its worker starts.
        live = AgentState("live-task", chat_id="other-chat", tab_id=_TAB, server_owned=True)
        live.is_task_active = True
        agent_state.register(live)

        server._replay_session(chat_id, _TAB)

        with lock:
            frames = [e for e in events if e.get("tabId") == _TAB]
        self.assertEqual(
            [e["type"] for e in frames if e["type"] == "task_events"],
            ["task_events"],
            "the finished transcript is still delivered",
        )
        statuses = [e for e in frames if e["type"] == "status"]
        self.assertEqual(
            [e["running"] for e in statuses],
            [True],
            "a stale running:false would kill the live run's spinner",
        )
        self.assertTrue(statuses[0].get("attached"), "a catch-up, not a run starting")
        self.assertEqual(
            [e["type"] for e in frames][:2],
            ["status", "task_events"],
            "the status precedes the transcript",
        )

    def test_a_running_tab_and_a_recovery_are_not_told_the_chat_has_no_transcript(self) -> None:
        """``latestTaskId`` is on the idle status of a chat view alone.

        The page puts the welcome block of a chat that has no task on
        screen: not under a run the tab owns, and not for a
        ``daemon_client`` back from a dropped connection, which asks
        for its run and is shown no chat.
        """
        server = AgentServer()
        events: list[dict[str, Any]] = []
        server.printer.broadcast = events.append  # type: ignore[assignment]
        server._replay_session("chat-with-no-task", _TAB)
        server._replay_session("chat-with-no-task", _TAB, recovery=True)
        live = AgentState("live-task", chat_id="other-chat", tab_id=_TAB, server_owned=True)
        live.is_task_active = True
        agent_state.register(live)
        server._replay_session("chat-with-no-task", _TAB)
        statuses = [
            (e["running"], e.get("latestTaskId"))
            for e in events
            if e.get("type") == "status" and e.get("tabId") == _TAB
        ]
        self.assertEqual(statuses, [(False, ""), (False, None), (True, None)])


if __name__ == "__main__":
    unittest.main()
