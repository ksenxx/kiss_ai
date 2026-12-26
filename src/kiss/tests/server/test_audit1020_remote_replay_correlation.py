# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a remote replay's answer is told apart from the tab's other frames by id.

A ``resumeSession`` forwarded to a machine for one client registers
that connection as the *replay sink* of the answer.  The sink used to
be a per-tab FIFO that ANY ``task_events``, ``status running:false`` or
``subagentDone`` of the tab consumed, so a generic frame of the tab, a
task of the tab ending on the machine between the registration of
client B's sink and B's transcript, took B's sink: B's transcript then
found no sink and was broadcast, to client A too (review 2026-10-20
R6 of C5-F2).  Now the forwarded resume carries a ``replayId`` the
machine echoes on every frame of the answer and ends with
``replayDone``; the relay routes by that id alone.

The race is pinned without sleeps: the relay thread is held at the
entry of its delivery of the task-end status (before it takes any
lock), so the stream carries the status ahead of B's transcript, and
the relay sees both only after B's sink exists.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, ClassVar
from unittest import IsolatedAsyncioTestCase

from kiss.agents.sorcar import machines as mach
from kiss.server.remote_tabs import RemoteTab, RemoteTabs
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import find_free_port
from kiss.tests.local_ws import (
    LocalReader,
    LocalWriter,
    _generate_self_signed_cert,
    open_local_connection,
)
from kiss.tests.server.pause import Pause, Pauses, noted
from kiss.tests.server.test_remote_tabs import machine_tabs

TAB = "tab-shared"
Conn = tuple[LocalReader, LocalWriter]


def _task_end_of(tab: RemoteTab, local: dict[str, Any]) -> bool:
    """Whether *tab*'s relay is delivering a task end of :data:`TAB` that answers no replay.

    A *matching* of :class:`Pause`, bound to the tab with ``partial``.
    """
    msg = local["msg"]
    return (
        local["self"] is tab
        and msg.get("type") == "status"
        and msg.get("tabId") == TAB
        and msg.get("running") is False
        and not msg.get("replayId")
    )


REPLY_SECONDS = 60.0
"""How long a read of a connection waits, in all, for the frame it is after."""


class RemoteReplayCase(IsolatedAsyncioTestCase):
    """One local daemon with two clients, one remote daemon seeded with :attr:`SEED`, as ``box``.

    Also the fixture of ``test_audit1020_remote_replay_sink``.
    """

    SEED: ClassVar[list[dict[str, Any]]] = [
        {"chat_id": "chat-seeded", "task": "Seeded task", "result": "done", "task_id": "seeded-1"},
        {"chat_id": "chat-other", "task": "Other task", "result": "done", "task_id": "seeded-2"},
    ]

    def _seeded(self, remote_home: Path) -> None:
        """Adjust the remote's seeded database under *remote_home* (nothing here)."""

    async def asyncSetUp(self) -> None:
        # Cleanups, each registered as its resource starts, not asyncTearDown:
        # unittest skips the tear-down when the set-up fails.
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        mach.save_machines([])
        self.addCleanup(mach.save_machines, [])
        from kiss.tests.remote_daemon import start_remote_daemon

        remote_home = Path(self.tmpdir) / "remote-home"
        self.remote = await asyncio.to_thread(
            start_remote_daemon, remote_home, password="pw-remote", seed=self.SEED,
        )
        self.addCleanup(self.remote.stop)
        self._seeded(remote_home)
        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=find_free_port(),
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        # Registered before the start: one that fails part-way is stopped too.
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        self.conn_a = await open_local_connection(self.server)
        self.addCleanup(self.conn_a[1].close)
        await self._fence(self.conn_a)
        known = set(self.server._printer._conn_endpoints)
        self.conn_b = await open_local_connection(self.server)
        self.addCleanup(self.conn_b[1].close)
        await self._fence(self.conn_b)
        (self.conn_b_id,) = set(self.server._printer._conn_endpoints) - known
        await self._send(
            self.conn_a,
            {
                "type": "machineAction",
                "action": "add",
                "name": "box",
                "address": self.remote.url,
                "machinePassword": "pw-remote",
            },
        )
        # Registry pushes are ``machines`` frames too: the add's answer names the action.
        added = await self._until(self.conn_a, "machines", action="add")
        self.assertEqual(added["error"], "")
        self.assertIn("box", [row["name"] for row in added["machines"]])

    async def _send(self, conn: Conn, cmd: dict[str, Any]) -> None:
        conn[1].write(json.dumps(cmd).encode("utf-8") + b"\n")
        await conn[1].drain()

    async def _next(self, conn: Conn, timeout: float) -> dict[str, Any]:
        line = await asyncio.wait_for(conn[0].readline(), timeout=timeout)
        assert line, "local connection closed"
        msg: dict[str, Any] = json.loads(line.decode("utf-8"))
        return msg

    async def _read_until(
        self,
        conn: Conn,
        reply_type: str,
        forbidden: tuple[str, ...] = (),
        **fields: Any,
    ) -> list[dict[str, Any]]:
        """Read *conn* up to its next *reply_type* frame matching *fields*; return every frame read.

        Bounded by :data:`REPLY_SECONDS` in all, so a stream of other
        frames (heartbeats, registry pushes) cannot keep it waiting.  A
        frame of a *forbidden* type read on the way fails the test.
        """
        read: list[dict[str, Any]] = []
        try:
            async with asyncio.timeout(REPLY_SECONDS):
                while True:
                    line = await conn[0].readline()
                    assert line, "local connection closed"
                    msg: dict[str, Any] = json.loads(line.decode("utf-8"))
                    self.assertNotIn(msg.get("type"), forbidden, f"misrouted frame: {msg}")
                    read.append(msg)
                    if msg.get("type") == reply_type and all(
                        msg.get(k) == v for k, v in fields.items()
                    ):
                        return read
        except TimeoutError:
            kinds = [m.get("type") for m in read]
            raise AssertionError(
                f"no {reply_type} reply within {REPLY_SECONDS:g} s; read {kinds}"
            ) from None

    async def _until(
        self,
        conn: Conn,
        reply_type: str,
        forbidden: tuple[str, ...] = (),
        **fields: Any,
    ) -> dict[str, Any]:
        """The next *reply_type* frame of *conn* matching *fields* (:meth:`_read_until`)."""
        return (await self._read_until(conn, reply_type, forbidden, **fields))[-1]

    async def _fence(self, conn: Conn, forbidden: tuple[str, ...] = ()) -> None:
        """Read *conn* up to the reply of a request sent now.

        Everything the daemon scheduled for *conn* before this call is
        read on the way (a connection's frames are sent in order), so
        no *forbidden* frame among them escapes :meth:`_until`.
        """
        await self._send(conn, {"type": "getInputHistory"})
        await self._until(conn, "inputHistory", forbidden)

    def _resume_cmd(self, chat_id: str, conn_id: str = "") -> dict[str, Any]:
        cmd: dict[str, Any] = {
            "type": "resumeSession",
            "machine": "box",
            "chatId": chat_id,
            "tabId": TAB,
            "scoped": True,
        }
        if conn_id:
            cmd["connId"] = conn_id
        return cmd


class TestRemoteReplayCorrelation(RemoteReplayCase):
    """Replays told apart by id, and resumes ordered against history clicks."""

    def _bound_tab(self) -> RemoteTab:
        tab = self.server._server_api.remote_tabs._tabs[TAB]
        assert isinstance(tab, RemoteTab)
        return tab

    async def test_a_task_end_between_sink_and_transcript_misroutes_nothing(self) -> None:
        """Client B's transcript reaches B alone when a task of the tab ends just before it."""
        await self._send(self.conn_a, self._resume_cmd("chat-seeded"))
        first = await self._until(self.conn_a, "task_events", tabId=TAB)
        self.assertEqual(first["task"], "Seeded task")
        # A's answer is relayed to its end (``replayDone``): B's sink is the only one from here.
        await self._answered()
        tab = self._bound_tab()
        remote_tabs = self.server._server_api.remote_tabs
        observer = await asyncio.to_thread(mach.link_for(tab.machine).open_connection)
        self.addCleanup(observer.close)
        task_end = Pause(RemoteTab._relay_frame.__code__, partial(_task_end_of, tab))
        with task_end:  # the relay held at the status, before it takes any lock
            # A run the remote has no SEA for fails before any model is
            # called (``SeaError``): the remote broadcasts ``status
            # running:false`` for the tab, a frame that answers no replay.
            # The command names whose it is, as every command the tab's
            # stream forwards does (``RemoteTab._frame``): one over a
            # machine's link that names nobody is refused, with a
            # ``status running:false`` to its sender alone, and no task
            # of the tab ends.
            await asyncio.to_thread(observer.send, json.dumps(tab._frame({
                "type": "run", "tabId": TAB, "prompt": "never runs",
                "seaCommand": "no-such-command",
            })))
            self.assertTrue(await asyncio.to_thread(task_end.paused.wait, 45))
            # B's resume, registered and forwarded while the status is
            # still unrelayed: on the stream the status precedes B's
            # transcript, and the relay sees it with B's sink in place.
            route_b = partial(remote_tabs.route, self._resume_cmd("chat-seeded", self.conn_b_id))
            self.assertTrue(await asyncio.to_thread(route_b))
            (replay_id,) = tab.replay_sinks
        self.assertFalse(task_end.expired)
        events = await self._until(self.conn_b, "task_events", tabId=TAB)
        self.assertEqual(events["task"], "Seeded task")
        # A got the task's end (and whatever else the tab broadcast),
        # not B's transcript.
        ended = await self._until(self.conn_a, "result", ("task_events",), tabId=TAB)
        self.assertIn("no-such-command", ended["text"])
        await self._fence(self.conn_a, forbidden=("task_events",))
        self.assertEqual(events["replayId"], replay_id)
        # The ``replayDone`` closing B's answer precedes the answer to
        # a later resume on the stream: once that one is in, the first
        # sink is gone.
        remote_tabs.route(self._resume_cmd("chat-seeded", self.conn_b_id))
        await self._until(self.conn_b, "task_events", tabId=TAB)
        self.assertNotIn(replay_id, tab.replay_sinks)

    async def _remote(self, field: str) -> str:
        """What the machine's own registry holds as *field* (``chatId``, ``taskId``) of the tab."""
        tabs = await machine_tabs(self.remote.home)
        return next(str(t[field]) for t in tabs if t["tabId"] == TAB)

    _CLICK = {"type": "resumeSession", "machine": "box", "chatId": "chat-other", "tabId": TAB}
    """A CHATS-panel click: the machine's other chat is picked in the tab."""

    def _fetch_cmd(self) -> dict[str, Any]:
        """B's own fetch of the chat the tab shows (its answer to a ``replay_deferred`` offer)."""
        return {
            "type": "resumeSession", "chatId": "chat-seeded", "tabId": TAB, "scoped": True,
            "connId": self.conn_b_id,
        }

    async def _ends_on_the_chat_clicked(self, shown_to_b: list[str]) -> None:
        """Both daemons show the clicked chat in the tab; B got *shown_to_b*, in that order."""
        # Every forwarded resume is answered: the machine acted on them all.
        await self._answered()
        self.assertEqual(self._bound_tab().chat_id, "chat-other")
        self.assertEqual(await self._remote("chatId"), "chat-other")
        await self._send(self.conn_b, {"type": "getInputHistory"})
        shown = [
            msg["task"]
            for msg in await self._read_until(self.conn_b, "inputHistory")
            if msg.get("type") == "task_events" and msg.get("tabId") == TAB
        ]
        self.assertEqual(shown, shown_to_b)

    async def _held_before_its_send(self, stale_resume: Callable[[], object]) -> None:
        """The machine's tab ends on the chat picked last, whatever resume was under way.

        *stale_resume*, B's resume of the chat the tab shows, is held
        right before its send while A's history click picks another
        chat of the machine in the tab.  The machine takes a forwarded
        resume as navigation: sent after the click, the held one
        switched the machine's tab back to the chat this daemon no
        longer showed, and B got that chat's transcript last.
        """
        await self._send(self.conn_a, self._resume_cmd("chat-seeded"))
        await self._until(self.conn_a, "task_events", tabId=TAB)
        tab = self._bound_tab()
        other: dict[str, Any] | None = None
        stale = Pause(
            RemoteTab.send.__code__,
            lambda local: local["self"] is tab
            and local["cmd"].get("chatId") == "chat-seeded"
            and bool(local["cmd"].get("replayId")),
        )
        clicked = threading.Event()
        click = Pause(
            RemoteTabs._resume.__code__,
            lambda local: local["cmd"].get("chatId") == "chat-other" and noted(clicked, local),
        )
        resume: asyncio.Task[object] | None = None
        with Pauses(stale, click):
            try:
                resume = asyncio.create_task(asyncio.to_thread(stale_resume))
                self.assertTrue(await asyncio.to_thread(stale.paused.wait, 30))
                # B's send is held inside the tab's navigation step.
                self.assertTrue(tab.navigation.locked())
                await self._send(self.conn_a, self._CLICK)
                # A's click is on its way to the machine, competing for that step.
                self.assertTrue(await asyncio.to_thread(clicked.wait, 30))
                # The click is answered in the window if anything lets it reach the machine.
                deadline = time.monotonic() + 2.0
                while other is None and time.monotonic() < deadline:
                    try:
                        msg = await self._next(self.conn_a, timeout=deadline - time.monotonic())
                    except TimeoutError:
                        break
                    if msg.get("type") == "task_events" and msg.get("tabId") == TAB:
                        other = msg
            finally:
                stale.release()
                if resume is not None:
                    await asyncio.wait_for(resume, REPLY_SECONDS)
        self.assertFalse(stale.expired)
        other = other or await self._until(self.conn_a, "task_events", tabId=TAB)
        self.assertEqual(other["task"], "Other task")
        # B is shown the tab's chats in the order they were picked.
        await self._ends_on_the_chat_clicked(["Seeded task", "Other task"])

    async def test_a_replay_held_before_its_send_does_not_undo_a_newer_history_click(self) -> None:
        """B's ``ready`` replay of the tab it shows, read before A's click."""
        remote_tabs = self.server._server_api.remote_tabs
        await self._held_before_its_send(lambda: remote_tabs.replay_to(self.conn_b_id, TAB))

    async def test_a_fetch_held_before_its_send_does_not_undo_a_newer_history_click(self) -> None:
        """B's own fetch of the chat the tab shows, checked before A's click."""
        remote_tabs = self.server._server_api.remote_tabs
        await self._held_before_its_send(lambda: remote_tabs.route(self._fetch_cmd()))

    async def test_a_fetch_checked_before_a_history_click_gets_the_chat_clicked(self) -> None:
        """A click landing between the check of B's fetch and its send is what B gets.

        The click is routed on the fetch's own thread, at the entry of
        the step that sends it: the fetch was found to name the chat
        the tab shows, and no longer does.  Sent all the same, it
        switched the machine's tab back to the chat the click left.
        """
        await self._send(self.conn_a, self._resume_cmd("chat-seeded"))
        await self._until(self.conn_a, "task_events", tabId=TAB)
        await self._fence(self.conn_b)
        remote_tabs = self.server._server_api.remote_tabs
        clicked: list[bool] = []

        def click(local: dict[str, Any]) -> bool:
            if not clicked:
                clicked.append(remote_tabs.route(dict(self._CLICK)))
            return False

        with Pause(RemoteTabs._fetch.__code__, click):
            self.assertTrue(await asyncio.to_thread(remote_tabs.route, self._fetch_cmd()))
        self.assertEqual(clicked, [True])
        other = await self._until(self.conn_a, "task_events", tabId=TAB)
        self.assertEqual(other["task"], "Other task")
        # The click's answer, sent to every client, and the fetch's own.
        await self._ends_on_the_chat_clicked(["Other task", "Other task"])

    async def _fetched_after_the_click(self, stale: dict[str, Any], shown_to_b: list[str]) -> None:
        """B's fetch *stale* of the chat the tab showed, routed after A's click, reads the tab.

        Taken for a resume of a local chat, it unbound the tab from the
        machine under A's click.
        """
        await self._send(self.conn_a, self._resume_cmd("chat-seeded"))
        await self._until(self.conn_a, "task_events", tabId=TAB)
        tab = self._bound_tab()
        await self._send(self.conn_a, self._CLICK)
        other = await self._until(self.conn_a, "task_events", tabId=TAB)
        self.assertEqual(other["task"], "Other task")
        remote_tabs = self.server._server_api.remote_tabs
        self.assertTrue(await asyncio.to_thread(remote_tabs.route, stale))
        self.assertIs(self._bound_tab(), tab)
        await self._ends_on_the_chat_clicked(shown_to_b)

    async def test_a_fetch_of_the_chat_a_history_click_left_gets_the_chat_clicked(self) -> None:
        """A page's: answered with the chat the tab shows now, after the click's own answer."""
        await self._fetched_after_the_click(self._fetch_cmd(), ["Other task", "Other task"])

    async def test_a_reconnect_to_a_run_of_the_chat_a_history_click_left_changes_nothing(
        self,
    ) -> None:
        """An API caller's (``recovery``): its run's chat left the tab, nothing is sent."""
        reconnect = {**self._fetch_cmd(), "taskId": "seeded-1", "recovery": True}
        await self._fetched_after_the_click(reconnect, ["Other task"])

    async def _answered(self) -> None:
        """Wait until the machine answered every forwarded resume (``replayDone``)."""
        tab = self._bound_tab()
        for _ in range(900):
            if not tab.replay_sinks:
                break
            await asyncio.sleep(0.05)
        self.assertEqual(tab.replay_sinks, {})

    async def test_a_fetch_at_the_task_a_history_click_left_does_not_pin_it_again(self) -> None:
        """B's fetch names the task its offer was made at; A's click shows the latest since."""
        await self._send(self.conn_a, {**self._resume_cmd("chat-seeded"), "taskId": "seeded-1"})
        await self._until(self.conn_a, "task_events", tabId=TAB)
        remote_tabs = self.server._server_api.remote_tabs
        pinned = {**self._fetch_cmd(), "taskId": "seeded-1"}
        # While the tab is pinned to the task, the fetch is one of the tab at that task.
        self.assertTrue(await asyncio.to_thread(remote_tabs.route, dict(pinned)))
        await self._answered()
        self.assertEqual(await self._remote("taskId"), "seeded-1")
        await self._send(self.conn_a, self._resume_cmd("chat-seeded"))
        await self._until(self.conn_a, "task_events", tabId=TAB)
        self.assertEqual(await self._remote("taskId"), "")
        self.assertTrue(await asyncio.to_thread(remote_tabs.route, dict(pinned)))
        await self._answered()
        tab = self._bound_tab()
        self.assertEqual((tab.chat_id, tab.shown_task_id), ("chat-seeded", ""))
        self.assertEqual(await self._remote("taskId"), "")

    async def test_a_surface_connecting_before_a_click_is_answered_is_offered_its_chat(
        self,
    ) -> None:
        """The chat a click picked is the tab's before the machine told the tab's state."""
        answer = Pause(
            RemoteTab._relay_frame.__code__, lambda local: local["msg"].get("tabId") == TAB,
        )
        with answer:
            await self._send(self.conn_a, self._resume_cmd("chat-seeded"))
            self.assertTrue(await asyncio.to_thread(answer.paused.wait, 30))
            self.assertEqual(self._bound_tab().last_status, {})
            remote_tabs = self.server._server_api.remote_tabs
            await asyncio.to_thread(remote_tabs.replay_to, self.conn_b_id, "another-tab")
            offer = await self._until(self.conn_b, "replay_deferred", tabId=TAB)
            self.assertEqual(offer["chatId"], "chat-seeded")
            answer.release()
        await self._until(self.conn_a, "task_events", tabId=TAB)

    async def test_a_resume_naming_no_connection_is_answered_to_every_client(self) -> None:
        """An in-process resume of the machine's chat (no ``connId``) is not scoped."""
        await self._send(self.conn_a, self._resume_cmd("chat-seeded"))
        await self._until(self.conn_a, "task_events", tabId=TAB)
        self.server._server_api.remote_tabs.route(self._resume_cmd("chat-seeded"))
        await self._until(self.conn_a, "task_events", tabId=TAB)
        await self._until(self.conn_b, "task_events", tabId=TAB)
        self.assertEqual(self._bound_tab().replay_sinks, {})

    async def _told_no_transcript(self, conn: Conn) -> None:
        """The next ``status`` of the tab on *conn* is idle and names no latest task."""
        status = await self._until(conn, "status", tabId=TAB)
        self.assertEqual((status["running"], status.get("latestTaskId")), (False, ""))

    async def test_the_machines_word_that_a_chat_has_no_transcript_reaches_the_pages(self) -> None:
        """The status of a machine's chat with nothing to replay is passed on as it is.

        The machine says in that status that the chat has no task
        (``latestTaskId: ""``), which the chat page waits for before
        it shows the chat's welcome block.  This daemon knows nothing
        of the chat's tasks and names none in the offers it makes
        (``_replay_deferred_frame``): the page that asked gets the
        machine's status, a page that connects later gets it ahead of
        the offer (``RemoteTab.last_status``), and so does that page's
        own request for the transcript.  The status of a chat that has
        a transcript says nothing of the chat's tasks.
        """
        await self._send(self.conn_a, self._resume_cmd("chat-with-no-task"))
        await self._told_no_transcript(self.conn_a)
        remote_tabs = self.server._server_api.remote_tabs
        await asyncio.to_thread(remote_tabs.replay_to, self.conn_b_id, "another-tab")
        await self._told_no_transcript(self.conn_b)
        offer = await self._until(self.conn_b, "replay_deferred", tabId=TAB)
        self.assertEqual((offer["chatId"], "latestTaskId" in offer), ("chat-with-no-task", False))
        fetch = {**self._fetch_cmd(), "chatId": "chat-with-no-task"}
        self.assertTrue(await asyncio.to_thread(remote_tabs.route, fetch))
        await self._told_no_transcript(self.conn_b)
        await self._send(self.conn_a, self._resume_cmd("chat-seeded"))
        status = await self._until(self.conn_a, "status", tabId=TAB)
        self.assertNotIn("latestTaskId", status)
        await self._until(self.conn_a, "task_events", tabId=TAB)
        self.assertNotIn("latestTaskId", self._bound_tab().last_status[TAB])
