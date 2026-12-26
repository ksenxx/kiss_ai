# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""A daemon-link peer is answered but never fanned task events to.

Another daemon's ``MachineLink`` keeps one request socket open to this
daemon (``ping``, ``getHistory``, ...) and declares it with
``"link": true`` in its ``auth`` frame.  Before this change that
socket was an ordinary peer: every tab-stamped task event — streamed
tokens, status, and a whole ``task_events`` transcript replayed by
someone's history click in a UI on this machine — was pushed at it.
A transcript larger than the link's 1 MiB frame limit closed the
socket with 1009 and the other daemon showed this machine as
"unreachable" for its back-off period.

These tests run a real ``RemoteAccessServer`` and real websocket
clients: the link of a machine registered here (admitted by its key,
every frame sealed; dialled by hand, so that the test reads every
frame the daemon sends it), a link peer that authenticated with the
password (the link of a version from before machines had keys), and a
plain local peer.  The link peers get the replies to their own
requests, and the one that the password admitted the owner's global
events as well (a machine's link gets none); only the plain peer gets
task copies.
The link peers deliberately keep the old 1 MiB frame limit: a 2 MB
transcript sent to the password peer would close its socket, which is
exactly what the later ``ping`` proves did not happen.  A machine's
link is sent its frames deflated, so what it was sent is read frame
by frame instead.
"""

import asyncio
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from websockets.asyncio.client import ClientConnection, connect

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import local_endpoint, machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.core import pqc
from kiss.server import users
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.server.conftest import (
    clear_agent_states,
    redirect_persistence,
    restore_persistence,
)

ONE_MIB = 1024 * 1024
BIG_TEXT = "x" * (2 * ONE_MIB)


class _MachineLink:
    """The request socket of a registered machine's link, dialled by hand.

    Every frame after the handshake is sealed by its sender and opened,
    in order, by its receiver (``machine_channel.Channel``).
    """

    def __init__(self, ws: ClientConnection, channel: machine_channel.Channel) -> None:
        self._ws = ws
        self._channel = channel

    async def send(self, frame: str) -> None:
        """Seal *frame* and send it."""
        await self._ws.send(self._channel.seal(frame))

    async def recv(self) -> str:
        """Return the daemon's next frame, opened."""
        return str(self._channel.open(await self._ws.recv()))


Peer = ClientConnection | _MachineLink
"""A client of the daemon: one that speaks in the clear, or a machine's link."""


async def _recv_until(ws: Peer, wanted: str, seconds: float) -> dict[str, Any] | None:
    """Return the first *wanted* event *ws* receives within *seconds*, else None."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            return None
        try:
            raw = await asyncio.wait_for(ws.recv(), remaining)
        except TimeoutError:
            return None
        event: dict[str, Any] = json.loads(raw)
        if event.get("type") == wanted:
            return event


async def _frames_until(ws: Peer, wanted: str, seconds: float) -> list[str]:
    """Return the raw frames *ws* receives up to its first *wanted* event.

    One deadline of *seconds* covers the whole drain: unrelated frames
    do not restart it.
    """
    frames: list[str] = []
    async with asyncio.timeout(seconds):
        while not frames or json.loads(frames[-1]).get("type") != wanted:
            frames.append(str(await ws.recv()))
    return frames


class TestDaemonLinkPeerFanout(IsolatedAsyncioTestCase):
    """Task copies skip link peers; replies reach them, global events the password's link only."""

    async def asyncSetUp(self) -> None:
        # Cleanups run in reverse: the daemon stops before persistence and the folder go.
        clear_agent_states()
        self.addCleanup(clear_agent_states)
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-link-fanout-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        endpoint = local_endpoint.read_endpoint(Path(self.server._local_endpoint_file))
        assert endpoint is not None, "daemon endpoint file missing"
        self.endpoint = endpoint
        self.ssl_ctx = local_endpoint.client_ssl_context(endpoint)

    async def _open(self, max_size: int | None) -> ClientConnection:
        """Open a socket to the daemon that accepts frames up to *max_size*; closed at the end."""
        ws = await connect(
            self.endpoint.url, ssl=self.ssl_ctx, compression=None,
            max_size=max_size, close_timeout=2.0,
        )
        self.addAsyncCleanup(ws.close)
        return ws

    async def _connect(self, auth: dict[str, Any], max_size: int | None) -> ClientConnection:
        """Open a client that authenticates with *auth* and accepts frames up to *max_size*."""
        ws = await self._open(max_size)
        await ws.send(json.dumps({"type": "auth", **auth}))
        reply = json.loads(await asyncio.wait_for(ws.recv(), 10.0))
        self.assertEqual(reply.get("type"), "auth_ok", reply)
        return ws

    async def _link(self) -> _MachineLink:
        """Dial as the link of a machine registered here by its key; frames up to 1 MiB.

        The dialling end of the handshake of ``machine_channel``: the
        hello in the ``auth`` frame, the daemon's answer in the clear,
        then the signed finish and the daemon's ``auth_ok``, sealed.
        """
        key = pqc.new_sign_key()
        self.addCleanup(mach.save_machines, *mach._registry())
        mach.save_machines([mach.Machine("other", key=machine_channel.encoded(key.public))])
        ws = await self._open(ONE_MIB)
        hello, kem = machine_channel.new_hello("other", key.public)
        await ws.send(json.dumps({"type": "auth", "machine": hello.fields()}))
        answer = json.loads(await asyncio.wait_for(ws.recv(), 10.0))
        session, _ = machine_channel.accept(hello, kem, answer, None)
        channel = session.channel(client=True)
        link = _MachineLink(ws, channel)
        await link.send(json.dumps(machine_channel.finish(session, key, role={"link": True})))
        reply = json.loads(await asyncio.wait_for(link.recv(), 10.0))
        self.assertEqual(reply.get("type"), "auth_ok", reply)
        channel.limit = machine_channel.MESSAGE_MAX_BYTES  # admitted: as a link's from here on
        return link

    async def _wait_for_clients(self, links: int, local: int) -> None:
        printer = self.server._printer
        for _ in range(300):
            with printer._ws_lock:
                if len(printer._link_clients) >= links and len(printer._local_clients) >= local:
                    return
            await asyncio.sleep(0.01)
        raise AssertionError(f"server never registered {links} link + {local} local clients")

    async def _ping(self, ws: Peer) -> None:
        await ws.send(json.dumps({"type": "ping"}))
        self.assertIsNotNone(await _recv_until(ws, "pong", 5.0), "ping went unanswered")

    async def test_link_peers_get_replies_and_global_events_only(self) -> None:
        """Task copies reach the plain peer; link peers keep a 1 MiB limit and survive."""
        machine_link = await self._link()
        password_link = await self._connect({"password": "", "link": True}, ONE_MIB)
        plain = await self._connect({"token": self.endpoint.token}, 64 * ONE_MIB)
        await self._wait_for_clients(links=2, local=1)
        printer = self.server._printer
        with printer._ws_lock:
            self.assertEqual(len(printer._remote_clients), 0,
                             "a password-authenticated link peer must not be a remote client")

        # Connection-scoped replies still reach a link peer.
        await self._ping(machine_link)
        await self._ping(password_link)

        # A streamed token (a fan-out copy) and a tab-stamped transcript
        # larger than the link peers' frame limit: only the plain peer
        # receives them.
        printer.subscribe_tab("task-1", "tab-a")
        await asyncio.to_thread(
            printer.broadcast,
            {"type": "text_delta", "taskId": "task-1", "text": "hello"},
        )
        await asyncio.to_thread(
            printer.broadcast,
            {"type": "task_events", "tabId": "tab-a", "taskId": "task-1",
             "events": [{"type": "text", "text": BIG_TEXT}]},
        )
        delta = await _recv_until(plain, "text_delta", 5.0)
        self.assertIsNotNone(delta, "the plain peer must get the streamed token")
        transcript = await _recv_until(plain, "task_events", 10.0)
        self.assertIsNotNone(transcript, "the plain peer must get the transcript")
        assert transcript is not None
        self.assertGreater(len(json.dumps(transcript)), ONE_MIB)

        # Global events reach the owner's peers, the link that the owner's
        # password admitted included: both an unstamped one and one sent
        # verbatim with an empty ``tabId`` stamp (``tabs_state``, the
        # snapshot a ``ready`` is answered with).
        await asyncio.to_thread(printer.broadcast, {"type": "tasks_updated"})
        await asyncio.to_thread(
            printer.broadcast, {"type": "tabs_state", "tabs": [], "tabId": ""},
        )
        # What the password's link was sent up to the first of them holds
        # no task copy, not even the small token.
        sent = await _frames_until(password_link, "tasks_updated", 5.0)
        self.assertFalse(
            {"text_delta", "task_events"} & {json.loads(frame).get("type") for frame in sent},
        )
        self.assertIsNotNone(await _recv_until(password_link, "tabs_state", 5.0))
        self.assertIsNotNone(await _recv_until(plain, "tasks_updated", 5.0))
        self.assertIsNotNone(await _recv_until(plain, "tabs_state", 5.0))
        # The link of a registered machine, whose daemon may be another
        # person's, is sent the answers to what it asks and nothing else:
        # up to its next answer no task copy (the transcript, deflated for
        # it, would have fitted its socket) and no global event.
        await machine_link.send(json.dumps({"type": "ping"}))
        sent = await _frames_until(machine_link, "pong", 5.0)
        self.assertFalse(
            {"text_delta", "task_events", "tasks_updated", "tabs_state"}
            & {json.loads(frame).get("type") for frame in sent},
        )

        # Both link peers are still alive and answer: neither the token
        # nor the 2 MB transcript was pushed at them (the transcript
        # would have closed the password peer's 1 MiB socket with 1009).
        await self._ping(machine_link)
        await self._ping(password_link)

        # Closing a link peer drops it from the link set.
        await password_link.close()
        for _ in range(300):
            with printer._ws_lock:
                if len(printer._link_clients) == 1:
                    break
            await asyncio.sleep(0.01)
        with printer._ws_lock:
            self.assertEqual(len(printer._link_clients), 1)

    async def test_the_list_of_projects_is_sent_to_this_daemons_pages_only(self) -> None:
        """``projects`` holds API keys: every page gets it, a link peer nothing of it."""
        token_auth = {"token": self.endpoint.token}
        link = await self._link()
        page = await self._connect(token_auth, ONE_MIB)
        other_page = await self._connect(token_auth, ONE_MIB)
        await self._wait_for_clients(links=1, local=2)
        key = "sk-ant-linkpeer-0123456789abcdef"
        own = {"api_keys": {"ANTHROPIC_API_KEY": key}}
        await page.send(json.dumps(
            {"type": "saveProject", "project": {"name": "Paper", "settings": own}},
        ))
        for ws in (page, other_page):
            listed = await _recv_until(ws, "projects", 10.0)
            assert listed is not None, "every page must get the new list"
            self.assertEqual([p["settings"] for p in listed["projects"]], [own])
        # What the link peer was sent up to the answer to what it asks
        # next: no list, and the key in no frame.
        await link.send(json.dumps({"type": "ping"}))
        frames = await _frames_until(link, "pong", 10.0)
        self.assertNotIn("projects", [json.loads(frame).get("type") for frame in frames])
        self.assertNotIn(key, "".join(frames))
        # It can still ask for the list itself, as for the settings, in the
        # name of its owner: this machine is signed in nowhere and takes the
        # owner of a daemon that has it registered for its own.
        await link.send(json.dumps({"type": "getProjects", "user": ""}))
        asked = await _recv_until(link, "projects", 10.0)
        assert asked is not None
        self.assertEqual(asked["chatProjects"], {})

    async def test_a_machines_link_that_names_no_user_is_nobody(self) -> None:
        """What a registered machine sends for no user is refused, save a daemon's own business.

        This daemon took a command of a machine's link that names no user for
        its owner's: it answered the list of projects with their keys and made
        a tab the owner's.  Such a command is refused in the words anybody but
        the owner reads.  A ``ping`` that names no tab is answered, without
        the machine's name and what it is made of, and the machine that asks
        to be forgotten is.
        """
        link = await self._link()
        nobodys: tuple[dict[str, Any], ...] = (
            {"type": "getProjects"},
            {"type": "openTab", "tabId": "tab-x", "title": "X", "ack": "x1"},
            {"type": "ping", "tabId": "tab-x"},
        )
        for cmd in nobodys:
            await link.send(json.dumps(cmd))
            await link.send(json.dumps({"type": "ping"}))
            answers = [json.loads(frame) for frame in await _frames_until(link, "pong", 10.0)]
            self.assertEqual(
                [(event["type"], event.get("text")) for event in answers[:-1]],
                [("error", users.OWNER_ONLY)], cmd,
            )
        await link.send(json.dumps({"type": "ping", "specs": True}))
        pong = await _recv_until(link, "pong", 5.0)
        assert pong is not None
        self.assertEqual((pong["machine"], pong["user"], "specs" in pong), ("", "", False))
        await link.send(json.dumps({"type": "machineForget"}))
        self.assertIsNotNone(await _recv_until(link, "machineForgotten", 10.0))
        self.assertEqual(mach.load_machines(), [])

    def _enter_project_as_a_run(self, task_id: str, chat_id: str, project_id: str) -> None:
        """Put *chat_id* in *project_id* from a thread bound to *task_id*, as its run does."""
        printer = self.server._printer
        printer.adopt_thread_binding(task_id)
        try:
            self.server._agent_server._enter_project({"projectId": project_id}, chat_id)
        finally:
            printer.adopt_thread_binding("")

    async def test_a_runs_chat_move_reaches_a_page_that_does_not_show_the_run(self) -> None:
        """``chatProject`` sent from a run's thread is a global event, not a task copy."""
        page = await self._connect({"token": self.endpoint.token}, ONE_MIB)
        await self._wait_for_clients(links=0, local=1)
        project_id = th._save_project("", "Paper", "", {}, None)
        await asyncio.to_thread(self._enter_project_as_a_run, "task-7", "chat-7", project_id)
        moved = await _recv_until(page, "chatProject", 5.0)
        assert moved is not None, "a page with no tab on the run's task must be told"
        self.assertEqual((moved["chatId"], moved["projectId"]), ("chat-7", project_id))
