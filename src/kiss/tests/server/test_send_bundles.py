# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E test: the frames of a burst travel as one bundle to a client that takes bundles.

A client names ``"bundle": true`` where it names ``parts`` (the page
and the local client in their ``auth`` frame, a machine's stream of a
tab in its sealed role).  The frames that queue for it while an
earlier send to it has not begun to write then go out as one frame
(:func:`kiss.agents.sorcar.local_endpoint.bundle_frame`): one wake-up
of the event loop and one WebSocket frame for the burst.  Every other
client gets each frame on its own, as before.  Either way a client
receives the same events in the same order.

The sends that are frames of their own reach the event loop in an
outbox: the first one queued wakes the loop, the ones queued before the
loop has taken it wait in it, and that one wake-up starts them all in
the order of the queueing.  The tests of the outbox are here as well:
the order across threads and viewers, a client that is removed while
sends for it wait in the outbox or for their turn, the runner's Stop
landing where a thread wakes the loop, and a printer whose loop
stopped with an outbox it never took.

The loop starts the sends it has taken for a slice of time and leaves
the rest for its next turn, behind what became ready meanwhile.

A short frame for a connection with nothing unsent is written in a
plain call, without the library's ``send``
(``_HeadAwareServerConnection.write_at_once``); every other frame
is ``send``'s, as before.  The tests of that are here too: what is
written at once and what is not, and the order of short and long
frames on every kind of connection.  One outcome has no test: a
transport that raises when it is given a frame (the ``ExceptionGroup``
the library then raises drops the client, as a failed ``send`` does).
No open transport of the standard library does that; it closes itself
instead, and a closing transport is ``send``'s.  The library raises
the same error for a frame it refuses itself, while a fragmented
message is being sent, and that is tested.

A queued send that waits for nothing (its client's send lock is free,
its frame is short and its connection has nothing unsent) is made in
plain calls, without a task (``WebPrinter._sent_at_once``); any other
send is a task, as before.  The tests of that are here as well: what
is sent that way, what is left to the task, and a client that is
dropped within such a send.

A real daemon (:class:`RemoteAccessServer`), real WebSocket clients, a
real local client and a real machine link to it; no mocks.  A burst is
queued from the event loop without yielding, so that no send starts
before the last frame is queued and what joins is the same every run.
"""

from __future__ import annotations

import asyncio
import contextvars
import gc
import json
import operator
import os
import shutil
import sys
import tempfile
import threading
from collections.abc import AsyncIterator
from concurrent.futures import Future as ConcurrentFuture
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Any, cast
from unittest import IsolatedAsyncioTestCase

from websockets.asyncio.client import connect as connect_on_loop
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed
from websockets.protocol import State
from websockets.sync.client import ClientConnection, connect

import kiss.agents.sorcar.machines as mach
import kiss.core.user_config as vc
from kiss.agents.sorcar import daemon_client, local_endpoint, machine_channel
from kiss.agents.sorcar.local_endpoint import BUNDLE_CHARS, BUNDLE_HEAD, PART_CHARS, bundle_frames
from kiss.core import tool_interrupt
from kiss.server import web_server
from kiss.server.machine_stream import MachineStream
from kiss.server.web_server import (
    _AT_ONCE_CHARS,
    RemoteAccessServer,
    WebPrinter,
    _Bundle,
    _HeadAwareServerConnection,
)
from kiss.tests.local_ws import _generate_self_signed_cert
from kiss.tests.server.conftest import (
    find_free_port,
    no_verify_ssl,
    redirect_persistence,
    restore_persistence,
)

PASSWORD = "pw-remote-0123456789"
TAB = "tab-burst"
NAMES_THE_TAB = json.dumps({"type": "ping", "tabId": TAB, "user": "", "isOwner": True})
"""What a machine's stream sends first here, as a relay's first command does: a command of
the owner's that names the tab.  A machine's peer is sent a tab's frames only once it stands
for the tab's user (``WebPrinter._is_sent_locked``)."""


def _open_tab_stream(link: mach.MachineLink, bundle: bool = False) -> ClientConnection:
    """A stream of *link* that has named the tab as its owner and was answered."""
    stream = link.open_connection(bundle=bundle)
    stream.send(NAMES_THE_TAB)
    while json.loads(stream.recv(5))["type"] != "pong":
        pass
    return stream


def _deltas_before_pong(stream: ClientConnection) -> list[str]:
    """The delta texts *stream* is sent ahead of the answer to a ``ping`` that names no user."""
    stream.send(json.dumps({"type": "ping"}))
    frames: list[str] = []
    while True:
        frames.append(str(stream.recv(5)))
        if any(json.loads(line)["type"] == "pong" for line in bundle_frames(frames[-1])):
            return _texts(frames)


def _new_tabs_before_pong(client: ClientConnection, **named: str) -> list[str]:
    """The tabs of the ``new_tab`` events *client* is sent ahead of the answer to its ``ping``."""
    client.send(json.dumps({"type": "ping", **named}))
    events: list[dict[str, str]] = []
    while not events or events[-1]["type"] != "pong":
        events += [json.loads(line) for line in bundle_frames(str(client.recv(5)))]
    return [event["tab_id"] for event in events if event["type"] == "new_tab"]


def _texts(frames: list[str]) -> list[str]:
    """The texts of the ``text_delta`` events that the wire *frames* carry, in order.

    Frames of the daemon's own (a heartbeat, the list of commands a
    new client is told) may sit between them.
    """
    events = [json.loads(line) for frame in frames for line in bundle_frames(frame)]
    return [event["text"] for event in events if event["type"] == "text_delta"]


def _delta_frames(peer: ClientConnection, events: int) -> list[str]:
    """The wire frames with text deltas that *peer* receives, until they carried *events*.

    A frame that was queued alone is never wrapped: every bundle
    carries more than one frame.
    """
    frames: list[str] = []
    while len(_texts(frames)) < events:
        frame = str(peer.recv(5))
        assert not frame.startswith(BUNDLE_HEAD) or len(bundle_frames(frame)) > 1, frame
        if _texts([frame]):
            frames.append(frame)
    return frames


def _inbox_texts(inbox: daemon_client._Inbox, events: int) -> list[str]:
    """The texts of the first *events* text deltas that *inbox* hands out."""
    texts: list[str] = []
    while len(texts) < events:
        event = inbox.recv_event(5)
        if event is not None and event["type"] == "text_delta":
            texts.append(event["text"])
    return texts


def _open_page(
    port: int, bundle: bool, visitor: bool = False, tls: bool = False,
) -> ClientConnection:
    """Connect a page that takes bundles or not, signed in and answered once.

    A *visitor* comes through a tunnel (it has a forwarded address):
    the daemon deflates the frames it sends it.  With *tls* the page
    connects as a browser does, over TLS.  It sends no pings of its
    own: a page that a test leaves unread sees no pong, and would give
    its connection up 40 s after it was opened.
    """
    headers = {"X-Forwarded-For": "203.0.113.9"} if visitor else {}
    page = connect(
        f"{'wss' if tls else 'ws'}://127.0.0.1:{port}/ws", max_size=None, ping_interval=None,
        additional_headers=headers, ssl=no_verify_ssl() if tls else None,
    )
    assert bool(page.protocol.extensions) == visitor
    page.send(json.dumps({"type": "auth", "password": PASSWORD, "bundle": bundle}))
    page.send(json.dumps({"type": "ping", "password": PASSWORD}))
    while json.loads(page.recv(5))["type"] != "pong":
        pass
    return page


def _delta(text: str) -> str:
    """The wire frame of a ``text_delta`` event that says *text*."""
    return json.dumps({"type": "text_delta", "text": text})


def _deltas_until(peer: ClientConnection, last: str) -> list[str]:
    """The texts of the text deltas that *peer* receives, up to the one that says *last*."""
    texts: list[str] = []
    while last not in texts:
        texts += _texts([str(peer.recv(5))])
    return texts


def _deltas_and_pongs(peer: ClientConnection, last: str) -> list[str]:
    """What *peer* receives up to the text delta *last*: the texts, and ``pong`` where one came."""
    seen: list[str] = []
    while last not in seen:
        event = json.loads(peer.recv(30))
        if event["type"] in ("text_delta", "pong"):
            seen.append(event.get("text", "pong"))
    return seen


async def _fragments(sent: asyncio.Event, gate: asyncio.Event) -> AsyncIterator[bytes]:
    """A message in fragments: *sent* is set once the first is written, its end waits for *gate*."""
    yield b"first"
    sent.set()
    await gate.wait()


def _emit(printer: WebPrinter, name: str, events: int, emitted: list[str]) -> None:
    """Thread body: emit *events* text deltas named after the thread, noting each one emitted."""
    for n in range(events):
        printer.broadcast({"type": "text_delta", "text": f"{name}{n}", "tabId": TAB})
        emitted.append(f"{name}{n}")


_WAKE_UP = asyncio.BaseEventLoop.call_soon_threadsafe.__code__


def _stop_as_the_loop_is_woken(frame: FrameType, event: str, arg: Any) -> None:
    """Profile hook: the runner's Stop, once, where the thread wakes the loop for a send.

    The send is in its outbox and the loop knows nothing of it yet: a
    Stop raised here, before the wake-up, would leave it there for good.
    """
    caller = frame.f_back
    if (
        event == "call" and frame.f_code is _WAKE_UP
        and caller is not None and caller.f_code is WebPrinter._queue_send.__code__
    ):
        sys.setprofile(None)
        tool_interrupt.inject_async_exception(threading.get_ident(), KeyboardInterrupt)


def _emit_until_stopped(
    printer: WebPrinter, emitted: list[str], raised: list[BaseException],
) -> None:
    """Thread body: :func:`_emit` under the hook that stops it, noting what it raises."""
    sys.setprofile(_stop_as_the_loop_is_woken)
    try:
        _emit(printer, "s", 100, emitted)
    except BaseException as exc:  # noqa: BLE001 — the injected Stop is expected
        raised.append(exc)
    finally:
        sys.setprofile(None)


def _send_and_stop(
    printer: WebPrinter, loop: asyncio.AbstractEventLoop, endpoint: ServerConnection,
) -> None:
    """On *loop*: queue a frame for *endpoint*, then stop the loop before it takes the send."""
    printer._schedule_send(endpoint, _delta("left"))
    loop.stop()


def _flood_and_stop(
    printer: WebPrinter, loop: asyncio.AbstractEventLoop, endpoint: ServerConnection,
) -> None:
    """On *loop*: queue thousands of frames for *endpoint*; the loop stops after the first slice."""
    for _ in range(4000):
        printer._schedule_send(endpoint, _delta("left"))
    loop.call_soon(loop.stop)


_SENDER: contextvars.ContextVar[str] = contextvars.ContextVar("sender_of_a_frame", default="")


def _send_as(printer: WebPrinter, endpoint: ServerConnection, name: str) -> None:
    """Thread body: queue the frame *name* for *endpoint* in a context that names the sender."""
    _SENDER.set(name)
    printer._schedule_send(endpoint, name)


def _note_sender(senders: list[str], endpoint: ServerConnection) -> bool:
    """A printer's ``revoked``: note in whose context the frame about to be written is asked for."""
    senders.append(_SENDER.get())
    return False


def _cannot_tell(unknown: ServerConnection, endpoint: ServerConnection) -> bool:
    """A printer's ``revoked`` that fails when it is asked about the client *unknown*."""
    if endpoint is unknown:
        raise OSError("whether this client is still admitted cannot be read")
    return False


async def _serve_client(
    printer: WebPrinter, endpoints: asyncio.Queue[ServerConnection], endpoint: ServerConnection,
) -> None:
    """Connection handler: *endpoint* is a client of *printer* until it closes."""
    printer.add_client(endpoint)
    await endpoints.put(endpoint)
    await endpoint.wait_closed()
    printer.remove_client(endpoint)


class _Collected(MachineStream):
    """A stream to a machine that keeps the frames its relay thread delivers."""

    def __init__(self, machine: mach.Machine) -> None:
        self.frames: list[str] = []
        self.ended: list[bool] = []
        super().__init__(machine, self, "collected-stream")
        self.registered.set()

    def _relay_frame(self, msg: dict[str, Any], text: str) -> None:
        """Keep the wire form of a relayed frame."""
        self.frames.append(text)

    def dropped(self, stream: MachineStream, lost: bool) -> None:
        """The stream's owner is the stream itself: note that it ended."""
        self.ended.append(lost)


class TestSendBundles(IsolatedAsyncioTestCase):
    """One daemon; pages, a local client and a machine stream that take bundles or do not."""

    async def asyncSetUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-send-bundles-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        self.addCleanup(setattr, vc, "CONFIG_DIR", vc.CONFIG_DIR)
        self.addCleanup(setattr, vc, "CONFIG_PATH", vc.CONFIG_PATH)
        vc.CONFIG_DIR = Path(self.tmpdir) / "config"
        vc.CONFIG_PATH = vc.CONFIG_DIR / "config.json"
        if "HOME" in os.environ:
            self.addCleanup(os.environ.__setitem__, "HOME", os.environ["HOME"])
        else:  # Windows sets no HOME
            self.addCleanup(os.environ.pop, "HOME", None)
        os.environ["HOME"] = self.tmpdir
        vc.save_config({"remote_password": PASSWORD})
        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        self.port = find_free_port()
        self.endpoint_file = Path(self.tmpdir) / "sorcar-local.json"
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=self.port,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=self.endpoint_file,
        )
        await self.server.start_async()
        self.addAsyncCleanup(self.server.stop_async)
        self.printer = self.server._printer

    async def _page(
        self, bundle: bool, visitor: bool = False, tls: bool = False,
    ) -> ClientConnection:
        """A signed-in page of the daemon that takes bundles or not (:func:`_open_page`)."""
        page = await asyncio.to_thread(_open_page, self.port, bundle, visitor, tls)
        self.addAsyncCleanup(asyncio.to_thread, page.close)
        return page

    def _endpoint(self, page: ClientConnection) -> _HeadAwareServerConnection:
        """The daemon's connection of *page*."""
        (endpoint,) = [
            ws for ws in self.printer._remote_clients
            if ws.remote_address == page.socket.getsockname()
        ]
        assert isinstance(endpoint, _HeadAwareServerConnection)
        return endpoint

    def _burst(self, texts: list[str]) -> None:
        """Queue a ``text_delta`` per text, in one go: no send starts in between."""
        for text in texts:
            self.printer.broadcast({"type": "text_delta", "text": text, "tabId": TAB})

    async def _frames(self, peer: ClientConnection, events: int) -> list[str]:
        """The wire frames with text deltas that *peer* receives, until they carried *events*."""
        return await asyncio.to_thread(_delta_frames, peer, events)

    async def _nothing_queued(self) -> None:
        """Wait until every send has ended: no bundle is open and no client is charged a frame.

        The daemon sends frames of its own meanwhile (the commands a
        new client is told), so the moment is waited for.
        """
        for _ in range(200):
            if not self.printer._open_bundles and not any(self.printer._send_backlog.values()):
                return
            await asyncio.sleep(0.05)
        self.fail(f"still queued: {self.printer._open_bundles} {self.printer._send_backlog}")

    async def test_a_burst_is_one_frame_to_a_client_that_takes_bundles(self) -> None:
        """One burst: a bundle to the page that named ``bundle``, a frame each to the other."""
        bundled = await self._page(bundle=True)
        plain = await self._page(bundle=False)
        texts = [f"line\n{n}" for n in range(40)]
        self._burst(texts)

        (frame,) = await self._frames(bundled, 40)
        self.assertTrue(frame.startswith(BUNDLE_HEAD))
        self.assertEqual(_texts([frame]), texts)
        frames = await self._frames(plain, 40)
        self.assertEqual([_texts([frame]) for frame in frames], [[text] for text in texts])
        self.assertFalse(any(frame.startswith(BUNDLE_HEAD) for frame in frames))

        # A sender that is not busy queues one frame: it goes out as
        # it is (``_delta_frames`` checks that), at once.
        self._burst(["alone"])
        self.assertEqual(_texts(await self._frames(bundled, 1)), ["alone"])
        await self._nothing_queued()

    async def test_what_cannot_join_keeps_its_place(self) -> None:
        """A frame too big for a bundle travels alone, between the bundles around it."""
        page = await self._page(bundle=True)
        big = "b" * (BUNDLE_CHARS + 1)
        self._burst(["a0", "a1", big, "a2", "a3"])
        frames = await self._frames(page, 5)
        self.assertEqual(
            [_texts([frame]) for frame in frames], [["a0", "a1"], [big], ["a2", "a3"]],
        )
        self.assertFalse(frames[1].startswith(BUNDLE_HEAD), "the big frame is no bundle")

        # A bundle is never bigger than a part: a burst that does not
        # fit in one goes out as several, and the last frame alone.
        third = ["c" * (BUNDLE_CHARS // 3) + str(n) for n in range(5)]
        self._burst(third)
        frames = await self._frames(page, 5)
        self.assertEqual([_texts([frame]) for frame in frames], [third[:2], third[2:4], third[4:]])
        self.assertLessEqual(max(len(frame) for frame in frames), PART_CHARS)

    async def _machine(self) -> mach.Machine:
        """This daemon, registered as the machine ``box`` of this process."""
        mach.save_machines([])
        self.addCleanup(mach.save_machines, [])
        self.addAsyncCleanup(asyncio.to_thread, mach.close_links)
        return (await asyncio.to_thread(
            mach.add_and_introduce, "box", f"https://127.0.0.1:{self.port}", PASSWORD,
        )).machine

    async def test_a_local_client_and_a_machine_stream_take_bundles(self) -> None:
        """The local client and a machine's stream of a tab get the burst as one frame too.

        A stream of the machine that named no tab stands for no user,
        and is queued nothing of the burst.
        """
        link = mach.link_for(await self._machine())
        peers = [
            await asyncio.to_thread(local_endpoint.connect, self.endpoint_file, bundle=True),
            await asyncio.to_thread(_open_tab_stream, link, True),
            # Readers that take a frame at a time: a client of an older
            # version, a stream that is no relay.
            await asyncio.to_thread(local_endpoint.connect, self.endpoint_file),
            await asyncio.to_thread(_open_tab_stream, link),
        ]
        unnamed = await asyncio.to_thread(link.open_connection, bundle=True)
        for peer in (*peers, unnamed):
            self.addAsyncCleanup(asyncio.to_thread, peer.close)
        texts = [f"t{n}" for n in range(30)]
        self._burst(texts)

        for peer in peers[:2]:
            (frame,) = await self._frames(peer, 30)
            self.assertTrue(frame.startswith(BUNDLE_HEAD))
            self.assertEqual(_texts([frame]), texts)
        for peer in peers[2:]:
            frames = await self._frames(peer, 30)
            self.assertEqual([_texts([frame]) for frame in frames], [[text] for text in texts])
        self.assertEqual(await asyncio.to_thread(_deltas_before_pong, unnamed), [])

    async def test_what_names_a_guests_tab_reaches_the_local_clients_of_that_tab(self) -> None:
        """An event stamped with no tab that names another user's tab: to that tab's local clients.

        One that names a tab of the owner's reaches every local client.
        """
        self.assertTrue(self.server._agent_server.tab_registry.claim("tab-guest", "g@example.org"))
        clients = [
            await asyncio.to_thread(local_endpoint.connect, self.endpoint_file) for _ in range(2)
        ]
        for client in clients:
            self.addAsyncCleanup(asyncio.to_thread, client.close)
        addressed = partial(_new_tabs_before_pong, clients[0], tabId="tab-guest")
        self.assertEqual(await asyncio.to_thread(addressed), [])
        for parent, tab in (("tab-guest", "guests-sub"), (TAB, "owners-sub")):
            self.printer.broadcast({"type": "new_tab", "parent_tab_id": parent, "tab_id": tab})
        self.assertEqual(await asyncio.to_thread(addressed), ["guests-sub", "owners-sub"])
        self.assertEqual(
            await asyncio.to_thread(_new_tabs_before_pong, clients[1]), ["owners-sub"],
        )

    async def test_the_readers_of_a_bundle_hand_out_its_frames_one_by_one(self) -> None:
        """``daemon_client`` and the relay of a machine's stream: every frame, in order.

        A line that is no JSON is skipped as such a frame on its own
        is, and a frame that came in parts is handed out whole.
        """
        client = await asyncio.to_thread(
            local_endpoint.connect, self.endpoint_file, parts=True, bundle=True,
        )
        self.addAsyncCleanup(asyncio.to_thread, client.close)
        inbox = daemon_client._Inbox(client, self.endpoint_file, "")
        relayed = await asyncio.to_thread(_Collected, await self._machine())
        self.addAsyncCleanup(asyncio.to_thread, relayed.close)
        await asyncio.to_thread(relayed.send, json.loads(NAMES_THE_TAB))
        for _ in range(100):
            if any('"pong"' in frame for frame in relayed.frames):
                break
            await asyncio.sleep(0.05)
        big = "b" * (PART_CHARS + 1)
        self._burst(["t0", "t1"])
        for reader in list(self.printer._bundle_clients):
            self.printer._schedule_send(reader, "no json")
        self._burst(["t2", big, "t3", "t4"])

        texts = ["t0", "t1", "t2", big, "t3", "t4"]
        self.assertEqual(await asyncio.to_thread(_inbox_texts, inbox, 6), texts)
        for _ in range(100):
            if len(relayed.frames) >= 6:
                break
            await asyncio.sleep(0.05)
        self.assertEqual(_texts(relayed.frames), texts)

    async def test_a_client_that_left_takes_its_open_bundle_with_it(self) -> None:
        """Frames queued for a client that is removed before they are sent are dropped with it."""
        page = await self._page(bundle=True)
        other = await self._page(bundle=True)
        endpoint = self._endpoint(page)
        self._burst(["x0", "x1", "x2"])
        self.assertIn(endpoint, self.printer._open_bundles)
        self.printer.remove_client(endpoint)
        self.assertNotIn(endpoint, self.printer._open_bundles)
        # Nor is a frame queued for it from now on written.  Its socket
        # is still open: it carries what is written to it directly here
        # and at the end, and nothing between the two.
        self.printer._schedule_send(endpoint, _delta("late"))
        await self.printer._timed_send(endpoint, _delta("bye"))
        self.assertEqual(_texts(await self._frames(other, 3)), ["x0", "x1", "x2"])
        self._burst(["y0", "y1"])
        self.assertEqual(_texts(await self._frames(other, 2)), ["y0", "y1"])
        await self._nothing_queued()
        self.assertNotIn(endpoint, self.printer._send_backlog)
        await self.printer._timed_send(endpoint, _delta("end"))
        self.assertEqual(await asyncio.to_thread(_deltas_until, page, "end"), ["bye", "end"])

        # A client whose socket fails under a frame leaves inside that
        # send, with the sends queued for it; the sends of the others
        # that wait behind it in the outbox start all the same.
        failed = self._endpoint(await self._page(bundle=False))
        failed.transport.abort()
        self._burst(["z0", "z1"])
        self.assertEqual(_texts(await self._frames(other, 2)), ["z0", "z1"])
        await self._nothing_queued()
        self.assertNotIn(failed, self.printer._pending_sends)

    async def test_a_send_that_waits_is_cancelled_with_its_client(self) -> None:
        """A send that waits for its turn writes nothing once its client was removed.

        Removed by another thread, the client's waiting sends are
        cancelled on the loop.  Removed on the loop, they are cancelled
        before the removal returns, also one whose turn has just come:
        a client that is told it is no longer admitted is written that
        and nothing after it.
        """
        for on_loop in (False, True):
            page = await self._page(bundle=False)
            endpoint = self._endpoint(page)
            lock = self.printer.send_lock(endpoint)
            await lock.acquire()
            self._burst(["waits"])
            await asyncio.sleep(0.05)
            self.assertTrue(lock._waiters, "the send does not wait for its turn")
            if on_loop:
                lock.release()
                self.printer.remove_client(endpoint)
            else:
                await asyncio.to_thread(self.printer.remove_client, endpoint)
                lock.release()
            await self.printer._timed_send(endpoint, _delta("bye"))
            await asyncio.sleep(0.05)
            await self.printer._timed_send(endpoint, _delta("end"))
            self.assertEqual(await asyncio.to_thread(_deltas_until, page, "end"), ["bye", "end"])

    async def test_a_send_that_fails_while_it_waits_gives_its_place_to_the_next(self) -> None:
        """A replay slot that ends in an error fails its own send: the next frames are written."""
        page = await self._page(bundle=True)
        slot: ConcurrentFuture[str] = ConcurrentFuture()
        self.printer._schedule_send(self._endpoint(page), slot)
        send = cast(list[Any], self.printer._outbox)[-1][0]
        self._burst(["t0", "t1"])
        await asyncio.sleep(0.05)
        slot.set_exception(ValueError("no replay"))
        with self.assertRaises(ValueError):
            await asyncio.wrap_future(send)
        self.assertEqual(_texts(await self._frames(page, 2)), ["t0", "t1"])
        await self._nothing_queued()

    async def test_every_viewer_gets_the_frames_in_the_order_they_were_queued(self) -> None:
        """One wake-up of the loop starts every send queued before it came, in the order queued.

        A burst from the event loop is one send to the page that takes
        bundles and a send per frame to each page that does not: all
        of them wait in the outbox that the first one woke the loop
        for.  The events that two threads emit at once reach every
        page in one and the same order, each thread's own as emitted.
        """
        pages = [await self._page(bundle=True), await self._page(False), await self._page(False)]
        bundled, *plain = (self._endpoint(page) for page in pages)
        await self._nothing_queued()
        texts = [f"b{n}" for n in range(6)]
        self._burst(texts)
        queued: dict[ServerConnection, list[list[str]]] = {}
        for _fut, _context, endpoint, payload, _ahead, _user in self.printer._outbox or []:
            sent = _texts(payload.frames if isinstance(payload, _Bundle) else [cast(str, payload)])
            if sent:
                queued.setdefault(endpoint, []).append(sent)
        alone = [[text] for text in texts]
        self.assertEqual(queued, {bundled: [texts], plain[0]: alone, plain[1]: alone})
        for page in pages:
            self.assertEqual(_texts(await self._frames(page, 6)), texts)

        emitters = [
            threading.Thread(target=_emit, args=(self.printer, name, 200, [])) for name in "pq"
        ]
        for emitter in emitters:
            emitter.start()
        orders = [_texts(await self._frames(page, 400)) for page in pages]
        for emitter in emitters:
            await asyncio.to_thread(emitter.join)
        self.assertEqual(orders[1:], orders[:1] * 2)
        for name in "pq":
            self.assertEqual(
                [text for text in orders[0] if text[0] == name], [f"{name}{n}" for n in range(200)],
            )

    async def test_a_queue_of_thousands_is_started_in_slices_between_which_a_ping_is_answered(
        self,
    ) -> None:
        """One outbox of thousands of sends: the loop answers a ping before it has started them all.

        The ping is in the daemon's socket when the frames are queued.  A page removed after the
        first slice gets what was started for it by then; a burst queued then follows the first.
        """
        asker, other, leaver = [await self._page(bundle=False) for _ in range(3)]
        left = self._endpoint(leaver)
        await self._nothing_queued()
        first = [f"f{n}" for n in range(3000)]
        second = [f"s{n}" for n in range(300)]
        asker.send(json.dumps({"type": "ping", "password": PASSWORD}))
        self._burst(first)
        await asyncio.sleep(0)  # the loop's turn for the first slice
        self.printer.remove_client(left)
        self._burst(second)
        asked, seen = await asyncio.gather(
            asyncio.to_thread(_deltas_and_pongs, asker, second[-1]),
            asyncio.to_thread(_deltas_and_pongs, other, second[-1]),
        )
        self.assertEqual(seen, first + second)
        self.assertIn("pong", asked[:len(first)])
        asked.remove("pong")
        self.assertEqual(asked, first + second)
        await self._nothing_queued()
        await self.printer._timed_send(left, _delta("end"))
        started = await asyncio.to_thread(_deltas_until, leaver, "end")
        self.assertLess(len(started), len(first))
        self.assertEqual(started, [*first[:len(started) - 1], "end"])

    async def test_a_flood_from_a_thread_reaches_every_viewer_whole_and_in_order(self) -> None:
        """Thousands of numbered events to one page, then to four that the daemon outruns.

        A page on this machine, one over TLS, a deflated visitor and one more page are read one
        after the other: megabytes wait for each, more than a socket holds.  A fifth page leaves.
        """
        # A page waits unread for as long as this machine takes to read those before it: 13 s
        # on an idle Windows machine, a minute on one that runs forty test processes.  The
        # daemon gives up a peer that leaves a ping unanswered for 10 s or its socket unread for
        # 30 s, which other tests are about: here a page may wait.
        self.printer._send_timeout = 3600.0
        self.addCleanup(setattr, web_server, "_WS_PING_TIMEOUT", web_server._WS_PING_TIMEOUT)
        web_server._WS_PING_TIMEOUT = 3600.0
        pages = [await self._page(bundle=False)]
        few: list[str] = []
        await asyncio.to_thread(_emit, self.printer, "a", 2000, few)
        self.assertEqual(await asyncio.to_thread(_deltas_until, pages[0], few[-1]), few)
        pages += [
            await self._page(bundle=False, tls=True),
            await self._page(bundle=False, visitor=True),
            await self._page(bundle=False),
        ]
        leaver = await self._page(bundle=False)
        name = "flood " * 400
        many: list[str] = []
        emitter = threading.Thread(target=_emit, args=(self.printer, name, 2500, many))
        with self.assertNoLogs(level="ERROR"):
            emitter.start()
            await asyncio.to_thread(_deltas_until, leaver, f"{name}9")
            await asyncio.to_thread(leaver.close)
            await asyncio.to_thread(emitter.join)
            for page in pages:
                self.assertEqual(await asyncio.to_thread(_deltas_until, page, many[-1]), many)
            self._burst(["after"])
            for page in pages:
                self.assertEqual(await asyncio.to_thread(_deltas_until, page, "after"), ["after"])
            await self._nothing_queued()
            gc.collect()

    async def test_the_daemon_stops_between_two_slices_of_its_queue(self) -> None:
        """Stopped with thousands of sends not started: it stops, and its pages are closed."""
        pages = [await self._page(bundle=False) for _ in range(2)]
        with self.assertNoLogs(level="ERROR"):
            self._burst([f"q{n}" for n in range(4000)])
            closed = asyncio.gather(
                *(asyncio.to_thread(_deltas_until, page, "never sent") for page in pages),
                return_exceptions=True,
            )
            await asyncio.sleep(0)
            await asyncio.wait_for(self.server.stop_async(), 30)
            for outcome in await closed:
                self.assertIsInstance(outcome, ConnectionClosed)
            gc.collect()

    async def test_a_stop_as_a_thread_wakes_the_loop_strands_no_send(self) -> None:
        """The runner's Stop landing between the queueing of a send and the loop's wake-up.

        The Stop is raised once the send is handed over: the page it
        was queued for gets the frame, the thread unwinds out of its
        fan-out (the pages after that one are not sent the event, as
        before), and the loop goes on sending.
        """
        pages = [await self._page(bundle=True) for _ in range(3)]
        await self._nothing_queued()
        emitted: list[str] = []
        raised: list[BaseException] = []
        emitter = threading.Thread(
            target=_emit_until_stopped, args=(self.printer, emitted, raised),
        )
        emitter.start()
        await asyncio.to_thread(emitter.join)
        self.assertEqual([type(exc) for exc in raised], [KeyboardInterrupt])
        stopped = f"s{len(emitted)}"
        self._burst(["after"])
        received = [await asyncio.to_thread(_deltas_until, page, "after") for page in pages]
        self.assertIn([*emitted, stopped, "after"], received)
        for texts in received:
            self.assertIn(texts, ([*emitted, "after"], [*emitted, stopped, "after"]))
        await self._nothing_queued()

    async def test_the_frames_that_joined_count_against_the_clients_budget(self) -> None:
        """A client with more queued than its budget is dropped, bundles or not."""
        page = await self._page(bundle=True)
        self.printer._max_send_backlog = 10_000
        self._burst(["z" * 100] * 200)
        with self.assertRaises(ConnectionClosed):
            await self._frames(page, 201)
        self.assertEqual(self.printer._bundle_clients, set())
        self.assertEqual(self.printer._open_bundles, {})

    async def test_a_short_frame_is_written_at_once_where_send_would_not_wait(self) -> None:
        """What is written in a plain call, and what is left to ``send`` and why."""
        page = await self._page(bundle=False)
        endpoint = self._endpoint(page)
        await self._nothing_queued()
        self.assertTrue(endpoint.write_at_once(_delta("now")))
        # The longest such frame, of the characters that take the most
        # bytes: under what a connection may have unsent before a send
        # waits, with room for what deflate and TLS would add.
        smileys = "\U0001f600" * (_AT_ONCE_CHARS - len(_delta("")))
        longest = json.dumps({"type": "text_delta", "text": smileys}, ensure_ascii=False)
        self.assertEqual(len(longest), _AT_ONCE_CHARS)
        _low, high = endpoint.transport.get_write_buffer_limits()
        self.assertLess(len(longest.encode()) + 1024, high)
        self.assertTrue(endpoint.write_at_once(longest))
        self.assertFalse(endpoint.write_at_once(longest + " "), "a longer frame")

        # Unsent bytes: a frame of 32 MiB that no socket takes at once
        # is still being sent when the short one comes.
        big = "b" * (1 << 25)
        sending = asyncio.Task(self.printer._timed_send(endpoint, _delta(big)), eager_start=True)
        self.assertGreater(endpoint.transport.get_write_buffer_size(), 0)
        self.assertFalse(endpoint.write_at_once(_delta("early")), "unsent bytes")
        texts = asyncio.create_task(asyncio.to_thread(_deltas_until, page, "end"))
        self.assertTrue(await sending)
        await self.printer._timed_send(endpoint, _delta("end"))
        self.assertEqual(await texts, ["now", smileys, big, "end"])

        # A connection that is closing or closed: ``send`` raises its error.
        left = await self._page(bundle=False)
        closed = self._endpoint(left)
        await asyncio.to_thread(left.close)
        await closed.wait_closed()
        self.assertIsNot(closed.state, State.OPEN)
        self.assertFalse(closed.write_at_once(_delta("late")), "a closed connection")
        aborted = self._endpoint(await self._page(bundle=False))
        aborted.transport.abort()
        self.assertIs(aborted.state, State.OPEN)
        self.assertFalse(aborted.write_at_once(_delta("late")), "a closing transport")

    async def test_a_send_that_waits_for_nothing_is_made_in_plain_calls(self) -> None:
        """What a queued send does without a task, and what it leaves to one and why."""
        page = await self._page(bundle=True)
        endpoint = self._endpoint(page)
        await self._nothing_queued()
        at_once = self.printer._sent_at_once
        self.assertTrue(at_once(endpoint, _delta("s0"), ""))
        # A frame for a user the client is not: the send is over, and wrote nothing.
        self.assertTrue(at_once(endpoint, _delta("for a guest"), "guest@example.com"))
        slot: ConcurrentFuture[str] = ConcurrentFuture()
        self.assertFalse(at_once(endpoint, slot, ""), "a replay slot")
        self.assertFalse(at_once(endpoint, _delta("l" * _AT_ONCE_CHARS), ""), "a long frame")
        lock = self.printer.send_lock(endpoint)
        await lock.acquire()
        self.assertFalse(at_once(endpoint, _delta("behind"), ""), "another send's turn")
        lock.release()

        # Unsent bytes (a frame of 32 MiB that no socket takes at once):
        # the bundle is closed, as its turn has come, and left to the
        # task, which writes it behind them, once.
        big = "b" * (1 << 25)
        sending = asyncio.Task(self.printer._timed_send(endpoint, _delta(big)), eager_start=True)
        self._burst(["u0", "u1"])
        bundle = self.printer._open_bundles[endpoint]
        self.assertFalse(at_once(endpoint, bundle, ""), "unsent bytes")
        self.assertNotIn(endpoint, self.printer._open_bundles)
        texts = asyncio.create_task(asyncio.to_thread(_deltas_until, page, "end"))
        self.assertTrue(await sending)
        self._burst(["end"])
        self.assertEqual(await texts, ["s0", big, "u0", "u1", "end"])
        await self._nothing_queued()

        # A frame the library refuses (it writes no message while a
        # fragmented one is being sent) and a client that cannot be
        # asked about: each client is dropped within its send, and the
        # sends behind it in the outbox are made all the same.
        other = await self._page(bundle=False)
        refused = self._endpoint(await self._page(bundle=False))
        unknown = self._endpoint(await self._page(bundle=False))
        await self._nothing_queued()
        sent, gate = asyncio.Event(), asyncio.Event()
        fragmented = asyncio.create_task(ServerConnection.send(refused, _fragments(sent, gate)))
        await sent.wait()
        self.printer.revoked = partial(_cannot_tell, unknown)
        for client in (refused, unknown, self._endpoint(other)):
            self.printer._schedule_send(client, _delta("r0"))
        self.assertEqual(_texts(await self._frames(other, 1)), ["r0"])
        for dropped in (refused, unknown):
            self.assertNotIn(dropped, self.printer._pending_sends)
            self.assertTrue(dropped.transport.is_closing())
        gate.set()
        await asyncio.wait([fragmented])
        await self._nothing_queued()

    async def _sealed_stream(
        self, link: mach.MachineLink,
    ) -> tuple[ClientConnection, _HeadAwareServerConnection]:
        """A new stream of *link* and the daemon's connection of it, whose frames are sealed."""
        before = set(self.printer._remote_clients)
        stream = await asyncio.to_thread(link.open_connection)
        self.addAsyncCleanup(asyncio.to_thread, stream.close)
        await self._nothing_queued()
        (sealed,) = set(self.printer._remote_clients) - before
        assert isinstance(sealed, _HeadAwareServerConnection) and sealed.channel
        return stream, sealed

    async def test_a_machine_links_short_frame_is_sealed_and_written_at_once(self) -> None:
        """A sealed frame goes out in the call, in its place; one that cannot ends the link."""
        link = mach.link_for(await self._machine())
        stream, sealed = await self._sealed_stream(link)
        self.assertTrue(sealed.write_at_once(_delta("s0")))
        await sealed.send(_delta("s1"))
        async with sealed._sealing:  # a send is sealing: the frame is left to queue behind it
            self.assertFalse(sealed.write_at_once(_delta("behind")))
        self.assertTrue(sealed.write_at_once(_delta("s2")))
        self.assertEqual(await asyncio.to_thread(_deltas_until, stream, "s2"), ["s0", "s1", "s2"])

        # A channel that has ended seals nothing more.
        channel = sealed.channel
        assert channel is not None
        with self.assertRaises(machine_channel.ChannelError):
            channel.open("in the clear")
        with self.assertRaises(ConnectionClosed):
            sealed.write_at_once(_delta("refused"))
        self.assertTrue(sealed.transport.is_closing())

        # A frame that was sealed, so counted, and not written: the
        # library writes no message while a fragmented one is being sent.
        _stream, counted = await self._sealed_stream(link)
        sent, gate = asyncio.Event(), asyncio.Event()
        fragmented = asyncio.create_task(ServerConnection.send(counted, _fragments(sent, gate)))
        await sent.wait()
        with self.assertRaises(ExceptionGroup):
            counted.write_at_once(_delta("counted"))
        self.assertTrue(counted.transport.is_closing())
        gate.set()
        await asyncio.wait([fragmented])

    async def test_short_and_long_frames_keep_their_order_on_every_connection(self) -> None:
        """Frames written at once and frames ``send`` writes, one after the other, to each peer.

        A page on this machine, a visitor whose frames are deflated
        (one deflate window for both ways of writing), the local
        client, and a machine's stream, where every frame is sealed.
        """
        link = mach.link_for(await self._machine())
        peers = [
            await self._page(bundle=False),
            await self._page(bundle=False, visitor=True),
            await asyncio.to_thread(local_endpoint.connect, self.endpoint_file),
            await asyncio.to_thread(_open_tab_stream, link),
        ]
        for peer in peers[2:]:
            self.addAsyncCleanup(asyncio.to_thread, peer.close)
        long = "long " * _AT_ONCE_CHARS
        texts = ["s0", long, "s1", "s2", long + "!", "s3"]
        for _ in range(3):
            self._burst(texts)
            for peer in peers:
                frames = await self._frames(peer, len(texts))
                self.assertEqual([_texts([frame]) for frame in frames], [[text] for text in texts])
            await self._nothing_queued()


class TestOutboxOfAPrinter(IsolatedAsyncioTestCase):
    """A printer of the test's own with one WebSocket client: no daemon sends anything besides."""

    async def asyncSetUp(self) -> None:
        self.printer = WebPrinter()
        self.printer._loop = asyncio.get_running_loop()
        endpoints: asyncio.Queue[ServerConnection] = asyncio.Queue()
        server = await serve(partial(_serve_client, self.printer, endpoints), "127.0.0.1", 0)
        self.addAsyncCleanup(server.wait_closed)
        self.addCleanup(server.close)
        port = next(iter(server.sockets)).getsockname()[1]
        self.client = await connect_on_loop(f"ws://127.0.0.1:{port}")
        self.addAsyncCleanup(self.client.close)
        self.endpoint = await endpoints.get()

    async def _received(self) -> str:
        """The next frame the client receives."""
        return str(await asyncio.wait_for(self.client.recv(), 5))

    async def test_a_frame_is_written_in_the_context_of_the_thread_that_queued_it(self) -> None:
        """Two threads' sends in one outbox: each one is started in the context of its thread.

        The printer asks whether a client is revoked before each frame
        is written to it, as the daemon has it ask about the password
        sessions.  It asks in the context of the thread that queued the
        frame (the user that thread runs for,
        :mod:`kiss.core.user_context`), not in that of the thread whose
        send woke the loop.
        """
        senders: list[str] = []
        self.printer.revoked = partial(_note_sender, senders)
        for name in ("ann", "bob"):
            sender = threading.Thread(target=_send_as, args=(self.printer, self.endpoint, name))
            sender.start()
            sender.join()  # the loop is held here: both sends wait in one outbox
        self.assertEqual(len(self.printer._outbox or []), 2)
        self.assertEqual([await self._received(), await self._received()], ["ann", "bob"])
        self.assertEqual(senders, ["ann", "bob"])

        # A send that a thread queues alone, outside the fan-out of an
        # event, wakes the loop itself: nothing else would.
        await asyncio.to_thread(self.printer._schedule_send, self.endpoint, "alone")
        self.assertEqual(await self._received(), "alone")

    async def test_an_outbox_left_with_a_loop_that_stopped_holds_no_send_of_the_next_loop(
        self,
    ) -> None:
        """A send queued as its loop stops stays in that loop's outbox, and stays alone there.

        The loop was woken for the outbox and never took it.  An event
        emitted while the printer still has that loop is queued for
        nobody.  The sends queued for the loop the printer is given
        next are not put behind that send: they open an outbox of the
        new loop's.
        """
        stopped = asyncio.new_event_loop()
        self.addCleanup(stopped.close)
        gone = cast(ServerConnection, object())
        self.printer.add_client(gone)
        self.printer._loop = stopped
        stopped.call_soon(_send_and_stop, self.printer, stopped, gone)
        runner = threading.Thread(target=stopped.run_forever)
        runner.start()
        runner.join()
        self.printer.broadcast({"type": "text_delta", "text": "unsent", "tabId": TAB})
        self.assertEqual(len(self.printer._outbox or []), 1)
        self.printer._loop = asyncio.get_running_loop()
        self.assertIs(self.printer._outbox_loop, stopped)
        self.assertEqual(len(self.printer._outbox or []), 1)
        self.printer._schedule_send(self.endpoint, "next")
        self.assertEqual(await self._received(), "next")

    async def test_a_loop_that_stopped_between_two_slices_holds_up_no_send_of_the_next_loop(
        self,
    ) -> None:
        """The slice a loop had booked when it stopped never comes: the next loop books its own."""
        stopped = asyncio.new_event_loop()
        self.addCleanup(stopped.close)
        gone = cast(ServerConnection, object())
        self.printer.add_client(gone)
        self.printer.revoked = partial(operator.is_, gone)
        self.printer._loop = stopped
        stopped.call_soon(_flood_and_stop, self.printer, stopped, gone)
        runner = threading.Thread(target=stopped.run_forever)
        runner.start()
        runner.join()
        self.printer._loop = asyncio.get_running_loop()
        self.printer._schedule_send(self.endpoint, "next")
        self.assertEqual(await self._received(), "next")
