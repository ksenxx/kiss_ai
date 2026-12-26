# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E test: a long transcript travels as slices of its events to a client that gathers them.

A frame with a long ``events`` list (the replay of a chat, the task
next to the one on screen, a piece of a lazily loaded transcript) is
serialised event by event
(:func:`kiss.agents.sorcar.local_endpoint.frame_text`).  A client that
named ``"slices": true`` where it names ``parts`` (the page and the
local client in their ``auth`` frame, a machine's stream of a tab in
its sealed role) is sent ``slice`` frames of a part at most each, then
the frame itself with its last events
(:class:`~kiss.agents.sorcar.local_endpoint.Transcript`); it gathers
the events and hands out the one frame.  Every other client is sent
what it was sent before, byte for byte: the frame in parts, or whole.
An event that a replay measured holds its text
(:class:`~kiss.agents.sorcar.local_endpoint.SerialisedEvent`), which
the frame is then made of: the same characters, as long as the event
is not changed.

Real daemons (:class:`RemoteAccessServer`; one of them a process of
its own, behind a machine link), real WebSocket clients and a real
local client; a real ``websockets`` server and a throttled reader for
what happens while a transcript is under way.  No mocks.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import json
import os
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from websockets.sync.client import ClientConnection, connect

import kiss.agents.sorcar.machines as mach
import kiss.agents.sorcar.persistence as th
import kiss.core.user_config as vc
from kiss.agents.sorcar import daemon_client, local_endpoint
from kiss.agents.sorcar.event_text import SerialisedEvent, serialised
from kiss.agents.sorcar.local_endpoint import (
    PART_CHARS,
    EventTexts,
    FrameJoiner,
    Transcript,
    frame_parts,
    frame_text,
)
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.conftest import no_verify_ssl, sign_in
from kiss.tests.server.test_send_bundles import _Collected
from kiss.tests.server.test_send_parts_slow_reader import _SlowReaderCase
from kiss.tests.server.test_urgent_reply_lane import OTHER, OWNER, _WireReader
from kiss.tests.server.test_web_server_tab_mirroring import TabMirroringBase

PASSWORD = "pw-remote-0123456789"
TAB = "tab-t"
NAMES_THE_TAB = {"type": "ping", "tabId": TAB, "user": "", "isOwner": True}
"""What a machine's stream sends first here, as a relay's first command does: a command of
the owner's that names the tab.  A machine's peer is sent a tab's frames only once it stands
for the tab's user (``WebPrinter._is_sent_locked``)."""


def _open_tab_stream(link: mach.MachineLink, **said: bool) -> ClientConnection:
    """A stream of *link* with the capabilities *said* that named the tab and was answered."""
    stream = link.open_connection(**said)
    stream.send(json.dumps(NAMES_THE_TAB))
    _frame(stream, "pong")
    return stream


def _steps(count: int, chars: int = 600) -> list[dict[str, Any]]:
    """The stored events of *count* tool calls, each with *chars* of output deflate cannot shrink.

    The commands hold what JSON escapes: a quote, a backslash, letters past ASCII.
    """
    events: list[dict[str, Any]] = []
    for n in range(count):
        events.append({
            "type": "tool_call", "name": "Bash", "callId": n, "command": f'echo "{n}" \\ é 😀',
        })
        events.append({
            "type": "tool_result", "content": base64.b64encode(os.urandom(chars * 3 // 4)).decode(),
            "is_error": False, "tool_name": "Bash",
        })
    return events


def _replay(events: Any) -> dict[str, Any]:
    """A ``task_events`` frame of *events* for :data:`TAB`, keyed as a real one around them."""
    return {
        "type": "task_events", "task": "a long task", "task_id": "t-1", "extra": "",
        "events": events, "run_continues": False, "tabId": TAB,
    }


def _slices(frame: dict[str, Any]) -> list[str]:
    """The frames that carry the long transcript *frame* to a client that gathers slices."""
    text = frame_text(frame)
    assert isinstance(text, Transcript)
    return text.slices


def _open_page(port: int, **said: bool) -> ClientConnection:
    """Connect a page that names the capabilities *said*, signed in and answered once."""
    page = connect(f"wss://127.0.0.1:{port}/ws", ssl=no_verify_ssl(), max_size=None)
    page.send(json.dumps({"type": "auth", "password": PASSWORD, **said}))
    _say(page, type="ping")
    _frame(page, "pong")
    return page


def _say(page: ClientConnection, **cmd: Any) -> None:
    """Send the command *cmd* as a page that is signed in does."""
    page.send(json.dumps({**cmd, "password": PASSWORD}))


def _frame(peer: ClientConnection, kind: str) -> dict[str, Any]:
    """The next frame of type *kind* that *peer* receives whole."""
    while True:
        frame: dict[str, Any] = json.loads(peer.recv(30))
        if frame["type"] == kind:
            return frame


def _wire(peer: ClientConnection, kind: str, **fields: Any) -> list[str]:
    """The wire frames that carry the next *kind* frame with *fields* to *peer*, as they came.

    Its parts; or its slices (a long one in parts) and the frame that
    ends them.  What else the daemon sends meanwhile is left out: its
    heartbeat, what a page is told on connecting (in parts when it is
    long), the transcript of another task.
    """
    wire: list[str] = []
    frame: list[str] = []  # the wire frames of the frame being read: its parts, or itself
    while True:
        frame.append(str(peer.recv(30)))
        msg = json.loads(frame[-1])
        if msg["type"] == "part":
            if msg.get("more"):
                continue
            msg = json.loads("".join(json.loads(part)["data"] for part in frame))
        if msg["type"] in ("slice", kind):
            wire += frame
        frame = []
        if msg["type"] == kind:
            if all(msg.get(key) == value for key, value in fields.items()):
                return wire
            wire = []


def _gathered(wire: list[str]) -> tuple[dict[str, Any], str]:
    """The frame that a receiver makes of the *wire* frames of one, and the text a relay hands on.

    A relay (it passes the text of its frames) decodes the same frame
    but for the events of a transcript that came in slices, which it
    keeps as text only.
    """
    reader, relay = FrameJoiner(), FrameJoiner()
    *pieces, whole = [reader.feed(json.loads(text)) for text in wire]
    assert whole is not None and not any(pieces), "one frame, completed by its last wire frame"
    *pieces, handed_on = [relay.feed(json.loads(text), text) for text in wire]
    assert handed_on is not None and not any(pieces)
    frame, relayed = whole[0], handed_on[0]
    assert isinstance(frame, dict) and isinstance(relayed, dict)
    assert list(relayed) == list(frame)
    assert {**relayed, "events": frame["events"]} == frame
    assert relayed == frame or isinstance(relayed["events"], EventTexts)
    return frame, handed_on[1]


def _sliced(wire: list[str]) -> tuple[dict[str, Any], str]:
    """Check that *wire* is one transcript in slices; return the frame it makes and its text.

    Slices of one id, none bigger than a part, then the frame with
    ``sliced`` as its last key.  A receiver hands out that frame with
    the events of all of them and without the key; its text is what
    ``json.dumps`` writes for it, and can go on in slices.
    """
    *slices, last = [json.loads(text) for text in wire]
    assert slices, "at least one slice precedes the frame"
    assert all(list(piece) == ["type", "id", "events"] for piece in slices), wire[0][:99]
    assert {(piece["type"], piece["id"]) for piece in slices} == {("slice", last["sliced"])}
    assert list(last)[-1] == "sliced"
    assert max(map(len, wire)) <= PART_CHARS
    frame, text = _gathered(wire)
    assert list(frame) == list(last)[:-1]
    assert isinstance(text, Transcript) and text == json.dumps(frame)
    return frame, text


class _DaemonCase(TabMirroringBase):
    """One real daemon that takes a machine: it has a remote password."""

    async def _start_server(self) -> None:
        vc.save_config({"remote_password": PASSWORD})
        await super()._start_server()
        assert self.server is not None
        self.printer = self.server._printer
        self.endpoint_file = Path(self.tmpdir) / "sorcar-local.json"

    async def _open(self, opener: Callable[..., ClientConnection], *args: Any, **kwargs: Any,
                    ) -> ClientConnection:
        """A peer that *opener* connects off the event loop, closed with the test."""
        peer = await asyncio.to_thread(opener, *args, **kwargs)
        self.addAsyncCleanup(asyncio.to_thread, peer.close)
        return peer

    async def _page(self, **said: bool) -> ClientConnection:
        """A signed-in page of the daemon that names the capabilities *said*."""
        return await self._open(_open_page, self.port, **said)

    async def _wire(self, peer: ClientConnection, kind: str, **fields: Any) -> list[str]:
        """The wire frames that carry the next *kind* frame with *fields* to *peer*."""
        return await asyncio.to_thread(_wire, peer, kind, **fields)


class TestReplaysInSlices(_DaemonCase):
    """The frames with a list of events that a daemon sends its pages, long and short."""

    async def test_each_viewer_of_a_tab_gets_a_replay_as_it_takes_it(self) -> None:
        """Slices to the page that gathers them, parts or the whole frame to the others."""
        long_task, chat_id = th._add_task("A long task")
        steps = _steps(300)
        for event in steps:
            th._queue_chat_event(event, long_task)
        th._save_task_result("success: long", long_task)
        short_task, _ = th._add_task("A short task", chat_id=chat_id)
        th._save_task_result("success: short", short_task)
        whole = await self._page()
        joined = await self._page(parts=True)
        sliced = await self._page(parts=True, slices=True)
        _say(whole, type="ready", tabId="", restoredTabs=[])
        _say(whole, type="openTab", tabId=TAB, title="new chat")
        _say(whole, type="resumeSession", chatId=chat_id, taskId=short_task, tabId=TAB)
        # A short transcript is the plain frame, to each of them.
        (short,) = await self._wire(whole, "task_events", task_id=short_task)
        self.assertNotIn("sliced", json.loads(short))
        for page in (joined, sliced):
            self.assertEqual(await self._wire(page, "task_events", task_id=short_task), [short])

        # The task before it, which each page asks for and is answered alone.
        answers = []
        for page in (joined, sliced):
            _say(page, type="getAdjacentTask", tabId=TAB, taskId=short_task, direction="prev")
            answers.append(await self._wire(page, "adjacent_task_events"))
        before, text = _gathered(answers[0])
        self.assertEqual(answers[0], frame_parts(text))
        self.assertEqual(text, json.dumps(before))
        self.assertEqual(before["task_id"], long_task)
        gathered, _text = _sliced(answers[1])
        self.assertEqual(list(gathered), list(before))
        self.assertEqual({**gathered, "ts": 0}, {**before, "ts": 0})

        # A piece of a transcript loaded lazily: the same text either way.
        for page in (joined, sliced):
            _say(page, type="getTaskEvents", tabId=TAB, taskId=long_task, seg=-1, token="piece")
        in_parts = await self._wire(joined, "taskEventsPiece")
        piece, text = _gathered(in_parts)
        self.assertEqual(in_parts, frame_parts(text))
        self.assertGreater(len(in_parts), 1)
        self.assertEqual(_sliced(await self._wire(sliced, "taskEventsPiece")), (piece, text))

        # The long task resumed in the tab: one replay, to every page that shows the tab.
        _say(sliced, type="resumeSession", chatId=chat_id, taskId=long_task, tabId=TAB)
        (text,) = await self._wire(whole, "task_events", task_id=long_task)
        self.assertEqual(text, json.dumps(json.loads(text)))
        self.assertGreater(len(text), 4 * PART_CHARS)
        # The stored events in their order, behind the settings the row gives.
        settings, *replayed = json.loads(text)["events"]
        self.assertEqual(settings["type"], "task_settings")
        self.assertEqual(
            [(ev["type"], ev.get("command", ev.get("content"))) for ev in replayed],
            [(ev["type"], ev.get("command", ev.get("content"))) for ev in steps],
        )
        in_parts = await self._wire(joined, "task_events", task_id=long_task)
        self.assertEqual(in_parts, frame_parts(text))
        in_slices = await self._wire(sliced, "task_events", task_id=long_task)
        self.assertEqual(_sliced(in_slices), (json.loads(text), text))

    async def test_a_chat_of_another_machine_reaches_the_page_in_slices(self) -> None:
        """Over the link in slices, gathered by the relay, and on to the page in slices again."""
        mach.save_machines([])
        self.addCleanup(mach.save_machines, [])
        remote = await asyncio.to_thread(
            start_remote_daemon, Path(self.tmpdir) / "remote-home", password="pw-box",
            seed=[{
                "chat_id": "chat-long", "task": "A long task", "task_id": "long-1",
                "events": _steps(300), "result": "done",
            }],
        )
        self.addCleanup(remote.stop)
        joined = await self._page(parts=True)
        sliced = await self._page(parts=True, slices=True)
        _say(
            sliced, type="machineAction", action="add", name="box", address=remote.url,
            machinePassword="pw-box",
        )
        self.assertEqual((await asyncio.to_thread(_frame, sliced, "machines"))["error"], "")
        replays = []
        for page, named in ((joined, ""), (sliced, ""), (sliced, "mine")):
            _say(
                page, type="resumeSession", machine="box", chatId="chat-long", tabId=TAB,
                scoped=True, replayId=named,
            )
            replays.append(await self._wire(page, "task_events", task_id="long-1"))
        before, text = _gathered(replays[0])
        self.assertEqual(replays[0], frame_parts(text))
        self.assertGreater(len(replays[0]), 4)
        # The relay hands on a transcript only when the link carried
        # slices (a frame it joined from parts goes on in parts), and
        # also when it names the replay as its asker did.
        for wire in replays[1:]:
            gathered, _text = _sliced(wire)
            self.assertEqual(list(gathered), list(before))
            self.assertEqual(
                {**gathered, "ts": 0, "replayId": ""}, {**before, "ts": 0, "replayId": ""},
            )
        self.assertEqual(json.loads(replays[2][-1])["replayId"], "mine")


class TestSlicesToEveryKindOfClient(_DaemonCase):
    """A local client, the socket of a machine's stream and their readers."""

    async def _machine(self) -> mach.Machine:
        """This daemon, registered as the machine ``box`` of this process."""
        mach.save_machines([])
        self.addCleanup(mach.save_machines, [])
        self.addAsyncCleanup(asyncio.to_thread, mach.close_links)
        return (await asyncio.to_thread(
            mach.add_and_introduce, "box", f"https://127.0.0.1:{self.port}", PASSWORD,
        )).machine

    async def test_a_local_client_and_a_machine_stream_take_slices(self) -> None:
        """Those that said ``slices`` get slices; a reader of one frame at a time gets parts."""
        link = mach.link_for(await self._machine())
        gatherers = [
            await self._open(local_endpoint.connect, self.endpoint_file, parts=True, slices=True),
            await self._open(_open_tab_stream, link, slices=True),
        ]
        others = [
            await self._open(local_endpoint.connect, self.endpoint_file, parts=True),
            await self._open(_open_tab_stream, link),
        ]
        whole = await self._open(local_endpoint.connect, self.endpoint_file, slices=True)
        frame = _replay(_steps(200))
        self.printer.broadcast(frame)
        text = json.dumps(frame)
        for peer in gatherers:
            self.assertEqual(_sliced(await self._wire(peer, "task_events")), (frame, text))
        for peer in others:
            self.assertEqual(await self._wire(peer, "task_events"), frame_parts(text))
        # A slice can be bigger than a part: who joins no parts gathers no slices.
        self.assertEqual(await self._wire(whole, "task_events"), [text])

    async def test_megabytes_in_parts_reach_every_kind_of_client_whole(self) -> None:
        """Over TLS, plain and sealed: each part once, in order; a page that asks is answered."""
        link = mach.link_for(await self._machine())
        peers = [
            await self._page(parts=True),
            await self._open(local_endpoint.connect, self.endpoint_file, parts=True),
            await self._open(_open_tab_stream, link),
        ]
        asker = await self._page()
        megabytes = {"type": "tool_result", "content": "x" * (50 * PART_CHARS)}
        frames = [_replay([megabytes]), _replay(_steps(200)), _replay(_steps(1))]
        for frame in frames:
            self.printer.broadcast(frame)
        _say(asker, type="ping")
        for peer in peers:
            for frame in frames:
                self.assertEqual(
                    await self._wire(peer, "task_events"), frame_parts(json.dumps(frame)),
                )
        self.assertEqual((await asyncio.to_thread(_frame, asker, "pong"))["type"], "pong")

    async def test_an_event_longer_than_a_part_is_a_slice_of_its_own(self) -> None:
        """It travels in parts, as any long frame; the events around it in slices of a part."""
        peer = await self._open(local_endpoint.connect, self.endpoint_file, parts=True, slices=True)
        long_event = {"type": "tool_result", "content": "x" * (3 * PART_CHARS)}
        frame = _replay([*_steps(30), long_event, *_steps(30), long_event])
        self.printer.broadcast(frame)
        wire = await self._wire(peer, "task_events")
        kinds = [json.loads(text)["type"] for text in wire]
        # The events before each long one are a slice; the frame itself has none left.
        self.assertEqual(kinds, (["slice"] + ["part"] * 4) * 2 + ["task_events"])
        self.assertLessEqual(max(len(wire[at]) for at in (0, 5, 10)), PART_CHARS)
        self.assertEqual(json.loads(wire[10])["events"], [])
        for parts in (wire[1:5], wire[6:10]):
            alone = json.loads("".join(json.loads(part)["data"] for part in parts))
            self.assertEqual(alone["events"], [long_event])
        self.assertEqual(_gathered(wire), (frame, json.dumps(frame)))
        # A frame whose events are no list, or none, is the plain frame.
        no_events: list[Any] = []
        for events in ("none", no_events):
            plain = _replay(events)
            self.printer.broadcast(plain)
            self.assertEqual(await self._wire(peer, "task_events"), [json.dumps(plain)])

    async def test_the_readers_hand_out_one_frame(self) -> None:
        """``daemon_client`` and the relay of a machine's stream: the frame, whole and once."""
        client = await self._open(
            local_endpoint.connect, self.endpoint_file, parts=True, bundle=True, slices=True,
        )
        inbox = daemon_client._Inbox(client, self.endpoint_file, "")
        relayed = await asyncio.to_thread(_Collected, await self._machine())
        self.addAsyncCleanup(asyncio.to_thread, relayed.close)
        await asyncio.to_thread(relayed.send, NAMES_THE_TAB)
        for _ in range(100):
            if any('"pong"' in text[:99] for text in relayed.frames):
                break
            await asyncio.sleep(0.05)
        readers = list(self.printer._slice_clients)
        self.assertEqual(len(readers), 2)
        # What a sender that gave a transcript up leaves behind: slices
        # that no frame ends, and a frame whose slices never came.
        stray = [
            {"type": "slice", "id": 1, "events": [{"type": "stray"}]},
            {"type": "slice", "id": 2},
            {"type": "task_events", "tabId": TAB, "events": [], "sliced": 2},
            {"type": "task_events", "tabId": TAB, "events": [{"type": "stray"}], "sliced": 3},
        ]
        for reader in readers:
            for sent in stray:
                self.printer._schedule_send(reader, json.dumps(sent))
        frame = _replay(_steps(200))
        self.printer.broadcast(frame)

        empty = {"type": "task_events", "tabId": TAB, "events": []}
        events: list[dict[str, Any]] = []
        while len(events) < 2:
            event = await asyncio.to_thread(inbox.recv_event, 30)
            if event is not None and event["type"] == "task_events":
                events.append(event)
        self.assertEqual(events, [empty, frame])
        self.assertEqual([list(event) for event in events], [list(empty), list(frame)])
        texts: list[str] = []
        for _ in range(600):
            texts = [text for text in relayed.frames if '"task_events"' in text[:99]]
            if len(texts) == 2:
                break
            await asyncio.sleep(0.05)
        self.assertEqual(texts, [json.dumps(empty), json.dumps(frame)])
        # What the relay hands on can travel in slices again.
        short, handed_on = texts
        self.assertIs(type(short), str)
        assert isinstance(handed_on, Transcript)
        self.assertEqual(_sliced(handed_on.slices), (frame, handed_on))


def _result() -> SerialisedEvent:
    """A tool result as a replay measured it: a copy that holds its text."""
    return serialised({"type": "tool_result", "content": 'old "é" \\ 😀', "is_error": False})


class TestEventsThatHoldTheirText:
    """A frame is what ``json.dumps`` writes for it, whichever of its events hold their text."""

    def test_measured_events_plain_ones_and_both_make_the_same_frame(self) -> None:
        """All of them measured, the first or the last alone, every other one, stretches of each."""
        plain = _steps(150)
        measured = [serialised(event) for event in plain]
        both = list(zip(plain, measured))
        text = json.dumps(_replay(plain))
        for events in (
            measured,
            [*measured[:1], *plain[1:]],
            [*plain[:-1], *measured[-1:]],
            [new if at % 2 else old for at, (old, new) in enumerate(both)],
            [new if at // 20 % 2 else old for at, (old, new) in enumerate(both)],
        ):
            frame = _replay(events)
            assert frame_text(frame) == text
            assert _sliced(_slices(frame)) == (_replay(plain), text)
        # A frame that fits a part is the plain text.
        short = frame_text(_replay(measured[:4]))
        assert type(short) is str and short == json.dumps(_replay(plain[:4]))
        # A measured event longer than a part is a slice of its own, as a plain one is.
        long_event = serialised({"type": "tool_result", "content": "x" * (3 * PART_CHARS)})
        frame = _replay([*measured[:60], long_event, *plain[60:], long_event])
        text = frame_text(frame)
        assert isinstance(text, Transcript) and text == json.dumps(frame)
        alone = [json.loads(piece)["events"] for piece in text.slices if len(piece) > PART_CHARS]
        assert alone == [[long_event], [long_event]]
        assert _gathered(text.slices) == (json.loads(text), text)

    def test_an_event_changed_after_it_was_measured_is_sent_as_it_is_then(self) -> None:
        """Every method that changes a ``dict`` drops the text the event held."""
        changed = [_result() for _ in range(10)]
        changed[0]["content"] = "new"
        del changed[1]["is_error"]
        changed[2] |= {"content": "new"}
        changed[3].clear()
        changed[4].pop("content")
        changed[5].pop("no such key", None)
        changed[6].popitem()
        changed[7].setdefault("images", [])
        changed[8].update(content="new")
        changed[9].update({"is_error": True}, content="é")
        assert [event.text for event in changed] == [""] * 10
        untouched = _result()
        assert untouched.text == json.dumps(dict(untouched))
        frame = _replay([*changed, untouched, *changed])
        assert frame_text(frame) == json.dumps(frame)
        assert json.loads(frame_text(frame))["events"][:4] == [
            {"type": "tool_result", "content": "new", "is_error": False},
            {"type": "tool_result", "content": 'old "é" \\ 😀'},
            {"type": "tool_result", "content": "new", "is_error": False},
            {},
        ]

    def test_a_number_under_a_new_key_is_added_to_the_text(self) -> None:
        """The stamps a stored event is given; anything else set drops the text."""
        stamped = _result()
        stamped["_timestamp"] = 1797889417.25
        stamped["ts"] = 1797889417250
        stamped["é"] = -3
        stamps = ', "_timestamp": 1797889417.25, "ts": 1797889417250, "\\u00e9": -3}'
        assert stamped.text.endswith(stamps)
        assert stamped.text == json.dumps(dict(stamped))
        assert serialised(stamped) is stamped
        others: list[tuple[Any, Any]] = [
            ("ts", 5), ("flag", True), ("nan", float("nan")), ("inf", float("-inf")),
            ("note", "5"), ("none", None), ("sizes", [5]), (5, 5),
        ]
        for key, value in others:
            changed = _result()
            changed["ts"] = 1
            assert changed.text
            changed[key] = value
            assert changed.text == ""
            frame = _replay([changed, stamped])
            assert frame_text(frame) == json.dumps(frame)
            again = serialised(changed)
            assert again is not changed and again == changed
            assert again.text == json.dumps(changed)
        # An event without an item has none to put the number behind.
        empty = serialised({})
        assert empty.text == "{}"
        empty["ts"] = 5
        assert empty.text == "" and frame_text(_replay([empty])) == json.dumps(_replay([empty]))

    def test_a_measured_event_is_the_dict_it_was_made_of(self) -> None:
        """It compares and serialises as that dict, which is left as it was; a copy is plain."""
        event: dict[str, Any] = {
            "type": "tool_call", "command": 'echo "é" \\ 😀', "sizes": [1, 2.5, None, {}],
        }
        before = copy.deepcopy(event)
        measured = serialised(event)
        assert measured is not event and type(event) is dict and event == before
        assert measured == event and event == measured
        assert measured.text == json.dumps(event) == json.dumps(measured)
        assert type(dict(measured)) is dict and type({**measured}) is dict
        # What a copy holds may be changed in place: it has no text to go stale.
        twins = copy.copy(measured), copy.deepcopy(measured), pickle.loads(pickle.dumps(measured))
        for twin in twins:
            assert type(twin) is dict and twin == event
        twins[1]["sizes"].append(3)
        assert frame_text(_replay([twins[1]])) == json.dumps(_replay([twins[1]]))
        assert measured == event == before and measured.text == json.dumps(event)


def _hard_replay(steps: int) -> dict[str, Any]:
    """A transcript of *steps* tool calls that takes a throttled reader a while to read."""
    return _replay(_steps(steps, chars=6000))


class TestAnUrgentReplyBetweenSlices(_SlowReaderCase):
    """A reply of the urgent lane reaches a slow reader between two slices of a transcript."""

    compression = "deflate"
    slices = True

    async def test_it_lands_between_two_slices_and_the_rest_keeps_its_order(self) -> None:
        one, two = frame_text(_hard_replay(300)), frame_text(_hard_replay(50))
        assert isinstance(one, Transcript) and isinstance(two, Transcript)
        after = json.dumps({"type": "after"})
        async with _WireReader(self.port, 4) as reader:
            received, wire = reader.received, reader.wire
            endpoint = await asyncio.wait_for(self.registered.get(), 5)
            self.printer.bind_conn("page", endpoint)
            self.printer._send_to_local_clients(one)
            self.printer._send_to_local_clients(two)
            await reader.wire_has(2)  # the first slices are on their way
            self.printer.broadcast({"type": "history", "connId": "page", "sessions": []})
            self.printer._send_to_local_clients(after)
            await reader.finished()
            self.assertEqual(json.loads(received[0])["type"], "history")
            self.assertEqual(received[1:], [one, two, after])
            # On the wire: slices, the reply, the rest of the first
            # transcript and then the second's (never mixed), the
            # plain frame last.
            kinds = [kind for _at, kind, _seq in wire]
            history_at = kinds.index("history")
            self.assertGreater(history_at, 0)
            self.assertLess(history_at, len(one.slices) - 1)
            self.assertEqual(
                kinds,
                ["slice"] * history_at + ["history"]
                + ["slice"] * (len(one.slices) - 1 - history_at) + ["task_events"]
                + ["slice"] * (len(two.slices) - 1) + ["task_events", "after"],
            )


class TestATranscriptGivenUp(_SlowReaderCase):
    """A send that ends between two slices: the reader drops what it gathered of that frame."""

    compression = "deflate"
    local = False
    slices = True

    @pytest.fixture(autouse=True)
    def _home(self, kiss_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A KISS home of the test's own, signed in to the tunnel server as :data:`OWNER`."""
        for name in ("KISS_RELAY_URL", "KISS_RELAY_NAME"):
            monkeypatch.delenv(name, raising=False)
        self.home = kiss_home
        sign_in(kiss_home, email=OWNER)

    async def test_the_next_transcript_is_handed_out_whole_and_alone(self) -> None:
        """The machine changes hands while a transcript for its owner is under way."""
        given_up, next_one = _hard_replay(300), _hard_replay(40)
        async with _WireReader(self.port, 2) as reader:
            received, wire = reader.received, reader.wire
            endpoint = await asyncio.wait_for(self.registered.get(), 5)
            self.printer.bind_conn("page", endpoint)
            self.printer.broadcast({**given_up, "connId": "page", "connUser": OWNER})
            self.printer.broadcast({**next_one, "connId": "page"})
            self.printer.broadcast({"type": "after", "connId": "page"})
            await reader.wire_has(2)  # two slices of the first are there
            sign_in(self.home, email=OTHER)
            await reader.finished()
            # What the reader gathered of the first is in no frame it hands out.
            whole = json.loads(received[0])
            self.assertEqual(whole["events"], next_one["events"])
            self.assertEqual(received[0], json.dumps(whole))
            self.assertEqual(json.loads(received[1])["type"], "after")
            # On the wire: some slices of the first transcript and not
            # the frame that ends them, then the second, complete.
            kinds = [kind for _at, kind, _seq in wire]
            self.assertEqual(kinds[-2:], ["task_events", "after"])
            self.assertEqual(set(kinds[:-2]), {"slice"})
            self.assertGreater(len(kinds) - 2, len(_slices(next_one)))
            self.assertLess(len(kinds), len(_slices(given_up)))
