# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""A history click on a registered machine no longer drops the link to it.

Reproduces the report "34.55.131.190 is unreachable": a UI opened on
the remote machine clicked a chat whose transcript was 1.5 MB.  The
remote daemon broadcast that ``task_events`` replay to every connected
socket, including the local daemon's ``MachineLink`` request socket,
which was opened with the websockets default ``max_size`` of 1 MiB.
The link closed with 1009 ("message too big"), every ``ping`` failed
for the link's back-off period, and the MACHINES panel showed the
machine as unreachable.

The fix has two halves and this test exercises both against a real
second daemon (``kiss.tests.remote_daemon``) seeded with a task whose
text is larger than 1 MiB:

* ``MachineLink._connect`` opens its sockets with no frame-size limit,
  so a stream socket (:meth:`MachineLink.open_connection`, an ordinary
  peer that must receive its tab's events) takes the >1 MiB transcript
  without dying — the stream below proves it.
* The shared request socket declares itself a daemon link and the
  remote daemon leaves it out of the task-event fan-out: a ``ping``
  sent on that very socket after the replay is answered with no
  ``task_events`` frame before its ``pong``, and the link still uses
  the socket it had.

A stream that shows no chat tab (the machine's terminals and browser
pages, ``open_connection(views=True)``) says so and is sent nothing
that is sent for a chat tab: no part of the transcript, which the
machine used to seal and send a second time for the stream to drop.
It still gets what names no chat tab, as every stream does.
"""

import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest import TestCase

from websockets.sync.client import ClientConnection

import kiss.agents.sorcar.machines as mach
from kiss.agents.sorcar.local_endpoint import FrameJoiner, send
from kiss.tests.remote_daemon import forget_machines, start_remote_daemon

OWNERS = {"user": "", "isOwner": True}
"""What a command carries over a machine's link when the owner of the machine that sends it asks.

The daemons of these tests are signed in nowhere, so their owner has no address.  A command
that names no user is nobody's: the daemon refuses it.
"""

ONE_MIB = 1024 * 1024
BIG_TASK = "Summarise this log: " + "x" * (int(1.5 * ONE_MIB))
CHAT_ID = "chat-big"


def _frames_until(
    ws: ClientConnection, wanted: str, seconds: float,
) -> list[tuple[dict[str, Any], str]]:
    """Return the frames *ws* receives within *seconds*, up to its first *wanted* frame.

    Each as its decoded form and its text.  A big frame comes as parts
    (``local_endpoint.frame_parts``), joined here.  One deadline covers
    the whole wait: heartbeats and other frames do not restart it.

    Raises:
        TimeoutError: When no *wanted* frame came in time.
    """
    deadline = time.monotonic() + seconds
    joiner = FrameJoiner()
    frames: list[tuple[dict[str, Any], str]] = []
    while not frames or frames[-1][0].get("type") != wanted:
        # ``recv`` with no time left still returns a queued frame, so the
        # deadline is checked before each one.
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"no {wanted!r} frame within {seconds:g} s")
        text = ws.recv(timeout=remaining, decode=True)
        whole = joiner.feed(json.loads(text), text)
        if whole is not None:
            frame, joined = whole
            assert isinstance(frame, dict)
            frames.append((frame, joined))
    return frames


class TestMachineLinkLargeFrames(TestCase):
    """One real remote daemon with a seeded >1 MiB transcript, one ``MachineLink``."""

    def setUp(self) -> None:
        # Cleanups, each registered as its resource starts, not tearDown:
        # unittest skips the tear-down when the set-up fails.
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-link-frames-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        # Refuses a home that is not a test's before it writes anything.
        forget_machines()
        self.addCleanup(forget_machines)
        self.remote = start_remote_daemon(
            Path(self.tmpdir) / "remote-home", password="pw-remote",
            seed=[{"chat_id": CHAT_ID, "task": BIG_TASK}],
        )
        self.addCleanup(self.remote.stop)
        self.addCleanup(mach.close_links)
        self.machine = mach.add_and_introduce("box", self.remote.url, "pw-remote").machine

    def test_transcript_replay_on_the_machine_keeps_the_link_alive(self) -> None:
        """A UI on the machine replays a 1.5 MB transcript; the link still answers."""
        link = mach.link_for(self.machine)
        self.assertEqual(link.request({"type": "ping"}, "pong")["type"], "pong")
        request_socket = link._ws
        assert request_socket is not None

        # A remote-tab stream (ordinary peer) and the "UI" on the machine
        # that clicks the big chat in its history.
        stream = link.open_connection()
        self.addCleanup(stream.close)
        ui = link.open_connection()
        self.addCleanup(ui.close)
        # The stream of the machine's terminals and browser pages.  A
        # machine's peer is sent nothing of a user before it stands for
        # that user: this one does once the machine answered what a
        # stream of views asks first, the pages that are open
        # (``RemoteViewStream.request_pages``), as the owner's.
        views = link.open_connection(views=True)
        self.addCleanup(views.close)
        views.send(json.dumps({"type": "browserList", **OWNERS}))
        _frames_until(views, "browserTabs", 60.0)
        task_id = self.remote.task_ids[f"{CHAT_ID}/{BIG_TASK}"]
        ui.send(json.dumps({
            "type": "resumeSession", "chatId": CHAT_ID, "taskId": task_id, "tabId": "tab-ui",
            **OWNERS,
        }))

        # The history click is broadcast: the stream receives the whole
        # transcript, which is larger than the old 1 MiB frame limit.
        tab_frames = _frames_until(ui, "task_events", 60.0)
        replay = tab_frames[-1][1]
        self.assertGreater(len(replay), ONE_MIB)
        self.assertIn(BIG_TASK[-64:], replay)

        # The views stream is sent what names no chat tab, as the tab's
        # stream is, and nothing that is sent for the clicked tab: its
        # own ``pong`` follows whatever the click queued for it.
        views.send(json.dumps({"type": "ping"}))
        view_frames = [frame for frame, _ in _frames_until(views, "pong", 60.0)]
        self.assertIn("tabs_state", [frame["type"] for frame in view_frames])
        self.assertEqual([f for f in view_frames if f.get("tabId") == "tab-ui"], [])
        self.assertEqual(
            [frame["type"] for frame, _ in tab_frames if frame.get("tabId") == "tab-ui"],
            ["status", "task_events"],
        )

        # The daemon sends a socket its frames in order: a replay it
        # fanned out to the request socket would come before the pong
        # of a ping sent after the tab's stream had that replay.
        # One deadline covers the wait: heartbeats do not restart it.
        send(request_socket, json.dumps({"type": "ping"}))
        # ``recv`` with no time left still returns a queued frame, so the
        # deadline is checked before each one.
        deadline = time.monotonic() + 30
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.fail("no pong within 30 s")
            frame = json.loads(request_socket.recv(timeout=remaining))
            if frame["type"] == "pong":
                break
            # A replay this big would come in parts.
            self.assertNotIn(frame["type"], {"task_events", "part"})

        # The request socket was not closed by the replay: the link
        # answers on the same socket, with no back-off in the way.
        self.assertEqual(link.request({"type": "ping"}, "pong")["type"], "pong")
        self.assertIs(link._ws, request_socket)
        self.assertEqual(link._health.last_error, "")
