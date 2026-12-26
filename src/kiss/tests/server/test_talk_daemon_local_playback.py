# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests: the daemon plays talk clips for headless local clients.

The ``talk`` tool ships a GPT-synthesized MP3 inside the broadcast event.
A browser plays it itself, but a local client of the daemon's own
machine (a ``sorcar`` CLI or ``daemon_client`` run) has no player, so
the daemon plays the clip on its own speakers whenever such a client
addressed the talk's tab, and stays silent when only browsers did, or
the stream of another machine, whose pages play it.

These tests run a REAL ``RemoteAccessServer`` and REAL token-bearing
local WSS client connections (no mocks); the daemon's audio player is a
REAL child process substituted via ``KISS_SORCAR_PLAY_CMD`` whose marker
files carry the exact bytes it played.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shlex
import shutil
import sys
import tempfile
import time
import uuid
from functools import partial
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

import pytest

from kiss.core.processes import pid_alive
from kiss.server import talk_player
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import posix_only
from kiss.tests.local_ws import LocalReader, LocalWriter, open_local_connection
from kiss.tests.server.conftest import (
    environ,
    redirect_persistence,
    restore_persistence,
    wait_value,
    write_fake_player,
)
from kiss.tests.server.test_user_browser_relay import (
    Daemon,
    daemon,  # noqa: F401  (fixture used by param name)
)

MP3_BYTES = b"ID3\x03\x00fake-mp3-frames-" + bytes(range(64))
MP3_B64 = base64.b64encode(MP3_BYTES).decode("ascii")
CONTROL_BYTES = b"ID3\x03\x00control-clip-" + bytes(range(32))


def _talk_event(
    task_id: str, talk_id: str, *, with_clip: bool
) -> dict[str, object]:
    """Build a ``talk`` broadcast event like the ``talk`` tool emits."""
    event: dict[str, object] = {
        "type": "talk",
        "taskId": task_id,
        "talkId": talk_id,
        "text": "hello from the agent",
        "language": "en-US",
        "emotion": "warm",
    }
    if with_clip:
        event["audioB64"] = MP3_B64
        event["audioMime"] = "audio/mpeg"
    return event


class TestTalkDaemonLocalPlayback(IsolatedAsyncioTestCase):
    """The daemon plays talk clips for headless local clients."""

    async def asyncSetUp(self) -> None:
        # Each cleanup is registered as its resource is acquired, so a
        # failing setup undoes what it did (in reverse order) too.
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        self.marker_dir = Path(self.tmpdir) / "markers"
        player = write_fake_player(Path(self.tmpdir), self.marker_dir)
        self.enterContext(environ(
            KISS_SORCAR_PLAY_CMD=f"{shlex.quote(sys.executable)} {shlex.quote(str(player))}",
        ))
        # A fresh shared player (and talkId dedupe) per test; the one
        # left at the end is stopped with its worker.
        talk_player.shutdown()
        self.addCleanup(talk_player.shutdown)
        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        from kiss.tests.local_ws import _generate_self_signed_cert

        _generate_self_signed_cert(certfile, keyfile)
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        self.task_id = uuid.uuid4().hex

    async def _connect(
        self, tab_id: str
    ) -> tuple[LocalReader, LocalWriter]:
        """Open one local client addressing the canonical tab *tab_id*.

        The tab is created in the shared tab registry first, as any run
        on it would do before emitting a talk; the ``ready`` this client
        announces next is what records its interest in the tab.
        """
        self.server._agent_server.tab_registry.update_tab(
            tab_id, title="cli run", create=True,
        )
        reader, writer = await open_local_connection(
            self.server, limit=16 * 1024 * 1024
        )
        for cmd in (
            {"type": "setWorkDir", "workDir": self.tmpdir},
            {"type": "ready", "tabId": tab_id, "workDir": self.tmpdir},
        ):
            writer.write((json.dumps(cmd) + "\n").encode("utf-8"))
        await writer.drain()
        # The server handles ``ready`` on its own task; a talk broadcast
        # before that sees no interested local client.  Wait the way the
        # fan-out reads the interest.
        deadline = asyncio.get_event_loop().time() + 5.0
        while not self.server._printer._local_client_addressed({tab_id}):
            self.assertLess(
                asyncio.get_event_loop().time(), deadline,
                "daemon never recorded the local client's tab",
            )
            await asyncio.sleep(0.01)
        return reader, writer

    async def _collect_talks(
        self,
        reader: LocalReader,
        count: int,
        timeout: float = 5.0,
    ) -> list[dict[str, object]]:
        """Read events until *count* ``talk`` copies arrive (or timeout)."""
        talks: list[dict[str, object]] = []
        deadline = asyncio.get_event_loop().time() + timeout
        while len(talks) < count:
            remaining = deadline - asyncio.get_event_loop().time()
            if remaining <= 0:
                break
            try:
                line = await asyncio.wait_for(
                    reader.readline(), timeout=remaining
                )
            except TimeoutError:
                break
            if not line:
                break
            msg = json.loads(line.decode("utf-8"))
            if isinstance(msg, dict) and msg.get("type") == "talk":
                talks.append(msg)
        return talks

    def _wait_markers(self, count: int, timeout: float = 5.0) -> list[dict]:
        """Wait for *count* fake-player marker files; return their JSON."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            markers = sorted(self.marker_dir.glob("*.json"))
            if len(markers) >= count:
                return [json.loads(m.read_text()) for m in markers]
            time.sleep(0.05)
        markers = sorted(self.marker_dir.glob("*.json"))
        return [json.loads(m.read_text()) for m in markers]

    async def _assert_only_control_plays(self, cli_tab: str, why: str) -> None:
        """Play a control clip for the local client of *cli_tab*: it must be the only one played.

        The daemon plays the clips it admitted one at a time in
        admission order, so a probe talk admitted (wrongly) before this
        control would have left its marker before the control's.
        """
        control_task = uuid.uuid4().hex
        self.server._printer.subscribe_tab(control_task, cli_tab)
        control = _talk_event(control_task, "talk-control-" + control_task, with_clip=True)
        control["audioB64"] = base64.b64encode(CONTROL_BYTES).decode("ascii")
        self.server._printer.broadcast(control)
        markers = await asyncio.to_thread(self._wait_markers, 1)
        played = [base64.b64decode(m["audio_b64"]) for m in markers]
        self.assertEqual(played, [CONTROL_BYTES], why)

    async def test_daemon_plays_clip_for_local_client(self) -> None:
        """A local client addressed the tab: the daemon plays the clip.

        The client still receives its copy of the event (byte-exact
        clip in the marker file proves the daemon played the same clip).
        """
        cli_tab = "cli-" + uuid.uuid4().hex[:8]
        reader, writer = await self._connect(cli_tab)
        self.server._printer.subscribe_tab(self.task_id, cli_tab)

        self.server._printer.broadcast(
            _talk_event(self.task_id, "talk-daemon-1", with_clip=True)
        )

        talks = await self._collect_talks(reader, 1)
        self.assertEqual(len(talks), 1, "local client never got the talk copy")
        self.assertEqual(talks[0]["tabId"], cli_tab)
        markers = await asyncio.to_thread(self._wait_markers, 1)
        self.assertEqual(len(markers), 1, "daemon never played the clip natively")
        played = base64.b64decode(markers[0]["audio_b64"])
        self.assertEqual(played, MP3_BYTES, "clip bytes were corrupted")
        writer.close()

    async def test_clipless_talk_spawns_no_player(self) -> None:
        """No clip: nothing to play natively; the event still fans out."""
        cli_tab = "cli-" + uuid.uuid4().hex[:8]
        reader, writer = await self._connect(cli_tab)
        self.server._printer.subscribe_tab(self.task_id, cli_tab)

        self.server._printer.broadcast(
            _talk_event(self.task_id, "talk-daemon-4", with_clip=False)
        )

        talks = await self._collect_talks(reader, 1)
        self.assertEqual(len(talks), 1)
        await self._assert_only_control_plays(
            cli_tab, "the daemon must not spawn a player for a clipless talk",
        )
        writer.close()

    async def test_remote_only_subscribers_skip_daemon_playback(self) -> None:
        """Only browser tabs subscribed: the daemon's speakers stay silent.

        The observer is a local client that addressed no tab (it sent a
        bare ``ready``), so it receives every event copy without
        counting as an interested client of the talk's tab.
        """
        remote_tab = "remote-webtab-" + uuid.uuid4().hex[:8]
        reader, writer = await open_local_connection(
            self.server, limit=16 * 1024 * 1024
        )
        writer.write((json.dumps({"type": "ready"}) + "\n").encode("utf-8"))
        await writer.drain()
        self.server._printer.subscribe_tab(self.task_id, remote_tab)

        self.server._printer.broadcast(
            _talk_event(self.task_id, "talk-daemon-5", with_clip=True)
        )

        talks = await self._collect_talks(reader, 1)
        self.assertEqual(len(talks), 1)
        self.assertEqual(talks[0]["tabId"], remote_tab)
        cli_tab = "cli-" + uuid.uuid4().hex[:8]
        _cli_reader, cli_writer = await self._connect(cli_tab)
        await self._assert_only_control_plays(
            cli_tab,
            "no local client addressed the tab, so the daemon must not "
            "play the clip on its own speakers",
        )
        cli_writer.close()
        writer.close()

    async def test_stopping_the_server_ends_the_playing_clip(self) -> None:
        """A clip still playing when the daemon stops is ended with it.

        The player runs in a session of its own, so nothing else ends
        it: an embedder's process lives on after ``stop_async``, and the
        daemon's SIGTERM failsafe leaves through ``os._exit``, which
        skips the interpreter's exit hooks.
        """
        record = Path(self.tmpdir) / "playing"
        player = Path(self.tmpdir) / "hung_player.py"
        player.write_text(
            "import os, sys, time\n"
            f"open({str(record)!r}, 'w').write(f'{{os.getpid()}} {{sys.argv[-1]}}\\n')\n"
            "time.sleep(60)\n"
        )
        os.environ["KISS_SORCAR_PLAY_CMD"] = (
            f"{shlex.quote(sys.executable)} {shlex.quote(str(player))}"
        )
        cli_tab = "cli-" + uuid.uuid4().hex[:8]
        _reader, writer = await self._connect(cli_tab)
        self.server._printer.subscribe_tab(self.task_id, cli_tab)
        self.server._printer.broadcast(
            _talk_event(self.task_id, "talk-daemon-6", with_clip=True)
        )
        deadline = time.monotonic() + 10.0
        while not (record.exists() and record.read_text().endswith("\n")):
            self.assertLess(time.monotonic(), deadline, "the daemon never started the player")
            await asyncio.sleep(0.02)
        pid, clip = record.read_text().strip().split(" ", 1)
        writer.close()

        await self.server.stop_async()

        self.assertFalse(pid_alive(int(pid)), "the player outlived the daemon")
        self.assertFalse(os.path.exists(clip), "the temp clip outlived the daemon")


def _say(running: Daemon, talk_id: str, clip: bytes) -> None:
    """Say *clip* as the ``talk`` tool does, on the task's thread: the printer names the task."""
    event = _talk_event("", talk_id, with_clip=True)
    del event["taskId"]
    event["audioB64"] = base64.b64encode(clip).decode("ascii")
    running.server._printer.broadcast(event)


def _played(marker_dir: Path) -> list[bytes]:
    """The clips the fake player played so far, as its markers in *marker_dir* record them."""
    return [
        base64.b64decode(json.loads(marker.read_text())["audio_b64"])
        for marker in marker_dir.glob("*.json")
    ]


@posix_only("the relay harness of test_user_browser_relay.py runs there only")
def test_a_talk_in_the_tab_of_another_machines_stream_is_not_played_here(
    daemon: Daemon, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    """Only the stream of a registered machine addressed the tab: this machine stays silent.

    The stream is sent the talk with its clip; that machine's daemon
    relays it to the pages that show the tab, and they play it.  Played
    here as well, it would sound on the machine that runs the task,
    where the tab's user is not.  The control clip, which the stream's
    task says in a tab a local client addressed too, is the only one
    played: clips are played one at a time, in the order they were
    admitted in.
    """
    marker_dir = tmp_path / "markers"
    player = write_fake_player(tmp_path, marker_dir)
    monkeypatch.setenv(
        "KISS_SORCAR_PLAY_CMD", f"{shlex.quote(sys.executable)} {shlex.quote(str(player))}",
    )
    talk_player.shutdown()  # a fresh shared player; the daemon's stop ends it
    mac, cli = daemon.stream("mac"), daemon.cli()
    daemon.task(mac, "mac-tab", partial(_say, daemon, "talk-stream", MP3_BYTES)).result(60)
    assert mac.wait("talk", tabId="mac-tab")["audioB64"] == MP3_B64
    cli.send({"type": "getInputHistory", "tabId": "cli-tab"})
    cli.wait("inputHistory")
    daemon.task(mac, "cli-tab", partial(_say, daemon, "talk-control", CONTROL_BYTES)).result(60)
    played = wait_value(partial(_played, marker_dir), what="a played clip")
    assert played == [CONTROL_BYTES], "the clip of the stream's tab was played on this machine"
