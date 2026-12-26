# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A loading page's CHATS rows go out before the transcript of the tab it shows.

The desktop page asks for its CHATS page (``getHistory``) right before
its ``ready``.  The page merges every registered machine's rows and a
machine that does not answer holds it for
:data:`~kiss.agents.sorcar.machines.HISTORY_FANOUT_WAIT` seconds,
while the ``ready`` handler had already queued the shown tab's
transcript (megabytes over a slow link) for the same connection, so
the rows waited behind it.  Now the transcript is queued only once
the page's reply is (:meth:`ServerApi.await_history_reply`, bounded by
:data:`~kiss.server.sorcar.HISTORY_FIRST_WAIT`), and a connection
that asked for no page waits for nothing.

The replies of the ``ready`` itself (the model list, the settings)
wait for the page too, as far as this daemon's own rows go
(:meth:`ServerApi.await_own_history`): the page handles its frames in
the order they arrive, and the list was the last of them.  They do not
wait for a registered machine's rows, and what the daemon keeps per
connection for this goes with the connection's last page, however the
page ends.

A real daemon with a registered machine that never answers (a port
that takes the connection and says nothing), driven over its local
endpoint; no mocks.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from kiss.agents.sorcar import machines as mach
from kiss.agents.sorcar import persistence
from kiss.server import sorcar
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import _generate_self_signed_cert, open_local_connection


class TestHistoryBeforeTranscript(IsolatedAsyncioTestCase):
    """One daemon, one silent registered machine, one client loading a page."""

    async def asyncSetUp(self) -> None:
        # Each cleanup is registered as its resource is acquired: a failed
        # start skips asyncTearDown, never the cleanups (run in reverse).
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-history-first-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        # Accepts in the kernel, never answers: the history fan-out
        # waits its bound for this machine's page.
        self.hole = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(self.hole.close)
        silent = mach.Machine("silent", f"https://127.0.0.1:{self.hole.getsockname()[1]}")
        pin = silent.cert_file()
        pin.parent.mkdir(parents=True, exist_ok=True)
        pin.write_text(certfile.read_text(encoding="utf-8"), encoding="utf-8")
        self.addCleanup(pin.unlink, missing_ok=True)
        mach.save_machines([silent])
        self.addCleanup(mach.save_machines, [])
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=0, certfile=str(certfile),
            keyfile=str(keyfile), url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        await self.server.start_async()
        self.addAsyncCleanup(self.server.stop_async)
        self.reader, self.writer = await open_local_connection(self.server)
        self.addCleanup(self.writer.close)
        # With a long bound it is the rows, or the word that the page now
        # waits for a machine, that lets the replies of a ``ready`` go.
        self.addCleanup(setattr, sorcar, "HISTORY_AHEAD_WAIT", sorcar.HISTORY_AHEAD_WAIT)
        sorcar.HISTORY_AHEAD_WAIT = 30.0

    async def _send(self, cmd: dict[str, Any]) -> None:
        self.writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await self.writer.drain()

    async def _frames_until_transcript(self, tab_id: str) -> list[dict[str, Any]]:
        """Return every frame up to and including *tab_id*'s ``task_events``.

        One deadline covers the whole wait (past the 30 s history bound
        the tests set): heartbeats do not restart it.
        """
        frames: list[dict[str, Any]] = []
        try:
            async with asyncio.timeout(60):
                while True:
                    line = await self.reader.readline()
                    assert line, "local connection closed"
                    msg: dict[str, Any] = json.loads(line.decode("utf-8"))
                    frames.append(msg)
                    if msg.get("type") == "task_events" and msg.get("tabId") == tab_id:
                        return frames
        except TimeoutError:
            kinds = [f.get("type") for f in frames]
            raise AssertionError(f"no transcript for the shown tab; got {kinds}") from None

    async def _kinds_until(self, last: str) -> list[str]:
        """Return the type of every frame up to and including the first of type *last*.

        One deadline covers the whole wait, as in :meth:`_frames_until_transcript`.
        """
        kinds: list[str] = []
        try:
            async with asyncio.timeout(60):
                while last not in kinds:
                    line = await self.reader.readline()
                    assert line, "local connection closed"
                    kinds.append(str(json.loads(line.decode("utf-8")).get("type")))
        except TimeoutError:
            raise AssertionError(f"no {last} frame; got {kinds}") from None
        return kinds

    async def test_this_machines_rows_go_out_before_the_replies_of_ready(self) -> None:
        # Warm, the model list is the first reply of a ``ready`` and takes a
        # few ms; forty pages of this machine's rows, answered one after
        # another, take longer.
        await self._send({"type": "getModels"})
        await self._kinds_until("models")
        for _ in range(40):
            await self._send({"type": "getHistory", "machine": mach.LOCAL_MACHINE})
        await self._send({"type": "ready", "tabId": "shown", "restoredTabs": []})
        kinds = await self._kinds_until("models")
        self.assertEqual(kinds.count("history"), 40, f"replies of ready went first: {kinds}")

    async def test_the_replies_of_ready_do_not_wait_for_a_machines_rows(self) -> None:
        await self._send({"type": "getModels"})
        await self._kinds_until("models")
        # The page waits for the silent machine the fan-out's bound: a long
        # one, so that it is never the bound running out on a busy machine
        # that puts the rows first.
        self.addCleanup(setattr, mach, "HISTORY_FANOUT_WAIT", mach.HISTORY_FANOUT_WAIT)
        mach.HISTORY_FANOUT_WAIT = 20.0
        await self._send({"type": "getHistory"})
        await self._send({"type": "ready", "tabId": "shown", "restoredTabs": []})
        self.assertNotIn("history", await self._kinds_until("models"))
        # The machine hangs up, which ends the page's wait and its thread.
        self.hole.close()
        await self._kinds_until("history")

    async def test_a_page_that_asked_a_machine_does_not_let_a_later_ready_go_first(self) -> None:
        # Forty pages of this machine's rows queue behind one that waits the
        # fan-out's bound for the silent machine.  With that one answered, a
        # ``ready`` waits for the pages still under way: the word that a page
        # asks a machine is that page's, not the connection's from then on.
        await self._send({"type": "getModels"})
        await self._kinds_until("models")
        await self._send({"type": "getHistory"})
        for _ in range(40):
            await self._send({"type": "getHistory", "machine": mach.LOCAL_MACHINE})
        await self._kinds_until("history")
        await self._send({"type": "ready", "tabId": "shown", "restoredTabs": []})
        kinds = await self._kinds_until("models")
        self.assertEqual(kinds.count("history"), 40, f"replies of ready went first: {kinds}")

    async def test_nothing_is_kept_for_a_connection_once_its_page_is_answered(self) -> None:
        api = self.server._server_api
        await self._send({"type": "getHistory", "machine": mach.LOCAL_MACHINE})
        async with asyncio.timeout(30):
            # A ``ready`` handled in the very turn the page's reply ended, when
            # the connection still counts the page as under way.
            while not any(page.done() for page in api._pending_history.values()):
                await asyncio.sleep(0)
            await api.await_own_history(next(iter(api._pending_history)))
            while api._pending_history:
                await asyncio.sleep(0)
        await asyncio.sleep(0)
        self.assertEqual(api._history_asks_machines, {})

    async def test_nothing_is_kept_of_the_pages_a_shutdown_cancels(self) -> None:
        api = self.server._server_api
        # One page whose thread has not yet asked the silent machine, and one
        # behind it that never starts.
        self.writer.write(
            json.dumps({"type": "getHistory"}).encode("utf-8") + b"\n"
            + json.dumps({"type": "getHistory", "machine": mach.LOCAL_MACHINE}).encode("utf-8")
            + b"\n"
        )
        async with asyncio.timeout(30):
            while not api._pending_history:
                await asyncio.sleep(0)
        # One more turn of the loop: the first page has started its thread.
        await asyncio.sleep(0)
        await api.cancel_background_replies()
        self.assertEqual(api._history_asks_machines, {})
        # The first page's thread runs on: it says that it asks the machine,
        # waits the fan-out's bound and answers.
        await self._kinds_until("history")
        self.assertEqual(api._history_asks_machines, {})

    async def test_the_rows_land_before_the_shown_tabs_transcript(self) -> None:
        # The handler's bound is a second past the fan-out's, and that second
        # is all a machine has for the rest of the reply.  Beside 48 other
        # test processes one ``mkdir`` of it took longer (Windows full run of
        # 2026-11-30) and the transcript went first, as it then should.  With
        # a long bound it is the reply alone that lets the transcript go.
        self.addCleanup(setattr, sorcar, "HISTORY_FIRST_WAIT", sorcar.HISTORY_FIRST_WAIT)
        sorcar.HISTORY_FIRST_WAIT = 30.0
        task_id, chat_id = persistence._add_task("the chat on screen")
        persistence._queue_chat_event(
            {"type": "tool_result", "content": "x" * 10_000, "is_error": False,
             "tool_name": "Bash"},
            task_id=task_id,
        )
        persistence._flush_chat_events()
        persistence._save_task_result("done", task_id=task_id)
        started = time.monotonic()
        await self._send({"type": "getHistory"})
        await self._send({
            "type": "ready", "tabId": "shown", "restoredTabs": [
                {"tabId": "shown", "chatId": chat_id, "title": "the chat on screen", "workDir": ""},
            ],
        })
        frames = await self._frames_until_transcript("shown")
        kinds = [str(f.get("type")) for f in frames if f.get("type") in ("history", "task_events")]
        self.assertEqual(kinds[0], "history", f"the transcript came first: {kinds}")
        history = next(f for f in frames if f.get("type") == "history")
        self.assertIn(chat_id, [s.get("id") for s in history.get("sessions", [])])
        # The reply waited for the silent machine's page the fan-out's
        # bound, not the handler's: the page is what held the transcript.
        waited = time.monotonic() - started
        self.assertGreaterEqual(waited, mach.HISTORY_FANOUT_WAIT)
        self.assertLess(waited, sorcar.HISTORY_FIRST_WAIT)

    async def test_a_page_that_asked_for_no_rows_gets_its_transcript_at_once(self) -> None:
        task_id, chat_id = persistence._add_task("a chat opened from a phone")
        persistence._save_task_result("done", task_id=task_id)
        # A ``ready`` answers ``getModels`` first, and a process's first
        # model list loads every SEA script to ask whether it is a model
        # (``sea_commands.model_seas``: 1.8 s on Windows, most of the bound
        # below).  Listed here, so the time is the transcript's alone.
        await self._send({"type": "getModels"})
        await self._kinds_until("models")
        # A page that waited for a reply would wait this long bound, far
        # past any startup latency of a loaded machine.
        self.addCleanup(setattr, sorcar, "HISTORY_FIRST_WAIT", sorcar.HISTORY_FIRST_WAIT)
        sorcar.HISTORY_FIRST_WAIT = 30.0
        started = time.monotonic()
        await self._send({
            "type": "ready", "tabId": "shown", "restoredTabs": [
                {"tabId": "shown", "chatId": chat_id, "title": "a chat", "workDir": ""},
            ],
        })
        frames = await self._frames_until_transcript("shown")
        self.assertNotIn("history", [f.get("type") for f in frames])
        self.assertLess(time.monotonic() - started, sorcar.HISTORY_FIRST_WAIT / 2)
