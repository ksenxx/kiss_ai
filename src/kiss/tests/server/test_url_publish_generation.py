# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: ``remote_url`` publications rank by the state they
captured, not by when their coroutine starts.

``_republish_urls`` captures the current URL and queues the broadcast
in a task.  The publication's generation used to be assigned when
that task started, so a queued snapshot of an *old* URL could mint a
newer generation than a publication of the *new* URL made after it
and overtake it on every connected client.  The welcome path had the
same shape: a URL read from the URL file was broadcast as-is even when
a tunnel (re)start published a different URL during the read.

Everything is real: a ``RemoteAccessServer`` on a free port, a WSS
client receiving the ``remote_url`` events, a FIFO to pause the URL
file read.  No mocks.
"""

from __future__ import annotations

import asyncio
import json
from functools import partial
from pathlib import Path
from typing import Any

from websockets.asyncio.client import connect

from kiss.server.web_server import _cancel_task, _read_url_from_file
from kiss.tests.server.conftest import no_verify_ssl
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_local_lan_urls import _LiveServerCase

OLD = "https://old.example.test"
NEW = "https://new.example.test"


def _reads(url_file: Path, held: dict[str, Any]) -> bool:
    """Match the read of *url_file*: a *matching* of :class:`Pause`, bound with ``partial``."""
    return bool(held["url_file"] == url_file)


class TestUrlPublishGeneration(_LiveServerCase):
    """A superseded ``remote_url`` never lands after its replacement."""

    async def _events_until_pong(self, ws: Any) -> list[dict[str, Any]]:
        """Every event *ws* receives before the ``pong`` to a ``ping`` sent now.

        A connection's frames go out in order, so the ``pong`` fences
        everything the daemon sent *ws* before the ``ping`` was handled.
        """
        await self._send(ws, {"type": "ping"})
        events: list[dict[str, Any]] = []
        async with asyncio.timeout(30):
            while (ev := json.loads(await ws.recv())).get("type") != "pong":
                events.append(ev)
        return events

    async def _remote_urls_until_pong(self, ws: Any) -> list[str]:
        """The ``url`` of every ``remote_url`` event of :meth:`_events_until_pong`."""
        events = await self._events_until_pong(ws)
        return [ev["url"] for ev in events if ev.get("type") == "remote_url"]

    async def test_queued_republish_does_not_overtake_newer_publication(self) -> None:
        """A republish queued with URL A loses to a later publication of B.

        Order: queue the republish while A is active; switch to B and
        publish B; let the queued republish run.  The client must end
        up with B and never see A after it.
        """
        self.server.use_tunnel = True
        self.server._active_url = OLD
        async with connect(
            f"wss://127.0.0.1:{self.port}/ws", ssl=no_verify_ssl()
        ) as ws:
            await self._auth_ws(ws)
            self.server._republish_urls()
            assert self.server._republish_task is not None
            self.server._active_url = NEW
            await self.server._broadcast_remote_url(NEW)
            await self.server._republish_task
            urls = await self._remote_urls_until_pong(ws)
        self.assertEqual(urls, [NEW])

    async def test_welcome_revalidates_url_file_result_after_the_read(self) -> None:
        """A URL published during the welcome's file read wins over the file.

        The executor's read of the URL file is held where it starts;
        meanwhile the active URL becomes NEW.  The welcome broadcast
        must carry NEW, not the OLD URL the file holds.  (The file used
        to be a FIFO nobody had written to yet; the reader now refuses
        to open one, which would hold its thread for good.)
        """
        url_file = Path(self.server.work_dir) / "remote-url.json"
        url_file.write_text(json.dumps({"tunnel": OLD}))
        self.server.use_tunnel = False
        self.server._url_file = url_file
        async with connect(
            f"wss://127.0.0.1:{self.port}/ws", ssl=no_verify_ssl()
        ) as ws:
            await self._auth_ws(ws)
            self.server._active_url = None
            with Pause(_read_url_from_file.__code__, partial(_reads, url_file)) as read:
                welcome = asyncio.create_task(self.server._send_welcome_info())
                held = await asyncio.to_thread(read.paused.wait, 10)
                self.assertTrue(held, "the welcome never read the URL file")
                self.assertFalse(welcome.done(), "the welcome did not wait for the read")
                self.server._active_url = NEW
            await asyncio.wait_for(welcome, timeout=10)
            urls = await self._remote_urls_until_pong(ws)
        self.assertEqual(urls, [NEW])
        self.assertEqual(self.server._active_url, NEW)

    async def test_welcome_info_answers_the_asking_client_only(self) -> None:
        """A client's ``getWelcomeInfo`` reaches that client and nobody else.

        It used to be a broadcast: N tabs reconnecting after a daemon
        restart each repainted every other tab's URL bars, N^2 sends
        for ``remote_url`` and again for ``update_available``.  The
        catch-up is no publication either: the URL generation stays,
        so a publication in flight for everybody is not superseded.
        """
        # The start-up version check broadcasts ``update_available`` to
        # everybody (correctly) whenever it completes; it must not
        # complete while the two clients listen.
        await _cancel_task(self.server._version_check_task)
        self.server._version_check_task = None
        self.server._active_url = NEW
        self.server._latest_version = "0.0.1"
        gen_before = self.server._url_publish_gen
        async with (
            connect(f"wss://127.0.0.1:{self.port}/ws", ssl=no_verify_ssl()) as asker,
            connect(f"wss://127.0.0.1:{self.port}/ws", ssl=no_verify_ssl()) as other,
        ):
            await self._auth_ws(asker)
            await self._auth_ws(other)
            await self._send(asker, {"type": "getWelcomeInfo"})
            # The welcome is complete once both its events reached the
            # asker; whatever it sent the other client is then queued
            # ahead of the other's pong.
            asker_types: set[str] = set()
            async with asyncio.timeout(30):
                while not {"remote_url", "update_available"} <= asker_types:
                    asker_types.add(json.loads(await asker.recv()).get("type", ""))
            other_types = {ev.get("type") for ev in await self._events_until_pong(other)}
        self.assertNotIn("remote_url", other_types)
        self.assertNotIn("update_available", other_types)
        self.assertEqual(self.server._url_publish_gen, gen_before)
