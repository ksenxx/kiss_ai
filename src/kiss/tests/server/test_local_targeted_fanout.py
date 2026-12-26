# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Task events reach only the local peers that can show them.

Before this change every task event (every streamed token) was copied
to every connected local client; with dozens of headless ``run`` clients
the daemon's event loop drowned in per-client send coroutines.  The
tests drive a real :class:`RemoteAccessServer` over real local
connections: a peer that addressed only another tab is skipped, while
a peer that never addressed a tab keeps receiving every copy, and
global events still reach everyone.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from kiss.server import agent_state
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import LocalReader, LocalWriter, open_local_connection
from kiss.tests.server.conftest import redirect_persistence, restore_persistence


def _task_delta_tabs(events: list[dict[str, Any]]) -> list[str]:
    """Return the ``tabId`` of every ``text_delta`` of ``task-1`` in *events*."""
    return [
        e.get("tabId", "") for e in events
        if e["type"] == "text_delta" and e.get("taskId") == "task-1"
    ]


class TestTargetedLocalFanout(unittest.IsolatedAsyncioTestCase):
    """E2E fan-out routing over a live daemon's local endpoint."""

    async def asyncSetUp(self) -> None:
        agent_state.agent_states.clear()
        self.addCleanup(agent_state.agent_states.clear)
        tmpdir = self.enterContext(
            tempfile.TemporaryDirectory(prefix="kiss-local-fanout-", ignore_cleanup_errors=True),
        )
        self.addCleanup(restore_persistence, redirect_persistence(tmpdir))
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            url_file=Path(tmpdir) / "remote-url.json",
            local_endpoint_file=Path(tmpdir) / "sorcar-local.json",
        )
        # Registered before the start so a failed start still unwinds; the
        # client closes registered later run before it.
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    async def _connect(self) -> tuple[LocalReader, LocalWriter]:
        reader, writer = await open_local_connection(self.server)
        self.addAsyncCleanup(self._close, writer)
        return reader, writer

    async def _close(self, writer: LocalWriter) -> None:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass

    async def _send(self, writer: LocalWriter, msg: dict[str, Any]) -> None:
        writer.write(json.dumps(msg).encode() + b"\n")
        await writer.drain()

    async def _wait_for_local_clients(self, count: int) -> None:
        for _ in range(300):
            with self.server._printer._ws_lock:
                if len(self.server._printer._local_clients) >= count:
                    return
            await asyncio.sleep(0.01)
        raise AssertionError(f"server never registered {count} local clients")

    async def _wait_for_interest(self, tab_id: str) -> None:
        printer = self.server._printer
        for _ in range(300):
            with printer._ws_lock:
                if any(tab_id in tabs for tabs in printer._local_tab_sets.values()):
                    return
            await asyncio.sleep(0.01)
        raise AssertionError(f"server never recorded interest in {tab_id}")

    async def _until_marker(self, reader: LocalReader, marker: str) -> list[dict[str, Any]]:
        """Return the frames *reader* got before the global ``tasks_updated`` *marker*.

        The printer keeps each peer's frames in order, so every copy
        sent before the marker has arrived once the marker has.
        """
        events: list[dict[str, Any]] = []
        async with asyncio.timeout(30):
            while True:
                event = json.loads(await reader.readline())
                if event.get("type") == "tasks_updated" and event.get("marker") == marker:
                    return events
                events.append(event)

    async def test_task_copies_skip_peers_that_addressed_only_other_tabs(self) -> None:
        """Peer A (tab-a) and the silent peer C get tab-a's events; peer B (tab-b) does not."""
        reader_a, writer_a = await self._connect()
        reader_b, writer_b = await self._connect()
        reader_c, _writer_c = await self._connect()
        await self._wait_for_local_clients(3)
        await self._send(writer_a, {"type": "stop", "tabId": "tab-a"})
        await self._send(writer_b, {"type": "stop", "tabId": "tab-b"})
        await self._wait_for_interest("tab-a")
        await self._wait_for_interest("tab-b")

        printer = self.server._printer
        printer.subscribe_tab("task-1", "tab-a")
        await asyncio.to_thread(
            printer.broadcast,
            {"type": "text_delta", "taskId": "task-1", "text": "hello"},
        )
        # A global event reaches every peer (each read ends on it) and,
        # coming after the delta, bounds the copies each peer can get.
        await asyncio.to_thread(printer.broadcast, {"type": "tasks_updated", "marker": "m1"})

        got_a, got_b, got_c = await asyncio.gather(
            self._until_marker(reader_a, "m1"),
            self._until_marker(reader_b, "m1"),
            self._until_marker(reader_c, "m1"),
        )
        self.assertEqual(_task_delta_tabs(got_a), ["tab-a"])
        self.assertEqual(_task_delta_tabs(got_b), [])
        self.assertEqual(len(_task_delta_tabs(got_c)), 1)


if __name__ == "__main__":
    unittest.main()
