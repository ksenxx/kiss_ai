# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Several real local WSS clients of one real daemon.

The ``*_two_clients.py`` suites check that what the daemon tells one
connected chat page it tells every other one: sub-agent tabs, browser
tabs and a child's question are open (and closed) on every surface.
Each :class:`Client` is one real connection to the harness daemon's
token-authenticated local endpoint (``kiss.tests.local_ws``), drained
into its own event list -- exactly one connection per chat page, as in
production.  A client can be disconnected and a new one opened in its
place, which is what a page reload or a dropped WebSocket does.
"""

from __future__ import annotations

import asyncio
import collections
import json
import shutil
import subprocess
import time
import unittest
import uuid
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from kiss.tests.local_ws import open_local_connection
from kiss.tests.server.test_run_agent_subagent_tab import DaemonLocalHarness

_WEBAPP_TEST_DIR = Path(__file__).resolve().parents[2] / "webapp" / "test"

# Plays the frames on stdin into a fresh page showing the tab argv[1];
# prints the sub-agent tabs it has open and the ``closeTab`` commands it
# sent the daemon (a close is mirrored to every surface).  The tabs are
# read from the page's tab list, not from its tab strip: the strip lists
# the group on screen only, and frames can take the page off the tab it
# started on (a ``tabs_state`` without that tab closes it).  A frame the
# page throws on fails the script: jsdom only reports the exception, and
# the page would be read as if it had handled the frame.
_PAGE_SCRIPT = r"""
const {makePreloadedPage, send} = require(process.argv[2] + '/simplify2_harness');
const page = makePreloadedPage(process.argv[1]);
const thrown = [];
page.win.addEventListener('error', ev => thrown.push(ev.error));
for (const ev of JSON.parse(require('fs').readFileSync(0, 'utf8'))) send(page.win, ev);
if (thrown.length) throw thrown[0];
process.stdout.write(JSON.stringify({
  shown: page.win._testApi.openTabs().filter(t => t.isSubagentTab).map(t => t.id),
  closed: page.posted.filter(m => m.type === 'closeTab'),
}));
page.close();
"""


def page_after(tab_id: str, frames: list[dict[str, Any]]) -> dict[str, Any]:
    """What the real chat page (``media/main.js`` under jsdom) shows after *frames*.

    Args:
        tab_id: The chat tab the page shows before the first frame.
        frames: The daemon frames one surface received, in order.

    Returns:
        ``shown``: the ids of the sub-agent tabs the page has open, in
        tab order, under every chat tab (whichever one is on screen);
        ``closed``: the ``closeTab`` commands it sent the daemon, as
        it sent them.

    Raises:
        unittest.SkipTest: ``node`` is not on ``PATH``.
        AssertionError: The page threw on a frame; the message is its stack.
    """
    if shutil.which("node") is None:
        raise unittest.SkipTest("node is not available on PATH")
    page = subprocess.run(
        [
            "node", "--no-maglev", "--no-concurrent-sparkplug",
            "-e", _PAGE_SCRIPT, tab_id, str(_WEBAPP_TEST_DIR),
        ],
        input=json.dumps(frames),
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(_WEBAPP_TEST_DIR.parent),
    )
    assert page.returncode == 0, page.stderr
    shown: dict[str, Any] = json.loads(page.stdout)
    return shown


def _on_loop[T](loop: asyncio.AbstractEventLoop, coro: Coroutine[Any, Any, T], timeout: float) -> T:
    """Run *coro* on *loop* and return its result; the *timeout* is kept on that loop.

    The coroutine is cancelled there once *timeout* passes, so nothing of
    it goes on after the caller has failed.  A loop too busy to deliver
    even that is given 30 more seconds, then told to cancel it.
    """
    future = asyncio.run_coroutine_threadsafe(asyncio.wait_for(coro, timeout), loop)
    try:
        return future.result(timeout=timeout + 30)
    except BaseException:
        future.cancel()
        raise


class Client:
    """One chat-page-like local connection and everything it received."""

    def __init__(self, harness: TwoClientHarness, name: str) -> None:
        self.name = name
        self.harness = harness
        self.events: list[dict[str, Any]] = []
        self.tab_id = f"{name}-tab-{uuid.uuid4().hex[:8]}"
        self.closed = False
        self.reader: Any = None
        self.writer: Any = None

        async def _open() -> None:
            # Kept on the loop, not returned: a login done as the caller
            # gives up is the connection that close() then ends.
            self.reader, self.writer = await open_local_connection(
                harness.server, limit=16 * 1024 * 1024,
            )

        try:
            _on_loop(harness.loop, _open(), 10)
        except BaseException:
            self.close()
            raise

        async def _drain() -> None:
            while True:
                line = await self.reader.readline()
                if not line:
                    return
                try:
                    self.events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

        asyncio.run_coroutine_threadsafe(_drain(), harness.loop)

    def send(self, cmd: dict[str, Any]) -> None:
        """Write one JSON command on this connection."""

        async def _send() -> None:
            self.writer.write((json.dumps(cmd) + "\n").encode("utf-8"))
            await self.writer.drain()

        _on_loop(self.harness.loop, _send(), 10)

    def ready(self, restored_tabs: list[dict[str, Any]] | None = None) -> None:
        """Announce this page to the daemon, as ``main.js`` does at boot."""
        self.send({
            "type": "ready",
            "tabId": self.tab_id,
            "restoredTabs": restored_tabs or [],
        })

    def of_type(self, event_type: str, **fields: Any) -> list[dict[str, Any]]:
        """Every event of *event_type* whose *fields* all match."""
        return [
            e for e in list(self.events)
            if e.get("type") == event_type
            and all(e.get(k) == v for k, v in fields.items())
        ]

    def received(self, event_type: str) -> str:
        """What this connection got so far, for the message of a wait that timed out.

        How many events of each type, then the last few of *event_type*
        and the last few errors, with long values cut short (a browser
        frame holds a picture).
        """
        events = list(self.events)
        counts = collections.Counter(str(e.get("type")) for e in events)

        def short(event: dict[str, Any]) -> dict[str, Any]:
            return {
                k: v if len(str(v)) <= 200 else str(v)[:200] + "..."
                for k, v in event.items()
            }

        same = [short(e) for e in events if e.get("type") == event_type][-5:]
        errors = [
            short(e) for e in events
            if str(e.get("type")).endswith("Error") and e.get("type") != event_type
        ][-3:]
        return (
            f"{self.name} received {dict(counts)}; "
            f"its last {event_type} events: {same}; its last errors: {errors}"
        )

    def close(self) -> None:
        """Drop the connection (a closed page or a lost WebSocket)."""
        if self.closed:
            return
        self.closed = True

        async def _close() -> None:
            if self.writer is None:  # the login did not get through
                return
            self.writer.close()
            try:
                await self.writer.wait_closed()
            except Exception:
                pass

        try:
            _on_loop(self.harness.loop, _close(), 5)
        except Exception:
            pass


class TwoClientHarness(DaemonLocalHarness):
    """:class:`DaemonLocalHarness` plus named, independently drained clients."""

    def setUp(self) -> None:
        super().setUp()
        self.clients: list[Client] = []

    def tearDown(self) -> None:
        for client in self.clients:
            client.close()
        super().tearDown()

    def open_client(self, name: str) -> Client:
        """Connect a new page *name* and wait for the daemon to register it.

        A connection the daemon did not have before is the new page's: a
        count would stay put when a closed page leaves meanwhile.
        """
        before = self._local_clients()
        client = Client(self, name)
        self.clients.append(client)
        self.wait_for(
            lambda: self._local_clients() - before,
            what=f"{name}: local connection registered",
        )
        return client

    @staticmethod
    def watch_child(client: Client, task_id: str, parent_tab: str) -> str:
        """Subscribe *client* to a spawned child's stream, as a page does on ``new_tab``.

        Returns the shared sub-agent tab id ``{parent_tab}__sub_{task_id}``.
        """
        sub_tab = f"{parent_tab}__sub_{task_id}"
        client.send({"type": "resumeSession", "taskId": task_id, "tabId": sub_tab})
        return sub_tab

    def open_deferred_tab(self, client: Client, tab_id: str) -> None:
        """Open the registry tab *tab_id* on *client* as its user would.

        A connecting client is offered the other tabs' transcripts
        (``replay_deferred``) and asks for one with a connection-scoped
        ``resumeSession`` when the user opens the tab (main.js
        ``requestDeferredReplay``).
        """
        offer = self.wait_event(client, "replay_deferred", tabId=tab_id)
        client.send({
            "type": "resumeSession",
            "id": offer["chatId"],
            "tabId": tab_id,
            "scoped": True,
        })
        self.wait_event(client, "task_events", tabId=tab_id)

    @staticmethod
    def running_subagent_tabs(client: Client) -> set[str]:
        """Sub-agent tabs *client* was told to open, minus the ones told over."""
        opened: set[str] = set()
        for e in list(client.events):
            if e.get("type") == "openSubagentTab":
                opened.add(str(e["tab_id"]))
            elif e.get("type") == "subagentDone":
                opened.discard(str(e.get("tab_id")))
        return opened

    def _local_clients(self) -> set[object]:
        with self.server._printer._ws_lock:
            return set(self.server._printer._local_clients)

    @staticmethod
    def wait_for(
        predicate: Callable[[], Any], timeout: float = 30.0, what: str = "",
    ) -> Any:
        """Poll *predicate* until truthy; fail with *what* on timeout."""
        deadline = time.monotonic() + timeout
        last: Any = None
        while time.monotonic() < deadline:
            last = predicate()
            if last:
                return last
            time.sleep(0.05)
        raise AssertionError(f"timed out waiting for {what}; last={last!r}")

    def wait_event(
        self, client: Client, event_type: str, timeout: float = 30.0, **fields: Any,
    ) -> dict[str, Any]:
        """Wait until *client* has an *event_type* event matching *fields*.

        A wait that times out says what the client did get
        (:meth:`Client.received`): the reason is more often an event
        that says something else (a tab on another page, an error in
        the tab's place) than no event at all.
        """
        try:
            found: list[dict[str, Any]] = self.wait_for(
                lambda: client.of_type(event_type, **fields),
                timeout=timeout,
                what=f"{client.name}: {event_type} {fields or ''}",
            )
        except AssertionError as exc:
            raise AssertionError(f"{exc}; {client.received(event_type)}") from None
        return found[0]
