# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-12 (leftovers): a remote tab's send cannot wedge on a deaf daemon.

``RemoteTab.send`` wrote with the synchronous ``websockets`` client's
``send``, which has no deadline and holds the connection's write lock.
A remote daemon that stopped reading (frozen, suspended, half-open NAT)
left the executor thread of ``remote_tabs.route`` blocked for good:

* the client's command loop (``async for message in websocket`` in
  ``web_server``) awaits that ``to_thread`` call, so every later
  command of that surface (any tab: ``stop``, ``submit``, ``closeTab``)
  was never read;
* ``RemoteTab.close`` (a ``closeTab``, a re-bind, ``close_all`` at
  daemon shutdown) needs the same write lock, so the daemon could not
  shut down either.

The send now goes through ``local_endpoint.send`` with the link's
``REQUEST_TIMEOUT``; a write that misses it closes the socket
underneath, which fails the command on the tab and ends the stream as
a lost connection.

The remote daemon stand-in is the sorcar-core fixer's loopback TLS
server: it completes the WebSocket upgrade, admits the link as a
daemon does and never reads again, so a large ``submit`` (one that
deflating does not shrink: the link deflates what it seals) fills the
kernel buffers.  Before the fix this test times out waiting for the
tab's ``error`` (and its teardown hangs in ``close_all``).
"""

from __future__ import annotations

import asyncio
import base64
import functools
import json
import os
import shutil
import threading
import time
from typing import Any
from unittest import IsolatedAsyncioTestCase

from websockets.asyncio.client import connect
from websockets.asyncio.server import ServerConnection, serve

from kiss.agents.sorcar import machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.core import pqc
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.agents.sorcar.test_audit1012_sorcar_core_machine_link_send import (
    _PAD_BYTES,
    _auth_ok_then_deaf_server,
)
from kiss.tests.local_ws import LocalReader, _generate_self_signed_cert, open_local_connection
from kiss.tests.server.parallel_agent_harness import IsolatedKissHome
from kiss.tests.server.remote_tabs_probe import machine_of

_TAB = "tab-deaf"


async def receive_until(reader: LocalReader, timeout: float, **fields: Any) -> dict[str, Any]:
    """Return the first message of *reader* carrying *fields*, within *timeout* seconds in all.

    ``asyncio.timeout`` alone does not bound the wait: a frame the
    connection already buffered is read without suspending, so its
    callback never runs while a backlog drains.  The deadline is
    checked before every read, so nothing is consumed once it has
    passed, and again before a match is returned, so a match whose
    read or decoding ended late is refused.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    try:
        async with asyncio.timeout_at(deadline):
            while loop.time() < deadline:
                line = await reader.readline()
                assert line, "local connection closed"
                msg: dict[str, Any] = json.loads(line.decode("utf-8"))
                if fields.items() <= msg.items() and loop.time() < deadline:
                    return msg
    except TimeoutError:
        pass
    raise AssertionError(f"no message with {fields} within {timeout:g} s")


_WANTED = '{"type": "wanted"}'
# About 600 kB: read from the buffer in well under 5 ms, decoded in more.
_ZEROS = ",".join(["0"] * 300000)


async def _send_then_wait(frames: list[str], ws: ServerConnection) -> None:
    for frame in frames:
        await ws.send(frame)
    await ws.wait_closed()


async def _receive_behind(frames: list[str]) -> None:
    """A 5 ms wait over the buffered *frames* refuses and leaves the last ``wanted``."""
    async with serve(functools.partial(_send_then_wait, frames), "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        async with connect(f"ws://127.0.0.1:{port}", max_queue=None) as ws:
            await asyncio.sleep(0.5)  # the frames arrive and are buffered
            reader = LocalReader(ws)
            try:
                await receive_until(reader, 0.005, type="wanted")
            except AssertionError:
                # Nothing was consumed past the deadline: the last frame is still there.
                assert await receive_until(reader, 10.0, type="wanted") == {"type": "wanted"}
                return
            raise AssertionError("a reply read past the deadline was accepted")


def test_receive_until_keeps_its_deadline_behind_buffered_frames() -> None:
    asyncio.run(_receive_behind(['{"type": "heartbeat"}'] * 5000 + [_WANTED]))
    # One large match whose decoding crosses the deadline is refused.
    asyncio.run(_receive_behind(['{"type": "wanted", "payload": [' + _ZEROS + "]}", _WANTED]))
    # A large non-match decoded past the deadline does not let the next reply be consumed.
    asyncio.run(_receive_behind(['{"type": "heartbeat", "payload": [' + _ZEROS + "]}", _WANTED]))


def _stop_deaf_server(stop: threading.Event, thread: threading.Thread) -> None:
    """Stop the deaf daemon stand-in and check that its thread ended."""
    stop.set()
    thread.join(30)
    assert not thread.is_alive(), "the deaf daemon stand-in did not stop"


class TestRemoteTabDeafDaemon(IsolatedAsyncioTestCase):
    """One local daemon, one deaf "remote daemon", one client."""

    async def asyncSetUp(self) -> None:
        # A home of its own, and cleanups registered as each resource is
        # acquired (unittest skips the tear-down when the set-up fails):
        # the machine registry and its pins stay out of the session's
        # KISS_HOME, and the daemon records the 16 MiB prompt in the
        # composer history of a database of its own; the process-wide
        # one would replay it to every later test's ``ready`` (a 17 MB
        # ``inputHistory`` frame).
        home = IsolatedKissHome(prefix="kiss-deaf-tab-")
        self.addCleanup(home.cleanup)
        self.tmpdir = str(home.tmpdir)
        root = home.tmpdir
        self.addCleanup(mach.close_links)
        sign_key = pqc.new_sign_key()
        deaf_thread, port, ca_file, deaf_stop = _auth_ok_then_deaf_server(root / "deaf", sign_key)
        self.addCleanup(_stop_deaf_server, deaf_stop, deaf_thread)
        deaf = mach.Machine(
            name="deaf", url=f"https://127.0.0.1:{port}",
            key=machine_channel.encoded(sign_key.public),
        )
        deaf.cert_file().parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ca_file, deaf.cert_file())
        mach.save_machines([deaf])
        certfile = root / "cert.pem"
        keyfile = root / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=root / "remote-url.json",
            local_endpoint_file=root / "sorcar-local.json",
        )
        # Registered before the start: one that fails part-way is stopped too.
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        self.reader, self.writer = await open_local_connection(self.server)
        self.addCleanup(self.writer.close)

    async def _send(self, cmd: dict[str, Any]) -> None:
        self.writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await self.writer.drain()

    async def test_submit_to_a_deaf_machine_fails_in_time_and_keeps_the_daemon_responsive(
        self,
    ) -> None:
        started = time.monotonic()
        await self._send(
            {
                "type": "submit",
                "tabId": _TAB,
                "machine": "deaf",
                "prompt": base64.b64encode(os.urandom(_PAD_BYTES)).decode(),
                "workDir": self.tmpdir,
            }
        )
        error = await receive_until(self.reader, 60.0, type="error")
        self.assertEqual(error.get("tabId"), _TAB)
        # The stream was bound and its write is what failed: a machine
        # that cannot be reached at all is refused as "unreachable".
        self.assertEqual(error["text"], "lost the connection to deaf")
        self.assertLess(time.monotonic() - started, 40.0)
        # The stream is gone and the tab is home again.
        deadline = time.monotonic() + 10.0
        while machine_of(self.server._server_api.remote_tabs, _TAB) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        self.assertEqual(machine_of(self.server._server_api.remote_tabs, _TAB), "")
        # The client's command loop is free: the next command is answered at once.
        started = time.monotonic()
        await self._send({"type": "ping"})
        await receive_until(self.reader, 10.0, type="pong")
        self.assertLess(time.monotonic() - started, 5.0)
        # Daemon shutdown (``close_all``) does not wait behind the stream.
        started = time.monotonic()
        await self.server.stop_async()
        self.assertLess(time.monotonic() - started, 15.0)
