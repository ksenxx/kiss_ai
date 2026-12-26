# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a Git or file action forwarded to a slow machine holds up none of the page's commands.

The Explorer's and Source Control view's ``fsAction`` / ``gitAction``
of a tab bound to a machine are forwarded to the machine's daemon and
waited for up to ``MACHINE_COMMIT_TIMEOUT`` (15 minutes: the machine
may wait for the repository's lock or copy a whole folder).  A
connection's commands are dispatched one after another, so a forward
awaited inline held up every later command of the page (a ``stop``, a
``submit``, a tab switch) for as long as the machine took.  The
forwards now run in the background, one after another per connection
and machine, in the order sent.

The "machine" is a loopback listener that accepts the TCP connection
but never answers the TLS client hello, which holds the forward's
connect for the link's handshake bound (``REQUEST_TIMEOUT``): the one
real way to make a machine slow (see
``test_remote_bind_does_not_block_connection.py``).  Real local daemon,
real local connection; no mocks, patches or test doubles.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import tempfile
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from kiss.agents.sorcar import machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import _generate_self_signed_cert, open_local_connection
from kiss.tests.remote_daemon import forget_machines

TAB = "tab-on-hole"


class MachineActionDoesNotBlockTest(IsolatedAsyncioTestCase):
    """The page's commands sent while a machine action waits are answered at once."""

    async def asyncSetUp(self) -> None:
        # Each cleanup is registered as its resource is made, so a failed
        # set-up unwinds what it made; the client closes first, then the
        # daemon stops, then the registry and pin go, then the listener.
        root = Path(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True)))
        self.hole = socket.socket()
        self.addCleanup(self.hole.close)
        self.hole.bind(("127.0.0.1", 0))
        self.hole.listen(8)  # never accepted: the TLS handshake waits until it closes
        certfile = root / "cert.pem"
        keyfile = root / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        # The entry of a machine that was added holds its key (this one is no
        # daemon's): one without a key is an older version's, enrolled first.
        machine = mach.Machine(
            name="hole", url=f"https://127.0.0.1:{self.hole.getsockname()[1]}",
            key=machine_channel.encoded(b"the key of no daemon"),
        )
        self.addCleanup(forget_machines)
        machine.cert_file().parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(certfile, machine.cert_file())
        mach.save_machines([machine])
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=0, certfile=str(certfile),
            keyfile=str(keyfile), url_file=root / "remote-url.json",
            local_endpoint_file=root / "sorcar-local.json",
        )
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        self.reader, self.writer = await open_local_connection(self.server)
        self.addAsyncCleanup(self.writer.wait_closed)
        self.addCleanup(self.writer.close)

    async def _send(self, cmd: dict[str, Any]) -> None:
        self.writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await self.writer.drain()

    async def _next(self) -> dict[str, Any]:
        line = await asyncio.wait_for(self.reader.readline(), timeout=60.0)
        assert line, "local connection closed"
        msg: dict[str, Any] = json.loads(line.decode("utf-8"))
        return msg

    async def _replies(self, count: int) -> list[str]:
        """The next *count* ``pong`` / ``tabs_state`` / action replies, in order.

        An action reply is named by its token.  One deadline covers the
        whole wait: heartbeats do not extend it.
        """
        replies: list[str] = []
        async with asyncio.timeout(120):
            while len(replies) < count:
                msg = await self._next()
                if msg.get("type") in ("gitActionResult", "fsResult"):
                    self.assertEqual(msg["machine"], "hole")
                    self.assertIn("hole (https://127.0.0.1:", msg["error"])
                    replies.append(str(msg["token"]))
                elif msg.get("type") in ("pong", "tabs_state"):
                    replies.append(msg["type"])
        return replies

    @staticmethod
    def _git_action(token: str) -> dict[str, Any]:
        return {
            "type": "gitAction", "action": "checkout", "sha": "abc1234", "tabId": TAB,
            "workDir": "/work", "token": token, "machine": "hole",
        }

    @staticmethod
    def _fs_action(token: str) -> dict[str, Any]:
        return {
            "type": "fsAction", "action": "delete", "path": "/work/a.txt", "tabId": TAB,
            "workDir": "/work", "token": token, "machine": "hole",
        }

    async def test_the_pages_next_commands_are_answered_while_an_action_waits(self) -> None:
        await self._send(self._git_action("git-1"))
        await self._send({"type": "ping"})
        await self._send({"type": "openTab", "tabId": "tab-other", "title": "other"})
        # The machine holds the action until its listener closes: the
        # page's later commands are answered first.
        self.assertEqual(
            sorted(await self._replies(2)), ["pong", "tabs_state"],
            "the page's commands waited for the machine's Git action",
        )
        self.hole.close()  # releases the action at once
        self.assertEqual(await self._replies(1), ["git-1"])

    async def test_a_pages_actions_on_a_machine_keep_their_order(self) -> None:
        await self._send(self._fs_action("fs-1"))
        await self._send(self._git_action("git-2"))
        await self._send(self._fs_action("fs-3"))
        self.assertEqual(await self._replies(3), ["fs-1", "git-2", "fs-3"])
