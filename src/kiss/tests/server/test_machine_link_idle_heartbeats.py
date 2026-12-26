# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""An idle ``MachineLink`` outlives the daemon's heartbeats, and a dead socket is replaced.

Reproduces the hourly ``keepalive ping failed`` / ``CHATS: <machine>
did not answer: ... keepalive ping timeout`` of a daemon with a
registered machine.  The daemon's watchdog pushes a ``heartbeat``
frame at every connected socket every 15 s, the link's request socket
only reads between requests, and the websockets sync client pauses
its reader once 16 frames are queued: from then on the pongs of the
socket's own keepalive pings went unread and the keepalive closed the
socket after four idle minutes.  The next request (a history fetch,
a ping, the chat drop-down's focus) failed and the machine backed off
as unreachable.

Both halves of the fix run against a real in-process daemon whose
watchdog ticks every 50 ms and a link whose keepalive runs every
300 ms, so a few seconds stand in for the field's minutes:

* the request socket has no queue limit, so an idle link sees more
  heartbeats than that limit and still answers the next request;
* a socket the daemon closed meanwhile is replaced by a fresh one
  within the same request, without the back-off that fails every
  other request to the machine meanwhile.

The daemon has a remote password (a machine is added with it) and the
link is the encrypted, signed channel a registered machine gets.
"""

from __future__ import annotations

import asyncio
import time
from unittest import TestCase

import kiss.agents.sorcar.machines as mach
import kiss.core.user_config as vc
import kiss.server.web_server as web_server
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.remote_daemon import forget_machines
from kiss.tests.server.conftest import start_threaded_tls_daemon

WATCHDOG_INTERVAL = 0.05
KEEPALIVE = 0.3
# What a pong may take.  Not KEEPALIVE: a machine running a hundred test
# processes answers a ping later than that, and the keepalive then closed
# a socket that nothing was wrong with.
PONG_TIMEOUT = 10.0
# Twice the library's queue limit of 16 frames, at which the reader of a
# socket that has the limit stops.  A watchdog tick takes ~0.2 s with
# its checks, so these are ~6 idle seconds and ~20 keepalive pings.
UNREAD_FRAMES = 32


async def _close_peer(server: RemoteAccessServer, address: tuple[str, int]) -> int:
    """Close the daemon's sockets whose peer is *address*; return how many there were.

    Run on the daemon's loop: the servers' connection sets change there.
    """
    servers = (server._ws_server, server._ws_loopback_server)
    peers = [
        ws for srv in servers if srv is not None for ws in srv.connections
        if ws.remote_address[:2] == address
    ]
    await asyncio.gather(*(ws.close() for ws in peers))
    return len(peers)


class TestMachineLinkIdleHeartbeats(TestCase):
    """One real daemon with a fast watchdog, one ``MachineLink`` to it."""

    def setUp(self) -> None:
        # Each cleanup is registered as its resource starts (unittest
        # skips ``tearDown`` when the set-up fails); the timing comes
        # back once the daemon has stopped.
        for module, name in (
            (web_server, "TUNNEL_CHECK_INTERVAL"), (mach, "LINK_PING_INTERVAL"),
            (mach, "LINK_PING_TIMEOUT"),
        ):
            self.addCleanup(setattr, module, name, getattr(module, name))
        # The watchdog reads the module constant on every tick.
        web_server.TUNNEL_CHECK_INTERVAL = WATCHDOG_INTERVAL  # type: ignore[assignment]
        mach.LINK_PING_INTERVAL = KEEPALIVE
        mach.LINK_PING_TIMEOUT = PONG_TIMEOUT
        self.server, self.loop, _root = start_threaded_tls_daemon(self, "kiss-link-idle-")
        forget_machines()
        self.addCleanup(forget_machines)
        self.addCleanup(mach.close_links)
        vc.save_config({"remote_password": "pw-box"})
        self.machine = mach.add_and_introduce(
            "box", f"https://127.0.0.1:{self.server.port}", "pw-box",
        ).machine
        self.link = mach.link_for(self.machine)


    def test_idle_link_survives_many_heartbeats(self) -> None:
        """More unread heartbeats than the library's queue limit do not kill the request socket."""
        self.assertEqual(self.link.request({"type": "ping"}, "pong")["type"], "pong")
        socket_before = self.link._ws
        assert socket_before is not None
        # The idle link reads nothing, so the heartbeats pile up in its
        # socket.  With a queue limit the reader stops at 17 of them,
        # pongs go unread and the keepalive closes the socket.
        unread = socket_before.recv_messages.frames
        deadline = time.monotonic() + 120
        while unread.qsize() < UNREAD_FRAMES:
            stopped = f"at {unread.qsize()} unread frames"
            self.assertEqual(socket_before.protocol.state.name, "OPEN", stopped)
            self.assertLess(time.monotonic(), deadline, stopped)
            time.sleep(0.05)
        # Still the same, living socket: the daemon kept its side open
        # and the link's keepalive never gave up on it.
        self.assertEqual(self.link.request({"type": "ping"}, "pong")["type"], "pong")
        self.assertIs(self.link._ws, socket_before)
        self.assertEqual(self.link._health.retry_at, 0.0)

    def test_request_replaces_a_socket_the_daemon_closed(self) -> None:
        """A kept socket the daemon closed is replaced, with no back-off."""
        self.assertEqual(self.link.request({"type": "ping"}, "pong")["type"], "pong")
        socket_before = self.link._ws
        assert socket_before is not None
        # The daemon drops the idle peer: its side of the link's socket
        # is closed for real.  The link is idle meanwhile, held under its
        # lock: the daemon pings the machines of a registry that changed,
        # "box" through this very link, and a request the close cut short
        # after its command went out backs the machine off, as it must
        # (the machine may have run it).
        with self.link._lock:
            closing = _close_peer(self.server, socket_before.local_address[:2])
            self.assertEqual(asyncio.run_coroutine_threadsafe(closing, self.loop).result(10), 1)
            deadline = time.monotonic() + 5
            while socket_before.protocol.state.name != "CLOSED":
                self.assertLess(
                    time.monotonic(), deadline, "the link's socket never saw the close",
                )
                time.sleep(0.05)
        # The same request succeeds over a fresh socket; the machine is
        # not written off (no back-off).
        self.assertEqual(self.link.request({"type": "ping"}, "pong")["type"], "pong")
        self.assertIsNot(self.link._ws, socket_before)
        self.assertEqual(self.link._health.retry_at, 0.0)
        # A daemon that is really gone still counts as down.
        asyncio.run_coroutine_threadsafe(self.server.stop_async(), self.loop).result(60)
        with self.assertRaises(mach.MachineError):
            self.link.request({"type": "ping"}, "pong", timeout=3)
        self.assertGreater(self.link._health.retry_at, 0.0)
