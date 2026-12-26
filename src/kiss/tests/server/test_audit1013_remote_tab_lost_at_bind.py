# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-13: a stream lost while being bound must not stay the tab's binding.

``RemoteTabs._bind`` opens the stream (``RemoteTab.__init__`` connects and
starts the relay thread) outside the lock and registers it under the lock
afterwards.  A remote daemon that drops the socket right after ``auth_ok``
(restarting, a link that flaps) ends the relay thread, whose ``dropped``
ran BEFORE the registration: it found the stream unregistered, took it for
one already retired and did nothing.  ``_bind`` then installed the dead
stream as the tab's binding and announced it.  Every later submit on the
tab with the same machine reused that stream and was refused with "the
connection is lost"; the tab never re-bound on its own, so the user had to
pick another machine or close the tab.

Now ``dropped`` retires the stream whether or not it is registered, and
``_bind`` refuses the run instead of installing a retired stream.

The remote daemon stand-in is a loopback TLS WebSocket server that
admits the link as a daemon does and closes at once.  Which of the two
threads reaches the lock first is the scheduler's call, so the submit is
repeated on fresh tabs: before the fix a fair share of them stay bound to
a dead stream.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import shutil
import socket
import ssl
import threading
import time
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from kiss.agents.sorcar import machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.core import pqc
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.agents.sorcar.test_audit1012_sorcar_core_machine_link_send import _admit
from kiss.tests.local_ws import _generate_self_signed_cert, make_test_tls, open_local_connection
from kiss.tests.server.parallel_agent_harness import IsolatedKissHome
from kiss.tests.server.remote_tabs_probe import machine_of
from kiss.tests.server.test_audit1012_leftovers_remote_tab_deaf_daemon import receive_until

_ROUNDS = 40
_CLOSE_FRAME = b"\x88\x02\x03\xe8"  # close, code 1000
_MAX_REQUEST = 64 * 1024
_CONNECTION_DEADLINE = 10.0
"""Seconds one connection may take in all: the TLS handshake, the upgrade and the admission."""


def _cut_off(
    control: socket.socket, done: threading.Event, stop: threading.Event, deadline: float,
) -> None:
    """Shut *control* down at the monotonic *deadline* or at *stop*, unless *done* comes first.

    *control* duplicates the socket being served: shutting it down ends
    whatever read or write the handshake is in, so a client that
    trickles its bytes keeps the one serving thread neither past the
    connection's deadline nor past the stand-in's stop.
    """
    while not done.wait(0.05):
        if stop.is_set() or time.monotonic() >= deadline:
            with contextlib.suppress(OSError):
                control.shutdown(socket.SHUT_RDWR)
            return


def _serve_one(
    raw: socket.socket, ctx: ssl.SSLContext, sign_key: pqc.SignKey, stop: threading.Event,
) -> None:
    """Serve the connection *raw* (:func:`_admit_then_close`) within one deadline, and close it."""
    with raw, raw.dup() as control:
        done = threading.Event()
        cutoff = threading.Thread(
            target=_cut_off, args=(control, done, stop, time.monotonic() + _CONNECTION_DEADLINE),
            name="flapping-daemon-cutoff", daemon=True,
        )
        cutoff.start()
        try:
            _admit_then_close(raw, ctx, sign_key)
        except OSError:
            # One client's broken, stalled or cut-off handshake ends that
            # connection, not the stand-in: the tab sees it lost.
            pass
        finally:
            done.set()
            cutoff.join()  # before *control* is closed: its descriptor is not reused under it


def _admit_then_close(raw: socket.socket, ctx: ssl.SSLContext, sign_key: pqc.SignKey) -> None:
    """Serve the connection *raw*: the upgrade, the link's handshake, then the close."""
    with ctx.wrap_socket(raw, server_side=True) as tls:
        request = b""
        while b"\r\n\r\n" not in request and len(request) < _MAX_REQUEST:
            chunk = tls.recv(4096)
            if not chunk:
                break
            request += chunk
        key = ""
        for line in request.decode("latin-1").split("\r\n"):
            if line.lower().startswith("sec-websocket-key:"):
                key = line.split(":", 1)[1].strip()
        accept = base64.b64encode(
            hashlib.sha1(
                (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode(),
            ).digest()
        ).decode()
        tls.sendall(
            b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
            b"Connection: Upgrade\r\nSec-WebSocket-Accept: "
            + accept.encode()
            + b"\r\n\r\n",
        )
        # auth_ok and the close in one segment: the stream is
        # dead by the time the client has read its welcome.
        tls.sendall(_admit(tls, sign_key) + _CLOSE_FRAME)


def _auth_ok_then_close_server(
    tmp: Path, sign_key: pqc.SignKey,
) -> tuple[threading.Thread, int, Path, threading.Event]:
    """A daemon stand-in, known by *sign_key*, that admits the link and drops it at once."""
    certfile, keyfile, ca_file = make_test_tls(tmp)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile, keyfile)
    ctx.num_tickets = 0
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(4)
    listener.settimeout(0.2)
    port = listener.getsockname()[1]
    stop = threading.Event()

    def serve() -> None:
        try:
            while not stop.is_set():
                try:
                    raw, _ = listener.accept()
                except TimeoutError:
                    continue
                _serve_one(raw, ctx, sign_key, stop)
        finally:
            listener.close()

    thread = threading.Thread(target=serve, name="flapping-daemon", daemon=True)
    thread.start()
    return thread, port, ca_file, stop


def _stop_flapping_server(stop: threading.Event, thread: threading.Thread) -> None:
    """Stop the flapping daemon stand-in and check that its thread ended."""
    stop.set()
    thread.join(30)
    assert not thread.is_alive(), "the flapping daemon stand-in did not stop"


class TestRemoteTabLostAtBind(IsolatedAsyncioTestCase):
    """One local daemon, one "remote daemon" that drops every stream, one client."""

    async def asyncSetUp(self) -> None:
        # A home of its own (the machine registry and its pins stay out of
        # the session's KISS_HOME), and cleanups registered as each
        # resource is acquired: unittest skips the tear-down when the
        # set-up fails.
        home = IsolatedKissHome(prefix="kiss-flap-tab-")
        self.addCleanup(home.cleanup)
        self.tmpdir = str(home.tmpdir)
        root = home.tmpdir
        self.addCleanup(mach.close_links)
        sign_key = pqc.new_sign_key()
        flap_thread, port, ca_file, flap_stop = _auth_ok_then_close_server(root / "flap", sign_key)
        self.addCleanup(_stop_flapping_server, flap_stop, flap_thread)
        flap = mach.Machine(
            name="flap", url=f"https://127.0.0.1:{port}",
            key=machine_channel.encoded(sign_key.public),
        )
        flap.cert_file().parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ca_file, flap.cert_file())
        mach.save_machines([flap])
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

    async def test_a_stream_dropped_during_bind_never_becomes_the_binding(self) -> None:
        remote_tabs = self.server._server_api.remote_tabs
        stuck: list[str] = []
        for i in range(_ROUNDS):
            tab_id = f"tab-flap-{i}"
            await self._send(
                {"type": "submit", "tabId": tab_id, "machine": "flap", "prompt": "hi",
                 "workDir": self.tmpdir}
            )
            error = await receive_until(self.reader, 30.0, type="error", tabId=tab_id)
            # The stream was admitted and then lost: a link the machine
            # refuses, or one that cannot be dialled, reads otherwise.
            self.assertEqual(error["text"], "lost the connection to flap")
            # Whichever thread won: the dead stream is not the tab's binding.
            deadline = time.monotonic() + 2.0
            while machine_of(remote_tabs, tab_id) and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            if machine_of(remote_tabs, tab_id):
                stuck.append(tab_id)
        self.assertEqual(stuck, [], f"{len(stuck)}/{_ROUNDS} tabs kept a dead stream as binding")
