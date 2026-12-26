# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A stand-in for another machine's daemon: a server whose answers a test scripts.

For the tests of what a machine link does with a daemon's frames (the
reply of an older daemon, a push that comes before an echo, a reply
that never comes).  A real daemon answers as the current code does, so
those tests need a peer that answers as they say.

The stand-in is that peer and nothing more.  It runs the daemon's end
of the handshake of :mod:`kiss.agents.sorcar.machine_channel` with a
key of its own, admits whichever machine dials it, enrols one that
proves its password, and answers every command of an admitted link
with the frames a function of the test returns.  It keeps no registry
and checks no key: what a daemon refuses is tested against a real
daemon (:mod:`kiss.tests.remote_daemon`).
"""

from __future__ import annotations

import json
import os
import ssl
import threading
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from websockets.sync.server import Server, ServerConnection, serve

from kiss.agents.sorcar import machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.core import pqc
from kiss.tests.local_ws import make_test_tls

PASSWORD = "pw"
"""The remote password of every stand-in: what a test adds one with."""

AUTH_OK = {"type": "auth_ok", "local": True, "echoesGeneration": True}
"""What a current daemon answers a machine whose link it admits, but for ``"zstd": true``:
a stand-in says nothing about Zstandard, as an older daemon, and is sent deflate."""

Answer = Callable[[dict[str, Any]], list[dict[str, Any]]]
"""A test's script: the frames the stand-in sends for a command of the link."""

EnrolReply = Callable[[dict[str, Any]], object]
"""A test's script of an enrolment: what the stand-in answers in place of its usual reply."""


def _sealed(channel: machine_channel.Channel, frame: object) -> bytes:
    """Return *frame* as the next sealed message of *channel*."""
    return channel.seal(json.dumps(frame))


def _serve_link(
    ws: ServerConnection, key: pqc.SignKey, card: dict[str, str], auth_ok: dict[str, Any],
    answer: Answer, enrol_reply: EnrolReply | None,
) -> None:
    """Serve one connection of a stand-in: the handshake, then an enrolment or the commands.

    Args:
        ws: The connection a machine dialled.
        key: The stand-in's signing key.
        card: The card the stand-in gives of itself to a machine it enrols.
        auth_ok: What it answers a machine it admits.
        answer: The frames it sends for each command.
        enrol_reply: What it answers an enrolment with (:func:`stand_in`).
    """
    hello = machine_channel.Hello.parse(json.loads(ws.recv())["machine"])
    clear, session = machine_channel.answer(hello, key)
    ws.send(json.dumps(clear))
    channel = session.channel(client=False)
    finish = json.loads(channel.open(ws.recv()))
    refusal = {"type": machine_channel.REFUSAL_TYPE, "reason": "not signed"}
    if not session.finished(hello.key, finish.get("signature")):
        ws.send(_sealed(channel, refusal))
        return
    channel.limit = machine_channel.MESSAGE_MAX_BYTES  # as a daemon's, once the finish verified
    if not hello.enrol:
        ws.send(_sealed(channel, auth_ok))
        for raw in ws:
            for frame in answer(json.loads(channel.open(raw))):
                ws.send(_sealed(channel, frame))
        return
    if not session.proves(PASSWORD, True, finish.get("proof")):
        ws.send(_sealed(channel, {**refusal, "reason": "wrong", "code": "password"}))
        return
    ws.send(_sealed(channel, {**auth_ok, "proof": session.proof(PASSWORD, False)}))
    channel.open(ws.recv())  # the ``machineEnrol`` request: a stand-in registers nobody
    reply = {"card": card} if enrol_reply is None else enrol_reply({"card": card})
    if reply is not None:
        ws.send(_sealed(channel, reply))


def _serve_until_shutdown(server: Server) -> None:
    """Serve until ``server.shutdown()``, then close the wake-up pipe websockets 15 leaves open.

    ``shutdown()`` closes the listening socket and then writes one byte to
    the pipe, so the pipe is closed only once that byte is read: its last
    use.  A shutdown that closes the socket while the loop registers it
    makes the registration fail with ``EBADF``; the loop ends then too.
    From websockets 17 on the wake-up channel is a socket pair the library
    closes itself, and Windows has none: nothing is left to close there.
    """
    try:
        server.serve_forever()
    except OSError:
        if server.socket.fileno() != -1:  # not a socket the shutdown closed
            raise
    watcher = getattr(server, "shutdown_watcher", None)
    if isinstance(watcher, int):
        os.read(watcher, 1)
        os.close(watcher)
        os.close(server.shutdown_notifier)


def stand_in(
    tmp: Path, answer: Answer, auth_ok: dict[str, Any] | None = None,
    enrol_reply: EnrolReply | None = None,
) -> tuple[Server, mach.Machine, Path]:
    """Serve a stand-in daemon over ``wss://``; return it, its registry entry and its CA file.

    Args:
        tmp: A directory for the stand-in's certificate.
        answer: The frames the stand-in sends for each command of an
            admitted link.
        auth_ok: What it answers a machine it admits; :data:`AUTH_OK`
            when ``None``.
        enrol_reply: What it answers the request of a machine it
            enrols.  ``None``: as a daemon that registered nobody
            does, with ``{"card": its card}``.  Else a function that
            is called with that reply and returns what is sent in its
            place, as JSON, or ``None`` to hang up without an answer.

    Returns:
        The server (the caller shuts it down), the machine as a
        registry holds it once it is added (its URL and its key; a
        test may save it, or add the stand-in at that URL with
        :data:`PASSWORD`), and the file of the CA to pin for it.
    """
    certfile, keyfile, ca_file = make_test_tls(tmp)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile, keyfile)
    # As ``web_server._create_ssl_context``: a TLS 1.3 session ticket
    # read by the sync client's receive thread while its main thread
    # writes the upgrade intermittently loses the upgrade.
    ctx.num_tickets = 0
    key = pqc.new_sign_key()
    card = {"name": "stand-in", "url": "", "key": machine_channel.encoded(key.public)}
    handler = partial(
        _serve_link, key=key, card=card, auth_ok=AUTH_OK if auth_ok is None else auth_ok,
        answer=answer, enrol_reply=enrol_reply,
    )
    server = serve(handler, "127.0.0.1", 0, ssl=ctx)
    threading.Thread(target=_serve_until_shutdown, args=(server,), name="stand-in-daemon",
                     daemon=True).start()
    card["url"] = f"https://127.0.0.1:{server.socket.getsockname()[1]}"
    return server, mach.Machine(name="stand-in", url=card["url"], key=card["key"]), ca_file
