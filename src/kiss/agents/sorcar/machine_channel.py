# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The post-quantum channel of a machine link: who the other machine is, and nobody in between.

A machine link (:mod:`kiss.agents.sorcar.machines`) is a WebSocket to
another machine's daemon, dialled at that machine's https URL.  Behind a
tunnel the TLS of that URL ends at the tunnel's provider, and its
certificate proves nothing about the machine, so the link carries a
channel of its own inside the WebSocket.  Every algorithm in it is one of
:mod:`kiss.core.pqc`; this module names none.

A machine is its signing key (``keys/machine.sig`` of its home,
:func:`kiss.core.machine_keys.machine_sign_key`).  The handshake, version
:data:`VERSION`:

1. The dialling machine sends, in its ``auth`` frame, a :class:`Hello`:
   its name, its public signing key, a key pair made for this connection
   alone to seal a secret to, 32 random bytes, and whether it asks to be
   enrolled (``enrol``).  The frame says nothing else that the daemon
   believes: it travels in the clear, and whoever ends the TLS of the
   URL may have written it.
2. The daemon answers (:func:`answer`) with its public signing key, 32
   random bytes, a fresh 32-byte secret sealed to the hello's key, and
   its signature over everything both said so far (the transcript,
   :func:`_transcript`).
3. The dialling machine (:func:`accept`) takes the answer only from the
   key it has registered for that machine (while enrolling: from any
   key, which it trusts later), verifies the signature and opens the
   secret.  Both ends now hold a :class:`Session` and derive one key per
   direction from it (:meth:`Session.channel`).
4. Every WebSocket message from here on is sealed by a :class:`Channel`
   and sent as a binary message: its context names the direction and
   the number of the message in that direction, from 0, so a message
   that was altered, repeated, dropped, sent out of order or sent in the
   clear does not open, and whoever finds one ends the connection.  One
   key seals :data:`MESSAGE_LIMIT` messages, then the connection ends.
   An end opens no message of more bytes than its :attr:`Channel.limit`,
   compressed or not: :data:`HANDSHAKE_MAX_BYTES` until the handshake is
   over, :data:`MESSAGE_MAX_BYTES` once it admitted the other end.
   The WebSocket's own control frames (ping, pong, close) are not
   sealed: they carry nothing, and whoever can alter them can cut the
   connection anyway.
5. The dialling machine's first sealed message (:func:`finish`) is its
   signature over the transcript and the daemon's signature, with what
   the connection is for (its *role*: a request link or a stream); the
   daemon admits nothing before it verified the signature
   (:meth:`Session.finished`), and takes the role from this message
   alone.  The daemon's usual ``auth_ok`` follows, sealed.

A channel shrinks a long text before it seals it.  Each end says in its
first sealed message (the finish, the ``auth_ok``) whether it opens
Zstandard (:data:`ZSTD`), and an end seals with it only for one that
said so (:func:`opens_zstd`): it costs a sixth of deflate's time for
about the same bytes.  Every other text is deflated, which every
version opens.

A machine that is not registered yet enrols with the daemon's remote
password, which neither end ever sends: each proves that it knows it
(:meth:`Session.proof`).  The dialling machine proves first, in its
finish; the daemon checks the proof before it gives its own, in the
sealed ``auth_ok``, and the dialling machine trusts the daemon's key only
then.  A daemon that proved first would hand everybody who can reach its
URL a value to test guesses of the password against.  What remains: the
daemon itself, and so whoever answers in its place on a URL whose TLS
they control, gets that value from the dialling machine, so the password
of a machine added by URL should be one nobody can guess (the one
``install.sh`` draws is).

:class:`SealedClientConnection` is the dialling end's WebSocket: it seals
what it sends and opens what it receives once it was given the channel.
The daemon's connection class does the same
(``kiss.server.web_server._HeadAwareServerConnection``).
"""

from __future__ import annotations

import base64
import binascii
import logging
import secrets
import threading
import zlib
from dataclasses import dataclass
from typing import Any, Literal, overload

from websockets.exceptions import ConnectionClosedError
from websockets.sync.client import ClientConnection
from websockets.typing import Data

from kiss.core import pqc

try:
    from compression import zstd
except ImportError:  # a Python built without libzstd: the channel deflates, as it always could
    zstd = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

ZSTD = zstd is not None
"""Whether this end opens Zstandard: what its first sealed message says under ``"zstd"``."""

VERSION = 1
"""The version of the handshake; a hello or an answer of any other is refused."""

ANSWER_TYPE = "machine_hello"
"""The ``type`` of the daemon's answer to a hello."""

FINISH_TYPE = "machine_finish"
"""The ``type`` of the dialling machine's first sealed message."""

REFUSAL_TYPE = "machine_refused"
"""The ``type`` of the frame a daemon refuses a link with: ``reason`` says why, in words for
the user, and ``code`` is ``"password"`` when the dialling machine did not prove the password."""

MESSAGE_LIMIT = 2**32
"""How many messages one direction of a channel seals: the bound of ``pqc.encrypt`` for one key."""

HANDSHAKE_MAX_BYTES = 1 << 16
"""The most bytes a sealed message of the handshake may hold once opened.

The dialling machine's finish and the daemon's answer to it: a signature
of a few thousand bytes and a few short fields.  An end opens nothing
larger from a peer that has proved nothing yet (:attr:`Channel.limit`)."""

MESSAGE_MAX_BYTES = 64 * 1024 * 1024
"""The most bytes a message of an admitted machine may hold once opened.

What a daemon's WebSocket takes from any client; each end raises its
:attr:`Channel.limit` to this once the handshake admitted the other."""

SEALED_EXTRA_BYTES = 38
"""How many bytes longer than the message a sealed message is, at most.

What ``pqc.encrypt`` adds (37) and the byte that says what the message
holds; a deflated message is shorter than the text it carries.  An end
takes no sealed message longer than its :attr:`Channel.limit` and this
many bytes: it does not decrypt one.  The dialling end's WebSocket
reads no frame past :data:`HANDSHAKE_MAX_BYTES` and these until the
daemon answered the hello, and none past :data:`MESSAGE_MAX_BYTES` and
these after."""

_RANDOM_BYTES = 32
_LABEL = b"kiss-machine-link|v1|"
_CLIENT, _SERVER = b"client", b"server"

_TEXT = 1
"""The bit of a sealed message's first byte that says the message is text, not bytes."""

_DEFLATED = 2
"""The bit of that byte that says the message was deflated before it was sealed."""

_ZSTD = 4
"""The bit of that byte that says the message was compressed with Zstandard instead."""

_DEFLATE_FROM = 1024
"""Bytes of text from which a message is compressed: the JSON of a link shrinks to a fifth."""

_ZSTD_LEVEL = 3
"""The Zstandard level: sealing a transcript takes a sixth of deflate's time, for bytes within
6% of deflate's either way (fewer for long messages of prose, more for short ones)."""

_ZSTD_WINDOW_LOG = 21
"""The widest window of a Zstandard frame an end opens, as a power of two: 2 MiB, the widest
:data:`_ZSTD_LEVEL` makes.  A frame that asks its opener to set aside more is refused."""


class ChannelError(Exception):
    """A handshake message or a sealed message that is not accepted; the text says why."""


def encoded(data: bytes) -> str:
    """Return *data* as the text a handshake field or a registry entry holds (base64)."""
    return base64.b64encode(data).decode("ascii")


def decoded(text: object) -> bytes:
    """Return the bytes that :func:`encoded` wrote as *text*.

    Raises:
        ChannelError: *text* is not such a text, or an empty one.
    """
    if isinstance(text, str) and text:
        try:
            return base64.b64decode(text, validate=True)
        except (binascii.Error, ValueError):
            pass
    raise ChannelError("a field of the handshake is not base64 text")


def _field(fields: dict[str, Any], name: str) -> bytes:
    """Return the bytes of the field *name* of the handshake message *fields*.

    Raises:
        ChannelError: The message has no such field, or it is not base64 text.
    """
    try:
        return decoded(fields.get(name))
    except ChannelError:
        raise ChannelError(f"the handshake has no usable {name!r}") from None


def _joined(*parts: bytes) -> bytes:
    """Return *parts* as one byte string that only these parts, in this order, give.

    Each part follows its length (four bytes, big-endian).
    """
    return b"".join(len(part).to_bytes(4, "big") + part for part in parts)


@dataclass(frozen=True)
class Hello:
    """What a machine opens a link with.

    Attributes:
        name: What the machine calls itself (its host name): the name the
            daemon registers it under when it enrols.
        key: Its public signing key, which is who it is.
        kem: The public key of a pair made for this connection alone;
            the daemon seals the secret to it.
        nonce: 32 random bytes.
        enrol: Whether it asks to be enrolled with the remote password,
            instead of being known already.
    """

    name: str
    key: bytes
    kem: bytes
    nonce: bytes
    enrol: bool = False

    def fields(self) -> dict[str, Any]:
        """Return the hello as the ``machine`` object of an ``auth`` frame."""
        fields: dict[str, Any] = {
            "v": VERSION, "name": self.name, "key": encoded(self.key),
            "kem": encoded(self.kem), "nonce": encoded(self.nonce),
        }
        if self.enrol:
            fields["enrol"] = True
        return fields

    @classmethod
    def parse(cls, fields: object) -> Hello:
        """Return the hello that the ``machine`` object *fields* of an ``auth`` frame holds.

        Raises:
            ChannelError: *fields* is of another version, or lacks a
                field, or holds one of the wrong kind.
        """
        if not isinstance(fields, dict) or type(fields.get("v")) is not int:
            raise ChannelError("the handshake names no version")
        if fields["v"] != VERSION:
            raise ChannelError(f"version {fields['v']} of the handshake is not known here")
        name, enrol = fields.get("name"), fields.get("enrol", False)
        if not isinstance(name, str) or not isinstance(enrol, bool):
            raise ChannelError("the handshake has no usable 'name' or 'enrol'")
        return cls(
            name, _field(fields, "key"), _field(fields, "kem"), _field(fields, "nonce"), enrol,
        )


def new_hello(name: str, key: bytes, enrol: bool = False) -> tuple[Hello, pqc.SealKey]:
    """Return a hello of the machine *name* with the public signing key *key*.

    Args:
        name: What the machine calls itself.
        key: Its public signing key.
        enrol: Whether the hello asks for enrolment.

    Returns:
        The hello, and the key pair made for it: :func:`accept` opens the
        daemon's secret with it.
    """
    kem = pqc.new_seal_key()
    return Hello(name, key, kem.public, secrets.token_bytes(_RANDOM_BYTES), enrol), kem


def _transcript(hello: Hello, key: bytes, nonce: bytes, sealed: bytes) -> bytes:
    """Return everything the hello and the answer said, as the bytes both ends sign and bind to.

    Args:
        hello: The dialling machine's hello.
        key: The daemon's public signing key.
        nonce: The daemon's random bytes.
        sealed: The secret as the daemon sealed it.
    """
    return _joined(
        _LABEL, hello.name.encode("utf-8", "surrogatepass"), hello.key, hello.kem, hello.nonce,
        b"\x01" if hello.enrol else b"\x00", key, nonce, sealed,
    )


@dataclass(frozen=True)
class Session:
    """What both ends of a link hold once the hello is answered.

    Attributes:
        secret: The 32 bytes the daemon made and sealed to the hello's key.
        transcript: What the hello and the answer said (:func:`_transcript`).
        signature: The daemon's signature over the transcript.
    """

    secret: bytes
    transcript: bytes
    signature: bytes

    def _context(self, purpose: bytes) -> bytes:
        """Return the context of something derived from this session for *purpose*."""
        return _LABEL + purpose + b"|" + pqc.digest(self.transcript).encode("ascii")

    def channel(self, client: bool) -> Channel:
        """Return this session's channel for one of its two ends.

        Args:
            client: Whether the end is the dialling machine.
        """
        to_server = pqc.derive_key(self.secret, self._context(b"to-" + _SERVER))
        to_client = pqc.derive_key(self.secret, self._context(b"to-" + _CLIENT))
        if client:
            return Channel(to_server, to_client, client=True)
        return Channel(to_client, to_server, client=False)

    def _finished_bytes(self) -> bytes:
        """Return what the dialling machine signs: the transcript and the daemon's signature."""
        return _joined(self.transcript, self.signature)

    def finished(self, key: bytes, signature: object) -> bool:
        """Whether *signature* is the one the dialling machine with the public key *key* owes.

        Args:
            key: The public signing key of the hello.
            signature: The ``signature`` of its :func:`finish` message.
        """
        try:
            signed = decoded(signature)
        except ChannelError:
            return False
        return pqc.verify(key, self._finished_bytes(), signed, _LABEL + _CLIENT)

    def proof(self, password: str, client: bool) -> str:
        """Return what one end shows to prove that it knows *password* in this session.

        Derived from the session's secret and the password, for this
        session and this end only: the proof of one end is not the
        other's, and none is of use in another session.

        Args:
            password: The daemon's remote password (may be empty).
            client: Whether the end is the dialling machine.
        """
        known = _joined(self.secret, password.encode("utf-8", "surrogatepass"))
        role = _CLIENT if client else _SERVER
        return encoded(pqc.derive_key(known, self._context(b"proof-of-" + role)))

    def proves(self, password: str, client: bool, proof: object) -> bool:
        """Whether *proof* is :meth:`proof` of *password* for that end, compared in constant time.

        Args:
            password: The password the checking end knows.
            client: Whether the proof is the dialling machine's.
            proof: What the other end showed.
        """
        return isinstance(proof, str) and pqc.tokens_equal(proof, self.proof(password, client))


def answer(hello: Hello, key: pqc.SignKey) -> tuple[dict[str, Any], Session]:
    """Answer *hello* as the daemon whose signing key is *key*.

    Returns:
        The answer to send in the clear, and the session it starts.

    Raises:
        ChannelError: The hello's ``kem`` is not a key a secret can be sealed to.
    """
    secret, nonce = secrets.token_bytes(_RANDOM_BYTES), secrets.token_bytes(_RANDOM_BYTES)
    try:
        sealed = pqc.seal(hello.kem, secret, _LABEL + b"secret")
    except ValueError as error:
        raise ChannelError("the handshake has no usable 'kem'") from error
    transcript = _transcript(hello, key.public, nonce, sealed)
    signature = pqc.sign(key, transcript, _LABEL + _SERVER)
    fields = {
        "type": ANSWER_TYPE, "v": VERSION, "key": encoded(key.public), "nonce": encoded(nonce),
        "sealed": encoded(sealed), "signature": encoded(signature),
    }
    return fields, Session(secret, transcript, signature)


def accept(
    hello: Hello, kem: pqc.SealKey, fields: dict[str, Any], key: bytes | None,
) -> tuple[Session, bytes]:
    """Take the daemon's answer *fields* to *hello*, as the dialling machine.

    Args:
        hello: The hello that was sent.
        kem: The key pair :func:`new_hello` made for it.
        fields: The frame the daemon answered with.
        key: The public signing key registered for the daemon; ``None``
            while enrolling, when the key it presents is taken for now.

    Returns:
        The session, and the daemon's public signing key.

    Raises:
        ChannelError: *fields* is no answer of this version, comes from
            another key than *key*, is not signed by its key, or its
            secret does not open.
    """
    if fields.get("type") != ANSWER_TYPE or type(fields.get("v")) is not int:
        raise ChannelError("the daemon did not answer the handshake")
    if fields["v"] != VERSION:
        raise ChannelError(f"the daemon answered with version {fields['v']} of the handshake")
    presented, nonce = _field(fields, "key"), _field(fields, "nonce")
    sealed, signature = _field(fields, "sealed"), _field(fields, "signature")
    if key is not None and presented != key:
        raise ChannelError("the daemon that answered is not the machine that was registered")
    transcript = _transcript(hello, presented, nonce, sealed)
    if not pqc.verify(presented, transcript, signature, _LABEL + _SERVER):
        raise ChannelError("the daemon's signature does not verify")
    try:
        secret = pqc.unseal(kem, sealed, _LABEL + b"secret")
    except pqc.Tampered as error:
        raise ChannelError("the daemon's secret does not open") from error
    return Session(secret, transcript, signature), presented


def finish(
    session: Session, key: pqc.SignKey, password: str | None = None,
    role: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the dialling machine's first sealed message.

    Args:
        session: The session :func:`accept` returned.
        key: The machine's signing key, whose public half its hello named.
        password: The daemon's remote password while enrolling (the
            message then carries the machine's proof of it), else ``None``.
        role: What the connection is for, as the fields a daemon reads
            of an ``auth`` frame (``link``, ``parts``, ``userBrowser``:
            :class:`kiss.server.sorcar.Auth`).  They travel in this
            message, sealed, and nowhere else: in the ``auth`` frame
            whoever ends the TLS of the URL could take ``link`` off a
            request link, and the daemon would serve what the link
            forwards for a guest as its own owner's.

    Returns:
        The message's fields; ``zstd`` says whether this end opens
        Zstandard (:data:`ZSTD`).
    """
    signature = pqc.sign(key, session._finished_bytes(), _LABEL + _CLIENT)
    fields: dict[str, Any] = {
        **(role or {}), "type": FINISH_TYPE, "signature": encoded(signature), "zstd": ZSTD,
    }
    if password is not None:
        fields["proof"] = session.proof(password, client=True)
    return fields


def _inflated(data: bytes, limit: int) -> bytes:
    """Return the first ``limit + 1`` bytes at most of what the deflate stream *data* holds.

    One byte more than *limit* says that the stream holds too much;
    nothing beyond it is inflated, whatever *data* claims to hold.

    Raises:
        zlib.error: *data* is no deflate stream, or one cut short.
    """
    inflater = zlib.decompressobj()
    body = inflater.decompress(data, limit + 1)
    if len(body) <= limit and not inflater.eof:
        raise zlib.error("incomplete or truncated stream")
    return body


def _unzstd(data: bytes, limit: int) -> bytes:
    """Return the first ``limit + 1`` bytes at most of what the Zstandard frame *data* holds.

    As :func:`_inflated`: one byte more than *limit* says that the
    frame holds too much, and nothing beyond it is decompressed.

    Raises:
        ValueError: *data* is no Zstandard frame, or one cut short, or
            one of a wider window than :data:`_ZSTD_WINDOW_LOG`, or
            this Python opens none.
    """
    if zstd is None:
        raise ValueError("this Python opens no Zstandard")
    opener = zstd.ZstdDecompressor(
        options={zstd.DecompressionParameter.window_log_max: _ZSTD_WINDOW_LOG},
    )
    try:
        body = opener.decompress(data, limit + 1)
    except zstd.ZstdError as error:
        raise ValueError(str(error)) from error
    if len(body) <= limit and not opener.eof:
        raise ValueError("incomplete or truncated frame")
    return body


def opens_zstd(fields: object) -> bool:
    """Whether this end may seal with Zstandard for the end whose first sealed message is *fields*.

    Args:
        fields: The dialling machine's finish as the daemon read it, or
            the daemon's ``auth_ok`` as the dialling machine did.

    Returns:
        ``True`` when that message says ``"zstd": true`` and this end
        makes Zstandard (:data:`ZSTD`); the value for
        :attr:`Channel.zstd`.
    """
    return ZSTD and isinstance(fields, dict) and fields.get("zstd") is True


class Channel:
    """One end of a sealed link: seals what it sends and opens what it receives, in order.

    A sealed message is the WebSocket message behind one byte that says
    whether it is text (:data:`_TEXT`) and whether it was compressed
    (:data:`_DEFLATED` or :data:`_ZSTD`: a text of :data:`_DEFLATE_FROM`
    bytes or more that compressing made shorter; the link asks for no
    compression of the WebSocket itself, which would see sealed bytes
    only).

    The first message this end cannot seal or open ends the channel: it
    refuses every message after it, in both directions.

    Not safe for two threads sealing at once, or two opening at once;
    the connection that owns it sends one message at a time and has one
    reader.

    Attributes:
        limit: The most bytes a message this end opens may hold; a
            larger one ends the channel: one that is longer as it
            arrives is not decrypted, and of a deflated one no more
            than one byte past the limit is ever inflated.
            :data:`HANDSHAKE_MAX_BYTES` at first: the other end has
            proved nothing yet.  The connection's owner sets
            :data:`MESSAGE_MAX_BYTES` once the handshake admitted the
            other end.
        zstd: Whether this end compresses with Zstandard instead of
            deflate.  ``False`` at first; the connection's owner sets
            it to :func:`opens_zstd` of the other end's first sealed
            message.  What this end opens does not depend on it.
    """

    def __init__(self, send_key: bytes, receive_key: bytes, client: bool) -> None:
        """Make one end of a channel.

        Args:
            send_key: The key this end seals with.
            receive_key: The key it opens with.
            client: Whether this end is the dialling machine.
        """
        self.limit = HANDSHAKE_MAX_BYTES
        self.zstd = False
        # Keyed once: a cipher keyed for every message was a third of
        # what a short one cost to seal or open.
        self._sealer = pqc.Cipher(send_key)
        self._opener = pqc.Cipher(receive_key)
        to_server, to_client = _LABEL + b"to-" + _SERVER + b"|", _LABEL + b"to-" + _CLIENT + b"|"
        self._send_context = to_server if client else to_client
        self._receive_context = to_client if client else to_server
        self._sent = 0
        self._received = 0
        self._ended = ""  # why the channel takes no more messages

    def _end(self, why: str) -> ChannelError:
        """End the channel because of *why*, unless it has ended; return the error to raise."""
        self._ended = self._ended or why
        return ChannelError(self._ended)

    def seal(self, message: Data) -> bytes:
        """Return *message* sealed as the next message of this end.

        Args:
            message: A text or a binary WebSocket message.

        Raises:
            ChannelError: The channel has ended, or this end sealed
                :data:`MESSAGE_LIMIT` messages (which ends it).
            TypeError: *message* is neither text nor bytes.
        """
        if isinstance(message, str):
            kind, body = _TEXT, message.encode("utf-8")
        elif isinstance(message, (bytes, bytearray, memoryview)):
            kind, body = 0, bytes(message)
        else:
            raise TypeError("a sealed link sends text or bytes")
        if self._ended or self._sent >= MESSAGE_LIMIT:
            raise self._end("the link sealed as many messages as one key may")
        if kind == _TEXT and len(body) >= _DEFLATE_FROM:
            if self.zstd:
                how, packed = _ZSTD, zstd.compress(body, _ZSTD_LEVEL)  # pyright: ignore[reportOptionalMemberAccess]
            else:
                how, packed = _DEFLATED, zlib.compress(body)
            if len(packed) < len(body):
                kind, body = kind | how, packed
        context = self._send_context + self._sent.to_bytes(8, "big")
        sealed = self._sealer.encrypt(bytes((kind,)) + body, context)
        self._sent += 1
        return sealed

    def open(self, sealed: Data) -> Data:
        """Return the message that the other end sealed as its next one.

        Args:
            sealed: A WebSocket message as it arrived.

        Returns:
            The text or the bytes the other end gave its :meth:`seal`.

        Raises:
            ChannelError: The channel has ended; or *sealed* came in the
                clear, or is not the next message of the other end as
                that end sealed it (altered, repeated, out of order, or
                after one that was dropped), or holds more than
                :attr:`limit` bytes, or does not hold what its first
                byte says.  Each of them ends the channel.
        """
        if self._ended:
            raise ChannelError(self._ended)
        if isinstance(sealed, str):
            raise self._end("a message came in the clear")
        if len(sealed) > self.limit + SEALED_EXTRA_BYTES:
            raise self._end(f"a message holds more than the {self.limit} bytes this end takes")
        context = self._receive_context + self._received.to_bytes(8, "big")
        try:
            plain = self._opener.decrypt(bytes(sealed), context)
        except pqc.Tampered as error:
            raise self._end("a message is not the next one the other end sealed") from error
        self._received += 1
        try:
            kind, body = plain[0], plain[1:]
            if kind & _DEFLATED:
                body = _inflated(body, self.limit)
            elif kind & _ZSTD:
                body = _unzstd(body, self.limit)
            if len(body) <= self.limit:
                return body.decode("utf-8") if kind & _TEXT else body
        except (IndexError, zlib.error, ValueError) as error:
            raise self._end("a message does not hold what its first byte says") from error
        raise self._end(f"a message holds more than the {self.limit} bytes this end takes")


def violated(error: ChannelError) -> ConnectionClosedError:
    """Return what a connection raises for a message its channel refused.

    The connection's owner has ended it by then; its readers and writers
    see a connection that closed without a closing handshake, as they
    do when the other end vanishes.
    """
    logger.warning("A machine link was ended: %s", error)
    closed = ConnectionClosedError(None, None)
    closed.__cause__ = error
    return closed


def as_asked(message: Data, decode: bool | None) -> Data:
    """Return the opened *message* as the ``decode`` of a ``recv`` asked for it.

    Args:
        message: What a channel opened.
        decode: ``True`` for text, ``False`` for bytes, ``None`` for the message as it is.
    """
    if decode is None or isinstance(message, str) == decode:
        return message
    return message.encode("utf-8") if isinstance(message, str) else message.decode("utf-8")


class SealedClientConnection(ClientConnection):
    """The dialling end of a machine link: a WebSocket that seals once it has a channel.

    Until :attr:`channel` is set it sends and receives as any client
    connection does (the hello and its answer).  From then on
    :meth:`send` seals and :meth:`recv` opens, and so does iterating
    over the connection.  A message the channel refuses, and a sealed
    message that did not go out whole, end the connection: the other
    end counts what it receives.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Make the connection as ``ClientConnection`` does; it has no channel yet."""
        super().__init__(*args, **kwargs)
        self.channel: Channel | None = None
        self._sealing = threading.Lock()

    def send(self, message: Any, text: bool | None = None) -> None:
        """Send *message*, sealed once the connection has a channel.

        Args:
            message: The text or the bytes to send.
            text: As for ``ClientConnection.send``; a sealed message is
                always sent as a binary one.

        Raises:
            ConnectionClosed: The connection is closed, or the channel
                could not seal the message (:func:`violated`).
        """
        if self.channel is None:
            super().send(message, text)
            return
        with self._sealing:
            try:
                sealed = self.channel.seal(message)
            except ChannelError as error:
                self.close_socket()
                raise violated(error) from error
            try:
                super().send(sealed)
            except BaseException:
                # The count of this end went up for a message the other
                # end may never get: nothing sealed after it would open.
                self.close_socket()
                raise

    @overload
    def recv(self, timeout: float | None, decode: Literal[True]) -> str: ...

    @overload
    def recv(self, timeout: float | None, decode: Literal[False]) -> bytes: ...

    @overload
    def recv(self, timeout: float | None = None, *, decode: Literal[True]) -> str: ...

    @overload
    def recv(self, timeout: float | None = None, *, decode: Literal[False]) -> bytes: ...

    @overload
    def recv(self, timeout: float | None = None, decode: bool | None = None) -> Data: ...

    def recv(self, timeout: float | None = None, decode: bool | None = None) -> Data:
        """Return the next message, opened once the connection has a channel.

        Args:
            timeout: Seconds to wait, as for ``ClientConnection.recv``.
            decode: As for ``ClientConnection.recv``: ``True`` for text,
                ``False`` for bytes, ``None`` for what the sender sent.

        Raises:
            ConnectionClosed: The connection is closed, or the message
                is not one the channel opens (:func:`violated`).
            TimeoutError: No message came within *timeout* seconds.
        """
        if self.channel is None:
            return super().recv(timeout, decode)
        try:
            message = self.channel.open(super().recv(timeout))
        except ChannelError as error:
            self.close_socket()
            raise violated(error) from error
        return as_asked(message, decode)
