# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the channel of a machine link: what each end refuses, and what it carries.

This process is machine A: its registry is the test session's
``KISS_HOME`` and it runs no daemon.  Machine B is a real ``kiss-web``
daemon in a process of its own (:mod:`kiss.tests.remote_daemon`), with
a home, a key and a remote password of its own.  What B holds is read
from the ``machines.json`` of its home.

The daemon's end of the handshake is given what no machine of the
product says, by a client of the test: a hello with a field missing or
of the wrong kind, a hang-up after the daemon's answer, a first sealed
message that is no signed finish.  The dialling end is given what no
daemon of the product answers, by a :class:`ScriptedDaemon`: a server
of the test on a real TLS socket that plays a hostile or an outdated
daemon.  The sealed connection is the one the product opens to a daemon
it added (``MachineLink.open_connection``).

Who a link admits, what a tunnel between the two machines can do to
it, and the enrolment itself are tested in
``test_machines_enrolment.py``.

A sealed message that opens and then does not hold what its first byte
says is one that only an end of the session can seal, and neither end
of the product does: both seal with ``Channel.seal``.  A test here
seals it with a key of its own, which it gave a ``Channel`` as the key
to open with: an admitted machine gone wrong.

What no test reaches, because nothing done end to end makes it happen:

* The limit of 2**32 messages that one key seals (``Channel.seal``): a
  test would have to send four thousand million messages.
* An end whose Python was built without Zstandard
  (``machine_channel.zstd`` is ``None``): this interpreter has it.
  Such an end says nothing about Zstandard and is sent deflate, which
  the tests of an older machine and of an older daemon cover from the
  other side.
* The daemon's ``_HeadAwareServerConnection.send`` with a channel that
  refuses to seal: that takes the limit above, or a frame the daemon
  broadcasts in the instant between the message that ended the channel
  and the end of the connection.
"""

from __future__ import annotations

import gc
import json
import os
import random
import secrets
import ssl
import sys
import threading
import time
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from compression import zstd
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect as ws_connect
from websockets.sync.connection import Connection
from websockets.sync.server import ServerConnection, serve
from websockets.typing import Data

from kiss.agents.sorcar import local_endpoint, machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.agents.sorcar.chrome_bridge import _release_server
from kiss.core import pqc
from kiss.server.web_server import _AUTH_FAIL_MAX
from kiss.tests import link_stand_in
from kiss.tests.local_ws import make_test_tls
from kiss.tests.remote_daemon import RemoteDaemon, forget_machines, held_by, start_remote_daemon

PASSWORD = "b-s3cret-passw0rd"
"""The remote password of every daemon here, and the one an add shows a scripted daemon."""

PING = {"type": "ping"}
"""A command the daemon answers with ``pong``, a frame it never sends unasked."""

UNSIGNED = "the handshake was not signed with the key it named"
"""Why a daemon refuses a machine whose first sealed message is not its signed finish."""

OLDER = "its kiss-web is older than machine links over a tunnel: update it"
"""What the user reads about a daemon that knows no handshake."""

ABSENT = object()
"""In a change to a message of the handshake: the field is left out."""

Answer = Callable[[machine_channel.Hello, pqc.SignKey], dict[str, Any]]
"""A scripted daemon's part: the frame it answers a hello with, given its own signing key."""

FIRST_BYTES = [
    byte for byte in range(0x20, 0xF5) if byte not in b'"\\' and not 0x80 <= byte <= 0xC1
]
"""Every byte that a character of a JSON string may start with in UTF-8, unescaped."""


def _changed(fields: dict[str, Any], change: dict[str, Any]) -> dict[str, Any]:
    """Return *fields* with the fields of *change* in place of its own; an ``ABSENT`` one goes."""
    return {name: value for name, value in {**fields, **change}.items() if value is not ABSENT}


@pytest.fixture(autouse=True)
def _empty_registry() -> Iterator[None]:
    """Every test starts and ends with nothing registered on this machine."""
    forget_machines()
    yield
    forget_machines()


@contextmanager
def _daemon(home: Path) -> Iterator[RemoteDaemon]:
    """Run a daemon in *home* with the remote password :data:`PASSWORD`."""
    daemon = start_remote_daemon(home, password=PASSWORD)
    try:
        yield daemon
    finally:
        daemon.stop()


@pytest.fixture(scope="module")
def remote(tmp_path_factory: pytest.TempPathFactory) -> Iterator[RemoteDaemon]:
    """Machine B: a daemon with a remote password, shared by the tests that leave it usable.

    None of them leaves it a failed sign-in; the test that does dials
    a daemon of its own (:func:`private`).
    """
    with _daemon(tmp_path_factory.mktemp("b-home")) as daemon:
        yield daemon


@pytest.fixture
def private(tmp_path: Path) -> Iterator[RemoteDaemon]:
    """A daemon like B that one test has to itself: its lockout is the test's to engage."""
    with _daemon(tmp_path / "private-home") as daemon:
        yield daemon


@contextmanager
def _dialled(daemon: RemoteDaemon) -> Iterator[Connection]:
    """Open a WebSocket to *daemon* on which nothing was said yet; close it behind the caller."""
    endpoint = local_endpoint.read_endpoint(daemon.home / local_endpoint.LOCAL_ENDPOINT_FILE)
    assert endpoint is not None
    ssl_context = local_endpoint.client_ssl_context(endpoint)
    with ws_connect(endpoint.url, ssl=ssl_context, proxy=None) as client:
        yield client


def _greet(client: Connection, machine: dict[str, Any]) -> dict[str, Any]:
    """Open a link on *client* with the hello *machine*; return what the daemon answers."""
    client.send(json.dumps({"type": "auth", "machine": machine}))
    answer: dict[str, Any] = json.loads(client.recv(timeout=10.0))
    return answer


@pytest.mark.parametrize(("change", "reason"), [
    ({"v": ABSENT}, "the handshake names no version"),
    ({"v": "1"}, "the handshake names no version"),
    ({"v": 2}, "version 2 of the handshake is not known here"),
    ({"name": 5}, "the handshake has no usable 'name' or 'enrol'"),
    ({"enrol": "yes"}, "the handshake has no usable 'name' or 'enrol'"),
    ({"key": ABSENT}, "the handshake has no usable 'key'"),
    ({"nonce": "%%%"}, "the handshake has no usable 'nonce'"),
    ({"kem": machine_channel.encoded(b"ten bytes!")}, "the handshake has no usable 'kem'"),
], ids=[
    "no version", "a version that is a text", "a later version", "a name that is a number",
    "an enrol that is a text", "no key", "a nonce that is no base64", "a kem of ten bytes",
])
def test_a_hello_the_daemon_cannot_use_is_refused_with_the_reason(
    change: dict[str, Any], reason: str, remote: RemoteDaemon,
) -> None:
    """A daemon tells a machine what is wrong with its hello, hangs up and registers nothing.

    The hello is right but for the one field of *change*.  It asks to
    be enrolled, which B, having a remote password, goes into: so the
    last one, whose ``kem`` is base64 of a key nothing can be sealed
    to, gets as far as the daemon's answer.
    """
    hello, _kem = machine_channel.new_hello("stranger", pqc.new_sign_key().public, enrol=True)
    held = held_by(remote)
    with _dialled(remote) as client:
        refusal = _greet(client, _changed(hello.fields(), change))
        with pytest.raises(ConnectionClosed):
            client.recv(timeout=10.0)
    assert refusal == {"type": "machine_refused", "reason": reason}
    assert held_by(remote) == held


def test_a_machine_that_hangs_up_after_the_answer_is_not_registered(remote: RemoteDaemon) -> None:
    """A hello that is answered and not followed up changes nothing: the next link is served."""
    stranger = pqc.new_sign_key()
    hello, _kem = machine_channel.new_hello("stranger", stranger.public, enrol=True)
    with _dialled(remote) as client:
        assert _greet(client, hello.fields())["type"] == "machine_hello"

    box = mach.add_and_introduce("box", remote.url, PASSWORD).machine
    assert mach.link_for(box).request(PING, "pong")["type"] == "pong"
    keys = [entry["key"] for entry in held_by(remote)]
    assert machine_channel.encoded(stranger.public) not in keys


@pytest.mark.parametrize("change", [{"signature": "%%%"}, {"type": "auth"}], ids=[
    "a signature that is no base64", "another type",
])
def test_a_first_sealed_message_that_is_no_signed_finish_is_refused_and_counted(
    change: dict[str, Any], private: RemoteDaemon,
) -> None:
    """A daemon admits nothing before the finish: one it cannot verify is a failed sign-in.

    The machine's finish is the one that would enrol it (it proves the
    password), but for the one field of *change*.  The daemon refuses
    it inside the sealed channel and hangs up.  It counts each as it
    counts a wrong password: after ``_AUTH_FAIL_MAX`` of them it
    answers no hello from the machine's address for a while.
    """
    key = pqc.new_sign_key()
    for _ in range(_AUTH_FAIL_MAX):
        hello, kem = machine_channel.new_hello("stranger", key.public, enrol=True)
        with _dialled(private) as client:
            session, _ = machine_channel.accept(hello, kem, _greet(client, hello.fields()), None)
            channel = session.channel(client=True)
            finish = machine_channel.finish(session, key, PASSWORD)
            client.send(channel.seal(json.dumps(_changed(finish, change))))
            refusal = json.loads(channel.open(client.recv(timeout=10.0)))
            with pytest.raises(ConnectionClosed):
                client.recv(timeout=10.0)
        assert refusal == {"type": "machine_refused", "reason": UNSIGNED}

    hello, _kem = machine_channel.new_hello("stranger", key.public, enrol=True)
    with _dialled(private) as client:
        assert _greet(client, hello.fields())["type"] == "auth_locked"
    assert held_by(private) == []


@pytest.mark.parametrize("text", [True, False], ids=["deflated", "as it is"])
def test_a_finish_larger_than_a_handshake_needs_is_not_opened(
    text: bool, remote: RemoteDaemon,
) -> None:
    """A daemon opens no more than a handshake needs of a machine that has proved nothing.

    The finish is the one that would enrol the machine, with padding
    that takes it past ``HANDSHAKE_MAX_BYTES``: as a text, which
    travels deflated to a few hundred bytes, or as bytes, which are
    sealed as they are.  The daemon ends the connection without an
    answer and registers nobody; it is not a failed sign-in.
    """
    key = pqc.new_sign_key()
    hello, kem = machine_channel.new_hello("stranger", key.public, enrol=True)
    with _dialled(remote) as client:
        session, _ = machine_channel.accept(hello, kem, _greet(client, hello.fields()), None)
        finish = machine_channel.finish(session, key, PASSWORD)
        padded = json.dumps({**finish, "padding": "a" * machine_channel.HANDSHAKE_MAX_BYTES})
        client.send(session.channel(client=True).seal(padded if text else padded.encode()))
        with pytest.raises(ConnectionClosed):
            client.recv(timeout=10.0)
    assert machine_channel.encoded(key.public) not in [entry["key"] for entry in held_by(remote)]


def _pong(command: dict[str, Any]) -> list[dict[str, Any]]:
    """Answer a ``ping`` of a link, and nothing else: the script of a stand-in daemon."""
    return [{"type": "pong"}] if command.get("type") == "ping" else []


def test_a_link_opens_no_answer_larger_than_a_handshake_needs(tmp_path: Path) -> None:
    """Until a daemon admitted it, a link inflates no more than a handshake needs of its answer.

    A stand-in daemon with the registered key answers the finish with
    an ``auth_ok`` padded past ``HANDSHAKE_MAX_BYTES``.  The link
    gives up on the handshake.
    """
    padded = {**link_stand_in.AUTH_OK, "padding": "a" * machine_channel.HANDSHAKE_MAX_BYTES}
    server, machine, ca_file = link_stand_in.stand_in(tmp_path, _pong, auth_ok=padded)
    link = mach.MachineLink(machine, cert_file=ca_file)
    try:
        with pytest.raises(mach.MachineError, match="did not complete the handshake"):
            link.request(PING, "pong")
    finally:
        link.close()
        server.shutdown()


def _open_descriptors() -> int:
    """Count the descriptors the process has open, the kernel's own files left out.

    A thread that an earlier test of the process left reads those now
    and then: the sampler of the machine's load (``machine_load``) has
    ``/proc/stat`` or ``/proc/diskstats`` open for a moment every few
    seconds.  A descriptor closed since it was listed (the listing's
    own) is not counted either.
    """
    count = 0
    for entry in Path("/proc/self/fd").iterdir():
        try:
            count += not os.readlink(entry).startswith(("/proc/", "/sys/"))
        except OSError:
            pass
    return count


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="counts descriptors in /proc")
def test_a_stand_in_that_is_shut_down_leaves_no_descriptor_open(tmp_path: Path) -> None:
    """Shutting a stand-in down also closes the wake-up pipe its websockets server opened.

    The first stand-in opens what the process keeps for good (its first
    certificate, the key library), so the count starts after it.  The
    selector of ``serve_forever`` sits in a reference cycle until the
    collector frees it, so each count follows a collection.
    """
    before = 0
    server: Any = None  # the last stand-in tells below which websockets this is
    for n in range(4):
        server, _machine, _ca = link_stand_in.stand_in(tmp_path / str(n), _pong)
        serving = [t for t in threading.enumerate() if t.name == "stand-in-daemon"]
        server.shutdown()
        for thread in serving:
            thread.join(10)
            assert not thread.is_alive(), "the stand-in did not stop serving"
        gc.collect()
        before = before or _open_descriptors()
    assert _open_descriptors() == before
    if not isinstance(getattr(server, "shutdown_watcher", None), int):
        return  # the scenario needs websockets 15's pipe; a socket pair is the library's
    # A shutdown landing while the loop registers its socket with the selector:
    # the registration fails on the closed socket, and the pipe is closed all the same.
    server = serve(_never_called, "127.0.0.1", 0)
    sys.setprofile(partial(_shut_down_at_register, server))
    try:
        link_stand_in._serve_until_shutdown(server)
    finally:
        sys.setprofile(None)
    assert server.socket.fileno() == -1, "the shutdown did not land at the registration"
    gc.collect()
    assert _open_descriptors() == before


def _never_called(ws: ServerConnection) -> None:
    """Serve a connection of a server no client reaches."""
    raise AssertionError("a server shut down before it served was reached")


def _shut_down_at_register(server: Any, frame: Any, event: str, arg: Any) -> None:
    """Profile hook: shut *server* down as its loop calls the selector's ``register``."""
    if event == "c_call" and getattr(arg, "__name__", "") == "register" and (
        type(getattr(arg, "__self__", None)).__name__ == "epoll"
    ) and server.socket.fileno() != -1:
        server.shutdown()


def test_an_end_does_not_decrypt_a_message_longer_than_it_takes() -> None:
    """A message too long as it arrives is refused for its length, whatever it holds.

    An end opens a handshake message of ``HANDSHAKE_MAX_BYTES``
    bytes, the longest there is.  Noise one byte longer than that
    message is once sealed is refused as too long: an end that
    decrypted it first would say that it is not the other end's next
    message.
    """
    hello, kem = machine_channel.new_hello("stranger", pqc.new_sign_key().public)
    clear, theirs = machine_channel.answer(hello, pqc.new_sign_key())
    ours, _presented = machine_channel.accept(hello, kem, clear, None)
    channel = ours.channel(client=True)
    longest = secrets.token_bytes(machine_channel.HANDSHAKE_MAX_BYTES)
    assert channel.open(theirs.channel(client=False).seal(longest)) == longest

    noise = secrets.token_bytes(len(longest) + machine_channel.SEALED_EXTRA_BYTES + 1)
    with pytest.raises(machine_channel.ChannelError, match="holds more than the 65536 bytes"):
        channel.open(noise)


def test_an_end_decompresses_no_more_of_a_zstandard_message_than_it_takes() -> None:
    """A text Zstandard made short is opened up to the end's limit and not a byte beyond.

    The sealing end was told that the other opens Zstandard.  A text
    of ``HANDSHAKE_MAX_BYTES`` letters, the most the opening end
    takes, arrives whole; one letter more ends the channel, though
    the sealed message is a few dozen bytes long.
    """
    hello, kem = machine_channel.new_hello("stranger", pqc.new_sign_key().public)
    clear, theirs = machine_channel.answer(hello, pqc.new_sign_key())
    ours, _presented = machine_channel.accept(hello, kem, clear, None)
    channel, sender = ours.channel(client=True), theirs.channel(client=False)
    sender.zstd = True
    longest = "a" * machine_channel.HANDSHAKE_MAX_BYTES
    sealed = sender.seal(longest)
    assert len(sealed) < 200
    assert channel.open(sealed) == longest

    with pytest.raises(machine_channel.ChannelError, match="holds more than the 65536 bytes"):
        channel.open(sender.seal(longest + "a"))


def test_an_admitted_end_opens_a_zstandard_message_of_the_widest_window_the_other_makes() -> None:
    """A text longer than the widest Zstandard window an end opens arrives whole.

    Five megabytes that do not shrink much: the sealing end's frame
    asks for the widest window its level makes, 2 MiB, which is the
    widest the opening end grants.
    """
    hello, kem = machine_channel.new_hello("stranger", pqc.new_sign_key().public)
    clear, theirs = machine_channel.answer(hello, pqc.new_sign_key())
    ours, _presented = machine_channel.accept(hello, kem, clear, None)
    channel, sender = ours.channel(client=True), theirs.channel(client=False)
    sender.zstd = True
    channel.limit = machine_channel.MESSAGE_MAX_BYTES
    text = random.Random(5).randbytes(2_500_000).hex()
    sealed = sender.seal(text)
    assert len(text) * 2 // 5 < len(sealed) < len(text) * 3 // 5
    assert channel.open(sealed) == text


FIRST_TO_CLIENT = b"kiss-machine-link|v1|to-client|" + bytes(8)
"""What the first message a daemon seals for the machine that dialled it is bound to."""


def _wide_frame() -> bytes:
    """Return a Zstandard frame of four megabytes in one window: twice the widest an end opens."""
    return zstd.compress(bytes(4 << 20), options={zstd.CompressionParameter.window_log: 23})


@pytest.mark.parametrize(
    "plain",
    [
        pytest.param(b"", id="no first byte"),
        pytest.param(b"\x03not deflate", id="no deflate stream"),
        pytest.param(b"\x03" + zlib.compress(b"a" * 5000)[:-4], id="a deflate stream cut short"),
        pytest.param(b"\x05not Zstandard", id="no Zstandard frame"),
        pytest.param(b"\x05" + zstd.compress(b"a" * 5000)[:-4], id="a Zstandard frame cut short"),
        pytest.param(b"\x05" + _wide_frame(), id="a Zstandard frame of too wide a window"),
        pytest.param(b"\x01\xff\xfe", id="no UTF-8"),
    ],
)
def test_a_message_that_does_not_hold_what_its_first_byte_says_ends_the_channel(
    plain: bytes,
) -> None:
    """An end that holds the session's key and seals what ``seal`` never does is cut off.

    *plain* is sealed as the daemon's first message, with the key the
    dialling end opens with.  It opens, so the end counts it; what it
    holds is not what its first byte says (text ``1``, deflated ``2``,
    Zstandard ``4``), and from then on the end neither opens nor seals.
    """
    their_key = secrets.token_bytes(32)
    channel = machine_channel.Channel(secrets.token_bytes(32), their_key, client=True)
    why = "does not hold what its first byte says"
    with pytest.raises(machine_channel.ChannelError, match=why):
        channel.open(pqc.encrypt(their_key, plain, FIRST_TO_CLIENT))
    second = pqc.encrypt(their_key, b"\x01next", FIRST_TO_CLIENT[:-1] + b"\x01")
    with pytest.raises(machine_channel.ChannelError, match=why):
        channel.open(second)
    with pytest.raises(machine_channel.ChannelError, match=why):
        channel.seal("an answer")


@dataclass
class Visit:
    """One connection a machine made to a :class:`ScriptedDaemon`.

    Attributes:
        said: Every message the machine sent, its ``auth`` frame first.
        over: Set once the connection has ended: :attr:`said` is complete.
    """

    said: list[Data] = field(default_factory=list)
    over: threading.Event = field(default_factory=threading.Event)


class ScriptedDaemon:
    """A daemon of the test on a real ``wss://`` socket: it answers a hello as a test says.

    It reads the ``auth`` frame of whichever machine dials it, sends
    the one frame its :data:`Answer` gives for the frame's hello, and
    keeps what the machine says from then on.

    Attributes:
        key: Its signing key, which is who a machine takes it for.
        machine: The entry a registry holds of it: its URL and its key.
        ca_file: The file of the CA of its certificate, to pin for it.
        visits: The connections so far, oldest first.
    """

    def __init__(self, tmp: Path, answer: Answer) -> None:
        """Serve a daemon that answers every hello with *answer*; *tmp* is for its certificate."""
        self._answer = answer
        self.key = pqc.new_sign_key()
        self.visits: list[Visit] = []
        certfile, keyfile, self.ca_file = make_test_tls(tmp)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile, keyfile)
        ctx.num_tickets = 0  # as link_stand_in: a late ticket loses the sync client's upgrade
        self._server = serve(self._serve, "127.0.0.1", 0, ssl=ctx)
        self._serving = threading.Thread(
            target=self._server.serve_forever, name="scripted", daemon=True,
        )
        self._serving.start()
        url = f"https://127.0.0.1:{self._server.socket.getsockname()[1]}"
        self.machine = mach.Machine("box", url, key=machine_channel.encoded(self.key.public))

    def _serve(self, ws: ServerConnection) -> None:
        """Answer the hello of the connection *ws*, then listen until the machine hangs up."""
        visit = Visit()
        self.visits.append(visit)
        try:
            visit.said.append(ws.recv())
            hello = machine_channel.Hello.parse(json.loads(visit.said[0])["machine"])
            ws.send(json.dumps(self._answer(hello, self.key)))
            for message in ws:
                visit.said.append(message)
        except ConnectionClosed:
            pass
        finally:
            visit.over.set()

    def told_after_its_answer(self) -> list[Data]:
        """Return what the one machine that dialled sent after the answer, once it has hung up."""
        (visit,) = self.visits
        assert visit.over.wait(30.0), "the machine is still connected"
        return visit.said[1:]

    def close(self) -> None:
        """Stop taking connections: shut the server down, join it and close its wake-up pipe."""
        _release_server(self._server, self._serving)


@contextmanager
def _scripted(tmp: Path, answer: Answer) -> Iterator[ScriptedDaemon]:
    """Serve a :class:`ScriptedDaemon` that answers with *answer* while the body runs."""
    daemon = ScriptedDaemon(tmp, answer)
    try:
        yield daemon
    finally:
        daemon.close()


def _answer_but(
    change: dict[str, Any], hello: machine_channel.Hello, key: pqc.SignKey,
) -> dict[str, Any]:
    """Answer *hello* as the daemon with *key* does, but for the fields of *change*."""
    answer, _session = machine_channel.answer(hello, key)
    return _changed(answer, change)


def _answer_sealed_to_another_key(
    hello: machine_channel.Hello, key: pqc.SignKey,
) -> dict[str, Any]:
    """Answer *hello* under *key* with a secret sealed to a key the hello did not name.

    The signature is over what is sent, so the machine finds nothing
    wrong before it tries to open the secret.  ``machine_channel.answer``
    cannot be made to give this answer: for a hello with another
    ``kem`` it signs another transcript, and the signature is what
    fails.  So the answer is put together here from the private parts
    of the module, as a hostile daemon that has read the source would.
    """
    answer, _session = machine_channel.answer(hello, key)
    label = machine_channel._LABEL
    sealed = pqc.seal(pqc.new_seal_key().public, secrets.token_bytes(32), label + b"secret")
    transcript = machine_channel._transcript(
        hello, key.public, machine_channel.decoded(answer["nonce"]), sealed,
    )
    signature = pqc.sign(key, transcript, label + machine_channel._SERVER)
    return {
        **answer, "sealed": machine_channel.encoded(sealed),
        "signature": machine_channel.encoded(signature),
    }


def _answer_of_an_older_daemon(
    frame: dict[str, Any], _hello: machine_channel.Hello, _key: pqc.SignKey,
) -> dict[str, Any]:
    """Answer any hello with *frame*, as a daemon from before the handshake, which reads none.

    Such a daemon takes the ``auth`` frame of a link for one that shows
    no password: it answers ``auth_required``, or ``auth_ok`` when it
    has no password itself and the frame comes from its own machine.
    """
    return frame


unusable_answers = pytest.mark.parametrize(("answer", "reason"), [
    (partial(_answer_but, {"v": ABSENT}), "the daemon did not answer the handshake"),
    (partial(_answer_but, {"v": "1"}), "the daemon did not answer the handshake"),
    (partial(_answer_but, {"v": 2}), "the daemon answered with version 2 of the handshake"),
    (_answer_sealed_to_another_key, "the daemon's secret does not open"),
    (partial(
        _answer_of_an_older_daemon, {"type": "auth_ok", "local": False, "echoesGeneration": True},
    ), OLDER),
    (partial(_answer_of_an_older_daemon, {"type": "auth_required"}), OLDER),
], ids=[
    "no version", "a version that is a text", "a later version", "a secret for another key",
    "auth_ok of an older daemon", "auth_required of an older daemon",
])
"""The answers to a hello that no machine goes on after, and what each makes it tell its user."""


@unusable_answers
def test_a_link_gives_up_on_an_answer_it_cannot_use(
    answer: Answer, reason: str, tmp_path: Path,
) -> None:
    """A registered machine's link fails with the reason, and says nothing after its hello.

    The reason is the error of the request, which the user reads: of a
    daemon from before the handshake it says that it is to be updated.
    """
    with _scripted(tmp_path, answer) as daemon:
        link = mach.MachineLink(daemon.machine, cert_file=daemon.ca_file)
        try:
            with pytest.raises(mach.MachineError) as failed:
                link.request(PING, "pong")
        finally:
            link.close()
        assert daemon.told_after_its_answer() == []
    assert str(failed.value) == (
        f"box ({daemon.machine.url}) did not complete the handshake: {reason}"
    )


def _answer_longer_than_a_handshake_needs(
    hello: machine_channel.Hello, key: pqc.SignKey,
) -> dict[str, Any]:
    """Answer *hello* as the daemon with *key* does, in a frame longer than a handshake needs."""
    return _answer_but({"padding": "a" * machine_channel.HANDSHAKE_MAX_BYTES}, hello, key)


def test_a_link_reads_no_answer_to_its_hello_longer_than_a_handshake_needs(tmp_path: Path) -> None:
    """A link hangs up on an answer to its hello that is longer than a handshake needs.

    The answer is the right one to the hello, padded past 64 KiB.  A
    link that read it whole would find nothing wrong with it and send
    its finish; whoever answers has proved nothing by then.  A frame
    of the daemon that admitted the link may be longer
    (``test_an_admitted_link_reads_a_frame_longer_than_a_handshake_needs``).
    """
    with _scripted(tmp_path, _answer_longer_than_a_handshake_needs) as daemon:
        link = mach.MachineLink(daemon.machine, cert_file=daemon.ca_file)
        try:
            with pytest.raises(mach.MachineError):
                link.request(PING, "pong")
        finally:
            link.close()
        assert daemon.told_after_its_answer() == []


def _padded_pong(padding: str, command: dict[str, Any]) -> list[dict[str, Any]]:
    """Answer a ``ping`` of a link with a ``pong`` that carries *padding*: a stand-in's script."""
    return [{"type": "pong", "padding": padding}] if command.get("type") == "ping" else []


def test_an_admitted_link_reads_a_frame_longer_than_a_handshake_needs(tmp_path: Path) -> None:
    """A link reads a frame of the daemon that admitted it that is longer than a handshake needs.

    The ``pong`` carries random hex digits, which deflating cannot
    make as short as the longest frame the link reads in answer to
    its hello.  A stand-in sends it.  Of a daemon of the product,
    only the reply to an enrolment that names a thousand machines
    and a hundred users can be that long as it travels; what it
    sends a link otherwise goes in parts, each of them shorter once
    it is sealed (``local_endpoint.frame_parts``).
    """
    padding = random.Random(16).randbytes(2 * machine_channel.HANDSHAKE_MAX_BYTES).hex()
    bound = machine_channel.HANDSHAKE_MAX_BYTES + machine_channel.SEALED_EXTRA_BYTES
    assert len(zlib.compress(padding.encode())) > bound
    server, machine, ca_file = link_stand_in.stand_in(tmp_path, partial(_padded_pong, padding))
    link = mach.MachineLink(machine, cert_file=ca_file)
    try:
        assert link.request(PING, "pong")["padding"] == padding
    finally:
        link.close()
        server.shutdown()


@unusable_answers
def test_an_add_gives_up_on_an_answer_it_cannot_use(
    answer: Answer, reason: str, tmp_path: Path,
) -> None:
    """An add fails with the reason, registers nothing and says nothing after its hello.

    What it did not say is its finish, which proves the password: a
    daemon that is not one of this version is given nothing to test
    guesses of the password against.
    """
    with _scripted(tmp_path, answer) as daemon:
        with pytest.raises(mach.MachineError) as failed:
            mach.add_and_introduce("box", daemon.machine.url, PASSWORD)
        assert daemon.told_after_its_answer() == []
    assert str(failed.value) == (
        f"box ({daemon.machine.url}) did not complete the handshake: {reason}"
    )
    assert mach.load_machines() == []
    assert not mach.Machine("box").cert_file().exists()


@pytest.fixture
def stream(remote: RemoteDaemon) -> Iterator[machine_channel.SealedClientConnection]:
    """A sealed connection of this machine to B, which it added: what a chat's stream runs on."""
    box = mach.add_and_introduce("box", remote.url, PASSWORD).machine
    stream = mach.link_for(box).open_connection()
    try:
        assert isinstance(stream, machine_channel.SealedClientConnection)
        yield stream
    finally:
        stream.close()


def _reply(
    stream: Connection, reply_type: str, decode: bool | None = None,
    deadline: float | None = None,
) -> Data:
    """Return the next message of *stream* that is a frame of *reply_type*, as ``recv`` gives it.

    Frames the daemon sends unasked meanwhile are skipped.  *decode* is
    the ``decode`` of each ``recv``.  Fails the test when no such frame
    comes by *deadline* (a ``time.monotonic()`` time; by default 10
    seconds from now).
    """
    if deadline is None:
        deadline = time.monotonic() + 10.0
    while (remaining := deadline - time.monotonic()) > 0:
        message = stream.recv(remaining, decode)
        if json.loads(message)["type"] == reply_type:
            return message
    pytest.fail(f"no {reply_type!r} frame in time")


def test_a_binary_message_is_carried_out_as_its_text_would_be(
    stream: machine_channel.SealedClientConnection,
) -> None:
    """A command sent as bytes over a sealed connection is answered as the same text is."""
    stream.send(json.dumps(PING).encode())
    assert _reply(stream, "pong")


@pytest.mark.parametrize(("decode", "kind"), [(False, bytes), (True, str)], ids=["bytes", "text"])
def test_a_reply_comes_as_the_kind_of_message_that_was_asked_for(
    decode: bool, kind: type, stream: machine_channel.SealedClientConnection,
) -> None:
    """A reply is handed out as bytes or as text, whichever the ``decode`` of ``recv`` asks for."""
    stream.send(json.dumps(PING))
    assert type(_reply(stream, "pong", decode)) is kind


def test_a_message_that_is_neither_text_nor_bytes_is_not_sent_and_not_counted(
    stream: machine_channel.SealedClientConnection,
) -> None:
    """Sending a number is the caller's error: the connection goes on as if nothing was sent."""
    with pytest.raises(TypeError):
        stream.send(5)

    stream.send(json.dumps(PING))
    assert _reply(stream, "pong")


def test_an_admitted_machine_s_messages_may_be_larger_than_a_handshake_s(
    stream: machine_channel.SealedClientConnection,
) -> None:
    """Once the handshake admitted each end to the other, both take what any client may send.

    The command is of an unknown type twice ``HANDSHAKE_MAX_BYTES``
    long; the daemon's answer quotes it whole, in the parts a link
    joins, each of them larger than a handshake's message may be.
    """
    text = "a" * (2 * machine_channel.HANDSHAKE_MAX_BYTES)
    stream.send(json.dumps({"type": text}))
    deadline = time.monotonic() + 10.0  # for all the parts: an endless answer fails the test
    parts = [json.loads(_reply(stream, "part", deadline=deadline))]
    while parts[-1].get("more"):
        parts.append(json.loads(_reply(stream, "part", deadline=deadline)))
    answer = json.loads("".join(part["data"] for part in parts))
    assert answer["text"] == f"Unknown command: {text}"


@pytest.mark.parametrize("older", [False, True], ids=["a machine of this version", "an older one"])
def test_a_daemon_seals_with_zstandard_only_for_a_machine_whose_finish_says_that_it_opens_it(
    older: bool, remote: RemoteDaemon,
) -> None:
    """A daemon's long reply is Zstandard for a machine that said it opens it, else deflate.

    The handshake is made by hand, as this machine, which the daemon
    has registered; the finish of an older machine says nothing about
    Zstandard.  The command is of an unknown type that repeats itself
    33,000 characters on, further back than deflate looks, and the
    daemon's answer quotes it whole: deflate leaves more than half of
    it, Zstandard under two fifths.  The daemon's ``auth_ok`` says
    that it opens Zstandard, whoever asks.
    """
    box = mach.add_and_introduce("box", remote.url, PASSWORD).machine
    key = mach.own_key()
    hello, kem = machine_channel.new_hello(mach.local_machine_name(), key.public)
    block = random.Random(33).randbytes(16_500).hex()
    text = block + block[:17_000]
    assert len(zlib.compress(text.encode())) > len(text) // 2
    with _dialled(remote) as client:
        session, _presented = machine_channel.accept(
            hello, kem, _greet(client, hello.fields()), machine_channel.decoded(box.key),
        )
        channel = session.channel(client=True)
        finish = machine_channel.finish(session, key, role={"parts": True})
        if older:
            del finish["zstd"]
        client.send(channel.seal(json.dumps(finish)))
        channel.limit = machine_channel.MESSAGE_MAX_BYTES
        admitted = json.loads(channel.open(client.recv(timeout=10.0)))
        assert admitted == {**link_stand_in.AUTH_OK, "zstd": True}
        client.send(channel.seal(json.dumps({"type": text})))
        answer: dict[str, Any] = {}
        sealed: Data = b""
        while answer.get("type") != "error":  # frames the daemon sends unasked are skipped
            sealed = client.recv(timeout=10.0)
            answer = json.loads(channel.open(sealed))
    assert answer["text"] == f"Unknown command: {text}"
    if older:
        assert len(sealed) > len(text) // 2
    else:
        assert len(sealed) < len(text) * 2 // 5


def _character(rng: random.Random) -> str:
    """Return a character whose UTF-8 bytes *rng* draws evenly from the values each may take.

    The first byte is any of :data:`FIRST_BYTES`, each as likely as
    the next.  It says how many bytes follow (none after ASCII, up to
    three), and each of those is any value from 0x80 to 0xBF, less
    after a first byte that UTF-8 allows fewer for: 0xE0 and 0xF0 (a
    shorter encoding exists), 0xED (a surrogate), 0xF4 (beyond
    U+10FFFF).
    """
    first = rng.choice(FIRST_BYTES)
    if first < 0x80:
        return chr(first)
    low = {0xE0: 0xA0, 0xF0: 0x90}.get(first, 0x80)
    high = {0xED: 0x9F, 0xF4: 0x8F}.get(first, 0xBF)
    more = 0 if first < 0xE0 else 1 if first < 0xF0 else 2
    following = [rng.randint(low, high)] + [rng.randint(0x80, 0xBF) for _ in range(more)]
    return bytes([first, *following]).decode("utf-8")


def test_a_text_that_deflating_does_not_shorten_is_sealed_as_it_is_and_arrives_intact(
    stream: machine_channel.SealedClientConnection,
) -> None:
    """A long text with nothing to squeeze out of goes as it is, and the link counts on.

    A link deflates a text of 1024 bytes or more before it seals it,
    and seals the text itself when that made it no shorter.  Such a
    text here is a command of an unknown type (the type is the text):
    the daemon's answer quotes it whole.
    """
    rng = random.Random(15)
    text = ""
    while len(text.encode("utf-8")) < 1024:
        text += _character(rng)
    frame = json.dumps({"type": text}, ensure_ascii=False)
    body = frame.encode("utf-8")
    assert len(zlib.compress(body)) >= len(body) >= 1024
    assert len(zstd.compress(body, 3)) >= len(body)  # what this link seals with

    stream.send(frame)
    assert json.loads(_reply(stream, "error"))["text"] == f"Unknown command: {text}"
    stream.send(json.dumps(PING))
    assert _reply(stream, "pong")
