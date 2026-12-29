# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of adding a machine by URL and password, and of what guards its link.

This process is machine A: its registry is the test session's
``KISS_HOME`` and it runs no daemon (but for the one for local clients
only that :func:`local_only` starts).  Machine B is a real ``kiss-web``
daemon in a process of its own (:mod:`kiss.tests.remote_daemon`), with
a home, a key and a remote password of its own.  What B holds is read
from the ``machines.json`` of its home.

Some tests put a :class:`Relay` between the two: a WebSocket relay that
ends the TLS itself, as the provider of a tunnel does.  It sees every
message of the link and can alter one, withhold one, send one again,
add one, or pass the connection to a daemon of its own
(:func:`_impostor`).  Others run the dialling end of an enrolment
themselves (:class:`Enroller`), to stop between two of its steps or to
say at one what a machine that is added never says.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import ssl
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from websockets.exceptions import ConnectionClosed, ConnectionClosedError
from websockets.sync.client import connect as ws_connect
from websockets.sync.connection import Connection
from websockets.sync.server import Server, ServerConnection, serve

from kiss.agents.sorcar import local_endpoint, machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.agents.sorcar.chrome_bridge import _release_server
from kiss.core import pqc
from kiss.server import machine_enrolment, users
from kiss.server.web_server import _AUTH_FAIL_MAX, RemoteAccessServer
from kiss.tests import link_stand_in
from kiss.tests.conftest import wait_for
from kiss.tests.local_ws import make_test_tls
from kiss.tests.remote_daemon import (
    _STDERR_FILE,
    RemoteDaemon,
    forget_machines,
    held_by,
    start_remote_daemon,
)
from kiss.tests.server.pause import LineStep, Pause, Pauses, on_thread

PASSWORD = "b-s3cret-passw0rd"
"""The remote password of every daemon here that has one."""

LINKS_ONLY = "Only a linked machine may send this."
"""What a daemon answers a mesh command that did not come over a machine link."""

UNREGISTERED = "refused the link: this machine is not registered there"
"""How a link's error starts when the daemon does not hold this machine's key."""

LOCKED = "takes no sign-in for a while"
"""What a link's error says while the daemon's lockout holds this address off."""

GONE = "This machine is no longer registered here."
"""What a daemon tells a link of a machine it has forgotten before it closes the link."""

OWNERS = {"user": "", "isOwner": True}
"""What a link says of a command of its machine's owner, who is signed in nowhere: whose it is."""

ASK_MACHINES = {"type": "getMachines", **OWNERS}
"""What every admitted link may send for its owner; the daemon answers it with ``machines``."""

PING = {"type": "ping"}
"""A command the daemon answers with ``pong``, a frame it never sends unasked."""

OWNERS_PING = {**PING, **OWNERS}
"""The owner's ``ping``: what is queued is told after the owner's first request on a new socket."""

GUEST = "guest@example.com"
"""A user of a machine that asks to be enrolled, whom no daemon here lets sign in."""

ALLOWED = "allowed@example.com"
"""A user every daemon here lets sign in, where it serves several users: a guest, not the owner."""

NOT_A_DAEMON = "did not answer the enrolment as a Sorcar daemon"
"""What an add says, after the URL, of a reply to its request that no daemon gives."""

NO_OWN_KEY = "This machine has no usable key for machine links: "
"""How a machine says that the signing key of its own home is unusable; the reason follows."""

Message = str | bytes


@dataclass
class Passage:
    """One connection through a :class:`Relay`.

    Attributes:
        machine: The socket of the machine that dialled the relay.
        daemon: The socket the relay dialled the daemon with for it.
        seen: Every message that passed, as it arrived at the relay and
            in that order: ``("up", message)`` for one the machine sent,
            ``("down", message)`` for one the daemon sent.
        over: Set once both ends are gone: :attr:`seen` is complete.
    """

    machine: Connection
    daemon: Connection
    seen: list[tuple[str, Message]] = field(default_factory=list)
    over: threading.Event = field(default_factory=threading.Event)

    def sealed(self, direction: str) -> list[bytes]:
        """Return the binary messages that went *direction* (``"up"`` or ``"down"``)."""
        return [m for way, m in self.seen if way == direction and isinstance(m, bytes)]


class Relay:
    """A WebSocket relay between a machine and a daemon that ends the TLS itself.

    What the provider of a tunnel is to a link: the machine dials the
    relay's URL and is shown the relay's certificate; the relay dials
    the daemon at :attr:`target` and passes every message on, both
    ways.  It keeps what passed (:attr:`passages`, one per connection,
    oldest first).  On the newest connection it alters the next sealed
    message of the direction :attr:`alter` names, withholds the next
    one of the direction :attr:`drop` names, and sends what a test
    gives it (:meth:`inject`).  It passes on every clear frame of a
    machine as :attr:`rewrite` returns it.

    Attributes:
        target: The ``https://`` URL of the daemon the next connection
            is passed to.
        rewrite: Given each clear frame a machine sends (its ``auth``
            frame), returns the frame the daemon gets in its place;
            ``None`` to pass it on as it is.
        alter: ``"up"`` or ``"down"`` to flip a bit of the next sealed
            message that goes that way; empty again once it did.
        drop: ``"up"`` or ``"down"`` to not pass on the next sealed
            message that goes that way; empty again once it did.
        passages: The connections so far.
        url: The ``https://`` URL a machine registers the relay at.
        ca_file: The file of the CA of the relay's certificate.
    """

    def __init__(self, tmp: Path, target: str) -> None:
        """Serve a relay to the daemon at the URL *target*, with a certificate made in *tmp*."""
        self.target = target
        self.rewrite: Callable[[dict[str, Any]], dict[str, Any]] | None = None
        self.alter = ""
        self.drop = ""
        self.passages: list[Passage] = []
        self._server, self._serving, self.url, self.ca_file = _serve_tls(tmp, self._handle)

    def _handle(self, machine: ServerConnection) -> None:
        """Dial the daemon for the connection *machine* and pass messages until an end goes."""
        unverified = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        unverified.check_hostname = False
        unverified.verify_mode = ssl.CERT_NONE
        with ws_connect(
            mach.ws_url(self.target), ssl=unverified, compression=None, max_size=None,
        ) as daemon:
            passage = Passage(machine, daemon)
            self.passages.append(passage)
            down = threading.Thread(target=self._forward, args=(passage, "down"), daemon=True)
            down.start()
            try:
                self._forward(passage, "up")
            finally:
                down.join(30.0)  # the daemon end is closed: its pump ends within a close timeout
                if not down.is_alive():  # over only once nothing appends to passage.seen
                    passage.over.set()

    def _forward(self, passage: Passage, direction: str) -> None:
        """Pass on what one end of *passage* sends until it goes, then hang up on the other."""
        source = passage.machine if direction == "up" else passage.daemon
        sink = passage.daemon if direction == "up" else passage.machine
        try:
            for message in source:
                passage.seen.append((direction, message))
                if isinstance(message, bytes) and passage is self.passages[-1]:
                    if self.drop == direction:
                        self.drop = ""
                        continue
                    if self.alter == direction:
                        self.alter = ""
                        message = _altered(message)
                if isinstance(message, str) and direction == "up" and self.rewrite is not None:
                    message = json.dumps(self.rewrite(json.loads(message)))
                sink.send(message)
        except ConnectionClosed:
            pass
        finally:
            sink.close()

    def inject(self, direction: str, message: Message) -> None:
        """Send *message* on the newest connection, as the end that sends *direction* would."""
        passage = self.passages[-1]
        (passage.daemon if direction == "up" else passage.machine).send(message)

    def close(self) -> None:
        """Stop taking connections; hang up on both ends of every connection, await its pumps."""
        _release_server(self._server, self._serving)
        for passage in self.passages:
            passage.machine.close()
            passage.daemon.close()
        for passage in self.passages:
            assert passage.over.wait(30.0), "a pump of the relay did not end"


def _serve_tls(
    tmp: Path, handler: Callable[[ServerConnection], None],
) -> tuple[Server, threading.Thread, str, Path]:
    """Serve *handler* over ``wss://`` on a loopback port, with a certificate made in *tmp*.

    Returns:
        The server and the thread serving it (the caller releases both
        with ``_release_server``), the ``https://`` URL a machine
        registers it at, and the file of the CA of its certificate.
    """
    tmp.mkdir(exist_ok=True)
    certfile, keyfile, ca_file = make_test_tls(tmp)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile, keyfile)
    ctx.num_tickets = 0  # as link_stand_in: a late ticket loses the sync client's upgrade
    server = serve(handler, "127.0.0.1", 0, ssl=ctx)
    serving = threading.Thread(target=server.serve_forever, name="wss-server", daemon=True)
    serving.start()
    return server, serving, f"https://127.0.0.1:{server.socket.getsockname()[1]}", ca_file


def _play_daemon(ws: ServerConnection, key: str) -> None:
    """Play a daemon that has nothing of the real one's: neither its key nor its password.

    It answers the hello with the signature of a key it just made,
    under that key or, when *key* is given, under that public key (a
    registered machine's is no secret: every answer of its daemon
    shows it).  It admits whichever machine goes on, with a proof of a
    password it guessed, and reads what it is told until the machine
    hangs up.
    """
    try:
        hello = machine_channel.Hello.parse(json.loads(ws.recv())["machine"])
        answer, session = machine_channel.answer(hello, pqc.new_sign_key())
        ws.send(json.dumps({**answer, "key": key or answer["key"]}))
        channel = session.channel(client=False)
        channel.open(ws.recv())  # the machine's finish: whoever signed it is welcome
        admitted = {"type": "auth_ok", "local": True, "proof": session.proof("a guess", False)}
        ws.send(channel.seal(json.dumps(admitted)))
        for _ in ws:
            pass
    except ConnectionClosed:
        pass  # the machine hung up, as it must


@contextmanager
def _impostor(tmp: Path, key: str = "") -> Iterator[str]:
    """Serve :func:`_play_daemon`, which *key* is for, over ``wss://``; yield its URL."""
    server, serving, url, _ca = _serve_tls(tmp, partial(_play_daemon, key=key))
    try:
        yield url
    finally:
        _release_server(server, serving)


def _altered(sealed: bytes) -> bytes:
    """Return *sealed* with one bit of its middle byte flipped."""
    middle = len(sealed) // 2
    return sealed[:middle] + bytes((sealed[middle] ^ 1,)) + sealed[middle + 1:]


@pytest.fixture(autouse=True)
def _empty_registry() -> Iterator[None]:
    """Every test starts and ends with nothing registered on this machine."""
    forget_machines()
    yield
    forget_machines()


@contextmanager
def _daemon(home: Path, password: str = PASSWORD) -> Iterator[RemoteDaemon]:
    """Run a daemon in *home* with the remote password *password* (none when empty).

    Its settings let :data:`ALLOWED` sign in, which a daemon of one user does not read.
    """
    daemon = start_remote_daemon(home, password=password, config={"allowed_users": [ALLOWED]})
    try:
        yield daemon
    finally:
        daemon.stop()


@pytest.fixture(scope="module")
def remote(tmp_path_factory: pytest.TempPathFactory) -> Iterator[RemoteDaemon]:
    """Machine B: a daemon with a remote password, shared by the tests that leave it usable.

    Three of them leave it one failed sign-in each, which is fewer
    than its lockout takes (``_AUTH_FAIL_MAX`` within a minute); a test
    that fails more often dials a daemon of its own (:func:`private`).
    """
    with _daemon(tmp_path_factory.mktemp("b-home")) as daemon:
        yield daemon


@pytest.fixture
def private(tmp_path: Path) -> Iterator[RemoteDaemon]:
    """A daemon like B that one test has to itself.

    It has registered no machine when the test starts (B keeps this
    machine's key from one test to the next), and its lockout is the
    test's to engage.
    """
    with _daemon(tmp_path / "private-home") as daemon:
        yield daemon


@pytest.fixture
def local_only(tmp_path: Path) -> Iterator[Path]:
    """A daemon for local clients only, in this process; yields the folder of its endpoint file.

    What the launcher of a channel agent starts for the agent's
    commands.  It runs in this process, so its home is this machine's:
    the machines registered here are the ones it would know.
    """
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, name="local-only-daemon", daemon=True)
    thread.start()
    try:
        server = RemoteAccessServer(
            host="127.0.0.1", port=0, work_dir=str(tmp_path),
            local_endpoint_file=tmp_path / local_endpoint.LOCAL_ENDPOINT_FILE,
        )
        started = asyncio.run_coroutine_threadsafe(server.start_private_async(), loop)
        try:
            started.result(timeout=30)
            yield tmp_path
        finally:  # also after a start that timed out: the stop waits for it under the lock
            asyncio.run_coroutine_threadsafe(server.stop_async(), loop).result(timeout=30)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=10)
        loop.close()  # raises while the loop still runs: the thread did not end


@pytest.fixture
def relay(
    remote: RemoteDaemon, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Relay]:
    """A relay in front of B whose certificate this process trusts as it trusts a tunnel's.

    ``SSL_CERT_FILE`` makes the relay's CA the trust store of this
    process, so the relay's URL is verified as a tunnel's is: by that
    store, with no pin.
    """
    relay = Relay(tmp_path, remote.url)
    monkeypatch.setenv("SSL_CERT_FILE", str(relay.ca_file))
    yield relay
    relay.close()


@pytest.fixture
def tunnelled(relay: Relay) -> mach.Machine:
    """B, added at the relay's URL: this machine reaches it through the relay only."""
    return mach.add_and_introduce("box", relay.url, PASSWORD).machine


def _names_held_by(daemon: RemoteDaemon) -> list[str]:
    """Return the names of the machines registered on the machine of *daemon*."""
    return [entry["name"] for entry in held_by(daemon)]


def _ghost_card() -> dict[str, str]:
    """Return the card of a machine ``ghost`` that exists nowhere, with a key of its own."""
    key = machine_channel.encoded(pqc.new_sign_key().public)
    return {"name": "ghost", "url": "https://127.0.0.1:9", "key": key}


def _ask(client: Connection, command: dict[str, Any], reply_type: str) -> dict[str, Any]:
    """Send *command* on *client* and return the first frame of *reply_type* that follows."""
    client.send(json.dumps(command))
    deadline = time.monotonic() + 10.0
    while (remaining := deadline - time.monotonic()) > 0:
        frame: dict[str, Any] = json.loads(client.recv(timeout=remaining))
        if frame.get("type") == reply_type:
            return frame
    pytest.fail(f"no {reply_type!r} frame within 10 seconds")


def _until_closed(client: Connection) -> list[dict[str, Any]]:
    """Read *client* until its connection ends; return the frames it still gave.

    Fails the test when the connection is still open after 10 seconds.
    """
    frames: list[dict[str, Any]] = []
    deadline = time.monotonic() + 10.0
    try:
        while (remaining := deadline - time.monotonic()) > 0:
            frames.append(json.loads(client.recv(timeout=remaining)))
    except ConnectionClosed:
        return frames
    except TimeoutError:
        pass
    pytest.fail(f"the connection stayed open; it gave {frames}")


def _refusal(machine: mach.Machine, pin: Path | None = None) -> str:
    """Dial *machine* on a link of its own, which must fail, and return the error's text.

    A link of its own has no back-off of an earlier failure: the daemon
    is dialled.  *pin* is the certificate to verify it with when the
    machine's own pin is gone.
    """
    link = mach.MachineLink(machine, cert_file=pin)
    try:
        with pytest.raises(mach.MachineError) as refused:
            link.request(ASK_MACHINES, "machines")
    finally:
        link.close()
    return str(refused.value)


def _asked_by_a_page(
    daemon: RemoteDaemon, token: bool, command: dict[str, Any], reply_type: str,
) -> dict[str, Any]:
    """Return what *daemon* answers *command* from a client that is no machine link.

    Args:
        daemon: The daemon the client signs in to.
        token: Whether the client shows the daemon's local token, as a
            program on the daemon's machine does; else it shows the
            remote password, with every frame, as a page does.
        command: The command the client sends once it is signed in.
        reply_type: The type of the frame that answers it.
    """
    endpoint = local_endpoint.read_endpoint(daemon.home / local_endpoint.LOCAL_ENDPOINT_FILE)
    assert endpoint is not None
    proof = {"token": endpoint.token} if token else {"password": PASSWORD}
    with ws_connect(endpoint.url, ssl=local_endpoint.client_ssl_context(endpoint)) as page:
        page.send(json.dumps({"type": "auth", **proof}))
        answer = json.loads(page.recv(timeout=10.0))
        assert (answer["type"], answer["local"]) == ("auth_ok", token)
        return _ask(page, command if token else {**command, **proof}, reply_type)


def _remove_there(daemon: RemoteDaemon) -> None:
    """Remove this machine on the machine of *daemon*, as its user does there.

    A process with that machine's home runs ``remove_and_tell`` for the
    name this machine has there; the daemon is told nothing and finds
    its registry changed.
    """
    [name] = [e["name"] for e in held_by(daemon) if e["key"] == mach.own_card()["key"]]
    code = (
        "import sys; from kiss.agents.sorcar import machines; "
        "machines.remove_and_tell(sys.argv[1])"
    )
    subprocess.run(
        [sys.executable, "-c", code, name],
        env={**os.environ, "KISS_HOME": str(daemon.home)}, check=True, timeout=120,
    )


def _set_password_there(daemon: RemoteDaemon, password: str) -> None:
    """Change the remote password on the machine of *daemon*, as its user does in the settings.

    A process with that machine's home writes its ``config.json``; the
    daemon is told nothing.
    """
    code = (
        "import sys; from kiss.core.user_config import save_config; "
        "save_config({'remote_password': sys.argv[1]})"
    )
    subprocess.run(
        [sys.executable, "-c", code, password],
        env={**os.environ, "KISS_HOME": str(daemon.home)}, check=True, timeout=120,
    )


@contextmanager
def _closed_port() -> Iterator[int]:
    """Yield a loopback port held bound and not listening: every dial to it is refused."""
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        yield held.getsockname()[1]


def _legacy_entry(daemon: RemoteDaemon, password: str) -> dict[str, str]:
    """Register *daemon* as an older version did: name, URL and *password*, a pin and no key."""
    entry = {"name": "box", "url": daemon.url, "password": password}
    mach.machines_file().write_text(json.dumps({"machines": [entry]}), encoding="utf-8")
    pin = mach.Machine("box").cert_file()
    pin.parent.mkdir(parents=True, exist_ok=True)
    pin.write_text(mach.pin_certificate(daemon.url), encoding="utf-8")
    return entry


def _connection_to(home: Path) -> Connection:
    """Open a WebSocket to the daemon whose endpoint file is in *home*; it is shown nothing yet."""
    endpoint = local_endpoint.read_endpoint(home / local_endpoint.LOCAL_ENDPOINT_FILE)
    assert endpoint is not None
    return ws_connect(endpoint.url, ssl=local_endpoint.client_ssl_context(endpoint))


class Enroller:
    """The dialling end of an enrolment, run by hand on a connection of its own to a daemon.

    What ``add_and_introduce`` does in one go, a step at a time: the
    hello that asks to be enrolled and the daemon's answer to it (when
    the enroller is made), the finish with the proof of a password
    (:meth:`prove`), then what a test says and hears, sealed
    (:meth:`send`, :meth:`recv`).

    Attributes:
        card: The card of the machine ``raw`` it asks to be enrolled
            as, which exists nowhere and has a key of its own.
    """

    def __init__(self, daemon: RemoteDaemon) -> None:
        """Dial *daemon*, ask to be enrolled and take its answer; no password is proved yet."""
        self._key = pqc.new_sign_key()
        key = machine_channel.encoded(self._key.public)
        self.card = {"name": "raw", "url": "https://127.0.0.1:9", "key": key}
        hello, kem = machine_channel.new_hello("raw", self._key.public, True)
        self._client = _connection_to(daemon.home)
        try:
            self._client.send(json.dumps({"type": "auth", "machine": hello.fields()}))
            answer = json.loads(self._client.recv(timeout=10.0))
            self._session, _ = machine_channel.accept(hello, kem, answer, None)
        except BaseException:
            self._client.close()  # no caller holds the enroller yet to close it
            raise
        self._channel = self._session.channel(client=True)

    def prove(self, password: str) -> dict[str, Any]:
        """Send the finish with the proof of *password*; return what the daemon answers it."""
        self.send(machine_channel.finish(self._session, self._key, password))
        return self.recv()

    def send(self, frame: dict[str, Any]) -> None:
        """Send *frame*, sealed."""
        self._client.send(self._channel.seal(json.dumps(frame)))

    def recv(self) -> dict[str, Any]:
        """Return the daemon's next message, which is sealed.

        Raises:
            ConnectionClosed: The daemon closed the connection instead.
        """
        frame: dict[str, Any] = json.loads(self._channel.open(self._client.recv(timeout=10.0)))
        return frame

    def close(self) -> None:
        """Hang up."""
        self._client.close()


@contextmanager
def _unusable_key(home: Path) -> Iterator[None]:
    """Make the signing key of the machine home *home* unusable, and usable again at the end.

    The public half of another key takes the place of the home's own:
    it is not the public key of the private half any more.
    """
    public = home / "keys" / "machine.sig.pub"
    own = public.read_bytes()
    public.write_bytes(pqc.new_sign_key().public)
    try:
        yield
    finally:
        public.write_bytes(own)


def _no_frames(command: dict[str, Any]) -> list[dict[str, Any]]:
    """Answer no command of a link: the script of a stand-in daemon that only enrols."""
    return []


def _hang_up(usual: dict[str, Any]) -> None:
    """Answer an enrolment with nothing: the stand-in daemon hangs up."""


def _a_list(usual: dict[str, Any]) -> object:
    """Answer an enrolment with the reply *usual* of a daemon, in a list."""
    return [usual]


def _a_port_that_is_no_number(usual: dict[str, Any]) -> object:
    """Answer an enrolment with the reply *usual* of a daemon and a port that is text."""
    return {**usual, "port": "x"}


def _another_machines_card(usual: dict[str, Any]) -> object:
    """Answer an enrolment with the card of a machine that did not sign the handshake."""
    return {"card": _ghost_card()}


def _lets_in_too_early(
    emails: list[Any], adder_owner: object, providers: object,
) -> tuple[list[str], list[str]]:
    """Fail: the users of an enrolment that registers no machine are let in."""
    raise AssertionError(f"{emails} were let in by an enrolment that must change nothing")


def test_adding_by_url_and_password_links_the_two_machines(remote: RemoteDaemon) -> None:
    """Each side holds the other's key and no password; requests and streams work from then on.

    The entry also says when the machine told where it is dialled: an older word of it, which
    another machine may pass on later, does not move it.
    """
    added = mach.add_and_introduce("box", remote.url, PASSWORD)
    box = added.machine

    text = mach.machines_file().read_text(encoding="utf-8")
    assert box.at.isdigit()
    assert json.loads(text)["machines"] == [
        {"name": "box", "url": remote.url, "key": box.key, "at": box.at},
    ]
    assert PASSWORD not in text
    assert mach.own_card()["key"] in [entry["key"] for entry in held_by(remote)]
    assert PASSWORD not in (remote.home / mach.MACHINES_FILE).read_text(encoding="utf-8")
    assert mach.added_summary(added).startswith(
        f"Added box: dialled at {remote.url}, key {box.fingerprint()}."
    )

    link = mach.link_for(box)
    rows = link.request(ASK_MACHINES, "machines")["machines"]
    assert [row["fingerprint"] for row in rows if row["local"]] == [box.fingerprint()]
    assert box.fingerprint()
    stream = link.open_connection()
    try:
        assert _ask(stream, PING, "pong")
    finally:
        stream.close()


def test_a_wrong_password_registers_nothing_and_counts_toward_the_lockout(
    private: RemoteDaemon,
) -> None:
    """Wrong passwords lock the address out; a machine that is registered still gets through.

    While the address is locked out the right password gets nobody in:
    neither a machine that asks to be enrolled nor a page.
    """
    with pytest.raises(mach.MachineError, match="rejected the password"):
        mach.add_and_introduce("box", private.url, "not the password")
    assert mach.load_machines() == []
    assert not mach.Machine("box").cert_file().exists()
    assert held_by(private) == []

    box = mach.add_and_introduce("box", private.url, PASSWORD).machine
    for _ in range(_AUTH_FAIL_MAX - 1):
        with pytest.raises(mach.MachineError, match="rejected the password"):
            mach.add_and_introduce("other", private.url, "not the password")
    with pytest.raises(mach.MachineError, match=LOCKED):
        mach.add_and_introduce("other", private.url, PASSWORD)
    with _connection_to(private.home) as page:
        page.send(json.dumps({"type": "auth", "password": PASSWORD}))
        assert [frame["type"] for frame in _until_closed(page)] == ["auth_locked"]
    assert [machine.name for machine in mach.load_machines()] == ["box"]
    assert [entry["key"] for entry in held_by(private)] == [mach.own_card()["key"]]

    mach.close_links()  # the next request dials: no socket from before the lockout answers it
    assert mach.link_for(box).request(ASK_MACHINES, "machines")["machines"]


def test_a_lockout_that_engages_during_an_enrolment_holds_the_right_password_off_too(
    private: RemoteDaemon,
) -> None:
    """A machine that was answered before the lockout engaged is locked out with the others.

    It said hello while its address was welcome, and shows the right
    password once others at that address guessed too often: the daemon
    looks at the lockout again before it looks at a proof.
    """
    with closing(Enroller(private)) as waiting:
        for _ in range(_AUTH_FAIL_MAX):
            with closing(Enroller(private)) as guesser:
                assert guesser.prove("not the password").get("code") == "password"
        refused = waiting.prove(PASSWORD)
        with pytest.raises(ConnectionClosed):
            waiting.recv()
    assert (refused["type"], refused["retry_after"] > 0) == ("auth_locked", True)
    assert held_by(private) == []


@pytest.mark.parametrize("says", [PING, None], ids=["another command", "nothing"])
def test_a_machine_that_proved_the_password_is_enrolled_only_when_it_asks(
    says: dict[str, Any] | None, remote: RemoteDaemon,
) -> None:
    """After both proofs the daemon takes ``machineEnrol`` only: anything else ends unanswered.

    The machine sends another command, which the daemon answers by
    closing the connection, or says nothing and hangs up.
    """
    with closing(Enroller(remote)) as raw:
        assert raw.prove(PASSWORD)["type"] == "auth_ok"
        if says is not None:
            raw.send(says)
            with pytest.raises(ConnectionClosed):
                raw.recv()
    assert raw.card["key"] not in [entry["key"] for entry in held_by(remote)]


@pytest.mark.parametrize(("change", "error"), [
    (None, "the enrolment request is not an object"),
    ({"peers": "x"}, "the enrolment request lists no machines or no users"),
    ({"users": "x"}, "the enrolment request lists no machines or no users"),
    (
        {"peers": [{}] * (mach.MAX_CARDS + 1)},
        "the enrolment request lists too many machines or users",
    ),
    (
        {"users": [GUEST] * (users.MAX_ALLOWED_USERS + 2)},
        "the enrolment request lists too many machines or users",
    ),
], ids=["no object", "machines: no list", "users: no list", "too many machines", "too many users"])
def test_a_malformed_enrolment_request_enrols_nobody(
    change: dict[str, Any] | None, error: str, remote: RemoteDaemon,
) -> None:
    """The daemon answers such a request with what is wrong with it and takes nothing of it.

    A machine that proved the password sends it: its card, the card
    of a machine ``ghost`` it knows and a user of its own, with the
    one thing *change* makes wrong, or all of it in a list.
    """
    ghost = _ghost_card()
    with closing(Enroller(remote)) as raw:
        assert raw.prove(PASSWORD)["type"] == "auth_ok"
        request = {"card": raw.card, "peers": [ghost], "users": [GUEST]}
        asked = [request] if change is None else {**request, **change}
        raw.send({"type": "machineEnrol", "request": asked})
        reply = raw.recv()
        with pytest.raises(ConnectionClosed):
            raw.recv()
    assert reply == {"error": error}
    held = [entry["key"] for entry in held_by(remote)]
    assert raw.card["key"] not in held and ghost["key"] not in held
    config = json.loads((remote.home / "config.json").read_text(encoding="utf-8"))
    assert GUEST not in config.get("allowed_users", [])


def test_a_machine_cannot_enrol_under_another_machine_s_key(remote: RemoteDaemon) -> None:
    """The card of an enrolment must be the signer's own: nobody renews another machine's entry.

    A machine that knows the password asks to be enrolled with the
    card of this machine, which the daemon has registered (its key is
    no secret), at an address of its own choosing.  The daemon refuses
    the request and keeps the entry as it was.
    """
    mach.add_and_introduce("box", remote.url, PASSWORD)
    held = held_by(remote)
    renewed = {**mach.own_card(), "url": "https://127.0.0.1:9"}
    with closing(Enroller(remote)) as raw:
        assert raw.prove(PASSWORD)["type"] == "auth_ok"
        raw.send({"type": "machineEnrol", "request": {"card": renewed}})
        reply = raw.recv()
    assert reply == {
        "error": "the enrolment request is for another machine than the one that signed the link",
    }
    assert held_by(remote) == held


def test_a_password_changed_before_the_request_enrols_nobody(private: RemoteDaemon) -> None:
    """A proof counts for the password as it is when the request has come, not as it was.

    A machine proves the password and is answered; the password is
    then changed on the daemon's machine, and the request the machine
    sends after that enrols nobody.
    """
    with closing(Enroller(private)) as raw:
        assert raw.prove(PASSWORD)["type"] == "auth_ok"
        _set_password_there(private, "another-passw0rd")
        raw.send({"type": "machineEnrol", "request": {"card": raw.card}})
        reply = raw.recv()
    assert reply == {"error": "that is not the remote password of the machine"}
    assert held_by(private) == []


def _no_link(frame: dict[str, Any]) -> dict[str, Any]:
    """Return the ``auth`` frame *frame* saying that the connection is no request link."""
    return {**frame, "link": False}


def test_a_tunnel_cannot_change_what_a_link_is_for(relay: Relay, tunnelled: mach.Machine) -> None:
    """What a connection is for is said sealed: rewriting the ``auth`` frame changes nothing.

    The relay writes into the frame of this machine's request link
    that it is none.  A daemon that believed it would take the link
    for a program of its own machine and serve what the link forwards
    for a guest as its owner's.  The daemon answers the guest's
    ``getSkills`` as it answers a guest: only the owner may.  (The
    installed skills are the owner's to read on every daemon; the
    recommendations are each user's own where a daemon serves
    several.)  The guest is one the daemon lets sign in
    (:data:`ALLOWED`).
    """
    relay.rewrite = _no_link
    link = mach.MachineLink(tunnelled)
    try:
        asked = {"type": "getSkills", "user": ALLOWED, "tabUser": ALLOWED}
        reply = link.request(asked, "skills")
    finally:
        link.close()
    assert (reply.get("error"), reply.get("skills")) == (users.OWNER_ONLY, [])


def test_a_machine_that_names_no_role_still_speaks_for_its_users(remote: RemoteDaemon) -> None:
    """Whatever a machine's finish says its connection is for, the daemon keeps the users it names.

    This machine's finish names no role at all.  The daemon admits it
    and answers the ``getSkills`` it forwards for a guest as it
    answers a guest: a machine's connection is never the owner's own.
    The guest is one the daemon lets sign in (:data:`ALLOWED`).
    """
    mach.add_and_introduce("box", remote.url, PASSWORD)
    key = mach.own_key()
    hello, kem = machine_channel.new_hello("box", key.public)
    with _connection_to(remote.home) as client:
        client.send(json.dumps({"type": "auth", "machine": hello.fields()}))
        session, _ = machine_channel.accept(hello, kem, json.loads(client.recv(timeout=10.0)), None)
        channel = session.channel(client=True)
        client.send(channel.seal(json.dumps(machine_channel.finish(session, key))))
        asked = {"type": "getSkills", "user": ALLOWED, "tabUser": ALLOWED}
        client.send(channel.seal(json.dumps(asked)))
        channel.limit = machine_channel.MESSAGE_MAX_BYTES
        reply: dict[str, Any] = {}
        deadline = time.monotonic() + 10.0
        while reply.get("type") != "skills":
            remaining = deadline - time.monotonic()
            assert remaining > 0, "no skills reply within 10 seconds"
            reply = json.loads(channel.open(client.recv(timeout=remaining)))
    assert (reply.get("error"), reply.get("skills")) == (users.OWNER_ONLY, [])


def test_a_tunnel_sees_no_password_and_nothing_a_link_says(
    relay: Relay, tunnelled: mach.Machine,
) -> None:
    """Through a relay that ends the TLS: two clear handshake messages, then sealed ones only."""
    rows = mach.link_for(tunnelled).request(ASK_MACHINES, "machines")["machines"]
    [itself] = [row for row in rows if row["local"]]
    assert not tunnelled.cert_file().exists()  # verified as a tunnel is, not with a pin
    mach.close_links()  # every passage ends: what each carried no longer grows
    assert all(passage.over.wait(30.0) for passage in relay.passages)

    assert len(relay.passages) >= 2  # the enrolment, then the registered machine's link
    for passage in relay.passages:
        (way_up, hello), (way_down, answer), *rest = passage.seen
        assert (way_up, way_down) == ("up", "down")
        assert isinstance(hello, str) and isinstance(answer, str)
        assert (json.loads(hello)["type"], json.loads(answer)["type"]) == ("auth", "machine_hello")
        assert set(json.loads(hello)) == {"type", "machine"}  # no password, no role
        assert {type(message) for _, message in rest} == {bytes}
        upgrade = passage.machine.request
        assert upgrade is not None and PASSWORD not in f"{upgrade.path} {upgrade.headers}"
    passed = [message for passage in relay.passages for _, message in passage.seen]
    clear = "".join(message for message in passed if isinstance(message, str))
    sealed = b"".join(message for message in passed if isinstance(message, bytes))
    assert PASSWORD not in clear
    said = (
        PASSWORD, "machineEnrol", "getMachines", '"machines"', "fingerprint",
        itself["fingerprint"], mach.own_card()["key"],
    )
    for text in said:
        assert text.encode() not in sealed, text


@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.parametrize("meddling", ["altered", "replayed", "dropped", "clear"])
def test_a_message_the_tunnel_meddles_with_ends_the_connection(
    meddling: str, direction: str, relay: Relay, tunnelled: mach.Machine, remote: RemoteDaemon,
) -> None:
    """An altered, a repeated, an out-of-order and a clear message end the link, and none is done.

    ``up`` is what this machine sends and the daemon refuses, ``down``
    what the daemon sends and this machine refuses.  The message that
    is altered or put in on the way up introduces a machine ``ghost``,
    the one on the way down is the answer to a ``ping``; the message
    that is repeated is the ``ping`` before it, or its answer.  The one
    out of order is a ``ping``, or its answer, that follows one the
    relay did not pass on.  This machine seals nothing more on a
    connection once it refused a message of it: what it sends next
    fails for the same reason, whatever became of the socket.
    """
    introduce = {"type": "machineIntroduce", "cards": [_ghost_card()], **OWNERS}
    stream = mach.MachineLink(tunnelled).open_connection()
    try:
        _ask(stream, PING, "pong")
        if meddling == "altered":
            relay.alter = direction
            stream.send(json.dumps(introduce if direction == "up" else PING))
        elif meddling == "replayed":
            relay.inject(direction, relay.passages[-1].sealed(direction)[-1])
        elif meddling == "dropped":
            relay.drop = direction
            stream.send(json.dumps(PING))
            stream.send(json.dumps(PING))
        elif direction == "up":
            relay.inject("up", json.dumps(introduce))
        else:
            relay.inject("down", json.dumps({"type": "pong"}))
        given = [frame["type"] for frame in _until_closed(stream)]
        if direction == "down":
            with pytest.raises(ConnectionClosedError) as unsealed:
                stream.send(json.dumps(PING))
            assert isinstance(unsealed.value.__cause__, machine_channel.ChannelError)
    finally:
        stream.close()
    assert not {"pong", "machineIntroduced"}.intersection(given)
    assert "ghost" not in _names_held_by(remote)


def test_adding_a_daemon_that_does_not_run_says_so_and_registers_nothing() -> None:
    """An add by URL that reaches no daemon fails with the address and leaves no trace."""
    with _closed_port() as port:
        url = f"https://127.0.0.1:{port}"
        with pytest.raises(mach.MachineError) as failed:
            mach.add_and_introduce("box", url, PASSWORD)
        assert str(failed.value).startswith(f"box ({url}) is unreachable: ")
    assert mach.load_machines() == []
    assert not mach.Machine("box").cert_file().exists()


@pytest.mark.parametrize(("shows_registered_key", "reason"), [
    (False, "the daemon that answered is not the machine that was registered"),
    (True, "the daemon's signature does not verify"),
], ids=["a key of its own", "the registered key"])
def test_a_daemon_that_cannot_sign_as_the_registered_machine_is_told_nothing(
    shows_registered_key: bool, reason: str, relay: Relay, tunnelled: mach.Machine,
    tmp_path: Path,
) -> None:
    """The link fails closed when what answers at the registered URL is not the registered key.

    The impostor answers under a key of its own, or under the
    registered machine's public key, with which it cannot sign.  This
    machine hangs up after its hello and keeps the key it registered.
    """
    with _impostor(tmp_path / "impostor", tunnelled.key if shows_registered_key else "") as url:
        relay.target = url
        error = _refusal(tunnelled)
        passage = relay.passages[-1]
        assert passage.over.wait(30.0)
    assert reason in error
    assert mach.load_machines() == [tunnelled]
    sent = [message for way, message in passage.seen if way == "up"]
    assert [json.loads(message)["type"] for message in sent] == ["auth"]


def test_a_daemon_that_cannot_prove_the_password_is_not_added(
    relay: Relay, tmp_path: Path,
) -> None:
    """An add takes a daemon's key only once that daemon proved the password too.

    What answers in the daemon's place (a tunnel's provider can) does
    not know the password.  The add fails, registers nothing, and the
    request of the enrolment, which names this machine's users and the
    machines it knows, is not sent: after its proof this machine says
    no more.
    """
    with _impostor(tmp_path / "impostor") as url:
        relay.target = url
        with pytest.raises(mach.MachineError, match="did not prove that it knows the password"):
            mach.add_and_introduce("box", relay.url, PASSWORD)
        passage = relay.passages[-1]
        assert passage.over.wait(30.0)
    assert mach.load_machines() == []
    assert not mach.Machine("box").cert_file().exists()
    assert [type(message) for way, message in passage.seen if way == "up"] == [str, bytes]


@pytest.mark.parametrize(("enrol_reply", "error"), [
    (_hang_up, "did not answer the enrolment: "),
    (_a_list, NOT_A_DAEMON),
    (_a_port_that_is_no_number, NOT_A_DAEMON),
    (_another_machines_card, "answered the enrolment as another machine"),
], ids=["nothing", "a list", "a port that is no number", "another machine's card"])
def test_a_daemon_that_answers_the_enrolment_wrongly_is_not_added(
    enrol_reply: link_stand_in.EnrolReply, error: str, tmp_path: Path,
) -> None:
    """A daemon that proved the password is added only for a daemon's reply about itself.

    The stand-in enrols this machine as a daemon does, up to its
    answer to the request: it hangs up, sends something else than a
    daemon's reply, or the card of another machine than the one that
    signed the handshake.
    """
    server, machine, _ca = link_stand_in.stand_in(tmp_path, _no_frames, enrol_reply=enrol_reply)
    try:
        with pytest.raises(mach.MachineError) as failed:
            mach.add_and_introduce("box", machine.url, link_stand_in.PASSWORD)
    finally:
        server.shutdown()
    assert str(failed.value).startswith(f"{machine.url} {error}")
    assert mach.load_machines() == []
    assert not mach.Machine("box").cert_file().exists()


def test_a_registered_key_admits_only_who_signs_with_it(remote: RemoteDaemon) -> None:
    """Naming a registered machine's public key opens no link: the handshake must be signed.

    A client names this machine's key, which the daemon has registered,
    and signs its finish with another one.  The daemon refuses it with
    the reason and closes the connection.
    """
    box = mach.add_and_introduce("box", remote.url, PASSWORD).machine
    hello, kem = machine_channel.new_hello("box", mach.own_key().public)
    pinned = ssl.create_default_context(cafile=str(box.cert_file()))
    pinned.check_hostname = False
    with ws_connect(mach.ws_url(remote.url), ssl=pinned) as client:
        client.send(json.dumps({"type": "auth", "machine": hello.fields()}))
        session, _ = machine_channel.accept(hello, kem, json.loads(client.recv(timeout=10.0)), None)
        channel = session.channel(client=True)
        client.send(channel.seal(json.dumps(machine_channel.finish(session, pqc.new_sign_key()))))
        refused = json.loads(channel.open(client.recv(timeout=10.0)))
        with pytest.raises(ConnectionClosed):
            client.recv(timeout=10.0)
    assert refused == {
        "type": "machine_refused", "reason": "the handshake was not signed with the key it named",
    }


def test_a_machine_removed_while_its_handshake_runs_is_not_admitted(
    private: RemoteDaemon,
) -> None:
    """The registry is read again once the finish has come: a key removed meanwhile gets no link.

    The daemon holds this machine's key and answers its hello.  Before
    the machine sends its finish, the daemon's user removes it there.
    """
    mach.add_and_introduce("box", private.url, PASSWORD)
    key = mach.own_key()
    hello, kem = machine_channel.new_hello("box", key.public)
    with _connection_to(private.home) as client:
        client.send(json.dumps({"type": "auth", "machine": hello.fields()}))
        session, _ = machine_channel.accept(hello, kem, json.loads(client.recv(timeout=10.0)), None)
        _remove_there(private)
        channel = session.channel(client=True)
        finish = machine_channel.finish(session, key, role={"link": True})
        client.send(channel.seal(json.dumps(finish)))
        refused = json.loads(channel.open(client.recv(timeout=10.0)))
        with pytest.raises(ConnectionClosed):
            client.recv(timeout=10.0)
    assert refused["type"] == "machine_refused"
    assert refused["reason"].startswith("this machine is not registered there")


def test_a_key_the_daemon_no_longer_holds_is_refused_and_counted(private: RemoteDaemon) -> None:
    """Once its user removed this machine there, the daemon refuses the key and counts each try."""
    box = mach.add_and_introduce("box", private.url, PASSWORD).machine
    _remove_there(private)
    assert held_by(private) == []

    refusals = [_refusal(box) for _ in range(_AUTH_FAIL_MAX)]
    assert [UNREGISTERED in refusal for refusal in refusals] == [True] * _AUTH_FAIL_MAX
    assert "add that machine here again, or this one there" in refusals[0]
    assert LOCKED in _refusal(box)


def test_removing_a_machine_unlinks_both_sides(remote: RemoteDaemon, tmp_path: Path) -> None:
    """After a removal neither registry holds the other and the daemon drops what was open."""
    box = mach.add_and_introduce("box", remote.url, PASSWORD).machine
    mach.save_machines(mach.load_machines(), introductions={box.key: [_ghost_card()]})
    assert list(mach.queued_introductions()) == [box.key]
    pin = tmp_path / "pin.pem"
    pin.write_bytes(box.cert_file().read_bytes())
    stream = mach.link_for(box).open_connection()
    try:
        assert mach.remove_and_tell("box") is not None
        assert mach.load_machines() == []
        assert mach.queued_introductions() == {}
        assert not box.cert_file().exists()
        assert mach.own_card()["key"] not in [entry["key"] for entry in held_by(remote)]
        last = _until_closed(stream)[-1]
    finally:
        stream.close()
    assert (last["type"], last["text"]) == ("error", GONE)
    assert UNREGISTERED in _refusal(box, pin)


def test_a_machine_that_asked_to_be_forgotten_is_shut_out_at_its_next_frame(
    remote: RemoteDaemon,
) -> None:
    """The daemon asks at every frame of a link whether its machine is still registered.

    On one connection this machine asks to be forgotten and, as soon
    as it is, sends a command.  The daemon reads its registry again
    two seconds later at most and closes the links of a machine that
    is gone then; the command does not get through before that.  When
    the daemon was that fast, the command is not even sent.
    """
    box = mach.add_and_introduce("box", remote.url, PASSWORD).machine
    [there] = [e["name"] for e in held_by(remote) if e["key"] == mach.own_card()["key"]]
    stream = mach.link_for(box).open_connection()
    try:
        forgotten = _ask(stream, {"type": "machineForget"}, "machineForgotten")
        with suppress(ConnectionClosed):
            stream.send(json.dumps(PING))
        given = _until_closed(stream)
    finally:
        stream.close()
    assert (forgotten["name"], forgotten["error"]) == (there, "")
    assert "pong" not in [frame["type"] for frame in given]
    assert given[-1] == {"type": "error", "code": "auth_failed", "text": GONE}


# Not tested: ``forget_key`` finding no machine with the key of the link that asks (it then
# answers with no name).  A link that asks alone is never there: once its machine is gone its
# next frame ends it, before ``forget_key`` runs (the test above).  The branch takes two links
# of one machine that ask at the same moment, each past that check before the other's request
# removed the entry, a race that a test cannot place without a test double.


def test_queued_cards_go_out_a_message_s_worth_at_a_time_and_a_lot_not_taken_waits(
    private: RemoteDaemon, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A queue longer than one message may be is told in lots; a lot the daemon refuses waits.

    Two cards are a message's worth here.  The daemon takes the first
    lot, which leaves the queue, and answers the second with an
    error: its one card is no card.
    """
    monkeypatch.setattr(mach, "MAX_CARDS", 2)
    box = mach.add_and_introduce("box", private.url, PASSWORD).machine
    first, second = ({**_ghost_card(), "name": name} for name in ("first", "second"))
    no_card = {**_ghost_card(), "key": ""}
    mach.save_machines(mach.load_machines(), introductions={box.key: [first, second, no_card]})

    assert mach.link_for(box).request(OWNERS_PING, "pong")["type"] == "pong"

    assert mach.queued_introductions() == {box.key: [no_card]}
    assert _names_held_by(private)[1:] == ["first", "second"]


class _Lots:
    """Count the lots of cards that are sent to a machine; hold nobody."""

    def __init__(self) -> None:
        """Start with none sent."""
        self.sent = 0

    def __call__(self, _frame_locals: dict[str, Any]) -> bool:
        """Count a lot that is about to be sent."""
        self.sent += 1
        return False


def _ping(link: mach.MachineLink, answers: list[str]) -> None:
    """Ask the machine of *link* whether it is there; note what it answers."""
    answers.append(link.request(OWNERS_PING, "pong")["type"])


def _lots_sent_to(box: mach.Machine, card: dict[str, str], step: int) -> int | None:
    """Answer two requests on a new socket to *box*, for which *card* is queued.

    The first request is held before line *step* of ``request``,
    where the second one has its turn.  A second request that tells
    the machine the queue is held in its turn before it takes off the
    queue the lot that it sent, until the first request has ended.

    Returns:
        The lots of queued cards that were sent; None when the first
        request ended before that line.
    """
    mach.save_machines(mach.load_machines(), introductions={box.key: [card]})
    link = mach.link_for(box)
    link.close()
    answers: list[str] = []
    held = LineStep(step, mach.MachineLink.request.__code__)
    first = threading.Thread(target=held.run, args=(partial(_ping, link, answers),))
    second = threading.Thread(target=_ping, args=(link, answers))
    lots = _Lots()
    taking = Pause(mach._took.__code__, partial(on_thread, second))
    with Pauses(taking, Pause(mach._send_cards.__code__, lots)):
        first.start()
        try:
            assert held.held.wait(30), "the first request neither reached the line nor ended"
            second.start()
            # request holds the link's lock inside locked_call only: the second has its turn
            assert wait_for(lambda: not second.is_alive() or taking.paused.is_set(), 30), (
                f"the second request had no turn before step {step} of the first"
            )
        finally:
            held.release()
            first.join(30)
            first_ended = not first.is_alive()
            taking.release()
            if second.ident is not None:
                second.join(30)
    assert first_ended, "the first request did not end while the second was held"
    assert not (second.is_alive() or taking.expired), "the second request was not released"
    assert answers == ["pong", "pong"]
    assert mach.queued_introductions() == {}
    return lots.sent if held.reached else None


def test_what_is_queued_for_a_machine_is_told_once_on_a_new_socket(private: RemoteDaemon) -> None:
    """Of two requests answered on a socket the link opened, one tells the machine the queue.

    Each looked, once it had given the link's lock up, whether the
    socket was new, and then marked it used: two that were answered
    one after the other both found it new, and both sent the queued
    cards.  The second request has its turn before each line of the
    first one in turn.
    """
    box = mach.add_and_introduce("box", private.url, PASSWORD).machine
    card = _ghost_card()
    step = 0
    while (sent := _lots_sent_to(box, card, step)) is not None:
        assert sent == 1, f"the queued cards were sent {sent} times (second request before {step})"
        step += 1
    assert step, "the first request was never held"
    assert _names_held_by(private)[1:] == ["ghost"]


def test_a_registry_that_is_full_takes_no_machine_more(
    private: RemoteDaemon, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cards, an add and an enrolment that the registry has no room for change nothing.

    Two machines fill the registry here.  Cards are registered all or
    none, and the card of a machine that is registered needs no room.
    The add is refused before the other machine is asked anything.
    A machine already registered can be refreshed without taking a
    new slot, but cannot be given another name.
    """
    monkeypatch.setattr(mach, "MAX_MACHINES", 2)
    first, second, third = (
        {**_ghost_card(), "name": name} for name in ("first", "second", "third")
    )
    assert mach.register_cards([first]) == ["first"]

    with pytest.raises(mach.MachineError) as cards:
        mach.register_cards([second, third])
    assert mach.register_cards([first, second]) == ["second"]
    with pytest.raises(mach.MachineError) as add:
        mach.add_and_introduce("box", private.url, PASSWORD)
    enrolment = {"card": third, "peers": [], "users": ["nobody-yet@example.com"], "owner": ""}
    with pytest.raises(mach.MachineError) as enrolled:
        machine_enrolment.admit(enrolment, _lets_in_too_early)

    full = "the machine registry is full (2 machines): remove a machine that is no longer used"
    assert [str(error.value) for error in (cards, add, enrolled)] == [full] * 3
    assert [machine.name for machine in mach.load_machines()] == ["first", "second"]
    assert held_by(private) == []

    mach.remove_and_tell("second")
    mach.add_and_introduce("box", private.url, PASSWORD)
    mach.add_and_introduce("box", private.url, PASSWORD)
    with pytest.raises(mach.MachineError, match="cannot be renamed"):
        mach.add_and_introduce("box-again", private.url, PASSWORD)
    assert [machine.name for machine in mach.load_machines()] == ["first", "box"]


def test_a_card_gets_no_name_that_means_this_machine() -> None:
    """A card named as this machine is, in any case, or by an address of it, gets a number.

    A task for a machine of such a name would run on this one.  So
    does a card named as this host may be in full (its short name, a
    dot and more): which of those names is this host's takes a lookup
    that may not answer when the card comes.  Its number goes behind
    the host name: with a number at its end the name could be this
    host's all the same.
    """
    here = mach.local_machine_name()
    names = ["LOCALHOST", "127.0.0.1", here.swapcase()]
    cards = [{**_ghost_card(), "name": name} for name in [*names, f"{here}.example.test"]]

    registered = mach.register_cards(cards)

    assert registered == [*(f"{name}-2" for name in names), f"{here}-2.example.test"]
    assert not any(mach.is_local_machine(machine.name) for machine in mach.load_machines())


@pytest.mark.parametrize("too_many", [False, True], ids=["no list", "too many cards"])
def test_an_introduction_that_is_no_list_of_cards_registers_nobody(
    too_many: bool, remote: RemoteDaemon,
) -> None:
    """Cards that come in something else than a list, or more of them than a machine takes."""
    box = mach.add_and_introduce("box", remote.url, PASSWORD).machine
    ghost = _ghost_card()
    cards: object = [ghost] + [{}] * mach.MAX_CARDS if too_many else {"ghost": ghost}
    introduce = {"type": "machineIntroduce", "cards": cards, **OWNERS}
    introduced = mach.link_for(box).request(introduce, "machineIntroduced")
    assert introduced["added"] == []
    assert introduced["error"] == "an introduction is a list of not too many cards"
    assert "ghost" not in _names_held_by(remote)


@pytest.mark.parametrize(
    "spread", ["all", [5], ["key"] * (mach.MAX_CARDS + 1)],
    ids=["no list", "a key that is no text", "too many keys"],
)
def test_an_introduction_to_tell_on_to_no_list_of_keys_registers_nobody(
    spread: object, remote: RemoteDaemon,
) -> None:
    """The machines that are told the cards as well are named by their keys, in a list."""
    box = mach.add_and_introduce("box", remote.url, PASSWORD).machine
    introduce = {"type": "machineIntroduce", "cards": [_ghost_card()], "spread": spread, **OWNERS}
    introduced = mach.link_for(box).request(introduce, "machineIntroduced")
    assert introduced["added"] == []
    assert introduced["error"] == "the machines to tell are a list of not too many keys"
    assert "ghost" not in _names_held_by(remote)


@pytest.mark.parametrize(("wrong", "error"), [
    ("second", "a machine's card is not an object"),
    ({"name": 5}, "a machine's card holds something that is not text"),
    ({"name": "n" * (mach.URL_MAX_CHARS + 1)}, "a field of a machine's card is too long"),
    ({"key": ""}, "a machine's card has no usable key"),
    ({"key": "no base64!"}, "a machine's card has no usable key"),
    ({"key": "AAAA" * (mach.KEY_MAX_CHARS // 4 + 1)}, "a machine's card has no usable key"),
    ({"cert": "no certificate"}, "a machine's card has no usable certificate"),
], ids=[
    "no object", "a name that is no text", "a name too long", "no key",
    "a key that is no base64", "a key too long", "no certificate",
])
def test_a_card_that_is_no_card_registers_none_of_its_introduction(
    wrong: str | dict[str, Any], error: str, remote: RemoteDaemon,
) -> None:
    """A machine takes an introduction whole or not at all, and says what is wrong with a card.

    The introduction is the card of a machine ``ghost`` and a second
    one: something that is no card, or the card of a machine
    ``second`` with the one field that *wrong* names made unusable.
    """
    box = mach.add_and_introduce("box", remote.url, PASSWORD).machine
    second = {**_ghost_card(), "name": "second", **wrong} if isinstance(wrong, dict) else wrong
    introduce = {"type": "machineIntroduce", "cards": [_ghost_card(), second], **OWNERS}
    introduced = mach.link_for(box).request(introduce, "machineIntroduced")
    assert (introduced["added"], introduced["error"].partition(":")[0]) == ([], error)
    assert not {"ghost", "second"}.intersection(_names_held_by(remote))


def test_an_entry_of_an_older_version_enrols_itself_at_its_first_use(private: RemoteDaemon) -> None:
    """An entry with a password and no key gets its key, and loses the password, when dialled."""
    _legacy_entry(private, PASSWORD)
    [older] = mach.load_machines()
    rows = mach.link_for(older).request(ASK_MACHINES, "machines")["machines"]

    text = mach.machines_file().read_text(encoding="utf-8")
    [box] = mach.load_machines()
    assert json.loads(text)["machines"] == [{"name": "box", "url": private.url, "key": box.key}]
    assert PASSWORD not in text
    assert [row["fingerprint"] for row in rows if row["local"]] == [box.fingerprint()]
    assert [entry["key"] for entry in held_by(private)] == [mach.own_card()["key"]]


def test_an_older_entry_with_a_wrong_password_says_so_and_stays(remote: RemoteDaemon) -> None:
    """The first use of such an entry fails with the reason and leaves the entry as it was."""
    written = _legacy_entry(remote, "not the password")
    [entry] = mach.load_machines()
    with pytest.raises(mach.MachineError) as refused:
        mach.link_for(entry).request(ASK_MACHINES, "machines")
    assert "was added by an older version and could not be enrolled" in str(refused.value)
    assert "rejected the password" in str(refused.value)
    registry = json.loads(mach.machines_file().read_text(encoding="utf-8"))
    assert registry["machines"] == [written]


def test_an_older_entry_whose_enrolment_cannot_be_written_stays_as_it_was(
    private: RemoteDaemon,
) -> None:
    """An enrolment the registry write fails for fails the link, which keeps the keyless entry.

    The hosts file is a directory, so the write that would register
    the enrolled entry fails with an ``OSError``: the request fails as
    a failed enrolment, and the link answers for the entry the
    registry still holds, not for the key it was never written with.
    """
    written = _legacy_entry(private, PASSWORD)
    [older] = mach.load_machines()
    hosts = mach.machine_home() / mach.HOSTS_FILE
    hosts.unlink(missing_ok=True)
    hosts.mkdir()
    try:
        link = mach.link_for(older)
        with pytest.raises(mach.MachineError, match="could not be enrolled"):
            link.request(ASK_MACHINES, "machines")
        assert link.machine == older
        assert mach.link_for(older) is link
    finally:
        hosts.rmdir()
    registry = json.loads(mach.machines_file().read_text(encoding="utf-8"))
    assert registry["machines"] == [written]


def test_an_older_entry_enrols_when_the_stale_pin_of_its_other_name_cannot_go(
    private: RemoteDaemon,
) -> None:
    """The pin of the daemon's other name is left behind; the enrolment that replaced it stands.

    The daemon is registered keyed as ``alias`` and keyless as
    ``box``.  Enrolling ``box`` writes the registry with ``box`` keyed
    in place of ``alias``; ``alias.pem`` is a directory, so its removal
    after that write fails.  The link answers for the published entry.
    """
    alias = mach.add_and_introduce("alias", private.url, PASSWORD).machine
    keyless = {"name": "box", "url": private.url, "password": PASSWORD}
    registry = json.loads(mach.machines_file().read_text(encoding="utf-8"))
    registry["machines"].append(keyless)
    mach.machines_file().write_text(json.dumps(registry), encoding="utf-8")
    mach.Machine("box").cert_file().write_text(mach.pin_certificate(private.url), encoding="utf-8")
    stale = alias.cert_file()
    stale.unlink()
    stale.mkdir()
    try:
        older = next(m for m in mach.load_machines() if m.name == "box")
        link = mach.link_for(older)
        link.request(ASK_MACHINES, "machines")
        [box] = mach.load_machines()
        assert (box.name, box.key) == ("box", alias.key)
        assert link.machine == box
        assert mach.link_for(box) is link
    finally:
        stale.rmdir()


def test_an_entry_whose_key_is_no_key_is_not_dialled(relay: Relay) -> None:
    """A registered key that is no key fails the link before it dials; the entry stays."""
    written = {"name": "box", "url": relay.url, "key": "no base64!"}
    mach.machines_file().write_text(json.dumps({"machines": [written]}), encoding="utf-8")
    [entry] = mach.load_machines()

    refusal = _refusal(entry)

    assert refusal == (
        f"box ({relay.url}) has no usable key in the registry: remove it and add it again"
    )
    registry = json.loads(mach.machines_file().read_text(encoding="utf-8"))
    assert registry["machines"] == [written]
    assert relay.passages == []


def test_a_machine_without_a_usable_key_of_its_own_adds_and_dials_no_machine(
    remote: RemoteDaemon,
) -> None:
    """While its own key is unusable a machine says so and opens no link; then it does again."""
    box = mach.add_and_introduce("box", remote.url, PASSWORD).machine
    with _unusable_key(mach.machine_home()):
        assert mach.own_fingerprint() == ""
        with pytest.raises(mach.MachineError, match=NO_OWN_KEY):
            mach.add_and_introduce("other", remote.url, PASSWORD)
        refusal = _refusal(box)
    assert refusal.startswith(f"box ({remote.url}): {NO_OWN_KEY}")
    assert mach.load_machines() == [box]

    mach.close_links()  # the next request dials: no socket from before the damage answers it
    assert mach.link_for(box).request(ASK_MACHINES, "machines")["machines"]


def test_a_daemon_without_a_usable_key_of_its_own_refuses_a_registered_machine(
    private: RemoteDaemon,
) -> None:
    """A daemon whose key became unusable while it ran answers no hello.

    The dialling machine is told where the fault is; why is in that
    daemon's log alone, as the peer has proved nothing by then.
    """
    box = mach.add_and_introduce("box", private.url, PASSWORD).machine
    with _unusable_key(private.home):
        refusal = _refusal(box)
    assert refusal == (
        f"box ({private.url}) refused the link: "
        "the daemon there has no usable key for machine links: its log says why"
    )
    log = (private.home / _STDERR_FILE).read_text(encoding="utf-8", errors="replace")
    assert NO_OWN_KEY in log

    mach.close_links()  # the next request dials: no socket from before the damage answers it
    assert mach.link_for(box).request(ASK_MACHINES, "machines")["machines"]


def test_a_daemon_without_a_remote_password_takes_no_machine_by_url(tmp_path: Path) -> None:
    """Such a daemon refuses the add with the reason, whatever password is tried."""
    with _daemon(tmp_path / "home", password="") as daemon:
        with pytest.raises(mach.MachineError, match="no remote password is set there"):
            mach.add_and_introduce("box", daemon.url, PASSWORD)
        assert held_by(daemon) == []
    assert mach.load_machines() == []


@pytest.mark.parametrize("enrol", [True, False], ids=["to be enrolled", "a registered key"])
def test_a_daemon_for_local_clients_only_takes_no_machine_link(
    enrol: bool, local_only: Path,
) -> None:
    """Such a daemon refuses every hello: one that asks to be enrolled, a registered machine's."""
    key = pqc.new_sign_key()
    if not enrol:
        known = {**_ghost_card(), "key": machine_channel.encoded(key.public)}
        assert mach.register_cards([known]) == ["ghost"]
    hello, _kem = machine_channel.new_hello("ghost", key.public, enrol)
    with _connection_to(local_only) as client:
        client.send(json.dumps({"type": "auth", "machine": hello.fields()}))
        answered = _until_closed(client)
    assert answered == [
        {"type": "machine_refused", "reason": "This daemon accepts local clients only."},
    ]


@pytest.mark.parametrize("token", [False, True], ids=["password", "local token"])
def test_a_page_cannot_send_what_only_a_linked_machine_may(
    token: bool, remote: RemoteDaemon,
) -> None:
    """``machineIntroduce`` and ``machineForget`` are refused to a client that is no link."""
    introduce = {"type": "machineIntroduce", "cards": [_ghost_card()]}
    introduced = _asked_by_a_page(remote, token, introduce, "machineIntroduced")
    forgotten = _asked_by_a_page(remote, token, {"type": "machineForget"}, "machineForgotten")
    assert (introduced["added"], introduced["error"]) == ([], LINKS_ONLY)
    assert (forgotten["name"], forgotten["error"]) == ("", LINKS_ONLY)
    assert "ghost" not in _names_held_by(remote)
