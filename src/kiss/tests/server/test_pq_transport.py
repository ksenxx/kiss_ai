# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The daemon's transport and sign-in cryptography, on real sockets and files.

* TLS: the listener's context (``web_server._create_ssl_context``) refuses
  TLS 1.2 and a first-party client context refuses a TLS 1.2 server; a
  TLS 1.3 handshake between the two reports its suite and its key-exchange
  group, which is read from the ServerHello (``ssl`` cannot tell it before
  Python 3.15).
* Certificates: new ones are ECDSA P-384 signed with SHA-384; a P-256
  chain of an earlier version still loads, serves and is kept.
* Session tokens: a session kept under the SHA-256 of its token still
  signs in and is kept under the SHA-384 from then on.
* The tunnel server's signed answers (``kiss.server.relay_key``): the
  vectors of ``src/kiss/relay/testdata`` verify, a relay's key is pinned at
  its first use and required from then on, and every tampered answer is
  refused.  The tunnel server of these cases is a stand-in on loopback
  that signs with a real ML-DSA-87 key, because only a stand-in answers
  wrongly on demand.  One case runs the tunnel server itself and its
  client, built from this tree (:mod:`kiss.tests.server.real_relay`): what
  they sign is what the daemon verifies.

Not reachable here: the branch of ``tls_certs.apply_tls_policy`` that
names the groups runs only where ``ssl.SSLContext`` has ``set_groups``
(Python 3.15); on such an interpreter the handshake test asserts the
ML-KEM-1024 group.  ``relay_key._verified``'s ``pqc.Unavailable`` branch
needs a ``cryptography`` without ML-DSA-87, which this project does not
install.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import http.server
import json
import socket
import ssl
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from kiss.agents.sorcar import local_endpoint
from kiss.core import pqc, tls_certs
from kiss.server import relay_key, tunnel_backends, users, visitor_login, web_server
from kiss.tests.conftest import IS_WINDOWS
from kiss.tests.server.identity_provider import Person
from kiss.tests.server.real_relay import (  # noqa: F401  (the two fixtures of the real relay)
    START_SECONDS,
    RealRelay,
    relay_binary,
    tunnel_server,
)
from kiss.tests.server.users_harness import GUEST, OWNER

TOKEN = "kr_tenant-token"
VECTORS = Path(__file__).parents[2] / "relay" / "testdata"
GROUPS = {
    0x0017: "secp256r1", 0x0018: "secp384r1", 0x001D: "x25519", 0x0202: "MLKEM1024",
    0x11EC: "X25519MLKEM768", 0x11ED: "SecP384r1MLKEM1024",
}
"""The key-exchange groups a handshake here can end with, by their TLS code point."""


# ---------------------------------------------------------------------------
# TLS
# ---------------------------------------------------------------------------


def _serve_tls(listener: socket.socket, ctx: ssl.SSLContext) -> None:
    """Shake hands with every client of *listener* until it is closed."""
    while True:
        try:
            conn, _ = listener.accept()
        except OSError:
            return
        with conn:
            try:
                with ctx.wrap_socket(conn, server_side=True) as tls:
                    tls.recv(1)
            except OSError:  # the client was refused, or hung up
                pass


class _TlsServers:
    """TLS servers on loopback, one per context served."""

    def __init__(self) -> None:
        self.listeners: list[socket.socket] = []

    def serve(self, ctx: ssl.SSLContext) -> tuple[str, int]:
        """Serve *ctx* on a port of its own and return the address."""
        listener = socket.create_server(("127.0.0.1", 0))
        self.listeners.append(listener)
        threading.Thread(target=_serve_tls, args=(listener, ctx), daemon=True).start()
        return cast(tuple[str, int], listener.getsockname())


@pytest.fixture
def tls_servers() -> Iterator[_TlsServers]:
    """Yield the TLS servers of one test; they are closed after it."""
    servers = _TlsServers()
    yield servers
    for listener in servers.listeners:
        listener.close()


def _number(data: bytes, at: int) -> int:
    """Return the two-byte number at *at* in *data*."""
    return int.from_bytes(data[at : at + 2], "big")


def _server_group(hello: bytes) -> str:
    """Return the group a server chose: the ``key_share`` of the ServerHello *hello* begins with."""
    at = 5 + 4 + 2 + 32  # record header, handshake header, version, random
    at += 1 + hello[at]  # session id
    at += 2 + 1  # cipher suite, compression
    end = at + 2 + _number(hello, at)
    at += 2
    while at < end:
        if _number(hello, at) == 51:  # key_share
            code = _number(hello, at + 4)
            return GROUPS.get(code, hex(code))
        at += 4 + _number(hello, at + 2)
    return ""


def _handshake(address: tuple[str, int], ctx: ssl.SSLContext) -> tuple[str, str, str]:
    """Shake hands with the server at *address*; return the version, the suite and the group."""
    incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
    tls = ctx.wrap_bio(incoming, outgoing, server_hostname="localhost")
    received = b""
    with socket.create_connection(address, timeout=10) as raw:
        while True:
            try:
                tls.do_handshake()
                break
            except ssl.SSLWantReadError:
                raw.sendall(outgoing.read())
                data = raw.recv(65536)
                if not data:
                    raise ConnectionError("the server hung up during the handshake") from None
                received += data
                incoming.write(data)
        raw.sendall(outgoing.read())
    suite = tls.cipher()
    assert suite is not None
    return str(tls.version()), suite[0], _server_group(received)


def _client(endpoint_ca: Path) -> ssl.SSLContext:
    """Return the context a local client of the daemon uses, trusting *endpoint_ca*."""
    endpoint = local_endpoint.LocalEndpoint("wss://localhost:1", "t", str(endpoint_ca), 0)
    ctx = local_endpoint.client_ssl_context(endpoint)
    assert ctx is not None
    return ctx


def test_the_listener_speaks_tls_1_3_only_and_reports_what_it_negotiates(
    tmp_path: Path, tls_servers: _TlsServers, capsys: pytest.CaptureFixture[str],
) -> None:
    cert, key = tls_certs.ensure_local_tls_pair(tmp_path)
    ca = tmp_path / tls_certs.CA_CERT_FILE
    listener = tls_servers.serve(web_server._create_ssl_context(str(cert), str(key)))

    version, suite, group = _handshake(listener, _client(ca))
    with capsys.disabled():
        print(f"\nlistener <-> local client: {version}, {suite}, {group} ({ssl.OPENSSL_VERSION})")
    assert (version, suite) == ("TLSv1.3", "TLS_AES_256_GCM_SHA384")
    assert group in GROUPS.values()
    if hasattr(ssl.SSLContext, "set_groups") and ssl.OPENSSL_VERSION_INFO >= (3, 5):
        assert group == "MLKEM1024"  # the preference is built only where ssl can name a group

    old_client = ssl.create_default_context(cafile=str(ca))
    old_client.maximum_version = ssl.TLSVersion.TLSv1_2
    with pytest.raises(ssl.SSLError, match="(?i)protocol.version"):
        _handshake(listener, old_client)

    old_server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    old_server.load_cert_chain(str(cert), str(key))
    old_server.maximum_version = ssl.TLSVersion.TLSv1_2
    with pytest.raises(ssl.SSLError):
        _handshake(tls_servers.serve(old_server), _client(ca))
    # Still up for a client that speaks TLS 1.3 after the refusals.
    assert _handshake(listener, _client(ca))[0] == "TLSv1.3"


def _curve_and_hash(path: Path) -> tuple[str, str]:
    """Return the curve of the certificate's key and the hash it was signed with."""
    cert = x509.load_pem_x509_certificate(path.read_bytes())
    public, signed_with = cert.public_key(), cert.signature_hash_algorithm
    assert isinstance(public, ec.EllipticCurvePublicKey) and signed_with is not None
    return public.curve.name, signed_with.name


def _write_p256_chain(tls_dir: Path) -> None:
    """Write the CA and the server certificate an earlier version made: P-256, SHA-256."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Old Local CA")])
    now = tls_certs._now()
    ca = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name)
        .public_key(key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=365))
        .not_valid_after(now + datetime.timedelta(days=3285))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True, content_commitment=False, key_encipherment=False,
                data_encipherment=False, key_agreement=False, key_cert_sign=True,
                crl_sign=True, encipher_only=False, decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .sign(key, hashes.SHA256())
    )
    tls_dir.mkdir(parents=True, exist_ok=True)
    (tls_dir / tls_certs.CA_KEY_FILE).write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
    ))
    (tls_dir / tls_certs.CA_CERT_FILE).write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    dns_names, ips = tls_certs.server_cert_names([])
    san = x509.SubjectAlternativeName(
        [x509.DNSName(n) for n in dns_names] + [x509.IPAddress(ip) for ip in ips],
    )
    tls_certs.issue_leaf(
        tls_dir / tls_certs.SERVER_CERT_FILE, tls_dir / tls_certs.SERVER_KEY_FILE, ca, key,
        ec.generate_private_key(ec.SECP256R1()), "localhost", ExtendedKeyUsageOID.SERVER_AUTH, san,
    )


def test_new_certificates_are_p384_and_a_p256_chain_still_serves(
    tmp_path: Path, tls_servers: _TlsServers,
) -> None:
    new = tmp_path / "new"
    tls_certs.ensure_local_tls_pair(new)
    tls_certs.ensure_local_client_pair(new)
    for name in (tls_certs.CA_CERT_FILE, tls_certs.SERVER_CERT_FILE, tls_certs.CLIENT_CERT_FILE):
        assert _curve_and_hash(new / name) == ("secp384r1", "sha384"), name

    old = tmp_path / "old"
    _write_p256_chain(old)
    ca, leaf = old / tls_certs.CA_CERT_FILE, old / tls_certs.SERVER_CERT_FILE
    kept = ca.read_bytes(), leaf.read_bytes()
    cert, key = tls_certs.ensure_local_tls_pair(old)
    assert (ca.read_bytes(), leaf.read_bytes()) == kept  # not replaced eagerly
    assert _curve_and_hash(leaf) == ("secp256r1", "sha256")
    listener = tls_servers.serve(web_server._create_ssl_context(str(cert), str(key)))
    assert _handshake(listener, _client(ca))[0] == "TLSv1.3"

    # The next renewal (a new LAN address) makes a P-384 key; the CA that
    # browsers and machines trust stays, and signs with the hash of its curve.
    cert, key = tls_certs.ensure_local_tls_pair(old, ["10.20.30.40"])
    assert ca.read_bytes() == kept[0]
    assert _curve_and_hash(leaf) == ("secp384r1", "sha256")
    listener = tls_servers.serve(web_server._create_ssl_context(str(cert), str(key)))
    assert _handshake(listener, _client(ca))[0] == "TLSv1.3"


# ---------------------------------------------------------------------------
# Session tokens
# ---------------------------------------------------------------------------


def test_a_sha256_session_still_signs_in_and_is_kept_under_sha384(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    roster = users.Users()
    roster.set_allowed([GUEST])
    token, other = "token-of-an-earlier-version", roster.issue_token(GUEST)
    stored = json.loads(users._users_path().read_text())
    old_digest = hashlib.sha256(token.encode()).hexdigest()
    stored["sessions"] = {old_digest: GUEST, **stored["sessions"]}
    users._users_path().write_text(json.dumps(stored))

    roster = users.Users()  # a daemon started on the file of the earlier version
    digest = roster.session_digest(token)
    assert digest == pqc.digest(token.encode()) and len(digest) == 96
    assert roster.session_user(digest) == GUEST
    sessions = json.loads(users._users_path().read_text())["sessions"]
    assert list(sessions) == [digest, users.token_digest(other)]  # rewritten, in its place
    assert roster.session_digest(token) == digest  # and found under the new digest from now on
    assert roster.session_digest("never issued") == ""
    assert users.Users().session_user(old_digest) == ""


# ---------------------------------------------------------------------------
# The tunnel server's signed answers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["relay-signed-answer.json", "pqc-signed-answer.json"])
def test_the_vectors_of_the_relay_verify(name: str) -> None:
    vector = json.loads((VECTORS / name).read_text("utf-8"))
    fields = (vector[key] for key in (
        "route", "login_id", "email", "provider", "owner", "token", "issued_at",
    ))
    assert relay_key.answer_message(*fields) == base64.b64decode(vector["message"])
    assert vector["context"].encode() == relay_key.CONTEXT
    pin = relay_key.Pin(base64.b64decode(vector["public_key"]), "")
    answer = {**vector, "sig": vector["signature"]}
    asked = (vector["route"], vector["login_id"], vector["token"])
    assert relay_key.signed(pin, *asked, answer)
    assert not relay_key.signed(pin, vector["route"], "another-login", vector["token"], answer)
    assert not relay_key.signed(pin, vector["route"], vector["login_id"], "another-token", answer)
    visit = vector["route"] == relay_key.VISIT_ROUTE
    for changed in (
        {"email": "mallory@example.com"}, {"provider": "github"}, {"issued_at": 1}, {"sig": "!"},
        {"issued_at": True}, {"email": "\ud800"}, {"sig": None},
        {"owner": not vector["owner"]} if visit else {"email": 7},
    ):
        assert not relay_key.signed(pin, *asked, {**answer, **changed}), changed
    assert not relay_key.signed(relay_key.Pin(pqc.new_sign_key().public, ""), *asked, answer)


class _Handler(http.server.BaseHTTPRequestHandler):
    """Answer the key route and the visitor API as the relay is scripted to."""

    def do_GET(self) -> None:  # noqa: N802
        """Give the relay's key, or what a relay without one answers."""
        relay = cast(_Relay, self.server)
        relay.asked.append(f"GET {self.path}")
        relay.proceed.wait()
        if relay.key is None or self.path != relay_key.KEY_ROUTE:
            self._answer(relay.no_route, b"404 page not found\n")
        elif relay.key_answer is not None:
            self._answer(*relay.key_answer)
        else:
            key = base64.b64encode(relay.key.public).decode()
            self._answer(200, json.dumps({"alg": relay_key.ALGORITHM, "key": key}).encode())

    def do_POST(self) -> None:  # noqa: N802
        """Start a sign-in, or say who approved one."""
        relay = cast(_Relay, self.server)
        relay.asked.append(f"POST {self.path}")
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/visit/start":
            relay.started += not relay.same_login_id
            body = {
                "login_id": f"login-{relay.started}", "user_code": "WDJB-MJHT", "interval": 1,
                "verification_uri": "https://idp.example.test/activate",
                "expires_in": relay.lifetime,
            }
        else:
            token = self.headers["Authorization"].removeprefix("Bearer ")
            body = relay.approval(asked["login_id"], token)
        self._answer(200, json.dumps(body).encode())

    def _answer(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the test output free of the request log."""


class _Relay(http.server.ThreadingHTTPServer):
    """The tunnel server on loopback: its key route and its visitor API.

    Attributes:
        url: Its ``http://`` origin.
        key: The key it gives out; ``None`` for a relay without the route.
        signer: The key it signs its answers with; ``None`` to sign nothing.
        no_route: The status of a route it does not have.
        key_answer: The status and body it answers the key route with instead of its key.
        proceed: Cleared to hold every answer of the key route back until it is set again.
        lifetime: The seconds a sign-in it starts stays open.
        account: The e-mail that approves every sign-in, and whether it is the owner's.
        signed_login: The login id it signs for instead of the one asked about.
        clock: Seconds its clock is ahead of this machine's.
        changed: Fields it changes in, or (``None``) leaves out of, an answer after signing.
        same_login_id: Whether a start is answered with the login id of the one before.
        asked: Every request, as ``METHOD path``.
    """

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self.server_address[1]}"
        self.key: pqc.SignKey | None = pqc.new_sign_key()
        self.signer: pqc.SignKey | None = self.key
        self.no_route = 404
        self.key_answer: tuple[int, bytes] | None = None
        self.proceed = threading.Event()
        self.proceed.set()
        self.lifetime = 600
        self.account: tuple[str, bool] = (GUEST, False)
        self.signed_login = ""
        self.clock = 0
        self.changed: dict[str, Any] = {}
        self.same_login_id = False
        self.started = 0
        self.asked: list[str] = []

    def approval(self, login_id: str, token: str) -> dict[str, Any]:
        """Return the answer to a poll about *login_id* that carried *token*."""
        email, owner = self.account
        body: dict[str, Any] = {"email": email, "provider": "google", "owner": owner}
        if self.signer is not None:
            issued_at = int(time.time()) + self.clock
            message = relay_key.answer_message(
                relay_key.VISIT_ROUTE, self.signed_login or login_id, email, "google", owner,
                token, issued_at,
            )
            signature = pqc.sign(self.signer, message, relay_key.CONTEXT)
            body |= {"issued_at": issued_at, "sig": base64.b64encode(signature).decode()}
        body |= self.changed
        return {name: value for name, value in body.items() if value is not None}


def _save_login(relay: str, **more: Any) -> None:
    """Save a login at *relay* as its client does, with *more* fields."""
    path = tunnel_backends.saved_login_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    login = {"relay": relay, "name": "box", "token": TOKEN, "email": OWNER, "provider": "google"}
    path.write_text(json.dumps(login | more))


@pytest.fixture
def relay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Relay]:
    """Yield a signing relay that this machine, in a home of its own, is signed in to."""
    served = _Relay()
    threading.Thread(target=served.serve_forever, daemon=True).start()
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    monkeypatch.setenv("KISS_RELAY_URL", served.url)
    _save_login(served.url)
    yield served
    served.shutdown()
    served.server_close()


_addresses = iter(range(1, 250))


def _start(logins: visitor_login.VisitorLogins) -> dict[str, Any]:
    """Start a sign-in from an address of its own and return what its visitor is told."""
    status, started = logins.start(f"203.0.113.{next(_addresses)}", "okta")
    assert status == 200, started
    return started


def _sign_in(logins: visitor_login.VisitorLogins) -> dict[str, Any]:
    """Start a sign-in from an address of its own and return its first poll."""
    return logins.poll(_start(logins)["ticket"])


def test_a_relay_s_key_is_pinned_at_first_use_and_required_from_then_on(relay: _Relay) -> None:
    logins = visitor_login.VisitorLogins()
    assert relay_key.pinned(relay.url) is None
    assert _sign_in(logins) == {"status": "ok", "user": GUEST, "owner": False}
    assert relay.key is not None
    pin = relay_key.pinned(relay.url)
    assert pin is not None and pin.key == relay.key.public
    assert IS_WINDOWS or relay_key.pins_path().stat().st_mode & 0o777 == 0o600
    # The unsigned login made before the pin stays believed, for its account only.
    assert tunnel_backends.account() == OWNER
    _save_login(relay.url, email="mallory@example.com")
    assert tunnel_backends.account() == ""
    assert not relay_key.vouched(pin, {"token": ""})  # nor is a login without a token
    _save_login(relay.url)
    assert tunnel_backends.account() == OWNER

    relay.account = (OWNER, True)
    assert _sign_in(logins) == {"status": "ok", "user": OWNER, "owner": True}
    assert relay.asked.count(f"GET {relay_key.KEY_ROUTE}") == 1  # asked once, then pinned

    # Whatever the relay serves later, the pin decides: another key is another relay.
    relay.key = relay.signer = pqc.new_sign_key()
    assert _sign_in(logins) == {"status": "error", "error": visitor_login._UNSIGNED}
    assert relay_key.pinned(relay.url) == pin
    # The owner accepts the relay's new key by deleting the pin: the next use pins again.
    relay_key.pins_path().unlink()
    assert _sign_in(logins)["status"] == "ok"
    assert relay_key.pinned(relay.url) == relay_key.Pin(relay.key.public, pin.login)


def test_a_pin_that_was_exchanged_for_another_key_refuses_the_relay_s_answers(
    relay: _Relay,
) -> None:
    logins = visitor_login.VisitorLogins()
    assert _sign_in(logins)["status"] == "ok"
    path = relay_key.pins_path()
    pins = json.loads(path.read_text())
    pins[relay.url]["key"] = base64.b64encode(pqc.new_sign_key().public).decode()
    path.write_text(json.dumps(pins))
    assert tunnel_backends.account() == OWNER  # the pin still names the login of before it
    assert _sign_in(logins) == {"status": "error", "error": visitor_login._UNSIGNED}


@pytest.mark.parametrize("script", [
    {"signer": None},  # a relay that stopped signing
    {"signed_login": "login-0"},  # the answer of another login, played again
    {"changed": {"owner": None}},  # no word on whose account it is
    {"changed": {"owner": True}},  # a guest's approval turned into the owner's
    {"changed": {"email": OWNER}},
    {"changed": {"sig": None}},
    {"changed": {"issued_at": None}},
], ids=str)
def test_a_tampered_answer_of_a_pinned_relay_is_refused(
    relay: _Relay, script: dict[str, Any],
) -> None:
    logins = visitor_login.VisitorLogins()
    assert _sign_in(logins)["status"] == "ok"
    for name, value in script.items():
        setattr(relay, name, value)
    refused = _sign_in(logins)
    assert refused["status"] == "error" and "signature" in refused["error"], refused


def test_an_answer_of_another_time_and_a_login_id_given_twice_are_refused(relay: _Relay) -> None:
    logins = visitor_login.VisitorLogins()
    relay.clock = -3600
    stale = _sign_in(logins)
    assert stale == {"status": "error", "error": visitor_login._STALE}
    relay.clock = 3600
    assert _sign_in(logins)["status"] == "error"
    relay.clock = relay_key.CLOCK_ALLOWANCE_SECONDS - 60  # two clocks may differ this much
    assert _sign_in(logins)["status"] == "ok"

    # A sign-in named as the one before it: the answer may be that one's, played again.
    relay.same_login_id = True
    assert _sign_in(logins) == stale


def test_a_login_id_counts_again_once_no_answer_about_it_passes_for_a_new_one(
    relay: _Relay, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The allowance for two clocks that differ is shortened, as test_visitor_login.py
    # shortens its windows: the name is kept for the sign-in's life and twice the allowance.
    monkeypatch.setattr(relay_key, "CLOCK_ALLOWANCE_SECONDS", 1)
    relay.lifetime, relay.same_login_id = 2, True
    logins = visitor_login.VisitorLogins()
    assert _sign_in(logins)["status"] == "ok"
    assert _sign_in(logins) == {"status": "error", "error": visitor_login._STALE}
    time.sleep(relay.lifetime + 2 * relay_key.CLOCK_ALLOWANCE_SECONDS + 0.2)
    assert _sign_in(logins)["status"] == "ok"


def test_the_question_for_the_key_is_one_of_the_calls_in_flight(relay: _Relay) -> None:
    calls, asked_for_key = visitor_login.RELAY_CALLS, f"GET {relay_key.KEY_ROUTE}"
    logins = visitor_login.VisitorLogins()
    tickets = [_start(logins)["ticket"] for _ in range(calls + 1)]
    relay.proceed.clear()  # the relay keeps everyone who asks for its key waiting
    with ThreadPoolExecutor(calls) as pool:
        waiting = [pool.submit(logins.poll, ticket) for ticket in tickets[:calls]]
        try:
            ends = time.monotonic() + START_SECONDS
            while relay.asked.count(asked_for_key) < calls:
                assert time.monotonic() < ends, "the key was not asked for in time"
                time.sleep(0.01)
            # Every call the daemon may have in flight is one: this sign-in asks later.
            assert logins.poll(tickets[calls]) == {"status": "pending"}
            assert relay.asked.count(asked_for_key) == calls
        finally:
            relay.proceed.set()
        assert [poll.result()["status"] for poll in waiting] == ["ok"] * calls
    pin = relay_key.pinned(relay.url)
    assert relay.key is not None and pin is not None and pin.key == relay.key.public


@pytest.mark.parametrize("content", [
    "not json", "[]", '{"RELAY": 7}', '{"RELAY": {"alg": "ML-DSA-87", "key": "AAAA"}}',
    '{"RELAY": {"alg": "ML-DSA-87", "key": "?"}}', '{"RELAY": {"alg": "ML-DSA-65", "key": "KEY"}}',
    '{"RELAY": {"alg": "ML-DSA-87", "key": "OTHER"}}', None,
    pytest.param("", id="cut to nothing"), pytest.param(" \n", id="blank"),
], ids=str)
def test_a_pin_file_that_changed_under_the_daemon_refuses_the_relay(
    relay: _Relay, content: str | None,
) -> None:
    logins = visitor_login.VisitorLogins()
    roster = users.Users()
    assert _sign_in(logins)["status"] == "ok"
    assert relay.key is not None and roster.owner() == OWNER
    open_sign_in = _start(logins)
    path = relay_key.pins_path()
    if content is None:  # unreadable: a directory where the file was
        path.unlink()
        path.mkdir()
    else:
        other = base64.b64encode(pqc.new_sign_key().public).decode()
        mine = base64.b64encode(relay.key.public).decode()
        path.write_text(
            content.replace("RELAY", relay.url).replace("OTHER", other).replace("KEY", mine)
        )
    # The saved login was believed on the word of the pin: it is not any more, and says why.
    # The daemon, which reads who the owner is once per revision of the files, follows.
    assert (tunnel_backends.account(), roster.owner()) == ("", "")
    assert "did not sign" in tunnel_backends.settings_status()["loginError"]
    # So no visitor's sign-in goes on, and none starts.
    asked = len(relay.asked)
    assert logins.poll(open_sign_in["ticket"]) == {
        "status": "expired", "error": visitor_login._ENDED,
    }
    status, refused = logins.start("203.0.113.250")
    assert status == 403 and "Nobody is signed in" in refused["error"]
    # The relay is not asked for a key again, and nothing is pinned over what is there:
    # not at the next use, nor by a use that had asked before the file changed.
    left = relay_key.pinned(relay.url)
    assert left is not None and left.key != relay.key.public
    assert relay_key.learn(relay.url) == left
    assert relay_key._pin(relay.url, relay.key.public, "") == left
    assert relay_key.pinned(relay.url) == left and len(relay.asked) == asked


@pytest.mark.parametrize("no_route", [404, 405, 501])
def test_an_older_relay_is_believed_until_a_key_is_pinned(relay: _Relay, no_route: int) -> None:
    key, relay.key, relay.signer, relay.no_route = relay.key, None, None, no_route
    relay.account, relay.changed = (OWNER, True), {"owner": None}  # it names no owner
    relay.same_login_id = True  # what it says is read as before, whatever it names a sign-in
    logins = visitor_login.VisitorLogins()
    assert _sign_in(logins) == {"status": "ok", "user": OWNER, "owner": True}
    assert _sign_in(logins) == {"status": "ok", "user": OWNER, "owner": True}
    assert not relay_key.pins_path().exists()
    assert relay.asked.count(f"GET {relay_key.KEY_ROUTE}") == 2  # once per sign-in

    relay.key = relay.signer = key  # the relay is replaced by one that signs
    relay.changed, relay.same_login_id = {}, False
    assert _sign_in(logins) == {"status": "ok", "user": OWNER, "owner": True}
    assert relay_key.pinned(relay.url) is not None
    relay.signer = None
    assert _sign_in(logins)["status"] == "error"  # unsigned is over for this relay


@pytest.mark.parametrize("key_answer", [
    (500, b""), (200, b"<html>"), (200, b'{"alg": "ML-DSA-87", "key": "AAAA"}'), (403, b"{}"),
    # Named: its ``str`` is 100,011 characters long, and pytest puts the id of the running
    # test into ``PYTEST_CURRENT_TEST``, which Windows refuses over 32,767 characters.
    pytest.param((200, b"[" * 100_000), id="(200, b'[' * 100_000)"),
], ids=str)
def test_a_relay_that_does_not_say_whether_it_signs_is_asked_again(
    relay: _Relay, key_answer: tuple[int, bytes],
) -> None:
    relay.key_answer = key_answer
    logins = visitor_login.VisitorLogins()
    assert _sign_in(logins) == {"status": "pending"}
    assert "POST /v1/visit/poll" not in relay.asked  # the approval is not spent on it
    assert relay_key.pinned(relay.url) is None
    with pytest.raises(OSError, match="cannot be asked"):
        relay_key.learn("http://127.0.0.1:1/a b")  # no URL to ask


def _evidence(key: pqc.SignKey, email: str = OWNER) -> dict[str, Any]:
    """Return what the relay's client saves of a login answer that *key* signed for *email*."""
    message = relay_key.answer_message(
        relay_key.LOGIN_ROUTE, "kl_1", email, "google", True, TOKEN, 1796500000,
    )
    signature = base64.b64encode(pqc.sign(key, message, relay_key.CONTEXT)).decode()
    return {"login_id": "kl_1", "issued_at": 1796500000, "sig": signature}


def test_a_saved_login_needs_the_signature_of_the_pinned_relay(relay: _Relay) -> None:
    assert relay.key is not None
    assert relay_key.learn(relay.url) == relay_key.Pin(relay.key.public, "")
    assert tunnel_backends.account() == "" and tunnel_backends.relay_token() == ("", "")
    assert relay.url in tunnel_backends.settings_status()["loginError"]

    _save_login(relay.url, **_evidence(relay.key))
    assert tunnel_backends.account() == OWNER
    assert tunnel_backends.relay_token() == (relay.url, TOKEN)
    assert tunnel_backends.settings_status()["loginError"] == ""
    for forged in (
        _evidence(pqc.new_sign_key()), _evidence(relay.key, "mallory@example.com"),
        _evidence(relay.key) | {"login_id": 7}, {"token": 7},
    ):
        _save_login(relay.url, **forged)
        assert tunnel_backends.account() == "", forged
    # A relay that is not pinned is believed as before.
    _save_login("https://other.example.test")
    assert tunnel_backends._saved_login()["email"] == OWNER


def test_a_signed_login_is_believed_until_its_relay_can_be_asked_for_the_key(
    relay: _Relay, caplog: pytest.LogCaptureFixture,
) -> None:
    _save_login(relay.url, **_evidence(pqc.new_sign_key()))  # signed, by a key that is not its
    relay.key_answer = (503, b"")
    assert tunnel_backends._unproven_at_login() == ""
    assert "it is asked again when a visitor signs in" in caplog.text
    assert tunnel_backends.account() == OWNER and relay_key.pinned(relay.url) is None
    relay.key_answer = None  # the relay answers again: its key is pinned, and did not sign this
    assert "did not sign" in tunnel_backends._unproven_at_login()
    assert tunnel_backends.account() == ""


# ---------------------------------------------------------------------------
# The tunnel server itself
# ---------------------------------------------------------------------------


def _visit(
    logins: visitor_login.VisitorLogins, server: RealRelay, person: Person,
) -> dict[str, Any]:
    """Sign *person* in as a visitor of this machine at *server*; return how that ended."""
    assert server.issuer is not None
    started = _start(logins)
    server.issuer.approve(started["code"], person)
    ends = time.monotonic() + START_SECONDS
    while (told := logins.poll(started["ticket"]))["status"] == "pending":
        assert time.monotonic() < ends, "the sign-in did not end in time"
        time.sleep(0.1)
    return told


def _log_in_again(server: RealRelay) -> str:
    """Sign this machine in at *server* once more as its owner; return why that was refused."""
    assert server.issuer is not None
    told = tunnel_backends.start_login("okta", server.secure_url, "box", threading.Event().set)
    assert "error" not in told, told
    server.issuer.approve(told["code"], Person(OWNER))
    ends = time.monotonic() + START_SECONDS
    while tunnel_backends.settings_status()["login"]:
        assert time.monotonic() < ends, "the login did not end in time"
        time.sleep(0.05)
    return str(tunnel_backends.settings_status()["loginError"])


def test_the_tunnel_server_signs_what_the_daemon_verifies(
    tunnel_server: RealRelay,  # noqa: F811 — fixture
    tmp_path: Path,
) -> None:
    owner, relay = Person(OWNER), tunnel_server.secure_url
    tunnel_server.sign_machine_in(owner)
    # The login carries the relay's signature: the key was pinned at once, and vouches for it.
    pin = relay_key.pinned(relay)
    saved = json.loads(tunnel_backends.saved_login_path().read_text())
    assert pin is not None and pin.login == "" and relay_key.vouched(pin, saved)
    assert tunnel_backends.account() == OWNER
    assert tunnel_server.asked(f"GET {relay_key.KEY_ROUTE}") == 1

    logins = visitor_login.VisitorLogins()
    guest = {"status": "ok", "user": GUEST, "owner": False}
    assert _visit(logins, tunnel_server, Person(GUEST)) == guest
    assert _visit(logins, tunnel_server, owner) == {"status": "ok", "user": OWNER, "owner": True}
    assert tunnel_server.asked(f"GET {relay_key.KEY_ROUTE}") == 1  # pinned: not asked again

    # The saved login is believed for the account the relay signed for, and no other.
    tunnel_backends.saved_login_path().write_text(json.dumps(saved | {"email": GUEST}))
    assert tunnel_backends.account() == ""
    tunnel_backends.saved_login_path().write_text(json.dumps(saved))
    assert tunnel_backends.account() == OWNER

    # The relay loses its key and makes another: nothing it says counts until the pin is deleted.
    tunnel_server.stop()
    (tmp_path / "tunnel-server" / "data" / "relay-signing.key").unlink()
    tunnel_server.start()
    unsigned = {"status": "error", "error": visitor_login._UNSIGNED}
    assert _visit(logins, tunnel_server, owner) == unsigned
    assert "did not sign" in _log_in_again(tunnel_server)
    assert tunnel_backends.account() == ""
    relay_key.pins_path().unlink()
    assert _log_in_again(tunnel_server) == ""
    assert tunnel_backends.account() == OWNER
    assert _visit(logins, tunnel_server, Person(GUEST)) == guest
