# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The daemon's transport and the cryptography of its own login, on real sockets and files.

* TLS: the listener's context (``web_server._create_ssl_context``) refuses
  TLS 1.2 and the TLS 1.3 suites that are not the policy's, and a
  first-party client context refuses a TLS 1.2 server; a TLS 1.3 handshake
  between the two ends with the policy's suite and ML-KEM-1024.  The
  listener takes the strongest group of the policy that a client lists and
  refuses a client that lists X25519 and P-256 only; a first-party client
  gets no connection to a server that takes X25519 only.
* Certificates: new ones are ECDSA P-384 signed with SHA-384; a P-256
  chain of an earlier version still loads, serves and is kept.
* The tunnel server's signed answers (``kiss.server.relay_key``): the
  login this machine saved is believed on the signature of the relay's
  pinned key, for the account that key signed for and no other, and a
  signed login whose relay cannot be asked for its key yet is believed
  until it can.  A pin file that changed under the daemon ends the
  login it vouched for, and with it who the owner is.  The tunnel
  server of these cases is a stand-in on loopback with a real
  ML-DSA-87 key, because only a stand-in answers wrongly on demand.

The branch of ``tls_certs.apply_tls_policy`` for an OpenSSL that refuses
the policy's groups is taken only by a Python whose OpenSSL does refuse
them (one before 3.5 knows no ML-KEM group), which :data:`ML_KEM` asks
the way the policy does.  There the handshake between the listener and
its client ends with P-384 and the case that offers ML-KEM groups is
skipped; with OpenSSL 3.5 that branch is not reachable, and a client
offers what it leaves a context with
(``tls_certs.TLS_CLASSICAL_GROUPS``).  ``relay_key._verified``'s
``pqc.Unavailable`` branch needs a ``cryptography`` without ML-DSA-87,
which this project does not install.
"""

from __future__ import annotations

import base64
import datetime
import http.server
import json
import socket
import ssl
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from kiss.agents.sorcar import local_endpoint
from kiss.core import pqc, tls_certs
from kiss.server import relay_key, tunnel_backends, users, web_server

OWNER = "owner@example.com"
TOKEN = "kr_tenant-token"


def _takes(groups: str) -> bool:
    """Return whether a TLS context of this Python's OpenSSL takes *groups*."""
    try:
        ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).set_groups(groups)
    except ssl.SSLError:
        return False
    return True


ML_KEM = _takes(tls_certs.TLS_GROUPS)
"""Whether this Python's OpenSSL takes the policy's groups, asked the way
``tls_certs.apply_tls_policy`` asks.  One that refuses them (before 3.5: no
ML-KEM group) leaves a first-party context to exchange keys with P-384 alone."""


# ---------------------------------------------------------------------------
# TLS
# ---------------------------------------------------------------------------


def _serve_tls(listener: socket.socket, ctx: ssl.SSLContext, stop: threading.Event) -> None:
    """Shake hands with every client of *listener* until *stop* is set.

    The accept polls *stop* every 0.1 s (closing a listener does not wake
    an ``accept`` blocked on it), and a client gets 10 s to shake hands.
    """
    listener.settimeout(0.1)
    while not stop.is_set():
        try:
            conn, _ = listener.accept()
        except TimeoutError:
            continue
        except OSError:
            return
        with conn:
            conn.settimeout(10)
            try:
                with ctx.wrap_socket(conn, server_side=True) as tls:
                    tls.recv(1)
            except OSError:  # the client was refused, or hung up
                pass


class _TlsServers:
    """TLS servers on loopback, one per context served."""

    def __init__(self) -> None:
        self.stop = threading.Event()
        self.served: list[tuple[socket.socket, threading.Thread]] = []

    def serve(self, ctx: ssl.SSLContext) -> tuple[str, int]:
        """Serve *ctx* on a port of its own and return the address."""
        listener = socket.create_server(("127.0.0.1", 0))
        thread = threading.Thread(target=_serve_tls, args=(listener, ctx, self.stop), daemon=True)
        try:
            thread.start()
        except BaseException:
            listener.close()
            raise
        self.served.append((listener, thread))
        return cast(tuple[str, int], listener.getsockname())

    def close(self) -> None:
        """Stop every server, join its thread and close its listener."""
        self.stop.set()
        for listener, thread in self.served:
            thread.join(15)
            listener.close()
        assert not any(t.is_alive() for _, t in self.served), "a TLS server thread did not stop"


@pytest.fixture
def tls_servers() -> Iterator[_TlsServers]:
    """Yield the TLS servers of one test; they are stopped after it."""
    servers = _TlsServers()
    yield servers
    servers.close()


def _handshake(address: tuple[str, int], ctx: ssl.SSLContext) -> tuple[str, str, str]:
    """Shake hands with the server at *address*; return the version, the suite and the group."""
    with socket.create_connection(address, timeout=10) as raw:
        with ctx.wrap_socket(raw, server_hostname="localhost") as tls:
            suite = tls.cipher()
            assert suite is not None
            return str(tls.version()), suite[0], str(tls.group())


def _client(endpoint_ca: Path) -> ssl.SSLContext:
    """Return the context a local client of the daemon uses, trusting *endpoint_ca*."""
    endpoint = local_endpoint.LocalEndpoint("wss://localhost:1", "t", str(endpoint_ca), 0)
    ctx = local_endpoint.client_ssl_context(endpoint)
    assert ctx is not None
    return ctx


def _offering(groups: str, ca: Path) -> ssl.SSLContext:
    """Return a client context that trusts *ca* and offers the key-exchange *groups*."""
    ctx = ssl.create_default_context(cafile=str(ca))
    ctx.set_groups(groups)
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
    strongest = "MLKEM1024" if ML_KEM else tls_certs.TLS_CLASSICAL_GROUPS
    assert (version, suite, group) == ("TLSv1.3", "TLS_AES_256_GCM_SHA384", strongest)

    old_client = ssl.create_default_context(cafile=str(ca))
    old_client.maximum_version = ssl.TLSVersion.TLSv1_2
    with pytest.raises(ssl.SSLError, match="(?i)protocol.version"):
        _handshake(listener, old_client)

    other_suites = ssl.create_default_context(cafile=str(ca))
    other_suites.set_ciphersuites("TLS_AES_128_GCM_SHA256:TLS_CHACHA20_POLY1305_SHA256")
    with pytest.raises(ssl.SSLError, match="(?i)handshake.failure"):
        _handshake(listener, other_suites)

    old_server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    old_server.load_cert_chain(str(cert), str(key))
    old_server.maximum_version = ssl.TLSVersion.TLSv1_2
    with pytest.raises(ssl.SSLError):
        _handshake(tls_servers.serve(old_server), _client(ca))
    # Still up for a client that speaks TLS 1.3 after the refusals.
    assert _handshake(listener, _client(ca))[0] == "TLSv1.3"


@pytest.mark.skipif(not ML_KEM, reason=f"{ssl.OPENSSL_VERSION} refuses {tls_certs.TLS_GROUPS}")
def test_the_strongest_ml_kem_group_a_peer_lists_is_used(
    tmp_path: Path, tls_servers: _TlsServers,
) -> None:
    cert, key = tls_certs.ensure_local_tls_pair(tmp_path)
    ca = tmp_path / tls_certs.CA_CERT_FILE
    listener = tls_servers.serve(web_server._create_ssl_context(str(cert), str(key)))

    # A browser: the hybrid it sent its key share for.
    assert _handshake(listener, _offering("X25519MLKEM768:X25519", ca))[2] == "X25519MLKEM768"
    # ML-KEM-1024 wherever a client lists it, even behind groups the listener would take.
    behind = _offering("X25519MLKEM768:secp384r1:MLKEM1024", ca)
    assert _handshake(listener, behind)[2] == "MLKEM1024"


def test_p384_serves_a_peer_without_ml_kem_and_x25519_and_p256_are_refused(
    tmp_path: Path, tls_servers: _TlsServers,
) -> None:
    cert, key = tls_certs.ensure_local_tls_pair(tmp_path)
    ca = tmp_path / tls_certs.CA_CERT_FILE
    listener = tls_servers.serve(web_server._create_ssl_context(str(cert), str(key)))

    # A client without ML-KEM: P-384, which it is asked another key share for.
    assert _handshake(listener, _offering("X25519:secp384r1", ca))[2] == "secp384r1"
    # What a KISS whose OpenSSL knows no ML-KEM offers: the policy's classical group alone.
    assert _handshake(listener, _offering(tls_certs.TLS_CLASSICAL_GROUPS, ca))[2] == "secp384r1"
    with pytest.raises(ssl.SSLError, match="(?i)handshake.failure"):
        _handshake(listener, _offering("X25519:prime256v1", ca))

    # A server that takes X25519 only serves a client that offers it, not a first-party client.
    x25519_only = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    x25519_only.load_cert_chain(str(cert), str(key))
    x25519_only.set_groups("X25519")
    server = tls_servers.serve(x25519_only)
    assert _handshake(server, _offering("X25519", ca))[2] == "x25519"
    with pytest.raises(ssl.SSLError, match="(?i)handshake.failure"):
        _handshake(server, _client(ca))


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
    for name in (tls_certs.CA_CERT_FILE, tls_certs.SERVER_CERT_FILE):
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
# The tunnel server's signed answers
# ---------------------------------------------------------------------------


class _Handler(http.server.BaseHTTPRequestHandler):
    """Answer the key route as the relay is scripted to."""

    def do_GET(self) -> None:  # noqa: N802
        """Give the relay's key, or what a relay without one answers."""
        relay = cast(_Relay, self.server)
        relay.asked.append(f"GET {self.path}")
        relay.proceed.wait(60)  # bounded: a test that failed holding it leaves no handler
        if relay.key is None or self.path != relay_key.KEY_ROUTE:
            self._answer(relay.no_route, b"404 page not found\n")
        elif relay.key_answer is not None:
            self._answer(*relay.key_answer)
        else:
            key = base64.b64encode(relay.key.public).decode()
            self._answer(200, json.dumps({"alg": relay_key.ALGORITHM, "key": key}).encode())

    def _answer(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the test output free of the request log."""


class _Relay(http.server.ThreadingHTTPServer):
    """The tunnel server on loopback: its key route.

    Attributes:
        url: Its ``http://`` origin.
        key: The key it gives out; ``None`` for a relay without the route.
        no_route: The status of a route it does not have.
        key_answer: The status and body it answers the key route with instead of its key.
        proceed: Cleared to hold every answer of the key route back until it is set again.
        asked: Every request, as ``METHOD path``.
    """

    daemon_threads = True

    def __init__(self, handler: type[_Handler] = _Handler) -> None:
        """Listen on a loopback port of its own; *handler* answers the requests."""
        super().__init__(("127.0.0.1", 0), handler)
        self.url = f"http://127.0.0.1:{self.server_address[1]}"
        self.key: pqc.SignKey | None = pqc.new_sign_key()
        self.no_route = 404
        self.key_answer: tuple[int, bytes] | None = None
        self.proceed = threading.Event()
        self.proceed.set()
        self.asked: list[str] = []


def _save_login(relay: str, **more: Any) -> None:
    """Save a login at *relay* as its client does, with *more* fields."""
    path = tunnel_backends.saved_login_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    login = {"relay": relay, "name": "box", "token": TOKEN, "email": OWNER, "provider": "google"}
    path.write_text(json.dumps(login | more))


def _signed_in[R: _Relay](
    served: R, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> Iterator[R]:
    """Serve *served* and yield it; this machine, in a home of its own, is signed in to it."""
    thread = threading.Thread(target=served.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("KISS_HOME", str(tmp_path))
        monkeypatch.setenv("KISS_RELAY_URL", served.url)
        _save_login(served.url)
        yield served
    finally:
        served.proceed.set()  # release a handler a failed test left waiting
        served.shutdown()
        served.server_close()
        thread.join(10)


@pytest.fixture
def relay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Relay]:
    """Yield a relay with a key that this machine, in a home of its own, is signed in to."""
    yield from _signed_in(_Relay(), tmp_path, monkeypatch)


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
    assert "it is asked again at a later use of its key" in caplog.text
    assert tunnel_backends.account() == OWNER and relay_key.pinned(relay.url) is None
    relay.key_answer = None  # the relay answers again: its key is pinned, and did not sign this
    assert "did not sign" in tunnel_backends._unproven_at_login()
    assert tunnel_backends.account() == ""


@pytest.mark.parametrize("content", [
    "not json", "[]", '{"RELAY": 7}', '{"RELAY": {"alg": "ML-DSA-87", "key": "AAAA"}}',
    '{"RELAY": {"alg": "ML-DSA-87", "key": "?"}}', '{"RELAY": {"alg": "ML-DSA-65", "key": "KEY"}}',
    '{"RELAY": {"alg": "ML-DSA-87", "key": "OTHER"}}', None,
    pytest.param("", id="cut to nothing"), pytest.param(" \n", id="blank"),
], ids=str)
def test_a_pin_file_that_changed_under_the_daemon_ends_the_saved_login(
    relay: _Relay, content: str | None,
) -> None:
    assert relay.key is not None
    relay_key.learn(relay.url)
    _save_login(relay.url, **_evidence(relay.key))
    assert (tunnel_backends.account(), users.owner_now()) == (OWNER, OWNER)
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
    assert (tunnel_backends.account(), users.owner_now()) == ("", "")
    assert "did not sign" in tunnel_backends.settings_status()["loginError"]
    # The relay is not asked for a key again, and nothing is pinned over what is there:
    # not at the next use, nor by a use that had asked before the file changed.
    asked = len(relay.asked)
    left = relay_key.pinned(relay.url)
    assert left is not None and left.key != relay.key.public
    assert relay_key.learn(relay.url) == left
    assert relay_key._pin(relay.url, relay.key.public, "") == left
    assert relay_key.pinned(relay.url) == left and len(relay.asked) == asked
