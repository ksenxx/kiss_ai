# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Stand-in for the identity provider of the KISS tunnel server: an OpenID Connect issuer.

The tunnel server (``projects/relay``) signs the owner of a machine and its
visitors in with Google or Okta, services on the Internet that a test cannot
use.  The issuer of this module is the one stand-in that the tests of the real
tunnel server have.  It answers what the tunnel server asks of Okta
(``projects/relay/login.go``): discovery, the device authorization grant
(RFC 8628), the token endpoint, the signing keys and UserInfo.  Like Okta in a
device login it leaves ``email_verified`` out of the ID token and serves it
from UserInfo.  A test plays the person at the approval page: it approves a
sign-in as somebody, or refuses it, by the one-time code that the person was
shown (:meth:`IdentityProvider.approve`, :meth:`IdentityProvider.refuse`).

The tunnel server takes an Okta issuer only as ``https://<host name>``,
without a port, so the issuer cannot be named by its loopback port.  It is
reached as a server behind a company's proxy reaches Okta: the tunnel server
is started with ``HTTPS_PROXY`` set to the issuer's loopback port
(:attr:`IdentityProvider.proxy`), asks it to ``CONNECT idp.kiss.test:443`` and
speaks TLS through that connection.  A ``CONNECT`` to any other site is
refused, so nothing leaves the machine.  The issuer's certificate is signed by
an :class:`Authority` of the test, which the tunnel server trusts through
``SSL_CERT_FILE``.  Go reads that variable on Unix systems other than macOS;
elsewhere the tunnel server cannot be made to trust the issuer
(:data:`TRUSTABLE`).
"""

from __future__ import annotations

import base64
import datetime
import functools
import hashlib
import ipaddress
import json
import secrets
import ssl
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

HOST = "idp.kiss.test"
"""The issuer's host name; ``.test`` is reserved for names that resolve nowhere."""
TRUSTABLE = sys.platform not in ("darwin", "win32")
"""Whether a Go program here takes its trusted authorities from ``SSL_CERT_FILE``."""
DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
DEVICE_PATH = "/oauth2/v1/device/authorize"
TOKEN_PATH = "/oauth2/v1/token"
KEYS_PATH = "/oauth2/v1/keys"
USERINFO_PATH = "/oauth2/v1/userinfo"
KEY_ID = "test-key"
CODE_LETTERS = "BCDFGHJKLMNPQRSTVWXZ"
"""What a one-time code is made of, eight of them."""
POLL_SECONDS = 1
"""How often the issuer lets a sign-in be asked about, the least the tunnel server takes."""


@dataclass(frozen=True)
class Person:
    """Someone with an account at the identity provider.

    Attributes:
        email: The account's e-mail address.
        verified: Whether the provider vouches for that address.
    """

    email: str
    verified: bool = True

    @property
    def subject(self) -> str:
        """The account's id at the provider, which the tunnel server knows an owner by."""
        return "00u" + hashlib.sha256(self.email.encode()).hexdigest()[:17]


class Authority:
    """A certificate authority of the test, for its servers on loopback.

    Attributes:
        roots: The file with its certificate, to be named by ``SSL_CERT_FILE``.
    """

    def __init__(self, directory: Path) -> None:
        """Make the authority; its files are kept in *directory*."""
        self._directory = directory
        self._key = ec.generate_private_key(ec.SECP256R1())
        self._name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "KISS test authority")])
        usage = x509.KeyUsage(
            digital_signature=False, content_commitment=False, key_encipherment=False,
            data_encipherment=False, key_agreement=False, key_cert_sign=True, crl_sign=True,
            encipher_only=False, decipher_only=False,
        )
        own = self._certificate(self._name, self._key.public_key(), [
            (x509.BasicConstraints(ca=True, path_length=0), True), (usage, True),
        ])
        self.roots = directory / "roots.pem"
        self.roots.write_bytes(own.public_bytes(serialization.Encoding.PEM))

    def server(self, host: str) -> ssl.SSLContext:
        """Return the TLS settings of a server at *host*, with a certificate of this authority.

        Args:
            host: The name, or the IP address, that the server's clients ask for.
        """
        key = ec.generate_private_key(ec.SECP256R1())
        try:
            asked: x509.GeneralName = x509.IPAddress(ipaddress.ip_address(host))
        except ValueError:
            asked = x509.DNSName(host)
        certificate = self._certificate(
            x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, host)]), key.public_key(), [
                (x509.SubjectAlternativeName([asked]), False),
                (x509.BasicConstraints(ca=False, path_length=None), True),
                (x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), False),
            ],
        )
        path = self._directory / f"{host}.pem"
        path.write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
            + certificate.public_bytes(serialization.Encoding.PEM)
        )
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(path)
        return context

    def _certificate(
        self, subject: x509.Name, key: ec.EllipticCurvePublicKey,
        extensions: list[tuple[x509.ExtensionType, bool]],
    ) -> x509.Certificate:
        """Sign a certificate for *subject* and its *key* that is valid for a day.

        With the identifiers of both keys, without which Python does not
        accept a certificate (``ssl.VERIFY_X509_STRICT``).
        """
        now = datetime.datetime.now(datetime.UTC)
        builder = (
            x509.CertificateBuilder()
            .subject_name(subject).issuer_name(self._name).public_key(key)
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(hours=1))
            .not_valid_after(now + datetime.timedelta(days=1))
        )
        identifiers: list[tuple[x509.ExtensionType, bool]] = [
            (x509.SubjectKeyIdentifier.from_public_key(key), False),
            (x509.AuthorityKeyIdentifier.from_issuer_public_key(self._key.public_key()), False),
        ]
        for extension, critical in extensions + identifiers:
            builder = builder.add_extension(extension, critical)
        return builder.sign(self._key, hashes.SHA256())


@functools.cache
def _signing_key() -> rsa.RSAPrivateKey:
    """Return the key that the issuers of this process sign ID tokens with."""
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _base64url(data: bytes) -> str:
    """Return *data* as a JSON Web Token carries it."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _number(value: int) -> str:
    """Return the big-endian bytes of *value* as a JSON Web Key carries them."""
    return _base64url(value.to_bytes((value.bit_length() + 7) // 8, "big"))


@dataclass
class _SignIn:
    """A device authorization: its one-time code and what the person at its page decided."""

    code: str
    decided: bool = False
    person: Person | None = None  # who approved it; nobody when it was refused


class IdentityProvider:
    """An OpenID Connect issuer on loopback where the test's people approve sign-ins.

    Attributes:
        url: Its issuer URL, the ``-okta-issuer`` of the tunnel server.
        proxy: The ``HTTPS_PROXY`` through which that URL is reached.
        authority: Who signed its certificate.
        client_id: The id of its one client, the tunnel server.
        client_secret: That client's secret.
        codes: The one-time code of every sign-in that was begun, in their order.
    """

    def __init__(self, authority: Authority) -> None:
        """Start the issuer at a free loopback port, with a certificate of *authority*."""
        self.authority = authority
        self.url = f"https://{HOST}"
        self.client_id = "kiss-tunnel-server"
        self.client_secret = secrets.token_urlsafe(24)
        self.codes: list[str] = []
        self._lock = threading.Lock()
        self._sign_ins: dict[str, _SignIn] = {}  # by device code
        self._people: dict[str, Person] = {}  # by access token
        self._server = _Server(("127.0.0.1", 0), _Connection)
        self._server.issuer = self
        self._server.tls = authority.server(HOST)
        self.proxy = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(
            target=self._server.serve_forever, name="identity-provider", daemon=True,
        ).start()

    def stop(self) -> None:
        """Stop the issuer; the connections it has end with their clients."""
        self._server.shutdown()
        self._server.server_close()

    def approve(self, code: str, person: Person) -> None:
        """Have *person* approve the sign-in that showed the one-time code *code*."""
        self._decide(code, person)

    def refuse(self, code: str) -> None:
        """Have the person who was shown the one-time code *code* refuse that sign-in."""
        self._decide(code, None)

    def _decide(self, code: str, person: Person | None) -> None:
        """Record the decision on the sign-in with the code *code*, which must wait for one."""
        with self._lock:
            waiting = [
                sign_in for sign_in in self._sign_ins.values()
                if sign_in.code == code and not sign_in.decided
            ]
            assert waiting, f"no sign-in waits with the code {code!r}; begun: {self.codes}"
            waiting[0].decided, waiting[0].person = True, person

    def answer(
        self, method: str, path: str, form: dict[str, str], bearer: str,
    ) -> tuple[int, dict[str, Any]]:
        """Answer one request of the tunnel server.

        Args:
            method: ``GET`` or ``POST``.
            path: The path asked for.
            form: The fields of a ``POST``.
            bearer: The access token of the ``Authorization`` header; empty without one.

        Returns:
            The status and the JSON object of the answer.
        """
        if (method, path) == ("GET", "/.well-known/openid-configuration"):
            return 200, self._metadata()
        if (method, path) == ("GET", KEYS_PATH):
            public = _signing_key().public_key().public_numbers()
            key = {"kty": "RSA", "use": "sig", "alg": "RS256", "kid": KEY_ID}
            return 200, {"keys": [{**key, "n": _number(public.n), "e": _number(public.e)}]}
        if (method, path) == ("GET", USERINFO_PATH):
            return self._userinfo(bearer)
        if method == "POST" and path in (DEVICE_PATH, TOKEN_PATH):
            if (form.get("client_id"), form.get("client_secret")) != (
                self.client_id, self.client_secret,
            ):
                return 401, {"error": "invalid_client"}
            return self._begin(form) if path == DEVICE_PATH else self._redeem(form)
        return 404, {"error": "not_found"}

    def _metadata(self) -> dict[str, Any]:
        """Return the discovery document."""
        return {
            "issuer": self.url,
            "authorization_endpoint": f"{self.url}/oauth2/v1/authorize",
            "device_authorization_endpoint": self.url + DEVICE_PATH,
            "token_endpoint": self.url + TOKEN_PATH,
            "jwks_uri": self.url + KEYS_PATH,
            "userinfo_endpoint": self.url + USERINFO_PATH,
            "response_types_supported": ["code"],
            "subject_types_supported": ["public"],
            "id_token_signing_alg_values_supported": ["RS256"],
            "grant_types_supported": [DEVICE_GRANT],
        }

    def _begin(self, form: dict[str, str]) -> tuple[int, dict[str, Any]]:
        """Begin a sign-in: a device code for the tunnel server, a one-time code for the person."""
        if "openid" not in form.get("scope", "").split():
            return 400, {"error": "invalid_scope"}
        device = secrets.token_urlsafe(32)
        code = "".join(secrets.choice(CODE_LETTERS) for _ in range(8))
        with self._lock:
            self._sign_ins[device] = _SignIn(code)
            self.codes.append(code)
        page = f"{self.url}/activate"
        return 200, {
            "device_code": device, "user_code": code, "verification_uri": page,
            "verification_uri_complete": f"{page}?user_code={code}",
            "expires_in": 600, "interval": POLL_SECONDS,
        }

    def _redeem(self, form: dict[str, str]) -> tuple[int, dict[str, Any]]:
        """Tell how a sign-in stands; an approved one gets its tokens, once."""
        if form.get("grant_type") != DEVICE_GRANT:
            return 400, {"error": "unsupported_grant_type"}
        device = form.get("device_code", "")
        with self._lock:
            sign_in = self._sign_ins.get(device)
            if sign_in is None:
                return 400, {"error": "invalid_grant"}
            if not sign_in.decided:
                return 400, {"error": "authorization_pending"}
            del self._sign_ins[device]
            person = sign_in.person
            if person is None:
                return 400, {"error": "access_denied"}
            access = secrets.token_urlsafe(32)
            self._people[access] = person
        now = int(time.time())
        claims = {
            "iss": self.url, "aud": self.client_id, "sub": person.subject, "email": person.email,
            "iat": now, "exp": now + 3600,
        }
        head = {"alg": "RS256", "kid": KEY_ID, "typ": "JWT"}
        signed = ".".join(_base64url(json.dumps(part).encode()) for part in (head, claims))
        signature = _signing_key().sign(signed.encode(), padding.PKCS1v15(), hashes.SHA256())
        return 200, {
            "token_type": "Bearer", "expires_in": 3600, "scope": form.get("scope", "openid"),
            "access_token": access, "id_token": f"{signed}.{_base64url(signature)}",
        }

    def _userinfo(self, bearer: str) -> tuple[int, dict[str, Any]]:
        """Tell whose access token *bearer* is, and whether the address is vouched for."""
        with self._lock:
            person = self._people.get(bearer)
        if person is None:
            return 401, {"error": "invalid_token"}
        vouched = {"email": person.email, "email_verified": person.verified}
        return 200, {"sub": person.subject, **vouched}


class _Server(ThreadingHTTPServer):
    """The issuer's listening socket."""

    issuer: IdentityProvider
    tls: ssl.SSLContext


class _Connection(BaseHTTPRequestHandler):
    """One connection of the tunnel server: a ``CONNECT`` to the issuer, then HTTP in TLS."""

    protocol_version = "HTTP/1.1"
    _secure = False

    def do_CONNECT(self) -> None:
        """Become the issuer for a connection that asks for it; any other site is refused."""
        if self.path != f"{HOST}:443":
            self.send_error(502, "The test's identity provider is the only site there is")
            return
        self.send_response(200, "Connection established")
        self.end_headers()
        tls = cast(_Server, self.server).tls
        self.connection = tls.wrap_socket(self.connection, server_side=True)
        self.rfile = self.connection.makefile("rb")
        self.wfile = self.connection.makefile("wb")
        self._secure = True

    def do_GET(self) -> None:
        """Answer a ``GET`` of the tunnel server."""
        self._answer({})

    def do_POST(self) -> None:
        """Answer a ``POST`` of the tunnel server, whose body is a form."""
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._answer(dict(urllib.parse.parse_qsl(body.decode())))

    def _answer(self, form: dict[str, str]) -> None:
        """Send the issuer's answer to the request that was read."""
        if not self._secure:
            self.send_error(400, "The identity provider answers in TLS only")
            return
        bearer = (self.headers.get("Authorization") or "").removeprefix("Bearer ")
        issuer = cast(_Server, self.server).issuer
        status, answer = issuer.answer(self.command, self.path, form, bearer)
        body = json.dumps(answer).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def finish(self) -> None:
        """Close the connection: its TLS side is this handler's, not the server's."""
        super().finish()
        self.connection.close()

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the requests out of the test's output."""
