# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The real KISS tunnel server for the tests: ``kiss-relay`` of ``projects/relay`` on loopback.

:func:`relay_binary` builds the program from this tree and :class:`RealRelay`
runs ``kiss-relay server`` with it.  Given the identity provider of the test
(:mod:`kiss.tests.server.identity_provider`) as its Okta issuer, the tunnel
server signs a machine and its visitors in as it does in production: the
fixture :func:`tunnel_server` is that world, and
:meth:`RealRelay.sign_machine_in` signs the KISS home of the test in to it
with the tunnel server's own client, which the daemon's code runs as it does
for the Settings sheet.

In production the tunnel server's API is behind a reverse proxy that speaks
TLS for it (``projects/relay/deploy/caddy.json``), and the client signs in to
an ``https://`` address only.  :class:`_SecureFront` is that proxy here: it
passes the bytes of a TLS connection on to the API, with a certificate of the
test's authority, which the client and the daemon trust through
``SSL_CERT_FILE``.

What needs the tunnel server is skipped where it cannot be built: no Go
toolchain (neither ``go`` on ``PATH`` nor one that ``go`` downloaded to
``~/go/pkg/mod``), or a build that fails (its modules are not in the cache
and there is no network).  What needs the identity provider is skipped where
Go does not read ``SSL_CERT_FILE`` (macOS and Windows).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import ssl
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.core.user_config import save_config
from kiss.server import tunnel_backends, visitor_login
from kiss.tests.server.conftest import find_free_port
from kiss.tests.server.identity_provider import TRUSTABLE, Authority, IdentityProvider, Person
from kiss.tests.server.test_visitor_login import PASSWORD
from kiss.tests.server.users_harness import EVENT_SECONDS, OWNER, UsersCase

SOURCE = Path(__file__).resolve().parents[4] / "projects" / "relay"
"""Where the tunnel server's Go module is."""
DOWNLOADED_GO = "go/pkg/mod/golang.org/toolchain@v0.0.1-go*/bin/go"
"""Where, under the home directory, ``go`` keeps the toolchains it downloaded."""
START_SECONDS = 30.0
"""How long the tunnel server may take to start, and a sign-in to end once it is approved."""
BAD_GATEWAY = b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
"""What a reverse proxy answers for a server that is not there."""
ASKED_SECONDS = 90.0
"""How long a request that is expected may take to come.

A daemon that did not find the tunnel server looks for it again after a pause
of a minute at most.
"""
CHAT_ROUTES = b"/v1/chat/"
"""What the path of every route of the chat begins with."""
NO_ROUTES = b"/v1/chat-to-come/"
"""The beginning of paths that the tunnel server has no route for."""


@pytest.fixture(scope="session")
def relay_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build ``kiss-relay`` from this tree; skip the test where that cannot be done."""
    downloaded = sorted(Path.home().glob(DOWNLOADED_GO))
    go = shutil.which("go") or (str(downloaded[-1]) if downloaded else "")
    if not go:
        pytest.skip("no Go toolchain to build the tunnel server (projects/relay) with")
    binary = tmp_path_factory.mktemp("relay") / "kiss-relay"
    built = subprocess.run(
        [go, "build", "-o", str(binary), "."], cwd=SOURCE, capture_output=True, text=True,
        env={**os.environ, "CGO_ENABLED": "0"}, timeout=900, check=False,
    )
    if built.returncode:
        pytest.skip(f"the tunnel server cannot be built here: {built.stderr.strip()[-300:]}")
    return binary


async def _copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Pass on what *reader* receives; hang up on *writer* when that ends."""
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except OSError:
        pass  # one of the two sides hung up
    finally:
        writer.close()


class _SecureFront:
    """The tunnel server's API in TLS at a loopback port, as its reverse proxy serves it.

    Attributes:
        port: Where it listens.
        requests: The first request of every connection, in the order they
            came, as ``POST /v1/chat/open``: its method and its path without
            the query.  The daemon makes a connection for each request.
        chat: Whether a request for one of the chat's routes goes to that
            route.  While it does not, the tunnel server answers such a
            request as one of an earlier version does, which has no chat.
    """

    def __init__(self, tls: ssl.SSLContext, api_port: int) -> None:
        """Listen with the settings *tls* for what goes to the API at *api_port*."""
        self._api_port = api_port
        self.requests: list[str] = []
        self.chat = True
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="secure-front", daemon=True,
        )
        self._thread.start()
        self._server = asyncio.run_coroutine_threadsafe(
            asyncio.start_server(self._pass_on, "127.0.0.1", 0, ssl=tls), self._loop,
        ).result(START_SECONDS)
        self.port = int(self._server.sockets[0].getsockname()[1])

    async def _pass_on(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Pass one connection on to the API, both ways, until either side hangs up.

        While the tunnel server is not there, the request is answered as a
        reverse proxy answers it: 502.  While :attr:`chat` is off, a request
        for a route of the chat goes to a path that the tunnel server does
        not have, as each of them was before the chat existed.
        """
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), START_SECONDS)
            method, target = head.split(b" ", 2)[:2]
            path = target.partition(b"?")[0]
            self.requests.append(f"{method.decode('ascii')} {path.decode('ascii')}")
        except (
            OSError, ValueError, TimeoutError, asyncio.IncompleteReadError,
            asyncio.LimitOverrunError,
        ):
            writer.close()  # the client hung up, or sent no request
            return
        if not self.chat and path.startswith(CHAT_ROUTES):
            head = head.replace(CHAT_ROUTES, NO_ROUTES, 1)
        try:
            api_reader, api_writer = await asyncio.open_connection("127.0.0.1", self._api_port)
        except OSError:
            writer.write(BAD_GATEWAY)
            writer.close()  # once the answer is sent
            return
        api_writer.write(head)
        await asyncio.gather(_copy(reader, api_writer), _copy(api_reader, writer))

    async def _close(self) -> None:
        """Stop listening and hang up on every client."""
        self._server.close()
        self._server.close_clients()
        await self._server.wait_closed()

    def stop(self) -> None:
        """Stop the proxy and its thread."""
        asyncio.run_coroutine_threadsafe(self._close(), self._loop).result(START_SECONDS)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(START_SECONDS)
        self._loop.close()


class RealRelay:
    """``kiss-relay server`` on loopback, with a small file limit.

    Without an identity provider it signs nobody in, and has the one tenant
    that an operator's ``kiss-relay admin add`` made: ``testbox``.  With one,
    machines sign in to it as in production (:meth:`sign_machine_in`).

    Attributes:
        issuer: The identity provider it signs people in with, if it has one.
        token: The token of ``testbox``; empty with an identity provider.
        url: Where its API is, in plain HTTP as its reverse proxy reaches it;
            empty until it was started.
        secure_url: The ``https://`` address of that API, which a machine
            signs in to; empty without an identity provider.
    """

    def __init__(self, binary: Path, data: Path, issuer: IdentityProvider | None = None) -> None:
        """Prepare the server's state directory *data*; nothing runs yet.

        Args:
            binary: ``kiss-relay``.
            data: The directory the server keeps its tenants, its chats and its log in.
            issuer: The identity provider that signs its tenants and their visitors in.
        """
        self._binary = binary
        self._data = data
        self._port = 0
        self._process: subprocess.Popen[bytes] | None = None
        self._front: _SecureFront | None = None
        self.issuer = issuer
        self.token = self.url = self.secure_url = ""
        if issuer is None:
            added = subprocess.run(
                [str(binary), "admin", "-data", str(data), "add", "testbox"],
                capture_output=True, text=True, timeout=60, check=True,
            )
            self.token = added.stdout.strip()

    def start(self, port: int = 0, quota_mb: int = 1024) -> None:
        """Start the server and wait until it answers.

        It stores files of at most 1 MiB, *quota_mb* MiB of them in all.

        Args:
            port: The loopback port of its API; 0 is the port it had before,
                or a free one.
            quota_mb: The MiB of files that one account's chats may hold.
        """
        self._port = port or self._port or find_free_port()
        self.url = f"http://127.0.0.1:{self._port}"
        command = [
            str(self._binary), "server", "-zone", "relay.test", "-data", str(self._data),
            "-api-listen", f"127.0.0.1:{self._port}", "-sni-listen", "127.0.0.1:0",
            "-frps-vhost", "", "-chat-max-file-mb", "1", "-chat-quota-mb", str(quota_mb),
            "-allowed-users", str(self._data / "allowed_users"),
        ]
        env = {
            name: value for name, value in os.environ.items()
            if not name.startswith(("GOOGLE_", "OKTA_")) and name.lower() != "no_proxy"
        }
        env.update(CLOUDFLARE_DNS_API_TOKEN="x", CLOUDFLARE_DNS_ZONE_ID="x")
        if self.issuer is not None:
            command += ["-okta-issuer", self.issuer.url, "-okta-client-id", self.issuer.client_id]
            env.update(
                OKTA_CLIENT_SECRET=self.issuer.client_secret, HTTPS_PROXY=self.issuer.proxy,
                SSL_CERT_FILE=str(self.issuer.authority.roots),
            )
            if self._front is None:
                self._front = _SecureFront(self.issuer.authority.server("127.0.0.1"), self._port)
                self.secure_url = f"https://127.0.0.1:{self._front.port}"
        with (self._data / "server.log").open("ab") as log:
            self._process = subprocess.Popen(command, env=env, stdout=log, stderr=log)
        ends = time.monotonic() + START_SECONDS
        while True:
            try:
                with urllib.request.urlopen(f"{self.url}/healthz", timeout=5):
                    return
            except (urllib.error.URLError, OSError):
                assert self._process.poll() is None and time.monotonic() < ends, self.log()
                time.sleep(0.05)

    def stop(self) -> None:
        """Stop the server, if it runs; :meth:`start` brings it back at the same address."""
        if self._process is not None:
            self._process.terminate()
            self._process.wait(START_SECONDS)
            self._process = None

    def close(self) -> None:
        """Stop the server and what serves its ``https://`` address."""
        self.stop()
        if self._front is not None:
            self._front.stop()
            self._front = None

    def hold(self, held: bool) -> None:
        """Freeze the running server, which then answers nothing, or let it go on."""
        assert self._process is not None, "the tunnel server does not run"
        os.kill(self._process.pid, signal.SIGSTOP if held else signal.SIGCONT)

    def asked(self, request: str, times: int = 0) -> int:
        """Return how often *request* has come to the ``https://`` address, answered or not.

        Args:
            request: A method and a path without its query, as ``POST /v1/chat/open``.
            times: How often it is expected to have come; what is missing is
                waited for, for :data:`ASKED_SECONDS` at most.
        """
        assert self._front is not None, "this tunnel server has no https:// address"
        ends = time.monotonic() + ASKED_SECONDS
        while (count := self._front.requests.count(request)) < times and time.monotonic() < ends:
            time.sleep(0.02)
        return count

    def serve_chat(self, served: bool) -> None:
        """Have the ``https://`` address serve the chat, or not.

        The tunnel server of an earlier version has no chat, and this tree
        builds no such server.  While the chat is not served, a request for
        one of its routes gets what the tunnel server answers for a route it
        does not have, which is what that earlier version answers.
        """
        assert self._front is not None, "this tunnel server has no https:// address"
        self._front.chat = served

    def log(self) -> str:
        """Return what the server has logged since it was first started."""
        return (self._data / "server.log").read_text(errors="replace")

    def audit(self, event: str) -> list[dict[str, Any]]:
        """Return the lines of the server's audit log that record an *event*, in their order."""
        marker = " audit: "
        lines = [
            json.loads(line.partition(marker)[2])
            for line in self.log().splitlines() if marker in line
        ]
        return [line for line in lines if line["event"] == event]

    def sign_machine_in(self, owner: Person, name: str = "box") -> None:
        """Sign the KISS home in force in to this tunnel server, as *owner* and under *name*.

        As the Settings sheet does it: the daemon's code runs the tunnel
        server's client, which asks for a sign-in and prints the page and
        the one-time code; *owner* approves it at the identity provider; the
        client saves what the tunnel server granted in the KISS home, and
        the daemon's code puts the tunnel server in the settings.
        """
        assert self.issuer is not None, "this tunnel server signs nobody in"
        saved = threading.Event()
        told = tunnel_backends.start_login("okta", self.secure_url, name, saved.set)
        assert "error" not in told, told
        self.issuer.approve(told["code"], owner)
        ends = time.monotonic() + START_SECONDS
        while tunnel_backends.settings_status()["login"] and time.monotonic() < ends:
            time.sleep(0.05)  # the client asks once a second whether its user approved
        failure = tunnel_backends.settings_status()["loginError"]
        assert saved.is_set(), failure or "the sign-in did not end in time"


@pytest.fixture
def tunnel_server(
    relay_binary: Path, kiss_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> Iterator[RealRelay]:
    """The real tunnel server, running, with the identity provider of the test.

    Nobody is signed in to it yet.  What the daemon's code runs as the
    tunnel server's client is the program built from this tree, and that
    client and the daemon trust the test's authority.
    """
    if not TRUSTABLE:
        pytest.skip("Go does not read SSL_CERT_FILE here: no trust in the test's identity provider")
    for name in ("KISS_RELAY_URL", "KISS_RELAY_NAME", "KISS_RELAY_LOGIN_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    directory = tmp_path / "tunnel-server"
    data = directory / "data"
    data.mkdir(parents=True)
    issuer = IdentityProvider(Authority(directory))
    monkeypatch.setenv("SSL_CERT_FILE", str(issuer.authority.roots))
    monkeypatch.setenv("PATH", f"{relay_binary.parent}{os.pathsep}{os.environ['PATH']}")
    relay = RealRelay(relay_binary, data, issuer)
    try:
        relay.start()
        yield relay
    finally:
        tunnel_backends.cancel_login()
        relay.close()
        issuer.stop()


class RealRelayCase(UsersCase):
    """A daemon on a KISS home that the real tunnel server knows as the machine of :data:`OWNER`.

    ``UsersCase`` without its stand-in: the machine's sign-in and every
    visitor's go to ``kiss-relay server``, and the account of a visitor is the
    one that approves the sign-in at the identity provider.

    Attributes:
        real: The tunnel server.
    """

    real: RealRelay

    @pytest.fixture(autouse=True)
    def _fixtures(  # type: ignore[override]  # this case's world, in the place of the stand-in's
        self, kiss_home: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture,
        tunnel_server: RealRelay,
    ) -> None:
        """A remote password, and a KISS home that the tunnel server's client signed in."""
        self.home, self.tmp_path, self.caplog = kiss_home, tmp_path, caplog
        self.real = tunnel_server
        self._visitors = 0
        save_config({"remote_password": PASSWORD, **self.settings()})
        tunnel_server.sign_machine_in(Person(OWNER))

    async def asyncSetUp(self) -> None:
        """Start the daemon."""
        await self.start_daemon()

    async def begin_sign_in(self, provider: str = "", visitor: str = "") -> dict[str, Any]:
        """Start a sign-in as a visitor's page does.

        Args:
            provider: The provider the visitor picked on the page; the
                daemon's choice without one.
            visitor: The address the visitor comes from; one of its own
                without one (a daemon starts three sign-ins per address).

        Returns:
            The daemon's answer, with the ``visitor`` and the ``status`` of
            the answer beside its fields: the ``ticket`` to ask with and the
            one-time ``code`` to approve at the identity provider, or the
            ``error``.
        """
        self._visitors += 1
        visitor = visitor or f"198.51.100.{self._visitors}"
        query = f"?provider={provider}" if provider else ""
        status, body = await asyncio.to_thread(
            self.get, f"/api/sign-in/start{query}", visitor, visitor_login.HEADER, "start",
        )
        return {**json.loads(body), "visitor": visitor, "status": status}

    async def outcome(self, begun: dict[str, Any]) -> dict[str, Any]:
        """Ask how the sign-in *begun* stands, as its page does, until it has ended.

        Returns:
            The daemon's last answer to ``/api/sign-in/poll``.
        """
        async with asyncio.timeout(EVENT_SECONDS):
            while True:
                status, body = await asyncio.to_thread(
                    self.get, "/api/sign-in/poll", begun["visitor"], visitor_login.HEADER,
                    begun["ticket"],
                )
                self.assertEqual(status, 200, body)
                answer = dict(json.loads(body))
                if answer["status"] != "pending":
                    return answer
                await asyncio.sleep(0.1)

    async def sign_in_as(
        self, email: str, owner: bool | None = False, provider: str = "", visitor: str = "",
    ) -> dict[str, Any]:
        """Sign a visitor in who approves at the identity provider with the account *email*.

        Whose machine it is, is the tunnel server's to say: *owner* has no say here.

        Returns:
            The answer of ``/api/sign-in/poll`` that ended the sign-in.
        """
        assert self.real.issuer is not None
        begun = await self.begin_sign_in(provider, visitor)
        self.assertEqual(begun["status"], 200, begun)
        self.real.issuer.approve(begun["code"], Person(email))
        return await self.outcome(begun)
