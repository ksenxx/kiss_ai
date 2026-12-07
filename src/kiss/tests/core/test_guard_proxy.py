# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the guard proxy, the one way from a guest's programs and browser to the network.

Every test talks to a real proxy process over real sockets.  The rule
refuses every address of the machine the tests run on, so the proxy a
test relays through is a helper started by hand with the test's own
servers named as exceptions (the helper's command line; the daemon's
proxy, :func:`guard_proxy.start`, has none).  ``site`` and ``sink`` are
such servers; ``canary`` is a server no exception names, and a test of a
refusal asserts that nothing ever connected to it.

The helper runs with ``-I -S``, so a coverage tool cannot follow it;
its branches are reached by the tests below, each through a client.

Two branches of the guard exist on Windows only, where
``test_guarded_refuses_every_local_connection_of_the_block`` reaches
them: the connections of asyncio's proactor loop, which report
themselves to the guard, and the two ends of a socket pair, which
Windows connects over loopback.

What no test reaches:

- a name that resolves to a public address and a local one, through the
  resolver: that takes a DNS zone of our own.
  ``test_one_local_address_among_several_refuses_the_name`` therefore
  hands :func:`guard_proxy._verdict` the answers such a name would
  give, the one direct call of a private function in this module;
- the proxy coming back on another port because the old one was taken
  meanwhile, and a helper that cannot be started at all.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import hashlib
import http.server
import netrc
import os
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import certifi
import pytest
import requests.utils

from kiss.core import guard_proxy, user_context
from kiss.tests.conftest import IS_WINDOWS, posix_only

BLOCK = os.urandom(1 << 20)
"""One mebibyte that no compression or caching could make up."""

OCTAL = pytest.param(
    "0177.0.0.1",
    marks=pytest.mark.skipif(
        sys.platform == "darwin",
        reason="the resolver of macOS reads a leading zero as decimal: 177.0.0.1, a public address",
    ),
)
"""127.0.0.1 with its first part in octal, where the resolver reads it so."""

UNREAD = frozenset({"2130706433", "0177.0.0.1", "0x7f.0.0.1", "127.1"} if IS_WINDOWS else ())
"""The spellings of 127.0.0.1 that the system's resolver does not read as an address.
The resolver of Windows reads an IPv4 address in four decimal parts only: one number, an
octal or a hexadecimal part and a short form are names to it, and none of them resolves.
Such a target is refused all the same, as one that cannot be resolved."""

LOCAL = [
    "127.0.0.1", "127.8.9.1", "localhost", "::1",
    "2130706433", OCTAL, "0x7f.0.0.1", "127.1",  # 127.0.0.1 in other spellings
    "::ffff:127.0.0.1", "::ffff:10.0.0.1", "64:ff9b::7f00:1", "64:ff9b::a9fe:a9fe",
    "2002:7f00:1::1", "::7f00:1",
    "169.254.169.254", "fe80::1", "10.0.0.1", "172.16.0.1", "192.168.1.1",
    "fd00:ec2::254", "fec0::1", "0.0.0.0", "::", "100.64.0.1",
    "224.0.0.1", "ff02::1", "240.0.0.1", "255.255.255.255",
]
PUBLIC = ["8.8.8.8", "1.1.1.1", "2606:4700:4700::1111", "::ffff:8.8.8.8", "64:ff9b::808:808"]

TRUSTED = ssl.create_default_context(cafile=certifi.where())
"""Certificates are checked against certifi's roots, as the daemon's own HTTPS client
(httpx) does: the store of a machine may not know the issuer of a public site."""


class _Page(http.server.BaseHTTPRequestHandler):
    """What :class:`Site` answers."""

    protocol_version = "HTTP/1.1"

    def _seen(self) -> None:
        """Record the request with its site."""
        cast(Site, self.server).seen.append((self.path, dict(self.headers.items())))

    def do_GET(self) -> None:
        """Answer ``/`` , ``/big?blocks=N``, ``/redirect?to=URL`` and ``/cut``."""
        self._seen()
        url = urllib.parse.urlsplit(self.path)
        query = dict(urllib.parse.parse_qsl(url.query))
        if url.path == "/redirect":
            self._head(302, 0, {"Location": query["to"]})
        elif url.path == "/cut":  # promises a mebibyte, sends half and hangs up
            self._head(200, len(BLOCK))
            self.wfile.write(BLOCK[: len(BLOCK) // 2])
            self.close_connection = True
        elif url.path == "/big":
            blocks = int(query["blocks"])
            self._head(200, blocks * len(BLOCK))
            for _ in range(blocks):
                self.wfile.write(BLOCK)
        else:
            self._head(200, 8)
            self.wfile.write(b"the site")

    def do_POST(self) -> None:
        """Answer with the SHA-256 of the body."""
        self._seen()
        digest, left = hashlib.sha256(), int(self.headers["Content-Length"])
        while left:
            data = self.rfile.read(min(left, 1 << 16))
            digest.update(data)
            left -= len(data)
        answer = digest.hexdigest().encode()
        self._head(200, len(answer))
        self.wfile.write(answer)

    def _head(self, status: int, length: int, fields: dict[str, str] | None = None) -> None:
        self.send_response(status)
        for name, value in {"Content-Length": str(length), **(fields or {})}.items():
            self.send_header(name, value)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        """Keep the test output free of the access log."""


class Site(http.server.ThreadingHTTPServer):
    """A web site on this machine: what it was asked, and how often it was connected to."""

    daemon_threads = True
    request_queue_size = 256

    def __init__(self, host: str = "127.0.0.1") -> None:
        super().__init__((host, 0), _Page)
        self.seen: list[tuple[str, dict[str, str]]] = []
        self.connections = 0
        self.port = self.server_address[1]
        threading.Thread(target=self.serve_forever, args=(0.01,), daemon=True).start()

    def get_request(self) -> tuple[socket.socket, object]:
        """Count the connection, then accept it as usual."""
        request = super().get_request()
        self.connections += 1
        return request


class Sink:
    """A TCP server that reads a connection to its end, answers what it got and hangs up."""

    def __init__(self) -> None:
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        self.ended: list[str] = []
        """How each connection ended: ``eof`` or the name of the error."""
        self.received = 0
        """Bytes that have arrived so far, on all connections."""
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                connection = self.listener.accept()[0]
            except OSError:
                return
            threading.Thread(target=self._serve, args=(connection,), daemon=True).start()

    def _serve(self, connection: socket.socket) -> None:
        digest, size = hashlib.sha256(), 0
        try:
            with connection:
                while data := connection.recv(1 << 16):
                    digest.update(data)
                    size += len(data)
                    self.received += len(data)
                connection.sendall(f"{size} {digest.hexdigest()}".encode())
        except OSError as error:
            self.ended.append(type(error).__name__)
        else:
            self.ended.append("eof")


@dataclass
class World:
    """The servers of a test and the proxy that lets ``site`` and ``sink`` through."""

    site: Site
    canary: Site
    sink: Sink
    proxy: int


def launch(*excepted: str) -> tuple[subprocess.Popen[bytes], int]:
    """Start a helper by hand, as :func:`guard_proxy.start` does, with *excepted* let through."""
    command = [sys.executable, "-I", "-S", "-B", guard_proxy.__file__, "0", *excepted]
    helper = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert helper.stdout is not None
    return helper, int(helper.stdout.readline())


@pytest.fixture
def world() -> Iterator[World]:
    """The servers, and a proxy that ends when its standard input does."""
    site, canary, sink = Site(), Site(), Sink()
    helper, port = launch(f"127.0.0.1:{site.port}", f"127.0.0.1:{sink.port}")
    try:
        yield World(site, canary, sink, port)
    finally:
        assert helper.stdin is not None
        helper.stdin.close()
        assert helper.wait(30) == 0
        site.shutdown()
        canary.shutdown()
        sink.listener.close()


@pytest.fixture(scope="module", autouse=True)
def daemon_proxy_stopped() -> Iterator[None]:
    """End the proxy :func:`guard_proxy.start` left running, as the daemon does when it exits."""
    yield
    guard_proxy._stop()


@pytest.fixture(scope="module")
def network() -> None:
    """Skip the test on a machine that cannot reach a public site."""
    try:
        socket.create_connection(("example.com", 443), 10).close()
    except OSError as error:
        pytest.skip(f"no network: {error}")


def fetch(proxy: int, url: str, data: bytes | None = None) -> tuple[int, bytes]:
    """Ask for *url* through the proxy, following redirects; return the status and the body."""
    address = f"http://127.0.0.1:{proxy}"
    handler = urllib.request.ProxyHandler({"http": address, "https": address})
    trusted = urllib.request.HTTPSHandler(context=TRUSTED)
    try:
        with urllib.request.build_opener(handler, trusted).open(url, data, 60) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def said(proxy: int, request: bytes) -> bytes:
    """Send *request* and nothing more to the proxy; return all it answers until it hangs up."""
    with socket.create_connection(("127.0.0.1", proxy), 90) as connection:
        connection.sendall(request)
        connection.shutdown(socket.SHUT_WR)
        return b"".join(iter(functools.partial(connection.recv, 1 << 16), b""))


def tunnel(proxy: int, host: str, port: int) -> socket.socket:
    """Open a tunnel to *host*:*port* and return its socket, the proxy's answer read off."""
    connection = socket.create_connection(("127.0.0.1", proxy), 60)
    connection.sendall(f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode())
    head = b""
    while not head.endswith(b"\r\n\r\n"):
        head += connection.recv(1)
    assert head == b"HTTP/1.1 200 Connection established\r\n\r\n"
    return connection


def through_tunnel(proxy: int, port: int, path: str) -> bytes:
    """GET *path* of the site at *port* through a tunnel; return the body, read to the end."""
    with tunnel(proxy, "127.0.0.1", port) as connection:
        connection.sendall(f"GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n".encode())
        answer = b"".join(iter(functools.partial(connection.recv, 1 << 16), b""))
    return answer.partition(b"\r\n\r\n")[2]


def downloaded(proxy: int, site: int, blocks: int, tunnelled: bool) -> str:
    """Download *blocks* mebibytes from the site, in a tunnel or as a request; return the digest."""
    path = f"/big?blocks={blocks}"
    if tunnelled:
        return hashlib.sha256(through_tunnel(proxy, site, path)).hexdigest()
    return hashlib.sha256(fetch(proxy, f"http://127.0.0.1:{site}{path}")[1]).hexdigest()


def attempt(*target: object) -> str:
    """Connect to *target* the way client libraries do; return ``connected`` or the error."""
    try:
        socket.create_connection(target, 30).close()  # type: ignore[arg-type]
    except OSError as error:
        return f"{type(error).__name__}: {error}"
    return "connected"


def attempt_raw(family: int, target: object) -> str:
    """Hand *target* to a socket of *family* as it is; return ``connected`` or the error."""
    with socket.socket(family) as sock:
        try:
            sock.connect(target)  # type: ignore[arg-type]
        except OSError as error:
            return f"{type(error).__name__}: {error}"
    return "connected"


async def attempt_asyncio(port: int) -> str:
    """Open an asyncio connection to *port* of this machine inside a guarded block."""
    with guard_proxy.guarded():
        try:
            (await asyncio.open_connection("127.0.0.1", port))[1].close()
        except OSError as error:
            return f"{type(error).__name__}: {error}"
    return "connected"


def own_address() -> str:
    """Return the address this machine has on its network; skip the test when it has none."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))  # sends nothing: asks the kernel for the route
            return str(probe.getsockname()[0])
    except OSError as error:
        pytest.skip(f"no network interface: {error}")


# ---- the rule ----


@pytest.mark.parametrize("host", LOCAL)
def test_local_addresses_are_refused_in_every_spelling(host: str) -> None:
    why = guard_proxy.refused(host, 443)
    if host in UNREAD:
        assert why.startswith(f"{host} cannot be resolved: ")
    else:
        assert why.startswith(host) and why.endswith("guests reach public addresses only")


@pytest.mark.parametrize("host", PUBLIC)
def test_public_addresses_pass(host: str) -> None:
    assert guard_proxy.refused(host, 443) == ""


def test_refusal_names_what_the_address_is() -> None:
    kinds = {
        "127.0.0.1": "127.0.0.1 is an address of this machine",
        "127.8.9.1": "127.8.9.1 is a loopback address",
        "2130706433": "2130706433 resolves to 127.0.0.1, an address of this machine",
        "169.254.169.254": "169.254.169.254 is a link-local address",
        "192.168.1.1": "192.168.1.1 is a private address",
        "fd00:ec2::254": "fd00:ec2::254 is a private address",
        "0.0.0.0": "0.0.0.0 is the unspecified address",
        "224.0.0.1": "224.0.0.1 is a multicast address",
        "fec0::1": "fec0::1 is a site-local address",
        "240.0.0.1": "240.0.0.1 is a reserved address",
        "100.64.0.1": "100.64.0.1 is not a public address",
        "64:ff9b::a9fe:a9fe": "64:ff9b::a9fe:a9fe is a link-local address",
    }
    for host, text in kinds.items():
        if host not in UNREAD:
            assert guard_proxy.refused(host, 80) == f"{text}: guests reach public addresses only"
    # A name is called by its first address: ::1 where the resolver puts IPv6 first (macOS).
    first = socket.getaddrinfo("localhost", 80, type=socket.SOCK_STREAM)[0][4][0]
    assert first in ("127.0.0.1", "::1")
    assert guard_proxy.refused("localhost", 80) == (
        f"localhost resolves to {first}, an address of this machine: "
        "guests reach public addresses only"
    )


def test_this_machines_own_address_and_name_are_refused() -> None:
    address = own_address()
    assert guard_proxy.refused(address, 80).startswith(f"{address} is an address of this machine")
    assert guard_proxy.refused(socket.gethostname(), 80) != ""
    with guard_proxy.guarded():  # asked inside the guard, the answer is the same
        why = guard_proxy.refused(address, 80)
        assert why.startswith(f"{address} is an address of this machine")
        assert guard_proxy.refused("127.0.0.1", 80).startswith("127.0.0.1 is an address of this")


def test_what_is_no_target_is_refused() -> None:
    assert "cannot be resolved" in guard_proxy.refused("no-such-host.invalid", 443)
    assert "cannot be resolved" in guard_proxy.refused("a" * 70 + ".example", 443)
    for host, port in (("", 80), ("example.com", 0), ("example.com", 65536), ("example.com", -1)):
        assert guard_proxy.refused(host, port) == f"{host}:{port} is not a host and a port"


def test_one_local_address_among_several_refuses_the_name() -> None:
    public = (socket.AF_INET, ("8.8.8.8", 443))
    local = (socket.AF_INET6, ("::ffff:127.0.0.1", 443, 0, 0))
    why = guard_proxy._verdict("two.example", [public, local], frozenset())
    assert why.startswith("two.example resolves to ::ffff:127.0.0.1, an address of this machine")
    assert guard_proxy._verdict("two.example", [public, public], frozenset()) == ""


def test_proxy_env_sends_everything_through_the_proxy() -> None:
    assert guard_proxy.proxy_env(8123) == {
        "HTTP_PROXY": "http://127.0.0.1:8123", "http_proxy": "http://127.0.0.1:8123",
        "HTTPS_PROXY": "http://127.0.0.1:8123", "https_proxy": "http://127.0.0.1:8123",
        "ALL_PROXY": "http://127.0.0.1:8123", "all_proxy": "http://127.0.0.1:8123",
        "NO_PROXY": "", "no_proxy": "",
    }


# ---- the proxy ----


def test_a_request_is_sent_on_with_the_path_and_the_urls_host(world: World) -> None:
    site = f"127.0.0.1:{world.site.port}"
    assert fetch(world.proxy, f"http://user:secret@{site}/page?x=1&y=2") == (200, b"the site")
    path, fields = world.site.seen[0]
    assert path == "/page?x=1&y=2"
    assert fields["Host"] == site and fields["Connection"] == "close"
    assert not {"Proxy-Connection", "Proxy-Authorization"} & set(fields)
    body = BLOCK[:300_000]
    digest = hashlib.sha256(body).hexdigest().encode()
    assert fetch(world.proxy, f"http://{site}/digest", body) == (200, digest)
    head = b"GET http://%b HTTP/1.0\r\nHost: elsewhere.example\r\nProxy-Connection: close\r\n\r\n"
    assert said(world.proxy, head % site.encode()).endswith(b"the site")
    path, fields = world.site.seen[2]
    assert path == "/" and fields["Host"] == site and "Proxy-Connection" not in fields


def test_a_tunnel_carries_bytes_both_ways_and_the_end_of_each(world: World) -> None:
    assert through_tunnel(world.proxy, world.site.port, "/") == b"the site"
    # The client ends its side first and still gets the answer: each end is carried on its own.
    with tunnel(world.proxy, "127.0.0.1", world.sink.port) as connection:
        connection.sendall(BLOCK)
        connection.shutdown(socket.SHUT_WR)
        answer = b"".join(iter(functools.partial(connection.recv, 1 << 16), b""))
    assert answer.decode() == f"{len(BLOCK)} {hashlib.sha256(BLOCK).hexdigest()}"
    assert world.sink.ended == ["eof"]


def test_what_the_client_sends_with_its_connect_is_not_lost(world: World) -> None:
    request = f"CONNECT 127.0.0.1:{world.sink.port} HTTP/1.1\r\n\r\nearly".encode()
    with socket.create_connection(("127.0.0.1", world.proxy), 60) as connection:
        connection.sendall(request)
        connection.shutdown(socket.SHUT_WR)
        answer = b"".join(iter(functools.partial(connection.recv, 1 << 16), b""))
    assert answer.endswith(f"5 {hashlib.sha256(b'early').hexdigest()}".encode())


@pytest.mark.parametrize(
    "host", ["127.0.0.1", "localhost", "2130706433", OCTAL, "[::ffff:127.0.0.1]", "[::1]"]
)
def test_a_local_target_is_refused_and_never_connected_to(world: World, host: str) -> None:
    status, why = fetch(world.proxy, f"http://{host}:{world.canary.port}/")
    if host in UNREAD:  # no address to the resolver: a target that does not resolve
        assert status == 502 and b"cannot be resolved" in why
        refusal = b"HTTP/1.1 502 Bad Gateway\r\n"
    else:
        assert status == 403 and why.endswith(b"guests reach public addresses only\n")
        refusal = b"HTTP/1.1 403 Forbidden\r\n"
    answer = said(world.proxy, f"CONNECT {host}:{world.canary.port} HTTP/1.1\r\n\r\n".encode())
    assert answer.startswith(refusal) and answer.endswith(why)
    assert world.canary.connections == 0


def test_the_proxy_does_not_connect_to_itself_or_to_this_machines_address(world: World) -> None:
    answer = said(world.proxy, f"CONNECT 127.0.0.1:{world.proxy} HTTP/1.1\r\n\r\n".encode())
    assert answer.startswith(b"HTTP/1.1 403 ")
    address = own_address()
    outside = Site(address)
    try:
        status, why = fetch(world.proxy, f"http://{address}:{outside.port}/")
        assert status == 403 and why.startswith(f"{address} is an address of this machine".encode())
        answer = said(world.proxy, f"CONNECT {address}:{outside.port} HTTP/1.1\r\n\r\n".encode())
        assert answer.startswith(b"HTTP/1.1 403 ") and outside.connections == 0
    finally:
        outside.shutdown()


def test_a_redirect_to_a_local_address_is_refused(world: World) -> None:
    target = urllib.parse.quote(f"http://127.0.0.1:{world.canary.port}/", safe="")
    status, why = fetch(world.proxy, f"http://127.0.0.1:{world.site.port}/redirect?to={target}")
    assert status == 403 and b"127.0.0.1 is an address of this machine" in why
    assert world.site.connections == 1 and world.canary.connections == 0


def test_many_large_transfers_at_once(world: World) -> None:
    proxy, site, blocks = world.proxy, world.site.port, 16
    whole = hashlib.sha256(BLOCK * blocks).hexdigest()
    upload = BLOCK * 8
    sent = (200, hashlib.sha256(upload).hexdigest().encode())
    with ThreadPoolExecutor(40) as clients:
        downloads = [clients.submit(downloaded, proxy, site, blocks, n % 2 == 0) for n in range(32)]
        url = f"http://127.0.0.1:{site}/digest"
        uploads = [clients.submit(fetch, proxy, url, upload) for _ in range(8)]
        assert [download.result(300) for download in downloads] == [whole] * 32
        assert [uploaded.result(300) for uploaded in uploads] == [sent] * 8
    assert fetch(proxy, f"http://127.0.0.1:{site}/") == (200, b"the site")


def test_a_side_that_hangs_up_ends_the_other(world: World) -> None:
    # The target hangs up in the middle of its answer: the client gets what there was, and the end.
    assert through_tunnel(world.proxy, world.site.port, "/cut") == BLOCK[: len(BLOCK) // 2]
    # The client resets its connection in the middle of an upload: the target's side ends too.
    connection = tunnel(world.proxy, "127.0.0.1", world.sink.port)
    connection.sendall(BLOCK)
    # On macOS once what it sent has arrived: on loopback that system loses a reset that
    # overtakes data, and the other end then learns nothing at all.
    deadline = time.monotonic() + 30
    while (
        sys.platform == "darwin"
        and world.sink.received < len(BLOCK)
        and time.monotonic() < deadline
    ):
        time.sleep(0.01)
    connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
    connection.close()
    deadline = time.monotonic() + 30
    while not world.sink.ended and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(world.sink.ended) == 1
    assert fetch(world.proxy, f"http://127.0.0.1:{world.site.port}/") == (200, b"the site")


@pytest.mark.parametrize(
    "request_",
    [
        b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",  # a request for the proxy itself
        b"GET https://example.com/ HTTP/1.1\r\n\r\n",
        b"GET ftp://example.com/ HTTP/1.1\r\n\r\n",
        b"GET http:/// HTTP/1.1\r\n\r\n",
        b"GET http://example.com:port/ HTTP/1.1\r\n\r\n",
        b"CONNECT example.com HTTP/1.1\r\n\r\n",
        b"CONNECT example.com:https HTTP/1.1\r\n\r\n",
        b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n",
        b"hello\r\n\r\n",
        # Named: the id of a test goes into an environment variable (PYTEST_CURRENT_TEST),
        # and Windows takes none of more than 32,767 characters.
        pytest.param(
            b"GET http://example.com/ HTTP/1.1\r\nX-Long: " + b"x" * 70_000 + b"\r\n\r\n",
            id="a head of more than 64 KiB",
        ),
    ],
)
def test_what_is_no_proxy_request_is_answered_400(world: World, request_: bytes) -> None:
    assert said(world.proxy, request_).startswith(b"HTTP/1.1 400 Bad Request\r\n")


def test_a_target_that_does_not_resolve_or_answer_is_a_502(world: World) -> None:
    status, why = fetch(world.proxy, "http://no-such-host.invalid/")
    assert status == 502 and b"cannot be resolved" in why
    answer = said(world.proxy, b"CONNECT example.com:0 HTTP/1.1\r\n\r\n")
    assert answer.startswith(b"HTTP/1.1 502 Bad Gateway\r\n")
    with socket.create_server(("127.0.0.1", 0)) as taken:
        closed = taken.getsockname()[1]
    helper, port = launch(f"127.0.0.1:{closed}")
    try:
        assert fetch(port, f"http://127.0.0.1:{closed}/") == (
            502, f"127.0.0.1:{closed} does not answer\n".encode(),
        )
    finally:
        helper.kill()
        helper.wait()


def test_a_client_that_says_nothing_or_half_a_request_harms_nobody(world: World) -> None:
    silent = socket.create_connection(("127.0.0.1", world.proxy), 60)
    assert said(world.proxy, b"") == b"" == said(world.proxy, b"GET http://exam")
    assert fetch(world.proxy, f"http://127.0.0.1:{world.site.port}/") == (200, b"the site")
    silent.close()


@pytest.mark.slow
def test_a_client_that_never_finishes_its_request_is_hung_up_on(world: World) -> None:
    with socket.create_connection(("127.0.0.1", world.proxy), 90) as connection:
        connection.sendall(b"CONNECT example.com:443 HTTP/1.1\r\n")
        started = time.monotonic()
        assert connection.recv(1) == b""
    assert 55 < time.monotonic() - started < 85


# ---- the daemon's proxy ----


def test_start_is_one_proxy_for_every_caller_and_comes_back_on_its_port(world: World) -> None:
    with ThreadPoolExecutor(8) as callers:
        started = [callers.submit(guard_proxy.start) for _ in range(8)]
    assert len({caller.result() for caller in started}) == 1
    port = guard_proxy.start()
    # No exception for the daemon's proxy: the site the other proxy lets through is refused.
    assert fetch(port, f"http://127.0.0.1:{world.site.port}/")[0] == 403
    helper = guard_proxy._helper
    assert helper is not None
    helper.kill()
    helper.wait()
    assert guard_proxy.start() == port
    assert fetch(port, f"http://127.0.0.1:{world.site.port}/")[0] == 403
    assert world.site.connections == 0


def test_the_proxy_ends_when_its_daemon_is_killed() -> None:
    script = (
        "import time; from kiss.core import guard_proxy\n"
        "print(guard_proxy.start(), flush=True); time.sleep(600)"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry)}
    daemon = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, env=env)
    assert daemon.stdout is not None
    port = int(daemon.stdout.readline())
    socket.create_connection(("127.0.0.1", port), 60).close()
    daemon.kill()
    daemon.wait()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), 60).close()
        except ConnectionRefusedError:
            return
        time.sleep(0.05)
    pytest.fail("the proxy outlived its daemon")


def test_a_public_site_is_reached_by_a_program_given_the_proxys_environment(network: None) -> None:
    port = guard_proxy.start()
    assert fetch(port, "http://example.com/")[0] == 200
    assert fetch(port, "https://example.com/")[0] == 200
    script = "import urllib.request; print(urllib.request.urlopen('https://example.com/').status)"
    trusted = {"SSL_CERT_FILE": certifi.where()}
    # Windows makes no TLS context without SYSTEMROOT; the proxy's own helper is given it too.
    system = {name: os.environ[name] for name in ("SYSTEMROOT",) if name in os.environ}
    env = {**guard_proxy.proxy_env(port), "PATH": os.environ["PATH"], **trusted, **system}
    done = subprocess.run([sys.executable, "-I", "-c", script], env=env, capture_output=True)
    assert done.stdout.strip() == b"200", done.stderr


# ---- connections of the daemon's own code ----


def test_guarded_refuses_every_local_connection_of_the_block(world: World) -> None:
    port = world.canary.port
    refused = "PermissionError: 127.0.0.1 is an address of this machine: guests reach public"
    assert asyncio.run(attempt_asyncio(port)).startswith(refused)
    with guard_proxy.guarded():
        assert attempt("127.0.0.1", port).startswith(refused)
        assert attempt("localhost", port).startswith(refused)
        assert attempt_raw(socket.AF_INET, ("localhost", port)).startswith(
            "PermissionError: localhost is a name that was not resolved"
        )
        assert attempt_raw(socket.AF_INET, (b"a.io", port)).startswith("PermissionError: b'a.io'")
        with ThreadPoolExecutor(1) as other:  # a thread that is given the block's context
            inherited = other.submit(contextvars.copy_context().run, attempt, "127.0.0.1", port)
            assert inherited.result().startswith(refused)
        with pytest.raises(urllib.error.URLError, match="an address of this machine"):
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=30)
        with guard_proxy.guarded():
            assert attempt("127.0.0.1", port).startswith(refused)
        assert attempt("127.0.0.1", port).startswith(refused)
        # A loop made inside the block: the two ends of its socket pair, which Windows
        # connects over loopback, are no connection of the block's.
        assert asyncio.run(attempt_asyncio(port)).startswith(refused)
    assert world.canary.connections == 0
    assert attempt("127.0.0.1", port) == "connected"


@posix_only("Python has no Unix sockets (socket.AF_UNIX) on Windows")
def test_guarded_refuses_a_unix_socket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # By a relative name: the address of a Unix socket holds 104 bytes on macOS, and the
    # folder of the test is longer there.
    monkeypatch.chdir(tmp_path)
    path = "s"
    with socket.socket(socket.AF_UNIX) as unix:
        unix.bind(path)
        unix.listen()
        with guard_proxy.guarded():
            assert attempt_raw(socket.AF_UNIX, path).startswith("PermissionError: a connection to")
        assert attempt_raw(socket.AF_UNIX, path) == "connected"


def test_guarded_for_guest_holds_a_guest_and_leaves_the_owner_alone(
    world: World, tmp_path: Path,
) -> None:
    site, canary = world.site.port, world.canary.port
    a_guest = user_context.UserContext("a@example.com", tmp_path / "store", tmp_path / "home")
    refused = "PermissionError: 127.0.0.1 is an address of this machine: guests reach public"
    with guard_proxy.guarded_for_guest():  # the owner may name a server of this machine
        assert attempt("127.0.0.1", site) == "connected"
    with user_context.use(a_guest), guard_proxy.guarded_for_guest():
        assert attempt("127.0.0.1", site).startswith(refused)
        assert attempt("127.0.0.1", canary).startswith(refused)
    with guard_proxy.guarded_for_guest():  # the guest's block left nothing behind
        assert attempt("127.0.0.1", site) == "connected"
    assert world.canary.connections == 0


def test_guarded_adds_no_login_of_the_machines_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The account's netrc file has a login for every host; requests adds
    # such a login to a request, over the credential the caller gave.
    (tmp_path / ".netrc").write_text("default login owner password of-the-owner\n")
    (tmp_path / "elsewhere").write_text("default login owner password of-the-owner\n")
    a_guest = user_context.UserContext("a@example.com", tmp_path / "store", tmp_path / "home")
    login = ("owner", "of-the-owner")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # what expanduser reads on Windows
    monkeypatch.delenv("NETRC", raising=False)
    (tmp_path / "home" / "sub").mkdir(parents=True)
    if not IS_WINDOWS:  # making a link takes a privilege there
        os.symlink(tmp_path / "home" / "sub", tmp_path / "link")
    for named in ("", str(tmp_path / "elsewhere"), "~/elsewhere"):
        if named:
            monkeypatch.setenv("NETRC", named)
        assert requests.utils.get_netrc_auth("https://example.com/") == login
        with guard_proxy.guarded_for_guest():  # the owner's own requests keep it
            assert requests.utils.get_netrc_auth("https://example.com/") == login
        with user_context.use(a_guest), guard_proxy.guarded_for_guest():
            assert requests.utils.get_netrc_auth("https://example.com/") is None
            with pytest.raises(PermissionError, match="not read for a guest"):
                netrc.netrc(os.path.expanduser(named) if named else None)
            # It is that file under every spelling of its path; Windows has many for one file.
            with pytest.raises(PermissionError, match="not read for a guest"):
                open(os.path.join(tmp_path, ".", ".netrc"))
            # Another file of that name, the guest's own, is a file like any other.
            (tmp_path / "home").mkdir(exist_ok=True)
            (tmp_path / "home" / ".netrc").write_text("machine a.example login a password b\n")
            assert netrc.netrc(str(tmp_path / "home" / ".netrc")).hosts == {
                "a.example": ("a", "", "b"),
            }
            # So it is by a path that is spelled like the account's and leads elsewhere:
            # after a link, ``..`` is the folder the link is in only by the text.
            if not IS_WINDOWS:
                with open(tmp_path / "link" / ".." / ".netrc") as guests_own:
                    assert guests_own.read() == "machine a.example login a password b\n"
        assert requests.utils.get_netrc_auth("https://example.com/") == login
    if not IS_WINDOWS:  # a setting spelled like the account's file but leading to another
        monkeypatch.setenv("NETRC", str(tmp_path / "link" / ".." / ".netrc"))
        with user_context.use(a_guest), guard_proxy.guarded_for_guest():
            with pytest.raises(PermissionError, match="not read for a guest"):
                open(tmp_path / ".netrc")


@pytest.mark.parametrize(("setting", "host", "port"), [
    ("http://owner:of-the-owner@1.1.1.1:3128", "1.1.1.1", 3128),
    ("http://owner:of-the-owner@1.1.1.1:3128/", "1.1.1.1", 3128),
    ("http://owner@1.1.1.1:3128", "1.1.1.1", 3128),
    # Without a scheme, as urllib, requests, httpx and slack_sdk take it as well.
    ("owner:of-the-owner@1.1.1.1:3128", "1.1.1.1", 3128),
    ("owner:of://the@owner@1.1.1.1:3128", "1.1.1.1", 3128),
    ("owner:of-the-owner@[2606:4700:4700::1111]:3128", "2606:4700:4700::1111", 3128),
    # No port named: the client picks one by the kind of proxy, so every port of it is one.
    ("owner:of-the-owner@1.1.1.1", "1.1.1.1", 80),
    ("socks5://owner:of-the-owner@1.1.1.1", "1.1.1.1", 1080),
])
@pytest.mark.parametrize("variable", ["HTTPS_PROXY", "http_proxy", "ALL_PROXY"])
def test_guarded_uses_no_proxy_login_of_the_machines_account(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    variable: str, setting: str, host: str, port: int,
) -> None:
    # HTTP clients take a proxy from the environment on their own and send its
    # login with every request (slack_sdk, requests, urllib): a guest's request
    # would travel under the owner's name there.  A proxy named without a login
    # is the machine's way out and stays one, also on another port of the
    # address a login is named for.  No connection is waited for: the rule is
    # applied before anything is sent.
    a_guest = user_context.UserContext("a@example.com", tmp_path / "store", tmp_path / "home")
    for name in [name for name in os.environ if name.lower().endswith("_proxy")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv(variable, setting)
    monkeypatch.setenv("ftp_proxy", "http://9.9.9.9:8080")
    monkeypatch.setenv("RSYNC_PROXY", "owner:of-the-owner@9.9.9.9:rsync")  # no client can use it

    def connect(host: str, port: int) -> int:
        with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as sock:
            sock.setblocking(False)
            return sock.connect_ex((host, port))

    with guard_proxy.guarded_for_guest():  # the owner's own requests keep it
        assert isinstance(connect(host, port), int)
    with user_context.use(a_guest), guard_proxy.guarded_for_guest():
        with pytest.raises(PermissionError, match="proxy login .* not used for a guest"):
            connect(host, port)
        assert isinstance(connect("9.9.9.9", 8080), int)
        if ":3128" in setting:
            assert isinstance(connect(host, 8080), int)
        # A proxy whose address cannot be told is every address there is.
        named = f"[{host}]" if ":" in host else host
        monkeypatch.setenv(variable, setting.replace(named, "no-such-proxy.invalid"))
        with pytest.raises(PermissionError, match="no-such-proxy.invalid cannot be resolved"):
            connect("9.9.9.9", 8080)


_GUEST_HELPER = """
import _thread, socket, sys, threading
from concurrent.futures import ThreadPoolExecutor
from kiss.core import guard_proxy

def attempt(port):
    try:
        socket.create_connection(("127.0.0.1", port), 30).close()
    except OSError as error:
        return f"{type(error).__name__}: {error}"
    return "connected"

def say(port):
    print(attempt(port), flush=True)

site, canary = int(sys.argv[1]), int(sys.argv[2])
say(site)
guard_proxy.guard_process()
say(canary)
with ThreadPoolExecutor(1) as pool:
    pool.submit(say, canary).result()
thread = threading.Thread(target=say, args=(canary,))
thread.start()
thread.join()

ended = threading.Event()

def tell(unraisable):
    print(f"{type(unraisable.exc_value).__name__}: {unraisable.exc_value}", flush=True)
    ended.set()

sys.unraisablehook = tell  # where the error of a thread without Python code under it goes
_thread.start_new_thread(socket.socket().connect, (("127.0.0.1", canary),))
ended.wait(30)
"""


def test_guard_process_holds_every_thread_of_a_helper_process(world: World) -> None:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry)}
    ports = [str(world.site.port), str(world.canary.port)]
    helper = subprocess.run(
        [sys.executable, "-c", _GUEST_HELPER, *ports], env=env, capture_output=True, text=True,
    )
    refused = "PermissionError: 127.0.0.1 is an address of this machine: guests reach public"
    before, *after = helper.stdout.splitlines()
    assert before == "connected", helper.stderr
    # Its main thread, a pool thread, a plain thread and one that starts in compiled code (its
    # connection has no Python caller): none inherits a context.
    assert [line.startswith(refused) for line in after] == [True] * 4, helper.stdout
    assert world.canary.connections == 0


def test_guarded_lets_a_public_connection_through(network: None) -> None:
    with guard_proxy.guarded():
        url = "https://example.com/"
        with urllib.request.urlopen(url, timeout=60, context=TRUSTED) as response:
            assert response.status == 200
