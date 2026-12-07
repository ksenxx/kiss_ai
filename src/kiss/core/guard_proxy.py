# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The guard proxy: the one way from a guest's programs and browser to the network.

Every guest of a machine works on the owner's machine, under the owner's
OS account.  A connection from that machine to itself (the daemon's own
port, which takes a loopback peer for the owner; a local database; the
metadata service of a cloud machine, which hands out the machine's
credentials) or to the private network around it is one a guest must not
get.  The kernel sandbox cannot tell addresses apart, so a guest's
programs get no network of their own (:mod:`kiss.core.sandbox`) and a
guest's browser no direct route: both are given this proxy, and the
proxy connects only where :func:`refused` allows.

**The rule** (:func:`refused`).  A target is a host and a port.  The
host is resolved with the system's resolver whatever its spelling (a
name, ``127.0.0.1``, ``2130706433``, ``0177.0.0.1``,
``::ffff:127.0.0.1``): what is judged is each address the resolver
returns, and the proxy connects to exactly such an address, never to the
name again.  A target is refused when one of its addresses is not a
public one: loopback, link-local, private, unique-local, unspecified,
multicast, reserved, carrier-grade NAT, an IPv4 address of those kinds
written as an IPv6 one (mapped, or as a NAT64 gateway is asked for it),
or an address of this machine.  One such address among several refuses
the name: a name that answers with a public address and a local one is
how a client is turned against the machine it runs on.  Every request is
judged on its own, so a redirect to a local address is refused when the
client follows it, and a name that answers differently the next time
gains nothing.

Code of the daemon that connects somewhere a guest named (the address of
a remote MCP server, the base URL of a connector) is held to the same
rule inside :func:`guarded` (:func:`guarded_for_guest` where the same
code also runs for the owner): there every connection the calling thread
or task makes is judged by the address it really goes to, redirects
included, and :func:`refused` gives the reason beforehand.  A helper
process that works for one guest holds all of itself to the rule
(:func:`guard_process`).

**The proxy** (:func:`start`) is a helper process of the daemon, not a
thread of it.  Every tunnel takes two file descriptors and a guest's
program may open as many tunnels as it likes: in a process of its own
they come out of the helper's limit, not out of the daemon's.  Relaying
large transfers takes processor time, which a thread would take from the
daemon's event loop.  And a fault of the proxy ends the proxy only;
:func:`start` then starts it again on the same port.  The helper is this
file run by path (standard library only, none of the daemon's
environment), holds no secret, listens on ``127.0.0.1`` only and ends
with the daemon: it exits when its standard input, a pipe that only the
daemon holds, is closed.

It speaks HTTP/1.1 as a forward proxy.  ``CONNECT host:port`` opens a
tunnel (HTTPS, WebSockets, git); a request for an ``http://`` URL is
sent on with ``Connection: close``, one request per connection.  A
refused target is answered ``403`` with the reason, a target that does
not resolve or does not answer ``502``, anything else ``400``.  Nothing
is logged: where a guest connects is the guest's business.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import functools
import http
import ipaddress
import os
import socket
import subprocess
import sys
import threading
import urllib.parse
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from typing import Any

Address = ipaddress.IPv4Address | ipaddress.IPv6Address
Answer = tuple[int, tuple[Any, ...]]
"""An address a name resolved to: the socket family and the socket address to connect to."""
Exceptions = frozenset[tuple[str, int]]
"""Addresses with their ports that a helper started by hand lets through (see :func:`_main`)."""

_PUBLIC_ONLY = "guests reach public addresses only"
_NO_NETRC = "the netrc file of this machine's account is not read for a guest"
_NO_PROXY_LOGIN = "the proxy login of this machine's account is not used for a guest"
_KINDS = (
    ("is_unspecified", "the unspecified address"),
    ("is_loopback", "a loopback address"),
    ("is_link_local", "a link-local address"),
    ("is_multicast", "a multicast address"),
    ("is_site_local", "a site-local address"),
    ("is_reserved", "a reserved address"),
    ("is_private", "a private address"),
)
"""Tests of an :mod:`ipaddress` address, in the order asked, and what a refusal calls it."""
_NAT64 = ipaddress.IPv6Network("64:ff9b::/96")
"""The IPv6 addresses that stand for an IPv4 address behind a NAT64 gateway (RFC 6052)."""

_BUFFER = 64 * 1024
"""Bytes read at a time, and the most a request head may have."""
_HEAD_SECONDS = 60.0
"""How long a client may take to send its request head."""
_CONNECT_SECONDS = 20.0
"""How long one address may take to accept a connection."""
_BACKLOG = 1024
"""Connections that may wait to be accepted: a package installer opens dozens at once."""
_RESOLVERS = 32
"""Names resolved at the same time; a name that is slow to resolve holds one of them."""
_DESCRIPTORS = 65536
"""The file descriptor limit the helper asks for: two descriptors a tunnel."""
_DROPPED = frozenset({b"host", b"connection", b"proxy-connection", b"proxy-authorization"})
"""Header fields of a forwarded request that are replaced or meant for the proxy."""

_lock = threading.Lock()
_helper: subprocess.Popen[bytes] | None = None
_port = 0
_guarded: ContextVar[bool] = ContextVar("kiss_guard_proxy_guarded", default=False)
_judging: ContextVar[bool] = ContextVar("kiss_guard_proxy_judging", default=False)
_whole_process = False
_hooked = False


def refused(host: str, port: int) -> str:
    """Return ``''`` when a guest may connect to *host* at *port*, else why not.

    The one rule of the proxy, for code of the daemon that is about to
    connect somewhere a guest named.  The answer is about the addresses
    the name has now; :func:`guarded` holds the connection itself to it.

    Args:
        host: A name or an address in any spelling, without brackets.
        port: The TCP port.

    Returns:
        ``''``, or a sentence that names the host and what is wrong with
        it: it does not resolve, or one of its addresses is not a public
        address or is an address of this machine.
    """
    answers, why = _resolved(host, port)
    return why or _verdict(host, answers, frozenset())


def proxy_env(port: int) -> dict[str, str]:
    """Return the environment variables that send a program's connections through the proxy.

    Args:
        port: The port :func:`start` returned.

    Returns:
        ``HTTP_PROXY``, ``HTTPS_PROXY`` and ``ALL_PROXY`` with their
        lower-case twins, all ``http://127.0.0.1:<port>``, and an empty
        ``NO_PROXY`` and ``no_proxy``: nothing goes around the proxy.
    """
    names = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
    return {**dict.fromkeys(names, f"http://127.0.0.1:{port}"), "NO_PROXY": "", "no_proxy": ""}


def start() -> int:
    """Start the proxy unless it runs, and return the loopback port it listens on.

    Safe to call from any thread, as often as wanted: every caller gets
    the port of the one proxy of this process.  A proxy that died is
    started again, on the port it had when that port is still free.

    Raises:
        RuntimeError: The helper process did not come up.
        OSError: It could not be started at all.
    """
    global _helper, _port
    with _lock:
        if _helper is None:
            atexit.register(_stop)
        if _helper is None or _helper.poll() is not None:
            _helper, _port = _launch(_port)
        return _port


@contextlib.contextmanager
def guarded() -> Iterator[None]:
    """Hold every connection the block makes to the rule of :func:`refused`.

    For code of the daemon that connects, in a guest's name, to an
    address the guest chose.  Inside the block (in the calling thread or
    asyncio task, and in what inherits its context) a socket connects
    only to a public address that is not this machine's: the address is
    judged when the connection is made, after the name was resolved, so
    it holds for every redirect a client library follows and for a name
    that resolves differently than it did for :func:`refused`.  A Unix
    socket and a host that is still a name are refused as well.  A
    refused connection raises :class:`PermissionError` with the reason,
    an :class:`OSError` like any failed connection.  The netrc file of
    the machine's account cannot be opened either, so a client library
    that reads it (``requests``) adds no login of the owner's to a
    guest's request.  For the same reason no connection goes to a proxy
    that the daemon's environment names with a login
    (:func:`_login_proxies`); a proxy named without one is used.

    Not covered: a library that connects from compiled code without
    Python's :mod:`socket` module (libpq, gRPC, libcurl), and a thread
    the block starts without its context.
    """
    _hook()
    token = _guarded.set(True)
    try:
        yield
    finally:
        _guarded.reset(token)


@contextlib.contextmanager
def guarded_for_guest() -> Iterator[None]:
    """:func:`guarded` when the calling code runs for a guest; for the owner the block is as it is.

    What a connector or another client of the daemon wraps its connections in:
    the owner may name a server of the local network, a guest may not.
    """
    from kiss.core import user_context  # here only: the helper runs this file without the package

    if user_context.current() is None:
        yield
        return
    with guarded():
        yield


def guard_process() -> None:
    """Hold every connection this process makes from now on to the rule, for good.

    For a helper process of the daemon that works for one guest (a
    module of KISS run as a program on the guest's store): it has no
    guest context to ask, and its worker threads would not inherit a
    :func:`guarded` block.  What :func:`guarded` says about a refused
    connection holds for every thread of the process.
    """
    global _whole_process
    _hook()
    _whole_process = True


def _hook() -> None:
    """Install :func:`_audit` in this process, once; on Windows asyncio's loop reports to it too."""
    global _hooked
    with _lock:
        if not _hooked:
            sys.addaudithook(_audit)
            if sys.platform == "win32":  # pragma: no cover — Windows-only branch
                from asyncio import windows_events

                connect = functools.partialmethod(_reported, windows_events.IocpProactor.connect)
                setattr(windows_events.IocpProactor, "connect", connect)
            _hooked = True


def _reported(  # pragma: no cover — Windows only
    proactor: Any, connect: Any, conn: socket.socket, address: Any
) -> Any:
    """Connect *conn* to *address* as asyncio's loop of Windows does, reported as a socket's is.

    That loop, the proactor, connects with ``ConnectEx`` and ``WSAConnect``
    of compiled code, which raise no ``socket.connect`` event as
    :meth:`socket.socket.connect` does.  Without the event :func:`_audit`
    would judge no connection of an asyncio client there (``httpx``,
    ``aiohttp``, the MCP client).

    Args:
        proactor: The proactor of the loop.
        connect: Its ``connect`` as the standard library has it.
        conn: The socket to connect, named as that method names it.
        address: The socket address to connect it to.

    Returns:
        What *connect* returns: the future of the connection.
    """
    sys.audit("socket.connect", conn, address)
    return connect(proactor, conn, address)


def _audit(event: str, args: tuple[Any, ...]) -> None:
    """Hold what is guarded to the rule: public addresses only, and no login of the account."""
    if event not in ("socket.connect", "open") or _judging.get():
        return
    if not (_whole_process or _guarded.get()):
        return
    if event == "open":
        if _is_netrc(args[0]):
            raise PermissionError(_NO_NETRC)
        return
    sock, address = args
    caller = sys._getframe().f_back  # None in a thread that starts in compiled code
    if caller and caller.f_code is socket.socketpair.__code__:
        # The two ends of a socket pair, which Windows connects over loopback: nobody named them.
        return  # pragma: no cover — Windows only
    if sock.family not in (socket.AF_INET, socket.AF_INET6):
        raise PermissionError(f"a connection to {address!r} is refused: {_PUBLIC_ONLY}")
    host = address[0]
    target = None
    try:
        # Text only: four bytes would be read as an address here and as a name by the socket.
        if isinstance(host, str):
            target = ipaddress.ip_address(host)
        kind = _kind(target) if target else "no address"
    except ValueError:
        kind = "a name that was not resolved"
    if kind:
        raise PermissionError(f"{host!s} is {kind}: {_PUBLIC_ONLY}")
    why = _login_proxy(target, address[1]) if target else ""
    if why:
        raise PermissionError(f"{why}: {_NO_PROXY_LOGIN}")


def _login_proxy(target: Address, port: int) -> str:
    """Return ``''`` unless *target* at *port* may be a proxy the daemon's environment names
    with a login, else what is known of that proxy.

    An HTTP client takes the proxy of a ``*_proxy`` variable on its own
    and sends the login in its address with every request: a guest's
    request would travel under the owner's name at that proxy.  A proxy
    named without a login is the machine's way out and nobody's
    credential, also at another port of an address that has a login.  A
    proxy named without a port is every port of its address, for the
    client picks the port by the kind of proxy.  A proxy with a login
    whose name does not resolve now may be any address: nothing is
    connected to until it resolves again.
    """
    settings = [url for name, url in os.environ.items() if name.lower().endswith("_proxy")]
    for host, named_port in {proxy for url in settings for proxy in _logins_at(url)}:
        answers, why = _resolved(host, 1)
        if why:
            return f"{why}, and it is a proxy with a login"
        addresses = {ipaddress.ip_address(sockaddr[0]) for _family, sockaddr in answers}
        if target in addresses and named_port in (None, port):
            return f"{target} is a proxy with a login"
    return ""


def _logins_at(setting: str) -> Iterator[tuple[str, int | None]]:
    """Yield the host and the port (``None``: none named) of a proxy *setting* names with a login.

    Clients read a setting with a scheme (``http://user:secret@host:3128/``)
    and without one (``user:secret@host:3128``: urllib, requests, httpx),
    and the host is what follows the last ``@`` of the part they take for
    the authority.  Both readings are yielded, so that no client reads a
    login out of a setting where this function sees none.
    """
    for authority in (setting, setting.partition("://")[2].partition("/")[0]):
        _login, at, hostport = authority.rpartition("@")
        try:
            parts = urllib.parse.urlsplit("//" + hostport)
            host, port = parts.hostname, parts.port
        except ValueError:  # no address a client could use either
            continue
        if at and host:
            yield host, port


def _is_netrc(path: object) -> bool:
    """Whether *path* is the file of logins (netrc) of this machine's account.

    ``requests`` and :mod:`netrc` add the login that file has for a host
    to a request that goes there, over the client's own credential: a
    guest's request would carry the owner's.  Windows reads one file
    under many spellings (``requests`` opens ``<home>/.netrc`` there,
    :mod:`netrc` ``<home>\\.netrc``), so the paths are compared in the
    spelling :func:`_spelling` gives them.  A spelling takes ``..`` by
    the text, which after a link is not where the system goes: two
    files that are there are the login file only if they are one file.
    """
    if not isinstance(path, (str, bytes, os.PathLike)):
        return False
    opened = os.fsdecode(path)
    home = os.path.expanduser("~")
    named = os.path.expanduser(os.environ.get("NETRC", ""))
    for file in (named, os.path.join(home, ".netrc"), os.path.join(home, "_netrc")):
        if file and _spelling(opened) == _spelling(file):
            try:
                if os.path.samefile(opened, file):
                    return True
            except OSError:  # not there: the name is all there is to go by
                return True
    return False


def _spelling(path: str) -> str:
    """Return *path* as every spelling of it ends up: one separator, and on Windows one case."""
    return os.path.normcase(os.path.normpath(path))


def _resolved(host: str, port: int) -> tuple[list[Answer], str]:
    """Return the addresses of *host* for a TCP connection to *port*, or why there are none."""
    if not host or not 0 < port < 65536:
        return [], f"{host}:{port} is not a host and a port"
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, ValueError) as error:  # a name the resolver or the IDNA encoding refuses
        return [], f"{host} cannot be resolved: {error}"
    return [(family, sockaddr) for family, _, _, _, sockaddr in infos], ""


def _verdict(host: str, answers: list[Answer], excepted: Exceptions) -> str:
    """Return ``''`` when every address of *answers* may be connected to, else why not."""
    for _family, sockaddr in answers:
        address = ipaddress.ip_address(sockaddr[0])
        kind = "" if (str(address), sockaddr[1]) in excepted else _kind(address)
        if kind:
            named = "is" if host == str(address) else f"resolves to {address},"
            return f"{host} {named} {kind}: {_PUBLIC_ONLY}"
    return ""


def _kind(address: Address) -> str:
    """Return ``''`` for a public address that is not this machine's, else what *address* is."""
    judged: Address = address
    if isinstance(address, ipaddress.IPv6Address):
        if address in _NAT64:
            judged = ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
        else:
            judged = address.ipv4_mapped or address
    if _own(judged):
        return "an address of this machine"
    for test, kind in _KINDS:
        if getattr(judged, test, False):
            return kind
    return "" if judged.is_global else "not a public address"


def _own(address: Address) -> bool:
    """Whether the kernel delivers *address* to this machine itself.

    A datagram socket is pointed at the address, which sends nothing: the
    kernel answers with the address it would send from, and for one of
    the machine's own addresses that is the address itself.
    """
    family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
    token = _judging.set(True)  # the probe is no connection of the caller's: it is not judged
    try:
        with socket.socket(family, socket.SOCK_DGRAM) as probe:
            probe.connect((str(address), 9))
            return ipaddress.ip_address(probe.getsockname()[0]) == address
    except OSError:  # no route to it: nothing to reach
        return False
    finally:
        _judging.reset(token)


def _launch(port: int) -> tuple[subprocess.Popen[bytes], int]:
    """Start the helper on *port* (``0``: any) and return it with the port it listens on."""
    from kiss.core import user_context  # here only: the helper runs this file without the package

    command = [os.path.realpath(sys.executable), "-I", "-S", "-B", os.path.abspath(__file__)]
    env = {name: os.environ[name] for name in ("SYSTEMROOT",) if name in os.environ}
    with user_context.use(None):  # the daemon's own helper, whoever needed it first
        helper = subprocess.Popen(
            [*command, str(port)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            env=env, start_new_session=True,
        )
    assert helper.stdout is not None
    line = helper.stdout.readline().strip()
    if not line.isdigit():
        helper.kill()
        helper.wait()
        raise RuntimeError("the guard proxy did not start")
    return helper, int(line)


def _stop() -> None:
    """End the helper when the daemon exits: closing its standard input is the signal."""
    if _helper is not None and _helper.stdin is not None:
        _helper.stdin.close()
        try:
            _helper.wait(5)
        except subprocess.TimeoutExpired:
            _helper.kill()


# ---- the helper process ----


def _main(arguments: list[str]) -> None:
    """Run the proxy until standard input ends.

    Args:
        arguments: The port to listen on (``0``: any), then any number of
            ``address:port`` targets to let through although the rule
            refuses them.  The daemon passes none; the tests of this
            module name their own server on this machine that way.
    """
    with contextlib.suppress(ImportError, ValueError, OSError):
        import resource  # POSIX only

        hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
        wanted = _DESCRIPTORS if hard == resource.RLIM_INFINITY else min(hard, _DESCRIPTORS)
        resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
    excepted = frozenset(
        (str(ipaddress.ip_address(host)), int(port))
        for host, _, port in (argument.rpartition(":") for argument in arguments[1:])
    )
    asyncio.run(_serve(int(arguments[0]), excepted))


async def _serve(port: int, excepted: Exceptions) -> None:
    """Listen on *port* of ``127.0.0.1``, print the port, and serve until standard input ends."""
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(_RESOLVERS))
    try:
        listener = socket.create_server(("127.0.0.1", port))
    except OSError:  # the port a proxy before this one had is taken
        listener = socket.create_server(("127.0.0.1", 0))
    serve = functools.partial(_client, excepted)
    async with await asyncio.start_server(serve, sock=listener, limit=_BUFFER, backlog=_BACKLOG):
        print(listener.getsockname()[1], flush=True)
        await loop.run_in_executor(None, sys.stdin.buffer.read)
        # At once: a tunnel has nothing to save, and a name being resolved may take long.
        os._exit(0)


async def _client(
    excepted: Exceptions, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    """Serve one connection of a client, whatever becomes of it."""
    try:
        with contextlib.suppress(OSError, asyncio.IncompleteReadError):
            await _proxy(excepted, reader, writer)
    finally:
        writer.close()


async def _proxy(
    excepted: Exceptions, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    """Read one request, connect to its target if the rule allows it, and relay."""
    try:
        async with asyncio.timeout(_HEAD_SECONDS):
            head = await reader.readuntil(b"\r\n\r\n")
        host, port, first = _request(head)
    except (ValueError, asyncio.LimitOverrunError):
        await _reply(writer, 400, "a proxy: it serves CONNECT host:port and http:// URLs")
        return
    answers, why = await asyncio.get_running_loop().run_in_executor(None, _resolved, host, port)
    if why:
        await _reply(writer, 502, why)
        return
    why = _verdict(host, answers, excepted)
    if why:
        await _reply(writer, 403, why)
        return
    origin = await _connected(answers)
    if origin is None:
        await _reply(writer, 502, f"{host}:{port} does not answer")
        return
    if first:
        origin[1].write(first)
    else:
        writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
    await _relay(reader, writer, *origin)


def _request(head: bytes) -> tuple[str, int, bytes]:
    """Return the host and the port a request *head* asks for, and the head to send there.

    Returns:
        For ``CONNECT host:port`` the head is empty: nothing of it is
        the target's.  For a request with an ``http://`` URL it is the
        request with the path alone, the URL's host as ``Host`` and
        ``Connection: close``.

    Raises:
        ValueError: The head is neither.
    """
    line, _, fields = head.partition(b"\r\n")
    method, target, version = line.decode("latin-1").split(" ")
    if not version.startswith("HTTP/1."):
        raise ValueError(version)
    if method == "CONNECT":
        host, _, port = target.rpartition(":")
        return host.removeprefix("[").removesuffix("]"), int(port), b""
    url = urllib.parse.urlsplit(target)
    if url.scheme != "http" or not url.hostname:
        raise ValueError(target)
    path = urllib.parse.urlunsplit(("", "", url.path or "/", url.query, ""))
    sent = [
        f"{method} {path} {version}".encode("latin-1"),
        f"Host: {url.netloc.rpartition('@')[2]}".encode("latin-1"),
        b"Connection: close",
    ]
    for field in fields.split(b"\r\n"):
        if field and field.partition(b":")[0].strip().lower() not in _DROPPED:
            sent.append(field)
    return url.hostname, url.port or 80, b"\r\n".join(sent) + b"\r\n\r\n"


async def _connected(
    answers: list[Answer],
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter] | None:
    """Connect to the first address of *answers* that accepts; ``None`` when none does."""
    for family, sockaddr in answers:
        with contextlib.suppress(OSError):
            return await _connect(family, sockaddr)
    return None


async def _connect(
    family: int, sockaddr: tuple[Any, ...]
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Connect to the socket address *sockaddr*, the one that was judged, and to nothing else."""
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setblocking(False)
        async with asyncio.timeout(_CONNECT_SECONDS):
            await asyncio.get_running_loop().sock_connect(sock, sockaddr)
        return await asyncio.open_connection(sock=sock, limit=_BUFFER)
    except BaseException:
        sock.close()
        raise


async def _relay(
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
    origin_reader: asyncio.StreamReader,
    origin_writer: asyncio.StreamWriter,
) -> None:
    """Copy both ways until both sides have ended or one of them fails."""
    try:
        async with asyncio.TaskGroup() as both:
            both.create_task(_copy(client_reader, origin_writer))
            both.create_task(_copy(origin_reader, client_writer))
    except* OSError:
        pass
    finally:
        origin_writer.close()


async def _copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Copy what *reader* receives to *writer*; when it ends, end the writer's side as well."""
    while data := await reader.read(_BUFFER):
        writer.write(data)
        await writer.drain()
    writer.write_eof()


async def _reply(writer: asyncio.StreamWriter, status: int, text: str) -> None:
    """Answer the client with *status* and *text*, the last thing it gets on this connection."""
    body = f"{text}\n".encode()
    head = (
        f"HTTP/1.1 {status} {http.HTTPStatus(status).phrase}\r\n"
        "Content-Type: text/plain; charset=utf-8\r\n"
        f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
    )
    writer.write(head.encode() + body)
    await writer.drain()


if __name__ == "__main__":
    _main(sys.argv[1:])
