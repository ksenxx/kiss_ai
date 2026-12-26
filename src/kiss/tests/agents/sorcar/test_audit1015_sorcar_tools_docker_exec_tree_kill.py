# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Real-container regressions of the unified docker ``Bash`` engine.

Audit 2026-10-15 (docker-fix).  Unifying the two ``DockerManager.Bash``
engines into one ``_exec`` lost two behaviours and exposed a third:

1. A timed-out or stopped command handed its kill to the reaper, which
   returned as soon as the exec's own process had finished; a command
   whose shell exits at once but leaves background children behind
   (``sleep 71 &``) kept those children alive, since only a sweep of the
   token-tagged process tree kills them.  The cancel path now sweeps the
   tree at once (the reaper's first ``exec_inspect`` can block for up to
   2 s while the daemon waits for the exec's streams to close) and the
   reaper sweeps again once the exec has started, finished or not.
2. ``_drain_exec_stream`` logged and swallowed a stream-read failure, so
   the worker reported a clean end of stream.  It propagates again.  No
   test drives that branch: the SDK's ``CancellableStream.__next__``
   (docker 7.2, ``docker/types/daemon.py``) turns every ``OSError`` and
   ``ProtocolError`` into ``StopIteration``, so with real objects a
   dropped daemon connection is a plain end of stream — faulting the
   stream would need a fake, which these tests do not use.
3. What a dropped connection really does: the stream ends while the exec
   is still running, and ``_exec`` turned ``exec_inspect``'s
   ``ExitCode: None`` into ``TypeError: int() ... NoneType``.  ``_exec``
   now waits for the exit code within the deadline and reports it with
   the output received before the drop; the daemon records 126 for an
   exec whose client went away, so the result is a failure, not a
   truncated success.  The connection is dropped for real here by a
   unix-socket proxy between docker-py and the daemon.
4. (audit 2026-11-21, S4/F2) A transport that stalls instead of dropping
   never passes the end of a killed exec's stream on: the worker stayed
   in its read of that stream for good, with its socket, after the
   timeout had killed the command.  The cancellation shuts the stream's
   socket down itself, also when the daemon hands the stream over only
   after the cancellation.  The same proxy withholds the end here.
5. (audit 2026-11-21, S4/F1) The reaper takes a sweep for one only when
   it ran to its end, and asks whether the container still runs when it
   did not.  A daemon that answers nothing at all fails both; the reaper
   must outlast that and sweep once the daemon is back.  The proxy takes
   the daemon away for two seconds as the task is stopped.
6. (audit S3-3) The reaper read the stream of its own first sweep to the
   end before it watched for the start of its exec.  A transport that
   withholds that end kept it there for good, and a command whose start
   reached the daemon after the sweep ran on.  A sweep is an exec nobody
   attaches to now.  The proxy delivers the command's start late and
   withholds the end of the exec started next, the sweep.

Not reached here: an exec stream that is no plain socket (a Windows named
pipe, ssh), which no cancellation can shut; the daemon used is local.

Every container test runs a real exec in a real container; nothing is
mocked.  The proxy is plain socket code, so its own behaviour (which
exec start claims a fault however the request is cut into reads, and a
close that leaves no thread or connection behind) is tested without
Docker in :class:`TestDockerSocketProxy`, against a unix socket the test
answers itself in the daemon's place.
"""

import contextlib
import os
import re
import socket
import sys
import tempfile
import threading
import time
import unittest
from typing import Any

from kiss.agents.sorcar.docker_manager import DockerManager
from kiss.tests.agents.sorcar.docker_test_containers import (
    count_processes_script,
    is_docker_available,
    wait_until_no_process,
)
from kiss.tests.agents.sorcar.test_audit1015_sorcar_tools_docker_stream_start_bounded import (
    _HeldExecCall,
    _wait_until_exec_finished,
)
from kiss.tests.conftest import posix_only

_DOCKER_SOCKET = "/var/run/docker.sock"
_EXEC_START = re.compile(rb"POST /[^ ]*/exec/([^/ ]+)/start HTTP/1\.1\r\n")
_CONTENT_LENGTH = re.compile(rb"\r\ncontent-length:[ \t]*(\d+)", re.IGNORECASE)
_CHUNKED = re.compile(rb"\r\ntransfer-encoding:[^\r]*chunked", re.IGNORECASE)
_UPGRADE = re.compile(rb"\r\nupgrade:", re.IGNORECASE)
_HEAD_END = b"\r\n\r\n"
#: ``close()`` waits this long, in all, for the proxy's threads.
_JOIN_S = 10.0
#: Between two looks for a close: of the acceptor, and of a connect a full backlog put off.
_RETRY_S = 0.05
#: The longest one step of a proxy test waits for the other end.
_STEP_S = 10.0


class _RequestSplitter:
    """Cuts the bytes a client sends on one connection into the pieces to pass on.

    A piece is a whole request head (request line and headers, through
    the blank line) or bytes of a body, so an exec start is recognised
    however the client's bytes were cut into reads: a request line that
    arrives in two reads, or a head that follows another request's body
    in one.  Every byte is passed on, in order; only an unfinished head
    is held back.  After a request that asks for an upgrade (an attached
    exec start) the daemon hijacks the connection for the exec's
    streams, and the rest is passed on as it comes.
    """

    def __init__(self) -> None:
        self._pending = b""
        self._passing = 0  # bytes of a body (or of a hijacked connection) to pass on unread
        self._chunked = False

    def feed(self, data: bytes) -> list[tuple[bytes, str | None]]:
        """Return the pieces *data* completes, each with the id of the exec whose start it is."""
        self._pending += data
        pieces: list[tuple[bytes, str | None]] = []
        while self._pending:
            if self._passing:
                piece, self._pending = self._pending[:self._passing], self._pending[self._passing:]
                self._passing -= len(piece)
                pieces.append((piece, None))
            elif self._chunked:
                end = self._pending.find(b"\r\n")
                if end < 0:
                    break
                size = int(self._pending[:end].split(b";")[0], 16)
                if size:
                    self._passing = end + 2 + size + 2  # the size line, the chunk and its CRLF
                    continue
                end = self._pending.find(_HEAD_END)  # the last chunk and its trailers
                if end < 0:
                    break
                self._passing, self._chunked = end + 4, False
            else:
                end = self._pending.find(_HEAD_END)
                if end < 0:
                    break
                head, self._pending = self._pending[:end + 4], self._pending[end + 4:]
                length = _CONTENT_LENGTH.search(head)
                self._chunked = _CHUNKED.search(head) is not None
                if _UPGRADE.search(head):
                    self._passing = sys.maxsize
                elif length:
                    self._passing = int(length.group(1))
                started = _EXEC_START.match(head)
                pieces.append((head, started.group(1).decode() if started else None))
        return pieces


class _DockerSocketProxy:
    """A unix-socket proxy to the docker daemon that can drop or stall exec streams.

    Each client connection is forwarded byte for byte on its own two
    threads.  When :attr:`cut_exec_stream_at` is set, a connection whose
    request is an exec start (``POST /.../exec/<id>/start``) is shut
    down once the daemon's answer on it has contained those bytes (the
    output the test expects first), which are passed on, the way a
    daemon restart or a dying network path would end it.  When
    :attr:`stall_next_exec` is set, the next exec start is stalled the
    way a half-open path stalls it: the daemon's answer is held back
    for :attr:`stalled_answer_delay` seconds, and the end of the stream
    is not passed on until that event is set.  When
    :attr:`delay_next_exec` is set, the next exec start reaches the
    daemon only once that event is set, and the one after it is the
    one stalled.  :attr:`cut_exec`, :attr:`delayed_exec` and
    :attr:`stalled_exec` name the exec each fault was last applied to,
    so a test can check that the fault met its command.  :meth:`outage`
    takes the daemon away altogether for a while.

    The proxy owns every connection and thread from the moment it admits
    them: :meth:`close` shuts the connections, releases the events held
    for a delayed or stalled exec and joins every thread.
    """

    def __init__(self, upstream_path: str = _DOCKER_SOCKET, socket_root: str = "/tmp") -> None:
        """Listen on a new socket under *socket_root* for clients of the daemon at *upstream_path*.

        The default root is ``/tmp`` itself: inside the session temp
        root under macOS's long TMPDIR the socket path (104 bytes) is
        too long for bind().  A proxy that could not be set up leaves
        nothing behind.
        """
        self.cut_exec_stream_at: bytes | None = None
        self.delay_next_exec: threading.Event | None = None
        self.stall_next_exec: threading.Event | None = None
        self.stalled_answer_delay = 0.0
        self.cut_exec: str | None = None
        self.delayed_exec: str | None = None
        self.stalled_exec: str | None = None
        self._upstream_path = upstream_path
        # Guards the claim of a fault, the admission of a connection, the
        # start of a thread and the close, so none of them follows a close.
        self._lock = threading.Lock()
        self._closed = False
        self._closing = threading.Event()
        self._gates: list[threading.Event] = []  # the events a delayed or stalled exec waits on
        self._links: list[tuple[socket.socket, socket.socket]] = []  # the connections served now
        self._threads: list[threading.Thread] = []
        self._down_until = 0.0
        self.directory = self.path = ""
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.directory = tempfile.mkdtemp(prefix="kiss-docker-proxy-", dir=socket_root)
            self.path = os.path.join(self.directory, "docker.sock")
            self._server.bind(self.path)
            self._server.listen(32)
            # ``accept`` does not return when its socket is closed under
            # it, so the acceptor looks for a close between short waits.
            self._server.settimeout(_RETRY_S)
            with self._lock:
                self._spawn(self._accept_loop)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Take the proxy down: its threads, its connections, the socket file and the directory.

        A second call does nothing.  Threads waiting for a delayed or
        stalled exec's event are let go (the delayed start is not passed
        on), connections are shut on both sides, and every thread is
        joined, :data:`_JOIN_S` at most in all.

        Raises:
            RuntimeError: A thread of the proxy was still running after that.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True  # nothing is admitted, claimed or started from here on
            links = list(self._links)
        self._closing.set()
        for gate in self._gates:
            gate.set()
        for client, upstream in links:
            _shutdown_both(client, upstream)
        deadline = time.monotonic() + _JOIN_S
        for thread in self._threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        self._server.close()
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.path)
        with contextlib.suppress(FileNotFoundError):
            os.rmdir(self.directory)
        alive = [thread.name for thread in self._threads if thread.is_alive()]
        if alive:
            raise RuntimeError(f"docker proxy threads still running after {_JOIN_S} s: {alive}")

    def outage(self, seconds: float) -> None:
        """Drop every connection now and every request of the next *seconds*, as a restart does."""
        self._down_until = time.monotonic() + seconds
        with self._lock:
            links = list(self._links)
        for client, upstream in links:
            _shutdown_both(client, upstream)

    def _spawn(self, target: Any, *args: Any) -> threading.Thread:
        """Start a thread that :meth:`close` joins (caller holds the lock; the proxy is open)."""
        thread = threading.Thread(target=target, args=args, name="docker-proxy", daemon=True)
        thread.start()
        self._threads = [other for other in self._threads if other.is_alive()] + [thread]
        return thread

    def _accept_loop(self) -> None:
        while not self._closing.is_set():
            try:
                client, _ = self._server.accept()
            except TimeoutError:
                continue
            upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            with self._lock:
                if not self._closed:  # owned from here: a close shuts the link and joins its worker
                    self._links.append((client, upstream))
                    self._spawn(self._serve, client, upstream)
                    continue
            client.close()  # admitted too late
            upstream.close()

    def _connect(self, upstream: socket.socket) -> bool:
        """Connect *upstream* to the daemon; ``False`` when the proxy closes first.

        A connect that waits for room in the daemon's backlog cannot be
        woken, so it does not wait: the wait is this loop's, which a
        close ends.
        """
        upstream.setblocking(False)
        while not self._closing.is_set():
            try:
                upstream.connect(self._upstream_path)
            except BlockingIOError:
                self._closing.wait(_RETRY_S)
                continue
            upstream.setblocking(True)
            return True
        return False

    def _claim(
        self, exec_id: str, stalled: list[threading.Event], cut: list[tuple[str, bytes]],
    ) -> bool:
        """Apply the faults set for the next exec start to *exec_id*; ``False`` after a close.

        Called before the start is passed on, so before the daemon can
        answer it.  A delayed start waits here for its event, which the
        test sets, or a close.
        """
        with self._lock:
            if self._closed:
                return False
            delayed, self.delay_next_exec = self.delay_next_exec, None
            if delayed is not None:
                self.delayed_exec = exec_id
                self._gates.append(delayed)
            elif self.stall_next_exec is not None:
                self.stalled_exec = exec_id
                self._gates.append(self.stall_next_exec)
                stalled.append(self.stall_next_exec)
                self.stall_next_exec = None
            if self.cut_exec_stream_at is not None:
                cut.append((exec_id, self.cut_exec_stream_at))
        if delayed is not None:
            delayed.wait()
        return not self._closing.is_set()

    def _serve(self, client: socket.socket, upstream: socket.socket) -> None:
        """Worker of one connection: pass the client's requests on, then take the link down."""
        stalled: list[threading.Event] = []  # the release of the exec stalled on this connection
        cut: list[tuple[str, bytes]] = []  # the exec whose stream is cut here, and at what output
        pump: threading.Thread | None = None
        requests = _RequestSplitter()
        try:
            if self._connect(upstream):
                with self._lock:
                    if not self._closed:
                        pump = self._spawn(self._pump_back, upstream, client, stalled, cut)
            while pump is not None:
                data = client.recv(65536)
                if not data or time.monotonic() < self._down_until:
                    break
                # Every request is looked at, not just the first: docker-py
                # may send the exec start on a pooled keep-alive connection.
                for piece, exec_id in requests.feed(data):
                    if exec_id is not None and not self._claim(exec_id, stalled, cut):
                        return
                    upstream.sendall(piece)
        except OSError:
            pass
        finally:
            _shutdown_both(client, upstream)
            if pump is not None:
                # Ends with the link.  One that waits for the event of the exec
                # stalled on it is not waited for longer: it uses neither socket
                # before the event, and finds both closed after it.
                pump.join(_JOIN_S)
            with self._lock:
                self._links.remove((client, upstream))
            client.close()
            upstream.close()

    def _pump_back(
        self,
        upstream: socket.socket,
        client: socket.socket,
        stalled: list[threading.Event],
        cut: list[tuple[str, bytes]],
    ) -> None:
        """Copy the daemon's bytes to the client until either side ends, applying the faults."""
        answered = False
        seen = b""  # the end of the answer so far, where the output that cuts it may have begun
        try:
            while True:
                data = upstream.recv(65536)
                if not data:
                    break
                if stalled and not answered:
                    answered = True
                    if self._closing.wait(self.stalled_answer_delay):
                        break  # closed meanwhile: the answer held back is not passed on
                if cut:
                    exec_id, output = cut[0]
                    seen += data
                    end = seen.find(output)
                    if end >= 0:  # pass on what ends with the output, drop the connection
                        client.sendall(data[:len(data) - (len(seen) - end - len(output))])
                        self.cut_exec = exec_id
                        break
                    seen = seen[-len(output):]
                client.sendall(data)
            if stalled:
                stalled[0].wait()  # the stream has ended; the client is not told
        except OSError:
            pass
        finally:
            _shutdown_both(upstream, client)


def _shutdown_both(first: socket.socket, second: socket.socket) -> None:
    """Shut down both sockets, ignoring ones that are not connected or already closed."""
    for sock in (first, second):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


_PING = b"GET /_ping HTTP/1.1\r\nHost: docker\r\n\r\n"
_CHUNKED_UPLOAD = (
    b"PUT /v1.43/containers/c/archive HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"
    b"5;x=y\r\nhello\r\n0\r\nTrailer: none\r\n\r\n"
)


def _start_request(exec_id: str, upgrade: bool = False) -> bytes:
    """The bytes of an exec start as docker-py sends it: a head and a JSON body."""
    body = b'{"Detach": false, "Tty": false}'
    hijack = "Connection: Upgrade\r\nUpgrade: tcp\r\n" if upgrade else ""
    head = (
        f"POST /v1.43/exec/{exec_id}/start HTTP/1.1\r\nHost: docker\r\n{hijack}"
        f"Content-Length: {len(body)}\r\n\r\n"
    )
    return head.encode() + body


def _read(sock: socket.socket, count: int) -> bytes:
    """Read *count* bytes from *sock*, fewer when it ended first (each read within its timeout)."""
    data = b""
    while len(data) < count and (more := sock.recv(count - len(data))):
        data += more
    return data


@posix_only("the proxy and the daemon's stand-in listen on unix sockets")
class TestDockerSocketProxy(unittest.TestCase):
    """The proxy itself, without Docker: the test answers on a unix socket in the daemon's place.

    Not driven here, for want of a way to time them without a test double:
    a connection admitted, a fault claimed or a pump started in the very
    moment of a close (each is turned away under the proxy's lock), and a
    thread that outlives the close's join (its ``RuntimeError``).
    """

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp(prefix="kiss-proxy-test-", dir="/tmp")
        self.addCleanup(os.rmdir, self.root)  # fails when a proxy left something in it
        self.daemon = self._listener("daemon.sock", 8)
        self.before = set(threading.enumerate())
        self.proxy = _DockerSocketProxy(self.daemon.getsockname(), self.root)
        self.addCleanup(self.proxy.close)

    def _listener(self, name: str, backlog: int) -> socket.socket:
        """A listening unix socket under the test's root, standing in for the daemon's."""
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        path = os.path.join(self.root, name)
        self.addCleanup(os.unlink, path)
        self.addCleanup(listener.close)
        listener.bind(path)
        listener.listen(backlog)
        listener.settimeout(_STEP_S)
        return listener

    def _client(self, path: str) -> socket.socket:
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.addCleanup(client.close)
        client.settimeout(_STEP_S)
        client.connect(path)
        return client

    def _connect(self) -> tuple[socket.socket, socket.socket]:
        """Open a connection through the proxy; return the client's end and the daemon's."""
        client = self._client(self.proxy.path)
        served, _ = self.daemon.accept()
        self.addCleanup(served.close)
        served.settimeout(_STEP_S)
        return client, served

    def _assert_withheld(self, sock: socket.socket) -> None:
        """Nothing arrives on *sock*, neither bytes nor the end, for a moment."""
        sock.settimeout(0.2)
        with self.assertRaises(TimeoutError):
            sock.recv(1)
        sock.settimeout(_STEP_S)

    def _assert_closed_clean(self) -> None:
        """After a close: no thread of the proxy runs, and its socket and directory are gone."""
        self.assertEqual([t for t in threading.enumerate() if t not in self.before], [])
        self.assertFalse(os.path.exists(self.proxy.directory))

    def test_exec_start_cut_into_two_reads_claims_the_stall(self) -> None:
        """A request line that arrives in two reads is an exec start all the same."""
        released = threading.Event()
        self.proxy.stall_next_exec = released
        client, served = self._connect()
        start = _start_request("abc")
        client.sendall(_PING + start[:20])
        # The ping came through, so the proxy's read that ended inside the
        # start's request line is behind it when the rest is sent.
        self.assertEqual(_read(served, len(_PING)), _PING)
        client.sendall(start[20:])
        self.assertEqual(_read(served, len(start)), start)  # byte for byte, the body too
        self.assertEqual(self.proxy.stalled_exec, "abc")
        self.assertIsNone(self.proxy.stall_next_exec)
        served.sendall(b"answer")
        served.shutdown(socket.SHUT_RDWR)
        self.assertEqual(_read(client, 6), b"answer")
        self._assert_withheld(client)  # the stream has ended; the client is not told
        released.set()
        self.assertEqual(client.recv(1), b"")

    def test_exec_start_behind_a_body_in_one_read_claims_the_delay(self) -> None:
        """A start that follows another request's chunked body in one read is held at its gate."""
        delayed = threading.Event()
        self.proxy.delay_next_exec = delayed
        self.proxy.stall_next_exec = threading.Event()  # for the start after the delayed one
        client, served = self._connect()
        start = _start_request("def")
        client.sendall(_CHUNKED_UPLOAD + start + _PING)
        self.assertEqual(_read(served, len(_CHUNKED_UPLOAD)), _CHUNKED_UPLOAD)
        self._assert_withheld(served)  # the start waits for its event
        delayed.set()
        self.assertEqual(_read(served, len(start + _PING)), start + _PING)
        self.assertEqual(self.proxy.delayed_exec, "def")
        self.assertIsNone(self.proxy.stalled_exec)  # left for the next start
        self.assertIsNotNone(self.proxy.stall_next_exec)

    def test_stream_is_cut_at_the_expected_output_of_a_start_sent_byte_by_byte(self) -> None:
        """The cut waits for the output, however the request and the answer are cut into reads."""
        self.proxy.cut_exec_stream_at = b"first\n"
        client, served = self._connect()
        sent = _CHUNKED_UPLOAD + _start_request("ghi", upgrade=True)
        for byte in sent:
            client.sendall(bytes([byte]))
        self.assertEqual(_read(served, len(sent)), sent)
        client.sendall(b"stdin")  # a hijacked connection: passed on as it comes, no head awaited
        self.assertEqual(_read(served, 5), b"stdin")
        answer = b"HTTP/1.1 101 UPGRADED\r\n\r\n\x01\x00\x00\x00\x00\x00\x00\x06fir"
        served.sendall(answer)
        self.assertEqual(_read(client, len(answer)), answer)
        self.assertIsNone(self.proxy.cut_exec)  # half of the output cuts nothing
        served.sendall(b"st\nlast\n")
        self.assertEqual(_read(client, 100), b"st\n")  # through the output, then the end
        self.assertEqual(_read(served, 1), b"")  # dropped on the daemon's side too
        self.assertEqual(self.proxy.cut_exec, "ghi")

    def test_outage_drops_the_connections_and_the_requests_that_follow(self) -> None:
        """During an outage a served connection ends and a new request is not passed on."""
        client, served = self._connect()
        self.proxy.outage(60)
        self.assertEqual(client.recv(1), b"")
        self.assertEqual(served.recv(1), b"")
        client, served = self._connect()
        client.sendall(_PING)
        self.assertEqual(client.recv(1), b"")
        self.assertEqual(served.recv(1), b"")  # ended without the request

    def test_close_lets_go_of_a_delayed_and_of_a_stalled_exec(self) -> None:
        """A close wakes the worker held at a delayed start and the pumps of stalled streams."""
        self.proxy.stall_next_exec = threading.Event()
        self.proxy.stalled_answer_delay = 600.0
        slow, slow_served = self._connect()
        slow.sendall(_start_request("slow"))
        _read(slow_served, len(_start_request("slow")))
        slow_served.sendall(b"answer")  # its pump now holds the answer back for ten minutes
        self.proxy.stall_next_exec = threading.Event()
        ended, ended_served = self._connect()
        ended.sendall(_start_request("ended"))
        _read(ended_served, len(_start_request("ended")))
        ended_served.shutdown(socket.SHUT_RDWR)  # its pump now withholds the end of the stream
        self.proxy.delay_next_exec = threading.Event()
        held, held_served = self._connect()
        held.sendall(_start_request("held"))
        self._assert_withheld(held_served)  # its worker waits at the gate
        self.assertEqual(self.proxy.delayed_exec, "held")
        self.proxy.close()
        self._assert_closed_clean()
        for client in (slow, ended, held):
            self.assertEqual(client.recv(1), b"")
        self.assertEqual(held_served.recv(1), b"")  # the delayed start was not passed on
        self.proxy.close()  # a second close does nothing

    def test_close_ends_a_connect_the_daemon_does_not_take(self) -> None:
        """A worker still connecting to a daemon whose backlog is full ends with the close."""
        full = self._listener("full.sock", 0)
        self._client(full.getsockname())  # fills the backlog: nothing here is ever accepted
        proxy = _DockerSocketProxy(full.getsockname(), self.root)
        self.addCleanup(proxy.close)
        waiting = self._client(proxy.path)
        idle = self._client(self.proxy.path)  # admitted by the other proxy, no request sent
        proxy.close()
        self.proxy.close()
        self._assert_closed_clean()
        self.assertFalse(os.path.exists(proxy.directory))
        self.assertEqual(waiting.recv(1), b"")
        self.assertEqual(idle.recv(1), b"")
        with self.assertRaises(OSError):  # nobody listens any more
            self._client(proxy.path)

    def test_a_proxy_that_cannot_bind_leaves_nothing_behind(self) -> None:
        """A failed construction removes its directory and closes its socket."""
        deep = os.path.join(self.root, "d" * 120)  # a socket path under it is too long to bind
        os.mkdir(deep)
        self.addCleanup(os.rmdir, deep)
        with self.assertRaises(OSError):
            _DockerSocketProxy(self.daemon.getsockname(), deep)
        self.assertEqual(os.listdir(deep), [])
        self.proxy.close()
        self._assert_closed_clean()


@unittest.skipUnless(is_docker_available(), "Docker daemon is not running")
class TestExecTreeKill(unittest.TestCase):
    """Timeout and Stop kill the whole token-tagged tree, not just the shell."""

    env: DockerManager

    @classmethod
    def setUpClass(cls) -> None:
        cls.env = DockerManager("python:3.11-slim")
        cls.env.open()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.close()

    def setUp(self) -> None:
        self.streamed: list[str] = []
        self.stop = threading.Event()

    def tearDown(self) -> None:
        self.env.stream_callback = None
        self.env.stop_event = None

    def _stop_once_the_child_is_reported(self, text: str) -> None:
        """Stream callback: fire the task Stop when the shell has printed its child's pid."""
        self.streamed.append(text)
        if re.search(r"CHILD=\d+", "".join(self.streamed)):
            self.stop.set()

    def _wait_until_no_process(self, needle_head: str, needle_tail: str) -> None:
        """Fail unless no process of the container matches the needle within 20 s."""
        count = wait_until_no_process(self.env, needle_head, needle_tail)
        self.assertEqual(count, "0", "command still running in the container")

    def _assert_marker_absent(self, marker: str) -> None:
        check = self.env.Bash(f"test -e {marker} && echo present || echo absent", "check")
        self.assertIn("absent", check)

    def _time_out_after_the_shell_exits(self, command: str, description: str) -> str:
        """Run *command*, which starts a background child, to a deadline its shell does not see.

        The daemon ends an exec two seconds after its shell has exited,
        whoever still holds the output stream: a shell that exits at
        once has ``Bash`` return then, with the shell's exit code and no
        timeout, and the child runs on.  The shell therefore exits one
        second before the deadline, in the middle of those two seconds,
        and by the clock (the container's is this host's), not by a
        count of its own seconds, so that it does so however late a
        busy daemon started the exec.  The deadline starts as the clock
        is read here only when ``Bash`` asks the daemon nothing first:
        *command* holds nothing its guards ask the container about (a
        delete).  The shell reports its end (``shell-done``, spelled in
        two pieces in the command so that only its output reads so):
        without that line it still ran at the deadline, and a child
        that died with it would show nothing of a child left behind.

        Returns:
            The result of the call, which timed out after the shell's end.
        """
        exits_ns = int((time.time() + 9) * 1e9)
        result = self.env.Bash(
            f"{command} until [ $(date +%s%N) -ge {exits_ns} ]; do sleep 0.05; done;"
            ' echo shell""-done; exit 0',
            description,
            timeout_seconds=10,
        )
        self.assertIn("timed out", result)
        self.assertIn("shell-done", result, "the shell had not exited at the deadline")
        return result

    def _assert_child_dies_with_the_timeout(self, seconds: int, marker: str) -> None:
        """The background child of an exited shell is killed at the timeout, before its ``touch``.

        The child reports itself (``child-up``, spelled in two pieces in
        the command so that only its output reads so): without that line
        the exec had not come that far by the deadline, and a child
        absent afterwards would show nothing; that order of events is
        the late start's test.  Ten seconds leave a busy daemon the time
        to start the exec.  The child sleeps on past the deadline and
        past the wait below, which therefore fails for a child that
        survived; once neither the subshell nor its sleep runs, the
        ``touch`` cannot come any more.  The marker is removed in a call
        of its own: the guard of a delete asks the container where it
        lands (see :meth:`_time_out_after_the_shell_exits`).
        """
        self.env.Bash(f"rm -f {marker}", "no marker yet")
        result = self._time_out_after_the_shell_exits(
            f'(echo child""-up; sleep {seconds}; touch {marker}) &',
            "background child outlives the shell",
        )
        self.assertIn("child-up", result, "the child had not started at the deadline")
        self._wait_until_no_process("sle", f"ep {seconds}")
        self._assert_marker_absent(marker)

    def test_timeout_kills_background_child_of_finished_shell_streaming(self) -> None:
        """Streaming ``Bash``: the orphaned child dies with the timeout."""
        self.env.stream_callback = self.streamed.append
        self._assert_child_dies_with_the_timeout(41, "/tmp/after-timeout-stream")

    def test_timeout_kills_background_child_of_finished_shell_plain(self) -> None:
        """Non-streaming ``Bash``: the orphaned child dies with the timeout."""
        self._assert_child_dies_with_the_timeout(42, "/tmp/after-timeout-plain")

    def test_start_after_the_timeout_kills_the_background_child(self) -> None:
        """A start the daemon makes after the deadline: the reaper kills what the late shell left.

        The start is held until ``Bash`` has timed out, so the first
        sweep finds nothing.  Once the exec has started and ended (its
        shell exits at once, or dies in the reaper's sweep), no process
        of its tree may be left.
        """
        marker = "/tmp/after-late-start"
        api: Any = self.env.client.api
        held = _HeldExecCall(api, "sleep 43", "exec_start")
        self.addCleanup(held.settle)
        result = self.env.Bash(
            f"rm -f {marker}; (sleep 43; touch {marker}) & exit 0", "late start", timeout_seconds=1,
        )
        self.assertIn("timed out", result)
        self.assertFalse(held.returned.is_set())  # the start is still held
        held.release.set()
        self.assertTrue(held.returned.wait(60), "the held start did not come back")
        _wait_until_exec_finished(api, held.exec_id)
        self._wait_until_no_process("sle", "ep 43")
        self._assert_marker_absent(marker)

    def test_timeout_kills_orphaned_sleep(self) -> None:
        """``sleep 71 &`` left behind by an exited shell is killed, not left for 71 s.

        The shell prints the child's pid after it has started it, and
        the ten seconds of the deadline leave a busy daemon the time to
        come that far: without the pid in the output the orphan's
        absence would show nothing.
        """
        self.env.stream_callback = self.streamed.append
        result = self._time_out_after_the_shell_exits("sleep 71 & echo CHILD=$!;", "orphan")
        self.assertRegex(result, r"CHILD=\d+")
        self._wait_until_no_process("sle", "ep 71")

    def test_stop_kills_background_child_of_finished_shell(self) -> None:
        """A task Stop sweeps the tree the same way.

        The Stop is fired by the output that reports the child, not by a
        timer: one landing before the exec has started stops nothing.
        """
        self.env.stream_callback = self._stop_once_the_child_is_reported
        self.env.stop_event = self.stop
        result = self.env.Bash("sleep 74 & echo CHILD=$!; exit 0", "orphan", timeout_seconds=60)
        self.env.stop_event = None
        self.assertRegex(result, r"CHILD=\d+")
        self.assertIn("Killed: the task was stopped.", result)
        self._wait_until_no_process("sle", "ep 74")


def _exec_threads_since(before: set[threading.Thread]) -> list[str]:
    """Names of the exec worker and reaper threads alive now that were not in *before*."""
    return [
        thread.name for thread in threading.enumerate()
        if thread not in before and thread.name.startswith("docker-exec-")
    ]


@unittest.skipUnless(
    is_docker_available() and os.path.exists(_DOCKER_SOCKET),
    "Docker daemon is not reachable through /var/run/docker.sock",
)
class TestDroppedExecStream(unittest.TestCase):
    """The daemon connection drops mid-stream (the exec keeps running) or stalls."""

    env: DockerManager
    proxy: _DockerSocketProxy
    saved_docker_host: str | None

    @classmethod
    def setUpClass(cls) -> None:
        cls.proxy = _DockerSocketProxy()
        cls.addClassCleanup(cls.proxy.close)  # also when open() or env.close() fails
        cls.saved_docker_host = os.environ.get("DOCKER_HOST")
        os.environ["DOCKER_HOST"] = "unix://" + cls.proxy.path
        try:
            cls.env = DockerManager("python:3.11-slim")
            cls.env.open()
        finally:
            if cls.saved_docker_host is None:
                del os.environ["DOCKER_HOST"]
            else:
                os.environ["DOCKER_HOST"] = cls.saved_docker_host

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.close()

    def tearDown(self) -> None:
        self.proxy.cut_exec_stream_at = None
        self.proxy.delay_next_exec = None
        self.proxy.stall_next_exec = None
        self.proxy.stalled_answer_delay = 0.0
        self.proxy.cut_exec = self.proxy.delayed_exec = self.proxy.stalled_exec = None
        self.env.stream_callback = None
        self.env.stop_event = None

    def _command_of(self, exec_id: str | None) -> str:
        """The command line of the exec a fault of the proxy was applied to, as the daemon has it.

        Fails when no exec start met the fault.
        """
        if exec_id is None:
            self.fail("no exec start met the fault")
        config = self.env.client.api.exec_inspect(exec_id)["ProcessConfig"]
        return " ".join(config["arguments"])

    def _stop_into_an_outage(self, text: str) -> None:
        """Stream callback: take the daemon away for 2 s and stop the task."""
        del text
        if not self.stop.is_set():
            self.proxy.outage(2.0)
            self.stop.set()

    def test_reaper_outlasts_a_daemon_outage(self) -> None:
        """(5) A reaper the daemon does not answer keeps its watch and sweeps once it does.

        The outage begins as the task is stopped: the reaper's first
        sweep fails, and so does its question whether the container
        still runs.  Neither may end the reaper, and the command must be
        dead once the daemon is back.
        """
        self.stop = threading.Event()
        self.env.stop_event = self.stop
        self.env.stream_callback = self._stop_into_an_outage
        before = set(threading.enumerate())
        result = self.env.Bash("echo started; sleep 57", "daemon outage", timeout_seconds=30)
        self.assertIn("Killed: the task was stopped.", result)
        self.env.stop_event = None
        deadline = time.monotonic() + 30
        while _exec_threads_since(before) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertEqual(_exec_threads_since(before), [])
        count = self.env.Bash(count_processes_script("sle", "ep 57"), "count leftover processes")
        self.assertEqual(count.strip().splitlines()[-1], "0")

    def _assert_timeout_ends_the_threads_of_a_stalled_exec(self, command: str) -> None:
        """Run *command* past its 1 s deadline on a stalled stream: its worker and reaper end.

        The proxy does not pass the end of the stream on before the
        test is over, so only the cancellation itself can take the
        worker out of its read.
        """
        released = threading.Event()
        self.addCleanup(released.set)
        self.proxy.stall_next_exec = released
        before = set(threading.enumerate())
        result = self.env.Bash(command, "stalled stream", timeout_seconds=1)
        self.assertIn("timed out", result)
        self.assertIn(command, self._command_of(self.proxy.stalled_exec))  # the stall met it
        deadline = time.monotonic() + 15
        while _exec_threads_since(before) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertEqual(_exec_threads_since(before), [])

    def test_timeout_ends_the_worker_of_a_stalled_stream(self) -> None:
        """(4) The worker of a timed-out exec ends though its stream's end never arrives."""
        self._assert_timeout_ends_the_threads_of_a_stalled_exec("sleep 53")

    def test_timeout_ends_the_worker_handed_a_stalled_stream_afterwards(self) -> None:
        """(4) A stream the daemon hands over after the cancellation is not read either.

        The answer to the exec start arrives 3 s after the request, 2 s
        after the deadline: the cancellation found no stream to shut,
        and the worker must not start reading the one it is then given.
        """
        self.proxy.stalled_answer_delay = 3.0
        self._assert_timeout_ends_the_threads_of_a_stalled_exec("sleep 54")

    def test_a_start_that_comes_after_a_stalled_first_sweep_is_killed(self) -> None:
        """(6) The end of its own sweep's stream is nothing the reaper waits for.

        The command's start reaches the daemon after the deadline and
        the reaper's first sweep, which therefore finds nothing to kill;
        the end of that sweep's stream is withheld until the test is
        over.  The reaper must see the late start, kill the command and
        retire all the same.
        """
        delayed, released = threading.Event(), threading.Event()
        self.addCleanup(released.set)
        self.addCleanup(delayed.set)
        self.proxy.delay_next_exec = delayed
        self.proxy.stall_next_exec = released
        before = set(threading.enumerate())
        result = self.env.Bash("sleep 59", "late start", timeout_seconds=1)
        self.assertIn("timed out", result)
        self.assertIsNone(self.proxy.stall_next_exec)  # the first sweep was started
        self.assertIn("sleep 59", self._command_of(self.proxy.delayed_exec))
        self.assertNotIn("sleep 59", self._command_of(self.proxy.stalled_exec))  # the sweep
        delayed.set()
        deadline = time.monotonic() + 30
        while _exec_threads_since(before) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertEqual(_exec_threads_since(before), [])
        _wait_until_exec_finished(self.env.client.api, str(self.proxy.delayed_exec))
        count = self.env.Bash(count_processes_script("sle", "ep 59"), "count leftover processes")
        self.assertEqual(count.strip().splitlines()[-1], "0")

    def test_dropped_stream_waits_for_exit_code(self) -> None:
        """Output before the drop plus the real exit code, no crash, no early return."""
        streamed: list[str] = []
        self.env.stream_callback = streamed.append
        self.proxy.cut_exec_stream_at = b"first\n"  # dropped once that output has passed
        start = time.monotonic()
        result = self.env.Bash("echo first; sleep 3; echo last; exit 5", "drop", timeout_seconds=10)
        elapsed = time.monotonic() - start
        self.assertIn("echo first", self._command_of(self.proxy.cut_exec))  # the drop met it
        self.assertGreaterEqual(elapsed, 2.5)  # waited for the process, not the stream
        self.assertEqual(streamed, ["first\n"])
        # The daemon (moby ``daemon/exec.go``, ``ContainerExecStart``)
        # records exit code 126 for an exec whose attached client went
        # away unless the process's own exit code was recorded first:
        # it only notices the dead client when it writes "last", which
        # races the exit, so Docker 29 reports 5 or 126 (older daemons
        # always 126).  Either way the exec is not reported as success.
        lines = result.strip().splitlines()
        self.assertEqual(lines[:2], ["first", ""])
        self.assertIn(lines[2:], (["[exit code: 5]"], ["[exit code: 126]"]))
        self.proxy.cut_exec_stream_at = None
        self.assertEqual(self.env.Bash("echo back", "proxy still forwards").strip(), "back")

    def test_dropped_stream_in_run_commands_parallel(self) -> None:
        """The parallel runner reports a command whose stream dropped as failed, after waiting."""
        self.proxy.cut_exec_stream_at = b"p\n"  # the first command's output; the other prints none
        # ``exit 7`` because a daemon that records the process's own exit
        # code before it notices the dead client (Docker 29, see above)
        # would otherwise report the truncated command as exit 0.
        report = self.env.run_commands_parallel(
            '["echo p; sleep 3; echo q; exit 7", "echo quick"]', timeout_seconds=10,
        )
        self.assertIn("echo p;", self._command_of(self.proxy.cut_exec))  # the drop met it
        self.assertIn("2 commands: 1 succeeded, 1 failed, 0 timed out.", report)
        # The wall time includes the exec's startup and the exit-code
        # inspection, so it is "3.x s" on an idle daemon and more on a
        # busy one; what matters is that it waited for the process.
        seconds = re.search(r"exit (?:7|126) in ([0-9.]+)s", report)
        self.assertIsNotNone(seconds, report)
        assert seconds is not None
        self.assertGreaterEqual(float(seconds.group(1)), 2.5)
        self.assertIn("$ echo p; sleep 3; echo q; exit 7\np\n", report)


if __name__ == "__main__":
    unittest.main()
