# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests for the Chrome extension bridge (chrome_bridge.py + use_my_chrome).

A real loopback WebSocket server is started per test and driven by a real
WebSocket client playing the extension's side of the protocol over the
socket (the same shape as the HTTP server in test_web_devtools_tools.py):
the JavaScript half of the extension cannot run inside pytest, so the
protocol peer is scripted — no mocks, patches, or test doubles of the code
under test.  The extension itself is verified manually in real Chrome.

Branches not covered here, and why (unreachable without test doubles):

* ``_handle``'s broad ``except Exception`` on a malformed frame: a client
  sending garbage is dropped the same way as a clean disconnect, which the
  disconnect test covers; only the log line differs.
* ``call``'s send-failure branch (socket dies between the connected check
  and send): a nanosecond race not arrangeable deterministically.
* Connection replacement's ``old.ws.close`` exception branch: the replaced
  socket dying inside the close call.
"""

from __future__ import annotations

import atexit
import base64
import hashlib
import json
import linecache
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import pytest
from websockets.client import ClientProtocol
from websockets.exceptions import ConnectionClosed
from websockets.frames import Frame, Opcode
from websockets.sync.client import connect
from websockets.sync.server import Server
from websockets.uri import parse_uri

from kiss.agents.sorcar import chrome_bridge, my_chrome
from kiss.agents.sorcar.chrome_bridge import (
    CONFIG_FILE_NAME,
    ChromeBridge,
    ChromeBridgeError,
    extension_dir,
    extension_version,
    start_if_enabled,
)
from kiss.agents.sorcar.my_chrome import format_result
from kiss.agents.sorcar.web_use_tool import WebUseTool
from kiss.core.brand import PRODUCT_NAME
from kiss.core.kiss_tmp import kiss_tmp_dir
from kiss.core.user_config import load_config, save_config
from kiss.tests.conftest import IS_WINDOWS, posix_only, source_pinned_env, wait_for
from kiss.tests.lock_injection import inject

_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _proof(key: str, message: str) -> str:
    return hashlib.sha256(f"{key}:{message}".encode()).hexdigest()


def _hello(token: str, nonce: str) -> dict[str, str]:
    """The hello of the extension this product installs, in answer to the challenge *nonce*."""
    return {"type": "hello", "proof": _proof(token, nonce), "version": extension_version()}


class ExtensionPeer:
    """The extension's side of the bridge protocol, over a real socket.

    Performs the mutual challenge-response handshake (and verifies the
    server's proof, as background.js does).  With ``responder`` set, the
    reader thread answers every command immediately, so the synchronous
    WebUseTool API can be called directly.  The responder returns the
    command's result or raises ChromeBridgeError to send an error reply.

    The constructor returns once the bridge has published the connection.
    The bridge sends ``hello_ok`` first (the extension needs the server's
    proof before any command) and reads this peer's frames only after the
    publish, so the pong to one ping is the sign; returning on ``hello_ok``
    let a ``bridge.call`` right after it find no connection.  A test that
    holds the publish back itself passes ``wait_published=False``.

    A responder that fails (an assertion about the command) closes the
    socket, which wakes the call at once, and :meth:`close` raises it.
    """

    def __init__(
        self,
        port: int,
        token: str,
        responder: Callable[[dict[str, Any]], Any] | None = None,
        wait_published: bool = True,
    ):
        self.ws = connect(f"ws://127.0.0.1:{port}")
        self.incoming: queue.Queue[Any] = queue.Queue()
        self.failure: BaseException | None = None
        self._responder = responder
        self._published = threading.Event()
        self._thread = threading.Thread(target=self._pump, daemon=True)
        try:
            challenge = json.loads(self.ws.recv(timeout=5))
            assert challenge["type"] == "challenge"
            nonce = challenge["nonce"]
            self.ws.send(json.dumps(_hello(token, nonce)))
            hello = json.loads(self.ws.recv(timeout=5))
            assert hello["type"] == "hello_ok"
            assert hello["proof"] == _proof(nonce, token)  # server proves itself too
            if wait_published:
                self.ws.send(json.dumps({"type": "ping"}))
            else:  # no ping of the constructor's: every pong is the test's own
                self._published.set()
            self._thread.start()
            assert self._published.wait(5), "the bridge never served this connection"
        except BaseException:
            self.close()
            raise

    def _pump(self) -> None:
        try:
            while True:
                try:
                    raw = self.ws.recv(timeout=30)
                except TimeoutError:
                    return  # idle for 30 s
                msg = json.loads(raw)
                if msg == {"type": "pong"} and not self._published.is_set():
                    self._published.set()  # the constructor's ping, not a test's
                elif self._responder is not None and isinstance(msg.get("id"), int):
                    try:
                        self.reply(msg["id"], result=self._responder(msg))
                    except ChromeBridgeError as e:
                        self.reply(msg["id"], error=str(e))
                else:
                    self.incoming.put(msg)
        except ConnectionClosed:
            pass
        except BaseException as exc:  # noqa: BLE001 - raised by close()
            self.failure = exc
            self.ws.close()
        finally:
            self.incoming.put(None)

    def next_command(self, timeout: float = 10.0) -> dict[str, Any]:
        msg = self.incoming.get(timeout=timeout)
        assert isinstance(msg, dict), "extension socket closed unexpectedly"
        return msg

    def reply(self, msg_id: int, result: Any = None, error: str | None = None) -> None:
        if error is not None:
            self.ws.send(json.dumps({"id": msg_id, "ok": False, "error": error}))
        else:
            self.ws.send(json.dumps({"id": msg_id, "ok": True, "result": result}))

    def close(self) -> None:
        self.ws.close()
        if self._thread.ident is not None:
            self._thread.join(15)
            assert not self._thread.is_alive(), "the peer's reader never ended"
        if self.failure is not None:
            raise self.failure


class BindRecorder(ChromeBridge):
    """A bridge that keeps the server it bound: a test checks that its socket was closed.

    Connecting to the port instead could reach whatever bound it since.
    """

    bound: Server | None = None

    def _bind(self) -> Server:
        self.bound = super()._bind()
        return self.bound


@pytest.fixture(autouse=True)
def _fresh_bridge_state():
    """No singleton and no config file before or after any test.

    The tool tests start the process-wide bridge lazily (as a CLI run
    does) and would otherwise hand it, config file included, to whatever
    test runs next; the config file alone makes a later ``start()`` defer
    to the "live" bridge it names.
    """
    ChromeBridge.shutdown()
    (extension_dir() / CONFIG_FILE_NAME).unlink(missing_ok=True)
    yield
    ChromeBridge.shutdown()
    (extension_dir() / CONFIG_FILE_NAME).unlink(missing_ok=True)


@pytest.fixture(name="bridge")
def bridge_fixture() -> Iterator[ChromeBridge]:
    """A started bridge on a free port that publishes no config file."""
    b = ChromeBridge(port=0, write_config=False)
    b.start()
    yield b
    b.stop()


def _call_in_thread(bridge: ChromeBridge, cmd: str, args: dict | None = None, timeout: float = 5.0):
    """Run bridge.call on a worker thread; return (thread, outcome box)."""
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["result"] = bridge.call(cmd, args, timeout=timeout)
        except Exception as e:  # noqa: BLE001 - asserted by the test
            box["error"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, box


def test_hello_ok_marks_connected(bridge: ChromeBridge) -> None:
    peer = ExtensionPeer(bridge.port, bridge.token)
    try:
        assert bridge.extension_connected
    finally:
        peer.close()


def test_bad_token_rejected(bridge: ChromeBridge) -> None:
    ws = connect(f"ws://127.0.0.1:{bridge.port}")
    challenge = json.loads(ws.recv(timeout=5))
    ws.send(json.dumps({"type": "hello", "proof": _proof("wrong", challenge["nonce"])}))
    assert json.loads(ws.recv(timeout=5))["type"] == "hello_error"
    with pytest.raises(ConnectionClosed) as exc_info:
        ws.recv(timeout=5)
    assert exc_info.value.rcvd is not None and exc_info.value.rcvd.code == 4001
    assert not bridge.extension_connected


@pytest.mark.parametrize("installs", [True, False], ids=["installing", "not-installing"])
def test_an_extension_chrome_loaded_before_this_install_is_refused_and_named(
    installs: bool,
) -> None:
    """Chrome keeps running the worker it loaded: one of another install gets no command.

    The worker of an install from before this check names no version, one
    of another build names its own.  A bridge that installs the extension
    puts its files back, whatever replaced them, so that the reload (the
    refused worker's own, or the one the user is asked for) loads this
    install.  Chrome switches an unpacked extension that reloads off
    while Developer mode is off, so both complaints name the mode.
    """
    ext = chrome_bridge.install_extension()
    another = b'{"version": "1.0.0"}'
    b = ChromeBridge(write_config=installs)
    b.start()
    try:
        (ext / "manifest.json").write_bytes(another)
        for names in ({}, {"version": "1.0.0"}):
            ws = connect(f"ws://127.0.0.1:{b.port}")
            nonce = json.loads(ws.recv(timeout=5))["nonce"]
            ws.send(json.dumps({"type": "hello", "proof": _proof(b.token, nonce)} | names))
            refusal = {"type": "hello_error", "error": "outdated extension"}
            assert json.loads(ws.recv(timeout=5)) == refusal
            with pytest.raises(ConnectionClosed) as closed:
                ws.recv(timeout=5)
            assert closed.value.rcvd is not None and closed.value.rcvd.code == 4004
            assert not b.extension_connected
        mine = chrome_bridge.bundled_extension()["manifest.json"]
        assert (ext / "manifest.json").read_bytes() == (mine if installs else another)
        with pytest.raises(ChromeBridgeError, match="click the reload button") as refused:
            b.call("list_tabs", timeout=1.0)
        assert str(ext) in str(refused.value)
        assert "switch on Developer mode if it is off" in str(refused.value)
        # The extension of this install is taken, and with it the complaint is over.
        ExtensionPeer(b.port, b.token).close()
        assert wait_for(lambda: not b.extension_connected)
        with pytest.raises(ChromeBridgeError, match="is not connected") as absent:
            b.call("list_tabs", timeout=1.0)
        assert "keep Developer mode on" in str(absent.value)
    finally:
        b.stop()
        chrome_bridge.install_extension()


def test_first_message_not_hello_rejected(bridge: ChromeBridge) -> None:
    ws = connect(f"ws://127.0.0.1:{bridge.port}")
    assert json.loads(ws.recv(timeout=5))["type"] == "challenge"
    ws.send(json.dumps({"type": "ping"}))
    with pytest.raises(ConnectionClosed):
        while True:
            ws.recv(timeout=5)


def test_rogue_server_learns_nothing_reusable(bridge: ChromeBridge) -> None:
    """A proof for one nonce must not authenticate against a fresh nonce."""
    ws = connect(f"ws://127.0.0.1:{bridge.port}")
    nonce1 = json.loads(ws.recv(timeout=5))["nonce"]
    stolen = _proof(bridge.token, nonce1)  # what a rogue listener could capture
    ws.close()
    ws2 = connect(f"ws://127.0.0.1:{bridge.port}")
    nonce2 = json.loads(ws2.recv(timeout=5))["nonce"]
    assert nonce2 != nonce1
    ws2.send(json.dumps({"type": "hello", "proof": stolen}))  # replayed: wrong nonce
    assert json.loads(ws2.recv(timeout=5))["type"] == "hello_error"
    ws2.close()


def test_command_round_trip(bridge: ChromeBridge) -> None:
    peer = ExtensionPeer(bridge.port, bridge.token)
    try:
        t, box = _call_in_thread(bridge, "list_tabs")
        cmd = peer.next_command()
        assert cmd["cmd"] == "list_tabs"
        assert isinstance(cmd["id"], int)
        tabs = [{"id": 7, "title": "Inbox", "url": "https://mail.google.com", "active": True}]
        peer.reply(cmd["id"], result=tabs)
        t.join(timeout=10)
        assert box["result"] == tabs
    finally:
        peer.close()


def test_error_reply_raises(bridge: ChromeBridge) -> None:
    peer = ExtensionPeer(bridge.port, bridge.token)
    try:
        t, box = _call_in_thread(bridge, "evaluate", {"tabId": 1, "script": "x"})
        cmd = peer.next_command()
        assert cmd["args"] == {"tabId": 1, "script": "x"}
        peer.reply(cmd["id"], error="boom")
        t.join(timeout=10)
        assert isinstance(box["error"], ChromeBridgeError)
        assert "boom" in str(box["error"])
    finally:
        peer.close()


def test_command_timeout(bridge: ChromeBridge) -> None:
    peer = ExtensionPeer(bridge.port, bridge.token)
    t, box = _call_in_thread(bridge, "evaluate", {"tabId": 1, "script": "x"}, timeout=1.0)
    peer.next_command()  # receive but never reply
    t.join(timeout=10)
    assert isinstance(box["error"], ChromeBridgeError)
    assert "did not answer" in str(box["error"])
    # A silent peer is dropped so it cannot wedge later commands behind a
    # stuck socket; the extension (or a new one) reconnects and works.
    assert not bridge.extension_connected
    assert peer.incoming.get(timeout=10) is None
    peer2 = ExtensionPeer(bridge.port, bridge.token)
    try:
        t2, box2 = _call_in_thread(bridge, "list_tabs")
        cmd = peer2.next_command()
        peer2.reply(cmd["id"], result=[])
        t2.join(timeout=10)
        assert box2["result"] == []
    finally:
        peer2.close()


@pytest.mark.parametrize(
    ("timeout", "given_ms"),
    [(0.4, 200), (1.0, 700), (5.0, 4500), (30.0, 29000)],
    ids=["half", "least", "tenth", "most"],
)
def test_a_command_frame_leaves_the_extension_time_to_answer_its_deadline(
    bridge: ChromeBridge, timeout: float, given_ms: int,
) -> None:
    """The deadline a frame gives the extension runs short of the caller's by the reply margin.

    A tenth of the timeout, 0.3 s at least and 1 s at most, and never more than half of it.
    Chrome on macOS fires the timer of an extension's service worker up to 0.15 s late (Linux
    1 ms, Windows 8 ms).  A tenth of one second was less than that: the extension's "command
    exceeded its deadline" came in after the bridge's own wait, which dropped the connection.
    """
    peer = ExtensionPeer(bridge.port, bridge.token)
    try:
        started = time.monotonic()
        t, box = _call_in_thread(bridge, "list_tabs", timeout=timeout)
        cmd = peer.next_command()
        elapsed_ms = (time.monotonic() - started) * 1000
        peer.reply(cmd["id"], result=[])
        t.join(timeout=10)
        assert box["result"] == []
        # The frame is written a moment after the call began, with what is left by then
        # (a smaller budget never takes a larger margin).
        assert given_ms - elapsed_ms - 1 <= cmd["timeout_ms"] <= given_ms
    finally:
        peer.close()


def _parked_in_a_wait_of(thread: threading.Thread, function: str) -> bool:
    """Whether *thread* is blocked in a condition wait under a call of *function*."""
    assert thread.ident is not None
    frame = sys._current_frames().get(thread.ident)
    if frame is None:
        return False
    names = [entry.name for entry in traceback.extract_stack(frame)]
    return function in names and names[-1] == "wait"


def _catching(caught: list[BaseException], call: Callable[..., Any], *args: Any) -> None:
    """Thread body: make *call*, keeping what it raises (a Stop is the expected outcome)."""
    try:
        call(*args)
    except BaseException as exc:  # noqa: BLE001
        caught.append(exc)


def test_a_stop_while_waiting_for_the_reply_ends_the_wait_within_a_slice(
    bridge: ChromeBridge,
) -> None:
    """A Stop injected while ``call`` waits for the extension's reply ends the wait at once.

    ``Future.result(timeout)`` blocks in one C-level lock wait, where an
    injected ``KeyboardInterrupt`` is not delivered: a Stop waited out the
    whole command timeout (up to 120 s for ``use_my_chrome``).  The wait
    is sliced now, like every lock acquisition on a task thread.
    """
    peer = ExtensionPeer(bridge.port, bridge.token)  # receives, never answers
    caught: list[BaseException] = []
    thread = threading.Thread(
        target=_catching, args=(caught, bridge.call, "list_tabs"), daemon=True,
    )
    thread.start()
    try:
        peer.next_command()  # the frame is on the wire: the caller now waits for the reply
        assert wait_for(lambda: _parked_in_a_wait_of(thread, "result"))
        started = time.monotonic()
        assert inject(thread) == 1
        thread.join(5)
        assert not thread.is_alive(), "the Stop did not end the reply wait"
        assert time.monotonic() - started < 3
        assert [type(exc) for exc in caught] == [KeyboardInterrupt]
        conn = bridge._conn
        assert conn is not None and conn.pending == {}  # the stopped command was unregistered
        assert bridge.extension_connected  # the timeout path (a drop) was not taken
    finally:
        peer.close()
    # The wait for an extension to connect (the first call of a bridge it
    # has not found yet) is sliced the same way.
    assert wait_for(lambda: not bridge.extension_connected)
    caught.clear()
    waiter = threading.Thread(
        target=_catching, args=(caught, bridge.wait_for_extension, 30.0), daemon=True,
    )
    waiter.start()
    assert wait_for(lambda: _parked_in_a_wait_of(waiter, "wait_for_extension"))
    started = time.monotonic()
    assert inject(waiter) == 1
    waiter.join(5)
    assert not waiter.is_alive(), "the Stop did not end the wait for the extension"
    assert time.monotonic() - started < 3
    assert [type(exc) for exc in caught] == [KeyboardInterrupt]


def test_late_reply_for_unknown_id_ignored(bridge: ChromeBridge) -> None:
    peer = ExtensionPeer(bridge.port, bridge.token)
    try:
        peer.reply(999, result="late")  # never sent: must not confuse routing
        t, box = _call_in_thread(bridge, "list_tabs")
        cmd = peer.next_command()
        peer.reply(cmd["id"], result=[])
        t.join(timeout=10)
        assert box["result"] == []
    finally:
        peer.close()


def test_disconnect_mid_command_fails_call(bridge: ChromeBridge) -> None:
    peer = ExtensionPeer(bridge.port, bridge.token)
    t, box = _call_in_thread(bridge, "screenshot", {"tabId": 1}, timeout=30.0)
    peer.next_command()
    peer.close()
    t.join(timeout=10)
    assert isinstance(box["error"], ChromeBridgeError)
    assert "disconnected" in str(box["error"])
    assert not bridge.extension_connected


def test_second_connection_replaces_first(bridge: ChromeBridge) -> None:
    first = ExtensionPeer(bridge.port, bridge.token)
    second = ExtensionPeer(bridge.port, bridge.token)
    try:
        assert first.incoming.get(timeout=10) is None  # closed as replaced
        assert bridge.extension_connected
        t, box = _call_in_thread(bridge, "list_tabs")
        cmd = second.next_command()
        second.reply(cmd["id"], result=[])
        t.join(timeout=10)
        assert box["result"] == []
    finally:
        second.close()


def test_ping_pong(bridge: ChromeBridge) -> None:
    peer = ExtensionPeer(bridge.port, bridge.token)
    try:
        peer.ws.send(json.dumps({"type": "ping"}))
        assert peer.next_command() == {"type": "pong"}
    finally:
        peer.close()


class StalledPeer:
    """An authenticated extension socket that reads only when the test says so.

    Driven by hand over a raw socket with websockets' sans-I/O client
    protocol (the threaded client reads on its own and would answer, or
    fail on, whatever arrives): after the handshake nothing drains the
    socket, as behind an extension whose service worker stalled.
    """

    def __init__(self, bridge: ChromeBridge):
        self._writer: threading.Thread | None = None  # fill_pipe's, off Linux
        self.sock = socket.socket()
        # An explicit size pins the buffer: the kernel grows an unpinned
        # one while the pipe fills, and a write that found it full fits
        # a moment later.
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
        self.sock.settimeout(10)  # a missing frame fails the test instead of hanging it
        try:
            self.sock.connect(("127.0.0.1", bridge.port))
            self.proto = ClientProtocol(parse_uri(f"ws://127.0.0.1:{bridge.port}"))
            self.events: deque[Any] = deque()
            self.proto.send_request(self.proto.connect())
            self._flush()
            assert self._next_event().status_code == 101
            assert self.proto.handshake_exc is None
            nonce = self.recv_json()["nonce"]
            self.send_json(_hello(bridge.token, nonce))
            assert self.recv_json()["type"] == "hello_ok"
            assert bridge.wait_for_extension(5)
        except BaseException:
            self.sock.close()
            raise

    def _flush(self) -> None:
        for data in self.proto.data_to_send():
            self.sock.sendall(data)

    def _next_event(self) -> Any:
        # ``events_received`` hands over every event parsed so far and
        # forgets them: one read can carry the handshake response and the
        # challenge frame together, so the events are queued.
        while not self.events:
            data = self.sock.recv(65536)
            assert data, "the bridge closed the connection"
            self.proto.receive_data(data)
            self.events.extend(self.proto.events_received())
        return self.events.popleft()

    def recv_json(self) -> dict[str, Any]:
        return dict(json.loads(self._next_event().data))

    def send_json(self, obj: dict[str, Any]) -> None:
        self.proto.send_text(json.dumps(obj).encode())
        self._flush()

    def fill_pipe(self, bridge: ChromeBridge) -> None:
        """Fill the kernel buffers from the bridge's socket towards this peer.

        The next write of a single byte on the bridge's side then blocks in
        ``sendall``: the state a stalled extension leaves the bridge in.
        On Linux the writes are ``MSG_DONTWAIT`` sends on the bridge's
        socket, which leave its blocking mode alone.  Elsewhere
        (``MSG_DONTWAIT`` does not exist on Windows, and macOS still
        blocks a large send that finds the buffer partly full) a daemon
        thread makes blocking sends on a duplicate of the bridge's socket,
        whose mode is never changed (it is shared with the bridge's), until
        one of them stays blocked; it ends when the connection is shut
        down or this peer aborts.  On Linux, filled in
        rounds: this peer's kernel still opens its window a little after
        a write found no room (its window updates ride delayed acks, at
        most 200 ms apart), so a round ends only when a one-byte probe
        still finds the pipe full after that.
        """
        conn = bridge._conn
        assert conn is not None
        conn.ws.socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)  # pinned too
        if sys.platform == "linux":
            _fill(conn.ws.socket, socket.MSG_DONTWAIT)
            return
        sent = [0]
        self._writer = threading.Thread(
            target=_write_zeros, args=(conn.ws.socket.dup(), sent), daemon=True
        )
        self._writer.start()
        deadline = time.monotonic() + 30
        while True:
            before = sent[0]
            time.sleep(0.5)
            if sent[0] == before and self._writer.is_alive():
                return  # a send stayed blocked: the pipe is full
            assert self._writer.is_alive(), "the bridge's socket failed while filling"
            assert time.monotonic() < deadline, "the peer kept draining the pipe"

    def abort(self) -> None:
        """Close with data unread: the bridge's blocked write fails at once."""
        self.sock.close()
        if self._writer is not None:
            self._writer.join(10)
            assert not self._writer.is_alive(), "a filling write outlived the connection"


def _write_zeros(sock: socket.socket, sent: list[int]) -> None:
    """Make blocking sends of zeros on *sock*, counting bytes in *sent*, until one fails."""
    with sock:
        try:
            while True:
                sent[0] += sock.send(b"\0" * 65536)
        except OSError:
            pass  # the connection was shut down or the peer went away


def _fill(sock: socket.socket, flags: int) -> None:
    """Send zeros on *sock* until a one-byte probe still finds no room 0.3 s later."""
    deadline = time.monotonic() + 30
    while True:
        assert time.monotonic() < deadline, "the peer kept draining the pipe"
        try:
            sock.send(b"\0" * 65536, flags)
            continue
        except BlockingIOError:
            time.sleep(0.3)
        try:
            sock.send(b"\0", flags)
        except BlockingIOError:
            return


def _line_at(thread: threading.Thread | None, function: str) -> str:
    """The source line *thread* is at in its innermost call of *function* ("" outside one)."""
    frame = None if thread is None else sys._current_frames().get(thread.ident or 0)
    while frame is not None and frame.f_code.co_name != function:
        frame = frame.f_back
    if frame is None:
        return ""
    return linecache.getline(frame.f_code.co_filename, frame.f_lineno)


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="only Linux's loopback keeps a pipe full once fill_pipe's probe found it so: "
    "macOS keeps opening room for seconds under load, and Windows still completes a "
    "small blocking send, so the pong is written instead of stalling",
)
def test_a_pong_the_extension_stopped_reading_is_cut_and_the_connection_dropped(
    bridge: ChromeBridge,
) -> None:
    """A peer that still pings but no longer drains its socket must not wedge the bridge.

    The reply to its ping blocks in ``sendall`` with the send lock held, as
    behind a stalled extension.  Bounded like a command's write, the pong is
    cut by its watchdog, the connection is dropped and a fresh extension
    connection works.  Unbounded, every later command failed as "busy"
    while the bridge still reported the extension as connected.
    """
    stalled = StalledPeer(bridge)
    try:
        stalled.fill_pipe(bridge)
        stalled.send_json({"type": "ping"})
        assert wait_for(lambda: not bridge.extension_connected, timeout=10.0)
        peer = ExtensionPeer(bridge.port, bridge.token, responder=lambda cmd: "answered")
        try:
            assert bridge.call("list_tabs", timeout=5) == "answered"
        finally:
            peer.close()
    finally:
        stalled.abort()


@pytest.mark.skipif(sys.platform != "linux", reason="needs a pipe that stays full, as above")
def test_a_pong_written_as_its_deadline_passes_keeps_the_connection(bridge: ChromeBridge) -> None:
    """A watchdog that fired as the write returned cuts nothing once the write has returned.

    ``Timer.cancel`` does not stop a timer whose thread is already in its
    body: the watchdog of a pong that got through at the very end of its
    budget shut the socket down afterwards, under whatever the healthy
    connection carried next.  The watchdog's thread is parked as it
    enters its body (a profile hook: nothing is replaced), the peer
    drains the pipe so the write returns, and the watchdog is let go.
    """
    stalled = StalledPeer(bridge)
    fired, written = threading.Event(), threading.Event()
    watchdogs: list[threading.Thread] = []
    conn = bridge._conn
    assert conn is not None

    def park(frame: Any, event: str, arg: Any) -> None:
        if (
            event == "call"
            and frame.f_code is chrome_bridge._cut_socket.__code__
            and frame.f_locals["sock"] is conn.ws.socket  # this connection's watchdog only
        ):
            watchdogs.append(threading.current_thread())
            fired.set()
            written.wait(30)

    try:
        stalled.fill_pipe(bridge)
        earlier = threading.getprofile()
        threading.setprofile(park)  # for the watchdog's thread, started by the pong's write
        try:
            stalled.send_json({"type": "ping"})
            assert fired.wait(chrome_bridge._PONG_TIMEOUT_SECS + 10), "the watchdog never fired"
        finally:
            threading.setprofile(earlier)
        stalled.sock.settimeout(0.2)
        deadline = time.monotonic() + 10
        while not conn.lock.acquire(blocking=False):  # held by the pong's write
            assert time.monotonic() < deadline, "the drained pong was never written"
            try:
                stalled.sock.recv(1 << 20)
            except TimeoutError:
                pass
        conn.lock.release()
        written.set()
        watchdogs[0].join(5)
        assert not watchdogs[0].is_alive()
        try:  # what was still in the pipe: the fill's last bytes, the pong
            while stalled.sock.recv(1 << 20):
                pass
        except TimeoutError:
            pass
        assert bridge.extension_connected
        pong = Frame(Opcode.TEXT, json.dumps({"type": "pong"}).encode()).serialize(mask=False)
        stalled.send_json({"type": "ping"})
        stalled.sock.settimeout(5)
        received = b""
        while len(received) < len(pong):
            part = stalled.sock.recv(len(pong) - len(received))
            assert part, "the watchdog cut the connection after its write had returned"
            received += part
        assert received == pong
    finally:
        written.set()
        stalled.abort()


def test_stop_does_not_wait_for_a_peer_that_stopped_reading(bridge: ChromeBridge) -> None:
    """``stop()`` shuts the live socket down before closing it, as the timeout path does.

    A bare close writes a close frame and waits for the peer's, up to
    websockets' 10 s close_timeout: a peer that stopped reading held the
    daemon's shutdown for that long.
    """
    stalled = StalledPeer(bridge)
    stopper = threading.Thread(target=bridge.stop)
    try:
        stalled.fill_pipe(bridge)
        stopper.start()
        stopper.join(5)
        assert not stopper.is_alive(), "stop() waited for the peer"
        assert not bridge.extension_connected
    finally:
        stalled.abort()
        if stopper.ident is not None:
            stopper.join(30)


def test_a_handshake_in_flight_cannot_connect_a_stopped_bridge() -> None:
    """The extension's hello lands after ``stop()``: the stopped bridge must not keep it.

    Closing the listener does not end an accepted handshake; published,
    the connection would keep the extension away from any live bridge.
    """
    b = ChromeBridge(port=0, write_config=False)
    b.start()
    ws = connect(f"ws://127.0.0.1:{b.port}")
    try:
        nonce = json.loads(ws.recv(timeout=5))["nonce"]
        b.stop()
        # websockets 17 closes the connection as its server shuts down: there
        # the hello itself is refused.
        with pytest.raises(ConnectionClosed):
            ws.send(json.dumps(_hello(b.token, nonce)))
            ws.send(json.dumps({"type": "ping"}))
            while True:
                msg = json.loads(ws.recv(timeout=5))
                assert msg.get("type") != "pong", "a stopped bridge serves the extension"
        assert not b.extension_connected
    finally:
        ws.close()
        b.stop()


def test_call_without_extension(bridge: ChromeBridge) -> None:
    with pytest.raises(ChromeBridgeError, match="not connected"):
        bridge.call("list_tabs", timeout=1.0)


def test_bind_conflict(bridge: ChromeBridge) -> None:
    other = ChromeBridge(port=bridge.port, write_config=False)
    with pytest.raises(ChromeBridgeError, match="cannot listen"):
        other.start()


# -- extension install dir, config file, ownership between processes ------
# All under the test session's temporary KISS_HOME (conftest), never the
# user's ~/.kiss.


def _config() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((extension_dir() / CONFIG_FILE_NAME).read_text())
    return data


def test_start_installs_extension_and_writes_config_under_kiss_home() -> None:
    ext = extension_dir()
    assert ext == Path(os.environ["KISS_HOME"]) / "chrome_extension"
    bundled = Path(chrome_bridge.__file__).parent / "chrome_extension"
    b = ChromeBridge(write_config=True)
    b.start()
    try:
        assert b.port != 0  # ephemeral: whatever the kernel handed out
        # The manifest is installed with the brand filled in: Chrome lists
        # the extension under the product's name, never the placeholder
        # or the stock name.  Its version is the one the bridge takes.
        manifest = json.loads((ext / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["name"] == f"{PRODUCT_NAME} Bridge"
        assert manifest["version"] == extension_version()
        # The worker it names is the bundled one, in a file of this build's own.
        worker = ext / manifest["background"]["service_worker"]
        assert worker.name == f"background-{extension_version()}.js"
        assert worker.read_bytes() == (bundled / "background.js").read_bytes()
        assert "{{" not in (ext / "manifest.json").read_text(encoding="utf-8")
        assert "{{PRODUCT_NAME}}" in (bundled / "manifest.json").read_text(encoding="utf-8")
        cfg_path = ext / CONFIG_FILE_NAME
        assert _config() == {"port": b.port, "token": b.token}
        # Windows chmod only toggles the read-only bit.
        assert IS_WINDOWS or cfg_path.stat().st_mode & 0o777 == 0o600
        # The extension dir is where the user is told to "Load unpacked".
        with pytest.raises(ChromeBridgeError, match=re.escape(str(ext))):
            b.call("list_tabs", timeout=1.0)
    finally:
        b.stop()
    # Stopping withdraws the file: the extension reports a missing bridge
    # instead of retrying a dead port.
    assert not cfg_path.exists()


def test_install_neither_replaces_nor_removes_a_worker_file_chrome_may_read() -> None:
    """Chrome reads a worker's size, then its bytes: no install changes the file in between.

    Every build's worker has a file of its own, which its manifest names,
    so an install leaves the worker of every other build as it is (here
    the ``background.js`` of an install from before workers were named
    after their build, and one of another build), however long ago this
    one was installed: a Chrome that loaded another build's manifest
    starts that build's worker whenever the extension is switched on, and
    another process may be installing that build right now.
    """
    ext = extension_dir()
    ext.mkdir(parents=True, exist_ok=True)
    stale = b"// the worker of another install\n"
    others = [ext / "background.js", ext / "background-1.2.3.4.js"]
    for other in others:
        other.write_bytes(stale)
    try:
        chrome_bridge.install_extension()
        files = chrome_bridge.bundled_extension()
        worker = ext / json.loads(files["manifest.json"])["background"]["service_worker"]
        assert worker.name == f"background-{extension_version()}.js"
        assert {name: (ext / name).read_bytes() for name in files} == files
        bundled = (chrome_bridge._EXTENSION_SOURCE / "background.js").read_bytes()
        assert files[worker.name] == bundled
        assert worker.stat().st_mode & 0o444 == 0o444  # Chrome can read it
        written = [(ext / name).stat().st_mtime_ns for name in files]
        chrome_bridge.install_extension()  # nothing changed: nothing is written again
        assert [(ext / name).stat().st_mtime_ns for name in files] == written
        a_year_ago = time.time() - 365 * 24 * 3600
        os.utime(ext / "manifest.json", (a_year_ago, a_year_ago))
        chrome_bridge.install_extension()
        assert [other.read_bytes() for other in others] == [stale, stale]
    finally:
        for other in others:
            other.unlink(missing_ok=True)


# -- the extension's folder in the user's home directory -------------------
# A state directory directly in the home directory needs a home of its own:
# these run the product in processes whose home is a temporary folder.

_INSTALL = "from kiss.agents.sorcar import chrome_bridge as b; print(b.install_extension())"
_LAZY_START = """
from kiss.agents.sorcar.chrome_bridge import ChromeBridge, ChromeBridgeError
try:
    ChromeBridge.instance()
except ChromeBridgeError as e:
    print(e)
"""
# What an install from before the move left in <state directory>/chrome_extension.
_EARLIER = {
    "manifest.json": '{"version": "1.2.3.4"}\n',
    "background.js": "// the worker of an install from before workers were named\n",
    "background-1.2.3.4.js": "// the worker of another build\n",
    ".bridge-config.json.lock": "",
}
# What is no file of the extension's, a picture in a subfolder that is no text among it.
_NOTE, _PICTURE = b"my notes\n", b"\x89PNG\r\n\x1a\n\xff\x00"
# The staging file of a write of the config that was killed.
_STAGED = ".bridge-config.json-0123456789abcdef0123456789abcdef"


def _at_home(
    home: Path, state: Path, script: str = _INSTALL, processes: int = 1
) -> tuple[str, str]:
    """Run *script* in *processes* processes at once whose home directory is *home*.

    Args:
        home: Their home directory, a temporary folder: never this user's.
        state: Their state directory (``KISS_HOME``).
        script: What each runs: by default it installs the extension and prints its folder.
        processes: How many (a daemon may start while ``install.sh`` installs).

    Returns:
        What the last of them printed and what all of them logged.
    """
    # Pinned to this checkout's sources: a child that inherits no absolute
    # source path imports whatever ``kiss`` is installed, another checkout's.
    env = source_pinned_env(HOME=str(home), USERPROFILE=str(home), KISS_HOME=str(state))
    running: list[subprocess.Popen[str]] = []
    printed, logged = "", ""
    try:
        for _ in range(processes):  # all started before any is waited for
            running.append(subprocess.Popen(
                [sys.executable, "-c", script],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ))
        for process in running:
            printed, errors = process.communicate(timeout=120)
            assert process.returncode == 0, errors
            logged += errors
    finally:
        for process in running:  # a launch, a wait or an assertion failed: reap the rest
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=30)
    return printed.strip(), logged


def _folder(path: Path, files: dict[str, str]) -> None:
    """Make the folder *path* holding *files*."""
    path.mkdir(parents=True)
    for name, text in files.items():
        (path / name).write_text(text)


def _stamps(*folders: Path) -> list[tuple[str, int, int]]:
    """Every entry of *folders* with its inode and the time it was written, links not followed."""
    entries = [entry for folder in folders for entry in folder.iterdir()]
    return sorted((str(e), os.lstat(e).st_ino, os.lstat(e).st_mtime_ns) for e in entries)


def test_the_extension_folder_is_in_the_home_directory_named_after_the_state_directory(
    tmp_path: Path,
) -> None:
    """Chrome's "Load unpacked" dialog shows no hidden folder: the folder is not in one."""
    home, apart = tmp_path / "home", tmp_path / "opt" / "sorcar"
    home.mkdir()
    assert _at_home(home, home / ".kiss")[0] == str(home / "kiss_chrome_extension")
    # A brand's, beside it: each daemon publishes its bridge in a folder of its own.
    assert _at_home(home, home / ".s10s")[0] == str(home / "s10s_chrome_extension")
    # A first install makes nothing else in the home directory, not even the state directory.
    assert sorted(os.listdir(home)) == ["kiss_chrome_extension", "s10s_chrome_extension"]
    # A state directory that is elsewhere keeps the folder: its files stay together.
    assert _at_home(home, apart)[0] == str(apart / "chrome_extension")
    assert os.listdir(apart) == ["chrome_extension"] and len(os.listdir(home)) == 2


@posix_only("creating a symlink needs no privilege")
@pytest.mark.parametrize(
    "left",
    ["folder", "bridge", "newer-bridge", "link-elsewhere", "dangling-link", "killed", "undeleted"],
)
def test_the_folder_of_an_earlier_install_becomes_a_link_to_the_one_in_the_home_directory(
    left: str, tmp_path: Path
) -> None:
    """Chrome reads the extension from the path it loaded it from: the path leads to the new folder.

    Whatever an earlier install, or an install that was killed half-way,
    left at the old path, three installs at once (a daemon may start
    while ``install.sh`` runs) leave a link to the new folder there and,
    in the new folder, what Chrome may still ask for: the workers of
    other builds and the ``bridge-config.json`` of a daemon still
    running, readable by the user alone, unless a bridge is published in
    the new folder already.  This build's manifest is the one installed,
    and a further install changes nothing.

    Review 2026-11-29: only the ``.js`` and ``.json`` files of the old
    folder itself were carried over, and whatever else it held was
    deleted with it.  Every file the new folder lacks is carried, byte
    for byte, those of subfolders too; only the lock and staging files
    of the bridge's own writes are left behind.  A second round found a
    folder linked from elsewhere dropped with what it led to: a link is
    carried as a link, an empty folder as a folder, and what is in the
    new folder under a name stays.  A pipe cannot be copied.
    """
    home = tmp_path / "home"
    state, new = home / ".kiss", home / "kiss_chrome_extension"
    old, aside = state / "chrome_extension", state / ".chrome_extension.old"
    state.mkdir(parents=True)
    daemon, newer = b'{"port": 1, "token": "old"}', b'{"port": 2, "token": "new"}'
    carried: dict[str, bytes] = {}
    if left == "link-elsewhere":
        _folder(tmp_path / "elsewhere", _EARLIER)
        old.symlink_to(tmp_path / "elsewhere")
    elif left == "dangling-link":
        old.symlink_to(tmp_path / "nowhere")
    elif left in ("killed", "undeleted"):  # between the old folder's rename and the link's, after
        _folder(aside, _EARLIER)
        (old if left == "undeleted" else state / ".chrome_extension.link").symlink_to(new)
    else:
        _folder(old, _EARLIER)
        (old / "icons").mkdir()
        (old / "icons" / "icon.png").write_bytes(_PICTURE)
        (old / "notes.txt").write_bytes(_NOTE)
        (old / _STAGED).write_text('{"port": 1, "tok')
        (tmp_path / "shared").mkdir()
        (tmp_path / "shared" / "icon.png").write_bytes(_PICTURE)
        (old / "shared").symlink_to(tmp_path / "shared", target_is_directory=True)
        (old / "gone").symlink_to("nowhere")
        (old / "empty").mkdir()
        os.mkfifo(old / "pipe")
        carried = {name: text.encode() for name, text in _EARLIER.items() if name.endswith(".js")}
        carried |= {"icons/icon.png": _PICTURE, "notes.txt": _NOTE}
        if left != "folder":
            (old / CONFIG_FILE_NAME).write_bytes(daemon)
            carried[CONFIG_FILE_NAME] = daemon
        if left == "newer-bridge":  # nothing of the new folder is replaced
            mine_already = b"the new folder's\n"
            there = {CONFIG_FILE_NAME: newer, "notes.txt": mine_already, "gone": mine_already}
            carried |= there
            _folder(new, {name: content.decode() for name, content in there.items()})
    folder, logged = _at_home(home, state, processes=3)
    assert folder == str(new) and "could not" not in logged, logged
    assert old.is_symlink() and Path(os.readlink(old)) == new
    assert sorted(os.listdir(state)) == [".chrome_extension.lock", "chrome_extension"]
    mine = chrome_bridge.bundled_extension()
    assert {name: (new / name).read_bytes() for name in mine} == mine
    others = {
        file.relative_to(new).as_posix(): file.read_bytes()
        for file in new.rglob("*")
        if file.is_file() and file.name not in mine
    }
    assert others == carried
    if carried:  # the old path held a folder
        assert (new / "shared").is_symlink()
        assert (old / "shared" / "icon.png").read_bytes() == _PICTURE
        assert (new / "gone").is_symlink() == (left != "newer-bridge")
        assert (new / "empty").is_dir() and not os.path.lexists(new / "pipe")
    assert left != "bridge" or (new / CONFIG_FILE_NAME).stat().st_mode & 0o777 == 0o600
    stamps = _stamps(state, new)
    _at_home(home, state)
    assert _stamps(state, new) == stamps


@pytest.mark.parametrize("cause", ["no-link", "unlistable"])
def test_an_old_folder_that_cannot_become_a_link_stays_and_the_new_one_is_installed(
    cause: str, tmp_path: Path
) -> None:
    """Where no link can be made the install goes on, and a warning says what is left to do.

    A folder in the way of the name the link is made under stands for an
    operating system that refuses the link (Windows without the
    privilege): either fails before anything of the old folder changed.
    So does an old folder with a subfolder that cannot be listed: what
    is in it could not be carried over, and the folder is not deleted
    over it.
    """
    home = tmp_path / "home"
    old, new = home / ".kiss" / "chrome_extension", home / "kiss_chrome_extension"
    _folder(old, _EARLIER)
    locked = old / "locked"
    if cause == "no-link":
        _folder(old.with_name(".chrome_extension.link"), {"in the way": ""})
    elif os.name == "nt" or os.geteuid() == 0:
        pytest.skip("every folder can be listed by this user")
    else:
        _folder(locked, {"note": "mine"})
        locked.chmod(0)
    try:
        folder, logged = _at_home(home, home / ".kiss")
    finally:
        if locked.exists():
            locked.chmod(0o700)
    assert folder == str(new)
    assert f"{old} could not be made a link to the Chrome extension's folder {new}" in logged
    assert "has to load it from the new one" in logged
    mine = chrome_bridge.bundled_extension()
    assert {file.name: file.read_bytes() for file in new.iterdir()} == mine
    assert {file.name: file.read_text() for file in old.iterdir() if file.is_file()} == _EARLIER
    assert not old.is_symlink() and (cause == "no-link" or (locked / "note").read_text() == "mine")


@posix_only("creating a symlink needs no privilege")
def test_a_lazy_start_defers_to_the_bridge_a_daemon_published_in_the_old_folder(
    tmp_path: Path,
) -> None:
    """A daemon from before the move publishes in the old folder: a start beside it finds it.

    The start that defers installs nothing of its own, so what Chrome
    loads through the link is still that daemon's: its manifest, its
    workers and its bridge.
    """
    home = tmp_path / "home"
    old, new = home / ".kiss" / "chrome_extension", home / "kiss_chrome_extension"
    daemon = ChromeBridge(write_config=False)  # serves; published below, where that daemon did
    daemon.start()
    try:
        earlier = _EARLIER | {
            CONFIG_FILE_NAME: json.dumps({"port": daemon.port, "token": daemon.token})
        }
        _folder(old, earlier)
        refusal, _ = _at_home(home, home / ".kiss", _LAZY_START)
        assert f"already serves the Chrome bridge on port {daemon.port}" in refusal
    finally:
        daemon.stop()
    assert Path(os.readlink(old)) == new
    # The lock file is the new folder's own, made for the look at the bridge.
    assert {file.name: file.read_text() for file in new.iterdir()} == earlier


@pytest.mark.parametrize("at", ["publication", "registration"])
def test_a_stop_during_the_lazy_start_leaves_no_orphan_bridge(at: str) -> None:
    """A Stop landing in ``instance()``'s start strands no server: the next start succeeds.

    The server thread and the config file are published before the
    singleton is installed; a Stop (an injected ``KeyboardInterrupt``)
    landing after the publication, or after ``start`` returned and before
    the singleton was set, left a live, ownerless server that every later
    ``instance()`` deferred to as "another KISS process".
    """
    caught: list[str] = []
    servers: list[Server] = []

    def stop_at(frame: Any, event: str, arg: Any) -> None:
        if at == "publication" and event == "call" and frame.f_code.co_name == "info":
            if frame.f_back.f_code is ChromeBridge.start.__code__:  # start's final log line
                servers.append(frame.f_back.f_locals["self"]._server)
                raise KeyboardInterrupt
        if at == "registration" and event == "c_call" and arg is atexit.register:
            servers.append(frame.f_locals["bridge"]._server)
            raise KeyboardInterrupt

    def worker() -> None:
        sys.setprofile(stop_at)
        try:
            ChromeBridge.instance()
        except BaseException as exc:  # noqa: BLE001 - the Stop is the expected outcome
            caught.append(type(exc).__name__)
        finally:
            sys.setprofile(None)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(30)
    assert not thread.is_alive()
    assert caught == ["KeyboardInterrupt"]
    assert ChromeBridge._instance is None
    assert not (extension_dir() / CONFIG_FILE_NAME).exists()  # withdrawn with the server
    assert servers[0].socket.fileno() == -1  # nothing serves the stranded port any more
    again = ChromeBridge.instance()  # not "another KISS process already serves"
    assert again.port != 0 and _config() == {"port": again.port, "token": again.token}


def test_bundled_manifest_survives_quotes_and_backslashes_in_the_brand() -> None:
    # A product name with JSON-special characters still yields a valid
    # manifest (the values are escaped into the JSON strings).
    brand = {"product_name": 'ACME "Assistant" C:\\Tools é'}
    files = chrome_bridge.bundled_extension(brand)
    manifest = json.loads(files["manifest.json"])
    assert manifest["name"] == 'ACME "Assistant" C:\\Tools é Bridge'
    # default_title: the key Chrome reads the toolbar tooltip from.
    assert manifest["action"]["default_title"].startswith('ACME "Assistant" C:\\Tools é Bridge')
    assert 'ACME "Assistant" C:\\Tools é agent' in manifest["description"]
    # The version names the build, in numbers Chrome takes (four of at most
    # 65535): another brand's manifest is another build.
    version = [int(part) for part in manifest["version"].split(".")]
    assert len(version) == 4 and max(version) <= 65535
    assert manifest["version"] == extension_version(brand) != extension_version()
    # The worker is the same under every brand, in the file its manifest names.
    worker = manifest["background"]["service_worker"]
    assert worker == f"background-{manifest['version']}.js"
    stock = chrome_bridge.bundled_extension()
    assert files[worker] == stock[f"background-{extension_version()}.js"]


def test_second_process_defers_to_a_live_bridge_and_daemon_takes_over() -> None:
    daemon = ChromeBridge(write_config=True)
    daemon.start(takeover=True)
    try:
        # A CLI run beside the daemon: the extension stays with the daemon,
        # and the refused start binds nothing (websockets never closes a
        # Server's shutdown pipe: every refused use_my_chrome call leaked
        # its two descriptors).  The descriptors are counted from the moment
        # the daemon's serving loop waits in its selector, a descriptor the
        # loop opens itself after start() has returned: opened after the
        # count, it was held against the refused starts.
        serving = daemon._server_thread
        assert wait_for(lambda: "poller.select()" in _line_at(serving, "serve_forever"))
        open_fds = 0 if IS_WINDOWS else len(os.listdir("/dev/fd"))
        for _ in range(3):
            cli = ChromeBridge(write_config=True)
            with pytest.raises(ChromeBridgeError, match=f"port {daemon.port}"):
                cli.start()
            assert cli.port == 0
        assert IS_WINDOWS or wait_for(lambda: len(os.listdir("/dev/fd")) <= open_fds)
        assert _config()["token"] == daemon.token
        # A restarted daemon (its predecessor still up during the overlap)
        # takes the file over...
        successor = ChromeBridge(write_config=True)
        successor.start(takeover=True)
        try:
            assert _config() == {"port": successor.port, "token": successor.token}
            # ...and the predecessor's stop leaves the newer file alone.
            daemon.stop()
            assert _config()["token"] == successor.token
        finally:
            successor.stop()
        assert not (extension_dir() / CONFIG_FILE_NAME).exists()
    finally:
        daemon.stop()


class _ClosedWhileRegistered(socket.socket):
    """A listening socket closed just after the serving loop looked its descriptor up.

    ``stop()`` closes the socket from another thread.  The moment that
    close has to land in, between the selector's lookup of the descriptor
    and its registration, is two calls wide: the close is made here
    instead, by the lookup, which only the serving thread makes.
    """

    def fileno(self) -> int:
        fd = super().fileno()
        if fd != -1 and threading.current_thread() is not threading.main_thread():
            self.close()
        return fd


@pytest.mark.filterwarnings("error::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_stop_while_the_serving_loop_starts_ends_the_loop_quietly() -> None:
    """``stop()`` may close the listening socket while the loop that serves it is starting.

    websockets returns from the loop for a socket closed before the loop
    looks its descriptor up, not for one closed between that lookup and
    the selector's registration: the registration failed (``EBADF``) and
    the serving thread died of it, its traceback on stderr.  Seen under
    load in the test above, whose successor is stopped right after its
    start.
    """
    bridge = ChromeBridge(write_config=False)
    server = bridge._bind()
    server.socket = _ClosedWhileRegistered(fileno=server.socket.detach())
    try:
        bridge._serve(server)
        thread = bridge._server_thread
        assert thread is not None
        thread.join(10)
        assert not thread.is_alive()
        assert server.socket.fileno() == -1
    finally:
        bridge.stop()


# Five rounds of two bridges started at the same moment.  Each round prints,
# as one JSON line, what each start did (the port and token it serves, or its
# error), the config published once both returned, and whether the two stops
# left a config behind.  A start that never returns ends the process with an
# error: its threads are daemons, none outlives it.  So does an error that
# ended a thread of a bridge, which would otherwise reach stderr alone.
_TWO_STARTS_AT_ONCE = """
import json
import threading
from kiss.agents.sorcar.chrome_bridge import CONFIG_FILE_NAME, ChromeBridge, extension_dir


def start(bridge, gate, starts, index):
    try:
        gate.wait()
        bridge.start()
        starts[index] = {"port": bridge.port, "token": bridge.token}
    except Exception as e:  # reported to the test, not lost with the thread
            starts[index] = {"error": f"{type(e).__name__}: {e}"}


def record(args):
    uncaught.append(f"{args.thread.name if args.thread else '?'}: {args.exc_value!r}")


uncaught = []
threading.excepthook = record
config = extension_dir() / CONFIG_FILE_NAME
for _ in range(5):
    bridges = [ChromeBridge(write_config=True) for _ in range(2)]
    starts = [None, None]
    gate = threading.Barrier(2, timeout=10)
    threads = [
        threading.Thread(target=start, args=(bridges[i], gate, starts, i), daemon=True)
        for i in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    if any(thread.is_alive() for thread in threads):
        raise SystemExit(f"a start never returned: {starts}")
    published = json.loads(config.read_text()) if config.exists() else None
    for bridge in bridges:  # the loser's stop withdraws nothing of the winner's
        bridge.stop()
    if uncaught:
        raise SystemExit(f"errors ended threads of the bridges: {uncaught}")
    print(json.dumps({"starts": starts, "published": published, "left": config.exists()}))
"""


def test_two_lazy_starts_at_once_publish_exactly_one_bridge(tmp_path: Path) -> None:
    """Two CLI runs start their bridge together: one publishes, the other defers to it.

    The "is another bridge live?" probe and the publication are one critical
    section; apart, both starts found no live bridge and both published, and
    the one whose file lost served a port the extension never reads.

    The starts run in a process of their own whose home is a temporary
    folder, killed when it outlives its deadline: a start that hangs (what
    the critical section could do) cannot be stopped from outside, and as
    a thread of this process it published its config and installed the
    extension, late, into the state directory of the tests that followed.
    """
    home = tmp_path / "home"
    home.mkdir()
    printed, logged = _at_home(home, home / ".kiss", _TWO_STARTS_AT_ONCE)
    rounds = [json.loads(line) for line in printed.splitlines()]
    assert len(rounds) == 5, (printed, logged)
    for outcome in rounds:
        winners = [start for start in outcome["starts"] if "error" not in start]
        assert len(winners) == 1, outcome
        assert outcome["published"] == winners[0], outcome
        refusal = next(start["error"] for start in outcome["starts"] if "error" in start)
        assert refusal.startswith("ChromeBridgeError: "), outcome
        assert f"port {winners[0]['port']}" in refusal, outcome
        assert not outcome["left"], outcome


def test_stale_config_of_a_dead_bridge_is_replaced() -> None:
    dead = ChromeBridge(write_config=True)
    dead.start()
    stale = (extension_dir() / CONFIG_FILE_NAME).read_text()
    dead.stop()  # the process died: nothing serves the port, and its file stays
    (extension_dir() / CONFIG_FILE_NAME).write_text(stale)
    try:
        assert _config()["port"] == dead.port
        b = ChromeBridge(write_config=True)
        b.start()  # no takeover needed: nothing answers on the stale port
        try:
            assert _config() == {"port": b.port, "token": b.token}
        finally:
            b.stop()
    finally:
        (extension_dir() / CONFIG_FILE_NAME).unlink(missing_ok=True)


def test_config_naming_a_non_bridge_listener_is_replaced() -> None:
    # The stale port was reused by an unrelated service (here: a bridge
    # test peer that never sends a challenge): not a bridge, so replaced.
    other = socket.socket()
    other.bind(("127.0.0.1", 0))
    other.listen()
    ext = extension_dir()
    ext.mkdir(parents=True, exist_ok=True)
    (ext / CONFIG_FILE_NAME).write_text(json.dumps({"port": other.getsockname()[1], "token": "x"}))
    try:
        b = ChromeBridge(write_config=True)
        b.start()
        try:
            assert _config()["token"] == b.token
        finally:
            b.stop()
    finally:
        other.close()
        (ext / CONFIG_FILE_NAME).unlink(missing_ok=True)


def test_garbage_config_is_replaced() -> None:
    ext = extension_dir()
    ext.mkdir(parents=True, exist_ok=True)
    (ext / CONFIG_FILE_NAME).write_text("[not an object")
    b = ChromeBridge(write_config=True)
    b.start()
    try:
        assert _config()["token"] == b.token
    finally:
        b.stop()


def _connect_into(late: Future[ExtensionPeer], bridge: ChromeBridge) -> None:
    """Connect an extension peer to *bridge*, settling *late* with it or the failure."""
    try:
        late.set_result(ExtensionPeer(bridge.port, bridge.token))
    except BaseException as exc:  # noqa: BLE001 - raised by the test's result()
        late.set_exception(exc)


def test_wait_for_extension(bridge: ChromeBridge) -> None:
    assert bridge.wait_for_extension(0.1) is False
    late: Future[ExtensionPeer] = Future()
    timer = threading.Timer(0.3, _connect_into, (late, bridge))
    timer.start()
    try:
        assert bridge.wait_for_extension(5.0) is True
        assert bridge.extension_connected
    finally:
        timer.join(15)
        assert not timer.is_alive(), "the peer never connected"
        late.result(timeout=0).close()  # raises what the constructor raised
    assert wait_for(lambda: not bridge.extension_connected)
    assert bridge.wait_for_extension(0.1) is False  # cleared with the connection


def test_start_if_enabled_follows_the_setting() -> None:
    saved = load_config().get("chrome_bridge", False)
    try:
        save_config({"chrome_bridge": False})
        # A home with the setting stored as off and no extension folder yet
        # (an installation from before the bridge was on by default): the
        # folder Settings names for "Load unpacked" is written all the same.
        shutil.rmtree(extension_dir(), ignore_errors=True)
        start_if_enabled()
        assert ChromeBridge._instance is None
        manifest = json.loads((extension_dir() / "manifest.json").read_text(encoding="utf-8"))
        assert (extension_dir() / manifest["background"]["service_worker"]).is_file()
        assert not (extension_dir() / CONFIG_FILE_NAME).exists()
        save_config({"chrome_bridge": True})
        start_if_enabled()
        started = ChromeBridge._instance
        assert started is not None and started.port != 0
        assert _config()["token"] == started.token
        start_if_enabled()  # idempotent: the running bridge is kept
        assert ChromeBridge._instance is started
        assert ChromeBridge.instance() is started
    finally:
        save_config({"chrome_bridge": saved})
        ChromeBridge.shutdown()
    assert ChromeBridge._instance is None
    assert not (extension_dir() / CONFIG_FILE_NAME).exists()
    ChromeBridge.shutdown()  # a no-op without a bridge


# -- use_my_chrome (WebUseTool) --------------------------------------------
# These use the process-wide singleton the tool itself uses, started lazily
# by the first call of each test and shut down by the autouse fixture.


def test_tool_validates_before_connecting() -> None:
    tool = WebUseTool()
    assert "needs tab_id" in tool.use_my_chrome("evaluate", script="1+1")
    assert "needs a url" in tool.use_my_chrome("open_tab")
    assert "needs a url" in tool.use_my_chrome("navigate", tab_id=3)
    assert "needs a script" in tool.use_my_chrome("evaluate", tab_id=3)
    assert "needs tab_id" in tool.use_my_chrome("snapshot")
    assert "needs tab_id" in tool.use_my_chrome("click", uid=3)
    assert "needs a uid" in tool.use_my_chrome("click", tab_id=3)
    assert "needs a uid" in tool.use_my_chrome("type_text", tab_id=3, text="hi")
    assert "unknown action" in tool.use_my_chrome("hack", tab_id=3)


def test_tool_reports_missing_extension() -> None:
    tool = WebUseTool()
    out = tool.use_my_chrome("list_tabs")
    assert out.startswith("Error using my Chrome:")
    assert "chrome://extensions" in out


def test_tool_list_tabs_formats_output() -> None:
    def respond(cmd: dict[str, Any]) -> Any:
        assert cmd["cmd"] == "list_tabs"
        return [
            {
                "id": 1, "title": "Inbox (3)",
                "url": "https://mail.google.com/mail/u/0/", "active": True,
            },
            {"id": 2, "title": "Docs", "url": "https://docs.hunters.ai", "active": False},
        ]

    peer = ExtensionPeer(ChromeBridge.instance().port, ChromeBridge.instance().token, respond)
    try:
        out = WebUseTool().use_my_chrome("list_tabs")
        assert "id=1 [active] Inbox (3) — https://mail.google.com/mail/u/0/" in out
        assert "id=2 Docs — https://docs.hunters.ai" in out
    finally:
        peer.close()


def test_tool_error_becomes_readable_string() -> None:
    def respond(cmd: dict[str, Any]) -> Any:
        raise ChromeBridgeError("No tab with id: 5")

    peer = ExtensionPeer(ChromeBridge.instance().port, ChromeBridge.instance().token, respond)
    try:
        out = WebUseTool().use_my_chrome("navigate", tab_id=5, url="https://example.com")
        assert out == "Error using my Chrome: No tab with id: 5"
    finally:
        peer.close()


def test_tool_open_tab_confirmation() -> None:
    def respond(cmd: dict[str, Any]) -> Any:
        assert cmd["cmd"] == "open_tab" and cmd["args"] == {"url": "https://example.com"}
        return {"id": 9, "title": "Example", "url": "https://example.com", "active": True}

    peer = ExtensionPeer(ChromeBridge.instance().port, ChromeBridge.instance().token, respond)
    try:
        out = WebUseTool().use_my_chrome("open_tab", url="https://example.com")
        assert out == "Done: tab id=9 — Example — https://example.com"
    finally:
        peer.close()


def test_tool_evaluate_formats_json() -> None:
    def respond(cmd: dict[str, Any]) -> Any:
        assert cmd["args"]["script"] == "document.title"
        return {"unread": 3}

    peer = ExtensionPeer(ChromeBridge.instance().port, ChromeBridge.instance().token, respond)
    try:
        out = WebUseTool().use_my_chrome("evaluate", tab_id=1, script="document.title")
        assert out == '{\n "unread": 3\n}'
    finally:
        peer.close()


def test_tool_snapshot_passes_text_through() -> None:
    def respond(cmd: dict[str, Any]) -> Any:
        assert cmd["cmd"] == "snapshot" and cmd["args"] == {"tabId": 7}
        return (
            "Hunters - SOC Platform — https://app.hunters.ai/ — 2 interactive elements\n"
            '[1] <button> "Reve.Art"\n[2] <a role=link> "Detectors"'
        )

    peer = ExtensionPeer(ChromeBridge.instance().port, ChromeBridge.instance().token, respond)
    try:
        out = WebUseTool().use_my_chrome("snapshot", tab_id=7)
        assert '[1] <button> "Reve.Art"' in out
    finally:
        peer.close()


def test_tool_click_sends_uid() -> None:
    def respond(cmd: dict[str, Any]) -> Any:
        assert cmd["cmd"] == "click" and cmd["args"] == {"tabId": 7, "uid": 12}
        return 'clicked [12] <button> "Save"'

    peer = ExtensionPeer(ChromeBridge.instance().port, ChromeBridge.instance().token, respond)
    try:
        out = WebUseTool().use_my_chrome("click", tab_id=7, uid=12)
        assert out == 'clicked [12] <button> "Save"'
    finally:
        peer.close()


def test_tool_type_text_sends_args() -> None:
    """The text reaches the extension as given; an empty one clears the field (A15-8)."""
    def respond(cmd: dict[str, Any]) -> Any:
        assert cmd["cmd"] == "type_text"
        assert cmd["args"] in (
            {"tabId": 7, "uid": 4, "text": "hello detectors"},
            {"tabId": 7, "uid": 4, "text": ""},
        )
        return f"typed {len(cmd['args']['text'])} chars into [4] <input>"

    peer = ExtensionPeer(ChromeBridge.instance().port, ChromeBridge.instance().token, respond)
    try:
        out = WebUseTool().use_my_chrome("type_text", tab_id=7, uid=4, text="hello detectors")
        assert out == "typed 15 chars into [4] <input>"
        out = WebUseTool().use_my_chrome("type_text", tab_id=7, uid=4, text="")
        assert out == "typed 0 chars into [4] <input>"
    finally:
        peer.close()


def test_tool_screenshot_saves_png_in_the_scratch_dir(tmp_path: Path) -> None:
    def respond(cmd: dict[str, Any]) -> Any:
        if cmd["cmd"] == "screenshot":
            return f"data:image/png;base64,{_TINY_PNG_B64}"
        if cmd["cmd"] == "close_tab":
            return {"closed": cmd["args"]["tabId"]}
        raise ChromeBridgeError(f"unexpected command {cmd['cmd']}")

    peer = ExtensionPeer(ChromeBridge.instance().port, ChromeBridge.instance().token, respond)
    try:
        # The task's scratch dir (a sub-agent's is its private folder), not
        # its work dir and not the process CWD (the daemon's).
        work_dir = tmp_path / "task"
        work_dir.mkdir()
        scratch = Path(tempfile.mkdtemp(dir=kiss_tmp_dir()))
        tool = WebUseTool(work_dir=str(work_dir), scratch_dir=str(scratch))
        out = tool.use_my_chrome("screenshot", tab_id=1)
        assert out.startswith("Screenshot saved to ")
        shots = list(scratch.glob("chrome-shot-*.png"))
        assert len(shots) == 1
        assert shots[0].as_posix() in out  # with forward slashes, for a shell command
        assert base64.b64encode(shots[0].read_bytes()).decode() == _TINY_PNG_B64
        assert tool.use_my_chrome("close_tab", tab_id=1) == "Tab closed."
        # A tool built without a scratch dir saves it in the agents' temp directory itself.
        out = WebUseTool(work_dir=str(work_dir)).use_my_chrome("screenshot", tab_id=1)
        shot = Path(out.removeprefix("Screenshot saved to ").partition(" (")[0])
        assert shot.parent == kiss_tmp_dir() and shot.name.startswith("chrome-shot-")
        assert base64.b64encode(shot.read_bytes()).decode() == _TINY_PNG_B64
        # Neither left anything in the work tree.
        assert list(work_dir.iterdir()) == [] and len(list(scratch.iterdir())) == 1
        # A malformed payload is an error string, not a crash.
        assert "unexpected screenshot payload" in my_chrome.save_shot(
            "not-a-data-url", str(scratch)
        )
    finally:
        peer.close()


# -- my_chrome.format_result branches ---------------------------------------


def test_format_empty_and_truncated_tab_list() -> None:
    assert format_result("list_tabs", []) == "The user's Chrome reports no open tabs."
    many = [
        {"id": i, "title": f"t{i}", "url": f"https://x/{i}", "active": False}
        for i in range(55)
    ]
    out = format_result("list_tabs", many)
    assert "id=49" in out and "id=50" not in out
    assert "and 5 more tabs" in out


def test_format_scalars() -> None:
    assert format_result("evaluate", None) == "undefined"
    assert format_result("evaluate", "plain") == "plain"
    assert format_result("evaluate", [1, 2]) == "[\n 1,\n 2\n]"
