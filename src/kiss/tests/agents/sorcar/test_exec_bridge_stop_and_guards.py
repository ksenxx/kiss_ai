# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regressions for the exec bridge's Stop and shell guards.

* A task Stop during ``ExecBridge.Bash`` returns within
  :data:`kiss.agents.sorcar.docker_manager._KILL_WAIT_S` even when the
  bridge's ``/kill`` handler (which sweeps the remote sandbox before it
  replies) is slow: the kill is posted from a helper thread instead of
  blocking the task thread for its 120 s socket timeout.
* ``ExecBridge.run_commands_parallel`` applies the same shell guards as
  ``ExecBridge.Bash`` (the destructive-command refusal and the install
  timeout lift), so a command ``Bash`` refuses never reaches the bridge
  through the fan-out.
* ``ExecBridge.Bash`` defaults ``max_output_chars`` to the Docker
  manager's :data:`MAX_OUTPUT_CHARS`, not a private literal.
* ``bridge_exec`` has an overall deadline (the command's plus
  :data:`kiss.agents.sorcar.exec_bridge._REPLY_MARGIN_S`): a bridge that
  trickles a reply body that never completes defeats urllib's idle
  timeout, so the wait itself must end, kill the command and report the
  timeout (the test waits that margin out: about a minute).
* A transport failure after ``/exec`` was accepted (the reply connection
  dropped) kills the command on the environment before the error
  propagates: the command must not go on after its tool call failed.
* The request thread of a reply that trickles past the deadline ends by
  itself (its read obeys the same deadline), so a bridge that never
  completes a body does not keep a reader thread and its socket alive
  after the call returned (audit 2026-11-07, A08 astra-8 / L4 F3).
  Its read deadline is a hair after the wait's, and the wait polls
  in 0.2 s slices: when the read gives up first, its failure is still
  the timeout (one kill, ``(None, "")``), not an "unreachable" error.
  The cancel event of the test holds the wait at its poll until just
  before the request's deadline, so the slice that follows is the one
  in which the read gives up: that order is the one tested.
* The request its own timer ended is the timeout whatever the clock of
  the call's wait says.  The call asked that clock alone whether a
  failed request had failed at the deadline, and Windows ends a timed
  wait, the timer's, before ``time.monotonic()`` gets there (0.8 ms
  early measured): the timer's "did not complete within the deadline"
  was then raised as an unreachable bridge (full suite 2026-12-15,
  Windows).  The test runs the timer's function itself, far ahead of
  that clock, so that the order does not hang on a clock tick.
* A Stop wins over a reply that completes as it lands, and a Stop set
  before the call never posts the command (A08 astra-9 / fable-4).
* A reply whose ``exit_code`` is no integer is an invalid reply that
  kills the command before the error propagates, and a ``/ping`` body
  that is no JSON object, or never completes, means the bridge is not
  alive (A08 astra-12 / fable-8, astra-7 / fable-3).
* ``run_commands_parallel`` reports a command the bridge could not run
  as ``exit -1`` with an ``Error:`` output, as the Docker tool does
  (A08 claude-6).
* The request's deadline bounds the whole request, not only the body's
  pieces: the status line and headers (read inside ``urlopen``) and a
  chunked body's size lines (read inside ``read1``) are as many socket
  reads as the peer makes of them, each within the idle timeout, so a
  peer trickling one byte at a time held the request, its thread and
  its socket for good (audit 2026-11-08, S4 F2).  The socket is shut
  down at the deadline instead, wherever the request is.
* A bridge URL that names no endpoint (a port that is no number or out
  of range, an unclosed IPv6 bracket) and a reply nested too deep for
  the JSON decoder are an unreachable bridge like any other: the URL
  was parsed outside the request's error handling and ``RecursionError``
  was not among the reply errors, so ``bridge_alive`` raised a raw
  ``ValueError``/``RecursionError`` and ``bridge_exec``, whose request
  thread died of it, an ``IndexError`` (audit 2026-11-11, S9 F1).
* A bridge URL with an IPv6 host and no port (``http://[::1]``) dials
  that host on HTTP's default port: ``http.client`` was handed the
  bracket-less host with no port and split it again at its last colon,
  host ``:`` on port 1 (audit 2026-11-11, S9 re-fix).
* A Stop raised at the back edge of ``bridge_exec``'s wait loop kills
  the command like one raised anywhere else in the wait.  On CPython
  3.13 the back edge of its ``while worker.is_alive():`` loop was
  outside the exception table of the ``try`` around it, so the handler
  that posts the kill was skipped there.  The interpreter raises a
  pending Stop at that instruction only when the thread switch happens
  to fall on it, so the test raises there from an opcode trace event
  instead (audit 2026-11-11, S9 re-fix).
* Out of threads, a bridge call fails as an unreachable bridge does.
  The deadline timer's ``RuntimeError`` escaped ``_request``, so
  ``bridge_alive`` raised it and ``bridge_exec``, whose request thread
  died of it, an ``IndexError``; the kill it then could not post raised
  in its place, as did a request thread that could not start (audit
  2026-11-12, B4).
* A Stop raised where the start of a helper thread (a request's
  deadline timer, the thread ``bridge_exec`` makes its request on, the
  one that posts its kill) has taken the lock of the thread's
  ``_started`` event strands no thread: each start is a step the Stop
  waits for (audit 2026-11-21, L3 O1).
* A call given up before its reply (a Stop, an exception thrown into the
  wait) ends the request it made, sent or not; the start of a bridge
  obeys the task's Stop and trusts only a ``pwd`` that succeeded; and a
  reply that is not the wire protocol's (no exit code, a boolean one, an
  output that is no string, an HTTP error) is an error that kills the
  command (audit 2026-12-13, S4-4 to S4-6).
* The request of a call given up ends with it also where it has no
  socket yet, waiting for its host's name or for a connect nobody
  answers, and also when the Stop is raised as the call's cleanup ends
  the request: raised where that had taken the lock of the request's
  expiry, it left the socket open and the lock held, on which the
  request's own timer then waited for good (review of S4-4).
  Two branches of it have no test.  The wait for a name finding its
  lookup done after a slice of the wait timed out takes a resolver whose
  own failure is a ``TimeoutError``, or one that answers in the instant
  between two looks at it: no real resolver does either on demand.  And
  a failed connect is raised with the system's message through
  ``ctypes.WinError`` on Windows alone.
"""

from __future__ import annotations

import dis
import inspect
import json
import queue
import re
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager, suppress
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import FrameType
from typing import Any, cast

import pytest

from kiss.agents.sorcar.docker_manager import _KILL_WAIT_S, MAX_OUTPUT_CHARS, STOPPED_MESSAGE
from kiss.agents.sorcar.exec_bridge import (
    _REPLY_MARGIN_S,
    ExecBridge,
    _dial,
    _Expiry,
    _kill_bounded,
    _request,
    bridge_alive,
    bridge_exec,
)
from kiss.agents.sorcar.shell_guards import DESTRUCTIVE_VERDICT
from kiss.core.kiss_error import KISSError
from kiss.core.stop_signal import get_thread_stop_event, set_thread_stop_event
from kiss.core.tool_interrupt import inject_async_exception
from kiss.tests.conftest import nproc_limit_lowered_to_one, thread_start_can_be_starved
from kiss.tests.lock_injection import stop_as_it_takes_its_lock, stranded_threads
from kiss.tests.server.pause import Pause, Pauses

#: A JSON reply nested deeper than the decoder recurses.
_DEEP_JSON = b"[" * 100_000 + b"]" * 100_000
#: How early a timed wait may end by the monotonic clock (one Windows timer tick; 0.8 ms
#: measured): the lower bound of a deadline allows it.
_TIMER_TICK_S = 0.016


class _Bridge(ThreadingHTTPServer):
    """A loopback bridge that records ``/exec`` commands and can stall ``/kill``.

    *exec_fault* makes ``/exec`` misbehave: ``"trickle"`` sends a reply
    body that never completes (a byte every 50 ms until the bridge is
    torn down, whatever ``/kill`` says), ``"drop"`` closes the
    connection without a reply, ``"bad-code"`` answers with an
    ``exit_code`` that is no integer, ``"deep"`` with :data:`_DEEP_JSON`.
    *ping_fault* makes ``/ping`` misbehave the same way: ``"trickle"``,
    ``"header-trickle"`` (the status line, then a header that never
    completes), ``"chunk-trickle"`` (complete headers, then a chunk size
    line that never completes), ``"list"`` (a JSON list) or ``"deep"``
    (:data:`_DEEP_JSON`).  *peer_gone* is set by a trickling handler
    whose client ended the connection.  *stop_on_exec* is set by the
    ``/exec`` handler once it has recorded the command, before it
    delays, trickles or replies: the task's Stop of a command the bridge
    accepted, whenever that is; *stop_on_ping* by the ``/ping`` handler,
    just before it replies.  *exec_reply* is what ``/exec`` answers
    instead of its ``RAN``, with the HTTP status *exec_status*.

    Its handlers are joined when it closes: a delay or a trickle ends at
    teardown, a request that does not arrive is dropped after
    :attr:`_Handler.timeout`, and a reply to a client that has gone is
    not reported.
    """

    daemon_threads = False

    def __init__(
        self,
        exec_delay: float,
        kill_delay: float,
        exec_fault: str = "",
        ping_fault: str = "",
        stop_on_exec: threading.Event | None = None,
        stop_on_ping: threading.Event | None = None,
        exec_reply: dict[str, Any] | None = None,
        exec_status: int = 200,
    ) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.exec_delay = exec_delay
        self.kill_delay = kill_delay
        self.exec_fault = exec_fault
        self.ping_fault = ping_fault
        self.stop_on_exec = stop_on_exec
        self.stop_on_ping = stop_on_ping
        self.exec_reply = exec_reply
        self.exec_status = exec_status
        self.commands: list[str] = []
        self.tokens: list[str] = []
        self.kills: list[str] = []
        #: ``time.monotonic()`` at which the ``/exec`` request arrived (0 until it does).
        self.exec_at = 0.0
        self.torn_down = threading.Event()
        self.peer_gone = threading.Event()

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Report a handler's error, except a write to a client that has gone."""
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


class _Handler(BaseHTTPRequestHandler):
    #: Seconds a read of the request waits: a client that sends nothing holds no join.
    timeout = 10

    @property
    def bridge(self) -> _Bridge:
        """The owning ``_Bridge`` server."""
        return cast(_Bridge, self.server)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Silence request logging."""

    def _reply(self, obj: dict[str, Any], status: int = 200) -> None:
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.bridge.ping_fault == "trickle":
            self._trickle()
        elif self.bridge.ping_fault == "header-trickle":
            self._trickle(b"HTTP/1.1 200 OK\r\nX-Probe: ")
        elif self.bridge.ping_fault == "chunk-trickle":
            self._trickle(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1;pad=")
        elif self.bridge.ping_fault in ("list", "deep"):
            data = b"[]" if self.bridge.ping_fault == "list" else _DEEP_JSON
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            if self.bridge.stop_on_ping is not None:
                self.bridge.stop_on_ping.set()
            self._reply({"ok": True})

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/exec":
            self.bridge.commands.append(body["command"])
            self.bridge.tokens.append(body["token"])
            self.bridge.exec_at = time.monotonic()
            if self.bridge.stop_on_exec is not None:
                self.bridge.stop_on_exec.set()
            if self.bridge.exec_fault == "drop":
                return  # HTTP/1.0: the connection closes without a reply
            if self.bridge.exec_fault == "trickle":
                self._trickle()
                return
            if self.bridge.torn_down.wait(self.bridge.exec_delay):
                return  # torn down: the client is gone
            if self.bridge.exec_fault == "bad-code":
                self._reply({"exit_code": "bad", "output": "accepted"})
                return
            if self.bridge.exec_fault == "deep":
                self.send_response(200)
                self.send_header("Content-Length", str(len(_DEEP_JSON)))
                self.end_headers()
                self.wfile.write(_DEEP_JSON)
                return
            self._reply(
                self.bridge.exec_reply or {"exit_code": 0, "output": "RAN"},
                self.bridge.exec_status)
        else:
            self.bridge.kills.append(body["token"])
            if not self.bridge.torn_down.wait(self.bridge.kill_delay):
                self._reply({"ok": True})

    def _trickle(self, prefix: bytes = b"") -> None:
        """Send a reply that never completes: a byte every 50 ms until teardown.

        The bytes follow *prefix* (raw, unfinished HTTP) when given, else
        a complete status line and headers: the bytes are then a body.
        A write that fails, the first one included, means the client has
        gone (:attr:`_Bridge.peer_gone`).
        """
        try:
            if prefix:
                self.wfile.write(prefix)
            else:
                self.send_response(200)
                self.end_headers()
            while not self.bridge.torn_down.wait(0.05):
                self.wfile.write(b" ")
                self.wfile.flush()
        except OSError:
            self.bridge.peer_gone.set()  # the client closed its side


@contextmanager
def _bridge(
    exec_delay: float = 0.0,
    kill_delay: float = 0.0,
    exec_fault: str = "",
    ping_fault: str = "",
    stop_on_exec: threading.Event | None = None,
    stop_on_ping: threading.Event | None = None,
    exec_reply: dict[str, Any] | None = None,
    exec_status: int = 200,
) -> Iterator[tuple[_Bridge, ExecBridge]]:
    server = _Bridge(
        exec_delay, kill_delay, exec_fault, ping_fault, stop_on_exec, stop_on_ping,
        exec_reply, exec_status)
    thread = threading.Thread(target=server.serve_forever, name="test-bridge", daemon=True)
    thread.start()
    try:
        yield server, ExecBridge(f"exec:http://127.0.0.1:{server.server_port}")
    finally:
        server.torn_down.set()
        server.shutdown()
        server.server_close()
        thread.join(5)


def test_stop_returns_within_kill_wait_even_when_the_kill_handler_is_slow() -> None:
    stop = threading.Event()
    with _bridge(exec_delay=30, kill_delay=6, stop_on_exec=stop) as (server, bridge):
        bridge.stop_event = stop
        out = bridge.Bash("sleep 30", "stopped command", timeout_seconds=30)
        elapsed = time.monotonic() - server.exec_at  # since the Stop
        assert out.startswith(STOPPED_MESSAGE), out
        assert elapsed < _KILL_WAIT_S + 1.0, f"Stop took {elapsed:.1f}s"
        # The kill was still posted (the server receives it while sleeping).
        deadline = time.monotonic() + 2
        while not server.kills and time.monotonic() < deadline:
            time.sleep(0.05)
        assert len(server.kills) == 1


def test_run_commands_parallel_applies_the_bash_shell_guards() -> None:
    with _bridge() as (server, bridge):
        refusal = bridge.Bash("rm -rf /", "refused")
        assert refusal == DESTRUCTIVE_VERDICT, refusal
        report = bridge.run_commands_parallel(json.dumps(["rm -rf /", "echo ok"]))
        assert server.commands == ["echo ok"], server.commands
    assert report.startswith("2 commands: 1 succeeded, 1 failed, 0 timed out.")
    assert DESTRUCTIVE_VERDICT in report


def test_run_commands_parallel_rejects_bad_arguments_like_the_other_tools() -> None:
    with _bridge() as (server, bridge):
        assert bridge.run_commands_parallel("not json").startswith("Error:")
        assert bridge.run_commands_parallel('["echo hi"]', max_workers=-1) == (
            "Error: max_workers must be 0 or a positive integer, got -1."
        )
        assert server.commands == []


def test_bash_default_output_cap_is_the_shared_constant() -> None:
    default = inspect.signature(ExecBridge.Bash).parameters["max_output_chars"].default
    assert default == MAX_OUTPUT_CHARS


def _exec_through(
    url: str, results: list[tuple[int | None, str]], cancel: threading.Event | None = None,
    timeout: float = 0.01,
) -> None:
    """Run ``bridge_exec`` and record its result; by default its deadline passes at once."""
    results.append(bridge_exec(url, "sleep 30", timeout, cancel))


class _PollAfterRequest(threading.Event):
    """A cancel event whose poll, once ``/exec`` was posted, waits until just before its deadline.

    ``bridge_exec`` polls the event at the top of every wait slice
    (:func:`kiss.agents.sorcar.useful_tools._stop_requested`), checks
    its own deadline, then joins the request thread for 0.2 s.  Held
    here until 0.1 s before the request's deadline (its arrival plus
    the command's timeout and :data:`_REPLY_MARGIN_S`), the poll's
    slice is the one in which the request thread's read gives up: the
    wait ends through the thread's death, past the deadline, with the
    read's error as the outcome, which must still be the timeout.
    """

    def __init__(self, server: _Bridge, timeout: float) -> None:
        super().__init__()
        self.server = server
        self.timeout = timeout

    def is_set(self) -> bool:
        """Whether the event fired, answered just before the posted request's deadline."""
        if self.server.exec_at:
            deadline = self.server.exec_at + self.timeout + _REPLY_MARGIN_S
            self.wait(max(0.0, deadline - 0.1 - time.monotonic()))
        return super().is_set()


def _thread_alive(name: str) -> bool:
    """Whether a thread named *name* is alive."""
    return any(t.name == name for t in threading.enumerate())


def _ping_through(url: str, verdicts: list[bool]) -> None:
    """Run ``bridge_alive`` and record its verdict."""
    verdicts.append(bridge_alive(url))


def _request_through(url: str, errors: list[KISSError]) -> None:
    """Request ``/ping`` with a 0.5 s deadline and record the error it raises."""
    try:
        _request(url, "/ping", None, 0.5)
    except KISSError as error:
        errors.append(error)


@pytest.mark.parametrize("fault", ["header-trickle", "chunk-trickle"])
def test_a_header_or_chunk_size_that_never_completes_ends_at_the_deadline(fault: str) -> None:
    with _bridge(ping_fault=fault) as (server, bridge):
        errors: list[KISSError] = []
        requester = threading.Thread(
            target=_request_through, args=(bridge.url, errors), daemon=True,
        )
        started = time.monotonic()
        requester.start()
        requester.join(0.5 + 2.0)
        elapsed = time.monotonic() - started
        assert not requester.is_alive(), f"the request still blocked after {elapsed:.1f}s"
        assert elapsed >= 0.5 - _TIMER_TICK_S, f"gave up before the deadline: {elapsed:.2f}s"
        assert len(errors) == 1 and "did not complete within the deadline" in str(errors[0]), errors
        # The request's socket went with it: the bridge's next write fails.
        assert server.peer_gone.wait(2), "the request's socket outlived the deadline"


def test_a_reply_that_never_completes_ends_at_the_overall_deadline() -> None:
    with _bridge(exec_fault="trickle") as (server, bridge):
        results: list[tuple[int | None, str]] = []
        runner = threading.Thread(
            target=_exec_through, args=(bridge.url, results, _PollAfterRequest(server, 0.01)),
            daemon=True,
        )
        started = time.monotonic()
        runner.start()
        runner.join(0.01 + _REPLY_MARGIN_S + _KILL_WAIT_S + 2.0)
        elapsed = time.monotonic() - started
        assert not runner.is_alive(), f"bridge_exec still blocked after {elapsed:.1f}s"
        assert elapsed >= 0.01 + _REPLY_MARGIN_S - _TIMER_TICK_S, (
            f"gave up before the margin: {elapsed:.1f}s")
        assert results == [(None, "")], results
        assert server.kills == server.tokens == [server.tokens[0]]
        # The bridge keeps trickling (it ignores the kill): the request
        # thread still ends, with its socket, at its own deadline.
        worker = f"exec-bridge-{server.tokens[0][:8]}"
        deadline = time.monotonic() + 2.0
        while _thread_alive(worker) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _thread_alive(worker), "the request thread outlived the call"


def test_a_request_its_timer_ended_is_the_timeout_before_the_waits_clock_is_there() -> None:
    arrived = threading.Event()
    with _bridge(exec_fault="trickle", stop_on_exec=arrived) as (server, bridge):
        results: list[tuple[int | None, str]] = []
        runner = threading.Thread(
            target=_exec_through, args=(bridge.url, results, None, 900), daemon=True)
        runner.start()
        assert arrived.wait(10), "the bridge never got the request"
        (timer,) = (
            thread for thread in threading.enumerate()
            if isinstance(thread, threading.Timer) and thread.interval == 900 + _REPLY_MARGIN_S)
        timer.function()  # the request's deadline, 16 minutes ahead of the wait's clock
        runner.join(_KILL_WAIT_S + 2.0)
        assert results == [(None, "")], results
        assert server.kills == server.tokens == [server.tokens[0]]
        assert _request_ended(server.tokens[0], 900), "the request outlived the call"


def test_a_ping_that_never_completes_or_is_no_object_means_not_alive() -> None:
    with _bridge(ping_fault="list") as (_, bridge):
        assert bridge_alive(bridge.url) is False
    with _bridge(ping_fault="trickle") as (_, bridge):
        verdicts: list[bool] = []
        pinger = threading.Thread(target=_ping_through, args=(bridge.url, verdicts), daemon=True)
        started = time.monotonic()
        pinger.start()
        pinger.join(10 + 5.0)
        elapsed = time.monotonic() - started
        assert not pinger.is_alive(), f"bridge_alive still blocked after {elapsed:.1f}s"
        assert verdicts == [False], verdicts


def test_a_stop_set_before_the_call_never_posts_the_command() -> None:
    with _bridge() as (server, bridge):
        cancel = threading.Event()
        cancel.set()
        assert bridge_exec(bridge.url, "echo hi", 30, cancel) == (-1, STOPPED_MESSAGE)
        assert server.commands == [] and server.kills == []


def test_a_stop_landing_as_the_reply_completes_still_wins() -> None:
    cancel = threading.Event()
    with _bridge(stop_on_exec=cancel) as (server, bridge):
        assert bridge_exec(bridge.url, "echo hi", 30, cancel) == (-1, STOPPED_MESSAGE)
        assert server.commands == ["echo hi"]
        assert server.kills == server.tokens == [server.tokens[0]]


def test_an_exit_code_that_is_no_integer_is_an_invalid_reply_that_kills_the_command() -> None:
    with _bridge(exec_fault="bad-code") as (server, bridge):
        with pytest.raises(KISSError, match="invalid reply"):
            bridge_exec(bridge.url, "echo hi", 30)
        assert server.kills == server.tokens == [server.tokens[0]]


@pytest.mark.parametrize(
    ("reply", "status", "result"),
    [
        ({"output": "x"}, 200, None),  # no exit code: not the ``null`` of a timeout
        ({"exit_code": False, "output": "x"}, 200, None),  # a boolean is no exit status
        ({"exit_code": 0, "output": {}}, 200, None),  # an output that is no text
        ({"exit_code": 0, "output": "looks valid"}, 502, None),  # an HTTP error's body
        ({"exit_code": None, "output": "partial"}, 200, (None, "partial")),  # a timeout
    ],
)
def test_an_exec_reply_is_the_wire_protocols_or_an_error_that_kills_the_command(
    reply: dict[str, Any], status: int, result: tuple[int | None, str] | None,
) -> None:
    """Audit 2026-12-13 S4-6: a reply without an exit code read as a timeout, ``false`` as
    success, any output was made a string and an HTTP error's body was taken for a reply;
    none was followed by the kill an invalid reply gets."""
    with _bridge(exec_reply=reply, exec_status=status) as (server, bridge):
        if result is None:
            with pytest.raises(KISSError):
                bridge_exec(bridge.url, "echo hi", 30)
            assert server.kills == server.tokens == [server.tokens[0]]
        else:
            assert bridge_exec(bridge.url, "echo hi", 30) == result
            assert server.kills == []


def _request_ended(token: str, timeout: float) -> bool:
    """Whether the ``/exec`` request of *token*, for a command of *timeout* seconds, ends in 2 s.

    Its thread and its deadline timer, that is.
    """
    interval = timeout + _REPLY_MARGIN_S
    deadline = time.monotonic() + 2.0
    while any(
        thread.name == f"exec-bridge-{token[:8]}"
        or (isinstance(thread, threading.Timer) and thread.interval == interval)
        for thread in threading.enumerate()
    ):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


def test_a_stopped_call_ends_its_request_with_it() -> None:
    """Audit 2026-12-13 S4-4: a call given up before the reply leaves no request behind.

    A Stop posted the kill and returned, but nothing ended the request
    the call had made: its thread, its socket and its deadline timer
    stayed until the bridge completed a reply nobody read, at most the
    command's timeout and a minute (here the bridge never completes it).
    """
    cancel = threading.Event()
    with _bridge(exec_fault="trickle", stop_on_exec=cancel) as (server, bridge):
        assert bridge_exec(bridge.url, "sleep 30", 1800, cancel) == (-1, STOPPED_MESSAGE)
        assert server.kills == server.tokens == [server.tokens[0]]
        assert _request_ended(server.tokens[0], 1800), "the request outlived the stopped call"
        assert server.peer_gone.wait(2), "the request's socket outlived the stopped call"


def test_a_stop_raised_as_the_cleanup_ends_the_request_leaves_it_ended() -> None:
    """Review of S4-4: the call's cleanup ends the request on the task's thread, which a Stop
    can be injected into.  Raised where ``expired.set()`` had taken the event's lock, it
    skipped the socket's shutdown and left that lock held: the request went on, and its
    timer, which ends it through the same lock, never would.  The cleanup is a step the
    Stop waits for."""
    cancel = threading.Event()
    with _bridge(exec_fault="trickle", stop_on_exec=cancel) as (server, bridge):
        hook = stop_as_it_takes_its_lock(threading.Event.set, _Expiry.shut_down, bridge_exec)
        stopped: list[bool] = []
        caller = threading.Thread(
            target=_call_until_stopped, daemon=True,
            args=(partial(bridge_exec, bridge.url, "sleep 30", 1800, cancel), stopped, hook))
        caller.start()
        caller.join(_KILL_WAIT_S + 10.0)
        assert stopped == [True], "the Stop did not end the call"
        assert _request_ended(server.tokens[0], 1800), "the request outlived the stopped call"
        assert server.peer_gone.wait(2), "the request's socket outlived the stopped call"


def _exec_token(earlier: list[threading.Thread]) -> str:
    """Return the token, as its thread's name has it, of the ``/exec`` request begun since.

    Since the threads *earlier* were listed, that is.
    """
    [name] = [
        thread.name for thread in threading.enumerate()
        if thread not in earlier and re.fullmatch("exec-bridge-[0-9a-f]{8}", thread.name)
    ]
    return name.removeprefix("exec-bridge-")


def _stop_once_under_way(url: str, under_way: threading.Event) -> str:
    """Run ``bridge_exec`` on *url* and stop it once *under_way* is set; return its token.

    The call returns stopped and its request has ended, both while what holds the request
    (a resolver, a peer that answers no connect) still does.
    """
    cancel = threading.Event()
    results: list[tuple[int | None, str]] = []
    runner = threading.Thread(target=_exec_through, args=(url, results, cancel), daemon=True)
    earlier = threading.enumerate()
    runner.start()
    assert under_way.wait(5), "the request never got that far"
    token = _exec_token(earlier)
    cancel.set()
    runner.join(_KILL_WAIT_S + 3.0)
    assert results == [(-1, STOPPED_MESSAGE)], results
    assert _request_ended(token, 0.01), "the request outlived the stopped call"
    return token


def _set_at_entry(entered: threading.Event, frame_locals: dict[str, Any]) -> bool:
    """``Pause`` matcher that holds nothing: *entered* is set at the function's first call."""
    entered.set()
    return False


def test_a_call_stopped_while_its_host_is_looked_up_ends_its_request_with_it() -> None:
    """Review of S4-4: a request with no socket yet was only flagged as given up, and its
    wait for the name's lookup read no flag: its thread and its timer stayed for the whole
    deadline, or for as long as the resolver hung.  Left is the lookup, shared by every
    request for the name.  Review 2 of S4 (RR2): no kill is posted for the command that
    was never sent, since the bridge server keeps the token of such a kill for good."""
    with _bridge() as (server, _):
        with Pause(socket.getaddrinfo.__code__, _is_a_name_lookup) as resolver:
            token = _stop_once_under_way(f"http://localhost:{server.server_port}", resolver.paused)
            assert not _thread_alive(f"exec-bridge-kill-{token}")
        assert server.commands == [] and server.kills == []


def test_a_call_stopped_while_its_connect_is_unanswered_ends_its_request_with_it() -> None:
    """Review of S4-4: a blocking connect to a peer that answers nothing went on for the
    time the request had left (or until the kernel gave up) after the call was stopped."""
    with _silent_listeners(_LOOPBACKS[:1]) as port:
        dialling = threading.Event()
        with Pause(_dial.__code__, partial(_set_at_entry, dialling)):
            _stop_once_under_way(f"http://127.0.0.1:{port}", dialling)


def _any_call(frame_locals: dict[str, Any]) -> bool:
    """``Pause`` matcher: the first call of the function."""
    return True


def test_a_request_given_up_before_its_connect_is_never_sent() -> None:
    """Audit 2026-12-13 S4-4: the request thread held where it dials, the call is stopped.

    The request has no socket to shut down yet: once it has one it must
    send nothing, or the bridge starts a command for a call that is over.
    Review 2 of S4 (RR1): giving the request up and its thread's decision
    to send are one step, taken before any kill.  A dial let go while the
    stopped call still waited for its kill's reply sent the command; the
    dial is let go here as soon as the call has acted on the Stop (it has
    returned or, before the fix, its kill has reached the bridge).
    """
    with _bridge(kill_delay=1.0) as (server, bridge):
        cancel = threading.Event()
        results: list[tuple[int | None, str]] = []
        runner = threading.Thread(
            target=_exec_through, args=(bridge.url, results, cancel), daemon=True)
        earlier = threading.enumerate()
        with Pause(_dial.__code__, _any_call) as dial:
            runner.start()
            assert dial.paused.wait(5), "the request never dialled"
            token = _exec_token(earlier)
            cancel.set()
            acted = time.monotonic() + _KILL_WAIT_S + 3.0
            while runner.is_alive() and not server.kills and time.monotonic() < acted:
                time.sleep(0.01)
        runner.join(_KILL_WAIT_S + 3.0)
        assert results == [(-1, STOPPED_MESSAGE)], results
        assert _request_ended(token, 0.01), "the request outlived the stopped call"
        assert server.commands == [] and server.kills == []


def test_a_stop_during_the_start_asks_nothing_more_of_the_environment() -> None:
    """Audit 2026-12-13 S4-5: entering the bridge ignored the task's Stop and ``pwd``'s status.

    The bridge had no stop event until the agent built its tools, after
    the start, and the start passed none to its ``pwd``: a task stopped
    as the bridge answered the ping still ran the command, and waited a
    silent one out.  A ``pwd`` that failed named the working directory.
    """
    stop, previous = threading.Event(), get_thread_stop_event()
    set_thread_stop_event(stop)  # as the daemon binds a task's Stop to the task's thread
    try:
        with _bridge(stop_on_ping=stop) as (server, bridge):
            with pytest.raises(KeyboardInterrupt, match="Agent stop requested"), bridge:
                pass
            assert server.commands == []
    finally:
        set_thread_stop_event(previous)
    halt = threading.Event()
    with _bridge(exec_delay=30, stop_on_exec=halt) as (server, bridge):
        bridge.stop_event = halt
        with pytest.raises(KeyboardInterrupt, match="Agent stop requested"), bridge:
            pass
        assert time.monotonic() - server.exec_at < _KILL_WAIT_S + 1.0  # since the Stop
        assert server.commands == ["pwd"] and server.kills == server.tokens
    with _bridge(exec_reply={"exit_code": 1, "output": "/failed\n"}) as (_, bridge), bridge:
        assert bridge.workdir is None
    with _bridge(exec_reply={"exit_code": 0, "output": "/work\n"}) as (_, bridge), bridge:
        assert bridge.workdir == "/work"


def test_run_commands_parallel_reports_an_unreachable_bridge_as_not_run(
    refusing_port: int,
) -> None:
    report = ExecBridge(f"exec:http://127.0.0.1:{refusing_port}").run_commands_parallel(
        '["true"]', timeout_seconds=10)
    assert report.startswith("1 commands: 0 succeeded, 1 failed, 0 timed out."), report
    assert "[1/1] exit -1 in" in report and "Error: " in report, report


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1:notaport", "http://127.0.0.1:99999", "http://[::1", "http://:1"],
)
def test_a_bridge_url_that_names_no_endpoint_is_an_unreachable_bridge(url: str) -> None:
    assert bridge_alive(url) is False
    with pytest.raises(KISSError, match="unreachable"):
        bridge_exec(url, "true", 5)
    with pytest.raises(KISSError, match="is not answering"):
        ExecBridge(f"exec:{url}").__enter__()
    report = ExecBridge(f"exec:{url}").run_commands_parallel('["true"]')
    assert report.startswith("1 commands: 0 succeeded, 1 failed, 0 timed out."), report
    assert "[1/1] exit -1 in" in report and "Error: " in report, report


@pytest.mark.parametrize(("url", "port"), [("http://[::1]", 80), ("http://[::1]:0", 0)])
def test_an_ipv6_bridge_url_dials_its_host_on_the_default_port_unless_it_names_one(
    url: str, port: int,
) -> None:
    """The address is read where the request makes its socket (a test cannot listen on port 80)."""
    dialled: list[tuple[str, int]] = []

    def record(frame: FrameType, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is _dial.__code__:
            dialled.append(frame.f_locals["info"][4][:2])

    profiler = sys.getprofile()
    sys.setprofile(record)
    try:
        bridge_alive(url)
    finally:
        sys.setprofile(profiler)
    assert dialled == [("::1", port)]


def test_a_stop_raised_at_the_back_edge_of_the_wait_loop_kills_the_command() -> None:
    """The Stop is raised at a back edge of the wait once the bridge has the command: one
    raised before it was sent is the stopped-before-send case, tested on its own."""
    code = bridge_exec.__code__
    raised: list[int] = []
    arrived = threading.Event()

    def at_back_edge(frame: FrameType, event: str, arg: object) -> Any:
        if frame.f_code is not code:
            return None
        frame.f_trace_opcodes = True
        back_edge = code.co_code[frame.f_lasti] == dis.opmap["JUMP_BACKWARD"]
        if event == "opcode" and back_edge and arrived.is_set() and not raised:
            raised.append(frame.f_lineno)
            raise KeyboardInterrupt
        return at_back_edge

    # The wait goes round its loop for the 30 s of the reply's delay: the command arrives
    # within them, or the call ends without the Stop and the test fails.
    with _bridge(exec_delay=30.0, stop_on_exec=arrived) as (server, bridge):
        tracer = sys.gettrace()
        sys.settrace(at_back_edge)
        try:
            with pytest.raises(KeyboardInterrupt):
                bridge_exec(bridge.url, "sleep 30", 30)
        finally:
            sys.settrace(tracer)
        assert raised, "the wait never went round its loop"
        assert server.kills == server.tokens == [server.tokens[0]]
        # ...and ends the request it had made (audit 2026-12-13, S4-4).
        assert _request_ended(server.tokens[0], 30), "the request outlived the stopped call"


def _is_the_deadline_timer(frame_locals: dict[str, Any]) -> bool:
    """Whether the thread being built is a request's deadline timer."""
    return isinstance(frame_locals["self"], threading.Timer)


def _is_the_request_thread(frame_locals: dict[str, Any]) -> bool:
    """Whether the thread being built is the one ``bridge_exec`` makes its request on."""
    return str(frame_locals.get("name") or "").startswith("exec-bridge-")


def _starve(
    first: Callable[[dict[str, Any]], bool], starved: ExitStack, frame_locals: dict[str, Any],
) -> bool:
    """``Pause`` matcher at ``Thread.__init__``: from the thread *first* names on, none starts."""
    if first(frame_locals):
        starved.enter_context(nproc_limit_lowered_to_one())
    return False


@pytest.mark.skipif(not thread_start_can_be_starved(), reason="Thread.start cannot be starved")
@pytest.mark.parametrize("first", [_is_the_deadline_timer, _is_the_request_thread])
def test_a_bridge_call_out_of_threads_is_an_unreachable_bridge(
    first: Callable[[dict[str, Any]], bool],
) -> None:
    with _bridge() as (server, bridge):
        with ExitStack() as starved, Pause(
            threading.Thread.__init__.__code__, partial(_starve, first, starved),
        ):
            with pytest.raises(KISSError, match="unreachable: can't start new thread"):
                bridge_exec(bridge.url, "true", 5)
            assert bridge_alive(bridge.url) is False
        assert server.commands == []
        assert bridge_alive(bridge.url) is True


def test_a_reply_nested_too_deep_to_decode_is_an_unreachable_bridge() -> None:
    with _bridge(ping_fault="deep", exec_fault="deep") as (server, bridge):
        assert bridge_alive(bridge.url) is False
        with pytest.raises(KISSError, match="unreachable"):
            bridge_exec(bridge.url, "echo hi", 30)
        # The command was accepted: it is killed before the error propagates.
        assert server.kills == server.tokens == [server.tokens[0]]


def test_a_reply_dropped_after_exec_was_accepted_kills_the_command() -> None:
    with _bridge(exec_fault="drop") as (server, bridge):
        started = time.monotonic()
        with pytest.raises(KISSError, match="unreachable"):
            bridge_exec(bridge.url, "sleep 30", 30)
        assert time.monotonic() - started < _KILL_WAIT_S + 1.0
        assert server.commands == ["sleep 30"]
        assert server.kills == server.tokens == [server.tokens[0]]


def _is_a_name_lookup(frame_locals: dict[str, Any]) -> bool:
    """Whether the ``getaddrinfo`` being entered asks the resolver for ``localhost``."""
    return frame_locals["host"] == "localhost" and not frame_locals["flags"]


def test_a_name_lookup_that_hangs_ends_at_the_deadline_and_holds_one_thread() -> None:
    """Audit 2026-11-21 S5/F4: nothing bounds the resolver, so a request to a bridge named by
    a host name waited in ``getaddrinfo`` past its deadline (``bridge_alive`` past its ten
    seconds).  The lookup is a helper thread's: each request gives up at its own deadline, the
    requests for the name share the lookup in progress, and the bridge answers once it ends.

    Not landed here: a Ctrl-C (the main thread's own, which nothing holds back) that takes a
    request between the start of its lookup thread and the thread's entry in the table of
    lookups; ``_look_up`` then finds no entry of its own to remove, the one branch of it no
    test without a fault injector takes."""
    with _bridge() as (server, _):
        url = f"http://localhost:{server.server_port}"
        errors: list[KISSError] = []
        with Pause(socket.getaddrinfo.__code__, _is_a_name_lookup) as resolver:
            for _ in range(2):
                requester = threading.Thread(
                    target=_request_through, args=(url, errors), daemon=True)
                requester.start()
                requester.join(5)
                assert not requester.is_alive(), "the request still waits for the resolver"
            assert resolver.paused.is_set()
            assert len(errors) == 2 and all("unreachable" in str(error) for error in errors)
            assert sum(t.name == "exec-bridge-lookup" for t in threading.enumerate()) == 1
        ended = time.monotonic() + 5
        while _thread_alive("exec-bridge-lookup") and time.monotonic() < ended:
            time.sleep(0.01)
        assert not _thread_alive("exec-bridge-lookup")
        assert bridge_alive(url) is True


def _is_a_lookup_thread(frame_locals: dict[str, Any]) -> bool:
    """Whether the thread coming up (in ``Thread._bootstrap_inner``) is a name lookup's."""
    return bool(frame_locals["self"].name == "exec-bridge-lookup")


def _hold_a_name_lookup(
    held: list[threading.Thread], go: threading.Event, frame_locals: dict[str, Any],
) -> bool:
    """``Pause`` matcher at ``getaddrinfo``: every lookup of ``localhost`` waits there for *go*."""
    if _is_a_name_lookup(frame_locals):
        held.append(threading.current_thread())
        go.wait(60)
    return False


def _call_until_stopped(
    call: Callable[[], object], stopped: list[bool], profile: Any = None,
) -> None:
    """Make *call* (under the *profile* hook, if any); record whether a Stop ended it."""
    sys.setprofile(profile)
    try:
        call()
        stopped.append(False)
    except KeyboardInterrupt:
        stopped.append(True)
    finally:
        sys.setprofile(None)


def test_a_stop_as_the_lookup_thread_starts_leaves_the_lookup_to_the_next_request() -> None:
    """Audit 2026-11-21 S5/F4, review: the lookup thread was started before its lookup was
    entered in the table, and ``Thread.start`` waits for the thread to come up, where an
    injected Stop is raised.  A request stopped there left a resolver no later request found:
    every request for the name stopped that way, and the one after it, started one more
    thread.  The start and the entry are now one step, which a Stop waits for."""
    with _bridge() as (server, _):
        url = f"http://localhost:{server.server_port}"
        resolvers: list[threading.Thread] = []
        resolve = threading.Event()
        stopped: list[bool] = []
        errors: list[KISSError] = []
        bootstrap = threading.Thread._bootstrap_inner.__code__  # type: ignore[attr-defined]
        coming_up = Pause(bootstrap, _is_a_lookup_thread)
        hung = Pause(socket.getaddrinfo.__code__, partial(_hold_a_name_lookup, resolvers, resolve))
        stopped_one = threading.Thread(
            target=_call_until_stopped, args=(partial(bridge_alive, url), stopped), daemon=True)
        next_one = threading.Thread(target=_request_through, args=(url, errors), daemon=True)
        try:
            with Pauses(coming_up, hung):
                stopped_one.start()
                assert coming_up.paused.wait(5), "the request started no lookup thread"
                # The request is in ``Thread.start``, which the held thread has yet to answer.
                assert inject_async_exception(cast(int, stopped_one.ident), KeyboardInterrupt) == 1
                coming_up.release()
                stopped_one.join(5)
                assert stopped == [True], "the Stop did not end the request"
                held_by = time.monotonic() + 5
                while not resolvers and time.monotonic() < held_by:
                    time.sleep(0.01)
                next_one.start()
                next_one.join(5)
                assert not next_one.is_alive(), "the next request still waits for the resolver"
                assert len(errors) == 1 and "unreachable" in str(errors[0]), errors
                assert len(resolvers) == 1, "the next request started a lookup of its own"
        finally:
            resolve.set()
        ended = time.monotonic() + 5
        while _thread_alive("exec-bridge-lookup") and time.monotonic() < ended:
            time.sleep(0.01)
        assert not _thread_alive("exec-bridge-lookup")
        assert bridge_alive(url) is True


class _HeldAsItsWaitTakesTheLookup:
    """A profile hook for a requesting thread: hold it where its wait for the name's lookup
    (``Future.result``) has taken the lookup's condition, ahead of the ``with`` block that
    would release it (CPython gh-74174), until the test has injected the Stop."""

    def __init__(self) -> None:
        self.at_lock: queue.SimpleQueue[None] = queue.SimpleQueue()
        self.injected: queue.SimpleQueue[None] = queue.SimpleQueue()

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if (
            event == "return"
            and frame.f_code is threading.Condition.__enter__.__code__
            and cast(FrameType, frame.f_back).f_code is Future.result.__code__
        ):
            sys.setprofile(None)
            self.at_lock.put(None)
            self.injected.get(timeout=30)


def test_a_stop_as_a_request_begins_its_wait_for_the_lookup_leaves_the_lookup_usable() -> None:
    """The wait for the name's lookup takes the lookup's condition.  A Stop raised right after
    that left the condition held for good: the lookup's thread never published its answer, the
    lookup stayed in the table, and every later request for the name hung on it, whatever its
    deadline.  The wait is made in slices a Stop is held for."""
    with _bridge() as (server, _):
        url = f"http://localhost:{server.server_port}"
        hook = _HeldAsItsWaitTakesTheLookup()
        stopped: list[bool] = []
        requester = threading.Thread(
            target=_call_until_stopped,
            args=(partial(bridge_alive, url), stopped, hook), daemon=True)
        with Pause(socket.getaddrinfo.__code__, _is_a_name_lookup) as resolver:
            try:
                requester.start()
                hook.at_lock.get(timeout=5)
                assert inject_async_exception(cast(int, requester.ident), KeyboardInterrupt) == 1
            finally:
                hook.injected.put(None)  # a failure above still releases the held condition
                requester.join(5)
            assert not requester.is_alive(), "the request did not end"
            assert stopped == [True], "the Stop did not end the request"
            assert resolver.paused.is_set()
        ended = time.monotonic() + 5
        while _thread_alive("exec-bridge-lookup") and time.monotonic() < ended:
            time.sleep(0.01)
        assert not _thread_alive("exec-bridge-lookup"), "the lookup's thread never published"
        assert bridge_alive(url) is True


@pytest.mark.parametrize(
    "starter", [_request, bridge_exec, _kill_bounded],
    ids=["deadline-timer", "request-thread", "killer"],
)
def test_a_stop_as_a_helper_thread_starts_strands_no_thread(
    starter: Callable[..., object],
) -> None:
    """``Thread.start`` waits for the new thread to come up, on the event's condition: a Stop
    raised as it had taken that lock left it held (gh-74174), and the thread blocked on it for
    good before it ran anything.  *starter* is the function whose helper thread the Stop lands
    in the start of; the kill's is started for the task's Stop, set here as the bridge
    replies.  The command is killed whichever start the Stop lands in."""
    cancel = threading.Event()
    with _bridge(stop_on_exec=cancel) as (server, bridge):
        call = (
            partial(bridge_alive, bridge.url) if starter is _request
            else partial(bridge_exec, bridge.url, "true", 30, cancel)
        )
        hook = stop_as_it_takes_its_lock(threading.Event.wait, threading.Thread.start, starter)
        stopped: list[bool] = []
        before = threading.enumerate()
        caller = threading.Thread(
            target=_call_until_stopped, args=(call, stopped, hook), daemon=True)
        caller.start()
        caller.join(20)
        assert stopped == [True], "the Stop did not end the call"
        assert stranded_threads(before) == []
        assert set(server.kills) == set(server.tokens)


_LOOPBACKS = ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1"))


@contextmanager
def _silent_listeners(
    loopbacks: tuple[tuple[socket.AddressFamily, str], ...] = _LOOPBACKS,
) -> Iterator[int]:
    """Listen on one port of each of *loopbacks* with full backlogs; yield the port.

    A connect to any of them gets no answer.  The test is skipped where
    ``localhost`` does not name them all (or its lookup takes over 5 s:
    the lookup is the request's to bound, not this helper's), where a
    family is not supported, or where the kernel answers a connect to a
    full backlog.
    """
    with ExitStack() as opened:
        port = 0
        for family, address in loopbacks:
            try:
                listener = opened.enter_context(socket.socket(family))
                listener.bind((address, port))
                listener.listen(0)
                port = listener.getsockname()[1]
                opened.enter_context(socket.create_connection((address, port), 5))  # fills it
            except OSError:
                pytest.skip(f"cannot listen on {address}")
            try:
                socket.create_connection((address, port), 0.3).close()
            except TimeoutError:
                continue
            except OSError:
                pass
            pytest.skip("a connect to a full backlog is answered here")
        named: list[str] = []
        lookup = threading.Thread(target=_look_up_localhost, args=(port, named), daemon=True)
        lookup.start()
        lookup.join(5)
        if not {address for _, address in loopbacks} <= set(named):
            pytest.skip("localhost does not name every loopback address listened on")
        yield port


def _look_up_localhost(port: int, named: list[str]) -> None:
    """Add to *named* the addresses ``localhost`` names (none when the lookup fails)."""
    with suppress(OSError):
        named.extend(str(info[4][0]) for info in socket.getaddrinfo(
            "localhost", port, type=socket.SOCK_STREAM))


def test_the_addresses_of_a_name_share_the_requests_deadline() -> None:
    """Audit 2026-11-21 S5/F4: each address of a name got the whole timeout in turn, so a
    bridge named ``localhost`` that answered on neither loopback address held a request for
    twice its deadline."""
    with _silent_listeners() as port:
        started = time.monotonic()
        with pytest.raises(KISSError, match="unreachable"):
            _request(f"http://localhost:{port}", "/ping", None, 1.5)
        assert time.monotonic() - started < 2.5


def _link_local_listener() -> socket.socket:
    """Return a socket listening on a link-local IPv6 address of this host (else skip)."""
    for interface, _ in socket.if_nameindex():
        try:
            with socket.socket(socket.AF_INET6, socket.SOCK_DGRAM) as probe:
                probe.connect(("ff02::1", 9, 0, interface))  # sends nothing: names the source
                address = probe.getsockname()[0]
            if address.startswith("fe80:"):
                return socket.create_server((address, 0, 0, interface), family=socket.AF_INET6)
        except OSError:
            continue
    pytest.skip("no link-local IPv6 address to listen on")


def _answer_a_ping(listener: socket.socket) -> None:
    """Accept one connection on *listener* and answer its request as a bridge alive does.

    Each wait is 10 s at most (the listener's timeout, then the accepted
    socket's): a client that does not come, or sends no whole header,
    ends the thread, and the test fails on its call.
    """
    with suppress(OSError):
        connection, _ = listener.accept()
        with connection:
            connection.settimeout(10)
            request = b""
            while b"\r\n\r\n" not in request:
                chunk = connection.recv(65536)
                if not chunk:
                    return
                request += chunk
            connection.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 12\r\n\r\n{"ok": true}')


def test_a_bridge_on_a_link_local_address_is_dialled_on_its_interface() -> None:
    """Audit 2026-11-21 S5/F4: the request looks its addresses up itself before it connects,
    and a link-local IPv6 one without its interface is no address (``EINVAL``).

    The URL names the interface as the host writes it: by its name (``%en0``) on POSIX, by
    its index (``%4``) on Windows, whose resolver takes no interface name there.
    """
    with _link_local_listener() as listener:
        address, port, _, interface = listener.getsockname()
        zone = interface if sys.platform == "win32" else socket.if_indextoname(interface)
        listener.settimeout(10)
        answering = threading.Thread(target=_answer_a_ping, args=(listener,), daemon=True)
        answering.start()
        try:
            assert bridge_alive(f"http://[{address}%{zone}]:{port}") is True
        finally:
            answering.join(15)
        assert not answering.is_alive(), "the ping's answer did not end"
