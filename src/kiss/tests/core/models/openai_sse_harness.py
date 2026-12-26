# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A real local OpenAI-compatible HTTP endpoint for end-to-end model tests.

The OpenAI SDK honours ``base_url``, so pointing a genuine
``OpenAICompatibleModel`` / ``OpenAICompatibleModel2`` at a
``ThreadingHTTPServer`` on ``127.0.0.1:0`` exercises the whole stack —
request shaping, the real SDK, real sockets, real SSE parsing, the real
streaming loops and the real abort watchdog — with no mocks, patches or
test doubles anywhere.

A test supplies a *responder*: a plain function from the received
request to the :class:`Reply` the server should send.  Replies are either
a JSON body or a list of pre-rendered SSE chunks, optionally followed by
holding the connection open (used to reproduce a wedged provider).
"""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any

_HOLD_TIMEOUT = 60.0
# Seconds :func:`retry_later` asks the SDK to wait before its retry: far
# longer than a Stop or a request deadline takes to unwind.
_RETRY_AFTER = 4


@dataclass
class Request:
    """One request the scripted server received.

    Attributes:
        path: The request path (e.g. ``/v1/chat/completions``).
        body: The decoded JSON request body.
        connection_key: The client's ``host:port``, which identifies the
            TCP connection the request arrived on.  Counting distinct
            values is how connection-pool reuse is asserted.
        headers: The request headers, keys lower-cased — how a test
            asserts which credentials (``authorization``) and extra
            headers actually reached the endpoint.
        raw: The request body as received, byte for byte — what a
            signature over the payload (SigV4) has to be checked against.
    """

    path: str
    body: dict[str, Any]
    connection_key: str
    headers: dict[str, str] = field(default_factory=dict)
    raw: bytes = b""


@dataclass
class Reply:
    """What the scripted server should answer with.

    Attributes:
        status: HTTP status code.
        json_body: A JSON body to send, or ``None`` when streaming.
        sse_chunks: Pre-rendered ``text/event-stream`` chunks, written and
            flushed one at a time.
        truncate_after: When set, only this many chunks are written and
            the connection is then dropped even though a full
            ``Content-Length`` was announced — a provider that crashes
            mid-stream.
        chunk_gate: When set, the handler waits for this event (bounded)
            after writing the first chunk, so a test can hold a stream
            open at an exact point without relying on sleeps.
        hold: When set, the handler keeps the connection open after
            writing ``sse_chunks``, emitting only SSE keep-alive comment
            lines (which the SDK filters out before yielding), until this
            event fires or the client hangs up — a provider that accepted
            the request and then went quiet.
        drop: When True, the handler closes the connection after reading
            the request without writing any response bytes — a provider
            (or a proxy in front of it) that received the request and then
            reset the connection.  The SDK surfaces this as
            ``APIConnectionError``.
        headers_gate: When set, the handler reads the request and then
            writes nothing at all — not even the status line — until this
            event fires (bounded), after which it sends the reply as
            usual.  An overloaded gateway that accepted the connection
            and queued the request: the phase no stream watchdog can see
            because there is no stream yet.
        trickle: When set, the JSON reply's headers go out at once (no
            ``Content-Length``) and its body is preceded by one space
            every 20 ms until this event fires (bounded) or the client
            hangs up — a peer that keeps every read timeout from firing
            without ever answering.
        headers: Extra headers of a JSON reply (``Retry-After``).
    """

    status: int = 200
    json_body: dict[str, Any] | None = None
    sse_chunks: list[bytes] = field(default_factory=list)
    truncate_after: int | None = None
    chunk_gate: threading.Event | None = None
    hold: threading.Event | None = None
    drop: bool = False
    headers_gate: threading.Event | None = None
    trickle: threading.Event | None = None
    headers: dict[str, str] = field(default_factory=dict)


def retry_later(_request: Request) -> Reply:
    """Responder: refuse every request with a 429 whose ``Retry-After`` the SDK sleeps out."""
    return Reply(
        status=429,
        json_body={"error": {"message": "retry later", "type": "rate_limit_error"}},
        headers={"Retry-After": str(_RETRY_AFTER)},
    )


def _thread_sleeping_before_a_retry(earlier: set[threading.Thread]) -> threading.Thread | None:
    """Return the thread started after *earlier* that sits in the SDK's ``_sleep_for_retry``."""
    frames = sys._current_frames()
    for thread in set(threading.enumerate()) - earlier:
        frame = frames.get(thread.ident or -1)
        if frame is not None and frame.f_code.co_name == "_sleep_for_retry":
            return thread
    return None


def assert_left_during_the_retry_sleep(
    caller: threading.Thread, stop: threading.Event | None
) -> None:
    """Start *caller* and check that it ends while the SDK sleeps out a ``Retry-After``.

    Nothing is patched: the sleeping thread is found by its frame, among
    the threads started from here on (an earlier test's request may
    still sleep out its own backoff).  It must outlive the caller (they
    are one thread when the request runs inline, so the caller waited
    the sleep out) and end once the sleep is over.

    Args:
        caller: The unstarted thread making the request (against a
            :func:`retry_later` endpoint).
        stop: The caller's stop event, set once the SDK sleeps; ``None``
            when the request's own deadline is to end the call.
    """
    earlier = set(threading.enumerate())
    caller.start()
    deadline = time.monotonic() + _HOLD_TIMEOUT
    while (sleeper := _thread_sleeping_before_a_retry(earlier)) is None:
        assert caller.is_alive(), "the request ended before the SDK slept out a retry"
        assert time.monotonic() < deadline, "the SDK never slept before a retry"
        time.sleep(0.01)
    if stop is not None:
        stop.set()
    caller.join(_HOLD_TIMEOUT)
    assert not caller.is_alive(), "the caller never returned"
    assert sleeper.is_alive(), "the caller waited out the SDK's Retry-After sleep"
    sleeper.join(_RETRY_AFTER + _HOLD_TIMEOUT)
    assert not sleeper.is_alive(), "the request given up never ended"


TURN_DEADLINE = 30.0


def run_bounded(
    *calls: Callable[[], object], deadline: float = TURN_DEADLINE
) -> list[BaseException | None]:
    """Run *calls* in order on ONE daemon thread, bounded by *deadline* seconds.

    One thread, because that is what the agent is: consecutive turns of
    a run share a thread, and ``ConsolePrinter`` keeps its block state
    thread-local.  Splitting the turns across threads would hand the
    second one a clean slate and hide a leak between them.  The thread
    is a daemon so a wedged turn fails the test instead of wedging the
    session.

    Args:
        *calls: The zero-argument turns to run in sequence.
        deadline: Seconds all of them may take together.

    Returns:
        One entry per call: the exception it raised, or ``None``.
    """
    outcome: list[BaseException | None] = []
    worker = threading.Thread(target=_run_calls, args=(calls, outcome), daemon=True)
    worker.start()
    worker.join(deadline)
    assert not worker.is_alive(), f"turn still running after {deadline}s"
    return outcome


def _run_calls(
    calls: tuple[Callable[[], object], ...], outcome: list[BaseException | None]
) -> None:
    """Run each of *calls*, appending what it raised (or ``None``) to *outcome*."""
    for call in calls:
        try:
            call()
        except BaseException as exc:  # noqa: BLE001 — reported to the test
            outcome.append(exc)
        else:
            outcome.append(None)


def chat_chunk(payload: dict[str, Any]) -> bytes:
    """Render one Chat Completions SSE chunk.

    Args:
        payload: The chunk object to serialise.

    Returns:
        The ``data: {...}\\n\\n`` bytes.
    """
    return f"data: {json.dumps(payload)}\n\n".encode()


def delta_chunk(
    chunk_id: str, model: str, delta: dict[str, Any], finish_reason: str | None = None
) -> bytes:
    """Render one Chat Completions chunk whose only choice carries *delta*.

    Args:
        chunk_id: The chunk's ``id`` (``chatcmpl-...``).
        model: The chunk's ``model``.
        delta: The ``choices[0].delta`` object.
        finish_reason: The ``choices[0].finish_reason``, when the chunk ends the turn.

    Returns:
        The SSE bytes.
    """
    return chat_chunk(
        {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
    )


def finish_tool_schema() -> list[dict[str, Any]]:
    """Return a fresh one-tool Chat Completions schema: ``finish(result)``."""
    return [
        {
            "type": "function",
            "function": {
                "name": "finish",
                "description": "Finish the task",
                "parameters": {
                    "type": "object",
                    "properties": {"result": {"type": "string"}},
                },
            },
        }
    ]


class StreamRecorder:
    """Collects what a printer would have rendered: streamed tokens and thinking brackets."""

    def __init__(self) -> None:
        """Start with empty transcripts."""
        self.tokens: list[str] = []
        self.thinking: list[bool] = []

    def token(self, text: str) -> None:
        """Record a streamed token (a model's ``token_callback``)."""
        self.tokens.append(text)

    def bracket(self, is_start: bool) -> None:
        """Record a thinking-bracket transition (a model's ``thinking_callback``)."""
        self.thinking.append(is_start)


def responses_event(event_type: str, payload: dict[str, Any]) -> bytes:
    """Render one Responses-API SSE event.

    Args:
        event_type: The SSE ``event:`` name (e.g. ``response.completed``).
        payload: The event object to serialise (its ``type`` is set to
            *event_type* when absent).

    Returns:
        The ``event: ...\\ndata: {...}\\n\\n`` bytes.
    """
    body = {"type": event_type, **payload}
    return f"event: {event_type}\ndata: {json.dumps(body)}\n\n".encode()


class _ScriptedHandler(BaseHTTPRequestHandler):
    """Answers every POST by asking the server's responder what to send."""

    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        """Record the request and write the responder's reply."""
        server: Any = self.server
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        if len(raw) < length:
            # The connection ended mid-body (the server shut it down): no request.
            self.close_connection = True
            return
        peer = self.connection.getpeername()
        request = Request(
            path=self.path,
            body=json.loads(raw or b"{}"),
            connection_key=f"{peer[0]}:{peer[1]}",
            headers={k.lower(): v for k, v in self.headers.items()},
            raw=raw,
        )
        with server.lock:
            server.requests.append(request)
        reply = server.responder(request)
        if reply.headers_gate is not None:
            reply.headers_gate.wait(timeout=_HOLD_TIMEOUT)
        if reply.drop:
            self.close_connection = True
            return
        try:
            if reply.json_body is not None:
                self._write_json(reply)
            else:
                self._write_sse(reply)
        except OSError:
            # The client gave up (its own timeout) before the reply went
            # out — the expected end of a ``headers_gate`` scenario.
            server.client_disconnected.set()

    def _write_json(self, reply: Reply) -> None:
        """Write a complete JSON reply, keeping the connection alive (or trickling it)."""
        body = json.dumps(reply.json_body).encode()
        self.send_response(reply.status)
        self.send_header("Content-Type", "application/json")
        for name, value in reply.headers.items():
            self.send_header(name, value)
        if reply.trickle is None:
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            return
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()  # no Content-Length: the body ends with the connection
        deadline = time.monotonic() + _HOLD_TIMEOUT
        while not reply.trickle.wait(timeout=0.02):
            if time.monotonic() > deadline:
                return
            self.wfile.write(b" ")
            self.wfile.flush()
        self.wfile.write(body)
        self.wfile.flush()

    def _write_sse(self, reply: Reply) -> None:
        """Write SSE chunks, optionally holding the connection open after."""
        self.send_response(reply.status)
        self.send_header("Content-Type", "text/event-stream")
        if reply.hold is None:
            body = b"".join(reply.sse_chunks)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self._write_chunks(reply)
            if reply.truncate_after is not None:
                self.close_connection = True
            return
        server: Any = self.server
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        self._write_chunks(reply)
        deadline = time.monotonic() + _HOLD_TIMEOUT
        while not reply.hold.wait(timeout=0.25):
            if time.monotonic() > deadline:
                return
            try:
                self.wfile.write(b": keep-alive\n\n")
                self.wfile.flush()
            except OSError:
                server.client_disconnected.set()
                return

    def _write_chunks(self, reply: Reply) -> None:
        """Write each SSE chunk, pausing at ``chunk_gate`` after the first."""
        for index, chunk in enumerate(reply.sse_chunks):
            if reply.truncate_after is not None and index >= reply.truncate_after:
                return
            if index == 1 and reply.chunk_gate is not None:
                reply.chunk_gate.wait(timeout=_HOLD_TIMEOUT)
            self.wfile.write(chunk)
            self.wfile.flush()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Silence the default stderr access log."""


def _scripted_server(joined: bool) -> ThreadingHTTPServer:
    """Bind a :class:`_ScriptedHandler` server: joined at close, or with daemon handlers."""
    if joined:
        return _JoinedHTTPServer(_ScriptedHandler)
    return _DaemonThreadingHTTPServer(("127.0.0.1", 0), _ScriptedHandler)


class _DaemonThreadingHTTPServer(ThreadingHTTPServer):
    """Threading server whose request threads never block interpreter exit."""

    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Report a request's error, except a client that dropped the connection.

        A stopped model request has its socket shut down on purpose; the
        handler then reads or writes on a reset connection, which is no
        error of the server.
        """
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


class ScriptedOpenAIServer:
    """A real OpenAI-compatible endpoint driven by a responder function.

    Use as a context manager; ``base_url`` is what the model under test
    receives.  ``requests`` accumulates every decoded request body, and
    ``connection_keys`` reports the distinct TCP connections used.
    """

    def __init__(
        self, responder: Callable[[Request], Reply], *, joined: bool = False
    ) -> None:
        """Start the server on an ephemeral loopback port.

        Args:
            responder: Called with each :class:`Request`; returns the
                :class:`Reply` to send.
            joined: Serve on a :class:`_JoinedHTTPServer`, so :meth:`stop`
                shuts down every open connection and joins its handler (a
                handler parked on an unfinished request ends there).  Only
                for replies that are never held: a held handler would delay
                the join.
        """
        self._server = _scripted_server(joined)
        self._server.responder = responder  # type: ignore[attr-defined]
        self._server.requests = []  # type: ignore[attr-defined]
        self._server.lock = threading.Lock()  # type: ignore[attr-defined]
        self._server.client_disconnected = (  # type: ignore[attr-defined]
            threading.Event()
        )
        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True
        )
        self._thread.start()

    @property
    def base_url(self) -> str:
        """Return the ``/v1`` base URL to hand to a model under test."""
        return f"http://127.0.0.1:{self._server.server_port}/v1"

    @property
    def requests(self) -> list[Request]:
        """Return a snapshot of the requests received so far."""
        with self._server.lock:  # type: ignore[attr-defined]
            return list(self._server.requests)  # type: ignore[attr-defined]

    @property
    def client_disconnected(self) -> threading.Event:
        """Return the event set when a held connection is dropped by the client.

        Writing to a socket the client has closed raises, which is the
        only server-side evidence that the model actually released the
        streamed response instead of stranding it.

        Returns:
            The event, set by the handler on the first failed write.
        """
        return self._server.client_disconnected  # type: ignore[attr-defined,no-any-return]

    @property
    def connection_keys(self) -> list[str]:
        """Return the distinct client connections seen, in first-use order."""
        seen: list[str] = []
        for request in self.requests:
            if request.connection_key not in seen:
                seen.append(request.connection_key)
        return seen

    def stop(self) -> None:
        """Shut the server down and join its accept thread (and, if joined, handlers)."""
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)

    def __enter__(self) -> ScriptedOpenAIServer:
        """Return the running server."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Shut the server down."""
        self.stop()


# Bound on one blocked read or write of a :func:`serve_loopback` handler: the
# wakeup where shutting the socket down does not end a blocked read.  The
# loopback clients send each request whole, so a live one never waits this long.
_HANDLER_IO_TIMEOUT = 2.0


class _JoinedHTTPServer(ThreadingHTTPServer):
    """Threading server whose close retires and joins every request handler.

    The open connections are shut down first, so a handler parked reading
    an unfinished request sees EOF at once instead of blocking the join.
    """

    daemon_threads = False

    def __init__(self, handler: type[BaseHTTPRequestHandler]) -> None:
        """Bind *handler* to an ephemeral loopback port."""
        # Set before the base constructor, whose bind/listen failure path
        # calls :meth:`server_close`.
        self.open_connections: set[socket.socket] = set()
        self.connections_lock = threading.Lock()
        super().__init__(("127.0.0.1", 0), handler)

    def process_request(self, request: Any, client_address: Any) -> None:
        """Remember the connection so :meth:`server_close` can shut it down.

        Its I/O is bounded too, so a handler parked on an unfinished
        request also ends where shutting the socket down does not wake a
        blocked read (Winsock).
        """
        request.settimeout(_HANDLER_IO_TIMEOUT)
        with self.connections_lock:
            self.open_connections.add(request)
        super().process_request(request, client_address)

    def shutdown_request(self, request: Any) -> None:
        """Forget the connection once its handler is done with it."""
        with self.connections_lock:
            self.open_connections.discard(request)
        super().shutdown_request(request)

    def server_close(self) -> None:
        """Shut down every open connection, then close and join the handlers."""
        with self.connections_lock:
            for connection in self.open_connections:
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass  # the client already hung up
        super().server_close()

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Report a request's error, except a connection that was shut down."""
        if not isinstance(sys.exc_info()[1], OSError):
            super().handle_error(request, client_address)


@contextmanager
def serve_loopback(handler: type[BaseHTTPRequestHandler]) -> Iterator[str]:
    """Serve *handler* on an ephemeral loopback port, yielding its ``/v1`` base URL.

    On exit the accept loop stops, the listener closes and every request
    handler is retired and joined, so no handler of one test can still
    touch handler-class state that the next test resets and reads.

    Args:
        handler: The request handler class to serve.

    Yields:
        The ``http://127.0.0.1:<port>/v1`` base URL.
    """
    with _JoinedHTTPServer(handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            thread.join(timeout=5.0)
