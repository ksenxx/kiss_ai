# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A real local Anthropic endpoint for driving :class:`AnthropicModel`.

The ``anthropic`` SDK honours ``base_url``, so pointing a genuine client at
a ``ThreadingHTTPServer`` that speaks the real ``/v1/messages`` SSE wire
format exercises the whole stack — request shaping, the real SDK, real
sockets, real SSE parsing and the real abort watchdog — with no mocks,
patches or test doubles anywhere.

Every request body the server received is recorded, which is how a test
asserts what the adapter actually put on the wire.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any

HOLD_FAILSAFE = 30.0
"""Seconds a held reply stays open at most before the handler sets the hold itself."""


def sse(event_type: str, payload: dict[str, Any]) -> bytes:
    """Render one Anthropic SSE event.

    Args:
        event_type: The SSE ``event:`` name (e.g. ``message_stop``).
        payload: The event object to serialise.

    Returns:
        The ``event: ...\\ndata: {...}\\n\\n`` bytes.
    """
    return f"event: {event_type}\ndata: {json.dumps(payload)}\n\n".encode()


def text_message_stream(
    text: str = "ok", model_name: str = "claude-under-test"
) -> list[bytes]:
    """Render a complete assistant turn carrying a single text block.

    Args:
        text: The assistant text to stream.
        model_name: The model name echoed in ``message_start``.

    Returns:
        The SSE chunks of one full message, ready to write.
    """
    return [
        sse(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_harness",
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": model_name,
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 3, "output_tokens": 1},
                },
            },
        ),
        sse(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        sse(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            },
        ),
        sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
        sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 4},
            },
        ),
        sse("message_stop", {"type": "message_stop"}),
    ]


class _Handler(BaseHTTPRequestHandler):
    """Records each request body and streams the server's scripted reply."""

    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        """Record the request and write the scripted reply."""
        server: Any = self.server
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        with server.lock:
            server.requests.append(json.loads(raw or b"{}"))
            server.request_headers.append(
                {k.lower(): v for k, v in self.headers.items()}
            )
            server.request_paths.append(self.path)
        body = b"".join(server.chunks)
        time.sleep(server.delay)
        self.send_response(200)
        self.send_header("Content-Type", server.content_type)
        if server.hold is None:
            self.send_header("Content-Length", str(len(body)))
        else:
            # No length: the body ends when the connection closes.
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()
        if server.hold is not None:
            if not server.hold.wait(HOLD_FAILSAFE):
                server.hold.set()  # tells the test the failsafe, not it, ended the body
            self.close_connection = True

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Silence the default stderr access log."""


class ScriptedAnthropicServer:
    """A real Anthropic ``/v1/messages`` endpoint answering a fixed stream.

    Use as a context manager; ``base_url`` is what the client under test
    receives, and ``requests`` accumulates every decoded request body.
    """

    def __init__(
        self,
        chunks: list[bytes] | None = None,
        content_type: str = "text/event-stream",
        hold: threading.Event | None = None,
        delay: float = 0.0,
    ) -> None:
        """Start the server on an ephemeral loopback port.

        Args:
            chunks: The bytes to answer every request with; defaults to
                the SSE chunks of a one-text-block assistant turn.
            content_type: The Content-Type of every reply.
            hold: When given, every reply's body stays open after its
                chunks (no EOF) until this event is set; the handler sets
                it itself after :data:`HOLD_FAILSAFE` seconds, and
                :meth:`stop` sets it.
            delay: Seconds of silence before every reply's first byte.
        """
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.chunks = (  # type: ignore[attr-defined]
            text_message_stream() if chunks is None else chunks
        )
        self._server.content_type = content_type  # type: ignore[attr-defined]
        self._server.hold = hold  # type: ignore[attr-defined]
        self._server.delay = delay  # type: ignore[attr-defined]
        self._server.requests = []  # type: ignore[attr-defined]
        self._server.request_headers = []  # type: ignore[attr-defined]
        self._server.request_paths = []  # type: ignore[attr-defined]
        self._server.lock = threading.Lock()  # type: ignore[attr-defined]
        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True
        )
        self._thread.start()

    @property
    def base_url(self) -> str:
        """Return the base URL to hand to an ``anthropic.Anthropic`` client."""
        return f"http://127.0.0.1:{self._server.server_port}"

    @property
    def requests(self) -> list[dict[str, Any]]:
        """Return a snapshot of the request bodies received so far."""
        with self._server.lock:  # type: ignore[attr-defined]
            return list(self._server.requests)  # type: ignore[attr-defined]

    @property
    def request_headers(self) -> list[dict[str, str]]:
        """Return a snapshot of the request headers received so far.

        Header names are lower-cased, one dict per request, in the same
        order as :attr:`requests`.
        """
        with self._server.lock:  # type: ignore[attr-defined]
            return list(self._server.request_headers)  # type: ignore[attr-defined]

    @property
    def request_paths(self) -> list[str]:
        """Return the URL path of every request so far, in :attr:`requests` order.

        The Bedrock client puts the model id in the path
        (``/model/<id>/invoke-with-response-stream``), not the body.
        """
        with self._server.lock:  # type: ignore[attr-defined]
            return list(self._server.request_paths)  # type: ignore[attr-defined]

    def stop(self) -> None:
        """Release any held reply, shut the server down and join its accept thread."""
        if self._server.hold is not None:  # type: ignore[attr-defined]
            self._server.hold.set()  # type: ignore[attr-defined]
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)

    def __enter__(self) -> ScriptedAnthropicServer:
        """Return the running server."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Stop the server."""
        self.stop()
