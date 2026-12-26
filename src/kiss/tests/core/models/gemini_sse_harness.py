# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A real local Gemini endpoint for driving :class:`GeminiModel` end to end.

``google-genai`` resolves its API root from ``GOOGLE_GEMINI_BASE_URL``
(``google/genai/_base_url.py``), so pointing that variable at a
``ThreadingHTTPServer`` speaking the genuine ``streamGenerateContent``
SSE wire format exercises the real SDK, the real httpx transport and the
real adapter with no mocks, patches or test doubles anywhere.

The wire format is the one the SDK parses in
``ApiClient._iter_response_stream``: one ``data: <json>`` line per
``GenerateContentResponse`` chunk, blank-line separated.
"""

from __future__ import annotations

import json
import threading
import time
import zlib
from collections.abc import Generator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest


def text_part(text: str, thought: bool = False) -> dict[str, Any]:
    """Build a response part carrying text.

    Args:
        text: The part's text.
        thought: Whether Gemini marks it as summarized reasoning.

    Returns:
        The part dict as it appears on the wire.
    """
    part: dict[str, Any] = {"text": text}
    if thought:
        part["thought"] = True
    return part


def function_call_part(
    name: str, args: dict[str, Any], thought_signature: str | None = None,
) -> dict[str, Any]:
    """Build a response part carrying a function call.

    Args:
        name: The function name.
        args: The call arguments.
        thought_signature: Optional base64 signature Gemini attaches to a
            tool call so the reasoning can be replayed on the next turn.

    Returns:
        The part dict as it appears on the wire.
    """
    part: dict[str, Any] = {"functionCall": {"name": name, "args": args}}
    if thought_signature is not None:
        part["thoughtSignature"] = thought_signature
    return part


def chunk(
    parts: list[dict[str, Any]],
    usage: dict[str, Any] | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    """Build one ``GenerateContentResponse`` chunk.

    Args:
        parts: The candidate's content parts.
        usage: Optional ``usageMetadata`` payload.
        finish_reason: Optional candidate ``finishReason``.

    Returns:
        The chunk dict as it appears on the wire.
    """
    candidate: dict[str, Any] = {"content": {"role": "model", "parts": parts}}
    if finish_reason is not None:
        candidate["finishReason"] = finish_reason
    body: dict[str, Any] = {"candidates": [candidate]}
    if usage is not None:
        body["usageMetadata"] = usage
    return body


class GeminiScript:
    """What the local endpoint does for the next request.

    Attributes:
        chunks: Chunks written, in order, before the trailing behaviour.
        after: ``"close"`` ends the response normally, ``"silent"`` holds
            the connection open writing nothing, ``"cut"`` drops the
            connection mid-body without a terminating chunk, and
            ``"keepalive"`` keeps writing SSE blank lines — real bytes
            that reset any byte-level read deadline, and that
            ``ApiClient._iter_response_stream`` discards (``if not line:
            continue``) before yielding, so the adapter sees nothing.
        serving: Set once the server has written its scripted chunks, so
            a test can time a Stop against a stream that is genuinely
            quiet.
        hung_up: Set once a keep-alive could not be written: the client
            closed the connection of a ``"keepalive"`` response.
        delay: Seconds the endpoint "generates" before each chunk: a
            streamed response pauses that long before writing each chunk,
            a unary one pauses ``delay * len(chunks)`` before its single
            body, so both model the same total generation time.
        headers: ``"complete"`` sends the response headers at once;
            ``"drip"`` writes the status line and then one header byte
            every 30 ms, never completing the headers — bytes that reset
            any byte-level read deadline while no response exists yet
            for a stream watchdog to cut.
        pretty: Write each chunk's JSON indented, one ``data:`` line per
            line of it: one event of several data lines, which the SDK
            joins before it parses them.
        newline: The line end of a streamed body: CR LF, LF or CR, the
            three an event stream may use.
        compressed: Send a streamed body gzip-encoded (``Content-Encoding:
            gzip``, each chunk flushed as it is written), as a gateway in
            front of the API may: httpx decodes it for the SDK, and the
            bytes on the wire are no longer the events.
        refusals: How many of the next requests are answered with an
            HTTP 503 and no body before the scripted response, so a test
            can drive the SDK's own retry (``http_options.retry_options``).
        refusal_seconds: How long the body of a refusal takes.  0 (the
            default) refuses with no body at once; otherwise the 503 has
            no ``Content-Length`` and its body is the error JSON, then a
            space every 25 ms (bytes that reset a byte-level read
            deadline while the SDK reads the error to its end), then
            the end of the connection.  ``serving`` is set once the
            error is written.
        refuse_thinking: The message of the HTTP 400 that answers a
            request carrying a ``thinkingConfig``, as a model without
            thinking refuses one; empty (the default) refuses none.
        refuse_levels: The ``thinking_level`` values (``"xhigh"``) answered
            with an HTTP 400, as a model refuses a level above its top.
        release: Set by the fixture teardown to free a silent handler.
        requests: The decoded JSON bodies the endpoint received.
        paths: The request paths, in order, so a test can tell a
            ``streamGenerateContent`` call from a ``generateContent`` one.
    """

    def __init__(self) -> None:
        self.chunks: list[dict[str, Any]] = []
        self.after = "close"
        self.delay = 0.0
        self.headers = "complete"
        self.pretty = False
        self.newline = "\r\n"
        self.compressed = False
        self.refusals = 0
        self.refusal_seconds = 0.0
        self.refuse_thinking = ""
        self.refuse_levels: set[str] = set()
        self.serving = threading.Event()
        self.hung_up = threading.Event()
        self.release = threading.Event()
        self.requests: list[dict[str, Any]] = []
        self.paths: list[str] = []

    def play(
        self,
        chunks: list[dict[str, Any]],
        after: str = "close",
        delay: float = 0.0,
        headers: str = "complete",
        pretty: bool = False,
        newline: str = "\r\n",
        compressed: bool = False,
    ) -> None:
        """Script the next response.

        Args:
            chunks: Chunks to write before the trailing behaviour.
            after: ``"close"``, ``"silent"``, ``"cut"`` or ``"keepalive"``.
            delay: Seconds of generation time per chunk (see ``delay``).
            headers: ``"complete"`` or ``"drip"`` (see ``headers``).
            pretty: Several ``data:`` lines per chunk (see ``pretty``).
            newline: The stream's line end (see ``newline``).
            compressed: Gzip the streamed body (see ``compressed``).
        """
        self.chunks = chunks
        self.after = after
        self.delay = delay
        self.headers = headers
        self.pretty = pretty
        self.newline = newline
        self.compressed = compressed
        self.serving.clear()
        self.hung_up.clear()


class _Handler(BaseHTTPRequestHandler):
    """Serves whatever :class:`GeminiScript` currently prescribes."""

    script: GeminiScript

    def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        """Answer a ``streamGenerateContent`` (or ``generateContent``) call."""
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        request = json.loads(raw)
        self.script.requests.append(request)
        self.script.paths.append(self.path)
        thinking = request.get("generationConfig", {}).get("thinkingConfig")
        level = (thinking or {}).get("thinking_level")
        if (self.script.refuse_thinking and thinking is not None) or (
            level in self.script.refuse_levels
        ):
            message = self.script.refuse_thinking or f"Thinking level {level} is not supported"
            error = {"code": 400, "message": message, "status": "INVALID_ARGUMENT"}
            payload = json.dumps({"error": error}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.script.refusals > 0:
            self.script.refusals -= 1
            self.send_response(503)
            if self.script.refusal_seconds:
                self._send_slow_refusal()
                return
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        streaming = "streamGenerateContent" in self.path
        if not streaming:
            self._send_unary()
            return
        if self.script.headers == "drip":
            self.wfile.write(b"HTTP/1.1 200 OK\r\nX-Pad: ")
            self.wfile.flush()
            self.script.serving.set()
            while not self.script.release.wait(timeout=0.03):
                try:
                    self.wfile.write(b"a")
                    self.wfile.flush()
                except OSError:
                    return
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        packer = zlib.compressobj(wbits=31) if self.script.compressed else None
        if packer is not None:
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        for body in self.script.chunks:
            time.sleep(self.script.delay)
            text = json.dumps(body, indent=2 if self.script.pretty else None)
            end = self.script.newline
            event = "".join(f"data: {line}{end}" for line in text.split("\n")) + end
            data = event.encode()
            if packer is not None:
                data = packer.compress(data) + packer.flush(zlib.Z_SYNC_FLUSH)
            self.wfile.write(data)
            self.wfile.flush()
        if packer is not None:
            self.wfile.write(packer.flush())
            self.wfile.flush()
        self.script.serving.set()
        if self.script.after == "silent":
            self.script.release.wait(timeout=120.0)
        elif self.script.after == "keepalive":
            self._write_keepalives()
        elif self.script.after == "cut":
            self.close_connection = True
            self.wfile.write(b"data: {")
            self.wfile.flush()
            self.connection.close()

    def _send_slow_refusal(self) -> None:
        """Send a refusal's body over ``refusal_seconds``, or until the client hangs up."""
        self.end_headers()  # no Content-Length: the body ends with the connection
        error = {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}
        ends = time.monotonic() + self.script.refusal_seconds
        try:
            self.wfile.write(json.dumps({"error": error}).encode())
            self.script.serving.set()
            while time.monotonic() < ends and not self.script.release.wait(timeout=0.025):
                self.wfile.write(b" ")
                self.wfile.flush()
        except OSError:
            return

    def _write_keepalives(self) -> None:
        """Trickle SSE blank lines until released or the client hangs up."""
        while not self.script.release.wait(timeout=0.1):
            try:
                self.wfile.write(b"\r\n")
                self.wfile.flush()
            except OSError:
                self.script.hung_up.set()
                return

    def _send_unary(self) -> None:
        """Answer a non-streaming call by merging the scripted chunks."""
        parts: list[dict[str, Any]] = []
        merged: dict[str, Any] = {}
        for body in self.script.chunks:
            parts.extend(body["candidates"][0]["content"]["parts"])
            if "usageMetadata" in body:
                merged["usageMetadata"] = body["usageMetadata"]
        merged["candidates"] = [{"content": {"role": "model", "parts": parts}}]
        payload = json.dumps(merged).encode()
        time.sleep(self.script.delay * len(self.script.chunks))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
        self.script.serving.set()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Silence the default stderr access log."""


def serve() -> Generator[tuple[str, GeminiScript]]:
    """Run a local Gemini endpoint for the duration of one test.

    Yields:
        The base URL to feed ``GOOGLE_GEMINI_BASE_URL`` and the script
        object controlling what the endpoint does.
    """
    script = GeminiScript()
    handler = type("_ScriptedHandler", (_Handler,), {"script": script})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", script
    finally:
        script.release.set()
        server.shutdown()
        server.server_close()


@pytest.fixture
def gemini_endpoint() -> Generator[tuple[str, GeminiScript]]:
    """A real local Gemini endpoint for one test (import it into the test module)."""
    yield from serve()
