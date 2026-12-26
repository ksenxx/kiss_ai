# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A scripted local stand-in for the Anthropic Messages API.

Streaming requests (``"stream": true``, the agent's normal steps) get the
next scripted message as server-sent events; non-streaming requests (the
prompt-cache keep-alive pings) get a fixed one-word JSON reply, or an error
status when the script asks for one.  Every request body is recorded so a
test can check what the client sent.  Point the SDK at it with the
``ANTHROPIC_BASE_URL`` environment variable, or the SDK's Bedrock client
with ``ANTHROPIC_BEDROCK_BASE_URL``: a request on Bedrock's InvokeModel
paths is answered in Bedrock's framing and recorded with ``_bedrock``
set to true and the Claude model of its path as ``model``.

A scripted turn may carry ``thinking``, the text of its thinking block, and
``output_tokens``, what the reply is billed for (30 by default).  A turn that
carries ``error`` is answered with a 400 of that message instead, or with
the ``status`` it names (a 429, a 529), or, when it carries ``begun`` too,
with the start of its reply and then the error as an event of the stream;
one that carries ``drop`` gets no reply: the connection ends; one that
carries ``silent`` gets a reply with no event in it.  A turn
that carries ``then`` (more turns from :func:`tool_use_message`) makes their
calls in the same reply, after its own.  A turn that carries ``hold`` (a
``threading.Event``) is a reply the model takes its time over: its
``message_start`` is sent at once and the rest when the event is set.

Served ``as_provider``, the stand-in also does what the provider does where
the cost of a session depends on it (:mod:`kiss.tests.core.local_anthropic_provider`):
the usage of a reply (a ping's too) comes from a prompt cache of the
requests and is recorded with the request as ``_usage``, a request whose
cache breakpoints the provider does not take gets its 400, a reply to a
thinking request starts with a thinking block signed over the
conversation before it, a request that sends such a block back after that
conversation changed gets the provider's 400, and a ``clear_tool_uses``
edit is applied.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote

from kiss.core.models.model_info import bedrock_claude_name
from kiss.tests.core import local_anthropic_provider as provider

MODEL = "claude-fable-5-1"
PING_TEXT = "ok"
PING_USAGE = {
    "input_tokens": 40,
    "output_tokens": 3,
    "cache_read_input_tokens": 20_000,
    "cache_creation_input_tokens": 0,
}


def tool_use_message(
    name: str,
    arguments: dict[str, Any],
    prompt_tokens: int,
    call_id: str,
    applied_edits: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Describe one scripted assistant turn that calls *name* with *arguments*.

    Args:
        name: The tool to call.
        arguments: Its input.
        prompt_tokens: Reported (uncached) input size.
        call_id: The ``tool_use`` id.
        applied_edits: The server-side context edits the turn reports in
            its final ``message_delta`` (``context_management.applied_edits``).
    """
    turn = {"name": name, "arguments": arguments, "prompt_tokens": prompt_tokens, "id": call_id}
    if applied_edits is not None:
        turn["applied_edits"] = applied_edits
    return turn


def _sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


def _error_body(message: str) -> bytes:
    error = {"type": "invalid_request_error", "message": message}
    return json.dumps({"type": "error", "error": error}).encode()


def _bedrock_stream(body: bytes) -> bytes:
    """Return the server-sent events of *body* as Bedrock's binary event stream."""
    from kiss.tests.core.models.test_bedrock_claude import bedrock_stream

    return b"".join(bedrock_stream([body]))


def _thinking_events(signature: str, text: str) -> list[bytes]:
    """The events of a thinking block at index 0 that holds *text* and carries *signature*."""
    block = {"type": "thinking", "thinking": "", "signature": ""}
    deltas = [
        {"type": "thinking_delta", "thinking": text},
        {"type": "signature_delta", "signature": signature},
    ]
    return [
        _sse(
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": block},
        ),
        *(
            _sse("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": d})
            for d in deltas
        ),
        _sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ]


def _stream_body(turn: dict[str, Any]) -> bytes:
    usage = turn.get("usage") or {
        "input_tokens": turn["prompt_tokens"],
        "output_tokens": 1,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }
    # The tool call follows the thinking block of a signed turn.
    index = 1 if "signature" in turn else 0
    message: dict[str, Any] = {
        "id": f"msg_{turn['id']}",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": usage,
    }
    start = _sse("message_start", {"type": "message_start", "message": message})
    if "error" in turn:  # the reply breaks off after its start
        return start + _sse("error", json.loads(_error_body(turn["error"])))
    calls: list[bytes] = []
    for at, call in enumerate([turn, *turn.get("then", [])], start=index):
        block = {"type": "tool_use", "id": call["id"], "name": call["name"], "input": {}}
        partial_json = call.get("raw_json") or json.dumps(call["arguments"])
        calls += [
            _sse(
                "content_block_start",
                {"type": "content_block_start", "index": at, "content_block": block},
            ),
            _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": at,
                    "delta": {"type": "input_json_delta", "partial_json": partial_json},
                },
            ),
            _sse("content_block_stop", {"type": "content_block_stop", "index": at}),
        ]
    delta: dict[str, Any] = {
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use", "stop_sequence": None},
        "usage": {"output_tokens": turn.get("output_tokens", 30)},
    }
    if "applied_edits" in turn:
        delta["context_management"] = {"applied_edits": turn["applied_edits"]}
    return b"".join(
        [
            start,
            *(
                _thinking_events(
                    turn["signature"], turn.get("thinking", "Considering the next call.")
                )
                if index
                else []
            ),
            *calls,
            _sse("message_delta", delta),
            _sse("message_stop", {"type": "message_stop"}),
        ]
    )


def _ping_body(usage: dict[str, Any]) -> bytes:
    return json.dumps(
        {
            "id": "msg_ping",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": [{"type": "text", "text": PING_TEXT}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": usage,
        }
    ).encode()


class ScriptedHandler(BaseHTTPRequestHandler):
    """Answer streaming POSTs from the script (the last turn repeats) and pings with ``ok``."""

    script: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    ping_status: int = 200
    cache: provider.PromptCache | None = None
    lock = threading.Lock()

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        if len(raw) < length:  # the connection ended before the body did
            return
        body = json.loads(raw or b"{}")
        bedrock = self.path.startswith("/model/")
        body["_bedrock"] = bedrock
        if bedrock:
            # InvokeModel names the model and the transport in the path and
            # the betas in the body.
            model_id, _, action = unquote(self.path[len("/model/"):]).rpartition("/")
            body["model"] = bedrock_claude_name(f"bedrock/{model_id}") or model_id
            body["stream"] = action == "invoke-with-response-stream"
            body["_beta"] = ",".join(body.get("anthropic_beta") or [])
        else:
            # The beta header of the request, recorded next to its body.
            body["_beta"] = self.headers.get("anthropic-beta", "")
        # A request is recorded complete, in the order it is billed in.
        with self.lock:
            answer = self._answer(body)
            # The SDK sends a request's own timeout as a header, never in the body.
            body["_read_timeout"] = self.headers.get("x-stainless-read-timeout", "")
            self.requests.append(body)
        if isinstance(answer, tuple):
            self._reply(*answer)
            return
        turn = answer
        if turn.get("drop"):
            self.close_connection = True
            return
        if turn.get("silent"):
            self._reply(200, "text/event-stream", b"")
            return
        events = _stream_body(turn)
        if "hold" in turn:
            self._reply_held(turn["hold"], events, bedrock)
            return
        if bedrock:
            self._reply(200, "application/vnd.amazon.eventstream", _bedrock_stream(events))
            return
        self._reply(200, "text/event-stream", events)

    def _answer(self, body: dict[str, Any]) -> tuple[int, str, bytes] | dict[str, Any]:
        """Return the reply to *body* (status, content type, payload) or the turn to stream.

        Bills *body* as ``_usage`` when served as the provider.  Called with
        :attr:`lock` held and before *body* is recorded.
        """
        error = provider.cache_control_error(body) if self.cache is not None else None
        if error is not None:
            return 400, "application/json", _error_body(error)
        if not body.get("stream"):
            if self.ping_status != 200:
                return self.ping_status, "application/json", _error_body("scripted ping failure")
            usage = PING_USAGE
            if self.cache is not None:
                usage = body["_usage"] = self.cache.usage(body)
            return 200, "application/json", _ping_body(usage)
        n_streamed = 1 + sum(1 for r in self.requests if r.get("stream"))
        turn = self.script[min(n_streamed, len(self.script)) - 1]
        if turn.get("drop") or turn.get("silent"):
            return turn
        if "error" in turn and not turn.get("begun"):
            return turn.get("status", 400), "application/json", _error_body(turn["error"])
        if self.cache is None:
            return turn
        # The check reads what the client sent, the cache what the model reads.
        error = provider.stale_thinking(body)
        if error is not None:
            return 400, "application/json", _error_body(error)
        read, applied = provider.clear_tool_uses(body, n_streamed)
        body["_usage"] = self.cache.usage(read)
        turn = {**turn, "usage": body["_usage"], "applied_edits": applied}
        if (body.get("thinking") or {}).get("type") in ("enabled", "adaptive"):
            turn["signature"] = provider.signatures(body)[-1]
        return turn

    def _reply_held(self, hold: threading.Event, events: bytes, bedrock: bool) -> None:
        """Send the first of *events* at once, and the rest once *hold* is set.

        The reply has no ``Content-Length``: it ends as the connection closes.
        A client that ended the call meanwhile is not written to.
        """
        start, rest = events.split(b"\n\n", 1)
        parts = [start + b"\n\n", rest]
        if bedrock:
            parts = [_bedrock_stream(part) for part in parts]
        self.send_response(200)
        self.send_header(
            "Content-Type", "application/vnd.amazon.eventstream" if bedrock else "text/event-stream"
        )
        self.end_headers()
        self.wfile.write(parts[0])
        self.wfile.flush()
        hold.wait(60)
        try:
            self.wfile.write(parts[1])
        except OSError:
            pass

    def _reply(self, status: int, content_type: str, payload: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _Server(ThreadingHTTPServer):
    """An HTTP server whose close ends the requests still open and waits for their threads."""

    def __init__(self, handler: type[ScriptedHandler]) -> None:
        super().__init__(("127.0.0.1", 0), handler)
        self.lock = threading.Lock()
        self.open: dict[socket.socket, threading.Thread] = {}
        """The thread answering each connection not yet ended, by its socket."""

    def process_request(self, request: Any, client_address: Any) -> None:
        """Answer the connection *request* on a thread of its own, kept in :attr:`open`."""
        thread = threading.Thread(
            target=self.process_request_thread, args=(request, client_address), daemon=True
        )
        with self.lock:
            self.open[request] = thread
        thread.start()

    def shutdown_request(self, request: Any) -> None:
        """End the connection *request* and forget it once it is closed."""
        try:
            super().shutdown_request(request)
        finally:
            with self.lock:
                self.open.pop(request, None)

    def server_close(self) -> None:
        """Cut the connections still open, wait for their threads and close the listener.

        On Windows a connection is closed as well: Winsock's ``shutdown`` ends no
        read that its thread is blocked in, closing the handle does.
        """
        with self.lock:
            unfinished = dict(self.open)
        for request in unfinished:
            try:
                request.shutdown(socket.SHUT_RDWR)
                if sys.platform == "win32":
                    socket.close(request.detach())
            except OSError:  # its thread closed it meanwhile
                pass
        for thread in unfinished.values():
            thread.join(10)
            assert not thread.is_alive(), "a request to the stand-in did not end"
        super().server_close()


@contextmanager
def serve(
    script: list[dict[str, Any]],
    ping_status: int = 200,
    as_provider: bool = False,
    cache: provider.PromptCache | None = None,
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Serve *script* on a free localhost port; yield ``(base_url, recorded_requests)``.

    Args:
        script: Scripted assistant turns from :func:`tool_use_message`.
        ping_status: HTTP status returned to non-streaming (keep-alive) requests.
        as_provider: Answer the requests as the provider would (see the module
            docstring); the ``prompt_tokens`` of the script are then unused.
        cache: The provider's prompt cache to bill from, for a test that moves
            its clock or serves several sessions from one; implies *as_provider*.

    On exit every held turn is let go and the requests still open are ended,
    so none is answered or recorded after the server is gone.
    """
    recorded: list[dict[str, Any]] = []

    class Handler(ScriptedHandler):
        pass

    Handler.script = script
    Handler.requests = recorded
    Handler.ping_status = ping_status
    Handler.cache = cache or (provider.PromptCache() if as_provider else None)
    Handler.lock = threading.Lock()
    server = _Server(Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", recorded
    finally:
        server.shutdown()
        thread.join(10)
        assert not thread.is_alive(), "the stand-in's server did not stop"
        for turn in script:
            if "hold" in turn:
                turn["hold"].set()
        server.server_close()
