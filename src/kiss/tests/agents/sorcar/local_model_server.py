# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A scripted local OpenAI-compatible chat-completions server for agent tests.

Tests drive real ``KISSAgent`` / ``SorcarAgent`` runs against this server
instead of a paid model: each POST is answered with the next scripted
body (the last one repeats), so a test controls exactly which tool the
"model" calls at each step and what token usage it reports.
"""

from __future__ import annotations

import io
import itertools
import json
import re
import secrets
import socket
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

# A catalog entry the scripted server answers for: a 500k window, cheap
# per-token accounting, in the catalog the refresh of 2026-11-05 kept
# (it dropped gpt-4.1-nano).  Every test that prices a request reads the
# figures from the catalog rather than pinning them.
MODEL = "gpt-4.1-mini-2025-04-14"


def tool_call_body(
    name: str,
    arguments: dict[str, Any],
    prompt_tokens: int,
    completion_tokens: int = 100,
    cached_tokens: int = 0,
    text: str = "",
) -> bytes:
    """Build one chat-completion response that calls a tool.

    Args:
        name: Tool to call.
        arguments: Tool arguments.
        prompt_tokens: Reported prompt (context) size.
        completion_tokens: Reported completion size.
        cached_tokens: Reported prompt-cache read tokens.
        text: Assistant text sent along with the call.

    Returns:
        The JSON body.
    """
    return tool_calls_body([(name, arguments)], prompt_tokens, completion_tokens, cached_tokens,
                           text or f"Calling {name}.")


def tool_calls_body(
    calls: list[tuple[str, dict[str, Any]]],
    prompt_tokens: int,
    completion_tokens: int = 100,
    cached_tokens: int = 0,
    text: str = "",
) -> bytes:
    """Build one chat-completion response that calls several tools in one turn.

    Args:
        calls: The ``(tool, arguments)`` of each call, in order.
        prompt_tokens: Reported prompt (context) size.
        completion_tokens: Reported completion size.
        cached_tokens: Reported prompt-cache read tokens.
        text: Assistant text sent along with the calls.

    Returns:
        The JSON body.
    """
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if cached_tokens:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    return json.dumps({
        "id": "chatcmpl-scripted",
        "object": "chat.completion",
        "created": 0,
        "model": MODEL,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": text or "Calling " + ", ".join(name for name, _ in calls) + ".",
                "tool_calls": [{
                    "id": f"call_{index}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                } for index, (name, arguments) in enumerate(calls, 1)],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": usage,
    }).encode()


def text_body(text: str, prompt_tokens: int = 500, completion_tokens: int = 100) -> bytes:
    """Build one chat-completion response that answers with plain text (no tool call).

    Args:
        text: The assistant's reply.
        prompt_tokens: Reported prompt (context) size.
        completion_tokens: Reported completion size.

    Returns:
        The JSON body.
    """
    return json.dumps({
        "id": "chatcmpl-scripted",
        "object": "chat.completion",
        "created": 0,
        "model": MODEL,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }).encode()


def finish_body(summary: str, prompt_tokens: int = 5000, success: bool = True) -> bytes:
    """Build a response calling ``finish`` with the structured contract."""
    return tool_call_body(
        "finish",
        {"success": success, "is_continue": False, "summary_in_html": summary},
        prompt_tokens,
    )


class RecordingHandler(BaseHTTPRequestHandler):
    """A handler that records what it is asked until its server stops.

    :meth:`TrackingServer.stop` sets :attr:`closed` under :attr:`lock`; a
    handler records, under the same lock, only while it is unset.
    """

    lock = threading.Lock()
    closed = False
    #: Bounds each read and write of a connection: a client that stops sending
    #: costs its handler thread a minute, never a thread blocked for good.
    timeout = 60

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Silence the access log."""


class ScriptedHandler(RecordingHandler):
    """Answer each POST with the next scripted body; the last one repeats."""

    script: list[bytes] = []
    requests: list[dict[str, Any]] = []
    issued: set[str] = set()  # every tool-call id sent so far
    explicit: frozenset[str] = frozenset()  # the tool-call ids the script names itself

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b""
        cls = type(self)
        with cls.lock:
            if cls.closed or len(raw) < length:
                # Torn down, or the client hung up mid-body: no answer.
                self.close_connection = True
                return
            try:
                cls.requests.append(json.loads(raw))
            except ValueError:
                cls.requests.append({})
            index = min(len(cls.requests), len(cls.script)) - 1
            body = _renumber_calls(
                cls.script[index], len(cls.requests), cls.issued, cls.explicit
            )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _as_sse(body: bytes) -> bytes:
    """Return the chat completion *body* as the one-chunk event stream of a streaming request."""
    response = json.loads(body)
    choice = response["choices"][0]
    calls = [{"index": i, **c} for i, c in enumerate(choice["message"]["tool_calls"])]
    chunk = {
        "id": response["id"],
        "object": "chat.completion.chunk",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "tool_calls": calls},
                "finish_reason": choice["finish_reason"],
            }
        ],
        "usage": response["usage"],
    }
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()


class StreamingHandler(ScriptedHandler):
    """Answer a streaming request with its scripted tool-call reply as a one-chunk event stream.

    A printer with a token callback (the browser's ``JsonPrinter``)
    makes the model stream its replies.
    """

    def do_POST(self) -> None:  # noqa: N802
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.rfile = io.BytesIO(raw)
        if not json.loads(raw).get("stream"):
            super().do_POST()
            return
        # The scripted reply (the request recorded, its call ids made unique)
        # is written to a buffer, then sent to the client as a stream.
        client, self.wfile = self.wfile, io.BytesIO()
        super().do_POST()
        body = _as_sse(self.wfile.getvalue().split(b"\r\n\r\n", 1)[1])
        self.wfile = client
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


_CALL_ID = re.compile(r"call_\d+")
#: What the ``call_id`` of a Responses call item built without one starts with.
_GENERATED_PREFIX = f"call_{secrets.token_hex(8)}_"
_generated_numbers = itertools.count(1)
#: Every ``call_id`` handed out so: an id a script names is none of them, even
#: one that starts with the prefix.
_generated_ids: set[str] = set()


def _tool_calls(body: bytes) -> tuple[Any, list[tuple[dict[str, Any], str]]]:
    """Return the decoded reply *body* and its tool calls, each with the key of its id.

    The calls are the tool calls of a chat completion (``id``) and the
    ``function_call`` items of a Responses reply (``call_id``); a body
    that is not a JSON object has none.
    """
    try:
        data = json.loads(body)
    except ValueError:
        return None, []
    if not isinstance(data, dict):
        return data, []
    calls: list[tuple[dict[str, Any], str]] = [
        (call, "id")
        for choice in data.get("choices") or []
        if isinstance(choice, dict) and isinstance(choice.get("message"), dict)
        for call in choice["message"].get("tool_calls") or []
        if isinstance(call, dict)
    ]
    calls += [
        (item, "call_id")
        for item in data.get("output") or []
        if isinstance(item, dict) and "call_id" in item
    ]
    return data, calls


def _is_generated(call: dict[str, Any], key: str) -> bool:
    """Whether the id of *call* under *key* was numbered by a builder of this module.

    Generated are the ``call_K`` ids of a chat completion's tool calls
    (:func:`tool_calls_body` numbers them) and the ``call_id`` of a
    Responses item built without one (:func:`responses_call_item`).
    """
    name = str(call.get(key))
    return name in _generated_ids or (
        key == "id" and _CALL_ID.fullmatch(name) is not None
    )


def _explicit_ids(script: list[bytes]) -> frozenset[str]:
    """Return the tool-call ids the bodies of *script* name themselves."""
    return frozenset(
        str(call.get(key))
        for body in script
        for call, key in _tool_calls(body)[1]
        if not _is_generated(call, key)
    )


def _renumber_calls(body: bytes, turn: int, issued: set[str], explicit: frozenset[str]) -> bytes:
    """Give the tool calls of *body* ids that were never sent, as a real provider does.

    A generated id (:func:`_is_generated`) becomes an id of the *turn*:
    ``call_N``, then ``call_N_2``, ``call_N_3``..., skipping the ids sent
    earlier and the *explicit* ones.  An explicit id is sent as it is the
    first time; a reply that names it again gets an id of its turn too.
    Message text and non-JSON bodies are left unchanged.

    Args:
        body: A scripted response body.
        turn: The 1-based number of the request it answers.
        issued: Every tool-call id sent so far; the reply's are added.
        explicit: The ids the whole script names itself.

    Returns:
        The body to send.
    """
    data, calls = _tool_calls(body)
    fresh = itertools.chain([f"call_{turn}"], (f"call_{turn}_{n}" for n in itertools.count(2)))
    changed = False
    for call, key in calls:
        name = str(call.get(key))
        if _is_generated(call, key) or name in issued:
            name = next(new for new in fresh if new not in issued and new not in explicit)
            call[key] = name
            changed = True
        issued.add(name)
    return json.dumps(data).encode() if changed else body


class TrackingServer(ThreadingHTTPServer):
    """A threading server whose :meth:`stop` ends its handlers too.

    The connections are served on daemon threads named ``http-handler-<port>``.
    """

    def __init__(self, address: tuple[str, int], handler: type[RecordingHandler]) -> None:
        super().__init__(address, handler)
        # The connection ``select`` announced may be gone by the accept: an
        # accept with no deadline would then block ``shutdown``.
        self.socket.settimeout(0.5)
        self._handler = handler
        self._connections: list[tuple[socket.socket, threading.Thread]] = []
        self._stopping = False
        # Polled often: ``shutdown`` waits for one poll, and a module's tests add up.
        self._thread = threading.Thread(target=self.serve_forever, args=(0.01,), daemon=True)

    def start(self) -> None:
        """Serve on a thread of the server's own until :meth:`stop`."""
        try:
            self._thread.start()
        except BaseException:
            self.server_close()  # a thread that cannot start leaves no listener behind
            raise

    def process_request(self, request: Any, client_address: Any) -> None:
        """Serve *request* on a daemon thread, tracked once it has started.

        One that cannot start is never joined: the caller closes its request.
        Only the serving thread comes here, and :meth:`stop` reads the
        connections after that thread's loop ended.
        """
        thread = threading.Thread(
            target=self.process_request_thread, args=(request, client_address),
            name=f"http-handler-{self.server_port}", daemon=True,
        )
        thread.start()
        self._connections = [entry for entry in self._connections if entry[1].is_alive()]
        self._connections.append((request, thread))

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Report a handler error, except the broken connections of a teardown."""
        if not self._stopping:
            super().handle_error(request, client_address)

    def stop(self, timeout: float = 30) -> None:
        """Stop serving for good, the handlers included.

        Nothing is accepted any more, the handler class is closed under its
        lock (a request still being read records nothing and gets no
        answer), every connection is shut down and its handler joined,
        *timeout* seconds in all, then the listener is closed.  On Windows
        the connection is closed as well: Winsock's ``shutdown`` ends no
        read that a handler is blocked in, closing the handle does.
        """
        self.shutdown()
        with self._handler.lock:
            self._handler.closed = True
        self._stopping = True
        for request, _ in self._connections:
            try:
                request.shutdown(socket.SHUT_RDWR)
                if sys.platform == "win32":
                    socket.close(request.detach())
            except OSError:
                pass  # already closed by its handler
        deadline = time.monotonic() + timeout
        for _, thread in self._connections:
            thread.join(max(0.0, deadline - time.monotonic()))
        self.server_close()
        self._thread.join(timeout)


@contextmanager
def serve(
    script: list[bytes], handler_base: type[ScriptedHandler] = ScriptedHandler
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Serve *script* on a local port for the block's duration.

    Args:
        script: Response bodies in order; the last repeats forever.
        handler_base: The handler class to serve with; a subclass of
            :class:`ScriptedHandler` records more than the bodies.

    Yields:
        ``(base_url, requests)`` where *requests* fills with every
        decoded request body the server received.
    """
    requests: list[dict[str, Any]] = []
    handler: type[ScriptedHandler] = type(
        "Handler", (handler_base,),
        {
            "script": list(script),
            "requests": requests,
            "issued": set(),
            "explicit": _explicit_ids(script),
            "lock": threading.Lock(),
        },
    )
    server = TrackingServer(("127.0.0.1", 0), handler)
    server.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.stop()


def responses_text_item(text: str) -> dict[str, Any]:
    """Return the output item of a Responses-API reply that answers with plain *text*."""
    return {
        "type": "message",
        "id": "msg_scripted",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def responses_call_item(
    name: str, arguments: dict[str, Any], call_id: str | None = None
) -> dict[str, Any]:
    """Return the output item of a Responses-API reply that calls tool *name*.

    Without a *call_id* the call is built with an id no other call of the
    process has, which a responder that sends the script as it is passes
    on; :class:`ScriptedHandler` gives the call an id of its turn instead.
    A *call_id* given is sent as it is the first time a reply names it.
    """
    if call_id is None:
        call_id = f"{_GENERATED_PREFIX}{next(_generated_numbers)}"
        _generated_ids.add(call_id)
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": json.dumps(arguments),
        "status": "completed",
    }


def responses_body(
    output: list[dict[str, Any]],
    input_tokens: int = 500,
    output_tokens: int = 100,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
    status: str = "completed",
) -> bytes:
    """Build one Responses-API reply (``POST /v1/responses``) made of *output* items.

    Args:
        output: The output items (:func:`responses_text_item`,
            :func:`responses_call_item`, or items of a test's own).
        input_tokens: Reported input size, the cached and written tokens included.
        output_tokens: Reported output size.
        cached_tokens: The share of the input read from the prompt cache.
        cache_write_tokens: The share of the input written to it.
        status: ``completed``, or ``incomplete`` for a reply cut at its output cap.

    Returns:
        The JSON body.
    """
    return json.dumps({
        "id": "resp_scripted",
        "object": "response",
        "created_at": 0,
        "status": status,
        "model": MODEL,
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": input_tokens,
            "input_tokens_details": {
                "cached_tokens": cached_tokens,
                "cache_write_tokens": cache_write_tokens,
            },
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": input_tokens + output_tokens,
        },
    }).encode()


class PingAnsweringHandler(ScriptedHandler):
    """Answer a keep-alive ping apart from the script, which the other requests walk in order.

    A ping is a request capped at one output token (the Responses adapter's
    ``keep_prompt_cache_warm``).  It gets :attr:`ping_body` and is recorded
    in :attr:`pings`, not in ``requests``, so a script does not depend on how
    many pings a slow tool call saw.  A test serves with a subclass of its
    own: ``type("Handler", (PingAnsweringHandler,), {"pings": [], "ping_body": body})``.
    """

    ping_body: bytes = b""
    pings: list[dict[str, Any]] = []

    def do_POST(self) -> None:  # noqa: N802
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        request = json.loads(raw)
        if request.get("max_output_tokens") != 1:
            # Not a ping: the scripted answer, from the request read again.
            self.rfile = io.BytesIO(raw)
            super().do_POST()
            return
        cls = type(self)
        with cls.lock:
            cls.pings.append(request)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(cls.ping_body)))
        self.end_headers()
        self.wfile.write(cls.ping_body)
