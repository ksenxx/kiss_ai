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
import json
import threading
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


class ScriptedHandler(BaseHTTPRequestHandler):
    """Answer each POST with the next scripted body; the last one repeats."""

    script: list[bytes] = []
    requests: list[dict[str, Any]] = []
    lock = threading.Lock()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Silence the access log."""

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b""
        cls = type(self)
        with cls.lock:
            try:
                cls.requests.append(json.loads(raw))
            except ValueError:
                cls.requests.append({})
            index = min(len(cls.requests), len(cls.script)) - 1
            # Unique tool-call ids per turn, as a real provider issues.
            body = cls.script[index].replace(
                b'"call_1"', f'"call_{len(cls.requests)}"'.encode(),
            )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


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
    handler = type(
        "Handler", (handler_base,),
        {"script": list(script), "requests": requests, "lock": threading.Lock()},
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=30)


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
    name: str, arguments: dict[str, Any], call_id: str = "call_1"
) -> dict[str, Any]:
    """Return the output item of a Responses-API reply that calls tool *name*.

    :class:`ScriptedHandler` renumbers the default *call_id* for every turn.
    """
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
