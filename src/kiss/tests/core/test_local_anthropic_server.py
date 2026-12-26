# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The scripted local Messages server itself (:mod:`local_anthropic_server`).

Real clients (the SDK's Bedrock client, ``http.client``, raw sockets)
talk to a real server: a held reply on Bedrock's path, the requests a
closing server still has open, and the order concurrent requests are
recorded and billed in.
"""

from __future__ import annotations

import contextlib
import functools
import http.client
import json
import socket
import socketserver
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from anthropic.lib.bedrock import AnthropicBedrock

from kiss.tests.core import local_anthropic_server as anthropic_server
from kiss.tests.server.pause import Pause, Pauses, noted

FINISH = anthropic_server.tool_use_message("finish", {"result": "done"}, 10, "toolu_end")
PING = {
    "model": "claude-haiku-5-5", "max_tokens": 1,
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "x" * 6000, "cache_control": {"type": "ephemeral"}},
    ]}],
}


def _post(url: str, body: dict[str, Any]) -> http.client.HTTPResponse:
    """POST *body* to the Messages path of the server on *url* and return its response."""
    host, port = url.removeprefix("http://").split(":")
    connection = http.client.HTTPConnection(host, int(port), timeout=10)
    connection.request("POST", "/v1/messages", json.dumps(body))
    return connection.getresponse()


def test_a_held_reply_on_bedrock_is_framed_like_bedrock() -> None:
    hold = threading.Event()
    with anthropic_server.serve([{**FINISH, "hold": hold}]) as (url, _requests):
        client = AnthropicBedrock(
            aws_access_key="key", aws_secret_key="secret", aws_region="us-east-1", base_url=url,
            max_retries=0,
        )
        try:
            stream = client.messages.create(
                model="us.anthropic.claude-haiku-5-5", max_tokens=8, stream=True,
                messages=[{"role": "user", "content": "Finish now."}],
            )
            events = iter(stream)
            # The start arrives before the model is let go.
            assert next(events).type == "message_start"
        finally:
            hold.set()
        rest = list(events)
    calls = [e.content_block for e in rest if e.type == "content_block_start"]
    assert [getattr(call, "name", None) for call in calls] == ["finish"]
    assert rest[-1].type == "message_stop"


def test_closing_ends_the_requests_still_open() -> None:
    hold = threading.Event()
    with anthropic_server.serve([{**FINISH, "hold": hold}]) as (url, requests):
        host, port = url.removeprefix("http://").split(":")
        # A request whose body never comes, then a reply the model holds.
        unfinished = socket.create_connection((host, int(port)), timeout=10)
        unfinished.sendall(b"POST /v1/messages HTTP/1.0\r\nContent-Length: 2\r\n\r\n{")
        held = _post(url, {**PING, "stream": True})
        assert held.readline().startswith(b"event: message_start")
        # The server took the first connection before the second (in the
        # order they came), so both have a request thread when it closes.
    assert len(requests) == 1
    # The held reply ends with the server instead of a minute later.
    held.read()
    # The first request is no longer read: its body completes into nothing.
    try:
        unfinished.sendall(b"}")
        assert unfinished.recv(1024) == b""
    except ConnectionError:
        pass
    finally:
        unfinished.close()
    assert len(requests) == 1


def _closing_on(port: int, frame_locals: dict[str, Any]) -> bool:
    """Match the server on *port* closing a connection: a *matching* of ``Pause``."""
    server = frame_locals["self"]
    return isinstance(server, anthropic_server._Server) and server.server_address[1] == port


def test_closing_waits_for_a_connection_still_being_closed() -> None:
    stack = contextlib.ExitStack()
    closer = threading.Thread(target=stack.close, daemon=True)
    try:
        url, _requests = stack.enter_context(anthropic_server.serve([FINISH]))
        closing_on = functools.partial(_closing_on, int(url.rpartition(":")[2]))
        closing = Pause(socketserver.TCPServer.close_request.__code__, closing_on)
        stopping = threading.Event()
        server_close = anthropic_server._Server.server_close.__code__
        with Pauses(closing, Pause(server_close, functools.partial(noted, stopping))):
            assert _read_post(url, PING)[0] == 200
            assert closing.paused.wait(10), "the answered connection was never closed"
            closer.start()
            assert stopping.wait(10), "the server never closed"
            closer.join(0.5)
            # The server does not stop while a connection is still being closed.
            assert closer.is_alive()
        closer.join(10)
        assert not closer.is_alive()
    finally:
        stack.close()


def _read_post(url: str, body: dict[str, Any]) -> tuple[int, bytes]:
    response = _post(url, body)
    return response.status, response.read()


def _any_thread(_frame_locals: dict[str, Any]) -> bool:
    """Match every thread: a *matching* of ``Pause``."""
    return True


def test_a_request_is_recorded_once_it_is_billed() -> None:
    clear_tool_uses = anthropic_server.provider.clear_tool_uses.__code__
    with (
        anthropic_server.serve([FINISH], as_provider=True) as (url, requests),
        ThreadPoolExecutor(2) as pool,
        Pause(clear_tool_uses, _any_thread) as clearing,
    ):
        stream = pool.submit(_read_post, url, {**PING, "stream": True})
        try:
            assert clearing.paused.wait(10), "the stream was never prepared"
            # The stream has its turn but no bill yet: it is not recorded.
            assert requests == []
            ping = pool.submit(_read_post, url, PING)
            # The ping is billed after the stream, so it waits for it.
            with pytest.raises(TimeoutError):
                ping.result(0.5)
        finally:
            clearing.release()
        assert stream.result(10)[0] == ping.result(10)[0] == 200
    # The stream recorded first wrote the prefix; the ping read it.
    assert [bool(request.get("stream")) for request in requests] == [True, False]
    written = [request["_usage"]["cache_creation_input_tokens"] for request in requests]
    read = [request["_usage"]["cache_read_input_tokens"] for request in requests]
    assert written[0] > 0 and written[1] == 0
    assert read == [0, written[0]]
