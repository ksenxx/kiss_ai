# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The scripted servers give generated tool-call ids only, and end their handlers at teardown.

``serve`` (the model) and ``serve_registry`` (the skills registry and its
judge) share one tracked server.  A handler thread that cannot start is
never tracked, so never joined; no test makes a thread fail to start
(that takes an exhausted process), so that branch is not covered here.
"""

from __future__ import annotations

import functools
import json
import operator
import socket
import threading
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any
from urllib.parse import urlparse

import pytest

from kiss.tests.agents.sorcar.local_model_server import (
    responses_body,
    responses_call_item,
    serve,
    text_body,
    tool_calls_body,
)
from kiss.tests.agents.sorcar.skill_registry_server import Reply, serve_registry
from kiss.tests.conftest import stops_after_stale_readiness, wait_for

_Recorded = tuple[str, list[dict[str, Any]]]
_PARTIAL_POST = b"POST /v1/chat/completions HTTP/1.0\r\nContent-Length: 9\r\n\r\n{"


def _post(url: str, body: dict) -> dict:
    request = urllib.request.Request(
        url + "/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as reply:
        answer: dict = json.loads(reply.read())
    return answer


def _call_ids(reply: dict) -> list[str]:
    return [item["call_id"] for item in reply["output"]]


def test_no_call_id_is_sent_twice_and_an_explicit_one_is_kept() -> None:
    """Ids left out get unique ids of the turn that no reply names; an explicit id
    is sent as it is once, and text and raw bytes are never rewritten."""
    default = functools.partial(responses_call_item, "a", {})
    script = [
        responses_body([default(), default()]),  # call_1 belongs to turn 4
        tool_calls_body([("a", {}), ("b", {})], 500, text="see call_1"),
        text_body("call_2"),
        # An explicit call_1, and a same-turn collision: call_4 is the turn's first id.
        responses_body([default(), default("call_1"), default("call_4"), default("call_5")]),
        responses_body([default(), default("call_1")]),  # both ids were sent a turn earlier
        b"call_1 not json",
    ]
    with serve(script) as (url, requests):
        replies = [_post(url, {"turn": n}) for n in range(1, 6)]
        raw = urllib.request.urlopen(
            urllib.request.Request(url, b"{}"), timeout=30
        ).read()
    assert _call_ids(replies[0]) == ["call_1_2", "call_1_3"]
    message = replies[1]["choices"][0]["message"]
    assert message["content"] == "see call_1"
    assert [call["id"] for call in message["tool_calls"]] == ["call_2", "call_2_2"]
    assert replies[2]["choices"][0]["message"]["content"] == "call_2"
    assert _call_ids(replies[3]) == ["call_4_2", "call_1", "call_4", "call_5"]
    assert _call_ids(replies[4]) == ["call_5_2", "call_5_3"]
    assert raw == b"call_1 not json"
    assert requests == [{"turn": n} for n in range(1, 6)] + [{}]


@contextmanager
def _judge() -> Iterator[_Recorded]:
    """The registry's judge, as ``serve`` yields the model: its URL and what it recorded."""
    with serve_registry() as registry:
        yield registry.url + "/v1", registry.judged


def _connect(url: str, sent: bytes) -> socket.socket:
    """Return a connection to the server at *url* that has sent *sent*."""
    address = urlparse(url)
    assert address.hostname and address.port
    client = socket.create_connection((address.hostname, address.port), timeout=30)
    client.sendall(sent)
    return client


def _handlers(url: str) -> int:
    """The handler threads alive for the server at *url*."""
    name = f"http-handler-{urlparse(url).port}"
    return sum(thread.name == name for thread in threading.enumerate())


def _handlers_are(url: str, count: int) -> bool:
    return _handlers(url) == count


def _late_answer(client: socket.socket, rest: bytes = b"") -> bytes:
    """What *client* reads once it sent *rest*: nothing from a server that closed it."""
    try:
        client.sendall(rest)
        return client.recv(1024)
    except OSError:
        return b""
    finally:
        client.close()


@pytest.mark.parametrize("serving", [functools.partial(serve, [text_body("ok")]), _judge])
def test_a_request_unfinished_at_teardown_is_never_recorded(
    serving: Callable[[], AbstractContextManager[_Recorded]],
) -> None:
    """A body cut short gets no answer; one finished after the teardown is not recorded."""
    with serving() as (url, recorded):
        short = _connect(url, _PARTIAL_POST)
        short.shutdown(socket.SHUT_WR)  # the client hangs up mid-body
        assert short.recv(1024) == b""  # closed without an answer
        short.close()
        client = _connect(url, _PARTIAL_POST)
        assert wait_for(functools.partial(_handlers_are, url, 1))  # reading the body
    assert _handlers(url) == 0, "the teardown left a handler behind"
    assert _late_answer(client, b'"x": 1}') == b""
    assert recorded == []


def test_a_reply_held_back_ends_with_the_registry() -> None:
    """The teardown interrupts a held reply and a request line half sent: nothing comes late."""
    release = threading.Event()
    with serve_registry() as registry:
        registry.replies["/held"] = Reply(b"{}", hold=release)
        held = _connect(registry.url, b"GET /held HTTP/1.0\r\n\r\n")
        late = _connect(registry.url, b"GET /la")
        assert wait_for(functools.partial(operator.eq, registry.paths, ["/held"]))
        assert wait_for(functools.partial(_handlers_are, registry.url, 2))
    assert _handlers(registry.url) == 0, "the held reply outlived the registry"
    release.set()
    assert _late_answer(held) == b""
    assert _late_answer(late, b"te HTTP/1.0\r\n\r\n") == b""
    assert registry.paths == ["/held"]


def test_teardown_returns_when_the_announced_connection_is_gone() -> None:
    """The teardown ends the serving loop without waiting for a new client."""
    context = serve([text_body("ok")])
    port = urlparse(context.__enter__()[0]).port
    assert port
    assert stops_after_stale_readiness(port, functools.partial(context.__exit__, None, None, None))
