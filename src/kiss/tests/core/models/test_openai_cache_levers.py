# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the prompt-cache levers on the OpenAI-compatible transports.

Real adapters, built by the model factory, and real ``KISSAgent`` runs talk
to local HTTP servers (``local_model_server`` and, where a reply has to
hang or stream, ``openai_sse_harness``); every assertion is on a request
body a server received or on what the agent billed.  The levers are the
``Config.cache_*`` switches of ``KISS_CACHE_LEVERS``:

* ``prefix``: the system prompt of a Claude model through OpenRouter and of
  GPT-5.6 and later travels in a leading message whose shared parts end in
  a cache breakpoint; DeepSeek, Grok, Kimi and GLM through OpenRouter get a
  ``prompt_cache_key``.
* ``pings``: a Claude model through OpenRouter re-sends its last request
  while a long tool call runs.
* ``ttl``: the breakpoints ask OpenAI's own endpoint for twelve hours.
* ``stub``: old tool calls are cleared rarely and in bulk.

Which model gets which request was measured against the providers on
2026-12-06; the docstrings of the code under test name the numbers and their
evidence files (``_system_prompt_message``, ``_prompt_cache_key``,
``keep_prompt_cache_warm``, ``clears_tool_uses_in_bulk``), which are in
``reports/2026-12-06-prompt-cache-levers/evidence.tar.gz``.

The levers ask where a request goes and what the catalog calls its model
(``OpenAICompatibleBase._cache_route``).  So the local server of a test
stands in for every destination (:func:`_routed_to`): as the HTTP proxy of
the test it receives what an adapter sends to ``openrouter.ai``, to
``api.openai.com``, to Amazon Bedrock's runtime endpoint or to a gateway of
the user's own.  No code is replaced.

A keep-alive ping whose worker the abort finds before any socket exists is
held where a resolver that does not answer holds it, at the entry of
``socket.getaddrinfo`` (``kiss.tests.server.pause.Pause``, a
``sys.monitoring`` hook: no code is replaced).
"""

from __future__ import annotations

import hashlib
import json
import logging
import socket
import threading
import time
from collections import UserDict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from functools import partial
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit

import pytest
from openai.types.responses import EasyInputMessage, ResponseInputText
from openai.types.shared import Reasoning

from kiss.core import prompt_cache_keepalive as keepalive
from kiss.core import stop_signal
from kiss.core.config import DEFAULT_CONFIG
from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import KISSError
from kiss.core.models import openai_compatible_model2 as responses_adapter
from kiss.core.models.bedrock_openai_model import BASE_URL_ENV_VAR
from kiss.core.models.model import (
    SYSTEM_CACHE_BREAK,
    hand_off_conversation,
    openrouter_provider,
)
from kiss.core.models.model_info import calculate_cost, model
from kiss.server.json_printer import JsonPrinter
from kiss.tests.agents.sorcar.local_model_server import (
    PingAnsweringHandler,
    ScriptedHandler,
    responses_body,
    responses_call_item,
    responses_text_item,
    serve,
    text_body,
)
from kiss.tests.conftest import wait_for
from kiss.tests.core.models.openai_sse_harness import (
    Reply,
    Request,
    ScriptedOpenAIServer,
    responses_event,
)
from kiss.tests.core.models.test_abortable_network_backend import _to_port
from kiss.tests.core.models.test_bedrock_claude import _set_aws
from kiss.tests.core.models.test_openai_compatible_model2 import (
    _echo,
    _tool_call_stream_sse_body,
)
from kiss.tests.server.pause import Pause, any_call

CLAUDE = "openrouter/anthropic/claude-haiku-5.5"
OLD_CLAUDE = "openrouter/anthropic/claude-haiku-4.5"  # thinks within a token budget
GPT_VIA_OPENROUTER = "openrouter/openai/gpt-6-luna"
GPT = "gpt-6-luna"
GPT_ON_BEDROCK = "bedrock/us.openai.gpt-6-luna"
GROK = "openrouter/x-ai/grok-4.3"
QWEN = "openrouter/qwen/qwen3.7-flash"

# Where an adapter sends its requests; the local server answers for each (:func:`_routed_to`).
OPENROUTER = "http://openrouter.ai/api/v1"
OPENAI = "http://api.openai.com/v1"
# What ``AWS_BEDROCK_BASE_URL`` names for a ``bedrock/`` model: the runtime
# endpoint itself, or a gateway of the user's own in front of it.
BEDROCK = "http://bedrock-runtime.us-east-1.amazonaws.com/openai/v1"
BEDROCK_GATEWAY = "http://gateway.example/openai/v1"
CUSTOM = "http://gateway.example/v1"  # a gateway of the user's own
# The same gateway under a path that names OpenAI's host.
LOOKALIKE = "http://gateway.example/not-api.openai.com-compatible/v1"

A = "You are a careful agent.\n"
B = "The user wants short answers.\n"
C = "This project uses tabs.\n"
D = "The team reviews on Fridays.\n"
TAIL = "- Work dir: /tmp/x\n- PID: 1"
BREAK = SYSTEM_CACHE_BREAK
TWO_PART_PROMPT = A + BREAK + B + BREAK + TAIL

USER_MESSAGE = {"role": "user", "content": [{"type": "input_text", "text": "hi"}]}
IMAGE = {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
OK_REPLY = responses_body([responses_text_item("ok")])
FINISH_STEP = responses_body(
    [responses_call_item("finish", {"result": "done"})], input_tokens=21_000, output_tokens=20
)
# A ping's reply is cut at its one output token; 19,900 of its 20,000 input
# tokens were read from the cache.
WARM_PING = responses_body(
    [], input_tokens=20_000, output_tokens=1, cached_tokens=19_900, status="incomplete"
)
COLD_PING = responses_body([], input_tokens=20_000, output_tokens=1, status="incomplete")
WRITING_PING = responses_body(
    [],
    input_tokens=20_000,
    output_tokens=1,
    cached_tokens=12_000,
    cache_write_tokens=7_900,
    status="incomplete",
)
# The upstream failed after it had read the prompt, which is billed.
UPSTREAM_FAILED = {"code": "server_error", "message": "upstream failed"}
FAILED_PING = json.dumps(
    {**json.loads(WARM_PING), "status": "failed", "error": UPSTREAM_FAILED}
).encode()


class _SlowTool:
    """How the running ``slow_tool`` call ends; :func:`_run_agent` sets it for each run.

    The call waits for ``pings`` keep-alive pings to reach the server (each
    note on ``arrived``, at most 30 s apiece), then runs ``quiet`` seconds
    more, the window in which a test that claims no (further) ping comes
    would see one.
    """

    pings = 0
    quiet = 0.0
    arrived = threading.Semaphore(0)


def slow_tool(timeout_seconds: int) -> str:
    """Run until the pings :class:`_SlowTool` names came, standing in for a long build.

    Args:
        timeout_seconds: Declared timeout; only its size matters to the keep-alive.
    """
    for _ in range(_SlowTool.pings):
        if not _SlowTool.arrived.acquire(timeout=30):
            break
    time.sleep(_SlowTool.quiet)
    return f"slept with timeout {timeout_seconds}"


def _marked(text: str, **lifetime: str) -> dict[str, Any]:
    """A block of the leading message that ends in an explicit cache breakpoint."""
    return {
        "type": "input_text",
        "text": text,
        "prompt_cache_breakpoint": {"mode": "explicit", **lifetime},
    }


def _plain(text: str) -> dict[str, Any]:
    """A block of the leading message without a breakpoint."""
    return {"type": "input_text", "text": text}


def _set_levers(
    monkeypatch: pytest.MonkeyPatch,
    order: bool = True,
    prefix: bool = True,
    pings: bool = True,
    ttl: bool = False,
    stub: bool = False,
) -> None:
    """Switch the levers this module depends on, whatever ``KISS_CACHE_LEVERS`` says."""
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_prompt_order", order)
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_prefix_breakpoint", prefix)
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_gateway_pings", pings)
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_long_prefix", ttl)
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_bulk_stubbing", stub)


@pytest.fixture(autouse=True)
def _default_levers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test starts from the shipped defaults: ``order``, ``prefix`` and ``pings`` on."""
    _set_levers(monkeypatch)


@contextmanager
def _routed_to(url: str, bedrock: str = BEDROCK) -> Iterator[None]:
    """Make the local server at *url* every destination of the block's adapters.

    The server becomes the HTTP proxy of the environment, so a request for
    ``http://openrouter.ai``, ``http://api.openai.com``,
    ``http://gateway.example`` or Amazon Bedrock's runtime endpoint arrives
    there.  A ``bedrock/`` model sends to *bedrock* with a bearer token.
    """
    with pytest.MonkeyPatch.context() as patch:
        for name in ("HTTP_PROXY", "http_proxy"):
            patch.setenv(name, url.removesuffix("/v1"))
        for name in ("NO_PROXY", "no_proxy"):
            patch.setenv(name, "127.0.0.1,localhost")
        patch.setenv(BASE_URL_ENV_VAR, bedrock)
        _set_aws(patch, AWS_BEARER_TOKEN_BEDROCK="bedrock-key")
        yield


@contextmanager
def _serve(
    script: list[bytes], handler: type[ScriptedHandler] = ScriptedHandler, bedrock: str = BEDROCK
) -> Iterator[list[dict[str, Any]]]:
    """Serve *script* as every destination (:func:`_routed_to`); yield the bodies received."""
    with serve(script, handler) as (url, requests), _routed_to(url, bedrock):
        yield requests


def _build(route: str, model_name: str, system: str = "", **config: Any) -> Any:
    """Build *model_name* through the factory, on the Responses transport of *route*.

    Args:
        route: The base URL the requests go to; for ``BEDROCK`` and
            ``BEDROCK_GATEWAY`` the factory derives it from the
            ``bedrock/`` name and the environment.
        model_name: The model to build.
        system: Its system instruction.
        **config: More of the model config.
    """
    endpoint: dict[str, Any] = {}
    if route not in (BEDROCK, BEDROCK_GATEWAY):
        endpoint = {"base_url": route, "api_key": "local", "use_responses_api": True}
    return model(model_name, model_config={**endpoint, "system_instruction": system, **config})


def _first_body(route: str, model_name: str, system: str, **config: Any) -> dict[str, Any]:
    """Return the body of the first request of a task on *model_name*, sent to *route*."""
    # Only Bedrock's own adapter reads the endpoint the environment names.
    with _serve([OK_REPLY], bedrock=route) as requests:
        adapter = _build(route, model_name, system, **config)
        adapter.initialize("hi")
        adapter.generate()
    return requests[0]


# --------------------------------------------------------------------------
# Lever ``prefix``: the leading message
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("system", "blocks"),
    [
        pytest.param("Plain prompt.", [_marked("Plain prompt.")], id="no marker"),
        pytest.param(A + BREAK + TAIL, [_marked(A), _plain(TAIL)], id="one marker"),
        pytest.param(TWO_PART_PROMPT, [_marked(A), _marked(B), _plain(TAIL)], id="two markers"),
        pytest.param(
            A + BREAK + B + BREAK + C + BREAK + TAIL,
            [_marked(A), _marked(B + C), _plain(TAIL)],
            id="three markers",
        ),
        pytest.param(
            A + BREAK + B + BREAK + C + BREAK + D + BREAK + TAIL,
            [_marked(A), _marked(B + C + D), _plain(TAIL)],
            id="four markers",
        ),
        # White space alone carries no breakpoint: it leads the part after it.
        pytest.param(
            A + BREAK + " \n" + BREAK + TAIL,
            [_marked(A), _plain(" \n" + TAIL)],
            id="blank shared part",
        ),
        pytest.param(
            " \n" + BREAK + B + BREAK + TAIL,
            [_marked(" \n" + B), _plain(TAIL)],
            id="blank first part",
        ),
        pytest.param(
            A + BREAK + "Say ice" + BREAK + " " + BREAK + "cream." + BREAK + TAIL,
            [_marked(A), _marked("Say ice cream."), _plain(TAIL)],
            id="blank part between two words",
        ),
        pytest.param(A + BREAK + B + BREAK, [_marked(A), _marked(B)], id="empty tail"),
        pytest.param(A + BREAK + "  ", [_marked(A)], id="blank tail"),
    ],
)
def test_shared_parts_of_the_system_prompt_end_in_a_breakpoint(
    system: str, blocks: list[dict[str, Any]]
) -> None:
    body = _first_body(OPENROUTER, CLAUDE, system)
    assert "instructions" not in body
    assert body["input"][0] == {"role": "system", "content": blocks}
    # A Claude request with explicit breakpoints marks its conversation too.
    assert body["input"][1:] == [{"role": "user", "content": [_marked("hi")]}]
    assert body["cache_control"] == {"type": "ephemeral"}


def test_a_blank_system_prompt_is_sent_as_before_the_lever() -> None:
    assert _first_body(OPENROUTER, CLAUDE, " " + BREAK + " \n", reasoning_effort="low") == {
        "model": "anthropic/claude-haiku-5.5",
        "instructions": "  \n",
        "input": [USER_MESSAGE],
        "reasoning": {"effort": "low", "summary": "auto"},
        "cache_control": {"type": "ephemeral"},
    }


def test_gpt_takes_the_prompt_as_a_developer_message() -> None:
    blocks = [_marked(A), _marked(B), _plain(TAIL)]
    expected = [{"role": "developer", "content": blocks}, USER_MESSAGE]
    via_gateway = _first_body(OPENROUTER, GPT_VIA_OPENROUTER, TWO_PART_PROMPT)
    assert via_gateway["input"] == expected
    assert "instructions" not in via_gateway and "cache_control" not in via_gateway
    for name in (GPT, "gpt-6.2-sol"):
        assert _first_body(OPENAI, name, TWO_PART_PROMPT)["input"] == expected
    # Amazon Bedrock documents the same breakpoint for GPT-5.6 and later.
    assert _first_body(BEDROCK, GPT_ON_BEDROCK, TWO_PART_PROMPT)["input"] == expected


def test_twelve_hours_are_asked_of_openai_only(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_levers(monkeypatch, ttl=True)
    long_lived = [_marked(A, ttl="12h"), _marked(B, ttl="12h"), _plain(TAIL)]
    direct = _first_body(OPENAI, GPT, TWO_PART_PROMPT)
    assert direct["input"][0] == {"role": "developer", "content": long_lived}
    # Amazon Bedrock answers the lifetime with HTTP 400 (as OpenRouter's upstream,
    # evidence/B/route_matrix_gpt6luna_ttl_amazon-bedrock.out), and the gateway
    # drops it on the way to Claude.
    short_lived = [_marked(A), _marked(B), _plain(TAIL)]
    for route, name in (
        (OPENROUTER, GPT_VIA_OPENROUTER),
        (OPENROUTER, CLAUDE),
        (BEDROCK, GPT_ON_BEDROCK),
    ):
        assert _first_body(route, name, TWO_PART_PROMPT)["input"][0]["content"] == short_lived


@pytest.mark.parametrize(
    ("route", "model_name", "config"),
    [
        pytest.param(OPENROUTER, "openrouter/openai/gpt-5.5", {}, id="GPT below 5.6"),
        pytest.param(OPENAI, "gpt-5.5", {}, id="GPT below 5.6 on OpenAI's endpoint"),
        pytest.param(OPENROUTER, CLAUDE, {"enable_cache": False}, id="Claude, cache off"),
        pytest.param(OPENROUTER, GPT_VIA_OPENROUTER, {"enable_cache": False}, id="GPT, cache off"),
        pytest.param(OPENROUTER, QWEN, {}, id="Qwen"),
        pytest.param(OPENROUTER, "openrouter/google/gemini-2.5-flash-lite", {}, id="Gemini"),
    ],
)
def test_models_without_breakpoints_keep_instructions(
    route: str, model_name: str, config: dict[str, Any]
) -> None:
    body = _first_body(route, model_name, TWO_PART_PROMPT, **config)
    assert body["instructions"] == A + B + TAIL
    assert body["input"] == [USER_MESSAGE]
    assert "prompt_cache_breakpoint" not in json.dumps(body)
    assert "prompt_cache_key" not in body


def _request_of_before(sent_as: str, **extra: Any) -> dict[str, Any]:
    """The first request of a task on ``TWO_PART_PROMPT`` as the code before the levers sent it."""
    return {
        "model": sent_as,
        "instructions": A + B + TAIL,
        "input": [USER_MESSAGE],
        "reasoning": {"effort": "low", "summary": "auto"},
        **extra,
    }


# The top-level breakpoint of a Claude model's OpenRouter name, which is older than the levers.
_CACHE_CONTROL = {"cache_control": {"type": "ephemeral"}}


@pytest.mark.parametrize(
    ("route", "model_name", "body"),
    [
        pytest.param(
            OPENROUTER,
            CLAUDE,
            _request_of_before("anthropic/claude-haiku-5.5", **_CACHE_CONTROL),
            id="Claude through OpenRouter",
        ),
        pytest.param(
            OPENROUTER,
            GPT_VIA_OPENROUTER,
            _request_of_before("openai/gpt-6-luna"),
            id="GPT through OpenRouter",
        ),
        pytest.param(
            OPENROUTER, GROK, _request_of_before("x-ai/grok-4.3"), id="Grok through OpenRouter"
        ),
        pytest.param(OPENAI, GPT, _request_of_before(GPT), id="GPT on OpenAI's endpoint"),
        pytest.param(
            BEDROCK,
            GPT_ON_BEDROCK,
            _request_of_before("us.openai.gpt-6-luna"),
            id="GPT on Amazon Bedrock",
        ),
    ],
)
def test_every_lever_off_sends_the_request_of_before(
    monkeypatch: pytest.MonkeyPatch, route: str, model_name: str, body: dict[str, Any]
) -> None:
    _set_levers(monkeypatch, order=False, prefix=False, pings=False)
    assert _first_body(route, model_name, TWO_PART_PROMPT, reasoning_effort="low") == body


@pytest.mark.parametrize(
    ("route", "model_name", "body"),
    [
        pytest.param(
            CUSTOM,
            CLAUDE,
            _request_of_before("anthropic/claude-haiku-5.5", **_CACHE_CONTROL),
            id="Claude's OpenRouter name",
        ),
        pytest.param(
            CUSTOM,
            GPT_VIA_OPENROUTER,
            _request_of_before("openai/gpt-6-luna"),
            id="GPT's OpenRouter name",
        ),
        pytest.param(
            CUSTOM, GROK, _request_of_before("x-ai/grok-4.3"), id="Grok's OpenRouter name"
        ),
        pytest.param(
            CUSTOM, GPT_ON_BEDROCK, _request_of_before(GPT_ON_BEDROCK), id="GPT's Bedrock name"
        ),
        pytest.param(
            BEDROCK_GATEWAY,
            GPT_ON_BEDROCK,
            _request_of_before("us.openai.gpt-6-luna"),
            id="Bedrock's adapter behind a gateway",
        ),
        pytest.param(CUSTOM, GPT, _request_of_before(GPT), id="bare GPT name"),
        pytest.param(LOOKALIKE, GPT, _request_of_before(GPT), id="a path that names OpenAI's host"),
    ],
)
def test_a_custom_gateway_gets_the_request_of_before(
    route: str, model_name: str, body: dict[str, Any]
) -> None:
    """The levers are on: a route prefix in a model's name does not say where its requests go."""
    assert _first_body(route, model_name, TWO_PART_PROMPT, reasoning_effort="low") == body


def _assert_on_no_route(adapter: Any, before: dict[str, Any]) -> None:
    """Assert that no lever acts on *adapter*: the request of before, no ping, no bulk clearing."""
    with _serve([OK_REPLY]) as requests:
        adapter.initialize("hi")
        adapter.generate()
        assert adapter.keep_prompt_cache_warm({}) is None
    assert requests == [before]
    assert adapter.clears_tool_uses_in_bulk() is False


_OWN = "The caller's own."


@pytest.mark.parametrize(
    ("config", "sent"),
    [
        # The SDK merges the extra body into the request last.
        pytest.param({"extra_body": {"instructions": _OWN}}, {"instructions": _OWN}, id="prompt"),
        pytest.param({"extra_body": {"input": _OWN}}, {"input": _OWN}, id="input"),
        pytest.param({"extra_body": {"model": "qwen/q"}}, {"model": "qwen/q"}, id="model"),
        # Beside a system instruction, ``instructions`` of the model config were replaced by it.
        pytest.param({"instructions": _OWN}, {}, id="prompt in the model config"),
    ],
)
def test_a_caller_who_names_what_is_sent_is_on_no_route(
    monkeypatch: pytest.MonkeyPatch, config: dict[str, Any], sent: dict[str, str]
) -> None:
    """His field would replace the adapter's, or travel beside it: the request of before."""
    _set_levers(monkeypatch, stub=True)
    for route, model_name, before in (
        (OPENROUTER, CLAUDE, _request_of_before("anthropic/claude-haiku-5.5", **_CACHE_CONTROL)),
        (OPENAI, GPT, _request_of_before(GPT)),
        (OPENROUTER, GROK, _request_of_before("x-ai/grok-4.3")),
    ):
        adapter = _build(route, model_name, TWO_PART_PROMPT, reasoning_effort="low", **config)
        _assert_on_no_route(adapter, {**before, **sent})


class _ListKeyed(Mapping[str, str]):
    """A mapping whose ``keys()`` is a list, as the headers object of a web framework has it."""

    def __init__(self, **items: str) -> None:
        self._items = items

    def __getitem__(self, key: str) -> str:
        return self._items[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def keys(self) -> list[str]:  # type: ignore[override]
        return list(self._items)


@pytest.mark.parametrize("levers_on", [True, False])
@pytest.mark.parametrize(
    "extra_body",
    [UserDict(instructions=_OWN), _ListKeyed(instructions=_OWN)],
    ids=["a UserDict", "keys() as a list"],
)
def test_an_extra_body_of_any_mapping_type_is_the_callers(
    monkeypatch: pytest.MonkeyPatch, extra_body: Mapping[str, str], levers_on: bool
) -> None:
    """The SDK merges every mapping, not a ``dict`` alone; with the levers off none is looked at."""
    _set_levers(monkeypatch, order=levers_on, prefix=levers_on, pings=levers_on, stub=levers_on)
    adapter = _build(OPENAI, GPT, TWO_PART_PROMPT, reasoning_effort="low", extra_body=extra_body)
    _assert_on_no_route(adapter, {**_request_of_before(GPT), "instructions": _OWN})


@pytest.mark.parametrize("use_responses_api", [True, False], ids=["Responses", "Chat Completions"])
@pytest.mark.parametrize("as_mapping", [dict, UserDict, MappingProxyType])
def test_a_claude_models_cache_marker_joins_an_extra_body_of_any_mapping_type(
    as_mapping: Any, use_responses_api: bool
) -> None:
    """The top-level marker of a Claude model on OpenRouter keeps the caller's extra body.

    Only a ``dict`` was copied: any other mapping was replaced by the
    marker alone, which dropped the provider routing the caller asked for.
    """
    routing = {"provider": {"only": ["example"]}}
    with _serve([OK_REPLY if use_responses_api else text_body("ok")]) as requests:
        adapter = _build(
            OPENROUTER,
            CLAUDE,
            use_responses_api=use_responses_api,
            extra_body=as_mapping(routing),
        )
        adapter.initialize("hi")
        adapter.generate()
    assert requests[0]["provider"] == routing["provider"]
    assert requests[0]["cache_control"] == _CACHE_CONTROL["cache_control"]


def test_a_callers_instructions_stay_beside_a_handed_over_prompt() -> None:
    """Where the conversation held the system prompt, the request of before sent his beside it."""
    system = {"role": "system", "content": A + B + TAIL}
    with _serve([OK_REPLY]) as requests:
        adapter = _build(OPENAI, GPT, TWO_PART_PROMPT, reasoning_effort="low", instructions=_OWN)
        adapter.initialize("hi")
        adapter.conversation.insert(0, system)
        adapter.generate()
    before = {**_request_of_before(GPT), "instructions": _OWN}
    assert requests == [{**before, "input": [system, USER_MESSAGE]}]


_OWN_MARK = {"role": "user", "content": [_marked("Mine.")]}
_OWN_SDK_PART = ResponseInputText(**_marked("Mine."))


@pytest.mark.parametrize(
    "own",
    [
        _OWN_MARK,
        {"role": "user", "content": [_OWN_SDK_PART]},
        EasyInputMessage(role="user", content=[_OWN_SDK_PART]),
    ],
    ids=["dicts", "a part of the SDK's type", "a message of the SDK's type"],
)
def test_a_breakpoint_of_the_callers_own_keeps_the_request_of_before(own: Any) -> None:
    """A request may carry four breakpoints: a caller who places his own gets none added."""
    with _serve([OK_REPLY]) as requests:
        adapter = _build(OPENROUTER, CLAUDE, TWO_PART_PROMPT, reasoning_effort="low")
        adapter.initialize("hi")
        adapter.conversation.append(own)
        adapter.generate()
    before = _request_of_before("anthropic/claude-haiku-5.5", **_CACHE_CONTROL)
    assert requests == [{**before, "input": [USER_MESSAGE, _OWN_MARK]}]


@pytest.mark.parametrize(
    "upstream_id", ["anthropic/claude-haiku-5.5", "openai/gpt-6-luna", "x-ai/grok-4.3"]
)
def test_an_adapter_named_by_its_upstream_id_is_on_no_route(
    monkeypatch: pytest.MonkeyPatch, upstream_id: str
) -> None:
    """How the cache is asked for and what a write costs go by the catalog's name: no lever acts."""
    _set_levers(monkeypatch, stub=True)
    config = {"system_instruction": TWO_PART_PROMPT, "reasoning_effort": "low"}
    adapter = responses_adapter.OpenAICompatibleModel2(
        upstream_id, OPENROUTER, "local", model_config=config
    )
    _assert_on_no_route(adapter, _request_of_before(upstream_id))


# --------------------------------------------------------------------------
# Lever ``prefix``: the cache key of the families without breakpoints
# --------------------------------------------------------------------------


def _key_of(shared_part: str) -> str:
    return hashlib.sha256(shared_part.encode()).hexdigest()[:32]


@pytest.mark.parametrize(
    "model_name",
    [
        GROK,
        "openrouter/deepseek/deepseek-v4.1-flash",
        "openrouter/moonshotai/kimi-k3",
        "openrouter/z-ai/glm-5.2",
    ],
)
def test_tasks_that_share_a_prompt_share_a_cache_key(model_name: str) -> None:
    first = _first_body(OPENROUTER, model_name, TWO_PART_PROMPT)
    other_task = _first_body(OPENROUTER, model_name, A + BREAK + "- Work dir: /tmp/y\n- PID: 2")
    assert first["prompt_cache_key"] == other_task["prompt_cache_key"] == _key_of(A)
    assert first["instructions"] == A + B + TAIL
    assert first["input"] == [USER_MESSAGE]
    # Without a marker the whole prompt is the shared part.
    plain = _first_body(OPENROUTER, model_name, "Plain prompt.")
    assert plain["prompt_cache_key"] == _key_of("Plain prompt.")


def test_the_cache_key_is_left_out_where_it_names_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "prompt_cache_key" not in _first_body(OPENROUTER, GROK, "")
    assert "prompt_cache_key" not in _first_body(OPENROUTER, GROK, " \n" + BREAK + TAIL)
    without_cache = _first_body(OPENROUTER, GROK, TWO_PART_PROMPT, enable_cache=False)
    assert "prompt_cache_key" not in without_cache
    # The same family on an endpoint of its own was not measured.
    assert "prompt_cache_key" not in _first_body(CUSTOM, "grok-4.3", TWO_PART_PROMPT)
    # A caller's own key stays; the SDK appends what only his extra body names, as before.
    own = _first_body(OPENROUTER, GROK, TWO_PART_PROMPT, prompt_cache_key="mine")
    assert own["prompt_cache_key"] == "mine"
    own = _first_body(OPENROUTER, GROK, TWO_PART_PROMPT, extra_body={"prompt_cache_key": "mine"})
    assert list(own.items())[-1] == ("prompt_cache_key", "mine")
    _set_levers(monkeypatch, prefix=False)
    assert "prompt_cache_key" not in _first_body(OPENROUTER, GROK, TWO_PART_PROMPT)


# --------------------------------------------------------------------------
# Lever ``prefix``: one copy of the prompt, none in the stored conversation
# --------------------------------------------------------------------------


def _tool_round_trip(adapter: Any) -> None:
    """Run one ``echo`` tool call on *adapter* and store its result."""
    adapter.initialize("Echo hi.")
    calls, _text, _response = adapter.generate_and_process_with_tools({"echo": _echo})
    adapter.add_function_results_to_conversation_and_return(
        [(call["name"], {"result": _echo(**call["arguments"])}) for call in calls]
    )


def test_the_leading_message_is_not_stored_and_a_handoff_sends_one_prompt() -> None:
    echo_step = responses_body([responses_call_item("echo", {"text": "hi"})])
    with _serve([echo_step, OK_REPLY, text_body("ok")]) as requests:
        old = _build(OPENROUTER, CLAUDE, TWO_PART_PROMPT)
        _tool_round_trip(old)
        old.generate_and_process_with_tools({"echo": _echo})
        assert [request["input"][0]["role"] for request in requests] == ["system", "system"]
        # The second request moved the conversation's breakpoint to the tool result.
        assert requests[1]["input"][1] == {
            "role": "user",
            "content": [{"type": "input_text", "text": "Echo hi."}],
        }
        assert requests[1]["input"][-1]["output"] == [_marked("hi")]
        stored = json.dumps(old.conversation)
        assert "prompt_cache_breakpoint" not in stored and A.strip() not in stored
        # A model switch mid-task: a Chat Completions adapter takes the conversation over.
        new = _build(OPENROUTER, QWEN, TWO_PART_PROMPT, use_responses_api=False)
        new.initialize("unused")
        hand_off_conversation(old, new)
        new.generate()
    messages = requests[2]["messages"]
    assert [message["role"] for message in messages].count("system") == 1
    assert json.dumps(messages).count(A.strip()) == 1
    assert "prompt_cache_breakpoint" not in json.dumps(messages)


@pytest.mark.parametrize("prefix", [True, False])
@pytest.mark.parametrize(
    ("stored", "replaceable"),
    [
        pytest.param(A + B + TAIL, True, id="a string"),
        pytest.param([_plain(A + B), _plain(TAIL)], True, id="text parts"),
        # Replacing an item that holds more than the prompt would drop the rest of it.
        pytest.param([_plain(A + B + TAIL), IMAGE], False, id="text and an image"),
    ],
)
def test_a_prompt_already_in_the_conversation_is_sent_once(
    monkeypatch: pytest.MonkeyPatch,
    prefix: bool,
    stored: str | list[dict[str, Any]],
    replaceable: bool,
) -> None:
    """A conversation taken over from a Chat Completions model starts with the prompt."""
    _set_levers(monkeypatch, prefix=prefix)
    with _serve([OK_REPLY]) as requests:
        adapter = _build(OPENROUTER, CLAUDE, TWO_PART_PROMPT)
        adapter.initialize("hi")
        adapter.conversation.insert(0, {"role": "system", "content": stored})
        adapter.generate()
    body = requests[0]
    assert json.dumps(body).count(A.strip()) == 1
    assert "instructions" not in body
    if prefix and replaceable:
        assert body["input"][0]["content"] == [_marked(A), _marked(B), _plain(TAIL)]
        assert body["input"][1:] == [{"role": "user", "content": [_marked("hi")]}]
    else:
        assert body["input"] == [{"role": "system", "content": stored}, USER_MESSAGE]


def test_the_conversation_breakpoint_goes_on_the_last_text_of_the_user() -> None:
    """Texts after the last one that can carry a breakpoint stay as they are."""
    blank_result = {"type": "function_call_output", "call_id": "c1", "output": " "}
    with _serve([OK_REPLY]) as requests:
        adapter = _build(OPENROUTER, CLAUDE, TWO_PART_PROMPT)
        adapter.initialize("hi")
        adapter.conversation.append({"role": "user", "content": "A handed-over text."})
        adapter.conversation.append(
            {"type": "function_call", "call_id": "c1", "name": "echo", "arguments": "{}"}
        )
        adapter.conversation.append(blank_result)
        adapter.conversation.append({"role": "user", "content": [IMAGE]})
        # An item a caller kept as the SDK's object passes through as it is.
        adapter.conversation.append(EasyInputMessage(role="assistant", content="Noted."))
        adapter.generate()
    sent = requests[0]["input"]
    assert sent[1] == USER_MESSAGE
    assert sent[2] == {"role": "user", "content": [_marked("A handed-over text.")]}
    assert sent[4] == blank_result and sent[5]["content"] == [IMAGE]
    assert sent[6]["content"] == "Noted."
    assert json.dumps(sent[1:]).count("prompt_cache_breakpoint") == 1


def test_a_conversation_without_user_text_gets_no_breakpoint() -> None:
    with _serve([OK_REPLY]) as requests:
        adapter = _build(OPENROUTER, CLAUDE, TWO_PART_PROMPT)
        adapter.initialize("hi")
        adapter.conversation[:] = [{"role": "user", "content": [IMAGE]}]
        adapter.generate()
    assert requests[0]["input"][1:] == [{"role": "user", "content": [IMAGE]}]


# --------------------------------------------------------------------------
# Lever ``pings``
# --------------------------------------------------------------------------


def _slow_step(call_id: str = "call_1") -> bytes:
    return responses_body(
        [responses_call_item("slow_tool", {"timeout_seconds": 600}, call_id)],
        input_tokens=20_000,
        output_tokens=50,
    )


class _NotedPings(list[dict[str, Any]]):
    """The pings a :class:`PingAnsweringHandler` records, each noted to ``slow_tool``."""

    def append(self, ping: dict[str, Any]) -> None:
        """Record *ping* and let the running ``slow_tool`` count it."""
        super().append(ping)
        _SlowTool.arrived.release()


def _ping_handler(ping_body: bytes) -> type[PingAnsweringHandler]:
    return type(
        "Handler", (PingAnsweringHandler,), {"pings": _NotedPings(), "ping_body": ping_body}
    )


def _run_agent(
    steps: int,
    route: str = OPENROUTER,
    model_name: str = CLAUDE,
    printer: JsonPrinter | None = None,
    *,
    pings: int = 0,
    quiet: float = 0.0,
    **config: Any,
) -> KISSAgent:
    """Run a real agent that calls ``slow_tool`` and finishes, sending its requests to *route*.

    Each ``slow_tool`` call waits for *pings* pings, then runs *quiet* seconds
    more (see :class:`_SlowTool`).  With a *printer* its steps are streamed,
    as those of every task with a client are.
    """
    _SlowTool.pings, _SlowTool.quiet, _SlowTool.arrived = pings, quiet, threading.Semaphore(0)
    agent = KISSAgent("cache-levers")
    result = agent.run(
        model_name=model_name,
        prompt_template="Call slow_tool once, then finish.",
        system_prompt=TWO_PART_PROMPT,
        tools=[slow_tool],
        max_steps=steps + 2,
        max_budget=50.0,
        printer=printer,
        verbose=False,
        model_config={"base_url": route, "api_key": "local", "use_responses_api": True, **config},
    )
    assert result == "done"
    return agent


# Three ping intervals of 0.2 s: the window in which a ping that should not come would.
_QUIET_SECONDS = 0.6


def _run_with_pings(
    monkeypatch: pytest.MonkeyPatch,
    ping_body: bytes,
    script: list[bytes] | None = None,
    *,
    pings: int,
    quiet: float = 0.0,
) -> tuple[KISSAgent, list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the agent with a 0.2 s ping interval; return it, the step requests and the pings.

    Each tool call waits for *pings* pings, then runs *quiet* seconds more.
    """
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.2)
    script = script or [_slow_step(), FINISH_STEP]
    handler = _ping_handler(ping_body)
    with _serve(script, handler) as requests:
        agent = _run_agent(len(script), pings=pings, quiet=quiet)
    return agent, requests, handler.pings


@pytest.mark.parametrize("prefix", [True, False])
def test_a_ping_is_the_last_request_capped_at_one_output_token(
    monkeypatch: pytest.MonkeyPatch, prefix: bool
) -> None:
    _set_levers(monkeypatch, prefix=prefix)
    agent, steps, pings = _run_with_pings(monkeypatch, WARM_PING, pings=2)
    assert len(steps) == 2
    # The tool ran until its second ping came.
    assert len(pings) >= 2
    for ping in pings:
        assert ping == {**steps[0], "max_output_tokens": 1}
    # The conversation had grown by the reply whose tool call was running;
    # no ping carried it, and the next step did.
    assert ("instructions" in steps[0]) is not prefix
    assert [item.get("type") for item in steps[1]["input"][len(steps[0]["input"]) :]] == [
        "function_call",
        "function_call_output",
    ]
    # Every ping is billed: 100 uncached tokens, 19,900 read, one written out.
    _set_levers(monkeypatch, prefix=prefix, pings=False)
    with _serve([_slow_step(), FINISH_STEP], _ping_handler(WARM_PING)):
        unpinged = _run_agent(2)
    ping_cost = calculate_cost(CLAUDE, 100, 1, 19_900, 0)
    assert ping_cost > 0
    assert agent.budget_used - unpinged.budget_used == pytest.approx(len(pings) * ping_cost)
    assert agent.total_tokens_used - unpinged.total_tokens_used == len(pings) * 20_001


@pytest.mark.parametrize(
    ("ping_body", "ping_cost"),
    [
        pytest.param(COLD_PING, calculate_cost(CLAUDE, 20_000, 1, 0, 0), id="read nothing"),
        pytest.param(
            WRITING_PING, calculate_cost(CLAUDE, 100, 1, 12_000, 7_900), id="wrote something"
        ),
    ],
)
def test_a_ping_that_found_the_cache_cold_ends_the_pings_of_its_tool_call(
    monkeypatch: pytest.MonkeyPatch, ping_body: bytes, ping_cost: float
) -> None:
    script = [_slow_step(), _slow_step(), FINISH_STEP]
    agent, steps, pings = _run_with_pings(
        monkeypatch, ping_body, script, pings=1, quiet=_QUIET_SECONDS
    )
    # One ping for each of the two tool calls, each the request of its own step.
    assert [ping["input"] for ping in pings] == [steps[0]["input"], steps[1]["input"]]
    _set_levers(monkeypatch, pings=False)
    with _serve(script, _ping_handler(ping_body)):
        unpinged = _run_agent(len(script))
    assert agent.budget_used - unpinged.budget_used == pytest.approx(2 * ping_cost)


@pytest.mark.parametrize(
    ("route", "model_name", "levers", "config"),
    [
        pytest.param(OPENROUTER, CLAUDE, {"pings": False}, {}, id="lever off"),
        pytest.param(
            OPENROUTER,
            CLAUDE,
            {"order": False, "prefix": False, "pings": False},
            {},
            id="every lever off",
        ),
        pytest.param(OPENROUTER, CLAUDE, {}, {"enable_cache": False}, id="cache off"),
        pytest.param(CUSTOM, CLAUDE, {}, {}, id="Claude's OpenRouter name on a custom gateway"),
        pytest.param(OPENROUTER, GPT_VIA_OPENROUTER, {}, {}, id="GPT keeps an entry 30 minutes"),
        pytest.param(OPENROUTER, GROK, {}, {}, id="Grok bills no write"),
    ],
)
def test_no_ping_is_sent(
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    model_name: str,
    levers: dict[str, bool],
    config: dict[str, Any],
) -> None:
    _set_levers(monkeypatch, **levers)
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.2)
    handler = _ping_handler(WARM_PING)
    with _serve([_slow_step(), FINISH_STEP], handler) as requests:
        _run_agent(2, route, model_name, quiet=1.0, **config)
    assert len(requests) == 2 and handler.pings == []


def _ignore_token(_token: str) -> None:
    """A token callback: its presence makes the adapter stream."""


# ``WARM_PING`` with the routing metadata OpenRouter sends on request: Google served it.
GOOGLE_PING = json.dumps(
    {
        **json.loads(WARM_PING),
        "openrouter_metadata": {
            "endpoints": {"available": [{"provider": "Google", "selected": True}]}
        },
    }
).encode()


def _stream_of(*events: tuple[str, bytes]) -> Reply:
    """A streamed reply, of a step or of a ping: one event for each ``(type, response body)``."""
    return Reply(
        sse_chunks=[responses_event(kind, {"response": json.loads(body)}) for kind, body in events]
    )


def _echo_stream_or_ping(request: Request) -> Reply:
    """Answer a streamed step with an ``echo`` call and a ping, streamed or not, with its usage."""
    if request.body.get("max_output_tokens") != 1:
        return Reply(sse_chunks=[_tool_call_stream_sse_body(args_text='{"text":"hi"}')])
    if request.body.get("stream"):
        return _stream_of(("response.in_progress", OK_REPLY), ("response.incomplete", GOOGLE_PING))
    return Reply(json_body=json.loads(WARM_PING))


def _echo_stream_or(ping_reply: Reply, request: Request) -> Reply:
    """Answer as :func:`_echo_stream_or_ping`, but a ping with *ping_reply*."""
    if request.body.get("max_output_tokens") != 1:
        return _echo_stream_or_ping(request)
    return ping_reply


def _streamed_adapter() -> Any:
    """A Claude adapter on OpenRouter's route that streams its steps."""
    return model(
        CLAUDE,
        model_config={
            "base_url": OPENROUTER,
            "api_key": "local",
            "use_responses_api": True,
            "system_instruction": TWO_PART_PROMPT,
            # A cap and a stream flag of the caller's own, which the SDK
            # merges into the request last.
            "extra_body": {"max_output_tokens": 800, "stream": True},
            "stream_options": {"include_obfuscation": False},
        },
        token_callback=_ignore_token,
    )


def test_a_ping_of_a_streamed_step_is_streamed() -> None:
    """The ping is the step as it was sent, stream and all, capped at one output token.

    OpenRouter keeps the thinking of a Claude conversation's earlier turns
    only in a request sent the way the replies came, so a streamed step
    sent again unstreamed is another prompt: it reads the cache up to the
    first turn that thought and writes the rest once more.
    """
    with ScriptedOpenAIServer(_echo_stream_or_ping) as server, _routed_to(server.base_url):
        adapter = _streamed_adapter()
        assert adapter.keep_prompt_cache_warm({}) is None  # nothing was sent yet
        adapter.initialize("Echo hi.")
        adapter.conversation.append({"role": "user", "content": [_plain("Twice.")]})
        adapter.generate_and_process_with_tools({"echo": _echo})
        # What happens to the stored conversation afterwards is not in the provider's cache.
        adapter.conversation[0]["content"][0]["text"] = "Edited later."
        adapter.conversation.append({"role": "user", "content": "Added later."})
        response = adapter.keep_prompt_cache_warm({})
        step, ping = (request.body for request in server.requests)
    assert step["stream"] is True and step["max_output_tokens"] == 800
    assert step["stream_options"] == {"include_obfuscation": False}
    assert step["input"][1:] == [
        {"role": "user", "content": [_plain("Echo hi.")]},
        {"role": "user", "content": [_marked("Twice.")]},
    ]
    assert ping == {**step, "max_output_tokens": 1}
    # The response the stream ended with is the ping's bill: 19,900 tokens read, from Google.
    assert adapter.extract_input_output_token_counts_from_response(response)[:3] == (100, 1, 19_900)
    assert openrouter_provider(response) == "Google"


_IN_PROGRESS = responses_event("response.in_progress", {"response": json.loads(OK_REPLY)})
_FAILED = responses_event("response.failed", {"response": json.loads(FAILED_PING)})
# The event alone says that the response failed: the response has no status and no error.
_FAILED_UNSAID = responses_event(
    "response.failed", {"response": {**json.loads(WARM_PING), "status": None}}
)
# The event carries the error itself and no response.
_BARE_ERROR = responses_event("error", UPSTREAM_FAILED)


@pytest.mark.parametrize(
    ("chunks", "stays_open", "error", "billed"),
    [
        pytest.param([_IN_PROGRESS], False, "without a response", False, id="the stream ends"),
        pytest.param([_IN_PROGRESS, _FAILED], True, "upstream failed", True, id="response.failed"),
        pytest.param([_FAILED_UNSAID], True, "answered as failed", True, id="failed, unsaid"),
        pytest.param([_BARE_ERROR], True, "upstream failed", False, id="a bare error event"),
    ],
)
def test_a_streamed_ping_that_ends_in_no_usable_response_is_a_failed_ping(
    monkeypatch: pytest.MonkeyPatch, chunks: list[bytes], stays_open: bool, error: str, billed: bool
) -> None:
    """It fails at the event that says so, though the peer keeps the stream open after it.

    What a failed response says it read is billed: the error carries the response.
    """
    monkeypatch.setattr(responses_adapter, "_PING_TIMEOUT_SECONDS", 5.0)
    closed = threading.Event()
    reply = Reply(sse_chunks=chunks, hold=closed if stays_open else None)
    with (
        ScriptedOpenAIServer(partial(_echo_stream_or, reply)) as server,
        _routed_to(server.base_url),
    ):
        adapter = _streamed_adapter()
        adapter.initialize("Echo hi.")
        adapter.generate_and_process_with_tools({"echo": _echo})
        try:
            with pytest.raises(KISSError, match=error) as failed:
                adapter.keep_prompt_cache_warm({})
        finally:
            closed.set()
    if billed:
        assert isinstance(failed.value, keepalive.PingFailedError)
        usage = adapter.extract_input_output_token_counts_from_response(failed.value.response)
        assert usage[:3] == (100, 1, 19_900)
    else:
        assert not isinstance(failed.value, keepalive.PingFailedError)


_LOW_EFFORT = {"effort": "low", "summary": "auto"}


@pytest.mark.parametrize(
    ("model_name", "config", "reasoning", "capped"),
    [
        # Claude before 4.6 thinks within a budget that follows the cap: the ping goes uncapped.
        pytest.param(OLD_CLAUDE, {"reasoning_effort": "low"}, _LOW_EFFORT, False, id="effort"),
        pytest.param(
            OLD_CLAUDE,
            {"extra_body": {"reasoning": _LOW_EFFORT}},
            _LOW_EFFORT,
            False,
            id="effort in the extra body",
        ),
        pytest.param(
            OLD_CLAUDE, {"reasoning": {"enabled": True}}, {"enabled": True}, False, id="enabled"
        ),
        pytest.param(
            OLD_CLAUDE,
            {"reasoning": Reasoning(effort="low", summary="auto")},
            _LOW_EFFORT,
            False,
            id="effort in the SDK's type",
        ),
        pytest.param(
            OLD_CLAUDE,
            {"reasoning": UserDict(_LOW_EFFORT)},
            _LOW_EFFORT,
            False,
            id="effort in any mapping",
        ),
        # Without reasoning there is no budget, and the reply is cut at one token.
        pytest.param(OLD_CLAUDE, {}, None, True, id="no reasoning"),
        pytest.param(
            OLD_CLAUDE,
            {"reasoning_effort": "none"},
            {"effort": "none", "summary": "auto"},
            True,
            id="effort none",
        ),
        pytest.param(
            OLD_CLAUDE,
            {"reasoning_effort": "low", "reasoning": {"enabled": False}},
            {**_LOW_EFFORT, "enabled": False},
            True,
            id="disabled",
        ),
        # Claude 4.6 and later think adaptively; an alias names no version and is taken for one.
        pytest.param(CLAUDE, {"reasoning_effort": "low"}, _LOW_EFFORT, True, id="adaptive"),
        pytest.param(
            "openrouter/~anthropic/claude-haiku-latest",
            {"reasoning_effort": "low"},
            _LOW_EFFORT,
            True,
            id="alias",
        ),
        # An unstreamed step leaves without its ``stream_options``, and so does its ping.
        pytest.param(
            CLAUDE,
            {"reasoning_effort": "low", "stream_options": {"include_obfuscation": False}},
            _LOW_EFFORT,
            True,
            id="stream options of a step that was not streamed",
        ),
    ],
)
def test_a_ping_is_capped_unless_the_thinking_budget_follows_the_cap(
    model_name: str, config: dict[str, Any], reasoning: dict[str, Any] | None, capped: bool
) -> None:
    """The reasoning setting is read from the request as it was sent, wherever the caller put it."""
    echo_step = responses_body([responses_call_item("echo", {"text": "hi"})])
    with _serve([echo_step, WARM_PING]) as requests:
        adapter = _build(OPENROUTER, model_name, TWO_PART_PROMPT, max_tokens=250, **config)
        adapter.initialize("Echo hi.")
        adapter.generate_and_process_with_tools({"echo": _echo})
        adapter.keep_prompt_cache_warm({})
    step, ping = requests
    assert step.get("reasoning") == reasoning and step["max_output_tokens"] == 250
    assert ping == ({**step, "max_output_tokens": 1} if capped else step)


def test_a_request_that_cannot_be_copied_is_sent_and_not_pinged() -> None:
    """A read-only mapping is sent by the SDK and cannot be deep-copied: the step goes out."""
    echo_step = responses_body([responses_call_item("echo", {"text": "hi"})])
    read_only = MappingProxyType(_LOW_EFFORT)
    with _serve([echo_step]) as requests:
        adapter = _build(OPENROUTER, OLD_CLAUDE, TWO_PART_PROMPT, reasoning=read_only)
        adapter.initialize("Echo hi.")
        adapter.generate_and_process_with_tools({"echo": _echo})
        assert adapter.keep_prompt_cache_warm({}) is None
    assert [request["reasoning"] for request in requests] == [_LOW_EFFORT]


class _ProjectHeaders(ScriptedHandler):
    """Record what each request says of the project and of the environment's extra headers."""

    seen: list[tuple[str | None, str | None]] = []

    def do_POST(self) -> None:  # noqa: N802
        self.seen.append((self.headers.get("OpenAI-Project"), self.headers.get("X-Audit")))
        super().do_POST()


def test_a_ping_leaves_as_the_steps_of_its_client_do(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ping carries the conversation and the key: its route and headers are the steps'."""
    echo_step = responses_body([responses_call_item("echo", {"text": "hi"})])
    _ProjectHeaders.seen = []
    for name in ("OPENAI_PROJECT_ID", "OPENAI_CUSTOM_HEADERS"):
        monkeypatch.delenv(name, raising=False)
    with (
        serve([echo_step, WARM_PING], _ProjectHeaders) as (first, steps),
        serve([WARM_PING]) as (second, strays),
        _routed_to(first),
    ):
        adapter = _build(OPENROUTER, CLAUDE, TWO_PART_PROMPT)
        _tool_round_trip(adapter)
        # The environment names another proxy, a project and one more header now.
        monkeypatch.setenv("OPENAI_PROJECT_ID", "another")
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Audit: another")
        with _routed_to(second):
            assert adapter.keep_prompt_cache_warm({}) is not None
        # A client built since, for other headers, is not the one the request went through.
        adapter.model_config["extra_headers"] = {"X-Team": "a"}
        adapter.initialize("Again.")
        assert adapter.keep_prompt_cache_warm({}) is None
    assert strays == [] and steps[1:] == [{**steps[0], "max_output_tokens": 1}]
    assert _ProjectHeaders.seen == [(None, None), (None, None)]


class _StepsAndPings:
    """Responder: the scripted steps in order, *ping_reply* for every ping; notes when each came.

    The steps are sent as scripted: unlike ``ScriptedHandler`` it does not
    renumber their call ids, and a repeated one is refused by the adapter.
    """

    def __init__(self, script: list[bytes | Reply], ping_reply: Reply) -> None:
        self.script = script
        self.ping_reply = ping_reply
        self.steps: list[float] = []
        self.pings: list[float] = []

    def __call__(self, request: Request) -> Reply:
        if request.body.get("max_output_tokens") == 1:
            self.pings.append(time.monotonic())
            _SlowTool.arrived.release()
            return self.ping_reply
        self.steps.append(time.monotonic())
        step = self.script[len(self.steps) - 1]
        return step if isinstance(step, Reply) else Reply(json_body=json.loads(step))


def test_a_ping_that_hangs_is_given_up_before_the_next_step_is_sent(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The tool ends while the ping hangs: the agent's next request waits for the ping's end."""
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.2)
    monkeypatch.setattr(responses_adapter, "_PING_TIMEOUT_SECONDS", 1.5)
    gate = threading.Event()
    hanging = Reply(json_body=json.loads(WARM_PING), headers_gate=gate)
    responder = _StepsAndPings([_slow_step("call_0"), FINISH_STEP], hanging)
    with ScriptedOpenAIServer(responder) as server, _routed_to(server.base_url):
        try:
            agent = _run_agent(2, pings=1)
        finally:
            gate.set()
    assert len(responder.pings) == 1 and len(responder.steps) == 2
    # The tool was over as the ping reached the server, before the ping was
    # given up 1.5 s after it was started.  The keep-alive's warning marks
    # that moment on the wall clock (the server notes an arrival on the
    # monotonic one): the next step arrived after it, however long the ping
    # took to reach the server.
    [given_up] = [r.created for r in caplog.records if "ping given up after" in r.getMessage()]
    assert responder.steps[1] + (time.time() - time.monotonic()) >= given_up
    # The ping returned no usage: the two steps are all that was billed.
    assert agent.total_tokens_used == 20_050 + 21_020


def _ping_carrying_stop(adapter: Any, stop: threading.Event, outcome: dict[str, Any]) -> None:
    """Send a ping on a thread that carries the task's stop event, as the keep-alive does."""
    stop_signal.set_thread_stop_event(stop)
    started = time.monotonic()
    try:
        adapter.keep_prompt_cache_warm({})
    except Exception as error:  # noqa: BLE001 - the test asserts which one
        outcome["error"] = error
    outcome["seconds"] = time.monotonic() - started


def _ask_on(client: Any, outcome: dict[str, Any]) -> None:
    """Send a request of a tool's own on the adapter's SDK *client*; keep its reply or error."""
    try:
        outcome["reply"] = client.responses.create(model="side", input="A side question.")
    except Exception as error:  # noqa: BLE001 - the test asserts there is none
        outcome["error"] = error


@pytest.mark.parametrize("given_up_by", ["stop", "deadline"])
def test_a_ping_given_up_raises_a_timeout_and_the_adapter_goes_on(
    monkeypatch: pytest.MonkeyPatch, given_up_by: str
) -> None:
    """While the ping hangs, a tool's own request is open on the adapter's client."""
    echo_step = responses_body([responses_call_item("echo", {"text": "hi"})])
    ping_gate, side_gate = threading.Event(), threading.Event()
    # The ping's reply trickles in: no read ever times out, so only the
    # deadline of the whole request, or the Stop, ends it.
    hanging = Reply(json_body=json.loads(WARM_PING), trickle=ping_gate)
    held = Reply(json_body=json.loads(OK_REPLY), headers_gate=side_gate)
    stop = threading.Event()
    ping: dict[str, Any] = {}
    side: dict[str, Any] = {}
    if given_up_by == "deadline":
        # Long enough for the ping to reach the server first on a loaded machine.
        monkeypatch.setattr(responses_adapter, "_PING_TIMEOUT_SECONDS", 3.0)
    responder = _StepsAndPings([echo_step, held, OK_REPLY], hanging)
    with ScriptedOpenAIServer(responder) as server, _routed_to(server.base_url):
        adapter = _build(OPENROUTER, CLAUDE, TWO_PART_PROMPT)
        _tool_round_trip(adapter)
        client = adapter.client
        asker = threading.Thread(target=_ask_on, args=(client, side))
        pinger = threading.Thread(target=_ping_carrying_stop, args=(adapter, stop, ping))
        try:
            asker.start()
            assert wait_for(lambda: len(responder.steps) >= 2), "the side request never came"
            pinger.start()
            # Both requests are open on the server when the ping is given up.
            assert wait_for(lambda: len(responder.pings) >= 1), "the ping never came"
            if given_up_by == "stop":
                stop.set()
            pinger.join(20)
        finally:
            stop.set()
            ping_gate.set()
            side_gate.set()
            for worker in (pinger, asker):
                if worker.ident is not None:
                    worker.join(20)
        assert not pinger.is_alive() and not asker.is_alive()
        # Not the connection error of the teardown, and with a Stop far
        # sooner than the 30 s a ping is given.
        assert isinstance(ping.get("error"), TimeoutError), ping
        assert ping["seconds"] < 10
        # The ping went down with a client of its own: the request that was
        # open on the adapter's got its reply, and the adapter kept its client.
        assert "error" not in side and side["reply"].output_text == "ok"
        assert adapter.client is client
        # The pings' client is gone: none is sent until the adapter builds its clients again.
        assert adapter.keep_prompt_cache_warm({}) is None
        _calls, text, _response = adapter.generate_and_process_with_tools({"echo": _echo})
    assert text == "ok"


def test_a_ping_the_gateway_rejects_ends_the_pings_and_not_the_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.2)
    overloaded = Reply(status=500, json_body={"error": {"message": "overloaded"}})
    responder = _StepsAndPings([_slow_step("call_0"), FINISH_STEP], overloaded)
    with ScriptedOpenAIServer(responder) as server, _routed_to(server.base_url):
        agent = _run_agent(2, pings=1, quiet=_QUIET_SECONDS)
    assert len(responder.pings) == 1 and len(responder.steps) == 2
    assert agent.total_tokens_used == 20_050 + 21_020


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param({"status": "failed"}, id="failed"),
        pytest.param({"error": UPSTREAM_FAILED}, id="incomplete for an error"),
    ],
)
def test_a_ping_answered_as_failed_is_billed_and_keeps_nothing_warm(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, failure: dict[str, Any]
) -> None:
    """The reply reports 19,900 tokens read and a failure: nothing says the cache holds them."""
    ping_body = json.dumps({**json.loads(WARM_PING), **failure}).encode()
    with caplog.at_level(logging.INFO, logger="kiss.core.kiss_agent"):
        agent, _steps, pings = _run_with_pings(
            monkeypatch, ping_body, pings=1, quiet=_QUIET_SECONDS
        )
    # It ends the pings of its tool call, as one the gateway rejects does.
    assert len(pings) == 1 and "kept warm" not in caplog.text
    # What it read was billed all the same: its 20,001 tokens beside the two steps'.
    assert agent.total_tokens_used == 20_050 + 21_020 + 20_001


def test_the_pings_of_a_streamed_step_are_recorded_as_pings_and_leave_its_footer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An agent with a printer streams its steps, and so their pings, each a billed call.

    The footer under the tool's result, which the model reads next, stays
    the step's: its context is the 20,000 tokens it read and the 50 it
    wrote, where the context of a ping is its own 20,001.
    """
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.2)
    printer = JsonPrinter()
    printer._thread_local.task_id = "cache-levers"
    printer.start_recording()
    steps: list[bytes | Reply] = [
        _stream_of(("response.completed", step)) for step in (_slow_step("call_0"), FINISH_STEP)
    ]
    responder = _StepsAndPings(steps, _stream_of(("response.incomplete", WARM_PING)))
    with ScriptedOpenAIServer(responder) as server, _routed_to(server.base_url):
        _run_agent(2, printer=printer, pings=2)
        bodies = [request.body for request in server.requests]
    assert len(responder.pings) >= 2 and all(body["stream"] for body in bodies)
    calls = [event for event in printer.stop_recording() if event["type"] == "llm_call"]
    pinged = [call.get("ping", False) for call in calls]
    assert pinged == [False, *[True] * len(responder.pings), False]
    assert "Context: 20,050/" in json.dumps(bodies[-1]["input"][-1])


def test_a_ping_answered_as_failed_while_the_task_stops_is_billed_without_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The Stop lands while the failed reply is reported: the stop accounts for the pings' end.

    The reply was served, so it is billed as any failed one is; the warning is for a ping
    that failed while its task went on.
    """
    echo_step = responses_body([responses_call_item("echo", {"text": "hi"})])
    responder = _StepsAndPings([echo_step], Reply(json_body=json.loads(FAILED_PING)))
    task_stop = threading.Event()
    with ScriptedOpenAIServer(responder) as server, _routed_to(server.base_url):
        adapter = _build(OPENROUTER, CLAUDE, TWO_PART_PROMPT)
        _tool_round_trip(adapter)
        stop_signal.set_thread_stop_event(task_stop)
        try:
            keep_alive = keepalive.PromptCacheKeepAlive(adapter, {}, None, 0.0, max_pings=2)
        finally:
            stop_signal.set_thread_stop_event(None)
        with (
            caplog.at_level(logging.DEBUG, logger=keepalive.__name__),
            Pause(keepalive.PingFailedError.__init__.__code__, any_call) as reported,
            keep_alive,
        ):
            assert reported.paused.wait(10), "the ping was not answered as failed"
            task_stop.set()
            reported.release()
    usage = [
        adapter.extract_input_output_token_counts_from_response(response)[:3]
        for response in keep_alive.responses
    ]
    assert usage == [(100, 1, 19_900)] and keep_alive.last_ping_at is None
    assert len(responder.pings) == 1
    assert [record.levelname for record in caplog.records if record.name == keepalive.__name__] == [
        "DEBUG"
    ]


def _join_started_since(earlier: set[threading.Thread], *names: str) -> None:
    """Wait for the threads called *names* that were started after *earlier* was taken."""
    for thread in set(threading.enumerate()) - earlier:
        if thread.name in names:
            thread.join(20)
            assert not thread.is_alive(), thread.name


@pytest.mark.parametrize("given_up_by", ["stop", "deadline"])
def test_a_ping_given_up_while_it_connects_is_never_sent(
    monkeypatch: pytest.MonkeyPatch, given_up_by: str
) -> None:
    """A resolver that answers after the ping was given up finds nothing left to send.

    ``getaddrinfo`` takes no timeout.  The address lookup of the ping's
    connection is held at its entry, as a resolver that does not answer
    holds it, past the ping's deadline or the task's Stop: the request
    must not leave once the lookup returns, when the tool call it was to
    keep warm is long over and nobody reads, or bills, its reply.
    """
    echo_step = responses_body([responses_call_item("echo", {"text": "hi"})])
    responder = _StepsAndPings([echo_step], Reply(json_body=json.loads(WARM_PING)))
    stop = threading.Event()
    ping: dict[str, Any] = {}
    if given_up_by == "deadline":
        monkeypatch.setattr(responses_adapter, "_PING_TIMEOUT_SECONDS", 0.5)
    with ScriptedOpenAIServer(responder) as server, _routed_to(server.base_url):
        adapter = _build(OPENROUTER, CLAUDE, TWO_PART_PROMPT)
        _tool_round_trip(adapter)
        earlier = set(threading.enumerate())
        pinger = threading.Thread(target=_ping_carrying_stop, args=(adapter, stop, ping))
        port = urlsplit(server.base_url).port
        assert port is not None
        with Pause(socket.getaddrinfo.__code__, partial(_to_port, port)) as lookup:
            pinger.start()
            assert lookup.paused.wait(10), "the ping never looked its host up"
            if given_up_by == "stop":
                stop.set()
            pinger.join(20)
            assert isinstance(ping.get("error"), TimeoutError), ping
        # The lookup has returned: the connection comes up with nobody waiting for it.
        _join_started_since(earlier, "openai-keepalive-ping", "model-connect")
        assert responder.pings == []


# --------------------------------------------------------------------------
# Lever ``stub``
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("route", "model_name", "config", "clears_in_bulk"),
    [
        (OPENROUTER, CLAUDE, {}, True),
        (OPENROUTER, OLD_CLAUDE, {"use_responses_api": False}, True),  # on Chat Completions too
        (OPENAI, GPT, {}, True),
        (OPENROUTER, GPT_VIA_OPENROUTER, {}, True),
        (OPENAI, "gpt-5.5", {}, False),  # no price for a cache write
        (OPENROUTER, "openrouter/openai/gpt-5.5", {}, False),
        (OPENAI, "gpt-99-unlisted", {}, False),  # no prices at all
        (OPENROUTER, QWEN, {}, False),  # priced above input, billed no write
        (OPENROUTER, GROK, {}, False),
        (OPENROUTER, "openrouter/deepseek/deepseek-v4.1-flash", {}, False),
        (OPENROUTER, "openrouter/google/gemini-2.5-flash-lite", {}, False),
        # With the cache off a Claude request asks for none and writes none;
        # a GPT request is cached, and its write billed, all the same.
        (OPENROUTER, CLAUDE, {"enable_cache": False}, False),
        (OPENAI, GPT, {"enable_cache": False}, True),
        # What a gateway of the user's own bills for a cache write is not known.
        (CUSTOM, CLAUDE, {}, False),
        (CUSTOM, GPT, {}, False),
        (LOOKALIKE, GPT, {}, False),
        # The generic adapter sends the catalog's name, which is not Bedrock's id.
        (CUSTOM, GPT_ON_BEDROCK, {"base_url": BEDROCK}, False),
    ],
)
def test_bulk_clearing_is_for_the_models_that_pay_for_cache_writes(
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    model_name: str,
    config: dict[str, Any],
    clears_in_bulk: bool,
) -> None:
    adapter = _build(route, model_name, **config)  # sends no request
    assert adapter.clears_tool_uses_in_bulk() is False  # the lever is off by default
    _set_levers(monkeypatch, stub=True)
    assert adapter.clears_tool_uses_in_bulk() is clears_in_bulk
    monkeypatch.setattr(DEFAULT_CONFIG, "context_edit_trigger_tokens", 0)
    assert adapter.clears_tool_uses_in_bulk() is False


@pytest.mark.parametrize(
    ("endpoint", "clears_in_bulk"),
    [
        (None, True),  # the runtime endpoint of the configured region
        ("https://bedrock-runtime-fips.us-east-1.amazonaws.com/openai/v1", True),
        ("https://vpce-0a1b-2c3d.bedrock-runtime.us-east-1.vpce.amazonaws.com/openai/v1", True),
        (BEDROCK_GATEWAY, False),
        ("https://bedrock-runtime.us-east-1.amazonaws.com.gateway.example/openai/v1", False),
        ("https://gateway.example/bedrock-runtime.us-east-1.amazonaws.com/openai/v1", False),
        ("https://bedrock-runtime.us-east-1.s3.amazonaws.com/openai/v1", False),
    ],
)
def test_bulk_clearing_reaches_gpt_on_bedrocks_own_endpoints(
    monkeypatch: pytest.MonkeyPatch, endpoint: str | None, clears_in_bulk: bool
) -> None:
    _set_levers(monkeypatch, stub=True)
    _set_aws(monkeypatch, AWS_BEARER_TOKEN_BEDROCK="bedrock-key")
    monkeypatch.delenv(BASE_URL_ENV_VAR, raising=False)
    if endpoint:
        monkeypatch.setenv(BASE_URL_ENV_VAR, endpoint)
    assert _build(BEDROCK, GPT_ON_BEDROCK).clears_tool_uses_in_bulk() is clears_in_bulk
