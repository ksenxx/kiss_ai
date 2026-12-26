# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the prompt-cache levers on the Anthropic route.

Lever ``ttl`` (``Config.cache_long_prefix``) asks the provider to keep the
shared parts of the system prompt for an hour, so a task that starts after
the five minutes of the conversation's cache still reads them.  Lever
``stub`` (``Config.cache_bulk_stubbing``) gives a Claude model on Amazon
Bedrock the rule of the Anthropic API for clearing old tool calls: rarely
and in bulk.  A real :class:`KISSAgent` (or the adapter, for a caller that
builds its own conversation) runs on both platforms against the local
stand-in served as the provider, which bills every request from a prompt
cache with lifetimes and answers 400 to breakpoints the provider does not
take.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from types import MappingProxyType
from typing import Any

import anthropic
import pytest
from anthropic.lib.bedrock import AnthropicBedrock
from anthropic.types.beta import BetaCacheControlEphemeral
from pydantic import RootModel
from werkzeug.local import LocalProxy

import kiss.core.prompt_cache_keepalive as keepalive
from kiss.core.config import DEFAULT_CONFIG
from kiss.core.context_compaction import STUB_PREFIX
from kiss.core.kiss_agent import KISSAgent
from kiss.core.models.model import SYSTEM_CACHE_BREAK
from kiss.core.models.model_info import calculate_cost
from kiss.core.models.model_info import model as build_model
from kiss.tests.conftest import wait_for
from kiss.tests.core import local_anthropic_provider as provider
from kiss.tests.core import local_anthropic_server as anthropic_server
from kiss.tests.core.models.test_bedrock_cost_end_to_end import register_retired_bedrock_entries
from kiss.tests.core.test_reasoning_context_policy import (
    _blocks,
    _cache_rewrites,
    _Recorder,
    long_output,
)

API = "claude-haiku-5-5"
BEDROCK = "bedrock/us.anthropic.claude-haiku-5-5"
AWS_FIELDS = (
    "AWS_BEARER_TOKEN_BEDROCK", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
    "AWS_REGION",
)
FRAMEWORK = "You are a careful assistant. Always finish.\n" * 40
USER = "\nAnswer in haiku.\n" * 10
HOUR = {"type": "ephemeral", "ttl": "1h"}
FIVE_MINUTES = {"type": "ephemeral"}
FINISH = [anthropic_server.tool_use_message("finish", {"result": "<p>ok</p>"}, 0, "toolu_end")]


def _system(tail: str, user: str = USER) -> str:
    """A system prompt in three parts: the framework's, the user's, and the task's *tail*."""
    return SYSTEM_CACHE_BREAK.join([FRAMEWORK, user, tail])


def _run(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    script: list[dict[str, Any]] = FINISH,
    cache: provider.PromptCache | None = None,
    **run_options: Any,
) -> tuple[KISSAgent, list[dict[str, Any]], _Recorder]:
    """Run one task of a real agent on *model* against the stand-in served as the provider.

    *model* is served on the Anthropic API or, for a ``bedrock/`` name, on
    Bedrock's InvokeModel paths; *cache* is the provider's prompt cache,
    the same one for the tasks of one account.

    Returns:
        The agent, the requests the provider received (each with the usage
        it was billed as ``_usage``) and the events of the run.
    """
    recorder = _Recorder()
    agent = KISSAgent("cache-levers")
    with anthropic_server.serve(script, cache=cache or provider.PromptCache()) as (url, requests):
        _point_at(monkeypatch, url)
        agent.run(
            model_name=model, prompt_template="Finish now.", max_budget=500.0, verbose=False,
            printer=recorder, **{"tools": [], **run_options},
        )
    return agent, requests, recorder


def _point_at(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    """Point the SDK's clients of both platforms at the stand-in on *url*, with keys for it."""
    for field in AWS_FIELDS:
        monkeypatch.setattr(DEFAULT_CONFIG, field, "")
    monkeypatch.setattr(DEFAULT_CONFIG, "AWS_BEARER_TOKEN_BEDROCK", "bearer-token")
    monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", url)


def _shared_tokens(request: dict[str, Any], blocks: int) -> int:
    """Return the size of *request*'s tools and its first *blocks* system blocks."""
    shared = {"tools": request["tools"], "system": request["system"][:blocks], "messages": []}
    return provider.prompt_tokens(shared)


def _conversation_breakpoint(request: dict[str, Any]) -> dict[str, Any] | None:
    """Return the breakpoint of *request*'s conversation: the automatic one, or on Bedrock
    the marker of the last block; ``None`` when it has none."""
    marker: dict[str, Any] | None = (
        request.get("cache_control") or request["messages"][-1]["content"][-1].get("cache_control")
    )
    return marker


@pytest.mark.parametrize("model", [API, BEDROCK])
def test_the_shared_parts_are_kept_an_hour_and_a_later_task_reads_them(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_long_prefix", True)
    cache = provider.PromptCache()
    _agent, (first,), recorder = _run(
        monkeypatch, model, cache=cache, system_prompt=_system("- Work dir: /one\n")
    )
    framework, user, tail = first["system"]
    assert framework == {"type": "text", "text": FRAMEWORK, "cache_control": HOUR}
    assert user == {"type": "text", "text": USER, "cache_control": HOUR}
    assert tail == {"type": "text", "text": "- Work dir: /one\n"}
    # The conversation keeps the five-minute default: the provider takes a
    # shorter lifetime after a longer one, not before it.
    assert _conversation_breakpoint(first) == FIVE_MINUTES
    # The first call writes the shared parts for an hour and the rest for
    # five minutes, and the agent bills each at its own price.
    shared, prompt = _shared_tokens(first, 2), provider.prompt_tokens(first)
    assert first["_usage"]["cache_creation"] == {
        "ephemeral_1h_input_tokens": shared, "ephemeral_5m_input_tokens": prompt - shared,
    }
    (call,) = [e for e in recorder.events if e["type"] == "llm_call"]
    assert (call["cache_write"], call["cache_write_long"]) == (prompt, shared)
    assert call["cost"] == pytest.approx(
        calculate_cost(model, 0, call["output_tokens"], 0, prompt - shared, shared)
    )
    assert call["cost"] > calculate_cost(model, 0, call["output_tokens"], 0, prompt, 0)
    # Past the conversation's five minutes, a task with another tail reads
    # both shared blocks and writes none of them again ...
    cache.now += 330
    _agent, (second,), _recorder = _run(
        monkeypatch, model, cache=cache, system_prompt=_system("- Work dir: /two\n")
    )
    assert second["_usage"]["cache_read_input_tokens"] == shared
    assert second["_usage"]["cache_creation"]["ephemeral_1h_input_tokens"] == 0
    # ... and a task of a user with other standing instructions reads the
    # framework's block and writes its own second one for an hour.
    _agent, (third,), _recorder = _run(
        monkeypatch, model, cache=cache,
        system_prompt=_system("- Work dir: /three\n", user="\nAnswer in prose.\n"),
    )
    assert third["_usage"]["cache_read_input_tokens"] == _shared_tokens(third, 1)
    assert third["_usage"]["cache_creation"]["ephemeral_1h_input_tokens"] == (
        _shared_tokens(third, 2) - _shared_tokens(third, 1)
    )


@pytest.mark.parametrize("model", [API, BEDROCK])
def test_without_the_lever_the_shared_parts_expire_with_the_conversation(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_long_prefix", False)
    cache = provider.PromptCache()
    _agent, (first,), _recorder = _run(
        monkeypatch, model, cache=cache, system_prompt=_system("- Work dir: /one\n")
    )
    assert [block.get("cache_control") for block in first["system"]] == [
        FIVE_MINUTES, FIVE_MINUTES, None,
    ]
    assert _conversation_breakpoint(first) == FIVE_MINUTES
    assert first["_usage"]["cache_creation"] == {
        "ephemeral_1h_input_tokens": 0, "ephemeral_5m_input_tokens": provider.prompt_tokens(first),
    }
    # Within the five minutes the next task reads the shared parts ...
    cache.now += 200
    _agent, (second,), _recorder = _run(
        monkeypatch, model, cache=cache, system_prompt=_system("- Work dir: /two\n")
    )
    assert second["_usage"]["cache_read_input_tokens"] == _shared_tokens(first, 2)
    # ... and 330 seconds after that read it finds nothing.
    cache.now += 330
    _agent, (third,), _recorder = _run(
        monkeypatch, model, cache=cache, system_prompt=_system("- Work dir: /three\n")
    )
    assert third["_usage"]["cache_read_input_tokens"] == 0


def test_a_five_minute_entry_does_not_count_before_a_one_hour_breakpoint_that_misses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # What claude-haiku-5-5 did on 2026-12-06 with shared parts that an
    # earlier task had left for five minutes.
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_long_prefix", False)
    cache = provider.PromptCache()
    _agent, (first,), _recorder = _run(
        monkeypatch, API, cache=cache, system_prompt=_system("- Work dir: /one\n")
    )
    # A task that asks for the hour reads them where each of its one-hour
    # breakpoints finds an entry, and writes none of them again ...
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_long_prefix", True)
    _agent, (second,), _recorder = _run(
        monkeypatch, API, cache=cache, system_prompt=_system("- Work dir: /two\n")
    )
    assert second["_usage"]["cache_read_input_tokens"] == _shared_tokens(first, 2)
    assert second["_usage"]["cache_creation"]["ephemeral_1h_input_tokens"] == 0
    # ... but the task of a user with other standing instructions, whose
    # second one-hour breakpoint finds nothing, reads nothing: the
    # framework's part is written again, for the hour.
    _agent, (third,), _recorder = _run(
        monkeypatch, API, cache=cache,
        system_prompt=_system("- Work dir: /three\n", user="\nAnswer in prose.\n"),
    )
    assert third["_usage"]["cache_read_input_tokens"] == 0
    assert third["_usage"]["cache_creation"]["ephemeral_1h_input_tokens"] == (
        _shared_tokens(third, 2)
    )


def test_a_system_block_is_cached_apart_as_the_last_one_and_in_front_of_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # What claude-haiku-5-5 did on 2026-12-06 (evidence/FA/mixed_ttl2.json
    # and evidence/OA/probes.json in the archive the stand-in names): a
    # task whose system prompt ends with the shared part leaves nothing
    # for one that has a tail behind it, which leaves it for the next.
    cache = provider.PromptCache()
    first, second, third = (
        _run(
            monkeypatch, API, cache=cache, system_prompt=FRAMEWORK + SYSTEM_CACHE_BREAK + tail
        )[1][0]
        for tail in ("", "- Work dir: /two\n", "- Work dir: /three\n")
    )
    assert [len(request["system"]) for request in (first, second, third)] == [1, 2, 2]
    assert first["system"][0] == second["system"][0] == third["system"][0]
    assert second["_usage"]["cache_read_input_tokens"] == 0
    assert third["_usage"]["cache_read_input_tokens"] == _shared_tokens(third, 1)


@pytest.mark.parametrize(
    ("model", "cached"),
    [
        (API, True),
        ("claude-opus-4-7", True),
        ("bedrock/us.anthropic.claude-opus-4-7", False),
        ("claude-opus-4-5", False),
    ],
)
def test_a_prefix_shorter_than_the_models_minimum_is_not_cached(
    monkeypatch: pytest.MonkeyPatch, model: str, cached: bool
) -> None:
    # The provider takes the breakpoints of such a prompt and caches
    # nothing.  This one is between the 2,048 tokens of Claude Opus 4.7 on
    # the Anthropic API and its 4,096 on Bedrock, which are Claude Opus
    # 4.5's everywhere; Claude Haiku 5.5 caches from 512.
    cache = provider.PromptCache()
    system = _system("- Tail\n", user=USER * 20)
    first, second = (
        _run(monkeypatch, model, cache=cache, system_prompt=system)[1][0] for _task in range(2)
    )
    assert 2048 <= provider.prompt_tokens(first) < 4096
    written = provider.prompt_tokens(first) if cached else 0
    assert first["_usage"]["cache_creation_input_tokens"] == written
    assert second["_usage"]["cache_read_input_tokens"] == written
    assert second["_usage"]["cache_creation_input_tokens"] == 0


@pytest.mark.parametrize(
    ("model", "lifetime"),
    [
        ("claude-opus-4-5", HOUR),
        ("bedrock/us.anthropic.claude-opus-4-5-20251101-v1:0", HOUR),
        ("bedrock/us.anthropic.claude-sonnet-4-6", HOUR),
        ("bedrock/us.anthropic.claude-fable-5-2", HOUR),
        # Bedrock's table gives these five minutes only, and the stand-in
        # answers a ``ttl`` on them as Bedrock does: with a 400.
        ("bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0", FIVE_MINUTES),
        ("bedrock/us.anthropic.claude-opus-4-1-20250805-v1:0", FIVE_MINUTES),
        # A name with no parsable family (Claude 3's numeric slot); Bedrock
        # has retired it, so the test puts its catalog entry back.
        ("bedrock/us.anthropic.claude-3-haiku-20240307-v1:0", FIVE_MINUTES),
    ],
)
def test_only_a_model_that_takes_a_one_hour_lifetime_is_asked_for_one(
    monkeypatch: pytest.MonkeyPatch, model: str, lifetime: dict[str, str]
) -> None:
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_long_prefix", True)
    register_retired_bedrock_entries(monkeypatch)
    _agent, (request,), _recorder = _run(monkeypatch, model, system_prompt=_system("- Tail\n"))
    assert [block.get("cache_control") for block in request["system"]] == [lifetime, lifetime, None]


def note(entries: list[dict[str, Any]]) -> str:
    """Take a note.

    Args:
        entries: The entries of the note.
    """
    return f"noted {len(entries)}"


@pytest.mark.parametrize("model", [API, BEDROCK])
def test_the_adapters_own_blocks_are_no_callers_breakpoint(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    # A thinking block, a tool call and its result are plain data without
    # a breakpoint, so every request of the task keeps the levers' system
    # blocks.  What the model put into the call's arguments is data
    # whatever it is named: the provider reads no breakpoint there.
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_long_prefix", True)
    arguments = {"entries": [{"cache_control": [1, 2.5, None, True]}]}
    call = anthropic_server.tool_use_message("note", arguments, 0, "toolu_1")
    _agent, requests, _recorder = _run(
        monkeypatch, model, [{**call, "signature": "signed"}, *FINISH],
        system_prompt=_system("- Tail\n"), tools=[note],
        model_config={"thinking": {"type": "enabled", "budget_tokens": 2000}},
    )
    _asked, reply, result = requests[-1]["messages"]
    assert [block["type"] for block in reply["content"]] == ["thinking", "tool_use"]
    assert reply["content"][1]["input"] == arguments and result["content"][0]["type"] == (
        "tool_result"
    )
    for request in requests:
        assert [block.get("cache_control") for block in request["system"]] == [HOUR, HOUR, None]


@contextmanager
def _adapter(
    monkeypatch: pytest.MonkeyPatch, model: str, **model_config: Any
) -> Iterator[tuple[Any, list[dict[str, Any]]]]:
    """Yield the adapter of a caller that drives it itself, and the requests it gets taken.

    The caller's system prompt has the three parts and its conversation
    starts with one user message.  The stand-in is served as the provider
    and must take every request: its 400 is raised.
    """
    with anthropic_server.serve(FINISH, as_provider=True) as (url, requests):
        _point_at(monkeypatch, url)
        adapter = build_model(
            model, model_config={"system_instruction": _system("- Tail\n"), **model_config}
        )
        adapter.initialize("Finish now.")
        yield adapter, requests


_root_array = RootModel[list[dict[str, Any]]]
"""An array as a pydantic model, which the SDK sends as its list."""


def _sdk_objects(blocks: list[dict[str, Any]]) -> Any:
    """Return *blocks* as a caller holds them who writes no JSON: read-only mappings in a
    dict view, a breakpoint as the SDK's own model and a block without one saying so."""
    held = {}
    for at, block in enumerate(blocks):
        marker = block.get("cache_control")
        pin = BetaCacheControlEphemeral(**marker) if marker else anthropic.NOT_GIVEN
        held[at] = MappingProxyType({**block, "cache_control": pin})
    return held.values()


def _adapter_request(
    monkeypatch: pytest.MonkeyPatch,
    pinned: list[dict[str, str]],
    model: str = API,
    last_block: dict[str, str] | None = None,
    array: Callable[[list[dict[str, Any]]], Any] = list,
    **model_config: Any,
) -> dict[str, Any]:
    """Send one request of a caller that drives the adapter itself; return it as received.

    The caller's message has a block of its own for each breakpoint in
    *pinned*, then a last block, which carries the breakpoint *last_block*
    when one is given.  *array* makes what he holds his blocks and
    messages in.  The adapter's conversation holds lists, so anything
    else reaches the request as the ``messages`` of ``extra_body``.  No
    case here leaves the adapter a breakpoint to put on that message: it
    must arrive as he gave it.
    """
    content: list[dict[str, Any]] = [
        {"type": "text", "text": f"Pinned {at}.", "cache_control": marker}
        for at, marker in enumerate(pinned)
    ]
    content.append({"type": "text", "text": "Finish now."})
    if last_block is not None:
        content[-1]["cache_control"] = last_block
    if array is not list:
        messages = array([{"role": "user", "content": array(content)}])
        model_config.setdefault("extra_body", {})["messages"] = messages
    with _adapter(monkeypatch, model, **model_config) as (adapter, requests):
        adapter.conversation[0]["content"] = content
        adapter.generate()
    (request,) = requests
    assert request["messages"] == [{"role": "user", "content": content}]
    return request


def _pinned_tools(count: int, array: Callable[[list[dict[str, Any]]], Any]) -> dict[str, Any]:
    """Return the model configuration of a caller with *count* tools, a breakpoint on each."""
    schema = {"type": "object", "properties": {}}
    tools = [
        {
            "name": f"note_{at}", "description": "Take a note.", "input_schema": schema,
            "cache_control": FIVE_MINUTES,
        }
        for at in range(count)
    ]
    return {"extra_body": {"tools": array(tools)}} if tools else {}


class _NumberedTool(int, Mapping[str, Any]):
    """A caller's tool with a breakpoint, held as a number that is a mapping too: the SDK
    sends its entries."""

    def _tool(self) -> dict[str, Any]:
        tool: dict[str, Any] = _pinned_tools(self + 1, list)["extra_body"]["tools"][self]
        return tool

    def __getitem__(self, key: str) -> Any:
        return self._tool()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._tool())

    def __len__(self) -> int:
        return len(self._tool())


BEFORE_THE_LEVERS = [
    {"type": "text", "text": FRAMEWORK, "cache_control": FIVE_MINUTES},
    {"type": "text", "text": USER + "- Tail\n"},
]
BLANK_FIRST = SYSTEM_CACHE_BREAK.join([" \n", USER, "- Tail\n"])


@pytest.mark.parametrize("array", [list, tuple, iter, _sdk_objects, _root_array])
@pytest.mark.parametrize(
    ("model", "pinned", "tools", "caller", "system"),
    [
        (API, [FIVE_MINUTES], 0, {}, BEFORE_THE_LEVERS),
        (API, [], 1, {}, BEFORE_THE_LEVERS),
        (API, [], 0, {"cache_control": FIVE_MINUTES}, BEFORE_THE_LEVERS),
        (API, [], 0, {"tools": [_NumberedTool(0), _NumberedTool(1)]}, BEFORE_THE_LEVERS),
        # A prompt whose first part is blank had no breakpoint before the
        # levers; one on a later part would come in front of his hour.
        (API, [HOUR], 0, {"system_instruction": BLANK_FIRST}, " \n" + USER + "- Tail\n"),
        (BEDROCK, [FIVE_MINUTES], 2, {}, BEFORE_THE_LEVERS),
    ],
)
def test_a_caller_who_sets_a_breakpoint_gets_the_request_of_before_the_levers(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    pinned: list[dict[str, str]],
    tools: int,
    caller: dict[str, Any],
    system: str | list[dict[str, Any]],
    array: Callable[[list[dict[str, Any]]], Any],
) -> None:
    # A request carries four breakpoints and the provider refuses a fifth,
    # or a one-hour one behind a five-minute one.  Which of them a caller's
    # own leave free is his to know: the SDK serializes what he holds them
    # in (a tuple, a generator, its own models, a number that is a mapping)
    # and the adapter reads none of that.  So his request is the one of
    # before the levers, whatever they say: the text in front of the first
    # marker with one five-minute breakpoint, and the conversation's as it
    # was.  The provider takes it.
    requests = []
    for levers in (False, True):
        monkeypatch.setattr(DEFAULT_CONFIG, "cache_prompt_order", levers)
        monkeypatch.setattr(DEFAULT_CONFIG, "cache_long_prefix", levers)
        config = {**caller, **_pinned_tools(tools, array)}
        request = _adapter_request(monkeypatch, pinned, model, array=array, **config)
        requests.append({key: value for key, value in request.items() if key != "_usage"})
    before, now = requests
    assert before["system"] == system
    assert now == before


def _lazy_tools() -> Any:
    """Return a caller's tools as a lazy proxy: made anew, under the next name, whenever
    something asks what they are."""
    made = itertools.count()
    return LocalProxy(lambda: [{"name": f"note_{next(made)}", "input_schema": {"type": "object"}}])


def test_a_callers_value_is_not_asked_what_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    # ``isinstance`` makes a lazy proxy produce its value.  The adapter
    # leaves that to the SDK: with the cache on, the request names the
    # tool the proxy made at the same turn as with the cache off, where
    # nothing of the request is looked at.
    names = []
    for enable_cache in (False, True):
        caller = {"tools": _lazy_tools(), "enable_cache": enable_cache}
        with _adapter(monkeypatch, API, **caller) as (adapter, requests):
            adapter.generate()
        names.append(requests[0]["tools"][0]["name"])
    assert names[0] == names[1]


def test_the_provider_refuses_a_system_block_of_white_space(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Its answer of 2026-12-06 (evidence/OA/probes.json, N1/blank_system_block,
    # in the archive the stand-in names).  The adapter sends no such block:
    # a blank tail of the system prompt is left out.
    blank = {"system": [{"type": "text", "text": " \n"}]}
    with pytest.raises(anthropic.BadRequestError, match="must contain non-whitespace text"):
        _adapter_request(monkeypatch, [], extra_body=blank)
    with _adapter(monkeypatch, API, system_instruction=FRAMEWORK + SYSTEM_CACHE_BREAK + " \n") as (
        adapter, requests,
    ):
        adapter.generate()
    assert [block["text"] for block in requests[0]["system"]] == [FRAMEWORK]


@pytest.mark.parametrize(
    ("model", "caller", "refusal"),
    [
        # An hour on a Bedrock model that has none.
        (
            "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0", {"pinned": [HOUR]},
            "this model does not support a cache lifetime",
        ),
        # An automatic breakpoint of five minutes on a last block that asks for the hour.
        (
            API, {"pinned": [], "last_block": HOUR, "cache_control": FIVE_MINUTES},
            "they must have matching TTLs",
        ),
        # Five of his own, his hour after his five minutes, and a breakpoint
        # inside a tool result that has one itself.
        (API, {"pinned": [FIVE_MINUTES] * 5}, "A maximum of 4 blocks"),
        (API, {"pinned": [FIVE_MINUTES, HOUR]}, "must not come after a ttl='5m'"),
        (
            API, {"pinned": [], "extra_body": {"messages": [{"role": "user", "content": [{
                "type": "tool_result", "tool_use_id": "toolu_1", "cache_control": HOUR,
                "content": [{"type": "text", "text": "Done.", "cache_control": HOUR}],
            }]}]}},
            "may not be specified within `tool_result.content`",
        ),
    ],
)
def test_the_provider_refuses_what_only_a_callers_own_breakpoints_ask_for(
    monkeypatch: pytest.MonkeyPatch, model: str, caller: dict[str, Any], refusal: str
) -> None:
    # As before the levers: the adapter sends a caller's breakpoints as they are.
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_long_prefix", False)
    with pytest.raises(anthropic.BadRequestError, match=refusal):
        _adapter_request(monkeypatch, model=model, **caller)


def test_bedrock_refuses_an_automatic_breakpoint() -> None:
    # The adapter removes the field from its Bedrock requests, so this
    # request is the SDK client's own.
    with anthropic_server.serve(FINISH, as_provider=True) as (url, _requests):
        client = AnthropicBedrock(
            aws_access_key="key", aws_secret_key="secret", aws_region="us-east-1", base_url=url,
            max_retries=0,
        )
        with pytest.raises(anthropic.BadRequestError, match="no automatic caching"):
            client.messages.create(
                model="us.anthropic.claude-haiku-5-5", max_tokens=8,
                messages=[{"role": "user", "content": "Finish now."}],
                extra_body={"cache_control": FIVE_MINUTES},
            )


class _PingWaiter:
    """A long tool call that ends once the provider has billed two keep-alive pings."""

    def __init__(self, requests: list[dict[str, Any]]) -> None:
        self.requests = requests

    def _billed_pings(self) -> bool:
        return sum("_usage" in r for r in self.requests if not r.get("stream")) >= 2

    def slow_tool(self, timeout_seconds: int) -> str:
        """Wait for two billed pings (standing in for a long build) and report it.

        Args:
            timeout_seconds: Declared timeout; only its size matters to the keep-alive.
        """
        assert wait_for(self._billed_pings, timeout=60), self.requests
        return f"waited with timeout {timeout_seconds}"


@pytest.mark.parametrize("model", [API, BEDROCK])
def test_a_keep_alive_ping_reads_the_shared_parts_and_writes_none_of_them(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_long_prefix", True)
    monkeypatch.setattr(keepalive, "KEEP_ALIVE_INTERVAL_SECONDS", 0.3)
    script = [
        anthropic_server.tool_use_message("slow_tool", {"timeout_seconds": 600}, 0, "toolu_1"),
        *FINISH,
    ]
    # The tool waits on the provider's record instead of sleeping a fixed
    # second, so a loaded machine cannot end the call before any ping.
    with anthropic_server.serve(script, cache=provider.PromptCache()) as (url, requests):
        _point_at(monkeypatch, url)
        KISSAgent("cache-levers").run(
            model_name=model, prompt_template="Finish now.", max_budget=500.0, verbose=False,
            system_prompt=_system("- Tail\n"), tools=[_PingWaiter(requests).slow_tool],
        )
    step, *pings = requests[:-1]
    assert pings and step["stream"] and not any(ping.get("stream") for ping in pings)
    # A ping sends the blocks of the step, lifetimes included, so it reads
    # all the step left in the cache.  What it writes is of its own end (the
    # reply and, where the breakpoint is the automatic one, the placeholder
    # result), for five minutes.
    assert all(ping["system"] == step["system"] for ping in pings)
    assert step["system"][0]["cache_control"] == HOUR
    first, *later = [ping["_usage"] for ping in pings]
    kept = provider.prompt_tokens(step)
    assert first["cache_read_input_tokens"] == kept
    assert first["cache_creation"]["ephemeral_1h_input_tokens"] == 0
    assert 0 < first["cache_creation_input_tokens"] <= provider.prompt_tokens(pings[0]) - kept
    # The pings after it are the same request: they read that too and write nothing.
    for usage in later:
        assert usage["cache_read_input_tokens"] == kept + first["cache_creation_input_tokens"]
        assert usage["cache_creation_input_tokens"] == 0


def _bedrock_session(
    monkeypatch: pytest.MonkeyPatch, model: str, steps: int
) -> tuple[KISSAgent, list[dict[str, Any]], _Recorder]:
    """Run *steps* large tool calls and a finish on Bedrock, with both clearing rules scaled down.

    The bulk rule clears past 40,000 tokens of context, keeps 5 tool calls
    and wants 20,000 tokens gone (for a model whose cache write costs fifty
    cache reads); the thresholds of the Compaction settings start at 40,000
    tokens and step by 20,000.
    """
    monkeypatch.setattr(DEFAULT_CONFIG, "context_edit_trigger_tokens", 40_000)
    monkeypatch.setattr(DEFAULT_CONFIG, "context_edit_keep_tool_uses", 5)
    monkeypatch.setattr(DEFAULT_CONFIG, "context_edit_clear_at_least", 20_000)
    monkeypatch.setattr(DEFAULT_CONFIG, "compaction_start_tokens", 40_000)
    monkeypatch.setattr(DEFAULT_CONFIG, "compaction_step_tokens", 20_000)
    script = [
        anthropic_server.tool_use_message("long_output", {}, 0, f"toolu_{at}")
        for at in range(steps)
    ]
    agent, requests, recorder = _run(
        monkeypatch, model, [*script, *FINISH], tools=[long_output], max_steps=steps + 5
    )
    assert len(requests) == len(recorder.steps("llm_call")) == steps + 1
    return agent, requests, recorder


@pytest.mark.parametrize(
    ("model", "thinking_kept"),
    [
        ("bedrock/us.anthropic.claude-fable-5-2", 0),
        # Signed over the block alone: the reply the pending result answers keeps its own.
        ("bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0", 1),
    ],
)
def test_with_the_lever_a_bedrock_session_is_cleared_rarely_and_in_bulk(
    monkeypatch: pytest.MonkeyPatch, model: str, thinking_kept: int
) -> None:
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_bulk_stubbing", True)
    agent, requests, recorder = _bedrock_session(monkeypatch, model, steps=70)
    assert agent.model.clears_tool_uses_in_bulk()
    clears = [e for e in recorder.events if e["type"] == "compaction"]
    assert len(clears) >= 2
    for event in clears:
        # The rule of the Anthropic API: no steady-state target, the last 5
        # results the model saw and the one it has not seen yet stay whole,
        # and the reasoning written before the edit goes with it; the
        # provider, which checks what Claude Fable 5.2 sends back, took
        # every request.
        assert event["target_tokens"] is None and event["reasoning_blocks"] > 0
        request = requests[event["step"] - 1]
        results = _blocks(request, "tool_result")
        assert sum(not r["content"].startswith(STUB_PREFIX) for r in results) == 6
        assert len(_blocks(request, "thinking")) == thinking_kept
    # Between two clears a request is the one before it with new messages
    # at its end: the cache is written again at the clears only.
    assert _cache_rewrites(recorder) == ([e["step"] for e in clears], [])


def test_without_the_lever_a_bedrock_session_keeps_the_compaction_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_bulk_stubbing", False)
    agent, requests, recorder = _bedrock_session(
        monkeypatch, "bedrock/us.anthropic.claude-fable-5-2", steps=70
    )
    assert not agent.model.clears_tool_uses_in_bulk()
    clears = [e for e in recorder.events if e["type"] == "compaction"]
    assert clears
    for event in clears:
        # The thresholds report the steady-state target and keep 6 results.
        assert event["target_tokens"] is not None
        results = _blocks(requests[event["step"] - 1], "tool_result")
        assert sum(not r["content"].startswith(STUB_PREFIX) for r in results) == 7
    # A model on the Anthropic API follows its own rule whatever the lever
    # says, and no model does once the trigger is off.
    api = build_model("claude-fable-5-2")
    assert api.clears_tool_uses_in_bulk()
    monkeypatch.setattr(DEFAULT_CONFIG, "cache_bulk_stubbing", True)
    assert api.clears_tool_uses_in_bulk() and agent.model.clears_tool_uses_in_bulk()
    monkeypatch.setattr(DEFAULT_CONFIG, "context_edit_trigger_tokens", 0)
    assert not api.clears_tool_uses_in_bulk() and not agent.model.clears_tool_uses_in_bulk()
