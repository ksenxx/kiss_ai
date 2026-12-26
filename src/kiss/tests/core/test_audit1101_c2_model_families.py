# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A model's family is its vendor whatever the route serves it (audit C2, F4).

``gpt-6-astra`` (OpenAI's own API) and ``openrouter/openai/gpt-6-astra`` are
one model, so the provider twin is neither a second opinion nor a fail-over
of "another family".  No code is patched: the credentials are set through
the configuration the routing reads.

Two configurations of one model are one worker exactly when its provider
is asked for the same reasoning: the tests of the ``endpoints`` fixture
send real turns to local endpoints and compare the model, the effort and
the thinking those received with ``same_model_and_effort`` (the findings
of the 2026-12-20 effort audit: F2 to F8).
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
from google.genai import types

from kiss.core import config as config_module
from kiss.core.models import codex_model, model_info
from kiss.core.models.anthropic_model import AnthropicModel
from kiss.core.models.claude_code_model import ClaudeCodeModel
from kiss.core.models.codex_model import CodexModel
from kiss.core.models.gemini_model import GeminiModel
from kiss.core.models.model_families import (
    fallback_of_another_family,
    family_of,
    other_family_model,
    other_worker_model,
    same_family,
    same_model_and_effort,
)
from kiss.core.models.model_info import (
    _NATIVE_PROVIDERS,
    OPENAI_COMPATIBLE_PROVIDERS,
    _configured_providers,
    _read_my_models,
    bedrock_model_id,
    custom_model_config,
    delete_custom_model,
    model,
    registered_bedrock_model,
    save_custom_model,
)
from kiss.tests.core.models.anthropic_sse_harness import (
    ScriptedAnthropicServer,
    text_message_stream,
)
from kiss.tests.core.models.gemini_sse_harness import GeminiScript, chunk, serve, text_part
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer


def _configure_only(monkeypatch: pytest.MonkeyPatch, *api_key_names: str) -> None:
    """Blank every HTTP provider credential, then set the named ones."""
    for provider in OPENAI_COMPATIBLE_PROVIDERS:
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, provider.api_key_name, "")
    for _prefix, _label, api_key_name in _NATIVE_PROVIDERS:
        if api_key_name is not None:
            monkeypatch.setattr(config_module.DEFAULT_CONFIG, api_key_name, "")
    for api_key_name in api_key_names:
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, api_key_name, "configured-for-test")


@pytest.mark.parametrize(
    ("model_name", "family"),
    [
        ("openrouter/moonshotai/kimi-k3", "moonshot"),
        ("openrouter/~moonshotai/kimi-latest", "moonshot"),
        ("openrouter/z-ai/glm-4.7", "z-ai"),
    ],
)
def test_family_names(model_name: str, family: str) -> None:
    """The family is the vendor's name under OpenRouter's spellings, the ``~`` alias included."""
    assert family_of(model_name) == family


def test_a_provider_twin_is_no_second_opinion(monkeypatch: pytest.MonkeyPatch) -> None:
    """With OpenAI and OpenRouter configured, GPT's OpenRouter twin is not another family."""
    _configure_only(monkeypatch, "OPENAI_API_KEY", "OPENROUTER_API_KEY")
    chosen = other_family_model("gpt-6-astra")
    assert chosen is not None and chosen != "openrouter/openai/gpt-6-astra", chosen
    assert not same_family(chosen, "gpt-6-astra"), chosen


@pytest.mark.parametrize(
    ("model_name", "own_key", "twin"),
    [
        ("gpt-6-astra", "OPENAI_API_KEY", "openrouter/openai/gpt-6-astra"),
        ("gemini-3.1-pro-preview", "GEMINI_API_KEY", "openrouter/google/gemini-3.1-pro-preview"),
    ],
)
def test_fail_over_prefers_a_configured_other_family_to_the_twin(
    monkeypatch: pytest.MonkeyPatch, model_name: str, own_key: str, twin: str
) -> None:
    """The declared OpenRouter twin loses to a configured model of another family.

    The caller's own provider, OpenRouter (the twin's route) and Anthropic
    are configured: the fail-over must be the Anthropic model, not the
    twin that shares the refusal, filter or cap that triggered it.
    """
    _configure_only(monkeypatch, own_key, "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY")
    assert fallback_of_another_family(model_name) == "claude-opus-5-5", twin


def _put_on_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *clis: str) -> None:
    """Make ``PATH`` hold only the named CLIs, as executables that are looked up and never run.

    The ``codex`` of an installed Codex desktop app is found without ``PATH``: it is hidden too.
    """
    for cli in clis:
        executable = f"{cli}.cmd" if sys.platform == "win32" else cli
        (tmp_path / executable).touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(codex_model, "_UI_CANDIDATE_PATHS", ())


_BEDROCK = "AWS_BEARER_TOKEN_BEDROCK"


@pytest.mark.parametrize(
    ("model", "keys", "clis", "expected"),
    [
        ("gpt-6-astra", f"OPENAI_API_KEY {_BEDROCK}", "", ""),
        ("gpt-6-astra", f"OPENAI_API_KEY {_BEDROCK}", "claude", "cc/opus"),
        ("gemini-3.1-pro-preview", f"GEMINI_API_KEY {_BEDROCK}", "codex", "codex/default"),
        ("gpt-6-astra", f"OPENAI_API_KEY {_BEDROCK}", "claude codex", "cc/opus"),
    ],
)
def test_a_native_route_is_a_second_opinion_only_where_there_was_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model: str, keys: str, clis: str, expected: str
) -> None:
    """Bedrock answers only an installation without another family (audit C5, F1).

    Without a CLI, OpenAI plus Bedrock was told no other family is
    configured (``""``: the strongest Bedrock model registered); with one,
    the CLI model stays the answer.
    """
    _put_on_path(monkeypatch, tmp_path, *clis.split())
    _configure_only(monkeypatch, *keys.split())
    assert other_family_model(model) == (expected or registered_bedrock_model(cheapest=False))


def _openai_reply(request: Request) -> Reply:
    """Responder: a complete reply of the API the request is for, Responses or Chat Completions."""
    if request.path.endswith("/responses"):
        text = {"type": "output_text", "text": "ok", "annotations": []}
        message = {"type": "message", "id": "m", "role": "assistant", "status": "completed"}
        return Reply(
            json_body={
                "id": "r",
                "object": "response",
                "status": "completed",
                "model": "gpt-6-astra",
                "output": [message | {"content": [text]}],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            }
        )
    message = {"role": "assistant", "content": "ok"}
    choice = {"index": 0, "message": message, "finish_reason": "stop"}
    return Reply(
        json_body={
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-6-astra",
            "choices": [choice],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )


def _finish(result: str) -> str:
    """Finish the task with *result*: the tool of a turn that has tools."""
    return result


_GEMINI_THINKING = ("thinking_level", "thinkingLevel", "thinking_budget", "thinkingBudget")
"""The fields of a Gemini request's ``thinkingConfig`` that say how much to think."""


class _Endpoints:
    """Local endpoints of the three API styles, each recording the requests it receives."""

    def __init__(
        self, anthropic: ScriptedAnthropicServer, gemini: GeminiScript, openai: ScriptedOpenAIServer
    ) -> None:
        self.anthropic, self.gemini, self.openai = anthropic, gemini, openai

    def route(self, responses_api: bool | None) -> dict[str, Any]:
        """The configuration that sends a GPT to the local endpoint over one OpenAI API.

        ``None``: no configuration, for a model whose provider's endpoint is the local one.
        """
        if responses_api is None:
            return {}
        url = self.openai.base_url
        return {"base_url": url, "api_key": "k", "use_responses_api": responses_api}

    def sent(self, name: str, config: dict[str, Any], tools: bool = False) -> tuple[Any, Any, Any]:
        """Run one turn of *name* under *config*; return what its endpoint was asked for.

        The adapter is the one the model factory builds for the pair.
        The answer is the model, the effort and the thinking beside it,
        each read off the field of the API the request went to: the
        ``reasoning`` of a Responses request, the ``reasoning_effort`` of
        a Chat Completions one, which has no field for a budget.  A
        Claude request without ``thinking`` asks for none; Gemini's
        model is in its URL.
        """
        turn = model(name, model_config=config)
        try:
            turn.initialize("hi")
            if tools:
                turn.generate_and_process_with_tools({"finish": _finish})
            else:
                turn.generate()
        finally:
            turn.client.close()  # type: ignore[attr-defined]
        if isinstance(turn, AnthropicModel):
            body = self.anthropic.requests[-1]
            thinking = body.get("thinking") or {"type": "disabled"}
            effort = (body.get("output_config") or {}).get("effort")
            return body["model"], effort, (thinking["type"], thinking.get("budget_tokens"))
        if isinstance(turn, GeminiModel):
            body = self.gemini.requests[-1].get("generationConfig", {}).get("thinkingConfig") or {}
            asked = [body[field] for field in _GEMINI_THINKING if body.get(field) is not None]
            return None, asked[0] if asked else None, None
        request = self.openai.requests[-1]
        if request.path.endswith("/responses"):
            reasoning = request.body.get("reasoning") or {}
            budget = (reasoning.get("enabled"), reasoning.get("max_tokens"))
            return request.body["model"], reasoning.get("effort"), budget
        return request.body["model"], request.body.get("reasoning_effort"), (None, None)

    def asked_for(self, name: str, config: dict[str, Any]) -> Any:
        """Return the reasoning effort one turn of *name* under *config* asks its endpoint for."""
        return self.sent(name, config)[1]


@pytest.fixture
def endpoints(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Endpoints]:
    """The three local endpoints, configured as the endpoints of their providers."""
    _configure_only(monkeypatch, "ANTHROPIC_API_KEY", "GEMINI_API_KEY")
    with (
        ScriptedAnthropicServer(text_message_stream()) as anthropic,
        ScriptedOpenAIServer(_openai_reply) as openai,
        contextlib.contextmanager(serve)() as (gemini_url, gemini),
    ):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", anthropic.base_url)
        monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", gemini_url)
        gemini.play([chunk([text_part("ok")], finish_reason="STOP")])
        yield _Endpoints(anthropic, gemini, openai)


_LOW = types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)


def _gemini_body(**thinking: Any) -> dict[str, Any]:
    """A configuration whose ``extra_body`` puts *thinking* in a Gemini request's body."""
    return {"http_options": {"extra_body": {"generationConfig": {"thinkingConfig": thinking}}}}


REASONING: dict[str, list[tuple[dict[str, Any], Any]]] = {
    "claude-opus-5-5": [
        ({}, "high"),
        ({"output_config": {"effort": "high"}}, "high"),
        ({"output_config": {"effort": "low"}}, "low"),
        ({"reasoning_effort": "low"}, "low"),
        ({"reasoning_effort": "max", "output_config": {"effort": "low"}}, "max"),
        ({"reasoning": {"effort": "low"}}, "high"),
        ({"reasoning_effort": None, "output_config": {"effort": None}}, "high"),
        ({"reasoning_effort": None, "output_config": {"effort": "low"}}, "low"),
        ({"extra_body": {"output_config": {"effort": "low"}}}, "low"),
        ({"reasoning_effort": "low", "extra_body": {"output_config": {"effort": "max"}}}, "max"),
    ],
    "gemini-3-flash-preview": [
        ({}, "HIGH"),
        ({"reasoning_effort": "xhigh"}, "HIGH"),
        ({"reasoning_effort": "max"}, "HIGH"),
        ({"reasoning_effort": "low"}, "LOW"),
        ({"thinking_config": {"thinking_level": "low"}}, "LOW"),
        ({"thinking_config": {"thinkingLevel": "low"}}, "LOW"),
        ({"thinking_config": _LOW}, "LOW"),
        ({"reasoning_effort": "max", "thinking_config": _LOW}, "HIGH"),
        ({"thinking_config": {"thinking_budget": 512}}, 512),
        ({"thinking_config": {"thinking_budget": 0}}, 0),
        ({"reasoning_effort": None, "thinking_config": {"thinking_level": None}}, "HIGH"),
        ({"reasoning_effort": "", "thinking_config": _LOW}, "LOW"),
        ({"reasoning_effort": None, "thinking_config": {"thinking_level": "low"}}, "LOW"),
        ({"reasoning_effort": "XHIGH"}, "HIGH"),
        ({"reasoning_effort": "Low"}, "LOW"),
        ({"thinking_config": {"thinking_level": "xhigh"}}, "XHIGH"),
        ({"thinking_config": {"thinking_budget": "0512"}}, 512),
        ({"thinking_config": {"thinkingBudget": 512.0}}, 512),
        (_gemini_body(thinkingLevel="LOW"), "LOW"),
        ({"http_options": {"extra_body": {"generationConfig": {"thinkingConfig": None}}}}, None),
    ],
    "gemini-4-neon": [
        ({}, "HIGH"),
        ({"reasoning_effort": "high"}, "HIGH"),
        ({"reasoning_effort": "xhigh"}, "XHIGH"),
        ({"reasoning_effort": "max"}, "XHIGH"),
        ({"reasoning_effort": "low"}, "LOW"),
        ({"reasoning_effort": "XHIGH"}, "XHIGH"),
        ({"thinking_config": {"thinking_level": "xhigh"}}, "XHIGH"),
    ],
    "gemini-2.5-flash": [
        ({}, None),
        ({"thinking_config": {"thinking_budget": 2000}}, 2000),
        (_gemini_body(thinkingBudget=2000), 2000),
        (_gemini_body(thinkingLevel="LOW"), "LOW"),
        ({"reasoning_effort": "low"}, "LOW"),
    ],
    "gpt-6-astra": [
        ({}, "high"),
        ({"reasoning": {"effort": "low"}}, "low"),
        ({"reasoning_effort": "low"}, "low"),
        ({"reasoning_effort": "high", "reasoning": {"effort": "low"}}, "high"),
        ({"reasoning_effort": None}, None),
        ({"reasoning": {"effort": None}}, None),
        ({"reasoning_effort": None, "reasoning": {"effort": "low"}}, "low"),
    ],
}
"""Per model, each configuration with the reasoning its provider is asked for under it.

The catalog runs the models at ``high``, but ``gemini-2.5-flash``, which
it lists no level for.  A provider's own spelling
of the effort (``output_config.effort``, ``thinking_config``,
``reasoning.effort``) ranks between the portable ``reasoning_effort`` and
the catalog's level, and means nothing to another provider's adapter.
Gemini runs a portable ``xhigh`` or ``max`` at the model's top level,
however it is cased: ``high`` on ``gemini-3-flash-preview``, ``xhigh``
on ``gemini-4-neon``.  A level in its own spelling goes out as given, an
``xhigh`` to a model that lacks it too (audit F2); a budget is its
number of tokens, however that is written (F7).  A null
setting is none (to Gemini, an empty portable one too), except to the
OpenAI adapters: they take a key that is there for the caller's choice
and ask for no effort, which is the provider's default, unless the other
spelling names a level.  What ``extra_body`` puts in the request stands
for the adapter's field (F6), a null for a request that names no level.
"""


@pytest.mark.parametrize(
    ("name", "responses_api"),
    [
        ("claude-opus-5-5", None),
        ("gemini-3-flash-preview", None),
        ("gemini-4-neon", None),
        ("gemini-2.5-flash", None),
        ("gpt-6-astra", True),
        ("gpt-6-astra", False),
    ],
    ids=[
        "anthropic",
        "gemini",
        "gemini-xhigh",
        "gemini-no-level",
        "openai-responses",
        "openai-chat-completions",
    ],
)
def test_one_effort_is_one_reasoning_asked_of_the_provider(
    name: str, responses_api: bool | None, endpoints: _Endpoints
) -> None:
    """Two configurations are one worker exactly when the provider is asked for the same reasoning.

    The effort was read from ``reasoning_effort`` and the catalog alone:
    a provider's own setting was ignored (two sub-agents at native ``low``
    and ``high`` passed for one worker, native and portable ``low`` for
    two) and Gemini's ``xhigh`` and ``max``, both sent as ``high``, for
    three.  Then ``xhigh`` and ``max`` were always ``high`` to Gemini,
    which made ``gemini-4-neon`` at ``xhigh`` and at ``high`` one worker
    though the first is sent ``xhigh``.  ``gpt-6-astra`` goes through
    each of the two OpenAI APIs.  The 2026-12-20 audit added the
    spellings the check and Gemini's adapter read apart (``XHIGH``, a
    native ``xhigh``, a budget of ``"0512"``) and the efforts
    ``extra_body`` puts in a request, which the check did not read at all.
    """
    route = endpoints.route(responses_api)
    turns = [(route | config, asked) for config, asked in REASONING[name]]
    for config, asked in turns:
        assert endpoints.asked_for(name, config) == asked, config
    for (config_a, asked_a), (config_b, asked_b) in itertools.combinations(turns, 2):
        same = same_model_and_effort(name, name, config_a, config_b)
        assert same == (asked_a == asked_b), (config_a, config_b)


_BUDGET = {"type": "enabled", "budget_tokens": 32000}
_OFF = {"type": "disabled"}

SENT: list[tuple[str, bool | None, int, list[dict[str, Any]]]] = [
    (
        "claude-sonnet-4-5",
        None,
        4,
        [
            {},
            {"thinking": {"type": "enabled", "budget_tokens": 10000}},
            {"thinking": _BUDGET},
            {"extra_body": {"thinking": _BUDGET}},
            {"thinking": _OFF},
            {"thinking": None},
            {"extra_body": {"thinking": _OFF}},
            {"max_tokens": 1000},
            {"max_tokens": 4096},
            {"thinking": {"type": "enabled", "budget_tokens": 4095}},
        ],
    ),
    (
        "claude-opus-5-5",
        None,
        4,
        [
            {},
            {"thinking": {"type": "adaptive"}},
            {"thinking": _BUDGET},
            {"extra_body": {"output_config": {"effort": "low"}}},
            {"extra_body": {"model": "claude-sonnet-4-5"}},
        ],
    ),
    (
        "gpt-6-astra",
        True,
        6,
        [
            {},
            {"extra_body": {"reasoning_effort": "low"}},
            {"extra_body": {"reasoning": {"effort": "low"}}},
            {"reasoning_effort": "low"},
            {"reasoning": {"max_tokens": 4000}},
            {"extra_body": {"reasoning": {"max_tokens": 4000}}},
            {"reasoning": {"enabled": False}},
            {"extra_body": {"model": "gpt-5.5"}},
        ],
    ),
    (
        "gpt-6-astra",
        False,
        3,
        [
            {},
            {"extra_body": {"reasoning": {"effort": "low"}}},
            {"reasoning": {"max_tokens": 4000}},
            {"extra_body": {"reasoning_effort": "low"}},
            {"reasoning_effort": "low"},
            {"extra_body": {"model": "gpt-5.5"}},
        ],
    ),
]
"""Per model and OpenAI API: how many workers its configurations are, and the configurations.

``claude-sonnet-4-5`` thinks on a budget of 10,000 tokens unless told
otherwise, or on what ``max_tokens`` leaves it: one token less, and
not at all on fewer than 1,024.  ``claude-opus-5-5`` thinks as much as
it sees fit.  The SDKs lay ``extra_body`` over the request key by key,
so its ``reasoning`` is the whole of a Responses request's, and no
setting at all to Chat Completions, whose adapter also sends no
``reasoning`` but the effort.
"""


@pytest.mark.parametrize(
    ("name", "responses_api", "workers", "configs"),
    SENT,
    ids=["claude-budget", "claude-effort", "openai-responses", "openai-chat-completions"],
)
def test_one_worker_is_one_model_effort_and_thinking_in_the_request(
    name: str,
    responses_api: bool | None,
    workers: int,
    configs: list[dict[str, Any]],
    endpoints: _Endpoints,
) -> None:
    """Two configurations are one worker exactly when their requests ask one model for the same.

    The check read the effort alone, and off the configuration: a
    thinking budget or switch was sent and not compared, so a child that
    thinks on 32,000 tokens was refused as its caller's double (audit
    F8), and the model and the effort ``extra_body`` lays over the
    request went unread (F6).  A name with a stray space was sent as it
    stood, to no model, and read as the model without it (F7).
    """
    route = endpoints.route(responses_api)
    sent = [endpoints.sent(name, route | config) for config in configs]
    assert len(set(sent)) == workers, sent
    for a, b in itertools.combinations(range(len(configs)), 2):
        same = same_model_and_effort(name, name, route | configs[a], route | configs[b])
        assert same == (sent[a] == sent[b]), (configs[a], configs[b])
    assert endpoints.sent(f"{name} ", route) == sent[0]
    assert same_model_and_effort(f"{name} ", name, route, route)


_R1 = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"


def test_a_tool_turn_of_the_chat_adapter_asks_as_its_endpoint_takes_it(
    endpoints: _Endpoints,
) -> None:
    """The effort of a run is the one its tool turns carry (audit F3).

    The Chat Completions adapter sends a turn that has tools and an
    effort to OpenAI's Responses API, and where ``use_responses_api``
    forbids that, without the effort, which OpenAI refuses beside tools.
    OpenRouter takes the two together, and a DeepSeek R1 model gets its
    tools as text, in a request that has none and keeps its effort
    there too.  The check read the effort of a request without
    tools, so two runs that differ in an effort neither is sent passed
    for two workers.  The local endpoint is each vendor's by its URL
    (``openai_compatible_provider_for_base_url``).
    """
    root = endpoints.openai.base_url.removesuffix("/v1")
    high: dict[str, Any] = {"api_key": "k", "reasoning_effort": "high"}
    openai = high | {"base_url": f"{root}/api.openai.com/v1"}
    chat_only = openai | {"use_responses_api": False}
    turns: list[tuple[str, dict[str, Any], str, str | None]] = [
        ("chat-model", openai, "responses", "high"),
        ("chat-model", chat_only, "completions", None),
        ("chat-model", high | {"base_url": f"{root}/openrouter.ai/api/v1"}, "completions", "high"),
        (_R1, chat_only, "completions", "high"),
    ]
    for name, config, api, effort in turns:
        low = config | {"reasoning_effort": "low"}
        sent = endpoints.sent(name, config, tools=True)
        request = endpoints.openai.requests[-1]
        assert (request.path.rsplit("/", 1)[-1], sent[1]) == (api, effort)
        as_text = "**finish**" in str(request.body.get("messages"))
        assert as_text == (name == _R1) == ("tools" not in request.body)
        one_worker = sent == endpoints.sent(name, low, tools=True)
        assert same_model_and_effort(name, name, config, low) == one_worker == (effort is None)


def test_a_gemini_xhigh_alias_is_one_worker_with_its_model_at_max(endpoints: _Endpoints) -> None:
    """The catalog's ``gemini-4-neon-xhigh`` is sent ``xhigh``, as its model at ``max`` is.

    A second alias on a name is none the catalog lists: the name has no
    level of its own and tops out at ``high``, where the check read
    ``xhigh`` off it (audit F7).  A thinking configuration the SDK
    refuses sends nothing, whatever it holds.
    """
    max_effort = {"reasoning_effort": "max"}
    assert endpoints.asked_for("gemini-4-neon-xhigh", {}) == "XHIGH"
    assert endpoints.asked_for("gemini-4-neon-high", {}) == "HIGH"
    assert same_model_and_effort("gemini-4-neon-xhigh", "gemini-4-neon", None, max_effort)
    assert not same_model_and_effort("gemini-4-neon-xhigh", "gemini-4-neon-high")
    stacked = "gemini-4-neon-high-xhigh"
    assert endpoints.asked_for(stacked, {}) is None
    assert endpoints.asked_for(stacked, max_effort) == "HIGH"
    assert same_model_and_effort(stacked, stacked, max_effort, {"reasoning_effort": "high"})
    assert not same_model_and_effort(stacked, stacked, max_effort, None)
    refused = [{"thinking_config": {"thinking_budget": budget}} for budget in ("some", "more")]
    for config in refused:
        with pytest.raises(ValueError, match="thinking_budget"):
            endpoints.asked_for("gemini-4-neon", config)
    assert same_model_and_effort("gemini-4-neon", "gemini-4-neon", *refused)


def test_an_xhigh_alias_registered_since_the_start_counts_for_adapter_and_check_alike(
    endpoints: _Endpoints, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A model's top level is read off the registry as it is now, by both.

    ``gemini-3-flash-preview`` has no ``-xhigh`` alias in the catalog and
    runs ``xhigh`` at ``high``.  With one added to ``MY_MODELS.json``
    while the process runs, the check took ``xhigh`` for a level of the
    model while the adapter, which knew the catalog as it was loaded,
    went on sending ``high``.
    """
    name, xhigh = "gemini-3-flash-preview", {"reasoning_effort": "xhigh"}
    high = {"reasoning_effort": "high"}
    monkeypatch.setattr(model_info, "USER_MY_MODELS_PATH", tmp_path / "MY_MODELS.json")
    assert endpoints.asked_for(name, xhigh) == "HIGH"
    assert same_model_and_effort(name, name, xhigh, high)
    alias = {"alias_of": name, "thinking": "xhigh", "context_length": 1048576}
    prices = {"input_price_per_1M": 0.5, "output_price_per_1M": 3.0}
    (tmp_path / "MY_MODELS.json").write_text(json.dumps({f"{name}-xhigh": alias | prices}))
    assert endpoints.asked_for(name, xhigh) == "XHIGH"
    assert not same_model_and_effort(name, name, xhigh, high)
    assert endpoints.asked_for(f"{name}-xhigh", {}) == "XHIGH"
    assert same_model_and_effort(f"{name}-xhigh", name, None, xhigh)


@pytest.mark.parametrize(
    ("name", "asked", "run"),
    [("cc/claude-opus-4-6", "xhigh", "high"), ("openrouter/openai/gpt-5.5", "max", "xhigh")],
)
def test_a_level_a_model_lacks_is_the_highest_it_has_below(name: str, asked: str, run: str) -> None:
    """Claude Code and OpenRouter's OpenAI models run a level the model lacks lower (F4, F5).

    Both take every level and say nothing: the catalog lists ``high`` and
    ``max`` for ``cc/claude-opus-4-6`` and nothing above ``xhigh`` for
    ``openrouter/openai/gpt-5.5``.  The check took the level asked for
    another worker than the one it is run as.  No request shows it: the
    lowering is the CLI's and OpenRouter's own, as the notes of
    ``ClaudeCodeModel._effort_level`` and ``update_models.py`` record.
    """
    for key in ("reasoning_effort", "run_effort"):
        assert same_model_and_effort(name, name, {key: asked}, {key: run})
        assert same_model_and_effort(name, f"{name}-{run}", {key: asked})
        assert not same_model_and_effort(name, name, {key: asked}, {key: "low"})
    # A level stays itself on a model the catalog lists none for, and at a gateway,
    # which is sent the name and the level as they are.
    levels = ({"reasoning_effort": asked}, {"reasoning_effort": run})
    unlisted = "cc/opus" if name.startswith("cc/") else "openrouter/openai/gpt-5.1"
    assert not same_model_and_effort(unlisted, unlisted, *levels)
    gateway = {"base_url": _GATEWAY, "api_key": "k"}
    assert not same_model_and_effort(name, name, gateway | levels[0], gateway | levels[1])


def test_the_model_a_request_names_is_the_one_asked(endpoints: _Endpoints) -> None:
    """The model ``extra_body`` names is the worker: its default thinking and its levels count.

    A request of ``claude-opus-4-5`` that names ``claude-opus-5-5``
    carries the thinking budget of the first, where ``claude-opus-5-5``
    thinks as it sees fit: the check held the budget against the default
    of the model the run is named for and took the two for one worker.
    OpenRouter lowers a level for the OpenAI model it is asked for (F5),
    under whatever name and ``base_url`` the request reaches it: the
    check lowered it by the name of the run, and only in a run without
    a ``base_url`` (review of the 2026-12-20 fixes).
    """
    as_opus = {"extra_body": {"model": "claude-opus-5-5"}}
    budget = endpoints.sent("claude-opus-4-5", as_opus)
    adaptive = endpoints.sent("claude-opus-5-5", {})
    assert (budget[:2], budget[2] == adaptive[2]) == (adaptive[:2], False)
    assert not same_model_and_effort("claude-opus-4-5", "claude-opus-5-5", as_opus)
    root = endpoints.openai.base_url.removesuffix("/v1")
    at_max = {"base_url": f"{root}/openrouter.ai/api/v1", "api_key": "k", "reasoning_effort": "max"}
    gpt, claude = "openrouter/openai/gpt-5.5", "openrouter/anthropic/claude-opus-5.5"
    as_gpt = at_max | {"extra_body": {"model": "openai/gpt-5.5"}}
    assert endpoints.sent(gpt, at_max) == endpoints.sent(claude, as_gpt)
    for name, config in ((gpt, at_max), (claude, as_gpt)):
        assert same_model_and_effort(name, gpt, config, {"reasoning_effort": "xhigh"})
    assert not same_model_and_effort(claude, claude, at_max, at_max | {"reasoning_effort": "xhigh"})


def test_the_codex_cli_reads_no_effort_but_the_portable_one() -> None:
    """``CodexModel._effort_level`` knows ``reasoning_effort`` and the catalog only."""
    native = {"reasoning": {"effort": "low"}, "output_config": {"effort": "low"}}
    assert same_model_and_effort("codex/default", "codex/default", native)
    assert not same_model_and_effort("codex/default", "codex/default", {"reasoning_effort": "low"})


def _launch(name: str) -> list[str]:
    """The command line the factory's adapter for *name* starts its CLI with."""
    adapter = model(name)
    assert isinstance(adapter, ClaudeCodeModel | CodexModel)
    return adapter._build_cli_args("prompt-file")


@pytest.mark.parametrize("base", ["cc/opus", "cc/sonnet", "codex/gpt-6-astra"])
def test_an_unlisted_xhigh_alias_is_another_worker_only_when_its_cli_is_launched_apart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, base: str
) -> None:
    """``cc/opus-xhigh`` is ``cc/opus``: Claude Code gets the same model and no effort for both.

    The catalog lists none of these aliases.  The Codex CLI's adapter reads
    the level off the suffix (``model_reasoning_effort="xhigh"``); Claude
    Code's sends ``--effort`` for a level of the catalog only, yet the
    alias used to pass for another worker than the model it is launched as.
    """
    _put_on_path(monkeypatch, tmp_path, "claude", "codex")
    alias = f"{base}-xhigh"
    apart = _launch(base) != _launch(alias)
    assert apart == base.startswith("codex/")
    assert same_model_and_effort(base, alias) == (not apart)


def test_an_effort_suffix_bedrock_is_not_sent_names_no_other_worker() -> None:
    """A level the catalog does not list for a Bedrock id is not another worker (audit C5-7).

    Bedrock is sent the id without the suffix, and with no entry to read a
    level from, the adapter asks for none: the name runs exactly as the id
    does, yet it passed for a second worker.  A level the catalog lists is
    asked for, and stays one.
    """
    base = "bedrock/us.openai.gpt-5.4"
    assert bedrock_model_id(f"{base}-high") == bedrock_model_id(base) == "us.openai.gpt-5.4"
    assert same_model_and_effort(base, f"{base}-high")
    astra = "bedrock/us.openai.gpt-6-astra"
    assert bedrock_model_id(f"{astra}-xhigh") == bedrock_model_id(astra)
    assert not same_model_and_effort(astra, f"{astra}-xhigh")
    # A gateway named in the configuration is not Bedrock: it is sent each name as written,
    # less an alias the catalog lists for that very name, at that entry's level.  The EU id,
    # which the catalog does not list, used to take both from ``gpt-6-astra`` (C5-RR1).
    gateway = {"base_url": _GATEWAY, "api_key": "k"}
    eu = "bedrock/eu.openai.gpt-6-astra"
    pairs = ((base, "-high"), (eu, "-high"), (eu, "-xhigh"), (astra, "-high"), (astra, "-xhigh"))
    sent: list[tuple[str, str]] = []
    for name, suffix in pairs:
        sent = [
            (built._api_model_name, built.default_reasoning_effort)  # type: ignore[attr-defined]
            for built in (model(name, gateway), model(name + suffix, gateway))
        ]
        one = same_model_and_effort(name, name + suffix, gateway, gateway)
        assert one == (sent[0] == sent[1]), (name, suffix, sent)
    assert sent == [(astra, "high"), (astra, "xhigh")]


_GATEWAY = "http://127.0.0.1:9/v1"


def test_registered_gateway_names_are_told_apart_letter_for_letter() -> None:
    """Models with an endpoint of their own are equal only to themselves (audit C5-8).

    A gateway serves each name it is registered under as it is spelled.
    The names were compared as the routes of a bundled model are, dots as
    dashes and in lower case, so three models passed for one worker.
    """
    names = ("lab.a", "lab-a", "Lab-A")
    try:
        for name in names:
            assert save_custom_model(name, endpoint=_GATEWAY) is None
        for one, other in itertools.product(names, repeat=2):
            assert same_model_and_effort(one, other) == (one == other), (one, other)
    finally:
        for name in names:
            delete_custom_model(name)
    assert same_model_and_effort("lab.a", "lab-a")  # names of no gateway: one unknown model


def test_a_registered_model_is_its_gateways_only_in_a_run_that_goes_there(
    endpoints: _Endpoints,
) -> None:
    """A ``MY_MODELS.json`` model is its gateway's in a run sent there, else the bundled one.

    ``openai/gpt-6-astra`` registered with an endpoint runs there when
    its run is given no configuration, or framework flags alone: the
    launcher adds the entry's endpoint (``launch_model_config``).  A run
    given a provider setting and no ``base_url`` is the factory's to
    route, and that calls OpenAI with the bundled ``gpt-6-astra``.  The
    check took the name for the gateway's model in every run.
    """
    name, bundled, low = "openai/gpt-6-astra", "gpt-6-astra", {"reasoning_effort": "low"}
    assert save_custom_model(name, endpoint=endpoints.openai.base_url) is None
    try:
        own = custom_model_config(name)
        assert own is not None
        assert endpoints.sent(name, own)[0] == name
        direct = model(name, low)
        openai = model(bundled)
        assert (direct.base_url, direct._api_model_name) == (openai.base_url, bundled)  # type: ignore[attr-defined]
        for flags in (None, {"plain_io": True}):
            assert same_model_and_effort(name, name, flags, own)
            assert not same_model_and_effort(name, bundled, flags, flags)
        assert same_model_and_effort(name, bundled, low, low)
        assert not same_model_and_effort(name, name, low, own | low)
    finally:
        delete_custom_model(name)


def test_a_gateways_model_is_told_by_the_gateway_its_run_is_sent_to(endpoints: _Endpoints) -> None:
    """A registered model is its gateway's in a run sent to that gateway, an alias's run too.

    ``gpt-6-astra`` registered with an endpoint lends it to the effort
    aliases the catalog lists for the name (``custom_model_config``),
    and a run of the name sent to another ``base_url`` is that gateway's
    model, as ``openai/gpt-6-astra`` sent there is.  The check took the
    alias for OpenAI's model, and the name for its own endpoint's
    wherever the run went.  Its own endpoint is one however the URL is
    spelled: the scheme in capitals and a final ``/`` reach the same
    path (review of the 2026-12-20 fixes).
    """
    name, alias, own_url = "gpt-6-astra", "gpt-6-astra-high", endpoints.openai.base_url
    elsewhere = {"base_url": own_url.removesuffix("/v1") + "/elsewhere/v1", "api_key": "k"}
    assert save_custom_model(name, endpoint=own_url) is None
    try:
        own = custom_model_config(alias)
        assert own is not None and own == custom_model_config(name)
        assert endpoints.sent(alias, own) == endpoints.sent(name, own)
        assert same_model_and_effort(alias, name)
        path = endpoints.openai.requests[-1].path
        respelled = own | {"base_url": own_url.replace("http://", "HTTP://") + "/"}
        assert endpoints.sent(name, respelled) == endpoints.sent(name, own)
        assert endpoints.openai.requests[-2].path == path
        assert same_model_and_effort(name, name, respelled, own)
        assert endpoints.sent(name, elsewhere) == endpoints.sent(f"openai/{name}", elsewhere)
        assert endpoints.openai.requests[-1].path.startswith("/elsewhere/")
        assert same_model_and_effort(name, f"openai/{name}", elsewhere, elsewhere)
        assert not same_model_and_effort(name, name, elsewhere, own)
    finally:
        delete_custom_model(name)


class _Watch:
    """A profile function that counts the calls of *function* while it is installed.

    Nothing is replaced: the code under test runs as it is.  An *edit* is
    run once, as the first of those calls returns: a real Settings edit,
    made at a point where the edit of another thread can land.
    """

    def __init__(self, function: Any, edit: Callable[[], str | None] | None = None) -> None:
        self.code = function.__code__
        self.edit = edit
        self.edit_errors: list[str | None] = []
        self.calls = 0

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if frame.f_code is not self.code:
            return
        if event == "call":
            self.calls += 1
        elif event == "return" and self.edit is not None:
            edit, self.edit = self.edit, None
            self.edit_errors.append(edit())

    def __enter__(self) -> _Watch:
        sys.setprofile(self)
        return self

    def __exit__(self, *exc_info: object) -> None:
        sys.setprofile(None)


@pytest.mark.parametrize("registered_first", [True, False])
def test_a_settings_edit_during_a_comparison_leaves_a_model_equal_to_itself(
    registered_first: bool,
) -> None:
    """One reading of the registry answers for both models of a comparison (audit C5-2).

    ``openai/gpt-6-astra`` is the bundled GPT until a gateway is registered
    under that name, and that gateway's model from then on.  The edit lands
    right after the registry is first read.  The comparison used to read
    it again for every question, so the name was the gateway's model by
    one answer and the bundled one by the next: a worker that differed
    from itself, which the fan-out guard then let run twice.
    """
    name = "openai/gpt-6-astra"
    add = functools.partial(save_custom_model, name, endpoint=_GATEWAY)
    remove = functools.partial(delete_custom_model, name)
    try:
        if registered_first:
            assert add() is None
        with _Watch(_read_my_models, remove if registered_first else add) as registry:
            same = same_model_and_effort(name, name)
        assert registry.edit_errors == [None]  # the edit was made, during the comparison
        assert same
    finally:
        remove()


_BEDROCK_GPT = "bedrock/global.openai.gpt-6-astra"  # the strongest GPT, on its cheapest profile


def test_bedrock_alone_is_a_second_opinion_of_either_family(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bedrock serves Claude and GPT: with it alone, each has the other (audit C5-9).

    The Bedrock slot stood for the default model alone, a Claude one, so a
    Claude caller was told that no other family is configured and its
    fail-over had nothing to switch to.

    A registry with ``bedrock/`` models of one family still leaves that
    family's caller without another: not reachable here, as a checkout
    reads the bundled catalog, which lists both.
    """
    _put_on_path(monkeypatch, tmp_path)
    _configure_only(monkeypatch, _BEDROCK)
    claude = registered_bedrock_model(cheapest=False)
    assert claude is not None and family_of(claude) == "anthropic"
    for caller in (claude, "claude-opus-5-5", "cc/opus"):
        assert other_family_model(caller) == _BEDROCK_GPT
        assert fallback_of_another_family(caller) == _BEDROCK_GPT
    assert other_family_model(_BEDROCK_GPT) == claude


def test_one_choice_of_a_worker_reads_the_credentials_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``other_worker_model`` decides on one reading of the credentials (audit C5-10).

    Every candidate was checked against a reading of its own (both CLIs
    searched for, the AWS credentials resolved), the ones no caller would
    get included: 21 readings where Bedrock is the only provider.  The
    next choice reads them anew, so a credential added since counts.
    """
    _put_on_path(monkeypatch, tmp_path)
    _configure_only(monkeypatch, _BEDROCK)
    caller = registered_bedrock_model(cheapest=False)
    assert caller is not None
    with _Watch(_configured_providers) as credentials:
        pin = other_worker_model(caller)
    assert (credentials.calls, pin) == (1, _BEDROCK_GPT)
    _configure_only(monkeypatch, _BEDROCK, "OPENAI_API_KEY")
    with _Watch(_configured_providers) as credentials:
        pin = other_worker_model(caller)
    assert (credentials.calls, pin) == (1, "gpt-6-astra")
