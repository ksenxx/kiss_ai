# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: OpenRouter's reported ``usage.cost`` is what the agent bills.

OpenRouter attaches ``usage.cost`` (credits charged, USD) and
``usage.cost_details.upstream_inference_cost`` to every response and to
the final usage chunk of a stream
(https://openrouter.ai/docs/cookbook/administration/usage-accounting).
The same model id is billed at different rates depending on which
upstream OpenRouter routes to (a live audit measured -46% to +19%
between the catalog estimate and the actual charge on multi-provider
models), so for ``openrouter/*`` models the agent must bill the reported
figure and use ``calculate_cost`` only when the field is absent.  Other
providers never send the field and keep the catalog estimate.

No mocks: a real ``ThreadingHTTPServer`` returns the genuine JSON and SSE
bodies, to the real OpenAI SDK, and a real ``KISSAgent`` runs one turn.
"""

from __future__ import annotations

import json
from functools import partial
from typing import Any

import pytest

from kiss.core.kiss_agent import KISSAgent
from kiss.core.models.model import openrouter_provider
from kiss.core.models.model_info import calculate_cost
from kiss.core.models.openai_compatible_model import OpenAICompatibleModel
from kiss.core.models.openai_compatible_model2 import OpenAICompatibleModel2
from kiss.tests.core.models.openai_sse_harness import (
    Reply,
    Request,
    ScriptedOpenAIServer,
    chat_chunk,
)

_OPENROUTER_MODEL = "openrouter/deepseek/deepseek-v4-flash"
_DIRECT_MODEL = "gpt-5.4"
_INPUT_TOKENS = 1_000
_OUTPUT_TOKENS = 100
_FINISH_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Finish the task",
            "parameters": {
                "type": "object",
                "properties": {"result": {"type": "string"}},
                "required": ["result"],
            },
        },
    }
]


def _finish_reply(request: Request, usage_extra: dict[str, Any]) -> Reply:
    """A turn that calls ``finish`` and reports *usage_extra*, on either transport.

    Args:
        request: The recorded request; its path selects the Chat
            Completions or Responses body shape.
        usage_extra: Fields merged into the standard ``usage`` block
            (OpenRouter's ``cost`` / ``cost_details``).

    Returns:
        The scripted reply.
    """
    arguments = json.dumps({"result": "done"})
    if request.path.endswith("/responses"):
        return Reply(
            json_body={
                "id": "resp_cost",
                "object": "response",
                "created_at": 0,
                "model": "deepseek/deepseek-v4-flash",
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_finish",
                        "name": "finish",
                        "arguments": arguments,
                        "status": "completed",
                    }
                ],
                "usage": {
                    "input_tokens": _INPUT_TOKENS,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": _OUTPUT_TOKENS,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
                    **usage_extra,
                },
            }
        )
    return Reply(
        json_body={
            "id": "chatcmpl-cost",
            "object": "chat.completion",
            "created": 0,
            "model": "deepseek/deepseek-v4-flash",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_finish",
                                "type": "function",
                                "function": {"name": "finish", "arguments": arguments},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": _INPUT_TOKENS,
                "completion_tokens": _OUTPUT_TOKENS,
                "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
                **usage_extra,
            },
        }
    )


def _run_agent(model_name: str, usage_extra: dict[str, Any]) -> KISSAgent:
    """Run one ``finish`` turn of a real agent against a scripted endpoint.

    Args:
        model_name: The catalog model name to run under.
        usage_extra: Extra ``usage`` fields the endpoint reports.

    Returns:
        The finished agent, whose ``budget_used`` is under test.
    """

    def responder(request: Request) -> Reply:
        """Answer every call with the scripted ``finish`` turn."""
        return _finish_reply(request, usage_extra)

    with ScriptedOpenAIServer(responder) as server:
        agent = KISSAgent("reported-cost")
        result = agent.run(
            model_name=model_name,
            prompt_template="hi",
            max_steps=3,
            max_budget=1.0,
            verbose=False,
            model_config={"base_url": server.base_url, "api_key": "sk-test"},
        )
    assert result == "done"
    return agent


class TestAgentBillsReportedCost:
    """``KISSAgent.budget_used`` follows ``usage.cost`` for OpenRouter models."""

    def test_openrouter_reported_cost_replaces_the_catalog_estimate(self) -> None:
        estimate = calculate_cost(_OPENROUTER_MODEL, _INPUT_TOKENS, _OUTPUT_TOKENS)
        reported = 0.00123
        assert reported != pytest.approx(estimate)
        agent = _run_agent(
            _OPENROUTER_MODEL,
            {"cost": reported, "cost_details": {"upstream_inference_cost": 0}},
        )
        assert agent.budget_used == pytest.approx(reported)
        assert agent.total_tokens_used == _INPUT_TOKENS + _OUTPUT_TOKENS

    def test_byok_upstream_inference_cost_is_added(self) -> None:
        """Under BYOK the upstream bills the user directly; both parts are spend."""
        agent = _run_agent(
            _OPENROUTER_MODEL,
            {
                "cost": 0.0001,
                "is_byok": True,
                "cost_details": {"upstream_inference_cost": 0.002},
            },
        )
        assert agent.budget_used == pytest.approx(0.0021)

    def test_non_byok_upstream_cost_is_not_added_again(self) -> None:
        """Without BYOK the upstream charge is inside ``cost``: live
        OpenRouter responses report ``upstream_inference_cost == cost``
        with ``is_byok`` false, so adding them would bill the call twice."""
        agent = _run_agent(
            _OPENROUTER_MODEL,
            {
                "cost": 0.00042,
                "is_byok": False,
                "cost_details": {"upstream_inference_cost": 0.00042},
            },
        )
        assert agent.budget_used == pytest.approx(0.00042)

    def test_missing_cost_field_falls_back_to_the_catalog(self) -> None:
        agent = _run_agent(_OPENROUTER_MODEL, {})
        assert agent.budget_used == pytest.approx(
            calculate_cost(_OPENROUTER_MODEL, _INPUT_TOKENS, _OUTPUT_TOKENS)
        )

    def test_cost_that_is_no_amount_falls_back_to_the_catalog(self) -> None:
        """A ``NaN`` cost added to ``budget_used`` would disable the budget cap for good."""
        agent = _run_agent(_OPENROUTER_MODEL, {"cost": float("nan")})
        assert agent.budget_used == pytest.approx(
            calculate_cost(_OPENROUTER_MODEL, _INPUT_TOKENS, _OUTPUT_TOKENS)
        )

    def test_non_openrouter_model_ignores_a_cost_field(self) -> None:
        """Only OpenRouter documents ``usage.cost``; a direct provider's
        extra field of the same name is not trusted over the catalog."""
        agent = _run_agent(_DIRECT_MODEL, {"cost": 42.0})
        assert agent.budget_used == pytest.approx(
            calculate_cost(_DIRECT_MODEL, _INPUT_TOKENS, _OUTPUT_TOKENS)
        )


def _chat_stream_reply(usage_extra: dict[str, Any]) -> Reply:
    """A streamed Chat Completions answer whose final chunk carries usage.

    Args:
        usage_extra: Fields merged into the final chunk's ``usage``.

    Returns:
        The scripted SSE reply.
    """
    base = {"id": "chatcmpl-stream", "object": "chat.completion.chunk", "created": 0, "model": "m"}
    return Reply(
        sse_chunks=[
            chat_chunk(
                {
                    **base,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "ok"},
                            "finish_reason": None,
                        }
                    ],
                }
            ),
            chat_chunk({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
            chat_chunk(
                {
                    **base,
                    "choices": [],
                    "provider": "Google",
                    "usage": {
                        "prompt_tokens": 30,
                        "completion_tokens": 2,
                        "total_tokens": 32,
                        "prompt_tokens_details": {"cached_tokens": 10},
                        **usage_extra,
                    },
                }
            ),
            b"data: [DONE]\n\n",
        ]
    )


class TestStreamedChatCompletionsCarryTheCost:
    """The v1 transport reads the cost off the final usage chunk of a stream."""

    def test_streamed_usage_chunk_cost_is_extracted(self) -> None:
        def responder(request: Request) -> Reply:
            """Stream a two-token answer with OpenRouter's usage tail."""
            return _chat_stream_reply(
                {"cost": 0.00042, "cost_details": {"upstream_inference_cost": None}}
            )

        with ScriptedOpenAIServer(responder) as server:
            model = OpenAICompatibleModel(
                _OPENROUTER_MODEL,
                base_url=server.base_url,
                api_key="sk-test",
                token_callback=lambda _t: None,
            )
            model.initialize("hi")
            content, response = model.generate()
        assert content == "ok"
        assert model.extract_input_output_token_counts_from_response(response) == (20, 2, 10, 0)
        assert model.extract_cost_from_response(response) == pytest.approx(0.00042)
        assert openrouter_provider(response) == "Google"

    def test_streamed_usage_without_cost_yields_none(self) -> None:
        def responder(request: Request) -> Reply:
            """Stream the same answer from a provider that reports no cost."""
            return _chat_stream_reply({})

        with ScriptedOpenAIServer(responder) as server:
            model = OpenAICompatibleModel(
                _OPENROUTER_MODEL,
                base_url=server.base_url,
                api_key="sk-test",
                token_callback=lambda _t: None,
            )
            model.initialize("hi")
            _content, response = model.generate()
        assert model.extract_cost_from_response(response) is None


class TestCostFieldShapes:
    """Dict-form usage (Responses-delegate path) and malformed values."""

    def _model(self) -> OpenAICompatibleModel:
        return OpenAICompatibleModel(_OPENROUTER_MODEL, base_url="http://127.0.0.1:9", api_key="k")

    def test_dict_response_is_read(self) -> None:
        usage = {"cost": 0.5, "cost_details": {"upstream_inference_cost": 0.25}}
        model = self._model()
        assert model.extract_cost_from_response({"usage": usage}) == pytest.approx(0.5)
        byok = {"usage": {**usage, "is_byok": True}}
        assert model.extract_cost_from_response(byok) == pytest.approx(0.75)

    def test_non_numeric_cost_is_ignored(self) -> None:
        model = self._model()
        assert model.extract_cost_from_response({"usage": {"cost": "0.5"}}) is None
        assert model.extract_cost_from_response({"usage": {"cost": True}}) is None
        assert model.extract_cost_from_response({"usage": None}) is None
        assert model.extract_cost_from_response({}) is None

    def test_cost_that_is_no_amount_is_ignored(self) -> None:
        """Infinite, ``NaN``, negative and over-float figures are no charge, as either cost."""
        model = self._model()
        for cost in (float("inf"), float("nan"), -0.5, 10**400):
            assert model.extract_cost_from_response({"usage": {"cost": cost}}) is None
            byok = {"cost": 0.5, "is_byok": True, "cost_details": {"upstream_inference_cost": cost}}
            assert model.extract_cost_from_response({"usage": byok}) == pytest.approx(0.5)
        # Two amounts whose sum is none.
        byok = {"cost": 1e308, "is_byok": True, "cost_details": {"upstream_inference_cost": 1e308}}
        assert model.extract_cost_from_response({"usage": byok}) is None

    def test_non_numeric_upstream_cost_counts_as_zero(self) -> None:
        response = {
            "usage": {
                "cost": 0.5,
                "is_byok": True,
                "cost_details": {"upstream_inference_cost": "n/a"},
            }
        }
        model = self._model()
        assert model.extract_cost_from_response(response) == pytest.approx(0.5)
        assert model.extract_cost_from_response({"usage": {"cost": 0.5}}) == pytest.approx(0.5)


class TestResponsesTransportCarriesTheCost:
    """The v2 (Responses API) transport shares the same extraction."""

    def test_responses_body_cost_is_extracted(self) -> None:
        def responder(request: Request) -> Reply:
            """Answer the Responses call with OpenRouter's usage block."""
            assert request.path.endswith("/responses")
            return _finish_reply(
                request, {"cost": 0.0031, "cost_details": {"upstream_inference_cost": 0}}
            )

        with ScriptedOpenAIServer(responder) as server:
            model = OpenAICompatibleModel2(
                _OPENROUTER_MODEL, base_url=server.base_url, api_key="sk-test"
            )
            model.initialize("hi")
            function_calls, _content, response = model.generate_and_process_with_tools(
                {}, tools_schema=_FINISH_TOOL
            )
        assert function_calls[0]["name"] == "finish"
        assert model.extract_input_output_token_counts_from_response(response)[:2] == (
            _INPUT_TOKENS,
            _OUTPUT_TOKENS,
        )
        assert model.extract_cost_from_response(response) == pytest.approx(0.0031)


# OpenRouter's routing metadata of a reply that Azure served.
_ROUTED_TO_AZURE = {
    "endpoints": {
        "available": [
            {"provider": "Google", "selected": False},
            {"provider": "Azure", "selected": True},
        ]
    }
}


def _named_finish_reply(named: dict[str, Any], request: Request) -> Reply:
    """The ``finish`` turn of :func:`_finish_reply` with the fields of *named* in its body."""
    return Reply(json_body={**(_finish_reply(request, {}).json_body or {}), **named})


class TestTheServingProviderIsRecorded:
    """A call's usage record names the upstream provider OpenRouter served it from."""

    @pytest.mark.parametrize(
        ("model_name", "responses", "named", "asked", "provider"),
        [
            # A Responses reply names its provider only in the routing
            # metadata, which OpenRouter sends on request.
            pytest.param(
                _OPENROUTER_MODEL,
                True,
                {"openrouter_metadata": _ROUTED_TO_AZURE},
                "enabled",
                "Azure",
                id="Responses",
            ),
            pytest.param(
                _OPENROUTER_MODEL, False, {"provider": "Google"}, "enabled", "Google", id="Chat"
            ),
            pytest.param(_DIRECT_MODEL, True, {}, None, None, id="another provider is not asked"),
        ],
    )
    def test_usage_names_the_provider(
        self,
        model_name: str,
        responses: bool,
        named: dict[str, Any],
        asked: str | None,
        provider: str | None,
    ) -> None:
        with ScriptedOpenAIServer(partial(_named_finish_reply, named)) as server:
            agent = KISSAgent("provider")
            agent.run(
                model_name=model_name,
                prompt_template="hi",
                max_steps=3,
                max_budget=1.0,
                verbose=False,
                model_config={
                    "base_url": server.base_url,
                    "api_key": "sk-test",
                    "use_responses_api": responses,
                },
            )
        assert server.requests[0].headers.get("x-openrouter-metadata") == asked
        assert (agent.last_call_usage or {}).get("provider") == provider

    def test_a_reply_that_names_no_provider_has_none(self) -> None:
        unselected = {"endpoints": {"available": [{"provider": "Google", "selected": False}]}}
        unnamed = {"endpoints": {"available": [{"selected": True}]}}
        for reply in (
            {},
            {"provider": ""},
            {"provider": 7},
            {"openrouter_metadata": None},
            {"openrouter_metadata": {"endpoints": {"available": "all"}}},
            {"openrouter_metadata": unselected},
            {"openrouter_metadata": unnamed},
        ):
            assert openrouter_provider(reply) is None, reply


class TestCustomEndpointOnOpenRouterHost:
    """A MY_MODELS-style custom name served from openrouter.ai is still OpenRouter.

    The settings panel lets a user point any model name at
    ``https://openrouter.ai/api/v1``; the reported ``usage.cost`` is the
    real bill there too, so recognition keys on the endpoint host as
    well as on the ``openrouter/`` name prefix.
    """

    _USAGE = {"usage": {"cost": 0.123, "is_byok": False}}

    def test_openrouter_host_bills_the_reported_cost(self) -> None:
        for base_url in ("https://openrouter.ai/api/v1", "https://OPENROUTER.ai/api/v1/"):
            for cls in (OpenAICompatibleModel, OpenAICompatibleModel2):
                model = cls("~openai/gpt-astra-latest", base_url=base_url, api_key="k")
                assert model.extract_cost_from_response(self._USAGE) == pytest.approx(0.123), (
                    cls.__name__,
                    base_url,
                )

    def test_other_hosts_keep_the_catalog_estimate(self) -> None:
        for base_url in ("https://api.openai.com/v1", "http://127.0.0.1:9/v1", ""):
            model = OpenAICompatibleModel("gpt-5.4", base_url=base_url, api_key="k")
            assert model.extract_cost_from_response(self._USAGE) is None, base_url
        lookalike = OpenAICompatibleModel(
            "gpt-5.4", base_url="https://notopenrouter.ai/api/v1", api_key="k"
        )
        assert lookalike.extract_cost_from_response(self._USAGE) is None
