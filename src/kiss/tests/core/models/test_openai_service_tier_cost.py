# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: the OpenAI processing tier that served a call scales its cost.

OpenAI prices every token rate by processing tier
(https://developers.openai.com/api/docs/pricing): Flex at half the
Standard rate the catalog holds, Fast (``service_tier`` ``fast``, or
``priority`` as GPT-5.6 and earlier report it) at twice, Ultrafast at six
times.  The response's ``service_tier`` names the tier that actually
served the request (a ramp-limited Fast request comes back ``default``),
so ``KISSAgent`` multiplies the catalog estimate by that tier's factor.
The endpoint adds 10% on top: a regional (data residency) host for GPT-5.4
and later, the FedRAMP host for every model.

No mocks: a real ``ThreadingHTTPServer`` returns genuine Chat Completions
(or Responses) bodies to the real OpenAI SDK, and a real ``KISSAgent``
runs one turn.
"""

from __future__ import annotations

import json

import pytest

from kiss.core.kiss_agent import KISSAgent
from kiss.core.models.model_info import calculate_cost
from kiss.core.models.openai_compatible_model import OpenAICompatibleModel
from kiss.core.models.openai_compatible_model2 import OpenAICompatibleModel2
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer

_MODEL = "gpt-6-astra"
_INPUT_TOKENS = 1_000
_OUTPUT_TOKENS = 100
_STANDARD = calculate_cost(_MODEL, _INPUT_TOKENS, _OUTPUT_TOKENS)


def _finish_reply(service_tier: str | None, model: str = _MODEL) -> Reply:
    """A Chat Completions ``finish`` turn served at *service_tier* (omitted when None)."""
    body = {
        "id": "chatcmpl-tier",
        "object": "chat.completion",
        "created": 0,
        "model": model,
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
                            "function": {
                                "name": "finish",
                                "arguments": json.dumps({"result": "done"}),
                            },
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
        },
    }
    if service_tier is not None:
        body["service_tier"] = service_tier
    return Reply(json_body=body)


def _responses_finish_reply(service_tier: str) -> Reply:
    """The Responses-API form of :func:`_finish_reply`."""
    return Reply(
        json_body={
            "id": "resp_tier",
            "object": "response",
            "created_at": 0,
            "model": _MODEL,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "status": "completed",
            "service_tier": service_tier,
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_finish",
                    "name": "finish",
                    "arguments": json.dumps({"result": "done"}),
                    "status": "completed",
                }
            ],
            "usage": {
                "input_tokens": _INPUT_TOKENS,
                "output_tokens": _OUTPUT_TOKENS,
                "total_tokens": _INPUT_TOKENS + _OUTPUT_TOKENS,
            },
        }
    )


def _run_agent(service_tier: str | None, model: str = _MODEL) -> KISSAgent:
    """Run one ``finish`` turn of a real agent against an endpoint serving *service_tier*."""

    def responder(request: Request) -> Reply:
        """Answer the Chat Completions call with the scripted tier."""
        assert request.path.endswith("/chat/completions"), request.path
        return _finish_reply(service_tier, model)

    with ScriptedOpenAIServer(responder) as server:
        agent = KISSAgent("tier-cost")
        result = agent.run(
            model_name=model,
            prompt_template="hi",
            max_steps=3,
            max_budget=1.0,
            verbose=False,
            model_config={"base_url": server.base_url, "api_key": "sk-test"},
        )
    assert result == "done"
    return agent


class TestServedTierScalesTheCatalogEstimate:
    @pytest.mark.parametrize(
        ("service_tier", "factor"),
        [
            (None, 1.0),
            ("default", 1.0),
            ("auto", 1.0),
            ("scale", 1.0),
            ("flex", 0.5),
            ("fast", 2.0),
            ("priority", 2.0),
            ("ultrafast", 6.0),
        ],
    )
    def test_budget_follows_the_served_tier(self, service_tier: str | None, factor: float) -> None:
        agent = _run_agent(service_tier)
        assert agent.budget_used == pytest.approx(_STANDARD * factor)
        assert agent.total_tokens_used == _INPUT_TOKENS + _OUTPUT_TOKENS

    def test_flex_astra_matches_the_published_flex_rates(self) -> None:
        """gpt-6-astra Flex: $5 / $25 per 1M (half of $10 / $50)."""
        agent = _run_agent("flex")
        assert agent.budget_used == pytest.approx((1_000 * 5.0 + 100 * 25.0) / 1e6)


class TestFastTierIsPricedPerModel:
    """Fast is 2x Standard on the GPT-5.x/GPT-6 line but not on older models
    (pricing page, Fast tab): gpt-5.5 $12.50/$75 on $5/$30, gpt-4.1
    $3.50/$14 on $2/$8, gpt-4o $4.25/$17 on $2.50/$10, o3 $3.50/$14 on $2/$8,
    gpt-5-mini $0.45/$3.60 on $0.25/$2, gpt-4o-mini $0.25/$1 on $0.15/$0.60.
    gpt-4.1-nano and o4-mini left the catalog in the 2026-11-05 refresh
    (OpenAI no longer lists them)."""

    @pytest.mark.parametrize(
        ("model", "fast_input", "fast_output"),
        [
            ("gpt-5.5", 12.5, 75.0),
            ("gpt-5.4", 5.0, 30.0),
            ("gpt-5.2", 3.5, 28.0),
            ("gpt-5", 2.5, 20.0),
            ("gpt-5-mini", 0.45, 3.6),
            ("gpt-4.1", 3.5, 14.0),
            ("gpt-4.1-mini", 0.7, 2.8),
            ("gpt-4o", 4.25, 17.0),
            ("gpt-4o-mini", 0.25, 1.0),
            ("o3", 3.5, 14.0),
        ],
    )
    def test_fast_matches_the_published_rates(
        self, model: str, fast_input: float, fast_output: float
    ) -> None:
        for tier in ("fast", "priority"):
            agent = _run_agent(tier, model)
            expected = (_INPUT_TOKENS * fast_input + _OUTPUT_TOKENS * fast_output) / 1e6
            assert agent.budget_used == pytest.approx(expected), (model, tier)

    def test_thinking_alias_and_harbor_prefix_share_the_base_ratio(self) -> None:
        model = OpenAICompatibleModel("gpt-5.5-xhigh", base_url="http://127.0.0.1:9", api_key="k")
        assert model.cost_multiplier_for_response({"service_tier": "fast"}) == 2.5
        model = OpenAICompatibleModel("openai/gpt-4.1", base_url="http://127.0.0.1:9", api_key="k")
        assert model.cost_multiplier_for_response({"service_tier": "priority"}) == 1.75


class TestMultiplierShapes:
    def test_non_string_tier_is_standard(self) -> None:
        model = OpenAICompatibleModel(_MODEL, base_url="http://127.0.0.1:9", api_key="k")
        assert model.cost_multiplier_for_response({"service_tier": None}) == 1.0
        assert model.cost_multiplier_for_response({"service_tier": 2}) == 1.0
        assert model.cost_multiplier_for_response({}) == 1.0
        assert model.cost_multiplier_for_response({"service_tier": "flex"}) == 0.5


class TestEndpointUplift:
    """Pricing page, under the tables: "Regional processing (data residency)
    endpoints are charged a 10% uplift for models released on or after March
    5, 2026. FedRAMP endpoints are also charged a 10% uplift."  GPT-5.4 is the
    model released that day; ``gov.api.openai.com`` is the FedRAMP host."""

    @pytest.mark.parametrize(
        ("wire", "adapter", "service_tier", "factor"),
        [
            ({"use_responses_api": False}, OpenAICompatibleModel, "default", 1.1),
            ({}, OpenAICompatibleModel, "flex", 0.55),
            ({"use_responses_api": True}, OpenAICompatibleModel2, "fast", 2.2),
        ],
    )
    def test_budget_of_a_regional_endpoint_is_ten_percent_higher(
        self,
        monkeypatch: pytest.MonkeyPatch,
        wire: dict[str, bool],
        adapter: type,
        service_tier: str,
        factor: float,
    ) -> None:
        """Chat Completions, its tool calls delegated to Responses, and the Responses adapter."""

        def responder(request: Request) -> Reply:
            """Answer as ``us.api.openai.com``, in the format of the API called."""
            assert request.headers["host"] == "us.api.openai.com"
            if request.path.endswith("/responses"):
                return _responses_finish_reply(service_tier)
            return _finish_reply(service_tier)

        with ScriptedOpenAIServer(responder) as server:
            # The scripted server is the SDK's HTTP proxy, so the request
            # for the regional host is a real one and arrives here.
            for name in ("HTTP_PROXY", "http_proxy"):
                monkeypatch.setenv(name, server.base_url.removesuffix("/v1"))
            for name in ("NO_PROXY", "no_proxy"):
                monkeypatch.delenv(name, raising=False)
            agent = KISSAgent("regional-cost")
            result = agent.run(
                model_name=_MODEL,
                prompt_template="hi",
                max_steps=3,
                max_budget=1.0,
                verbose=False,
                model_config={
                    "base_url": "http://us.api.openai.com/v1",
                    "api_key": "sk-test",
                    **wire,
                },
            )
        assert result == "done"
        assert type(agent.model) is adapter
        assert agent.budget_used == pytest.approx(_STANDARD * factor)

    @pytest.mark.parametrize(
        ("base_url", "model", "factor"),
        [
            ("https://eu.api.openai.com/v1", "gpt-5.4", 1.1),  # released March 5, 2026
            ("https://kr.api.openai.com/v1", "openai/gpt-5.5-xhigh", 1.1),  # storage-only region
            ("https://eu.api.openai.com/v1", "gpt-5.2", 1.0),  # released December 11, 2025
            ("https://eu.api.openai.com/v1", "gpt-5-2025-08-07", 1.0),
            ("https://eu.api.openai.com/v1", "o3", 1.0),
            ("https://gov.api.openai.com/v1", "gpt-5.2", 1.1),  # FedRAMP: every model
            ("https://api.openai.com/v1", _MODEL, 1.0),
            ("https://xx.api.openai.com/v1", _MODEL, 1.0),  # not a documented region
            ("https://us.api.openai.com.example.org/v1", _MODEL, 1.0),
            ("http://127.0.0.1:9/us.api.openai.com/v1", _MODEL, 1.0),
            ("https://openrouter.ai/api/v1", "openrouter/openai/gpt-6-astra", 1.0),
        ],
    )
    def test_uplift_needs_an_openai_regional_host_and_gpt_5_4_or_later(
        self, base_url: str, model: str, factor: float
    ) -> None:
        for adapter in (OpenAICompatibleModel, OpenAICompatibleModel2):
            hook = adapter(model, base_url=base_url, api_key="k").cost_multiplier_for_response
            assert hook({"service_tier": "default"}) == pytest.approx(factor), adapter
            assert hook({"service_tier": "ultrafast"}) == pytest.approx(6.0 * factor), adapter
