# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Cost audit 2026-12-02: catalog prices and pricing rules that had drifted from the vendors.

Each test states the vendor's published figure it was read from on
2026-12-02 and failed before the fix.

* The four OpenAI healthcare models were runnable at $0 / $0
  ("NEW: needs pricing"); https://developers.openai.com/api/docs/pricing
  prices them like their base models.  No runnable model of a paid
  vendor may be left without a price.
* Google serves and bills ``gemini-2.5-pro`` as ``gemini-3.8-flash`` and
  ``gemini-2.5-flash`` as ``gemini-3.5-flash-lite`` since 2026-12-01
  (https://ai.google.dev/gemini-api/docs/deprecations and the release
  notes of that day); KISS still billed the retired rates.
* AWS GovCloud (US) bills Claude at 1.2x the global Bedrock rate and
  OpenAI GPT at 1.32x OpenAI's list (the AWS price list of
  us-gov-west-1); KISS billed the commercial 1.1x.  (The GPT figure was
  1.35x, read from the model cards, until the 2026-12-05 audit found the
  GPT usage types in the price list:
  ``test_cost_audit_2026_12_05.py``.)
* AWS sells GPT-5.5 and GPT-5.4 at one on-demand rate (1.1x OpenAI's
  list): no ``global`` rate exists for them, yet KISS billed their
  ``global.`` profile at OpenAI's list price.
* A ``bedrock/<id>-<level>`` name the catalog lists no alias for is sent
  as ``<id>`` and was served, but it had no price.
* A model without a cache-write fee priced the tokens a provider reports
  as written at $0; they are input tokens and cost the input rate.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from google.genai import types

from kiss.core.config import DEFAULT_CONFIG
from kiss.core.kiss_agent import KISSAgent
from kiss.core.models.bedrock_openai_model import BASE_URL_ENV_VAR
from kiss.core.models.gemini_model import GeminiModel, _tier_factors
from kiss.core.models.model_info import (
    MODEL_INFO,
    PACKAGE_MODEL_INFO_PATH,
    _lookup_model_info,
    _seed_new_custom_entry,
    bedrock_model_id,
    bedrock_price_factor,
    calculate_cost,
    get_model_prices,
    is_known_model,
)
from kiss.core.models.model_info import model as model_factory
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer

_M = 1_000_000
# A request below every long-context threshold (the lowest is 100K prompt tokens).
_SHORT = 10_000


def _rates(name: str) -> tuple[float, float, float, float, float]:
    """USD per 1M tokens of a short request on *name*.

    Input, output, cache read, cache write and long-lifetime cache write.
    """
    per_million = _M / _SHORT
    return (
        calculate_cost(name, _SHORT, 0) * per_million,
        calculate_cost(name, 0, _SHORT) * per_million,
        calculate_cost(name, 0, 0, _SHORT) * per_million,
        calculate_cost(name, 0, 0, 0, _SHORT) * per_million,
        calculate_cost(name, 0, 0, 0, 0, _SHORT) * per_million,
    )


# ---------------------------------------------------------------------------
# OpenAI healthcare models
# ---------------------------------------------------------------------------

# https://developers.openai.com/api/docs/pricing, "Healthcare model
# configurations", Standard: input, output, cached input per 1M tokens.
_HEALTHCARE = [
    ("gpt-6.2-astra-healthcare", 8.0, 40.0, 0.40),
    ("gpt-6.2-sol-healthcare", 2.0, 10.0, 0.10),
    ("gpt-6-astra-healthcare", 10.0, 50.0, 1.00),
    ("gpt-6.1-sol-healthcare", 2.0, 10.0, 0.10),
    # Rows the page has had since the 2026-12-18 refresh.
    ("gpt-6.3-astra-healthcare", 8.0, 40.0, 0.40),
    ("gpt-6.1-terra-healthcare", 1.0, 5.0, 0.05),
    ("gpt-6-luna-healthcare", 0.10, 0.50, 0.01),
]


@pytest.mark.parametrize(("name", "inp", "out", "cached"), _HEALTHCARE)
def test_healthcare_models_bill_the_published_rates(
    name: str, inp: float, out: float, cached: float
) -> None:
    for alias in (name, *(name + level for level in ("-low", "-medium", "-high", "-xhigh"))):
        assert _rates(alias)[:3] == pytest.approx((inp, out, cached)), alias
        assert get_model_prices(alias) == pytest.approx((inp, out)), alias


def test_gpt_6_2_healthcare_models_bill_the_published_cache_writes_and_long_context() -> None:
    # 30m write $10.00, 12h write $20.00; $2.50 and $5.00 for Sol.
    assert _rates("gpt-6.2-astra-healthcare")[3:] == pytest.approx((10.0, 20.0))
    assert _rates("gpt-6.2-sol-healthcare")[3:] == pytest.approx((2.5, 5.0))
    # Above 272K prompt tokens: $16 input, $60 output.
    long = calculate_cost("gpt-6.2-astra-healthcare", 300_000, 10_000)
    assert long == pytest.approx((300_000 * 16.0 + 10_000 * 60.0) / _M)


def test_no_runnable_model_of_a_paid_vendor_is_left_unpriced() -> None:
    """The bundled catalog offers no generation model at $0 that its vendor charges for.

    ``update_models.py`` adds a vendor-listed model that OpenRouter does
    not list at $0 / $0 with the comment ``NEW: needs pricing``; a run on
    it is then shown as free.  One whose name extends a priced entry gets
    that sibling's prices under ``NEW: needs pricing (priced as <sibling>)``:
    an estimate, to be replaced by the vendor's price as well.  Subscription
    CLIs (``cc/``, ``codex/``) and OpenRouter's free models are $0 by design.
    """
    catalog = json.loads(PACKAGE_MODEL_INFO_PATH.read_text())
    free_by_design = ("openrouter/", "cc/", "codex/")
    unpriced = sorted(
        name
        for name, entry in catalog.items()
        if not name.startswith(free_by_design)
        and entry.get("gen", True)
        and (
            str(entry.get("comment") or "").startswith("NEW: needs pricing")
            or (not entry.get("input_price_per_1M") and not entry.get("output_price_per_1M"))
        )
    )
    assert unpriced == [], (
        "price these models from their vendor's pricing page "
        "(or mark them not runnable) before they ship"
    )


# ---------------------------------------------------------------------------
# Gemini ids Google routes to another model
# ---------------------------------------------------------------------------

_USAGES = [
    (_M, 0, 0),
    (0, _M, 0),
    (0, 0, _M),
    (300_000, _M, 0),  # past the retired model's 200K long-context tier
    (150_000, 5_000, 80_000),
]


@pytest.mark.parametrize(
    ("routed", "serving"),
    [("gemini-2.5-pro", "gemini-3.8-flash"), ("gemini-2.5-flash", "gemini-3.5-flash-lite")],
)
def test_routed_gemini_ids_bill_the_rates_of_the_serving_model(routed: str, serving: str) -> None:
    for usage in _USAGES:
        assert calculate_cost(routed, *usage) == pytest.approx(calculate_cost(serving, *usage))
    for tier in (None, "standard", "flex", "priority"):
        assert _tier_factors(routed, tier) == pytest.approx(_tier_factors(serving, tier)), tier


def test_gemini_2_5_pro_bills_gemini_3_8_flash_rates() -> None:
    # $0.75 input, $3.75 output, $0.075 cached; no tier above 200K prompt tokens.
    assert _rates("gemini-2.5-pro")[:3] == pytest.approx((0.75, 3.75, 0.075))
    assert calculate_cost("gemini-2.5-pro", 300_000, _M, 400_000) == pytest.approx(
        0.3 * 0.75 + 3.75 + 0.4 * 0.075
    )
    # Flex halves cached input too ($0.0375), as on Gemini 3.8 Flash.
    assert _tier_factors("gemini-2.5-pro", "flex") == pytest.approx((0.5, 0.5))


def test_gemini_2_5_flash_bills_gemini_3_5_flash_lite_rates() -> None:
    # "$0.30 (text / image / video / audio)", $2.50 output, $0.03 cached.
    assert _rates("gemini-2.5-flash")[:3] == pytest.approx((0.30, 2.50, 0.03))
    assert calculate_cost("gemini-2.5-flash", 0, 0, num_audio_input_tokens=_M) == pytest.approx(0.3)
    cached_audio = calculate_cost("gemini-2.5-flash", 0, 0, num_audio_cache_read_tokens=_M)
    assert cached_audio == pytest.approx(0.03)
    # Cached input: $0.02 on Flex, $0.05 on Priority.
    assert _tier_factors("gemini-2.5-flash", "flex") == pytest.approx((0.5, 0.02 / 0.03))
    assert _tier_factors("gemini-2.5-flash", "priority") == pytest.approx((1.8, 0.05 / 0.03))


def test_gemini_2_5_flash_lite_and_image_keep_their_own_rates() -> None:
    """``gemini-2.5-flash-lite`` "is not deprecated and remains available"."""
    assert _rates("gemini-2.5-flash-lite")[:3] == pytest.approx((0.10, 0.40, 0.01))
    lite_audio = calculate_cost("gemini-2.5-flash-lite", 0, 0, num_audio_input_tokens=_M)
    assert lite_audio == pytest.approx(0.30)
    assert _tier_factors("gemini-2.5-flash-lite", "flex") == pytest.approx((0.5, 1.0))
    assert _tier_factors("gemini-2.5-flash-image", "flex") == pytest.approx((0.5, 1.0))
    assert _tier_factors("gemini-3.1-pro-preview", "flex") == pytest.approx((0.5, 1.0))


# ---------------------------------------------------------------------------
# Amazon Bedrock: AWS GovCloud (US)
# ---------------------------------------------------------------------------

# AWS Price List, region us-gov-west-1 (published 2026-12-01): input,
# output, cache read, 5-minute write, 1-hour write per 1M tokens.  Every
# figure is 1.2x the ``global.`` profile's, for every Claude generation.
_GOVCLOUD_CLAUDE = [
    ("bedrock/us-gov.anthropic.claude-fable-5-2-v1:0", (9.6, 48.0, 0.24, 12.0, 19.2)),
    ("bedrock/us-gov.anthropic.claude-opus-5-5-v1:0", (4.8, 24.0, 0.24, 6.0, 9.6)),
    ("bedrock/us-gov.anthropic.claude-sonnet-5-5-v1:0", (2.4, 12.0, 0.12, 3.0, 4.8)),
    ("bedrock/us-gov.anthropic.claude-haiku-5-5-v1:0", (0.12, 0.6, 0.012, 0.15, 0.24)),
    ("bedrock/us-gov.anthropic.claude-sonnet-4-5-20250929-v1:0", (3.6, 18.0, 0.36, 4.5, 7.2)),
]


@pytest.mark.parametrize(("name", "published"), _GOVCLOUD_CLAUDE)
def test_govcloud_claude_profiles_bill_the_aws_price_list(
    name: str, published: tuple[float, ...]
) -> None:
    assert bedrock_price_factor(name) == 1.2
    assert _rates(name) == pytest.approx(published)


def test_govcloud_bills_older_claude_models_above_the_commercial_rate_too() -> None:
    """Claude 3 Haiku: $0.25 / $1.25 on every commercial profile, $0.30 / $1.50 in GovCloud."""
    commercial = "bedrock/us.anthropic.claude-3-haiku-20240307-v1:0"
    govcloud = "bedrock/us-gov.anthropic.claude-3-haiku-20240307-v1:0"
    assert _rates(commercial)[:2] == pytest.approx((0.25, 1.25))
    assert bedrock_price_factor(govcloud) == 1.2
    assert _rates(govcloud)[:2] == pytest.approx((0.30, 1.50))


def test_govcloud_haiku_5_5_long_context_rates() -> None:
    # Over 100K prompt tokens: $0.60 input, $3.00 output, $0.06 cache read.
    name = "bedrock/us-gov.anthropic.claude-haiku-5-5-v1:0"
    cost = calculate_cost(name, 150_000, 10_000, 50_000)
    assert cost == pytest.approx((150_000 * 0.6 + 10_000 * 3.0 + 50_000 * 0.06) / _M)


def test_govcloud_arn_and_configured_region_are_govcloud(monkeypatch: pytest.MonkeyPatch) -> None:
    arn = (
        "bedrock/arn:aws-us-gov:bedrock:us-gov-west-1:123456789012:"
        "inference-profile/us-gov.anthropic.claude-opus-5-5-v1:0"
    )
    assert bedrock_price_factor(arn) == 1.2
    foundation = (
        "bedrock/arn:aws-us-gov:bedrock:us-gov-east-1::"
        "foundation-model/anthropic.claude-sonnet-4-5-20250929-v1:0"
    )
    assert bedrock_price_factor(foundation) == 1.2
    # An in-region id names no region: the request goes to the configured one.
    in_region = "bedrock/anthropic.claude-haiku-5-5-v1:0"
    monkeypatch.setattr(DEFAULT_CONFIG, "AWS_REGION", "us-east-1")
    assert bedrock_price_factor(in_region) == 1.1
    monkeypatch.setattr(DEFAULT_CONFIG, "AWS_REGION", "")
    assert bedrock_price_factor(in_region) == 1.1
    monkeypatch.setattr(DEFAULT_CONFIG, "AWS_REGION", "us-gov-west-1")
    assert bedrock_price_factor(in_region) == 1.2
    assert _rates(in_region)[:2] == pytest.approx((0.12, 0.6))
    # A profile names its own geography, whatever region is configured.
    assert bedrock_price_factor("bedrock/us.anthropic.claude-haiku-5-5-v1:0") == 1.1
    assert bedrock_price_factor("bedrock/global.anthropic.claude-haiku-5-5-v1:0") == 1.0


def test_govcloud_gpt_profiles_bill_the_price_list_rates() -> None:
    """GPT-5.6 Terra, AWS GovCloud (US-West): $2.64 / $3.30 write / $0.264 read / $15.84."""
    name = "bedrock/us-gov.openai.gpt-5.6-terra"
    assert bedrock_price_factor(name) == 1.32
    assert _rates(name)[:4] == pytest.approx((2.64, 15.84, 0.264, 3.30))
    # Long context (more than 272K input tokens): $5.28 input, $23.76 output.
    long = calculate_cost(name, 300_000, 10_000)
    assert long == pytest.approx((300_000 * 5.28 + 10_000 * 23.76) / _M)
    assert bedrock_price_factor(name + "-high") == 1.32
    assert bedrock_price_factor("bedrock/us.openai.gpt-5.6-terra") == 1.1
    assert bedrock_price_factor("bedrock/global.openai.gpt-5.6-terra") == 1.0


# ---------------------------------------------------------------------------
# Amazon Bedrock: GPT-5.5 and GPT-5.4 have one on-demand rate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("gpt", "inp", "out", "cached"),
    [("gpt-5.5", 5.50, 33.00, 0.55), ("gpt-5.4", 2.75, 16.50, 0.275)],
)
def test_bedrock_gpt_5_5_and_5_4_bill_the_one_published_rate_on_every_profile(
    gpt: str, inp: float, out: float, cached: float
) -> None:
    """AWS's model cards and price list hold one rate for them, and no ``global`` one."""
    for profile in ("global", "us", "eu"):
        name = f"bedrock/{profile}.openai.{gpt}"
        assert bedrock_price_factor(name) == 1.1, name
        assert _rates(name)[:3] == pytest.approx((inp, out, cached)), name
        assert get_model_prices(name) == pytest.approx((inp, out)), name
    # Long context (more than 272K input tokens): 2x input, 1.5x output.
    long = calculate_cost(f"bedrock/global.openai.{gpt}", 300_000, 10_000)
    assert long == pytest.approx((300_000 * 2 * inp + 10_000 * 1.5 * out) / _M)


def test_bedrock_catalog_rows_of_gpt_5_5_and_5_4_hold_the_one_rate() -> None:
    catalog = json.loads(PACKAGE_MODEL_INFO_PATH.read_text())
    one_rate = ("bedrock/global.openai.gpt-5.5", "bedrock/global.openai.gpt-5.4")
    rows = [k for k in catalog if k.startswith(one_rate)]
    assert "bedrock/global.openai.gpt-5.5-high" in rows and "bedrock/global.openai.gpt-5.4" in rows
    for row in rows:
        twin = catalog[row.replace("bedrock/global.", "bedrock/us.")]
        for field in ("input_price_per_1M", "output_price_per_1M"):
            assert catalog[row][field] == pytest.approx(twin[field]), (row, field)
    # The ten newer GPT models keep their published global rate.
    assert _rates("bedrock/global.openai.gpt-5.6-terra")[:2] == pytest.approx((2.0, 12.0))
    assert _rates("bedrock/global.openai.gpt-6-astra")[:2] == pytest.approx((10.0, 50.0))


# ---------------------------------------------------------------------------
# Amazon Bedrock: an effort alias the catalog does not list
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("alias", "base"),
    [
        # gpt-5.4 has no level aliases in the catalog.
        ("bedrock/us.openai.gpt-5.4-high", "bedrock/us.openai.gpt-5.4"),
        ("bedrock/global.openai.gpt-5.4-low", "bedrock/global.openai.gpt-5.4"),
        # A profile the catalog does not list at all.
        ("bedrock/eu.openai.gpt-5.4-medium", "bedrock/eu.openai.gpt-5.4"),
        # Claude Haiku 4.5 has no level aliases either.
        (
            "bedrock/global.anthropic.claude-haiku-4-5-20251001-v1:0-high",
            "bedrock/global.anthropic.claude-haiku-4-5-20251001-v1:0",
        ),
        (
            "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0-low",
            "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        ),
    ],
)
def test_an_unlisted_bedrock_level_alias_is_priced_as_the_profile_it_is_sent_as(
    alias: str, base: str
) -> None:
    assert alias not in MODEL_INFO
    # The request names the base profile, whatever the level.
    assert bedrock_model_id(alias) == bedrock_model_id(base) == base[len("bedrock/") :]
    assert is_known_model(alias)
    assert _rates(alias) == pytest.approx(_rates(base))
    assert _rates(alias)[0] > 0
    assert calculate_cost(alias, 300_000, 2_000) == pytest.approx(
        calculate_cost(base, 300_000, 2_000)
    )
    info = _lookup_model_info(alias)
    assert info is not None
    # The catalog lists no level for the alias, and the twin is the direct model's.
    assert info.thinking is None and info.openrouter_fallback is None


def test_unlisted_bedrock_gpt_5_4_alias_bills_the_published_rate() -> None:
    # $2.75 input, $16.50 output on the us. profile.
    cost = calculate_cost("bedrock/us.openai.gpt-5.4-high", 100_000, 2_000)
    assert cost == pytest.approx((100_000 * 2.75 + 2_000 * 16.5) / _M)
    assert cost == pytest.approx(0.308)


def test_a_custom_model_saved_under_an_unlisted_bedrock_alias_is_seeded_with_prices() -> None:
    """The settings panel's seed of such a name used to be the generic $0 / 128K one."""
    seed = _seed_new_custom_entry("bedrock/us.openai.gpt-5.4-high")
    assert seed["input_price_per_1M"] == pytest.approx(2.75)
    assert seed["output_price_per_1M"] == pytest.approx(16.5)
    assert seed["context_length"] == MODEL_INFO["bedrock/us.openai.gpt-5.4"].context_length
    assert "thinking" not in seed


def test_a_name_that_is_no_bedrock_alias_stays_unknown() -> None:
    assert not is_known_model("bedrock/us.openai.gpt-9-nova-high")
    assert not is_known_model("bedrock/us.meta.llama-9-high")
    assert not is_known_model("gpt-5.4-high")


def test_agent_run_on_an_unlisted_bedrock_alias_is_billed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End to end: the request is answered and its usage is billed at the base profile's rate."""
    monkeypatch.setattr(DEFAULT_CONFIG, "AWS_BEARER_TOKEN_BEDROCK", "bearer-token")
    monkeypatch.setattr(DEFAULT_CONFIG, "AWS_REGION", "us-east-1")
    seen: list[Request] = []

    def responder(request: Request) -> Reply:
        """Answer the turn with a ``finish`` call and a usage report."""
        seen.append(request)
        return _finish_reply(
            request.body["model"],
            {
                "input_tokens": 100_000,
                "input_tokens_details": {"cached_tokens": 40_000},
                "output_tokens": 2_000,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 102_000,
            },
        )

    agent = KISSAgent("bedrock-unlisted-alias")
    with ScriptedOpenAIServer(responder) as server:
        monkeypatch.setenv(BASE_URL_ENV_VAR, server.base_url.removesuffix("/v1") + "/openai/v1")
        result = agent.run(
            model_name="bedrock/us.openai.gpt-5.4-high",
            prompt_template="hi",
            max_steps=3,
            max_budget=5.0,
            verbose=False,
        )
    assert result == "done"
    assert [request.path for request in seen] == ["/openai/v1/responses"]
    assert [request.body["model"] for request in seen] == ["us.openai.gpt-5.4"]
    # 60K input at $2.75, 40K cached at $0.275, 2K output at $16.50.
    expected = (60_000 * 2.75 + 40_000 * 0.275 + 2_000 * 16.5) / _M
    assert agent.budget_used == pytest.approx(expected)
    assert agent.total_tokens_used == 102_000


def _finish_reply(model: str, usage: dict[str, Any]) -> Reply:
    """A Responses turn that calls ``finish`` and reports *usage*."""
    return Reply(
        json_body={
            "id": "resp_audit",
            "object": "response",
            "created_at": 0,
            "model": model,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "finish",
                    "arguments": json.dumps({"result": "done"}),
                    "status": "completed",
                }
            ],
            "usage": usage,
        }
    )


# ---------------------------------------------------------------------------
# Review round 1: an effort alias of a routed Gemini id, the region of a
# Bedrock client, and written tokens of a model without a write fee
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("alias", "tier", "factors"),
    [
        # gemini-2.5-pro-xhigh is sent as gemini-2.5-pro, which Gemini 3.8 Flash
        # serves: Flex halves cached input too ($0.075 -> $0.0375).
        ("gemini-2.5-pro-xhigh", "flex", (0.5, 0.5)),
        ("gemini-2.5-pro-xhigh", "priority", (1.8, 1.8)),
        # gemini-2.5-flash-xhigh is served by Gemini 3.5 Flash-Lite: cached
        # input $0.03 Standard, $0.02 Flex, $0.05 Priority.
        ("gemini-2.5-flash-xhigh", "flex", (0.5, 0.02 / 0.03)),
        ("gemini-2.5-flash-xhigh", "priority", (1.8, 0.05 / 0.03)),
        # Not routed: Gemini 2.5 Flash-Lite keeps cached input at the Standard
        # price on Flex.
        ("gemini-2.5-flash-lite-xhigh", "flex", (0.5, 1.0)),
    ],
)
def test_an_effort_alias_of_a_gemini_id_has_the_tier_factors_of_the_id_it_is_sent_as(
    alias: str, tier: str, factors: tuple[float, float]
) -> None:
    assert _tier_factors(alias, tier) == pytest.approx(factors)
    # 100K cached input tokens and nothing else, as the adapter bills them.
    model = GeminiModel(alias, api_key="test-key", model_config={"service_tier": tier})
    response = types.GenerateContentResponse(
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=100_000, cached_content_token_count=100_000
        ),
        sdk_http_response=types.HttpResponse(headers={"x-gemini-service-tier": tier}),
    )
    counts = model.extract_input_output_token_counts_from_response(response)
    billed = calculate_cost(model, *counts) * model.cost_multiplier_for_response(response)
    standard = calculate_cost(alias, 0, 0, 100_000)
    assert billed == pytest.approx(standard * factors[1])


def test_routed_gemini_alias_bills_the_published_cached_price() -> None:
    # Gemini 3.8 Flash on Flex: cached input $0.0375 per 1M tokens.
    model = GeminiModel("gemini-2.5-pro-xhigh", api_key="test-key")
    response = types.GenerateContentResponse(
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=100_000, cached_content_token_count=100_000
        ),
        sdk_http_response=types.HttpResponse(headers={"x-gemini-service-tier": "flex"}),
    )
    counts = model.extract_input_output_token_counts_from_response(response)
    billed = calculate_cost(model, *counts) * model.cost_multiplier_for_response(response)
    assert billed == pytest.approx(100_000 * 0.0375 / _M)


def _set_bedrock(monkeypatch: pytest.MonkeyPatch, region: str) -> None:
    monkeypatch.setattr(DEFAULT_CONFIG, "AWS_BEARER_TOKEN_BEDROCK", "bearer-token")
    monkeypatch.setattr(DEFAULT_CONFIG, "AWS_REGION", region)


@pytest.mark.parametrize(
    ("built_in", "client_in", "dollars"),
    [
        # Claude 3 Haiku: $0.25 / $1.25 in the commercial regions, $0.30 / $1.50
        # in AWS GovCloud; 10K input + 10K output tokens.
        ("us-east-1", "us-gov-west-1", 0.018),
        ("us-gov-west-1", "us-east-1", 0.015),
        ("us-gov-west-1", "us-gov-east-1", 0.018),
        ("us-east-1", "eu-west-1", 0.015),
    ],
)
def test_an_in_region_claude_id_bills_the_region_its_client_was_built_for(
    monkeypatch: pytest.MonkeyPatch, built_in: str, client_in: str, dollars: float
) -> None:
    """A region saved between building a model and its client moves both."""
    name = "bedrock/anthropic.claude-3-haiku-20240307-v1:0"
    _set_bedrock(monkeypatch, built_in)
    model = model_factory(name)
    _set_bedrock(monkeypatch, client_in)
    model.initialize("hi")
    assert model.client.aws_region == client_in
    assert calculate_cost(model, 10_000, 10_000) == pytest.approx(dollars)
    # A name alone is priced for the configured region, the client's here.
    assert calculate_cost(name, 10_000, 10_000) == pytest.approx(dollars)


def test_an_in_region_gpt_id_bills_the_region_its_client_was_built_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # GPT-5.6 Terra: $2.20 / $13.20 in a commercial region (1.1x OpenAI's
    # $2 / $12), $2.64 / $15.84 in AWS GovCloud (1.32x).
    name = "bedrock/openai.gpt-5.6-terra"
    monkeypatch.delenv(BASE_URL_ENV_VAR, raising=False)
    _set_bedrock(monkeypatch, "us-east-1")
    model = model_factory(name)
    assert calculate_cost(model, 10_000, 10_000) == pytest.approx((2.2 + 13.2) / 100)
    _set_bedrock(monkeypatch, "us-gov-west-1")
    model.initialize("hi")
    assert "us-gov-west-1" in str(model.client.base_url)
    assert calculate_cost(model, 10_000, 10_000) == pytest.approx((2.64 + 15.84) / 100)


def test_a_profile_id_keeps_its_price_whatever_region_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A cross-region profile names its geography itself.
    name = "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0"
    _set_bedrock(monkeypatch, "us-east-1")
    model = model_factory(name)
    before = model.info
    _set_bedrock(monkeypatch, "us-gov-west-1")
    model.initialize("hi")
    assert model.info is before
    assert calculate_cost(model, _SHORT, 0) * (_M / _SHORT) == pytest.approx(1.1)


@pytest.mark.parametrize(
    ("name", "input_rate"),
    [
        # No cache-write fee is published for these: a token written to the
        # cache is an input token and costs the input rate.
        ("gpt-5.5", 5.0),
        ("gpt-5.4", 2.5),
        ("bedrock/us.openai.gpt-5.5", 5.5),
        ("gemini-3.8-flash", 0.75),
        ("gemini-4-carbon", 4.0),
    ],
)
def test_written_tokens_of_a_model_without_a_write_fee_cost_the_input_rate(
    name: str, input_rate: float
) -> None:
    assert _rates(name)[0] == pytest.approx(input_rate)
    assert _rates(name)[3] == pytest.approx(input_rate)
    assert _rates(name)[4] == pytest.approx(input_rate)
    # Above the long-prompt threshold they cost what input costs there.
    long_prompt = (300_000, 0, 0, 20_000)
    as_input = (320_000, 0)
    assert calculate_cost(name, *long_prompt) == pytest.approx(calculate_cost(name, *as_input))


def test_models_with_a_write_fee_keep_it() -> None:
    # GPT-5.6 and GPT-6: 1.25x input for 30 minutes, 2.5x for 12 hours.
    assert _rates("gpt-6-astra")[3:] == pytest.approx((12.5, 25.0))
    assert _rates("gpt-5.6-terra")[3:] == pytest.approx((2.5, 5.0))
    # Claude: 1.25x for 5 minutes, 2x for an hour.
    assert _rates("claude-opus-5-5")[3:] == pytest.approx((5.0, 8.0))
