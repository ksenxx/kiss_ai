# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Cost audit 2026-12-05: OpenAI GPT on Amazon Bedrock in AWS GovCloud (US).

KISS billed these models at 1.35x OpenAI's list rate, the figure the AWS
model cards print (GPT-5.4 "$3.375 | — | $0.3375 | $20.25", GPT-5.6
Terra "$2.70 | $3.375 | $0.27 | $16.20").  The AWS price list has the
usage types of the bill, and it says 1.32x (1.2x the commercial
in-region rate):

https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/us-gov-west-1/index.json
(offer ``AmazonBedrock``, version 20261204184017, read 2026-12-05; the
versions 20260930230255, 20261102165015 and 20261129014822 hold the same
figures).  The audit of 2026-12-02 had read the offer
``AmazonBedrockFoundationModels``, which holds the Claude usage types
only, and so took the GPT rates from the cards.

Every figure below is the ``pricePerUnit`` of the usage type named
beside it (``UGW1-`` is us-gov-west-1; us-gov-east-1 holds the three
GPT-5.4 usage types as ``UGE1-`` at the same prices).  Each test failed
before the fix: KISS's figures were 1.35 / 1.32 = 1.0227x these.
"""

from __future__ import annotations

import pytest

from kiss.core.config import DEFAULT_CONFIG
from kiss.core.models.model_info import bedrock_price_factor, calculate_cost

_M = 1_000_000
# Below the long-context threshold of the GPT models (272K input tokens).
_SHORT = 10_000
# Above it.
_LONG = 300_000

# (model, input, output, cache read, 30-minute cache write) in USD per 1M
# tokens, Standard tier, 272K input tokens or fewer:
# UGW1-openai.<model>-mantle-{input,output,cache-read}-tokens-standard and
# UGW1-openai.<model>-mantle-cache-write-tokens-30m-standard.  GPT-5.4 has
# no cache-write usage type (``None``).
_PRICE_LIST_SHORT = [
    ("gpt-5.4", 3.30, 19.80, 0.33, None),
    ("gpt-5.6-terra", 2.64, 15.84, 0.264, 3.30),
    ("gpt-5.6-luna", 0.264, 1.584, 0.0264, 0.33),
]
# The same for more than 272K input tokens: the usage types ending in
# ``-long-ctx-standard``.  GPT-5.4 has none in GovCloud.
_PRICE_LIST_LONG = [
    ("gpt-5.6-terra", 5.28, 23.76, 0.528, 6.60),
    ("gpt-5.6-luna", 0.528, 2.376, 0.0528, 0.66),
]


def _profile(model: str) -> str:
    return f"bedrock/us-gov.openai.{model}"


@pytest.mark.parametrize(
    ("model", "input_rate", "output_rate", "read_rate", "write_rate"), _PRICE_LIST_SHORT
)
def test_govcloud_gpt_bills_the_price_list_short_context_rates(
    model: str,
    input_rate: float,
    output_rate: float,
    read_rate: float,
    write_rate: float | None,
) -> None:
    name = _profile(model)
    per_million = _M / _SHORT
    assert calculate_cost(name, _SHORT, 0) * per_million == pytest.approx(input_rate)
    assert calculate_cost(name, 0, _SHORT) * per_million == pytest.approx(output_rate)
    assert calculate_cost(name, 0, 0, _SHORT) * per_million == pytest.approx(read_rate)
    if write_rate is not None:
        assert calculate_cost(name, 0, 0, 0, _SHORT) * per_million == pytest.approx(write_rate)


@pytest.mark.parametrize(
    ("model", "input_rate", "output_rate", "read_rate", "write_rate"), _PRICE_LIST_LONG
)
def test_govcloud_gpt_bills_the_price_list_long_context_rates(
    model: str, input_rate: float, output_rate: float, read_rate: float, write_rate: float
) -> None:
    name = _profile(model)
    # 300K fresh input tokens put the request over the threshold; each
    # other kind of token is then added to it on its own.
    base = calculate_cost(name, _LONG, 0)
    assert base == pytest.approx(_LONG * input_rate / _M)
    assert calculate_cost(name, _LONG, _SHORT) - base == pytest.approx(_SHORT * output_rate / _M)
    assert calculate_cost(name, _LONG, 0, _SHORT) - base == pytest.approx(_SHORT * read_rate / _M)
    assert calculate_cost(name, _LONG, 0, 0, _SHORT) - base == pytest.approx(
        _SHORT * write_rate / _M
    )


def test_one_request_on_govcloud_gpt_terra_costs_what_the_price_list_adds_up_to() -> None:
    # 100K input, 50K cache read, 20K cache write, 8K output, short context.
    cost = calculate_cost(_profile("gpt-5.6-terra"), 100_000, 8_000, 50_000, 20_000)
    assert cost == pytest.approx(
        (100_000 * 2.64 + 8_000 * 15.84 + 50_000 * 0.264 + 20_000 * 3.30) / _M
    )
    # The model cards' 1.35x would make it $0.480600.
    assert cost == pytest.approx(0.469920)


@pytest.mark.parametrize("region", ["us-gov-west-1", "us-gov-east-1"])
def test_an_in_region_gpt_5_4_id_bills_the_govcloud_price_list_rate(
    monkeypatch: pytest.MonkeyPatch, region: str
) -> None:
    """UGW1- / UGE1-openai.gpt-5.4-mantle-*-tokens-standard: $3.30 / $19.80 / $0.33."""
    name = "bedrock/openai.gpt-5.4"
    monkeypatch.setattr(DEFAULT_CONFIG, "AWS_REGION", region)
    assert bedrock_price_factor(name) == 1.32
    cost = calculate_cost(name, 10_000, 10_000, 10_000)
    assert cost == pytest.approx((3.30 + 19.80 + 0.33) / 100)
    # The commercial regions sell it at one rate, 1.1x OpenAI's $2.50 / $15.
    monkeypatch.setattr(DEFAULT_CONFIG, "AWS_REGION", "us-east-1")
    assert bedrock_price_factor(name) == 1.1
    assert calculate_cost(name, 10_000, 10_000) == pytest.approx((2.75 + 16.50) / 100)


def test_govcloud_gpt_is_billed_1_2x_the_commercial_in_region_rate() -> None:
    """What the price list shows for every GPT usage type: GovCloud = 1.2 x in-region."""
    for model in ("gpt-5.4", "gpt-5.6-terra", "gpt-5.6-luna"):
        govcloud = calculate_cost(_profile(model), 10_000, 10_000, 10_000)
        commercial = calculate_cost(f"bedrock/us.openai.{model}", 10_000, 10_000, 10_000)
        assert govcloud == pytest.approx(1.2 * commercial)


def test_the_claude_factor_in_govcloud_is_unchanged() -> None:
    assert bedrock_price_factor("bedrock/us-gov.anthropic.claude-fable-5-2") == 1.2
    assert bedrock_price_factor("bedrock/us-gov.openai.gpt-5.6-terra-high") == 1.32
    assert bedrock_price_factor("bedrock/us.openai.gpt-5.6-terra") == 1.1
    assert bedrock_price_factor("bedrock/global.openai.gpt-5.6-terra") == 1.0
