# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Test suite for model implementation coverage.

These tests verify the actual model implementations (AnthropicModel, GeminiModel,
OpenAICompatibleModel) using real API calls. No mocks are used.
"""

from types import SimpleNamespace

import pytest

from kiss.core.config import DEFAULT_CONFIG
from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import KISSError
from kiss.core.models.anthropic_model import AnthropicModel
from kiss.core.models.model_info import (
    MODEL_INFO,
    ModelInfo,
    _apply_cache_pricing,
    _openai_cache_read_multiplier,
    calculate_cost,
    model,
)
from kiss.tests.cli_locator_stub import stub_cli_locators  # noqa: F401
from kiss.tests.conftest import (
    requires_anthropic_api_key,
    requires_gemini_api_key,
    requires_openai_api_key,
)
from kiss.tests.core import local_anthropic_server as anthropic_server


def _mi_for_test(
    ctx: int,
    inp: float,
    out: float,
    fc: bool = True,
    emb: bool = False,
    gen: bool = True,
    cr: float | None = None,
    cw: float | None = None,
    cw1h: float | None = None,
    thinking: str | None = None,
) -> ModelInfo:
    """Local replacement for the old private ``_mi`` helper.

    The runtime model table now lives in MODEL_INFO.json so the
    short-syntax ``_mi`` helper is gone, but these tests still want to
    construct synthetic ``ModelInfo`` instances quickly.
    """
    return ModelInfo(ctx, inp, out, fc, emb, gen, cr, cw, cw1h, thinking)


MODEL_CONFIGS = [
    pytest.param("claude-haiku-4-5", "AnthropicModel", "4", marks=requires_anthropic_api_key),
    pytest.param("gemini-3-flash-preview", "GeminiModel", "6", marks=requires_gemini_api_key),
    pytest.param("gpt-4.1-mini", "OpenAICompatibleModel", "10", marks=requires_openai_api_key),
]


@requires_anthropic_api_key
class TestAnthropicModel:
    @pytest.mark.timeout(60)
    def test_normalize_content_blocks(self):
        m = model("claude-haiku-4-5")
        assert isinstance(m, AnthropicModel)
        m.initialize("test")
        assert m._normalize_content_blocks(None) == []
        input_blocks = [{"type": "text", "text": "Hello"}]
        assert m._normalize_content_blocks(input_blocks) == input_blocks

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize(
        "config_key,config_value,expected_key,expected_value",
        [
            ("max_completion_tokens", 500, "max_tokens", 500),
            ("stop", "END", "stop_sequences", ["END"]),
            ("stop", ["END", "STOP"], "stop_sequences", ["END", "STOP"]),
        ],
    )
    def test_build_create_kwargs_options(
        self, config_key, config_value, expected_key, expected_value
    ):
        m = model("claude-haiku-4-5", model_config={config_key: config_value})
        assert isinstance(m, AnthropicModel)
        m.initialize("test")
        kwargs = m._build_create_kwargs()
        assert kwargs.get(expected_key) == expected_value


class TestAnthropicTokenExtraction:
    def test_split_cache_creation_tokens_are_preserved(self):
        m = AnthropicModel("claude-opus-4-8", api_key="test")
        usage = SimpleNamespace(
            input_tokens=100,
            output_tokens=20,
            cache_read_input_tokens=30,
            cache_creation=SimpleNamespace(
                ephemeral_5m_input_tokens=40,
                ephemeral_1h_input_tokens=50,
            ),
        )
        response = SimpleNamespace(usage=usage)
        assert m.extract_input_output_token_counts_from_response(response) == (
            100,
            20,
            30,
            40,
            50,
        )

    def test_aggregate_cache_creation_is_conservative_one_hour(self):
        m = AnthropicModel("claude-opus-4-8", api_key="test")
        usage = SimpleNamespace(
            input_tokens=100,
            output_tokens=20,
            cache_read_input_tokens=30,
            cache_creation_input_tokens=50,
        )
        response = SimpleNamespace(usage=usage)
        assert m.extract_input_output_token_counts_from_response(response) == (
            100,
            20,
            30,
            0,
            50,
        )


@requires_gemini_api_key
class TestGeminiModel:
    @pytest.mark.timeout(60)
    def test_get_embedding(self):
        m = model("gemini-embedding-001")
        m.initialize("test")
        embedding = m.get_embedding("Hello world")
        assert isinstance(embedding, list)
        assert len(embedding) > 0
        assert isinstance(embedding[0], float)

    @pytest.mark.timeout(60)
    def test_get_embedding_explicit_model_overrides_instance(self):
        """``embedding_model`` wins over the instance's own model name."""
        m = model("gemini-3-flash-preview")
        m.initialize("test")
        embedding = m.get_embedding("Hello world", embedding_model="gemini-embedding-001")
        assert len(embedding) > 0

    @pytest.mark.timeout(60)
    def test_get_embedding_non_embedding_model_fails(self):
        """A chat model embeds under its own name and is rejected by the API.

        Regression: the old fallback to ``gemini-embedding-001`` made every
        Gemini model look like an embedder, so ``update_models.py`` flagged
        TTS and transcription models ``emb: true``.
        """
        m = model("gemini-3-flash-preview")
        m.initialize("test")
        with pytest.raises(KISSError, match="gemini-3-flash-preview"):
            m.get_embedding("Hello world")

    @pytest.mark.timeout(120)
    def test_update_models_embedding_probe(self):
        """The catalog probe passes only for a real Gemini embedding model."""
        from kiss.scripts.update_models import test_embedding as probe

        assert probe("gemini-embedding-001") is True
        assert probe("gemini-3-flash-preview") is False


@requires_openai_api_key
class TestOpenAIModel:
    @pytest.mark.timeout(60)
    def test_get_embedding(self):
        m = model("text-embedding-3-small")
        m.initialize("test")
        embedding = m.get_embedding("Hello world")
        assert isinstance(embedding, list)
        assert len(embedding) > 0
        assert isinstance(embedding[0], float)


class TestModelInfo:
    def test_all_models_have_valid_context_and_pricing(self):
        for name, info in MODEL_INFO.items():
            assert info.context_length > 0, f"{name}: invalid context_length"
            assert info.input_price_per_1M >= 0, f"{name}: invalid input_price"
            assert info.output_price_per_1M >= 0, f"{name}: invalid output_price"
            if info.is_embedding_supported:
                assert info.output_price_per_1M == 0.0, f"{name}: embedding should have 0 output"

    def test_every_model_asks_for_its_own_provider_key(self):
        """Every catalog entry's key must match the provider that routes it.

        The skip decision in ``has_api_key_for_model`` is only as good as
        this agreement: a vendor added to the routing registry with no
        matching credential here would make its live tests run without
        one (hanging on a 401) or skip when the key is present.
        """
        from kiss.core.models.model_info import get_model_provider
        from kiss.tests.conftest import get_required_api_key_for_model

        expected_by_provider = {
            "OpenAI": "OPENAI_API_KEY",
            "OpenRouter": "OPENROUTER_API_KEY",
            "Anthropic": "ANTHROPIC_API_KEY",
            "Gemini": "GEMINI_API_KEY",
            "Claude Code CLI": None,
            "Codex CLI": None,
            # Bedrock signs with AWS credentials (bearer token, key pair
            # or boto3's chain), not a single provider API key.
            "Bedrock": None,
            "Unknown": None,
        }
        seen = set()
        for name in MODEL_INFO:
            provider = get_model_provider(name)
            assert provider in expected_by_provider, f"{name} → {provider}"
            assert get_required_api_key_for_model(name) == expected_by_provider[provider]
            seen.add(provider)
        assert {"OpenAI", "Anthropic", "Gemini", "Codex CLI"} <= seen


class TestCachePricing:
    def test_anthropic_model_has_cache_pricing(self):
        info = MODEL_INFO["claude-sonnet-4-6"]
        assert info.cache_read_price_per_1M == pytest.approx(0.30)
        assert info.cache_write_price_per_1M == pytest.approx(3.75)
        assert info.cache_write_1h_price_per_1M == pytest.approx(6.00)

    def test_anthropic_cache_pricing_formula(self):
        for name, info in MODEL_INFO.items():
            if not name.startswith("claude-"):
                continue
            # platform.claude.com pricing: Fable/Mythos 5.2 $0.20 on $8 and
            # Fable/Mythos 5.1 $0.25 on $10 (0.025x), Opus 5.5 $0.20 on $4 and
            # Sonnet 5.5 $0.10 on $2 (0.05x), every other Claude 0.1x.
            read_mult = 0.1
            if name.startswith(
                (
                    "claude-fable-5-1",
                    "claude-mythos-5-1",
                    "claude-fable-5-2",
                    "claude-mythos-5-2",
                )
            ):
                read_mult = 0.025
            elif name.startswith(("claude-opus-5-5", "claude-sonnet-5-5")):
                read_mult = 0.05
            assert info.cache_read_price_per_1M == pytest.approx(
                info.input_price_per_1M * read_mult
            ), name
            assert info.cache_write_price_per_1M == pytest.approx(info.input_price_per_1M * 1.25)
            assert info.cache_write_1h_price_per_1M == pytest.approx(info.input_price_per_1M * 2.0)

    def test_fable_51_cache_read_is_quarter_of_a_tenth(self):
        """platform.claude.com pricing: Fable 5.1 cache hits are $0.25/MTok on a $10 base."""
        info = MODEL_INFO["claude-fable-5-1"]
        assert info.input_price_per_1M == pytest.approx(10.0)
        assert info.cache_read_price_per_1M == pytest.approx(0.25)
        assert info.cache_write_price_per_1M == pytest.approx(12.5)
        assert info.cache_write_1h_price_per_1M == pytest.approx(20.0)
        assert MODEL_INFO["claude-fable-5"].cache_read_price_per_1M == pytest.approx(1.0)
        cost = calculate_cost("claude-fable-5-1", 1_000, 500, 400_000, 2_000)
        assert cost == pytest.approx(
            (1_000 * 10.0 + 500 * 50.0 + 400_000 * 0.25 + 2_000 * 12.5) / 1e6
        )
        # openrouter/~anthropic/claude-fable-latest moved to Fable 5.2 on 2026-11-09.
        name = "openrouter/anthropic/claude-fable-5.1"
        assert MODEL_INFO[name].cache_read_price_per_1M == pytest.approx(0.25)
        assert MODEL_INFO[name].cache_write_price_per_1M == pytest.approx(12.5)

    def test_openai_model_has_cache_read_pricing(self):
        info = MODEL_INFO["gpt-4.1-mini"]
        assert info.cache_read_price_per_1M == pytest.approx(0.10)
        # No write fee: a written token costs the input rate ($0.40 per 1M).
        assert info.cache_write_price_per_1M is None
        assert calculate_cost("gpt-4.1-mini", 0, 0, 0, 10_000) == pytest.approx(0.004)

    def test_openai_gpt41_and_o3_cache_read_is_quarter(self):
        # o3-deep-research left the catalog in the 2026-09-22 refresh,
        # o4-mini in the 2026-11-05 one (OpenAI no longer lists them) and o3
        # in the 2026-12-11 one (shut down that day), so they are no longer
        # part of this set.
        for name in ("gpt-4.1", "gpt-4.1-mini"):
            info = MODEL_INFO[name]
            assert info.cache_read_price_per_1M == pytest.approx(info.input_price_per_1M * 0.25)

    def test_openai_gpt4o_and_o1_cache_read_is_half(self):
        # gpt-4, gpt-3.5-turbo, o1 and o3-mini left the catalog in the
        # 2026-11-05 refresh (OpenAI no longer lists them).
        for name in ("gpt-4o", "gpt-4o-mini"):
            info = MODEL_INFO[name]
            assert info.cache_read_price_per_1M == pytest.approx(info.input_price_per_1M * 0.5)

    def test_openai_cache_read_multiplier_classification(self):
        assert _openai_cache_read_multiplier("gpt-5.4") == 0.10
        assert _openai_cache_read_multiplier("gpt-5.4-pro") == 1.0
        assert _openai_cache_read_multiplier("gpt-chat-latest") == 0.10
        assert _openai_cache_read_multiplier("gpt-latest") == 0.10
        assert _openai_cache_read_multiplier("gpt-mini-latest") == 0.10
        assert _openai_cache_read_multiplier("gpt-image-1-mini") == 0.10
        assert _openai_cache_read_multiplier("gpt-image-2") == 0.25
        assert _openai_cache_read_multiplier("gpt-4.1") == 0.25
        assert _openai_cache_read_multiplier("o3") == 0.25
        assert _openai_cache_read_multiplier("o4-mini") == 0.25
        assert _openai_cache_read_multiplier("o1") == 0.50
        assert _openai_cache_read_multiplier("o3-mini") == 0.50
        assert _openai_cache_read_multiplier("gpt-4o") == 0.50

    def test_gemini_cache_pricing(self):
        for name in ("gemini-2.5-pro", "gemini-2.5-flash", "gemini-3.1-pro-preview"):
            info = MODEL_INFO[name]
            assert info.cache_read_price_per_1M == pytest.approx(info.input_price_per_1M * 0.1)
            # Gemini has no cache-write fee: a written token costs the input rate.
            assert info.cache_write_price_per_1M is None
            assert calculate_cost(name, 0, 0, 0, 10_000) == pytest.approx(
                10_000 * info.input_price_per_1M / 1e6
            )

    def test_openrouter_provider_cache_pricing(self):
        """openrouter.ai/api/v1/models ``pricing.input_cache_read`` / ``input_cache_write``
        (2026-09) are stored verbatim in the catalog for every gateway model."""
        # The 2026-10-20 refresh dropped openrouter/google/gemini-2.5-pro
        # from the bundled catalog; gemini-3.1-pro-preview is the current
        # Google gateway entry with a published 0.1x cache read ($0.20 on $2).
        g = MODEL_INFO["openrouter/google/gemini-3.1-pro-preview"]
        assert g.cache_read_price_per_1M == pytest.approx(0.20)
        assert g.cache_read_price_per_1M == pytest.approx(g.input_price_per_1M * 0.1)
        assert MODEL_INFO["openrouter/openai/gpt-5.5"].cache_read_price_per_1M == pytest.approx(
            MODEL_INFO["openrouter/openai/gpt-5.5"].input_price_per_1M * 0.1
        )
        assert MODEL_INFO["openrouter/openai/gpt-4o"].cache_read_price_per_1M == pytest.approx(
            MODEL_INFO["openrouter/openai/gpt-4o"].input_price_per_1M * 0.5
        )
        # DeepSeek's OpenRouter prices are floating averages over several
        # providers whose cache-read discounts differ, so every
        # ``update_models.py`` refresh moves both the absolute prices and
        # the cache-read / input ratio (2026-10: flash 0.0224 / 0.022).
        # Only the shape is pinned: a positive cache-read price is stored
        # and no cache-write price is invented.
        for name, cap in (
            ("openrouter/deepseek/deepseek-v4-flash", 1),
            ("openrouter/deepseek/deepseek-v4-pro", 5),
        ):
            d = MODEL_INFO[name]
            assert 0 < d.input_price_per_1M < cap
            assert d.cache_read_price_per_1M is not None
            assert 0 < d.cache_read_price_per_1M < cap
            assert d.cache_write_price_per_1M is None
        # Qwen: OpenRouter publishes a cache-write price for this model again
        # since the 2026-12-18 refresh ($2.50 on $2.00 input; the 2026-10-13
        # sync had dropped it), stored verbatim like the read price.
        q = MODEL_INFO["openrouter/qwen/qwen3.8-max-0902"]
        assert q.cache_read_price_per_1M == pytest.approx(0.25)
        assert q.cache_write_price_per_1M == pytest.approx(2.5)
        # qwen3.7-plus became a multi-provider average in the 2026-12-11
        # refresh (0.064 on 0.32 -> 0.0448 on 0.2208): the discount is pinned.
        p = MODEL_INFO["openrouter/qwen/qwen3.7-plus"]
        assert p.cache_read_price_per_1M is not None
        assert 0 < p.cache_read_price_per_1M < p.input_price_per_1M
        # Kimi's cache-read price is another multi-provider average
        # (0.07 → 0.15 in the 2026-10-13 sync); pin the discount, not the number.
        # k2.6: OpenRouter lists none for k2.5 since the 2026-11-28 sync.
        k = MODEL_INFO["openrouter/moonshotai/kimi-k2.6"]
        assert k.cache_read_price_per_1M is not None
        assert 0 < k.cache_read_price_per_1M < k.input_price_per_1M
        assert MODEL_INFO["openrouter/x-ai/grok-4.3"].cache_read_price_per_1M == pytest.approx(0.2)
        assert MODEL_INFO["openrouter/x-ai/grok-4.5"].cache_read_price_per_1M == pytest.approx(0.3)
        assert MODEL_INFO["openrouter/x-ai/grok-4.5-high"].cache_read_price_per_1M == pytest.approx(
            0.3
        )
        # A vendor OpenRouter lists without a cache-read price bills cache reads at input price.
        m = MODEL_INFO["openrouter/cohere/command-r7b-12-2024"]
        assert m.cache_read_price_per_1M is None
        assert calculate_cost("openrouter/cohere/command-r7b-12-2024", 0, 0, 1_000_000, 0) == (
            pytest.approx(m.input_price_per_1M)
        )

    def test_openrouter_google_prefix_fallback_is_a_tenth(self):
        """A gateway Gemini entry without catalog cache prices gets Google's 0.1x rate."""
        info = _mi_for_test(1_000_000, 2.0, 12.0)
        _apply_cache_pricing("openrouter/google/gemini-9-pro", info)
        assert info.cache_read_price_per_1M == pytest.approx(0.2)
        assert info.cache_write_price_per_1M is None

    def test_openrouter_unknown_vendor_has_no_cache_discount(self):
        """No prefix rule and no catalog price: the entry keeps ``None`` (full input price)."""
        for name in (
            "openrouter/deepseek/deepseek-v9",
            "openrouter/qwen/qwen9",
            "openrouter/x-ai/grok-9",
        ):
            info = _mi_for_test(100_000, 1.0, 2.0)
            _apply_cache_pricing(name, info)
            assert info.cache_read_price_per_1M is None, name
            assert info.cache_write_price_per_1M is None, name

    def test_openrouter_anthropic_cache_pricing(self):
        info = MODEL_INFO["openrouter/anthropic/claude-opus-4.8"]
        assert info.cache_read_price_per_1M == pytest.approx(info.input_price_per_1M * 0.1)
        assert info.cache_write_price_per_1M == pytest.approx(info.input_price_per_1M * 1.25)
        assert info.cache_write_1h_price_per_1M == pytest.approx(info.input_price_per_1M * 2.0)

    def test_gpt_oss_openrouter_takes_only_the_published_cache_price(self):
        """gpt-oss has no OpenAI-native cache rule: only OpenRouter's published price applies.

        The literal price is not pinned: openrouter.ai listed $0.075 cache read
        on $0.15 input in 2026-08 and no cache read at all on $0.037 input in
        2026-09, and ``update_models.py`` tracks the live row.  What must hold
        is that the entry carries the published read price or ``None`` (billed
        at the full input price), never an OpenAI multiple, and that no write
        price is synthesized.
        """
        info = MODEL_INFO["openrouter/openai/gpt-oss-120b"]
        cache_read = info.cache_read_price_per_1M
        assert cache_read is None or 0 < cache_read <= info.input_price_per_1M
        assert info.cache_write_price_per_1M is None
        fresh = _mi_for_test(131_072, 0.15, 0.6)
        _apply_cache_pricing("openrouter/openai/gpt-oss-120b", fresh)
        assert fresh.cache_read_price_per_1M is None
        assert fresh.cache_write_price_per_1M is None

    def test_embedding_models_no_cache_pricing(self):
        for name in ("text-embedding-3-small", "text-embedding-3-large", "text-embedding-ada-002"):
            info = MODEL_INFO[name]
            assert info.cache_read_price_per_1M is None
            assert info.cache_write_price_per_1M is None

    def test_calculate_cost_numeric_per_family(self):
        assert calculate_cost("gpt-5.5", 0, 0, 1_000_000, 0) == pytest.approx(1.00)
        assert calculate_cost("gpt-4o", 0, 0, 1_000_000, 0) == pytest.approx(1.25)
        assert calculate_cost("gpt-4.1", 0, 0, 1_000_000, 0) == pytest.approx(0.50)
        # 1M cached tokens is a prompt over 200K: gemini-3.1-pro-preview reads its cache
        # at $0.40 there ($0.20 up to 200K).  gemini-2.5-pro, which Google serves and
        # bills as gemini-3.8-flash since 2026-12-01, reads it at $0.075 at any size.
        assert calculate_cost("gemini-3.1-pro-preview", 0, 0, 1_000_000, 0) == pytest.approx(0.40)
        assert calculate_cost("gemini-2.5-pro", 0, 0, 1_000_000, 0) == pytest.approx(0.075)
        assert calculate_cost("claude-opus-4-8", 0, 0, 0, 1_000_000) == pytest.approx(6.25)
        assert calculate_cost("claude-opus-4-8", 0, 0, 0, 0, 1_000_000) == pytest.approx(10.00)
        assert calculate_cost("gpt-5.4", 1_000_000, 1_000_000, 1_000_000, 0) == pytest.approx(
            5.0 + 22.5 + 0.5
        )

    def test_calculate_cost_strips_provider_prefix(self):
        assert calculate_cost("openai/gpt-5.5", 0, 0, 1_000_000, 0) == pytest.approx(1.00)

    def test_apply_cache_pricing_respects_existing_prices(self):
        info = _mi_for_test(1000, 10.0, 20.0, cr=1.0, cw=2.0)
        _apply_cache_pricing("gpt-4o", info)
        assert info.cache_read_price_per_1M == 1.0
        assert info.cache_write_price_per_1M == 2.0

    def test_model_info_explicit_cache_prices_override_loop(self):
        info = _mi_for_test(1000, 10.0, 20.0, cr=1.0, cw=2.0)
        assert info.cache_read_price_per_1M == 1.0
        assert info.cache_write_price_per_1M == 2.0

    def test_long_context_tiers_apply_after_threshold(self):
        expected_openai = (201_000 * 10.00 + 201_000 * 45.00 + 201_000 * 1.00) / 1_000_000
        assert calculate_cost("gpt-5.5", 201_000, 201_000, 201_000, 0) == pytest.approx(
            expected_openai
        )
        # gemini-3.1-pro-preview over 200K prompt tokens: $4.00 / $18.00, cached $0.40
        # ($2.00 / $12.00 / $0.20 up to 200K).
        expected_gemini = (201_000 * 4.00 + 201_000 * 18.00 + 201_000 * 0.40) / 1_000_000
        assert calculate_cost(
            "gemini-3.1-pro-preview", 201_000, 201_000, 201_000, 0
        ) == pytest.approx(expected_gemini)
        # gemini-2.5-pro has had no such tier since 2026-12-01: Google serves and bills
        # it as gemini-3.8-flash, $0.75 / $3.75 and $0.075 cached at any prompt size
        # (it was $2.50 / $15.00 / $0.25 over 200K).
        expected_flat = (201_000 * 0.75 + 201_000 * 3.75 + 201_000 * 0.075) / 1_000_000
        assert calculate_cost("gemini-2.5-pro", 201_000, 201_000, 201_000, 0) == pytest.approx(
            expected_flat
        )

    def test_image_model_prices_updated_to_current_text_defaults(self):
        # gpt-image-1-mini and gpt-image-1.5 left the catalog on 2026-12-02, when
        # OpenAI stopped listing them: gpt-image-2 and its snapshot are the image
        # models priced here, text tokens at $5.00 / $30.00 per 1M.
        for name in ("gpt-image-2", "gpt-image-2-2026-04-21"):
            assert MODEL_INFO[name].input_price_per_1M == pytest.approx(5.00)
            assert MODEL_INFO[name].output_price_per_1M == pytest.approx(30.00)


@requires_anthropic_api_key
class TestAnthropicCacheControl:
    @pytest.mark.timeout(60)
    def test_cache_control_disabled_via_model_config(self):
        m = model("claude-haiku-4-5", model_config={"enable_cache": False})
        assert isinstance(m, AnthropicModel)
        m.initialize("test prompt")

        def dummy_tool(x: str) -> str:
            """A dummy tool."""
            return x

        openai_schema = m._build_openai_tools_schema({"dummy_tool": dummy_tool})
        tools = m._build_anthropic_tools_schema(openai_schema)
        kwargs = m._build_create_kwargs(tools=tools)
        assert "cache_control" not in kwargs["tools"][-1]
        msg = m.conversation[0]
        assert isinstance(msg["content"], str)


def write_essay(content: str) -> str:
    """Save an essay.

    Args:
        content: The full essay text.
    """
    return f"saved {len(content)} chars"


@requires_anthropic_api_key
@pytest.mark.timeout(180)
def test_large_tool_argument_streams_within_stall_timeout() -> None:
    """A long tool argument must not leave the stream silent past the stall watchdog.

    Without fine-grained tool streaming the API buffers the whole parameter
    (about 20 s for this essay on Haiku), so a 6 s ``stream_stall_timeout``
    aborts the call.  The nightly index run died the same way at 180 s
    while writing its ~78 KB ``finish`` summary: a live probe of
    ``claude-fable-5-1`` with that request shape went silent for 420 s
    on an 82 KB ``finish`` argument, while the fixed adapter returned a
    78 KB one in 395 s under the default 180 s stall timeout.
    """
    m = model("claude-haiku-4-5", model_config={"stream_stall_timeout": 6.0})
    m.initialize("Write a 1500-word essay about rivers and save it with write_essay.")
    calls, _, _ = m.generate_and_process_with_tools({"write_essay": write_essay})
    assert calls[0]["name"] == "write_essay"
    assert len(calls[0]["arguments"]["content"]) > 4000


def test_malformed_streamed_tool_json_is_retried_not_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fine-grained tool streaming may send invalid JSON; the SDK's partial
    parser would silently drop the bad trailing value and run ``finish``
    with a truncated argument.  The step must be retried instead."""
    bad = anthropic_server.tool_use_message("finish", {}, 100, "toolu_bad")
    bad["raw_json"] = '{"result": "<p>half</p>", "is_continue": tru'
    good = anthropic_server.tool_use_message("finish", {"result": "<p>ok</p>"}, 100, "toolu_ok")
    with anthropic_server.serve([bad, good]) as (url, requests):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
        monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
        result = KISSAgent("malformed-tool-json").run(
            model_name=anthropic_server.MODEL,
            prompt_template="Finish now.",
            tools=[],
            max_steps=3,
            max_budget=50.0,
            verbose=False,
        )
    assert "<p>ok</p>" in result
    assert sum(1 for r in requests if r.get("stream")) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
