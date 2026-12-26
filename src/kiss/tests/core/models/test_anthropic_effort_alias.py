# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``AnthropicModel`` effort levels: ``reasoning_effort`` and ``-{level}`` aliases.

Anthropic's Messages API takes the effort level as ``output_config.effort``
(``low`` / ``medium`` / ``high`` / ``xhigh`` / ``max``) and only knows the
base model ids — ``claude-opus-5-5-medium`` answers 404
``not_found_error``.  The adapter therefore has to:

* send the alias's base id (``alias_of``) as ``model``;
* turn the alias's catalog ``thinking`` level, or an explicit
  ``model_config["reasoning_effort"]``, into ``output_config.effort``;
* send the base entry's own ``thinking`` level (``high``) for a bare base
  name, so the request matches the catalog instead of the vendor default
  (``medium`` on Opus 5.5 and Haiku 5.5, ``high`` on Fable 5.1 and Sonnet 5.5);
* send nothing for a base entry without a ``thinking`` level (the models
  that reject the parameter);
* keep a caller-supplied native ``output_config.effort`` untouched.

Request kwargs are inspected through ``_build_create_kwargs``; no network
call is made.  The catalog checks run against the bundled ``MODEL_INFO``.
"""

from __future__ import annotations

from typing import Any

import pytest

from kiss.core.models.anthropic_model import (
    ANTHROPIC_EFFORT_LEVELS,
    AnthropicModel,
    _effort_level_for,
)
from kiss.core.models.model_info import MODEL_INFO, calculate_cost

_PROMPT = "Say hello in one word."


def _kwargs(name: str, model_config: dict[str, Any] | None = None) -> dict[str, Any]:
    m = AnthropicModel(name, model_config=model_config or {}, api_key="sk-test")
    m.initialize(_PROMPT)
    return m._build_create_kwargs()


# ---------------------------------------------------------------------------
# Catalog shape
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base", ["claude-opus-5-5", "claude-sonnet-5-5"])
def test_catalog_ships_five_effort_aliases(base: str) -> None:
    """The user's ask: low / medium / high / xhigh / max for Opus 5.5 and Sonnet 5.5."""
    for level in ANTHROPIC_EFFORT_LEVELS:
        info = MODEL_INFO[f"{base}-{level}"]
        assert info.alias_of == base
        assert info.thinking == level
        assert info.input_price_per_1M == MODEL_INFO[base].input_price_per_1M
        assert info.output_price_per_1M == MODEL_INFO[base].output_price_per_1M


def test_catalog_respects_per_generation_ladders() -> None:
    assert "claude-opus-4-6-max" in MODEL_INFO
    assert "claude-opus-4-6-xhigh" not in MODEL_INFO
    assert "claude-sonnet-4-6-xhigh" not in MODEL_INFO
    assert "claude-opus-4-5-high" in MODEL_INFO
    assert "claude-opus-4-5-max" not in MODEL_INFO
    for name in MODEL_INFO:
        if name.startswith(("claude-haiku-4-5", "claude-sonnet-4-5")):
            assert MODEL_INFO[name].alias_of is None, name


def test_default_model_name_resolves_in_catalog() -> None:
    """``get_default_model()`` returns ``claude-opus-5-5-medium`` when only
    ``ANTHROPIC_API_KEY`` is set; that name used to be absent (→ 404)."""
    assert MODEL_INFO["claude-opus-5-5-medium"].alias_of == "claude-opus-5-5"


# ---------------------------------------------------------------------------
# Request shape
# ---------------------------------------------------------------------------


def test_alias_sends_base_id_and_effort() -> None:
    kw = _kwargs("claude-opus-5-5-medium")
    assert kw["model"] == "claude-opus-5-5"
    assert kw["output_config"] == {"effort": "medium"}
    assert "reasoning_effort" not in kw
    # Thinking heuristics must see the base id, not the alias.
    assert kw["thinking"] == {"type": "adaptive", "display": "summarized"}


@pytest.mark.parametrize("level", ANTHROPIC_EFFORT_LEVELS)
def test_every_level_alias_maps_to_output_config(level: str) -> None:
    kw = _kwargs(f"claude-sonnet-5-5-{level}")
    assert kw["model"] == "claude-sonnet-5-5"
    assert kw["output_config"]["effort"] == level


def test_bare_base_sends_its_catalog_level() -> None:
    """The bare ``claude-opus-5-5`` runs at the catalog's ``thinking``
    level (``high``), not at Anthropic's omitted-effort default
    (``medium`` on Opus 5.5)."""
    kw = _kwargs("claude-opus-5-5")
    assert kw["model"] == "claude-opus-5-5"
    assert MODEL_INFO["claude-opus-5-5"].thinking == "high"
    assert kw["output_config"] == {"effort": "high"}
    assert "reasoning_effort" not in kw
    assert _effort_level_for("claude-opus-5-5", {}) == "high"


def test_every_base_with_a_level_sends_it() -> None:
    """Every direct ``claude-*`` base entry sends exactly its catalog level,
    and one without a level (the parameter is rejected) sends none."""
    checked = 0
    for name, info in MODEL_INFO.items():
        if not name.startswith("claude-") or info.alias_of:
            continue
        kw = _kwargs(name)
        if info.thinking in ANTHROPIC_EFFORT_LEVELS:
            assert kw["output_config"] == {"effort": info.thinking}, name
            checked += 1
        else:
            assert "output_config" not in kw, name
    assert checked > 0
    assert "output_config" not in _kwargs("claude-haiku-4-5")
    assert MODEL_INFO["claude-haiku-4-5"].thinking is None


def test_bedrock_bare_base_sends_the_claude_catalog_level() -> None:
    """A bare Bedrock id resolves to the Claude base entry behind it for effort."""
    m = AnthropicModel("bedrock/us.anthropic.claude-opus-5-5", api_key="bearer", bedrock=True)
    m.initialize(_PROMPT)
    kw = m._build_create_kwargs()
    assert kw["output_config"] == {"effort": "high"}


def test_explicit_reasoning_effort_on_base() -> None:
    kw = _kwargs("claude-opus-5-5", {"reasoning_effort": "low"})
    assert kw["output_config"] == {"effort": "low"}
    assert "reasoning_effort" not in kw


def test_explicit_reasoning_effort_overrides_alias_level() -> None:
    kw = _kwargs("claude-opus-5-5-medium", {"reasoning_effort": "max"})
    assert kw["output_config"] == {"effort": "max"}


def test_native_output_config_effort_wins() -> None:
    kw = _kwargs("claude-opus-5-5-medium", {"output_config": {"effort": "high"}})
    assert kw["output_config"] == {"effort": "high"}


def test_native_output_config_other_keys_are_merged() -> None:
    kw = _kwargs("claude-opus-5-5-high", {"output_config": {"format": {"type": "json"}}})
    assert kw["output_config"] == {"format": {"type": "json"}, "effort": "high"}


def test_extended_thinking_alias_keeps_budget_thinking() -> None:
    """Opus 4.5 uses ``thinking.type=enabled`` + budget; effort rides along."""
    kw = _kwargs("claude-opus-4-5-high")
    assert kw["model"] == "claude-opus-4-5"
    assert kw["output_config"] == {"effort": "high"}
    assert kw["thinking"]["type"] == "enabled"


# ---------------------------------------------------------------------------
# Default max_tokens ceiling (regression: Opus 4.5 is capped at 64000)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("claude-opus-4-5", 64000),
        ("claude-opus-4-5-20251101", 64000),
        ("claude-opus-4-6", 65536),
        ("claude-opus-4-7", 65536),
        ("claude-opus-5-5", 65536),
        ("claude-opus-5-5-xhigh", 65536),
        ("claude-sonnet-5-5", 64000),
        ("claude-sonnet-4-6", 64000),
    ],
)
def test_default_max_tokens_ceiling(name: str, expected: int) -> None:
    assert _kwargs(name)["max_tokens"] == expected


def test_user_max_tokens_is_kept() -> None:
    assert _kwargs("claude-opus-5-5-max", {"max_tokens": 4096})["max_tokens"] == 4096


# ---------------------------------------------------------------------------
# Cost parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level", ANTHROPIC_EFFORT_LEVELS)
def test_alias_costs_the_same_as_base(level: str) -> None:
    base = calculate_cost("claude-opus-5-5", 1000, 500, 200, 100)
    alias = calculate_cost(f"claude-opus-5-5-{level}", 1000, 500, 200, 100)
    assert base > 0
    assert alias == base


# ---------------------------------------------------------------------------
# OpenRouter fallback twin
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level", ANTHROPIC_EFFORT_LEVELS)
def test_alias_keeps_openrouter_twin(level: str) -> None:
    """The OpenRouter slug carries the same generated effort aliases, so the level survives."""
    from kiss.core.models.model_info import MODEL_INFO, openrouter_twin

    assert openrouter_twin("claude-opus-5-5") == "openrouter/anthropic/claude-opus-5.5"
    twin = f"openrouter/anthropic/claude-opus-5.5-{level}"
    assert openrouter_twin(f"claude-opus-5-5-{level}") == twin
    assert MODEL_INFO[twin].alias_of == "openrouter/anthropic/claude-opus-5.5"
    assert MODEL_INFO[twin].thinking == level


def test_alias_falls_back_to_the_bare_twin_without_a_leveled_one() -> None:
    """Haiku 4.5 has no effort ladder on either side: a bare twin, no invented alias."""
    from kiss.core.models.model_info import MODEL_INFO, openrouter_twin

    assert "openrouter/anthropic/claude-haiku-4.5-low" not in MODEL_INFO
    assert openrouter_twin("claude-haiku-4-5") == "openrouter/anthropic/claude-haiku-4.5"


def test_openai_alias_twin_keeps_level_when_openrouter_has_it() -> None:
    from kiss.core.models.model_info import openrouter_twin

    assert openrouter_twin("gpt-6.1-sol-medium") == "openrouter/openai/gpt-6.1-sol-medium"
    assert openrouter_twin("openrouter/openai/gpt-6.1-sol-medium") is None


def test_harbor_prefixed_alias_keeps_openrouter_twin() -> None:
    from kiss.core.models.model_info import openrouter_twin

    assert openrouter_twin("anthropic/claude-opus-5-5-medium") == (
        "openrouter/anthropic/claude-opus-5.5-medium"
    )
    assert openrouter_twin("openai/gpt-6.1-sol-xhigh") == "openrouter/openai/gpt-6.1-sol-xhigh"
    assert openrouter_twin("openrouter/anthropic/claude-opus-5.5") is None


# ---------------------------------------------------------------------------
# Opus 5.6 on every route, and Claude aliases the catalog does not list
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level", ANTHROPIC_EFFORT_LEVELS)
@pytest.mark.parametrize(
    ("alias", "wire_id"),
    [
        ("claude-opus-5-6", "claude-opus-5-6"),
        ("bedrock/global.anthropic.claude-opus-5-6", "global.anthropic.claude-opus-5-6"),
        ("bedrock/us.anthropic.claude-opus-5-6", "us.anthropic.claude-opus-5-6"),
        # A Claude model newer than the catalog: no entry, base or alias.
        ("claude-opus-5-7", "claude-opus-5-7"),
        ("bedrock/global.anthropic.claude-opus-5-7", "global.anthropic.claude-opus-5-7"),
    ],
)
def test_claude_alias_sends_base_id_adaptive_thinking_and_level(
    alias: str, wire_id: str, level: str
) -> None:
    """``-{level}`` on any Claude name is its effort, listed in the catalog or not.

    An unlisted alias went out as ``claude-opus-5-7-high`` (404) with
    thinking off; a Bedrock one as its base without thinking or effort.
    """
    bedrock = alias.startswith("bedrock/")
    m = AnthropicModel(f"{alias}-{level}", api_key="sk-test", bedrock=bedrock)
    m.initialize(_PROMPT)
    kwargs = m._build_create_kwargs()
    assert kwargs["model"] == wire_id
    assert kwargs["output_config"] == {"effort": level}
    assert kwargs["thinking"]["type"] == "adaptive"
    if bedrock:
        # Bedrock caches through explicit breakpoints only: the last block's.
        assert "cache_control" not in kwargs
        assert kwargs["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    else:
        assert kwargs["cache_control"] == {"type": "ephemeral"}


def test_claude_alias_level_reads_a_level_only_off_a_claude_name() -> None:
    """No Claude id ends in a level; other vendors' ids may (``o3-mini-high``)."""
    from kiss.core.models.model_info import _strip_thinking_alias, claude_alias_level

    o3_alias = "openrouter/openai/o3-mini-high"
    assert _strip_thinking_alias(o3_alias) == o3_alias
    assert _strip_thinking_alias("claude-opus-5-7-medium") == "claude-opus-5-7"
    assert claude_alias_level("openrouter/openai/o3-mini-high") == ""
    assert claude_alias_level("cc/claude-opus-5-7-max") == "max"
    assert claude_alias_level("openrouter/anthropic/claude-opus-5.7-low") == "low"
    assert claude_alias_level("claude-opus-5-7") == ""
    assert claude_alias_level("bedrock/us.anthropic.claude-opus-5-6-v1-xhigh") == "xhigh"
    # Before generation 5 the ladders are partial and the catalog lists them.
    for old in ("claude-haiku-4-5-high", "claude-opus-4-5-max"):
        assert claude_alias_level(old) == ""
        assert _strip_thinking_alias(old) == old
    assert claude_alias_level("claude-opus-4-6-xhigh") == ""
    # A name registered as a model id of its own is no alias.
    entry = {"context_length": 1000, "input_price_per_1M": 1.0, "output_price_per_1M": 1.0}
    assert claude_alias_level("claude-opus-5-8-high", {"claude-opus-5-8-high": entry}) == ""


def test_unlisted_claude_aliases_at_two_levels_are_two_efforts() -> None:
    """The fan-out guard tells unlisted aliases apart by the level the adapters send."""
    from kiss.core.models.model_families import same_model_and_effort

    assert not same_model_and_effort("claude-opus-5-7-low", "claude-opus-5-7-max")
    assert not same_model_and_effort("cc/claude-opus-5-7-low", "cc/claude-opus-5-7-max")
    assert same_model_and_effort("claude-opus-5-7-high", "claude-opus-5-7-high")


def test_unlisted_claude_aliases_on_claude_code_and_openrouter() -> None:
    """``cc/`` gets ``--effort`` on the base id, OpenRouter ``reasoning_effort`` on it."""
    from kiss.core.models.claude_code_model import ClaudeCodeModel
    from kiss.core.models.openai_compatible_model import OpenAICompatibleModel

    for name, base, level in [
        ("cc/claude-opus-5-6-xhigh", "claude-opus-5-6", "xhigh"),
        ("cc/claude-opus-5-7-high", "claude-opus-5-7", "high"),
    ]:
        cc = ClaudeCodeModel(name)
        cc.initialize(_PROMPT)
        args = cc._build_cli_args()
        assert args[args.index("--model") + 1] == base
        assert args[args.index("--effort") + 1] == level
    router = OpenAICompatibleModel(
        "openrouter/anthropic/claude-opus-5.7-low",
        base_url="https://openrouter.ai/api/v1",
        api_key="sk-test",
    )
    router.initialize(_PROMPT)
    kwargs = router._build_chat_kwargs(router.conversation)
    assert kwargs["model"] == "anthropic/claude-opus-5.7"
    assert kwargs["reasoning_effort"] == "low"
    assert kwargs["extra_body"]["cache_control"] == {"type": "ephemeral"}
