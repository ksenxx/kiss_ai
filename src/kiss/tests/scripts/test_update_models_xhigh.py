# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for thinking-level (reasoning_effort) detection in update_models.py.

These verify that the data-driven ``thinking`` field on ``ModelInfo`` is
populated end-to-end by update_models.py:

1. ``_build_entry`` emits a ``thinking`` key in the JSON entry when the
   level is set, and omits it otherwise.
2. ``detect_thinking_level`` short-circuits to ``None`` for backends that
   don't accept ``reasoning_effort`` (codex/*, cc/*) and for
   variants known to reject it (OpenAI's ``-pro``, ``-chat-latest``,
   ``-image``) and for unrelated prefixes (OpenRouter non-OpenAI),
   so we never waste an API call on them.
3. ``get_current_model_info`` surfaces the ``thinking`` level for every
   model in ``MODEL_INFO`` and matches each model's ``thinking`` field.
"""

from kiss.core.config import DEFAULT_CONFIG
from kiss.core.models.model_info import MODEL_INFO
from kiss.scripts.update_models import (
    _build_entry,
    _write_entry_with_thinking_split,
    get_current_model_info,
)
from kiss.scripts.update_models import detect_thinking_level as _probe
from kiss.tests.core.models.gemini_sse_harness import chunk, serve, text_part


def test_build_entry_emits_thinking_xhigh():
    """A new gpt-5.5-style entry with thinking='xhigh' must include it."""
    entry = _build_entry(
        ctx=1050000,
        inp=5.00,
        out=30.00,
        thinking="xhigh",
        comment="NEW",
    )
    assert entry["thinking"] == "xhigh"
    assert entry["context_length"] == 1050000
    assert entry["input_price_per_1M"] == 5.00
    assert entry["output_price_per_1M"] == 30.00
    assert entry["comment"] == "NEW"


def test_build_entry_omits_thinking_when_none():
    """Without a thinking level the entry must not carry the ``thinking`` key."""
    entry = _build_entry(ctx=200000, inp=1.00, out=2.00)
    assert "thinking" not in entry
    assert entry == {
        "context_length": 200000,
        "input_price_per_1M": 1.00,
        "output_price_per_1M": 2.00,
        "fc": True,
        "emb": False,
        "gen": True,
    }


def test_build_entry_combines_thinking_with_other_flags():
    """thinking='xhigh' must compose with fc=False without dropping flags."""
    entry = _build_entry(
        ctx=128000,
        inp=1.00,
        out=2.00,
        fc=False,
        thinking="xhigh",
    )
    assert entry["fc"] is False
    assert entry["thinking"] == "xhigh"


def test_thinking_probe_skipped_for_codex_models():
    """codex/* models route through the Codex CLI, not Chat Completions."""
    assert _probe("codex/gpt-5.5") is None


def test_thinking_probe_runs_for_claude_models(monkeypatch):
    """Direct ``claude-*`` models are probed: the adapter maps
    ``reasoning_effort`` to Anthropic ``output_config.effort``."""
    seen: list[str] = []

    class _Stub:
        def __init__(self, name, model_config=None, **kw):
            assert model_config is not None
            seen.append(model_config["reasoning_effort"])

        def initialize(self, *a, **kw):
            pass

        def generate(self):
            return "hi", None

    monkeypatch.setattr("kiss.core.models.model_info.model", _Stub)
    assert _probe("claude-opus-5-5") == "max"
    assert seen == ["max"]


def test_gemini_probe_creates_thinking_level_aliases(monkeypatch):
    """A direct ``gemini-*`` model is probed on the low … xhigh scale through a local
    Gemini endpoint.  A model that refuses ``XHIGH`` (``gemini-4-argon``) gets the
    ``-low``/``-medium``/``-high`` aliases; one that accepts it (``gemini-4-neon``)
    gets ``-xhigh`` too, its base staying at ``high``.  The level goes out as the
    native ``thinking_level`` even for a model the catalog lists without an
    ``-xhigh`` alias, which ``reasoning_effort`` would have lowered to ``HIGH``."""
    monkeypatch.setattr(DEFAULT_CONFIG, "GEMINI_API_KEY", "test-key")
    for base_url, script in serve():
        monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", base_url)
        script.play([chunk([text_part("Hello.")], finish_reason="STOP")])
        script.refuse_levels = {"xhigh"}
        assert _probe("gemini-4-argon") == "high"
        script.refuse_levels = set()
        assert _probe("gemini-4-neon") == "xhigh"
        asked = [sent["generationConfig"]["thinkingConfig"] for sent in script.requests]
        assert [config["thinking_level"] for config in asked] == ["xhigh", "HIGH", "xhigh"]

    for name, level, expected in (
        ("gemini-4-argon", "high", ("low", "medium", "high")),
        ("gemini-4-neon", "xhigh", ("low", "medium", "high", "xhigh")),
    ):
        data: dict[str, dict] = {}
        entry = _build_entry(ctx=1048576, inp=2.0, out=12.0, thinking=level)
        _write_entry_with_thinking_split(data, name, entry)
        assert sorted(data) == sorted([name, *(f"{name}-{lvl}" for lvl in expected)])
        assert data[name] == {**entry, "thinking": "high"}
        for alias_level in expected:
            alias = data[f"{name}-{alias_level}"]
            assert alias == {**entry, "thinking": alias_level, "alias_of": name}


def test_thinking_probe_runs_for_gemini_pro_models(monkeypatch):
    """Audit SC1: ``-pro`` names a model that rejects reasoning effort at OpenAI alone.

    Gemini 3.1 Pro takes the thinking levels low, medium and high, yet no ``-pro`` name of
    any vendor was probed, so the catalog never got its level or its aliases.  The probe
    is answered by a local Gemini endpoint, which refuses ``xhigh`` as Google does for
    this model; the second request asks for ``high``.
    """
    monkeypatch.setattr(DEFAULT_CONFIG, "GEMINI_API_KEY", "test-key")
    for base_url, script in serve():
        monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", base_url)
        script.play([chunk([text_part("Hello.")], finish_reason="STOP")])
        script.refuse_levels = {"xhigh"}
        assert _probe("gemini-3.1-pro-preview") == "high"
        asked = [sent["generationConfig"]["thinkingConfig"] for sent in script.requests]
        assert [config["thinking_level"] for config in asked] == ["xhigh", "HIGH"]
        assert "/models/gemini-3.1-pro-preview:" in script.paths[-1]


def test_thinking_probe_skipped_for_pro_variants():
    """-pro variants reject reasoning_effort outright on OpenAI, whoever routes to them."""
    for name in ("gpt-5.5-pro", "o3-pro-2025-06-10", "openrouter/openai/gpt-5-pro"):
        assert _probe(name) is None, name


def test_thinking_probe_skipped_for_chat_latest_variants():
    """-chat-latest variants don't accept reasoning_effort."""
    assert _probe("gpt-5-chat-latest") is None


def test_thinking_probe_skipped_for_image_variants():
    """Image variants don't accept reasoning_effort."""
    assert _probe("gpt-image-1") is None


def test_thinking_probe_skipped_for_non_openai_openrouter_models():
    """Non-OpenAI OpenRouter models are not OpenAI Chat Completions."""
    assert _probe("openrouter/meta-llama/llama-3.3-70b-instruct") is None
    assert _probe("openrouter/anthropic/claude-sonnet-4.5") is None
    assert _probe("openrouter/google/gemini-2.5-pro") is None


def test_thinking_probe_skipped_for_embedding_models():
    """text-embedding-* models are not generation models and reject the param."""
    assert _probe("text-embedding-3-large") is None


def test_get_current_model_info_exposes_thinking_field():
    """Every model in MODEL_INFO must surface its thinking level verbatim."""
    snapshot = get_current_model_info()
    for name, info in MODEL_INFO.items():
        assert "thinking" in snapshot[name]
        assert snapshot[name]["thinking"] == info.thinking


def test_get_current_model_info_marks_gpt_5_5_thinking_xhigh():
    """The split xhigh sibling carries the uncapped reasoning level.

    After the split-on-xhigh refactor in :mod:`update_models`, base
    entries that previously stored ``thinking="xhigh"`` are demoted to
    ``"high"`` and a synthetic ``<name>-xhigh`` sibling holds the
    uncapped level.  The canonical assertion therefore moves to the
    ``gpt-5.5-xhigh`` alias.
    """
    snapshot = get_current_model_info()
    assert snapshot["gpt-5.5"]["thinking"] == "high"
    assert snapshot["gpt-5.5-xhigh"]["thinking"] == "xhigh"


def test_get_current_model_info_gpt_4o_thinking_is_none():
    """Pre-5.5 models must remain unflagged so we don't break them."""
    snapshot = get_current_model_info()
    assert snapshot["gpt-4o"]["thinking"] is None
