# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Cross-vendor regression audit for reasoning-effort alias generation.

Companion tests to the vendor-specific suites
(:mod:`kiss.tests.scripts.test_update_models_thinking_levels` for the
OpenAI ladder, :mod:`kiss.tests.scripts.test_update_models_moonshot_thinking`
for Kimi K3).  Those suites cover the *positive* path for two of the
five distinct scale shapes that ``update_models.py`` supports today —
OpenAI 4-level (``low``/``medium``/``high``/``xhigh``), Moonshot 3-level
(``low``/``high``/``max``), Grok effort 3-level
(``low``/``medium``/``high``), Grok-3-mini 2-level (``low``/``high``),
and GLM-5.2 2-level (``high``/``max``).  This file locks in the
boundary — every model family that *does not* have an effort ladder
today must stay behind :func:`kiss.scripts.update_models.detect_thinking_level`'s
gate, with zero network activity, and every family the gate lets
through must dispatch to a scale (via
:func:`kiss.scripts.update_models._thinking_scale_for`) whose top rung
matches vendor documentation — plus the descending-probe fallback
behavior of the newer families (Grok effort, GLM-5.2) and of OpenAI's
own models.

The four gaps identified during the November 2026 audit
(``reports/reasoning_effort_alias_audit.html``) — A: xAI Grok effort
family, B: z-ai GLM-5.2, C: Together-route ``openai/gpt-oss-*``, D:
OpenRouter-route gpt-oss alias materialization — were all closed by
commit ``854402ab``.  The tests in :class:`TestAuditGapTripwires`
started life as strict expected-failure tripwires; when the fix landed
each unexpectedly passed and was promoted to a plain positive
assertion, retained here as regressions.  Gap C has no test any more:
the Together route was removed from the product.

The negative gate assertions monkey-patch
``kiss.core.models.model_info.model`` to a sentinel that records every
invocation.  If the gate leaks (i.e. ``detect_thinking_level`` sends a
gated-out model to the probe loop), the sentinel captures the call and
the test fails with a diagnostic listing the model name and captured
attempt — no real HTTP is issued in any of these tests.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from kiss.tests.core.models.openai_sse_harness import (
    Reply,
    Request,
    ScriptedOpenAIServer,
    delta_chunk,
    responses_event,
)
from kiss.tests.core.models.test_update_models_thinking_audit import ALL_LEVELS, MOONSHOT_LEVELS
from kiss.tests.core.test_update_models_thinking_audit import (
    _v2_response,
    _wire_effort,
)

# Levels expected on the five vendor scale shapes supported by
# ``update_models.py`` (OpenAI, Moonshot, Grok effort, Grok-3-mini,
# GLM-5.2).  Kept in sync with the module constants so a refactor that
# renames or reorders them is caught here immediately.
OPENAI_LEVELS = ("low", "medium", "high", "xhigh")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _EffortEndpoint:
    """Responder of a local vendor endpoint that accepts only some effort levels.

    A request whose effort (``reasoning_effort`` on Chat Completions,
    ``reasoning.effort`` on ``/v1/responses``) is outside :attr:`accepted`
    gets the vendors' HTTP 400; every other request gets a streamed "hello"
    answer in the transport's shape (the probe always streams).
    """

    def __init__(self, accepted: tuple[str, ...]) -> None:
        self.accepted = accepted

    def __call__(self, request: Request) -> Reply:
        """Answer *request* with a completion, or a 400 for a refused effort."""
        effort = _wire_effort(request)
        if effort and effort not in self.accepted:
            error = {
                "message": f"Invalid value for reasoning_effort: {effort}",
                "type": "invalid_request_error",
                "param": "reasoning_effort",
            }
            return Reply(status=400, json_body={"error": error})
        model_id = request.body.get("model", "")
        if request.path.endswith("/responses"):
            done = {"response": _v2_response(model_id)}
            return Reply(sse_chunks=[responses_event("response.completed", done)])
        text = delta_chunk("chatcmpl-wire", model_id, {"content": "hello"}, "stop")
        return Reply(sse_chunks=[text, b"data: [DONE]\n\n"])


@contextmanager
def _effort_wire(
    monkeypatch: pytest.MonkeyPatch, accepted: tuple[str, ...] = ()
) -> Iterator[ScriptedOpenAIServer]:
    """Serve every HTTP route a probe can take from one local endpoint.

    The ``openrouter`` and ``openai`` vendors and the Gemini SDK are pointed
    at a :class:`ScriptedOpenAIServer` answering through
    :class:`_EffortEndpoint`, with dummy keys: the real factory, adapters,
    SDKs and sockets carry each probe, and ``server.requests`` is what left.
    Loopback is exempted from every ambient proxy, which would otherwise
    swallow the probes and leave ``server.requests`` empty.
    """
    from kiss.core import config as config_module
    from kiss.core.models import model_info
    from kiss.tests.scripts.test_update_models_decisions import _loopback_bypass

    for name, value in _loopback_bypass().items():
        monkeypatch.setenv(name, value)

    with ScriptedOpenAIServer(_EffortEndpoint(accepted)) as server:
        providers = tuple(
            dataclasses.replace(p, base_url=server.base_url)
            for p in model_info.OPENAI_COMPATIBLE_PROVIDERS
        )
        monkeypatch.setattr(model_info, "OPENAI_COMPATIBLE_PROVIDERS", providers)
        for key in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.setattr(config_module.DEFAULT_CONFIG, key, "test-key", raising=False)
        monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", server.base_url.removesuffix("/v1"))
        yield server


# ---------------------------------------------------------------------------
# Scale dispatch — the source of truth for which vendor-specific ladder is
# used when materializing aliases.  Every catalog key spelling of every
# gated-in family must map to the right ladder.
# ---------------------------------------------------------------------------


class TestThinkingScaleDispatch:
    """``_thinking_scale_for`` must return the correct ladder per family."""

    def test_openai_family_uses_openai_ladder(self) -> None:
        """Every OpenAI catalog key (direct + OpenRouter) uses OPENAI_LEVELS plus ``max``."""
        import kiss.scripts.update_models as mod

        for name in (
            "gpt-5.5",
            "gpt-5.6-sol",
            "gpt-5.6-luna",
            "gpt-5.6-terra",
            "o3-mini",
            "o4-mini",
            "openrouter/openai/gpt-5.5",
            "openrouter/openai/gpt-5.6-sol",
            "openrouter/~openai/gpt-sol-latest",
            "openrouter/openai/gpt-oss-120b",
            "openrouter/openai/gpt-oss-20b",
            "openrouter/openai/gpt-oss-safeguard-20b",
        ):
            assert mod._thinking_scale_for(name) == (*OPENAI_LEVELS, "max"), name

    def test_moonshot_family_uses_moonshot_ladder(self) -> None:
        """Every Moonshot spelling (K2, K3, OpenRouter, ~mirror).

        The scale is chosen from the prefix alone (K3-only probing is
        enforced separately in ``detect_thinking_level``); the K2
        entry here documents that the scale dispatch is family-wide
        even though probing is K3-only.
        """
        import kiss.scripts.update_models as mod

        for name in (
            "openrouter/moonshotai/kimi-k3",
            "openrouter/moonshotai/kimi-k2-thinking",
            "openrouter/~moonshotai/kimi-k3",
        ):
            assert mod._thinking_scale_for(name) == MOONSHOT_LEVELS, name

    def test_ungated_families_fall_back_to_openai_ladder(self) -> None:
        """Non-Moonshot / non-Grok-effort / non-GLM-5.2 / non-Claude keys use the OpenAI ladder.

        The scale is only *consulted* when the probe gate admits the
        model.  For ungated families this scale is inert — but pinning
        the fallback here guards against a stray refactor that swaps
        the default to Moonshot's shorter ladder and silently emits
        wrong ``-max`` aliases everywhere.

        NB: ``bare`` ``glm-5.2`` (no ``openrouter/z-ai/``
        prefix) intentionally falls back to the OpenAI ladder because
        :func:`_is_glm_5_2_family` requires the vendor route prefix — a
        rogue custom entry named ``glm-5.2`` under a different provider
        would not automatically inherit z-ai's 2-level ladder.
        """
        import kiss.scripts.update_models as mod

        for name in (
            "glm-4.6",
            "glm-5.2",
            "openrouter/qwen/qwen3-235b-a22b-thinking-2507",
            "Qwen/Qwen3-Next-80B-A3B-Thinking",
            "deepseek-ai/DeepSeek-R1",
            "openrouter/deepseek/deepseek-r1",
            "openrouter/x-ai/grok-4-fast",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
        ):
            assert mod._thinking_scale_for(name) == OPENAI_LEVELS, name

    def test_grok_effort_family_uses_grok_ladder(self) -> None:
        """xAI Grok effort family uses the 3-level ``('low','medium','high')`` ladder."""
        import kiss.scripts.update_models as mod

        for name in ("openrouter/x-ai/grok-4.5", "openrouter/x-ai/grok-4.3"):
            assert mod._thinking_scale_for(name) == ("low", "medium", "high"), name

    def test_grok_3_mini_uses_two_level_ladder(self) -> None:
        """xAI ``grok-3-mini`` / ``-beta`` use the 2-level ``('low','high')`` ladder.

        ``medium`` is rejected by xAI for the mini family; emitting a
        ``-medium`` alias for a ``grok-3-mini`` would fabricate an API-
        rejected level. This test locks in the correct 2-level ladder.
        """
        import kiss.scripts.update_models as mod

        for name in (
            "openrouter/x-ai/grok-3-mini",
            "openrouter/x-ai/grok-3-mini-beta",
        ):
            assert mod._thinking_scale_for(name) == ("low", "high"), name

    def test_glm_5_2_family_uses_two_level_ladder(self) -> None:
        """z-ai ``GLM-5.2`` uses the 2-level ``('high','max')`` ladder."""
        import kiss.scripts.update_models as mod

        assert mod._thinking_scale_for("openrouter/z-ai/glm-5.2") == ("high", "max")

    def test_all_levels_covers_every_scale(self) -> None:
        """``_ALL_THINKING_LEVELS`` must be the union of every vendor scale."""
        import kiss.scripts.update_models as mod

        assert set(mod._ALL_THINKING_LEVELS) >= set(mod._THINKING_LEVELS)
        assert set(mod._ALL_THINKING_LEVELS) >= set(mod._MOONSHOT_THINKING_LEVELS)
        assert set(ALL_LEVELS) == set(mod._ALL_THINKING_LEVELS)


# ---------------------------------------------------------------------------
# Gate safety — negative assertions.  Each family below is documented in
# ``reports/reasoning_effort_alias_audit.html`` §3 as *correctly excluded*
# from ``detect_thinking_level``'s probe.  These tests are the tripwire
# that catches an over-broad gate expansion — e.g. someone adding
# "moonshotai/" wholesale without keeping the K3-only guard, or adding
# "z-ai/" without a per-model narrower gate.
# ---------------------------------------------------------------------------


class TestDetectThinkingLevelGateHolds:
    """``detect_thinking_level`` returns ``None`` with zero HTTP for these."""

    @pytest.mark.parametrize(
        "name",
        [
            # OpenRouter-routed Claude and the Claude Code CLI.  Direct ``claude-*``
            # keys are probed: ``AnthropicModel`` maps the effort to ``output_config``.
            "openrouter/anthropic/claude-opus-4",
            "openrouter/~anthropic/claude-latest",
            "cc/opus",
            "cc/sonnet",
            "cc/haiku",
            # OpenRouter answers 200 at every level for OpenAI models: the listing
            # has the ladder.
            "openrouter/openai/gpt-6.3-astra",
            "openrouter/openai/gpt-oss-120b",
            "openrouter/~openai/gpt-sol-latest",
            # OpenRouter Google routes.  Direct ``gemini-*`` keys, ``-pro`` included,
            # are probed (``test_thinking_probe_runs_for_gemini_pro_models``).
            "openrouter/google/gemini-3.6-pro",
            "openrouter/google/gemini-3.6-flash",
            "openrouter/~google/gemini-latest",
            # Codex CLI routes set the effort through ``model_reasoning_effort``,
            # not per call.
            "codex/gpt-5.5",
            "codex/gpt-5.6-sol",
            "codex/default",
            "codex/codex-auto-review",
            # Kimi K2.x uses ``thinking.type`` and v1 has no thinking.  The OpenRouter
            # spellings share K3's prefix but stay behind ``_is_kimi_k3_family``: a
            # gateway that drops ``reasoning_effort`` would fake a level.
            "kimi-k2-0905-preview",
            "kimi-k2-thinking",
            "kimi-k2.5",
            "kimi-k2.6",
            "kimi-k2.7-code",
            "moonshot-v1-8k",
            "moonshot-v1-32k",
            "moonshot-v1-128k",
            "moonshotai/Kimi-K2-Instruct",
            "moonshotai/Kimi-K2-Instruct-0905",
            "moonshotai/Kimi-K2-Thinking",
            "moonshotai/Kimi-K2.5",
            "moonshotai/Kimi-K2.6",
            "moonshotai/Kimi-K2.7-Code",
            "openrouter/moonshotai/kimi-k2-thinking",
            "openrouter/moonshotai/kimi-k2-instruct-0905",
            # DeepSeek R1 thinks inside ``<think>`` blocks: no effort selector.
            "deepseek-ai/DeepSeek-R1",
            "deepseek-ai/DeepSeek-R1-0528",
            "deepseek-ai/DeepSeek-R1-0528-tput",
            "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
            "deepseek-ai/DeepSeek-V3-0324",
            "deepseek-ai/DeepSeek-V3.1",
            "deepseek-ai/DeepSeek-V4-Pro",
            "openrouter/deepseek/deepseek-r1",
            "openrouter/deepseek/deepseek-v3.1",
            # Qwen takes ``enable_thinking`` + ``thinking_budget``, never an effort
            # enum; the entries free of ``-pro``/``-max`` markers stay out too.
            "Qwen/Qwen3-235B-A22B-Thinking-2507",
            "Qwen/Qwen3-Next-80B-A3B-Thinking",
            "Qwen/Qwen3.5-397B-A17B",
            "Qwen/Qwen3.5-9B",
            "Qwen/Qwen3.6-Plus",
            "Qwen/Qwen3.7-Max",
            "Qwen/Qwen3.7-Plus",
            "Qwen/Qwen3-235B-A22B-Instruct-2507-tput",
            "openrouter/qwen/qwen3-235b-a22b-thinking-2507",
            "openrouter/qwen/qwen3-next-80b-a3b-thinking",
            "openrouter/qwen/qwen3.7-max",
            "openrouter/qwen/qwen3.7-plus",
            "openrouter/qwen/qwen3-max-thinking",
            "openrouter/qwen/qwen3-vl-8b-thinking",
            # Boolean-only Grok models.  Only the effort family (grok-4.5, grok-4.3,
            # grok-3-mini) is probed; never add it here.
            "openrouter/x-ai/grok-4",
            "openrouter/x-ai/grok-4-fast",
            "openrouter/x-ai/grok-4-fast-reasoning",
            "openrouter/x-ai/grok-4.20",
            "openrouter/x-ai/grok-4.20-multi-agent",
            "openrouter/x-ai/grok-4.20-beta",
            "openrouter/x-ai/grok-4.1-fast",
            "openrouter/x-ai/grok-3",
            "openrouter/x-ai/grok-3-beta",
            "openrouter/x-ai/grok-code-fast-1",
            "openrouter/x-ai/grok-build-0.1",
            "openrouter/x-ai/grok-2",
            "openrouter/x-ai/grok-2-mini",
            "openrouter/x-ai/grok-2-vision-1212",
            "openrouter/x-ai/grok-beta",
            "openrouter/x-ai/grok-vision-beta",
            "openrouter/~x-ai/grok-latest",
            # Every GLM other than 5.2: thinking.type boolean only, no ladder.
            "glm-4-32b-0414-128k",
            "glm-4.5",
            "glm-4.5-air",
            "glm-4.5-airx",
            "glm-4.5-flash",
            "glm-4.5-x",
            "glm-4.6",
            "glm-4.7",
            "zai-org/GLM-4.5-Air-FP8",
            "zai-org/GLM-4.6",
            "zai-org/GLM-4.7",
            "zai-org/GLM-5",
            "zai-org/GLM-5.1",
            "openrouter/z-ai/glm-4.5",
            "openrouter/z-ai/glm-4.5-air",
            "openrouter/z-ai/glm-4.5v",
            "openrouter/z-ai/glm-4.6",
            "openrouter/z-ai/glm-4.6v",
            "openrouter/z-ai/glm-4.7",
            "openrouter/z-ai/glm-4.7-flash",
            "openrouter/z-ai/glm-5",
            "openrouter/z-ai/glm-5-turbo",
            "openrouter/z-ai/glm-5.1",
            "openrouter/z-ai/glm-5v-turbo",
            # Llama/Mistral/Meta/Nvidia families — no effort surface.
            "meta-llama/Llama-3-70b-chat-hf",
            "meta-llama/Llama-3.1-405B-Instruct",
            "meta-llama/Llama-3.3-70B-Instruct-Turbo",
            "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
            "meta-llama/Llama-4-Scout-17B-16E-Instruct",
            "mistralai/Ministral-3-14B-Instruct-2512",
            "mistralai/Mistral-Small-24B-Instruct-2501",
            "mistralai/Mixtral-8x7B-Instruct-v0.1",
            "nvidia/Llama-3.1-Nemotron-70B-Instruct-HF",
            "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
            "nvidia/nemotron-3-ultra-550b-a55b",
            "google/gemma-2-27b-it",
            "google/gemma-4-31B-it",
            "openrouter/perplexity/sonar",
            "openrouter/perplexity/sonar-deep-research",
            "openrouter/cohere/command-r-plus",
            "openrouter/amazon/nova-pro",
            "openrouter/bytedance-seed/seed-1-6",
            "openrouter/microsoft/phi-4",
            "openrouter/meta/llama-4",
            "openrouter/inception/mercury",
            # Name filters: OpenAI's -pro models, chat-latest and -image, documented
            # to reject ``reasoning_effort``.
            "gpt-5.5-chat-latest",
            "gpt-image-2",
            "openrouter/openai/gpt-image-2",
            "gemini-3-pro-image",
            "gpt-5.5-pro",
            "openrouter/openai/o3-pro",
        ],
    )
    def test_gated_out_models_are_never_probed(
        self, monkeypatch: pytest.MonkeyPatch, name: str
    ) -> None:
        """No probe request leaves for a route without a per-call effort ladder.

        The endpoint accepts every level, so a leaked probe would also return
        one.  The names no vendor routes any more (direct Moonshot, z-ai and
        Together spellings) and the CLI routes (``cc/``, ``codex/``) cannot
        send HTTP at all: for them the check is that the answer is ``None``.
        """
        import kiss.scripts.update_models as mod

        with _effort_wire(monkeypatch, ALL_LEVELS) as server:
            assert mod.detect_thinking_level(name) is None, name
            assert server.requests == [], f"Gate leaked for {name}"


# ---------------------------------------------------------------------------
# Probe fallback over the wire.  The local endpoint refuses the levels
# outside ``accepted`` with HTTP 400, as the vendors do; the requests it
# received pin the descending order, the stop on the first success and
# each family's scale.  The Grok rows are gap A of the audit, the GLM-5.2
# rows gap B (gaps C and D: the Together route is gone, and the
# OpenRouter ``gpt-oss`` aliases are read off the listing).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "model_config", "accepted", "level", "attempts"),
    [
        # Grok effort family (3-level: low, medium, high).
        ("openrouter/x-ai/grok-4.5", None, ("high",), "high", ["high"]),
        ("openrouter/x-ai/grok-4.3", None, ("high",), "high", ["high"]),
        ("openrouter/x-ai/grok-4.5", None, ("medium",), "medium", ["high", "medium"]),
        ("openrouter/x-ai/grok-4.5", None, (), None, ["high", "medium", "low"]),
        # grok-3-mini (2-level: low, high): xAI rejects ``medium``.
        ("openrouter/x-ai/grok-3-mini", None, ("high",), "high", ["high"]),
        ("openrouter/x-ai/grok-3-mini-beta", None, (), None, ["high", "low"]),
        # GLM-5.2 (2-level: high, max).
        ("openrouter/z-ai/glm-5.2", None, ("max",), "max", ["max"]),
        ("openrouter/z-ai/glm-5.2", None, ("high",), "high", ["max", "high"]),
        ("openrouter/z-ai/glm-5.2", None, (), None, ["max", "high"]),
        # OpenAI asks for ``max`` over /v1/responses only.  The route is pinned in
        # the config, so a catalog without the model's Responses flag
        # (``KISS_MODEL_INFO_PATH``, a user overlay) cannot drop ``max``.
        (
            "gpt-6.3-astra",
            {"use_responses_api": True},
            ("low",),
            "low",
            ["max", "xhigh", "high", "medium", "low"],
        ),
        # No Responses flag in the catalog: Chat Completions, which has no ``max``.
        ("gpt-7-unlisted", None, ("low", "medium", "high", "max"), "high", ["xhigh", "high"]),
    ],
)
def test_probe_walks_the_vendor_scale_down(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    model_config: dict[str, Any] | None,
    accepted: tuple[str, ...],
    level: str | None,
    attempts: list[str],
) -> None:
    """Each request carries the base model and the next lower level of its scale."""
    import kiss.scripts.update_models as mod

    with _effort_wire(monkeypatch, accepted) as server:
        assert mod.detect_thinking_level(name, model_config) == level
        sent = server.requests
    assert [_wire_effort(request) for request in sent] == attempts
    assert {request.body["model"] for request in sent} == {name.removeprefix("openrouter/")}
