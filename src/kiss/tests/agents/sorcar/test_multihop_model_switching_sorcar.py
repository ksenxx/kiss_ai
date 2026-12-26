# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Live multi-hop model switching through the SorcarAgent ``set_model`` tool.

``test_multihop_model_switching.py`` (in ``kiss.tests.core.models``) proves
the *model-level* conversation hand-off chain is lossless across five hops.
This module proves the same property through the **production Sorcar code
path**: the ``set_model`` tool built by :meth:`SorcarAgent._get_tools`, which
is what actually swaps models during a real Sorcar run.  That tool does more
than the raw hand-off — it reconstructs ``model_config`` (endpoint carry-over),
routes through the ``model()`` factory, re-initializes the provider client,
transfers the live conversation, and rebuilds the cached tools schema — so a
bug in any of those steps is invisible to the model-level test.

Two live tests (all three provider API keys required):

* ``TestSorcarSetModelMultiHopLive`` drives the agent's live model directly
  (the exact objects ``KISSAgent._execute_step`` uses) through
  chat (gpt-4o) -> OpenAI Responses delegation (gpt-5.5, reasoning_effort
  preserved) -> Anthropic -> Gemini -> back to gpt-5.5, with a real tool call
  on every hop, switching via the real ``set_model`` tool each time.  The
  final model must recall every secret revealed on every earlier hop.

* ``TestSorcarAgentRunMultiHopLive`` runs the full ``SorcarAgent.run`` loop
  (RelentlessAgent -> per-session KISSAgent executor) on a task that
  instructs the agent to alternate ``Read`` calls with ``set_model`` calls
  across three providers and then report all secrets in ``finish``.

Regression: ``set_model`` used to copy the old model's ``base_url``/
``api_key`` into ``model_config`` unconditionally.  Because the ``model()``
factory bypasses provider routing whenever ``model_config`` contains
``base_url``, switching *from* any OpenAI-compatible model *to* an
Anthropic/Gemini model built an ``OpenAICompatibleModel`` that pointed e.g.
``claude-haiku-4-5`` at ``api.openai.com`` — every subsequent LLM call
failed.  These tests fail loudly if that regresses.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core.models.anthropic_model import AnthropicModel
from kiss.core.models.gemini_model import GeminiModel
from kiss.tests.agents.sorcar._set_model_live import (
    expected_transport_class,
    isolated_config,  # noqa: F401  (autouse fixture)
    isolated_sorcar_db,  # noqa: F401  (autouse fixture)
    live_agent_with_set_model,
    start_memory_game,
    switch,
)
from kiss.tests.conftest import (
    requires_anthropic_api_key,
    requires_gemini_api_key,
    requires_openai_api_key,
)
from kiss.tests.core.models.test_multihop_model_switching import _SECRETS, _run_tool_turn


@requires_openai_api_key
@requires_anthropic_api_key
@requires_gemini_api_key
class TestSorcarSetModelMultiHopLive:
    """Five-hop live chain switched exclusively via SorcarAgent's set_model."""

    @pytest.mark.slow
    def test_five_hop_chain_via_set_model_tool(self) -> None:
        """gpt-4o -> gpt-5.5 (Responses) -> Claude -> Gemini -> gpt-5.5,
        each hop making a live tool call; the final model recalls all
        secrets, proving the production hand-off is lossless."""
        agent, set_model = start_memory_game()

        switch(agent, set_model, "gpt-5.5")
        assert isinstance(agent.model, expected_transport_class("gpt-5.5"))
        assert agent.model.base_url.startswith("https://api.openai.com")
        assert (agent.model.model_config or {}).get("reasoning_effort") == "high"
        _run_tool_turn(
            agent.model,
            "Call the reveal_secret tool with index 2, then state the "
            "secret word you received.",
            2,
        )

        switch(agent, set_model, "claude-haiku-4-5")
        assert isinstance(agent.model, AnthropicModel), (
            f"set_model built {type(agent.model).__name__} for a Claude "
            "model — the old base_url leaked into the factory config"
        )
        _run_tool_turn(
            agent.model,
            "Call the reveal_secret tool with index 3, then state the "
            "secret word you received.",
            3,
        )

        switch(agent, set_model, "gemini-2.5-flash")
        assert isinstance(agent.model, GeminiModel)
        _run_tool_turn(
            agent.model,
            "Call the reveal_secret tool with index 4, then state the "
            "secret word you received.",
            4,
        )

        switch(agent, set_model, "gpt-5.5")
        assert isinstance(agent.model, expected_transport_class("gpt-5.5"))
        _run_tool_turn(
            agent.model,
            "Call the reveal_secret tool with index 1 one more time to "
            "double-check it, then state the secret word you received.",
            1,
        )

        agent.model.add_message_to_conversation(
            "user",
            "List ALL the secret words that were revealed by the "
            "reveal_secret tool at any point in this conversation, in "
            "order of their index. Reply with the words only.",
        )
        content, _resp = agent.model.generate()
        for secret in _SECRETS.values():
            assert secret in content, (
                f"final model failed to recall {secret!r}; got: {content!r}"
            )

        serialized = json.dumps(agent.model.conversation, default=str)
        for secret in _SECRETS.values():
            assert secret in serialized


@requires_openai_api_key
@requires_anthropic_api_key
@requires_gemini_api_key
class TestSorcarAgentRunMultiHopLive:
    """Full SorcarAgent.run loop switching providers mid-task via set_model."""

    @pytest.mark.slow
    def test_agent_run_switches_models_and_recalls_secrets(
        self, tmp_path: Path
    ) -> None:
        """The agent reads a secret file, switches provider, reads the next,
        and must report all three secrets after two live hand-offs."""
        secrets = {
            1: "QUARTZ-PELICAN",
            2: "VELVET-COMPASS",
            3: "IGUANA-FURNACE",
        }
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        for i, word in secrets.items():
            (work_dir / f"secret{i}.txt").write_text(f"The secret word is {word}\n")

        # Step 6 asks for a response of its own.  Told only to keep the
        # order, the last model at times put the read of the third file
        # and ``finish`` in one response: it wrote the summary before it
        # had the file's text and made the third word up (1 of 5 full
        # runs, 1 of 16 repeats), though the read ran and both hand-offs
        # had worked.
        prompt = (
            "Perform these steps EXACTLY in order. Do not skip, reorder, or "
            "add steps.\n"
            f"1. Use the Read tool to read {work_dir}/secret1.txt.\n"
            "2. Call set_model with model_name 'claude-haiku-4-5'.\n"
            f"3. Use the Read tool to read {work_dir}/secret2.txt.\n"
            "4. Call set_model with model_name 'gemini-2.5-flash'.\n"
            f"5. Use the Read tool to read {work_dir}/secret3.txt.\n"
            "6. Once you have received the text of secret3.txt, and in a "
            "response of its own, call finish with success=True and a "
            "summary that lists all three secret words exactly as written "
            "in the files.\n"
        )
        agent = SorcarAgent("multihop-run-live")
        result = agent.run(
            model_name="gpt-4o",
            prompt_template=prompt,
            work_dir=str(work_dir),
            max_steps=20,
            max_budget=5.0,
            max_sub_sessions=1,
            web_tools=False,
            verbose=False,
        )

        parsed = yaml.safe_load(result)
        assert parsed.get("success") is True, result
        for word in secrets.values():
            assert word in result, (
                f"secret {word!r} missing from agent result: {result!r}"
            )
        assert agent.model_name == "gemini-2.5-flash"


@requires_openai_api_key
class TestSetModelReasoningEffortSanitizationLive:
    """set_model must not leak a stale auto-defaulted reasoning_effort.

    The ``model()`` factory auto-defaults ``reasoning_effort`` into
    ``model_config`` for models whose MODEL_INFO entry declares a
    ``thinking`` level (the gpt-5.5 family).  ``set_model`` hands the old
    config over verbatim, so without sanitization a switch to a
    non-reasoning model (e.g. gpt-4o) carried ``reasoning_effort="high"``
    and every subsequent no-tools ``generate()`` failed with
    ``400 Unrecognized request argument supplied: reasoning_effort``.
    """

    def test_default_effort_dropped_on_switch_to_non_reasoning_model(self) -> None:
        """gpt-5.5 -> gpt-4o: the auto-defaulted effort must be dropped and a
        live no-tools generate() (the path that used to 400) must succeed."""
        agent, set_model = live_agent_with_set_model("gpt-5.5")
        assert (agent.model.model_config or {}).get("reasoning_effort") == "high"

        switch(agent, set_model, "gpt-4o")
        assert "reasoning_effort" not in (agent.model.model_config or {}), (
            "factory-defaulted reasoning_effort leaked into gpt-4o's config"
        )

        agent.model.add_message_to_conversation(
            "user", "Reply with exactly: OK"
        )
        content, _resp = agent.model.generate()
        assert content

    def test_default_effort_redefaults_on_reasoning_to_reasoning_switch(
        self,
    ) -> None:
        """gpt-5.5-xhigh -> gpt-5.5: the xhigh default belongs to the alias
        and must not override the target's own default of high."""
        agent, set_model = live_agent_with_set_model("gpt-5.5-xhigh")
        assert (agent.model.model_config or {}).get("reasoning_effort") == "xhigh"

        switch(agent, set_model, "gpt-5.5")
        assert (agent.model.model_config or {}).get("reasoning_effort") == "high"

    def test_user_explicit_effort_is_preserved_across_switch(self) -> None:
        """A user-chosen non-default effort (low on gpt-5.5, whose default is
        high) must survive a switch to another reasoning model."""
        agent, set_model = live_agent_with_set_model(
            "gpt-5.5", model_config={"reasoning_effort": "low"}
        )
        switch(agent, set_model, "gpt-5.5-2026-04-23")
        assert isinstance(agent.model, expected_transport_class("gpt-5.5-2026-04-23"))
        assert (agent.model.model_config or {}).get("reasoning_effort") == "low"


@requires_openai_api_key
@requires_anthropic_api_key
class TestSetModelResponsesFlagToClaudeLive:
    """A user-forced use_responses_api flag must not break a Claude switch.

    ``use_responses_api`` is an OpenAI-transport knob (it forces/disables
    the /v1/responses delegation).  set_model carries it over verbatim, and
    ``AnthropicModel`` copies ``model_config`` into the API kwargs — without
    sanitization the first Claude call crashed with ``TypeError:
    Messages.stream() got an unexpected keyword argument
    'use_responses_api'``.
    """

    def test_switch_to_claude_with_forced_responses_flag(self) -> None:
        """gpt-5.5 (use_responses_api=True) -> claude-haiku-4-5: a live
        no-tools generate() must succeed."""
        agent, set_model = live_agent_with_set_model(
            "gpt-5.5", model_config={"use_responses_api": True}
        )
        switch(agent, set_model, "claude-haiku-4-5")
        assert isinstance(agent.model, AnthropicModel)
        agent.model.add_message_to_conversation(
            "user", "Reply with exactly: OK"
        )
        content, _resp = agent.model.generate()
        assert content
