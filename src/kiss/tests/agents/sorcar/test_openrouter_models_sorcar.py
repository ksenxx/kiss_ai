# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Live OpenRouter model support through the SorcarAgent ``set_model`` tool.

OpenRouter exposes hundreds of models behind KISS's ``openrouter/<provider>/
<id>`` routing prefix (OpenAI-compatible transport, ``https://openrouter.ai/
api/v1``).  These tests verify — with real OpenRouter API calls, driven
through the **production SorcarAgent hand-off path** rather than raw model
objects — that:

* the ``model()`` factory routes ``openrouter/...`` names (including
  non-catalog ``:free`` variants) to :class:`OpenAICompatibleModel` with the
  OpenRouter endpoint and key;
* live tool calling works end to end on an OpenRouter model (tool call →
  ``role="tool"`` result → final answer);
* the SorcarAgent ``set_model`` tool can switch INTO an OpenRouter model
  mid-conversation and back OUT to a native OpenAI model without losing
  history (regression hotspot: ``set_model`` must not carry the previous
  provider's ``base_url``/``api_key`` across the switch — openrouter.ai is
  a factory-default endpoint and must be re-derived by routing).

The OpenRouter account may only have free-tier credit, so the tests use
``:free`` models with tool support and retry across several candidates on
upstream 429 rate limits, 404s (OpenRouter regularly drops models from
the free tier) and a provider that failed mid-generation, skipping only
if every candidate is unavailable.
"""

from __future__ import annotations

import time

import openai
import pytest

from kiss.core.kiss_error import KISSError
from kiss.tests.agents.sorcar._set_model_live import (
    expected_transport_class,
    isolated_config,  # noqa: F401  (autouse fixture)
    isolated_sorcar_db,  # noqa: F401  (autouse fixture)
    start_memory_game,
    switch,
)
from kiss.tests.conftest import requires_openai_api_key, requires_openrouter_api_key
from kiss.tests.core.models.test_multihop_model_switching import _SECRETS, _run_tool_turn

# The ``:free`` ids of https://openrouter.ai/api/v1/models whose
# ``supported_parameters`` include ``tools`` and that answered a live tool
# turn on 2026-11-15, in the order tried; gemma was rate-limited (429) that
# day and stays as the last resort.  Refresh the list from that endpoint
# when the test skips: of the previous four, two had left the free tier
# (404 "unavailable for free") and one had no endpoint left under the
# account's data policy (404 "0 endpoints ... matching your guardrail
# restrictions").
_FREE_TOOL_MODELS = [
    "openrouter/cohere/north-mini-code:free",
    "openrouter/recursive/flint-v1.0:free",
    "openrouter/inclusionai/ling-3.2-flash:free",
    "openrouter/dots-studio/dots-3-note-preview:free",
    "openrouter/google/gemma-4-26b-a4b-it:free",
]

# Per-request cap for one ``:free`` candidate.  The free tier queues
# requests for minutes when saturated; the production client waits 1800 s,
# which would spend the whole test timeout on a single slow candidate
# instead of moving on to the next one the way a 429 does.  The request is
# sent once (``Model.send_once``): with the production ``max_retries=1`` a
# timed-out request is silently re-sent and the cap doubles (a full-suite
# run under ``--timeout=300`` caught one ``create`` call sitting in
# ``ssl.read`` for over five minutes).
_FREE_TIER_REQUEST_TIMEOUT_S = 60.0
# What all the candidates together may take, leaving the rest of a
# ``--timeout=300`` run to the two OpenAI hops.  A tool turn makes up to
# ``_REQUESTS_PER_TURN`` requests (``_run_tool_turn``'s loop), so a
# candidate's per-request timeout is its share of what is left.
_FREE_TIER_LEG_BUDGET_S = 200.0
_REQUESTS_PER_TURN = 4


@requires_openrouter_api_key
@requires_openai_api_key
class TestSorcarOpenRouterLive:
    """Live OpenRouter tool calling and set_model hops via SorcarAgent."""

    def test_openrouter_hop_via_set_model_tool(self) -> None:
        """gpt-4o -> openrouter ``:free`` model -> gpt-4o, each hop making a
        live tool call; the final model recalls both secrets, proving the
        production hand-off works with OpenRouter in both directions."""
        agent, set_model = start_memory_game()

        hop2_done = False
        candidate_errors: list[str] = []
        ignored_tool: list[str] = []
        leg_deadline = time.monotonic() + _FREE_TIER_LEG_BUDGET_S
        for name in _FREE_TOOL_MODELS:
            remaining = leg_deadline - time.monotonic()
            if remaining <= 0:
                candidate_errors.append(f"{name}: not tried, the free-tier time is spent")
                continue
            switch(agent, set_model, name)
            assert isinstance(agent.model, expected_transport_class(name))
            assert "openrouter.ai" in agent.model.base_url, (
                f"set_model built {type(agent.model).__name__} with "
                f"base_url={agent.model.base_url!r} for an OpenRouter model"
            )
            # Read by the SDK request and by the adapter's request deadline.
            agent.model.model_config["timeout"] = min(
                _FREE_TIER_REQUEST_TIMEOUT_S, remaining / _REQUESTS_PER_TURN
            )
            agent.model.send_once = True
            try:
                _run_tool_turn(
                    agent.model,
                    "Call the reveal_secret tool with index 2, then state "
                    "the secret word you received.",
                    2,
                )
                hop2_done = True
                break
            except (
                openai.RateLimitError, openai.NotFoundError, openai.APITimeoutError,
                TimeoutError,
            ) as e:
                # 429: free tier saturated; 404: model dropped from the
                # free tier since this list was last refreshed; a timeout
                # (the client's, or the stream stall watchdog's
                # ``TimeoutError``): the candidate is queued behind the
                # free-tier backlog.  Either way, try the next candidate.
                # Other connection errors (DNS, TLS, resets) stay loud: they
                # mean the environment is broken, not that a candidate is
                # busy.
                candidate_errors.append(f"{name}: {e}")
            except KISSError as e:
                # OpenRouter answered 200 and ended the choice with
                # ``finish_reason="error"``: the candidate's provider failed
                # mid-generation (one did in the full-suite run of
                # 2026-11-15).  The transport refuses that completion, as it
                # must; the candidate is unavailable upstream, so try the
                # next one.  Any other KISSError stays loud.
                if "finish_reason='error'" not in str(e):
                    raise
                candidate_errors.append(f"{name}: {e}")
            except AssertionError as e:
                # The candidate answered but never called the tool.  Free
                # models do this sporadically (nemotron-3.5-lightning:free
                # did in one full-suite run), so try the next one; the
                # tally below turns it into a failure when no candidate
                # was merely unavailable.
                ignored_tool.append(f"{name}: {e}")
        if not hop2_done:
            if ignored_tool and not candidate_errors:
                pytest.fail(
                    "Every free OpenRouter candidate responded without "
                    f"calling reveal_secret: {ignored_tool}"
                )
            pytest.skip(
                "All free OpenRouter tool-capable models are rate-limited, "
                f"unavailable upstream or ignored the tool: "
                f"{candidate_errors + ignored_tool}"
            )

        # The return to OpenAI runs on the production settings.
        del agent.model.model_config["timeout"]
        agent.model.send_once = False
        switch(agent, set_model, "gpt-4o")
        assert "timeout" not in agent.model.model_config
        assert agent.model.send_once is False
        assert isinstance(agent.model, expected_transport_class("gpt-4o"))
        assert agent.model.base_url.startswith("https://api.openai.com"), (
            f"set_model kept base_url={agent.model.base_url!r} after "
            "switching back to a native OpenAI model"
        )

        agent.model.add_message_to_conversation(
            "user",
            "List every secret word you learned from the reveal_secret "
            "tool in this conversation, in order.",
        )
        final_text, _ = agent.model.generate()
        for index in (1, 2):
            assert _SECRETS[index] in final_text, (
                f"secret {index} ({_SECRETS[index]}) lost across the "
                f"OpenRouter hand-off; final answer: {final_text!r}"
            )
