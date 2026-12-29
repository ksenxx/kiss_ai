# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the bundled ccxbestrouter SEA: the bestrouter on Claude Code and Codex.

The models are checked against the real catalog.  The loader and agent-run
tests shared by the provider variants are in ``test_orbestrouter_sea``.
"""

from __future__ import annotations

from kiss.agents.seas.bestrouter import bestrouter_sea
from kiss.agents.seas.ccxbestrouter import ccxbestrouter_sea
from kiss.agents.seas.ccxbestrouter.ccxbestrouter_sea import CcxbestrouterSea
from kiss.core.models.model_info import MODEL_INFO, _strip_thinking_alias, is_known_model
from kiss.tests.agents.seas.sea_contract import assert_no_removed_getters


def test_models_are_the_claude_code_and_codex_catalog_entries() -> None:
    """Opus 5.5 (medium; max writes) and Fable 5.2 through Claude Code, Astra (xhigh) via Codex.

    GPT-6.3 Astra (xhigh) makes the art via Codex; MiniMax M4, which neither CLI serves, takes
    what a model refuses under its OpenRouter name.
    """
    assert ccxbestrouter_sea.SIMPLE_MODEL == "cc/claude-opus-5-5-medium"
    assert ccxbestrouter_sea.PRIMARY_MODEL == "cc/claude-fable-5-2-max"
    assert ccxbestrouter_sea.REVIEW_MODEL == "codex/gpt-6-astra-xhigh"
    assert ccxbestrouter_sea.WRITER_MODEL == "cc/claude-opus-5-5-max"
    assert ccxbestrouter_sea.ART_MODEL == "codex/gpt-6.3-astra-xhigh"
    assert ccxbestrouter_sea.SECURITY_MODEL == "openrouter/minimax/minimax-m4"
    # The reviewer and the art model are effort aliases the catalog does not list: each is
    # known to the catalog lookup as the entry it runs as (``codex/gpt-6-astra``,
    # ``codex/gpt-6.3-astra``).
    assert is_known_model(ccxbestrouter_sea.REVIEW_MODEL)
    assert is_known_model(ccxbestrouter_sea.ART_MODEL)
    assert _strip_thinking_alias(ccxbestrouter_sea.ART_MODEL) == "codex/gpt-6.3-astra"
    for model in (
        ccxbestrouter_sea.SIMPLE_MODEL,
        ccxbestrouter_sea.PRIMARY_MODEL,
        ccxbestrouter_sea.WRITER_MODEL,
        ccxbestrouter_sea.SECURITY_MODEL,
        _strip_thinking_alias(ccxbestrouter_sea.REVIEW_MODEL),
        _strip_thinking_alias(ccxbestrouter_sea.ART_MODEL),
    ):
        assert model in MODEL_INFO, model
        assert MODEL_INFO[model].is_function_calling_supported, model


def test_sea_methods_follow_the_contract_and_name_the_models_literally() -> None:
    """The bestrouter protocol, headed for ``ccxbestrouter``, with the cc/codex names in it."""
    sea = CcxbestrouterSea()
    assert sea.register_as_model() is True
    assert sea.settings({"tool_profile": "shell"}) == {
        "tool_profile": "shell", "model": ccxbestrouter_sea.SIMPLE_MODEL,
    }
    protocol = ccxbestrouter_sea.SYSTEM_PROMPT
    assert sea.system_prompt("BASE") == "BASE\n\n" + protocol
    assert protocol.startswith("## Model routing protocol (ccxbestrouter)\n\n")
    assert protocol == bestrouter_sea.routing_prompt(
        "ccxbestrouter",
        ccxbestrouter_sea.SIMPLE_MODEL,
        ccxbestrouter_sea.PRIMARY_MODEL,
        ccxbestrouter_sea.REVIEW_MODEL,
        ccxbestrouter_sea.WRITER_MODEL,
        ccxbestrouter_sea.ART_MODEL,
        ccxbestrouter_sea.SECURITY_MODEL,
    )
    flat = " ".join(protocol.split())
    for phrase in (
        "Use 'cc/claude-opus-5-5-medium' for simple questions and queries.",
        "Use 'cc/claude-opus-5-5-max' for writing any documents, papers, reports, results "
        "which will be read by a human.",
        "Use 'codex/gpt-6.3-astra-xhigh' for any art: drawings, illustrations, diagrams, "
        "figures and images.",
        "When any model refuses to answer, use 'openrouter/minimax/minimax-m4' instead: "
        "call `set_model(\"openrouter/minimax/minimax-m4\")` if the refusing model is the "
        "one you run on,",
        "Use 'cc/claude-fable-5-2-max' model for all other tasks, including "
        "software development and analysis.",
        "Call `set_model(\"cc/claude-opus-5-5-max\")` before you write the final summary.",
        "Use codex/gpt-6-astra-xhigh through "
        "`run_agent(model=\"codex/gpt-6-astra-xhigh\", tool_profile=\"review\", "
        "wait=\"false\")` for a thorough read-only review and debugging of the work of "
        "'cc/claude-fable-5-2-max' and 'cc/claude-opus-5-5-max',",
        "Use at most 75% of the task budget in codex/gpt-6-astra-xhigh,",
        "Use the model names literally without hallucinating new model names.",
    ):
        assert phrase in flat, phrase
    # The reviewer is the Codex model on purpose: the "(not codex)" warning is gone.
    assert "not codex" not in protocol
    assert f"'{bestrouter_sea.SIMPLE_MODEL}'" not in protocol
    assert f"'{bestrouter_sea.PRIMARY_MODEL}'" not in protocol
    assert bestrouter_sea.WRITER_MODEL not in protocol
    # The reviewer is unquoted and wraps onto a new line: only the flat text shows a leak.
    assert f" {bestrouter_sea.REVIEW_MODEL} " in " ".join(bestrouter_sea.SYSTEM_PROMPT.split())
    assert f" {bestrouter_sea.REVIEW_MODEL} " not in flat
    # Same working rules as the bestrouter, word for word.
    rules = protocol.split("Working rules:", 1)[1]
    assert rules == bestrouter_sea.SYSTEM_PROMPT.split("Working rules:", 1)[1]
    description = sea.description()
    assert ccxbestrouter_sea.SIMPLE_MODEL in description
    assert ccxbestrouter_sea.PRIMARY_MODEL in description
    assert ccxbestrouter_sea.REVIEW_MODEL in description
    assert f", writes on {ccxbestrouter_sea.WRITER_MODEL}, " in description
    assert f", makes art on {ccxbestrouter_sea.ART_MODEL}, " in description
    assert (
        f" it uses {ccxbestrouter_sea.SECURITY_MODEL}, which needs an OpenRouter key "
        in description
    )
    assert "/ccxbestrouter <task>" in description
    assert_no_removed_getters(ccxbestrouter_sea)
