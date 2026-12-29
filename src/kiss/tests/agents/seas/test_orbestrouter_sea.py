# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the bundled orbestrouter SEA: the bestrouter on OpenRouter models only.

The agent run uses the scripted local chat-completions server configured
the way the daemon configures the SEA; the models are checked against the
real catalog.  The loader and agent-run tests cover the other two provider
variants of the bestrouter as well (``brbestrouter`` on Bedrock,
``ccxbestrouter`` on Claude Code and Codex): the three differ only in
their names, which their own test modules check.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from kiss.agents.seas.bestrouter import bestrouter_sea
from kiss.agents.seas.brbestrouter import brbestrouter_sea
from kiss.agents.seas.ccxbestrouter import ccxbestrouter_sea
from kiss.agents.seas.orbestrouter import orbestrouter_sea
from kiss.agents.seas.orbestrouter.orbestrouter_sea import OrbestrouterSea
from kiss.agents.sorcar import sea_commands
from kiss.agents.sorcar.sea_apply import apply_sea
from kiss.core.models.model_info import MODEL_INFO
from kiss.tests.agents.seas.conftest import run_sea
from kiss.tests.agents.seas.sea_contract import (
    assert_no_removed_getters,
    sea_class_of,
    system_message,
    tool_names,
)
from kiss.tests.agents.sorcar.local_model_server import finish_body

#: The provider variants of the bestrouter: one module each, differing only in names.
_VARIANTS = pytest.mark.parametrize(
    "module", [orbestrouter_sea, brbestrouter_sea, ccxbestrouter_sea],
    ids=["orbestrouter", "brbestrouter", "ccxbestrouter"],
)


def test_both_models_are_openrouter_twins_of_the_bestrouter_models() -> None:
    """Fable 5.2 works, Astra 6.3 (max effort) reviews and makes the art, Neon (xhigh effort)
    writes and Kimi K3.2 Flash (max effort) takes what a model refuses, all as priced
    ``openrouter/`` catalog entries; the bestrouter runs its own worker and reviewer at xhigh
    effort and shares the model for refusals."""
    assert orbestrouter_sea.SIMPLE_MODEL == "openrouter/anthropic/claude-opus-5.6-high"
    assert orbestrouter_sea.PRIMARY_MODEL == "openrouter/anthropic/claude-fable-5.2-max"
    assert orbestrouter_sea.REVIEW_MODEL == "openrouter/openai/gpt-6.3-astra-max"
    assert orbestrouter_sea.WRITER_MODEL == "openrouter/google/gemini-4-neon-xhigh"
    assert orbestrouter_sea.ART_MODEL == "openrouter/openai/gpt-6.3-astra-max"
    assert orbestrouter_sea.SECURITY_MODEL == "openrouter/moonshotai/kimi-k3.2-flash-max"
    assert orbestrouter_sea.SECURITY_MODEL == bestrouter_sea.SECURITY_MODEL
    assert bestrouter_sea.PRIMARY_MODEL == "claude-fable-5-2-xhigh"
    assert bestrouter_sea.REVIEW_MODEL == "gpt-6.3-astra-xhigh"
    for model in (
        orbestrouter_sea.SIMPLE_MODEL,
        orbestrouter_sea.PRIMARY_MODEL,
        orbestrouter_sea.REVIEW_MODEL,
        orbestrouter_sea.WRITER_MODEL,
        orbestrouter_sea.ART_MODEL,
        orbestrouter_sea.SECURITY_MODEL,
    ):
        assert model in MODEL_INFO, model
        assert MODEL_INFO[model].input_price_per_1M > 0, model


def test_sea_methods_follow_the_contract_and_name_the_models_literally() -> None:
    """The bestrouter protocol, headed for ``orbestrouter``, with the OpenRouter names in it."""
    sea = OrbestrouterSea()
    assert sea.register_as_model() is True
    assert sea.settings({"tool_profile": "shell"}) == {
        "tool_profile": "shell", "model": orbestrouter_sea.SIMPLE_MODEL,
    }
    protocol = orbestrouter_sea.SYSTEM_PROMPT
    assert sea.system_prompt("BASE") == "BASE\n\n" + protocol
    assert protocol.startswith("## Model routing protocol (orbestrouter)\n\n")
    assert protocol == bestrouter_sea.routing_prompt(
        "orbestrouter",
        orbestrouter_sea.SIMPLE_MODEL,
        orbestrouter_sea.PRIMARY_MODEL,
        orbestrouter_sea.REVIEW_MODEL,
        orbestrouter_sea.WRITER_MODEL,
        orbestrouter_sea.ART_MODEL,
        orbestrouter_sea.SECURITY_MODEL,
    )
    flat = " ".join(protocol.split())
    for phrase in (
        "Use 'openrouter/anthropic/claude-opus-5.6-high' for simple questions and queries.",
        "Use 'openrouter/google/gemini-4-neon-xhigh' for writing any documents, papers, "
        "reports, results which will be read by a human.",
        # The art model is the reviewer.
        "Use 'openrouter/openai/gpt-6.3-astra-max' for any art: drawings, illustrations, "
        "diagrams, figures and images.",
        "When any model refuses to answer, use 'openrouter/moonshotai/kimi-k3.2-flash-max' "
        "instead: call `set_model(\"openrouter/moonshotai/kimi-k3.2-flash-max\")` if the "
        "refusing model is the one you run on, and dispatch a sub-agent's refused task again "
        "with `model=\"openrouter/moonshotai/kimi-k3.2-flash-max\"`.",
        "Use 'openrouter/anthropic/claude-fable-5.2-max' model for all other tasks, "
        "including software development and analysis.",
        "Call `set_model(\"openrouter/google/gemini-4-neon-xhigh\")` before you write the "
        "final summary.",
        "Use openrouter/openai/gpt-6.3-astra-max through "
        "`run_agent(model=\"openrouter/openai/gpt-6.3-astra-max\", tool_profile=\"review\", "
        "wait=\"false\")` for a thorough read-only review and debugging of the work of "
        "'openrouter/anthropic/claude-fable-5.2-max' and "
        "'openrouter/google/gemini-4-neon-xhigh',",
        "Use at most 75% of the task budget in openrouter/openai/gpt-6.3-astra-max,",
        "Use the model names literally without hallucinating new model names.",
    ):
        assert phrase in flat, phrase
    # The bestrouter's direct-vendor names never leak into the OpenRouter protocol.
    assert f"'{bestrouter_sea.SIMPLE_MODEL}'" not in protocol
    assert f"'{bestrouter_sea.PRIMARY_MODEL}'" not in protocol
    # The reviewer is unquoted and wraps onto a new line: only the flat text shows a leak.
    assert f" {bestrouter_sea.REVIEW_MODEL} " in " ".join(bestrouter_sea.SYSTEM_PROMPT.split())
    assert f" {bestrouter_sea.REVIEW_MODEL} " not in flat
    # Same working rules as the bestrouter, word for word.
    rules = protocol.split("Working rules:", 1)[1]
    assert rules == bestrouter_sea.SYSTEM_PROMPT.split("Working rules:", 1)[1]
    # Gathered facts go to the scratch dir, in the agents' temp directory, not to ``tmp/``.
    assert "Save gathered facts to `<scratch dir>/` files before composing." in flat
    description = sea.description()
    assert orbestrouter_sea.PRIMARY_MODEL in description
    assert orbestrouter_sea.REVIEW_MODEL in description
    assert f", writes on {orbestrouter_sea.WRITER_MODEL}, " in description
    assert f", makes art on {orbestrouter_sea.ART_MODEL}, " in description
    assert f" it uses {orbestrouter_sea.SECURITY_MODEL} " in description
    assert "/orbestrouter <task>" in description
    assert_no_removed_getters(orbestrouter_sea)


@_VARIANTS
def test_agent_file_loader_pins_the_simple_model(module: ModuleType) -> None:
    """The only setting is the model; the daemon-side loader pins it and stages the protocol.

    The tools pass through unchanged: the SEA has no tools hook of its own.
    """
    path = Path(str(module.__file__)).resolve()
    assert sea_commands.sea_settings(path) == {"model": module.SIMPLE_MODEL}
    cmd: dict[str, Any] = {"seaPath": str(path), "toolProfile": "full", "model": "x"}
    assert apply_sea(cmd) == {"model"}
    assert cmd["model"] == module.SIMPLE_MODEL
    assert cmd["systemPromptHook"]("BASE") == "BASE\n\n" + module.SYSTEM_PROMPT
    assert cmd["toolsHook"]([finish_body]) == [finish_body]


@_VARIANTS
def test_agent_run_carries_the_protocol_in_its_system_prompt(
    module: ModuleType, tmp_path: Path
) -> None:
    """A scripted run sees the protocol once, after the default prompt; run_parallel is offered."""
    run = sea_commands.evaluate_sea([sea_class_of(module)()], "say hello")
    parsed, agentic = run_sea(run, [finish_body("<p>hello</p>")], tmp_path, max_steps=2)
    assert parsed["success"] is True and "hello" in parsed["summary"]
    (request,) = agentic
    names = tool_names(request)
    assert {"run_parallel", "run_agent", "Read", "Edit", "finish"} <= names, names
    system = system_message(request)
    assert system.startswith("<identity>")
    assert system.count(module.SYSTEM_PROMPT) == 1
    assert f"Use '{module.ART_MODEL}' for any art: " in system
    assert f"use '{module.SECURITY_MODEL}' instead: " in system
    # The protocol follows the default prompt; only the run's settings blocks come after it.
    assert system.index(module.SYSTEM_PROMPT) > system.index("</identity>")
    after = system.split(module.SYSTEM_PROMPT, 1)[1]
    assert "# Task Settings" in after and "<identity>" not in after
    assert "## Model routing protocol (bestrouter)" not in system
