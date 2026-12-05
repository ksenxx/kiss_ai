# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the bundled ksrouter SEA: the bestrouter on OpenRouter models only.

The agent run uses the scripted local chat-completions server configured
the way the daemon configures the SEA; the models are checked against the
real catalog.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kiss.agents.seas.bestrouter import bestrouter_sea
from kiss.agents.seas.ksrouter import ksrouter_sea
from kiss.agents.seas.ksrouter.ksrouter_sea import KsrouterSea
from kiss.agents.sorcar import sea_commands
from kiss.agents.sorcar.sea_apply import apply_sea
from kiss.core.models.model_info import MODEL_INFO
from kiss.tests.agents.seas.conftest import run_sea
from kiss.tests.agents.seas.sea_contract import (
    assert_no_removed_getters,
    system_message,
    tool_names,
)
from kiss.tests.agents.sorcar.local_model_server import finish_body

_SEA_PATH = Path(ksrouter_sea.__file__).resolve()


def test_both_models_are_openrouter_twins_of_the_bestrouter_models() -> None:
    """Fable 5.2 works, Astra 6.2 (xhigh effort) reviews, Neon (xhigh effort) writes, all as
    priced ``openrouter/`` catalog entries; the bestrouter runs its own two at xhigh and high
    effort."""
    assert ksrouter_sea.SIMPLE_MODEL == "openrouter/anthropic/claude-opus-5.5-high"
    assert ksrouter_sea.PRIMARY_MODEL == "openrouter/anthropic/claude-fable-5.2-max"
    assert ksrouter_sea.REVIEW_MODEL == "openrouter/openai/gpt-6.2-astra-xhigh"
    assert ksrouter_sea.WRITER_MODEL == "openrouter/google/gemini-4-neon-xhigh"
    assert bestrouter_sea.PRIMARY_MODEL == "claude-fable-5-2-xhigh"
    assert bestrouter_sea.REVIEW_MODEL == "gpt-6-astra-high"
    for model in (
        ksrouter_sea.SIMPLE_MODEL,
        ksrouter_sea.PRIMARY_MODEL,
        ksrouter_sea.REVIEW_MODEL,
        ksrouter_sea.WRITER_MODEL,
    ):
        assert model in MODEL_INFO, model
        assert MODEL_INFO[model].input_price_per_1M > 0, model


def test_sea_methods_follow_the_contract_and_name_the_models_literally() -> None:
    """The router's own copy of the protocol, headed for ``ksrouter``, with the OpenRouter
    names in it; ``routing_prompt`` renames it for a router derived from this one."""
    sea = KsrouterSea()
    assert sea.register_as_model() is True
    assert sea.settings({"tool_profile": "shell"}) == {
        "tool_profile": "shell", "model": ksrouter_sea.SIMPLE_MODEL,
    }
    protocol = ksrouter_sea.SYSTEM_PROMPT
    assert sea.system_prompt("BASE") == "BASE\n\n" + protocol
    assert protocol.startswith("## Model routing protocol (ksrouter)\n\n")
    derived = ksrouter_sea.routing_prompt("mine", "simple-m", "primary-m", "review-m", "writer-m")
    assert derived.startswith("## Model routing protocol (mine)\n\n")
    assert "Use 'simple-m' for simple questions and queries." in derived
    assert "`set_model(\"primary-m\")`" in derived and "`set_model(\"writer-m\")`" in derived
    assert "`run_agent(model=\"review-m\", tool_profile=\"review\"," in derived
    assert "openrouter/" not in derived
    assert derived.split("Working rules:", 1)[1] == protocol.split("Working rules:", 1)[1]
    flat = " ".join(protocol.split())
    for phrase in (
        "Use 'openrouter/anthropic/claude-opus-5.5-high' for simple questions and queries.",
        "Use 'openrouter/google/gemini-4-neon-xhigh' for writing any documents, papers, "
        "reports, results which will be read by a human.",
        "Use 'openrouter/anthropic/claude-fable-5.2-max' model for all other tasks, "
        "including software development and analysis.",
        "Call `set_model(\"openrouter/google/gemini-4-neon-xhigh\")` before you write the "
        "final summary.",
        "Use openrouter/openai/gpt-6.2-astra-xhigh through "
        "`run_agent(model=\"openrouter/openai/gpt-6.2-astra-xhigh\", tool_profile=\"review\", "
        "wait=\"false\")` for a thorough read-only review and debugging of the work of "
        "'openrouter/anthropic/claude-fable-5.2-max' and "
        "'openrouter/google/gemini-4-neon-xhigh',",
        "Use at most 75% of the task budget in openrouter/openai/gpt-6.2-astra-xhigh,",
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
    assert ksrouter_sea.PRIMARY_MODEL in description
    assert ksrouter_sea.REVIEW_MODEL in description
    assert f", writes on {ksrouter_sea.WRITER_MODEL}, " in description
    assert "/ksrouter <task>" in description
    assert_no_removed_getters(ksrouter_sea)


def test_agent_file_loader_pins_the_openrouter_simple_model() -> None:
    """The only setting is the model; the daemon-side loader pins it and stages the protocol.

    The tools pass through unchanged: the SEA has no tools hook of its own.
    """
    assert sea_commands.sea_settings(_SEA_PATH) == {"model": ksrouter_sea.SIMPLE_MODEL}
    cmd: dict[str, Any] = {"seaPath": str(_SEA_PATH), "toolProfile": "full", "model": "x"}
    assert apply_sea(cmd) == {"model"}
    assert cmd["model"] == ksrouter_sea.SIMPLE_MODEL
    assert cmd["systemPromptHook"]("BASE") == "BASE\n\n" + ksrouter_sea.SYSTEM_PROMPT
    assert cmd["toolsHook"]([finish_body]) == [finish_body]


def test_agent_run_carries_the_openrouter_protocol_in_its_system_prompt(tmp_path: Path) -> None:
    """A scripted run sees the protocol once, after the default prompt; run_parallel is offered."""
    run = sea_commands.evaluate_sea([KsrouterSea()], "say hello")
    parsed, agentic = run_sea(run, [finish_body("<p>hello</p>")], tmp_path, max_steps=2)
    assert parsed["success"] is True and "hello" in parsed["summary"]
    (request,) = agentic
    names = tool_names(request)
    assert {"run_parallel", "run_agent", "Read", "Edit", "finish"} <= names, names
    system = system_message(request)
    assert system.startswith("<identity>")
    assert system.count(ksrouter_sea.SYSTEM_PROMPT) == 1
    # The protocol follows the default prompt; only the run's settings blocks come after it.
    assert system.index(ksrouter_sea.SYSTEM_PROMPT) > system.index("</identity>")
    after = system.split(ksrouter_sea.SYSTEM_PROMPT, 1)[1]
    assert "# Task Settings" in after and "<identity>" not in after
    assert "## Model routing protocol (bestrouter)" not in system
