# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the bundled brautorouter SEA: the autorouter on Amazon Bedrock.

The routing tools run against the real model catalog and credential check;
the agent run uses the scripted local chat-completions server configured the
way the daemon configures the SEA.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kiss.agents.seas.autorouter import autorouter_sea
from kiss.agents.seas.brautorouter import brautorouter_sea
from kiss.agents.seas.brautorouter.brautorouter_sea import BrautorouterSea
from kiss.agents.sorcar import sea_commands
from kiss.agents.sorcar.sea_apply import apply_sea
from kiss.core.models.model_info import MODEL_INFO
from kiss.tests.agents.seas.conftest import run_sea, runnable_candidates
from kiss.tests.agents.seas.sea_contract import (
    assert_no_removed_getters,
    system_message,
    tool_names,
)
from kiss.tests.agents.sorcar.local_model_server import finish_body

_SEA_PATH = Path(brautorouter_sea.__file__).resolve()
_TOOL_NAMES = {"model_menu", "pick_model", "estimate_cost", "observed_call_costs", "log_decision"}


def test_every_named_model_is_a_catalogued_bedrock_model_and_every_tier_is_filled() -> None:
    """Candidates, router and rsi7d model are Bedrock catalog entries; no tier is empty."""
    named = [m for m, _ in brautorouter_sea.MODELS]
    assert len(named) == len(set(named))
    named += [brautorouter_sea.ROUTER_MODEL, brautorouter_sea.RSI7D_JOB_MODEL]
    for model in named:
        assert model.startswith("bedrock/global."), model
        assert model in MODEL_INFO, model
        assert MODEL_INFO[model].is_function_calling_supported, model
    assert brautorouter_sea.ROUTER_MODEL == "bedrock/global.anthropic.claude-opus-5-5-medium"
    tiers = brautorouter_sea.tiers_by_cost(brautorouter_sea.MODELS)
    assert all(tiers.values()), tiers
    assert sorted(m for c in tiers.values() for m, _ in c) == sorted(
        m for m, _ in brautorouter_sea.MODELS
    )
    assert brautorouter_sea.model_tier("bedrock/global.openai.gpt-6-luna-xhigh") == "small"
    assert brautorouter_sea.model_tier("bedrock/global.anthropic.claude-opus-5-5-max") == (
        "frontier"
    )


def test_menu_and_pick_use_the_bedrock_list() -> None:
    """The menu lists the Bedrock candidates per tier; the pick is the first runnable one."""
    menu = json.loads(brautorouter_sea.model_menu())
    tiers = brautorouter_sea.tiers_by_cost(brautorouter_sea.MODELS)
    for tier, records in menu.items():
        assert [r["model"] for r in records] == [m for m, _ in tiers[tier]]
        runnable = runnable_candidates(brautorouter_sea.MODELS, tier)
        picked = brautorouter_sea.pick_model(tier)
        if runnable:
            assert json.loads(picked)["model"] == runnable[0]
        else:
            assert picked.startswith(f"Error: no runnable model in tier {tier!r}"), picked


def test_sea_methods_follow_the_autorouter_contract_under_its_own_name() -> None:
    """Same protocol body as the autorouter, headed for ``brautorouter``; same five tools."""
    sea = BrautorouterSea()
    assert sea.register_as_model() is True
    prompt = brautorouter_sea.SYSTEM_PROMPT
    assert sea.system_prompt("BASE") == "BASE\n\n" + prompt
    assert prompt.startswith(
        "## Model routing protocol (brautorouter)\n\nYou are the brautorouter."
    )
    body = prompt.split("\n", 3)[3]
    assert body == autorouter_sea.SYSTEM_PROMPT.split("\n", 3)[3]
    assert {tool.__name__ for tool in sea.tools([])} == _TOOL_NAMES
    assert sea.settings({"model": "x"})["model"] == brautorouter_sea.ROUTER_MODEL
    assert "/brautorouter <task>" in sea.description()
    assert_no_removed_getters(brautorouter_sea)


def test_agent_file_loader_pins_the_bedrock_router_model() -> None:
    """The daemon-side loader applies the Bedrock router model and stages the hooks."""
    cmd: dict[str, Any] = {"seaPath": str(_SEA_PATH), "toolProfile": "full", "model": "x"}
    assert apply_sea(cmd) == {"model", "classifyTasks", "useWebTools", "useMemory"}
    assert cmd["model"] == brautorouter_sea.ROUTER_MODEL
    assert cmd["systemPromptHook"]("BASE") == "BASE\n\n" + brautorouter_sea.SYSTEM_PROMPT
    assert {tool.__name__ for tool in cmd["toolsHook"]([])} == _TOOL_NAMES


def test_agent_run_carries_the_protocol_in_its_system_prompt(tmp_path: Path) -> None:
    """A scripted run sees the protocol once, after the default prompt, with the router tools."""
    run = sea_commands.evaluate_sea([BrautorouterSea()], "say hello")
    parsed, agentic = run_sea(run, [finish_body("<p>hello</p>")], tmp_path, max_steps=2)
    assert parsed["success"] is True and "hello" in parsed["summary"]
    (request,) = agentic
    assert _TOOL_NAMES | {"run_agent", "finish"} <= tool_names(request)
    system = system_message(request)
    assert system.count(brautorouter_sea.SYSTEM_PROMPT) == 1
    assert "## Model routing protocol (autorouter)" not in system
