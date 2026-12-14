# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the bundled brautorouter SEA: the autorouter on Amazon Bedrock.

The routing tools run against the real model catalog and credential check;
the agent runs use the scripted local chat-completions server configured the
way the daemon configures a SEA.  The router has a candidate list, a router
model and a help text of its own; its protocol and its tools are the
autorouter's (:mod:`kiss.agents.seas.tier_routing`), which the tests below
compare with what a run of the autorouter sends.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas import tier_routing
from kiss.agents.seas.autorouter import autorouter_sea
from kiss.agents.seas.autorouter.autorouter_sea import AutorouterSea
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
    """Candidates and router are Bedrock catalog entries; no tier is empty."""
    named = [m for m, _ in brautorouter_sea.MODELS]
    assert len(named) == len(set(named))
    named += [brautorouter_sea.ROUTER_MODEL]
    for model in named:
        assert model.startswith("bedrock/global."), model
        assert model in MODEL_INFO, model
        assert MODEL_INFO[model].is_function_calling_supported, model
    assert brautorouter_sea.ROUTER_MODEL == "bedrock/global.anthropic.claude-opus-5-5-medium"
    tiers = tier_routing.tiers_by_cost(brautorouter_sea.MODELS)
    assert all(tiers.values()), tiers
    assert sorted(m for c in tiers.values() for m, _ in c) == sorted(
        m for m, _ in brautorouter_sea.MODELS
    )
    assert tier_routing.model_tier("bedrock/global.openai.gpt-6-luna-xhigh") == "small"
    assert tier_routing.model_tier("bedrock/global.anthropic.claude-opus-5-5-max") == "frontier"


def test_menu_and_pick_use_the_bedrock_list() -> None:
    """The menu lists the Bedrock candidates per tier; the pick is the first runnable one."""
    menu = json.loads(brautorouter_sea.ROUTER.model_menu())
    tiers = tier_routing.tiers_by_cost(brautorouter_sea.MODELS)
    for tier, records in menu.items():
        assert [r["model"] for r in records] == [m for m, _ in tiers[tier]]
        runnable = runnable_candidates(brautorouter_sea.MODELS, tier)
        picked = brautorouter_sea.ROUTER.pick_model(tier)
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
    settings = sea.settings({"model": "x"})
    assert settings["model"] == brautorouter_sea.ROUTER_MODEL
    # Each SEA file keeps its settings dict (the launcher reads it from the source); apart
    # from the model, the two routers configure the same session.
    assert settings | {"model": autorouter_sea.ROUTER_MODEL} == AutorouterSea().settings({})
    assert "/brautorouter <task>" in sea.description()
    assert_no_removed_getters(brautorouter_sea)


def test_agent_file_loader_pins_the_bedrock_router_model() -> None:
    """The daemon-side loader applies the Bedrock router model and stages the hooks."""
    cmd: dict[str, Any] = {"seaPath": str(_SEA_PATH), "toolProfile": "full", "model": "x"}
    assert apply_sea(cmd) == {"model", "classifyTasks", "useWebTools", "useMemory"}
    assert cmd["model"] == brautorouter_sea.ROUTER_MODEL
    assert cmd["systemPromptHook"]("BASE") == "BASE\n\n" + brautorouter_sea.SYSTEM_PROMPT
    assert {tool.__name__ for tool in cmd["toolsHook"]([])} == _TOOL_NAMES


def test_the_protocol_is_the_autorouter_literal_renamed_with_the_current_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The prompt is derived from the autorouter's literal: its text, this router's name and
    the evidence file as it is now.

    The loader re-executes the SEA file for every task, so a reloaded router shows the
    file's current content, which the imported autorouter module does not.  Only the
    evidence block is swapped: here the autorouter loaded with an evidence text that
    repeats a rule sentence, the heading after the block and the autorouter's opening.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    table = "| model | tasks |\n|---|---|\n| model-x | 12 |"
    (tmp_path / tier_routing.EVIDENCE_NAME).write_text(table, encoding="utf-8")
    fresh = brautorouter_sea.SYSTEM_PROMPT.replace(autorouter_sea.EVIDENCE, table)
    assert table not in autorouter_sea.SYSTEM_PROMPT
    assert sea_commands.load_sea(_SEA_PATH).system_prompt("") == "\n\n" + fresh
    rule = "Never downgrade a model the user named explicitly."
    loaded = f"{rule}{tier_routing.AFTER_EVIDENCE}\n\n- no rule\n\n{tier_routing.INTRO}"
    reworded = autorouter_sea.SYSTEM_PROMPT.replace("Verify with the acceptance", "CHECK IT")
    prompt = reworded.replace(autorouter_sea.EVIDENCE, loaded)
    assert "CHECK IT" in prompt and prompt.count(loaded) == 1 and prompt.count(rule) == 2
    derived = tier_routing.derived_prompt(prompt, loaded, "brautorouter")
    assert derived == fresh.replace("Verify with the acceptance", "CHECK IT")
    same_name = tier_routing.derived_prompt(prompt, loaded, "autorouter")
    assert same_name == prompt.replace(loaded, table)


def test_a_literal_that_lost_its_anchors_fails_the_derived_router() -> None:
    """A reworded opening, a renamed heading after the evidence or text between the two is
    refused: a derived router gets neither two headings nor the autorouter's old evidence."""
    prompt, loaded = autorouter_sea.SYSTEM_PROMPT, autorouter_sea.EVIDENCE
    with pytest.raises(ValueError, match="no longer opens with"):
        tier_routing.derived_prompt(prompt.replace("You are the", "You are an"), loaded, "x")
    heading = tier_routing.AFTER_EVIDENCE
    for changed in ("\n\n## Rules", " more" + heading):
        with pytest.raises(ValueError, match="evidence no longer ends at"):
            tier_routing.derived_prompt(prompt.replace(heading, changed), loaded, "x")


def test_picking_either_router_in_a_release_hands_the_pick_to_nobody(tmp_path: Path) -> None:
    """A process started as a release is (``KISS_SINGULARITY=0``) has no private package: the
    picker hook of both routers returns no note and schedules nothing."""
    script = (
        "from kiss.agents.seas.autorouter.autorouter_sea import AutorouterSea\n"
        "from kiss.agents.seas.brautorouter.brautorouter_sea import BrautorouterSea\n"
        "from kiss.agents.sorcar.cron_agent import load_jobs\n"
        f"work_dir = {str(tmp_path)!r}\n"
        "seas = (AutorouterSea(), BrautorouterSea())\n"
        "print([sea.on_picked_as_model(work_dir) for sea in seas], load_jobs())\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "KISS_SINGULARITY": "0", "KISS_HOME": str(tmp_path / "home")},
        capture_output=True, text=True, timeout=120, check=True,
    )
    assert done.stdout.splitlines() == ["['', ''] []"]


def _routing_tools(request: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the schemas of the routing tools offered in one *request*, in order."""
    return [tool for tool in request["tools"] if tool["function"]["name"] in _TOOL_NAMES]


def test_agent_runs_of_both_routers_get_one_protocol_and_the_same_tools(tmp_path: Path) -> None:
    """A scripted run of each router sees its own protocol once, after the default prompt, and
    the same five routing tools: name, description and parameters, in the same order."""
    requests = []
    for sea in (BrautorouterSea(), AutorouterSea()):
        run = sea_commands.evaluate_sea([sea], "say hello")
        parsed, agentic = run_sea(run, [finish_body("<p>hello</p>")], tmp_path, max_steps=2)
        assert parsed["success"] is True and "hello" in parsed["summary"]
        requests += agentic
    ours, theirs = requests
    assert _TOOL_NAMES | {"run_agent", "finish"} <= tool_names(ours)
    assert len(_routing_tools(ours)) == len(_TOOL_NAMES)
    assert _routing_tools(ours) == _routing_tools(theirs)
    system = system_message(ours)
    assert system.count(brautorouter_sea.SYSTEM_PROMPT) == 1
    assert "## Model routing protocol (autorouter)" not in system
    assert system_message(theirs).count(autorouter_sea.SYSTEM_PROMPT) == 1
