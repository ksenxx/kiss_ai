# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the bundled autorouter SEA.

The routing tools are exercised against the real model catalog
(:mod:`kiss.core.models.model_info`) and the real credential check
(``get_available_models``); the agent run uses the scripted local
chat-completions server (:mod:`kiss.tests.agents.sorcar.local_model_server`)
configured exactly the way the daemon configures the SEA, so the tools
offered, the system prompt and the ledger written to the KISS home with the
task's persisted id are the real ones.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas import tier_routing
from kiss.agents.seas.autorouter import autorouter_sea
from kiss.agents.seas.autorouter.autorouter_sea import AutorouterSea
from kiss.agents.seas.base.base_sea import BaseSea, WorkerSea
from kiss.agents.sorcar import sea_commands
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.cron_agent import load_jobs
from kiss.agents.sorcar.sea_apply import apply_sea
from kiss.agents.sorcar.sea_settings import resolve_settings
from kiss.core.models.model_info import MODEL_INFO, get_available_models
from kiss.scripts.sync_kiss_notes import lock_note
from kiss.tests.agents.seas.conftest import (
    registered,
    run_sea,
    runnable_candidates,
)
from kiss.tests.agents.seas.sea_contract import (
    assert_no_removed_getters,
    system_message,
    tool_names,
    tool_result_text,
    tool_results,
)
from kiss.tests.agents.sorcar.local_model_server import (
    finish_body,
    tool_call_body,
)
from kiss.tests.conftest import nproc_limit_lowered_to_one, thread_start_can_be_starved
from kiss.tests.persistence_helpers import use_home

_SEA_PATH = Path(autorouter_sea.__file__).resolve()
_TOOL_NAMES = {
    "model_menu",
    "pick_model",
    "estimate_cost",
    "observed_call_costs",
    "log_decision",
}


def test_sea_methods_follow_the_contract() -> None:
    """The methods pin the run: added protocol, picker entry, five tools, run_parallel off."""
    sea = AutorouterSea()
    assert sea.system_prompt("ASSEMBLED") == "ASSEMBLED\n\n" + autorouter_sea.SYSTEM_PROMPT
    prompt = autorouter_sea.SYSTEM_PROMPT
    assert prompt.startswith("## Model routing protocol (autorouter)")
    assert sea.register_as_model() is True
    assert "/autorouter <task>" in sea.description()
    flat = " ".join(prompt.split())
    for phrase in (
        "cost per accepted task",
        "`decide`",
        "`pick_model(tier, tokens_in, tokens_out, exclude)`",
        "`run_agent(task=..., model=<picked>)`, one call per unit",
        "`set_model` only at a phase boundary",
        "`log_decision(unit, tier, model, reason, outcome)`",
        "`observed_call_costs(days, model)`",
        "One short clause per cell (cut at 120 characters)",
        "Never downgrade a model the user named explicitly.",
    ):
        assert phrase in flat, phrase
    # The protocol goes into every request of every routed task: about 1,000
    # tokens of protocol text plus at most EVIDENCE_MAX_CHARS of evidence.
    protocol = prompt.replace(tier_routing.observed_evidence(), "")
    assert len(protocol) <= 5_000, len(protocol)
    assert len(prompt) <= 5_000 + tier_routing.EVIDENCE_MAX_CHARS + len(
        tier_routing.EVIDENCE_CUT
    )
    assert [tool.__name__ for tool in sea.tools([print])][0] == "print"
    assert {tool.__name__ for tool in sea.tools([])} == _TOOL_NAMES
    assert sea.settings({}) == {
        "model": autorouter_sea.ROUTER_MODEL,
        "auto_classify": False,
        "use_web_tools": True,
        "use_memory": True,
    }
    # The SEA's keys win over what the caller declared below it.
    assert sea.settings({"model": "x", "max_budget": 3.0}) == {
        "max_budget": 3.0,
        **sea.settings({}),
    }
    # A ``BaseSea`` (which lays no defaults): the resolved settings are the
    # four keys above, so the caller's budget and tool profile win.  The
    # protocol is ADDED to the default prompt, never a replacement.
    assert isinstance(sea, BaseSea) and not isinstance(sea, WorkerSea)
    assert (
        sea_commands.base_settings([sea])
        == resolve_settings(sea.settings({}))
        == (sea.settings({}))
    )
    assert_no_removed_getters(autorouter_sea)


def test_agent_file_loader_stages_the_sea_tools() -> None:
    """The daemon-side loader applies the settings and stages the prompt and tools hooks."""
    cmd: dict[str, Any] = {
        "seaPath": str(_SEA_PATH),
        "toolProfile": "full",
        "model": "x",
        "appendToSystemPrompt": "CALLER TEXT",
    }
    overridden = apply_sea(cmd)
    # The hooks are written on every run, so the set lists the settings only.
    assert overridden == {
        "model",
        "classifyTasks",
        "useWebTools",
        "useMemory",
    }
    # The caller's suffix stays on the wire; the hook appends the protocol
    # to whatever prompt the run assembles (default + that suffix).
    assert cmd["appendToSystemPrompt"] == "CALLER TEXT"
    assert cmd["systemPromptHook"]("BASE\n\nCALLER TEXT") == (
        "BASE\n\nCALLER TEXT\n\n" + autorouter_sea.SYSTEM_PROMPT
    )
    assert "systemPrompt" not in cmd
    assert cmd["model"] == autorouter_sea.ROUTER_MODEL
    assert "toolsFile" not in cmd and "tools" not in cmd
    # ``tools()``: the router's tools come on top of the basic toolset;
    # only a ``none`` tool profile removes it, and nothing stages
    # ``appendBasicTools`` any more.
    assert "appendBasicTools" not in cmd
    assert "isParallel" not in cmd
    assert cmd["classifyTasks"] is False and cmd["useWebTools"] is True
    assert cmd["useMemory"] is True
    assert cmd["toolProfile"] == "full"
    assert {tool.__name__ for tool in cmd["toolsHook"]([])} == _TOOL_NAMES


def test_candidates_are_one_list_tiered_by_catalog_cost() -> None:
    """One list of distinct catalog models; each model's tier is its reference-unit cost band."""
    assert tier_routing.TIER_NAMES == ("small", "medium", "frontier")
    models = [model for model, _ in autorouter_sea.MODELS]
    assert len(models) == len(set(models))
    for model, note in autorouter_sea.MODELS:
        assert model in MODEL_INFO, f"{model} is not in the model catalog"
        assert note
        info = MODEL_INFO[model]
        usd = round(info.input_price_per_1M * 0.2 + info.output_price_per_1M * 0.02, 4)
        tier = tier_routing.model_tier(model)
        assert usd <= tier_routing.TIER_MAX_USD[tier], (model, tier)
        cheaper = tier_routing.TIER_NAMES[: tier_routing.TIER_NAMES.index(tier)]
        assert all(usd > tier_routing.TIER_MAX_USD[t] for t in cheaper), (model, tier)
    assert tier_routing.model_tier("no-such-model") == ""
    tiers = tier_routing.tiers_by_cost(autorouter_sea.MODELS + (("no-such-model", "x"),))
    assert tuple(tiers) == tier_routing.TIER_NAMES
    assert all(tiers.values())
    # Every priced candidate lands in exactly one tier, in list order; the unpriced in none.
    assert sorted(m for c in tiers.values() for m, _ in c) == sorted(models)
    for candidates in tiers.values():
        assert list(candidates) == [c for c in autorouter_sea.MODELS if c in candidates]
    # Cost, not a hand-made table, decides: the cheapest flash model is small, Opus frontier.
    assert tier_routing.model_tier("openrouter/deepseek/deepseek-v4.1-flash") == "small"
    assert tier_routing.model_tier("openrouter/anthropic/claude-opus-5.5-max") == "frontier"
    # Every model the autorouter names is an OpenRouter one, so one OpenRouter key runs it.
    named = [m for m, _ in autorouter_sea.MODELS]
    named += [autorouter_sea.ROUTER_MODEL]
    assert all(m.startswith("openrouter/") and m in MODEL_INFO for m in named), named


def test_model_menu_prices_every_candidate_from_the_catalog() -> None:
    """The menu lists each tier in order with catalog prices, cost estimate and availability."""
    tokens_in, tokens_out = 1_000_000, 100_000
    menu = json.loads(autorouter_sea.ROUTER.model_menu(tokens_in, tokens_out))
    available = set(get_available_models())
    assert list(menu) == list(tier_routing.TIER_NAMES)
    tiers = tier_routing.tiers_by_cost(autorouter_sea.MODELS)
    for tier, records in menu.items():
        assert [r["model"] for r in records] == [m for m, _ in tiers[tier]]
        for record, (model, note) in zip(records, tiers[tier], strict=True):
            info = MODEL_INFO[model]
            assert record["input_per_1M"] == info.input_price_per_1M
            assert record["output_per_1M"] == info.output_price_per_1M
            assert record["estimated_usd"] == round(
                info.input_price_per_1M + info.output_price_per_1M / 10, 4
            )
            assert record["runnable"] is (model in available)
            assert record["note"] == note
    # Defaults: 200k prompt + 20k completion tokens per unit.
    default = json.loads(autorouter_sea.ROUTER.model_menu())["small"][0]
    info = MODEL_INFO[default["model"]]
    assert default["estimated_usd"] == round(
        info.input_price_per_1M * 0.2 + info.output_price_per_1M * 0.02, 4
    )


def test_pick_model_returns_the_first_runnable_candidate_and_honours_exclude() -> None:
    """The pick is the first configured candidate; excluded models are skipped in order.

    A tier with no configured provider credential yields the "no runnable
    model" error instead; the unknown-tier error never depends on credentials.
    """
    assert autorouter_sea.ROUTER.pick_model("huge") == (
        "Error: unknown tier 'huge'; use one of small, medium, frontier."
    )
    for tier in tier_routing.TIER_NAMES:
        runnable = runnable_candidates(autorouter_sea.MODELS, tier)
        picked = autorouter_sea.ROUTER.pick_model(tier, 1_000_000, 100_000)
        if not runnable:
            assert picked.startswith(f"Error: no runnable model in tier {tier!r}"), picked
            continue
        pick = json.loads(picked)
        assert pick["model"] == runnable[0]
        assert pick["tier"] == tier
        assert "runnable" not in pick
        info = MODEL_INFO[runnable[0]]
        assert pick["estimated_usd"] == round(
            info.input_price_per_1M + info.output_price_per_1M / 10, 4
        )
        if len(runnable) > 1:
            second = json.loads(
                autorouter_sea.ROUTER.pick_model(tier, exclude=f"{runnable[0]}, other-model")
            )
            assert second["model"] == runnable[1]
        everyone = " ".join(runnable)
        message = autorouter_sea.ROUTER.pick_model(tier, exclude=everyone)
        assert message.startswith(f"Error: no runnable model in tier {tier!r}")
        assert everyone in message


def test_estimate_cost_uses_catalog_prices_and_rejects_unknown_models() -> None:
    """The estimate is (input price * tokens_in + output price * tokens_out) / 1M."""
    model = autorouter_sea.MODELS[0][0]
    info = MODEL_INFO[model]
    estimate = json.loads(tier_routing.estimate_cost(model, 2_000_000, 500_000))
    assert estimate == {
        "model": model,
        "input_per_1M": info.input_price_per_1M,
        "output_per_1M": info.output_price_per_1M,
        "estimated_usd": round(info.input_price_per_1M * 2 + info.output_price_per_1M * 0.5, 4),
    }
    assert tier_routing.estimate_cost("no-such-model") == (
        "Error: unknown model 'no-such-model'; it is not in the local model catalog."
    )


def test_observed_call_costs_reads_a_history_whose_path_has_uri_syntax(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``#``, ``?`` and ``%41`` in the KISS home are path characters, not URI syntax.

    Both routers read the one database read-only: a ``#`` in its path must
    not cut the path (and the ``mode=ro``) off, which opened, and created,
    the file named by the part before it.  No file name of Windows holds
    a ``?``: the directory is named without one there.
    """
    home = tmp_path / "history#one" / ("ab%41" if sys.platform == "win32" else "a?b%41")
    home.mkdir(parents=True)
    monkeypatch.setenv("KISS_HOME", str(home))
    db = sqlite3.connect(home / "history.db")
    db.execute("CREATE TABLE task_history (id TEXT, timestamp REAL)")
    db.execute("CREATE TABLE events (task_id TEXT, event_json TEXT)")
    db.execute("INSERT INTO task_history VALUES ('t1', ?)", (time.time(),))
    event = {"type": "llm_call", "model": "m1", "cost": 0.5, "input_tokens": 10}
    db.execute("INSERT INTO events VALUES ('t1', ?)", (json.dumps(event),))
    db.commit()
    db.close()
    report = json.loads(tier_routing.observed_call_costs())
    assert [(r["model"], r["calls"], r["total_usd"]) for r in report] == [("m1", 1, 0.5)]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["history#one"]
    assert sorted(p.name for p in home.iterdir()) == ["history.db"]


def test_observed_evidence_cuts_an_over_long_file_at_a_line_break(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file over the cap is cut at the last line break within the cap, plus the marker.

    A line break right at the cap keeps the line it ends (the cap counts the
    text, not the break); a first line longer than the cap is cut mid-line,
    the only case with no break to cut at; a file at the cap is kept whole.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    cap, cut = tier_routing.EVIDENCE_MAX_CHARS, tier_routing.EVIDENCE_CUT
    evidence = tmp_path / "AUTOROUTER.md"
    lines = ["x" * 49] * 49 + ["Y" * 50]  # 49 * 50 + 50 = 2,500 chars, break at index 2,500
    evidence.write_text("\n".join(lines) + "\nTAIL\n", encoding="utf-8")
    assert tier_routing.observed_evidence() == "\n".join(lines) + f"\n\n{cut}"
    evidence.write_text("\n".join(lines) + "Z\nTAIL\n", encoding="utf-8")  # last line 51 wide
    assert tier_routing.observed_evidence() == "\n".join(lines[:-1]) + f"\n\n{cut}"
    evidence.write_text("X" * (cap + 1) + "\nTAIL\n", encoding="utf-8")
    assert tier_routing.observed_evidence() == "X" * cap + f"\n\n{cut}"
    evidence.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert tier_routing.observed_evidence() == "\n".join(lines)
    evidence.write_text(" \n", encoding="utf-8")
    assert tier_routing.observed_evidence() == tier_routing.NO_EVIDENCE
    evidence.unlink()
    assert tier_routing.observed_evidence() == tier_routing.NO_EVIDENCE


def _read_evidence(reads: list[str]) -> None:
    """Thread body: record what ``observed_evidence`` returns."""
    reads.append(tier_routing.observed_evidence())


def test_observed_evidence_of_a_note_that_cannot_be_read_is_no_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A note that is not UTF-8 failed the import of the SEA (``UnicodeDecodeError``), and a
    named pipe in its place held that import until the pipe had a writer."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    evidence = tmp_path / "AUTOROUTER.md"
    evidence.write_bytes("- caf\xe9\n".encode("latin-1"))
    assert tier_routing.observed_evidence() == tier_routing.NO_EVIDENCE
    evidence.unlink()
    evidence.mkdir()
    assert tier_routing.observed_evidence() == tier_routing.NO_EVIDENCE
    if hasattr(os, "mkfifo"):
        evidence.rmdir()
        os.mkfifo(evidence)
        reads: list[str] = []
        reader = threading.Thread(target=_read_evidence, args=(reads,), daemon=True)
        reader.start()
        reader.join(5)
        assert reads == [tier_routing.NO_EVIDENCE], "the read waits for a writer of the pipe"


def test_observed_evidence_waits_for_a_writer_of_the_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The evidence is read under the note's lock, which a notes sync holds while it rewrites
    the note in place: such a note was read between the writer's write and its truncate."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    evidence = tmp_path / "AUTOROUTER.md"
    evidence.write_text("- old evidence, a longer line\n", encoding="utf-8")
    reads: list[str] = []
    reader = threading.Thread(target=_read_evidence, args=(reads,), daemon=True)
    with open(evidence, "r+", encoding="utf-8") as note:
        lock_note(note)
        note.write("- new\n")
        note.flush()  # on disk: the new line, then the rest of the old one
        reader.start()
        reader.join(0.5)
        waited = reader.is_alive()
        note.truncate()
    reader.join(5)
    assert waited and reads == ["- new"]


def test_log_decision_writes_a_table_in_the_kiss_home_with_a_dash_task_id_outside_a_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ledger is ``$KISS_HOME/MODEL_DECISIONS.md``; rows append; no task means ``-``.

    The KISS home is pointed at a fresh directory that does not exist yet,
    so the test also covers the directory creation and the header write.
    ``chdir`` into another directory proves the path no longer depends on
    the current directory.
    """
    home = tmp_path / "home"
    monkeypatch.setenv("KISS_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    ledger = home / "MODEL_DECISIONS.md"
    assert tier_routing.ledger_path() == ledger
    assert (
        tier_routing.log_decision("read logs", "small", "gpt-6-luna", "tier=small 0.9")
        == f"logged to {ledger}"
    )
    assert (
        tier_routing.log_decision(
            "fix | bug\nin parser",
            "medium",
            "gemini-3.8-flash",
            "escalated from small",
            "tests pass",
        )
        == f"logged to {ledger}"
    )
    lines = ledger.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# Model routing decisions"
    assert lines[2] == "| time (UTC) | task_id | unit | tier | model | reason | outcome |"
    assert lines[3] == "|---|---|---|---|---|---|---|"
    assert lines[4].endswith("| - | read logs | small | gpt-6-luna | tier=small 0.9 | pending |")
    assert lines[5].endswith(
        "| - | fix / bug in parser | medium | gemini-3.8-flash "
        "| escalated from small | tests pass |"
    )
    assert len(lines) == 6
    assert not (tmp_path / "tmp").exists()
    assert tier_routing.log_decision("x", "huge", "m", "r") == (
        "Error: unknown tier 'huge'; use one of small, medium, frontier."
    )
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 6
    # A paragraph in a cell is cut at the cell cap so the row stays terse.
    words = " ".join(f"w{i}" for i in range(60))  # 229 chars
    assert tier_routing.log_decision(words, "frontier", "m", words, words).startswith("logged")
    row = ledger.read_text(encoding="utf-8").splitlines()[-1]
    cells = row.strip("| ").split(" | ")
    cut = words[:117].rstrip() + "..."
    assert cells[2:] == [cut, "frontier", "m", cut, cut] and len(cut) <= 120
    exact = "x" * tier_routing.CELL_MAX_CHARS
    tier_routing.log_decision(exact, "small", "m", "r")
    assert f"| {exact} | small |" in ledger.read_text(encoding="utf-8").splitlines()[-1]


def test_agent_run_offers_routing_and_dispatch_tools_and_logs_with_the_task_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the SEA's configuration the model gets the four tools plus dispatch tools.

    The scripted model picks a medium model, logs the decision and finishes
    with the pick.  The test checks the tool schemas offered on every step
    (routing tools, ``run_agent``/``run_parallel``/``set_model``/``Bash``
    present, browser and memory tools too), the system prompt, the real
    pick — or the real "no runnable model" error on an installation without
    a medium-tier credential — in the tool-result message, and that the
    ledger row landed in ``$KISS_HOME/MODEL_DECISIONS.md`` (not under the
    task's work directory) stamped with the task's persisted id, found
    through the agent registry because the task thread is registered.
    """
    home = tmp_path / "home"
    monkeypatch.setenv("KISS_HOME", str(home))
    medium = tier_routing.tiers_by_cost(autorouter_sea.MODELS)["medium"]
    runnable = runnable_candidates(autorouter_sea.MODELS, "medium")
    model = runnable[0] if runnable else medium[0][0]
    run = sea_commands.evaluate_sea([AutorouterSea()], "add a --json flag to the export command")
    script = [
        tool_call_body("pick_model", {"tier": "medium"}, prompt_tokens=500),
        tool_call_body(
            "log_decision",
            {
                "unit": "implement flag",
                "tier": "medium",
                "model": model,
                "reason": "tier=medium 0.8",
            },
            prompt_tokens=600,
        ),
        finish_body(f"<p>routed to {model}</p>", prompt_tokens=700),
    ]
    agent = ChatSorcarAgent("autorouter-sea-test")
    with registered(agent, "autorouter-sea-test"):
        parsed, agentic = run_sea(run, script, tmp_path, max_steps=5, agent=agent)
    assert parsed["success"] is True
    assert model in parsed["summary"]

    assert len(agentic) == 3
    for request in agentic:
        names = tool_names(request)
        assert _TOOL_NAMES <= names, names
        assert {
            "run_agent",
            "run_parallel",
            "set_model",
            "Bash",
            "run_commands_parallel",
            "finish",
        } <= names, names
        assert {"go_to_url", "click", "screenshot", "memory_search"} <= names, names
        system = system_message(request)
        assert autorouter_sea.SYSTEM_PROMPT in system, system[:200]
        assert system.startswith("<identity>"), system[:200]
    # Step 2 carries the real pick; step 3 carries the ledger path.
    pick_result = tool_results(agentic[1])
    assert len(pick_result) == 1, agentic[1]["messages"]
    pick_text = tool_result_text(pick_result[0])
    if runnable:
        assert json.loads(pick_text)["model"] == model
    else:
        assert pick_text.startswith("Error: no runnable model in tier 'medium'")
    ledger = home / "MODEL_DECISIONS.md"
    log_result = tool_results(agentic[2])
    assert tool_result_text(log_result[-1]) == f"logged to {ledger}"
    task_id = agent.last_task_id
    assert task_id
    rows = ledger.read_text(encoding="utf-8").splitlines()
    assert rows[-1].endswith(
        f"| {task_id} | implement flag | medium | {model} | tier=medium 0.8 | pending |"
    )
    assert not (tmp_path / "tmp" / "MODEL_DECISIONS.md").exists()


def test_hook_thread_that_cannot_start_is_logged_and_the_caller_goes_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reset_registry: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With the process out of threads, ``run_picked_hook`` logs a warning instead of raising."""
    if not thread_start_can_be_starved():
        pytest.skip("RLIMIT_NPROC does not starve Thread.start here (Windows or root)")
    use_home(monkeypatch, tmp_path / "home")
    with nproc_limit_lowered_to_one(), caplog.at_level("WARNING", logger="kiss.sea_commands"):
        sea_commands.run_picked_hook("autorouter", str(tmp_path))
    assert any("on_picked_as_model() not run" in r.getMessage() for r in caplog.records)
    assert load_jobs() == []
