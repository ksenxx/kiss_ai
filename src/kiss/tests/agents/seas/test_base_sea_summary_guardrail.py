# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The root layer's ``summary`` cadence guardrail (``base_sea.py``).

A run that has the ``summary`` tool must call it at every 10th step:
from such a step on, every other tool call (``finish`` excepted) still
runs, but its result ends with ``SUMMARY_DUE_NOTE`` until ``summary``
runs.  The step is the one the tool-result footer prints, so the rule
the model reads and the one the gate applies are the same count, and a
continuation session restarts both.  The tests drive a real
:class:`ChatSorcarAgent` against the scripted local model with the
hooks :func:`evaluate_sea` stages for the bare base, exactly as the
daemon wires them.

With the settings panel's "Show/hide summaries" off the run has no
``summary`` tool, so it owes none, and the reminders the bundled SEAs
add to the prompt are left out of it.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, cast

import pytest

from kiss.agents.seas.base.base_sea import (
    SUMMARY_DUE_NOTE,
    SUMMARY_EVERY_STEPS,
    BaseSea,
)
from kiss.agents.seas.bestrouter import bestrouter_sea
from kiss.agents.seas.git_extract_knowledge import git_extract_knowledge_sea
from kiss.agents.seas.merge import merge_sea
from kiss.agents.sorcar import persistence
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.sea_commands import evaluate_sea
from kiss.agents.sorcar.useful_tools import UsefulTools
from kiss.core.config import DEFAULT_CONFIG
from kiss.core.kiss_agent import KISSAgent
from kiss.core.llm_reply import LLMReply
from kiss.core.models.codex_model import CodexModel
from kiss.tests.agents.seas.conftest import init_repo, run_sea
from kiss.tests.agents.seas.sea_contract import (
    system_message,
    tool_names,
    tool_result_text,
    tool_results,
)
from kiss.tests.agents.sorcar.local_model_server import (
    finish_body,
    text_body,
    tool_call_body,
    tool_calls_body,
)


def _bash(step: int) -> bytes:
    return tool_call_body(
        "Bash", {"command": f"echo step-{step}", "description": f"step {step}"},
        prompt_tokens=500 + step,
    )


def _run(tmp_path: Path, script: list[bytes], tool_profile: str) -> tuple[Any, list[dict]]:
    run = evaluate_sea([BaseSea()], "count to twelve with Bash")
    return run_sea(run, script, tmp_path, max_steps=20, tool_profile=tool_profile)


@pytest.mark.parametrize("report", ["missing", "reply", "description", "summary"])
def test_first_result_asks_once_for_a_missing_plan(tmp_path: Path, report: str) -> None:
    """A tool-only task gets one reminder, unless it reported anywhere in its first turn."""
    calls: list[tuple[str, dict[str, Any]]] = [
        ("Bash", {"command": "echo first", "description": "Inspect inputs"}),
        ("Bash", {"command": "echo second", "description": "Check results"}),
    ]
    if report == "description":
        calls[1][1]["description"] = "Rounds left: 0. Check results"
    if report == "summary":
        calls.append(("summary", {"description": "Started", "rounds_left": 2}))
    first = tool_calls_body(calls, 500, text="Rounds left: 1." if report == "reply" else "")
    profile = "shell+control" if report == "summary" else "bash"
    parsed, requests = _run(tmp_path, [first, _bash(3), finish_body("done", 700)], profile)
    assert parsed["success"] and len(requests) == 3
    results = tool_results(requests[-1])
    assert "first" in results[0] and "second" in results[1] and "step-3" in results[-1]
    assert ("Rounds left: N." in results[0]) == (report == "missing")
    assert tool_result_text(results[0]).strip() == "first"
    assert all("Rounds left: N." not in result for result in results[1:])


@pytest.mark.parametrize("reported", [False, True])
def test_native_plan_is_checked_after_the_whole_codex_turn(tmp_path: Path, reported: bool) -> None:
    """Native calls run before the reply. Only the existing continuation has its usage line."""
    sea = BaseSea()
    agent = KISSAgent("native plan")
    agent._reset("codex/gpt-5.5", True, 10, 1.0, None, verbose=False)
    agent.tool_call_hook = sea.tool_call_hook
    agent.llm_response_hook = sea.llm_response_hook
    agent._setup_tools(sea.tools([UsefulTools(work_dir=str(tmp_path)).Bash]))
    model = agent.model
    assert isinstance(model, CodexModel)
    model.initialize("Inspect inputs")
    agent.step_count = 1
    with agent._native_tools_exposed():
        bridge = model._tool_bridge
        assert bridge is not None
        for description in ("Inspect", "Rounds left: 0. Check" if reported else "Check"):
            args = {"command": "printf native", "description": description}
            result = bridge._server.serve_call({"name": "Bash", "arguments": args})
            assert result == {"text": "native"}
    assert agent._act_on_reply(agent._native_turn, [], "", 0, []) is None
    model.conversation[1:] = sea.llm_call_hook(model.conversation[1:])
    prompt = model._build_prompt()
    assert prompt.count("Rounds left: N.") == int(not reported)
    assert "Rounds left: N." not in prompt.split("Steps: 1/")[0]


def test_plan_reminder_waits_for_a_result_after_a_text_only_reply(tmp_path: Path) -> None:
    """Leave the loop's retry message alone until there is an actual tool result."""
    script = [text_body("Reading the inputs."), _bash(2), finish_body("done")]
    parsed, requests = _run(tmp_path, script, "bash")
    assert parsed["success"] and len(requests) == 3
    assert "Rounds left: N." not in requests[1]["messages"][-1]["content"]
    (result,) = tool_results(requests[-1])
    assert "Rounds left: N." in result and "step-2" in tool_result_text(result)


def test_refused_first_call_keeps_the_plan_reminder_in_its_footer(tmp_path: Path) -> None:
    """A refusal replaces the tool's output, not the reminder on the next request."""
    init_repo(tmp_path)
    path = tmp_path / "example.txt"
    first = tool_call_body("Write", {"file_path": str(path), "content": "test"}, prompt_tokens=500)
    parsed, requests = _run(tmp_path, [first, _bash(2), finish_body("done")], "shell+edit")
    assert parsed["success"] and len(requests) == 3 and not path.exists()
    refused, following = tool_results(requests[-1])
    assert "REFUSED: the Write call" in tool_result_text(refused)
    assert "Rounds left: N." in refused and "Rounds left: N." not in tool_result_text(refused)
    assert "Rounds left: N." not in following


def test_tenth_step_tool_call_runs_and_asks_for_the_summary(tmp_path: Path) -> None:
    """Steps 1-9 run Bash plain; step 10's Bash runs with the note; summary clears it.

    The model that misses the summary at step 10 is not sent back a
    step: the Bash ran (``step-10`` is in its result) and the note tells
    it to summarise next.  Step 11 ignores the note too, so its result
    carries the note again; the summary at step 12 clears the debt and
    step 13's Bash is plain.
    """
    script = [_bash(step) for step in range(1, 12)]
    script.append(tool_call_body("summary", {"description": "- ten steps"}, prompt_tokens=700))
    script.append(_bash(13))
    script.append(finish_body("<p>done</p>", prompt_tokens=900))
    parsed, requests = _run(tmp_path, script, "shell+control")
    assert parsed["success"] is True
    results = tool_results(requests[-1])
    assert len(results) == 13, results
    note = SUMMARY_DUE_NOTE.format(every=SUMMARY_EVERY_STEPS).strip()
    for step in range(9):
        assert f"step-{step + 1}" in results[step], results[step]
        assert "A summary is due" not in results[step], results[step]
    assert "step-10" in results[9] and note in results[9], results[9]
    assert "REFUSED" not in results[9], results[9]
    assert "step-11" in results[10] and note in results[10], results[10]
    assert "A summary is due" not in results[11], results[11]  # the summary's own result
    assert "step-13" in results[12] and "A summary is due" not in results[12], results[12]


def test_finish_is_allowed_on_a_tenth_step(tmp_path: Path) -> None:
    """A run that finishes at step 10 is not held up by the owed summary."""
    script = [_bash(step) for step in range(1, 10)]
    script.append(finish_body("<p>finished at ten</p>", prompt_tokens=900))
    parsed, requests = _run(tmp_path, script, "shell+control")
    assert parsed["success"] is True
    assert "finished at ten" in parsed["summary"]
    assert len(requests) == 10


def test_without_the_summary_tool_nothing_is_refused(tmp_path: Path) -> None:
    """A bash-only run has no summary tool, so its tenth step runs like any other."""
    script = [_bash(step) for step in range(1, 12)]
    script.append(finish_body("<p>done</p>", prompt_tokens=900))
    parsed, requests = _run(tmp_path, script, "bash")
    assert parsed["success"] is True
    results = tool_results(requests[-1])
    assert len(results) == 11, results
    assert "step-10" in results[9], results[9]
    assert not [r for r in results if "A summary is due" in r], results


def test_a_second_run_on_the_same_hooks_starts_its_count_afresh(tmp_path: Path) -> None:
    """The daemon runs the ``<task>`` blocks of one prompt on the same hooks, one after another.

    Nine steps of the first task must not make the second task's first
    tool call a "tenth step", and a summary owed when the first task
    finished is not carried over either.
    """
    run = evaluate_sea([BaseSea()], "two tasks")
    first = [_bash(step) for step in range(1, 10)]
    first.append(finish_body("<p>first</p>", prompt_tokens=900))
    second = [_bash(step) for step in range(1, 3)]
    second.append(finish_body("<p>second</p>", prompt_tokens=900))
    results = []
    for script in (first, second):
        _, requests = run_sea(run, script, tmp_path, max_steps=20, tool_profile="shell+control")
        results.append(tool_results(requests[-1]))
    assert len(results[0]) == 9 and "step-9" in results[0][8], results[0]
    assert len(results[1]) == 2, results[1]
    assert "step-1" in results[1][0] and "step-2" in results[1][1], results[1]
    assert not [r for r in results[1] if "A summary is due" in r], results[1]


class _RestatingSea(BaseSea):
    """Adds the prompts of the bundled SEAs that restate the cadence, as each of them does."""

    def system_prompt(self, system_prompt: str) -> str:
        """Append the three prompts to *system_prompt*."""
        return super().system_prompt(system_prompt) + "".join(
            module.SYSTEM_PROMPT
            for module in (bestrouter_sea, merge_sea, git_extract_knowledge_sea)
        )


def test_summaries_off_leaves_no_tool_no_reminder_and_no_debt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off, a twelve-step run under a SEA that restates the rule is never asked for a summary.

    On, the same SEA's prompt names the tool in each of the four
    reminders its three prompts hold (five times in all); off, none names
    it, the reminders' neighbours are still there, no request offers the
    tool and no tool result carries the note of the root layer.  The run's
    settings event records that it was made without summaries (what a
    reader of the history checks before it reports one as missing).
    """
    named = re.compile(r"`summary(?:\(\.\.\.\))?`")
    run = evaluate_sea([_RestatingSea()], "count to twelve with Bash")
    _, requests = run_sea(
        run, [finish_body("<p>on</p>", prompt_tokens=900)], tmp_path, tool_profile="shell+control",
    )
    assert "summary" in tool_names(requests[0])
    assert len(named.findall(system_message(requests[0]))) >= 5

    monkeypatch.setattr(DEFAULT_CONFIG, "summaries", False)
    script = [_bash(step) for step in range(1, 13)]
    script.append(finish_body("<p>done</p>", prompt_tokens=900))
    agent = ChatSorcarAgent("summaries-off")
    parsed, requests = run_sea(
        run, script, tmp_path, agent=agent, max_steps=20, tool_profile="shell+control",
    )
    assert parsed["success"] is True
    assert not [r for r in requests if "summary" in tool_names(r)]
    system = system_message(requests[0])
    assert not named.search(system)
    assert "`<scratch dir>/` files before composing." in system  # bestrouter's rule before its own
    # git_extract_knowledge's rule after its own
    assert "- The final `finish` summary is HTML" in system
    results = tool_results(requests[-1])
    assert len(results) == 12 and "step-12" in results[11], results
    assert not [r for r in results if "A summary is due" in r], results
    session = persistence._load_chat_events_by_task_id(agent.last_task_id)
    assert session is not None
    events = cast(list[dict[str, Any]], session["events"])
    settings = [e["settings"] for e in events if e["type"] == "task_settings"]
    assert len(settings) == 1 and settings[0]["summaries"] is False, settings


def summary(description: str) -> str:
    """Stand-in ``summary`` tool for the hooks, which find it by name."""
    return description


def _reply(step: int) -> LLMReply:
    return LLMReply("", [{"name": "Bash", "arguments": {}}], step=step)


def test_the_summary_comes_due_again_at_step_twenty() -> None:
    """The debt recurs at every multiple of 10: after step 10's summary, step 20 owes one.

    Driven through the hooks :func:`evaluate_sea` stages, with the
    replies' steps as the agent reports them; the first ten steps (no
    summary tool, steps 1-9, ``finish`` exempt) are pinned by
    ``tests/server/test_base_sea_root_layer.py``.
    """
    run = evaluate_sea([BaseSea()], "t")
    run.tools_hook([_bash, summary])
    for step in range(1, SUMMARY_EVERY_STEPS + 1):
        run.llm_response_hook(_reply(step))
    assert run.tool_call_hook("summary", {"description": "x"}).allowed
    for step in range(SUMMARY_EVERY_STEPS + 1, 2 * SUMMARY_EVERY_STEPS + 1):
        run.llm_response_hook(_reply(step))
    noted = run.tool_call_hook("Read", {"file_path": "/x"})
    assert noted.allowed and noted.text == SUMMARY_DUE_NOTE.format(every=SUMMARY_EVERY_STEPS)
    assert run.tool_call_hook("summary", {"description": "y"}).allowed
    assert run.tool_call_hook("Read", {"file_path": "/x"}).text == ""


def test_a_continuation_session_restarts_the_count_and_drops_the_old_debt() -> None:
    """A new session's footer starts at 1 again; a summary owed by the old session is not carried.

    The 2026-11-01 audit found 158 of 159 cadence refusals of one task
    fell on steps whose footer did not end in 9: the gate counted the
    whole run while the footer restarted with each continuation.
    """
    run = evaluate_sea([BaseSea()], "t")
    run.tools_hook([_bash, summary])
    for step in range(1, 11):
        run.llm_response_hook(_reply(step))
    assert "A summary is due" in run.tool_call_hook("Bash", {"command": "ls"}).text
    # The next session: its first reply is step 1 of a fresh footer.
    run.llm_response_hook(_reply(1))
    assert run.tool_call_hook("Bash", {"command": "ls"}).text == ""
    for step in range(2, 10):
        run.llm_response_hook(_reply(step))
        assert run.tool_call_hook("Bash", {"command": "ls"}).text == ""
    run.llm_response_hook(_reply(10))
    assert "A summary is due" in run.tool_call_hook("Bash", {"command": "ls"}).text
