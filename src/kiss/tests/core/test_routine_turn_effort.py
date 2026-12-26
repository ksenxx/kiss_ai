# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the routine-turn effort override (P14 of the 2026-10-24 audit).

With ``DEFAULT_CONFIG.routine_turn_effort`` set, the model call that
follows a ``summary`` / memory tool, a refused call, a ``bash_job`` /
``agent_job`` wait or an unchanged ``Read`` is sent at that effort and
marked ``routine`` on its ``llm_call`` event; every other call keeps
the model's own effort.  The scripted Anthropic server records the
``output_config.effort`` of each request.
"""

from __future__ import annotations

from typing import Any

import pytest

from kiss.core.config import DEFAULT_CONFIG
from kiss.core.kiss_agent import KISSAgent, is_routine_turn
from kiss.core.kiss_error import StepLimitExceededError
from kiss.core.models.model_families import same_model_and_effort
from kiss.core.printer import Printer
from kiss.core.tool_verdict import ALLOW, Verdict, refuse
from kiss.tests.core import local_anthropic_server as anthropic_server
from kiss.tests.core.models.test_bedrock_claude import _OPUS, _bedrock_server, _set_aws
from kiss.tests.core.test_failover_other_family_2026_10_31 import CapturePrinter


def summary(description: str) -> str:
    """Record a progress summary.

    Args:
        description: The summary text.
    """
    return "ok"


def note(text: str) -> str:
    """Record a note.

    Args:
        text: The note.
    """
    return "noted " + text


def test_is_routine_turn_rules() -> None:
    assert is_routine_turn("Bash", {}, "x", refused=True)
    assert is_routine_turn("summary", {"description": "d"}, "ok", refused=False)
    assert is_routine_turn("memory_search", {"query": "q"}, "hits", refused=False)
    # A wait that timed out with the job still running is a polling turn; one that
    # returned the finished job's result is real work (the model must read it).
    running = "Job j: running (pid 42, 60s)\nlog tail:\n..."
    wait, tail = {"job_id": "j", "action": "wait"}, {"job_id": "j", "action": "tail"}
    assert is_routine_turn("bash_job", wait, running, refused=False)
    assert is_routine_turn(
        "agent_job", wait, "The reviewer agent task is still running after 60s as job j.",
        refused=False,
    )
    assert not is_routine_turn("bash_job", wait, "Job j: exited with code 0\ndone", refused=False)
    # Only the status line counts: a finished job's log may say "still running".
    finished = "Job j: exited with code 0\nserver still running (pid 7) when the test ended"
    assert not is_routine_turn("bash_job", wait, finished, refused=False)
    assert not is_routine_turn("bash_job", tail, running, refused=False)
    assert is_routine_turn(
        "Read", {"file_path": "f"}, "f: content is already in your context above.", refused=False
    )
    assert not is_routine_turn("Read", {"file_path": "f"}, "1: line", refused=False)
    assert not is_routine_turn("Bash", {"command": "ls"}, "a b", refused=False)


def _run(
    monkeypatch: pytest.MonkeyPatch, url: str, script_len: int, printer: Printer,
    model_config: dict[str, Any] | None = None, model_name: str = anthropic_server.MODEL,
) -> KISSAgent:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
    agent = KISSAgent("routine-effort-test")
    agent.run(
        model_name=model_name,
        prompt_template="Summarize, then take notes, then finish.",
        tools=[summary, note],
        max_steps=script_len + 2,
        max_budget=50.0,
        verbose=False,
        printer=printer,
        tool_call_hook=_refuse_secret_notes,
        model_config=model_config,
    )
    return agent


def _refuse_secret_notes(name: str, args: dict[str, Any]) -> Verdict:
    """Refuse ``note(text="secret")``; allow everything else."""
    if name == "note" and args.get("text") == "secret":
        return refuse("REFUSED: no notes about secrets")
    return ALLOW


_SCRIPT = [
    anthropic_server.tool_use_message("summary", {"description": "- started"}, 1000, "toolu_1"),
    anthropic_server.tool_use_message("note", {"text": "plain"}, 1100, "toolu_2"),
    anthropic_server.tool_use_message("note", {"text": "secret"}, 1200, "toolu_3"),
    anthropic_server.tool_use_message("finish", {"result": "<p>done</p>"}, 1300, "toolu_4"),
]


def test_routine_turns_run_at_the_configured_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DEFAULT_CONFIG, "routine_turn_effort", "low")
    printer = CapturePrinter()
    with anthropic_server.serve(_SCRIPT) as (url, requests):
        agent = _run(monkeypatch, url, len(_SCRIPT), printer)
    steps = [r for r in requests if r.get("stream")]
    assert len(steps) == 4
    efforts = [r["output_config"]["effort"] for r in steps]
    # Step 2 follows the summary, step 4 the refused note; steps 1 and 3
    # (the first turn, the turn after a plain note) keep the model's own
    # effort, the catalog ``thinking`` level of the base entry.
    assert efforts == ["high", "low", "high", "low"]
    calls = [e for e in printer.events if e["type"] == "llm_call"]
    assert [(c["routine"], c["effort"], c["lowered"]) for c in calls] == [
        (False, "", False), (True, "low", True), (False, "", False), (True, "low", True),
    ]
    assert "reasoning_effort" not in agent.model.model_config, "the override was restored"


def test_a_routine_turn_resent_after_a_rate_limit_stays_lowered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit P185-4: the resend after a 429 back-off is the same routine request."""
    monkeypatch.setattr(DEFAULT_CONFIG, "routine_turn_effort", "low")
    limited = {"error": "Rate-limited upstream, retry shortly", "status": 429}
    # Two 429s: the SDK's own retry, then the loop's back-off and resend.
    script = [_SCRIPT[0], limited, limited, _SCRIPT[3]]
    printer = CapturePrinter()
    with anthropic_server.serve(script) as (url, requests):
        _run(monkeypatch, url, len(script), printer)
    steps = [r for r in requests if r.get("stream")]
    assert [r["output_config"]["effort"] for r in steps] == ["high", "low", "low", "low"]
    calls = [e for e in printer.events if e["type"] == "llm_call"]
    assert [(c["routine"], c["effort"], c["lowered"]) for c in calls] == [
        (False, "", False), (True, "low", True),
    ]


def test_no_override_without_the_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DEFAULT_CONFIG, "routine_turn_effort", "")
    printer = CapturePrinter()
    with anthropic_server.serve(_SCRIPT) as (url, requests):
        _run(monkeypatch, url, len(_SCRIPT), printer)
    steps = [r for r in requests if r.get("stream")]
    assert [r["output_config"]["effort"] for r in steps] == ["high"] * 4, steps
    calls = [e for e in printer.events if e["type"] == "llm_call"]
    # The routine turns are still marked, so cost_report can measure them.
    assert [c["routine"] for c in calls] == [False, True, False, True]
    assert all(c["effort"] == "" and not c["lowered"] for c in calls)


def test_run_effort_sets_every_turn_and_routine_effort_still_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configuration's ``run_effort`` (``/eta``'s ``low``) is the effort of every turn.

    A routine turn still runs at the routine effort, and the flag itself never reaches the
    provider: it is a framework flag, which the adapter strips.
    """
    monkeypatch.setattr(DEFAULT_CONFIG, "routine_turn_effort", "medium")
    printer = CapturePrinter()
    with anthropic_server.serve(_SCRIPT) as (url, requests):
        agent = _run(monkeypatch, url, len(_SCRIPT), printer, {"run_effort": "low"})
    steps = [r for r in requests if r.get("stream")]
    assert [r["output_config"]["effort"] for r in steps] == ["low", "medium", "low", "medium"]
    assert all("run_effort" not in str(r) for r in steps)
    calls = [e for e in printer.events if e["type"] == "llm_call"]
    assert [c["effort"] for c in calls] == ["low", "medium", "low", "medium"]
    assert agent.model.model_config == {"run_effort": "low"}, "each turn's override was restored"


@pytest.mark.parametrize(
    ("model_name", "model_config", "sent"),
    [
        (anthropic_server.MODEL, {"run_effort": "low"}, "low"),
        (anthropic_server.MODEL, {"run_effort": "low", "reasoning_effort": "max"}, "low"),
        ("claude-haiku-4-5", {"run_effort": "low"}, None),
    ],
)
def test_the_dispatch_check_reads_run_effort_as_the_turns_are_sent_it(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    model_config: dict[str, Any],
    sent: str | None,
) -> None:
    """A run at ``run_effort`` is the worker its requests ask for (audit 2026-12-20, F1).

    The sub-agent dispatch check did not read the key: a ``/eta`` run at
    ``low`` passed for its model at the catalog's level, so its ``-low``
    child was let through as another worker and its ``-high`` one
    refused.  ``run_effort`` outranks the configuration's own
    ``reasoning_effort``, and a model that takes no effort is sent none.
    """
    script = [anthropic_server.tool_use_message("finish", {"result": "<p>done</p>"}, 1000, "t1")]
    with anthropic_server.serve(script) as (url, requests):
        _run(monkeypatch, url, len(script), CapturePrinter(), model_config, model_name)
    [step] = [r for r in requests if r.get("stream")]
    assert step.get("output_config", {}).get("effort") == sent
    as_sent = {"reasoning_effort": sent} if sent else None
    assert same_model_and_effort(model_name, model_name, model_config, as_sent)
    # The name alone is that worker only where the run's effort changed nothing.
    assert same_model_and_effort(model_name, model_name, model_config) == (sent is None)


def test_run_effort_reaches_a_model_named_by_its_bedrock_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The effort goes by the entry a model was built with: a Bedrock id is no catalog key.

    The scripted Bedrock endpoint answers with text and no tool call, so the one step the
    run is given ends it; its request is what the test reads.
    """
    _set_aws(monkeypatch, AWS_BEARER_TOKEN_BEDROCK="bearer-token")
    with _bedrock_server() as server:
        monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", server.base_url)
        with pytest.raises(StepLimitExceededError):
            KISSAgent("bedrock-effort-test").run(
                model_name=_OPUS, prompt_template="Say ok.", tools=[note], max_steps=1,
                max_budget=50.0, verbose=False, model_config={"run_effort": "low"},
            )
        assert [request["output_config"] for request in server.requests] == [{"effort": "low"}]
    low = {"reasoning_effort": "low"}
    assert same_model_and_effort(_OPUS, _OPUS, {"run_effort": "low"}, low)
