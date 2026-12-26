"""Cost audit 2026-11-05: model calls made outside the agent loop are filed under their model.

The commit message (the fast model), a ``talk`` synthesis (the audio
model) and a ``decide`` call (the decisions model) emit no ``llm_call``:
their spend joined the task's total but the Spend-by-model split filed it
under the task's own model.  Each now leaves a ``gate_stage`` ``charge``
record (``sorcar_agent._attribute_side_call_usage`` ->
``persistence._record_model_charge``) that ``_own_model_costs`` counts.
Such a call is bound to its task as it starts (``side_call_binding``) and
charged by the row-or-ledger policy of
``SorcarAgent._charge_side_call_usage``, so one returning after the task
ended still charges that task.  The ``decide`` call of the coding SEA's
finish gate (``gate_readers.answered_findings``) reports its spend to
its caller, and the SEA's trial cost counts that findings check.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas.coding.gate_readers import answered_findings
from kiss.agents.sorcar import commit_message
from kiss.agents.sorcar import persistence as th
from kiss.agents.sorcar.decide_tool import DEFAULT_DECISIONS_MODEL, make_decide_tool
from kiss.agents.sorcar.sorcar_agent import (
    SorcarAgent,
    _attribute_side_call_usage,
    _attribute_tts_usage,
    side_call_binding,
)
from kiss.core import config as config_module
from kiss.core.models import decisions_model
from kiss.core.models.model_info import calculate_cost, get_fast_model
from kiss.tests.agents.sorcar.test_cost_audit_20261023 import (
    _llm_call,
    _model_costs,
    history_db,  # noqa: F401  (the fixture)
)
from kiss.tests.agents.sorcar.test_decide_tool import (
    QUESTIONS_JSON,
    STATE,
    _decisions_server,
)
from kiss.tests.core.models.anthropic_sse_harness import (
    ScriptedAnthropicServer,
    text_message_stream,
)
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer

FABLE = "claude-fable-5-1"
AUDIO = "gpt-audio-1.5"


def _row(finished: bool) -> str:
    """A task row on FABLE with one own call of $1 / 1,000 tokens."""
    task_id, _ = th._add_task("side-call task", "", {"model": FABLE})
    th._queue_chat_event(_llm_call(FABLE, 1.0, 1_000), task_id)
    th._flush_chat_events()
    final: dict[str, object] = {"cost": 1.0, "tokens": 1_000, "steps": 1}
    if finished:
        final["endTs"] = int(time.time() * 1000)
    th._save_task_extra(final, task_id=task_id)
    return task_id


def _agent(task_id: str) -> SorcarAgent:
    agent = SorcarAgent("side-call test")
    agent._use_web_tools = False
    agent.last_task_id = task_id  # type: ignore[attr-defined]  # as ChatSorcarAgent exposes it
    return agent


def _split(task_id: str) -> dict[str, list[float]]:
    split: dict[str, list[float]] = json.loads(_model_costs(task_id))
    return split


def _serve_decisions_at(monkeypatch: Any, base_url: str) -> None:
    """Configure the decisions model: an OpenRouter key, and *base_url* as its endpoint."""
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(decisions_model, "OPENROUTER_DECISIONS_BASE_URL", base_url)


def _row_cost(task_id: str) -> float:
    row = th._get_db().execute("SELECT cost FROM task_history WHERE id = ?",
                               (task_id,)).fetchone()
    return float(row[0])


@pytest.mark.usefixtures("history_db")
class TestSideCallRecords:
    def test_a_finished_row_gets_the_spend_filed_under_its_model(self) -> None:
        task = _row(finished=True)
        agent = _agent(task)
        _attribute_side_call_usage(agent, AUDIO, 0.25, 300)
        assert _row_cost(task) == pytest.approx(1.25)
        assert agent.budget_used == 0.0  # on the row, not on a ledger nothing reads again
        assert _split(task) == {FABLE: [1.0, 1_000], AUDIO: [0.25, 300]}

    def test_an_unfinished_row_banks_the_spend_and_gets_the_split_at_its_final_save(
        self,
    ) -> None:
        task = _row(finished=False)
        agent = _agent(task)
        _attribute_side_call_usage(agent, AUDIO, 0.5, 10)
        assert agent.budget_used == pytest.approx(0.5)
        assert agent.total_tokens_used == 10
        assert agent.total_steps == 0  # not an agent step
        th._save_task_extra({"cost": 1.5, "tokens": 1_010, "steps": 1,
                             "endTs": int(time.time() * 1000)}, task_id=task)
        assert _split(task) == {FABLE: [1.0, 1_000], AUDIO: [0.5, 10]}

    def test_a_call_returning_after_its_task_ended_charges_that_task(self) -> None:
        first = _row(finished=False)
        agent = _agent(first)
        binding = side_call_binding(agent)
        # The task ends and the agent moves on to its next task before the reply.
        th._save_task_extra({"cost": 1.0, "tokens": 1_000, "steps": 1,
                             "endTs": int(time.time() * 1000)}, task_id=first)
        second = _row(finished=False)
        agent.reset_usage()  # the next task's ledger epoch
        agent.last_task_id = second  # type: ignore[attr-defined]
        _attribute_side_call_usage(agent, AUDIO, 0.5, 10, binding)
        assert _row_cost(first) == pytest.approx(1.5)
        assert _split(first) == {FABLE: [1.0, 1_000], AUDIO: [0.5, 10]}
        assert agent.budget_used == 0.0
        assert _split(second) == {FABLE: [1.0, 1_000]}

    def test_free_calls_and_rowless_agents_record_nothing(self) -> None:
        task = _row(finished=True)
        _attribute_side_call_usage(_agent(task), AUDIO, 0.0, 0)
        _attribute_side_call_usage(_agent(task), "", 0.1, 5)  # no model: total only
        rowless = SorcarAgent("no row")
        _attribute_side_call_usage(rowless, AUDIO, 0.1, 5)
        assert rowless.budget_used == pytest.approx(0.1)
        assert _split(task) == {FABLE: [1.0, 1_000]}
        assert _row_cost(task) == pytest.approx(1.1)

    def test_talk_synthesis_is_filed_under_the_audio_model(self) -> None:
        task = _row(finished=True)
        _attribute_tts_usage(_agent(task), {"model": AUDIO, "budget_used": 0.064,
                                            "total_tokens_used": 1_000})
        assert _split(task) == {FABLE: [1.0, 1_000], AUDIO: [0.064, 1_000]}

    def test_commit_message_is_filed_under_the_fast_model(self, monkeypatch: Any) -> None:
        """With an Anthropic key the fast model is Anthropic's; a local server answers it."""
        task = _row(finished=True)
        agent = _agent(task)
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "sk-test")
        fast = get_fast_model()
        with ScriptedAnthropicServer(text_message_stream("fix: a thing", fast)) as server:
            monkeypatch.setenv("ANTHROPIC_BASE_URL", server.base_url)
            message = commit_message.generate_commit_message_from_diff(
                "diff --git a b", bill_to=agent)
        assert [request["model"] for request in server.requests] == [fast]
        assert message.startswith("fix: a thing")
        cost = calculate_cost(fast, 3, 4)  # the harness turn: 3 tokens in, 4 out
        assert cost > 0
        assert _row_cost(task) == pytest.approx(1.0 + cost)
        assert _split(task) == {FABLE: [1.0, 1_000], fast: [pytest.approx(cost), 7]}

    def test_decide_tool_is_filed_under_the_decisions_model(self) -> None:
        task = _row(finished=True)
        agent = _agent(task)
        with _decisions_server() as base_url:
            decide = make_decide_tool(agent, model_config={"base_url": base_url,
                                                           "api_key": "test-key"})
            decide(STATE, QUESTIONS_JSON)
        assert _row_cost(task) == pytest.approx(1.0 + 1.722e-05)
        assert _split(task) == {FABLE: [1.0, 1_000],
                                DEFAULT_DECISIONS_MODEL: [pytest.approx(1.722e-05), 481]}


@pytest.mark.usefixtures("history_db")
class TestGateDecideCharge:
    def test_answered_findings_reports_the_spend(self, monkeypatch: Any) -> None:
        spent: list[tuple[float, int]] = []
        with _decisions_server() as base_url:
            _serve_decisions_at(monkeypatch, base_url)
            answered = answered_findings("summary", ["1. a finding"],
                                         lambda c, t: spent.append((c, t)))
        assert answered is not None
        assert spent == [(pytest.approx(1.722e-05), 481)]


class TestCodingSeaFindingsCheck:
    def test_the_findings_check_spend_is_logged_and_counted_in_the_trial_cost(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    ) -> None:
        """An unanswered finding and its billed decision survive the real trajectory writer."""
        from kiss.agents.seas.coding import coding_sea

        trajectory = tmp_path / "trajectory.jsonl"
        config = tmp_path / "config.json"
        config.write_text(json.dumps({
            "container": "", "workdir": str(tmp_path), "prompt": "Resolve the finding.",
            "model": FABLE, "trajectory": str(trajectory), "finish_gate": True,
        }))
        harness = coding_sea.ContainerHarness(str(config))
        finding = "1. a finding"
        harness.open_findings = [finding]
        harness.turns = 3

        def reply(_request: Request) -> Reply:
            return Reply(json_body={
                "model": "typesafe/jev-1.13-20260917",
                "answers": {"f0": {"type": "noul", "noul": 0.01}},
                "usage": {"input_tokens": 123, "output_tokens": 0, "cost": 0.0123},
            })

        with ScriptedOpenAIServer(reply) as server:
            _serve_decisions_at(monkeypatch, server.base_url)
            verdict = harness.unanswered_verdict({"summary_in_html": "No evidence yet."})
        assert len(server.requests) == 1
        question = server.requests[0].body["questions"]["f0"]
        assert question["type"] == "noul" and finding in question["instructions"]
        assert verdict == coding_sea.UNANSWERED_VERDICT.format(findings=finding)
        records = [json.loads(line) for line in trajectory.read_text().splitlines()]
        assert len(records) == 1
        assert records[0].items() >= {
            "event": "findings_answered", "turn": 3, "cost_usd": 0.0123, "tokens": 123,
        }.items()
        assert records[0]["answered"] == [False]
        assert coding_sea.review_usage(trajectory) == (pytest.approx(0.0123), 123)
