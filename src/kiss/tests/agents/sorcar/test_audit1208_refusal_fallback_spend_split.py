"""Cost audit 2026-12-08: a side call answered by the refusal fallback model is filed by model.

A generation without tools that its model refuses on content policy is
made once more on the refusal fallback model of the settings
(``KISSAgent._run_non_agentic``), so the agent of one side call (a memory
job's call, the commit message, a classification, a vision description,
a ``talk`` synthesis) can have paid two models.  Such a call emits no
``llm_call``; its whole spend was filed under the model that was asked,
and the Spend panel's split by model showed the fallback model's money
under the refusing one.  The agent now keeps its billed calls per model
in the snapshot of its totals (``KISSAgent.spend_by_model``) and each
part is filed under the model that ran it
(``sorcar_agent._attribute_side_agent_usage``).

The call stays ONE charge of its whole spend under one key, as it was
before: a Stop leaves the task with all of it or none of it, never with
one model's part.  Only the record of the split is one per model, under
keys derived from the charge's, so a repeated charge records each once.
A part that cost nothing but used tokens (a refusal its provider does
not bill) is recorded by its tokens, as a free ``llm_call`` is.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas.memory_jobs import ModelCalls
from kiss.agents.seas.skillopt.skillopt_sea import OptimizeConfig, Optimizer
from kiss.agents.sorcar import persistence as th
from kiss.agents.sorcar import task_classifier
from kiss.agents.sorcar.sorcar_agent import (
    SorcarAgent,
    _attribute_side_agent_usage,
    _attribute_side_call_usage,
    _attribute_tts_usage,
    _ClassifierSpend,
)
from kiss.core import config as config_module
from kiss.core.kiss_agent import KISSAgent
from kiss.core.models import model_info
from kiss.core.models.model import Attachment
from kiss.core.models.model_info import MODEL_INFO, ModelInfo, calculate_cost
from kiss.core.models.vision_bridge import describe_attachments
from kiss.core.speech_synthesis import _synthesis_usage, synthesize_talk_audio
from kiss.tests.agents.sorcar.test_audit1105_side_call_spend import (
    AUDIO,
    FABLE,
    _agent,
    _row,
    _row_cost,
    _split,
)
from kiss.tests.agents.sorcar.test_cost_audit_20261023 import (
    _by_model,
    history_db,  # noqa: F401  (the fixture)
)
from kiss.tests.conftest import clear_classification_cache
from kiss.tests.core.models.anthropic_sse_harness import ScriptedAnthropicServer
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer
from kiss.tests.core.test_failover_other_family_2026_10_31 import (
    CapturePrinter,
    _chat_cut_short,
    _content_policy_400,
    _finish,
    _refusal_stream,
    _RefusesPrimary,
    _says_partial,
)
from kiss.tests.core.test_vision_bridge_2026_10_31 import (
    LOCAL_VISION_MODEL,
    TEXT_ONLY_MODEL,
    _route_the_bridge_to,
    _write_png,
)

ASKED = "gpt-failover-primary-under-test"  # the model ``_RefusesPrimary`` refuses
FALLBACK = "refusal-fallback-priced-under-test"

# Every scripted Chat Completions reply reports 700 prompt and 300 completion tokens.
ASKED_COST = (700 * 10.0 + 300 * 20.0) / 1e6
FALLBACK_COST = (700 * 1.0 + 300 * 2.0) / 1e6
TOKENS = 1_000

BILLED_REFUSAL = _chat_cut_short("content_filter", ASKED)
"""A content filter stop whose response reports usage: the refused call is billed."""


def _price(monkeypatch: pytest.MonkeyPatch, name: str, per_input: float, per_output: float) -> None:
    """Register *name* in the catalog at the given USD prices per million tokens."""
    monkeypatch.setitem(
        MODEL_INFO,
        name,
        ModelInfo(
            context_length=128_000,
            input_price_per_million=per_input,
            output_price_per_million=per_output,
            is_function_calling_supported=True,
            is_embedding_supported=False,
            is_generation_supported=True,
        ),
    )


def _name_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, endpoint: str) -> None:
    """Make FALLBACK, served at *endpoint*, the refusal fallback model of the settings."""
    monkeypatch.setattr(model_info, "USER_MY_MODELS_PATH", tmp_path / "MY_MODELS.json")
    _price(monkeypatch, FALLBACK, 1.0, 2.0)
    assert model_info.save_custom_model(FALLBACK, endpoint=endpoint) is None
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "refusal_fallback_model", FALLBACK)


@contextlib.contextmanager
def _endpoints(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    refusal: Reply | None = BILLED_REFUSAL,
    answer: Callable[[Request], Reply] = _says_partial,
) -> Iterator[dict[str, Any]]:
    """Serve ASKED and FALLBACK; yield the ``model_config`` that points ASKED at its server.

    ASKED answers every request with *refusal* (with *answer* when it is
    ``None``); FALLBACK, the refusal fallback model of the settings with
    an endpoint of its own, answers with *answer*.  Both are priced.
    """
    _price(monkeypatch, ASKED, 10.0, 20.0)
    asked = answer if refusal is None else _RefusesPrimary(refusal, answer)
    with ScriptedOpenAIServer(asked) as server, ScriptedOpenAIServer(answer) as own_server:
        _name_fallback(monkeypatch, tmp_path, own_server.base_url)
        yield {"base_url": server.base_url, "api_key": "sk-asked", "use_responses_api": False}


def _generate(config: dict[str, Any], asked: str = ASKED) -> KISSAgent:
    """Run one generation without tools on *asked* at *config*'s endpoint; return its agent."""
    agent = KISSAgent("spend-split-under-test")
    text = agent.run(
        model_name=asked,
        prompt_template="Say it.",
        is_agentic=False,
        max_budget=1.0,
        verbose=False,
        model_config=config,
    )
    assert text == "partial"
    return agent


def _two_parts() -> tuple[tuple[str, Any, int], ...]:
    """The split of one billed refusal of ASKED answered by FALLBACK."""
    return (
        (ASKED, pytest.approx(ASKED_COST), TOKENS),
        (FALLBACK, pytest.approx(FALLBACK_COST), TOKENS),
    )


class _StopAt:
    """Trace function: a Stop (``KeyboardInterrupt``) at the *nth* *event* of *code*'s frames."""

    def __init__(self, code: Any, nth: int = 1, event: str = "call") -> None:
        self.code, self.event, self.left = code, event, nth

    def __call__(self, frame: Any, what: str, _arg: Any) -> Any:
        if frame.f_code is not self.code:
            return None
        if what == self.event:
            self.left -= 1
            if self.left == 0:
                raise KeyboardInterrupt("injected stop")
        return self


@contextlib.contextmanager
def _stopped_by(trace: Callable[..., Any]) -> Iterator[None]:
    """Run the block under *trace*; the Stop that *trace* raises must end it."""
    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        with pytest.raises(KeyboardInterrupt, match="injected stop"):
            yield
    finally:
        sys.settrace(previous)


class TestSpendByModel:
    def test_a_run_that_stays_on_its_model_is_one_part_its_totals(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        with _endpoints(monkeypatch, tmp_path, refusal=None) as config:
            agent = _generate(config)
        assert agent.budget_used == pytest.approx(ASKED_COST)
        # Exactly the totals, under the name the caller gives: what was filed before.
        assert agent.spend_by_model(ASKED) == ((ASKED, agent.budget_used, TOKENS),)
        assert agent.spend_by_model("as-the-caller-spells-it") == (
            ("as-the-caller-spells-it", agent.budget_used, TOKENS),
        )

    def test_a_refused_generation_answered_by_the_fallback_is_two_parts(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        with _endpoints(monkeypatch, tmp_path) as config:
            agent = _generate(config)
        parts = agent.spend_by_model(ASKED)
        assert parts == _two_parts()
        assert sum(cost for _, cost, _ in parts) == pytest.approx(agent.budget_used)
        assert sum(tokens for _, _, tokens in parts) == agent.total_tokens_used == 2 * TOKENS

    def test_a_refusal_that_was_not_billed_leaves_the_fallback_model_alone_in_the_split(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        with _endpoints(monkeypatch, tmp_path, refusal=_content_policy_400()) as config:
            agent = _generate(config)
        assert agent.spend_by_model(ASKED) == ((FALLBACK, pytest.approx(FALLBACK_COST), TOKENS),)
        assert agent.budget_used == pytest.approx(FALLBACK_COST)

    def test_a_model_asked_with_its_provider_keeps_the_callers_name(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The model built for ``openai/<name>`` is named ``<name>``: still the asked part."""
        asked = f"openai/{ASKED}"
        with _endpoints(monkeypatch, tmp_path) as config:
            agent = _generate(config, asked)
        assert agent.model.model_name == FALLBACK and agent._run_model == ASKED
        assert agent.spend_by_model(asked) == (
            (asked, pytest.approx(ASKED_COST), TOKENS),
            (FALLBACK, pytest.approx(FALLBACK_COST), TOKENS),
        )

    def test_totals_set_from_outside_are_one_part_under_the_asked_model(self) -> None:
        agent = KISSAgent("totals-set-from-outside")
        assert agent.spend_by_model("m") == ()
        agent.budget_used = 0.18
        agent.total_tokens_used = 40_000
        assert agent.spend_by_model("m") == (("m", 0.18, 40_000),)

    def test_totals_set_below_what_the_calls_cost_are_not_split(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        with _endpoints(monkeypatch, tmp_path) as config:
            agent = _generate(config)
        agent.budget_used = FALLBACK_COST / 2
        assert agent.spend_by_model(ASKED) == ((ASKED, FALLBACK_COST / 2, 2 * TOKENS),)
        agent.reset_usage()
        assert agent.spend_by_model(ASKED) == ()

    def test_totals_nothing_was_taken_from_are_returned_as_they_are(self) -> None:
        """A cost below the rounding noise of a subtraction is still an unsplit run's cost."""
        agent = KISSAgent("a-tiny-total")
        agent.budget_used = 4e-13
        agent.total_tokens_used = 7
        assert agent.spend_by_model("m") == (("m", 4e-13, 7),)

    def test_the_split_is_told_by_the_run_model_of_its_own_snapshot(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The model a later run starts on does not relabel the calls of the run before.

        The totals, the calls and the model the run started on are ONE
        snapshot; the agent's ``_run_model`` is the next run's as soon as
        that run starts.
        """
        asked = f"openai/{ASKED}"
        with _endpoints(monkeypatch, tmp_path) as config:
            agent = _generate(config, asked)
        assert agent._usage_totals.run_model == ASKED
        agent._run_model = "the-model-of-the-next-run"
        assert agent.spend_by_model(asked) == (
            (asked, pytest.approx(ASKED_COST), TOKENS),
            (FALLBACK, pytest.approx(FALLBACK_COST), TOKENS),
        )

    def test_the_split_of_a_run_with_tools_is_that_of_its_llm_call_events(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Both records name the model that served each call, with the same sums."""
        printer = CapturePrinter()
        agent = KISSAgent("agentic-spend-split-under-test")
        with _endpoints(monkeypatch, tmp_path, answer=_finish) as config:
            result = agent.run(
                model_name=ASKED,
                prompt_template="Do the task.",
                max_steps=6,
                max_budget=1.0,
                verbose=False,
                printer=printer,
                model_config=config,
            )
        assert result == "done"
        events: dict[str, list[float]] = {}
        for event in printer.llm_calls():
            sums = events.setdefault(event["model"], [0.0, 0])
            sums[0] += event["cost"]
            kinds = ("input_tokens", "output_tokens", "cache_read", "cache_write")
            sums[1] += sum(event[kind] for kind in kinds)
        parts = agent.spend_by_model(ASKED)
        assert parts == _two_parts()
        assert {model: [cost, tokens] for model, cost, tokens in parts} == {
            model: [pytest.approx(cost), tokens] for model, (cost, tokens) in events.items()
        }


def _row_usage(task_id: str) -> tuple[float, int]:
    """The ``(cost, tokens)`` of the row *task_id*."""
    row = th._get_db().execute(
        "SELECT cost, tokens FROM task_history WHERE id = ?", (task_id,)
    ).fetchone()
    return float(row[0]), int(row[1])


def _charge_keys(task_id: str) -> list[str]:
    """The keys of the charge records under *task_id*, in the order they were written."""
    th._flush_chat_events()
    rows = th._get_db().execute(
        "SELECT json_extract(event_json, '$.key') FROM events WHERE task_id = ? "
        "AND json_extract(event_json, '$.stage') = 'charge' ORDER BY id",
        (task_id,),
    ).fetchall()
    return [str(row[0]) for row in rows]


def _final_save(task_id: str, cost: float, tokens: int) -> None:
    """The final save of the unfinished row *task_id*: its own call and *cost* / *tokens* more."""
    th._save_task_extra(
        {"cost": 1.0 + cost, "tokens": 1_000 + tokens, "steps": 1,
         "endTs": int(time.time() * 1000)},
        task_id=task_id,
    )


def _caller(task_id: str, model_config: dict[str, Any]) -> SorcarAgent:
    """The agent of the task *task_id*, running ASKED at *model_config*'s endpoint."""
    caller = _agent(task_id)
    caller.model_name = ASKED
    caller.model_config = model_config  # type: ignore[attr-defined]  # as ``run`` stores it
    caller.max_budget = 10.0
    return caller


@pytest.mark.usefixtures("history_db")
class TestSideCallAnsweredByTheRefusalFallback:
    def test_a_memory_job_call_is_filed_under_the_two_models_that_ran(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        task = _row(finished=True)
        with _endpoints(monkeypatch, tmp_path) as config:
            calls = ModelCalls(_caller(task, config), "Run the job.")
            assert calls.ask(ASKED, "Merge the pages.") == "partial"
        assert calls.cost == pytest.approx(ASKED_COST + FALLBACK_COST)
        assert _row_cost(task) == pytest.approx(1.0 + ASKED_COST + FALLBACK_COST)
        assert _split(task) == {
            FABLE: [1.0, 1_000],
            ASKED: [pytest.approx(ASKED_COST), TOKENS],
            FALLBACK: [pytest.approx(FALLBACK_COST), TOKENS],
        }

    def test_an_unfinished_row_banks_both_parts_and_is_split_at_its_final_save(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        task = _row(finished=False)
        caller = _agent(task)
        with _endpoints(monkeypatch, tmp_path) as config:
            _attribute_side_agent_usage(caller, ASKED, _generate(config))
        assert caller.budget_used == pytest.approx(ASKED_COST + FALLBACK_COST)
        assert caller.total_tokens_used == 2 * TOKENS
        assert caller.total_steps == 0  # not agent steps
        _final_save(task, caller.budget_used, 2 * TOKENS)
        assert _split(task) == {
            FABLE: [1.0, 1_000],
            ASKED: [pytest.approx(ASKED_COST), TOKENS],
            FALLBACK: [pytest.approx(FALLBACK_COST), TOKENS],
        }

    @pytest.mark.parametrize("finished", [True, False])
    @pytest.mark.parametrize("filed", [0, 1])
    def test_a_stop_while_the_parts_are_filed_leaves_the_whole_charge(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, finished: bool, filed: int
    ) -> None:
        """The spend is committed whole, under one key, before any part is filed.

        Charged a part at a time, a Stop between the parts left the task
        with $0.013 and 1,000 tokens of the $0.0143 and 2,000 it was billed.
        The part whose record the Stop kept back is counted with the
        task's own model, as the one record of a call of one model is
        (``test_audit1105_side_call_spend``); a part already filed stays
        under its model.
        """
        task = _row(finished=finished)
        caller = _agent(task)
        with _endpoints(monkeypatch, tmp_path) as config:
            side_agent = _generate(config)
        with _stopped_by(_StopAt(th._record_model_charge.__code__, nth=filed + 1)):
            _attribute_side_agent_usage(caller, ASKED, side_agent)
        whole = ASKED_COST + FALLBACK_COST
        if finished:
            assert _row_usage(task) == (pytest.approx(1.0 + whole), 1_000 + 2 * TOKENS)
            assert caller.budget_used == 0.0  # on the row, not on a ledger nothing reads again
        else:
            assert caller.budget_used == pytest.approx(whole)
            assert caller.total_tokens_used == 2 * TOKENS
            _final_save(task, whole, 2 * TOKENS)
        assert len(_charge_keys(task)) == filed
        unfiled_cost, unfiled_tokens = (FALLBACK_COST, TOKENS) if filed else (whole, 2 * TOKENS)
        by_model = {FABLE: (pytest.approx(1.0 + unfiled_cost), 1_000 + unfiled_tokens)}
        if filed:
            by_model[ASKED] = (pytest.approx(ASKED_COST), TOKENS)
        assert _by_model() == by_model

    @pytest.mark.parametrize("finished", [True, False])
    def test_a_charge_repeated_with_its_key_counts_once_and_files_each_part_once(
        self, finished: bool
    ) -> None:
        """The parts are recorded under keys derived from the charge's: a retry is safe."""
        task = _row(finished=finished)
        caller = _agent(task)
        parts = ((ASKED, 0.013, 1_000), (FALLBACK, 0.0013, 1_000))

        def charge() -> None:
            caller._charge_side_call_usage(
                0.0143, 2_000, 0, "side:k", task_id=task, model=ASKED, parts=parts
            )

        with _stopped_by(_StopAt(th._record_model_charge.__code__, nth=2)):
            charge()
        assert _charge_keys(task) == ["side:k:0"]
        charge()
        charge()
        assert _charge_keys(task) == ["side:k:0", "side:k:1"]
        if finished:
            assert _row_usage(task) == (pytest.approx(1.0143), 3_000)
        else:
            assert caller.budget_used == pytest.approx(0.0143)
            assert caller.total_tokens_used == 2_000
            _final_save(task, caller.budget_used, caller.total_tokens_used)
        assert _split(task) == {
            FABLE: [1.0, 1_000],
            ASKED: [0.013, 1_000],
            FALLBACK: [0.0013, 1_000],
        }

    def test_a_call_of_one_model_is_one_record_under_the_key_of_its_charge(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A call no fallback answered is charged and recorded as it always was."""
        task = _row(finished=True)
        with _endpoints(monkeypatch, tmp_path, refusal=None) as config:
            _attribute_side_agent_usage(_agent(task), ASKED, _generate(config))
        (key,) = _charge_keys(task)
        assert key.startswith("side:") and key.count(":") == 1
        assert _row_usage(task) == (pytest.approx(1.0 + ASKED_COST), 1_000 + TOKENS)
        assert _split(task) == {FABLE: [1.0, 1_000], ASKED: [pytest.approx(ASKED_COST), TOKENS]}

    def test_a_part_that_cost_nothing_is_filed_by_its_tokens(self) -> None:
        """A refusal its provider does not bill still used the refusing model's tokens.

        The record was left out for costing nothing, and the Spend panel
        showed those tokens under the task's own model.
        """
        task = _row(finished=True)
        parts = ((ASKED, 0.0, 20), (FALLBACK, 0.0013, 1_000))
        _attribute_side_call_usage(_agent(task), ASKED, 0.0013, 1_020, None, parts)
        assert _row_usage(task) == (pytest.approx(1.0013), 2_020)
        assert _split(task) == {FABLE: [1.0, 1_000], ASKED: [0.0, 20], FALLBACK: [0.0013, 1_000]}
        assert _by_model() == {FABLE: (1.0, 1_000), ASKED: (0.0, 20), FALLBACK: (0.0013, 1_000)}

    def test_a_free_call_is_filed_by_its_tokens_whoever_files_it(self) -> None:
        """A side call, a model helper's call and a classifier's, each free but for its tokens."""
        task = _row(finished=True)
        caller = _agent(task)
        _attribute_side_call_usage(caller, "free-side-model", 0.0, 300)
        caller._file_helper_charge("free-vision-model", 0.0, 20, "vision-bridge:k")
        free = _ClassifierSpend("classifier:k", 0.0, 50, 1, (("free-decisions-model", 0.0, 50),))
        caller._file_classifier_charges(free, task)
        assert _split(task) == {
            FABLE: [1.0, 1_000],
            "free-side-model": [0.0, 300],
            "free-vision-model": [0.0, 20],
            "free-decisions-model": [0.0, 50],
        }
        # A record of neither cost nor tokens still moves nothing.
        caller._file_helper_charge("free-vision-model", 0.0, 0, "vision-bridge:nothing")
        assert len(_charge_keys(task)) == 3

    def test_a_record_of_a_cost_below_zero_counts_its_tokens_and_no_cost(self) -> None:
        """A cost below zero is no spend: summed as it is, it took money off its model.

        While only a record with a cost counted, such a record was left
        out whole; now that its tokens bring it in, its cost counts as none.
        """
        task = _row(finished=True)
        th._record_model_charge(task, ASKED, 0.013, 1_000, "side:paid")
        th._record_model_charge(task, ASKED, -0.5, 100, "side:below-zero")
        assert _split(task)[ASKED] == [pytest.approx(0.013), 1_100]

    def test_a_rowless_agent_gets_the_whole_spend_on_its_ledger(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        rowless = SorcarAgent("no row")
        with _endpoints(monkeypatch, tmp_path) as config:
            _attribute_side_agent_usage(rowless, ASKED, _generate(config))
        assert rowless.budget_used == pytest.approx(ASKED_COST + FALLBACK_COST)
        assert rowless.total_tokens_used == 2 * TOKENS

    def test_a_classification_reports_the_two_models_and_the_run_files_them(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Every attempt of the classifier is refused by ASKED and answered by FALLBACK."""
        clear_classification_cache()
        task = _row(finished=True)
        with _endpoints(monkeypatch, tmp_path) as config:
            outcome = task_classifier._classify_with_llm("classify this task", ASKED, config)
        attempts = outcome.steps
        assert attempts >= 1 and outcome.classification is None  # "partial" is no verdict
        assert outcome.charges == (
            (ASKED, pytest.approx(attempts * ASKED_COST), attempts * TOKENS),
            (FALLBACK, pytest.approx(attempts * FALLBACK_COST), attempts * TOKENS),
        )
        assert sum(cost for _, cost, _ in outcome.charges) == pytest.approx(outcome.budget_used)
        assert sum(tokens for _, _, tokens in outcome.charges) == outcome.tokens_used
        spend = _ClassifierSpend(
            "classifier:k", outcome.budget_used, outcome.tokens_used, attempts, outcome.charges
        )
        _agent(task)._file_classifier_charges(spend, task)
        assert _split(task) == {
            FABLE: [1.0, 1_000],
            ASKED: [pytest.approx(attempts * ASKED_COST), attempts * TOKENS],
            FALLBACK: [pytest.approx(attempts * FALLBACK_COST), attempts * TOKENS],
        }

    def test_talk_synthesis_is_filed_under_the_models_of_its_split(self) -> None:
        task = _row(finished=True)
        usage = {
            "model": AUDIO,
            "budget_used": 0.07,
            "total_tokens_used": 1_500,
            "by_model": ((AUDIO, 0.064, 1_000), (FALLBACK, 0.006, 500)),
        }
        _attribute_tts_usage(_agent(task), usage)
        assert _row_cost(task) == pytest.approx(1.07)
        assert _split(task) == {
            FABLE: [1.0, 1_000],
            AUDIO: [0.064, 1_000],
            FALLBACK: [0.006, 500],
        }


def test_a_synthesis_reports_its_spend_by_model() -> None:
    """A synthesis that made no billed call reports an empty split next to its zero totals."""
    usage: dict[str, Any] = {}
    assert synthesize_talk_audio("hello", model="no-such-model-xyz", usage_out=usage) is None
    assert usage == {
        "model": "no-such-model-xyz",
        "budget_used": 0.0,
        "total_tokens_used": 0,
        "by_model": (),
    }


@contextlib.contextmanager
def _synthesis_endpoints(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, refusal: Reply | None
) -> Iterator[None]:
    """Serve a synthesis asked of ASKED by name (:func:`_endpoints`); no reply carries audio.

    ``synthesize_talk_audio`` names its model without an endpoint, so
    OpenAI's row of the provider registry is pointed at ASKED's server
    (registry data, as the model updater's tests do); no code is patched.
    """
    with _endpoints(monkeypatch, tmp_path, refusal=refusal) as config:
        providers = tuple(
            dataclasses.replace(p, base_url=config["base_url"]) if p.name == "openai" else p
            for p in model_info.OPENAI_COMPATIBLE_PROVIDERS
        )
        monkeypatch.setattr(model_info, "OPENAI_COMPATIBLE_PROVIDERS", providers)
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, "OPENAI_API_KEY", "sk-asked")
        yield


def _refused_synthesis_usage() -> dict[str, Any]:
    """The ``usage_out`` of a synthesis ASKED refused (billed) and FALLBACK answered."""
    return {
        "model": ASKED,
        "budget_used": pytest.approx(ASKED_COST + FALLBACK_COST),
        "total_tokens_used": 2 * TOKENS,
        "by_model": _two_parts(),
    }


def test_a_paid_synthesis_reports_the_model_that_made_its_totals(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    usage: dict[str, Any] = {}
    with _synthesis_endpoints(monkeypatch, tmp_path, None):
        assert synthesize_talk_audio("hello", model=ASKED, usage_out=usage) is None
    assert usage == {
        "model": ASKED,
        "budget_used": pytest.approx(ASKED_COST),
        "total_tokens_used": TOKENS,
        "by_model": ((ASKED, pytest.approx(ASKED_COST), TOKENS),),
    }


@pytest.mark.usefixtures("history_db")
def test_a_refused_synthesis_reports_both_models_and_its_task_is_charged_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The totals are the sum of the parts, and the task pays them in ONE charge."""
    usage: dict[str, Any] = {}
    with _synthesis_endpoints(monkeypatch, tmp_path, BILLED_REFUSAL):
        assert synthesize_talk_audio("hello", model=ASKED, usage_out=usage) is None
    assert usage == _refused_synthesis_usage()
    assert usage["budget_used"] == sum(cost for _, cost, _ in usage["by_model"])
    task = _row(finished=True)
    _attribute_tts_usage(_agent(task), usage)
    assert _row_usage(task) == (pytest.approx(1.0 + ASKED_COST + FALLBACK_COST), 1_000 + 2 * TOKENS)
    first, second = _charge_keys(task)
    assert first.startswith("side:") and (first, second) == (f"{first[:-2]}:0", f"{first[:-2]}:1")
    assert _split(task) == {
        FABLE: [1.0, 1_000],
        ASKED: [pytest.approx(ASKED_COST), TOKENS],
        FALLBACK: [pytest.approx(FALLBACK_COST), TOKENS],
    }


@pytest.mark.parametrize("point", ["unbuilt", "built", "stored"])
def test_a_stop_leaves_the_usage_of_a_synthesis_whole_or_untouched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, point: str
) -> None:
    """``usage_out`` is filled with ONE store: never totals without their split.

    The Stop lands as the record starts to be built, as it is returned
    (built, not stored), or at the first line of the synthesis after
    that.  Filled a field at a time, a Stop between the fields left the
    caller totals it charged under the asked model alone.
    """
    usage: dict[str, Any] = {}
    record, synthesis = _synthesis_usage.__code__, synthesize_talk_audio.__code__
    built = False

    def trace(frame: Any, what: str, _arg: Any) -> Any:
        nonlocal built
        if frame.f_code is record:
            built = built or what == "return"
            if (what, point) in (("call", "unbuilt"), ("return", "built")):
                raise KeyboardInterrupt("injected stop")
            return trace
        if frame.f_code is synthesis:
            if what == "line" and built and point == "stored":
                raise KeyboardInterrupt("injected stop")
            return trace
        return None

    with _synthesis_endpoints(monkeypatch, tmp_path, BILLED_REFUSAL), _stopped_by(trace):
        synthesize_talk_audio("hello", model=ASKED, usage_out=usage)
    assert built is (point != "unbuilt")
    assert usage == (_refused_synthesis_usage() if point == "stored" else {})


def _stops_of_a_synthesis(whole: dict[str, Any]) -> tuple[list[bool], dict[str, Any]]:
    """Stop a synthesis at its first, its second, ... traced step, until it runs to its end.

    Args:
        whole: The usage of a synthesis that ran to its end.

    Returns:
        Whether each Stop left ``usage_out`` filled, in the order of the
        steps, and the usage of the synthesis that was not stopped.
    """
    codes = (synthesize_talk_audio.__code__, _synthesis_usage.__code__)
    left = 0

    def trace(frame: Any, _what: str, _arg: Any) -> Any:
        nonlocal left
        if frame.f_code not in codes:
            return None
        left -= 1
        if left == 0:
            raise KeyboardInterrupt("injected stop")
        return trace

    stopped_with: list[bool] = []
    for step in range(1, 500):
        usage: dict[str, Any] = {}
        left = step
        previous = sys.gettrace()
        sys.settrace(trace)
        try:
            synthesize_talk_audio("hello", model="no-such-model-xyz", usage_out=usage)
        except KeyboardInterrupt:
            assert usage in ({}, whole), f"a Stop at step {step} left {usage}"
            stopped_with.append(bool(usage))
            continue
        finally:
            sys.settrace(previous)
        break
    else:
        pytest.fail("the synthesis never ran to its end")
    return stopped_with, usage


def test_a_stop_at_any_step_of_a_synthesis_leaves_its_usage_whole_or_untouched() -> None:
    """Whatever line the Stop lands on, ``usage_out`` holds all of the record or none of it.

    The Stop is raised at the first, the second, ... traced step (a call,
    a line, a return) of the synthesis and of the function that builds
    its record, until the synthesis runs to its end.

    The steps run in a thread of their own.  A Stop that a trace function
    raises on the ``return`` line of an ``except`` block lands on the
    instruction that ends the block, which no handler covers: the error
    the block handled stays the handled error of its thread, and every
    error raised there later names it as its context.  In the thread of
    the tests that was every later test of the process.
    """
    whole = {
        "model": "no-such-model-xyz",
        "budget_used": 0.0,
        "total_tokens_used": 0,
        "by_model": (),
    }
    handled = sys.exception()
    with ThreadPoolExecutor(max_workers=1) as pool:
        stopped_with, usage = pool.submit(_stops_of_a_synthesis, whole).result()
    assert usage == whole
    # Stops landed on both sides of the one store.
    assert stopped_with[0] is False and stopped_with[-1] is True
    # The thread of the tests handles what it handled before: no error of the synthesis.
    assert sys.exception() is handled


def test_synthesis_stop_sweep_preserves_the_callers_trace() -> None:
    def sentinel(_frame: Any, _event: str, _arg: Any) -> Any:
        return sentinel

    previous = sys.gettrace()
    sys.settrace(sentinel)
    try:
        test_a_stop_at_any_step_of_a_synthesis_leaves_its_usage_whole_or_untouched()
        assert sys.gettrace() is sentinel
    finally:
        sys.settrace(previous)


@pytest.mark.usefixtures("history_db")
def test_a_skillopt_analyst_call_is_one_charge_filed_by_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The optimizer's own total and the task's are each added to once, by the whole spend."""
    task = _row(finished=True)
    skill = tmp_path / "SKILL.md"
    skill.write_text("# A skill\nDo the work.\n", encoding="utf-8")
    evals = tmp_path / "evals.json"
    tasks = [{"id": "a", "prompt": "p", "split": "train"},
             {"id": "b", "prompt": "q", "split": "select"}]
    evals.write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    with _endpoints(monkeypatch, tmp_path) as config:
        cfg = OptimizeConfig(skill, evals, tmp_path / "out", ASKED, model_config=config)
        optimizer = Optimizer(cfg, _agent(task))
        assert optimizer._ask("Analyze the rollouts.", "analyst") == "partial"
    whole = ASKED_COST + FALLBACK_COST
    assert optimizer.state["total_cost"] == pytest.approx(whole)
    assert _row_usage(task) == (pytest.approx(1.0 + whole), 1_000 + 2 * TOKENS)
    first, second = _charge_keys(task)
    assert first.startswith("side:") and (first, second) == (f"{first[:-2]}:0", f"{first[:-2]}:1")
    assert _split(task) == {
        FABLE: [1.0, 1_000],
        ASKED: [pytest.approx(ASKED_COST), TOKENS],
        FALLBACK: [pytest.approx(FALLBACK_COST), TOKENS],
    }


def test_a_vision_description_is_credited_under_the_two_models_that_ran(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The vision model refuses the picture; FALLBACK writes the description.

    Each model's part is credited under its model with a key of its own,
    so the calling agent files both (``KISSAgent.helper_charge_hook``).
    Anthropic does not bill a refusal before any output: the vision
    model's part is its tokens, at no cost.
    """
    credited: dict[str, tuple[str, float, int]] = {}

    def credit(cost: float, tokens: int, key: str, model: str) -> None:
        credited.setdefault(key, (model, cost, tokens))

    refusal = _refusal_stream(LOCAL_VISION_MODEL)  # 11 input and 9 output tokens
    with (
        ScriptedAnthropicServer(refusal) as vision,
        ScriptedOpenAIServer(_says_partial) as own_server,
    ):
        _route_the_bridge_to(monkeypatch, vision)
        _name_fallback(monkeypatch, tmp_path, own_server.base_url)
        picture = Attachment(_write_png(tmp_path / "shot.png"), "image/png")
        text = describe_attachments([picture], TEXT_ONLY_MODEL, credit=credit)
    assert text.endswith("partial")
    (key, asked), (other_key, other) = sorted(credited.items(), key=lambda item: len(item[0]))
    assert other_key == f"{key}:{FALLBACK}"
    assert calculate_cost(LOCAL_VISION_MODEL, 11, 9) > 0  # what an answer of that size costs
    assert asked == (LOCAL_VISION_MODEL, 0.0, 20)
    assert other == (FALLBACK, pytest.approx(FALLBACK_COST), TOKENS)
