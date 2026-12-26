"""End-to-end tests for the per-call ``llm_call`` cost event.

``KISSAgent._execute_step`` emits one ``llm_call`` event per model call
with the call's own tokens, USD cost and duration; ``JsonPrinter``
broadcasts and records it; and the autorouter SEAs'
``observed_call_costs`` tool aggregates the persisted events per model.
One run drives a real model against a scripted OpenAI-compatible
endpoint, so the provider's usage block is read by the real extraction
code.  The settlement fault cases (a failure after or before billing, a
Stop at every line of the fee accounting) need failures no endpoint can
place exactly, so they use a scripted stand-in model; everything else
(agent, printer, persistence, tool) is real.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.agents.seas.tier_routing import observed_call_costs
from kiss.core.kiss_agent import KISSAgent
from kiss.core.models.model import (
    WHISPER_USD_PER_SECOND,
    Model,
    _record_transcription_fee,
    collect_transcription_fees,
)
from kiss.core.models.model_info import calculate_cost
from kiss.server.json_printer import JsonPrinter
from kiss.tests.core.models.openai_sse_harness import (
    Reply,
    Request,
    ScriptedOpenAIServer,
    chat_chunk,
)
from kiss.tests.server.conftest import redirect_persistence, restore_persistence

# The usage block the scripted endpoint reports for its one call.
_USAGE = {
    "prompt_tokens": 1000,
    "completion_tokens": 100,
    "total_tokens": 1100,
    "prompt_tokens_details": {"cached_tokens": 300},
}


def _finish_reply(request: Request) -> Reply:
    """Answer every call with one ``finish`` tool call and :data:`_USAGE`."""
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "finish", "arguments": json.dumps({"result": "ok"})},
    }
    base = {"id": "chatcmpl-1", "created": 0, "model": "gpt-4o-mini"}
    if not request.body.get("stream"):
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        return Reply(json_body={
            **base,
            "object": "chat.completion",
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
            "usage": _USAGE,
        })
    base["object"] = "chat.completion.chunk"
    delta = {"role": "assistant", "tool_calls": [{"index": 0, **call}]}
    return Reply(sse_chunks=[
        chat_chunk({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}),
        chat_chunk(
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
        ),
        chat_chunk({**base, "choices": [], "usage": _USAGE}),
        b"data: [DONE]\n\n",
    ])


class _ScriptedModel:
    """Returns one finish call with a fixed token usage, or raises."""

    serves_tools_natively = False  # no native tool set is built for it
    native_tools_exposed = Model.native_tools_exposed  # the base no-op
    # The context policies of the base model: none applies.
    clears_tool_uses_in_bulk = Model.clears_tool_uses_in_bulk
    keeps_reasoning_turns = Model.keeps_reasoning_turns
    compacts_whole_turns = Model.compacts_whole_turns
    response: Any = object()  # what a call returns as the provider's response

    def __init__(
        self, usage: tuple[int, ...], raise_partial: bool = False, raise_unbilled: bool = False
    ) -> None:
        self.model_name = "gpt-4o-mini"
        self.conversation: list[dict[str, Any]] = []
        self.usage = usage
        self.raise_partial = raise_partial
        self.raise_unbilled = raise_unbilled
        self._partial: Any = None

    def generate_and_process_with_tools(
        self,
        function_map: dict[str, Any],
        tools_schema: Any = None,
    ) -> tuple[list[dict[str, Any]], str, Any]:
        if self.raise_partial:
            self._partial = object()
            raise RuntimeError("truncated after billing")
        if self.raise_unbilled:
            raise RuntimeError("connection reset before any usage")
        return [{"name": "finish", "arguments": {"result": "ok"}}], "done", self.response

    def take_partial_usage_response(self) -> Any:
        partial, self._partial = self._partial, None
        return partial

    def add_message_to_conversation(self, role: str, content: str) -> None:
        self.conversation.append({"role": role, "content": content})

    def set_usage_info_for_messages(self, usage_info: str) -> None:
        pass

    def add_function_results_to_conversation_and_return(self, results: Any) -> None:
        pass

    def extract_input_output_token_counts_from_response(self, response: Any) -> tuple[int, ...]:
        return self.usage


def _agent(model: _ScriptedModel, printer: JsonPrinter | None) -> KISSAgent:
    agent = KISSAgent("LlmCallTest")
    agent.model = model  # type: ignore[assignment]
    agent.model_name = model.model_name
    agent.printer = printer  # type: ignore[assignment]
    agent.is_agentic = True
    agent.max_steps = 5
    agent.max_budget = 10.0
    agent.function_map = {"finish": agent.finish}
    agent.messages = []
    agent.step_count = 1
    agent.run_start_timestamp = 0
    agent._cached_tools_schema = None
    return agent


def _recording_printer() -> JsonPrinter:
    printer = JsonPrinter()
    printer._thread_local.task_id = "t-llm-call"
    printer.start_recording()
    return printer


class TestAgentEmitsLlmCall:
    """One ``llm_call`` per model call, priced like the budget."""

    def test_a_run_against_an_endpoint_records_the_usage_it_reports(self) -> None:
        """The provider's usage block, read by the real model, is what the event carries."""
        printer = _recording_printer()
        agent = KISSAgent("LlmCallEndToEnd")
        with ScriptedOpenAIServer(_finish_reply) as server:
            result = agent.run(
                model_name="gpt-4o-mini",
                prompt_template="Say ok.",
                max_steps=3,
                max_budget=1.0,
                verbose=False,
                printer=printer,
                model_config={"base_url": server.base_url, "api_key": "test-key"},
            )
        assert "ok" in result
        (call,) = [e for e in printer.stop_recording() if e["type"] == "llm_call"]
        # OpenAI counts cached tokens inside ``prompt_tokens``.
        assert (call["input_tokens"], call["output_tokens"], call["cache_read"]) == (700, 100, 300)
        expected_cost = calculate_cost("gpt-4o-mini", 700, 100, 300, 0, 0)
        assert call["cost"] == pytest.approx(expected_cost)
        assert call["cost"] == pytest.approx(agent.budget_used)

    def test_event_carries_the_calls_own_tokens_cost_and_duration(self) -> None:
        printer = _recording_printer()
        agent = _agent(_ScriptedModel((1000, 100, 300, 20)), printer)
        assert agent.last_call_usage is None
        agent._execute_step()
        events = printer.stop_recording()
        kinds = [e["type"] for e in events]
        assert kinds.index("llm_call") < kinds.index("usage_info")
        (call,) = [e for e in events if e["type"] == "llm_call"]
        expected_cost = calculate_cost("gpt-4o-mini", 1000, 100, 300, 20, 0)
        assert call["model"] == "gpt-4o-mini"
        assert call["step"] == 1
        assert call["input_tokens"] == 1000
        assert call["output_tokens"] == 100
        assert call["cache_read"] == 300
        assert call["cache_write"] == 20 and "cache_write_long" not in call
        assert "provider" not in call  # the response names none
        assert "ping" not in call  # the step's own call, not a keep-alive ping
        assert call["cost"] == pytest.approx(expected_cost)
        assert call["cost"] == pytest.approx(agent.budget_used)
        assert isinstance(call["duration_ms"], int) and call["duration_ms"] >= 0
        assert call["ts"] > 0
        assert agent.last_call_usage == {
            "input_tokens": 1000,
            "output_tokens": 100,
            "cache_read": 300,
            "cache_write": 20,
            "cost": expected_cost,
            # Always present: the step footer prints it ("stop: unknown"
            # when the response names no reason, as the stub does).
            "stop_reason": None,
        }

    def test_long_lived_cache_writes_are_recorded_beside_the_total(self) -> None:
        # ``cache_write`` stays the total, so a reader that knows nothing of
        # lifetimes still counts every written token; the part written for
        # the provider's long lifetime (an hour on Anthropic, twelve on
        # OpenAI), billed at its own price, is recorded when there is one.
        printer = _recording_printer()
        agent = _agent(_ScriptedModel((1000, 100, 300, 20, 500)), printer)
        agent._execute_step()
        (call,) = [e for e in printer.stop_recording() if e["type"] == "llm_call"]
        assert (call["cache_write"], call["cache_write_long"]) == (520, 500)
        assert call["cost"] == pytest.approx(calculate_cost("gpt-4o-mini", 1000, 100, 300, 20, 500))
        assert agent.last_call_usage is not None
        assert agent.last_call_usage["cache_write_long"] == 500

    def test_the_provider_a_response_names_is_recorded(self) -> None:
        # OpenRouter serves one model id from several upstream providers,
        # each with a prompt cache of its own.
        printer = _recording_printer()
        model = _ScriptedModel((1000, 100, 300, 20))
        model.response = {"provider": "Google"}
        _agent(model, printer)._execute_step()
        (call,) = [e for e in printer.stop_recording() if e["type"] == "llm_call"]
        assert call["provider"] == "Google"

    def test_seven_field_usage_and_no_printer(self) -> None:
        agent = _agent(_ScriptedModel((10, 5, 0, 0, 0, 7, 3)), None)
        agent._execute_step()
        assert agent.last_call_usage is not None
        # Per-call counts include the audio subsets (billed separately).
        assert agent.last_call_usage["input_tokens"] == 17
        assert agent.last_call_usage["output_tokens"] == 8
        assert agent.budget_used == pytest.approx(
            calculate_cost(
                "gpt-4o-mini", 10, 5, 0, 0, 0, num_audio_input_tokens=7, num_audio_output_tokens=3
            )
        )

    def test_billed_failure_emits_and_unbilled_failure_does_not(self) -> None:
        printer = _recording_printer()
        agent = _agent(_ScriptedModel((500, 0, 0, 0), raise_partial=True), printer)
        with pytest.raises(RuntimeError, match="truncated"):
            agent._execute_step()
        billed = [e for e in printer.stop_recording() if e["type"] == "llm_call"]
        assert len(billed) == 1 and billed[0]["input_tokens"] == 500
        assert billed[0]["cost"] == pytest.approx(calculate_cost("gpt-4o-mini", 500, 0, 0, 0, 0))

        printer = _recording_printer()
        agent = _agent(_ScriptedModel((500, 0, 0, 0), raise_unbilled=True), printer)
        with pytest.raises(RuntimeError, match="connection reset"):
            agent._execute_step()
        assert [e for e in printer.stop_recording() if e["type"] == "llm_call"] == []
        assert agent.last_call_usage is None

    def test_non_agentic_generation_emits_too(self) -> None:
        """``_run_non_agentic`` (non-agentic and whole-task runs) is a billed call."""
        model = _ScriptedModel((200, 40, 0, 0))
        model.generate = lambda: ("plain answer", object())  # type: ignore[attr-defined]
        printer = _recording_printer()
        agent = _agent(model, printer)
        agent.step_count = 0
        assert agent._run_non_agentic() == "plain answer"
        (call,) = [e for e in printer.stop_recording() if e["type"] == "llm_call"]
        assert call["input_tokens"] == 200 and call["output_tokens"] == 40
        assert call["step"] == 1
        assert call["cost"] == pytest.approx(calculate_cost("gpt-4o-mini", 200, 40, 0, 0, 0))

        failing = _ScriptedModel((300, 0, 0, 0))

        def raise_after_billing() -> Any:
            failing._partial = object()
            raise RuntimeError("timed out")

        failing.generate = raise_after_billing  # type: ignore[attr-defined]
        printer = _recording_printer()
        agent = _agent(failing, printer)
        with pytest.raises(RuntimeError, match="timed out"):
            agent._run_non_agentic()
        (call,) = [e for e in printer.stop_recording() if e["type"] == "llm_call"]
        assert call["input_tokens"] == 300

    def test_printer_coerces_malformed_fields(self) -> None:
        printer = _recording_printer()
        printer.print("", type="llm_call", model=None, cost=None, step=None)
        (call,) = [e for e in printer.stop_recording() if e["type"] == "llm_call"]
        assert call["model"] == "" and call["cost"] == 0.0 and call["step"] == 0
        assert call["input_tokens"] == 0 and call["duration_ms"] == 0

    def test_printer_keeps_the_transcription_fee_of_a_call(self) -> None:
        """A Whisper fee inside ``cost`` is recorded beside it, and only when there is one.

        ``cost - transcription_cost`` is what the call's tokens cost: the
        figure a recomputation of the event from its tokens must give.
        """
        printer = _recording_printer()
        tokens = calculate_cost("gpt-4o-mini", 500, 20, 0, 0, 0)
        printer.print(
            "",
            type="llm_call",
            model="gpt-4o-mini",
            step=1,
            input_tokens=500,
            output_tokens=20,
            cost=tokens + 0.0042,
            transcription_cost=0.0042,
        )
        printer.print("", type="llm_call", model="gpt-4o-mini", step=2, cost=tokens)
        for unusable in (0, 0.0, None, "", "n/a", float("nan"), -1.0):
            printer.print(
                "",
                type="llm_call",
                model="gpt-4o-mini",
                step=3,
                cost=tokens,
                transcription_cost=unusable,
            )
        with_fee, *without_fee = [e for e in printer.stop_recording() if e["type"] == "llm_call"]
        assert with_fee["transcription_cost"] == 0.0042
        assert with_fee["cost"] - with_fee["transcription_cost"] == pytest.approx(tokens)
        assert len(without_fee) == 8
        assert all("transcription_cost" not in event for event in without_fee)

    def test_a_stop_anywhere_in_the_settlement_bills_a_transcription_fee_exactly_once(self) -> None:
        """A Stop injected at any line of the fee's accounting neither loses nor doubles it.

        A Stop is a ``KeyboardInterrupt`` raised asynchronously in the
        task thread, so it can land between any two lines.  The fee and
        the mark that says it is billed are published by ONE store of the
        usage totals: before it the fee is still owed and the end of the
        run (``_bill_unclaimed_transcription_fees``, called twice here)
        bills it; after it nothing is owed.  Every line of the three
        methods is tried, for a fee settled with a model call and for
        one settled as the run ends, until a trial runs through with no
        Stop: reaching the safety cap first fails the test.  Stops land
        before the store on both routes, and after it too as the run
        ends (the model call's store is its last line).
        """
        fee = 90 * WHISPER_USD_PER_SECOND
        tokens = calculate_cost("gpt-4o-mini", 500, 20, 0, 0, 0)
        settlement = {
            KISSAgent._update_tokens_and_budget_from_response.__code__,
            KISSAgent._unbilled_transcription_fees.__code__,
            KISSAgent._bill_unclaimed_transcription_fees.__code__,
        }
        # Whether anything was billed when the Stop landed, per stopped trial.
        billed_at_stop: dict[str, set[bool]] = {"call": set(), "end": set()}
        for settled_with, billed_seen in billed_at_stop.items():
            for stop_at in range(1, 5000):
                agent = _agent(_ScriptedModel((500, 20, 0, 0)), None)
                lines = 0

                def stop_at_the_line(frame: Any, event: str, arg: Any) -> Any:
                    nonlocal lines
                    if frame.f_code not in settlement:
                        return None
                    if event == "line":
                        lines += 1
                        if lines == stop_at:  # noqa: B023 - called within this iteration
                            raise KeyboardInterrupt
                    return stop_at_the_line

                tracer = sys.gettrace()
                stopped = False
                with collect_transcription_fees() as agent._transcription_fees:
                    _record_transcription_fee(SimpleNamespace(usage=None, duration=90))
                    sys.settrace(stop_at_the_line)
                    try:
                        if settled_with == "call":
                            agent._update_tokens_and_budget_from_response(object())
                        else:
                            agent._bill_unclaimed_transcription_fees()
                    except KeyboardInterrupt:
                        stopped = True
                    finally:
                        sys.settrace(tracer)
                settled_at_stop = agent.budget_used > 0
                agent._bill_unclaimed_transcription_fees()
                agent._bill_unclaimed_transcription_fees()
                call_billed = agent.total_tokens_used == 520
                assert agent.budget_used == pytest.approx(fee + (tokens if call_billed else 0.0)), (
                    settled_with,
                    stop_at,
                )
                # Zeroing the counters does not make the fee owed again.
                agent.reset_usage()
                agent._bill_unclaimed_transcription_fees()
                assert agent.budget_used == 0.0, (settled_with, stop_at)
                if not stopped:
                    assert call_billed == (settled_with == "call")
                    break
                billed_seen.add(settled_at_stop)
            else:
                pytest.fail(f"no trial of {settled_with!r} ran without a Stop")
        assert billed_at_stop == {"call": {False}, "end": {False, True}}


class TestObservedCallCosts:
    """The autorouter reads the persisted events back per model."""

    def setup_method(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.saved = redirect_persistence(self.tmpdir)
        self.saved_home = os.environ.get("KISS_HOME")
        os.environ["KISS_HOME"] = str(th._KISS_DIR)

    def teardown_method(self) -> None:
        th._close_thread_db()
        restore_persistence(self.saved)
        if self.saved_home is None:
            os.environ.pop("KISS_HOME", None)
        else:
            os.environ["KISS_HOME"] = self.saved_home
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    @staticmethod
    def _call(
        model: str, cost: float, inp: int, out: int, cache: int, ms: int, cache_write: int = 0
    ) -> dict[str, Any]:
        return {
            "type": "llm_call",
            "model": model,
            "step": 1,
            "duration_ms": ms,
            "input_tokens": inp,
            "output_tokens": out,
            "cache_read": cache,
            "cache_write": cache_write,
            "cost": cost,
        }

    def test_aggregates_recent_tasks_per_model(self) -> None:
        assert observed_call_costs() == "[]"  # no database yet
        recent, _ = th._add_task("recent task")
        other, _ = th._add_task("another recent task")
        old, _ = th._add_task("old task")
        th._get_db().execute(
            "UPDATE task_history SET timestamp = timestamp - 30 * 86400 WHERE id = ?", (old,)
        )
        th._get_db().commit()
        events: list[tuple[str, dict[str, object]]] = [
            (recent, self._call("m1", 0.02, 100, 10, 100, 2000)),
            # 250 uncached + 50 cache-write tokens: both are prompt tokens.
            (recent, self._call("m1", 0.04, 250, 30, 100, 4000, cache_write=50)),
            (other, self._call("m2", 0.001, 50, 5, 0, 500)),
            (other, {"type": "tool_call", "name": "Bash", "extras": {"x": "llm_call"}}),
            (other, {"type": "llm_call", "model": ""}),
            (old, self._call("m1", 9.0, 1, 1, 0, 1)),
        ]
        for task_id, event in events:
            th._append_chat_event(event, task_id=task_id)
        th._flush_chat_events()
        report = json.loads(observed_call_costs(days=7))
        assert [r["model"] for r in report] == ["m1", "m2"]
        m1 = report[0]
        assert m1["calls"] == 2 and m1["tasks"] == 1
        assert m1["total_usd"] == pytest.approx(0.06)
        assert m1["mean_usd_per_call"] == pytest.approx(0.03)
        assert m1["median_usd_per_call"] == pytest.approx(0.03)
        assert m1["mean_input_tokens"] == 300  # (100+100 + 300+100) / 2
        assert m1["mean_output_tokens"] == 20
        assert m1["cache_read_share"] == pytest.approx(200 / 600, abs=1e-3)
        assert m1["mean_seconds"] == 3.0
        assert report[1]["cache_read_share"] == 0.0
        only = json.loads(observed_call_costs(days=7, model="m2"))
        assert [r["model"] for r in only] == ["m2"]
        # A window reaching the old task counts its call too.
        wide = json.loads(observed_call_costs(days=60, model="m1"))
        assert wide[0]["calls"] == 3
        assert json.loads(observed_call_costs(model="nonesuch")) == []
        # Compact JSON and an escaped type count; a damaged row, an array,
        # a cost that is no usable number and tokens whose sum overflows a
        # float are skipped without dropping the other rows.
        db = th._get_db()
        for seq, raw in enumerate((
            '{"type":"llm_call","model":"m3","cost":1.25}',
            '{"type":"llm\\u005fcall","model":"m3","cost":0.75}',
            '{"type": "llm_call", "model": "m2", "cost": 0.5',
            '[{"type": "llm_call", "model": "m2", "cost": 0.5}]',
            '{"type": "llm_call", "model": "m2", "cost": "lots"}',
            '{"type": "llm_call", "model": "m2", "cost": true}',
            '{"type": "llm_call", "model": "m2", "cost": false}',
            '{"type": "llm_call", "model": "m2", "cost": ""}',
            '{"type": "llm_call", "model": "m2", "cost": null}',
            '{"type": "llm_call", "model": "m2", "cost": {}}',
            '{"type": "llm_call", "model": "m2", "cost": -1}',
            '{"type": "llm_call", "model": "m2", "cost": 1e999}',
            '{"type": "llm_call", "model": "m2", "cost": 1' + "0" * 400 + "}",
            '{"type": "llm_call", "model": "m2", "cost": 1' + "0" * 5000 + "}",
            '{"type": "llm_call", "model": "m4", "input_tokens": 1e308, "cache_write": 1e308}',
        ), start=1000):
            db.execute(
                "INSERT INTO events (task_id, seq, event_json, timestamp) VALUES (?, ?, ?, 0)",
                (other, seq, raw),
            )
        # More than 5,000 newer tasks without calls hide no older call.
        columns = [r[1] for r in db.execute("PRAGMA table_info(task_history)")]
        copied = ", ".join(columns[2:])
        db.execute(
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 5001) "
            f"INSERT INTO task_history ({', '.join(columns)}) "
            f"SELECT 'pad' || i, timestamp + 60, {copied} FROM n, task_history WHERE id = ?",
            (recent,),
        )
        db.commit()
        report = {r["model"]: r for r in json.loads(observed_call_costs(days=7))}
        assert report["m3"]["calls"] == 2 and report["m3"]["total_usd"] == 2.0
        assert report["m2"]["calls"] == 1 and report["m1"]["calls"] == 2
        assert "m4" not in report
