# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: RelentlessAgent must include the summarizer's cost.

When an executor sub-session exhausts its step limit, ``RelentlessAgent``
invokes a separate :class:`KISSAgent` summarizer to compress the
trajectory into a continuation summary. The summarizer's own model
calls cost real money. Before the fix, that cost was silently dropped:
:meth:`RelentlessAgent.perform_task` only added
``executor.budget_used`` (and ``executor.total_tokens_used`` /
``step_count``) to the parent agent's running totals and never folded
in ``summarizer_agent.budget_used``.

This test starts the scripted local chat-completions server
(``local_model_server``), distinguishes summarizer requests from
executor requests by inspecting the prompt body, and verifies that
every HTTP call the agent makes is reflected in ``agent.budget_used``
and ``agent.total_tokens_used``. No mocks, patches, fakes, or doubles.
"""

from __future__ import annotations

import contextlib
import json
import tempfile

import pytest

from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.core.kiss_error import KISSError
from kiss.core.models.model_info import calculate_cost
from kiss.tests.agents.sorcar.local_model_server import ScriptedHandler, serve, tool_call_body
from kiss.tests.core.models.openai_sse_harness import (
    Reply,
    Request,
    ScriptedOpenAIServer,
    chat_chunk,
)
from kiss.tests.server.parallel_agent_harness import CapturePrinter

_PROMPT_TOKENS = 1000
_COMPLETION_TOKENS = 100
_MODEL = "gpt-4o-mini"


def _is_summarizer(request: object) -> bool:
    """Whether a request body is the summarizer's (its prompt names it)."""
    return "Summarizer" in json.dumps(request)


class _SummarizerRoutingHandler(ScriptedHandler):
    """Summarizer prompts get a ``finish`` call; executor prompts loop on ``noop``."""

    def do_POST(self) -> None:  # noqa: N802
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        cls = type(self)
        with cls.lock:
            cls.requests.append(request)
        if _is_summarizer(request):
            body = tool_call_body(
                "finish", {"result": "summary-from-test"}, _PROMPT_TOKENS, _COMPLETION_TOKENS
            )
        else:
            body = tool_call_body("noop", {}, _PROMPT_TOKENS, _COMPLETION_TOKENS)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TestRelentlessAgentSummarizerBudgetIncluded:
    """The summarizer's model cost must be added to ``agent.budget_used``."""

    def test_summarizer_cost_added_to_total_budget(self) -> None:
        """Force at least one executor → summarizer cycle and verify
        ``budget_used`` equals the cost of every HTTP call the agent made.

        With ``max_steps=3`` the executor's ``_check_limits`` raises
        ``KISSError`` once ``step_count > 3``. Because no cause is
        chained and ``step_count > 1``, ``perform_task`` enters the
        summarizer branch; the summarizer immediately calls ``finish``
        with ``success=True`` and the session returns
        ``is_continue=True``. The for-loop then exits after
        ``max_sub_sessions=1`` and raises the exhaustion ``KISSError``.

        Total expected cost = (executor_calls + summarizer_calls) * cost_per_call.
        Before the fix, ``summarizer_agent.budget_used`` was dropped, so
        ``agent.budget_used`` equalled only the executor portion.
        """
        agent = RelentlessAgent("summarizer-budget-undercount")
        with (
            tempfile.TemporaryDirectory() as td,
            serve([], _SummarizerRoutingHandler) as (url, requests),
            pytest.raises(KISSError),
        ):
            agent.run(
                model_name=_MODEL,
                prompt_template="Do nothing forever.",
                max_steps=3,
                max_budget=1.00,
                max_sub_sessions=1,
                work_dir=td,
                verbose=False,
                model_config={"base_url": url, "api_key": "test-key"},
            )

        summarizer_calls = sum(1 for request in requests if _is_summarizer(request))
        executor_calls = len(requests) - summarizer_calls

        assert executor_calls > 0, "executor never called the model"
        assert summarizer_calls > 0, (
            "summarizer never called the model — the test cannot prove the "
            "undercount because there was no summarizer cost to drop"
        )

        cost_per_call = calculate_cost(_MODEL, _PROMPT_TOKENS, _COMPLETION_TOKENS)
        expected_budget = (executor_calls + summarizer_calls) * cost_per_call
        executor_only_budget = executor_calls * cost_per_call

        assert agent.budget_used == pytest.approx(expected_budget, rel=1e-6), (
            f"budget undercount detected: agent.budget_used="
            f"${agent.budget_used:.6f} but expected ${expected_budget:.6f} "
            f"(executor-only would be ${executor_only_budget:.6f}). "
            f"Executor calls: {executor_calls}, summarizer calls: "
            f"{summarizer_calls}, cost/call: ${cost_per_call:.6f}."
        )

        expected_tokens = (
            (executor_calls + summarizer_calls) * (_PROMPT_TOKENS + _COMPLETION_TOKENS)
        )
        assert agent.total_tokens_used == expected_tokens, (
            f"token undercount: agent.total_tokens_used={agent.total_tokens_used} "
            f"but expected {expected_tokens}"
        )


def _streamed_tool_call(name: str, arguments: str) -> Reply:
    """A streamed Chat Completions turn making one tool call, with usage.

    A printer installs a token callback, so the agent streams; the
    plain-JSON handler above only serves non-streamed calls.
    """
    base = {"id": "chatcmpl-s", "object": "chat.completion.chunk", "created": 0, "model": _MODEL}
    call = {
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }
    return Reply(
        sse_chunks=[
            chat_chunk(
                {
                    **base,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "tool_calls": [call]},
                            "finish_reason": None,
                        }
                    ],
                }
            ),
            chat_chunk(
                {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
            ),
            chat_chunk(
                {
                    **base,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": _PROMPT_TOKENS,
                        "completion_tokens": _COMPLETION_TOKENS,
                        "total_tokens": _PROMPT_TOKENS + _COMPLETION_TOKENS,
                    },
                }
            ),
            b"data: [DONE]\n\n",
        ]
    )


def _streaming_responder(request: Request) -> Reply:
    """Summarizer prompts get ``finish``; executor prompts loop on ``noop``."""
    if _is_summarizer(request.body):
        args = json.dumps({"result": "summary-from-test"})
        return _streamed_tool_call("finish", args)
    return _streamed_tool_call("noop", "{}")


class TestSummarizerUsageEventsStayCumulative:
    """The summarizer's ``usage_info`` events must include the failed session.

    Bug: the failed session's spend was banked before the summarizer ran,
    but the printer offsets were only re-based at the next session start,
    so the summarizer's events showed the task cost dropping by the whole
    failed session (production task ``f8816a13``: $30.68 -> $9.35).
    """

    def test_displayed_cost_never_decreases(self) -> None:
        printer = CapturePrinter()
        agent = RelentlessAgent("summarizer-offsets")
        with ScriptedOpenAIServer(_streaming_responder) as server:
            with tempfile.TemporaryDirectory() as td:
                # With a printer the exhausted run reports its failure as
                # a result instead of raising; either way is fine here.
                with contextlib.suppress(KISSError):
                    agent.run(
                        model_name=_MODEL,
                        prompt_template="Do nothing forever.",
                        max_steps=3,
                        max_budget=1.00,
                        max_sub_sessions=1,
                        work_dir=td,
                        verbose=False,
                        printer=printer,
                        model_config={"base_url": server.base_url, "api_key": "test-key"},
                    )
        costs = [float(e["cost"].lstrip("$")) for e in printer.events_of_type("usage_info")]
        per_call = calculate_cost(_MODEL, _PROMPT_TOKENS, _COMPLETION_TOKENS)
        # Three executor steps, then at least one summarizer step.
        assert len(costs) >= 4
        assert costs == sorted(costs)
        assert costs[-1] == pytest.approx(agent.budget_used, abs=1e-4)
        assert agent.budget_used == pytest.approx(len(costs) * per_call)
