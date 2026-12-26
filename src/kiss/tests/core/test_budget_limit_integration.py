# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: budget limit enforcement via real HTTP calls.

Runs KISSAgent.run() against a real local server that speaks the OpenAI
chat-completions protocol (the harness of
``kiss.tests.core.test_budget_enforcement_e2e``, which also covers the
over-budget stop itself).  The agent makes real HTTP requests and
accumulates cost from the usage data in the responses, exactly as in
production.

The RelentlessAgent cross-sub-session half of this contract lives in
``kiss.tests.agents.sorcar.test_budget_limit_integration``.

No mocks, patches, fakes, or test doubles.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler

import pytest

from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import KISSError
from kiss.tests.core.test_budget_enforcement_e2e import (
    _CHEAP,
    _ExpensiveNoopHandler,
    _read_body,
    _send_json,
    _start_server,
    _tool_call_response,
)


class _CheapFinishHandler(BaseHTTPRequestHandler):
    """Always returns a ``finish`` tool call costing a fraction of a cent."""

    def do_POST(self) -> None:  # noqa: N802
        _read_body(self)
        _send_json(self, _tool_call_response("finish", '{"result": "done"}', *_CHEAP))

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


class TestBudgetLimitViaRealHTTP:
    """KISSAgent.run() against max_budget through real HTTP calls."""

    def test_budget_exceeded_includes_agent_name(self) -> None:
        """The KISSError message must include the agent's name."""
        srv, url = _start_server(_ExpensiveNoopHandler)

        def noop() -> str:
            """A no-op tool."""
            return "ok"

        try:
            agent = KISSAgent("my-named-agent")
            with pytest.raises(KISSError, match="my-named-agent") as exc_info:
                agent.run(
                    model_name="gpt-4o-mini",
                    prompt_template="Call noop.",
                    tools=[noop],
                    is_agentic=True,
                    max_steps=50,
                    max_budget=0.01,
                    verbose=False,
                    model_config={"base_url": url, "api_key": "test-key"},
                )
            assert "budget exceeded" in str(exc_info.value).lower()
        finally:
            srv.shutdown()

    def test_sufficient_budget_allows_finish(self) -> None:
        """With a large enough budget the agent finishes without a budget error."""
        srv, url = _start_server(_CheapFinishHandler)
        try:
            agent = KISSAgent("budget-ok")
            result = agent.run(
                model_name="gpt-4o-mini",
                prompt_template="Finish immediately.",
                is_agentic=True,
                max_steps=10,
                max_budget=10.0,
                verbose=False,
                model_config={"base_url": url, "api_key": "test-key"},
            )
            assert result == "done"
            assert agent.budget_used < 10.0
        finally:
            srv.shutdown()
