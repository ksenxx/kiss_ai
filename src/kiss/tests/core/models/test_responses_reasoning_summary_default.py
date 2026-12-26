# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression tests: Responses-API requests must opt in to reasoning summaries.

OpenAI's Responses API returns reasoning items with EMPTY ``summary``
arrays — and emits zero ``response.reasoning_summary_text.delta`` stream
events — unless the request explicitly opts in with
``reasoning: {"summary": "auto"}``.  Without the opt-in, gpt-5.x /
o-series agentic runs never reveal a single thinking token even though
the stream consumer handles the summary events correctly.

This is the exact analogue of the Anthropic claude-fable-5 bug where
``thinking: {"type": "adaptive"}`` without ``display: "summarized"``
silently produced empty thinking blocks.

Contract locked in by these tests:

* Whenever a ``reasoning.effort`` is sent (default from MODEL_INFO
  ``thinking`` level, explicit ``reasoning_effort``, or a caller-native
  ``reasoning: {"effort": ...}`` dict), the wire request must also carry
  ``reasoning.summary`` (default ``"auto"``).
* A caller-supplied ``reasoning.summary`` always wins over the default.
* Models without any reasoning effort must NOT get a ``reasoning`` dict.
* The v1 → v2 Responses delegation path inherits the same default.
* Once the request opts in, streamed summary deltas flow through
  thinking_callback/token_callback end to end.

Uses the real loopback server of ``test_openai_compatible_model2`` that
captures the wire JSON — no mocks, patches, fakes, or test doubles.
"""

# ruff: noqa: F811 — every test takes the imported ``capture_server`` fixture.

from __future__ import annotations

from kiss.core.models.openai_compatible_model import OpenAICompatibleModel
from kiss.core.models.openai_compatible_model2 import OpenAICompatibleModel2
from kiss.tests.core.models.test_openai_compatible_model2 import (
    _ECHO_TOOL_CHAT_SCHEMA,
    _CapturingHandler,
    _echo,
    _last_body,
    _reasoning_stream_sse_body,
    _text_response_json,
    capture_server,  # noqa: F401 — pytest fixture
)


class TestReasoningSummaryDefault:
    """Every request carrying reasoning.effort must also opt in to summaries."""

    def test_default_effort_gets_summary_auto(self, capture_server: str) -> None:
        """gpt-5.5 (thinking level in MODEL_INFO) → reasoning.summary=auto."""
        m = OpenAICompatibleModel2(
            "gpt-5.5", base_url=capture_server, api_key="k"
        )
        m.initialize("hi")
        m.generate()
        body = _last_body()
        assert body.get("reasoning") == {"effort": "high", "summary": "auto"}, (
            "Without reasoning.summary the API returns EMPTY reasoning "
            "summaries and no thinking tokens are ever revealed"
        )

    def test_tools_request_gets_summary_auto(self, capture_server: str) -> None:
        """Agentic turns (tools attached) must also carry summary=auto."""
        m = OpenAICompatibleModel2(
            "gpt-5.5-xhigh", base_url=capture_server, api_key="k"
        )
        m.initialize("hi")
        _CapturingHandler.next_response_body = _text_response_json().encode()
        m.generate_and_process_with_tools(
            function_map={"echo": _echo},
            tools_schema=_ECHO_TOOL_CHAT_SCHEMA,
        )
        body = _last_body()
        assert body.get("tools"), "tools must be on the wire"
        assert body.get("reasoning") == {"effort": "xhigh", "summary": "auto"}

    def test_caller_supplied_summary_wins(self, capture_server: str) -> None:
        """An explicit reasoning.summary from model_config is never overridden."""
        m = OpenAICompatibleModel2(
            "gpt-5.5",
            base_url=capture_server,
            api_key="k",
            model_config={
                "reasoning_effort": "low",
                "reasoning": {"summary": "detailed"},
            },
        )
        m.initialize("hi")
        m.generate()
        body = _last_body()
        assert body.get("reasoning") == {"effort": "low", "summary": "detailed"}

    def test_native_reasoning_effort_shape_gets_summary(
        self, capture_server: str
    ) -> None:
        """Caller-native ``reasoning: {"effort": ...}`` also gets summary=auto.

        gpt-4o has no default thinking level, so the only reasoning config
        is the caller's native dict — the summary default must still apply.
        """
        m = OpenAICompatibleModel2(
            "gpt-4o",
            base_url=capture_server,
            api_key="k",
            model_config={"reasoning": {"effort": "high"}},
        )
        m.initialize("hi")
        m.generate()
        body = _last_body()
        assert body.get("reasoning") == {"effort": "high", "summary": "auto"}

    def test_caller_config_not_mutated(self, capture_server: str) -> None:
        """Adding the summary default must not mutate the caller's dict."""
        native = {"effort": "high"}
        m = OpenAICompatibleModel2(
            "gpt-4o",
            base_url=capture_server,
            api_key="k",
            model_config={"reasoning": native},
        )
        m.initialize("hi")
        m.generate()
        assert native == {"effort": "high"}, "caller config was mutated"

    def test_non_reasoning_model_gets_no_reasoning_dict(
        self, capture_server: str
    ) -> None:
        """gpt-4o without any reasoning config must not send reasoning at all."""
        m = OpenAICompatibleModel2(
            "gpt-4o", base_url=capture_server, api_key="k"
        )
        m.initialize("hi")
        m.generate()
        assert "reasoning" not in _last_body()


class TestV1DelegationInheritsSummary:
    """v1 agentic runs delegated to /responses must carry summary=auto too."""

    def test_delegated_request_has_summary_auto(self, capture_server: str) -> None:
        """OpenAICompatibleModel with use_responses_api → summary on the wire."""
        _CapturingHandler.next_response_body = _text_response_json().encode()
        m = OpenAICompatibleModel(
            "gpt-5.5-xhigh",
            base_url=capture_server,
            api_key="k",
            model_config={"use_responses_api": True},
        )
        m.initialize("hi")

        m.generate_and_process_with_tools({"echo": _echo})
        body = _last_body()
        assert body.get("reasoning", {}).get("summary") == "auto", (
            "v1 → v2 delegation lost the reasoning summary opt-in"
        )
        assert body.get("reasoning", {}).get("effort") == "xhigh"


class TestSummaryStreamEndToEnd:
    """Full pipe: request opts in AND streamed summaries reach the callbacks."""

    def test_stream_reveals_thinking_and_request_opted_in(
        self, capture_server: str
    ) -> None:
        """Thinking tokens flow end-to-end once the request carries summary."""
        tokens: list[str] = []
        thinking_events: list[bool] = []
        m = OpenAICompatibleModel2(
            "gpt-5.5",
            base_url=capture_server,
            api_key="k",
            token_callback=tokens.append,
            thinking_callback=thinking_events.append,
        )
        m.initialize("hi")
        _CapturingHandler.next_response_body = _reasoning_stream_sse_body(
            thinking="THINK-DELTA", text="the answer"
        )
        text, _resp = m.generate()
        assert text == "the answer"
        assert thinking_events[:1] == [True]
        assert thinking_events[-1] is False
        assert "THINK-DELTA" in "".join(tokens)
        body = _last_body()
        assert body.get("reasoning", {}).get("summary") == "auto"
