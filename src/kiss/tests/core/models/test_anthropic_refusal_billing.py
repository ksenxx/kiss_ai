# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: a refused Claude request costs what Anthropic bills for it.

https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
("How refusals are billed", read 2026-12-02; "These billing rules apply on
every platform"):

* a refusal that arrives before any output (``content`` is empty) is billed
  like any other request only when its ``stop_details.category`` is
  ``"bio"``, ``"frontier_llm"`` or ``"reasoning_extraction"``; in any other
  category, or with a ``null`` category, it is not billed, though its
  token counts still appear in ``usage``;
* a mid-stream refusal bills the input tokens and the output already
  streamed at normal rates.

No mocks: a local server speaks the Messages SSE wire format (and
Bedrock's binary event stream) to the real SDK clients under a real
``KISSAgent``, and a stand-in ``claude`` executable replays a
``stream-json`` turn to the real ``ClaudeCodeModel``.  Every request is
refused and the agent is pinned to its model, so it states the task's
context, asks once more and ends the run on the second refusal: two
refused calls are accounted per run.

The Claude Code CLI was not installed where these tests were written, so
the ``cc/`` streams are built from the documented shapes (the CLI's
``stream_event`` wraps the raw API stream event, and ``stop_details``
arrives on the ``message_delta``), not captured from a refused CLI turn.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from kiss.core import config as config_module
from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import KISSError, ModelRefusalError
from kiss.core.models import model_families
from kiss.core.models.claude_code_model import ClaudeCodeModel
from kiss.core.models.model_info import calculate_cost
from kiss.tests.core.models.anthropic_sse_harness import ScriptedAnthropicServer, sse
from kiss.tests.core.models.test_bedrock_claude import (
    _AWS_FIELDS,
    _BEDROCK_CONTENT_TYPE,
    bedrock_stream,
)
from kiss.tests.core.models.test_bedrock_cost_end_to_end import _RecordingPrinter
from kiss.tests.core.models.test_cli_subprocess_lifecycle import install_cli

_MODEL = "claude-fable-5-2"
_BEDROCK_MODEL = "bedrock/us.anthropic.claude-fable-5-1"
_FALLBACK = "claude-opus-4-8"
# Prompt-side usage of every scripted request.  The production refusal
# that ``test_anthropic_refusal_fallback.py`` replays reported output
# tokens with an empty content, so the refusals here do too.
_USAGE = {
    "input_tokens": 412,
    "cache_read_input_tokens": 2_000,
    "cache_creation_input_tokens": 1_000,
    "cache_creation": {"ephemeral_5m_input_tokens": 1_000, "ephemeral_1h_input_tokens": 0},
}
_COUNTS = (412, 9, 2_000, 1_000)  # input, output, cache read, cache write


def _refusal(category: str | None) -> dict[str, Any]:
    """The final ``delta`` of a refusal in *category* (``None``: no named category)."""
    explanation = None if category is None else f"This request was declined ({category})."
    details = {"type": "refusal", "category": category, "explanation": explanation}
    return {"stop_reason": "refusal", "stop_details": details}


def _request(
    stop: dict[str, Any],
    text: str = "",
    usage_extra: dict[str, Any] | None = None,
    model: str = _MODEL,
) -> list[dict[str, Any]]:
    """The Messages stream events of one request.

    Args:
        stop: The final ``message_delta``'s ``delta``: the ``stop_reason``
            and, for a refusal, its ``stop_details`` (:func:`_refusal`).
        text: Output streamed before the stop; empty for a refusal
            before any output.
        usage_extra: Price modifiers the usage reports (``speed``,
            ``inference_geo``).
        model: The model the ``message_start`` names.
    """
    message: dict[str, Any] = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [],
        "model": model,
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {**_USAGE, **(usage_extra or {}), "output_tokens": 1},
    }
    events: list[dict[str, Any]] = [{"type": "message_start", "message": message}]
    if text:
        block = {"type": "text", "text": ""}
        delta = {"type": "text_delta", "text": text}
        events += [
            {"type": "content_block_start", "index": 0, "content_block": block},
            {"type": "content_block_delta", "index": 0, "delta": delta},
            {"type": "content_block_stop", "index": 0},
        ]
    final = {"stop_sequence": None, **stop}
    events += [
        {"type": "message_delta", "delta": final, "usage": {"output_tokens": _COUNTS[1]}},
        {"type": "message_stop"},
    ]
    return events


def _refused_twice(
    monkeypatch: pytest.MonkeyPatch, model: str, events: list[dict[str, Any]]
) -> tuple[KISSAgent, list[dict[str, Any]]]:
    """Run a real agent on *model* whose every request is answered with *events*.

    Returns:
        The agent and the ``llm_call`` events it emitted.
    """
    # The run stays on its model whatever providers this machine has keys
    # for, so the refusal is retried once and the second one is final.
    monkeypatch.setenv(model_families.PIN_TASK_MODEL_ENV, "1")
    chunks = [sse(event["type"], event) for event in events]
    if model.startswith("bedrock/"):
        for field in _AWS_FIELDS:
            monkeypatch.setattr(config_module.DEFAULT_CONFIG, field, "")
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, "AWS_BEARER_TOKEN_BEDROCK", "token")
        server = ScriptedAnthropicServer(bedrock_stream(chunks), content_type=_BEDROCK_CONTENT_TYPE)
        monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", server.base_url)
    else:
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "sk-test")
        server = ScriptedAnthropicServer(chunks)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", server.base_url)
    printer = _RecordingPrinter()
    with server:
        agent = KISSAgent("refusal-billing")
        with pytest.raises(ModelRefusalError):
            agent.run(
                model_name=model,
                prompt_template="hi",
                max_steps=5,
                max_budget=1.0,
                verbose=False,
                printer=printer,
            )
        assert len(server.requests) == 2
    return agent, [event for event in printer.events if event["type"] == "llm_call"]


def _check_two_refused_calls(agent: KISSAgent, calls: list[dict[str, Any]], cost: float) -> None:
    """Both refused calls record their tokens and cost *cost* each."""
    assert [call["stop_reason"] for call in calls] == ["refusal", "refusal"]
    for call in calls:
        tokens = (call["input_tokens"], call["output_tokens"], call["cache_read"])
        assert (*tokens, call["cache_write"]) == _COUNTS
        assert call["cost"] == pytest.approx(cost)
    assert agent.total_tokens_used == 2 * sum(_COUNTS)
    assert agent.budget_used == pytest.approx(2 * cost)


@pytest.mark.parametrize(
    ("stop", "text", "usage_extra", "factor"),
    [
        # Before any output and not billed: no stop_details (the stream
        # ``test_anthropic_refusal_fallback.py`` replays), a null one, a
        # null category, the unbilled categories of the page's table, a
        # category the table does not list yet, and fast mode, which has
        # nothing to double.
        ({"stop_reason": "refusal"}, "", {}, 0.0),
        ({"stop_reason": "refusal", "stop_details": None}, "", {}, 0.0),
        (_refusal(None), "", {}, 0.0),
        (_refusal("cyber"), "", {}, 0.0),
        (_refusal("general_harms"), "", {}, 0.0),
        (_refusal("not_in_the_table_yet"), "", {}, 0.0),
        (_refusal("cyber"), "", {"speed": "fast"}, 0.0),
        # Before any output in a billed category: like any other request,
        # price modifiers included.
        (_refusal("bio"), "", {}, 1.0),
        (_refusal("frontier_llm"), "", {}, 1.0),
        (_refusal("reasoning_extraction"), "", {}, 1.0),
        (_refusal("bio"), "", {"speed": "fast", "inference_geo": "us"}, 2.2),
        # Mid-stream: the input and the output already streamed are
        # billed whatever the category.
        (_refusal("cyber"), "Hello..", {}, 1.0),
        (_refusal(None), "Hello..", {"speed": "fast"}, 2.0),
    ],
)
def test_refusal_on_the_api_is_billed_by_its_timing_and_category(
    monkeypatch: pytest.MonkeyPatch,
    stop: dict[str, Any],
    text: str,
    usage_extra: dict[str, Any],
    factor: float,
) -> None:
    """Each refused call costs the catalog rate times *factor*; its tokens are recorded."""
    agent, calls = _refused_twice(monkeypatch, _MODEL, _request(stop, text, usage_extra))
    _check_two_refused_calls(agent, calls, calculate_cost(_MODEL, *_COUNTS) * factor)


@pytest.mark.parametrize(("category", "factor"), [(None, 0.0), ("cyber", 0.0), ("bio", 1.0)])
def test_refusal_on_bedrock_follows_the_same_rule(
    monkeypatch: pytest.MonkeyPatch, category: str | None, factor: float
) -> None:
    """The rule applies on every platform; Bedrock's own rates price a billed refusal."""
    agent, calls = _refused_twice(monkeypatch, _BEDROCK_MODEL, _request(_refusal(category)))
    _check_two_refused_calls(agent, calls, calculate_cost(_BEDROCK_MODEL, *_COUNTS) * factor)


# The stand-in ``claude``: replays the stream-json turn in KISS_TEST_STREAM.
_CLAUDE_REPLAYS_A_TURN = """
    import os
    import sys

    sys.stdin.read()
    sys.stdout.write(os.environ["KISS_TEST_STREAM"])
"""


def _cc_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, events: list[dict[str, Any]], result: bool
) -> ClaudeCodeModel:
    """A ``cc/`` model, paid by an API key, whose CLI streams the API *events* of one turn.

    Args:
        tmp_path: Where the stand-in CLI is installed.
        monkeypatch: Sets the environment the stand-in and the adapter read.
        events: The Messages stream events of the turn's requests.
        result: Whether the turn ends with the CLI's ``result`` event.
    """
    lines = [json.dumps({"type": "stream_event", "event": event}) for event in events]
    if result:
        lines.append(json.dumps({"type": "result", "result": "hello"}))
    install_cli(tmp_path, monkeypatch, "claude", _CLAUDE_REPLAYS_A_TURN)
    monkeypatch.setenv("KISS_TEST_STREAM", "\n".join(lines) + "\n")
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "claude_code_use_subscription", False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "local-only")
    model = ClaudeCodeModel("cc/" + _MODEL)
    model.initialize("hi")
    return model


@pytest.mark.parametrize(
    ("stop", "text", "factor"),
    [
        (_refusal("cyber"), "", 0.0),
        ({"stop_reason": "refusal"}, "", 0.0),
        (_refusal("bio"), "", 1.0),
        (_refusal("cyber"), "Hello..", 1.0),
    ],
)
def test_claude_code_turn_prices_its_refused_request_by_the_same_rule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: dict[str, Any],
    text: str,
    factor: float,
) -> None:
    """A turn of two requests, the first refused: each is priced on its own.

    Claude Code re-runs a flagged request on the fallback model of its
    category (code.claude.com/docs/en/model-config, "Automatic model
    fallback").  KISS prices the turn from the stream's per-request usage
    unless the ``result`` prices several models itself (a multi-model
    ``modelUsage`` with ``total_cost_usd``), which this one does not.
    """
    answered = _request({"stop_reason": "end_turn"}, "hello", model=_FALLBACK)
    model = _cc_model(tmp_path, monkeypatch, [*_request(stop, text), *answered], result=True)

    _, response = model.generate()

    tokens = model.extract_input_output_token_counts_from_response(response)
    assert tokens == (2 * 412, 2 * 9, 2 * 2_000, 2 * 1_000, 0)
    assert model.extract_cost_from_response(response) == pytest.approx(
        calculate_cost(_FALLBACK, *_COUNTS) + calculate_cost(_MODEL, *_COUNTS) * factor
    )


@pytest.mark.parametrize(("category", "factor"), [("cyber", 0.0), ("bio", 1.0)])
def test_claude_code_turn_that_is_one_refused_request_follows_the_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, category: str, factor: float
) -> None:
    """A turn that is one refused request and no ``result``: the staged usage is priced alike."""
    model = _cc_model(tmp_path, monkeypatch, _request(_refusal(category)), result=False)

    with pytest.raises(KISSError, match="ended without a result event"):
        model.generate()

    response = model.take_partial_usage_response()
    assert model.extract_input_output_token_counts_from_response(response) == (*_COUNTS, 0)
    assert model.extract_cost_from_response(response) == pytest.approx(
        calculate_cost(_MODEL, *_COUNTS) * factor
    )


@pytest.mark.parametrize("first_stop", [True, False])
@pytest.mark.parametrize("second_stop", [True, False])
def test_claude_code_refusal_without_a_message_start_is_judged_on_its_own_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first_stop: bool, second_stop: bool
) -> None:
    """Output of an earlier request does not make a later refusal a billed one.

    A CLI stream may carry a request as its final ``message_delta`` alone,
    with no ``message_start`` (and no ``message_stop``).  The answered
    request before it streamed text; the refused one streamed none, so it
    is a refusal before any output and, in a category Anthropic does not
    bill, costs nothing.
    """
    answered = _request({"stop_reason": "end_turn"}, "hello")
    if not first_stop:
        answered.pop()  # Its final message_delta has closed the request already.
    refused_usage = {**_USAGE, "output_tokens": _COUNTS[1]}
    refused: list[dict[str, Any]] = [
        {"type": "message_delta", "delta": _refusal("cyber"), "usage": refused_usage}
    ]
    if second_stop:
        refused.append({"type": "message_stop"})
    model = _cc_model(tmp_path, monkeypatch, [*answered, *refused], result=True)

    _, response = model.generate()

    tokens = model.extract_input_output_token_counts_from_response(response)
    assert tokens == (2 * 412, 2 * 9, 2 * 2_000, 2 * 1_000, 0)
    assert [usage.get("unbilled") for usage in response["request_usages"]] == [None, "refusal"]
    assert model.extract_cost_from_response(response) == pytest.approx(
        calculate_cost(_MODEL, *_COUNTS)
    )
