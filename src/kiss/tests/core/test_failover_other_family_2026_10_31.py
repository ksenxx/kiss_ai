# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end: a filtered, refused or cut-off request fails over to another model family.

Proposal 6 of ``reports/kiss-sorcar-general-improvements.html``.  A
content-filter stop, a safety refusal and an output-cap cut-off are
deterministic for the same request and shared by every model of the
family (the same model's OpenRouter twin included), so retrying them on
the same family only burns steps.  Under test:

* the adapters type the stop: Responses ``incomplete_details.reason``
  ``content_filter`` -> :class:`ContentFilterError`, ``max_output_tokens``
  -> :class:`OutputCapError`; Chat Completions ``finish_reason``
  ``content_filter`` / ``length`` likewise; Anthropic ``stop_reason ==
  "max_tokens"`` with no complete ``tool_use`` block -> ``OutputCapError``
  (its partial usage stays billable, the conversation untouched);
* the agentic loop retries a cut-off request once at reasoning effort
  ``low`` (the request body carries it), then switches to a model of
  another family, with a visible notice naming both models and the stop
  reason; a filtered request switches at once; when only the same
  family is configured the notice says so;
* the billed failed call's ``llm_call`` event carries the ``stop_reason``.

Scripted local servers speak the OpenAI (Responses and Chat Completions)
and Anthropic wire formats to the real SDK clients; no mocks.  The
synthetic catalog entries declare a fallback of another family, so the
choice does not depend on which providers this machine has keys for.
"""

from __future__ import annotations

import email.utils
import functools
import json
import re
import socketserver
import ssl
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Generator, Iterator
from pathlib import Path
from types import CodeType
from typing import Any

import anthropic
import openai
import pytest
import yaml

from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.core import config as config_module
from kiss.core import stop_signal, user_config
from kiss.core.kiss_agent import MAX_CONSECUTIVE_ERRORS, KISSAgent
from kiss.core.kiss_error import ContentFilterError, KISSError, OutputCapError
from kiss.core.models import model_families, model_info
from kiss.core.models.anthropic_model import AnthropicModel
from kiss.core.models.model_info import MODEL_INFO, ModelInfo
from kiss.core.models.openai_compatible_model import OpenAICompatibleBase, OpenAICompatibleModel
from kiss.core.models.openai_compatible_model2 import OpenAICompatibleModel2
from kiss.core.printer import Printer
from kiss.core.tls_certs import generate_local_ca
from kiss.core.tool_interrupt import wait_interruptible
from kiss.tests.conftest import source_pinned_env
from kiss.tests.core.models.openai_sse_harness import (
    Reply,
    Request,
    ScriptedOpenAIServer,
    chat_chunk,
    responses_event,
)

_OPENAI_PRIMARY = "gpt-failover-primary-under-test"
_OPENAI_TWIN = "gpt-failover-twin-under-test"
_ANTHROPIC_OTHER = "claude-failover-other-under-test"
_ANTHROPIC_PRIMARY = "claude-failover-primary-under-test"
_OPENAI_OTHER = "gpt-failover-other-under-test"

_FINISH_TOOL = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": "Finish the task",
        "parameters": {
            "type": "object",
            "properties": {"result": {"type": "string"}},
            "required": ["result"],
        },
    },
}


class CapturePrinter(Printer):
    """Records every event the agent prints.

    Args:
        streaming: Whether to keep a token callback, which makes the
            adapters stream; without one they send blocking requests.
    """

    def __init__(self, streaming: bool = False) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []
        if not streaming:
            self.token_callback = None  # type: ignore[method-assign,assignment]

    def print(self, content: Any, type: str = "text", **kwargs: Any) -> None:  # noqa: A002
        self.events.append({"type": type, "content": content, **kwargs})

    def token_callback(self, token: str) -> None:  # type: ignore[no-redef]
        pass

    def reset(self) -> None:
        pass

    def notices(self) -> list[str]:
        """The ``system_prompt`` texts: the fail-over and retry notices."""
        return [str(e["content"]) for e in self.events if e["type"] == "system_prompt"]

    def llm_calls(self) -> list[dict[str, Any]]:
        """The ``llm_call`` events, one per billed model call."""
        return [e for e in self.events if e["type"] == "llm_call"]


def _register(
    monkeypatch: pytest.MonkeyPatch, name: str, fallback: str | None, **extra: Any
) -> None:
    """Register a synthetic, free catalog entry for the duration of one test."""
    monkeypatch.setitem(
        MODEL_INFO,
        name,
        ModelInfo(
            context_length=128_000,
            input_price_per_million=0.0,
            output_price_per_million=0.0,
            is_function_calling_supported=True,
            is_embedding_supported=False,
            is_generation_supported=True,
            fallback=fallback,
            **extra,
        ),
    )


def _ensure_key(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Give the ``model()`` factory a non-empty provider key on machines without one."""
    if not getattr(config_module.DEFAULT_CONFIG, name, ""):
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, name, "test-key", raising=False)


# --- OpenAI wire replies -------------------------------------------------------


def _responses_usage() -> dict[str, Any]:
    return {
        "input_tokens": 700,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 300,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 1000,
    }


def _responses_incomplete(reason: str, model: str) -> Reply:
    """A billed Responses-API answer the provider ended early for *reason*."""
    return Reply(
        json_body={
            "id": "resp_incomplete",
            "object": "response",
            "created_at": 0,
            "model": model,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "status": "incomplete",
            "incomplete_details": {"reason": reason},
            "output": [],
            "usage": _responses_usage(),
        }
    )


def _responses_finish(model: str) -> Reply:
    """A completed Responses-API turn calling ``finish``."""
    return Reply(
        json_body={
            "id": "resp_finish",
            "object": "response",
            "created_at": 0,
            "model": model,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_finish",
                    "name": "finish",
                    "arguments": json.dumps({"result": "done"}),
                    "status": "completed",
                }
            ],
            "usage": _responses_usage(),
        }
    )


def _chat_usage() -> dict[str, Any]:
    return {"prompt_tokens": 700, "completion_tokens": 300, "total_tokens": 1000}


def _chat_cut_short(finish_reason: str, model: str) -> Reply:
    """A blocking Chat Completions answer cut short with *finish_reason*."""
    return Reply(
        json_body={
            "id": "chatcmpl-cut",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "partial"},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": _chat_usage(),
        }
    )


def _chat_finish(model: str) -> Reply:
    """A Chat Completions turn calling ``finish``."""
    return _chat_tool_call(model, "finish", {"result": "done"})


def _chat_tool_call(model: str, name: str, arguments: dict[str, Any]) -> Reply:
    """A Chat Completions turn calling the tool *name* with *arguments*."""
    return Reply(
        json_body={
            "id": "chatcmpl-finish",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_finish",
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(arguments)},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": _chat_usage(),
        }
    )


def _chat_streamed_length(model: str) -> Reply:
    """A streamed Chat Completions answer: text, ``finish_reason="length"``, then usage.

    The usage chunk carries no choices, as OpenAI sends it, so the billed
    partial response names no finish reason by itself.
    """
    base = {"id": "chatcmpl-stream", "object": "chat.completion.chunk", "created": 0}
    base["model"] = model
    text = {"index": 0, "delta": {"content": "part"}, "finish_reason": None}
    cut = {"index": 0, "delta": {}, "finish_reason": "length"}
    return Reply(
        sse_chunks=[
            chat_chunk({**base, "choices": [text]}),
            chat_chunk({**base, "choices": [cut]}),
            chat_chunk({**base, "choices": [], "usage": _chat_usage()}),
            b"data: [DONE]\n\n",
        ]
    )


def _run_openai(
    server: ScriptedOpenAIServer,
    printer: CapturePrinter,
    model_name: str,
    *,
    responses_api: bool,
    max_steps: int = 6,
    tools: list[Callable[..., Any]] | None = None,
    config: dict[str, Any] | None = None,
) -> str:
    """Run an agent on *model_name* against the scripted server.

    Both the primary and a declared fallback keep the endpoint override,
    so a declared fallback of another family lands on the same server
    under its own model name.  *config* adds to the model configuration.
    """
    agent = KISSAgent("failover-under-test")
    return agent.run(
        model_name=model_name,
        prompt_template="Do the task.",
        tools=tools,
        max_steps=max_steps,
        max_budget=1.0,
        verbose=False,
        printer=printer,
        model_config={
            "base_url": server.base_url,
            "api_key": "sk-test",
            "use_responses_api": responses_api,
            **(config or {}),
        },
    )


def _models_seen(server: ScriptedOpenAIServer) -> list[str]:
    return [str(r.body.get("model")) for r in server.requests]


@pytest.fixture(autouse=True)
def _unpinned_task_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run unpinned: a benchmark daemon's ``KISS_PIN_TASK_MODEL`` refuses every fail-over."""
    monkeypatch.delenv(model_families.PIN_TASK_MODEL_ENV, raising=False)


@pytest.fixture
def no_other_family(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the machine look as if no model of another family were configured."""
    monkeypatch.setattr(model_families, "SECOND_OPINION_MODELS", ())


# --- Responses API: content filter and output cap ------------------------------


def test_content_filter_switches_to_another_family_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``content_filter`` stop is never retried on the same model: the second
    request already goes to the declared other-family fallback, the notice names
    both models and the stop reason, and the filtered call's bill carries it."""
    _register(monkeypatch, _OPENAI_PRIMARY, _ANTHROPIC_OTHER, thinking="high")
    _register(monkeypatch, _ANTHROPIC_OTHER, None)

    def respond(request: Request) -> Reply:
        model = str(request.body.get("model"))
        if model == _OPENAI_PRIMARY:
            return _responses_incomplete("content_filter", model)
        return _responses_finish(model)

    printer = CapturePrinter()
    with ScriptedOpenAIServer(respond) as server:
        result = _run_openai(server, printer, _OPENAI_PRIMARY, responses_api=True)
        seen = _models_seen(server)

    assert result == "done"
    assert seen == [_OPENAI_PRIMARY, _ANTHROPIC_OTHER]
    assert printer.notices() == [
        f"Switched model from {_OPENAI_PRIMARY} to {_ANTHROPIC_OTHER} after a content "
        'filter stop (stop_reason="content_filter")'
    ]
    calls = printer.llm_calls()
    assert [c["model"] for c in calls] == [_OPENAI_PRIMARY, _ANTHROPIC_OTHER]
    assert calls[0]["stop_reason"] == "content_filter"
    assert calls[0]["input_tokens"] == 700 and calls[0]["output_tokens"] == 300


def test_output_cap_is_retried_once_at_low_effort_then_switches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``max_output_tokens`` gets one retry of the same request at effort ``low``
    (the request body says so; the first request ran at the model's own level);
    when that is cut short too, the run moves to the other family."""
    _register(monkeypatch, _OPENAI_PRIMARY, _ANTHROPIC_OTHER, thinking="high")
    _register(monkeypatch, _ANTHROPIC_OTHER, None)

    def respond(request: Request) -> Reply:
        model = str(request.body.get("model"))
        if model == _OPENAI_PRIMARY:
            return _responses_incomplete("max_output_tokens", model)
        return _responses_finish(model)

    printer = CapturePrinter()
    with ScriptedOpenAIServer(respond) as server:
        result = _run_openai(server, printer, _OPENAI_PRIMARY, responses_api=True)
        seen = _models_seen(server)
        efforts = [(r.body.get("reasoning") or {}).get("effort") for r in server.requests]
        inputs = [r.body.get("input") for r in server.requests]

    assert result == "done"
    assert seen == [_OPENAI_PRIMARY, _OPENAI_PRIMARY, _ANTHROPIC_OTHER]
    assert efforts[:2] == ["high", "low"]
    # The retry re-sent the same request: nothing was appended for the cut-off turn.
    assert inputs[0] == inputs[1]
    assert printer.notices() == [
        "Retrying the request at reasoning effort low after max_output_tokens",
        f"Switched model from {_OPENAI_PRIMARY} to {_ANTHROPIC_OTHER} after an output "
        'cap cut-off (stop_reason="max_output_tokens")',
    ]
    assert [c["stop_reason"] for c in printer.llm_calls()[:2]] == ["max_output_tokens"] * 2


def test_output_cap_retry_that_succeeds_needs_no_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the low-effort retry completes, the run stays on its model."""
    _register(monkeypatch, _OPENAI_PRIMARY, _ANTHROPIC_OTHER, thinking="high")
    _register(monkeypatch, _ANTHROPIC_OTHER, None)
    count = {"primary": 0}

    def respond(request: Request) -> Reply:
        model = str(request.body.get("model"))
        count["primary"] += 1
        if count["primary"] == 1:
            return _responses_incomplete("max_output_tokens", model)
        return _responses_finish(model)

    printer = CapturePrinter()
    with ScriptedOpenAIServer(respond) as server:
        result = _run_openai(server, printer, _OPENAI_PRIMARY, responses_api=True)
        seen = _models_seen(server)
        efforts = [(r.body.get("reasoning") or {}).get("effort") for r in server.requests]

    assert result == "done"
    assert seen == [_OPENAI_PRIMARY, _OPENAI_PRIMARY]
    assert efforts == ["high", "low"]
    assert printer.notices() == [
        "Retrying the request at reasoning effort low after max_output_tokens"
    ]


@pytest.mark.parametrize("catalog", [{}, {"thinking": "low"}], ids=["no-knob", "already-low"])
def test_model_without_a_lower_effort_switches_without_a_retry(
    monkeypatch: pytest.MonkeyPatch, catalog: dict[str, Any]
) -> None:
    """No catalog ``thinking`` level, or one already at ``low``, leaves no
    lower effort to retry at."""
    _register(monkeypatch, _OPENAI_PRIMARY, _ANTHROPIC_OTHER, **catalog)
    _register(monkeypatch, _ANTHROPIC_OTHER, None)

    def respond(request: Request) -> Reply:
        model = str(request.body.get("model"))
        if model == _OPENAI_PRIMARY:
            return _responses_incomplete("max_output_tokens", model)
        return _responses_finish(model)

    printer = CapturePrinter()
    with ScriptedOpenAIServer(respond) as server:
        result = _run_openai(server, printer, _OPENAI_PRIMARY, responses_api=True)
        seen = _models_seen(server)

    assert result == "done"
    assert seen == [_OPENAI_PRIMARY, _ANTHROPIC_OTHER]
    assert len(printer.notices()) == 1 and printer.notices()[0].startswith("Switched model")


@pytest.mark.parametrize(
    ("config", "efforts"),
    [
        ({"run_effort": "low"}, ["low"]),
        # The retry is rate-limited (twice: the SDK retries a 429 once) and sent again.
        ({"run_effort": "high", "reasoning_effort": "low"}, ["high", "low", "low", "low"]),
    ],
    ids=["ran-low", "ran-high"],
)
def test_the_retry_decision_follows_the_effort_the_request_ran_at(
    monkeypatch: pytest.MonkeyPatch, config: dict[str, Any], efforts: list[str | None]
) -> None:
    """A run's ``run_effort`` outranks the configuration's ``reasoning_effort``
    and the catalog level: a request cut off at ``low`` is not sent again at
    ``low``, and one cut off at ``high`` is, whatever ``reasoning_effort`` says.
    A retry the provider refuses for a while is sent again at the same effort."""
    _register(monkeypatch, _OPENAI_PRIMARY, _ANTHROPIC_OTHER, thinking="high")
    _register(monkeypatch, _ANTHROPIC_OTHER, None)
    primary: list[Request] = []

    def respond(request: Request) -> Reply:
        model = str(request.body.get("model"))
        if model == _OPENAI_PRIMARY:
            primary.append(request)
            if len(primary) in (2, 3) and len(efforts) > 2:
                return _rate_limited()
            return _responses_incomplete("max_output_tokens", model)
        return _responses_finish(model)

    printer = CapturePrinter()
    with ScriptedOpenAIServer(respond) as server:
        result = _run_openai(
            server, printer, _OPENAI_PRIMARY, responses_api=True, config=config
        )
        sent = [(r.body.get("reasoning") or {}).get("effort") for r in server.requests]

    assert result == "done"
    assert sent[:-1] == efforts  # then the other family's request


def test_same_family_fallback_is_announced_when_nothing_else_is_configured(
    monkeypatch: pytest.MonkeyPatch, no_other_family: None
) -> None:
    """With no other family configured the declared same-family fallback is
    the last resort, and the notice says so."""
    _register(monkeypatch, _OPENAI_PRIMARY, _OPENAI_TWIN, thinking="high")
    _register(monkeypatch, _OPENAI_TWIN, None)

    def respond(request: Request) -> Reply:
        model = str(request.body.get("model"))
        if model == _OPENAI_PRIMARY:
            return _responses_incomplete("content_filter", model)
        return _responses_finish(model)

    printer = CapturePrinter()
    with ScriptedOpenAIServer(respond) as server:
        result = _run_openai(server, printer, _OPENAI_PRIMARY, responses_api=True)
        seen = _models_seen(server)

    assert result == "done"
    assert seen == [_OPENAI_PRIMARY, _OPENAI_TWIN]
    assert printer.notices() == [
        f"Switched model from {_OPENAI_PRIMARY} to {_OPENAI_TWIN} after a content filter "
        'stop (stop_reason="content_filter"); no other model family is configured'
    ]


def test_content_filter_with_no_fallback_at_all_ends_the_run(
    monkeypatch: pytest.MonkeyPatch, no_other_family: None
) -> None:
    """Nothing to switch to: the typed error reaches the caller after the one
    context-stating retry a refusal gets, and every call was billed."""
    _register(monkeypatch, _OPENAI_PRIMARY, None, thinking="high")

    def respond(request: Request) -> Reply:
        return _responses_incomplete("content_filter", str(request.body.get("model")))

    printer = CapturePrinter()
    with ScriptedOpenAIServer(respond) as server:
        with pytest.raises(ContentFilterError, match="content_filter"):
            _run_openai(server, printer, _OPENAI_PRIMARY, responses_api=True)
        seen = _models_seen(server)

    assert seen == [_OPENAI_PRIMARY, _OPENAI_PRIMARY]
    assert printer.notices() == []
    assert [c["stop_reason"] for c in printer.llm_calls()] == ["content_filter"] * 2


def test_a_daemon_that_pins_its_tasks_model_never_fails_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A benchmark daemon scores one model: with the pin set, a filtered request stays
    on that model although a fallback of another family is declared, gets the one
    context-stating retry of a refusal, and the typed error then ends the run."""
    monkeypatch.setenv(model_families.PIN_TASK_MODEL_ENV, "1")
    _register(monkeypatch, _OPENAI_PRIMARY, _ANTHROPIC_OTHER, thinking="high")
    _register(monkeypatch, _ANTHROPIC_OTHER, None)

    def respond(request: Request) -> Reply:
        return _responses_incomplete("content_filter", str(request.body.get("model")))

    printer = CapturePrinter()
    with ScriptedOpenAIServer(respond) as server:
        with pytest.raises(ContentFilterError, match="content_filter"):
            _run_openai(server, printer, _OPENAI_PRIMARY, responses_api=True)
        seen = _models_seen(server)

    assert seen == [_OPENAI_PRIMARY, _OPENAI_PRIMARY]
    assert printer.notices() == []
    assert [c["model"] for c in printer.llm_calls()] == [_OPENAI_PRIMARY] * 2


# --- A content policy refusal reported as an HTTP error -----------------------

_CYBER_FLAG = (
    "This content was flagged for possible cybersecurity risk. If this seems wrong, try "
    "rephrasing your request. To get authorized for security work, join the Trusted Access "
    "for Cyber program: https://chatgpt.com/cyber"
)


def _content_policy_400() -> Reply:
    """OpenAI's answer when its classifier refuses the request before any model runs."""
    return Reply(
        status=400,
        json_body={
            "error": {
                "message": _CYBER_FLAG,
                "type": "invalid_request_error",
                "param": None,
                "code": None,
            }
        },
    )


def test_content_policy_http_error_switches_to_another_family_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request the provider refused on its content policy (an HTTP 400, not a
    typed stop) is not retried three times on the same model: the second
    request already goes to the other-family fallback and the notice says why.
    Three sub-agents of the 2026-11-01 audit died of "3 consecutive errors" on
    exactly this reply."""
    _register(monkeypatch, _OPENAI_PRIMARY, _ANTHROPIC_OTHER, thinking="high")
    _register(monkeypatch, _ANTHROPIC_OTHER, None)

    def respond(request: Request) -> Reply:
        model = str(request.body.get("model"))
        if model == _OPENAI_PRIMARY:
            return _content_policy_400()
        return _responses_finish(model)

    printer = CapturePrinter()
    with ScriptedOpenAIServer(respond) as server:
        result = _run_openai(server, printer, _OPENAI_PRIMARY, responses_api=True)
        seen = _models_seen(server)

    assert result == "done"
    assert seen == [_OPENAI_PRIMARY, _ANTHROPIC_OTHER]
    assert printer.notices() == [
        f"Switched model from {_OPENAI_PRIMARY} to {_ANTHROPIC_OTHER} after a content "
        "policy refusal of the request"
    ]
    assert [c["model"] for c in printer.llm_calls()] == [_ANTHROPIC_OTHER]


def test_content_policy_http_error_with_no_fallback_ends_the_run(
    monkeypatch: pytest.MonkeyPatch, no_other_family: None
) -> None:
    """Nothing to switch to: like a filtered response, the refused request gets
    the one context-stating retry and then ends the run as a typed
    ``ContentFilterError`` naming the provider's text, not after three
    "Please try again" rounds."""
    _register(monkeypatch, _OPENAI_PRIMARY, None, thinking="high")

    printer = CapturePrinter()
    with ScriptedOpenAIServer(lambda request: _content_policy_400()) as server:
        with pytest.raises(ContentFilterError, match="flagged for possible cybersecurity") as info:
            _run_openai(server, printer, _OPENAI_PRIMARY, responses_api=True)
        seen = _models_seen(server)

    assert info.value.stop_reason == "content_policy"
    assert seen == [_OPENAI_PRIMARY, _OPENAI_PRIMARY]
    assert printer.notices() == []


# --- The same refusal, and a cut connection, reported as a failed response ------


def _responses_failed(message: str, model: str, code: str = "invalid_prompt") -> dict[str, Any]:
    """A billed Responses-API answer the provider ended as ``failed``, saying *message*."""
    return {
        "id": "resp_failed",
        "object": "response",
        "created_at": 0,
        "model": model,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "status": "failed",
        "error": {"code": code, "message": message},
        "output": [],
        "usage": _responses_usage(),
    }


def _finish_body(model: str) -> dict[str, Any]:
    """The body of a completed Responses-API turn calling ``finish``."""
    body = _responses_finish(model).json_body
    assert body is not None
    return body


def _note_body(model: str) -> dict[str, Any]:
    """The body of a completed Responses-API turn calling the tool ``note``."""
    body = _finish_body(model)
    body["output"][0].update(name="note", arguments=json.dumps({"text": "started"}))
    return body


def _streamed(event_type: str, body: dict[str, Any]) -> Reply:
    """A Responses stream that carries *body* in one *event_type* event and then ends."""
    return Reply(sse_chunks=[responses_event(event_type, {"response": body})])


def _cut_stream(model: str) -> Reply:
    """A Responses stream whose body ends before any terminal event, and so before any usage."""
    body: dict[str, Any] = {
        **_finish_body(model), "status": "in_progress", "output": [], "usage": None,
    }
    return _streamed("response.created", body)


def _flagged(model: str) -> Reply:
    """A Responses stream the provider ended as ``failed`` for its cybersecurity flag, billed."""
    return _streamed("response.failed", _responses_failed(_CYBER_FLAG, model))


def _lost_connection(model: str) -> Reply:
    """A Responses stream the provider ended as ``failed`` for a connection it lost, billed."""
    body = _responses_failed("Network connection lost.", model, code="server_error")
    return _streamed("response.failed", body)


@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "blocking"])
def test_content_policy_failed_response_switches_to_another_family_at_once(
    monkeypatch: pytest.MonkeyPatch, streaming: bool
) -> None:
    """The content flag as a ``failed`` response is the refusal of the HTTP 400 above.

    OpenAI also reports its cybersecurity flag as the terminal
    ``response.failed`` event of a stream, which the adapter raises as a
    plain ``KISSError``.  The loop raised it on: the session ended, and the
    next one, started from a summary on the same model, was flagged again
    (the reviewer 4d68ec28 of 2026-12-09 ran six such sessions of seven to
    nine steps).  The second request goes to the other family instead.
    """
    _register(monkeypatch, _OPENAI_PRIMARY, _ANTHROPIC_OTHER, thinking="high")
    _register(monkeypatch, _ANTHROPIC_OTHER, None)

    def respond(request: Request) -> Reply:
        model = str(request.body.get("model"))
        refused = model == _OPENAI_PRIMARY
        body = _responses_failed(_CYBER_FLAG, model) if refused else _finish_body(model)
        if not streaming:
            return Reply(json_body=body)
        return _streamed("response.failed" if refused else "response.completed", body)

    printer = CapturePrinter(streaming=streaming)
    with ScriptedOpenAIServer(respond) as server:
        result = _run_openai(server, printer, _OPENAI_PRIMARY, responses_api=True)
        seen = _models_seen(server)

    assert result == "done"
    assert seen == [_OPENAI_PRIMARY, _ANTHROPIC_OTHER]
    assert printer.notices() == [
        f"Switched model from {_OPENAI_PRIMARY} to {_ANTHROPIC_OTHER} after a content "
        "policy refusal of the request"
    ]
    # The failed response was billed, and its call is on the record.
    calls = printer.llm_calls()
    assert [c["model"] for c in calls] == [_OPENAI_PRIMARY, _ANTHROPIC_OTHER]
    assert calls[0]["input_tokens"] == 700 and calls[0]["output_tokens"] == 300


@pytest.mark.parametrize(
    ("early_end", "says", "billed_steps"),
    [
        (_cut_stream, "without a terminal response.completed event", [2]),
        (_lost_connection, "with response.failed: Network connection lost", [1, 2]),
    ],
    ids=["no-terminal-event", "failed-event"],
)
def test_a_stream_that_ended_early_is_sent_again(
    monkeypatch: pytest.MonkeyPatch,
    early_end: Callable[[str], Reply],
    says: str,
    billed_steps: list[int],
) -> None:
    """A response stream that ends early is trouble on the way: the request is sent again.

    "Responses API stream ended without a terminal response.completed
    event" is a plain ``KISSError`` of the adapter, as is one that ended
    "with response.failed: Network connection lost", and the loop raised
    every ``KISSError`` on at once.  One cut connection so ended the
    session (about 40 tasks in the week before 2026-12-13, two sub-agents
    at their first step), and the next session started from a summary.
    """
    _register(monkeypatch, _OPENAI_PRIMARY, None, thinking="high")
    replies = [
        early_end(_OPENAI_PRIMARY),
        _streamed("response.completed", _finish_body(_OPENAI_PRIMARY)),
    ]

    printer = CapturePrinter(streaming=True)
    with ScriptedOpenAIServer(lambda request: replies.pop(0)) as server:
        result = _run_openai(server, printer, _OPENAI_PRIMARY, responses_api=True)
        seen = _models_seen(server)
        second = json.dumps(server.requests[1].body)

    assert result == "done"
    assert seen == [_OPENAI_PRIMARY, _OPENAI_PRIMARY]
    asked_again = "Failed to get response from Model: KISS Error: Responses API stream ended "
    assert asked_again + says in second
    assert printer.notices() == []
    # A failed event carries its response's usage, which is billed beside the
    # answer's; a body that just ended had reported none.
    billed = [(c["step"], c["input_tokens"], c["output_tokens"]) for c in printer.llm_calls()]
    assert billed == [(step, 700, 300) for step in billed_steps]


_NOT_CURED = pytest.mark.parametrize(
    ("early_end", "sent"),
    [(_flagged, 2), (_cut_stream, MAX_CONSECUTIVE_ERRORS)],
    ids=["flagged-with-no-other-family", "cut"],
)


@_NOT_CURED
def test_an_early_end_that_goes_on_ends_an_answered_session_with_the_adapters_error(
    monkeypatch: pytest.MonkeyPatch,
    no_other_family: None,
    early_end: Callable[[str], Reply],
    sent: int,
) -> None:
    """The retries used up, the error is raised as the adapter raised it.

    One context-stating retry of a flag with nothing to switch to, two
    of a cut.  Then a plain ``KISSError`` without a cause, not the typed
    refusal of the HTTP 400 or the "failed with 3 consecutive errors" of
    the other transport errors: the session loop of ``RelentlessAgent``
    ends a task on those, and summarizes and continues from this one, as
    it did before the retries.  A machine with one family loses nothing.
    """
    _register(monkeypatch, _OPENAI_PRIMARY, None, thinking="high")
    answers = [_streamed("response.completed", _note_body(_OPENAI_PRIMARY))]

    def respond(request: Request) -> Reply:
        return answers.pop() if answers else early_end(_OPENAI_PRIMARY)

    printer = CapturePrinter(streaming=True)
    with ScriptedOpenAIServer(respond) as server:
        with pytest.raises(KISSError, match="Responses API stream ended with") as info:
            _run_openai(server, printer, _OPENAI_PRIMARY, responses_api=True, tools=[note])
        seen = _models_seen(server)

    assert type(info.value) is KISSError and info.value.__cause__ is None
    assert seen == [_OPENAI_PRIMARY] * (1 + sent)
    assert printer.notices() == []


@_NOT_CURED
def test_an_early_end_that_goes_on_ends_the_task_of_a_session_no_model_answered(
    monkeypatch: pytest.MonkeyPatch,
    no_other_family: None,
    tmp_path: Path,
    early_end: Callable[[str], Reply],
    sent: int,
) -> None:
    """A session that got no answer has nothing to hand over: its task ends with a failed result.

    ``RelentlessAgent`` ends a task on an error of a session's first step
    and starts the next session from a summary after a later one.  The
    retries are steps of their own, so the adapter's error raised after
    them started a second session, which got the same early ends, and the
    run raised "2 consecutive sub-sessions with no progress" where one
    request had returned a failed result.
    """
    _register(monkeypatch, _OPENAI_PRIMARY, None, thinking="high")

    def respond(request: Request) -> Reply:
        return early_end(_OPENAI_PRIMARY)

    with ScriptedOpenAIServer(respond) as server:
        result = RelentlessAgent("no-answer-under-test").run(
            model_name=_OPENAI_PRIMARY,
            prompt_template="Do the task.",
            max_budget=1.0,
            work_dir=str(tmp_path),
            verbose=False,
            printer=CapturePrinter(streaming=True),
            model_config={
                "base_url": server.base_url,
                "api_key": "sk-test",
                "use_responses_api": True,
            },
        )
        seen = _models_seen(server)

    payload = yaml.safe_load(result)
    assert payload["success"] is False and payload["is_continue"] is False
    assert "Responses API stream ended with" in payload["summary"]
    assert seen == [_OPENAI_PRIMARY] * sent


@pytest.mark.parametrize(
    ("event_type", "body", "says"),
    [
        pytest.param(
            "response.failed",
            _responses_failed("This model is not available", _OPENAI_PRIMARY, "model_not_found"),
            "with response.failed: This model is not available",
            id="no-retry-cures-it",
        ),
        pytest.param(
            "response.failed",
            _responses_failed(
                "in_flight_budget_exhausted: Retry after in-flight requests settle",
                _OPENAI_PRIMARY,
                "in_flight_budget_exhausted",
            ),
            "with response.failed: in_flight_budget_exhausted",
            id="in-flight-requests",
        ),
        pytest.param(
            "response.incomplete",
            _responses_incomplete("unknown_reason", _OPENAI_PRIMARY).json_body,
            "incomplete: unknown_reason",
            id="incomplete-for-an-untyped-reason",
        ),
    ],
)
def test_an_early_end_that_sending_again_does_not_cure_ends_the_session_at_once(
    monkeypatch: pytest.MonkeyPatch, event_type: str, body: dict[str, Any], says: str
) -> None:
    """Only a cut and a failure on the way are sent again: these are raised as they were.

    A failed event can say what an HTTP error says of a request that no
    retry cures ("This model is not available") or that has to wait for
    the key's in-flight requests, and the provider ended an incomplete
    response on purpose.  All three name a "stream ended" and were sent
    three times in a row while that alone made a cut.
    """
    _register(monkeypatch, _OPENAI_PRIMARY, None, thinking="high")

    printer = CapturePrinter(streaming=True)
    with ScriptedOpenAIServer(lambda request: _streamed(event_type, body)) as server:
        with pytest.raises(KISSError) as info:
            _run_openai(server, printer, _OPENAI_PRIMARY, responses_api=True)
        seen = _models_seen(server)

    assert type(info.value) is KISSError and info.value.__cause__ is None
    assert f"Responses API stream ended {says}" in str(info.value)
    assert seen == [_OPENAI_PRIMARY]
    assert printer.notices() == []


@pytest.mark.parametrize(
    ("reason", "error_type"),
    [
        ("content_filter", ContentFilterError),
        ("max_output_tokens", OutputCapError),
        ("unknown_reason", KISSError),
    ],
)
def test_streamed_responses_incomplete_is_typed_by_its_reason(
    reason: str, error_type: type[KISSError]
) -> None:
    """The streaming terminal event is typed like the blocking status; a reason
    the adapter does not know stays a plain error."""
    body = _responses_incomplete(reason, _OPENAI_PRIMARY).json_body

    def respond(request: Request) -> Reply:
        return Reply(sse_chunks=[responses_event("response.incomplete", {"response": body})])

    with ScriptedOpenAIServer(respond) as server:
        m = OpenAICompatibleModel2(
            _OPENAI_PRIMARY, base_url=server.base_url, api_key="sk-test", token_callback=print
        )
        m.conversation = [{"role": "user", "content": "hi"}]
        with pytest.raises(error_type) as excinfo:
            m.generate_and_process_with_tools({}, tools_schema=[_FINISH_TOOL])

    assert type(excinfo.value) is error_type
    assert reason in str(excinfo.value)
    billed = m.take_partial_usage_response()
    assert m.extract_input_output_token_counts_from_response(billed)[:2] == (700, 300)


# --- Chat Completions: typed finish reasons -------------------------------------


@pytest.mark.parametrize(
    ("finish_reason", "error_type"),
    [("content_filter", ContentFilterError), ("length", OutputCapError)],
)
def test_chat_completions_types_the_cut_short_finish_reason(
    finish_reason: str, error_type: type[ContentFilterError | OutputCapError]
) -> None:
    """The adapter raises the typed error, naming the finish reason, and keeps
    the billed response for the agent's accounting."""

    def respond(request: Request) -> Reply:
        return _chat_cut_short(finish_reason, str(request.body.get("model")))

    with ScriptedOpenAIServer(respond) as server:
        m = OpenAICompatibleModel(_OPENAI_PRIMARY, base_url=server.base_url, api_key="sk-test")
        m.conversation = [{"role": "user", "content": "hi"}]
        with pytest.raises(error_type) as excinfo:
            m.generate_and_process_with_tools({}, tools_schema=[_FINISH_TOOL])

    error = excinfo.value
    assert isinstance(error, ContentFilterError | OutputCapError)
    assert error.stop_reason == finish_reason
    assert finish_reason in str(error)
    billed = m.take_partial_usage_response()
    assert m.extract_input_output_token_counts_from_response(billed)[:2] == (700, 300)


def test_streamed_length_cut_off_bills_with_its_stop_reason(
    monkeypatch: pytest.MonkeyPatch, no_other_family: None
) -> None:
    """A streamed ``length`` cut-off is an ``OutputCapError``; the usage chunk
    carries no finish reason, so the error's own names the ``llm_call`` record."""
    _register(monkeypatch, _OPENAI_PRIMARY, None)

    def respond(request: Request) -> Reply:
        return _chat_streamed_length(str(request.body.get("model")))

    printer = CapturePrinter(streaming=True)
    with ScriptedOpenAIServer(respond) as server:
        with pytest.raises(OutputCapError, match="length"):
            _run_openai(server, printer, _OPENAI_PRIMARY, responses_api=False)

    calls = printer.llm_calls()
    assert len(calls) == 1
    assert calls[0]["stop_reason"] == "length"
    assert calls[0]["input_tokens"] == 700 and calls[0]["output_tokens"] == 300


# --- Anthropic: max_tokens and refusal -------------------------------------------


def _sse(event_type: str, payload: dict[str, Any]) -> bytes:
    return f"event: {event_type}\ndata: {json.dumps(payload)}\n\n".encode()


def _anthropic_stream(
    model: str,
    stop_reason: str,
    blocks: list[tuple[dict[str, Any], str]],
    output_tokens: int = 50,
) -> list[bytes]:
    """An Anthropic Messages stream of *blocks* ending with *stop_reason*.

    Args:
        model: The model name echoed back.
        stop_reason: The final ``stop_reason``.
        blocks: ``(content_block_start payload, delta text)`` pairs: a
            ``text`` block's text, or a ``tool_use`` block's (possibly
            cut off) partial JSON.
        output_tokens: The billed output size.
    """
    events = [
        _sse(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": model,
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 11, "output_tokens": 1},
                },
            },
        )
    ]
    for index, (block, delta) in enumerate(blocks):
        events.append(
            _sse(
                "content_block_start",
                {"type": "content_block_start", "index": index, "content_block": block},
            )
        )
        if block["type"] == "tool_use":
            payload = {"type": "input_json_delta", "partial_json": delta}
        else:
            payload = {"type": "text_delta", "text": delta}
        events.append(
            _sse(
                "content_block_delta",
                {"type": "content_block_delta", "index": index, "delta": payload},
            )
        )
        events.append(_sse("content_block_stop", {"type": "content_block_stop", "index": index}))
    events.append(
        _sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": output_tokens},
            },
        )
    )
    events.append(_sse("message_stop", {"type": "message_stop"}))
    return events


def _tool_block(call_id: str, name: str) -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": {}}


_TEXT_BLOCK: dict[str, Any] = {"type": "text", "text": ""}


def _serve_scripts(scripts: dict[str, list[list[bytes]]], request: Request) -> Reply:
    """Serve the request's model its scripted streams in order (the last one repeats).

    An empty stream is a lost response: the connection closes without an answer.
    """
    streams = scripts[str(request.body.get("model", ""))]
    chunks = streams.pop(0) if len(streams) > 1 else streams[0]
    return Reply(sse_chunks=chunks) if chunks else Reply(drop=True)


@pytest.fixture
def anthropic_scripts() -> dict[str, list[list[bytes]]]:
    """Per model name, the Anthropic streams the test's server serves."""
    return {}


@pytest.fixture
def anthropic_server(
    anthropic_scripts: dict[str, list[list[bytes]]],
) -> Iterator[ScriptedOpenAIServer]:
    """A local Anthropic Messages endpoint serving *anthropic_scripts*, one per test."""
    with ScriptedOpenAIServer(functools.partial(_serve_scripts, anthropic_scripts)) as server:
        yield server


def _root(server: ScriptedOpenAIServer) -> str:
    """The base URL of *server* for the Anthropic SDK, which appends ``/v1`` itself."""
    return server.base_url.removesuffix("/v1")


def _anthropic_model(server: ScriptedOpenAIServer) -> AnthropicModel:
    m = AnthropicModel(_ANTHROPIC_PRIMARY, api_key="test-key")
    m.client = anthropic.Anthropic(api_key="test-key", base_url=_root(server))
    m.conversation = [{"role": "user", "content": "Do the task."}]
    return m


def test_anthropic_max_tokens_inside_the_only_tool_call_raises_output_cap(
    anthropic_server: ScriptedOpenAIServer, anthropic_scripts: dict[str, list[list[bytes]]]
) -> None:
    """A ``tool_use`` block the cap cut off is not a tool call: the adapter
    raises instead of returning a text turn, keeps the billed usage for the
    agent and leaves the conversation as it was."""
    anthropic_scripts[_ANTHROPIC_PRIMARY] = [
        _anthropic_stream(
            _ANTHROPIC_PRIMARY,
            "max_tokens",
            [(_TEXT_BLOCK, "Let me "), (_tool_block("toolu_1", "finish"), '{"result": "do')],
            output_tokens=64,
        )
    ]
    m = _anthropic_model(anthropic_server)
    before = [dict(msg) for msg in m.conversation]
    with pytest.raises(OutputCapError) as excinfo:
        m.generate_and_process_with_tools({}, tools_schema=[_FINISH_TOOL])
    assert excinfo.value.stop_reason == "max_tokens"
    assert 'stop_reason="max_tokens"' in str(excinfo.value)
    assert m.conversation == before
    billed = m.take_partial_usage_response()
    assert m.extract_input_output_token_counts_from_response(billed)[:2] == (11, 64)
    assert m.take_partial_usage_response() is None


def test_anthropic_max_tokens_in_text_only_raises_output_cap(
    anthropic_server: ScriptedOpenAIServer, anthropic_scripts: dict[str, list[list[bytes]]]
) -> None:
    anthropic_scripts[_ANTHROPIC_PRIMARY] = [
        _anthropic_stream(_ANTHROPIC_PRIMARY, "max_tokens", [(_TEXT_BLOCK, "Thinking out loud")])
    ]
    m = _anthropic_model(anthropic_server)
    with pytest.raises(OutputCapError):
        m.generate_and_process_with_tools({}, tools_schema=[_FINISH_TOOL])


def test_anthropic_max_tokens_on_a_tool_less_turn_returns_the_cut_off_text(
    anthropic_server: ScriptedOpenAIServer, anthropic_scripts: dict[str, list[list[bytes]]]
) -> None:
    """A caller that asked for text (a reviewer, a summarizer) can still read a
    cut-off answer; only a tool-bearing turn with no tool call left raises."""
    anthropic_scripts[_ANTHROPIC_PRIMARY] = [
        _anthropic_stream(_ANTHROPIC_PRIMARY, "max_tokens", [(_TEXT_BLOCK, "The review so far")])
    ]
    m = _anthropic_model(anthropic_server)
    text, _response = m.generate()
    assert text == "The review so far"
    assert m.conversation[-1]["role"] == "assistant"


def test_anthropic_max_tokens_keeps_the_tool_calls_completed_before_the_cut(
    anthropic_server: ScriptedOpenAIServer, anthropic_scripts: dict[str, list[list[bytes]]]
) -> None:
    """Only the last block can be cut off; the tool calls before it were
    completed and are returned."""
    anthropic_scripts[_ANTHROPIC_PRIMARY] = [
        _anthropic_stream(
            _ANTHROPIC_PRIMARY,
            "max_tokens",
            [
                (_tool_block("toolu_1", "finish"), '{"result": "first"}'),
                (_tool_block("toolu_2", "finish"), '{"result": "cut o'),
            ],
        )
    ]
    m = _anthropic_model(anthropic_server)
    calls, _text, _response = m.generate_and_process_with_tools({}, tools_schema=[_FINISH_TOOL])
    assert [(c["id"], c["arguments"]) for c in calls] == [("toolu_1", {"result": "first"})]


def _refusal_stream(model: str) -> list[bytes]:
    return _anthropic_stream(model, "refusal", [], output_tokens=9)


def _point_at(anthropic_server: ScriptedOpenAIServer, openai_url: str) -> Any:
    """A ``pre_step_hook`` that routes each adapter to its local server."""
    anthropic_url = _root(anthropic_server)

    def hook(m: Any) -> None:
        if isinstance(m, AnthropicModel):
            if anthropic_url not in str(getattr(m.client, "base_url", "")):
                m.client = anthropic.Anthropic(api_key="test-key", base_url=anthropic_url)
        elif isinstance(m, OpenAICompatibleBase):
            m.base_url = openai_url
            m.api_key = "sk-test"

    return hook


def _finish(request: Request) -> Reply:
    """Scripted responder: a ``finish`` call, on whichever of the two APIs is asked."""
    model = str(request.body.get("model"))
    return _responses_finish(model) if request.path.endswith("/responses") else _chat_finish(model)


@pytest.mark.parametrize(
    ("setting", "fallback", "asked", "path", "note"),
    [
        ("", _OPENAI_OTHER, _OPENAI_OTHER, "/chat/completions", ""),
        (
            config_module.DEFAULT_REFUSAL_FALLBACK_MODEL,
            config_module.DEFAULT_REFUSAL_FALLBACK_MODEL,
            "minimax/minimax-m4",
            "/responses",
            "; it is the refusal fallback model of the settings",
        ),
    ],
    ids=["another-family", "the-refusal-fallback-model-of-the-settings"],
)
def test_anthropic_refusal_fails_over_to_an_openai_family_model(
    monkeypatch: pytest.MonkeyPatch,
    anthropic_server: ScriptedOpenAIServer,
    anthropic_scripts: dict[str, list[list[bytes]]],
    setting: str,
    fallback: str,
    asked: str,
    path: str,
    note: str,
) -> None:
    """A Claude refusal continues over the other wire format, on the declared
    GPT-family model or, when the settings name one, on their refusal fallback
    model: the conversation is handed across and the fallback finishes."""
    _register(monkeypatch, _ANTHROPIC_PRIMARY, _OPENAI_OTHER, extended_thinking=False)
    _register(monkeypatch, _OPENAI_OTHER, None)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "refusal_fallback_model", setting)
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        _ensure_key(monkeypatch, key)
    anthropic_scripts[_ANTHROPIC_PRIMARY] = [_refusal_stream(_ANTHROPIC_PRIMARY)]

    printer = CapturePrinter()
    with ScriptedOpenAIServer(_finish) as server:
        agent = KISSAgent("refusal-crosses-families")
        agent.pre_step_hook = _point_at(anthropic_server, server.base_url)
        result = agent.run(
            model_name=_ANTHROPIC_PRIMARY,
            prompt_template="Do the task.",
            max_steps=5,
            max_budget=1.0,
            verbose=False,
            printer=printer,
        )
        openai_seen = _models_seen(server)
        first = server.requests[0]

    assert result == "done"
    assert agent.model_name == fallback
    assert _models_seen(anthropic_server) == [_ANTHROPIC_PRIMARY]
    assert openai_seen == [asked]
    assert first.path.endswith(path)
    # The task went across with the conversation.
    assert "Do the task." in json.dumps(first.body)
    assert printer.notices() == [
        f"Switched model from {_ANTHROPIC_PRIMARY} to {fallback} after a safety "
        f'refusal (stop_reason="refusal"){note}'
    ]
    assert printer.llm_calls()[0]["stop_reason"] == "refusal"


# --- The refusal fallback model of the settings --------------------------------

_MINIMAX = "openrouter/minimax/minimax-m4"
_OWN_ENDPOINT_MODEL = "refusal-fallback-with-its-own-endpoint"
_NO_TOOLS_MODEL = "openrouter/~typesafe/jev-latest"
# The key each provider's adapter is built with: the settings field and its value.
_PROVIDER_KEYS = {
    "https://openrouter.ai/api/v1": ("OPENROUTER_API_KEY", "sk-of-openrouter"),
    "https://api.openai.com/v1": ("OPENAI_API_KEY", "sk-of-openai"),
}


def _says_partial(request: Request) -> Reply:
    """Scripted responder: a completed Chat Completions answer, the text ``partial``."""
    return _chat_cut_short("stop", str(request.body.get("model")))


class _RefusesPrimary:
    """Scripted responder: *refusal* for the primary model, *answer* (``finish``) for any other."""

    def __init__(self, refusal: Reply, answer: Callable[[Request], Reply] = _finish) -> None:
        self.refusal = refusal
        self.answer = answer

    def __call__(self, request: Request) -> Reply:
        primary = request.body.get("model") == _OPENAI_PRIMARY
        return self.refusal if primary else self.answer(request)


class _SendsProviderModelsTo:
    """A ``pre_step_hook``: an adapter built for its provider's endpoint is sent to *base_url*.

    The primary model and a model with an endpoint of its own already
    point at a local server; a fallback built by name (OpenRouter's
    minimax-m4) would otherwise call its provider.  It keeps the key it
    was built with.  ``built`` lists the provider endpoints such adapters
    were built for.
    """

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.built: list[str] = []

    def __call__(self, m: Any) -> None:
        if not str(m.base_url).startswith("http://127.0.0.1"):
            self.built.append(str(m.base_url).rstrip("/"))
            m.base_url = self.base_url


def _name_refusal_fallback(monkeypatch: pytest.MonkeyPatch, setting: str) -> None:
    """Make *setting* the refusal fallback model of the daemon's settings."""
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "refusal_fallback_model", setting)


def _run_refused(
    monkeypatch: pytest.MonkeyPatch,
    server: ScriptedOpenAIServer,
    hook: _SendsProviderModelsTo | None = None,
    **primary: Any,
) -> list[str]:
    """Run an agent on the primary model of *server*; return the notices of the run.

    The primary model declares a fallback (of another family unless
    *primary* names one), which keeps the endpoint override and so lands
    on *server*.  Any other model the run switches to is built for its
    own provider, with its own key, and is sent to a local server by
    *hook* before its first request (to *server* without one), unless it
    has an endpoint of its own.  The run ends with ``finish``.

    Args:
        monkeypatch: Registers the models for the test.
        server: The endpoint the run is pointed at.
        hook: The ``pre_step_hook`` of the run.
        **primary: What the primary's catalog entry says besides.
    """
    _register(monkeypatch, _OPENAI_PRIMARY, **{"fallback": _ANTHROPIC_OTHER, **primary})
    _register(monkeypatch, _ANTHROPIC_OTHER, None)
    _register(monkeypatch, _OPENAI_OTHER, None)
    printer = CapturePrinter()
    agent = KISSAgent("refusal-fallback-under-test")
    agent.pre_step_hook = hook or _SendsProviderModelsTo(server.base_url)
    result = agent.run(
        model_name=_OPENAI_PRIMARY,
        prompt_template="Do the task.",
        max_steps=6,
        max_budget=1.0,
        verbose=False,
        printer=printer,
        model_config={
            "base_url": server.base_url,
            "api_key": "sk-primary",
            "extra_headers": {"X-Primary": "1"},
            "use_responses_api": True,
        },
    )
    assert result == "done"
    return printer.notices()


_CONTENT_FILTER_STOP = 'a content filter stop (stop_reason="content_filter")'


@pytest.mark.parametrize(
    ("refusal", "reason", "declared", "setting", "asked", "provider"),
    [
        (
            _responses_incomplete("content_filter", _OPENAI_PRIMARY),
            _CONTENT_FILTER_STOP,
            _ANTHROPIC_OTHER,
            config_module.DEFAULT_REFUSAL_FALLBACK_MODEL,
            "minimax/minimax-m4",
            "https://openrouter.ai/api/v1",
        ),
        (
            _content_policy_400(),
            "a content policy refusal of the request",
            config_module.DEFAULT_REFUSAL_FALLBACK_MODEL,
            config_module.DEFAULT_REFUSAL_FALLBACK_MODEL,
            "minimax/minimax-m4",
            "https://openrouter.ai/api/v1",
        ),
        (
            _responses_incomplete("content_filter", _OPENAI_PRIMARY),
            _CONTENT_FILTER_STOP,
            _ANTHROPIC_OTHER,
            f"openai/{_OPENAI_OTHER}",
            _OPENAI_OTHER,
            "https://api.openai.com/v1",
        ),
    ],
    ids=[
        "content-filter-stop",
        "content-policy-http-error-and-the-declared-fallback",
        "a-model-named-with-its-provider",
    ],
)
def test_a_refused_request_continues_on_the_refusal_fallback_model_of_the_settings(
    monkeypatch: pytest.MonkeyPatch,
    refusal: Reply,
    reason: str,
    declared: str,
    setting: str,
    asked: str,
    provider: str,
) -> None:
    """A request the model refused on content policy goes to the refusal
    fallback model of the settings, ``openrouter/minimax/minimax-m4`` unless
    another is picked (which may be named with its provider, as the factory
    takes it), although the refusing model declares a fallback of another
    family.  The model runs at its own provider: nothing of the refusing
    model's endpoint goes with it, not even when the catalog declares the
    very same model as the fallback, which would stay on that endpoint.
    The notice says the settings chose it."""
    assert config_module.DEFAULT_REFUSAL_FALLBACK_MODEL == _MINIMAX
    _name_refusal_fallback(monkeypatch, setting)
    for field, key in _PROVIDER_KEYS.values():
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, field, key)

    with (
        ScriptedOpenAIServer(_RefusesPrimary(refusal)) as server,
        ScriptedOpenAIServer(_finish) as its_provider,
    ):
        hook = _SendsProviderModelsTo(its_provider.base_url)
        notices = _run_refused(monkeypatch, server, hook, fallback=declared)
        seen, routed = _models_seen(server), list(its_provider.requests)

    assert seen == [_OPENAI_PRIMARY]
    # The provider is asked for the model without the route prefix, by an
    # adapter built for it with the provider's key, not the primary's.
    assert [str(r.body.get("model")) for r in routed] == [asked]
    assert hook.built == [provider]
    assert routed[0].headers["authorization"] == f"Bearer {_PROVIDER_KEYS[provider][1]}"
    assert "x-primary" not in routed[0].headers
    assert notices == [
        f"Switched model from {_OPENAI_PRIMARY} to {setting} after {reason}; it is the "
        "refusal fallback model of the settings"
    ]


@pytest.mark.parametrize(
    ("setting", "openrouter_key", "primary"),
    [
        ("", "", {}),
        ("no-such-model-under-test", "", {}),
        (_OPENAI_PRIMARY, "", {}),
        (_MINIMAX, "", {}),
        (_MINIMAX, "sk-or-test", {"openrouter_fallback": _MINIMAX}),
        (_NO_TOOLS_MODEL, "sk-or-test", {}),
    ],
    ids=[
        "none",
        "unknown-model",
        "the-refusing-model-itself",
        "provider-without-a-key",
        "the-refusing-model-on-openrouter",
        "a-model-that-calls-no-tools",
    ],
)
def test_a_refusal_fallback_model_that_cannot_take_the_request_leaves_the_other_family(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    setting: str,
    openrouter_key: str,
    primary: dict[str, Any],
) -> None:
    """No setting, a model nothing can run, the refusing model itself (under
    its own name, or the one the catalog gives its OpenRouter route), a
    model whose provider has no key or one that cannot call tools (at its
    provider or on an endpoint of its own): the refused request goes where
    it went before the setting existed, to a model of another family."""
    monkeypatch.setattr(model_info, "USER_MY_MODELS_PATH", tmp_path / "MY_MODELS.json")
    assert model_info.save_custom_model(_NO_TOOLS_MODEL, endpoint="http://127.0.0.1:9/v1") is None
    _name_refusal_fallback(monkeypatch, setting)
    monkeypatch.setattr(config_module.DEFAULT_CONFIG, "OPENROUTER_API_KEY", openrouter_key)
    _ensure_key(monkeypatch, "OPENAI_API_KEY")
    refusal = _responses_incomplete("content_filter", _OPENAI_PRIMARY)

    with ScriptedOpenAIServer(_RefusesPrimary(refusal)) as server:
        notices = _run_refused(monkeypatch, server, **primary)
        seen = _models_seen(server)

    assert seen == [_OPENAI_PRIMARY, _ANTHROPIC_OTHER]
    assert notices == [
        f"Switched model from {_OPENAI_PRIMARY} to {_ANTHROPIC_OTHER} after a content "
        'filter stop (stop_reason="content_filter")'
    ]


def test_an_output_cap_cut_off_does_not_use_the_refusal_fallback_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cut-off is no refusal: it keeps failing over to another family."""
    _name_refusal_fallback(monkeypatch, _MINIMAX)
    _ensure_key(monkeypatch, "OPENROUTER_API_KEY")
    cut_off = _responses_incomplete("max_output_tokens", _OPENAI_PRIMARY)

    with ScriptedOpenAIServer(_RefusesPrimary(cut_off)) as server:
        notices = _run_refused(monkeypatch, server)
        seen = _models_seen(server)

    assert seen == [_OPENAI_PRIMARY, _ANTHROPIC_OTHER]
    assert notices == [
        f"Switched model from {_OPENAI_PRIMARY} to {_ANTHROPIC_OTHER} after an output "
        'cap cut-off (stop_reason="max_output_tokens")'
    ]


@pytest.mark.parametrize(
    "in_registry", [True, False], ids=["a-registry-entry", "the-custom-endpoint-of-the-settings"]
)
def test_a_projects_refusal_fallback_model_runs_on_its_own_endpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, in_registry: bool
) -> None:
    """The fallback a run reads from its ``Config`` overlay (a project's
    choice) replaces the daemon's, and a custom model takes the refused
    request on its own endpoint (the one of its ``MY_MODELS.json`` entry, or
    the settings' custom endpoint when it is that endpoint's model) with
    that endpoint's key and headers and over the API it serves: nothing the
    run says of the refusing model's endpoint goes with it."""
    monkeypatch.setattr(model_info, "USER_MY_MODELS_PATH", tmp_path / "MY_MODELS.json")
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    _name_refusal_fallback(monkeypatch, "no-such-model-under-test")
    refusal = _responses_incomplete("content_filter", _OPENAI_PRIMARY)

    with (
        ScriptedOpenAIServer(_RefusesPrimary(refusal)) as server,
        ScriptedOpenAIServer(_RefusesPrimary(refusal)) as own_server,
        config_module.run_overlay() as overlay,
    ):
        endpoint: dict[str, Any] = {
            "endpoint": own_server.base_url, "api_key": "sk-own", "headers": "X-Own: 1"
        }
        if in_registry:
            name = _OWN_ENDPOINT_MODEL
            assert model_info.save_custom_model(name, **endpoint) is None
        else:
            user_config.save_config({f"custom_{key}": value for key, value in endpoint.items()})
            name = f"custom/{own_server.base_url.rsplit('/', 1)[-1]}"
            # The registry prices the endpoint's model, as a task on it needs.
            assert model_info.save_custom_model(name) is None
        overlay["refusal_fallback_model"] = name
        notices = _run_refused(monkeypatch, server)
        seen, own_requests = _models_seen(server), list(own_server.requests)

    assert seen == [_OPENAI_PRIMARY]
    assert [str(r.body.get("model")) for r in own_requests] == [name]
    # The run forced /responses on the refusing model's endpoint only.
    assert own_requests[0].path.endswith("/chat/completions")
    headers = own_requests[0].headers
    assert headers["authorization"] == "Bearer sk-own"
    assert headers["x-own"] == "1" and "x-primary" not in headers
    assert notices[0].startswith(f"Switched model from {_OPENAI_PRIMARY} to {name}")


def _generate(server: ScriptedOpenAIServer, error: type[Exception]) -> tuple[str | None, list[str]]:
    """Run one generation without tools on the primary model of *server*.

    Returns:
        The text of the answer (``None`` when the run ended with
        *error*) and the notices of the run.
    """
    printer = CapturePrinter()
    try:
        text: str | None = KISSAgent("refused-generation-under-test").run(
            model_name=_OPENAI_PRIMARY,
            prompt_template="Say it.",
            is_agentic=False,
            max_budget=1.0,
            verbose=False,
            printer=printer,
            model_config={
                "base_url": server.base_url,
                "api_key": "sk-primary",
                "use_responses_api": False,
            },
        )
    except error:
        text = None
    return text, printer.notices()


@pytest.mark.parametrize(
    ("reply", "error", "reason"),
    [
        (
            _chat_cut_short("content_filter", _OPENAI_PRIMARY),
            ContentFilterError,
            _CONTENT_FILTER_STOP,
        ),
        (_content_policy_400(), openai.BadRequestError, "a content policy refusal of the request"),
        (_chat_cut_short("length", _OPENAI_PRIMARY), OutputCapError, ""),
    ],
    ids=["content-filter-stop", "content-policy-http-error", "output-cap-cut-off"],
)
def test_a_refused_generation_without_tools_is_made_once_more_on_the_refusal_fallback_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    reply: Reply,
    error: type[Exception],
    reason: str,
) -> None:
    """A non-agentic run is one request, and it has one recovery: refused on
    content policy, the request is made once more on the refusal fallback
    model of the settings.  With none named, on a daemon that pins its
    tasks' model, or after any other failure (a cut-off), the error ends
    the run as it did before the setting existed."""
    monkeypatch.setattr(model_info, "USER_MY_MODELS_PATH", tmp_path / "MY_MODELS.json")
    _register(monkeypatch, _OPENAI_PRIMARY, None)

    with (
        ScriptedOpenAIServer(_RefusesPrimary(reply, _says_partial)) as server,
        ScriptedOpenAIServer(_says_partial) as own_server,
    ):
        saved = model_info.save_custom_model(_OWN_ENDPOINT_MODEL, endpoint=own_server.base_url)
        assert saved is None
        outcomes = []
        for setting, pinned in (("", ""), (_OWN_ENDPOINT_MODEL, "1"), (_OWN_ENDPOINT_MODEL, "")):
            _name_refusal_fallback(monkeypatch, setting)
            monkeypatch.setenv(model_families.PIN_TASK_MODEL_ENV, pinned)
            outcomes.append(_generate(server, error))
        seen, own_seen = _models_seen(server), _models_seen(own_server)

    switched = (
        "partial",
        [
            f"Switched model from {_OPENAI_PRIMARY} to {_OWN_ENDPOINT_MODEL} after {reason}; it "
            "is the refusal fallback model of the settings"
        ],
    )
    assert outcomes == [(None, []), (None, []), switched if reason else (None, [])]
    assert seen == [_OPENAI_PRIMARY] * 3
    assert own_seen == ([_OWN_ENDPOINT_MODEL] if reason else [])


class _SavesAfterTheRead:
    """Within the block, the settings are saved with *setting* just after a refusal read them.

    ``reads`` counts the returns of
    :func:`~kiss.core.models.model_families.refusal_fallback_model`; only
    the first one is followed by the save.  The returns are observed by a
    ``sys.monitoring`` tool of its own that instruments that function
    alone, so the profile hooks of every thread are left as they were.
    """

    _CODE = model_families.refusal_fallback_model.__code__

    def __init__(self, setting: str) -> None:
        self.setting = setting
        self.reads = 0
        self._tool = -1

    def __enter__(self) -> _SavesAfterTheRead:
        mon = sys.monitoring
        self._tool = next(tool for tool in range(6) if mon.get_tool(tool) is None)
        mon.use_tool_id(self._tool, "kiss.tests save after the refusal read")
        mon.register_callback(self._tool, mon.events.PY_RETURN, self._on_return)
        mon.set_local_events(self._tool, self._CODE, mon.events.PY_RETURN)
        return self

    def __exit__(self, *exc: object) -> None:
        mon = sys.monitoring
        mon.set_local_events(self._tool, self._CODE, 0)
        mon.register_callback(self._tool, mon.events.PY_RETURN, None)
        mon.free_tool_id(self._tool)

    def _on_return(self, code: CodeType, offset: int, value: object) -> None:
        self.reads += 1
        if self.reads == 1:
            config_module.DEFAULT_CONFIG.refusal_fallback_model = self.setting


@pytest.mark.parametrize(
    ("read", "saved", "answer"),
    [(_OWN_ENDPOINT_MODEL, "", "partial"), ("", _OWN_ENDPOINT_MODEL, None)],
    ids=["named-then-cleared", "cleared-then-named"],
)
def test_a_settings_change_never_sends_a_refused_generation_to_the_declared_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, read: str, saved: str, answer: str | None
) -> None:
    """A refusal reads the setting once.  Saved between that read and the
    switch, the settings change nothing: a refused generation is answered by
    the refusal fallback model it read or ends with the refusal, never by the
    fallback the catalog declares for the refusing model, which is no
    recovery of such a run."""
    monkeypatch.setattr(model_info, "USER_MY_MODELS_PATH", tmp_path / "MY_MODELS.json")
    _register(monkeypatch, _OPENAI_PRIMARY, _OPENAI_OTHER)
    _register(monkeypatch, _OPENAI_OTHER, None)
    _name_refusal_fallback(monkeypatch, read)
    save = _SavesAfterTheRead(saved)

    with (
        ScriptedOpenAIServer(_RefusesPrimary(_content_policy_400(), _says_partial)) as server,
        ScriptedOpenAIServer(_says_partial) as own_server,
    ):
        own = own_server.base_url
        assert model_info.save_custom_model(_OWN_ENDPOINT_MODEL, endpoint=own) is None
        with save:
            text, _notices = _generate(server, openai.BadRequestError)
        seen, own_seen = _models_seen(server), _models_seen(own_server)

    assert save.reads == 1
    assert config_module.DEFAULT_CONFIG.refusal_fallback_model == saved
    assert text == answer
    assert seen == [_OPENAI_PRIMARY]
    assert own_seen == ([_OWN_ENDPOINT_MODEL] if answer else [])


def test_a_fresh_installation_names_minimax_m4_and_keeps_the_model_picked(tmp_path: Path) -> None:
    """Without ``KISS_REFUSAL_FALLBACK_MODEL`` (this suite sets it empty), a new
    process has ``openrouter/minimax/minimax-m4`` as its refusal fallback
    model and as the stored settings' default; a model saved in the settings
    reaches the process, and a junk value is the default again."""
    script = (
        "from kiss.core.config import DEFAULT_CONFIG\n"
        "from kiss.core.user_config import apply_config_to_env, load_config, save_config\n"
        "print(DEFAULT_CONFIG.refusal_fallback_model)\n"
        "print(load_config()['refusal_fallback_model'])\n"
        "for value in ('model-picked', 7):\n"
        "    save_config({'refusal_fallback_model': value})\n"
        "    apply_config_to_env(load_config())\n"
        "    print(DEFAULT_CONFIG.refusal_fallback_model)\n"
    )
    env = source_pinned_env(KISS_HOME=str(tmp_path))
    env.pop("KISS_REFUSAL_FALLBACK_MODEL", None)
    done = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.stdout.split() == [_MINIMAX, _MINIMAX, "model-picked", _MINIMAX], done.stderr


_CUT_OFF_FINISH = (_tool_block("toolu_1", "finish"), '{"result": "do')


def _run_anthropic(
    agent: KISSAgent, printer: CapturePrinter, model_config: dict[str, Any]
) -> str:
    return agent.run(
        model_name=_ANTHROPIC_PRIMARY,
        prompt_template="Do the task.",
        max_steps=5,
        max_budget=1.0,
        verbose=False,
        printer=printer,
        model_config=model_config,
    )


def test_anthropic_native_effort_is_lowered_for_the_retry(
    monkeypatch: pytest.MonkeyPatch,
    anthropic_server: ScriptedOpenAIServer,
    anthropic_scripts: dict[str, list[list[bytes]]],
) -> None:
    """A caller's native ``output_config.effort`` is what the first request
    runs at; the retry of a request the cap cut short runs at ``low`` all the
    same, as its notice says, and the rest of ``output_config`` stays."""
    _register(
        monkeypatch, _ANTHROPIC_PRIMARY, _OPENAI_OTHER, thinking="high", extended_thinking=False
    )
    _register(monkeypatch, _OPENAI_OTHER, None)
    _ensure_key(monkeypatch, "ANTHROPIC_API_KEY")
    anthropic_scripts[_ANTHROPIC_PRIMARY] = [
        _anthropic_stream(_ANTHROPIC_PRIMARY, "max_tokens", [_CUT_OFF_FINISH]),
        _anthropic_stream(
            _ANTHROPIC_PRIMARY,
            "tool_use",
            [(_tool_block("toolu_2", "finish"), '{"result": "done"}')],
        ),
    ]
    printer = CapturePrinter()
    agent = KISSAgent("native-effort-retry")
    agent.pre_step_hook = _point_at(anthropic_server, "http://127.0.0.1:9/unused")
    result = _run_anthropic(
        agent, printer, {"output_config": {"effort": "max", "format": {"type": "json"}}}
    )

    assert result == "done"
    assert _models_seen(anthropic_server) == [_ANTHROPIC_PRIMARY] * 2
    assert [r.body["output_config"] for r in anthropic_server.requests] == [
        {"effort": "max", "format": {"type": "json"}},
        {"effort": "low", "format": {"type": "json"}},
    ]
    assert printer.notices() == [
        "Retrying the request at reasoning effort low after max_tokens"
    ]
    # The override lasted one turn: the caller's configuration is intact.
    assert agent.model.model_config["output_config"]["effort"] == "max"
    assert "reasoning_effort" not in agent.model.model_config


def test_anthropic_native_low_effort_switches_without_a_retry(
    monkeypatch: pytest.MonkeyPatch,
    anthropic_server: ScriptedOpenAIServer,
    anthropic_scripts: dict[str, list[list[bytes]]],
) -> None:
    """A native ``output_config.effort`` already at ``low`` leaves no lower
    effort to retry at, whatever the catalog level: the run switches at once."""
    _register(
        monkeypatch, _ANTHROPIC_PRIMARY, _OPENAI_OTHER, thinking="high", extended_thinking=False
    )
    _register(monkeypatch, _OPENAI_OTHER, None)
    _ensure_key(monkeypatch, "ANTHROPIC_API_KEY")
    _ensure_key(monkeypatch, "OPENAI_API_KEY")
    anthropic_scripts[_ANTHROPIC_PRIMARY] = [
        _anthropic_stream(_ANTHROPIC_PRIMARY, "max_tokens", [_CUT_OFF_FINISH])
    ]

    def respond(request: Request) -> Reply:
        return _chat_finish(str(request.body.get("model")))

    printer = CapturePrinter()
    with ScriptedOpenAIServer(respond) as server:
        agent = KISSAgent("native-low-effort")
        agent.pre_step_hook = _point_at(anthropic_server, server.base_url)
        result = _run_anthropic(agent, printer, {"output_config": {"effort": "low"}})
        openai_seen = _models_seen(server)

    assert result == "done"
    assert _models_seen(anthropic_server) == [_ANTHROPIC_PRIMARY]
    assert [r.body["output_config"]["effort"] for r in anthropic_server.requests] == ["low"]
    assert openai_seen == [_OPENAI_OTHER]
    assert printer.notices() == [
        f"Switched model from {_ANTHROPIC_PRIMARY} to {_OPENAI_OTHER} after an output "
        'cap cut-off (stop_reason="max_tokens")'
    ]


# --- A provider that cannot be connected to: wait, then its fallback -------------------
#
# The 2026-11-28 report.  A task 124 steps in died of "3 consecutive errors.  Last
# error: Connection error." within two seconds, and so did "continue the task" a
# minute later, both after the network was back: the Anthropic host still resolved to
# an address whose certificate failed verification, while OpenAI's host answered.


def note(text: str) -> str:
    """Keep a note.

    Args:
        text: The note.
    """
    return "noted"


def _after_first_step(request: Request) -> bool:
    """Whether *request* follows the turn in which the model called ``note``."""
    return any(message.get("role") == "tool" for message in request.body["messages"])


class _PresentsCertificate(socketserver.BaseRequestHandler):
    """Shows the client the server's certificate in a TLS handshake of at most 5 s.

    The client ends the connection once it has seen the certificate, so the
    handshake fails and there is nothing to read; the server closes it.
    """

    server: _UntrustedTLSServer  # pyright: ignore[reportIncompatibleVariableOverride]

    def handle(self) -> None:
        self.request.settimeout(5)
        try:
            self.server.tls.wrap_socket(self.request, server_side=True).close()
        except OSError:  # the client rejected the certificate, or timed out
            pass


class _UntrustedTLSServer(socketserver.ThreadingTCPServer):
    """A local TLS endpoint that handshakes in each connection's own thread.

    The listening socket stays plain, so a client that never completes its
    handshake cannot hold up ``accept`` or :meth:`shutdown`.
    """

    daemon_threads = True

    def __init__(self, tls: ssl.SSLContext) -> None:
        super().__init__(("127.0.0.1", 0), _PresentsCertificate)
        self.tls = tls


@pytest.fixture
def untrusted_host(tmp_path: Path) -> Generator[str]:
    """The URL of a TLS endpoint whose certificate no client trusts: no request
    connects to it.  The endpoint keeps its port for the whole test."""
    generate_local_ca(tmp_path / "cert.pem", tmp_path / "key.pem")
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(tmp_path / "cert.pem", tmp_path / "key.pem")
    with _UntrustedTLSServer(tls) as server:
        serving = threading.Thread(target=server.serve_forever, daemon=True)
        serving.start()
        try:
            yield f"https://127.0.0.1:{server.server_address[1]}"
        finally:
            server.shutdown()
            serving.join(timeout=5)


def _run_routed(
    endpoint: Callable[[int, str], str],
    printer: CapturePrinter | None,
    tools: list[Callable[..., Any]] | None = None,
    prompt: str = "Do the task.",
) -> str:
    """Run an agent on the primary model; *endpoint* gives the base URL each step
    connects to, from the step's number and the name of the model it runs on."""
    agent = KISSAgent("failover-under-test")

    def route(m: Any) -> None:
        m.base_url = endpoint(agent.step_count, m.model_name)

    agent.pre_step_hook = route
    return agent.run(
        model_name=_OPENAI_PRIMARY,
        prompt_template=prompt,
        tools=tools,
        max_steps=8,
        max_budget=1.0,
        verbose=False,
        printer=printer,
        model_config={
            "base_url": endpoint(1, _OPENAI_PRIMARY),
            "api_key": "sk-test",
            "use_responses_api": False,
        },
    )


def _retries(notices: list[str]) -> list[str]:
    """What each notice says after the cause, e.g. ``retrying in 2 s (attempt 3 of 12)``."""
    return [notice.rpartition("; ")[2] for notice in notices]


def test_a_working_run_waits_out_a_provider_it_cannot_connect_to(
    monkeypatch: pytest.MonkeyPatch, untrusted_host: str
) -> None:
    """Once a model has answered, a request that cannot connect is sent again: at
    once after the first failure, then after 1 s, 2 s, ...  As many failures in a
    row as used to end the run are waited out and the run finishes on the same
    model.  None of them reached the provider."""
    _register(monkeypatch, _OPENAI_PRIMARY, None)
    printer = CapturePrinter()

    def respond(request: Request) -> Reply:
        if _after_first_step(request):
            return _chat_finish(_OPENAI_PRIMARY)
        return _chat_tool_call(_OPENAI_PRIMARY, "note", {"text": "started"})

    started = time.monotonic()
    with ScriptedOpenAIServer(respond) as server:

        def endpoint(step: int, model: str) -> str:
            return untrusted_host if step in (2, 3, 4) else server.base_url

        result = _run_routed(endpoint, printer, [note])
        requests = len(server.requests)

    assert result == "done"
    assert requests == 2
    assert time.monotonic() - started >= 3
    notices = printer.notices()
    untrusted = f"No connection to {_OPENAI_PRIMARY} (SSLCertVerificationError: "
    assert all(notice.startswith(untrusted) for notice in notices)
    assert _retries(notices) == [
        "retrying in 1 s (attempt 2 of 12)",
        "retrying in 2 s (attempt 3 of 12)",
    ]


def test_a_provider_that_cannot_be_connected_to_hands_over_to_its_fallback(
    monkeypatch: pytest.MonkeyPatch, untrusted_host: str
) -> None:
    """Before any model has answered the endpoint may simply be wrong: it gets the
    three attempts of before, and then the run goes on with the model's fallback,
    which is reached where the model is not."""
    _register(monkeypatch, _OPENAI_PRIMARY, _ANTHROPIC_OTHER)
    _register(monkeypatch, _ANTHROPIC_OTHER, None)
    printer = CapturePrinter()

    def respond(request: Request) -> Reply:
        return _chat_finish(str(request.body.get("model")))

    with ScriptedOpenAIServer(respond) as server:

        def endpoint(step: int, model: str) -> str:
            return untrusted_host if model == _OPENAI_PRIMARY else server.base_url

        result = _run_routed(endpoint, printer)
        seen = _models_seen(server)

    assert result == "done"
    assert seen == [_ANTHROPIC_OTHER]
    assert _retries(printer.notices()) == [
        "retrying in 1 s (attempt 2 of 3)",
        f"Switched model from {_OPENAI_PRIMARY} to {_ANTHROPIC_OTHER} after repeated "
        "failures to connect",
    ]


@pytest.mark.parametrize(
    ("unreachable", "fallback", "delivered"),
    [
        ((), None, [_OPENAI_PRIMARY] * 6),
        ((1,), None, [_OPENAI_PRIMARY] * 2),
        ((1, 3), _ANTHROPIC_OTHER, [_OPENAI_PRIMARY, _ANTHROPIC_OTHER]),
    ],
    ids=["as-before", "sent-once", "over-to-the-fallback"],
)
def test_three_failures_that_may_have_reached_the_provider_end_the_run(
    monkeypatch: pytest.MonkeyPatch,
    untrusted_host: str,
    unreachable: tuple[int, ...],
    fallback: str | None,
    delivered: list[str],
) -> None:
    """A connection lost after the request was sent is not waited out: the provider
    may bill every copy of such a request, so three in a row end the run, each sent a
    second time by the SDK without saying so, as before.  That silent second attempt
    hides what became of the first, so a failure to connect counts as one of the
    three, and from then on each request is sent once.  When a further failure to
    connect hands the run over to the fallback, the errors counted so far stay counted
    and that model sends once as well, until it has answered: the switch gives the run
    no new errors to spend on copies whose response may be lost."""
    _register(monkeypatch, _OPENAI_PRIMARY, fallback)
    _register(monkeypatch, _ANTHROPIC_OTHER, None)
    printer = CapturePrinter()

    def respond(request: Request) -> Reply:
        return Reply(drop=True)

    with ScriptedOpenAIServer(respond) as server, pytest.raises(KISSError) as info:

        def endpoint(step: int, model: str) -> str:
            return untrusted_host if step in unreachable else server.base_url

        _run_routed(endpoint, printer)

    assert "failed with 3 consecutive errors. Last error: Connection error." in str(info.value)
    assert _models_seen(server) == delivered
    switch = (
        f"Switched model from {_OPENAI_PRIMARY} to {fallback} after repeated failures to connect"
    )
    assert printer.notices() == ([switch] if fallback else [])


def test_anthropic_request_is_sent_once_after_a_failed_connect(
    monkeypatch: pytest.MonkeyPatch,
    anthropic_server: ScriptedOpenAIServer,
    anthropic_scripts: dict[str, list[list[bytes]]],
    untrusted_host: str,
) -> None:
    """The Anthropic adapter sends once as well: after the step that could not connect,
    the two requests whose responses are lost reach the provider once each."""
    _register(monkeypatch, _ANTHROPIC_PRIMARY, None, extended_thinking=False)
    anthropic_scripts[_ANTHROPIC_PRIMARY] = [[]]
    agent = KISSAgent("failover-under-test")

    def route(m: Any) -> None:
        url = untrusted_host if agent.step_count == 1 else _root(anthropic_server)
        if url not in str(m.client.base_url):
            m.client = anthropic.Anthropic(api_key="test-key", base_url=url, max_retries=1)

    agent.pre_step_hook = route
    with pytest.raises(KISSError) as info:
        _run_anthropic(agent, CapturePrinter(), {})

    address = _root(anthropic_server).removeprefix("http://")
    assert (
        f"failed with 3 consecutive errors. Last error: Connection to {address} failed: "
        "Server disconnected without sending a response."
    ) in str(info.value)
    assert _models_seen(anthropic_server) == [_ANTHROPIC_PRIMARY] * 2


def test_a_host_with_an_untrusted_certificate_ends_the_run_naming_it(
    monkeypatch: pytest.MonkeyPatch, untrusted_host: str
) -> None:
    """With no fallback, the error names what the SDK's "Connection error." hides:
    the certificate that failed verification and how such a host can come to answer.
    The wait before the last attempt does not need a printer to announce it.  The
    adapter sends a text with a lone surrogate from the handler of the encoding
    error; that error is not taken for the cause."""
    _register(monkeypatch, _OPENAI_PRIMARY, None)

    def endpoint(step: int, model: str) -> str:
        return untrusted_host

    started = time.monotonic()
    with pytest.raises(KISSError) as info:
        _run_routed(endpoint, None, prompt="Do the task \ud800.")

    assert time.monotonic() - started >= 1
    error = str(info.value)
    # Windows reports its own trust provider's diagnosis, not OpenSSL's
    # "certificate verify failed". The user must see the actual cause on either system.
    cause = info.value.__cause__
    while cause is not None and not isinstance(cause, ssl.SSLCertVerificationError):
        cause = cause.__cause__ or cause.__context__
    assert cause is not None
    assert (
        f"failed with 3 consecutive errors. Last error: SSLCertVerificationError: {cause}" in error
    )
    assert "presented a certificate that failed verification" in error
    assert "a router or a captive portal" in error


class _StopsInTheThirdWait(CapturePrinter):
    """Presses Stop (sets *stop*) once the calling thread is parked in the run's third
    wait to reconnect, the one of 4 s, and notes when.

    The notice of that wait sets ``announced``; the helper thread then waits
    for the run's thread to block in that wait (:meth:`_parked`), sets *stop*
    and notes the time in ``stopped_at``.  Use as a context manager: the
    helper runs for the block and is ended and joined on exit.
    """

    def __init__(self, stop: threading.Event) -> None:
        super().__init__()
        self.stop = stop
        self.announced = threading.Event()
        self.third_wait_began: float | None = None
        self.stopped_at: float | None = None
        self._run_thread = threading.get_ident()
        self._done = threading.Event()
        self._helper = threading.Thread(target=self._press, daemon=True)

    def __enter__(self) -> _StopsInTheThirdWait:
        self._helper.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._done.set()
        self._helper.join(timeout=10)
        assert not self._helper.is_alive()

    def print(self, content: Any, type: str = "text", **kwargs: Any) -> None:  # noqa: A002
        super().print(content, type, **kwargs)
        if type == "system_prompt" and "retrying in 4 s" in str(content):
            self.third_wait_began = time.monotonic()
            self.announced.set()

    def _parked(self) -> bool:
        """Whether the run's thread is blocked on the event of a ``wait_interruptible``."""
        frame = sys._current_frames().get(self._run_thread)
        if frame is None or frame.f_code is not threading.Condition.wait.__code__:
            return False
        while frame is not None and frame.f_code is not wait_interruptible.__code__:
            frame = frame.f_back
        return frame is not None

    def _press(self) -> None:
        """Set *stop* once the announced wait is parked, within 30 s or until the block ends."""
        deadline = time.monotonic() + 30
        while not self._done.wait(0.005) and time.monotonic() < deadline:
            if self.announced.is_set() and self._parked():
                self.stopped_at = time.monotonic()
                self.stop.set()
                return


def test_a_stop_ends_the_wait_to_reconnect(
    monkeypatch: pytest.MonkeyPatch, untrusted_host: str
) -> None:
    """A run waiting to reconnect (4 s, at its third wait) ends when the user presses
    Stop, not when the wait is over."""
    _register(monkeypatch, _OPENAI_PRIMARY, None)
    stop = threading.Event()
    printer = _StopsInTheThirdWait(stop)

    def respond(request: Request) -> Reply:
        return _chat_tool_call(_OPENAI_PRIMARY, "note", {"text": "started"})

    stop_signal.set_thread_stop_event(stop)
    try:
        with ScriptedOpenAIServer(respond) as server, printer:

            def endpoint(step: int, model: str) -> str:
                return server.base_url if step == 1 else untrusted_host

            with pytest.raises(KeyboardInterrupt):
                _run_routed(endpoint, printer, [note])
            ended = time.monotonic()
    finally:
        stop_signal.set_thread_stop_event(None)

    assert printer.third_wait_began is not None
    assert printer.stopped_at is not None, "Stop was never pressed in the parked 4 s wait"
    assert ended - printer.stopped_at < 1.0
    assert ended - printer.third_wait_began < 4.0  # the 4 s wait did not run out


# --- OpenRouter's 402 for a key whose credits in-flight requests have reserved ---------

_IN_FLIGHT_MESSAGE = (
    "This request would exceed your available credits given your current in-flight "
    "requests. Retry after in-flight requests settle, or add credits."
)


def _in_flight_402() -> Reply:
    """OpenRouter's answer while the key's running requests hold its credits (88893a80)."""
    return Reply(
        status=402,
        json_body={
            "error": {
                "message": _IN_FLIGHT_MESSAGE,
                "code": 402,
                "metadata": {
                    "reason": "in_flight_budget_exhausted",
                    "limit_source": "openrouter_in_flight_budget",
                },
            }
        },
    )


def test_in_flight_refusals_are_waited_out_not_retried_three_times(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Four 402 "in_flight_budget_exhausted" refusals in a row, one more than
    MAX_CONSECUTIVE_ERRORS, do not end the run: each is followed by a wait and the
    same request, with no "Please try again" message added, and the fifth succeeds.
    Twenty tasks of 2026-12-06..13 died of "3 consecutive errors" on this reply."""
    from kiss.core import kiss_agent as kiss_agent_module

    monkeypatch.setattr(kiss_agent_module, "CONNECT_RETRY_MAX_SECONDS", 0.01)
    _register(monkeypatch, _OPENAI_PRIMARY, None)
    refusals = [4]

    def respond(request: Request) -> Reply:
        if refusals[0]:
            refusals[0] -= 1
            return _in_flight_402()
        return _responses_finish(str(request.body.get("model")))

    printer = CapturePrinter()
    with ScriptedOpenAIServer(respond) as server:
        result = _run_openai(server, printer, _OPENAI_PRIMARY, responses_api=True)
        bodies = [json.dumps(r.body.get("input")) for r in server.requests]

    assert result == "done"
    assert len(bodies) == 5 and len(set(bodies)) == 1
    assert "Please try again" not in bodies[-1]
    assert printer.notices() == [
        f"{_OPENAI_PRIMARY}'s provider is waiting for in-flight requests to settle; "
        f"retrying in 0 s (attempt {n} of {kiss_agent_module.MAX_IN_FLIGHT_WAITS})"
        for n in range(1, 5)
    ]


def _rate_limited(
    retry_after: str | None = None,
    code: str = "rate_limit_exceeded",
    # "API key" is a phrase of _NON_RETRYABLE_PHRASES: the 429 outranks it.
    message: str = "Rate limit exceeded for this API key; retry shortly",
) -> Reply:
    """A provider's 429 ("temporarily rate-limited upstream"), with a ``Retry-After`` if given."""
    return Reply(
        status=429,
        json_body={"error": {"message": message, "code": code}},
        headers={"Retry-After": retry_after} if retry_after is not None else {},
    )


@pytest.mark.parametrize(
    ("refusal", "match", "sent", "waits"),
    [
        (_in_flight_402(), "3 consecutive refusals for in-flight requests", 3, 2),
        # Each a request the SDK sends twice (its one retry of a 429).
        (_rate_limited(), "3 consecutive rate-limit answers", 6, 2),
        # The code alone says so: openai 3 puts only the message into the error's text.
        (_rate_limited(code="insufficient_quota", message="You exceeded your current quota, "
                       "please check your plan and billing details."),
         "3 consecutive errors", 6, 0),
    ],
    ids=["in-flight", "rate-limited", "out-of-credit"],
)
def test_in_flight_refusals_that_never_settle_end_the_run(
    monkeypatch: pytest.MonkeyPatch, refusal: Reply, match: str, sent: int, waits: int
) -> None:
    """A key whose credits stay reserved, or whose requests stay rate-limited, ends
    the run after MAX_IN_FLIGHT_WAITS waits, naming the provider's text.  An account
    out of credit is no rate limit: three answers end it without a wait."""
    from kiss.core import kiss_agent as kiss_agent_module

    monkeypatch.setattr(kiss_agent_module, "CONNECT_RETRY_MAX_SECONDS", 0.01)
    monkeypatch.setattr(kiss_agent_module, "MAX_IN_FLIGHT_WAITS", 2)
    _register(monkeypatch, _OPENAI_PRIMARY, None)

    printer = CapturePrinter()
    with ScriptedOpenAIServer(lambda request: refusal) as server:
        with pytest.raises(KISSError, match=match):
            _run_openai(server, printer, _OPENAI_PRIMARY, responses_api=True, max_steps=10)

        assert len(server.requests) == sent
    assert len([notice for notice in printer.notices() if "retrying in" in notice]) == waits


def test_rate_limit_answers_are_waited_out_for_their_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three 429s in a row no longer end the run (2026-12-21: 15 of 45 sub-agents):
    the same request is sent again after each wait, which lasts at least what a
    ``Retry-After`` asks for, in seconds or as an HTTP date; a past date, or none,
    adds nothing."""
    from kiss.core import kiss_agent as kiss_agent_module

    monkeypatch.setattr(kiss_agent_module, "CONNECT_RETRY_MAX_SECONDS", 0.01)
    _register(monkeypatch, _OPENAI_PRIMARY, None)
    # Pairs: the SDK retries a 429 once itself.  "soon" is a date 2 s after the answer,
    # "asctime" the same in the form that names no zone (UTC).
    retry_after = ["1"] * 2 + ["Wed, 21 Oct 2015 07:28:00 GMT"] * 2 + [None] * 2
    retry_after += ["soon"] * 2 + ["asctime"] * 2
    arrivals: list[float] = []
    # Per answer that names a date, the time it names (whole seconds).
    targets: dict[int, float] = {}

    def respond(request: Request) -> Reply:
        arrivals.append(time.time())
        if retry_after:
            value = retry_after.pop(0)
            if value in ("soon", "asctime"):
                target = time.time() + 2
                targets[len(arrivals) - 1] = float(int(target))
                value = (
                    email.utils.formatdate(target, usegmt=True)
                    if value == "soon"
                    else time.asctime(time.gmtime(target))
                )
            return _rate_limited(value)
        return _responses_finish(str(request.body.get("model")))

    printer = CapturePrinter()
    with ScriptedOpenAIServer(respond) as server:
        result = _run_openai(server, printer, _OPENAI_PRIMARY, responses_api=True)
        bodies = [json.dumps(r.body.get("input")) for r in server.requests]

    assert result == "done"
    assert len(bodies) == 11 and len(set(bodies)) == 1
    notices = printer.notices()
    assert notices[:3] == [
        f"{_OPENAI_PRIMARY}'s provider rate-limits the requests; retrying in {seconds} s "
        f"(attempt {n} of {kiss_agent_module.MAX_IN_FLIGHT_WAITS})"
        for n, seconds in [(1, 1), (2, 0), (3, 0)]
    ]
    assert len(notices) == 5
    # The answers 7 and 9 end a pair the agent waits after (the SDK sent each request
    # twice): the next request is not sent before the date, and the notice names what
    # was left of it when the answer came, at most what was left when it was sent.
    for n, answer in ((4, 7), (5, 9)):
        # 10 ms: the wait runs on the monotonic clock, the date on the wall clock.
        assert arrivals[answer + 1] >= targets[answer] - 0.01
        left = re.fullmatch(
            rf".* retrying in (\d+) s \(attempt {n} of \d+\)", notices[n - 1]
        )
        assert left is not None
        assert 0 <= int(left[1]) <= round(targets[answer] - arrivals[answer])
