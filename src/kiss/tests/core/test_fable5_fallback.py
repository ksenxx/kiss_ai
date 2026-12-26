# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the ``claude-fable-5`` non-retryable + fallback fix.

Bug reproduction (production failures in ``~/.kiss/history.db``, all-time,
model = ``claude-fable-5``):

* 5+ tasks failed with Anthropic 404 whose body reads ``"Claude Fable 5
  is not available. Please use Opus 4.8"`` — KISSAgent retried 3× on the
  same non-retryable error and died.
* 10+ tasks died with ``"credit balance is too low"`` (Anthropic 400) —
  same problem, wasted retries against a dead credit balance.

Fix landed:

1. ``_NON_RETRYABLE_PHRASES`` now includes ``"is not available"``,
   ``"not_found_error"``, ``"credit balance is too low"`` so the retry
   loop shortcircuits.
2. ``MODEL_INFO`` entries may declare a ``fallback`` model name.
   ``claude-fable-5`` declared ``"fallback": "claude-opus-4-8"``;
   ``update_models.py`` now names the OpenRouter twin of every Anthropic,
   OpenAI and Gemini model in ``openrouter_fallback`` instead
   (``openrouter/anthropic/claude-fable-5``).
3. On a non-retryable error, ``KISSAgent._try_switch_to_fallback``
   rebuilds the model to the registered fallback (preserving the
   conversation history and the caller's ``model_config`` overrides),
   refreshes the cached tool schema, and the loop transparently
   continues on the fallback.  One-shot guard prevents A→B→A cycles.

These tests exercise the whole path against a local scripted
OpenAI-compatible server: requests of the failing models get the scripted
error (or empty turn), every other model gets a normal ``finish`` tool
call, and the server's request log shows which model each request named.
"""

from __future__ import annotations

import functools
import json
from typing import Any

import pytest

from kiss.core.kiss_agent import _NON_RETRYABLE_PHRASES, KISSAgent
from kiss.core.kiss_error import KISSError
from kiss.core.models import model_families
from kiss.core.models.model_info import (
    MODEL_INFO,
    ModelInfo,
)
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer

_FINISH_RESPONSE: dict[str, Any] = {
    "id": "chatcmpl-fallback-ok",
    "object": "chat.completion",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_finish",
                        "type": "function",
                        "function": {
                            "name": "finish",
                            "arguments": json.dumps({"result": "done"}),
                        },
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}

_EMPTY_RESPONSE: dict[str, Any] = {
    "id": "chatcmpl-empty-primary",
    "object": "chat.completion",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": ""},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10},
}

_NOT_AVAILABLE = Reply(
    status=404,
    json_body={"error": {"type": "not_found_error", "message": "Model is not available."}},
)


@pytest.fixture(autouse=True)
def _unpinned_task_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run unpinned: a benchmark daemon's ``KISS_PIN_TASK_MODEL`` refuses every fallback."""
    monkeypatch.delenv(model_families.PIN_TASK_MODEL_ENV, raising=False)


def _reply_by_model(replies: dict[str, Reply], request: Request) -> Reply:
    """Answer with the scripted reply of the request's model, else a ``finish`` call."""
    return replies.get(request.body.get("model", ""), Reply(json_body=_FINISH_RESPONSE))


def _run_against(replies: dict[str, Reply], primary: str) -> tuple[KISSAgent, Any, list[str]]:
    """Run a fresh agent on *primary* against a server scripted by *replies*.

    Returns:
        The agent, its result (or the exception it raised) and the model
        named by every request the server received, in order.
    """
    agent = KISSAgent("test-fallback")
    with ScriptedOpenAIServer(
        functools.partial(_reply_by_model, replies), joined=True
    ) as server:
        try:
            result: Any = agent.run(
                model_name=primary,
                prompt_template="hi",
                max_steps=5,
                max_budget=1.0,
                verbose=False,
                model_config={"base_url": server.base_url, "api_key": "sk-test"},
            )
        except KISSError as exc:
            result = exc
        models = [request.body.get("model", "") for request in server.requests]
    return agent, result, models


def _register_model(monkeypatch: pytest.MonkeyPatch, name: str, fallback: str | None) -> None:
    """Register a synthetic OpenAI-compatible model declaring *fallback*, for one test.

    Using ``gpt-*`` names ensures the ``model()`` factory routes the
    entries through ``_openai_compatible`` (which honors the caller's
    ``model_config['base_url']``) — we deliberately avoid touching the
    real ``claude-fable-5`` entry so the test does not depend on
    Anthropic credentials or SDK routing.
    """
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
        ),
    )
    # Repeated empty turns fail over to a model of another family when
    # the machine has one configured; the declared fallback stays the
    # only choice here.
    monkeypatch.setattr(model_families, "SECOND_OPINION_MODELS", ())


def _register_synthetic_pair(
    monkeypatch: pytest.MonkeyPatch, primary: str, fallback: str, back: str | None = None
) -> None:
    """Register ``primary → fallback`` and ``fallback → back`` for one test."""
    _register_model(monkeypatch, primary, fallback)
    _register_model(monkeypatch, fallback, back)


class TestNonRetryablePhrases:
    """Direct unit checks on the ``_NON_RETRYABLE_PHRASES`` tuple."""

    def test_new_phrases_are_registered(self) -> None:
        """The three phrases fable-5 needs must be in the tuple."""
        assert "is not available" in _NON_RETRYABLE_PHRASES
        assert "not_found_error" in _NON_RETRYABLE_PHRASES
        assert "credit balance is too low" in _NON_RETRYABLE_PHRASES

    def test_phrases_are_lowercase(self) -> None:
        """``_is_retryable_error`` lowercases ``str(e)`` before checking,
        so every phrase must be stored lowercase to match reliably."""
        for phrase in _NON_RETRYABLE_PHRASES:
            assert phrase == phrase.lower(), phrase


class TestFallbackEndToEnd:
    """End-to-end swap on non-retryable provider errors."""

    def test_404_not_available_triggers_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A 404 body containing ``not_found_error`` + ``is not
        available`` (Anthropic's actual response for gated fable-5)
        must trigger exactly one request to the primary and a swap to
        the fallback model, and the agent must complete on the fallback."""
        primary, fallback = "gpt-primary-under-test", "gpt-fallback-under-test"
        _register_synthetic_pair(monkeypatch, primary, fallback)
        error = Reply(
            status=404,
            json_body={
                "error": {
                    "type": "not_found_error",
                    "message": "Claude Fable 5 is not available. Please use Opus 4.8",
                }
            },
        )
        agent, result, models = _run_against({primary: error}, primary)
        assert result == "done"
        assert agent.model_name == fallback
        assert agent._fallback_used is True
        assert models == [primary, fallback]

    def test_credit_balance_too_low_triggers_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A 400 with ``"credit balance is too low"`` must also fall
        back without retrying the primary (10+ real production failures)."""
        primary, fallback = "gpt-primary-under-test", "gpt-fallback-under-test"
        _register_synthetic_pair(monkeypatch, primary, fallback)
        error = Reply(
            status=400,
            json_body={
                "error": {
                    "type": "invalid_request_error",
                    "message": "Your credit balance is too low to access the Anthropic API.",
                }
            },
        )
        agent, result, models = _run_against({primary: error}, primary)
        assert result == "done"
        assert agent.model_name == fallback
        assert models == [primary, fallback]

    def test_no_fallback_registered_raises_kiss_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If the failing model has no ``fallback`` registered, the
        agent must raise the non-retryable ``KISSError`` after one request
        (preserving the previous behavior)."""
        primary = "gpt-no-fallback-under-test"
        _register_model(monkeypatch, primary, None)
        _agent, result, models = _run_against({primary: _NOT_AVAILABLE}, primary)
        assert isinstance(result, KISSError)
        assert "non-retryable" in str(result).lower()
        assert models == [primary]

    def test_fallback_one_shot_guard(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """When the fallback itself fails with a non-retryable error,
        the agent must NOT switch back — it must raise ``KISSError``.

        We register ``A → B`` and ``B → A`` and make the server return a
        404 for both.  Expected: A hits 404 → swap to B → B hits 404 →
        ``_fallback_used`` is True so ``_try_switch_to_fallback``
        returns ``None`` and the loop raises the non-retryable error.
        Without the guard B would swap back to A.
        """
        primary, fallback = "gpt-loop-primary", "gpt-loop-fallback"
        _register_synthetic_pair(monkeypatch, primary, fallback, back=primary)
        agent, result, models = _run_against(
            {primary: _NOT_AVAILABLE, fallback: _NOT_AVAILABLE}, primary
        )
        assert isinstance(result, KISSError)
        assert "non-retryable" in str(result).lower()
        assert models == [primary, fallback]
        assert agent._fallback_used is True
        assert agent.model_name == fallback


class TestFallbackOnEmptyAssistantTurns:
    """Fallback also covers adapter-level empty-turn aborts.

    The original fable-5 fallback only fired for provider exceptions (404,
    low credit balance, etc.).  The user's still-failing path is different:
    ``_execute_step`` raises ``KISSError`` after two empty/no-tool turns, so
    the old ``except KISSError: raise`` branch bypassed fallback entirely.
    """

    def test_consecutive_empty_responses_switch_to_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        primary = "gpt-empty-primary-under-test"
        fallback = "gpt-empty-fallback-under-test"
        _register_synthetic_pair(monkeypatch, primary, fallback)
        agent, result, models = _run_against(
            {primary: Reply(json_body=_EMPTY_RESPONSE)}, primary
        )
        assert result == "done"
        assert agent.model_name == fallback
        assert agent._fallback_used is True
        assert models == [primary, primary, fallback]


