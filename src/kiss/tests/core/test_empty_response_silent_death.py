# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: agent must not silently die with "(no result)" when the
model returns empty assistant turns.

Bug reproduction (claude-fable-5 production failures, tasks 3706/3707/3708/3710
in ~/.kiss/history.db):

The model returns an assistant message with empty ``content`` and no tool
calls (e.g. after a streaming/reasoning-block parsing hiccup in the provider
adapter).  In ``KISSAgent._execute_step``, ``function_calls`` is empty and
``response_text`` is ``""``.  After ``MAX_CONSECUTIVE_NO_TOOL_CALLS`` (=2)
such turns, the loop returns ``str(response_text)`` → ``""``.

``JsonPrinter._broadcast_result`` then substitutes the literal string
``"(no result)"`` for the empty body, and downstream ``RelentlessAgent``
parses an empty YAML payload (``yaml.safe_load("") -> None -> {}``) and
returns ``""``, which ``task_runner`` finally persists as the string
``"No summary available"``.  The user sees nothing actionable.

Fix: when the agent has accumulated ``MAX_CONSECUTIVE_NO_TOOL_CALLS``
consecutive empty (whitespace-only, no tool-calls) responses, raise a
``KISSError`` with a clear diagnostic instead of silently returning ``""``.
``RelentlessAgent`` already routes ``KISSError`` into a visible
``success=False`` result, so the user sees the actual cause.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import KISSError
from kiss.core.models import model_families
from kiss.core.models.model_info import MODEL_INFO
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer

# A routed name: it has no OpenRouter twin, so after the empty turns the
# loop raises instead of switching to a real fallback model (which it
# would do for ``gpt-4o-mini`` whenever ``OPENROUTER_API_KEY`` is set).
_MODEL = "openrouter/openai/gpt-4o-mini"


@pytest.fixture(autouse=True)
def _no_declared_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the model to no fallback even if ``~/.kiss/MY_MODELS.json`` declares one.

    Repeated empty turns also fail over to a model of another family when
    one is configured on the machine; an empty preference list keeps that
    from reaching a real provider here.
    """
    monkeypatch.setattr(MODEL_INFO[_MODEL], "fallback", None)
    monkeypatch.setattr(model_families, "SECOND_OPINION_MODELS", ())


def _empty_assistant_response() -> dict[str, Any]:
    """OpenAI-compatible response with empty content and no tool_calls."""
    return {
        "id": "chatcmpl-test-empty",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 0,
            "total_tokens": 10,
        },
    }


def _tool_call_response(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test-tool",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(args),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 10,
            "total_tokens": 20,
        },
    }


def _always_empty(_request: Request) -> Reply:
    """Answer every request with an empty assistant turn (no text, no tool_calls)."""
    return Reply(json_body=_empty_assistant_response())


def _tool_results(request: Request) -> list[str]:
    """Return the contents of the ``role="tool"`` messages of *request*."""
    return [m["content"] for m in request.body["messages"] if m.get("role") == "tool"]


def _tool_call_then_empty(request: Request) -> Reply:
    """Call ``run_command`` until a request carries its result, then answer empty."""
    if _tool_results(request):
        return Reply(json_body=_empty_assistant_response())
    return Reply(json_body=_tool_call_response("call_ls", "run_command", {"command": "echo hi"}))


def run_command(command: str) -> str:
    """Pretend to run a shell command.

    Args:
        command: The command line.

    Returns:
        ``ran: <command>``.
    """
    return f"ran: {command}"


class TestEmptyResponseSilentDeath:
    """Regression for claude-fable-5 ``"(no result)"`` silent task death."""

    def test_always_empty_response_raises_kiss_error(self) -> None:
        """When the model only ever returns empty assistant turns, the agent
        must raise a visible ``KISSError`` instead of silently returning the
        empty string (which downstream renders as ``"(no result)"``)."""
        with ScriptedOpenAIServer(_always_empty, joined=True) as server:
            agent = KISSAgent("test-always-empty")
            with pytest.raises(KISSError) as excinfo:
                agent.run(
                    model_name=_MODEL,
                    prompt_template="hi",
                    max_steps=20,
                    max_budget=1.0,
                    verbose=False,
                    model_config={"base_url": server.base_url, "api_key": "sk-test"},
                )
            msg = str(excinfo.value).lower()
            assert "empty" in msg
            assert agent.step_count <= 2, (
                f"Agent took {agent.step_count} steps; expected <=2 before "
                f"raising on consecutive empty responses"
            )

    def test_empty_after_tool_call_raises_kiss_error(self) -> None:
        """Reproduces the exact claude-fable-5 production failure: model
        successfully calls a non-finish tool once, then emits empty assistant
        turns.  The agent must raise ``KISSError``, not silently return ``""``.

        In the production failure (task 3710), the model called Read on a
        file, received the tool_result, and then returned an empty text turn
        — the loop returned ``""`` which rendered as ``"(no result)"`` and
        was persisted as ``"No summary available"``.
        """
        with ScriptedOpenAIServer(_tool_call_then_empty, joined=True) as server:
            agent = KISSAgent("test-empty-after-tool")
            with pytest.raises(KISSError) as excinfo:
                agent.run(
                    model_name=_MODEL,
                    prompt_template="run a command",
                    tools=[run_command],
                    max_steps=20,
                    max_budget=1.0,
                    verbose=False,
                    model_config={"base_url": server.base_url, "api_key": "sk-test"},
                )
            msg = str(excinfo.value).lower()
            assert "empty" in msg
            assert agent.step_count <= 3, (
                f"Agent took {agent.step_count} steps; expected <=3"
            )
            # One tool call that really ran, then the two empty turns.
            requests = server.requests
            assert len(requests) == 3
            assert _tool_results(requests[0]) == []
            [result] = _tool_results(requests[1])
            assert result.startswith("ran: echo hi\n")
