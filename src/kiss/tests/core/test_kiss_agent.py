# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for KISSAgent: agentic mode, non-agentic mode, retry behavior, error handling.

Merged from: test_kiss_agent_agentic, test_kiss_agent_non_agentic,
test_kiss_agent_coverage, test_error_handling, test_kiss_agent_retry.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import openai
import pytest

from kiss.core.config import DEFAULT_CONFIG
from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import KISSError
from kiss.core.llm_reply import LLMReply
from kiss.core.models.model_info import MODEL_INFO
from kiss.core.printer import Printer
from kiss.core.tool_verdict import ALLOW, Verdict
from kiss.tests.conftest import simple_calculator
from kiss.tests.core import local_anthropic_server as anthropic_server
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer
from kiss.tests.core.test_audit1101_c2_vision_bridge import _vision_endpoint
from kiss.tests.core.test_budget_enforcement_e2e import _tool_calls_response
from kiss.tests.core.test_codex_mcp_bridge import snapshot
from kiss.tests.core.test_vision_bridge_2026_10_31 import TEXT_ONLY_MODEL, _vision_turn

# A routed name has no OpenRouter twin; pinning ``fallback`` to ``None`` as
# well makes "no fallback" hold even if ``~/.kiss/MY_MODELS.json`` declares
# one, so the loop raises instead of swapping models.
_NO_FALLBACK_MODEL = "openrouter/openai/gpt-4o-mini"

_INVALID_KEY = Reply(
    status=401,
    json_body={
        "error": {
            "message": "Incorrect API key provided",
            "type": "invalid_request_error",
            "code": "invalid_api_key",
        }
    },
)


class _InOrder:
    """A responder that answers the n-th request with the n-th of *replies*."""

    def __init__(self, replies: Sequence[dict[str, Any] | Reply]) -> None:
        self.replies = replies
        self.asked = 0

    def __call__(self, request: Request) -> Reply:
        self.asked += 1
        reply = self.replies[self.asked - 1]
        return reply if isinstance(reply, Reply) else Reply(json_body=reply)


def _text_response(text: str) -> dict[str, Any]:
    """A chat-completions reply that says *text* and calls no tool."""
    response = _tool_calls_response([], 10, 5)
    response["choices"][0] |= {
        "message": {"role": "assistant", "content": text},
        "finish_reason": "stop",
    }
    return response


def _config(server: ScriptedOpenAIServer) -> dict[str, str]:
    """The model configuration that sends a run's requests to *server*."""
    return {"base_url": server.base_url, "api_key": "k"}


def _messages(server: ScriptedOpenAIServer) -> list[dict[str, Any]]:
    """The messages of the last request *server* received."""
    messages: list[dict[str, Any]] = server.requests[-1].body["messages"]
    return messages


def test_a_tool_given_twice_is_refused() -> None:
    with (
        ScriptedOpenAIServer(_InOrder([])) as server,
        pytest.raises(KISSError, match="already registered"),
    ):
        KISSAgent("duplicate tool").run(
            model_name="gpt-4o-mini",
            prompt_template="Test prompt",
            tools=[simple_calculator, simple_calculator],
            verbose=False,
            model_config=_config(server),
        )
    assert server.requests == []


def test_a_non_agentic_run_with_tools_is_refused() -> None:
    with (
        ScriptedOpenAIServer(_InOrder([])) as server,
        pytest.raises(KISSError, match="Tools cannot be provided"),
    ):
        KISSAgent("non-agentic tools").run(
            model_name="gpt-4o-mini",
            prompt_template="Test prompt",
            tools=[simple_calculator],
            is_agentic=False,
            verbose=False,
            model_config=_config(server),
        )
    assert server.requests == []


def test_a_non_agentic_run_returns_the_models_text() -> None:
    with ScriptedOpenAIServer(_InOrder([_text_response("HELLO")])) as server:
        result = KISSAgent("non-agentic").run(
            model_name="gpt-4o-mini",
            prompt_template="Reply with exactly: HELLO",
            is_agentic=False,
            verbose=False,
            model_config=_config(server),
        )
    assert result == "HELLO" and len(server.requests) == 1


def test_a_custom_finish_tool_is_not_overridden() -> None:
    def finish(result: str) -> str:
        """Finish the task with the given result.

        Args:
            result: The final result.

        Returns:
            The result string.
        """
        return f"custom:{result}"

    reply = _tool_calls_response([("finish", '{"result": "hello"}')], 10, 5)
    with ScriptedOpenAIServer(_InOrder([reply])) as server:
        result = KISSAgent("custom finish").run(
            model_name="gpt-4o-mini",
            prompt_template="Call finish with result='hello'.",
            tools=[finish],
            max_steps=5,
            verbose=False,
            model_config=_config(server),
        )
    assert result == "custom:hello"


def test_an_auth_error_ends_an_agentic_run_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 401 is final: no retry, no fallback, one request."""
    monkeypatch.setattr(MODEL_INFO[_NO_FALLBACK_MODEL], "fallback", None)

    def dummy_tool() -> str:
        """A tool. Call this tool."""
        return "ok"

    agent = KISSAgent("auth error")
    with (
        ScriptedOpenAIServer(_InOrder([_INVALID_KEY] * 10)) as server,
        pytest.raises(
            KISSError, match="(?i)non-retryable error from model: .*Incorrect API key provided"
        ),
    ):
        agent.run(
            model_name=_NO_FALLBACK_MODEL,
            prompt_template="Call dummy_tool then finish.",
            tools=[dummy_tool],
            max_steps=10,
            max_budget=1.0,
            verbose=False,
            model_config=_config(server),
        )
    assert len(server.requests) == 1 and agent.step_count <= 1


def test_an_auth_error_propagates_from_a_non_agentic_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MODEL_INFO[_NO_FALLBACK_MODEL], "fallback", None)
    with (
        ScriptedOpenAIServer(_InOrder([_INVALID_KEY] * 10)) as server,
        pytest.raises(openai.AuthenticationError, match="Incorrect API key provided") as raised,
    ):
        KISSAgent("non-agentic auth error").run(
            model_name=_NO_FALLBACK_MODEL,
            prompt_template="Say hello",
            is_agentic=False,
            verbose=False,
            model_config=_config(server),
        )
    assert raised.value.status_code == 401
    assert len(server.requests) == 1


def test_a_model_without_a_price_is_not_run_for_free() -> None:
    reply = _tool_calls_response([("finish", '{"result": "ok"}')], 1000, 1000)
    with (
        ScriptedOpenAIServer(_InOrder([reply])) as server,
        pytest.raises(
            KISSError, match="Cannot calculate budget for unknown model 'unknown-budget-model'"
        ),
    ):
        KISSAgent("unknown price").run(
            model_name="unknown-budget-model",
            prompt_template="Finish.",
            max_steps=3,
            max_budget=1.0,
            verbose=False,
            model_config=_config(server),
        )


class _BusyHooks:
    """Hooks whose store is busy on the first two replies and on the first ``echo("b")``."""

    def __init__(self) -> None:
        self.replies = 0
        self.failed_b = False

    def on_reply(self, reply: LLMReply) -> Verdict:
        self.replies += 1
        if self.replies <= 2:
            raise RuntimeError("the hook's database is locked")
        return ALLOW

    def on_call(self, name: str, args: dict[str, Any]) -> Verdict:
        if args == {"text": "b"} and not self.failed_b:
            self.failed_b = True
            raise RuntimeError("the hook's database is locked")
        return ALLOW


def _told(message: dict[str, Any]) -> str:
    """What *message* of a request tells the model: its role, or what a tool result says."""
    if message["role"] != "tool":
        return str(message["role"])
    busy = "RuntimeError: the hook's database is locked" in message["content"]
    said = "no result" if busy else message["content"].split("\n")[0]
    return f"{message['tool_call_id']}: {said}"


ECHOED: list[str] = []


def echo(text: str) -> str:
    """Echo *text*.

    Args:
        text: The text to echo.
    """
    ECHOED.append(text)
    return f"echo {text}"


def test_a_step_a_hook_failed_is_retried_with_every_tool_call_answered() -> None:
    """A hook that raises once the model's reply is in the conversation ends the step, and
    the loop retries.  The reply's tool calls then had no results: the retry was a request
    with ``call_1`` and ``call_2`` unanswered, which a provider rejects, so one busy hook
    cost the run.  Each call is answered before the retry: one that ran keeps its result
    (the model need not repeat it), the others read why they have none; a reply without
    calls gets nothing invented.  The trajectory holds such a step like one that completed."""
    ECHOED.clear()
    a_and_b = _tool_calls_response([("echo", '{"text": "a"}'), ("echo", '{"text": "b"}')], 10, 5)
    only_text = _text_response("Let me think.")
    replies = [
        a_and_b,  # the response hook fails: neither call ran
        only_text,  # it fails again: no call to answer
        _tool_calls_response([("echo", '{"text": "c"}')], 10, 5),  # a step that completes
        a_and_b,  # the call hook fails on b: a ran
        _tool_calls_response([("finish", '{"result": "done"}')], 10, 5),
    ]
    hooks = _BusyHooks()
    agent = KISSAgent("busy hooks")
    with ScriptedOpenAIServer(_InOrder(replies)) as server:
        result = agent.run(
            model_name="gpt-4o-mini",
            prompt_template="Echo a and b.",
            tools=[echo],
            max_steps=6,
            max_budget=1.0,
            verbose=False,
            model_config=_config(server),
            llm_response_hook=hooks.on_reply,
            tool_call_hook=hooks.on_call,
        )
    assert result == "done" and ECHOED == ["c", "a"]
    assert [_told(message) for message in _messages(server)] == [
        "user",
        *("assistant", "call_1: no result", "call_2: no result", "user"),
        *("assistant", "user"),
        *("assistant", "call_1: echo c"),
        *("assistant", "call_1: echo a", "call_2: no result", "user"),
    ]
    steps = [m["content"] for m in agent.messages if "[echo]: " in m["content"]]
    assert [step.count("the hook's database is locked") for step in steps] == [2, 0, 1]
    assert steps[2].startswith("[echo]: echo a\n\n[echo]: ")


class _BusyOncePrinter(Printer):
    """A printer whose event store is busy for the first event of type *busy*."""

    def __init__(self, busy: str = "llm_call") -> None:
        self.busy = busy
        self.types: list[str] = []

    def print(self, content: Any, type: str = "text", **kwargs: Any) -> None:  # noqa: A002
        self.types.append(type)
        if type == self.busy and self.types.count(type) == 1:
            raise RuntimeError("the event store is locked")

    def token_callback(self, token: str) -> None:
        pass


def test_a_printer_that_fails_on_the_llm_call_event_does_not_cost_the_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ``llm_call`` event is printed once the model's reply is in its conversation.  A
    printer that raised there ended the step before the agent had the reply's tool calls:
    the loop retried with ``toolu_1`` unanswered, a request the provider rejects.  The
    event records a call already made and billed, so its loss is logged and the step goes
    on: the call runs and is answered.  (A printer makes the agent stream, so the scripted
    Anthropic stand-in plays the model.)"""
    ECHOED.clear()
    script = [
        anthropic_server.tool_use_message("echo", {"text": "a"}, 100, "toolu_1"),
        anthropic_server.tool_use_message("finish", {"result": "done"}, 100, "toolu_2"),
    ]
    printer = _BusyOncePrinter()
    with anthropic_server.serve(script) as (url, requests):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
        monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
        result = KISSAgent("busy printer").run(
            model_name=anthropic_server.MODEL,
            prompt_template="Echo a.",
            tools=[echo],
            max_steps=3,
            max_budget=1.0,
            printer=printer,
        )
    assert result == "done" and ECHOED == ["a"]
    answer = [r for r in requests if r.get("stream")][1]["messages"][2:]
    assert [m["role"] for m in answer] == ["user"], "a retry message followed the reply"
    assert [(b["type"], b["tool_use_id"]) for b in answer[0]["content"]] == [
        ("tool_result", "toolu_1")
    ]
    assert printer.types.count("llm_call") == 2


FINISHED: list[str] = []


def finish(result: str) -> str:
    """Finish the task.

    Args:
        result: The result of the task.
    """
    FINISHED.append(result)
    return result


@pytest.mark.parametrize("max_steps", [1, 3])
@pytest.mark.parametrize("busy", ["tool_result", "result"])
def test_a_printer_that_fails_once_finish_has_run_does_not_cost_the_result(
    monkeypatch: pytest.MonkeyPatch, busy: str, max_steps: int
) -> None:
    """Once ``finish`` has run, its ``tool_result`` event and the run's ``result`` event are
    printed.  A printer that raised on either was taken for a failed model request: the loop
    asked the model again (after the ``result`` event with the ``finish`` call unanswered, a
    request the provider rejects) and ran ``finish`` a second time; a run at its last step
    ended as out of steps.  Both events record a result the run already has, so their loss
    is logged and the run returns it: one request, one ``finish``."""
    FINISHED.clear()
    script = [anthropic_server.tool_use_message("finish", {"result": "done"}, 100, "toolu_1")]
    printer = _BusyOncePrinter(busy=busy)
    with anthropic_server.serve(script) as (url, requests):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
        monkeypatch.setattr(DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "local")
        result = KISSAgent("busy printer").run(
            model_name=anthropic_server.MODEL,
            prompt_template="Finish.",
            tools=[finish],
            max_steps=max_steps,
            max_budget=1.0,
            printer=printer,
        )
    assert result == "done" and FINISHED == ["done"]
    assert len([r for r in requests if r.get("stream")]) == 1, "the model was asked again"
    assert printer.types.count("tool_result") == printer.types.count("result") == 1


class _StoreBusyOnce:
    """A budget hook whose store is busy once: at the first check after a picture is described."""

    def __init__(self, described: list[dict[str, Any]]) -> None:
        self.described = described
        self.failed = False

    def check(self) -> None:
        if self.described and not self.failed:
            self.failed = True
            raise RuntimeError("the budget store is locked")


def test_results_whose_hand_over_failed_reach_the_model_once_as_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model that cannot see has each picture of a tool result described as the results
    are handed to it, and each description asks the budget hook first.  The hook failed
    before the last picture: the results before it were in the conversation, the last was
    not, and the loop retried with a call unanswered, a request the provider rejects.
    The adapter now adds a batch whole or not at all, and the agent hands a batch that
    failed over once more as text: every call is answered exactly once, no tool runs and
    no description is bought a second time, a result without a picture reads as it did,
    and the pictures left out are named with the error."""
    ECHOED.clear()
    calls = [("echo", '{"text": "a"}'), ("snapshot", "{}"), ("snapshot", "{}")]
    replies = [
        _tool_calls_response(calls, 10, 5),
        _tool_calls_response([("finish", '{"result": "done"}')], 10, 5),
    ]
    agent = KISSAgent("busy budget store")
    with ScriptedOpenAIServer(_InOrder(replies)) as server:
        with _vision_endpoint(monkeypatch, [b"".join(_vision_turn("A picture."))]) as endpoint:
            agent.budget_check_hook = _StoreBusyOnce(endpoint.requests).check
            result = agent.run(
                model_name=TEXT_ONLY_MODEL,
                prompt_template="Echo a and take two snapshots.",
                tools=[echo, snapshot],
                max_steps=3,
                max_budget=1.0,
                verbose=False,
                model_config=_config(server),
            )
    assert result == "done" and ECHOED == ["a"]
    assert len(endpoint.requests) == 1, "the pictures were described again for the retry"
    told = _messages(server)
    assert [m.get("tool_call_id", m["role"]) for m in told] == [
        "user",
        *("assistant", "call_1", "call_2", "call_3", "user"),
    ]
    assert told[2]["content"].startswith("echo a")
    assert "Harness:" not in told[2]["content"] and "attachment(s)" not in told[2]["content"]
    for answer in told[3:5]:
        assert answer["content"].startswith("captured [attached image/png, 12 bytes]\n\n[")
        assert "1 attachment(s)" in answer["content"]
        assert "RuntimeError: the budget store is locked" in answer["content"]
        assert "KISS_BINARY_ATTACHMENT" not in answer["content"]
    assert told[5]["content"].startswith("Failed to get response from Model: the budget store")


def write(file_path: str, content: str) -> str:
    """Write *content* to *file_path*.

    Args:
        file_path: The file to write.
        content: Its new content.
    """
    return f"wrote {len(content)} characters to {file_path}"


def pause(seconds: str) -> str:
    """Pause.

    Args:
        seconds: How long, as a number.
    """
    return f"paused {float(seconds)} s"


def test_a_failed_call_is_answered_with_an_excerpt_of_its_arguments() -> None:
    """A call its tool raised on is answered with the call's arguments, and they came back
    whole.  ``write`` with ``path`` for ``file_path`` and 100,000 characters of content was
    answered with all of them (100,399 characters in a ``SorcarAgent`` run): the content was
    in the context twice before the corrected call added it a third time.  The model wrote
    the call, so each argument is shown by its first 120 characters and how many follow.
    The error repeats arguments as well (``float`` quotes the text it could not convert), as
    does the hint for an argument that is none, so the result as a whole is cut to its first
    and last 1,500 characters."""
    long_text = "A" * 100_000
    calls = [
        ("write", json.dumps({"path": "notes.txt", "content": long_text})),
        ("pause", json.dumps({"seconds": long_text})),
    ]
    replies = [
        _tool_calls_response(calls, 10, 5),
        _tool_calls_response([("finish", '{"result": "done"}')], 10, 5),
    ]
    with ScriptedOpenAIServer(_InOrder(replies)) as server:
        result = KISSAgent("failed calls").run(
            model_name="gpt-4o-mini",
            prompt_template="Write the notes.",
            tools=[write, pause],
            max_steps=3,
            max_budget=1.0,
            verbose=False,
            model_config=_config(server),
        )
    assert result == "done"
    wrong_name, not_a_number = (  # each result, with the usage line the agent puts under it
        message["content"] for message in _messages(server) if message["role"] == "tool"
    )
    excerpt = "'" + "A" * 119 + " …[99,882 more chars]"
    assert wrong_name.startswith(
        f"Failed to call write with {{'path': 'notes.txt', 'content': {excerpt}}}: write() got "
        "an unexpected keyword argument 'path'"
    )
    assert "\nExpected signature: write(file_path: 'str', content: 'str') -> 'str'\n" in wrong_name
    assert len(wrong_name) < 700
    whole = (
        f"Failed to call pause with {{'seconds': {excerpt}}}: could not convert string to "
        f"float: {long_text!r}\nExpected signature: pause(seconds: 'str') -> 'str'\n"
    )
    assert not_a_number.startswith(whole[:1500] + "\n... (truncated) ...\n" + whole[-1500:])
    assert len(not_a_number) < 3400
