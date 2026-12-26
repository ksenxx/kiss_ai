# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Core model fixes from the 2026-10-20 audit (slice F-A1A2).

* A1-L5: ``get_embedding`` / ``get_embeddings`` work before ``initialize()``
  (they used to dereference the ``None`` client).
* A1-L4: one text-based tool-calling implementation serves both
  transports; every placement of the tools prompt (merged into a
  leading user message, inserted ahead of a non-user first message) is
  driven end to end against a scripted server.
* A1-U1: ``_CLIProcess.close()`` releases ``_stdin_lock`` through
  ``locked_call``, so a Stop injected on the task thread right after
  the acquire cannot leak the lock.  One Stop is delivered as the first
  real ``close()`` takes the lock; fails on the pre-fix ``with``.
"""

from __future__ import annotations

import json
import sys
import threading
from typing import Any

import pytest

from kiss.core.models.model import _CLIProcess
from kiss.core.models.openai_compatible_model import OpenAICompatibleModel
from kiss.core.models.openai_compatible_model2 import OpenAICompatibleModel2
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer
from kiss.tests.lock_injection import inject, lock_is_free

_MODEL = "audit1020-model-under-test"
# A catalog name on the text-based tools list (DeepSeek R1 has no native tools).
_TEXT_TOOLS_MODEL = "deepseek/deepseek-r1"
_TOOL_TEXT = '{"tool_calls": [{"name": "echo", "arguments": {"text": "hi"}}]}'
_ECHO_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "echo",
            "description": "Echo text.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    }
]


def _echo(text: str) -> str:
    """Echo *text* back.

    Args:
        text: The text to echo.

    Returns:
        The same text.
    """
    return text


def _embedding_responder(request: Request) -> Reply:
    """Answer /embeddings with a one-vector-per-input reply."""
    inputs = request.body["input"]
    count = len(inputs) if isinstance(inputs, list) else 1
    return Reply(
        json_body={
            "object": "list",
            "data": [
                {"object": "embedding", "index": i, "embedding": [float(i)]} for i in range(count)
            ],
            "model": "text-embedding-x",
            "usage": {"prompt_tokens": 2, "total_tokens": 2},
        }
    )


def _text_responder(request: Request, text: str = _TOOL_TEXT) -> Reply:
    """Answer a chat or Responses request with *text* as the assistant's plain text."""
    if request.path.endswith("/chat/completions"):
        body = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": _TEXT_TOOLS_MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
        }
    else:
        body = {
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "model": _TEXT_TOOLS_MODEL,
            "output": [
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 5, "output_tokens": 4, "total_tokens": 9},
        }
    return Reply(json_body=body)


def _text_of(message: dict[str, Any]) -> str:
    """Return the text of a chat (string) or Responses (parts) message."""
    content = message["content"]
    if isinstance(content, str):
        return content
    return "".join(part["text"] for part in content)


# ---------------------------------------------------------------------------
# A1-L5
# ---------------------------------------------------------------------------


class TestEmbeddingBeforeInitialize:
    """Both embedding entry points create the client themselves."""

    @pytest.mark.parametrize("cls", [OpenAICompatibleModel, OpenAICompatibleModel2])
    def test_get_embedding_without_initialize(self, cls: type) -> None:
        """A fresh model embeds one text without a prior initialize()."""
        with ScriptedOpenAIServer(_embedding_responder) as server:
            model = cls(_MODEL, base_url=server.base_url, api_key="k")
            assert model.get_embedding("hello", embedding_model="text-embedding-x") == [0.0]
            assert server.requests[-1].body["input"] == "hello"

    @pytest.mark.parametrize("cls", [OpenAICompatibleModel, OpenAICompatibleModel2])
    def test_get_embeddings_without_initialize(self, cls: type) -> None:
        """A fresh model embeds a batch without a prior initialize()."""
        with ScriptedOpenAIServer(_embedding_responder) as server:
            model = cls(_MODEL, base_url=server.base_url, api_key="k")
            vectors = model.get_embeddings(["a", "b"], embedding_model="text-embedding-x")
            assert vectors == [[0.0], [1.0]]
            assert server.requests[-1].body["input"] == ["a", "b"]


# ---------------------------------------------------------------------------
# A1-L4
# ---------------------------------------------------------------------------


class TestSharedTextBasedTools:
    """The shared fallback places the tools prompt and records the turn per transport."""

    @pytest.mark.parametrize("cls", [OpenAICompatibleModel, OpenAICompatibleModel2])
    def test_prompt_merged_into_leading_user_message(self, cls: type) -> None:
        """A conversation starting with the user carries the prompt in that message."""
        with ScriptedOpenAIServer(_text_responder) as server:
            model = cls(_TEXT_TOOLS_MODEL, base_url=server.base_url, api_key="k")
            model.initialize("please call echo")
            calls, content, _ = model.generate_and_process_with_tools(
                function_map={"echo": _echo}, tools_schema=_ECHO_SCHEMA
            )
            sent = server.requests[-1].body
            messages = sent.get("messages") or sent["input"]
            assert messages[0]["role"] == "user"
            first = _text_of(messages[0])
            assert first.startswith("please call echo") and "## Available Tools" in first
            assert [m["role"] for m in messages if "role" in m].count("user") == 1
        assert content == _TOOL_TEXT
        assert [(c["name"], c["arguments"]) for c in calls] == [("echo", {"text": "hi"})]
        # The stored conversation was not rewritten with the tools prompt.
        assert _text_of(model.conversation[0]) == "please call echo"

    def test_chat_prompt_inserted_as_system_message(self) -> None:
        """v1: a system instruction comes first, so the prompt gets its own system message."""
        with ScriptedOpenAIServer(_text_responder) as server:
            model = OpenAICompatibleModel(
                _TEXT_TOOLS_MODEL,
                base_url=server.base_url,
                api_key="k",
                model_config={"system_instruction": "be brief"},
            )
            model.initialize("please call echo")
            calls, _, _ = model.generate_and_process_with_tools(
                function_map={"echo": _echo}, tools_schema=_ECHO_SCHEMA
            )
            messages = server.requests[-1].body["messages"]
            assert [m["role"] for m in messages] == ["system", "system", "user"]
            assert "echo" in messages[0]["content"]
            assert messages[1]["content"] == "be brief"
            assert messages[2]["content"] == "please call echo"
        assert calls[0]["name"] == "echo"
        last = model.conversation[-1]
        assert last["role"] == "assistant" and last["tool_calls"][0]["function"]["name"] == "echo"

    def test_responses_prompt_inserted_as_user_item(self) -> None:
        """v2: a non-user first item gets the prompt as a leading user item."""
        with ScriptedOpenAIServer(_text_responder) as server:
            model = OpenAICompatibleModel2(_TEXT_TOOLS_MODEL, base_url=server.base_url, api_key="k")
            model.initialize("please call echo")
            model.conversation.insert(
                0, {"role": "assistant", "content": [{"type": "output_text", "text": "earlier"}]}
            )
            calls, _, _ = model.generate_and_process_with_tools(
                function_map={"echo": _echo}, tools_schema=_ECHO_SCHEMA
            )
            items = server.requests[-1].body["input"]
            assert [item["role"] for item in items] == ["user", "assistant", "user"]
            assert items[0]["content"][0]["type"] == "input_text"
            assert "echo" in items[0]["content"][0]["text"]
            assert _text_of(items[2]) == "please call echo"
        assert calls[0]["name"] == "echo"
        recorded = model.conversation[-1]
        assert recorded["type"] == "function_call" and recorded["name"] == "echo"
        assert json.loads(recorded["arguments"]) == {"text": "hi"}
        # The parsed call is pending until its output is appended.
        assert model._pending_function_calls == [{"name": "echo", "call_id": calls[0]["id"]}]

    @pytest.mark.parametrize(
        ("cls", "roles"),
        [(OpenAICompatibleModel, ["assistant"]), (OpenAICompatibleModel2, [])],
    )
    def test_reasoning_only_reply_records_no_calls(self, cls: type, roles: list[str]) -> None:
        """A reply that is nothing but a <think> block yields no calls and no pending call."""

        def think_only(request: Request) -> Reply:
            return _text_responder(request, "<think>nothing to do</think>")

        with ScriptedOpenAIServer(think_only) as server:
            model = cls(_TEXT_TOOLS_MODEL, base_url=server.base_url, api_key="k")
            model.initialize("please call echo")
            before = len(model.conversation)
            calls, content, _ = model.generate_and_process_with_tools(
                function_map={"echo": _echo}, tools_schema=_ECHO_SCHEMA
            )
        assert calls == [] and content == "<think>nothing to do</think>"
        recorded = model.conversation[before:]
        # Chat records an assistant message with the cleaned (empty) text;
        # Responses drops an empty cleaned text.
        assert [m.get("role") for m in recorded] == roles
        assert not any(m.get("type") == "function_call" for m in recorded)
        assert not getattr(model, "_pending_function_calls", [])


# ---------------------------------------------------------------------------
# A1-U1
# ---------------------------------------------------------------------------


def _record_free(lock: object, verdict: list[bool]) -> None:
    """Append whether *lock* can be taken within ten seconds to *verdict*."""
    verdict.append(lock_is_free(lock, 10.0))


def _free_on_another_thread(lock: object) -> bool:
    """Whether a thread other than this one takes *lock* within ten seconds."""
    verdict: list[bool] = []
    taker = threading.Thread(target=_record_free, args=(lock, verdict), daemon=True)
    taker.start()
    taker.join(15.0)
    return verdict == [True]


def test_a_stop_right_after_the_stdin_lock_acquire_does_not_leak_it() -> None:
    """A Stop landing as the first real ``close()`` takes ``_stdin_lock`` leaves it free.

    The Stop is delivered once, on this thread, as the call that takes
    the lock returns (``locked_call``'s ``acquire``; a plain ``with``'s
    ``__enter__`` on the pre-fix code): the window in which a plain
    ``with`` skips its ``__exit__`` (gh-74174).  A retried ``close()``
    then finishes the teardown and releases every pipe of the child.
    """
    proc = _CLIProcess([sys.executable, "-c", "pass"], "probe", 5.0)
    proc.wait_for_exit()
    lock = proc._stdin_lock
    task_ident = threading.get_ident()
    landed: list[str] = []

    def stop_as_the_acquire_returns(frame: Any, event: str, arg: Any) -> None:
        """Deliver the Stop once, as this thread's acquire of ``_stdin_lock`` returns."""
        if (
            event == "c_return"
            and getattr(arg, "__self__", None) is lock
            and getattr(arg, "__name__", "") in ("acquire", "__enter__")
            and threading.get_ident() == task_ident
        ):
            sys.setprofile(None)
            landed.append(frame.f_code.co_name)
            inject(threading.current_thread())

    prior_profile = sys.getprofile()
    interrupted = False
    sys.setprofile(stop_as_the_acquire_returns)
    try:
        proc.close()
    except KeyboardInterrupt:
        interrupted = True
    finally:
        sys.setprofile(prior_profile)
    child = proc._proc
    assert child.stdin is not None and child.stdout is not None and child.stderr is not None
    try:
        assert landed and interrupted, "the Stop never landed in close()"
        assert _free_on_another_thread(lock), "the Stop leaked _stdin_lock"
        proc.close()
        assert _free_on_another_thread(lock)
        assert [pipe.closed for pipe in (child.stdin, child.stdout, child.stderr)] == [True] * 3
    finally:
        for pipe in (child.stdin, child.stdout, child.stderr):
            pipe.close()


if __name__ == "__main__":
    pytest.main([__file__])
