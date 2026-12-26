# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests targeting uncovered branches in core/models/.

The core/ methods split out of this file live in
``kiss.tests.core.test_coverage_integration``; the agents/sorcar/ ones in
``kiss.tests.agents.sorcar.test_coverage_integration``.
No mocks, patches, fakes, or test doubles.
"""

from __future__ import annotations

import functools
import json
from typing import Any
from unittest import TestCase

import pytest

from kiss.core.models.model import (
    _parse_text_based_tool_calls,
    _python_type_to_json_schema,
)
from kiss.core.models.model_info import MODEL_INFO
from kiss.core.models.openai_compatible_model import (
    OpenAICompatibleModel,
)
from kiss.tests.core.models.openai_sse_harness import (
    Reply,
    Request,
    ScriptedOpenAIServer,
    chat_chunk,
)


class TestModelSchemaConversion(TestCase):
    def test_optional_type_schema(self) -> None:
        schema = _python_type_to_json_schema(int | None)
        assert schema == {"type": "integer"}

    def test_union_type_schema(self) -> None:
        schema = _python_type_to_json_schema(str | int)
        assert "anyOf" in schema


class TestModelCallbackLoop(TestCase):
    def test_invoke_callback_no_callback(self) -> None:
        """Cover the early return when token_callback is None."""
        from kiss.core.models.openai_compatible_model import OpenAICompatibleModel

        m = OpenAICompatibleModel(
            model_name="gpt-4o-mini",
            base_url="https://api.openai.com/v1",
            api_key="test-key",
        )
        m._invoke_token_callback("ignored")


class TestGetModel(TestCase):
    def test_model_info_cache_pricing(self) -> None:
        for name, info in MODEL_INFO.items():
            if name.startswith("claude-") and info.input_price_per_1M > 0:
                assert info.cache_read_price_per_1M is not None
                break


def _noop_callback(token: str) -> None:
    """No-op token callback: its presence makes the model stream."""
    pass


class TestParseTextBasedToolCalls:
    def test_no_tool_calls_key(self) -> None:
        content = '```json\n{"result": "hello"}\n```'
        calls = _parse_text_based_tool_calls(content)
        assert len(calls) == 0

    def test_raw_json_tool_calls_no_code_block(self) -> None:
        """Cover the fallback json.loads(content.strip()) path (line 170).

        The extra 'meta' key with braces prevents the inline regex from matching,
        so the fallback json.loads(content.strip()) is used.
        """
        content = json.dumps(
            {
                "tool_calls": [{"name": "finish"}],
                "meta": {"x": 1},
            }
        )
        calls = _parse_text_based_tool_calls(content)
        assert len(calls) == 1
        assert calls[0]["name"] == "finish"


class TestOpenAICompatibleModelInit:
    def test_str_repr(self) -> None:
        m = OpenAICompatibleModel("gpt-4", base_url="http://localhost:8080", api_key="k")
        s = str(m)
        assert "gpt-4" in s
        assert "http://localhost:8080" in s
        assert repr(m) == s


class TestOpenAICompatibleModelInitialize:
    def test_initialize_with_pdf_attachment(self) -> None:
        from kiss.core.models.model import Attachment

        m = OpenAICompatibleModel("gpt-4", base_url="http://localhost", api_key="k")
        att = Attachment(data=b"%PDF-1.4", mime_type="application/pdf")
        m.initialize("Read this PDF", attachments=[att])
        content = m.conversation[0]["content"]
        assert isinstance(content, list)
        assert content[0]["type"] == "file"

    def test_initialize_with_unsupported_attachment(self) -> None:
        """Cover the attachment loop fallthrough (branch 254->246)."""
        from kiss.core.models.model import Attachment

        m = OpenAICompatibleModel("gpt-4", base_url="http://localhost", api_key="k")
        att = Attachment(data=b"text data", mime_type="text/plain")
        m.initialize("Analyze this", attachments=[att])
        content = m.conversation[0]["content"]
        assert isinstance(content, list)
        assert content[-1]["type"] == "text"


class TestExtractTokenCounts:
    def test_with_usage(self) -> None:
        class FakeUsage:
            prompt_tokens = 100
            completion_tokens = 50
            prompt_tokens_details = None

        class FakeResponse:
            usage = FakeUsage()

        m = OpenAICompatibleModel("gpt-4", base_url="http://localhost", api_key="k")
        counts = m.extract_input_output_token_counts_from_response(FakeResponse())
        assert counts == (100, 50, 0, 0)

    def test_no_usage_attr(self) -> None:
        m = OpenAICompatibleModel("gpt-4", base_url="http://localhost", api_key="k")
        result = m.extract_input_output_token_counts_from_response(object())
        assert result == (0, 0, 0, 0)


def _make_chat_response(content: str = "Hello!", tool_calls: list | None = None) -> dict:
    """Build a minimal OpenAI chat completion response."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "fake-model",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _stream_chunk(choices: list[dict[str, Any]], **extra: Any) -> bytes:
    """Render one Chat Completions stream chunk carrying *choices*."""
    return chat_chunk(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "model": "fake-model",
            "choices": choices,
            **extra,
        }
    )


def _stream(*deltas: dict[str, Any]) -> Reply:
    """A streamed reply: one chunk per delta, then the stop, the usage and ``[DONE]``."""
    chunks = [_stream_chunk([{"index": 0, "delta": d, "finish_reason": None}]) for d in deltas]
    chunks.append(_stream_chunk([{"index": 0, "delta": {}, "finish_reason": "stop"}]))
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    chunks.append(_stream_chunk([], usage=usage))
    chunks.append(b"data: [DONE]\n\n")
    return Reply(sse_chunks=chunks)


def _streamed_text(content: str) -> Reply:
    """A streamed reply that sends *content* one character per chunk."""
    return _stream({"role": "assistant", "content": ""}, *({"content": c} for c in content))


def _replying(reply: Reply, _request: Request) -> Reply:
    """A :class:`ScriptedOpenAIServer` responder, bound with ``partial``: always *reply*."""
    return reply


def _serving(reply: Reply) -> ScriptedOpenAIServer:
    """A local OpenAI-compatible endpoint that answers every request with *reply*."""
    return ScriptedOpenAIServer(functools.partial(_replying, reply))


class TestOpenAICompatibleModelGenerate:
    """Test generate() against a local streaming endpoint."""

    def test_generate_deepseek_strips_think_tags(self) -> None:
        """Cover the _is_deepseek_reasoning_model branch in generate()."""
        with _serving(_streamed_text("<think>reasoning</think>The answer is 42")) as server:
            m = OpenAICompatibleModel(
                "deepseek/deepseek-r1",
                base_url=server.base_url,
                api_key="test",
                token_callback=_noop_callback,
            )
            m.initialize("What is 6*7?")
            content, response = m.generate()
        assert "The answer is 42" in content
        assert "<think>" not in content


class TestOpenAICompatibleModelGenerateWithTools:
    """Test generate_and_process_with_tools() against a local endpoint."""

    def test_non_streaming_no_tools(self) -> None:
        with _serving(Reply(json_body=_make_chat_response("Hello from server!"))) as server:
            m = OpenAICompatibleModel("fake-model", base_url=server.base_url, api_key="test")
            m.initialize("Hi")

            def dummy() -> str:
                """Dummy tool."""
                return "ok"

            fc, content, response = m.generate_and_process_with_tools({"dummy": dummy})
        assert fc == []
        assert "Hello from server!" in content

    def test_non_streaming_with_bad_json_tool_calls(self) -> None:
        """Cover the JSONDecodeError branch in _parse_tool_calls_from_message."""
        bad_call = {
            "id": "call_bad",
            "type": "function",
            "function": {"name": "bad_func", "arguments": "not-json"},
        }
        reply = Reply(json_body=_make_chat_response(content="", tool_calls=[bad_call]))
        with _serving(reply) as server:
            m = OpenAICompatibleModel("fake-model", base_url=server.base_url, api_key="test")
            m.initialize("Call a tool")

            def bad_func() -> str:
                """Bad function."""
                return "ok"

            fc, content, response = m.generate_and_process_with_tools({"bad_func": bad_func})
        assert len(fc) == 1
        assert fc[0]["arguments"] == {}

    def test_deepseek_text_based_tools_with_system_message(self) -> None:
        """Cover the system message branch in _generate_with_text_based_tools."""
        with _serving(_streamed_text("<think>reasoning</think>The answer is 42")) as server:
            m = OpenAICompatibleModel(
                "deepseek/deepseek-r1",
                base_url=server.base_url,
                api_key="test",
                model_config={"system_instruction": "Be helpful"},
                token_callback=_noop_callback,
            )
            m.initialize("Question")

            def finish(result: str) -> str:
                """Finish."""
                return result

            fc, content, response = m.generate_and_process_with_tools({"finish": finish})
        assert isinstance(fc, list)
        # The recorded turn drops the <think> block, as generate() does.
        assert m.conversation[-1]["content"] == "The answer is 42"

    def test_deepseek_text_based_tools_with_tool_calls_in_response(self) -> None:
        """Cover line 549: function_calls populated in _generate_with_text_based_tools."""
        tc_json = json.dumps({"tool_calls": [{"name": "finish", "arguments": {"result": "42"}}]})
        with _serving(_streamed_text(f"<think>reasoning</think>{tc_json}")) as server:
            m = OpenAICompatibleModel(
                "deepseek/deepseek-r1",
                base_url=server.base_url,
                api_key="test",
                token_callback=_noop_callback,
            )
            m.initialize("Call finish tool")

            def finish(result: str) -> str:
                """Finish."""
                return result

            fc, content, response = m.generate_and_process_with_tools({"finish": finish})
        assert len(fc) == 1
        assert fc[0]["name"] == "finish"
        assert "tool_calls" in m.conversation[-1]
        assert "<think>" not in m.conversation[-1]["content"]

    def test_streaming_with_reasoning_content(self) -> None:
        """Cover the reasoning_content branch in streaming."""
        reply = _stream(
            {"role": "assistant", "content": "", "reasoning_content": "thinking..."},
            {"content": "Final"},
        )
        with _serving(reply) as server:
            m = OpenAICompatibleModel(
                "fake-model",
                base_url=server.base_url,
                api_key="test",
                token_callback=_noop_callback,
            )
            m.initialize("Think and answer")

            def dummy() -> str:
                """Dummy."""
                return "ok"

            fc, content, response = m.generate_and_process_with_tools({"dummy": dummy})
        assert "Final" in content


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
