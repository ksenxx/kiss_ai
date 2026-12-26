# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests targeting uncovered branches. No mocks, patches, or test doubles."""

from __future__ import annotations

from typing import Any
from unittest import TestCase


class TestModelBareListSchema(TestCase):
    def test_bare_list_type_produces_array(self) -> None:
        """list (no type args) should produce {"type": "array"}."""
        import typing

        from kiss.core.models.model import _python_type_to_json_schema

        schema = _python_type_to_json_schema(typing.List)  # noqa: UP006
        assert schema == {"type": "array"}


class TestDeepSeekReasoningNoMatch(TestCase):
    def test_no_think_tags(self) -> None:
        from kiss.core.models.openai_compatible_model import (
            _extract_deepseek_reasoning,
        )

        assert _extract_deepseek_reasoning("Just a plain answer") == "Just a plain answer"


class TestCacheControlOpenRouter(TestCase):
    def test_openrouter_anthropic_adds_cache(self) -> None:
        from kiss.core.models.openai_compatible_model import OpenAICompatibleModel

        m = OpenAICompatibleModel(
            model_name="openrouter/anthropic/claude-3.5-sonnet",
            base_url="https://openrouter.ai/api/v1",
            api_key="test-key",
        )
        kwargs: dict[str, Any] = {}
        m._apply_cache_control_for_openrouter_anthropic(kwargs)
        assert kwargs["extra_body"]["cache_control"] == {"type": "ephemeral"}

    def test_openrouter_cache_disabled(self) -> None:
        from kiss.core.models.openai_compatible_model import OpenAICompatibleModel

        m = OpenAICompatibleModel(
            model_name="openrouter/anthropic/claude-3.5-sonnet",
            base_url="https://openrouter.ai/api/v1",
            api_key="test-key",
            model_config={"enable_cache": False},
        )
        kwargs: dict[str, Any] = {}
        m._apply_cache_control_for_openrouter_anthropic(kwargs)
        assert "extra_body" not in kwargs


class TestTextBasedToolsParsing(TestCase):
    def test_parse_text_based_tool_calls_invalid_json(self) -> None:
        from kiss.core.models.model import (
            _parse_text_based_tool_calls,
        )

        content = "```json\n{broken json}\n```"
        calls = _parse_text_based_tool_calls(content)
        assert calls == []


class TestModelStr(TestCase):
    def test_model_str_gemini(self) -> None:
        """GeminiModel inherits Model.__str__ (line 172) — no override."""
        from kiss.core.models.gemini_model import GeminiModel

        m = GeminiModel(model_name="gemini-2.0-flash", api_key="test-key")
        s = str(m)
        assert "GeminiModel" in s
        assert "gemini-2.0-flash" in s
        r = repr(m)
        assert r == s


class TestAnthropicStopValNotStrOrList(TestCase):
    def test_stop_val_integer_ignored(self) -> None:
        from kiss.core.models.anthropic_model import AnthropicModel

        m = AnthropicModel(
            model_name="claude-3-haiku-20240307",
            api_key="test-key",
            model_config={"stop": 42},
        )
        m.conversation = [{"role": "user", "content": "hello"}]
        kwargs = m._build_create_kwargs()
        assert "stop_sequences" not in kwargs
        assert "stop" not in kwargs


class TestAnthropicAddFunctionResultsNoToolUse(TestCase):
    def test_no_tool_use_blocks_in_content(self) -> None:
        from kiss.core.models.anthropic_model import AnthropicModel

        m = AnthropicModel(
            model_name="claude-3-haiku-20240307",
            api_key="test-key",
        )
        m.conversation = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
        ]
        m.add_function_results_to_conversation_and_return([("func1", {"result": "ok"})])
        last = m.conversation[-1]
        assert last["role"] == "user"
        assert len(last["content"]) == 1
        assert last["content"][0]["tool_use_id"] == "toolu_func1_0"


class TestGeminiNonStrContent(TestCase):
    def test_non_str_user_content_skipped(self) -> None:
        from kiss.core.models.gemini_model import GeminiModel

        m = GeminiModel(
            model_name="gemini-2.0-flash",
            api_key="test-key",
        )
        m.initialize("hello")
        m.conversation[0]["content"] = 12345
        contents = m._convert_conversation_to_gemini_contents(m._chat_messages())
        assert len(contents) == 0


class TestGeminiBuildConfigThinkingProvided(TestCase):
    def test_custom_thinking_config(self) -> None:
        from google.genai import types

        from kiss.core.models.gemini_model import GeminiModel

        custom_tc = types.ThinkingConfig(include_thoughts=False)
        m = GeminiModel(
            model_name="gemini-2.0-flash",
            api_key="test-key",
            model_config={"thinking_config": custom_tc},
        )
        m.initialize("hello")
        config = m._build_config(m._chat_messages())
        assert config.thinking_config == custom_tc


class TestGeminiPartsFromResponseEmpty(TestCase):
    def test_none_response(self) -> None:
        from kiss.core.models.gemini_model import GeminiModel

        assert GeminiModel._parts_from_response(None) == []


class TestModelsInit:
    def test_models_import_succeeds(self) -> None:
        from kiss.core.models import (
            AnthropicModel,
            Attachment,
            GeminiModel,
            Model,
            OpenAICompatibleModel,
        )

        assert AnthropicModel is not None
        assert OpenAICompatibleModel is not None
        assert GeminiModel is not None
        assert Model is not None
        assert Attachment is not None


class TestModelInfoFactory:
    def test_model_openrouter(self) -> None:
        from kiss.core.models.model_info import model

        m = model("openrouter/foo-bar")
        assert m.model_name == "openrouter/foo-bar"

    def test_model_text_embedding_004(self) -> None:
        from kiss.core.models.model_info import model

        m = model("text-embedding-004")
        assert m.model_name == "text-embedding-004"
        # Routed by the ``text-embedding`` prefix like every other name in
        # that family; the exact-name Gemini diversion was dead (audit 01, F5).
        assert type(m).__name__ == "OpenAICompatibleModel"


class TestAnthropicBuildKwargs:
    def test_build_kwargs_small_max_tokens_skips_thinking(self) -> None:
        """No room for the 1024-token minimum thinking budget → no thinking."""
        from kiss.core.models.anthropic_model import AnthropicModel

        m = AnthropicModel("claude-sonnet-4-5", api_key="test")
        m.model_config = {"max_tokens": 999}
        m.conversation = [{"role": "user", "content": "hello"}]
        kwargs = m._build_create_kwargs()
        assert kwargs["max_tokens"] == 999
        assert "thinking" not in kwargs

    def test_build_kwargs_thinking_budget_capped_below_max_tokens(self) -> None:
        """The API requires max_tokens > budget_tokens; budget is capped."""
        from kiss.core.models.anthropic_model import AnthropicModel

        m = AnthropicModel("claude-sonnet-4-5", api_key="test")
        m.model_config = {"max_tokens": 5000}
        m.conversation = [{"role": "user", "content": "hello"}]
        kwargs = m._build_create_kwargs()
        assert kwargs["max_tokens"] == 5000
        assert kwargs["thinking"] == {"type": "enabled", "budget_tokens": 4999}

    def test_build_kwargs_large_max_tokens_default_thinking_budget(self) -> None:
        from kiss.core.models.anthropic_model import AnthropicModel

        m = AnthropicModel("claude-sonnet-4-5", api_key="test")
        m.model_config = {"max_tokens": 20000}
        m.conversation = [{"role": "user", "content": "hello"}]
        kwargs = m._build_create_kwargs()
        assert kwargs["thinking"] == {"type": "enabled", "budget_tokens": 10000}

    def test_adaptive_thinking_date_stamped_ids(self) -> None:
        """Date-stamped official ids are release dates, not minor versions."""
        from kiss.core.models.anthropic_model import _claude_profile, _uses_adaptive_thinking

        assert not _uses_adaptive_thinking(_claude_profile("claude-opus-4-20250514"))
        assert not _uses_adaptive_thinking(_claude_profile("claude-opus-4-1-20250805"))
        assert not _uses_adaptive_thinking(_claude_profile("claude-opus-4-5"))
        assert _uses_adaptive_thinking(_claude_profile("claude-opus-4-6"))
        assert _uses_adaptive_thinking(_claude_profile("claude-opus-4-7"))

    def test_build_kwargs_custom_thinking_not_overridden(self) -> None:
        from kiss.core.models.anthropic_model import AnthropicModel

        m = AnthropicModel("claude-sonnet-4-5", api_key="test")
        m.model_config = {"thinking": {"type": "disabled"}}
        m.conversation = [{"role": "user", "content": "hello"}]
        kwargs = m._build_create_kwargs()
        assert kwargs["thinking"] == {"type": "disabled"}


class TestAnthropicTokenCounts:
    def test_no_usage(self) -> None:
        from anthropic.types import Message

        from kiss.core.models.anthropic_model import AnthropicModel

        m = AnthropicModel("claude-haiku-4-5", api_key="test")
        response = Message.model_construct(usage=None)
        assert m.extract_input_output_token_counts_from_response(response) == (
            0,
            0,
            0,
            0,
            0,
        )


class TestAnthropicHelpers:
    """``_normalize_content_blocks`` over the SDK's own content-block types."""

    def test_normalize_text_and_thinking_blocks(self) -> None:
        from anthropic.types import TextBlock, ThinkingBlock

        from kiss.core.models.anthropic_model import AnthropicModel

        m = AnthropicModel("claude-haiku-4-5", api_key="test")
        result = m._normalize_content_blocks(
            [
                TextBlock(type="text", text="hello"),
                ThinkingBlock(type="thinking", thinking="hmm", signature="sig"),
                # A replayed block whose signature was never set.
                ThinkingBlock.model_construct(type="thinking", thinking="raw"),
            ]
        )
        assert result == [
            {"type": "text", "text": "hello"},
            {"type": "thinking", "thinking": "hmm", "signature": "sig"},
            {"type": "thinking", "thinking": "raw"},
        ]

    def test_normalize_model_dump_block(self) -> None:
        from anthropic.types import ServerToolUseBlock

        from kiss.core.models.anthropic_model import AnthropicModel

        m = AnthropicModel("claude-haiku-4-5", api_key="test")
        block = ServerToolUseBlock(
            type="server_tool_use", id="s1", name="web_search", input={"q": "a"}
        )
        result = m._normalize_content_blocks([block])
        assert result == [block.model_dump(exclude_none=True)]
        assert result[0]["type"] == "server_tool_use"

    def test_normalize_unknown_block_fallback(self) -> None:
        from kiss.core.models.anthropic_model import AnthropicModel

        m = AnthropicModel("claude-haiku-4-5", api_key="test")
        result = m._normalize_content_blocks([42])
        assert result == [{"type": "text", "text": "42"}]

    def test_normalize_tool_use_block(self) -> None:
        from anthropic.types import ToolUseBlock

        from kiss.core.models.anthropic_model import AnthropicModel

        m = AnthropicModel("claude-haiku-4-5", api_key="test")
        block = ToolUseBlock(type="tool_use", id="tid", name="fn", input={"x": 1})
        result = m._normalize_content_blocks([block])
        assert result == [
            {"type": "tool_use", "id": "tid", "name": "fn", "input": {"x": 1}}
        ]


class TestAnthropicAddFunctionResults:
    def test_add_results_with_usage_info(self) -> None:
        from kiss.core.models.anthropic_model import AnthropicModel

        m = AnthropicModel("claude-haiku-4-5", api_key="test")
        m.set_usage_info_for_messages("Tokens: 100")
        m.conversation = [{"role": "assistant", "content": "text"}]
        m.add_function_results_to_conversation_and_return([("fn1", {"result": "done"})])
        last = m.conversation[-1]
        assert "Tokens: 100" in last["content"][0]["content"]
