# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Test suite for model implementation coverage.

These tests drive the ``model()`` factory and the adapters it builds
(AnthropicModel, OpenAICompatibleModel) against a real loopback
OpenAI-compatible server; no credentials and no mocks are used.
"""

import pytest

from kiss.core.kiss_error import KISSError
from kiss.core.models.anthropic_model import AnthropicModel
from kiss.core.models.model_info import (
    calculate_cost,
    model,
)
from kiss.core.models.openai_compatible_model import OpenAICompatibleModel
from kiss.core.models.openai_compatible_model2 import OpenAICompatibleModel2
from kiss.tests.core.models.openai_sse_harness import Reply, Request, ScriptedOpenAIServer


class TestAnthropicModel:

    def test_factory_builds_the_anthropic_adapter_from_a_key(self):
        """A Claude name with an explicit key builds AnthropicModel, without a request."""
        m = model("claude-haiku-4-5", model_config={"api_key": "local_test_only"})
        assert isinstance(m, AnthropicModel)


class TestModelInfo:

    def test_native_provider_and_keyless_routing(self):
        """The non-OpenAI-compatible branches route the same way ``model()`` does."""
        from kiss.tests.conftest import get_required_api_key_for_model

        assert get_required_api_key_for_model("claude-fable-5") == "ANTHROPIC_API_KEY"
        assert get_required_api_key_for_model("gemini-3-pro") == "GEMINI_API_KEY"
        # The subscription CLIs authenticate through a local executable,
        # so a test asking for one must not be skipped for a missing key.
        assert get_required_api_key_for_model("cc/opus-4-8") is None
        assert get_required_api_key_for_model("codex/gpt-5.6-sol") is None
        assert get_required_api_key_for_model("no-such-vendor/model") is None


class TestCachePricing:

    def test_calculate_cost_unknown_model_with_cache_tokens(self):
        with pytest.raises(KISSError, match="unknown model"):
            calculate_cost("unknown-model-xyz", 1000, 1000, 500, 500)
        assert calculate_cost("unknown-model-xyz", 0, 0, 0, 0) == 0.0


def _ok_completion(request: Request) -> Reply:
    """Answer a non-streaming chat completion with the text ``OK from loopback``."""
    del request
    return Reply(json_body={
        "id": "chatcmpl-override",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4.1-mini",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "OK from loopback"},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    })


class TestModelConfigBaseUrlOverride:

    def test_base_url_and_api_key_override_calls_endpoint_and_returns_response(self):
        """The overrides route the request, with the override's key, to the override's URL."""
        with ScriptedOpenAIServer(_ok_completion) as server:
            m = model(
                "gpt-4.1-mini",
                model_config={"base_url": server.base_url, "api_key": "sk-loopback-only"},
            )
            # A custom endpoint has no verified /v1/responses support: the chat adapter.
            assert type(m) is OpenAICompatibleModel
            m.initialize("Reply with OK.")
            text, _ = m.generate()
            [request] = server.requests
        assert text == "OK from loopback"
        assert request.path.endswith("/chat/completions")
        assert request.headers["authorization"] == "Bearer sk-loopback-only"

    def test_the_registered_endpoint_keeps_the_responses_adapter(self):
        """Overriding with OpenAI's own endpoint keeps the catalog's v2 choice (no request)."""
        m = model(
            "gpt-4.1-mini",
            model_config={"base_url": "https://api.openai.com/v1", "api_key": "sk-unused"},
        )
        assert isinstance(m, OpenAICompatibleModel2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
