# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Unit tests for get_fast_model() API-key-based fast model selection."""

from __future__ import annotations

import shutil

import pytest

from kiss.core import config as config_module
from kiss.core.models.codex_model import find_codex_executable
from kiss.core.models.model_info import MODEL_INFO, get_fast_model


def _set_key(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    """Set *key* and rebuild the settings, which read the keys when built."""
    monkeypatch.setenv(key, "test-key")
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG", config_module.Config())


class TestFastModelFor:
    """Verify get_fast_model() selects the correct fast model per available API key."""

    @pytest.fixture(autouse=True)
    def _clear_api_keys(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Unset every provider credential the settings read before each test."""
        for key in (
            "ANTHROPIC_API_KEY",
            "OPENROUTER_API_KEY",
            "GEMINI_API_KEY",
            "OPENAI_API_KEY",
            "AWS_BEARER_TOKEN_BEDROCK",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setattr(config_module, "DEFAULT_CONFIG", config_module.Config())

    @pytest.mark.parametrize(
        ("key", "model"),
        [
            ("OPENROUTER_API_KEY", "openrouter/anthropic/claude-haiku-5.5-medium"),
            ("OPENAI_API_KEY", "gpt-6-luna-medium"),
            ("GEMINI_API_KEY", "gemini-4-hydrogen-medium"),
            ("ANTHROPIC_API_KEY", "claude-haiku-5-5"),
        ],
    )
    def test_one_key_returns_its_providers_fast_model(
        self, monkeypatch: pytest.MonkeyPatch, key: str, model: str
    ) -> None:
        _set_key(monkeypatch, key)
        assert get_fast_model() == model
        assert model in MODEL_INFO

    def test_no_keys_returns_cli_or_no_model_fallback(self) -> None:
        """When no API keys are set, falls back to cc/haiku, codex/gpt-6-luna, or 'No model'."""
        if shutil.which("claude") is not None:
            assert get_fast_model() == "cc/haiku"
        elif find_codex_executable() is not None:
            assert get_fast_model() == "codex/gpt-6-luna"
        else:
            assert get_fast_model() == "No model"

    def test_priority_openai_over_gemini(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """OpenAI key takes priority over Gemini key."""
        _set_key(monkeypatch, "GEMINI_API_KEY")
        _set_key(monkeypatch, "OPENAI_API_KEY")
        assert get_fast_model() == "gpt-6-luna-medium"
