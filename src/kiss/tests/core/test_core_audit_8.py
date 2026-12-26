# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for server audit round 8: redundancies, inconsistencies, bugs.

Core-only tests (depending only on ``kiss.core``) moved here from
``kiss.tests.server.test_server_audit_8``; the non-core tests remain there.
"""

from __future__ import annotations

import pytest


class TestAPIKeyEnvVarsType:
    """API_KEY_ENV_VARS must be a frozenset of key names, not a dict."""

    def test_api_key_env_vars_is_frozenset(self) -> None:
        """Verify API_KEY_ENV_VARS is a frozenset, not a dict."""
        from kiss.core.user_config import API_KEY_ENV_VARS

        assert isinstance(API_KEY_ENV_VARS, frozenset), (
            f"API_KEY_ENV_VARS should be frozenset, got {type(API_KEY_ENV_VARS).__name__}"
        )

    def test_api_key_env_vars_contains_expected_keys(self) -> None:
        """Verify all expected API key names are present."""
        from kiss.core.user_config import API_KEY_ENV_VARS

        expected = {
            "GEMINI_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENROUTER_API_KEY",
            "AWS_BEARER_TOKEN_BEDROCK",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_REGION",
            "CLAUDE_CODE_OAUTH_TOKEN",
            "CODEX_ACCESS_TOKEN",
        }
        assert API_KEY_ENV_VARS == expected

    def test_get_current_api_keys_works_with_frozenset(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """get_current_api_keys returns every real key: a set one's value, an unset one as ''."""
        from kiss.core.user_config import API_KEY_ENV_VARS, get_current_api_keys

        monkeypatch.setenv("GEMINI_API_KEY", "val_a")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        result = get_current_api_keys()
        assert set(result) == API_KEY_ENV_VARS
        assert result["GEMINI_API_KEY"] == "val_a"
        assert result["OPENAI_API_KEY"] == ""
