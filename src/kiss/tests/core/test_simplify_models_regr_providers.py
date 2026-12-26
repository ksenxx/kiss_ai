# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end regression tests for provider model simplifications.

Pins the offline-testable behavior of AnthropicModel, GeminiModel,
CodexModel, and ClaudeCodeModel internals (message conversion, payload
construction, token counting, config handling) before and after
behavior-preserving simplifications.  No mocks/patches — only real
function calls and real object construction; no network calls.
"""

import os

import pytest

from kiss.core.kiss_error import KISSError
from kiss.tests.core.models.test_simplify_models_regr_providers import make_anthropic


class TestAnthropicNormalization:
    """Conversation normalization and payload construction."""

    def test_build_create_kwargs_all_whitespace_raises(self) -> None:
        m = make_anthropic()
        m.conversation = [{"role": "user", "content": "   "}]
        with pytest.raises(KISSError):
            m._build_create_kwargs()


class TestAnthropicTokenCounts:

    def test_get_embedding_raises(self) -> None:
        with pytest.raises(KISSError, match="(?i)embedding"):
            make_anthropic().get_embedding("text")


if __name__ == "__main__":  # pragma: no cover
    pytest.main([os.path.abspath(__file__), "-v", "-p", "no:cov"])
