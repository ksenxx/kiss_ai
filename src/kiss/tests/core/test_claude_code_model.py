# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for ClaudeCodeModel — Claude Code CLI backend."""

from pathlib import Path

import pytest

from kiss.core.kiss_error import KISSError
from kiss.core.models.claude_code_model import ClaudeCodeModel, _find_claude_cli


class TestFindClaudeCli:

    def test_find_claude_cli_missing(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("PATH", str(tmp_path))
        with pytest.raises(KISSError, match="not found"):
            _find_claude_cli()


class TestUnsupportedMethods:
    def test_get_embedding_raises(self) -> None:
        m = ClaudeCodeModel("cc/opus")
        with pytest.raises(KISSError, match="does not support embeddings"):
            m.get_embedding("test")
