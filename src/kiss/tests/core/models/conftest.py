# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Shared fixtures for model tests.

The Claude Code and Codex adapters look their CLI up on ``PATH`` while
building a command line, and raise ``KISSError`` when it is not
installed.  So that the streaming-, flag- and fallback-parsing tests run
on machines without the CLIs, the autouse fixture below puts stand-in
``claude`` and ``codex`` executables first on ``PATH``; a test that
wants the CLI missing, or answering, sets ``PATH`` itself.
"""

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest

from kiss.core.models.claude_code_model import ClaudeCodeModel
from kiss.core.models.openai_compatible_model import _ADAPTIVE_TOOL_EFFORT_VERDICTS

# The fixture body lives in kiss.tests.cli_locator_stub so test modules
# relocated out of this directory by the packaging invariants can import
# the same autouse fixture per-module.  Importing it here registers it
# for every test in this directory, exactly as before.
from kiss.tests.cli_locator_stub import stub_cli_locators  # noqa: F401

# The local Gemini endpoint every Gemini adapter test here takes by name.
from kiss.tests.core.models.gemini_sse_harness import gemini_endpoint  # noqa: F401
from kiss.tests.core.models.test_cli_subprocess_lifecycle import install_cli

_REPLAYING_CLAUDE = """
import sys
from pathlib import Path
sys.stdin.read()
sys.stdout.write(Path({events!r}).read_text(encoding="utf-8"))
"""


def install_replaying_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Install a ``claude`` stand-in that answers every turn with one file.

    Args:
        tmp_path: The directory the stand-in and its file go in (put on ``PATH``).
        monkeypatch: The fixture used to set ``PATH`` and restore the locator.

    Returns:
        The file of stream-json lines the stand-in prints, written by the test.
    """
    events = tmp_path / "events.jsonl"
    install_cli(tmp_path, monkeypatch, "claude", _REPLAYING_CLAUDE.format(events=str(events)))
    return events


@pytest.fixture
def clean_verdicts() -> Generator[None]:
    """Run with an empty adaptive tools + effort verdict cache, then restore it.

    A loopback port the OS hands out again would otherwise meet the
    verdict an earlier test learned for the same ``(base_url, model)``.
    """
    before = dict(_ADAPTIVE_TOOL_EFFORT_VERDICTS)
    _ADAPTIVE_TOOL_EFFORT_VERDICTS.clear()
    yield
    _ADAPTIVE_TOOL_EFFORT_VERDICTS.clear()
    _ADAPTIVE_TOOL_EFFORT_VERDICTS.update(before)


@pytest.fixture
def fake_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The events file of an installed :func:`install_replaying_claude` stand-in."""
    return install_replaying_claude(tmp_path, monkeypatch)


def _bash(command: str, **kwargs: Any) -> str:
    """Run a shell command."""
    return "ok"


def _go_to_url(url: str) -> str:
    """Open a web page."""
    return "page content"


def run_tool_turn(
    events_file: Path, events: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], str, Any, ClaudeCodeModel]:
    """Run one ``cc/opus`` tool turn whose CLI prints *events*.

    Args:
        events_file: The :func:`fake_claude` file the stand-in prints.
        events: The stream-json events of the turn, in order.

    Returns:
        The function calls, content and response of the turn, and the model.
    """
    events_file.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    m = ClaudeCodeModel("cc/opus")
    m.initialize("test")
    calls, content, response = m.generate_and_process_with_tools(
        {"Bash": _bash, "go_to_url": _go_to_url}
    )
    return calls, content, response, m
