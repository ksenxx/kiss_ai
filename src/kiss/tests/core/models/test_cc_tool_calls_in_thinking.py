# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Regression test: cc/opus must extract tool calls emitted inside thinking blocks.

Reasoning-capable Claude CLI models (notably ``cc/opus`` with extended
thinking enabled) sometimes emit the agent's ``tool_calls`` JSON inside an
extended-thinking ``content_block`` rather than a visible ``text`` block.

Before the fix, ``ClaudeCodeModel._parse_stream_events`` only accumulated
``text_delta`` text into ``content`` while discarding ``thinking_delta``
text after forwarding it to the thinking callback.  As a result,
``_parse_text_based_tool_calls(content)`` returned an empty list and the
agent stalled (the user observed that "function calls appear in the
thoughts ... it does not call any function").

The fix captures thinking-block text into
``ClaudeCodeModel._last_thinking_content`` and falls back to parsing it for
``tool_calls`` when the visible content yields none.
"""

import json
from pathlib import Path
from typing import Any

from kiss.tests.core.models.conftest import run_tool_turn


def _bash_tool_call_json() -> str:
    return json.dumps(
        {"tool_calls": [{"name": "Bash", "arguments": {"command": "ls"}}]}
    )


def _make_events_tool_call_only_in_thinking() -> list[dict[str, Any]]:
    """Build a stream where the tool_calls JSON appears ONLY in thinking_delta.

    This mirrors what ``cc/opus`` produces with the long Sorcar SYSTEM.md
    prompt: the model reasons in an extended-thinking block, decides on a
    tool call, emits the JSON inside that block, and never opens a visible
    ``text`` block.
    """
    tool_json = _bash_tool_call_json()
    return [
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_start",
                "content_block": {"type": "thinking", "thinking": ""},
            },
        },
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_delta",
                "delta": {"type": "thinking_delta", "thinking": "I should "},
            },
        },
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_delta",
                "delta": {"type": "thinking_delta", "thinking": "list the files.\n\n"},
            },
        },
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_delta",
                "delta": {"type": "thinking_delta", "thinking": tool_json},
            },
        },
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_delta",
                "delta": {"type": "signature_delta", "signature": "sig"},
            },
        },
        {"type": "stream_event", "event": {"type": "content_block_stop"}},
        {
            "type": "result",
            "result": "",
            "usage": {"input_tokens": 100, "output_tokens": 50},
        },
    ]


def _make_events_tool_call_in_text_and_thinking() -> list[dict[str, Any]]:
    """Both blocks contain tool_calls; visible text wins (no fallback)."""
    text_tool_json = json.dumps(
        {"tool_calls": [{"name": "Bash", "arguments": {"command": "ls"}}]}
    )
    thinking_tool_json = json.dumps(
        {"tool_calls": [{"name": "Bash", "arguments": {"command": "WRONG"}}]}
    )
    return [
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_start",
                "content_block": {"type": "thinking", "thinking": ""},
            },
        },
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_delta",
                "delta": {"type": "thinking_delta", "thinking": thinking_tool_json},
            },
        },
        {"type": "stream_event", "event": {"type": "content_block_stop"}},
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_start",
                "content_block": {"type": "text", "text": ""},
            },
        },
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": text_tool_json},
            },
        },
        {"type": "stream_event", "event": {"type": "content_block_stop"}},
        {
            "type": "result",
            "result": text_tool_json,
            "usage": {"input_tokens": 10, "output_tokens": 10},
        },
    ]


def _make_events_no_tool_calls_anywhere() -> list[dict[str, Any]]:
    """Neither block contains tool_calls; result must be empty list."""
    return [
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_start",
                "content_block": {"type": "thinking", "thinking": ""},
            },
        },
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_delta",
                "delta": {"type": "thinking_delta", "thinking": "Just thinking."},
            },
        },
        {"type": "stream_event", "event": {"type": "content_block_stop"}},
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_start",
                "content_block": {"type": "text", "text": ""},
            },
        },
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": "Hello, world."},
            },
        },
        {"type": "stream_event", "event": {"type": "content_block_stop"}},
        {
            "type": "result",
            "result": "Hello, world.",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
    ]


class TestCCToolCallsInsideThinking:
    """The agent must receive tool calls even when they are emitted in thinking."""

    def test_tool_call_emitted_only_in_thinking_is_extracted(self, fake_claude: Path) -> None:
        """Regression: tool_calls JSON inside thinking_delta must reach the agent.

        Before the fix this returned an empty ``function_calls`` list and
        the cc/opus agent stalled on the Yosemite trip-planning prompt.
        """
        function_calls, content, _, m = run_tool_turn(
            fake_claude, _make_events_tool_call_only_in_thinking()
        )

        assert content == ""
        assert len(function_calls) == 1
        assert function_calls[0]["name"] == "Bash"
        assert function_calls[0]["arguments"] == {"command": "ls"}
        assert "tool_calls" in m._last_thinking_content
        last = m.conversation[-1]
        assert last["role"] == "assistant"
        assert "tool_calls" in last
        assert len(last["tool_calls"]) == 1
        assert last["tool_calls"][0]["function"]["name"] == "Bash"
        assert json.loads(last["tool_calls"][0]["function"]["arguments"]) == {
            "command": "ls"
        }

    def test_visible_text_wins_when_both_blocks_have_tool_calls(self, fake_claude: Path) -> None:
        """Only the visible text's tool calls run when both blocks carry one.

        The text block carries ``{"command": "ls"}`` and the thinking block
        carries ``{"command": "WRONG"}``, a draft the model revised: the
        thinking is parsed only when the text calls no tool.
        """
        function_calls, _, _, _ = run_tool_turn(
            fake_claude, _make_events_tool_call_in_text_and_thinking()
        )

        assert [fc["arguments"]["command"] for fc in function_calls] == ["ls"]

    def test_no_tool_calls_anywhere_returns_empty(self, fake_claude: Path) -> None:
        """When neither block has tool_calls, function_calls is empty."""
        function_calls, content, _, m = run_tool_turn(
            fake_claude, _make_events_no_tool_calls_anywhere()
        )

        assert function_calls == []
        assert content == "Hello, world."
        assert m.conversation[-1].get("tool_calls") is None
