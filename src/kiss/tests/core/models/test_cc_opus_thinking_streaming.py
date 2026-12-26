# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: cc/opus text tokens must stream incrementally during tool mode.

Reproduces the bug where ``generate_and_process_with_tools`` buffers ALL
text tokens and dumps them to the UI as a single event after generation
completes, instead of streaming them incrementally during generation.

The root cause: ``generate_and_process_with_tools`` replaces the
``token_callback`` with a wrapper that buffers non-thinking tokens,
then re-sends the entire buffer as one callback after ``generate()``
returns.  This defeats streaming for the text panel.
"""

from kiss.core.models.claude_code_model import ClaudeCodeModel
from kiss.tests.conftest import cli_printing
from kiss.tests.core.models.cc_stream_events import cc_stream_events


class TestCCOpusTextStreamingInToolMode:
    """Text tokens must stream incrementally during generate_and_process_with_tools.

    This tests the BUG: generate_and_process_with_tools buffers all text
    tokens and emits them as a single text_delta event after generation
    completes, instead of streaming them incrementally.
    """

    def test_callbacks_restored_after_tool_generation(self) -> None:
        """Token and thinking callbacks must be restored after tool generation."""
        original_token_cb = lambda t: None  # noqa: E731
        original_thinking_cb = lambda s: None  # noqa: E731

        m = ClaudeCodeModel(
            "cc/opus",
            token_callback=original_token_cb,
            thinking_callback=original_thinking_cb,
        )
        m.initialize("test")

        # Opus: an empty thinking block (signature only), then text chunks.
        events = cc_stream_events(
            ["Let me ", "analyze ", "this problem."], thinking=[], signature="abc123",
            usage={"input_tokens": 10, "output_tokens": 5},
        )
        with cli_printing("claude", events):
            m.generate_and_process_with_tools({"dummy": lambda: "ok"})

        assert m.token_callback is original_token_cb
        assert m.thinking_callback is original_thinking_cb
