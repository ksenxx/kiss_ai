# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: Claude Code CLI agentic calls report correct costs.

When the streaming parser stops early because tool_calls were detected,
the "result" event (which carries usage: input/output/cache token counts)
must still be captured.  Otherwise ``extract_input_output_token_counts``
returns all zeros and ``calculate_cost`` reports $0 for every agentic
step, causing the budget / dashboard to massively undercount real API
spend (issue #34).
"""

import json
from pathlib import Path

from kiss.core.models.model_info import calculate_cost
from kiss.tests.core.models.conftest import run_tool_turn


class TestAgenticCost:
    def test_early_stop_reports_correct_cost(self, fake_claude: Path) -> None:
        tool_json = json.dumps(
            {"tool_calls": [{"name": "Bash", "arguments": {"command": "ls"}}]}
        )
        events = [
            {"type": "stream_event", "event": {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"input_tokens": 10000, "output_tokens": 500,
                          "cache_read_input_tokens": 0},
            }},
            {"type": "stream_event", "event": {
                "type": "content_block_start",
                "content_block": {"type": "text", "text": ""},
            }},
            {"type": "stream_event", "event": {
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": tool_json},
            }},
            {"type": "stream_event", "event": {
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": "\n\n(no output)\n"},
            }},
            {"type": "stream_event", "event": {"type": "content_block_stop"}},
            {"type": "result", "result": tool_json + "\n\n(no output)",
             "usage": {"input_tokens": 999999, "output_tokens": 999999,
                       "cache_read_input_tokens": 0}},
        ]

        _, _, response, m = run_tool_turn(fake_claude, events)

        assert m._stopped_for_tool_calls is True

        counts = m.extract_input_output_token_counts_from_response(response)
        input_t, output_t, cache_read, cache_write_5m, cache_write_1h = counts

        assert input_t == 10000
        assert output_t == 500

        calculate_cost(
            m.model_name,
            input_t,
            output_t,
            cache_read,
            cache_write_5m,
            cache_write_1h,
        )

    def test_agentic_loop_cost_with_cache(self, fake_claude: Path) -> None:
        first_tool = json.dumps(
            {"tool_calls": [{"name": "Bash", "arguments": {
                "command": "mkdir -p /tmp && echo 'hello'",
            }}]}
        )
        hallucinated = (
            '\n\n```\n(no output)\n```\n\n'
            + json.dumps({"tool_calls": [{"name": "go_to_url", "arguments": {
                "url": "https://x.com"
            }}]})
        )
        events = [
            {"type": "stream_event", "event": {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use"},
                "usage": {"input_tokens": 30000, "output_tokens": 1500,
                          "cache_read_input_tokens": 4000,
                          "cache_creation": {"ephemeral_5m_input_tokens": 3000,
                                             "ephemeral_1h_input_tokens": 2000}},
            }},
            {"type": "stream_event", "event": {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"input_tokens": 20000, "output_tokens": 500,
                          "cache_read_input_tokens": 6000,
                          "cache_creation": {"ephemeral_5m_input_tokens": 2000,
                                             "ephemeral_1h_input_tokens": 0}},
            }},
            {"type": "stream_event", "event": {
                "type": "content_block_start",
                "content_block": {"type": "text", "text": ""},
            }},
            {"type": "stream_event", "event": {
                "type": "content_block_delta",
                "delta": {"type": "text_delta",
                          "text": "I'll help.\n\n" + first_tool},
            }},
            {"type": "stream_event", "event": {
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": hallucinated},
            }},
            {"type": "stream_event", "event": {"type": "content_block_stop"}},
            {"type": "result", "result": "...",
             "usage": {"input_tokens": 999999, "output_tokens": 999999,
                       "cache_read_input_tokens": 999999,
                       "cache_creation": {"ephemeral_5m_input_tokens": 999999,
                                          "ephemeral_1h_input_tokens": 999999}}},
        ]

        _, _, response, m = run_tool_turn(fake_claude, events)

        assert m._stopped_for_tool_calls is True

        counts = m.extract_input_output_token_counts_from_response(response)
        input_t, output_t, cache_read, cache_write_5m, cache_write_1h = counts

        assert input_t == 50000
        assert output_t == 2000
        assert cache_read == 10000
        assert cache_write_5m == 5000
        assert cache_write_1h == 2000

        calculate_cost(
            m.model_name,
            input_t,
            output_t,
            cache_read,
            cache_write_5m,
            cache_write_1h,
        )
