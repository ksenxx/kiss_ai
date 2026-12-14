# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for JsonPrinter.

Tests verify correctness and accuracy of all browser streaming logic.
Uses real objects and real queue subscribers.
"""

import unittest
from types import SimpleNamespace

from kiss.server.json_printer import (
    _DISPLAY_EVENT_TYPES,
    JsonPrinter,
    _coalesce_events,
)


def _start(printer: JsonPrinter) -> None:
    printer.start_recording()


def _drain(printer: JsonPrinter) -> list[dict]:
    return printer.stop_recording()


class TestCoalesceEvents(unittest.TestCase):
    def test_no_merge_missing_text_in_current(self):
        events = [
            {"type": "thinking_delta", "text": "A"},
            {"type": "thinking_delta"},
        ]
        result = _coalesce_events(events)
        assert len(result) == 2


class TestUnknownPrintType(unittest.TestCase):
    def test_unknown_type_records_nothing(self):
        p = JsonPrinter()
        _start(p)
        p.print(SimpleNamespace(unknown_attr="value"), type="no_such_type")
        assert _drain(p) == []

    def test_record_types_keep_their_fields(self):
        # the provider's applied context edits are a record like a compaction:
        # the keyword fields are the event, persisted as given
        p = JsonPrinter()
        p.adopt_thread_binding("task-edits")
        _start(p)
        edits = [{"type": "clear_tool_uses_20250919", "cleared_tool_uses": 10,
                  "cleared_input_tokens": 80770}]
        try:
            p.print("", type="context_edits", step=7, edits=edits, cleared_input_tokens=80770)
            p.print("", type="no_such_record", step=8)
            events = p.peek_recording_for_task("task-edits")
        finally:
            p.adopt_thread_binding("")
        (event,) = [e for e in events if e["type"] in ("context_edits", "no_such_record")]
        assert event["type"] == "context_edits" and event["step"] == 7
        assert event["edits"] == edits and event["cleared_input_tokens"] == 80770


class TestDisplayEventTypes(unittest.TestCase):
    def test_expected_types_present(self):
        expected = {
            "clear", "thinking_start", "thinking_delta", "thinking_end",
            "text_delta", "text_end", "tool_call", "tool_result",
            "system_output", "result", "system_prompt", "prompt",
            "task_done", "task_error", "task_stopped", "task_interrupted",
            "followup_suggestion", "ask_answer", "autocommit_done",
            "warning", "usage_info", "llm_call", "task_settings",
            # Proposal 10 records: a compaction and a
            # finish-gate stage are shown (and persisted) like any event;
            # so are the provider's applied context edits.
            "compaction", "context_edits", "gate_stage",
            # The end of a typed message's wait (the agent read it, or the
            # user deleted it): a replay settles the message's panel by it.
            "steer_settled",
            # The new text of a typed message the user edited while it
            # waited: a replay shows the message's panel with it.
            "steer_edited",
            # The files a task's prompt was sent with: a replay shows them
            # in the task's panel.
            "attachments",
        }
        assert _DISPLAY_EVENT_TYPES == expected


class TestUsageInfoReplayed(unittest.TestCase):
    """``usage_info`` must survive into replayed transcripts.

    The chat header's tokens/cost metrics are populated only by
    ``usage_info`` and ``result`` events.  A transcript replayed while
    the task is still running (or after a stop/error, when no
    ``result`` event exists) would show an empty tokens/cost header if
    recordings filtered ``usage_info`` out.
    """

    def test_usage_info_in_stopped_recording(self):
        p = JsonPrinter()
        p._thread_local.task_id = "t-usage"
        _start(p)
        p.print(
            "Steps: 3/100, Total tokens: 1,234, Budget: $0.5000/$10.00, ",
            type="usage_info",
            total_tokens=1234,
            cost="$0.5000",
            total_steps=3,
        )
        events = _drain(p)
        usage = [e for e in events if e.get("type") == "usage_info"]
        assert len(usage) == 1
        assert usage[0]["total_tokens"] == 1234
        assert usage[0]["cost"] == "$0.5000"
        assert usage[0]["total_steps"] == 3

    def test_usage_info_in_peeked_recording(self):
        p = JsonPrinter()
        p._thread_local.task_id = "t-usage-peek"
        _start(p)
        p.print(
            "Steps: 7/100, Total tokens: 42, Budget: $0.0100/$10.00, ",
            type="usage_info",
            total_tokens=42,
            cost="$0.0100",
            total_steps=7,
        )
        events = p.peek_recording_for_task("t-usage-peek")
        usage = [e for e in events if e.get("type") == "usage_info"]
        assert len(usage) == 1
        assert usage[0]["total_tokens"] == 42
        p.stop_recording()


if __name__ == "__main__":
    unittest.main()
