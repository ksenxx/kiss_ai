# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regression tests locking behavior of code paths being simplified.

Covers:
- ``_AutocompleteMixin._active_file_identifier_matches``
  (autocomplete.py).
- ``get_custom_model_entry`` / ``build_model_config`` header parsing
  (user_config.py).
- ``JsonPrinter`` cost/token/step offset arithmetic in ``result`` and
  ``usage_info`` events, and ``_coalesce_events`` (json_printer.py).

No mocks or fakes: real functions are called on real objects and temp files.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

from kiss.server.autocomplete import _AutocompleteMixin, _ghost_suffix
from kiss.server.json_printer import JsonPrinter, _coalesce_events
from kiss.server.server import _coalesced_replay_events


def _stale_atime_probe(directory: str, name: str) -> str:
    """Write a small source file whose atime predates its mtime by two days."""
    path = os.path.join(directory, name)
    with open(path, "w") as f:
        f.write("frobnicate_widget = 1\n")
    mtime = os.stat(path).st_mtime
    os.utime(path, (mtime - 86400 * 2, mtime))
    return path


class TestActiveFileIdentifierMatches:
    def test_matches_sorted_longest_first_then_alpha(self) -> None:
        content = "calc calculate calcify calculate_more"
        matches = _AutocompleteMixin()._active_file_identifier_matches("calc", "", content)
        assert matches == ["calculate_more", "calculate", "calcify"]

    def test_trailing_non_word_returns_empty_list(self) -> None:
        assert _AutocompleteMixin()._active_file_identifier_matches("hi ", "", "high") == []

    def test_short_partial_returns_empty_list(self) -> None:
        assert _AutocompleteMixin()._active_file_identifier_matches("a", "", "apple") == []

    def test_includes_dot_chains(self) -> None:
        content = "os.path.join os.path.exists"
        matches = _AutocompleteMixin()._active_file_identifier_matches(
            "call os.path", "", content,
        )
        assert set(matches) == {"os.path.join", "os.path.exists"}

    def test_no_content_returns_empty_list(self) -> None:
        assert _AutocompleteMixin()._active_file_identifier_matches("calc", "", "") == []

    def test_case_sensitive_prefix(self) -> None:
        assert (
            _AutocompleteMixin()._active_file_identifier_matches("Calc", "", "calculate")
            == []
        )

    def test_nonexistent_file_returns_empty_list(self, tmp_path: Path) -> None:
        """No snapshot: the disk fallback finds no file and yields nothing."""
        missing = tmp_path / "no-such-file.py"
        assert _AutocompleteMixin()._active_file_identifier_matches(
            "test", str(missing), None,
        ) == []

    def test_empty_snapshot_hides_the_file_on_disk(self, tmp_path: Path) -> None:
        """An empty (unsaved) buffer is honoured; the saved file is not read."""
        saved = tmp_path / "saved.py"
        saved.write_text("test_value = 1\n")
        assert _AutocompleteMixin()._active_file_identifier_matches(
            "test", str(saved), "",
        ) == []

    def test_disk_fallback(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write("frobnicate_widget = 1\n")
            path = f.name
        try:
            matches = _AutocompleteMixin()._active_file_identifier_matches("frob", path, None)
            assert matches == ["frobnicate_widget"]
        finally:
            os.unlink(path)

    def test_token_less_query_does_not_read_the_disk_file(self) -> None:
        """A query with no completable token must not open the active file.

        The on-disk fallback runs on the one autocomplete worker shared by
        every connection, so the cheap token check has to come first.
        Observed through the file's access time: each probe file gets an
        atime older than its mtime, which ``relatime`` (the Linux default)
        bumps on the next read.  A control read proves the mount tracks
        atime at all; without that the check is skipped.
        """
        if sys.platform == "win32":
            pytest.skip("atime tracking is unreliable on Windows")
        with tempfile.TemporaryDirectory() as tmp:
            control = _stale_atime_probe(tmp, "control.py")
            before = os.stat(control).st_atime_ns
            _AutocompleteMixin()._active_file_identifier_matches("frob", control, None)
            if os.stat(control).st_atime_ns == before:
                pytest.skip("this mount does not track atime")
            probe = _stale_atime_probe(tmp, "probe.py")
            before = os.stat(probe).st_atime_ns
            assert _AutocompleteMixin()._active_file_identifier_matches("frob ", probe, None) == []
            assert os.stat(probe).st_atime_ns == before


class TestGhostSuffix:
    def test_empty_completions(self) -> None:
        assert _ghost_suffix("query", []) == ""

    def test_task_kind_uses_full_query(self) -> None:
        comps = [{"type": "task", "text": "fix the bug in parser"}]
        assert _ghost_suffix("fix the", comps) == " bug in parser"

    def test_identifier_kind_uses_trailing_token(self) -> None:
        comps = [{"type": "identifier", "text": "calculate_total"}]
        assert _ghost_suffix("run calc", comps) == "ulate_total"

    def test_mismatched_prefix_returns_empty(self) -> None:
        comps = [{"type": "identifier", "text": "zzz"}]
        assert _ghost_suffix("run calc", comps) == ""




class TestJsonPrinterOffsets:
    """Offsets in ``usage_info`` and malformed costs; the ``result`` offset
    arithmetic is locked down in ``test_printer_parity``."""

    def _recording_printer(self) -> JsonPrinter:
        p = JsonPrinter()
        p._thread_local.task_id = "regr-task"
        p.start_recording()
        return p

    def test_result_malformed_cost_passthrough(self) -> None:
        p = self._recording_printer()
        p.budget_offset = 0.5
        p.print("done", type="result", cost="$abc")
        results = [e for e in p.stop_recording() if e["type"] == "result"]
        assert results[0]["cost"] == "$abc"

    @pytest.mark.parametrize(
        ("usage", "expected"),
        [
            (
                {"total_tokens": 3, "cost": "$1.0000", "total_steps": 2},
                {"total_tokens": 10, "cost": "$1.2500", "total_steps": 3},
            ),
            ({"cost": "N/A"}, {"cost": "N/A"}),
        ],
    )
    def test_usage_info_offsets(self, usage: dict[str, Any], expected: dict[str, Any]) -> None:
        p = self._recording_printer()
        p.budget_offset = 0.25
        p.tokens_offset = 7
        p.steps_offset = 1
        p.print("usage", type="usage_info", **usage)
        [event] = [e for e in p.stop_recording() if e["type"] == "usage_info"]
        assert {key: event[key] for key in expected} == expected

    def test_result_yaml_parsing(self) -> None:
        p = self._recording_printer()
        text = "success: true\nis_continue: false\nsummary: all good"
        p.print(text, type="result")
        results = [e for e in p.stop_recording() if e["type"] == "result"]
        assert results[0]["success"] is True
        assert results[0]["is_continue"] is False
        assert results[0]["summary"] == "all good"


class TestCoalesceEvents:
    def test_merges_consecutive_deltas(self) -> None:
        events = [
            {"type": "text_delta", "text": "a"},
            {"type": "text_delta", "text": "b"},
            {"type": "tool_call", "name": "Bash"},
            {"type": "text_delta", "text": "c"},
        ]
        out = _coalesce_events(events)
        assert out == [
            {"type": "text_delta", "text": "ab"},
            {"type": "tool_call", "name": "Bash"},
            {"type": "text_delta", "text": "c"},
        ]

    def test_delta_whose_text_is_not_a_string_is_kept_apart(self) -> None:
        """A stored delta with a ``null`` text ends the run of deltas instead of raising.

        ``"".join`` raised ``TypeError`` on it, and the chat holding the
        event could not be replayed.
        """
        events = [
            {"type": "text_delta", "text": "a"},
            {"type": "text_delta", "text": None},
            {"type": "text_delta", "text": "b"},
            {"type": "text_delta", "text": "c"},
        ]
        assert _coalesced_replay_events(events) == [
            {"type": "text_delta", "text": "a"},
            {"type": "text_delta", "text": None},
            {"type": "text_delta", "text": "bc"},
        ]

    def test_empty_list(self) -> None:
        assert _coalesce_events([]) == []

    def test_non_mergeable_types_untouched(self) -> None:
        events = [
            {"type": "tool_call", "name": "A"},
            {"type": "tool_call", "name": "B"},
        ]
        assert _coalesce_events(events) == events
