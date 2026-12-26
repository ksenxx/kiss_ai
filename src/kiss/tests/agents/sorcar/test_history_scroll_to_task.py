# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Test that resumeSession with a taskId loads the specific task, not the latest.

When a user clicks a specific task in the history panel, the backend should
load that task's events (not the most recent task in the chat session) so
the frontend can scroll to the clicked task.
"""

from __future__ import annotations

from pathlib import Path

from kiss.agents.sorcar import persistence as th
from kiss.tests.server.conftest import redirect_persistence, restore_persistence


class TestResumeSessionWithTaskId:
    """resumeSession with taskId loads the specific task, not the latest."""

    def test_load_chat_events_by_task_id(self, tmp_path: Path) -> None:
        """_load_chat_events_by_task_id returns the correct task."""
        saved = redirect_persistence(tmp_path)
        try:
            task_id, chat_id = th._add_task("specific task", chat_id="0")
            th._append_chat_event(
                {"type": "text_delta", "text": "hi"}, task_id=task_id,
            )
            # A later task of the same chat: the latest one must not be returned.
            later_id, _ = th._add_task("later task", chat_id=chat_id)
            th._append_chat_event({"type": "text_delta", "text": "bye"}, task_id=later_id)

            result = th._load_chat_events_by_task_id(task_id)
            assert result is not None
            assert result["task"] == "specific task"
            assert result["task_id"] == task_id
            assert result["chat_id"] == chat_id
            evts = result["events"]
            assert isinstance(evts, list)
            assert [e["text"] for e in evts] == ["hi"]

            assert th._load_chat_events_by_task_id("999999") is None
        finally:
            restore_persistence(saved)
