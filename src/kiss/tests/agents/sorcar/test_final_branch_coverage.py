# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for remaining uncovered branches in sorcar/ and server/.

Targets:
  persistence.py: lines 125→129, 380→385, 403→404
  helpers.py: lines 133→134, 157→158
  server.py: lines 239→237, 241→237, 466→467, 670→671, 622 (remove pragma)

No mocks, patches, fakes, or test doubles.
"""

from __future__ import annotations

from pathlib import Path

from kiss.agents.sorcar import persistence as th


def test_get_db_when_file_already_exists(kiss_home: Path) -> None:
    """_get_db skips stale WAL cleanup when the DB file already exists (line 125→129)."""
    th._get_db()
    assert th._DB_PATH.exists()
    th._close_thread_db()
    assert th._get_db() is not None


def test_append_event_no_matching_task(kiss_home: Path) -> None:
    """_append_chat_event returns early when the task doesn't exist (line 403→404)."""
    th._append_chat_event(
        {"type": "test"}, task_id="0123456789abcdef0123456789abcdef",
    )
