# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Appending a chat event for a task that has no row must not raise."""

import shutil
import tempfile
import unittest
import uuid
from pathlib import Path

from kiss.agents.sorcar import persistence
from kiss.tests.persistence_helpers import redirect_db, restore_db


class TestPersistence(unittest.TestCase):
    """Events for unknown tasks are dropped, quietly and without error."""

    def setUp(self):
        """Point persistence at a throwaway database file.

        A real file rather than ``":memory:"``: the module resolves the
        database path (and the sidecars beside it) relative to the
        process's working directory, so an in-memory name littered the
        checkout with journal artifacts.
        """
        tmpdir = Path(tempfile.mkdtemp(prefix="kiss-persistence-bug-"))
        self.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
        self.addCleanup(restore_db, redirect_db(tmpdir))

    def test_append_chat_event_no_task(self):
        """An event naming a task that was never persisted is a no-op."""
        existing, _ = persistence._add_task("an existing task")
        missing = uuid.uuid4().hex  # a well-formed id that no row has
        persistence._append_chat_event(event={"type": "text"}, task_id=missing)
        persistence._append_chat_event(event={}, task_id="999")  # not a task id at all
        self.assertFalse(persistence._task_has_transcript_events(missing))
        self.assertFalse(persistence._task_has_transcript_events(existing))


if __name__ == "__main__":
    unittest.main()
