# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Stale asynchronous events must never leak into a swapped database.

``task_history`` ids are UUID strings — globally unique in practice
but reuse is still possible across test DBs that explicitly re-insert
the same id, or when a DB file is replaced wholesale.  When
``_DB_PATH`` is reassigned (test fixtures, a daemon restarted against
another home dir), an event enqueued against the OLD database carries
a string ``task_id`` that can in principle resolve to a different task
in the NEW database if the same id is present.  Before the fix, the
background event writer (and the late
``followup_suggestion`` append from the server's fire-and-forget
thread) happily wrote such stale events into whatever database was
active at drain time, attaching them to the wrong task.  This was the
root cause of recurring cross-test event pollution (e.g. a
``followup_suggestion`` row appearing in the middle of an unrelated
test's event stream).

The fix stamps every pending write with the database path it was
produced against (``origin_db_path``) and drops it if the active
database has changed by the time it is persisted.
"""

import shutil
import tempfile
from pathlib import Path

import kiss.agents.sorcar.persistence as th
from kiss.tests.server.conftest import redirect_persistence, restore_persistence


class TestStaleDbEvents:
    def setup_method(self):
        self.tmpdir_a = tempfile.mkdtemp()
        self.tmpdir_b = tempfile.mkdtemp()
        th._flush_chat_events()
        self.saved = redirect_persistence(self.tmpdir_a)

    def teardown_method(self):
        th._flush_chat_events()
        restore_persistence(self.saved)
        shutil.rmtree(self.tmpdir_a)
        shutil.rmtree(self.tmpdir_b)

    def _events_for(self, task_id: str) -> list:
        loaded = th._load_chat_events_by_task_id(task_id)
        if not loaded:
            return []
        events = loaded["events"]
        assert isinstance(events, list)
        return events

    def test_queued_backlog_does_not_leak_into_swapped_db(self):
        """Events enqueued under DB A never land on DB B's same-id task."""
        task_a, _ = th._add_task("task-a", chat_id="chat-a")
        th._flush_chat_events()
        for i in range(5000):
            th._queue_chat_event(
                {"type": "text_delta", "content": f"x{i}"}, task_id=task_a,
            )
        th._DB_PATH = Path(self.tmpdir_b) / "history.db"
        db_b = th._get_db()
        import time as _time
        with th._rw_lock.write_lock():
            db_b.execute(
                "INSERT INTO task_history (id, timestamp, task, chat_id, "
                "result) VALUES (?, ?, ?, ?, ?)",
                (task_a, _time.time(), "task-b", "chat-b", ""),
            )
            db_b.commit()
        task_b = task_a
        th._flush_chat_events()
        leaked = self._events_for(task_b)
        assert leaked == [], (
            f"{len(leaked)} stale event(s) from the previous database "
            f"leaked into the new database's unrelated task: "
            f"{leaked[:3]}..."
        )

    def test_append_persists_to_the_active_database(self):
        """An append lands on its task in the database it was made against."""
        task_id, _ = th._add_task("current-task-3", chat_id="chat-cur3")
        th._append_chat_event({"step": 1}, task_id=task_id)
        events = self._events_for(task_id)
        assert len(events) == 1
        assert events[0]["step"] == 1
