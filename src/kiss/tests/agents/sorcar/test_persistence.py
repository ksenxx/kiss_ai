# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for task history: SQLite storage, events, model/file usage, cleanup."""

import json
import re
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path

import pytest

import kiss.agents.sorcar.persistence as th


def _redirect(tmpdir: str):
    """Redirect DB to a temp dir and reset the singleton connection."""
    old = (th._DB_PATH, th._KISS_DIR)
    kiss_dir = Path(tmpdir) / ".kiss"
    kiss_dir.mkdir(parents=True, exist_ok=True)
    th._KISS_DIR = kiss_dir
    th._DB_PATH = kiss_dir / "history.db"
    return old


def _restore(saved):
    (th._DB_PATH, th._KISS_DIR) = saved


class TestTaskHistory:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.saved = _redirect(self.tmpdir)

    def teardown_method(self):
        th._close_thread_db()
        _restore(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_prefix_match_tasks_empty_query(self):
        th._add_task("anything")
        assert th._prefix_match_tasks("", limit=1) == []

    def test_a_task_is_recorded_with_its_user_and_a_sub_agent_with_its_parents(self):
        """The ``user`` of a row is its command's sender; a sub-agent's is its parent task's."""
        parent_id, chat_id = th._add_task("parent", extra={"user": "ann@example.org"})
        child_id, _ = th._add_task(
            "child", chat_id=chat_id,
            extra={"user": "bob@example.org", "subagent": {"parent_task_id": parent_id}},
        )
        # A sub-agent whose parent ran on another machine has no parent row here.
        far_id, _ = th._add_task(
            "far child",
            extra={"user": "bob@example.org", "subagent": {"parent_task_id": "elsewhere"}},
        )
        nobodys_id, _ = th._add_task("nobody's")
        ids = (parent_id, child_id, far_id, nobodys_id, "no-such-task")
        assert [th._task_user(task_id) for task_id in ids] == [
            "ann@example.org", "ann@example.org", "bob@example.org", "", "",
        ]
        listed = {entry["task"]: entry["user"] for entry in th._load_history()}
        assert listed == {
            "parent": "ann@example.org", "far child": "bob@example.org", "nobody's": "",
        }

    def test_a_database_from_before_users_is_given_the_column(self):
        """The tasks of an older database are nobody's; the next one is recorded with its user."""
        th._add_task("anything")  # creates the database
        th._close_thread_db()
        # The table as it was: its own definition with the column (and the comment above
        # it) cut out.  ``DROP COLUMN`` trips over the commas of that comment.
        legacy = sqlite3.connect(str(th._DB_PATH), isolation_level=None)
        (sql,) = legacy.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'task_history'"
        ).fetchone()
        before_users = re.sub(r",\s*(?:--[^\n]*\n\s*)*user TEXT DEFAULT ''", "", sql)
        assert "user TEXT" not in before_users
        legacy.execute("DROP TABLE task_history")
        legacy.execute(before_users)
        legacy.execute("INSERT INTO task_history (id, timestamp, task) VALUES ('old', 1.0, 'old')")
        legacy.close()
        th._add_task("new", extra={"user": "ann@example.org"})
        listed = {entry["task"]: entry["user"] for entry in th._load_history()}
        assert listed == {"old": "", "new": "ann@example.org"}


class TestChatEvents:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.saved = _redirect(self.tmpdir)

    def teardown_method(self):
        th._close_thread_db()
        _restore(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_set_events_no_task(self):
        task_id, _ = th._add_task("latest", chat_id="1004")
        th._append_chat_event({"a": 1}, task_id=task_id)
        result = th._load_latest_chat_events_by_chat_id("1004")
        assert result is not None
        events = result["events"]
        assert isinstance(events, list)
        assert len(events) == 1
        assert events[0]["a"] == 1
        assert "_timestamp" in events[0]
        assert isinstance(events[0]["_timestamp"], float)

    def test_load_chat_events_includes_extra(self):
        task_id, _ = th._add_task("extra-task", chat_id="1005")
        th._append_chat_event({"b": 2}, task_id=task_id)
        extra = {"model": "gpt-4o", "is_parallel": True, "steps": 7}
        th._save_task_extra(extra, task_id=task_id)
        result = th._load_latest_chat_events_by_chat_id("1005")
        assert result is not None
        loaded = json.loads(str(result["extra"]))
        assert loaded["model"] == "gpt-4o"
        assert loaded["is_parallel"] is True
        assert loaded["steps"] == 7

    def test_set_events_stores_timestamps(self):
        task_id, _ = th._add_task("ts-task", chat_id="ts1")
        before = time.time()
        th._append_chat_event({"x": 1}, task_id=task_id)
        th._append_chat_event({"x": 2}, task_id=task_id)
        after = time.time()
        result = th._load_latest_chat_events_by_chat_id("ts1")
        assert result is not None
        events = result["events"]
        assert isinstance(events, list)
        assert len(events) == 2
        for ev in events:
            assert isinstance(ev, dict)
            assert before <= ev["_timestamp"] <= after

    def test_append_event_stores_timestamp(self):
        task_id, _ = th._add_task("append-ts", chat_id="ts2")
        before = time.time()
        th._append_chat_event({"step": 1}, task_id=task_id)
        after_first = time.time()
        time.sleep(0.01)
        before_second = time.time()
        th._append_chat_event({"step": 2}, task_id=task_id)
        after_second = time.time()
        result = th._load_latest_chat_events_by_chat_id("ts2")
        assert result is not None
        events = result["events"]
        assert isinstance(events, list)
        assert len(events) == 2
        assert before <= events[0]["_timestamp"] <= after_first
        assert before_second <= events[1]["_timestamp"] <= after_second
        assert events[1]["_timestamp"] >= events[0]["_timestamp"]

    def test_adjacent_task_events_have_timestamps(self):
        task_id1, _ = th._add_task("adj-first", chat_id="adj1")
        th._append_chat_event({"ev": "a"}, task_id=task_id1)
        time.sleep(0.01)
        task_id2, _ = th._add_task("adj-second", chat_id="adj1")
        th._append_chat_event({"ev": "b"}, task_id=task_id2)
        prev = th._get_adjacent_task_by_chat_id("adj1", task_id2, "prev")
        assert prev is not None
        prev_events = prev["events"]
        assert isinstance(prev_events, list)
        assert len(prev_events) == 1
        assert isinstance(prev_events[0], dict)
        assert "_timestamp" in prev_events[0]
        assert isinstance(prev_events[0]["_timestamp"], float)

    def test_adjacent_task_by_id_disambiguates_duplicate_texts(self):
        """Two rows in the same chat sharing identical ``task`` text
        must still be navigated unambiguously by row id — earlier row's
        ``prev`` is the unique prior row, later row's ``prev`` is the
        earlier duplicate.  This is the failure mode that the
        task-text-based lookup couldn't handle."""
        first_id, _ = th._add_task("first-and-only", chat_id="dup")
        th._append_chat_event({"ev": "first"}, task_id=first_id)
        time.sleep(0.01)
        dup_a_id, _ = th._add_task("same-text", chat_id="dup")
        th._append_chat_event({"ev": "dup-a"}, task_id=dup_a_id)
        time.sleep(0.01)
        dup_b_id, _ = th._add_task("same-text", chat_id="dup")
        th._append_chat_event({"ev": "dup-b"}, task_id=dup_b_id)
        prev_of_b = th._get_adjacent_task_by_chat_id("dup", dup_b_id, "prev")
        assert prev_of_b is not None
        assert prev_of_b["task_id"] == dup_a_id
        prev_b_events = prev_of_b["events"]
        assert isinstance(prev_b_events, list)
        assert prev_b_events[0]["ev"] == "dup-a"
        prev_of_a = th._get_adjacent_task_by_chat_id("dup", dup_a_id, "prev")
        assert prev_of_a is not None
        assert prev_of_a["task_id"] == first_id
        next_of_a = th._get_adjacent_task_by_chat_id("dup", dup_a_id, "next")
        assert next_of_a is not None
        assert next_of_a["task_id"] == dup_b_id
        assert th._get_adjacent_task_by_chat_id("dup", "999999", "prev") is None
        assert th._get_adjacent_task_by_chat_id("dup", None, "prev") is None

    def test_event_timestamp_in_raw_db(self):
        """Verify the timestamp column exists in the events table at the DB level."""
        task_id, _ = th._add_task("raw-ts", chat_id="raw1")
        th._append_chat_event({"k": "v"}, task_id=task_id)
        db = th._get_db()
        row = db.execute(
            "SELECT timestamp FROM events WHERE task_id = ?", (task_id,)
        ).fetchone()
        assert row is not None
        assert isinstance(row["timestamp"], float)
        assert row["timestamp"] > 0

    def test_save_task_result_no_matching_task(self):
        th._save_task_result(
            result="result", task_id="0123456789abcdef0123456789abcdef",
        )


class TestSaveTaskExtra:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.saved = _redirect(self.tmpdir)

    def teardown_method(self):
        th._close_thread_db()
        _restore(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_save_and_load_extra(self):
        task_id, _ = th._add_task("extra test task", chat_id="1002")
        extra = {
            "model": "claude-opus-4-6",
            "work_dir": "/tmp/test",
            "version": "0.2.79",
            "tokens": 1234,
            "cost": 0.0567,
            "is_parallel": True,
            "steps": 9,
        }
        th._save_task_extra(extra, task_id=task_id)
        entries = th._load_history(limit=1)
        assert len(entries) == 1
        stored = json.loads(str(entries[0]["extra"]))
        assert stored["model"] == "claude-opus-4-6"
        assert stored["work_dir"] == "/tmp/test"
        assert stored["version"] == "0.2.79"
        assert stored["tokens"] == 1234
        assert stored["cost"] == 0.0567
        assert stored["is_parallel"] is True
        assert stored["steps"] == 9

    def test_save_extra_no_matching_task(self):
        th._save_task_extra(
            {"model": "x"}, task_id="0123456789abcdef0123456789abcdef",
        )

    def test_extra_default_empty(self):
        th._add_task("no extra")
        entries = th._load_history(limit=1)
        import json as _json
        loaded = _json.loads(str(entries[0]["extra"]))
        # A row that never recorded a startTs reports its insertion
        # timestamp instead (the history sidebar's own fallback).
        start_ts = loaded.pop("startTs")
        assert start_ts > 0
        assert loaded == {
            "model": "",
            "work_dir": "",
            "version": "",
            "tokens": 0,
            "cost": 0.0,
            "steps": 0,
            "is_parallel": False,
            "endTs": 0,
            "max_budget": 0.0,
            "is_favorite": False,
        }

    def test_extra_in_search_results(self):
        task_id, _ = th._add_task("searchable extra", chat_id="1003")
        th._save_task_extra({"model": "test-model"}, task_id=task_id)
        results = th._load_history(query="searchable")
        assert len(results) == 1
        stored = json.loads(str(results[0]["extra"]))
        assert stored["model"] == "test-model"

class TestFileUsage:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.saved = _redirect(self.tmpdir)

    def teardown_method(self):
        th._close_thread_db()
        _restore(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_eviction(self):
        orig = th._MAX_FILE_USAGE_ENTRIES
        th._MAX_FILE_USAGE_ENTRIES = 3
        try:
            th._record_file_usage("a.py")
            th._record_file_usage("b.py")
            th._record_file_usage("c.py")
            th._record_file_usage("a.py")
            th._record_file_usage("d.py")
            usage = th._load_file_usage()
            assert len(usage) == 3
            assert "b.py" not in usage
        finally:
            th._MAX_FILE_USAGE_ENTRIES = orig


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
