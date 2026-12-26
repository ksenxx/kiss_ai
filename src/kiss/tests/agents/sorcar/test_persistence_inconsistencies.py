# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests reproducing four persistence.py inconsistencies.

Each test class targets one confirmed bug (see ``tmp/findings-1.md``):

* **A1** — ``_write_event_batch``: an event whose ``task_id`` row was
  deleted raised ``sqlite3.IntegrityError`` (FK violation) that aborted
  the ENTIRE batch, silently dropping events of every other task in
  that batch.  The code comment claimed dangling events are skipped but
  no validation happened.
* **A3** — ``_save_task_extra`` blind-overwrote the ``extra`` JSON
  column, destroying the ``is_favorite`` flag that
  ``_set_task_favorite`` merge-updates.
* **A4** — ``_prefix_match_tasks`` lacked the
  sub-agent exclusion filter used by ``_load_history``, so their row
  indexing disagreed with the UI list
  and sub-agent internal task text leaked into autocomplete.

All tests run against a real SQLite database redirected to a temp dir
(same pattern as ``test_event_persistence_no_duplicate.py``).  No
mocks, patches, fakes, or test doubles are used.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.persistence import (
    _add_task,
    _flush_chat_events,
    _load_chat_events_by_task_id,
    _load_history,
    _prefix_match_tasks,
    _queue_chat_event,
    _save_task_extra,
    _set_task_favorite,
)
from kiss.tests.persistence_helpers import redirect_db, restore_db


class _TempDbTestBase:
    """Shared fixture: fresh temp SQLite DB per test, fully restored after."""

    def setup_method(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.saved = redirect_db(Path(self.tmpdir) / ".kiss")
        th._invalidate_chat_context_cache("")

    def teardown_method(self) -> None:
        th._invalidate_chat_context_cache("")
        restore_db(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)


def _queue_in_one_batch(*events: tuple[str, str]) -> None:
    """Queue one event of each ``(task_id, type)`` so the writer takes them as one batch.

    Holding the writer's locks (in its own order) keeps the writer from
    taking a batch until every event is queued.
    """
    with th._event_writer_lock, th._pending_cond:
        for task_id, event_type in events:
            _queue_chat_event({"type": event_type}, task_id)


def _drop_task_row(task_id: str) -> None:
    """Remove a task_history row (and its events) with raw SQL.

    Simulates a row that vanished underneath the event queue (e.g.
    external DB maintenance) so its queued events become dangling.
    """
    db = th._get_db()
    with th._rw_lock.write_lock():
        db.execute("DELETE FROM events WHERE task_id = ?", (task_id,))
        db.execute("DELETE FROM task_history WHERE id = ?", (task_id,))
        db.commit()


def _read_extra(task_id: str) -> dict[str, object]:
    """Load the parsed ``extra`` JSON of a history row via the public reader."""
    for entry in _load_history():
        if entry["id"] == task_id:
            raw = entry["extra"] or "{}"
            parsed: dict[str, object] = json.loads(str(raw))
            return parsed
    raise AssertionError(f"task_id {task_id} not found in history")


class TestA1DanglingEventDoesNotDropBatch(_TempDbTestBase):
    """[A1] A deleted-task event must not abort the whole event batch."""

    def test_live_task_events_survive_dangling_event_in_same_batch(self) -> None:
        tid_live, _ = _add_task("live task")
        tid_doomed, _ = _add_task("doomed task")
        _drop_task_row(tid_doomed)

        _queue_in_one_batch((tid_doomed, "ev_doomed"), (tid_live, "ev_live"))
        _flush_chat_events()

        loaded = _load_chat_events_by_task_id(tid_live)
        assert loaded is not None
        events = loaded["events"]
        assert isinstance(events, list)
        assert [e["type"] for e in events] == ["ev_live"]

        assert _load_chat_events_by_task_id(tid_doomed) is None

    def test_seq_cache_stays_consistent_after_skipped_event(self) -> None:
        tid_live, _ = _add_task("live task 2")
        tid_doomed, _ = _add_task("doomed task 2")
        _drop_task_row(tid_doomed)

        _queue_in_one_batch((tid_doomed, "ev_doomed"), (tid_live, "first"))
        _flush_chat_events()
        _queue_chat_event({"type": "second"}, tid_live)
        _flush_chat_events()

        loaded = _load_chat_events_by_task_id(tid_live)
        assert loaded is not None
        events = loaded["events"]
        assert isinstance(events, list)
        assert [e["type"] for e in events] == ["first", "second"]
        assert tid_doomed not in th._next_seq_cache


class TestA3SaveTaskExtraPreservesFavorite(_TempDbTestBase):
    """[A3] ``_save_task_extra`` must not clobber ``is_favorite``."""

    def test_completion_extra_write_preserves_favorite_star(self) -> None:
        tid, _ = _add_task("fav task")
        assert _set_task_favorite(tid, True) is True

        _save_task_extra({"tokens": 5, "cost": 0.25}, task_id=tid)

        extra = _read_extra(tid)
        assert extra.get("is_favorite") is True
        assert extra.get("tokens") == 5
        assert extra.get("cost") == 0.25

    def test_explicit_is_favorite_in_payload_wins(self) -> None:
        tid, _ = _add_task("unfav task")
        assert _set_task_favorite(tid, True) is True

        import pytest as _pytest
        with _pytest.raises(ValueError, match="_set_task_favorite"):
            _save_task_extra(
                {"tokens": 1, "is_favorite": False}, task_id=tid,
            )

        extra = _read_extra(tid)
        assert extra.get("is_favorite") is True

    def test_extra_without_prior_favorite_written_verbatim(self) -> None:
        tid, _ = _add_task("plain task")
        _save_task_extra({"tokens": 7}, task_id=tid)

        extra = _read_extra(tid)
        for k in (
            "auto_commit_mode", "is_parallel", "is_worktree",
            "is_favorite", "model", "work_dir", "version",
            "cost", "steps", "startTs", "endTs", "max_budget",
        ):
            extra.pop(k, None)
        assert extra == {"tokens": 7}


class TestA4SubagentFilterConsistency(_TempDbTestBase):
    """[A4] history-entry indexing and prefix matching must skip sub-agents."""

    def test_prefix_match_skips_subagent_rows(self) -> None:
        parent_id, _ = _add_task("visible parent task")
        time.sleep(0.01)
        _add_task(
            "subagent internal task",
            extra={"subagent": {"parent_task_id": parent_id}},
        )

        assert _prefix_match_tasks("subagent", limit=1) == []
        assert _prefix_match_tasks("visible", limit=1) == ["visible parent task"]
