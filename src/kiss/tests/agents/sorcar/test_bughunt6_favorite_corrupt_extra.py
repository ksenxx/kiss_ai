# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt 6 (new flat-column schema): starring a row must never flip
its sub-agent classification.

The pre-iteration-5 attack surface was a JSON ``extra`` column whose
corrupt contents could trick the favourite-rewrite into adding /
dropping a top-level ``"subagent"`` key.  In the current flat-column
schema sub-agent identification is driven exclusively by the dedicated
``parent_task_id`` column, which ``_set_task_favorite`` never touches.
These tests therefore lock down the *post-refactor* invariant: toggling
``is_favorite`` is purely a flag write that preserves the row's
sub-agent classification and keeps the row's chat reachable from the
recent-chats list.

Runs against a real SQLite database redirected to a temp dir.
No mocks, patches, fakes, or test doubles.
"""

from __future__ import annotations

import sqlite3

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.persistence import (
    _add_task,
    _load_history,
    _set_task_favorite,
)
from kiss.tests.agents.sorcar.conftest import TempDbTestBase


def _row(task_id: str) -> sqlite3.Row:
    db = th._get_db()
    with th._rw_lock.read_lock():
        row: sqlite3.Row = db.execute(
            "SELECT * FROM task_history WHERE id = ?",
            (task_id,),
        ).fetchone()
    return row


class TestFavoriteDoesNotFlipClassification(TempDbTestBase):
    """Starring/unstarring a row must never change its sub-agent classification."""

    def test_star_regular_row_stays_visible(self) -> None:
        task_id, chat_id = _add_task("plain row", extra={"model": "m"})
        assert "plain row" in [e["task"] for e in _load_history()]
        assert not _row(task_id)["parent_task_id"]

        assert _set_task_favorite(task_id, True)

        assert "plain row" in [e["task"] for e in _load_history()]
        assert "plain row" in [
            e["task"] for e in _load_history(query="plain")
        ]
        assert not _row(task_id)["parent_task_id"]
        assert _row(task_id)["is_favorite"]

    def test_unstar_row_stays_visible_and_clears_flag(self) -> None:
        task_id, chat_id = _add_task("plain row")
        assert _set_task_favorite(task_id, True)
        assert _set_task_favorite(task_id, False)
        entries = [e for e in _load_history() if e["task"] == "plain row"]
        assert len(entries) == 1
        assert not _row(task_id)["is_favorite"]

    def test_star_preserves_displayed_metadata(self) -> None:
        task_id, chat_id = _add_task(
            "row with meta",
            extra={"model": "m", "work_dir": "/tmp/x", "cost": 1.5},
        )
        assert _set_task_favorite(task_id, True)
        db = th._get_db()
        with th._rw_lock.read_lock():
            row = db.execute(
                "SELECT model, work_dir, cost, is_favorite "
                "FROM task_history WHERE id = ?",
                (task_id,),
            ).fetchone()
        assert row["model"] == "m"
        assert row["work_dir"] == "/tmp/x"
        assert row["cost"] == 1.5
        assert row["is_favorite"] == 1

    def test_star_valid_subagent_row_stays_hidden(self) -> None:
        parent_id, chat = _add_task("parent task")
        sub_id, _ = _add_task(
            "fanned-out subtask",
            chat_id=chat,
            extra={"subagent": {"parent_task_id": parent_id}},
        )
        assert _set_task_favorite(sub_id, True)
        assert "fanned-out subtask" not in [
            e["task"] for e in _load_history()
        ]
        assert _row(sub_id)["parent_task_id"] == parent_id
