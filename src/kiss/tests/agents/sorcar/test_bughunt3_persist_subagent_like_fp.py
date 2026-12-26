# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt 3: parent tasks must never be classified as sub-agent rows.

The history readers (``_load_history``, its ``query=`` search,
``_prefix_match_tasks``, ``_load_chat_context`` and
``_get_adjacent_task_by_chat_id``) hide sub-agent runs with the column
predicate ``NOT_SUBAGENT`` = ``(parent_task_id IS NULL OR
parent_task_id = '')``.  The bug this file once guarded against was an
older ``extra NOT LIKE '%"subagent"%'`` substring filter that hid
parent tasks whose ``extra`` merely contained the word.  The column
predicate replaced it, so these tests lock down what can still go
wrong: a legacy row whose ``parent_task_id`` is NULL (written before
the column had its ``''`` default), and a malformed ``subagent``
payload that is not a task id, must both stay visible as parent tasks,
while a real sub-agent row stays hidden.

Runs against a real SQLite database redirected to a temp dir.  No
mocks, patches, fakes, or test doubles.
"""

from __future__ import annotations

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.persistence import (
    _add_task,
    _load_chat_context,
    _load_history,
    _prefix_match_tasks,
)
from kiss.tests.agents.sorcar.conftest import TempDbTestBase


def _set_parent_task_id_null(task_id: str) -> None:
    """Give *task_id* a legacy NULL ``parent_task_id`` with raw SQL."""
    db = th._get_db()
    with th._rw_lock.write_lock():
        db.execute(
            "UPDATE task_history SET parent_task_id = NULL WHERE id = ?",
            (task_id,),
        )
        db.commit()


class TestParentRowsStayVisible(TempDbTestBase):
    """Rows with a NULL or empty ``parent_task_id`` are parent tasks."""

    def test_history_readers_keep_null_parent_row(self) -> None:
        task_text = "review subagent documentation"
        task_id, chat_id = _add_task(task_text)
        _set_parent_task_id_null(task_id)
        th._invalidate_chat_context_cache("")

        ctx = _load_chat_context(chat_id)
        assert [e["task"] for e in ctx] == [task_text]
        assert [h["id"] for h in _load_history()] == [task_id]
        assert [h["id"] for h in _load_history(query="review")] == [task_id]
        assert _prefix_match_tasks("review sub", limit=1) == [task_text]

    def test_malformed_subagent_payload_is_not_a_subagent(self) -> None:
        task_id, _ = _add_task(
            "parent with junk payload", extra={"subagent": "not-a-task-id"},
        )
        row = th._get_db().execute(
            "SELECT parent_task_id FROM task_history WHERE id = ?",
            (task_id,),
        ).fetchone()
        assert row["parent_task_id"] == ""
        assert [h["id"] for h in _load_history()] == [task_id]

    def test_true_subagent_rows_remain_filtered(self) -> None:
        parent_id, chat_id = _add_task("parent task")
        _add_task(
            "child task",
            chat_id=chat_id,
            extra={"subagent": {"parent_task_id": parent_id}},
        )

        hist = _load_history()
        assert [h["id"] for h in hist] == [parent_id]
        assert _load_history(query="child") == []
        assert _prefix_match_tasks("child", limit=1) == []
        ctx = _load_chat_context(chat_id)
        assert [e["task"] for e in ctx] == ["parent task"]

    def test_adjacent_navigation_does_not_skip_null_parent_row(self) -> None:
        t1, chat_id = _add_task("step one")
        t2, _ = _add_task("step two", chat_id=chat_id)
        t3, _ = _add_task("step three", chat_id=chat_id)
        _set_parent_task_id_null(t2)

        nxt = th._get_adjacent_task_by_chat_id(chat_id, t1, "next")
        assert nxt is not None
        assert nxt["task_id"] == t2
        prv = th._get_adjacent_task_by_chat_id(chat_id, t3, "prev")
        assert prv is not None
        assert prv["task_id"] == t2
