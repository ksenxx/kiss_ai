# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the derived task metadata writers on hostile databases.

* A BLOB in the TEXT ``task`` column (a hand-edited or third-party
  database, the case ``persistence._safe_str`` defends against) made
  ``upsert_chat_summary`` and ``infer_subagent_seas`` run ``str`` code on
  ``bytes``: the ``TypeError`` rolled back the finished task's
  ``end_ts`` / ``steps`` / ``cost`` in the daemon's finish save and
  aborted ``backfill_task_metadata``.
* A finite but absurd time (``1e300``) in the newest task of a chat made
  ``upsert_chat_summary`` bind an integer SQLite cannot store: the
  ``OverflowError`` rolled back the finish save of every task of that
  chat.
* ``backfill_task_metadata`` scanned a batch's trajectories for secrets
  after the batch's first ``UPDATE`` had opened the write transaction,
  so a live daemon sharing the database could not write during the
  scans of the rest of the batch.
* A ``run_agent`` dispatch stored malformed (a time that is no number,
  ``extras`` that is no mapping, JSON nested too deep to decode) raised
  out of ``infer_subagent_seas`` and ended the backfill before the
  other parents' SEAs and every chat summary.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import Any

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.chat_summary import summarize_chat
from kiss.agents.sorcar.task_metadata import backfill_task_metadata


def _new_db(path: Path) -> sqlite3.Connection:
    """Open a fresh ``history.db`` at *path* with the current schema."""
    conn = sqlite3.connect(path)
    th._init_tables(conn)
    conn.commit()
    return conn


def _insert_task(
    conn: sqlite3.Connection, task_id: str, ts: float, task: object, chat: str, parent: str = "",
) -> None:
    """Insert a ``task_history`` row whose ``task`` column holds *task* as given."""
    conn.execute(
        "INSERT INTO task_history (id, timestamp, task, chat_id, parent_task_id) "
        "VALUES (?, ?, ?, ?, ?)",
        (task_id, ts, task, chat, parent),
    )


def _insert_event(conn: sqlite3.Connection, task_id: str, seq: int, event: dict) -> None:
    """Persist one event of *task_id*."""
    conn.execute(
        "INSERT INTO events (task_id, seq, event_json, timestamp) VALUES (?, ?, ?, ?)",
        (task_id, seq, json.dumps(event), 100.0 + seq),
    )


def _set_task_text(task_id: str, task: object) -> None:
    """Store *task* as given in the ``task`` column of *task_id* of the live database."""
    with closing(sqlite3.connect(th._DB_PATH)) as conn, conn:
        conn.execute("UPDATE task_history SET task = ? WHERE id = ?", (task, task_id))


def test_finish_save_in_a_chat_with_a_blob_task_stores_the_usage_and_summary() -> None:
    first_id, chat_id = th._add_task("placeholder")
    second_id, _ = th._add_task("add a logout button", chat_id=chat_id)
    _set_task_text(first_id, b"fix the login bug in the portal")
    try:
        th._save_task_extra({"endTs": 1_900_000_000_000, "steps": 4, "cost": 0.25}, second_id)

        with closing(sqlite3.connect(th._DB_PATH)) as conn:
            row = conn.execute(
                "SELECT end_ts, steps, cost FROM task_history WHERE id = ?", (second_id,)
            ).fetchone()
            summary = conn.execute(
                "SELECT summary, last_finished FROM chat_summaries WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
    finally:
        # The database outlives this test: a BLOB left in it would be
        # the later tests' problem (their ``getInputHistory`` replies
        # carried it), not the hostile-row case this test is about.
        _set_task_text(first_id, "fix the login bug in the portal")
    assert row == (1_900_000_000_000, 4, 0.25)
    expected = summarize_chat(["fix the login bug in the portal", "add a logout button"])
    assert summary == (expected, 1_900_000_000_000)
    assert expected.startswith("fix the login bug")


def _set_task_times(task_id: str, times: str) -> None:
    """Run ``UPDATE task_history SET <times>`` on *task_id*'s row of the live database."""
    with closing(sqlite3.connect(th._DB_PATH)) as conn, conn:
        conn.execute(f"UPDATE task_history SET {times} WHERE id = ?", (task_id,))


@pytest.mark.parametrize(
    ("other_task_finishes", "absurd_times", "summary_times"),
    [
        (True, "timestamp = 4e9, start_ts = 1.8e12, end_ts = 1e300", (1_800_000_000_000, 0)),
        (True, "timestamp = 4e9, start_ts = 1.8e12, end_ts = -1e300", (1_800_000_000_000, 0)),
        (True, "timestamp = 4e9, start_ts = 1e300", (4_000_000_000_000, 0)),
        (True, "timestamp = 1e300, start_ts = 0", (0, 0)),
        # -1e300 sorts oldest: it is a chat's newest time only when the chat
        # has no other task, and the save is then that task's own finish.
        (False, "timestamp = -1e300, start_ts = 0", (0, 1_900_000_000_000)),
        # Text was unset before the fix too: the other half of the same guard.
        (True, "timestamp = 'soon', start_ts = 'soon'", (0, 0)),
    ],
)
def test_finish_save_in_a_chat_whose_newest_task_has_an_absurd_time(
    other_task_finishes: bool, absurd_times: str, summary_times: tuple[int, int]
) -> None:
    """A finite time no SQLite INTEGER holds counts as unset, as text and infinities do."""
    absurd_id, chat_id = th._add_task("add a logout button")
    finishing_id = absurd_id
    if other_task_finishes:
        finishing_id, _ = th._add_task("fix the login bug in the portal", chat_id=chat_id)
    _set_task_times(absurd_id, absurd_times)
    try:
        th._save_task_extra({"endTs": 1_900_000_000_000}, finishing_id)
        finished_at = th.task_end_ms(finishing_id)
        summary = th._chat_summaries([chat_id])[chat_id]
    finally:
        # As above: the database outlives this test.
        _set_task_times(absurd_id, "timestamp = 1e9, start_ts = 0, end_ts = 0")
    assert finished_at == 1_900_000_000_000
    assert (summary["last_launched"], summary["last_finished"]) == summary_times


def test_backfill_of_blob_task_texts_tags_infers_and_summarises(tmp_path: Path) -> None:
    with closing(_new_db(tmp_path / "history.db")) as conn:
        _insert_task(conn, "p1", 100.0, b"write the paper on routing", "chatA")
        _insert_task(
            conn, "c1", 101.0, b"PREAMBLE: draft section 2 of the paper", "chatA", "p1",
        )
        _insert_task(conn, "c2", 102.0, b"\xff\xfe not utf-8 at all", "chatA", "p1")
        dispatch = {
            "type": "tool_call",
            "name": "run_agent",
            "callId": 1,
            "extras": {"agent": "/x/draft_sea.py", "task": "draft section 2 of the paper"},
        }
        _insert_event(conn, "p1", 0, dispatch)
        conn.commit()

        counts = backfill_task_metadata(conn)

        rows = {r[0]: r[1:] for r in conn.execute("SELECT id, sea, tags FROM task_history")}
        summary = conn.execute(
            "SELECT summary FROM chat_summaries WHERE chat_id = 'chatA'"
        ).fetchone()
    assert counts == {"tags": 3, "sea": 1, "chats": 1}
    assert rows["c1"][0] == "draft_sea" and rows["c2"][0] == ""
    assert "paper" in rows["p1"][1].split(",")
    assert summary == (summarize_chat(["write the paper on routing"]),)


_SET_EVENT = "UPDATE events SET event_json = ? WHERE task_id = 'p1'"


@pytest.mark.parametrize("damage", [
    ("UPDATE task_history SET timestamp = 'oops' WHERE id = 'c1'",),
    ("UPDATE events SET timestamp = 'oops' WHERE task_id = 'p1'",),
    (_SET_EVENT, ('{"type": "tool_call", "name": "run_agent", "extras": "draft it"}',)),
    (_SET_EVENT, ('{"name": "run_agent", "x": ' + "[" * 100_000 + "]" * 100_000 + "}",)),
    # An escaped lone surrogate: JSON reads it, SQLite cannot store it.
    (_SET_EVENT, (json.dumps({"type": "tool_call", "name": "run_agent", "extras": {
        "agent": "/x/bad\ud800.py", "task": "draft section 2"}}),)),
    # No error before the fix either: the rest of what the same lines pass over.
    (_SET_EVENT, ('["run_agent"]',)),
    (_SET_EVENT, ('{"name": "run_agent"',)),
])
def test_backfill_passes_over_a_dispatch_it_cannot_read(
    tmp_path: Path, damage: tuple[Any, ...]
) -> None:
    """A dispatch or child stored malformed names no SEA and ends no other row's backfill."""
    dispatch = {
        "type": "tool_call",
        "name": "run_agent",
        "extras": {"agent": "/x/draft_sea.py", "task": "draft section 2"},
    }
    with closing(_new_db(tmp_path / "history.db")) as conn:
        for n in "12":
            _insert_task(conn, f"p{n}", 100.0, "write the paper on routing", f"chat{n}")
            _insert_task(conn, f"c{n}", 101.0, "draft section 2", f"chat{n}", f"p{n}")
            _insert_event(conn, f"p{n}", 0, dispatch)
        conn.execute(*damage)
        conn.commit()

        counts = backfill_task_metadata(conn)

        seas = dict(conn.execute("SELECT id, sea FROM task_history WHERE parent_task_id != ''"))
    assert seas == {"c1": "", "c2": "draft_sea"}
    assert counts == {"tags": 4, "sea": 1, "chats": 2}


def _probe_other_writer(other: sqlite3.Connection, seen: list[str], statement: str) -> None:
    """Trace callback: at each trajectory scan, record whether *other* could write now."""
    if not (statement.startswith("SELECT event_json FROM events")
            and statement.endswith("ORDER BY seq, id")):
        return
    try:
        other.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError:
        seen.append("locked")
        return
    other.execute("ROLLBACK")
    seen.append("free")


def test_backfill_scans_trajectories_outside_its_write_transaction(tmp_path: Path) -> None:
    """While the backfill reads a task's events, another process can still write."""
    db_path = tmp_path / "history.db"
    with closing(_new_db(db_path)) as conn:
        for i in range(3):
            _insert_task(conn, f"t{i}", 100.0 + i, f"task {i}", f"chat{i}")
            for seq in range(20):
                _insert_event(conn, f"t{i}", seq, {"type": "tool_result", "content": "x" * 200})
        conn.commit()
        seen: list[str] = []
        with closing(sqlite3.connect(db_path, timeout=0, isolation_level=None)) as other:
            conn.set_trace_callback(partial(_probe_other_writer, other, seen))
            counts = backfill_task_metadata(conn)
            conn.set_trace_callback(None)
        tags = [r[0] for r in conn.execute("SELECT tags FROM task_history ORDER BY id")]
    assert counts["tags"] == 3
    assert seen == ["free", "free", "free"]
    assert all(tags)
