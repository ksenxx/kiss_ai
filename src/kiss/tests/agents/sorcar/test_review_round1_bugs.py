"""End-to-end reproducing tests for bugs flagged by the gpt-5.5 review.

Each test reproduces a CRITICAL or HIGH bug from
``tmp/review_persistence.md``, ``tmp/review_vscode.md`` or
``tmp/review_sorcar_other.md``.  After the fix is in place every test
should pass; before the fix, each test failed deterministically.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from typing import cast

import pytest

from kiss.agents.sorcar import persistence
from kiss.tests.persistence_helpers import legacy_db


def _deny_insert_into_new_history(
    action: int, arg1: str | None, *_: str | None,
) -> int:
    """SQLite authorizer: deny every INSERT into ``task_history__new``."""
    if action == sqlite3.SQLITE_INSERT and arg1 == "task_history__new":
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def test_persist_bug1_migration_rolls_back_on_failure(temp_db: Path) -> None:
    """A crash mid-migration must leave the legacy DB structurally intact.

    SQLite's authorizer denies the copy of the rows into the new
    ``task_history__new`` table created inside the migration's
    transaction; the legacy ``task_history`` (INTEGER id, ``extra``
    column, its row) must still be there, without the new tables and
    with no transaction left open.
    """
    with legacy_db(temp_db) as conn:
        conn.execute(
            "INSERT INTO task_history (timestamp, task, result, extra) "
            "VALUES (?, ?, ?, ?)",
            (1.0, "legacy task", "ok", json.dumps({"model": "gpt-5"})),
        )
        conn.set_authorizer(_deny_insert_into_new_history)
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            persistence._migrate_old_schema_if_needed(conn)
        conn.set_authorizer(None)
        assert not conn.in_transaction
        cols = {
            r[1]: (r[2] or "").upper()
            for r in conn.execute("PRAGMA table_info(task_history)").fetchall()
        }
        assert cols["id"] == "INTEGER"
        assert "extra" in cols
        assert conn.execute("SELECT task FROM task_history").fetchall() == [("legacy task",)]
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert not tables & {"task_history__new", "events__new"}


def test_persist_bug2_migration_is_idempotent_after_prior_crash(
    temp_db: Path,
) -> None:
    """Leftover ``task_history__new`` from a prior crash must not block retry.

    Simulates: a previous migration crashed AFTER creating the temp
    tables but BEFORE the rename.  The next ``_get_db()`` boot must
    drop the stale tables and re-attempt cleanly.
    """
    with legacy_db(temp_db) as conn:
        conn.execute(
            "INSERT INTO task_history (timestamp, task, result, extra) "
            "VALUES (?, ?, ?, ?)",
            (1.0, "legacy", "ok", "{}"),
        )
        conn.execute("CREATE TABLE task_history__new (id TEXT PRIMARY KEY)")
        conn.execute("CREATE TABLE events__new (id INTEGER PRIMARY KEY)")

    db = persistence._get_db()
    rows = db.execute(
        "SELECT id, task, result FROM task_history"
    ).fetchall()
    assert len(rows) == 1
    assert persistence.is_task_history_id(rows[0]["id"])
    assert rows[0]["task"] == "legacy"


def test_persist_bug3_migration_handles_missing_events_table(
    temp_db: Path,
) -> None:
    """A legacy DB with no ``events`` table must still migrate cleanly."""
    with legacy_db(temp_db) as conn:
        conn.execute(
            "INSERT INTO task_history (timestamp, task, result, extra) "
            "VALUES (?, ?, ?, ?)",
            (1.0, "task A", "ok", "{}"),
        )
        conn.execute("DROP TABLE events")

    db = persistence._get_db()
    rows = db.execute("SELECT id, task FROM task_history").fetchall()
    assert len(rows) == 1
    assert persistence.is_task_history_id(rows[0]["id"])
    cols = {
        r[1]: (r[2] or "").upper()
        for r in db.execute("PRAGMA table_info(events)").fetchall()
    }
    assert cols.get("task_id", "").upper() == "TEXT"


def test_persist_bug11_add_task_rejects_legacy_int_parent_task_id(
    temp_db: Path,
) -> None:
    """A legacy integer ``parent_task_id`` must NOT be written as ``"123"``.

    The new column is UUID-hex; a numeric string would never match any
    real id, silently breaking parent/child sub-agent row lookups.
    """
    task_id, _ = persistence._add_task(
        "child task", "", extra={"subagent": {"parent_task_id": 123}}
    )
    db = persistence._get_db()
    row = db.execute(
        "SELECT parent_task_id FROM task_history WHERE id = ?",
        (task_id,),
    ).fetchone()
    assert row["parent_task_id"] == ""


def test_persist_bug11_add_task_accepts_valid_uuid_parent_task_id(
    temp_db: Path,
) -> None:
    """A real 32-char hex UUID parent must round-trip."""
    parent = uuid.uuid4().hex
    child_id, _ = persistence._add_task(
        "child", "", extra={"subagent": {"parent_task_id": parent}}
    )
    db = persistence._get_db()
    row = db.execute(
        "SELECT parent_task_id FROM task_history WHERE id = ?",
        (child_id,),
    ).fetchone()
    assert row["parent_task_id"] == parent


def test_persist_bug11_save_task_extra_rejects_bogus_parent(
    temp_db: Path,
) -> None:
    """``_save_task_extra`` must also validate the parent id shape."""
    task_id, _ = persistence._add_task("task", "")
    persistence._save_task_extra(
        {"subagent": {"parent_task_id": "not-a-uuid"}},
        task_id=task_id,
    )
    db = persistence._get_db()
    row = db.execute(
        "SELECT parent_task_id FROM task_history WHERE id = ?",
        (task_id,),
    ).fetchone()
    assert row["parent_task_id"] == ""


def test_persist_bug14_history_dict_exposes_typed_columns(
    temp_db: Path,
) -> None:
    """Consumers must see ``model``/``cost``/``tokens`` as top-level keys."""
    task_id, _ = persistence._add_task(
        "task A", "",
        extra={"model": "gpt-5", "cost": 1.25, "tokens": 4242},
    )
    entries = persistence._load_history()
    matched = [e for e in entries if e["id"] == task_id]
    assert len(matched) == 1
    e = matched[0]
    assert e["model"] == "gpt-5"
    assert e["cost"] == pytest.approx(1.25)
    assert e["tokens"] == 4242
    assert "extra" in e
    extra_parsed = json.loads(cast(str, e["extra"]))
    assert extra_parsed["model"] == "gpt-5"


def test_sorcar_bug1_is_task_history_id_contract() -> None:
    """``is_task_history_id`` is the canonical id-shape predicate."""
    assert persistence.is_task_history_id(uuid.uuid4().hex)
    assert not persistence.is_task_history_id("")
    assert not persistence.is_task_history_id(None)
    assert not persistence.is_task_history_id(123)
    assert not persistence.is_task_history_id("A" + "0" * 31)
    assert not persistence.is_task_history_id(str(uuid.uuid4()))
