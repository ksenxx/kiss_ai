# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: N812, E501
"""End-to-end reproducing tests for Phase-5 ROUND 3 review bugs.

Each test reproduces a CRITICAL or HIGH finding from
``tmp/review_*_r3.md`` against the post-round-3-fix code.  The tests
assert the FIXED behavior; running them on the pre-fix source raises
``AssertionError`` (or, in a few cases, the underlying bug itself).
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from kiss.agents.sorcar import persistence
from kiss.tests.persistence_helpers import legacy_db


def test_save_task_extra_top_level_parent_task_id_garbage_does_not_clear(
    temp_db: Path,
) -> None:
    """A non-UUID top-level ``parent_task_id`` value must not overwrite."""
    from kiss.agents.sorcar import persistence as P

    parent_real = uuid.uuid4().hex
    sub_id, _ = P._add_task(
        "sub", extra={"subagent": {"parent_task_id": parent_real}},
    )
    P._save_task_extra({"parent_task_id": "not-a-uuid"}, task_id=sub_id)
    db = P._get_db()
    row = db.execute(
        "SELECT parent_task_id FROM task_history WHERE id = ?", (sub_id,)
    ).fetchone()
    assert row["parent_task_id"] == parent_real


def test_save_task_extra_rejects_both_parent_and_subagent_keys(
    temp_db: Path,
) -> None:
    from kiss.agents.sorcar import persistence as P

    tid, _ = P._add_task("x")
    parent1 = uuid.uuid4().hex
    parent2 = uuid.uuid4().hex
    with pytest.raises(ValueError, match="parent_task_id.*subagent"):
        P._save_task_extra(
            {
                "parent_task_id": parent1,
                "subagent": {"parent_task_id": parent2},
            },
            task_id=tid,
        )


def test_migration_handles_non_finite_extra_cost(temp_db: Path) -> None:
    """A legacy DB with ``cost=NaN`` (encoded as 'NaN') must migrate cleanly."""
    from kiss.agents.sorcar import persistence as P

    with legacy_db(temp_db) as conn:
        conn.execute(
            "INSERT INTO task_history (id, timestamp, task, extra) "
            "VALUES (1, 1.0, 'old', ?)", ('{"cost": NaN, "tokens": 7}',)
        )

    db = P._get_db()
    rows = db.execute(
        "SELECT id, cost, tokens FROM task_history"
    ).fetchall()
    assert len(rows) == 1
    assert rows[0]["cost"] == 0.0
    assert rows[0]["tokens"] == 7


def test_save_task_extra_does_not_clear_favorite_via_is_favorite_payload(
    temp_db: Path,
) -> None:
    """r3-H1 + r5-persistence-C2: writing ``is_favorite`` via
    ``_save_task_extra`` is forbidden.  Previously silently dropped;
    now raises ``ValueError`` so the bug surfaces at the caller.
    """
    from kiss.agents.sorcar import persistence as P

    tid, _ = P._add_task("x")
    assert P._set_task_favorite(tid, True) is True
    with pytest.raises(ValueError, match="_set_task_favorite"):
        P._save_task_extra(
            {"tokens": 5, "is_favorite": False}, task_id=tid,
        )
    db = P._get_db()
    row = db.execute(
        "SELECT is_favorite FROM task_history WHERE id = ?", (tid,)
    ).fetchone()
    assert row["is_favorite"] == 1


def test_row_to_extra_json_emits_all_typed_columns(
    temp_db: Path,
) -> None:
    from kiss.agents.sorcar import persistence as P

    tid, _ = P._add_task("x")
    entries = P._load_history(limit=1)
    payload = json.loads(str(entries[0]["extra"]))
    for k in (
        "model", "work_dir", "version",
        "tokens", "cost", "steps", "is_parallel",
        "startTs", "endTs", "is_favorite",
    ):
        assert k in payload, f"missing key {k!r}"


def test_shutdown_persist_in_flight_works_with_uuid_str(
    temp_db: Path,
) -> None:
    from kiss.agents.sorcar import persistence as P

    tid, _ = P._add_task("running")
    db = P._get_db()
    db.execute(
        "UPDATE task_history SET result = ? WHERE id = ?",
        ("Agent Failed Abruptly", tid),
    )
    db.commit()
    n = P._shutdown_persist_in_flight_results({tid})
    assert n == 1
    row = db.execute(
        "SELECT result FROM task_history WHERE id = ?", (tid,)
    ).fetchone()
    assert "interrupted" in row["result"].lower()


def _first(statements: list[str], prefix: str, start: int) -> int:
    """Index of the first of *statements* from *start* on that begins with *prefix*."""
    return next(i for i in range(start, len(statements)) if statements[i].lstrip().startswith(prefix))


def test_migration_reprobes_and_drops_inside_its_transaction(temp_db: Path) -> None:
    """The schema re-probe and the leftover-table DROP run inside ``BEGIN IMMEDIATE``.

    Foreign keys are off for the whole transaction and back on after
    it, and the migrated tables pass ``PRAGMA foreign_key_check``.
    The statements are those SQLite actually ran on a real legacy DB.
    """
    with legacy_db(temp_db) as conn:
        conn.execute("INSERT INTO task_history (timestamp, task) VALUES (1.0, 'old')")
        conn.execute(
            "INSERT INTO events (task_id, seq, event_json, timestamp) VALUES (1, 0, '{}', 1.0)"
        )
        ran: list[str] = []
        conn.set_trace_callback(ran.append)
        assert persistence._migrate_old_schema_if_needed(conn) is True
        conn.set_trace_callback(None)
        assert not conn.in_transaction
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("PRAGMA foreign_keys").fetchone() == (1,)

    fk_off = _first(ran, "PRAGMA foreign_keys=OFF", 0)
    begin = _first(ran, "BEGIN IMMEDIATE", fk_off)
    reprobe = _first(ran, "PRAGMA table_info(task_history)", begin)
    drop = _first(ran, "DROP TABLE IF EXISTS task_history__new", begin)
    commit = _first(ran, "COMMIT", max(reprobe, drop))
    _first(ran, "PRAGMA foreign_keys=ON", commit)
