"""End-to-end reproducing tests for round-2 review bugs.

Each test reproduces a CRITICAL or HIGH bug flagged by the round-2
gpt-5.5 review (``tmp/review_persistence_r2.md`` /
``tmp/review_sorcar_other_r2.md``).  Before the fix every test failed
deterministically; after the round-3 fixes all tests pass.
"""

from __future__ import annotations

import json
import logging
import math
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from kiss.agents.sorcar import persistence
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.tests.conftest import source_pinned_env
from kiss.tests.persistence_helpers import close_db, legacy_db
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    IsolatedKissHome,
    StandInModelServer,
    finish_response,
)


def _reject_constant(name: str) -> float:
    """``json.loads`` hook: fail on ``NaN``/``Infinity``, which RFC 8259 forbids."""
    raise ValueError(f"non-RFC-8259 JSON constant {name}")


def test_save_task_extra_empty_subagent_dict_does_not_clear_parent(
    temp_db: Path,
) -> None:
    """A no-op ``{"subagent": {}}`` payload must NOT clear an existing
    parent_task_id."""
    parent_id, _chat = persistence._add_task(
        "parent", "", extra={"model": "x"}
    )
    child_id, _ = persistence._add_task("child", "")
    db = persistence._get_db()
    persistence._save_task_extra(
        {"subagent": {"parent_task_id": parent_id}},
        task_id=child_id,
    )
    row_before = db.execute(
        "SELECT parent_task_id FROM task_history WHERE id = ?",
        (child_id,),
    ).fetchone()
    assert row_before["parent_task_id"] == parent_id

    persistence._save_task_extra(
        {"subagent": {}},
        task_id=child_id,
    )
    row_after = db.execute(
        "SELECT parent_task_id FROM task_history WHERE id = ?",
        (child_id,),
    ).fetchone()
    assert row_after["parent_task_id"] == parent_id, (
        "Empty {'subagent': {}} payload must not clear an existing "
        "parent_task_id."
    )


def test_save_task_extra_garbage_subagent_parent_does_not_clear(
    temp_db: Path,
) -> None:
    """An invalid parent UUID payload must NOT clear an existing
    parent_task_id (silently mapping non-UUID input to '' would lose
    the row's classification)."""
    parent_uuid, _ = persistence._add_task("parent", "", extra={})
    child_id, _ = persistence._add_task(
        "child",
        "",
        extra={"subagent": {"parent_task_id": parent_uuid}},
    )
    db = persistence._get_db()

    persistence._save_task_extra(
        {"subagent": {"parent_task_id": "not-a-uuid"}},
        task_id=child_id,
    )
    row_after = db.execute(
        "SELECT parent_task_id FROM task_history WHERE id = ?",
        (child_id,),
    ).fetchone()
    assert row_after["parent_task_id"] == parent_uuid



class _NastyEq:
    """Object whose `__eq__` raises a RuntimeError."""

    def __eq__(self, other: object) -> bool:
        raise RuntimeError("nope")

    def __hash__(self) -> int:  # pragma: no cover - unused
        return 0


def test_save_task_extra_handles_object_with_raising_eq(
    temp_db: Path,
) -> None:
    """An object whose `__eq__` raises must not abort _save_task_extra
    — the column must fall through to the default."""
    task_id, _ = persistence._add_task("t", "", extra={"model": "x"})
    persistence._save_task_extra(
        {"tokens": _NastyEq(), "model": "ok"},
        task_id=task_id,
    )
    db = persistence._get_db()
    row = db.execute(
        "SELECT model, tokens FROM task_history WHERE id = ?",
        (task_id,),
    ).fetchone()
    assert row["model"] == "ok"
    assert row["tokens"] == 0


def test_safe_int_handles_raising_eq() -> None:
    """`_safe_int` must not propagate a `__eq__`-raising object."""
    assert persistence._safe_int(_NastyEq(), default=42) == 42


def test_safe_float_handles_raising_eq() -> None:
    """`_safe_float` must not propagate a `__eq__`-raising object."""
    assert persistence._safe_float(_NastyEq(), default=1.5) == 1.5



def test_save_task_extra_accepts_top_level_parent_task_id(
    temp_db: Path,
) -> None:
    parent_uuid, _ = persistence._add_task("parent", "", extra={})
    child_id, _ = persistence._add_task("child", "", extra={})

    persistence._save_task_extra(
        {"parent_task_id": parent_uuid},
        task_id=child_id,
    )
    db = persistence._get_db()
    row = db.execute(
        "SELECT parent_task_id FROM task_history WHERE id = ?",
        (child_id,),
    ).fetchone()
    assert row["parent_task_id"] == parent_uuid


def test_save_task_extra_top_level_parent_task_id_validates(
    temp_db: Path,
) -> None:
    """Top-level parent_task_id with garbage shape must be rejected."""
    child_id, _ = persistence._add_task("c", "", extra={})
    persistence._save_task_extra(
        {"parent_task_id": "garbage"},
        task_id=child_id,
    )
    db = persistence._get_db()
    row = db.execute(
        "SELECT parent_task_id FROM task_history WHERE id = ?",
        (child_id,),
    ).fetchone()
    assert row["parent_task_id"] == ""



def test_row_to_extra_json_emits_rfc8259_json_when_cost_is_nan(
    temp_db: Path,
) -> None:
    """A non-finite ``cost`` read back from the row becomes the finite default.

    sqlite3 binds a Python NaN as NULL, so the row is given the text
    ``'NaN'`` and an infinite REAL literal directly in SQL.
    """
    persistence._add_task("t", "", extra={"model": "m"})
    db = persistence._get_db()
    for stored in ("'NaN'", "9e999"):
        db.execute(f"UPDATE task_history SET cost = {stored}")
        db.commit()
        row = db.execute(persistence._HISTORY_SELECT + "LIMIT 1").fetchone()
        assert not math.isfinite(float(row["cost"]))
        extra = persistence._row_to_extra_json(row)
        payload = json.loads(extra, parse_constant=_reject_constant)
        assert payload["cost"] == 0.0



def test_migration_logs_dropped_events_with_orphan_task_id(
    temp_db: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with legacy_db(temp_db) as conn:
        conn.execute(
            "INSERT INTO task_history (timestamp, task) VALUES (1.0, 'a')"
        )
        conn.execute(
            "INSERT INTO events (task_id, seq, event_json, timestamp) "
            "VALUES (9999, 0, '{}', 1.0)"
        )
    with caplog.at_level(logging.WARNING):
        persistence._get_db()
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "event" in text.lower() and (
        "dropped" in text.lower() or "orphan" in text.lower()
    )



def test_migration_rejects_non_uuid_string_parent_in_extra(temp_db: Path) -> None:
    with legacy_db(temp_db) as conn:
        conn.execute(
            "INSERT INTO task_history (timestamp, task, extra) "
            "VALUES (1.0, 'sub', ?)",
            (json.dumps({"subagent": {"parent_task_id": "123"}}),),
        )
    db = persistence._get_db()
    row = db.execute(
        "SELECT parent_task_id FROM task_history LIMIT 1"
    ).fetchone()
    assert row["parent_task_id"] == "", (
        "Non-UUID string parent must NOT be persisted verbatim."
    )



def _bad_callback(task_id: str, chat_id: str) -> None:
    """An ``_on_task_id_allocated`` callback that always raises."""
    raise RuntimeError("simulated stale int handler")


def test_on_task_id_allocated_callback_logs_on_exception(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A raising allocation callback is logged by the run, which still finishes."""
    env = IsolatedKissHome("kiss-round2-callback-")
    try:
        env.write_config(classify_tasks=False)
        server = StandInModelServer(lambda _request: finish_response("done"))
        try:
            with caplog.at_level(logging.WARNING):
                result = ChatSorcarAgent("X").run(
                    prompt_template="say done",
                    model_name=STANDIN_MODEL,
                    model_config=server.model_config,
                    work_dir=str(env.repo),
                    max_steps=5,
                    max_sub_sessions=1,
                    web_tools=False,
                    _on_task_id_allocated=_bad_callback,
                )
        finally:
            server.stop()
    finally:
        env.cleanup()
    assert "success: true" in result
    warnings = [
        r for r in caplog.records
        if r.name == "kiss.agents.sorcar.chat_sorcar_agent"
        and "on_task_id_allocated" in r.getMessage()
    ]
    assert warnings and warnings[0].exc_info is not None



def _open_across_a_close(opened: threading.Event, closed: threading.Event,
                         errors: list[BaseException]) -> None:
    """Open a connection, wait for another thread's ``close_db``, then keep using the DB."""
    try:
        persistence._get_db().execute("SELECT 1 FROM task_history LIMIT 1")
        opened.set()
        if not closed.wait(10):
            raise TimeoutError("close_db never ran")
        for _ in range(50):
            persistence._get_db().execute("SELECT 1 FROM task_history LIMIT 1")
    except BaseException as exc:  # pragma: no cover - failure
        errors.append(exc)
    finally:
        persistence._close_thread_db()


def _close_after_an_open(opened: threading.Event, closed: threading.Event,
                         errors: list[BaseException]) -> None:
    """Wait for another thread's open, then invalidate every connection repeatedly."""
    try:
        if not opened.wait(10):
            raise TimeoutError("the opener never opened")
        close_db()
        closed.set()
        for _ in range(49):
            close_db()
    except BaseException as exc:  # pragma: no cover - failure
        errors.append(exc)
    finally:
        closed.set()


def _open_close_race(db_path: str) -> None:
    """Run one opener and one closer thread against the database at *db_path*."""
    persistence._DB_PATH = Path(db_path)
    persistence._get_db()
    errors: list[BaseException] = []
    opened, closed = threading.Event(), threading.Event()
    threads = [
        threading.Thread(target=_open_across_a_close, args=(opened, closed, errors), daemon=True),
        threading.Thread(target=_close_after_an_open, args=(opened, closed, errors), daemon=True),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not any(t.is_alive() for t in threads), "open/close deadlocked"
    assert opened.is_set() and closed.is_set()
    assert not errors, f"Concurrent open/close raised: {errors}"


_RACE_CHILD = """
import os, sys, traceback
from kiss.tests.agents.sorcar.test_review_round2_bugs import _open_close_race
try:
    _open_close_race(sys.argv[1])
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
os._exit(0)
"""


def test_close_db_concurrent_with_open_is_safe(tmp_path: Path) -> None:
    """A connection opened before a ``close_db`` of another thread is replaced, not reused.

    The race runs in a child process: a deadlocked worker keeps
    ``_init_tables_lock``, which any later ``close_db`` of this process
    would wait on forever; the child is killed at the timeout instead.
    """
    proc = subprocess.run(
        [sys.executable, "-c", _RACE_CHILD, str(tmp_path / "history.db")],
        env=source_pinned_env(KISS_HOME=str(tmp_path)),
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert proc.returncode == 0, proc.stderr
