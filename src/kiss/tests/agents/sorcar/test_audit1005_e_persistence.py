# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-05 scope E: persistence races.

``_adopt_legacy_journal_snapshots`` renames a ``sorcar.db.*.consumed-*``
snapshot after ``history.db`` and re-keys its exactly-once marker in
``replayed_journals``.  Until this audit it renamed FIRST and re-keyed
SECOND: a replay (:func:`_replay_failed_events`) that claimed the renamed
file in between found no marker under the new name and inserted the
already-committed rows a second time.  The marker is now copied to the
new name before the rename, so a replayer that can see the file can see
its marker.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterator
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import Any

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import db_files
from kiss.core.locked import _race_delay
from kiss.tests.persistence_helpers import close_db
from kiss.tests.server.conftest import redirect_persistence, restore_persistence
from kiss.tests.server.pause import Pause

_SNAPSHOT_TAIL = f".failed_events.jsonl.consumed-{1:020d}-{os.getpid()}-" + "b" * 32


@pytest.fixture
def kiss_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A scratch ``$KISS_HOME``; the database and the process-owner marker are released after."""
    saved = redirect_persistence(tmp_path)
    monkeypatch.setenv("KISS_HOME", str(th._KISS_DIR))
    try:
        yield th._KISS_DIR
    finally:
        restore_persistence(saved)


def test_nested_redirect_keeps_the_outer_owner_marker(kiss_dir: Path, tmp_path: Path) -> None:
    """A redirect inside a redirected home mints its own marker; the restore keeps the outer one."""
    th._add_task("outer")
    outer_dir, outer_token, _handle = th._owner_state or ("", "", None)
    saved = redirect_persistence(tmp_path / "nested")
    try:
        th._add_task("inner")
        inner_dir, inner_token, _inner_handle = th._owner_state or ("", "", None)
    finally:
        restore_persistence(saved)
    assert inner_token not in ("", outer_token)
    assert not (Path(inner_dir) / f"{inner_token}.lock").exists()
    assert (Path(outer_dir) / f"{outer_token}.lock").exists()
    assert th._process_owner_token() == outer_token


def _committed_legacy_snapshot(kiss_dir: Path) -> str:
    """Create a sorcar.db database with one task and one committed-but-not-unlinked snapshot.

    Returns the task id.  The snapshot's rows are already in
    ``replayed_journals`` (the replayer died between COMMIT and unlink),
    so a correct replay must never insert them.
    """
    th._DB_PATH = kiss_dir / "sorcar.db"
    task_id, _chat = th._add_task("interrupted replay")
    committed = "sorcar.db" + _SNAPSHOT_TAIL
    th._get_db().execute(
        "INSERT INTO replayed_journals (snapshot, timestamp) VALUES (?, 2.0)", (committed,),
    )
    close_db()
    (kiss_dir / committed).write_text(json.dumps({
        "task_id": task_id, "event_json": json.dumps({"type": "result", "text": "twice"}),
        "timestamp": 2.0, "origin_db_path": str(th._DB_PATH),
    }) + "\n")
    return task_id


def _adopter_after_rename(renamed: Path, _frame_locals: dict[str, Any]) -> bool:
    """``Pause`` matcher: the adopter thread, once the snapshot carries its new name."""
    return threading.current_thread().name == "adopter" and renamed.exists()


def _adopt(errors: list[BaseException]) -> None:
    """Open the first connection (it adopts the snapshot); record what it raised."""
    try:
        th._get_db()
    except BaseException as exc:  # surfaced on the test thread
        errors.append(exc)


def test_a_replay_racing_the_adoption_never_duplicates_committed_rows(kiss_dir: Path) -> None:
    """The replayer claims the renamed snapshot the instant it appears, and skips it."""
    task_id = _committed_legacy_snapshot(kiss_dir)
    th._DB_PATH = kiss_dir / "history.db"
    renamed = kiss_dir / ("history.db" + _SNAPSHOT_TAIL)
    errors: list[BaseException] = []
    adopter = threading.Thread(target=_adopt, args=(errors,), name="adopter", daemon=True)
    # Hold the adopter right after its rename, before it drops the old marker.
    with Pause(_race_delay.__code__, partial(_adopter_after_rename, renamed)) as hold:
        adopter.start()
        try:
            assert hold.paused.wait(10), "snapshot was never adopted"
            # The invariant the replayer relies on, sampled while the renamed
            # file is visible: its marker is visible too (the old order
            # published the file first and re-keyed the marker afterwards).
            with closing(db_files.connect(str(th._DB_PATH), timeout=10)) as raw:
                visible = raw.execute(
                    "SELECT 1 FROM replayed_journals WHERE snapshot = ?", (renamed.name,),
                ).fetchone()
            assert visible is not None, "renamed snapshot is visible before its marker"
            th._replay_failed_events()  # runs inside the adopter's window
        finally:
            hold.release()
            adopter.join(timeout=10)
    assert not adopter.is_alive()
    assert not errors, errors

    events = th._get_db().execute(
        "SELECT event_json FROM events WHERE task_id = ?", (task_id,),
    ).fetchall()
    assert events == []
    assert not list(kiss_dir.glob("*.failed_events.jsonl.consumed-*"))
    markers = th._get_db().execute("SELECT snapshot FROM replayed_journals").fetchall()
    assert [row["snapshot"] for row in markers] == []


def test_adoption_then_replay_skips_committed_rows_and_leaves_no_marker(
    kiss_dir: Path,
) -> None:
    """Sequential adoption + replay: the marker follows the file and is pruned with it."""
    task_id = _committed_legacy_snapshot(kiss_dir)
    th._DB_PATH = kiss_dir / "history.db"
    th._get_db()
    markers = th._get_db().execute("SELECT snapshot FROM replayed_journals").fetchall()
    assert [row["snapshot"] for row in markers] == ["history.db" + _SNAPSHOT_TAIL]
    th._replay_failed_events()
    events = th._get_db().execute(
        "SELECT event_json FROM events WHERE task_id = ?", (task_id,),
    ).fetchall()
    assert events == []
    assert not list(kiss_dir.glob("*.failed_events.jsonl.consumed-*"))
    assert th._get_db().execute("SELECT snapshot FROM replayed_journals").fetchall() == []
