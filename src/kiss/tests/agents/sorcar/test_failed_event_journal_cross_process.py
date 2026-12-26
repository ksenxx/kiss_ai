# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The failed-event journal is shared by every Sorcar process.

The history database and its ``<db>.failed_events.jsonl`` sidecar are
written by the ``kiss-web`` daemon, by ``kiss`` CLI runs and by daemon
restarts at the same time.  A process replaying the sidecar must never
delete a batch another process journalled while the replay was in
flight — that batch is a chat transcript nobody can recover.

Everything here is real: a real second OS process, a real SQLite
database with its real write lock, a real sidecar file and the real
replay path.  Nothing is mocked or patched.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import psutil
import pytest

import kiss.agents.sorcar.persistence as persistence
from kiss.agents.sorcar import db_files
from kiss.core.file_lock import lock_exclusive
from kiss.tests.agents.sorcar.test_cost_audit_20261023 import _llm_call
from kiss.tests.conftest import source_pinned_env, wait_for
from kiss.tests.persistence_helpers import close_db, use_home

# How long the parent waits for the child to finish appending before it
# releases the database lock.  A process that is free to append does so
# in milliseconds; one that correctly waits for the replay to consume
# the sidecar cannot, and the wait simply expires.
_APPEND_GRACE_S = 3.0

_CHILD_SCRIPT = """
import json
import sys

from kiss.agents.sorcar import persistence

started, appended, task_id = sys.argv[1], sys.argv[2], sys.argv[3]
origin = str(persistence._DB_PATH)
open(started, "w").close()
persistence._journal_failed_events(
    [(task_id, json.dumps({"type": "text", "text": "from the second process"}),
      1234.5, origin)],
    4,
)
open(appended, "w").close()
"""


@pytest.fixture
def kiss_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point persistence at a throwaway KISS_HOME for this test.

    ``close_db`` stops the event writer and closes the connections of
    exited threads (a replay thread's) before the paths are restored.
    """
    home = tmp_path / "kiss-home"
    use_home(monkeypatch, home)
    monkeypatch.setattr(persistence, "_KISS_DIR", home)
    yield home
    close_db()


def _journalled_event(task_id: str, text: str) -> tuple[str, str, float, str]:
    """Build one journal row for *task_id*."""
    return (
        task_id,
        json.dumps({"type": "text", "text": text}),
        1234.5,
        str(persistence._DB_PATH),
    )


def _event_texts(task_id: str) -> list[str]:
    """Return the ``text`` of every persisted event of *task_id*."""
    db = persistence._get_db()
    rows = db.execute(
        "SELECT event_json FROM events WHERE task_id = ? ORDER BY seq",
        (task_id,),
    ).fetchall()
    return [json.loads(row[0]).get("text", "") for row in rows]


def _event_count(task_id: str, like: str = "%") -> int:
    """Return how many persisted events of *task_id* have a JSON text matching *like*."""
    count = persistence._get_db().execute(
        "SELECT count(*) FROM events WHERE task_id = ? AND event_json LIKE ?", (task_id, like),
    ).fetchone()[0]
    return int(count)


def _claimed_snapshot(home: Path, task_id: str, text: str) -> Path:
    """Journal one event of *task_id* and claim it as a replayer does; return its snapshot."""
    pattern = "history.db.failed_events.jsonl.consumed-*"
    before = set(home.glob(pattern))
    persistence._journal_failed_events([_journalled_event(task_id, text)], 4)
    persistence._claim_journal_rows(persistence._failed_events_path(str(persistence._DB_PATH)))
    (snapshot,) = set(home.glob(pattern)) - before
    return snapshot


def _journal_residue(home: Path) -> list[str]:
    """Return leftover journal files, ignoring the persistent lock file."""
    return sorted(
        p.name
        for p in home.glob("history.db.failed*")
        if not p.name.endswith(".lock")
    )


def _claimed(sidecar: Path) -> bool:
    """Return True once a replay has renamed *sidecar* to its ``.consumed-*`` snapshot."""
    return not sidecar.exists() and any(sidecar.parent.glob(sidecar.name + ".consumed-*"))


def _contending(pid: int, lock_file: Path, appended: Path) -> bool:
    """Whether process *pid* has *lock_file* open (it is taking that lock) or *appended* exists.

    The second covers a regression that appends without the lock: it never opens the file.
    On Windows *pid* is the venv's launcher and the interpreter is its child, so the
    children are looked at as well.
    """
    if appended.exists():
        return True
    try:
        launched = psutil.Process(pid)
        return any(
            Path(file.path) == lock_file
            for process in (launched, *launched.children(recursive=True))
            for file in process.open_files()
        )
    except psutil.Error:
        return False


def _replay_recording_errors(errors: list[BaseException]) -> None:
    """Replay the journal; an exception goes to *errors* for the test thread."""
    try:
        persistence._replay_failed_events()
    except BaseException as exc:  # noqa: BLE001 — relayed to the test thread
        errors.append(exc)


def test_replay_never_deletes_another_processs_journalled_events(
    kiss_home: Path,
) -> None:
    """A batch journalled during a replay is still recoverable."""
    local_task, _chat = persistence._add_task("local task")
    other_task, _chat2 = persistence._add_task("other process task")
    persistence._journal_failed_events(
        [_journalled_event(local_task, "from this process")], 4,
    )
    sidecar = Path(persistence._failed_events_path(str(persistence._DB_PATH)))
    assert sidecar.exists()

    started = kiss_home / "child-started"
    appended = kiss_home / "child-appended"

    errors: list[BaseException] = []
    replay_thread = threading.Thread(
        target=_replay_recording_errors, args=(errors,), name="journal-replay", daemon=True,
    )
    child: subprocess.Popen[str] | None = None
    out = err = ""
    # Hold the database's write lock so the replay blocks *after* it has
    # taken its snapshot of the sidecar — the exact window in which
    # another process appends.
    holder = db_files.connect(str(persistence._DB_PATH), timeout=30)
    try:
        holder.execute("PRAGMA busy_timeout=30000")
        holder.execute("BEGIN IMMEDIATE")
        holder.execute(
            "INSERT INTO events (task_id, seq, event_json, timestamp) "
            "VALUES (?, ?, ?, ?)",
            (local_task, 900, json.dumps({"type": "text", "text": "lock"}), 1.0),
        )
        replay_thread.start()
        try:
            # The peer starts only once the replay has claimed the sidecar.
            assert wait_for(partial(_claimed, sidecar), timeout=60), (
                f"the replay never claimed the journal: {errors}"
            )
            child = subprocess.Popen(
                [
                    sys.executable, "-c", _CHILD_SCRIPT,
                    str(started), str(appended), other_task,
                ],
                env=source_pinned_env(KISS_HOME=str(kiss_home)),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            assert wait_for(started.exists, timeout=60), "the second process never ran"
            # The peer's append overlaps the blocked replay: it is taking the journal's
            # lock (or appended without it) while the replay's snapshot is still pending.
            lock_file = Path(str(sidecar) + ".lock").resolve()
            assert wait_for(
                partial(_contending, child.pid, lock_file, appended), 60,
            ), "the second process never tried to append"
            assert replay_thread.is_alive() and any(
                kiss_home.glob(sidecar.name + ".consumed-*")
            ), f"the replay ended before the peer's append: {errors}"
            wait_for(appended.exists, timeout=_APPEND_GRACE_S)
        finally:
            holder.rollback()
            if child is not None:
                try:
                    out, err = child.communicate(timeout=120)
                except subprocess.TimeoutExpired:
                    child.kill()
                    out, err = child.communicate()
            replay_thread.join(timeout=120)
    finally:
        holder.close()
    assert child is not None and child.returncode == 0, f"child failed: {out}\n{err}"
    assert not replay_thread.is_alive()
    assert errors == []

    # Whatever the interleaving was, nothing may be lost: drain the
    # journal until it is empty and both batches must be in the events
    # table.
    for _attempt in range(5):
        persistence._replay_failed_events()

    assert _event_texts(local_task) == ["from this process"], (
        "this process's batch was replayed more than once: two "
        "processes consumed the same journal snapshot"
    )
    assert _event_texts(other_task) == ["from the second process"], (
        "the replay deleted the batch the other process journalled "
        "while it was running"
    )
    assert _journal_residue(kiss_home) == []


def test_replay_recovers_a_snapshot_left_by_a_crashed_replayer(
    kiss_home: Path,
) -> None:
    """A consumed-but-unwritten snapshot is picked up by the next replay."""
    task_id, _chat = persistence._add_task("crashed replayer task")
    persistence._journal_failed_events(
        [_journalled_event(task_id, "stranded by a crash")], 4,
    )
    sidecar = Path(persistence._failed_events_path(str(persistence._DB_PATH)))
    # Exactly what a replayer that died mid-write leaves behind.
    sidecar.rename(sidecar.with_name(sidecar.name + ".consumed-4242-abcd"))
    assert not sidecar.exists()

    persistence._replay_failed_events()

    assert _event_texts(task_id) == ["stranded by a crash"]
    assert _journal_residue(kiss_home) == []


def test_append_after_a_torn_tail_keeps_the_new_event(kiss_home: Path) -> None:
    """A record appended after a torn last line must survive the replay.

    A process killed mid-append leaves the sidecar ending in a partial
    record with no newline.  The next append must not fuse its own,
    complete record onto that fragment: the replay skips the malformed
    line and then deletes the consumed snapshot, so only the torn
    record may be lost, never the one journalled correctly after it.
    """
    task_id, _chat = persistence._add_task("torn tail task")
    sidecar = Path(persistence._failed_events_path(str(persistence._DB_PATH)))
    sidecar.write_text('{"task_id":"partial', encoding="utf-8")

    persistence._journal_failed_events(
        [_journalled_event(task_id, "journalled after the torn tail")], 4,
    )
    persistence._replay_failed_events()

    assert _event_texts(task_id) == ["journalled after the torn tail"]
    assert _journal_residue(kiss_home) == []


def test_nothing_is_lost_while_the_database_keeps_refusing_writes(
    kiss_home: Path,
) -> None:
    """Pending rows stay under the well-known journal name, then land."""
    live_task, _chat = persistence._add_task("live journal task")
    stale_task, _chat2 = persistence._add_task("stale snapshot task")
    persistence._journal_failed_events(
        [_journalled_event(live_task, "waiting in the sidecar")], 4,
    )
    sidecar = Path(persistence._failed_events_path(str(persistence._DB_PATH)))
    # A snapshot a replayer died holding, alongside the live sidecar.
    stale = sidecar.with_name(sidecar.name + ".consumed-0000-stale")
    stale.write_text(
        json.dumps({
            "task_id": stale_task,
            "event_json": json.dumps(
                {"type": "text", "text": "waiting in a snapshot"},
            ),
            "timestamp": 99.0,
            "origin_db_path": str(persistence._DB_PATH),
        }) + "\n",
        encoding="utf-8",
    )

    db = persistence._get_db()
    db.execute(  # a trigger lives in the file of its table
        f"CREATE TRIGGER {db_files.events_schema(db)}.reject_events BEFORE INSERT ON events "
        "BEGIN SELECT RAISE(ABORT, 'blocked'); END"
    )
    try:
        persistence._replay_failed_events()
        assert persistence._journal_has_pending_rows(str(sidecar)), (
            "a failed replay lost track of the pending rows; they must "
            "stay discoverable for the next replay (they remain under "
            "their claimed snapshot names — restoring one to the live "
            "name would let later appends mix into it and break replay "
            "chronology)"
        )
        assert len(_journal_residue(kiss_home)) == 2, _journal_residue(kiss_home)
    finally:
        db.execute("DROP TRIGGER reject_events")

    for _attempt in range(3):
        persistence._replay_failed_events()

    assert _event_texts(live_task) == ["waiting in the sidecar"]
    assert _event_texts(stale_task) == ["waiting in a snapshot"]
    assert _journal_residue(kiss_home) == []


def test_a_live_batch_does_not_overtake_a_journalled_one(kiss_home: Path) -> None:
    """An event written after a batch was journalled lands behind it, never ahead.

    A journalled row gets its ``seq`` when it is replayed.  An event the
    database refused (journalled after every attempt) followed by one it
    accepted (written live) used to put the later event first in the
    transcript for good.  A trigger makes the database refuse one
    event's INSERT, as a disk I/O error would, until it is dropped; the
    writer must hold the later event back behind the earlier one.
    """
    task_id, _chat = persistence._add_task("ordered transcript")
    db = persistence._get_db()
    db.execute(  # a trigger lives in the file of its table
        f"CREATE TRIGGER {db_files.events_schema(db)}.refuse_earlier BEFORE INSERT ON events "
        "WHEN NEW.event_json LIKE '%earlier%' "
        "BEGIN SELECT RAISE(ABORT, 'disk I/O error'); END"
    )
    try:
        persistence._queue_chat_event({"type": "text", "text": "earlier"}, task_id)
        persistence._flush_chat_events(task_id)  # refused, journalled, replay refused
        assert _event_texts(task_id) == []
        assert persistence._journal_has_pending_rows(
            persistence._failed_events_path(str(persistence._DB_PATH)),
        )
        persistence._queue_chat_event({"type": "text", "text": "later"}, task_id)
        persistence._flush_chat_events(task_id)
    finally:
        db.execute("DROP TRIGGER refuse_earlier")
    persistence._flush_chat_events(task_id)

    assert _event_texts(task_id) == ["earlier", "later"]
    assert _journal_residue(kiss_home) == []


def test_replay_without_a_journal_is_a_no_op(kiss_home: Path) -> None:
    """The common case touches nothing and raises nothing."""
    task_id, _chat = persistence._add_task("no journal task")
    persistence._replay_failed_events()
    assert _event_texts(task_id) == []


def test_a_replay_refreshes_the_rows_finalized_while_it_was_deferred(kiss_home: Path) -> None:
    """A11-2 (astra): the metadata derived without the journalled events stayed stale.

    The final save flushes, but a replay a peer's lock defers leaves
    the journalled events out of the transcript it scans: the row's
    split by model misses their calls and its tags the secret they
    carry.  The replay that lands them refreshes the finished row.
    """
    task_id, _chat = persistence._add_task("audit the keys", extra={"model": "main-model"})
    origin = str(persistence._DB_PATH)
    persistence._journal_failed_events([
        (task_id, json.dumps(_llm_call("other-model", 0.5, 100)), 1.0, origin),
        (task_id, json.dumps({"type": "text", "text": "-----BEGIN RSA PRIVATE KEY-----\nMIIE"}),
         2.0, origin),
    ], 4)
    with open(persistence._failed_events_path(origin) + ".lock", "a+") as peer:
        assert lock_exclusive(peer, blocking=False)
        persistence._save_task_extra({"endTs": 3_000, "cost": 0.5}, task_id=task_id)
    for _attempt in range(5):
        persistence._replay_failed_events()

    assert _event_texts(task_id) == ["", "-----BEGIN RSA PRIVATE KEY-----\nMIIE"]
    row = persistence._get_db().execute(
        "SELECT tags, model_costs FROM task_history WHERE id = ?", (task_id,),
    ).fetchone()
    assert "secret" in str(row["tags"]).split(","), row["tags"]
    assert json.loads(row["model_costs"]) == {"other-model": [0.5, 100]}


def test_a_snapshot_that_cannot_be_read_holds_the_newer_ones_back(kiss_home: Path) -> None:
    """A read failure is not a vanished snapshot: nothing newer is replayed before it.

    The unreadable snapshot used to be skipped like a deleted one: the
    newer one took the lower seqs, and the older one, readable again,
    followed it in the transcript for good.
    """
    task_id, _chat = persistence._add_task("ordered replay")
    older = _claimed_snapshot(kiss_home, task_id, "older")
    persistence._journal_failed_events([_journalled_event(task_id, "newer")], 4)
    parked = kiss_home / "parked"
    older.rename(parked)
    older.mkdir()  # reading it fails, and not as a missing file
    db = persistence._get_db()
    # Whether an earlier replay committed it the database cannot tell either.
    db.execute("ALTER TABLE replayed_journals RENAME TO parked_journals")
    persistence._replay_failed_events()
    db.execute("ALTER TABLE parked_journals RENAME TO replayed_journals")
    assert _event_texts(task_id) == []
    persistence._replay_failed_events()  # it can now: not replayed yet
    assert _event_texts(task_id) == []
    older.rmdir()
    parked.rename(older)
    persistence._replay_failed_events()
    assert _event_texts(task_id) == ["older", "newer"]
    assert _journal_residue(kiss_home) == []
    assert persistence._replay_journal_snapshot(str(older)), "a snapshot that is gone held back"


def test_a_replayed_snapshot_that_cannot_be_read_holds_nothing_back(kiss_home: Path) -> None:
    """A snapshot an earlier replay committed, its file left behind, is passed over."""
    task_id, _chat = persistence._add_task("committed snapshot")
    committed = _claimed_snapshot(kiss_home, task_id, "committed by an earlier replay")
    db = persistence._get_db()
    db.execute(
        "INSERT INTO replayed_journals (snapshot, timestamp) VALUES (?, 1.0)", (committed.name,),
    )
    db.commit()
    parked = kiss_home / "parked"
    committed.rename(parked)
    committed.mkdir()
    persistence._journal_failed_events([_journalled_event(task_id, "newer")], 4)
    persistence._replay_failed_events()
    assert _event_texts(task_id) == ["newer"]
    committed.rmdir()
    parked.rename(committed)
    persistence._replay_failed_events()
    assert _event_texts(task_id) == ["newer"], "the committed rows were inserted again"
    assert _journal_residue(kiss_home) == []


@pytest.mark.parametrize(("damaged", "stored"), [
    # A charge record whose decoding raises a plain ValueError: stored as the text it is.
    pytest.param(
        {"event_json": '{"type": "gate_stage", "stage": "charge", "key": "k", "tokens": '
         + "9" * 5000 + "}"},
        2, id="number past the int limit",
    ),
    # A lone surrogate, in the event and in a charge key: SQLite binds neither.
    pytest.param({"event_json": '{"type": "text", "text": "\ud800"}'}, 1, id="lone surrogate"),
    pytest.param(
        {"event_json": '{"type": "gate_stage", "stage": "charge", "key": "\\ud800"}'}, 1,
        id="lone surrogate key",
    ),
    # An origin no path can be: resolving it raised out of the batch's database check.
    pytest.param({"origin_db_path": "history.db\0"}, 1, id="NUL in the origin"),
    pytest.param({"origin_db_path": "\ud800/history.db"}, 1, id="lone surrogate in the origin"),
])
def test_a_row_that_fails_every_write_holds_no_other_back(
    kiss_home: Path, damaged: dict[str, str], stored: int,
) -> None:
    """One journalled row no write can take no longer starves the rows behind it.

    Its batch failed at every replay, its snapshot stayed the oldest
    pending one, and every later event of every task was journalled
    behind it instead of written: a healthy database took none.
    """
    damaged_task, _chat = persistence._add_task("damaged row task")
    later_task, _chat2 = persistence._add_task("later task")
    origin = str(persistence._DB_PATH)
    kept = {
        "task_id": damaged_task, "event_json": json.dumps({"type": "text", "text": "kept"}),
        "timestamp": 1.0, "origin_db_path": origin,
    }
    Path(persistence._failed_events_path(origin)).write_text(
        "".join(json.dumps(row) + "\n" for row in (kept | damaged, kept)), encoding="utf-8",
    )
    for text in ("first", "second"):
        persistence._queue_chat_event({"type": "text", "text": text}, later_task)
        persistence._flush_chat_events(later_task)
        assert _journal_residue(kiss_home) == []
    assert _event_texts(later_task) == ["first", "second"]
    assert (_event_count(damaged_task), _event_count(damaged_task, "%kept%")) == (stored, 1)
