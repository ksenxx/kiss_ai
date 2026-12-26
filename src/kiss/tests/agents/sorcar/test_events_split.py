# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the events file of a task database (``events.db`` beside ``history.db``).

A database of a release that kept the events in ``history.db`` is made
here from one the product wrote: its event tables are put back into
the history file, with the key into ``task_history`` they had, and
the file is put in place whole, as a restore from a backup puts it.
The product then opens it.

Not tested, there being no way to make it happen without a test
double: a folder that takes no hard link (``_zero_copy_split`` then
leaves the database one file, as it does when the database is open
elsewhere, which is tested).
"""

from __future__ import annotations

import glob
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path
from types import FrameType

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import db_files, events_split, history_archive
from kiss.tests.persistence_helpers import close_db

_EVENTS_SQL = "SELECT id, task_id, seq, event_json FROM events ORDER BY id"
_NAMED_EVENTS_SQL = "SELECT type, name FROM sqlite_master WHERE name = 'events'"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Give the test a KISS home of its own with an empty task database."""
    close_db()
    kiss_dir = tmp_path / ".kiss"
    kiss_dir.mkdir()
    monkeypatch.setattr(th, "_KISS_DIR", kiss_dir)
    monkeypatch.setattr(th, "_DB_PATH", kiss_dir / "history.db")
    monkeypatch.setattr(th, "_owner_state", None)
    yield kiss_dir
    close_db()


def _paths(home: Path) -> tuple[str, str]:
    """The history file and the events file of the home's database."""
    hist = str(home / "history.db")
    return hist, db_files.events_db_path(hist)


def _rows(path: str, sql: str, params: tuple[object, ...] = ()) -> list[tuple[object, ...]]:
    """What *sql* returns on the database file *path*, read by itself."""
    with closing(sqlite3.connect(path)) as conn:
        return [tuple(row) for row in conn.execute(sql, params)]


def _task(prompt: str, events: int) -> str:
    """Run a finished task with *events* events through the product; its id."""
    task_id, _chat_id = th._add_task(prompt)
    for number in range(events):
        th._append_chat_event({"type": "text", "text": f"{prompt} e{number}"}, task_id=task_id)
    th._save_task_result(f"done {prompt}", task_id, success=True)
    th._flush_chat_events()
    return task_id


def _texts(task_id: str) -> list[str]:
    """The texts of the events the product loads for *task_id*, in order."""
    session = th._load_chat_events_by_task_id(task_id)
    assert session is not None
    events = session["events"]
    assert isinstance(events, list)
    return [event["text"] for event in events if event.get("type") == "text"]


def _put_in_place(hist: str) -> None:
    """Put the history file in place whole, as a restore does: a file the process has not seen."""
    with closing(sqlite3.connect(hist)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    shutil.copyfile(hist, hist + ".restored")
    for suffix in ("-wal", "-shm"):
        Path(hist + suffix).unlink(missing_ok=True)
    os.replace(hist + ".restored", hist)


def _put_back_as_one_file(hist: str, keep_events_file: bool = False) -> None:
    """Make the database at *hist* the single file a release before the events file left.

    Args:
        hist: The history file of a database the product wrote.
        keep_events_file: Leave the events file beside it, with every
            event still in it: what a split leaves that committed the
            events file and died before the history file's commit.
    """
    close_db()
    ev = db_files.events_db_path(hist)
    with closing(sqlite3.connect(hist)) as conn:
        conn.execute("ATTACH DATABASE ? AS evdb", (ev,))
        conn.execute("DROP INDEX main.events")
        tables = conn.execute(
            "SELECT name, sql FROM evdb.sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        for name, sql in tables:
            if name == "events":
                keyed = "task_id TEXT NOT NULL REFERENCES task_history(id)"
                sql = sql.replace("task_id TEXT NOT NULL", keyed)
                assert keyed in sql
            conn.execute(sql)
            conn.execute(f"INSERT INTO main.{name} SELECT * FROM evdb.{name}")
        indexes = conn.execute(
            "SELECT sql FROM evdb.sqlite_master WHERE type = 'index' AND sql IS NOT NULL"
        ).fetchall()
        for (sql,) in indexes:
            conn.execute(sql)
        conn.commit()
    if not keep_events_file:
        events_split.remove_db_files(ev)
    _put_in_place(hist)


def _set_aside(path: str) -> list[str]:
    """The names the database file *path* was set aside under."""
    return [name for name in glob.glob(path + ".stale-*") if not name.endswith(("-wal", "-shm"))]


class _Pause:
    """A profile hook that holds its thread at the first event *match* accepts.

    The thread stops in a call the product makes itself, until ``go``
    is set; nothing of the product is replaced.
    """

    def __init__(self, match: Callable[[FrameType, str, object], bool]) -> None:
        self.match = match
        self.reached = threading.Event()
        self.go = threading.Event()

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if not self.reached.is_set() and self.match(frame, event, arg):
            self.reached.set()
            assert self.go.wait(60), "the thread was never let go"


def _called_by_the_set_aside(frame: FrameType) -> bool:
    """Whether *frame* is a call that ``persistence._set_aside_stale_events`` made."""
    back = frame.f_back
    return back is not None and back.f_code is th._set_aside_stale_events.__code__


def _about_to_connect(frame: FrameType, event: str, arg: object) -> bool:
    """A first connection past its look for stale files, about to open the history file."""
    return event == "call" and frame.f_code is th._LockedConnection.__init__.__code__


def _saw_no_history_file(frame: FrameType, event: str, arg: object) -> bool:
    """A first connection that has just looked for the history file and found none.

    ``os.path.exists`` is a Python function on POSIX, whose return says what it found.
    On Windows it is a C function, whose return says only that it was called: the frame
    that called it still has the path, and no thread has created the file since.
    """
    if event == "c_return":
        return (
            arg is os.path.exists
            and frame.f_code is th._set_aside_stale_events.__code__
            and not os.path.exists(frame.f_locals["current_path"])
        )
    return (
        event == "return"
        and frame.f_code is getattr(os.path.exists, "__code__", None)
        and arg is False
        and _called_by_the_set_aside(frame)
    )


def _about_to_set_aside(frame: FrameType, event: str, arg: object) -> bool:
    """A first connection about to rename a file it takes for one of a deleted database."""
    return (
        event == "call"
        and frame.f_code is events_split.set_aside.__code__
        and _called_by_the_set_aside(frame)
    )


def _has_set_aside(frame: FrameType, event: str, arg: object) -> bool:
    """A first connection that has just renamed a file it took for one of a deleted database."""
    return (
        event == "return"
        and frame.f_code is events_split.set_aside.__code__
        and _called_by_the_set_aside(frame)
    )


def _connect(name: str, pause: _Pause | None, outcome: dict[str, str]) -> None:
    """Make the calling thread's first connection, held where *pause* says; note how it ended."""
    sys.setprofile(pause)
    try:
        th._get_db()
        outcome[name] = "connected"
    except sqlite3.Error as exc:
        outcome[name] = repr(exc)
    finally:
        sys.setprofile(None)


def _wait_for_file(path: str) -> None:
    """Wait until the file *path* exists."""
    deadline = time.monotonic() + 30
    while not os.path.exists(path):
        assert time.monotonic() < deadline, f"{path} was not created"
        time.sleep(0.01)


# What another process does with the database: its first connection, then a task with one
# event, which it archives and searches for when it is given an argument.  It says
# ``waiting`` when its first connection asks for the database's lock file.
_PEER = """
import sys
import time

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import history_archive
from kiss.core import file_lock


def note_the_wait(frame, event, arg):
    back = frame.f_back
    if (
        event == "call"
        and frame.f_code is file_lock.lock_exclusive.__code__
        and back is not None
        and back.f_code is th._set_aside_stale_events.__code__
    ):
        print("waiting", flush=True)


sys.setprofile(note_the_wait)
th._get_db()
sys.setprofile(None)
task_id, _chat_id = th._add_task("peer pear")
th._append_chat_event({"type": "text", "text": "peer pear e0"}, task_id=task_id)
th._save_task_result("done peer pear", task_id, success=True)
th._flush_chat_events()
if sys.argv[1:]:
    then = time.time() - 45 * 86400
    th._get_db().execute(
        "UPDATE task_history SET timestamp = ?, start_ts = ?, end_ts = ? WHERE id = ?",
        (then, int(then * 1000), int(then * 1000) + 500, task_id),
    )
    assert history_archive.run().tasks == 1
    assert [entry["id"] for entry in th._load_history(query="pear")] == [task_id]
print(task_id, flush=True)
"""


def test_a_database_of_an_earlier_release_is_split_at_its_first_open(home: Path) -> None:
    """The events move to the events file under their ids; the history file keeps none."""
    hist, ev = _paths(home)
    first = _task("apple", 3)
    _task("banana", 2)
    _put_back_as_one_file(hist)
    before = _rows(hist, _EVENTS_SQL)
    assert len(before) == 5 and not os.path.exists(ev)

    th._get_db()

    assert _rows(ev, _EVENTS_SQL) == before
    assert _rows(hist, _NAMED_EVENTS_SQL) == [("index", "events")]
    assert _rows(ev, "SELECT name FROM sqlite_master WHERE name = 'task_history'") == []
    table_sql = _rows(
        ev, "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'events'"
    )[0][0]
    assert "REFERENCES" not in str(table_sql)
    assert _rows(ev, "SELECT name FROM sqlite_master WHERE name = 'idx_ev_task_seq'") != []
    third = _task("cherry", 1)
    assert _rows(ev, "SELECT min(id) FROM events WHERE task_id = ?", (third,))[0][0] == 6
    assert _texts(first) == ["apple e0", "apple e1", "apple e2"]
    assert _set_aside(ev) == []
    # The pages the events left are zeroed: an event deleted later is in no page of the file.
    close_db()
    assert b"apple e0" in Path(ev).read_bytes()
    assert b"apple e0" not in Path(hist).read_bytes()


def test_a_large_database_becomes_the_events_file_without_a_copy(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past the copy limit the old file is renamed into the events file and a new history built."""
    hist, ev = _paths(home)
    first = _task("apple", 3)
    _task("banana", 2)
    _put_back_as_one_file(hist)
    before = _rows(hist, _EVENTS_SQL)
    tasks = _rows(hist, "SELECT id, task, result FROM task_history ORDER BY id")
    inode = os.stat(hist).st_ino
    # The limits are lowered, nothing is replaced: five events count as too many to copy.
    monkeypatch.setattr(events_split, "COPY_MAX_EVENT_ID", 2)
    monkeypatch.setattr(events_split, "SPLIT_GRACE_S", 0.0)

    th._get_db()

    assert os.stat(ev).st_ino == inode and os.stat(hist).st_ino != inode
    assert _rows(ev, _EVENTS_SQL) == before
    assert _rows(hist, "SELECT id, task, result FROM task_history ORDER BY id") == tasks
    assert _rows(hist, _NAMED_EVENTS_SQL) == [("index", "events")]
    kept = _rows(
        ev, "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    )
    assert {name for (name,) in kept} <= set(db_files.EVENT_TABLES)
    assert not os.path.exists(hist + ".split-new")
    third = _task("cherry", 1)
    assert _rows(ev, "SELECT min(id) FROM events WHERE task_id = ?", (third,))[0][0] == 6
    assert _texts(first) == ["apple e0", "apple e1", "apple e2"]
    assert _texts(third) == ["cherry e0"]
    # The pages the history's tables left are zeroed: no result is read in the events file.
    close_db()
    assert b"done banana" in Path(hist).read_bytes()
    assert b"done banana" not in Path(ev).read_bytes()


def test_a_large_database_that_is_open_elsewhere_stays_one_file_for_now(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The split without a copy needs the file to itself; refused, everything works on one file."""
    hist, ev = _paths(home)
    first = _task("apple", 3)
    _put_back_as_one_file(hist)
    monkeypatch.setattr(events_split, "COPY_MAX_EVENT_ID", 2)
    monkeypatch.setattr(events_split, "SPLIT_GRACE_S", 0.0)
    with closing(sqlite3.connect(hist)) as other:
        assert other.execute("SELECT count(*) FROM events").fetchone()[0] == 3
        th._get_db()
        second = _task("banana", 2)
        assert other.execute("SELECT count(*) FROM events").fetchone()[0] == 5
    assert not os.path.exists(ev)
    assert _texts(first) == ["apple e0", "apple e1", "apple e2"]
    assert _texts(second) == ["banana e0", "banana e1"]


def test_a_split_that_died_between_its_two_commits_is_finished(home: Path) -> None:
    """Events that are in both files under the same ids are kept once, in the events file."""
    hist, ev = _paths(home)
    first = _task("apple", 3)
    _put_back_as_one_file(hist, keep_events_file=True)
    before = _rows(hist, _EVENTS_SQL)
    assert _rows(ev, _EVENTS_SQL) == before

    th._get_db()

    assert _rows(ev, _EVENTS_SQL) == before
    assert _rows(hist, _NAMED_EVENTS_SQL) == [("index", "events")]
    assert _set_aside(ev) == []
    assert _texts(first) == ["apple e0", "apple e1", "apple e2"]


def test_the_events_file_of_another_database_is_set_aside(home: Path) -> None:
    """A history file put there with its events does not take the events of the one it replaced."""
    hist, ev = _paths(home)
    first = _task("apple", 3)
    _put_back_as_one_file(hist, keep_events_file=True)
    before = _rows(hist, _EVENTS_SQL)
    with closing(sqlite3.connect(ev)) as conn:
        conn.execute("UPDATE events SET task_id = 'a-task-of-the-replaced-database'")
        conn.commit()

    th._get_db()

    assert _rows(ev, _EVENTS_SQL) == before
    (stale,) = _set_aside(ev)
    assert _rows(stale, "SELECT DISTINCT task_id FROM events") == [
        ("a-task-of-the-replaced-database",)
    ]
    assert _texts(first) == ["apple e0", "apple e1", "apple e2"]


def test_a_new_history_leaves_the_files_of_a_deleted_one_alone(home: Path) -> None:
    """After ``history.db`` is deleted, its events file and archive are kept under other names."""
    hist, ev = _paths(home)
    old = db_files.archive_db_path(hist)
    oldev = db_files.events_db_path(old)
    ancient = _task("ancient apple", 3)
    then = time.time() - 45 * 86400
    th._get_db().execute(
        "UPDATE task_history SET timestamp = ?, start_ts = ?, end_ts = ? WHERE id = ?",
        (then, int(then * 1000), int(then * 1000) + 500, ancient),
    )
    assert history_archive.run().tasks == 1
    _task("recent banana", 2)
    assert [e["id"] for e in th._load_history(query="ancient")] == [ancient]
    close_db()
    events_split.remove_db_files(hist)

    assert th._load_history() == []

    assert th._load_history(query="ancient") == []
    assert not history_archive.has_archive()
    assert _rows(ev, "SELECT count(*) FROM events") == [(0,)]
    (stale_events,) = _set_aside(ev)
    assert _rows(stale_events, "SELECT count(*) FROM events") == [(2,)]
    (stale_old,) = _set_aside(old)
    assert _rows(stale_old, "SELECT id FROM task_history") == [(ancient,)]
    (stale_old_events,) = _set_aside(oldev)
    assert _rows(stale_old_events, "SELECT count(*) FROM events") == [(3,)]


def test_a_first_connection_leaves_the_events_file_a_peer_just_made(home: Path) -> None:
    """Three threads open a new database at once: its events file is nobody's leftover.

    ``held`` has seen that there is no history file and has yet to
    look for an events file.  ``creator``, past its own look, creates
    the history file, and ``peer`` opens it and attaches (creates) its
    events file.  ``held`` took that file for the one of a deleted
    database and renamed it under ``peer``, whose connection failed
    (``disk I/O error``) or wrote its events where nobody reads them.
    """
    hist, ev = _paths(home)
    outcome: dict[str, str] = {}
    creator_pause, held_pause = _Pause(_about_to_connect), _Pause(_saw_no_history_file)
    creator, held, peer = (
        threading.Thread(target=_connect, args=(name, pause, outcome), daemon=True)
        for name, pause in (("creator", creator_pause), ("held", held_pause), ("peer", None))
    )
    try:
        creator.start()
        assert creator_pause.reached.wait(30)
        held.start()
        assert held_pause.reached.wait(30)
        creator_pause.go.set()
        _wait_for_file(hist)
        peer.start()
        _wait_for_file(ev)
        inode = os.stat(ev).st_ino
    finally:
        creator_pause.go.set()
        held_pause.go.set()
    for thread in (creator, held, peer):
        thread.join(60)

    assert outcome == {"creator": "connected", "held": "connected", "peer": "connected"}
    assert _set_aside(ev) == [] and os.stat(ev).st_ino == inode
    assert _texts(_task("apple", 2)) == ["apple e0", "apple e1"]


def test_a_first_connection_waits_for_the_one_that_sets_the_stale_files_aside(home: Path) -> None:
    """Two processes open a database whose history file was deleted: its events file goes once.

    ``held``, a thread of this process, is about to rename the events
    file of the deleted database when another process opens the
    database.  That process renamed the file itself and created the
    history file and a new events file, which ``held`` then renamed in
    its turn: the events of the other process were where nobody reads
    them.  It waits for the database's lock file now (``waiting``) and
    then finds the history file that ``held`` created.
    """
    hist, ev = _paths(home)
    _task("ancient apple", 3)
    close_db()
    events_split.remove_db_files(hist)
    pause = _Pause(_about_to_set_aside)
    outcome: dict[str, str] = {}
    held = threading.Thread(target=_connect, args=("held", pause, outcome), daemon=True)
    held.start()
    assert pause.reached.wait(30)
    with subprocess.Popen(
        [sys.executable, "-c", _PEER], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "KISS_HOME": str(home)},
    ) as peer:
        try:
            assert peer.stdout is not None
            first = peer.stdout.readline()  # it waits for the lock file, or it is done
            pause.go.set()
            held.join(60)
            rest, errors = peer.communicate(timeout=120)
        finally:
            pause.go.set()
            peer.kill()

    assert peer.returncode == 0, errors
    assert outcome == {"held": "connected"}
    stale = _set_aside(ev)
    assert len(stale) == 1 and _rows(stale[0], "SELECT count(*) FROM events") == [(3,)]
    assert _texts((first + rest).split()[-1]) == ["peer pear e0"]
    assert first == "waiting\n"


def test_a_first_connection_leaves_the_archive_a_peer_just_made(home: Path) -> None:
    """A process archives a chat of a new database while another still sets stale files aside.

    ``held``, a thread of this process, has renamed the events file of
    the deleted database, the only stale file, and has yet to look for
    that database's archive.  Another process finds nothing left to
    rename, so it waits for no lock: it creates the history file and
    archives a chat.  ``held`` took that archive for the deleted
    database's and renamed its two files, and a search that had found
    the chat found nothing.
    """
    hist, ev = _paths(home)
    old = db_files.archive_db_path(hist)
    _task("ancient apple", 3)
    close_db()
    events_split.remove_db_files(hist)
    pause = _Pause(_has_set_aside)
    outcome: dict[str, str] = {}
    held = threading.Thread(target=_connect, args=("held", pause, outcome), daemon=True)
    held.start()
    assert pause.reached.wait(30)
    try:
        peer = subprocess.run(
            [sys.executable, "-c", _PEER, "archive"], capture_output=True, text=True, timeout=120,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "KISS_HOME": str(home)},
        )
    finally:
        pause.go.set()
    held.join(60)

    assert peer.returncode == 0, peer.stderr
    assert outcome == {"held": "connected"}
    assert len(_set_aside(ev)) == 1
    assert _set_aside(old) == [] and _set_aside(db_files.events_db_path(old)) == []
    assert [entry["id"] for entry in th._load_history(query="pear")] == [peer.stdout.strip()]


def test_an_earlier_release_cannot_make_its_events_table_in_the_history_file(home: Path) -> None:
    """Its ``CREATE TABLE IF NOT EXISTS events`` fails on a history whose events have their file."""
    hist, _ev = _paths(home)
    _task("apple", 1)
    with closing(sqlite3.connect(hist)) as conn, pytest.raises(
        sqlite3.OperationalError, match="events"
    ):
        conn.execute(
            "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "task_id TEXT NOT NULL REFERENCES task_history(id), seq INTEGER NOT NULL, "
            "event_json TEXT NOT NULL, timestamp REAL NOT NULL)"
        )


def test_a_history_that_stays_one_file_takes_its_events_back_at_the_next_open(home: Path) -> None:
    """The vault's marker table with an events file still there: the join is finished at open."""
    hist, ev = _paths(home)
    first = _task("apple", 3)
    before = _rows(ev, _EVENTS_SQL)
    close_db()
    with closing(sqlite3.connect(hist)) as conn:
        conn.execute("CREATE TABLE vault_meta (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.commit()
    _put_in_place(hist)

    th._get_db()

    assert not os.path.exists(ev)
    assert _rows(hist, _EVENTS_SQL) == before
    assert _rows(hist, _NAMED_EVENTS_SQL) == [("table", "events")]
    second = _task("banana", 1)
    assert _rows(hist, "SELECT count(*) FROM events WHERE task_id = ?", (second,)) == [(1,)]
    assert _texts(first) == ["apple e0", "apple e1", "apple e2"]
    assert not os.path.exists(ev)


@pytest.mark.parametrize("left", ["emptied", "copy", "foreign", "link"])
def test_what_a_join_that_died_left_is_cleared_at_the_next_open(home: Path, left: str) -> None:
    """No events file stays beside a history that holds its events, and no event is lost.

    The file a join left is one without tables (it died before
    deleting the file), one with every event still in it (it died
    between its two commits) or a second name of the history file (a
    split died before it); the events file of another database is
    kept under another name.
    """
    hist, ev = _paths(home)
    first = _task("apple", 3)
    before = _rows(ev, _EVENTS_SQL)
    with closing(sqlite3.connect(ev)) as src, closing(sqlite3.connect(ev + ".kept")) as kept:
        src.backup(kept)
        if left == "foreign":
            kept.execute("UPDATE events SET task_id = 'a-task-of-another-database'")
            kept.commit()
    db = th._get_db()
    db.execute("CREATE TABLE vault_meta (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
    with th._rw_lock.write_lock():
        events_split.join_events(db)  # and the process dies before it deletes the events file
    close_db()
    _put_in_place(hist)
    if left == "emptied":
        assert _rows(ev, "SELECT name FROM sqlite_master WHERE name = 'events'") == []
    else:
        events_split.remove_db_files(ev)
        if left == "link":
            os.link(hist, ev)
        else:
            os.replace(ev + ".kept", ev)

    th._get_db()

    assert not os.path.exists(ev)
    assert _rows(hist, _EVENTS_SQL) == before
    assert _texts(first) == ["apple e0", "apple e1", "apple e2"]
    stale = _set_aside(ev)
    assert len(stale) == (1 if left == "foreign" else 0)
    for path in stale:
        assert _rows(path, "SELECT count(*) FROM events") == [(3,)]


def test_the_files_of_a_database_are_named_after_its_history_file(tmp_path: Path) -> None:
    """``history`` becomes ``events``; ``.old`` marks the archive; other names get a suffix."""
    assert db_files.events_db_path(tmp_path / "history.db") == str(tmp_path / "events.db")
    assert db_files.archive_db_path(tmp_path / "history.db") == str(tmp_path / "history.old.db")
    assert db_files.events_db_path(tmp_path / "history.old.db") == str(tmp_path / "events.old.db")
    assert db_files.events_db_path(tmp_path / "history.db.incoming") == str(
        tmp_path / "events.db.incoming"
    )
    assert db_files.events_db_path(tmp_path / "sorcar.db") == str(tmp_path / "sorcar.db.events")
    assert db_files.archive_db_path(tmp_path / "sorcar.db") == str(tmp_path / "sorcar.old.db")
    assert db_files.archive_db_path(tmp_path / "tasks") == str(tmp_path / "tasks.old")


def test_a_connection_made_without_persistence_finds_the_events(home: Path, tmp_path: Path) -> None:
    """``db_files.connect`` attaches the events file, also through a link and read-only."""
    hist, ev = _paths(home)
    task = _task("apple", 3)
    link = tmp_path / "elsewhere" / "linked.db"
    link.parent.mkdir()
    link.symlink_to(hist)
    count_sql = "SELECT count(*) FROM events WHERE task_id = ?"
    assert db_files.events_db_path(link) == ev
    for database in (hist, str(link)):
        with closing(db_files.connect(database)) as conn:
            assert conn.execute(count_sql, (task,)).fetchone()[0] == 3
    assert os.listdir(link.parent) == ["linked.db"]
    with closing(db_files.connect_read_only(link)) as conn:
        assert conn.execute(count_sql, (task,)).fetchone()[0] == 3
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM events")
    with closing(sqlite3.connect(":memory:")) as conn:
        assert db_files.attach_events_db(conn)
        assert db_files.events_schema(conn) == db_files.EVENTS_SCHEMA

    # A database of an earlier release has no events file, and reading it makes none.
    _put_back_as_one_file(hist)
    with closing(db_files.connect_read_only(hist)) as conn:
        assert conn.execute(count_sql, (task,)).fetchone()[0] == 3
        assert db_files.events_schema(conn) == "main"
    assert not os.path.exists(ev)
