# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""An install upgraded across the 2026.10.2 renames keeps its data.

``~/.kiss/sorcar.db`` became ``history.db`` and ``~/.kiss/SORCAR.md``
became ``AGENTS.md``.  :func:`kiss.core.config.adopt_legacy_file` renames
a file still under its old name the first time the new name is looked
up: the persistence layer does it before opening the database, and
:func:`kiss.core.config.agents_md_path` does it for the instructions.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import Any

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.core import config
from kiss.core.file_lock import exclusive_file_lock, lock_exclusive
from kiss.tests.agents.sorcar.test_audit1019_f4_interruptible_locks import probing, waits_in
from kiss.tests.conftest import posix_only, source_pinned_env, wait_for
from kiss.tests.persistence_helpers import close_db, redirect_db, restore_db


def assert_old_name_left_behind(old: Path, new_name: str) -> None:
    """The old name is a link to the new one, except on Windows, where nothing is left.

    SQLite on Windows names the WAL after the path it was given, so a link
    would have an old-version process write a second WAL over the database.
    """
    if os.name == "nt":
        assert not old.is_symlink() and not old.exists()
    else:
        assert os.readlink(old) == new_name


@pytest.fixture
def kiss_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    home = tmp_path / ".kiss"
    monkeypatch.setenv("KISS_HOME", str(home))
    saved = redirect_db(home)
    try:
        yield home
    finally:
        restore_db(saved)


def test_sorcar_db_is_renamed_to_history_db_with_its_sidecars(kiss_dir: Path) -> None:
    """A database written as sorcar.db is read back as history.db, rows intact."""
    th._DB_PATH = kiss_dir / "sorcar.db"
    th._add_task("written under the old name")
    assert (kiss_dir / "sorcar.db").exists()

    th._DB_PATH = kiss_dir / "history.db"
    rows = th._get_db().execute("SELECT task FROM task_history").fetchall()
    assert [row["task"] for row in rows] == ["written under the old name"]
    assert (kiss_dir / "history.db").is_file()
    assert_old_name_left_behind(kiss_dir / "sorcar.db", "history.db")
    assert not (kiss_dir / "sorcar.db-wal").exists()
    assert not (kiss_dir / "sorcar.db-shm").exists()


@posix_only("an adoption leaves a symbolic link under the old name")
def test_an_adoption_cut_short_after_the_archive_is_finished_by_the_next_open(
    kiss_dir: Path,
) -> None:
    """The archive's events file is not looked for through the link at the archive's old name."""
    from kiss.agents.sorcar import history_archive

    (kiss_dir / "legacy").mkdir()
    th._DB_PATH = kiss_dir / "legacy" / "history.db"
    task_id = th._add_task("long ago")[0]
    th._append_chat_event({"type": "text", "text": "archived"}, task_id=task_id)
    th._save_task_result("done", task_id, success=True)
    th._save_task_extra({"endTs": int(time.time() * 1000)}, task_id=task_id)
    th._flush_chat_events()
    assert history_archive.run(now=time.time() + 45 * 86400).tasks == 1
    close_db()
    for new, old in (("history.db", "sorcar.db"), ("events.db", "sorcar.db.events")):
        os.replace(kiss_dir / "legacy" / new, kiss_dir / old)
    # Where the adoption stopped: the archive has its new names, the live files not yet.
    archive = (("events.old.db", "sorcar.old.db.events"), ("history.old.db", "sorcar.old.db"))
    for new, old in archive:
        os.replace(kiss_dir / "legacy" / new, kiss_dir / new)
        os.symlink(new, kiss_dir / old)

    th._DB_PATH = kiss_dir / "history.db"
    th._get_db()

    assert not (kiss_dir / "events.old.db").is_symlink()
    th._bring_back(task_id=task_id)
    session = th._load_chat_events_by_task_id(task_id)
    assert session is not None
    events = session["events"]
    assert isinstance(events, list)
    assert [event["text"] for event in events if event.get("type") == "text"] == ["archived"]


def test_the_events_file_follows_past_a_file_that_has_its_new_name(kiss_dir: Path) -> None:
    """The events of sorcar.db are read through history.db; another's events.db is set aside."""
    for folder, text in (("other", "another's"), ("legacy", "its own")):
        (kiss_dir / folder).mkdir()
        th._DB_PATH = kiss_dir / folder / "history.db"
        task_id = th._add_task(text)[0]
        th._append_chat_event({"type": "text", "text": text}, task_id=task_id)
        th._flush_chat_events()
        close_db()
    # The database under its old names, beside the events file a deleted history.db left.
    os.replace(kiss_dir / "legacy" / "history.db", kiss_dir / "sorcar.db")
    os.replace(kiss_dir / "legacy" / "events.db", kiss_dir / "sorcar.db.events")
    os.replace(kiss_dir / "other" / "events.db", kiss_dir / "events.db")

    th._DB_PATH = kiss_dir / "history.db"
    session = th._load_chat_events_by_task_id(task_id)

    assert session is not None
    events = session["events"]
    assert isinstance(events, list)
    assert [event["text"] for event in events if event.get("type") == "text"] == ["its own"]
    assert_old_name_left_behind(kiss_dir / "sorcar.db.events", "events.db")
    (stale,) = [
        path
        for path in kiss_dir.glob("events.db.stale-*")
        if not path.name.endswith(("-wal", "-shm"))
    ]
    with closing(sqlite3.connect(stale)) as conn:
        assert conn.execute("SELECT event_json FROM events").fetchall() == [
            (json.dumps({"type": "text", "text": "another's"}),)
        ]


@posix_only("the rename leaves a link behind only where SQLite resolves it (not Windows)")
def test_a_process_of_the_old_version_keeps_writing_to_the_same_file(kiss_dir: Path) -> None:
    """Opened through the old name after the rename, SQLite shares the new file's WAL."""
    th._DB_PATH = kiss_dir / "history.db"
    th._add_task("new version")
    config.adopt_legacy_file(kiss_dir / "history.db", "sorcar.db")  # no-op: nothing legacy
    (kiss_dir / "sorcar.db").symlink_to("history.db")  # what the rename leaves behind

    old_version = sqlite3.connect(kiss_dir / "sorcar.db")
    old_version.execute(
        "INSERT INTO task_history (timestamp, task, chat_id) VALUES (1.0, 'old version', 'c')",
    )
    old_version.commit()
    assert (kiss_dir / "history.db-wal").exists()
    assert not (kiss_dir / "sorcar.db-wal").exists()
    old_version.close()
    rows = th._get_db().execute("SELECT task FROM task_history").fetchall()
    assert sorted(row["task"] for row in rows) == ["new version", "old version"]


def test_events_journalled_against_the_old_path_are_replayed(kiss_dir: Path) -> None:
    """The journals move with the database and their rows still name the active database."""
    th._DB_PATH = kiss_dir / "sorcar.db"
    task_id, _chat = th._add_task("journalled under the old name")
    th._journal_failed_events(
        [(task_id, json.dumps({"type": "result", "text": "kept"}), 1.0, str(th._DB_PATH))], 3,
    )
    th._journal_final_result(task_id, "<p>kept</p>")
    close_db()

    th._DB_PATH = kiss_dir / "history.db"
    th._get_db()  # the first open renames the database and its journals
    th._replay_failed_events()
    assert (kiss_dir / "history.db.final_results.jsonl").is_file()
    assert not (kiss_dir / "sorcar.db.failed_events.jsonl").exists()
    events = th._get_db().execute(
        "SELECT event_json FROM events WHERE task_id = ?", (task_id,),
    ).fetchall()
    assert [json.loads(row["event_json"])["text"] for row in events] == ["kept"]
    assert th._load_final_results(th._final_results_path(str(th._DB_PATH))) == {
        task_id: {"result": "<p>kept</p>", "success": None},
    }


def test_rows_journalled_against_an_unrelated_sorcar_db_are_dropped(kiss_dir: Path) -> None:
    """A sorcar.db still beside history.db is another database, not its former name."""
    th._DB_PATH = kiss_dir / "history.db"
    task_id, _chat = th._add_task("new version")
    close_db()
    other = sqlite3.connect(kiss_dir / "sorcar.db")  # e.g. created by an old version run later
    other.execute("CREATE TABLE t (x)")
    other.commit()
    other.close()
    (kiss_dir / "sorcar.db.failed_events.jsonl").write_text(json.dumps({
        "task_id": task_id, "event_json": json.dumps({"type": "result", "text": "stray"}),
        "timestamp": 1.0, "origin_db_path": str(kiss_dir / "sorcar.db"),
    }) + "\n")

    th._get_db()  # adopts the journal; the database itself stays, history.db exists
    th._replay_failed_events()
    assert (kiss_dir / "sorcar.db").is_file() and not (kiss_dir / "sorcar.db").is_symlink()
    assert not (kiss_dir / "history.db.failed_events.jsonl").exists()
    events = th._get_db().execute(
        "SELECT event_json FROM events WHERE task_id = ?", (task_id,),
    ).fetchall()
    assert events == []


def test_claimed_journal_snapshots_follow_the_database_and_keep_their_markers(
    kiss_dir: Path,
) -> None:
    """A replay interrupted before the upgrade resumes; one already committed is not repeated."""
    th._DB_PATH = kiss_dir / "sorcar.db"
    task_id, _chat = th._add_task("interrupted replay")
    claimed = f"sorcar.db.failed_events.jsonl.consumed-{1:020d}-{os.getpid()}-"
    pending, committed = claimed + "a" * 32, claimed + "b" * 32
    th._get_db().execute(
        "INSERT INTO replayed_journals (snapshot, timestamp) VALUES (?, 2.0)", (committed,),
    )
    th._get_db().commit()
    close_db()  # the replayer died after committing one snapshot and claiming the other
    for name, text in ((pending, "pending"), (committed, "twice")):
        (kiss_dir / name).write_text(json.dumps({
            "task_id": task_id, "event_json": json.dumps({"type": "result", "text": text}),
            "timestamp": 2.0, "origin_db_path": str(th._DB_PATH),
        }) + "\n")

    th._DB_PATH = kiss_dir / "history.db"
    th._get_db()
    assert not list(kiss_dir.glob("sorcar.db.failed_events.jsonl.consumed-*"))
    assert len(list(kiss_dir.glob("history.db.failed_events.jsonl.consumed-*"))) == 2
    # The rows name the old path on their own merits, not through the link
    # the rename leaves behind (there is none on Windows, and a user may
    # have deleted it).
    (kiss_dir / "sorcar.db").unlink(missing_ok=True)
    th._replay_failed_events()
    events = th._get_db().execute(
        "SELECT event_json FROM events WHERE task_id = ?", (task_id,),
    ).fetchall()
    assert [json.loads(row["event_json"])["text"] for row in events] == ["pending"]
    assert not list(kiss_dir.glob("*.failed_events.jsonl.consumed-*"))


def test_sidecars_move_before_the_main_file_and_keep_their_bytes(tmp_path: Path) -> None:
    """Every part of the trio is renamed; a missing sidecar is simply skipped."""
    (tmp_path / "old.db").write_bytes(b"main")
    (tmp_path / "old.db-wal").write_bytes(b"wal pages")
    config.adopt_legacy_file(tmp_path / "new.db", "old.db", ("-wal", "-shm", ""))
    assert (tmp_path / "new.db").read_bytes() == b"main"
    assert (tmp_path / "new.db-wal").read_bytes() == b"wal pages"
    assert not (tmp_path / "new.db-shm").exists()
    assert_old_name_left_behind(tmp_path / "old.db", "new.db")
    assert not (tmp_path / "old.db-wal").exists()


_FILE_OPS = frozenset({"replace", "link", "symlink", "unlink", "rename"})


class _PauseAfterEveryFileOperation:
    """A profile hook for the adopter's thread: after each file operation of
    :mod:`os` returns, hand the turn to the test and wait for it to be given back."""

    def __init__(self) -> None:
        self.paused = threading.Event()
        self.resume = threading.Event()
        self.cancelled = False
        self.operations: list[str] = []

    def __call__(self, frame: object, event: str, arg: object) -> None:
        if self.cancelled:
            return
        if event != "c_return" or getattr(arg, "__module__", None) not in ("posix", "nt", "os"):
            return
        name = getattr(arg, "__name__", "")
        if name not in _FILE_OPS:
            return
        self.operations.append(name)
        self.paused.set()
        # Cleared only here, after the wake-up: a cancel that sets it while
        # this thread is on its way to the wait is not lost.
        assert self.resume.wait(30), "the test never gave the turn back"
        self.resume.clear()


class _Adopter(threading.Thread):
    """Run the adoption with the pausing hook installed on this thread only."""

    def __init__(self, new: Path, hook: _PauseAfterEveryFileOperation) -> None:
        super().__init__(daemon=True)
        self.new = new
        self.hook = hook
        self.done = threading.Event()
        self.error: BaseException | None = None

    def run(self) -> None:
        sys.setprofile(self.hook)
        try:
            config.adopt_legacy_file(self.new, "old.db", ("-wal", "-shm", ""))
        except BaseException as e:  # noqa: BLE001 — reported by the test
            self.error = e
        finally:
            sys.setprofile(None)
            self.done.set()
            self.hook.paused.set()


def _drive_adoption(new: Path, on_pause: Callable[[str], None]) -> _Adopter:
    """Adopt ``old.db`` as *new*, calling *on_pause* at every file-operation boundary.

    *on_pause* gets the name of the operation that just returned.  Whatever
    happens, the adopter is let run to its end (a failure cancels the later
    pauses) and joined before this returns.

    Returns:
        The finished adopter, whose ``error`` holds what the adoption raised.
    """
    hook = _PauseAfterEveryFileOperation()
    adopter = _Adopter(new, hook)
    adopter.start()
    try:
        while True:
            assert hook.paused.wait(30), "the adopter neither paused nor finished"
            if adopter.done.is_set():
                break
            hook.paused.clear()
            on_pause(hook.operations[-1])
            hook.resume.set()
    finally:
        hook.cancelled = True
        hook.resume.set()
        adopter.join(30)
        assert not adopter.is_alive(), "the adopter did not finish"
    return adopter


def _read_only(path: Path) -> closing[sqlite3.Connection]:
    """A read-only connection to *path* itself (not where a link points), closed on exit."""
    return closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True))


def _rows_through(path: Path) -> list[str]:
    """What a connection opened on *path* right now reads, without creating a file."""
    with _read_only(path) as conn:
        return [row[0] for row in conn.execute("SELECT task FROM task_history")]


def _wal_writer(old: Path, row: str, exclusive: bool = False) -> sqlite3.Connection:
    """Open *old* in WAL mode with one committed *row*, the connection left open.

    A setup that fails closes the connection before the error propagates.
    """
    writer = sqlite3.connect(old)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        if exclusive:
            writer.execute("PRAGMA locking_mode=EXCLUSIVE")
        writer.execute("CREATE TABLE task_history (task TEXT)")
        writer.execute("INSERT INTO task_history VALUES (?)", (row,))
        writer.commit()
    except BaseException:
        writer.close()
        raise
    return writer


class _RollingWriter:
    """The old-version process that closes its connection after every operation and
    opens the old name again for the next one, committing a row each time."""

    def __init__(self, old: Path, exclusive: bool = False) -> None:
        self.old = old
        self.conn = _wal_writer(old, "before", exclusive)
        self.committed = ["before"]

    def roll(self, operation: str) -> None:
        """Close the last connection (a checkpoint: the sidecars go), commit through a new one.

        Args:
            operation: The adoption's file operation that just returned.
        """
        self.conn.close()
        self.conn = sqlite3.connect(self.old)
        row = f"after {operation} {len(self.committed)}"
        self.conn.execute("INSERT INTO task_history VALUES (?)", (row,))
        self.conn.commit()
        self.committed.append(row)


def _assert_adopted_with(tmp_path: Path, committed: list[str]) -> None:
    """``new.db`` is intact and holds *committed*; ``old.db`` links to it, without sidecars."""
    assert_old_name_left_behind(tmp_path / "old.db", "new.db")
    with _read_only(tmp_path / "new.db") as reader:
        assert reader.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert [row[0] for row in reader.execute("SELECT task FROM task_history")] == committed
    assert _rows_through(tmp_path / "old.db") == committed
    assert not (tmp_path / "old.db-wal").exists() and not (tmp_path / "old.db-shm").exists()


@posix_only("the old name stays usable for an old-version process only where it becomes a link")
def test_the_old_name_opens_a_consistent_database_at_every_step_of_the_adoption(
    tmp_path: Path,
) -> None:
    """An old-version process opens ``old.db`` at any moment of the adoption (the
    persistence layer opens a connection per operation).  At every file-operation
    boundary the old name must open a consistent database with its WAL pages, never
    a main file parted from its WAL (``disk I/O error``) or no file at all (which a
    writer would recreate empty, and the symlink could then not be left behind)."""
    old = tmp_path / "old.db"
    seen: list[tuple[str, list[str] | str]] = []

    def read_old_name(operation: str) -> None:
        try:
            seen.append((operation, _rows_through(old)))
        except sqlite3.Error as e:
            seen.append((operation, f"{type(e).__name__}: {e}"))

    # The row stays in old.db-wal: the writer is open, nothing checkpoints.
    with closing(_wal_writer(old, "in the wal")):
        assert (tmp_path / "old.db-wal").stat().st_size > 0
        adopter = _drive_adoption(tmp_path / "new.db", read_old_name)
    assert adopter.error is None, adopter.error
    assert seen, "no file operation was observed"
    assert all(rows == ["in the wal"] for _, rows in seen), seen
    assert_old_name_left_behind(old, "new.db")
    assert _rows_through(tmp_path / "new.db") == ["in the wal"]
    assert not (tmp_path / "old.db-wal").exists() and not (tmp_path / "old.db-shm").exists()


@posix_only("the old name stays usable for an old-version process only where it becomes a link")
def test_a_connection_rollover_at_any_step_of_the_adoption_loses_nothing(tmp_path: Path) -> None:
    """The old-version process closes its connection after every operation and opens
    the old name for the next.  At every file-operation boundary of the adoption its
    last connection closes -- which checkpoints the WAL and deletes the sidecars when
    nothing else holds them -- and a fresh one commits a row through the old name.
    The adopted database must hold every committed row and pass an integrity check:
    linking the WAL, the SHM and the main file one by one, with nothing keeping the
    sidecars in place, let such a rollover between two links start a fresh WAL under
    the old name, and the new name ended up with the old WAL beside the fresh SHM
    (``database disk image is malformed``), or with rows that only the unlinked WAL
    held."""
    writer = _RollingWriter(tmp_path / "old.db")
    try:
        adopter = _drive_adoption(tmp_path / "new.db", writer.roll)
    finally:
        writer.conn.close()
    assert adopter.error is None, adopter.error
    assert len(writer.committed) > 3, adopter.hook.operations
    _assert_adopted_with(tmp_path, writer.committed)


@posix_only("the old name stays usable for an old-version process only where it becomes a link")
def test_a_database_whose_wal_cannot_be_kept_in_place_is_adopted_later(tmp_path: Path) -> None:
    """The old-version process holds the database locked (``locking_mode=EXCLUSIVE``),
    so the connection that would keep its WAL in place cannot read it.  Linking on
    regardless, as if the file were no database, let the rollover of the previous
    test lose rows again.  The adoption must instead touch nothing and raise, so
    that the caller creates no empty database under the new name, and the next call,
    once the lock is gone, adopts the database with every committed row."""
    writer = _RollingWriter(tmp_path / "old.db", exclusive=True)
    try:
        adopter = _drive_adoption(tmp_path / "new.db", writer.roll)
    finally:
        writer.conn.close()  # the lock is gone: the next call adopts
    config.adopt_legacy_file(tmp_path / "new.db", "old.db", ("-wal", "-shm", ""))
    _assert_adopted_with(tmp_path, writer.committed)
    # The locked database was left as it was, and the caller was told so.
    assert adopter.hook.operations == [], adopter.hook.operations
    assert isinstance(adopter.error, sqlite3.OperationalError), adopter.error


def test_nothing_happens_without_a_legacy_file_or_with_both(tmp_path: Path) -> None:
    """No legacy file: no-op.  New name already present: the old file is left alone."""
    config.adopt_legacy_file(tmp_path / "new.db", "old.db")
    assert list(tmp_path.iterdir()) == []

    (tmp_path / "old.db").write_bytes(b"old")
    (tmp_path / "new.db").write_bytes(b"new")
    config.adopt_legacy_file(tmp_path / "new.db", "old.db")
    assert (tmp_path / "new.db").read_bytes() == b"new"
    assert (tmp_path / "old.db").read_bytes() == b"old"


_ADOPT_A_DATABASE = (
    "import sys; from pathlib import Path; from kiss.core import config; "
    "config.adopt_legacy_file(Path(sys.argv[1]), 'old.db', ('-wal', '-shm', ''),"
    " stale=config.is_pre_2026_04_db)"
)


@posix_only("a named pipe is made with mkfifo")
def test_a_named_pipe_under_either_name_is_no_database_and_is_not_waited_on(
    tmp_path: Path,
) -> None:
    """The web app's side of audit K1-11 (``legacy_task_db.py``): a pipe was opened like a
    database, under the rename lock, for a writer that never came."""
    adopt = [sys.executable, "-c", _ADOPT_A_DATABASE, str(tmp_path / "new.db")]
    os.mkfifo(tmp_path / "old.db")
    subprocess.run(adopt, check=True, timeout=30, env=source_pinned_env())
    assert [p.name for p in tmp_path.iterdir()] == ["old.db"]  # no lock taken, nothing renamed
    os.replace(tmp_path / "old.db", tmp_path / "new.db")
    (tmp_path / "old.db").write_bytes(b"old")
    subprocess.run(adopt, check=True, timeout=30, env=source_pinned_env())
    assert (tmp_path / "new.db").is_fifo() and (tmp_path / "old.db").read_bytes() == b"old"


def test_a_name_that_is_taken_is_neither_staged_over_nor_set_aside_over(tmp_path: Path) -> None:
    """The web app's side of audit K1-12: the adoption removed whatever was called
    ``<name>.link`` to stage its links there, and set the leftover aside over the backup an
    adoption of the same second had made."""
    files = {"new.db": b"leftover", "new.db-wal": b"old wal", "old.db": b"old"}
    files["old.db-shm"] = b"shm"
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)
    taken = [tmp_path / name for name in ("new.db.link", "new.db-shm.link", "old.db.link")]
    for path in taken:
        path.write_text("somebody's")

    def take_the_stale_wal_name(frame: Any, event: str, arg: object) -> None:
        """As the set-aside name is chosen, somebody else has its WAL's name."""
        if event != "call" or frame.f_code is not config._free_name.__code__:
            return
        path = frame.f_locals["path"]
        if path.name.startswith("new.db.stale-") and not path.name.endswith("+"):
            wal = path.with_name(path.name + "-wal")
            wal.write_text("somebody's")
            taken.append(wal)

    # ``bool``: whatever has the new name is the leftover.
    previous = sys.getprofile()
    sys.setprofile(take_the_stale_wal_name)
    try:
        config.adopt_legacy_file(tmp_path / "new.db", "old.db", ("-wal", "-shm", ""), stale=bool)
    finally:
        sys.setprofile(previous)
    assert len(taken) == 4, "the set-aside name was never chosen"
    [kept] = tmp_path.glob("new.db.stale-*Z+")
    assert kept.read_bytes() == b"leftover"
    assert kept.with_name(kept.name + "-wal").read_bytes() == b"old wal"
    assert [path.read_text() for path in taken] == ["somebody's"] * len(taken)
    assert (tmp_path / "new.db").read_bytes() == b"old"
    assert (tmp_path / "new.db-shm").read_bytes() == b"shm"
    assert not list(tmp_path.glob("*.link+"))  # the links it staged beside them are in place


@posix_only("links are staged only where the old name becomes one")
def test_the_links_an_attempt_that_died_left_staged_are_taken_up_again(tmp_path: Path) -> None:
    """They are this adoption's own, so they do not stay behind as a third name of the file."""
    (tmp_path / "old.db").write_bytes(b"old")
    os.link(tmp_path / "old.db", tmp_path / "new.db.link")
    os.symlink("new.db", tmp_path / "old.db.link")
    config.adopt_legacy_file(tmp_path / "new.db", "old.db")
    assert os.readlink(tmp_path / "old.db") == "new.db"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new.db", "new.db.rename.lock", "old.db"]


class _Reporting(threading.Thread):
    """A daemon thread running *target* that keeps what it raised for :meth:`check`."""

    def __init__(self, target: Callable[[], object]) -> None:
        super().__init__(daemon=True)
        self.step = target
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            self.step()
        except BaseException as e:  # noqa: BLE001 - re-raised by check()
            self.error = e

    def wait_ready(self, ready: threading.Event) -> None:
        """Wait at most 10 s for *ready*, which this thread sets; raise what it raised instead."""
        if not ready.wait(timeout=10):
            if self.error is not None:
                raise self.error
            raise AssertionError(f"{self.name} never got ready")

    def join_if_started(self) -> None:
        """Join this thread for at most 10 s, when it was started at all."""
        if self.ident is not None:
            self.join(timeout=10)

    def check(self) -> None:
        """Fail when the thread is still running or raised."""
        assert not self.is_alive(), f"{self.name} did not finish"
        if self.error is not None:
            raise self.error


def test_a_concurrent_process_that_renamed_first_wins(tmp_path: Path) -> None:
    """The second arrival finds the rename done under the lock and returns."""
    (tmp_path / "old.md").write_text("rule")
    lock_path = tmp_path / "new.md.rename.lock"
    lock_taken = threading.Event()
    release = threading.Event()

    def other_process() -> None:
        with exclusive_file_lock(lock_path):
            lock_taken.set()
            release.wait(timeout=10)
            (tmp_path / "old.md").rename(tmp_path / "new.md")

    other = _Reporting(other_process)
    adopter = _Reporting(partial(config.adopt_legacy_file, tmp_path / "new.md", "old.md"))
    try:
        other.start()
        other.wait_ready(lock_taken)
        adopter.start()
        # The adopter has seen the old file and polls the lock the other holds.
        assert wait_for(
            partial(waits_in, adopter, lock_exclusive.__code__, partial(probing, lock_path)),
        ), "the adopter never waited for the rename lock"
    finally:
        release.set()
        other.join_if_started()
        adopter.join_if_started()
    other.check()
    adopter.check()
    assert (tmp_path / "new.md").read_text() == "rule"
    # The other adopter left no link, and this one found nothing to do.
    assert not (tmp_path / "old.md").exists()


def test_a_wedged_adopter_is_waited_for_only_so_long(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A holder that never finishes its renames makes the adoption fail, not hang."""
    (tmp_path / "old.md").write_text("rule")
    lock_taken = threading.Event()
    release = threading.Event()

    def wedged_process() -> None:
        with exclusive_file_lock(tmp_path / "new.md.rename.lock"):
            lock_taken.set()
            release.wait(timeout=30)

    wedged = _Reporting(wedged_process)
    monkeypatch.setattr(config, "ADOPTION_LOCK_TIMEOUT", 0.5)
    try:
        wedged.start()
        wedged.wait_ready(lock_taken)
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            config.adopt_legacy_file(tmp_path / "new.md", "old.md")
        assert time.monotonic() - started < 10
        assert (tmp_path / "old.md").read_text() == "rule"  # nothing was moved
    finally:
        release.set()
        wedged.join_if_started()
    wedged.check()


#: ``task_history`` as the versions of March/April 2026 created it, when
#: the database was already called ``history.db``: integer ids, no
#: ``extra`` column yet (that came 2026-04-13), none of today's columns.
_MARCH_2026_SCHEMA = """
    CREATE TABLE task_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp REAL NOT NULL,
        task TEXT NOT NULL,
        has_events INTEGER DEFAULT 0,
        result TEXT DEFAULT '',
        chat_id TEXT DEFAULT ''
    );
    CREATE TABLE events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        task_id INTEGER NOT NULL REFERENCES task_history(id),
        seq INTEGER NOT NULL,
        event_json TEXT NOT NULL,
        timestamp REAL NOT NULL
    );
    INSERT INTO task_history (timestamp, task, has_events, chat_id)
        VALUES (1.0, 'from march 2026', 1, 'c1');
    INSERT INTO events (task_id, seq, event_json, timestamp)
        VALUES (1, 0, '{"type": "start"}', 1.0);
"""


def write_march_2026_history_db(path: Path) -> None:
    """Leave at *path* the ``history.db`` an install of March 2026 wrote."""
    conn = sqlite3.connect(path)
    conn.executescript(_MARCH_2026_SCHEMA)
    conn.commit()
    conn.close()


def test_a_history_db_abandoned_in_april_2026_does_not_hide_sorcar_db(kiss_dir: Path) -> None:
    """The real database is adopted even when its new name is taken by a pre-rename leftover.

    The database was ``history.db`` until 2026-04-24, when it became
    ``sorcar.db`` and the old file was left in place.  An install that
    old has both names when it upgrades to 2026.10.2: the stale
    ``history.db`` must not be taken for the current database (its
    schema cannot even be opened: ``no such column: parent_task_id``),
    so it is set aside and ``sorcar.db`` is renamed as usual.
    """
    th._DB_PATH = kiss_dir / "sorcar.db"
    th._add_task("the real history")
    (kiss_dir / "sorcar.db.final_results.jsonl").write_text("")
    close_db()
    write_march_2026_history_db(kiss_dir / "history.db")
    (kiss_dir / "history.db-wal").write_bytes(b"stale wal")

    th._DB_PATH = kiss_dir / "history.db"
    rows = th._get_db().execute("SELECT task FROM task_history").fetchall()
    assert [row["task"] for row in rows] == ["the real history"]
    assert_old_name_left_behind(kiss_dir / "sorcar.db", "history.db")
    assert_old_name_left_behind(
        kiss_dir / "sorcar.db.final_results.jsonl", "history.db.final_results.jsonl",
    )
    assert not (kiss_dir / "sorcar.db-wal").exists()
    # The leftover is kept, complete with its sidecar, under a name that says what it is.
    [stale_db] = [
        p for p in kiss_dir.iterdir()
        if p.name.startswith("history.db.stale-") and not p.name.endswith(("-wal", "-shm"))
    ]
    assert stale_db.with_name(stale_db.name + "-wal").read_bytes() == b"stale wal"
    stale = sqlite3.connect(stale_db)
    try:
        kept = stale.execute("SELECT task FROM task_history").fetchall()
    finally:
        stale.close()  # unclosed, it warned in whichever later test's collection freed it
    assert kept == [("from march 2026",)]


def wal_snapshot(path: Path, sql: str) -> dict[str, bytes]:
    """Run *sql* on the database at *path* in WAL mode; return its files' bytes before a checkpoint.

    Keyed by suffix (``""``, ``-wal``, ``-shm``): what a copy of the files takes while a
    connection still holds rows that only the WAL has.
    """
    con = sqlite3.connect(path)
    try:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA wal_autocheckpoint=0")
        con.executescript(sql)
        return {suffix: Path(f"{path}{suffix}").read_bytes() for suffix in ("", "-wal", "-shm")}
    finally:
        con.close()


@pytest.mark.parametrize("copied", [False, True])
def test_only_the_adoptees_own_wal_is_kept_under_the_new_name(
    kiss_dir: Path, tmp_path: Path, copied: bool,
) -> None:
    """Audit P185-1: the WAL of a deleted history.db was replayed over the adopted sorcar.db.

    A byte copy of sorcar.db's own WAL (what a Windows adoption that stopped after
    copying the sidecars leaves) is kept: the adoption carries on over it.  Not its SHM
    here: the connection that holds the legacy WAL open on POSIX rewrites sorcar.db-shm,
    so a copy of it is set aside, which costs nothing (SQLite rebuilds the index).
    """
    th._DB_PATH = kiss_dir / "sorcar.db"
    th._add_task("checkpointed")
    close_db()
    if copied:
        files = wal_snapshot(kiss_dir / "sorcar.db", "UPDATE task_history SET task = 'in wal'")
        for suffix, data in files.items():
            (kiss_dir / f"sorcar.db{suffix}").write_bytes(data)
    else:
        files = wal_snapshot(tmp_path / "foreign.db", "CREATE TABLE foreign_rows (x)")
        (kiss_dir / "history.db-shm").write_bytes(files["-shm"])
    (kiss_dir / "history.db-wal").write_bytes(files["-wal"])

    th._DB_PATH = kiss_dir / "history.db"
    rows = th._get_db().execute("SELECT task FROM task_history").fetchall()
    assert [row["task"] for row in rows] == ["in wal" if copied else "checkpointed"]
    kept = sorted(p for p in kiss_dir.iterdir() if ".stale-" in p.name)
    assert [p.name.rsplit("Z", 1)[1] for p in kept] == ([] if copied else ["-shm", "-wal"])
    if not copied:
        assert kept[1].read_bytes() == files["-wal"]
    assert_old_name_left_behind(kiss_dir / "sorcar.db", "history.db")


def test_a_current_history_db_is_never_set_aside(kiss_dir: Path) -> None:
    """Both names present and history.db current: sorcar.db is an unrelated file, left alone."""
    th._DB_PATH = kiss_dir / "history.db"
    th._add_task("current")
    close_db()
    th._DB_PATH = kiss_dir / "sorcar.db"
    th._add_task("written by a downgrade")
    close_db()

    th._DB_PATH = kiss_dir / "history.db"
    rows = th._get_db().execute("SELECT task FROM task_history").fetchall()
    assert [row["task"] for row in rows] == ["current"]
    assert not (kiss_dir / "sorcar.db").is_symlink()
    assert not [p for p in kiss_dir.iterdir() if ".stale-" in p.name]


def test_sorcar_db_linked_to_history_db_is_not_a_second_database(kiss_dir: Path) -> None:
    """After an adoption the old name is a link; the next open must not inspect it as a rival."""
    th._DB_PATH = kiss_dir / "sorcar.db"
    th._add_task("adopted")
    th._DB_PATH = kiss_dir / "history.db"
    assert [r["task"] for r in th._get_db().execute("SELECT task FROM task_history")] == [
        "adopted",
    ]
    close_db()
    assert [r["task"] for r in th._get_db().execute("SELECT task FROM task_history")] == [
        "adopted",
    ]
    assert not [p for p in kiss_dir.iterdir() if ".stale-" in p.name]


def test_a_history_db_from_march_2026_on_its_own_is_migrated(kiss_dir: Path) -> None:
    """Without a sorcar.db the leftover IS the history: it is ported to the current schema.

    Its ``task_history`` predates the ``extra`` column, which the
    migration used to require, so opening it failed on the first index
    over a column the table never had.
    """
    th._DB_PATH = kiss_dir / "history.db"
    write_march_2026_history_db(kiss_dir / "history.db")

    conn = th._get_db()
    rows = conn.execute("SELECT id, task, chat_id, parent_task_id FROM task_history").fetchall()
    assert len(rows) == 1
    assert rows[0]["task"] == "from march 2026"
    assert rows[0]["chat_id"] == "c1"
    assert rows[0]["parent_task_id"] == ""
    assert th._TASK_ID_RE.fullmatch(rows[0]["id"])
    events = conn.execute("SELECT task_id, event_json FROM events").fetchall()
    assert [(e["task_id"], e["event_json"]) for e in events] == [
        (rows[0]["id"], '{"type": "start"}'),
    ]
    th._add_task("after the migration")
    assert conn.execute("SELECT COUNT(*) FROM task_history").fetchone()[0] == 2


@posix_only("the lock is a flock and the rename leaves a link only where SQLite resolves it")
def test_whether_history_db_is_stale_is_decided_under_the_lock(tmp_path: Path) -> None:
    """A second adopter waits for the first instead of judging a file that is being moved.

    Judged outside the lock, a history.db that the first adopter is
    setting aside at that instant reads as unreadable, hence "not stale,
    nothing to do" -- and the second adopter would go on to create an
    empty history.db that the first then renames sorcar.db over.
    """
    write_march_2026_history_db(tmp_path / "history.db")
    (tmp_path / "sorcar.db").write_bytes(b"the real database")
    judged: list[Path] = []

    def stale(path: Path) -> bool:
        judged.append(path)
        return th.is_pre_2026_04_db(path)

    lock_taken = threading.Event()
    release = threading.Event()

    def first_adopter() -> None:
        with exclusive_file_lock(tmp_path / "history.db.rename.lock"):
            lock_taken.set()
            release.wait(timeout=10)
            (tmp_path / "history.db").rename(tmp_path / "history.db.stale-first")
            (tmp_path / "sorcar.db").rename(tmp_path / "history.db")
            os.symlink("history.db", tmp_path / "sorcar.db")

    first = _Reporting(first_adopter)
    second = _Reporting(partial(
        config.adopt_legacy_file,
        tmp_path / "history.db", "sorcar.db", ("-wal", "-shm", ""), stale=stale,
    ))
    lock_path = tmp_path / "history.db.rename.lock"
    try:
        first.start()
        first.wait_ready(lock_taken)
        second.start()
        assert wait_for(
            partial(waits_in, second, lock_exclusive.__code__, partial(probing, lock_path)),
        ), "the second adopter never waited for the rename lock"
        assert judged == []  # waiting for the lock without having judged the file outside it
    finally:
        release.set()
        first.join_if_started()
        second.join_if_started()
    first.check()
    second.check()
    assert judged == []  # under the lock, sorcar.db was already the link: nothing to judge
    assert (tmp_path / "history.db").read_bytes() == b"the real database"
    assert [p.name for p in tmp_path.iterdir() if ".stale-" in p.name] == ["history.db.stale-first"]


def test_sorcar_md_becomes_agents_md(kiss_dir: Path) -> None:
    """The standing instructions written to SORCAR.md are served from AGENTS.md."""
    (kiss_dir / "SORCAR.md").write_text("# User instructions\n\n- Always be brief\n")
    path = config.agents_md_path()
    assert path == kiss_dir / "AGENTS.md"
    assert path.read_text() == "# User instructions\n\n- Always be brief\n"
    assert_old_name_left_behind(kiss_dir / "SORCAR.md", "AGENTS.md")
    assert config.agents_md_path() == path
