# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The deploy scripts' database helpers on a database of two files and on one of a single file.

``running_tasks.py``, ``db_fingerprint.py`` and ``carry_over_tables.py``
are run the way ``scripts/sync-task-db.sh`` and ``rsorcar`` run them
(``python3 <script> ...``, and fed to ``python3 -`` as over ssh) on a
database the product wrote: ``history.db`` with its events in
``events.db``, and the same rows as the single file an earlier release,
a snapshot or a delta is.  The ``python3`` of the deploy scripts is the
first on ``PATH``, so the helpers are also run under the one the computer
comes with (:data:`SYSTEM_PYTHON3`), whose SQLite is not the tests' own.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import db_files
from kiss.scripts import carry_over_tables
from kiss.tests.agents.sorcar.test_events_split import _put_back_as_one_file, _task
from kiss.tests.conftest import is_root, posix_only
from kiss.tests.persistence_helpers import close_db
from kiss.tests.scripts.sync_task_db_sandbox import SYSTEM_PYTHON3, no_system_python3

_SCRIPTS = Path(carry_over_tables.__file__).parent
_NOT_A_DATABASE = b"SQLite format 3\x00" + b"\xff" * 100


@pytest.fixture
def hist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """The history file of an empty task database in a KISS home of the test's own."""
    close_db()
    kiss_dir = tmp_path / ".kiss"
    kiss_dir.mkdir()
    monkeypatch.setattr(th, "_KISS_DIR", kiss_dir)
    monkeypatch.setattr(th, "_DB_PATH", kiss_dir / "history.db")
    monkeypatch.setattr(th, "_owner_state", None)
    yield str(kiss_dir / "history.db")
    close_db()


@pytest.fixture
def computers_python3() -> str:
    """The ``python3`` this computer comes with; the test is skipped where it has none.

    A Mac's has Apple's SQLite, whose read-only connection does not make
    the ``-wal`` file that a WAL database is read through.
    """
    missing = no_system_python3()
    if missing:
        pytest.skip(missing)
    return SYSTEM_PYTHON3


def run_script(
    name: str, *args: str, piped: bool = False, python: str = sys.executable
) -> subprocess.CompletedProcess[str]:
    """Run a helper as the deploy scripts do: by its path, or *piped* into ``python3 -``."""
    command = [python, "-" if piped else str(_SCRIPTS / name), *args]
    with open(_SCRIPTS / name, encoding="utf-8") as source:
        return subprocess.run(
            command, stdin=source, capture_output=True, text=True, timeout=120, check=False
        )


def output(name: str, *args: str, piped: bool = False, python: str = sys.executable) -> str:
    """What the helper prints; it must succeed."""
    result = run_script(name, *args, piped=piped, python=python)
    assert result.returncode == 0, result.stderr
    return result.stdout


def _running_task(prompt: str) -> str:
    """Start a task through the product and give it an event; it does not end.  Its id."""
    task_id, _chat_id = th._add_task(prompt)
    th._append_chat_event({"type": "text", "text": prompt}, task_id=task_id)
    th._flush_chat_events()
    return task_id


def _archive_nobody_may_read(hist: str) -> list[Path]:
    """Put files that are no databases where the archive pair of *hist* is."""
    archive = Path(db_files.archive_db_path(hist))
    pair = [archive, Path(db_files.events_db_path(archive))]
    for path in pair:
        path.write_bytes(_NOT_A_DATABASE)
    return pair


def _events_per_task(hist: str) -> dict[str, int]:
    """How many events each task of the database at *hist* has, wherever its events are."""
    with closing(db_files.connect_read_only(hist)) as conn:
        return dict(conn.execute("SELECT task_id, count(*) FROM events GROUP BY task_id"))


def _copy_of_pair(hist: str, folder: Path, name: str = "history.db") -> str:
    """Copy the closed database at *hist*, both files, into *folder* as *name*; its history file."""
    folder.mkdir()
    copy = str(folder / name)
    files = {hist: copy, db_files.events_db_path(hist): db_files.events_db_path(copy)}
    for path, target in files.items():
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        shutil.copyfile(path, target)
    return copy


def _files(database: str) -> list[bytes]:
    """The bytes of the history file at *database* and of its events file."""
    return [Path(path).read_bytes() for path in (database, db_files.events_db_path(database))]


def _is_closed_wal_pair(database: str) -> bool:
    """Whether both files of *database* are WAL databases with no ``-wal`` file beside them."""
    pair = (database, db_files.events_db_path(database))
    return all(
        Path(path).read_bytes()[18:20] == b"\x02\x02" and not os.path.exists(path + "-wal")
        for path in pair
    )


def _count_model(database: str, count: int) -> None:
    """Record in the closed database at *database* that a model was chosen *count* times."""
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute("INSERT INTO model_usage(model, count) VALUES ('gpt-5.6-sol', ?)", (count,))


def _model_counts(database: str) -> list[tuple[str, int]]:
    """How often each model was chosen, by the database at *database*."""
    with closing(sqlite3.connect(database)) as conn:
        return conn.execute("SELECT model, count FROM model_usage").fetchall()


def _assert_running(hist: str, task_id: str) -> None:
    """Both questions ``running_tasks.py`` answers name *task_id* alone, its heartbeat fresh."""
    for mode in ((), ("--unfinished",)):
        count, row = output("running_tasks.py", hist, *mode).splitlines()
        assert (count, row.split()[0]) == ("1", task_id) and float(row.split()[1]) < 60, mode


def test_a_running_task_is_seen_by_its_heartbeat_in_both_layouts(hist: str, tmp_path: Path) -> None:
    """The newest event is read from ``events.db``, or from the single file that holds it."""
    th._save_task_extra({"endTs": int(time.time() * 1000)}, task_id=_task("finished", 2))
    live = _running_task("live")
    _assert_running(hist, live)
    assert output("running_tasks.py", hist, "300", piped=True).splitlines()[0] == "1"
    close_db()
    alone = _copy_of_pair(hist, tmp_path / "copy")
    _put_back_as_one_file(hist)
    _assert_running(hist, live)
    # The archive holds no running task and is not read; events nobody can read are no answer.
    events = Path(db_files.events_db_path(alone))
    pair = _archive_nobody_may_read(alone)
    assert output("running_tasks.py", alone).splitlines()[0] == "1"
    assert [path.read_bytes() for path in pair] == [_NOT_A_DATABASE] * 2
    events.write_bytes(_NOT_A_DATABASE)
    unreadable = run_script("running_tasks.py", alone)
    assert (unreadable.returncode, unreadable.stdout) == (1, "unknown\n")
    assert f"{events}: file is not a database" in unreadable.stderr
    # No events file: no heartbeat to go by, as in a database without the table; none is made.
    events.unlink()
    assert output("running_tasks.py", alone) == "0\n"
    assert output("running_tasks.py", alone, "--unfinished").split()[:2] == ["1", live]
    assert not events.exists()
    with closing(sqlite3.connect(events)) as conn:
        conn.execute("CREATE TABLE unrelated (x)")  # an events file without the table
    assert output("running_tasks.py", alone) == "0\n"


def test_the_fingerprint_is_the_same_line_in_both_layouts(hist: str, tmp_path: Path) -> None:
    """A snapshot (one file) and the live database (two) with the same rows compare equal."""
    first = _task("apple", 3)
    _task("banana", 2)
    before = output("db_fingerprint.py", hist)
    assert before.split()[0] == "2" and before.split()[3] == "5"
    th._append_chat_event({"type": "text", "text": "one more"}, task_id=first)
    th._flush_chat_events()
    two_files = output("db_fingerprint.py", hist)
    assert two_files != before and two_files.split()[3] == "6"
    assert output("db_fingerprint.py", hist, piped=True) == two_files
    close_db()
    alone = _copy_of_pair(hist, tmp_path / "copy")
    pair = _archive_nobody_may_read(hist)  # the fingerprint is of the live pair only
    assert output("db_fingerprint.py", hist) == two_files
    _put_back_as_one_file(hist)
    assert output("db_fingerprint.py", hist) == two_files
    assert [path.read_bytes() for path in pair] == [_NOT_A_DATABASE] * 2
    # Without its events file nothing can be said of the events: no line, and no file made.
    events = Path(db_files.events_db_path(alone))
    events.unlink()
    lost = run_script("db_fingerprint.py", alone)
    assert (lost.returncode, lost.stdout) == (1, "") and "no such table: events" in lost.stderr
    assert not events.exists()


def test_deletions_are_carried_out_in_the_events_file(hist: str, tmp_path: Path) -> None:
    """A deleted task loses its events where they are: ``events.db``, or the single file."""
    doomed = _task("doomed", 3)
    kept = _task("kept", 2)
    close_db()
    replacement = _copy_of_pair(hist, tmp_path / "replacement")
    with closing(sqlite3.connect(hist)) as conn, conn:
        conn.execute("INSERT INTO deleted_tasks VALUES (?, ?)", (doomed, time.time() + 60))
    one_file = _copy_of_pair(hist, tmp_path / "one file")
    _put_back_as_one_file(one_file)
    # What a replacement is given back is in the history file alone.
    assert not set(carry_over_tables.CARRIED_TABLES) & set(db_files.EVENT_TABLES)

    # The replaced database (two files, only read) hands its deletion to its replacement.
    carried = output("carry_over_tables.py", hist, replacement)
    assert carried.strip().endswith(", 1 deleted task(s) removed"), carried
    assert _events_per_task(replacement) == {kept: 2}
    assert _events_per_task(hist) == {doomed: 3, kept: 2}

    pair = _archive_nobody_may_read(hist)  # its tombstones are the web app's to carry out
    assert output("carry_over_tables.py", "--apply-deletions", hist) == "1\n"
    assert _events_per_task(hist) == {kept: 2}
    assert [path.read_bytes() for path in pair] == [_NOT_A_DATABASE] * 2
    assert output("carry_over_tables.py", "--apply-deletions", one_file, piped=True) == "1\n"
    assert _events_per_task(one_file) == {kept: 2}
    for database in (hist, replacement, one_file):
        with closing(sqlite3.connect(database)) as conn:
            assert conn.execute("SELECT id FROM task_history").fetchall() == [(kept,)]


@posix_only("a symbolic link to the history file")
def test_the_events_file_is_found_under_the_name_the_web_app_gives_it(
    hist: str, tmp_path: Path
) -> None:
    """``<name>.events`` for a name that is not ``history...``, beside the file a link leads to."""
    live = _running_task("live")
    close_db()
    with closing(sqlite3.connect(hist)) as conn, conn:
        conn.execute("INSERT INTO deleted_tasks VALUES (?, ?)", (live, time.time() + 60))
    legacy = _copy_of_pair(hist, tmp_path / "old name", "sorcar.db")
    events = Path(legacy + ".events")
    link = str(tmp_path / "history.db")  # no events file beside the link itself
    os.symlink(legacy, link)
    _assert_running(link, live)
    assert output("db_fingerprint.py", link).split()[3] == "1"
    # Events that cannot be read: nothing is deleted, rather than the task without them.
    readable = events.read_bytes()
    events.write_bytes(_NOT_A_DATABASE)
    refused = run_script("carry_over_tables.py", "--apply-deletions", link)
    assert (refused.returncode, refused.stdout) == (1, "") and refused.stderr
    events.write_bytes(readable)
    assert _events_per_task(legacy) == {live: 1}
    assert output("carry_over_tables.py", "--apply-deletions", link) == "1\n"
    assert _events_per_task(legacy) == {}
    # No events file: the task has no events to lose, and no file is made for them.
    lost = Path(db_files.events_db_path(hist))
    lost.unlink()
    assert output("carry_over_tables.py", "--apply-deletions", hist) == "1\n"
    assert not lost.exists()


def test_a_closed_history_is_read_by_the_python3_the_computer_comes_with(
    hist: str, tmp_path: Path, computers_python3: str
) -> None:
    """A history no program has open has no ``-wal``, and a Mac's SQLite makes none to read by."""
    th._save_task_extra({"endTs": int(time.time() * 1000)}, task_id=_task("finished", 2))
    live = _running_task("live")
    close_db()
    replacement = _copy_of_pair(hist, tmp_path / "replacement")
    _count_model(hist, 7)
    # A copy for each helper: the first to read one leaves the files the next would read it by.
    summed, asked, replaced = (
        _copy_of_pair(hist, tmp_path / name) for name in ("summed", "asked", "replaced")
    )
    before = _files(summed)
    assert all(map(_is_closed_wal_pair, (summed, asked, replaced)))

    line = output("db_fingerprint.py", summed, python=computers_python3)
    assert line.split()[0] == "2" and line == output("db_fingerprint.py", summed)
    count, row = output("running_tasks.py", asked, python=computers_python3).splitlines()
    assert (count, row.split()[0]) == ("1", live)
    carried = output("carry_over_tables.py", replaced, replacement, python=computers_python3)
    assert carried == "1 row(s) restored, 0 counter(s) raised\n"
    assert _model_counts(replacement) == [("gpt-5.6-sol", 7)]
    # Each was only read: its two files have the bytes they had.
    assert _files(summed) == _files(asked) == _files(replaced) == before


def test_rows_in_the_wal_of_a_history_held_open_are_read_by_the_computers_python3(
    hist: str, tmp_path: Path, computers_python3: str
) -> None:
    """While a program has the history open, its newest rows are in the ``-wal`` alone."""
    live = _running_task("live")
    for path in (hist, db_files.events_db_path(hist)):
        assert os.path.getsize(path + "-wal") > 0, path
    count, row = output("running_tasks.py", hist, python=computers_python3).splitlines()
    assert (count, row.split()[0]) == ("1", live)
    line = output("db_fingerprint.py", hist, python=computers_python3)
    assert line.split()[0] == "1" and line == output("db_fingerprint.py", hist)
    close_db()
    replacement = _copy_of_pair(hist, tmp_path / "replacement")
    with closing(sqlite3.connect(hist)) as holder:
        with holder:
            holder.execute("INSERT INTO model_usage(model, count) VALUES ('gpt-5.6-sol', 7)")
        assert os.path.getsize(hist + "-wal") > 0
        carried = output("carry_over_tables.py", hist, replacement, python=computers_python3)
    assert carried == "1 row(s) restored, 0 counter(s) raised\n"
    assert _model_counts(replacement) == [("gpt-5.6-sol", 7)]


@posix_only("a file that may not be read")
@pytest.mark.skipif(is_root(), reason="root reads a file that nobody may read")
def test_a_history_that_cannot_be_opened_is_an_error_and_not_an_empty_one(
    hist: str, tmp_path: Path, computers_python3: str
) -> None:
    """What cannot be opened may hold tasks and counters: no helper answers for it."""
    _running_task("live")
    close_db()
    replacement = _copy_of_pair(hist, tmp_path / "replacement")
    _count_model(hist, 7)
    os.chmod(hist, 0)
    try:
        for python in (sys.executable, computers_python3):
            carried = run_script("carry_over_tables.py", hist, replacement, python=python)
            assert (carried.returncode, carried.stdout) == (1, ""), python
            assert f"cannot read {hist}: unable to open database" in carried.stderr, python
            summed = run_script("db_fingerprint.py", hist, python=python)
            assert (summed.returncode, summed.stdout) == (1, "") and hist in summed.stderr, python
            asked = run_script("running_tasks.py", hist, python=python)
            assert (asked.returncode, asked.stdout) == (1, "unknown\n"), python
            assert f"running_tasks: {hist}: Permission denied" in asked.stderr, python
    finally:
        os.chmod(hist, 0o600)
    # Nor for one in a folder that may not be entered: something has the name.
    os.chmod(Path(hist).parent, 0)
    try:
        for python in (sys.executable, computers_python3):
            carried = run_script("carry_over_tables.py", hist, replacement, python=python)
            summed = run_script("db_fingerprint.py", hist, python=python)
            for answer in (carried, summed):
                assert (answer.returncode, answer.stdout) == (1, ""), python
                assert f"cannot read {hist}: Permission denied" in answer.stderr, python
            asked = run_script("running_tasks.py", hist, python=python)
            assert (asked.returncode, asked.stdout) == (1, "unknown\n"), python
            assert f"running_tasks: {hist}: Permission denied" in asked.stderr, python
    finally:
        os.chmod(Path(hist).parent, 0o700)
    # A damaged file is why it was replaced, and has nothing to carry over.  Its header still
    # says a WAL database without its ``-wal``, which the computer's python3 opens to write.
    intact = Path(hist).read_bytes()
    damaged = intact[:100] + b"\xff" * (len(intact) - 100)
    Path(hist).write_bytes(damaged)
    for python in (sys.executable, computers_python3):
        carried = run_script("carry_over_tables.py", hist, replacement, python=python)
        assert (carried.returncode, carried.stdout) == (
            0,
            "0 row(s) restored, 0 counter(s) raised\n",
        ), python
        assert f"carry_over_tables: {hist}: " in carried.stderr, python
        summed = run_script("db_fingerprint.py", hist, python=python)
        assert (summed.returncode, summed.stdout) == (1, ""), python
        asked = run_script("running_tasks.py", hist, python=python)
        assert (asked.returncode, asked.stdout) == (1, "unknown\n"), python
    assert Path(hist).read_bytes() == damaged
    assert _model_counts(replacement) == []


def test_a_locked_events_file_is_the_file_named_when_the_wait_ends(hist: str) -> None:
    """The history opens at once; it is the events file beside it that is waited on."""
    _running_task("live")
    close_db()
    events = db_files.events_db_path(hist)
    with closing(sqlite3.connect(events, isolation_level=None)) as holder:
        holder.execute("PRAGMA journal_mode=DELETE")  # a lock on such a file keeps readers out
        holder.execute("BEGIN EXCLUSIVE")
        asked = run_script("running_tasks.py", hist)
    assert (asked.returncode, asked.stdout) == (1, "unknown\n")
    # SQLite gives up on the lock as the wait for the files ends: either says which file.
    said = (f"running_tasks: {events}: not opened in 30 seconds", f"{events}: database is locked")
    assert any(reason in asked.stderr for reason in said), asked.stderr


@posix_only("a folder that may not be entered")
@pytest.mark.skipif(is_root(), reason="root enters a folder that nobody may enter")
def test_events_that_cannot_be_looked_at_are_not_a_database_without_events(
    hist: str, tmp_path: Path, computers_python3: str
) -> None:
    """An events file behind a link nobody can follow still holds that database's events."""
    _running_task("live")
    close_db()
    events = db_files.events_db_path(hist)
    vault = tmp_path / "vault"
    vault.mkdir()
    os.rename(events, vault / "events.db")
    os.symlink(vault / "events.db", events)
    os.chmod(vault, 0)
    try:
        for python in (sys.executable, computers_python3):
            summed = run_script("db_fingerprint.py", hist, python=python)
            deleted = run_script("carry_over_tables.py", "--apply-deletions", hist, python=python)
            for answer in (summed, deleted):
                assert (answer.returncode, answer.stdout) == (1, ""), python
                assert f"cannot read {events}: Permission denied" in answer.stderr, python
            asked = run_script("running_tasks.py", hist, python=python)
            assert (asked.returncode, asked.stdout) == (1, "unknown\n"), python
            assert f"running_tasks: {events}: Permission denied" in asked.stderr, python
    finally:
        os.chmod(vault, 0o700)
    # One that is no database is named too: the history beside it is not what is wrong.
    (vault / "events.db").write_bytes(_NOT_A_DATABASE)
    for python in (sys.executable, computers_python3):
        summed = run_script("db_fingerprint.py", hist, python=python)
        deleted = run_script("carry_over_tables.py", "--apply-deletions", hist, python=python)
        for answer in (summed, deleted):
            assert (answer.returncode, answer.stdout) == (1, ""), python
            assert f"{events}: file is not a database" in answer.stderr, python
