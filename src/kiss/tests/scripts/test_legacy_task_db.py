# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``src/kiss/scripts/legacy_task_db.py``: which file holds the history, and the rename.

Run as the deploy scripts run it -- a stdlib-only script fed to
``python3 -`` with the ``~/.kiss`` directory as its argument -- against
every arrangement of ``history.db`` and ``sorcar.db`` an upgrade can meet.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import db_files, history_archive
from kiss.core.file_lock import exclusive_file_lock, lock_exclusive, unlock
from kiss.scripts import legacy_task_db
from kiss.tests.agents.sorcar.test_history_archive import _make_chat, _old_chat, _paths
from kiss.tests.conftest import posix_only
from kiss.tests.core.test_legacy_file_names import _PauseAfterEveryFileOperation, wal_snapshot
from kiss.tests.persistence_helpers import close_db

_SCRIPT = Path(legacy_task_db.__file__)


def run_script(kiss_dir: Path | str, *args: str) -> subprocess.CompletedProcess[str]:
    """Pipe the script into ``python3 -`` the way ``rsorcar`` does over ssh; it must succeed."""
    with open(_SCRIPT, encoding="utf-8") as source:
        result = subprocess.run(
            [sys.executable, "-", str(kiss_dir), *args],
            stdin=source, capture_output=True, text=True, timeout=60,
        )
    assert result.returncode == 0, result.stderr
    return result


def start_script(kiss_dir: Path, *args: str) -> subprocess.Popen[str]:
    """Start the script fed the way :func:`run_script` feeds it, and leave it running."""
    with open(_SCRIPT, encoding="utf-8") as source:
        return subprocess.Popen(
            [sys.executable, "-", str(kiss_dir), *args],
            stdin=source, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )


# Runs the script read from stdin as ``python3 -`` would, and creates the file named by its
# first argument once the script's first probe of the rename lock found it held.
_SIGNAL_FIRST_WAIT = """
import sys
marker = sys.argv.pop(1)
def signal_first_wait(frame, event, arg):
    if event == "return" and frame.f_code.co_name == "_try_lock" and arg is False:
        sys.setprofile(None)
        open(marker, "x").close()
sys.setprofile(signal_first_wait)
exec(compile(sys.stdin.read(), "<stdin>", "exec"), {"__name__": "__main__"})
"""


def outcome(script: subprocess.Popen[str]) -> tuple[int, str, str]:
    """Wait (60 s at most) for *script* to end; return its exit status and what it printed."""
    out, err = script.communicate(timeout=60)
    return script.returncode, out, err


def _stop(script: subprocess.Popen[str]) -> None:
    """Kill *script* if it still runs and reap it."""
    script.kill()
    script.communicate(timeout=30)


@contextmanager
def scripts_waiting(
    kiss_dir: Path, *arg_lists: tuple[str, ...],
) -> Iterator[list[subprocess.Popen[str]]]:
    """Start the script once per *arg_lists* while the caller holds the rename lock.

    Fed the way :func:`run_script` feeds it.  Yields the processes once each has found
    the lock held (30 s at most); kills what is left of them.
    """
    with ExitStack() as stack:
        markers = []
        scripts = []
        for n, args in enumerate(arg_lists):
            markers.append(kiss_dir.parent / f"{kiss_dir.name}.waiting-{n}")
            with open(_SCRIPT, encoding="utf-8") as source:
                script = subprocess.Popen(
                    [sys.executable, "-c", _SIGNAL_FIRST_WAIT, str(markers[-1]),
                     str(kiss_dir), *args],
                    stdin=source, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
            stack.callback(_stop, script)
            scripts.append(script)
        deadline = time.monotonic() + 30
        while not all(marker.exists() for marker in markers):
            assert [script.poll() for script in scripts] == [None] * len(scripts)
            assert time.monotonic() < deadline, "a script never reached the rename lock"
            time.sleep(0.01)
        yield scripts


def write_db(path: Path, id_type: str) -> None:
    """Create a task database whose ``task_history.id`` has *id_type*."""
    con = sqlite3.connect(path)
    con.execute(f"CREATE TABLE task_history (id {id_type} PRIMARY KEY, task TEXT)")
    row_id = 1 if id_type == "INTEGER" else "a"
    con.execute("INSERT INTO task_history (id, task) VALUES (?, 'row')", (row_id,))
    con.commit()
    con.close()


def test_no_database_at_all(tmp_path: Path) -> None:
    assert run_script(tmp_path).stdout.strip() == "history.db"
    assert run_script(tmp_path, "adopt").stdout == ""
    assert list(tmp_path.iterdir()) == []


def test_only_sorcar_db_is_adopted(tmp_path: Path) -> None:
    write_db(tmp_path / "sorcar.db", "TEXT")
    (tmp_path / "sorcar.db-shm").write_bytes(b"shm")
    assert run_script(tmp_path).stdout.strip() == "sorcar.db"
    assert run_script(tmp_path, "adopt").stdout == "sorcar.db renamed to history.db\n"
    assert (tmp_path / "history.db-shm").read_bytes() == b"shm"
    assert run_script(tmp_path).stdout.strip() == "history.db"


def test_a_current_history_db_keeps_its_place(tmp_path: Path) -> None:
    """history.db with the current schema beside an unrelated sorcar.db: nothing moves."""
    write_db(tmp_path / "history.db", "TEXT")
    write_db(tmp_path / "sorcar.db", "INTEGER")
    assert run_script(tmp_path).stdout.strip() == "history.db"
    assert run_script(tmp_path, "adopt").stdout == ""
    assert not (tmp_path / "sorcar.db").is_symlink()


def test_a_history_db_from_spring_2026_is_set_aside(tmp_path: Path) -> None:
    write_db(tmp_path / "history.db", "INTEGER")
    (tmp_path / "history.db-wal").write_bytes(b"old wal")
    write_db(tmp_path / "sorcar.db", "TEXT")
    assert run_script(tmp_path).stdout.strip() == "sorcar.db"
    out = run_script(tmp_path, "adopt").stdout.splitlines()
    assert out[0].startswith(
        "history.db is a leftover from before 2026-04-24; kept as history.db.stale-"
    )
    assert out[1] == "sorcar.db renamed to history.db"
    kept = tmp_path / out[0].rsplit(" ", 1)[1]
    assert kept.with_name(kept.name + "-wal").read_bytes() == b"old wal"
    con = sqlite3.connect(tmp_path / "history.db")
    assert con.execute("SELECT id FROM task_history").fetchall() == [("a",)]
    con.close()
    assert not (tmp_path / "history.db-wal").exists()


def test_a_wal_whose_history_db_is_gone_is_set_aside(tmp_path: Path) -> None:
    """Audit P185-1: a stray ``history.db-wal`` stayed and SQLite replayed it over the adoptee.

    A byte copy of sorcar.db's own WAL (what a stopped Windows adoption leaves) is kept.
    """
    kiss_dir = tmp_path / "kiss"
    kiss_dir.mkdir()
    files = wal_snapshot(tmp_path / "foreign.db", "CREATE TABLE foreign_rows (x)")
    (kiss_dir / "history.db-wal").write_bytes(files["-wal"])
    write_db(kiss_dir / "sorcar.db", "TEXT")
    out = run_script(kiss_dir, "adopt").stdout.splitlines()
    assert out[0].startswith("history.db-wal is a leftover from before 2026-04-24; kept as ")
    assert out[1:] == ["sorcar.db renamed to history.db"]
    assert (kiss_dir / out[0].rsplit(" ", 1)[1]).read_bytes() == files["-wal"]
    con = sqlite3.connect(kiss_dir / "history.db")
    rows = con.execute("SELECT id FROM task_history").fetchall()
    con.close()
    assert rows == [("a",)]

    copy_dir = tmp_path / "copy"
    copy_dir.mkdir()
    write_db(copy_dir / "sorcar.db", "TEXT")
    own = wal_snapshot(copy_dir / "sorcar.db", "INSERT INTO task_history VALUES ('b', 'in wal')")
    for suffix, data in own.items():
        (copy_dir / f"sorcar.db{suffix}").write_bytes(data)
    (copy_dir / "history.db-wal").write_bytes(own["-wal"])
    assert run_script(copy_dir, "adopt").stdout.splitlines() == ["sorcar.db renamed to history.db"]
    con = sqlite3.connect(copy_dir / "history.db")
    rows = con.execute("SELECT id FROM task_history ORDER BY id").fetchall()
    con.close()
    assert rows == [("a",), ("b",)]


def test_a_wal_whose_events_db_is_gone_is_set_aside(tmp_path: Path) -> None:
    """Audit P185-1 for the files beside the database: a stray ``events.db-wal`` stayed and
    SQLite replayed it over the events file that took the name ``events.db``."""
    kiss_dir = tmp_path / "kiss"
    kiss_dir.mkdir()
    files = wal_snapshot(tmp_path / "foreign.db", "CREATE TABLE foreign_rows (x)")
    (kiss_dir / "events.db-wal").write_bytes(files["-wal"])
    write_db(kiss_dir / "sorcar.db", "TEXT")
    write_db(kiss_dir / "sorcar.db.events", "TEXT")
    out = run_script(kiss_dir, "adopt").stdout.splitlines()
    assert out[0].startswith("events.db-wal belongs to another database; kept as events.db.stale-")
    assert out[1:] == ["sorcar.db.events renamed to events.db", "sorcar.db renamed to history.db"]
    assert (kiss_dir / out[0].rsplit(" ", 1)[1]).read_bytes() == files["-wal"]
    for name in ("events.db", "history.db"):
        with closing(sqlite3.connect(kiss_dir / name)) as con:
            tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master")}
            rows = con.execute("SELECT id FROM task_history").fetchall()
        assert "foreign_rows" not in tables, name
        assert rows == [("a",)], name


def test_a_relative_directory_works(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``KISS_HOME=.kiss`` reaches the script as a relative path; the schema probe must cope."""
    write_db(tmp_path / "history.db", "INTEGER")
    write_db(tmp_path / "sorcar.db", "TEXT")
    monkeypatch.chdir(tmp_path.parent)
    assert run_script(tmp_path.name).stdout.strip() == "sorcar.db"
    assert run_script(tmp_path.name, "adopt").stdout.endswith("sorcar.db renamed to history.db\n")


@posix_only("the lock is the web app's flock, and the link exists only where SQLite resolves it")
def test_the_rename_waits_for_a_web_app_adopting_at_the_same_time(tmp_path: Path) -> None:
    """A web app holding the rename lock finishes first; the script then finds nothing to do.

    Without the lock the script, having judged history.db stale a moment
    earlier, would set aside the database the web app has just adopted.
    """
    write_db(tmp_path / "history.db", "INTEGER")
    write_db(tmp_path / "sorcar.db", "TEXT")
    with open(tmp_path / "history.db.rename.lock", "w") as web_app_lock:
        lock_exclusive(web_app_lock)
        with scripts_waiting(tmp_path, ("adopt",)) as (script,):
            # What the web app's adoption does under the lock it holds.
            os.replace(tmp_path / "history.db", tmp_path / "history.db.stale-by-the-web-app")
            os.replace(tmp_path / "sorcar.db", tmp_path / "history.db")
            os.symlink("history.db", tmp_path / "sorcar.db")
            unlock(web_app_lock)
            assert outcome(script) == (0, "", "")
    stale = [p for p in tmp_path.iterdir() if ".stale-" in p.name]
    assert len(stale) == 1, stale  # the web app's set-aside copy, and no second one
    con = sqlite3.connect(tmp_path / "history.db")
    assert con.execute("SELECT id FROM task_history").fetchall() == [("a",)]
    con.close()


def test_a_rename_lock_that_is_never_released_ends_the_wait(tmp_path: Path) -> None:
    """A holder that never lets go costs the script its timeout; ``flock`` waited for good."""
    with exclusive_file_lock(tmp_path / "history.db.rename.lock"):  # the web app, wedged
        with pytest.raises(TimeoutError, match="history.db.rename.lock still locked"):
            with legacy_task_db._rename_lock(tmp_path, timeout=0.2):
                pytest.fail("the lock was given to two holders")


def test_a_database_renamed_during_the_wait_is_found_under_its_new_name(tmp_path: Path) -> None:
    """Both forms saw ``sorcar.db`` and waited for the web app; they find that name gone.

    That is what an adoption leaves on Windows (plain renames, no link), done by hand
    here under the web app's lock: the lookup answers ``history.db``, the rename does
    nothing.  The lookup took no lock and answered ``sorcar.db`` on the spot.
    """
    write_db(tmp_path / "sorcar.db", "TEXT")
    with open(tmp_path / "history.db.rename.lock", "w") as web_app_lock:
        lock_exclusive(web_app_lock)
        with scripts_waiting(tmp_path, (), ("adopt",)) as scripts:
            os.replace(tmp_path / "sorcar.db", tmp_path / "history.db")
            unlock(web_app_lock)
            assert [outcome(script) for script in scripts] == [(0, "history.db\n", ""), (0, "", "")]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["history.db", "history.db.rename.lock"]


def _adopt_pausing(kiss_dir: Path, hook: _PauseAfterEveryFileOperation, done: list[object]) -> None:
    """Adopt on this thread with *hook* installed; leave the result or the error in *done*."""
    sys.setprofile(hook)
    try:
        done.append(legacy_task_db.adopt_legacy_db(kiss_dir))
    except BaseException as e:  # noqa: BLE001 - reported by the test
        done.append(e)
    finally:
        sys.setprofile(None)
        hook.paused.set()


def _resume_to_the_end(adopter: threading.Thread, hook: _PauseAfterEveryFileOperation) -> None:
    """Give the paused *adopter* the turn back until it is done (30 s at most)."""
    deadline = time.monotonic() + 30
    while adopter.is_alive() and time.monotonic() < deadline:
        hook.resume.set()
        adopter.join(0.05)
    assert not adopter.is_alive(), "the adoption did not finish in 30 s"


def test_a_lookup_and_a_second_rename_wait_for_the_rename_under_way(tmp_path: Path) -> None:
    """Whoever arrives while a rename is half done waits for it, then sees its result.

    The rename is paused right after it moved the leftover ``history.db`` aside, when
    no file has that name.  The lookup took no lock: it answered from that half-done
    state, and one that had seen the leftover a moment earlier died on it
    (``FileNotFoundError``).  On Windows the script took no lock at all, so a second
    rename ran beside the first and set the database the first had just renamed aside
    as the leftover.  (Windows locks through ``msvcrt``, which exists only there, so
    that branch cannot run here without a test double; the wait around it is the one
    the ``flock`` of this run goes through.)
    """
    write_db(tmp_path / "history.db", "INTEGER")
    write_db(tmp_path / "sorcar.db", "TEXT")
    hook = _PauseAfterEveryFileOperation()
    done: list[object] = []
    adopter = threading.Thread(target=_adopt_pausing, args=(tmp_path, hook, done), daemon=True)
    adopter.start()
    try:
        assert hook.paused.wait(30) and not done, done
        assert not (tmp_path / "history.db").exists()  # the leftover has just been moved aside
        with scripts_waiting(tmp_path, (), ("adopt",)) as scripts:
            _resume_to_the_end(adopter, hook)
            assert [outcome(script) for script in scripts] == [(0, "history.db\n", ""), (0, "", "")]
    finally:
        _resume_to_the_end(adopter, hook)
    assert isinstance(done[0], list) and done[0][1:] == ["sorcar.db renamed to history.db"], done
    assert len(list(tmp_path.glob("history.db.stale-*"))) == 1  # set aside once, by the first
    con = sqlite3.connect(tmp_path / "history.db")
    assert con.execute("SELECT id FROM task_history").fetchall() == [("a",)]
    con.close()


@posix_only("an old-version process keeps the old name only where it becomes a link")
def test_an_old_version_writer_loses_nothing_at_any_step_of_the_rename(tmp_path: Path) -> None:
    """An old-version web app opens ``sorcar.db`` per operation, at any moment of the rename.

    After every file operation of the adoption its last connection closes (a WAL
    checkpoint that deletes the sidecars unless something holds them) and a new
    one commits a row through the old name.  A plain rename left no file under
    that name for a moment: the writer created an empty one, the symlink could
    not be made, and the row was stranded in a second database.  (The Windows
    branch, a plain rename with no link, cannot run here.)
    """
    old = tmp_path / "sorcar.db"
    schema = "CREATE TABLE IF NOT EXISTS task_history (id TEXT PRIMARY KEY, task TEXT)"
    writer = sqlite3.connect(old)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute(schema)
    committed: list[str] = []
    hook = _PauseAfterEveryFileOperation()
    done: list[object] = []
    adopter = threading.Thread(target=_adopt_pausing, args=(tmp_path, hook, done), daemon=True)
    adopter.start()
    try:
        while True:
            assert hook.paused.wait(30), "the adoption neither paused nor finished"
            if done:
                break
            hook.paused.clear()
            writer.close()
            writer = sqlite3.connect(old)
            writer.execute(schema)  # what the web app does on every open
            committed.append(f"{len(committed)} after {hook.operations[-1]}")
            writer.execute("INSERT INTO task_history VALUES (?, 'row')", (committed[-1],))
            writer.commit()
            hook.resume.set()
    finally:
        writer.close()
        _resume_to_the_end(adopter, hook)
    assert done == [["sorcar.db renamed to history.db"]] and len(committed) > 3, (done, committed)
    assert os.readlink(old) == "history.db"
    for name in ("history.db", "sorcar.db"):
        with closing(sqlite3.connect(tmp_path / name)) as reader:
            assert reader.execute("PRAGMA integrity_check").fetchone() == ("ok",)
            rows = reader.execute("SELECT id FROM task_history ORDER BY rowid").fetchall()
        assert [row[0] for row in rows] == committed, name
    assert not list(tmp_path.glob("sorcar.db-*")) and not list(tmp_path.glob("*.link"))


@posix_only("two hard links are what an adoption that died half-way leaves behind")
def test_a_rename_that_stopped_before_the_link_is_finished(tmp_path: Path) -> None:
    """Both names hard links of one file: the old one has yet to become the symlink."""
    write_db(tmp_path / "sorcar.db", "TEXT")
    os.link(tmp_path / "sorcar.db", tmp_path / "history.db")
    assert run_script(tmp_path).stdout.strip() == "sorcar.db"
    assert run_script(tmp_path, "adopt").stdout == "sorcar.db renamed to history.db\n"
    assert os.readlink(tmp_path / "sorcar.db") == "history.db"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "history.db", "history.db.rename.lock", "sorcar.db",
    ]


@posix_only("a WAL is kept in place only where the old name becomes a link")
def test_a_sorcar_db_that_sqlite_cannot_read_keeps_its_name(tmp_path: Path) -> None:
    """No connection can keep its WAL in place, so nothing is renamed; no database, no WAL."""
    old = tmp_path / "sorcar.db"
    old.write_bytes(b"SQLite format 3\x00" + b"\xff" * 100)
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), str(tmp_path), "adopt"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 1 and "sqlite3." in result.stderr, result.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["history.db.rename.lock", "sorcar.db"]
    old.write_bytes(b"not sqlite")
    assert run_script(tmp_path, "adopt").stdout == "sorcar.db renamed to history.db\n"
    assert (tmp_path / "history.db").read_bytes() == b"not sqlite" and old.is_symlink()


@posix_only("a file mode keeps its owner out only on POSIX")
def test_a_sorcar_db_this_user_cannot_read_is_renamed_unkept(tmp_path: Path) -> None:
    """No header to look at and no WAL this user could keep: renamed, as the web app does."""
    old = tmp_path / "sorcar.db"
    write_db(old, "TEXT")
    old.chmod(0)
    assert run_script(tmp_path, "adopt").stdout == "sorcar.db renamed to history.db\n"
    assert old.is_symlink() and (tmp_path / "history.db").stat().st_mode & 0o777 == 0


@posix_only("the link the rename leaves behind exists only where SQLite resolves it")
def test_the_link_left_behind_is_not_a_second_database(tmp_path: Path) -> None:
    write_db(tmp_path / "history.db", "INTEGER")  # the deploy scripts' simplified schema
    os.symlink("history.db", tmp_path / "sorcar.db")
    assert run_script(tmp_path).stdout.strip() == "history.db"
    assert run_script(tmp_path, "adopt").stdout == ""


def test_a_file_that_is_not_a_database_is_left_alone(tmp_path: Path) -> None:
    (tmp_path / "history.db").write_bytes(b"not sqlite")
    write_db(tmp_path / "sorcar.db", "TEXT")
    assert legacy_task_db.is_pre_2026_04_db(tmp_path / "history.db") is False
    assert run_script(tmp_path).stdout.strip() == "history.db"


@posix_only("a named pipe is made with mkfifo")
def test_a_named_pipe_under_either_name_is_no_database_and_is_not_waited_on(
    tmp_path: Path,
) -> None:
    """Audit K1-11: a pipe was opened like a database, for a writer that never came.

    Under the rename lock, which the web app then waited for in turn; once a writer
    did come, the pipe was renamed to ``history.db``.
    """
    os.mkfifo(tmp_path / "sorcar.db")
    assert run_script(tmp_path).stdout.strip() == "history.db"
    assert run_script(tmp_path, "adopt").stdout == ""
    assert [p.name for p in tmp_path.iterdir()] == ["sorcar.db"]  # no lock taken, nothing renamed
    os.replace(tmp_path / "sorcar.db", tmp_path / "history.db")
    write_db(tmp_path / "sorcar.db", "TEXT")
    assert legacy_task_db.is_pre_2026_04_db(tmp_path / "history.db") is False
    assert run_script(tmp_path).stdout.strip() == "history.db"
    assert run_script(tmp_path, "adopt").stdout == ""
    assert (tmp_path / "history.db").is_fifo() and not (tmp_path / "sorcar.db").is_symlink()


def test_a_name_that_is_taken_is_neither_staged_over_nor_set_aside_over(tmp_path: Path) -> None:
    """Audit K1-12: the rename removed whatever was called ``<name>.link`` to stage its links
    there, and set the leftover aside over the backup an adoption of the same second had made."""
    write_db(tmp_path / "history.db", "INTEGER")
    (tmp_path / "history.db-wal").write_bytes(b"old wal")
    write_db(tmp_path / "sorcar.db", "TEXT")
    (tmp_path / "sorcar.db-shm").write_bytes(b"shm")
    names = ("history.db.link", "history.db-shm.link", "sorcar.db.link")
    taken = [tmp_path / name for name in names]
    now = time.time()
    for ahead in range(60):  # every second the rename can run in; only the WAL's name is taken
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now + ahead))
        taken.append(tmp_path / f"history.db.stale-{stamp}-wal")
    for path in taken:
        path.write_text("somebody's")
    out = run_script(tmp_path, "adopt").stdout.splitlines()
    assert out[1:] == ["sorcar.db renamed to history.db"], out
    kept = tmp_path / out[0].rsplit(" ", 1)[1]
    assert kept.name.endswith("Z+") and legacy_task_db.is_pre_2026_04_db(kept)
    assert kept.with_name(kept.name + "-wal").read_bytes() == b"old wal"
    assert [path.read_text() for path in taken] == ["somebody's"] * len(taken)
    assert not legacy_task_db.is_pre_2026_04_db(tmp_path / "history.db")
    assert (tmp_path / "history.db-shm").read_bytes() == b"shm"
    assert not list(tmp_path.glob("*.link+"))  # the links it staged beside them are in place


@posix_only("links are staged only where the old name becomes one")
def test_the_links_an_attempt_that_died_left_staged_are_taken_up_again(tmp_path: Path) -> None:
    """They are this rename's own, so they do not stay behind as a third name of the database."""
    write_db(tmp_path / "sorcar.db", "TEXT")
    os.link(tmp_path / "sorcar.db", tmp_path / "history.db.link")
    os.symlink("history.db", tmp_path / "sorcar.db.link")
    assert run_script(tmp_path, "adopt").stdout == "sorcar.db renamed to history.db\n"
    assert os.readlink(tmp_path / "sorcar.db") == "history.db"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "history.db", "history.db.rename.lock", "sorcar.db",
    ]


@pytest.fixture
def kiss_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A KISS home of the test's own, where the product keeps its task database."""
    close_db()
    monkeypatch.setattr(th, "_KISS_DIR", tmp_path)
    monkeypatch.setattr(th, "_DB_PATH", tmp_path / "history.db")
    monkeypatch.setattr(th, "_owner_state", None)
    yield tmp_path
    close_db()


@posix_only("the old names stay behind as links only where SQLite resolves them")
def test_the_events_file_and_the_archive_are_renamed_with_the_database(kiss_home: Path) -> None:
    """The four files of a database the product wrote follow it, and the product reads them all.

    Renamed with ``sorcar.db`` alone, the database lost its events and its archive: the
    web app adopts those only together with a ``sorcar.db`` it renames itself.  The
    leftover ``history.db`` is set aside alone: the files beside it are not its.
    """
    _chat, (archived,) = _old_chat("ancient apple", 1, 2)
    _chat, (live,) = _make_chat("fresh banana", 1, 3)
    history_archive.run()
    close_db()
    legacy = str(kiss_home / "sorcar.db")
    old = db_files.archive_db_path(legacy)
    former = (legacy, db_files.events_db_path(legacy), old, db_files.events_db_path(old))
    names = dict(zip(_paths(kiss_home), former, strict=True))
    for current, name in names.items():
        for suffix in ("-wal", "-shm", ""):
            if os.path.exists(current + suffix):
                os.replace(current + suffix, name + suffix)
    write_db(kiss_home / "history.db", "INTEGER")
    out = run_script(kiss_home, "adopt").stdout.splitlines()
    assert out[:3] == [
        "sorcar.old.db.events renamed to events.old.db",
        "sorcar.old.db renamed to history.old.db",
        "sorcar.db.events renamed to events.db",
    ]
    assert out[3].startswith("history.db is a leftover") and out[4:] == [
        "sorcar.db renamed to history.db"
    ]
    assert [p.name for p in kiss_home.glob("*.stale-*")] == [out[3].rsplit(" ", 1)[1]]
    assert [os.readlink(name) for name in names.values()] == [
        os.path.basename(current) for current in names
    ]
    assert run_script(kiss_home, "adopt").stdout == ""
    session = th._load_chat_events_by_task_id(live)
    events = session["events"] if session else None
    assert isinstance(events, list) and len(events) == 3
    found = th._load_history(query="ancient")
    assert [(entry["id"], bool(entry.get("archived"))) for entry in found] == [(archived, True)]


@posix_only("the old names stay behind as links only where SQLite resolves them")
def test_a_file_beside_sorcar_db_is_not_renamed_over_one_that_has_its_new_name(
    tmp_path: Path,
) -> None:
    """``events.db`` is another database's: it is set aside with its WAL, then the name is given.

    Left where it was, the renamed database showed that file's events and its own stayed
    under the old name.  Nothing is set aside for a file that cannot be renamed now.
    """
    write_db(tmp_path / "sorcar.db", "TEXT")
    texts = {
        "sorcar.db.events": "SQLite format 3\x00, and nothing SQLite can read",
        "events.db": "somebody's",
        "events.db-wal": "somebody's wal",
        "sorcar.old.db": "its archive",
        "sorcar.old.db-wal": "its wal",
    }
    for name, text in texts.items():
        (tmp_path / name).write_text(text)
    status, out, err = outcome(start_script(tmp_path, "adopt"))
    assert (status, out) == (1, "") and "sqlite3.DatabaseError" in err
    assert (tmp_path / "events.db").read_text() == "somebody's"
    assert not list(tmp_path.glob("*.stale-*")) and not (tmp_path / "history.db").exists()
    (tmp_path / "sorcar.db.events").write_text("its events")
    lines = run_script(tmp_path, "adopt").stdout.splitlines()
    kept = lines[0].rsplit(" ", 1)[1]
    # The archive was renamed by the run that stopped at the events file.
    assert kept.startswith("events.db.stale-") and lines == [
        f"events.db belongs to another database; kept as {kept}",
        "sorcar.db.events renamed to events.db",
        "sorcar.db renamed to history.db",
    ]
    assert run_script(tmp_path, "adopt").stdout == ""
    # A lock file only where there was a file to rename; the old WAL name is gone.
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "events.db", "events.db.rename.lock", kept, f"{kept}-wal",
        "history.db", "history.db.rename.lock",
        "history.old.db", "history.old.db-wal", "history.old.db.rename.lock",
        "sorcar.db", "sorcar.db.events", "sorcar.old.db",
    ]
    after = {
        "events.db": "its events",
        kept: "somebody's",
        f"{kept}-wal": "somebody's wal",
        "history.old.db": "its archive",
        "history.old.db-wal": "its wal",
    }
    assert {name: (tmp_path / name).read_text() for name in after} == after
    assert os.readlink(tmp_path / "sorcar.old.db") == "history.old.db"
    assert os.readlink(tmp_path / "sorcar.db.events") == "events.db"


@posix_only("the lock is the web app's flock, and the link exists only where SQLite resolves it")
@pytest.mark.parametrize("link", [True, False])
def test_a_file_the_web_app_is_renaming_at_the_same_time_is_left_to_it(
    tmp_path: Path, link: bool
) -> None:
    """The web app renames ``sorcar.db.events`` under that file's lock; the script waits for it.

    The file then has its new name, with or without a link under the old one, and is not
    taken for another database's.
    """
    write_db(tmp_path / "sorcar.db", "TEXT")
    (tmp_path / "sorcar.db.events").write_text("its events")
    with open(tmp_path / "events.db.rename.lock", "w") as web_app_lock:
        lock_exclusive(web_app_lock)
        with scripts_waiting(tmp_path, ("adopt",)) as (script,):
            # What the web app's adoption does under the lock it holds.
            os.replace(tmp_path / "sorcar.db.events", tmp_path / "events.db")
            if link:
                os.symlink("events.db", tmp_path / "sorcar.db.events")
            unlock(web_app_lock)
            assert outcome(script) == (0, "sorcar.db renamed to history.db\n", "")
    assert (tmp_path / "events.db").read_text() == "its events"
    assert not list(tmp_path.glob("*.stale-*"))


@posix_only("a link under the old name")
def test_files_beside_a_sorcar_db_that_is_a_link_keep_their_names(tmp_path: Path) -> None:
    """The link stands for a database elsewhere, whose files are beside it there."""
    (tmp_path / "elsewhere").mkdir()
    write_db(tmp_path / "elsewhere" / "db", "TEXT")
    os.symlink("elsewhere/db", tmp_path / "sorcar.db")
    (tmp_path / "sorcar.db.events").write_text("another database's")
    assert run_script(tmp_path, "adopt").stdout == "sorcar.db renamed to history.db\n"
    assert not (tmp_path / "events.db").exists()
    assert not (tmp_path / "sorcar.db.events").is_symlink()


@posix_only("a link to a directory")
def test_a_directory_named_through_a_link_and_its_parent_is_the_one_read(tmp_path: Path) -> None:
    """``link/..`` is the parent of where the link leads, not the directory the link is in."""
    (tmp_path / "sub" / "child").mkdir(parents=True)
    os.symlink(tmp_path / "sub" / "child", tmp_path / "link")
    write_db(tmp_path / "history.db", "TEXT")  # beside the link: not in the directory named
    write_db(tmp_path / "sub" / "history.db", "INTEGER")
    write_db(tmp_path / "sub" / "sorcar.db", "TEXT")
    assert run_script(f"{tmp_path}/link/..").stdout.strip() == "sorcar.db"


@pytest.mark.parametrize("args", [(), ("a", "b", "c"), ("x", "drop")])
def test_usage_errors(tmp_path: Path, args: tuple[str, ...]) -> None:
    result = subprocess.run(
        [sys.executable, str(_SCRIPT), *args], capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 2
    assert result.stderr.strip() == "usage: legacy_task_db.py KISS_DIR [adopt]"
