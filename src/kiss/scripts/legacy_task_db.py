#!/usr/bin/env python3
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Give the task database of a ``~/.kiss`` directory its current name.

The database has been ``history.db`` since version 2026.10.2; it was
``sorcar.db`` from 2026-04-24 until then -- and ``history.db`` once
before, until 2026-04-24, when the rename to ``sorcar.db`` left the old
file where it was.  An install from the spring of 2026 therefore holds
BOTH names, and the leftover under the new one is not the database: it
has the schema of that time (integer task ids, none of today's columns),
which the current version cannot even open (``no such column:
parent_task_id``), while every task since lives in ``sorcar.db``.

The leftover is told apart by that schema: ``task_history.id`` is an
``INTEGER``, which no version since the UUID migration of 2026-06-28
writes, so a ``sorcar.db`` next to it is always the newer database.

Usage:
    python3 legacy_task_db.py KISS_DIR
        Print the name of the file that holds the history: ``sorcar.db``
        when it is still under the old name (``history.db`` absent, such
        a leftover, or a rename that stopped half-way), ``history.db``
        otherwise.
    python3 legacy_task_db.py KISS_DIR adopt
        Rename ``sorcar.db`` to ``history.db`` when the first form would
        print ``sorcar.db``: a leftover ``history.db`` is first moved
        out of the way to ``history.db.stale-<UTC time>`` (kept, with
        its ``-wal``/``-shm`` sidecars, never deleted, and never put
        over a file that has one of those names already), the sidecars of
        ``sorcar.db`` are given their new names before the file itself,
        and the old name is swapped for a symlink to the new one, so
        that a web app still running the previous version finds its
        database there at every moment and keeps writing to the same file.
        What ``sorcar.db`` keeps beside it is renamed the same way, before
        the database: its events file (``sorcar.db.events`` becomes
        ``events.db``) and its archive (``sorcar.old.db`` with
        ``sorcar.old.db.events`` become ``history.old.db`` with
        ``events.old.db``).  Another file that has one of those new
        names already is not this database's, whose files are all under
        the old name: it is moved out of the way first, like the
        leftover, to ``<name>.stale-<UTC time>`` -- left there, the
        database would show that file's events as its own.  The
        leftover ``history.db`` is moved out of the way alone: it was
        last written when a database was one file without an archive, so
        what has those names is not its.
        Prints one line per rename; nothing when there was nothing to do.

It is stdlib-only and self-contained so that it can be piped straight
into a remote ``python3`` over ssh.  The persistence layer
(``kiss.agents.sorcar.persistence._adopt_legacy_db_name``) does the same
adoption, under a lock, through ``kiss.core.config.adopt_legacy_file``;
both forms above take that lock (``history.db.rename.lock``) whenever
there is a ``sorcar.db``, so neither sees a rename half done.
"""

from __future__ import annotations

import filecmp
import os
import shutil
import sqlite3
import sys
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover — Windows has no fcntl (and gets no symlink either)
    fcntl = None  # type: ignore[assignment]
try:
    import msvcrt  # type: ignore[import-not-found]
except ImportError:  # POSIX has no msvcrt
    msvcrt = None  # type: ignore[assignment]

CURRENT_NAME = "history.db"
LEGACY_NAME = "sorcar.db"
SIDECARS = ("-wal", "-shm", "")
# What a database keeps beside it -- the archive, and the events file of each -- under
# its current name and under the legacy one (``kiss.agents.sorcar.db_files`` names
# them), in the order they are renamed.
COMPANIONS = (
    ("events.old.db", "sorcar.old.db.events"),
    ("history.old.db", "sorcar.old.db"),
    ("events.db", "sorcar.db.events"),
)


def _opened(uri: str) -> sqlite3.Connection:
    """Connect by the ``file:`` URI *uri* and read the database, which opens its files."""
    connection = sqlite3.connect(uri, uri=True)
    try:
        connection.execute("PRAGMA schema_version").fetchone()
    except sqlite3.Error:
        connection.close()
        raise
    return connection


def _lacks_its_wal(path: str) -> bool:
    """Tell whether *path* is a WAL database with no ``-wal`` file and no journal to roll back."""
    path = os.path.realpath(path)  # SQLite keeps both beside the file a link leads to
    try:
        with open(path, "rb") as file:
            header = file.read(20)
    except OSError:
        return False
    return header[18:] == b"\x02\x02" and not (
        os.path.lexists(path + "-wal") or os.path.lexists(path + "-journal")
    )


def _connect_read_only(path: Path) -> sqlite3.Connection:
    """Open the database file *path* read-only and read it, which opens its WAL.

    SQLite reads a WAL database through its ``-wal`` file, and a read-only
    connection creates an empty one where there is none: the last program
    to close the database deleted it.  The SQLite of the ``python3`` a Mac
    comes with does not, and cannot open such a database ("unable to open
    database file"), which says nothing about the database.  There a
    connection that may write reads once, which has SQLite create the file,
    and is closed once the read-only one is open beside it.  It runs
    nothing else and is not the last to close, so it folds no ``-wal`` in
    and deletes none; and it is opened only where there is no ``-wal``
    whose rows it could move and no journal it could roll back.  Same
    helper as ``connect_read_only`` of ``scripts/sync-task-db.sh``.

    Raises:
        sqlite3.DatabaseError: The file is no database, or a damaged one.
        sqlite3.OperationalError: It cannot be opened or read now (it is
            locked, say).
    """
    uri = path.absolute().as_uri()  # not abspath(): "link/.." is not beside the link
    try:
        return _opened(uri + "?mode=ro")
    except sqlite3.OperationalError:
        if not _lacks_its_wal(str(path)):
            raise
    # Only with a SQLite whose read-only connection creates no ``-wal`` (a Mac's own
    # python3); the sync suites run this file under it (test_sync_task_db_both_ways.py).
    creator = _opened(uri + "?mode=rw")  # pragma: no cover
    try:  # pragma: no cover
        return _opened(uri + "?mode=ro")
    finally:  # pragma: no cover
        creator.close()


def is_pre_2026_04_db(path: Path) -> bool:
    """Tell whether the database at *path* was last written before 2026-04-24.

    Same probe as :func:`kiss.core.config.is_pre_2026_04_db`, repeated
    here because this file is piped standalone into a remote ``python3 -``
    and cannot import the package.

    Args:
        path: The database file to inspect; it is opened read-only.

    Returns:
        True for the pre-rename schema (``task_history.id`` is an
        ``INTEGER``); False for the current schema, for a file without a
        ``task_history`` table, and for one SQLite cannot read (left as
        it is: nothing is set aside on a guess).  What is no regular file
        is not opened to find out: SQLite waits on a named pipe for a
        writer that never comes.
    """
    if not os.path.isfile(path):
        return False
    try:
        with closing(_connect_read_only(path)) as conn:
            cols = {
                r[1]: (r[2] or "").upper()
                for r in conn.execute("PRAGMA table_info(task_history)").fetchall()
            }
    except sqlite3.Error:
        return False
    return cols.get("id") == "INTEGER"


def live_db_name(kiss_dir: Path) -> str:
    """Return the name of the file in *kiss_dir* that holds the task history.

    ``sorcar.db`` when the database is still under its pre-2026.10.2
    name -- ``history.db`` is absent, is a leftover from before
    2026-04-24 (:func:`is_pre_2026_04_db`), or is still a hard link of
    ``sorcar.db`` (an adoption that stopped before it left the symlink
    behind) -- and ``history.db`` otherwise, including when ``sorcar.db``
    is the symlink an earlier adoption left behind, or is no regular
    file (a directory, a named pipe: no database, and nothing to rename).

    Decided under the rename lock, as the adoption is: a rename under way
    moves ``history.db`` aside before ``sorcar.db`` takes its name, and a
    lookup made in between failed on the missing file or named a file
    about to change.  A lookup beside a ``sorcar.db`` therefore creates
    the lock file too.

    Raises:
        TimeoutError: The lock was not released in time (:func:`_rename_lock`).
        OSError: The lock file cannot be opened (a directory that cannot
            be written to).
    """
    # No ``sorcar.db`` is a final answer, no adoption brings it back: no lock, no lock file.
    if not (kiss_dir / LEGACY_NAME).is_file():
        return CURRENT_NAME
    with _rename_lock(kiss_dir):
        return _live_db_name_locked(kiss_dir)


def _live_db_name_locked(kiss_dir: Path) -> str:
    """The answer of :func:`live_db_name`, with the lock held."""
    current = kiss_dir / CURRENT_NAME
    legacy = kiss_dir / LEGACY_NAME
    # Gone during the wait for the lock: a Windows adoption leaves nothing under the old name.
    if not legacy.is_file():
        return CURRENT_NAME
    if not current.exists() or _hard_linked(current, legacy):
        return LEGACY_NAME
    if current.samefile(legacy) or not is_pre_2026_04_db(current):
        return CURRENT_NAME
    return LEGACY_NAME


def adopt_legacy_db(kiss_dir: Path) -> list[str]:
    """Rename ``sorcar.db`` in *kiss_dir* to ``history.db`` when that is where the history is.

    Serialises with the web app's own adoption
    (``kiss.core.config.adopt_legacy_file``) on the same lock file,
    ``history.db.rename.lock``, and decides under the lock: a web app
    starting at this very moment must not find its freshly adopted
    database set aside as the leftover.

    Returns:
        One line per rename performed, in order; empty when ``history.db``
        already held the history.

    Raises:
        sqlite3.Error: ``sorcar.db`` is a database SQLite cannot read now
            (locked, say), and nothing has been renamed; or a file beside
            it is (:func:`_adopt_companion`), and the renames before it
            stay: the next run goes on from there.
        TimeoutError: A lock was not released in time (:func:`_rename_lock`).
    """
    if not (kiss_dir / LEGACY_NAME).is_file():
        return []
    with _rename_lock(kiss_dir):
        return _adopt_legacy_db_locked(kiss_dir)


def _try_lock(fd: int) -> bool:
    """Probe the rename lock once without waiting; True when this process now holds it.

    With the primitives of ``kiss.core.file_lock``, through which the web app
    locks the same file: ``flock`` on POSIX, the first byte of the file
    through ``msvcrt`` on Windows.
    """
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif msvcrt is not None:  # pragma: no cover — Windows-only branch
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # pyright: ignore[reportAttributeAccessIssue]
    except (BlockingIOError, PermissionError):  # held by another: EAGAIN (flock), EACCES (msvcrt)
        return False
    return True


@contextmanager
def _rename_lock(
    kiss_dir: Path, timeout: float = 30.0, name: str = CURRENT_NAME
) -> Iterator[None]:
    """Hold ``<name>.rename.lock`` of *kiss_dir*, the lock of the web app's adoption of *name*.

    The lock is probed every 50 ms for at most *timeout* seconds (the web
    app's ``ADOPTION_LOCK_TIMEOUT``): a holder only looks at the files and
    renames them, so a longer wait means it is wedged, and waiting on
    would hang the deploy for good.

    Raises:
        TimeoutError: Another process still held the lock after *timeout* seconds.
    """
    lock_path = kiss_dir / (name + ".rename.lock")
    with open(lock_path, "a+") as lock:
        deadline = time.monotonic() + timeout
        while not _try_lock(lock.fileno()):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"{lock_path} still locked by another process after {timeout:g}s"
                )
            time.sleep(0.05)
        try:
            yield
        finally:  # POSIX drops its flock with the close; Windows wants the byte unlocked first
            if fcntl is None and msvcrt is not None:  # pragma: no cover — Windows-only branch
                os.lseek(lock.fileno(), 0, os.SEEK_SET)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)  # pyright: ignore[reportAttributeAccessIssue]


def _hard_linked(path: Path, other: Path) -> bool:
    """Tell whether *path* and *other* are two names of one file, neither a symlink."""
    try:
        return not path.is_symlink() and not other.is_symlink() and path.samefile(other)
    except OSError:
        return False


def _wal_held_open(database: Path) -> sqlite3.Connection | None:
    """Open *database* read-only and read from it, which keeps its WAL and SHM in place.

    The last connection to close a WAL database checkpoints it and deletes
    both sidecars; while this one is open no close is the last, so a web
    app closing a connection between two steps of the rename cannot have
    its next one start a second WAL under the old name.  Same helper as
    ``kiss.core.config._wal_held_open``.

    Returns:
        The connection to close once the rename is done; None for a file
        that is no SQLite database, or that this user cannot read, and
        has no WAL to keep.

    Raises:
        sqlite3.Error: The database cannot be read now (locked, say).
            Nothing has been renamed yet.
    """
    try:
        with open(database, "rb") as file:
            if file.read(16) != b"SQLite format 3\x00":
                return None
    except OSError:
        return None
    return _connect_read_only(database)


def _free_name(path: Path, suffixes: tuple[str, ...] = ("",)) -> Path:
    """Return *path*, or the first of *path* + ``+``, ``++``, ... that names nothing yet.

    Nothing with any of *suffixes* either, so that a database and its
    sidecars get one name together.  Asked under the rename lock: no
    other adoption takes the name before it is used.
    """
    while any(os.path.lexists(f"{path}{suffix}") for suffix in suffixes):
        path = path.with_name(path.name + "+")
    return path


def _link_over(source: Path, target: Path) -> None:
    """Make *target* a hard link of *source*, replacing whatever *target* was in one step.

    The link is staged as ``<target>.link``, or under the next name that
    is free (:func:`_free_name`): what somebody keeps under that name
    stays.  The link an attempt that died here left staged is taken up
    again.
    """
    staged = target.with_name(target.name + ".link")
    if not _hard_linked(staged, source):
        staged = _free_name(staged)
        os.link(source, staged)
    os.replace(staged, target)


def _leftovers(current: Path, legacy: Path) -> list[str]:
    """Return the suffixes of the files under *current*'s name that are not *legacy*'s own.

    Same rule as ``kiss.core.config._leftovers``: every file of a distinct
    database, and the sidecar of a deleted one too (SQLite would replay
    its WAL over the adoptee), except a sidecar that an attempt that died
    linked or copied already.
    """
    if _hard_linked(current, legacy):
        return []
    found = []
    for suffix in SIDECARS:
        target = current.with_name(current.name + suffix)
        source = legacy.with_name(legacy.name + suffix)
        if not target.exists() or _hard_linked(target, source):
            continue
        if not (source.is_file() and filecmp.cmp(target, source, shallow=False)):
            found.append(suffix)
    return found


def _give_current_name(legacy: Path, current: Path) -> None:
    """Rename the database *legacy* and its sidecars to *current*, the old name staying usable.

    A web app of the previous version opens the old name at any moment, a
    connection per operation, so that name stays usable throughout, as
    in ``kiss.core.config.adopt_legacy_file``: the files are hard-linked to
    their new names, the old name is swapped for the symlink in one
    rename, and only then are the old sidecar names dropped, all under a
    connection of the caller's that keeps the WAL in place.  A plain rename
    left no file under the old name for a moment; a writer recreated it
    empty, and its rows were stranded there.  Not on Windows, where SQLite
    does not resolve the link: the sidecars are copied, the main file
    renamed, and only then the old sidecars dropped, so an attempt that
    died keeps every file under the old name.
    """
    for suffix in SIDECARS:
        source = legacy.with_name(legacy.name + suffix)
        target = current.with_name(current.name + suffix)
        if not source.exists() or _hard_linked(source, target):
            continue
        if os.name != "nt":
            _link_over(source, target)
        elif suffix:
            shutil.copyfile(source, target)
        else:
            os.replace(source, target)
    if os.name != "nt":
        link = legacy.with_name(legacy.name + ".link")
        # Staged like the hard links (:func:`_link_over`): beside what has the name.
        if not (link.is_symlink() and os.readlink(link) == current.name):
            link = _free_name(link)
            os.symlink(current.name, link)
        os.replace(link, legacy)
    for suffix in filter(None, SIDECARS):
        legacy.with_name(legacy.name + suffix).unlink(missing_ok=True)


def _set_aside(current: Path, legacy: Path, why: str) -> list[str]:
    """Move what has *current*'s name and is not *legacy*'s own out of the way.

    The files :func:`_leftovers` names go to ``<name>.stale-<UTC time>``, as
    ``kiss.core.config.adopt_legacy_file`` names it: kept, never deleted,
    never read, and never put over a file that has one of those names
    already.

    Returns:
        The line that reports it, ``<file> <why>; kept as <its new name>``,
        in a list, the file being a sidecar when only sidecars were in the
        way; empty when nothing was.
    """
    leftovers = _leftovers(current, legacy)
    if not leftovers:
        return []
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    # Not over the leftover an adoption of the same second set aside.
    set_aside = _free_name(current.with_name(f"{current.name}.stale-{stamp}"), SIDECARS)
    for suffix in leftovers:
        os.replace(
            current.with_name(current.name + suffix),
            set_aside.with_name(set_aside.name + suffix),
        )
    named = "" if "" in leftovers else leftovers[0]
    return [f"{current.name}{named} {why}; kept as {set_aside.name}{named}"]


def _adopt_companion(kiss_dir: Path, name: str, legacy_name: str) -> list[str]:
    """Rename *legacy_name*, a file ``sorcar.db`` keeps beside it, to *name*.

    As the web app does it (``kiss.core.config.adopt_legacy_file``) and
    under the lock it takes for that file, ``<name>.rename.lock``, with
    the file's WAL kept in place meanwhile.  Another file that has the
    new name already belongs to another database -- this one's files are
    all under the legacy name -- and is moved out of the way first
    (:func:`_set_aside`): skipped, the database got its new name beside
    that file and showed its events, with its own left under the old name.

    Returns:
        One line per rename performed, in order; empty when the file is
        not there or has its new name already.

    Raises:
        sqlite3.Error: The connection that keeps the file's WAL in place
            cannot read it now (:func:`_wal_held_open`: it is locked, or
            has SQLite's header and is no database); it keeps its name,
            and so does the one that has the new name.  Any other file
            is renamed whatever it holds, as the web app renames it -- a
            damaged database, a file this user cannot read: it is this
            database's, and the one in the way is not.
        TimeoutError: The lock was not released in time (:func:`_rename_lock`).
    """
    current = kiss_dir / name
    legacy = kiss_dir / legacy_name
    # No such file is a final answer, as for the database: no lock, no lock file.
    if not legacy.is_file():
        return []
    done: list[str] = []
    with _rename_lock(kiss_dir, name=name):
        if not legacy.is_file():
            return []
        # The symlink an earlier adoption left under the old name: nothing to rename.
        if current.exists() and not _hard_linked(current, legacy) and current.samefile(legacy):
            return []
        held = _wal_held_open(legacy) if os.name != "nt" else None
        try:
            done.extend(_set_aside(current, legacy, "belongs to another database"))
            _give_current_name(legacy, current)
        finally:
            if held is not None:
                held.close()
    done.append(f"{legacy_name} renamed to {name}")
    return done


def _adopt_legacy_db_locked(kiss_dir: Path) -> list[str]:
    """The renames of :func:`adopt_legacy_db`, with the lock held.

    In the order of ``persistence._adopt_legacy_db_name``: what the
    database keeps beside it first (:data:`COMPANIONS`), so that nobody
    opens it under its new name before what it reads is beside it, then
    a leftover ``history.db`` out of the way, then the database
    (:func:`_give_current_name`).  Files beside a ``sorcar.db`` that is a
    link belong to another database and keep their names.
    """
    if _live_db_name_locked(kiss_dir) != LEGACY_NAME:
        return []
    current = kiss_dir / CURRENT_NAME
    legacy = kiss_dir / LEGACY_NAME
    done: list[str] = []
    held = _wal_held_open(legacy) if os.name != "nt" else None
    try:
        if not legacy.is_symlink():
            for name, legacy_name in COMPANIONS:
                done.extend(_adopt_companion(kiss_dir, name, legacy_name))
        done.extend(_set_aside(current, legacy, "is a leftover from before 2026-04-24"))
        _give_current_name(legacy, current)
    finally:
        if held is not None:
            held.close()
    done.append(f"{LEGACY_NAME} renamed to {CURRENT_NAME}")
    return done


def main(argv: list[str]) -> int:
    """Run the command line described in the module docstring."""
    if len(argv) not in (2, 3) or (len(argv) == 3 and argv[2] != "adopt"):
        print(f"usage: {Path(argv[0]).name} KISS_DIR [adopt]", file=sys.stderr)
        return 2
    kiss_dir = Path(argv[1])
    if len(argv) == 2:
        print(live_db_name(kiss_dir))
        return 0
    for line in adopt_legacy_db(kiss_dir):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
