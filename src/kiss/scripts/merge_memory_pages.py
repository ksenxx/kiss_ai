#!/usr/bin/env python3
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Merge one directory of memory pages into another, newest page wins.

The agent's persistent memory (``kiss.core.memoryfield``) is a flat directory
of Markdown pages, ``<name>.md``, each starting with a YAML frontmatter block
that carries an ``updated`` timestamp, plus its domain memories: flat page
directories nested one level down, ``<name>/`` (the memory of a repository,
for example).  Deleting a page leaves a tombstone, ``.tombstones/<name>``,
holding the time of the deletion.  scripts/sync-memory.sh copies the pages
and tombstones of one machine next to the memory of the other and runs this
to fold them in.

Usage:
    python3 merge_memory_pages.py [--tolerance SECONDS] SOURCE_DIR DEST_DIR

For every page in ``SOURCE_DIR`` and in each of its domain memories:

* a page ``DEST_DIR`` does not have is added -- unless ``DEST_DIR`` holds a
  tombstone for it that is not older than the page: then the page was
  deleted after it was last written, and it stays out (deleted in the same
  second, it stays out as a conflict, see below);
* a page both have with the same bytes is left alone, but for the file's
  modification time: the later of the two is kept, so that a third copy is
  measured against the same time whichever of the two it meets;
* a page both have with different content is replaced when the source's
  ``updated`` is the newer (a page without a parsable ``updated`` counts its
  file modification time instead); an older source is kept out;
* a page both have, different, with the same ``updated`` on both sides was
  edited on one side without the agent -- by hand, in an editor -- which
  moves the file's modification time but not the stamp: the copy modified
  later wins.  Modified in the same second on both sides, it is a conflict:
  the destination keeps its own copy and the page is named on stdout, so a
  person can decide.

For every tombstone in ``SOURCE_DIR``: a page ``DEST_DIR`` has that is older
than the deletion is removed, and the tombstone is copied so the deletion
travels on to the next machine (over an older tombstone of the destination,
never over a newer one); a page newer than the deletion was written again
after it and wins -- the tombstone is dropped.  A page and a tombstone of
the same second are a conflict: the destination keeps what it has -- its
page, or its deletion -- and the page is named on stdout.  A memory
holding both a page and its tombstone -- a write interrupted before it could
clear the tombstone -- keeps the page; the tombstone is stale and removed.

An edit made without the agent is seen only against another copy of the page
carrying the same stamp.  Measured against a later deletion, or a later
agent write, of the page on the other machine, the stamp is what counts and
the edit loses: the file's modification time alone cannot tell such an edit
from a copy made without preserving times, which must not beat real changes.

``--tolerance SECONDS`` widens what "the same second" means: two times that
are closer together than this are treated as equal.  scripts/sync-memory.sh
passes the difference it measured between the two machines' clocks, so that
a clock running ahead cannot make an older edit overwrite a newer one; the
pair is reported as a conflict instead.

No file other than a page or a tombstone is touched -- in particular not the
``*.sqlite3`` vector index that lives in the same directory: it is a cache
keyed by page content, and the next agent that opens the memory re-embeds
what changed.  Pages are put in place by an atomic rename, so an agent
reading the memory meanwhile sees either the old page or the new one, never
a half-written file.  Every file is read once (:func:`read_file`): what is
put in place is what was compared, whatever its path names by then, and a
named pipe or a symlink lying where a page belongs is refused -- the pipe
is not waited on, the link not followed.  Run from
the command line, the merge holds the locks
an agent takes to write or delete a page (``kiss.core.memoryfield.pages
.MemoryDir``: ``<memory>.lock`` beside the memory, ``<memory>/<domain>.lock``
for a domain memory; see :func:`memory_locks`), so an agent's write lands
either before the comparison or after the rename, never between them, and
is never lost.  :func:`merge` itself takes no lock: :func:`locked_merge`,
which the sync_history_and_memory SEA calls too, is the merge under them.

Stdlib-only and self-contained, so it can be copied to a remote machine and
run there with the system ``python3`` before the project's environment exists.

Prints one summary line -- ``added N updated N kept N conflicts N removed N``
-- followed by the name of every conflicting page, one per line
(``<memory>/<name>`` for a page of a domain memory).
"""

from __future__ import annotations

import errno
import os
import re
import stat
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]
try:
    import msvcrt  # type: ignore[import-not-found]
except ImportError:  # POSIX
    msvcrt = None  # type: ignore[assignment]

# The page filename rules of kiss.core.memoryfield.pages (PAGE_NAME_RE,
# TOMBSTONES_DIR), repeated here because this file cannot import the
# package on a machine that does not have it yet.
PAGE_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$")
TOMBSTONES_DIR = ".tombstones"
# A leading ``---`` line, YAML, a closing ``---`` line -- the same shape
# kiss.core.memoryfield.pages.split_frontmatter accepts.
FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)", re.DOTALL)
UPDATED_RE = re.compile(r"^updated:[ \t]*(.+?)[ \t\r]*$", re.MULTILINE)
# Written by kiss.core.memoryfield.pages.now_iso.
UPDATED_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# Longest wait for an agent holding a memory's lock
# (kiss.core.memoryfield.pages.MUTATION_LOCK_TIMEOUT), and the time between
# two attempts at it.
LOCK_TIMEOUT = 60.0
LOCK_POLL = 0.05
# What a merge counts, in the order of its summary line.
COUNTED: tuple[str, ...] = ("added", "updated", "kept", "conflicts", "removed")


def is_page(path: Path) -> bool:
    """Return True when *path* is a memory page and not an index, debris or a symlink.

    What sync tools, editors and operating systems leave behind needs no
    rule of its own: ``.DS_Store``, ``desktop.ini``, ``Thumbs.db`` and
    ``notes.md~`` do not end in ``.md``, and the dot in
    ``notes.sync-conflict-1.md`` is in no page name.

    Args:
        path: An entry of a memory directory.
    """
    if path.suffix != ".md" or not PAGE_NAME_RE.fullmatch(path.stem):
        return False
    return not path.is_symlink() and path.is_file()


def parse_stamp(raw: str) -> float | None:
    """Return the epoch seconds of an ``updated`` stamp, or None when it does not parse.

    Args:
        raw: The stamp as written by kiss.core.memoryfield.pages.now_iso,
            YAML quotes allowed.
    """
    try:
        # timezone.utc, not datetime.UTC: the remote's python3 may be 3.10.
        stamp = datetime.strptime(raw.strip("'\""), UPDATED_FORMAT)
        return stamp.replace(tzinfo=timezone.utc).timestamp()  # noqa: UP017
    except ValueError:
        return None


def _open_without_waiting(path: str, flags: int) -> int:
    """Open *path* for ``open(..., opener=)``: no wait for a pipe's writer, no symlink followed."""
    return os.open(path, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0))


def read_file(path: Path) -> tuple[bytes, os.stat_result]:
    """Return the bytes of the regular file at *path* and its status, both from one open file.

    One open, so that the two describe one file whatever *path* names a
    moment later: the merge installs the bytes, mode and times it compared.
    A named pipe is not waited on -- nothing writes to one that lies in a
    memory, and the merge holds the memory's locks meanwhile -- and is
    refused, like everything else that is not a regular file.  A symlink is
    not one either, dangling or not: the memory takes none for a page
    (``MemoryDir.page_path``), and read through it the merge compared,
    touched and replaced a file that lies somewhere else.

    Args:
        path: A page or a tombstone.

    Raises:
        FileNotFoundError: When nothing is there.
        OSError: When *path* is a symlink, a named pipe, a device or a
            socket (``EINVAL``; ``ELOOP`` for a link put there this very
            moment), or a directory.
    """
    if path.is_symlink():
        raise OSError(errno.EINVAL, "not a regular file", str(path))
    with open(path, "rb", opener=_open_without_waiting) as file:
        status = os.fstat(file.fileno())
        if not stat.S_ISREG(status.st_mode):
            raise OSError(errno.EINVAL, "not a regular file", str(path))
        return file.read(), status


def read_if_there(path: Path) -> tuple[bytes, os.stat_result] | None:
    """Return what :func:`read_file` returns, or None when nothing is at *path*.

    Only then does the destination lack a page: a dangling symlink has
    nothing behind it and is refused all the same.

    Args:
        path: Where a page of the destination belongs.
    """
    try:
        return read_file(path)
    except FileNotFoundError:
        return None


def set_time(path: Path, status: os.stat_result, when: float) -> None:
    """Give the file that was read at *path* the modification time *when*.

    The time goes to the file, opened again without following a link and
    checked to be the one that was read, not to the name: a name is
    followed anew, and may by now be a link to a file the merge never read.

    Args:
        path: The page, as given to :func:`read_file`.
        status: The status :func:`read_file` returned for it.
        when: Seconds since the epoch.

    Raises:
        OSError: When *path* names another file by now (``ESTALE``), a
            symlink (``ELOOP``) or nothing.
    """
    descriptor = _open_without_waiting(str(path), os.O_RDONLY)
    try:
        if not os.path.samestat(os.fstat(descriptor), status):
            raise OSError(errno.ESTALE, "replaced while it was compared", str(path))
        if os.utime in os.supports_fd:
            os.utime(descriptor, (when, when))
        else:  # pragma: no cover - Windows sets no time by descriptor; the name was just checked
            os.utime(path, (when, when))
    finally:
        os.close(descriptor)


def updated_at(data: bytes, status: os.stat_result) -> float:
    """Return when the page was last written, as seconds since the epoch.

    The ``updated`` field of the frontmatter block is used when it is there
    and parsable; otherwise the file's modification time.  As in
    kiss.core.memoryfield.pages.split_frontmatter, a block with no closing
    ``---`` is not frontmatter.

    Args:
        data: The page's bytes.
        status: The status of the file they were read from (:func:`read_file`).
    """
    block = FRONTMATTER_RE.match(data.decode("utf-8", errors="replace"))
    if block:
        match = UPDATED_RE.search(block.group(1))
        if match:
            stamp = parse_stamp(match.group(1))
            if stamp is not None:
                return stamp
    return status.st_mtime


def compare(first: float, second: float, tolerance: float) -> int:
    """Say which of two times is the later: 1 for *first*, -1 for *second*, 0 for neither.

    Times closer together than *tolerance* -- and equal times -- are
    "neither": too close to call.

    Args:
        first: Seconds since the epoch.
        second: Seconds since the epoch.
        tolerance: The difference, in seconds, below which two times count
            as the same moment.
    """
    if abs(first - second) <= tolerance:
        return 0
    return 1 if first > second else -1


def install_file(data: bytes, status: os.stat_result, dest: Path) -> None:
    """Put *data* in place as *dest* by an atomic rename, with the mode and times of *status*.

    The temporary file sits in the destination directory (a rename across
    filesystems is not atomic) under a name made for this one copy, so that
    no file lying there is written over or removed.  The name is short
    whatever the page is called -- a page's file name may be as long as a
    file name can be, and a longer one beside it cannot be created -- and
    does not end in ``.md``, so a memory listing meanwhile does not take it
    for a page; a copy that fails half-way takes it away again.

    Args:
        data: The bytes of the page or tombstone to copy.
        status: The status of the file they were read from (:func:`read_file`).
        dest: Where the copy goes.
    """
    descriptor, staging = tempfile.mkstemp(".incoming", ".sync-", dest.parent)
    try:
        with open(descriptor, "wb") as file:
            file.write(data)
        os.chmod(staging, stat.S_IMODE(status.st_mode))
        os.utime(staging, ns=(status.st_atime_ns, status.st_mtime_ns))
        os.replace(staging, dest)
    finally:
        with suppress(FileNotFoundError):  # renamed into place
            os.unlink(staging)


def is_domain_memory(path: Path) -> bool:
    """Return True when *path* is a domain memory: a sub-directory named like a page.

    A memory's domain memories (the repository memory, for example) are
    flat page directories nested one level down, ``<memory>/<name>/``
    (``kiss.core.memoryfield.tools.MemoryTools``).

    Args:
        path: An entry of a memory directory.
    """
    return bool(PAGE_NAME_RE.fullmatch(path.name)) and not path.is_symlink() and path.is_dir()


def tombstones(memory_dir: Path) -> dict[str, tuple[Path, float]]:
    """Map the name of every deleted page of *memory_dir* to its tombstone and deletion time.

    Args:
        memory_dir: A memory or domain memory directory (see :func:`read_tombstones`).
    """
    return {name: found[:2] for name, found in read_tombstones(memory_dir).items()}


def read_tombstones(memory_dir: Path) -> dict[str, tuple[Path, float, bytes, os.stat_result]]:
    """Map the name of every deleted page of *memory_dir* to its tombstone, read once.

    A tombstone is ``.tombstones/<name>`` holding the deletion time as an
    ``updated`` stamp (kiss.core.memoryfield.pages.MemoryDir.delete); one
    that holds something else counts its modification time.  Entries that
    are not named like a page, or are symlinks, are not tombstones.  A
    tombstone removed since it was listed is left out: the sync lists a
    memory while agents use it, and writing a deleted page again removes
    its tombstone.

    Args:
        memory_dir: A memory or domain memory directory.

    Returns:
        Per name: the tombstone's path, the deletion time, and the bytes and
        file status (:func:`read_file`) that time was taken from.
    """
    found: dict[str, tuple[Path, float, bytes, os.stat_result]] = {}
    directory = memory_dir / TOMBSTONES_DIR
    if not directory.is_dir() or directory.is_symlink():
        return found
    for path in directory.iterdir():
        if not PAGE_NAME_RE.fullmatch(path.name) or path.is_symlink() or not path.is_file():
            continue
        with suppress(FileNotFoundError):
            data, status = read_file(path)
            first_line = data.decode("utf-8", errors="replace").split("\n", 1)[0]
            stamp = parse_stamp(first_line.strip())
            found[path.name] = (path, status.st_mtime if stamp is None else stamp, data, status)
    return found


def merge(
    source_dir: Path,
    dest_dir: Path,
    tolerance: float,
    prefix: str = "",
    domains: dict[str, Path] | None = None,
) -> tuple[dict[str, int], list[str]]:
    """Fold the pages and tombstones of *source_dir* into *dest_dir*, domain memories included.

    Args:
        source_dir: Pages to merge in.  A directory that does not exist holds
            no pages.
        dest_dir: The memory receiving them; created when missing.
        tolerance: Seconds within which two times count as the same moment
            (see :func:`compare`).
        prefix: Prepended to conflicting page names, ``"<memory>/"`` when
            merging a domain memory.
        domains: The directory receiving each domain memory of the source,
            by name; one it does not name is left out.  None, the default:
            all of them, into ``dest_dir/<name>``.  :func:`locked_merge`
            names the directories it holds the locks of; each is checked
            again when its turn comes (:func:`refuse_moved`).

    Returns:
        The counts of ``added``, ``updated``, ``kept``, ``conflicts`` and
        ``removed`` pages, and the names of the conflicting pages.

    Raises:
        OSError: When what lies at a page's name in the destination is no
            regular file (:func:`read_file`), a copy cannot be put in
            place, or a directory of *domains* has moved.  What was merged
            until then stays merged.
    """
    counts = dict.fromkeys(COUNTED, 0)
    conflicts: list[str] = []
    if not source_dir.is_dir():
        return counts, conflicts
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_tombstones = tombstones(dest_dir)
    for name, (tombstone, _) in list(dest_tombstones.items()):
        if is_page(dest_dir / f"{name}.md"):
            # A page beside its own tombstone: a write interrupted before it
            # could clear the tombstone.  The page is what the memory shows;
            # the tombstone is stale.
            tombstone.unlink()
            del dest_tombstones[name]
    source_tombstones = {
        name: found
        for name, found in read_tombstones(source_dir).items()
        if not is_page(source_dir / f"{name}.md")
    }
    for source in sorted(source_dir.iterdir()):
        if not prefix and is_domain_memory(source):
            domain_dest = dest_dir / source.name if domains is None else domains.get(source.name)
            if domain_dest is not None:
                if domains is not None:
                    refuse_moved(domain_dest)
                sub_counts, sub_conflicts = merge(source, domain_dest, tolerance, source.name + "/")
                for key, value in sub_counts.items():
                    counts[key] += value
                conflicts.extend(sub_conflicts)
            continue
        if not is_page(source):
            continue
        dest = dest_dir / source.name
        source_bytes, source_status = read_file(source)
        source_time = updated_at(source_bytes, source_status)
        stored = read_if_there(dest)
        if stored is None:
            deleted = dest_tombstones.get(source.stem)
            if deleted is not None:
                # The destination deleted this page: the page stays out
                # unless it was written again after the deletion.
                verdict = compare(source_time, deleted[1], tolerance)
                if verdict < 0:
                    counts["kept"] += 1
                    continue
                if verdict == 0:
                    counts["conflicts"] += 1
                    conflicts.append(prefix + source.stem)
                    continue
            install_file(source_bytes, source_status, dest)
            if deleted is not None:
                # Only now, with the page in place (as MemoryDir.write): a
                # failed copy keeps the tombstone, and with it the deletion.
                deleted[0].unlink()
            counts["added"] += 1
            continue
        dest_bytes, dest_status = stored
        if source_bytes == dest_bytes:
            written = source_status.st_mtime
            if written > dest_status.st_mtime:
                set_time(dest, dest_status, written)
            counts["kept"] += 1
            continue
        dest_time = updated_at(dest_bytes, dest_status)
        if source_time == dest_time:
            # One side was edited without the agent, which moves the file's
            # time but not the stamp: the copy modified later is the edit.
            # In whole seconds: a page that travelled in a tar stream keeps
            # its time only to the second, and must compare equal to its original.
            verdict = compare(int(source_status.st_mtime), int(dest_status.st_mtime), tolerance)
        else:
            verdict = compare(source_time, dest_time, tolerance)
        if verdict > 0:
            install_file(source_bytes, source_status, dest)
            counts["updated"] += 1
        elif verdict < 0:
            counts["kept"] += 1
        else:
            counts["conflicts"] += 1
            conflicts.append(prefix + source.stem)
    for name, (_, deleted_at, data, status) in sorted(source_tombstones.items()):
        dest = dest_dir / f"{name}.md"
        stored = read_if_there(dest)
        if stored is not None:
            verdict = compare(deleted_at, updated_at(*stored), tolerance)
            if verdict == 0:
                counts["conflicts"] += 1
                conflicts.append(prefix + name)
            if verdict <= 0:
                # A page written again after the deletion outlives it; a
                # page too close to call is kept, deletion being the
                # destructive choice.
                continue
        # The deletion travels on, unless the destination knows a later one.
        known = dest_tombstones.get(name)
        if known is None or deleted_at > known[1]:
            if not install_tombstone(data, status, dest_dir, name):
                continue  # nowhere to record the deletion: it is not carried out
        if stored is not None:
            # Only now, with its tombstone in place (as MemoryDir.delete): a
            # merge that fails in between leaves the page beside a tombstone,
            # never a page gone with no record, which the next sync brings back.
            dest.unlink()
            counts["removed"] += 1
    return counts, conflicts


def install_tombstone(data: bytes, status: os.stat_result, dest_dir: Path, name: str) -> bool:
    """Copy a tombstone into *dest_dir*'s tombstone directory as *name*.

    A tombstone directory that is a symlink is not one (:func:`tombstones`
    reads none from it), and nothing is written through it either.

    Args:
        data: The tombstone's bytes.
        status: The status of the file they were read from (:func:`read_tombstones`).
        dest_dir: The memory receiving it.
        name: The deleted page's name.

    Returns:
        True once the tombstone is in place; False when there is no
        directory to put it in.
    """
    directory = dest_dir / TOMBSTONES_DIR
    if directory.is_symlink():
        return False
    directory.mkdir(exist_ok=True)
    install_file(data, status, directory / name)
    return True


@contextmanager
def memory_locks(memory_dir: Path, domains: list[str]) -> Iterator[dict[str, Path]]:
    """Hold the mutation locks of a memory and of the named domain memories for the block.

    The locks are the ones ``kiss.core.memoryfield.pages.MemoryDir`` takes
    around every write and delete (``kiss.core.file_lock``): an exclusive
    lock on ``<memory>.lock`` beside the memory directory and on
    ``<memory>/<domain>.lock`` for a domain memory, ``flock`` on POSIX and
    ``msvcrt.locking`` of the file's first byte on Windows.  As there, each
    directory is resolved first: a memory or domain memory reached through
    a symlink has the lock of the directory it points to, taken once when
    two names lead to one directory.  The locks are taken in the order of
    those directories (a memory, then its own domain memories by name),
    the same for every merge whatever names led to them: in the order of
    the names, two merges into memories that reach two directories under
    swapped names each held one lock and waited for the other.  An agent
    never holds two of them at once, so it cannot deadlock with a merge
    either.  The two primitives are called here rather than through
    ``kiss.core.file_lock`` because this file cannot import the package.

    The wait for the locks can be long, and a name may lead elsewhere when
    it is over: an alias pointed at another directory, a link put where a
    domain memory was.  That directory's lock is not among the ones held,
    so the names are followed again once all are, and a merge whose names
    have moved is refused.  The directories are created before the wait
    for the same reason: the merge then creates none after it, where a
    link put in a missing one's place would go unnoticed.

    Args:
        memory_dir: The memory; created when missing, as are the domain
            memories named.
        domains: Names of its domain memories to lock as well.

    Yields:
        The directory each name stands for, ``""`` being the memory
        itself.  Writing into these is writing under the locks held.

    Raises:
        TimeoutError: When a lock is still held after :data:`LOCK_TIMEOUT`.
        OSError: When a name leads to another directory once the locks are
            held than when they were asked for.
    """
    roots = {name: (memory_dir / name).resolve() for name in ["", *domains]}
    for root in roots.values():
        root.mkdir(parents=True, exist_ok=True)
    # Ordered by directory, as text: one order, whatever names led to the directories.
    paths = [Path(f"{root}.lock") for root in sorted(set(roots.values()), key=str)]
    # Each descriptor is closed whatever happens, and unlocked first only once its
    # lock was taken: Windows refuses to unlock a byte range that is not held.
    with ExitStack() as stack:
        for path in paths:
            descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
            stack.callback(os.close, descriptor)
            _lock(descriptor, path)
            stack.callback(_unlock, descriptor)
        for name, root in roots.items():
            found = (memory_dir / name).resolve()
            if found != root:
                raise OSError(
                    f"{memory_dir / name} leads to {found} now, and the lock taken"
                    f" is that of {root}; nothing was merged"
                )
        yield roots


def refuse_moved(root: Path) -> None:
    """Raise OSError when *root*, a directory whose lock is held, is not what its path names now.

    The check :func:`memory_locks` makes once the locks are held is long
    past when the merge of the pages before it reaches a domain memory.  A
    path that leads elsewhere by then -- the directory moved away, a link
    put in its place -- leads to a directory whose lock is not held, and a
    directory that is gone would be made again without a word.

    Args:
        root: A directory :func:`memory_locks` yielded, a resolved path.
    """
    found = root.resolve()
    if found != root or not root.is_dir():
        raise OSError(
            f"{root} leads to {found} now and is not the directory whose lock was"
            " taken; it was not merged, nor anything after it"
        )


def _lock(descriptor: int, path: Path) -> None:
    """Take the exclusive lock on *descriptor*, polling for up to :data:`LOCK_TIMEOUT` seconds."""
    deadline = time.monotonic() + LOCK_TIMEOUT
    while not _try_lock(descriptor):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{path} still locked by another process after {LOCK_TIMEOUT:g}s")
        time.sleep(LOCK_POLL)


def _try_lock(descriptor: int) -> bool:
    """Probe the lock once without waiting; True when it is now held."""
    if fcntl is not None:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True
    if msvcrt is not None:  # pragma: no cover - Windows
        os.lseek(descriptor, 0, os.SEEK_SET)
        try:
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)  # pyright: ignore[reportAttributeAccessIssue]
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EDEADLK):
                return False
            raise
        return True
    return True  # pragma: no cover - a platform with neither primitive has no lock to take


def _unlock(descriptor: int) -> None:
    """Release the lock :func:`_try_lock` took on *descriptor*."""
    if fcntl is not None:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
    elif msvcrt is not None:  # pragma: no cover - Windows
        os.lseek(descriptor, 0, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)  # pyright: ignore[reportAttributeAccessIssue]


def locked_merge(
    source_dir: Path, dest_dir: Path, tolerance: float
) -> tuple[dict[str, int], list[str]]:
    """Run :func:`merge` holding the mutation locks of *dest_dir* and of its domain memories.

    The domain memories locked are the ones *source_dir* holds, the only
    ones the merge touches: it writes into the directories the locks were
    taken for (:func:`memory_locks`), and leaves out a domain memory the
    source got only after that.  A source that is not a directory holds no
    pages: nothing is locked, and the destination is not even created.

    Raises:
        TimeoutError: When a lock is still held after :data:`LOCK_TIMEOUT`.
        OSError: When the destination, or a domain memory of it, leads to
            another directory after the wait for the locks than before it.
    """
    if not source_dir.is_dir():
        return dict.fromkeys(COUNTED, 0), []
    domains = [entry.name for entry in source_dir.iterdir() if is_domain_memory(entry)]
    with memory_locks(dest_dir, domains) as roots:
        return merge(source_dir, roots[""], tolerance, domains=roots)


def main(argv: list[str]) -> int:
    """Run the merge named on the command line, under the memory's locks, and print its summary.

    Args:
        argv: ``[--tolerance SECONDS] SOURCE_DIR DEST_DIR``.

    Returns:
        Process exit status: 0 on success, 1 when the merge could not be
        done, 2 on a usage error.
    """
    tolerance = 0.0
    if len(argv) == 4 and argv[0] == "--tolerance":
        try:
            tolerance = float(argv[1])
        except ValueError:
            tolerance = -1.0
        argv = argv[2:]
    if len(argv) != 2 or not tolerance >= 0:  # "not >=": NaN is refused with the negatives
        print(
            f"Usage: {Path(sys.argv[0]).name} [--tolerance SECONDS] SOURCE_DIR DEST_DIR",
            file=sys.stderr,
        )
        return 2
    try:
        counts, conflicts = locked_merge(Path(argv[0]), Path(argv[1]), tolerance)
    except OSError as exc:  # a lock still held, a name that moved, what is no directory or page
        print(f"{Path(sys.argv[0]).name}: {exc}", file=sys.stderr)
        return 1
    print(" ".join(f"{key} {value}" for key, value in counts.items()))
    for name in conflicts:
        print(name)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
