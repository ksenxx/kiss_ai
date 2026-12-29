# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Indexing of a plain folder (a directory that is no git repository) into its knowledge store.

:func:`index_folder_locked` walks the folder as it is on disk (:func:`scan`)
and stores every file exactly as the indexer of a git repository does
(``git_knowledge_index.file_entry``): the row, the bytes, the definitions,
the tables and the ``file``, ``chunk`` and ``symbol`` blocks.  A file whose
size, modification time and mode are those of its row is not read again,
unless it was written in the last seconds before the run that read it.

A folder has no history, so the store keeps one: every run that finds a
difference records it as a *snapshot*, a synthetic commit ``snap-<UTC time>``
with one ``change`` block per added, changed and removed file that holds the
unified diff against the file as the snapshot before had it.  Searches and the
history lookup then work as they do for a repository.

The folders indexed so far are listed in ``$KISS_HOME/knowledge/folders.json``
(:mod:`kiss.core.memoryfield.folders`): a Sorcar run that works in one of them,
or below it, attaches the folder's memory.
"""

from __future__ import annotations

import difflib
import hashlib
import os
import re
import stat
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from kiss.agents.seas.git_extract_knowledge import git_knowledge_index as index
from kiss.agents.seas.git_extract_knowledge.git_knowledge_index import (
    SYMLINK_MODE,
    Commit,
    IndexReport,
    KnowledgeError,
    change_blocks,
    commit_block,
    dir_blocks,
    file_entry,
    folder_slug,
    readme_heads,
    split_lines,
    tree_lines,
    tree_stats,
    unread_entry,
    unstored_notes,
)
from kiss.agents.seas.git_extract_knowledge.git_knowledge_store import (
    KINDS,
    SCHEMA_VERSION,
    Block,
    FileEntry,
    FileRow,
    KnowledgeStore,
)
from kiss.core.memoryfield.folders import register_folder

JUNK_DIRS = frozenset({
    "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", ".ipynb_checkpoints", ".tox", ".idea",
})
"""Directories that hold nothing of the folder's own: dependencies, caches, editor state."""

JUNK_FILES = frozenset({".DS_Store"})
"""Files the operating system leaves in every directory."""

MAX_DIFF_BYTES = 1 << 20
"""A changed file larger than this, before or after, is recorded without a diff."""

RACY_SECONDS = 2
"""A file modified less than this before the run is read again by the next run: a second
write within the granularity of the file system's clock would keep the same time and size."""

HASH_PIECE = 1 << 20
"""Bytes read at a time when a file too large to store is hashed."""

SNAPSHOT_AUTHOR = "folder snapshot"
"""The author of every snapshot."""

_CHANGE_DATE_RE = re.compile(r"commit \S+ \((.*?)\) by ")


@dataclass(frozen=True)
class Found:
    """One file the walk found.

    Attributes:
        mode: The git file mode: ``100644``, ``100755`` or ``120000`` (a symbolic link).
        size: Bytes of the file (of a link: of its target path).
        mtime_ns: Modification time in nanoseconds.
        special: ``''``, or why the file is never opened (a fifo, a socket, a device).
    """

    mode: str
    size: int
    mtime_ns: int
    special: str = ""


@dataclass
class Scan:
    """What :func:`scan` found below a folder."""

    files: dict[str, Found] = field(default_factory=dict)
    """Path below the folder (``/`` separators) to the file."""
    nested: list[str] = field(default_factory=list)
    """Directories that are git repositories of their own; their files are left out."""
    notes: list[str] = field(default_factory=list)
    """What could not be walked, one line each."""
    unwalked: list[str] = field(default_factory=list)
    """Directories that could not be listed or searched (``''``: the folder itself)."""


@dataclass
class _Changes:
    """What a run found, filled while its files are written."""

    numstat: list[tuple[str, str, str]] = field(default_factory=list)
    """``(added lines, deleted lines, path)`` of every file of the snapshot."""
    counts: dict[str, int] = field(default_factory=dict)
    """Files by what happened to them: ``added``, ``changed``, ``removed``."""
    written: list[str] = field(default_factory=list)
    """Paths whose entries were written."""
    stats: dict[str, tuple[str, int]] = field(default_factory=dict)
    """Mode and modification time of the files read and found unchanged."""
    kept: set[str] = field(default_factory=set)
    """Paths written again, unchanged, to fill a store of another schema."""
    read: int = 0
    """Files whose bytes were read."""


# ----- the walk -----------------------------------------------------------------


def _found(status: os.stat_result) -> Found:
    """The :class:`Found` of a file with the ``lstat`` result *status*."""
    if stat.S_ISLNK(status.st_mode):
        return Found(SYMLINK_MODE, status.st_size, status.st_mtime_ns)
    mode = "100755" if status.st_mode & stat.S_IXUSR else "100644"
    special = "" if stat.S_ISREG(status.st_mode) else "not a regular file"
    return Found(mode, status.st_size, status.st_mtime_ns, special)


def scan(root: Path, skip: Path | None = None) -> Scan:
    """Walk the folder *root* and return its files, without reading them.

    Symbolic links are never followed: a link, to a file or to a directory, is a
    file whose content is its target.  ``.git`` directories and the directories of
    :data:`JUNK_DIRS` are skipped with all they hold, so are the files of
    :data:`JUNK_FILES`; a directory that holds a ``.git`` is a repository of its
    own and is listed in :attr:`Scan.nested` instead of being walked.  A directory
    that cannot be listed or searched (:attr:`Scan.unwalked`) and a name that is not
    valid UTF-8 are told in :attr:`Scan.notes`.

    Args:
        root: The folder.
        skip: A directory left out (the memory directory of the folder's own store,
            when it lies inside the folder).
    """
    found = Scan()
    pending = [""]
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(root / directory) as listing:
                entries = sorted(listing, key=_entry_name)
            # Without search permission the names are listed but no entry can be read.
            statuses = [entry.stat(follow_symlinks=False) for entry in entries]
        except OSError as exc:
            found.unwalked.append(directory)
            found.notes.append(f"not walked: {directory or '.'} ({exc.strerror or exc})")
            continue
        for entry, status in zip(entries, statuses):
            path = f"{directory}/{entry.name}" if directory else entry.name
            try:
                path.encode("utf-8")
            except UnicodeEncodeError:
                found.notes.append(f"left out: {path!r} (the name is not valid UTF-8)")
                continue
            if not stat.S_ISDIR(status.st_mode):
                if entry.name != ".git" and entry.name not in JUNK_FILES:
                    found.files[path] = _found(status)
            elif entry.name == ".git" or entry.name in JUNK_DIRS or Path(entry.path) == skip:
                continue
            elif os.path.lexists(os.path.join(entry.path, ".git")):
                found.nested.append(path)
            else:
                pending.append(path)
    found.files = dict(sorted(found.files.items()))
    found.nested.sort()
    return found


def _entry_name(entry: os.DirEntry[str]) -> str:
    """The name of a directory entry (the order in which a directory is walked)."""
    return entry.name


# ----- reading --------------------------------------------------------------------


def blob_id(data: bytes) -> str:
    """Return the git blob id of *data*: the SHA-1 of ``blob <size>\\0`` and the bytes."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _hash_file(path: Path, size: int) -> str:
    """The git blob id of the *size* bytes of the file at *path*, read in pieces."""
    digest = hashlib.sha1(b"blob %d\0" % size)
    with open(path, "rb") as stream:
        while piece := stream.read(HASH_PIECE):
            digest.update(piece)
    return digest.hexdigest()


def read_file(path: Path, found: Found) -> tuple[bytes | None, str, str]:
    """Read the file *found* at *path*.

    Returns:
        ``(bytes, git blob id, reason)``.  The bytes are ``None`` with the reason
        when they are not kept: a file above ``git_knowledge_index.MAX_STORED_BYTES``
        is only hashed, a special file is never opened, and a file that cannot be
        read has no blob id either (``''``).
    """
    if found.special:
        return None, "", found.special
    try:
        if found.mode == SYMLINK_MODE:
            data = os.fsencode(os.readlink(path))
        elif found.size > index.MAX_STORED_BYTES:
            return None, _hash_file(path, found.size), f"too large ({found.size} bytes)"
        else:
            data = path.read_bytes()
    except OSError as exc:
        return None, "", f"unreadable: {exc.strerror or exc}"
    return data, blob_id(data), ""


# ----- snapshots ------------------------------------------------------------------


def _snapshot_commit(
    snap: str, stamp: str, parent: str, message: str, numstat: list[tuple[str, str, str]],
    patches: dict[str, str],
) -> Commit:
    """The snapshot *snap*, taken at *stamp* after the snapshot *parent*, as a commit
    (its ``timestamp``, which no block shows, is left at 0)."""
    return Commit(snap, parent, SNAPSHOT_AUTHOR, "", stamp, stamp, 0, "", message, numstat, patches)


def _cut_patch(patch: str) -> str:
    """*patch*, or its first lines and a line that says so when it is longer than one
    ``change`` block (``git_knowledge_index.MAX_PATCH_CHARS``)."""
    room = index.MAX_PATCH_CHARS - 100  # for the line that tells of the cut
    if len(patch) <= room:
        return patch
    end = patch.rfind("\n", 0, room)
    kept = patch[:end if end > 0 else room]
    return f"{kept}\n… patch cut: {len(kept)} of {len(patch)} characters shown"


def diff_texts(path: str, status: str, before: str | None, after: str | None) -> tuple[
    str, str, str,
]:
    """Return ``(added lines, deleted lines, patch)`` of one file between two snapshots.

    Args:
        path: The file.
        status: ``added``, ``changed`` or ``removed``.
        before: The text of the file in the snapshot before; ``None`` when it had none
            to compare (binary, not stored, larger than :data:`MAX_DIFF_BYTES`).
        after: The text of the file now, likewise.

    Returns:
        The counts as git's ``--numstat`` prints them (``-`` when the content was
        not compared) and the unified diff, cut to one ``change`` block.
    """
    if (status != "added" and before is None) or (status != "removed" and after is None):
        return "-", "-", (
            f"content not compared (binary, not stored, or larger than {MAX_DIFF_BYTES} bytes)"
        )
    diff = list(difflib.unified_diff(
        split_lines(before or ""), split_lines(after or ""),
        "/dev/null" if status == "added" else f"a/{path}",
        "/dev/null" if status == "removed" else f"b/{path}", lineterm="",
    ))
    added = sum(line.startswith("+") for line in diff[2:])  # after the two header lines
    deleted = sum(line.startswith("-") for line in diff[2:])
    patch = "\n".join(diff) or "no line differs (line endings or undecodable bytes changed)"
    return str(added), str(deleted), _cut_patch(patch)


def _stored_text(store: KnowledgeStore, row: FileRow) -> str | None:
    """The text *store* holds of the file *row*, when it is small enough to compare."""
    return store.text_of(row) if row.size <= MAX_DIFF_BYTES else None


def _change_block(
    snap: str, stamp: str, parent: str, path: str, status: str, numbers: tuple[str, str, str],
    changes: _Changes,
) -> Block:
    """Record in *changes* that the file at *path* was added, changed or removed
    (*status*) and return the ``change`` block of it in the snapshot *snap*.

    Args:
        snap: The snapshot.
        stamp: Its time.
        parent: The snapshot before.
        path: The file.
        status: ``added``, ``changed`` or ``removed``.
        numbers: ``(added lines, deleted lines, patch)`` (:func:`diff_texts`).
        changes: The run's record.
    """
    added, deleted, patch = numbers
    changes.numstat.append((added, deleted, path))
    changes.counts[status] = changes.counts.get(status, 0) + 1
    commit = _snapshot_commit(
        snap, stamp, parent, status, [(added, deleted, path)], {path: patch},
    )
    return change_blocks(commit)[0]


_LAST_COMMIT_RE = re.compile(r".*\n.*\nlast commit: (\S+) \((.*)\)(?:\n|\Z)")
"""The ``last commit`` line of a ``file`` block, after the lines of its language and size."""


def _last_touch(store: KnowledgeStore, path: str) -> tuple[str, str] | None:
    """``(snapshot, date)`` of the last change of the file at *path*, as its ``file``
    block tells it.

    Only the line that ``git_knowledge_index.file_entry`` writes is read (the one after
    the path, the language and the size), never a line of the file's own head.
    """
    block = store.get(f"file:{path}")
    match = _LAST_COMMIT_RE.match(block.text.removeprefix(f"path: {path}\n")) if block else None
    return (match[1], match[2]) if match else None


def _closed_touch(store: KnowledgeStore, path: str, snap: str) -> tuple[str, str] | None:
    """``(snapshot, date)`` of the last change of the file at *path* before the open
    snapshot *snap*, as the ``change`` block of that change tells it."""
    snaps = [
        commit for commit, changed, _ in store.changes(path)
        if changed == path and commit != snap
    ]
    block = store.get(f"change:{max(snaps)}:{path}") if snaps else None
    match = _CHANGE_DATE_RE.match(block.text) if block else None
    return (max(snaps), match[1]) if match else None


def _unchanged(row: FileRow | None, blob: str, mode: str, size: int, reason: str) -> bool:
    """Whether *row* is the row of a file with the content *blob* that is, as *mode*
    tells, a symbolic link or none; of a file that was not read (no *blob*): of one
    of *size* bytes that is not read for *reason*."""
    return (
        row is not None and row.sha == blob
        and (row.mode == SYMLINK_MODE) == (mode == SYMLINK_MODE)
        # Of a file that was not read, the row tells the same or it changed.
        and (bool(blob) or (row.size, row.reason) == (size, reason))
    )


def _readable(path: Path, found: Found) -> bool:
    """Whether the file *found* at *path* can be read: a link always, a special file never."""
    return not found.special and (found.mode == SYMLINK_MODE or os.access(path, os.R_OK))


def _changed_entries(
    root: Path, store: KnowledgeStore, files: dict[str, Found], rows: dict[str, FileRow],
    bases: dict[str, FileRow | None], refill: bool, snap: str, stamp: str, racy: int,
    changes: _Changes,
) -> Iterator[FileEntry]:
    """Yield the entry of every file of *files* that must be written, recording in
    *changes* what was found.

    A file whose size, modification time and mode are those of its row is not read,
    unless that time is *racy* or later (its content can have changed again within
    the same time stamp) or the file cannot be read any more.  One that was read and
    has the content of its row gets its mode and time recorded, and is written again
    only when the store is filled anew (*refill*).  Any other file is new or changed:
    its ``file`` block names the snapshot as its last change, unless the file is back
    as the snapshot before had it (*bases*).

    Args:
        root: The folder.
        store: The store, for the last change of a file that did not change.
        files: The files of the walk.
        rows: The stored rows by path.
        bases: The rows that runs of this snapshot that died kept of the snapshot
            before (``KnowledgeStore.base_rows``).
        refill: Whether every file is written again (another schema).
        snap: The snapshot of the run.
        stamp: Its time.
        racy: The modification time, in nanoseconds, from which a file was written
            less than :data:`RACY_SECONDS` before the last finished run began.
        changes: The run's record.
    """
    for path, found in files.items():
        row = rows.get(path)
        seen = (found.size, found.mtime_ns, found.mode)
        if (
            row and row.sha and not refill and (row.size, row.mtime_ns, row.mode) == seen
            and row.mtime_ns < racy and _readable(root / path, found)
        ):
            continue
        data, blob, reason = read_file(root / path, found)
        changes.read += bool(blob)  # no blob id: the file could not be read
        same = _unchanged(row, blob, found.mode, found.size, reason)
        if same and not refill:
            changes.stats[path] = (found.mode, found.mtime_ns)
            continue
        if same:
            touch = _last_touch(store, path)
            changes.kept.add(path)
        elif _unchanged(bases.get(path), blob, found.mode, found.size, reason):
            touch = _closed_touch(store, path, snap)  # a run that died had written another
        else:
            touch = (snap, stamp)
        if data is None:
            entry = unread_entry(
                path, blob, found.mode, found.size, reason, touch, found.mtime_ns,
            )
        else:
            entry = file_entry(path, blob, found.mode, data, touch, found.mtime_ns)
        changes.written.append(path)
        yield entry


def _snapshot_blocks(
    store: KnowledgeStore, rows: dict[str, FileRow], snap: str, stamp: str, parent: str,
    changes: _Changes,
) -> Iterator[Block]:
    """Yield the ``change`` block of every file that is not as the snapshot *parent* had
    it, in path order, recording each in *changes*.

    The files are told from the rows the store kept of that snapshot
    (``KnowledgeStore.base_rows``): every file that a run of the snapshot *snap* wrote
    or deleted, also a run that died, compared with what it was then.  A file of the
    first snapshot of a folder (no *parent*) is new and carries no patch.

    Args:
        store: The store.
        rows: The stored rows by path, as the snapshot leaves them.
        snap: The snapshot.
        stamp: Its time.
        parent: The snapshot before.
        changes: The run's record.
    """
    for path, before in store.base_rows().items():
        after = rows.get(path)
        if before is None and after is None:
            continue  # added and removed again while the snapshot was open
        if before and after and _unchanged(
            before, after.sha, after.mode, after.size, after.reason,
        ):
            continue  # written again as it was: a store filled anew, a change undone
        status = "added" if before is None else "removed" if after is None else "changed"
        if after and not parent:
            numbers = (str(after.lines), "0", "") if after.stored else ("-", "-", "")
        else:
            numbers = diff_texts(
                path, status, _stored_text(store, before) if before else None,
                _stored_text(store, after) if after else None,
            )
        yield _change_block(snap, stamp, parent, path, status, numbers, changes)


def _below(path: str, directories: list[str]) -> bool:
    """Whether the file at *path* lies below one of *directories* (``''``: any file does)."""
    return any(not directory or path.startswith(f"{directory}/") for directory in directories)


def _empty(store: KnowledgeStore) -> None:
    """Drop what another source left in *store*: every block but the agent's notes,
    every file and its bytes, and what it kept of a snapshot it did not close."""
    for kind in KINDS:
        if kind != "note":
            store.delete(kind=kind)
    store.delete_files([row.path for row in store.file_rows()])
    store.drop_unreferenced_blobs()
    store.close_snapshot(
        head="", previous_head="", snapshot_open="", pending_touch="[]", shallow="",
    )


def folder_block(
    root: Path, head: str, files: int, snapshots: list[str], languages: dict[str, int],
    top_dirs: list[tuple[str, int]],
) -> Block:
    """Build the single ``repo`` block summarizing the folder.

    Args:
        root: The folder.
        head: The last snapshot.
        files: Number of files.
        snapshots: The ids of every snapshot, oldest first.
        languages: Language to number of files.
        top_dirs: ``(top-level directory, files)``, most files first.
    """
    span = f" ({snapshots[0]} … {snapshots[-1]})" if snapshots else ""
    lines = [
        f"folder {root.name}",
        f"path: {root}",
        "source: a plain folder (no git repository); its history is the snapshots of the "
        "index runs",
        f"snapshot: {head or '(none)'}",
        f"files: {files}",
        f"snapshots: {len(snapshots)}{span}",
        *tree_lines(languages, top_dirs),
    ]
    return Block("repo", "repo", f"folder {root.name}", "\n".join(lines), "", head)


# ----- the run --------------------------------------------------------------------


def index_folder_locked(root: Path, store: KnowledgeStore) -> IndexReport:
    """Index the plain folder *root* into *store*: every file on the first run, the
    differences after.

    The files are those :func:`scan` finds.  A file that changed is written with
    its row, bytes, definitions, tables and blocks in one transaction, which also
    keeps the row the file had in the snapshot before
    (``KnowledgeStore.base_rows``); the removed files are deleted likewise.  The
    run then closes the snapshot, ``snap-<UTC time>``: from the kept rows it
    writes the ``change`` block of every file that is not as the snapshot before
    had it, with the diff against its content then, and the ``commit`` block that
    lists them.  A run that finds no difference records no snapshot.  A run that
    died left its snapshot open, with the rows it kept: the next run completes the
    snapshot under the same id, and its record is the one a single run would have
    written, however many runs died on the way.  The files below a directory that
    cannot be listed stay as the store holds them: the run cannot tell whether they
    are gone.

    A store that held another source (another folder of the same name, or a git
    repository) is emptied first, and a new one named for the folder like it: with
    the run's first write, so that the folder's path finds a store whose first run
    died, and as one in which no run of the folder has ended, so that the next run
    empties it again.  A store whose ``schema`` meta is before the
    current one is filled from every file, and keeps its snapshots; one whose
    ``schema`` is after it is refused and left as it is.  Such a store is of the
    current schema once every row in it was written again: a run that keeps the rows
    below a directory it cannot list leaves the ``schema`` as it is, so that the next
    run reads every file again.  (It called the store current, and what the version
    before had stored of a file that never changed again stayed for good.)

    The caller holds ``git_knowledge_index.index_lock`` on *store*, as for a
    repository.

    Args:
        root: The folder (resolved, as ``resolve_source`` returns it).
        store: The folder's store.

    Raises:
        KnowledgeError: When *root* is no directory, or a newer version of this code
            wrote *store*.
    """
    store.check_schema()  # not in the constructor alone: the caller waited for the lock
    started = time.monotonic()
    if not root.is_dir():
        raise KnowledgeError(f"{root} is not a directory")
    now = datetime.now(UTC)
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    same = (
        store.get_meta("repo") == str(root) and store.get_meta("kind") == "folder"
        and bool(store.get_meta("indexed_at"))
    )
    if not same:
        store.set_meta(
            unfinished=stamp, repo=str(root), kind="folder", origin="", indexed_at="",
        )
        _empty(store)
    parent = store.get_meta("head")
    snap = store.get_meta("snapshot_open") or now.strftime("snap-%Y%m%dT%H%M%S%fZ")
    # Both cleared when the run closes the snapshot: a run that died is told by the
    # lookups, and its changes belong to the snapshot the next run completes.
    store.set_meta(unfinished=stamp, snapshot_open=snap)
    refill = store.get_meta("schema") != SCHEMA_VERSION
    rows = {row.path: row for row in store.file_rows()}
    refilled = [index.REFILL_NOTE] if refill and rows else []
    scanned = time.time_ns()
    racy = int(store.get_meta("scanned_ns") or 0) - RACY_SECONDS * 10**9
    found = scan(root, store.path.parent.resolve())
    changes = _Changes()
    store.put_files(
        _changed_entries(
            root, store, found.files, rows, store.base_rows(), refill, snap, stamp, racy,
            changes,
        ),
        stamp, keep_base=True,
    )
    store.set_stats(changes.stats)
    unseen = [path for path in rows if path not in found.files]
    removed = [path for path in unseen if not _below(path, found.unwalked)]
    store.delete_files(removed, keep_base=True)
    schema = store.get_meta("schema") if refill and len(removed) < len(unseen) else SCHEMA_VERSION

    store.delete_shas([snap])  # what a run that died while it closed the snapshot wrote
    rows = {row.path: row for row in store.file_rows()}
    store.upsert(_snapshot_blocks(store, rows, snap, stamp, parent, changes), stamp)
    subject = ""
    if changes.numstat:
        subject = ", ".join(
            f"{changes.counts.get(status, 0)} {status}"
            for status in ("added", "changed", "removed")
        )
        commit = _snapshot_commit(snap, stamp, parent, subject, changes.numstat, {})
        store.upsert([commit_block(commit)], stamp)
    head = snap if subject else parent
    files = {path: row.sha for path, row in rows.items()}
    store.replace_kind("dir", dir_blocks(files, readme_heads(store, files), found.nested), stamp)
    languages, top_dirs = tree_stats(files)
    snapshots = [key[len("commit:"):] for key in store.keys("commit")]
    store.upsert([folder_block(root, head, len(files), snapshots, languages, top_dirs)], stamp)
    mode = "incremental" if same else "full"
    previous = parent if subject else store.get_meta("previous_head")
    store.close_snapshot(
        head=head, previous_head=previous, indexed_at=stamp, repo=str(root), mode=mode,
        unfinished="", snapshot_open="", schema=schema, kind="folder",
        scanned_ns=str(scanned),
    )
    store.drop_unreferenced_blobs()  # not before: the kept rows needed their bytes
    slug = folder_slug(root)
    register_folder(root, slug)
    nested = [
        f"left out: {path}/ ({index.NESTED_REPOSITORY})" for path in found.nested
    ]
    return IndexReport(
        repo=str(root), slug=slug, memory_dir=str(store.path.parent), store_path=str(store.path),
        mode=mode, head=head, previous_head=previous,
        seconds=round(time.monotonic() - started, 1), counts=store.counts(),
        files_total=len(files), files_indexed=len(changes.written), files_removed=len(removed),
        changed_paths=sorted(set(changes.written) - changes.kept),
        commits_indexed=int(bool(subject)),
        commits_removed=0, new_commits=[f"{snap} {subject}"] if subject else [],
        languages=languages, top_dirs=top_dirs, authors=[], tags=[], kind="folder",
        files_read=changes.read,
        notes=[*refilled, *nested, *found.notes, *unstored_notes(store)],
    )
