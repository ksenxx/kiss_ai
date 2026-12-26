# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Data providers for the remote webapp's Explorer and Source Control views.

The remote webapp's task-history panel carries a VS Code-like activity
bar with three views.  The *Explorer* view lists the workspace's files
and folders (:func:`list_directory`), and the *Source Control* view shows
the working tree's changes (:func:`git_status`) together with a graph of
the recent commits and the files each one modified (:func:`git_log`).
Every function here is a plain synchronous data provider: the daemon
(``web_server.py``) runs them on a worker thread and wraps the result in
a wire reply.  Only :func:`git_action` (the commit graph's context-menu
actions: checkout, branch, tag, cherry-pick) writes to the repository,
under its ``repo_lock``.

All git output is read in its NUL-delimited form (``-z``), so paths,
subjects and ref names come through verbatim: no C-style quoting, and
no separator a legal file name could collide with.
"""

from __future__ import annotations

import ctypes
import functools
import heapq
import operator
import os
import re
import stat
import struct
import subprocess
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.git_worktree import (
    _GIT_TIMEOUT_SECONDS,
    _for_whoever,
    _git,
    _git_command,
    _reclaim_process_lock,
    repo_lock,
)
from kiss.core import guest
from kiss.core.kiss_error import KISSError
from kiss.core.processes import run_capped

EXPLORER_EXCLUDED_NAMES: frozenset[str] = frozenset(
    {".git", ".svn", ".hg", ".DS_Store", "Thumbs.db"}
)
"""Directory entries the Explorer never lists.

Mirrors VS Code's default ``files.exclude`` (``**/.git``, ``**/.svn``,
``**/.hg``, ``**/.DS_Store``, ``**/Thumbs.db``).
"""

DIR_LISTING_MAX_ENTRIES = 2000
"""Cap on the entries of one ``listDir`` reply (the rest is truncated)."""

DIR_SORT_ORDERS: frozenset[str] = frozenset(
    {
        "name-asc", "name-desc", "created-asc", "created-desc",
        "modified-asc", "modified-desc",
    }
)
"""The ``sort`` values of ``listDir``: a key and a direction.

The key is the entry's name, its birth time (:func:`birth_time`) or its
modification time; ``name-asc`` is the order of a request naming none.
"""

_AT_FDCWD = -100
"""``statx``'s *dirfd* for "relative to the current directory" (an
absolute path ignores it)."""

_AT_SYMLINK_NOFOLLOW = 0x100
"""``statx`` flag: look at a symbolic link itself, not at what it points to."""

_FOLDER_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
"""The ``os.open`` flags of a folder that a listing reads through its descriptor."""

_LINK_TARGET_FLAGS = os.O_RDONLY | getattr(os, "O_PATH", 0)
"""The ``os.open`` flags of what a link leads to, opened to be looked at: nothing of it is read."""

_STATX_BTIME = 0x800
"""``statx`` mask bit: the birth time is wanted / was filled in."""

_STATX_SIZE = 256
"""Size of ``struct statx``, the same on every architecture; its
``stx_mask`` is the ``u32`` at offset 0."""

_STATX_BTIME_OFFSET = 80
"""Offset of ``stx_btime`` (``s64 tv_sec; u32 tv_nsec``) in ``struct statx``."""

GIT_LOG_DEFAULT_LIMIT = 50
"""Commits returned by ``gitLog`` when the client names no limit."""

GIT_LOG_MAX_LIMIT = 500
"""Hard cap on the commits one ``gitLog`` reply may carry."""

_STATUS_FIELDS_BEFORE_PATH = {"1": 7, "2": 8, "u": 9}
"""Fields between the kind and the path of a ``git status --porcelain=v2``
entry: a changed path, a renamed or copied one, a conflict."""

_SHA_RE = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")
"""A full object name (SHA-1, or SHA-256 for such repositories)."""

_NAME_STATUS_RE = re.compile(r"^[ACDMRTUXB]\d{0,3}$")
"""A ``--name-status`` code: one letter, renames/copies with a score."""

_LOG_HEADER_FIELDS = 7
"""Fields per commit header: sha, parents, author, date, refs,
subject, body (the ``%x00``-joined format string below)."""


def folder_entries(directory: Path, work_dir: str = "") -> list[tuple[str, bool, bool]]:
    """Return ``(name, is a folder, is a symbolic link)`` for every entry of *directory*.

    A link to a folder is a folder; an entry that cannot be looked at
    (a dangling link, a file deleted meanwhile) is a file.

    For a guest of the machine the folder is opened the way
    :func:`kiss.core.guest.open_file` opens one and read through that
    descriptor: a symbolic link that a program of the guest puts in its
    place once the path was checked lists nothing of anybody else's.
    A guest's link is a file whatever it points to: following it would
    tell whether a folder is there, anywhere on the machine.

    The owner's folder is read through a descriptor too where other
    users work on the machine (:func:`kiss.core.guest.open_listed`): a
    program of a guest can put such a link in a folder that is lent,
    and the names in a folder of another user are not the owner's to
    see.  The owner's link to a folder stays a folder, the one that
    was opened to tell (:func:`_linked_folder`).

    An entry that may not be shown to whoever is current
    (:func:`kiss.core.guest.browsable`) is left out: another user's
    folder, a link that leads out of a guest's own folders.

    Args:
        directory: The resolved, existing directory to read.
        work_dir: The work folder of a guest's command, as for
            :func:`kiss.core.guest.policy`; the owner needs none.

    Raises:
        OSError: When the directory cannot be read.
        kiss.core.guest.Refused: When whoever is current may not read it.
    """
    return [entry[:3] for entry in _looked_at(directory, work_dir, "name")]


def _open_listed(directory: Path, work_dir: str) -> int | None:
    """Open *directory* for a listing to read through its descriptor; ``None``: read by its name.

    A guest's as :func:`kiss.core.guest.open_file` opens a folder, the
    owner's as the file picker opens one
    (:func:`kiss.core.guest.open_listed`: by its name in an installation
    with one user).  The caller closes the descriptor.

    Raises:
        OSError: When the directory cannot be opened.
        kiss.core.guest.Refused: When whoever is current may not read it.
    """
    if guest.active():
        return guest.open_file(directory, _FOLDER_FLAGS, work_dir)
    return guest.open_listed(directory)


def _linked_folder(path: str, key: str) -> tuple[str, float]:
    """Return the folder that the owner's link *path* leads to, and the time of what it leads to.

    The folder is ``""`` for none that is shown.  The time is the one
    a listing sorted by *key* orders the link by (:func:`_time_of`); 0
    for the key ``"name"`` and where the link leads to nothing that is
    shown.

    What the link leads to is opened once and asked about as it was
    opened (:func:`kiss.core.guest.open_shown`), not looked at by the
    name of the link: a program of a guest that leads the link
    elsewhere meanwhile has the listing tell nothing of a folder of
    another user.  Linux only, as the listing through a descriptor
    that asks here.
    """
    try:
        fd = guest.open_shown(path, _LINK_TARGET_FLAGS)
    except (OSError, guest.Refused):
        return "", 0.0
    try:
        st = os.fstat(fd)
        opened = f"/proc/self/fd/{fd}"
        real = os.readlink(opened) if stat.S_ISDIR(st.st_mode) else ""
        return real, 0.0 if key == "name" else _time_of(opened, st, key == "created")
    finally:
        os.close(fd)


def _looked_at(
    directory: Path, work_dir: str, key: str,
) -> list[tuple[str, bool, bool, str, float | None]]:
    """Return the entries of :func:`folder_entries`, each with what its link leads to.

    The fourth value is the folder, the fifth the time a listing sorted
    by *key* orders the entry by.  Both are known for the owner's link
    in a listing read through a descriptor (:func:`_linked_folder`);
    for every other entry they are ``""`` and ``None``.
    """
    entries: list[tuple[str, bool, bool, str, float | None]] = []
    with guest.one_look():
        fd = _open_listed(directory, work_dir)
        try:
            # The owner's entries are asked about as those of the folder that was opened.
            owners = fd is not None and not guest.active()
            folder = os.readlink(f"/proc/self/fd/{fd}") if owners else directory
            with os.scandir(directory if fd is None else fd) as scan:
                for entry in scan:
                    path = os.path.join(folder, entry.name)
                    if not guest.browsable(path):
                        continue
                    real, when = "", None
                    try:
                        if fd is None:
                            # What the entry's path leads to, looked at: the type
                            # the folder records would also make a folder of one
                            # that cannot be (no search permission on *directory*).
                            is_dir = stat.S_ISDIR(entry.stat().st_mode)
                        elif owners and stat.S_ISLNK(entry.stat(follow_symlinks=False).st_mode):
                            real, when = _linked_folder(path, key)
                            is_dir = bool(real)
                        else:
                            is_dir = entry.is_dir(follow_symlinks=False)
                        entries.append((entry.name, is_dir, entry.is_symlink(), real, when))
                    except OSError:
                        entries.append((entry.name, False, False, "", None))
        finally:
            if fd is not None:
                os.close(fd)
    return entries


def list_directory(
    directory: Path, sort: str = "name-asc", work_dir: str = "",
) -> dict[str, Any]:
    """List *directory* for the Explorer view.

    Args:
        directory: The resolved, existing directory to list.
        sort: One of :data:`DIR_SORT_ORDERS`; anything else means
            ``"name-asc"``.  ``name`` orders the entries
            case-insensitively by name, ``created`` by birth time
            (:func:`birth_time`) and ``modified`` by modification time,
            entries with equal times by name; an entry that cannot be
            stat'ed has time 0.  ``-desc`` is the reverse of ``-asc``
            within the folders and within the files.
        work_dir: The work folder of a guest's command
            (:func:`folder_entries`); the owner needs none.

    Returns:
        ``{"entries": [...], "truncated": bool}`` where every entry is
        ``{"name", "path", "isDir"}`` (``path`` absolute; a symlinked
        folder also carries ``"real"``, its resolved target), folders
        first, each group in the *sort* order, names in
        :data:`EXPLORER_EXCLUDED_NAMES` skipped, and at most
        :data:`DIR_LISTING_MAX_ENTRIES` entries kept (the first of
        that order).

    Raises:
        OSError: When the directory cannot be read.
        kiss.core.guest.Refused: When a guest may not read it.
    """
    dirs: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    key, _, direction = (sort if sort in DIR_SORT_ORDERS else "name-asc").partition("-")
    linked: dict[str, float] = {}  # the time of what a link leads to, where it was opened
    for name, is_dir, is_link, real, when in _looked_at(directory, work_dir, key):
        if name in EXPLORER_EXCLUDED_NAMES:
            continue
        if when is not None:
            linked[name] = when
        entry = directory / name
        item = {"name": name, "path": str(entry), "isDir": is_dir}
        if is_dir and is_link:
            # The link's real target lets the Explorer recognise a
            # symlink cycle (a folder that is its own ancestor).
            try:
                item["real"] = real or str(entry.resolve())
            except (OSError, RuntimeError):
                pass
        (dirs if is_dir else files).append(item)
    descending = direction == "desc"
    # The times of entries listed through the folder itself are read through it.
    dir_fd = _open_listed(directory, work_dir) if key != "name" else None
    try:
        entries = (
            _sort_entries(dirs, key, descending, dir_fd, linked)
            + _sort_entries(files, key, descending, dir_fd, linked)
        )
    finally:
        if dir_fd is not None:
            os.close(dir_fd)
    truncated = len(entries) > DIR_LISTING_MAX_ENTRIES
    return {
        "entries": entries[:DIR_LISTING_MAX_ENTRIES],
        "truncated": truncated,
    }


def _entry_sort_key(item: dict[str, Any]) -> tuple[str, str]:
    """Sort key: case-insensitive name, then exact name for stability."""
    name: str = item["name"]
    return (name.casefold(), name)


def _sort_entries(
    items: list[dict[str, Any]],
    key: str,
    descending: bool,
    dir_fd: int | None,
    linked: dict[str, float],
) -> list[dict[str, Any]]:
    """Order one group (the folders or the files) of a listing.

    *key* is ``"name"``, ``"created"`` or ``"modified"``.  A time order
    sorts the name-ordered group by time with a stable sort, so entries
    with equal times are in name order; *descending* reverses the group.
    *dir_fd* is the open folder of a listing read through its
    descriptor and *linked* the times of its links
    (:func:`_entry_time`).
    """
    ordered = sorted(items, key=_entry_sort_key)
    if key != "name":
        ordered.sort(
            key=functools.partial(
                _entry_time, created=key == "created", dir_fd=dir_fd, linked=linked,
            ),
        )
    if descending:
        ordered.reverse()
    return ordered


def _entry_time(
    item: dict[str, Any], created: bool, dir_fd: int | None, linked: dict[str, float],
) -> float:
    """Return when the entry *item* was created (*created*) or last modified.

    Seconds since the epoch, read through a symlink (the listing shows
    a linked folder as a folder); 0 for an entry that cannot be stat'ed
    (a dangling link, a file deleted meanwhile).  Where no birth time
    is known the inode change time stands in for it.

    *dir_fd* is the open folder of a listing that is read through its
    descriptor (:func:`_open_listed`: a guest's, and the owner's where
    other users work on the machine): the entry is looked at by its
    name in that folder.  A guest's link is not followed, so the order
    tells nothing of a file the guest may not read.  The owner's is as
    old as what it leads to, as in a listing by name: *linked* holds
    that time by the entry's name, read when the listing opened what
    the link led to (:func:`_linked_folder`).  A link that the listing
    did not open, one put in the place of a file since, is not
    followed here either.
    """
    when = linked.get(item["name"])
    if when is not None:
        return when
    path: str = item["path"] if dir_fd is None else item["name"]
    try:
        st = os.stat(path, dir_fd=dir_fd, follow_symlinks=dir_fd is None)
        return _time_of(path, st, created, dir_fd)
    except OSError:
        return 0.0


def _time_of(path: str, st: os.stat_result, created: bool, dir_fd: int | None = None) -> float:
    """Return when the file at *path* with the status *st* was created (*created*) or modified.

    Where no birth time is known (:func:`birth_time`, which takes
    *dir_fd* too) the inode change time stands in for it.
    """
    if not created:
        return st.st_mtime
    born = birth_time(path, st, dir_fd)
    return st.st_ctime if born is None else born


def birth_time(path: str, st: os.stat_result, dir_fd: int | None = None) -> float | None:
    """Return when the file at *path* was created, or ``None`` when unknown.

    The stat result's ``st_birthtime`` where it has one (macOS,
    Windows).  On Linux, where it has none, the ``statx`` system call
    of libc (through ctypes), which follows a symlink as ``os.stat``
    does.

    Args:
        path: The file's path.
        st: The file's ``os.stat`` result.
        dir_fd: An open folder that *path* is a name in; the entry is
            then looked at there, a symbolic link as itself.

    Returns:
        Seconds since the epoch; ``None`` when libc has no ``statx``,
        the call fails, or the file system records no birth time.
    """
    born = getattr(st, "st_birthtime", None)
    if born is not None:
        return float(born)
    statx = _libc_statx()
    if statx is None:
        return None
    buf = ctypes.create_string_buffer(_STATX_SIZE)
    where, flags = (_AT_FDCWD, 0) if dir_fd is None else (dir_fd, _AT_SYMLINK_NOFOLLOW)
    if statx(where, os.fsencode(path), flags, _STATX_BTIME, buf) != 0:
        return None
    (mask,) = struct.unpack_from("=I", buf, 0)
    if not mask & _STATX_BTIME:
        return None
    seconds, nanoseconds = struct.unpack_from("=qI", buf, _STATX_BTIME_OFFSET)
    return float(seconds + nanoseconds / 1e9)


@functools.cache
def _libc_statx() -> Any:
    """Return libc's ``statx`` function, or ``None`` when libc has none.

    The handle is looked up once per process.
    """
    try:
        statx = ctypes.CDLL(None).statx
    except (OSError, AttributeError):
        return None
    statx.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint, ctypes.c_void_p,
    ]
    statx.restype = ctypes.c_int
    return statx


def _chomp(text: str) -> str:
    """Drop exactly the line terminator git appends to a single-line value.

    Unlike ``str.strip()`` this preserves whitespace that is part of the
    value — a directory named ``repo `` (trailing space) is legal.
    """
    return text[:-1] if text.endswith("\n") else text


def repo_root(work_dir: str) -> str:
    """Return the git repository top level containing *work_dir*.

    Args:
        work_dir: A directory inside (or at the root of) a repository.

    Returns:
        The absolute top-level path, or ``""`` when *work_dir* is not
        inside a git work tree (or git failed).
    """
    result = _git("rev-parse", "--show-toplevel", cwd=work_dir)
    if result.returncode != 0:
        return ""
    # git answers "C:/Users/..." on Windows; keep every path the
    # explorer hands out in the native form.
    return os.path.normpath(_chomp(result.stdout))


def _same_dir(a: str, b: str) -> bool:
    """Whether *a* and *b* name the same directory (symlinks resolved)."""
    try:
        return os.path.realpath(a) == os.path.realpath(b)
    except (OSError, ValueError):
        return a == b


def git_worktrees(repo: str) -> list[dict[str, Any]]:
    """List every worktree of the repository *repo* belongs to.

    Args:
        repo: The top level of one worktree of the repository.

    Returns:
        One row per worktree, the main worktree first (git's order):
        ``{"path", "name", "head", "branch", "detached", "current"}``
        where ``name`` is the folder's base name, ``branch`` the short
        branch name (``""`` when detached), and ``current`` marks the
        worktree *repo* itself is.  Bare worktrees, worktrees git
        reports as ``prunable`` and worktrees whose folder is gone are
        skipped; a ``locked`` worktree is kept even while its folder
        is unavailable (a checkout on unmounted media) so its head
        still shows in the graph.  An unborn worktree (git prints an
        all-zero ``HEAD``) has ``head == ""``.  When ``git worktree
        list`` fails the list holds *repo* alone.
    """
    # -z terminates every attribute with NUL (records with two), which
    # is the only way a path containing a newline survives.
    result = _git("worktree", "list", "--porcelain", "-z", cwd=repo)
    rows: list[dict[str, Any]] = []
    if result.returncode == 0:
        for record in result.stdout.split("\0\0"):
            row = _parse_worktree_record(record)
            if row is None or row.pop("bare") or row.pop("prunable"):
                continue
            if guest.readable(row["path"], repo):
                # A guest's repository names a folder the guest may not
                # read: looking at it would tell whether it is there.
                continue
            if not row.pop("locked") and not os.path.isdir(row["path"]):
                continue
            row["current"] = _same_dir(row["path"], repo)
            rows.append(row)
    if not any(r["current"] for r in rows) and not _is_bare(repo):
        # An old git, or a repository whose worktree list does not name
        # this checkout: the current worktree is still what the view
        # asked about.  (A bare repository has no worktree to add.)
        head = _git("rev-parse", "--verify", "--quiet", "HEAD", cwd=repo)
        branch = _git("symbolic-ref", "--short", "-q", "HEAD", cwd=repo)
        rows.insert(
            0,
            {
                "path": repo,
                "name": os.path.basename(repo.rstrip("/\\")) or repo,
                "head": _chomp(head.stdout) if head.returncode == 0 else "",
                "branch": (
                    _chomp(branch.stdout) if branch.returncode == 0 else ""
                ),
                "detached": branch.returncode != 0,
                "current": True,
            },
        )
    return rows


def _is_unborn_head(value: str) -> bool:
    """Whether *value* is the all-zero object id ``git worktree list``
    prints as the HEAD of an unborn branch (40 digits for SHA-1
    repositories, 64 for SHA-256 ones)."""
    return bool(value) and set(value) == {"0"}


def _is_bare(repo: str) -> bool:
    """Whether *repo* is a bare repository (no working tree)."""
    result = _git("rev-parse", "--is-bare-repository", cwd=repo)
    return result.returncode == 0 and _chomp(result.stdout) == "true"


def _parse_worktree_record(record: str) -> dict[str, Any] | None:
    """Parse one ``git worktree list --porcelain -z`` record.

    Every attribute (``worktree <path>``, ``HEAD <sha>``, ``branch
    <ref>``, ``detached``, ``bare``, ``locked [<reason>]``, ``prunable
    <reason>``) is one NUL-terminated line of the record.
    """
    path = ""
    head = ""
    branch = ""
    flags = {"detached": False, "bare": False, "locked": False, "prunable": False}
    for line in record.split("\0"):
        if not line:
            continue
        label, _, value = line.partition(" ")
        if label == "worktree":
            # git prints "C:/Users/..." on Windows; the change rows
            # (``Path(repo) / rel``) are native, so make the worktree
            # path native too or the two never compare equal.
            path = os.path.normpath(value)
        elif label == "HEAD":
            head = "" if _is_unborn_head(value) else value
        elif label == "branch":
            branch = value[11:] if value.startswith("refs/heads/") else value
        elif label in flags:
            flags[label] = True
    if not path:
        return None
    return {
        "path": path,
        "name": os.path.basename(path.rstrip("/\\")) or path,
        "head": head,
        "branch": branch,
        **flags,
    }


def git_status(work_dir: str) -> dict[str, Any]:
    """Describe the working-tree changes of the repository at *work_dir*.

    Every worktree of the repository is reported, not just the one
    *work_dir* is in: a worktree task's edits live in its own checkout
    under ``.kiss-worktrees/`` and would otherwise be invisible.

    Args:
        work_dir: A directory inside the repository.

    Returns:
        On success ``{"repo", "branch", "changes": [...], "worktrees":
        [...]}``.  ``changes`` are the CURRENT worktree's changes
        (the one containing *work_dir*): each change is ``{"path",
        "absPath", "status", "group"}`` plus ``"origPath"`` for
        renames/copies.  ``status`` is a VS Code style letter (``M``
        modified, ``A`` added, ``D`` deleted, ``R`` renamed, ``C``
        copied, ``U`` untracked, ``!`` conflict, ``T`` type change)
        and ``group`` is ``"merge"``, ``"staged"`` or ``"changes"``.  A
        path that is both staged and modified again appears once per
        group.  ``worktrees`` lists every worktree (main first) as
        ``{"path", "name", "head", "branch", "detached", "current",
        "changes"}`` with the same change rows; a worktree whose
        status cannot be read carries ``"error"`` instead of
        ``changes``.  A worktree's ``head``, ``branch``, ``detached``
        and ``changes`` (and the reply's ``branch`` and ``changes``,
        the current worktree's) are what ONE ``git status`` read, so a
        checkout or a commit landing during the poll never puts the
        changes of one commit under another.  (The one thing ``git
        status`` cannot tell, a branch named ``(detached)`` from a
        detached HEAD, ``git worktree list`` tells for the same
        commit.)  On failure ``{"error": <message>}``.

        Where several users share the machine, who else can write a
        repository is read once for the whole reply
        (:func:`kiss.core.guest.one_look`), not once per git command.
    """
    with guest.one_look():
        repo = repo_root(work_dir)
        if not repo:
            return {"error": f"Not a git repository: {work_dir}"}
        status = _porcelain_status(repo)
        if status.returncode != 0:
            return {"error": status.stderr.strip() or "git status failed"}
        current = parse_porcelain_status(status.stdout, repo)
        worktrees = git_worktrees(repo)
        for wt in worktrees:
            if wt["current"]:
                current = _on_its_branch(wt, current)
                wt.update(current)
                continue
            other = _porcelain_status(wt["path"])
            if other.returncode != 0:
                wt["error"] = other.stderr.strip() or "git status failed"
                continue
            wt.update(_on_its_branch(wt, parse_porcelain_status(other.stdout, wt["path"])))
    return {
        "repo": repo,
        "branch": "HEAD" if current["detached"] else current["branch"],
        "changes": current["changes"],
        "worktrees": worktrees,
    }


# What ``git status`` prints as the branch of a detached HEAD.
_DETACHED = "(detached)"


def _on_its_branch(wt: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Tell a branch named ``(detached)`` from a detached HEAD in *state*.

    *state* is what ``git status`` read in worktree *wt*.  ``(detached)``
    is a legal branch name, and ``git status`` prints the same line for
    a HEAD on that branch as for a detached one; ``git worktree list``
    (the row *wt*) tells the two apart.  Its word counts only for the
    commit the status read, so a checkout landing between the two
    reads puts no branch on another commit.
    """
    if state["detached"] and wt["branch"] == _DETACHED and wt["head"] == state["head"]:
        return {**state, "branch": _DETACHED, "detached": False}
    return state


def _porcelain_status(worktree: str) -> subprocess.CompletedProcess[str]:
    """Run ``git status --porcelain=v2 --branch -z`` in *worktree* without taking ``index.lock``.

    A plain ``git status`` refreshes stale index entries and writes the
    index back under ``index.lock``; from this background poll that
    lock would make a task's concurrent ``git add`` or ``git commit``
    in the same worktree fail with "index.lock: File exists".
    ``--no-optional-locks`` skips the write (the output is the same).
    ``--branch`` has the one git name HEAD's commit and branch beside
    the changes; ``--no-ahead-behind`` spares it the walk that counts
    the commits between the branch and its upstream.
    """
    return _git(
        "--no-optional-locks", "status", "--porcelain=v2", "--branch", "--no-ahead-behind",
        "-z", "--untracked-files=all",
        cwd=worktree,
    )


def parse_porcelain_status(text: str, repo: str) -> dict[str, Any]:
    """Parse ``git status --porcelain=v2 --branch -z`` output: one worktree's state.

    Args:
        text: The NUL-separated porcelain output.
        repo: Absolute worktree root used to build ``absPath``.

    Returns:
        ``{"head", "branch", "detached", "changes"}``: the commit HEAD
        names (``""`` before the first commit), the short branch name
        (``""`` when detached, which git prints as ``(detached)``; a
        branch of that name reads the same, and :func:`git_status`
        tells the two apart) and
        the change rows described by :func:`git_status`: the tracked
        paths in path order, then the untracked ones.
    """
    state: dict[str, Any] = {"head": "", "branch": "", "detached": False}
    tracked: list[dict[str, Any]] = []
    untracked: list[dict[str, Any]] = []
    tokens = text.split("\0")
    i = 0
    while i < len(tokens):
        kind, _, rest = tokens[i].partition(" ")
        i += 1
        if kind == "#":
            label, _, value = rest.partition(" ")
            if label == "branch.oid":
                state["head"] = "" if value == "(initial)" else value
            elif label == "branch.head":
                state["detached"] = value == _DETACHED
                state["branch"] = "" if state["detached"] else value
            continue
        if kind == "?":
            untracked.append(_change_row(rest, str(Path(repo) / rest), "U", "changes", ""))
            continue
        if kind not in _STATUS_FIELDS_BEFORE_PATH:
            continue  # the empty token after the last NUL
        fields = rest.split(" ", _STATUS_FIELDS_BEFORE_PATH[kind])
        path = fields[-1]
        abs_path = str(Path(repo) / path)
        if kind == "u":
            tracked.append(_change_row(path, abs_path, "!", "merge", ""))
            continue
        orig_path = ""
        if kind == "2" and i < len(tokens):
            # A rename/copy entry is followed by the original path as
            # its own NUL-terminated token.
            orig_path = tokens[i]
            i += 1
        index_code, tree_code = fields[0][:1], fields[0][1:2]
        # Only the side that IS the rename/copy carries the original
        # path: for ``RM`` the staged row is the rename, the unstaged
        # row is a plain modification of the new name.
        if index_code != ".":
            tracked.append(
                _change_row(
                    path, abs_path, index_code, "staged",
                    orig_path if index_code in "RC" else "",
                )
            )
        if tree_code != ".":
            tracked.append(
                _change_row(
                    path, abs_path, tree_code, "changes",
                    orig_path if tree_code in "RC" else "",
                )
            )
    # Git lists the conflicts after the other tracked paths.
    tracked.sort(key=operator.itemgetter("path"))
    state["changes"] = tracked + untracked
    return state


def _change_row(
    path: str, abs_path: str, status: str, group: str, orig_path: str,
) -> dict[str, Any]:
    """Build one change row of a ``gitStatus`` reply."""
    row: dict[str, Any] = {
        "path": path,
        "absPath": abs_path,
        "status": status,
        "group": group,
    }
    if orig_path:
        row["origPath"] = orig_path
    return row


def git_log(
    work_dir: str, limit: int = GIT_LOG_DEFAULT_LIMIT,
) -> dict[str, Any]:
    """Describe the recent commits of the repository at *work_dir*.

    Args:
        work_dir: A directory inside the repository.
        limit: Maximum number of commits (clamped to
            ``1..GIT_LOG_MAX_LIMIT``).

    Returns:
        On success ``{"repo", "head", "commits": [...]}`` where each
        commit is ``{"sha", "shortSha", "parents", "author", "date",
        "refs", "subject", "message", "files"}`` (``message`` is the
        full commit message, ``subject`` its first line); ``files`` lists
        ``{"path", "status"}`` (``status`` the ``--name-status``
        letter, ``origPath`` added for renames/copies) and ``refs`` the
        decorations (branches, tags, ``HEAD -> branch``).  A merge
        commit lists its changes against its FIRST parent, like VS
        Code's graph does.  Commits come newest first in
        ``--date-order`` (no parent before all its children), which is
        what the client's lane graph relies on.  The log starts from
        the HEAD of EVERY worktree of the repository (``worktrees``
        lists them as ``{"path", "name", "head", "branch",
        "detached", "current"}``), so a worktree task's commits show
        in the graph beside the main checkout's.  A repository without
        commits yields an empty list.  On failure ``{"error": <message>}``.
    """
    repo = repo_root(work_dir)
    if not repo:
        return {"error": f"Not a git repository: {work_dir}"}
    limit = max(1, min(int(limit), GIT_LOG_MAX_LIMIT))
    worktrees = git_worktrees(repo)
    # The reply's head is the current worktree's row's: read on its own
    # it named another commit than the row whenever one landed between
    # the two reads.
    head_sha = next((wt["head"] for wt in worktrees if wt["current"]), "")
    if not head_sha:
        head = _git("rev-parse", "--verify", "--quiet", "HEAD", cwd=repo)
        if head.returncode != 0 and (head.returncode != 1 or head.stderr.strip()):
            # --verify --quiet exits 1 silently when HEAD names nothing (an
            # unborn branch, handled below).  Any other failure is real.
            return {"error": head.stderr.strip() or "git rev-parse HEAD failed"}
    # Every worktree head is a start of the walk -- the current one
    # first.  An unborn worktree (head "") contributes nothing; when
    # all of them are unborn the graph is empty.
    starts = [head_sha] if head_sha else []
    for wt in worktrees:
        if wt["head"] and wt["head"] not in starts:
            starts.append(wt["head"])
    if not starts:
        return {"repo": repo, "head": "", "commits": [], "worktrees": worktrees}
    result, modern = _log_from(repo, starts, limit)
    if result.returncode != 0:
        return {"error": result.stderr.strip() or "git log failed"}
    commits: list[dict[str, Any]] = []
    seen: set[str] = set()
    for commit in parse_git_log(result.stdout):
        if commit["sha"] in seen:
            continue
        seen.add(commit["sha"])
        commits.append(commit)
    # ``--max-count`` is a global cap: a worktree head far behind the
    # others can be cut off although it was a start.  The graph promises
    # every worktree's head, so a missing one is fetched on its own and
    # appended, in worktree order: a head may land above its child, which
    # :func:`_children_first` puts right.
    for sha in starts:
        if sha in seen:
            continue
        one = _log_from(repo, [sha], 1)[0]
        if one.returncode != 0:
            continue
        for commit in parse_git_log(one.stdout):
            if commit["sha"] not in seen:
                seen.add(commit["sha"])
                commits.append(commit)
    merges = {commit["sha"]: commit for commit in commits if len(commit["parents"]) > 1}
    if merges and not modern:
        # An old git's ``-m`` lists a merge once per parent whose diff is
        # not empty, so the row kept above need not be the first-parent
        # one.  Without a walk ``--first-parent`` only restricts ``-m`` to
        # that one diff (in the walk it would drop the side branches).
        first = _log_from(repo, list(merges), len(merges), "--no-walk", "--first-parent")[0]
        if first.returncode != 0:
            return {"error": first.stderr.strip() or "git log failed"}
        for row in parse_git_log(first.stdout):
            merges[row["sha"]]["files"] = row["files"]
    return {
        "repo": repo,
        "head": head_sha,
        "commits": _children_first(commits),
        "worktrees": worktrees,
    }


def _children_first(commits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return *commits* ordered so that no commit precedes one of its listed children.

    Otherwise the order is the given one: of the commits whose listed
    children are all placed, the earliest in *commits* comes next, so a
    list already in such an order (one ``--date-order`` walk) comes back
    unchanged.
    """
    index = {commit["sha"]: i for i, commit in enumerate(commits)}
    waiting = [0] * len(commits)  # listed children not placed yet
    for commit in commits:
        for parent in commit["parents"]:
            if parent in index:
                waiting[index[parent]] += 1
    ready = [i for i, count in enumerate(waiting) if not count]  # ascending: a heap
    ordered: list[dict[str, Any]] = []
    while ready:
        commit = commits[heapq.heappop(ready)]
        ordered.append(commit)
        for parent in commit["parents"]:
            if parent in index:
                waiting[index[parent]] -= 1
                if not waiting[index[parent]]:
                    heapq.heappush(ready, index[parent])
    return ordered


def _log_from(
    repo: str, starts: list[str], limit: int, *options: str,
) -> tuple[subprocess.CompletedProcess[str], bool]:
    """Run the ``git log`` :func:`git_log` parses, walking from *starts*.

    Returns what :func:`_first_parent_merge` does.  On an old git the
    merge rows come from ``-m``, which prints a merge once per parent
    whose diff is not empty; the sha de-duplication in :func:`git_log`
    folds them back into one row, whose files it then lists with the
    *options* ``--no-walk --first-parent``.
    """
    fmt = "%x00".join(("%H", "%P", "%an", "%aI", "%D", "%s", "%B"))
    args = (
        "log",
        "-z",
        "--date-order",
        "--no-show-signature",
        f"--max-count={limit}",
        "--name-status",
        f"--format={fmt}",
        *options,
    )
    return _first_parent_merge(repo, args, (*starts, "--"))


def parse_git_log(text: str) -> list[dict[str, Any]]:
    """Parse the ``git log -z --name-status`` stream produced by :func:`git_log`.

    The stream is a flat sequence of NUL-separated tokens.  Each commit
    starts with seven header tokens (``sha``, ``parents``, ``author``,
    ``date``, ``refs``, ``subject``, ``message``); ``-z`` then terminates the header
    with a NUL and, when the commit touched files, git emits a newline
    plus ``STATUS`` / ``path`` token pairs (``R100`` / ``old`` / ``new``
    triples for renames and copies).  A token that is not a status code
    starts the next commit's header, so no separator ever has to be
    found inside a path or subject.

    Args:
        text: The raw ``git log`` output.

    Returns:
        The commit rows described by :func:`git_log`.
    """
    tokens = text.split("\0")
    commits: list[dict[str, Any]] = []
    i = 0
    while i + _LOG_HEADER_FIELDS <= len(tokens):
        sha, parents, author, date, refs, subject, body = tokens[i : i + _LOG_HEADER_FIELDS]
        if not _SHA_RE.match(sha):
            break
        i += _LOG_HEADER_FIELDS
        files: list[dict[str, Any]] = []
        while i < len(tokens):
            status = tokens[i].lstrip("\n")
            if not _NAME_STATUS_RE.match(status):
                break
            i += 1
            entry: dict[str, Any] = {"status": status[:1]}
            # A status must be followed by its path(s); a stream cut
            # short (empty trailing token) ends the file list instead.
            if status[0] in "RC":
                if i + 1 >= len(tokens) or not tokens[i + 1]:
                    break
                entry["origPath"] = tokens[i]
                entry["path"] = tokens[i + 1]
                i += 2
            else:
                if i >= len(tokens) or not tokens[i]:
                    break
                entry["path"] = tokens[i]
                i += 1
            files.append(entry)
        commits.append(
            {
                "sha": sha,
                "shortSha": sha[:7],
                "parents": parents.split() if parents else [],
                "author": author,
                "date": date,
                # %D joins decorations with ", "; ref names never contain
                # a space, so that separator is unambiguous (a name with
                # a comma, e.g. "topic,comma", survives).
                "refs": [r for r in refs.split(", ") if r],
                "subject": subject,
                # %B is the raw message (subject, blank line, body);
                # "Copy Commit Message" copies all of it like VS Code.
                "message": body.strip("\n"),
                "files": files,
            }
        )
    return commits


GIT_SHOW_MAX_BYTES = 4 * 1024 * 1024
"""Cap on the text one ``gitShow`` reply may carry (a huge diff is cut)."""

_REF_NAME_RE = re.compile(r"[^\s~^:?*\[\\]+")
"""A branch / tag name candidate (the whole string): no whitespace or ref-forbidden chars."""

_REVISION_RE = re.compile(r"[^\s\\]+")
"""A revision the user typed (the whole string: ``main``, ``v1``, ``HEAD~2``, ``abc123^``)."""


def _truncate(text: str) -> str:
    """Cut *text* to :data:`GIT_SHOW_MAX_BYTES` of UTF-8.

    For output that is small in every normal case (a hook's chatter in
    :func:`git_action`): the cap bounds what goes on the wire, so it
    counts encoded bytes, not characters (a diff of emoji or CJK text
    is up to four bytes a character).  Git output is decoded with
    ``surrogateescape`` (a non-UTF-8 file name survives as lone
    surrogates); the cut keeps those and only a multi-byte sequence
    split by the cut itself turns into (at most three) such surrogates.
    Output that can be huge (a patch, a blob) never reaches this: it is
    streamed through :func:`_git_head`, which reads at most the cap
    and kills git.
    """
    data = text.encode("utf-8", "surrogateescape")
    if len(data) <= GIT_SHOW_MAX_BYTES:
        return text
    return data[:GIT_SHOW_MAX_BYTES].decode("utf-8", "surrogateescape")


_GIT_STDERR_MAX_BYTES = 64 * 1024
"""Stderr kept of a streamed git command, for its error message."""


def _git_head(
    *args: str, cwd: str, env: dict[str, str] | None = None,
) -> tuple[str, bool, str]:
    """Run ``git *args*`` whose output may be huge; keep the first :data:`GIT_SHOW_MAX_BYTES`.

    Stdout is streamed and git is killed once the cap is read
    (``truncated``), so a 1 GiB blob or a patch adding a huge generated
    file costs the daemon the cap, not the output.  The kept prefix is
    the first cap bytes exactly, decoded as :func:`_git` decodes
    (``surrogateescape``): both sides of a diff of one unchanged
    non-UTF-8 file come back equal, and the text encodes back to at
    most the cap (see :func:`_truncate`).  Git's stderr and status are
    kept too: a git that failed is reported, a git the cap killed is
    not a failure.  *env* adds variables for this call (as in
    :func:`~kiss.agents.sorcar.git_worktree._git`).

    Returns:
        ``(text, truncated, error)``; *error* is git's (bounded) stderr,
        a timeout, or why git could not start, and then *text* is empty.
    """
    cmd, full_env = _git_command(args, cwd)
    full_env.update(env or {})
    try:
        cmd, full_env = _for_whoever(cmd, cwd, full_env, env)  # as every git of the daemon
        out = run_capped(
            cmd,
            limit=GIT_SHOW_MAX_BYTES,
            timeout=_GIT_TIMEOUT_SECONDS,
            env=full_env,
            keep_stderr=_GIT_STDERR_MAX_BYTES,
        )
    except (OSError, ValueError) as exc:  # ValueError: a NUL byte in an argument
        return "", False, f"git could not start: {exc}"
    if out.timed_out:
        return "", False, f"git timed out after {_GIT_TIMEOUT_SECONDS:g}s"
    if out.returncode != 0 and not out.truncated:
        return "", False, out.stderr.strip() or f"git exited with status {out.returncode}"
    return out.stdout.decode("utf-8", "surrogateescape"), out.truncated, ""


def _valid_sha(sha: str) -> bool:
    """Whether *sha* looks like an object name or a short prefix of one."""
    return bool(re.fullmatch(r"[0-9a-fA-F]{4,64}", sha))


def _commit_of(repo: str, rev: str) -> str:
    """Return the full name of the commit *rev* resolves to, or ``""`` when it names none."""
    result = _git("rev-parse", "--verify", "--quiet", rev + "^{commit}", cwd=repo)
    return _chomp(result.stdout) if result.returncode == 0 else ""


def _repo_and_sha(work_dir: str, sha: str) -> tuple[str, dict[str, Any] | None]:
    """Return *work_dir*'s repository and ``None``, or ``""`` and the error reply.

    The preamble of every commit command: *work_dir* must be inside a
    repository and *sha* must look like a commit id (:func:`_valid_sha`).
    """
    repo = repo_root(work_dir)
    if not repo:
        return "", {"error": f"Not a git repository: {work_dir}"}
    if not _valid_sha(sha):
        return "", {"error": f"Not a commit id: {sha}"}
    return repo, None


def _first_parent_merge(
    repo: str,
    args: tuple[str, ...],
    revs: tuple[str, ...],
) -> tuple[subprocess.CompletedProcess[str], bool]:
    """Run ``git <args> <merge option> <revs>`` with a merge shown against its first parent.

    Returns the completed process and whether git knew
    ``--diff-merges=first-parent`` (git >= 2.31).  An older git rejects
    it and gets ``-m`` instead: a log walk then lists a merge once per
    parent it differs from, which :func:`git_log` puts right.  The option
    goes BEFORE *revs*, which end with ``--`` and any pathspec: after
    ``--`` git would read it as a path.
    """
    result = _git(*args, "--diff-merges=first-parent", *revs, cwd=repo)
    if result.returncode != 0 and "diff-merges" in result.stderr:
        return _git(*args, "-m", *revs, cwd=repo), False
    return result, True


def git_show(work_dir: str, sha: str, path: str = "") -> dict[str, Any]:
    """Describe one commit: its patch, or one file's content at that commit.

    Backs the commit graph's "Open Changes" (the whole commit, or a
    single file's change when *path* is given); "Open File" is
    :func:`git_file_at`.

    Args:
        work_dir: A directory inside the repository.
        sha: The commit (a full or abbreviated object name).
        path: When given, restrict the patch to this repository-relative
            path.

    Returns:
        ``{"repo", "sha", "subject", "text", "truncated"}`` where
        ``text`` is ``git show`` output (header + stat + unified diff,
        a merge against its first parent), or ``{"error": <message>}``.
    """
    repo, error = _repo_and_sha(work_dir, sha)
    if error:
        return error
    if path.startswith("/"):
        return {"error": f"Not a repository path: {path}"}
    # The subject lookup also validates the commit and probes whether
    # this git knows ``--diff-merges`` (see :func:`_first_parent_merge`)
    # before the patch is streamed.  ``-s`` keeps the probe from
    # printing the merge's diff.
    subject, modern = _first_parent_merge(repo, ("log", "-1", "-s", "--format=%s"), (sha, "--"))
    if subject.returncode != 0:
        return {"error": subject.stderr.strip() or f"Unknown commit: {sha}"}
    # ``show`` on an old git needs ``--first-parent`` to restrict ``-m``
    # to the one diff.
    merge_option = ("--diff-merges=first-parent",) if modern else ("--first-parent", "-m")
    # --literal-pathspecs: a file literally named ``:(glob)*.txt`` or
    # ``*.py`` is that one file, not a pattern (``--`` only ends option
    # parsing, it does not switch pathspec magic off); after ``--`` a
    # name such as ``--all`` is a path too.  Streamed: a commit that
    # added a huge generated file costs the daemon the cap, not the
    # patch.
    revs = (sha, "--", path) if path else (sha, "--")
    text, truncated, err = _git_head(
        "--literal-pathspecs",
        "show",
        "--no-color",
        "--no-show-signature",
        "--format=medium",
        "--stat",
        "--patch",
        *merge_option,
        *revs,
        cwd=repo,
    )
    if err:
        return {"error": err}
    return {
        "repo": repo,
        "sha": sha,
        "subject": _chomp(subject.stdout),
        "text": text,
        "truncated": truncated,
    }


def git_file_at(work_dir: str, sha: str, path: str) -> dict[str, Any]:
    """Return the content of *path* as committed in *sha*.

    Backs "Open File" on a file row of an expanded commit: VS Code opens
    the file at that revision (read-only), labelled ``name (shortSha)``.

    Args:
        work_dir: A directory inside the repository.
        sha: The commit.
        path: Repository-relative path of the file.

    Returns:
        ``{"repo", "sha", "path", "text", "truncated"}`` or
        ``{"error": <message>}`` (also for a binary blob).
    """
    repo, error = _repo_and_sha(work_dir, sha)
    if error:
        return error
    if not path or path.startswith("/"):
        return {"error": f"Not a repository path: {path}"}
    text, truncated, err = _blob_text(repo, f"{sha}:{path}")
    if text is None:
        return {"error": err or f"No {path} in commit {sha[:8]}"}
    return {
        "repo": repo,
        "sha": sha,
        "path": path,
        "text": text,
        "truncated": truncated,
    }


def _blob_text(repo: str, spec: str) -> tuple[str | None, bool, str]:
    """Content of the blob ``rev:path`` *spec*, or ``None`` when absent.

    Returns ``(text, truncated, "")`` for a text blob (at most
    :data:`GIT_SHOW_MAX_BYTES` of it, ``truncated`` when there was
    more), ``(None, False, "")`` when the path does not exist at that
    revision or is a folder there, and ``(None, False, <message>)``
    for a binary blob or any other git failure.  Streamed: a 1 GiB
    blob costs the daemon the cap, not the blob.
    """
    if _git("cat-file", "-t", spec, cwd=repo).stdout == "tree\n":
        # ``git show`` would print the folder's listing as the file's text.
        return None, False, ""
    # A missing path is told from a failure by git's message, which only
    # the C locale keeps untranslated.
    text, truncated, err = _git_head("show", spec, cwd=repo, env={"LC_ALL": "C"})
    if err:
        if "does not exist" in err or "exists on disk, but not in" in err:
            return None, False, ""
        return None, False, err
    return _text_side(text, truncated, spec.split(":", 1)[-1])


def _text_side(text: str, truncated: bool, path: str) -> tuple[str | None, bool, str]:
    """Return *text* as one side of a diff (see :func:`_blob_text`), or *path*'s binary error.

    Binary means a NUL among the first 8 KiB of bytes, git's own test.
    *text* was decoded with ``surrogateescape``, so its first 8192
    characters encode back to at least its first 8192 bytes, exactly.
    """
    if b"\0" in text[:8192].encode("utf-8", "surrogateescape")[:8192]:
        return None, False, f"Cannot display binary file: {path}"
    return text, truncated, ""


def _worktree_file_text(repo: str, path: str) -> tuple[str | None, bool, str]:
    """Content of the working-tree file *path* under *repo* (see :func:`_blob_text`).

    *path* is a :func:`_repo_relative` one.  A symbolic link yields its
    target text, which is what git stores for it (and what the other
    side of the diff holds); the link is never followed, so the read
    stays inside the repository.

    *repo* is what git said the top level is, and in a guest's
    repository that is the guest's to choose (``core.worktree``): it is
    opened the way :func:`kiss.core.guest.open_file` opens a folder,
    which refuses one the guest may not read.

    Raises:
        kiss.core.guest.Refused: When a guest may not read *repo*.
    """
    full = os.path.join(repo, path)
    parent_fd: int | None = None
    try:
        if os.open in os.supports_dir_fd:
            # Pin every directory, rejecting symlinked parents. A path
            # check followed by an absolute open can follow a directory
            # swapped out between the two operations.
            parent_fd = guest.open_file(repo, os.O_RDONLY | os.O_DIRECTORY, repo)
            parts = path.split("/")
            for part in parts[:-1]:
                next_fd = os.open(
                    part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd,
                )
                os.close(parent_fd)
                parent_fd = next_fd
            full = parts[-1]
        elif os.path.commonpath((os.path.realpath(repo), os.path.realpath(
            os.path.dirname(full),
        ))) != os.path.realpath(repo):
            return None, False, f"Path leaves repository: {path}"
        mode = os.stat(full, dir_fd=parent_fd, follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            return os.readlink(full, dir_fd=parent_fd), False, ""
        if not stat.S_ISREG(mode):
            return None, False, ""
        # NONBLOCK prevents a replacement FIFO from waiting for a writer;
        # NOFOLLOW refuses a replacement leaf symlink instead of reading it.
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(full, flags, dir_fd=parent_fd)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                os.close(fd)
                return None, False, ""
            fh = os.fdopen(fd, "rb")
        except OSError:
            os.close(fd)
            raise
        with fh:
            data = fh.read(GIT_SHOW_MAX_BYTES + 1)
    except (FileNotFoundError, NotADirectoryError):
        # Not a directory: a parent of *path* is a file (or a link) now,
        # so git reports the file under it deleted.
        return None, False, ""
    except OSError as exc:
        return None, False, f"Cannot read {path}: {exc}"
    finally:
        if parent_fd is not None:
            os.close(parent_fd)
    text = data[:GIT_SHOW_MAX_BYTES].decode("utf-8", "surrogateescape")
    return _text_side(text, len(data) > GIT_SHOW_MAX_BYTES, path)


def _repo_relative(path: str) -> bool:
    """Whether *path* is a plain repository-relative path.

    Rejects an empty path, an absolute one, one with a NUL byte (no file
    has such a name) and any ``.``/``..`` component (or an empty one), so
    that joining it under the repository root can never reach outside
    it.  Git reports paths with ``/``; on Windows a ``\\`` also separates
    components (elsewhere it is an ordinary file-name character).
    """
    if not path or "\0" in path or os.path.isabs(path):
        return False
    parts = re.split(r"[\\/]", path) if os.name == "nt" else path.split("/")
    return all(part not in ("", ".", "..") for part in parts)


def git_file_diff(
    work_dir: str, sha: str, path: str, orig_path: str = "",
) -> dict[str, Any]:
    """Return both sides of one file's change, for a side-by-side diff editor.

    Backs a click on a file row of the Source Control graph: as in VS
    Code the file opens in a diff editor with the commit's first parent
    on the left and the commit on the right; for the "Uncommitted
    changes" row (*sha* empty) HEAD is on the left and the working tree
    on the right.  A side that does not exist (an added or deleted
    file) is reported missing and comes back as empty text.

    Args:
        work_dir: A directory inside the repository (the worktree whose
            working tree is meant when *sha* is empty).
        sha: The commit, or ``""`` for the working tree.
        path: Repository-relative path of the file after the change.
        orig_path: Its path before a rename (defaults to *path*).

    Returns:
        ``{"repo", "sha", "parent", "path", "originalPath", "original",
        "modified", "originalMissing", "modifiedMissing", "truncated"}``
        or ``{"error": <message>}`` (also for a binary side).
    """
    repo = repo_root(work_dir)
    if not repo:
        return {"error": f"Not a git repository: {work_dir}"}
    if not _repo_relative(path):
        return {"error": f"Not a repository path: {path}"}
    if orig_path and not _repo_relative(orig_path):
        return {"error": f"Not a repository path: {orig_path}"}
    orig_path = orig_path or path
    if sha:
        if not _valid_sha(sha):
            return {"error": f"Not a commit id: {sha}"}
        if not _commit_of(repo, sha):
            return {"error": f"Unknown commit: {sha}"}
        base_rev = sha + "^"
    else:
        base_rev = "HEAD"
    # A root commit (or an unborn HEAD) has no parent: the left side is
    # empty.
    parent_sha = _commit_of(repo, base_rev)
    original, cut_original, err = (
        _blob_text(repo, f"{parent_sha}:{orig_path}") if parent_sha else (None, False, "")
    )
    if err:
        return {"error": err}
    if sha:
        modified, cut_modified, err = _blob_text(repo, f"{sha}:{path}")
    else:
        modified, cut_modified, err = _worktree_file_text(repo, path)
    if err:
        return {"error": err}
    return {
        "repo": repo,
        "sha": sha,
        "parent": parent_sha,
        "path": path,
        "originalPath": orig_path,
        "original": original or "",
        "modified": modified or "",
        "originalMissing": original is None,
        "modifiedMissing": modified is None,
        "truncated": cut_original or cut_modified,
    }


def git_compare(work_dir: str, base: str, sha: str) -> dict[str, Any]:
    """Diff two revisions (``git diff base sha``, the graph's "Compare with...").

    Args:
        work_dir: A directory inside the repository.
        base: The revision to compare against (a ref name or commit).
        sha: The commit the user right-clicked.

    Returns:
        ``{"repo", "base", "sha", "text", "truncated"}`` (``text`` is a
        ``--stat`` summary followed by the unified diff) or
        ``{"error": <message>}``.
    """
    repo, error = _repo_and_sha(work_dir, sha)
    if error:
        return error
    if not base or base.startswith("-") or not _REVISION_RE.fullmatch(base):
        return {"error": f"Not a revision: {base}"}
    if not _commit_of(repo, base):
        return {"error": f"Unknown revision: {base}"}
    if not _commit_of(repo, sha):
        return {"error": f"Unknown commit: {sha}"}
    # Streamed: the diff costs the daemon the cap however far apart
    # the two ends are.  ``git diff`` (unlike ``git show``) would run the
    # user's ``diff.external`` tool in place of its own patch.
    text, truncated, err = _git_head(
        "diff", "--no-color", "--no-ext-diff", "--stat", "--patch", base, sha, "--", cwd=repo,
    )
    if err:
        return {"error": err}
    return {
        "repo": repo,
        "base": base,
        "sha": sha,
        "text": text,
        "truncated": truncated,
    }


GIT_ACTIONS: frozenset[str] = frozenset(
    {"checkoutDetached", "createBranch", "createTag", "cherryPick"}
)
"""The commit-graph context-menu actions :func:`git_action` performs."""


def git_action(
    work_dir: str, action: str, sha: str, name: str = "", message: str = "",
) -> dict[str, Any]:
    """Perform a commit-graph context-menu action on the repository.

    Mirrors what VS Code's Git extension runs for the Source Control
    Graph menu:

    * ``checkoutDetached`` — ``git checkout --detach <sha>``;
    * ``createBranch`` — ``git checkout -b <name> <sha>`` (VS Code's
      "Create Branch..." creates the branch at the commit AND checks
      it out);
    * ``createTag`` — ``git tag <name> <sha>``, annotated with
      ``-a -m <message>`` when *message* is given;
    * ``cherryPick`` — ``git cherry-pick <sha>`` (``-m 1`` for a merge
      commit, i.e. its first-parent change).

    Args:
        work_dir: The worktree the action runs in.
        action: One of :data:`GIT_ACTIONS`.
        sha: The commit.
        name: Branch or tag name for ``createBranch`` / ``createTag``.
        message: Optional tag message for ``createTag``.

    Returns:
        ``{"repo", "action", "sha", "ok": True, "output": <git output>}``
        or ``{"error": <git's message>}``.
    """
    repo, error = _repo_and_sha(work_dir, sha)
    if error:
        return error
    if action not in GIT_ACTIONS:
        return {"error": f"Unknown git action: {action}"}
    if action in ("createBranch", "createTag"):
        if not name or name.startswith("-") or not _REF_NAME_RE.fullmatch(name):
            return {"error": f"Not a valid name: {name!r}"}
        check = _git("check-ref-format", "--branch", name, cwd=repo)
        if check.returncode != 0:
            return {"error": f"Not a valid name: {name!r}"}
    if action == "checkoutDetached":
        args = ["checkout", "--detach", sha, "--"]
    elif action == "createBranch":
        args = ["checkout", "-b", name, sha, "--"]
    elif action == "createTag":
        args = ["tag"]
        if message:
            args += ["-a", "-m", message]
        args += [name, sha]
    else:
        parents = _git("rev-list", "--parents", "-n", "1", sha, cwd=repo)
        is_merge = (
            parents.returncode == 0 and len(parents.stdout.split()) > 2
        )
        args = ["cherry-pick"]
        if is_merge:
            args += ["-m", "1"]
        args += [sha]
    # The action moves HEAD / the index of a checkout, so it waits for the
    # transactions of the repository (auto-commit, a worktree merge, a
    # worktree's setup) by taking the pair of locks each of them takes: the
    # repository's ``repo_lock`` (one lock, whichever checkout names it),
    # then the lock file in the git dir its checkouts share, which a
    # transaction in another process holds too.
    try:
        with repo_lock(Path(repo)), _reclaim_process_lock(Path(repo)):
            result = _git(*args, cwd=repo)
    except KISSError as exc:  # a transaction kept the repository's lock file past the wait for it
        return {"error": str(exc)}
    # A hook can print anything; bound what goes on the wire.
    output = _truncate((result.stdout + result.stderr).strip())
    if result.returncode != 0:
        return {"error": output or f"git {args[0]} failed"}
    return {
        "repo": repo,
        "action": action,
        "sha": sha,
        "ok": True,
        "output": output,
    }
