# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Git worktree operations and state.

Provides :class:`GitWorktree` (frozen dataclass for worktree state),
:class:`MergeResult` (outcome enum), and :class:`GitWorktreeOps`
(stateless helper with all git worktree operations).
"""

from __future__ import annotations

import _thread
import contextlib
import enum
import errno
import functools
import hashlib
import logging
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.parse
import uuid
import weakref
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from stat import S_IMODE, S_ISDIR, S_ISLNK, S_ISREG
from typing import IO, Any

from kiss.agents.sorcar import project_files
from kiss.core import guest, singularity
from kiss.core.file_lock import lock_exclusive, unlock
from kiss.core.html_to_markdown import html_to_markdown
from kiss.core.kiss_error import KISSError
from kiss.core.locked import _race_delay, locked_call
from kiss.core.processes import (
    _STOP_POLL_SECONDS,
    IS_WINDOWS,
    child_environ,
    pid_alive,
    process_identity,
    run_capped,
    start_process_group,
    terminate_process_group,
)
from kiss.core.tool_interrupt import call_without_injection

logger = logging.getLogger(__name__)

#: The most seconds a taker waits for another PROCESS's hold on one of
#: the repository's cross-process locks (:func:`_file_lock`,
#: :func:`_reclaim_process_lock`).  A holder that wedged (a daemon
#: stuck in an un-stoppable merge) then costs the waiter a bounded
#: wait and a clear :class:`KISSError` instead of a silent hang.
PROCESS_LOCK_TIMEOUT_SECONDS = 300.0


def _lock_across_processes(
    handle: IO[Any], between_probes: Callable[[], None] | None = None
) -> None:
    """Take the flock on *handle*, waiting at most :data:`PROCESS_LOCK_TIMEOUT_SECONDS`.

    The bounded wait polls (see :func:`kiss.core.file_lock.lock_exclusive`),
    so an injected Stop reaches the waiting task thread too.

    Args:
        handle: The open lock file.
        between_probes: Called between two probes of the wait, or
            ``None``; what it raises ends the wait.

    Raises:
        KISSError: When another process still holds the lock after the
            bound.
    """
    try:
        lock_exclusive(handle, timeout=PROCESS_LOCK_TIMEOUT_SECONDS, between_probes=between_probes)
    except TimeoutError as exc:
        raise KISSError(
            f"{handle.name}: {exc}; another Sorcar process (a daemon or a CLI run)"
            " is still using this repository (a merge or an orphan reclaim can"
            " take several minutes); retry later"
        ) from None


@contextmanager
def _file_lock(handle: IO[Any]) -> Iterator[None]:
    """Hold an exclusive advisory lock on *handle* for its block.

    ``repo_lock`` only serialises threads inside ONE process, but two
    Sorcar processes (the ``kiss-web`` daemon and a ``kiss`` CLI run,
    or two checkouts sharing a ``--git-common-dir``) mutate the same
    repo-local plumbing files.  A ``flock`` is held by the OS on the
    open file description, so it serialises across processes and is
    released automatically if the holder dies.  The wait is bounded by
    :data:`PROCESS_LOCK_TIMEOUT_SECONDS`.

    Args:
        handle: An open file object to lock.

    Raises:
        KISSError: When another process keeps the lock past the bound.
    """
    _lock_across_processes(handle)
    try:
        yield
    finally:
        unlock(handle)


_reclaim_lock_reentry = threading.local()


class _ReclaimLockToken:
    """Ownership token for one outer :func:`_reclaim_process_lock` hold.

    The token OWNS the open lock-file handle, so for the whole life of
    the token the kernel flock is held (the handle is closed only in
    the same ``finally`` that withdraws the token from the re-entry
    map).  The re-entry map stores only a weak reference: however the
    acquisition frame ends — normal exit, an exception, or an injected
    stop that skips the ``finally`` entirely — token and handle die
    together, releasing the flock and invalidating the marker in one
    step.  The marker can therefore never claim a hold the kernel no
    longer grants (the round-3 review's fail-open bypass).
    """

    __slots__ = ("handle", "__weakref__")

    def __init__(self, handle: IO[Any]) -> None:
        self.handle: IO[Any] | None = handle


def _held_reclaim_locks() -> dict[str, weakref.ref[_ReclaimLockToken]]:
    """Return THIS thread's map of held reclaim-lock paths to tokens.

    Backs :func:`_reclaim_process_lock`'s re-entrancy: ``flock(2)`` is
    exclusive between open file descriptions, so a thread that already
    holds the flock and re-enters through a nested taker (e.g.
    ``SorcarAgent._try_setup_worktree`` wrapping the reclaim /
    sweep / create helpers, which each take the flock themselves)
    would self-deadlock on a fresh descriptor of the same file.
    Thread-local is sufficient: every production taker acquires
    ``repo_lock`` first, so nested takes for one repo always happen on
    the thread that already owns the outer hold.  Each hold is keyed
    twice, by the resolved repo path and by the lock-file path.  Values
    are weak references to :class:`_ReclaimLockToken`; a dead
    reference means the hold is over regardless of whether its
    withdrawal code ran.
    """
    held = getattr(_reclaim_lock_reentry, "held", None)
    if held is None:
        held = {}
        _reclaim_lock_reentry.held = held
    return held


def _reclaim_lock_held(held: dict[str, weakref.ref[_ReclaimLockToken]], key: str) -> bool:
    """Whether *held* records a live outer hold under *key*.

    A live token means its handle is still open, so the kernel flock is
    genuinely held by this thread's outer acquisition.
    """
    prior = held.get(key)
    return prior is not None and prior() is not None


class GitDirUnwritableError(KISSError):
    """A repository's git dir holds no lock file and takes none: nothing is run on it."""


def _open_lock_fd(path: str, flags: int, *, folder: int | None, at: str) -> int:
    """The opener of :func:`_open_lock_file`: an open in the open git dir that does not wait.

    A FIFO put where the lock file goes would hold a plain open until
    its other end is opened, before the bounded wait for the lock
    starts; a link put there is not followed.  Nothing follows the
    open here: the file object of the caller owns the descriptor next.

    Raises:
        OSError: As ``os.open`` (``ELOOP`` for a link at the name).
    """
    flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    return os.open(at + os.path.basename(path), flags, 0o666, dir_fd=folder)


def _open_lock_into(
    opened: list[IO[str]], lock_path: str, mode: str, opener: Callable[[str, int], int]
) -> None:
    """Open *lock_path* in *mode* through *opener* and put the file in *opened*.

    The one step of :func:`_open_lock_file` that a Stop does not split:
    raised as the opener returns, it would leave the descriptor to nobody.
    """
    opened.append(open(lock_path, mode, encoding="utf-8", opener=opener))


def _open_lock_file(lock_path: str, mode: str, git_common: Path) -> IO[str]:
    """Open *lock_path*, a regular file of *git_common*, in *mode* for :func:`_open_reclaim_lock`.

    The git dir is opened first, through no link, and the file in it
    (:func:`_folder`): the lock is made and taken in that folder, never
    where a link put in the git dir leads.  The file object owns the
    descriptor before a Stop can be raised
    (:func:`~kiss.core.tool_interrupt.call_without_injection`) and
    before the file is looked at: whatever ends the look closes it.

    Raises:
        guest.Refused: The git dir is not one the current guest may work in.
        OSError: As ``open``, a link is at the file's name or on the way
            to it, or *lock_path* is no regular file.
    """
    opened: list[IO[str]] = []
    try:
        with _folder(git_common) as (folder, at):
            opener = functools.partial(_open_lock_fd, folder=folder, at=at)
            call_without_injection(_open_lock_into, opened, lock_path, mode, opener)
        if not S_ISREG(os.fstat(opened[0].fileno()).st_mode):
            raise OSError(f"{lock_path} is not a regular file")
    except BaseException:
        if opened:
            opened[0].close()
        raise
    return opened[0]


def _open_reclaim_lock(lock_path: str, git_common: Path) -> IO[str] | None:
    """Open the lock file of :func:`_reclaim_process_lock`.

    A lock file that cannot be appended to (another user created it, or
    its mode changed) is opened for reading instead: ``flock`` locks the
    file however it was opened, so every process still waits for the
    one holder.

    Args:
        lock_path: The lock file, inside *git_common*.
        git_common: The repository's common git dir.

    Returns:
        The open file, or ``None`` when the git dir is not the guest's,
        or a link is where a guest's lock file goes.

    Raises:
        GitDirUnwritableError: No lock file is there and none can be
            made: the git dir takes none, or a link is at the file's
            name or on the way to it.  The git dir's own folders may be
            writable all the same, so that is no leave to go on unlocked.
        KISSError: The lock file is there and cannot be opened: going on
            without it would run beside a process that holds it.
    """
    try:
        return _open_lock_file(lock_path, "a+", git_common)
    except guest.Refused:
        return None
    except OSError as exc:
        unwritable = exc
    try:
        return _open_lock_file(lock_path, "r", git_common)
    except guest.Refused:
        return None
    except OSError as exc:
        linked = exc.errno in (errno.ELOOP, errno.ENOTDIR)
        if linked and guest.active():
            return None
        if linked or isinstance(exc, FileNotFoundError):
            raise GitDirUnwritableError(
                f"cannot create the repository lock {lock_path}: {unwritable}"
            ) from None
        raise KISSError(f"cannot open the repository lock {lock_path}: {exc}") from None


@contextmanager
def _reclaim_process_lock(
    repo: Path, between_probes: Callable[[], None] | None = None
) -> Iterator[None]:
    """Hold the cross-process orphan-reclaim lock for *repo*.

    ``repo_lock`` is a ``threading.RLock`` — it serialises reclaim
    sweeps inside ONE process only.  Two processes (a ``kiss-web``
    daemon booting and a ``kiss`` CLI run) reclaiming the same dead
    owner's worktree can interleave their stage → cherry-pick →
    commit → cleanup sequences: one process's ``git reset`` wipes the
    other's staged cherry-pick, ``_commit_staged_merge`` then sees an
    empty index and reports SUCCESS, and ``cleanup_partial`` deletes
    the branch and directory — the orphan's work is lost.  An
    ``flock`` on ``<git_common_dir>/kiss-reclaim.lock`` serialises
    every multi-command transaction that mutates the shared main
    worktree across processes:
    :meth:`GitWorktreeOps.reclaim_orphaned_worktrees`,
    :meth:`GitWorktreeOps.sweep_orphaned_state`,
    :meth:`GitWorktreeOps.create`, and the normal merge and discard
    paths (``SorcarAgent._do_merge`` / ``discard``, whose
    failure paths run the very same ``git reset --hard``)
    (mirroring ``persistence._journal_file_lock``); the kernel
    releases it if the holder dies.  Takers that also hold
    ``repo_lock`` acquire it FIRST — the flock is always the inner
    lock.

    Re-entrant per thread (see :func:`_held_reclaim_locks`): a nested
    take of a lock file this thread already holds yields immediately,
    which lets ``SorcarAgent._try_setup_worktree`` hold the
    flock across its whole main-tree baseline snapshot (branch read +
    dirty-state copy) while still calling the reclaim / sweep / create
    helpers that take the flock internally.

    Degrades to the in-process-only behaviour only where there is no
    lock to take: *repo* is no checkout.  Nor is there
    one for a guest of the machine (:mod:`kiss.core.guest`) wherever the
    guest may not write: a guest's repository says itself where its
    common dir is, and the daemon makes no file, and takes no lock, in a
    folder of somebody else, nor through a symbolic link put where the
    lock file goes (:func:`_folder`).  For the owner such a link is a
    git dir that takes no lock file (:class:`GitDirUnwritableError`),
    but for the owner's own ``.git`` that names a git dir kept
    elsewhere (:func:`_own_link`): that git dir holds the lock file,
    the one of the checkout and of its linked worktrees.

    Args:
        repo: Git repo root path.
        between_probes: Called between two probes of the wait for
            another process, or ``None``; what it raises ends the wait
            (a caller's look at a Stop that is an event).

    Yields:
        Nothing; the lock is held for the duration of the block.

    Raises:
        KISSError: When another process keeps the lock past
            :data:`PROCESS_LOCK_TIMEOUT_SECONDS`, when the lock file
            does not open (:class:`GitDirUnwritableError` when it cannot
            be made), or when git fails to name the git dir of a
            checkout: going on unlocked would run beside a process that
            holds the lock.
    """
    # The outer hold is registered under the repo path as well as the
    # lock path, so the nested takes of a setup (reclaim, sweep, create)
    # re-enter without spawning ``git rev-parse``; the lock-path key
    # still catches a nested take through another checkout of the same
    # ``--git-common-dir``.
    held = _held_reclaim_locks()
    repo_key = str(repo.resolve())
    if _reclaim_lock_held(held, repo_key):
        yield
        return
    git_common = _git_common_dir(repo)
    if git_common is None:
        if (repo / ".git").exists():
            raise KISSError(f"{repo}: git did not name its git dir, so it cannot be locked; retry")
        yield  # pragma: no cover — not a git repo
        return
    lock_path = str(git_common / "kiss-reclaim.lock")
    if _reclaim_lock_held(held, lock_path):
        yield
        return
    handle = _open_reclaim_lock(lock_path, git_common)
    if handle is None:
        yield
        return
    # Marker registration and flock lifetime are fused into ONE frame:
    # the re-entry marker is valid exactly while `token` (the handle's
    # only owner besides this frame) is alive.  Whatever bytecode
    # boundary an injected stop lands on, marker and flock stay
    # consistent: skipping the finally leaves both held (the leaked
    # token keeps the handle open) until the token dies, which releases
    # both together; running the finally withdraws both in order.
    token = _ReclaimLockToken(handle)
    try:
        _lock_across_processes(handle, between_probes)
        held[lock_path] = held[repo_key] = weakref.ref(token)
        yield
    finally:
        held.pop(lock_path, None)
        held.pop(repo_key, None)
        try:
            unlock(handle)
        finally:
            token.handle = None
            handle.close()


_repo_locks: dict[str, threading.RLock] = {}
# Re-entrant and taken through ``locked_call`` like every lock a task
# thread reaches (``repo_lock`` runs on task threads): a plain ``with``
# on it could leak it under the Stop injection (gh-74174) and hang
# ``repo_lock()`` for EVERY repository of the daemon.
_repo_locks_guard = threading.RLock()

# ``(resolved repo root, branch)`` pairs whose keep-for-review decision
# is held in THIS process only: :meth:`GitWorktreeOps.save_preserve_marker`
# could not write the durable marker file (an unwritable git dir).
# Recorded on every failed write and dropped by the next successful
# one, so :meth:`GitWorktreeOps.load_preserve_marker` — and through it
# every same-process :meth:`GitWorktreeOps.reclaim_orphaned_worktrees`,
# whose owner-pid protection deliberately exempts this process — treats
# the branch as preserved until the marker really is on disk.
# Every access is one built-in set operation (atomic under the GIL),
# so no lock guards it.
_volatile_preserve_claims: set[tuple[str, str]] = set()

_REPO_SCOPED_GIT_ENV = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_IMPLICIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_PREFIX",
    "GIT_NAMESPACE",
    "GIT_GRAFT_FILE",
    "GIT_SHALLOW_FILE",
)


USER_PROMPT_HEADING = "\n\nUser prompt:\n"
TASK_RESULT_HEADING = "\n\nResult:\n"

_HTML_TAG_RE = re.compile(r"<[A-Za-z][^>]*>")


def result_to_commit_text(task_result: str | None) -> str:
    """Return the task result as the text stamped into a commit message.

    ``finish()`` produces the result as HTML, but a commit message is
    plain text: ``git log`` and GitHub would print the tags literally,
    and VS Code's Git hovers (blame, Timeline, Source Control Graph)
    render the message as Markdown with raw HTML disabled, so an HTML
    result body disappears entirely.  An HTML result is therefore
    converted to Markdown; a result without any HTML tag is only
    stripped.

    Args:
        task_result: The task's result summary, or ``None``/empty.

    Returns:
        The stripped Markdown (or plain) text, ``""`` when empty.
    """
    text = task_result.strip() if task_result else ""
    if text and _HTML_TAG_RE.search(text):
        return html_to_markdown(text)
    return text


def git_cleanup_whitespace(message: str) -> str:
    """Normalise *message* the way ``git commit --cleanup=whitespace`` does.

    ``git commit -m`` strips trailing whitespace from every line,
    collapses consecutive blank lines and drops leading/trailing blank
    lines before storing the message.  Any comparison between a stored
    commit message and text that is about to be committed must apply
    the same normalisation to both sides.

    Only space, tab and CR count as trailing whitespace and only
    ``\\n`` separates lines, exactly as in git: NBSP, U+2028, ``\\v``
    and ``\\f`` are ordinary characters and stay.

    Args:
        message: The raw commit message or message fragment.

    Returns:
        The normalised text without a trailing newline.
    """
    lines: list[str] = []
    for line in message.split("\n"):
        line = line.rstrip(" \t\r")
        if line or (lines and lines[-1]):
            lines.append(line)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _ensure_task_metadata(
    message: str,
    user_prompt: str | None,
    task_result: str | None,
) -> str:
    """Ensure the CURRENT task prompt/result are the message's suffix.

    Appends canonical ``User prompt:`` / ``Result:`` blocks carrying
    the current values to *message* unless the message ALREADY ends
    with those exact canonical blocks (the framework auto-commit path
    appends the same blocks, so a branch-HEAD message it produced must
    not be double-stamped).  The result is stamped as Markdown via
    :func:`result_to_commit_text`.

    Dedup is by exact current-value suffix — NEVER by heading
    substring: a hand-written commit body that merely mentions
    ``Result:``, a stale block from a previous task, or a prompt whose
    own text contains ``Result:`` must not suppress stamping the
    current values (gpt-5.6-sol review findings).  When the message
    ends with only the current result block, the missing prompt block
    is inserted before it to preserve canonical prompt-then-result
    order.

    *message* is the branch HEAD's stored message, which git has
    already normalised (``--cleanup=whitespace``: trailing whitespace
    stripped, blank lines collapsed), while the prompt and result are
    raw.  Both sides are normalised with :func:`git_cleanup_whitespace`
    before comparing; otherwise a prompt with a trailing space on some
    line would never match its stored copy and would be stamped twice.
    A branch HEAD stamped before results were converted to Markdown
    ends with the raw HTML result; that legacy block is replaced by
    the Markdown one instead of being kept alongside it.

    Args:
        message: The base commit message (subject + optional body).
        user_prompt: The current task's prompt, or ``None``/empty.
        task_result: The current task's result summary, or
            ``None``/empty.

    Returns:
        The commit message ending with the canonical metadata blocks
        for every non-empty current value.
    """
    msg = git_cleanup_whitespace(message)
    prompt = git_cleanup_whitespace((user_prompt or "").strip())
    result = git_cleanup_whitespace(result_to_commit_text(task_result))
    prompt_block = f"{USER_PROMPT_HEADING}{prompt}" if prompt else ""
    result_block = f"{TASK_RESULT_HEADING}{result}" if result else ""
    raw_result = git_cleanup_whitespace((task_result or "").strip())
    if raw_result and raw_result != result:
        legacy_suffix = f"{prompt_block}{TASK_RESULT_HEADING}{raw_result}"
        if msg.endswith(legacy_suffix):
            msg = msg[: -len(legacy_suffix)] + prompt_block
    if prompt and result:
        if msg.endswith(prompt_block + result_block):
            return msg
        if msg.endswith(prompt_block):
            return msg + result_block
        if msg.endswith(result_block):
            base = msg[: -len(result_block)].rstrip()
            return base + prompt_block + result_block
        return msg + prompt_block + result_block
    if prompt:
        return msg if msg.endswith(prompt_block) else msg + prompt_block
    if result:
        return msg if msg.endswith(result_block) else msg + result_block
    return msg


def repo_lock(repo: Path) -> threading.RLock:
    """Return a per-repo re-entrant lock for multi-step git operations.

    Concurrent tabs operating on the same main repository must
    serialize their checkout → stash → merge → pop sequences to
    prevent interleaving that could corrupt the working tree.

    The lock is an :class:`threading.RLock` (re-entrant) so a caller
    holding the lock for an outer multi-step operation
    (e.g. ``_try_setup_worktree`` releasing a previous worktree
    before creating a new one) can safely call inner helpers
    (``_do_merge``, ``discard``) that re-acquire the same lock on the
    same thread.  Cross-thread acquisitions still block as expected.

    A repository has one lock, whichever of its checkouts *repo* is
    (the main one, a linked worktree, the git dir itself, a path
    below one): see :func:`_repo_lock_key`.

    Args:
        repo: A checkout of the repository.

    Returns:
        The :class:`threading.RLock` of that repository.
    """
    return locked_call(_repo_locks_guard, _repo_lock_for, _repo_lock_key(repo))


def repo_locks(repos: Iterable[Path]) -> list[threading.RLock]:
    """Return the :func:`repo_lock` of each repository in *repos*, in the order to take them.

    A thread that holds several repositories' locks at once takes them
    in this order, the one of the names they go by
    (:func:`_repo_lock_key`), and each of them once.  The order of the
    checkout paths is not one: two checkouts of a repository share its
    lock, so two threads that reach the same two repositories through
    differently named checkouts would take the two locks in opposite
    orders, and each would wait for the one the other holds.

    Args:
        repos: A checkout of each repository; several of one are one lock.

    Returns:
        The locks, to be acquired first to last.
    """
    keys = sorted({_repo_lock_key(repo) for repo in repos})
    return [locked_call(_repo_locks_guard, _repo_lock_for, key) for key in keys]


def _repo_lock_key(checkout: Path) -> str:
    """Name the repository *checkout* is in by the git dir its checkouts share.

    Read from the files git itself goes by (``.git``, ``HEAD``,
    ``commondir``, ``objects``), upwards from *checkout* as git looks,
    and not asked of git: the name must not change while a lock is
    held, and git's answer can (a config it cannot parse fails every
    command).  A path in no repository names itself, and so does a
    checkout of a guest of the machine (:mod:`kiss.core.guest`) whose
    files name a git dir the guest may not write: it is the repository
    of somebody else, whose lock a guest's git command does not hold.

    A ``.git`` and a ``commondir`` file are opened in their folder, and
    that through no link (:func:`_path_in`): *checkout* is resolved
    once, here, and a git dir is taken as its ``.git`` file names it.
    The rest is looked at and not opened.  So a link on the way to a
    git dir (one above the repository, in a name written before it was
    there) has no file read where it leads, and the lock is still the
    one of the git dir that git itself uses there.  A ``.git`` that is
    the owner's own link (:func:`_own_link`) is what it names, the
    git dir or the file that points to one, as it is for git.
    """
    path = checkout.resolve()
    for directory in (path, *path.parents):
        # A checkout's git dir is ``.git``, or what a ``.git`` file points to (a linked
        # worktree's, a git dir kept apart); *directory* may be a git dir itself.
        pointer = _path_in(_own_link(directory / ".git")) or ".git"
        for git_dir in (directory / pointer.removeprefix("gitdir: "), directory):
            # A linked worktree's git dir names the one all checkouts share: two folders
            # up, as git writes it, where the name is there and not read through no link.
            named = _path_in(git_dir / "commondir")
            if named is None and os.path.lexists(git_dir / "commondir"):
                named = "../.."
            shared = git_dir / (named or ".")
            if os.path.lexists(git_dir / "HEAD") and os.path.isdir(shared / "objects"):
                key = str(shared.resolve())
                return str(path) if guest.writable(key, key) else key
    return str(path)


def _path_in(file: Path) -> str | None:
    """Return the path *file* holds, or ``None`` when there is no such file to read.

    As git reads it: less every line end at the end of the file, then up to a NUL.
    The file is opened by its name in its folder, which is opened
    through no link (:func:`_folder`: for a guest, a folder of the
    guest's); a link at the name is not followed and nothing but a
    regular file is opened (:func:`_open_file`).  So a file elsewhere
    that a link leads to is no pointer, whether the link is at the name
    or on the way to it, and a pipe put at the name is not waited at.
    """
    try:
        with (
            _folder(file.parent) as (folder, at),
            _held(_open_file, folder, at + file.name, os.O_RDONLY) as opened,
            open(opened, "rb", closefd=False) as pointer,
        ):
            return os.fsdecode(pointer.read()).rstrip("\r\n").partition("\0")[0]
    except OSError:  # missing, a directory, a link at it or on the way to it, unreadable
        return None


def _repo_lock_for(key: str) -> threading.RLock:
    """:func:`repo_lock`'s body under ``_repo_locks_guard``: allocate only on first use."""
    lock = _repo_locks.get(key)
    if lock is None:
        lock = _repo_locks[key] = threading.RLock()
    return lock


_GIT_TIMEOUT_SECONDS: float = 300.0

#: The longest a :func:`_git` whose cleanup a Stop cut short waits for the
#: thread that finishes it (:func:`_end_git`: two five-second graces at most).
_GIT_END_SECONDS: float = 30.0


def _git_command(
    args: tuple[str, ...], cwd: str | Path,
) -> tuple[list[str], dict[str, str]]:
    """Return the argv and environment every git runner in this module uses.

    ``core.quotepath=false`` keeps non-ASCII paths unescaped in output,
    ``-C`` pins the working directory, and the repo-scoping variables
    inherited from the environment (``GIT_DIR``, ``GIT_INDEX_FILE``, ...)
    are dropped so a caller's environment can never redirect a call to
    another repository.

    Args:
        args: Git sub-command and arguments (without the leading ``git``).
        cwd: Working directory for the git command.

    Returns:
        ``(argv, env)`` ready for ``Popen``.
    """
    cmd = ["git", "-c", "core.quotepath=false", "-C", str(cwd), *args]
    env = {k: v for k, v in child_environ().items() if k not in _REPO_SCOPED_GIT_ENV}
    return cmd, env


@singularity.takes_over("multiuser.git_guard")
def _guarded(
    cmd: list[str], cwd: str | Path, env: dict[str, str], extra: dict[str, str] | None,
) -> tuple[list[str], dict[str, str]] | None:
    """Return what to start instead of *cmd* where another user can write *cwd*, else ``None``.

    A repository names programs that git runs (hooks, filters, a pager
    ...), and on a machine with guests whoever can write a repository
    is not always who git runs for.  The private module answers for
    such a machine.  A machine of one user has nobody else, so here the
    answer is always ``None``: the command starts as it is.

    Args:
        cmd: The command (``git ...``, ``gh ...``).
        cwd: The repository folder the command works in.
        env: The environment of the owner's command.
        extra: The variables of this one call.

    Returns:
        ``None``, or the argv and environment to start instead.

    Raises:
        PermissionError: On a machine with guests, for a command that
            is not run at all where another user can write.
    """
    return None


def _for_whoever(
    cmd: list[str], cwd: str | Path, env: dict[str, str], extra: dict[str, str] | None,
) -> tuple[list[str], dict[str, str]]:
    """Return the argv and environment that start *cmd* for whoever the calling code runs for.

    The owner's command starts as it is, with *env*.  A guest of the
    machine (:mod:`kiss.core.guest`) gets the command of the sandbox
    launcher: *cmd* runs in the guest's sandbox with *cwd*, by its real
    path, as the work folder, and with *extra* as the only variables
    besides the policy's (*env* is the daemon's environment).  The
    result is good for one start.

    Args:
        cmd: The command (``git ...``, ``gh ...``).
        cwd: The repository folder the command works in.
        env: The environment of the owner's command.
        extra: The variables of this one call (a scratch
            ``GIT_INDEX_FILE``), which a guest's command gets too.

    Raises:
        PermissionError: A guest's command cannot be put in the sandbox
            (:class:`kiss.core.guest.SpawnRefused`): *cwd* is not a
            folder the guest may work in, or this machine cannot sandbox.
            Or, for anybody, the command is not run where another user
            of the machine can write (:func:`_guarded`).
    """
    guarded = _guarded(cmd, cwd, env, extra)
    if guarded is not None:
        return guarded
    if not guest.active():
        return cmd, env
    try:
        argv, launcher_env = guest.command(cmd, os.path.realpath(cwd), extra_env=extra)
    except guest.Refused as e:
        raise guest.SpawnRefused(str(e)) from e
    return argv, launcher_env or {}


def _git_common_dir(repo: Path) -> Path | None:
    """Return *repo*'s ``--git-common-dir`` as an absolute path, or ``None``.

    Args:
        repo: Git repo root path.
    """
    result = _git("rev-parse", "--git-common-dir", cwd=repo)
    if result.returncode != 0:  # pragma: no cover — not a git repo
        return None
    # Only git's record terminator goes: ``strip()`` would turn a separate
    # git dir named ``metadata `` (``git init --separate-git-dir``) into
    # its neighbour ``metadata``.
    return _git_path(repo, result.stdout.removesuffix("\n"))


def _git_path(repo: Path, answer: str) -> Path:
    """Return the path *answer* that git named for the checkout *repo*, absolute.

    Git names a path of the git dir from the checkout (``.git``,
    ``.git/index``) or in full.  The folder of *repo* is resolved, as a
    repository may be reached through a link above it, and so is a
    ``.git`` that is the owner's own link to a git dir kept elsewhere
    (:func:`_own_link`): git names such a git dir by the link from
    the checkout and by its real path from a linked worktree, and the
    daemon names it one way, the real one.  Nothing else that git named
    is resolved: an ``index`` that is a link leads elsewhere, and what
    the daemon itself does in the git dir follows no link
    (:func:`_folder`).
    """
    named = Path(os.path.normpath(os.path.join(os.path.realpath(repo), answer)))
    for entry in (*reversed(named.parents), named):
        if entry.is_symlink():  # the first link on the way: nothing below it is resolved
            return _own_link(entry) / named.relative_to(entry) if entry.name == ".git" else named
    return named


def _own_link(entry: Path) -> Path:
    """Return what the owner's own link at *entry* names, or *entry* itself.

    Tools lay a repository out with symbolic links, and git follows
    them: a checkout's ``.git`` leads to a git dir kept elsewhere (the
    ``repo`` tool keeps it in ``.repo/projects``), a git dir's ``info``
    to the one of the repository it shares (``git-new-workdir``, older
    releases of ``repo``).  Such a link is the owner's own layout where
    nobody else can write it, a place on the way it leads or the place
    it leads to
    (:func:`kiss.agents.sorcar.project_files.others_write`): it is then
    resolved here, once, where the daemon names the git dir or its
    ``info``, and what the daemon does below the folder it names still
    follows no link (:func:`_folder`).  The way is resolved before the
    question is asked, so that whoever could write it by then is
    counted: a folder that was lent stays on record until its user
    says it is theirs alone again.  No other entry of a repository is
    passed here: a link anywhere else is refused for everybody.

    A link that somebody else can write or could turn elsewhere, and
    any link for a guest of the machine (:mod:`kiss.core.guest`), comes
    back as it is: it is refused as every other link.  So does one that
    the system itself does not follow to the end (it leads nowhere, or
    through more links than are followed to one file): git reads
    nothing through such a link either, and the question is asked of
    the links that are followed.

    Args:
        entry: The ``.git`` of a folder or the ``info`` of a git dir;
            anything, or nothing, may be there.

    Returns:
        The real path that the link leads to, or *entry* itself.
    """
    if guest.active() or not entry.is_symlink():
        return entry
    real = Path(os.path.realpath(entry))
    try:
        followed = os.path.samefile(entry, real)
    except OSError:
        followed = False
    return real if followed and not project_files.others_write(str(entry)) else entry


def _git(
    *args: str,
    cwd: str | Path,
    env: dict[str, str] | None = None,
    input: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a git command, returning the CompletedProcess result.

    ``cwd`` is a required keyword-only argument so the type checker
    enforces that every git invocation specifies a working directory
    (passed via ``git -C <cwd>``).  This prevents accidental git
    operations against the process's current working directory.
    Repo-scoping variables inherited from the environment (``GIT_DIR``,
    ``GIT_INDEX_FILE``, ...) are always dropped; *env* adds explicit
    ones on top for the single call (e.g. a scratch ``GIT_INDEX_FILE``).

    Always passes a timeout so a hung git process (e.g. waiting on a
    credential-helper prompt or a network remote) cannot block the
    agent thread forever — the one hardened runner every server-side
    git call goes through.  On expiry git is stopped like an
    interrupted one (``SIGTERM`` first, below) and a synthesized
    non-zero ``CompletedProcess`` (returncode 124, the timeout
    convention) is returned so callers keep working.  A command that
    cannot start at all (``OSError``, e.g. an argument over the
    kernel's single-argument limit; ``ValueError`` for a NUL byte in
    an argument) is likewise returned as a failed ``CompletedProcess``
    instead of raising: returncode 127, the "command not found"
    convention, because 1 is a verdict of ``git grep``, ``git diff
    --quiet`` and ``git merge-tree``.  Output is decoded by
    :func:`_git_text`: the paths of a ``-z`` or ``rev-parse`` command
    byte for byte.

    An exception raised once git runs (the runner's Stop delivers
    ``KeyboardInterrupt`` to the task thread at any bytecode) stops git
    and its whole process group before propagating: the caller's
    rollback assumes git is finished, and a ``git commit`` left running
    behind a slow hook would otherwise land minutes later, on top of
    whatever the user has staged since.  ``SIGTERM`` first, so git
    removes its lock files; ``SIGKILL`` when it lingers.  Its pipes are
    closed with it.  A further Stop does not end this early: see the
    ``finally`` below.

    Args:
        *args: Git sub-command and arguments (without the leading ``git``).
        cwd: Working directory for the git command (required).
        env: Extra environment variables for this call only.
        input: Text fed to git's stdin (e.g. a commit message for
            ``commit -F -``, which has no argument-size limit); ``None``
            leaves stdin inherited.

    Returns:
        The completed process with stdout/stderr captured as text.
    """
    cmd, full_env = _git_command(args, cwd)
    if env:
        full_env.update(env)
    verbatim = "-z" in args or args[:1] == ("rev-parse",)
    # Before git starts: text that cannot be encoded (a lone surrogate)
    # must not leave a git behind.
    given = None if input is None else input.encode("utf-8", "surrogateescape")
    # The Popen is held from before the spawn, which runs inside the
    # ``try``: a Stop raised as the spawning call returns reaches the
    # ``finally`` with git in hand (see :func:`start_process_group`).
    proc: subprocess.Popen[bytes] = object.__new__(subprocess.Popen)
    reading = False  # ``communicate`` entered: on Windows its reader threads own the pipes
    ended = threading.Lock()  # held until :func:`_end_git` has run to its end
    ended.acquire()
    # Git reads *input* from a file, not from a pipe ``communicate`` feeds:
    # that takes its input in one call (POSIX registers stdin only for the
    # call that passes it, and a second call that passes it is refused),
    # and the wait below is taken in slices.  :func:`_end_git` closes it.
    source: IO[bytes] | None = None
    try:
        try:
            if given is not None:
                source = tempfile.TemporaryFile()
                source.write(given)
                source.seek(0)
            argv, start_env = _for_whoever(cmd, cwd, full_env, env)
            start_process_group(
                proc, argv, stdin=source, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=start_env,
            )
        except (OSError, ValueError) as exc:
            logger.warning("git %s could not start: %s", args[:1], exc)
            return subprocess.CompletedProcess(cmd, 127, "", f"git could not start: {exc}")
        reading = True
        # In slices, like :func:`~kiss.core.processes.run_process_group`: an
        # injected Stop is raised between two of them, never inside one
        # wait for a git that writes nothing (a ``commit`` running its hooks).
        deadline = time.monotonic() + _GIT_TIMEOUT_SECONDS
        while True:
            try:
                out, err = proc.communicate(
                    timeout=min(deadline - time.monotonic(), _STOP_POLL_SECONDS),
                )
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    raise
        return subprocess.CompletedProcess(
            cmd, proc.returncode, _git_text(out, verbatim), _git_text(err, verbatim),
        )
    except subprocess.TimeoutExpired:
        logger.warning("git %s timed out after %ss", args, _GIT_TIMEOUT_SECONDS)
        terminate_process_group(proc)  # SIGTERM first: git removes its .lock files
        try:
            out, err = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover - defensive
            # Only a descendant that left the process group (its own
            # setsid) can still hold the pipes: give up on its output.
            # A git that outlived its ``SIGKILL`` is not waited for
            # here; the ``finally`` stops it once more, with a bound.
            out, err = b"", b""
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=124,
            stdout=_git_text(out, verbatim),
            stderr=_git_text(err, verbatim)
            or f"git {args[0] if args else ''} timed out"
            f" after {_GIT_TIMEOUT_SECONDS}s",
        )
    finally:  # however the call ends, a Stop raised while the timeout is handled included
        try:
            _end_git(proc, source, reading, ended)
        except BaseException as stop:
            # One more Stop cut the cleanup short (the stop watchdog injects
            # twice, a tool-panel Stop may follow).  It starts over on a
            # thread of its own, into which no Stop is injected, and this
            # thread waits for it in one C call, which an injected exception
            # cannot leave early.  CPython raises one only after a call
            # returns, at a loop's jump back or on entering a Python
            # function: none can come before the call that starts the
            # thread, nor, the handler of a Stop raised as that call returns
            # making no call, between it and the wait.  The newest Stop
            # propagates once git is ended.
            newest = stop
            try:
                _thread.start_new_thread(_end_git, (proc, source, reading, ended))
            except RuntimeError:  # no thread to be had: here, where a Stop can cut it again
                _end_git(proc, source, reading, ended)
            except BaseException as again:
                newest = again
            ended.acquire(True, _GIT_END_SECONDS)
            raise newest


class _GitStepError(Exception):
    """A step of several that only count together failed; what git said of it is logged.

    That is also the error's text.
    """


def _git_step(repo: Path, env: dict[str, str], *args: str, input: str | None = None) -> str:
    """Run one git step on the scratch index *env* names and return what it printed.

    Raises:
        _GitStepError: git failed; its error is logged.
    """
    no_hooks = ["-c", f"core.hooksPath={os.devnull}"] if "GIT_INDEX_FILE" in env else []
    result = _git(*no_hooks, *args, cwd=repo, env=env, input=input)
    if result.returncode != 0:
        logger.warning("git %s failed in %s: %s", " ".join(args), repo, result.stderr.strip())
        raise _GitStepError(result.stderr)
    return result.stdout


@contextmanager
def _own_index(repo: Path, tree: str) -> Iterator[dict[str, str]]:
    """Yield the environment of a scratch index that holds *tree*, for git commands in *repo*.

    It starts as a copy of the index of *repo*, date included: its
    stat data tells an untouched file without reading it, and its date
    which of them to read anyway (one written within the same second).
    The index of *repo* is not touched, and no link at its name or on
    the way to it is followed (:func:`_copy_index`): such an index is
    not copied.

    Raises:
        _GitStepError: git could not read *tree* into it; its error is logged.
    """
    index = _git("rev-parse", "--git-path", "index", cwd=repo)
    with tempfile.TemporaryDirectory() as scratch:
        env = {"GIT_INDEX_FILE": os.path.join(scratch, "index")}
        with contextlib.suppress(OSError):  # without the copy every file is read
            named = _git_path(repo, index.stdout.removesuffix("\n"))
            _copy_index(named, env["GIT_INDEX_FILE"], os.O_EXCL)
        _git_step(repo, env, "read-tree", "--reset", tree)
        yield env


@contextmanager
def _locked_index(repo: Path) -> Iterator[tuple[Path, Path]]:
    """Own Git's index.lock through native creation, interruption, and atomic publication.

    Link a known inode into index.lock exclusively. A Stop immediately after the
    native link can still identify and remove our lock; a pre-existing foreign
    lock never matches it. The candidate lives beside index so its final rename
    is atomic even when the ordinary scratch directory is on another filesystem.
    The link is of the file made here, never of what a symbolic link put in its
    place leads to (``os.link`` follows one by default): a program that can write
    the git dir would get a file from elsewhere on the machine named there.
    Both are named in the folder of the index, opened through no link
    (:func:`_folder`): nothing is made or removed where a link put on the way leads.

    Raises:
        OSError: A link, or no folder, is on the way to the index; or as ``os.link``.
        _GitStepError: git could not name the index; its error is logged.
    """
    index = _git_path(repo, _git_step(repo, {}, "rev-parse", "--git-path", "index").strip())
    lock = Path(str(index) + ".lock")
    owner = f"kiss-index-{uuid.uuid4().hex}"
    with _folder(index.parent) as (folder, at):
        try:
            _write_new(folder, at + owner, "")
            os.link(
                at + owner, at + lock.name,
                src_dir_fd=folder, dst_dir_fd=folder, follow_symlinks=False,
            )
            yield index, lock
        finally:
            with contextlib.suppress(FileNotFoundError):
                held = os.stat(at + lock.name, dir_fd=folder, follow_symlinks=False)
                made = os.stat(at + owner, dir_fd=folder, follow_symlinks=False)
                if os.path.samestat(held, made):
                    os.unlink(at + lock.name, dir_fd=folder)
            with contextlib.suppress(FileNotFoundError):
                os.unlink(at + owner, dir_fd=folder)


def _late_files(checkout: Path, ignore_submodules: str, *options: str) -> str:
    """What ``git status`` finds in *checkout*, untracked files included whatever its config says.

    Args:
        checkout: The directory to look at.
        ignore_submodules: The ``--ignore-submodules=`` option of the look.
        options: Git's own options, put before the command (``--work-tree=.``).

    Returns:
        The porcelain lines; a line naming the failure when git fails,
        so nothing unverified reads as clean.
    """
    late = _git(
        *options, "-c", "status.showUntrackedFiles=normal",
        "status", "--porcelain", ignore_submodules, cwd=checkout,
    )
    if late.returncode != 0:
        return f"git status failed: {late.stderr.strip()}"
    return late.stdout.strip()


def _populated_submodules(top: Path) -> list[Path] | None:
    """The checked-out submodules of *top*, nested ones included, as paths relative to it.

    Returns:
        Their paths, or ``None`` when git cannot read one of the indexes.
    """
    found: list[Path] = []
    pending = [Path()]
    while pending:
        sub = pending.pop()
        listed = _git("ls-files", "-z", "--stage", cwd=top / sub)
        if listed.returncode != 0:
            return None
        for entry in listed.stdout.split("\0"):
            mode, _, path = entry.partition("\t")
            if mode.startswith("160000 ") and (top / sub / path / ".git").exists():
                found.append(sub / path)
                pending.append(sub / path)
    return found


def _holds_marked_files(top: Path) -> bool:
    """Whether a file git was told not to compare is on disk in *top* or a submodule of it.

    A file marked assume-unchanged (a lowercase tag) or skip-worktree
    (``S``) is compared by no ``git status``, ``git diff`` or ``git
    worktree remove``: one that is on disk may hold an edit.  The files
    a sparse checkout leaves out are marked so too, and are not on
    disk.  The submodules are those checked out on disk, whatever
    git's ``submodule.<name>.active`` says (:func:`_populated_submodules`).

    Returns:
        True also when git cannot read an index.
    """
    submodules = _populated_submodules(top)
    if submodules is None:
        return True
    for sub in (Path(), *submodules):
        listed = _git("ls-files", "-v", "-z", cwd=top / sub)
        if listed.returncode != 0:
            return True
        for entry in listed.stdout.split("\0"):
            if entry[:1].islower() or entry[:1] == "S":
                if os.path.lexists(top / sub / entry[2:]):
                    return True
    return False


def _moved_submodules(checkout: Path) -> str:
    """The checked-out submodules of *checkout* whose ``HEAD`` is not the commit its index has.

    A commit made in a submodule shows in no status that leaves
    submodules out, and in none of the submodule's own.  Git runs with
    ``--work-tree=.``: the checkout may be moved aside.

    Returns:
        Their paths, one a line; a line naming the failure when git
        fails, so nothing unverified reads as unmoved.
    """
    listed = _git("--work-tree=.", "ls-files", "-z", "--stage", cwd=checkout)
    if listed.returncode != 0:
        return f"git ls-files failed: {listed.stderr.strip()}"
    moved = []
    for entry in listed.stdout.split("\0"):
        info, _, path = entry.partition("\t")
        mode, _, rest = info.partition(" ")
        if mode == "160000" and (checkout / path / ".git").exists():
            head = _git("--work-tree=.", "rev-parse", "--verify", "HEAD", cwd=checkout / path)
            if head.returncode != 0 or head.stdout.strip() != rest.split(" ")[0]:
                moved.append(path)
    return "\n".join(moved)


def _end_git(
    proc: subprocess.Popen[bytes], source: IO[bytes] | None, reading: bool, ended: threading.Lock,
) -> None:
    """Stop git's process group, if it still runs, and close its pipes and its input.

    The cleanup of :func:`_git`.  Running it again after a run that was
    cut short is safe: a reaped git is not signalled, a closed file
    stays closed.

    Args:
        proc: The ``Popen`` that :func:`_git` held from before the spawn.
        source: The file git read its standard input from, if any.
        reading: Whether ``communicate`` was entered.
        ended: The lock :func:`_git` holds; released once the cleanup is
            complete.
    """
    if source is not None:  # git has its own descriptor
        with contextlib.suppress(OSError):
            source.close()
    if getattr(proc, "pid", None) is not None:  # None: no git was spawned
        # No ``poll()``: git may have exited with its group still running.
        if proc.returncode is None:  # once reaped, its group id may be a stranger's
            terminate_process_group(proc)  # SIGTERM first: git removes its .lock files
        # The pipes go with git (a raised error's traceback holds this
        # ``Popen``).  A close under a Windows reader thread's read would
        # park this one; one that fails is not raised.
        if not (IS_WINDOWS and reading):
            for pipe in filter(None, (proc.stdout, proc.stderr)):
                with contextlib.suppress(OSError):
                    pipe.close()
    if ended.locked():  # not in the repeat of a run that a Stop cut after its release
        ended.release()


def _git_text(data: bytes, verbatim: bool) -> str:
    """Return git output *data* as text: UTF-8, other bytes as surrogate escapes.

    Line ends are translated as text mode would (``\\r\\n`` and ``\\r`` to
    ``\\n``), except in *verbatim* output: that of a ``-z`` command,
    which lists paths NUL-terminated, and of ``rev-parse``, whose
    ``--show-toplevel`` / ``--git-common-dir`` print a path followed by
    one newline.  A carriage return in such a path is part of the name
    (translated, ``a\\rb`` would name the neighbour ``a\\nb``).
    """
    text = data.decode("utf-8", "surrogateescape")
    return text if verbatim else text.replace("\r\n", "\n").replace("\r", "\n")


def _git_stdout_head(
    *args: str,
    cwd: str | Path,
    max_bytes: int,
) -> tuple[str, bool]:
    """Run a git command and return at most *max_bytes* of its stdout.

    Stdout is streamed and the process is killed as soon as the cap is
    reached, so a command whose output is unbounded costs at most
    *max_bytes* of memory.  ``git diff --cached`` over a worktree that
    had copied in 38,081 benchmark result files (38.5 million lines)
    used to be read whole into a string by the commit-message step:
    the daemon grew to 45 GB and the merge thread, which held the
    tab's ``is_merging`` claim, never finished, so every main-tree task
    was refused with "A worktree merge is in progress" until a restart
    (``~/.kiss/kiss-web-stderr.log``, 2026-09-23 15:11 UTC).

    Args:
        *args: Git sub-command and arguments (without the leading ``git``).
        cwd: Working directory for the git command (required).
        max_bytes: Maximum number of stdout bytes to read.

    Returns:
        ``(text, truncated)``: the decoded stdout (cut back to the last
        complete line when truncated) and whether it is incomplete,
        either because more output existed or because git was killed
        after :data:`_GIT_TIMEOUT_SECONDS`.  ``("", False)`` when git
        could not start (no ``git`` on the PATH): the caller takes its
        "no output" path, as it does for a :func:`_git` that failed to
        start.
    """
    cmd, env = _git_command(args, cwd)
    try:
        argv, env = _for_whoever(cmd, cwd, env, None)
        out = run_capped(
            argv, limit=max_bytes, timeout=_GIT_TIMEOUT_SECONDS, env=env, last_full_line=True,
        )
    except (OSError, ValueError) as exc:
        logger.warning("git %s could not start: %s", args[:1], exc)
        return "", False
    if out.timed_out:
        logger.warning("git %s timed out after %ss", args, _GIT_TIMEOUT_SECONDS)
    return out.stdout.decode("utf-8", "replace"), out.truncated or out.timed_out


COMMIT_MESSAGE_DIFF_LIMIT_BYTES: int = 200_000
"""Largest staged patch handed to the commit-message LLM.

See :meth:`GitWorktreeOps.staged_diff`.
"""


@dataclass(frozen=True)
class GitWorktree:
    """Immutable snapshot of a pending worktree task.

    Attributes:
        repo_root: Git repo root path.
        branch: Branch name of the worktree task.
        original_branch: The branch the user was on when the task started,
            or ``None`` if unknown (crash between creation and config write).
        wt_dir: Worktree directory path.
        baseline_commit: SHA of the initial commit that captured the user's
            dirty state (staged, unstaged, untracked files) at worktree
            creation time.  ``None`` when the main worktree was clean or
            for legacy worktrees created before baseline support.
        work_dir: The task's working directory inside the worktree
            (``wt_dir`` plus the original work dir's offset from the
            repo root).  Equals ``wt_dir`` when the task started at the
            repo root.  ``None`` for legacy snapshots created before
            this field existed.
    """

    repo_root: Path
    branch: str
    original_branch: str | None
    wt_dir: Path
    baseline_commit: str | None = None
    work_dir: Path | None = None


class MergeResult(enum.Enum):
    """Outcome of a merge operation."""

    SUCCESS = "success"
    CONFLICT = "conflict"
    CHECKOUT_FAILED = "checkout_failed"
    MERGE_FAILED = "merge_failed"
    STASH_FAILED = "stash_failed"


_WORKTREE_SUBDIR = ".kiss-worktrees"
_WORKTREE_SLUG_PREFIX = "kiss_wt-"
_WORKTREE_BRANCH_PREFIX = "kiss/wt-"

OWN_ENVIRONMENT_BLOCKER = """\
This worktree has no Python environment of its own. It shares the main checkout's:
{environment}

Run that environment's programs on the worktree's sources, for example
    PYTHONPATH={worktree}/src:{worktree}/projects {environment}/bin/pytest ...
(a `uv run PROGRAM` typed directly into the Bash tool is rewritten that way).

This file is not an environment on purpose: uv refuses to build or use one here,
in every form (bash -c, scripts, make), so every test run of this worktree is on
one Python. Do not delete or replace it.
"""
"""The text of the ``.venv`` file of a worktree (:meth:`GitWorktreeOps.block_own_environment`)."""


def _same_path(left: Path, right: Path) -> bool:
    """Return True when both paths denote the same directory.

    Symlinks (``/var`` -> ``/private/var`` on macOS) and relative
    components are resolved first; unresolvable paths fall back to a
    plain comparison so a missing directory never raises.

    Args:
        left: First path.
        right: Second path.

    Returns:
        True when the two paths are the same location.
    """
    try:
        return left.resolve() == right.resolve()
    except OSError:  # pragma: no cover — unreadable path components
        return left == right


def strip_worktree_suffix(path: str) -> str:
    """Return *path* with the ``.kiss-worktrees/kiss_wt-<slug>[/...]``
    suffix removed, leaving the parent repository path.

    Worktree directories are ephemeral — they are deleted when the
    worktree is merged or discarded.  Persisting a worktree path in
    long-lived storage (e.g. ``task_history.extra.work_dir``) would
    leave dangling references the user-visible UI cannot resolve.  Use
    this helper at every persistence boundary that records a
    ``work_dir`` for later display or filtering.

    Paths that do not contain a ``<repo>/.kiss-worktrees/kiss_wt-*``
    segment are returned unchanged, including the empty string.

    Args:
        path: An absolute or relative filesystem path string.

    Returns:
        The parent-repo path string, or the unchanged input when the
        path is not inside a KISS worktree.
    """
    parts, i = _worktree_parts(path)
    if i < 0:
        return path
    parent = "/".join(parts[:i])
    if parent:
        return parent
    return "/" if parts[0] == "" else "."


def _worktree_parts(path: str) -> tuple[list[str], int]:
    """Split *path* on either separator and locate its worktree segment.

    The single scanner behind :func:`strip_worktree_suffix` and
    :func:`inside_kiss_worktree`, so the two agree on every spelling
    (including ``\\``-separated paths read back from storage written
    on Windows).

    Args:
        path: An absolute or relative filesystem path string.

    Returns:
        ``(parts, i)`` where ``parts[i]`` is the ``.kiss-worktrees``
        segment followed by a ``kiss_wt-*`` slug, or ``i == -1`` when
        *path* is not inside a KISS worktree.
    """
    parts = path.replace("\\", "/").split("/")
    for i in range(len(parts) - 1):
        if parts[i] == _WORKTREE_SUBDIR and parts[i + 1].startswith(_WORKTREE_SLUG_PREFIX):
            return parts, i
    return parts, -1


def _porcelain_entries(output: str) -> list[tuple[str, str | None, str]]:
    """Parse ``git status --porcelain -z`` output into entries.

    The one porcelain parser, shared by
    :meth:`GitWorktreeOps.copy_dirty_state` and the merge flow's
    changed-files fallback.  Each entry is ``XY path`` ended by a NUL;
    a rename or copy (``R`` or ``C`` in ``XY``) is ``XY new``, NUL,
    ``old``, NUL.  With ``-z`` git neither quotes nor escapes a path,
    so names with spaces at either end, newlines, quotes, backslashes
    or a `` -> `` come back exactly as on disk (bytes that are not
    UTF-8 as the ``surrogateescape`` characters :func:`_git` decodes
    them to).

    Args:
        output: Raw stdout of ``git status --porcelain -z``.

    Returns:
        ``(code, old_name, new_name)`` tuples in output order: ``code``
        is the two-character status code, ``old_name`` the rename or
        copy source (``None`` for any other entry) and ``new_name`` the
        entry's current path.
    """
    entries: list[tuple[str, str | None, str]] = []
    fields = iter(output.split("\0"))
    for field in fields:
        if len(field) < 4:
            continue
        code = field[:2]
        old_name = next(fields, None) if "R" in code or "C" in code else None
        entries.append((code, old_name, field[3:]))
    return entries


def _under_symlink(root: Path, rel: str) -> bool:
    """True when an ancestor directory of *rel* inside *root* is a symlink.

    Git never lists a path beyond a symlink, so a porcelain entry whose
    ancestor is one (``D  dir/x`` next to ``A  dir`` after the tracked
    ``dir/`` was replaced by a symlink) is a stale child: ``root / rel``
    resolves *through* the link to a file outside the tree, which must
    be neither copied nor removed.
    """
    path = root
    for part in Path(rel).parts[:-1]:
        path = path / part
        if path.is_symlink():
            return True
    return False


@dataclass(frozen=True)
class _Source:
    """An entry of the main worktree as it was opened for :meth:`GitWorktreeOps.copy_dirty_state`.

    Attributes:
        kind: ``"link"``, ``"file"`` or ``"folder"``; ``""`` for anything
            else and for nothing.
        fd: The descriptor the file or folder was opened by, which the
            caller closes; -1 where there is none (a link, nothing,
            Windows).
        target: Where a link points.
    """

    kind: str
    fd: int = -1
    target: str = ""


def _open_entry(folder: int, name: str) -> _Source:
    """Open the entry *name* of the open folder *folder* as it is, following no link.

    What the entry is, is said by what was opened and not by the look
    at the name before: a program at work in the folder cannot put a
    link there in between and have it followed.  That look keeps what
    is neither a regular file nor a folder nor a link (a pipe, a
    socket, a device) from being opened at all: it is nothing to copy.
    Nor is an entry that is gone, or no longer what the look found.

    Raises:
        OSError: The file or folder cannot be opened (its permissions).
    """
    try:
        mode = os.stat(name, dir_fd=folder, follow_symlinks=False).st_mode
        if S_ISLNK(mode):
            return _Source("link", target=os.readlink(name, dir_fd=folder))
        if not (S_ISREG(mode) or S_ISDIR(mode)):
            return _Source("")
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY
        fd = os.open(name, flags, dir_fd=folder)
    except OSError as e:
        if e.errno in (errno.ENOENT, errno.ELOOP, errno.EINVAL, errno.ENXIO):
            return _Source("")
        raise
    mode = os.fstat(fd).st_mode
    if S_ISREG(mode) or S_ISDIR(mode):
        return _Source("file" if S_ISREG(mode) else "folder", fd)
    os.close(fd)
    return _Source("")


def _open_folder(name: str, folder: int | None = None) -> int:
    """Open the folder *name* to reach what it holds, following no link at its name.

    *name* is an entry of the open folder *folder*, or a path where
    there is none.  It is opened for the way through it where the
    system has such a descriptor (``O_PATH``): a folder that may be
    entered and not listed is on a way all the same, as it is for a
    path.  Where it has none (macOS) the folder is opened to be read,
    which a folder that may only be entered refuses.

    Raises:
        OSError: No folder is at the name (a link, a file, nothing), or
            it may not be reached.
    """
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_PATH", os.O_RDONLY)
    return os.open(name, flags, dir_fd=folder)


def _lies_below(inner: int, folder: int, through: list[str]) -> bool:
    """Whether the open folder *inner* lies right below the folders *through* of the open *folder*.

    *inner* was opened by a path through folders that were not opened
    themselves, so a link at one of their names was followed.  Its own
    parents tell: each folder above it (``..``, which no program can
    point elsewhere) has to be the very one its name finds, the name
    not followed.

    Raises:
        OSError: A folder of *through* went, or *inner* may not be entered.
    """
    above = ""
    for depth in range(len(through), 0, -1):
        above = os.path.join(above, os.pardir)
        named = os.stat(os.path.join(*through[:depth]), dir_fd=folder, follow_symlinks=False)
        if not os.path.samestat(named, os.stat(above, dir_fd=inner)):
            return False
    return True


def _open_way(folder: int, names: Iterable[str]) -> int:
    """Open the folder that *names* lead to from the open folder *folder*, following no link.

    Each folder is opened in the one above it (:func:`_open_folder`),
    and the caller closes the last.  Where the system has no descriptor
    for the way alone (no ``O_PATH``), a folder that may be entered and
    not read does not open: it is gone through by its name, as a path
    goes, and the next folder that opens has to lie right below it
    (:func:`_lies_below`), so a link put at that name leads nowhere.
    The last folder is always opened: what is read or written in it is
    never reached by a name alone.

    Raises:
        OSError: No folder is at a name (a link, a file, nothing), a
            link was at a name gone through, or a folder may not be
            reached (the last one: not opened).
    """
    at = os.dup(folder)
    through: list[str] = []
    try:
        for name in names:
            way = os.path.join(*through, name)
            try:
                inner = _open_folder(way, at)
            except PermissionError:
                if hasattr(os, "O_PATH"):
                    raise
                through.append(name)
                continue
            above, at = at, inner
            try:
                if through and not _lies_below(at, above, through):
                    raise OSError(errno.ELOOP, "a link was on the way", way)
            finally:
                os.close(above)
            through = []
        if through:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), os.path.join(*through))
    except BaseException:
        os.close(at)
        raise
    return at


def _open_path(path: Path) -> int:
    """Open the folder *path* through every folder above it: the open of :func:`_opened`.

    Through :func:`_held`, which closes the folder.

    Raises:
        OSError: A link, or no folder, is on the way.
    """
    way = Path(os.path.abspath(path))
    root = _open_folder(way.anchor)
    try:
        return _open_way(root, way.parts[1:])
    except OSError as e:
        raise OSError(e.errno, f"no folder without a link leads to {path}: {e.filename}") from e
    finally:
        os.close(root)


def _opened(path: Path) -> contextlib.AbstractContextManager[int]:
    """Open the folder *path* for the block, through every folder above it and following no link.

    The repository and its worktree may lie where a program is at work
    (a guest's, in a folder lent to guests) that moves a folder on the
    way aside and puts a link at its name: by its path, the dirty
    state would then be read or written wherever that link points.
    So no link leads to what is opened here, and it stays the same
    folder while the entries are copied, whatever its path becomes.

    Raises:
        OSError: A link, or no folder, is on the way.
    """
    return _held(_open_path, path)


def _open_source(root: int | None, repo: Path, rel: str) -> _Source:
    """Open the entry *rel* of the main worktree, open as *root*, to copy it, following no link.

    Every folder on the way is opened in the one above it
    (:func:`_open_way`) and has to be a folder itself; the entry is
    opened in the last one (:func:`_open_entry`).  So a name that a
    program swaps for a link while the dirty state is copied leads to
    no file outside the repository, and a way that does not lead to
    the entry (a link on it, a folder that went) has nothing to copy.

    On Windows no descriptor names a folder (*root* is ``None``), and
    no guest's program runs there: the entry of *repo* is looked at by
    name and not opened.

    Raises:
        OSError: A folder on the way may not be entered, or the entry
            cannot be opened (:func:`_open_entry`).
    """
    if root is None:
        src = repo / rel
        if src.is_symlink():
            return _Source("link", target=os.readlink(src))
        return _Source("file" if src.is_file() else "folder" if src.is_dir() else "")
    *above, name = Path(rel).parts
    try:
        folder = _open_way(root, above)
    except OSError as e:
        if e.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            return _Source("")
        raise
    try:
        return _open_entry(folder, name)
    finally:
        os.close(folder)


def _mode(folder: int | None, name: str) -> int:
    """Return the mode of the entry *name* of the open folder *folder*, a link not followed.

    0 where there is no such entry.  Here and below, *name* is the
    entry's path where no descriptor names a folder (*folder* is
    ``None``: Windows).
    """
    try:
        return os.stat(name, dir_fd=folder, follow_symlinks=False).st_mode
    except FileNotFoundError:
        return 0


def _remove_entry(folder: int | None, name: str) -> bool:
    """Remove the entry *name* of the open folder *folder* and say whether there was one.

    A link goes and is not followed; a folder goes with all it holds.
    """
    mode = _mode(folder, name)
    if S_ISDIR(mode):
        shutil.rmtree(name, dir_fd=folder)
    elif mode:
        os.unlink(name, dir_fd=folder)
    return mode != 0


def _open_target(
    root: int | None, wt_dir: Path, rel: str, make: bool
) -> tuple[int | None, str] | None:
    """Return the folder of the worktree that the entry *rel* lies in, open, and its name in it.

    The folder is reached from *root*, the open worktree, through every
    folder on the way, each opened in the one above it: a program at
    work in the worktree cannot put a link on the way and have the
    entry written, or removed, where that link points.  With *make* a
    folder that is missing is made.  The caller closes the folder.

    Where no descriptor names a folder (*root* is ``None``: Windows)
    the entry is named by its path in *wt_dir*, with no folder.

    Returns:
        ``None`` where the entry has no folder: a link is on the way
        (the entry of that link installs it in the worktree, and takes
        the stale folder with it), or, without *make*, no folder is.

    Raises:
        OSError: With *make*, a file is on the way; or a folder cannot
            be opened or made.
    """
    *above, name = Path(rel).parts
    if root is None:
        if _under_symlink(wt_dir, rel):
            return None
        if make:
            (wt_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        return None, str(wt_dir / rel)
    folder = os.dup(root)
    for part in above:
        try:
            mode = _mode(folder, part)
            if S_ISLNK(mode) or not (make or S_ISDIR(mode)):
                return None
            if not mode:
                os.mkdir(part, dir_fd=folder)
            inner = _open_folder(part, folder)
        finally:
            os.close(folder)
        folder = inner
    return folder, name


def _remove_target(root: int | None, wt_dir: Path, rel: str) -> bool:
    """Remove the entry *rel* of the worktree, reached as :func:`_open_target` reaches it."""
    with _kept(_place_fd, _open_target, root, wt_dir, rel, make=False) as place:
        return place is not None and _remove_entry(*place)


def _copy_file(
    source: int, src: Path, folder: int | None, name: str, flags: int = os.O_CREAT | os.O_EXCL
) -> None:
    """Copy the open regular file *source* to the file *name* of the open folder *folder*.

    As ``shutil.copy2`` copies *src*, with its mode and times and less
    the extended attributes: the bytes come from the descriptor, so a
    link put at *src* since is not followed, and the copy is opened in
    its folder (:func:`_open_file`, with *flags*: a new file, unless
    they say to empty the one that is there), so a link put at its
    name or on the way to it is not written through.  Without a
    descriptor (-1: Windows) the file is copied by its name.
    """
    if source == -1:
        shutil.copy2(str(src), name)
        return
    status = os.fstat(source)
    with (
        _held(_open_file, folder, name, os.O_WRONLY | flags) as created,
        open(created, "wb", closefd=False) as written,
        open(source, "rb", closefd=False) as read,
    ):
        shutil.copyfileobj(read, written)
        written.flush()  # a write after this would change the times set now
        os.chmod(created, S_IMODE(status.st_mode))
        os.utime(created, ns=(status.st_atime_ns, status.st_mtime_ns))


def _copy_folder(source: int, src: Path, folder: int | None, name: str) -> None:
    """Copy what the open folder *source* holds into the folder *name* of the open folder *folder*.

    As ``shutil.copytree`` copies *src* but for ``.git`` entries (links
    as links, into a folder that is there; a file or a link at the name
    goes first).  Every entry is opened in the descriptor of its folder
    (:func:`_open_entry`) and written in the descriptor of the folder
    it goes to: a file or a folder that became a link since the folder
    was listed is copied as that link and not followed, and a folder of
    the copy that became a link is not written through.  What is
    neither file, folder nor link is left out, as it is at the top of
    the worktree.  Without a descriptor (-1: Windows) the tree is
    copied by name.
    """
    if not S_ISDIR(_mode(folder, name)):
        _remove_entry(folder, name)
        os.mkdir(name, dir_fd=folder)
    if source == -1:
        shutil.copytree(
            str(src), name, dirs_exist_ok=True, symlinks=True,
            ignore=shutil.ignore_patterns(".git"),
        )
        return
    with _held(
        os.open, name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=folder
    ) as copy:
        for inner in os.listdir(source):
            if inner == ".git":
                continue
            with _kept(_source_fd, _open_entry, source, inner) as entry:
                if entry.kind == "folder":
                    _copy_folder(entry.fd, src / inner, copy, inner)
                elif entry.kind:
                    _remove_entry(copy, inner)
                    if entry.kind == "link":
                        os.symlink(entry.target, inner, dir_fd=copy)
                    else:
                        _copy_file(entry.fd, src / inner, copy, inner)
        status = os.fstat(source)
        os.chmod(copy, S_IMODE(status.st_mode))
        os.utime(copy, ns=(status.st_atime_ns, status.st_mtime_ns))


class _NotTheGuestsError(guest.Refused, PermissionError):
    """A folder is not one the current guest may work in: the daemon does nothing in it."""


def _below_real(repo: Path, path: Path) -> Path:
    """Return *path*, which lies below *repo*, as it lies below the real folder of *repo*.

    A repository may be reached through a link above it.  Its folder is
    resolved here, once, and what the daemon then does in the
    repository goes by that path: :func:`_folder` follows no link, so
    one put below the repository is refused and not resolved.  A *path*
    that is not below *repo* (a worktree kept elsewhere) is a tree of
    its own: the folder that holds it is resolved, its own name is not.
    """
    way, real = Path(os.path.abspath(path)), os.path.realpath(repo)
    for root in (os.path.abspath(repo), real):
        with contextlib.suppress(ValueError):
            return Path(real, way.relative_to(root))
    return Path(os.path.realpath(way.parent), way.name)


@contextmanager
def _folder(top: Path, *below: str, make: bool = False) -> Iterator[tuple[int | None, str]]:
    """Open the folder that the names *below* lead to from the folder *top*, for the block.

    What the daemon itself makes, reads, writes, renames, links or removes
    in a repository, its git dir or a worktree goes through here: the
    daemon has the rights of the account whoever it works for, and a
    program at work in such a tree (a guest's, in a folder lent to
    guests) can put a link there, so that by a path the daemon would
    act wherever the link points.  *top* is opened through every folder
    above it (:func:`_opened`) and each name of *below* in the folder
    above it, a link followed nowhere; the entry is then named in the
    open folder (``dir_fd``), with a call that follows no link at the
    name.  With *make*, a folder of *below* that is missing is made.

    For a guest of the machine *top* is also a folder the guest may
    work in (:func:`kiss.core.guest.writable`): a repository says
    itself where its git dir is, and the daemon does nothing for a
    guest in a folder of somebody else.  The guest's store is held
    open for the block (:func:`kiss.core.guest.store_held`), as it is
    where the daemon writes a file for a guest elsewhere: nothing is
    made beside a store that was sealed meanwhile.

    Yields:
        The open folder and the text that goes before the name of an
        entry: ``""``.  Where no descriptor names a folder (Windows,
        which runs no program of a guest) the folder is ``None`` and
        the text is its path with the separator: the entry goes by its
        path, as in :func:`_mode`.

    Raises:
        OSError: A link, or no folder, is on the way; a folder cannot
            be opened or made; or the folder is not the guest's
            (:class:`_NotTheGuestsError`).
    """
    way = os.path.abspath(top)
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(guest.store_held())
            refusal = guest.writable(way, way)
        except guest.Refused as closed:
            refusal = str(closed)
        if refusal:
            raise _NotTheGuestsError(errno.EACCES, refusal)
        if IS_WINDOWS:
            way = os.path.join(way, *below)
            if make:
                os.makedirs(way, exist_ok=True)
            yield None, os.path.join(way, "")
            return
        with _held(_open_below, top, below, make) as folder:
            yield folder, ""


def _open_below(top: Path, below: Iterable[str], make: bool) -> int:
    """Open the folder that the names *below* lead to from *top*: the open of :func:`_folder`.

    Through :func:`_held`, which closes the folder.
    """
    with _opened(top) as root:
        folder = os.dup(root)
    try:
        for name in below:
            if make:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(name, dir_fd=folder)
            folder, above = _open_folder(name, folder), folder
            os.close(above)
    except BaseException:
        os.close(folder)
        raise
    return folder


def _open_into[**P, T](
    got: list[T], fds: list[int], fd_of: Callable[[T], int],
    opened: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs,
) -> None:
    """Put what ``opened(*args, **kwargs)`` returns in *got*, its descriptor in *fds*."""
    got.append(opened(*args, **kwargs))
    fds.append(fd_of(got[0]))


@contextmanager
def _kept[**P, T](
    fd_of: Callable[[T], int], opened: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
) -> Iterator[T]:
    """Run the block with what ``opened(*args, **kwargs)`` returns, then close its descriptor.

    *fd_of* tells the descriptor of what was opened, -1 where it has
    none.  The Stop of a tool call is an exception raised in its thread
    as a call returns (:mod:`kiss.core.tool_interrupt`).  Raised as an
    open returns, before any statement owns what was opened, it would
    leave the descriptor open for as long as the daemon runs.  So the
    open is one step that a Stop does not split
    (:func:`~kiss.core.tool_interrupt.call_without_injection`), and it
    puts its descriptor where the end of the block finds it.
    """
    got: list[T] = []
    fds: list[int] = []
    try:
        call_without_injection(_open_into, got, fds, fd_of, opened, *args, **kwargs)
        yield got[0]
    finally:
        if fds and fds[0] != -1:
            os.close(fds[0])


def _held[**P](
    opened: Callable[P, int], /, *args: P.args, **kwargs: P.kwargs
) -> contextlib.AbstractContextManager[int]:
    """Run the block with the descriptor that ``opened(*args, **kwargs)`` returns, then close it.

    :func:`_kept` for an open that returns the bare descriptor.
    """
    return _kept(int, opened, *args, **kwargs)


def _source_fd(source: _Source) -> int:
    """Return the descriptor of *source*, as :func:`_kept` asks for it."""
    return source.fd


def _place_fd(place: tuple[int | None, str] | None) -> int:
    """Return the folder of what :func:`_open_target` returned, as :func:`_kept` asks for it."""
    return -1 if place is None or place[0] is None else place[0]


#: How often :func:`_open_file` opens a file that it may make and that is not there.
_RACED_CREATE_TRIES = 5


def _open_file(folder: int | None, name: str, flags: int) -> int:
    """Open the regular file *name* of the open folder *folder*, following no link at its name.

    Nor does the open wait for the other end of a pipe put there.
    Through :func:`_held`, which closes the descriptor.

    An open that makes the file when none is there (``O_CREAT`` without
    ``O_EXCL``) and is told that none is there is tried again: macOS
    answers such an open in an open folder with ``ENOENT`` when another
    process makes the same file at that moment, where it should open the
    file the other one made.  Of two processes that add their first line
    to a file of ``info/`` at once, one failed so.  The next try finds
    the file; a folder that is gone says ``ENOENT`` at every try.

    Raises:
        OSError: A link is at the name, what opened is no regular file,
            or as ``os.open``.
    """
    for flag in ("O_NOFOLLOW", "O_NONBLOCK", "O_BINARY"):
        flags |= getattr(os, flag, 0)
    tries = _RACED_CREATE_TRIES if flags & (os.O_CREAT | os.O_EXCL) == os.O_CREAT else 1
    while True:
        try:
            fd = os.open(name, flags, 0o666, dir_fd=folder)
            break
        except FileNotFoundError:
            tries -= 1
            if not tries:
                raise
    try:
        if not S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "not a regular file", name)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _write_new(folder: int | None, name: str, text: str) -> None:
    """Make the file *name* of the open folder *folder* and write *text* to it.

    Raises:
        FileExistsError: Something is at the name already, a link included.
        OSError: As ``os.open``.
    """
    with (
        _held(_open_file, folder, name, os.O_WRONLY | os.O_CREAT | os.O_EXCL) as made,
        open(made, "w", encoding="utf-8", closefd=False) as file,
    ):
        file.write(text)


def _names(folder: int | None, at: str) -> list[str]:
    """Return the names of the entries of the open folder *folder* (:func:`_folder` gave both)."""
    if folder is None:
        return os.listdir(at)
    with _held(os.open, ".", os.O_RDONLY | os.O_DIRECTORY, dir_fd=folder) as listed:
        return os.listdir(listed)


def _copy_regular(
    folder: int | None, name: str, to_folder: int | None, to_name: str, flags: int
) -> None:
    """Copy the regular file *name* of the open folder *folder* to *to_name* of *to_folder*.

    As :func:`_copy_file`, mode and times included, and a link at
    neither name is followed.  A folder that is ``None`` is none: its
    name is a path (a file of the daemon's own; any file on Windows).
    """
    if IS_WINDOWS:
        shutil.copy2(name, to_name)
        return
    with _held(_open_file, folder, name, os.O_RDONLY) as source:
        _copy_file(source, Path(name), to_folder, to_name, flags)


def _copy_index(index: Path, copy: str, flags: int) -> None:
    """Copy the index file *index* of a repository to the daemon's own file *copy*, date included.

    The folder of the index is opened through no link and the index in
    it (:func:`_folder`): a link put at its name gives the daemon no
    other file to read.  *flags* say whether *copy* is new
    (``os.O_EXCL``) or emptied (``os.O_TRUNC``).

    Raises:
        OSError: A link, or no regular file, is at the name or on the
            way to it; or the file cannot be copied.
    """
    with _folder(index.parent) as (folder, at):
        _copy_regular(folder, at + index.name, None, copy, os.O_CREAT | flags)


def _replace_index(copy: str, index: Path) -> None:
    """Put what the daemon's own file *copy* holds in the place of the index file *index*.

    Through the ``index.lock`` held beside it (:func:`_locked_index`),
    as git does: the lock is written and renamed in the open folder of
    the index, so a link put at the lock's name meanwhile is not written
    through, and a link at the index goes with the rename.

    Raises:
        OSError: A link, or no regular file, is at the lock's name or on
            the way to it; or the file cannot be written or renamed.
    """
    lock = index.name + ".lock"
    with _folder(index.parent) as (folder, at):
        _copy_regular(None, copy, folder, at + lock, os.O_TRUNC)
        os.replace(at + lock, at + index.name, src_dir_fd=folder, dst_dir_fd=folder)


def _file_id(path: Path) -> tuple[int, int] | None:
    """Return the device and inode of the file at *path* itself, ``None`` where no file is.

    They tell a file from another one put in its place, the same
    bytes, size and dates included.  A link is not followed.
    """
    try:
        status = os.lstat(path)
    except OSError:
        return None
    return status.st_dev, status.st_ino


#: The message of the stash entry a repository's merge pushed
#: (:meth:`GitWorktreeOps.stash_if_dirty`), while that entry is the merge's
#: to give back: what tells it from the user's entries, wherever their own
#: ``git stash`` moves it.  One merge runs per repository at a time
#: (``repo_lock``), and each access is one dict operation.
_merge_stash_labels: dict[Path, str] = {}

# Exported stages, not a later snapshot of the live index: rollback must keep
# unrelated user staging and refuse an overlapping user resolution.
_merge_index_stages: dict[Path, str] = {}

#: What the conflicted merge of a repository wrote, from
#: :meth:`GitWorktreeOps.begin_conflicted_merge` until it is committed or
#: taken back: the tree, conflict markers included, the paths left
#: unmerged and the branch the checkout was on (``None``: detached).
#: Kept here because any git command of the merge agent may drop
#: ``AUTO_MERGE``, and a ``git switch`` of the user's may leave the
#: branch.  One merge runs per repository at a time (``repo_lock``), and
#: each access is one dict operation.
_conflicted_merges: dict[Path, tuple[str, list[str], str | None]] = {}

#: How often :meth:`GitWorktreeOps._drop_stash` goes for an entry that the
#: user's stash commands keep moving.
_STASH_DROP_ATTEMPTS = 3

#: What a checkout's git directory holds while a merge, a rebase (or ``am``),
#: a cherry-pick or a revert is under way in it, one commit or a sequence.
_OPERATION_STATE = (
    "MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "sequencer", "rebase-merge", "rebase-apply",
)


def _stash_entry(repo: Path, label: str) -> tuple[str, int] | None:
    """Find the stash entry of *repo* whose message ends with *label*.

    Args:
        repo: Git repo root path.
        label: The message a :meth:`GitWorktreeOps.stash_if_dirty` pushed under.

    Returns:
        ``(sha, position)``, the entry being ``stash@{position}`` right
        now; ``("", -1)`` when the stash does not hold it; None when git
        could not list the stash.
    """
    listed = _git("stash", "list", "--format=%H %gs", cwd=repo)
    if listed.returncode != 0:
        return None
    for position, line in enumerate(listed.stdout.splitlines()):
        if line.endswith(label):
            return line.partition(" ")[0], position
    return "", -1


class GitWorktreeOps:
    """Stateless helper class with all git worktree operations.

    Every method is a ``@staticmethod`` — no instance state.  All git
    interactions are encapsulated here so callers never need to parse
    returncode or stderr.
    """

    @staticmethod
    def discover_repo(path: Path) -> Path | None:
        """Find the git repo root containing *path*.

        Args:
            path: Directory to start searching from.

        Returns:
            The repo root path, or ``None`` if *path* is not in a repo.
        """
        result = _git("rev-parse", "--show-toplevel", cwd=path)
        if result.returncode != 0:
            return None
        # Only git's record terminator goes: ``strip()`` would turn a
        # root named ``project `` into its neighbour ``project``.
        return Path(result.stdout.removesuffix("\n"))

    @staticmethod
    def current_branch(repo: Path) -> str | None:
        """Return the current branch name, or ``None`` for detached HEAD.

        Args:
            repo: Git repo root path.

        Returns:
            Branch name string, or ``None`` if HEAD is detached or empty.
            Read off the branch's full ref: the abbreviated name of a
            branch that shares its name with a tag is ``heads/<name>``,
            and a checkout of that detaches ``HEAD`` on the tag.
        """
        result = _git("rev-parse", "--symbolic-full-name", "HEAD", cwd=repo)
        ref = result.stdout.strip()
        if result.returncode != 0 or not ref.startswith("refs/heads/"):
            return None
        return ref.removeprefix("refs/heads/")

    @staticmethod
    def create(repo: Path, branch: str, wt_dir: Path) -> bool:
        """Create a new worktree with a new branch.

        Args:
            repo: Git repo root path.
            branch: New branch name to create.
            wt_dir: Directory for the new worktree.

        The new worktree is registered with ``git worktree add`` and
        stamped with this process's pid (:meth:`save_owner_pid`) under
        the cross-process reclaim lock (:func:`_reclaim_process_lock`).
        ``repo_lock`` only serialises threads of ONE process, so a
        second Sorcar process running
        :meth:`reclaim_orphaned_worktrees` in between the two steps
        used to find a registered ``kiss/wt-*`` worktree with no owner
        and no ``kiss-original`` config, treat it as a legacy orphan,
        and squash-merge (a no-op) and DELETE it under the process
        that was about to run a task in it.  Holding the reclaim lock
        across both steps means a
        concurrent reclaim either finishes before the worktree exists
        or sees it already owned by a live pid and skips it.

        The owner stamp is part of a successful creation, not a
        best-effort extra: a worktree returned without it (``git
        config`` failed — e.g. another git process held
        ``.git/config.lock``) would be exactly the owner-less "legacy
        orphan" a peer process deletes the moment the lock above is
        released.  So a failed stamp removes the just-added worktree
        and branch — still under the reclaim lock — and reports
        failure, and the caller falls back the same way it does for a
        failed ``worktree add``.

        Returns:
            True if the worktree was created AND stamped with this
            process's pid, False otherwise (nothing is left on disk).
        """
        # ``repo_lock`` first, flock second — the file-wide order (see
        # ``_reclaim_process_lock``).  The failed-stamp path below calls
        # ``remove``, which takes ``repo_lock``; taking only the flock
        # here would invert the order against ``sweep_orphaned_state``
        # (repo_lock -> flock) and deadlock.  ``repo_lock`` is an RLock,
        # so callers already holding it are unaffected.
        return locked_call(
            repo_lock(repo), GitWorktreeOps._add_worktree_locked,
            repo, branch, wt_dir, ("-b", branch, str(wt_dir)), True,
        )

    @staticmethod
    def _add_worktree_locked(
        repo: Path,
        branch: str,
        wt_dir: Path,
        add_args: tuple[str, ...],
        new_branch: bool,
    ) -> bool:
        """``git worktree add`` + owner stamp under the reclaim lock.

        Shared body of :meth:`create` and :meth:`reattach`, run under
        ``repo_lock``: *add_args* follow ``git worktree add``.  When the
        owner stamp fails the add is undone: the worktree is removed,
        and so is the branch when the add created it (*new_branch*).
        """
        with _reclaim_process_lock(repo):
            result = _git("worktree", "add", *add_args, cwd=repo)
            if result.returncode != 0:
                logger.warning("Failed to add worktree: %s", result.stderr.strip())
                return False
            if not GitWorktreeOps.save_owner_pid(repo, branch):
                logger.warning(
                    "Removing freshly added worktree %s: its owner pid "
                    "could not be recorded, so another process's reclaim "
                    "would delete it under this one",
                    wt_dir,
                )
                GitWorktreeOps.remove(repo, wt_dir)
                if new_branch:
                    GitWorktreeOps.delete_branch(repo, branch)
                return False
        return True

    @staticmethod
    def reattach(repo: Path, branch: str, wt_dir: Path) -> bool:
        """Check the existing *branch* out again as the worktree *wt_dir*.

        Used after a merge failed once the worktree directory was
        already removed (its commits are safe on *branch*): the task
        gets its working copy back and can fix the problem and retry.
        Registered and owner-stamped like :meth:`create`, under the
        same locks.

        Args:
            repo: Git repo root path.
            branch: The existing ``kiss/wt-*`` branch.
            wt_dir: Directory for the worktree.

        Returns:
            True when the worktree exists and is stamped, False
            otherwise (nothing is left on disk).
        """
        return locked_call(
            repo_lock(repo), GitWorktreeOps._add_worktree_locked,
            repo, branch, wt_dir, (str(wt_dir), branch), False,
        )

    @staticmethod
    def remove(repo: Path, wt_dir: Path) -> None:
        """Remove a worktree directory (best-effort, force).

        Every caller (``discard``, ``cleanup_partial``) intends
        permanent removal of an agent-owned directory, so failures of
        ``git worktree remove`` are escalated rather than abandoned (a
        finished task's worktree goes through :meth:`remove_clean`,
        which forces nothing):

        1. Plain ``--force`` (handles dirty/untracked content).
        2. ``--force --force`` (git requires force twice for worktrees
           locked via ``git worktree lock``).
        3. Direct ``rmtree`` + ``git worktree prune`` (handles
           corrupted worktrees — e.g. a deleted ``.git`` link file —
           that fail git's removal validation entirely).

        Teardown mutates the shared worktree registry under
        ``$GIT_COMMON_DIR/worktrees/``, so it takes ``repo_lock``
        itself rather than relying on every caller to remember: one
        unlocked caller is enough to let an ``rmtree``/``prune`` run
        while another tab holds the lock for ``worktree add`` /
        ``stash`` / ``checkout`` / ``cherry-pick``.  The lock is
        re-entrant, so callers that already hold it are unaffected.

        Args:
            repo: Git repo root path.
            wt_dir: Worktree directory to remove.
        """
        locked_call(repo_lock(repo), GitWorktreeOps._remove_locked, repo, wt_dir)

    @staticmethod
    def _remove_locked(repo: Path, wt_dir: Path) -> None:
        """:meth:`remove`'s body, run under ``repo_lock``."""
        if _same_path(wt_dir, repo):
            # The main working tree is not an agent worktree: git
            # rightly refuses to remove it, and the ``rmtree``
            # fallback below would delete the user's whole project.
            logger.error(
                "Refusing to remove %s: it is the main working tree, "
                "not an agent worktree",
                wt_dir,
            )
            return
        if not wt_dir.exists():
            GitWorktreeOps.prune(repo)
            return
        result = _git("worktree", "remove", str(wt_dir), "--force", cwd=repo)
        if result.returncode != 0:
            result = _git(
                "worktree", "remove", "--force", "--force", str(wt_dir),
                cwd=repo,
            )
        if result.returncode != 0:
            # Resolved once: the folder that is looked at is the one that goes.
            real = _below_real(repo, wt_dir)
            if not GitWorktreeOps._is_linked_worktree(repo, real):
                logger.error(
                    "worktree remove failed: %s; not deleting %s, which git "
                    "does not list as a linked worktree of %s",
                    result.stderr.strip(), wt_dir, repo,
                )
                return
            logger.warning(
                "worktree remove failed: %s; deleting directory directly",
                result.stderr.strip(),
            )
            GitWorktreeOps._rmtree_reporting_leftovers(real)
            GitWorktreeOps.prune(repo)

    @staticmethod
    def remove_clean(repo: Path, wt_dir: Path) -> str:
        """Remove a worktree that holds no uncommitted work; nothing is forced.

        How the worktree of a finished task goes (``_finalize_worktree``).
        Unlike :meth:`remove`, a modified or untracked file keeps the
        worktree: ``git worktree remove`` looks for one itself right
        before it deletes (untracked ones whatever the user's
        ``status.showUntrackedFiles`` says), so a file written after the
        caller's own ``git status`` is not deleted with the rest; Bash
        and the editors take no lock.  Git also refuses a clean worktree
        with submodules checked out, and ``--force`` would skip that
        look for late files with the submodule rule, so such a worktree
        goes through :meth:`_remove_moved_aside`; a worktree git
        refuses for another reason (a locked one) is left alone.

        Args:
            repo: Git repo root path.
            wt_dir: Worktree directory to remove.

        Returns:
            ``""`` once the directory is gone, else why it is still
            there, in git's words.
        """
        if not wt_dir.exists():
            GitWorktreeOps.prune(repo)
            return ""
        lock = repo_lock(repo)
        remove = ("-c", "status.showUntrackedFiles=normal", "worktree", "remove", str(wt_dir))
        # LC_ALL=C: the refusal is told apart by its text below.
        result = locked_call(lock, _git, *remove, cwd=repo, env={"LC_ALL": "C"})
        if not wt_dir.exists():
            return ""
        if "containing submodules" in result.stderr:
            return locked_call(lock, GitWorktreeOps._remove_moved_aside, repo, wt_dir)
        return f"git worktree remove failed: {result.stderr.strip()}"

    @staticmethod
    def _remove_moved_aside(repo: Path, wt_dir: Path) -> str:
        """Remove a clean worktree git keeps only for its checked-out submodules.

        The directory is found clean, submodules included, moved aside
        in one step, looked at once more there (the worktree and each
        of its submodules), where no path leads to it any longer, and
        only then deleted: a file written after the first look is found
        by the second one, which puts the worktree back.  It is moved
        in the folder that holds it, opened through no link
        (:func:`_folder`): a link put on the way moves nothing where it
        leads.

        Returns:
            ``""`` once the worktree is gone, else what keeps it.
        """
        # Every submodule is looked into, whatever ``submodule.<name>.ignore``
        # or ``diff.ignoreSubmodules`` hides from the user's own status.
        leftover = _late_files(wt_dir, "--ignore-submodules=none")
        submodules = _populated_submodules(wt_dir)
        if leftover or submodules is None:
            return leftover or "git cannot list the checked-out submodules"
        real = _below_real(repo, wt_dir)
        aside = real.with_name(f"{real.name}.removing")
        try:
            with _folder(real.parent) as (folder, at):
                os.rename(at + real.name, at + aside.name, src_dir_fd=folder, dst_dir_fd=folder)
                # Each checkout is looked at on its own: a submodule's git
                # directory names its old path as its work tree.  Its files are
                # looked at there, the commits of its submodules from it.
                for checkout in (aside, *(aside / sub for sub in submodules)):
                    late = _late_files(
                        checkout, "--ignore-submodules=all", "--work-tree=.",
                    ) or _moved_submodules(checkout)
                    if late:
                        os.rename(
                            at + aside.name, at + real.name, src_dir_fd=folder, dst_dir_fd=folder,
                        )
                        return late
        except OSError as exc:
            return f"git worktree remove failed: {exc}"
        GitWorktreeOps._rmtree_reporting_leftovers(aside)
        GitWorktreeOps.prune(repo)
        return ""

    @staticmethod
    def _rmtree_reporting_leftovers(path: Path) -> None:
        """Delete the directory *path*, logging an error for whatever survives.

        ``shutil.rmtree(ignore_errors=True)`` swallows every failure,
        so a directory the current user cannot delete (root-owned
        output a Docker container wrote into a bind-mounted worktree)
        used to linger silently under ``.kiss-worktrees/``.  The error
        names the directory so the user knows it needs ``sudo rm -rf``.

        The folder that holds *path* is opened through no link
        (:func:`_folder`) and the directory deleted in it by its name:
        with a link on the way, or at the name, nothing is deleted
        where it leads, and the error says so.

        Args:
            path: Directory to delete, the links above its tree
                resolved (:func:`_below_real`).
        """
        try:
            with _folder(path.parent) as (folder, at):
                shutil.rmtree(at + path.name, ignore_errors=True, dir_fd=folder)
                left = _mode(folder, at + path.name)
        except OSError as exc:
            logger.error("Not deleting %s: %s", path, exc)
            return
        if left:
            logger.error(
                "Could not delete %s completely; files remain (not owned "
                "by this user, e.g. written by a root container) — remove "
                "them by hand with sudo rm -rf",
                path,
            )

    @staticmethod
    def prune(repo: Path) -> None:
        """Prune stale worktree bookkeeping entries.

        Rewrites the shared worktree registry, so it takes the
        re-entrant ``repo_lock`` for the same reason :meth:`remove`
        does — a prune racing another tab's ``git worktree add`` can
        drop a registration that is being created.

        Args:
            repo: Git repo root path.
        """
        locked_call(repo_lock(repo), _git, "worktree", "prune", cwd=repo)

    @staticmethod
    def stage_all(wt_dir: Path) -> None:
        """Stage all changes in the worktree (``git add -A``).

        A refused ``git add`` (an embedded repository with no commit,
        an unreadable file, a held ``index.lock``) stages nothing and is
        logged: the caller's "nothing to commit" names no cause.

        Args:
            wt_dir: Worktree directory.
        """
        result = _git("add", "-A", cwd=wt_dir)
        if result.returncode != 0:
            logger.warning("git add -A failed in %s: %s", wt_dir, result.stderr.strip())

    @staticmethod
    def commit_all(wt_dir: Path, message: str) -> bool:
        """Stage all changes and commit in the worktree.

        Args:
            wt_dir: Worktree directory.
            message: Commit message.

        Returns:
            True if a commit was created, False if nothing to commit
            or the commit failed (e.g. pre-commit hook rejection).
        """
        GitWorktreeOps.stage_all(wt_dir)
        return GitWorktreeOps.commit_staged(wt_dir, message)

    @staticmethod
    def commit_staged(
        wt_dir: Path,
        message: str,
        *,
        no_verify: bool = False,
    ) -> bool:
        """Commit already-staged changes without re-staging.

        Unlike :meth:`commit_all`, this does **not** run ``git add -A``
        first.  Use when the caller has already staged the desired
        changes (e.g. via :meth:`stage_all`).

        Args:
            wt_dir: Worktree directory with pre-staged changes.
            message: Commit message.
            no_verify: If True, pass ``--no-verify`` to skip pre-commit
                and commit-msg hooks.  Use for infrastructure commits
                (e.g. baseline snapshots) that must always succeed.

        Returns:
            True if a commit was created, False if nothing was staged
            or the commit failed (e.g. pre-commit hook rejection).
        """
        if not GitWorktreeOps.has_staged_changes(wt_dir):
            return False
        return GitWorktreeOps._git_commit(wt_dir, message, no_verify=no_verify)

    @staticmethod
    def _git_commit(
        wt_dir: Path, message: str, *, no_verify: bool = False, env: dict[str, str] | None = None,
    ) -> bool:
        """:meth:`commit_staged` without the index check, for callers that just did it.

        *env* names the index to commit instead of the one of *wt_dir* (:func:`_own_index`).
        """
        # The message goes on stdin: an argv string is capped at the
        # kernel's single-argument limit (128 KiB on Linux).
        # ``--cleanup=whitespace`` is git's default for a message that
        # is not edited; pinning it keeps a user's ``commit.cleanup=strip``
        # from deleting the message's ``#`` lines (Markdown headings,
        # ``#123`` references) or rejecting an all-``#`` message as empty.
        cmd = ["commit", "--cleanup=whitespace", "-F", "-"]
        if no_verify:
            cmd.append("--no-verify")
        result = _git(*cmd, cwd=wt_dir, env=env, input=message)
        if result.returncode != 0:
            logger.warning(
                "git commit failed: %s",
                result.stderr.strip(),
            )
            return False
        return True

    @staticmethod
    def has_uncommitted_changes(wt_dir: Path) -> bool:
        """Check if the working tree or index has uncommitted changes.

        Args:
            wt_dir: Git working directory to check.

        Returns:
            True if there are staged, unstaged, or untracked changes.
            A failed status command (timeout, corrupt index, ...) is
            reported as dirty so callers never destroy a worktree whose
            cleanliness could not actually be verified.
        """
        return bool(GitWorktreeOps.status_porcelain(wt_dir))

    @staticmethod
    def status_porcelain(wt_dir: Path) -> str:
        """Return the ``git status --porcelain`` output, failing closed.

        Used by failure-path warnings (e.g.
        :meth:`~kiss.agents.sorcar.sorcar_agent.SorcarAgent._finalize_worktree`)
        to embed the exact leftover files in the log so an operator
        can tell a real pre-commit-hook rejection apart from a race
        leftover or a corrupt index without having to ssh in and
        run git themselves, and by before/after comparisons that
        decide whether a tree may be reset or cleaned.

        Args:
            wt_dir: Git working directory to inspect.

        Returns:
            The stripped porcelain output: empty exactly when git
            reports a clean tree.  When ``git status`` fails (timeout,
            corrupt index, bad config, ...) the result is a non-empty
            line naming the failure, so every caller reads the tree
            as dirty and unverifiable rather than clean.
        """
        status = GitWorktreeOps._status(wt_dir)
        if status.returncode != 0:
            logger.warning(
                "git status failed in %s (rc=%s): %s; treating as dirty",
                wt_dir, status.returncode, status.stderr.strip(),
            )
            return f"git status failed (rc={status.returncode}): {status.stderr.strip()}"
        return status.stdout.strip()

    @staticmethod
    def _status(wt_dir: Path) -> subprocess.CompletedProcess[str]:
        """Run ``git status --porcelain``, listing untracked files whatever the config says.

        ``--untracked-files=normal`` overrides a user's
        ``status.showUntrackedFiles=no`` (common in dotfile repos and
        large monorepos).  Callers decide from this output whether a
        tree is clean: a merge that read a tree with hidden untracked
        files as clean skipped the ``stash push --include-untracked``
        that keeps them out of its way.
        """
        return _git("status", "--porcelain", "--untracked-files=normal", cwd=wt_dir)

    @staticmethod
    def has_staged_changes(wt_dir: Path) -> bool:
        """Report whether the index differs from ``HEAD``.

        Uses ``git diff --cached --quiet``, which produces no output, so
        the check costs nothing however large the staged changes are.
        Its exit status is 0 for no difference and 1 for a difference;
        any other status is a git failure (corrupt index, timeout, ...),
        which is logged and reported as "staged" so the caller's commit
        attempt surfaces git's own error instead of silently dropping
        the work.

        Args:
            wt_dir: Worktree directory to inspect.

        Returns:
            True if anything is staged (or git could not tell).
        """
        result = _git("diff", "--cached", "--quiet", cwd=wt_dir)
        if result.returncode not in (0, 1):
            logger.warning(
                "git diff --cached --quiet failed in %s (rc=%s): %s; treating as staged",
                wt_dir, result.returncode, result.stderr.strip(),
            )
        return result.returncode != 0

    @staticmethod
    def staged_diff(wt_dir: Path) -> str:
        """Return the staged diff text, bounded for use in an LLM prompt.

        Args:
            wt_dir: Worktree directory (must have staged changes).

        Returns:
            The diff text (see :meth:`prompt_diff`), or empty string if
            no staged changes.
        """
        return GitWorktreeOps.prompt_diff(wt_dir, "--cached")

    @staticmethod
    def prompt_diff(wt_dir: Path, changes: str) -> str:
        """Return the text of ``git diff <changes>``, bounded for use in an LLM prompt.

        At most :data:`COMMIT_MESSAGE_DIFF_LIMIT_BYTES` of the patch are
        ever read (see :func:`_git_stdout_head`).  When the patch is
        larger, the result starts with a truncation note carrying the
        ``--shortstat`` totals (files changed, insertions, deletions
        over ALL changes), then the head of the ``--stat`` file list
        (bounded to a quarter of that cap), then the head of the patch.
        The model thus always sees the full scope even when the file
        list itself is too long to enumerate.

        Args:
            wt_dir: Worktree directory.
            changes: What to diff: ``--cached`` (the staged changes) or
                a revision range (``origin/main...HEAD``).

        Returns:
            The diff text, or empty string when *changes* is empty.
        """
        max_bytes = COMMIT_MESSAGE_DIFF_LIMIT_BYTES
        patch, truncated = _git_stdout_head("diff", changes, cwd=wt_dir, max_bytes=max_bytes)
        if not truncated:
            return patch.strip()
        totals = _git("diff", changes, "--shortstat", cwd=wt_dir).stdout.strip()
        stat, _ = _git_stdout_head(
            "diff", changes, "--stat", cwd=wt_dir, max_bytes=max_bytes // 4,
        )
        return (
            f"[Patch truncated to its first {max_bytes:,} bytes; "
            f"the summary below covers all changes: {totals}]\n\n"
            f"{stat.strip()}\n\n{patch.strip()}"
        )

    @staticmethod
    def checkout(repo: Path, branch: str) -> tuple[bool, str]:
        """Checkout a branch in the main worktree.

        Args:
            repo: Git repo root path.
            branch: Branch name to checkout.

        Returns:
            ``(True, "")`` on success, ``(False, stderr)`` on failure.
            The stderr string describes why the checkout failed (e.g.
            dirty working tree, missing branch, an ignored file where
            *branch* tracks one: ``--no-overwrite-ignore`` keeps git
            from silently replacing it).  Only a local branch is
            checked out (``git switch --no-guess``): once *branch* is
            deleted, ``git checkout`` took a tracked file of that name
            for a path to restore, a tag for a commit to detach
            ``HEAD`` on and a remote's branch for one to create, and
            reported success each time.  No checkout is attempted
            while a git operation of the user's is under way (see
            :meth:`operation_in_progress`): it would take ``HEAD`` off
            a rebase they paused.
        """
        if GitWorktreeOps.operation_in_progress(repo):
            return (False, "a merge, rebase, cherry-pick or revert is under way")
        result = _git("switch", "--no-overwrite-ignore", "--no-guess", branch, cwd=repo)
        if result.returncode == 0:
            return (True, "")
        return (False, result.stderr.strip())

    @staticmethod
    def operation_in_progress(repo: Path) -> bool:
        """Whether a merge, rebase, cherry-pick or revert is under way in *repo*.

        It is the user's, and a task merge keeps out of it: ``git
        stash`` would end it (its reset takes ``MERGE_HEAD`` and the
        like away), a commit made now would be taken for its own, and
        the cleanup of a conflicted merge (``cherry-pick --quit``)
        would forget the picks still to come.

        Args:
            repo: Git repo root path.

        Returns:
            True when one is, also when git could not name the
            checkout's git directory.
        """
        git_dir = _git("rev-parse", "--absolute-git-dir", cwd=repo)
        return git_dir.returncode != 0 or any(
            os.path.lexists(os.path.join(git_dir.stdout.removesuffix("\n"), name))
            for name in _OPERATION_STATE
        )

    @staticmethod
    def stash_if_dirty(repo: Path) -> bool | None:
        """Stash uncommitted changes if the working tree or index is dirty.

        Uses ``git stash push --include-untracked`` so both staged and
        unstaged changes (including new files) are saved, under a
        message of its own: :meth:`stash_pop` finds the entry by it.

        A Stop injected while the push runs is raised once the push has
        ended (:func:`~kiss.core.tool_interrupt.call_without_injection`),
        not by ending git as :func:`_git` otherwise does.  The push
        stores its entry first and takes the changes out of the tree
        afterwards (``git clean``, then ``git reset --hard``): ended in
        between, it leaves an entry that no ``git stash apply`` gives
        back, the changes it holds being still in the way; and ended
        as its reset creates ``index.lock``, it leaves that file (git
        removes on a signal only the lock files it has registered,
        which it does after creating them), on which every later git
        command of the checkout fails.

        Args:
            repo: Git repo root path.

        Returns:
            True if a stash entry was created, False if the tree was
            clean, None if the tree is dirty but ``git stash push``
            failed, created no entry, or was not run because a git
            operation of the user's is under way (see
            :meth:`operation_in_progress`): the tree is still dirty.
        """
        if not GitWorktreeOps.has_uncommitted_changes(repo):
            return False
        if GitWorktreeOps.operation_in_progress(repo):
            logger.warning("a git operation is under way in %s; not stashing its changes", repo)
            return None
        label = f"kiss: auto-stash before merge {uuid.uuid4().hex[:12]}"
        _merge_stash_labels[repo] = label
        result = call_without_injection(
            _git, "stash", "push", "--include-untracked", "-m", label, cwd=repo,
        )
        if result.returncode != 0:
            return None
        return True if GitWorktreeOps.stash_ref(repo) else None

    @staticmethod
    def stash_ref(repo: Path) -> str:
        """Return the SHA of the stash entry a :meth:`stash_if_dirty` of *repo* pushed.

        ``""`` when the stash holds no such entry; one that is gone
        from the stash is forgotten.  A caller that compares the value
        from before a :meth:`stash_if_dirty` with the current one knows
        whether that call created an entry even when it never returned
        (the runner's Stop can interrupt it after ``git stash push``
        completed).  The SHA ``refs/stash`` points at would not tell:
        the user's own ``git stash`` moves it too.

        Args:
            repo: Git repo root path.
        """
        label = _merge_stash_labels.get(repo)
        if label is None:
            return ""
        found = _stash_entry(repo, label)
        if found == ("", -1):
            _merge_stash_labels.pop(repo, None)
        return found[0] if found else ""

    @staticmethod
    def stash_pop(repo: Path, branch: str = "", baseline: str | None = None) -> bool:
        """Give back what the last :meth:`stash_if_dirty` of *repo* stashed.

        The entry is that call's own, not the top of the stash: the
        user's ``git stash`` takes none of the merge's locks and can
        push an entry of theirs during the merge.  After a merge of
        *branch*, the untracked files it superseded are not given back
        (see :meth:`_stash_without_superseded`).

        Tries ``git stash apply --index`` first so that files that were
        staged before the stash stay staged.  If ``--index`` fails
        (e.g. the merge changed a file that was in the index), falls
        back to a plain ``git stash apply`` which restores all changes
        as unstaged — but ONLY when the failed ``--index`` attempt left
        the working tree untouched.  A failed ``--index`` apply can
        partially apply the stash (e.g. tracked changes applied while
        an untracked-file restore failed, or a conflicted merge);
        blindly re-applying the same stash on top of that state risks
        a double-apply, so in that case the stash is left for the
        caller to surface to the user.  An applied entry is dropped
        and forgotten, also when a Stop cuts the drop: a caller whose
        pop a Stop cut calls again, and the entry is not given back twice.

        Args:
            repo: Git repo root path.
            branch: The task branch a successful merge just applied,
                ``""`` when none did.
            baseline: That branch's baseline commit SHA, or ``None``.

        Returns:
            True if the changes are back or that call stashed none,
            False on conflict or error, also when the entry is no
            longer in the stash or the files *branch* superseded
            could not be told: nothing of it is applied then.
        """
        label = _merge_stash_labels.get(repo)
        if label is None:
            return True
        found = _stash_entry(repo, label)
        if not found or not found[0]:
            return False
        entry = applied = found[0]
        if branch and baseline:
            copy = GitWorktreeOps._stash_without_superseded(repo, entry, branch, baseline)
            if copy is None:
                return False
            applied = copy
        before = GitWorktreeOps._status(repo)
        if _git("stash", "apply", "--index", applied, cwd=repo).returncode != 0:
            after = GitWorktreeOps._status(repo)
            if before.returncode != 0 or after.returncode != 0 or after.stdout != before.stdout:
                # The tree changed, or a status failed so nothing proves it
                # did not (two identical failure reports are not proof):
                # never risk a double-apply.
                return False
            if _git("stash", "apply", applied, cwd=repo).returncode != 0:
                return False
        try:
            GitWorktreeOps._drop_stash(repo, label, entry)
        except BaseException:  # a Stop, perhaps before the drop's thread started
            GitWorktreeOps._drop_stash(repo, label, entry)
            raise
        finally:
            _merge_stash_labels.pop(repo, None)
        return True

    @staticmethod
    def _stash_without_superseded(
        repo: Path, entry: str, branch: str, baseline: str,
    ) -> str | None:
        """Return *entry*, or a copy of it without the untracked files *branch* superseded.

        The baseline commit of a task holds a copy of every file that
        was untracked when the task began.  One the task then changed,
        renamed or deleted is the task's from its merge on: ``git stash
        apply`` refuses the stashed copy where the merge now tracks the
        file (and gives nothing of the entry back), and puts a deleted
        one back.  Such a copy is left out while it still is the
        baseline's, blob and mode; one the user changed since, and
        every other untracked file, stays in.  The copy is a stash
        commit no ref holds: the caller applies it and drops *entry*
        only once that worked.

        Args:
            repo: Git repo root path.
            entry: SHA of the merge's stash commit.
            branch: The task branch that was merged.
            baseline: Its baseline commit SHA.

        Returns:
            The SHA to apply: *entry* itself when it holds no such
            file; ``None`` when git failed on the way: which of its
            files the task superseded is then unknown, and the whole
            entry would put back one the task deleted.
        """
        untracked = f"{entry}^3"  # ``stash push --include-untracked`` always writes it
        names = ("diff", "--name-only", "-z", "--no-renames")
        stashed = GitWorktreeOps._tree_records(repo, untracked)
        in_baseline = GitWorktreeOps._tree_records(repo, baseline)
        added = _git(*names, "--diff-filter=A", f"{baseline}^", baseline, cwd=repo)
        changed = _git(*names, baseline, branch, cwd=repo)
        if (
            stashed is None or in_baseline is None
            or added.returncode != 0 or changed.returncode != 0
        ):
            return None
        # Stashed as the baseline has it, untracked when the task began (the
        # baseline added it) and changed by the task.
        superseded = (
            {record.partition("\t")[2] for record in stashed & in_baseline}
            & set(added.stdout.split("\0"))
            & set(changed.stdout.split("\0"))
        )
        if not superseded:
            return entry
        with tempfile.TemporaryDirectory() as scratch:
            env = {"GIT_INDEX_FILE": os.path.join(scratch, "index")}
            try:
                _git_step(repo, env, "read-tree", untracked)
                _git_step(
                    repo, env, "update-index", "--force-remove", "-z", "--stdin",
                    input="\0".join(superseded),
                )
                tree = _git_step(repo, env, "write-tree").strip()
                kept = _git_step(repo, env, "commit-tree", tree, "-m", "untracked files").strip()
                return _git_step(
                    repo, env, "commit-tree", f"{entry}^{{tree}}", "-p", f"{entry}^1",
                    "-p", f"{entry}^2", "-p", kept, "-m", "kiss: stash without superseded files",
                ).strip()
            except _GitStepError:
                return None

    @staticmethod
    def _tree_records(repo: Path, tree: str) -> set[str] | None:
        """Return the ``git ls-tree -r`` records of the files in *tree*.

        A record is ``<mode> <type> <sha><TAB><path>``: two trees hold
        the same file, blob and mode, when they share its record.

        Args:
            repo: Git repo root path.
            tree: A tree-ish.

        Returns:
            The records; ``None`` when git failed.
        """
        listed = _git("ls-tree", "-r", "-z", tree, cwd=repo)
        return set(filter(None, listed.stdout.split("\0"))) if listed.returncode == 0 else None

    @staticmethod
    def _drop_stash(repo: Path, label: str, entry: str) -> None:
        """Remove the merge's stash entry *entry*, already applied, from the stash.

        ``git stash drop`` takes a position, and the user's ``git
        stash`` moves every position between a look at the list and
        the drop.  Git names the commit it dropped: one that is not
        *entry* is stored back, on top under its message, and the drop
        is tried again.  An entry that keeps escaping stays listed.

        Until it is stored back, the user's entry is in no ref.  So the
        work runs on a thread of its own, into which no Stop is
        injected, and this thread waits for it in one C call, which an
        injected exception cannot leave early (as in :func:`_git`).

        Args:
            repo: Git repo root path.
            label: The message *entry* was pushed under.
            entry: SHA of the merge's stash commit.
        """
        done = threading.Lock()
        done.acquire()
        stop: BaseException | None = None
        try:
            _thread.start_new_thread(
                GitWorktreeOps._drop_stash_unstopped, (repo, label, entry, done),
            )
        except RuntimeError:  # no thread to be had: here, where a Stop can cut it
            GitWorktreeOps._drop_stash_unstopped(repo, label, entry, done)
        except BaseException as raised:  # a Stop as the call returned: the thread runs
            stop = raised
        done.acquire()
        if stop is not None:
            raise stop

    @staticmethod
    def _drop_stash_unstopped(repo: Path, label: str, entry: str, done: threading.Lock) -> None:
        """:meth:`_drop_stash`'s work; releases *done* when it ends."""
        try:
            for _ in range(_STASH_DROP_ATTEMPTS):
                found = _stash_entry(repo, label)
                if found is None:
                    continue
                if not found[0]:
                    return  # the user took it out
                dropped = _git("stash", "drop", f"stash@{{{found[1]}}}", cwd=repo)
                sha = re.search(r"\b[0-9a-f]{40,64}\b", dropped.stdout)
                if sha is None:
                    continue  # nothing was dropped: the position no longer exists
                if sha[0] == entry:
                    return
                logger.warning(
                    "git stash drop in %s removed %s, pushed since the stash was listed; "
                    "storing it back", repo, sha[0],
                )
                subject = _git("show", "-s", "--format=%s", sha[0], cwd=repo).stdout.strip()
                stored = _git("stash", "store", "-m", subject, sha[0], cwd=repo)
                if stored.returncode != 0:
                    logger.error(
                        "the stash entry %s of %s could not be stored back (%s); "
                        "recover it with 'git stash store %s'",
                        subject, repo, stored.stderr.strip(), sha[0],
                    )
                    return
            logger.warning(
                "the stash entry %s of %s is applied but is still in the stash; "
                "remove it with 'git stash drop'", entry, repo,
            )
        finally:
            done.release()

    @staticmethod
    def _merge_commit_message(
        repo: Path,
        branch: str,
        user_prompt: str | None = None,
        task_result: str | None = None,
    ) -> str:
        """Return the commit message to use for a squash-merge commit.

        When the agent has made at least one commit on *branch* (the
        common case — the agent auto-commits its changes before
        merging), this returns the full message (subject + body) of
        the branch's HEAD commit, so the merge into the original
        branch carries the meaningful per-task description rather
        than git's generic ``"Squashed commit of the following:"`` or
        a synthetic ``"kiss: merged from <branch>"`` placeholder.

        Falls back to ``"kiss: merged from <branch>"`` only when the
        branch's HEAD message cannot be read (corrupt branch, git
        error).  Never returns an empty string, because ``git commit``
        rejects empty messages.

        When *user_prompt* / *task_result* are provided, they are
        appended to the message under ``User prompt:`` / ``Result:``
        headings — UNLESS the message already ends with those exact
        canonical blocks carrying the CURRENT values (see
        :func:`_ensure_task_metadata`).  This guarantees the final
        commit on the user's original branch always records the task
        description and its outcome even when the branch HEAD commit
        was hand-written by the agent itself (production incident:
        commit ``dd563a7c`` — the agent committed its own work with
        its own message, the post-task auto-commit was a no-op, and
        the squash-merge reused that message verbatim, losing both
        blocks).  Dedup is by exact current-value suffix so the
        framework auto-commit path (which already appends both
        blocks) is never double-stamped, while incidental heading
        text or stale blocks from a previous task can never suppress
        the current values.

        Args:
            repo: Git repo root path (the working directory that will
                run ``git log``).
            branch: The worktree branch whose HEAD message to read.
            user_prompt: The user's task prompt to append, or ``None``
                when unavailable.
            task_result: The task's result summary to append, or
                ``None`` when unavailable.

        Returns:
            A non-empty commit message string.
        """
        result = _git("log", "-1", "--format=%B", branch, "--", cwd=repo)
        msg = result.stdout.rstrip()
        if result.returncode != 0 or not msg:
            msg = f"kiss: merged from {branch}"
        return _ensure_task_metadata(msg, user_prompt, task_result)

    @staticmethod
    def _commit_staged_merge(
        repo: Path,
        branch: str,
        tree: str | None,
        user_prompt: str | None = None,
        task_result: str | None = None,
        expected_head: str | None = None,
        *,
        on_branch: str | None,
    ) -> MergeResult:
        """Commit the staged result of a squash merge, if any.

        Shared tail of :meth:`squash_merge_branch` and
        :meth:`squash_merge_from_baseline`: when the merge staged any
        changes, commit them (:meth:`_commit_merge`); on commit failure
        (e.g. a rejecting pre-commit hook) the merge is taken back by
        git's own check of each file (:meth:`_undo_merge`), not by a
        hard reset: an editor may have saved any tracked file meanwhile.
        *tree* tells whether there is anything to commit, not the
        index: what the user staged meanwhile is no change of the
        merge's.

        Args:
            repo: Git repo root path.
            branch: The worktree branch the changes came from.
            tree: The tree the merge staged, or ``None`` when it staged
                nothing (see :meth:`_apply_branch`).
            user_prompt: The user's task prompt, appended to the merge
                commit message when not already present (see
                :meth:`_merge_commit_message`), or ``None``.
            task_result: The task's result summary, appended likewise,
                or ``None``.

        Returns:
            :attr:`MergeResult.SUCCESS`; :attr:`MergeResult.MERGE_FAILED`
            when the commit failed and the merge was taken back;
            :attr:`MergeResult.CONFLICT` when it could not be: what is
            left of it stays in the tree for the user to settle, and no
            merge agent is run on it (see
            :func:`~kiss.agents.sorcar.merge_conflict_resolver.resolve_merge_conflict`).
        """
        if tree is None or GitWorktreeOps._commit_merge(
            repo, branch, tree, user_prompt=user_prompt, task_result=task_result,
            expected_head=expected_head, on_branch=on_branch,
        ):
            return MergeResult.SUCCESS
        # Back to the commit the merge was computed onto: ``HEAD`` may name
        # a commit of the user's by now (:meth:`_merge_commit_in_place`).
        if GitWorktreeOps._undo_merge(repo, branch, expected_head or "HEAD", tree):
            return MergeResult.MERGE_FAILED
        return MergeResult.CONFLICT

    @staticmethod
    def _commit_merge(
        repo: Path,
        branch: str,
        tree: str,
        user_prompt: str | None = None,
        task_result: str | None = None,
        expected_head: str | None = None,
        *,
        on_branch: str | None,
    ) -> bool:
        """Commit *tree*, the tree a merge staged, which the caller has verified changes something.

        The commit of :meth:`_commit_staged_merge`, also used directly
        by :meth:`finish_conflicted_merge`, which has already checked
        the index.

        *tree* is committed from an index of its own
        (:func:`_own_index`; ``git commit`` and its hooks work on it),
        not from the index of *repo*: a ``git add`` of the user's takes
        none of the merge's locks, and one that landed before the
        commit went into it, under the task's message.  What the user
        staged stays staged.  The index of *repo* then follows whatever
        a hook added to the commit, where it still holds the entry of
        *tree* (``read-tree -i -m``).

        *tree* was computed onto *expected_head*, on *on_branch*
        (``None``: a detached ``HEAD``): nothing is committed once
        ``HEAD`` names another commit or branch, and a commit that
        still landed elsewhere is taken off again
        (:meth:`_merge_commit_in_place`).

        Returns:
            Whether the merge was committed; not when git cannot read
            *tree* (``""``: it could not write the index as one).
        """
        msg = GitWorktreeOps._merge_commit_message(
            repo, branch, user_prompt=user_prompt, task_result=task_result,
        )
        committed = False
        with contextlib.suppress(_GitStepError), _own_index(repo, tree) as env:
            if expected_head is not None and (
                GitWorktreeOps.head_sha(repo) != expected_head
                or GitWorktreeOps.current_branch(repo) != on_branch
            ):
                return False
            committed = GitWorktreeOps._git_commit(repo, msg, env=env)
            if committed and expected_head is not None:
                committed = GitWorktreeOps._merge_commit_in_place(
                    repo, env, expected_head, on_branch, msg,
                )
        if committed:
            _merge_index_stages.pop(repo, None)
            _git("read-tree", "-i", "-m", tree, "HEAD", cwd=repo)
        return committed

    @staticmethod
    def _merge_commit_in_place(
        repo: Path, env: dict[str, str], parent: str, on_branch: str | None, message: str,
    ) -> bool:
        """Whether the commit git just made from the index of *env* follows *parent* on *on_branch*.

        ``git commit`` commits onto whatever ``HEAD`` names as it
        starts, and a ``git commit`` or ``git switch`` of the user's
        takes none of the merge's locks: one that landed after the
        caller's look at ``HEAD`` gives the merge's commit another
        parent (its tree, computed onto *parent*, then undoes that
        commit) or another branch.  Where the merge's commit is in
        place is asked of *on_branch* itself, not of ``HEAD``: a hook
        of the commit may have left it since, or made commits of its
        own on top of it, however many.  A commit that is not in place
        is taken off again, by its old value, only where it is the tip
        of the ref it sits on, holds the merge's tree under *message*
        (nothing but what the merge asked git to commit) and the log of
        that ref says that git just made it there: a commit a hook made
        on top of the merge's, or one with the same tree that a branch
        held before, is not the merge's, and without that proof every
        ref stays as it is.

        Returns:
            Whether the merge is committed where it was computed.

        Raises:
            _GitStepError: git cannot write the index of *env* as a tree.
        """
        made = _git_step(repo, env, "write-tree").strip()
        target = f"refs/heads/{on_branch}" if on_branch else "HEAD"
        placed = _git(
            "log", "--first-parent", "--format=%T %P", f"{parent}..{target}", "--", cwd=repo,
        )
        if f"{made} {parent}" in placed.stdout.splitlines():
            return True  # the tip, or the commit later ones were made on top of
        asked = _git("stripspace", cwd=repo, input=message).stdout.strip()
        for ref in dict.fromkeys((target, "HEAD")):
            tip = _git(
                "rev-parse", ref, f"{ref}^", f"{ref}^{{tree}}", f"{ref}@{{1}}", cwd=repo,
            ).stdout.split()
            if len(tip) == 4 and tip[2] == made and tip[3] == tip[1] and asked == _git(
                "log", "-1", "--format=%B", tip[0], "--", cwd=repo,
            ).stdout.strip():
                logger.warning(
                    "the merge was committed onto %s of %s, not onto %s of '%s'; "
                    "taking the commit %s off again", tip[1], repo, parent, on_branch, tip[0],
                )
                _git("update-ref", ref, tip[1], tip[0], cwd=repo)
                return False
        logger.warning(
            "the merge is not committed onto %s of '%s' in %s, and no ref says where "
            "it is; every ref is left as it is", parent, on_branch, repo,
        )
        return False

    @staticmethod
    def squash_merge_branch(
        repo: Path,
        branch: str,
        user_prompt: str | None = None,
        task_result: str | None = None,
        *,
        onto: str | None = None,
    ) -> MergeResult:
        """Squash-merge a branch and commit the result.

        Uses ``git merge --squash`` to apply all changes from *branch*,
        then commits the staged result using the HEAD commit message
        of *branch* (see :meth:`_merge_commit_message`) with the task
        prompt and result appended when provided and not already
        present in that message.

        On conflict, and when interrupted between the apply and its
        commit, what the merge applied is taken back (see
        :meth:`_undo_merge`).

        Args:
            repo: Git repo root path.
            branch: Branch to squash-merge.
            user_prompt: The user's task prompt for the merge commit
                message, or ``None``.
            task_result: The task's result summary for the merge
                commit message, or ``None``.
            onto: See :meth:`squash_merge`.

        Returns:
            :attr:`MergeResult.SUCCESS`, :attr:`MergeResult.CONFLICT`,
            :attr:`MergeResult.MERGE_FAILED` when the commit failed, or
            :attr:`MergeResult.CHECKOUT_FAILED` off *onto*.
        """
        return GitWorktreeOps._apply_and_commit(
            repo, branch, None, user_prompt, task_result, onto,
        )

    @staticmethod
    def _apply_and_commit(
        repo: Path,
        branch: str,
        baseline: str | None,
        user_prompt: str | None,
        task_result: str | None,
        onto: str | None,
    ) -> MergeResult:
        """Apply *branch* onto HEAD (see :meth:`_apply_branch`) and commit what that staged.

        *onto* is the branch the merge is for (``None``: whatever
        ``HEAD`` is on): a checkout that is on another one, whatever
        the ``git switch`` before said (a hook of it, or the user, may
        have switched again), is not merged into.

        Returns:
            :attr:`MergeResult.SUCCESS`, :attr:`MergeResult.MERGE_FAILED`
            when the commit failed, :attr:`MergeResult.CHECKOUT_FAILED`
            when the checkout is not on *onto*, or
            :attr:`MergeResult.CONFLICT`
            with what the merge applied taken back (see
            :meth:`_undo_merge`; :meth:`_commit_merge` for a commit
            that failed and could not be reset); a merge the main
            tree's ignored files, an index without a tree (unmerged
            entries of the user's own) or a git operation of theirs
            refuse is not attempted.
        """
        if GitWorktreeOps._refused_for_ignored_files(repo, branch, baseline):
            return MergeResult.CONFLICT
        index_before = GitWorktreeOps._index_tree(repo)
        if index_before is None:
            logger.warning("the index of %s holds no tree; not merging %s", repo, branch)
            return MergeResult.CONFLICT
        expected_head = GitWorktreeOps.head_sha(repo)
        on_branch = GitWorktreeOps.current_branch(repo)
        if onto is not None and on_branch != onto:
            logger.warning(
                "%s is on %s, not on '%s'; not merging %s",
                repo, f"'{on_branch}'" if on_branch else "no branch", onto, branch,
            )
            return MergeResult.CHECKOUT_FAILED
        try:
            conflicted, tree = GitWorktreeOps._apply_branch(repo, branch, baseline, expected_head)
            if tree is None and (
                GitWorktreeOps.current_branch(repo) != on_branch
                or (conflicted == [] and GitWorktreeOps.head_sha(repo) != expected_head)
            ):
                # Nothing was applied.  A checkout that left *on_branch* (a
                # ``git switch`` of the user's) takes no merge, and "nothing
                # to merge" was found for *expected_head* alone.  A merge git
                # refused on the same branch (a commit of the user's landed)
                # stays a conflict: its retry merges onto the new commit.
                logger.warning(
                    "%s left %s of '%s' as %s was merged; nothing is merged",
                    repo, expected_head, on_branch, branch,
                )
                return MergeResult.CHECKOUT_FAILED
            if conflicted == []:
                return GitWorktreeOps._commit_staged_merge(
                    repo, branch, tree, user_prompt=user_prompt, task_result=task_result,
                    expected_head=expected_head, on_branch=on_branch,
                )
            if conflicted:  # operational refusals are handled at their publication boundary
                GitWorktreeOps._undo_merge(repo, branch, written=tree)
            return MergeResult.CONFLICT
        except BaseException:
            GitWorktreeOps._undo_if_applied(repo, branch, index_before)
            raise

    @staticmethod
    def _undo_if_applied(repo: Path, branch: str, index_before: str) -> None:
        """Take back what an interrupted merge of *branch* applied, if anything.

        A Stop landing after the merge applied but before its commit
        (``_git`` has stopped the git child by now) would leave the
        agent's changes staged on the user's branch.  What git did is
        unknown here: an index that still holds *index_before*, the
        tree from before the merge, says it applied nothing.
        """
        if GitWorktreeOps._index_tree(repo) != index_before:
            GitWorktreeOps._undo_merge(repo, branch)

    @staticmethod
    def _index_tree(repo: Path) -> str | None:
        """Return the SHA of the tree the index of *repo* holds.

        ``None`` when it holds none (unmerged entries: a merge stopped
        on conflicts there) or git failed.
        """
        result = _git("write-tree", cwd=repo)
        return result.stdout.strip() if result.returncode == 0 else None

    @staticmethod
    def _undo_merge(
        repo: Path, branch: str, head: str = "HEAD", written: str | None = None,
    ) -> bool:
        """Take back a ``merge --squash`` / ``cherry-pick --no-commit`` that ended in no commit.

        The files the merge wrote go back to *head* by git's own
        check of each (:meth:`_move_written_files`), from the tree the
        merge wrote: *written*, or for a merge that was interrupted
        ``AUTO_MERGE``, conflict markers included, or the
        tree of *branch* where git recorded none. Only the task's index
        entries follow: unrelated user staging stays staged. A file that no
        longer is what the merge wrote
        (an editor that saves a file takes none of the merge's locks)
        is never reset: the checkout then stays as it is, conflicts
        included, for the user to settle, and an index that holds them
        refuses the next merge.  So it does when the index cannot be
        reset (a git command of the user's holds it): the files are
        put back.  There is no ``cherry-pick --abort``: ``--no-commit``
        starts no sequence.

        Args:
            repo: Git repo root path, with the merge applied.
            branch: The branch that was merged.
            head: The commit the merge was applied onto.
            written: The tree :meth:`_apply_branch` said it wrote; any
                git command of the user's since may have dropped
                ``AUTO_MERGE``.

        Returns:
            Whether the merge was taken back; when not, a warning says
            what the checkout holds.
        """
        if GitWorktreeOps._take_back(
            repo, written or GitWorktreeOps._written_tree(repo, branch), head,
        ):
            return True
        logger.warning(
            "the merge applied to %s is not taken back, or not wholly:\n%s",
            repo, GitWorktreeOps.status_porcelain(repo),
        )
        return False

    @staticmethod
    def _written_tree(repo: Path, branch: str) -> str:
        """Return the tree the merge of *branch* that git just applied wrote.

        The id of the tree ``AUTO_MERGE`` names (a later git command
        drops the name), or *branch* where git recorded none.
        """
        auto_merge = _git("rev-parse", "-q", "--verify", "AUTO_MERGE^{tree}", cwd=repo)
        return auto_merge.stdout.strip() if auto_merge.returncode == 0 else branch

    @staticmethod
    def _take_back(repo: Path, written: str, head: str) -> bool:
        """Move the working files from tree *written* to commit *head*, then the index.

        The files go by git's own check of each
        (:meth:`_move_written_files`); they are put back when the
        index then cannot be reset.

        Returns:
            Whether files and index hold *head*.
        """
        return GitWorktreeOps._move_written_files(
            repo, written, head,
        ) and GitWorktreeOps._index_taken_back(repo, written, head)

    @staticmethod
    def _index_taken_back(repo: Path, written: str, head: str) -> bool:
        """The index half of :meth:`_take_back`, run once the files hold *head* again."""
        if GitWorktreeOps._publish_index(
            repo, written, head, source_stages=_merge_index_stages.get(repo, ""),
        ):
            _merge_index_stages.pop(repo, None)
            _git("update-ref", "-d", "AUTO_MERGE", cwd=repo)
            return True
        GitWorktreeOps._move_written_files(repo, head, written)
        return False

    @staticmethod
    def _tree_with_files(repo: Path, tree: str, paths: list[str]) -> str | None:
        """Return *tree* with each of *paths* as the working tree holds it now.

        The file's content, or no entry where no file is.  Built in an
        index of its own.

        Returns:
            The id of that tree, or ``None`` when git failed (logged):
            it cannot take what one of the paths holds.
        """
        with tempfile.TemporaryDirectory() as scratch:
            env = {"GIT_INDEX_FILE": os.path.join(scratch, "index")}
            try:
                _git_step(repo, env, "read-tree", tree)
                _git_step(
                    repo, env, "update-index", "--add", "--remove", "-z", "--stdin",
                    input="".join(f"{path}\0" for path in paths),
                )
                return _git_step(repo, env, "write-tree").strip()
            except _GitStepError:
                return None

    @staticmethod
    def _move_written_files(
        repo: Path, written: str, target: str, *, rollback: bool = True,
    ) -> bool:
        """Turn the working files of tree *written* into those of tree *target*, unless one changed.

        A private index guards modifications/removals with ``read-tree -m -u``.
        New paths are created separately with non-forcing ``checkout-index``: an
        occupied path (including a directory populated during checkout) refuses
        creation, whether ignored or not. Unchanged paths and the live index
        are untouched. Each path is created by a git of its own, whose exit
        status alone says that it made the file, and which notes the file it
        made in the private index (``-u``): on partial creation only those
        copies are taken back, where the file is still the one git made (a
        file put in its place since, with the same bytes even, is another),
        using this same non-clobbering move in reverse. The inode of each
        file is noted here too, as its git returns: git's stat data holds
        none on Windows or under ``core.checkStat=minimal``, where a file of
        the same size put in place within the same second is git's own to it
        (one put in place before that git returned still is, there).

        Like git itself, modifying/deleting an existing tracked file still has
        a check-to-write window against an editor saving that same file. A failed
        filter or interrupted filesystem operation can leave applied files; the
        caller retains the task branch and reports a refusal, never success.

        Args:
            repo: Git repo root path.
            written: The tree-ish the working files were written from.
            target: The tree-ish they are to hold.

        Returns:
            Whether the files were moved; when not, what refused is logged.
        """
        try:
            with _own_index(repo, written) as env:
                _git_step(repo, env, "update-index", "-q", "--refresh")
                created = GitWorktreeOps._created_paths(repo, env, written, target)
                intermediate = (
                    GitWorktreeOps._tree_without(repo, target, created) if created else target
                )
                _git_step(repo, env, "read-tree", "-m", "-u", written, intermediate)
                if not created:
                    return True
                made: dict[str, tuple[int, int] | None] = {}
                try:
                    _git_step(repo, env, "read-tree", "-m", intermediate, target)
                    for path in created:
                        _git_step(repo, env, "checkout-index", "-u", "--", path)
                        made[path] = _file_id(repo / path)
                except BaseException:
                    # The changed files are written by now, and the caller takes nothing
                    # back before this returns (:meth:`_apply_branch`): they go back here.
                    # Take back only the copies git is known to have made, never the
                    # path that refused (occupied) or was under way as a Stop landed:
                    # the file there may hold the very bytes of the merge's and be
                    # somebody else's. A changed or replaced copy stays too: the index
                    # is not refreshed, so that it still describes the files git made,
                    # and a file with another inode than the one noted, or one whose
                    # inode could not be read, is not known to be git's.
                    if rollback:
                        different = _git_step(
                            repo, env, "diff-files", "--name-only", "-z",
                        ).split("\0")
                        kept = [
                            p for p in created
                            if made.get(p) is None
                            or p in different
                            or _file_id(repo / p) != made[p]
                        ]
                        partial = GitWorktreeOps._tree_without(repo, target, kept)
                        GitWorktreeOps._move_written_files(repo, partial, written, rollback=False)
                    raise
        except _GitStepError:
            return False
        return True

    @staticmethod
    def _created_paths(
        repo: Path, env: dict[str, str], source: str, target: str,
    ) -> list[str]:
        """Return the non-submodule paths a move from *source* to *target* creates.

        Submodules follow git's own rule: their checkout may already be there.

        Raises:
            _GitStepError: git failed; its error is logged.
        """
        fields = _git_step(
            repo, env, "diff", "--raw", "-z", "--no-renames", "--diff-filter=A",
            source, target, "--",
        ).split("\0")
        return [
            path for change, path in zip(fields[::2], fields[1::2])
            if change.split()[1] != "160000"
        ]

    @staticmethod
    def _tree_without(repo: Path, tree: str, paths: list[str]) -> str:
        """Return *tree* without the entries of *paths*, built in an index of its own.

        Raises:
            _GitStepError: git failed; its error is logged.
        """
        with tempfile.TemporaryDirectory() as scratch:
            env = {"GIT_INDEX_FILE": os.path.join(scratch, "index")}
            _git_step(repo, env, "read-tree", tree)
            _git_step(
                repo, env, "update-index", "--force-remove", "-z", "--stdin",
                input="".join(f"{path}\0" for path in paths),
            )
            return _git_step(repo, env, "write-tree").strip()

    @staticmethod
    def _diff_name_only(repo: Path, *flags: str) -> list[str]:
        """Return ``git diff --name-only`` paths (empty on failure).

        Uses ``-z`` NUL-separated output and splits on NUL only, so
        paths are returned byte-exact: no C-quoting to undo (git never
        quotes ``-z`` output), no ``strip()``/``splitlines()`` that
        would mangle filenames with leading/trailing spaces or raw
        unicode line-separator sequences.  Callers compare these names
        against real on-disk paths.
        """
        result = _git("diff", "--name-only", "-z", *flags, cwd=repo)
        if result.returncode != 0:
            return []
        return [f for f in result.stdout.split("\0") if f]

    @staticmethod
    def _remove_branch_config_section(repo: Path, branch: str) -> None:
        """Remove the ``branch.<name>.*`` git config section (best-effort)."""
        _git("config", "--remove-section", f"branch.{branch}", cwd=repo)

    @staticmethod
    def delete_branch(repo: Path, branch: str, *, tip: str = "") -> bool:
        """Delete a branch, its git config section and its preserve marker (best-effort).

        Uses ``-D`` (force): every caller deletes an agent-owned branch
        whose commits were merged, discarded or reclaimed, so a
        preceding safe ``-d`` could only ever add a git process.  Also
        removes the ``branch.<name>.*`` config section and the
        preserve-for-review marker file.

        Args:
            repo: Git repo root path.
            branch: Branch name to delete.
            tip: The commit the branch was verified at: it is deleted
                only while it is still there (``git update-ref -d``
                with its old value) and no worktree has it checked out,
                so a commit or a checkout another git user made since
                is not deleted with it.

        Returns:
            True if the branch was deleted (or, without *tip*, never
            existed), False if git refused — typically because the
            branch is the current HEAD of a worktree and cannot be
            deleted without first switching away, or it left *tip*.
        """
        if tip:
            ref = f"refs/heads/{branch}"
            if GitWorktreeOps._maybe_checked_out(repo, ref):
                logger.warning("Branch '%s' is kept: it is checked out or git cannot tell", branch)
                return False
            result = _git("update-ref", "-d", ref, tip, cwd=repo)
            if result.returncode == 0 and GitWorktreeOps._maybe_checked_out(repo, ref):
                # A checkout of the branch landed as it was deleted: it
                # gets its commit back (only if nobody made the branch anew).
                _git("update-ref", ref, tip, "", cwd=repo)
                logger.warning("Branch '%s' is kept: it was checked out as it was deleted", branch)
                return False
        else:
            result = _git("branch", "-D", branch, cwd=repo)
        if result.returncode != 0 and (tip or GitWorktreeOps.branch_exists(repo, branch)):
            logger.warning(
                "Failed to delete branch '%s': %s",
                branch,
                result.stderr.strip(),
            )
            return False
        GitWorktreeOps._remove_branch_config_section(repo, branch)
        with contextlib.suppress(OSError):
            GitWorktreeOps.remove_preserve_marker(repo, branch)
        _volatile_preserve_claims.discard((str(repo.resolve()), branch))
        return True

    @staticmethod
    def _maybe_checked_out(repo: Path, ref: str) -> bool:
        """Whether a worktree of *repo* has *ref* checked out, or git cannot tell.

        A worktree whose branch was deleted under it still names it.
        """
        listed = _git("worktree", "list", "--porcelain", cwd=repo)
        return listed.returncode != 0 or f"branch {ref}" in listed.stdout.splitlines()

    @staticmethod
    def branch_exists(repo: Path, branch: str) -> bool:
        """Check if a branch exists.

        Args:
            repo: Git repo root path.
            branch: Branch name to check.

        Returns:
            True if the branch exists.
        """
        result = _git("rev-parse", "--verify", f"refs/heads/{branch}", cwd=repo)
        return result.returncode == 0

    @staticmethod
    def new_task_branch(repo: Path) -> str:
        """Mint a unique ``kiss/wt-*`` branch name for *repo*.

        ``kiss/wt-<epoch>-<uuid8>``, with a numeric suffix appended in
        the (practically impossible) case of a collision.

        Args:
            repo: Git repo root path.

        Returns:
            A branch name that does not currently exist in *repo*.
        """
        branch = f"{_WORKTREE_BRANCH_PREFIX}{int(time.time())}-{uuid.uuid4().hex[:8]}"
        base_branch = branch
        suffix = 1
        while GitWorktreeOps.branch_exists(repo, branch):  # pragma: no branch
            branch = f"{base_branch}-{suffix}"
            suffix += 1
        return branch

    @staticmethod
    def is_ignored(repo: Path, path: Path) -> bool:
        """Whether *path* (existing or not) is git-ignored in *repo*.

        Args:
            repo: Git repo root path.
            path: Absolute path inside *repo*.

        Returns:
            True when a ``.gitignore`` / exclude rule matches *path*.
        """
        return _git("check-ignore", "-q", "--", str(path), cwd=repo).returncode == 0

    @staticmethod
    def _append_info_line(
        repo: Path, filename: str, entry: str, stale: str = "",
    ) -> None:
        """Append *entry* to ``<git_common_dir>/info/<filename>`` once.

        The ``info/`` directory holds repo-local, untracked plumbing
        (``exclude``, ``attributes``) so the agent never modifies any
        tracked file in the user's repo.  Idempotent: the line is only
        appended when not already present.

        The read-then-append is performed while holding an exclusive
        ``flock`` on the file itself, so the idempotence also holds
        across PROCESSES (daemon + CLI, or two checkouts sharing a
        ``--git-common-dir``).  ``repo_lock`` alone would let both
        processes read a file without the entry and both append it,
        duplicating the line on every racing pair of runs.

        The file is opened in ``info/``, and that in the git dir, through
        no link (:func:`_folder`): a link put at the file's name or on
        the way to it gets no line written where it leads.  An ``info``
        that is the owner's own link (:func:`_own_link`) is the folder
        it names, where git itself reads the file.

        Args:
            repo: Git repo root path.
            filename: File under ``info/`` (e.g. ``"exclude"``).
            entry: The exact line to ensure is present.
            stale: An exact line an older release wrote in *entry*'s
                place; it is removed in the same locked rewrite.

        Raises:
            OSError: The file cannot be opened or written; a link is at
                its name; or a link other than the owner's own (above)
                is on the way to it.
        """
        locked_call(
            repo_lock(repo), GitWorktreeOps._append_info_line_locked,
            repo, filename, entry, stale,
        )

    @staticmethod
    def _append_info_line_locked(
        repo: Path, filename: str, entry: str, stale: str,
    ) -> None:
        """:meth:`_append_info_line`'s body, run under ``repo_lock``."""
        git_common = _git_common_dir(repo)
        if git_common is None:  # pragma: no cover — not a git repo
            raise OSError(f"{repo} is not a git repository")
        appending = os.O_RDWR | os.O_CREAT | os.O_APPEND
        named = _own_link(git_common / "info")
        with (
            _folder(named.parent, named.name, make=True) as (folder, inside),
            _held(_open_file, folder, inside + filename, appending) as info,
            open(info, "a+", encoding="utf-8", errors="surrogateescape", closefd=False) as f,
            _file_lock(f),
        ):
            f.seek(0)
            content = f.read()
            # Git splits these files on "\n" only; ``splitlines`` would
            # also split a comment at U+2028 and turn its tail into a rule.
            lines = content.split("\n")
            if stale and stale in lines:
                # Replace in place, so a later user override keeps its
                # precedence, and in one write, so git never reads a file
                # holding neither rule.
                at = lines.index(stale)
                lines[at : at + 1] = [] if entry in lines else [entry]
                f.truncate(0)
                f.write("\n".join(lines))
                f.flush()
                return
            if entry in lines:
                return
            _race_delay()
            prefix = "" if not content or content.endswith("\n") else "\n"
            f.write(f"{prefix}{entry}\n")
            # Flush while the flock is still held: the context
            # managers unwind in reverse order, releasing the lock
            # BEFORE ``open()``'s exit flushes the buffered write.
            # Without this a second process could grab the flock,
            # read the still-unflushed file, miss the entry, and
            # append a duplicate.
            f.flush()

    @staticmethod
    def ensure_excluded(repo: Path) -> None:
        """Add ``.kiss-worktrees/`` to local git exclude (not .gitignore).

        Uses ``<git_common_dir>/info/exclude`` so the agent never modifies
        any tracked file in the user's repo.

        Args:
            repo: Git repo root path.
        """
        GitWorktreeOps._append_info_line(repo, "exclude", ".kiss-worktrees/")

    @staticmethod
    def enable_untracked_cache(repo: Path) -> None:
        """Turn on git's untracked cache for *repo* unless already configured.

        Worktree setup, spare validation and dirty-state copying each
        run ``git status`` or ``ls-files --others`` over the whole
        tree, and on a repository with 100k+ tracked files every such
        walk costs about half a second when the directory cache is
        cold.  ``core.untrackedCache=true`` makes git record directory
        mtimes in the index so a later walk re-reads only directories
        that changed.  The setting lives in the repository's local
        config, which its worktrees share, and is written once; a
        value the user already set (``true`` or ``false``) is kept.
        ``core.fsmonitor`` is deliberately not touched: the builtin
        fsmonitor daemon is unsupported on Linux, where enabling it
        makes every ``git status`` fail.

        Args:
            repo: Git repo root path.
        """
        if _git("config", "--get", "core.untrackedCache", cwd=repo).returncode == 0:
            return
        result = _git("config", "core.untrackedCache", "true", cwd=repo)
        if result.returncode != 0:
            logger.warning(
                "Could not enable core.untrackedCache in %s: %s",
                repo, result.stderr.strip(),
            )

    @staticmethod
    def prepare_repo(repo: Path) -> None:
        """One-time repository setup before worktree work: exclude + untracked cache.

        Args:
            repo: Git repo root path.
        """
        GitWorktreeOps.ensure_excluded(repo)
        GitWorktreeOps.enable_untracked_cache(repo)

    @staticmethod
    def link_node_modules(repo: Path, wt_dir: Path) -> list[Path]:
        """Symlink the main checkout's ``node_modules`` directories into *wt_dir*.

        A fresh worktree checks out tracked files only, so every
        git-ignored ``node_modules`` of the main checkout is missing and
        JS tests and the webapp lint fail until the agent runs ``npm
        install`` (minutes, hundreds of MB) or links the directory by
        hand — a 24-hour audit of ``history.db`` found seven worktree
        tasks reinstalling and several rerunning a 340-file suite after
        "missing node_modules" failures.

        Each ignored directory named ``node_modules`` reported by ``git
        ls-files --ignored --directory`` in *repo* is linked at the same
        relative path of *wt_dir* when that path is still free and its
        parent is a folder of the worktree, reached through no link:
        the link is made in that folder, opened so (:func:`_folder`),
        never where a link put on the way leads.  ``.gitignore`` patterns ending in ``/``
        (``node_modules/``) match directories only, not symlinks, so the
        bare pattern ``node_modules`` is added to ``info/exclude`` (shared
        by every worktree of the repository) to keep the link out of
        ``git add -A`` and the squash merge.  Compiled output (``out/``)
        is deliberately not linked: it must be rebuilt from the
        worktree's own sources.

        Args:
            repo: Git repo root path (the main checkout).
            wt_dir: The new worktree's root.

        Returns:
            The repo-relative paths that were linked (empty when the
            main checkout has no ignored ``node_modules``).

        Raises:
            OSError: If ``info/exclude`` cannot be written (no link is
                created then) or a symlink cannot be made (a link put
                on the way to it since the look included).
        """
        result = _git(
            "ls-files", "-z", "--others", "--ignored", "--exclude-standard",
            "--directory", cwd=repo,
        )
        if result.returncode != 0:
            return []
        wanted: list[Path] = []
        for entry in result.stdout.split("\0"):
            rel = Path(entry.rstrip("/"))
            if rel.name != "node_modules":
                continue
            src = repo / rel
            dst = wt_dir / rel
            if not src.is_dir() or dst.is_symlink() or dst.exists() or not dst.parent.is_dir():
                continue
            if not _under_symlink(wt_dir, entry):
                wanted.append(rel)
        if not wanted:
            return []
        # The exclusion goes in first: a link created before it would be a
        # plain untracked symlink that ``git add -A`` stages, so when the
        # exclude file cannot be written (OSError propagates) no link is made.
        GitWorktreeOps._append_info_line(repo, "exclude", "node_modules")
        root = _below_real(repo, wt_dir)
        for rel in wanted:
            with _folder(root, *rel.parent.parts) as (folder, at):
                os.symlink((repo / rel).resolve(), at + rel.name, dir_fd=folder)
        return wanted

    @staticmethod
    def block_own_environment(repo: Path, wt_dir: Path) -> bool:
        """Put ``.venv`` files in *wt_dir*, so no second Python environment grows there.

        A worktree shares the main checkout's environment
        (``<repo>/.venv``).  A ``uv run`` or ``uv sync`` the Bash tool
        does not see as one (``bash -c "uv run …"``, a script, a
        Makefile) used to build the worktree an environment of its own,
        on whatever Python uv found newest: on 2026-11-11 a full test
        run and 43 helpers ran on Python 3.14.7 while the fixers ran on
        the project's 3.13.5.  uv refuses a project environment path
        that is a file ("cannot be used because expected directory but
        found a file"; uv 0.13 reads such a file as a redirect, the
        path of the environment to use, finds none at the path this
        text makes and quotes the text: "cannot be used because no
        `pyvenv.cfg` file was found") in every form and never replaces
        it, so one Python per worktree holds without reading any
        command; a call that names the main environment
        (``UV_PROJECT_ENVIRONMENT``, as the ``check`` script does) is
        unaffected.  A link to the main
        environment would not do: every such ``uv run`` syncs first and
        re-points the environment's editable install at the worktree.

        The file says where the environment is.  It goes into the
        worktree's root and into every directory that holds a tracked
        ``pyproject.toml``: uv run from or at such a directory (``cd
        sub``, ``--directory sub``, ``--project sub``) would build
        ``sub/.venv``.  Like the ``node_modules`` links the files are
        kept out of ``git add -A`` through ``info/exclude``, written
        first, and only a file git then ignores is written: a
        ``.gitignore`` that un-ignores the name (``!.venv``) wins over
        ``info/exclude``, and the file, committed with the task's work
        and merged, would replace the main checkout's environment.
        There the blocker is a directory instead: its own ``.gitignore``
        of ``*`` keeps git from staging anything in it whatever the
        repository's rules say, uv refuses a directory that is no
        environment as it refuses a file ("not a valid Python
        environment"), and the text is its ``bin``, a file, so that
        ``python -m venv`` builds nothing there either.

        Each blocker is made new in its folder, opened through no link
        (:func:`_folder`): a link put at the name or on the way to it
        since the look is not written through, and a name taken since
        gets no blocker, as one taken before.

        Args:
            repo: Git repo root path (the main checkout).
            wt_dir: The new worktree's root.

        Returns:
            Whether a blocker was written.  None is when the main checkout
            has no ``.venv``: there is no environment to share, so a
            uv run in the worktree, typed (which
            :func:`~kiss.agents.sorcar.useful_tools.uv_in_worktree`
            then leaves as written) or not, builds the worktree's own,
            its one Python.  A directory that already has something at
            that path gets none.

        Raises:
            OSError: If ``info/exclude`` or a file cannot be written, or
                a link is on the way to it.
        """
        environment = repo / ".venv"
        if not environment.is_dir():
            return False
        tracked = _git("ls-files", "-z", "--", ":(glob)**/pyproject.toml", cwd=wt_dir)
        projects = {Path(), *(Path(entry).parent for entry in tracked.stdout.split("\0") if entry)}
        free = [
            (project / ".venv").as_posix() for project in sorted(projects)
            if not os.path.lexists(wt_dir / project / ".venv")
        ]
        if not free:
            return False
        GitWorktreeOps._append_info_line(repo, "exclude", ".venv")
        # Asked before writing: a file git would not ignore is never there for ``git add -A``.
        ignored = _git(
            "check-ignore", "-z", "--stdin", cwd=wt_dir, input="\0".join(free),
        ).stdout.split("\0")
        text = OWN_ENVIRONMENT_BLOCKER.format(environment=environment, worktree=wt_dir)
        root = _below_real(repo, wt_dir)
        for path in free:
            *above, name = Path(path).parts
            with contextlib.suppress(FileExistsError), _folder(root, *above) as (folder, at):
                if path in ignored:
                    _write_new(folder, at + name, text)
                    continue
                os.mkdir(at + name, dir_fd=folder)
                with _folder(root, *above, name) as (blocker, inside):
                    _write_new(blocker, inside + ".gitignore", "*\n")
                    _write_new(blocker, inside + "bin", text)
        return True

    @staticmethod
    def make_work_dir(repo: Path, wt_dir: Path, work_dir: Path) -> None:
        """Make the folder *work_dir* of the worktree *wt_dir*, and the folders above it there.

        Git checks out tracked files only, so the folder a task works
        in may be missing in a worktree.  Each folder is made in the
        one above it, opened through no link (:func:`_folder`): a link
        put on the way gets no folder made where it leads.  The task
        then works in *work_dir* by its path, so that path has to name
        the folder made here: a link put on the way since leads
        elsewhere, and is refused like one that was there before.

        Args:
            repo: Git repo root path (the main checkout).
            wt_dir: The worktree's root.
            work_dir: The folder to make: *wt_dir* or a folder below it.

        Raises:
            OSError: A link or a file is on the way, or a folder cannot
                be made.
        """
        below = work_dir.relative_to(wt_dir).parts
        with _folder(_below_real(repo, wt_dir), *below, make=True) as (folder, _at):
            if folder is not None and not os.path.samestat(os.fstat(folder), os.stat(work_dir)):
                raise OSError(errno.ELOOP, "a link was put on the way", str(work_dir))

    @staticmethod
    def ensure_scratch_merge_driver(repo: Path) -> None:
        """Install a merge driver that auto-resolves agent scratch files.

        ``PROGRESS.md`` is a tracked per-task agent log that every task
        wholesale rewrites ("clear PROGRESS.md when a new task begins"),
        and ``src/kiss/INJECTIONS.md`` is an agent-maintained scratch
        prompt file that can drift between task baselines.  Whenever
        main's copy diverged from the worktree's fork point, these
        scratch-file rewrites made three-way merges (``git merge
        --squash`` and ``git cherry-pick`` alike) conflict — blocking
        the entire worktree merge over non-user source state.

        This registers a repo-local ``kiss-scratch`` merge driver that
        resolves content conflicts in such files by keeping the
        incoming branch's version (``%B``): the newest task's scratch
        state wins, matching the clear-on-new-task convention.
        Installation uses
        only untracked plumbing — ``<git_common_dir>/info/attributes``
        plus repo-local config — so no tracked file is ever modified,
        and the driver equally fixes the *manual* merge/cherry-pick
        commands suggested to the user on merge failure.

        Args:
            repo: Git repo root path.
        """
        # The leading ``/`` anchors the pattern to the repo root: a bare
        # ``PROGRESS.md`` also matched user files such as
        # ``docs/PROGRESS.md`` and silently resolved their real conflicts
        # (GitHub issue #73), so older releases' bare line is replaced.
        GitWorktreeOps._append_info_line(
            repo, "attributes", "/PROGRESS.md merge=kiss-scratch",
            stale="PROGRESS.md merge=kiss-scratch",
        )
        GitWorktreeOps._append_info_line(
            repo, "attributes", "src/kiss/INJECTIONS.md merge=kiss-scratch",
        )
        # Called on every worktree setup (just before the orphan reclaim
        # that may merge) and merge; the values never change, so read
        # before rewriting ``.git/config``.
        driver = "cp -f %B %A"
        current = _git("config", "--get", "merge.kiss-scratch.driver", cwd=repo)
        if current.returncode == 0 and current.stdout.strip() == driver:
            return
        _git(
            "config",
            "merge.kiss-scratch.name",
            "KISS scratch file: keep the incoming task branch version",
            cwd=repo,
        )
        _git("config", "merge.kiss-scratch.driver", driver, cwd=repo)

    @staticmethod
    def _save_branch_config(
        repo: Path, branch: str, key: str, value: str, what: str,
    ) -> bool:
        """Write ``branch.<branch>.<key>`` to git config.

        Args:
            repo: Git repo root path.
            branch: The worktree branch name.
            key: Config key under the branch section.
            value: Value to store.
            what: Human-readable description for the failure log.

        Returns:
            True if config was saved successfully, False otherwise.
        """
        result = _git("config", f"branch.{branch}.{key}", value, cwd=repo)
        if result.returncode != 0:  # pragma: no cover — git config failure
            logger.warning(
                "Failed to store %s in git config: %s",
                what,
                result.stderr.strip(),
            )
            return False
        return True

    @staticmethod
    def save_original_branch(repo: Path, branch: str, original: str) -> bool:
        """Store the original branch in git config.

        Args:
            repo: Git repo root path.
            branch: The worktree branch name.
            original: The original branch to store.

        Returns:
            True if config was saved successfully, False otherwise.
        """
        return GitWorktreeOps._save_branch_config(
            repo, branch, "kiss-original", original, "original branch"
        )

    @staticmethod
    def save_baseline_commit(
        repo: Path,
        branch: str,
        sha: str,
    ) -> bool:
        """Store the baseline commit SHA in git config.

        The baseline commit captures the user's dirty state (staged,
        unstaged, untracked files) at worktree creation time.  Downstream
        operations diff against this SHA to isolate agent-only changes.

        Args:
            repo: Git repo root path.
            branch: The worktree branch name.
            sha: The baseline commit SHA to store.

        Returns:
            True if config was saved successfully, False otherwise.
        """
        return GitWorktreeOps._save_branch_config(
            repo, branch, "kiss-baseline", sha, "baseline commit"
        )

    @staticmethod
    def _load_branch_config(
        repo: Path, branch: str, key: str, claims: dict[str, str] | None = None,
    ) -> str | None:
        """Read ``branch.<branch>.<key>`` from git config (best-effort).

        Args:
            repo: Git repo root path.
            branch: The worktree branch name.
            key: The config key set previously by
                :meth:`_save_branch_config` (e.g. ``"kiss-original"``,
                ``"kiss-baseline"``).
            claims: The ``kiss-*`` settings of *branch*, for a caller
                that has read them and must tell a failed read from a
                missing key (:meth:`_task_settings`): the value is
                taken from them.

        Returns:
            The stored value, or ``None`` when the key is absent or
            git itself failed.
        """
        if claims is not None:
            return claims.get(key)
        result = _git("config", "--get", f"branch.{branch}.{key}", cwd=repo)
        if result.returncode != 0:
            return None
        value = result.stdout.strip()
        return value or None

    @staticmethod
    def _task_settings(repo: Path) -> dict[str, dict[str, str]] | None:
        """Return the ``kiss-*`` settings of every branch of *repo*, read in one git call.

        What the branch of a worktree records of its task: its owner,
        the branch and the baseline it merges onto, what it is kept
        for.  Unlike :meth:`_load_branch_config`, a read that failed
        (git could not start, timed out, could not parse the config) is
        told from a setting that is not there: the reclaim of an orphan
        acts on what is missing (no owner: nobody's; no baseline: the
        whole branch is merged), and must not on what it could not read.

        Returns:
            ``{branch: {key: value}}``, the keys without their
            ``branch.<branch>.`` prefix and without the empty values;
            ``None`` when git failed (logged).
        """
        result = _git("config", "-z", "--get-regexp", r"^branch\..*\.kiss-[a-z-]*$", cwd=repo)
        if result.returncode not in (0, 1):  # 1: no such setting
            logger.warning("cannot read the settings of %s: %s", repo, result.stderr.strip())
            return None
        settings: dict[str, dict[str, str]] = {}
        for record in result.stdout.split("\0"):  # ``<key>\n<value>``
            key, _, value = record.partition("\n")
            branch, _, name = key.removeprefix("branch.").rpartition(".")
            if value.strip():
                settings.setdefault(branch, {})[name] = value.strip()
        return settings

    @staticmethod
    def load_original_branch(
        repo: Path, branch: str, claims: dict[str, str] | None = None,
    ) -> str | None:
        """Return the original branch stored for *branch*, or ``None``.

        Reciprocal of :meth:`save_original_branch`.  Used by
        :meth:`reclaim_orphaned_worktrees` to rehydrate a worktree
        whose owning agent process died before it could publish or
        release its work.  *claims*: see :meth:`_load_branch_config`.
        """
        return GitWorktreeOps._load_branch_config(repo, branch, "kiss-original", claims)

    @staticmethod
    def load_baseline_commit(
        repo: Path, branch: str, claims: dict[str, str] | None = None,
    ) -> str | None:
        """Return the baseline commit SHA stored for *branch*, or ``None``.

        Reciprocal of :meth:`save_baseline_commit`.  Used by
        :meth:`reclaim_orphaned_worktrees` to decide between
        :meth:`squash_merge_from_baseline` (baseline present) and
        :meth:`squash_merge_branch` (legacy worktree without a
        baseline).  *claims*: see :meth:`_load_branch_config`.
        """
        return GitWorktreeOps._load_branch_config(repo, branch, "kiss-baseline", claims)

    @staticmethod
    def save_preserve_marker(repo: Path, branch: str) -> bool:
        """Mark *branch* as intentionally preserved for manual review.

        When :meth:`SorcarAgent._retire_previous_worktree`
        deliberately leaves a worktree on disk (task stopped, pre-commit
        hook rejection, or a task that never merged), the
        original agent process may die before the user chooses
        merge/discard.  Reclaim on next startup must NOT silently
        publish that preserved work — the persisted marker makes
        that decision durable across process restarts.

        The marker is a file of its own under the repo's git dir
        (:meth:`_preserve_marker_path`), created once, in its folder
        opened through no link (:func:`_folder`): it
        contends with nothing, neither a repo lock (a live owner's
        worktree is never reclaimed by another process, and waiting for
        one would park the caller behind a sibling's merge for as long
        as that merge runs) nor git's own ``.git/config.lock``, which a
        marker kept in ``git config`` lost to any concurrent git command
        holding that file.  The file goes away with the branch
        (:meth:`delete_branch`).

        When the write fails all the same (an unwritable git dir, a
        link where the markers are kept) the
        decision is recorded in the process-local
        :data:`_volatile_preserve_claims` instead, so within this
        process :meth:`load_preserve_marker` already reports the branch
        as preserved; the caller keeps its in-memory claim and retries
        later, and the successful retry drops the volatile record.

        Args:
            repo: Git repo root path.
            branch: The worktree branch name.

        Returns:
            True if the marker was saved successfully.
        """
        key = (str(repo.resolve()), branch)
        saved = False
        path = GitWorktreeOps._preserve_marker_path(repo, branch)
        if path is not None:
            try:
                with _folder(path.parent.parent, path.parent.name, make=True) as (folder, at):
                    with contextlib.suppress(FileExistsError):  # the marker is there
                        _write_new(folder, at + path.name, "")
                saved = True
            except OSError:
                logger.warning(
                    "Failed to write the preserve-for-review marker of branch '%s'",
                    branch, exc_info=True,
                )
        if saved:
            _volatile_preserve_claims.discard(key)
        else:
            _volatile_preserve_claims.add(key)
        return saved

    @staticmethod
    def load_preserve_marker(
        repo: Path, branch: str, claims: dict[str, str] | None = None,
    ) -> bool | None:
        """Return True when *branch* is preserved for manual review.

        Either the durable marker is on disk, or this process holds a
        volatile claim for *branch* because its marker write failed
        (see :meth:`save_preserve_marker`).  ``None`` when the durable
        marker cannot be told (:meth:`_preserve_marker_on_disk`).
        *claims*: see :meth:`_load_branch_config`.
        """
        if (str(repo.resolve()), branch) in _volatile_preserve_claims:
            return True
        return GitWorktreeOps._preserve_marker_on_disk(repo, branch, claims)

    @staticmethod
    def remove_preserve_marker(repo: Path, branch: str) -> None:
        """Remove the durable preserve-for-review marker of *branch*, if there is one.

        The folder of the markers is opened through no link
        (:func:`_folder`) and the marker removed in it: nothing is
        removed where a link put in the git dir leads.

        Args:
            repo: Git repo root path.
            branch: The worktree branch name.

        Raises:
            OSError: The marker cannot be removed, or a link is on the
                way to it.
        """
        path = GitWorktreeOps._preserve_marker_path(repo, branch)
        if path is None:  # pragma: no cover — not a git repo
            return
        with contextlib.suppress(FileNotFoundError), _folder(path.parent) as (folder, at):
            os.unlink(at + path.name, dir_fd=folder)

    @staticmethod
    def _preserve_marker_on_disk(
        repo: Path, branch: str, claims: dict[str, str] | None = None,
    ) -> bool | None:
        """Return True when *branch*'s durable preserve marker exists.

        The marker file, or the ``branch.<name>.kiss-preserve`` git
        config key earlier versions wrote.  False only for a marker
        file that is verified missing: one that cannot be looked at (a
        git dir git did not name, a ``kiss-preserve/`` this user may
        not search, a link at ``kiss-preserve`` or on the way to it,
        which is not followed: :func:`_folder`) is ``None``, which the
        reclaim of an orphan must not take for "not preserved".

        Args:
            repo: Git repo root path.
            branch: The worktree branch name.
            claims: See :meth:`_load_branch_config`.
        """
        if GitWorktreeOps._load_branch_config(repo, branch, "kiss-preserve", claims) == "1":
            return True
        path = GitWorktreeOps._preserve_marker_path(repo, branch)
        if path is None:
            return None
        try:
            with _folder(path.parent.parent) as (folder, at):
                kept = _mode(folder, at + path.parent.name)
            if S_ISDIR(kept):
                with _folder(path.parent) as (folder, at):
                    return _mode(folder, at + path.name) != 0
        except OSError:
            return None
        return None if S_ISLNK(kept) else False

    @staticmethod
    def _preserve_marker_path(repo: Path, branch: str) -> Path | None:
        """Return the preserve-for-review marker file of *branch*, or ``None``.

        ``<git common dir>/kiss-preserve/<branch>``, the branch name
        percent-encoded into one path component; ``None`` outside a
        git repo.

        Args:
            repo: Git repo root path.
            branch: The worktree branch name.
        """
        marker_dir = GitWorktreeOps._preserve_marker_dir(repo)
        if marker_dir is None:  # pragma: no cover — not a git repo
            return None
        return marker_dir / urllib.parse.quote(branch, safe="")

    @staticmethod
    def _preserve_marker_dir(repo: Path) -> Path | None:
        """Return ``<git common dir>/kiss-preserve``, or ``None`` outside a git repo."""
        git_common = _git_common_dir(repo)
        if git_common is None:  # pragma: no cover — not a git repo
            return None
        return git_common / "kiss-preserve"

    @staticmethod
    def _sweep_preserve_markers(repo: Path, existing: set[str]) -> None:
        """Unlink preserve markers whose ``kiss/wt-*`` branch no longer exists.

        ``git branch -D`` by hand drops the branch (and, in current git,
        its config section) but not the marker file, which would
        otherwise stay under ``kiss-preserve/`` forever.  *existing*
        comes from the caller's SUCCESSFUL ref enumeration: a marker is
        only retired because that listing lacks its branch, never because
        a per-branch lookup failed (a git error or timeout must not erase
        the user's preserve-for-review decision, or the next reclaim
        would merge the unaccepted work).

        Args:
            repo: Git repo root path.
            existing: Every ``kiss/wt-*`` branch of *repo*.
        """
        marker_dir = GitWorktreeOps._preserve_marker_dir(repo)
        if marker_dir is None:  # pragma: no cover — not a git repo
            return
        # No folder of markers that is reached through no link and can be listed: none is swept.
        with contextlib.suppress(OSError), _folder(marker_dir) as (folder, at):
            for name in _names(folder, at):
                branch = urllib.parse.unquote(name)
                if branch.startswith(_WORKTREE_BRANCH_PREFIX) and branch not in existing:
                    with contextlib.suppress(OSError):
                        os.unlink(at + name, dir_fd=folder)

    @staticmethod
    def _bounded_identity(identity: str) -> str:
        """Return *identity* in at most 4096 characters, unchanged when it already fits.

        A :func:`process_identity` holds the whole command line and the
        stamp is one ``git config`` argument, which the kernel caps at
        128 KB.  A longer identity keeps its head and ends in a digest
        of the whole; applying this twice changes nothing, so both
        sides of the comparison in :meth:`_live_peer_owner` pass through it.
        """
        if len(identity) <= 4096:
            return identity
        digest = hashlib.sha256(identity.encode(errors="replace")).hexdigest()
        return f"{identity[: 4096 - 72]} sha256:{digest}"

    @staticmethod
    def save_owner_pid(repo: Path, branch: str) -> bool:
        """Record this process as the live owner of *branch*'s worktree.

        ``repo_lock`` and the reclaim exclusion sets are process-local,
        so a SECOND Sorcar process (kiss-web daemon vs. a ``kiss`` CLI
        run) used to be able to reclaim — auto-commit, squash-merge,
        and DELETE — a worktree whose owning task was still running in
        the first process (gpt-5.6-sol review finding).  The persisted
        owner pid lets :meth:`reclaim_orphaned_worktrees` in any
        process skip worktrees whose owner is still alive.

        The pid alone is ambiguous once the owner has exited and the OS
        has handed its pid to a stranger (routine on Windows, where pids
        are recycled within seconds), so the owner's
        :func:`process_identity` (start time + executable) is stored
        beside it when available and :meth:`_live_peer_owner` compares both.
        The start time is the UTC one, under ``kiss-owner-process``: the
        ``kiss-owner-identity`` of earlier versions held it in the time
        zone of the stamping process, which a reader in another zone
        took for a recycled pid.  Neither version reads the other's
        key, so each takes the other's live pid for the owner.

        Args:
            repo: Git repo root path.
            branch: The worktree branch name.

        Returns:
            True if the config was saved successfully.
        """
        identity = process_identity(os.getpid(), utc=True)
        if identity is not None and not GitWorktreeOps._save_branch_config(
            repo, branch, "kiss-owner-process",
            f"{os.getpid()}:{GitWorktreeOps._bounded_identity(identity)}",
            "owner identity",
        ):
            return False
        return GitWorktreeOps._save_branch_config(
            repo, branch, "kiss-owner-pid", str(os.getpid()), "owner pid",
        )

    @staticmethod
    def load_owner_pid(
        repo: Path, branch: str, claims: dict[str, str] | None = None,
    ) -> int | None:
        """Return the owner pid stored for *branch*, or ``None``.

        Reciprocal of :meth:`save_owner_pid`.  ``None`` for legacy
        worktrees created before owner tracking, or when git failed.
        *claims*: see :meth:`_load_branch_config`.
        """
        raw = GitWorktreeOps._load_branch_config(
            repo, branch, "kiss-owner-pid", claims,
        )
        if raw is None:
            return None
        try:
            return int(raw)
        except ValueError:
            return None

    @staticmethod
    def _live_peer_owner(
        repo: Path, branch: str, claims: dict[str, str] | None = None,
    ) -> int | None:
        """Return the pid of another live process that stamped *branch*, else ``None``.

        The stamp is :meth:`save_owner_pid`'s.  This process's own pid
        never counts: within one process the callers' exclusion sets
        say which branches are live.  A live pid is not enough either:
        the owner may have exited and the OS may have recycled its pid.
        When the stamp also recorded the owner's
        :func:`process_identity` (prefixed with the pid it describes),
        the current holder of the pid must match it; a stamp without a
        matching identity (legacy, ``ps`` unavailable, or the pid
        re-stamped by hand) falls back to the pid probe alone, and so
        does a stamp whose current holder cannot be fingerprinted right
        now (``ps`` failing): only a different identity proves that the
        pid was recycled.

        Args:
            repo: Git repo root path.
            branch: The worktree branch name.
            claims: See :meth:`_load_branch_config`.

        Returns:
            The owner's pid while that other process still runs;
            ``None`` for no stamp, this process's stamp, or a gone owner.
        """
        owner_pid = GitWorktreeOps.load_owner_pid(repo, branch, claims)
        if owner_pid is None or owner_pid == os.getpid() or not pid_alive(owner_pid):
            return None
        stamped = GitWorktreeOps._load_branch_config(
            repo, branch, "kiss-owner-process", claims,
        )
        prefix = f"{owner_pid}:"
        if stamped is None or not stamped.startswith(prefix):
            return owner_pid
        current = process_identity(owner_pid, utc=True)
        bounded = GitWorktreeOps._bounded_identity
        same = current is None or bounded(current) == bounded(stamped[len(prefix):])
        return owner_pid if same else None

    @staticmethod
    def load_spare_marker(
        repo: Path, branch: str, claims: dict[str, str] | None = None,
    ) -> bool:
        """Return True when *branch* carries a spare-worktree marker.

        Older releases pre-created spare worktrees (a pool) and marked
        their branches ``kiss-spare``; the orphan reclaim still
        recognises a leftover spare so it is discarded, never merged.
        *claims*: see :meth:`_load_branch_config`.
        """
        return GitWorktreeOps._load_branch_config(
            repo, branch, "kiss-spare", claims,
        ) == "1"

    @staticmethod
    def spare_has_content(repo: Path, branch: str, wt_dir: Path) -> bool:
        """Whether a leftover spare worktree holds anything worth preserving.

        The framework never wrote into a spare, so content in one
        means an external writer put it there — and the reclaim of an
        orphaned spare must preserve it instead of destroying it.
        The probe is one ``git status --porcelain
        --ignored`` walk: it reports staged, unstaged and untracked
        changes AND ignored files, which plain porcelain status omits
        — a fresh spare checkout has none, so any present were written
        externally.  One walk instead of two matters on the submit
        path, where a spare is validated before it is consumed.  A
        failed status counts as content: unenumerable state is
        preserved, never destroyed.

        One state the status walk cannot be trusted on: a spare whose
        gitdir has no ``index`` file.  The pool registered a spare with
        ``--no-checkout`` and populated it with ``reset --hard``; a
        process killed during that reset left the files partially written and
        the index never created, so status lists every tracked file as
        a staged deletion and the written ones as untracked.  That is
        checkout debris, not external content — treating it as content
        preserved such a spare on every reclaim pass forever — so
        :meth:`_interrupted_checkout_has_content` filters it out and
        counts only paths outside the ``HEAD`` tree and commits unique
        to the branch.

        Args:
            repo: Git repo root path.
            branch: The spare's ``kiss/wt-*`` branch name.
            wt_dir: The spare's worktree directory.

        Returns:
            True when the spare has uncommitted changes, ignored files
            (or git could not enumerate them), or commits unique to its
            branch; False when it is contentless plumbing.
        """
        index = _git("rev-parse", "--git-path", "index", cwd=wt_dir)
        if index.returncode == 0 and not (wt_dir / index.stdout.strip()).is_file():
            return GitWorktreeOps._interrupted_checkout_has_content(repo, branch, wt_dir)
        # ``--untracked-files`` is explicit: a repo-level
        # ``status.showUntrackedFiles=no`` would otherwise silence the
        # untracked AND ignored listing and make a written-to spare
        # look empty.
        status = _git(
            "status", "--porcelain", "--ignored", "--untracked-files=normal", cwd=wt_dir,
        )
        if status.returncode != 0:
            logger.warning(
                "git status failed in spare %s (rc=%s): %s; treating as content",
                wt_dir, status.returncode, status.stderr.strip(),
            )
            return True
        return bool(status.stdout.strip()) or not GitWorktreeOps._branch_is_expendable(
            repo, branch
        )

    @staticmethod
    def _interrupted_checkout_has_content(repo: Path, branch: str, wt_dir: Path) -> bool:
        """:meth:`spare_has_content` for a spare whose index was never written.

        Without an index ``git status`` cannot tell the half-written
        checkout from external writes (every ``HEAD`` file is a staged
        deletion, every written file untracked).  So the status walk
        runs against a scratch index built from ``HEAD`` with
        ``git read-tree`` (``GIT_INDEX_FILE`` in a temporary directory,
        split-index disabled so no shared index lands in the spare's
        gitdir; the spare's own index stays unwritten): git then
        reports a file the killed checkout never wrote as an unstaged
        deletion ``" D"`` — the only debris an interrupted checkout can
        leave — and anything else as what it is: ``" M"`` for a tracked
        file whose contents differ from ``HEAD``, ``??``/``!!`` for
        paths outside the tree.  Git does the content and filename
        comparison, so edited files and byte-distinct names are never
        mistaken for debris.  ``--untracked-files=all`` lists every
        file individually; the default would hide files written under a
        directory that replaced a tracked file (reported only as
        ``" D"`` for that file).  Blind spots of ``git status`` itself
        (``core.ignorecase``, ``core.filemode=false``, files inside an
        uninitialised submodule) are shared with the regular probe.

        Args:
            repo: Git repo root path.
            branch: The spare's ``kiss/wt-*`` branch name.
            wt_dir: The spare's worktree directory.

        Returns:
            True when the spare holds external files, edits or commits
            (or git could not enumerate them); False when every
            reported path is an unwritten ``HEAD`` file.
        """
        scratch = tempfile.mkdtemp(prefix="kiss-spare-index-")
        try:
            env = {"GIT_INDEX_FILE": os.path.join(scratch, "index")}
            no_split = ("-c", "core.splitIndex=false")
            read_tree = _git(*no_split, "read-tree", "HEAD", cwd=wt_dir, env=env)
            status = _git(
                *no_split, "status", "--porcelain", "-z", "--ignored",
                "--untracked-files=all", cwd=wt_dir, env=env,
            )
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        if read_tree.returncode != 0 or status.returncode != 0:
            logger.warning(
                "git failed in index-less spare %s (read-tree rc=%s, status rc=%s); "
                "treating as content",
                wt_dir, read_tree.returncode, status.returncode,
            )
            return True
        for entry in status.stdout.split("\0"):
            if entry and entry[:2] != " D":
                return True
        logger.info(
            "Spare worktree %s has no index (interrupted checkout) and only "
            "unwritten files; treating as contentless",
            wt_dir,
        )
        return not GitWorktreeOps._branch_is_expendable(repo, branch)

    @staticmethod
    def copy_dirty_state(repo: Path, wt_dir: Path) -> bool:
        """Copy uncommitted/staged/untracked files from main worktree.

        Reads ``git status --porcelain -z`` in *repo* and mirrors every
        dirty file into *wt_dir*.  Files that exist in the main
        worktree are copied; files that were deleted are removed from
        *wt_dir*.  The caller is expected to stage and commit the
        result as a baseline commit.

        Args:
            repo: Git repo root (main worktree).
            wt_dir: Target worktree directory.

        Returns:
            True if any dirty state was copied, False if the main
            worktree was clean.

        Raises:
            OSError: If ``git status`` itself fails (timeout, corrupt
                index, ...), or a dirty tracked submodule is in the way
                (its content cannot be snapshotted into the worktree's
                gitlink), or dirty state cannot be read or written, or,
                where there is dirty state to copy and the system is
                not Windows, a link is on the way to *repo* or *wt_dir*
                (the dirty state is read and written through folders
                opened one in the other, never where a link leads), so
                the caller falls back to direct execution instead of
                silently running without the user's dirty state.  A
                clean main worktree returns False before either tree is
                opened, and Windows copies by path.
        """
        status = _git("status", "--porcelain", "-z", "-uall", cwd=repo)
        if status.returncode != 0:
            raise OSError(
                f"git status failed in {repo} (rc={status.returncode}): "
                f"{status.stderr.strip()}"
            )
        if not status.stdout.strip():
            return False
        entries = _porcelain_entries(status.stdout)
        if IS_WINDOWS:  # no descriptor names a folder there: the entries go by their paths
            return GitWorktreeOps._mirror_entries(entries, None, None, repo, wt_dir)
        with _opened(repo) as root, _opened(wt_dir) as target:
            return GitWorktreeOps._mirror_entries(entries, root, target, repo, wt_dir)

    @staticmethod
    def _mirror_entries(
        entries: list[tuple[str, str | None, str]],
        root: int | None, target: int | None, repo: Path, wt_dir: Path,
    ) -> bool:
        """Mirror the dirty *entries* of the main worktree *repo* into the worktree *wt_dir*.

        The loop of :meth:`copy_dirty_state`, which opens the two trees
        for it: *root* is the main worktree and *target* the worktree,
        both ``None`` where no descriptor names a folder (Windows).
        Every entry is read in *root* and written in *target* through
        the folders on its way, following no link
        (:func:`_open_source`, :func:`_open_target`).

        Returns:
            True if anything was copied or removed.
        """
        copied = False
        for code, old_name, fname in entries:
            # Only a rename (``R``) vacates ``old_name``: a copy (``C``)
            # leaves its source in place, and that source's own entry
            # may already have mirrored it.
            if old_name is not None and "R" in code:
                copied |= _remove_target(target, wt_dir, old_name)

            if _under_symlink(repo, fname):
                # The entry's ancestor is (or became) a symlink: the
                # ancestor's own entry installs the link in *wt_dir* and
                # takes the stale real directory with it.
                continue
            src = repo / fname
            # Opened before anything of the worktree's copy goes, and copied
            # from what was opened: a link put at the name meanwhile is not
            # followed.  The folder of the copy is opened in the same way:
            # nothing is written or removed where a link in the worktree leads.
            with contextlib.ExitStack() as held:
                source = held.enter_context(_kept(_source_fd, _open_source, root, repo, fname))
                mirrored = source.kind in ("link", "file") or (
                    source.kind == "folder" and not code.startswith("?")
                )
                place = held.enter_context(
                    _kept(_place_fd, _open_target, target, wt_dir, fname, mirrored)
                )
                if place is None:
                    continue
                folder, name = place
                if source.kind == "link":
                    _remove_entry(folder, name)
                    os.symlink(source.target, name, dir_fd=folder)
                    copied = True
                elif source.kind == "file":
                    _remove_entry(folder, name)
                    _copy_file(source.fd, src, folder, name)
                    copied = True
                elif mirrored:
                    # A dirty TRACKED submodule shows up in porcelain output
                    # as the submodule directory itself (worktree code M/m).
                    # Mirroring its working tree (minus .git) into the new
                    # worktree's uninitialized gitlink directory would flatten
                    # it into files git never sees there: edits to them reach
                    # neither status nor auto-commit, and the finalizer would
                    # remove the worktree with their only copy.  Refuse the
                    # snapshot instead; the caller falls back to running in
                    # the user's checkout.
                    index_entry = _git("ls-files", "--stage", "-z", "--", fname, cwd=repo)
                    if index_entry.stdout.startswith("160000 "):
                        raise OSError(
                            f"cannot snapshot the dirty submodule {fname!r} of "
                            f"{repo} into a worktree"
                        )
                    # Any other tracked directory entry is a tracked file the
                    # user replaced by a directory (`` D foo`` next to
                    # ``?? foo/x``): mirror it so the worktree's stale file
                    # makes way for the untracked files under it.
                    # Untracked directory entries (``?? dir/``) are embedded
                    # foreign repos/worktrees — git refuses to recurse into
                    # them and they must not be mirrored (copying e.g. an
                    # agent worktree under the repo into itself recurses
                    # until "File name too long").
                    _copy_folder(source.fd, src, folder, name)
                    copied = True
                elif (mode := _mode(folder, name)) and not (S_ISDIR(mode) and source.kind):
                    # Deleted in the main worktree, or an untracked directory
                    # entry landing on a non-directory: drop the stale copy.
                    _remove_entry(folder, name)
                    copied = True

        return copied

    @staticmethod
    def head_sha(wt_dir: Path) -> str | None:
        """Return the SHA of HEAD in the given directory.

        Args:
            wt_dir: Git working directory (repo root or worktree).

        Returns:
            The full SHA string, or ``None`` on failure.
        """
        result = _git("rev-parse", "HEAD", cwd=wt_dir)
        sha = result.stdout.strip()
        return sha if result.returncode == 0 and sha else None

    @staticmethod
    def ignored_collisions(repo: Path, branch: str, baseline: str | None) -> list[str]:
        """Return the paths merging *branch* into HEAD would write over ignored files.

        The dirty-tree check and ``stash --include-untracked`` that
        precede a merge leave ignored files where they are, and both
        ``merge --squash`` and ``cherry-pick`` silently overwrite an
        ignored file at a path the branch starts tracking (or delete an
        ignored directory in the way of an incoming file, or an ignored
        file in the way of an incoming directory): a user's
        never-committed ``.env`` was replaced by the example one a task
        added, with no stash or git object to recover it from.  The
        main tree is clean when a merge runs, so whatever is on disk at
        a path HEAD does not track is ignored (an untracked file would
        have been stashed); git refuses to overwrite an untracked one
        anyway, so refusing up front loses nothing either way.  What is
        in the way is what git does not track at or under the path
        (``ls-files --others``): a tracked file the branch replaces with
        a directory, or a directory of tracked files it replaces with a
        file, is git's to merge.  A rename onto the path is the addition
        it is (``--no-renames``), not the move git would report.

        Args:
            repo: Git repo root path, checked out on the merge target.
            branch: The worktree branch to merge.
            baseline: The worktree's baseline commit SHA (only the
                branch's changes since it are applied), or ``None``
                for a legacy worktree (its changes since the merge
                base).

        Returns:
            The repository-relative paths the merge would create that
            something on disk is in the way of; empty when none.
        """
        incoming = GitWorktreeOps._diff_name_only(
            repo, "--no-renames", "--diff-filter=A", "HEAD", branch)
        applied = set(GitWorktreeOps._diff_name_only(
            repo, "--no-renames", f"{baseline or 'HEAD'}...{branch}"))
        # What is on disk where each incoming path, or a leading component
        # of it that is not a directory, goes.
        in_the_way: dict[str, str] = {}
        for path in incoming:
            if path not in applied:
                continue
            parts = path.split("/")
            for depth in range(1, len(parts) + 1):
                p = repo.joinpath(*parts[:depth])
                if os.path.lexists(p) and (
                    depth == len(parts) or os.path.islink(p) or not p.is_dir()
                ):
                    in_the_way[path] = "/".join(parts[:depth])
                    break
        if not in_the_way:
            return []
        # What git does not track under the top-level directory of each:
        # a directory it does not look into (a wholly untracked one, a
        # nested repository) is one entry ending in "/" that covers
        # whatever of ours lies below it.
        result = _git(
            "--literal-pathspecs", "ls-files", "--others", "--directory",
            "--no-empty-directory", "-z", "--",
            *sorted({blocker.split("/", 1)[0] for blocker in in_the_way.values()}), cwd=repo,
        )
        if result.returncode != 0:
            return list(in_the_way)
        others = [f for f in result.stdout.split("\0") if f]
        return [
            path for path, blocker in in_the_way.items()
            if any(
                f == blocker or f.startswith(blocker + "/")
                or (f.endswith("/") and blocker.startswith(f))
                for f in others
            )
        ]

    @staticmethod
    def _refused_for_ignored_files(repo: Path, branch: str, baseline: str | None) -> bool:
        """Log and tell whether merging *branch* must not run (:meth:`ignored_collisions`)."""
        collisions = GitWorktreeOps.ignored_collisions(repo, branch, baseline)
        if collisions:
            logger.warning(
                "merge of %s refused: it would overwrite files git ignores in %s: %s "
                "(move them away, then retry)", branch, repo, ", ".join(collisions),
            )
        return bool(collisions)

    @staticmethod
    def _theirs_option(repo: Path, baseline: str) -> list[str]:
        """Return ``["-X", "theirs"]`` when it is safe for a merge from *baseline*.

        Safe exactly when ``HEAD == baseline^`` (see
        :meth:`squash_merge_from_baseline` for why); empty otherwise,
        including on any git error — a conservative default that
        disables ``-X theirs`` rather than risk silently losing user
        commits.

        Args:
            repo: Git repo root path.
            baseline: The worktree's baseline commit SHA.
        """
        parent = _git("rev-parse", f"{baseline}^", cwd=repo)
        if parent.returncode == 0 and GitWorktreeOps.head_sha(repo) == parent.stdout.strip():
            return ["-X", "theirs"]
        return []

    @staticmethod
    def squash_merge(
        repo: Path,
        branch: str,
        baseline: str | None,
        user_prompt: str | None = None,
        task_result: str | None = None,
        *,
        onto: str | None = None,
    ) -> MergeResult:
        """Squash-merge *branch* into HEAD, from *baseline* when one is known.

        Dispatches to :meth:`squash_merge_from_baseline` or, for a legacy
        worktree without a baseline, :meth:`squash_merge_branch`.

        Args:
            repo: Git repo root path.
            branch: The worktree branch to merge from.
            baseline: The worktree's baseline commit SHA, or ``None``.
            user_prompt: The user's task prompt for the merge commit
                message, or ``None``.
            task_result: The task's result summary for the merge
                commit message, or ``None``.
            onto: The branch the merge is for, which the caller checked
                out; ``None`` merges into whatever ``HEAD`` is on.  A
                checkout found on another branch (a hook of the
                ``git switch``, or the user, switched again) is not
                merged into.

        Returns:
            The merge outcome; :attr:`MergeResult.CHECKOUT_FAILED` when
            the checkout is not on *onto*.
        """
        if baseline:
            return GitWorktreeOps.squash_merge_from_baseline(
                repo, branch, baseline, user_prompt=user_prompt, task_result=task_result,
                onto=onto,
            )
        return GitWorktreeOps.squash_merge_branch(
            repo, branch, user_prompt=user_prompt, task_result=task_result, onto=onto,
        )

    @staticmethod
    def squash_merge_from_baseline(
        repo: Path,
        branch: str,
        baseline: str,
        user_prompt: str | None = None,
        task_result: str | None = None,
        *,
        onto: str | None = None,
    ) -> MergeResult:
        """Squash-merge only the agent's changes (after baseline) into HEAD.

        Applies the agent's net change (``baseline..branch``) as ONE
        ``git cherry-pick --no-commit`` of a synthetic commit holding
        the branch's tree with *baseline* as parent (see
        :meth:`_squashed_commit`): a three-way merge with *baseline* as
        the base, so it handles cases where the user's dirty state
        (captured in the baseline) diverges from the committed HEAD
        content.  Replaying the branch's commits one by one instead
        conflicted on an intermediate edit the agent later reverted
        (when main had changed the same lines meanwhile) and refused a
        merge commit on the branch outright (``no -m option``), so a
        clean net change never merged and an orphan with such a
        history was retried on every reclaim pass.

        **The ``-X theirs`` strategy option is added precisely when —
        and only when — ``HEAD == baseline^``** (i.e. main has not
        advanced since worktree creation).  This is the common case
        and is exactly when the cherry-pick would otherwise fabricate
        a spurious modify/delete or modify/modify conflict:

        - ``_do_merge`` stashes the user's dirty edits on main before
          this call, so main HEAD == ``baseline^`` (clean).  But the
          baseline commit captured the user's dirty state — so the
          3-way merge sees:

              base   = baseline                  (user dirty edits)
              ours   = main HEAD == baseline^    (no dirty edits)
              theirs = branch tip                (dirty edits + agent diff)

        - ``base → ours`` is "revert the dirty edits"; when the agent
          deleted or modified the same hunk on the branch, plain
          cherry-pick raises a spurious conflict — even though the
          agent's actual net diff (``baseline..branch``) and main
          HEAD's actual content (``baseline^``) are perfectly
          compatible.
        - ``-X theirs`` is a hunk-level tie-breaker that resolves these
          spurious conflicts in favour of the branch tip (= the agent's
          intent), and is a NO-OP for hunks that already auto-merge.
        - Hunks cannot settle a file the task changed as a whole when
          ``HEAD`` lacks its baseline copy (it was untracked) or holds
          another one (it was dirty): such a path gets the branch
          tip's entry (see :meth:`_settle_baseline_conflicts`).

        When ``HEAD != baseline^`` (the user committed independent
        work on main between WT creation and merge), neither is done:
        any conflict in that case is a real cross-branch divergence
        between the user's main commits and the agent's branch tip,
        and silently letting the branch win would destroy the user's
        intentional commits.

        Args:
            repo: Git repo root path.
            branch: The worktree branch to merge from.
            baseline: SHA of the baseline commit to diff against.
            user_prompt: The user's task prompt for the merge commit
                message (see :meth:`_merge_commit_message`), or
                ``None``.
            task_result: The task's result summary for the merge
                commit message, or ``None``.
            onto: See :meth:`squash_merge`.

        Returns:
            :attr:`MergeResult.SUCCESS`, :attr:`MergeResult.CONFLICT`,
            :attr:`MergeResult.MERGE_FAILED` when the commit failed, or
            :attr:`MergeResult.CHECKOUT_FAILED` off *onto*.
        """
        log_result = _git(
            "rev-list",
            "--count",
            f"{baseline}..{branch}",
            cwd=repo,
        )
        if log_result.returncode != 0:
            logger.warning(
                "rev-list failed for baseline %s..%s: %s",
                baseline,
                branch,
                log_result.stderr.strip(),
            )
            return MergeResult.CONFLICT
        count = log_result.stdout.strip()
        if count == "0":
            return MergeResult.SUCCESS
        return GitWorktreeOps._apply_and_commit(
            repo, branch, baseline, user_prompt, task_result, onto,
        )

    @staticmethod
    def merge_has_content_conflict(
        repo: Path, branch: str, baseline: str | None,
    ) -> bool:
        """Whether squash-merging *branch* into HEAD conflicts on content.

        :meth:`squash_merge_branch` and :meth:`squash_merge_from_baseline`
        report every failed git command as :attr:`MergeResult.CONFLICT`,
        including operational failures such as a held ``index.lock``.
        This re-checks with the merge those compute apart
        (:meth:`_merged_tree`, an older git's fallback included), which
        touches neither the index nor the working tree, using the same
        merge base (*baseline* when given, as the
        cherry-pick of ``baseline..branch`` does), the same
        ``-X theirs`` choice as :meth:`squash_merge_from_baseline` and
        its rule for what that leaves (:meth:`_baseline_induced`).

        Args:
            repo: Git repo root path (HEAD is the merge target).
            branch: Branch that would be merged.
            baseline: Baseline commit of the branch, or ``None`` to use
                the regular merge base.

        Returns:
            True only when the merge completes with conflicts over a
            path it would not settle; False when the merge is clean or
            git failed.
        """
        head = GitWorktreeOps.head_sha(repo)
        if head is None:
            return False
        theirs = GitWorktreeOps._theirs_option(repo, baseline) if baseline else []
        prepared = GitWorktreeOps._merged_tree(repo, head, branch, baseline, theirs)
        if prepared is None:
            return False
        conflicted = sorted(GitWorktreeOps._index_entries(prepared[1]))
        return bool(conflicted) and not (
            baseline and theirs
            and GitWorktreeOps._baseline_induced(repo, branch, baseline, conflicted)
        )

    @staticmethod
    def _baseline_induced(repo: Path, branch: str, baseline: str, conflicted: list[str]) -> bool:
        """Whether *branch* changed every path of *conflicted* since *baseline*.

        While ``HEAD == baseline^`` (see :meth:`_theirs_option`),
        ``HEAD`` differs from the merge base by the user's dirty state
        alone and no path holds a competing commit: a path the task
        changed conflicts only over that state, and the branch tip's
        entry settles it.  A path the task did not change is git's own
        (``name~side``, where a file and a directory clash) and
        nothing settles it.
        """
        changed = GitWorktreeOps._diff_name_only(repo, "--no-renames", baseline, branch)
        return set(conflicted) <= set(changed)

    @staticmethod
    def _settle_baseline_conflicts(
        repo: Path, branch: str, baseline: str, conflicted: list[str],
        written: str, stages: str,
    ) -> tuple[list[str], str | None]:
        """Give the paths a pick left unmerged while ``HEAD == baseline^`` *branch*'s entries.

        ``-X theirs`` settles hunks, not a path one side lacks: a file
        that was untracked when the task began and that the task then
        edited or renamed is modify/delete against ``HEAD``, a dirty
        file the task deleted likewise.  Each such path gets the
        branch tip's entry, mode and deletion included, in the index;
        nothing is touched unless all of them are
        :meth:`_baseline_induced`.  The working files follow by git's
        own check of each (:meth:`_move_written_files`, from the tree
        the pick wrote, ``AUTO_MERGE``): one saved since the pick
        wrote it keeps what it holds, settled in the index alone.
        Once they followed, ``AUTO_MERGE`` names the settled tree: the
        one :meth:`_undo_merge` takes back if the commit fails.

        Args:
            repo: Git repo root path, with the pick applied.
            branch: The task branch being merged.
            baseline: Its baseline commit SHA.
            conflicted: The paths the pick left unmerged.

        Returns:
            The paths still unmerged; empty when all are settled.
        """
        if not GitWorktreeOps._baseline_induced(repo, branch, baseline, conflicted):
            return conflicted, None
        try:
            with _own_index(repo, written) as env:
                _git_step(
                    repo, env, "--literal-pathspecs", "reset", "-q", branch,
                    "--pathspec-from-file=-", "--pathspec-file-nul",
                    input="\0".join(conflicted),
                )
                settled = _git_step(repo, env, "write-tree").strip()
            if not GitWorktreeOps._publish_index(repo, written, settled, source_stages=stages):
                return conflicted, None
            _merge_index_stages.pop(repo, None)
            if GitWorktreeOps._move_written_files(repo, written, settled):
                _git("update-ref", "AUTO_MERGE", settled, cwd=repo)
            return [], settled
        except _GitStepError:
            return conflicted, None

    @staticmethod
    def _apply_branch(
        repo: Path, branch: str, baseline: str | None, commit: str | None,
    ) -> tuple[list[str] | None, str | None]:
        """Apply *branch* onto *commit*, the ``HEAD`` the caller read, without committing.

        The merge is computed onto *commit*, not onto a ``HEAD`` read
        again here: after a ``git switch`` of the user's that one is
        another branch's, which may hold the task's work already.

        Every merge, clean or conflicted, is computed apart by
        :meth:`_merged_tree`. Only its changed files are published, through
        :meth:`_move_written_files`, and its index entries through
        :meth:`_publish_index`. Conflicted results retain Git's exact stages
        for the resolver. Baseline-induced conflicts settle from another
        private index; the commit tree is never discovered from the live index.

        Args:
            repo: Git repo root path, checked out on the target branch.
            branch: The task branch to merge in.
            baseline: The worktree's baseline commit SHA, or ``None`` for
                a legacy worktree.
            commit: The commit ``HEAD`` named as the caller looked at
                the branch it is on, or ``None`` when it named none.

        Returns:
            The repository-relative paths left unmerged, and the tree
            the merge wrote: the one it staged for its commit, or the
            one that holds the markers of those paths.  The paths are
            an empty list when the change applied cleanly, and the tree
            is then ``None`` when it changes nothing; the paths are
            ``None`` on operational refusal. A filesystem/filter failure may leave
            partially applied files (:meth:`_move_written_files`); it is
            never success. An existing git operation or unborn HEAD also
            refuses the merge without running it.
        """
        if GitWorktreeOps.operation_in_progress(repo):
            logger.warning("a git operation is under way in %s; not merging %s", repo, branch)
            return None, None
        head = _git("rev-parse", f"{commit}^{{tree}}", cwd=repo)
        if commit is None or head.returncode != 0:
            logger.warning("HEAD of %s names no commit; not merging %s", repo, branch)
            return None, None
        tree = head.stdout.strip()
        theirs = GitWorktreeOps._theirs_option(repo, baseline) if baseline else []
        prepared = GitWorktreeOps._merged_tree(repo, commit, branch, baseline, theirs)
        if prepared is None:
            return None, None
        merged, stages = prepared
        if merged == tree and not stages:
            return [], None
        if not baseline and _git("update-ref", "ORIG_HEAD", commit, cwd=repo).returncode:
            return None, None
        if GitWorktreeOps.head_sha(repo) != commit:
            return None, None
        _merge_index_stages[repo] = stages
        published = False
        try:
            if not GitWorktreeOps._move_written_files(repo, tree, merged):
                _merge_index_stages.pop(repo, None)
                return None, None
            published = True
            if GitWorktreeOps.head_sha(repo) != commit:
                _merge_index_stages.pop(repo, None)
                GitWorktreeOps._move_written_files(repo, merged, tree)
                return None, None
            _git("update-ref", "AUTO_MERGE", merged, cwd=repo)
            conflicted = sorted(GitWorktreeOps._index_entries(stages))
            # ``git merge --squash <branch>`` named itself to its hooks, unless the
            # caller's environment named an action already; a pick did not.
            hook_env = None if baseline else {
                "GIT_REFLOG_ACTION": os.environ.get("GIT_REFLOG_ACTION", f"merge {branch}"),
            }
            if not GitWorktreeOps._publish_index(repo, tree, merged, stages, hook_env=hook_env):
                _merge_index_stages.pop(repo, None)
                if GitWorktreeOps._move_written_files(repo, merged, tree):
                    _git("update-ref", "-d", "AUTO_MERGE", cwd=repo)
                return None, None
            if baseline and theirs and conflicted:
                conflicted, settled = GitWorktreeOps._settle_baseline_conflicts(
                    repo, branch, baseline, conflicted, merged, stages,
                )
                if not conflicted:
                    return [], settled
            if not baseline and not conflicted:
                _git(
                    "hook", "run", "--ignore-missing", "post-merge", "--", "1",
                    cwd=repo, env=hook_env,
                )
            return conflicted, merged
        except BaseException:
            # Files can be published before either AUTO_MERGE or the live index
            # changes. The outer index-only Stop check cannot see this window.
            # A publication that was cut short took back what it made itself
            # (:meth:`_move_written_files`): a file at a path it did not create,
            # with the task's very bytes, is not the merge's to remove.
            if published:
                GitWorktreeOps._take_back(repo, merged, commit)
            else:
                _merge_index_stages.pop(repo, None)
            raise

    @staticmethod
    def _index_entries(output: str) -> dict[str, str]:
        """Group NUL-delimited index records by their literal path."""
        entries: dict[str, str] = {}
        for record in output.split("\0"):
            if record:
                path = record.split("\t", 1)[1]
                entries[path] = entries.get(path, "") + record + "\0"
        return entries

    @staticmethod
    def _publish_index(
        repo: Path, source: str, target: str, stages: str = "", source_stages: str = "",
        hook_env: dict[str, str] | None = None,
    ) -> bool:
        """Replace only the merge's index entries, under Git's index lock.

        Unrelated staging survives. An overlapping entry changed since preparation
        refuses publication. Conflict stages come from Git's isolated merge, never
        from a snapshot of the user's index. User hooks run once, after publication,
        with *hook_env* added to their environment.
        """
        try:
            with _own_index(repo, source) as env:
                before = GitWorktreeOps._index_entries(
                    _git_step(repo, env, "ls-files", "--stage", "-z"),
                )
                unmerged = GitWorktreeOps._index_entries(source_stages)
                resolved = {path: before.get(path) for path in unmerged}
                before.update(unmerged)
                _git_step(repo, env, "read-tree", "--reset", target)
                after = GitWorktreeOps._index_entries(
                    _git_step(repo, env, "ls-files", "--stage", "-z"),
                )
                after.update(GitWorktreeOps._index_entries(stages))
                changed = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
                if not changed:
                    return True
                with _locked_index(repo) as (index, _lock):
                    _copy_index(index, env["GIT_INDEX_FILE"], os.O_TRUNC)
                    actual = GitWorktreeOps._index_entries(
                        _git_step(repo, env, "ls-files", "--stage", "-z"),
                    )
                    if any(
                        actual.get(p) not in (before.get(p), after.get(p))
                        and (p not in resolved or actual.get(p) != resolved[p])
                        for p in changed
                    ):
                        logger.warning(
                            "the user staged an overlapping change in %s; not replacing it", repo,
                        )
                        return False
                    oid = _git_step(repo, env, "rev-parse", f"{source}^{{tree}}").strip()
                    records = "".join(f"0 {'0' * len(oid)}\t{p}\0" for p in sorted(changed))
                    records += "".join(after.get(p, "") for p in sorted(changed))
                    _git_step(repo, env, "update-index", "-z", "--index-info", input=records)
                    updated = GitWorktreeOps._index_entries(
                        _git_step(repo, env, "ls-files", "--stage", "-z"),
                    )
                    # Git also removes incompatible ancestors/descendants when
                    # inserting a file. Those collateral changes are not ours.
                    if any(
                        actual.get(p) != updated.get(p)
                        for p in (actual.keys() | updated.keys()) - changed
                    ):
                        logger.warning(
                            "staged directory/file overlap in %s; not replacing it", repo,
                        )
                        return False
                    _replace_index(env["GIT_INDEX_FILE"], index)
            _git(
                "hook", "run", "--ignore-missing", "post-index-change", "--", "1", "0",
                cwd=repo, env=hook_env,
            )
            return True
        except (OSError, _GitStepError) as exc:
            logger.warning("cannot publish the merge index in %s: %s", repo, exc)
            return False

    @staticmethod
    def _merged_tree(
        repo: Path, head: str, branch: str, baseline: str | None, theirs: list[str],
    ) -> tuple[str, str] | None:
        """Compute the written tree and NUL-delimited conflict stages apart from main.

        Exit 1 from merge-tree is a usable conflicted result, not permission to
        merge on main. Older Git computes the same record in a disposable detached
        worktree, with hooks and recorded-resolution replay disabled.
        """
        args = ["merge-tree", "--write-tree", "-z"]
        if baseline:
            args += [f"--merge-base={baseline}", *theirs]
        result = _git(*args, head, branch, cwd=repo)
        if result.returncode in (0, 1):
            records = result.stdout.split("\0\0", 1)[0].split("\0")
            if records[0]:
                return records[0], "".join(f"{r}\0" for r in records[1:] if r)
        with tempfile.TemporaryDirectory(prefix="kiss-merge-") as scratch:
            work = Path(scratch) / "work"
            config = [
                "-c", f"core.hooksPath={os.devnull}",
                "-c", "rerere.enabled=false", "-c", "pull.twohead=ort",
            ]
            try:
                result = _git(*config, "worktree", "add", "--detach", str(work), head, cwd=repo)
                if result.returncode:
                    return None
                if baseline:
                    squashed = GitWorktreeOps._squashed_commit(
                        repo, branch, f"{branch}^{{tree}}", baseline,
                    )
                    if squashed is None:
                        return None
                    args = ["cherry-pick", "--no-commit", *theirs, squashed]
                else:
                    args = [
                        "merge", "--squash", "--no-autostash", "--no-verify-signatures", branch,
                    ]
                result = _git(*config, *args, cwd=work)
                stages = _git_step(work, {}, *config, "ls-files", "--unmerged", "-z")
                if result.returncode != 0 and not stages:
                    logger.warning("isolated merge failed: %s", result.stderr.strip())
                    return None
                # Only this disposable checkout is staged. Its conflict-marker
                # files give the written tree even on Git without AUTO_MERGE.
                _git_step(work, {}, *config, "add", "-A")
                return _git_step(work, {}, *config, "write-tree").strip(), stages
            except _GitStepError:
                return None
            finally:
                _git(*config, "worktree", "remove", "--force", str(work), cwd=repo)

    @staticmethod
    def _squashed_commit(repo: Path, branch: str, tree: str, parent: str) -> str | None:
        """Return a synthetic commit that holds *tree* with *parent* as its parent.

        With *branch*'s tree on its baseline: cherry-picking it applies
        the agent's net change (``baseline..branch``) as one three-way
        merge in the old-Git fallback, whatever the branch's history
        (see :meth:`squash_merge_from_baseline`). The commit is
        referenced by nothing and is garbage-collected in due course;
        it is made under a name of its own, so a repository without a
        ``user.name`` fails where it did, at the merge's commit.

        Args:
            repo: Git repo root path.
            branch: The worktree branch, for the commit's message.
            tree: The tree-ish the commit holds.
            parent: The commit-ish it follows.

        Returns:
            The commit's SHA, or ``None`` when ``commit-tree`` failed.
        """
        squashed = _git(
            "-c", "user.name=kiss", "-c", "user.email=kiss@localhost",
            "commit-tree", tree, "-p", parent, "-m", f"kiss: squashed {branch}", cwd=repo,
        )
        if squashed.returncode != 0:
            logger.warning("commit-tree for %s failed: %s", branch, squashed.stderr.strip())
            return None
        return squashed.stdout.strip()

    @staticmethod
    def begin_conflicted_merge(
        repo: Path, branch: str, baseline: str | None, *, onto: str | None = None,
    ) -> list[str] | None:
        """Apply *branch* onto HEAD, leaving conflicts in the tree to resolve.

        The conflict-resolution counterpart of
        :meth:`squash_merge_from_baseline` / :meth:`squash_merge_branch`,
        run after one of those returned :attr:`MergeResult.CONFLICT` and
        took its merge back.  Nothing is committed: the change is
        applied as on the clean path (see :meth:`_apply_branch`), with
        a *baseline* as ONE three-way merge, so the resolver sees a
        single set of conflicts instead of a stopped multi-commit
        sequencer.  What the merge wrote is noted for
        :meth:`abort_conflicted_merge` and the marker check of
        :meth:`finish_conflicted_merge`; a merge that is interrupted
        as it is applied is taken back here (:meth:`_undo_merge`).

        Args:
            repo: Git repo root path, checked out on the target branch.
            branch: The task branch to merge in.
            baseline: The worktree's baseline commit SHA, or ``None`` for
                a legacy worktree.
            onto: The branch the merge is for (see :meth:`squash_merge`);
                ``None`` merges into whatever ``HEAD`` is on.

        Returns:
            The repository-relative paths left unmerged (the resolver's
            work list); an empty list when the merge applied cleanly
            and is staged; ``None`` when nothing was applied: the
            checkout is not on *onto* (the user switched since the
            merge conflicted: on another branch the same merge may
            apply cleanly, and would be committed there), git
            failed for a reason other than conflicts, the merge would
            overwrite ignored files (see :meth:`ignored_collisions`),
            the index holds unmerged entries (the user's own, or a
            merge :meth:`_undo_merge` left in place), or a git
            operation of the user's is under way.
        """
        if GitWorktreeOps._refused_for_ignored_files(repo, branch, baseline):
            return None
        index_before = GitWorktreeOps._index_tree(repo)
        if index_before is None:
            return None
        try:
            head = GitWorktreeOps.head_sha(repo)
            on_branch = GitWorktreeOps.current_branch(repo)
            if onto is not None and on_branch != onto:
                logger.warning(
                    "%s is on %s, not on '%s'; not merging %s",
                    repo, f"'{on_branch}'" if on_branch else "no branch", onto, branch,
                )
                return None
            # The tree git computed, not the one ``AUTO_MERGE`` names: that
            # name stays on an older merge when its lock is held.
            conflicted, written = GitWorktreeOps._apply_branch(repo, branch, baseline, head)
            if written is not None:
                _conflicted_merges[repo] = written, conflicted or [], on_branch
            return conflicted
        except BaseException:
            # No resolver has worked on the merge: a file that is no longer
            # what it wrote is the user's, and ``_undo_merge`` keeps it.
            _conflicted_merges.pop(repo, None)
            GitWorktreeOps._undo_if_applied(repo, branch, index_before)
            raise

    @staticmethod
    def unresolved_paths(repo: Path) -> list[str]:
        """Return the repository-relative paths that are still unmerged."""
        return GitWorktreeOps._diff_name_only(repo, "--diff-filter=U")

    @staticmethod
    def paths_with_conflict_markers(
        repo: Path, paths: list[str], tree: str | None = None,
    ) -> list[str]:
        """Return those of *paths* whose staged content still has conflict markers.

        Only the ``<<<<<<<`` and ``>>>>>>>`` marker lines are checked,
        of the length git wrote them with (:meth:`_marker_sizes`) or
        longer, as those of a nested conflict are.  A bare ``=======``
        line is also a Markdown setext underline, so matching it would
        flag legitimately resolved files.  The paths are literal
        pathspecs, so a name containing pathspec magic cannot break
        the query, and a git failure (:meth:`_grep`) reports every
        path as unresolved: this check guards a branch deletion, so it
        fails closed.

        Args:
            repo: Git repo root path.
            paths: Repository-relative paths to inspect (the files that
                were conflicted).
            tree: The tree to inspect instead of the index: the
                resolution :meth:`finish_conflicted_merge` commits.

        Returns:
            The subset of *paths* with markers left; empty when *paths*
            is empty.
        """
        if not paths:
            return []
        found: list[str] = []
        prefix = f"{tree}:" if tree else ""  # git names a tree's file ``<tree>:<path>``
        try:
            sizes = GitWorktreeOps._marker_sizes(repo, paths)
            by_size: dict[int, list[str]] = {}
            for path in paths:
                by_size.setdefault(sizes.get(path, 7), []).append(path)
            for size, sized in by_size.items():
                marked = GitWorktreeOps._grep(
                    repo, "-l", "-e", f"^(<{{{size},}}|>{{{size},}})( |$)", tree or "--cached",
                    "--", *(f":(literal){p}" for p in sized),
                )
                found += [f.removeprefix(prefix) for f in marked.split("\0") if f]
        except _GitStepError:
            logger.warning(
                "the check for conflict markers failed; treating %s as unresolved", paths,
            )
            return list(paths)
        return found

    @staticmethod
    def _marker_sizes(repo: Path, paths: list[str]) -> dict[str, int]:
        """Return the length of the conflict markers git wrote into each of *paths*.

        Read off the tree the conflicted merge of *repo* wrote
        (:meth:`begin_conflicted_merge` took note of it): the shortest
        length at which a ``<<<`` line, a ``===`` line and a ``>>>``
        line follow one another there, whatever the two sides are
        named (git says ``HEAD``, a merge driver of the user's names
        its temporary files).  The path's ``conflict-marker-size``
        attribute decided that length as git merged; nothing read
        afterwards tells what it said then.  A path without such
        lines, or with no merge noted, is left out: git's default of
        seven is checked there.

        Raises:
            _GitStepError: git failed; its error is logged.
        """
        merge = _conflicted_merges.get(repo)
        if merge is None:
            return {}
        written = merge[0]
        lines = GitWorktreeOps._grep(
            repo, "-a", "-o", "-e", "^(<+|>+)( |$)", "-e", "^=+[[:space:]]*$", written,
            "--", *(f":(literal){p}" for p in paths),
        )
        runs: dict[str, list[str]] = {}
        # ``<tree>:<path>\0<the match>\n`` a line, in the file's order.
        for name, run in re.findall(r"(?s)(.*?)\0(<+|=+|>+)[^\n]*\n", lines):
            runs.setdefault(name.removeprefix(f"{written}:"), []).append(run)
        sizes: dict[str, int] = {}
        for path, found in runs.items():
            for size in sorted({len(run) for run in found if run[0] == "<"}):
                rest = iter(found)  # ``in`` reads on from the run found last
                if all(mark * size in rest for mark in "<=>"):
                    sizes[path] = size
                    break
        return sizes

    @staticmethod
    def _grep(repo: Path, *args: str) -> str:
        """Run ``git grep -z -E`` with *args* and return what it printed, bare of decoration.

        Raises:
            _GitStepError: git failed (any exit code other than the
                0 = matches / 1 = no matches pair); its error is logged.
        """
        result = _git(
            "grep", "--no-color", "--no-line-number", "--no-column", "-z", "-E", *args,
            cwd=repo,
        )
        if result.returncode not in (0, 1):
            logger.warning("git grep failed in %s: %s", repo, result.stderr.strip())
            raise _GitStepError
        return result.stdout

    @staticmethod
    def finish_conflicted_merge(
        repo: Path,
        branch: str,
        conflicted: list[str],
        head_before: str,
        user_prompt: str | None = None,
        task_result: str | None = None,
    ) -> MergeResult:
        """Verify a resolved conflicted merge and commit it.

        Accepts the resolution only when HEAD is still *head_before*,
        on the branch the merge began on, every path is merged, none of
        the originally *conflicted* files still carries a marker in the
        tree that is committed, and the index is non-empty.  Anything
        else is refused: an empty index means the resolver discarded the
        merge, and a moved HEAD means it committed on its own — the
        commit may hold anything (a ``git reset --hard`` followed by an
        unrelated commit reproduces the case), and there is no way to
        prove it holds the merge.  Reporting SUCCESS in either case would
        let the caller delete the only branch that holds the work, so
        this check fails closed and the caller restores *head_before*.

        Args:
            repo: Git repo root path.
            branch: The task branch being merged (for the commit message).
            conflicted: The paths :meth:`begin_conflicted_merge` reported.
            head_before: ``HEAD`` SHA before the conflicted merge began.
            user_prompt: The task prompt for the commit message, or ``None``.
            task_result: The task result summary for the message, or ``None``.

        Returns:
            :attr:`MergeResult.SUCCESS` when committed,
            :attr:`MergeResult.MERGE_FAILED` when the commit itself
            failed, and :attr:`MergeResult.CONFLICT` when the
            resolution is refused.  Unless committed, the merge is
            still applied: the caller takes it back
            (:meth:`abort_conflicted_merge`).
        """
        info = _conflicted_merges.get(repo)
        if info is None:
            return MergeResult.CONFLICT
        written, owned, on_branch = info
        if (
            GitWorktreeOps.head_sha(repo) != head_before
            or GitWorktreeOps.current_branch(repo) != on_branch
        ):
            logger.warning(
                "conflict resolver moved HEAD of %s away from %s; refusing "
                "the merge", repo, head_before,
            )
            return MergeResult.CONFLICT
        if GitWorktreeOps.unresolved_paths(repo):
            return MergeResult.CONFLICT
        if not GitWorktreeOps.has_staged_changes(repo):
            return MergeResult.CONFLICT
        # ``--no-commit`` leaves no sequencer state and the user had
        # none when the merge began (:meth:`operation_in_progress`):
        # one found now is the resolver's (a ``git cherry-pick
        # --continue`` half-way), and ``--quit`` keeps the index.
        _git("cherry-pick", "--quit", cwd=repo)
        try:
            # Resolution owns only the paths the prepared merge changed. A user
            # can independently stage another file while the resolver works.
            staged = GitWorktreeOps._index_entries(
                _git_step(repo, {}, "ls-files", "--stage", "-z"),
            )
            with _own_index(repo, written) as env:
                records = "".join(f"0 {'0' * len(written)}\t{p}\0" for p in owned)
                records += "".join(staged.get(p, "") for p in owned)
                _git_step(repo, env, "update-index", "-z", "--index-info", input=records)
                tree = _git_step(repo, env, "write-tree").strip()
            original = _git_step(repo, {}, "rev-parse", f"{head_before}^{{tree}}").strip()
            if tree == original:
                return MergeResult.CONFLICT
        except _GitStepError:
            return MergeResult.MERGE_FAILED
        # Looked for in the tree that is committed, not in the index: a
        # ``git add`` of the user's may have landed there since it was read.
        if GitWorktreeOps.paths_with_conflict_markers(repo, conflicted, tree):
            return MergeResult.CONFLICT
        if GitWorktreeOps._commit_merge(
            repo, branch, tree, user_prompt=user_prompt, task_result=task_result,
            expected_head=head_before, on_branch=on_branch,
        ):
            _conflicted_merges.pop(repo, None)
            return MergeResult.SUCCESS
        return MergeResult.MERGE_FAILED

    @staticmethod
    def abort_conflicted_merge(repo: Path, before: str, head_before: str) -> bool:
        """Take back a conflicted merge that was not completed, and nothing but the merge.

        With a merge in place, drops any sequencer state (the
        resolver's: the user had none when the merge began, see
        :meth:`operation_in_progress`; with none in place no resolver
        ran, and a sequence is the user's) and puts the branch back on
        *head_before* (undoing any commit the resolver made on its own
        — see :meth:`finish_conflicted_merge`).
        The paths the merge left unmerged (:meth:`begin_conflicted_merge`
        took note of them) then go back to *head_before* whatever they
        hold by now, since the resolver worked there, the paths it
        wrote without a conflict where they still hold what it wrote,
        and the index with them.  Every other file stays as it is,
        tracked or not, and so does a cleanly written path that was
        edited or staged since (:meth:`_head_keeping_changes`): the
        user's editor takes none of the merge's locks, and a file it
        saved during the resolution cannot be told from one the
        resolver left behind.  What stays is logged.  Nothing at all is
        touched once the checkout has left the branch the merge began
        on (a ``git switch`` of the user's), and that branch is put
        back by its own name and the value it was read with, not by a
        reset of ``HEAD``: a switch that lands meanwhile would have
        that reset rewind the other branch.

        Args:
            repo: Git repo root path.
            before: ``status_porcelain`` output captured before
                :meth:`begin_conflicted_merge`.
            head_before: ``HEAD`` SHA captured before it; ``""`` (HEAD
                unreadable) stands for the current HEAD.

        Returns:
            Whether the merge is taken back (also when none is in
            place: :meth:`begin_conflicted_merge` applied nothing, or
            took its own merge back).  When not, the merge stays in
            the files and the index for the user to settle: git
            refused to write (a file changed as it looked, or one
            appeared where the merge had deleted one), or the checkout
            is on another branch.
        """
        merge = _conflicted_merges.pop(repo, None)
        if merge is not None and GitWorktreeOps.current_branch(repo) != merge[2]:
            logger.warning(
                "%s has left the branch its conflicted merge began on; "
                "nothing is taken back", repo,
            )
            return False
        taken_back = True
        if merge is not None:
            _git("cherry-pick", "--quit", cwd=repo)
            written, conflicted, on_branch = merge
            head = head_before or "HEAD"
            ref = f"refs/heads/{on_branch}" if on_branch else "HEAD"
            tip = _git("rev-parse", "--verify", "-q", ref, cwd=repo).stdout.strip()
            put_back = not head_before or tip == head_before or (
                tip and not _git(
                    "update-ref", "--no-deref", ref, head_before, tip, cwd=repo,
                ).returncode
            )
            if not put_back or GitWorktreeOps.current_branch(repo) != on_branch:
                logger.warning(
                    "%s moved as its conflicted merge was taken back; "
                    "nothing more is taken back", repo,
                )
                return False
            moved: tuple[str, str] | None = None
            try:
                # ``git switch`` takes the index lock before it moves ``HEAD``:
                # held from the look at the branch until the files are back, it
                # keeps another checkout's files from being read, and reset, as
                # the resolver's.
                with _locked_index(repo):
                    if GitWorktreeOps.current_branch(repo) == on_branch:
                        now = GitWorktreeOps._tree_with_files(repo, written, conflicted)
                        target = GitWorktreeOps._head_keeping_changes(
                            repo, written, head, conflicted,
                        )
                        if now is not None and target is not None and (
                            GitWorktreeOps._move_written_files(repo, now, target)
                        ):
                            moved = now, target
            except (OSError, _GitStepError) as exc:
                logger.warning("cannot lock the index of %s: %s", repo, exc)
            taken_back = moved is not None and GitWorktreeOps._index_taken_back(repo, *moved)
        kept = GitWorktreeOps.status_porcelain(repo)
        if kept != before:
            logger.warning(
                "the tree of %s differs from the one before the conflicted merge; "
                "nothing more is removed, it may be the user's:\n%s", repo, kept,
            )
        return taken_back

    @staticmethod
    def _head_keeping_changes(
        repo: Path, written: str, head: str, conflicted: list[str],
    ) -> str | None:
        """Return the tree a conflicted merge is taken back to: *head*, but for what changed since.

        Only a path of *conflicted* was the resolver's to settle.  A
        path the merge wrote without a conflict (tree *written*) whose
        file or index entry is no longer what the merge wrote was
        edited or staged since, by the user for all git can tell: it
        keeps the merge's entry in the tree returned, so that a move
        from the merge to that tree leaves the file and its entry alone.

        Returns:
            The id of that tree, or ``None`` when git failed (logged).
        """
        merged = GitWorktreeOps._diff_name_only(repo, "--no-renames", head, written, "--")
        changed = {
            *GitWorktreeOps._diff_name_only(repo, "--no-renames", written, "--"),
            *GitWorktreeOps._diff_name_only(repo, "--cached", "--no-renames", written, "--"),
        }
        kept = [path for path in merged if path in changed and path not in conflicted]
        try:
            with _own_index(repo, head) as env:
                if kept:
                    _git_step(
                        repo, env, "--literal-pathspecs", "reset", "-q", written,
                        "--pathspec-from-file=-", "--pathspec-file-nul", input="\0".join(kept),
                    )
                return _git_step(repo, env, "write-tree").strip()
        except _GitStepError:
            return None

    @staticmethod
    def cleanup_partial(repo: Path, branch: str, wt_dir: Path) -> None:
        """Remove a partially-created worktree and branch (best-effort).

        No explicit ``prune`` is issued: :meth:`remove` already prunes
        on every path that can leave a stale registration behind, and
        a successful ``git worktree remove`` unregisters the worktree
        itself.

        Args:
            repo: Git repo root path.
            branch: The branch name to delete.
            wt_dir: The worktree directory to remove.
        """
        GitWorktreeOps.remove(repo, wt_dir)
        GitWorktreeOps.delete_branch(repo, branch)

    @staticmethod
    def _config_branch_sections(repo: Path) -> set[str]:
        """Return branch names that own a ``branch.<name>.*`` config section.

        Only agent-minted ``kiss/wt-*`` names are reported; the user's
        own branch sections are never touched.

        Args:
            repo: Git repo root path.

        Returns:
            Set of ``kiss/wt-*`` branch names present in git config.
        """
        prefix = "branch."
        result = _git(
            "config", "-z", "--get-regexp", rf"^{prefix}kiss/wt-", cwd=repo,
        )
        if result.returncode != 0:
            # git config exits 1 when the regexp matches nothing.
            return set()
        # ``-z`` emits one NUL-terminated "<key>\n<value>" record per
        # match.  Splitting the raw output on newlines instead would
        # turn a multi-line config value (git stores those verbatim)
        # into bogus extra "branch names".
        names: set[str] = set()
        for record in result.stdout.split("\0"):
            if not record:
                continue
            key = record.split("\n", 1)[0]
            names.add(key[len(prefix):].rpartition(".")[0])
        return names

    @staticmethod
    def _branch_is_expendable(repo: Path, branch: str) -> bool:
        """Whether *branch* holds no work that would be lost by deleting it.

        A worktree branch is expendable once every one of its commits
        is reachable from another ref — i.e. it was merged, or it never
        diverged in the first place.  ``git branch -d`` applies exactly
        this rule but only against HEAD, so ``--merged HEAD`` would
        keep branches that were squash-merged into a different base.
        Checking reachability from *all* other refs is both stricter
        and cheaper than replaying the merge.

        ``--single-worktree`` matters: without it ``--all`` also lists
        the ``HEAD`` of every linked worktree, and a branch that is
        checked out in one (every pool spare, every live task
        worktree) is trivially "reachable" from its own worktree's
        HEAD — so a spare carrying an external commit was reported
        expendable and ``take_spare`` / ``discard_all`` / the reclaim
        pass destroyed that commit (``reset --hard``, ``branch -D``).
        Only the current working tree's HEAD is a genuinely *other*
        ref; the callers' in-use set (built from
        :meth:`registered_worktrees`) and ``_same_path`` guards already
        keep that one out of the question.

        Args:
            repo: Git repo root path.
            branch: Branch name to test.

        Returns:
            True if the branch has no commits unique to it.
        """
        result = _git(
            "rev-list",
            "--count",
            "--max-count=1",
            branch,
            "--not",
            "--single-worktree",
            "--exclude=refs/heads/" + branch,
            "--all",
            cwd=repo,
        )
        if result.returncode != 0:  # pragma: no cover — git failure
            return False
        return result.stdout.strip() == "0"

    @staticmethod
    def sweep_orphaned_state(repo: Path, *, exclude_branches: set[str] | None = None) -> int:
        """Delete leftover ``kiss/wt-*`` branches and config sections.

        A crashed, killed, or refused cleanup leaves three kinds of
        debris behind: a registered worktree whose directory is gone, a
        branch nobody has checked out, and the ``branch.kiss/wt-*.*``
        git config section that names it.  None of it is visible in
        ``git status``, so it accumulates silently — the user only
        notices as a swelling ``git branch`` listing.

        Only debris is removed.  A branch is kept when it is checked
        out by a live worktree (the task may still be running), when
        it holds commits no other ref can reach (unmerged work the user
        could still want), or when a live agent owns it: it is in
        *exclude_branches*, or another process that is still alive
        stamped it (:meth:`_live_peer_owner`).  The last two keep the
        branch of a task that removed its worktree directory and has
        not merged yet (``_finalize_worktree`` runs before
        ``_do_merge``): no worktree lists it for that moment, and
        deleting it turned a task that changed nothing into a bogus
        merge conflict.  Config sections are only purged once their
        branch is gone.

        A fourth kind of debris is a *husk*: a ``kiss_wt-*`` directory
        under ``.kiss-worktrees/`` that git does not know about — a
        finished task's directory re-created by a stray ``mkdir`` or
        by a lingering daemon, or the undeletable remnant of a failed
        removal.  Those are deleted too (:meth:`_remove_husk_dirs`).

        Args:
            repo: Git repo root path.
            exclude_branches: Branches owned by a still-live agent in
                this process, kept whatever their state.

        Returns:
            The number of branches deleted.
        """
        return locked_call(
            repo_lock(repo), GitWorktreeOps._sweep_orphaned_state_locked,
            repo, exclude_branches or set(),
        )

    @staticmethod
    def _sweep_orphaned_state_locked(repo: Path, excluded: set[str]) -> int:
        """:meth:`sweep_orphaned_state`'s body, run under ``repo_lock``."""
        with _reclaim_process_lock(repo):
            GitWorktreeOps.prune(repo)
            registered = GitWorktreeOps.registered_worktrees(repo)
            in_use = {branch for _wt_dir, branch in registered}
            result = _git(
                "for-each-ref",
                "--format=%(refname:short)",
                f"refs/heads/{_WORKTREE_BRANCH_PREFIX}*",
                cwd=repo,
            )
            if result.returncode != 0:
                # A failed enumeration (error, timeout) says nothing about
                # which branches are gone: leave every marker and config
                # section for a pass that can see the refs.
                return 0
            existing = set(result.stdout.split())
            deleted = 0
            for branch in sorted(existing - excluded):
                if branch in in_use:
                    continue
                if not GitWorktreeOps._branch_is_expendable(repo, branch):
                    continue
                if GitWorktreeOps._live_peer_owner(repo, branch) is not None:
                    continue
                # git refuses to delete a branch some worktree has
                # checked out; the in_use guard skips those first so
                # the sweep never logs a warning for a running task.
                # delete_branch removes the branch's config section and
                # marker itself, so a deleted branch stays in ``existing``.
                deleted += int(GitWorktreeOps.delete_branch(repo, branch))
            for name in GitWorktreeOps._config_branch_sections(repo) - existing:
                GitWorktreeOps._remove_branch_config_section(repo, name)
            GitWorktreeOps._sweep_preserve_markers(repo, existing)
            GitWorktreeOps._remove_husk_dirs(repo, registered)
            return deleted

    @staticmethod
    def _remove_husk_dirs(repo: Path, registered_worktrees: list[tuple[Path, str]]) -> None:
        """Delete unregistered ``kiss_wt-*`` directories under ``.kiss-worktrees/``.

        A directory is a husk when git lists no worktree at its path
        AND it carries no ``.git`` link file.  Both conditions are
        required: a registered worktree is live (a running task or a
        pool spare — ``--no-checkout`` spares are registered before
        they are populated), and a ``.git`` link marks a real checkout
        git may still re-register (a detached-HEAD worktree, which
        :meth:`registered_worktrees` skips).  Must be called under
        ``repo_lock`` and :func:`_reclaim_process_lock`, which
        :meth:`create` also holds while ``git worktree add`` writes
        the new directory and its ``.git`` file — so a worktree in the
        making is never mistaken for a husk.

        ``.kiss-worktrees/`` is opened through no link (:func:`_folder`)
        and its entries are looked at and deleted in it: where a link
        is at its name, no husk is looked for.

        Args:
            repo: Git repo root path.
            registered_worktrees: :meth:`registered_worktrees` of *repo*,
                listed by the caller under the same locks.
        """
        root = _below_real(repo, repo / _WORKTREE_SUBDIR)
        registered = {wt_dir.resolve() for wt_dir, _branch in registered_worktrees}
        try:
            with _folder(root) as (folder, at):
                husks = [
                    root / name
                    for name in _names(folder, at)
                    if name.startswith(_WORKTREE_SLUG_PREFIX)
                    and S_ISDIR(_mode(folder, at + name))
                    and (root / name).resolve() not in registered
                    and not _mode(folder, at + os.path.join(name, ".git"))
                ]
        except OSError as exc:  # no such folder; a link at its name
            logger.debug("No worktree husk is looked for in %s: %s", root, exc)
            return
        for husk in husks:
            logger.info("Removing unregistered worktree husk %s", husk)
            GitWorktreeOps._rmtree_reporting_leftovers(husk)

    @staticmethod
    def registered_worktrees(repo: Path) -> list[tuple[Path, str]]:
        """Return ``(wt_dir, branch)`` for every registered worktree.

        Parses ``git worktree list --porcelain -z``.  The main repo entry
        (whose branch name is any user branch, e.g. ``main``) is
        included alongside ``kiss/wt-*`` entries; callers filter by
        the branch-name prefix themselves.

        Detached-HEAD worktrees are skipped because they have no
        branch name to reclaim by.

        Worktree paths are emitted verbatim by git and every attribute
        is NUL-terminated (``-z``; ``_git_text`` keeps the bytes of a
        ``-z`` command as they are), so a path holding a newline or a
        carriage return survives: split on ``"\\n"``, the path of
        ``kiss_wt-a\\rb`` was read as ``kiss_wt-a``, and the reclaim
        handed that OTHER directory to :meth:`remove`, whose ``rmtree``
        fallback deleted it.  The path tail is never stripped either:
        ``strip()`` would silently rewrite a directory whose name ends
        in a space into a different existing path.

        Args:
            repo: Git repo root path.

        Returns:
            List of ``(wt_dir, branch)`` pairs in the order git
            reports them, empty on git failure.
        """
        return [
            (wt_dir, branch)
            for wt_dir, branch in GitWorktreeOps._worktree_records(repo)
            if branch is not None
        ]

    @staticmethod
    def _worktree_records(repo: Path) -> list[tuple[Path, str | None]]:
        """Return ``(wt_dir, branch)`` for every record of ``git worktree list``.

        The first record is the main working tree (the git dir itself
        when the repository keeps it apart from the checkout), every
        later one a linked worktree; *branch* is ``None`` for a
        detached or bare one.  Empty when git cannot list.
        """
        result = _git("worktree", "list", "--porcelain", "-z", cwd=repo)
        if result.returncode != 0:
            return []
        records: list[tuple[Path, str | None]] = []
        for line in result.stdout.split("\0"):
            if line.startswith("worktree "):
                records.append((Path(line[len("worktree "):]), None))
            elif line.startswith("branch refs/heads/") and records:
                records[-1] = records[-1][0], line[len("branch refs/heads/"):]
        return records

    @staticmethod
    def _is_linked_worktree(repo: Path, wt_dir: Path) -> bool:
        """Whether *wt_dir* may be deleted by hand as a worktree of *repo*.

        Git lists it as a linked worktree of *repo* and nothing else
        is checked out there (:meth:`_holds_no_other_checkout`; a
        corrupt one too: its registration outlives its ``.git`` link),
        or lists it nowhere and it is the husk of one
        (:meth:`_remove_husk_dirs`):
        a ``kiss_wt-*`` directory directly under *repo*'s
        ``.kiss-worktrees/`` that has no ``.git``.  Never the main
        working tree, which holds the user's project or its git dir,
        nor a checkout git does not list (a project nested in a
        worktree, whose git dir may be kept apart), nor any directory
        while git cannot list.
        """
        records = GitWorktreeOps._worktree_records(repo)
        for index, (listed, _branch) in enumerate(records):
            if _same_path(wt_dir, listed):
                return index > 0 and GitWorktreeOps._holds_no_other_checkout(repo, wt_dir)
        return (
            bool(records)
            and GitWorktreeOps._is_made_here(repo, wt_dir)
            and not os.path.lexists(wt_dir / ".git")
        )

    @staticmethod
    def _is_made_here(repo: Path, wt_dir: Path) -> bool:
        """Whether *wt_dir* is where a worktree of *repo* is made: ``.kiss-worktrees/kiss_wt-*``.

        By its names below the real folder of *repo* (:func:`_below_real`):
        a link at ``.kiss-worktrees`` makes no folder elsewhere one of them.
        """
        made = _below_real(repo, repo / _WORKTREE_SUBDIR)
        return wt_dir.name.startswith(_WORKTREE_SLUG_PREFIX) and (
            _below_real(repo, wt_dir).parent == made
        )

    @staticmethod
    def _holds_no_other_checkout(repo: Path, wt_dir: Path) -> bool:
        """Whether the ``.git`` of *wt_dir*, a linked worktree git lists for *repo*, is its own.

        A registration outlives its directory: a worktree moved aside by
        hand leaves its path, still listed, to another project.  No
        ``.git`` or an empty directory is the corrupt worktree, where a
        worktree of *repo* is made (:meth:`_is_made_here`): elsewhere
        the registration alone, a file of the git dir that a program
        at work in the repository can write, says nothing of the
        folder it names.  A file
        is its link when it names an entry of *repo*'s ``worktrees/``
        whose ``gitdir`` names the file back.  A git dir, the link of
        another repository and one that cannot be read are not.  Both
        files are read through no link (:func:`_path_in`), the entry
        where git says *repo* keeps it: an entry that is a link
        elsewhere vouches for nothing.
        """
        dot_git = wt_dir / ".git"
        if not os.path.lexists(dot_git):
            return GitWorktreeOps._is_made_here(repo, wt_dir)
        try:
            if dot_git.is_dir():
                empty = not dot_git.is_symlink() and not any(dot_git.iterdir())
                return empty and GitWorktreeOps._is_made_here(repo, wt_dir)
        except OSError:  # a directory that cannot be listed
            return False
        pointer = _path_in(dot_git) or ""
        common = _git_common_dir(repo)
        if not pointer.startswith("gitdir: ") or common is None:
            return False
        admin = wt_dir / pointer.removeprefix("gitdir: ")
        entry = common / "worktrees" / admin.name
        back = _path_in(entry / "gitdir")
        return back is not None and _same_path(admin, entry) and _same_path(entry / back, dot_git)

    @staticmethod
    def reclaim_orphaned_worktrees(
        repo: Path,
        *,
        exclude_branches: set[str] | None = None,
    ) -> int:
        """Auto-commit and squash-merge orphan ``kiss/wt-*`` worktrees.

        A Sorcar process that is killed / crashes / OOMs / reboots
        while a worktree task is pending leaves its worktree
        registered on disk with dirty uncommitted work.  No in-memory
        ``self._wt`` state survives the restart, so no future
        ``_release_worktree`` call ever runs — the work stays
        stranded, invisible to :meth:`sweep_orphaned_state` (which
        reaps plumbing debris only, never real work).

        This reclaims each such worktree: it stages and commits any
        dirty state under a generic ``"kiss: reclaim orphan
        worktree"`` message, then squash-merges the branch into its
        saved ``original_branch`` (from :meth:`load_original_branch`)
        using the saved baseline commit (from
        :meth:`load_baseline_commit`) when present, then removes the
        worktree and deletes its branch.

        Safety rules — a worktree is left completely untouched when
        ANY of the following holds, so no work is ever destroyed:

        * The branch is in *exclude_branches* (caller's live-agent
          set — e.g. the current task's own worktree).
        * The saved ``kiss-owner-pid`` names a process other than this
          one that is still alive (a daemon's or CLI run's live task
          worktree or pooled spare); this is tested before every
          destructive branch below, including the spare discard.
        * The saved original branch no longer exists in the repo.  (A
          MISSING ``kiss-original`` config — a legacy worktree — is
          not a reason to skip: the main tree's current branch is used
          as the merge target, guarded by the rules below.)
        * The main tree's current branch differs from the saved
          original branch (reclaim never checks out for the user).
        * The main tree's current HEAD is detached.
        * ``git status --porcelain`` in the main tree reports dirty
          state (a reclaim now would silently include the user's
          uncommitted edits in the squash-merge commit).
        * The auto-commit inside the worktree is rejected (e.g. a
          pre-commit hook).
        * The squash-merge returns anything other than
          :attr:`MergeResult.SUCCESS` (conflict, cherry-pick failure).
          A content conflict (confirmed by
          :meth:`merge_has_content_conflict`) also writes the
          preserve-for-review marker, so later passes skip the
          worktree instead of re-running the same failing merge.

        Args:
            repo: Git repo root path.
            exclude_branches: Branches known to be owned by a still-
                live agent in this process; they must not be
                reclaimed.  ``None`` treats every registered
                ``kiss/wt-*`` worktree as reclaimable.

        Returns:
            Number of worktrees successfully reclaimed (merged and
            removed — or, for never-consumed pool spares, simply
            removed).
        """
        return locked_call(
            repo_lock(repo), GitWorktreeOps._reclaim_orphaned_worktrees_locked,
            repo, exclude_branches or set(),
        )

    @staticmethod
    def _reclaim_orphaned_worktrees_locked(repo: Path, excluded: set[str]) -> int:
        """:meth:`reclaim_orphaned_worktrees`'s body, run under ``repo_lock``."""
        reclaimed = 0
        with _reclaim_process_lock(repo):
            # ``.kiss-worktrees/`` under the main tree would otherwise
            # show up as an untracked directory in ``git status`` and
            # trip the "main tree is dirty" guard below.  ``ensure_
            # excluded`` writes it to ``.git/info/exclude`` (never a
            # tracked file) idempotently, so a reclaim can be called
            # standalone (without the ``ensure_excluded`` that
            # ``_try_setup_worktree`` normally runs just before it).
            GitWorktreeOps.prepare_repo(repo)
            GitWorktreeOps.prune(repo)
            current = GitWorktreeOps.current_branch(repo)
            if current is None:
                return 0
            if GitWorktreeOps.has_uncommitted_changes(repo):
                logger.info(
                    "Skipping orphan-worktree reclaim in %s: main "
                    "tree is dirty",
                    repo,
                )
                return 0
            # Read once, before anything is committed or merged: a setting
            # that could not be read is not one that is missing.
            settings = GitWorktreeOps._task_settings(repo)
            if settings is None:
                return 0
            # ``git worktree list`` reports the main working tree first:
            # never an agent worktree, whatever its branch is called.
            for wt_dir, branch in GitWorktreeOps._worktree_records(repo)[1:]:
                if branch is None or not branch.startswith(_WORKTREE_BRANCH_PREFIX):
                    continue
                if _same_path(wt_dir, repo):
                    # Nor is the checkout this runs in, a linked one
                    # that merely sits on a branch carrying the agent
                    # prefix (e.g. a machine provisioned by
                    # ./sorcar-cloud from a worktree): reclaiming it
                    # would delete the project directory.
                    continue
                if branch in excluded:
                    continue
                if not wt_dir.exists():  # pragma: no cover — prune above
                    # ``prune`` at the top of this block already
                    # dropped registrations whose directory is gone,
                    # so this branch is only reachable on an rm-vs-
                    # iteration race with an external process.
                    continue
                claims = settings.get(branch, {})
                owner_pid = GitWorktreeOps._live_peer_owner(repo, branch, claims)
                if owner_pid is not None:
                    # Another Sorcar process (daemon vs. CLI) owns this
                    # worktree and is still alive: its task may be
                    # running right now — or its pool is holding this
                    # spare for the next task — and this process's
                    # exclusion set cannot see either.  Reclaiming
                    # would auto-commit, merge, and delete (or, for a
                    # spare, simply delete) a LIVE worktree under its
                    # owner.  Checked BEFORE the spare-marker branch,
                    # which destroys unconditionally.  Our own pid is
                    # exempt: within this process the exclusion set is
                    # authoritative for live tasks and spares, and
                    # ``load_preserve_marker`` below also honours the
                    # process-local claims of kept worktrees whose
                    # marker write failed.
                    logger.info(
                        "Skipping orphan-worktree reclaim of %s: "
                        "owning process %d is still alive",
                        wt_dir, owner_pid,
                    )
                    continue
                preserved = GitWorktreeOps.load_preserve_marker(repo, branch, claims)
                if preserved is not False:
                    # The user (or the failed-task preserve path)
                    # deliberately parked this worktree for manual
                    # review; publishing its work here would violate
                    # the "never silently merge unverified work"
                    # contract.  A marker that cannot be looked at is
                    # not one that is missing.  Checked before the
                    # spare-marker branch, which deletes: a stale
                    # spare flag does not outrank the marker.
                    logger.info(
                        "Skipping orphan-worktree reclaim of %s: branch '%s' %s",
                        wt_dir, branch,
                        "is marked preserve-for-review" if preserved
                        else "may be marked preserve-for-review: its marker cannot be read",
                    )
                    continue
                if GitWorktreeOps.load_spare_marker(repo, branch, claims):
                    # A pool spare of an older release (never given
                    # to a task) is contentless plumbing:
                    # discard it, never merge.  Its branch snapshots
                    # whatever branch was checked out at refill time,
                    # so the no-config merge fallback below would
                    # squash that snapshot into the CURRENT branch
                    # even after the user switched branches.
                    if GitWorktreeOps.spare_has_content(repo, branch, wt_dir):
                        # A spare is never written to, so content here
                        # means something external happened; preserve
                        # rather than destroy.
                        logger.warning(
                            "Orphan spare worktree %s (branch '%s') "
                            "has unexpected content; preserving",
                            wt_dir, branch,
                        )
                        continue
                    GitWorktreeOps.cleanup_partial(repo, branch, wt_dir)
                    reclaimed += 1
                    continue
                original_branch = GitWorktreeOps.load_original_branch(
                    repo, branch, claims,
                )
                if not original_branch:
                    # Legacy worktree without the kiss-original
                    # config (created before that config landed, or
                    # a save that failed silently).  Fall back to
                    # the current branch of the main tree — that is
                    # what the user is on right now, so it is the
                    # branch a fresh task would merge into anyway.
                    # The dirty-main and current-branch guards below
                    # still protect against clobbering user state.
                    logger.warning(
                        "Orphan worktree %s (branch '%s') has no "
                        "kiss-original config; falling back to the "
                        "current branch '%s' of the main tree",
                        wt_dir, branch, current,
                    )
                    original_branch = current
                if not GitWorktreeOps.branch_exists(repo, original_branch):
                    logger.warning(
                        "Cannot reclaim orphan worktree %s: original "
                        "branch '%s' no longer exists; preserving",
                        wt_dir, original_branch,
                    )
                    continue
                if original_branch != current:
                    logger.info(
                        "Skipping orphan-worktree reclaim of %s: "
                        "main tree is on '%s' but the worktree "
                        "targets '%s'",
                        wt_dir, current, original_branch,
                    )
                    continue
                # Test hook (no-op in production): widens the window
                # between the guards above and the commit/merge/cleanup
                # mutations below so the cross-process reclaim race is
                # deterministic under KISS_RACE_DELAY.
                _race_delay()
                if GitWorktreeOps.has_uncommitted_changes(wt_dir):
                    # ``commit_all`` stages first; an extra
                    # ``stage_all`` here would run a second full
                    # ``git add -A`` index scan and widen the window
                    # in which a late-arriving file is staged.
                    GitWorktreeOps.commit_all(
                        wt_dir, "kiss: reclaim orphan worktree",
                    )
                    if GitWorktreeOps.has_uncommitted_changes(wt_dir):
                        logger.warning(
                            "Cannot reclaim orphan worktree %s: "
                            "auto-commit failed (a pre-commit hook "
                            "may have rejected it); preserving",
                            wt_dir,
                        )
                        continue
                baseline = GitWorktreeOps.load_baseline_commit(repo, branch, claims)
                result = GitWorktreeOps.squash_merge(
                    repo, branch, baseline,
                    task_result="Auto-merged by orphan-worktree reclaim", onto=original_branch,
                )
                if result != MergeResult.SUCCESS:
                    logger.warning(
                        "Reclaim of orphan worktree %s: squash "
                        "merge into '%s' returned %s; preserving",
                        wt_dir, original_branch, result.value,
                    )
                    if (
                        result == MergeResult.CONFLICT
                        and GitWorktreeOps.merge_has_content_conflict(
                            repo, branch, baseline,
                        )
                    ):
                        # A content conflict needs a human; retrying
                        # it on every later pass (each task start and
                        # pool refill) only repeats a multi-second
                        # failing merge.  Park the worktree for manual
                        # review so the preserve check above skips it
                        # from now on.  CONFLICT also covers failed git
                        # commands (a held index.lock), so the content
                        # conflict is re-checked; those failures and
                        # MERGE_FAILED (the merge applied but its
                        # commit was rejected) may be transient and
                        # are retried.
                        GitWorktreeOps.save_preserve_marker(repo, branch)
                    continue
                GitWorktreeOps.cleanup_partial(repo, branch, wt_dir)
                reclaimed += 1
        return reclaimed


MergeConflictResolver = Callable[[Any, GitWorktree, str | None, str | None], MergeResult]
"""``(agent, wt, user_prompt, task_result) -> MergeResult``: completes a
conflicted merge of ``wt.branch`` into the clean, checked-out original
branch (see :meth:`SorcarAgent._do_merge`)."""


class _WorktreeCleanupOutcome(enum.Enum):
    """Outcome of :meth:`SorcarAgent._commit_and_clean_worktree`."""

    COMMITTED_AND_REMOVED = "committed_and_removed"
    PRESERVED_COMMIT_FAILED = "preserved_commit_failed"
    # Everything is committed, but git refused to remove the directory
    # (a locked worktree).
    PRESERVED_REMOVAL_REFUSED = "preserved_removal_refused"


_PRECOMMIT_FIX_LINES = (
    "    # fix pre-commit issues, then:\n"
    "    git commit --no-verify\n"
)


def inside_kiss_worktree(path: Path | str) -> bool:
    """Whether *path* lies inside a ``<repo>/.kiss-worktrees/kiss_wt-*`` worktree.

    Args:
        path: A filesystem path (need not exist).

    Returns:
        True when a worktree segment is part of the path.
    """
    return _worktree_parts(str(path))[1] >= 0


def _path_inside(path: Path, root: Path) -> Path | None:
    """*path* relative to *root*, or ``None`` when it is not under *root*.

    Args:
        path: A resolved absolute path.
        root: A directory, resolved here.
    """
    try:
        return path.relative_to(root.resolve())
    except ValueError:
        return None


def _repo_key(wt: GitWorktree) -> Path:
    """The key of *wt* in ``SorcarAgent._wts``: its resolved repository root."""
    return Path(wt.repo_root or ".").resolve()


def _manual_merge_cmd(wt: GitWorktree) -> str:
    """Return the correct manual merge command for a worktree.

    When a baseline commit exists, the command applies the agent's net
    change (``baseline..branch``) exactly as the auto-merge does: ONE
    ``cherry-pick --no-commit`` of a synthetic commit holding the
    branch's tree with the baseline as parent (see
    :meth:`GitWorktreeOps._squashed_commit`), created inline by
    ``git commit-tree``.  Replaying the range commit by commit would
    refuse a merge commit on the branch (``no -m option``), and
    ``git merge --squash`` would incorrectly include the baseline's
    dirty-state snapshot.

    Args:
        wt: The worktree state.

    Returns:
        A shell command string for manual merge.
    """
    if wt.baseline_commit:
        squashed = (
            f"git commit-tree {shlex.quote(wt.branch + '^{tree}')}"
            f" -p {shlex.quote(wt.baseline_commit)}"
            f" -m {shlex.quote(f'kiss: squashed {wt.branch}')}"
        )
        return f'git cherry-pick --no-commit "$({squashed})"'
    return f"git merge --squash {shlex.quote(wt.branch)}"


def _merge_fix_steps(wt: GitWorktree, fix_lines: str) -> str:
    """Return the shell command block for manually completing a failed merge.

    Args:
        wt: The worktree state.
        fix_lines: Result-specific middle lines (conflict resolution or
            pre-commit fix steps), each ending in a newline.

    The final step uses ``git branch -D`` (force): a squash-merge /
    cherry-pick resolution never records the task branch as an
    ancestor of the original branch, so ``git branch -d`` would
    always refuse with "the branch ... is not fully merged".

    Returns:
        The indented multi-line command block (no trailing newline).
    """
    return (
        f"    cd {shlex.quote(str(wt.repo_root))}\n"
        f"    git checkout {shlex.quote(wt.original_branch or '')}\n"
        f"    {_manual_merge_cmd(wt)}\n"
        + fix_lines
        + f"    git branch -D {shlex.quote(wt.branch)}"
    )
