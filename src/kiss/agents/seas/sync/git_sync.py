# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The git steps behind ``/sync``: commit, fetch a remote branch, merge it, push.

:func:`sync` is the ``git_sync`` tool of
:mod:`kiss.agents.seas.sync.sync_sea`.  It runs the sequence a "commit,
pull, merge and push" prompt used to make the chat agent type by hand,
deterministically and in one call:

1. ``git add -A`` and ``git commit`` when the working tree has
   uncommitted changes (edited, deleted or new files that are not
   ignored), so they ride along on the current branch instead of
   staying behind on one machine and blocking the merge of a file the
   remote changed too; the message names their number and the host
   (:func:`commit_message`);
2. ``git fetch <remote> +refs/heads/<branch>:refs/remotes/<remote>/<branch>``
   for the ref to merge (``origin/main`` by default; the explicit
   refspec updates the tracking ref also in a single-branch clone);
3. ``git merge --no-edit`` of the commit fetched when the current
   branch is behind it (a fast-forward when it has no commits of its
   own), unless it would write over an ignored file of this checkout
   (:func:`_ignored_in_the_way`);
4. ``git push <remote> <commit>:refs/heads/<branch>`` — the commit the
   merge left the current branch at, to the remote branch of the same
   name.

A merge that stops on conflicts is left in progress and reported with
the conflicted files, so the agent can resolve them, ``git add`` and
``git commit --no-edit``, then call the tool again (which fetches,
finds nothing new, and pushes).  A push the remote rejects because the
branch moved there in the meantime is retried, after merging the
remote's copy of the branch, up to :data:`PUSH_ATTEMPTS` rounds;
nothing is ever forced.

Every step runs at the top of the checkout, whichever of its folders
the sync was called in.  The two local steps, the commit and the merge,
each hold the locks the other writers of the repository take
(:func:`_writing`); the fetch and the push, which wait on the network,
hold none.  Once the task or the tool call was stopped, no git command
starts and the one running is killed (:func:`_git`).

A sync sent to another machine names the repository by its remote URL
rather than by a path: the checkout lives wherever that machine keeps
it (``/home/me/kiss`` on a Linux box, ``/Users/me/work/kiss`` on a
Mac).  :func:`remote_url` (the ``remote_url`` tool) is how the agent
learns that URL from its own checkout before the first machine is
synced, without the credentials the remote's URL may carry.  With a
*url*, :func:`sync` checks that the checkout it was pointed at (the
machine's working directory) is a clone of that repository and, when
it is not, syncs the clone among the directories the machine's daemon
has opened (:func:`locate_checkout`) instead.

A caller that syncs several checkouts of one repository in turn asks
the remote where the branches of a sync are (:func:`remote_tips`) to
tell whether one of them pushed after another was synced.
"""

from __future__ import annotations

import functools
import os
import re
import socket
import stat
import subprocess
import urllib.parse
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

from kiss.agents.sorcar.git_worktree import (
    GitWorktreeOps,
    _git_text,
    _guarded,
    _reclaim_process_lock,
    repo_lock,
)
from kiss.core import stop_signal, tool_interrupt
from kiss.core.kiss_error import KISSError
from kiss.core.locked import ACQUIRE_SLICE_SECONDS, LockTimeoutError, locked_call
from kiss.core.processes import child_environ, run_process_group

PUSH_ATTEMPTS = 3
"""How many fetch → merge → push rounds a push race (the remote moved again) gets."""

GIT_TIMEOUT_SECONDS = 300.0
"""Seconds one git command (a fetch or push over the network) may take."""

_REJECTED_PUSH_HINTS = ("fetch first", "non-fast-forward", "cannot lock ref")
"""Fragments of ``git push`` stderr that mean the remote moved since the fetch."""

_CONFLICT_MARKER_PATTERN = r"^(<<<<<<< |>>>>>>> )"
"""The ``git grep -E`` pattern for conflict markers; ``=======`` alone is an RST underline."""

LISTED_FILES = 20
"""How many of the committed files the report names before ``... and N more``."""


def _printable(report: str) -> str:
    """Return *report* as the agent can be sent it, the bytes of a name that are not text escaped.

    Git's output keeps a byte that is not UTF-8 as a lone surrogate
    (:func:`_git`), which names the file to git and to the file system
    but is not text a model request or the task history can hold: it is
    written the way Python writes it, ``\\udcff`` for the byte ``ff``.
    """
    return report.encode("utf-8", "backslashreplace").decode("utf-8")


class GitSyncError(Exception):
    """A step of :func:`sync` failed; the message is the report for the agent."""

    def __init__(self, report: str) -> None:
        super().__init__(_printable(report))


def _raise_if_stopped(what: str) -> None:
    """Raise when the task, or the tool call the sync runs in, was stopped.

    Args:
        what: What the Stop kept from happening, for the report.

    Raises:
        ToolCallInterrupted: When the Stop of the tool call itself was pressed.
        GitSyncError: When the task was stopped.
    """
    interrupt = tool_interrupt.current_tool_interrupt_event()
    if stop_signal.stop_requested() or (interrupt is not None and interrupt.is_set()):
        tool_interrupt.raise_if_interrupted()
        raise GitSyncError(f"{what}: the sync was stopped.")


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run ``git *args`` in *repo* and return the completed process (never raises on exit code).

    Git runs in a process group of its own
    (:func:`kiss.core.processes.run_process_group`): at
    :data:`GIT_TIMEOUT_SECONDS`, or once the task or the tool call was
    stopped, it is ended together with the hook or transport it
    started, ``SIGTERM`` first: git then removes the lock files it
    holds (``index.lock``), which a killed ``git add`` left behind for
    every later command to fail on.  The output is read as every git
    of the daemon is (:func:`kiss.agents.sorcar.git_worktree._git_text`):
    UTF-8, which is how git writes paths and messages on every
    platform, a byte that is not kept as a surrogate escape, and the
    names of a ``-z`` or ``rev-parse`` command left byte for byte (a
    carriage return in one is not a line end), so that a name read
    here names the same file to the next command.
    Like every git the daemon starts, it asks who else can write the
    checkout (:func:`kiss.agents.sorcar.git_worktree._guarded`): on a
    machine with guests, a checkout that another user can write gets
    none of its hooks or filters run, and no fetch or push.

    Raises:
        GitSyncError: When git cannot be run at all (not installed, a
            command exceeded :data:`GIT_TIMEOUT_SECONDS`, one that is
            not run where another user can write, or an argument no
            command can be given: a NUL byte in a name), or the task
            was stopped before the command started or while it ran.
        ToolCallInterrupted: When the Stop of the tool call itself was
            pressed before the command started or while it ran.
    """
    command = f"git {' '.join(args)}"
    _raise_if_stopped(f"{command} was not run")
    try:
        argv = ["git", "-C", str(repo), *args]
        # As before, with this process's environment, unless the guard has an answer.
        argv, env = _guarded(argv, repo, child_environ(), None) or (argv, None)
        proc = run_process_group(
            argv,
            GIT_TIMEOUT_SECONDS,
            env=env,
            between_slices=functools.partial(_raise_if_stopped, f"{command} was killed"),
            graceful=True,
            text=False,
        )
    except (subprocess.TimeoutExpired, OSError, ValueError) as exc:
        raise GitSyncError(f"{command} could not run: {exc}") from exc
    verbatim = "-z" in args or args[:1] == ("rev-parse",)
    return subprocess.CompletedProcess(
        argv, proc.returncode, _git_text(proc.stdout, verbatim), _git_text(proc.stderr, verbatim)
    )


def _stdout(repo: Path, *args: str, ok: tuple[int, ...] = (0,)) -> str:
    """Return the stdout of ``git *args`` as printed; raise :class:`GitSyncError` on failure.

    A failure is an exit code not in *ok*.
    """
    proc = _git(repo, *args)
    if proc.returncode not in ok:
        raise GitSyncError(f"git {' '.join(args)} failed:\n{(proc.stderr or proc.stdout).strip()}")
    return proc.stdout


def _output(repo: Path, *args: str) -> str:
    """Return the stripped stdout of ``git *args``; raise :class:`GitSyncError` on failure."""
    return _stdout(repo, *args).strip()


def _paths(repo: Path, command: str, *args: str, ok: tuple[int, ...] = (0,)) -> list[str]:
    """Return the paths ``git <command> -z *args`` prints: NUL-separated, never quoted.

    Raises:
        GitSyncError: When the command fails (an exit code not in *ok*):
            a ``git status`` that could not run is not a clean tree.
    """
    return [name for name in _stdout(repo, command, "-z", *args, ok=ok).split("\0") if name]


def _writing[T](top: Path, step: Callable[..., T], *args: Any) -> T:
    """Run ``step(*args)``, a local step of the sync, holding the locks of the repository at *top*.

    The two locks every writer of a repository's main tree takes for its
    whole transaction (:func:`kiss.agents.sorcar.git_worktree.repo_lock`,
    then the cross-process one): another sync of the checkout, a task's
    merge or an auto-commit cannot run between a step's checks and its
    ``git add`` or ``git merge``.  The first lock is waited for in
    slices (:func:`kiss.core.locked.locked_call`), between which a Stop
    ends the wait: a writer may keep the checkout for minutes.  So it
    does between two probes of the second lock, which another process
    may keep as long.

    Raises:
        GitSyncError: When another process keeps the repository's lock,
            or the task was stopped while a writer held the checkout.
        ToolCallInterrupted: When the tool call was stopped meanwhile.
    """
    lock = repo_lock(top)
    try:
        while True:
            try:
                done: T = locked_call(
                    lock,
                    _under_process_lock,
                    top,
                    step,
                    *args,
                    acquire_timeout=ACQUIRE_SLICE_SECONDS,
                )
                return done
            except LockTimeoutError:
                _raise_if_stopped(f"The checkout {top} is in use by another writer")
    except KISSError as exc:
        raise GitSyncError(f"The checkout {top} is in use: {exc}") from exc


def _under_process_lock[T](top: Path, step: Callable[..., T], *args: Any) -> T:
    """Run ``step(*args)`` holding the cross-process lock of the repository at *top*."""
    waiting = f"The checkout {top} is in use by another process"
    with _reclaim_process_lock(top, functools.partial(_raise_if_stopped, waiting)):
        return step(*args)


def _split_ref(ref: str) -> tuple[str, str]:
    """Split ``<remote>/<branch>`` into its two parts."""
    remote, slash, branch = ref.strip().partition("/")
    if not slash or not remote or not branch:
        raise GitSyncError(f"the ref to merge must be <remote>/<branch>, not {ref!r}")
    return remote, branch


def commit_message(count: int, branch: str, host: str) -> str:
    """Return the message of the commit that gathers *count* uncommitted changes.

    It names the branch and the machine (``socket.gethostname()``) so
    the history shows where a change was left behind: ``sync: commit 3
    uncommitted change(s) on main (my-laptop)``.
    """
    return f"sync: commit {count} uncommitted change(s) on {branch} ({host})"


def _listed(names: list[str]) -> str:
    """Return *names* joined for a report line, at most :data:`LISTED_FILES` of them."""
    shown = ", ".join(names[:LISTED_FILES])
    rest = len(names) - LISTED_FILES
    return f"{shown} ... and {rest} more" if rest > 0 else shown


def _status_paths(top: Path) -> list[str]:
    """Return the paths ``git status`` shows as changed or untracked in the whole tree.

    ``--untracked-files=all`` names every new file, whatever
    ``status.showUntrackedFiles`` is set to; a rename's second record
    (the old name) is skipped.
    """
    records = _paths(top, "status", "--porcelain", "--untracked-files=all")
    paths: list[str] = []
    skip = False
    for record in records:
        if skip:
            skip = False
            continue
        paths.append(record[3:])
        skip = "R" in record[:2] or "C" in record[:2]
    return paths


def _commit_changes(top: Path, branch: str) -> str | None:
    """Commit the uncommitted changes of the checkout whose top-level directory is *top*.

    Every change ``git status`` shows is committed on *branch* with
    ``git add -A``: edited, deleted and renamed tracked files and new
    files that are not ignored (what the task-worktree merge commits
    too).  Run at the top so that the ``git diff`` checks cover the
    whole tree like ``status`` and ``add -A`` do, whatever
    ``diff.relative`` says.  Returns the report line (a second line
    names the changes ``git add -A`` could not stage, edits inside a
    submodule, which stay as they are), or ``None`` when the tree is
    clean.

    Raises:
        GitSyncError: When the tree has unmerged paths (a conflict left
            from an earlier merge or a failed stash pop: ``git add -A``
            would mark them resolved, markers and all), or when ``git
            commit`` fails (no committer identity, a pre-commit hook).
    """
    unmerged = _paths(top, "diff", "--name-only", "--diff-filter=U")
    if unmerged:
        raise GitSyncError(
            f"{len(unmerged)} unmerged path(s) in the working tree, left from an earlier "
            "merge: " + _listed(unmerged) + "\nResolve them, `git add` the files and "
            "`git commit`, then call git_sync again."
        )
    if not _status_paths(top):
        return None
    _output(top, "add", "-A")
    staged = _paths(top, "diff", "--cached", "--name-only")
    line = ""
    if staged:
        _output(top, "commit", "-q", "-m", commit_message(len(staged), branch, _hostname()))
        sha = _output(top, "rev-parse", "HEAD")[:12]
        line = f"Committed {len(staged)} uncommitted change(s) on {branch} as {sha}: "
        line += _listed(staged)
    left = _status_paths(top)
    if left:
        note = (
            f"{len(left)} change(s) `git add -A` cannot stage from this checkout (edits "
            f"inside a submodule?), left as they are: {_listed(left)}"
        )
        line = f"{line}\n{note}" if line else note
    return line or None


def _toplevel(path: Path) -> str:
    """Return the top-level directory of the checkout at *path*, as git prints it.

    Only git's final newline is removed, not whitespace a directory name
    may end in: the commit step runs there (:func:`_commit_changes`).

    Raises:
        GitSyncError: When *path* is not inside a git checkout.
    """
    return _stdout(path, "rev-parse", "--show-toplevel").removesuffix("\n")


def _hostname() -> str:
    """Return this machine's host name for :func:`commit_message` (``unknown`` when it has none)."""
    try:
        return socket.gethostname() or "unknown"
    except OSError:
        return "unknown"


def _in_the_place_of(repo: Path, name: str) -> str | None:
    """Return what the checkout *repo* holds where a file *name* would be written, if anything.

    *name* itself when something is there (a directory goes with all its
    files), else the file that is where one of the directories above
    *name* would be; ``None`` when the place is free.
    """
    path = PurePosixPath(name)
    for held in (*reversed(path.parents[:-1]), path):
        try:
            mode = os.lstat(repo / held).st_mode
        except OSError:
            return None
        if not stat.S_ISDIR(mode):
            return str(held)
    return name


def _merged_tree(repo: Path, ref: str, tip: str) -> str:
    """Return the tree that merging the commit *tip* into ``HEAD`` leaves in the working tree.

    *tip* itself for a fast-forward.  Else the tree git writes for the
    merge of the two heads, computed apart from the checkout
    (:meth:`kiss.agents.sorcar.git_worktree.GitWorktreeOps._merged_tree`):
    every file where the merge puts it, the files it stops on included.
    That is not always where the other side has it: a file added there
    to a directory that was renamed here goes to the renamed directory
    (``merge.directoryRenames``), as a conflict or at once.

    Raises:
        GitSyncError: When git cannot compute the merge (two histories
            without a common commit).
    """
    if _git(repo, "merge-base", "--is-ancestor", "HEAD", tip).returncode == 0:
        return tip
    merged = GitWorktreeOps._merged_tree(repo, "HEAD", tip, None, [])
    if merged is None:
        raise GitSyncError(
            f"git could not work out what merging {ref} writes to this checkout (the two "
            "histories may have no commit in common). Nothing was merged. Merge it by hand "
            f"(`git merge {ref}`), then call git_sync again."
        )
    return merged[0]


def _ignored_in_the_way(repo: Path, merged: str) -> list[str]:
    """Return the ignored files of the checkout *repo* that a merge leaving *merged* would replace.

    ``git merge`` writes a file over an ignored file in its place
    without a word (``--no-overwrite-ignore`` stops a fast-forward
    only).  The files in question are the ones of the tree *merged*
    (:func:`_merged_tree`) that ``HEAD`` does not have; in their place
    is a file of that name, the files of a directory of that name, or a
    file named like a directory above (:func:`_in_the_place_of`).
    """
    added = _paths(repo, "diff", "--name-only", "--no-renames", "--diff-filter=A", "HEAD", merged)
    places = (_in_the_place_of(repo, name) for name in added)
    local = sorted({f":(literal){place}" for place in places if place is not None})
    if not local:
        return []
    return _paths(repo, "ls-files", "--others", "--ignored", "--exclude-standard", "--", *local)


def _merge(repo: Path, ref: str, tip: str, branch: str, report: list[str]) -> str:
    """Merge the commit *tip* into *branch*, the current one of the checkout whose top is *repo*.

    Args:
        repo: The top-level directory of the checkout.
        ref: The ``<remote>/<branch>`` *tip* was fetched as, as the
            report and the merge commit show it.
        tip: The commit to merge.  The commit and not a name for it:
            what was checked for ignored files is what is merged,
            whatever a fetch makes of the tracking ref meanwhile.
        branch: The current branch.
        report: The report lines so far; the merge's line is appended.

    Returns:
        The commit the merge left *branch* at.  The report line and its
        check for conflict markers are about that commit, whatever a
        hook of the merge has made of ``HEAD`` and the working tree
        since.

    Raises:
        GitSyncError: The merge stopped on conflicts (left in progress,
            the conflicted files listed) or did not start (for example an
            ignored file would be overwritten).
    """
    ignored = _ignored_in_the_way(repo, _merged_tree(repo, ref, tip))
    if ignored:
        raise GitSyncError(
            f"Merging {ref} would overwrite {len(ignored)} ignored file(s) of this checkout: "
            + _listed(ignored)
            + "\nNothing was merged. Move them away (or delete them), then "
            "call git_sync again."
        )
    before = _output(repo, "rev-parse", "HEAD")
    # The subject git gives the merge of a tracking branch by its name.
    subject = f"Merge remote-tracking branch '{ref}'"
    if branch not in ("main", "master"):
        subject += f" into {branch}"
    proc = _git(repo, "merge", "--no-edit", "--no-overwrite-ignore", "-m", subject, tip)
    if proc.returncode != 0:
        conflicted = _paths(repo, "diff", "--name-only", "--diff-filter=U")
        if conflicted:
            raise GitSyncError(
                f"Merging {ref} stopped on {len(conflicted)} conflicted file(s); the merge is "
                "left in progress:\n  "
                + "\n  ".join(conflicted)
                + f"\nResolve every conflict (the files are in {repo.as_posix()}), `git add` "
                "the files, `git commit --no-edit`, then call git_sync again to push."
            )
        detail = (proc.stderr or proc.stdout).strip()
        raise GitSyncError(f"git merge {ref} did not start:\n{detail}")
    after = _output(repo, "rev-parse", f"refs/heads/{branch}")
    changed = _paths(repo, "diff", "--name-only", before, after)
    kind = "Fast-forwarded to" if after == tip else "Merged"
    line = f"{kind} {ref}: now at {after[:12]} ({len(changed)} files changed)."
    with_markers = []
    if changed:
        # The files of the commit, each by its name (a name is not a pathspec),
        # printed as ``<commit>:<name>``.  ``git grep`` exits with 1 when none matches.
        literal = [f":(literal){name}" for name in changed]
        grep = ("grep", "-l", "-E", _CONFLICT_MARKER_PATTERN, after, "--", *literal)
        with_markers = [name.removeprefix(f"{after}:") for name in _paths(repo, *grep, ok=(0, 1))]
    if with_markers:
        line += (
            "\nWARNING: conflict markers are committed in the merged files (they came from "
            "the remote, not from this merge): " + ", ".join(with_markers)
        )
    report.append(line)
    return after


def _fetch_and_merge(repo: Path, remote: str, name: str, branch: str, report: list[str]) -> str:
    """Fetch ``<remote>/<name>`` and merge it into *branch* (the current one) when behind.

    *repo* is the top-level directory of the checkout.  Appends the
    fetch and merge lines to *report*; the merge's errors propagate
    (see :func:`_merge`).

    Returns:
        The commit *branch* is at afterwards: the one to push.
    """
    ref = f"{remote}/{name}"
    tracking = f"refs/remotes/{ref}"
    _output(repo, "fetch", remote, f"+refs/heads/{name}:{tracking}")
    return _writing(repo, _merge_fetched, repo, ref, tracking, branch, report)


def _merge_fetched(repo: Path, ref: str, tracking: str, branch: str, report: list[str]) -> str:
    """Merge the commit *tracking* names into *branch* when behind it; the locked half of the step.

    The tracking ref is read once, under its full name (a local tag
    called ``<remote>/<name>`` is not it): the fetch of another sync, or
    of the user, may move it at any time, and the commit compared, the
    one checked for ignored files and the one merged must be the same.

    Returns:
        The commit *branch* is at afterwards.

    Raises:
        GitSyncError: As :func:`_merge`, or when the checkout was moved
            off *branch* since the sync named it.
    """
    if _git(repo, "symbolic-ref", "HEAD").stdout.strip() != f"refs/heads/{branch}":
        raise GitSyncError(
            f"The checkout is not on {branch} any more: something switched it during the "
            "sync. Nothing was merged. Call git_sync again to sync the branch it is on now."
        )
    tip = _output(repo, "rev-parse", "--verify", f"{tracking}^{{commit}}")
    ahead, behind = _output(repo, "rev-list", "--left-right", "--count", f"HEAD...{tip}").split()
    report.append(f"Fetched {ref}: {branch} is {ahead} ahead and {behind} behind.")
    if int(behind):
        return _merge(repo, ref, tip, branch, report)
    report.append(f"Nothing to merge: {ref} is already part of {branch}.")
    return _output(repo, "rev-parse", f"refs/heads/{branch}")


_WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:([\\/]|$)")
"""A Windows path (``C:\\repos\\r``): a drive letter, not an scp-like host."""


def _strip_dot_git(text: str) -> str:
    """Return *text* without a trailing ``.git`` (hosted repositories accept both)."""
    return text[: -len(".git")] if text.lower().endswith(".git") else text


def _host_without_user(authority: str) -> str:
    """Return *authority* (``[user[:password]@]host[:port]``) without its user part."""
    return authority.rsplit("@", 1)[1] if "@" in authority else authority


def repo_key(url: str) -> tuple[str, str]:
    """Return ``(host, path)`` identifying the repository *url* names.

    The forms git accepts for one hosted repository compare equal:
    ``https://github.com/me/kiss.git``, ``git@github.com:me/kiss``,
    ``ssh://git@github.com/me/kiss/`` and ``HTTPS://GitHub.com/me/kiss``
    all give ``("github.com", "me/kiss")``.  The scheme, the user (and
    password), the host's case, a trailing slash and a ``.git`` suffix
    are ignored for a hosted repository; the path's case and an
    explicit port (``ssh://host:2222/r`` is ``("host:2222", "r")``)
    are kept, two repositories differing only there being two.  (On a
    plain ssh server ``host:r`` is relative to the login's home while
    ``ssh://host/r`` is absolute; they still compare equal, the hosting
    services' equivalence being the common case.)  A local path gives
    ``("", <path>)`` exactly as written but for a trailing slash
    (``/srv/r`` and ``/srv/r.git`` are two directories), and so does
    the ``file://`` URL of that directory, whose percent escapes are
    decoded (``file:///srv/my%20r`` is ``("", "/srv/my r")``); the file
    server such a URL may name, other than ``localhost``, is its host.
    """
    text = url.strip()
    if "://" in text:
        # A URL: ``scheme://[user[:password]@]host[:port]/path``.
        scheme, _, rest = text.partition("://")
        authority, root, path = rest.partition("/")
        host = _host_without_user(authority)
        if host.startswith("["):
            # ``[::1]`` or ``[::1]:2222``: the port is after the bracket.
            end = host.find("]")
            address, port = host[: end + 1], host[end + 1 :].lstrip(":")
        else:
            address, _, port = host.partition(":")
        host = f"{address.lower()}:{port}" if port else address.lower()
        if scheme.lower() == "file":
            # Byte-exact, as the file system names it: ``%FE`` and ``%FF`` stay two names.
            local = urllib.parse.unquote(root + path, errors="surrogateescape")
            if _WINDOWS_DRIVE.match(local[1:]):
                local = local[1:]  # ``file:///C:/repos/r`` is the directory ``C:/repos/r``
            return "" if host == "localhost" else host, local.rstrip("/") or local
        return host, _strip_dot_git(path.strip("/"))
    if _WINDOWS_DRIVE.match(text):
        return "", text.replace("\\", "/").rstrip("/")
    slash = text.find("/")
    head = text if slash == -1 else text[:slash]
    at = head.find("@")
    authority_start = at + 1 if at != -1 else 0
    if head.startswith("[", authority_start):
        colon = head.find(":", head.find("]", authority_start))
    else:
        colon = head.find(":", authority_start)
    if colon != -1:
        # The scp-like form ``[user@]host:path`` (no port in this form:
        # ``host:123/r`` is the directory ``123/r``).  Only a user before
        # the host is dropped: ``git@host:team@x/r`` has no user ``team``.
        host = head[authority_start:colon]
        path = text[colon + 1 :]
        return host.lower(), _strip_dot_git(path.strip("/"))
    # A local path, as written but for a trailing slash.
    return "", text.rstrip("/") or text


def public_url(url: str) -> str:
    """Return *url* without the credentials a URL may carry (``user:token@``).

    What a report, a message to another machine or a transcript may
    show: a remote like ``https://oauth2:TOKEN@host/me/kiss.git`` is
    shown as ``https://host/me/kiss.git``.  A URL without a scheme
    (the scp-like ``git@host:path`` form, a local path) is returned as
    is, its ``user@`` being no secret.
    """
    text = url.strip()
    if "://" not in text:
        return text
    scheme, _, rest = text.partition("://")
    head, slash, path = rest.partition("/")
    if "@" in head:
        head = head.rsplit("@", 1)[1]
    return f"{scheme}://{head}{slash}{path}"


def _remote_url(path: Path, remote: str) -> str | None:
    """Return the URL of *remote* in the checkout at *path*; ``None`` when there is none.

    ``None`` also when *path* is not a directory or not inside a git
    checkout (``git remote get-url`` fails either way).
    """
    if not path.is_dir():
        return None
    proc = _git(path, "remote", "get-url", remote)
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None


def remote_url(repo: str, ref: str = "origin/main") -> str:
    """Return the URL of the remote *ref* names in the checkout at *repo*, credentials dropped.

    What names the repository to another machine (the ``<ref> of <url>``
    task of the sync sent to it): the URL of ``<remote>`` in *ref*
    (``<remote>/<branch>``) as :func:`public_url` shows it, so a token
    in the checkout's remote URL travels neither in the sub-task nor in
    the transcripts.

    Raises:
        GitSyncError: When *ref* is not ``<remote>/<branch>``, or *repo*
            is not a directory inside a git checkout with that remote.
    """
    remote, _ = _split_ref(ref)
    url = _remote_url(Path(repo), remote)
    if url is None:
        raise GitSyncError(f"{repo} is not a git checkout with a remote {remote!r}")
    return _printable(public_url(url))


def known_work_dirs() -> list[str]:
    """Return the directories this daemon works in: its configured one, then the recent ones.

    The ``work_dir`` and ``recent_work_dirs`` keys of ``config.json``
    (:mod:`kiss.core.user_config`), most recent first, without
    duplicates or empty entries; the places a checkout of a repository
    is looked for when the sub-task's work dir is not one
    (:func:`locate_checkout`).
    """
    # Imported here: the git steps need no configuration of their own.
    from kiss.core.user_config import load_config, recent_work_dirs

    candidates = [str(load_config().get("work_dir") or "")]
    candidates += [str(entry.get("path") or "") for entry in recent_work_dirs()]
    seen: set[str] = set()
    result: list[str] = []
    for candidate in candidates:
        if candidate and candidate not in seen:
            seen.add(candidate)
            result.append(candidate)
    return result


def locate_checkout(repo: str, remote: str, url: str) -> tuple[Path, str]:
    """Return the checkout of the repository at *url* to sync, and a note when it is not *repo*.

    *repo* (the run's work directory) is used when its *remote* points
    at *url* (:func:`repo_key` equality).  Otherwise the first of
    :func:`known_work_dirs` whose *remote* does is used instead, and
    the note says so: a sync sent from another machine names the
    repository, not a path, because the checkout can live anywhere on
    this machine.

    URLs are shown without their credentials (:func:`public_url`), and
    the note is text for the report (:func:`_printable`).

    Raises:
        GitSyncError: When neither *repo* nor any known work dir is a
            checkout of *url*; the message says what *repo* is and how
            to point the sync at the right checkout.
    """
    path = Path(repo)
    actual = _remote_url(path, remote)
    wanted = repo_key(url)
    if actual is not None and repo_key(actual) == wanted:
        return path, ""
    what = (
        f"{repo} is not a git checkout with a remote {remote!r}" if actual is None
        else f"{repo} is a clone of {public_url(actual)}, not of {public_url(url)}"
    )
    for candidate in known_work_dirs():
        other = Path(candidate)
        if other.resolve() == path.resolve():
            continue
        found = _remote_url(other, remote)
        if found is not None and repo_key(found) == wanted:
            note = f"{what}; syncing the checkout of that repository at {other} instead."
            return other, _printable(note)
    raise GitSyncError(
        f"{what}, and no directory this daemon has worked in is a checkout of "
        f"{public_url(url)} either. Open the repository's checkout in a tab on this machine "
        "once (its directory is then remembered), or send the sync with the checkout's path "
        "on this machine as the work_dir option."
    )


def remote_tips(repo: str, ref: str = "origin/main", url: str = "") -> dict[str, str]:
    """Return the commits the remote has for the branches a sync of the checkout reads and writes.

    They are the branch *ref* names, which :func:`sync` merges, and the
    branch the checkout is on, which it pushes and, when the push is
    rejected, merges too.  The remote itself is asked (``git
    ls-remote``: nothing is fetched and nothing written), through the
    checkout :func:`sync` syncs for the same arguments.  Two answers
    that differ mean somebody pushed to one of the branches in between,
    which is how the sync of several checkouts in turn
    (:mod:`kiss.agents.seas.kssync.checkout_sync`) knows that one synced
    earlier lacks a commit.

    Args:
        repo: Absolute path of the git checkout (the run's work directory).
        ref: The remote branch the sync merges, as ``<remote>/<branch>``.
        url: The URL of the repository, when known; the checkout is then
            found as :func:`sync` finds it (:func:`locate_checkout`).

    Returns:
        ``{branch: commit}`` for each of the two branches the remote has:
        one entry when the checkout is on the branch *ref* names, and
        none for a name that no branch of the remote has.

    Raises:
        GitSyncError: When *ref* is not ``<remote>/<branch>``, no
            checkout of *url* is found, the checkout is on no branch, or
            the remote cannot be asked (not a checkout with that remote,
            no network, no access).
    """
    remote, branch = _split_ref(ref)
    path = locate_checkout(repo, remote, url.strip())[0] if url.strip() else Path(repo)
    names = {f"refs/heads/{branch}", _output(path, "symbolic-ref", "HEAD")}
    lines = _output(path, "ls-remote", remote, *sorted(names)).splitlines()
    # A pattern also lists a longer ref that ends like it (refs/x/refs/heads/main).
    listed = (line.partition("\t") for line in lines)
    return {
        name.removeprefix("refs/heads/"): commit
        for commit, _, name in listed
        if name in names
    }


def sync(repo: str, ref: str = "origin/main", url: str = "") -> str:
    """Commit the changes of *repo*, fetch *ref*, merge it into the current branch and push.

    Args:
        repo: Absolute path of the git checkout (the run's work directory).
        ref: The remote branch to merge, as ``<remote>/<branch>``.
        url: The URL of the repository to sync, when known (a sync sent
            from another machine names it).  *repo* must be a clone of
            it, else the clone this daemon has worked in is synced
            instead (:func:`locate_checkout`); empty skips the check.

    Returns:
        A line-per-step report: the checkout and its remote's URL, the
        branch, the uncommitted changes committed (when there were
        any), what was fetched, whether the merge was a fast-forward, a
        merge commit or nothing to do, and what the push did.

    Raises:
        GitSyncError: With the report of the step that failed: not a
            checkout (of *url*), a detached HEAD, a merge already in
            progress or unmerged paths left from one, a commit that
            failed, a fetch or push error, or a merge that stopped on
            conflicts (left in place for the caller to resolve).  When
            the checkout synced is not *repo*, the message starts by
            naming it, so a conflict is resolved in the right place.
    """
    remote, remote_branch = _split_ref(ref)
    note = ""
    if url.strip():
        path, note = locate_checkout(repo, remote, url.strip())
    else:
        path = Path(repo)
        if not path.is_dir():
            raise GitSyncError(f"{repo} is not a directory")
    try:
        return _printable(_sync_checkout(path, ref, remote, remote_branch, [note] if note else []))
    except GitSyncError as exc:
        if not note or str(exc).startswith(note):
            raise
        raise GitSyncError(
            f"{note}\n{exc}\n(The files above are relative to {path}, not to the work dir: "
            f"edit them there and run git with `-C {path}`.)"
        ) from None


def _sync_checkout(
    path: Path, ref: str, remote: str, remote_branch: str, report: list[str],
) -> str:
    """Commit, fetch, merge and push in the checkout at *path*; the steps of :func:`sync`.

    Args:
        path: The checkout (an existing directory).
        ref: The ``<remote>/<branch>`` to merge, already split into
            *remote* and *remote_branch*.
        remote: The remote to fetch from and push to.
        remote_branch: The branch of *remote* to merge.
        report: The report lines so far (a note on how the checkout was
            found, or nothing); the step lines are appended to it.

    Returns:
        The report, one line per step.

    Raises:
        GitSyncError: As :func:`sync`.
    """
    top = _toplevel(path)
    root = Path(top)
    branch, committed = _writing(root, _name_branch_and_commit, root, ref, remote, report)
    if committed:
        report.append(committed)

    def fetch_and_merge(name: str) -> str:
        # A merge that fails after the commit says so first: the agent
        # (and the summary) must know the changes are on the branch now.
        try:
            return _fetch_and_merge(root, remote, name, branch, report)
        except GitSyncError as exc:
            if committed:
                raise GitSyncError(f"{committed}\n{exc}") from None
            raise

    attempt = 0
    while True:
        attempt += 1
        head = fetch_and_merge(remote_branch)
        # The commit the merge step left the branch at, not ``HEAD``: what
        # the checkout is on by now is not this sync's to push.
        push = _git(root, "push", remote, f"{head}:refs/heads/{branch}")
        error = (push.stderr or push.stdout).strip()
        if push.returncode == 0:
            last_line = error.splitlines()[-1] if error else "done"
            report.append(f"Pushed {branch} to {remote}: {last_line}")
            return "\n".join(report)
        if attempt < PUSH_ATTEMPTS and any(hint in error for hint in _REJECTED_PUSH_HINTS):
            report.append(
                f"{remote}/{branch} moved since the fetch; merging it, then pushing again."
            )
            if branch != remote_branch:
                fetch_and_merge(branch)
            continue
        raise GitSyncError("\n".join(report) + f"\ngit push {remote} HEAD failed:\n{error}")


def _name_branch_and_commit(
    root: Path, ref: str, remote: str, report: list[str]
) -> tuple[str, str | None]:
    """Name the branch of the checkout at *root* and commit its changes; the sync's first step.

    Appends the line naming the checkout, its branch and its remote to
    *report*.

    Returns:
        The current branch, and the report of the commit (``None`` when
        the tree was clean; see :func:`_commit_changes`).

    Raises:
        GitSyncError: On a detached HEAD or a merge in progress, and as
            :func:`_commit_changes`.
    """
    # The branch's own name: ``--short`` prints ``heads/<branch>`` for
    # a branch a tag is named like.
    branch = _output(root, "symbolic-ref", "HEAD").removeprefix("refs/heads/")
    if _git(root, "rev-parse", "-q", "--verify", "MERGE_HEAD").returncode == 0:
        raise GitSyncError(
            "A merge is already in progress in this checkout. Resolve its conflicts "
            "(`git diff --name-only --diff-filter=U`), `git add` the files and "
            "`git commit --no-edit`, then call git_sync again."
        )
    where = _remote_url(root, remote)
    shown = public_url(where) if where else "no URL"
    report.append(
        f"Checkout {root.as_posix()}, branch {branch}, syncing with {ref} ({remote} = {shown})."
    )
    return branch, _commit_changes(root, branch)
