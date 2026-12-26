# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Explorer git providers after the 2026-10-30 sweep.

1. ``git_status`` (the Source Control view's background poll) runs
   ``git status --no-optional-locks``: a plain ``git status`` refreshes
   stale index entries and writes the index back under ``index.lock``,
   so a task's ``git add`` / ``git commit`` running at that moment in
   the same worktree failed with "index.lock: File exists".
2. ``_blob_text`` tells a path missing at a revision (an added or
   deleted file: one side of the diff is empty) from a git failure by
   git's message, so it runs git in the C locale.  Under a translated
   locale the German "existiert nicht" never matched and every added or
   deleted file came back as an error instead of a one-sided diff.  The
   test needs a German locale and git's German catalog; a machine
   without them skips it (``LOCPATH`` may point at a locale compiled
   with ``localedef``).
3. A path that is a folder at a revision is no file there: ``git show
   REV:folder`` prints the folder's listing, which was served as one
   side of the diff (and as the file "at" that commit).  In the working
   tree a file whose folder became a file is deleted, not unreadable.
4. ``git_log`` and ``git_status`` name ONE head and branch per reply:
   they read HEAD on its own and then listed the worktrees, so a
   checkout or a commit landing between the two reads put the changes
   of one commit under another branch and head.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import CodeType
from typing import Any

import pytest

from kiss.server.explorer import (
    _worktree_file_text,
    git_file_at,
    git_file_diff,
    git_log,
    git_status,
    git_worktrees,
)

_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@x",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@x",
    "HOME": "/nonexistent",
    "PATH": os.environ.get("PATH", ""),
}

_GERMAN = {"LC_ALL": "de_DE.UTF-8", "LANGUAGE": "de"}


def _git(
    repo: Path, *args: str, env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run git in *repo* with a fixed identity.

    Line endings are stored as they are: with ``HOME`` pointing nowhere,
    Git for Windows' system config (``core.autocrlf=true``) would commit
    LF for the files below while the daemon's git, running under the
    user's config, compares them as they are on disk and reports every
    one modified.
    """
    return subprocess.run(
        ["git", "-c", "core.autocrlf=false", "-C", str(repo), *args],
        capture_output=True, text=True, env=env or _ENV, timeout=60,
    )


# A ``sys.monitoring`` tool id of this module's own (``pause.py`` holds 3):
# a debugger's tracer or a coverage run's hooks keep running meanwhile.
_TOOL = 4
_EVENTS = sys.monitoring.events


def _any_event(*_args: Any) -> bool:
    """Match every event: the default *matches* of :class:`_Once`."""
    return True


def _calls(
    callee: Any, first_arg: Any, _code: CodeType, _offset: int, called: Any, arg0: Any,
) -> bool:
    """Match a ``CALL`` event of *callee* with *first_arg* first: a *matches* of :class:`_Once`."""
    return called is callee and arg0 == first_arg


class _Once:
    """Run *action* once, at the first *event* of *code* that *matches*, on the thread running it.

    *event* is a ``sys.monitoring`` local event (``PY_START``, ``PY_RETURN``,
    ``CALL``); *matches* gets that event's callback arguments.  ``ran`` is
    set once *action* has run.
    """

    def __init__(
        self, code: CodeType, event: int, action: Callable[[], object],
        matches: Callable[..., bool] = _any_event,
    ) -> None:
        self._code = code
        self._event = event
        self._action = action
        self._matches = matches
        self.ran = threading.Event()

    def __enter__(self) -> _Once:
        sys.monitoring.use_tool_id(_TOOL, "kiss.tests.server.test_explorer_sweep1030")
        sys.monitoring.register_callback(_TOOL, self._event, self._fire)
        sys.monitoring.set_local_events(_TOOL, self._code, self._event)
        return self

    def __exit__(self, *exc: object) -> None:
        sys.monitoring.set_local_events(_TOOL, self._code, 0)
        sys.monitoring.register_callback(_TOOL, self._event, None)
        sys.monitoring.free_tool_id(_TOOL)

    def _fire(self, *args: Any) -> None:
        if not self.ran.is_set() and self._matches(*args):
            self.ran.set()
            self._action()


def _before_open(leaf: str, action: Callable[[], object]) -> _Once:
    """Run *action* right before ``_worktree_file_text`` opens the file *leaf* it checked.

    The folders on the way are opened by their own names, never *leaf*.
    """
    return _Once(
        _worktree_file_text.__code__, _EVENTS.CALL, action, partial(_calls, os.open, leaf),
    )


def _repo(tmp_path: Path) -> tuple[Path, str]:
    """A repository whose second commit adds ``b.txt``; returns it and that commit."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main").check_returncode()
    (repo / "a.txt").write_bytes(b"a\n")  # LF on every platform (write_text gives CRLF on Windows)
    _git(repo, "add", "a.txt").check_returncode()
    _git(repo, "commit", "-q", "-m", "first").check_returncode()
    (repo / "b.txt").write_bytes(b"b\n")
    _git(repo, "add", "b.txt").check_returncode()
    _git(repo, "commit", "-q", "-m", "second").check_returncode()
    return repo, _git(repo, "rev-parse", "HEAD").stdout.strip()


def _index_identity(index: Path) -> tuple[int, int]:
    """Inode and mtime of an index file: both change when git writes it anew."""
    st = index.stat()
    return st.st_ino, st.st_mtime_ns


def test_git_status_leaves_the_index_of_every_worktree_untouched(tmp_path: Path) -> None:
    repo, _ = _repo(tmp_path)
    linked = tmp_path / "linked"
    assert _git(repo, "worktree", "add", "-q", "-b", "side", str(linked)).returncode == 0
    # Same content, older mtime: the entries are stat-dirty, which a
    # plain ``git status`` repairs by writing the index under its lock.
    for checkout in (repo, linked):
        os.utime(checkout / "a.txt", (1_000_000_000, 1_000_000_000))
    indexes = [repo / ".git" / "index", repo / ".git" / "worktrees" / "linked" / "index"]
    before = [_index_identity(index) for index in indexes]

    reply = git_status(str(repo))

    assert reply["changes"] == []
    assert [wt.get("changes") for wt in reply["worktrees"]] == [[], []]
    assert [_index_identity(index) for index in indexes] == before, "no index was rewritten"


def test_a_missing_side_is_found_under_a_translated_locale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, second = _repo(tmp_path)
    probe = _git(repo, "show", "HEAD:nowhere.txt", env={**_ENV, **os.environ, **_GERMAN})
    if "does not exist" in probe.stderr:
        pytest.skip("git prints no German messages here (no de_DE locale or catalog)")
    for name, value in _GERMAN.items():
        monkeypatch.setenv(name, value)

    added = git_file_diff(str(repo), second, "b.txt")
    assert "error" not in added, added
    assert added["originalMissing"] is True and added["modified"] == "b\n"
    (repo / "b.txt").unlink()
    deleted = git_file_diff(str(repo), "", "b.txt")
    assert deleted["modifiedMissing"] is True and deleted["original"] == "b\n"
    first = _git(repo, "rev-parse", "HEAD~1").stdout.strip()
    assert git_file_at(str(repo), first, "b.txt") == {"error": f"No b.txt in commit {first[:8]}"}


@pytest.mark.skipif(os.name == "nt", reason="requires directory symlinks")
@pytest.mark.parametrize("swap_at_open", [False, True])
def test_diff_never_follows_a_parent_symlink_outside_repo(
    tmp_path: Path, swap_at_open: bool,
) -> None:
    repo, _second = _repo(tmp_path)
    inside = repo / "folder"
    inside.mkdir()
    (inside / "secret.txt").write_text("inside")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("outside private data")
    swapped = threading.Event()

    def swap() -> None:
        inside.rename(repo / "original-folder")
        inside.symlink_to(outside, target_is_directory=True)
        swapped.set()

    if swap_at_open:
        with _before_open("secret.txt", swap):
            text, _truncated, _error = _worktree_file_text(str(repo), "folder/secret.txt")
    else:
        swap()
        text, _truncated, _error = _worktree_file_text(str(repo), "folder/secret.txt")
    assert swapped.is_set()
    assert text in (None, "inside"), "the diff read through a symlinked parent"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs")
def test_a_file_swapped_for_a_fifo_under_the_diff_does_not_block_it(tmp_path: Path) -> None:
    """The working-tree side of a diff never waits on a path that stopped being a regular file.

    ``_worktree_file_text`` checks that the path is a regular file and
    then opens it.  A FIFO put in its place in between (a task of the
    user's writing the working tree) used to make the plain ``open``
    wait for a writer that never comes, with the executor thread that
    serves the diff.  The file is opened without blocking and checked
    by descriptor now, so such a path reads as missing (as a FIFO found
    by the check does).  A hook at the call of that open (on the worker
    thread) performs the swap.
    """
    repo, _second = _repo(tmp_path)
    target = repo / "a.txt"
    result: list[Any] = []

    def swap() -> None:
        target.unlink()
        os.mkfifo(target)

    def diff_side() -> None:
        result.append(_worktree_file_text(str(repo), "a.txt"))

    worker = threading.Thread(target=diff_side, daemon=True)
    with _before_open("a.txt", swap) as hook:
        worker.start()
        try:
            assert hook.ran.wait(10), "the open was never reached"
            worker.join(5)
            assert not worker.is_alive(), "the diff blocked on the FIFO"
        finally:
            _unblock_fifo_reader(target, worker)
    assert result == [(None, False, "")]


def _unblock_fifo_reader(fifo: Path, reader: threading.Thread) -> None:
    """Free *reader* if it waits in a blocking open of *fifo*, and join it (bounded).

    A writer opened without blocking: one fails with ``ENXIO`` while no
    reader waits (the thread may finish meanwhile), where a blocking one
    would wait for a reader for good.
    """
    deadline = time.monotonic() + 10
    while reader.is_alive() and time.monotonic() < deadline:
        try:
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
            pass
        reader.join(0.05)
    assert not reader.is_alive(), "the diff's thread outlived the test"


def _commit_all(repo: Path, message: str) -> str:
    """Commit everything in *repo*'s working tree and return the new commit."""
    _git(repo, "add", "-A").check_returncode()
    _git(repo, "commit", "-q", "-m", message).check_returncode()
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def _sides(diff: dict[str, Any]) -> tuple[Any, ...]:
    """Both sides of a ``git_file_diff`` reply (the whole reply when it is an error)."""
    if "error" in diff:
        return (diff,)
    return diff["original"], diff["originalMissing"], diff["modified"], diff["modifiedMissing"]


def test_a_folder_is_a_missing_side_of_a_file_diff(tmp_path: Path) -> None:
    repo, _second = _repo(tmp_path)
    (repo / "folder").mkdir()
    (repo / "folder" / "child").write_bytes(b"child\n")
    with_folder = _commit_all(repo, "a folder")

    # The folder becomes a file: git reports ``folder/child`` deleted and ``folder`` new.
    (repo / "folder" / "child").unlink()
    (repo / "folder").rmdir()
    (repo / "folder").write_bytes(b"file\n")
    assert _sides(git_file_diff(str(repo), "", "folder/child")) == ("child\n", False, "", True)
    assert _sides(git_file_diff(str(repo), "", "folder")) == ("", True, "file\n", False)
    file = _commit_all(repo, "a file")
    assert _sides(git_file_diff(str(repo), file, "folder/child")) == ("child\n", False, "", True)
    assert _sides(git_file_diff(str(repo), file, "folder")) == ("", True, "file\n", False)
    assert git_file_at(str(repo), with_folder, "folder") == {
        "error": f"No folder in commit {with_folder[:8]}"
    }

    # And back: the file becomes a folder.
    (repo / "folder").unlink()
    (repo / "folder").mkdir()
    (repo / "folder" / "child").write_bytes(b"again\n")
    assert _sides(git_file_diff(str(repo), "", "folder")) == ("file\n", False, "", True)
    assert _sides(git_file_diff(str(repo), "", "folder/child")) == ("", True, "again\n", False)
    again = _commit_all(repo, "a folder again")
    assert _sides(git_file_diff(str(repo), again, "folder")) == ("file\n", False, "", True)
    assert _sides(git_file_diff(str(repo), again, "folder/child")) == ("", True, "again\n", False)


def _run_as_worktrees_are_listed(when: str, action: Any, provider: Any, repo: Path) -> Any:
    """Return ``provider(repo)``, running *action* once as it enters or leaves ``git_worktrees``.

    *when* is ``"call"`` (before the worktrees are listed) or
    ``"return"`` (after).
    """
    event = _EVENTS.PY_START if when == "call" else _EVENTS.PY_RETURN
    with _Once(git_worktrees.__code__, event, action) as hook:
        reply = provider(str(repo))
    assert hook.ran.is_set(), "the provider never listed the worktrees"
    return reply


@pytest.mark.parametrize("when", ["call", "return"])
def test_git_log_names_one_head_when_a_commit_lands_during_the_read(
    tmp_path: Path, when: str,
) -> None:
    repo, _second = _repo(tmp_path)

    def commit() -> None:
        (repo / "c.txt").write_bytes(b"c\n")
        _commit_all(repo, "third")

    reply = _run_as_worktrees_are_listed(when, commit, git_log, repo)

    current = next(wt for wt in reply["worktrees"] if wt["current"])
    assert reply["head"] == current["head"] == reply["commits"][0]["sha"]


@pytest.mark.parametrize("when", ["call", "return"])
def test_git_status_is_one_snapshot_when_head_moves_during_the_read(
    tmp_path: Path, when: str,
) -> None:
    repo, second = _repo(tmp_path)
    (repo / "a.txt").write_bytes(b"changed\n")
    moved: list[str] = []

    def switch_and_commit() -> None:
        _git(repo, "checkout", "-q", "-b", "fresh").check_returncode()
        moved.append(_commit_all(repo, "on fresh"))

    reply = _run_as_worktrees_are_listed(when, switch_and_commit, git_status, repo)

    current = next(wt for wt in reply["worktrees"] if wt["current"])
    assert (reply["branch"], reply["changes"]) == (current["branch"], current["changes"])
    seen = (current["branch"], current["head"], [c["path"] for c in current["changes"]])
    assert seen in (("main", second, ["a.txt"]), ("fresh", moved[0], [])), seen


def test_git_status_reads_a_detached_and_an_unborn_head(tmp_path: Path) -> None:
    repo, second = _repo(tmp_path)
    _git(repo, "checkout", "-q", "--detach").check_returncode()
    detached = git_status(str(repo))
    assert detached["branch"] == "HEAD"
    row = detached["worktrees"][0]
    assert (row["head"], row["branch"], row["detached"]) == (second, "", True)

    _git(repo, "checkout", "-q", "--orphan", "empty").check_returncode()
    unborn = git_status(str(repo))
    assert unborn["branch"] == "empty"
    row = unborn["worktrees"][0]
    assert (row["head"], row["branch"], row["detached"]) == ("", "empty", False)
    # Without a commit every file of the index is new.
    assert {(c["path"], c["status"], c["group"]) for c in unborn["changes"]} == {
        ("a.txt", "A", "staged"), ("b.txt", "A", "staged"),
    }


def test_git_status_tells_a_branch_named_like_a_detached_head_from_one(tmp_path: Path) -> None:
    """``git status`` prints ``(detached)`` for a detached HEAD and for a
    branch of that (legal) name alike: the branch was shown as a detached HEAD."""
    repo, second = _repo(tmp_path)
    _git(repo, "checkout", "-q", "-b", "(detached)").check_returncode()
    other = tmp_path / "other"
    _git(repo, "worktree", "add", "-q", "--detach", str(other)).check_returncode()

    for asked, branch in ((repo, "(detached)"), (other, "HEAD")):
        status = git_status(str(asked))
        assert status["branch"] == branch
        seen = [(row["head"], row["branch"], row["detached"]) for row in status["worktrees"]]
        assert seen == [(second, "(detached)", False), (second, "", True)]
