# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt integration tests: symlink handling in copy_dirty_state.

``GitWorktreeOps.copy_dirty_state`` used ``Path.is_file()`` /
``Path.exists()`` / ``Path.is_dir()`` (which all FOLLOW symlinks) and
``shutil.copy2`` (which also follows symlinks).  That mishandled every
dirty entry that is, or collides with, a symbolic link.  These tests
reproduce the concrete failure modes with real git repos (no mocks).

A name can also become a link while the dirty state is copied: a
program at work in the repository (a guest's, in a folder lent to
guests) swaps it between the look at it and the copy.  The tests of
that run the copy in a process of its own (``COPY``), which makes the
swap itself at the one call of the copy that the test names: the
interpreter tells a hook what it is about to do before it does it
(``sys.addaudithook``), so the swap falls between two steps of the
real copy, with no second thread that may come too early or too late,
and the process says whether it was made.  They expect no file from
outside the repository in the worktree and no file of the repository
outside the worktree.  The same holds for the two trees themselves: a
link on the way to the repository or to the worktree is refused.

That process also stands in for a system without ``O_PATH`` (macOS):
it takes ``os.O_PATH`` away before the copy's module is loaded, and
the copy then opens every folder to be read, as it does there.

The tests marked ``posix_only`` need what Windows has not (a
descriptor that names a folder, a mode that keeps a folder from being
listed, a pipe); the copy goes by path there, and promises none of
this.  Not reached here: those ``Windows`` fallbacks of the helpers,
and an entry that turns into a pipe or a device between the look at
it and its opening (``_open_entry`` closes it again).
"""

import contextlib
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import FrameType

import pytest

from kiss.agents.sorcar import git_worktree
from kiss.agents.sorcar.git_worktree import (
    GitDirUnwritableError,
    GitWorktreeOps,
    MergeResult,
    _reclaim_process_lock,
    repo_lock,
)
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core.file_lock import lock_exclusive
from kiss.core.tool_interrupt import ToolCallInterrupted, inject_async_exception
from kiss.tests.agents.sorcar.conftest import git, make_repo
from kiss.tests.conftest import posix_only

pytestmark = posix_only("symlink creation and git symlink support are POSIX-only")


def _make_repo(path: Path) -> Path:
    """Create a git repository with one commit, laid out as ``git init`` lays it out.

    ``make_repo`` copies no template; this one has the ``info/exclude`` and
    the ``hooks`` of git's own, which the tests of what the daemon writes in
    a git dir, and of git dirs laid out by other tools, start from.
    """
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "-q", "-b", "main")
    git(path, "config", "user.email", "t@t.com")
    git(path, "config", "user.name", "T")
    (path / "README.md").write_text("hello\n")
    _commit_all(path, "init")
    return path


def _commit_all(repo: Path, msg: str) -> None:
    """Stage everything in *repo* and commit it with *msg*."""
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", msg)


def _add_worktree(repo: Path, wt_dir: Path, branch: str) -> Path:
    """Add a worktree of *repo* at *wt_dir* on a new *branch* from HEAD."""
    git(repo, "worktree", "add", "-q", "-b", branch, str(wt_dir), "HEAD")
    return wt_dir


SECRET = "text of a file outside the repository\n"

COPY = """
import fnmatch, os, sys
from pathlib import Path

hidden, repo, wt, event, pattern, target, *names = sys.argv[1:]
if hidden:
    vars(os).pop("O_PATH", None)
swapped = []


def swap(heard, args):
    if swapped or heard != event or not isinstance(args[0], str):
        return
    if fnmatch.fnmatch(os.path.basename(args[0]), pattern) and os.path.lexists(names[0]):
        swapped.append(heard)
        for name in names:
            os.rename(name, name + ".aside")
            os.symlink(target, name)


sys.addaudithook(swap)
from kiss.agents.sorcar.git_worktree import GitWorktreeOps

try:
    print("copied" if GitWorktreeOps.copy_dirty_state(Path(repo), Path(wt)) else "clean")
except OSError as e:
    print("refused", type(e).__name__)
    print(e, file=sys.stderr)
print("swapped" if swapped else "not swapped")
"""
"""A program that copies the dirty state of a repository into a worktree and says how it went.

Its arguments: whether ``os.O_PATH`` is hidden from the copy, the
repository, the worktree, and a swap to make meanwhile: the first time
the copy is about to do *event* (an audit event of the interpreter:
``open``, ``shutil.rmtree``) to a name that matches *pattern*, and the
first of *names* is there, each of *names* is moved aside (to the name
with ``.aside``) and a link to *target* is put at it.
"""


def _copy(
    repo: Path, wt: Path, event: str = "", pattern: str = "", target: Path | str = "",
    *names: Path, hidden: bool = False,
) -> list[str]:
    """Run ``COPY`` for *repo* and *wt* and return the lines it printed.

    ``copied``, ``clean`` or ``refused`` with the kind of ``OSError``,
    then ``swapped`` or ``not swapped``.
    """
    arguments = ["hidden" if hidden else "", repo, wt, event, pattern, target, *names]
    done = subprocess.run(
        [sys.executable, "-c", COPY, *map(str, arguments)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry)},
        capture_output=True, text=True, timeout=120,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()


WITH_AND_WITHOUT_O_PATH = pytest.mark.parametrize(
    "hidden", [False, True], ids=["as the system is", "without O_PATH"]
)
"""Runs a test with the copy as the system lets it open a folder, and with ``os.O_PATH`` hidden."""

not_root = pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="no mode keeps root out of a folder"
)


def _by_name(hidden: bool) -> bool:
    """Whether the copy has no descriptor for the way alone and passes such a folder by name."""
    return hidden or not hasattr(os, "O_PATH")


@contextmanager
def _with_mode(mode: int, *folders: Path) -> Iterator[None]:
    """Give *folders* the *mode* for the block, wherever they are moved to meanwhile."""
    opened = [os.open(folder, os.O_RDONLY) for folder in folders]
    try:
        for fd in opened:
            os.fchmod(fd, mode)
        yield
    finally:
        for fd in opened:
            os.fchmod(fd, 0o755)
            os.close(fd)


def _texts_below(folder: Path) -> list[str]:
    """Return the text of every regular file below *folder*, links not followed."""
    return [
        (Path(top) / name).read_text()
        for top, _, names in os.walk(folder)
        for name in names
        if not (Path(top) / name).is_symlink()
    ]


def test_untracked_broken_symlink_is_copied(tmp_path: Path) -> None:
    """An untracked broken symlink must be mirrored into the worktree.

    Old code: ``src.is_file()`` is False (broken link), ``dst.exists()``
    is False, so the entry was silently dropped.
    """
    repo = make_repo(tmp_path / "repo")
    wt = _add_worktree(repo, tmp_path / "wt", "br-a")
    os.symlink("missing-target", repo / "link")

    GitWorktreeOps.copy_dirty_state(repo, wt)

    dst = wt / "link"
    assert os.path.lexists(dst), "broken symlink was dropped"
    assert dst.is_symlink()
    assert os.readlink(dst) == "missing-target"


def test_untracked_symlink_copied_as_symlink_not_file(tmp_path: Path) -> None:
    """An untracked symlink to a file must stay a symlink in the worktree.

    Old code: ``shutil.copy2`` follows the link and materializes a
    regular file in the worktree.
    """
    repo = make_repo(tmp_path / "repo")
    wt = _add_worktree(repo, tmp_path / "wt", "br-b")
    (repo / "data.txt").write_text("payload\n")
    os.symlink("data.txt", repo / "link")

    GitWorktreeOps.copy_dirty_state(repo, wt)

    dst = wt / "link"
    assert os.path.lexists(dst)
    assert dst.is_symlink(), "symlink was copied as a regular file"
    assert os.readlink(dst) == "data.txt"


def test_typechange_symlink_to_file_does_not_corrupt_target(
    tmp_path: Path,
) -> None:
    """Tracked symlink replaced by a regular file (typechange).

    Old code: ``shutil.copy2`` wrote THROUGH the still-symlinked dst in
    the fresh worktree, corrupting the link's target file instead of
    replacing the link with a regular file.
    """
    repo = make_repo(tmp_path / "repo")
    (repo / "target.txt").write_text("original\n")
    os.symlink("target.txt", repo / "link")
    _commit_all(repo, "add symlink")
    wt = _add_worktree(repo, tmp_path / "wt", "br-c")

    (repo / "link").unlink()
    (repo / "link").write_text("new regular content\n")

    GitWorktreeOps.copy_dirty_state(repo, wt)

    assert (wt / "target.txt").read_text() == "original\n", (
        "copy2 wrote through the symlink and corrupted target.txt"
    )
    dst = wt / "link"
    assert not dst.is_symlink(), "link should have become a regular file"
    assert dst.read_text() == "new regular content\n"


def test_renamed_symlink_to_directory_does_not_crash(tmp_path: Path) -> None:
    """``git mv`` of a tracked symlink pointing at a directory.

    Old code: ``old_dst.is_dir()`` follows the link, so
    ``shutil.rmtree(old_dst)`` raised ``OSError: Cannot call rmtree on
    a symbolic link`` and copy_dirty_state crashed.
    """
    repo = make_repo(tmp_path / "repo")
    (repo / "d").mkdir()
    (repo / "d" / "inner.txt").write_text("inner\n")
    os.symlink("d", repo / "dlink")
    _commit_all(repo, "add dir symlink")
    wt = _add_worktree(repo, tmp_path / "wt", "br-d")

    git(repo, "mv", "dlink", "dlink2")

    GitWorktreeOps.copy_dirty_state(repo, wt)

    assert not os.path.lexists(wt / "dlink"), "old symlink not removed"
    new = wt / "dlink2"
    assert new.is_symlink(), "renamed symlink missing or not a symlink"
    assert os.readlink(new) == "d"
    assert (wt / "d" / "inner.txt").read_text() == "inner\n", (
        "rmtree followed the symlink and deleted the directory contents"
    )


def test_deleted_broken_symlink_is_removed(tmp_path: Path) -> None:
    """A tracked broken symlink deleted in main must be removed in wt.

    Old code: ``dst.exists()`` follows the (broken) link and returns
    False, so the stale symlink was left behind in the worktree.
    """
    repo = make_repo(tmp_path / "repo")
    os.symlink("missing", repo / "blink")
    _commit_all(repo, "add broken symlink")
    wt = _add_worktree(repo, tmp_path / "wt", "br-e")

    git(repo, "rm", "-q", "blink")

    GitWorktreeOps.copy_dirty_state(repo, wt)

    assert not os.path.lexists(wt / "blink"), (
        "stale broken symlink left in worktree after deletion"
    )


@posix_only("the copy opens what it copies only where a descriptor names a folder")
def test_file_swapped_for_a_link_during_the_copy_is_not_followed(tmp_path: Path) -> None:
    """A dirty file that becomes a link once it was looked at is not read through the link.

    Old code: ``src.is_file()`` saw the file, the stale folder at its
    name in the worktree was removed, and ``shutil.copy2`` then opened
    the name again: a link put there meanwhile was followed, and the
    worktree held a file from outside the repository.
    """
    repo = _make_repo(tmp_path / "repo")
    wt = _add_worktree(repo, tmp_path / "wt", "br-f")
    outside = tmp_path / "outside.txt"
    outside.write_text(SECRET)
    (repo / "note").write_text("the repository's own text\n")
    # A stale folder stands at the name in the worktree: its removal comes after the look
    # at the file and before the copy, and the name becomes a link right then.
    (wt / "note").mkdir()
    (wt / "note" / "stale").touch()

    assert _copy(repo, wt, "shutil.rmtree", "note", outside, repo / "note") == ["copied", "swapped"]

    assert (repo / "note").is_symlink()
    assert not (wt / "note").is_symlink()
    assert (wt / "note").read_text() == "the repository's own text\n"


@posix_only("the copy opens what it copies only where a descriptor names a folder")
def test_folder_is_copied_entry_by_entry_without_following_a_link(tmp_path: Path) -> None:
    """A folder that took a tracked file's place is mirrored through descriptors.

    Old code: ``shutil.copytree`` listed the folder and then opened each
    file by name, following a link put there since the listing.
    """
    repo = _make_repo(tmp_path / "repo")
    (repo / ".gitignore").write_text("*.dat\n")
    (repo / "item").write_text("tracked\n")
    (repo / "old").mkdir()
    (repo / "old" / "x.txt").write_text("x\n")
    _commit_all(repo, "add item and old")
    wt = _add_worktree(repo, tmp_path / "wt", "br-g")
    outside = tmp_path / "outside.txt"
    outside.write_text(SECRET)
    # The tracked file becomes a folder of ignored files, two folders, a link and a ``.git``;
    # a tracked folder goes; the worktree already has a folder where the file was.
    (repo / "item").unlink()
    for name in ("sub", "new"):
        (repo / "item" / name).mkdir(parents=True)
        (repo / "item" / name / "inner.txt").write_text("inner\n")
    (repo / "item" / ".git").mkdir()
    os.symlink("sub/inner.txt", repo / "item" / "link")
    files = [repo / "item" / f"f{i}.dat" for i in range(3)]
    for file in files:
        file.write_text("own\n")
    (repo / "old" / "x.txt").unlink()
    (repo / "old").rmdir()
    (wt / "item").unlink()
    (wt / "item" / "sub").mkdir(parents=True)
    (wt / "item" / "sub" / "kept.txt").write_text("kept\n")

    # The folder is listed; all its files become links as the first of them is opened.
    assert _copy(repo, wt, "open", "f*.dat", outside, *files) == ["copied", "swapped"]

    assert SECRET not in _texts_below(wt / "item"), "a link put there since was followed"
    # The file that became a link between the look at it and its opening is left out; the
    # others are links by the time they are looked at, and are copied as the links they are.
    links = set(os.listdir(wt / "item")) - {"sub", "new", "link"}
    assert len(links) == 2 and links < {file.name for file in files}
    assert {os.readlink(wt / "item" / link) for link in links} == {str(outside)}
    assert os.readlink(wt / "item" / "link") == "sub/inner.txt"
    assert sorted(_texts_below(wt / "item" / "sub")) == ["inner\n", "kept\n"]
    assert _texts_below(wt / "item" / "new") == ["inner\n"]
    assert not (wt / "old" / "x.txt").exists()


@posix_only("a pipe is made with os.mkfifo")
def test_pipe_in_a_folder_that_took_a_files_place_is_left_out(tmp_path: Path) -> None:
    """What is neither file, folder nor link is not mirrored, in a folder as at the top.

    Old code: ``shutil.copytree`` refused the pipe, and with it the
    whole snapshot of the dirty state.
    """
    repo = _make_repo(tmp_path / "repo")
    (repo / "item").write_text("tracked\n")
    _commit_all(repo, "add item")
    wt = _add_worktree(repo, tmp_path / "wt", "br-h")
    (repo / "item").unlink()
    (repo / "item").mkdir()
    (repo / "item" / "a.txt").write_text("a\n")
    os.mkfifo(repo / "item" / "pipe")

    assert GitWorktreeOps.copy_dirty_state(repo, wt)

    assert os.listdir(wt / "item") == ["a.txt"]
    assert (wt / "item" / "a.txt").read_text() == "a\n"


@posix_only("the copy writes in a folder it opened only where a descriptor names a folder")
@pytest.mark.parametrize("opened", [True, False], ids=["while it is filled", "before it is opened"])
def test_folder_of_the_worktree_swapped_for_a_link_is_not_written_through(
    tmp_path: Path, opened: bool
) -> None:
    """A folder of the worktree that becomes a link is not written through.

    Once the copy opened the folder, its files go on into that folder,
    wherever it was moved to.  A folder that was made and became a link
    before it was opened is not opened: the copy is refused (its caller
    then runs the task in the checkout), and nothing was written.

    Old code: the folder was made and each of its files then created by
    a path through it, so a link put at the folder's name meanwhile was
    followed: files of the repository replaced files outside the
    worktree, wherever the link pointed.
    """
    repo = _make_repo(tmp_path / "repo")
    (repo / ".gitignore").write_text("*.dat\n")
    (repo / "item").write_text("tracked\n")
    _commit_all(repo, "add item")
    wt = _add_worktree(repo, tmp_path / "wt", "br-i")
    outside = tmp_path / "outside"
    outside.mkdir()
    (repo / "item").unlink()
    (repo / "item" / "sub").mkdir(parents=True)
    for i in range(3):
        (repo / "item" / "sub" / f"f{i}.dat").write_text("own\n")
    sub = wt / "item" / "sub"

    # The swap comes as the first file is opened to be copied, the folder for it open by then;
    # or as the folder itself, just made in the worktree, is about to be opened.
    went, swapped = _copy(repo, wt, "open", "f*.dat" if opened else "sub", outside, sub)

    assert swapped == "swapped" and sub.is_symlink()
    assert os.listdir(outside) == [], "files were written through a link put in the worktree"
    if opened:
        assert went == "copied"
        assert len(os.listdir(wt / "item" / "sub.aside")) == 3
    else:  # the link is not a folder (Linux), or is a link that is not followed (macOS)
        assert went in ("refused NotADirectoryError", "refused OSError")
        assert os.listdir(wt / "item" / "sub.aside") == []


@posix_only("the two trees are opened only where a descriptor names a folder")
def test_link_on_the_way_to_the_repository_or_the_worktree_is_refused(tmp_path: Path) -> None:
    """Neither the repository nor the worktree is reached through a link to copy dirty state.

    Old code: both were opened by their paths, so a folder above them
    that a program had swapped for a link led the copy elsewhere, to
    read there or to write there.
    """
    repo = _make_repo(tmp_path / "real" / "repo")
    wt = _add_worktree(repo, tmp_path / "real" / "wt", "br-j")
    os.symlink(tmp_path / "real", tmp_path / "way")
    ways = ((tmp_path / "way" / "repo", wt), (repo, tmp_path / "way" / "wt"))

    # Nothing is dirty yet: neither tree is opened, so there is nothing to refuse.
    assert [GitWorktreeOps.copy_dirty_state(*linked) for linked in ways] == [False, False]
    (repo / "note").write_text("dirty\n")
    for linked in ways:
        with pytest.raises(OSError, match="no folder without a link leads to"):
            GitWorktreeOps.copy_dirty_state(*linked)
    assert not (wt / "note").exists()
    assert GitWorktreeOps.copy_dirty_state(repo, wt)
    assert (wt / "note").read_text() == "dirty\n"


@posix_only("no mode keeps a folder from being listed on Windows")
@WITH_AND_WITHOUT_O_PATH
def test_file_below_folders_that_may_be_entered_and_not_listed_is_copied(
    tmp_path: Path, hidden: bool
) -> None:
    """A dirty tracked file is copied from below folders whose entries cannot be listed.

    A path leads through such a folder, and so does the copy, above the
    two trees and inside the repository.  With ``O_PATH`` the folder is
    opened to be entered, not to be read; without, it does not open, is
    gone through by its name, and the folder below has to lie in it.
    """
    top = tmp_path / "top"
    repo = _make_repo(top / "repo")
    note = Path("shut", "deep", "in", "note")
    (repo / note).parent.mkdir(parents=True)
    (repo / note).write_text("committed\n")
    _commit_all(repo, "add the note")
    wt = _add_worktree(repo, top / "wt", "br-k")
    (repo / note).write_text("dirty\n")

    with _with_mode(0o311, top, repo / "shut", repo / "shut" / "deep"):
        assert _copy(repo, wt, hidden=hidden) == ["copied", "not swapped"]

    assert (wt / note).read_text() == "dirty\n"


@posix_only("no mode keeps a folder from being listed or entered on Windows")
@not_root
@WITH_AND_WITHOUT_O_PATH
def test_file_is_not_copied_by_a_name_that_nothing_vouches_for(
    tmp_path: Path, hidden: bool
) -> None:
    """What the copy cannot open in an open folder, it refuses to copy by a path.

    A dirty file right in a folder that may be entered and not listed
    is copied where that folder opens for the way alone (``O_PATH``).
    Without, the file could only be opened by a path through the
    folder's name, where a link may stand by then, and unlike a folder
    a file does not tell what it lies in: the copy is refused.  So it
    is, on every system, where a folder on the way may not be entered.
    """
    repo = _make_repo(tmp_path / "repo")
    (repo / "shut").mkdir()
    (repo / "shut" / "note").write_text("committed\n")
    _commit_all(repo, "add shut/note")
    wt = _add_worktree(repo, tmp_path / "held" / "wt", "br-m")
    (repo / "shut" / "note").write_text("dirty\n")

    with _with_mode(0o600, tmp_path / "held"):
        assert _copy(repo, wt, hidden=hidden) == ["refused PermissionError", "not swapped"]
    with _with_mode(0o311, repo / "shut"):
        went = _copy(repo, wt, hidden=hidden)[0]

    assert went == ("refused PermissionError" if _by_name(hidden) else "copied")
    copy = "committed\n" if _by_name(hidden) else "dirty\n"
    assert (wt / "shut" / "note").read_text() == copy


@posix_only("no mode keeps a folder from being listed on Windows")
@not_root
@WITH_AND_WITHOUT_O_PATH
def test_folder_gone_through_by_name_that_became_a_link_leads_nowhere(
    tmp_path: Path, hidden: bool
) -> None:
    """A folder that cannot be listed becomes a link as the copy goes through it.

    With ``O_PATH`` the folder was opened before, and the copy goes on
    in it.  Without, the path through its name follows the link: the
    folder that opens does not lie in the repository, so the entry has
    nothing to copy and its stale copy goes, as for a file that went.
    No file from outside the repository reaches the worktree.
    """
    repo = _make_repo(tmp_path / "repo")
    (repo / "shut" / "in").mkdir(parents=True)
    (repo / "shut" / "in" / "note").write_text("committed\n")
    _commit_all(repo, "add shut/in/note")
    wt = _add_worktree(repo, tmp_path / "wt", "br-n")
    (repo / "shut" / "in" / "note").write_text("dirty\n")
    outside = tmp_path / "outside"
    (outside / "in").mkdir(parents=True)
    (outside / "in" / "note").write_text(SECRET)

    with _with_mode(0o311, repo / "shut"):
        went = _copy(repo, wt, "open", "in", outside, repo / "shut", hidden=hidden)

    assert went == ["copied", "swapped"]
    assert SECRET not in _texts_below(wt / "shut")
    if _by_name(hidden):
        assert not (wt / "shut" / "in" / "note").exists()
    else:
        assert (wt / "shut" / "in" / "note").read_text() == "dirty\n"


def test_rename_out_of_a_folder_that_became_a_link_removes_nothing_through_it(
    tmp_path: Path,
) -> None:
    """The old name of a rename lies behind a link by now: nothing is removed where it points."""
    repo = _make_repo(tmp_path / "repo")
    (repo / "dir").mkdir()
    (repo / "dir" / "x").write_text("x\n")
    _commit_all(repo, "add dir/x")
    wt = _add_worktree(repo, tmp_path / "wt", "br-l")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x").write_text(SECRET)
    (repo / "zzz").mkdir()
    git(repo, "mv", "dir/x", "zzz/x")
    if (repo / "dir").exists():
        (repo / "dir").rmdir()
    os.symlink(outside, repo / "dir")
    git(repo, "add", "dir")

    assert GitWorktreeOps.copy_dirty_state(repo, wt)

    # The link is copied as it was made: Windows keeps an absolute target in its
    # extended-length form (``\\?\C:\...``), which ``str(outside)`` does not have.
    assert os.readlink(wt / "dir") == os.readlink(repo / "dir")
    assert (outside / "x").read_text() == SECRET
    assert (wt / "zzz" / "x").read_text() == "x\n"


# What the daemon itself makes, writes and removes in a repository, its git dir and a worktree
# (the lock file, ``info/exclude``, the preserve markers, the index, the ``node_modules`` links,
# the ``.venv`` blockers, a worktree's work folder, a worktree removed by hand): no link put
# there, before the call or while it runs, leads it to a file or a folder elsewhere.

ACT = """
import fnmatch, glob, os, sys
from pathlib import Path

event, pattern, target, place, code = sys.argv[1:]
swapped = []


def swap(heard, args):
    if swapped or heard != event or not isinstance(args[0], (str, os.PathLike)):
        return
    if fnmatch.fnmatch(os.path.basename(args[0]), pattern):
        swapped.append(heard)
        folder, name = os.path.split(place)
        link = os.path.join(glob.glob(folder)[0], name)
        if os.path.lexists(link):
            os.rename(link, link + ".aside")
        os.symlink(target, link)


sys.addaudithook(swap)
from kiss.agents.sorcar.git_worktree import GitWorktreeOps

try:
    exec(code)
except OSError as e:
    print("refused", type(e).__name__)
finally:
    print("swapped" if swapped else "not swapped")
"""
"""A program that runs *code*, a call of the worktree plumbing, and makes a swap meanwhile.

The first time the interpreter is about to do *event* (``open``,
``os.mkdir``) to a name that matches *pattern*, a link to *target* is
put at *place* (whose folder may be a pattern), and what was there is
moved aside: as in ``COPY``, between two steps of the real call.
"""


def _act(event: str, pattern: str, target: Path, place: Path, code: str) -> list[str]:
    """Run ``ACT`` and return the lines it printed; the last says whether the swap was made."""
    done = subprocess.run(
        [sys.executable, "-c", ACT, event, pattern, str(target), str(place), code],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry)},
        capture_output=True, text=True, timeout=300,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()


def _outside(tmp_path: Path) -> Path:
    """Make a folder outside the repository that holds a file of somebody else."""
    folder = tmp_path / "outside"
    folder.mkdir()
    # The bytes themselves: ``write_text`` gives the file CRLF line ends on Windows.
    (folder / "theirs").write_bytes(SECRET.encode())
    return folder


def _entries(folder: Path) -> dict[str, bytes]:
    """Return every entry below *folder*: a file's bytes, what a link names, ``/`` for a folder."""
    return {
        str(path.relative_to(folder)):
            os.fsencode(os.readlink(path)) if path.is_symlink()
            else path.read_bytes() if path.is_file() else b"/"
        for path in sorted(folder.rglob("*"))
    }


THEIRS = {"theirs": SECRET.encode()}
"""What ``_outside`` holds for as long as nothing was made, changed or removed there."""

by_descriptor = posix_only("a folder is opened, and no link followed, by its descriptor")


@by_descriptor
@pytest.mark.parametrize("apart", [False, True], ids=["git dir in the checkout", "kept apart"])
def test_exclude_line_is_written_through_no_link_at_the_files_name(
    tmp_path: Path, apart: bool
) -> None:
    """A line for ``info/exclude`` is not written where a link at the file's name leads.

    Old code: the git dir was resolved and the file opened by its path,
    so the line was appended to a file elsewhere.  Nor is it in a git
    dir kept apart, which the owner's link at ``.git`` names: that link
    and one at ``info`` are layouts that tools make, one at the file
    is not.
    """
    repo = _make_repo(tmp_path / "repo")
    git_dir = _keep_git_dir_apart(repo) if apart else repo / ".git"
    exclude = git_dir / "info" / "exclude"
    os.rename(exclude, tmp_path / "moved")
    os.symlink(tmp_path / "moved", exclude)
    text = exclude.read_text()

    with pytest.raises(OSError):
        GitWorktreeOps.ensure_excluded(repo)

    assert exclude.read_text() == text


@by_descriptor
def test_preserve_markers_are_kept_in_no_folder_a_link_leads_to(tmp_path: Path) -> None:
    """With ``kiss-preserve`` a link, no marker is made, looked for or removed where it leads.

    Old code: the marker went by its path: it was made in the folder
    elsewhere, a file of that folder answered for a branch, and the
    end of a branch or the sweep of the markers removed files there.
    """
    repo = _make_repo(tmp_path / "repo")
    outside = _outside(tmp_path)
    (outside / "kiss%2Fwt-theirs").write_text(SECRET)
    os.symlink(outside, repo / ".git" / "kiss-preserve")
    before = _entries(outside)

    assert GitWorktreeOps.load_preserve_marker(repo, "kiss/wt-theirs") is None
    assert not GitWorktreeOps.save_preserve_marker(repo, "kiss/wt-mine")
    assert GitWorktreeOps.delete_branch(repo, "kiss/wt-theirs")
    assert GitWorktreeOps.delete_branch(repo, "kiss/wt-mine")  # and the claim kept in memory
    GitWorktreeOps.sweep_orphaned_state(repo)

    assert _entries(outside) == before


@by_descriptor
def test_repository_lock_is_made_through_no_link(tmp_path: Path) -> None:
    """A link where the lock file of a repository goes is not followed: no worktree is made.

    Old code: the lock file was opened by its path, so the file that
    the link names was made, and locked, wherever that was.
    """
    repo = _make_repo(tmp_path / "repo")
    outside = _outside(tmp_path)
    os.symlink(outside / "lock", repo / ".git" / "kiss-reclaim.lock")
    wt = repo / ".kiss-worktrees" / "kiss_wt-a"

    with pytest.raises(GitDirUnwritableError, match="cannot create the repository lock"):
        GitWorktreeOps.create(repo, "kiss/wt-a", wt)

    assert _entries(outside) == THEIRS and not wt.exists()


def _repo_with_task_branch(tmp_path: Path) -> Path:
    """Make a repository whose branch ``kiss/wt-m`` adds a file to merge."""
    repo = _make_repo(tmp_path / "repo")
    git(repo, "checkout", "-b", "kiss/wt-m")
    (repo / "new.txt").write_text("the task's work\n")
    _commit_all(repo, "task")
    git(repo, "checkout", "main")
    return repo


@by_descriptor
def test_index_is_read_and_replaced_through_no_link(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A link at the name of the index is not followed to publish a merge: nothing is merged.

    Old code: the merge's index began as a copy of whatever the name
    led to, here the index of another repository, and replaced the
    link: the names staged there became this repository's.
    """
    repo = _repo_with_task_branch(tmp_path)
    other = _make_repo(tmp_path / "other")
    git(other, "mv", "README.md", "theirs.md")
    index = repo / ".git" / "index"
    index.unlink()
    os.symlink(other / ".git" / "index", index)

    merged = GitWorktreeOps.squash_merge(repo, "kiss/wt-m", None)

    assert merged is MergeResult.CONFLICT and "cannot publish the merge index" in caplog.text
    assert index.is_symlink() and not (repo / "new.txt").exists()


@by_descriptor
def test_merge_index_is_written_through_no_link_put_at_its_lock(tmp_path: Path) -> None:
    """A link put at ``index.lock`` while a merge holds it is not written through.

    Old code: the merged index was copied to the lock by its path, into
    the file that the link names.
    """
    repo = _repo_with_task_branch(tmp_path)
    outside = _outside(tmp_path)
    merge = f"print(GitWorktreeOps.squash_merge(Path({str(repo)!r}), 'kiss/wt-m', None).value)"

    went = _act("open", "index.lock", outside / "theirs", repo / ".git" / "index.lock", merge)

    assert went == ["conflict", "swapped"]  # what a merge that could not be published answers
    assert _entries(outside) == THEIRS and not (repo / "new.txt").exists()


@by_descriptor
def test_node_modules_link_is_made_in_no_folder_a_link_leads_to(tmp_path: Path) -> None:
    """A folder of the worktree that is a link by now gets no ``node_modules`` link through it.

    Old code: the link was made by its path, in the folder elsewhere.
    """
    repo = _make_repo(tmp_path / "repo")
    (repo / ".gitignore").write_text("node_modules/\n")
    (repo / "pkg" / "node_modules").mkdir(parents=True)
    (repo / "pkg" / "node_modules" / "m.js").write_text("")
    (repo / "pkg" / "package.json").write_text("{}\n")
    _commit_all(repo, "a package")
    wt = _add_worktree(repo, repo / ".kiss-worktrees" / "kiss_wt-n", "br-n")
    outside = _outside(tmp_path)
    link = f"print(GitWorktreeOps.link_node_modules(Path({str(repo)!r}), Path({str(wt)!r})))"

    went = _act("os.symlink", "node_modules", outside, wt / "pkg", link)

    # Made in the folder that was opened, which the swap moved aside; and none with the link there.
    assert went == ["[PosixPath('pkg/node_modules')]", "swapped"]
    assert os.path.islink(wt / "pkg.aside" / "node_modules")
    assert GitWorktreeOps.link_node_modules(repo, wt) == []
    assert _entries(outside) == THEIRS


@by_descriptor
@pytest.mark.parametrize(
    ("rule", "pattern", "target"), [("", ".venv", "theirs"), ("!.venv\n", "bin", "")],
    ids=["a file", "a folder"],
)
def test_environment_blocker_is_written_through_no_link(
    tmp_path: Path, rule: str, pattern: str, target: str
) -> None:
    """A link put at ``.venv`` after the look at it is not written through.

    Old code: the blocker (a file, or a folder where a rule un-ignores
    the name) was written by its path: over the file that the link
    names, or into the folder that it names.
    """
    repo = _make_repo(tmp_path / "repo")
    (repo / ".gitignore").write_text(rule)
    _commit_all(repo, "rules")
    (repo / ".venv").mkdir()
    wt = _add_worktree(repo, repo / ".kiss-worktrees" / "kiss_wt-v", "br-v")
    outside = _outside(tmp_path)
    block = f"GitWorktreeOps.block_own_environment(Path({str(repo)!r}), Path({str(wt)!r}))"

    went = _act("open", pattern, outside / target, wt / ".venv", block)

    assert went == ["swapped"]
    assert _entries(outside) == THEIRS


@by_descriptor
@pytest.mark.parametrize(
    "made", ["pkg", "sub"],
    ids=["once the folder above is open", "before the folder above is opened"],
)
def test_work_folder_of_a_new_worktree_is_made_through_no_link(tmp_path: Path, made: str) -> None:
    """A link put on the way to the work folder of a new worktree leaves no worktree.

    Put there before the folder above is opened, no folder is made
    through it.  Put there once that folder is open, the work folder is
    made in it, and the path the task would work by leads elsewhere.
    Old code: the folder a task works in was made by its path, with its
    parents, wherever a link among them led, and the task worked there.
    """
    repo = _make_repo(tmp_path / "repo")
    (repo / "sub" / "pkg").mkdir(parents=True)
    outside = _outside(tmp_path)
    setup = (
        "from kiss.agents.sorcar.sorcar_agent import SorcarAgent\n"
        f"agent = SorcarAgent('setup')\nagent.work_dir = {str(repo / 'sub' / 'pkg')!r}\n"
        "print(agent.create_worktree().split()[0])"
    )

    went = _act("os.mkdir", made, outside, repo / ".kiss-worktrees" / "kiss_wt-*" / "sub", setup)

    assert went == ["No", "swapped"]
    assert _entries(outside) == THEIRS
    assert not list((repo / ".kiss-worktrees").glob("kiss_wt-*"))


@by_descriptor
def test_work_folder_of_a_worktree_checked_out_again_is_made_through_no_link(
    tmp_path: Path,
) -> None:
    """A worktree checked out again after a failed merge gets no work folder through a link.

    The task put a link where the folder above its work folder was, and
    its commit holds it.  Old code: the work folder was made by its
    path, in the folder that the link names, and the task went on there.
    """
    repo = _make_repo(tmp_path / "repo")
    (repo / "sub" / "pkg").mkdir(parents=True)
    (repo / "sub" / "pkg" / "kept.txt").write_text("kept\n")
    _commit_all(repo, "a package")
    outside = _outside(tmp_path)
    hook = repo / ".git" / "hooks" / "pre-commit"  # refuses the merge's commit, not the task's
    hook.write_text(
        '#!/bin/sh\ncase "$(git symbolic-ref --short HEAD)" in kiss/wt-*) exit 0;; esac\nexit 1\n'
    )
    hook.chmod(0o755)
    agent = SorcarAgent("checked-out-again")
    agent.work_dir = str(repo / "sub" / "pkg")
    assert agent.create_worktree().startswith("Created worktree")
    wt = Path(agent.work_dir).parents[1]
    try:
        shutil.rmtree(wt / "sub")
        os.symlink(outside, wt / "sub")

        outcome = agent.commit_and_merge()

        assert "its work folder could not be made" in outcome, outcome
        assert os.path.islink(wt / "sub") and agent.work_dir == str(repo / "sub" / "pkg")
        assert _entries(outside) == THEIRS
    finally:
        agent.discard()


@by_descriptor
def test_link_put_at_the_lock_after_the_set_up_refuses_the_merge(tmp_path: Path) -> None:
    """A link put where the repository's lock file goes, once a worktree is set up, stops the merge.

    The merge is refused in words and the discard with the lock's
    error; nothing is made where the link leads, and the merge goes
    through once the link is gone.  Old code: the lock file was made
    where the link leads, and the merge and the discard ran under it.
    """
    repo = _make_repo(tmp_path / "repo")
    outside = _outside(tmp_path)
    agent = SorcarAgent("lock-after-set-up")
    agent.work_dir = str(repo)
    assert agent.create_worktree().startswith("Created worktree")
    (Path(agent.work_dir) / "new.txt").write_text("the task's work\n")
    lock = repo / ".git" / "kiss-reclaim.lock"
    lock.unlink()
    os.symlink(outside / "lock", lock)

    with pytest.raises(GitDirUnwritableError, match="cannot create the repository lock"):
        agent.discard()
    refused = agent.commit_and_merge()

    assert refused.startswith("Cannot merge: ") and "Nothing was merged" in refused, refused
    assert "could not be checked out again" in refused, refused
    assert _entries(outside) == THEIRS and not (repo / "new.txt").exists()
    lock.unlink()
    assert agent.commit_and_merge().startswith("Successfully merged branch")
    assert (repo / "new.txt").read_text() == "the task's work\n"


@by_descriptor
def test_worktree_is_removed_by_hand_through_no_link(tmp_path: Path) -> None:
    """With ``.kiss-worktrees`` a link, no worktree and no husk is deleted where it leads.

    Nor is a folder there, named as the link resolves, a husk of this
    repository.  Old code: a worktree that git does not remove, and a
    husk, went by ``rmtree`` of their paths: the folders of that name
    elsewhere.
    """
    repo = _make_repo(tmp_path / "repo")
    wt = _add_worktree(repo, repo / ".kiss-worktrees" / "kiss_wt-a", "kiss/wt-a")
    outside = _outside(tmp_path)
    for name in ("kiss_wt-a", "kiss_wt-husk"):
        (outside / name).mkdir()
        (outside / name / "theirs").write_text(SECRET)
    os.rename(repo / ".kiss-worktrees", tmp_path / "aside")
    os.symlink(outside, repo / ".kiss-worktrees")
    before = _entries(outside)

    GitWorktreeOps.remove(repo, wt)
    GitWorktreeOps.remove(repo, outside / "kiss_wt-husk")
    GitWorktreeOps.sweep_orphaned_state(repo)

    assert _entries(outside) == before


def test_folder_that_a_registration_written_by_hand_names_is_not_deleted(tmp_path: Path) -> None:
    """A folder elsewhere that the git dir registers as a worktree is not deleted by hand.

    Old code: a folder without ``.git`` at any path that git listed
    was taken for a corrupt worktree of the repository and deleted.
    """
    repo = _make_repo(tmp_path / "repo")
    outside = _outside(tmp_path)
    git(repo, "branch", "kiss/wt-x")
    admin = repo / ".git" / "worktrees" / "x"
    admin.mkdir(parents=True)
    (admin / "gitdir").write_text(f"{outside}/.git\n")
    (admin / "HEAD").write_text("ref: refs/heads/kiss/wt-x\n")
    (admin / "commondir").write_text("../..\n")
    (admin / "locked").write_text("")

    GitWorktreeOps.remove(repo, outside)

    assert _entries(outside) == THEIRS


@by_descriptor
def test_pointer_is_a_file_or_the_owners_link_to_one_and_never_a_pipe(tmp_path: Path) -> None:
    """A ``.git`` that is the owner's link to a pointer file is that pointer, as it is for git.

    Where nobody else can write: a link that another user could have
    put names no pointer (``test_git_guard.py``), nor does a way of
    links that git cannot follow.  A pipe at ``.git`` is not waited
    at.  Old code: the read of a pipe did not return.
    """
    repo = _make_repo(tmp_path / "repo")
    outside = _outside(tmp_path)
    (outside / "pointer").write_text(f"gitdir: {repo / '.git'}\n")
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    shutil.copy(outside / "pointer", checkout / ".git")
    assert repo_lock(checkout) is repo_lock(repo)  # the file itself is a pointer

    (checkout / ".git").unlink()
    os.symlink(outside / "pointer", checkout / ".git")
    assert repo_lock(checkout) is repo_lock(repo)

    (checkout / ".git").unlink()
    far = outside / "pointer"
    for step in range(64):  # more links than the system, and so git, follows to one file
        os.symlink(far, outside / f"link-{step}")
        far = outside / f"link-{step}"
    os.symlink(far, checkout / ".git")
    assert repo_lock(checkout) is not repo_lock(repo)

    (checkout / ".git").unlink()
    os.mkfifo(checkout / ".git")
    lock = "from pathlib import Path; from kiss.agents.sorcar.git_worktree import repo_lock"
    done = subprocess.run(
        [sys.executable, "-c", f"{lock}; repo_lock(Path({str(checkout)!r}))"],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry)},
        capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 0, done.stderr


@by_descriptor
@pytest.mark.parametrize(
    ("pointer", "swap"), [(".git", "open"), ("commondir", "open"), ("commondir", "")],
    ids=[".git, as it is opened", "commondir, as it is opened", "commondir, before the call"],
)
def test_pointer_is_read_in_its_folder_through_no_link(
    tmp_path: Path, pointer: str, swap: str
) -> None:
    """A link on the way to a pointer file, there before or put as it is opened, has none read.

    Before: the file was opened by its path, so the one of that name
    where the link leads was read, and the checkout took the lock of
    the repository that it names.
    """
    repo, other = _make_repo(tmp_path / "repo"), _make_repo(tmp_path / "other")
    wt = _add_worktree(repo, tmp_path / "wt", "kiss/wt-a")
    decoy = tmp_path / "decoy"  # as a checkout and as a git dir, it names the other repository
    decoy.mkdir()
    (decoy / ".git").write_text(f"gitdir: {other / '.git'}\n")
    (decoy / "commondir").write_text(f"{other / '.git'}\n")
    (decoy / "HEAD").write_text("ref: refs/heads/main\n")
    place = wt if pointer == ".git" else repo / ".git" / "worktrees" / "wt"
    if not swap:
        os.rename(place, tmp_path / "aside")
        os.symlink(decoy, place)

    lines = _act(
        swap, pointer, decoy, place,
        "from kiss.agents.sorcar.git_worktree import repo_lock\n"
        f"print(repo_lock(Path({str(wt)!r})) is repo_lock(Path({str(other)!r})))",
    )

    assert lines == ["False", "swapped" if swap else "not swapped"]


@by_descriptor
@pytest.mark.parametrize("linked", [False, True], ids=["as git keeps it", "a link put at it"])
def test_registration_of_a_worktree_is_read_through_no_link(tmp_path: Path, linked: bool) -> None:
    """A worktree that git does not remove goes by hand when its registration names it back.

    One whose registration lost its ``HEAD`` is such a worktree.  The
    registration is read where the repository keeps it, through no
    link: a link put at it vouches for no folder, and the worktree
    stays.  Before: it was read by the path that the worktree's own
    ``.git`` file names, the link followed.
    """
    repo = _make_repo(tmp_path / "repo")
    wt = _add_worktree(repo, repo / ".kiss-worktrees" / "kiss_wt-a", "kiss/wt-a")
    entry = repo / ".git" / "worktrees" / "kiss_wt-a"
    (entry / "HEAD").unlink()
    if linked:
        os.rename(entry, tmp_path / "aside")
        os.symlink(tmp_path / "aside", entry)

    GitWorktreeOps.remove(repo, wt)

    assert wt.exists() == linked


@by_descriptor
def test_git_dir_that_a_pointer_names_is_the_one_git_uses(tmp_path: Path) -> None:
    """A linked checkout and a submodule take the lock of the git dir their ``.git`` file names.

    Also when the file names it through a link above the repository (a
    disk that went elsewhere): no file is read through the link, and
    the place of a linked checkout's git dir says which one is shared.
    """
    sub, repo = _make_repo(tmp_path / "disk" / "sub"), _make_repo(tmp_path / "disk" / "repo")
    git(repo, "-c", "protocol.file.allow=always", "submodule", "add", str(sub), "sub")
    wt = _add_worktree(repo, tmp_path / "wt", "kiss/wt-a")

    assert repo_lock(wt) is repo_lock(repo)
    assert repo_lock(repo / "sub") is repo_lock(repo / ".git" / "modules" / "sub")
    assert repo_lock(repo / "sub") is not repo_lock(repo)

    os.rename(tmp_path / "disk", tmp_path / "elsewhere")
    os.symlink(tmp_path / "elsewhere", tmp_path / "disk")
    assert repo_lock(wt) is repo_lock(tmp_path / "elsewhere" / "repo")


def test_repository_reached_through_a_link_above_it_is_served(tmp_path: Path) -> None:
    """A link above the repository is no link in it: the plumbing works by that path."""
    real = _make_repo(tmp_path / "real" / "repo")
    (real / ".gitignore").write_text("node_modules/\n")
    (real / "pkg" / "node_modules").mkdir(parents=True)
    (real / "pkg" / "node_modules" / "m.js").write_text("")
    (real / "pkg" / "package.json").write_text("{}\n")
    _commit_all(real, "a package")
    (real / ".venv").mkdir()
    os.symlink(tmp_path / "real", tmp_path / "way")
    repo = tmp_path / "way" / "repo"
    wt = repo / ".kiss-worktrees" / "kiss_wt-w"

    assert GitWorktreeOps.create(repo, "kiss/wt-w", wt)
    assert GitWorktreeOps.save_preserve_marker(repo, "kiss/wt-w")
    assert GitWorktreeOps.load_preserve_marker(repo, "kiss/wt-w")
    assert GitWorktreeOps.link_node_modules(repo, wt) == [Path("pkg/node_modules")]
    assert (wt / "pkg" / "node_modules" / "m.js").exists()
    assert GitWorktreeOps.block_own_environment(repo, wt)
    assert (wt / ".venv").is_file()
    lines = (real / ".git" / "info" / "exclude").read_text().split("\n")
    assert "node_modules" in lines and ".venv" in lines
    (wt / ".git").unlink()  # a corrupt worktree: git does not remove it, the daemon does
    GitWorktreeOps.remove(repo, wt)
    assert not wt.exists()
    assert GitWorktreeOps.delete_branch(repo, "kiss/wt-w")
    assert GitWorktreeOps.load_preserve_marker(repo, "kiss/wt-w") is False


# -- The owner's own layout: a checkout whose ``.git`` is a link to its git dir -----------------
#
# The ``repo`` tool keeps the git dir of a project in ``.repo/projects`` and puts a relative link
# at the checkout's ``.git``; git follows it.  Where nobody else can write, the daemon takes the
# git dir that the link names, once, and goes on below it through no link.  What a guest's task
# gets, and the owner where somebody else can write: singularity/tests/server/test_git_guard.py.


def _keep_git_dir_apart(repo: Path, also: tuple[str, ...] = ()) -> Path:
    """Lay *repo* out as the ``repo`` tool does and return its git dir.

    The git dir goes to ``.repo/projects`` with a relative link at
    ``.git``; its ``hooks``, ``objects`` and ``rr-cache`` are relative
    links to ``.repo/project-objects``, which git follows and the
    daemon itself never opens.  *also* names what else is linked there.
    """
    kept = repo.parent / ".repo" / "projects" / f"{repo.name}.git"
    shared = repo.parent / ".repo" / "project-objects" / f"{repo.name}.git"
    kept.parent.mkdir(parents=True)
    shared.mkdir(parents=True)
    os.rename(repo / ".git", kept)
    os.symlink(os.path.relpath(kept, repo), repo / ".git")
    (kept / "rr-cache").mkdir()
    for name in ("hooks", "objects", "rr-cache", *also):
        os.rename(kept / name, shared / name)
        os.symlink(os.path.relpath(shared / name, kept), kept / name)
    return kept


def _waited() -> None:
    raise AssertionError("waited for the lock that this thread holds under another name")


def _takes_the_lock(repo: Path, kept: Path) -> None:
    """One lock for the checkout and its worktree: a file of the git dir, named one way."""
    wt = _add_worktree(repo, repo / ".kiss-worktrees" / "kiss_wt-a", "kiss/wt-a")
    with _reclaim_process_lock(repo), open(kept / "kiss-reclaim.lock") as second:
        assert not lock_exclusive(second, blocking=False)
        with _reclaim_process_lock(wt, _waited):
            pass
    assert repo_lock(repo) is repo_lock(wt) is repo_lock(kept)


def _sets_a_worktree_up(repo: Path, kept: Path) -> None:
    """A worktree is made with its links, its blockers, its work folder and the exclude lines."""
    (repo / ".gitignore").write_text("node_modules/\n")
    (repo / "pkg" / "node_modules").mkdir(parents=True)
    (repo / "pkg" / "node_modules" / "m.js").write_text("")
    (repo / "pkg" / "package.json").write_text("{}\n")
    _commit_all(repo, "a package")
    (repo / ".venv").mkdir()
    wt = repo / ".kiss-worktrees" / "kiss_wt-w"
    assert GitWorktreeOps.create(repo, "kiss/wt-w", wt)
    GitWorktreeOps.ensure_excluded(repo)
    assert GitWorktreeOps.link_node_modules(repo, wt) == [Path("pkg/node_modules")]
    assert (wt / "pkg" / "node_modules" / "m.js").exists()
    assert GitWorktreeOps.block_own_environment(repo, wt)
    assert (wt / ".venv").is_file()
    GitWorktreeOps.make_work_dir(repo, wt, wt / "pkg" / "new")
    assert (wt / "pkg" / "new").is_dir()
    lines = (kept / "info" / "exclude").read_text().split("\n")
    assert {".kiss-worktrees/", "node_modules", ".venv"} <= set(lines), lines


def _keeps_a_branch_for_review(repo: Path, kept: Path) -> None:
    """The keep marker of a branch is saved in the git dir, seen there and removed."""
    assert GitWorktreeOps.save_preserve_marker(repo, "kiss/wt-k")
    assert [marker.name for marker in (kept / "kiss-preserve").iterdir()] == ["kiss%2Fwt-k"]
    assert GitWorktreeOps.load_preserve_marker(repo, "kiss/wt-k")
    GitWorktreeOps.remove_preserve_marker(repo, "kiss/wt-k")
    assert GitWorktreeOps.load_preserve_marker(repo, "kiss/wt-k") is False
    assert not list((kept / "kiss-preserve").iterdir())


def _removes_a_worktree_by_hand(repo: Path, kept: Path) -> None:
    """A worktree that git does not remove goes by hand: its registration names it back."""
    wt = _add_worktree(repo, repo / ".kiss-worktrees" / "kiss_wt-h", "kiss/wt-h")
    (kept / "worktrees" / "kiss_wt-h" / "HEAD").unlink()
    GitWorktreeOps.remove(repo, wt)
    assert not wt.exists() and not (kept / "worktrees" / "kiss_wt-h").exists()


def _reclaims_an_orphan(repo: Path, kept: Path) -> None:
    """The worktree of a task that died is merged into the checkout by the next reclaim."""
    wt = _add_worktree(repo, repo / ".kiss-worktrees" / "kiss_wt-o", "kiss/wt-o")
    (wt / "left.txt").write_text("left by a task that died\n")
    assert GitWorktreeOps.reclaim_orphaned_worktrees(repo) == 1
    assert (repo / "left.txt").read_text() == "left by a task that died\n"
    assert not wt.exists() and not (kept / "worktrees").exists()


def _task_in_a_worktree(repo: Path) -> tuple[SorcarAgent, Path]:
    """Give a task of *repo* its worktree and a new file in it; return the task and the worktree."""
    agent = SorcarAgent("the-owners-layout")
    agent.work_dir = str(repo)
    assert agent.create_worktree().startswith("Created worktree")
    wt = Path(agent.work_dir)
    assert wt.parent == repo / ".kiss-worktrees"
    (wt / "new.txt").write_text("the task's work\n")
    return agent, wt


def _merges_a_task(repo: Path, kept: Path) -> None:
    """A task gets its worktree, and its change arrives in the checkout with the merge."""
    agent, wt = _task_in_a_worktree(repo)
    assert agent.commit_and_merge().startswith("Successfully merged branch")
    assert (repo / "new.txt").read_text() == "the task's work\n"
    assert not wt.exists() and not (kept / "worktrees").exists()


def _discards_a_task(repo: Path, kept: Path) -> None:
    """A discarded task's worktree and branch go; nothing of it arrives in the checkout."""
    agent, wt = _task_in_a_worktree(repo)
    agent.discard()
    assert not wt.exists() and not (repo / "new.txt").exists()
    assert not list((kept / "refs" / "heads" / "kiss").glob("wt-*"))


@pytest.mark.parametrize(
    "served",
    [
        _takes_the_lock, _sets_a_worktree_up, _keeps_a_branch_for_review,
        _removes_a_worktree_by_hand, _reclaims_an_orphan, _merges_a_task, _discards_a_task,
    ],
)
def test_checkout_whose_git_is_the_owners_link_is_served(
    tmp_path: Path, served: Callable[[Path, Path], None]
) -> None:
    """A checkout whose ``.git`` is a link of the owner's alone works as one that holds its git dir.

    Before: the link was refused as one that a program of somebody
    else put there: the git dir took no lock
    (``GitDirUnwritableError``), so no worktree was made, no marker
    kept, no line excluded.
    """
    repo = _make_repo(tmp_path / "checkout")
    served(repo, _keep_git_dir_apart(repo))


def _as_git_new_workdir(repo: Path) -> tuple[Path, Path]:
    """Make a second checkout of *repo* as ``git-new-workdir`` does; return it and its ``info``.

    Its ``.git`` is a folder whose entries are links to those of
    *repo*'s git dir, ``info`` among them; ``HEAD`` and the index are
    its own.
    """
    new = repo.parent / "new-workdir"
    (new / ".git" / "logs").mkdir(parents=True)
    for name in ("config", "refs", "logs/refs", "objects", "info", "hooks", "packed-refs",
                 "remotes", "rr-cache", "svn"):
        os.symlink(repo / ".git" / name, new / ".git" / name)
    shutil.copy(repo / ".git" / "HEAD", new / ".git" / "HEAD")
    git(new, "checkout", "-q", "-f", "-B", "work")
    return new, repo / ".git" / "info"


def _as_an_older_repo_tool(repo: Path) -> tuple[Path, Path]:
    """Lay *repo* out as the ``repo`` tool did up to 2.19, ``info`` shared too; return both."""
    kept = _keep_git_dir_apart(repo, also=("info",))
    return repo, kept.parent.parent / "project-objects" / kept.name / "info"


@by_descriptor
@pytest.mark.parametrize("lay_out", [_as_git_new_workdir, _as_an_older_repo_tool])
def test_git_dir_whose_info_is_the_owners_link_is_served(
    tmp_path: Path, lay_out: Callable[[Path], tuple[Path, Path]]
) -> None:
    """A git dir whose ``info`` is a link of the owner's alone gets its line where git reads it.

    Before: the link was refused (``NotADirectoryError``), so nothing
    was excluded and the worktree of a task that died was not merged
    by the reclaim that a later task's set-up runs.
    """
    checkout, info = lay_out(_make_repo(tmp_path / "repo"))
    wt = _add_worktree(checkout, checkout / ".kiss-worktrees" / "kiss_wt-o", "kiss/wt-o")
    (wt / "left.txt").write_text("left by a task that died\n")

    assert GitWorktreeOps.reclaim_orphaned_worktrees(checkout) == 1

    assert (checkout / "left.txt").read_text() == "left by a task that died\n"
    assert ".kiss-worktrees/" in (info / "exclude").read_text().split("\n")


# -- A Stop of the tool call as a folder or a file is opened ------------------------------------
#
# What goes by descriptor holds one between the open and the statement that closes it.  The
# Stop of a tool call is an exception raised in its thread as a call returns: raised as an open
# returns, it found the descriptor a bare number that nothing closed, for the life of the daemon.


def _descriptors(tree: Path) -> list[str]:
    """Return what the open descriptors of this process name on the way to *tree* and below it."""
    named = []
    for fd in os.listdir("/proc/self/fd"):
        with contextlib.suppress(OSError):  # the descriptor of the listing itself, closed since
            path = Path(os.readlink(f"/proc/self/fd/{fd}"))
            if path in (tree, *tree.parents) or tree in path.parents:
                named.append(str(path))
    return sorted(named)


class _StopAsADescriptorReturns:
    """A profile function: the Stop, as the *nth* descriptor the worktree code opens returns."""

    def __init__(self, nth: int) -> None:
        self.left = nth
        self.stopped = False

    def __call__(self, frame: FrameType, event: str, called: object) -> None:
        if self.stopped or event != "c_return" or called not in (os.open, os.dup):
            return
        if frame.f_code.co_filename != git_worktree.__file__:
            return
        if self.left:
            self.left -= 1
            return
        self.stopped = True
        sys.setprofile(None)
        inject_async_exception(threading.get_ident(), ToolCallInterrupted)


def _sweeps(repo: Path, _nth: int) -> None:
    GitWorktreeOps.sweep_orphaned_state(repo)


def _excludes(repo: Path, _nth: int) -> None:
    GitWorktreeOps.ensure_excluded(repo)


def _keeps_a_branch(repo: Path, _nth: int) -> None:
    GitWorktreeOps.save_preserve_marker(repo, "kiss/wt-m")
    GitWorktreeOps.load_preserve_marker(repo, "kiss/wt-m")
    GitWorktreeOps.remove_preserve_marker(repo, "kiss/wt-m")


def _shares_the_checkout(repo: Path, nth: int) -> None:
    wt = repo / ".kiss-worktrees" / f"kiss_wt-{nth}"
    wt.mkdir(parents=True)
    GitWorktreeOps.link_node_modules(repo, wt)
    GitWorktreeOps.block_own_environment(repo, wt)
    GitWorktreeOps.make_work_dir(repo, wt, wt / "a" / "b")


def _reads_a_pointer(repo: Path, _nth: int) -> None:
    repo_lock(repo.parent / "linked")


def _merges(repo: Path, _nth: int) -> None:
    git(repo, "reset", "-q", "--hard", "before")
    git(repo, "clean", "-q", "-fd")
    GitWorktreeOps.squash_merge(repo, "kiss/wt-m", None)


def _copies_dirty_state(repo: Path, _nth: int) -> None:
    """Copy dirty state of every kind the copier opens: nested, renamed, a folder, a link."""
    if not (repo / "pkg").is_dir():  # once: the tracked files, then what dirties them
        (repo / "pkg" / "deep").mkdir(parents=True)
        (repo / "pkg" / "deep" / "message.txt").write_text("as committed\n")
        (repo / "was-a-file").write_text("as committed\n")
        (repo / "old-name.txt").write_text("renamed below\n")
        _commit_all(repo, "files to dirty")
        git(repo, "mv", "old-name.txt", "new-name.txt")
        (repo / "was-a-file").unlink()
        (repo / "was-a-file" / "inner").mkdir(parents=True)
        (repo / "was-a-file" / "inner" / "x.txt").write_text("in a folder\n")
        (repo / "was-a-file" / "to-x").symlink_to("inner/x.txt")
        (repo / "pkg" / "deep" / "message.txt").write_text("edited\n")
    linked = repo.parent / "linked"
    assert GitWorktreeOps.copy_dirty_state(repo, linked)
    assert (linked / "pkg" / "deep" / "message.txt").read_text() == "edited\n"
    assert (linked / "was-a-file" / "inner" / "x.txt").read_text() == "in a folder\n"
    assert os.readlink(linked / "was-a-file" / "to-x") == "inner/x.txt"
    assert (linked / "new-name.txt").read_text() == "renamed below\n"


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="open descriptors: read from /proc")
@pytest.mark.parametrize(
    "act",
    [
        _sweeps, _excludes, _keeps_a_branch, _shares_the_checkout, _reads_a_pointer, _merges,
        _copies_dirty_state,
    ],
)
def test_stop_as_a_descriptor_is_opened_leaves_none_open(
    tmp_path: Path, act: Callable[[Path, int], None]
) -> None:
    """A Stop raised as the worktree code opens a folder or a file leaves no descriptor open.

    *act* is run again and again, the Stop landing as each descriptor
    it opens returns from its open, in turn, until a run opens them
    all.  Before: every one of them stayed open.
    """
    repo = _repo_with_task_branch(tmp_path)
    for name in (".venv", "node_modules"):
        (repo / name).mkdir()
    (repo / ".gitignore").write_text(".venv\nnode_modules\n")
    _commit_all(repo, "folders of the checkout")
    git(repo, "tag", "before")
    git(repo, "worktree", "add", "-q", "-b", "linked", str(tmp_path / "linked"))
    nth = 0
    while True:
        before = _descriptors(tmp_path)
        stop = _StopAsADescriptorReturns(nth)
        sys.setprofile(stop)
        try:
            act(repo, nth)
            raised = False
        except ToolCallInterrupted:
            raised = True
        finally:
            sys.setprofile(None)
        assert (raised, _descriptors(tmp_path)) == (stop.stopped, before), f"descriptor {nth}"
        if not stop.stopped:
            break
        nth += 1
    assert nth, "the act opened no descriptor: no Stop landed"
