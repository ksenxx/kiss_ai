# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regressions for ``sorcar/git_worktree.py``.

Covers audit findings:

* **R4** — ``GitWorktreeOps.remove()`` / ``prune()`` mutate the shared
  worktree registry but were called without ``repo_lock`` from the
  teardown path, so they could run while another tab held the lock for
  ``worktree add`` / ``stash`` / ``checkout`` / ``cherry-pick``.
* **R5** — ``_append_info_line``'s read-then-append was guarded only by
  an in-process lock, so two Sorcar PROCESSES duplicated the entry in
  ``info/exclude`` / ``info/attributes``.
* **I2** — the cleanup of a failed merge: what git applied is taken
  back, what the user saved meanwhile is left alone (up to the moment
  git itself writes the files), and no merge is attempted into a git
  operation of their own (a cherry-pick sequence, a merge, a rebase).
* **LOCKKEY** — ``repo_lock`` is one lock per repository, whichever of
  its checkouts names it.
* **I3** — ``.splitlines()`` + ``.strip()`` on git-emitted paths and on
  git-config values.
* **D1** — ``reclaim_orphaned_worktrees`` re-staged before ``commit_all``
  and re-inlined ``cleanup_partial``.

Every test uses REAL temporary git repositories, REAL threads and REAL
child processes.  No mocks, patches or doubles.
"""

from __future__ import annotations

import contextlib
import itertools
import multiprocessing
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.git_worktree import (
    _GIT_TIMEOUT_SECONDS,
    GitWorktree,
    GitWorktreeOps,
    MergeResult,
    _conflicted_merges,
    _file_id,
    _git,
    _git_common_dir,
    _locked_index,
    _open_file,
    repo_lock,
)
from kiss.agents.sorcar.merge_conflict_resolver import resolve_merge_conflict
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core.locked import locked_call
from kiss.core.processes import run_process_group
from kiss.tests.agents.sorcar.conftest import HERMETIC_GIT
from kiss.tests.conftest import posix_only, source_pinned_env
from kiss.tests.lock_injection import inject
from kiss.tests.server.pause import Pause

_RACE_DELAY_ENV = "KISS_RACE_DELAY"


def _checked_out(repo: Path) -> set[str]:
    """The branches checked out in any worktree of *repo* (the sweep's in-use set)."""
    return {branch for _wt_dir, branch in GitWorktreeOps.registered_worktrees(repo)}


def _run(
    *args: str, cwd: Path, check: bool = True, **env: str,
) -> subprocess.CompletedProcess[str]:
    """Run hermetic, bounded git in *cwd* (60 s, its process group killed) with *env* added.

    Raises :exc:`subprocess.CalledProcessError` on failure unless *check* is false.
    """
    result = run_process_group(
        ["git", "-C", str(cwd), *args], 60, env={**os.environ, **HERMETIC_GIT, **env},
    )
    if check:
        result.check_returncode()
    return result


def _make_repo(path: Path) -> Path:
    """Create a git repo at *path* with one initial commit on ``main``.

    No git template is used (the inherited ``GIT_TEMPLATE_DIR`` or the
    installed one): ``.git/info`` and ``.git/hooks`` are made empty here.
    """
    path.mkdir(parents=True, exist_ok=True)
    _run("init", "-q", "--template=", "-b", "main", cwd=path)
    (path / ".git" / "info").mkdir(exist_ok=True)
    (path / ".git" / "hooks").mkdir(exist_ok=True)
    _run("config", "user.email", "t@t.com", cwd=path)
    _run("config", "user.name", "T", cwd=path)
    _run("config", "commit.gpgsign", "false", cwd=path)
    # The product's git runs with the developer's config: only this repo's hooks run.
    _run("config", "core.hooksPath", str(path / ".git" / "hooks"), cwd=path)
    (path / "f.txt").write_text("a\n")
    (path / "g.txt").write_text("x\n")
    _run("add", "-A", cwd=path)
    _run("commit", "-m", "initial", cwd=path)
    return path


@contextlib.contextmanager
def _scoped_env(name: str, value: str | None) -> Iterator[None]:
    """Set *name* to *value* (unset it for None) in the block; restore its exact prior state."""
    prior = os.environ.get(name)
    try:
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
        yield
    finally:
        if prior is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = prior


def _old_git_path(tmp: Path) -> str:
    """A ``PATH`` whose ``git`` refuses ``merge-tree`` as a Git older than 2.38 does."""
    shim = tmp / "bin" / "git"
    shim.parent.mkdir(exist_ok=True)
    shim.write_text(
        '#!/bin/sh\ncase " $* " in *" merge-tree "*) exit 129 ;; esac\n'
        f'exec {shlex.quote(shutil.which("git") or "")} "$@"\n'
    )
    shim.chmod(0o755)
    return f"{shim.parent}{os.pathsep}{os.environ['PATH']}"


def _launched_resolver(parent_agent: object, prompt: str, repo: Path) -> None:
    """Stand-in for the merge agent: record that it was launched on *repo*."""
    (repo / ".git" / "resolver-launched").touch()


def _settling_resolver(parent_agent: object, prompt: str, repo: Path) -> None:
    """Stand-in for the merge agent: settle the conflict in ``f.txt`` and stage it."""
    (repo / "f.txt").write_text("settled\n")
    _run("add", "f.txt", cwd=repo)


class SaveBeforeGitWrites:
    """A :class:`Pause` matcher on ``_git``: an editor saves *path* as git is asked to write files.

    Once, on the entry of the first git command that writes working
    files (``reset --merge`` / ``--hard``, ``read-tree -u``, or one of
    *commands*): after every look the merge itself takes at the tree,
    so only git's own check of the file can see the save.
    """

    def __init__(
        self, path: Path, commands: frozenset[str] = frozenset({"restore", "rm", "checkout"}),
    ) -> None:
        self.path = path
        self.commands = commands
        self.saved = False

    def __call__(self, frame_locals: dict[str, Any]) -> bool:
        args = frame_locals.get("args", ())
        repo = Path(frame_locals["cwd"])
        if not self.path.is_relative_to(repo):
            return False  # preparation in the detached fallback is not live publication
        writing = ("read-tree" in args and "-u" in args) or "checkout-index" in args
        if self.commands != APPLYING:
            writing = writing and (repo / ".git" / "AUTO_MERGE").exists()
        if not self.saved and (
            args[:2] in (("reset", "--merge"), ("reset", "--hard"))
            or writing or self.commands & set(args)
        ):
            self.saved = True
            with self.path.open("a") as file:
                file.write("saved since\n")
        return False


APPLYING = frozenset({"merge", "cherry-pick"})
"""The :class:`SaveBeforeGitWrites` commands that write a merge into the tree."""


class SaveAsGitCreates:
    """A :class:`Pause` matcher on ``_git``: *path* is saved as git is asked to create files.

    Once, with the bytes *text*, on the entry of the first
    ``checkout-index`` in the checkout of *path*; with *stop* the
    runner's Stop lands on the entering thread too, before git runs.
    """

    def __init__(self, path: Path, text: str, *, stop: bool) -> None:
        self.path = path
        self.text = text
        self.stop = stop
        self.saved = False

    def __call__(self, frame_locals: dict[str, Any]) -> bool:
        if (
            not self.saved
            and "checkout-index" in frame_locals.get("args", ())
            and self.path.is_relative_to(Path(frame_locals["cwd"]))
        ):
            self.saved = True
            self.path.write_text(self.text)
            if self.stop:
                inject(threading.current_thread())
        return False


def _stage_a_child(frame_locals: dict[str, Any]) -> bool:
    """Stage a descendant after preparation, then remove its only working copy."""
    repo = Path(frame_locals["repo"])
    marker = repo / ".git" / "user-staged"
    if not marker.exists():
        marker.touch()
        path = repo / "shape" / "new"
        path.write_text("PRIVATE\n")
        _run("add", "shape/new", cwd=repo)
        path.unlink()
    return False


def _stage_as_git_commits(frame_locals: dict[str, Any]) -> bool:
    """A :class:`Pause` matcher on ``_git``: the user stages work as git is asked to commit."""
    if frame_locals.get("args", ())[:1] == ("commit",):
        repo = Path(frame_locals["cwd"])
        (repo / "u.txt").write_text("staged since\n")
        (repo / "new.txt").write_text("new\n")
        _run("add", "u.txt", "new.txt", cwd=repo)
    return False


def _commit_as_git_applies(frame_locals: dict[str, Any]) -> bool:
    """A :class:`Pause` matcher on ``_git``: the user commits as git is asked to write the merge."""
    args = frame_locals.get("args", ())
    if "read-tree" in args and "-u" in args:
        repo = Path(frame_locals["cwd"])
        if (repo / "u.txt").read_text() != "committed since\n":
            (repo / "u.txt").write_text("committed since\n")
            _run("commit", "-am", "the user's", cwd=repo)
    return False


def _commit_as_git_commits(frame_locals: dict[str, Any]) -> bool:
    """A :class:`Pause` matcher on ``_git``: the user commits a file as git is asked to commit."""
    if frame_locals.get("args", ())[:1] == ("commit",):
        repo = Path(frame_locals["cwd"])
        (repo / "u.txt").write_text("committed since\n")
        _run("commit", "-m", "the user's", "--", "u.txt", cwd=repo)
    return False


def _switch_as_git_names_the_merge(frame_locals: dict[str, Any]) -> bool:
    """A :class:`Pause` matcher on ``_git``: the user switches to a branch on the same commit."""
    if frame_locals.get("args", ())[:2] == ("update-ref", "AUTO_MERGE"):
        _run("switch", "other", cwd=Path(frame_locals["cwd"]))
    return False


def _switch_as_the_merge_is_applied(frame_locals: dict[str, Any]) -> bool:
    """A :class:`Pause` matcher on ``_apply_branch``: the user switches to ``other`` first."""
    _run("switch", "other", cwd=frame_locals["repo"])
    return False


def _rewind_as_the_merge_is_applied(frame_locals: dict[str, Any]) -> bool:
    """A :class:`Pause` matcher on ``_apply_branch``: the user takes the last commit off first."""
    _run("reset", "--hard", "HEAD~1", cwd=frame_locals["repo"])
    return False


class StopOnceTheChangedFilesAreWritten:
    """A :class:`Pause` matcher on ``_git``: the runner's Stop before git notes the new files.

    Once: that ``read-tree -m`` of two trees, without ``-u``, follows
    the one that wrote the changed files.
    """

    def __init__(self) -> None:
        self.stopped = False

    def __call__(self, frame_locals: dict[str, Any]) -> bool:
        if not self.stopped and frame_locals.get("args", ())[-4:-2] == ("read-tree", "-m"):
            self.stopped = True
            inject(threading.current_thread())
        return False


class SwitchAsAbortReads:
    """A :class:`Pause` matcher on ``_tree_with_files``: the user's ``git switch other``.

    Run as the abort of a conflicted merge reads the files it takes
    back; ``switched`` is how that git ended.
    """

    def __init__(self) -> None:
        self.switched: subprocess.CompletedProcess[str] | None = None

    def __call__(self, frame_locals: dict[str, Any]) -> bool:
        self.switched = _run("switch", "other", cwd=frame_locals["repo"], check=False)
        return False


class ReplaceAsGitCreates:
    """A :class:`Pause` matcher on ``_git``: a save through a temporary file, as git creates.

    On the entry of the ``checkout-index`` of *blocked*, the file git
    made at *made* is replaced by another one with the same bytes, and
    *blocked* is occupied.
    """

    def __init__(self, made: Path, blocked: Path) -> None:
        self.made = made
        self.blocked = blocked

    def __call__(self, frame_locals: dict[str, Any]) -> bool:
        args = frame_locals.get("args", ())
        if "checkout-index" in args and args[-1] == self.blocked.name and self.made.exists():
            copy = self.made.with_name("saved-copy")
            copy.write_bytes(self.made.read_bytes())
            os.replace(copy, self.made)
            self.blocked.write_text("the user's\n")
        return False


def _delete_as_its_inode_is_read(frame_locals: dict[str, Any]) -> bool:
    """A :class:`Pause` matcher on ``_file_id``: the user deletes the file git just made."""
    frame_locals["path"].unlink(missing_ok=True)
    return False


class _Merge(threading.Thread):
    """Squash-merges ``kiss/wt-a`` into *repo* and keeps whatever that raised."""

    def __init__(self, repo: Path) -> None:
        super().__init__(daemon=True)
        self.repo = repo
        self.raised: BaseException | None = None

    def run(self) -> None:
        try:
            GitWorktreeOps.squash_merge_branch(self.repo, "kiss/wt-a")
        except BaseException as exc:
            self.raised = exc


class _Call(threading.Thread):
    """Runs *target*, then logs ``op-done`` in *order*; keeps whatever it raised."""

    def __init__(self, target: Callable[[], object], order: list[str]) -> None:
        super().__init__(name="repo-lock-operation", daemon=True)
        self.target = target
        self.order = order
        self.raised: BaseException | None = None

    def run(self) -> None:
        try:
            self.target()
            self.order.append("op-done")
        except BaseException as exc:
            self.raised = exc


def _append_worker(repo_str: str, barrier, iterations: int) -> None:
    """Child process: hammer ``ensure_scratch_merge_driver`` on one repo."""
    from kiss.agents.sorcar.git_worktree import GitWorktreeOps as Ops

    repo = Path(repo_str)
    barrier.wait(timeout=60)  # a peer that never arrives breaks it instead of hanging
    for _ in range(iterations):
        Ops.ensure_scratch_merge_driver(repo)


class RemoveTakesRepoLockTest(unittest.TestCase):
    """R4: teardown must serialise against other tabs' git sequences."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss_e_r4_"))
        self.repo = _make_repo(self.tmp / "repo")
        self.wt_dir = self.repo / ".kiss-worktrees" / "kiss_wt-a"
        self.assertTrue(
            GitWorktreeOps.create(self.repo, "kiss/wt-a", self.wt_dir)
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _assert_serialised(self, operation) -> None:
        """Assert *operation* takes ``repo_lock`` and so cannot run while another holder has it.

        The lock is held until *operation*'s thread is seen asking
        ``locked_call`` for that very lock; only then is it released.
        """
        lock = repo_lock(self.repo)
        asking = threading.Event()
        order: list[str] = []
        op_thread = _Call(operation, order)

        def asks_for_the_lock(frame_locals: dict[str, Any]) -> bool:
            if threading.current_thread() is op_thread and frame_locals["lock"] is lock:
                asking.set()
            return False

        with Pause(locked_call.__code__, asks_for_the_lock):
            lock.acquire()
            try:
                op_thread.start()
                saw_it_ask = asking.wait(timeout=60)
                order.append("lock-released")
            finally:
                lock.release()
            op_thread.join(timeout=60)
        self.assertTrue(saw_it_ask, "the operation never asked for the repository's lock")
        self.assertFalse(op_thread.is_alive(), "the operation did not end once the lock was free")
        if op_thread.raised is not None:
            raise op_thread.raised
        self.assertEqual(order, ["lock-released", "op-done"])

    def test_remove_waits_for_repo_lock(self) -> None:
        """``remove()`` blocks until the other tab releases the lock."""
        self._assert_serialised(
            lambda: GitWorktreeOps.remove(self.repo, self.wt_dir)
        )
        self.assertFalse(self.wt_dir.exists())

    def test_prune_waits_for_repo_lock(self) -> None:
        """``prune()`` blocks until the other tab releases the lock."""
        self._assert_serialised(lambda: GitWorktreeOps.prune(self.repo))

    def test_remove_is_reentrant_for_an_existing_lock_holder(self) -> None:
        """A caller already holding ``repo_lock`` must not deadlock (bounded on its own thread)."""

        def remove_holding_the_lock() -> None:
            with repo_lock(self.repo):
                GitWorktreeOps.remove(self.repo, self.wt_dir)

        order: list[str] = []
        caller = _Call(remove_holding_the_lock, order)
        caller.start()
        caller.join(timeout=60)
        self.assertFalse(caller.is_alive(), "remove() deadlocked under its caller's lock")
        if caller.raised is not None:
            raise caller.raised
        self.assertEqual(order, ["op-done"])
        self.assertFalse(self.wt_dir.exists())

    def test_every_checkout_of_a_repository_takes_the_same_lock(self) -> None:
        """A linked worktree, and a checkout whose git dir is kept apart, name one lock."""
        self.assertIs(repo_lock(self.wt_dir), repo_lock(self.repo))
        # A ``.git`` file is read as git reads it. A carriage return in the git dir's name
        # is part of the name; the line ends after the path, however many, are not; the
        # path ends at a NUL.
        meta_name = "meta" if os.name == "nt" else "me\rta"
        apart, meta, linked = self.tmp / "apart", self.tmp / meta_name, self.tmp / "linked"
        unseen = self.tmp / "unseen"
        _run("init", "-q", "-b", "main", f"--separate-git-dir={meta}", str(apart), cwd=self.tmp)
        identity = ("-c", "user.name=T", "-c", "user.email=t@t.com")
        _run(*identity, "commit", "--allow-empty", "-m", "initial", cwd=apart)
        _run("worktree", "add", "-q", "-b", "side", str(linked), cwd=apart)
        _run("worktree", "add", "-q", "-b", "unseen", str(unseen), cwd=apart)
        with (linked / ".git").open("ab") as pointer:
            pointer.write(b"\r\n")
        pointer_path = unseen / ".git"
        named = pointer_path.read_bytes().removesuffix(b"\n")
        with pointer_path.open("r+b") as pointer:
            pointer.write(named + b"\0not read\n")
            pointer.truncate()
        lock = repo_lock(apart)
        self.assertIs(repo_lock(linked), lock)
        self.assertIs(repo_lock(meta), lock)
        self.assertIsNot(repo_lock(self.repo), lock)
        # Each path is locked as the repository git itself finds from it: a worktree's
        # own git dir, and a ``.git`` that is no git dir, which git looks past.
        stray = self.repo / ".kiss-worktrees" / "stray"
        (stray / ".git").mkdir(parents=True)
        for path in (self.repo / ".git" / "worktrees" / "kiss_wt-a", stray, linked, unseen):
            probe = run_process_group(
                ["git", "-C", str(path), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                60, env={**os.environ, **HERMETIC_GIT}, text=False,
            )  # as bytes: read as text, the carriage return in the name is a line end
            probe.check_returncode()
            shared = probe.stdout
            self.assertIs(repo_lock(path), repo_lock(Path(os.fsdecode(shared)[:-1])), path)
        # So does a path below a checkout, as git looks upwards; one in no repository
        # (below a ``.git`` file that names no path, even) is locked by itself.
        self.assertIs(repo_lock(self.repo / "below" / "it"), repo_lock(self.repo))
        (self.tmp / ".git").write_bytes(b"gitdir: \0")
        self.assertIs(repo_lock(self.tmp / "gone"), repo_lock(self.tmp / "gone"))
        self.assertIsNot(repo_lock(self.tmp / "gone"), repo_lock(self.repo))
        # The repository is told from its files, not asked of a git that can fail (a
        # config it cannot parse): no checkout, locked before or not, takes another lock.
        (meta / "config").write_text("[broken\n")
        self.assertIs(repo_lock(linked), lock)
        self.assertIs(repo_lock(unseen), lock)

    def test_remove_refuses_the_main_working_tree(self) -> None:
        """The main tree is never removed, even under the new lock."""
        GitWorktreeOps.remove(self.repo, self.repo)
        self.assertTrue((self.repo / "f.txt").exists())

    def test_remove_prunes_when_directory_is_already_gone(self) -> None:
        """A vanished worktree directory still gets unregistered."""
        shutil.rmtree(self.wt_dir)
        GitWorktreeOps.remove(self.repo, self.wt_dir)
        self.assertNotIn("kiss/wt-a", _checked_out(self.repo))

    def test_remove_falls_back_to_rmtree_for_a_corrupt_worktree(self) -> None:
        """A worktree git refuses to remove is deleted directly."""
        (self.wt_dir / ".git").unlink()
        (self.wt_dir / ".git").mkdir()
        GitWorktreeOps.remove(self.repo, self.wt_dir)
        self.assertFalse(self.wt_dir.exists())

    def test_remove_spares_a_project_begun_where_a_worktree_was_moved_from(self) -> None:
        """A worktree moved aside by hand stays listed at its old path: what is there now is not it.

        Git refuses to remove the project begun there, and the direct
        deletion took the listing for leave to delete it.
        """
        self.assertTrue(GitWorktreeOps._is_linked_worktree(self.repo, self.wt_dir))
        self.wt_dir.rename(self.tmp / "moved")

        for git_dir in (None, self.tmp / "apart.git"):
            with self.subTest(git_dir=git_dir):
                apart = [f"--separate-git-dir={git_dir}"] if git_dir else []
                _run("init", "-q", "-b", "main", *apart, str(self.wt_dir), cwd=self.tmp)
                (self.wt_dir / "save.txt").write_text("another project's\n")

                GitWorktreeOps.remove(self.repo, self.wt_dir)

                self.assertEqual((self.wt_dir / "save.txt").read_text(), "another project's\n")
                self.assertEqual(
                    _run("symbolic-ref", "HEAD", cwd=self.wt_dir).stdout, "refs/heads/main\n",
                )
            shutil.rmtree(self.wt_dir)


class AppendInfoLineCrossProcessTest(unittest.TestCase):
    """R5: the info/ plumbing files must not accrue duplicate lines."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss_e_r5_"))
        self.repo = _make_repo(self.tmp / "repo")
        self._saved_delay = os.environ.get(_RACE_DELAY_ENV)
        os.environ[_RACE_DELAY_ENV] = "0.05"

    def tearDown(self) -> None:
        if self._saved_delay is None:
            os.environ.pop(_RACE_DELAY_ENV, None)
        else:
            os.environ[_RACE_DELAY_ENV] = self._saved_delay
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_concurrent_processes_append_each_line_once(self) -> None:
        """Two real processes racing the read-append write one line each."""
        ctx = multiprocessing.get_context("spawn")
        barrier = ctx.Barrier(2)
        started: list[Any] = []
        try:
            for _ in range(2):
                proc = ctx.Process(target=_append_worker, args=(str(self.repo), barrier, 5))
                proc.start()
                started.append(proc)
            deadline = time.monotonic() + 120
            for proc in started:
                proc.join(timeout=max(0.0, deadline - time.monotonic()))
            self.assertEqual([proc.exitcode for proc in started], [0, 0])
        finally:
            # No ``barrier.abort()``: a child killed inside ``wait`` leaves the
            # barrier's shared lock held, and abort would block on it for good.
            for proc in started:
                if proc.is_alive():
                    proc.kill()
            for proc in started:
                proc.join(timeout=30)
                proc.close()

        attributes = self.repo / ".git" / "info" / "attributes"
        lines = attributes.read_text().splitlines()
        self.assertEqual(
            Counter(lines),
            Counter([
                "/PROGRESS.md merge=kiss-scratch",
                "src/kiss/INJECTIONS.md merge=kiss-scratch",
            ]),
        )

    def test_append_preserves_a_file_without_trailing_newline(self) -> None:
        """A pre-existing unterminated last line is not glued to ours."""
        info = self.repo / ".git" / "info"
        info.mkdir(parents=True, exist_ok=True)
        (info / "exclude").write_text("*.log")
        GitWorktreeOps.ensure_excluded(self.repo)
        self.assertEqual(
            (info / "exclude").read_text(), "*.log\n.kiss-worktrees/\n",
        )
        GitWorktreeOps.ensure_excluded(self.repo)
        self.assertEqual(
            (info / "exclude").read_text(), "*.log\n.kiss-worktrees/\n",
        )

    def test_a_file_whose_folder_is_not_there_is_refused_at_the_last_try(self) -> None:
        """An open that may make its file is tried again, a few times and no more.

        macOS says "no such file" to one of two processes that make a file
        of an open folder at once (the test of the two processes above), so
        such an open is tried again.  Where the folder itself is not there
        every try says so, and the last one is raised.
        """
        missing = self.tmp / "gone" / "attributes"
        with self.assertRaises(FileNotFoundError):
            _open_file(None, str(missing), os.O_RDWR | os.O_CREAT | os.O_APPEND)
        self.assertFalse(missing.parent.exists())


class GitOutputParsingTest(unittest.TestCase):
    """I3: git-emitted paths and config values must not be mangled."""

    def setUp(self) -> None:
        # Resolved: git reports macOS's /var/folders temp dirs as /private/var.
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss_e_i3_")).resolve()

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    @posix_only("Windows strips trailing spaces from directory names")
    def test_worktree_paths_with_a_trailing_space_survive(self) -> None:
        """A repo whose directory name ends in a space stays resolvable."""
        repo = _make_repo(self.tmp / "proj ")
        self.assertTrue(str(repo).endswith(" "))
        wt_dir = repo / ".kiss-worktrees" / "kiss_wt-a"
        self.assertTrue(GitWorktreeOps.create(repo, "kiss/wt-a", wt_dir))

        pairs = GitWorktreeOps.registered_worktrees(repo)
        self.assertEqual(len(pairs), 2)
        for wt_path, _branch in pairs:
            self.assertTrue(
                wt_path.exists(), f"{wt_path!r} was mangled by parsing",
            )
        self.assertEqual(
            {b for _d, b in pairs}, {"main", "kiss/wt-a"},
        )
        self.assertEqual(_checked_out(repo), {"main", "kiss/wt-a"})

    @posix_only("Windows forbids control characters and trailing spaces in names")
    def test_repo_paths_keep_carriage_returns_and_trailing_spaces(self) -> None:
        """A root with a CR, or a separate git dir ending in a space, resolves to itself.

        ``rev-parse`` prints paths without ``-z``: translating its CR to
        LF named the neighbour ``carriage\\nrepo``, and stripping the
        separate git dir's trailing space put ``info/exclude`` in a
        fresh ``metadata`` directory next to the real ``metadata ``.
        """
        carriage = _make_repo(self.tmp / "carriage\rrepo")
        _make_repo(self.tmp / "carriage\nrepo")
        self.assertEqual(GitWorktreeOps.discover_repo(carriage), carriage)
        git_dir = self.tmp / "metadata "
        repo = self.tmp / "separate"
        repo.mkdir()
        _run("init", "-b", "main", "--separate-git-dir", str(git_dir), str(repo), cwd=self.tmp)
        (repo / "f.txt").write_text("a\n")
        _run("add", "-A", cwd=repo)
        _run("-c", "user.email=t@t.com", "-c", "user.name=T", "commit", "-m", "init", cwd=repo)
        wt_dir = self.tmp / "linked"
        _run("worktree", "add", "--detach", str(wt_dir), cwd=repo)
        for tree in (repo, wt_dir):
            common = _git_common_dir(tree)
            self.assertIsNotNone(common)
            assert common is not None
            self.assertEqual(common.resolve(), git_dir.resolve())
        GitWorktreeOps.ensure_excluded(repo)
        self.assertIn(".kiss-worktrees/\n", (git_dir / "info" / "exclude").read_text())
        self.assertFalse((self.tmp / "metadata").exists())

    def test_multiline_config_values_do_not_forge_branch_names(self) -> None:
        """A multi-line ``branch.*`` value yields no bogus section name."""
        repo = _make_repo(self.tmp / "proj")
        _run(
            "config", "branch.kiss/wt-a.description", "line one\nbranch.evil.x",
            cwd=repo,
        )
        self.assertEqual(
            GitWorktreeOps._config_branch_sections(repo), {"kiss/wt-a"},
        )

    def test_config_branch_sections_empty_when_nothing_matches(self) -> None:
        """``git config`` exiting 1 on no match yields an empty set."""
        repo = _make_repo(self.tmp / "plain")
        self.assertEqual(GitWorktreeOps._config_branch_sections(repo), set())

    def test_detached_head_worktrees_are_skipped(self) -> None:
        """A detached worktree contributes no branch entry."""
        repo = _make_repo(self.tmp / "det")
        head = _run("rev-parse", "HEAD", cwd=repo).stdout.strip()
        wt_dir = repo / ".kiss-worktrees" / "kiss_wt-d"
        _run("worktree", "add", "--detach", str(wt_dir), head, cwd=repo)
        self.assertEqual(_checked_out(repo), {"main"})


class FailedCherryPickCleanupTest(unittest.TestCase):
    """I2: a failed merge leaves neither a half-applied tree nor a reset user edit."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss_e_i2_"))
        self.repo = _make_repo(self.tmp / "repo")

    def tearDown(self) -> None:
        # A merge a test began and never finished stays in the process-wide registry.
        _conflicted_merges.pop(self.repo, None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _make_branch(self) -> str:
        """Create ``kiss/wt-a`` with a baseline plus two commits.

        Returns:
            The baseline commit SHA.
        """
        _run("checkout", "-b", "kiss/wt-a", cwd=self.repo)
        (self.repo / "f.txt").write_text("a-baseline\n")
        _run("commit", "-am", "baseline", cwd=self.repo)
        baseline = _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip()
        (self.repo / "g.txt").write_text("g-agent\n")
        _run("commit", "-am", "agent 1", cwd=self.repo)
        (self.repo / "f.txt").write_text("a-agent\n")
        _run("commit", "-am", "agent 2", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        return baseline

    def _assert_no_pick_in_progress(self) -> None:
        """Assert no sequencer / CHERRY_PICK_HEAD state survived."""
        git_dir = self.repo / ".git"
        self.assertFalse((git_dir / "sequencer").exists())
        self.assertFalse((git_dir / "CHERRY_PICK_HEAD").exists())
        self.assertFalse((git_dir / "MERGE_MSG").exists())

    def test_unstaged_conflict_leaves_the_users_work_untouched(self) -> None:
        """A pick refused up front must not touch the user's edits."""
        baseline = self._make_branch()
        (self.repo / "f.txt").write_text("a-user-unstaged\n")
        before = GitWorktreeOps.status_porcelain(self.repo)

        result = GitWorktreeOps.squash_merge_from_baseline(
            self.repo, "kiss/wt-a", baseline,
        )

        self.assertEqual(result, MergeResult.CONFLICT)
        self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), before)
        self.assertEqual(
            (self.repo / "f.txt").read_text(), "a-user-unstaged\n",
        )
        self.assertEqual((self.repo / "g.txt").read_text(), "x\n")
        self._assert_no_pick_in_progress()

    def test_real_conflict_leaves_no_partial_index(self) -> None:
        """A genuine cross-branch conflict leaves nothing staged behind.

        Committing on main first makes ``HEAD != baseline^``, so the
        ``-X theirs`` tie-breaker is deliberately NOT applied and the
        cherry-pick of the agent's ``f.txt`` commit really conflicts.
        """
        baseline = self._make_branch()
        (self.repo / "f.txt").write_text("a-user-committed\n")
        _run("commit", "-am", "user work on main", cwd=self.repo)

        result = GitWorktreeOps.squash_merge_from_baseline(
            self.repo, "kiss/wt-a", baseline,
        )

        self.assertEqual(result, MergeResult.CONFLICT)
        self.assertEqual(
            _git("diff", "--cached", "--quiet", cwd=self.repo).returncode, 0,
        )
        self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
        self.assertNotIn("<<<<<<<", (self.repo / "f.txt").read_text())
        self._assert_no_pick_in_progress()

    def test_untracked_collision_preserves_the_untracked_file(self) -> None:
        """A pick blocked by an untracked file keeps that file intact."""
        _run("checkout", "-b", "kiss/wt-a", cwd=self.repo)
        (self.repo / "f.txt").write_text("a-baseline\n")
        _run("commit", "-am", "baseline", cwd=self.repo)
        baseline = _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip()
        (self.repo / "new.txt").write_text("from-agent\n")
        _run("add", "-A", cwd=self.repo)
        _run("commit", "-m", "agent adds new.txt", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        (self.repo / "new.txt").write_text("user-untracked\n")
        before = GitWorktreeOps.status_porcelain(self.repo)

        result = GitWorktreeOps.squash_merge_from_baseline(
            self.repo, "kiss/wt-a", baseline,
        )

        self.assertEqual(result, MergeResult.CONFLICT)
        self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), before)
        self.assertEqual(
            (self.repo / "new.txt").read_text(), "user-untracked\n",
        )
        self._assert_no_pick_in_progress()

    def _while_git_merges_f(self, script: str) -> None:
        """Make git run the ``sh`` *script*, in the repo root, when it merges ``f.txt``.

        A merge driver runs while git computes the merge, after the
        caller's look at the tree and before git's own: what the
        script writes is what an editor saves at that moment.  The
        script's exit status is the driver's verdict (non-zero: a
        conflict in ``f.txt``).
        """
        driver = self.tmp / "driver.sh"
        driver.write_text(script)
        _run("config", "merge.editor.driver", f"sh {shlex.quote(str(driver))}", cwd=self.repo)
        with (self.repo / ".git" / "info" / "attributes").open("a") as attributes:
            attributes.write("f.txt merge=editor\n")

    def _assert_only_edit(self, name: str, content: str, status: str = "M") -> None:
        """Assert the tree differs from HEAD by the *content* of *name* alone (unstaged: ``M``)."""
        self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), f"{status} {name}")
        self.assertEqual((self.repo / name).read_text(), content)
        self._assert_no_pick_in_progress()
        self.assertFalse((self.repo / ".git" / "SQUASH_MSG").exists())

    @posix_only("the merge driver is a sh script")
    def test_an_edit_saved_while_git_merges_survives_the_refusal(self) -> None:
        """Git refuses to merge over a file saved after the caller's check: nothing is reset."""
        baseline = self._make_branch()
        self._while_git_merges_f("echo UNSAVED USER WORK > g.txt\n")

        result = GitWorktreeOps.squash_merge_from_baseline(self.repo, "kiss/wt-a", baseline)

        self.assertEqual(result, MergeResult.CONFLICT)
        self._assert_only_edit("g.txt", "UNSAVED USER WORK\n")
        # The conflict resolver's re-application is refused the same way.
        self.assertIsNone(GitWorktreeOps.begin_conflicted_merge(self.repo, "kiss/wt-a", baseline))
        self._assert_only_edit("g.txt", "UNSAVED USER WORK\n")

    @posix_only("the hook is a sh script")
    def test_an_edit_saved_as_git_squash_merges_survives_the_refusal(self) -> None:
        """The same for a worktree without a baseline (``git merge --squash``).

        Staged too (``M `` in the first status column): an index that
        changed is no proof that the merge applied anything.
        """
        self._make_branch()
        for stage, status in (("", "M"), ("git add g.txt", "M ")):
            with self.subTest(stage=stage):
                self._save_g_as_git_squash_merges(stage)

                result = GitWorktreeOps.squash_merge_branch(self.repo, "kiss/wt-a")

                self.assertEqual(result, MergeResult.CONFLICT)
                self._assert_only_edit("g.txt", "UNSAVED USER WORK\n", status)
                self.assertIsNone(
                    GitWorktreeOps.begin_conflicted_merge(self.repo, "kiss/wt-a", None),
                )
                self._assert_only_edit("g.txt", "UNSAVED USER WORK\n", status)
                _run("reset", "--hard", cwd=self.repo)
                (self.repo / ".git" / "saved").unlink()

    def _save_g_as_git_squash_merges(self, then: str) -> None:
        """Make an editor save ``g.txt`` and run the ``sh`` line *then*, once per merge.

        ``git merge`` records ORIG_HEAD before it looks at the tree: what
        the hook writes then (once, ``.git/saved``: ``git reset`` records
        ORIG_HEAD too) is a save right after the caller's check.
        """
        hook = self.repo / ".git" / "hooks" / "reference-transaction"
        hook.parent.mkdir(exist_ok=True)
        hook.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = prepared ] && [ ! -e .git/saved ] && grep -q " ORIG_HEAD$"; then\n'
            f"    : > .git/saved\n    echo UNSAVED USER WORK > g.txt\n    {then}\nfi\n"
        )
        hook.chmod(0o755)

    @posix_only("the hook is a sh script")
    def test_a_stop_landing_on_a_merge_git_never_applied_resets_nothing(self) -> None:
        """Unstaged, the index is as it was; staged, the file is not what a merge wrote."""
        self._make_branch()
        lingering = self.repo / ".git" / "lingering"
        for stage, status in (("", "M"), ("git add g.txt", "M ")):
            with self.subTest(stage=stage):
                # The hook holds git until ``.git/release`` exists, which only
                # the finally below makes (after the Stop), so the merge thread
                # cannot retire before it; it lets go too if this process dies.
                self._save_g_as_git_squash_merges(
                    f"{stage}\n    : > .git/lingering\n"
                    f"    while [ ! -e .git/release ] && kill -0 {os.getpid()} 2>/dev/null; do"
                    " sleep 0.05; done"
                )
                merger = _Merge(self.repo)
                started = time.monotonic()
                merger.start()
                try:
                    deadline = started + 60
                    while not lingering.exists():
                        self.assertTrue(merger.is_alive(), repr(merger.raised))
                        self.assertLess(time.monotonic(), deadline, "git never reached the hook")
                        time.sleep(0.01)
                    # The product gives up on a git after its own timeout, counted
                    # from a moment after ``started``; within it the merge thread
                    # is held in git.  Checked before the Stop, which is not aimed
                    # at a thread that may have retired, and after it: no run
                    # passes on the handling of an expired git.
                    late = "the product's git timeout passed before the Stop"
                    self.assertLess(time.monotonic() - started, _GIT_TIMEOUT_SECONDS, late)
                    self.assertEqual(inject(merger), 1)  # the runner's Stop, while git is held
                    self.assertLess(time.monotonic() - started, _GIT_TIMEOUT_SECONDS, late)
                finally:
                    (self.repo / ".git" / "release").touch()
                    merger.join(timeout=60)
                self.assertFalse(merger.is_alive(), "the merge did not end after the Stop")

                self.assertIsInstance(merger.raised, KeyboardInterrupt)
                self._assert_only_edit("g.txt", "UNSAVED USER WORK\n", status)
                _run("reset", "--hard", cwd=self.repo)
                lingering.unlink()
                (self.repo / ".git" / "release").unlink()
                (self.repo / ".git" / "saved").unlink()

    @posix_only("the merge driver is a sh script")
    def test_a_conflicting_merge_is_taken_back_around_an_edit_saved_meanwhile(self) -> None:
        """The cleanup of an applied merge keeps an edit to a file the merge did not touch."""
        (self.repo / "u.txt").write_text("u\n")
        _run("add", "u.txt", cwd=self.repo)
        _run("commit", "-m", "a file no branch touches", cwd=self.repo)
        baseline = self._make_branch()
        (self.repo / "f.txt").write_text("a-main\n")  # a competing commit: the conflict is real
        _run("commit", "-am", "main moves on", cwd=self.repo)
        ran = self.repo / ".git" / "driver-ran"
        self._while_git_merges_f(
            ": > .git/driver-ran\necho saved meanwhile > u.txt\ngit add u.txt\nexit 1\n",
        )

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                _run("reset", "-q", "--hard", "HEAD", cwd=self.repo)  # each mode starts clean
                ran.unlink(missing_ok=True)
                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")

                result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                self.assertTrue(ran.exists(), "git never ran the merge driver")
                self.assertEqual(result, MergeResult.CONFLICT)
                self._assert_only_edit("u.txt", "saved meanwhile\n", "M ")
                self.assertEqual((self.repo / "f.txt").read_text(), "a-main\n")
                self.assertEqual((self.repo / "g.txt").read_text(), "x\n")
                # No merge agent is run around the edit: its cleanup would reset it.
                wt = GitWorktree(self.repo, "kiss/wt-a", "main", self.tmp / "removed", mode)
                self.assertEqual(
                    resolve_merge_conflict(None, wt, None, None, run_agent=_launched_resolver),
                    MergeResult.CONFLICT,
                )
                self.assertFalse((self.repo / ".git" / "resolver-launched").exists())
                self._assert_only_edit("u.txt", "saved meanwhile\n", "M ")

    @posix_only("the smudge filter is a sh command")
    def test_a_file_saved_since_the_merge_wrote_it_is_never_reset(self) -> None:
        """Be it a merged file (``e.txt``) or a conflicted one (``f.txt``): the merge stays."""
        (self.repo / "e.txt").write_text("e\n")
        (self.repo / "u.txt").write_text("u\n")
        _run("add", "e.txt", "u.txt", cwd=self.repo)
        _run("commit", "-m", "a file the branch edits and one it does not", cwd=self.repo)
        baseline = self._make_branch()
        _run("checkout", "kiss/wt-a", cwd=self.repo)
        (self.repo / "e.txt").write_text("e-agent\n")
        _run("commit", "-am", "agent 3", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        (self.repo / "f.txt").write_text("a-main\n")
        _run("commit", "-am", "main moves on", cwd=self.repo)
        (self.repo / ".git" / "info" / "attributes").write_text("g.txt filter=late\n")

        for mode in (baseline, None):
            for saved in ("e.txt", "f.txt"):
                with self.subTest(baseline=mode, saved=saved):
                    # A smudge filter runs as git writes ``g.txt``, after it wrote
                    # ``e.txt`` and ``f.txt``: once per merge, an editor saves
                    # *saved* and a file the merge does not touch.
                    _run(
                        "config", "filter.late.smudge",
                        "sh -c 'cat; test -e .git/late || { : > .git/late; "
                        f"echo saved since >> {saved}; echo saved since > u.txt; }}'",
                        cwd=self.repo,
                    )

                    result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                    self.assertEqual(result, MergeResult.CONFLICT)
                    # No merge agent is launched on top of it, nor its cleanup.
                    wt = GitWorktree(self.repo, "kiss/wt-a", "main", self.tmp / "removed", mode)
                    self.assertEqual(
                        resolve_merge_conflict(None, wt, None, None, run_agent=_launched_resolver),
                        MergeResult.CONFLICT,
                    )
                    self.assertFalse((self.repo / ".git" / "resolver-launched").exists())
                    self.assertTrue((self.repo / saved).read_text().endswith("saved since\n"))
                    self.assertEqual((self.repo / "u.txt").read_text(), "saved since\n")
                    self.assertEqual(GitWorktreeOps.unresolved_paths(self.repo), ["f.txt"])
                    _run("reset", "--hard", cwd=self.repo)
                    (self.repo / ".git" / "late").unlink()

    def test_a_file_saved_right_before_the_merge_is_taken_back_is_never_reset(self) -> None:
        """After every look the merge takes at it, be it conflicted (``f.txt``) or merged."""
        baseline = self._make_branch()
        (self.repo / "f.txt").write_text("a-main\n")
        _run("commit", "-am", "main moves on", cwd=self.repo)

        for mode in (baseline, None):
            for name in ("f.txt", "g.txt"):
                with self.subTest(baseline=mode, saved=name):
                    with Pause(_git.__code__, SaveBeforeGitWrites(self.repo / name)):
                        result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                    self.assertEqual(result, MergeResult.CONFLICT)
                    self.assertTrue((self.repo / name).read_text().endswith("saved since\n"))
                    # The merge stays in place around the save, whole.
                    self.assertEqual(GitWorktreeOps.unresolved_paths(self.repo), ["f.txt"])
                    self.assertTrue((self.repo / "g.txt").read_text().startswith("g-agent\n"))
                    _run("reset", "--hard", cwd=self.repo)

    @posix_only("the filters are sh scripts that read the command line of their git")
    def test_a_file_git_cannot_compare_is_never_reset(self) -> None:
        """A look at the tree that fails says nothing about it: the merge stays.

        A smudge filter saves ``f.txt`` as git writes ``g.txt``; from then
        on the required clean filter of ``f.txt`` fails every git command
        that reads the file, but the listing of the unmerged paths.
        """
        baseline = self._make_branch()
        (self.repo / "f.txt").write_text("a-main\n")
        _run("commit", "-am", "main moves on", cwd=self.repo)
        clean = self.tmp / "clean.sh"
        clean.write_text(
            'if [ -e .git/late ] && ! ps -o args= -p "$PPID" | grep -q -e --diff-filter=U; then\n'
            "    exit 1\nfi\nexec cat\n"
        )
        save = "sh -c 'cat; test -e .git/late || { : > .git/late; echo saved since >> f.txt; }'"
        for key, value in (
            ("late.smudge", save),
            ("broken.clean", f"exec sh {shlex.quote(str(clean))}"),
            ("broken.smudge", "cat"),
            ("broken.required", "true"),
        ):
            _run("config", f"filter.{key}", value, cwd=self.repo)
        attributes = self.repo / ".git" / "info" / "attributes"

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                attributes.write_text("f.txt filter=broken\ng.txt filter=late\n")

                result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                self.assertEqual(result, MergeResult.CONFLICT)
                self.assertTrue((self.repo / "f.txt").read_text().endswith("saved since\n"))
                attributes.write_text("")  # no filter runs for the cleanup
                _run("reset", "--hard", cwd=self.repo)
                (self.repo / ".git" / "late").unlink()

    @posix_only("the hook is a sh script")
    def test_a_rollback_git_cannot_finish_is_a_conflict_no_merge_agent_is_run_on(self) -> None:
        """The hook that rejects the commit breaks the checkout of ``f.txt``: git stops half-way.

        The tree it leaves is reported as a conflict, not as a merge
        that was taken back, with what git failed at and what is left;
        no merge agent applies the branch to it again; nor is the
        agent's own rejected commit reported as taken back.
        """
        baseline = self._make_branch()
        hook = self.repo / ".git" / "hooks" / "pre-commit"
        hook.parent.mkdir(exist_ok=True)
        hook.write_text(
            "#!/bin/sh\n"
            "echo 'f.txt filter=gone' > .git/info/attributes\n"
            "git config filter.gone.required true\n"
            "git config filter.gone.clean cat\n"
            "git config filter.gone.smudge false\n"
            "exit 1\n"
        )
        hook.chmod(0o755)

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                with self.assertLogs("kiss.agents.sorcar.git_worktree", "WARNING") as logs:
                    result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                self.assertEqual(result, MergeResult.CONFLICT)
                left = GitWorktreeOps.status_porcelain(self.repo)
                self.assertNotEqual(left, "")
                self.assertIn("smudge filter gone failed", "\n".join(logs.output))
                self.assertIn(left, "\n".join(logs.output))
                wt = GitWorktree(self.repo, "kiss/wt-a", "main", self.tmp / "removed", mode)
                self.assertEqual(
                    resolve_merge_conflict(None, wt, None, None, run_agent=_launched_resolver),
                    MergeResult.CONFLICT,
                )
                self.assertFalse((self.repo / ".git" / "resolver-launched").exists())
                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), left)
                (self.repo / ".git" / "info" / "attributes").write_text("")
                _run("reset", "--hard", cwd=self.repo)

        (self.repo / "f.txt").write_text("a-main\n")
        _run("commit", "--no-verify", "-am", "main moves on", cwd=self.repo)
        wt = GitWorktree(self.repo, "kiss/wt-a", "main", self.tmp / "removed", baseline)
        self.assertEqual(
            resolve_merge_conflict(None, wt, None, None, run_agent=_settling_resolver),
            MergeResult.CONFLICT,
        )

    @posix_only("the hook is a sh script")
    def test_a_rejected_commit_resets_no_file_saved_since_the_merge_wrote_it(self) -> None:
        """The hook that rejects the commit stands for the editor too: it saves a file first.

        A file the merge did not touch keeps the save while the merge is
        taken back around it; one the merge wrote keeps it as well, and
        the merge stays in place.
        """
        (self.repo / "u.txt").write_text("u\n")
        _run("add", "u.txt", cwd=self.repo)
        _run("commit", "-m", "a file the task leaves alone", cwd=self.repo)
        baseline = self._make_branch()
        hook = self.repo / ".git" / "hooks" / "pre-commit"
        hook.parent.mkdir(exist_ok=True)

        for mode in (baseline, None):
            for saved, result in (
                ("u.txt", MergeResult.MERGE_FAILED), ("g.txt", MergeResult.CONFLICT),
            ):
                hook.write_text(f"#!/bin/sh\necho saved since > {saved}\nexit 1\n")
                hook.chmod(0o755)
                with self.subTest(saved=saved, baseline=mode):
                    self.assertEqual(
                        GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode), result,
                    )
                    self.assertEqual((self.repo / saved).read_text(), "saved since\n")
                    self.assertEqual(
                        GitWorktreeOps.has_staged_changes(self.repo),
                        result == MergeResult.CONFLICT,
                    )
                    _run("reset", "--hard", cwd=self.repo)
            # The squash merge that follows is no fast-forward.
            (self.repo / "u.txt").write_text(f"main moved on after {mode}\n")
            _run("commit", "--no-verify", "-am", "main moves on", cwd=self.repo)

    @posix_only("the hook is a sh script")
    def test_a_file_saved_where_the_task_deleted_one_survives_a_rejected_commit(self) -> None:
        """Whether git ignores the file or not: it stays, and the merge around it.

        Taking the merge back means writing the deleted file again, and
        git writes over a file it ignores without a word.  The save is
        the rejecting hook's, or lands as git is asked to write.
        """
        (self.repo / ".gitignore").write_text("*.log\n")
        for name in ("d.txt", "d.log"):
            (self.repo / name).write_text("tracked\n")
        _run("add", "-f", "-A", cwd=self.repo)
        _run("commit", "-m", "two files, one of them ignored", cwd=self.repo)
        baseline = self._make_branch()
        _run("checkout", "kiss/wt-a", cwd=self.repo)
        _run("rm", "-q", "d.txt", "d.log", cwd=self.repo)
        _run("commit", "-m", "agent deletes both", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        hook = self.repo / ".git" / "hooks" / "pre-commit"
        hook.parent.mkdir(exist_ok=True)

        for mode in (baseline, None):
            for name in ("d.txt", "d.log"):
                for late in (False, True):
                    saves = "" if late else f"echo saved since > {name}\n"
                    hook.write_text(f"#!/bin/sh\n{saves}exit 1\n")
                    hook.chmod(0o755)
                    save = SaveBeforeGitWrites(self.repo / name)
                    save.saved = not late
                    with self.subTest(baseline=mode, saved=name, late=late):
                        with Pause(_git.__code__, save):
                            result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                        self.assertEqual(result, MergeResult.CONFLICT)
                        self.assertEqual((self.repo / name).read_text(), "saved since\n")
                        self.assertTrue(GitWorktreeOps.has_staged_changes(self.repo))
                    _run("reset", "--hard", cwd=self.repo)

    @posix_only("the hook is a sh script")
    def test_a_rejected_commit_takes_replaced_shapes_back_but_for_a_file_saved_inside(self) -> None:
        """A directory the merge made of a file goes again, unless a file git ignores is in it.

        The task turns the file ``f.txt`` into a directory and the
        directory ``shape/`` into a file; taken back, git removes the
        directory ``f.txt/`` with whatever it ignores in there.
        """
        (self.repo / ".gitignore").write_text("*.log\n")
        (self.repo / "shape").mkdir()
        (self.repo / "shape" / "old.txt").write_text("old\n")
        _run("add", "-A", cwd=self.repo)
        _run("commit", "-m", "shapes", cwd=self.repo)
        _run("checkout", "-b", "kiss/wt-a", cwd=self.repo)
        (self.repo / "g.txt").write_text("g-baseline\n")
        _run("commit", "-am", "baseline", cwd=self.repo)
        baseline = _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip()
        _run("rm", "-q", "shape/old.txt", "f.txt", cwd=self.repo)
        (self.repo / "shape").write_text("a file now\n")
        (self.repo / "f.txt").mkdir()
        (self.repo / "f.txt" / "new.txt").write_text("a directory now\n")
        _run("add", "-A", cwd=self.repo)
        _run("commit", "-m", "replace shapes", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        hook = self.repo / ".git" / "hooks" / "pre-commit"
        hook.parent.mkdir(exist_ok=True)

        for mode in (baseline, None):
            for saves, late, expected in (
                ("", False, MergeResult.MERGE_FAILED),
                ("echo saved since > f.txt/notes.log\n", False, MergeResult.CONFLICT),
                # Saved as git is asked to take the merge back, after any listing of the
                # directory (audit 2026-11-21, S6 F2).
                ("", True, MergeResult.CONFLICT),
            ):
                hook.write_text(f"#!/bin/sh\n{saves}exit 1\n")
                hook.chmod(0o755)
                save = SaveBeforeGitWrites(self.repo / "f.txt" / "notes.log")
                save.saved = not late
                with self.subTest(baseline=mode, saves=saves, late=late):
                    with Pause(_git.__code__, save):
                        result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                    self.assertEqual(result, expected)
                    if expected == MergeResult.CONFLICT:
                        self.assertEqual(
                            (self.repo / "f.txt" / "notes.log").read_text(), "saved since\n",
                        )
                        self.assertTrue(GitWorktreeOps.has_staged_changes(self.repo))
                        # The merge is in place whole: what git removed first is back.
                        self.assertEqual(
                            (self.repo / "f.txt" / "new.txt").read_text(), "a directory now\n",
                        )
                        self.assertEqual((self.repo / "shape").read_text(), "a file now\n")
                    else:
                        self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
                        self.assertEqual((self.repo / "f.txt").read_text(), "a\n")
                        self.assertEqual((self.repo / "shape" / "old.txt").read_text(), "old\n")
                _run("reset", "--hard", cwd=self.repo)

    @posix_only("the hook is a sh script")
    def test_a_submodule_the_task_removed_is_back_after_a_rejected_commit(self) -> None:
        """Its checkout is still there, and git's own rule for it holds: nothing is in the way."""
        sub = _make_repo(self.tmp / "sub")
        self.assertEqual(
            _git(
                "-c", "protocol.file.allow=always", "submodule", "add", str(sub), "sub",
                cwd=self.repo,
            ).returncode,
            0,
        )
        _run("commit", "-m", "a submodule", cwd=self.repo)
        _run("checkout", "-b", "kiss/wt-a", cwd=self.repo)
        _run("rm", "-q", "--cached", "sub", cwd=self.repo)
        _run("commit", "-m", "agent removes the submodule", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        hook = self.repo / ".git" / "hooks" / "pre-commit"
        hook.parent.mkdir(exist_ok=True)
        hook.write_text("#!/bin/sh\nexit 1\n")
        hook.chmod(0o755)

        result = GitWorktreeOps.squash_merge_branch(self.repo, "kiss/wt-a")

        self.assertEqual(result, MergeResult.MERGE_FAILED)
        self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
        self.assertEqual((self.repo / "sub" / "f.txt").read_text(), "a\n")

    @posix_only("the hook is a sh script")
    def test_a_save_staged_since_the_merge_wrote_the_index_is_never_reset(self) -> None:
        """Taking the merge back preserves unrelated user staging as well as its files.

        When the index cannot be reset (a git command of the user's holds
        it), the merge stays in place, whole.
        """
        (self.repo / "u.txt").write_text("u\n")
        _run("add", "u.txt", cwd=self.repo)
        _run("commit", "-m", "a file no branch touches", cwd=self.repo)
        baseline = self._make_branch()
        (self.repo / "f.txt").write_text("a-main\n")
        _run("commit", "-am", "main moves on", cwd=self.repo)
        hook = self.repo / ".git" / "hooks" / "post-index-change"
        hook.parent.mkdir(exist_ok=True)
        for users_git, status, kept in (
            (
                "echo staged since > u.txt; echo new > new.txt; git add u.txt new.txt",
                "A  new.txt\nM  u.txt",
                {"u.txt": "staged since\n", "new.txt": "new\n"},
            ),
            (": > .git/index.lock", "UU f.txt\nM  g.txt", {}),
        ):
            # git runs this hook once it has written the index: after the one
            # that holds the merge (``AUTO_MERGE``), the user's git runs, once.
            hook.write_text(
                "#!/bin/sh\n"
                "if [ -e .git/AUTO_MERGE ] && [ ! -e .git/saved ]; then\n"
                f"    : > .git/saved\n    {users_git}\nfi\n"
            )
            hook.chmod(0o755)
            for mode in (baseline, None):
                with self.subTest(users_git=users_git, baseline=mode):
                    result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                    self.assertEqual(result, MergeResult.CONFLICT)
                    (self.repo / ".git" / "index.lock").unlink(missing_ok=True)
                    self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), status)
                    for name, content in kept.items():
                        self.assertEqual((self.repo / name).read_text(), content)
                    _run("reset", "--hard", cwd=self.repo)
                    _run("clean", "-fdq", cwd=self.repo)
                    (self.repo / ".git" / "saved").unlink()

    def test_a_submodule_the_merge_moved_is_no_save(self) -> None:
        """Its checkout lags the index after any merge, and no reset writes it: taken back."""
        sub = _make_repo(self.tmp / "sub")
        self.assertEqual(
            _git(
                "-c", "protocol.file.allow=always", "submodule", "add", str(sub), "sub",
                cwd=self.repo,
            ).returncode,
            0,
        )
        _run("commit", "-m", "a submodule", cwd=self.repo)
        _run("checkout", "-b", "kiss/wt-a", cwd=self.repo)
        # The clone ``submodule add`` made has no identity of its own: a host
        # without a global one (a fresh CI or VM user) cannot commit in it.
        _run("config", "user.email", "t@t.com", cwd=self.repo / "sub")
        _run("config", "user.name", "T", cwd=self.repo / "sub")
        (self.repo / "sub" / "f.txt").write_text("moved\n")
        _run("commit", "-am", "the submodule moves on", cwd=self.repo / "sub")
        (self.repo / "f.txt").write_text("a-agent\n")
        _run("commit", "-am", "agent moves the submodule and edits f", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        _run("checkout", "HEAD~1", cwd=self.repo / "sub")
        (self.repo / "f.txt").write_text("a-main\n")
        _run("commit", "-am", "main moves on", cwd=self.repo)

        result = GitWorktreeOps.squash_merge_branch(self.repo, "kiss/wt-a")

        self.assertEqual(result, MergeResult.CONFLICT)
        self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
        self.assertEqual(
            GitWorktreeOps.begin_conflicted_merge(self.repo, "kiss/wt-a", None), ["f.txt"],
        )

    def test_a_conflict_is_taken_back_whatever_strategy_the_user_merges_with(self) -> None:
        """Only ``ort`` writes the ``AUTO_MERGE`` that tells a save from what the merge wrote."""
        self._make_branch()
        (self.repo / "f.txt").write_text("a-main\n")
        _run("commit", "-am", "main moves on", cwd=self.repo)
        _run("config", "pull.twohead", "resolve", cwd=self.repo)

        result = GitWorktreeOps.squash_merge_branch(self.repo, "kiss/wt-a")

        self.assertEqual(result, MergeResult.CONFLICT)
        self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")

    def test_a_resolution_rerere_would_replay_stays_a_conflict(self) -> None:
        """Replayed and staged (``rerere.autoupdate``), git fails with a merge and no conflict."""
        baseline = self._make_branch()
        (self.repo / "f.txt").write_text("a-main\n")
        _run("commit", "-am", "main moves on", cwd=self.repo)
        _run("config", "rerere.enabled", "true", cwd=self.repo)
        _run("config", "rerere.autoupdate", "true", cwd=self.repo)
        # The user resolved this very conflict once, and rerere recorded it.
        _git("merge", "--squash", "kiss/wt-a", cwd=self.repo)
        (self.repo / "f.txt").write_text("resolved once\n")
        _run("commit", "-am", "resolved once", cwd=self.repo)
        _run("reset", "--hard", "HEAD~1", cwd=self.repo)

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                self.assertEqual(result, MergeResult.CONFLICT)
                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
                # The resolver gets the conflict as the merge wrote it.
                self.assertEqual(
                    GitWorktreeOps.begin_conflicted_merge(self.repo, "kiss/wt-a", mode),
                    ["f.txt"],
                )
                self.assertTrue((self.repo / "f.txt").read_text().startswith("<<<<<<<"))
                _run("reset", "--hard", cwd=self.repo)

    def test_a_conflicting_merge_leaves_the_users_cherry_pick_sequence_alone(self) -> None:
        """Neither the merge nor its resolver touches a sequence the user is in the middle of."""
        _run("checkout", "-b", "side", cwd=self.repo)
        (self.repo / "g.txt").write_text("side 1\n")
        _run("commit", "-am", "side 1", cwd=self.repo)
        (self.repo / "h.txt").write_text("side 2\n")
        _run("add", "h.txt", cwd=self.repo)
        _run("commit", "-m", "side 2", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        baseline = self._make_branch()
        (self.repo / "f.txt").write_text("a-main\n")
        (self.repo / "g.txt").write_text("g-main\n")
        _run("commit", "-am", "main moves on", cwd=self.repo)
        # The user's pick of ``side 1`` stops on g.txt; they settle it by
        # hand and commit, with ``side 2`` still to come.
        picked = _run("cherry-pick", "side~1", "side", cwd=self.repo, check=False)
        self.assertNotEqual(picked.returncode, 0)
        (self.repo / "g.txt").write_text("settled by hand\n")
        _run("commit", "-am", "side 1, settled by hand", cwd=self.repo)
        head = _run("rev-parse", "HEAD", cwd=self.repo).stdout
        self.assertTrue((self.repo / ".git" / "sequencer").is_dir())

        result = GitWorktreeOps.squash_merge_from_baseline(self.repo, "kiss/wt-a", baseline)

        self.assertEqual(result, MergeResult.CONFLICT)
        # Nor is the conflict handed to the merge agent: the cleanup after it
        # (``cherry-pick --quit``) would forget the pick still to come.
        wt = GitWorktree(self.repo, "kiss/wt-a", "main", self.tmp / "removed", baseline)
        resolved = resolve_merge_conflict(None, wt, None, None, run_agent=_launched_resolver)
        self.assertEqual(resolved, MergeResult.CONFLICT)
        self.assertFalse((self.repo / ".git" / "resolver-launched").exists())
        self.assertEqual(_run("rev-parse", "HEAD", cwd=self.repo).stdout, head)
        self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
        _run("cherry-pick", "--continue", cwd=self.repo)
        self.assertEqual((self.repo / "h.txt").read_text(), "side 2\n")

    def test_the_users_merge_in_progress_is_not_stashed_away(self) -> None:
        """``git stash`` resets the tree and ``MERGE_HEAD`` with it: no merge would be left."""
        _run("checkout", "-b", "other", cwd=self.repo)
        (self.repo / "g.txt").write_text("g-other\n")
        _run("commit", "-am", "other", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        (self.repo / "f.txt").write_text("a-main\n")
        _run("commit", "-am", "main moves on", cwd=self.repo)
        _run("merge", "--no-commit", "other", cwd=self.repo)
        self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "M  g.txt")

        self.assertIsNone(GitWorktreeOps.stash_if_dirty(self.repo))

        self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "M  g.txt")
        self.assertTrue((self.repo / ".git" / "MERGE_HEAD").exists())
        self.assertEqual(_run("stash", "list", cwd=self.repo).stdout, "")

    @posix_only("the sequence editor is a sed command")
    def test_a_rebase_the_user_paused_is_not_checked_out_of(self) -> None:
        """Clean and with ``HEAD`` detached: nothing to stash, and a checkout would end it."""
        baseline = self._make_branch()
        _run("branch", "upstream", cwd=self.repo)
        for branch, name in (("main", "mine.txt"), ("upstream", "theirs.txt")):
            _run("checkout", branch, cwd=self.repo)
            (self.repo / name).write_text("new\n")
            _run("add", name, cwd=self.repo)
            _run("commit", "-m", f"{branch} moves on", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        # ``rebase -i`` stops after the first commit for the user to edit it.
        _run(
            "rebase", "-i", "upstream", cwd=self.repo,
            GIT_SEQUENCE_EDITOR="sed -i.bak 1s/^pick/edit/",
        )
        head = _run("rev-parse", "HEAD", cwd=self.repo).stdout
        self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
        wt = GitWorktree(self.repo, "kiss/wt-a", "main", self.tmp / "removed", baseline)

        result, *_ = SorcarAgent("merge")._do_merge(wt)

        self.assertEqual(result, MergeResult.CHECKOUT_FAILED)
        self.assertEqual(_run("rev-parse", "HEAD", cwd=self.repo).stdout, head)
        self.assertIsNone(GitWorktreeOps.current_branch(self.repo))
        _run("rebase", "--continue", cwd=self.repo, GIT_EDITOR="true")
        self.assertEqual(GitWorktreeOps.current_branch(self.repo), "main")
        self.assertEqual((self.repo / "theirs.txt").read_text(), "new\n")
        self.assertEqual((self.repo / "mine.txt").read_text(), "new\n")

    def test_a_merge_onto_an_index_with_unmerged_entries_is_not_attempted(self) -> None:
        """The user's own conflict in the main tree is no base for a merge and is left as is."""
        baseline = self._make_branch()
        _run("checkout", "-b", "other", cwd=self.repo)
        (self.repo / "g.txt").write_text("g-other\n")
        _run("commit", "-am", "other", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        (self.repo / "g.txt").write_text("g-main\n")
        _run("commit", "-am", "main moves on", cwd=self.repo)
        merged = _run("merge", "other", cwd=self.repo, check=False)
        self.assertNotEqual(merged.returncode, 0)
        before = GitWorktreeOps.status_porcelain(self.repo)
        self.assertEqual(before, "UU g.txt")
        conflict = (self.repo / "g.txt").read_text()

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                self.assertEqual(
                    GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode), MergeResult.CONFLICT,
                )
                self.assertIsNone(
                    GitWorktreeOps.begin_conflicted_merge(self.repo, "kiss/wt-a", mode),
                )
                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), before)
                self.assertEqual((self.repo / "g.txt").read_text(), conflict)
                self.assertTrue((self.repo / ".git" / "MERGE_HEAD").exists())

    def test_a_merge_never_overwrites_what_the_main_tree_ignores(self) -> None:
        """Ignored main-tree files at paths the branch starts tracking are kept.

        ``stash --include-untracked`` leaves ignored files where they are,
        and both ``merge --squash`` and ``cherry-pick`` silently overwrite
        one (or delete an ignored directory in the way of a file), so
        every merge mode is refused up front and the tree is left as it
        was; so is a branch switch of the main tree.
        """
        (self.repo / ".gitignore").write_text(".env\nbuild\nout/\nlocal.cfg\n*.log\nvendor/\n")
        (self.repo / "local.cfg.example").write_text("EXAMPLE=1\n" * 20)
        (self.repo / "mix").mkdir()
        (self.repo / "mix" / "tracked.txt").write_text("tracked\n")
        _run("add", "-A", cwd=self.repo)
        _run("commit", "-m", "ignore local files", cwd=self.repo)
        _run("checkout", "-b", "kiss/wt-a", cwd=self.repo)
        (self.repo / "f.txt").write_text("a-baseline\n")
        _run("commit", "-am", "baseline", cwd=self.repo)
        baseline = _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip()
        (self.repo / ".gitignore").write_text("")
        (self.repo / ".env").write_text("EXAMPLE=1\n")
        (self.repo / "build").mkdir()
        (self.repo / "build" / "out.txt").write_text("built\n")
        (self.repo / "out").write_text("a file now\n")
        # A rename git detects (``R100``, not an addition) onto an ignored path,
        # and a file where a directory of tracked files held an ignored leaf.
        _run("mv", "local.cfg.example", "local.cfg", cwd=self.repo)
        _run("rm", "-q", "mix/tracked.txt", cwd=self.repo)
        (self.repo / "mix").write_text("a file now\n")
        (self.repo / "vendor").mkdir()
        (self.repo / "vendor" / "inner").write_text("ours\n")
        _run("add", "-A", cwd=self.repo)
        _run("commit", "-m", "track local files", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        (self.repo / ".env").write_text("SECRET=local\n")
        (self.repo / "build").write_text("ignored file\n")
        (self.repo / "out").mkdir()
        (self.repo / "out" / "cache.bin").write_text("ignored dir\n")
        (self.repo / "local.cfg").write_text("SECRET=renamed onto\n")
        (self.repo / "mix" / "debug.log").write_text("ignored leaf\n")
        _make_repo(self.repo / "vendor")  # a nested repository git does not look into
        (self.repo / "vendor" / "inner").write_text("theirs\n")
        self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")  # nothing to stash
        self.assertEqual(
            GitWorktreeOps.ignored_collisions(self.repo, "kiss/wt-a", baseline),
            [".env", "build/out.txt", "local.cfg", "mix", "out", "vendor/inner"],
        )

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)
                self.assertEqual(result, MergeResult.CONFLICT)
                self.assertIsNone(
                    GitWorktreeOps.begin_conflicted_merge(self.repo, "kiss/wt-a", mode),
                )
                self.assertEqual((self.repo / ".env").read_text(), "SECRET=local\n")
                self.assertEqual((self.repo / "build").read_text(), "ignored file\n")
                self.assertEqual(
                    (self.repo / "out" / "cache.bin").read_text(), "ignored dir\n",
                )
                self.assertEqual((self.repo / "local.cfg").read_text(), "SECRET=renamed onto\n")
                self.assertEqual((self.repo / "mix" / "debug.log").read_text(), "ignored leaf\n")
                self.assertEqual((self.repo / "vendor" / "inner").read_text(), "theirs\n")
                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
                self._assert_no_pick_in_progress()
        ok, err = GitWorktreeOps.checkout(self.repo, "kiss/wt-a")
        self.assertFalse(ok)
        self.assertIn(".env", err)
        self.assertEqual(GitWorktreeOps.current_branch(self.repo), "main")
        self.assertEqual((self.repo / ".env").read_text(), "SECRET=local\n")

    def test_a_merge_replaces_tracked_files_with_directories_and_back(self) -> None:
        """Only ignored content is in the way: a tracked shape the branch replaces reaches git.

        The directory ``shape/`` of tracked files becomes the file
        ``shape`` and the tracked file ``f.txt`` the directory ``f.txt/``;
        nothing the main tree ignores sits at either, so both merge modes
        apply the replacement instead of refusing it.
        """
        for mode in ("baseline", "legacy"):
            with self.subTest(mode=mode):
                repo = _make_repo(self.tmp / mode)
                (repo / "shape").mkdir()
                (repo / "shape" / "old.txt").write_text("old\n")
                _run("add", "-A", cwd=repo)
                _run("commit", "-m", "shapes", cwd=repo)
                _run("checkout", "-b", "kiss/wt-a", cwd=repo)
                (repo / "g.txt").write_text("g-baseline\n")
                _run("commit", "-am", "baseline", cwd=repo)
                baseline = _run("rev-parse", "HEAD", cwd=repo).stdout.strip()
                _run("rm", "-q", "shape/old.txt", "f.txt", cwd=repo)
                (repo / "shape").write_text("a file now\n")
                (repo / "f.txt").mkdir()
                (repo / "f.txt" / "new.txt").write_text("a directory now\n")
                _run("add", "-A", cwd=repo)
                _run("commit", "-m", "replace shapes", cwd=repo)
                _run("checkout", "main", cwd=repo)
                self.assertEqual(GitWorktreeOps.ignored_collisions(repo, "kiss/wt-a", baseline), [])
                # Without git's word on what is tracked (a corrupt index), every
                # shape in the way is refused, as before.
                index = (repo / ".git" / "index").read_bytes()
                (repo / ".git" / "index").write_bytes(b"garbage")
                self.assertEqual(
                    GitWorktreeOps.ignored_collisions(repo, "kiss/wt-a", baseline),
                    ["f.txt/new.txt", "shape"],
                )
                (repo / ".git" / "index").write_bytes(index)
                result = GitWorktreeOps.squash_merge(
                    repo, "kiss/wt-a", baseline if mode == "baseline" else None,
                )
                self.assertEqual(result, MergeResult.SUCCESS)
                self.assertEqual((repo / "shape").read_text(), "a file now\n")
                self.assertEqual((repo / "f.txt" / "new.txt").read_text(), "a directory now\n")
                self.assertEqual(GitWorktreeOps.status_porcelain(repo), "")

    @posix_only("the old-git capability shim is a sh script")
    def test_an_ignored_file_saved_as_git_applies_the_merge_is_not_written_over(self) -> None:
        """Every preparation and entry point uses the same non-clobbering publication.

        The baseline carries an untracked file. Before main advances it induces
        a false conflict; afterward there is a real conflict in f.txt. Without
        a baseline, the first merge is clean. Old Git exercises the private
        worktree fallback for all three cases. The save is at live publication,
        after preflight, not during preparation in the disposable checkout.
        """
        (self.repo / ".gitignore").write_text("*.local\n")
        (self.repo / "shape").mkdir()
        (self.repo / "shape" / "old.txt").write_text("old\n")
        _run("add", "-A", cwd=self.repo)
        _run("commit", "-m", "ignore local files", cwd=self.repo)
        _run("checkout", "-b", "kiss/wt-a", cwd=self.repo)
        (self.repo / "notes.txt").write_text("untracked baseline\n")
        _run("add", "notes.txt", cwd=self.repo)
        _run("commit", "-m", "baseline", cwd=self.repo)
        baseline = _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip()
        (self.repo / "notes.txt").write_text("task notes\n")
        (self.repo / "f.txt").write_text("task f\n")
        _run("rm", "-q", "shape/old.txt", cwd=self.repo)
        (self.repo / "shape").write_text("a file now\n")
        (self.repo / "settings.local").write_text("the task's\n")
        _run("add", "-f", "-A", cwd=self.repo)
        _run("commit", "-m", "task edits and additions", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        old_git_path = _old_git_path(self.tmp)
        for moved, old_git in itertools.product((False, True), (False, True)):
            if moved and not old_git:
                (self.repo / "f.txt").write_text("main moved on\n")
                _run("commit", "-am", "main moves on", cwd=self.repo)
            with _scoped_env("PATH", old_git_path if old_git else os.environ["PATH"]):
                for mode in (baseline, None):
                    for begin in (False, True):
                        for name in ("settings.local", "shape/notes.local"):
                            save = SaveBeforeGitWrites(self.repo / name, APPLYING)
                            with self.subTest(
                                moved=moved, old_git=old_git, baseline=mode,
                                begin=begin, saved=name,
                            ):
                                with Pause(_git.__code__, save):
                                    if begin:
                                        conflicts = GitWorktreeOps.begin_conflicted_merge(
                                            self.repo, "kiss/wt-a", mode,
                                        )
                                        self.assertIsNone(conflicts)
                                    else:
                                        result = GitWorktreeOps.squash_merge(
                                            self.repo, "kiss/wt-a", mode,
                                        )
                                        self.assertEqual(result, MergeResult.CONFLICT)
                                self.assertTrue(save.saved)
                                self.assertEqual((self.repo / name).read_text(), "saved since\n")
                                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
                                self.assertEqual(
                                    (self.repo / "shape" / "old.txt").read_text(), "old\n",
                                )
                                self.assertFalse((self.repo / ".git" / "SQUASH_MSG").exists())
                            (self.repo / name).unlink()

    @posix_only("the hook is a sh script")
    def test_what_the_user_stages_as_the_merge_commits_stays_out_of_the_commit(self) -> None:
        """``git add`` takes none of the merge's locks: the commit holds what the merge staged.

        The user's work stays staged, and what a ``pre-commit`` hook
        adds to the commit is no change left behind (audit 2026-11-21,
        S6 F3).
        """
        (self.repo / "u.txt").write_text("u\n")
        _run("add", "u.txt", cwd=self.repo)
        _run("commit", "-m", "a file no branch touches", cwd=self.repo)
        baseline = self._make_branch()
        hook = self.repo / ".git" / "hooks" / "pre-commit"
        hook.parent.mkdir(exist_ok=True)
        hook.write_text("#!/bin/sh\necho formatted >> g.txt\ngit add g.txt\n")
        hook.chmod(0o755)

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                with Pause(_git.__code__, _stage_as_git_commits):
                    result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                self.assertEqual(result, MergeResult.SUCCESS)
                self.assertEqual(
                    _run("show", "--format=", "--name-only", "HEAD", cwd=self.repo).stdout,
                    "f.txt\ng.txt\n",
                )
                self.assertEqual(
                    _run("show", "HEAD:g.txt", cwd=self.repo).stdout, "g-agent\nformatted\n",
                )
                self.assertEqual(
                    GitWorktreeOps.status_porcelain(self.repo), "A  new.txt\nM  u.txt",
                )
            _run("reset", "--hard", "HEAD~1", cwd=self.repo)

    @posix_only("the hooks are sh scripts")
    def test_the_hooks_of_a_squash_are_told_the_merge_they_follow(self) -> None:
        """``git merge --squash <branch>`` named itself to its hooks in ``GIT_REFLOG_ACTION``.

        The merge is prepared apart and its hooks are run by ``git hook
        run``: without a baseline they are told the same, or the action
        the caller's environment names, which git keeps.  The pick of a
        baseline merge never told its hook (audit 2026-11-21, GW1 F4).
        """
        baseline = self._make_branch()
        log = self.tmp / "hooks.log"
        for name in ("post-index-change", "post-merge"):
            hook = self.repo / ".git" / "hooks" / name
            hook.parent.mkdir(exist_ok=True)
            hook.write_text(
                f'#!/bin/sh\necho "{name} $* [$GIT_REFLOG_ACTION]" >> {shlex.quote(str(log))}\n'
            )
            hook.chmod(0o755)

        squash = ["post-index-change 1 0 [merge kiss/wt-a]", "post-merge 1 [merge kiss/wt-a]"]
        for inherited, mode, told in (
            ("", None, squash), ("", baseline, []), ("caller", None, ["post-merge 1 [caller]"]),
        ):
            with self.subTest(baseline=mode, inherited=inherited):
                log.write_text("")
                with _scoped_env("GIT_REFLOG_ACTION", inherited or None):
                    result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                self.assertEqual(result, MergeResult.SUCCESS)
                ran = log.read_text().splitlines()
                # Git's own index writes.
                self.assertIn(f"post-index-change 1 0 [{inherited}]", ran)
                self.assertEqual(
                    [line for line in ran if "post-merge" in line or "[merge" in line], told,
                )
            _run("reset", "--hard", "HEAD~1", cwd=self.repo)

    def test_a_commit_made_as_git_applies_the_merge_is_not_taken_back(self) -> None:
        """The merge is computed onto the commit ``HEAD`` named: git refuses it onto another.

        Written there it would take the user's commit back.  Nothing
        is written, and the merge asked for again holds both.  A
        ``HEAD`` that names no commit takes no merge either.
        """
        (self.repo / "u.txt").write_text("u\n")
        _run("add", "u.txt", cwd=self.repo)
        _run("commit", "-m", "a file no branch touches", cwd=self.repo)
        _run("checkout", "-b", "kiss/wt-a", cwd=self.repo)
        (self.repo / "g.txt").write_text("g-baseline\n")
        _run("commit", "-am", "baseline", cwd=self.repo)
        baseline = _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip()
        (self.repo / "f.txt").write_text("a-agent\n")
        _run("commit", "-am", "agent", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                with Pause(_git.__code__, _commit_as_git_applies):
                    result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                self.assertEqual(result, MergeResult.CONFLICT)
                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
                self.assertEqual((self.repo / "f.txt").read_text(), "a\n")
                self.assertEqual(
                    GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode), MergeResult.SUCCESS,
                )
                self.assertEqual(
                    _run("show", "HEAD:u.txt", "HEAD:f.txt", cwd=self.repo).stdout,
                    "committed since\na-agent\n",
                )
            _run("reset", "--hard", "HEAD~2", cwd=self.repo)

        _run("checkout", "--orphan", "unborn", cwd=self.repo)
        staged = GitWorktreeOps.status_porcelain(self.repo)
        for mode in (baseline, None):
            with self.subTest(unborn=True, baseline=mode):
                self.assertEqual(
                    GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode), MergeResult.CONFLICT,
                )
                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), staged)

    def test_the_merge_is_committed_onto_the_commit_and_branch_it_was_computed_for(self) -> None:
        """A commit or a switch of the user's that lands before git commits refuses the merge.

        ``git commit`` takes whatever ``HEAD`` names as it starts: the
        merge's tree, computed before the user's commit, undid that
        commit, and after a ``git switch`` to a branch on the same
        commit the task's work went there.  Either way nothing of the
        merge stays, and asked for again it holds both.
        """
        (self.repo / "u.txt").write_text("u\n")
        _run("add", "u.txt", cwd=self.repo)
        _run("commit", "-m", "a file no branch touches", cwd=self.repo)
        _run("checkout", "-b", "kiss/wt-a", cwd=self.repo)
        (self.repo / "g.txt").write_text("g-baseline\n")
        _run("commit", "-am", "baseline", cwd=self.repo)
        baseline = _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip()
        (self.repo / "f.txt").write_text("a-agent\n")
        _run("commit", "-am", "agent", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        head = _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip()
        _run("branch", "other", cwd=self.repo)

        for mode in (baseline, None):
            with self.subTest(race="commit", baseline=mode):
                with Pause(_git.__code__, _commit_as_git_commits):
                    result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                self.assertEqual(result, MergeResult.MERGE_FAILED)
                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
                self.assertEqual(
                    _run("log", "--format=%s", f"{head}..HEAD", cwd=self.repo).stdout,
                    "the user's\n",
                )
                self.assertEqual(
                    GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode), MergeResult.SUCCESS,
                )
                self.assertEqual(
                    _run("show", "HEAD:u.txt", "HEAD:f.txt", cwd=self.repo).stdout,
                    "committed since\na-agent\n",
                )
            _run("reset", "--hard", head, cwd=self.repo)

            with self.subTest(race="switch", baseline=mode):
                with Pause(_git.__code__, _switch_as_git_names_the_merge):
                    result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                self.assertEqual(result, MergeResult.MERGE_FAILED)
                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
                self.assertEqual(
                    _run("rev-parse", "main", "other", cwd=self.repo).stdout, f"{head}\n{head}\n",
                )
            _run("switch", "main", cwd=self.repo)

    @posix_only("the hook is a sh script")
    def test_a_checkout_that_ends_on_another_branch_is_not_merged_into(self) -> None:
        """A ``post-checkout`` hook that switches again leaves the merge nowhere to land.

        ``git switch main`` reports success with ``HEAD`` on ``other``,
        on the same commit: the task's work was committed there and
        reported as merged into ``main``, and its branch deleted.
        """
        baseline = self._make_branch()
        head = _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip()
        _run("checkout", "-b", "other", cwd=self.repo)
        hook = self.repo / ".git" / "hooks" / "post-checkout"
        hook.parent.mkdir(exist_ok=True)
        hook.write_text(f"#!/bin/sh\nexec git -c core.hooksPath={os.devnull} switch -q other\n")
        hook.chmod(0o755)

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                wt = GitWorktree(self.repo, "kiss/wt-a", "main", self.tmp / "removed", mode)

                result, *_ = SorcarAgent("merge")._do_merge(wt)

                self.assertEqual(result, MergeResult.CHECKOUT_FAILED)
                self.assertEqual(
                    _run("rev-parse", "main", "other", cwd=self.repo).stdout, f"{head}\n{head}\n",
                )
                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
                self.assertTrue(GitWorktreeOps.branch_exists(self.repo, "kiss/wt-a"))

    @posix_only("the hook is a sh script")
    def test_a_commit_another_branch_held_before_is_not_taken_for_the_merge(self) -> None:
        """Where the merge was committed is asked of its branch, not of where ``HEAD`` is since.

        A ``post-commit`` hook switches to ``copy``, whose own commit
        has the tree and the parent of the merge's: taken for the
        merge's, committed on the wrong branch, it was taken off
        ``copy``, and the merge in place on ``main`` reported as failed.
        """
        baseline = self._make_branch()
        head = _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip()
        hook = self.repo / ".git" / "hooks" / "post-commit"
        hook.parent.mkdir(exist_ok=True)

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                self.assertEqual(
                    GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode), MergeResult.SUCCESS,
                )
                tree = _run("rev-parse", "HEAD^{tree}", cwd=self.repo).stdout.strip()
                _run("reset", "--hard", head, cwd=self.repo)
                copy = _run(
                    "commit-tree", tree, "-p", head, "-m", "copy's own", cwd=self.repo,
                ).stdout.strip()
                _run("update-ref", "refs/heads/copy", copy, cwd=self.repo)
                hook.write_text("#!/bin/sh\nexec git switch -q copy\n")
                hook.chmod(0o755)

                result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                self.assertEqual(result, MergeResult.SUCCESS)
                self.assertEqual(
                    _run("rev-parse", "copy", "main^", "main^{tree}", cwd=self.repo).stdout,
                    f"{copy}\n{head}\n{tree}\n",
                )
            hook.unlink(missing_ok=True)
            _run("switch", "main", cwd=self.repo)
            _run("reset", "--hard", head, cwd=self.repo)

    def test_a_switch_as_the_merge_is_applied_is_no_merge_with_nothing_to_do(self) -> None:
        """The merge is computed onto the commit that was read with the branch it is for.

        ``other`` holds the task's work already.  A ``git switch`` to it
        after the look at the branch had the merge computed onto its
        tip, where it changes nothing: reported as merged into ``main``,
        which has none of it, and the task branch deleted.
        """
        baseline = self._make_branch()
        head = _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip()
        _run("branch", "other", "kiss/wt-a", cwd=self.repo)

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                with Pause(GitWorktreeOps._apply_branch.__code__, _switch_as_the_merge_is_applied):
                    result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode, onto="main")

                self.assertEqual(result, MergeResult.CHECKOUT_FAILED)
                self.assertEqual(_run("rev-parse", "main", cwd=self.repo).stdout.strip(), head)
                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
            _run("switch", "main", cwd=self.repo)

    def test_nothing_to_merge_holds_for_the_commit_it_was_found_for_alone(self) -> None:
        """A merge that changes nothing is no success once the branch names another commit.

        ``main`` holds the task's work until the user takes its last
        commit off, after the look at ``HEAD``: "nothing to merge" was
        found for the commit read, and reported for a ``main`` that
        lacks the work would have the task branch deleted.
        """
        baseline = self._make_branch()
        _run("merge", "--ff-only", "kiss/wt-a", cwd=self.repo)
        rewound = _run("rev-parse", "HEAD~1", cwd=self.repo).stdout.strip()

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                with Pause(GitWorktreeOps._apply_branch.__code__, _rewind_as_the_merge_is_applied):
                    result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                self.assertEqual(result, MergeResult.CHECKOUT_FAILED)
                self.assertEqual(_run("rev-parse", "main", cwd=self.repo).stdout.strip(), rewound)
                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
            _run("reset", "--hard", "kiss/wt-a", cwd=self.repo)

    def test_a_conflict_is_not_resolved_into_a_branch_the_user_switched_to(self) -> None:
        """The retry of a conflicted merge goes to the branch the merge is for, or nowhere.

        After the merge into ``main`` conflicted the user switches to
        ``other``, where the same merge applies cleanly: it was
        committed there and reported as merged, and the task branch
        deleted with ``main`` holding none of it.
        """
        baseline = self._make_branch()
        _run("branch", "other", cwd=self.repo)
        (self.repo / "f.txt").write_text("main-version\n")
        _run("commit", "-am", "main's own", cwd=self.repo)
        heads = _run("rev-parse", "main", "other", cwd=self.repo).stdout
        _run("switch", "other", cwd=self.repo)

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                wt = GitWorktree(self.repo, "kiss/wt-a", "main", self.tmp / "removed", mode)

                result = resolve_merge_conflict(
                    SorcarAgent("merge"), wt, None, None, run_agent=_launched_resolver,
                )

                self.assertEqual(result, MergeResult.CONFLICT)
                self.assertEqual(_run("rev-parse", "main", "other", cwd=self.repo).stdout, heads)
                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
                self.assertFalse((self.repo / ".git" / "resolver-launched").exists())

    @posix_only("the hook is a sh script")
    def test_commits_a_hook_makes_on_top_of_the_merge_are_not_taken_for_it(self) -> None:
        """However many commits a ``post-commit`` hook adds, the merge below them is in place.

        With two of them the merge's commit was looked for among the
        last two and not found: the hook's last commit, which has the
        merge's tree, was taken off ``main`` as a misplaced merge, and
        the merge reported as failed.  Nor is a hook's commit taken off
        a merge that is misplaced (the user committed first): it holds
        the merge's tree, not what the merge asked git to commit.
        """
        (self.repo / "u.txt").write_text("u\n")
        _run("add", "u.txt", cwd=self.repo)
        _run("commit", "-m", "a file no branch touches", cwd=self.repo)
        baseline = self._make_branch()
        head = _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip()
        hook = self.repo / ".git" / "hooks" / "post-commit"
        hook.parent.mkdir(exist_ok=True)
        commit = f"git -c core.hooksPath={os.devnull} commit -q --allow-empty -m"
        hook.write_text(f"#!/bin/sh\n{commit} hook-one && exec {commit} hook-two\n")
        hook.chmod(0o755)

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                self.assertEqual(result, MergeResult.SUCCESS)
                made = _run("log", "--format=%s", f"{head}..main", cwd=self.repo).stdout
                self.assertEqual(made.splitlines()[:2], ["hook-two", "hook-one"])
                self.assertEqual(len(made.splitlines()), 3)
            _run("reset", "--hard", head, cwd=self.repo)

        with Pause(_git.__code__, _commit_as_git_commits):
            result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", baseline)

        self.assertNotEqual(result, MergeResult.SUCCESS)
        self.assertEqual(
            _run("log", "--format=%s", "-2", "main", cwd=self.repo).stdout, "hook-two\nhook-one\n",
        )

    def test_no_switch_lands_as_an_abort_reads_the_files_it_takes_back(self) -> None:
        """The abort of a conflicted merge holds the index lock from its look at the branch.

        A ``git switch`` to a branch on the same commit landed after
        that look: what the user then saved over the resolved file
        there was read as the resolver's and put back to ``main``'s.
        """
        baseline = self._make_branch()
        (self.repo / "f.txt").write_text("main-version\n")
        _run("commit", "-am", "main's own", cwd=self.repo)
        _run("branch", "other", cwd=self.repo)
        before = GitWorktreeOps.status_porcelain(self.repo)
        head = _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip()
        self.assertEqual(
            GitWorktreeOps.begin_conflicted_merge(self.repo, "kiss/wt-a", baseline), ["f.txt"],
        )
        _settling_resolver(None, "", self.repo)
        user = SwitchAsAbortReads()

        with Pause(GitWorktreeOps._tree_with_files.__code__, user):
            taken_back = GitWorktreeOps.abort_conflicted_merge(self.repo, before, head)

        assert user.switched is not None
        self.assertIn("index.lock", user.switched.stderr)
        self.assertTrue(taken_back)
        self.assertEqual(GitWorktreeOps.current_branch(self.repo), "main")
        self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")

    @posix_only("the git shim is a sh script")
    def test_a_merge_git_cannot_write_apart(self) -> None:
        """A rejected commit is taken back; old Git prepares the same merge apart.

        An invalid author date now fails at the real commit, rather than an
        intermediate synthetic fast-forward commit. Its clean rollback is
        MERGE_FAILED, just like a rejecting pre-commit hook. A capability shim
        then exercises the fallback and the unchanged-tree/no-commit case.
        """
        baseline = self._make_branch()
        head = _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip()
        old_git_path = _old_git_path(self.tmp)

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                with _scoped_env("GIT_AUTHOR_DATE", "no date"):
                    result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)
                self.assertEqual(result, MergeResult.MERGE_FAILED)
                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")

                with _scoped_env("PATH", old_git_path), _scoped_env("GIT_AUTHOR_DATE", None):
                    self.assertEqual(
                        GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode),
                        MergeResult.SUCCESS,
                    )
                    merged = _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip()
                    self.assertNotEqual(merged, head)
                    self.assertEqual((self.repo / "f.txt").read_text(), "a-agent\n")
                    self.assertEqual(
                        GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode),
                        MergeResult.SUCCESS,
                    )
                    self.assertEqual(
                        _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip(), merged,
                    )
            _run("reset", "--hard", head, cwd=self.repo)

    @posix_only("the smudge filter is a sh command")
    def test_a_save_during_the_creation_phase_is_never_overwritten(self) -> None:
        """An earlier checkout saves an ignored file at a later added path."""
        (self.repo / ".gitignore").write_text("*.local\n")
        _run("add", "-A", cwd=self.repo)
        _run("commit", "-m", "ignore local files", cwd=self.repo)
        baseline = self._make_branch()
        _run("checkout", "kiss/wt-a", cwd=self.repo)
        (self.repo / "a.txt").write_text("task a\n")
        (self.repo / "z.local").write_text("task z\n")
        _run("add", "-f", "a.txt", "z.local", cwd=self.repo)
        _run("commit", "-m", "two additions", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        (self.repo / ".git" / "info" / "attributes").write_text("a.txt filter=late\n")

        # "task z": the very bytes of the task's file, which git did not write either.
        for saved, mode in itertools.product(("USER", "task z"), (baseline, None)):
            smudge = f"sh -c 'cat; echo {saved} > z.local'"
            _run("config", "filter.late.smudge", smudge, cwd=self.repo)
            with self.subTest(saved=saved, baseline=mode):
                result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                self.assertEqual((self.repo / "z.local").read_text(), f"{saved}\n")
                self.assertEqual(result, MergeResult.CONFLICT)
                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
            (self.repo / "z.local").unlink(missing_ok=True)

    @posix_only("a file name with a newline in it")
    def test_only_a_file_git_is_known_to_have_created_is_taken_back(self) -> None:
        """A file saved where the merge adds one stays, though it holds the task's very bytes.

        A Stop that lands before git runs leaves no refusal to read,
        and git's refusal of a name with a newline names it over two
        lines: either way the save was taken for git's copy and removed.
        """
        baseline = self._make_branch()
        name = "new\nfile.txt"
        _run("checkout", "kiss/wt-a", cwd=self.repo)
        (self.repo / "a-new.txt").write_text("task a\n")
        (self.repo / name).write_text("task\n")
        _run("add", "-A", cwd=self.repo)
        _run("commit", "-m", "two additions", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)

        for stop, mode in itertools.product((True, False), (baseline, None)):
            with self.subTest(stop=stop, baseline=mode):
                save = SaveAsGitCreates(self.repo / name, "task\n", stop=stop)
                with Pause(_git.__code__, save):
                    if stop:
                        with self.assertRaises(KeyboardInterrupt):
                            GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)
                    else:
                        self.assertEqual(
                            GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode),
                            MergeResult.CONFLICT,
                        )

                self.assertEqual((self.repo / name).read_text(), "task\n")
                self.assertFalse((self.repo / "a-new.txt").exists())
                self.assertEqual(_run("status", "--porcelain", "-uno", cwd=self.repo).stdout, "")
            (self.repo / name).unlink(missing_ok=True)

    def _make_additions(self, *names: str) -> str:
        """Create ``kiss/wt-n``, which adds the files *names* and changes nothing else.

        Returns:
            The baseline commit SHA.
        """
        _run("checkout", "-b", "kiss/wt-n", cwd=self.repo)
        _run("commit", "--allow-empty", "-m", "baseline", cwd=self.repo)
        baseline = _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip()
        for name in names:
            (self.repo / name).write_text("task\n")
        _run("add", *names, cwd=self.repo)
        _run("commit", "-m", "additions", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        return baseline

    def test_a_stop_before_git_creates_the_only_new_file_leaves_a_save_there(self) -> None:
        """A file saved where the merge adds its only one stays when a Stop cuts the creation.

        The creation took nothing back, git having made nothing; the
        merge then took back its whole tree as written, the save with
        the task's very bytes included.
        """
        baseline = self._make_additions("new.txt")

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                save = SaveAsGitCreates(self.repo / "new.txt", "task\n", stop=True)
                with Pause(_git.__code__, save), self.assertRaises(KeyboardInterrupt):
                    GitWorktreeOps.squash_merge(self.repo, "kiss/wt-n", mode)

                self.assertEqual((self.repo / "new.txt").read_text(), "task\n")
                self.assertEqual(_run("status", "--porcelain", "-uno", cwd=self.repo).stdout, "")
            (self.repo / "new.txt").unlink(missing_ok=True)

    def test_a_stop_before_git_creates_any_new_file_takes_the_changed_ones_back(self) -> None:
        """The files a merge changed go back when a Stop lands before it adds its new ones.

        The merge takes nothing back before all its files are written,
        so the writing itself does: the changed files stayed in the
        tree, unstaged, with the task stopped.
        """
        baseline = self._make_branch()
        _run("checkout", "kiss/wt-a", cwd=self.repo)
        (self.repo / "new.txt").write_text("task\n")
        _run("add", "new.txt", cwd=self.repo)
        _run("commit", "-m", "agent 3", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                stop = StopOnceTheChangedFilesAreWritten()
                with Pause(_git.__code__, stop), self.assertRaises(KeyboardInterrupt):
                    GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                self.assertTrue(stop.stopped)
                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "")
                self.assertEqual((self.repo / "f.txt").read_text(), "a\n")

    def test_a_file_put_in_place_of_one_git_created_is_not_taken_back(self) -> None:
        """A save through a temporary file replaces what git made: the same bytes, another file.

        Git then refuses the next addition, and the rollback took the
        save for git's copy by its bytes and removed it.  So it did
        where git's stat data holds no inode (``core.checkStat=minimal``;
        Git for Windows has none to hold): a file of the same size, put
        in place within the second git made its copy in, is git's own
        to ``diff-files``.
        """
        baseline = self._make_additions("new.txt", "z.txt")

        for check_stat, mode in itertools.product(("default", "minimal"), (baseline, None)):
            with self.subTest(check_stat=check_stat, baseline=mode):
                _run("config", "core.checkStat", check_stat, cwd=self.repo)
                save = ReplaceAsGitCreates(self.repo / "new.txt", self.repo / "z.txt")
                with Pause(_git.__code__, save):
                    result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-n", mode)

                self.assertEqual(result, MergeResult.CONFLICT)
                self.assertEqual((self.repo / "new.txt").read_text(), "task\n")
                self.assertEqual((self.repo / "z.txt").read_text(), "the user's\n")
            for name in ("new.txt", "z.txt"):
                (self.repo / name).unlink(missing_ok=True)

    def test_a_file_deleted_as_git_made_it_does_not_stop_the_merge(self) -> None:
        """A file that is gone before its inode is read has none: the merge commits without it."""
        baseline = self._make_additions("new.txt")

        with Pause(_file_id.__code__, _delete_as_its_inode_is_read):
            result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-n", baseline)

        self.assertEqual(result, MergeResult.SUCCESS)
        self.assertEqual(_run("status", "--porcelain", cwd=self.repo).stdout, " D new.txt\n")

    @posix_only("the smudge filter and rejecting hook are sh commands")
    def test_a_save_during_restoration_never_loses_its_directory(self) -> None:
        """Restoring a.txt populates shape/ before the original shape file is restored."""
        (self.repo / ".gitignore").write_text("*.local\n")
        (self.repo / "a.txt").write_text("original a\n")
        (self.repo / "shape").write_text("original shape\n")
        _run("add", "-A", cwd=self.repo)
        _run("commit", "-m", "two files", cwd=self.repo)
        baseline = self._make_branch()
        _run("checkout", "kiss/wt-a", cwd=self.repo)
        _run("rm", "a.txt", "shape", cwd=self.repo)
        (self.repo / "shape").mkdir()
        (self.repo / "shape" / "task.txt").write_text("task shape\n")
        _run("add", "-A", cwd=self.repo)
        _run("commit", "-m", "replace shape", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        _run("config", "filter.late.smudge",
             "sh -c 'cat; mkdir -p shape; echo USER > shape/private.local'", cwd=self.repo)
        (self.repo / ".git" / "info" / "attributes").write_text("a.txt filter=late\n")
        hook = self.repo / ".git" / "hooks" / "pre-commit"
        hook.write_text("#!/bin/sh\nexit 1\n")
        hook.chmod(0o755)

        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)

                self.assertEqual((self.repo / "shape" / "private.local").read_text(), "USER\n")
                self.assertEqual(result, MergeResult.CONFLICT)
            (self.repo / ".git" / "info" / "attributes").write_text("")
            _run("reset", "--hard", cwd=self.repo)
            (self.repo / ".git" / "info" / "attributes").write_text("a.txt filter=late\n")

    @posix_only("the cross-device test uses a private Linux mount namespace")
    def test_index_publication_across_filesystems(self) -> None:
        """The scratch index and the real index need not live on the same filesystem."""
        if not shutil.which("unshare"):
            self.skipTest("unshare is unavailable")
        mount = self.tmp / "mounted"
        mount.mkdir()
        script = self.tmp / "crossfs.py"
        script.write_text(
            "import sys, tempfile\nfrom pathlib import Path\n"
            "from kiss.agents.sorcar.git_worktree import GitWorktreeOps as O, MergeResult\n"
            "from kiss.tests.agents.sorcar.test_git_worktree_locking_and_paths "
            "import _make_repo, _run\n"
            "repo = _make_repo(Path(sys.argv[1]) / 'repo')\n"
            "if repo.stat().st_dev == Path(tempfile.gettempdir()).stat().st_dev:\n"
            "    sys.exit('the repository is not on a filesystem of its own')\n"
            "base = _run('rev-parse', 'HEAD', cwd=repo).stdout.strip()\n"
            "_run('checkout', '-b', 'kiss/task', cwd=repo)\n"
            "(repo / 'f.txt').write_text('task\\n')\n"
            "_run('commit', '-am', 'task', cwd=repo)\n"
            "_run('checkout', 'main', cwd=repo)\n"
            "merged = O.squash_merge(repo, 'kiss/task', base)\n"
            "if merged != MergeResult.SUCCESS:\n"
            "    sys.exit(f'the merge ended {merged!r}')\n"
            "if O.status_porcelain(repo) != '':\n"
            "    sys.exit(f'the merge left changes: {O.status_porcelain(repo)!r}')\n"
            "print('crossfs merged')\n"
        )
        # Exit 77 says only that the namespace or the mount was refused.
        result = run_process_group(
            ["unshare", "-Ur", "-m", "sh", "-c",
             'mount -t tmpfs -o size=16M tmpfs "$1" || exit 77; exec "$2" "$3" "$1"',
             "sh", str(mount), sys.executable, str(script)],
            60, env=source_pinned_env(),
        )
        refused = result.returncode == 77 or (
            result.returncode != 0 and result.stderr.startswith("unshare:")
        )
        if refused:
            self.skipTest(f"user/mount namespaces are unavailable: {result.stderr.strip()}")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(result.stdout, "crossfs merged\n")

    def test_prefix_overlapping_staging_is_preserved(self) -> None:
        """A task file cannot replace the only staged copy of a user's child path."""
        (self.repo / "shape").mkdir()
        (self.repo / "shape" / "old.txt").write_text("base\n")
        _run("add", "shape", cwd=self.repo)
        _run("commit", "-m", "directory", cwd=self.repo)
        baseline = _run("rev-parse", "HEAD", cwd=self.repo).stdout.strip()
        _run("checkout", "-b", "kiss/wt-a", cwd=self.repo)
        _run("rm", "shape/old.txt", cwd=self.repo)
        (self.repo / "shape").write_text("task\n")
        _run("add", "shape", cwd=self.repo)
        _run("commit", "-m", "replace directory", cwd=self.repo)
        _run("checkout", "main", cwd=self.repo)
        for mode in (baseline, None):
            with self.subTest(baseline=mode):
                with Pause(GitWorktreeOps._move_written_files.__code__, _stage_a_child):
                    result = GitWorktreeOps.squash_merge(self.repo, "kiss/wt-a", mode)
                self.assertEqual(result, MergeResult.CONFLICT)
                self.assertEqual(_run("show", ":shape/new", cwd=self.repo).stdout, "PRIVATE\n")
                self.assertEqual((self.repo / "shape" / "old.txt").read_text(), "base\n")
                self.assertEqual(GitWorktreeOps.status_porcelain(self.repo), "AD shape/new")
            _run("reset", "--hard", cwd=self.repo)
            (self.repo / ".git" / "user-staged").unlink()

    def test_current_branch_round_trip_with_a_same_named_tag(self) -> None:
        """A branch/tag collision must not turn branch restoration into detached HEAD."""
        for name in ("main", "heads/topic"):
            with self.subTest(branch=name):
                if name != "main":
                    _run("checkout", "-b", name, cwd=self.repo)
                _run("tag", name, cwd=self.repo)
                original = GitWorktreeOps.current_branch(self.repo)
                self.assertEqual(original, name)
                assert original is not None
                _run("checkout", "--detach", cwd=self.repo)
                self.assertIsNone(GitWorktreeOps.current_branch(self.repo))
                self.assertEqual(GitWorktreeOps.checkout(self.repo, original), (True, ""))
                self.assertEqual(
                    _run("symbolic-ref", "HEAD", cwd=self.repo).stdout.strip(),
                    f"refs/heads/{name}",
                )
                self.assertEqual(GitWorktreeOps.current_branch(self.repo), name)

    def test_checkout_takes_no_file_or_tag_for_a_deleted_branch(self) -> None:
        """A tracked file or a tag named like a branch that is gone is not checked out."""
        (self.repo / "as-file").write_text("x\n")
        _run("add", "as-file", cwd=self.repo)
        _run("commit", "-m", "a file", cwd=self.repo)
        _run("tag", "as-tag", "HEAD^", cwd=self.repo)
        head = _run("rev-parse", "HEAD", cwd=self.repo).stdout
        for name in ("as-file", "as-tag"):
            with self.subTest(name=name):
                ok, err = GitWorktreeOps.checkout(self.repo, name)
                self.assertFalse(ok)
                self.assertTrue(err)
                self.assertEqual(GitWorktreeOps.current_branch(self.repo), "main")
                self.assertEqual(_run("rev-parse", "HEAD", cwd=self.repo).stdout, head)

    def test_successful_baseline_merge_still_works(self) -> None:
        """The happy path is unaffected by the new cleanup."""
        baseline = self._make_branch()
        result = GitWorktreeOps.squash_merge_from_baseline(
            self.repo, "kiss/wt-a", baseline,
        )
        self.assertEqual(result, MergeResult.SUCCESS)
        self.assertEqual((self.repo / "g.txt").read_text(), "g-agent\n")


@posix_only("shebang git shim on PATH cannot shadow git.exe on Windows")
class ReclaimEfficiencyTest(unittest.TestCase):
    """D1: reclaim must stage once and reuse ``cleanup_partial``."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss_e_d1_"))
        self.repo = _make_repo(self.tmp / "repo")
        self.log = self.tmp / "git-calls.log"
        real_git = shutil.which("git")
        assert real_git is not None
        shim_dir = self.tmp / "bin"
        shim_dir.mkdir()
        shim = shim_dir / "git"
        shim.write_text(
            "#!/bin/sh\n"
            f'printf "%s\\n" "$*" >> {shlex.quote(str(self.log))}\n'
            f'exec {shlex.quote(real_git)} "$@"\n'
        )
        shim.chmod(0o755)
        self._saved_path = os.environ["PATH"]
        os.environ["PATH"] = f"{shim_dir}{os.pathsep}{self._saved_path}"

    def tearDown(self) -> None:
        os.environ["PATH"] = self._saved_path
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _count(self, needle: str) -> int:
        """Count logged git invocations containing *needle*."""
        if not self.log.exists():
            return 0
        return sum(1 for line in self.log.read_text().splitlines()
                   if needle in line)

    def test_reclaim_stages_once_and_does_not_double_prune(self) -> None:
        """One orphan reclaim runs ``git add -A`` exactly once."""
        wt_dir = self.repo / ".kiss-worktrees" / "kiss_wt-a"
        self.assertTrue(GitWorktreeOps.create(self.repo, "kiss/wt-a", wt_dir))
        GitWorktreeOps.save_original_branch(self.repo, "kiss/wt-a", "main")
        (wt_dir / "agent.txt").write_text("agent work\n")

        self.log.write_text("")
        reclaimed = GitWorktreeOps.reclaim_orphaned_worktrees(self.repo)

        self.assertEqual(reclaimed, 1)
        self.assertEqual(self._count(" add -A"), 1)
        self.assertLessEqual(self._count(" worktree prune"), 2)
        self.assertEqual(
            (self.repo / "agent.txt").read_text(), "agent work\n",
        )
        self.assertFalse(wt_dir.exists())
        self.assertFalse(
            GitWorktreeOps.branch_exists(self.repo, "kiss/wt-a"),
        )


class RaceDelayHookTest(unittest.TestCase):
    """The test-only race hook must never disturb production.

    Unset, empty and malformed values (no sleep) and a valid one (one
    sleep) are checked once, in ``test_persistence_ownership_and_txn.py``
    (``test_race_delay_sleeps_only_for_a_valid_value``).
    """

    def test_an_oversized_value_is_capped(self) -> None:
        """A stray large value can never stall a real run: 60 s ends well within 30 s."""
        probe = subprocess.run(
            [sys.executable, "-c", "from kiss.core.locked import _race_delay; _race_delay()"],
            env=source_pinned_env(**{_RACE_DELAY_ENV: "60"}),
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr)


class IndexLockLinkTest(unittest.TestCase):
    """The index lock is the file the lock made, never a file from elsewhere."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss_index_lock_"))
        self.repo = _make_repo(self.tmp / "repo")
        self.other = self.tmp / "elsewhere.txt"
        self.other.write_text("of another user")

    def tearDown(self) -> None:
        sys.setprofile(None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _swap_as_the_lock_is_linked(self, frame: Any, event: str, arg: Any) -> None:
        """Put a link to the other file in the place of the lock's file, as it gets its name."""
        if event == "c_call" and arg is os.link and frame.f_code.co_name == "_locked_index":
            (owner,) = (self.repo / ".git").glob("kiss-index-*")
            owner.unlink()
            owner.symlink_to(self.other)

    def test_a_link_in_the_place_of_the_locks_file_names_no_other_file(self) -> None:
        """A program that writes the git dir gets no file of somebody else named in it.

        ``os.link`` follows a symbolic link at its source by default: the
        lock was then a second name of the file the link leads to, which
        whoever reads the repository (a folder shared with another user of
        the machine) read under that name.
        """
        sys.setprofile(self._swap_as_the_lock_is_linked)
        with _locked_index(self.repo) as (_index, lock):
            sys.setprofile(None)
            self.assertTrue(lock.is_symlink())
            self.assertEqual(self.other.stat().st_nlink, 1)
        self.assertFalse(os.path.lexists(lock))
        self.assertEqual(self.other.read_text(), "of another user")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
