# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A Stop during the ``commit_and_merge`` tool's merge gives the user's stash back.

``_do_merge_locked`` stashes the user's uncommitted main-tree edits,
checks out the original branch, squash-merges the task branch and pops
the stash.  The runner's Stop injects ``KeyboardInterrupt`` into the
task thread, and CPython raises it at the first bytecode after
whichever git call is in flight: a user pressing Stop while the squash
commit's ``pre-commit`` hook runs (linters take seconds) lands between
the stash push and the pop.  The merge used to shield only the conflict
resolver sub-step, so the interrupt left the user's edits sitting in
``git stash`` with no warning.

These tests drive the real merge from a worker thread against a real
repository whose ``pre-commit`` hook signals the test and lingers until
the test lets it go; the test injects the interrupt exactly as the runner does
(``PyThreadState_SetAsyncExc``) while the commit is in flight.
"""

from __future__ import annotations

import _thread
import functools
import logging
import os
import re
import shlex
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktreeOps, _git
from kiss.tests.agents.sorcar.conftest import make_repo
from kiss.tests.conftest import posix_only
from kiss.tests.lock_injection import inject, inject_stop
from kiss.tests.server.conftest import run_git_checked

pytestmark = posix_only("the lingering git hooks are sh scripts")

USER_NOTES = "uncommitted user notes\n"


def _make_repo(path: Path) -> Path:
    """Create the merge tests' repository: ``f.txt`` committed on ``main``."""
    return make_repo(path, {"f.txt": "a\nb\nc\n"})


def _linger_until(release: Path) -> str:
    """Shell that waits until *release* exists (60 s at most, a safety bound)."""
    released = shlex.quote(str(release))
    return f"i=0; while [ ! -e {released} ] && [ $i -lt 1200 ]; do sleep 0.05; i=$((i+1)); done"


def _install_lingering_pre_commit(repo: Path, hooks: Path, ready: Path) -> None:
    """Make every commit in *repo* touch *ready*, then linger until :func:`released` of it."""
    hooks.mkdir()
    hook = hooks / "pre-commit"
    hook.write_text(
        f"#!/bin/sh\ntouch {shlex.quote(str(ready))}\n{_linger_until(released(ready))}\nexit 0\n"
    )
    hook.chmod(0o755)
    run_git_checked(repo, "config", "core.hooksPath", str(hooks))


def released(ready: Path) -> Path:
    """The file whose creation lets the git step that touched *ready* go on."""
    return ready.with_name(ready.name + ".release")


def stop_once_ready(worker: _MergeThread, ready: Path) -> None:
    """Start *worker*; inject the Stop while git lingers after touching *ready*.

    Git is let go (:func:`released`) on every exit, after the injection;
    the Stop must have ended *worker* with ``KeyboardInterrupt``.
    """
    worker.start()
    try:
        deadline = time.monotonic() + 30
        while not ready.exists():
            assert time.monotonic() < deadline, "git never reached its lingering step"
            assert worker.is_alive(), f"ended early: {worker.raised!r}"
            time.sleep(0.002)
        assert inject(worker) == 1
    finally:
        released(ready).touch()
        worker.join(timeout=30)
    assert not worker.is_alive()
    assert isinstance(worker.raised, KeyboardInterrupt), repr(worker.raised)


class _MergeThread(threading.Thread):
    """Runs *call* (``agent.merge``, a ``stash_pop``) and keeps whatever it raised."""

    def __init__(self, call: Callable[[], object]) -> None:
        super().__init__(daemon=True)
        self.call = call
        self.raised: BaseException | None = None

    def run(self) -> None:
        try:
            self.call()
        except BaseException as exc:
            self.raised = exc


def _install_racing_git(tmpdir: Path, repo: Path, after_drop: str) -> str:
    """Return a ``PATH`` whose ``git`` loses its first ``stash drop`` to the user's own stash.

    The user's entry is pushed just before the real drop runs, so the drop,
    which goes by position, takes theirs; the shell *after_drop* then runs
    before the script ends.  Every other command is git's own.
    """
    found = shutil.which("git")
    assert found is not None
    real, raced = shlex.quote(found), shlex.quote(str(tmpdir / "raced"))
    quoted_repo = shlex.quote(str(repo))
    (tmpdir / "bin").mkdir()
    script = tmpdir / "bin" / "git"
    script.write_text(
        "#!/bin/sh\n"
        f'case " $* " in *" stash drop "*) if [ ! -e {raced} ]; then\n'
        f"    touch {raced}\n"
        f"    echo \"the user's work\" > {shlex.quote(str(repo / 'u.txt'))}\n"
        f"    {real} -C {quoted_repo} stash push -q --include-untracked"
        " -m \"the user's own\" -- u.txt\n"
        f'    {real} "$@"; status=$?\n'
        f"    {after_drop}\n"
        "    exit $status\n"
        "fi;; esac\n"
        f'exec {real} "$@"\n'
    )
    script.chmod(0o755)
    return f"{script.parent}{os.pathsep}{os.environ['PATH']}"


def _stop_as_the_drop_thread_starts(
    previous: Callable[..., object] | None, frame: FrameType, event: str, arg: Any,
) -> None:
    """Profile hook: inject the Stop as ``_drop_stash``'s call that starts its thread returns.

    It then gives the thread back its *previous* profile hook.
    """
    if (event == "c_return" and arg is _thread.start_new_thread
            and frame.f_code is GitWorktreeOps._drop_stash.__code__):
        sys.setprofile(previous)
        inject(threading.current_thread())


AGENT_EDIT = "a\nB-agent\nc\n"


class MergeStopRepo:
    """A repo and an agent whose worktree holds one committed edit, cleaned up however a test ends.

    A test that runs the merge on a thread keeps it in ``self.merger``:
    the teardown lets its git hooks go (``self.release``, the file the
    hooks of a subclass wait for), stops it and waits for it before the
    worktree is discarded and the files it may still use are deleted.
    A failed setup is torn down too (pytest skips the teardown then).
    """

    def setup_method(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp())
        self.ready = self.tmpdir / "ready"
        self.release = self.tmpdir / "release"
        self.hooks = self.tmpdir / "hooks"
        self.merger: _MergeThread | None = None
        self.agent = ChatSorcarAgent("test")
        try:
            self.repo = _make_repo(self.tmpdir / "repo")
            self.agent.work_dir = str(self.repo)
            assert self.agent.create_worktree().startswith("Created worktree ")
            wt = self.agent._wt
            assert wt is not None
            self.wt = wt
            (wt.wt_dir / "f.txt").write_text(AGENT_EDIT)
            assert GitWorktreeOps.commit_all(wt.wt_dir, "agent work")
            self.prepare()
        except BaseException:
            self.teardown_method()
            raise

    def prepare(self) -> None:
        """Finish a subclass's setup (its hooks); a failure here is torn down as well."""

    def teardown_method(self) -> None:
        merger = self.merger
        if merger is not None and merger.is_alive():
            self.release.touch()
            inject_stop(merger)
            merger.join(timeout=30)
            if merger.is_alive():
                pytest.fail(f"the merge outlived its Stop; {self.tmpdir} is left in place")
        if self.agent._wt is not None:
            try:
                self.agent.discard()
            except Exception:
                pass
        shutil.rmtree(self.tmpdir, ignore_errors=True)


class TestStopDuringSquashCommit(MergeStopRepo):
    """Stop lands right after the squash commit returns, before the stash pop."""

    def prepare(self) -> None:
        _install_lingering_pre_commit(self.repo, self.hooks, self.ready)

    def _merge_stopped_during_commit(self) -> None:
        """Run the merge on a thread and inject the Stop while ``git commit`` runs."""
        stop_once_ready(_MergeThread(self.agent.merge), self.ready)

    def test_users_edits_are_restored_from_the_stash(self) -> None:
        (self.repo / "notes.txt").write_text(USER_NOTES)

        self._merge_stopped_during_commit()

        assert _git("stash", "list", cwd=self.repo).stdout == ""
        assert (self.repo / "notes.txt").read_text() == USER_NOTES
        assert "?? notes.txt" in GitWorktreeOps.status_porcelain(self.repo)
        assert _git("rev-parse", "--verify", self.wt.branch, cwd=self.repo).returncode == 0
        assert self.agent._merge_conflict_warning is None

    def test_clean_main_tree_needs_no_pop(self) -> None:
        self._merge_stopped_during_commit()

        assert _git("stash", "list", cwd=self.repo).stdout == ""
        assert _git("rev-parse", "--verify", self.wt.branch, cwd=self.repo).returncode == 0
        assert self.agent._merge_conflict_warning is None


class TestDropTookTheUsersEntry:
    """A drop that removed the user's own stash entry puts it back, Stop or not.

    ``git stash drop`` goes by position, and the user's ``git stash`` (which
    takes none of the merge's locks) moves every position between the look
    at the list and the drop.  The entry the drop then removed is in no ref
    until it is stored back: a Stop between the two used to lose it.
    """

    def setup_method(self) -> None:
        # A space in the root makes every path the racing git's shell sees need quoting.
        self.tmpdir = Path(tempfile.mkdtemp(prefix="stash drop "))
        self.repo = _make_repo(self.tmpdir / "repo")
        (self.repo / "f.txt").write_text(USER_NOTES)
        assert GitWorktreeOps.stash_if_dirty(self.repo) is True

    def teardown_method(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_a_stop_as_the_drop_ends_does_not_lose_it(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        dropped = self.tmpdir / "dropped"
        after_drop = f"touch {shlex.quote(str(dropped))}; {_linger_until(released(dropped))}"
        monkeypatch.setenv("PATH", _install_racing_git(self.tmpdir, self.repo, after_drop))
        popper = _MergeThread(functools.partial(GitWorktreeOps.stash_pop, self.repo))
        stop_once_ready(popper, dropped)

        listed = _git("stash", "list", cwd=self.repo).stdout.splitlines()
        assert len(listed) == 1 and listed[0].endswith("the user's own"), listed
        assert (self.repo / "f.txt").read_text() == USER_NOTES

    def test_a_stop_as_the_drop_starts_waits_for_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The Stop raised as the call that starts the drop's thread returns is raised once
        that thread has ended.  (With no thread to be had the drop runs on the caller's,
        as before: that takes a process out of threads, which no test here makes.)"""
        monkeypatch.setenv("PATH", _install_racing_git(self.tmpdir, self.repo, "sleep 0.5"))
        previous = sys.getprofile()
        sys.setprofile(functools.partial(_stop_as_the_drop_thread_starts, previous))
        try:
            with pytest.raises(KeyboardInterrupt):
                GitWorktreeOps.stash_pop(self.repo)
        finally:
            sys.setprofile(previous)

        listed = _git("stash", "list", cwd=self.repo).stdout.splitlines()
        assert len(listed) == 1 and listed[0].endswith("the user's own"), listed
        assert (self.repo / "f.txt").read_text() == USER_NOTES

    def test_one_that_cannot_be_stored_back_is_named_for_recovery(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    ) -> None:
        lock = self.repo / ".git" / "refs" / "stash.lock"  # git cannot update refs/stash
        after_drop = f": > {shlex.quote(str(lock))}"
        monkeypatch.setenv("PATH", _install_racing_git(self.tmpdir, self.repo, after_drop))
        with caplog.at_level(logging.ERROR, logger="kiss.agents.sorcar.git_worktree"):
            assert GitWorktreeOps.stash_pop(self.repo)
        lock.unlink()

        recovery = re.search(r"git stash store ([0-9a-f]{40})", caplog.text)
        assert recovery, caplog.text
        assert _git("stash", "store", recovery[1], cwd=self.repo).returncode == 0
        assert _git("stash", "pop", cwd=self.repo).returncode == 0
        assert (self.repo / "u.txt").read_text() == "the user's work\n"
