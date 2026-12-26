# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the cluster-3 server fixes (audit G1, G2, G3, G8).

* ``explorer.git_action`` mutates the main tree's HEAD/index, so it
  must queue behind :func:`kiss.agents.sorcar.git_worktree.repo_lock`
  like every other main-tree mutation (auto-commit, the worktree merge
  transaction) instead of interleaving with them.
* ``processes.run_capped`` (behind ``fs_actions``) must enforce its timeout even when a
  grandchild of the command inherited the stdout pipe: the whole
  process group is killed, and ``compare_files`` disables
  ``diff.external`` / ``GIT_EXTERNAL_DIFF`` so no such grandchild is
  spawned in the first place.
* The file-index worker must survive a root whose name is not valid
  UTF-8 (``str.encode`` raised on the surrogate-escaped path; the
  exception escaped ``_build`` and killed the only worker thread), and
  ``_save_listings`` must not leak its temp file when the final
  ``os.replace`` fails.

Everything is real: temp git repositories, real threads, real
subprocesses, no mocks.
"""

from __future__ import annotations

import errno
import os
import stat
import sys
import threading
import time
from pathlib import Path

import pytest

from kiss.agents.sorcar.git_worktree import repo_lock
from kiss.core.processes import run_capped
from kiss.server import fs_actions
from kiss.server.explorer import git_action
from kiss.server.file_index import FileIndexRegistry, _save_listings
from kiss.tests.agents.sorcar.test_git_worktree_timeout import _running_in_group
from kiss.tests.conftest import posix_only
from kiss.tests.server.conftest import init_repo, run_git, run_git_checked
from kiss.tests.server.test_explorer_sweep1026 import _parked_at_the_lock

#: Shell source of a descendant that writes its process group to the file
#: ``$1`` (whole, by a rename) and then stays, holding the pipes it inherited.
_DESCENDANT = 'ps -o pgid= -p $$ > "$1.tmp" && mv "$1.tmp" "$1"; exec sleep 60'


def _spawning(pgid_file: Path, then: str, descendant_redirect: str = "") -> list[str]:
    """A ``sh`` command that starts :data:`_DESCENDANT`, waits until it started, then runs *then*.

    *pgid_file* is passed as ``$1``, never spliced into the source, so
    no character of the temp path can change the script.
    """
    script = (
        f"sh -c '{_DESCENDANT}' sh \"$1\" {descendant_redirect}& "
        f'until [ -e "$1" ]; do sleep 0.01; done; {then}'
    )
    return ["sh", "-c", script, "sh", str(pgid_file)]


def _survivors(pgid_file: Path) -> list[str]:
    """The running members of the descendant's group, once given up to 10 s to die."""
    assert pgid_file.exists(), "the descendant never started"
    pgid = int(pgid_file.read_text())
    deadline = time.monotonic() + 10
    while (survivors := _running_in_group(pgid)) and time.monotonic() < deadline:
        time.sleep(0.05)
    return survivors


def _repo(path: Path) -> str:
    """Create a repository with one commit at *path*; return its HEAD sha."""
    init_repo(path)
    return run_git_checked(path, "rev-parse", "HEAD").strip()


class TestGitActionTakesRepoLock:
    """G1: the commit-graph actions serialise with the merge transaction."""

    def test_git_action_blocks_while_repo_lock_is_held(self, tmp_path: Path) -> None:
        """A ``createTag`` waits for ``repo_lock`` and runs once it is released."""
        repo = tmp_path / "repo"
        sha = _repo(repo)
        results: list[dict[str, object]] = []

        def create_tag() -> None:
            results.append(git_action(str(repo), "createTag", sha, name="locked-tag"))

        # The test thread holds the lock: leaving the ``with`` always
        # releases it, so no holder thread can outlive a failed check.
        actor = threading.Thread(target=create_tag, daemon=True)
        try:
            with repo_lock(repo):
                actor.start()
                assert _parked_at_the_lock(actor), "git_action is not waiting for repo_lock"
                assert not results
                assert "locked-tag" not in run_git_checked(repo, "tag", "--list").split()
        finally:
            if actor.ident is not None:
                actor.join(timeout=30)
        assert not actor.is_alive(), "git_action never ran after repo_lock was released"
        assert results and results[0].get("ok") is True, results
        assert "locked-tag" in run_git_checked(repo, "tag", "--list").split()

    def test_git_action_without_contention_still_works(self, tmp_path: Path) -> None:
        """The lock is uncontended in the common case: the action just runs."""
        repo = tmp_path / "repo"
        sha = _repo(repo)
        result = git_action(str(repo), "checkoutDetached", sha)
        assert result.get("ok") is True, result
        # ``symbolic-ref -q`` exits 1 for a detached HEAD alone (128 is an error).
        assert run_git(repo, "symbolic-ref", "-q", "HEAD").returncode == 1


class TestRunCappedKillsProcessGroup:
    """G2/G9: a timed-out command cannot wedge the caller through a grandchild."""

    @posix_only("the grandchild-spawning command is a /bin/sh script")
    def test_timeout_kills_grandchild_holding_the_pipe(self, tmp_path: Path) -> None:
        """A grandchild that inherited stdout dies with the timed-out command."""
        pgid_file = tmp_path / "pgid"
        start = time.monotonic()
        out = run_capped(
            _spawning(pgid_file, "sleep 60"), limit=1 << 20, timeout=3, keep_stderr=65536,
        )
        elapsed = time.monotonic() - start
        assert out.timed_out is True
        assert elapsed < 20, (
            f"run_capped blocked for {elapsed:.1f}s past a 3s cap: the grandchild "
            "kept the stdout pipe open"
        )
        assert _survivors(pgid_file) == [], "the grandchild outlived the timeout"

    @posix_only("the grandchild-spawning command is a /bin/sh script")
    def test_timeout_applies_after_the_leader_exited(self, tmp_path: Path) -> None:
        """A descendant holding stdout after ``exit 0`` is still killed at the cap."""
        pgid_file = tmp_path / "pgid"
        start = time.monotonic()
        out = run_capped(
            _spawning(pgid_file, "exit 0"), limit=1 << 20, timeout=3, keep_stderr=65536,
        )
        elapsed = time.monotonic() - start
        assert out.timed_out is True
        assert elapsed < 20, f"run_capped waited {elapsed:.1f}s for an orphan to exit"
        assert _survivors(pgid_file) == [], "the orphan outlived the timeout"

    @posix_only("the grandchild-spawning command is a /bin/sh script")
    def test_stray_stderr_holder_is_reaped_after_completion(self, tmp_path: Path) -> None:
        """A finished command whose orphan only holds stderr returns promptly."""
        pgid_file = tmp_path / "pgid"
        cmd = _spawning(pgid_file, "echo hi; exit 0", descendant_redirect=">/dev/null ")
        start = time.monotonic()
        out = run_capped(cmd, limit=1 << 20, timeout=30, keep_stderr=65536)
        elapsed = time.monotonic() - start
        assert out.timed_out is False
        assert out.returncode == 0
        assert out.stdout == b"hi\n"
        assert elapsed < 20, f"run_capped waited {elapsed:.1f}s on a stray stderr holder"
        assert _survivors(pgid_file) == [], "the stray stderr holder was not reaped"

    def test_fast_command_is_not_stamped_timed_out(self) -> None:
        """A command that finishes within the cap reports ``timed_out=False``."""
        out = run_capped(["git", "--version"], limit=1 << 20, timeout=5.0, keep_stderr=65536)
        assert out.timed_out is False
        assert out.returncode == 0
        assert out.stdout.startswith(b"git version")

    def test_deadline_outlives_stdout_eof(self) -> None:
        """A process that closes stdout and runs past the cap is a timeout.

        Regression: ``finished`` was set at stdout EOF, which disarmed
        the timer while the process was still alive; a fixed 5 s wait
        then replaced the caller's deadline and reported success.
        """
        cmd = [sys.executable, "-c", "import os, time; os.close(1); time.sleep(10)"]
        start = time.monotonic()
        out = run_capped(cmd, limit=1024, timeout=0.3, keep_stderr=65536)
        elapsed = time.monotonic() - start
        assert out.timed_out is True
        assert out.returncode != 0
        assert elapsed < 2.0, f"run_capped returned after {elapsed:.1f}s on a 0.3s cap"

    def test_exit_before_deadline_after_stdout_eof_is_not_a_timeout(self) -> None:
        """A process that closes stdout, then exits within the cap, is complete.

        The deadline, not a fixed wait, bounds the time after EOF: the
        process gets its whole allowance and is reported as exited.
        """
        cmd = [sys.executable, "-c", "import os, time; os.close(1); time.sleep(0.5)"]
        start = time.monotonic()
        out = run_capped(cmd, limit=1024, timeout=10.0, keep_stderr=65536)
        elapsed = time.monotonic() - start
        assert out.timed_out is False
        assert out.returncode == 0
        assert 0.4 < elapsed < 5.0, f"run_capped took {elapsed:.1f}s"

    @posix_only("the external diff stub is a /bin/sh script")
    def test_compare_files_ignores_a_slow_external_diff(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``compare_files`` returns a real unified diff despite GIT_EXTERNAL_DIFF."""
        stub = tmp_path / "slow-diff"
        stub.write_text("#!/bin/sh\nsleep 40\n", encoding="utf-8")
        stub.chmod(stub.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        monkeypatch.setenv("GIT_EXTERNAL_DIFF", str(stub))
        a = tmp_path / "a.txt"
        b = tmp_path / "b.txt"
        a.write_text("one\n")
        b.write_text("two\n")
        start = time.monotonic()
        result = fs_actions.compare_files(str(a), str(b))
        elapsed = time.monotonic() - start
        assert elapsed < 10, f"compare_files took {elapsed:.1f}s: the external diff ran"
        assert result.get("ok") is True, result
        assert "-one" in result["text"] and "+two" in result["text"], result["text"]


class TestFileIndexWorkerSurvives:
    """G3/G8: one bad root or one failed save must not disable the picker."""

    @posix_only("a non-UTF-8 directory name needs a bytes path on a POSIX filesystem")
    def test_non_utf8_root_is_indexed_and_the_worker_lives_on(self, tmp_path: Path) -> None:
        """A surrogate-escaped root builds, persists, and later roots still build."""
        raw = os.fsencode(str(tmp_path)) + b"/bad-\xff-root"
        try:
            os.mkdir(raw)
        except OSError as exc:  # APFS (macOS) refuses names that are not valid UTF-8
            if exc.errno != errno.EILSEQ:
                raise
            pytest.skip("filesystem rejects non-UTF-8 file names")
        root = os.fsdecode(raw)
        Path(root, "x.py").write_text("x\n")
        other = tmp_path / "other"
        other.mkdir()
        (other / "y.py").write_text("y\n")
        reg = FileIndexRegistry(home=str(tmp_path / "nohome"), cache_dir=tmp_path / "cache")
        try:
            # Cache path must be computable for the undecodable name.
            cache_file = reg._cache_path(root)
            for _ in range(2):  # first scan, then a refresh that relists
                done = threading.Event()
                assert reg.ensure(root, on_ready=done.set)
                assert done.wait(timeout=30), "build of the non-UTF-8 root never finished"
            assert cache_file.exists(), "listings of the non-UTF-8 root were not persisted"
            assert reg._worker is not None and reg._worker.is_alive(), "worker died"
            done = threading.Event()
            assert reg.ensure(str(other), on_ready=done.set)
            assert done.wait(timeout=30), "the worker no longer serves builds"
            picker = reg.picker_for(str(other))
            assert picker is not None
        finally:
            reg.stop()

    def test_save_listings_removes_its_temp_file_when_replace_fails(
        self, tmp_path: Path,
    ) -> None:
        """A failing ``os.replace`` (target is a directory) leaves no ``.tmp`` behind."""
        target = tmp_path / "cache" / "abc.json"
        target.mkdir(parents=True)  # os.replace(file -> existing dir) raises OSError
        _save_listings(target, "/some/root", {"": (0, ["a.py"], [])})
        leftovers = [p.name for p in target.parent.iterdir() if p.name != target.name]
        assert leftovers == [], f"temp files leaked: {leftovers}"
