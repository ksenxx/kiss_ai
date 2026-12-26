# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regressions for area-E redundancy/race fixes in
``sorcar/git_worktree.py``.

Covers audit finding:

* **E-RC2** — ``repo_lock`` is a ``threading.RLock`` (in-process
  only), so two PROCESSES reclaiming the same dead owner's worktree
  could interleave stage → cherry-pick → commit → cleanup and lose
  the orphan's work.  The whole reclaim (and
  ``sweep_orphaned_state``) now runs under an ``flock`` on
  ``<git_common_dir>/kiss-reclaim.lock``.

Every test uses a REAL git repository and REAL child processes.  No
mocks, patches or doubles, and no LLM calls.
"""

from __future__ import annotations

import multiprocessing
import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from types import FrameType
from typing import Any

from kiss.agents.sorcar.git_worktree import GitWorktreeOps
from kiss.core.file_lock import lock_exclusive, unlock
from kiss.tests.agents.sorcar.conftest import git, make_repo, wait_for_frame

_RACE_DELAY_ENV = "KISS_RACE_DELAY"
_RECLAIM_MARKER = "Auto-merged by orphan-worktree reclaim"


def _plant_orphan_worktree(repo: Path, branch: str) -> Path:
    """Register a ``kiss/wt-*`` worktree with staged dirty work.

    Simulates a Sorcar process killed mid-task: the worktree is
    registered, ``kiss-original`` config is saved, and one staged
    file awaits reclaim.  The owner pid ``create`` stamps (this live
    test process) is removed so the worktree looks like one left
    behind by a dead process and any process may reclaim it.
    """
    wt_dir = repo / ".kiss-worktrees" / branch.replace("/", "_")
    assert GitWorktreeOps.create(repo, branch, wt_dir)
    git(repo, "config", "--unset", f"branch.{branch}.kiss-owner-pid")
    assert GitWorktreeOps.save_original_branch(repo, branch, "main")
    (wt_dir / "orphan_output.txt").write_text("the orphan's work\n")
    GitWorktreeOps.stage_all(wt_dir)
    return wt_dir


def _lock_worker(repo_str: str, op: str, barrier: Any, out_queue: Any) -> None:
    """Child process: run ``GitWorktreeOps.<op>`` (after *barrier*, if any), report the count.

    ``KISS_RACE_DELAY`` widens the window between the reclaim guards
    and the commit/merge/cleanup mutations, so on unserialised code
    both children reliably enter the mutation phase together.
    """
    os.environ[_RACE_DELAY_ENV] = "0.1"
    try:
        if barrier is not None:
            barrier.wait(timeout=60)
        out_queue.put(getattr(GitWorktreeOps, op)(Path(repo_str)))
    except BaseException as exc:  # pragma: no cover — child crash
        out_queue.put(f"error: {exc!r}")


def _is_failed_reclaim_lock_probe(frame: FrameType) -> bool:
    """Whether *frame* is ``lock_exclusive`` waiting after a failed probe of the reclaim flock.

    ``lock_exclusive`` binds ``wait`` only once a probe found the lock
    held, and its caller chain names the reclaim lock's own take.
    """
    caller = frame.f_back
    return (
        frame.f_code is lock_exclusive.__code__
        and "wait" in frame.f_locals
        and caller is not None
        and caller.f_code.co_name == "_lock_across_processes"
        and caller.f_back is not None
        and caller.f_back.f_code.co_name == "_reclaim_process_lock"
    )


def _run_op(repo_str: str, op: str, results: list[Any]) -> None:
    """Append the result of ``GitWorktreeOps.<op>(repo)`` to *results*."""
    results.append(getattr(GitWorktreeOps, op)(Path(repo_str)))


def _contended_worker(repo_str: str, op: str, out_queue: Any) -> None:
    """Child process: run ``GitWorktreeOps.<op>`` in a thread, reporting its blocked wait.

    Puts ``"waiting"`` once the thread has failed a real probe of the
    reclaim flock (``"never waited"`` when it ended without one), then
    the op's result.
    """
    results: list[Any] = []
    worker = threading.Thread(target=_run_op, args=(repo_str, op, results), daemon=True)
    try:
        worker.start()
        waited = wait_for_frame(worker, _is_failed_reclaim_lock_probe, timeout=60)
        out_queue.put("waiting" if waited else "never waited")
        worker.join(timeout=120)
        out_queue.put(results[0] if results else "error: the op did not finish")
    except BaseException as exc:  # pragma: no cover — child crash
        out_queue.put(f"error: {exc!r}")


def _reap(proc: Any) -> None:
    """Reap child *proc* within a bound, killing it when a failed test left it running."""
    proc.join(timeout=10)
    if proc.is_alive():
        proc.kill()
        proc.join(timeout=10)


def _reclaim_commit_count(repo: Path) -> int:
    return git(repo, "log", "--format=%B", "main").count(_RECLAIM_MARKER)


class TestCrossProcessReclaim(unittest.TestCase):
    """E-RC2 — concurrent reclaimers cannot destroy the orphan's work."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss_rr_e_reclaim_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.repo = make_repo(self.tmp / "repo")
        self.lock_path = self.repo / ".git" / "kiss-reclaim.lock"

    def _queue(self) -> Any:
        out_queue = multiprocessing.get_context().Queue()
        self.addCleanup(out_queue.close)
        return out_queue

    def _start_worker(self, target: Any, *args: Any) -> Any:
        proc = multiprocessing.get_context().Process(target=target, args=args)
        proc.start()
        self.addCleanup(_reap, proc)
        return proc

    def _assert_waits_for_peer_lock(self, op: str) -> None:
        """Run *op* in a child while this process holds the flock: it must wait, then run.

        The child reports only once a real probe of the flock failed;
        pre-fix code (no cross-process lock) never probes and the
        child reports ``never waited``.
        """
        handle = open(self.lock_path, "a+", encoding="utf-8")
        self.addCleanup(handle.close)
        lock_exclusive(handle)
        out_queue = self._queue()
        try:
            proc = self._start_worker(_contended_worker, str(self.repo), op, out_queue)
            self.assertEqual(out_queue.get(timeout=120), "waiting")
        finally:
            unlock(handle)
        self.assertEqual(out_queue.get(timeout=120), 1)
        proc.join(timeout=60)
        self.assertEqual(proc.exitcode, 0)

    def test_two_processes_reclaim_exactly_once(self) -> None:
        # Several rounds: the pre-fix interleaving is timing-dependent
        # (git's transient index.lock absorbs some overlaps), so one
        # round reproduced the loss only ~40% of the time; four rounds
        # catch a regression with ~87% probability while the fixed
        # code must pass every round deterministically.
        for round_no in range(4):
            repo = self.repo if round_no == 0 else make_repo(self.tmp / f"repo_{round_no}")
            branch = "kiss/wt-200-race"
            wt_dir = _plant_orphan_worktree(repo, branch)

            barrier = multiprocessing.get_context().Barrier(2)
            out_queue = self._queue()
            procs = [
                self._start_worker(
                    _lock_worker, str(repo), "reclaim_orphaned_worktrees", barrier, out_queue
                )
                for _ in range(2)
            ]
            results = [out_queue.get(timeout=120) for _ in procs]
            for proc in procs:
                proc.join(timeout=60)
                self.assertEqual(proc.exitcode, 0)

            for value in results:
                self.assertIsInstance(value, int, f"worker failed: {value}")
            # Exactly one process reclaimed the worktree; the other
            # found nothing left — never both.
            self.assertEqual(sum(results), 1, f"results: {results}")
            # The orphan's work survived, exactly once, on main.
            self.assertEqual(
                (repo / "orphan_output.txt").read_text(),
                "the orphan's work\n",
            )
            self.assertEqual(_reclaim_commit_count(repo), 1)
            self.assertFalse(wt_dir.exists())
            self.assertFalse(GitWorktreeOps.branch_exists(repo, branch))
            # The main tree is left clean for the user.
            self.assertFalse(GitWorktreeOps.has_uncommitted_changes(repo))

    def test_reclaim_waits_for_peer_holding_the_lock(self) -> None:
        # Deterministic serialisation proof: while a peer process
        # holds <git_common_dir>/kiss-reclaim.lock, a reclaim must
        # wait for it.
        wt_dir = _plant_orphan_worktree(self.repo, "kiss/wt-203-block")
        self._assert_waits_for_peer_lock("reclaim_orphaned_worktrees")
        self.assertFalse(wt_dir.exists())

    def test_reclaim_lock_file_lives_in_git_common_dir(self) -> None:
        _plant_orphan_worktree(self.repo, "kiss/wt-201-lockfile")
        self.lock_path.unlink()  # made by the planting's create, not by the reclaim
        self.assertEqual(
            GitWorktreeOps.reclaim_orphaned_worktrees(self.repo), 1,
        )
        self.assertTrue(self.lock_path.exists())

    def test_sweep_orphaned_state_serialised_by_same_lock(self) -> None:
        # A leftover expendable branch whose worktree is gone is
        # plumbing debris; the sweep waits for a peer holding the
        # cross-process lock, then still removes it.
        branch = "kiss/wt-202-debris"
        wt_dir = _plant_orphan_worktree(self.repo, branch)
        git(self.repo, "worktree", "remove", "--force", str(wt_dir))
        self._assert_waits_for_peer_lock("sweep_orphaned_state")
        self.assertFalse(GitWorktreeOps.branch_exists(self.repo, branch))


if __name__ == "__main__":
    unittest.main()
