# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``git_worktree``'s per-repo locks survive the runner's Stop injection on a task thread.

``repo_lock(repo)`` serialises every multi-step git operation of one
repository, and ``_repo_locks_guard`` protects the registry that hands
those locks out.  Both are taken on task threads: ``SorcarAgent`` calls
:meth:`GitWorktreeOps.prune`, :meth:`GitWorktreeOps.remove`,
:meth:`GitWorktreeOps.ensure_excluded`, :meth:`GitWorktreeOps.create`,
:meth:`GitWorktreeOps.sweep_orphaned_state` and
:meth:`GitWorktreeOps.reclaim_orphaned_worktrees` while setting up,
merging or discarding a task's worktree.  The Stop watchdog delivers
``KeyboardInterrupt`` to that thread with ``PyThreadState_SetAsyncExc``;
a thread blocked in a contended ``acquire`` receives it at the check
point right after ``__enter__`` returns, outside the ``with`` block
(CPython gh-74174), so a plain ``with repo_lock(repo):`` there leaks
the lock for the daemon's life: every later worktree setup, merge and
discard of that repository hangs on it, and a leaked
``_repo_locks_guard`` hangs ``repo_lock()`` for EVERY repository.
Each site therefore goes through
:func:`~kiss.core.locked.locked_call`.

Each hammer runs in a child process (a leaked lock would wedge the
pytest process): a contender thread holds the lock half the time so
the worker's ``acquire`` really blocks, and the worker loops one real
path on a real git repository while hundreds of interrupts are
injected into it.  The test fails on the pre-fix ``with`` sites and
passes on the fixed ones.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path

import pytest

from kiss.agents.sorcar import git_worktree
from kiss.agents.sorcar.git_worktree import GitWorktreeOps, repo_lock
from kiss.tests.agents.sorcar.conftest import make_repo
from kiss.tests.lock_injection import hammer, inject_stop, run_in_child

# Each path takes the repository as its only argument.  ``prune`` is the shortest
# ``with repo_lock(repo)`` body, ``ensure_excluded`` takes ``repo_lock`` around the
# ``info/exclude`` flock, ``sweep`` takes ``repo_lock`` then the reclaim flock, and
# ``lookup`` is ``repo_lock(repo)`` itself, whose registry guard is the contended lock.
_DRIVERS: dict[str, Callable[[Path], object]] = {
    "prune": GitWorktreeOps.prune, "ensure_excluded": GitWorktreeOps.ensure_excluded,
    "sweep": GitWorktreeOps.sweep_orphaned_state, "lookup": repo_lock,
}


def run_hammer(name: str, repo_dir: str) -> None:
    """Child-process body: hammer the path *name* on a new repository at *repo_dir*.

    The repository lives in the parent test's temporary directory, which
    the parent removes whatever becomes of this child.
    """
    repo = make_repo(Path(repo_dir))
    driver = functools.partial(_DRIVERS[name], repo)
    lock = repo_lock(repo)
    locks: dict[str, object] = {
        "repo_lock": lock, "_repo_locks_guard": git_worktree._repo_locks_guard,
    }
    contended = git_worktree._repo_locks_guard if name == "lookup" else lock
    # The path runs once before the hammer: a process's first git imports the private
    # module that answers for it (``kiss.core.singularity.module``), and an import that
    # every interrupt cuts never ends.  The interrupts then land in CPython's import
    # system, call after call, and one raised as its ``_imp.acquire_lock()`` returns
    # leaves the import lock held for good: the ``prune`` below blocks on it.
    driver()
    # The locks are checked once the contender is gone: it holds them most of the time.
    # The interrupts are the runner's Stop itself: these paths start git, and a bare
    # interrupt raised while git starts loses the child (on Windows, suspended for good).
    hammer(driver, locks, contend=contended, deliver=inject_stop)
    # The repository still works afterwards: the next task's worktree setup gets the lock.
    GitWorktreeOps.prune(repo)
    assert repo_lock(repo) is lock


@pytest.mark.parametrize("name", sorted(_DRIVERS))
def test_git_worktree_lock_survives_injection(name: str, tmp_path: Path) -> None:
    """No ``repo_lock`` site a task thread reaches in ``git_worktree`` leaks under injection."""
    # At the deadline the child's whole process group goes, its git children included.
    run_in_child(__name__, f"run_hammer({name!r}, {str(tmp_path / 'repo')!r})", 180)


if __name__ == "__main__":
    pytest.main([__file__])
