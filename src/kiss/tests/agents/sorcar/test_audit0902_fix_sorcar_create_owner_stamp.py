# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Review fix #1: ``GitWorktreeOps.create`` must fail closed on owner stamping.

``create`` registers the worktree with ``git worktree add`` and stamps
this process's pid on the branch (``branch.<b>.kiss-owner-pid``) under
the cross-process reclaim lock.  The stamp is the ONLY thing that stops
a second Sorcar process's ``reclaim_orphaned_worktrees`` from treating
the brand-new worktree as a legacy orphan and deleting it under the
live owner.  Before the fix ``create`` ignored ``save_owner_pid``'s
result and returned ``True`` anyway, so a transient ``git config``
failure (``.git/config.lock`` held by another git process) handed the
caller an unprotected worktree.

Real git repositories, a real ``.git/config.lock``, and a real second
Python process running the reclaim; nothing is mocked.  The happy path
(stamp written, peer reclaims nothing) is
``test_audit0902_sorcar_infra_reclaim_live_owner.py``'s
``test_other_process_does_not_reclaim_fresh_worktree``.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

from kiss.agents.sorcar.git_worktree import _WORKTREE_SUBDIR, GitWorktreeOps
from kiss.tests.agents.sorcar.conftest import make_repo
from kiss.tests.conftest import source_pinned_env


def _peer_reclaim(repo: Path) -> str:
    """Run ``reclaim_orphaned_worktrees`` in a second process; return its count."""
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(f"""
            from pathlib import Path
            from kiss.agents.sorcar.git_worktree import GitWorktreeOps
            print(GitWorktreeOps.reclaim_orphaned_worktrees(Path({str(repo)!r})))
        """)],
        capture_output=True, text=True, check=True, cwd=str(repo), timeout=120,
        env=source_pinned_env(),
    )
    return proc.stdout.strip().splitlines()[-1]


def test_create_fails_closed_when_owner_stamp_cannot_be_written(tmp_path: Path) -> None:
    """A held ``.git/config.lock``: ``create`` fails, leaves nothing, a peer reclaims nothing."""
    repo = make_repo(tmp_path / "repo")
    branch = GitWorktreeOps.new_task_branch(repo)
    wt_dir = repo / _WORKTREE_SUBDIR / branch.replace("/", "_")
    config_lock = repo / ".git" / "config.lock"
    config_lock.write_text("")  # what a concurrent `git config` holds
    try:
        created = GitWorktreeOps.create(repo, branch, wt_dir)
    finally:
        config_lock.unlink()

    assert created is False, "create() reported success without an owner stamp"
    assert GitWorktreeOps.load_owner_pid(repo, branch) is None
    assert not wt_dir.exists(), "the unprotected worktree was left on disk"
    assert not GitWorktreeOps.branch_exists(repo, branch)
    assert all(b != branch for _, b in GitWorktreeOps.registered_worktrees(repo))
    # Before the fix this printed "1": the peer squash-merged (a no-op)
    # and deleted the worktree while its creator was still alive.
    assert _peer_reclaim(repo) == "0"
