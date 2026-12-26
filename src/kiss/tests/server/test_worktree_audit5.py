# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""BUG-24 + BUG-51: the changed-file listing of a worktree whose base diff cannot be made.

BUG-24: ``_get_worktree_changed_files`` returned ``[]`` when ``git diff``
against the base failed, and the caller auto-discarded the worktree.
BUG-51 replaced that with a fallback listing (``git status`` plus the
commits unique to the worktree), so the agent's work is still listed.

Two real repository states: an invalid baseline commit, which the base
lookup replaces with the merge base before any diff runs, and a renamed
original branch, where neither the baseline nor a merge base resolves
and the diff itself fails.  A third, an edited skip-worktree file, cannot
be listed at all: the worktree's changes are unknown, never clean.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktree, GitWorktreeOps
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.agents.sorcar.conftest import git
from kiss.tests.conftest import seed_worktree
from kiss.tests.server.conftest import init_repo, redirect_persistence, restore_persistence
from kiss.tests.server.worktree_helpers import worktree_changed_files

_INVALID_BASELINE = "0" * 40


@pytest.fixture
def task_worktree(
    tmp_path: Path, clean_registry: None,
) -> Iterator[tuple[AgentServer, GitWorktree]]:
    """A real task worktree with one committed file, pending on tab ``t24`` of a server."""
    repo = tmp_path / "repo"
    init_repo(repo)
    saved = redirect_persistence(tmp_path)
    try:
        agent = ChatSorcarAgent("test")
        agent._chat_id = "test24"
        assert agent._try_setup_worktree(repo, str(repo)) is not None
        wt = agent._wt
        assert wt is not None
        (wt.wt_dir / "important.txt").write_text("agent work\n")
        GitWorktreeOps.commit_all(wt.wt_dir, "important agent changes")
        seed_worktree(agent, dataclasses.replace(wt, baseline_commit=_INVALID_BASELINE))
        server = AgentServer()
        server.work_dir = str(repo)
        agent_state.register(
            agent_state.AgentState("task-t24", agent=agent, tab_id="t24", server_owned=True),
        )
        yield server, wt
    finally:
        restore_persistence(saved)


def test_invalid_baseline_falls_back_on_the_merge_base(
    task_worktree: tuple[AgentServer, GitWorktree],
) -> None:
    """An invalid baseline SHA is replaced by the merge base: the committed file is listed."""
    server, wt = task_worktree
    assert git(wt.wt_dir, "merge-base", "HEAD", "refs/heads/main").strip()

    assert worktree_changed_files(server, "t24") == ["important.txt"]


def test_failed_diff_lists_committed_and_unstaged_work(
    task_worktree: tuple[AgentServer, GitWorktree],
) -> None:
    """Renamed original branch: no base resolves, the diff fails, and status + log list the work."""
    server, wt = task_worktree
    (wt.wt_dir / "seed.txt").write_text("unstaged edit\n")
    git(wt.repo_root, "branch", "-m", "main", "renamed-main")
    assert server._resolve_base_ref(str(wt.wt_dir), _INVALID_BASELINE, "main") is None

    assert worktree_changed_files(server, "t24") == ["important.txt", "seed.txt"]


def test_unlistable_worktree_is_unknown_and_kept(
    task_worktree: tuple[AgentServer, GitWorktree],
) -> None:
    """An edited skip-worktree file makes the listing unknown: kept and presented, not clean."""
    server, wt = task_worktree
    git(wt.wt_dir, "update-index", "--skip-worktree", "seed.txt")
    (wt.wt_dir / "seed.txt").write_text("hidden edit\n")

    with pytest.raises(AssertionError, match=re.escape(f"{wt.branch} in {wt.wt_dir}")):
        worktree_changed_files(server, "t24")
    assert server._present_pending_worktree("t24", announce_discard=True) is True
    assert wt.wt_dir.is_dir()
    assert git(wt.repo_root, "branch", "--list", wt.branch).strip()
