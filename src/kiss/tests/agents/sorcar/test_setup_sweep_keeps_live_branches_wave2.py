# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A task's worktree setup must not sweep the branch of a merge in flight in its process.

``_merge_one`` removes the task's worktree directory
(``_finalize_worktree``) before it merges the branch (``_do_merge``).
For that moment no git worktree lists the branch, and a task that
changed nothing leaves a branch with no commit of its own, which
``sweep_orphaned_state`` deletes unless the branch is excluded.  A merge
in another process is protected by its owner stamp, a merge in this
process only by the live-branch set.  Worktree setup passed that set to
the orphan reclaim but not to the sweep, so a sibling tab starting a
task deleted the branch under the merge.
"""

from __future__ import annotations

import gc
import subprocess
from pathlib import Path

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktreeOps, _WorktreeCleanupOutcome
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.server import agent_state
from kiss.server.json_printer import JsonPrinter


def _make_repo(path: Path) -> Path:
    """Create a git repository at *path* with one commit on ``main``."""
    path.mkdir()
    for args in (
        ["init", "-b", "main"],
        ["config", "user.email", "test@test.com"],
        ["config", "user.name", "Test"],
    ):
        subprocess.run(["git", "-C", str(path), *args], capture_output=True, check=True)
    (path / "README.md").write_text("# Test\n")
    subprocess.run(["git", "-C", str(path), "add", "."], capture_output=True, check=True)
    subprocess.run(
        ["git", "-C", str(path), "commit", "-m", "initial"], capture_output=True, check=True
    )
    return path


def test_sibling_setup_keeps_the_branch_of_a_merge_in_flight(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path / "repo")
    merging = ChatSorcarAgent("merging")
    assert merging._try_setup_worktree(repo, str(repo)) is not None
    wt = merging.worktrees[0]
    state = agent_state.AgentState(
        "sweep-live-merge", agent=merging, server_owned=True, is_task_active=True,
    )
    agent_state.register(state)
    starting = ChatSorcarAgent("starting")
    starting.printer = JsonPrinter()
    try:
        # The merging agent's first step: commit (nothing) and remove the
        # worktree directory; its branch now has no worktree and no commit.
        assert merging._finalize_worktree(wt) is _WorktreeCleanupOutcome.COMMITTED_AND_REMOVED
        assert not wt.wt_dir.exists()

        assert starting._try_setup_worktree(repo, str(repo)) is not None

        assert GitWorktreeOps.branch_exists(repo, wt.branch)
        assert merging.merge().startswith(f"Successfully merged branch '{wt.branch}'.")
    finally:
        agent_state.unregister("sweep-live-merge", state)
        for agent in (starting, merging):
            if agent.worktrees:
                agent.discard()


def test_setup_of_a_second_agent_without_a_server_keeps_the_first_agents_worktree(
    tmp_path: Path,
) -> None:
    """Two agents of one process with no server between them spare each other's worktrees.

    A script (or a headless run) has no agent-state registry, and the
    owner stamp names this process for both agents: the second agent's
    setup took the first one's worktree for an orphan, published its
    unfinished file on ``main`` and deleted the worktree under it.  The
    worktree of an agent that is gone is still an orphan.
    """
    repo = _make_repo(tmp_path / "repo")
    first = SorcarAgent("first")
    assert first._try_setup_worktree(repo, str(repo)) is not None
    wt = first.worktrees[0]
    (wt.wt_dir / "rough.txt").write_text("unfinished\n")
    later = [SorcarAgent("second"), SorcarAgent("third")]
    try:
        assert later[0]._try_setup_worktree(repo, str(repo)) is not None

        assert (wt.wt_dir / "rough.txt").read_text() == "unfinished\n"
        assert GitWorktreeOps.branch_exists(repo, wt.branch)
        assert not (repo / "rough.txt").exists()

        del first
        gc.collect()
        assert later[1]._try_setup_worktree(repo, str(repo)) is not None
        assert not wt.wt_dir.exists()
        assert (repo / "rough.txt").read_text() == "unfinished\n"
    finally:
        for agent in later:
            if agent.worktrees:
                agent.discard()
