# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Worktree fixtures, and the changed-file listing that decides whether ``worktree_done`` goes."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktree, GitWorktreeOps
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.agents.sorcar.conftest import git
from kiss.tests.conftest import seed_worktree
from kiss.tests.server.conftest import init_repo, run_git_checked


def seed_pending_worktree(
    repo: Path, branch: str, agent: ChatSorcarAgent, *, commit: bool = False,
) -> GitWorktree:
    """Create a worktree of *repo* on a new *branch* off ``main``; make it *agent*'s pending one.

    The worktree lives in ``<repo>/.kiss-worktrees/<branch with / as _>``
    and its original branch ``main`` is recorded in the repository.
    With *commit*, an ``agent.txt`` is committed on *branch* first, the
    way a finished task leaves its work.

    Returns:
        The worktree, now ``agent._wt``.
    """
    wt_dir = repo / ".kiss-worktrees" / branch.replace("/", "_")
    assert GitWorktreeOps.create(repo, branch, wt_dir)
    GitWorktreeOps.save_original_branch(repo, branch, "main")
    if commit:
        (wt_dir / "agent.txt").write_text("agent work\n")
        git(wt_dir, "add", "-A")
        git(wt_dir, "commit", "-q", "-m", "agent")
    wt = GitWorktree(repo_root=repo, branch=branch, original_branch="main", wt_dir=wt_dir)
    seed_worktree(agent, wt)
    return wt


def setup_tab_worktree(
    case: unittest.TestCase, tab_id: str, name: str, content: str,
) -> tuple[AgentServer, str]:
    """Give *tab_id* an agent with a worktree of a fresh repository holding *name*.

    The repository (:func:`init_repo`, plus *name* committed with
    *content*) lives in a new temporary directory; the agent's state is
    registered for *tab_id* and its worktree created.  Each resource is
    released by a cleanup of *case* registered as soon as it is
    acquired, so a failing step still releases the earlier ones.

    Returns:
        The server (work dir: the repository) and the worktree directory.
    """
    tmpdir = tempfile.mkdtemp(prefix="kiss-wt-")
    case.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
    repo = Path(tmpdir, "repo")
    init_repo(repo)
    Path(repo, name).write_text(content)
    run_git_checked(repo, "add", "-A")
    run_git_checked(repo, "commit", "-q", "-m", "initial")
    server = AgentServer()
    server.work_dir = str(repo)
    agent = ChatSorcarAgent(f"{tab_id}-agent")
    state = agent_state.AgentState(
        f"task-{tab_id}", agent=agent, tab_id=tab_id, server_owned=True,
    )
    agent_state.register(state)
    case.addCleanup(agent_state.unregister, state.task_id, state)
    case.assertIsNotNone(agent._try_setup_worktree(repo, str(repo)))
    case.addCleanup(agent.discard)
    assert agent._wt is not None
    return server, str(agent._wt.wt_dir)


def worktree_changed_files(server: Any, tab_id: str) -> list[str]:
    """The files changed in the pending worktrees of *tab_id* against their original branches.

    The list that decides whether ``worktree_done`` is sent, asked
    directly: files of the worktree the task's work dir is in are
    relative to it, files of any other repository's worktree are
    prefixed with that repository's root.  ``[]`` for a tab without an
    agent or with only verified clean worktrees.

    Raises:
        AssertionError: When git cannot list a worktree's changes (the
            server keeps such a worktree as unknown, never as clean).
    """
    state = agent_state.find_by_tab(tab_id)
    if state is None or state.agent is None:
        return []
    files: list[str] = []
    for wt, names in server._list_pending(state.agent):
        if names is None:
            raise AssertionError(
                f"git could not list the changes of {wt.branch} in {wt.wt_dir}"
            )
        prefix = "" if wt is state.agent._wt else f"{wt.repo_root}/"
        files.extend(prefix + name for name in names)
    return sorted(set(files))
