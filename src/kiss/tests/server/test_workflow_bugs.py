# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for worktree workflow bugs on the server side.

Confirms two bugs, each demonstrated by a test that fails before the fix
and passes after:

BUG 3 — ``_commit_worktree`` crashes when the LLM is unavailable
    ``_generate_commit_message`` calls the LLM with no fallback.  If
    no provider is configured or the API is unreachable, the exception
    propagates uncaught, preventing worktree finalization and blocking
    all subsequent tasks on that agent.

BUG 4 — ``_close_tab`` orphans pending worktrees
    Closing a tab with a pending worktree drops the in-memory
    reference without parking the worktree.  The worktree directory
    and branch persist in git with nobody owning them, and the orphan
    reclaim sweep then treats the user's unreviewed work as its own.
    The fix retires the worktree on close: the work is committed onto
    its ``kiss/wt-*`` branch, the directory is removed, the branch is
    marked preserved, and nothing is merged into the user's branch.

No mocks, patches, fakes, or test doubles; the commit-message
generator runs with no provider configured (:class:`OfflineFastModel`)
so it takes its real fallback path.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktreeOps
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.agents.sorcar.conftest import git, make_repo
from kiss.tests.server.conftest import (
    make_capturing_server,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.parallel_agent_harness import OfflineFastModel
from kiss.tests.server.worktree_helpers import seed_pending_worktree


@pytest.fixture
def repo(tmp_path: Path, clean_registry: None) -> Iterator[Path]:
    """A committed repository, run with a private database and no LLM provider.

    The repository is built before any global is changed, so a failed
    git setup leaves nothing to restore.
    """
    repo = make_repo(tmp_path / "repo")
    saved = redirect_persistence(tmp_path)
    try:
        with OfflineFastModel():
            yield repo
    finally:
        restore_persistence(saved)


def _server(repo: Path) -> tuple[AgentServer, list[dict[str, Any]]]:
    """Real server on *repo* whose printer broadcasts are captured into a list."""
    server, events = make_capturing_server()
    server.work_dir = str(repo)
    return server, events


def _register_tab_state(
    tab_id: str, agent: ChatSorcarAgent,
) -> agent_state.AgentState:
    """Register a server-owned idle state for *tab_id* with *agent*."""
    state = agent_state.AgentState(
        uuid.uuid4().hex,
        agent=agent,
        tab_id=tab_id,
        server_owned=True,
    )
    agent_state.register(state)
    return state


def _main_head(repo: Path) -> str:
    return git(repo, "rev-parse", "main").strip()


def test_commit_fallback_without_llm(repo: Path) -> None:
    """BUG 3: _commit_worktree commits with a fallback message with no LLM."""
    agent = ChatSorcarAgent("test")
    wt = seed_pending_worktree(repo, "kiss/wt-test-llm-fail", agent, commit=True)
    (wt.wt_dir / "extra.txt").write_text("extra work\n")

    assert agent._commit_worktree(wt) is True, (
        "BUG 3: _commit_worktree should commit with a fallback "
        "message when no LLM is available, but returned False"
    )
    assert not GitWorktreeOps.has_uncommitted_changes(wt.wt_dir), (
        "BUG 3: worktree still has uncommitted changes after "
        "_commit_worktree without an LLM"
    )
    assert "extra.txt" in git(wt.wt_dir, "ls-files").split()
    assert git(wt.wt_dir, "log", "-1", "--format=%s").strip(), (
        "the fallback commit has no subject"
    )


class TestBug4CloseTabOrphansWorktree:
    """Closing a tab with a pending worktree must park it on its branch."""

    @pytest.fixture(autouse=True)
    def _repo(self, repo: Path) -> None:
        self.repo = repo

    def test_close_tab_parks_pending_worktree(self) -> None:
        """Closing a tab commits the work to its branch, never to main."""
        server, events = _server(self.repo)
        tab_id = "tab-close-test"
        agent = ChatSorcarAgent("Sorcar")
        state = _register_tab_state(tab_id, agent)

        branch = "kiss/wt-close-test"
        wt = seed_pending_worktree(self.repo, branch, agent, commit=True)
        (wt.wt_dir / "late.txt").write_text("uncommitted work\n")
        head_before = _main_head(self.repo)

        assert agent._wt_pending

        server._close_tab(tab_id)

        assert not wt.wt_dir.exists(), (
            "BUG 4: _close_tab left orphaned worktree directory"
        )
        registered = [
            b for _d, b in GitWorktreeOps.registered_worktrees(self.repo)
        ]
        assert branch not in registered, (
            "BUG 4: _close_tab left the branch registered as a worktree "
            "with no owner"
        )
        assert GitWorktreeOps.branch_exists(self.repo, branch), (
            "BUG 4: _close_tab deleted the branch holding unreviewed work"
        )
        files = git(self.repo, "show", "--name-only", "--pretty=format:", branch).split()
        assert "late.txt" in files, (
            "BUG 4: the uncommitted work was not committed to the branch"
        )
        assert GitWorktreeOps.load_preserve_marker(self.repo, branch), (
            "BUG 4: the parked branch has no preserve marker; a reclaim "
            "sweep could publish or delete it"
        )
        assert _main_head(self.repo) == head_before, (
            "_close_tab merged the pending worktree into main"
        )
        assert not (self.repo / "agent.txt").exists()
        assert not (self.repo / "late.txt").exists()
        assert agent_state.find_by_tab(tab_id) is None
        assert agent_state.get(state.task_id) is None
        warnings = [
            e.get("message", "") for e in events if e.get("type") == "warning"
        ]
        assert any(branch in w and "not merged" in w for w in warnings), (
            f"the user was not told where the work went: {warnings}"
        )

    def test_close_tab_no_changes_leaves_main_untouched(self) -> None:
        """Closing a tab with a no-change worktree invents no work."""
        server, _events = _server(self.repo)
        tab_id = "tab-close-empty"
        agent = ChatSorcarAgent("Sorcar")
        state = _register_tab_state(tab_id, agent)

        branch = "kiss/wt-close-empty"
        wt_dir = seed_pending_worktree(self.repo, branch, agent).wt_dir
        assert agent._wt_pending
        head_before = _main_head(self.repo)

        server._close_tab(tab_id)

        assert not wt_dir.exists(), (
            "BUG 4: empty worktree directory left on disk after tab close"
        )
        registered = [
            b for _d, b in GitWorktreeOps.registered_worktrees(self.repo)
        ]
        assert branch not in registered
        assert _main_head(self.repo) == head_before
        if GitWorktreeOps.branch_exists(self.repo, branch):
            ahead = git(self.repo, "rev-list", f"main..{branch}").split()
            assert ahead == [], (
                f"an empty worktree grew commits on close: {ahead}"
            )
        assert agent_state.get(state.task_id) is None

    def test_close_tab_active_task_no_cleanup(self) -> None:
        """Closing a tab with an active task must NOT clean up worktree."""
        server, _events = _server(self.repo)
        tab_id = "tab-active"
        agent = ChatSorcarAgent("Sorcar")
        state = _register_tab_state(tab_id, agent)
        state.is_task_active = True

        branch = "kiss/wt-active-test"
        seed_pending_worktree(self.repo, branch, agent, commit=True)

        server._close_tab(tab_id)

        assert agent_state.get(state.task_id) is state
        assert GitWorktreeOps.branch_exists(self.repo, branch)
