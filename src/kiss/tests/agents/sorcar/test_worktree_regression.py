# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression tests for the worktree life cycle of ``ChatSorcarAgent``.

They hold the behaviour of ``run``, ``merge`` and ``discard`` at the
boundary with the parent agent's ``run``: a ``KISSError`` from the parent
is re-raised with the worktree still pending, and a chat whose merge
conflicted and was discarded takes a new task.

Every test uses a real git repository and an isolated history database.
The parent ``run`` (the model loop) is the one stand-in: the conftest's
``task_creates_worktree`` fixture replaces it with a task that enters the
work dir and calls the ``create_worktree`` tool.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import _git
from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.core.kiss_error import KISSError
from kiss.tests.agents.sorcar.conftest import make_repo, task_creating_worktree


def _task_failing_after_worktree(agent: Any, **kwargs: Any) -> str:
    """Run in place of the parent ``run``: create the worktree, then fail on the budget."""
    task_creating_worktree(agent, **kwargs)
    raise KISSError("budget exceeded")


@pytest.fixture
def repo(tmp_path: Path, kiss_home: Path, task_creates_worktree: None) -> Path:
    """Return a fresh repository whose tasks run ``task_creating_worktree``.

    The history database is the isolated one of ``kiss_home``.
    """
    return make_repo(tmp_path / "repo")


class TestWorktreeRegression:
    """``ChatSorcarAgent`` keeps its worktree contract across failures and conflicts."""

    def test_run_kiss_error_reraises(self, repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A ``KISSError`` from the parent ``run`` is re-raised unwrapped, the worktree pending."""
        monkeypatch.setattr(RelentlessAgent, "run", _task_failing_after_worktree)
        agent = ChatSorcarAgent("test")
        with pytest.raises(KISSError, match="budget exceeded"):
            agent.run(prompt_template="t", work_dir=str(repo))
        assert agent._wt_pending
        agent.discard()


    @pytest.mark.slow
    def test_full_lifecycle_conflict_then_new_task(self, repo: Path) -> None:
        """After a merge conflict and a discard, the same chat runs and merges a new task."""
        agent = ChatSorcarAgent("test")

        agent.run(prompt_template="t1", work_dir=str(repo))
        wt_dir = agent._wt_dir
        assert wt_dir is not None

        (wt_dir / "README.md").write_text("wt\n")
        (repo / "README.md").write_text("main\n")
        _git("add", "-A", cwd=repo)
        _git("commit", "-m", "conflict", cwd=repo)

        msg = agent.merge()
        assert "Merge conflict" in msg

        agent.discard()
        assert not agent._wt_pending

        result = agent.run(prompt_template="t2", work_dir=str(repo))
        assert "test done" in result
        assert agent._wt_pending
        agent.merge()

