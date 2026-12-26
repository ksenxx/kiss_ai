# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Worktree cleanup commits and removes at once.

Everything here is real: a real git repository and a real ``git
worktree``, a real (local, free) OpenAI-compatible endpoint, and the
real cleanup path.  Nothing is mocked or patched.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import _WorktreeCleanupOutcome
from kiss.server import agent_state
from kiss.tests.server.conftest import run_git
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    CapturePrinter,
    IsolatedKissHome,
    OfflineFastModel,
    StandInModelServer,
    finish_response,
)


@pytest.fixture
def env() -> Iterator[IsolatedKissHome]:
    """An isolated KISS_HOME + history DB + scratch git repo.

    The auto-commit message generator is kept offline for the whole
    test so the cleanup path costs nothing and its timing is that of
    plain git rather than of a network round trip.
    """
    isolated = IsolatedKissHome("kiss-late-subagent-")
    try:
        with OfflineFastModel():
            yield isolated
    finally:
        isolated.cleanup()


def _branch_file(repo: Path, branch: str, name: str) -> str:
    """Return *name*'s content on *branch*, or ``""`` when absent."""
    done = run_git(repo, "show", f"{branch}:{name}")
    return done.stdout if done.returncode == 0 else ""


@pytest.fixture
def standin() -> Iterator[StandInModelServer]:
    """A local model endpoint, stopped whatever the test does after it starts."""
    server = StandInModelServer(lambda request: finish_response("quick"))
    try:
        yield server
    finally:
        server.stop()


def test_cleanup_commits_and_removes_the_worktree(
    env: IsolatedKissHome, standin: StandInModelServer,
) -> None:
    """The cleanup commits the worktree's changes and removes it without waiting.

    A sub-task of the parent is registered as still running for the
    whole cleanup: a cleanup that waited for the parent's live
    sub-agents would never return while it is.
    """
    parent = ChatSorcarAgent("clean-cleanup")
    parent.printer = CapturePrinter()
    parent.model_name = STANDIN_MODEL
    parent.model_config = standin.model_config

    wt_work_dir = parent._try_setup_worktree(env.repo, str(env.repo))
    assert wt_work_dir is not None
    wt = parent._wt
    assert wt is not None
    parent.work_dir = str(wt_work_dir)
    (wt_work_dir / "only-output.txt").write_text("work\n", encoding="utf-8")

    parent_state = agent_state.AgentState("late-parent", agent=parent, is_task_active=True)
    child_state = agent_state.AgentState(
        "late-child", agent=ChatSorcarAgent("late-child"),
        parent_task_id="late-parent", is_task_active=True,
    )
    agent_state.register(parent_state)
    agent_state.register(child_state)
    try:
        outcome, leftover = parent._commit_and_clean_worktree(wt)
        child_still_running = child_state.is_task_active
    finally:
        agent_state.unregister("late-child", child_state)
        agent_state.unregister("late-parent", parent_state)

    assert child_still_running
    assert outcome is _WorktreeCleanupOutcome.COMMITTED_AND_REMOVED, leftover
    assert not wt.wt_dir.exists()
    assert _branch_file(env.repo, wt.branch, "only-output.txt") == "work\n"
