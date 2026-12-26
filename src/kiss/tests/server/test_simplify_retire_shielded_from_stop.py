# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the pre-run retire of a carried-over worktree is shielded from the Stop watchdog.

A tab whose previous worktree task is still pending retires that
worktree (squash-merge into the main tree, or ``git worktree remove``)
at the start of its next run, on the task thread, before ``agent.run``.
That rewrite of the user's checkout ran without the
``is_merging``/``merge_thread`` claim the post-task merge holds, so a
Stop pressed while it ran (the tab shows a spinner and nothing else)
armed the watchdog, which one second later injected
``KeyboardInterrupt`` into the git sequence and left the checkout
half-merged.

The fix holds the merge claim around the retire — ``_state_owns_thread``
then refuses the injection — and honours a Stop that arrived meanwhile
cooperatively right after it.

The test drives the REAL ``_run_task`` worker, the REAL stop watchdog,
a REAL git repository and the REAL main-tree claim.  The agent's retire
step presses Stop and waits until the real watchdog has made its
ownership check (an injection would land there), recording whether it
ran to completion; its LLM loop records whether it was ever entered.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktree
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.conftest import seed_worktree
from kiss.tests.server.conftest import (
    CapturePrinter,
    clear_tab_states,
    init_repo,
    launch_run,
    run_git_checked,
    stop_from_worker,
)


class _StopDuringRetireAgent(ChatSorcarAgent):
    """Agent whose pending-worktree retire presses Stop and outlasts the watchdog's grace."""

    server: AgentServer
    tab_id: str
    retire_completed = False
    run_entered = False
    claimed_during_retire = False
    watchdog_done = False

    def _retire_previous_worktree(self) -> bool:
        """Press Stop, outwait the watchdog (an injection would land here), drop the worktree."""
        state = agent_state.find_by_tab(self.tab_id)
        self.claimed_during_retire = bool(
            state is not None
            and state.is_merging
            and state.merge_thread is threading.current_thread()
        )
        self.watchdog_done = stop_from_worker(self.server, self.tab_id)
        self._wts = {}
        self.retire_completed = True
        return True

    def run(self, *args: Any, **kwargs: Any) -> str:
        """Record that the loop was reached (it must not be after a Stop)."""
        self.run_entered = True
        return "unreachable"


def test_stop_during_pre_run_retire_is_not_injected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No global or system git config (hooks, signing) reaches the repo.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = tmp_path / "repo"
    init_repo(repo)
    tab_id = "retire-shield-tab"
    printer = CapturePrinter()
    agent = _StopDuringRetireAgent("Sorcar")
    server, state, worker = launch_run(
        tab_id, agent, printer, repo,
        prompt="next task on the same tab", useWorktree=True,
    )
    agent.server = server
    agent.tab_id = tab_id
    try:
        # The previous run on this tab left its worktree pending.
        seed_worktree(agent, GitWorktree(
            repo_root=repo,
            branch="kiss/pending-task",
            original_branch="main",
            wt_dir=repo / ".kiss-worktrees" / "pending-task",
        ))
        worker.start()
        worker.join(timeout=60)
        assert not worker.is_alive(), "worker never finished"
    finally:
        clear_tab_states(tab_id)

    assert agent.watchdog_done, "the Stop watchdog did not finish its check"
    assert agent.retire_completed, "the Stop watchdog interrupted the retire"
    assert agent.claimed_during_retire, "retire ran without the merge claim"
    assert not agent.run_entered, "a pending Stop must end the run before the loop"
    assert not state.is_merging and state.merge_thread is None
    assert printer.result_texts() == ["Task stopped by user"], printer.events
    assert {"type": "status", "running": False, "tabId": tab_id} in printer.events
    assert run_git_checked(repo, "rev-parse", "--abbrev-ref", "HEAD").strip() == "main"
