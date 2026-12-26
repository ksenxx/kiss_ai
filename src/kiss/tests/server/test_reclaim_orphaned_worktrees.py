# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for orphan-worktree reclaim.

Bug reproduced by these tests: when a Sorcar process is killed while a
worktree task is pending, the ``kiss/wt-*`` worktree stays registered
on disk with dirty uncommitted work but no in-memory ``self._wt`` state
survives.  Neither ``_release_worktree`` (per-agent) nor
``sweep_orphaned_state`` (config-debris only) ever merges it, so the
work is silently stranded.  The fix is
:meth:`GitWorktreeOps.reclaim_orphaned_worktrees`, wired into
:meth:`ChatSorcarAgent._try_setup_worktree` right before
``sweep_orphaned_state``.

The test here checks the other side of the reclaim: in a real git repo,
a second agent's task must not reclaim the worktree of a first agent
whose task is still registered as live; that worktree directory and its
branch must survive.
"""

from __future__ import annotations

from pathlib import Path

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktreeOps
from kiss.server import agent_state
from kiss.server.json_printer import JsonPrinter
from kiss.tests.agents.sorcar.conftest import TempDbTestBase, make_repo
from kiss.tests.agents.sorcar.test_reclaim_orphaned_worktrees import run_create_worktree_task


class TestReclaimWiredIntoWorktreeAgent(TempDbTestBase):
    """End-to-end via ChatSorcarAgent: next task adopts orphans."""

    def test_agent_own_worktree_is_not_reclaimed(self) -> None:
        self.repo = make_repo(Path(self.tmpdir) / "repo")
        # First agent creates a worktree (its scripted model calls
        # ``create_worktree``) and finishes without merging.
        agent1 = ChatSorcarAgent("test1")
        run_create_worktree_task(agent1, "task-a", self.repo)
        own_wt = agent1._wt
        assert own_wt is not None
        # Simulate the server registering the live task (the reclaim
        # exclude set is derived from the task-keyed agent-state
        # registry, reached via the printer's
        # ``live_worktree_branches`` bridge).
        state1 = agent_state.AgentState(
            "reclaim-live-1",
            agent=agent1,
            tab_id="tab1",
            server_owned=True,
            is_task_active=True,
        )
        agent_state.register(state1)

        # Second agent starts a task with agent1 still holding its
        # worktree.  agent1's branch must be excluded from reclaim.
        # The printer is passed exactly the way the production task
        # runner passes it — as a ``run`` kwarg, never by pre-setting
        # ``agent2.printer``.  Pre-setting the attribute used to mask
        # a real bug: on a fresh agent ``self.printer`` is unset until
        # ``run()`` binds it, so the reclaim inside the agent's
        # ``create_worktree`` ran with an empty live-branch exclusion
        # set and deleted a live sibling's worktree.
        agent2 = ChatSorcarAgent("test2")
        try:
            run_create_worktree_task(agent2, "task-b", self.repo, printer=JsonPrinter())

            # agent1's worktree must still exist.
            assert own_wt.wt_dir.exists()
            assert GitWorktreeOps.branch_exists(self.repo, own_wt.branch)
        finally:
            agent_state.unregister("reclaim-live-1", state1)
            agent2.discard()
            agent1.discard()
