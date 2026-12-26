# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression test: no "Not a git repository" error on empty worktree.

Bug: when a task runs in worktree mode in a git repo and does not modify
any files, a subsequent ``worktreeAction`` (merge or discard) was
returning ``{"success": False, "message": "Not a git repository"}``.

Root cause (historical, pre task-keyed registry): ``_run_task``'s finally
block cleared the state's ``agent``, destroying the in-memory worktree
state.  A later ``worktreeAction`` lazily created a fresh
``ChatSorcarAgent`` — that agent had ``_wt = None`` and
``_repo_root = None``, leading to the misleading error.

Fix:
- Preserve the agent when a worktree branch is pending (so merge/discard
  continues to work after the task ends).
- Replace "Not a git repository" with "No pending worktree changes to
  act on" for the lost-state scenario.

The tasks run a custom model registered in an isolated ``MY_MODELS.json``,
so the server admits them on any machine; the agent's run itself is
replaced by one that creates the worktree.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core.models import model_info
from kiss.server import agent_state
from kiss.tests.server._ntfy_emulator import unroutable_base_url
from kiss.tests.server.conftest import (
    init_repo,
    make_capturing_server,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.parallel_agent_harness import override_attribute

_MODEL = "empty-worktree-model"
"""The custom model the tasks are run with."""


class TestNoGitRepoErrorOnEmptyWorktree(unittest.TestCase):
    """Verifies no "Not a git repository" error after worktree task with no changes."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-wt-err-test-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.repo = str(Path(self.tmpdir) / "repo")
        Path(self.repo).mkdir(parents=True, exist_ok=True)
        init_repo(self.repo)

        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        override_attribute(
            self, model_info, "USER_MY_MODELS_PATH", Path(self.tmpdir) / "MY_MODELS.json",
        )
        assert model_info.save_custom_model(_MODEL, endpoint=unroutable_base_url() + "/v1") is None
        self.addCleanup(model_info.delete_custom_model, _MODEL)

        self.server, self.events = make_capturing_server()
        self.server.work_dir = self.repo

        self._parent_class = cast(Any, SorcarAgent.__mro__[1])
        self.created: list[str] = []
        override_attribute(self, self._parent_class, "run", self._worktree_run(""))

    def _worktree_run(self, file_name: str) -> Any:
        """An agent run that creates the worktree, writes *file_name* there if any, and succeeds.

        Each worktree created is recorded in ``self.created``.
        """
        created = self.created

        def run(self_agent: Any, **kwargs: object) -> str:
            self_agent.work_dir = str(Path(str(kwargs.get("work_dir") or ".")).resolve())
            created.append(self_agent.create_worktree())
            if file_name:
                (Path(self_agent.work_dir) / file_name).write_text("agent output\n")
            return "success: true\nsummary: done\n"

        return run

    def _run_task(self, tab_id: str) -> None:
        """Run a task in *tab_id*; assert it created a worktree and ended successfully."""
        self.server._run_task({
            "prompt": f"task in {tab_id}",
            "workDir": self.repo,
            "tabId": tab_id,
            "model": _MODEL,
        })
        assert len(self.created) == 1 and "Created worktree" in self.created[0], self.created
        done = [e for e in self.events if e.get("type") == "task_done"]
        assert [e.get("success") for e in done] == [True], self.events

    def tearDown(self) -> None:
        for state in agent_state.snapshot():
            if state.agent is not None and state.agent._wt_pending:
                try:
                    state.agent.discard()
                except Exception:
                    pass
        agent_state.agent_states.clear()

    def test_no_not_a_git_repo_error_after_empty_worktree_task(self) -> None:
        """After a worktree task with no changes, worktreeAction must not
        return "Not a git repository"."""
        tab_id = "t-empty-wt"
        self._run_task(tab_id)
        result = self.server._handle_worktree_action("merge", tab_id)

        assert "Not a git repository" not in result.get("message", ""), (
            f"BUG: got misleading 'Not a git repository' error: {result}"
        )

    def test_worktree_discard_after_empty_task_no_git_error(self) -> None:
        """Discard action also must not report "Not a git repository"."""
        tab_id = "t-discard-wt"
        self._run_task(tab_id)
        result = self.server._handle_worktree_action("discard", tab_id)

        assert "Not a git repository" not in result.get("message", ""), (
            f"BUG: got misleading 'Not a git repository' error: {result}"
        )

    def test_worktree_action_after_changes_works(self) -> None:
        """When the agent modifies files and the task ends, merge/discard
        should succeed (agent preserved)."""
        tab_id = "t-with-changes"
        self._parent_class.run = self._worktree_run("output.txt")
        self._run_task(tab_id)

        state = agent_state.find_by_tab(tab_id)
        assert state is not None
        assert state.agent is not None, (
            "Agent should be preserved when worktree has changes"
        )
        assert state.agent._wt_pending, "Worktree should still be pending"

        result = self.server._handle_worktree_action("discard", tab_id)
        assert result["success"], f"Discard should succeed: {result}"


if __name__ == "__main__":
    unittest.main()
