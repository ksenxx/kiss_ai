# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests for Fixer-3 findings (tmp/findings-2.md F7, F9).

Each test drives the real agent classes against a fresh git repo with an
isolated persistence DB.  Nothing of the agent is replaced: a run fails
because a hook its caller passed raises, and where the failure has to
follow a tool call, a local stand-in for the model makes that call.

Covered findings:

* F7 — ``ChatSorcarAgent.run``'s direct-execution fallback propagated
  non-``KISSError`` exceptions while the worktree path converts them to a
  YAML ``success: false`` result.
* F9 — ``merge()`` must commit the worktree's pending work itself and
  never blame a pre-commit hook for work it did not try to commit.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from functools import partial
from pathlib import Path
from typing import Any

import yaml

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.tests.server.conftest import (
    clear_agent_states,
    init_repo,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    StandInModelServer,
    tool_call_response,
)


def _failing_system_prompt(_prompt: str) -> str:
    """A caller's ``system_prompt_hook`` that fails: the run ends before its first model call."""
    raise RuntimeError("fixer3-deterministic-failure")


def _fail_in_worktree(
    agent: ChatSorcarAgent, messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """A caller's ``llm_call_hook``: fail the model call after *agent*'s ``create_worktree``."""
    if agent._wt is not None:
        raise RuntimeError("fixer3-deterministic-failure")
    return messages


def _enter_a_worktree(_request: dict[str, Any]) -> dict[str, Any]:
    """The stand-in model's one reply: call the ``create_worktree`` tool."""
    return tool_call_response("create_worktree", {})


class _Base(unittest.TestCase):
    """Fresh git repo + isolated persistence DB per test."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-fixer3-test-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        self.addCleanup(clear_agent_states)
        self.repo = str(Path(self.tmpdir) / "repo")
        init_repo(self.repo)

    def _setup_worktree_agent(self) -> ChatSorcarAgent:
        """Real worktree on a fresh branch with one uncommitted file."""
        agent = ChatSorcarAgent("fixer3-wt")
        wt_work = agent._try_setup_worktree(Path(self.repo), self.repo)
        assert wt_work is not None, "worktree setup failed"
        assert agent._wt is not None
        Path(agent._wt.wt_dir, "uncommitted.txt").write_text("pending work\n")
        return agent


class TestWorktreeFallbackExceptionContract(_Base):
    """F7: fallback (non-git) path must return YAML failure, not raise."""

    def test_non_git_fallback_returns_yaml_failure(self) -> None:
        agent = ChatSorcarAgent("fixer3-f7-fallback")
        non_git = str(Path(self.tmpdir) / "not-a-repo")
        Path(non_git).mkdir(parents=True, exist_ok=True)

        result = agent.run(
            prompt_template="do something",
            work_dir=non_git,
            system_prompt_hook=_failing_system_prompt,
        )

        parsed = yaml.safe_load(result)
        self.assertIs(parsed["success"], False)
        self.assertIn("fixer3-deterministic-failure", parsed["summary"])

    def test_worktree_path_returns_yaml_failure(self) -> None:
        """Companion guard: a run that fails inside its worktree keeps the same contract."""
        model = StandInModelServer(_enter_a_worktree)
        self.addCleanup(model.stop)
        agent = ChatSorcarAgent("fixer3-f7-worktree")

        result = agent.run(
            prompt_template="do something",
            work_dir=self.repo,
            model_name=STANDIN_MODEL,
            model_config=model.model_config,
            llm_call_hook=partial(_fail_in_worktree, agent),
        )

        parsed = yaml.safe_load(result)
        self.assertIs(parsed["success"], False)
        self.assertIn("fixer3-deterministic-failure", parsed["summary"])
        self.assertIsNotNone(agent._wt)
        agent.discard()


class TestMergeCommitsPendingWork(_Base):
    """F9: merge commits the pending work; no false pre-commit blame."""

    def test_explicit_merge_commits_pending_work(self) -> None:
        """Clicking merge IS consent to commit, so it must not refuse."""
        agent = self._setup_worktree_agent()
        wt = agent._wt
        assert wt is not None

        msg = agent.merge()

        self.assertIn("Successfully merged", msg)
        self.assertNotIn("pre-commit hook", msg)
        self.assertFalse(wt.wt_dir.exists())
        self.assertTrue(Path(self.repo, "uncommitted.txt").exists())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
