# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for embedding the user's task prompt in generated commit messages.

When the agent commits changes — inside a worktree via
``commit_and_merge``, or via the manual Git Commit
(``_commit_main_tree``) path in the daemon — the resulting
commit message should include the user's original task prompt so the
commit is traceable to the request that produced it.

These tests exercise the real
:func:`~kiss.agents.sorcar.commit_message.generate_commit_message_from_diff`
and
:meth:`~kiss.agents.sorcar.sorcar_agent.SorcarAgent._commit_worktree`
paths against on-disk git repositories.  The LLM call inside the
helper is forced through its ``except Exception`` fallback by
patching :class:`~kiss.core.kiss_agent.KISSAgent.run` to raise — so
the tests assert the *appending* behaviour without needing any
external model.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktree, GitWorktreeOps
from kiss.tests.agents.sorcar.conftest import git, make_repo
from kiss.tests.agents.sorcar.local_model_server import MODEL, finish_body, serve
from kiss.tests.agents.sorcar.test_autocommit_notifications import _LLMUnavailable
from kiss.tests.conftest import seed_worktree
from kiss.tests.server.pause import Pause


def _head_message(repo: Path) -> str:
    """Return HEAD's full commit message (subject + body)."""
    return git(repo, "log", "-1", "--format=%B", "HEAD").rstrip()


class TestWorktreeAutoCommitIncludesUserPrompt:
    """End-to-end: ``ChatSorcarAgent._commit_worktree``
    commits with a message that includes ``self._last_user_prompt``.
    """

    def test_user_prompt_appended_to_worktree_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp) / "repo")
            branch = "kiss/wt-test-userprompt"
            slug = branch.replace("/", "_")
            wt_dir = repo / ".kiss-worktrees" / slug
            assert GitWorktreeOps.create(repo, branch, wt_dir)
            (wt_dir / "new.txt").write_text("hello\n")

            agent = ChatSorcarAgent("test")
            seed_worktree(agent, GitWorktree(
                repo_root=repo,
                branch=branch,
                original_branch="main",
                wt_dir=wt_dir,
                baseline_commit=None,
            ))
            agent._last_user_prompt = "implement feature Z"

            with _LLMUnavailable():
                assert agent._commit_worktree(agent.worktrees[0]) is True

            msg = _head_message(wt_dir)
            assert msg.endswith("User prompt:\nimplement feature Z")

    def test_no_prompt_means_no_user_prompt_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp) / "repo")
            branch = "kiss/wt-test-noprompt"
            slug = branch.replace("/", "_")
            wt_dir = repo / ".kiss-worktrees" / slug
            assert GitWorktreeOps.create(repo, branch, wt_dir)
            (wt_dir / "new.txt").write_text("hi\n")

            agent = ChatSorcarAgent("test")
            seed_worktree(agent, GitWorktree(
                repo_root=repo,
                branch=branch,
                original_branch="main",
                wt_dir=wt_dir,
                baseline_commit=None,
            ))
            with _LLMUnavailable():
                assert agent._commit_worktree(agent.worktrees[0]) is True

            msg = _head_message(wt_dir)
            assert "User prompt:" not in msg


class TestChatRunRecordsUserPrompt:
    """``ChatSorcarAgent.run`` stashes the raw user prompt onto the
    agent so downstream auto-commit hooks can read it.
    """

    def test_run_sets_last_user_prompt_before_dispatch(
        self, tmp_path: Path, kiss_home: Path,
    ) -> None:
        from kiss.agents.sorcar.sorcar_agent import SorcarAgent

        captured: list[str] = []
        agent = ChatSorcarAgent("t")

        def observe(frame: dict[str, Any]) -> bool:
            if frame["self"] is agent:
                captured.append(agent._last_user_prompt)
            return False

        with (
            serve([finish_body("ok")]) as (url, requests),
            Pause(SorcarAgent.run.__code__, observe),
        ):
            agent.run(
                prompt_template="do thing X", model_name=MODEL,
                model_config={"base_url": url, "api_key": "test"},
                work_dir=str(tmp_path), max_steps=2, max_sub_sessions=1,
                web_tools=False, use_memory=False, verbose=False,
                _skip_persistence=True,
            )
        assert requests
        assert captured == ["do thing X"]
        assert agent._last_user_prompt == "do thing X"
