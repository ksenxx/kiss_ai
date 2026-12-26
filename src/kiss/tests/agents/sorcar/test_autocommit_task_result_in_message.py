# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for embedding the task RESULT in auto-commit messages.

The auto-generated commit message must have BOTH the task description
(the user's prompt) AND the task's result summary appended before the
commit is created, so the commit is fully traceable: what was asked,
and what the agent reported it did.

These tests exercise the real
:func:`~kiss.agents.sorcar.commit_message.generate_commit_message_from_diff`,
:func:`~kiss.agents.sorcar.sorcar_agent.auto_commit_changes`, and
:meth:`~kiss.agents.sorcar.sorcar_agent.SorcarAgent._commit_worktree`
paths against on-disk git repositories.  The LLM call inside the
helper is forced through its ``except Exception`` fallback by
patching :class:`~kiss.core.kiss_agent.KISSAgent` to raise — so the
tests assert the *appending* behaviour without needing any external
model.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktree, GitWorktreeOps
from kiss.agents.sorcar.sorcar_agent import auto_commit_changes
from kiss.core.kiss_error import KISSError
from kiss.tests.agents.sorcar.conftest import git, make_repo
from kiss.tests.agents.sorcar.local_model_server import MODEL, finish_body, serve
from kiss.tests.agents.sorcar.test_autocommit_notifications import _LLMUnavailable
from kiss.tests.conftest import seed_worktree


def _head_message(repo: Path) -> str:
    """Return HEAD's full commit message (subject + body)."""
    return git(repo, "log", "-1", "--format=%B", "HEAD").rstrip()


class TestAutoCommitChangesFallbackIncludesResult:
    """``auto_commit_changes``'s message_fn-failure fallback path also
    appends the task result (mirroring the user-prompt handling).
    """

    def test_fallback_message_includes_prompt_and_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp) / "repo")
            (repo / "work.txt").write_text("agent output\n")

            def raising_message_fn(
                commit_dir: Path,
                user_prompt: str | None,
                task_result: str | None,
            ) -> str:
                raise RuntimeError("simulated LLM outage")

            committed = auto_commit_changes(
                repo,
                user_prompt="do the thing",
                message_fn=raising_message_fn,
                task_result="the thing is done",
            )
            assert committed is True
            msg = _head_message(repo)
            assert "User prompt:\ndo the thing" in msg
            assert msg.endswith("Result:\nthe thing is done")

    def test_message_fn_receives_task_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp) / "repo")
            (repo / "work.txt").write_text("agent output\n")
            seen: dict[str, str | None] = {}

            def capturing_message_fn(
                commit_dir: Path,
                user_prompt: str | None,
                task_result: str | None,
            ) -> str:
                seen["user_prompt"] = user_prompt
                seen["task_result"] = task_result
                return "test: captured"

            committed = auto_commit_changes(
                repo,
                user_prompt="the prompt",
                message_fn=capturing_message_fn,
                task_result="the result",
            )
            assert committed is True
            assert seen == {
                "user_prompt": "the prompt",
                "task_result": "the result",
            }


class TestWorktreeAutoCommitIncludesTaskResult:
    """End-to-end: ``ChatSorcarAgent._commit_worktree``
    commits with a message that includes BOTH the task description
    (``self._last_user_prompt``) and the task result
    (``self._last_result_summary``).
    """

    def _make_worktree(
        self, tmp: str, branch: str,
    ) -> tuple[Path, Path]:
        repo = make_repo(Path(tmp) / "repo")
        slug = branch.replace("/", "_")
        wt_dir = repo / ".kiss-worktrees" / slug
        assert GitWorktreeOps.create(repo, branch, wt_dir)
        return repo, wt_dir

    def test_task_description_and_result_in_commit_message(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, wt_dir = self._make_worktree(tmp, "kiss/wt-test-result")
            (wt_dir / "new.txt").write_text("hello\n")

            agent = ChatSorcarAgent("test")
            seed_worktree(agent, GitWorktree(
                repo_root=repo,
                branch="kiss/wt-test-result",
                original_branch="main",
                wt_dir=wt_dir,
                baseline_commit=None,
            ))
            agent._last_user_prompt = "implement feature Z"
            agent._last_result_summary = "Implemented feature Z in z.py"

            with _LLMUnavailable():
                assert agent._commit_worktree(agent.worktrees[0]) is True

            msg = _head_message(wt_dir)
            assert "User prompt:\nimplement feature Z" in msg
            assert msg.endswith("Result:\nImplemented feature Z in z.py")

    def test_no_result_means_no_result_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo, wt_dir = self._make_worktree(tmp, "kiss/wt-test-nores")
            (wt_dir / "new.txt").write_text("hi\n")

            agent = ChatSorcarAgent("test")
            seed_worktree(agent, GitWorktree(
                repo_root=repo,
                branch="kiss/wt-test-nores",
                original_branch="main",
                wt_dir=wt_dir,
                baseline_commit=None,
            ))
            agent._last_user_prompt = "implement feature Q"
            with _LLMUnavailable():
                assert agent._commit_worktree(agent.worktrees[0]) is True

            msg = _head_message(wt_dir)
            assert "Result:" not in msg


class TestChatRunRecordsResultSummary:
    """``ChatSorcarAgent.run`` stashes the task's result summary onto
    the agent so downstream auto-commit hooks can append it to the
    commit message.
    """

    def test_run_sets_last_result_summary(self, tmp_path: Path, kiss_home: Path) -> None:
        agent = ChatSorcarAgent("t")
        with serve([finish_body("implemented the feature")]) as (url, requests):
            agent.run(
                prompt_template="do thing X", model_name=MODEL,
                model_config={"base_url": url, "api_key": "test"},
                work_dir=str(tmp_path), max_steps=2, max_sub_sessions=1,
                web_tools=False, use_memory=False, verbose=False,
                _skip_persistence=True,
            )
        assert requests
        assert agent._last_result_summary == "<p>implemented the feature</p>"

    def test_run_resets_result_summary_between_runs(
        self, tmp_path: Path, kiss_home: Path,
    ) -> None:
        agent = ChatSorcarAgent("t")
        with serve([finish_body("first result")]) as (url, requests):
            agent.run(
                prompt_template="task 1", model_name=MODEL,
                model_config={"base_url": url, "api_key": "test"},
                work_dir=str(tmp_path), max_steps=2, max_sub_sessions=1,
                web_tools=False, use_memory=False, verbose=False,
                _skip_persistence=True,
            )
            assert requests
            assert agent._last_result_summary == "<p>first result</p>"
            # Exhausting the allowed sessions fails in the real parent run before any
            # external request, rather than manufacturing an exception in a stub.
            with pytest.raises(KISSError, match="Task failed after 0 sub-sessions"):
                agent.run(
                    prompt_template="task 2", model_name=MODEL,
                    model_config={"base_url": url, "api_key": "test"},
                    work_dir=str(tmp_path), max_steps=1, max_sub_sessions=0,
                    web_tools=False, use_memory=False, verbose=False,
                    _skip_persistence=True,
                )
            assert agent._last_result_summary == "Task failed"
