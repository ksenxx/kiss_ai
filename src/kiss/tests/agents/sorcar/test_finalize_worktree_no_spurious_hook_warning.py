# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regression test for the misleading auto-commit warning.

Production evidence for the underlying race lives in
:mod:`kiss.tests.agents.sorcar.test_autocommit_race_new_file`.  That
test pins down the leaf-level
:func:`~kiss.agents.sorcar.sorcar_agent.auto_commit_changes` contract.

This file pins down the *user-facing* contract one level up: when a
file appears during the LLM commit-message call,
:meth:`ChatSorcarAgent._finalize_worktree` must NOT log the
misleading "pre-commit hook may have rejected" warning.  Before the
fix, that wording was the only signal in the kiss-web log — and
because no pre-commit hook actually existed in the repo, the wrong
hint sent debugging down a multi-hour rabbit hole.

The test uses a real ``git init`` repo + real ``git worktree add`` and
the real commit-message path: :class:`OfflineFastModel` leaves it no
provider, so it takes its documented fallback message, and a
:class:`Pause` observer at the entry of
``generate_commit_message_from_diff`` (after ``stage_all`` and
``staged_diff``, where the LLM call runs in production) drops the late
file without replacing any product function.
"""

from __future__ import annotations

import logging
import tempfile
from functools import partial
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import commit_message
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktree, GitWorktreeOps
from kiss.agents.sorcar.sorcar_agent import _WorktreeCleanupOutcome
from kiss.tests.agents.sorcar.conftest import git, make_repo
from kiss.tests.conftest import seed_worktree
from kiss.tests.server.parallel_agent_harness import OfflineFastModel
from kiss.tests.server.pause import Pause


def _write_late_file(late: Path, _frame_locals: dict[str, Any]) -> bool:
    """Create *late* once, as the commit message is being written: a *matching* of Pause."""
    if not late.exists():
        late.write_text("race write\n")
    return False


def _make_repo_with_worktree(tmp: Path) -> tuple[Path, Path, str]:
    """Create a git repo with one commit and a worktree on a task branch.

    Returns ``(repo_root, wt_dir, branch_name)``.
    """
    repo = make_repo(tmp / "repo")
    branch = "kiss/wt-test-finalize"
    wt_dir = tmp / "wt"
    git(repo, "worktree", "add", "-q", "-b", branch, str(wt_dir))
    return repo, wt_dir, branch


def test_finalize_worktree_no_spurious_hook_warning(caplog: object) -> None:
    """Race-during-LLM must finalize cleanly with no misleading warning.

    Reproduces the production scenario: an agent has just produced a
    real change (``agent_report.txt``); the LLM commit-message call
    is slow; while it is in flight, a second file
    (``late_arriver.txt``) materializes in the worktree
    (PROGRESS.md rewrite, ``open`` of the report touching DS_Store,
    editor side-channel, …).  The fix must commit BOTH files and
    finalize without logging the misleading "pre-commit hook may
    have rejected" warning that previously dominated the log.
    """
    with tempfile.TemporaryDirectory() as tmp:
        repo, wt_dir, branch = _make_repo_with_worktree(Path(tmp))

        (wt_dir / "agent_report.txt").write_text("agent's output\n")

        agent = ChatSorcarAgent("test")
        seed_worktree(agent, GitWorktree(
            repo_root=repo,
            branch=branch,
            original_branch="main",
            wt_dir=wt_dir,
            baseline_commit=None,
        ))

        # ``stage_all`` has already run when the message is generated, so
        # the late file is NOT in the staged snapshot the old code committed.
        late = Pause(
            commit_message.generate_commit_message_from_diff.__code__,
            partial(_write_late_file, wt_dir / "late_arriver.txt"),
        )
        with OfflineFastModel(), late, caplog.at_level(  # type: ignore[attr-defined]
            logging.WARNING, logger="kiss.agents.sorcar.sorcar_agent",
        ):
            ok = agent._finalize_worktree(agent.worktrees[0])

        assert ok is _WorktreeCleanupOutcome.COMMITTED_AND_REMOVED, (
            "_finalize_worktree should succeed: the race-write must "
            "have been committed by the re-stage in auto_commit_changes "
            "(or by the late-arriver retry inside _finalize_worktree)."
        )

        for record in caplog.records:  # type: ignore[attr-defined]
            assert "pre-commit hook may have rejected" not in record.message, (
                "_finalize_worktree emitted the misleading "
                "'pre-commit hook may have rejected' warning for a "
                "plain race-with-concurrent-write case; this is the "
                "exact misleading-log regression the fix is meant to "
                "prevent."
            )

        assert not wt_dir.exists()

        tracked = set(git(repo, "ls-tree", "--name-only", "-r", branch).splitlines())
        assert "agent_report.txt" in tracked
        assert "late_arriver.txt" in tracked


def test_finalize_worktree_warning_includes_porcelain_when_truly_stuck(
    caplog: object,
) -> None:
    """When commit cannot succeed, warning must include the leftover files.

    Simulates a worker that keeps producing new files no matter how
    many times we stage — the only failure mode that should still
    trigger the "preserving" warning.  The improved warning must
    include the raw ``git status --porcelain`` output so an
    operator can see WHICH file(s) are stuck without sshing in.
    """
    with tempfile.TemporaryDirectory() as tmp:
        repo, wt_dir, branch = _make_repo_with_worktree(Path(tmp))
        (wt_dir / "agent_report.txt").write_text("agent's output\n")

        hooks_dir = repo / ".git" / "hooks"
        hooks_dir.mkdir(parents=True, exist_ok=True)
        hook = hooks_dir / "pre-commit"
        hook.write_text("#!/bin/sh\nexit 1\n")
        hook.chmod(0o755)

        agent = ChatSorcarAgent("test")
        seed_worktree(agent, GitWorktree(
            repo_root=repo,
            branch=branch,
            original_branch="main",
            wt_dir=wt_dir,
            baseline_commit=None,
        ))

        with OfflineFastModel(), caplog.at_level(  # type: ignore[attr-defined]
            logging.WARNING, logger="kiss.agents.sorcar.sorcar_agent",
        ):
            ok = agent._finalize_worktree(agent.worktrees[0])

        assert ok is _WorktreeCleanupOutcome.PRESERVED_COMMIT_FAILED
        assert wt_dir.exists(), "Stuck worktree must be preserved."

        joined = "\n".join(
            r.getMessage() for r in caplog.records  # type: ignore[attr-defined]
        )
        assert "agent_report.txt" in joined, (
            "Preserve-worktree warning must include the leftover "
            "files (git status --porcelain) so the operator can "
            "diagnose without sshing in."
        )
        assert "concurrent write" in joined or "pre-commit hook" in joined
        leftover = GitWorktreeOps.status_porcelain(wt_dir)
        assert leftover
