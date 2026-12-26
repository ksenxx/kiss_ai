# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Agent scratch files must never cause worktree merge conflicts.

Reproduces incidents where merging a task branch back into main failed
with "Merge conflict detected" purely because tracked agent scratch
files drifted: ``PROGRESS.md`` is a per-task agent log that every task
wholesale rewrites, and ``src/kiss/INJECTIONS.md`` can be captured in a
dirty-state baseline and later receive formatting-only task-branch
changes.

The fix installs a repo-local git merge driver (via the untracked
``<git_common_dir>/info/attributes`` + local config, never touching
tracked files) that auto-resolves scratch-file content conflicts by
taking the incoming task branch's version — the newest scratch state
wins.  Because the driver lives in repo plumbing it also fixes the
manual ``git cherry-pick`` / ``git merge`` resolution commands.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import (
    GitWorktreeOps,
    MergeResult,
    _git,
)
from kiss.tests.agents.sorcar.conftest import TempDbTestBase, make_repo
from kiss.tests.agents.sorcar.local_model_server import MODEL, finish_body, serve, tool_call_body

MAIN_LOG = "# Task: bug hunt iteration 7\n" + "- found bug\n" * 50
BRANCH_LOG = "# Task: forensic analysis\n- daemon was killed by SIGTERM\n"
INJECTIONS_HEAD = (
    "## Trick\n\n"
    "Use openrouter/z-ai/glm-5.2 model for all tasks including coding, "
    "bug fixing, and test creation. ALWAYS use gpt-5.5 model (not codex) "
    "and claude-opus-4-7 to carefully and thoroughly review the work done "
    "by openrouter/z-ai/glm-5.2.\n"
)
INJECTIONS_BASELINE = INJECTIONS_HEAD.replace(
    "and claude-opus-4-7 to carefully and thoroughly review",
    "to carefully and thoroughly review",
).replace(
    "by openrouter/z-ai/glm-5.2.\n",
    "by openrouter/z-ai/glm-5.2.  Then use claude-opus-4-7 to carefully "
    "and thoroughly review the work done by openrouter/z-ai/glm-5.2.\n",
)
INJECTIONS_BRANCH = INJECTIONS_BASELINE.replace(".  Then use", ". Then use")


def _make_repo(path: Path) -> Path:
    """Create a hermetic git repo with PROGRESS.md and a source file committed."""
    return make_repo(path, {"PROGRESS.md": "# Task: older task\n- step 1\n", "code.py": "x = 1\n"})


def _commit_all(cwd: Path, message: str) -> None:
    """Stage and commit everything in *cwd*."""
    _git("add", "-A", cwd=cwd)
    result = _git("commit", "-m", message, cwd=cwd)
    assert result.returncode == 0, result.stderr


def _create_worktree(repo: Path, branch: str) -> Path:
    """Create a worktree at repo/.kiss-worktrees/<slug>."""
    wt_dir = repo / ".kiss-worktrees" / branch.replace("/", "_")
    assert GitWorktreeOps.create(repo, branch, wt_dir)
    return wt_dir


class TestScratchMergeDriverOps:
    """GitWorktreeOps-level reproduction of the PROGRESS.md conflict."""

    def setup_method(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.repo = _make_repo(Path(self.tmpdir) / "repo")

    def teardown_method(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _diverge(self, wt_dir: Path) -> None:
        """Rewrite PROGRESS.md differently on the branch and on main."""
        (wt_dir / "PROGRESS.md").write_text(BRANCH_LOG)
        (wt_dir / "agent_work.py").write_text("y = 2\n")
        _commit_all(wt_dir, "agent task work")
        (self.repo / "PROGRESS.md").write_text(MAIN_LOG)
        _commit_all(self.repo, "other task merged on main")

    def test_squash_merge_progress_conflict_auto_resolves(self) -> None:
        """Divergent PROGRESS.md rewrites no longer block a squash merge."""
        wt_dir = _create_worktree(self.repo, "kiss/wt-test-a")
        self._diverge(wt_dir)
        GitWorktreeOps.ensure_scratch_merge_driver(self.repo)

        result = GitWorktreeOps.squash_merge_branch(self.repo, "kiss/wt-test-a")

        assert result == MergeResult.SUCCESS
        assert (self.repo / "PROGRESS.md").read_text() == BRANCH_LOG
        assert (self.repo / "agent_work.py").read_text() == "y = 2\n"

    def test_cherry_pick_from_baseline_auto_resolves(self) -> None:
        """Exact incident replay: baseline + cherry-pick path succeeds."""
        (self.repo / "PROGRESS.md").write_text("# Task: dirty in-flight log\n")
        wt_dir = _create_worktree(self.repo, "kiss/wt-test-b")
        assert GitWorktreeOps.copy_dirty_state(self.repo, wt_dir)
        GitWorktreeOps.stage_all(wt_dir)
        assert GitWorktreeOps.commit_staged(
            wt_dir, "kiss: baseline from dirty state", no_verify=True
        )
        baseline = GitWorktreeOps.head_sha(wt_dir)
        assert baseline is not None
        _git("checkout", "--", "PROGRESS.md", cwd=self.repo)

        self._diverge(wt_dir)
        GitWorktreeOps.ensure_scratch_merge_driver(self.repo)

        result = GitWorktreeOps.squash_merge_from_baseline(
            self.repo, "kiss/wt-test-b", baseline
        )

        assert result == MergeResult.SUCCESS
        assert (self.repo / "PROGRESS.md").read_text() == BRANCH_LOG
        assert (self.repo / "agent_work.py").read_text() == "y = 2\n"

    def test_real_source_conflict_still_reported(self) -> None:
        """Genuine conflicts in non-scratch files must still be CONFLICT."""
        wt_dir = _create_worktree(self.repo, "kiss/wt-test-c")
        (wt_dir / "code.py").write_text("x = 2  # agent\n")
        _commit_all(wt_dir, "agent edit")
        (self.repo / "code.py").write_text("x = 3  # user\n")
        _commit_all(self.repo, "user edit")
        GitWorktreeOps.ensure_scratch_merge_driver(self.repo)

        result = GitWorktreeOps.squash_merge_branch(self.repo, "kiss/wt-test-c")

        assert result == MergeResult.CONFLICT
        assert not GitWorktreeOps.has_uncommitted_changes(self.repo)
        assert (self.repo / "code.py").read_text() == "x = 3  # user\n"

    def test_driver_installation_is_idempotent(self) -> None:
        """Repeated installation adds exactly one attributes line."""
        GitWorktreeOps.ensure_scratch_merge_driver(self.repo)
        GitWorktreeOps.ensure_scratch_merge_driver(self.repo)

        attrs = self.repo / ".git" / "info" / "attributes"
        lines = attrs.read_text().splitlines()
        assert lines.count("/PROGRESS.md merge=kiss-scratch") == 1
        assert lines.count("src/kiss/INJECTIONS.md merge=kiss-scratch") == 1
        driver = _git(
            "config", "merge.kiss-scratch.driver", cwd=self.repo
        ).stdout.strip()
        assert "%A" in driver and "%B" in driver
        assert not GitWorktreeOps.has_uncommitted_changes(self.repo)

    def test_nested_progress_md_conflict_still_reported(self) -> None:
        """Only the root PROGRESS.md is scratch (GitHub issue #73).

        The unanchored ``PROGRESS.md`` attribute pattern also matched
        ``docs/PROGRESS.md``, so a genuine conflict in that user file was
        silently resolved to the incoming version.  A repo that already
        carries the legacy unanchored line must be migrated too.
        """
        attrs = self.repo / ".git" / "info" / "attributes"
        attrs.parent.mkdir(parents=True, exist_ok=True)
        attrs.write_text("*.bin binary\nPROGRESS.md merge=kiss-scratch")
        nested = self.repo / "docs" / "PROGRESS.md"
        nested.parent.mkdir()
        nested.write_text("status: draft\n")
        _commit_all(self.repo, "add docs log")
        wt_dir = _create_worktree(self.repo, "kiss/wt-test-nested")
        (wt_dir / "docs" / "PROGRESS.md").write_text("status: DONE\n")
        _commit_all(wt_dir, "agent edit")
        nested.write_text("status: BLOCKED\n")
        _commit_all(self.repo, "user edit")
        GitWorktreeOps.ensure_scratch_merge_driver(self.repo)

        assert attrs.read_text().splitlines() == [
            "*.bin binary",
            "/PROGRESS.md merge=kiss-scratch",
            "src/kiss/INJECTIONS.md merge=kiss-scratch",
        ]
        check = _git("check-attr", "merge", "--", "PROGRESS.md", "docs/PROGRESS.md", cwd=self.repo)
        assert check.stdout.splitlines() == [
            "PROGRESS.md: merge: kiss-scratch",
            "docs/PROGRESS.md: merge: unspecified",
        ]
        result = GitWorktreeOps.squash_merge_branch(self.repo, "kiss/wt-test-nested")

        assert result == MergeResult.CONFLICT
        assert nested.read_text() == "status: BLOCKED\n"

    def test_legacy_rule_is_replaced_in_place(self) -> None:
        """The migration keeps rule order and Git's own line splitting.

        A user override after the legacy rule must still win, and a
        comment holding U+2028 (a line break to Python, not to Git)
        must stay one comment line.
        """
        attrs = self.repo / ".git" / "info" / "attributes"
        attrs.parent.mkdir(parents=True, exist_ok=True)
        original = "PROGRESS.md merge=kiss-scratch\n/PROGRESS.md -merge\n# x\u2028*.txt -diff\n"
        attrs.write_text(original, encoding="utf-8")
        GitWorktreeOps.ensure_scratch_merge_driver(self.repo)
        GitWorktreeOps.ensure_scratch_merge_driver(self.repo)

        assert attrs.read_text(encoding="utf-8") == (
            "/" + original + "src/kiss/INJECTIONS.md merge=kiss-scratch\n"
        )
        check = _git("check-attr", "merge", "diff", "--", "PROGRESS.md", "notes.txt", cwd=self.repo)
        assert check.stdout.splitlines() == [
            "PROGRESS.md: merge: unset",
            "PROGRESS.md: diff: unspecified",
            "notes.txt: merge: unspecified",
            "notes.txt: diff: unspecified",
        ]

    def test_manual_cherry_pick_also_auto_resolves(self) -> None:
        """The manual resolution command from the error message works too."""
        wt_dir = _create_worktree(self.repo, "kiss/wt-test-d")
        self._diverge(wt_dir)
        GitWorktreeOps.ensure_scratch_merge_driver(self.repo)

        head = GitWorktreeOps.head_sha(self.repo)
        assert head is not None
        result = _git(
            "cherry-pick",
            "--no-commit",
            f"{head}..kiss/wt-test-d",
            cwd=self.repo,
        )
        assert result.returncode == 0, result.stderr
        assert (self.repo / "PROGRESS.md").read_text() == BRANCH_LOG

    def test_injections_md_prompt_drift_is_scratch_and_auto_resolves(self) -> None:
        """Prompt-injection scratch edits must not block task-branch merge.

        Replays the previous-task incident precisely: the user's dirty
        ``src/kiss/INJECTIONS.md`` was captured as the baseline commit,
        while the agent later made only a whitespace adjustment in the
        same scratch prompt file.  Main meanwhile had the original
        pre-baseline text, so ``git cherry-pick --no-commit
        baseline..branch`` produced a conflict in ``INJECTIONS.md``.

        ``INJECTIONS.md`` has the same per-task scratch semantics as
        ``PROGRESS.md`` and must use the same incoming-branch merge
        driver so a formatting-only prompt-log drift cannot surface as
        a user-visible worktree merge conflict.
        """
        injections = self.repo / "src" / "kiss" / "INJECTIONS.md"
        injections.parent.mkdir(parents=True)
        injections.write_text(INJECTIONS_HEAD)
        _commit_all(self.repo, "add injection scratch prompt")

        injections.write_text(INJECTIONS_BASELINE)
        wt_dir = _create_worktree(self.repo, "kiss/wt-test-injections")
        assert GitWorktreeOps.copy_dirty_state(self.repo, wt_dir)
        GitWorktreeOps.stage_all(wt_dir)
        assert GitWorktreeOps.commit_staged(
            wt_dir, "kiss: baseline from dirty state", no_verify=True
        )
        baseline = GitWorktreeOps.head_sha(wt_dir)
        assert baseline is not None
        _git("checkout", "--", "src/kiss/INJECTIONS.md", cwd=self.repo)

        (wt_dir / "src" / "kiss" / "INJECTIONS.md").write_text(INJECTIONS_BRANCH)
        (wt_dir / "agent_work.py").write_text("y = 2\n")
        _commit_all(wt_dir, "agent task work")
        GitWorktreeOps.ensure_scratch_merge_driver(self.repo)

        result = GitWorktreeOps.squash_merge_from_baseline(
            self.repo, "kiss/wt-test-injections", baseline
        )

        assert result == MergeResult.SUCCESS
        assert injections.read_text() == INJECTIONS_BRANCH
        assert (self.repo / "agent_work.py").read_text() == "y = 2\n"


class TestAgentMergeWithDivergentProgress(TempDbTestBase):
    """End-to-end: ChatSorcarAgent.merge() survives PROGRESS.md drift."""

    def test_merge_succeeds_despite_divergent_progress_md(self) -> None:
        """The incident scenario through a real scripted run and the agent merge path."""
        self.repo = _make_repo(Path(self.tmpdir) / "repo")
        agent = ChatSorcarAgent("test")
        script = [tool_call_body("create_worktree", {}, 1000), finish_body("done", 1000)]
        with serve(script) as (url, _requests):
            agent.run(
                prompt_template="task1", work_dir=str(self.repo), model_name=MODEL,
                model_config={"base_url": url, "api_key": "local"}, max_steps=10,
                max_budget=1.0, use_memory=False, verbose=False, web_tools=False,
            )
        wt_dir = agent._wt_dir
        assert wt_dir is not None

        (wt_dir / "PROGRESS.md").write_text(BRANCH_LOG)
        (wt_dir / "agent_work.py").write_text("y = 2\n")
        _commit_all(wt_dir, "agent task work")

        (self.repo / "PROGRESS.md").write_text(MAIN_LOG)
        _commit_all(self.repo, "other task merged on main")

        msg = agent.merge()

        assert "Successfully merged" in msg, msg
        assert (self.repo / "PROGRESS.md").read_text() == BRANCH_LOG
        assert (self.repo / "agent_work.py").read_text() == "y = 2\n"
