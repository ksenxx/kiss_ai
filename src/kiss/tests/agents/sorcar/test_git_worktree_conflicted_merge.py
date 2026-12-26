# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the conflicted-merge helpers in ``GitWorktreeOps``.

``begin_conflicted_merge`` re-applies a task branch onto the original
branch leaving the conflict markers in place, ``finish_conflicted_merge``
verifies the resolution and commits it, and ``abort_conflicted_merge``
restores the clean tree.  Every test uses real git in a temp repo.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.git_worktree import (
    GitWorktreeOps,
    MergeResult,
    _conflicted_merges,
    _git,
)
from kiss.core.processes import run_process_group
from kiss.tests.agents.sorcar.conftest import HERMETIC_GIT, make_repo
from kiss.tests.agents.sorcar.conftest import git as _run
from kiss.tests.conftest import posix_only
from kiss.tests.server.pause import Pause


class _ScratchRepo:
    """A disposable ``main`` repository holding ``f.txt``, per test."""

    def setup_method(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.repo = make_repo(Path(self.tmpdir) / "repo", {"f.txt": "a\nb\nc\n"})

    def teardown_method(self) -> None:
        # A merge a test began and never finished stays in the process-wide registry.
        _conflicted_merges.pop(self.repo, None)
        shutil.rmtree(self.tmpdir, ignore_errors=True)


def _conflicting_branch(repo: Path, *, with_baseline: bool) -> tuple[str, str | None]:
    """Create ``task`` from HEAD, edit ``b`` on both sides, return (branch, baseline).

    With a baseline the branch starts with a baseline commit (as a real
    worktree does) and the agent's commits follow it.
    """
    _run(repo, "checkout", "-qb", "task")
    baseline = None
    if with_baseline:
        (repo / "dirty.txt").write_text("user dirty state\n")
        _run(repo, "add", ".")
        _run(repo, "commit", "-qm", "kiss: baseline")
        baseline = _run(repo, "rev-parse", "HEAD").strip()
    (repo / "f.txt").write_text("a\nB-agent\nc\n")
    _run(repo, "commit", "-qam", "agent edit")
    (repo / "f.txt").write_text("a\nB-agent\nc\nd-agent\n")
    _run(repo, "commit", "-qam", "agent second edit")
    _run(repo, "checkout", "-q", "main")
    (repo / "f.txt").write_text("a\nB-user\nc\n")
    _run(repo, "commit", "-qam", "user edit")
    return "task", baseline


def _add_a_file_on(repo: Path, branch: str, name: str) -> None:
    """Commit a new file *name* on *branch* and come back to ``main``."""
    _run(repo, "checkout", "-q", branch)
    (repo / name).write_text(f"added on {branch}\n")
    _run(repo, "add", name)
    _run(repo, "commit", "-qm", f"{branch} adds {name}")
    _run(repo, "checkout", "-q", "main")


def _restage_markers_as_the_sequence_ends(frame_locals: dict[str, Any]) -> bool:
    """A :class:`Pause` matcher on ``_git``: markers are staged as ``cherry-pick --quit`` starts."""
    if frame_locals.get("args", ())[:2] == ("cherry-pick", "--quit"):
        repo = Path(frame_locals["cwd"])
        (repo / "f.txt").write_text("<<<<<<< HEAD\nB-user\n=======\nB-agent\n>>>>>>> task\n")
        _run(repo, "add", "f.txt")
    return False


def _switch_to_other_as_the_sequence_ends(frame_locals: dict[str, Any]) -> bool:
    """A :class:`Pause` matcher on ``_git``: the user switches as the abort drops the sequence."""
    if frame_locals.get("args", ())[:2] == ("cherry-pick", "--quit"):
        _run(Path(frame_locals["cwd"]), "switch", "-q", "other")
    return False


class TestBeginConflictedMerge(_ScratchRepo):

    def test_baseline_branch_leaves_markers_and_reports_paths(self) -> None:
        branch, baseline = _conflicting_branch(self.repo, with_baseline=True)
        assert GitWorktreeOps.squash_merge_from_baseline(
            self.repo, branch, baseline or "",
        ) == MergeResult.CONFLICT

        conflicted = GitWorktreeOps.begin_conflicted_merge(self.repo, branch, baseline)

        assert conflicted == ["f.txt"]
        text = (self.repo / "f.txt").read_text()
        assert "<<<<<<< " in text and ">>>>>>> " in text
        assert "B-user" in text and "B-agent" in text
        # The non-conflicting hunk of the agent's net change is applied.
        assert "d-agent" in text
        # The baseline's dirty-state file is part of the agent's net diff
        # only when it changed after the baseline; it did not, so it
        # must not leak onto main.
        assert not (self.repo / "dirty.txt").exists()
        assert GitWorktreeOps.unresolved_paths(self.repo) == ["f.txt"]

    @pytest.mark.parametrize("stale", [True, False])
    def test_the_merge_is_what_git_computed_not_what_auto_merge_names(self, stale: bool) -> None:
        """A resolved merge holds both sides' clean work though ``AUTO_MERGE`` could not be moved.

        A git command of the user's holds the lock of that name, which
        an earlier merge left on an old tree (*stale*) or which is not
        there: the resolution went onto that old tree, and the commit
        lacked every file but the conflicted one, or onto none at all.
        """
        branch, _ = _conflicting_branch(self.repo, with_baseline=False)
        _add_a_file_on(self.repo, branch, "task.txt")
        _add_a_file_on(self.repo, "main", "user.txt")
        head = _run(self.repo, "rev-parse", "HEAD").strip()
        if stale:
            old_base = _run(self.repo, "rev-parse", "HEAD~2^{tree}").strip()
            _run(self.repo, "update-ref", "AUTO_MERGE", old_base)
        (self.repo / ".git" / "AUTO_MERGE.lock").touch()

        assert GitWorktreeOps.begin_conflicted_merge(self.repo, branch, None) == ["f.txt"]
        (self.repo / "f.txt").write_text("a\nB-both\nc\nd-agent\n")
        _run(self.repo, "add", "f.txt")
        assert GitWorktreeOps.finish_conflicted_merge(
            self.repo, branch, ["f.txt"], head,
        ) == MergeResult.SUCCESS

        assert _run(self.repo, "ls-tree", "--name-only", "HEAD").split() == [
            "f.txt", "task.txt", "user.txt",
        ]
        assert GitWorktreeOps.status_porcelain(self.repo) == ""

    def test_legacy_branch_uses_merge_squash(self) -> None:
        branch, _ = _conflicting_branch(self.repo, with_baseline=False)
        assert GitWorktreeOps.squash_merge_branch(self.repo, branch) == MergeResult.CONFLICT

        conflicted = GitWorktreeOps.begin_conflicted_merge(self.repo, branch, None)

        assert conflicted == ["f.txt"]
        assert "<<<<<<< " in (self.repo / "f.txt").read_text()

    def test_clean_apply_returns_empty_list_and_stages(self) -> None:
        _run(self.repo, "checkout", "-qb", "task")
        (self.repo / "new.txt").write_text("new\n")
        _run(self.repo, "add", ".")
        _run(self.repo, "commit", "-qm", "agent adds file")
        _run(self.repo, "checkout", "-q", "main")

        assert GitWorktreeOps.begin_conflicted_merge(self.repo, "task", None) == []
        assert _git("diff", "--cached", "--name-only", cwd=self.repo).stdout.split() == [
            "new.txt",
        ]

    def test_unknown_branch_with_baseline_returns_none(self) -> None:
        before = GitWorktreeOps.status_porcelain(self.repo)
        head = _run(self.repo, "rev-parse", "HEAD").strip()

        assert GitWorktreeOps.begin_conflicted_merge(self.repo, "no-such", head) is None
        assert GitWorktreeOps.status_porcelain(self.repo) == before

    def test_unknown_branch_without_baseline_returns_none_and_restores(self) -> None:
        assert GitWorktreeOps.begin_conflicted_merge(self.repo, "no-such", None) is None
        assert GitWorktreeOps.status_porcelain(self.repo) == ""


class TestFinishConflictedMerge(_ScratchRepo):
    def setup_method(self) -> None:
        super().setup_method()
        self.branch, self.baseline = _conflicting_branch(self.repo, with_baseline=True)
        self.head_before = _run(self.repo, "rev-parse", "HEAD").strip()
        self.conflicted = GitWorktreeOps.begin_conflicted_merge(
            self.repo, self.branch, self.baseline,
        )
        assert self.conflicted == ["f.txt"]

    def _finish(self) -> MergeResult:
        return GitWorktreeOps.finish_conflicted_merge(
            self.repo, self.branch, self.conflicted or [], self.head_before,
            user_prompt="do the thing", task_result="did the thing",
        )

    def test_unresolved_path_is_rejected(self) -> None:
        assert self._finish() == MergeResult.CONFLICT

    def test_staged_file_with_markers_is_rejected(self) -> None:
        _run(self.repo, "add", "f.txt")
        assert GitWorktreeOps.paths_with_conflict_markers(self.repo, ["f.txt"]) == ["f.txt"]
        assert self._finish() == MergeResult.CONFLICT

    def test_markers_staged_after_the_check_are_not_committed(self) -> None:
        """The resolution that is checked for markers is the one that is committed.

        The user's ``git add`` takes none of the merge's locks: one that
        landed between the check of the index and the reading of its
        entries had its markers committed.
        """
        (self.repo / "f.txt").write_text("a\nB-both\nc\nd-agent\n")
        _run(self.repo, "add", "f.txt")

        with Pause(_git.__code__, _restage_markers_as_the_sequence_ends):
            assert self._finish() == MergeResult.CONFLICT

        assert _run(self.repo, "rev-parse", "HEAD").strip() == self.head_before

    @pytest.mark.parametrize("late", [False, True])
    def test_a_checkout_switched_to_another_branch_is_not_rewound(self, late: bool) -> None:
        """Neither the commit nor the taking back touches a branch the merge did not begin on.

        Nor does a switch that lands *late*, after the taking back looked at
        the checkout: it reset ``HEAD``, by then the other branch.
        """
        tip = _run(
            self.repo, "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "other's own",
        ).strip()
        _run(self.repo, "update-ref", "refs/heads/other", tip)
        (self.repo / "f.txt").write_text("a\nB-both\nc\nd-agent\n")
        _run(self.repo, "add", "f.txt")
        _run(self.repo, "switch", "-q", "other")

        assert self._finish() == MergeResult.CONFLICT
        if late:
            _run(self.repo, "switch", "-q", "main")
        with Pause(_git.__code__, _switch_to_other_as_the_sequence_ends):
            assert not GitWorktreeOps.abort_conflicted_merge(self.repo, "", self.head_before)

        assert _run(self.repo, "rev-parse", "other").strip() == tip
        assert _run(self.repo, "rev-parse", "main").strip() == self.head_before
        assert _run(self.repo, "show", ":f.txt") == "a\nB-both\nc\nd-agent\n"

    def test_discarded_merge_is_rejected(self) -> None:
        # A resolver that threw the merge away: clean index, HEAD unmoved.
        _run(self.repo, "reset", "-q", "--hard", "HEAD")
        assert self._finish() == MergeResult.CONFLICT
        assert _run(self.repo, "rev-parse", "HEAD").strip() == self.head_before

    def test_resolved_and_staged_is_committed_with_task_metadata(self) -> None:
        (self.repo / "f.txt").write_text("a\nB-both\nc\nd-agent\n")
        _run(self.repo, "add", "f.txt")
        (self.repo / "unrelated.txt").write_text("PRIVATE\n")
        _run(self.repo, "add", "unrelated.txt")

        assert self._finish() == MergeResult.SUCCESS

        assert _run(self.repo, "rev-parse", "HEAD").strip() != self.head_before
        assert GitWorktreeOps.status_porcelain(self.repo) == "A  unrelated.txt"
        assert _run(self.repo, "show", ":unrelated.txt") == "PRIVATE\n"
        assert "unrelated.txt" not in _run(self.repo, "ls-tree", "--name-only", "HEAD")
        message = _run(self.repo, "log", "-1", "--format=%B")
        assert "do the thing" in message and "did the thing" in message
        assert _run(self.repo, "show", "HEAD:f.txt") == "a\nB-both\nc\nd-agent\n"
        assert GitWorktreeOps.paths_with_conflict_markers(self.repo, ["f.txt"]) == []

    def test_resolver_that_committed_itself_is_refused_and_undone(self) -> None:
        # A rogue resolver: throws the merge away and commits something else.
        _run(self.repo, "reset", "-q", "--hard", "HEAD")
        (self.repo / "f.txt").write_text("unrelated\n")
        _run(self.repo, "commit", "-qam", "resolver commit")
        assert _run(self.repo, "rev-parse", "HEAD").strip() != self.head_before

        assert self._finish() == MergeResult.CONFLICT

        GitWorktreeOps.abort_conflicted_merge(self.repo, "", self.head_before)
        assert _run(self.repo, "rev-parse", "HEAD").strip() == self.head_before
        assert (self.repo / "f.txt").read_text() == "a\nB-user\nc\n"
        assert _run(self.repo, "show", f"{self.branch}:f.txt") == "a\nB-agent\nc\nd-agent\n"

    # 3: markers shorter than git's default of seven were taken for resolved
    # text, and the merge was committed with every one of them in the file.
    @pytest.mark.parametrize(("size", "driver"), [(12, ""), (3, ""), (3, " merge=named")])
    def test_markers_of_a_configured_size_are_detected(self, size: int, driver: str) -> None:
        GitWorktreeOps.abort_conflicted_merge(self.repo, "", self.head_before)
        # A merge driver of the user's: its markers name temporary files, not ``HEAD``.
        _run(
            self.repo, "config", "merge.named.driver", "git merge-file --marker-size=%L %A %O %B",
        )
        # Not committed: git merges by the attributes the working tree has at that time.
        (self.repo / ".gitattributes").write_text(f"f.txt conflict-marker-size={size}{driver}\n")
        assert GitWorktreeOps.begin_conflicted_merge(
            self.repo, self.branch, self.baseline,
        ) == ["f.txt"]
        assert (self.repo / "f.txt").read_text().startswith("a\n" + "<" * size + " ")
        (self.repo / "doc.txt").write_text(">>> prompt\n")
        _run(self.repo, "add", "f.txt", "doc.txt")
        # The markers are as long as git wrote them, whatever the attribute says since
        # (reviews 2026-11-12: a size raised afterwards, in ``.gitattributes`` or in
        # ``info/attributes``, hid them, and the merge was committed with them).
        (self.repo / ".gitattributes").unlink()
        (self.repo / ".git" / "info").mkdir(exist_ok=True)
        (self.repo / ".git" / "info" / "attributes").write_text("* conflict-marker-size=20\n")

        # Each path by its own length: in ``doc.txt`` git wrote none, and three are text.
        assert GitWorktreeOps.paths_with_conflict_markers(
            self.repo, ["doc.txt", "f.txt"],
        ) == ["f.txt"]
        assert GitWorktreeOps.finish_conflicted_merge(
            self.repo, self.branch, ["f.txt"], self.head_before,
        ) == MergeResult.CONFLICT
        # Resolved, a line that only looks like a shorter marker is text.
        (self.repo / "f.txt").write_text("a\n<< both\nc\n")
        _run(self.repo, "add", "f.txt")
        assert GitWorktreeOps.paths_with_conflict_markers(self.repo, ["f.txt"]) == []

    # ``:(odd)`` is long-form pathspec magic (and ``:`` is illegal in NTFS
    # file names); ``[odd]`` is a glob that matches ``o.txt``/``d.txt`` but
    # never the file itself, so both silently miss the file unless the
    # product queries it as a literal pathspec.
    @pytest.mark.parametrize("odd", [
        pytest.param(":(odd).txt", marks=posix_only("':' is illegal in NTFS file names")),
        "[odd].txt",
    ])
    def test_path_with_pathspec_magic_is_checked_literally(self, odd: str) -> None:
        (self.repo / odd).write_text("<<<<<<< HEAD\nx\n=======\ny\n>>>>>>> theirs\n")
        _run(self.repo, "add", "--", f":(literal){odd}")

        assert GitWorktreeOps.paths_with_conflict_markers(self.repo, [odd]) == [odd]
        assert GitWorktreeOps.paths_with_conflict_markers(self.repo, ["f.txt", odd]) == [odd]

    def test_git_failure_reports_every_path_as_unresolved(self) -> None:
        missing = Path(self.tmpdir) / "no-such-repo"
        assert GitWorktreeOps.paths_with_conflict_markers(missing, ["f.txt"]) == ["f.txt"]
        # Nor is a git that cannot start (one argument over the kernel's limit).
        too_long = ["f.txt", "d" * 3_000_000]
        assert GitWorktreeOps.paths_with_conflict_markers(self.repo, too_long) == too_long

    def test_deleted_file_resolution_is_accepted(self) -> None:
        _run(self.repo, "rm", "-q", "f.txt")
        assert self._finish() == MergeResult.SUCCESS
        assert not (self.repo / "f.txt").exists()

    def test_marker_check_with_no_paths_is_empty(self) -> None:
        assert GitWorktreeOps.paths_with_conflict_markers(self.repo, []) == []


class TestAbortConflictedMerge(_ScratchRepo):

    def test_restores_tracked_state_and_keeps_files_git_never_knew(self) -> None:
        """The merge's own files go with the reset; a file nobody staged stays (C10-F8).

        A tree that was clean before the merge used to be swept with
        ``git clean -fd``, which took a file the user's editor saved
        during the resolution for one the resolver left behind."""
        branch, baseline = _conflicting_branch(self.repo, with_baseline=True)
        _run(self.repo, "checkout", "-q", branch)
        (self.repo / "added.txt").write_text("a file the agent added\n")
        _run(self.repo, "add", ".")
        _run(self.repo, "commit", "-qm", "agent adds a file")
        _run(self.repo, "checkout", "-q", "main")
        head = _run(self.repo, "rev-parse", "HEAD").strip()
        assert GitWorktreeOps.begin_conflicted_merge(self.repo, branch, baseline)
        assert (self.repo / "added.txt").exists()
        (self.repo / "notes.txt").write_text("saved by the user's editor\n")

        GitWorktreeOps.abort_conflicted_merge(self.repo, "", head)

        assert GitWorktreeOps.status_porcelain(self.repo) == "?? notes.txt"
        assert (self.repo / "notes.txt").read_text() == "saved by the user's editor\n"
        assert not (self.repo / "added.txt").exists()
        assert _run(self.repo, "rev-parse", "HEAD").strip() == head
        assert (self.repo / "f.txt").read_text() == "a\nB-user\nc\n"
        # The task branch is untouched.
        assert _run(self.repo, "show", f"{branch}:f.txt") == "a\nB-agent\nc\nd-agent\n"

    @pytest.mark.parametrize("staged", [True, False])
    def test_keeps_what_the_user_changed_in_a_file_the_merge_wrote_cleanly(
        self, staged: bool,
    ) -> None:
        """Only the conflict is the resolver's: a cleanly merged file edited since is the user's."""
        branch, baseline = _conflicting_branch(self.repo, with_baseline=True)
        _add_a_file_on(self.repo, branch, "added.txt")
        _add_a_file_on(self.repo, branch, "untouched.txt")
        head = _run(self.repo, "rev-parse", "HEAD").strip()
        assert GitWorktreeOps.begin_conflicted_merge(self.repo, branch, baseline) == ["f.txt"]
        (self.repo / "added.txt").write_text("edited by the user\n")
        if staged:
            _run(self.repo, "add", "added.txt")

        assert GitWorktreeOps.abort_conflicted_merge(self.repo, "", head)

        assert (self.repo / "added.txt").read_text() == "edited by the user\n"
        assert GitWorktreeOps.status_porcelain(self.repo) == (
            "A  added.txt" if staged else "AM added.txt"
        )
        assert (self.repo / "f.txt").read_text() == "a\nB-user\nc\n"
        assert not (self.repo / "untouched.txt").exists()

    def test_keeps_untracked_files_of_a_dirty_tree(self) -> None:
        (self.repo / "mine.txt").write_text("user file\n")
        before = GitWorktreeOps.status_porcelain(self.repo)
        assert before

        GitWorktreeOps.abort_conflicted_merge(self.repo, before, "")

        assert (self.repo / "mine.txt").exists()

    def test_with_no_merge_in_place_a_cherry_pick_of_the_users_goes_on(self) -> None:
        """No merge of its own (refused or applied nothing): the sequence is the user's (P155-1)."""
        branch, _ = _conflicting_branch(self.repo, with_baseline=False)
        head = _run(self.repo, "rev-parse", "HEAD").strip()
        run_process_group(  # conflicts, so it exits nonzero
            ["git", "-C", str(self.repo), "cherry-pick", f"{branch}~1"], 60,
            env={**os.environ, **HERMETIC_GIT},
        )
        assert (self.repo / ".git" / "CHERRY_PICK_HEAD").is_file()

        assert GitWorktreeOps.abort_conflicted_merge(self.repo, "", head)

        assert (self.repo / ".git" / "CHERRY_PICK_HEAD").is_file()
        assert GitWorktreeOps.status_porcelain(self.repo) == "UU f.txt"
