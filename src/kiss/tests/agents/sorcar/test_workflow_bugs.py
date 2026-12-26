# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``stash_pop`` keeps the staged/unstaged split of the user's changes.

It used plain ``git stash pop`` without ``--index``, so the changes the
user had carefully staged came back unstaged after the auto-stash ->
merge -> auto-pop cycle.  Real git repository; no mocks, patches, fakes,
or test doubles.
"""

from __future__ import annotations

from pathlib import Path

from kiss.agents.sorcar.git_worktree import GitWorktreeOps
from kiss.tests.agents.sorcar.conftest import git, make_repo


def test_stash_pop_preserves_index(tmp_path: Path) -> None:
    """After stash -> pop, exactly ``f.txt`` is staged and exactly ``g.txt`` is not."""
    repo = make_repo(tmp_path / "repo", {"f.txt": "line1\n", "g.txt": "line1\n"})
    (repo / "f.txt").write_text("line1\nline2\n")
    git(repo, "add", "f.txt")
    (repo / "g.txt").write_text("line1\nline3\n")

    assert GitWorktreeOps.stash_if_dirty(repo)
    assert git(repo, "status", "--porcelain") == ""
    assert GitWorktreeOps.stash_pop(repo)

    assert git(repo, "diff", "--cached", "--name-only") == "f.txt\n"
    assert git(repo, "diff", "--name-only") == "g.txt\n"
    assert git(repo, "show", ":f.txt") == "line1\nline2\n"
    assert git(repo, "show", ":g.txt") == "line1\n"
    assert (repo / "f.txt").read_text() == "line1\nline2\n"
    assert (repo / "g.txt").read_text() == "line1\nline3\n"
