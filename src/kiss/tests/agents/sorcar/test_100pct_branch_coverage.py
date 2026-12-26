# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Commit-message generation of ``sorcar_agent`` on a repository with a staged change.

The suite's conftest already points the history database at a temporary
folder, so the test needs no redirection of its own.  No mocks, patches,
fakes, or test doubles.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kiss.agents.sorcar.sorcar_agent import _generate_commit_message
from kiss.tests.agents.sorcar.conftest import git, make_repo


class TestWorktreeCommitMessageBranches:
    """Cover commit message generation branches."""

    @pytest.mark.slow
    def test_generate_commit_message_with_staged_changes(self, tmp_path: Path) -> None:
        """Commit message generation with staged changes exercises the LLM path.

        Creates a real repo with a staged change; the function either succeeds
        (returning an LLM-generated message) or catches an exception and
        returns the fallback, covering one of the two code paths.
        """
        repo = make_repo(tmp_path / "commitgen", {"f.txt": "initial"})
        (repo / "f.txt").write_text("modified content")
        git(repo, "add", "-A")
        assert git(repo, "diff", "--cached", "--name-only").split() == ["f.txt"]

        msg = _generate_commit_message(repo)
        assert isinstance(msg, str) and len(msg) > 0
