# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: worktree changed-file listing must survive a rename.

Reproduces a real bug in ``_MergeFlowMixin._get_worktree_changed_files``:
the ``git diff --name-only`` invocations did not pass ``--no-renames``,
so when the agent renamed a tracked file inside its worktree
(``git mv old.txt new.txt`` plus an edit), git's rename detection
collapsed the change into a single entry for the NEW path.  The OLD
path — which merging the worktree branch will DELETE from the user's
main tree — was silently missing from the changed-file listing.

No mocks, patches, fakes, or test doubles. Real git repository, real
``ChatSorcarAgent`` worktree, real server mixin methods.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from kiss.tests.server.conftest import run_git_checked
from kiss.tests.server.worktree_helpers import setup_tab_worktree, worktree_changed_files


class TestWorktreeRenameChangedFiles(unittest.TestCase):
    """Renamed files must appear (old and new path) in the changed-file listing."""

    def setUp(self) -> None:
        self.tab_id = "t-wt-rename"
        content = "".join(f"line{i}\n" for i in range(1, 31))
        self.server, self.wt_dir = setup_tab_worktree(self, self.tab_id, "old.txt", content)

    def test_renamed_file_lists_old_and_new_paths(self) -> None:
        """git mv + edit in the worktree must report BOTH paths as changed."""
        run_git_checked(self.wt_dir, "mv", "old.txt", "new.txt")
        new_path = Path(self.wt_dir, "new.txt")
        new_path.write_text(
            new_path.read_text().replace("line5\n", "line5-agent\n"),
        )

        changed = worktree_changed_files(self.server, self.tab_id)
        self.assertIn(
            "new.txt", changed,
            f"new path missing from changed files: {changed}",
        )
        self.assertIn(
            "old.txt", changed,
            "rename hid the old path's deletion from the changed files: "
            f"{changed}",
        )


if __name__ == "__main__":
    unittest.main()
