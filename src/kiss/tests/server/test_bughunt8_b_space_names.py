# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt 8 (group B): filenames with leading/trailing spaces are
mangled by over-eager whitespace stripping.

The merge flow's changed-file listing stripped whitespace from git's
output: ``line.strip()`` on every ``git ls-files --others`` line and
``output.strip()`` on the whole ``git diff --name-only`` output.  A
file whose name begins or ends with a space (legal on every POSIX
filesystem, and NOT C-quoted by git: space is a printable character)
was therefore listed under a name that does not exist on disk.

No mocks, patches, fakes, or test doubles: real git repositories, a
real ``ChatSorcarAgent`` worktree, real server mixin methods.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from kiss.tests.conftest import IS_WINDOWS
from kiss.tests.server.worktree_helpers import setup_tab_worktree, worktree_changed_files


class TestWorktreeLeadingSpaceChangedFiles(unittest.TestCase):
    """Worktree changed-file listing must keep leading spaces in names."""

    def setUp(self) -> None:
        self.tab_id = "t-wt-space"
        self.server, self.wt_dir = setup_tab_worktree(
            self, self.tab_id, " lead.txt", "line1\nline2\n",
        )

    def test_changed_files_keep_leading_space(self) -> None:
        """An edited `` lead.txt`` and new untracked files must be listed
        under their exact on-disk paths, not strip()-mangled ones.

        Win32 silently strips trailing spaces when creating a file
        (``"trail "`` lands on disk as ``trail``), so only the
        leading-space names can be verified on Windows.
        """
        target = Path(self.wt_dir, " lead.txt")
        target.write_text("line1\nline2-agent\n")
        untracked = [" new.txt"] if IS_WINDOWS else [" new.txt", "trail "]
        for name in untracked:
            Path(self.wt_dir, name).write_text("agent\n")

        changed = worktree_changed_files(self.server, self.tab_id)
        self.assertEqual(changed, sorted([" lead.txt", *untracked]))


if __name__ == "__main__":
    unittest.main()
