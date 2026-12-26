# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests: git C-quoted paths must be unquoted everywhere.

Even with ``core.quotepath=false``, git C-quotes any path containing a
double-quote, backslash, or control character — in ``diff --git``
headers, ``--name-only`` output, ``ls-files --others`` output, and
``status --porcelain`` output.  Reproduces a real bug: the merge
flow's changed-file listing kept the quoted form of a changed or an
untracked file, a name that does not exist on disk.

No mocks, patches, fakes, or test doubles.  Real git repositories,
real worktrees, real server mixin methods.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from kiss.tests.conftest import posix_only
from kiss.tests.server.worktree_helpers import setup_tab_worktree, worktree_changed_files

# With ``core.quotepath=false`` (which the project sets) git C-quotes only
# names containing ``"``, ``\\`` or control characters; none of those is a
# legal NTFS file-name character, so the fixture cannot exist on Windows.
pytestmark = posix_only("git C-quoted file names are impossible on NTFS")

QUOTED_NAME = 'qu"ote.txt'


class TestWorktreeQuotedPaths(unittest.TestCase):
    """merge_flow worktree queries must survive quoted file names."""

    def setUp(self) -> None:
        self.tab_id = "t-wt-quoted"
        content = "".join(f"line{i}\n" for i in range(1, 31))
        self.server, self.wt_dir = setup_tab_worktree(self, self.tab_id, QUOTED_NAME, content)

    def test_changed_files_lists_real_name(self) -> None:
        """The listing must hold the real (unquoted) names, an untracked file's too."""
        wt_file = Path(self.wt_dir, QUOTED_NAME)
        wt_file.write_text(
            wt_file.read_text().replace("line5\n", "line5-agent\n"),
        )
        Path(self.wt_dir, 'new"file.txt').write_text("x\n")
        changed = worktree_changed_files(self.server, self.tab_id)
        self.assertEqual(changed, ['new"file.txt', QUOTED_NAME])


if __name__ == "__main__":
    unittest.main()
