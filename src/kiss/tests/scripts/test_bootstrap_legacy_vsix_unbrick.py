# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The curl bootstrap must un-brick clones left over from the VS Code era.

Releases up to 2026.10 used to ship a packaged VS Code extension as a tracked
``src/kiss/agents/vscode/kiss-sorcar.vsix``, and installers of that era left
clones in three states that brick ``scripts/install.sh``'s diverged-pull
recovery: a stale locally rebuilt copy, a ``git update-index
--skip-worktree`` pin on it, or unmerged index stages from a failed stash
pop.  A pin is the worst: ``git checkout HEAD -- <vsix>`` silently fails
(``pathspec ... did not match``), ``git status --porcelain`` is EMPTY (the
pin hides the dirt) so nothing is stashed, and ``git reset --hard
@{upstream}`` fails with "Entry ... not uptodate" -- the clone never
reaches the release that removed the extension.

The curl one-liner (``curl .../scripts/install.sh | bash``) is the
advertised recovery path for exactly such clones, so the fresh bootstrap
clears the pin and restores HEAD's bytes before stashing, and both steps
are no-ops on a clone whose HEAD has no vsix.  These tests run the REAL
``scripts/install.sh`` against a throwaway ``$HOME`` whose
``~/.kiss/kiss_ai`` is a clone of a local bare origin (no network, no
mocks) at a vsix-tracking "v1" release, and publish a "v2" release that
drops the vsix -- the transition every old clone goes through once.
"""

import subprocess
import unittest
from pathlib import Path

from kiss.tests.conftest import posix_only
from kiss.tests.scripts.bootstrap_sandbox import BootstrapSandbox, git

pytestmark = posix_only("runs the real bash bootstrap scripts/install.sh")
VSIX_REL = "src/kiss/agents/vscode/kiss-sorcar.vsix"
RELEASE_V1 = b"released-vsix-bytes-v1"
STALE = b"stale-locally-rebuilt-vsix-bytes"

# Stand-in for the clone's ./install.sh: records which release ran it.
STUB_INSTALL_SH = """#!/bin/bash
echo "{tag}" >> "$HOME/.kiss/install-ran"
exit 0
"""


class BootstrapUnbricksVsixTest(BootstrapSandbox):
    """scripts/install.sh recovers clones an old installer left bricked."""

    def setUp(self) -> None:
        super().setUp()
        self.seed = self.tmp / "seed"
        (self.seed / Path(VSIX_REL).parent).mkdir(parents=True)
        git(self.seed, "init", "-q", "-b", "main", env=self.env)
        (self.seed / ".gitignore").write_text("*.vsix\n")
        (self.seed / "install.sh").write_text(STUB_INSTALL_SH.format(tag="v1"))
        (self.seed / "install.sh").chmod(0o755)
        (self.seed / VSIX_REL).write_bytes(RELEASE_V1)
        git(self.seed, "add", ".gitignore", "install.sh", env=self.env)
        git(self.seed, "add", "-f", VSIX_REL, env=self.env)
        git(self.seed, "commit", "-q", "-m", "Release v1", env=self.env)
        git(self.seed, "push", "-q", str(self.origin), "main", env=self.env)
        self.clone = self._clone()

    def _push_release_v2(self) -> None:
        """Publish release v2: the vsix is gone, install.sh has a new stub tag."""
        (self.seed / "install.sh").write_text(STUB_INSTALL_SH.format(tag="v2"))
        git(self.seed, "add", "install.sh", env=self.env)
        git(self.seed, "rm", "-q", "--", VSIX_REL, env=self.env)
        git(self.seed, "commit", "-q", "-m", "Release v2", env=self.env)
        git(self.seed, "push", "-q", str(self.origin), "main", env=self.env)

    def _assert_updated_to_v2(
        self, result: subprocess.CompletedProcess[str]
    ) -> None:
        """The clone is at origin's v2 tip, clean, and ran v2's install.sh."""
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
        self.assertEqual(
            git(self.clone, "rev-parse", "HEAD", env=self.env),
            git(self.origin, "rev-parse", "main", env=self.env),
            f"clone is not at origin's tip — the bootstrap did not "
            f"update:\n{output}",
        )
        # A copy may linger on disk as an ignored file (``*.vsix``); what
        # matters is that git no longer tracks it and the tree is clean.
        self.assertEqual(
            git(self.clone, "status", "--porcelain", env=self.env), "",
        )
        self.assertEqual(
            git(self.clone, "ls-files", "-v", "--", VSIX_REL, env=self.env), "",
            "the vsix is still in the index after the release that removed it",
        )
        self.assertEqual(
            (self.home / ".kiss" / "install-ran").read_text(),
            "v2\n",
            "the bootstrap handed over to the OLD install.sh — the "
            "update never happened",
        )

    def test_skip_worktree_pinned_stale_vsix_is_unbricked(self) -> None:
        """A clone whose VSIX an old installer pinned must still update.

        Reproduces the bricked state for real: stale rebuilt bytes on
        disk, hidden from git by ``update-index --skip-worktree`` (what
        an ancient installer did to silence the dirty file).  Upstream
        then publishes v2.  Without the fix the recovery's checkout,
        stash and reset ALL fail and the old v1 install.sh runs.
        """
        (self.clone / VSIX_REL).write_bytes(STALE)
        git(self.clone, "update-index", "--skip-worktree", "--", VSIX_REL,
            env=self.env)
        self._push_release_v2()

        self._assert_updated_to_v2(self._run_bootstrap())

    def test_unmerged_vsix_stages_are_unbricked(self) -> None:
        """A clone with UU stages from an old installer's stash pop updates.

        Reproduces the legacy conflicted-pop state for real: the stale
        rebuild is stashed (what the old update flow did), v2 is pulled,
        and the pop conflicts — leaving unmerged stages that make ``git
        pull`` and ``git stash push`` fail.  The recovery's ``git
        checkout HEAD -- <vsix>`` must drop the stages so the reset (a
        no-op here, already at tip) and the v2 handover happen.  Then a
        v3 push must update again through the normal fast-forward path.
        """
        (self.clone / VSIX_REL).write_bytes(STALE)
        git(self.clone, "stash", "push", "-q", "--include-untracked",
            "-m", "install.sh auto-stash", env=self.env)
        self._push_release_v2()
        git(self.clone, "pull", "-q", "--ff-only", env=self.env)
        pop = subprocess.run(
            ["git", "-C", str(self.clone), "stash", "pop"],
            env=self.env, capture_output=True, text=True,
        )
        self.assertNotEqual(pop.returncode, 0, "expected the pop to conflict")
        self.assertNotEqual(
            git(self.clone, "ls-files", "-u", env=self.env), "",
            "expected unmerged VSIX stages",
        )

        result = self._run_bootstrap()
        self._assert_updated_to_v2(result)
        self.assertEqual(
            git(self.clone, "ls-files", "-u", env=self.env), "",
            "unmerged stages survived the bootstrap",
        )


if __name__ == "__main__":
    unittest.main()
