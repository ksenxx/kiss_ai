# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The curl bootstrap hands its arguments over to the clone's ``install.sh``.

``curl ... | bash -s -- --dev`` and ``bash scripts/install.sh --dev``
make a developer's install, which keeps the clone ``~/.kiss/kiss_ai``.
Without ``--dev`` the install is a customer's: the clone's ``install.sh``
deletes the clone once the app is installed, unless work would be lost
with it (a stash entry, for one).  Whichever it is, the bootstrap runs
``install.sh`` from the directory it was started in, without the limits
it puts on its own git transfers, ends with the status of ``install.sh``
and then puts back the local edits it stashed to update a clone whose
upstream was rewritten.

These tests run the REAL ``scripts/install.sh`` against a throwaway
``$HOME`` whose ``~/.kiss/kiss_ai`` is a clone of a local bare origin (no
network, no mocks), following ``test_bootstrap_legacy_vsix_unbrick.py``.
"""

import os
import unittest

from kiss.tests.conftest import posix_only
from kiss.tests.scripts.bootstrap_sandbox import BootstrapSandbox, git

pytestmark = posix_only("runs the real bash bootstrap scripts/install.sh")

# Stand-in for the clone's ./install.sh.  It notes how it was run, and
# treats the clone as the real one does: kept by a developer's install,
# deleted by a customer's unless a stash entry would go with it.
STUB_INSTALL_SH = """#!/bin/bash
clone="$(cd "$(dirname "$0")" && pwd)"
{
    for arg in "$@"; do printf 'arg=%s\\n' "$arg"; done
    printf 'limit=%s\\n' "${GIT_HTTP_LOW_SPEED_LIMIT-unset}"
    printf 'time=%s\\n' "${GIT_HTTP_LOW_SPEED_TIME-unset}"
    printf 'cwd=%s\\n' "$(pwd -P)"
} >> "$HOME/.kiss/handover"
for arg in "$@"; do
    [ "$arg" != --dev ] || exit 0
done
[ -n "$(git -C "$clone" stash list)" ] || rm -rf "$clone"
exit 7
"""


class BootstrapHandoverTest(BootstrapSandbox):
    """What scripts/install.sh gives the clone's install.sh, and what it does after it."""

    def setUp(self) -> None:
        super().setUp()
        self.seed = self.tmp / "seed"
        self.seed.mkdir()
        git(self.seed, "init", "-q", "-b", "main", env=self.env)
        (self.seed / "install.sh").write_text(STUB_INSTALL_SH)
        (self.seed / "install.sh").chmod(0o755)
        (self.seed / "data.txt").write_text("released\n")
        git(self.seed, "add", "install.sh", "data.txt", env=self.env)
        git(self.seed, "commit", "-q", "-m", "Release v1", env=self.env)
        git(self.seed, "push", "-q", str(self.origin), "main", env=self.env)
        self.clone = self._clone()
        # What the stand-in notes of a run without arguments.
        self.plain = ["limit=unset", "time=unset", f"cwd={os.path.realpath(self.tmp)}"]

    def _handed_over(self) -> list[str]:
        """Return what the stand-in noted of the runs since the last call, line by line."""
        noted = self.home / ".kiss" / "handover"
        lines = noted.read_text().splitlines()
        noted.unlink()
        return lines

    def test_the_arguments_reach_install_sh_as_they_were_given(self) -> None:
        """Each argument arrives whole, in the caller's directory, and ``--dev`` keeps the clone."""
        result = self._run_bootstrap(args=["--dev", "two words"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self._handed_over(), ["arg=--dev", "arg=two words", *self.plain])
        self.assertTrue((self.clone / "install.sh").is_file())

    def test_the_arguments_reach_install_sh_from_a_piped_script(self) -> None:
        """``curl ... | bash -s -- --dev`` is a developer's install too."""
        result = self._run_bootstrap(args=["--dev"], piped=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self._handed_over(), ["arg=--dev", *self.plain])
        self.assertTrue((self.clone / "install.sh").is_file())

    def test_a_clone_that_the_install_deleted_is_cloned_again_by_the_next_run(self) -> None:
        """A customer's install ends the bootstrap with its status, clone or no clone."""
        # The clone of github.com comes from the local origin.
        self.env.update({
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": f"url.{self.origin}.insteadOf",
            "GIT_CONFIG_VALUE_0": "https://github.com/ksenxx/kiss_ai.git",
        })
        for _ in range(2):
            result = self._run_bootstrap()
            output = result.stdout + result.stderr
            self.assertEqual(result.returncode, 7, output)
            self.assertNotIn("stash", output)
            self.assertEqual(self._handed_over(), self.plain, output)
            self.assertFalse(self.clone.exists(), output)

    def test_stashed_edits_come_back_into_the_clone_that_the_install_kept(self) -> None:
        """A rewritten upstream and a local edit: the edit is in the updated tree, in no stash."""
        (self.clone / "data.txt").write_text("my local edit\n")
        git(self.seed, "checkout", "-q", "--orphan", "rewrite", env=self.env)
        (self.seed / "more.txt").write_text("new in v2\n")
        git(self.seed, "add", "install.sh", "data.txt", "more.txt", env=self.env)
        git(self.seed, "commit", "-q", "-m", "Release v2", env=self.env)
        git(self.seed, "push", "-q", "--force", str(self.origin), "rewrite:main", env=self.env)

        result = self._run_bootstrap()
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 7, output)
        self.assertEqual(self._handed_over(), self.plain, output)
        self.assertEqual(
            git(self.clone, "rev-parse", "HEAD", env=self.env),
            git(self.origin, "rev-parse", "main", env=self.env),
            output,
        )
        self.assertEqual((self.clone / "data.txt").read_text(), "my local edit\n", output)
        self.assertEqual(git(self.clone, "stash", "list", env=self.env), "", output)


if __name__ == "__main__":
    unittest.main()
