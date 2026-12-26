# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The curl bootstrap must heal a checkout whose install.sh is not a file.

The webapp's Update button falls back to
``scripts/install.sh`` whenever ``findInstallScript()`` returns null —
which is true not only when ``~/.kiss/kiss_ai`` is absent, but also when
the checkout EXISTS and its root ``install.sh`` was deleted locally or a
stray directory took its name.  In those states a clean ``git pull
--ff-only`` is a no-op that restores nothing, and the handover would run
a script that is not there.  The bootstrap must restore ``install.sh``
from git HEAD before handing over.

These tests run the REAL ``scripts/install.sh`` against a throwaway
``$HOME`` whose ``~/.kiss/kiss_ai`` is a clone of a local bare origin (no
network, no mocks), following
``test_bootstrap_legacy_vsix_unbrick.py``.  The final reclone
branch (git restore impossible AND ``install.sh`` still not a file) is
not covered here: it clones the public GitHub repo and therefore cannot
run without network access.
"""

import unittest

from kiss.tests.conftest import posix_only
from kiss.tests.scripts.bootstrap_sandbox import BootstrapSandbox, git

pytestmark = posix_only("runs the real bash bootstrap scripts/install.sh")

# Stand-in for the clone's ./install.sh: records that it ran.
STUB_INSTALL_SH = """#!/bin/bash
echo "ran" >> "$HOME/.kiss/install-ran"
exit 0
"""


class BootstrapRestoresInstallShTest(BootstrapSandbox):
    """scripts/install.sh restores a missing/non-file root install.sh."""

    def setUp(self) -> None:
        super().setUp()
        seed = self.tmp / "seed"
        seed.mkdir()
        git(seed, "init", "-q", "-b", "main", env=self.env)
        (seed / "install.sh").write_text(STUB_INSTALL_SH)
        (seed / "install.sh").chmod(0o755)
        git(seed, "add", "install.sh", env=self.env)
        git(seed, "commit", "-q", "-m", "Release v1", env=self.env)
        git(seed, "push", "-q", str(self.origin), "main", env=self.env)
        self.clone = self._clone()

    def _run_bootstrap_and_assert_healed(self) -> None:
        """Run the real bootstrap; install.sh must be back and have run."""
        result = self._run_bootstrap()
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
        self.assertTrue(
            (self.clone / "install.sh").is_file(),
            f"install.sh was not restored:\n{output}",
        )
        self.assertEqual(
            (self.home / ".kiss" / "install-ran").read_text(),
            "ran\n",
            f"the restored install.sh never ran:\n{output}",
        )

    def test_deleted_install_sh_is_restored_from_head(self) -> None:
        """A locally deleted install.sh is restored and executed.

        ``git pull --ff-only`` succeeds (already at tip) without
        recreating the deleted tracked file; before the fix the
        handover then failed on ``./install.sh: No such file``.
        """
        (self.clone / "install.sh").unlink()
        self._run_bootstrap_and_assert_healed()

    def test_directory_named_install_sh_is_replaced(self) -> None:
        """A stray directory named install.sh is replaced by the script."""
        (self.clone / "install.sh").unlink()
        (self.clone / "install.sh").mkdir()
        (self.clone / "install.sh" / "junk.txt").write_text("junk\n")
        self._run_bootstrap_and_assert_healed()

    def test_a_checkout_git_cannot_heal_is_kept_beside_its_replacement(self) -> None:
        """A local commit removed install.sh: the tree is recloned, never deleted.

        The checkout went before the clone that replaces it had even started:
        a clone that failed left no checkout, and a checkout's local edits,
        commits and stashes were lost either way.
        """
        git(self.clone, "rm", "-q", "install.sh", env=self.env)
        git(self.clone, "commit", "-q", "-m", "local", env=self.env)
        (self.clone / "notes.txt").write_text("local notes\n")
        kiss = self.home / ".kiss"
        # No network: the clone of github.com fails, and nothing changes.
        failed = self._run_bootstrap(env={**self.env, "GIT_ALLOW_PROTOCOL": "file"})
        self.assertNotEqual(failed.returncode, 0, failed.stdout + failed.stderr)
        self.assertEqual((self.clone / "notes.txt").read_text(), "local notes\n")
        self.assertEqual(sorted(p.name for p in kiss.iterdir()), [".update.lock", "kiss_ai"])
        # The clone of github.com comes from the local origin.
        self.env.update({
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": f"url.{self.origin}.insteadOf",
            "GIT_CONFIG_VALUE_0": "https://github.com/ksenxx/kiss_ai.git",
        })
        self._run_bootstrap_and_assert_healed()
        kept = [p for p in kiss.iterdir() if p.name.startswith("kiss_ai.replaced-")]
        self.assertEqual(len(kept), 1)
        self.assertEqual((kept[0] / "notes.txt").read_text(), "local notes\n")


if __name__ == "__main__":
    unittest.main()
