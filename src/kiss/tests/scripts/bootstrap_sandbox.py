# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A throwaway ``$HOME`` for the tests that run the real ``scripts/install.sh``.

The bootstrap tests run the script against a sandbox whose
``~/.kiss/kiss_ai`` is a clone of a local bare origin (no network, no
mocks).  :class:`BootstrapSandbox` makes the home, its environment and
the empty origin; a test's ``setUp`` seeds the origin with its releases
and then calls :meth:`BootstrapSandbox._clone`.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT = REPO_ROOT / "scripts" / "install.sh"


def git(repo: Path, *args: str, env: dict[str, str]) -> str:
    """Run git in *repo* with the sandbox env, returning stripped stdout."""
    result = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
         "-C", str(repo), *args],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return result.stdout.strip()


class BootstrapSandbox(unittest.TestCase):
    """A sandbox ``$HOME`` (``self.home``, ``self.env``) and a bare origin (``self.origin``)."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss-bootstrap-"))
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.env = {
            **{
                k: v
                for k, v in os.environ.items()
                if k not in ("KISS_HOME", "KISS_UPDATE_LOCK_HELD")
            },
            "HOME": str(self.home),
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        self.origin = self.tmp / "origin.git"
        subprocess.run(
            ["git", "init", "--bare", "-q", "-b", "main", str(self.origin)],
            check=True, capture_output=True, env=self.env, timeout=120,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _clone(self) -> Path:
        """Clone the origin as the sandbox's ``~/.kiss/kiss_ai`` and return its path."""
        (self.home / ".kiss").mkdir()
        clone = self.home / ".kiss" / "kiss_ai"
        subprocess.run(
            ["git", "clone", "-q", str(self.origin), str(clone)],
            check=True, capture_output=True, env=self.env, timeout=120,
        )
        return clone

    def _run_bootstrap(
        self, env: dict[str, str] | None = None, args: Sequence[str] = (), piped: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        """Run the real scripts/install.sh in the sandbox HOME (with *env* if given).

        Args:
            env: The environment of the run, instead of the sandbox's.
            args: The arguments of the script.
            piped: Whether bash reads the script from a pipe, as in
                ``curl ... | bash -s -- <args>``, instead of from its file.
        """
        return subprocess.run(
            ["bash", "-s", "--", *args] if piped else ["bash", str(SCRIPT), *args],
            cwd=self.tmp,
            env=self.env if env is None else env,
            input=SCRIPT.read_text() if piped else None,
            stdin=None if piped else subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
        )
