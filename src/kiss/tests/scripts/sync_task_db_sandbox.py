# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The sandbox the ``scripts/sync-task-db.sh`` suites run the real script in."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from kiss.tests.scripts.ssh_stand_in import FAKE_SSH, install_program

SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "sync-task-db.sh"
# The python3 a computer comes with.  A Mac's is Apple's, whose SQLite does not create
# the ``-wal`` file through which a read-only connection reads a WAL database.
SYSTEM_PYTHON3 = "/usr/bin/python3"
# Prints the version of the SQLite an interpreter has, as ``3 27 0``.
_SQLITE_VERSION = "import sqlite3; print(*sqlite3.sqlite_version_info)"


def no_system_python3() -> str:
    """Tell why :data:`SYSTEM_PYTHON3` cannot run the sync scripts on this computer.

    Returns:
        What is missing, as the reason of a skipped test: no such interpreter,
        one that does not run, or one whose SQLite is older than the scripts
        need.  Empty when it can run them.
    """
    try:
        found = subprocess.run(
            [SYSTEM_PYTHON3, "-c", _SQLITE_VERSION], capture_output=True, text=True, timeout=60
        )
    except OSError as error:
        return f"this computer comes with no python3: {error}"
    if found.returncode != 0:
        return f"{SYSTEM_PYTHON3} does not run: {found.stderr.strip()}"
    if tuple(map(int, found.stdout.split())) < (3, 27):
        return f"{SYSTEM_PYTHON3} has SQLite {found.stdout.strip()}: the script needs 3.27"
    return ""


class SyncTaskDbSandbox(unittest.TestCase):
    """A laptop and a server home under one temporary directory, with stand-in programs.

    The ``ssh`` on the sandbox ``PATH`` is :data:`FAKE_SSH`: it runs the "remote"
    half locally with ``HOME`` set to ``$REMOTE_HOME``.  The directory is removed
    when the test ends, even when ``setUp`` fails part way.
    """

    def setUp(self) -> None:
        """Build the laptop's ``.kiss``, the server's home and the sandbox ``PATH``."""
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        root = Path(self.tmp)
        self.local_kiss = root / "laptop" / ".kiss"
        self.remote_home = root / "server"
        self.remote_kiss = self.remote_home / ".kiss"
        self.remote_kiss.mkdir(parents=True)
        self.local_kiss.mkdir(parents=True)
        bindir = root / "bin"
        bindir.mkdir()
        install_program(bindir, "ssh", FAKE_SSH)
        # The fake ssh runs the "remote" half locally, and changing HOME does
        # not give it a private systemd: without this stand-in the tests
        # would stop and start the developer's own kiss-web service.
        self.systemctl_log = root / "systemctl.log"
        log = shlex.quote(str(self.systemctl_log))
        install_program(bindir, "systemctl", f'#!/bin/bash\necho "$@" >> {log}\nexit 0\n')
        # The script's own scratch directory too, so that a test which makes
        # its cleanup fail (a failing ``rm``) leaves nothing outside the sandbox.
        scratch = root / "tmp"
        scratch.mkdir()
        self.env = dict(os.environ)
        self.env["PATH"] = f"{bindir}:{self.env['PATH']}"
        self.env["KISS_HOME"] = str(self.local_kiss)
        self.env["REMOTE_HOME"] = str(self.remote_home)
        self.env["TMPDIR"] = str(scratch)

    def _use_system_python3(self) -> None:
        """Have the script run :data:`SYSTEM_PYTHON3`, here and "on the server", or skip the test.

        The script runs the first ``python3`` of ``PATH``, which is the one the
        developer has first: the suites cover the computer's own this way
        however pytest was started.
        """
        missing = no_system_python3()
        if missing:
            self.skipTest(missing)
        install_program(
            Path(self.tmp) / "bin", "python3", f'#!/bin/sh\nexec {SYSTEM_PYTHON3} "$@"\n'
        )

    def _sync(self, *args: str) -> subprocess.CompletedProcess[str]:
        """Run the real script with *args* against the sandbox remote ``user@example.com``."""
        return subprocess.run(
            ["bash", str(SCRIPT), "user@example.com", *args],
            env=self.env,
            capture_output=True,
            text=True,
            timeout=300,
        )
