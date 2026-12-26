# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Verify the root ``conftest.py`` raises ``RLIMIT_NOFILE`` for test sessions.

macOS ships with a default soft file-descriptor limit of 256, which the full
test suite exhausts (many concurrent UDS sockets and subprocesses), surfacing
as ``OSError: [Errno 24] Too many open files`` inside asyncio
``socket.accept``. The root ``conftest.py`` raises the soft limit to at least
4096 at import time so every pytest invocation gets the bigger cap without
relying on a shell-level ``ulimit`` setting. This test pins that behavior.

The same ``conftest.py`` gives a session that inherits ``SIGINT`` ignored
Python's handler back (:class:`TestSigintOfABackgroundSession`).
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import unittest


def _expected_floor(hard: int) -> int:
    """The soft limit the root ``conftest.py`` raises to under the hard cap *hard*.

    4096, or the hard cap itself where that is finite and lower: an
    unprivileged process cannot go above it.
    """
    import resource

    return 4096 if hard == resource.RLIM_INFINITY else min(4096, hard)


class TestRLimitNoFileBump(unittest.TestCase):
    """End-to-end checks for the conftest-level FD soft-limit bump."""

    def test_current_pytest_session_has_at_least_4096_open_files_soft_limit(
        self,
    ) -> None:
        """The currently running pytest process must already have soft >= 4096.

        (Or soft at the hard cap, where that is lower.)  This validates the
        in-process effect of the root ``conftest.py``: by the time any test
        runs, the bump has already executed at module import.
        """
        if sys.platform == "win32":
            self.skipTest("RLIMIT_NOFILE bump is POSIX-only.")
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        self.assertGreaterEqual(
            soft,
            _expected_floor(hard),
            f"Root conftest.py should have raised RLIMIT_NOFILE soft limit to "
            f">= min(4096, hard={hard}) for this pytest session, but it is {soft}.",
        )

    def test_fresh_interpreter_loading_conftest_bumps_low_soft_limit(self) -> None:
        """A fresh Python with macOS-default soft=256 ends up with soft==4096.

        Spawns ``bash -c 'ulimit -Sn 256 && exec python <script>'`` so the
        child starts with the historical macOS default: soft=256 while the
        hard cap stays at the inherited (essentially unlimited) value. The
        child imports the root ``conftest.py`` exactly the way pytest does
        (via ``runpy.run_path``) and then prints its own ``RLIMIT_NOFILE``
        soft limit. We assert the printed value is at least 4096, proving the
        bump is effective end-to-end even when the parent shell has the bad
        default.

        Note: ``ulimit -Sn`` is used (not bare ``ulimit -n``) because the
        latter also lowers the hard cap, which unprivileged processes cannot
        raise back — that simulates a stricter sandbox than the macOS default
        and is not what we want to verify here.  Under a finite hard cap
        below 4096 the child is expected at that cap.
        """
        if sys.platform == "win32":
            self.skipTest("RLIMIT_NOFILE bump is POSIX-only.")
        import resource

        hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
        if hard != resource.RLIM_INFINITY and hard <= 256:
            self.skipTest(f"the hard cap {hard} leaves no room above the soft limit of 256")

        repo_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..")
        )
        conftest_path = os.path.join(repo_root, "conftest.py")
        self.assertTrue(
            os.path.isfile(conftest_path),
            f"Expected root conftest.py at {conftest_path}",
        )

        child_program = textwrap.dedent(
            f"""
            import resource, runpy
            before, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
            # Execute the root conftest.py as a module the same way pytest
            # loads it: top-level statements run, raising RLIMIT_NOFILE.
            runpy.run_path({conftest_path!r}, run_name="conftest")
            after, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
            print(f"BEFORE={{before}} AFTER={{after}}")
            """
        )
        result = subprocess.run(
            ["bash", "-c", 'ulimit -Sn 256 && exec "$0" -c "$1"', sys.executable, child_program],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            cwd=repo_root,
        )

        combined = result.stdout + "\n" + result.stderr
        self.assertEqual(
            result.returncode,
            0,
            f"Child interpreter run failed (rc={result.returncode}).\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}",
        )
        self.assertIn(
            "AFTER=",
            combined,
            f"Did not find AFTER= marker in child output:\n{combined}",
        )
        after_value = int(
            combined.split("AFTER=", 1)[1].split()[0].strip().rstrip(",;")
        )
        self.assertGreaterEqual(
            after_value,
            _expected_floor(hard),
            f"Child interpreter started with ulimit -n 256 but conftest.py "
            f"bump left RLIMIT_NOFILE soft={after_value} "
            f"(expected >= min(4096, hard={hard})). Full output:\n{combined}",
        )
        before_value = int(
            combined.split("BEFORE=", 1)[1].split()[0].strip().rstrip(",;")
        )
        self.assertEqual(
            before_value,
            256,
            f"Child interpreter should have started with soft=256 (set via "
            f"`ulimit -Sn 256`) but reported BEFORE={before_value}. "
            f"Full output:\n{combined}",
        )


class TestSigintOfABackgroundSession(unittest.TestCase):
    """A session that inherits ``SIGINT`` ignored is interrupted by it all the same."""

    def test_session_started_with_sigint_ignored_takes_the_signal_again(self) -> None:
        """A fresh Python that ignores ``SIGINT`` is interrupted by it once it loaded the conftest.

        A shell without job control starts a background job with the
        signal ignored (``pytest ... &`` in a script), and Python leaves
        an ignored signal alone.  The tests of an interrupt then waited
        for one that never came, in the session and in the programs it
        started, which inherit what it has (the full run of 2026-12-13).
        """
        if sys.platform == "win32":
            self.skipTest("A shell's background job ignores SIGINT on POSIX only.")
        repo_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..")
        )
        conftest_path = os.path.join(repo_root, "conftest.py")
        child_program = textwrap.dedent(
            f"""
            import runpy, signal, subprocess, sys
            print(signal.getsignal(signal.SIGINT) == signal.SIG_IGN)
            runpy.run_path({conftest_path!r}, run_name="conftest")
            try:
                signal.raise_signal(signal.SIGINT)
                print("not interrupted")
            except KeyboardInterrupt:
                print("interrupted")
            sys.stdout.flush()
            # A program the session starts.
            started = "import signal; handler = signal.getsignal(signal.SIGINT); "
            started += "print(handler is signal.default_int_handler)"
            subprocess.run([sys.executable, "-c", started], check=True)
            """
        )
        result = subprocess.run(
            ["bash", "-c", 'trap "" INT; exec "$0" -c "$1"', sys.executable, child_program],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            cwd=repo_root,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        said = [line for line in result.stdout.splitlines() if not line.startswith("[conftest]")]
        self.assertEqual(said, ["True", "interrupted", "True"])


if __name__ == "__main__":
    unittest.main()
