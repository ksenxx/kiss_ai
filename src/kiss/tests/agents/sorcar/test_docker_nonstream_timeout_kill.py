# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Real-container regression: a timed-out docker ``Bash`` kills its command.

:meth:`DockerManager.Bash` once left a timed-out command running in the
container forever when no ``stream_callback`` was installed (only the
streaming variant killed it).  There is a single exec engine now, so
these tests pin the plain (no callback) call; the exec-startup latency
cases live in ``test_audit1015_sorcar_tools_docker_stream_start_bounded``
and cover both forms of the call.

These tests drive a real container through the real docker daemon; no
mocks, patches or doubles.
"""

import time
import unittest

from kiss.agents.sorcar.docker_manager import DockerManager
from kiss.tests.agents.sorcar.docker_test_containers import (
    is_docker_available,
    wait_until_no_process,
)


@unittest.skipUnless(is_docker_available(), "Docker daemon is not running")
class TestNonStreamingTimeoutKillsCommand(unittest.TestCase):
    """A timed-out command run without a stream callback dies in the container."""

    env: DockerManager

    @classmethod
    def setUpClass(cls) -> None:
        cls.env = DockerManager("python:3.11-slim")
        cls.env.open()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.close()

    def test_timeout_does_not_leave_the_command_running(self) -> None:
        """The hung command's process tree is killed on timeout."""
        start = time.monotonic()
        # Ten seconds leave a loaded machine's exec time to start and print the marker
        # that proves the command ran before it was killed.
        result = self.env.Bash("echo started; sleep 53", "hang", timeout_seconds=10)
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 25)
        self.assertIn("timed out", result)
        self.assertIn("started", result, "the command never started")
        # The kill is reaped asynchronously: poll until the process is gone.
        self.assertEqual(
            wait_until_no_process(self.env, "sle", "ep 53"), "0", "the timed-out command survived",
        )

    def test_output_and_exit_code_still_reported(self) -> None:
        """The rewritten exec path keeps output and exit-code parity."""
        self.assertEqual(self.env.Bash("echo hello", "small"), "hello\n")
        result = self.env.Bash("echo boom >&2; exit 3", "fail")
        self.assertIn("boom", result)
        self.assertIn("[exit code: 3]", result)


if __name__ == "__main__":
    unittest.main()
