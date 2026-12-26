# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Real-container regression: the docker Bash exec startup is bounded.

Audit 2026-10-15 (sorcar-tools).  ``DockerManager`` once ran two
separate ``Bash`` engines, and the one used with an installed
``stream_callback`` called ``exec_create`` and ``exec_start`` on the
task thread *before* its deadline started: a daemon that stalled there
blocked ``Bash`` past its timeout, and a start delayed past the
deadline ran the command after ``Bash`` had returned.  There is one
engine now (``_exec``; the callback is just its ``on_text``), so these
tests, run with a callback installed, pin the committed-start guard and
the reaper for every ``Bash`` call.  The latency shim (:class:`_HeldExecCall`)
sits in front of the real ``exec_create`` / ``exec_start``; the exec,
container and daemon are real.
"""

import threading
import time
import unittest
from typing import Any, cast

from kiss.agents.sorcar.docker_manager import _KILL_WAIT_S, DockerManager
from kiss.tests.agents.sorcar.docker_test_containers import (
    count_processes_script,
    is_docker_available,
    wait_until_no_process,
)

#: The longest a held call waits for its release, and a test for a held call's end.
_HELD_S = 60.0


class _HeldExecCall:
    """Holds the ``exec_create`` or the ``exec_start`` of one command's exec until released.

    Sits in front of the real docker-py calls of *api*, which it makes
    unchanged.  Only the exec whose command contains *needle* is held:
    the probes and kill sweeps of this and of earlier commands (a reaper
    outlives its ``Bash`` call) pass straight through.  A test sees the
    held call arrive (:attr:`entered`), lets it go ahead
    (:attr:`release`) and sees the real call come back
    (:attr:`returned`), instead of guessing each from the clock.
    """

    def __init__(self, api: Any, needle: str, held: str) -> None:
        """Install the shims; *held* is ``"exec_create"`` or ``"exec_start"``."""
        self.entered = threading.Event()
        self.release = threading.Event()
        self.returned = threading.Event()
        self.exec_id = ""  # the command's exec, once its real create has answered
        self.worker: threading.Thread | None = None  # the thread that made the held call
        self._api, self._needle, self._held = api, needle, held
        self._real_create, self._real_start = api.exec_create, api.exec_start
        api.exec_create, api.exec_start = self._exec_create, self._exec_start

    def settle(self) -> None:
        """Let the held call go, wait for the thread that made it and take the shims out."""
        self.release.set()
        if self.worker is not None:
            self.worker.join(_HELD_S)
        del self._api.exec_create, self._api.exec_start

    def _hold(self) -> None:
        self.worker = threading.current_thread()
        self.entered.set()
        self.release.wait(_HELD_S)  # the test's cleanup releases it at the latest

    def _exec_create(self, container: Any, cmd: Any, *args: Any, **kwargs: Any) -> Any:
        mine = self._needle in str(cmd)
        if mine and self._held == "exec_create":
            self._hold()
        try:
            resp = self._real_create(container, cmd, *args, **kwargs)
            if mine:
                self.exec_id = resp["Id"]
            return resp
        finally:
            if mine and self._held == "exec_create":
                self.returned.set()

    def _exec_start(self, exec_id: str, *args: Any, **kwargs: Any) -> Any:
        mine = exec_id == self.exec_id and self._held == "exec_start"
        if mine:
            self._hold()
        try:
            return self._real_start(exec_id, *args, **kwargs)
        finally:
            if mine:
                self.returned.set()


def _wait_until_exec_finished(api: Any, exec_id: str) -> None:
    """Poll ``exec_inspect`` until *exec_id* has had a pid and is no longer running."""
    deadline = time.monotonic() + 30
    info: dict[str, Any] = {}
    while time.monotonic() < deadline:
        info = api.exec_inspect(exec_id)
        if info.get("Pid") and not info.get("Running"):
            return
        time.sleep(0.2)
    raise AssertionError(f"the exec did not start and end: {info}")


@unittest.skipUnless(is_docker_available(), "Docker daemon is not running")
class TestStreamingStartBounded(unittest.TestCase):
    """``Bash`` honours its timeout during exec startup."""

    env: DockerManager

    @classmethod
    def setUpClass(cls) -> None:
        cls.env = DockerManager("python:3.11-slim")
        cls.env.open()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.close()

    def setUp(self) -> None:
        self.streamed: list[str] = []
        self.stop = threading.Event()
        self.env.stream_callback = self.streamed.append

    def tearDown(self) -> None:
        self.env.stream_callback = None

    def _stop_once_output_arrives(self, text: str) -> None:
        """Stream callback that records *text* and fires the task Stop."""
        self.streamed.append(text)
        self.stop.set()

    def _wait_until_no_process(self, needle_head: str, needle_tail: str) -> None:
        """Fail unless no process of the container matches the needle within 20 s."""
        count = wait_until_no_process(self.env, needle_head, needle_tail)
        self.assertEqual(count, "0", "command still running in the container")

    def _timed_out_bash_under(self, held: _HeldExecCall, command: str, bound: float) -> None:
        """Run *command* past its 1 s deadline while *held* holds its exec; then let the call go.

        ``Bash`` must return within *bound* seconds, timed out, while the
        held call has not come back.  On return here the real call has
        answered and the worker that made it has ended, so what the
        container runs next is the exec's final state, not a sample
        taken before the daemon was asked.
        """
        self.addCleanup(held.settle)
        start = time.monotonic()
        result = self.env.Bash(command, "hang", timeout_seconds=1)
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, bound)
        self.assertIn("timed out", result)
        self.assertTrue(held.entered.is_set())
        self.assertFalse(held.returned.is_set())  # returned under a call still held
        held.release.set()
        self.assertTrue(held.returned.wait(_HELD_S), "the held call did not come back")
        assert held.worker is not None
        held.worker.join(_HELD_S)
        self.assertFalse(held.worker.is_alive(), "the exec's worker did not end")

    def _assert_no_process(self, needle_head: str, needle_tail: str) -> None:
        """One count, not a poll: the exec's fate is known when this is asked."""
        count = self.env.Bash(
            count_processes_script(needle_head, needle_tail), "count leftover processes",
        )
        self.assertEqual(count.strip().splitlines()[-1], "0")

    def test_timeout_while_exec_create_is_delayed_never_runs_command(self) -> None:
        """A delayed ``exec_create`` neither blocks past the deadline nor runs the command."""
        api = cast(Any, self.env.client.api)
        held = _HeldExecCall(api, "sleep 71", "exec_create")
        self._timed_out_bash_under(held, "sleep 71", 3)
        # The create answered after the cancellation: its worker must not have started it.
        info = api.exec_inspect(held.exec_id)
        self.assertFalse(info["Pid"] or info["Running"], info)
        self._assert_no_process("sle", "ep 71")

    def test_timeout_while_exec_start_is_delayed_still_kills_command(self) -> None:
        """A start delayed past the deadline is killed by the reaper once it exists.

        The timeout path may legitimately take the 1 s deadline plus up
        to ``_KILL_WAIT_S`` for the reaper's first sweep, so the bound
        on ``Bash`` is that plus a margin; the start is held until
        ``Bash`` has returned, so a blocked start shows as a held call
        that came back first.
        """
        api = cast(Any, self.env.client.api)
        held = _HeldExecCall(api, "sleep 73", "exec_start")
        self._timed_out_bash_under(held, "sleep 73", 1 + _KILL_WAIT_S + 1)
        # Only now does the container-side process start: the reaper must see it and kill it.
        _wait_until_exec_finished(api, held.exec_id)
        self._assert_no_process("sle", "ep 73")

    def test_output_streams_and_stop_keeps_partial_output(self) -> None:
        """Output reaches the callback live; a task Stop returns what was printed."""
        result = self.env.Bash("echo one; echo two >&2", "small")
        self.assertEqual(result.strip().split(), ["one", "two"])  # stdout, then stderr
        # The live callbacks follow the daemon's frame order, which does
        # not keep stdout ahead of stderr; only the final result does.
        self.assertEqual(sorted("".join(self.streamed).split()), ["one", "two"])

        # The Stop is armed by the first streamed chunk, not by a timer:
        # on a busy daemon the exec may not have started 1 s in, and a
        # Stop landing before ``early`` is printed is a different test.
        self.env.stop_event = self.stop
        self.env.stream_callback = self._stop_once_output_arrives
        try:
            result = self.env.Bash("echo early; sleep 20", "slow", timeout_seconds=60)
        finally:
            self.env.stop_event = None
        self.assertIn("early", result)
        self.assertIn("Killed: the task was stopped.", result)
        self.assertIn("[exit code: -1]", result)
        self._wait_until_no_process("sle", "ep 20")


if __name__ == "__main__":
    unittest.main()
