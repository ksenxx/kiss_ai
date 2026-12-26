# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A Stop must end a running docker ``Bash`` promptly and kill its exec.

Audit 2026-10-12 (sorcar-tools).  ``DockerManager._bash_streaming`` (the
path production uses: ``relentless_agent`` installs a ``stream_callback``
whenever a printer exists) waited on its output queue with a single
``get(timeout=<whole deadline>)``: one blocking C call for the entire
command timeout.  An injected ``ToolCallInterrupted`` (tool-panel Stop) or
``KeyboardInterrupt`` (task Stop) only lands at a bytecode boundary, so a
``sleep 600`` with the default 900 s timeout ignored the Stop for 600 s.
When the injection finally landed, neither docker path killed the
container-side process, so ``bash -c "sleep 20; touch marker"`` went on to
create the marker after the tool had reported itself interrupted.

Every test drives a real container through the real daemon; the Stop is
delivered through the real :mod:`kiss.core.tool_interrupt` machinery, and
only once the command is seen running in the container: a Stop that
lands before the exec has started interrupts nothing.
"""

from __future__ import annotations

import threading
import time
import unittest

from kiss.agents.sorcar.docker_manager import DockerManager
from kiss.core.tool_interrupt import (
    ToolCallInterrupted,
    end_tool_call,
    interrupt_tool_call,
    new_tool_call,
    register_tool_call,
    unregister_tool_call,
)
from kiss.tests.agents.sorcar.docker_test_containers import (
    IMAGE,
    count_processes_script,
    is_docker_available,
)


def _count_sleeps_script(seconds: int) -> str:
    """Return a shell script printing how many processes have the whole argv ``sleep <seconds>``.

    Unlike :func:`count_processes_script` it does not count a shell
    whose command line merely contains the text.
    """
    return (
        "count=0\n"
        "for d in /proc/[0-9]*; do\n"
        # ``2>`` before ``<``: a process gone since the glob listed it prints no error line.
        '  args=$(tr "\\0" " " 2>/dev/null < "$d/cmdline")\n'
        f'  if [ "$args" = "sleep {seconds} " ]; then count=$((count + 1)); fi\n'
        "done\n"
        "echo $count"
    )


@unittest.skipUnless(is_docker_available(), "Docker daemon is not running")
class TestDockerBashStop(unittest.TestCase):
    """Real ``docker exec`` runs; no mocks."""

    env: DockerManager

    @classmethod
    def setUpClass(cls) -> None:
        cls.env = DockerManager(IMAGE)
        cls.env.open()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.close()

    def tearDown(self) -> None:
        self.env.stream_callback = None
        self.env.stop_event = None

    def _run_slow_bash(self, seconds: int, marker: str, outcome: dict[str, object]) -> None:
        """Worker body: run ``sleep <seconds>; touch <marker>`` as a tool call; note how it ends."""
        token = new_tool_call("Bash")
        register_tool_call(token)
        try:
            try:
                outcome["result"] = self.env.Bash(
                    f"sleep {seconds}; touch {marker}",
                    "slow",
                    timeout_seconds=60,
                )
                end_tool_call(token)
            except ToolCallInterrupted:
                outcome["interrupted"] = True
        finally:
            unregister_tool_call(token)

    def _wait_for_processes(self, seconds: int, running: bool) -> None:
        """Poll the container until ``sleep <seconds>`` runs in it, or nothing of the command does.

        Running is the ``sleep`` process itself, counted by its whole
        argv: the shell that is about to start it has the text in its
        command line too.  Gone is that shell as well, so there every
        command line with the text counts.  Only a number is a count:
        an error text of the counting call is polled past and reported
        at the deadline.  Each test sleeps for a number of seconds of
        its own, so a command a previous test left behind is not taken
        for this one's.
        """
        if running:
            script = _count_sleeps_script(seconds)
        else:
            script = count_processes_script("sle", f"ep {seconds}")
        deadline = time.monotonic() + 30
        output = ""
        while time.monotonic() < deadline:
            output = self.env.Bash(script, "count processes").strip()
            count = output.rpartition("\n")[2]
            if count.isdigit() and (int(count) > 0) == running:
                return
            time.sleep(0.2)
        self.fail(f"{output!r} counting sleep {seconds}, running expected: {running}")

    def _stopped_bash(
        self, seconds: int, marker: str, stop: threading.Event | None = None,
    ) -> tuple[dict[str, object], float]:
        """Run ``sleep <seconds>; touch <marker>`` and Stop it once it runs in the container.

        The Stop is *stop*, the task's stop event, when given, and an
        interrupt of the worker's tool call otherwise.  The worker is
        joined whatever happens, for longer than the command takes by
        itself, so it never shares the class container with the next
        test.

        Returns:
            The outcome dict (``{"interrupted": True}`` for an
            interrupted tool call, the result text of a stopped task)
            and the seconds ``Bash`` took to return after the Stop.
        """
        outcome: dict[str, object] = {}
        self.env.stop_event = stop
        worker = threading.Thread(
            target=self._run_slow_bash, args=(seconds, marker, outcome), daemon=True,
        )
        worker.start()
        try:
            self._wait_for_processes(seconds, running=True)
            stopped_at = time.monotonic()
            if stop is not None:
                stop.set()
            else:
                assert worker.ident is not None
                self.assertTrue(interrupt_tool_call(worker.ident, "Bash"))
        finally:
            worker.join(timeout=30)
            self.env.stop_event = None  # the checks that follow run in the same container
        elapsed = time.monotonic() - stopped_at
        self.assertFalse(worker.is_alive(), "Bash ignored the Stop for 30 s")
        return outcome, elapsed

    def _assert_killed(self, seconds: int, marker: str) -> None:
        """The Stop killed ``bash -c "sleep <seconds>; touch ..."`` in the container.

        Not just abandoned: a shell that outlived its ``sleep`` goes on
        to ``touch`` before it ends, so the marker is looked for once
        nothing of the command runs any more.
        """
        self._wait_for_processes(seconds, running=False)
        self.assertIn("No such file", self.env.Bash(f"ls {marker}", "check"))

    def test_streaming_bash_stops_promptly_and_kills_exec(self) -> None:
        streamed: list[str] = []
        self.env.stream_callback = streamed.append
        outcome, elapsed = self._stopped_bash(20, "/tmp/stream-stop-marker")
        self.assertEqual(outcome, {"interrupted": True})
        self.assertLess(elapsed, 10, elapsed)
        self._assert_killed(20, "/tmp/stream-stop-marker")

    def test_non_streaming_bash_stops_promptly_and_kills_exec(self) -> None:
        outcome, elapsed = self._stopped_bash(21, "/tmp/plain-stop-marker")
        self.assertEqual(outcome, {"interrupted": True})
        self.assertLess(elapsed, 10, elapsed)
        self._assert_killed(21, "/tmp/plain-stop-marker")

    def test_streaming_bash_honours_task_stop_event(self) -> None:
        streamed: list[str] = []
        self.env.stream_callback = streamed.append
        outcome, elapsed = self._stopped_bash(22, "/tmp/event-stop-marker", threading.Event())
        self.assertLess(elapsed, 10, elapsed)
        self.assertIn("Killed: the task was stopped.", str(outcome.get("result")))
        self._assert_killed(22, "/tmp/event-stop-marker")

    def test_non_streaming_bash_honours_task_stop_event(self) -> None:
        outcome, elapsed = self._stopped_bash(23, "/tmp/event-stop-marker2", threading.Event())
        self.assertLess(elapsed, 10, elapsed)
        self.assertIn("Killed: the task was stopped.", str(outcome.get("result")))
        self._assert_killed(23, "/tmp/event-stop-marker2")


if __name__ == "__main__":
    unittest.main()
