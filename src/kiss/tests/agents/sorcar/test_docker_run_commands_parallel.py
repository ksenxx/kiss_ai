# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``DockerManager.run_commands_parallel`` and the ``_exec`` refactor, on a real container."""

from __future__ import annotations

import json
import threading
import time
import unittest
import uuid

from kiss.agents.sorcar.docker_manager import DockerManager
from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.core.kiss_error import KISSError
from kiss.core.tool_interrupt import (
    ToolCallInterrupted,
    end_tool_call,
    interrupt_tool_call,
    new_tool_call,
    register_tool_call,
    unregister_tool_call,
)
from kiss.tests.agents.sorcar.docker_test_containers import (
    count_processes_script,
    is_docker_available,
)

#: Seconds every wait of these tests is bounded by.
_DEADLINE = 30


def _probe(env: DockerManager, command: str) -> str:
    """The output of *command* run in *env*'s container, outside its stop event.

    The raw exec is bounded by :data:`_DEADLINE` and is not stopped by
    the ``stop_event`` a test sets on *env*; a failed probe fails the test.
    """
    container = env.container
    assert container is not None
    exit_code, output, _dropped = env._exec(container, command, _DEADLINE)
    assert exit_code == 0, output
    return output


def _wait_for_files(env: DockerManager, *paths: str) -> bool:
    """Whether every one of *paths* exists in *env*'s container within :data:`_DEADLINE`."""
    tests = " && ".join(f"[ -e {path} ]" for path in paths)
    deadline = time.monotonic() + _DEADLINE
    while time.monotonic() < deadline:
        if _probe(env, f"{tests} && echo ready || echo waiting").strip() == "ready":
            return True
        time.sleep(0.1)
    return False


def _wait_until_reaped(env: DockerManager, needle_head: str, needle_tail: str) -> bool:
    """Whether no process of *env*'s container matches the needle within :data:`_DEADLINE`."""
    script = count_processes_script(needle_head, needle_tail)
    deadline = time.monotonic() + _DEADLINE
    while time.monotonic() < deadline:
        if int(_probe(env, script).strip()) == 0:
            return True
        time.sleep(0.1)
    return False


def _until_exists(path: str) -> str:
    """A shell loop that waits for *path*, bounded by :data:`_DEADLINE`."""
    return f"for i in $(seq {_DEADLINE * 20}); do [ -e {path} ] && break; sleep 0.05; done"


@unittest.skipUnless(is_docker_available(), "Docker daemon is not running")
class TestDockerRunCommandsParallel(unittest.TestCase):
    """Real ``docker exec`` runs; no mocks."""

    env: DockerManager

    @classmethod
    def setUpClass(cls) -> None:
        cls.env = DockerManager("python:3.11-slim")
        cls.env.open()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.close()

    def test_bash_formats_unchanged(self) -> None:
        self.assertEqual(self.env.Bash("echo hi", "ok").strip(), "hi")
        failed = self.env.Bash("echo boom >&2; exit 3", "fail")
        self.assertIn("boom", failed)
        self.assertIn("[exit code: 3]", failed)
        self.assertEqual(
            self.env.Bash("sleep 60", "slow", timeout_seconds=1),
            "Error: command timed out after 1s",
        )

    def test_report_in_input_order_and_concurrent(self) -> None:
        """The first two commands each wait for the other's marker: they only pass together.

        Run one after the other, the first would wait past its 10 s timeout.
        """
        d = f"/tmp/rendezvous-{uuid.uuid4().hex}"
        _probe(self.env, f"mkdir {d}")
        first = f"touch {d}/1; {_until_exists(f'{d}/2')}; [ -e {d}/2 ] && echo alpha"
        second = f"touch {d}/2; {_until_exists(f'{d}/1')}; [ -e {d}/1 ] && echo beta >&2; exit 3"
        out = self.env.run_commands_parallel(
            json.dumps([first, second, "sleep 600", "true"]), timeout_seconds=10,
        )
        self.assertTrue(
            out.startswith("4 commands: 2 succeeded, 1 failed, 1 timed out."), out,
        )
        self.assertLess(out.index("[1/4] exit 0"), out.index("[2/4] exit 3"))
        self.assertLess(out.index("[2/4] exit 3"), out.index("[3/4] TIMED OUT"))
        self.assertLess(out.index("[3/4] TIMED OUT"), out.index("[4/4] exit 0"))
        self.assertIn(f"$ {first}\nalpha", out)
        self.assertIn("beta", out.splitlines())

    def test_max_workers_serializes(self) -> None:
        """Each command holds one lock directory: a second running at once fails its mkdir."""
        lock = f"/tmp/serial-{uuid.uuid4().hex}"
        held = f"mkdir {lock} && sleep 0.5 && rmdir {lock}"
        out = self.env.run_commands_parallel(json.dumps([held, held]), max_workers=1)
        self.assertTrue(out.startswith("2 commands: 2 succeeded"), out)

    def test_invalid_arguments(self) -> None:
        self.assertTrue(
            self.env.run_commands_parallel("$(cat cmds.json)").startswith(
                "Error: commands must be a JSON array of strings"
            )
        )
        self.assertEqual(
            self.env.run_commands_parallel('["echo x"]', max_workers=-1),
            "Error: max_workers must be 0 or a positive integer, got -1.",
        )

    def test_exec_failure_is_reported_not_raised(self) -> None:
        """A closed container fails every exec; the report carries the error."""
        other = DockerManager("python:3.11-slim")
        other.open()
        container = other.container
        assert container is not None
        other.close()
        exit_code, output, _seconds = other._timed_exec(
            container, "echo x", threading.Event(), 5, 5000,
        )
        self.assertEqual(exit_code, -1)
        self.assertTrue(output.startswith("Error: "), output)
        with self.assertRaises(KISSError):
            other.run_commands_parallel('["echo x"]')

    def test_task_stop_kills_running_and_skips_queued(self) -> None:
        """The Stop lands once both workers run: both die, the queued one never starts."""
        d = f"/tmp/stop-{uuid.uuid4().hex}"
        _probe(self.env, f"mkdir {d}")
        stop = threading.Event()
        ready: list[bool] = []
        stopper = threading.Thread(
            target=_stop_when_ready, args=(stop, ready, self.env, f"{d}/w1", f"{d}/w2"),
            daemon=True,
        )
        commands = [
            f"touch {d}/w1; sleep 611; touch {d}/marker",
            f"touch {d}/w2; sleep 612",
            f"touch {d}/marker",
        ]
        self.env.stop_event = stop
        try:
            stopper.start()
            out = self.env.run_commands_parallel(json.dumps(commands), max_workers=2)
        finally:
            stop.set()
            self.env.stop_event = None
            stopper.join(_DEADLINE + 10)
        self.assertFalse(stopper.is_alive())
        self.assertEqual(ready, [True], "the workers never started")
        self.assertTrue(out.startswith("3 commands: 0 succeeded, 3 failed, 0 timed out."), out)
        self.assertEqual(out.count("Killed: the task was stopped."), 2, out)
        self.assertEqual(out.count("Not started: the task was stopped."), 1, out)
        # The container-side sleeps were reaped, not left running.
        self.assertTrue(_wait_until_reaped(self.env, "sle", "ep 61"))
        self.assertEqual(_probe(self.env, f"ls {d}").split(), ["w1", "w2"])

    def test_tool_panel_interrupt_raises_and_kills(self) -> None:
        """The interrupt lands once both workers run: the call raises and both die."""
        d = f"/tmp/interrupt-{uuid.uuid4().hex}"
        _probe(self.env, f"mkdir {d}")
        outcome: dict[str, object] = {}
        commands = json.dumps(
            [f"touch {d}/w1; sleep 621; touch {d}/marker", f"touch {d}/w2; sleep 622"],
        )
        thread = threading.Thread(
            target=_run_as_tool_call, args=(outcome, self.env, commands), daemon=True,
        )
        thread.start()
        try:
            self.assertTrue(_wait_for_files(self.env, f"{d}/w1", f"{d}/w2"))
        finally:
            assert thread.ident is not None
            interrupted = interrupt_tool_call(thread.ident, "run_commands_parallel")
            thread.join(timeout=_DEADLINE)
        self.assertTrue(interrupted)
        self.assertFalse(thread.is_alive())
        self.assertEqual(outcome, {"interrupted": True})
        self.assertTrue(_wait_until_reaped(self.env, "sle", "ep 62"))
        self.assertEqual(_probe(self.env, f"ls {d}").split(), ["w1", "w2"])

    def test_registered_in_docker_tool_list(self) -> None:
        agent = SorcarAgent("docker-tool-list")
        agent.docker_manager = self.env
        agent._use_web_tools = False
        names = [t.__name__ for t in agent._get_tools()]
        self.assertIn("Bash", names)
        self.assertIn("run_commands_parallel", names)


def _stop_when_ready(
    stop: threading.Event, ready: list[bool], env: DockerManager, *paths: str,
) -> None:
    """Thread body: set *stop* once every one of *paths* exists, noting whether they did."""
    try:
        ready.append(_wait_for_files(env, *paths))
    finally:
        stop.set()


def _run_as_tool_call(outcome: dict[str, object], env: DockerManager, commands: str) -> None:
    """Thread body: run *commands* as a registered tool call, noting how it ended."""
    token = new_tool_call("run_commands_parallel")
    register_tool_call(token)
    try:
        try:
            outcome["result"] = env.run_commands_parallel(commands)
            end_tool_call(token)
        except ToolCallInterrupted:
            outcome["interrupted"] = True
    finally:
        unregister_tool_call(token)


if __name__ == "__main__":
    unittest.main()
