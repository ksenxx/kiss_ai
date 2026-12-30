# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for ``UsefulTools.run_commands_parallel``.

The tool runs shell commands concurrently in threads with no LLM
sub-agent, so a test split (``uv run pytest`` per split) costs no
tokens.  Every test runs real shells; no mocks.

Branch not covered: the ``except Exception`` in ``_run_one_command``
(``_bash_streaming`` raising) — ``_spawn`` falls back rather than
raising on a vanished work_dir, so it needs a fault injection.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
import threading
import time
from pathlib import Path

import pytest

from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.agents.sorcar.useful_tools import UsefulTools
from kiss.core.processes import pid_alive, run_process_group
from kiss.core.tool_interrupt import (
    ToolCallInterrupted,
    end_tool_call,
    interrupt_tool_call,
    new_tool_call,
    register_tool_call,
    unregister_tool_call,
)
from kiss.tests.conftest import IS_WINDOWS

# Git bash prints MSYS paths (``/tmp/...``) for ``pwd``; ``-W`` asks for the
# Windows spelling so the output can be compared with ``Path``.  A killed
# shell reports a signal on POSIX; ``taskkill /F`` only yields exit code 1.
_PWD = "pwd -W" if IS_WINDOWS else "pwd"
_KILLED = "exit 1" if IS_WINDOWS else "killed by signal 9"
# A shell's own OS pid: under Git bash ``$$`` is the MSYS pid, which
# ``/proc/<pid>/winpid`` maps to the Windows one.
_OWN_PID = "$(cat /proc/$$/winpid)" if IS_WINDOWS else "$$"


def _await_in_shell(condition: str, then: str = "true") -> str:
    """Return shell that runs *then* once *condition* holds, polling for ~30 s, else exits 1."""
    return (
        f"for _ in $(seq 600); do if {condition}; then {then}; exit 0; fi; sleep 0.05; done;"
        " exit 1"
    )


def _wait_for(*paths: Path, seconds: float = 30.0) -> bool:
    """Return whether every one of *paths* exists within *seconds*."""
    deadline = time.monotonic() + seconds
    while not all(path.exists() for path in paths):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    return True


def _survivors(pids: list[int], seconds: float = 10.0) -> list[int]:
    """Return those of *pids* still running (not gone, not a zombie) after *seconds*."""
    deadline = time.monotonic() + seconds
    while (alive := [pid for pid in pids if _is_running(pid)]) and time.monotonic() < deadline:
        time.sleep(0.02)
    return alive


def _is_running(pid: int) -> bool:
    """Return whether OS process *pid* exists and, where ``/proc`` tells, is no zombie."""
    if not pid_alive(pid):
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:  # no /proc (macOS, Windows): pid_alive's answer stands
        return True
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def _stop_when_ready(stop: threading.Event, ready: list[bool], *paths: Path) -> None:
    """Thread body: set *stop* once every one of *paths* exists, noting whether they did."""
    try:
        ready.append(_wait_for(*paths))
    finally:
        stop.set()


class TestReport:
    """The report lists every command, in order, with its exit status."""

    def test_mixed_outcomes_in_input_order(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        out = tools.run_commands_parallel(
            '["echo alpha", "echo beta >&2; exit 3", "sleep 5", "echo gamma"]',
            timeout_seconds=1,
        )
        lines = out.splitlines()
        assert lines[0] == "4 commands: 2 succeeded, 1 failed, 1 timed out."
        assert out.index("[1/4] exit 0") < out.index("[2/4] exit 3")
        assert out.index("[2/4] exit 3") < out.index("[3/4] TIMED OUT after")
        assert out.index("[3/4] TIMED OUT") < out.index("[4/4] exit 0")
        assert "$ echo alpha\nalpha" in out
        assert "$ echo beta >&2; exit 3\nbeta" in out
        assert "$ sleep 5\n(no output)" in out

    def test_commands_run_in_the_work_dir_with_kiss_workdir(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        out = tools.run_commands_parallel(f'["{_PWD}", "echo $KISS_WORKDIR"]')
        printed = re.findall(r"^\$ .*\n(.*)$", out, re.M)
        assert len(printed) == 2, out
        real = Path(os.path.realpath(tmp_path))
        assert all(Path(line).resolve() == real for line in printed), out

    def test_output_truncated_per_command(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        out = tools.run_commands_parallel(
            '["seq 1 5000", "echo short"]', max_output_chars=300,
        )
        assert "truncated" in out
        assert "1\n2\n3" in out and "4999\n5000" in out
        assert "$ echo short\nshort" in out

    def test_bash_formats_are_unchanged(self, tmp_path: Path) -> None:
        """The shared engine refactor must not change ``Bash``'s outputs."""
        tools = UsefulTools(work_dir=str(tmp_path))
        assert tools.Bash("echo hi", "ok") == "hi\n"
        assert tools.Bash("echo hi; exit 2", "fail") == "Error (exit code 2):\nhi\n"
        assert tools.Bash("exit 4", "silent fail") == "Error (exit code 4):"
        assert (
            tools.Bash("sleep 5", "slow", timeout_seconds=0.5)
            == "Error: Command execution timeout"
        )


class TestArguments:
    """Invalid arguments are refused with an actionable ``Error:`` string."""

    def test_shell_substitution_is_rejected(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        out = tools.run_commands_parallel("$(cat ./tmp/cmds.json)")
        assert out.startswith("Error: commands must be a JSON array of strings")
        assert "Shell substitutions are not expanded" in out

    def test_non_array_and_empty_rejected(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        assert "got a JSON dict" in tools.run_commands_parallel('{"a": 1}')
        assert "empty array" in tools.run_commands_parallel("[]")
        assert "non-empty strings" in tools.run_commands_parallel('["ls", ""]')

    def test_negative_max_workers_rejected(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        out = tools.run_commands_parallel('["echo x"]', max_workers=-2)
        assert out == "Error: max_workers must be 0 or a positive integer, got -2."


class TestConcurrency:
    """``max_workers`` bounds concurrency; ``0`` runs everything at once."""

    def test_all_at_once_by_default(self, tmp_path: Path) -> None:
        """Each command waits for all four to have started: only a four-wide pool ends them."""
        tools = UsefulTools(work_dir=str(tmp_path))
        names = [f"w{i}" for i in range(4)]
        all_started = " && ".join(f"[ -e {name} ]" for name in names)
        commands = [f"touch {name}; {_await_in_shell(all_started)}" for name in names]
        out = tools.run_commands_parallel(json.dumps(commands))
        assert out.startswith("4 commands: 4 succeeded, 0 failed, 0 timed out."), out

    def test_max_workers_serializes(self, tmp_path: Path) -> None:
        """The second command starts only after the first has ended."""
        tools = UsefulTools(work_dir=str(tmp_path))
        out = tools.run_commands_parallel(
            '["sleep 0.3; touch first-done", "[ -e first-done ]"]', max_workers=1,
        )
        assert out.startswith("2 commands: 2 succeeded"), out


class TestWorktreeGuard:
    """A command naming the parent repo of a live worktree is refused, per command."""

    def test_parent_repo_path_refused_others_run(self, tmp_path: Path) -> None:
        repo = Path(os.path.realpath(tmp_path)) / "repo"
        wt = repo / ".kiss-worktrees" / "kiss_wt-live"
        wt.mkdir(parents=True)
        (repo / "f.txt").write_text("main content\n")
        tools = UsefulTools(work_dir=str(wt))
        target = shlex.quote(f"{repo.as_posix()}/f.txt")
        out = tools.run_commands_parallel(
            json.dumps([f"echo hi > {target}", "echo inside-worktree"])
        )
        assert out.startswith("2 commands: 1 succeeded, 1 failed, 0 timed out.")
        assert "[1/2] exit -1" in out
        assert "parent-repo path" in out
        assert "$ echo inside-worktree\ninside-worktree" in out
        assert (repo / "f.txt").read_text() == "main content\n"


class TestSleepGuard:
    """A long foreground sleep is refused per command, as in ``Bash``."""

    def test_long_sleep_refused_without_running_others_run(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        out = tools.run_commands_parallel(
            '["sleep 60; touch ran", "echo quick"]', timeout_seconds=5
        )
        assert out.startswith("2 commands: 1 succeeded, 1 failed, 0 timed out.")
        assert "[1/2] exit -1" in out
        assert "REFUSED: the Bash call did NOT run: a foreground sleep of 60s" in out
        assert "$ echo quick\nquick" in out
        assert not (tmp_path / "ran").exists()

    def test_too_deep_command_refused_per_command_others_run(self, tmp_path: Path) -> None:
        """A command nested past what the guards read is refused on its own line."""
        tools = UsefulTools(work_dir=str(tmp_path))
        too_deep = "( " * 101 + "touch ran" + " )" * 101
        out = tools.run_commands_parallel(f'["{too_deep}", "echo quick"]', timeout_seconds=5)
        assert out.startswith("2 commands: 1 succeeded, 1 failed, 0 timed out.")
        assert "[1/2] exit -1" in out
        assert "REFUSED: the command did not run: it nests groups or expansions" in out
        assert "$ echo quick\nquick" in out
        assert not (tmp_path / "ran").exists()


class TestStop:
    """The task's Stop and the tool panel's Stop both kill every running command."""

    def test_task_stop_event_kills_all_commands(self, tmp_path: Path) -> None:
        """The Stop lands once both commands run: both are killed."""
        stop = threading.Event()
        tools = UsefulTools(stop_event=stop, work_dir=str(tmp_path))
        ready: list[bool] = []
        stopper = threading.Thread(
            target=_stop_when_ready, args=(stop, ready, tmp_path / "w1", tmp_path / "w2"),
            daemon=True,
        )
        stopper.start()
        try:
            out = tools.run_commands_parallel('["touch w1; sleep 30", "touch w2; sleep 30"]')
        finally:
            stop.set()
            stopper.join(40)
        assert ready == [True], "the commands never started"
        assert out.startswith("2 commands: 0 succeeded, 2 failed, 0 timed out."), out
        assert out.count(_KILLED) == 2, out

    def test_task_stop_does_not_start_queued_commands(self, tmp_path: Path) -> None:
        """The Stop lands once the first command runs: the queued two never start."""
        stop = threading.Event()
        tools = UsefulTools(stop_event=stop, work_dir=str(tmp_path))
        marker = tmp_path / "queued-ran"
        ready: list[bool] = []
        stopper = threading.Thread(
            target=_stop_when_ready, args=(stop, ready, tmp_path / "w1"), daemon=True,
        )
        stopper.start()
        try:
            out = tools.run_commands_parallel(
                '["touch w1; sleep 30", "touch queued-ran", "touch queued-ran"]',
                max_workers=1,
            )
        finally:
            stop.set()
            stopper.join(40)
        assert ready == [True], "the first command never started"
        assert out.startswith("3 commands: 0 succeeded, 3 failed, 0 timed out."), out
        assert out.count(_KILLED) == 1, out
        assert out.count("Not started: the task was stopped.") == 2, out
        assert not marker.exists()

    @pytest.mark.parametrize("panel", [False, True], ids=["task-stop", "tool-panel-stop"])
    def test_a_command_its_worker_takes_after_a_stop_is_not_started(
        self, tmp_path: Path, panel: bool,
    ) -> None:
        """A queued command is not started by the worker that frees up right after a stop.

        The workers learned of a stop from the submitting thread, which looked
        once per 0.2 s slice of its wait: the first command, ended within the
        slice the stop fell in, freed its worker, which ran the queued one.
        """
        stop = threading.Event()
        tools = UsefulTools(stop_event=stop, work_dir=str(tmp_path))
        flag, ack, marker = (tmp_path / name for name in ("flag", "ack", "queued-ran"))
        first = f"touch flag; {_await_in_shell('[ -e ack ]')}"
        outcome: list[object] = []
        thread = threading.Thread(
            target=_run_as_tool_call,
            args=(tools, json.dumps([first, "touch queued-ran"]), outcome, 1), daemon=True,
        )
        thread.start()
        try:
            assert _wait_for(flag), "the first command never started"
            assert thread.ident is not None
            if panel:
                assert interrupt_tool_call(thread.ident, "run_commands_parallel") is True
            else:
                stop.set()
        finally:
            ack.touch()  # the first command ends now: its worker takes the queued one
            thread.join(timeout=30)
        assert not thread.is_alive()
        assert not marker.exists()
        if panel:
            assert [type(one) for one in outcome] == [ToolCallInterrupted]
        else:
            assert str(outcome[0]).count("Not started: the task was stopped.") == 1, outcome

    def test_tool_panel_interrupt_raises_and_kills(self, tmp_path: Path) -> None:
        """The interrupt lands once both commands run: the call raises and both shells die."""
        tools = UsefulTools(work_dir=str(tmp_path))
        # Each shell records its PID (atomically: the file appears complete)
        # and, left to run out its 30 s, records that before it exits.
        commands = json.dumps([
            f"echo {_OWN_PID} > {name}.tmp && mv {name}.tmp {name}; sleep 30; touch expired-{name}"
            for name in ("w1", "w2")
        ])
        outcome: list[object] = []
        thread = threading.Thread(
            target=_run_as_tool_call, args=(tools, commands, outcome, 0), daemon=True,
        )
        thread.start()
        pids: list[int] = []
        try:
            assert _wait_for(tmp_path / "w1", tmp_path / "w2"), "the commands never started"
            pids = [int((tmp_path / name).read_text()) for name in ("w1", "w2")]
        finally:
            assert thread.ident is not None
            interrupted = interrupt_tool_call(thread.ident, "run_commands_parallel")
            thread.join(timeout=30)
        survivors = _survivors(pids)
        for pid in survivors:
            os.kill(pid, 9)
        assert interrupted is True
        assert not thread.is_alive()
        assert [type(one) for one in outcome] == [ToolCallInterrupted], outcome
        assert not survivors, f"shells outlived the interrupt: {survivors}"
        # A shell that ran out its 30 s is gone as well, but no interrupt killed it.
        expired = sorted(path.name for path in tmp_path.glob("expired-*"))
        assert not expired, f"shells ended on their own, not by the interrupt: {expired}"


def _run_as_tool_call(
    tools: UsefulTools, commands: str, outcome: list[object], max_workers: int,
) -> None:
    """Thread body: run *commands* as a registered tool call; note what it gives."""
    token = new_tool_call("run_commands_parallel")
    register_tool_call(token)
    try:
        outcome.append(
            tools.run_commands_parallel(commands, max_workers=max_workers, timeout_seconds=60)
        )
        end_tool_call(token)
    except ToolCallInterrupted as stopped:
        outcome.append(stopped)
    finally:
        unregister_tool_call(token)


# One case of the test below, run in a fresh interpreter: a worker it strands
# would otherwise hang this process's exit, which joins executor workers for good.
_STRANDED_CASE = """
import concurrent.futures, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
from kiss.agents.sorcar.useful_tools import UsefulTools, run_commands_pool
from kiss.tests.lock_injection import stop_as_it_takes_its_lock, stranded_threads

under = {
    "submit": (threading.Thread.start, ThreadPoolExecutor.submit),
    "wait-slice": (concurrent.futures.wait, run_commands_pool),
}[sys.argv[1]]
tools = UsefulTools(work_dir=sys.argv[2])
raised = []

def run():
    sys.setprofile(stop_as_it_takes_its_lock(threading.Event.wait, *under))
    try:
        tools.run_commands_parallel('["sleep 30"]')
    except BaseException as exc:
        raised.append(type(exc).__name__)
    finally:
        sys.setprofile(None)

before = threading.enumerate()
thread = threading.Thread(target=run, daemon=True)
thread.start()
thread.join(20)
print(raised, thread.is_alive(), len(stranded_threads(before)), flush=True)
os._exit(0)
"""


@pytest.mark.parametrize("case", ["submit", "wait-slice"])
def test_a_stop_as_the_pool_takes_a_lock_strands_no_worker(tmp_path: Path, case: str) -> None:
    """The server's Stop landing where the pool or its wait has taken a lock strands no worker.

    ``submit`` starts a worker and waits for it to come up, and the wait
    for the commands waits on an event the last worker sets: each enters
    a ``threading.Condition``, whose lock stays held when the Stop is
    raised as ``__enter__`` returns (gh-74174).  The worker then blocked
    on that lock for good, coming up or reporting its command's end.
    """
    done = run_process_group(
        [sys.executable, "-c", _STRANDED_CASE, case, str(tmp_path)], timeout=90,
    )
    assert done.stdout.splitlines()[-1:] == ["['KeyboardInterrupt'] False 0"], (
        done.stdout + done.stderr
    )


class TestRegistration:
    """The tool is offered to the model next to ``Bash``."""

    def test_tool_in_sorcar_tool_list(self, tmp_path: Path) -> None:
        agent = SorcarAgent("tool-list")
        agent.work_dir = str(tmp_path)
        agent._use_web_tools = False
        names = [t.__name__ for t in agent._get_tools()]
        assert "Bash" in names
        assert "run_commands_parallel" in names
        assert names.index("Bash") < names.index("run_commands_parallel")


class TestParallelHookScope:
    """Inner shell commands of ``run_commands_parallel`` pass the agent's Bash hook."""

    @staticmethod
    def _agent_with_parallel_tool(tmp_path: Path):
        from kiss.core.kiss_agent import KISSAgent

        agent = KISSAgent("parallel-hook-boundary-test")
        agent.model = None  # type: ignore[assignment]  # no LLM is called
        ut = UsefulTools(work_dir=str(tmp_path))
        agent._add_functions([ut.run_commands_parallel, ut.Bash])
        return agent

    def test_inner_commands_consult_bash_hook(self, tmp_path: Path) -> None:
        from kiss.core.tool_verdict import ALLOW, parallel_bash_veto, refuse

        agent = self._agent_with_parallel_tool(tmp_path)
        seen: list[tuple[str, dict]] = []

        def hook(name: str, args: dict):
            seen.append((name, args))
            if name == "Bash" and "blocked_cmd" in str(args.get("command", "")):
                return refuse("scope policy refused Bash")
            return ALLOW

        agent.tool_call_hook = hook
        blocked = tmp_path / "blocked_cmd"
        allowed = tmp_path / "allowed_cmd"
        out = agent._guarded_execute_tool({
            "name": "run_commands_parallel",
            "arguments": {
                "commands": json.dumps(
                    [f"touch {blocked.as_posix()}", f"touch {allowed.as_posix()}"]
                ),
                "description": "touch two files",
            },
        })
        assert parallel_bash_veto.get() is None
        assert any(n == "Bash" and "blocked_cmd" in str(a.get("command")) for n, a in seen)
        assert not blocked.exists(), out
        assert allowed.exists(), out

    def test_inner_hooks_run_sequentially_on_caller_thread_and_keep_notes(
        self, tmp_path: Path,
    ) -> None:
        import threading
        import time

        from kiss.core.tool_verdict import ALLOW, allow_with_note

        agent = self._agent_with_parallel_tool(tmp_path)
        caller_thread = threading.get_ident()
        lock = threading.Lock()
        active = 0
        max_active = 0
        thread_ids: set[int] = set()

        def hook(name: str, args: dict):
            nonlocal active, max_active
            if name != "Bash":
                return ALLOW
            with lock:
                active += 1
                max_active = max(max_active, active)
                thread_ids.add(threading.get_ident())
            time.sleep(0.02)
            with lock:
                active -= 1
            if "with-note" in str(args.get("command", "")):
                return allow_with_note("\n[NOTE: reviewed inner command]")
            return ALLOW

        agent.tool_call_hook = hook
        out = agent._guarded_execute_tool({
            "name": "run_commands_parallel",
            "arguments": {
                "commands": json.dumps(
                    [f"echo with-note-{i}" for i in range(6)]
                ),
                "description": "run six noted commands",
            },
        })[1]
        assert max_active == 1, f"inner Bash hooks overlapped: max_active={max_active}"
        assert thread_ids == {caller_thread}, (thread_ids, caller_thread)
        assert out.count("[NOTE: reviewed inner command]") == 6, out

    def test_inner_end_run_stops_remaining_commands_and_ends_outer_run(
        self, tmp_path: Path,
    ) -> None:
        from kiss.core.tool_verdict import ALLOW, end_run

        agent = self._agent_with_parallel_tool(tmp_path)

        def hook(name: str, args: dict):
            if name == "Bash" and "cmd_two" in str(args.get("command", "")):
                return end_run("FINAL_INNER_END_RUN_RESULT", success=False)
            return ALLOW

        agent.tool_call_hook = hook
        m1, m2, m3 = (tmp_path / name for name in ("m1", "cmd_two_marker", "m3"))
        _, response, blocked = agent._guarded_execute_tool({
            "name": "run_commands_parallel",
            "arguments": {
                "commands": json.dumps([
                    f"touch {m1.as_posix()}",
                    f"touch {m2.as_posix()} && echo cmd_two",
                    f"touch {m3.as_posix()}",
                ]),
                "description": "touch three markers",
            },
        })
        assert blocked is not None and blocked.ends_run, (response, blocked)
        assert "FINAL_INNER_END_RUN_RESULT" in response
        assert m2.exists() is False and m3.exists() is False

    # Not driven here: _store_parallel_end_run's ``not turn.closed.is_set()`` False branch
    # needs another thread to close the turn between the inner veto and lock acquisition
    # (or a closed turn to run its tool, which _guarded_execute_tool refuses up front).

    def test_end_run_veto_without_end_callback_still_stops_remaining(self, tmp_path: Path) -> None:
        from kiss.agents.sorcar.useful_tools import UsefulTools
        from kiss.core.tool_verdict import (
            ALLOW,
            end_run,
            parallel_bash_end_run,
            parallel_bash_veto,
        )

        ut = UsefulTools(work_dir=str(tmp_path))
        m1, m2, m3 = (tmp_path / name for name in ("m1", "second_cmd", "m3"))

        def veto(command: str):
            if "second_cmd" in command:
                return end_run("stop without callback", success=False)
            return ALLOW

        assert parallel_bash_end_run.get() is None
        token = parallel_bash_veto.set(veto)
        try:
            response = ut.run_commands_parallel(
                commands=json.dumps([
                    f"touch {m1.as_posix()}",
                    f"touch {m2.as_posix()} && echo second_cmd",
                    f"touch {m3.as_posix()}",
                ]),
                description="three markers",
            )
        finally:
            parallel_bash_veto.reset(token)
        assert m1.exists() is True
        assert m2.exists() is False and m3.exists() is False, response

    def test_end_run_veto_with_native_turn_locks_and_records(self, tmp_path: Path) -> None:
        from kiss.core.kiss_agent import NativeTurn
        from kiss.core.tool_verdict import ALLOW, end_run

        agent = self._agent_with_parallel_tool(tmp_path)
        turn = NativeTurn(agent.printer)
        m2, m3 = tmp_path / "m2", tmp_path / "m3"

        def hook(name: str, args: dict):
            if name == "Bash" and "stop_inner" in str(args.get("command", "")):
                return end_run("native turn inner stop", success=False)
            return ALLOW

        agent.tool_call_hook = hook
        _, response, blocked = agent._guarded_execute_tool(
            {
                "name": "run_commands_parallel",
                "arguments": {
                    "commands": json.dumps(["echo stop_inner", f"touch {m2}", f"touch {m3}"]),
                    "description": "stop inside native turn",
                },
            },
            turn=turn,
        )
        assert m2.exists() is False and m3.exists() is False, response
        ended = (blocked is not None and blocked.ends_run) or (
            agent._redirect_ended is not None and agent._redirect_ended.ends_run
        )
        assert ended, (response, blocked, agent._redirect_ended)
