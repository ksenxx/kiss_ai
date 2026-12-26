# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""``ExecBridge.Bash(until=...)`` polls the remote environment inside one call.

The bridge's ``Bash`` re-runs a command every ``poll_seconds`` until its
output matches the regex or the deadline passes, as the Docker tool does,
so a bridged trial waits for a file or a log line in one turn.  A real
bridge server (``ExecBridgeServer``) serves a local environment whose
commands run with ``sh`` in a temporary directory; no mocks.

The status of a failed or killed command is whole in the result under
any ``max_output_chars``: it was cut with the output, and a failed
command then read as one that passed (audit 2026-11-12, B4).

The agent's ``Bash`` over a bridge spends a long ``sleep`` on a running
job only where the environment's shell would run the system's sleep
(``ExecBridge.sleep_probe``): it took every leading ``sleep N`` for the
system's (S16/F3, as it still was over a bridge).
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import time
from pathlib import Path
from typing import Any, cast

import pytest

from kiss.agents.seas.coding.gate_readers import bash_exit_code
from kiss.agents.sorcar.exec_bridge import ExecBridge
from kiss.agents.sorcar.useful_tools import SLEEP_PROBE
from kiss.tests.agents.seas.test_coding_sea_evidence_gate import LocalEnvironment, _StopWhen
from kiss.tests.agents.sorcar.test_docker_parity_2026_10_31 import FAKE_SLEEP, _Harness
from kiss.tests.agents.sorcar.test_exec_bridge_edit_guards_wave2 import (  # noqa: F401
    bridged,
    local_shell,
    serving,
)


class _Sandbox(LocalEnvironment):
    """A local environment whose shells run :attr:`setup` first, as a sandbox's image may.

    Asked which ``sleep`` its shell runs, it leaves the file ``asked`` in its directory first.
    """

    setup = ""

    async def exec(self, command: str, timeout_sec: int | None = None, **_: Any) -> Any:
        if SLEEP_PROBE in command:
            Path(self.cwd, "asked").touch()
        return await super().exec(self.setup + command, timeout_sec)


@local_shell
def test_bash_until_polls_the_environment_in_one_call(
    bridged: tuple[Path, ExecBridge],  # noqa: F811 — pytest fixture
) -> None:
    """A match on a later run returns at once; no match returns at the deadline; bad input is
    refused."""
    workdir, bridge = bridged
    # The first run makes the flag and the second prints it: the match is on run 2 exactly.
    poll = "if [ -e flag ]; then echo READY; else touch flag; fi; echo checked"
    t0 = time.monotonic()
    result = bridge.Bash(poll, "wait for the flag", timeout_seconds=30, until="^READY$",
                         poll_seconds=1)
    assert time.monotonic() - t0 < 20, result
    assert re.fullmatch(r"READY\nchecked\n\n\[until '\^READY\$': matched on run 2 after "
                        r"\d+\.\d s\]", result), result
    # Each run leaves a line in ``runs``: the verdict counts the runs the environment saw.
    t0 = time.monotonic()
    result = bridge.Bash("echo run >> runs; echo nothing; exit 2", "wait in vain",
                         timeout_seconds=3, until="NEVER", poll_seconds=1)
    assert 2 <= time.monotonic() - t0 < 20, result
    assert result.startswith("nothing\n") and "[exit code: 2]" in result
    runs = len((workdir / "runs").read_text().splitlines())
    assert re.search(rf"\[until 'NEVER': not matched after {runs} runs and \d+\.\d s of the 3 s "
                     r"timeout_seconds\]$", result), result
    # Not compiled: an open group, a repeat count too large, groups nested too deep (the
    # last two raised OverflowError and RecursionError out of the tool).  Nothing is run.
    for bad in ("(", "a{5000000000}", "(" * 900 + ")" * 900):
        assert bridge.Bash("touch ran", "bad regex", until=bad).startswith(
            "Error: until is not a valid regular expression: ")
    assert not (workdir / "ran").exists()
    assert bridge.Bash("echo plain", "plain") == "plain\n"


@local_shell
def test_the_status_of_a_command_survives_any_output_budget(
    bridged: tuple[Path, ExecBridge],  # noqa: F811 — pytest fixture
) -> None:
    """A small ``max_output_chars`` cuts the output, never the status that follows it.

    Before: the ``[exit code: N]`` line and the timeout sentence were cut with the output,
    so the coding SEA's gate read the failed command as exit 0 and nothing showed the cut.
    """
    _, bridge = bridged
    for budget in (1, 20, 59, 200):
        result = bridge.Bash("seq 1 200; exit 7", "fails", max_output_chars=budget)
        assert result.endswith("\n[exit code: 7]"), (budget, result)
        assert bash_exit_code(result, container=True) == "7", (budget, result)
    result = bridge.Bash("seq 1 200; exit 7", "fails", max_output_chars=5)
    assert result == "1\n2\n3\n[exit code: 7]"
    result = bridge.Bash("seq 1 200; exit 7", "polled", timeout_seconds=2, max_output_chars=5,
                         until="NEVER", poll_seconds=1)
    assert result.startswith("1\n2\n3\n[exit code: 7]\n[until 'NEVER': not matched after "), result
    # The bridge returns no output of a command it killed: the sentence is the result.
    result = bridge.Bash("seq 1 200; sleep 30", "hangs", timeout_seconds=1, max_output_chars=5)
    assert result == "Error: command timed out after 1s"
    assert bash_exit_code(result, container=True) == "timeout"


#: The ``sitecustomize`` of the Stop test's processes: a search worker of the matcher (the
#: only ``python -c`` they start with two arguments, the file to search and the pattern)
#: creates the file *marker* names as it opens the file to search, right before it searches.
_NOTE_SEARCH = """
import sys
def _note_search(event, args):
    if event == "open" and len(sys.argv) == 3 and str(args[0]) == sys.argv[1]:
        open({marker!r}, "a").close()
sys.addaudithook(_note_search)
"""


@local_shell
def test_bash_until_search_ends_at_the_deadline_and_on_a_stop(
    bridged: tuple[Path, ExecBridge],  # noqa: F811 — pytest fixture
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pattern that backtracks for minutes holds neither the call nor this process.

    Audit 2026-11-10 (C13-F1): the loop of the container shells searched the output in
    the daemon's process, on the task thread; ``(a+)+$`` on thirty ``a`` and a ``!`` kept
    the GIL for over a minute, past the call's deadline and a Stop.
    """
    _, bridge = bridged
    command = f"echo {'a' * 30}!"
    verdict = r"\[until '\(a\+\)\+\$': not matched after 1 runs and \d+\.\d s of the %d s "
    t0 = time.monotonic()
    result = bridge.Bash(command, "poll", timeout_seconds=2, until="(a+)+$", poll_seconds=1)
    assert time.monotonic() - t0 < 20, result
    assert re.search(verdict % 2 + r"timeout_seconds\]$", result), result
    # The Stop lands once the matcher's worker searches this poll's output, not on a timer
    # (or on the worker's start-up) that could fire before it read the output.
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    searching = tmp_path / "searching"
    (hooks / "sitecustomize.py").write_text(_NOTE_SEARCH.format(marker=str(searching)))
    monkeypatch.setenv("PYTHONPATH", str(hooks), prepend=os.pathsep)
    stop = _StopWhen(searching.exists)
    bridge.stop_event = stop
    result = bridge.Bash(command, "stopped poll", timeout_seconds=60, until="(a+)+$")
    assert stop.honoured_within(20), (stop.held, result)
    assert re.search(verdict % 60 + r"timeout_seconds\]$", result), result


@local_shell
@pytest.mark.skipif(
    not (shutil.which("setsid") and shutil.which("bash")),
    reason="the job scripts need setsid, the startup file bash",
)
def test_a_long_sleep_is_spent_on_a_job_only_where_the_environment_runs_the_systems_sleep(
    tmp_path: Path,
) -> None:
    """The agent's bridged ``Bash`` asks the environment which ``sleep`` its shell would run.

    It took every leading ``sleep N`` for the system's: with another
    ``sleep`` first on the environment's ``PATH`` the wait on the job
    stood for a command that fails at once, and the rest of it ran.
    The question is a command like any other (``ExecBridge.sleep_probe``),
    so a function of the startup file its shell reads is seen as well;
    a question that fails, or that no bridge takes, is no yes, and its
    answer is the first line of the output, whatever the shell wrote
    to stderr.
    """
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "sleep").write_text(FAKE_SLEEP)
    (fake / "sleep").chmod(0o755)
    (fake / "rc").write_text('sleep() { [ "$1" != 31 ] || return 7; command sleep "$@"; }\n')
    # The job files stay in the test's directory, whatever this process's environment names.
    plain = f"export KISS_SUBAGENT_DIR={shlex.quote(str(tmp_path / 'private'))}; "
    # It runs until the environment is asked: the tool has found it running by then,
    # however long that took (or until this process is gone).
    until_asked = f"until [ -e asked ] || ! kill -0 {os.getpid()} 2>/dev/null; do sleep 0.1; done"
    sandbox = _Sandbox(str(tmp_path))
    sandbox.setup = plain
    with serving(sandbox) as server:
        with ExecBridge(f"exec:{server.url}") as bridge:
            h = _Harness(cast(Any, bridge))
            bash = h.tools["Bash"]
            try:
                job = bash("sleep 300", "job", background=True).split()[3]
                for setup in (
                    f"export PATH={shlex.quote(str(fake))}:$PATH; ",  # another sleep first
                    "export PATH=fake:$PATH; ",  # by a relative entry: the question fails
                    f"export BASH_ENV={shlex.quote(str(fake / 'rc'))}; ",  # a startup function
                ):
                    sandbox.setup = plain + setup
                    out = bash("sleep 31 && echo RAN", "poll", timeout_seconds=35)
                    assert out == "[exit code: 7]", (setup, out)
                    (tmp_path / "asked").unlink()  # the environment was asked, each time
                sandbox.setup = plain
                waited = bash(until_asked, "job", background=True).split()[3]
                sandbox.setup = plain + "echo 'no such locale' >&2; "
                out = bash("sleep 31 && echo RAN", "poll", timeout_seconds=35)
                assert out == (
                    f"RAN\nno such locale\n\nWaited on job {waited} for up to 31 s instead of "
                    "sleeping (exited 0).\n"
                ), out
                sandbox.setup = plain
                assert h.jobs.last_running() == job, "a sleep above had no job to be spent on"
            finally:
                sandbox.setup = plain
                for started in list(h.jobs.commands):
                    h.jobs.bash_job(started, "kill")
    assert ExecBridge("exec:http://127.0.0.1:notaport").sleep_probe("sleep") == ""
