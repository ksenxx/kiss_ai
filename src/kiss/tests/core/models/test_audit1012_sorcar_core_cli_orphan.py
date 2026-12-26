# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-12 (sorcar-core): a CLI turn that is cut off must not
orphan the CLI's own subprocesses.

The real CLIs run tool commands (shells, tests, servers) as
grandchildren.  ``_CLIProcess.close()`` used to ``terminate()`` /
``kill()`` the direct child only on POSIX, so after a stall timeout or a
Stop those grandchildren kept running with no owner.  The child is now
started in its own process group and the whole group is signalled.

Every test drives a REAL stand-in ``claude`` (a Python script on
``PATH``) that forks a long-lived grandchild with its stdio on
``/dev/null`` (so the pipes play no part), waits until the grandchild
has published its pid (with its SIGTERM disposition already set), and
then stalls or exits.  The grandchild ends on its release marker, never
on a signal the test sends to its recorded pid
(:mod:`kiss.tests.core.models.cli_stand_ins`).
"""

from __future__ import annotations

import signal
import sys
from functools import partial
from pathlib import Path

import pytest

from kiss.core.models.claude_code_model import ClaudeCodeModel
from kiss.core.models.model import _CLIProcess
from kiss.core.processes import kill_process_group
from kiss.tests.conftest import wait_for
from kiss.tests.core.models.cli_stand_ins import (
    GRANDCHILD_LIFETIME,
    ended,
    release_grandchild,
    spawn_grandchild,
)
from kiss.tests.core.models.test_cli_subprocess_lifecycle import install_cli


@pytest.mark.parametrize("pid", [0, -1])
def test_kill_process_group_refuses_a_non_pid(pid: int) -> None:
    """``os.killpg(0, ...)`` is the caller's own group: the helper must raise, not kill us."""
    with pytest.raises(ProcessLookupError):
        kill_process_group(pid, signal.SIGTERM)


# The silence that times the stalled turn out, counted from the stand-in's
# readiness line: the startup of the stand-in itself must fit in it too.
_STALL_TIMEOUT = 3
# The grandchild stays in the stand-in's group, its stdio on /dev/null.
_IN_GROUP = "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL"


def _forks_then_stalls(
    pid_file: Path,
    ignore_term: bool,
    grandchild_ignores_term: bool = False,
    stall: bool = True,
) -> str:
    """Stand-in body: fork a grandchild, await its pid, say it is ready, then stall or exit.

    Args:
        pid_file: Where the grandchild publishes its pid.
        ignore_term: Whether the stand-in itself ignores SIGTERM.
        grandchild_ignores_term: Whether the grandchild ignores SIGTERM.
        stall: Whether the stand-in sleeps after forking (``False``
            exits at once, leaving the grandchild behind).
    """
    ignore = "import signal\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    return (
        (ignore if ignore_term else "")
        + spawn_grandchild(pid_file, _IN_GROUP, grandchild_ignores_term)
        + 'print(\'{"type": "system"}\', flush=True)\n'
        + (f"time.sleep({GRANDCHILD_LIFETIME})\n" if stall else "")
    )


def _ends(pid: int) -> bool:
    """Whether *pid* stops running (exits, or is left a zombie) within ten seconds."""
    return wait_for(partial(ended, pid), 10.0)


def test_stall_timeout_kills_the_cli_grandchild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``ClaudeCodeModel.generate()`` raising on a stalled turn leaves no grandchild behind."""
    pid_file = tmp_path / "grandchild.pid"
    install_cli(tmp_path, monkeypatch, "claude", _forks_then_stalls(pid_file, False))
    model = ClaudeCodeModel("cc/opus", model_config={"timeout": _STALL_TIMEOUT})
    model.initialize("hi")
    try:
        with pytest.raises(TimeoutError, match="produced no output"):
            model.generate()
        assert pid_file.exists(), "the stand-in never forked its grandchild"
        gpid = int(pid_file.read_text())
        assert _ends(gpid), f"grandchild {gpid} survived the timed-out turn"
    finally:
        release_grandchild(pid_file)


@pytest.mark.parametrize("ignore_term", [False, True], ids=["sigterm", "sigkill-escalation"])
def test_close_on_a_live_child_kills_its_grandchild(tmp_path: Path, ignore_term: bool) -> None:
    """Leaving the ``with`` block while the child runs takes its whole tree down.

    With ``ignore_term`` the child ignores SIGTERM, so ``close()`` must
    escalate to SIGKILL for the group, not just for the child.
    """
    pid_file = tmp_path / "grandchild.pid"
    script = tmp_path / "child.py"
    script.write_text(_forks_then_stalls(pid_file, ignore_term))
    try:
        with _CLIProcess([sys.executable, str(script)], "probe", 30) as proc:
            assert wait_for(pid_file.exists, 30), "the stand-in never forked its grandchild"
        gpid = int(pid_file.read_text())
        assert proc._proc.poll() is not None, "close() did not reap the child"
        assert _ends(gpid), f"grandchild {gpid} survived close()"
    finally:
        release_grandchild(pid_file)


@pytest.mark.parametrize("stall", [True, False], ids=["child-exits-on-sigterm", "child-exited"])
def test_close_kills_a_grandchild_that_ignores_sigterm_whatever_the_child_did(
    tmp_path: Path, stall: bool
) -> None:
    """SIGKILL escalation covers the group, not only a child that survived SIGTERM.

    The grandchild traps SIGTERM while the child either dies on it
    (``stall``) or had already exited on its own before ``close()``;
    either way the child's status alone says nothing about the group,
    which must be SIGKILLed after the grace.
    """
    pid_file = tmp_path / "grandchild.pid"
    script = tmp_path / "child.py"
    script.write_text(
        _forks_then_stalls(
            pid_file,
            False,
            grandchild_ignores_term=True,
            stall=stall,
        )
    )
    try:
        with _CLIProcess([sys.executable, str(script)], "probe", 30) as proc:
            assert wait_for(pid_file.exists, 30), "the stand-in never forked its grandchild"
            if not stall:
                assert proc.wait_for_exit() == 0, "the stand-in did not exit on its own"
        gpid = int(pid_file.read_text())
        assert proc._proc.poll() is not None, "close() did not reap the child"
        assert _ends(gpid), f"grandchild {gpid} survived close()"
    finally:
        release_grandchild(pid_file)
