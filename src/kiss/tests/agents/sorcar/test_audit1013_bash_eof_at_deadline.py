# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-13 (F1.1): a shell that closed its pipe at the deadline edge is not a timeout.

After pipe EOF, ``_bash_streaming`` waited for the shell's exit for
exactly the time left before the caller's deadline: for a shell whose
output ended right at that edge the wait was ``process.wait(timeout≈0)``,
one ``waitpid(WNOHANG)`` while the shell was still in its last
microseconds of exiting, so a command that completed was reported as
"Command execution timeout" and its process group SIGKILLed, which
takes down a ``nohup job &`` the command deliberately left behind.
The wait now has a short floor past the deadline.

The window cannot be hit on purpose, so the test builds it under a
barrier: the shell closes its stdout at once and then waits for a
``go`` file; a profile hook holds ``_bash_streaming`` right after the
EOF until its (generous) deadline has passed, records the wait
``_exits_within`` is given, and only then (or never) creates ``go``.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

from kiss.agents.sorcar import useful_tools
from kiss.agents.sorcar.useful_tools import UsefulTools

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell semantics")

_COMMAND = (
    "echo started; exec >/dev/null 2>&1; "
    "while [ ! -e go ]; do sleep 0.01; done; touch done"
)


class _PastDeadlineGate:
    """Profile hook: hold the EOF return past the deadline, then see the exit wait."""

    def __init__(self, go: Path | None) -> None:
        self.go = go
        self.waits: list[float] = []

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        code = frame.f_code
        if event == "return" and code is UsefulTools._consume_stream.__code__ and arg is True:
            caller = frame.f_back
            assert caller is not None
            deadline = caller.f_locals["deadline"]
            while time.monotonic() <= deadline:
                time.sleep(0.01)
        elif event == "call" and code is useful_tools._exits_within.__code__:
            self.waits.append(frame.f_locals["seconds"])
            if self.go is not None:
                self.go.touch()


def _run_gated(tmp_path: Path, gate: _PastDeadlineGate) -> tuple[int | None, str]:
    tools = UsefulTools(work_dir=str(tmp_path))
    previous = sys.getprofile()
    sys.setprofile(gate)
    try:
        return tools._bash_streaming(_COMMAND, timeout_seconds=3, cwd=str(tmp_path))
    finally:
        sys.setprofile(previous)


def test_shell_exiting_just_past_the_deadline_after_eof_is_not_a_timeout(tmp_path: Path) -> None:
    gate = _PastDeadlineGate(tmp_path / "go")
    code, out = _run_gated(tmp_path, gate)
    assert gate.waits[0] == 0.5  # the wait after EOF has its floor (later ones are cleanup)
    assert out == "started\n"
    assert code == 0
    assert (tmp_path / "done").exists()


def test_shell_running_long_past_the_deadline_after_eof_is_a_timeout(tmp_path: Path) -> None:
    """The floor is short: a shell still running well after the deadline times out."""
    gate = _PastDeadlineGate(None)
    code, out = _run_gated(tmp_path, gate)
    assert gate.waits[0] == 0.5  # the wait after EOF has its floor (later ones are cleanup)
    assert out == "started\n"
    assert code is None
    assert not (tmp_path / "done").exists()
