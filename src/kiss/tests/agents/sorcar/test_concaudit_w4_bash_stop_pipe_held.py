"""E2E: a ``stop_event`` must end ``Bash``'s wait even when the shell has exited.

``UsefulTools.Bash`` waits for stdout EOF up to ``timeout_seconds``.  When
the shell exits at once but a background child inherited the stdout pipe
(``server.py &`` without redirection is the classic shape), EOF never
comes and the call waits out the whole deadline.  ``_stop_monitor`` is
meant to cut that short on a user stop, but it only kills the shell's
process group — and refuses to (correctly: the PGID may be recycled)
once the shell has already been reaped.  So a stop in that state changed
nothing: Bash kept blocking until the deadline (300 s by default).

The consume loop now observes the stop event itself, so a stopped call
returns within the short EOF grace period instead.

The stop is set on an observation, never on a timer or a recorded pid:
the shell is the one ``_stop_monitor`` was handed, asked for its exit
without reaping it, and the background child says through marker files
that it runs and, afterwards, that it lived to see its release.
"""

from __future__ import annotations

import shlex
import sys
import threading
import time
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.useful_tools import UsefulTools, _stop_monitor
from kiss.core.processes import waitid_exited
from kiss.tests.conftest import wait_for
from kiss.tests.server.pause import Pause, logged

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX shell/process-group semantics"
)


class _PipeHolder:
    """A background subshell that holds the command's output pipe until its release.

    It creates :attr:`holding` once it runs and :attr:`released` once it
    saw :attr:`release`; it ends by itself within 30 s, without
    :attr:`released`, so no pid is recorded or signalled.
    """

    def __init__(self, tmp_path: Path) -> None:
        self.holding = tmp_path / "holding"
        self.release = tmp_path / "release"
        self.released = tmp_path / "released"
        holding, release, released = (
            shlex.quote(str(path)) for path in (self.holding, self.release, self.released)
        )
        self.command = (
            f"(: > {holding}; i=0; "
            f"while [ ! -e {release} ] && [ $i -lt 300 ]; do sleep 0.1; i=$((i+1)); done; "
            f"[ -e {release} ] && : > {released}) &"
        )

    def lived_until_release(self) -> bool:
        """Release the holder; whether it was still there to see it."""
        self.release.touch()
        return wait_for(self.released.exists, 10)


def _exited_with_holder(owned: list[dict[str, Any]], holding: Path) -> bool:
    """Whether the shell ``_stop_monitor`` owns has exited, unreaped, and the holder runs."""
    return (
        bool(owned)
        and holding.exists()
        and waitid_exited(owned[0]["process"].pid) is not None
    )


def _stop_when_exited(
    owned: list[dict[str, Any]], holding: Path, stop_event: threading.Event,
    stops: list[float],
) -> None:
    """Set *stop_event* once the shell has exited while the holder runs; note the time.

    No stop is set when that is not seen within 15 s, or when the shell
    was reaped already: Bash's wait for the pipe was over.
    """
    try:
        ready = wait_for(partial(_exited_with_holder, owned, holding), 15)
    except ChildProcessError:
        return
    if ready:
        stops.append(time.monotonic())
        stop_event.set()


def _stop_when_ticked(
    ticked: Path, stop_event: threading.Event, stops: list[float],
) -> None:
    """Set *stop_event* once the running shell created *ticked*; note the time."""
    if wait_for(ticked.exists, 15):
        stops.append(time.monotonic())
        stop_event.set()


@pytest.mark.parametrize("streaming", [True, False])
def test_stop_returns_promptly_when_exited_shell_left_pipe_held(
    tmp_path: Path, streaming: bool,
) -> None:
    """A stop while a background child holds the pipe must not wait for the deadline."""
    holder = _PipeHolder(tmp_path)
    stop_event = threading.Event()
    streamed: list[str] = []
    tools = UsefulTools(
        stream_callback=streamed.append if streaming else None,
        stop_event=stop_event,
        work_dir=str(tmp_path),
    )
    owned: list[dict[str, Any]] = []  # the arguments of each ``_stop_monitor`` call
    stops: list[float] = []
    stopper = threading.Thread(
        target=_stop_when_exited, args=(owned, holder.holding, stop_event, stops), daemon=True,
    )
    try:
        with Pause(_stop_monitor.__code__, partial(logged, owned)):
            stopper.start()
            out = tools.Bash(f"{holder.command} echo started", "bg child holds pipe",
                             timeout_seconds=20)
            returned = time.monotonic()
    finally:
        stop_event.set()
        stopper.join(20)
        lived = holder.lived_until_release()
    assert len(stops) == 1, "the stop was never set at the exited shell"
    elapsed = returned - stops[0]
    assert elapsed >= 0, "Bash returned before the stop was set"
    # The 5 s EOF grace, with slack; the pre-fix code returned only at the
    # 20 s deadline.
    assert elapsed < 12, f"Bash ignored the stop for {elapsed:.1f}s"
    # The shell itself exited successfully: its output is the whole result.
    assert out == "started\n"
    # The holder was left running by the stop: it answered the release that followed.
    assert lived, "the pipe holder was gone before its release"


def test_stop_of_running_shell_still_kills_it_and_reports_exit(
    tmp_path: Path,
) -> None:
    """Regression guard: a stop of a RUNNING shell keeps its original result shape."""
    ticked = tmp_path / "ticked"
    # The loop never ends by itself: once *ticked* is there, the shell runs until killed.
    command = (
        f"echo tick; : > {shlex.quote(str(ticked))}; "
        "while true; do sleep 0.2; echo tick; done"
    )
    stop_event = threading.Event()
    tools = UsefulTools(stop_event=stop_event, work_dir=str(tmp_path))
    stops: list[float] = []
    stopper = threading.Thread(
        target=_stop_when_ticked, args=(ticked, stop_event, stops), daemon=True,
    )
    try:
        stopper.start()
        out = tools.Bash(command, "stoppable loop", timeout_seconds=30)
        returned = time.monotonic()
    finally:
        stop_event.set()
        stopper.join(20)
    assert len(stops) == 1, "the shell never started its loop"
    assert 0 <= returned - stops[0] < 10
    # Bash reaped the shell it reports: killed by SIGKILL, a failed command,
    # never a timeout.
    assert out.startswith("Error (exit code -9)"), out
    assert "tick" in out


def test_no_stop_event_keeps_deadline_semantics(tmp_path: Path) -> None:
    """Without a stop event the exited-shell case still returns at the deadline."""
    holder = _PipeHolder(tmp_path)
    tools = UsefulTools(work_dir=str(tmp_path))
    started = time.monotonic()
    try:
        out = tools.Bash(f"{holder.command} echo started", "bg child holds pipe",
                         timeout_seconds=1)
        elapsed = time.monotonic() - started
    finally:
        lived = holder.lived_until_release()
    assert 1 <= elapsed < 10
    assert out == "started\n"
    assert lived, "the pipe holder was gone before its release"
