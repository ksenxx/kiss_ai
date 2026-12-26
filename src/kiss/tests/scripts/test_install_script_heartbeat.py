# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``install.sh``'s ``run_with_heartbeat`` and its double-Ctrl+C trap.

The long silent steps of the install (``uv sync``, Playwright's Chromium
download) run through ``run_with_heartbeat``, which prints elapsed-time
output every ``HEARTBEAT_INTERVAL`` seconds and shields the wrapped
command from a stray SIGINT: ``handle_interrupt`` ignores one interrupt
and aborts only on a second one within 3 s.  A stray signal from a
backgrounded shell, a sleeping laptop or a closing terminal must not kill
an install half way through, while a determined user can still abort it.

The tests below extract the signal helpers verbatim from ``install.sh``
and drive them for real in a harness bash of a session of its own: the
heartbeat reports progress, one SIGINT or SIGTERM is survived, two
within the window abort, and no heartbeat ``sleep`` outlives the script.
The wrapped command holds until the test releases it, and the harness's
``date +%s`` reads a clock the test sets, so no scheduling delay of the
runner decides a case.  The harness's exit is seen without reaping it:
until the test's last look at its group (and kill of it), that group
cannot be handed to another process.
"""

from __future__ import annotations

import contextlib
import os
import shlex
import signal
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from kiss.core.processes import exit_status_unreaped, pid_handed_on
from kiss.tests.conftest import posix_only
from kiss.tests.scripts.test_install_update_lock import SIGNAL_DEFAULTS

REPO = Path(__file__).resolve().parents[4]
INSTALL_SCRIPT = REPO / "install.sh"
IGNORED = "Interrupt received but ignored"


def _extract_signal_helpers(script: Path) -> str:
    """Return the bash source defining the signal-handling helpers.

    The chunk covers ``LAST_SIGNAL_TS``, ``CURRENT_CMD_PID``,
    ``handle_interrupt``, the ``trap`` installation and
    ``run_with_heartbeat`` — everything the tests exercise without
    sourcing all of ``install.sh`` (which would run the whole installer).
    """
    src = script.read_text(encoding="utf-8")
    return src[src.index("LAST_SIGNAL_TS=0"):src.index('OS="$(uname -s)"')]


def _gated(tmp_path: Path) -> str:
    """A command that marks ``ready``, then holds until ``release`` (60 s at most)."""
    ready, release = shlex.quote(str(tmp_path / "ready")), shlex.quote(str(tmp_path / "release"))
    script = (
        f": > {ready}; n=0; while [ ! -e {release} ] && [ $((n += 1)) -le 1200 ]; do"
        f" sleep 0.05; done; [ -e {release} ]"
    )
    return f"bash -c {shlex.quote(script)}"


@contextlib.contextmanager
def _harness(
    tmp_path: Path, command: str, interval: str = "60",
) -> Iterator[subprocess.Popen[bytes]]:
    """Run ``run_with_heartbeat`` on *command* in a harness bash; kill its group at the end.

    The harness runs with SIGINT and SIGTERM at their defaults, as from a
    terminal, and finds a ``date`` whose ``+%s`` is the number in the
    ``now`` file.  Its output goes to ``harness.log``; after the
    wrapped command it marks ``after``.  A test that ends normally has
    proved the group empty, so nothing is signalled; after a failure the
    group is killed only while its leader is not reaped (running or a
    zombie, its pid and so the group id reserved; ``exit_status_unreaped``
    first notices a leader the kernel reaped itself), so the signal reaches
    this test's session and no sibling's: that is why the tests that only
    use this cleanup are not ``process_killer``.
    """
    tools = tmp_path / "tools"
    tools.mkdir()
    now = tmp_path / "now"
    now.write_text("1000\n")
    (tools / "date").write_text(f'#!/bin/sh\ncat {shlex.quote(str(now))}\n')
    (tools / "date").chmod(0o755)
    harness = tmp_path / "harness.sh"
    harness.write_text(
        "#!/bin/bash\nset -eo pipefail\n"
        f'export PATH={shlex.quote(str(tools))}:"$PATH" KISS_HEARTBEAT_INTERVAL={interval}\n'
        + _extract_signal_helpers(INSTALL_SCRIPT)
        + f'\nrun_with_heartbeat "gated" {command}\n: > {shlex.quote(str(tmp_path / "after"))}\n',
        encoding="utf-8",
    )
    with open(tmp_path / "harness.log", "wb") as out:
        proc = subprocess.Popen(
            [*SIGNAL_DEFAULTS, "bash", str(harness)],
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=str(tmp_path),
        )
    try:
        yield proc
    except BaseException:
        exit_status_unreaped(proc)
        if not pid_handed_on(proc):
            os.killpg(proc.pid, signal.SIGKILL)
        raise
    finally:
        proc.wait(timeout=10)


def _log(tmp_path: Path) -> str:
    """What the harness has written so far."""
    return (tmp_path / "harness.log").read_text(encoding="utf-8", errors="replace")


def _wait_until(done: Callable[[], object], what: str, timeout: float = 30.0) -> None:
    """Poll *done* until it is true; fail after *timeout* seconds."""
    deadline = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.05)


def _exit_status(proc: subprocess.Popen[bytes], tmp_path: Path) -> int:
    """Wait for the harness to exit, leaving it unreaped; return its status."""
    _wait_until(
        lambda: exit_status_unreaped(proc) is not None,
        f"the harness to exit; output:\n{_log(tmp_path)}",
    )
    status = exit_status_unreaped(proc)
    assert status is not None
    return status


def _survivors(proc: subprocess.Popen[bytes], timeout: float = 3.0) -> list[str]:
    """``ps`` lines of the processes left in the exited harness's session, its leader aside.

    Polls for up to *timeout* seconds: a just-killed child may be listed
    until it is reaped.  The leader, a zombie the test has not reaped,
    is always listed, so an empty listing is a failure of ``ps``.
    """
    deadline = time.monotonic() + timeout
    while True:
        listing = subprocess.run(
            ["ps", "-o", "pid=,args=", "-g", str(proc.pid)],
            capture_output=True, text=True, check=False, timeout=10,
        ).stdout.splitlines()
        assert any(line.split()[0] == str(proc.pid) for line in listing), listing
        others = [line for line in listing if line.split()[0] != str(proc.pid)]
        if not others or time.monotonic() > deadline:
            return others
        time.sleep(0.1)


@posix_only("runs the bash heartbeat helpers")
def test_heartbeat_reports_progress_of_a_silent_step(tmp_path: Path) -> None:
    """While the wrapped command is silent, the heartbeat says it still runs."""
    with _harness(tmp_path, _gated(tmp_path), interval="0.1") as proc:
        _wait_until(lambda: "gated still running (" in _log(tmp_path), "a heartbeat line")
        (tmp_path / "release").touch()
        assert _exit_status(proc, tmp_path) == 0, _log(tmp_path)
        assert (tmp_path / "after").exists()
        assert not _survivors(proc)


@posix_only("runs the bash heartbeat helpers")
def test_run_with_heartbeat_leaves_no_sleep_behind(tmp_path: Path) -> None:
    """Stopping the heartbeat must also stop the ``sleep`` it is blocked in.

    ``run_with_heartbeat`` ends its heartbeat subshell with SIGTERM.  A
    bash subshell that is waiting on a *foreground* ``sleep`` dies on
    SIGTERM but leaves the ``sleep`` running, so every wrapped command
    used to orphan one ``sleep HEARTBEAT_INTERVAL`` process.
    """
    with _harness(tmp_path, "sleep 0.2") as proc:
        assert _exit_status(proc, tmp_path) == 0, _log(tmp_path)
        survivors = _survivors(proc)
        assert not survivors, f"left in the harness's group: {survivors}\n{_log(tmp_path)}"


@pytest.mark.process_killer
@posix_only("runs the bash heartbeat helpers and signals their group")
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_run_with_heartbeat_survives_stray_signals(tmp_path: Path, sig: signal.Signals) -> None:
    """A stray SIGINT or SIGTERM must NOT kill the wrapped command; nor one 3 s later.

    Regression: the user reported '^C' appearing during
    "Copying source files..." even though they did not press Ctrl+C, and
    install.sh aborted right there: the signal to install.sh's terminal
    process group killed its children although install.sh's own trap
    ignored it.  ``run_with_heartbeat`` now runs the wrapped command in a
    subshell that sets ``trap '' INT TERM`` and ``exec``s it, so it
    inherits SIG_IGN.  A second signal once the 3 s window is over is
    another first one.
    """
    with _harness(tmp_path, _gated(tmp_path)) as proc:
        _wait_until((tmp_path / "ready").exists, "the wrapped command")
        os.killpg(proc.pid, sig)
        _wait_until(lambda: IGNORED in _log(tmp_path), "the first trap")
        (tmp_path / "now").write_text("1003\n")
        os.killpg(proc.pid, sig)
        _wait_until(lambda: _log(tmp_path).count(IGNORED) == 2, "the second trap")
        (tmp_path / "release").touch()
        assert _exit_status(proc, tmp_path) == 0, _log(tmp_path)
        assert (tmp_path / "after").exists(), _log(tmp_path)
        assert "Second interrupt received" not in _log(tmp_path)
        assert not _survivors(proc)


@pytest.mark.process_killer
@posix_only("runs the bash heartbeat helpers and signals their group")
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_run_with_heartbeat_double_signal_aborts(tmp_path: Path, sig: signal.Signals) -> None:
    """A second SIGINT or SIGTERM within the window must still abort the install.

    The protective subshell makes the wrapped command ignore the signal,
    so a determined abort needs ``handle_interrupt`` to forcibly kill the
    tracked ``CURRENT_CMD_PID`` on the second signal, and the heartbeat
    subshell with it.
    """
    with _harness(tmp_path, _gated(tmp_path)) as proc:
        _wait_until((tmp_path / "ready").exists, "the wrapped command")
        os.killpg(proc.pid, sig)
        _wait_until(lambda: IGNORED in _log(tmp_path), "the first trap")
        os.killpg(proc.pid, sig)
        assert _exit_status(proc, tmp_path) == 130, _log(tmp_path)
        assert "Second interrupt received" in _log(tmp_path)
        assert not (tmp_path / "after").exists(), _log(tmp_path)
        survivors = _survivors(proc)
        assert not survivors, f"the abort left: {survivors}\n{_log(tmp_path)}"
