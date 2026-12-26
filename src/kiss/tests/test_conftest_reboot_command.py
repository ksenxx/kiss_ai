# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""No test restarts the machine the suite runs on.

The Machines pane's Reboot runs a command that restarts the operating
system (``kiss.server.machine_reboot``), and on a developer's machine
``sudo`` may ask for no password: one test that reached the platform's
command would take the machine down, with the suite and everything
else running there.  The root ``conftest.py`` therefore names a command
of its own in ``KISS_REBOOT_COMMAND`` before any module of the package
is imported: one that appends a line to ``kiss-reboot-marker`` in the
KISS home of the daemon that ran it.  This process and every daemon a
test starts (``kiss.tests.remote_daemon``) run that command in place of
the platform's.  These tests fail when the variable is missing.

The command lines that restart a machine are only ever handed to the
harness's check (``require_harmless_reboot``), which starts nothing:
no test here would start a daemon with one, were the check broken.
The check lets through the complete commands of a list
(``HARMLESS_REBOOTS``) and nothing else, a script of this interpreter
that is not on it included.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from kiss.server import machine_reboot
from kiss.tests.conftest import posix_only
from kiss.tests.remote_daemon import (
    HARMLESS_REBOOTS,
    MARKING_REBOOT,
    require_harmless_reboot,
    start_remote_daemon,
)

MARKER = "kiss-reboot-marker"
"""The file the session's command appends a line to, in the home of the daemon that ran it."""


def _daemon_environment(pid: int) -> dict[str, str]:
    """Return the environment the process *pid* was started with (Linux: read from ``/proc``)."""
    raw = Path(f"/proc/{pid}/environ").read_bytes().decode("utf-8", "replace")
    return dict(entry.split("=", 1) for entry in raw.split("\0") if "=" in entry)


def test_the_session_names_a_command_that_restarts_nothing() -> None:
    """The variable is set, and what the daemon would run is the marker script alone.

    It is the line the harness knows by heart, which is what lets a
    daemon start with it.
    """
    command = os.environ["KISS_REBOOT_COMMAND"]
    argv = shlex.split(command)
    assert argv[:2] == [sys.executable, "-c"] and MARKER in argv[2] and len(argv) == 3, command
    assert machine_reboot.reboot_commands(sys.platform, command) == [argv]
    assert command == MARKING_REBOOT


def test_the_command_marks_the_home_of_the_daemon_that_ran_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reboot in a process whose KISS home is *tmp_path* leaves one line there per run.

    The marker command is set here, not taken from the session: this test
    calls the real reboot, which must never reach the platform's command.
    """
    monkeypatch.setenv("KISS_REBOOT_COMMAND", MARKING_REBOOT)
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    assert machine_reboot.reboot() == ""
    assert machine_reboot.reboot() == ""
    assert (tmp_path / MARKER).read_text(encoding="utf-8") == "rebooted\nrebooted\n"


@posix_only("bash ulimit -f (RLIMIT_FSIZE)")
def test_the_command_fails_when_its_line_cannot_be_written(tmp_path: Path) -> None:
    """With no room to write (a file size limit of 0), the command exits non-zero.

    A reboot it reported done would have the tests wait for a line that
    was never written.
    """
    marker = tmp_path / MARKER
    marker.write_text("", encoding="utf-8")
    result = subprocess.run(
        ["bash", "-c", 'ulimit -f 0 && exec "$@"', "bash", *shlex.split(MARKING_REBOOT)],
        env={**os.environ, "KISS_HOME": str(tmp_path)},
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode != 0, result
    assert "File too large" in result.stderr, result.stderr
    assert marker.read_text(encoding="utf-8") == ""


def test_the_harness_lets_only_the_commands_it_knows_through() -> None:
    """No variable, a blank one, the commands of every platform, other programs: all refused.

    So are a script of this interpreter that the list does not have
    (it could ask for a restart as well as any program) and a value
    that is no command line.
    """
    refused = [
        shlex.join(argv)
        for platform in ("linux", "darwin", "win32")
        for argv in machine_reboot.reboot_commands(platform, "")
    ]
    assert "sudo -n systemctl reboot" in refused
    refused += ["", " ", "/sbin/shutdown -r now", "reboot", "sh -c reboot", "env reboot"]
    refused += [
        shlex.join([sys.executable, "-c", "import os; os.system('reboot')"]),
        MARKING_REBOOT + " ; reboot", "sh -c 'a quote left open",
    ]
    for value in refused:
        with pytest.raises(AssertionError, match="KISS_REBOOT_COMMAND"):
            require_harmless_reboot({"KISS_REBOOT_COMMAND": value})
    with pytest.raises(AssertionError, match="KISS_REBOOT_COMMAND"):
        require_harmless_reboot({})
    assert len(HARMLESS_REBOOTS) == 3
    for value in HARMLESS_REBOOTS:
        require_harmless_reboot({"KISS_REBOOT_COMMAND": value})


def test_a_daemon_that_a_test_starts_inherits_the_command(tmp_path: Path) -> None:
    """The harness hands the session's command to the daemon, and starts none it would refuse."""
    # The command refused here is no program at all: a daemon that
    # started with it, were the check not applied, could restart nothing.
    with pytest.raises(AssertionError, match="KISS_REBOOT_COMMAND"):
        start_remote_daemon(
            tmp_path / "unstarted", env={"KISS_REBOOT_COMMAND": "/no/such/reboot-command"},
        )
    assert not (tmp_path / "unstarted").exists()
    daemon = start_remote_daemon(tmp_path / "home")
    try:
        if not Path("/proc").is_dir():
            pytest.skip("the environment of a running process is read from /proc")
        inherited = _daemon_environment(daemon.pid)
        assert inherited["KISS_REBOOT_COMMAND"] == os.environ["KISS_REBOOT_COMMAND"]
        assert inherited["KISS_HOME"] == str(tmp_path / "home")
    finally:
        daemon.stop()
