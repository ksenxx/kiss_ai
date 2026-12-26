"""An enrolment login that times out takes its ``ProxyCommand`` child down with it (S12 F4).

The enrolment over ssh ran ``ssh`` as a plain child and killed that
process alone when the login timed out (or a Stop cut the wait short).
The user's ssh configuration applies to the login, and a
``ProxyCommand`` is a real child of ssh: a stalled one survived the
kill and lived on, re-parented.  ssh now runs in a process group of
its own and the whole group is killed.
"""

from __future__ import annotations

import functools
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import machines as mach
from kiss.core.processes import pid_alive
from kiss.tests.conftest import posix_only
from kiss.tests.server.pause import Pause

LOGIN = "synthetic@unused.invalid"
# A ProxyCommand that writes its pid and then never speaks the ssh
# protocol: the login can never complete and ssh never exits on its own
# before the enrolment's deadline.  The pid file is renamed into place
# with the pid in it: a test that polls for the file never reads it empty.
# One the kill missed exits once the release file argv[2] exists (120 s
# at most): the test never signals a re-parented pid a stranger may have.
PROXY = (
    "import os, pathlib, sys, time\n"
    "pathlib.Path(sys.argv[1] + '.new').write_text(str(os.getpid()))\n"
    "os.replace(sys.argv[1] + '.new', sys.argv[1])\n"
    "deadline = time.monotonic() + 120\n"
    "while not os.path.exists(sys.argv[2]) and time.monotonic() < deadline:\n"
    "    time.sleep(0.05)\n"
)


def _gone(pid: int) -> bool:
    """Whether *pid* is dead: no such process, or a zombie its new parent has yet to reap.

    That parent may reap it between the two probes here (the signal,
    then ``/proc``): the read then fails for a process that is gone,
    so the signal decides again.  A zombie being reaped shows as
    ``X (dead)`` for a moment.
    """
    if not pid_alive(pid):
        return True
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:  # reaped since the probe above, or no ``/proc`` (macOS)
        return not pid_alive(pid)
    return "State:\tZ" in status or "State:\tX" in status


def _wait_for_pid(pid_file: Path) -> int:
    """Return the pid a ProxyCommand writes to *pid_file*, once it has (within 10 s)."""
    deadline = time.monotonic() + 10.0
    while not pid_file.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert pid_file.exists(), "the proxy never started"
    return int(pid_file.read_text(encoding="utf-8"))


def _once_the_proxy_runs(thread: int, pid_file: Path, _entry: dict[str, Any]) -> bool:
    """A :class:`Pause` hook: *thread*'s wait for ssh (and its deadline) starts once the proxy runs.

    A slow start of ssh or of the proxy's Python then cannot use up the
    login's deadline before there is a proxy to take down.
    """
    if threading.get_ident() == thread:
        _wait_for_pid(pid_file)
    return False


@posix_only("a ProxyCommand child process and a signal to its process group")
@pytest.mark.skipif(shutil.which("ssh") is None, reason="no ssh on this host")
def test_enrollment_timeout_kills_the_proxy_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An enrolment login that times out takes ssh's ``ProxyCommand`` down with ssh."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "home"))
    pid_file, release = tmp_path / "proxy.pid", tmp_path / "release"
    proxy = tmp_path / "proxy.py"
    proxy.write_text(PROXY, encoding="utf-8")
    # ssh runs the ProxyCommand through a shell and expands its % tokens.
    proxy_command = shlex.join([sys.executable, str(proxy), str(pid_file), str(release)])
    config = tmp_path / "ssh_config"
    config.write_text(
        f"Host *\n    ProxyCommand {proxy_command.replace('%', '%%')}\n", encoding="utf-8",
    )
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(config))
    proxy_runs = functools.partial(_once_the_proxy_runs, threading.get_ident(), pid_file)
    try:
        with (
            Pause(subprocess.Popen.communicate.__code__, proxy_runs),
            pytest.raises(mach.MachineError, match="did not answer in time"),
        ):
            mach._enrol_over_ssh(LOGIN, mach.enrol_request(), timeout=2.0)
        child = _wait_for_pid(pid_file)
        deadline = time.monotonic() + 10.0
        while not _gone(child) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert _gone(child), "the ProxyCommand outlived the killed ssh"
    finally:
        release.touch()
