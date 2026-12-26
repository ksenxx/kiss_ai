# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression tests for the gpt-5.6-sol Sorcar review fixes."""

from __future__ import annotations

import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from kiss.agents.sorcar import git_worktree
from kiss.tests.conftest import posix_only

# Runs in a child interpreter: the denied ``readlink`` replaces the
# function of that process's ``os`` module only, never the test process's
# (whose other threads and symlinks it would break while active).
_DENIED_READLINK_PROBE = """\
import os, sys
from pathlib import Path
from kiss.agents.sorcar import web_use_tool

lock = str(Path(sys.argv[1]) / "SingletonLock")
real_readlink = os.readlink

def denied(path, *args, **kwargs):
    if os.fspath(path) == lock:
        raise PermissionError("foreign-owned lock")
    return real_readlink(path, *args, **kwargs)

os.readlink = denied
print(web_use_tool._profile_lock_state(sys.argv[1]))
"""


@posix_only("Chromium's SingletonLock symlink is the POSIX profile lock")
def test_profile_permission_denied_lock_is_conservatively_in_use(tmp_path: Path) -> None:
    """Consolidating the lock helpers must preserve EPERM semantics.

    The old inline implementation caught ``PermissionError`` from both
    ``readlink`` and ``kill(0)`` and treated the profile as occupied.  A
    composition that lets ``_read_lock_pid`` swallow readlink EPERM as
    ``None`` incorrectly reports the inaccessible profile as free.
    An ``lstat`` sees the symlink while only its ``readlink`` is denied,
    which no file mode gives (nor any to root): the denial is injected
    in a child interpreter.
    """
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "SingletonLock").symlink_to("foreign-host-123")

    probe = subprocess.run(
        [sys.executable, "-c", _DENIED_READLINK_PROBE, str(profile)],
        capture_output=True, text=True, timeout=60, check=False,
    )

    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.strip() == "(None, True)"


def _descendant_gone(pid: int) -> bool:
    """Whether *pid* has ended: no such process, or a zombie (killed, not yet reaped)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except (OSError, IndexError):
        return False


@posix_only("shebang git shim on PATH cannot shadow git.exe on Windows")
def test_git_timeout_kills_hook_descendants_holding_capture_pipes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timed-out git must kill descendants, not only its top process.

    ``subprocess.run(timeout=...)`` kills only git itself.  A hung hook
    that inherited the capture pipes then keeps ``communicate`` blocked
    until the hook exits.  The wrapper starts git in a process group and
    terminates that whole group on timeout.

    The stub records its descendant's PID once that descendant runs, so
    the test sees the "hook" really started (a stub killed before it
    forked would pass every other check) and that it is gone after the
    timeout, rather than inferring both from the elapsed time.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pid_file = tmp_path / "hook.pid"
    stub = bin_dir / "git"
    stub.write_text(
        "#!/usr/bin/env python3\n"
        "import subprocess, sys, time\n"
        "hook = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"with open({str(pid_file)!r} + '.tmp', 'w') as f:\n"
        "    f.write(str(hook.pid))\n"
        "import os\n"
        f"os.replace({str(pid_file)!r} + '.tmp', {str(pid_file)!r})\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(git_worktree, "_GIT_TIMEOUT_SECONDS", 5.0)

    result = git_worktree._git("status", cwd=tmp_path)
    hook_pid = int(pid_file.read_text()) if pid_file.exists() else 0
    try:
        assert hook_pid, "the stub was timed out before it started its descendant"
        assert result.returncode == 124
        assert "timed out" in result.stderr
        deadline = time.monotonic() + 10
        while not _descendant_gone(hook_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert _descendant_gone(hook_pid), "the hook descendant outlived git's timeout"
    finally:
        if hook_pid and not _descendant_gone(hook_pid):
            os.kill(hook_pid, signal.SIGKILL)
