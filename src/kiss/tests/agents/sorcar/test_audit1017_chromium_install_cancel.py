# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Cancelling ``_install_chromium`` ends the installer's whole process tree.

``python -m playwright install chromium`` is only a launcher: it spawns
the Node CLI that performs the download.  Killing and reaping just the
launcher on a Stop or timeout left that CLI (and its download worker)
running and holding the browser-cache lock (audit 10-17, review #3).
The installer now runs in its own process group and the group is killed.

The tests run ``_install_chromium`` against a stand-in launcher (a
Python script in ``tmp_path``) that spawns a sleeping grandchild and
records its pid; no mocks, patches or fakes of the code under test.
"""

from __future__ import annotations

import contextlib
import functools
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import web_stealth
from kiss.agents.sorcar.web_use_tool import _install_chromium
from kiss.core.processes import (
    kill_process_group,
    pid_alive,
    start_process_group,
    waitid_exited,
)
from kiss.core.tool_interrupt import ToolCallInterrupted, inject_async_exception
from kiss.tests.agents.sorcar.test_webuse_unresponsive_page_timeout import (
    _stop_in,
    _StopWhileTimerStarts,
)
from kiss.tests.conftest import posix_only
from kiss.tests.server.pause import Pause, Pauses

pytestmark = posix_only("process groups and PyThreadState_SetAsyncExc on a thread")

# argv[1]: file receiving the grandchild's pid; argv[2]: launcher exit status.
_LAUNCHER = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
with open(sys.argv[1], "w") as f:
    f.write(str(child.pid))
if sys.argv[2] != "wait":
    sys.exit(int(sys.argv[2]))
child.wait()
"""


def _stand_in(tmp_path: Path, mode: str) -> tuple[list[str], Path]:
    """Write the stand-in launcher and return its command and pid file."""
    script = tmp_path / "launcher.py"
    script.write_text(_LAUNCHER)
    pid_file = tmp_path / "grandchild.pid"
    return [sys.executable, str(script), str(pid_file), mode], pid_file


def _grandchild_pid(pid_file: Path) -> int:
    """Wait for the launcher to record its grandchild's pid."""
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if pid_file.exists() and pid_file.read_text():
            return int(pid_file.read_text())
        time.sleep(0.02)
    raise AssertionError("stand-in launcher never spawned its grandchild")


def _gone(pid: int) -> bool:
    """Return whether *pid* exited, allowing the orphan reaper a few seconds.

    A killed grandchild is re-parented to init and stays a zombie until
    init reaps it; a zombie still answers ``os.kill(pid, 0)``, so the
    ``/proc`` state is consulted too.
    """
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if not pid_alive(pid):
            return True
        try:
            if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return True
        except OSError:
            return True
        time.sleep(0.05)
    return False


def test_timeout_kills_installer_grandchild(tmp_path: Path) -> None:
    """A timed-out installer is killed together with its descendants."""
    command, pid_file = _stand_in(tmp_path, "wait")
    with pytest.raises(subprocess.TimeoutExpired):
        _install_chromium(command, timeout=1.0)
    grandchild = _grandchild_pid(pid_file)
    assert _gone(grandchild), f"grandchild {grandchild} survived the timeout"


def test_stop_kills_installer_grandchild(tmp_path: Path) -> None:
    """A Stop injected into the installing thread ends the whole tree."""
    command, pid_file = _stand_in(tmp_path, "wait")
    outcome: list[BaseException] = []

    def run() -> None:
        try:
            _install_chromium(command, timeout=60.0)
        except BaseException as exc:  # noqa: BLE001 — the Stop is a KeyboardInterrupt
            outcome.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    grandchild = _grandchild_pid(pid_file)
    assert pid_alive(grandchild)
    assert worker.ident is not None
    assert inject_async_exception(worker.ident, KeyboardInterrupt) == 1
    worker.join(10)
    assert not worker.is_alive(), "installer did not return after the Stop"
    assert len(outcome) == 1 and isinstance(outcome[0], KeyboardInterrupt)
    assert _gone(grandchild), f"grandchild {grandchild} survived the Stop"


class _StopAsTheInstallerIsSpawned(_StopWhileTimerStarts):
    """Inject the Stop as the real spawn call returns, once the launcher has its grandchild.

    ``installer`` is then the launcher's pid: the leader of its grandchild's group.
    """

    def __init__(self, pid_file: Path) -> None:
        super().__init__(start_process_group.__code__)
        self._pid_file = pid_file
        self.installer = 0

    def _inject(self, code: Any, offset: int, retval: Any) -> None:
        if threading.get_ident() == self._thread:
            self.installer = os.getpgid(_grandchild_pid(self._pid_file))
            super()._inject(code, offset, retval)


def test_stop_as_the_installer_is_spawned_kills_its_tree(tmp_path: Path) -> None:
    """A Stop raised as the spawn call returns ends the installer's tree all the same (S18/F2).

    The exception is raised before the call's result is bound to a
    name: the installer, started outside the ``try`` that kills it, was
    owned by nothing and ran on past its timeout, with the cache lock.
    """
    command, pid_file = _stand_in(tmp_path, "wait")
    stop = _StopAsTheInstallerIsSpawned(pid_file)
    try:
        with stop, pytest.raises(ToolCallInterrupted):
            _install_chromium(command, timeout=60.0)
        grandchild = _grandchild_pid(pid_file)
        assert _gone(grandchild), f"grandchild {grandchild} survived the Stop"
        with pytest.raises(ChildProcessError):  # reaped: no child of this process any more
            waitid_exited(stop.installer)
    finally:
        if stop.installer:  # one left running is still this process's unreaped child
            with contextlib.suppress(ChildProcessError):
                waitid_exited(stop.installer)
                kill_process_group(stop.installer, signal.SIGKILL)
                os.waitpid(stop.installer, 0)


def test_installer_exit_status(tmp_path: Path) -> None:
    """A clean exit returns; a failing installer raises ``RuntimeError``."""
    command, pid_file = _stand_in(tmp_path, "0")
    _install_chromium(command, timeout=30.0)
    grandchild = _grandchild_pid(pid_file)
    assert pid_alive(grandchild)  # a finished installer's descendants are left alone
    os.kill(grandchild, signal.SIGKILL)
    (tmp_path / "fail").mkdir()
    command, pid_file = _stand_in(tmp_path / "fail", "3")
    with pytest.raises(RuntimeError, match="exited with status 3"):
        _install_chromium(command, timeout=30.0)
    os.kill(_grandchild_pid(pid_file), signal.SIGKILL)


def _chromium_installed() -> bool:
    """Return whether ``install chromium`` has nothing to download, so its run is offline."""
    command = [sys.executable, "-P", "-m", web_stealth.playwright_package(), "install", "chromium"]
    dry = subprocess.run(
        [*command, "--dry-run"], capture_output=True, text=True, timeout=60, check=False
    )
    places = re.findall(r"Install location:\s*(.+)", dry.stdout)
    return dry.returncode == 0 and bool(places) and all(Path(p.strip()).is_dir() for p in places)


def test_the_installer_takes_no_package_from_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default installer runs the installed Playwright, not a package in the working directory.

    ``python -m`` looks there first, and the owner's first browser use
    may run in a folder another user of the machine writes to.  Run
    only where Chromium is installed: the installer then downloads
    nothing and exits at once.
    """
    if not _chromium_installed():
        pytest.skip("the installer would download Chromium")
    marker = tmp_path / "imported"
    planted = tmp_path / "shared" / web_stealth.playwright_package()
    planted.mkdir(parents=True)
    (planted / "__init__.py").write_text(f"open({str(marker)!r}, 'w').close()\n")
    (planted / "__main__.py").write_text("")
    monkeypatch.chdir(planted.parent)
    _install_chromium(timeout=120.0)
    assert not marker.exists(), "the installer imported the planted package"


def _note_reaped_leader(signalled: list[int], entry: dict[str, Any]) -> bool:
    """Record a group signal whose leader is no longer this process's unreaped child."""
    try:
        waitid_exited(entry["pid"])
    except ChildProcessError:
        signalled.append(entry["pid"])
    return False


@pytest.mark.parametrize("stop_at", ["the wait returns", "the status is not kept yet"])
def test_stop_once_the_installer_is_reaped_signals_no_group(stop_at: str) -> None:
    """A Stop landing once the installer has been reaped signals no process group.

    The reaped launcher's pid, and so its group's id, is free for a
    stranger: as the wait that reaped it returns, and already between
    the ``waitpid`` and the assignment of ``returncode``, where a check
    of ``returncode`` still reads a running child.
    """
    signalled: list[int] = []
    hooks = [Pause(kill_process_group.__code__, functools.partial(_note_reaped_leader, signalled))]
    stop: Any = contextlib.nullcontext()
    if stop_at == "the wait returns":
        stop = _StopWhileTimerStarts(subprocess.Popen.wait.__code__)
    else:
        stopping = functools.partial(_stop_in, threading.get_ident())
        # CPython's private POSIX method, which typeshed leaves out.
        keeps_status = subprocess.Popen._handle_exitstatus.__code__  # type: ignore[attr-defined]
        hooks.append(Pause(keeps_status, stopping))
    with Pauses(*hooks), stop, pytest.raises(ToolCallInterrupted):
        _install_chromium([sys.executable, "-c", "pass"], timeout=30.0)
    assert not signalled, f"the group of the reaped installer {signalled} was signalled"


def test_an_installer_that_cannot_be_started_signals_no_group(tmp_path: Path) -> None:
    """A spawn that failed has reaped its child: its error is raised and no group is signalled."""
    signalled: list[int] = []
    noting = Pause(kill_process_group.__code__, functools.partial(_note_reaped_leader, signalled))
    with noting, pytest.raises(FileNotFoundError):
        _install_chromium([str(tmp_path / "no-such-installer")], timeout=30.0)
    assert not signalled, f"the group of the reaped child {signalled} was signalled"
