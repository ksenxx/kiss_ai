# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-10-20, finding C2-02: the SIGTERM failsafe stops the daemon's children.

When the event loop does not unwind within ``_SHUTDOWN_EXIT_FAILSAFE``
seconds of SIGTERM, :meth:`RemoteAccessServer._shutdown_on_sigterm`
force-exits the process.  ``start()``'s ``finally`` never runs then, and
the failsafe used to skip :meth:`RemoteAccessServer._shutdown_children`
with it: terminal shells were not hung up, the streamed Browser tab and
the remote tabs not closed, the tab registry not flushed.

A real daemon in a child process, with a loop task that swallows its
cancellation (the loop never unwinds) and a terminal tab whose shell
ignores SIGHUP: the pty closing with the process does not end it, only
the hang-up-then-kill of ``terminals.shutdown()`` does.
"""

from __future__ import annotations

import contextlib
import errno
import os
import select
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import pytest

from kiss.tests.conftest import posix_only
from kiss.tests.server.conftest import find_free_port

if sys.platform != "win32":
    import fcntl
    import resource

_CHILD_SCRIPT = r"""
import asyncio
import os
import sys
import threading
import time
from pathlib import Path

tmp = Path(sys.argv[1])
os.environ.setdefault("KISS_WORKDIR", str(tmp))

import kiss.agents.sorcar.persistence as th

kiss_dir = tmp / ".kiss"
kiss_dir.mkdir(parents=True, exist_ok=True)
th._KISS_DIR = kiss_dir
th._DB_PATH = kiss_dir / "history.db"

import kiss.server.web_server as ws
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import _generate_self_signed_cert

ws._SHUTDOWN_EXIT_FAILSAFE = 2.0
certfile, keyfile = tmp / "cert.pem", tmp / "key.pem"
_generate_self_signed_cert(certfile, keyfile)
server = RemoteAccessServer(
    host="127.0.0.1",
    port=int(sys.argv[2]),
    certfile=str(certfile),
    keyfile=str(keyfile),
    use_tunnel=False,
    url_file=tmp / "remote-url.json",
    local_endpoint_file=tmp / "sorcar-local.json",
)


wedged = threading.Event()


async def swallow_everything_forever():
    wedged.set()
    while True:
        try:
            await asyncio.sleep(0)
        except BaseException:
            pass


def wedge_the_loop_and_open_a_terminal():
    while server._loop is None:
        time.sleep(0.05)
    server._loop.call_soon_threadsafe(
        lambda: asyncio.ensure_future(swallow_everything_forever()),
    )
    server._agent_server.terminals.open("hup-tab", "conn-1", str(tmp), 80, 24)
    # Half of the test's cue to send SIGTERM (the shell publishes the
    # other half once it ignores SIGHUP): a SIGTERM before the loop is
    # wedged unwinds the loop normally and never reaches the failsafe.
    wedged.wait()
    (tmp / "wedged").touch()


threading.Thread(target=wedge_the_loop_and_open_a_terminal, daemon=True).start()
server.start()
"""

_HUP_PROOF_SHELL = """#!/bin/sh
trap '' HUP
{{ echo $$ > {partial} && mv {partial} {pid_file}; }} || exit 1
n=0
while [ ! -e {ack} ] && [ -d {folder} ] && [ $n -lt 600 ]; do sleep 0.1; n=$((n+1)); done
[ -e {ack} ] || exit 1
touch {confirmed}
exec sleep 300
"""
"""A shell that ignores SIGHUP, publishes its pid (atomically, by a rename), then waits.

It goes on to its long ``sleep`` only once the test has pinned it and
written the ack, and confirms it saw the ack (alive after the pinning);
a test that never acks (a failed startup, its folder removed by the
teardown) leaves a shell that exits by itself.
"""

needs_pidfd = unittest.skipUnless(
    hasattr(os, "pidfd_open"),
    "a process that is not the test's child is signalled only through a pidfd",
)


def pin_process(pid: int) -> int:
    """Return a pidfd for *pid*; call it only while *pid* is surely the process meant.

    The pidfd names that process for good: a pid reused once it is
    reaped is never signalled through it.  Skips the test where the
    kernel or a sandbox refuses pidfds.
    """
    try:
        return os.pidfd_open(pid)
    except OSError as exc:
        if exc.errno in (errno.ENOSYS, errno.EPERM):
            raise unittest.SkipTest(f"pidfd_open refused: {exc}") from exc
        raise


def pinned_alive(pidfd: int) -> bool:
    """Whether the process of *pidfd* still runs (a pidfd turns readable once it exits)."""
    poller = select.poll()  # not ``select.select``: it refuses descriptors past 1023
    poller.register(pidfd, select.POLLIN)
    return not poller.poll(0)


def confirm_pinned(pidfd: int, confirmed: Path, owner: subprocess.Popen[bytes]) -> None:
    """Keep *pidfd* only once *confirmed* shows its process was the one meant after the pin.

    The process (or *owner*, the daemon that started it) writes
    *confirmed* only after it saw the ack the test wrote after opening
    *pidfd*, so the pid was still its own when the pidfd was opened.
    Without that confirmation within 30 seconds (or before *owner*
    exited), *pidfd* is closed unsignalled and the test fails.
    """
    deadline = time.monotonic() + 30
    while not confirmed.exists() and owner.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    if not confirmed.exists():
        os.close(pidfd)
        raise AssertionError("the pinned process never confirmed it was the one meant")


def kill_pinned(pidfd: int) -> None:
    """SIGKILL the process of *pidfd*, if it has not exited, then close *pidfd*."""
    try:
        with contextlib.suppress(ProcessLookupError):
            signal.pidfd_send_signal(pidfd, signal.SIGKILL)
    finally:
        os.close(pidfd)


@posix_only("the daemon's terminal tabs need a pty")
@needs_pidfd
class TestSigtermFailsafeStopsChildren(unittest.TestCase):
    """The force-exit path hangs up the terminal shells first."""

    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="kiss-failsafe-e2e-"))
        self.child_script = self.tmpdir / "child_daemon.py"
        self.child_script.write_text(_CHILD_SCRIPT, encoding="utf-8")
        self.pid_file = self.tmpdir / "shell_pid.txt"
        self.ack = self.tmpdir / "shell_ack"
        self.shell = self.tmpdir / "hupshell"
        self.shell.write_text(_HUP_PROOF_SHELL.format(
            partial=shlex.quote(f"{self.pid_file}.partial"),
            pid_file=shlex.quote(str(self.pid_file)),
            ack=shlex.quote(str(self.ack)),
            confirmed=shlex.quote(str(self.tmpdir / "shell_confirmed")),
            folder=shlex.quote(str(self.tmpdir)),
        ))
        self.shell.chmod(0o755)
        self.child_log = self.tmpdir / "child.log"
        self.proc: subprocess.Popen[bytes] | None = None
        self.shell_pidfd: int | None = None

    def _own_the_shell(self) -> None:
        """Pin the shell that published its pid, then let it past its gate.

        The shell confirms it saw the ack, written after the pidfd was
        opened, so the pid it published was still its own at the open.
        """
        shell = pin_process(int(self.pid_file.read_text()))
        self.ack.touch()
        assert self.proc is not None
        confirm_pinned(shell, self.tmpdir / "shell_confirmed", self.proc)
        self.shell_pidfd = shell

    def tearDown(self) -> None:
        # A shell never acked exits by itself once the folder is gone.
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=10)
        if self.shell_pidfd is not None:
            kill_pinned(self.shell_pidfd)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _wait_for(self, cond, timeout: float, what: str) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if cond():
                return
            time.sleep(0.1)
        log = self.child_log.read_text(errors="replace") if self.child_log.exists() else ""
        raise AssertionError(f"timed out waiting for {what}\nchild log:\n{log}")

    @pytest.mark.slow
    def test_failsafe_exit_hangs_up_the_terminal_shells(self) -> None:
        with self.child_log.open("wb") as log_file:
            self.proc = subprocess.Popen(
                [sys.executable, str(self.child_script), str(self.tmpdir), str(find_free_port())],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                cwd=str(self.tmpdir),
                env={**os.environ, "PYTHONUNBUFFERED": "1", "SHELL": str(self.shell)},
            )
        self._wait_for((self.tmpdir / "sorcar-local.json").exists, 30.0, "the endpoint file")
        self._wait_for(self.pid_file.exists, 30.0, "the terminal shell to ignore SIGHUP")
        self._own_the_shell()
        shell = self.shell_pidfd
        assert shell is not None
        self._wait_for((self.tmpdir / "wedged").exists, 30.0, "the wedged loop")
        self.assertTrue(pinned_alive(shell))
        if resource.getrlimit(resource.RLIMIT_NOFILE)[0] > 1100:  # a descriptor past 1023
            high = fcntl.fcntl(shell, fcntl.F_DUPFD_CLOEXEC, 1050)
            try:
                self.assertTrue(pinned_alive(high))
            finally:
                os.close(high)

        self.proc.send_signal(signal.SIGTERM)
        try:
            self.proc.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            self.fail("the daemon did not exit after SIGTERM\n" + self.child_log.read_text())
        log = self.child_log.read_text(errors="replace")
        self.assertIn("Shutdown failsafe", log, "the loop unwound: the failsafe was not exercised")
        # The pty closed with the daemon: a shell that ignores SIGHUP
        # survives that, so only ``terminals.shutdown()``'s hang-up-then-kill
        # can have ended it.
        self._wait_for(
            lambda: not pinned_alive(shell), 5.0,
            "the shell to be killed",
        )


if __name__ == "__main__":
    unittest.main()
