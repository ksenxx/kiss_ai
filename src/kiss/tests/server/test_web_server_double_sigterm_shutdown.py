# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression test: a second SIGTERM during shutdown must not crash kiss-web.

The remote-access web server installs a SIGTERM handler that raises
``KeyboardInterrupt`` so ``asyncio.run`` in :meth:`RemoteAccessServer.start`
unwinds cleanly into its ``finally`` cleanup.  That cleanup calls
:meth:`RemoteAccessServer._stop_tunnel`, which blocks in
``subprocess.wait`` (an internal ``time.sleep`` loop) while terminating
``cloudflared``.

The original bug: when a *second* SIGTERM arrived during that wait — e.g.
an impatient ``pkill``/supervisor restart loop sending SIGTERM twice in
quick succession — the handler re-raised ``KeyboardInterrupt`` inside the
sleep.  That exception escaped the ``finally`` block uncaught, propagated
out of ``start()`` and ``main()``, and crashed the process with an
unhandled traceback.  Any in-flight agent task was killed abruptly
("process killed").

This test reproduces the exact sequence in a real subprocess: it stands up
a tunnel child that survives SIGTERM (so ``subprocess.wait`` genuinely
blocks), installs the production signal handlers, enters the same
try/except/finally shutdown structure as ``start()``, and then has the
parent deliver the second SIGTERM once the child saw the cleanup's
``terminate()``, i.e. while the driver waits for it.  The driver must
log the ignored signal and shut down cleanly (exit 0, print the
sentinels, emit no traceback).  Every step is announced by a marker
file and the driver's output goes to files, so no wait of the parent
can block past its deadline.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from collections.abc import Callable
from pathlib import Path

from kiss.tests.conftest import posix_only, source_pinned_env

pytestmark = posix_only("SIGTERM must reach a live handler; Windows only terminates")

_DRIVER = r"""
import logging, signal, subprocess, sys, time
from pathlib import Path

from kiss.server.web_server import RemoteAccessServer

url_file, endpoint_file, child_ready, term_seen, driver_ready = sys.argv[1:6]
logging.basicConfig(level=logging.INFO)

server = RemoteAccessServer(
    use_tunnel=False, url_file=url_file, local_endpoint_file=endpoint_file,
)

# A child that survives SIGTERM and sleeps, standing in for cloudflared.
# Its handler only touches *term_seen*, so proc.wait(timeout=5) inside
# _terminate_tunnel_proc blocks for the full grace period -- the window
# during which the second SIGTERM is delivered.  A Python child is used
# (rather than a shell ``trap``) because the shell hands SIGTERM to its
# foreground ``sleep`` child and exits.  It touches *child_ready* only
# AFTER installing its handler.
child = subprocess.Popen(
    [
        sys.executable,
        "-c",
        "import signal, time, sys; "
        "signal.signal(signal.SIGTERM, lambda *_: open(sys.argv[2], 'w').close()); "
        "open(sys.argv[1], 'w').close(); "
        "time.sleep(30)",
        child_ready,
        term_seen,
    ],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
server._tunnel_proc = child

deadline = time.monotonic() + 15.0
while not Path(child_ready).exists():
    if time.monotonic() > deadline:
        print("CHILD_NEVER_READY", flush=True)
        child.kill()
        sys.exit(3)
    time.sleep(0.02)

server._install_signal_handlers()

# The readiness marker is written INSIDE the try: the parent sends the
# first SIGTERM the instant it sees it, so a KeyboardInterrupt landing
# right after the write is still caught.
try:
    Path(driver_ready).touch()
    while True:
        time.sleep(3600)
except KeyboardInterrupt:
    print("FIRST_SIGTERM_CAUGHT", flush=True)
finally:
    server._stop_tunnel()
print("CLEAN_EXIT", flush=True)
sys.exit(0)
"""


def _exited(proc: subprocess.Popen[bytes]) -> bool:
    """Whether *proc* has exited, WITHOUT reaping it.

    An unreaped driver keeps its pid, which is its session's process
    group id, reserved, so ``killpg`` can never reach a stranger.
    """
    return os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


def _never() -> bool:
    """A condition that never holds: :func:`_wait_until` then waits for the exit."""
    return False


def _wait_until(done: Callable[[], bool], proc: subprocess.Popen[bytes], timeout: float) -> bool:
    """Return whether *done* held within *timeout* seconds, giving up once *proc* exited."""
    deadline = time.monotonic() + timeout
    while not done():
        if _exited(proc) or time.monotonic() > deadline:
            return done()
        time.sleep(0.02)
    return True


class TestDoubleSigtermShutdown(unittest.TestCase):
    """``kiss-web`` survives two SIGTERMs delivered during shutdown."""

    def test_second_sigterm_during_cleanup_does_not_crash(self) -> None:
        """A SIGTERM landing mid-cleanup is ignored; shutdown stays clean."""
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        tmp = Path(tmpdir.name)
        term_seen = tmp / "tunnel-child-terminated"
        driver_ready = tmp / "driver-ready"
        driver_path = tmp / "driver.py"
        driver_path.write_text(_DRIVER)
        files = [tmp / "remote-url.json", tmp / "sorcar-local.json"]
        files += [tmp / "tunnel-child-ready", term_seen, driver_ready]
        with open(tmp / "out", "wb") as out, open(tmp / "err", "wb") as err:
            proc = subprocess.Popen(
                [sys.executable, str(driver_path), *map(str, files)],
                stdout=out,
                stderr=err,
                env=source_pinned_env(),
                start_new_session=True,
            )
        try:
            self.assertTrue(_wait_until(driver_ready.exists, proc, 60), "driver never got ready")
            # ``os.kill``, not ``send_signal``: the latter polls, which
            # would reap an exited driver before the ``killpg`` below.
            os.kill(proc.pid, signal.SIGTERM)
            self.assertTrue(
                _wait_until(term_seen.exists, proc, 30), "the cleanup never terminated the child"
            )
            os.kill(proc.pid, signal.SIGTERM)
            _wait_until(_never, proc, 30)  # until the driver exits
        finally:
            # Whatever is left of the session goes, the driver's child
            # included when the driver itself exited early; only then is
            # the driver reaped.  macOS refuses (EPERM) a group whose
            # only member left is the exited driver.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait(timeout=10)
        stdout = (tmp / "out").read_text()
        stderr = (tmp / "err").read_text()
        detail = f"\nstdout={stdout!r}\nstderr={stderr!r}"
        self.assertEqual(proc.returncode, 0, "driver exited uncleanly" + detail)
        self.assertIn("FIRST_SIGTERM_CAUGHT", stdout, detail)
        self.assertIn("CLEAN_EXIT", stdout, "driver did not complete cleanup" + detail)
        self.assertIn("SIGTERM during shutdown ignored", stderr, detail)
        self.assertNotIn("Traceback", stderr, "unhandled traceback" + detail)
        self.assertNotIn("KeyboardInterrupt", stderr)


if __name__ == "__main__":
    unittest.main()
