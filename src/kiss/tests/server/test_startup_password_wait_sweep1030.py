# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A SIGTERM during the startup wait for ``remote_password`` ends the daemon at once.

With the tunnel on and no password saved yet, ``start()`` waits up to
30 s for one to appear before deciding about the tunnel.  The wait used
to run in one executor thread: a SIGTERM (a supervisor restart, ``systemctl
stop``) cancelled the startup coroutine, but ``asyncio.run`` joins its
executor threads on the way out, so the process lived on until the
30 s poll ended (or the 30 s shutdown failsafe force-exited it).

The daemon runs in a child process with its own empty ``KISS_HOME``
(no password).  A ``sys.monitoring`` tool in the child notes the wait's
real coroutine suspending in its poll (a ``waiting`` file), returning (a
``returned`` file) and unwinding cancelled (a ``cancelled`` file); the
child is signalled once it waits, and the wait must have ended cancelled,
not by a poll that had already given up.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from kiss.tests.conftest import posix_only

DAEMON = """
import asyncio, sys
from pathlib import Path
from kiss.server.web_server import RemoteAccessServer, _wait_for_remote_password
tmp = Path(sys.argv[1])
wait = _wait_for_remote_password.__code__
events = sys.monitoring.events

def note(name, code):
    if code is wait:
        (tmp / name).touch()

def on_yield(code, offset, value):
    note("waiting", code)

def on_return(code, offset, value):
    note("returned", code)

def on_unwind(code, offset, exc):
    if isinstance(exc, asyncio.CancelledError):
        note("cancelled", code)

sys.monitoring.use_tool_id(4, "password-wait")
sys.monitoring.register_callback(4, events.PY_YIELD, on_yield)
sys.monitoring.register_callback(4, events.PY_RETURN, on_return)
sys.monitoring.register_callback(4, events.PY_UNWIND, on_unwind)
sys.monitoring.set_local_events(4, wait, events.PY_YIELD | events.PY_RETURN)
sys.monitoring.set_events(4, events.PY_UNWIND)
RemoteAccessServer(
    host="127.0.0.1", port=0, use_tunnel=True,
    url_file=tmp / "remote-url.json", local_endpoint_file=tmp / "sorcar-local.json",
    scheduler=False,
).start()
"""


@posix_only("delivers a real SIGTERM with os.kill")
class TestSigtermDuringPasswordWait(unittest.TestCase):
    """The daemon exits promptly when stopped while it waits for a password."""

    def test_sigterm_during_the_password_wait_exits_promptly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            home.mkdir()
            env = dict(os.environ, KISS_HOME=str(home), HOME=tmp)
            with open(Path(tmp) / "daemon.log", "wb") as log:
                proc = subprocess.Popen(
                    [sys.executable, "-c", DAEMON, tmp],
                    env=env, stdout=log, stderr=subprocess.STDOUT,
                )
            try:
                waiting = Path(tmp) / "waiting"
                deadline = time.monotonic() + 60.0
                while not waiting.exists():
                    self.assertIsNone(proc.poll(), "the daemon exited before the wait")
                    self.assertLess(time.monotonic(), deadline, "the wait never began")
                    time.sleep(0.01)
                self.assertIsNone(proc.poll())
                signalled = time.monotonic()
                proc.terminate()
                try:
                    proc.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    self.fail("the daemon was still running 15 s after SIGTERM")
                self.assertLess(time.monotonic() - signalled, 10.0)
                self.assertEqual(proc.returncode, 0)
                self.assertFalse((Path(tmp) / "returned").exists(), "the wait ended first")
                self.assertTrue((Path(tmp) / "cancelled").exists(), "the wait was not cancelled")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=30)


if __name__ == "__main__":
    unittest.main()
