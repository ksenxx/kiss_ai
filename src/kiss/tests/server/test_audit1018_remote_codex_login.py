# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: a machine's slow Codex device login is waited for (audit 2026-10-18).

A real local daemon and a real remote daemon registered as ``box``
whose ``codex`` (a fake on its PATH) takes longer than the link's usual
request budget to print its device code and then, like the real CLI,
stays alive waiting for the user to enter it: the forwarded
``startCodexLogin`` still brings the code back, the settings sheet's
other requests to the machine are answered meanwhile (the login travels
on a link lane of its own), and a second surface asking for the login
while the first is pending gets the same code, from the same CLI.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import stat
import tempfile
import time
from pathlib import Path

from kiss.agents.sorcar import machines as mach
from kiss.tests.conftest import posix_only, wait_for
from kiss.tests.local_ws import open_local_connection
from kiss.tests.server.test_remote_machine_settings import RemoteMachineCase

pytestmark = posix_only("the fake codex is a POSIX script")

_SLOW_LOGIN = mach.REQUEST_TIMEOUT + 4
# Run ``n`` prints code ``CODE-RUNn``, then stays alive until the stop
# file next to the script exists or its folder is gone (20 s at most).
# Either ends the slow start too.  Every run notes its pid in ``pids``
# before it first looks for the stop file, so a run the cleanup's last
# read of ``pids`` missed has seen the stop file and exits at once.
_SLOW_CODEX = f"""#!/bin/sh
here=$(dirname "$0")
go() {{ [ ! -e "$here/stop" ] && [ -d "$here" ]; }}
echo $$ >> "$here/pids" || exit 0
go || exit 0
echo "$@" >> "$here/runs"
if [ "$1" = "login" ] && [ "$2" = "--device-auth" ]; then
  n=0
  while go && [ $n -lt {int(_SLOW_LOGIN * 10)} ]; do sleep 0.1; n=$((n+1)); done
  go || exit 0
  echo "   https://auth.openai.com/codex/device"
  echo "   CODE-RUN$(wc -l < "$here/runs" | tr -d ' ')"
  n=0
  while go && [ $n -lt 200 ]; do sleep 0.1; n=$((n+1)); done
  exit 0
fi
echo "Not logged in" >&2
exit 1
"""


def _is_gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):  # gone, or the pid is another user's now
        return True
    return False


def _all_runs_gone(pids_file: Path) -> bool:
    """Whether every run noted in *pids_file* so far has exited (no note half-written)."""
    text = pids_file.read_text() if pids_file.exists() else ""
    if text and not text.endswith("\n"):
        return False
    return all(_is_gone(int(pid)) for pid in text.split())


def _stop_the_clis(bin_dir: Path) -> None:
    """Stop every run of the fake in *bin_dir*, wait for it to exit, then remove the folder.

    Runs that are still alive after 10 s keep the stop file and the
    folder, so they still end at their next look.
    """
    (bin_dir / "stop").touch()
    pids_file = bin_dir / "pids"
    exited = wait_for(lambda: _all_runs_gone(pids_file), timeout=10.0)
    assert exited, f"the fake codex runs of {bin_dir} did not exit within 10 s of the stop file"
    shutil.rmtree(bin_dir, ignore_errors=True)


class TestRemoteCodexLogin(RemoteMachineCase):
    """``startCodexLogin`` stamped ``machine`` waits for the machine's CLI."""

    async def asyncSetUp(self) -> None:
        bin_dir = Path(tempfile.mkdtemp(prefix="slow-codex-"))
        # Registered first, so it runs last: after the daemons stopped.
        self.addCleanup(_stop_the_clis, bin_dir)
        script = bin_dir / "codex"
        script.write_text(_SLOW_CODEX)
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
        self.script = script
        # The remote daemon inherits this PATH when the fixture starts it;
        # nothing else of this process is to run the fake.
        previous_path = os.environ["PATH"]
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{previous_path}"
        try:
            await super().asyncSetUp()
        finally:
            os.environ["PATH"] = previous_path

    async def test_a_slow_device_login_answers_every_surface_with_its_code(self) -> None:
        reader, writer = await open_local_connection(self.server)
        self.addCleanup(writer.close)
        started = time.monotonic()
        await self._send({"type": "startCodexLogin", "machine": "box"})
        writer.write(b'{"type":"startCodexLogin","machine":"box"}\n')
        await writer.drain()
        # Meanwhile the sheet's other requests to the machine are answered.
        config = await asyncio.wait_for(self._ask_box({"type": "getConfig"}, "configData"), 5.0)
        self.assertEqual(config.get("error", ""), "")
        login = await self._next("codexLogin", forwarded=True)
        first_time = time.monotonic() - started
        self.assertGreater(first_time, _SLOW_LOGIN - 1)
        self.assertEqual(login.get("error", ""), "")
        self.assertEqual(login["machine"], "box")
        self.assertEqual(login["code"], "CODE-RUN1")
        self.assertEqual(login["url"], "https://auth.openai.com/codex/device")
        # The second surface's request waited its turn on the login
        # lane; the machine's CLI is still alive with CODE-RUN1, so it
        # is answered with that code, at once, from the same CLI.
        second = await self._next("codexLogin", forwarded=True, reader=reader)
        self.assertLess(time.monotonic() - started - first_time, 3.0)
        self.assertEqual(second.get("error", ""), "")
        self.assertEqual(second["code"], "CODE-RUN1")
        self.assertEqual((self.script.parent / "runs").read_text().count("login"), 1)
