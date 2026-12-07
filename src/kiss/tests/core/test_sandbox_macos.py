# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the kernel sandbox around a guest's programs (macOS).

``test_sandbox.py`` runs the Linux launcher; here a real program runs
under the Seatbelt profile (``sandbox._seatbelt_profile``).  Seatbelt
refuses two things without the error Linux has for them: a UDP socket
can be made, and nothing is sent through it; a mode with the
set-user-ID bit is set, without the bit.  The self-test has to take
both for the refusals they are, or no guest runs on a Mac.  The test
looks at both from outside the sandbox as well, after the same program
has shown, unconfined, that the datagram arrives and the bit is kept.

Not reached: the self-test's answer where a datagram is sent or the bit
is kept inside the sandbox, which takes a profile that does not hold,
and the probe ending on a mode it cannot read after the ``chmod`` went
through, which takes a file system that fails.
"""

from __future__ import annotations

import os
import socket
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from kiss.core import sandbox

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="the Seatbelt profile needs a Mac")

PROGRAM = """
import os, socket, sys
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
    try:
        s.sendto(b"x", ("127.0.0.1", int(sys.argv[1])))
    except OSError as error:
        print(type(error).__name__)
open("made", "w").close()
os.chmod("made", 0o4755)
"""
"""Sends a datagram to the port it is given and makes a set-user-ID file in its folder."""


def test_this_mac_can_sandbox_and_what_seatbelt_lets_through_does_nothing(tmp_path: Path) -> None:
    """The self-test passes; confined, no datagram arrives and no set-user-ID bit is kept."""
    assert sandbox.available() == ""
    root = tmp_path.resolve()
    work = root / "work"
    work.mkdir()
    made = work / "made"
    policy = sandbox.policy_for("ada@example.com", root / "home", str(work), str(root / "scratch"))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.settimeout(5)
        port = str(listener.getsockname()[1])
        program = [os.path.realpath(sys.executable), "-I", "-S", "-c", PROGRAM, port]
        subprocess.run(program, cwd=work, check=True, timeout=60)
        assert listener.recv(1) == b"x"
        assert stat.S_IMODE(made.stat().st_mode) == 0o4755
        made.unlink()
        done = subprocess.run(
            sandbox.wrap(program, policy),
            env={}, cwd=work, capture_output=True, text=True, timeout=60,
        )
        assert (done.returncode, done.stdout) == (0, "PermissionError\n"), done.stderr
        listener.settimeout(1)
        with pytest.raises(TimeoutError):
            listener.recv(1)
    assert stat.S_IMODE(made.stat().st_mode) == 0o755
