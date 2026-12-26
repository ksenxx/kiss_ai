# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The ``ssh`` programs the sync suites put on the sandbox PATH.

:func:`log_in_to` and :func:`dial` put the real client there, sent to a
server or a port of the test's; :data:`FAKE_SSH` is the bash stand-in for
the faults no server can be made to produce.
"""

import getpass
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path

from kiss.tests.ssh_server import SshServer

# The real client, which logs in to the tests' private sshd.
REAL_SSH = shutil.which("ssh") or ""

# What the real client says of a port that is bound and never listened on, where a
# test sends it (:func:`dial`) for a connection that is dead.  Linux refuses a
# connection to such a port; macOS drops it, and the client gives up when its
# ``ConnectTimeout`` has passed.
NO_LISTENER = "Operation timed out" if sys.platform == "darwin" else "Connection refused"

# ssh accepts its options before the destination; a caller may add ``-p``.  The
# "remote" session runs in ``$REMOTE_HOME`` and, like a real ssh session, does not
# inherit the caller's ``KISS_HOME``.
FAKE_SSH = """#!/bin/bash
while [ $# -gt 0 ]; do
    case "$1" in
        -o|-p|-i|-l|-F|-c) shift 2 ;;
        -*) shift ;;
        *) break ;;
    esac
done
shift                       # drop the user@host argument
export HOME="$REMOTE_HOME"
unset KISS_HOME
exec bash -c "$*"
"""


def install_program(bindir: Path, name: str, text: str) -> None:
    """Write an executable script named *name* into *bindir*.

    Args:
        bindir: The sandbox's PATH directory.
        name: The program name, such as ``"ssh"``.
        text: The script, starting with its ``#!`` line.
    """
    path = bindir / name
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def dial(bindir: Path, port: int) -> str:
    """Make the ``ssh`` of *bindir* the real client sent to *port* on the loopback.

    For a port where no ``sshd`` answers: the client reads no
    configuration and keeps no known hosts.

    Args:
        bindir: The sandbox's PATH directory.
        port: The port every login dials.

    Returns:
        The remote for a run to name.
    """
    install_program(
        bindir,
        "ssh",
        f"#!/bin/bash\nexec {shlex.quote(REAL_SSH)} -F /dev/null -p {port}"
        ' -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "$@"\n',
    )
    return "127.0.0.1"


def log_in_to(bindir: Path, server: SshServer, home: Path) -> str:
    """Make the ``ssh`` of *bindir* the real client logging in to *server*.

    The scripts give the client no option, so the ones a login to the
    test server takes (its port, and the key and known-hosts file of
    ``server.config``) come from a wrapper that runs the real client
    with them.  A first login is made here: it records the server's host
    key, so that the client warns of a new host in no login of the test,
    and it is checked to land in *home*, not in this user's.

    Args:
        bindir: The sandbox's PATH directory.
        server: The ``sshd`` that plays the remote.
        home: The ``HOME`` *server* gives its sessions.

    Returns:
        The remote for a run to name.
    """
    target = f"{getpass.getuser()}@{server.host}"
    install_program(
        bindir,
        "ssh",
        f"#!/bin/bash\nexec {shlex.quote(REAL_SSH)} -F {shlex.quote(str(server.config))}"
        f' -p {server.port} -o BatchMode=yes -o StrictHostKeyChecking=no "$@"\n',
    )
    login = subprocess.run(
        [str(bindir / "ssh"), target, 'printf %s "$HOME"'],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert login.stdout == str(home), login.stderr
    return target
