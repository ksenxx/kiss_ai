# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""What the bootstrap tools of ``/machine`` share: one ``ssh`` login that runs a shell script.

Each of ``machine_bootstrap_ssh``, ``machine_bootstrap_daemon`` and
``machine_setup_tunnel`` looks at another machine, and changes it when
told to, through :func:`run_script`: the login of
:func:`kiss.agents.sorcar.machines.ssh_command` (key-based,
``BatchMode``, the ssh configuration of ``$KISS_SSH_CONFIG`` when it
names one), no port forward and nothing left running on either side.
"""

from __future__ import annotations

import subprocess
import tempfile

from kiss.agents.sorcar.local_endpoint import LOCAL_ENDPOINT_FILE
from kiss.agents.sorcar.machines import MachineError, ssh_command
from kiss.core.brand import HOME_DIR
from kiss.core.processes import run_process_group

LOGIN_SECONDS = 30.0
"""Seconds a login that only looks may take (``ssh`` gives the connection 10 of them)."""

EACH_HOME = (
    f'for d in "$KISS_HOME" "$HOME/{HOME_DIR}" "$HOME"/.*; do '
    'case "$d" in ""|*/.|*/..) continue;; esac; '
)
"""The head of a shell loop over the homes a Sorcar of the machine may have, each as ``d``.

The homes :data:`kiss.agents.sorcar.machine_inbox.REQUEST_COMMAND`
searches: ``$KISS_HOME``, the local brand's home, every other ``~/.*``.
The loop's body and its ``done`` follow.
"""

FIND_DAEMON = (
    "h=; p=; a=; " + EACH_HOME
    + f'[ -f "$d/{LOCAL_ENDPOINT_FILE}" ] || continue; '
    f'p=$(sed -n "s/^ *\\"pid\\": *\\([0-9]*\\),*$/\\1/p" "$d/{LOCAL_ENDPOINT_FILE}"); '
    '[ -n "$p" ] && kill -0 "$p" 2>/dev/null && { a=$(ps -o args= -p "$p" 2>/dev/null); '
    'case "$a" in ""|*kiss*) h="$d"; break;; esac; }; p=; a=; '
    "done; "
)
"""Shell that finds the machine's running daemon: its home in ``h``, pid in ``p``, command in ``a``.

All three are empty when no daemon runs.  A home (:data:`EACH_HOME`)
counts when the ``pid`` of its endpoint file is alive and the command
line of that process names ``kiss`` (the launcher ``kiss-web``, or a
module of the package): a daemon that was killed leaves the file
behind, and after a reboot its pid is another program's.  Where ``ps``
tells no command line, the live pid alone counts and ``a`` is empty.
"""


def run_script(
    ssh: str, script: str, timeout: float = LOGIN_SECONDS, stdin: str = "",
) -> subprocess.CompletedProcess[str]:
    """Run the POSIX shell *script* in one login to *ssh*.

    The login shell sees one single-quoted string, as it does for
    :data:`kiss.agents.sorcar.machine_inbox.REQUEST_COMMAND`: *script*
    holds no single quote, and no ``!`` but one a blank follows (csh
    expands history even in quotes, never before a blank).

    Args:
        ssh: The login, ``user@host[:port]``.
        script: The script ``sh -c`` runs there.
        timeout: Seconds the login may take; it is killed after them.
        stdin: The text the script reads from its standard input.

    Returns:
        The finished login: what the script printed and its exit status
        (255 when ``ssh`` itself failed).

    Raises:
        MachineError: When the login is not over after *timeout*
            seconds (it is killed; what it started on the machine may
            go on), or ``ssh`` cannot be run.
    """
    with tempfile.TemporaryFile("w+", encoding="utf-8") as fed:
        fed.write(stdin)
        fed.seek(0)
        try:
            return run_process_group(
                ssh_command(ssh, command=f"sh -c '{script}'"), timeout, stdin=fed.fileno(),
            )
        except subprocess.TimeoutExpired as exc:
            raise MachineError(f"ssh {ssh} did not answer in time ({timeout:g} s)") from exc
        except OSError as exc:
            raise MachineError(f"ssh {ssh} failed: {exc}") from exc


def reason(done: subprocess.CompletedProcess[str]) -> str:
    """Return why the login *done* failed.

    The last line that ``ssh`` or the script wrote to standard error
    (``user@host: Permission denied (publickey).``); the exit status
    when it wrote none.
    """
    lines = done.stderr.strip().splitlines()
    return lines[-1] if lines else f"exit status {done.returncode}"
