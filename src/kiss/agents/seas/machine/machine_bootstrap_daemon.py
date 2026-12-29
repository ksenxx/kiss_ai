# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``machine_bootstrap_daemon``: install Sorcar on an SSH machine, or start its stopped daemon.

``machine_add user@host`` fails with ``no Sorcar daemon is running on
user@host`` both where Sorcar was never installed and where its daemon
(``kiss-web``) is stopped, and with ``did not answer: it is not
running`` where a daemon that was killed left its endpoint file.  The
tool tells installed from not installed in one login and, told to
(``confirm``):

* not installed: fetches the public bootstrap installer of the
  README's one-liner (:data:`INSTALL_URL`) and runs it there, as the
  daemon's own Update button runs it; the installer registers and
  starts the daemon itself;
* installed and stopped: starts the daemon through what ``install.sh``
  registered it as on that machine: the LaunchAgent :data:`LABEL` on
  macOS, the systemd user unit :data:`UNIT` where the login reaches the
  user's systemd, else the launcher ``<home>/<app>/.venv/bin/kiss-web``
  as a detached process.  The service is started as it is registered:
  writing the unit or the LaunchAgent anew is the installer's work.

Either way the tool then waits, as ``install.sh`` does, until the
machine's endpoint file names a live daemon, and returns the end of the
daemon's log when none comes up (a remote password in it is left out,
as ``/install`` leaves it out).
"""

from __future__ import annotations

from kiss.agents.seas.install.install_sea import INSTALL_TIMEOUT_SECONDS, output_tail
from kiss.agents.seas.machine.machine_remote import (
    EACH_HOME,
    FIND_DAEMON,
    LOGIN_SECONDS,
    reason,
    run_script,
)
from kiss.agents.sorcar.machines import MachineError, normalize_ssh

UNIT = "kiss-web.service"
"""The systemd user unit ``install.sh`` registers the daemon as (``~/.config/systemd/user``)."""

LABEL = "com.kiss.web-server"
"""The LaunchAgent ``install.sh`` registers the daemon as (``~/Library/LaunchAgents``)."""

INSTALL_URL = "https://raw.githubusercontent.com/ksenxx/kiss_ai/main/scripts/install.sh"
"""The bootstrap installer of the README (``curl -fsSL <url> | bash``)."""

START_SECONDS = 90
"""Seconds a started daemon gets to publish its endpoint file, as ``install.sh`` gives it."""

LOG = "kiss-web-stderr.log"
"""The file of its home an installed daemon's standard error goes to."""

MARK = "sorcar:"
"""What a line the tool's own shell prints for it begins with, among a login shell's words."""

_LOOK = (
    FIND_DAEMON
    + "l=; s=; " + EACH_HOME
    + 'for x in "$d"/*/.venv/bin/kiss-web; do '
    '[ -x "$x" ] && { l="$x"; s="$d"; break 2; }; done; done; '
    'w=; if [ "$(uname -s)" = Darwin ] && [ -x "$(sed -n '
    '"/<key>ProgramArguments<\\/key>/{n;n;s/.*<string>\\(.*\\)<\\/string>.*/\\1/p;}" '
    f'"$HOME/Library/LaunchAgents/{LABEL}.plist" 2>/dev/null)" ]; then w=launchd; '
    'elif [ -x "$(sed -n "s/^ExecStart=\\([^ ]*\\).*/\\1/p" '
    f'"$HOME/.config/systemd/user/{UNIT}" 2>/dev/null)" ] '
    "&& systemctl --user show-environment >/dev/null 2>&1; then w=systemd; "
    'elif [ -n "$l" ]; then w=direct; fi; '
)
"""Shell that looks at the machine's Sorcar and changes nothing.

It leaves the running daemon's home and pid in ``h`` and ``p``
(:data:`FIND_DAEMON`), the launcher of the installed app in ``l`` and
that app's home in ``s``, and in ``w`` how ``install.sh`` would start
the daemon here: ``launchd``, ``systemd`` (only where ``systemctl
--user`` answers, its own test), ``direct`` (the launcher alone), or
nothing when no Sorcar is installed.  A LaunchAgent or a unit counts
while the launcher it names (read as ``install.sh`` reads it back) is a
program: one left behind by an installation that was deleted starts
nothing.
"""

_TELL = (
    f'echo "{MARK}home=$h"; echo "{MARK}pid=$p"; echo "{MARK}start=$w"; '
    f'echo "{MARK}launcher=$l"; '
    f"if command -v curl >/dev/null 2>&1; then echo {MARK}fetch=curl; "
    f"elif command -v wget >/dev/null 2>&1; then echo {MARK}fetch=wget; fi"
)
"""Shell that prints what :data:`_LOOK` found, and which downloader the machine has."""

_WAIT = (
    f"n=0; while [ $n -lt {START_SECONDS} ]; do "
    + FIND_DAEMON
    + f'[ -n "$h" ] && {{ echo "{MARK}home=$h"; echo "{MARK}pid=$p"; exit 0; }}; '
    '[ -n "$c" ] && { kill -0 "$c" 2>/dev/null || break; }; sleep 1; n=$((n+1)); done; '
    + EACH_HOME
    + f'[ -f "$d/{LOG}" ] || continue; echo "No daemon came up. Its log $d/{LOG} ends:"; '
    f'tail -n 14 "$d/{LOG}"; exit 7; done; '
    f'echo "No daemon came up, and it left no log ({LOG})."; exit 7'
)
"""Shell that waits for a live daemon and prints its home and pid as its last two lines.

It gives up after :data:`START_SECONDS`, or as soon as the process
``c`` (the launcher it started; empty for a service) is gone, and then
prints the end of the daemon's log and exits with status 7.
"""

_START = (
    _LOOK
    + 'c=; if [ -z "$h" ]; then case "$w" in '
    f"launchd) u=$(id -u); launchctl enable gui/$u/{LABEL} 2>/dev/null; "
    f'launchctl bootstrap gui/$u "$HOME/Library/LaunchAgents/{LABEL}.plist" 2>/dev/null; '
    f"launchctl kickstart gui/$u/{LABEL} 2>&1 || exit 9;; "
    f"systemd) systemctl --user start {UNIT} 2>&1 || exit 9;; "
    'direct) cd; nohup "$l" >> "$s/kiss-web-stdout.log" '
    f'2>> "$s/{LOG}" < /dev/null & c=$! ;; '
    '*) echo "There is nothing to start."; exit 8;; esac; fi; '
    + _WAIT
)
"""Shell that starts the stopped daemon as :data:`_LOOK` says, then waits for it (:data:`_WAIT`).

Exit status 9: the service manager refused, and said why; 8: there is
nothing to start (the installation went away since it was looked at).
"""

_INSTALL = (
    "if command -v curl >/dev/null 2>&1; then "
    f"s=$(curl -fsSL --connect-timeout 30 --max-time 300 {INSTALL_URL}); "
    f"else s=$(wget -qO- -t 1 -T 30 {INSTALL_URL}); fi "
    '&& printf "%s\\n" "$s" | KISS_NONINTERACTIVE=1 bash 2>&1'
)
"""Shell that fetches the bootstrap installer whole and then runs it without a terminal.

The command of the daemon's Update button when its checkout is gone
(``RemoteAccessServer._run_update``): nothing of a download that was
cut short is run.
"""

_HOW = {
    "launchd": f"its LaunchAgent {LABEL}",
    "systemd": f"its systemd user unit {UNIT}",
    "direct": "its launcher {launcher}, which no service manager runs there",
}
"""How the daemon is started, by what :data:`_LOOK` left in ``w``."""


def machine_bootstrap_daemon(address: str, confirm: bool = False) -> str:
    """Find out whether Sorcar is installed and running on an SSH machine; install or start it.

    For a ``machine_add`` that failed with ``no Sorcar daemon is running
    on`` or ``did not answer: it is not running``.  Without *confirm*
    nothing on the other machine is changed: the result says whether
    Sorcar is not installed there, installed with a stopped daemon, or
    running.

    Args:
        address: The machine's login, ``user@host`` or ``user@host:port``.
        confirm: True, only after the user agreed, installs Sorcar with
            its public installer when it is not installed (a download
            of about 1 GB that takes several minutes), or starts the
            stopped daemon of an installed one, and waits for the daemon.

    Returns:
        What was found and done, and what to do next: call ``machine_add``
        again, ask the user for the confirmation, or the end of the
        installer's output or of the daemon's log when it did not work.
    """
    try:
        ssh = normalize_ssh(address)
        looked = run_script(ssh, _LOOK + _TELL)
    except MachineError as exc:
        return f"Nothing done: {exc}"
    if looked.returncode != 0:
        return f"Nothing done: ssh {ssh} failed: {reason(looked)}"
    found = _fields(looked.stdout)
    if found["home"]:
        return (
            f"Sorcar's daemon is running on {ssh} (pid {found['pid']}, home {found['home']}): "
            "there is nothing to install or start. Call machine_add again."
        )
    if found["start"]:
        how = _HOW[found["start"]].format(launcher=found["launcher"])
        if not confirm:
            return (
                f"Sorcar is installed on {ssh} and its daemon is not running; it is started "
                f"through {how}. Nothing was changed. Ask the user whether to start it; after a "
                "yes call this tool again with confirm=True."
            )
        return _change(ssh, _START, START_SECONDS + LOGIN_SECONDS, f"Started through {how}.")
    if not found["fetch"]:
        return (
            f"Sorcar is not installed on {ssh}, and the machine has neither curl nor wget to "
            "fetch its installer with. Nothing was changed. Ask the user to install curl "
            "there, then call this tool again."
        )
    if not confirm:
        return (
            f"Sorcar is not installed on {ssh}: no kiss-web service ({UNIT}, {LABEL}) and no "
            "kiss-web launcher in a Sorcar home. Nothing was changed. Ask the user whether to "
            f"install it with the public installer ({INSTALL_URL}; it downloads about 1 GB and "
            "takes several minutes); after a yes call this tool again with confirm=True."
        )
    return _change(ssh, _INSTALL + " || exit; c=; " + _WAIT, INSTALL_TIMEOUT_SECONDS, "Installed.")


def _fields(printed: str) -> dict[str, str]:
    """Return what the :data:`MARK` lines ``key=value`` of *printed* tell, by key.

    The last of each key, empty for none; what else a login shell
    printed before or after them is passed over.
    """
    found: dict[str, str] = dict.fromkeys(("home", "pid", "start", "launcher", "fetch"), "")
    for line in printed.splitlines():
        key, _, value = line.removeprefix(MARK).partition("=")
        if line.startswith(MARK) and key in found:
            found[key] = value
    return found


def _change(ssh: str, script: str, timeout: float, did: str) -> str:
    """Run the *script* that starts or installs the daemon of *ssh*; return what came of it.

    Args:
        ssh: The machine's login.
        script: The shell that changes the machine and ends in :data:`_WAIT`.
        timeout: Seconds the login may take.
        did: What the script did when it worked, as the result's first sentence.
    """
    try:
        done = run_script(ssh, script, timeout)
    except MachineError as exc:
        return (
            f"Not finished: {exc}. What was begun on {ssh} may still be running: call this "
            "tool again without confirm to see whether its daemon came up."
        )
    if done.returncode == 0:
        found = _fields(done.stdout)
        return (
            f"{did} Sorcar's daemon is running on {ssh} (pid {found['pid']}, home "
            f"{found['home']}). Call machine_add again."
        )
    return (
        f"No Sorcar daemon is running on {ssh} after that (exit status {done.returncode}). "
        f"What the machine said last:\n{output_tail(done.stdout + done.stderr)}"
    )
