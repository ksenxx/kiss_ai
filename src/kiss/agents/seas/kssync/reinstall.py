# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The install step of ``/kssync``: preserve each machine's own installation type.

Standalone ``/install`` always requests a development install over ssh.
Use its checkout search, ssh runner and output redaction here, but decide
whether to pass ``--dev`` by the same probe as ``/sync_history_and_memory``.

A customer's install deletes its source code, so its machine usually has
no clone to install from, and without credentials for the private
repository it cannot make one either. A customer's machine without a
clone is sent the files of this machine's checkout over its ssh login and
installs those in the same ssh session, as the Linux installer installs
the payload it carries (:data:`INSTALL_PAYLOAD`). Which files those are
is the checkout's own script to say (:data:`STAGE_PAYLOAD`), as what an
install does is its ``install.sh`` to say: this module runs in a daemon
that loaded it before the sync step brought the commits it installs.

Every machine's install runs at the same time (:func:`at_once`).
"""

from __future__ import annotations

import shlex
import subprocess
import tempfile
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

from kiss.agents.seas.install import install_sea as install
from kiss.agents.seas.sync_history_and_memory.peer_sync import HOME_CANDIDATES, home_probe
from kiss.agents.sorcar.machines import Machine, load_machines
from kiss.core.config import DEV_INSTALL_MARK, dev_install, machine_home
from kiss.core.processes import find_bash, run_process_group
from kiss.core.tool_interrupt import call_without_injection

STAGE_TIMEOUT_SECONDS = 600
"""How long the making of a payload may take."""

PAYLOAD_DIR = '"$HOME"/.kiss/kiss_pkg'
"""Shell word naming where a customer's machine unpacks the files it is sent.

The directory the Linux, Mac and Windows installers unpack their payload
into (``scripts/linux-run/header.sh``), in ``~/.kiss`` whatever the
brand's home: ``install.sh`` knows it as a copy an installer made, and
every customer's install deletes it when the app is installed.
"""

STAGE_PAYLOAD = '"$BASH" {checkout}/scripts/customer-payload.sh {folder}'
"""Bash that writes ``payload.tar.gz`` in a folder and prints the commit it holds.

It runs the checkout's own ``scripts/customer-payload.sh``. The archive
is the one ``scripts/build-linux-run.sh --enterprise`` puts in an
installer: the files ``install.sh`` installs, as they are in the
checkout, with the commit ``stage_payload`` stamps them with. The private
package is among them, so a customer has the enterprise apps, and gets in
without the machine's password once signed in at the KISS tunnel server.
They are tracked files, which an install that runs in the checkout at the
same time does not change.

What a customer is sent is the checkout's to say, and no rule of it is
kept here: ``/kssync`` runs in a daemon that loaded this module before
the sync step brought the commits it installs, so a rule kept here is the
one of the commit before. On 2026-12-27 the rule was here, and a daemon
that had loaded it without the private package sent two customers the
commit that puts the package in their installs, without the package. A
checkout from before the script has none to run: no payload is made of
it, and the report says so.
"""

INSTALL_PAYLOAD = """\
mkdir -p "$HOME"/.kiss && exec 9>> "$HOME"/.kiss/.update.lock || exit 1
perl -e 'use Fcntl qw(:flock); open(my $f, ">&=", 9) or exit 2;
         exit(flock($f, LOCK_EX | LOCK_NB) ? 0 : 1)' || {{
    echo "an install or update is running on the machine"; exit 1
}}
echo "$$" > "$HOME"/.kiss/.update.lock
rm -rf {payload} && mkdir {payload} && tar -xzof - -C {payload} || exit 1
KISS_UPDATE_LOCK_HELD=1 KISS_HOME={home} KISS_DEV_INSTALL= \\
    bash {payload}/install.sh --non-interactive < /dev/null
"""
"""Shell that unpacks the archive it reads into :data:`PAYLOAD_DIR` and installs it.

What the Linux installer does with the archive it carries
(``scripts/linux-run/header.sh``): it takes the update lock every
installer holds while it works, replaces the payload, and runs its
``install.sh`` under that lock. One ssh session does all of it, so the
installer that runs is the one just sent, never what an earlier install
left in the directory.
"""


@dataclass(frozen=True)
class Install:
    """What the checkout search found on one machine."""

    home: str
    """Shell word naming the machine's KISS home."""

    dev: bool
    """Whether that home holds a development install."""

    checkout: str
    """The machine's own clone of the private repository, "" when it has none."""


def reinstall_machines() -> str:
    """Reinstall here and on each registered ssh machine at once, keeping dev or customer mode.

    Returns:
        One report per machine, including the install mode, checkout and
        last lines of installer output, or the reason it could not run.
    """
    return "\n\n".join(at_once(_reinstall, [None, *load_machines()]))


def at_once[S, T](step: Callable[[S, threading.Event], T], targets: Sequence[S]) -> list[T]:
    """Run *step* for every one of *targets* at the same time, each on a thread of its own.

    A Stop is an exception raised in the calling thread between two wait
    slices; the event then tells every worker to end its command. The
    pool's and the futures' locks are taken without injection, as
    :func:`~kiss.agents.seas.install.install_sea.install_on_machines` does.

    Returns:
        What *step* returned for each target, in the order of *targets*.
    """
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=len(targets) or 1) as pool:
        try:
            runs = [call_without_injection(pool.submit, step, target, stop) for target in targets]
            while call_without_injection(wait, runs, timeout=install.STOP_POLL_SECONDS).not_done:
                pass
        finally:
            call_without_injection(stop.set)
    return [run.result() for run in runs]


def head_of(machine: Machine | None) -> str:
    """Return how a report names *machine*; ``None`` is this machine."""
    return "This machine" if machine is None else f"{machine.name} ({machine.ssh or 'no ssh'})"


def run_on(
    machine: Machine | None, command: str, timeout: int, stop: threading.Event
) -> subprocess.CompletedProcess[str]:
    """Run the same shell command on this machine (``None``) or over the registered ssh login.

    Raises:
        FileNotFoundError: When this machine has no Bash.
        subprocess.TimeoutExpired: At the timeout.
        install.InstallStopped: When *stop* is set before the command has ended.
    """
    if machine is not None:
        return install._ssh(machine.ssh, command, timeout, stop)
    bash = find_bash()
    if bash is None:
        raise FileNotFoundError("A local install requires Bash (Git Bash on Windows).")
    return run_process_group(
        [bash, "-c", command], timeout, between_slices=partial(install._raise_if_stopped, stop),
    )


def find_install(machine: Machine | None, stop: threading.Event) -> Install | str:
    """Return the KISS home, the mode and the checkout of one machine; ``None`` is this machine.

    Returns:
        The :class:`Install`, or the reason it could not be read.
    """
    search = install.FIND_CHECKOUTS
    try:
        if machine is not None:
            if not machine.ssh:
                return "registered by URL, not as an ssh login; skipped."
            probe = home_probe(urlsplit(machine.url).port, HOME_CANDIDATES)
            # One ssh round trip. NULs fence the probe's one or two lines off
            # from what the login writes before it (stderr is folded into
            # stdout) and from the checkout listing, which can be empty.
            search = f"printf '\\0' && {probe} && printf '\\0' && {search}"
        found = run_on(machine, search, install.SEARCH_TIMEOUT_SECONDS, stop)
        if found.returncode:
            reason = install.output_tail(found.stdout + (found.stderr or "")) or found.returncode
            return f"checkout search: {reason}"
        listing = found.stdout
        if machine is None:
            home = shlex.quote(str(machine_home().absolute()))
            dev = dev_install()
        else:
            _, answer, listing = listing.split("\0", 2)
            name, _, mark = answer.strip().partition("\n")
            if name in ("", ".", "..") or "/" in name or mark not in ("", DEV_INSTALL_MARK):
                return "unexpected KISS home from the ssh login; skipped."
            home = f'"$HOME"/{shlex.quote(name)}'
            dev = bool(mark)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return str(exc)
    return Install(home, dev, install.find_checkout(listing))


def _reinstall(machine: Machine | None, stop: threading.Event) -> str:
    """Install one machine from its checkout, a customer's without one from this machine's."""
    head = head_of(machine)
    found = find_install(machine, stop)
    if isinstance(found, str):
        return f"{head}: FAILED: {found}"
    checkout = found.checkout
    if machine is not None and not found.dev and not checkout:
        return _install_payload(machine, found.home, stop)
    if not checkout:
        return f"{head}: FAILED: no clone of {install.PRIVATE_REPO_URL} with install.sh."
    # An inherited KISS_DEV_INSTALL would silently turn a customer's
    # install into a developer's. Don't force --customer either: the
    # installer must still protect a development checkout from deletion.
    command = (
        f"cd {shlex.quote(checkout)} && KISS_HOME={found.home} KISS_DEV_INSTALL= "
        "./install.sh --non-interactive" + (" --dev" if found.dev else "")
    )
    try:
        done = run_on(machine, command, install.INSTALL_TIMEOUT_SECONDS, stop)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"{head}: FAILED: {exc}"
    status = "ok" if done.returncode == 0 else f"FAILED: install.sh exited {done.returncode}"
    mode = "development" if found.dev else "customer"
    output = install.output_tail(done.stdout + (done.stderr or ""))
    return f"{head}: {status} ({mode}) in {checkout}\n{output}"


def _install_payload(machine: Machine, home: str, stop: threading.Event) -> str:
    """Send *machine*, a customer's without source code, this machine's checkout and install it.

    Args:
        machine: A registered machine with an ssh login.
        home: Shell word naming the machine's KISS home.
        stop: Set by the caller to end the commands.

    Returns:
        A report line as :func:`_reinstall` writes it, naming the commit sent.
    """
    head = head_of(machine)
    mine = find_install(None, stop)
    checkout = mine.checkout if isinstance(mine, Install) else ""
    if not checkout:
        return (
            f"{head}: FAILED: a customer install keeps no source code, and this machine has "
            f"no clone of {install.PRIVATE_REPO_URL} to send it."
        )
    try:
        with tempfile.TemporaryDirectory() as folder:
            stage = STAGE_PAYLOAD.format(checkout=shlex.quote(checkout), folder=shlex.quote(folder))
            staged = run_on(None, stage, STAGE_TIMEOUT_SECONDS, stop)
            if staged.returncode:
                reason = install.output_tail(staged.stdout + staged.stderr)
                return f"{head}: FAILED: no payload could be made of {checkout}\n{reason}"
            with open(Path(folder) / "payload.tar.gz", "rb") as archive:
                done = install._ssh(
                    machine.ssh, INSTALL_PAYLOAD.format(payload=PAYLOAD_DIR, home=home),
                    install.INSTALL_TIMEOUT_SECONDS, stop, archive.fileno(),
                )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"{head}: FAILED: {exc}"
    failed = f"FAILED: unpack and install exited {done.returncode}"
    status = failed if done.returncode else "ok"
    sent = f"sent commit {staged.stdout.strip()} of {checkout}"
    output = install.output_tail(done.stdout)
    return f"{head}: {status} (customer) in ~/.kiss/kiss_pkg, {sent}\n{output}"
