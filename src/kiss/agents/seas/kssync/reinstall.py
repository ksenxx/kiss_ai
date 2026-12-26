# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The install step of ``/kssync``: preserve each machine's own installation type.

Standalone ``/install`` always requests a development install over ssh.
Use its checkout search, ssh runner and output redaction here, but decide
whether to pass ``--dev`` by the same probe as ``/sync_history_and_memory``.
"""

from __future__ import annotations

import shlex
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from urllib.parse import urlsplit

from kiss.agents.seas.install import install_sea as install
from kiss.agents.seas.sync_history_and_memory.peer_sync import HOME_CANDIDATES, home_probe
from kiss.agents.sorcar.machines import Machine, load_machines
from kiss.core.config import DEV_INSTALL_MARK, dev_install, machine_home
from kiss.core.processes import find_bash, run_process_group


def reinstall_machines() -> str:
    """Reinstall here and on each registered ssh machine, keeping dev or customer mode.

    Returns:
        One report per machine, including the install mode, checkout and
        last lines of installer output, or the reason it could not run.
    """
    registered = load_machines()
    stop = threading.Event()
    # The local install runs in the tool thread, where a Stop interrupts
    # run_process_group. Signal the ssh workers before waiting for them.
    with ThreadPoolExecutor(max_workers=len(registered) or 1) as pool:
        try:
            runs = [pool.submit(_reinstall, machine, stop) for machine in registered]
            local = _reinstall(None, stop)
            while wait(runs, timeout=install.STOP_POLL_SECONDS).not_done:
                pass
        finally:
            stop.set()
    return "\n\n".join([local, *(run.result() for run in runs)])


def _run(
    machine: Machine | None, command: str, timeout: int, stop: threading.Event
) -> subprocess.CompletedProcess[str]:
    """Run the same shell command locally or over the registered ssh login."""
    if machine is None:
        bash = find_bash()
        if bash is None:
            raise FileNotFoundError("A local install requires Bash (Git Bash on Windows).")
        return run_process_group([bash, "-c", command], timeout)
    return install._ssh(machine.ssh, command, timeout, stop)


def _reinstall(machine: Machine | None, stop: threading.Event) -> str:
    """Find one private checkout and install it; ``None`` means this machine."""
    head = "This machine"
    try:
        search = install.FIND_CHECKOUTS
        if machine is not None:
            head = f"{machine.name} ({machine.ssh or 'no ssh'})"
            if not machine.ssh:
                return f"{head}: FAILED: registered by URL, not as an ssh login; skipped."
            probe = home_probe(urlsplit(machine.url).port, HOME_CANDIDATES)
            # One ssh round trip. NULs fence the probe's one or two lines off
            # from what the login writes before it (stderr is folded into
            # stdout) and from the checkout listing, which can be empty.
            search = f"printf '\\0' && {probe} && printf '\\0' && {search}"
        found = _run(machine, search, install.SEARCH_TIMEOUT_SECONDS, stop)
        if found.returncode:
            reason = install._tail(found.stdout + (found.stderr or "")) or found.returncode
            return f"{head}: FAILED: checkout search: {reason}"
        listing = found.stdout
        if machine is None:
            home = shlex.quote(str(machine_home().absolute()))
            dev = dev_install()
        else:
            _, answer, listing = listing.split("\0", 2)
            name, _, mark = answer.strip().partition("\n")
            if name in ("", ".", "..") or "/" in name or mark not in ("", DEV_INSTALL_MARK):
                return f"{head}: FAILED: unexpected KISS home from the ssh login; skipped."
            home = f'"$HOME"/{shlex.quote(name)}'
            dev = bool(mark)
        checkout = install.find_checkout(listing)
        if not checkout:
            return f"{head}: FAILED: no clone of {install.PRIVATE_REPO_URL} with install.sh."
        # An inherited KISS_DEV_INSTALL would silently turn a customer's
        # install into a developer's. Don't force --customer either: the
        # installer must still protect a development checkout from deletion.
        command = (
            f"cd {shlex.quote(checkout)} && KISS_HOME={home} KISS_DEV_INSTALL= "
            "./install.sh --non-interactive" + (" --dev" if dev else "")
        )
        done = _run(machine, command, install.INSTALL_TIMEOUT_SECONDS, stop)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return f"{head}: FAILED: {exc}"
    status = "ok" if done.returncode == 0 else f"FAILED: install.sh exited {done.returncode}"
    mode = "development" if dev else "customer"
    output = install._tail(done.stdout + (done.stderr or ""))
    return f"{head}: {status} ({mode}) in {checkout}\n{output}"
