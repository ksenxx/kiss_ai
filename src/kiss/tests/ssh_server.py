# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A private ``sshd`` for tests of SSH machines (:mod:`kiss.agents.sorcar.machines`).

:func:`start_sshd` runs the system's ``sshd`` unprivileged on a free
loopback port with its own host key, a fresh client key as the only
authorised key, and ``KISS_HOME`` set (``SetEnv``) to the home of the
daemon that plays the remote machine, so the command an add over ssh
runs in a login to ``<user>@127.0.0.1:<port>``
(:data:`kiss.agents.sorcar.machine_inbox.REQUEST_COMMAND`) finds that
daemon's endpoint file and leaves its request in the inbox of that home.
Sessions also get a private ``HOME`` (that directory unless *home* says
otherwise), so the command's search of ``~/.*`` never meets the
developer's own ``~/.kiss`` daemon.  The client side is a config file
(key, known-hosts file) meant for ``$KISS_SSH_CONFIG``; nothing under
``~/.ssh`` is read or written.
"""

from __future__ import annotations

import getpass
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from pathlib import Path

from kiss.tests.conftest import find_free_port

SSHD = shutil.which("sshd") or ("/usr/sbin/sshd" if Path("/usr/sbin/sshd").exists() else "")
"""The ``sshd`` binary, empty when the host has none (the SSH tests skip).

Empty on Windows too: its OpenSSH logs in to ``cmd`` or PowerShell, and
an SSH machine's daemon is asked with a POSIX shell command (see
:data:`kiss.agents.sorcar.machine_inbox.REQUEST_COMMAND`).
"""
if sys.platform == "win32":
    SSHD = ""

_FILES_LOCK = threading.Lock()
"""Held while a start makes or writes the files of a *workdir* that servers share."""


class SshServer:
    """Handle of an ``sshd`` started by :func:`start_sshd`."""

    def __init__(
        self, process: subprocess.Popen[bytes], port: int, config: Path, host: str = "127.0.0.1",
    ) -> None:
        self.process = process
        self.port = port
        self.config = config
        """Client config file (``-F``) with the key and known-hosts file to use."""
        self.host = host
        """The address :attr:`login` names (the listen address, or any address on ``0.0.0.0``)."""

    @property
    def login(self) -> str:
        """``<user>@<host>:<port>``, the address to register the machine with."""
        return f"{getpass.getuser()}@{self.host}:{self.port}"

    def stop(self) -> None:
        """Kill the server and wait for it."""
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=20)


def _quoted(value: object) -> str:
    """Return *value* as one argument of an OpenSSH configuration line, in double quotes.

    Bare, a value is split at its spaces, a quote in it opens a quoted
    string and a ``#`` after a space starts a comment.
    """
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _file(path: Path) -> str:
    """Return *path* as the argument of a file option, where a ``%`` starts a token.

    Two kinds of path stay out of reach: one with ``${``, which the client
    expands as an environment variable, and a *workdir* with a backslash or
    a ``[...]``, because a recent ``sshd`` (OpenSSH 10) reads
    ``AuthorizedKeysFile`` as a glob pattern and an older one as a plain path.
    """
    return _quoted(str(path).replace("%", "%%"))


def _publish(path: Path, data: bytes, mode: int = 0o600) -> None:
    """Make *path* hold *data*, replaced whole (never truncated in place) when it differs.

    A server already started from the same *workdir* reads the file
    while it runs: it sees the old content or the new, never a part.
    """
    if path.exists() and path.read_bytes() == data:
        return
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "wb") as out:
        out.write(data)
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def _remaining(deadline: float, step: str) -> float:
    """Return the seconds left before *deadline* for *step*.

    Raises:
        subprocess.TimeoutExpired: *deadline* has passed.
    """
    left = deadline - time.monotonic()
    if left <= 0:
        raise subprocess.TimeoutExpired(step, 0)
    return left


def _make_key(key: Path, deadline: float) -> None:
    """Generate the ed25519 key pair *key* (and ``.pub``) unless it exists, by *deadline*.

    The pair is made under a temporary name and moved into place, the
    private key last: a key that exists is a whole pair.

    Raises:
        subprocess.TimeoutExpired: ``ssh-keygen`` is not done by *deadline*.
    """
    if key.exists():
        return
    tmp = key.with_name(f".{key.name}.new")
    tmp_pub = key.with_name(f".{key.name}.new.pub")  # where ssh-keygen puts the public half
    for stale in (tmp, tmp_pub):
        stale.unlink(missing_ok=True)
    subprocess.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(tmp)],
        check=True, stdin=subprocess.DEVNULL, timeout=_remaining(deadline, "ssh-keygen"),
    )
    os.replace(tmp_pub, key.with_suffix(".pub"))
    os.replace(tmp, key)


def _no_penalties(host_key: Path, deadline: float) -> list[str]:
    """Return the ``sshd`` arguments that switch its penalties off; none where it has none.

    From OpenSSH 9.8 on, ``sshd`` holds what goes wrong against the address
    it came from (``PerSourcePenalties``): 5 seconds for a refused login, 1
    for a connection that tries none (:func:`_wait_for_port` makes one),
    and once more than 15 are outstanding it drops every connection from
    that address until they have passed.  The host of a test plays every
    machine, so all of them come from one address: the refusals a test asks
    for would shut out the machines the server lets in.  An older ``sshd``
    does not start with an option it does not know, so this one is asked
    first: ``-t`` checks the configuration and the host key, and exits.

    Raises:
        subprocess.TimeoutExpired: ``sshd`` has not answered by *deadline*.
    """
    option = ["-o", "PerSourcePenalties=no"]
    asked = subprocess.run(
        [SSHD, "-t", "-f", "/dev/null", "-h", str(host_key), *option],
        stdin=subprocess.DEVNULL, capture_output=True, timeout=_remaining(deadline, SSHD),
    )
    return option if asked.returncode == 0 else []


def start_sshd(
    workdir: Path, remote_home: Path | None, home: Path | None = None, timeout: float = 30.0,
    host: str = "127.0.0.1", env: Mapping[str, object] | None = None,
) -> SshServer:
    """Start an ``sshd`` under *workdir* whose sessions see ``KISS_HOME=remote_home``.

    The paths may hold spaces, quotes, ``#`` and ``%``: each is written into
    the configuration as one quoted argument (:func:`_quoted`, :func:`_file`).
    A login the server refuses earns its address no penalty
    (:func:`_no_penalties`): a test may ask for as many as it needs.

    Args:
        workdir: Where the keys and the client config live.  A second
            server started under the same *workdir* reuses them (it
            differs by port and environment only).
        remote_home: The sessions' ``KISS_HOME``; ``None`` leaves it empty.
        home: The sessions' ``HOME``; default *remote_home* (one of the
            two must be given).
        timeout: Seconds the whole start may take: key generation and
            the wait for the port to open.
        host: The address to listen on and to log in at (a LAN address
            makes the machine a non-loopback peer of a daemon).
        env: More variables of the sessions' environment, by name
            (``KISS_SSH_CONFIG``, for a machine whose own logins use a
            client configuration of the test's).

    Raises:
        RuntimeError: When ``sshd`` exits or the port stays closed.
        subprocess.TimeoutExpired: When *timeout* passes before ``sshd`` is
            launched (the wait for another start's key generation included).
    """
    deadline = time.monotonic() + timeout
    workdir.mkdir(parents=True, exist_ok=True)
    host_key, client_key = workdir / "host_key", workdir / "client_key"
    authorized, config = workdir / "authorized_keys", workdir / "ssh_config"
    if not _FILES_LOCK.acquire(timeout=_remaining(deadline, "start_sshd")):
        raise subprocess.TimeoutExpired("start_sshd", timeout)
    try:
        for key in (host_key, client_key):
            _make_key(key, deadline)
        _publish(authorized, client_key.with_suffix(".pub").read_bytes())
        _publish(config, (
            f"Host *\n  IdentityFile {_file(client_key)}\n  IdentitiesOnly yes\n"
            f"  UserKnownHostsFile {_file(workdir / 'known_hosts')}\n"
        ).encode(), mode=0o644)
    finally:
        _FILES_LOCK.release()
    no_penalties = _no_penalties(host_key, deadline)
    port = find_free_port()
    _remaining(deadline, SSHD)
    variables = {"KISS_HOME": remote_home or "", "HOME": home or remote_home, **(env or {})}
    process = subprocess.Popen([
        SSHD, "-D", "-e", "-f", "/dev/null", "-p", str(port), "-h", str(host_key),
        "-o", f"ListenAddress={host}", "-o", "PidFile=none",
        "-o", f"AuthorizedKeysFile={_file(authorized)}", "-o", "StrictModes=no",
        "-o", "PasswordAuthentication=no", "-o", "UsePAM=no",
        "-o", "SetEnv=" + " ".join(f"{name}={_quoted(value)}" for name, value in variables.items()),
        "-o", "LogLevel=ERROR", *no_penalties,
    ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    server = SshServer(process, port, config, host)
    try:
        _wait_for_port(server, deadline, timeout)
    except BaseException:
        server.stop()
        raise
    return server


def _wait_for_port(server: SshServer, deadline: float, timeout: float) -> None:
    """Return once *server* accepts a connection.

    Raises:
        RuntimeError: ``sshd`` ends, or *deadline* passes first.
    """
    while (left := deadline - time.monotonic()) > 0:
        if server.process.poll() is not None:
            raise RuntimeError(f"sshd exited with {server.process.returncode}")
        try:
            with socket.create_connection((server.host, server.port), timeout=min(1.0, left)):
                return
        except OSError:
            time.sleep(min(0.2, max(deadline - time.monotonic(), 0)))
    raise RuntimeError(f"sshd did not open port {server.port} within {timeout}s")
