# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of ``src/kiss/scripts/machine_key_twin.py``.

``main`` runs with the real ``ssh`` client on ``PATH`` and a private
``sshd`` per machine, each with a host key of its own and the machine's
folder as the ``HOME`` of its sessions (:func:`machine`).  The client's
configuration makes the address of a machine, as its host is in the
login, an alias of its server on the loopback; every other address is
one of a server that takes no key of this machine's, so a login there
does not answer: ``ssh`` then writes two lines the first time, the host
key it noted and the reason last.  The servers all run on this host,
so one thing of a machine is still a stand-in: its ``uname``, a script
in its folder that says the machine's host name and that :data:`SSH`
puts first on the ``PATH`` of the command.  A machine whose ``uname``
sleeps takes the login and never answers.  The KISS home of the
deploying machine (``$KISS_HOME``) is a folder of the test's as well.
The script inside a deploy is in ``scripts/test_rsorcar.sh``.
"""

from __future__ import annotations

import base64
import getpass
import json
import shlex
import socket
from collections.abc import Iterator
from pathlib import Path

import pytest

from kiss.core.processes import kill_env_marked
from kiss.scripts import machine_key_twin
from kiss.tests.conftest import posix_only
from kiss.tests.scripts.ssh_stand_in import REAL_SSH, install_program
from kiss.tests.ssh_server import SSHD, SshServer, start_sshd

pytestmark = posix_only("drives the script against POSIX logins")

# The ``ssh`` on ``PATH``: it notes its arguments and runs the real client with the
# configuration of the test and, first on the ``PATH`` of the command, the machine's ``bin``.
SSH = f"""#!/bin/bash
printf '%s\\n' "$*" >> "$MACHINES/ssh.log"
exec {shlex.quote(REAL_SSH)} -F "$MACHINES/ssh_config" "${{@:1:$#-1}}" \\
    "PATH=\\"\\$HOME/bin:\\$PATH\\" ${{!#}}"
"""

SERVERS: dict[Path, SshServer] = {}
"""The ``sshd`` of each machine of the running test, by its folder; :func:`root` stops them."""

KEY, OTHER_KEY = b"the public signing key of a machine" * 9, b"that of another machine" * 9
USER = getpass.getuser()  # the one user a private sshd lets in
TARGET = f"{USER}@10.0.0.1"
NOT_COMPARED = f"The machine keys of {TARGET} could not be compared: "
# The reason names what a server with the built-in settings would take: no key file is tried.
DENIED = "Permission denied (publickey,keyboard-interactive)."
NO_ANSWER = f"no answer over ssh (exit 255): {USER}@127.0.0.1: {DENIED}"
THERE = "(~/.kiss/keys.host there says so)"


def own_and_copied(holder: str) -> str:
    """Return the line for a target whose home names its own host, and *holder* has its keys."""
    return (
        f"{holder} has the machine keys of {TARGET}, which are its own {THERE}: {holder} holds a"
        " copy and needs keys of its own, which a deploy to it with SORCAR_RENEW_KEYS=1 gives"
        " it.\n"
    )


def one_is_a_copy(holder: str, unless: str = "") -> str:
    """Return the line for a target whose home names no host, and *holder* has its keys."""
    return (
        f"{TARGET} has the same machine keys as {holder}, and nothing on it says whose they are:"
        f" one of the two was made from a copy of the other's disk{unless}. Deploy again with"
        f" SORCAR_RENEW_KEYS=1 if {TARGET} is the copy (it gets keys of its own), or with"
        " SORCAR_RENEW_KEYS=0 if its keys are its own (it keeps them, and the copy needs a"
        " deploy with SORCAR_RENEW_KEYS=1).\n"
    )


def a_copy_of(owner: str, holder: str) -> str:
    """Return the line for a target whose home names the host *owner*, which *holder* is."""
    return (
        f"{TARGET} has the machine keys of the host {owner} {THERE}, and {holder} is that host"
        f" and holds them: {TARGET} holds a copy and gets keys of its own.\n"
    )


def a_copy_or_renamed(host: str, owner: str) -> str:
    """Return the line for a target on *host* whose home names *owner*, not found with the keys."""
    return (
        f"{TARGET} is the host {host}, and its machine keys are those of the host {owner}"
        f" {THERE}. Deploy again with SORCAR_RENEW_KEYS=1 if it was made from a copy of that"
        " host's disk (it gets keys of its own), or with SORCAR_RENEW_KEYS=0 if it is that host"
        " under a new name (it keeps them).\n"
    )


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Return the folder of the machines ``ssh`` reaches; ``here`` in it is ``$KISS_HOME``.

    The client's configuration reads the alias of every machine made
    later (:func:`machine`) and sends the other addresses to a server
    started here, for which it has no key.  Every server of the test
    is stopped at the end; the test is skipped where there is no
    ``sshd`` or no ``ssh``.
    """
    if not (SSHD and REAL_SSH):
        pytest.skip("no sshd or ssh here")
    (tmp_path / "bin").mkdir()
    install_program(tmp_path / "bin", "ssh", SSH)
    (tmp_path / "here").mkdir()
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:/usr/bin:/bin")
    monkeypatch.setenv("MACHINES", str(tmp_path))
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "here"))
    try:
        nobody = tmp_path / "nobody"
        closed = SERVERS[nobody] = start_sshd(tmp_path / "sshd" / "nobody", None, home=nobody)
        (tmp_path / "ssh_config").write_text(
            f"Include {tmp_path}/sshd/*/alias\n"
            f"Host *\n  HostName {closed.host}\n  Port {closed.port}\n"
            f"  IdentityFile {tmp_path}/no_key\n  IdentitiesOnly yes\n"
            f"  UserKnownHostsFile {tmp_path}/known_hosts\n  StrictHostKeyChecking accept-new\n"
        )
        yield tmp_path
    finally:
        while SERVERS:
            SERVERS.popitem()[1].stop()


def machine(root: Path, address: str, host: str, key: bytes | None = None, names: str = "") -> None:
    """Make the machine ``ssh`` reaches at *address*: its host, its key, what its home names.

    The first call for an address starts the machine's ``sshd``, with
    keys of its own, and makes *address* its alias for the client; a
    later one changes what the machine answers.
    """
    home = root / address
    (home / "bin").mkdir(parents=True, exist_ok=True)
    install_program(home / "bin", "uname", f"#!/bin/sh\necho {host}\n")
    if key is not None:
        (home / ".kiss" / "keys").mkdir(parents=True, exist_ok=True)
        (home / ".kiss" / "keys" / "machine.sig.pub").write_bytes(key)
        (home / ".kiss" / "keys.host").write_text(names)
    if home not in SERVERS:
        server = SERVERS[home] = start_sshd(root / "sshd" / address, None, home=home)
        (root / "sshd" / address / "alias").write_text(
            f"Host {address}\n  HostName {server.host}\n  Port {server.port}\n"
            f"  Include {server.config}\n"
        )


def entry(name: str, ssh: str, key: bytes) -> dict[str, str]:
    """Return the registry entry of the machine *name* with the login *ssh* and the key *key*."""
    return {"name": name, "ssh": ssh, "key": base64.b64encode(key).decode()}


def register(root: Path, *entries: dict[str, str]) -> None:
    """Make *entries* the machines this machine has registered."""
    (root / "here" / "machines.json").write_text(json.dumps({"machines": list(entries)}))


def run(capsys: pytest.CaptureFixture[str], *arguments: str) -> tuple[int, str, str]:
    """Run the script with *arguments*; return its exit status and what it printed."""
    status = machine_key_twin.main(list(arguments))
    printed = capsys.readouterr()
    return status, printed.out, printed.err


def dialled(root: Path) -> list[str]:
    """Return the arguments of every ``ssh`` so far, the command to run left out."""
    return [line.split(" sh -c")[0] for line in (root / "ssh.log").read_text().splitlines()]


def test_a_key_nobody_else_holds_is_the_targets_own(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nothing is printed for a target without keys, or whose key no other host holds.

    The registry lists the target itself, a machine with another key, one
    with the key and no login, the target under a second login, which
    is asked and names the same host, and a machine on another host
    that had the key when it was registered and has another now.  A
    registry that lists nothing is read as such, and this machine is no
    other host than itself.
    """
    machine(root, "10.0.0.1", "vm-a.internal")
    assert run(capsys, TARGET) == (0, "", "")
    machine(root, "10.0.0.1", "vm-a.internal", KEY)
    machine(root, "vm-a", "VM-A", KEY)
    machine(root, "10.0.0.5", "rekeyed.internal", OTHER_KEY)
    register(
        root, entry("vm-a", TARGET, KEY), entry("other", f"{USER}@10.0.0.9", OTHER_KEY),
        entry("no-login", "", KEY), entry("by-name", "vm-a", KEY),
        entry("rekeyed", f"{USER}@10.0.0.5", KEY),
    )
    assert run(capsys, TARGET) == (0, "", "")
    assert dialled(root)[-3:] == [
        f"-o ConnectTimeout=15 {TARGET}", "-o ConnectTimeout=15 -o BatchMode=yes vm-a",
        f"-o ConnectTimeout=15 -o BatchMode=yes {USER}@10.0.0.5",
    ]
    for listed in ("[]", '{"machines": {}}', '{"machines": ["vm-a"]}'):
        (root / "here" / "machines.json").write_text(listed)
        assert run(capsys, TARGET) == (0, "", "")
    (root / "here" / "keys").mkdir()
    (root / "here" / "keys" / "machine.sig.pub").write_bytes(KEY)
    machine(root, "10.0.0.1", socket.gethostname(), KEY)
    assert run(capsys, TARGET) == (0, "", "")


def test_a_target_with_this_machines_key_is_a_copy_or_its_original(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A target on another host that has the key of this machine: what its home names decides.

    No host: one of the two is a copy, and the user says which (status
    3).  Its own host: the keys stay, and this machine holds the copy.
    This machine's host: the target holds the copy (status 4).  A third
    host, which nobody is found to be: the user says (status 3).
    """
    here = machine_key_twin.short(socket.gethostname())
    clone, original = f"{here}-clone", f"{here}-original"
    (root / "here" / "keys").mkdir()
    (root / "here" / "keys" / "machine.sig.pub").write_bytes(KEY)
    machine(root, "10.0.0.1", f"{clone}.internal", KEY)
    assert run(capsys, TARGET) == (3, one_is_a_copy("this machine"), "")
    machine(root, "10.0.0.1", f"{clone}.internal", KEY, names=f"{clone.upper()}.example.com\n")
    assert run(capsys, TARGET) == (0, own_and_copied("this machine"), "")
    names = socket.gethostname().upper() + "\n"
    machine(root, "10.0.0.1", f"{clone}.internal", KEY, names=names)
    assert run(capsys, TARGET) == (4, a_copy_of(here, "this machine"), "")
    machine(root, "10.0.0.1", f"{clone}.internal", KEY, names=f"{original}\n")
    assert run(capsys, TARGET) == (3, a_copy_or_renamed(clone, original), "")


def test_a_registered_machine_on_another_host_with_the_key_is_named(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A machine registered with the key of the target is asked which host it is, and its key.

    It is reached with the login of its entry, port and all, and named
    when it is another host that has the key.  The target holds the
    copy when its home names the host of that machine; a home that
    names a host nobody is found to be, with the keys or without,
    leaves it to the user.
    """
    machine(root, "10.0.0.1", "clone.internal", KEY)
    machine(root, "10.0.0.2", "original.internal", KEY)
    login = f"{USER}@10.0.0.2:{SERVERS[root / '10.0.0.2'].port}"
    register(root, entry("original", login, KEY))
    named = f"original ({login})"
    assert run(capsys, TARGET) == (3, one_is_a_copy(named), "")
    port = login.rpartition(":")[2]
    assert dialled(root)[-1] == f"-o ConnectTimeout=15 -p {port} -o BatchMode=yes {USER}@10.0.0.2"
    machine(root, "10.0.0.1", "clone.internal", KEY, names="clone\n")
    assert run(capsys, TARGET) == (0, own_and_copied(named), "")
    machine(root, "10.0.0.1", "clone.internal", KEY, names="original\n")
    assert run(capsys, TARGET) == (4, a_copy_of("original", named), "")
    machine(root, "10.0.0.1", "clone.internal", KEY, names="elsewhere\n")
    assert run(capsys, TARGET) == (3, a_copy_or_renamed("clone", "elsewhere"), "")
    register(root)
    assert run(capsys, TARGET) == (3, a_copy_or_renamed("clone", "elsewhere"), "")


def test_what_cannot_be_asked_is_told_and_decides_nothing(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A target that does not answer, or a registry that is no document, ends with status 1.

    A machine registered with the key that answers with another one is
    no holder, although it does not say which host it is.  One that has
    the key and does not say, or does not answer at all, may be another
    host: the user says whose the keys are, unless the home of the
    target names its own host.
    """
    assert run(capsys) == (2, "", "usage: machine_key_twin.py user@host\n")
    assert run(capsys, TARGET) == (1, "", f"{NOT_COMPARED}{NO_ANSWER}\n")
    machine(root, "10.0.0.1", "", KEY)
    assert run(capsys, TARGET) == (1, "", f"{NOT_COMPARED}the answer of {TARGET} names no host\n")
    machine(root, "10.0.0.1", "clone.internal", KEY)
    (root / "here" / "machines.json").write_text("not a document")
    status, out, err = run(capsys, TARGET)
    assert (status, out) == (1, "") and err.startswith(NOT_COMPARED) and err.count("\n") == 1
    unless = " (unless they are one host, or it has other keys by now: it did not say)"
    machine(root, "10.0.0.8", "", OTHER_KEY)
    mute, gone = f"{USER}@10.0.0.8", f"{USER}@10.0.0.7"
    register(root, entry("mute", mute, KEY))
    assert run(capsys, TARGET) == (0, "", "")
    machine(root, "10.0.0.8", "", KEY)
    assert run(capsys, TARGET) == (3, one_is_a_copy(f"mute ({mute})", unless), "")
    register(root, entry("gone", gone, KEY), entry("mute", mute, KEY))
    silent = (
        f"gone ({gone}) is registered with the key of {TARGET}, and what it has now is not"
        f" known: {NO_ANSWER}\n"
    )
    assert run(capsys, TARGET) == (3, one_is_a_copy(f"gone ({gone})", unless), silent)
    machine(root, "10.0.0.1", "clone.internal", KEY, names="clone\n")
    assert run(capsys, TARGET) == (0, "", silent)
    machine(root, "10.0.0.1", "clone.internal", KEY, names="original\n")
    assert run(capsys, TARGET) == (3, a_copy_or_renamed("clone", "original"), silent)
    # Audit P185-2: a machine that takes the login and then never answers was waited on for good.
    machine(root, "10.0.0.6", "stalled")
    install_program(root / "10.0.0.6" / "bin", "uname", "#!/bin/sh\nexec sleep 5\n")
    try:
        with pytest.raises(OSError, match=r"^no answer over ssh within 1s$"):
            machine_key_twin.identity([f"{USER}@10.0.0.6"], timeout=1)
    finally:  # the timeout kills the client; what the login started on the machine goes on
        kill_env_marked(f"HOME={root / '10.0.0.6'}")
