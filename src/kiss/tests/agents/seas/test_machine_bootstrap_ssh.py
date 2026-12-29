# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of ``machine_bootstrap_ssh``
(:mod:`kiss.agents.seas.machine.machine_bootstrap_ssh`).

Every machine is a real ``sshd`` (:mod:`kiss.tests.ssh_server`) whose
sessions have a home of their own.  "This machine" is the test process
with a temporary ``HOME`` that holds a key pair of its own and an ssh
configuration (``$KISS_SSH_CONFIG``) that offers that key alone, so the
target refuses it with ``Permission denied (publickey)`` as the machine
of 2026-12-26 did.  The registered machine that helps (the *hop*) logs
in to the target with the key the target's ``sshd`` was started with:
its sessions carry ``KISS_SSH_CONFIG``, the target's client
configuration (``env`` of :func:`kiss.tests.ssh_server.start_sshd`).

Not covered, because nothing here can produce it without a stand-in:
the text for a Google Compute Engine VM where the tests run on none
(on one they are checked: the "target" is the host itself) and the
words that stand in for a name such a VM does not tell,
``restorecon`` (a host without SELinux has none), and a login through
a registered machine that outlasts its 45 seconds (``ssh`` gives up a
connection after 10; only a machine that hangs after the login does
that).
"""

from __future__ import annotations

import getpass
import os
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from kiss.agents.seas.machine import machine_sea as sea
from kiss.agents.seas.machine.machine_bootstrap_ssh import machine_bootstrap_ssh
from kiss.agents.seas.machine.machine_remote import run_script
from kiss.agents.sorcar import machines as mach
from kiss.tests import ssh_server
from kiss.tests.conftest import find_free_port
from kiss.tests.remote_daemon import forget_machines
from kiss.tests.ssh_server import SshServer, start_sshd

pytestmark = pytest.mark.skipif(not ssh_server.SSHD, reason="no sshd on this host")

_PRODUCT = Path("/sys/class/dmi/id/product_name")
ON_GOOGLE = _PRODUCT.is_file() and "Google Compute Engine" in _PRODUCT.read_text(encoding="utf-8")
"""Whether the host the tests run on, which plays every machine, is a Google Compute Engine VM."""


class Here:
    """This machine: its home, its ssh configuration, its public key line, the servers to stop."""

    def __init__(self, home: Path, config: Path, key: str) -> None:
        self.home = home
        self.config = config
        self.key = key
        self.servers: list[SshServer] = []

    def target(self, home: Path, keys_in_home: bool = True) -> SshServer:
        """Start a machine that refuses this one; *keys_in_home*: it reads ``~/.ssh`` of *home*."""
        workdir = home / ".ssh" if keys_in_home else home.with_name(home.name + "-keys")
        self.servers.append(start_sshd(workdir, None, home=home))
        return self.servers[-1]

    def hop(self, workdir: Path, ssh_config: Path) -> SshServer:
        """Start and register (as ``hop``) a machine that lets this one in.

        Its own logins use *ssh_config*: a target's client configuration
        (the target lets it in) or this machine's (the target refuses it).
        ``down``, a registered machine nobody listens at, is tried before it;
        ``web``, one that was added by its URL, has no login to try.
        """
        home = workdir / "home"
        home.mkdir(parents=True)
        server = start_sshd(workdir, None, home=home, env={"KISS_SSH_CONFIG": ssh_config})
        self.servers.append(server)
        with (workdir / "authorized_keys").open("a", encoding="utf-8") as authorized:
            authorized.write(self.key + "\n")
        down = f"{getpass.getuser()}@127.0.0.1:{find_free_port()}"
        mach.save_machines([
            mach.Machine("web", "https://127.0.0.1:9"), mach.Machine("down", ssh=down),
            mach.Machine("hop", ssh=server.login),
        ])
        return server


@pytest.fixture
def here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Here]:
    """This machine with a key of its own that no other machine holds, and no registered machine."""
    home = tmp_path / "here"
    (home / ".ssh").mkdir(parents=True)
    key_file = home / ".ssh" / "id_ed25519"
    subprocess.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "me@here", "-f", str(key_file)],
        check=True, stdin=subprocess.DEVNULL, timeout=30,
    )
    config = tmp_path / "here_ssh_config"
    config.write_text(
        f"Host *\n  IdentityFile {key_file}\n  IdentitiesOnly yes\n"
        f"  UserKnownHostsFile {tmp_path / 'here_known_hosts'}\n", encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(config))
    forget_machines()
    machine = Here(home, config, key_file.with_suffix(".pub").read_text(encoding="utf-8").strip())
    yield machine
    for server in machine.servers:
        server.stop()
    forget_machines()


def test_a_refused_login_is_repaired_through_a_registered_machine(
    here: Here, tmp_path: Path,
) -> None:
    """The obstacle of 2026-12-26: looked at, then repaired after the confirmation, once."""
    target = here.target(tmp_path / "target")
    here.hop(tmp_path / "hop", target.config)
    authorized = tmp_path / "target" / ".ssh" / "authorized_keys"
    before = authorized.read_text(encoding="utf-8")
    # Where the hop's logins would note the target's host key (the target's client configuration).
    hops_known_hosts = tmp_path / "target" / ".ssh" / "known_hosts"
    assert "Permission denied (publickey" in sea.machine_add("", target.login)

    looked = machine_bootstrap_ssh(target.login)

    assert f"cannot log in to {target.login}: " in looked
    assert "Permission denied (publickey" in looked
    assert f"({here.home}/.ssh/id_ed25519.pub): {here.key}" in looked
    assert f"can log in to {target.login}: hop. They cannot: down (" in looked
    assert "after a yes call this tool again with confirm=True." in looked
    assert authorized.read_text(encoding="utf-8") == before
    assert not hops_known_hosts.exists()  # the look wrote nothing on the hop either

    done = machine_bootstrap_ssh(target.login, confirm=True)

    assert f"Added the key to ~/.ssh/authorized_keys of {target.login} through hop" in done
    assert "This machine can now log in: call machine_add again." in done
    assert authorized.read_text(encoding="utf-8") == before + here.key + "\n"
    assert authorized.stat().st_mode & 0o777 == 0o600
    (backup,) = authorized.parent.glob("authorized_keys.bak-*")
    assert backup.read_text(encoding="utf-8") == before
    assert ("gcloud compute instances add-metadata" in done) == ON_GOOGLE
    assert (f"  {getpass.getuser()}:{here.key}" in done) == ON_GOOGLE
    assert not hops_known_hosts.exists()

    assert "there is nothing to repair" in machine_bootstrap_ssh(target.login, confirm=True)
    assert authorized.read_text(encoding="utf-8") == before + here.key + "\n"
    # The login is no longer what stops the add: the machine has no Sorcar yet.
    assert "no Sorcar daemon is running on" in sea.machine_add("", target.login)


def test_a_key_that_is_there_is_not_added_again_and_a_login_still_refused_is_said(
    here: Here, tmp_path: Path,
) -> None:
    """The target's sshd reads its keys elsewhere: the file is made, and the login stays refused."""
    home = tmp_path / "target"
    home.mkdir()
    for rc in (".bashrc", ".zshenv"):  # a login shell that greets (bash and zsh read these for ssh)
        (home / rc).write_text("echo Welcome to the target.\n", encoding="utf-8")
    target = here.target(home, keys_in_home=False)
    here.hop(tmp_path / "hop", target.config)

    done = machine_bootstrap_ssh(target.login, confirm=True)

    assert f"Added the key to ~/.ssh/authorized_keys of {target.login} through hop" in done
    assert "This machine still cannot log in: " in done
    assert "Permission denied (publickey" in done.split("still cannot log in: ")[1]
    authorized = home / ".ssh" / "authorized_keys"
    assert authorized.read_text(encoding="utf-8") == here.key + "\n"
    assert (home / ".ssh").stat().st_mode & 0o777 == 0o700
    assert authorized.stat().st_mode & 0o777 == 0o600
    assert not list((home / ".ssh").glob("authorized_keys.bak-*"))

    # A file whose last line has no newline, and the same key under another comment.
    authorized.write_text("# kept\n" + here.key.replace("me@here", "elsewhere"), encoding="utf-8")
    again = machine_bootstrap_ssh(target.login, confirm=True)
    assert f"The key is already in ~/.ssh/authorized_keys of {target.login}." in again
    assert authorized.read_text(encoding="utf-8").count("ssh-ed25519") == 1
    # The key as a comment, which lets nobody in, on a last line without a newline.
    authorized.write_text("# " + here.key, encoding="utf-8")
    machine_bootstrap_ssh(target.login, confirm=True)
    assert authorized.read_text(encoding="utf-8") == f"# {here.key}\n{here.key}\n"
    (backup,) = (home / ".ssh").glob("authorized_keys.bak-*")
    assert backup.read_text(encoding="utf-8") == "# " + here.key

    if os.geteuid() != 0:  # root writes where the mode forbids it
        shutil.rmtree(home / ".ssh")
        home.chmod(0o555)
        try:
            failed = machine_bootstrap_ssh(target.login, confirm=True)
        finally:
            home.chmod(0o755)
        assert "Nothing was installed through hop: mkdir: " in failed
        assert "can now log in" not in failed and "still cannot log in" not in failed
        assert not (home / ".ssh").exists()


def test_without_a_machine_that_can_log_in_the_user_gets_the_key_and_the_command(
    here: Here, tmp_path: Path,
) -> None:
    """No registered machine, or only ones that are refused too: nothing is changed either way."""
    target = here.target(tmp_path / "target")
    authorized = tmp_path / "target" / ".ssh" / "authorized_keys"
    before = authorized.read_text(encoding="utf-8")
    command = f"  umask 077; mkdir -p ~/.ssh && echo '{here.key}' >> ~/.ssh/authorized_keys\n"

    alone = machine_bootstrap_ssh(target.login, confirm=True)

    assert f"can log in to {target.login}: none\n" in alone
    assert "Nothing was changed: no registered machine can install the key." in alone
    assert command in alone
    # A registered machine that the target refuses as well (it offers this machine's key).
    here.hop(tmp_path / "hop", here.config)
    told = machine_bootstrap_ssh(target.login, confirm=True)
    assert f"can log in to {target.login}: none. They cannot: down (" in told
    assert "Permission denied (publickey" in told.split("), hop (")[1]
    assert command in told
    assert authorized.read_text(encoding="utf-8") == before


def test_what_cannot_be_looked_at_is_said_and_nothing_is_done(
    here: Here, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A login that takes too long, no key of this machine's own, no login, no ssh client."""
    target = here.target(tmp_path / "target")
    hop = here.hop(tmp_path / "hop", target.config)
    with pytest.raises(mach.MachineError, match=r"did not answer in time \(1 s\)"):
        run_script(hop.login, "sleep 3", timeout=1)
    for name in ("id_ed25519", "id_ed25519.pub"):
        (here.home / ".ssh" / name).rename(here.home / ".ssh" / f"kept-{name}")
    (here.home / ".ssh" / "id_rsa.pub").write_text("not a key\n", encoding="utf-8")
    assert "this machine has no public key (~/.ssh/id_*.pub)" in machine_bootstrap_ssh(target.login)
    assert "ssh-keygen -t ed25519" in machine_bootstrap_ssh(target.login)

    assert machine_bootstrap_ssh("https://box:8787").startswith("Nothing done: ")
    assert machine_bootstrap_ssh("me;id@box") == (
        "Nothing done: 'me;id@box' is not a login that can be tried from another machine"
    )
    monkeypatch.setenv("PATH", str(tmp_path / "no-programs"))  # a machine without ssh
    assert machine_bootstrap_ssh(target.login).startswith(
        f"Nothing done: ssh {target.login} failed: [Errno 2] No such file or directory"
    )
