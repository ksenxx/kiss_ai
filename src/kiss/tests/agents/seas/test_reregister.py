# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the machine check of ``/kssync``
(:mod:`kiss.agents.seas.kssync.reregister`).

``reregister_machines`` runs against a real daemon in its own process
(:mod:`kiss.tests.remote_daemon`) behind a real ``sshd``
(:mod:`kiss.tests.ssh_server`): the daemon moves to another port,
forgets this machine, listens where this machine cannot dial it, or
is killed between two dials.  The entries of machines that are gone
are written into the registry as an introduction would have left
them: a key, an address nothing listens at.  A machine that was
rebuilt is one whose ssh host key is not the one this machine
remembers (the test rewrites the known-hosts file of its ssh
configuration).  A registry that cannot be written, or that somebody
else writes meanwhile, is one whose lock another writer holds, here
the test itself.

How ``/kssync`` calls the tool, in a daemon and before its three steps,
is tested with the SEA (``test_kssync_sea.py``).
"""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import pytest

from kiss.agents.seas.kssync.reregister import reregister, reregister_machines
from kiss.agents.sorcar import machines as mach
from kiss.core.config import machine_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.server.web_server import _get_local_ips
from kiss.tests.conftest import find_free_port, wait_for
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.test_run_agent_machine import _entry
from kiss.tests.ssh_server import SSHD, start_sshd

# Every test starts with no registered machine (conftest ``empty_machines``).
pytestmark = pytest.mark.usefixtures("empty_machines")


def _stages_a_pin(machine: mach.Machine) -> bool:
    """Whether an add of *machine* is under way and has staged the pin of its own."""
    cert = machine.cert_file()
    return any(cert.parent.glob(f".{cert.name}.*.own"))


def test_a_machine_that_no_longer_answers_is_registered_again_over_ssh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A machine that moved, then one that forgot this machine, is added again over its login.

    A machine whose entry has no ssh login and one whose login is
    refused stay as they are, each with the reason, and so does one
    whose ssh host key changed, until the command of its line is run;
    a second entry of a machine that was registered again goes with
    that registration or is named as its left-over; a registration
    that changed since it was dialled is not written over; and an add
    that raises after it registered the machine is reported by what a
    dial finds.
    """
    if not SSHD:
        pytest.skip("no sshd on this host")
    assert reregister_machines() == (
        "No machine is registered (`/machine add user@host`); nothing to dial."
    )
    home = tmp_path / "box-home"
    daemon = start_remote_daemon(home, password="pw")
    # The ssh files, the known-hosts file among them, are in a directory whose name ssh's
    # own words could be mistaken for, and which a shell has to quote.
    ssh_files = tmp_path / "the key in use"
    server = start_sshd(ssh_files, home)
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(server.config))
    twin_pin = mach.Machine("twin").cert_file()
    try:
        box = mach.add_and_introduce("box", server.login).machine
        assert reregister_machines() == "Dialled 1 registered machine(s): 1 answered, 0 did not."

        # The machine moved: its daemon listens on another port, as one that signed in to
        # the relay under another name is dialled at another URL.  Nothing listens where
        # ``web`` (no ssh login) and ``lost`` (its login is refused) are dialled.
        nowhere = f"https://127.0.0.1:{find_free_port()}"
        refused = f"nobody-x@127.0.0.1:{server.port}"
        web, lost = _entry("web", nowhere), _entry("lost", nowhere, ssh=refused)
        mach.save_machines([web, lost, box])
        daemon.stop()
        daemon = start_remote_daemon(home, password="pw")
        moved = mach.Machine("box", daemon.url, ssh=server.login, key=box.key)
        assert moved.url != box.url
        report = reregister_machines().splitlines()
        # The machines with a login come first.
        assert report[0] == "Dialled 3 registered machine(s): 0 answered, 3 did not."
        assert report[1].startswith(f"lost (ssh {refused}) is unreachable: ")
        assert report[2].startswith(
            f"  STILL UNREACHABLE after an attempt to register it again over ssh {refused}: "
            f"ssh {refused} failed: "
        )
        assert report[3].startswith(f"box (ssh {server.login}) is unreachable: ")
        assert report[4] == (
            f"  REGISTERED AGAIN over ssh {server.login}: Added box: dialled at {moved.url}, "
            f"key {moved.fingerprint()}. Could not reach web, lost: they are told the next time "
            "they answer."
        )
        assert report[5].startswith(f"web ({nowhere}) is unreachable: ")
        assert report[6] == (
            "  STILL UNREACHABLE: its entry has no ssh login to register it again over. Type "
            "`/machine add web <user@host>` or `/machine add web <its https URL> <its remote "
            "password>`, or `/machine remove web` when the machine is gone."
        )
        assert len(report) == 7
        assert mach.load_machines() == [web, lost, moved]

        # ``box`` as it was dialled before it moved is no longer the registry's entry: the
        # check leaves the entry alone, and an add in its place registers nothing though
        # the machine answers.  Whoever changed an entry meanwhile is not undone.
        pin = moved.cert_file().read_bytes()
        assert reregister(box, "box did not answer").splitlines()[1].startswith(
            "  NO LONGER REGISTERED AS IT WAS DIALLED: its entry went or changed meanwhile "
        )
        with pytest.raises(mach.MachineError, match="registration of box was changed or removed"):
            mach.add_and_introduce("box", server.login, in_place_of=box)
        assert mach.load_machines() == [web, lost, moved]
        assert moved.cert_file().read_bytes() == pin
        # Nor is whoever registered the machine anew with the same entry and another pin
        # while the add was under way: here the test, which holds the registry lock until
        # the add has staged its own pin and writes the registered one meanwhile.
        with ThreadPoolExecutor(max_workers=1) as pool:
            with exclusive_file_lock(mach.machines_file().with_suffix(".lock")):
                add = pool.submit(mach.add_and_introduce, "box", server.login, in_place_of=moved)
                assert wait_for(partial(_stages_a_pin, moved))
                moved.cert_file().write_bytes(pin + b"\n")
            with pytest.raises(mach.MachineError, match="registration of box was changed"):
                add.result(timeout=120)
        assert moved.cert_file().read_bytes() == pin + b"\n"
        assert mach.load_machines() == [web, lost, moved]

        # The machine no longer has this one registered, at the same address and with the
        # same key: the link the daemon keeps to it is refused, and backs off.
        assert mach.remove_and_tell("box") == ""
        moved.cert_file().write_bytes(pin)
        mach.save_machines([web, lost, moved])
        kept = mach.link_for(moved)
        with pytest.raises(mach.MachineError, match="this machine is not registered there"):
            kept.request({"type": "ping"}, "pong")
        # And it was rebuilt, as far as ssh can tell: the host key that this machine
        # remembers for it is another one.  ssh refuses the login, as it must, and the
        # line gives the command that forgets the old key.
        known_hosts = ssh_files / "known_hosts"
        another_key = (ssh_files / "client_key.pub").read_text().split()[1]
        known_hosts.write_text("".join(
            f"{line.split()[0]} ssh-ed25519 {another_key}\n"
            for line in known_hosts.read_text().splitlines()
        ))
        report = reregister_machines().splitlines()
        forget = f"ssh-keygen -f {shlex.quote(str(known_hosts))} -R '[127.0.0.1]:{server.port}'"
        assert report[4] == (
            f"  STILL UNREACHABLE after an attempt to register it again over ssh {server.login}: "
            f"ssh {server.login} failed: Host key verification failed. This machine remembers "
            f"another ssh host key for [127.0.0.1]:{server.port}. A machine that was rebuilt has "
            f"a new one: if this one was, forget the old key with `{forget}` and add the machine "
            "again. If it was not, something else answers at that address."
        )
        assert mach.load_machines() == [web, lost, moved]
        # Once the user ran that command, the next check registers the machine again.
        said = re.search(r"`(ssh-keygen [^`]+)`", report[4])
        assert said
        subprocess.run(shlex.split(said.group(1)), check=True, capture_output=True)
        report = reregister_machines().splitlines()
        assert report[3] == (
            f"box (ssh {server.login}) refused the link: this machine is not registered there: "
            "add that machine here again, or this one there"
        )
        assert report[4].startswith(f"  REGISTERED AGAIN over ssh {server.login}: Added box: ")
        assert mach.load_machines() == [web, lost, moved]
        # The kept link is not left waiting out the refusal: the sync that follows dials.
        assert mach.link_for(moved) is kept
        assert kept.request({"type": "ping"}, "pong")["type"] == "pong"

        # Three entries of the one machine, none answering: ``old`` has its login and a key
        # it no longer has, ``twin`` its key and no login, ``dup`` its address, another key
        # and no login (what a machine that was rebuilt leaves behind).  ``old`` is
        # registered again; ``twin``, whose turn comes after it, went with that
        # registration; ``dup`` is named as the left-over that the user may remove.
        stale = _entry("old", nowhere, ssh=server.login)
        twin, dup = mach.Machine("twin", nowhere, key=moved.key), _entry("dup", moved.url)
        mach.save_machines([twin, dup, stale])
        report = reregister_machines().splitlines()
        assert report[0] == "Dialled 3 registered machine(s): 0 answered, 3 did not."
        assert report[1].startswith(f"old (ssh {server.login}) is unreachable: ")
        assert report[2] == (
            f"  REGISTERED AGAIN over ssh {server.login}: Added old: dialled at {moved.url}, "
            f"key {moved.fingerprint()}. Could not reach dup: they are told the next time they "
            "answer. Its other entry twin went with it."
        )
        assert report[3].startswith(f"twin ({nowhere}) is unreachable: ")
        assert report[4] == (
            "  NO LONGER REGISTERED AS IT WAS DIALLED: its entry went or changed meanwhile and "
            "is left as it is (the other entry of a machine that is registered again goes with "
            "that registration; an entry that an older version wrote is enrolled by its dial)."
        )
        assert report[5].startswith(f"dup ({moved.url}) refused the TLS handshake: ")
        assert report[6] == (
            f"  STILL UNREACHABLE: old answers at its address {moved.url}, so this entry is what "
            "an older registration of that machine left behind. Type `/machine remove dup`."
        )
        assert len(report) == 7
        again = mach.Machine("old", moved.url, ssh=server.login, key=moved.key)
        assert mach.load_machines() == [dup, again]

        # A registration that raises after it went through (the pin of ``twin`` cannot be
        # removed: a directory is in its place) is not reported by its error: the machine
        # is dialled once more, and answers.
        mach.save_machines([twin, stale])
        twin_pin.mkdir()
        report = reregister_machines().splitlines()
        assert report[2].startswith(
            f"  ANSWERS AGAIN, though the attempt to register it again over ssh {server.login} "
            "said: "
        )
        assert str(twin_pin) in report[2]
        assert report[4].startswith("  NO LONGER REGISTERED AS IT WAS DIALLED: ")
        assert mach.load_machines() == [again]

        # An entry of an older version (no key yet) at the address of one without a login
        # is not dialled to tell a left-over: its dial would enrol it, and it would answer
        # at whatever address its daemon names then.
        legacy, gone = mach.Machine("old", nowhere, ssh=server.login), _entry("web", nowhere)
        mach.save_machines([legacy, gone])
        assert reregister(gone, "web did not answer").splitlines()[1].startswith(
            "  STILL UNREACHABLE: its entry has no ssh login "
        )
        assert mach.load_machines() == [legacy, gone]
    finally:
        daemon.stop()
        server.stop()
        shutil.rmtree(twin_pin, ignore_errors=True)
        for name in ("box", "old"):  # the pins of the registrations made here
            mach.Machine(name).cert_file().unlink(missing_ok=True)


def test_a_machine_that_cannot_be_dialled_where_it_says_keeps_its_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The daemon takes the enrolment over ssh and listens where this machine cannot dial it.

    As a machine whose tunnel restarts: it names no tunnel URL
    meanwhile, and its daemon does not answer at the ssh host.  The
    entry stays as it is, with the URL that answers once the tunnel
    is back.
    """
    addresses = sorted(_get_local_ips())
    if not SSHD or not addresses:
        pytest.skip("no sshd on this host, or no LAN address")
    home = tmp_path / "far-home"
    daemon = start_remote_daemon(home, password="pw")
    server = start_sshd(tmp_path / "sshd", home, host=addresses[0])
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(server.config))
    far = _entry("far", f"https://127.0.0.1:{find_free_port()}", ssh=server.login)
    mach.save_machines([far])
    try:
        report = reregister_machines().splitlines()
    finally:
        daemon.stop()
        server.stop()

    assert report[0] == "Dialled 1 registered machine(s): 0 answered, 1 did not."
    assert report[1].startswith(f"far (ssh {server.login}) is unreachable: ")
    assert report[2].startswith(
        f"  STILL UNREACHABLE after an attempt to register it again over ssh {server.login}: "
        f"the daemon of far answered the enrolment and cannot be dialled at "
        f"https://{addresses[0]}:{daemon.port} (far (ssh {server.login}) "
    )
    assert report[2].endswith(
        "). Turn on a tunnel on that machine (in its Settings) and add it again."
    )
    assert len(report) == 3
    assert mach.load_machines() == [far]


def test_a_registry_that_cannot_be_written_fails_one_machine_and_not_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another writer holds the lock of the hosts file, which every registry write takes.

    The dial of an entry that an older version wrote (it has no key
    yet) enrols it and cannot write it, and the registration that
    follows cannot either: both are that machine's lines, and the
    next machine still gets its own.  Then the lock is given up once
    a registration waits for it, and the machine is gone by the dial
    that follows: it is registered and unreachable, and its line says
    both.
    """
    if not SSHD:
        pytest.skip("no sshd on this host")
    home = tmp_path / "old-home"
    daemon = start_remote_daemon(home, password="pw")
    server = start_sshd(tmp_path / "sshd", home)
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(server.config))
    nowhere = f"https://127.0.0.1:{find_free_port()}"
    old, web = mach.Machine("old", nowhere, ssh=server.login), _entry("web", nowhere)
    mach.save_machines([old, web])
    hosts_lock = (machine_home() / mach.HOSTS_FILE).with_suffix(".lock")
    pin = old.cert_file()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            with exclusive_file_lock(hosts_lock):
                report = pool.submit(reregister_machines).result(timeout=120).splitlines()
            assert report[0] == "Dialled 2 registered machine(s): 0 answered, 2 did not."
            assert report[1].startswith(
                f"old (ssh {server.login}) could not be dialled: {hosts_lock} "
            )
            assert report[2].startswith(
                "  STILL UNREACHABLE after an attempt to register it again over ssh "
                f"{server.login}: {hosts_lock} "
            )
            assert report[3].startswith(f"web ({nowhere}) is unreachable: ")
            assert report[4].startswith("  STILL UNREACHABLE: its entry has no ssh login ")
            assert len(report) == 5
            assert mach.load_machines() == [old, web]
            assert not pin.exists()

            # An add publishes its pin, then writes the registry: once the pin is there, the
            # add is past the dial that the machine had to answer and waits for the lock.
            with exclusive_file_lock(hosts_lock):
                lines = pool.submit(reregister, old, "old did not answer")
                assert wait_for(pin.exists)
                daemon.stop()
            report = lines.result(timeout=120).splitlines()
        assert report[1].startswith(
            f"  STILL UNREACHABLE after an attempt to register it again over ssh {server.login}: "
            "old is added, but its daemon answered the enrolment and cannot be dialled at "
            f"{daemon.url} ("
        )
        added = mach.load_machines()[-1]
        assert added.key
        assert mach.load_machines() == [
            web, mach.Machine("old", daemon.url, ssh=server.login, key=added.key),
        ]
    finally:
        daemon.stop()
        server.stop()
        pin.unlink(missing_ok=True)
