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

import json
import re
import shlex
import shutil
import socket
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from operator import attrgetter
from pathlib import Path

import pytest

from kiss.agents.seas.kssync.reregister import (
    _introduce,
    mend_peers,
    reregister,
    reregister_machines,
)
from kiss.agents.sorcar import machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.core.config import machine_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.tool_interrupt import inject_async_exception
from kiss.server import users
from kiss.server.web_server import _get_local_ips
from kiss.tests.conftest import in_call, wait_for
from kiss.tests.remote_daemon import held_by, start_remote_daemon
from kiss.tests.server.conftest import sign_in
from kiss.tests.server.test_run_agent_machine import _entry
from kiss.tests.ssh_server import SSHD, start_sshd

# Every test starts with no registered machine (conftest ``empty_machines``).
pytestmark = pytest.mark.usefixtures("empty_machines")

RELAY = "https://127.0.0.1:1"
"""The tunnel server that the machines of :data:`OWNER` are signed in to.  Nothing dials it:
who a home is signed in as is read from the login saved in the home."""
OWNER = "owner@example.com"


def _stages_a_pin(machine: mach.Machine) -> bool:
    """Whether an add of *machine* is under way and has staged the pin of its own."""
    cert = machine.cert_file()
    return any(cert.parent.glob(f".{cert.name}.*.own"))


def test_a_machine_that_no_longer_answers_is_registered_again_over_ssh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
    refusing_port: int,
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
    request.addfinalizer(daemon.stop)
    # The ssh files, the known-hosts file among them, are in a directory whose name ssh's
    # own words could be mistaken for, and which a shell has to quote.
    ssh_files = tmp_path / "the key in use"
    server = start_sshd(ssh_files, home)
    request.addfinalizer(server.stop)
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(server.config))
    try:
        box = mach.add_and_introduce("box", server.login).machine
        assert reregister_machines() == "Dialled 1 registered machine(s): 1 answered, 0 did not."

        # The machine moved: its daemon listens on another port, as one that signed in to
        # the relay under another name is dialled at another URL.  Nothing listens where
        # ``web`` (no ssh login) and ``lost`` (its login is refused) are dialled.
        nowhere = f"https://127.0.0.1:{refusing_port}"
        refused = f"nobody-x@127.0.0.1:{server.port}"
        web, lost = _entry("web", nowhere), _entry("lost", nowhere, ssh=refused)
        mach.save_machines([web, lost, box])
        daemon.stop()
        daemon = start_remote_daemon(home, password="pw")
        request.addfinalizer(daemon.stop)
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
            f"key {moved.fingerprint()}. Not yet introduced to web, lost: they are told the "
            "next time they answer."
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
        subprocess.run(
            shlex.split(said.group(1)), check=True, capture_output=True,
            stdin=subprocess.DEVNULL, timeout=60,
        )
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
        # Only a repair of ``old`` under its own name and over its own login may
        # retire ``twin``.  An ordinary add cannot, even with that name and login.
        with pytest.raises(mach.MachineError, match="cannot be renamed"):
            mach.add_and_introduce("old", server.login)
        with pytest.raises(mach.MachineError, match="cannot be renamed"):
            mach.add_and_introduce("other", server.login, in_place_of=stale)
        with pytest.raises(mach.MachineError, match="cannot be renamed"):
            mach.add_and_introduce("old", moved.url, "pw", in_place_of=stale)
        assert mach.load_machines() == [twin, dup, stale]
        report = reregister_machines().splitlines()
        assert report[0] == "Dialled 3 registered machine(s): 0 answered, 3 did not."
        assert report[1].startswith(f"old (ssh {server.login}) is unreachable: ")
        assert report[2] == (
            f"  REGISTERED AGAIN over ssh {server.login}: Added old: dialled at {moved.url}, "
            f"key {moved.fingerprint()}. Not yet introduced to dup: they are told the next "
            "time they answer. Its other entry twin went with it."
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

        # An add that raises once it registered the machine (its dial with the pin it
        # staged fails: the test spoils that pin while the registry write waits for the
        # hosts lock) is not reported by its error: the machine is dialled once more, with
        # the registered pin, and answers.
        mach.save_machines([stale])
        stale.cert_file().unlink()
        hosts_lock = (machine_home() / mach.HOSTS_FILE).with_suffix(".lock")
        with ThreadPoolExecutor(max_workers=1) as pool:
            with exclusive_file_lock(hosts_lock):
                lines = pool.submit(reregister, stale, "old did not answer")
                # _put publishes it, once the add has gone over ssh, then waits.
                assert wait_for(stale.cert_file().exists, timeout=120)
                [staged] = stale.cert_file().parent.glob(f".{stale.cert_file().name}.*.own")
                staged.write_text("not a certificate")
            report = lines.result(timeout=120).splitlines()
        assert report[1].startswith(
            f"  ANSWERS AGAIN, though the attempt to register it again over ssh {server.login} "
            "said: old is added, but its daemon answered the enrolment and cannot be dialled "
        )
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
        for name in ("box", "old"):  # the pins of the registrations made here
            mach.Machine(name).cert_file().unlink(missing_ok=True)


def test_a_machine_that_cannot_be_dialled_where_it_says_keeps_its_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
    refusing_port: int,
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
    request.addfinalizer(daemon.stop)
    server = start_sshd(tmp_path / "sshd", home, host=addresses[0])
    request.addfinalizer(server.stop)
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(server.config))
    far = _entry("far", f"https://127.0.0.1:{refusing_port}", ssh=server.login)
    mach.save_machines([far])
    report = reregister_machines().splitlines()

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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
    refusing_port: int,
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
    request.addfinalizer(daemon.stop)
    server = start_sshd(tmp_path / "sshd", home)
    request.addfinalizer(server.stop)
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(server.config))
    nowhere = f"https://127.0.0.1:{refusing_port}"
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
                f"old (ssh {server.login}) was added by an older version and could not be "
                f"enrolled: {hosts_lock} "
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
        pin.unlink(missing_ok=True)


class _Listener:
    """A TCP port that counts the connections it takes; it closes each, or holds it open."""

    def __init__(self, hold: bool) -> None:
        self.sock = socket.create_server(("127.0.0.1", 0))
        # A close() from another thread does not wake a blocked accept(): poll for the stop.
        self.sock.settimeout(0.05)
        self.url = f"https://127.0.0.1:{self.sock.getsockname()[1]}"
        self.hold, self.accepted = hold, 0
        self.held: list[socket.socket] = []
        self.stopping = threading.Event()
        self.server = threading.Thread(target=self._serve, daemon=True)
        self.server.start()

    def _serve(self) -> None:
        try:
            while not self.stopping.is_set():
                try:
                    conn, _ = self.sock.accept()
                except TimeoutError:
                    continue
                if self.hold:
                    self.held.append(conn)  # owned before it is counted
                self.accepted += 1  # counted before the close below ends the dial
                if not self.hold:
                    conn.close()
        finally:  # the thread that took the connections closes them: none is taken after
            for conn in self.held:
                conn.close()

    def close(self) -> None:
        """Stop taking connections, then close every connection held and the port."""
        self.stopping.set()
        self.server.join(10)
        self.sock.close()  # also when the thread is late: its accept then fails and it ends
        assert not self.server.is_alive(), "the listener never stopped"


def test_entries_at_one_dead_address_are_dialled_once_and_a_stop_ends_the_dials() -> None:
    """Each entry is dialled once per run, and a Stop does not wait for the dials under way.

    Every entry without a login at an address redialled every other entry there, one
    after the other; and the pool's ordered results and its exit kept a Stop waiting
    for the slowest dial.
    """
    dead = _Listener(hold=False)
    try:
        mach.save_machines([_entry("one", dead.url)])
        reregister_machines()
        per_dial = dead.accepted
        dead.accepted = 0
        mach.save_machines([_entry(name, dead.url) for name in ("a", "b", "c", "d")])
        report = reregister_machines().splitlines()
        assert report[0] == "Dialled 4 registered machine(s): 0 answered, 4 did not."
        assert dead.accepted == 4 * per_dial
    finally:
        dead.close()

    silent = _Listener(hold=True)  # takes the connection and never answers
    ended_with: list[BaseException] = []
    tool = threading.Thread(target=_stopped_run, args=(ended_with,), daemon=True)
    try:
        mach.save_machines([_entry("slow", silent.url)])
        tool.start()
        assert wait_for(lambda: silent.accepted > 0)
        inject_async_exception(tool.ident or 0, KeyboardInterrupt)
        tool.join(2)  # a dial waits mach.REQUEST_TIMEOUT seconds for its answer
        assert not tool.is_alive() and isinstance(ended_with[0], KeyboardInterrupt)
    finally:
        silent.close()  # ends a dial that still waits for its answer
        if tool.ident is not None:
            tool.join(10)


def _stopped_run(ended_with: list[BaseException]) -> None:
    """Call the tool on a thread standing in for the task thread; keep how it ended."""
    try:
        reregister_machines()
    except BaseException as exc:  # noqa: BLE001 - the injected Stop is a KeyboardInterrupt
        ended_with.append(exc)


def _waits_for_the_registry(dials: list[threading.Thread]) -> bool:
    """Whether a dial has enrolled its entry and waits for the registry lock; *dials* gets it."""
    dials[:] = [
        thread for thread in threading.enumerate()
        if in_call(thread, "_with_key") and in_call(thread, "registry_lock")
    ]
    return bool(dials)


def test_a_stop_calls_off_the_dial_that_waits_to_register_its_enrolment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
) -> None:
    """A dial that a Stop left under way does not write the registry once the tool has ended.

    The dial of an entry that an older version wrote (it has no key
    yet) enrols it, then waits for the registry lock to register the
    daemon's key: here behind another writer, the test.  A Stop ends
    the tool without waiting for that dial, which was left to finish
    on its own: it wrote ``machines.json`` once the lock was free,
    after the tool had ended.  The Stop calls the dial off instead,
    and the entry stays as it is until its next dial enrols it.
    """
    if not SSHD:
        pytest.skip("no sshd on this host")
    home = tmp_path / "old-home"
    daemon = start_remote_daemon(home, password="pw")
    request.addfinalizer(daemon.stop)
    server = start_sshd(tmp_path / "sshd", home)
    request.addfinalizer(server.stop)
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(server.config))
    old = mach.Machine("old", ssh=server.login)
    mach.save_machines([old])
    registry = mach.machines_file().read_bytes()
    ended_with: list[BaseException] = []
    tool = threading.Thread(target=_stopped_run, args=(ended_with,), daemon=True)
    dials: list[threading.Thread] = []
    try:
        with mach.registry_lock():
            tool.start()
            assert wait_for(partial(_waits_for_the_registry, dials), 120)
            # The enrolment is done: the daemon has registered this machine.
            this_machine = machine_channel.encoded(mach.own_key().public)
            assert [entry["key"] for entry in held_by(daemon)] == [this_machine]
            inject_async_exception(tool.ident or 0, KeyboardInterrupt)
            tool.join(10)  # the dial waits mach.REGISTRY_LOCK_TIMEOUT seconds for the lock
            assert not tool.is_alive() and isinstance(ended_with[0], KeyboardInterrupt)
        [dial] = dials
        dial.join(60)
        assert not dial.is_alive(), "the dial that the Stop gave up never ended"
        assert mach.load_machines() == [old], "the dial registered its enrolment after the Stop"
        assert mach.machines_file().read_bytes() == registry
        # The entry's next dial enrols it: a dial that has ended is called off to no effect.
        assert reregister_machines() == "Dialled 1 registered machine(s): 1 answered, 0 did not."
        assert mach.load_machines()[0].key
    finally:
        for thread in (tool, *dials):
            if thread.ident is not None:
                thread.join(60)
        old.cert_file().unlink(missing_ok=True)  # the pin of its registration


def _listed_at(machine: mach.Machine) -> dict[str, str]:
    """Ask *machine* which machines it has registered, each dialled anew: name to status.

    In the name of this machine's owner, as the check asks: a machine lists its registry
    to nobody else.
    """
    asked = {"type": "getMachines", "refresh": True, "user": users.owner(), "isOwner": True}
    rows = mach.link_for(machine).request(asked, "machines", 60.0)["machines"]
    return {row["name"]: row["error"] or row["status"] for row in rows if row["address"]}


def _refused_by(machine: mach.Machine, name: str) -> bool:
    """Whether *machine* finds that its machine *name* refuses it.

    A link that was open says that it is no longer admitted, one
    dialled anew that it is not registered there.
    """
    status = _listed_at(machine)[name]
    return "no longer admits this machine" in status or "not registered there" in status


def test_a_machine_that_lost_another_ones_entry_is_given_its_card(tmp_path: Path) -> None:
    """Of three machines that know each other, c loses its entry of b, and d stops.

    b and c answer this machine, and c refuses b's links: c is given
    b's card and b reaches it again; given it once more, c registers
    nothing and no line is written.  The machines that have d
    registered say that they cannot reach it.  Then b's entry on this
    machine has no key when it is dialled, and b lists its machines
    all the same.  A machine that answered its dial and is gone when
    it is asked for its machines is named with why.

    Not covered: a machine that lists its machines and is gone when it
    is asked for them once more (its daemon would have to be killed
    between two requests of this process), and a machine that has
    another one registered and leaves it out of its list (it does for
    a machine that refuses its owner, which takes a daemon of another
    user).
    """
    daemons = {name: start_remote_daemon(tmp_path / name, password="pw") for name in "bcd"}
    try:
        b, c, d = (mach.add_and_introduce(name, daemons[name].url, "pw").machine for name in "bcd")
        # c writes its registry as it learns where its machines run: under its lock.
        registry = daemons["c"].home / mach.MACHINES_FILE
        with exclusive_file_lock((daemons["c"].home / mach.HOSTS_FILE).with_suffix(".lock")):
            held = json.loads(registry.read_text(encoding="utf-8"))
            held["machines"] = [one for one in held["machines"] if one.get("key") != b.key]
            registry.write_text(json.dumps(held), encoding="utf-8")
        assert wait_for(partial(_refused_by, b, "c"))
        daemons["d"].stop()

        report = reregister_machines().splitlines()

        assert report[0] == "Dialled 3 registered machine(s): 2 answered, 1 did not."
        assert report[1].startswith(f"d ({d.url}) is unreachable: ")
        assert report[2].startswith("  STILL UNREACHABLE: its entry has no ssh login ")
        assert report[3] == (
            "c had no entry of b, which has it registered: INTRODUCED b to it, as b."
        )
        assert report[4].startswith(f"b cannot reach its machine d ({d.url}): ")
        assert report[5].startswith(f"c cannot reach its machine d ({d.url}): ")
        assert len(report) == 6
        assert _listed_at(b)["c"] == "reachable"
        assert _listed_at(c)["b"] == "reachable"
        # A card that its machine has registered already mends nothing, and says nothing.
        assert _introduce(b, c) == ""
        # A card without a key is refused, and a machine that is gone takes none.
        assert _introduce(mach.Machine("nobody", d.url), c).startswith(
            "c lists no entry of nobody, and refused its card: "
        )
        assert _introduce(b, d).startswith("d lists no entry of b, and did not take its card: ")

        # b's entry here is one that an older version wrote: its dial gives it its key, and
        # b is asked for its machines through the entry that has the key.
        mach.save_machines([mach.Machine("b", b.url, password="pw"), c, d])
        report = reregister_machines().splitlines()
        assert sorted(mach.load_machines(), key=attrgetter("name")) == [b, c, d]
        assert report[3].startswith(f"b cannot reach its machine d ({d.url}): ")
        assert report[4].startswith(f"c cannot reach its machine d ({d.url}): ")
        assert len(report) == 5

        lines = mend_peers([d])
        assert len(lines) == 1
        assert lines[0].startswith("d could not list the machines it reaches: ")
        assert mend_peers([]) == []
    finally:
        for daemon in daemons.values():
            daemon.stop()
        for name in "bcd":
            mach.Machine(name).cert_file().unlink(missing_ok=True)


def _dialled_from(keeper: mach.Machine, machine: mach.Machine) -> tuple[str, str]:
    """Where the machine *keeper* dials *machine*, and how *machine* answers it there.

    Asked over this machine's link in the name of :data:`OWNER`, as its Machines panel asks.
    """
    asked = {"type": "getMachines", "refresh": True, "user": OWNER, "isOwner": True}
    rows = mach.link_for(keeper).request(asked, "machines", 30.0)["machines"]
    row = next(row for row in rows if row["fingerprint"] == machine.fingerprint())
    return row["address"], row["error"] or row["status"]


def test_a_machine_registered_again_is_introduced_to_the_other_machines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The owner's other machine is told of a machine that was rebuilt and is registered again.

    The introduction names no user: it is this machine's daemon's own
    business with ``kept``, which has it registered.  ``kept`` and
    ``box`` are machines of this machine's owner.  ``box`` is rebuilt (it has a new key and
    certificate) and the check registers it again: ``kept`` takes the
    card of the machine that ``box`` is now and dials it.  No user of
    this machine is sent with the registration (the report names
    none).
    """
    if not SSHD:
        pytest.skip("no sshd on this host")
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "here"))
    monkeypatch.setenv("KISS_RELAY_URL", RELAY)
    for name in ("here", "kept", "box"):
        sign_in(tmp_path / name, relay=RELAY, name=name, email=OWNER)
    assert users.owner() == OWNER
    kept = start_remote_daemon(tmp_path / "kept", password="pw")
    daemon = start_remote_daemon(tmp_path / "box", password="pw")
    server = start_sshd(tmp_path / "sshd", tmp_path / "box")
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(server.config))
    try:
        keeper = mach.add_and_introduce("kept", kept.url, "pw", owner=OWNER).machine
        box = mach.add_and_introduce("box", server.login, owner=OWNER).machine
        assert _dialled_from(keeper, box) == (box.url, "reachable")
        daemon.stop()
        shutil.rmtree(tmp_path / "box")
        sign_in(tmp_path / "box", relay=RELAY, name="box", email=OWNER)
        daemon = start_remote_daemon(tmp_path / "box", password="pw")

        report = reregister_machines().splitlines()

        rebuilt = next(machine for machine in mach.load_machines() if machine.name == "box")
        assert rebuilt.key != box.key
        assert report[0] == "Dialled 2 registered machine(s): 1 answered, 1 did not."
        assert report[2] == (
            f"  REGISTERED AGAIN over ssh {server.login}: Added box: dialled at {rebuilt.url}, "
            f"key {rebuilt.fingerprint()}. Introduced to kept."
        )
        assert mach.queued_introductions() == {}
        assert _dialled_from(keeper, rebuilt) == (rebuilt.url, "reachable")
    finally:
        daemon.stop()
        kept.stop()
        server.stop()
        mach.close_links()
