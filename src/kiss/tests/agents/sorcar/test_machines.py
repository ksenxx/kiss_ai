# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of :mod:`kiss.agents.sorcar.machines`.

The remote machines are real ``kiss-web`` daemons started in their own
processes (:mod:`kiss.tests.remote_daemon`), each with its own
``KISS_HOME`` and ``history.db``; the registry under test lives in the
test session's ``KISS_HOME``.  A machine is added by its daemon's URL
and remote password, or over a real ``sshd`` (:mod:`kiss.tests.ssh_server`)
whose logins hand the request to the daemon's inbox.  Where a test needs
a daemon that answers as the test says (a held reply, a page that
changes), the peer is a stand-in that speaks the link's handshake
(:mod:`kiss.tests.link_stand_in`).
"""

from __future__ import annotations

import json
import logging
import os
import socket
import ssl
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Any
from urllib.parse import urlsplit

import pytest
from websockets.sync.client import ClientConnection

from kiss.agents.sorcar import local_endpoint, machine_channel, machine_inbox
from kiss.agents.sorcar import machines as mach
from kiss.core import file_lock
from kiss.core.locked import locked_call
from kiss.server import sidebar_panels
from kiss.server.web_server import _get_local_ips
from kiss.tests import link_stand_in, ssh_server
from kiss.tests.conftest import (
    find_free_port,
    is_root,
    nproc_limit_lowered_to_one,
    posix_only,
    source_pinned_env,
    thread_start_can_be_starved,
    wait_for,
)
from kiss.tests.local_ws import make_test_tls
from kiss.tests.remote_daemon import RemoteDaemon, forget_machines, start_remote_daemon
from kiss.tests.server.pause import Pause, on_thread
from kiss.tests.ssh_server import SSHD, SshServer, start_sshd

needs_sshd = pytest.mark.skipif(not SSHD, reason="no sshd on this host")

ID_SHARED = "a" * 32

#: The remote password of the ``remote_leaf`` daemon: a machine is added by
#: URL with the daemon's password, so every daemon added that way has one.
LEAF_PASSWORD = "leaf-pw"

#: A key no daemon answers with, for an entry whose daemon is never heard:
#: an entry without a key is an older version's, which a link enrols
#: before it dials.
UNUSED_KEY = machine_channel.encoded(b"the key of no daemon")

#: What a daemon answers the commands a stand-in machine of these tests is sent.
_BARE_REPLIES = {
    "ping": "pong", "machineIntroduce": "machineIntroduced", "machineForget": "machineForgotten",
}

#: How much earlier than its timeout a timed wait may end: on Windows the
#: kernel expires a wait on its 15.6 ms timer tick while ``time.monotonic()``
#: reads the high-resolution counter, so a 2 s wait can measure 1.995 s.
WAIT_SLACK = 0.02


@pytest.fixture(autouse=True)
def _empty_registry() -> Iterator[None]:
    """Every test starts and ends with no registered machine and no pin.

    Other test modules of this process register a ``box`` too and only
    reset the registry on teardown; their stale ``box.pem`` would fail
    the assertions here that a rejected enrolment leaves no pin.
    """
    forget_machines()
    yield
    forget_machines()


@pytest.fixture(scope="module")
def remote(tmp_path_factory: pytest.TempPathFactory) -> Iterator[RemoteDaemon]:
    """A password-protected daemon with its own local CA and three tasks."""
    daemon = start_remote_daemon(
        tmp_path_factory.mktemp("remote-home"), password="secret-1",
        seed=[
            {"chat_id": "chat-r1", "task": "remote alpha", "result": "ok"},
            {"chat_id": "chat-r1", "task": "remote beta"},
            {"chat_id": "chat-shared", "task": "shared task", "task_id": ID_SHARED},
        ],
    )
    yield daemon
    daemon.stop()


@pytest.fixture(scope="module")
def remote_leaf(tmp_path_factory: pytest.TempPathFactory) -> Iterator[RemoteDaemon]:
    """A daemon with an explicit certificate (no ``/ca.crt``) and a password of its own."""
    tls_dir = tmp_path_factory.mktemp("leaf-tls")
    certfile, keyfile, _ca = make_test_tls(tls_dir)
    daemon = start_remote_daemon(
        tmp_path_factory.mktemp("leaf-home"), password=LEAF_PASSWORD,
        seed=[{"chat_id": "chat-l", "task": "leaf task"}],
        certfile=certfile, keyfile=keyfile,
    )
    yield daemon
    daemon.stop()


@pytest.fixture
def strangers(tmp_path: Path) -> Iterator[tuple[RemoteDaemon, RemoteDaemon]]:
    """Two daemons of the test's own, with the password ``pw``, that know no machine.

    The module's daemons know each other from the tests that added both, and a machine
    that is added brings the machines it knows: for a test whose adds race, an add of
    one of them would be an add of the other as well.
    """
    with ExitStack() as cleanup:
        one = start_remote_daemon(tmp_path / "one", password="pw")
        cleanup.callback(one.stop)
        two = start_remote_daemon(tmp_path / "two", password="pw")
        cleanup.callback(two.stop)
        yield one, two


def _titles(page: mach.HistoryPage) -> list[str]:
    return [str(r["title"]) for r in page.rows]


def _bare_reply(cmd: dict[str, Any]) -> list[dict[str, Any]]:
    """A stand-in's script: the reply a daemon gives a ping and what a registry change sends."""
    reply = _BARE_REPLIES.get(cmd.get("type", ""))
    return [{"type": reply, "generation": cmd.get("generation")}] if reply else []


def _endpoint_json(url: str, **extra: str) -> str:
    """An endpoint file as a running daemon writes it: its pid (this process's) alive."""
    return json.dumps({"url": url, "token": "t", "pid": os.getpid(), **extra}, indent=2)


def _hold_send_thread(frame: FrameType, event: str, arg: Any) -> None:
    """Profile hook for new threads: hold the link's write helper for 50 ms, as a loaded box would.

    Installed with ``threading.setprofile``; every thread started while it
    is installed runs it once, on its first event, and drops it again.
    """
    sys.setprofile(None)
    if threading.current_thread().name == "sorcar-local-send":
        time.sleep(0.05)


def test_normalize_url_accepts_the_usual_spellings() -> None:
    """A bare host, host:port, https and wss forms all become https://host[:port].

    A bare host means the daemon's own port, 8787; a URL that names no
    port keeps none (443: a tunnel's URL).
    """
    assert mach.normalize_url("10.0.0.5") == "https://10.0.0.5:8787"
    assert mach.normalize_url("box.example.org:9787") == "https://box.example.org:9787"
    assert mach.normalize_url("https://box.example.org:9787/") == "https://box.example.org:9787"
    assert mach.normalize_url("wss://box.example.org/ws") == "https://box.example.org"
    assert mach.normalize_url(" https://box.trycloudflare.com/ ") == "https://box.trycloudflare.com"
    assert mach.normalize_url("wss://box.example.org:9787/ws") == "https://box.example.org:9787"
    assert mach.normalize_url("https://[::1]:9000") == "https://[::1]:9000"
    assert mach.ws_url("https://[::1]:9000") == "wss://[::1]:9000/ws"
    assert mach.ws_url("https://box.trycloudflare.com") == "wss://box.trycloudflare.com/ws"
    with pytest.raises(mach.MachineError, match="not a machine address"):
        mach.normalize_url("ftp://box")
    with pytest.raises(mach.MachineError, match="not a machine address"):
        mach.normalize_url("")
    # A port that is no number (or out of range) is the user's mistake,
    # reported as such rather than as urlsplit's ValueError.
    with pytest.raises(mach.MachineError, match="not a machine address"):
        mach.normalize_url("https://127.0.0.1:abc")
    with pytest.raises(mach.MachineError, match="not a machine address"):
        mach.normalize_url("127.0.0.1:99999")
    # urlsplit itself refuses a bracket that holds no IPv6 address, before any port is read.
    for bad in ("[abc", "https://[abc]"):
        with pytest.raises(mach.MachineError, match="not a machine address"):
            mach.normalize_url(bad)


def test_ssh_addresses_are_recognised_normalised_and_named() -> None:
    """``user@host[:port]`` and ``ssh://`` forms are SSH machines; the host names them."""
    assert mach.is_ssh_address("ksen@10.0.0.5") and mach.is_ssh_address("ssh://box")
    assert not mach.is_ssh_address("https://box") and not mach.is_ssh_address("box:8787")
    assert mach.normalize_ssh("ksen@10.0.0.5") == "ksen@10.0.0.5"
    for bad in (
        "-oProxyCommand=touch /tmp/pwn", "ssh://-oProxyCommand=touch",
        "-oProxyCommand=touch /tmp/pwn@127.0.0.1",
        "ssh://-oProxyCommand=touch /tmp/pwn@127.0.0.1",
        " -oProxyCommand=touch /tmp/pwn", "user@ -oProxyCommand=x",
    ):
        with pytest.raises(mach.MachineError):
            mach.normalize_ssh(bad)
        with pytest.raises(mach.MachineError):
            mach.ssh_command(bad)
    assert mach.normalize_ssh(" ssh://ksen@box.example.org:2222/") == "ksen@box.example.org:2222"
    assert mach.normalize_ssh("ssh://box") == "box"
    assert mach.normalize_ssh("ksen@[::1]:22") == "ksen@[::1]:22"
    # The last one parses, but not once its host has lost its brackets.
    for bad in ("ksen@", "ssh://", "ssh://box/path", "ksen@box:notaport", "ksen@[abc", "[@[v1.x]"):
        with pytest.raises(mach.MachineError, match="not an SSH address"):
            mach.normalize_ssh(bad)
    assert mach.default_name("ksen@10.0.0.5") == "10.0.0.5"
    assert mach.default_name("ssh://ksen@box.example.org:2222") == "box.example.org"
    assert mach.default_name("https://10.0.0.5:8787") == "10.0.0.5"
    assert mach.default_name("box:9787") == "box"
    assert mach.default_name("ssh://ksen@my_box") == "my_box"
    assert mach.default_name("@@") == mach.default_name("[abc") == "machine"
    cmd = mach.ssh_command("ksen@box:2222", "-N", command="cat x")
    assert cmd[0] == "ssh" and "BatchMode=yes" in cmd and "StrictHostKeyChecking=accept-new" in cmd
    assert "ControlMaster=no" in cmd and "ControlPath=none" in cmd
    assert cmd[-4:] == ["-p", "2222", "ksen@box", "cat x"]
    assert cmd.index("-N") < cmd.index("ksen@box")
    assert mach.ssh_command("box")[-1] == "box" and "-p" not in mach.ssh_command("box")
    assert mach.ssh_command("ksen@[::1]:22")[-1] == "ksen@::1"
    for bad_cmd in ("root@::1", "box:notaport", "box:99999", "box/subpath"):
        with pytest.raises(mach.MachineError, match="not an SSH address"):
            mach.ssh_command(bad_cmd)
    assert mach.Machine("b", ssh="ksen@box").address() == "ssh ksen@box"
    assert mach.Machine("b", "https://h:1").address() == "https://h:1"
    assert mach.ssh_host("ksen@127.0.0.1:2222") == "127.0.0.1"
    assert mach.ssh_host("ksen@[::1]") == "::1"


def test_registry_round_trip_and_corrupt_file() -> None:
    """save/load keep order and the mode is 0600; junk files load as empty.

    An entry holds the machine's key and no password; only an entry an
    older version wrote (no key) keeps the password it enrols with.
    JSON of another shape than a registry's lists as empty and is
    left alone by an edit that finds nothing to change; an edit that
    wrote put its one machine, or none, over all that the file held.
    """
    mach.save_machines([
        mach.Machine("b", "https://h:1", "pw"), mach.Machine("a", "https://h:2"),
        mach.Machine("s", ssh="ksen@h:22"),
        mach.Machine("k", "https://h:5", "dropped", ssh="ksen@h", key="a2V5"),
        mach.Machine("dials-in", key="b25seQ=="),
    ])
    assert mach.load_machines() == [
        mach.Machine("b", "https://h:1", "pw"), mach.Machine("a", "https://h:2"),
        mach.Machine("s", ssh="ksen@h:22"),
        mach.Machine("k", "https://h:5", ssh="ksen@h", key="a2V5"),
        mach.Machine("dials-in", key="b25seQ=="),
    ]
    assert "dropped" not in mach.machines_file().read_text(encoding="utf-8")
    if os.name != "nt":  # Windows keeps only the read-only bit of a mode
        assert oct(mach.machines_file().stat().st_mode & 0o777) == "0o600"
    assert not list(mach.machines_file().parent.glob(".machines.json.*.tmp"))
    mach.machines_file().write_text("{not json", encoding="utf-8")
    assert mach.load_machines() == []
    mach.machines_file().write_text(
        json.dumps({"machines": [{"name": "", "url": "x"}, {"url": "y"}, "junk",
                                 {"name": "ok", "url": "https://h:3"}, {"name": "neither"},
                                 {"name": "old", "url": "https://h:4", "password": "p"},
                                 {"name": "new", "url": "https://h:5", "password": "p",
                                  "key": "a2V5"}]}),
        encoding="utf-8",
    )
    assert mach.load_machines() == [
        mach.Machine("ok", "https://h:3"), mach.Machine("old", "https://h:4", "p"),
        mach.Machine("new", "https://h:5", key="a2V5"),
    ]
    # Valid JSON of the wrong shape, down to a ``machines`` that is no list.
    three = mach.Machine("three", "https://three:1", key=machine_channel.encoded(b"three"))
    card = {"name": "ghost", "url": "https://ghost:1", "key": "Z2hvc3Q=", "cert": ""}
    queue = json.dumps({"machines": 5, "introductions": {three.key: [card]}})
    try:
        for junk in ("[]", '{"machines": null}', '{"introductions": []}', queue):
            mach.machines_file().write_text(junk, encoding="utf-8")
            assert mach.load_machines() == []
            assert mach.remove_and_tell("nobody") is None
            for edit in (
                partial(mach.add_and_introduce, "x", f"https://127.0.0.1:{find_free_port()}", "pw"),
                partial(mach._register, three, None, set()),
                partial(mach._took, {three.key: [card]}),
                partial(mach.save_machines, []),
            ):
                if junk != queue and edit.func is mach._took:
                    continue  # no card is queued: nothing to take off, nothing written
                with pytest.raises(mach.MachineError, match="the machine registry cannot be read"):
                    edit()
            assert mach.machines_file().read_text(encoding="utf-8") == junk
    finally:
        mach.machines_file().unlink()


def _two_machines_with_cards() -> tuple[mach.Machine, mach.Machine, dict[str, str], dict[str, str]]:
    """Register two machines: two cards are queued for the first, one of them for the second."""
    one, two = (
        mach.Machine(name, f"https://{name}:1", key=machine_channel.encoded(name.encode()))
        for name in ("one", "two")
    )
    ghost = {"name": "ghost", "url": "https://ghost:1", "key": "Z2hvc3Q=", "cert": ""}
    other = {**ghost, "name": "other", "key": "b3RoZXI="}
    mach.save_machines([one, two], {one.key: [ghost, other], two.key: [ghost]})
    return one, two, ghost, other


@pytest.mark.parametrize("refused", ["registry", "hosts", "hosts directory"])
def test_a_refused_save_leaves_the_pin_of_a_renewed_machine_as_it_was(refused: str) -> None:
    """A machine whose card renews its pin keeps the pin it had when the save is refused.

    The machine's entry stays as it is, so the registry that still
    lists it told nothing of whether the write went through: the save
    was refused (a registry or a hosts file of another shape, or a
    hosts file that cannot be read at all), and the pin stayed as the
    card had it.
    """
    one, _two, _ghost, _other = _two_machines_with_cards()
    pin = one.cert_file()
    pin.parent.mkdir(parents=True, exist_ok=True)
    pin.write_text("the pin it was registered with", encoding="utf-8")
    registry = mach.machines_file()
    listed = json.loads(registry.read_text(encoding="utf-8"))
    hosts = mach.machine_home() / mach.HOSTS_FILE
    path, junk = {
        "registry": (registry, json.dumps({**listed, "introductions": []})),
        "hosts": (hosts, "[]"),
        "hosts directory": (hosts, ""),
    }[refused]
    if junk:
        path.write_text(junk, encoding="utf-8")
    else:
        path.unlink(missing_ok=True)
        path.mkdir()
    renewal = {"name": one.name, "url": one.url, "key": one.key, "cert": ""}  # no pin any more
    try:
        with pytest.raises(mach.MachineError if junk else OSError):
            mach.register_cards([], sender=renewal)
        assert pin.read_text(encoding="utf-8") == "the pin it was registered with"
        assert path.is_dir() or path.read_text(encoding="utf-8") == junk
    finally:
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink()
        pin.unlink(missing_ok=True)


unreadable_file = pytest.mark.skipif(
    os.name == "nt" or is_root(), reason="needs a file that chmod makes unreadable",
)


@unreadable_file
def test_an_edit_that_cannot_read_the_registry_writes_nothing_over_it() -> None:
    """A registry edit refuses a registry it cannot read, and the file stays as it was.

    A listing takes such a file for no registry.  The edits did too: an
    add wrote the added machine over every registered one and every
    queued card.  An add is refused before it dials the machine, which
    would register this one.  A registry that is no JSON is refused
    the same way.
    """
    one, two, _ghost, _other = _two_machines_with_cards()
    three = mach.Machine("three", "https://three:1", key=machine_channel.encoded(b"three"))
    path = mach.machines_file()
    before = path.read_bytes()
    path.chmod(0)
    try:
        assert mach.load_machines() == [] and mach.queued_introductions() == {}
        for edit in (
            partial(mach.add_and_introduce, "three", f"https://127.0.0.1:{find_free_port()}", "pw"),
            partial(mach._register, three, None, set()),
            partial(mach.forget_key, one.key),
            partial(mach.remove_and_tell, "two"),
            partial(mach.register_cards, []),
            partial(mach.save_machines, [three]),
        ):
            with pytest.raises(mach.MachineError, match="the machine registry cannot be read"):
                edit()
    finally:
        path.chmod(0o600)
    assert path.read_bytes() == before
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(mach.MachineError, match="the machine registry cannot be read"):
        mach._register(three, None, set())
    assert path.read_text(encoding="utf-8") == "{not json"
    path.unlink()
    assert mach._register(three, None, set()) == [three]  # no file is an empty registry


class _ReadableOnce:
    """Make the registry unreadable from its second read on; hold nobody."""

    def __init__(self) -> None:
        """Start with no read."""
        self.reads = 0

    def __call__(self, _frame_locals: dict[str, Any]) -> bool:
        """Count a read of the registry that is about to start."""
        self.reads += 1
        if self.reads == 2:
            mach.machines_file().chmod(0)
        return False


@unreadable_file
def test_a_card_is_taken_off_the_queue_of_the_registry_it_was_read_from() -> None:
    """Acknowledging a card writes back the one registry it read, less the card.

    The queue and the machines were two reads.  When the second one
    failed, the acknowledgment wrote ``{"machines": []}``: every
    machine and every queued card was gone.
    """
    one, two, ghost, other = _two_machines_with_cards()
    try:
        with Pause(mach._registry_file.__code__, _ReadableOnce()):
            mach._took({one.key: [ghost]})
    finally:
        mach.machines_file().chmod(0o600)
    assert mach.load_machines() == [one, two]
    assert mach.queued_introductions() == {one.key: [other], two.key: [ghost]}


def _keep_loading(done: threading.Event, sizes: list[int]) -> None:
    """Note in *sizes* how many machines each read of the registry finds, until *done*."""
    while not done.is_set():
        sizes.append(len(mach.load_machines()))


def test_a_read_during_a_write_of_the_registry_finds_its_machines() -> None:
    """A registry read while it is written holds the machines, old or new: never none.

    Windows denies an ``open`` of a file for the moment ``os.replace``
    swaps it in.  A read that took the denial for "no registry" was
    empty: 246 of 55,633 reads by two threads beside 108 writes
    (Windows Server 2022, 30 Nov 2026).  The callers take an empty
    registry at its word: a bind refuses its machine as not registered,
    and the daemon's registry watch retires every machine's link.
    """
    registry = [mach.Machine("one", "https://h:1", "pw"), mach.Machine("two", "https://h:2")]
    mach.save_machines(registry)
    done = threading.Event()
    sizes: list[int] = []
    readers = [
        threading.Thread(target=_keep_loading, args=(done, sizes), daemon=True) for _ in range(2)
    ]
    try:
        for reader in readers:
            reader.start()
        for _ in range(40):
            mach.save_machines(registry)
    finally:
        done.set()
        for reader in readers:
            reader.join(30)
    assert not any(reader.is_alive() for reader in readers), "a registry read never returned"
    assert sizes and set(sizes) == {2}


def test_local_machine_name_is_the_short_hostname() -> None:
    """The local label is the host's short name (never empty)."""
    name = mach.local_machine_name()
    assert name and "." not in name


def _saved_hosts() -> dict[str, str]:
    """Return the host name that the hosts file holds for each machine's name."""
    return {name: host for name, (host, _address) in mach._saved_records().items()}


def test_machine_on_host_finds_the_machine_a_synced_row_ran_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A host name maps to the machine whose daemon reported it, else by name or address."""
    by_ip = mach.Machine(name="10.0.0.7", url="https://10.0.0.7:8787")
    by_dns = mach.Machine(name="lab", url="https://gpu.example.com:8787")
    machines = [by_ip, by_dns]
    mach._hosts.pop(by_ip.name, None)
    mach._hosts.pop(by_dns.name, None)
    assert mach.machine_on_host("gpu-box", machines) is None
    mach.note_host(by_ip, "gpu-box")
    try:
        # Saved, so a restarted daemon still knows it while the machine is down.
        assert _saved_hosts()["10.0.0.7"] == "gpu-box"
        assert mach.machine_on_host("GPU-box", machines) is by_ip
        assert mach.machine_on_host("lab", machines) is by_dns
        assert mach.machine_on_host("gpu", machines) is by_dns
        assert mach.machine_on_host(" ", machines) is None
        rows: list[dict[str, Any]] = [{"origin": "gpu-box"}, {"origin": "elsewhere"}, {}]
        mach.label_synced_rows(rows, machines)
        assert rows == [
            {"machine": "10.0.0.7", "machine_url": "https://10.0.0.7:8787"}, {}, {},
        ]
        # A home whose hosts file cannot be locked keeps the name in memory only.
        home = tmp_path / "home"
        (home / mach.HOSTS_FILE).with_suffix(".lock").mkdir(parents=True)
        monkeypatch.setenv("KISS_HOME", str(home))
        mach.note_host(by_dns, "lab-host")
        assert mach.machine_on_host("lab-host", machines) is by_dns
        assert not (home / mach.HOSTS_FILE).exists()
        # The same observation once the file can be locked saves the name after all.
        (home / mach.HOSTS_FILE).with_suffix(".lock").rmdir()
        mach.note_host(by_dns, "lab-host")
        assert _saved_hosts() == {"lab": "lab-host"}
        assert by_dns.name not in mach._unsaved_hosts
    finally:
        mach._hosts.pop(by_ip.name, None)
        mach._hosts.pop(by_dns.name, None)
        mach._unsaved_hosts.discard(by_dns.name)


def _forget_hosts(*machines: mach.Machine) -> None:
    """Drop what this process remembers of the host names of *machines*."""
    for machine in machines:
        mach._hosts.pop(machine.name, None)
        mach._unsaved_hosts.discard(machine.name)


@unreadable_file
def test_a_hosts_file_that_cannot_be_read_keeps_its_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A host name noted while the hosts file cannot be read waits in memory for its save.

    The failed read was taken for a file without names, and the note
    wrote its one name over those of every other machine; so did a
    registry edit, which is refused now.  So was a file that is no
    JSON object: one cut short kept none of its names.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    first, second = (
        mach.Machine(name, f"https://{name}.example.org:8787") for name in ("first", "second")
    )
    hosts = tmp_path / mach.HOSTS_FILE
    _forget_hosts(first, second)
    try:
        mach.note_host(first, "host-first")
        saved = hosts.read_bytes()
        hosts.chmod(0)
        try:
            mach.note_host(second, "host-second")
            assert mach.machine_on_host("host-second", [first, second]) is second
            with pytest.raises(PermissionError):
                mach.save_machines([first, second])
            assert not mach.machines_file().exists()
            assert _saved_hosts() == {}  # a reader takes the file for one without names
        finally:
            hosts.chmod(0o600)
        assert hosts.read_bytes() == saved
        mach.note_host(second, "host-second")  # the same observation saves the name after all
        assert _saved_hosts() == {"first": "host-first", "second": "host-second"}
        whole = hosts.read_text(encoding="utf-8")
        for junk in (whole[: whole.rindex("]")], "[]"):  # cut short; no object
            hosts.write_text(junk, encoding="utf-8")
            mach.note_host(second, "other-host")
            assert mach.machine_on_host("other-host", [first, second]) is second
            with pytest.raises(mach.MachineError, match="host names"):
                mach.save_machines([first, second])
            assert not mach.machines_file().exists()
            assert hosts.read_text(encoding="utf-8") == junk
            assert _saved_hosts() == {}
        hosts.write_text(whole, encoding="utf-8")  # repaired
        mach.note_host(second, "other-host")
        assert _saved_hosts() == {"first": "host-first", "second": "other-host"}
    finally:
        _forget_hosts(first, second)


@unreadable_file
def test_legacy_host_names_wait_for_a_registry_that_can_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bare host name is bound to its machine's address once the registry can be read.

    A registry that could not be read, or was JSON of another shape,
    was taken for one without machines: every bare host name was
    dropped as that of no machine, and the file written back without
    it, by a reader and by a note alike.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    first, second = (
        mach.Machine(name, f"https://{name}.example.org:8787") for name in ("first", "second")
    )
    mach.save_machines([first, second])
    registry, hosts = mach.machines_file(), tmp_path / mach.HOSTS_FILE
    whole = registry.read_text(encoding="utf-8")
    legacy = json.dumps({"first": "host-first", "second": "host-second"})
    hosts.write_text(legacy, encoding="utf-8")
    _forget_hosts(first, second)
    try:
        for deny in (partial(registry.chmod, 0), partial(registry.write_text, '{"machines": 5}')):
            deny()
            try:
                assert mach._saved_records() == {}
                mach.note_host(second, "other-host")
                assert mach.machine_on_host("other-host", [first, second]) is second
            finally:
                registry.chmod(0o600)
            assert hosts.read_text(encoding="utf-8") == legacy
        registry.write_text(whole, encoding="utf-8")
        assert _saved_hosts() == {"first": "host-first", "second": "host-second"}
        assert json.loads(hosts.read_text(encoding="utf-8"))["first"] == ["host-first", first.url]
        mach.note_host(second, "other-host")
        assert _saved_hosts() == {"first": "host-first", "second": "other-host"}
    finally:
        _forget_hosts(first, second)


def test_a_host_name_whose_save_failed_is_saved_by_its_next_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A save that ends later does not take a newer name, which was not saved, for saved.

    A thread that had saved a machine's host name unmarked the name
    after it let go of the hosts file.  Another thread's newer name,
    known in memory only because the file was busy, was unmarked with
    it: the next identical observation found it in memory, took it for
    saved and wrote nothing, and the file kept the older name.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    monkeypatch.setattr(mach, "HOSTS_LOCK_TIMEOUT", 0.2)
    lab = mach.Machine("lab", "https://lab.example.org:8787")
    _forget_hosts(lab)
    older = threading.Thread(target=mach.note_host, args=(lab, "old-host"))
    try:
        # Held as it lets go of the hosts file: the older name is saved and remembered.
        with Pause(file_lock.unlock.__code__, partial(on_thread, older)) as letting_go:
            older.start()
            assert letting_go.paused.wait(30), "the older name was never saved"
            mach.note_host(lab, "new-host")  # the file is busy: in memory only
            assert mach.machine_on_host("new-host", [lab]) is lab
        older.join(30)
        assert not older.is_alive()
        assert _saved_hosts() == {"lab": "old-host"}
        mach.note_host(lab, "new-host")
        assert _saved_hosts() == {"lab": "new-host"}
    finally:
        if older.ident is not None:
            older.join(30)
        _forget_hosts(lab)


_NOTE_HOST_IN_A_PROCESS = """
import sys, time
from pathlib import Path
from kiss.agents.sorcar import machines as mach
name, host, go, ready = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
ready.touch()
deadline = time.monotonic() + 60
while not go.exists() and time.monotonic() < deadline:
    time.sleep(0.01)
if not go.exists():
    sys.exit("never told to note")
mach.note_host(mach.Machine(name, "https://" + name + ".example.org:8787"), host)
"""


def test_host_names_noted_at_once_all_survive(tmp_path: Path) -> None:
    """Host names noted by two threads, or two processes, at once are all saved.

    ``note_host`` wrote this process's whole mapping: a first writer
    delayed between serialising and writing put its older mapping over
    a second writer's newer file, and the second machine's name was
    lost from disk for good, as a later identical observation finds it
    in memory and writes nothing (audit S5/F2).  A ``/sync_history_and_memory``
    process noting a machine beside the daemon lost names the same way.
    The thread schedule is forced with a profile hook that holds the
    first writer at its write while the second one notes (now waiting
    for the file lock, so the hold times out); the processes load the
    module first and note on a signal, so each starts from the same
    saved mapping.
    """
    machines = [
        mach.Machine("first", "https://first.example.org:8787"),
        mach.Machine("second", "https://second.example.org:8787"),
        mach.Machine("p1", "https://p1.example.org:8787"),
        mach.Machine("p2", "https://p2.example.org:8787"),
    ]
    for machine in machines:
        mach._hosts.pop(machine.name, None)
    write_code = mach.atomic_write_text.__code__
    writing, noted = threading.Event(), threading.Event()

    first = threading.Thread(target=mach.note_host, args=(machines[0], "host-first"))
    second = threading.Thread(target=mach.note_host, args=(machines[1], "host-second"))

    def hold_the_first_write(frame: FrameType, event: str, arg: Any) -> None:
        if (
            event == "call" and frame.f_code is write_code and not writing.is_set()
            and threading.current_thread() is first
        ):
            writing.set()
            noted.wait(2.0)

    previous_profile = threading.getprofile()
    try:
        threading.setprofile(hold_the_first_write)
        try:
            first.start()
        finally:
            threading.setprofile(previous_profile)
        assert writing.wait(30), "the first writer never reached its write"
        second.start()
        second.join(30)
        noted.set()
        first.join(30)
        assert not first.is_alive() and not second.is_alive()
        saved = _saved_hosts()
        assert {"first": "host-first", "second": "host-second"}.items() <= saved.items(), saved

        go = tmp_path / "go"
        script = [sys.executable, "-c", _NOTE_HOST_IN_A_PROCESS]
        names = ("p1", "p2")
        ready = [tmp_path / ("ready-" + name) for name in names]
        processes: list[subprocess.Popen[bytes]] = []
        try:
            for name, flag in zip(names, ready, strict=True):
                processes.append(
                    subprocess.Popen([*script, name, "host-" + name, str(go), str(flag)]),
                )
            assert wait_for(partial(_all_exist, ready), 60), "a process never loaded machines"
            go.touch()
            for process in processes:
                assert process.wait(60) == 0
        finally:
            for process in processes:
                process.kill()
                process.wait(30)
        saved = _saved_hosts()
        assert {
            "first": "host-first", "second": "host-second", "p1": "host-p1", "p2": "host-p2",
        }.items() <= saved.items(), saved
        # Reloaded, every machine's synced rows name it although none answers.
        rows: list[dict[str, Any]] = [{"origin": "host-" + m.name} for m in machines]
        mach.label_synced_rows(rows, machines)
        assert [row["machine"] for row in rows] == ["first", "second", "p1", "p2"]
    finally:
        noted.set()
        for machine in machines:
            mach._hosts.pop(machine.name, None)


def _all_exist(paths: list[Path]) -> bool:
    """Whether every one of *paths* exists."""
    return all(path.exists() for path in paths)


def _noting_the_late_host(frame_locals: dict[str, Any]) -> bool:
    """A :class:`Pause` matcher on ``note_host``: the call that notes ``late-old-host``."""
    return bool(frame_locals.get("host") == "late-old-host")


def _old_cache_pair(frame_locals: dict[str, Any]) -> bool:
    """Match the legacy reader's delayed cache publication."""
    return bool(frame_locals["records"].get("cache-pair") == (
        "old-host", "https://old.example:8787",
    ))


class _OpcodeStep:
    """Hold a call before one instruction of *function*, counted from the function's entry."""

    def __init__(self, function: Callable[..., object], step: int) -> None:
        """Create the gates of the hold before instruction number *step* (0 is the first)."""
        self.code = function.__code__
        self.step = step
        self.seen = 0  # the instructions the function has started
        self.held = threading.Event()  # the call is held, or over without reaching the step
        self.route = threading.Event()

    def __call__(self, frame: FrameType, event: str, arg: Any) -> Any:
        """Trace the function by instruction and hold its thread before number ``step``."""
        if frame.f_code is not self.code:
            return None
        frame.f_trace_opcodes = True
        if event == "opcode":
            if self.seen == self.step:
                self.held.set()
                self.route.wait(30)
            self.seen += 1
        return self


def _held_at_step(call: Callable[[], object], boundary: _OpcodeStep) -> None:
    """Make the production *call*, held before the instruction *boundary* names."""
    previous = sys.gettrace()
    sys.settrace(boundary)
    try:
        call()
    finally:
        sys.settrace(previous)
        boundary.held.set()


def test_a_host_name_that_waits_for_its_save_outlasts_the_save_of_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A name that memory alone holds is saved by its next observation, whatever else is saved.

    The save of another machine's name took every name of the file
    into memory as saved: the older name of this machine with them.
    The newer one was forgotten, and an observation of it that had
    found it in memory, and then found it unmarked, saved nothing.
    The other save lands before each instruction of the observation
    in turn.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    lab, box = (mach.Machine(name, f"https://{name}.example.org:8787") for name in ("lab", "box"))
    lock = (tmp_path / mach.HOSTS_FILE).with_suffix(".lock")
    _forget_hosts(lab, box)
    step = 0
    try:
        while True:
            mach.note_host(lab, "old-host")
            lock.unlink()
            lock.mkdir()  # the hosts file cannot be locked: the newer name waits in memory
            mach.note_host(lab, "new-host")
            lock.rmdir()
            boundary = _OpcodeStep(mach.note_host, step)
            again = partial(mach.note_host, lab, "new-host")
            retry = threading.Thread(target=_held_at_step, args=(again, boundary))
            other = threading.Thread(target=mach.note_host, args=(box, f"box-host-{step}"))
            retry.start()
            try:
                assert boundary.held.wait(30), "the observation neither reached the step nor ended"
                other.start()
                other.join(0.05)  # it waits for the hosts file where the observation holds it
                assert mach.machine_on_host("new-host", [lab, box]) is lab
            finally:
                boundary.route.set()  # the held observation goes on before the home is reset
                retry.join(30)
                if other.ident is not None:
                    other.join(30)
            assert not retry.is_alive() and not other.is_alive()
            assert _saved_hosts() == {"lab": "new-host", "box": f"box-host-{step}"}, step
            if boundary.seen <= step:
                break
            step += 1
        assert step, "the observation was never held"
    finally:
        _forget_hosts(lab, box)


def _routed_across_a_stale_refresh(
    home: Path, old: mach.Machine, new: mach.Machine, step: int,
) -> list[dict[str, Any]] | None:
    """Route *old*'s host for *new* while *old*'s delayed refresh lands inside ``_host_of``.

    The reader of *old*'s registration has loaded the legacy pair and
    is held before publishing it; *new* replaces the registration and
    its daemon is heard; routing for *new* is held before instruction
    *step* of ``_host_of`` while the reader publishes its stale pair.

    Returns:
        The row as routed for *new*, or None when ``_host_of`` ended
        before that instruction (nothing was interleaved).
    """
    mach.save_machines([old])
    (home / mach.HOSTS_FILE).write_text('{"cache-pair": "old-host"}')
    mach._hosts.pop(old.name, None)
    old_rows: list[dict[str, Any]] = [{"origin": "old-host"}]
    new_rows: list[dict[str, Any]] = [{"origin": "old-host"}]
    boundary = _OpcodeStep(mach._host_of, step)
    reader = threading.Thread(target=mach.label_synced_rows, args=(old_rows, [old]))
    label = partial(mach.label_synced_rows, new_rows, [new])
    router = threading.Thread(target=_held_at_step, args=(label, boundary))
    try:
        with Pause(mach._remember_hosts.__code__, _old_cache_pair) as loaded:
            reader.start()
            assert loaded.paused.wait(30), "legacy refresh was not reached"
            mach.save_machines([new])
            mach.note_host(new, "new-host")
            router.start()
            assert boundary.held.wait(30), "routing neither reached the step nor ended"
            loaded.release()
            reader.join(30)
            assert not reader.is_alive()
            boundary.route.set()
            router.join(30)
            assert not router.is_alive()
        assert mach._saved_records() == {new.name: ("new-host", new.url)}
        return new_rows if boundary.seen > step else None
    finally:
        boundary.route.set()
        if reader.ident is not None:
            reader.join(30)
        if router.ident is not None:
            router.join(30)
        mach._hosts.pop(old.name, None)


def test_host_and_address_come_from_one_cache_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A delayed legacy refresh cannot mix its host with a replacement's validated address.

    The refresh lands before each instruction of ``_host_of`` in turn,
    so wherever a reader takes the host apart from the address it
    validated, one of the schedules falls in between: a reader that
    checked the replacement's address and then loaded the host routed
    the previous daemon's history to the replacement.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    old = mach.Machine("cache-pair", "https://old.example:8787")
    new = mach.Machine("cache-pair", "https://new.example:8787")
    step = 0
    while (rows := _routed_across_a_stale_refresh(tmp_path, old, new, step)) is not None:
        assert rows == [{}], (
            f"old-host history was routed to the replacement daemon (refresh before step {step})"
        )
        step += 1
    assert step, "routing was never held inside _host_of"


def test_a_name_registered_again_does_not_inherit_the_previous_daemons_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A host name belongs to the registration that gave it, not to the machine's name.

    Remembered by name alone, the host of the daemon a name was
    registered for before sent that daemon's synced rows to the name's
    new daemon, and a history reply of the old registration that
    landed after the new daemon's first put the old host name back
    (audit 2026-11-21, S7 F4).  The late reply is a thread held as it
    enters ``note_host``; the new daemon is heard by another process,
    whose saved name replaces the one this process remembers.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path))
    old = mach.Machine("lab", "https://old.example.org:8787")
    new = mach.Machine("lab", "https://lab.example.org:8787")
    by_ip = mach.Machine("10.0.0.7", "https://10.0.0.7:8787")
    moved = mach.Machine("10.0.0.7", "https://10.0.0.7:9000")
    late = threading.Thread(target=mach.note_host, args=(old, "late-old-host"))
    try:
        mach.save_machines([old])
        mach.note_host(old, "old-host")
        assert mach.machine_on_host("old-host", [old]) is old
        with Pause(mach.note_host.__code__, _noting_the_late_host) as held:
            late.start()
            assert held.paused.wait(30), "the late reply never reached note_host"
            mach.save_machines([new])
            rows: list[dict[str, Any]] = [{"origin": "old-host"}]
            mach.label_synced_rows(rows, [new])
            assert rows == [{}], "the old daemon's row was sent to the new daemon"
            go = tmp_path / "go"
            go.touch()
            script = [
                sys.executable, "-c", _NOTE_HOST_IN_A_PROCESS,
                "lab", "new-host", str(go), str(tmp_path / "ready"),
            ]
            subprocess.run(script, check=True, capture_output=True, timeout=60)
            rows = [{"origin": "new-host"}, {"origin": "old-host"}]
            mach.label_synced_rows(rows, [new])
            assert rows == [{"machine": "lab", "machine_url": new.url}, {}]
        late.join(30)
        assert not late.is_alive()
        assert _saved_hosts() == {"lab": "new-host"}
        assert mach.machine_on_host("new-host", [new]) is new
        assert mach.machine_on_host("late-old-host", [new]) is None
        # Restarted, the name is still the new registration's alone; the
        # machine's own label follows the same rule.
        mach._hosts.clear()
        rows = [{"origin": "new-host"}]
        mach.label_synced_rows(rows, [old])
        assert rows == [{}]
        mach.note_host(by_ip, "gpu-box")
        assert (mach.machine_label(by_ip), mach.machine_label(moved)) == ("gpu-box", "10.0.0.7")
        # A legacy observation is bound to the registration under which it loads.
        (tmp_path / mach.HOSTS_FILE).write_text('{"lab": "bare-host", "odd": 7, "pair": [1, 2]}')
        mach._hosts.clear()
        rows = [{"origin": "bare-host"}]
        mach.label_synced_rows(rows, [new])
        assert rows == [{"machine": "lab", "machine_url": new.url}]
        assert json.loads((tmp_path / mach.HOSTS_FILE).read_text()) == {
            "lab": ["bare-host", new.url],
        }, "the first legacy observation must persist its provenance, not rebind on each read"
        mach.save_machines([old])
        rows = [{"origin": "bare-host"}]
        mach.label_synced_rows(rows, [old])
        assert rows == [{}], "a legacy observation was rebound to the replacement daemon"
        # The binding must survive a fresh interpreter, not just an in-memory cache.
        check = subprocess.run(
            [sys.executable, "-c",
             "from kiss.agents.sorcar import machines as m; "
             "rows = [{'origin': 'bare-host'}]; m.label_synced_rows(rows, m.load_machines()); "
             "assert rows == [{}], rows"],
            check=False, capture_output=True, text=True, timeout=60,
        )
        assert check.returncode == 0, check.stderr
        (tmp_path / mach.HOSTS_FILE).write_text('{"orphan": "unknown-host"}')
        orphan = mach.Machine("orphan", "https://new.example.org:8787")
        mach.save_machines([orphan])
        rows = [{"origin": "unknown-host"}]
        mach.label_synced_rows(rows, [orphan])
        assert rows == [{}], "an unregistered legacy observation cannot bind to a new machine"
    finally:
        if late.is_alive():
            late.join(30)
        for name in ("lab", "10.0.0.7"):
            mach._hosts.pop(name, None)


def test_add_machine_pins_the_ca_checks_the_password_and_saves(remote: RemoteDaemon) -> None:
    """A good address and password register the machine by its key; its CA is pinned.

    The password is proved to the daemon and kept nowhere: the entry
    holds the key the daemon answered the enrolment with.
    """
    machine = mach.add_and_introduce("box", f"127.0.0.1:{remote.port}", "secret-1").machine
    assert machine.key and machine == mach.Machine("box", remote.url, key=machine.key)
    assert mach.load_machines() == [machine]
    assert "secret-1" not in mach.machines_file().read_text(encoding="utf-8")
    pem = machine.cert_file().read_text(encoding="utf-8")
    assert pem == (remote.home / "tls" / "ca.pem").read_text(encoding="utf-8")
    assert not list(machine.cert_file().parent.glob(".box.pem.*"))
    # The pinned CA really is what the link verifies against.
    ctx = ssl.create_default_context(cafile=str(machine.cert_file()))
    assert ctx.cert_store_stats()["x509_ca"] == 1
    assert mach.machine_status(machine) == "reachable"

    # Re-adding the same name replaces the entry (no duplicates), and a pin
    # that is no longer text: registering again is how a broken pin is mended.
    machine.cert_file().write_bytes(b"\xff\xfe no certificate")
    again = mach.add_and_introduce("box", remote.url, "secret-1").machine
    assert again == machine and mach.load_machines() == [again]
    assert mach.machine_status(again) == "reachable"

    assert mach.remove_and_tell("box") is not None
    assert mach.load_machines() == []
    assert not machine.cert_file().exists()


def test_add_machine_pins_the_leaf_when_there_is_no_ca(remote_leaf: RemoteDaemon) -> None:
    """A daemon with its own certificate files is pinned by that certificate."""
    machine = mach.add_and_introduce("leaf", remote_leaf.url, LEAF_PASSWORD).machine
    assert "BEGIN CERTIFICATE" in machine.cert_file().read_text(encoding="utf-8")
    assert mach.machine_status(machine) == "reachable"
    page = mach.fetch_history(machine, "", "", 10)
    assert [(r["machine"], r["title"], r["machine_url"]) for r in page.rows] == [
        ("leaf", "leaf task", remote_leaf.url),
    ]
    assert page.date_min is not None and page.date_max is not None
    assert page.date_min <= page.rows[0]["timestamp"] <= page.date_max


def test_add_machine_rejects_bad_input_and_keeps_the_old_entry(
    remote: RemoteDaemon, remote_leaf: RemoteDaemon,
) -> None:
    """Nothing changes when the name, the password or the address is wrong."""
    for name in ("bad name!", "box\n"):  # the tool passes a model's name on unstripped
        with pytest.raises(mach.MachineError, match="not a valid machine name"):
            mach.add_and_introduce(name, remote.url, "secret-1")
    # A name that means this machine: a task for the machine would run here.
    for name in (mach.local_machine_name(), "localhost", mach.LOCAL_MACHINE):
        with pytest.raises(mach.MachineError, match="is a name of this machine"):
            mach.add_and_introduce(name, remote.url, "secret-1")
    # A malformed address is refused the same way, named or not, by the panel as by the tool.
    for name, address in (("box", "[abc"), ("", "[abc"), ("", "ksen@[abc"), ("", "[@[v1.x]")):
        with pytest.raises(mach.MachineError, match="is not a(n SSH| machine) address"):
            mach.add_and_introduce(name, address)
    error, info = sidebar_panels.machine_action("add", "", "[abc")
    assert "not a machine address" in error and info == ""
    with pytest.raises(mach.MachineError, match="rejected the password"):
        mach.add_and_introduce("box", remote.url, "wrong")
    assert mach.load_machines() == []
    with pytest.raises(mach.MachineError, match="is unreachable"):
        mach.add_and_introduce("box", f"https://127.0.0.1:{find_free_port()}", "")
    assert mach.load_machines() == []
    assert not (mach.machine_home() / mach.MACHINE_CERTS_DIR / "box.pem").exists()

    # A failed replacement leaves the registered machine and its pin intact.
    box = mach.add_and_introduce("box", remote.url, "secret-1").machine
    pin = box.cert_file().read_text(encoding="utf-8")
    with pytest.raises(mach.MachineError, match="rejected the password"):
        mach.add_and_introduce("box", remote_leaf.url, "wrong")
    assert mach.load_machines() == [box]
    assert box.cert_file().read_text(encoding="utf-8") == pin
    assert mach.machine_status(box) == "reachable"


def _send_in_pieces(
    listener: socket.socket, ctx: ssl.SSLContext, reply: bytes, piece: int, cut_short: list[bool],
) -> None:
    """Send *reply* to *listener*'s next TLS connection, *piece* bytes every 10 ms.

    *cut_short* gets whether the peer was gone before the whole reply was sent.
    """
    try:
        conn, _ = listener.accept()
        conn.settimeout(30)  # an accepted socket blocks whatever the listener's timeout
        with ctx.wrap_socket(conn, server_side=True) as tls:
            tls.recv(4096)
            for start in range(0, len(reply), piece):
                tls.sendall(reply[start:start + piece])
                time.sleep(0.01)
        cut_short.append(False)
    except OSError:
        cut_short.append(True)


def test_pin_certificate_gives_up_on_a_peer_that_is_no_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whatever answers ``/ca.crt`` in a daemon's place is a ``MachineError``, in bounded time.

    ``http.client``'s own errors (a TLS peer that speaks no HTTP, a host
    it refuses) went past the callers' ``MachineError`` handlers.  A peer
    sending a few bytes at a time held the fetch while it kept sending
    (every read had the whole timeout), as did one a redirect led to,
    and a body was read to its end whatever its size.  The trickled
    replies last a minute: the fetch must hang up on them long before.
    """
    certfile, keyfile, _ca = make_test_tls(tmp_path)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile, keyfile)
    monkeypatch.setattr(mach, "REQUEST_TIMEOUT", 2.0)
    ok, moved = b"HTTP/1.1 200 OK\r\n", b"HTTP/1.1 302 Found\r\nContent-Length: 0\r\n"
    peers = [  # the reply, its piece size, the error, whether the fetch hangs up on it
        (b"220 mail.example ESMTP ready\r\n", 64, "Cannot reach .*ESMTP", False),
        (ok + b"X-Pad: y\r\n" * 600, 1, "Cannot reach .*timed out", True),
        (ok + b"Content-Length: 9000\r\n\r\n" + b"x" * 6000, 1, "Cannot reach .*timed out", True),
        (ok + b"\r\n" + b"x" * (mach.CERT_MAX_BYTES + 1), 1 << 21, "larger than", False),
        # Not followed: the leaf is asked for next, of a peer that takes one connection.
        (moved + b"Location: http://127.0.0.1:%d/\r\n\r\n" % find_free_port(), 64,
         "Cannot read the TLS certificate", False),
    ]
    with pytest.raises(mach.MachineError, match="Cannot reach"):
        mach.pin_certificate("https://not a host:8787")
    for reply, piece, error, hung_up_on in peers:
        cut_short: list[bool] = []
        with socket.create_server(("127.0.0.1", 0)) as listener:
            listener.settimeout(30)
            server = threading.Thread(
                target=_send_in_pieces, args=(listener, ctx, reply, piece, cut_short), daemon=True,
            )
            server.start()
            try:
                with pytest.raises(mach.MachineError, match=error):
                    mach.pin_certificate(f"https://127.0.0.1:{listener.getsockname()[1]}")
            finally:
                server.join(timeout=90)
        assert cut_short == [hung_up_on], reply[:40]


def test_concurrent_adds_keep_both_machines(
    strangers: tuple[RemoteDaemon, RemoteDaemon],
) -> None:
    """Two registrations at once both land (the registry edit is locked).

    The adds of one name come first, while neither daemon knows the other: the adds of
    two names name each daemon to the other, and a machine that is added from then on
    brings the other one, under the name it has there, which an add cannot change.
    """
    one, two = strangers
    errors: list[BaseException] = []

    def add(name: str, url: str) -> None:
        try:
            mach.add_and_introduce(name, url, "pw")
        except BaseException as exc:  # noqa: BLE001 — reported by the assertion below
            errors.append(exc)

    # Two registrations of the SAME name at once: whichever lands last
    # publishes its own pin with its own entry, so the survivor works.
    threads = [
        threading.Thread(target=add, args=("same", one.url), daemon=True),
        threading.Thread(target=add, args=("same", two.url), daemon=True),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert not any(thread.is_alive() for thread in threads), "a registration never ended"
    assert errors == []
    same = [m for m in mach.load_machines() if m.name == "same"]
    assert len(same) == 1
    assert len({m.key for m in mach.load_machines()}) == len(mach.load_machines())
    assert mach.machine_status(same[0]) == "reachable"
    assert not list(same[0].cert_file().parent.glob(".same.pem.*"))

    mach.remove_and_tell("same")
    assert mach.load_machines() == []
    threads = [
        threading.Thread(target=add, args=("box", one.url), daemon=True),
        threading.Thread(target=add, args=("leaf", two.url), daemon=True),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert not any(thread.is_alive() for thread in threads), "a registration never ended"
    assert errors == []
    assert {m.name for m in mach.load_machines()} == {"box", "leaf"}


def test_an_add_whose_name_another_add_took_reports_no_failed_dial(
    strangers: tuple[RemoteDaemon, RemoteDaemon],
) -> None:
    """An add that loses its name to another add before its first dial is no failed add.

    The race the test above lands only now and then, landed for sure:
    the first add is held between its registration and its first dial
    (:class:`Pause`: instrumentation, nothing is replaced) while a
    second add of the same name, for another daemon, lands with its own
    pin.  The first add is then dialled with the certificate it
    registered, not with that pin, and finds its name taken by another
    key: the add raises nothing and introduces its machine to no other
    machine (not even to the second daemon, which was registered as
    ``leaf`` when the first add registered and then removed), and the
    registry holds the add that landed last.  Neither daemon knows the
    other before (``strangers``): one that did would bring it.
    """
    remote, remote_leaf = strangers
    mach.add_and_introduce("leaf", remote_leaf.url, "pw")
    outcome: dict[str, Any] = {}

    def first_add() -> None:
        try:
            outcome["added"] = mach.add_and_introduce("same", remote.url, "pw")
        except BaseException as exc:  # noqa: BLE001 — reported by the assertion below
            outcome["error"] = exc

    def dials_the_first_daemon(frame_locals: dict[str, Any]) -> bool:
        return bool(frame_locals["machine"].url == remote.url)

    with Pause(mach.machine_status.__code__, dials_the_first_daemon) as held:
        first = threading.Thread(target=first_add)
        first.start()
        assert held.paused.wait(30)
        mach.remove_and_tell("leaf")
        second = mach.add_and_introduce("same", remote_leaf.url, "pw").machine
    first.join(60)

    assert not held.expired, "the first add was dialled before the second landed"
    assert "error" not in outcome
    added = outcome["added"]
    assert added.machine.url == remote.url
    assert (added.introduced, added.queued) == ([], [])
    assert mach.load_machines() == [second]
    assert mach.machine_status(second) == "reachable"


def test_fetch_history_pages_filters_and_stamps(remote: RemoteDaemon) -> None:
    """Rows come newest first with the machine stamp; query and limit apply."""
    machine = mach.add_and_introduce("box", remote.url, "secret-1").machine
    page = mach.fetch_history(machine, "", "", 50)
    assert _titles(page) == ["shared task", "remote beta", "remote alpha"]
    assert {r["machine"] for r in page.rows} == {"box"}
    assert {r["machine_url"] for r in page.rows} == {remote.url}
    assert page.rows[0]["task_id"] == ID_SHARED and page.rows[0]["id"] == "chat-shared"
    assert _titles(mach.fetch_history(machine, "alpha", "", 50)) == ["remote alpha"]
    assert _titles(mach.fetch_history(machine, "", "", 2)) == ["shared task", "remote beta"]
    assert mach.fetch_history(machine, "", "coding", 50).rows == []


def test_the_pages_of_a_former_signed_in_user_are_not_kept(remote: RemoteDaemon) -> None:
    """A machine's pages are remembered for nobody and for the user signed in last, no other."""
    machine = mach.add_and_introduce("box", remote.url, "secret-1").machine
    mach.save_machines([machine])
    empty = mach.HistoryPage()
    for user in ("", "first@example.com", "second@example.com"):
        for scope in ("", "mine"):
            page = mach.merged_history(empty, [machine], "", "", 0, 50, user=user, scope=scope)
            assert len(page.rows) == 3, "the machine, signed in nowhere, takes each for its owner"
    assert {key[6:] for key in mach._last_pages} == {
        ("", ""), ("", "mine"), ("second@example.com", ""), ("second@example.com", "mine"),
    }
    # A fetch of the first user's is still under way when the second asks again: the page
    # it brings afterwards is not kept, and it takes none of the second user's away.
    with Pause(mach.note_host.__code__, lambda _locals: True) as held:
        late = mach.merged_history(empty, [machine], "", "", 0, 50, user="first@example.com")
        assert held.paused.is_set() and late.rows == []
        mach.merged_history(empty, [machine], "", "", 0, 50, user="second@example.com")
    _wait_for_fetches_to_end()
    assert {key[6:] for key in mach._last_pages} == {
        ("", ""), ("", "mine"), ("second@example.com", ""),
    }


def test_link_survives_a_dropped_socket_and_reports_a_dead_machine(
    remote: RemoteDaemon, tmp_path: Path,
) -> None:
    """The cached link reconnects after a close; an unreachable machine raises."""
    machine = mach.add_and_introduce("box", remote.url, "secret-1").machine
    link = mach.link_for(machine)
    assert link is mach.link_for(machine)
    assert link.request({"type": "ping"}, "pong")["type"] == "pong"
    link.close()
    assert link.request({"type": "ping"}, "pong")["type"] == "pong"
    assert len(mach.fetch_history(machine, "", "", 50).rows) == 3
    # The whole wait is bounded, however many unrelated frames arrive.
    with pytest.raises(mach.MachineError, match="did not answer"):
        link.request({"type": "ping"}, "never-sent", timeout=0.5)
    assert link._health.retry_at > time.monotonic()
    link._health.retry_at = 0.0
    assert link.request({"type": "ping"}, "pong")["type"] == "pong"
    # An already expired deadline fails even when the reply is buffered,
    # and with the reply's timeout when the thread that writes the
    # command waits for a core first (a loaded box: full-suite run of
    # 2026-11-05), not with a write failure that blames the daemon.
    assert link._ws is not None
    link._ws.send(json.dumps({"type": "ping"}))
    time.sleep(0.3)
    previous_profile = threading.getprofile()
    threading.setprofile(_hold_send_thread)
    try:
        with pytest.raises(mach.MachineError, match="no pong within 0s"):
            link.request({"type": "ping"}, "pong", timeout=0.0)
    finally:
        threading.setprofile(previous_profile)
    assert link._health.retry_at > time.monotonic()
    link._health.retry_at = 0.0
    assert link.request({"type": "ping"}, "pong")["type"] == "pong"

    dead = mach.Machine("dead", f"https://127.0.0.1:{find_free_port()}", key=UNUSED_KEY)
    dead.cert_file().write_text(machine.cert_file().read_text(), encoding="utf-8")
    mach.save_machines([machine, dead])
    with pytest.raises(mach.MachineError, match="unreachable"):
        mach.fetch_history(dead, "", "", 50)
    assert "unreachable" in mach.machine_status(dead)
    # The cached link backs off: the next attempt fails at once, with the
    # same message, without touching the network (a closed port would
    # answer instantly anyway, so the backoff deadline is what proves it).
    dead_link = mach.link_for(dead)
    assert dead_link._health.retry_at > time.monotonic()
    retry_at = dead_link._health.retry_at = time.monotonic() + 3600
    failures = dead_link._health.failures
    with pytest.raises(mach.MachineError, match="unreachable"):
        mach.fetch_history(dead, "", "", 50)
    # A dial would have failed again: one more failure, a new back-off.
    assert (dead_link._health.retry_at, dead_link._health.failures) == (retry_at, failures)
    dead_link._health.retry_at = 0.0  # expired: the next attempt connects again
    with pytest.raises(mach.MachineError, match="unreachable"):
        dead_link.request({"type": "ping"}, "pong")
    # A pin that does not match the daemon is a refused TLS handshake.
    wrong = mach.Machine("wrong", remote.url, key=machine.key)
    unrelated_cert, _key, _ca = make_test_tls(tmp_path)
    wrong.cert_file().write_text(unrelated_cert.read_text(), encoding="utf-8")
    assert "refused the TLS handshake" in mach.machine_status(wrong)
    # So is no pin at all: the system's trust store verifies then, as it
    # does a tunnel's URL, and it does not know a daemon's own CA.
    os.unlink(wrong.cert_file())
    assert "refused the TLS handshake" in mach.machine_status(wrong)
    # An unreadable pin is a machine error too, never an exception.
    wrong.cert_file().write_text("not a certificate", encoding="utf-8")
    assert "no usable pinned certificate" in mach.machine_status(wrong)
    os.unlink(wrong.cert_file())
    os.unlink(dead.cert_file())


def _request_a_reply_that_never_comes(
    link: mach.MachineLink, timeout: float, errors: list[BaseException],
) -> None:
    """Thread body: a request that holds the link's lock for its whole *timeout*.

    A wrong outcome is put in *errors*, for the test's thread to assert on.
    """
    try:
        with pytest.raises(mach.MachineError, match="did not answer"):
            link.request({"type": "ping"}, "never-sent", timeout=timeout)
    except BaseException as exc:  # noqa: BLE001 — reported by the test's assertion
        errors.append(exc)


def test_a_stream_handshake_does_not_wait_behind_a_request(remote: RemoteDaemon) -> None:
    """A stream connects beside a request in flight on the shared socket.

    ``open_connection`` counted its handshake in and out under the
    link's lock, which a request holds for its whole exchange: a chat
    tab's stream could not even start its handshake until an unrelated
    request on the machine had returned (its reply budget, up to the
    request's timeout), and its own timeout did not bound that wait.
    """
    machine = mach.add_and_introduce("box", remote.url, "secret-1").machine
    link = mach.link_for(machine)
    assert link.request({"type": "ping"}, "pong")["type"] == "pong"
    errors: list[BaseException] = []
    waiting = threading.Thread(
        target=_request_a_reply_that_never_comes, args=(link, 6.0, errors), daemon=True,
    )
    try:
        with Pause(mach.MachineLink._exchange.__code__, partial(on_thread, waiting)) as held:
            waiting.start()
            assert held.paused.wait(30), "the request never reached its exchange"
            # Held in its exchange, the request has the link's lock.
            link.open_connection(timeout=5.0).close()
            assert not held.expired, "the stream only connected once the request was let go"
    finally:
        waiting.join(30)
        link._health.retry_at = 0.0
    assert not waiting.is_alive()
    assert errors == []


def _opens_a_stream(
    link: mach.MachineLink, streams: list[ClientConnection], errors: list[Exception],
) -> None:
    """Thread body: ``open_connection`` on *link*, its result or error collected."""
    try:
        streams.append(link.open_connection(timeout=5.0))
    except mach.MachineError as exc:
        errors.append(exc)


def test_a_retired_link_never_starts_a_stream_handshake(remote: RemoteDaemon) -> None:
    """A retirement that returned leaves no stream handshake to start afterwards.

    ``open_connection`` checks the link's availability outside the
    dial lock, then counts its handshake in under it: a ``retire``
    landing between the two found no handshake to wait for and
    returned, and the handshake went on to open its socket (for an
    SSH machine, its tunnel) after ``close_links`` had swept them.
    The retirement check is repeated under the dial lock, where the
    count is: a handshake counted in is one the retirement waits for,
    and one the retirement no longer waits for never starts.
    """
    machine = mach.add_and_introduce("box", remote.url, "secret-1").machine
    link = mach.link_for(machine)
    streams: list[ClientConnection] = []
    errors: list[Exception] = []
    opening = threading.Thread(target=_opens_a_stream, args=(link, streams, errors))
    # Held at the entry of ``locked_call(self._idle, self._start_dial)``:
    # the availability check has passed, the handshake is not counted.
    with Pause(
        locked_call.__code__, lambda local: getattr(local["fn"], "__name__", "") == "_start_dial",
    ) as held:
        opening.start()
        assert held.paused.wait(30), "open_connection about to count its handshake in"
        started = time.monotonic()
        link.retire()
        assert time.monotonic() - started < 5.0, "retire waited for a handshake not started"
    opening.join(30)
    assert not opening.is_alive()
    for stream in streams:
        stream.close()
    assert streams == [], "a stream handshake started on the retired link"
    assert len(errors) == 1 and "registry changed" in str(errors[0])
    assert not link._dialing


@pytest.mark.skipif(not thread_start_can_be_starved(), reason="Thread.start cannot be starved")
def test_a_dial_out_of_threads_is_a_machine_error(remote: RemoteDaemon) -> None:
    """Out of threads at the WebSocket client's receive thread, a dial fails as any other does.

    The thread's ``RuntimeError`` escaped ``_dial``, whose callers answer
    ``MachineError`` only.  ``RLIMIT_NPROC`` is lowered for exactly that
    start by a :class:`Pause` hook (instrumentation, nothing replaced) when
    the thread is built; the client closes the socket it had opened.
    """
    link = mach.link_for(mach.add_and_introduce("box", remote.url, "secret-1").machine)
    sockets: list[socket.socket] = []

    def starve_the_reader(frame_locals: dict[str, Any]) -> bool:
        target = frame_locals["target"]
        if getattr(target, "__name__", "") == "recv_events":
            sockets.append(target.__self__.socket)
            starved.enter_context(nproc_limit_lowered_to_one())
        return False

    with ExitStack() as starved, Pause(threading.Thread.__init__.__code__, starve_the_reader):
        with pytest.raises(mach.MachineError, match="the connection could not start"):
            link.open_connection(timeout=5.0)
    assert [sock.fileno() for sock in sockets] == [-1], "the socket was left open"
    assert not link._dialing and link._health.retry_at > time.monotonic()
    link._health.retry_at = 0.0
    link.open_connection(timeout=5.0).close()


@pytest.mark.skipif(not thread_start_can_be_starved(), reason="Thread.start cannot be starved")
def test_a_lookup_out_of_threads_is_an_unanswered_one() -> None:
    """Out of threads, a lookup waited for on a thread of its own ends as one nobody answered.

    ``is_local_machine`` and ``pin_certificate`` run what a resolver may
    never answer on a helper thread (audit 2026-11-12, B4); the
    ``RuntimeError`` of a thread that cannot start does not escape them.
    """
    refused = "Cannot reach https://127.0.0.1:1: can't start new thread"
    with nproc_limit_lowered_to_one():
        assert mach.is_local_machine("stranger.invalid") is False  # its full name?
        assert mach.is_local_machine("203.0.113.9") is False  # an address of its name?
        with pytest.raises(mach.MachineError, match=refused):
            mach.pin_certificate("https://127.0.0.1:1")


@pytest.mark.skipif(not thread_start_can_be_starved(), reason="Thread.start cannot be starved")
def test_a_frame_writer_out_of_threads_is_a_machine_error(remote: RemoteDaemon) -> None:
    """Out of threads at the thread a frame is written on, a request fails as any other does.

    ``send`` writes a frame too long for its caller to write itself
    on a helper thread; that thread's ``RuntimeError`` escaped the
    handshake (its ``auth`` frame) and a request on a kept socket (its
    command, padded here to that length) alike.
    """
    link = mach.link_for(mach.add_and_introduce("box", remote.url, "secret-1").machine)
    long_ping = {"type": "ping", "pad": "p" * local_endpoint._AT_ONCE_CHARS}

    def starve_the_writer(frame_locals: dict[str, Any]) -> bool:
        if frame_locals["name"] == "sorcar-local-send":
            starved.enter_context(nproc_limit_lowered_to_one())
        return False

    for kept in (False, True):  # the handshake's auth frame, then a kept socket's command
        assert (link._ws is not None) is kept
        with ExitStack() as starved, Pause(threading.Thread.__init__.__code__, starve_the_writer):
            with pytest.raises(mach.MachineError, match="can't start new thread"):
                link.request(long_ping, "pong")
        assert link._ws is None and link._health.retry_at > time.monotonic()
        link._health.retry_at = 0.0
        assert link.request({"type": "ping"}, "pong")["type"] == "pong"


def test_an_unusable_proxy_setting_is_a_machine_error(
    remote: RemoteDaemon, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``$https_proxy`` the WebSocket client cannot use fails the dial as any other does.

    The client's ``InvalidProxy`` is neither an ``InvalidHandshake`` nor an
    ``OSError``: it escaped ``_dial``, so the status check raised it and one
    such machine cost the CHATS panel its whole merged reply, local rows too.
    """
    machine = mach.add_and_introduce("box", remote.url, "secret-1").machine
    monkeypatch.setenv("https_proxy", "bogus://127.0.0.1:1")
    for name in ("no_proxy", "NO_PROXY", "wss_proxy", "WSS_PROXY", "socks_proxy", "SOCKS_PROXY"):
        monkeypatch.delenv(name, raising=False)
    assert "is unreachable" in mach.machine_status(machine)
    local = mach.HistoryPage([_local_row("b" * 32, "local task", 2.0, False)])
    assert _titles(mach.merged_history(local, [machine], "", "", 0, 50)) == ["local task"]


def test_registry_change_keeps_the_links_of_unchanged_machines(
    remote: RemoteDaemon, remote_leaf: RemoteDaemon, tmp_path: Path,
) -> None:
    """Adding, re-adding or removing a machine leaves the other machines' sockets alone.

    Only a machine whose registry entry changed or vanished loses its
    cached link.  The third machine is a stand-in: a daemon has one
    entry, so a second name for one of the two would replace its first.
    """
    box = mach.add_and_introduce("box", remote.url, "secret-1").machine
    leaf = mach.add_and_introduce("leaf", remote_leaf.url, LEAF_PASSWORD).machine
    third, stand_in, _ca = link_stand_in.stand_in(tmp_path, _bare_reply)
    link = mach.link_for(box)
    assert _titles(mach.fetch_history(box, "alpha", "", 50)) == ["remote alpha"]
    ws = link._ws
    assert ws is not None
    leaf_link = mach.link_for(leaf)
    assert _titles(mach.fetch_history(leaf, "", "", 50)) == ["leaf task"]

    # A third machine, the same machine again, a removed one: the links
    # to "box" and "leaf" and their open sockets are untouched.
    try:
        extra = mach.add_and_introduce("extra", stand_in.url, link_stand_in.PASSWORD).machine
        extra_link = mach.link_for(extra)
        assert extra_link.request({"type": "ping"}, "pong")["type"] == "pong"
        assert mach.add_and_introduce("leaf", remote_leaf.url, LEAF_PASSWORD).machine == leaf
        assert mach.remove_and_tell("extra") is not None
    finally:
        third.shutdown()
    assert mach.link_for(box) is link and link._ws is ws
    assert mach.link_for(leaf) is leaf_link and leaf_link._ws is not None
    assert _titles(mach.fetch_history(box, "beta", "", 50)) == ["remote beta"]
    assert link._ws is ws
    # The removed machine's link is retired: it does not reconnect.
    assert extra_link._retired and extra_link._ws is None
    with pytest.raises(mach.MachineError):
        extra_link.request({"type": "ping"}, "pong")
    assert mach.link_for(extra) is not extra_link

    # A changed entry (another key: the name is another daemon's now)
    # replaces the link; the stale one is retired, every other link is
    # still untouched.
    with pytest.raises(mach.MachineError):
        mach.add_and_introduce("box", remote.url, "wrong")
    assert mach.link_for(box) is link and link._ws is ws
    mach.save_machines([mach.Machine("box", remote.url, key=UNUSED_KEY), leaf])
    assert link._retired and link._ws is None
    assert mach.link_for(leaf) is leaf_link and leaf_link._ws is not None
    mach.close_links()
    assert leaf_link._retired and mach._links == {}


def _local_row(task_id: str, title: str, timestamp: float, running: bool) -> dict[str, Any]:
    return {
        "id": "chat-" + title, "task_id": task_id, "title": title, "timestamp": timestamp,
        "is_running": running,
    }


def test_merged_history_dedups_orders_and_paginates(
    remote: RemoteDaemon, remote_leaf: RemoteDaemon,
) -> None:
    """Of two copies of a task the running / newest one is kept; the union pages."""
    box = mach.add_and_introduce("box", remote.url, "secret-1").machine
    leaf = mach.add_and_introduce("leaf", remote_leaf.url, LEAF_PASSWORD).machine
    remote_shared = mach.fetch_history(box, "shared", "", 1).rows[0]

    # An older local copy loses to the remote one (shown as the remote's).
    local = mach.HistoryPage([
        _local_row(ID_SHARED, "shared (local, old)", 1.0, False),
        _local_row("b" * 32, "local running", 2.0, True),
    ], 1.0, 2.0)
    merged = mach.merged_history(local, [box, leaf], "", "", 0, 50)
    titles = _titles(merged)
    assert titles[0] == "local running"
    assert titles.count("shared task") == 1 and "shared (local, old)" not in titles
    assert set(titles[1:]) == {"shared task", "remote beta", "remote alpha", "leaf task"}
    by_title = {r["title"]: r for r in merged.rows}
    assert "machine" not in by_title["local running"]
    assert by_title["shared task"]["machine"] == "box"
    assert by_title["leaf task"]["machine"] == "leaf"
    # The date range spans every machine's history.
    assert merged.date_min == 1.0
    assert merged.date_max is not None and merged.date_max >= remote_shared["timestamp"]

    # A local copy with the same timestamp wins the tie; a running one wins outright.
    tied = mach.HistoryPage([
        _local_row(ID_SHARED, "shared (local, tied)", remote_shared["timestamp"], False),
    ])
    assert "shared (local, tied)" in _titles(mach.merged_history(tied, [box], "", "", 0, 50))
    running = mach.HistoryPage([_local_row(ID_SHARED, "shared (local, running)", 1.0, True)])
    assert _titles(mach.merged_history(running, [box], "", "", 0, 50))[0] == (
        "shared (local, running)"
    )

    # Pagination cuts the union, not each source.
    page = mach.merged_history(local, [box, leaf], "", "", 2, 2)
    assert _titles(page) == titles[2:4]
    assert mach.merged_history(local, [box, leaf], "", "", 10, 50).rows == []
    # A query applies on every machine.
    empty = mach.HistoryPage()
    assert _titles(mach.merged_history(empty, [box, leaf], "leaf", "", 0, 50)) == ["leaf task"]
    # An unreachable machine contributes nothing and breaks nothing.
    dead = mach.Machine("dead", f"https://127.0.0.1:{find_free_port()}", key=UNUSED_KEY)
    dead.cert_file().write_text(box.cert_file().read_text(), encoding="utf-8")
    assert _titles(mach.merged_history(empty, [dead, leaf], "", "", 0, 50)) == ["leaf task"]
    os.unlink(dead.cert_file())
    assert mach.merged_history(empty, [], "", "", 0, 50) == mach.HistoryPage()


def test_a_synced_copy_knows_its_chat_runs_on_its_machine(tmp_path: Path) -> None:
    """The copy of a task kept in the merge says what any copy knows of its chat.

    A history sync leaves a copy of a machine's finished task here; this
    daemon says of it that its chat is not running (not here), the copy
    wins the tie against the machine's own row, and the page, told the
    chat is idle, would open the chat at that task while it runs there.
    """
    done_id = "d" * 32
    busy = start_remote_daemon(tmp_path / "busy-home", password="busy-pw", seed=[
        {"chat_id": "chat-busy", "task": "done there", "task_id": done_id, "result": "ok"},
        {"chat_id": "chat-busy", "task": "running there", "running": True},
    ])
    try:
        box = mach.add_and_introduce("box", busy.url, "busy-pw").machine
        theirs = {r["task_id"]: r for r in mach.fetch_history(box, "", "", 50).rows}[done_id]
        assert theirs["chat_running"] is True, "the machine must say its chat is running"
        synced = mach.HistoryPage([{
            **_local_row(done_id, "done there (synced copy)", theirs["timestamp"], False),
            "endTs": theirs["endTs"], "chat_running": False,
        }])
        kept = {r["task_id"]: r for r in mach.merged_history(synced, [box], "", "", 0, 50).rows}
        assert kept[done_id]["title"] == "done there (synced copy)"
        assert kept[done_id]["chat_running"] is True
    finally:
        busy.stop()


def test_merged_history_keeps_a_machines_last_page_while_it_does_not_answer(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """A machine that stops answering keeps its chats in the CHATS panel.

    Its last unfiltered page is served again (trimmed to the limit)
    until it answers afresh; a filtered view it has not answered
    contributes nothing then.
    """
    seed = [
        {"chat_id": "c", "task": f"flaky {i}", "timestamp": 1_700_000_000.0 + i}
        for i in range(3)
    ]
    empty = mach.HistoryPage()
    flaky = start_remote_daemon(tmp_path / "flaky-home", password="flaky-pw", seed=seed)
    try:
        machine = mach.add_and_introduce("flaky", flaky.url, "flaky-pw").machine
        # The unfiltered view was never fetched: nothing to fall back on yet.
        assert _titles(mach.merged_history(empty, [machine], "flaky 2", "", 0, 50)) == ["flaky 2"]
    finally:
        flaky.stop()
    assert mach.merged_history(empty, [machine], "", "", 0, 50).rows == []
    # The machine is back (at a new address): its unfiltered page is remembered.
    flaky = start_remote_daemon(tmp_path / "flaky-home-2", password="flaky-pw", seed=seed)
    try:
        machine = mach.add_and_introduce("flaky", flaky.url, "flaky-pw").machine
        whole = mach.merged_history(empty, [machine], "", "", 0, 50)
        assert _titles(whole) == ["flaky 2", "flaky 1", "flaky 0"]
        # The registration this one replaced left no page behind for the daemon's life.
        assert {key[1] for key in mach._last_pages} == {flaky.url}
    finally:
        flaky.stop()
    # The daemon is gone: the remembered page stands in, with its date
    # range, trimmed to what the caller asked for, and the failure is
    # still logged; a filtered view it never answered has nothing to show.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="kiss.agents.sorcar.machines"):
        again = mach.merged_history(empty, [machine], "", "", 0, 50)
        assert _titles(again) == ["flaky 2", "flaky 1", "flaky 0"]
        assert (again.date_min, again.date_max) == (whole.date_min, whole.date_max)
        two = mach.merged_history(empty, [machine], "", "", 0, 2)
        assert _titles(two) == ["flaky 2", "flaky 1"]
        assert mach.merged_history(empty, [machine], "flaky", "", 0, 50).rows == []
    assert sum("CHATS: flaky" in rec.getMessage() for rec in caplog.records) == 3
    # Local rows still merge in around the remembered ones.
    local = mach.HistoryPage([_local_row("b" * 32, "local newest", 1_800_000_000.0, False)])
    assert _titles(mach.merged_history(local, [machine], "", "", 0, 50))[:2] == [
        "local newest", "flaky 2",
    ]
    # The name registered again for another daemon (another address)
    # is not shown the remembered page: those are not its chats.
    other = mach.Machine("flaky", f"https://127.0.0.1:{find_free_port()}", key=UNUSED_KEY)
    other.cert_file().write_text(machine.cert_file().read_text(), encoding="utf-8")
    assert mach.merged_history(empty, [other], "", "", 0, 50).rows == []


class _HeldRelay:
    """A TCP relay to *upstream* that holds each new connection until ``release`` is set.

    A machine behind a slow link: the connection goes through, late.
    """

    def __init__(self, upstream: tuple[str, int]) -> None:
        self.upstream = upstream
        self.release = threading.Event()
        self.accepted = 0
        self._ends: list[socket.socket] = []  # every relayed connection's two sockets
        self._ends_lock = threading.Lock()
        self._server = socket.create_server(("127.0.0.1", 0))
        self._server.settimeout(0.2)
        self.port = self._server.getsockname()[1]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._accept, daemon=True)
        self._thread.start()

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                client, _peer = self._server.accept()
            except TimeoutError:
                continue
            self.accepted += 1
            threading.Thread(target=self._relay, args=(client,), daemon=True).start()

    def _relay(self, client: socket.socket) -> None:
        self.release.wait(30)
        with self._ends_lock:  # so stop() ends every connection relayed before it
            if self._stop.is_set():
                client.close()
                return
            upstream = socket.create_connection(self.upstream, timeout=5)
            self._ends += (client, upstream)
        for src, dst in ((client, upstream), (upstream, client)):
            threading.Thread(target=self._pump, args=(src, dst), daemon=True).start()

    @staticmethod
    def _pump(src: socket.socket, dst: socket.socket) -> None:
        """Copy *src* to *dst* until one of them ends, then end both.

        Shut down, not only closed: closing a socket does not wake the
        other pump, which is reading it, so an end that was gone (the
        daemon, stopped) never reached the other end, which waited out
        its own timeout for an answer.
        """
        try:
            while data := src.recv(65536):
                dst.sendall(data)
        except OSError:
            pass
        finally:
            _HeldRelay._hang_up(src)
            _HeldRelay._hang_up(dst)

    @staticmethod
    def _hang_up(sock: socket.socket) -> None:
        """Shut *sock* down (which wakes a pump reading it) and close it."""
        for end in (partial(sock.shutdown, socket.SHUT_RDWR), sock.close):
            try:
                end()
            except OSError:
                pass

    def stop(self) -> None:
        """Stop accepting and end every connection relayed so far (their pumps then end)."""
        self._stop.set()
        self.release.set()
        with self._ends_lock:
            for sock in self._ends:
                self._hang_up(sock)
        self._thread.join(2)
        self._server.close()


def test_merged_history_does_not_wait_long_for_a_slow_machine(tmp_path: Path) -> None:
    """The reply goes out after ``HISTORY_FANOUT_WAIT`` without a machine still being fetched.

    The rows this daemon has are shown at once; the machine's page is
    fetched on (one fetch, shared by the replies meanwhile) and, once
    it lands, the ``late`` callback asks the panels to refresh, so the
    next reply has its rows.  A machine that never answers (a port
    that takes the connection and says nothing) costs the reply the
    same bounded wait, and no refresh is asked for when its fetch
    fails with nothing new to show.
    """
    seed = [
        {"chat_id": "c", "task": f"slow {i}", "timestamp": 1_700_000_000.0 + i}
        for i in range(2)
    ]
    local = mach.HistoryPage([_local_row("b" * 32, "local newest", 1_800_000_000.0, False)])
    nudges: list[float] = []
    cleanup = ExitStack()  # each acquisition is undone even if a later one fails
    try:
        daemon = start_remote_daemon(tmp_path / "slow-home", password="slow-pw", seed=seed)
        cleanup.callback(daemon.stop)
        # Held until the first reply has gone out without the machine's rows;
        # the second reply's wait is then the time the machine has to answer,
        # on a daemon that has just started and is still loading.
        relay = _HeldRelay(("127.0.0.1", daemon.port))
        cleanup.callback(relay.stop)
        hole = socket.create_server(("127.0.0.1", 0))  # accepts in the kernel, never answers
        cleanup.callback(hole.close)
        # Pins the daemon's certificate and takes its key.
        enrolled = mach.add_and_introduce("slow", daemon.url, "slow-pw").machine
        # Registered again at the relay's address (the pin is by name).
        slow = replace(enrolled, url=f"https://127.0.0.1:{relay.port}")
        assert slow.cert_file() == enrolled.cert_file()
        silent = mach.Machine(
            "silent", f"https://127.0.0.1:{hole.getsockname()[1]}", key=UNUSED_KEY,
        )
        silent.cert_file().write_text(enrolled.cert_file().read_text(), encoding="utf-8")
        mach.save_machines([slow, silent])
        started = time.monotonic()
        first = mach.merged_history(
            local, [slow], "", "", 0, 50, late=lambda: nudges.append(time.monotonic()),
        )
        waited = time.monotonic() - started
        assert mach.HISTORY_FANOUT_WAIT - WAIT_SLACK <= waited, waited
        assert _titles(first) == ["local newest"], "the local rows go out without the machine's"
        assert nudges == []
        relay.release.set()
        # A reply asked for meanwhile waits for the same fetch (one
        # connection), which lands within its own wait.
        second = mach.merged_history(local, [slow], "", "", 0, 50)
        assert _titles(second) == ["local newest", "slow 1", "slow 0"]
        assert relay.accepted == 1
        # The first reply's page landed late: one nudge, once.
        wait_for(partial(_nudged, nudges, 1), 5.0)
        assert len(nudges) == 1
        # With the link up, a reply has the rows well within the wait.
        started = time.monotonic()
        third = mach.merged_history(local, [slow], "", "", 0, 50, late=lambda: nudges.append(0.0))
        assert time.monotonic() - started < mach.HISTORY_FANOUT_WAIT
        assert _titles(third) == ["local newest", "slow 1", "slow 0"]
        assert len(nudges) == 1
        # A machine that never answers: the same bounded wait, no nudge.
        started = time.monotonic()
        page = mach.merged_history(local, [silent], "", "", 0, 50, late=lambda: nudges.append(0.0))
        waited = time.monotonic() - started
        assert mach.HISTORY_FANOUT_WAIT - WAIT_SLACK <= waited < mach.REQUEST_TIMEOUT, waited
        assert _titles(page) == ["local newest"]
        assert _all_set(_fetches_under_way(), mach.REQUEST_TIMEOUT + 5), (
            "the silent machine's fetch never gave up"
        )
        assert len(nudges) == 1, "a fetch that brings nothing new asks for no refresh"
    finally:
        cleanup.close()


class _StandIn:
    """A stand-in daemon (:mod:`kiss.tests.link_stand_in`) that a test registers and stops.

    Stopped, it takes no connection and ends the ones it has at their
    next command, as a daemon that is gone does: the helper's server
    only stops listening, and leaves the connections it serves open.
    """

    def __init__(self, tmp: Path, answer: link_stand_in.Answer) -> None:
        """Serve a stand-in that answers as *answer* says; its certificate is kept in *tmp*."""
        tmp.mkdir(parents=True, exist_ok=True)
        self._answer = answer
        self._closed = False
        self._server, self._entry, self._ca_file = link_stand_in.stand_in(tmp, self._script)

    def _script(self, cmd: dict[str, Any]) -> list[dict[str, Any]]:
        if self._closed:
            raise ConnectionAbortedError("the stand-in daemon is closed")
        return self._answer(cmd)

    def register(self, name: str) -> mach.Machine:
        """Make the stand-in the registry's one machine, as *name*, its CA pinned; return it."""
        machine = replace(self._entry, name=name)
        machine.cert_file().parent.mkdir(parents=True, exist_ok=True)
        machine.cert_file().write_text(
            self._ca_file.read_text(encoding="utf-8"), encoding="utf-8",
        )
        mach.save_machines([machine])
        return machine

    def close(self) -> None:
        """Stop the stand-in (a second call does nothing more)."""
        if self._closed:
            return
        self._closed = True
        self._server.shutdown()


def _one_row_history(
    title: str, hold: Callable[[], object] | None, cmd: dict[str, Any],
) -> list[dict[str, Any]]:
    """A stand-in's script: every ``getHistory`` is answered one row *title*, after *hold*."""
    if cmd["type"] != "getHistory":
        return _bare_reply(cmd)
    if hold is not None:
        hold()
    return [{
        "type": "history", "generation": cmd["generation"],
        "sessions": [{"task_id": "c" * 32, "title": title, "timestamp": 1.7e9}],
        "dateRange": {"min": 1.7e9, "max": 1.7e9},
    }]


def _history_daemon(tmp: Path, title: str, hold: Callable[[], object] | None = None) -> _StandIn:
    """A stand-in daemon answering every ``getHistory`` with one row *title*, after *hold*."""
    return _StandIn(tmp, partial(_one_row_history, title, hold))


def _wait_for_fetches_to_end() -> None:
    """Wait until no history fetch is under way (the fan-out pool is idle)."""
    deadline = time.monotonic() + mach.REQUEST_TIMEOUT + 5
    while mach._fetches and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not mach._fetches, "a history fetch never ended"


def _nudged(nudges: list[float], count: int) -> bool:
    """Whether the ``late`` callbacks have noted *count* refreshes in *nudges*."""
    return len(nudges) >= count


def _signal(ran: threading.Event, _future: object) -> None:
    """A done callback: set *ran*."""
    ran.set()


def _fetches_under_way() -> list[threading.Event]:
    """An event for each history fetch under way, set once it ended and ran its callbacks.

    A reply's ``late`` callback is a done callback of its fetch, run
    after the fetch is forgotten; one added now runs after it.
    """
    with mach._fetches_lock:
        pending = list(mach._fetches.values())
    ran = [threading.Event() for _ in pending]
    for future, event in zip(pending, ran, strict=True):
        future.add_done_callback(partial(_signal, event))
    return ran


def _all_set(events: list[threading.Event], timeout: float) -> bool:
    """Whether every one of *events* is set within *timeout* seconds in all."""
    deadline = time.monotonic() + timeout
    return all(event.wait(max(0.0, deadline - time.monotonic())) for event in events)


def test_a_slow_filtered_page_reaches_the_refresh_its_late_callback_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A filtered view (a query) whose fetch takes longer than
    ``HISTORY_FANOUT_WAIT`` every time must show its rows on the refresh
    the ``late`` callback asks for, and that refresh must not ask for
    another: the filtered page was not remembered, so every refresh
    served the empty fallback and fetched afresh, without end (audit A09)."""
    monkeypatch.setattr(mach, "HISTORY_FANOUT_WAIT", 0.2)
    answer = threading.Event()  # every page is held until the reply has gone out without it
    daemon = _history_daemon(tmp_path, "remote hit", partial(answer.wait, 30))
    empty = mach.HistoryPage()
    nudges: list[float] = []
    try:
        slow = daemon.register("slow")
        first = mach.merged_history(
            empty, [slow], "hit", "", 0, 50, late=lambda: nudges.append(time.monotonic()),
        )
        assert first.rows == [], "the slow page is not waited for"
        landing = _fetches_under_way()
        assert len(landing) == 1
        answer.set()
        assert _all_set(landing, 10)
        assert len(nudges) == 1, "the page landed late: one refresh asked for"
        # The refresh the late callback asked for: the page it brought.
        answer.clear()
        second = mach.merged_history(
            empty, [slow], "hit", "", 0, 50, late=lambda: nudges.append(time.monotonic()),
        )
        assert _titles(second) == ["remote hit"], "the late page never reached a reply"
        landing = _fetches_under_way()
        answer.set()
        assert _all_set(landing, mach.REQUEST_TIMEOUT + 5)
        assert len(nudges) == 1, "the refresh fetched the same page again and asked for another"
        # Another query is fetched afresh, not served the remembered one.
        answer.clear()
        other = mach.merged_history(empty, [slow], "miss", "", 0, 50)
        assert other.rows == []
        answer.set()
        _wait_for_fetches_to_end()
    finally:
        answer.set()
        mach.close_links()
        daemon.close()


def _listed_history(
    titles: list[str], asked: threading.Event, free: threading.Event, cmd: dict[str, Any],
) -> list[dict[str, Any]]:
    """A stand-in's script: ``getHistory`` is answered a row for each of *titles* as they then are.

    Any other command sets *asked* and is answered once *free* is set:
    until then the machine's link is busy with it.
    """
    reply: dict[str, Any] = {"type": "pong", "generation": cmd["generation"]}
    if cmd["type"] == "getHistory":
        reply["type"] = "history"
        reply["sessions"] = [
            {"task_id": title.ljust(32, "0"), "title": title, "timestamp": 1.7e9}
            for title in titles
        ]
    else:
        asked.set()
        free.wait(60)
    return [reply]


def _listing_daemon(
    tmp: Path, titles: list[str], asked: threading.Event, free: threading.Event,
) -> _StandIn:
    """A stand-in daemon answering as :func:`_listed_history` says."""
    return _StandIn(tmp, partial(_listed_history, titles, asked, free))


def _keep_busy(link: mach.MachineLink) -> None:
    """Thread body: a request that has the link's turn until the stand-in answers it."""
    link.request({"type": "ping"}, "pong", timeout=60)


def test_a_fetch_that_fails_late_asks_for_no_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fetch that gives up after its reply went out asks for no refresh.

    The view of the user's own tasks was answered two rows, then the
    view of everything, later, only one of them.  While the machine's
    link is busy a reply goes out with the view's last page and its
    fetch gives up afterwards.  It brought no answer, so there is
    nothing to refresh for: what a failure is given, the newest
    answers, differs from the page served, and asking for a refresh on
    that account was repeated with every failure, without end.  A slow
    fetch that does bring another page asks once.
    """
    titles = ["kept", "gone"]
    asked, free = threading.Event(), threading.Event()
    daemon = _listing_daemon(tmp_path, titles, asked, free)
    empty = mach.HistoryPage()
    nudges: list[float] = []
    try:
        box = daemon.register("box")
        ann = "ann@example.com"
        mine = mach.merged_history(empty, [box], "", "", 0, 50, scope="mine", user=ann)
        assert _titles(mine) == ["kept", "gone"]
        del titles[1]
        whole = mach.merged_history(empty, [box], "", "", 0, 50, user=ann)
        assert _titles(whole) == ["kept"]
        monkeypatch.setattr(mach, "HISTORY_FANOUT_WAIT", 0.2)
        for brings_a_page in (False, True):
            asked.clear()
            free.clear()
            busy = threading.Thread(target=_keep_busy, args=(mach.link_for(box),))
            busy.start()
            assert asked.wait(5)
            served = mach.merged_history(
                empty, [box], "", "", 0, 50, late=lambda: nudges.append(time.monotonic()),
                scope="mine", user=ann,
            )
            assert _titles(served) == ["kept", "gone"], "the view's last page stands in"
            landing = _fetches_under_way()
            assert len(landing) == 1
            if brings_a_page:
                free.set()  # the link is free while the fetch still waits for its turn
            assert _all_set(landing, mach.REQUEST_TIMEOUT + 5), "a history fetch never ended"
            free.set()
            busy.join(5)
            assert len(nudges) == int(brings_a_page), brings_a_page
    finally:
        free.set()
        mach.close_links()
        daemon.close()


def test_a_stale_registrations_late_page_does_not_hide_the_replacements(
    tmp_path: Path,
) -> None:
    """A name registered again for another daemon keeps the page the new
    registration answered with when the previous registration's fetch,
    answered before the change, stores its page afterwards: the pages
    are remembered by registration, not by name (audit A09).  Nor is
    that page stored at all: its registration left the registry, whose
    sweep of the remembered pages had already run, so the page and its
    key (the previous daemon's key in it) would stay for the daemon's life."""
    released = threading.Event()
    old_daemon = _history_daemon(tmp_path / "old", "old chat", partial(released.wait, 30))
    try:
        new_daemon = _history_daemon(tmp_path / "new", "new chat")
    except BaseException:
        old_daemon.close()
        raise
    fetched = threading.Event()
    stored = threading.Event()
    hold_expired: list[bool] = []
    fetch_code = mach.fetch_history.__code__

    def hold_before_the_store(frame: Any, event: str, arg: Any) -> None:
        # A return with a page (arg is None when the fetch raised).
        returned_a_page = event == "return" and arg is not None
        if returned_a_page and frame.f_code is fetch_code and not fetched.is_set():
            fetched.set()
            if not stored.wait(30):
                hold_expired.append(True)

    empty = mach.HistoryPage()
    stale: threading.Thread | None = None
    previous_profile = threading.getprofile()
    try:
        old = old_daemon.register("box")
        stale = threading.Thread(target=mach._fetch_quietly, args=(old, "", "", 50))
        threading.setprofile(hold_before_the_store)
        try:
            stale.start()
        finally:
            threading.setprofile(previous_profile)
        released.set()
        assert fetched.wait(30), "the old registration's fetch never got its page"
        new = new_daemon.register("box")
        assert _titles(mach.merged_history(empty, [new], "", "", 0, 50)) == ["new chat"]
        stored.set()
        stale.join(30)
        assert not stale.is_alive()
        assert hold_expired == [], "the old store ran before the new registration was fetched"
        assert {key[:2] for key in mach._last_pages} == {("box", new.url)}, (
            "a registration that left the registry stored its page after the sweep"
        )
        new_daemon.close()  # the new daemon stops answering: its page stands in
        assert _titles(mach.merged_history(empty, [new], "", "", 0, 50)) == ["new chat"], (
            "the stale registration's page replaced the new registration's"
        )
    finally:
        released.set()
        stored.set()
        if stale is not None and stale.ident is not None:
            stale.join(30)
        mach.close_links()
        old_daemon.close()
        new_daemon.close()


def test_a_name_registered_again_does_not_join_the_previous_daemons_fetch(tmp_path: Path) -> None:
    """A fetch is shared by registration, not by name alone.

    While ``box`` at one address is still being fetched, ``box``
    registered again at another address (another daemon's chats) gets
    a fetch of its own, as :func:`_last_page` already keeps the pages
    apart; the same registration asked again shares the fetch under
    way.  Both addresses here take the connection and never answer, so
    the fetches stay under way until the holes close.  Both
    registrations are in the registry at once: only a registered
    machine gets a live link (:func:`link_for`), and the retired link of
    an unregistered one fails the fetch in the pool thread at once, so
    that whether the second call joined it would depend on which thread
    ran first.

    Not covered end to end: ``_shared_fetch`` registering its
    forget-callback outside ``_fetches_lock``.  A fetch that is done by
    then runs the callback in the caller's thread, where the
    non-reentrant lock would have deadlocked every later history reply;
    a real pool thread never finishes before the next statement of the
    caller (300 tries, also with a microsecond switch interval), so that
    path is reachable only with a stand-in fetch.
    """
    certfile, _key, _ca = make_test_tls(tmp_path)
    holes = [socket.create_server(("127.0.0.1", 0)) for _ in range(2)]
    try:
        old = mach.Machine("box", f"https://127.0.0.1:{holes[0].getsockname()[1]}", key=UNUSED_KEY)
        new = mach.Machine("box", f"https://127.0.0.1:{holes[1].getsockname()[1]}", key=UNUSED_KEY)
        old.cert_file().parent.mkdir(parents=True, exist_ok=True)
        old.cert_file().write_text(certfile.read_text(encoding="utf-8"), encoding="utf-8")
        mach.save_machines([old, new])
        first = mach._shared_fetch(old, "", "", 50)
        assert mach._shared_fetch(old, "", "", 50) is first, "the same registration shares"
        assert not first.done(), "the hole holds the fetch"
        assert mach._shared_fetch(new, "", "", 50) is not first, "another daemon, another fetch"
        # Registered again with another key (the daemon at the address was
        # set up anew): the fetch under way would answer with the refusal
        # of the key it was started with.
        renewed = replace(old, key=machine_channel.encoded(b"the key of a daemon set up anew"))
        assert mach._shared_fetch(renewed, "", "", 50) is not first, (
            "another key joined the previous registration's fetch"
        )
    finally:
        for hole in holes:
            hole.close()
        _wait_for_fetches_to_end()


# The pruning probe of the test below, run as a child process on a home of
# its own: two stand-in daemons, their pins, the trace function that forces
# the schedule, and what the probe saw printed as JSON.  A statement that
# raises ends the process with its traceback and a non-zero status.
_PRUNE_WHILE_ANOTHER_FETCH_STORES = """
import dis
import json
import sys
import threading
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

from kiss.agents.sorcar import machines as mach
from kiss.tests import link_stand_in

BARE_REPLIES = {
    "ping": "pong", "machineIntroduce": "machineIntroduced", "machineForget": "machineForgotten",
}
tmp = Path(sys.argv[1])
closed = threading.Event()
paused, stored = threading.Event(), threading.Event()
code = mach._fetch_quietly.__code__
# The first FOR_ITER of the function: the comprehension's walk over the cache.
comprehension = next(i.offset for i in dis.get_instructions(code) if i.opname == "FOR_ITER")
page = {"steps": 0, "stored_b": []}


def answer(title, cmd):
    # Every getHistory gets one row; a closed stand-in ends a link at its next command.
    if closed.is_set():
        raise ConnectionAbortedError("the stand-in daemon is closed")
    if cmd["type"] != "getHistory":
        reply = BARE_REPLIES.get(cmd["type"])
        return [{"type": reply, "generation": cmd.get("generation")}] if reply else []
    return [{
        "type": "history", "generation": cmd["generation"],
        "sessions": [{"task_id": "c" * 32, "title": title, "timestamp": 1.7e9}],
        "dateRange": {"min": 1.7e9, "max": 1.7e9},
    }]


def daemon(name):
    # A stand-in daemon with one chat and its registry entry, its CA pinned.
    (tmp / name).mkdir()
    server, entry, ca_file = link_stand_in.stand_in(tmp / name, partial(answer, name + " chat"))
    machine = replace(entry, name=name)
    machine.cert_file().parent.mkdir(parents=True, exist_ok=True)
    machine.cert_file().write_text(ca_file.read_text(encoding="utf-8"), encoding="utf-8")
    return server, machine


def titles(history):
    return [str(row["title"]) for row in history.rows]


def trace(frame, event, arg):
    if frame.f_code is not code:
        return None
    frame.f_trace_opcodes = True
    if event == "opcode" and frame.f_lasti == comprehension:
        page["steps"] += 1
        if page["steps"] == 2:
            paused.set()
            stored.wait(2.0)
    return trace


def store_b():
    assert paused.wait(30), "the pruning fetch never walked the cache"
    try:
        page["stored_b"] = titles(mach._fetch_quietly(b, "", "", 50))
    finally:
        stored.set()


a_server, a = daemon("a")
b_server, b = daemon("b")
mach.save_machines([a, b])
# Two remembered pages give the comprehension a second step; both links are open.
page["warm"] = [
    titles(mach._fetch_quietly(a, "old", "", 50)), titles(mach._fetch_quietly(b, "warm", "", 50)),
]
storing = threading.Thread(target=store_b, daemon=True)
storing.start()
sys.settrace(trace)
try:
    pruning = mach._fetch_quietly(a, "new", "", 50)
finally:
    sys.settrace(None)
    paused.set()
storing.join(30)
if storing.is_alive():  # a daemon thread: the deadlocked store ends with this process
    sys.exit("the store never ended")
page["pruning"] = titles(pruning)
page["cache"] = sorted(key[:1] + key[4:6] for key in mach._last_pages)
# Both daemons gone: the pages stored under the race stand in for them.
closed.set()
a_server.shutdown()
b_server.shutdown()
local = mach.HistoryPage([{
    "id": "chat-local", "task_id": "d" * 32, "title": "local", "timestamp": 3.0,
    "is_running": False,
}])
page["merged"] = sorted(titles(mach.merged_history(local, [a, b], "", "", 0, 50)))
page["merged_new"] = sorted(titles(mach.merged_history(local, [a, b], "new", "", 0, 50)))
deadline = time.monotonic() + mach.REQUEST_TIMEOUT + 5
while mach._fetches and time.monotonic() < deadline:
    time.sleep(0.05)
page["fetches_under_way"] = len(mach._fetches)
mach.close_links()
print(json.dumps(page))
"""


def test_a_page_stored_while_another_fetch_prunes_breaks_neither(tmp_path: Path) -> None:
    """Two fan-out workers storing their pages at once break neither fetch.

    A filtered fetch prunes its registration's stale filtered views
    with a comprehension over ``_last_pages`` while another worker
    stores another machine's page: without one lock around the cache
    the store raised ``RuntimeError: dictionary changed size during
    iteration`` out of the pruning fetch, which ``merged_history``
    re-raised, losing the CHATS reply (audit S5/F1).  The schedule is
    forced with a trace function: the pruning fetch, run in the main
    thread, pauses at the second step of its comprehension while a
    second thread fetches and stores the other machine's page (locked,
    that store waits for the pruning to end, so the pause times out).

    The probe runs in a child process whose ``KISS_HOME`` is under
    *tmp_path*, with its own stand-in daemons, pins and trace function.
    A store that deadlocked is a thread, which cannot be killed: in
    this process it would live on into the next tests with the cache
    lock held.  In the child it ends with the child, at the store's
    30 s join or, if the child hangs too, at the bound of the run.
    """
    home = tmp_path / ".kiss"
    home.mkdir()
    probe = subprocess.run(
        [sys.executable, "-c", _PRUNE_WHILE_ANOTHER_FETCH_STORES, str(tmp_path)],
        env=source_pinned_env(KISS_HOME=str(home)),
        capture_output=True, text=True, timeout=120,
    )
    assert probe.returncode == 0, probe.stderr  # "the store never ended" among them
    page = json.loads(probe.stdout)
    assert page["warm"] == [["a chat"], ["b chat"]]
    assert page["steps"] >= 2, "the pruning fetch never reached its comprehension"
    assert page["pruning"] == ["a chat"]
    assert page["stored_b"] == ["b chat"], probe.stderr
    assert {tuple(key) for key in page["cache"]} == {
        ("a", "new", ""), ("b", "warm", ""), ("b", "", ""),
    }, "the stale filtered view went, every other page stayed"
    assert page["merged"] == ["b chat", "local"]
    assert page["merged_new"] == ["a chat", "local"]
    assert page["fetches_under_way"] == 0, "a history fetch never ended"
    # The child's registry and pins were its own: this process's home got none.
    assert json.loads((home / mach.MACHINES_FILE).read_text())  # both machines, in its home
    assert mach.load_machines() == []


def test_merged_pages_are_consistent_with_tied_timestamps(
    tmp_path: Path,
) -> None:
    """Rows that tie keep their source's order, so pages never overlap or skip."""
    tied = start_remote_daemon(
        tmp_path / "tied-home", password="tied-pw",
        seed=[
            {"chat_id": "c", "task": f"remote {i}", "timestamp": 1_700_000_000.0}
            for i in range(3)
        ] + [{"chat_id": "s", "task": "shared", "task_id": ID_SHARED,
              "timestamp": 1_700_000_000.0}],
    )
    try:
        machine = mach.add_and_introduce("tied", tied.url, "tied-pw").machine
        local = mach.HistoryPage([
            _local_row("1" * 32, "local 1", 1_700_000_000.0, False),
            _local_row(ID_SHARED, "shared (local)", 1_700_000_000.0, False),
            _local_row("2" * 32, "local 2", 1_700_000_000.0, False),
        ])
        whole = _titles(mach.merged_history(local, [machine], "", "", 0, 50))
        assert whole[:3] == ["local 1", "shared (local)", "local 2"]
        assert sorted(whole[3:]) == ["remote 0", "remote 1", "remote 2"]
        assert "shared" not in whole
        paged: list[str] = []
        for offset in range(0, 8, 2):
            page = mach.merged_history(
                mach.HistoryPage(local.rows[: offset + 2]), [machine], "", "", offset, 2,
            )
            paged.extend(_titles(page))
        assert paged == whole
    finally:
        tied.stop()


def test_start_sshd_keeps_its_deadline_behind_another_start(tmp_path: Path) -> None:
    """A start waiting for another's key generation gives up at its own deadline."""
    with ssh_server._FILES_LOCK:  # held as a start making its keys holds it
        began = time.monotonic()
        with pytest.raises(subprocess.TimeoutExpired):
            start_sshd(tmp_path, tmp_path, timeout=0.3)
        assert time.monotonic() - began < 5
    assert not (tmp_path / "host_key").exists()


@pytest.fixture(scope="module")
def _sshd_server(
    remote: RemoteDaemon, tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[SshServer]:
    """An sshd whose logins see the password-protected daemon's home as KISS_HOME."""
    if not SSHD:
        pytest.skip("no sshd on this host")
    server = start_sshd(tmp_path_factory.mktemp("sshd"), remote.home)
    yield server
    server.stop()


@pytest.fixture
def sshd(_sshd_server: SshServer, monkeypatch: pytest.MonkeyPatch) -> SshServer:
    """The module's sshd, its client config the test's own (``lan_sshd`` has another)."""
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(_sshd_server.config))
    return _sshd_server


def _lan_ip() -> str:
    """Return an address of this host that is not loopback ('' when it has none)."""
    ips = sorted(_get_local_ips())
    return ips[0] if ips else ""


@pytest.fixture(scope="module")
def lan_remote(tmp_path_factory: pytest.TempPathFactory) -> Iterator[RemoteDaemon]:
    """A daemon with no remote password, bound on every address of the host."""
    if not _lan_ip():
        pytest.skip("this host has no LAN address")
    daemon = start_remote_daemon(
        tmp_path_factory.mktemp("lan-home"), host="0.0.0.0",
        seed=[{"chat_id": "lan", "task": "lan alpha"}, {"chat_id": "lan", "task": "lan beta"}],
    )
    yield daemon
    daemon.stop()


@pytest.fixture(scope="module")
def _lan_sshd_server(
    lan_remote: RemoteDaemon, tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[SshServer]:
    """An sshd on the LAN address whose logins see the LAN daemon's home as KISS_HOME."""
    if not SSHD:
        pytest.skip("no sshd on this host")
    server = start_sshd(tmp_path_factory.mktemp("lan-sshd"), lan_remote.home, host=_lan_ip())
    yield server
    server.stop()


@pytest.fixture
def lan_sshd(_lan_sshd_server: SshServer, monkeypatch: pytest.MonkeyPatch) -> SshServer:
    """The module's LAN sshd, its client config the test's own."""
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(_lan_sshd_server.config))
    return _lan_sshd_server


def _pong(stream: ClientConnection) -> bool:
    """Ping the daemon over the stream socket *stream*; true when it answers within 10 s."""
    stream.send(json.dumps({"type": "ping"}))
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        frame = json.loads(stream.recv(timeout=deadline - time.monotonic()))
        if isinstance(frame, dict) and frame.get("type") == "pong":
            return True
    return False


@needs_sshd
def test_a_machine_added_over_ssh_is_dialled_directly_and_admitted_by_its_key(
    lan_remote: RemoteDaemon, lan_sshd: SshServer, remote_leaf: RemoteDaemon, tmp_path: Path,
) -> None:
    """``add user@host`` enrols this machine through the daemon's inbox, over one ssh login.

    No port is forwarded: the link's sockets go to the daemon's own
    port at the host of the login, verified with the certificate the
    daemon's reply carried.  The daemon has no remote password, so
    nobody is added there by URL: the ssh login is what the daemon
    takes this machine's key on, and the key is what it admits the
    link by, until the machine is removed.
    """
    lan = _lan_ip()
    machine = mach.add_and_introduce("", lan_sshd.login).machine
    assert machine.key and machine == mach.Machine(
        lan, f"https://{lan}:{lan_remote.port}", ssh=lan_sshd.login, key=machine.key,
    )
    assert mach.load_machines() == [machine]
    pin = machine.cert_file().read_text(encoding="utf-8")
    assert pin == (lan_remote.home / "tls" / "ca.pem").read_text(encoding="utf-8")
    assert not list(machine.cert_file().parent.glob(f".{lan}.pem.*"))
    # The request and its reply are gone from the daemon's inbox.
    assert list((lan_remote.home / machine_inbox.INBOX_DIR).iterdir()) == []

    page = mach.fetch_history(machine, "", "", 50)
    assert _titles(page) == ["lan beta", "lan alpha"]
    assert {r["machine"] for r in page.rows} == {lan}
    assert {r["machine_url"] for r in page.rows} == {machine.url}
    assert mach.machine_status(machine) == "reachable"
    _row, row = sidebar_panels._machine_row(machine)
    assert row["port"] == lan_remote.port and row["ip"] == lan and row["status"] == "reachable"
    link = mach.link_for(machine)
    assert link._ws is not None
    assert link._ws.socket.getpeername()[:2] == (lan, lan_remote.port)
    with closing(link.open_connection()) as stream:
        assert _pong(stream)
        assert stream.socket.getpeername()[:2] == (lan, lan_remote.port)

    # The ssh login is the credential: no remote password is set on the
    # daemon, so the same daemon cannot be added by URL with one.
    with pytest.raises(mach.MachineError, match="no remote password is set there"):
        mach.add_and_introduce("plain", machine.url, "a guess")
    assert mach.load_machines() == [machine]

    # Enrolling again (the ssh:// spelling) refreshes the one entry.  Its name stays
    # the default one, the host of the login: given as a name, this host's own
    # address is refused as a name of this machine.
    box = mach.add_and_introduce("", "ssh://" + lan_sshd.login).machine
    assert box == machine
    assert mach.load_machines() == [box] and box.cert_file().exists()
    leaf = mach.add_and_introduce("leaf", remote_leaf.url, LEAF_PASSWORD).machine
    merged = mach.merged_history(mach.HistoryPage(), [box, leaf], "", "", 0, 50)
    assert set(_titles(merged)) == {"lan alpha", "lan beta", "leaf task"}

    assert mach.add_and_introduce("", lan_sshd.login).machine == box  # enrolled again
    assert mach.machine_status(box) == "reachable"
    # Removed, the machine is forgotten on both ends: the daemon no
    # longer admits this machine's key.
    kept_pin = tmp_path / "box.pem"
    kept_pin.write_text(pin, encoding="utf-8")
    assert mach.remove_and_tell(lan) is not None and not box.cert_file().exists()
    stale = mach.MachineLink(box, cert_file=kept_pin)
    with pytest.raises(mach.MachineError, match="refused the (link|connection)"):
        stale.request({"type": "ping"}, "pong")
    stale.close()
    mach.close_links()


def _answer_inbox(folder: Path, reply: dict[str, Any], stop: threading.Event) -> None:
    """Thread body: answer every request put into the inbox *folder* with *reply*, until *stop*.

    What a daemon does with its inbox, for a home no daemon runs in.
    """
    while not stop.wait(0.05):
        while (taken := machine_inbox.take_request(folder)) is not None:
            machine_inbox.put_reply(folder, taken[0], reply)


@contextmanager
def _inbox_answered(folder: Path, reply: dict[str, Any]) -> Iterator[None]:
    """Answer every request put into the inbox *folder* with *reply* while the block runs."""
    stop = threading.Event()
    answering = threading.Thread(target=_answer_inbox, args=(folder, reply, stop))
    answering.start()
    try:
        yield
    finally:
        stop.set()
        answering.join(10)


@needs_sshd
def test_ssh_enrolment_failures_are_reported_and_store_nothing(
    remote: RemoteDaemon, sshd: SshServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused login, a closed port, a missing, old or silent daemon, no ssh: a clear error.

    None of them leaves an entry, a pin, or a request in the machine's
    inbox.  One failure does register the machine, and says so: a
    daemon that answered the enrolment and is not dialled where it said.
    """
    user = sshd.login.split("@")[0]
    pins = mach.machine_home() / mach.MACHINE_CERTS_DIR
    with pytest.raises(mach.MachineError, match=r"ssh nobody-x@.* failed: .*Permission denied"):
        mach.add_and_introduce("", f"nobody-x@127.0.0.1:{sshd.port}")
    with pytest.raises(mach.MachineError, match=r"ssh .* failed: .*refused"):
        mach.add_and_introduce("", f"{user}@127.0.0.1:{find_free_port()}")
    assert mach.load_machines() == []
    assert not list(pins.glob("127.0.0.1.*")) and not list(pins.glob(".127.0.0.1.*"))

    # A machine with no running daemon, one whose endpoint file is junk,
    # one whose daemon has no inbox (an older one), one whose daemon does
    # not answer, one that answers something else, one that refuses.
    nothing = tmp_path / "nothing"
    nothing.mkdir()
    idle = start_sshd(sshd.config.parent, nothing)
    monkeypatch.setattr(machine_inbox, "WAIT_SECONDS", 2)
    try:
        with pytest.raises(mach.MachineError, match=r"no Sorcar daemon is running on .*: no .*"):
            mach.add_and_introduce("", idle.login)
        endpoint = nothing / "sorcar-local.json"
        # An endpoint file no daemon wrote (no pid alive) is passed over.
        endpoint.write_text("junk", encoding="utf-8")
        with pytest.raises(mach.MachineError, match=r"no Sorcar daemon is running on .*: no .*"):
            mach.add_and_introduce("", idle.login)
        endpoint.write_text(_endpoint_json("wss://127.0.0.1/ws"), encoding="utf-8")
        older = r"the Sorcar daemon on .* is older than machine links over a tunnel: update it"
        with pytest.raises(mach.MachineError, match=older + ": its kiss-web has no inbox"):
            mach.add_and_introduce("", idle.login)
        inbox = machine_inbox.inbox(nothing)
        started = time.monotonic()
        with pytest.raises(mach.MachineError, match=r"the Sorcar daemon on .* did not answer: "):
            mach.add_and_introduce("", idle.login)
        assert time.monotonic() - started >= 2.0  # the inbox's whole wait
        assert list(inbox.iterdir()) == [], "the request nobody answered was left behind"
        with _inbox_answered(inbox, {"card": "junk"}):
            with pytest.raises(mach.MachineError, match="did not answer the enrolment as a Sorcar"):
                mach.add_and_introduce("", idle.login)
        with _inbox_answered(inbox, {"error": "not today"}):
            with pytest.raises(mach.MachineError, match="refused the enrolment: not today"):
                mach.add_and_introduce("", idle.login)
        assert list(inbox.iterdir()) == [] and mach.load_machines() == []
        assert not list(pins.glob("*127.0.0.1*"))
        # A daemon that answers and is not dialled where it says: the
        # machine is registered all the same, by its key and its login
        # and without the address that did not answer (a tunnel turned on
        # there is all it takes), and the error tells that.
        ghost_url = f"https://127.0.0.1:{find_free_port()}"
        ghost = {
            "card": {"name": "far", "url": "", "key": UNUSED_KEY},
            "port": urlsplit(ghost_url).port,
            "cert": (remote.home / "tls" / "ca.pem").read_text(encoding="utf-8"),
        }
        cannot_be_dialled = (
            "ghost is added, but its daemon answered the enrolment and cannot be dialled at "
            rf"{ghost_url} \(.* is unreachable: .*\)\. Turn on a tunnel on that machine"
        )
        with _inbox_answered(inbox, ghost):
            with pytest.raises(mach.MachineError, match=cannot_be_dialled):
                mach.add_and_introduce("ghost", idle.login)
        assert mach.load_machines() == [mach.Machine("ghost", ssh=idle.login, key=UNUSED_KEY)]
        assert mach.remove_and_tell("ghost") is not None
        # An inbox the login cannot write to (root writes to it all the
        # same: there is nothing to see then).
        inbox.chmod(0o500)
        try:
            if not os.access(inbox, os.W_OK):
                unwritable = "cannot hand the request to the Sorcar"
                with pytest.raises(mach.MachineError, match=unwritable):
                    mach.add_and_introduce("", idle.login)
        finally:
            inbox.chmod(0o700)
    finally:
        idle.stop()
    assert mach.load_machines() == []
    assert not list(pins.glob("*127.0.0.1*")) and not list(pins.glob("*ghost*"))

    # A machine an older version added over ssh has no key: it is enrolled
    # at its first dial.  One whose login fails says so; the cached link
    # backs off after the failure and reports the same.
    old = mach.Machine("old", ssh=f"nobody-x@127.0.0.1:{sshd.port}")
    mach.save_machines([old])
    status = mach.machine_status(old)
    assert status.startswith(
        f"old (ssh {old.ssh}) was added by an older version and could not be enrolled: "
        f"ssh {old.ssh} failed: "
    ) and "Permission denied" in status, status
    _row, row = sidebar_panels._machine_row(old)
    assert row["port"] == 0 and row["ip"] == "127.0.0.1"
    assert "could not be enrolled" in row["error"]
    link = mach.link_for(old)
    assert link._health.retry_at > time.monotonic()
    retry_at = link._health.retry_at = time.monotonic() + 3600
    failures = link._health.failures
    with pytest.raises(mach.MachineError, match="could not be enrolled"):
        mach.fetch_history(old, "", "", 50)
    # A dial would have failed again: one more failure, a new back-off.
    assert (link._health.retry_at, link._health.failures) == (retry_at, failures)
    assert mach.load_machines() == [old]
    mach.save_machines([])

    # ssh slower than the budget, an ssh that cannot be asked, no ssh at all.
    with pytest.raises(mach.MachineError, match="did not answer in time"):
        mach._enrol_over_ssh(sshd.login, mach.enrol_request(), timeout=0.0)
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(tmp_path / "no-such-config"))
    assert mach.ssh_host("ksen@box.example.org") == "box.example.org"
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    with pytest.raises(mach.MachineError, match="ssh is not installed"):
        mach.add_and_introduce("", sshd.login)
    # Nor is an ssh that cannot be run (its PermissionError escaped ``add_and_introduce``).
    (tmp_path / "empty-path").mkdir()
    (tmp_path / "empty-path" / "ssh").write_text("#!/bin/sh\n", encoding="utf-8")
    with pytest.raises(mach.MachineError, match="ssh is not installed"):
        mach.add_and_introduce("", sshd.login)
    assert mach.ssh_host("ksen@[::1]:22") == "::1"
    assert mach.load_machines() == []


@needs_sshd
def test_ssh_enrolment_pins_an_explicit_certificate_and_resolves_aliases(
    remote_leaf: RemoteDaemon, sshd: SshServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A daemon started with ``--certfile`` is pinned by what its reply carries; aliases resolve.

    The reply's certificate is the one the daemon's endpoint file
    names: the CA beside the explicit certificate (or the certificate
    itself), not ``tls/ca.pem``, which such a daemon need not have.  An
    ssh config alias is logged into as typed and dialled at the host it
    resolves to; the machine is then found by its name, by that host
    and by the alias.
    """
    server = start_sshd(sshd.config.parent, remote_leaf.home)
    config = tmp_path / "ssh_config"
    config.write_text(
        sshd.config.read_text(encoding="utf-8")
        + f"Host leaf-alias\n  HostName 127.0.0.1\n  Port {server.port}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(config))
    user = sshd.login.split("@")[0]
    try:
        assert not (remote_leaf.home / "tls" / "ca.pem").exists()
        assert mach.ssh_host(f"{user}@leaf-alias") == "127.0.0.1"
        machine = mach.add_and_introduce("", f"{user}@leaf-alias").machine
        assert machine.key and machine == mach.Machine(
            "leaf-alias", remote_leaf.url, ssh=f"{user}@leaf-alias", key=machine.key,
        )
        # With the machines that the daemon knew from the tests before, which it brings.
        registered = mach.load_machines()
        endpoint = json.loads((remote_leaf.home / "sorcar-local.json").read_text("utf-8"))
        assert machine.cert_file().read_bytes() == Path(endpoint["ca"]).read_bytes()
        assert _titles(mach.fetch_history(machine, "", "", 50)) == ["leaf task"]
        assert mach.find_machine("leaf-alias") == machine
        assert mach.find_machine("127.0.0.1") == machine
        # A second login cannot change the name or the pinned certificate.
        with pytest.raises(mach.MachineError, match="cannot be renamed"):
            mach.add_and_introduce("custom", f"{user}@leaf-alias")
        assert mach.load_machines() == registered
        assert machine.cert_file().read_bytes() == Path(endpoint["ca"]).read_bytes()
        assert mach.machine_hosts(machine) == {"127.0.0.1", "leaf-alias"}
        assert mach.find_machine("elsewhere") is None
    finally:
        mach.close_links()
        server.stop()


def _enrolled_port(sshd: SshServer, remote_home: Path | None, home: Path) -> int:
    """Return the port of the daemon that answers an enrolment over an ssh login.

    The login's sessions have *home* as ``HOME`` and *remote_home* as
    ``KISS_HOME`` (``None``: none); the port tells which home's daemon
    was given the request.
    """
    server = start_sshd(sshd.config.parent, remote_home, home=home)
    try:
        return int(mach._enrol_over_ssh(server.login, mach.enrol_request())["port"])
    finally:
        server.stop()


@needs_sshd
def test_ssh_enrolment_finds_the_daemon_whatever_its_brand_home(
    remote: RemoteDaemon, sshd: SshServer, tmp_path: Path,
) -> None:
    """The daemon is found under ``$KISS_HOME``, else ``~/<local brand>``, else any ``~/.*``.

    A remote re-installed under another brand moves its state directory
    (``~/.kiss`` to ``~/.s10s`` or back); enrolment must find the
    running daemon through such a change without any remote
    configuration.  The endpoint file a crashed daemon or an earlier
    install left in another home (its pid gone) is passed over, and its
    inbox is given nothing (audit A09).
    """
    home = tmp_path / "home"
    home.mkdir()
    (home / ".s10s").symlink_to(remote.home)  # another brand's daemon, its endpoint file live
    missing = tmp_path / "missing"
    # ``~/.`` and ``~/..`` are not brand homes: neither file is ever read.
    for decoy in (home / "sorcar-local.json", tmp_path / "sorcar-local.json"):
        decoy.write_text(json.dumps({"url": "wss://127.0.0.1:1/ws", "token": "decoy"}), "utf-8")
    # A stale brand home: an endpoint file of a daemon that is gone, and
    # an inbox of its own.
    stale = home / machine_inbox.HOME_DIR
    stale_inbox = machine_inbox.inbox(stale)
    stale_port = find_free_port()
    stale_reply = {"card": {"name": "stale", "url": "", "key": UNUSED_KEY}, "port": stale_port}

    # No KISS_HOME and no ~/<local brand> endpoint: the other brand's
    # directory is found; a KISS_HOME naming no endpoint file is skipped.
    assert _enrolled_port(sshd, None, home) == remote.port
    assert _enrolled_port(sshd, missing, home) == remote.port
    # The local brand's home holds the endpoint file of a daemon that
    # is gone (its pid exited), then one no daemon wrote (no pid): the
    # running daemon's home is found instead, and nothing is put into
    # the stale one's inbox.
    exited = subprocess.Popen([sys.executable, "-I", "-S", "-c", "pass"])
    try:
        exited.wait(60)
    finally:
        exited.kill()  # a no-op once it exited; else it is not left running
        exited.wait()
    stale_endpoint = {"url": f"wss://127.0.0.1:{stale_port}/ws", "token": "stale"}
    for endpoint in ({**stale_endpoint, "pid": exited.pid}, stale_endpoint):
        (stale / "sorcar-local.json").write_text(json.dumps(endpoint, indent=2), "utf-8")
        assert _enrolled_port(sshd, None, home) == remote.port
        assert list(stale_inbox.iterdir()) == []
    # The local brand's home wins over other brands' directories while
    # its daemon runs (here: while something answers its inbox).
    (stale / "sorcar-local.json").write_text(
        json.dumps({**stale_endpoint, "pid": os.getpid()}, indent=2), "utf-8",
    )
    with _inbox_answered(stale_inbox, stale_reply):
        assert _enrolled_port(sshd, None, home) == stale_port
        # KISS_HOME wins over both.
        assert _enrolled_port(sshd, remote.home, home) == remote.port
    # A one-letter brand home (brand.py allows any name but "." and "..") is found too.
    (stale / "sorcar-local.json").unlink()
    (home / ".s10s").rename(home / ".x")
    assert _enrolled_port(sshd, None, home) == remote.port
    # A home with no endpoint file anywhere: the usual error, naming what was searched.
    (home / ".x").unlink()
    with pytest.raises(mach.MachineError, match=r"no Sorcar daemon is running on .*: no .*/\.\*/"):
        _enrolled_port(sshd, None, home)
    # End to end: ssh discovery is a one-time step of the registration;
    # the link does not depend on it afterwards.
    (home / ".s10s").symlink_to(remote.home)
    server = start_sshd(sshd.config.parent, None, home=home)
    try:
        machine = mach.add_and_introduce("brand", server.login).machine
        assert machine.url == remote.url and machine.ssh == server.login
        assert _titles(mach.fetch_history(machine, "alpha", "", 50)) == ["remote alpha"]
        (home / ".s10s").unlink()
        mach.close_links()
        assert mach.machine_status(machine) == "reachable"
    finally:
        mach.close_links()
        server.stop()


def _ask_here(request_id: str, kiss_home: Path, home: Path) -> subprocess.CompletedProcess[str]:
    """Run the command of an enrolment's ssh login in a shell here; its stdin is ``{}``."""
    return subprocess.run(
        machine_inbox.request_command(request_id), shell=True, input="{}",
        capture_output=True, text=True, timeout=30,
        env={**os.environ, "KISS_HOME": str(kiss_home), "HOME": str(home)},
    )


@posix_only("the request command is a POSIX sh script")
def test_an_enrolment_request_replaces_a_link_planted_at_its_name(tmp_path: Path) -> None:
    """A link waiting where the request goes is replaced, never written through.

    The login stages the request under a random name that its shell
    creates with noclobber (``O_EXCL``) and renames it into place.  A
    symlink planted at the request's name names another file of the
    account: ``cat >`` there would follow it and that file would hold
    the request.  The rename replaces the link, and what the daemon
    then takes out of its inbox is the request, a regular file.
    """
    home = tmp_path / "state"
    inbox = machine_inbox.inbox(home)
    (home / "sorcar-local.json").write_text(_endpoint_json("wss://127.0.0.1:1/ws"), "utf-8")
    victim = tmp_path / "victim"
    victim.write_text("precious\n", encoding="utf-8")
    request_id = "0123456789abcdef" * 2
    (inbox / f"{request_id}.request").symlink_to(victim)
    machine_inbox.put_reply(inbox, request_id, {"answer": 1})
    done = _ask_here(request_id, home, tmp_path)
    assert (done.returncode, done.stdout) == (0, '{"answer": 1}'), done.stderr
    assert victim.read_text(encoding="utf-8") == "precious\n"
    assert [p.name for p in inbox.iterdir()] == [f"{request_id}.request"]
    assert not (inbox / f"{request_id}.request").is_symlink()
    assert machine_inbox.take_request(inbox) == (request_id, {})


@posix_only("the request command is a POSIX sh script")
def test_enrolment_passes_over_a_home_whose_pid_a_later_process_took(tmp_path: Path) -> None:
    """A dead daemon's endpoint file whose pid is alive again is not a daemon's (audit 2026-11-12).

    ``kill -0`` was the whole proof of a running daemon.  A daemon
    killed with its machine leaves its endpoint file, and after the
    reboot its pid is another process's: the stale home, first in the
    search, was given the request, which no daemon answers there, so
    the machine could not be added.  A process born after the file was
    written did not write it.
    """
    stale, live = tmp_path / ".kiss", tmp_path / ".s10s"
    request_id = "0123456789abcdef" * 2
    for home in (stale, live):
        home.mkdir()
        (home / "sorcar-local.json").write_text(
            _endpoint_json(f"wss://127.0.0.1:1/{home.name}"), encoding="utf-8",
        )
        machine_inbox.put_reply(machine_inbox.inbox(home), request_id, {"home": home.name})
    long_ago = time.time() - 30 * 86400  # before this process, which has the pid now, was born
    os.utime(stale / "sorcar-local.json", (long_ago, long_ago))
    done = _ask_here(request_id, stale, tmp_path)
    assert (done.returncode, done.stdout) == (0, '{"home": ".s10s"}'), done.stderr
    stale_inbox, live_inbox = stale / machine_inbox.INBOX_DIR, live / machine_inbox.INBOX_DIR
    assert [p.name for p in stale_inbox.iterdir()] == [f"{request_id}.reply"]
    assert [p.name for p in live_inbox.iterdir()] == [f"{request_id}.request"]
    # No file as new as its process (a wall clock stepped forward since
    # the daemon started): the running pid alone decides, as it did.
    os.utime(live / "sorcar-local.json", (long_ago, long_ago))
    done = _ask_here(request_id, stale, tmp_path)
    assert (done.returncode, done.stdout) == (0, '{"home": ".kiss"}'), done.stderr


@needs_sshd
def test_ssh_machine_survives_a_daemon_restart_on_the_same_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """This machine's key is in the registry on the machine's disk: a restarted daemon knows it.

    A daemon restarted on another port is at another address: the
    machine is unreachable until it is added again (which records the
    new port, and leaves the daemon its one entry of this machine).
    """
    home = tmp_path / "remote-home"
    # A leased port below the ephemeral range: no other process takes it while it is down.
    daemon = start_remote_daemon(
        home, password="pw", seed=[{"chat_id": "c", "task": "one"}], port=find_free_port(),
    )
    server = start_sshd(tmp_path / "sshd", home)
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(server.config))
    try:
        machine = mach.add_and_introduce("box", server.login).machine
        assert machine == mach.Machine("box", daemon.url, ssh=server.login, key=machine.key)
        assert _titles(mach.fetch_history(machine, "", "", 50)) == ["one"]
        link = mach.link_for(machine)
        port = daemon.port
        daemon.stop()
        with pytest.raises(mach.MachineError, match="did not answer|unreachable"):
            mach.fetch_history(machine, "", "", 50)
        daemon = start_remote_daemon(
            home, password="pw", seed=[{"chat_id": "c", "task": "two"}], port=port,
        )
        link._health.retry_at = 0.0  # the backoff has expired
        assert _titles(mach.fetch_history(machine, "", "", 50)) == ["two", "one"]
        assert mach.fetch_history(machine, "", "", 50).rows[0]["machine_url"] == machine.url

        daemon.stop()
        daemon = start_remote_daemon(home, password="pw", seed=[{"chat_id": "c", "task": "three"}])
        if daemon.port == port:
            pytest.skip("the OS handed the restarted daemon the same port")
        link._health.retry_at = 0.0
        with pytest.raises(mach.MachineError, match="unreachable"):
            mach.fetch_history(machine, "", "", 50)
        again = mach.add_and_introduce("box", server.login).machine
        assert again == replace(machine, url=daemon.url)
        assert _titles(mach.fetch_history(again, "", "", 50)) == ["three", "two", "one"]
        theirs = json.loads((home / mach.MACHINES_FILE).read_text(encoding="utf-8"))["machines"]
        assert [m["key"] for m in theirs] == [machine_channel.encoded(mach.own_key().public)]
    finally:
        mach.close_links()
        daemon.stop()
        server.stop()


def _is_a_streams(frame_locals: dict[str, Any]) -> bool:
    """Whether the handshake entered with *frame_locals* is a stream's, not the request socket's."""
    return frame_locals["role"]["link"] is False


def test_removing_a_machine_waits_for_a_stream_handshake_in_flight(remote: RemoteDaemon) -> None:
    """A removal during a stream's handshake leaves no handshake of the removed machine behind.

    A stream's handshake (``open_connection``) runs outside the
    link's lock, so ``remove_and_tell`` could retire the link and sweep
    its sockets while the handshake had not opened its own yet; the
    handshake then opened one that nothing swept.  ``retire`` waits
    for the handshake instead, so the sweep comes after it, and the
    socket is its caller's to close.
    """
    machine = mach.add_and_introduce("going", remote.url, "secret-1").machine
    link = mach.link_for(machine)
    streams: list[ClientConnection] = []
    errors: list[Exception] = []
    dialling = threading.Thread(target=_opens_a_stream, args=(link, streams, errors))
    removing = threading.Thread(target=mach.remove_and_tell, args=("going",))
    try:
        with Pause(mach.MachineLink._handshake.__code__, _is_a_streams) as held:
            dialling.start()
            assert held.paused.wait(30), "the handshake about to open its socket"
            removing.start()
            # The removal retires the link and waits for the handshake.
            assert wait_for(partial(getattr, link, "_retired")), "the link was never retired"
            removing.join(0.5)
            assert removing.is_alive(), "the removal did not wait for the handshake"
        dialling.join(30)
        removing.join(30)
        assert not dialling.is_alive() and not removing.is_alive()
        assert machine not in mach.load_machines() and not link._dialing
        assert len(streams) + len(errors) == 1, "the handshake ended one way or the other"
    finally:
        for thread in (dialling, removing):
            if thread.ident is not None:
                thread.join(30)
        for stream in streams:
            stream.close()


_FAKE_SSH = '''#!__PYTHON__
"""Stand-in for ssh: ``-G`` names this host, and a command runs here with KISS_HOME
set, after a login of FAKE_SSH_SLOW seconds; FAKE_SSH_LOG gets a line for each login."""
import os
import subprocess
import sys
import time

args = sys.argv[1:]
if "-G" in args:
    print("hostname 127.0.0.1")
    sys.exit(0)
if os.environ.get("FAKE_SSH_LOG"):
    with open(os.environ["FAKE_SSH_LOG"], "a") as log:
        log.write(args[-2] + "\\n")
time.sleep(float(os.environ.get("FAKE_SSH_SLOW", "0")))
env = dict(os.environ, KISS_HOME=os.environ["FAKE_SSH_HOME"])
sys.exit(subprocess.run(args[-1], shell=True, env=env).returncode)
'''


fake_ssh_only = posix_only(
    "the fake ssh is a shebang script on PATH: Windows resolves ``ssh`` to "
    "System32's ssh.exe whatever PATH says, and runs its command through cmd.exe"
)


def _install_fake_ssh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remote_home: Path) -> None:
    """Put :data:`_FAKE_SSH` first on PATH, its logins landing in *remote_home*."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "ssh"
    script.write_text(_FAKE_SSH.replace("__PYTHON__", sys.executable), encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("FAKE_SSH_HOME", str(remote_home))
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(tmp_path / "no-such-config"))


@fake_ssh_only
def test_slow_ssh_login_leaves_the_handshake_its_whole_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request's *timeout* is the handshake's, not the ssh login's (audit 2026-10-16 F1).

    A machine an older version added over ssh is enrolled inside the
    link's first dial, over an ssh login that can take longer than the
    request's budget (a bastion, a far host).  A budget started before
    the login would leave the WebSocket handshake a millisecond: it
    would fail with "timed out during opening handshake" and the link
    back off although the machine is enrolled and answers.
    """
    daemon = start_remote_daemon(tmp_path / "home", password="pw")
    slow = mach.Machine("slow", ssh="ksen@slow.example.org")
    try:
        _install_fake_ssh(tmp_path, monkeypatch, daemon.home)
        mach.save_machines([slow])
        monkeypatch.setenv("FAKE_SSH_SLOW", "1.5")
        link = mach.link_for(slow)
        started = time.monotonic()
        assert link.request({"type": "ping"}, "pong", timeout=1.0)["type"] == "pong"
        assert time.monotonic() - started >= 1.5
        assert link._health.retry_at == 0.0
        # The entry has the daemon's key now, and the link is still its link.
        (enrolled,) = mach.load_machines()
        assert enrolled.key and enrolled == mach.Machine(
            "slow", daemon.url, ssh=slow.ssh, key=enrolled.key,
        )
        assert mach.link_for(enrolled) is link
    finally:
        mach.close_links()
        daemon.stop()


@fake_ssh_only
def test_an_ssh_machine_is_dialled_past_the_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A machine added over ssh is dialled at its ssh host directly, whatever ``$https_proxy``.

    The ssh login reached that host without a proxy, and the daemon's
    port is dialled there the same way.  The WebSocket client takes its
    proxy from the environment by default and, with no ``no_proxy``
    entry for the host, asked it for the daemon's port: the machine was
    added and could not be dialled, from ``/machine add`` on.  The proxy
    here accepts into its backlog and never answers.
    """
    daemon = start_remote_daemon(tmp_path / "home", password="pw")
    try:
        _install_fake_ssh(tmp_path, monkeypatch, daemon.home)
        proxy = socket.create_server(("127.0.0.1", 0))
    except BaseException:
        daemon.stop()
        raise
    proxy.settimeout(0)
    monkeypatch.setenv("https_proxy", f"http://127.0.0.1:{proxy.getsockname()[1]}")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    try:
        machine = mach.add_and_introduce("far", "ksen@far.example.org").machine
        assert mach.machine_status(machine) == "reachable"
        with pytest.raises(BlockingIOError):
            proxy.accept()  # nothing was dialled through it
    finally:
        proxy.close()
        mach.close_links()
        daemon.stop()


@fake_ssh_only
def test_failed_ssh_re_registration_keeps_the_link_and_its_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A re-registration over ssh that fails closes nothing the registered machine uses.

    ``box`` is registered and a stream is open on its link.  Registering
    ``box`` again then fails: the login now lands in a home whose daemon
    refuses the enrolment.  The stream still answers, the link and the
    registry entry are the ones of before, with their pin.
    """
    with ExitStack() as cleanup:
        daemon = start_remote_daemon(tmp_path / "home", password="pw")
        cleanup.callback(daemon.stop)
        cleanup.callback(mach.close_links)
        _install_fake_ssh(tmp_path, monkeypatch, daemon.home)
        login = "ksen@box.example.org"
        machine = mach.add_and_introduce("box", login).machine
        pin = machine.cert_file().read_bytes()
        link = mach.link_for(machine)
        stream = link.open_connection()
        cleanup.callback(stream.close)
        assert _pong(stream)

        refusing = tmp_path / "refusing"
        refusing.mkdir()
        (refusing / "sorcar-local.json").write_text(_endpoint_json("wss://127.0.0.1/ws"), "utf-8")
        monkeypatch.setenv("FAKE_SSH_HOME", str(refusing))
        with _inbox_answered(machine_inbox.inbox(refusing), {"error": "not today"}):
            with pytest.raises(mach.MachineError, match="refused the enrolment: not today"):
                mach.add_and_introduce("box", login)

        assert _pong(stream)  # the live stream was not disconnected
        assert mach.link_for(machine) is link
        assert link.request({"type": "ping"}, "pong")["type"] == "pong"
        assert mach.load_machines() == [machine]
        assert machine.cert_file().read_bytes() == pin
        pins = mach.machine_home() / mach.MACHINE_CERTS_DIR
        assert not list(pins.glob(".box*"))  # no staged pin left


@fake_ssh_only
def test_two_daemons_behind_one_login_are_two_machines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two daemons of one ssh login (two ports) are registered and dialled apart.

    The dial of the second daemon leaves a stream of the first alone,
    and so does the removal of the second machine.
    """
    with ExitStack() as cleanup:
        one = start_remote_daemon(tmp_path / "one", password="pw")
        cleanup.callback(one.stop)
        two = start_remote_daemon(tmp_path / "two", password="pw")
        cleanup.callback(two.stop)
        cleanup.callback(mach.close_links)
        _install_fake_ssh(tmp_path, monkeypatch, one.home)
        login = "ksen@pair.example.org"
        first = mach.add_and_introduce("one", login).machine
        monkeypatch.setenv("FAKE_SSH_HOME", str(two.home))
        second = mach.add_and_introduce("two", login).machine
        assert (first.url, second.url) == (one.url, two.url) and first.key != second.key
        assert mach.load_machines() == [first, second]
        stream = mach.link_for(first).open_connection()
        cleanup.callback(stream.close)
        assert _pong(stream)
        assert mach.machine_status(second) == "reachable"
        assert _pong(stream), "the second daemon's dial closed the first's stream"
        assert mach.remove_and_tell("two") is not None
        assert mach.load_machines() == [first]
        assert _pong(stream), "removing the second machine closed the first's stream"
        assert mach.machine_status(first) == "reachable"
