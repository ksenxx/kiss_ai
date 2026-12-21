# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the mesh of linked machines, the users an add names, and adds over ssh.

Machine A is this process, in a KISS home of its own (the ``home``
fixture): what a ``/machine add`` on A runs.  The machines it adds are
real daemons in processes of their own (:mod:`kiss.tests.remote_daemon`),
each with its own home, reached by URL and remote password or through a
real ``sshd`` (:mod:`kiss.tests.ssh_server`) whose logins see the
daemon's home, as a login to the machine's account does.  What a
machine knows afterwards is asked of the machine itself, over A's link
to it, or read from its home.

An add names the users of the adding machine.  A machine has one user,
its owner, and lets none of them in: the daemons of the tests of that
are started as the daemon of such a machine (``one_user``), whatever
else the installation holds.

Not covered: a request file in a daemon's inbox that belongs to another
account, which :func:`kiss.agents.sorcar.machine_inbox.take_requests`
answers as it does a file that is no request.  Making one takes a
second account.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import ssl
import stat
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from websockets.sync.client import ClientConnection
from websockets.sync.client import connect as ws_connect
from websockets.sync.connection import Connection
from websockets.typing import Origin

from kiss.agents.seas.machine import machine_sea
from kiss.agents.sorcar import machine_inbox
from kiss.agents.sorcar import machines as mach
from kiss.agents.sorcar.local_endpoint import (
    LocalEndpoint,
    default_endpoint_path,
    read_endpoint,
    write_endpoint,
)
from kiss.core.config import remote_url_file
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.utils import atomic_write_text
from kiss.server import sidebar_panels, users
from kiss.server.web_server import MACHINE_INBOX_POLL, _get_local_ips, _save_url_file
from kiss.tests.conftest import is_root, posix_only
from kiss.tests.remote_daemon import _STDERR_FILE, RemoteDaemon, start_remote_daemon
from kiss.tests.server.conftest import sign_in
from kiss.tests.server.pause import Pause, Pauses
from kiss.tests.ssh_server import SSHD, SshServer, start_sshd

needs_sshd = pytest.mark.skipif(not SSHD, reason="no sshd on this host")

PASSWORD = "mesh-pw"
"""The remote password of every daemon here that has one."""
RELAY = "https://127.0.0.1:1"
"""The tunnel server the machines are signed in to.  Nothing dials it: who a home is signed in
as is read from the login saved in the home."""
OWNER_A, OWNER_B, OWNER_C = "owner-a@example.com", "owner-b@example.com", "owner-c@example.com"
GUEST = "guest@example.com"
ANSWER_SECONDS = 30.0
"""How long a machine has to answer a request of a test."""
ODD, GOOD = "0" * 31 + "1", "0" * 31 + "2"
"""The ids of two requests left in an inbox."""
NO_REQUEST = {"error": "the enrolment request is not an object"}
"""What a daemon answers what it found in its inbox and could not read as a request."""
NO_INBOX = (
    "the Sorcar daemon on {ssh} is older than machine links over a tunnel: update it: "
    "its kiss-web has no inbox for machines: update it"
)
"""What the user reads when the daemon that a login found has no inbox."""
NOT_A_DAEMON = "{ssh} did not answer the enrolment as a Sorcar daemon"
"""What the user reads when what a login brought back is no reply of a daemon."""
CANNOT_ANSWER = "Could not answer the inbox for machines"
"""What a daemon writes to its log when a look into its inbox failed."""

Daemons = Callable[..., RemoteDaemon]
Sshds = Callable[..., SshServer]


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Make this process machine A: a KISS home of its own, signed in nowhere, no machine in it."""
    home = tmp_path / "a"
    home.mkdir()
    monkeypatch.setenv("KISS_HOME", str(home))
    monkeypatch.setenv("KISS_RELAY_URL", RELAY)
    yield home
    mach.close_links()


def _start_daemon(
    tmp_path: Path, stack: ExitStack, name: str, owner: str = "", port: int = 0,
    password: str = PASSWORD, host: str = "127.0.0.1", one_user: bool = False,
) -> RemoteDaemon:
    """Start the daemon of the machine *name* in the home ``tmp_path/name``.

    Args:
        tmp_path: The test's directory.
        stack: What stops the daemon when the test ends.
        name: The home's directory, and the name the home is signed in under.
        owner: The account the machine is signed in to the tunnel server
            with; empty for a machine that is signed in nowhere.
        port: The port to listen on (a daemon started again listens where it did); 0 for any.
        password: Its remote password; empty for a daemon that has none.
        host: The address it listens on; ``0.0.0.0`` for every address of this host.
        one_user: Start the daemon of a machine that has one user, its owner, in every
            installation (``KISS_SINGULARITY=0``, :mod:`kiss.core.singularity`).
    """
    home = tmp_path / name
    if owner:
        sign_in(home, relay=RELAY, name=name, email=owner)
    env = {"HOME": str(home)}
    if one_user:
        env["KISS_SINGULARITY"] = "0"
    daemon = start_remote_daemon(home, password=password, port=port, host=host, env=env)
    stack.callback(daemon.stop)
    return daemon


@pytest.fixture
def daemon(tmp_path: Path) -> Iterator[Daemons]:
    """Start daemons that run until the test ends.

    ``daemon(name, owner, port, password, host, one_user)``, as told at :func:`_start_daemon`.
    """
    with ExitStack() as stack:
        yield partial(_start_daemon, tmp_path, stack)


def _start_sshd(
    workdir: Path, stack: ExitStack, monkeypatch: pytest.MonkeyPatch, home: Path,
    host: str = "127.0.0.1",
) -> SshServer:
    """Start an sshd at *host* whose logins find the daemon of the KISS home *home*.

    ``ssh`` logs in with the key the sshd knows from then on.
    """
    server = start_sshd(workdir, home, host=host)
    stack.callback(server.stop)
    monkeypatch.setenv(mach.SSH_CONFIG_ENV, str(server.config))
    return server


@pytest.fixture
def sshd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Sshds]:
    """Start sshds that run until the test ends: ``sshd(home, host)``, the account of that home."""
    with ExitStack() as stack:
        yield partial(_start_sshd, tmp_path / "sshd", stack, monkeypatch)


def _ask(name: str, command: dict[str, Any], reply: str) -> dict[str, Any]:
    """Send *command* to the registered machine *name* over A's link; return its *reply*."""
    machine = mach.find_machine(name)
    assert machine is not None
    return mach.link_for(machine).request(command, reply, ANSWER_SECONDS)


def _machines_at(name: str) -> dict[str, tuple[str, str]]:
    """Ask the machine *name* which machines are registered on it, each dialled anew.

    Returns:
        By the name each has there: the address it is dialled at, and
        ``"reachable"`` when it answered, else why it did not.
    """
    rows = _ask(name, {"type": "getMachines", "refresh": True}, "machines")["machines"]
    return {
        row["name"]: (row["address"], row["error"] or row["status"])
        for row in rows if not row["local"]
    }


def _name_there() -> str:
    """Return the name that this machine has on the other machines here.

    Every machine of these tests runs on this host and goes by its name.  A machine registers
    another one of that name under a variant of it: under the name itself, it would take the
    other machine for itself.
    """
    return f"{mach.local_machine_name()}-2"


def _knows(daemon: RemoteDaemon, key: str) -> bool:
    """Whether the registry in the daemon's home holds the machine with *key*."""
    try:
        registry = json.loads((daemon.home / mach.MACHINES_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return key in [entry.get("key") for entry in registry["machines"]]


def _fingerprint_at(name: str) -> str:
    """Ask the machine *name* for the fingerprint of its own key, as its Machines panel shows it."""
    own = _ask(name, {"type": "getMachines"}, "machines")["machines"][0]
    assert own["local"]
    return str(own["fingerprint"])


def _page(daemon: RemoteDaemon) -> ClientConnection:
    """Open a page in a browser of the daemon's own machine: its owner's, let in as it is."""
    here = f"127.0.0.1:{daemon.port}"
    page = ws_connect(f"ws://{here}/ws", origin=Origin(f"http://{here}"), max_size=None)
    page.send(json.dumps({"type": "auth"}))
    return page


def _events(page: Connection, kind: str) -> Iterator[dict[str, Any]]:
    """Yield every event of the type *kind* that *page* is sent from now on, as they come.

    Raises:
        TimeoutError: :data:`ANSWER_SECONDS` have passed since the first one was asked for.
    """
    deadline = time.monotonic() + ANSWER_SECONDS
    while True:
        event = json.loads(page.recv(timeout=max(0.0, deadline - time.monotonic())))
        if event.get("type") == kind:
            yield event


def _machines_pushed(page: Connection) -> Iterator[list[str]]:
    """Yield the machines of every ``machines`` event that *page* is pushed (:func:`_events`).

    A push answers no command of the page.  The daemon sends one when it has read a registry
    that changed, after it closed the links of the machines that are gone from it.  What is
    yielded is the names of the machines registered there.
    """
    for event in _events(page, "machines"):
        if not event["action"]:
            yield [row["name"] for row in event["machines"] if not row["local"]]


def _inbox(daemon: RemoteDaemon) -> Path:
    """Return the inbox of the daemon's home, once the daemon has made it: it does as it starts."""
    inbox = daemon.home / machine_inbox.INBOX_DIR
    deadline = time.monotonic() + ANSWER_SECONDS
    while not inbox.is_dir():
        assert time.monotonic() < deadline, f"the daemon did not make {inbox}"
        time.sleep(0.01)
    return inbox


def _log(daemon: RemoteDaemon) -> str:
    """Return what the daemon has written to its log so far."""
    return (daemon.home / _STDERR_FILE).read_text(encoding="utf-8", errors="replace")


def _logged(daemon: RemoteDaemon, text: str) -> None:
    """Wait until the daemon has written *text* to its log."""
    deadline = time.monotonic() + ANSWER_SECONDS
    while text not in _log(daemon):
        assert time.monotonic() < deadline, f"the daemon did not log {text!r}"
        time.sleep(0.05)


def _ssh_clients(port: int) -> list[str]:
    """Return the command line of every ``ssh`` that is logged in, or logging in, at *port*."""
    listed = subprocess.run(["ps", "-eo", "args="], capture_output=True, text=True, check=True)
    return [
        line for line in listed.stdout.splitlines()
        if line.startswith("ssh ") and f" -p {port} " in line
    ]


def _refusal(name: str, address: str) -> str:
    """Add the machine at *address* as *name*, which fails; return what the user is told."""
    with pytest.raises(mach.MachineError) as failed:
        mach.add_and_introduce(name, address)
    return str(failed.value)


def _drop(inbox: Path, request_id: str, content: bytes, written: float | None = None) -> None:
    """Leave the request *request_id* in *inbox* as a login does: written whole, then renamed.

    Args:
        inbox: The inbox of a daemon's home.
        request_id: The request's id.
        content: What the file holds.
        written: When the file was last written, in unix seconds; now when not given.
    """
    staged = inbox / f".{request_id}.staged"
    staged.write_bytes(content)
    if written is not None:
        os.utime(staged, (written, written))
    staged.rename(inbox / f"{request_id}.request")


def _replies(inbox: Path, *request_ids: str) -> list[tuple[int, Any]]:
    """Wait for the daemon's reply to each of *request_ids*; return each one's mode and content.

    A reply is waited for as long as a login waits for it.
    """
    files = [inbox / f"{request_id}.reply" for request_id in request_ids]
    deadline = time.monotonic() + machine_inbox.WAIT_SECONDS
    while not all(file.exists() for file in files):
        missing = [file.name for file in files if not file.exists()]
        assert time.monotonic() < deadline, f"the daemon left {missing} unanswered"
        time.sleep(0.05)
    return [
        (stat.S_IMODE(file.stat().st_mode), json.loads(file.read_text(encoding="utf-8")))
        for file in files
    ]


def test_machines_added_one_after_the_other_all_reach_each_other(daemon: Daemons) -> None:
    """A adds B, then C: B and C dial each other, and each dials A's daemon, as A's card says."""
    a, b, c = daemon("a"), daemon("b"), daemon("c")  # "a" is the home of this process

    first = mach.add_and_introduce("b", b.url, PASSWORD)
    second = mach.add_and_introduce("c", c.url, PASSWORD)

    assert (first.introduced, first.queued) == ([], [])
    assert (second.introduced, second.queued) == (["b"], [])
    assert mach.added_summary(second) == (
        f"Added c: dialled at {c.url}, key {second.machine.fingerprint()}. Introduced to b."
    )
    there = _name_there()
    assert _machines_at("b") == {there: (a.url, "reachable"), "c": (c.url, "reachable")}
    assert _machines_at("c") == {there: (a.url, "reachable"), "b": (b.url, "reachable")}


def _registered_second(local: dict[str, Any]) -> bool:
    """Whether the machine that ``machine_status`` is about to dial is the registry's second."""
    return [machine.name for machine in mach.load_machines()][1:] == [local["machine"].name]


def test_machines_added_at_the_same_time_are_introduced_to_each_other(daemon: Daemons) -> None:
    """Two adds read the registry before either registered its machine: B and C still meet.

    The registry is locked until B and C have both carried out their enrolment, so neither
    add found the other's machine when it wrote its request.  The add that registers second
    is held right after it did.  Once the other add has ended, each of the two machines has
    the other's card or has it queued, whatever becomes of the add that is held.  Let go, it
    introduces them.
    """
    b, c = daemon("b"), daemon("c")
    there, own = {"b": b, "c": c}, mach.own_card()["key"]
    with (
        ThreadPoolExecutor(max_workers=2) as pool,
        Pause(mach.machine_status.__code__, _registered_second) as held,
    ):
        with mach.registry_lock():
            adds = [
                pool.submit(mach.add_and_introduce, name, there[name].url, PASSWORD)
                for name in there
            ]
            deadline = time.monotonic() + ANSWER_SECONDS
            while not (_knows(b, own) and _knows(c, own)):
                assert time.monotonic() < deadline, "an enrolment was not carried out"
                time.sleep(0.01)
        assert held.paused.wait(ANSWER_SECONDS), "no add registered second"
        assert wait(adds, ANSWER_SECONDS, FIRST_COMPLETED).done, "the other add did not end"
        first, second = mach.load_machines()
        queued = mach.queued_introductions()  # read first: a card leaves it once it is taken
        for one, other in ((first, second), (second, first)):
            card = mach.card_of(other)
            assert card in queued.get(one.key, []) or _knows(there[one.name], other.key)
        held.release()
        introduced = sorted(add.result().introduced for add in adds)

    assert introduced in ([[], ["b"]], [[], ["c"]])  # by the add that registered second
    assert _machines_at("b").get("c") == (c.url, "reachable")
    assert _machines_at("c").get("b") == (b.url, "reachable")
    assert mach.queued_introductions() == {}


def _dial_of_c(local: dict[str, Any]) -> bool:
    """Whether ``machine_status`` is about to dial the machine registered as ``c``."""
    return bool(local["machine"].name == "c")


@pytest.mark.parametrize("busy", ["the registry", "the file of host names"])
def test_a_registry_that_is_busy_once_the_machine_is_registered_fails_no_add(
    busy: str, daemon: Daemons, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What an add has yet to do once its machine is registered needs no turn at the registry.

    A has B, and D, which is down.  The add of C is held right after it registered C, and
    the registry is taken from then until the add has ended: its lock, or the lock of the
    file of host names, which every write of the registry waits for.  The add ends as any
    add: C is introduced to B, and D's card of C was queued with the registration.  B's
    has yet to leave the queue, which costs B being told it once more.
    """
    monkeypatch.setattr(mach, "HOSTS_LOCK_TIMEOUT", 0.2)
    hosts = (mach.machine_home() / mach.HOSTS_FILE).with_suffix(".lock")
    b, c, d = daemon("b"), daemon("c"), daemon("d")
    for name, there in (("b", b), ("d", d)):
        mach.add_and_introduce(name, there.url, PASSWORD)
    d.stop()
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        Pause(mach.machine_status.__code__, _dial_of_c) as held,
    ):
        add = pool.submit(mach.add_and_introduce, "c", c.url, PASSWORD)
        assert held.paused.wait(ANSWER_SECONDS), "C was not registered"
        with mach.registry_lock() if busy == "the registry" else exclusive_file_lock(hosts):
            held.release()
            added = add.result(2 * mach.REGISTRY_LOCK_TIMEOUT)

    assert (added.introduced, added.queued) == (["b"], ["d"])
    keys, card = {m.name: m.key for m in mach.load_machines()}, mach.card_of(added.machine)
    assert mach.queued_introductions() == {keys["b"]: [card], keys["d"]: [card]}
    assert _machines_at("b")["c"] == (c.url, "reachable")
    assert mach.queued_introductions() == {keys["d"]: [card]}


def _of_machine_at(url: str, local: dict[str, Any]) -> bool:
    """Whether ``_register``, ``machine_status`` or ``_meet`` is entered for the one at *url*."""
    return bool(local["machine"].url == url)


def _write_of(url: str, local: dict[str, Any]) -> bool:
    """Whether ``save_machines`` is about to write a registry that names the machine at *url*."""
    return any(machine.url == url for machine in local["machines"])


def _status_seen_by(daemon: RemoteDaemon, url: str) -> str:
    """Ask the daemon's own page how the machine at *url* answers the daemon, dialled anew."""
    with _page(daemon) as page:
        page.send(json.dumps({"type": "getMachines", "refresh": True, "generation": 1}))
        answers = (event for event in _events(page, "machines") if event.get("generation") == 1)
        rows = next(answers)["machines"]
    return next(str(row["error"] or row["status"]) for row in rows if row["address"] == url)


def test_an_add_whose_name_another_add_is_taking_ends_as_any_add(daemon: Daemons) -> None:
    """An add dials, presents and tells its machine with its own pin, whatever pin its name has.

    A has E, and adds C as ``same``: C learns of E as it enrols, and E refuses C, which it does
    not know yet.  A adds B while C's add is held before it registers C, so B's card is queued
    for C, which C's add tells it after its dial.  C's add is then held at that dial, and the
    add of D under the same name between its pin and its entry: a registration publishes the pin
    first, so the pin of the name is D's while the registry still names C.  The add of C
    then ends as any add, with D's still held: C is dialled with the certificate it was
    registered with, E and B are told C's card with it, by which they dial C, and C is told
    that they took it, so it dials E anew.  D's add then takes the name here.
    """
    b, c, d, e = daemon("b"), daemon("c"), daemon("d"), daemon("e")
    mach.add_and_introduce("e", e.url, PASSWORD)
    register = Pause(mach._register.__code__, partial(_of_machine_at, c.url))
    dial = Pause(mach.machine_status.__code__, partial(_of_machine_at, c.url))
    write = Pause(mach.save_machines.__code__, partial(_write_of, d.url))
    with ThreadPoolExecutor(max_workers=2) as pool, Pauses(register, dial, write):
        first = pool.submit(mach.add_and_introduce, "same", c.url, PASSWORD)
        assert register.paused.wait(ANSWER_SECONDS), "C did not enrol"
        assert "not registered there" in _status_seen_by(c, e.url)
        mach.add_and_introduce("b", b.url, PASSWORD)
        register.release()
        assert dial.paused.wait(ANSWER_SECONDS), "C was not registered"
        second = pool.submit(mach.add_and_introduce, "same", d.url, PASSWORD)
        assert write.paused.wait(ANSWER_SECONDS), "D's pin was not published"
        dial.release()
        added = first.result(ANSWER_SECONDS)
        # Each held until released: B was registered between C's enrolment and C's
        # registration, and C's add ran from its dial to its end with D's pin published
        # and D's entry not written.
        assert not (register.expired or dial.expired or write.expired)
        assert (added.introduced, added.queued) == (["e", "b"], [])
        assert _status_seen_by(c, e.url) == "reachable"

    assert second.result(ANSWER_SECONDS).introduced == ["e", "b"]
    assert [m.url for m in mach.load_machines()] == [e.url, b.url, d.url]
    for there in ("e", "b"):
        seen = dict(_machines_at(there).values())  # by address: each names them as it can
        assert (seen[c.url], seen[d.url]) == ("reachable", "reachable"), there


def test_an_add_whose_machine_is_added_again_under_another_name_presents_it_to_nobody(
    daemon: Daemons,
) -> None:
    """An add that finds its key registered under another name ends without presenting it.

    A adds C as ``old``, and adds B while that add is held before it registers C, so B's card
    is queued for C.  The add as ``old`` is then held at its dial while C is added again as
    ``new`` at ``localhost``, and that add is held at its own dial.  The add as ``old`` then
    ends as replaced: it tells C nothing, and B is not told C's card as ``old``, an entry
    that is gone.  The add as ``new`` then introduces C to B at ``localhost``.
    """
    b, c = daemon("b"), daemon("c")
    new = c.url.replace("127.0.0.1", "localhost")
    register = Pause(mach._register.__code__, partial(_of_machine_at, c.url))
    old_dial = Pause(mach.machine_status.__code__, partial(_of_machine_at, c.url))
    new_dial = Pause(mach.machine_status.__code__, partial(_of_machine_at, new))
    with ThreadPoolExecutor(max_workers=2) as pool, Pauses(register, old_dial, new_dial):
        first = pool.submit(mach.add_and_introduce, "old", c.url, PASSWORD)
        assert register.paused.wait(ANSWER_SECONDS), "C did not enrol"
        mach.add_and_introduce("b", b.url, PASSWORD)
        register.release()
        assert old_dial.paused.wait(ANSWER_SECONDS), "C was not registered as old"
        second = pool.submit(mach.add_and_introduce, "new", new, PASSWORD)
        assert new_dial.paused.wait(ANSWER_SECONDS), "C was not registered as new"
        old_dial.release()
        replaced = first.result(ANSWER_SECONDS)
        assert (replaced.introduced, replaced.queued) == ([], [])
        assert not _knows(b, replaced.machine.key)
        new_dial.release()
        assert second.result(ANSWER_SECONDS).introduced == ["b"]
        assert not (register.expired or old_dial.expired or new_dial.expired)

    assert [(m.name, m.url) for m in mach.load_machines()] == [("b", b.url), ("new", new)]
    assert dict(_machines_at("b").values())[new] == "reachable"


def test_an_add_presents_its_machine_to_the_machines_added_while_it_dialled(
    daemon: Daemons,
) -> None:
    """A machine added during the dial of another add is presented that add's machine.

    A adds C, and adds B while C's add is held at its dial.  B knows C from its enrolment and
    is refused by C, which is then down, so B's card stays queued for C.  C comes back and its
    add ends: it tells C B's card after its dial, and presents C to B, which dials it.
    """
    c, b = daemon("c"), daemon("b")
    c_dial = Pause(mach.machine_status.__code__, partial(_of_machine_at, c.url))
    b_meet = Pause(mach._meet.__code__, partial(_of_machine_at, b.url))
    with ThreadPoolExecutor(max_workers=2) as pool, Pauses(c_dial, b_meet):
        first = pool.submit(mach.add_and_introduce, "c", c.url, PASSWORD)
        assert c_dial.paused.wait(ANSWER_SECONDS), "C was not registered"
        second = pool.submit(mach.add_and_introduce, "b", b.url, PASSWORD)
        assert b_meet.paused.wait(ANSWER_SECONDS), "B was not dialled"
        assert "not registered there" in _status_seen_by(b, c.url)
        c.stop()
        b_meet.release()
        added_b = second.result(ANSWER_SECONDS)
        assert (added_b.introduced, added_b.queued) == ([], ["c"])
        c = daemon("c", port=c.port)
        c_dial.release()
        added_c = first.result(ANSWER_SECONDS)
        assert not (c_dial.expired or b_meet.expired)

    assert _knows(c, added_b.machine.key)
    assert not mach.queued_introductions()
    assert _status_seen_by(b, c.url) == "reachable"
    # B's registration queued that introduction, not C's: C's add reports none.
    assert (added_c.introduced, added_c.queued) == ([], [])


def _presenting_to(url: str, local: dict[str, Any]) -> bool:
    """Whether ``_present`` is about to present a card to the machine at *url* alone."""
    return [machine.url for machine in local["others"]] == [url]


def test_an_add_names_back_to_its_machine_the_machines_that_took_its_card(
    daemon: Daemons,
) -> None:
    """The machines that take the card of an added machine are named to it once more.

    A adds B, held before it registers B, and adds C, held at its dial.  Both daemons go
    down: B's add fails its dial, and the card of each stays queued for the other.  Both come
    back, and C's add, let go, tells C B's card: C dials B, which refuses it, as B does not
    know C yet.  C's add then presents C to B and names B to C once more, so C dials B anew.
    """
    b, c = daemon("b"), daemon("c")
    b_register = Pause(mach._register.__code__, partial(_of_machine_at, b.url))
    c_dial = Pause(mach.machine_status.__code__, partial(_of_machine_at, c.url))
    present = Pause(mach._present.__code__, partial(_presenting_to, b.url))
    with ThreadPoolExecutor(max_workers=2) as pool, Pauses(b_register, c_dial, present):
        add_b = pool.submit(mach.add_and_introduce, "b", b.url, PASSWORD)
        assert b_register.paused.wait(ANSWER_SECONDS), "B did not enrol"
        add_c = pool.submit(mach.add_and_introduce, "c", c.url, PASSWORD)
        assert c_dial.paused.wait(ANSWER_SECONDS), "C was not registered"
        b.stop()
        c.stop()
        b_register.release()
        with pytest.raises(mach.AddedUnreachableError):
            add_b.result(ANSWER_SECONDS)
        at_c, at_b = mach.load_machines()
        queued = {at_c.key: [mach.card_of(at_b)], at_b.key: [mach.card_of(at_c)]}
        assert mach.queued_introductions() == queued
        c, b = daemon("c", port=c.port), daemon("b", port=b.port)
        c_dial.release()
        assert present.paused.wait(ANSWER_SECONDS), "C was not presented to B"
        assert _knows(c, at_b.key) and not _knows(b, at_c.key)
        assert "not registered there" in _status_seen_by(c, b.url)
        present.release()
        assert add_c.result(ANSWER_SECONDS).introduced == []
        assert not (b_register.expired or c_dial.expired or present.expired)

    assert not mach.queued_introductions()
    assert _knows(b, at_c.key)
    assert _status_seen_by(c, b.url) == "reachable"


def _change(change: str, machine: mach.Machine) -> list[tuple[Path, int]]:
    """Make the *change* that a test names, for the add of *machine* from its dial on.

    Returns:
        The paths whose mode was changed, each with the mode to give it back.
    """
    if change == "C gives its card from another address":
        card = dict(mach.card_of(machine), url=machine.url.replace("localhost", "127.0.0.1"))
        assert mach.register_cards([], sender=card) == []
        return []
    if change == "the pins are read-only":
        path, mode = machine.cert_file().parent, 0o500
    else:
        path, mode = mach.machine_home() / mach.MACHINES_FILE, 0
    restore = [(path, stat.S_IMODE(path.stat().st_mode))]
    path.chmod(mode)
    return restore


FILE_MODES = [
    posix_only("file modes"),
    pytest.mark.skipif(is_root(), reason="root reads and writes whatever the mode"),
]


@pytest.mark.parametrize("change", [
    pytest.param("the pins are read-only", marks=FILE_MODES),
    pytest.param("the registry cannot be read", marks=FILE_MODES),
    "C gives its card from another address",
])
def test_an_add_whose_entry_names_no_other_registration_ends_as_any_add(
    change: str, daemon: Daemons,
) -> None:
    """Only another registration of its name or of its key ends an add before it introduces.

    A has B, and adds C at ``localhost``.  The add is held at its dial, and from then to its
    end: the directory of the pins is read-only, so the file staged for the dial cannot be
    removed; or the registry cannot be read and is as empty; or C, as from an enrolment of
    its own, has given its card at 127.0.0.1, which took the place of the address of C's
    entry.  None of that is a machine of C's name with another key or of C's key under
    another name, and the add ends as any add: C is introduced to B, which dials it.
    """
    b, c = daemon("b"), daemon("c")
    mach.add_and_introduce("b", b.url, PASSWORD)
    address = c.url.replace("127.0.0.1", "localhost")
    dial = Pause(mach.machine_status.__code__, partial(_of_machine_at, address))
    with ThreadPoolExecutor(max_workers=1) as pool, Pauses(dial):
        add = pool.submit(mach.add_and_introduce, "c", address, PASSWORD)
        assert dial.paused.wait(ANSWER_SECONDS), "C was not registered"
        entry = mach.find_machine("c")
        assert entry is not None
        restore = _change(change, entry)
        try:
            dial.release()
            added = add.result(ANSWER_SECONDS)
        finally:
            for path, mode in restore:
                path.chmod(mode)

    assert not dial.expired
    assert (added.introduced, added.queued) == (["b"], [])
    assert dict(_machines_at("b").values())[address] == "reachable"


def test_a_machine_that_was_down_is_told_of_the_new_one_when_it_answers_again(
    daemon: Daemons,
) -> None:
    """B is down while A adds C: C's card waits in A's registry for A's next handshake with B.

    C has known B since its enrolment and dials it before B is told:
    what C holds against B from then is gone once B is told.
    """
    b = daemon("b")
    card_of_b = mach.card_of(mach.add_and_introduce("b", b.url, PASSWORD).machine)
    _ask("b", {"type": "ping"}, "pong")  # A's link to B has a socket, which B's end takes down
    b.stop()
    c = daemon("c")

    added = mach.add_and_introduce("c", c.url, PASSWORD)

    assert (added.introduced, added.queued) == ([], ["b"])
    assert mach.queued_introductions() == {card_of_b["key"]: [mach.card_of(added.machine)]}
    assert mach.added_summary(added) == (
        f"Added c: dialled at {c.url}, key {added.machine.fingerprint()}. "
        "Could not reach b: they are told the next time they answer."
    )

    daemon("b", port=b.port)  # B is back: the same home, where it listened
    # Named to C once more, B is dialled by C whatever C found while B was down.
    _ask("c", {"type": "machineIntroduce", "cards": [card_of_b]}, "machineIntroduced")
    assert _machines_at("c")["b"][1].endswith(
        "refused the link: this machine is not registered there: "
        "add that machine here again, or this one there"
    )

    _ask("b", {"type": "ping"}, "pong")
    assert mach.queued_introductions() == {}
    assert _machines_at("b")["c"] == (c.url, "reachable")
    assert _machines_at("c")["b"] == (b.url, "reachable")


@pytest.mark.parametrize(
    ("owner_there", "adder_owner"), [(OWNER_B, OWNER_A), ("", "")],
    ids=["an owner of its own", "signed in nowhere, added by a machine that is too"],
)
def test_a_machine_of_one_user_lets_in_none_of_the_users_an_add_names(
    daemon: Daemons, owner_there: str, adder_owner: str,
) -> None:
    """B serves neither of the users that the add names as its owner: both read that B refused.

    The machine is added all the same, and answers over its link.
    """
    b = daemon("b", owner=owner_there, one_user=True)

    added = mach.add_and_introduce("b", b.url, PASSWORD, [OWNER_A, GUEST], adder_owner)

    refused = [f"{OWNER_A}: {users.ONE_USER}", f"{GUEST}: {users.ONE_USER}"]
    assert (added.users, added.refused) == ([], refused)
    assert mach.added_summary(added) == (
        f"Added b: dialled at {b.url}, key {added.machine.fingerprint()}. "
        f"Not added there: {refused[0]}; {refused[1]}."
    )
    _ask("b", {"type": "ping"}, "pong")


@pytest.mark.parametrize(("login", "owner_there"), [
    (OWNER_A, OWNER_A), (OWNER_A, ""), ("", ""),
], ids=["the same owner", "signed in nowhere", "signed in nowhere, a login without an address"])
def test_a_machine_of_one_user_passes_over_the_owner_it_serves_as_its_own(
    home: Path, daemon: Daemons, login: str, owner_there: str,
) -> None:
    """A's owner is not refused where they own the machine, or where nobody does; another user is.

    A login that has no e-mail address goes by the name it was granted, ``a-box``: what A's
    daemon stamps the commands of its owner with, which B takes for its own owner's.
    """
    sign_in(home, relay=RELAY, name="a-box", email=login)
    b = daemon("b", owner=owner_there, one_user=True)
    assert users.machine_users() == [users.owner()] == [login or "a-box"]

    added = mach.add_and_introduce(
        "b", b.url, PASSWORD, [*users.machine_users(), GUEST], users.owner(),
    )

    assert (added.users, added.refused) == ([], [f"{GUEST}: {users.ONE_USER}"])


def _add_in_the_panel(name: str, address: str, password: str) -> str:
    """Add a machine as the Machines panel does; return what the user is told."""
    error, info = sidebar_panels.machine_action("add", name, address, password)
    return error or info


@pytest.mark.parametrize(
    "add", [_add_in_the_panel, machine_sea.machine_add], ids=["Machines panel", "machine agent"],
)
def test_each_way_of_adding_a_machine_sends_the_users_of_this_one(
    home: Path, daemon: Daemons, add: Callable[[str, str, str], str],
) -> None:
    """The panel and ``/machine add`` send A's owner as its user, and say who the owner is.

    B has an owner of its own and refuses the address.  C is signed in nowhere: it serves the
    owner that the request names as its own owner, and refuses nobody.
    """
    sign_in(home, relay=RELAY, name="a", email=OWNER_A)
    b, c = daemon("b", owner=OWNER_B, one_user=True), daemon("c", one_user=True)

    told_of_b, told_of_c = add("b", b.url, PASSWORD), add("c", c.url, PASSWORD)

    assert told_of_b.startswith("Added b: ")
    assert told_of_b.endswith(f" Not added there: {OWNER_A}: {users.ONE_USER}.")
    assert told_of_c.startswith("Added c: ") and "Not added there" not in told_of_c


@needs_sshd
def test_a_machine_is_added_over_ssh_through_the_inbox_of_its_daemon(
    daemon: Daemons, sshd: Sshds,
) -> None:
    """One login hands the request to the daemon; the machine is then dialled at its own address."""
    b = daemon("b")
    server = sshd(b.home)

    added = mach.add_and_introduce("far", server.login)

    machine = mach.Machine(name="far", url=b.url, ssh=server.login, key=added.machine.key)
    assert (added.machine, mach.load_machines()) == (machine, [machine])
    assert mach.added_summary(added) == (
        f"Added far: dialled at {b.url}, key {machine.fingerprint()}."
    )
    assert _ssh_clients(server.port) == []  # nothing is forwarded: the login is over
    assert _fingerprint_at("far") == machine.fingerprint() != ""


def _publish_tunnel(daemon: RemoteDaemon, url: str) -> None:
    """Name *url* as the daemon's tunnel in its URL file, as a tunnel that came up there would.

    The daemon writes the file a moment after it takes its first local
    client, which is when a test gets hold of it: what is put there
    before that is overwritten.
    """
    published = daemon.home / "remote-url.json"
    deadline = time.monotonic() + ANSWER_SECONDS
    while not published.exists():
        assert time.monotonic() < deadline, f"the daemon did not write {published}"
        time.sleep(0.05)
    urls = json.loads(published.read_text(encoding="utf-8"))
    published.write_text(json.dumps({**urls, "tunnel": url}), encoding="utf-8")


@needs_sshd
def test_a_machine_with_a_tunnel_is_dialled_at_its_tunnel_after_an_add_over_ssh(
    daemon: Daemons, sshd: Sshds, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The daemon's reply names its tunnel: that is dialled, and verified as a public address is.

    No tunnel provider runs here.  The daemon's own URL file is given the tunnel URL that a
    tunnel would have published in it, a name of the daemon itself, and this process's trust
    store is the daemon's certificate authority, as a public one vouches for a tunnel's address.
    """
    b = daemon("b")
    tunnel = f"https://localhost:{b.port}"
    _publish_tunnel(b, tunnel)
    monkeypatch.setenv("SSL_CERT_FILE", str(b.home / "tls" / "ca.pem"))

    added = mach.add_and_introduce("far", sshd(b.home).login)

    assert added.machine.url == tunnel
    assert not added.machine.cert_file().exists()  # nothing is pinned for a tunnel
    assert _fingerprint_at("far") == added.machine.fingerprint() != ""


def test_a_machine_added_again_learns_where_the_adding_machine_is_dialled_now(
    daemon: Daemons, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A's daemon got a tunnel after A added B.  A adds B again: B's one entry for A names it.

    As above, no tunnel provider runs here: the tunnel URL is a name of A's daemon itself,
    and B's trust store is the certificate authority of A's daemon.
    """
    a = daemon("a")  # "a" is the home of this process
    # B starts with the environment of this process, so this is its trust store too.
    monkeypatch.setenv("SSL_CERT_FILE", str(a.home / "tls" / "ca.pem"))
    b = daemon("b")
    there = _name_there()
    pin = b.home / mach.MACHINE_CERTS_DIR / f"{there}.pem"  # what B verifies A's daemon with
    first = mach.add_and_introduce("b", b.url, PASSWORD)
    assert _machines_at("b") == {there: (a.url, "reachable")}
    assert pin.exists()
    tunnel = f"https://localhost:{a.port}"
    _publish_tunnel(a, tunnel)

    again = mach.add_and_introduce("b", b.url, PASSWORD)

    assert _machines_at("b") == {there: (tunnel, "reachable")}
    assert not pin.exists()  # nothing is pinned for a tunnel: B's trust store verifies it
    assert mach.load_machines() == [again.machine] == [first.machine]


def test_a_machine_added_again_brings_the_certificate_its_daemon_has_now(daemon: Daemons) -> None:
    """A's daemon has another certificate at the address it had: B pins it when A adds B again."""
    a, b = daemon("a"), daemon("b")  # "a" is the home of this process
    there = _name_there()
    mach.add_and_introduce("b", b.url, PASSWORD)
    assert _machines_at("b") == {there: (a.url, "reachable")}
    a.stop()
    shutil.rmtree(a.home / "tls")  # the daemon makes its certificates anew
    daemon("a", port=a.port)

    mach.add_and_introduce("b", b.url, PASSWORD)

    assert _machines_at("b") == {there: (a.url, "reachable")}


@pytest.mark.parametrize("verified", [True, False], ids=["that answers", "that is not verified"])
def test_a_machine_added_by_its_url_is_dialled_at_the_tunnel_it_names(
    daemon: Daemons, monkeypatch: pytest.MonkeyPatch, verified: bool,
) -> None:
    """B is added by the address of its daemon and names its tunnel: that is dialled, if it answers.

    As above, the tunnel URL is a name of B's daemon itself.  It is verified as a public
    address is: with this process's trust store, which is B's certificate authority in the
    one case and knows nothing of B in the other.  The address B was added by stays then,
    with its pin, and the add says why.
    """
    b = daemon("b")
    tunnel = f"https://localhost:{b.port}"
    _publish_tunnel(b, tunnel)
    if verified:
        monkeypatch.setenv("SSL_CERT_FILE", str(b.home / "tls" / "ca.pem"))

    added = mach.add_and_introduce("b", b.url, PASSWORD)

    machine, told = added.machine, mach.added_summary(added)
    said = f"Added b: dialled at {machine.url}, key {machine.fingerprint()}."
    if verified:
        assert (machine.url, machine.cert_file().exists(), told) == (tunnel, False, said)
    else:
        assert (machine.url, machine.cert_file().exists()) == (b.url, True)
        assert re.fullmatch(
            rf"{re.escape(said)} Not dialled at its tunnel: b \({re.escape(tunnel)}\) .+\.", told,
        ), told
    assert mach.load_machines() == [machine]
    assert _fingerprint_at("b") == machine.fingerprint() != ""


def test_a_machine_without_an_address_is_told_of_a_new_one_once_it_can_be_dialled(
    daemon: Daemons,
) -> None:
    """B is registered here and gave no address: C's card waits for B, and the add says so.

    As when B added this machine while its own daemon was down.  A card that names B with an
    address then gives B's entry that address, here and on C, and B is told at its next
    handshake.
    """
    b, c = daemon("b"), daemon("c")
    known = mach.add_and_introduce("b", b.url, PASSWORD).machine
    card_of_b = mach.card_of(known)
    known.cert_file().unlink()
    mach.save_machines([mach.Machine(name="b", key=known.key)])

    added = mach.add_and_introduce("c", c.url, PASSWORD)

    assert (added.introduced, added.queued) == ([], ["b"])
    assert mach.queued_introductions() == {known.key: [mach.card_of(added.machine)]}
    assert mach.added_summary(added).endswith(
        " Could not reach b: they are told the next time they answer."
    )

    assert mach.register_cards([card_of_b]) == []
    assert mach.find_machine("b") == known
    _ask("b", {"type": "ping"}, "pong")
    assert mach.queued_introductions() == {}
    assert _machines_at("b").get("c") == (c.url, "reachable")
    assert _machines_at("c").get("b") == (b.url, "reachable")


def test_an_entry_of_an_older_version_meets_the_other_machines_at_its_first_use(
    daemon: Daemons,
) -> None:
    """B's entry has a password and no key, C was added: B's first dial enrols B, and both meet."""
    b, c = daemon("b"), daemon("c")
    mach.add_and_introduce("c", c.url, PASSWORD)
    old = mach.Machine(name="b", url=b.url, password=PASSWORD)
    old.cert_file().write_text(mach.pin_certificate(b.url), encoding="utf-8")
    mach.save_machines([*mach.load_machines(), old])

    assert mach.machine_status(old) == "reachable"

    assert mach.queued_introductions() == {}
    assert _machines_at("b").get("c") == (c.url, "reachable")
    assert _machines_at("c").get("b") == (b.url, "reachable")


@posix_only("daemon B is frozen with SIGSTOP")
def test_the_pin_of_a_name_given_to_another_machine_outlives_the_removal_of_the_first(
    daemon: Daemons,
) -> None:
    """B is removed while it does not answer; C gets its name meanwhile, and keeps its own pin.

    The removal says that B could not be told, and what is left to do.
    """
    b, c = daemon("b"), daemon("c")
    mach.add_and_introduce("box", b.url, PASSWORD)
    os.kill(b.pid, signal.SIGSTOP)  # B is asked to forget this machine, and looks at nothing
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            removal = pool.submit(mach.remove_and_tell, "box")
            deadline = time.monotonic() + ANSWER_SECONDS
            while mach.load_machines():
                assert time.monotonic() < deadline, "the entry was not removed"
                time.sleep(0.01)
            added = mach.add_and_introduce("box", c.url, PASSWORD)
            untold = removal.result()
    finally:
        os.kill(b.pid, signal.SIGCONT)

    assert added.machine.cert_file().exists()
    assert _ask("box", {"type": "ping"}, "pong")["type"] == "pong"
    assert untold and mach.removed_summary("box", untold) == (
        f"Removed machine 'box' from this machine only. It could not be told ({untold}), so "
        "it still has this machine registered: remove this machine there as well."
    )


@needs_sshd
def test_a_machine_that_cannot_be_dialled_is_added_and_the_user_is_sent_to_its_tunnel(
    daemon: Daemons, sshd: Sshds,
) -> None:
    """The login works, the daemon listens where this machine cannot dial it: the add says so."""
    addresses = sorted(_get_local_ips())
    if not addresses:
        pytest.skip("this host has no LAN address")
    b = daemon("b")  # listens on 127.0.0.1 alone
    server = sshd(b.home, host=addresses[0])

    told = _refusal("far", server.login)

    url = f"https://{addresses[0]}:{b.port}"
    [machine] = mach.load_machines()
    assert machine == mach.Machine(name="far", url=url, ssh=server.login, key=machine.key)
    assert re.fullmatch(
        "far is added, but its daemon answered the enrolment and cannot be dialled at "
        rf"{re.escape(url)} \(.+\)\. Turn on a tunnel on that machine \(in its Settings\) and "
        rf"add it again\. Added far: dialled at {re.escape(url)}, key {machine.fingerprint()}\.",
        told,
    ), told


def _killed(daemon: RemoteDaemon, monkeypatch: pytest.MonkeyPatch) -> None:
    """The daemon was killed: the endpoint file it left behind names a process that is gone."""
    daemon.stop()
    assert (daemon.home / mach.LOCAL_ENDPOINT_FILE).exists()


def _without_inbox(daemon: RemoteDaemon, monkeypatch: pytest.MonkeyPatch) -> None:
    """The home of the running daemon has no inbox, as that of an older version's daemon."""
    (daemon.home / machine_inbox.INBOX_DIR).rmdir()


def _deaf(daemon: RemoteDaemon, monkeypatch: pytest.MonkeyPatch) -> None:
    """The daemon is alive and looks at nothing; the login waits a second for it, not twenty."""
    os.kill(daemon.pid, signal.SIGSTOP)
    monkeypatch.setattr(machine_inbox, "WAIT_SECONDS", 1)


def _open_to_others(daemon: RemoteDaemon, monkeypatch: pytest.MonkeyPatch) -> None:
    """The inbox of the running daemon has become a directory that other accounts can enter."""
    _inbox(daemon).chmod(0o755)


def _linked_elsewhere(daemon: RemoteDaemon, monkeypatch: pytest.MonkeyPatch) -> None:
    """A link to a directory outside the home has taken the place of the running daemon's inbox."""
    inbox = _inbox(daemon)
    elsewhere = daemon.home.parent / "elsewhere"
    elsewhere.mkdir(mode=0o700)
    inbox.rmdir()
    inbox.symlink_to(elsewhere, target_is_directory=True)


NOT_PRIVATE = (
    "cannot hand the request to the Sorcar daemon on {ssh}: "
    "its inbox for machines is not a private directory of this account"
)
"""What the user reads when the inbox a login found is not the daemon's own, closed to others."""


@needs_sshd
@pytest.mark.parametrize(("arrange", "told"), [
    (
        _killed,
        "no Sorcar daemon is running on {ssh} (cannot find its sorcar-local.json): "
        "no {home}/.*/sorcar-local.json",
    ),
    (_without_inbox, NO_INBOX),
    (
        _deaf,
        "the Sorcar daemon on {ssh} did not answer: it is not running, or it is older than "
        "machine links over a tunnel: update it",
    ),
    (_open_to_others, NOT_PRIVATE),
    (_linked_elsewhere, NOT_PRIVATE),
], ids=[
    "no daemon runs there", "a daemon without an inbox", "a daemon that does not answer",
    "an inbox others can enter", "a link for an inbox",
])
def test_an_add_over_ssh_that_the_daemon_does_not_answer_says_why_and_registers_nothing(
    daemon: Daemons, sshd: Sshds, monkeypatch: pytest.MonkeyPatch,
    arrange: Callable[[RemoteDaemon, pytest.MonkeyPatch], None], told: str,
) -> None:
    """The login works and finds no daemon that takes the request: the user is told which it is."""
    b = daemon("b")
    server = sshd(b.home)
    arrange(b, monkeypatch)

    assert _refusal("far", server.login) == told.format(ssh=server.login, home=b.home)
    assert mach.load_machines() == []
    # The login left nothing behind for a daemon to carry out later.
    assert list(b.home.glob(f"{machine_inbox.INBOX_DIR}/*")) == []


@needs_sshd
def test_a_daemon_whose_home_cannot_have_an_inbox_is_added_by_its_url_alone(
    tmp_path: Path, daemon: Daemons, sshd: Sshds,
) -> None:
    """A file is where the inbox would be: the daemon says so in its log and runs without one."""
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / machine_inbox.INBOX_DIR).touch()
    b = daemon("b")
    server = sshd(b.home)

    assert _refusal("far", server.login) == NO_INBOX.format(ssh=server.login)
    _logged(b, "This daemon has no inbox for machines")
    assert mach.load_machines() == []

    added = mach.add_and_introduce("far", b.url, PASSWORD)

    assert mach.load_machines() == [added.machine]
    assert _fingerprint_at("far") == added.machine.fingerprint() != ""


def _answer(inbox: Path, reply: str) -> None:
    """Answer the next request that a login leaves in *inbox* with the text *reply*.

    What the daemon of the home would do, were it looking: the reply is written whole, under
    the id of the request, for this account alone.
    """
    deadline = time.monotonic() + ANSWER_SECONDS
    while not (waiting := list(inbox.glob("*.request"))):
        assert time.monotonic() < deadline, "no login left a request"
        time.sleep(0.01)
    atomic_write_text(waiting[0].with_suffix(".reply"), reply, mode=0o600)


@needs_sshd
@pytest.mark.parametrize(("reply", "told"), [
    ("come back later", NOT_A_DAEMON),
    ("[1, 2]", NOT_A_DAEMON),
    ('{"card": CARD, "port": "x"}', NOT_A_DAEMON),
    ('{"card": CARD, "tunnel": "", "port": 65536}', NOT_A_DAEMON),
    (
        '{"card": CARD, "tunnel": "", "port": 0}',
        "{ssh} did not say where its Sorcar daemon is dialled",
    ),
], ids=[
    "no json", "no object", "a port that is no number", "a port that no daemon listens on",
    "neither a tunnel nor a port",
])
def test_an_add_over_ssh_that_is_answered_with_no_reply_of_a_daemon_registers_nothing(
    daemon: Daemons, sshd: Sshds, reply: str, told: str,
) -> None:
    """The login brings back what no daemon answers an enrolment with: the user is told so.

    The daemon of the home is alive and looks at nothing from the moment it is stopped;
    this test answers its inbox in its stead.  ``CARD`` stands for a card that is
    well-formed: this machine's own.
    """
    b = daemon("b")
    server = sshd(b.home)
    inbox = _inbox(b)
    os.kill(b.pid, signal.SIGSTOP)
    with ThreadPoolExecutor(max_workers=1) as pool:
        answered = pool.submit(_answer, inbox, reply.replace("CARD", json.dumps(mach.own_card())))

        assert _refusal("far", server.login) == told.format(ssh=server.login)
        answered.result()
    assert mach.load_machines() == []


def test_a_damaged_endpoint_file_names_no_port_and_no_certificate(home: Path) -> None:
    """The endpoint file of this machine's daemon is damaged: the machine names neither.

    The URL in it holds a port that no URL has, and the certificate that it names is gone.
    The two are what a daemon tells a machine that adds it over ssh (the last case above is
    what the user then reads): the daemon says less, where an error would leave the login
    without its reply.  No daemon runs in this home: one that runs cannot be made to hold
    such a file for sure.
    """
    endpoint = LocalEndpoint(
        url="wss://127.0.0.1:99999/ws", token="local", ca=str(home / "gone.pem"), pid=os.getpid(),
    )
    write_endpoint(default_endpoint_path(), endpoint)

    assert read_endpoint() == endpoint  # the file is read: what it names is what is unusable
    assert mach.own_address() == {"tunnel": "", "direct": "", "port": 0, "cert": ""}


def _publish(endpoint: LocalEndpoint, direct: str) -> None:
    """Publish the URL *direct* and *endpoint* as this machine's daemon does."""
    _save_url_file(remote_url_file(), "http://localhost:4433", direct_url=direct)
    write_endpoint(default_endpoint_path(), endpoint)


def _publish_until(stop: threading.Event, endpoint: LocalEndpoint, direct: str) -> int:
    """Publish (:func:`_publish`) again and again until *stop* is set; return how many times."""
    times = 0
    while not stop.is_set():
        _publish(endpoint, direct)
        times += 1
    return times


def test_an_address_read_while_the_daemon_publishes_it_again_is_whole(home: Path) -> None:
    """This machine's daemon rewrites its two files while its address is read: all of it is read.

    The daemon publishes its URLs and its endpoint with an atomic replace, the URLs again
    whenever one changes (a moment after it starts, for one).  On Windows a name cannot be
    opened while it is being replaced.  The readers took that for a missing file, so the
    card of an add made at that moment named no address, or no certificate, and the machine
    that got the card kept the certificate it had pinned (it then refused the handshake of
    a daemon started again with new certificates).
    """
    certificate = home / "ca.pem"
    certificate.write_text("PEM", encoding="utf-8")
    endpoint = LocalEndpoint(
        url="wss://127.0.0.1:4433/ws", token="local", ca=str(certificate), pid=os.getpid(),
    )
    direct = "https://10.0.0.1:4433"
    whole = {"tunnel": "", "direct": direct, "port": 4433, "cert": "PEM"}
    _publish(endpoint, direct)
    stop = threading.Event()
    with ThreadPoolExecutor(1) as pool:
        publishing = pool.submit(_publish_until, stop, endpoint, direct)
        try:
            read = [mach.own_address() for _ in range(500)]
        finally:
            stop.set()
        published = publishing.result()

    assert [address for address in read if address != whole] == []
    assert published > 1  # it was published again while it was read


@needs_sshd
@pytest.mark.skipif(is_root(), reason="root writes into a directory that is read-only")
def test_an_add_over_ssh_that_cannot_leave_its_request_says_so(
    daemon: Daemons, sshd: Sshds,
) -> None:
    """The login may not write into the daemon's inbox: the user reads the shell's reason."""
    b = daemon("b")
    machine_inbox.inbox(b.home).chmod(0o500)  # made here when the daemon has not yet
    server = sshd(b.home)

    told = _refusal("far", server.login)

    assert told.startswith(f"cannot hand the request to the Sorcar daemon on {server.login}: ")
    assert mach.load_machines() == []


def test_an_add_over_ssh_from_a_machine_without_ssh_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No ``ssh`` among this machine's programs: the add ends before anything is dialled."""
    monkeypatch.setenv("PATH", str(tmp_path))

    told = _refusal("far", "somebody@127.0.0.1")

    assert told.startswith("ssh is not installed on this machine: ")
    assert mach.load_machines() == []


@needs_sshd
def test_an_add_over_ssh_whose_login_fails_says_what_ssh_said(tmp_path: Path, sshd: Sshds) -> None:
    """The account does not let this machine in: ssh's own last line is what the user reads."""
    server = sshd(tmp_path / "nobody")
    address = f"stranger@127.0.0.1:{server.port}"

    told = _refusal("far", address)

    assert re.fullmatch(rf"ssh {re.escape(address)} failed: .*Permission denied.*", told), told
    assert mach.load_machines() == []


@needs_sshd
def test_a_login_that_outlasts_its_time_is_killed() -> None:
    """The login of an add is given so many seconds, the daemon's answer included, and no more."""
    with socket.socket() as silent:  # a host that takes the connection and never says a word
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        port = silent.getsockname()[1]
        address = f"somebody@127.0.0.1:{port}"
        with ThreadPoolExecutor(max_workers=1) as pool:
            login = pool.submit(mach._enrol_over_ssh, address, mach.enrol_request(), 2.0)
            while not _ssh_clients(port):
                assert not login.done(), "the login ended before its ssh was seen"
                time.sleep(0.05)
            with pytest.raises(mach.MachineError) as failed:
                login.result()

    assert str(failed.value) == f"ssh {address} did not answer in time"
    assert _ssh_clients(port) == []


# Not covered below: a file that is gone from the inbox by the time ``take_requests`` asks
# how old it is, which the daemon passes over.  The file was listed a moment before, so a
# login would have to give up and delete its request between the two, and a test cannot
# place a login there without putting something of its own in the place of the daemon's look.


def _link(inbox: Path, request: bytes) -> None:
    """A link to a well-formed request that is kept outside the inbox."""
    kept = inbox.parent / "kept-elsewhere.json"
    kept.write_bytes(request)
    (inbox / f"{ODD}.request").symlink_to(kept)


def _too_large(inbox: Path, request: bytes) -> None:
    """A well-formed request, followed by more white space than a daemon reads."""
    _drop(inbox, ODD, request + b" " * machine_inbox.REQUEST_MAX_BYTES)


def _cut_short(inbox: Path, request: bytes) -> None:
    """A request without its last character: no JSON."""
    _drop(inbox, ODD, request[:-1])


def _directory(inbox: Path, request: bytes) -> None:
    """A directory with the name of a request."""
    (inbox / f"{ODD}.request").mkdir()


def _pipe(inbox: Path, request: bytes) -> None:
    """A named pipe with the name of a request, which nobody writes to."""
    os.mkfifo(inbox / f"{ODD}.request")


@posix_only("links, named pipes and file modes in the inbox")
@pytest.mark.parametrize(
    "leave", [_link, _too_large, _cut_short, _directory, _pipe],
    ids=["symlink", "too large", "no json", "directory", "fifo"],
)
def test_what_is_no_request_in_the_inbox_is_refused_and_swept(
    daemon: Daemons, leave: Callable[[Path, bytes], None],
) -> None:
    """The daemon answers it with an error, removes it, and answers the request left with it."""
    b = daemon("b")
    inbox = b.home / machine_inbox.INBOX_DIR
    request = json.dumps(mach.enrol_request()).encode()
    leave(inbox, request)
    _drop(inbox, GOOD, request)

    (odd_mode, odd), (good_mode, good) = _replies(inbox, ODD, GOOD)

    assert (odd_mode, odd) == (0o600, NO_REQUEST)
    assert (good_mode, good["card"]["url"]) == (0o600, b.url)
    assert sorted(entry.name for entry in inbox.iterdir()) == [f"{ODD}.reply", f"{GOOD}.reply"]


def test_a_request_whose_login_is_long_gone_is_deleted_unanswered(daemon: Daemons) -> None:
    """A request older than the time a login waits is swept from the inbox, not carried out."""
    b = daemon("b")
    inbox = b.home / machine_inbox.INBOX_DIR
    request = json.dumps(mach.enrol_request()).encode()
    _drop(inbox, ODD, request, written=time.time() - machine_inbox.STALE_SECONDS - 60)
    _drop(inbox, GOOD, request)

    _replies(inbox, GOOD)

    assert [entry.name for entry in inbox.iterdir()] == [f"{GOOD}.reply"]


def test_what_cannot_be_removed_from_the_inbox_is_not_answered_at_every_look(
    daemon: Daemons,
) -> None:
    """A directory with a request's name that is not empty stays there, and stays unanswered."""
    b = daemon("b")
    inbox = b.home / machine_inbox.INBOX_DIR
    (inbox / f"{ODD}.request" / "kept").mkdir(parents=True)
    _drop(inbox, GOOD, json.dumps(mach.enrol_request()).encode())

    _replies(inbox, GOOD)

    # Were the directory taken, it would be answered first: it is the older of the two.
    assert sorted(entry.name for entry in inbox.iterdir()) == [f"{ODD}.request", f"{GOOD}.reply"]


@posix_only("file modes and links")
@pytest.mark.parametrize(
    "spoil", [_open_to_others, _linked_elsewhere],
    ids=["an inbox others can enter", "a link for an inbox"],
)
def test_a_daemon_closes_its_inbox_to_others_and_looks_into_none_that_is_not_its_own(
    tmp_path: Path, daemon: Daemons, monkeypatch: pytest.MonkeyPatch,
    spoil: Callable[[RemoteDaemon, pytest.MonkeyPatch], None],
) -> None:
    """The inbox is this account's alone: made so at the start, and left alone when it is not.

    The home has an inbox that other accounts can enter before the daemon starts: the daemon
    closes it.  Once it is no private directory of the home any more, the daemon neither
    answers a request there nor sweeps what is old.
    """
    inbox = tmp_path / "b" / machine_inbox.INBOX_DIR
    inbox.mkdir(parents=True)
    inbox.chmod(0o755)  # whatever the umask of the test run
    b = daemon("b")
    request = json.dumps(mach.enrol_request()).encode()
    _drop(inbox, GOOD, request)
    _replies(inbox, GOOD)
    assert stat.S_IMODE(inbox.stat().st_mode) == 0o700
    (inbox / f"{GOOD}.reply").unlink()

    spoil(b, monkeypatch)
    _drop(inbox, ODD, request)
    _drop(inbox, GOOD, request, written=time.time() - machine_inbox.STALE_SECONDS - 60)
    time.sleep(2 * MACHINE_INBOX_POLL)  # the daemon looks at least once meanwhile

    assert sorted(entry.name for entry in inbox.iterdir()) == [f"{ODD}.request", f"{GOOD}.request"]


def test_an_inbox_that_was_gone_for_a_while_is_answered_again_once_it_is_back(
    daemon: Daemons,
) -> None:
    """A look into an inbox that is gone finds nothing, which is no failure for the daemon's log."""
    b = daemon("b")
    inbox = _inbox(b)
    request = json.dumps(mach.enrol_request()).encode()
    # The inbox goes when the daemon looks into it, which an answer shows.  One that goes
    # while the daemon still makes it is none the daemon has: it says so, and looks no more.
    _drop(inbox, ODD, request)
    _replies(inbox, ODD)
    (inbox / f"{ODD}.reply").unlink()
    inbox.rmdir()
    time.sleep(2 * MACHINE_INBOX_POLL)  # the daemon looks at least once meanwhile
    inbox.mkdir(mode=0o700)
    _drop(inbox, GOOD, request)

    [(_, good)] = _replies(inbox, GOOD)

    assert good["card"]["url"] == b.url
    assert CANNOT_ANSWER not in _log(b)


@pytest.mark.parametrize("later", [True, False], ids=["a later look", "the same look"])
def test_a_reply_that_cannot_be_written_costs_no_other_request_its_answer(
    daemon: Daemons, later: bool,
) -> None:
    """Where the reply to a request belongs is a directory that is not empty: the daemon logs it.

    The other request is answered all the same, whether the daemon finds it at a later look
    or takes it at the same one, after the request that it cannot answer.
    """
    b = daemon("b")
    inbox = _inbox(b)
    request = json.dumps(mach.enrol_request()).encode()
    (inbox / f"{ODD}.reply" / "kept").mkdir(parents=True)
    _drop(inbox, ODD, request, written=time.time() - 60)  # the older of the two: answered first
    if later:
        _logged(b, CANNOT_ANSWER)
    _drop(inbox, GOOD, request)

    [(_, good)] = _replies(inbox, GOOD)

    _logged(b, CANNOT_ANSWER)
    assert good["card"]["url"] == b.url
    assert sorted(entry.name for entry in inbox.iterdir()) == [f"{ODD}.reply", f"{GOOD}.reply"]


@needs_sshd
def test_an_entry_of_an_older_version_enrols_over_ssh_at_its_first_use(
    home: Path, daemon: Daemons, sshd: Sshds,
) -> None:
    """An entry with an ssh login and no key gets its key and the daemon's address at first use."""
    b = daemon("b")
    server = sshd(b.home)
    old = {"name": "old", "url": "https://127.0.0.1:8787", "ssh": server.login}
    (home / mach.MACHINES_FILE).write_text(json.dumps({"machines": [old]}), encoding="utf-8")

    fingerprint = _fingerprint_at("old")

    [entry] = mach.load_machines()
    assert entry == mach.Machine(name="old", url=b.url, ssh=server.login, key=entry.key)
    assert entry.fingerprint() == fingerprint != ""
    assert _ssh_clients(server.port) == []


@needs_sshd
def test_a_machine_added_over_ssh_joins_the_mesh_and_answers_for_the_users(
    home: Path, daemon: Daemons, sshd: Sshds,
) -> None:
    """A adds B by password and C over ssh: C dials B, B dials C, and C refuses A's owner.

    B and C are machines of one account: the list of a machine has, for its owner, the
    machines that let that owner sign in.
    """
    sign_in(home, relay=RELAY, name="a", email=OWNER_A)
    b, c = daemon("b", owner=OWNER_C), daemon("c", owner=OWNER_C, one_user=True)
    mach.add_and_introduce("b", b.url, PASSWORD)

    added = mach.add_and_introduce(
        "c", sshd(c.home).login, users=users.machine_users(), owner=users.owner(),
    )

    assert (added.introduced, added.queued) == (["b"], [])
    assert (added.users, added.refused) == ([], [f"{OWNER_A}: {users.ONE_USER}"])
    assert _machines_at("c")["b"] == (b.url, "reachable")
    assert _machines_at("b")["c"] == (c.url, "reachable")


@needs_sshd
def test_a_daemon_without_a_password_refuses_another_host_once_no_machine_is_registered_there(
    daemon: Daemons, sshd: Sshds,
) -> None:
    """B has no remote password: it takes the link of a machine that it knows, and nothing else.

    B is dialled at the LAN address of this host, as another host dials it.  Added over ssh,
    this machine is registered there, and B takes its link.  B's user then removes it in the
    Machines panel of B.  Once B has read its registry, it refuses the connection itself,
    before any handshake: what it does to every other host while it has no password.
    """
    addresses = sorted(_get_local_ips())
    if not addresses:
        pytest.skip("this host has no LAN address")
    b = daemon("b", password="", host="0.0.0.0")
    server = sshd(b.home, host=addresses[0])
    added = mach.add_and_introduce("far", server.login)
    assert added.machine.url == f"https://{addresses[0]}:{b.port}"
    [here] = _machines_at("far")  # B answers this machine, which it knows under that name

    with _page(b) as page:
        page.send(json.dumps({"type": "machineAction", "action": "remove", "name": here}))
        assert [] in _machines_pushed(page)

    with pytest.raises(mach.MachineError) as refused:
        _ask("far", {"type": "ping"}, "pong")
    assert re.fullmatch(
        rf"far \(ssh {re.escape(server.login)}\) refused the connection: .*\b403\b.*",
        str(refused.value),
    ), refused.value


@pytest.mark.parametrize("head", [
    "GET //[ HTTP/1.1\r\nHost: b\r\n",
    "GET /ws HTTP/1.1\r\nHost: b\r\nUpgrade: websocket\r\nUpgrade: websocket\r\n",
], ids=["a target that is no URL", "an Upgrade header twice"])
def test_a_daemon_without_a_password_refuses_what_cannot_be_a_link_of_another_host(
    head: str, daemon: Daemons,
) -> None:
    """Such a request is refused as every other one of another host is: 403, no error of B's.

    B has no remote password and is dialled at the LAN address of this host, as another host
    dials it.
    """
    addresses = sorted(_get_local_ips())
    if not addresses:
        pytest.skip("this host has no LAN address")
    b = daemon("b", password="", host="0.0.0.0")
    unverified = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    unverified.check_hostname = False
    unverified.verify_mode = ssl.CERT_NONE
    with socket.create_connection((addresses[0], b.port), timeout=10.0) as raw:
        with unverified.wrap_socket(raw) as tls:
            tls.sendall(f"{head}\r\n".encode())
            with tls.makefile("rb") as answer:
                status = answer.readline()
    assert status.startswith(b"HTTP/1.1 403"), status
