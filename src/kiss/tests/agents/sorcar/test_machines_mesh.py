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

The tests whose adds run at the same time, or beside a removal, are
probes of :mod:`kiss.tests.agents.sorcar.mesh_add_probes`: each runs in
a child process, which is machine A in a home of its own and starts the
daemons it adds (:func:`_probe`).  What else a test runs beside its own
thread is started on a daemon thread (``mesh_add_probes._start``), its
outcome asked for with a bound.  It takes no lock of the registry, but
for the add of
``test_a_card_taken_while_the_registry_is_busy_is_told_again_harmlessly``,
whose machines are signed in to accounts, which a probe's are not.

An add names the users of the adding machine.  A machine has one user,
its owner, and lets none of them in: the daemons of the tests of that
are started as the daemon of such a machine (``one_user``), whatever
else the installation holds.

Not covered: a request file in a daemon's inbox that belongs to another
account, which :func:`kiss.agents.sorcar.machine_inbox.take_request`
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
from concurrent.futures import wait
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from types import CodeType
from typing import Any

import pytest
from websockets.sync.connection import Connection

from kiss.agents.seas.machine import machine_sea
from kiss.agents.sorcar import machine_channel, machine_inbox
from kiss.agents.sorcar import machines as mach
from kiss.agents.sorcar.local_endpoint import (
    LocalEndpoint,
    default_endpoint_path,
    read_endpoint,
    write_endpoint,
)
from kiss.core import pqc, tls_certs
from kiss.core.config import remote_url_file
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.utils import atomic_write_text
from kiss.server import sidebar_panels, users
from kiss.server.web_server import MACHINE_INBOX_POLL, _get_local_ips, _save_url_file
from kiss.tests.agents.sorcar import mesh_add_probes
from kiss.tests.agents.sorcar.mesh_add_probes import (
    ANSWER_SECONDS,
    PASSWORD,
    _ask,
    _dial_of_c,
    _events,
    _machines_at,
    _page,
    _start,
    _status_seen_by,
)
from kiss.tests.agents.sorcar.mesh_add_probes import _knows as _knows  # for the private suite
from kiss.tests.conftest import find_free_port, is_root, posix_only, wait_for
from kiss.tests.lock_injection import run_in_child
from kiss.tests.remote_daemon import _STDERR_FILE, RemoteDaemon, start_remote_daemon
from kiss.tests.server.conftest import sign_in
from kiss.tests.server.pause import Pause
from kiss.tests.ssh_server import SSHD, SshServer, start_sshd

needs_sshd = pytest.mark.skipif(not SSHD, reason="no sshd on this host")

RELAY = "https://127.0.0.1:1"
"""The tunnel server the machines are signed in to.  Nothing dials it: who a home is signed in
as is read from the login saved in the home."""
OWNER_A, OWNER_B, OWNER_C = "owner-a@example.com", "owner-b@example.com", "owner-c@example.com"
GUEST = "guest@example.com"
PROBE_SECONDS = 300.0
"""How long a probe of :mod:`mesh_add_probes` may run, the starts of its daemons included."""
OWNERS = {"user": "", "isOwner": True}
"""How A's daemon names its owner, who is signed in nowhere, in a command it sends for them: a
machine that is signed in nowhere as well carries that out as its own owner's.  A command that
names no user is nobody's: a machine answers its ``ping`` and refuses what else it asks."""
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
        port: The port to listen on (a daemon started again listens where it did); 0 for
            a leased one below the ephemeral range (:func:`find_free_port`), which neither
            another daemon started meanwhile nor an outgoing connection is handed while
            this daemon is down.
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
    daemon = start_remote_daemon(
        home, password=password, port=port or find_free_port(), host=host, env=env,
    )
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


def _name_there() -> str:
    """Return the name that this machine has on the other machines here.

    Every machine of these tests runs on this host and goes by its name.  A machine registers
    another one of that name under a variant of it: under the name itself, it would take the
    other machine for itself.
    """
    return f"{mach.local_machine_name()}-2"


def _fingerprint_at(name: str) -> str:
    """Ask the machine *name* for the fingerprint of its own key, as its Machines panel shows it."""
    own = _ask(name, {"type": "getMachines", **OWNERS}, "machines")["machines"][0]
    assert own["local"]
    return str(own["fingerprint"])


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
    assert wait_for(inbox.is_dir, ANSWER_SECONDS), f"the daemon did not make {inbox}"
    return inbox


def _log(daemon: RemoteDaemon) -> str:
    """Return what the daemon has written to its log so far."""
    return (daemon.home / _STDERR_FILE).read_text(encoding="utf-8", errors="replace")


def _logged(daemon: RemoteDaemon, text: str) -> None:
    """Wait until the daemon has written *text* to its log."""
    logged = wait_for(lambda: text in _log(daemon), ANSWER_SECONDS)
    assert logged, f"the daemon did not log {text!r}"


def _ssh_clients(port: int) -> list[str]:
    """Return the command line of every ``ssh`` that is logged in, or logging in, at *port*."""
    listed = subprocess.run(
        ["ps", "-eo", "args="], capture_output=True, text=True, errors="replace", check=True,
        timeout=ANSWER_SECONDS,
    )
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
    answered = wait_for(lambda: all(file.exists() for file in files), machine_inbox.WAIT_SECONDS)
    missing = [file.name for file in files if not file.exists()]
    assert answered, f"the daemon left {missing} unanswered"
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


def _act_at(daemon: RemoteDaemon, action: str, name: str, **fields: str) -> str:
    """Do the ``machineAction`` *action* on the machine *name* on the daemon's own page.

    Returns:
        What the page is told that the action did; empty when it is told nothing more.
    """
    with _page(daemon) as page:
        page.send(json.dumps({"type": "machineAction", "action": action, "name": name, **fields}))
        done = next(event for event in _events(page, "machines") if event["action"] == action)
    assert not done["error"], done
    return str(done.get("info") or "")


def _add_at(daemon: RemoteDaemon, name: str, other: RemoteDaemon) -> str:
    """Add the machine *other* as *name* on the daemon's own page; return what the page is told."""
    return _act_at(daemon, "add", name, address=other.url, machinePassword=PASSWORD)


def _reached_from(name: str) -> dict[str, str]:
    """Ask the machine *name* how each machine registered on it answers it, by its address."""
    return dict(_machines_at(name).values())


def _reaches(name: str, urls: set[str]) -> bool:
    """Whether the machines registered on the machine *name* are those at *urls*, and answer it."""
    return _reached_from(name) == dict.fromkeys(urls, "reachable")


def _queues_nothing(daemon: RemoteDaemon) -> bool:
    """Whether the registry in the daemon's home queues no card for any of its machines."""
    try:
        registry = json.loads((daemon.home / mach.MACHINES_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):  # the daemon is writing it
        return False
    return not registry.get("introductions")


def _spreads(local: dict[str, Any]) -> bool:
    """Whether ``_send_cards`` is about to ask a machine to tell the cards to its machines."""
    return bool(local["spread"])


def _registers_theirs(local: dict[str, Any]) -> bool:
    """Whether ``register_cards`` is about to register the machines of a machine that was added."""
    return not local["tell"]


def _told_at_last(daemon: RemoteDaemon, key: str) -> bool:
    """Dial the machines that A owes cards once more; whether the daemon's registry holds *key*."""
    mach.tell_owed()
    return _knows(daemon, key)


@pytest.mark.parametrize(
    "over_ssh", [False, pytest.param(True, marks=needs_sshd)], ids=["by password", "over ssh"],
)
def test_adding_a_machine_adds_its_machines_here_and_this_machine_there(
    daemon: Daemons, sshd: Sshds, over_ssh: bool,
) -> None:
    """A has D and B has C: A adds B, and each machine of one side has every one of the other.

    B's reply names C.  A registers C, asks B to tell C the cards of A and of D, which B does
    once it has answered, and names C to D.  A machine that dialled one of the other side
    before that one was told is dialled anew a moment later: all of them reach each other.
    """
    a, b, c, d = daemon("a"), daemon("b"), daemon("c"), daemon("d")
    of_d = mach.add_and_introduce("d", d.url, PASSWORD).machine
    assert "Added c:" in _add_at(b, "c", c)

    address = sshd(b.home).login if over_ssh else b.url
    added = mach.add_and_introduce("b", address, "" if over_ssh else PASSWORD)

    assert (added.introduced, added.queued, added.mesh, added.mesh_error) == (["d"], [], ["c"], "")
    assert mach.added_summary(added) == (
        f"Added b: dialled at {b.url}, key {added.machine.fingerprint()}. Introduced to d. "
        "Also added the machines registered there: c."
    )
    assert [(m.name, m.url) for m in mach.load_machines()] == [
        ("d", d.url), ("b", b.url), ("c", c.url),
    ]
    assert wait_for(partial(_knows, c, mach.own_card()["key"]), ANSWER_SECONDS)
    assert wait_for(partial(_knows, c, of_d.key), ANSWER_SECONDS)
    everyone = {a.url, b.url, c.url, d.url}
    for name, machine in (("b", b), ("c", c), ("d", d)):
        reached = wait_for(partial(_reaches, name, everyone - {machine.url}), ANSWER_SECONDS)
        assert reached, (name, _reached_from(name))
    assert mach.queued_introductions() == {}
    assert wait_for(partial(_queues_nothing, b), ANSWER_SECONDS), "B queues cards that C took"


def test_machines_that_find_no_room_here_are_added_by_adding_their_machine_again(
    daemon: Daemons, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A has room for one machine and adds B, which has C: B is added alone, then with C.

    A registers the machines of B before it asks B to tell them: without room for C it asks
    nothing, and C does not hear of A.  B's reply names C each time, so the second add, with
    room for C, ends what the first one began.  A's daemon does not run: nobody registers C
    for A meanwhile.
    """
    b, c = daemon("b"), daemon("c")
    assert "Added c:" in _add_at(b, "c", c)
    monkeypatch.setattr(mach, "MAX_MACHINES", 1)

    alone = mach.add_and_introduce("b", b.url, PASSWORD)

    full = "the machine registry is full (1 machines): remove a machine that is no longer used"
    assert (alone.mesh, alone.mesh_error) == ([], full)
    assert mach.added_summary(alone) == (
        f"Added b: dialled at {b.url}, key {alone.machine.fingerprint()}. Its machines and the "
        f"machines registered here were not all introduced to each other: {full}. "
        "Add b again to finish."
    )
    assert [m.name for m in mach.load_machines()] == ["b"]
    assert not _knows(c, mach.own_card()["key"])
    monkeypatch.setattr(mach, "MAX_MACHINES", 2)

    again = mach.add_and_introduce("b", b.url, PASSWORD)

    assert (again.mesh, again.mesh_error) == (["c"], "")
    assert wait_for(partial(_knows, c, mach.own_card()["key"]), ANSWER_SECONDS)
    assert _reached_from("c")[b.url] == "reachable"


def test_a_machine_that_stops_before_it_tells_its_machines_tells_them_when_added_again(
    daemon: Daemons,
) -> None:
    """B, which has C, stops before A asks it to tell C: C hears of A and D once B is added again.

    A has registered C by then, and tells D about it.  B does not answer: C is told about
    neither A nor D, and the user is told to add B again.  B, started again, names its
    machines once more, A asks it once more, and it tells C.
    """
    b, c, d = daemon("b"), daemon("c"), daemon("d")
    of_d = mach.add_and_introduce("d", d.url, PASSWORD).machine
    assert "Added c:" in _add_at(b, "c", c)
    with Pause(mach._send_cards.__code__, _spreads) as held:
        add = _start(partial(mach.add_and_introduce, "b", b.url, PASSWORD))
        assert held.paused.wait(ANSWER_SECONDS), "B was not asked to tell its machines"
        b.stop()
        held.release()
        added = add.result(ANSWER_SECONDS)

    assert (added.introduced, added.mesh) == (["d"], ["c"])
    assert added.mesh_error.startswith(f"b ({b.url}) "), added.mesh_error
    assert mach.added_summary(added).endswith(f"{added.mesh_error}. Add b again to finish.")
    assert [m.name for m in mach.load_machines()] == ["d", "b", "c"]
    assert mach.queued_introductions() == {}  # D was told about C
    assert not _knows(c, mach.own_card()["key"]) and not _knows(c, of_d.key)

    daemon("b", port=b.port)  # B is back: the same home, where it listened
    again = mach.add_and_introduce("b", b.url, PASSWORD)

    assert (again.mesh, again.mesh_error) == ([], "")
    assert wait_for(partial(_knows, c, mach.own_card()["key"]), ANSWER_SECONDS)
    assert wait_for(partial(_knows, c, of_d.key), ANSWER_SECONDS)


def test_adding_a_machine_again_joins_the_machines_that_both_sides_have(daemon: Daemons) -> None:
    """A has B, C and D, which all have each other; C and D remove each other; A adds B again.

    B names C and D, which A has: A registers nobody, names each of the two to the other, and
    asks B to do the same.  An add joins everything registered here with everything registered
    there, whatever an earlier add or a removal left apart.  A's daemon starts once C and D
    are apart: one that ran during the adds could name them to each other after the removal,
    with a card that was queued when it dialled.
    """
    b, c, d = daemon("b"), daemon("c"), daemon("d")
    mach.add_and_introduce("b", b.url, PASSWORD)
    of_c = mach.add_and_introduce("c", c.url, PASSWORD).machine
    of_d = mach.add_and_introduce("d", d.url, PASSWORD).machine
    assert _act_at(c, "remove", "d") == ""  # D answered that it forgot C
    assert not _knows(c, of_d.key) and not _knows(d, of_c.key)
    a = daemon("a")

    again = mach.add_and_introduce("b", b.url, PASSWORD)

    assert (again.introduced, again.mesh, again.mesh_error) == (["c", "d"], [], "")
    everyone = {a.url, b.url, c.url, d.url}
    for name, machine in (("b", b), ("c", c), ("d", d)):
        reached = wait_for(partial(_reaches, name, everyone - {machine.url}), ANSWER_SECONDS)
        assert reached, (name, _reached_from(name))


@pytest.mark.parametrize(
    ("code", "matching"),
    [(mach.register_cards.__code__, _registers_theirs), (mach._send_cards.__code__, _spreads)],
    ids=["before its machines are registered here", "before it is asked to tell its machines"],
)
def test_a_machine_added_while_another_one_brings_its_machines_has_them_and_they_have_it(
    daemon: Daemons, code: CodeType, matching: Callable[[dict[str, Any]], bool],
) -> None:
    """A adds B, which has C, and adds Z meanwhile: Z and C have each other in the end.

    Z is registered before A has registered C: A reads its machines once C is registered,
    names C to Z, and has B tell C about Z.  Or Z is registered after A has read them: the
    add of Z names C to it, and queues its card for C, which takes no link of A's until B
    has told it about A.
    """
    b, c, z = daemon("b"), daemon("c"), daemon("z")
    assert "Added c:" in _add_at(b, "c", c)
    with Pause(code, matching) as held:
        add = _start(partial(mach.add_and_introduce, "b", b.url, PASSWORD))
        assert held.paused.wait(ANSWER_SECONDS), "the add of B was not held"
        of_z = mach.add_and_introduce("z", z.url, PASSWORD).machine
        held.release()
        added = add.result(ANSWER_SECONDS)

    assert (added.mesh, added.mesh_error) == (["c"], "")
    of_c = mach.find_machine("c")
    assert of_c is not None
    assert wait_for(partial(_knows, z, of_c.key), ANSWER_SECONDS)
    assert wait_for(partial(_told_at_last, c, of_z.key), ANSWER_SECONDS)


def test_cards_named_once_more_as_a_side_of_an_add_are_owed_to_the_other_machines(
    daemon: Daemons,
) -> None:
    """A has B and D.  B's card, named to A as one side of an add, is owed to D, which is told.

    Every card names a machine that A has: the registry is written for the queue alone.  B is
    owed nothing, the card being its own, and neither is a key that no machine here has.  A's
    own card, which the other side names when it has A under another name, is owed to nobody.
    """
    b, d = daemon("b"), daemon("d")
    of_b = mach.add_and_introduce("b", b.url, PASSWORD).machine
    of_d = mach.add_and_introduce("d", d.url, PASSWORD).machine
    card = mach.card_of(of_b)

    told = [of_d.key, of_b.key, "the key of no machine"]
    assert mach.register_cards([card, mach.own_card()], tell=told) == []

    assert mach.queued_introductions() == {of_d.key: [mach.checked_card(card)]}  # as it was read
    mach.tell_owed()
    assert mach.queued_introductions() == {}
    assert _machines_at("d")["b"] == (b.url, "reachable")


def _probe(tmp_path: Path, name: str, daemons: str, **args: str) -> dict[str, Any]:
    """Run the probe *name* of :mod:`mesh_add_probes` in a child process; return its page.

    The child is machine A in a KISS home of its own, ``tmp_path/probe``, and starts the
    daemons it adds.  A probe whose add deadlocked ends as a process does: by itself where
    it waited for the add, or killed after :data:`PROBE_SECONDS` with its daemons, which
    are of its process group.  No thread of it is left in this process, and no lock.

    Args:
        tmp_path: The test's directory: the homes are made in it.
        name: The probe, a key of ``mesh_add_probes.PROBES``.
        daemons: The names of the daemons the probe starts, a letter each.  Each gets a
            port leased here, where a daemon started again listens too.
        args: The probe's own arguments.

    Returns:
        What the probe returned, as JSON gives it back: a tuple is a list.
    """
    ports = {daemon: find_free_port() for daemon in daemons}
    call = f"run({name!r}, {str(tmp_path)!r}, {ports!r}, **{args!r})"
    home = tmp_path / "probe"
    printed = run_in_child(mesh_add_probes.__name__, call, PROBE_SECONDS, KISS_HOME=str(home))
    assert (home / mach.MACHINES_FILE).exists(), "the probe registered no machine in its home"
    assert mach.load_machines() == [], "the probe registered a machine in the home of this process"
    page: dict[str, Any] = json.loads(printed)
    return page


def test_machines_added_at_the_same_time_are_introduced_to_each_other(tmp_path: Path) -> None:
    """Two adds read the registry before either registered its machine: B and C still meet.

    The registry is locked until B and C have both carried out their enrolment, so neither
    add found the other's machine when it wrote its request.  The add that registers second
    is held right after it did.  Once the other add has ended, each of the two machines has
    the other's card or has it queued, whatever becomes of the add that is held.  Let go, it
    introduces them.
    """
    page = _probe(tmp_path, "added_at_the_same_time", "bc")

    assert page["introduced"] in ([[], ["b"]], [[], ["c"]])  # by the add that registered second
    assert page["c_at_b"] == [page["c"], "reachable"]
    assert page["b_at_c"] == [page["b"], "reachable"]
    assert page["queued"] == {}


@pytest.mark.parametrize("busy", ["the registry", "the file of host names"])
def test_a_registry_that_is_busy_once_the_machine_is_registered_fails_no_add(
    busy: str, tmp_path: Path,
) -> None:
    """What an add has yet to do once its machine is registered needs no turn at the registry.

    A has B, and D, which is down.  The add of C is held right after it registered C, and
    the registry is taken from then until the add has ended: its lock, or the lock of the
    file of host names, which every write of the registry waits for.  The add ends as any
    add: C is introduced to B, and D's card of C was queued with the registration.  B's
    has yet to leave the queue, which costs B being told it once more.
    """
    page = _probe(tmp_path, "busy_once_registered", "bcd", busy=busy)

    assert (page["introduced"], page["queued"]) == (["b"], ["d"])
    keys, card = page["keys"], page["card"]
    assert page["queued_at_the_end"] == {keys["b"]: [card], keys["d"]: [card]}
    assert page["c_at_b"] == [page["c"], "reachable"]
    assert page["queued_once_b_answered"] == {keys["d"]: [card]}


def test_an_add_whose_name_another_add_is_taking_ends_as_any_add(tmp_path: Path) -> None:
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
    page = _probe(tmp_path, "name_another_add_is_taking", "bcde")
    b, c, d, e = (page[name] for name in "bcde")

    assert page["introduced_by_d"] == ["e", "b"]
    assert page["registered"] == [e, b, d]
    for there in ("e", "b"):
        seen = page["seen_by"][there]
        assert (seen[c], seen[d]) == ("reachable", "reachable"), there


def test_an_add_whose_machine_is_removed_and_added_again_presents_it_to_nobody(
    tmp_path: Path,
) -> None:
    """An add that finds its key registered under another name ends without presenting it.

    A adds C as ``old``, and adds B while that add is held before it registers C, so B's card
    is queued for C.  The add as ``old`` is then held at its dial while C is removed and
    added as ``new`` at ``localhost``, and that add is held at its own dial.  The first then
    ends as replaced: it tells C nothing, and B is not told C's card as ``old``, an entry
    that is gone.  The add as ``new`` then introduces C to B at ``localhost``.
    """
    page = _probe(tmp_path, "added_again_under_another_name", "bc")

    assert page["registered"] == [["b", page["b"]], ["new", page["new"]]]
    assert page["seen_by_b"][page["new"]] == "reachable"


def test_an_add_presents_its_machine_to_the_machines_added_while_it_dialled(
    tmp_path: Path,
) -> None:
    """A machine added during the dial of another add is presented that add's machine.

    A adds C, and adds B while C's add is held at its dial.  B knows C from its enrolment and
    is refused by C, which is then down, so B's card stays queued for C.  C comes back and its
    add ends: it tells C B's card after its dial, and presents C to B, which dials it.
    """
    page = _probe(tmp_path, "added_while_it_dialled", "bc")

    assert page["c_knows_b"]
    assert not page["queued"]
    assert page["c_seen_by_b"] == "reachable"
    # B's registration queued that introduction, not C's: C's add reports none.
    assert page["added_c"] == [[], []]


def test_an_add_names_back_to_its_machine_the_machines_that_took_its_card(
    tmp_path: Path,
) -> None:
    """The machines that take the card of an added machine are named to it once more.

    A adds B, held before it registers B, and adds C, held at its dial.  Both daemons go
    down: B's add fails its dial, and the card of each stays queued for the other.  Both come
    back, and C's add, let go, tells C B's card: C dials B, which refuses it, as B does not
    know C yet.  C's add then presents C to B and names B to C once more, so C dials B anew.
    """
    page = _probe(tmp_path, "names_back_the_machines_that_took_its_card", "bc")

    assert not page["queued"]
    assert page["b_knows_c"]
    assert page["b_seen_by_c"] == "reachable"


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
    change: str, tmp_path: Path,
) -> None:
    """Only another registration of its name or of its key ends an add before it introduces.

    A has B, and adds C at ``localhost``.  The add is held at its dial, and from then to its
    end: the directory of the pins is read-only, so the file staged for the dial cannot be
    removed; or the registry cannot be read and is as empty; or C, as from an enrolment of
    its own, has given its card at 127.0.0.1, which took the place of the address of C's
    entry.  None of that is a machine of C's name with another key or of C's key under
    another name, and the add ends as any add: C is introduced to B, which dials it.
    """
    page = _probe(tmp_path, "entry_names_no_other_registration", "bc", change=change)

    assert not page["expired"]
    assert (page["introduced"], page["queued"]) == (["b"], [])
    assert page["seen_by_b"][page["address"]] == "reachable"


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
        "Not yet introduced to b: they are told the next time they answer."
    )

    daemon("b", port=b.port)  # B is back: the same home, where it listened
    # Named to C once more, B is dialled by C whatever C found while B was down.
    _ask("c", {"type": "machineIntroduce", "cards": [card_of_b], **OWNERS}, "machineIntroduced")
    assert _machines_at("c")["b"][1].endswith(
        "refused the link: this machine is not registered there: "
        "add that machine here again, or this one there"
    )

    _ask("b", {"type": "ping"}, "pong")  # A's first request to B, a probe, tells B the queue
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
    assert wait_for(published.exists, ANSWER_SECONDS), f"the daemon did not write {published}"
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
        " Not yet introduced to b: they are told the next time they answer."
    )

    assert mach.register_cards([card_of_b]) == []
    assert mach.find_machine("b") == known
    _ask("b", {"type": "ping", **OWNERS}, "pong")
    assert mach.queued_introductions() == {}
    assert _machines_at("b").get("c") == (c.url, "reachable")
    assert _machines_at("c").get("b") == (b.url, "reachable")


def _older_entry(home: Path, name: str, remote: RemoteDaemon) -> mach.Machine:
    """Give *home* the entry and pin an older version wrote for *remote*, without its key."""
    pin = home / mach.MACHINE_CERTS_DIR / f"{name}.pem"
    pin.parent.mkdir(parents=True, exist_ok=True)
    pin.write_text(mach.pin_certificate(remote.url), encoding="utf-8")
    path = home / mach.MACHINES_FILE
    registry = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"machines": []}
    entry = {"name": name, "url": remote.url, "password": PASSWORD}
    registry["machines"].append(entry)
    atomic_write_text(path, json.dumps(registry))
    return mach.Machine(**entry)


def test_two_older_entries_keep_their_names_when_one_machine_enrols_first(
    daemon: Daemons, home: Path,
) -> None:
    """A dials B first. B's panel enrols its old ``a`` despite the card A just gave B."""
    # Start each daemon with its entry already present, so the registry watch does not
    # dial it while the two machines are being set up.
    b = daemon("b")
    _older_entry(home, "b", b)
    b.stop()
    a = daemon("a")
    _older_entry(b.home, "a", a)
    b = daemon("b", port=b.port)

    assert list(_machines_at("b")) == ["a"]
    assert _machines_at("b") == {"a": (a.url, "reachable")}
    saved = json.loads((b.home / mach.MACHINES_FILE).read_text(encoding="utf-8"))
    assert saved["machines"] == [{"name": "a", "url": a.url, "key": mach.own_card()["key"]}]
    assert not (b.home / mach.MACHINE_CERTS_DIR / f"{_name_there()}.pem").exists()


def test_an_older_entry_keeps_its_name_when_a_peer_introduces_the_machine_first(
    daemon: Daemons,
) -> None:
    """C adds B as ``b`` and introduces it to A, where it is already called ``box``."""
    a, b, c = daemon("a"), daemon("b"), daemon("c")
    peer = mach.add_and_introduce("c", c.url, PASSWORD).machine
    a.stop()  # As above, do not let A's registry watch dial the old entry before C adds B.
    old = _older_entry(a.home, "box", b)
    a = daemon("a", port=a.port)
    with _page(c) as page:
        page.send(json.dumps({
            "type": "machineAction", "action": "add", "name": "b",
            "address": b.url, "machinePassword": PASSWORD,
        }))
        added = next(event for event in _events(page, "machines") if event["action"] == "add")
    assert not added["error"] and f"Introduced to {_name_there()}." in added["info"], added
    fingerprint = next(row["fingerprint"] for row in added["machines"] if row["name"] == "b")

    # The panel pings on the daemon alongside its registry watch. A newly keyed entry
    # reads 'checking' until the next ping; the link must already reach B by the old name.
    assert _status_seen_by(a, b.url) in {"checking", "reachable"}
    assert _fingerprint_at("box") == fingerprint != ""
    remaining, box = mach.load_machines()
    assert remaining == peer
    assert box == mach.Machine("box", b.url, key=box.key) and box.fingerprint() == fingerprint
    assert PASSWORD not in mach.machines_file().read_text(encoding="utf-8")
    assert old.cert_file().exists() and not mach.Machine("b").cert_file().exists()


def test_a_refused_write_leaves_the_link_to_an_older_entry_without_a_key(
    daemon: Daemons, home: Path,
) -> None:
    """Only a successful write gives the link its key and removes the duplicate's pin."""
    b = daemon("b")
    duplicate = mach.add_and_introduce("b", b.url, PASSWORD).machine
    old = _older_entry(home, "box", b)
    link = mach.link_for(old)
    hosts = home / mach.HOSTS_FILE
    hosts.write_text("[]", encoding="utf-8")
    with pytest.raises(mach.MachineError, match="no JSON object"):
        link.request({"type": "ping"}, "pong")
    assert link.machine == old and mach.load_machines() == [duplicate, old]
    assert duplicate.cert_file().exists()

    hosts.unlink()
    mach.forget_connections()  # End the back-off; try again on the same link.
    assert link.request({"type": "ping"}, "pong")["type"] == "pong"
    assert mach.load_machines() == [link.machine] == [mach.Machine("box", b.url, key=duplicate.key)]
    assert not duplicate.cert_file().exists()


def test_an_entry_of_an_older_version_meets_the_other_machines_at_its_first_use(
    daemon: Daemons, home: Path,
) -> None:
    """B's entry has a password and no key, C was added: B's first dial enrols B, and both meet."""
    b, c = daemon("b"), daemon("c")
    mach.add_and_introduce("c", c.url, PASSWORD)
    old = _older_entry(home, "b", b)

    assert mach.ping_machine(old, asker=OWNERS)["type"] == "pong"  # the owner's first use of it

    assert mach.queued_introductions() == {}
    assert _machines_at("b").get("c") == (c.url, "reachable")
    assert _machines_at("c").get("b") == (b.url, "reachable")


@posix_only("daemon B is frozen with SIGSTOP")
def test_the_pin_of_a_name_given_to_another_machine_outlives_the_removal_of_the_first(
    tmp_path: Path,
) -> None:
    """B is removed while it does not answer; C gets its name meanwhile, and keeps its own pin.

    The removal says that B could not be told, and what is left to do.
    """
    page = _probe(tmp_path, "name_given_to_another_machine_during_the_removal", "bc")

    assert page["pinned"] is True
    assert page["answer"] == "pong"
    untold = page["untold"]
    assert untold and page["summary"] == (
        f"Removed machine 'box' from this machine only. It could not be told ({untold}), so "
        "it still has this machine registered: remove this machine there as well."
    )


@needs_sshd
def test_a_machine_that_cannot_be_dialled_is_given_no_address_until_it_answers_at_one(
    daemon: Daemons, sshd: Sshds, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The login works, the daemon listens where this machine cannot dial it: the add says so.

    The machine is registered by its key and its login, here and on the machine that was
    added before: neither is given the address that did not answer.  Its tunnel comes up
    (a name of its daemon, as above) and it is added again: both dial it there.
    """
    addresses = sorted(_get_local_ips())
    if not addresses:
        pytest.skip("this host has no LAN address")
    b = daemon("b")  # listens on 127.0.0.1 alone
    # C starts with the environment of this process, so this is its trust store too.
    monkeypatch.setenv("SSL_CERT_FILE", str(b.home / "tls" / "ca.pem"))
    c = daemon("c")
    mach.add_and_introduce("c", c.url, PASSWORD)
    server = sshd(b.home, host=addresses[0])

    told = _refusal("far", server.login)

    url = f"https://{addresses[0]}:{b.port}"
    [far] = [machine for machine in mach.load_machines() if machine.name == "far"]
    assert far == mach.Machine(name="far", ssh=server.login, key=far.key)
    assert not far.cert_file().exists()
    assert re.fullmatch(
        "far is added, but its daemon answered the enrolment and cannot be dialled at "
        rf"{re.escape(url)} \(.+\)\. Turn on a tunnel on that machine \(in its Settings\) and "
        rf"add it again\. Registered far without an address, key {far.fingerprint()}\. "
        r"Introduced to c\.",
        told,
    ), told
    assert _machines_at("c")["far"][0] == ""
    tunnel = f"https://localhost:{b.port}"
    _publish_tunnel(b, tunnel)

    added = mach.add_and_introduce("far", server.login)

    assert (added.machine.url, added.introduced) == (tunnel, ["c"])
    assert mach.added_summary(added).startswith(f"Added far: dialled at {tunnel}, key ")
    assert _machines_at("c")["far"] == (tunnel, "reachable")


def test_a_machine_that_got_a_tunnel_is_dialled_there_by_a_machine_that_is_told_what_it_signed(
    daemon: Daemons, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B got a tunnel after A added B and C.  A adds B again: C dials B at its tunnel as well.

    C holds the address that B had.  A passes on the card that B signed, and C takes B's
    word for where it is.  As above, the tunnel URL is a name of B's daemon itself.
    """
    b = daemon("b")
    # C starts with the environment of this process, so this is its trust store too.
    monkeypatch.setenv("SSL_CERT_FILE", str(b.home / "tls" / "ca.pem"))
    c = daemon("c")
    mach.add_and_introduce("b", b.url, PASSWORD)
    mach.add_and_introduce("c", c.url, PASSWORD)
    assert _machines_at("c")["b"] == (b.url, "reachable")
    tunnel = f"https://localhost:{b.port}"
    _publish_tunnel(b, tunnel)

    again = mach.add_and_introduce("b", b.url, PASSWORD)

    assert (again.machine.url, again.introduced) == (tunnel, ["c"])
    assert _machines_at("c")["b"] == (tunnel, "reachable")


def test_a_machine_tells_the_machines_registered_on_it_where_its_tunnel_is(
    daemon: Daemons, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A's daemon got a tunnel after A added B.  A announces it: B dials A there, with no add.

    As above, the tunnel URL is a name of A's daemon itself, and B's trust store is the
    certificate authority of A's daemon.  Without a tunnel, or a machine to tell, A
    announces nothing: B keeps the address it was told when A added it.
    """
    a = daemon("a")  # "a" is the home of this process
    # B starts with the environment of this process, so this is its trust store too.
    monkeypatch.setenv("SSL_CERT_FILE", str(a.home / "tls" / "ca.pem"))
    b = daemon("b")
    there = _name_there()
    assert mach.announce() == []
    mach.add_and_introduce("b", b.url, PASSWORD)
    assert mach.announce() == []
    assert _machines_at("b") == {there: (a.url, "reachable")}
    tunnel = f"https://localhost:{a.port}"
    _publish_tunnel(a, tunnel)

    assert mach.announce() == ["b"]

    assert _machines_at("b") == {there: (tunnel, "reachable")}
    # Nothing is pinned for a tunnel: B's trust store verifies it.
    assert not (b.home / mach.MACHINE_CERTS_DIR / f"{there}.pem").exists()


def _signed_card(
    key: pqc.SignKey, url: str, at: str, signer: pqc.SignKey | None = None,
) -> dict[str, str]:
    """Return the card that the machine of *key* made at *at* for its tunnel *url*.

    Signed as ``own_card`` signs one; by *signer* instead, when given: a card that the
    machine did not sign.
    """
    signature = pqc.sign(signer or key, mach._signed_part(at, url), mach.CARD_CONTEXT)
    return {
        "name": "m", "url": url, "key": machine_channel.encoded(key.public), "at": at,
        "sig": machine_channel.encoded(signature),
    }


def test_a_registered_address_changes_on_the_word_of_its_machine_alone(tmp_path: Path) -> None:
    """What a machine signed moves it, whoever tells it; nothing else that is told does."""
    key = pqc.new_sign_key()
    first, second, third = (f"https://{name}.example" for name in ("one", "two", "three"))
    assert mach.register_cards([_signed_card(key, first, "100")]) == ["m"]
    newer = _signed_card(key, second, "200")

    assert mach.register_cards([newer]) == []

    [machine] = mach.load_machines()
    assert (machine.url, machine.at) == (second, "200")
    assert mach.card_of(machine) == newer  # passed on as the machine signed it
    tls_certs.ensure_local_ca(tmp_path)
    pem = (tmp_path / tls_certs.CA_CERT_FILE).read_text()
    for told in (
        _signed_card(key, first, "100"),  # what it signed before, told once more
        {**_signed_card(key, second, "300"), "url": third},  # not the address it signed
        _signed_card(key, f"{third} ", "300"),  # not signed in the spelling that is registered
        {**_signed_card(key, third, "150"), "at": "300"},  # made to look newer
        {**_signed_card(key, third, "300"), "cert": pem},  # a certificate: no card it signs
        _signed_card(key, third, "300", signer=pqc.new_sign_key()),  # signed by another key
        {"name": "m", "url": third, "key": newer["key"]},  # not signed
    ):
        assert mach.register_cards([told]) == []
        [machine] = mach.load_machines()
        assert mach.card_of(machine) == newer, told
    # The machine itself, on a link that proved its key, is asked for no signature.
    own = {"name": "m", "url": third, "key": newer["key"], "at": "50", "cert": pem}
    assert mach.register_cards([], sender=own) == []
    # The entry as it was read before: its signature is not of an address with that pin.
    assert mach.card_of(machine) == {"name": "m", "url": second, "key": newer["key"], "cert": pem}
    [machine] = mach.load_machines()
    assert (machine.url, machine.at, machine.sig) == (third, "50", "")
    # A machine that gave no address takes one from any card.  When it spoke last stays
    # as it is: a card that it signed before then does not move it, a later one does.
    quiet = pqc.new_sign_key()
    mute = {"name": "q", "key": machine_channel.encoded(quiet.public), "at": "100"}
    assert mach.register_cards([], sender=mute) == ["q"]
    assert mach.register_cards([{"name": "q", "url": first, "key": mute["key"]}]) == []
    assert mach.register_cards([_signed_card(quiet, second, "90")]) == []
    machine = mach.load_machines()[1]
    assert (machine.url, machine.at, machine.sig) == (first, "100", "")
    later = {**_signed_card(quiet, second, "110"), "name": "q"}
    assert mach.register_cards([later]) == []
    assert mach.card_of(mach.load_machines()[1]) == later
    for odd, refusal in (
        ({**newer, "at": "soon"}, "does not say in digits when it was made"),
        ({**newer, "at": 300}, "holds something that is not text"),
        ({**newer, "sig": "A" * (mach.SIG_MAX_CHARS + 1)}, "is too long"),
    ):
        with pytest.raises(mach.MachineError, match=refusal):
            mach.register_cards([odd])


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


def _answer(inbox: Path, reply: str, over: threading.Event) -> None:
    """Answer the next request that a login leaves in *inbox* with the text *reply*.

    What the daemon of the home would do, were it looking: the reply is written whole, under
    the id of the request, for this account alone.  No request is waited for once *over*
    is set: the login has ended.
    """
    deadline = time.monotonic() + ANSWER_SECONDS
    while not (waiting := list(inbox.glob("*.request"))):
        assert time.monotonic() < deadline, "no login left a request"
        if over.wait(0.01):
            return
    atomic_write_text(waiting[0].with_suffix(".reply"), reply, mode=0o600)


@needs_sshd
@pytest.mark.parametrize(("reply", "told"), [
    ("come back later", NOT_A_DAEMON),
    ("[1, 2]", NOT_A_DAEMON),
    ('{"card": CARD, "port": "x"}', NOT_A_DAEMON),
    ('{"card": CARD, "tunnel": "", "port": 65536}', NOT_A_DAEMON),
    ('{"card": CARD, "tunnel": "", "port": 1, "peers": "all"}', NOT_A_DAEMON),
    (
        '{"card": CARD, "tunnel": "", "port": 0}',
        "{ssh} did not say where its Sorcar daemon is dialled",
    ),
], ids=[
    "no json", "no object", "a port that is no number", "a port that no daemon listens on",
    "machines of its own that are no list", "neither a tunnel nor a port",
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
    over = threading.Event()
    answered = _start(_answer, inbox, reply.replace("CARD", json.dumps(mach.own_card())), over)

    try:
        assert _refusal("far", server.login) == told.format(ssh=server.login)
    finally:
        # A login that ended without a request leaves nobody waiting for one.
        over.set()
        wait([answered], ANSWER_SECONDS)
    answered.result(0)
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


def _publish_until(
    stop: threading.Event, endpoint: LocalEndpoint, direct: str, times: list[int],
) -> None:
    """Publish (:func:`_publish`) again and again until *stop* is set, counting in ``times[0]``."""
    while not stop.is_set():
        _publish(endpoint, direct)
        times[0] += 1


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
    published = [0]
    publishing = _start(_publish_until, stop, endpoint, direct, published)
    try:
        reads, wrong = 0, list[dict[str, Any]]()
        first = seen = -2
        deadline = time.monotonic() + ANSWER_SECONDS
        # A whole publication starts after the first read and ends before the last one.
        while reads < 500 or seen < first + 2:
            assert time.monotonic() < deadline, "the address was not published again"
            seen = published[0]
            address = mach.own_address()
            reads += 1
            if first < 0:
                first = published[0]
            if address != whole:
                wrong.append(address)
    finally:
        stop.set()
    publishing.result(ANSWER_SECONDS)

    assert wrong == []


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
    # The login runs on a daemon thread, and the sockets close with this block: a login that
    # outlived its time fails the test at the bound and ends with the silent host.
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))  # a host that takes the connection and never says a word
        silent.listen()
        silent.settimeout(ANSWER_SECONDS)
        port = silent.getsockname()[1]
        address = f"somebody@127.0.0.1:{port}"
        login = _start(mach._enrol_over_ssh, address, mach.enrol_request(), 2.0)
        connection, _ = silent.accept()  # ssh got as far as the host, however late it is seen
        with connection, pytest.raises(mach.MachineError) as failed:
            login.result(timeout=ANSWER_SECONDS)

    assert str(failed.value) == f"ssh {address} did not answer in time"
    assert _ssh_clients(port) == []


# Not covered below: a file that is gone from the inbox by the time ``take_request`` asks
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
    assert machine_inbox.take_request(inbox) is None  # a look of its own, which surely ran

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
    assert machine_inbox.take_request(inbox) is None  # a look of its own, which surely ran
    inbox.mkdir(mode=0o700)
    _drop(inbox, GOOD, request)

    [(_, good)] = _replies(inbox, GOOD)

    assert good["card"]["url"] == b.url
    assert CANNOT_ANSWER not in _log(b)


@pytest.mark.parametrize("later", [True, False], ids=["a later look", "both waiting"])
def test_a_reply_that_cannot_be_written_costs_no_other_request_its_answer(
    daemon: Daemons, later: bool,
) -> None:
    """Where the reply to a request belongs is a directory that is not empty: the daemon logs it.

    The other request is answered all the same, whether it comes after the daemon failed
    the first one or waits beside it, to be taken after it.
    """
    b = daemon("b")
    inbox = _inbox(b)
    request = json.dumps(mach.enrol_request()).encode()
    # Both waiting: they are left in a full inbox put in the place of the empty one at once.
    filled = inbox if later else inbox.with_name(f"{inbox.name}.filled")
    filled.mkdir(mode=0o700, exist_ok=True)
    (filled / f"{ODD}.reply" / "kept").mkdir(parents=True)
    _drop(filled, ODD, request, written=time.time() - 60)  # the older of the two: answered first
    if later:
        _logged(b, CANNOT_ANSWER)
    _drop(filled, GOOD, request)
    if not later:
        inbox.rmdir()
        filled.rename(inbox)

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
    """A adds B by password and C over ssh: C dials B, B dials C, and C lets in nobody else.

    The three are machines of one account.  Its list has, for its owner, the machines that
    let that owner sign in.
    """
    sign_in(home, relay=RELAY, name="a", email=OWNER_C)
    b, c = daemon("b", owner=OWNER_C), daemon("c", owner=OWNER_C, one_user=True)
    mach.add_and_introduce("b", b.url, PASSWORD, owner=users.owner())

    added = mach.add_and_introduce(
        "c", sshd(c.home).login, users=[*users.machine_users(), OWNER_A], owner=users.owner(),
    )

    assert (added.introduced, added.queued) == (["b"], [])
    assert (added.users, added.refused) == ([], [f"{OWNER_A}: {users.ONE_USER}"])
    assert _machines_at("c", OWNER_C)["b"] == (b.url, "reachable")
    assert _machines_at("b", OWNER_C)["c"] == (c.url, "reachable")


def test_a_machine_of_another_owner_and_a_new_machine_reach_each_other(
    home: Path, daemon: Daemons,
) -> None:
    """A is the machine of one owner, B, C and D are another's: each add links them both ways.

    An introduction is the business of the daemon that sends it, as a removal is, and no
    user's: B registers C on the word of A, which B registered, whoever owns A.  C has known B
    since its enrolment.  A card that waited while B was down is told at A's first request on
    a new socket to B, whoever it is for: here a guest's, which B refuses.
    """
    sign_in(home, relay=RELAY, name="a", email=OWNER_A)
    b, c = daemon("b", owner=OWNER_C), daemon("c", owner=OWNER_C)
    mach.add_and_introduce("b", b.url, PASSWORD, owner=users.owner())

    added = mach.add_and_introduce("c", c.url, PASSWORD, owner=users.owner())

    assert (added.introduced, added.queued) == (["b"], [])
    assert mach.queued_introductions() == {}
    assert _machines_at("b", OWNER_C)["c"] == (c.url, "reachable")
    assert _machines_at("c", OWNER_C)["b"] == (b.url, "reachable")

    b.stop()
    d = daemon("d", owner=OWNER_C)
    later = mach.add_and_introduce("d", d.url, PASSWORD, owner=users.owner())
    assert (later.introduced, later.queued) == (["c"], ["b"])
    daemon("b", owner=OWNER_C, port=b.port)  # B is back: the same home, where it listened
    guests = {"type": "ping", "user": GUEST, "isOwner": False}
    assert _ask("b", guests, "pong", errors=True)["error"]
    assert mach.queued_introductions() == {}
    assert _machines_at("b", OWNER_C)["d"] == (d.url, "reachable")
    assert _machines_at("d", OWNER_C)["b"] == (b.url, "reachable")


@pytest.mark.parametrize("busy", ["the registry", "the file of host names"])
def test_a_card_taken_while_the_registry_is_busy_is_told_again_harmlessly(
    busy: str, home: Path, daemon: Daemons, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B takes the card of C while A cannot write its registry: the card stays in A's file.

    A is the machine of one owner, B and C are another's.  The registry is taken from the
    moment the add registered C, as in
    ``test_a_registry_that_is_busy_once_the_machine_is_registered_fails_no_add``: the card
    that B took cannot leave B's queue in the file.  A's next handshake with B, once the
    registry is free, tells it once more, which changes nothing at B, and takes it off the
    file.
    """
    monkeypatch.setattr(mach, "HOSTS_LOCK_TIMEOUT", 0.2)
    hosts = (mach.machine_home() / mach.HOSTS_FILE).with_suffix(".lock")
    sign_in(home, relay=RELAY, name="a", email=OWNER_A)
    b, c = daemon("b", owner=OWNER_C), daemon("c", owner=OWNER_C)
    known = mach.add_and_introduce("b", b.url, PASSWORD, owner=users.owner()).machine
    owners = {"type": "ping", "user": OWNER_A, "isOwner": True}  # A's owner is nobody at B
    with Pause(mach.machine_status.__code__, _dial_of_c) as held:
        add = _start(partial(mach.add_and_introduce, "c", c.url, PASSWORD, owner=users.owner()))
        assert held.paused.wait(ANSWER_SECONDS), "C was not registered"
        with mach.registry_lock() if busy == "the registry" else exclusive_file_lock(hosts):
            held.release()
            added = add.result(2 * mach.REGISTRY_LOCK_TIMEOUT)
            assert (added.introduced, added.queued) == (["b"], [])
    assert mach.queued_introductions() == {known.key: [mach.card_of(added.machine)]}
    assert _machines_at("b", OWNER_C)["c"] == (c.url, "reachable")
    mach.close_links()  # A's next request to B is on a socket that A has yet to open
    assert _ask("b", owners, "pong", errors=True)["error"]
    registry = json.loads((home / mach.MACHINES_FILE).read_text(encoding="utf-8"))
    assert "introductions" not in registry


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
