# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The probes of ``test_machines_mesh.py`` whose adds run at the same time, and what they ask.

A probe makes several ``add_and_introduce`` calls at once, held where the
test wants them (:class:`~kiss.tests.server.pause.Pause`), some while the
registry is locked; one makes an add while a removal is under way.  An
add or a removal that deadlocked is a thread, which cannot be
killed: in the pytest process it would hang the test, or live on into the
next ones with the lock it holds.  So each probe runs in a child process
(:func:`run`), which is machine A in a KISS home of its own, starts its
own daemons and prints what it saw as JSON for the test to assert on.
The adds run on daemon threads (:func:`_start`): a child whose add never
ended fails where it waited for it and exits with its traceback, and one
that hangs is killed by the test at its deadline, its daemons with it.

Nothing here may import ``kiss.tests.conftest``: imported, it points
``KISS_HOME`` at a session home of its own.  The helpers that ask a
machine what it knows are here for that reason, and the test module
imports them.
"""

from __future__ import annotations

import json
import os
import signal
import stat
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, wait
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import Any

from websockets.sync.client import ClientConnection
from websockets.sync.client import connect as ws_connect
from websockets.sync.connection import Connection
from websockets.typing import Origin

from kiss.agents.sorcar import machines as mach
from kiss.core.file_lock import exclusive_file_lock
from kiss.tests.remote_daemon import RemoteDaemon, start_remote_daemon
from kiss.tests.server.pause import Pause, Pauses

PASSWORD = "mesh-pw"
"""The remote password of every daemon of the mesh tests that has one."""
ANSWER_SECONDS = 30.0
"""How long a machine has to answer a request of a test."""

Daemons = Callable[[str], RemoteDaemon]
"""Starts the daemon of a name, or starts it again where it listened (:func:`_start_daemon`)."""


def _ask(
    name: str, command: dict[str, Any], reply: str, errors: bool = False,
) -> dict[str, Any]:
    """Send *command* to the registered machine *name* over A's link; return its *reply*.

    With *errors*, a refusal of the machine is its reply, carrying the reason as ``error``.
    """
    machine = mach.find_machine(name)
    assert machine is not None
    return mach.link_for(machine).request(command, reply, ANSWER_SECONDS, errors=errors)


def _machines_at(name: str, owner: str = "") -> dict[str, tuple[str, str]]:
    """Ask the machine *name*, for its owner, which machines are registered on it.

    Each is dialled anew.  A's daemon names *owner* as the user it asks for: the address that
    machine is signed in with, ``""`` for one that is signed in nowhere.

    Returns:
        By the name each has there: the address it is dialled at, and
        ``"reachable"`` when it answered, else why it did not.
    """
    asked = {"type": "getMachines", "refresh": True, "user": owner, "isOwner": True}
    rows = _ask(name, asked, "machines")["machines"]
    return {
        row["name"]: (row["address"], row["error"] or row["status"])
        for row in rows if not row["local"]
    }


def _knows(daemon: RemoteDaemon, key: str) -> bool:
    """Whether the registry in the daemon's home holds the machine with *key*."""
    try:
        registry = json.loads((daemon.home / mach.MACHINES_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return key in [entry.get("key") for entry in registry["machines"]]


def _page(daemon: RemoteDaemon) -> ClientConnection:
    """Open a page in a browser of the daemon's own machine: its owner's, let in as it is."""
    here = f"127.0.0.1:{daemon.port}"
    page = ws_connect(f"ws://{here}/ws", origin=Origin(f"http://{here}"), max_size=None)
    try:
        page.send(json.dumps({"type": "auth"}))
    except BaseException:
        page.close()  # the caller's with is not entered yet
        raise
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


def _status_seen_by(daemon: RemoteDaemon, url: str) -> str:
    """Ask the daemon's own page how the machine at *url* answers the daemon, dialled anew."""
    with _page(daemon) as page:
        page.send(json.dumps({"type": "getMachines", "refresh": True, "generation": 1}))
        answers = (event for event in _events(page, "machines") if event.get("generation") == 1)
        rows = next(answers)["machines"]
    return next(str(row["error"] or row["status"]) for row in rows if row["address"] == url)


def _start_daemon(tmp: Path, ports: dict[str, int], stack: ExitStack, name: str) -> RemoteDaemon:
    """Start the daemon of the machine *name* in the home ``tmp/name``, signed in nowhere.

    It listens at the port the test leased for the name, so one started again
    listens where it did.  *stack* stops it when the probe ends.
    """
    home = tmp / name
    daemon = start_remote_daemon(
        home, password=PASSWORD, port=ports[name], env={"HOME": str(home)},
    )
    stack.callback(daemon.stop)
    return daemon


def _settle(future: Future[Any], call: Callable[..., Any], args: tuple[Any, ...]) -> None:
    """Run ``call(*args)`` and give *future* what it returned or raised."""
    try:
        future.set_result(call(*args))
    except BaseException as error:  # the thread that asks the future gets it
        future.set_exception(error)


def _start(call: Callable[..., Any], *args: Any) -> Future[Any]:
    """Start ``call(*args)`` on a daemon thread; return the future of its outcome.

    The pool of an executor is joined when its block ends and when the
    process exits, for ever when a call deadlocked.  Nothing waits for a
    daemon thread: the probe fails at the bound of its ``result`` and
    the process ends.
    """
    future: Future[Any] = Future()
    threading.Thread(target=_settle, args=(future, call, args), daemon=True).start()
    return future


def _registered_second(local: dict[str, Any]) -> bool:
    """Whether the machine that ``machine_status`` is about to dial is the registry's second."""
    return [machine.name for machine in mach.load_machines()][1:] == [local["machine"].name]


def _dial_of_c(local: dict[str, Any]) -> bool:
    """Whether ``machine_status`` is about to dial the machine registered as ``c``."""
    return bool(local["machine"].name == "c")


def _of_machine_at(url: str, local: dict[str, Any]) -> bool:
    """Whether ``_register``, ``machine_status`` or ``_meet`` is entered for the one at *url*."""
    return bool(local["machine"].url == url)


def _write_of(url: str, local: dict[str, Any]) -> bool:
    """Whether ``save_machines`` is about to write a registry that names the machine at *url*."""
    return any(machine.url == url for machine in local["machines"])


def _presenting_to(url: str, local: dict[str, Any]) -> bool:
    """Whether ``_present`` is about to present a card to the machine at *url* alone."""
    return [machine.url for machine in local["others"]] == [url]


def added_at_the_same_time(daemon: Daemons) -> dict[str, Any]:
    """Add B and C at once, the registry locked until both have carried out their enrolment.

    The add that registers second is held right after it did, until the other add has
    ended and each machine has the other's card or has it queued.

    Returns:
        ``introduced``: what each add introduced, sorted; ``c_at_b`` and ``b_at_c``: how each
        machine dials the other afterwards; ``queued``: the introductions still queued;
        ``b`` and ``c``: the daemons' URLs.
    """
    b, c = daemon("b"), daemon("c")
    there, own = {"b": b, "c": c}, mach.own_card()["key"]
    with Pause(mach.machine_status.__code__, _registered_second) as held:
        with mach.registry_lock():
            adds = [
                _start(mach.add_and_introduce, name, there[name].url, PASSWORD)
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
        introduced = sorted(add.result(ANSWER_SECONDS).introduced for add in adds)
    return {
        "introduced": introduced,
        "c_at_b": _machines_at("b").get("c"),
        "b_at_c": _machines_at("c").get("b"),
        "queued": mach.queued_introductions(),
        "b": b.url,
        "c": c.url,
    }


def busy_once_registered(daemon: Daemons, busy: str) -> dict[str, Any]:
    """Add C to A, which has B and D, down; hold *busy* from C's registration to the add's end.

    Returns:
        ``introduced`` and ``queued``: what the add reports; ``keys``: the key of each
        registered machine by its name; ``card``: A's card of C; ``queued_at_the_end``: the
        introductions queued when the add ended; ``c_at_b``: how B dials C;
        ``queued_once_b_answered``: the introductions queued after that; ``c``: C's URL.
    """
    mach.HOSTS_LOCK_TIMEOUT = 0.2  # this process is the probe's own: nothing to put back
    hosts = (mach.machine_home() / mach.HOSTS_FILE).with_suffix(".lock")
    b, c, d = daemon("b"), daemon("c"), daemon("d")
    for name, there in (("b", b), ("d", d)):
        mach.add_and_introduce(name, there.url, PASSWORD)
    d.stop()
    with Pause(mach.machine_status.__code__, _dial_of_c) as held:
        add = _start(mach.add_and_introduce, "c", c.url, PASSWORD)
        assert held.paused.wait(ANSWER_SECONDS), "C was not registered"
        with mach.registry_lock() if busy == "the registry" else exclusive_file_lock(hosts):
            held.release()
            added = add.result(2 * mach.REGISTRY_LOCK_TIMEOUT)
    return {
        "introduced": added.introduced,
        "queued": added.queued,
        "keys": {machine.name: machine.key for machine in mach.load_machines()},
        "card": mach.card_of(added.machine),
        "queued_at_the_end": mach.queued_introductions(),
        "c_at_b": _machines_at("b")["c"],
        "queued_once_b_answered": mach.queued_introductions(),
        "c": c.url,
    }


def name_another_add_is_taking(daemon: Daemons) -> dict[str, Any]:
    """Add C as ``same`` to A, which has E; add B, then D as ``same``, while C's add is held.

    C's add is held before it registers C, then at its dial; D's between its pin and its
    entry, until C's add has ended.

    Returns:
        ``introduced_by_d``: what D's add introduced; ``registered``: the URLs of A's
        registry; ``seen_by``: for E and B, how each machine it knows answers it, by
        address; ``b``, ``c``, ``d`` and ``e``: the daemons' URLs.
    """
    b, c, d, e = daemon("b"), daemon("c"), daemon("d"), daemon("e")
    mach.add_and_introduce("e", e.url, PASSWORD)
    register = Pause(mach._register.__code__, partial(_of_machine_at, c.url))
    dial = Pause(mach.machine_status.__code__, partial(_of_machine_at, c.url))
    write = Pause(mach.save_machines.__code__, partial(_write_of, d.url))
    with Pauses(register, dial, write):
        first = _start(mach.add_and_introduce, "same", c.url, PASSWORD)
        assert register.paused.wait(ANSWER_SECONDS), "C did not enrol"
        assert "not registered there" in _status_seen_by(c, e.url)
        mach.add_and_introduce("b", b.url, PASSWORD)
        register.release()
        assert dial.paused.wait(ANSWER_SECONDS), "C was not registered"
        second = _start(mach.add_and_introduce, "same", d.url, PASSWORD)
        assert write.paused.wait(ANSWER_SECONDS), "D's pin was not published"
        dial.release()
        added = first.result(ANSWER_SECONDS)
        # Each held until released: B was registered between C's enrolment and C's
        # registration, and C's add ran from its dial to its end with D's pin published
        # and D's entry not written.
        assert not (register.expired or dial.expired or write.expired)
        assert (added.introduced, added.queued) == (["e", "b"], []), added
        assert _status_seen_by(c, e.url) == "reachable"
    return {
        "introduced_by_d": second.result(ANSWER_SECONDS).introduced,
        "registered": [machine.url for machine in mach.load_machines()],
        # By address: each names them as it can.
        "seen_by": {there: dict(_machines_at(there).values()) for there in ("e", "b")},
        "b": b.url,
        "c": c.url,
        "d": d.url,
        "e": e.url,
    }


def added_again_under_another_name(daemon: Daemons) -> dict[str, Any]:
    """Add C as ``old``; add B, then remove C and add it again as ``new`` at ``localhost``.

    The add as ``old`` is held before it registers C, then at its dial until C is removed
    and registered as ``new``; the add as ``new`` at its own dial until the add as ``old``
    has ended.

    Returns:
        ``registered``: the name and URL of each machine of A's registry; ``seen_by_b``:
        how each machine B knows answers it, by address; ``b``: B's URL; ``new``: C's
        address as ``new``.
    """
    b, c = daemon("b"), daemon("c")
    new = c.url.replace("127.0.0.1", "localhost")
    register = Pause(mach._register.__code__, partial(_of_machine_at, c.url))
    old_dial = Pause(mach.machine_status.__code__, partial(_of_machine_at, c.url))
    new_dial = Pause(mach.machine_status.__code__, partial(_of_machine_at, new))
    with Pauses(register, old_dial, new_dial):
        first = _start(mach.add_and_introduce, "old", c.url, PASSWORD)
        assert register.paused.wait(ANSWER_SECONDS), "C did not enrol"
        mach.add_and_introduce("b", b.url, PASSWORD)
        register.release()
        assert old_dial.paused.wait(ANSWER_SECONDS), "C was not registered as old"
        mach.remove_and_tell("old")
        second = _start(mach.add_and_introduce, "new", new, PASSWORD)
        assert new_dial.paused.wait(ANSWER_SECONDS), "C was not registered as new"
        old_dial.release()
        replaced = first.result(ANSWER_SECONDS)
        assert (replaced.introduced, replaced.queued) == ([], []), replaced
        assert not _knows(b, replaced.machine.key)
        new_dial.release()
        introduced = second.result(ANSWER_SECONDS).introduced
        assert introduced == ["b"], introduced
        assert not (register.expired or old_dial.expired or new_dial.expired)
    return {
        "registered": [(machine.name, machine.url) for machine in mach.load_machines()],
        "seen_by_b": dict(_machines_at("b").values()),
        "b": b.url,
        "new": new,
    }


def added_while_it_dialled(daemon: Daemons) -> dict[str, Any]:
    """Add C, and add B while C's add is held at its dial; C is down while B's add ends.

    Returns:
        ``c_knows_b``: whether C's registry holds B once both adds have ended; ``queued``:
        the introductions still queued; ``c_seen_by_b``: how C answers B; ``added_c``: what
        C's add reports as introduced and as queued.
    """
    c, b = daemon("c"), daemon("b")
    c_dial = Pause(mach.machine_status.__code__, partial(_of_machine_at, c.url))
    b_meet = Pause(mach._meet.__code__, partial(_of_machine_at, b.url))
    with Pauses(c_dial, b_meet):
        first = _start(mach.add_and_introduce, "c", c.url, PASSWORD)
        assert c_dial.paused.wait(ANSWER_SECONDS), "C was not registered"
        second = _start(mach.add_and_introduce, "b", b.url, PASSWORD)
        assert b_meet.paused.wait(ANSWER_SECONDS), "B was not dialled"
        assert "not registered there" in _status_seen_by(b, c.url)
        c.stop()
        b_meet.release()
        added_b = second.result(ANSWER_SECONDS)
        assert (added_b.introduced, added_b.queued) == ([], ["c"]), added_b
        c = daemon("c")
        c_dial.release()
        added_c = first.result(ANSWER_SECONDS)
        assert not (c_dial.expired or b_meet.expired)
    return {
        "c_knows_b": _knows(c, added_b.machine.key),
        "queued": mach.queued_introductions(),
        "c_seen_by_b": _status_seen_by(b, c.url),
        "added_c": (added_c.introduced, added_c.queued),
    }


def names_back_the_machines_that_took_its_card(daemon: Daemons) -> dict[str, Any]:
    """Add B, held before it registers B, and C, held at its dial; both go down and come back.

    B's add fails its dial.  C's add, let go, is held again before it presents C to B.

    Returns:
        ``queued``: the introductions still queued once C's add has ended; ``b_knows_c``:
        whether B's registry holds C; ``b_seen_by_c``: how B answers C.
    """
    b, c = daemon("b"), daemon("c")
    b_register = Pause(mach._register.__code__, partial(_of_machine_at, b.url))
    c_dial = Pause(mach.machine_status.__code__, partial(_of_machine_at, c.url))
    present = Pause(mach._present.__code__, partial(_presenting_to, b.url))
    with Pauses(b_register, c_dial, present):
        add_b = _start(mach.add_and_introduce, "b", b.url, PASSWORD)
        assert b_register.paused.wait(ANSWER_SECONDS), "B did not enrol"
        add_c = _start(mach.add_and_introduce, "c", c.url, PASSWORD)
        assert c_dial.paused.wait(ANSWER_SECONDS), "C was not registered"
        b.stop()
        c.stop()
        b_register.release()
        failed = add_b.exception(ANSWER_SECONDS)
        assert isinstance(failed, mach.AddedUnreachableError), repr(failed)
        at_c, at_b = mach.load_machines()
        queued = mach.queued_introductions()
        assert queued == {at_c.key: [mach.card_of(at_b)], at_b.key: [mach.card_of(at_c)]}, queued
        c, b = daemon("c"), daemon("b")
        c_dial.release()
        assert present.paused.wait(ANSWER_SECONDS), "C was not presented to B"
        assert _knows(c, at_b.key) and not _knows(b, at_c.key)
        assert "not registered there" in _status_seen_by(c, b.url)
        present.release()
        introduced = add_c.result(ANSWER_SECONDS).introduced
        assert introduced == [], introduced
        assert not (b_register.expired or c_dial.expired or present.expired)
    return {
        "queued": mach.queued_introductions(),
        "b_knows_c": _knows(b, at_c.key),
        "b_seen_by_c": _status_seen_by(c, b.url),
    }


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


def entry_names_no_other_registration(daemon: Daemons, change: str) -> dict[str, Any]:
    """Add C at ``localhost`` to A, which has B; make *change* from C's dial to the add's end.

    Returns:
        ``expired``: whether the hold at the dial ended on its own; ``introduced`` and
        ``queued``: what the add reports; ``seen_by_b``: how each machine B knows answers
        it, by address; ``address``: the address C was added at.
    """
    b, c = daemon("b"), daemon("c")
    mach.add_and_introduce("b", b.url, PASSWORD)
    address = c.url.replace("127.0.0.1", "localhost")
    dial = Pause(mach.machine_status.__code__, partial(_of_machine_at, address))
    with Pauses(dial):
        add = _start(mach.add_and_introduce, "c", address, PASSWORD)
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
    return {
        "expired": dial.expired,
        "introduced": added.introduced,
        "queued": added.queued,
        "seen_by_b": dict(_machines_at("b").values()),
        "address": address,
    }


def name_given_to_another_machine_during_the_removal(daemon: Daemons) -> dict[str, Any]:
    """Add B as ``box``; remove it while B does not answer, and add C as ``box`` meanwhile.

    B is frozen from before the removal until the removal has given up telling it.

    Returns:
        ``pinned``: whether C's certificate is pinned under the name; ``answer``: the type
        of what ``box`` answers a ping afterwards; ``untold``: why B was not told;
        ``summary``: what the user reads of the removal.
    """
    b, c = daemon("b"), daemon("c")
    mach.add_and_introduce("box", b.url, PASSWORD)
    os.kill(b.pid, signal.SIGSTOP)  # B is asked to forget this machine, and looks at nothing
    try:
        removal = _start(mach.remove_and_tell, "box")
        deadline = time.monotonic() + ANSWER_SECONDS
        while mach.load_machines():
            assert time.monotonic() < deadline, "not removed"
            time.sleep(0.01)
        added = mach.add_and_introduce("box", c.url, PASSWORD)
        untold = removal.result(4 * ANSWER_SECONDS)
    finally:
        os.kill(b.pid, signal.SIGCONT)  # B goes on whatever became of the removal
    return {
        "pinned": added.machine.cert_file().exists(),
        "answer": _ask("box", {"type": "ping"}, "pong")["type"],
        "untold": untold,
        "summary": mach.removed_summary("box", untold),
    }


PROBES: dict[str, Callable[..., dict[str, Any]]] = {
    probe.__name__: probe for probe in (
        added_at_the_same_time, busy_once_registered, name_another_add_is_taking,
        added_again_under_another_name, added_while_it_dialled,
        names_back_the_machines_that_took_its_card, entry_names_no_other_registration,
        name_given_to_another_machine_during_the_removal,
    )
}
"""The probes by name, as :func:`run` is told them."""


def run(name: str, tmp: str, ports: dict[str, int], **args: str) -> None:
    """Run the probe *name* as machine A and print the page it returns, as a line of JSON.

    The body of the child process a test starts.  A probe that raises
    ends the process with its traceback and a non-zero status.  The
    daemons it started are stopped either way.

    Args:
        name: The probe, a key of :data:`PROBES`.
        tmp: The test's directory: the home of each daemon is made in it.
        ports: The port of each daemon the probe starts, by the daemon's name.
        args: The probe's own arguments.
    """
    with ExitStack() as stack:
        page = PROBES[name](partial(_start_daemon, Path(tmp), ports, stack), **args)
        mach.close_links()
    print(json.dumps(page))
