# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Registry edits leave nothing behind: no staged pin, no link or login for a removed machine.

Audit 2026-10-30 (S9).

``add_and_introduce`` stages the certificate of a daemon it reaches directly
in a hidden ``.<name>.pem.<pid>.<hex>.new`` beside the pins, for the
link it enrols through.  A Stop (an injected ``KeyboardInterrupt``: the
``/machine add`` tool runs on the task thread) during that link's
handshake, or any error after it (the registry lock busy for a minute),
left the staged file in ``$KISS_HOME/machines/`` for good.  The staged
file now goes however the enrolment ends, before the machine is
registered.

A :class:`Machine` read just before a ``/machine remove`` (a CHATS
refresh's pool thread, a ``/machine list`` status check) re-created
the removed machine's cached link, with an authenticated socket, after
the removal's sweep (:func:`close_links`) had run, and nothing closed
it until the next registry write or the daemon's exit.  ``link_for``
refuses a machine the registry no longer holds; the registry is read
after the link is cached and the sweep runs after the registry is
written, so a removal either shows in that read or sweeps what was
cached.

An entry an older version wrote has no key: its first dial enrols this
machine there (over ssh, or with the password that version stored) and
registers the entry again with its key.  A dial of such an entry that
was removed logs in nowhere.  A registry write that lands during the
enrolment (the entry's removal, or the same enrolment ending first on
another lane) retires the link that is still enrolling: neither thread
waits out the registry lock for the other, and a removal is not undone
by the enrolment.

The registry and its lock file are shared with other processes (the
daemon, every task that runs ``/machine``), and a write of another
process retires no link of this one.  The dial that enrols an older
version's entry therefore reads the registry itself: before the
enrolment (the entry may have its key by now) and again once it holds
the lock (the entry may be gone).  While another process holds the
lock, the dial asks for it a slice at a time, for
:data:`REGISTRY_LOCK_TIMEOUT` seconds at most, and ``/machine remove``
gives up after the same time.  The other process is played by the test:
it writes ``machines.json`` and holds the real lock file.

The windows are landed deterministically with :class:`Pause`
(instrumentation that holds a thread at a function's entry; nothing is
replaced) against a REAL remote daemon in its own process.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import CodeType
from typing import Any

import pytest

from kiss.agents.seas.machine.machine_sea import machine_remove
from kiss.agents.sorcar import machines as mach
from kiss.core.file_lock import exclusive_file_lock
from kiss.server.task_runner import inject_keyboard_interrupt
from kiss.tests.agents.sorcar.test_machines import _install_fake_ssh, fake_ssh_only
from kiss.tests.remote_daemon import RemoteDaemon, require_test_home, start_remote_daemon
from kiss.tests.server.pause import Pause


@pytest.fixture(scope="module")
def remote(tmp_path_factory: pytest.TempPathFactory) -> Iterator[RemoteDaemon]:
    """A password-protected daemon in its own process."""
    daemon = start_remote_daemon(tmp_path_factory.mktemp("remote-home"), password="secret-1")
    yield daemon
    daemon.stop()


@pytest.fixture(autouse=True)
def _empty_registry() -> Iterator[None]:
    """Every test starts and ends with no registered machine and no cached link.

    A test that failed inside its Pause or lock window skipped its
    joins: its workers (released when the window closed) are reaped
    here, before the registry is cleared under them.  Only the workers
    the test started are waited for, and one still running fails the
    test instead of having the registry cleared under it.
    """
    require_test_home()
    mach.save_machines([])
    before = set(threading.enumerate())
    yield
    running = []
    for thread in set(threading.enumerate()) - before:
        if thread.name in {"adder", "remover", "dialler", "writer"}:
            thread.join(2 * mach.REGISTRY_LOCK_TIMEOUT)
            if thread.is_alive():
                running.append(thread.name)
    assert running == [], f"workers of the test still run: {running}"
    mach.save_machines([])


def _on_thread(name: str) -> Any:
    """Return a :class:`Pause` matcher that holds only the thread called *name*."""
    return lambda _local: threading.current_thread().name == name


def _through_the_staged_pin(frame_locals: dict[str, Any]) -> bool:
    """Whether the adder is about to enrol through the link that verifies with the staged pin.

    ``add_and_introduce`` first tries the system's trust store, with the
    staged file missing; the remote daemon's own CA is not in it, so
    the pin is fetched and staged for a second link.
    """
    return (
        threading.current_thread().name == "adder"
        and frame_locals["link"]._cert_file.exists()
    )


def _run(outcome: dict[str, object], fn: Any, *args: Any) -> None:
    """Call *fn*, recording its result or the exception it ended with."""
    try:
        outcome["result"] = fn(*args)
    except BaseException as exc:  # noqa: BLE001 - the interrupt is the outcome
        outcome["error"] = exc


def _staged(name: str) -> list[Path]:
    """Return the staged certificates of machine *name* still on disk."""
    return sorted((mach.machine_home() / mach.MACHINE_CERTS_DIR).glob(f".{name}.pem.*.new"))


@pytest.mark.parametrize(
    ("where", "matching", "staged"),
    [
        (mach._enrol_through.__code__, _through_the_staged_pin, 1),
        # The enrolment is over by the time the machine is registered:
        # its staged pin went with it.
        (mach.registry_lock.__wrapped__.__code__, _on_thread("adder"), 0),  # type: ignore[attr-defined]
    ],
    ids=["during the handshake", "waiting for the registry lock"],
)
def test_a_stop_during_add_machine_leaves_no_staged_pin(
    remote: RemoteDaemon, where: CodeType, matching: Any, staged: int,
) -> None:
    outcome: dict[str, object] = {}
    adder = threading.Thread(
        target=_run, args=(outcome, mach.add_and_introduce, "stagedbox", remote.url, "secret-1"),
        name="adder",
    )
    with Pause(where, matching) as held:
        adder.start()
        assert held.paused.wait(30), "add_and_introduce never got there"
        assert len(_staged("stagedbox")) == staged
        assert adder.ident is not None
        assert inject_keyboard_interrupt(adder.ident) == 1
    adder.join(30)
    assert not adder.is_alive()
    assert isinstance(outcome.get("error"), KeyboardInterrupt), outcome
    assert _staged("stagedbox") == []
    assert mach.find_machine("stagedbox") is None
    assert not mach.Machine("stagedbox", remote.url).cert_file().exists()


def test_a_machine_read_before_its_removal_gets_no_link_after_the_sweep(
    remote: RemoteDaemon,
) -> None:
    machine = mach.add_and_introduce("stalebox", remote.url, "secret-1").machine
    mach.link_for(machine).request({"type": "ping"}, "pong")
    outcome: dict[str, object] = {}
    remover = threading.Thread(
        target=_run, args=(outcome, mach.remove_and_tell, "stalebox"), name="remover",
    )
    # remove_and_tell's first cert_file() call is for the link that asks
    # the machine to forget this one, after the registry write and its
    # sweep and before the pin's unlink: the audit's window.
    with Pause(mach.Machine.cert_file.__code__, _on_thread("remover")) as held:
        remover.start()
        assert held.paused.wait(30), "remove_and_tell never got past the registry write"
        assert mach.load_machines() == []
        assert machine.cert_file().is_file(), "the pin is still there"
        link = mach.link_for(machine)
        with pytest.raises(mach.MachineError, match="the machine registry changed, try again"):
            link.request({"type": "ping"}, "pong")
        assert link._ws is None
        assert [key for key in mach._links if key[0] == "stalebox"] == []
    remover.join(30)
    assert not remover.is_alive()
    assert outcome.get("result") is not None, outcome
    assert not machine.cert_file().exists()


@fake_ssh_only
def test_a_status_check_of_a_removed_ssh_machine_logs_in_nowhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_ssh(tmp_path, monkeypatch, tmp_path / "far-home")
    logins = tmp_path / "logins"
    monkeypatch.setenv("FAKE_SSH_LOG", str(logins))
    # An older version's entry: its first dial enrols over an ssh login.
    far = mach.Machine("far", ssh="ksen@far.example.org")
    mach.save_machines([far])
    # Removed (another thread's /machine remove) after `far` was read.
    mach.save_machines([])
    status = mach.machine_status(far)
    assert status == (
        "far (ssh ksen@far.example.org) was added by an older version and could not be "
        "enrolled: far: the machine registry changed, try again"
    )
    assert not logins.exists(), "an ssh login was started for the removed machine"
    assert mach.load_machines() == []


def _older_versions_entry(remote: RemoteDaemon, name: str) -> mach.Machine:
    """Register *remote* as *name* the way an older version did; return the entry.

    Such an entry holds the daemon's remote password and no key, and
    has the daemon's certificate pinned.
    """
    added = mach.add_and_introduce(name, remote.url, "secret-1").machine
    pin = added.cert_file().read_bytes()
    assert mach.remove_and_tell(name) is not None
    added.cert_file().write_bytes(pin)
    legacy = mach.Machine(name, remote.url, password="secret-1")
    mach.save_machines([legacy])
    return legacy


def _first_dial_overtaken(
    legacy: mach.Machine, lane: str, fn: Any, *args: Any,
) -> tuple[dict[str, object], dict[str, object], float]:
    """Ping *legacy* on *lane* and let ``fn(*args)`` write the registry while the dial enrols.

    The dial is held where it begins to enrol the entry, under its
    link's lock, until the registry no longer holds the entry as the
    older version wrote it.

    Returns:
        How the ping and ``fn`` ended (:func:`_run`), and the seconds
        both took from the moment the dial went on.
    """
    link = mach.link_for(legacy, lane)
    dialled: dict[str, object] = {}
    written: dict[str, object] = {}
    dialler = threading.Thread(
        target=_run, args=(dialled, link.request, {"type": "ping"}, "pong"), name="dialler",
    )
    writer = threading.Thread(target=_run, args=(written, fn, *args), name="writer")
    with Pause(mach._enrol_entry.__code__, _on_thread("dialler")) as held:
        dialler.start()
        assert held.paused.wait(30), "the dial never began to enrol the entry"
        writer.start()
        deadline = time.monotonic() + 30
        while legacy in mach.load_machines() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert legacy not in mach.load_machines(), "the registry was never written"
        released = time.monotonic()
    # Both end whatever the outcome: no thread outlives the test.
    for thread in (dialler, writer):
        thread.join(2 * mach.REGISTRY_LOCK_TIMEOUT)
        assert not thread.is_alive()
    return dialled, written, time.monotonic() - released


def _said(outcome: dict[str, object]) -> str:
    """Return what a request run by :func:`_run` ended with: its reply's type, or its error."""
    reply = outcome.get("result")
    return str(reply["type"]) if isinstance(reply, dict) else str(outcome.get("error"))


def test_removing_an_older_versions_entry_does_not_wait_for_the_registry_it_holds(
    remote: RemoteDaemon,
) -> None:
    """A removal during the enrolment of an older version's entry ends with that enrolment.

    The entry is enrolled inside its first dial, under the link's lock,
    and registered with its key at the end; the removal retires that
    link while it holds the registry lock.  Each waited for the lock the
    other held, until the registry lock's minute was up.
    """
    legacy = _older_versions_entry(remote, "oldbox")
    dialled, removed, took = _first_dial_overtaken(legacy, "", mach.remove_and_tell, "oldbox")
    assert took < mach.REGISTRY_LOCK_TIMEOUT / 2
    assert removed.get("result") is not None, removed
    assert "the machine registry changed, try again" in _said(dialled)
    assert mach.load_machines() == []
    assert not legacy.cert_file().exists()
    assert [key for key in mach._links if key[0] == "oldbox"] == []


def test_two_lanes_enrolling_an_older_versions_entry_do_not_wait_for_each_other(
    remote: RemoteDaemon,
) -> None:
    """The lane that registers the enrolled entry first does not hold the other for a minute.

    The CHATS refresh and the MACHINES subpanel dial a machine at the
    same moment, each on its lane.  The lane that enrols an older
    version's entry first registers it with its key, which retires the
    other lane's link while that one still enrols under its lock: the
    same wait of each for the other's lock, with nobody removing
    anything.
    """
    legacy = _older_versions_entry(remote, "twolanes")
    first = mach.link_for(legacy)
    dialled, answered, took = _first_dial_overtaken(
        legacy, "panels", first.request, {"type": "ping"}, "pong",
    )
    assert took < mach.REGISTRY_LOCK_TIMEOUT / 2
    assert _said(answered) == "pong"
    # The lane that was overtaken answers as well, or fails the way a
    # link the registry change retired does.
    late = _said(dialled)
    assert late == "pong" or "the machine registry changed, try again" in late
    (enrolled,) = mach.load_machines()
    assert enrolled.key and enrolled == mach.Machine("twolanes", remote.url, key=enrolled.key)
    for lane in ("", "panels"):
        assert mach.link_for(enrolled, lane).request({"type": "ping"}, "pong")["type"] == "pong"


def _lock_file() -> Path:
    """Return the registry's lock file, which every process that edits the registry holds."""
    return mach.machines_file().with_suffix(".lock")


def _written_by_another_process(machines: list[mach.Machine]) -> None:
    """Make the registry file hold *machines*, as a write of another process leaves it.

    ``mach.save_machines`` would also retire this process's links to
    the machines whose entry changed; another process's write changes
    the file and nothing else here.
    """
    entries = [{field: value for field, value in asdict(m).items() if value} for m in machines]
    path = mach.machines_file()
    staged = path.with_name(f"{path.name}.other-process")
    staged.write_text(json.dumps({"machines": entries}, indent=2))
    staged.replace(path)


@contextmanager
def _registry_locked_during_the_first_dial(
    legacy: mach.Machine, dialled: dict[str, object],
) -> Iterator[threading.Thread]:
    """Hold the registry lock, as another process does, across the first dial of *legacy*.

    The lock is taken before the dial starts.  The block runs once the
    dial has enrolled the entry and asks for the lock, and gets the
    dial's thread.  The lock is free when the block ends, and the
    dial's request must end soon after that (in *dialled*, as
    :func:`_run` records it).
    """
    link = mach.link_for(legacy)
    dialler = threading.Thread(
        target=_run, args=(dialled, link.request, {"type": "ping"}, "pong"), name="dialler",
    )
    asking = Pause(
        mach.registry_lock.__wrapped__.__code__,  # type: ignore[attr-defined]
        _on_thread("dialler"),
    )
    with exclusive_file_lock(_lock_file()):
        with asking:
            dialler.start()
            assert asking.paused.wait(30), "the dial never asked for the registry lock"
        yield dialler
    freed = time.monotonic()
    dialler.join(mach.REGISTRY_LOCK_TIMEOUT)
    assert not dialler.is_alive()
    assert time.monotonic() - freed < mach.REGISTRY_LOCK_TIMEOUT / 2, "the dial waited on"


def _timed(took: dict[str, float], outcome: dict[str, object], fn: Any, *args: Any) -> None:
    """:func:`_run`, which also records under the thread's name the seconds the call took."""
    started = time.monotonic()
    _run(outcome, fn, *args)
    took[threading.current_thread().name] = time.monotonic() - started


def test_a_link_made_before_another_process_enrolled_its_entry_takes_the_registrys_key(
    remote: RemoteDaemon,
) -> None:
    """A link to an older version's entry dials with the key another process registered since.

    Whichever process dials such an entry first enrols it and registers
    it with its key.  A link another process made before that still
    holds the entry without the key: its dial takes the entry the
    registry holds now and enrols nothing.  The password of the entry
    the link was made for is not the daemon's here: an enrolment would
    be refused, and the request would fail.
    """
    # The other process's enrolment, done ahead: the daemon knows this
    # machine's key, and `keyed` is the entry that process registers.
    keyed = mach.add_and_introduce("keyedbox", remote.url, "secret-1").machine
    legacy = mach.Machine("keyedbox", remote.url, password="not-the-password")
    _written_by_another_process([legacy])
    link = mach.link_for(legacy)
    _written_by_another_process([keyed])
    before = mach.machines_file().read_bytes()
    assert link.request({"type": "ping"}, "pong")["type"] == "pong"
    assert link.machine == keyed
    assert mach.machines_file().read_bytes() == before, "the dial wrote the registry"


def test_an_older_versions_entry_is_registered_once_the_registry_lock_is_free(
    remote: RemoteDaemon,
) -> None:
    """The first dial of an older version's entry waits for a registry another process holds.

    The entry is enrolled first, then registered with its key under
    the registry lock.  While another process holds that lock (a task
    that adds a machine) the dial asks for it again and again, a slice
    at a time: the request it carries is answered soon after the lock
    is free, and not before.
    """
    legacy = _older_versions_entry(remote, "waitbox")
    dialled: dict[str, object] = {}
    with _registry_locked_during_the_first_dial(legacy, dialled) as dialler:
        # The dial's first slice runs out with the entry enrolled: it asks for the lock again.
        asking_again = Pause(
            mach.registry_lock.__wrapped__.__code__,  # type: ignore[attr-defined]
            _on_thread("dialler"),
        )
        with asking_again:
            assert asking_again.paused.wait(30), "the dial did not ask for the lock again"
            assert dialler.is_alive() and dialled == {}, "answered while the registry was locked"
            assert mach.load_machines() == [legacy]
    assert _said(dialled) == "pong"
    (enrolled,) = mach.load_machines()
    assert enrolled.key and enrolled == mach.Machine("waitbox", remote.url, key=enrolled.key)


def test_an_entry_another_process_removed_during_its_enrolment_stays_removed(
    remote: RemoteDaemon,
) -> None:
    """The enrolment of an older version's entry does not undo its removal by another process.

    The other process holds the registry lock while it removes the
    entry, and retires no link of this process.  The dial, which has
    enrolled the entry meanwhile, learns of the removal when it gets
    the lock and reads the registry again: it registers nothing and
    fails like a link the change retired.

    The daemon has enrolled this machine by then and keeps its key:
    the removal of an entry without a key asks no machine to forget
    this one, and the dial does not take its enrolment back.
    """
    legacy = _older_versions_entry(remote, "gonebox")
    dialled: dict[str, object] = {}
    with _registry_locked_during_the_first_dial(legacy, dialled):
        _written_by_another_process([])
    assert _said(dialled) == (
        f"gonebox ({remote.url}) was added by an older version and could not be enrolled: "
        "gonebox: the machine registry changed, try again"
    )
    assert mach.load_machines() == []


def test_a_registry_locked_for_its_whole_timeout_fails_the_enrolment_and_the_removal(
    remote: RemoteDaemon,
) -> None:
    """Whoever waits for a registry that stays locked gives up at the timeout, with the busy text.

    Two wait through the same held minute (:data:`REGISTRY_LOCK_TIMEOUT`
    as the product has it): the first dial of an older version's entry,
    whose enrolment cannot be registered, and ``/machine remove``
    (``machine_sea.machine_remove``, which waits here, beside the dial,
    so that the suite pays for the minute once).  Neither changes the
    registry, and the entry enrols at its next dial.
    """
    legacy = _older_versions_entry(remote, "busybox")
    link = mach.link_for(legacy)
    dialled: dict[str, object] = {}
    removed: dict[str, object] = {}
    took: dict[str, float] = {}
    waiting = [
        threading.Thread(
            target=_timed, args=(took, dialled, link.request, {"type": "ping"}, "pong"),
            name="dialler",
        ),
        threading.Thread(
            target=_timed, args=(took, removed, machine_remove, "busybox"), name="remover",
        ),
    ]
    with exclusive_file_lock(_lock_file()):
        for thread in waiting:
            thread.start()
        for thread in waiting:
            thread.join(2 * mach.REGISTRY_LOCK_TIMEOUT)
            assert not thread.is_alive()
    assert removed == {"result": "Not removed: the machine registry is busy, try again"}
    assert _said(dialled) == (
        f"busybox ({remote.url}) was added by an older version and could not be enrolled: "
        "the machine registry is busy, try again"
    )
    for waited in (took["dialler"], took["remover"]):
        assert mach.REGISTRY_LOCK_TIMEOUT <= waited < 1.5 * mach.REGISTRY_LOCK_TIMEOUT
    assert mach.load_machines() == [legacy]
    assert mach.machine_status(legacy) == "reachable"
    (enrolled,) = mach.load_machines()
    assert enrolled.key and not enrolled.password
