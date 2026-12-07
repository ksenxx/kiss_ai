# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the guest context and the KISS home it selects.

``kiss_home()`` is a guest's store inside that guest's context and the
machine home everywhere else; ``machine_home()`` never changes.  The
context follows a copied context, an asyncio task and a thread started
through ``run_in``, and does not follow a plain thread.

``inherit_in_threads()`` changes the whole process for good, so what it
changes is shown in a process of its own (:data:`INHERITING`), like the
daemon that calls it once.
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import json
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from kiss.core import user_context
from kiss.core.brand import HOME_DIR
from kiss.core.config import kiss_home, machine_home
from kiss.core.user_context import UserContext


def guest(root: Path, name: str) -> UserContext:
    """Return the context of the guest *name* with a store and a home under *root*."""
    return UserContext(f"{name}@example.com", root / name / "store", root / name / "home")


def seen() -> tuple[UserContext | None, Path, Path]:
    """Return what code running here sees: the context, ``kiss_home()``, ``machine_home()``."""
    return user_context.current(), kiss_home(), machine_home()


def seen_in_thread(
    target: Callable[..., object], *args: object
) -> tuple[UserContext | None, Path, Path]:
    """Return what :func:`report` reports on a new thread started with *target* and *args*."""
    reports: list[tuple[UserContext | None, Path, Path]] = []
    thread = threading.Thread(target=target, args=(*args, reports))
    thread.start()
    thread.join()
    return reports[0]


def report(reports: list[tuple[UserContext | None, Path, Path]]) -> str:
    """Append what this thread sees to *reports*."""
    reports.append(seen())
    return "reported"


@pytest.fixture
def machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ``KISS_HOME`` at a machine home of the test's own and return it."""
    home = tmp_path / "machine"
    monkeypatch.setenv("KISS_HOME", str(home))
    return home


def test_the_owner_sees_the_machine_home(machine: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Outside a guest context both homes are the machine's, as before guests existed."""
    assert seen() == (None, machine, machine)
    monkeypatch.delenv("KISS_HOME")
    assert seen() == (None, Path.home() / HOME_DIR, Path.home() / HOME_DIR)


def test_a_guest_block_sees_the_guests_store(machine: Path, tmp_path: Path) -> None:
    """``use`` selects the guest's store for its block only; blocks nest and survive errors."""
    alice, bob = guest(tmp_path, "alice"), guest(tmp_path, "bob")
    with user_context.use(alice):
        assert seen() == (alice, alice.store, machine)
        with user_context.use(bob):
            assert seen() == (bob, bob.store, machine)
        with user_context.use(None):
            assert seen() == (None, machine, machine)
        assert seen() == (alice, alice.store, machine)
    assert seen() == (None, machine, machine)
    with pytest.raises(RuntimeError, match="the block failed"), user_context.use(alice):
        raise RuntimeError("the block failed")
    assert seen() == (None, machine, machine)
    with pytest.raises(dataclasses.FrozenInstanceError):
        alice.store = bob.store  # type: ignore[misc]


def test_threads_carry_the_context_only_through_run_in(machine: Path, tmp_path: Path) -> None:
    """A thread started through ``run_in`` works for the guest; a plain thread does not.

    The second half states how Python behaves today (a new thread starts
    with an empty context: ``sys.flags.thread_inherit_context`` is 0 on
    the builds KISS runs on).  If it starts failing, threads have begun
    to inherit the context of their starter and ``run_in`` call sites
    can be revisited; nothing leaks in either case.  A process that has
    the backstops of a daemon installed (``inherit_in_threads``, for
    good: an earlier test of this process may have done it) starts a
    plain thread for its starter's guest instead, which is what is then
    expected here.
    """
    alice = guest(tmp_path, "alice")
    with user_context.use(alice):
        carried = seen_in_thread(user_context.run_in, user_context.current(), report)
        plain = seen_in_thread(report)
        for_owner = seen_in_thread(user_context.run_in, None, report)
        copied = contextvars.copy_context().run(seen)
    assert carried == (alice, alice.store, machine)
    inherits = threading.Thread.start is not user_context._thread_start
    assert plain == ((alice, alice.store, machine) if inherits else (None, machine, machine))
    assert for_owner == (None, machine, machine)
    assert copied == (alice, alice.store, machine)
    reports: list[tuple[UserContext | None, Path, Path]] = []
    assert user_context.run_in(alice, report, reports) == "reported"
    assert reports == [(alice, alice.store, machine)]
    assert seen() == (None, machine, machine)


def work_for(ctx: UserContext, barrier: threading.Barrier, results: dict[str, Path]) -> None:
    """Record ``kiss_home()`` for *ctx* once every other worker is inside its own context."""
    barrier.wait(timeout=30)
    results[ctx.user] = kiss_home()


async def handle(ctx: UserContext) -> Path:
    """Return ``kiss_home()`` as a handler of *ctx*'s command sees it after giving way."""
    with user_context.use(ctx):
        await asyncio.sleep(0.01)
        return kiss_home()


async def serve(guests: list[UserContext]) -> list[Path]:
    """Handle one command of each of *guests* at the same time on one event loop."""
    return await asyncio.gather(*(handle(ctx) for ctx in guests))


INHERITING = r"""
import asyncio, json, sys, threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from kiss.core import user_context
from kiss.core.config import kiss_home

root = Path(sys.argv[1])
alice = user_context.UserContext("alice@example.com", root / "store", root / "home")
seen = {}


def note(name, done=None):
    ctx = user_context.current()
    seen[name] = [ctx.user if ctx else "", str(kiss_home())]


def wait_and_note(name, go):
    go.wait(30)
    note(name)


def cancel(job, done):
    job.cancel()


async def from_a_coroutine():
    with user_context.use(alice):
        return str(await asyncio.get_running_loop().run_in_executor(None, kiss_home))


user_context.inherit_in_threads()
go, pool = threading.Event(), ThreadPoolExecutor(1)
owners = pool.submit(wait_and_note, "the owner's job", go)
owners.add_done_callback(partial(note, "the owner's callback"))
with user_context.use(alice):
    guests = pool.submit(wait_and_note, "the guest's job", go)
    guests.add_done_callback(partial(note, "the guest's callback"))
    owners.add_done_callback(partial(note, "the guest's callback on the owner's job"))
guests.add_done_callback(partial(note, "the owner's callback on the guest's job"))
waiting = pool.submit(note, "a job that never runs")
waiting.add_done_callback(partial(note, "the owner's callback on a job the guest cancels"))
with user_context.use(alice):
    guests.add_done_callback(partial(cancel, waiting))
go.set()
pool.shutdown(wait=True)
with user_context.use(alice):
    guests.add_done_callback(partial(note, "the guest's callback on a finished job"))
seen["a job of the guest's coroutine"] = ["", asyncio.run(from_a_coroutine())]
print(json.dumps(seen))
"""
"""A daemon that lets threads inherit the guest context, and what its jobs and callbacks see.

Its argument is the folder of the guest's store and home.  The pool has
one thread and both jobs wait, so every callback but the last is
registered on a job that has not finished: the pool's thread calls it.
The third job waits behind the two and never runs: a callback of the
guest cancels it, so its own callback is called from inside the guest's.
"""


def test_a_callback_of_a_job_runs_for_whoever_registered_it(machine: Path, tmp_path: Path) -> None:
    """With inheritance on, a guest's callback sees the guest's store like the guest's job does.

    The thread of a pool calls the callbacks of a job when the job has
    ended, by then for nobody: a guest's callback must not get the
    machine home there, nor the owner's callback the guest's store.
    Whoever cancels a job calls its callbacks as well, a guest's
    callback here: the owner's callback is the owner's there too.
    """
    done = subprocess.run(
        [sys.executable, "-c", INHERITING, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    guests, owners = ["alice@example.com", str(tmp_path / "store")], ["", str(machine)]
    assert json.loads(done.stdout.splitlines()[-1]) == {
        "the owner's job": owners,
        "the owner's callback": owners,
        "the guest's job": guests,
        "the guest's callback": guests,
        "the guest's callback on the owner's job": guests,
        "the owner's callback on the guest's job": owners,
        "the owner's callback on a job the guest cancels": owners,
        "the guest's callback on a finished job": guests,
        "a job of the guest's coroutine": ["", str(tmp_path / "store")],
    }


def test_two_guests_at_once_see_their_own_stores(machine: Path, tmp_path: Path) -> None:
    """Guests working at the same time, on threads and on one event loop, never mix."""
    guests = [guest(tmp_path, name) for name in ("alice", "bob", "carol")]
    barrier = threading.Barrier(len(guests))
    results: dict[str, Path] = {}
    threads = [
        threading.Thread(target=user_context.run_in, args=(ctx, work_for, ctx, barrier, results))
        for ctx in guests
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == {ctx.user: ctx.store for ctx in guests}
    assert asyncio.run(serve(guests)) == [ctx.store for ctx in guests]
    assert seen() == (None, machine, machine)
