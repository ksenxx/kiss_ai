# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``machines``' locks survive the runner's Stop injection on a task thread.

The ``/machine`` SEA's tools run on the agent's task thread:
``add_and_introduce`` and ``machine_status`` take a :class:`MachineLink`'s
lock (``request``, ``close``), ``add_and_introduce`` / ``remove_and_tell``
write the registry, which retires every cached link
(``_links_lock``).  The Stop watchdog delivers
``KeyboardInterrupt`` to that thread with ``PyThreadState_SetAsyncExc``;
a thread blocked in a contended ``acquire`` receives it at the check
point right after ``__enter__`` returns, outside the ``with`` block
(CPython gh-74174), so a plain ``with lock:`` there leaked the lock for
good: a link's lock hung that task's ``finally: link.close()`` (the
task never ended), ``_links_lock`` hung every later CHATS refresh and
remote tab.  Each site therefore goes through
:func:`~kiss.core.locked.locked_call` on a reentrant lock.

Each hammer runs in a child process (a leaked lock would wedge the
pytest process): a contender thread holds the lock half the time so
the worker's ``acquire`` really blocks, and the worker loops one real
path while hundreds of interrupts are injected into it.  The machine
is registered with a key at a localhost port that refuses every
connect for the whole test (``refusing_port``: no network, no peer),
so the paths are the lock sites and nothing else.  The test fails on
the pre-fix ``with`` sites and passes on the fixed ones.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path

import pytest

from kiss.agents.sorcar import machine_channel
from kiss.agents.sorcar import machines as mach
from kiss.core import pqc
from kiss.tests.lock_injection import hammer, run_in_child


def _request_and_close(link: mach.MachineLink) -> None:
    """``MachineLink.request`` then ``close`` on a cached link: ``machine_status``'s path."""
    try:
        link.request({"type": "ping"}, "pong", timeout=1.0)
    except mach.MachineError:
        pass
    finally:
        link.close()


def _link_and_close_all(machine: mach.Machine) -> None:
    """``link_for`` then ``close_links``: both registry locks and the link's."""
    mach.link_for(machine)
    mach.close_links()


_PATHS = ("close_links", "link_for", "request", "retire", "status")


def run_hammer(name: str, port: int) -> None:
    """Child-process body: hammer the path *name* and check the locks stay free.

    The machine's address is ``127.0.0.1:<port>``, a port the parent
    keeps refusing every connect until this child is over.
    """
    url = f"https://127.0.0.1:{port}"
    machine = mach.Machine(
        name="x", url=url, key=machine_channel.encoded(pqc.new_sign_key().public),
    )
    mach.save_machines([machine])  # link_for caches the links of registered machines only
    locks: dict[str, object] = {"_links_lock": mach._links_lock}
    contended: object | None = mach._links_lock
    driver: Callable[[], object]
    if name in ("request", "retire"):
        link = mach.link_for(machine)
        # ``retire`` is ``close_links``'s per-link step.
        driver = functools.partial(_request_and_close, link) if name == "request" else link.retire
        contended = locks["link"] = link._lock
    elif name == "status":
        # ``machine_status`` opens a private link per call, so nothing can contend it.
        driver = functools.partial(mach.machine_status, machine)
        contended = None
    elif name == "link_for":
        driver = functools.partial(mach.link_for, machine)
    else:
        driver = functools.partial(_link_and_close_all, machine)
    # The locks are checked once the contender is gone: it holds them most of the time.
    hammer(driver, locks, contend=contended)
    # The registry and the links still work afterwards: the next task's
    # ``/machine list`` gets its answer.
    assert mach.machine_status(machine).startswith(f"x ({url}) is unreachable: ")
    mach.link_for(machine)
    mach.close_links()
    assert mach._links == {}


@pytest.mark.parametrize("name", _PATHS)
def test_machines_locks_survive_injection(name: str, tmp_path: Path, refusing_port: int) -> None:
    """No lock site a task thread reaches in ``machines`` leaks under injection."""
    # The child keeps its registry in *tmp_path*.
    run_in_child(__name__, f"run_hammer({name!r}, {refusing_port})", 180, KISS_HOME=str(tmp_path))


if __name__ == "__main__":
    pytest.main([__file__])
