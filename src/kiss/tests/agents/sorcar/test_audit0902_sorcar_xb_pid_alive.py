# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-09-02 (cross-boundary): one shared ``pid_alive`` helper.

Three modules carried their own "is this pid alive" probe with
divergent semantics:

* ``git_worktree.GitWorktreeOps._pid_alive`` (since removed: its one
  caller, ``_owner_alive``, calls the shared probe directly) — ``pid <= 0`` -> False,
  ``ProcessLookupError`` -> False, any other ``OSError`` -> True;
* ``web_use_tool._pid_alive`` — no ``pid <= 0`` guard (so ``os.kill(0, 0)``
  signalled the caller's own process group and answered True),
  ``PermissionError`` -> True, other ``OSError`` -> False;
* ``web_server._is_pid_alive`` — ``pid <= 0`` -> False,
  ``ProcessLookupError`` -> False, ``PermissionError`` -> True, other
  ``OSError`` -> False.

The single :func:`kiss.core.processes.pid_alive` now
carries the ``web_server`` semantics and every call site delegates
to it.  These tests probe real processes: a live child, a reaped
child, pid ``0`` / ``-1``, and (when signalling it is denied) pid ``1`` for the
``PermissionError`` branch.

The ``except OSError`` fallthrough (an ``OSError`` that is neither
``ProcessLookupError`` nor ``PermissionError``, e.g. ``EINVAL`` from
an exotic platform) cannot be triggered from user space on Linux
without test doubles, so it is left uncovered here on purpose.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from kiss.agents.sorcar import web_use_tool
from kiss.core.processes import pid_alive
from kiss.server import web_server
from kiss.tests.conftest import posix_only

# The child leaves a member behind in the process group it leads: its own child, which
# stays until its stdin closes.  (Windows has no fork and needs none: see held_reaped_pid.)
_LEAVE_AN_HEIR = (
    "import os, sys\nif hasattr(os, 'fork') and os.fork() == 0:\n    sys.stdin.read()\n"
)


def _spawn(code: str, **popen: Any) -> subprocess.Popen[Any]:
    """Start an isolated child interpreter (no site setup to stall on)."""
    return subprocess.Popen([sys.executable, "-I", "-S", "-c", code], **popen)


def _reap(proc: subprocess.Popen[bytes]) -> None:
    """Kill and reap *proc* with a bound, so a stuck child cannot hang the test."""
    proc.kill()
    proc.wait(timeout=30)


def reaped_pid() -> int:
    """The pid of a child that exited and was reaped; one that does not exit is killed and reaped.

    Either way the child is reaped before this returns or raises.
    """
    proc = _spawn("pass")
    try:
        proc.wait(timeout=30)
    finally:
        _reap(proc)
    return proc.pid


@contextlib.contextmanager
def held_reaped_pid() -> Iterator[int]:
    """Yield the pid of a reaped child, a number no new process can take inside the block.

    The child led a process group that outlives it, and POSIX keeps a process
    ID out of use while a process group with that ID exists; on Windows the
    open process handle does the same.  The group ends with the block: its
    last member exits once its stdin, held here, is closed, and the end of
    its stdout is awaited.
    """
    leader = _spawn(
        _LEAVE_AN_HEIR, stdin=subprocess.PIPE, stdout=subprocess.PIPE, process_group=0,
    )
    try:
        leader.wait(timeout=30)
        yield leader.pid
    finally:
        try:
            _reap(leader)
        finally:
            leader.communicate(timeout=30)


def assert_reaped_pid_is_refused(probe: Callable[[int], object]) -> None:
    """Assert *probe* answers falsy for the pid of a child that exited and was reaped.

    The number names no process while the probe runs (:func:`held_reaped_pid`),
    so a truthy answer is the probe's own, never a new process that took it.
    """
    with held_reaped_pid() as pid:
        assert not probe(pid), f"reaped pid {pid} reported alive"


def test_live_child_is_alive() -> None:
    """A sleeping child we own is reported alive."""
    proc = _spawn("import time; time.sleep(30)")
    try:
        assert pid_alive(proc.pid) is True
    finally:
        _reap(proc)


def test_reaped_child_is_dead() -> None:
    """A child that exited and was waited on is a ``ProcessLookupError``."""
    assert_reaped_pid_is_refused(pid_alive)


@posix_only("a process group reserves its leader's pid")
def test_a_held_reaped_pid_names_a_group_and_no_process() -> None:
    """Inside the block the leader is gone and its group lives on, so the number stays taken."""
    with held_reaped_pid() as pid:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        os.killpg(pid, 0)  # raises unless a group with that ID exists


def test_a_probe_that_reports_a_reaped_pid_alive_fails() -> None:
    """One truthy answer is a failure: the held number cannot be another process's."""
    with pytest.raises(AssertionError, match="reported alive"):
        assert_reaped_pid_is_refused(bool)


def test_self_is_alive() -> None:
    """The calling process is trivially alive."""
    assert pid_alive(os.getpid()) is True


def test_non_positive_pids_are_dead() -> None:
    """``0`` (own process group) and ``-1`` (every process) are never 'alive'."""
    assert pid_alive(0) is False
    assert pid_alive(-1) is False


@posix_only("pid 1 PermissionError probe via os.kill(1, 0)")
def test_foreign_owned_process_is_alive() -> None:
    """pid 1 belongs to another user: ``PermissionError`` still means alive."""
    try:
        os.kill(1, 0)
    except PermissionError:
        pass
    else:
        pytest.skip("this host lets us signal pid 1: no PermissionError branch")
    assert pid_alive(1) is True


def test_call_sites_share_the_helper() -> None:
    """The former per-module probes are now the shared helper itself."""
    assert web_use_tool._pid_alive is pid_alive
    assert web_server._is_pid_alive is pid_alive
