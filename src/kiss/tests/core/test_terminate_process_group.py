# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of ``processes.terminate_process_group``.

The helper is the one SIGTERM-then-SIGKILL sequence behind
``git_worktree._git`` (so git removes its ``.lock`` files) and
``web_stealth`` (the Xvfb wrapper).  It must reap a child that honours
SIGTERM, escalate to SIGKILL for one that ignores it, take the whole
process group with it, and be a no-op on a child that already exited.
"""

from __future__ import annotations

import contextlib
import os
import select
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from functools import partial

from kiss.core.processes import (
    exited_unreaped,
    kill_process_tree,
    pid_alive,
    popen_process_group,
    terminate_process_group,
)
from kiss.tests.conftest import posix_only
from kiss.tests.server.pause import Pause, on_thread

pytestmark = posix_only("SIGTERM / SIGKILL semantics and bash traps")


def _is_zombie(pid: int) -> bool:
    """Whether the process table lists *pid* as exited but not yet reaped (``ps`` state ``Z``)."""
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, timeout=10,
    ).stdout.strip()
    return state.startswith("Z")


def _wait_gone(pid: int, timeout: float = 5.0) -> bool:
    """Whether *pid* exits within *timeout* seconds.

    An orphan that exited is the zombie of whatever init adopted it
    until that init reaps it: a zombie counts as gone.
    """
    deadline = time.monotonic() + timeout
    while pid_alive(pid) and not _is_zombie(pid):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


#: A grandchild that ignores SIGTERM and prints its pid once it does.
_IGNORES_TERM = (
    "import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "print(os.getpid(), flush=True); time.sleep(60)"
)


def _read_line(fd: int, timeout: float) -> bytes:
    """Read from pipe *fd* through its first newline, all of it within *timeout* seconds."""
    deadline = time.monotonic() + timeout
    line = b""
    while not line.endswith(b"\n"):
        remaining = deadline - time.monotonic()
        assert remaining > 0 and select.select([fd], [], [], remaining)[0], "no pid was printed"
        chunk = os.read(fd, 64)  # readable: returns what is there without blocking
        assert chunk, "the pipe closed before a pid was printed"
        line += chunk
    return line


@contextlib.contextmanager
def _group_with_grandchild(
    script: str, *args: str,
) -> Iterator[tuple[subprocess.Popen[bytes], int]]:
    """Run ``bash -c script group *args`` as a group leader; yield it and the pid it prints.

    The pid line is read within 30 seconds, by a bash that reads no
    startup file (``BASH_ENV``, ``ENV``) which could print first.  On
    the way out a leader nobody has reaped yet (a failed test) is
    killed with its group and reaped; a reaped one is not signalled,
    since its pid may be a stranger's by now.  The pipe is closed
    whether or not that reap succeeds.
    """
    env = {k: v for k, v in os.environ.items() if k not in ("BASH_ENV", "ENV")}
    proc = popen_process_group(
        ["bash", "-c", script, "group", *args], stdout=subprocess.PIPE, env=env,
    )
    assert proc.stdout is not None
    try:
        yield proc, int(_read_line(proc.stdout.fileno(), 30))
    finally:
        try:
            if proc.returncode is None:
                kill_process_tree(proc)
                proc.wait(timeout=10)
        finally:
            proc.stdout.close()


def test_child_honouring_sigterm_is_reaped() -> None:
    proc = popen_process_group([sys.executable, "-c", "import time; time.sleep(60)"])
    terminate_process_group(proc)
    assert proc.returncode == -signal.SIGTERM, "not ended by the SIGTERM round"


def test_child_ignoring_sigterm_is_killed_with_its_group() -> None:
    # The shell ignores SIGTERM and so does its sleep grandchild; only
    # the SIGKILL round, sent to the whole group, ends both.
    with _group_with_grandchild("trap '' TERM; sleep 60 & echo $!; wait") as (proc, grandchild):
        assert pid_alive(grandchild)
        terminate_process_group(proc, grace=0.5)
        assert proc.returncode == -signal.SIGKILL
        assert _wait_gone(grandchild)


def test_descendant_ignoring_sigterm_is_killed_after_leader_exits() -> None:
    # Mixed disposition: the shell leader dies of SIGTERM at once, its
    # Python grandchild ignores it.  Escalation must look at the group,
    # not just the leader, or the grandchild lives on for its full 60 s.
    script = '"$1" -c "$2" & wait'
    with _group_with_grandchild(script, sys.executable, _IGNORES_TERM) as (proc, grandchild):
        assert pid_alive(grandchild)
        terminate_process_group(proc, grace=0.5)
        assert proc.returncode == -signal.SIGTERM
        assert _wait_gone(grandchild)


def test_exited_leader_stays_unreaped_while_its_group_runs_out_its_grace() -> None:
    """A leader that honoured SIGTERM is kept a zombie until its group's last signal.

    The grace wait reaped the leader first (``proc.wait``) and then
    probed the group with ``killpg(pgid, 0)``: reaped, the leader's pid
    (the group's id) is the kernel's to hand to a stranger the moment
    the group's last member is gone, so the probe, or the ``SIGKILL``
    escalation it decides, could reach a stranger's group.  A zombie
    leader keeps the id reserved: it is reaped only after that signal.

    The shell dies of SIGTERM at once; its grandchild ignores it and
    holds the group open past the grace.  The terminator is held as it
    escalates (``kill_process_tree``), its grace run out: the leader
    must be exited and still unreaped there, the grandchild alive.  The
    terminator then owns the rest, the group's ``SIGKILL`` and the reap,
    and is joined before any clean-up: while it runs, it alone reaps
    the leader, as its last act.
    """
    script = '"$1" -c "$2" & wait'
    with _group_with_grandchild(script, sys.executable, _IGNORES_TERM) as (proc, grandchild):
        terminator = threading.Thread(
            target=terminate_process_group, args=(proc, 3.0), daemon=True,
        )
        with Pause(kill_process_tree.__code__, partial(on_thread, terminator)) as escalation:
            terminator.start()
            try:
                assert escalation.paused.wait(30), "the terminator never escalated"
                assert exited_unreaped(proc), "the leader did not exit on SIGTERM in the grace"
                assert proc.returncode is None, "the leader was reaped while its group still ran"
                assert pid_alive(grandchild)
            finally:
                escalation.release()
                terminator.join(30)  # a SIGKILL and a 3 s reap: never cleaned up beside it
        assert not terminator.is_alive()
        assert proc.returncode == -signal.SIGTERM
        assert _wait_gone(grandchild)


def test_already_exited_child_is_a_no_op() -> None:
    proc = popen_process_group([sys.executable, "-c", "pass"])
    deadline = time.monotonic() + 30
    while not exited_unreaped(proc):  # left a zombie: terminate_process_group reaps it
        assert time.monotonic() < deadline, "the child did not exit"
        time.sleep(0.02)
    terminate_process_group(proc)
    assert proc.returncode == 0
