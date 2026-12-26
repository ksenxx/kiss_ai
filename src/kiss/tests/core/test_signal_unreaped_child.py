# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of :func:`kiss.core.processes.signal_unreaped_child`.

The helper signals a child only while it is this process's unreaped
child, so a pid another thread's wait has reaped (and the kernel may
have handed to a stranger) is never signalled.  Every child is a real
subprocess.

Not reproducible end to end: the window between the ownership check
and the signal, which the pidfd closes on Linux (a stranger would have
to take the pid in that microsecond); and that a zombie is not
signalled, since a signal to a zombie has no effect to observe (the
zombie test checks what it can: the helper still reports the child as
the caller's to reap).
"""

from __future__ import annotations

import errno
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from kiss.core.processes import exit_status_unreaped, signal_unreaped_child
from kiss.tests.conftest import source_pinned_env

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX wait semantics")


def _end(proc: subprocess.Popen[bytes]) -> None:
    """Kill and reap *proc* unless it has been reaped, waiting for it at most ten seconds."""
    if proc.returncode is None:
        proc.kill()
        proc.wait(timeout=10)


# Runs ``setup``, then ``call`` with a Stop injected into the (only) thread
# as the C call after which a new pidfd is open returns, then ``teardown``
# whatever ``call`` raised, and prints whether the Stop was injected and
# raised and which pidfds ``call`` left open.
_STOP_AS_A_PIDFD_OPENS = """
import contextlib, json, os, sys, threading
from kiss.core.tool_interrupt import inject_async_exception

def open_pidfds():
    found = set()
    for name in os.listdir("/proc/self/fd"):
        with contextlib.suppress(OSError):  # the listing's own descriptor is closed by now
            if os.readlink(f"/proc/self/fd/{name}") == "anon_inode:[pidfd]":
                found.add(int(name))
    return found

exec(sys.argv[1])
before = open_pidfds()
injected = raised = False

def hook(frame, event, arg):
    global injected
    if event == "c_return" and not injected and open_pidfds() - before:
        injected = True
        inject_async_exception(threading.get_ident(), KeyboardInterrupt)

sys.setprofile(hook)
try:
    exec(sys.argv[2])
except KeyboardInterrupt:
    raised = True
finally:
    sys.setprofile(None)
    left = sorted(open_pidfds() - before)
    exec(sys.argv[3])
print(json.dumps([injected, raised, left]))
"""


def pidfds_left_by_a_stop(setup: str, call: str, teardown: str = "") -> set[int]:
    """Run *call* with a Stop injected as its first pidfd opens; the pidfds it left open.

    The Stop is injected as the C call that opened the descriptor
    returns, so it is raised at the check that ends that call: the place
    where a caller that has the descriptor in no name of its own yet
    loses it.  Both statements run in a fresh Python process (*setup*
    first, untimed) whose only thread is the one running *call*: a
    pidfd that appears there during *call* is one *call* opened, never
    another thread's.  *teardown* runs once the pidfds are counted,
    however *call* ended (it reaps what *setup* started).  The process
    imports this checkout's ``kiss`` (:func:`source_pinned_env`), not
    another installation's.  Fails when *call* opens no pidfd (no Stop is
    injected then) or the Stop is not raised out of it.
    """
    run = subprocess.run(
        [sys.executable, "-c", _STOP_AS_A_PIDFD_OPENS, setup, call, teardown],
        capture_output=True, text=True, timeout=60, env=source_pinned_env(),
    )
    assert run.returncode == 0, run.stderr
    injected, raised, left = json.loads(run.stdout)
    assert injected, "the call opened no pidfd"
    assert raised, "the Stop was not raised out of the call"
    return set(left)


def test_a_running_child_is_signalled_and_left_for_the_caller_to_reap() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert signal_unreaped_child(proc.pid, signal.SIGKILL) is True
        assert proc.wait(timeout=10) == -signal.SIGKILL
    finally:
        _end(proc)


def test_a_stopped_child_is_running_not_exited_and_is_signalled() -> None:
    """A SIGSTOPped child has not exited: it is signalled and its status stays None.

    macOS answers ``waitid(WEXITED | WNOHANG | WNOWAIT)`` for a stopped
    child too (``CLD_STOPPED``); taken for an exit, the frozen Playwright
    driver was never killed and the browser close waited for it.
    """
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        os.kill(proc.pid, signal.SIGSTOP)
        deadline = time.monotonic() + 10
        # Observed without consuming the stop notice, which the checks below must see.
        while os.waitid(os.P_PID, proc.pid, os.WSTOPPED | os.WNOHANG | os.WNOWAIT) is None:
            assert time.monotonic() < deadline, "the child did not stop"
            time.sleep(0.02)
        assert exit_status_unreaped(proc) is None, "a stopped child counted as exited"
        assert signal_unreaped_child(proc.pid, signal.SIGKILL) is True
        assert proc.wait(timeout=10) == -signal.SIGKILL
    finally:
        _end(proc)


def test_an_exited_unreaped_child_is_still_the_callers_to_reap() -> None:
    """A zombie keeps its pid, so the helper reports it as the caller's, with its status."""
    proc = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"])
    try:
        deadline = time.monotonic() + 10
        while exit_status_unreaped(proc) is None:
            assert time.monotonic() < deadline, "the child did not exit"
            time.sleep(0.02)
        assert signal_unreaped_child(proc.pid, signal.SIGKILL) is True
        pid, status = os.waitpid(proc.pid, os.WNOHANG)  # it has exited: no wait
        assert pid == proc.pid
        proc.returncode = os.waitstatus_to_exitcode(status)  # reaped here, not through Popen
        assert proc.returncode == 3, "the exit status was replaced by the signal"
    finally:
        _end(proc)


_IGNORED_SIGCHLD = """
import signal, subprocess, sys, time
from kiss.core.processes import exit_status_unreaped
signal.signal(signal.SIGCHLD, signal.SIG_IGN)
proc = subprocess.Popen([sys.executable, "-c", "pass"])
deadline = time.monotonic() + 10
while exit_status_unreaped(proc) is None and time.monotonic() < deadline:
    time.sleep(0.02)
print(exit_status_unreaped(proc))
"""


def test_an_exited_child_reads_as_exited_where_sigchld_is_ignored() -> None:
    """With SIGCHLD ignored the kernel reaps the child itself: it has exited, not run forever."""
    run = subprocess.run(
        [sys.executable, "-c", _IGNORED_SIGCHLD],
        capture_output=True, text=True, timeout=60, env=source_pinned_env(),
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "0"


@pytest.mark.skipif(not hasattr(os, "pidfd_open"), reason="pidfds are Linux-only")
def test_without_a_descriptor_for_the_pidfd_the_helper_raises_and_signals_nothing() -> None:
    """Out of descriptors, the bare pid is not signalled in the pidfd's place.

    Run in a subprocess so that the descriptor limit of this process is
    left alone: the child lowers its own soft ``RLIMIT_NOFILE`` to zero,
    calls the helper on a sleeping grandchild and reports whether the
    helper raised and whether the grandchild is still running.
    """
    code = """
import resource, signal, subprocess, sys
from kiss.core.processes import signal_unreaped_child
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (0, hard))
try:
    print("returned", signal_unreaped_child(child.pid, signal.SIGKILL))
except OSError as exc:
    print("raised", exc.errno)
resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
print("alive" if child.poll() is None else "dead")
child.kill()
child.wait()
"""
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, check=True, timeout=60, env=source_pinned_env(),
    )
    assert run.stdout.split() == ["raised", str(errno.EMFILE), "alive"], run.stdout


# Denies itself ``pidfd_open`` with a seccomp filter (the syscall, 434 on
# every Linux ABI, then fails with the errno in ``argv[1]``, as under a
# container profile without it), signals a sleeping child and reports
# what the helper returned, how the child ended and what the module logged.
_NO_PIDFD = """
import ctypes, json, logging, signal, struct, subprocess, sys
from kiss.core.processes import signal_unreaped_child
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
insns = [(0x20, 0, 0, 0), (0x15, 0, 1, 434), (0x06, 0, 0, 0x50000 | int(sys.argv[1])),
         (0x06, 0, 0, 0x7FFF0000)]
body = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *insn) for insn in insns))
class Prog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]
prog = Prog(len(insns), ctypes.addressof(body))
libc = ctypes.CDLL(None)
filtered = libc.prctl(38, 1, 0, 0, 0) == 0 and libc.prctl(22, 2, ctypes.byref(prog), 0, 0) == 0
logged = []
class Sink(logging.Handler):
    def emit(self, record):
        logged.append(record.getMessage())
logging.getLogger("kiss.core.processes").setLevel(logging.DEBUG)
logging.getLogger("kiss.core.processes").addHandler(Sink())
try:
    returned = signal_unreaped_child(child.pid, signal.SIGKILL)
    print(json.dumps([filtered, returned, child.wait(timeout=10), logged]))
finally:
    child.kill()
"""


@pytest.mark.skipif(not hasattr(os, "pidfd_open"), reason="pidfds are Linux-only")
@pytest.mark.parametrize("denied", [errno.EPERM, errno.ENOSYS])
def test_without_pidfd_open_the_pid_is_signalled_and_nothing_is_logged(denied: int) -> None:
    """Where the kernel refuses ``pidfd_open``, the bare pid is signalled, silently.

    The browser watchdog sends its kill through this helper under the
    lock that the end of the guarded operation takes: the debug message
    the fallback used to log there made a finished browser call wait
    for the log sink (a full pipe, a slow terminal) to take it.
    """
    run = subprocess.run(
        [sys.executable, "-c", _NO_PIDFD, str(denied)],
        capture_output=True, text=True, timeout=60, env=source_pinned_env(),
    )
    assert run.returncode == 0, run.stderr
    filtered, returned, status, logged = json.loads(run.stdout)
    if not filtered:
        pytest.skip("seccomp filters cannot be installed here")
    assert (returned, status, logged) == (True, -signal.SIGKILL, [])


def test_a_reaped_child_is_not_signalled() -> None:
    """Once reaped the pid may belong to anyone: the helper reports it gone."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    assert proc.wait(timeout=10) == 0
    assert signal_unreaped_child(proc.pid, signal.SIGKILL) is False


@pytest.mark.skipif(not hasattr(os, "pidfd_open"), reason="pidfds are Linux-only")
def test_a_stop_raised_as_the_pidfd_opens_leaves_no_descriptor_open() -> None:
    """A Stop injected while the helper opens its pidfd is raised with the pidfd closed.

    An injected exception is raised between two bytecodes.  Raised as
    ``pidfd = os.pidfd_open(pid)`` returned, it found the descriptor bound
    to no name yet: nothing closed it for the life of the daemon.
    """
    # The Stop lands before the signal: the teardown kills and reaps the child.
    setup = (
        "import signal, subprocess\n"
        "from kiss.core.processes import signal_unreaped_child\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'],"
        " stdin=subprocess.PIPE)"
    )
    call = "signal_unreaped_child(child.pid, signal.SIGKILL)"
    teardown = "child.kill()\nchild.wait(timeout=10)\nchild.stdin.close()"
    assert pidfds_left_by_a_stop(setup, call, teardown) == set()
