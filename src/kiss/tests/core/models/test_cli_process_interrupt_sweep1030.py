# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test: a Stop landing right after the CLI child is spawned leaks nothing.

The daemon's Stop watchdog raises ``KeyboardInterrupt`` in the task
thread (``PyThreadState_SetAsyncExc``), and CPython delivers it at the
next check point of the bytecode.  ``_CLIProcess.__init__`` used to build
the stdout queue, the stderr list, the writer's ``Event`` and the stdin
``RLock`` after the child was already running and outside the ``try``
that kills it, so an interrupt delivered at any of those calls escaped
the constructor: the ``with`` block never started, ``close()`` never
ran, and the CLI child stayed alive behind its three pipes.

A profile hook places the interrupt exactly: once ``popen_process_group``
has returned the child, it injects ``KeyboardInterrupt`` at the k-th
Python call made from ``model.py`` code after that, for every k until the
constructor finishes without one, and each time the child must be dead
and its pipes closed.  The interrupt is raised as the callee starts, so it
never lands inside the stdlib's own lock handling (``threading.Condition``
is not safe against it, whoever calls it).
"""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

from kiss.core import processes, stop_signal, tool_interrupt
from kiss.core.models import model as model_module
from kiss.core.models.model import _CLIProcess
from kiss.tests.conftest import posix_only, source_pinned_env, wait_for
from kiss.tests.core.models.cli_stand_ins import (
    ended,
    release_grandchild,
    running,
    spawn_grandchild,
)
from kiss.tests.lock_injection import inject, stop_as_it_takes_its_lock, stranded_threads
from kiss.tests.server.pause import Pause, Pauses

_CHILD = [sys.executable, "-c", "import time; time.sleep(60)"]
_MODEL_FILE = model_module.__file__


class _InterruptAfterSpawn:
    """Profile hook injecting ``KeyboardInterrupt`` at the k-th model call after the spawn."""

    def __init__(self, k: int, task_ident: int) -> None:
        self.k = k
        self.task_ident = task_ident
        self.calls = 0
        self.spawner: threading.Thread | None = None
        self.child: subprocess.Popen[bytes] | None = None

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        """Record the spawner and its child, count calls made from model.py, inject at the k-th."""
        _record_spawn(self, frame, event, arg)
        if self.child is None or threading.get_ident() != self.task_ident:
            return
        caller = frame.f_back
        if event == "call" and caller is not None and caller.f_code.co_filename == _MODEL_FILE:
            self.calls += 1
            if self.calls == self.k:
                sys.setprofile(None)
                inject(threading.current_thread())


def _record_spawn(hook: Any, frame: FrameType, event: str, arg: Any) -> None:
    """Note on *hook* the spawn helper the task thread starts, and the child that helper spawns.

    The helper is recorded as its ``start()`` is called, before it runs
    any Python: a Stop landing before it reaches the spawn still leaves
    it to be joined and its late child to be checked.
    """
    if event == "call" and frame.f_code is threading.Thread.start.__code__:
        thread = frame.f_locals["self"]
        if thread.name == "cli-spawn" and threading.get_ident() == hook.task_ident:
            hook.spawner = thread
    elif (
        event == "return"
        and frame.f_code is processes.popen_process_group.__code__
        and threading.current_thread() is hook.spawner
    ):
        hook.child = arg


def _leaked(child: subprocess.Popen[bytes]) -> bool:
    """Whether *child* still runs or any of its three pipes is still open in this process."""
    pipes = (child.stdin, child.stdout, child.stderr)
    return child.poll() is None or not all(pipe is not None and pipe.closed for pipe in pipes)


def _join_spawner(hook: Any) -> None:
    """Wait for the spawn helper: one the constructor stopped waiting for ends its child itself."""
    if hook.spawner is not None:
        hook.spawner.join(timeout=30)
        assert not hook.spawner.is_alive(), "the spawn helper never finished"


def _construct_with_interrupt(k: int) -> tuple[_CLIProcess | None, subprocess.Popen[bytes]]:
    """Build a ``_CLIProcess`` with an interrupt at the k-th call after the spawn."""
    hook = _InterruptAfterSpawn(k, threading.get_ident())
    proc: _CLIProcess | None = None
    prior_profiles = sys.getprofile(), threading.getprofile()
    threading.setprofile(hook)  # the child is spawned on a helper thread
    sys.setprofile(hook)
    try:
        try:
            proc = _CLIProcess(_CHILD, "probe", 60)
        except KeyboardInterrupt:
            pass
        finally:
            sys.setprofile(prior_profiles[0])
        # A started helper reads the threading profile only once it runs:
        # keep the hook installed until it is joined, or its child goes unseen.
        _join_spawner(hook)
    finally:
        threading.setprofile(prior_profiles[1])
    assert hook.child is not None
    return proc, hook.child


def test_an_interrupt_at_any_call_after_the_spawn_kills_the_child() -> None:
    leaked: list[int] = []
    k = 0
    while True:
        k += 1
        proc, child = _construct_with_interrupt(k)
        if proc is not None:
            proc.close()
            break
        assert child.stdin is not None and child.stdout is not None and child.stderr is not None
        if _leaked(child):
            leaked.append(k)
            child.kill()
            child.wait(timeout=30)
            for pipe in (child.stdin, child.stdout, child.stderr):
                pipe.close()
    assert k > 1, "the constructor made no call after the spawn"
    assert leaked == []


class _InterruptAtReturn:
    """Profile hook injecting ``KeyboardInterrupt`` at the k-th return into *frames* of model.py.

    The spawned child is recorded on whichever thread spawns it (the
    hook is installed for new threads too); the interrupt is delivered
    at the end of the call instruction in the model.py frame, before
    the callee's result is stored, which is where a Stop lands when the
    daemon forces it while the task thread waits inside that call.
    """

    def __init__(self, k: int, task_ident: int, code_names: tuple[str, ...]) -> None:
        self.k = k
        self.task_ident = task_ident
        self.code_names = code_names
        self.returns = 0
        self.spawner: threading.Thread | None = None
        self.child: subprocess.Popen[bytes] | None = None

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        """Record the child; count returns into the watched model.py frames; inject at the k-th."""
        _record_spawn(self, frame, event, arg)
        if threading.get_ident() != self.task_ident:
            return
        if event == "return":
            into = frame.f_back
        elif event == "c_return":
            into = frame
        else:
            return
        if into is None or into.f_code.co_filename != _MODEL_FILE:
            return
        if into.f_code.co_name not in self.code_names:
            return
        self.returns += 1
        if self.returns == self.k:
            sys.setprofile(None)
            inject(threading.current_thread())


def _sweep_returns(run: Callable[[], Any], code_names: tuple[str, ...]) -> list[tuple[int, str]]:
    """Run *run* with an interrupt at every return into *code_names*; list the leaks.

    Each round injects at the k-th return (k = 1, 2, ...) until a round
    completes without an interrupt; a leak is a round after which the
    spawned child is still alive or one of its pipes still open.
    """
    leaked: list[tuple[int, str]] = []
    k = 0
    while True:
        k += 1
        hook = _InterruptAtReturn(k, threading.get_ident(), code_names)
        prior_profiles = sys.getprofile(), threading.getprofile()
        threading.setprofile(hook)
        sys.setprofile(hook)
        interrupted = False
        try:
            try:
                run()
            except KeyboardInterrupt:
                interrupted = True
            finally:
                sys.setprofile(prior_profiles[0])
            _join_spawner(hook)  # with the threading hook still in place, as above
        finally:
            threading.setprofile(prior_profiles[1])
        child = hook.child
        if child is not None:
            if _leaked(child):
                leaked.append((k, "alive" if child.poll() is None else "pipe open"))
                child.kill()
                child.wait(timeout=30)
            for pipe in (child.stdin, child.stdout, child.stderr):
                assert pipe is not None
                pipe.close()
        if not interrupted:
            break
    assert k > 1, "the sweep made no return to interrupt"
    return leaked


def test_an_interrupt_at_any_return_during_construction_kills_the_child() -> None:
    """A Stop landing as the spawn helper itself returns must not lose the child.

    Only the constructor's own frame is watched: the Stop lands at every
    return into ``__init__``, the one as ``popen_process_group`` returns
    (before ``self._proc`` exists) included.
    """

    def construct() -> None:
        _CLIProcess(_CHILD, "probe", 60).close()

    assert _sweep_returns(construct, ("__init__",)) == []


def test_an_interrupt_as_the_turn_enters_the_with_block_kills_the_child() -> None:
    """A Stop landing as the constructor or ``__enter__`` returns to ``_cli_turn`` closes the child.

    ``with _CLIProcess(...) as proc:`` never reaches ``__exit__`` when the
    interrupt lands before the block is entered, so the turn itself must
    own the supervisor from the moment it exists.  The constructor's own
    returns are swept through the turn too: a Stop landing before the
    spawn finds the supervisor registered but half built, and must reach
    the caller as itself, not as the ``AttributeError`` of closing it
    (audit C4, F3; the sweep lets only ``KeyboardInterrupt`` by).
    """
    from kiss.core.models.claude_code_model import ClaudeCodeModel

    cli_model = ClaudeCodeModel("cc/opus")
    cli_model.model_config = {"timeout": 60}

    def turn() -> None:
        with cli_model._cli_turn(_CHILD, "probe"):
            pass

    assert _sweep_returns(turn, ("_cli_turn", "__init__")) == []


@pytest.mark.parametrize("gives_up_on", ["forced Stop", "Stop", "deadline"])
def test_a_child_spawned_after_the_constructor_gave_up_is_ended_by_the_helper(
    gives_up_on: str,
) -> None:
    """A start given up while the spawn is still in progress leaves no orphan.

    The constructor used to wait the grace for the spawn helper and then
    leave with nothing: a child the helper returned afterwards went into
    a list nobody read again, alive behind three open pipes, and the
    supervisor was already marked closed.  The helper must end the child
    it returns once the constructor has given the start up.

    The constructor must give up by itself too (audit C4, F1): it waited
    for the spawn untimed, so a spawn that hung held the task thread past
    the cooperative Stop and past ``model_config["timeout"]``, which must
    end the turn as a Stop and as the retryable stall error.
    """
    from kiss.core.models.claude_code_model import ClaudeCodeModel

    cli_model = ClaudeCodeModel("cc/opus")
    cli_model.model_config = {"timeout": 0.5 if gives_up_on == "deadline" else 60}
    spawn_held = threading.Event()
    release_spawn = threading.Event()
    helpers: list[threading.Thread] = []
    spawned: list[subprocess.Popen[bytes]] = []

    def hold_the_spawn(frame: FrameType, event: str, arg: Any) -> None:
        """Hold the helper at the spawn until released; record the child it returns."""
        if frame.f_code is not processes.popen_process_group.__code__:
            return
        if event == "call":
            helpers.append(threading.current_thread())
            spawn_held.set()
            release_spawn.wait(timeout=20)  # a constructor that waits this out fails below
        elif event == "return":
            spawned.append(arg)

    def stop_as_the_helper_starts(frame: FrameType, event: str, arg: Any) -> None:
        """Raise the Stop as the helper's ``start()`` returns, with the spawn held."""
        if event == "return" and frame.f_code is threading.Thread.start.__code__:
            sys.setprofile(None)
            assert spawn_held.wait(timeout=30), "the helper never reached the spawn"
            raise KeyboardInterrupt("Stop while the spawn is in progress")

    ended: BaseException | None = None
    # The cooperative Stop is requested the moment the spawn is held.
    stop_signal.set_thread_stop_event(spawn_held if gives_up_on == "Stop" else None)
    prior_profiles = sys.getprofile(), threading.getprofile()
    threading.setprofile(hold_the_spawn)
    sys.setprofile(stop_as_the_helper_starts if gives_up_on == "forced Stop" else None)
    try:
        with cli_model._cli_turn(_CHILD, "probe"):
            pass
    except (KeyboardInterrupt, TimeoutError) as error:
        ended = error
    finally:
        sys.setprofile(prior_profiles[0])
        threading.setprofile(prior_profiles[1])
        stop_signal.set_thread_stop_event(None)
        release_spawn.set()
    expected = TimeoutError if gives_up_on == "deadline" else KeyboardInterrupt
    assert isinstance(ended, expected), f"the constructor waited the held spawn out: {ended!r}"
    (helper,) = helpers
    helper.join(timeout=30)
    (child,) = spawned
    assert child.stdin is not None and child.stdout is not None and child.stderr is not None
    try:
        assert not helper.is_alive()
        assert child.returncode is not None, "the late child was not reaped"
        assert [pipe.closed for pipe in (child.stdin, child.stdout, child.stderr)] == [True] * 3
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=30)
        for pipe in (child.stdin, child.stdout, child.stderr):
            pipe.close()


# A child that ignores SIGTERM: only the SIGKILL after the grace ends it.
_TERM_IGNORING_CHILD = [
    sys.executable,
    "-c",
    "import signal, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    'print("ready", flush=True)\n'
    "time.sleep(60)",
]


@posix_only("the child ignores SIGTERM, which Windows has no equivalent of")
@pytest.mark.parametrize("interrupted_after", ["_signal_tree", "_reap"])
def test_a_stop_during_teardown_still_kills_reaps_and_releases_the_child(
    interrupted_after: str,
) -> None:
    """A Stop landing inside ``close()`` leaves the child dead, reaped and its pipes closed.

    ``close()`` used to mark itself closed before doing anything, so a
    Stop delivered as the SIGTERM returned (before the SIGKILL) left a
    child that ignores SIGTERM alive behind its readers and pipes, and
    the retry from ``_cli_turn``'s outer cleanup was a no-op.  The
    teardown must run its hard kill, reap and release however the grace
    wait ends, and a retry must finish a teardown the Stop cut short
    after the reap.
    """
    from kiss.core.models.claude_code_model import ClaudeCodeModel

    cli_model = ClaudeCodeModel("cc/opus")
    cli_model.model_config = {"timeout": 60}
    task_ident = threading.get_ident()
    code = getattr(_CLIProcess, interrupted_after).__code__
    supervisors: list[_CLIProcess] = []

    def stop_as_it_returns(frame: FrameType, event: str, arg: Any) -> None:
        """Deliver the Stop as the first call of the watched method returns."""
        if event == "return" and frame.f_code is code and threading.get_ident() == task_ident:
            sys.setprofile(None)
            inject(threading.current_thread())

    prior_profile = sys.getprofile()
    interrupted = False
    try:
        with cli_model._cli_turn(_TERM_IGNORING_CHILD, "probe") as proc:
            supervisors.append(proc)
            assert next(proc.lines()).strip() == "ready"
            sys.setprofile(stop_as_it_returns)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        sys.setprofile(prior_profile)
    (proc,) = supervisors
    child = proc._proc
    assert child.stdin is not None and child.stdout is not None and child.stderr is not None
    try:
        assert interrupted
        assert child.returncode is not None, "the child was not reaped"
        for reader in proc._readers:
            reader.join(timeout=30)
        assert [reader.is_alive() for reader in proc._readers] == [False, False]
        assert [pipe.closed for pipe in (child.stdin, child.stdout, child.stderr)] == [True] * 3
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=30)
        for pipe in (child.stdin, child.stdout, child.stderr):
            pipe.close()


@posix_only("Windows never reaps: the Popen handle keeps the pid reserved")
def test_a_tool_stop_as_the_reap_collects_the_child_signals_no_released_pid() -> None:
    """A forced tool Stop landing as the reap collects the child leaves its status recorded.

    ``Popen.wait`` collects the child with ``waitpid`` and stores
    ``returncode`` afterwards, and it waits again for a
    ``KeyboardInterrupt`` only.  A ``ToolCallInterrupted`` raised in
    between (a tool that runs a CLI turn, stopped on its own) used to
    leave ``returncode`` unset on a child whose pid was free again: the
    close ``_cli_turn`` retries then signalled that id's group, and the
    status it recorded was the 0 of a child nobody can wait for.
    """
    from kiss.core.models.claude_code_model import ClaudeCodeModel

    task_ident = threading.get_ident()
    supervisors: list[_CLIProcess] = []
    collected: list[int] = []
    late_signals: list[int] = []

    def stop_as_the_child_is_collected(frame: FrameType, event: str, arg: Any) -> None:
        """Deliver the tool Stop as ``waitpid`` hands the child's status to ``Popen``."""
        if (
            event == "return"
            and frame.f_code is subprocess.Popen._try_wait.__code__  # type: ignore[attr-defined]
            and threading.get_ident() == task_ident
            and arg is not None
            and arg[0] == supervisors[0]._proc.pid
        ):
            sys.setprofile(None)
            collected.append(arg[0])
            tool_interrupt.inject_async_exception(task_ident, tool_interrupt.ToolCallInterrupted)

    def signalled(frame_locals: dict[str, Any]) -> bool:
        """Record a signal sent once the child was collected; holds nothing."""
        if collected:
            late_signals.append(frame_locals["sig"])
        return False

    prior_profile = sys.getprofile()
    interrupted = False
    try:
        with Pause(_CLIProcess._signal_tree.__code__, signalled):
            with ClaudeCodeModel("cc/opus")._cli_turn(_CHILD, "probe") as proc:
                supervisors.append(proc)
                sys.setprofile(stop_as_the_child_is_collected)
    except tool_interrupt.ToolCallInterrupted:
        interrupted = True
    finally:
        sys.setprofile(prior_profile)
    child = supervisors[0]._proc
    assert interrupted and collected, "the Stop never landed in the reap"
    assert late_signals == [], "the group was signalled after the child was collected"
    assert child.returncode in (-signal.SIGTERM, -signal.SIGKILL), "the child's status was lost"
    assert supervisors[0]._closed


# Refuses itself the signal to a process group with a seccomp filter (``kill``
# of a negative pid, syscall 62 on x86-64 and 129 on arm64, then fails with
# ``EPERM``), runs a CLI turn, kills the child as the fallback of
# ``_signal_tree`` has found it running and injects a tool Stop as the child
# is collected.  Prints whether the filter is in place, whether the Stop was
# raised, the signals sent to the tree after the collect, the status recorded
# for the child and whether the supervisor is closed.
_GROUP_SIGNAL_REFUSED = """
import ctypes, json, os, platform, signal, struct, sys, threading, time
from kiss.core import processes, tool_interrupt
from kiss.core.models.claude_code_model import ClaudeCodeModel
from kiss.core.models.model import _CLIProcess
from kiss.tests.server.pause import Pause

kill = {"x86_64": 62, "aarch64": 129}.get(platform.machine(), 0)
insns = [(0x20, 0, 0, 0), (0x15, 0, 3, kill), (0x20, 0, 0, 16), (0x45, 0, 1, 0x80000000),
         (0x06, 0, 0, 0x50000 | 1), (0x06, 0, 0, 0x7FFF0000)]
body = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *insn) for insn in insns))
class Prog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]
prog = Prog(len(insns), ctypes.addressof(body))
libc = ctypes.CDLL(None)
if not (kill and libc.prctl(38, 1, 0, 0, 0) == 0
        and libc.prctl(22, 2, ctypes.byref(prog), 0, 0) == 0):
    print(json.dumps([False, False, [], None, False]))
    sys.exit()

task = threading.get_ident()
supervisors, steps, late = [], [], []

def collected(pid):
    try:
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return True
    return False

def signalling(frame):
    while frame is not None and frame.f_code is not _CLIProcess._signal_tree.__code__:
        frame = frame.f_back
    return frame is not None

def hook(frame, event, arg):
    pid = supervisors[0]._proc.pid
    if (event == "return" and frame.f_code is processes.waitid_exited.__code__ and arg is None
            and not steps and signalling(frame)):
        steps.append("exited")  # found running by the fallback, it exits before the signal
        os.kill(pid, signal.SIGKILL)
        while processes.waitid_exited(pid) is None:
            time.sleep(0.01)
    elif event == "c_return" and arg is os.waitpid and steps == ["exited"] and collected(pid):
        steps.append("collected")
        tool_interrupt.inject_async_exception(task, tool_interrupt.ToolCallInterrupted)

def signalled(frame_locals):
    if "collected" in steps:
        late.append(frame_locals["sig"])
    return False

interrupted = False
try:
    with Pause(_CLIProcess._signal_tree.__code__, signalled):
        with ClaudeCodeModel("cc/opus")._cli_turn(
                [sys.executable, "-c", "import time; time.sleep(60)"], "probe") as proc:
            supervisors.append(proc)
            sys.setprofile(hook)
except tool_interrupt.ToolCallInterrupted:
    interrupted = True
finally:
    sys.setprofile(None)
print(json.dumps([True, interrupted, late, proc._proc.returncode, proc._closed]))
"""


@pytest.mark.skipif(sys.platform != "linux", reason="seccomp filters are Linux-only")
def test_a_child_exiting_as_its_group_refuses_the_signal_is_collected_by_the_reap() -> None:
    """The fallback of ``_signal_tree`` collects no child, however late it was seen running.

    Where the OS refuses the signal to the child's group, the child
    alone is signalled.  ``Popen.send_signal`` did that, and it polls
    first: a child that exited after the look that found it running
    was collected there, outside the reap's hold, and a tool Stop
    landing between the collect and the record left ``returncode``
    unset on a pid that was free again.  The retried close signalled
    that id and recorded the 0 of a child nobody can wait for.

    Run in a subprocess, which a seccomp filter keeps from signalling
    any group (:data:`_GROUP_SIGNAL_REFUSED`): no other way was found
    to have the group of this process's own running child refuse a
    signal.  macOS refuses it for a group that has only zombies left,
    where the child has exited before the fallback looks at it
    (``test_a_tool_stop_as_the_reap_collects_the_child_signals_no_released_pid``
    goes that way there), so the window does not open on macOS without
    a policy of that kind either.
    """
    run = subprocess.run(
        [sys.executable, "-c", _GROUP_SIGNAL_REFUSED],
        capture_output=True, text=True, timeout=120, env=source_pinned_env(),
    )
    assert run.returncode == 0, run.stderr
    filtered, interrupted, late_signals, status, closed = json.loads(run.stdout)
    if not filtered:
        pytest.skip("seccomp filters cannot be installed here")
    assert interrupted, "the Stop never landed as the child was collected"
    assert late_signals == [], "the group was signalled after the child was collected"
    assert status == -signal.SIGKILL, "the child's status was lost"
    assert closed


def test_a_descendant_outliving_a_launcher_that_exited_is_ended_by_the_turn(
    tmp_path: Path,
) -> None:
    """The normal turn ends a grandchild that outlived a launcher exiting on its own.

    ``close()`` signals the child's whole group (its Job Object on
    Windows) whatever the child's own state, but nothing once the child
    has been reaped, since its pid may then belong to a stranger.  Only
    a POSIX reap hands the pid on: Windows keeps it reserved through the
    ``Popen`` handle while the exit status, which ``wait_for_exit`` reads
    there with ``poll()``, is already set.  Guarding the signals on
    ``returncode`` alone therefore left the Job Object alive after a
    clean exit (review R2 C3/F2): the grandchild must be gone on every
    platform.
    """
    from kiss.core.models.claude_code_model import ClaudeCodeModel

    marker = tmp_path / "grandchild.pid"
    # The launcher leaves a grandchild in its own group (Job Object on
    # Windows) and exits, as a CLI leaves a background command.
    leaves = "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL"
    source = spawn_grandchild(marker, leaves) + 'print("ready", flush=True)\n'
    cli_model = ClaudeCodeModel("cc/opus")
    cli_model.model_config = {"timeout": 60}
    try:
        with cli_model._cli_turn([sys.executable, "-c", source], "probe") as proc:
            assert [line.strip() for line in proc.lines()] == ["ready"]
            proc.raise_for_exit()
            grandchild = int(marker.read_text())
            assert running(grandchild), "the launcher's grandchild was not left behind"
        assert wait_for(partial(ended, grandchild), 30), "the grandchild outlived the turn"
    finally:
        release_grandchild(marker)


# A child whose grandchild, in its own session, inherits stdout and so
# keeps the pipe open after the child's group is killed; the marker file
# names the grandchild once it exists.  It is renamed into place: a test
# stops the child as soon as it sees the marker, and a child killed
# between creating the file and writing to it would leave it empty.
_PIPE_HOLDER_CHILD = textwrap.dedent(
    """
    import pathlib, subprocess, sys, time
    grandchild = subprocess.Popen(
        [sys.executable, "-c", HOLDER, sys.argv[1] + ".release"],
        stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    written = pathlib.Path(sys.argv[1] + ".tmp")
    written.write_text(str(grandchild.pid))
    written.replace(sys.argv[1])
    time.sleep(60)
    """
).replace(
    # The grandchild holds the pipe until the test releases it, 60 s at most:
    # no pid read from the marker is ever signalled, which could be a stranger's.
    "HOLDER",
    repr(
        "import os, sys, time\n"
        "end = time.monotonic() + 60\n"
        "while not os.path.exists(sys.argv[1]) and time.monotonic() < end:\n"
        "    time.sleep(0.01)\n"
    ),
)


def _release_grandchild(marker: Path) -> None:
    """Let the pipe-holding grandchild of the child *marker* belongs to exit."""
    Path(f"{marker}.release").touch()


@posix_only("the grandchild outlives the child's group in its own POSIX session")
def test_a_stop_inside_the_stdout_reader_start_does_not_hang_cleanup(tmp_path: Path) -> None:
    """A Stop landing in the stdout reader's ``start()`` leaves a live reader on its pipe.

    The reader is live from the spawn inside ``Thread.start()`` on, so a
    Stop delivered before ``start()`` returned used to reach
    ``_abort_start`` with the reader unrecorded: the pipe looked
    ownerless and was closed on the task thread, which blocks on the
    buffer lock the reader holds inside ``read(2)`` for as long as a
    grandchild keeps stdout open.  Cleanup must instead leave that pipe
    to the reader, as ``close()`` does, and let the Stop through.
    """
    marker = tmp_path / "grandchild.pid"
    child = [sys.executable, "-c", _PIPE_HOLDER_CHILD, str(marker)]
    outcome: dict[str, BaseException] = {}

    def stop_as_the_reader_start_returns(frame: FrameType, event: str, arg: Any) -> Any:
        """Raise the Stop as the stdout reader's ``Thread.start()`` is about to return.

        Not before the reader took its pipe: the spawn helper's ``start()``
        returns first, with no reader for the abort to leave a pipe to.
        """
        if (
            event == "return"
            and frame.f_code is threading.Thread.start.__code__
            and frame.f_locals["self"].name == "cli-stdout-drain"
        ):
            sys.settrace(None)
            starter = frame.f_back
            while starter is not None and starter.f_code is not _CLIProcess._start_reader.__code__:
                starter = starter.f_back
            assert starter is not None
            reading = starter.f_locals["self"]._reading
            deadline = time.monotonic() + 30
            while not (marker.exists() and reading) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert marker.exists(), "the child never started its grandchild"
            assert reading, "the reader never took its pipe"
            raise KeyboardInterrupt("Stop inside the stdout reader's start()")
        return stop_as_the_reader_start_returns

    def construct() -> None:
        sys.settrace(stop_as_the_reader_start_returns)
        try:
            _CLIProcess(child, "probe", 60)
        except BaseException as exc:
            outcome["error"] = exc
        finally:
            sys.settrace(None)

    worker = threading.Thread(target=construct, daemon=True, name="interrupted-constructor")
    worker.start()
    worker.join(timeout=30)
    returned_while_the_grandchild_held_stdout = not worker.is_alive()
    # Ending the grandchild sends the reader EOF, which also frees a cleanup
    # stuck on the pipe, so a failing run leaks neither process nor thread.
    _release_grandchild(marker)
    worker.join(timeout=30)
    assert not worker.is_alive()
    assert returned_while_the_grandchild_held_stdout, "cleanup blocked closing the held pipe"
    assert isinstance(outcome.get("error"), KeyboardInterrupt)


@posix_only("the grandchild outlives the child's group in its own POSIX session")
@pytest.mark.parametrize(
    ("stream", "alive"),
    [("stdout", False), ("stderr", False), ("stdout", True)],
    ids=["stdout", "stderr", "stdout-alive"],
)
def test_a_reader_reaching_its_pipe_as_the_abort_closes_it_does_not_hang_cleanup(
    tmp_path: Path, stream: str, alive: bool
) -> None:
    """A Stop inside a reader's ``start()`` may leave it spawned and not alive yet.

    The abort took such a reader for one that never started and closed
    its pipe.  Coming alive between that check and the close, the reader
    parked in ``read(2)``, and the close waited on its buffer lock for as
    long as a grandchild kept the pipe open.  The schedule: the reader is
    held at its bootstrap, the Stop lands as ``start()`` begins to wait
    for it, and it is let go as the abort calls ``close()`` on its pipe.

    A reader that is alive when the Stop lands (before the next reader
    is started) but has not taken its pipe is no different: its pipe is
    closed, and it never reads.
    """
    marker = tmp_path / "grandchild.pid"
    unheld = {"stdout": "stderr", "stderr": "stdout"}[stream]
    child = [sys.executable, "-c", _PIPE_HOLDER_CHILD.replace("stderr=", f"{unheld}="), str(marker)]
    name = f"cli-{stream}-drain"
    readers: list[threading.Thread] = []
    spawned: list[subprocess.Popen[bytes]] = []
    closing = threading.Event()
    close = threading.Event()
    outcome: dict[str, BaseException] = {}

    def the_reader(frame_locals: dict[str, Any]) -> bool:
        """Hold the reader at its bootstrap, which makes it alive, or as it takes its pipe."""
        thread = threading.current_thread() if alive else frame_locals["self"]
        if thread.name != name:
            return False
        readers.append(thread)
        return True

    def the_task(frame_locals: dict[str, Any]) -> bool:
        """Hold the task as ``start()`` begins to wait for the reader, or before the next one."""
        if alive:
            return bool(frame_locals["suffix"] == "stderr")
        on_the_task = threading.current_thread() is task
        return on_the_task and any(thread.name == name for thread in threading.enumerate())

    def hold_the_close(frame: FrameType, event: str, arg: Any) -> None:
        """Hold the abort as it calls ``close()`` on the reader's pipe."""
        if event == "c_call" and frame.f_code is _CLIProcess._abort_start.__code__:
            proc = frame.f_locals["self"]._proc
            if arg.__name__ == "close" and arg.__self__ is getattr(proc, stream):
                spawned.append(proc)
                closing.set()
                close.wait(60)

    def construct() -> None:
        sys.setprofile(hold_the_close)
        try:
            _CLIProcess(child, "probe", 60)
        except BaseException as exc:
            outcome["error"] = exc
        finally:
            sys.setprofile(None)

    bootstrap = threading.Thread._bootstrap_inner.__code__  # type: ignore[attr-defined]
    pending = Pause(_CLIProcess._owns_pipe.__code__ if alive else bootstrap, the_reader)
    start = _CLIProcess._start_reader if alive else threading.Event.wait
    starting = Pause(start.__code__, the_task)
    task = threading.Thread(target=construct, daemon=True, name="interrupted-constructor")
    try:
        with Pauses(pending, starting):
            task.start()
            assert starting.paused.wait(30) and pending.paused.wait(30), "no reader was started"
            deadline = time.monotonic() + 30
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert marker.exists(), "the child never started its grandchild"
            inject(task)
            starting.release()
            assert closing.wait(30), "the abort never came to close the reader's pipe"
            pending.release()
            # With the close still held, the reader must run and leave its pipe alone.
            # (Polled: join() refuses a thread its bootstrap has not marked started.)
            deadline = time.monotonic() + 10
            while readers[0] in threading.enumerate() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert readers[0] not in threading.enumerate(), "the reader parked on the pipe"
            close.set()
            task.join(timeout=10)
            returned_while_the_grandchild_held_the_pipe = not task.is_alive()
    finally:
        close.set()
        _release_grandchild(marker)  # EOF for a parked reader, and for a cleanup stuck on it
    task.join(timeout=30)
    assert not task.is_alive()
    assert returned_while_the_grandchild_held_the_pipe, "cleanup blocked closing the held pipe"
    assert isinstance(outcome.get("error"), KeyboardInterrupt)
    (proc,) = spawned
    assert [pipe.closed for pipe in (proc.stdin, proc.stdout, proc.stderr) if pipe] == [True] * 3


@pytest.mark.parametrize("after_the_reap", [False, True], ids=["before-the-kill", "after-the-reap"])
def test_a_second_stop_during_the_start_abort_still_ends_the_child(after_the_reap: bool) -> None:
    """A Stop cutting the constructor's own abort short leaves the child to the turn's close.

    The first Stop lands once the stdout reader has started, the second
    inside the abort that follows: before its kill, or once it has reaped
    the child.  The supervisor used to count as closed before that abort
    ran, so the close ``_cli_turn`` makes was a no-op and the child lived
    on behind its pipes.  After the reap nothing may be signalled again:
    the pid may be a stranger's by then.
    """
    from kiss.core.models.claude_code_model import ClaudeCodeModel

    supervisors: list[_CLIProcess] = []
    late_signals: list[int] = []
    ended: list[BaseException] = []

    def stderr_reader(frame_locals: dict[str, Any]) -> bool:
        """Hold the start of the second reader: the stdout one already runs."""
        supervisors.append(frame_locals["self"])
        return bool(frame_locals["suffix"] == "stderr")

    def reaped(frame_locals: dict[str, Any]) -> bool:
        """Hold the abort's liveness check of the stdout reader: the child is reaped by then."""
        return bool(frame_locals["self"].name == "cli-stdout-drain")

    def signalled(frame_locals: dict[str, Any]) -> bool:
        """Record a signal sent once the child is reaped; holds nothing."""
        if frame_locals["self"]._proc.returncode is not None:
            late_signals.append(frame_locals["self"]._proc.returncode)
        return False

    def turn() -> None:
        try:
            with ClaudeCodeModel("cc/opus")._cli_turn(_CHILD, "probe"):
                pass
        except KeyboardInterrupt as stop:
            ended.append(stop)

    first = Pause(_CLIProcess._start_reader.__code__, stderr_reader)
    second = (
        Pause(threading.Thread.is_alive.__code__, reaped)
        if after_the_reap
        else Pause(_CLIProcess._abort_start.__code__, lambda frame_locals: True)
    )
    task = threading.Thread(target=turn, daemon=True)
    with Pauses(first, second, Pause(_CLIProcess._signal_tree.__code__, signalled)):
        task.start()
        for pause in (first, second):
            assert pause.paused.wait(30), "the start never got there"
            inject(task)
            pause.release()
        task.join(60)
    assert ended and not task.is_alive(), "the turn did not end with the Stop"
    child = supervisors[0]._proc
    assert child.stdin is not None and child.stdout is not None and child.stderr is not None
    drains = [t for t in threading.enumerate() if t.name.startswith("cli-std")]
    try:
        assert child.returncode is not None, "the child was left running, or a zombie"
        assert [pipe.closed for pipe in (child.stdin, child.stdout, child.stderr)] == [True] * 3
        assert not any(thread.is_alive() for thread in drains), "a drain thread was left"
        if os.name != "nt":
            assert not late_signals, "the group was signalled after the child was reaped"
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=30)
        for pipe in (child.stdin, child.stdout, child.stderr):
            pipe.close()


@pytest.mark.parametrize(
    "under",
    [
        (threading.Thread.start, _CLIProcess.__init__),
        (_CLIProcess.__init__,),
        (threading.Thread.start, _CLIProcess._start_reader),
    ],
    ids=["spawner-start", "spawn-wait", "reader-start"],
)
def test_a_stop_as_a_wait_of_the_start_takes_its_lock_strands_nothing(
    under: tuple[Any, ...],
) -> None:
    """A Stop landing where a wait of the start has taken its lock is raised once the wait is over.

    The starts of the spawn helper and of a reader end in a wait for the
    thread to come up, and the constructor waits for the spawn in slices:
    each enters a ``threading.Condition``, which leaves its lock held when
    the Stop is raised as ``__enter__`` returns (gh-74174).  The started
    thread then never ran (it blocks setting the event the lock belongs
    to), and the abort's own wait for the spawn blocked on the lock the
    constructor had left held: the stopped turn never ended.
    """
    outcome: list[BaseException] = []

    def construct() -> None:
        sys.setprofile(stop_as_it_takes_its_lock(threading.Event.wait, *under))
        try:
            _CLIProcess(_CHILD, "probe", 60)
        except BaseException as exc:
            outcome.append(exc)
        finally:
            sys.setprofile(None)

    before = threading.enumerate()
    worker = threading.Thread(target=construct, daemon=True, name="interrupted-constructor")
    worker.start()
    worker.join(timeout=20)
    assert not worker.is_alive(), "the abort blocked on the lock the Stop left held"
    assert [type(exc) for exc in outcome] == [KeyboardInterrupt]
    assert stranded_threads(before) == []


# A child that reads its whole prompt and answers with the prompt's length.
_ANSWERING_CHILD = [sys.executable, "-c", "import sys; print(len(sys.stdin.read()), flush=True)"]


@pytest.mark.parametrize("cancelled_in", ["close", "send_prompt"])
def test_a_stop_as_the_prompt_writer_is_cancelled_does_not_wedge_the_turn(
    cancelled_in: str,
) -> None:
    """A Stop landing where cancelling the prompt writer has taken its event's lock ends the turn.

    ``close()`` and the failing ``send_prompt()`` set the writer's cancel
    event, and ``Event.set`` enters a ``threading.Condition`` (gh-74174):
    the Stop raised there left that lock held.  After a turn that had
    completed, the ``close()`` ``_cli_turn`` retries blocked on it for
    good; after a prompt the child never read, the ``with`` block's own
    ``close()`` did, the child already dead.
    """
    from kiss.core.models.claude_code_model import ClaudeCodeModel

    cli_model = ClaudeCodeModel("cc/opus")
    cli_model.model_config = {"timeout": 60}
    unread = cancelled_in == "send_prompt"
    supervisors: list[_CLIProcess] = []
    outcome: list[BaseException | None] = []

    def turn() -> None:
        stop = threading.Event()
        stop_signal.set_thread_stop_event(stop)
        cancelling = getattr(_CLIProcess, cancelled_in)
        try:
            with cli_model._cli_turn(_CHILD if unread else _ANSWERING_CHILD, "probe") as proc:
                supervisors.append(proc)
                sys.setprofile(stop_as_it_takes_its_lock(threading.Event.set, cancelling))
                if unread:
                    stop.set()  # the cooperative Stop: send_prompt cancels its writer
                    proc.send_prompt("x" * 260_000)
                proc.send_prompt("hi")
                assert list(proc.lines()) == ["2\n"]
            outcome.append(None)
        except BaseException as exc:
            outcome.append(exc)
        finally:
            sys.setprofile(None)

    worker = threading.Thread(target=turn, daemon=True, name="stopped-turn")
    worker.start()
    worker.join(timeout=20)
    (proc,) = supervisors
    child = proc._proc
    assert child.stdin is not None and child.stdout is not None and child.stderr is not None
    try:
        assert not worker.is_alive(), "the turn blocked on the lock the Stop left held"
        assert [type(exc) for exc in outcome] == [KeyboardInterrupt]
        assert child.returncode is not None, "the child was not reaped"
        assert proc._writer is not None and not proc._writer.is_alive()
        assert [pipe.closed for pipe in (child.stdin, child.stdout, child.stderr)] == [True] * 3
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=30)
        for pipe in (child.stdin, child.stdout, child.stderr):
            pipe.close()


# A child that keeps its stdout reader busy handing lines over.
_TALKING_CHILD = [
    sys.executable,
    "-c",
    "import time\nfor i in range(6000):\n    print(i, flush=True)\n    time.sleep(0.01)",
]


def test_a_stop_as_the_reply_queue_is_asked_for_a_line_strands_no_reader() -> None:
    """A Stop landing where ``lines()`` asks whether a line is waiting leaves the queue usable.

    ``Queue.empty()`` takes the queue's mutex with a plain ``with``
    (gh-74174): the Stop raised as it was taken left the mutex held, the
    stdout reader blocked on it handing over its next line, and
    ``close()`` gave that reader up after its grace, its thread and its
    pipe kept for as long as the process lives.
    """
    from kiss.core.models.claude_code_model import ClaudeCodeModel

    cli_model = ClaudeCodeModel("cc/opus")
    cli_model.model_config = {"timeout": 60}
    supervisors: list[_CLIProcess] = []

    def stop_as_the_mutex_is_taken(frame: FrameType, event: str, arg: Any) -> None:
        """Deliver the Stop as ``Queue.empty`` returns from taking the queue's mutex."""
        if event == "c_return" and frame.f_code is queue.Queue.empty.__code__:
            sys.setprofile(None)
            tool_interrupt.inject_async_exception(threading.get_ident(), KeyboardInterrupt)

    prior_profile = sys.getprofile()
    interrupted = False
    try:
        with cli_model._cli_turn(_TALKING_CHILD, "probe") as proc:
            supervisors.append(proc)
            lines = proc.lines()
            assert next(lines) == "0\n"
            sys.setprofile(stop_as_the_mutex_is_taken)
            next(lines)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        sys.setprofile(prior_profile)
    (proc,) = supervisors
    child = proc._proc
    assert child.stdin is not None and child.stdout is not None and child.stderr is not None
    try:
        assert interrupted
        assert child.returncode is not None, "the child was not reaped"
        assert [reader.is_alive() for reader in proc._readers] == [False, False]
        assert [pipe.closed for pipe in (child.stdin, child.stdout, child.stderr)] == [True] * 3
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=30)
        proc._stdout_lines.mutex.acquire(blocking=False)
        proc._stdout_lines.mutex.release()  # lets a reader the Stop stranded end
        proc._readers[0].join(timeout=30)
        for pipe in (child.stdin, child.stdout, child.stderr):
            pipe.close()
