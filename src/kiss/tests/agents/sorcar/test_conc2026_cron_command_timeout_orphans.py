# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A timed-out cron command job must not orphan its process tree.

``cron_agent._run_command_job`` runs the job's shell command with
``shell=True``.  Before the fix it used ``subprocess.run(...,
timeout=...)``, which on timeout kills ONLY the shell process:
every child the command spawned (a build, a watcher, a background
``&`` job) survived the timeout, kept running — and writing — for
ever, and a repeating schedule spawned a fresh orphan tree on every
tick.  The fix launches the command in its own session and, on
timeout, kills the whole process TREE: the command's process group
plus — via a ``/proc`` walk snapshotted before the group kill — every
surviving descendant that escaped the group by calling ``setsid`` or
daemonizing, and — by the mark the run puts in the command's
environment — one whose shell has exited by then
(``cron_agent._kill_command_tree``).  A Stop of the run kills the
same tree, the group of a shell that had exited included: the wait
does not reap that shell (``cron_agent._communicate``), whose pid
stays the group's id until the kill is over.

End-to-end: real shell commands spawn real background children (one
ordinary, one ``setsid``-detached) that record their pids; after the
timeout the whole tree must be dead.  ``monkeypatch`` is used only for
environment/config values (``KISS_HOME``, the timeout constant), never
for test doubles.

Branches of the kill not covered here, and why (unreachable without
test doubles): ``_kill_pinned`` where there is no ``pidfd_send_signal``
(a Python built without it, a kernel before Linux 5.1), which signals
the pid its descriptor has just vouched for.  A descendant whose parent
is reaped between the read of that parent's pid and the look at the
parent's descriptor is left to the mark: a matter of timing, never
forced.
"""

import contextlib
import functools
import os
import selectors
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from types import FrameType
from typing import IO, Any

import pytest

from kiss.agents.sorcar import cron_agent
from kiss.core.processes import kill_env_marked, pid_alive, start_process_group
from kiss.core.tool_interrupt import inject_async_exception
from kiss.tests.conftest import IS_WINDOWS, posix_only, source_pinned_env
from kiss.tests.persistence_helpers import use_home
from kiss.tests.server.conftest import run_recording
from kiss.tests.server.pause import Pause

# The pid the tests record and probe must be an OS pid.  Under Git bash on
# Windows ``$!`` is the MSYS-internal pid, which differs from the Windows
# pid; ``/proc/<pid>/winpid`` maps it.  Probing (or killing) an MSYS pid
# as if it were a Windows pid targets an unrelated process.
_BG_PID = "$(cat /proc/$!/winpid)" if IS_WINDOWS else "$!"
# Runs a command in a session of its own, as ``setsid(1)`` does: stock macOS has no such
# program, and ``os.setsid`` is POSIX itself.
_SETSID = (
    f"{shlex.quote(sys.executable)} -c "
    f"{shlex.quote('import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])')}"
)
# The job timeout that must fire while the command sits in ``sleep 300``.
# Git bash on Windows needs well over a second to start and fork its
# subshells on a loaded machine, so 1 s expired before ``echo`` ran there.
_JOB_TIMEOUT = 5.0 if IS_WINDOWS else 1.0

# A pytest worker launched as an asynchronous shell job inherits SIG_IGN.
# Establish the interactive CLI precondition the interrupt test exercises explicitly.
_CLI_WITH_INTERRUPT_HANDLER = (
    "import signal\n"
    "from kiss.agents.sorcar import cron_agent\n"
    "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
    "cron_agent.main()\n"
)


def _wait_pid_dead(pid: int, timeout_s: float = 5.0) -> bool:
    """Poll until *pid* no longer exists (reaped or re-parented+dead)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not pid_alive(pid) or _is_zombie(pid):
            return True
        time.sleep(0.05)
    return not pid_alive(pid) or _is_zombie(pid)


def _is_zombie(pid: int) -> bool:
    """Whether *pid* is a zombie (dead but not yet reaped by its parent).

    On Windows nothing is a zombie and ``pid_alive`` alone decides.  A
    POSIX system without ``/proc`` (macOS) is asked through ``ps``; a
    missing ``/proc/<pid>`` where ``/proc`` exists means the process is
    gone.
    """
    if IS_WINDOWS:
        return False
    if not os.path.isdir("/proc"):
        state = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, timeout=60,
        )
        return state.stdout.startswith("Z")
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as f:
            fields = f.read().rpartition(")")[2].split()
    except (FileNotFoundError, ProcessLookupError):  # gone, and reaped
        return True
    return bool(fields) and fields[0] == "Z"


def _q(path: Path) -> str:
    """Return *path* quoted for the shell that parses it."""
    return shlex.quote(path.as_posix())


def _test_mark() -> str:
    """Return a fresh ``NAME=value`` environment entry private to one test.

    A command that ``export``s it, and everything it starts without
    scrubbing its environment, is found again by
    :func:`~kiss.core.processes.kill_env_marked`, which signals through a
    pidfd: the cleanup never reaches a stranger that got a dead pid.
    """
    return f"KISS_CRON_TEST={uuid.uuid4().hex}"


def _recorded_pids(path: Path, count: int, timeout_s: float = 30.0) -> list[int]:
    """Wait until *path* holds a whole line of *count* pids and return them."""
    deadline = time.monotonic() + timeout_s
    while True:
        text = path.read_text() if path.exists() else ""
        if text.endswith("\n"):
            pids = [int(pid) for pid in text.split()]
            assert len(pids) == count, text
            return pids
        assert time.monotonic() < deadline, f"{path.name} was never written: the command never ran"
        time.sleep(0.02)


def _pin(pid: int) -> int | None:
    """Hold the live process *pid* by a pidfd, or return None where there is none."""
    try:
        return os.pidfd_open(pid)
    except (AttributeError, OSError):
        return None


def _kill_pin(pin: int | None) -> None:
    """SIGKILL the process *pin* holds, if it still runs, and close *pin*."""
    if pin is None:
        return
    with contextlib.suppress(ProcessLookupError):
        signal.pidfd_send_signal(pin, signal.SIGKILL)
    os.close(pin)


def _readable(fd: int, timeout_s: float) -> bool:
    """Whether *fd* turns readable within *timeout_s* (any descriptor number)."""
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        return bool(selector.select(timeout_s))


def _record_pid(order: list[int], frame_locals: dict[str, Any]) -> bool:
    """Append the pid ``_kill_pinned`` was entered for to *order*; never hold it."""
    order.append(frame_locals["pid"])
    return False


def _run_job_into(command: str, cwd: Path, outcome: dict[str, Any]) -> None:
    """Run *command* as a command job with a far timeout, recording its result or exception."""
    try:
        outcome["result"] = cron_agent._run_command_job(
            {"id": "t-int", "command": command}, cwd, 300.0,
        )
    except BaseException as exc:  # noqa: BLE001 — capture for assert
        outcome["exc"] = exc


def test_timed_out_command_job_kills_descendants(tmp_path: Path) -> None:
    """The background child of a timed-out command must be killed.

    The paths sit in a folder whose name has a space, as a temp root may.
    """
    root = tmp_path / "with space"
    root.mkdir()
    pid_file, release, late = root / "child.pid", root / "release", root / "late-write"
    mark = _test_mark()
    # The command backgrounds a child (recording its pid) that writes once
    # the test releases it (or gives up after 30 s), then blocks in a
    # foreground sleep so the job genuinely times out.
    command = (
        f"export {mark}; (i=0; while [ ! -e {_q(release)} ] && [ $i -lt 600 ]; "
        f"do sleep 0.05; i=$((i+1)); done; touch {_q(late)}) & "
        f"echo {_BG_PID} > {_q(pid_file)}; sleep 300"
    )
    # The forked writer does not carry *mark* in its initial environment
    # (only its children do), so cleanup releases it rather than relying on
    # the mark; it then writes in tmp_path and exits.
    try:
        start = time.monotonic()
        status, text = cron_agent._run_command_job(
            {"id": "t1", "command": command}, root, _JOB_TIMEOUT,
        )
        # The call itself must return promptly (no hang draining pipes).
        assert time.monotonic() - start < 30
        assert status == "error"
        assert text is not None and "timed out" in text
        (child_pid,) = _recorded_pids(pid_file, 1)
        assert _wait_pid_dead(child_pid), (
            f"background child {child_pid} of the timed-out cron command "
            f"survived the timeout (orphaned process tree)"
        )
        # And it must not act once released after the run.
        release.touch()
        time.sleep(1.0)
        assert not late.exists(), "the orphaned child kept running and wrote after the timeout"
    finally:
        release.touch()
        kill_env_marked(mark)


def test_command_job_success_and_failure_paths(tmp_path: Path) -> None:
    """Normal command jobs behave exactly as before the fix."""
    ok_status, ok_text = cron_agent._run_command_job(
        {"id": "t2", "command": "echo hello"}, tmp_path, 5.0,
    )
    assert (ok_status, ok_text) == ("ok", "hello")

    silent_status, silent_text = cron_agent._run_command_job(
        {"id": "t3", "command": "true"}, tmp_path, 5.0,
    )
    assert (silent_status, silent_text) == ("silent", None)

    err_status, err_text = cron_agent._run_command_job(
        {"id": "t4", "command": "echo out; echo err >&2; exit 3"}, tmp_path, 5.0,
    )
    assert err_status == "error"
    assert err_text is not None
    assert "exited 3" in err_text
    assert "out" in err_text and "err" in err_text

    # The output is decoded as ``communicate`` decoded it: a byte that is not
    # UTF-8 is replaced and every line end is a newline.
    assert cron_agent._run_command_job(
        {"id": "t7", "command": r"printf 'a\r\nb\rc\377\n'"}, tmp_path, 5.0,
    ) == ("ok", "a\nb\nc\ufffd")
    # A shell that closed its pipes is waited for until it exits, or the timeout.
    assert cron_agent._run_command_job(
        {"id": "t8", "command": "exec >&- 2>&-; sleep 0.3; exit 3"}, tmp_path, 5.0,
    ) == ("error", "command exited 3: ")
    assert cron_agent._run_command_job(
        {"id": "t9", "command": "exec >&- 2>&-; sleep 300"}, tmp_path, _JOB_TIMEOUT,
    ) == ("error", f"command timed out after {_JOB_TIMEOUT:g}s")

    # A command that cannot even start (its directory is gone) raises to
    # the caller, which records the failure: there is nothing to kill.
    # So does one that is never spawned (a NUL byte in the command).
    with pytest.raises(OSError):
        cron_agent._run_command_job({"id": "t5", "command": "true"}, tmp_path / "gone", 5.0)
    with pytest.raises(ValueError):
        cron_agent._run_command_job({"id": "t6", "command": "true \0"}, tmp_path, 5.0)


@posix_only("SIGCHLD, and a kernel that reaps the children of a process ignoring it, are POSIX")
def test_a_command_job_ends_in_a_host_that_ignores_sigchld(tmp_path: Path) -> None:
    """A host whose children the kernel reaps still sees its command jobs end.

    A process that ignores ``SIGCHLD``, a disposition it inherits from
    whatever launched it, never has a zombie child: the kernel reaps the
    shell as it exits.  The wait watches for the exit without reaping
    and then finds no child to ask about, which is an exit and not a
    shell that runs until the job's timeout.
    """
    # In a process of its own: the pytest worker's other children must keep their status.
    code = (
        "import signal\n"
        "from pathlib import Path\n"
        "from kiss.agents.sorcar import cron_agent\n"
        "signal.signal(signal.SIGCHLD, signal.SIG_IGN)\n"
        "print(cron_agent._run_command_job("
        f"{{'id': 't-ign', 'command': 'echo hi'}}, Path({str(tmp_path)!r}), {_JOB_TIMEOUT}))\n"
    )
    child = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
        env=source_pinned_env(),
    )
    assert child.returncode == 0, child.stderr
    assert child.stdout.strip().splitlines()[-1] == "('ok', 'hi')"


def test_command_job_does_not_read_the_schedulers_stdin(tmp_path: Path) -> None:
    """A scheduled command gets an empty stdin, not the scheduler's own.

    Nobody answers an unattended command.  One that reads stdin (``cat``,
    ``ssh``, ``ffmpeg``) inherited the scheduler's: the terminal of a
    ``kiss-cron --daemon``, the pipe a launcher keeps to the daemon.  It
    sat there until the job's timeout and took input meant for the
    scheduler.  The job runs here in a child whose stdin is a pipe that
    stays open and silent until the job is over.
    """
    code = (
        "from pathlib import Path\n"
        "from kiss.agents.sorcar import cron_agent\n"
        "print(cron_agent._run_command_job("
        f"{{'id': 't-stdin', 'command': 'cat'}}, Path({str(tmp_path)!r}), 3.0))\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        env=source_pinned_env(),
    )
    try:
        assert child.wait(timeout=120) == 0
        assert child.stdout is not None
        assert child.stdout.read().strip().splitlines()[-1] == "('silent', None)"
    finally:
        child.kill()
        child.communicate()


@pytest.mark.parametrize(
    "launch",
    ["setsid sh -c {inner} </dev/null >/dev/null 2>&1 & sleep 300", "setsid sh -c {inner} &"],
    ids=["shell-waits", "shell-exited"],
)
def test_setsid_descendant_is_killed_on_timeout(tmp_path: Path, launch: str) -> None:
    """A ``setsid``-daemonizing descendant must not survive the timeout.

    ``killpg`` alone cannot reach a child that created its own session:
    the escapee here would prove survival by touching a marker file as
    soon as the test, once the run has returned, lets it go on (not at a
    fixed time after the timeout: a kill that reads every process of a
    crowded table takes seconds).  The tree kill must find it through the
    ``/proc`` parent chain and kill its new group too.  The chain ends
    with the shell: one that starts the child and exits at once leaves
    it to init, and only the output pipes the child inherited keep the
    run open until the timeout.  That child ran on and wrote; the kill
    must find it by the mark the run put in its environment.
    """
    if os.name == "nt" or not Path("/usr/bin/setsid").exists() or not Path("/proc").exists():
        pytest.skip("POSIX setsid and /proc required")
    pid_file = tmp_path / "escaped.pid"
    go_on = tmp_path / "go-on"
    marker = tmp_path / "escaped-wrote"
    mark = _test_mark()
    inner = (
        f"echo $$ > {_q(pid_file)}; "
        f"i=0; until [ -e {_q(go_on)} ]; do [ $i -lt 600 ] || exit; sleep 0.05; i=$((i+1)); done; "
        f"touch {_q(marker)}; sleep 300"
    )
    command = f"export {mark}; " + launch.format(inner=shlex.quote(inner))
    try:
        status, text = cron_agent._run_command_job(
            {"id": "t-setsid", "command": command}, tmp_path, 0.5,
        )
        assert status == "error"
        assert text is not None and "timed out" in text
        (escaped_pid,) = _recorded_pids(pid_file, 1)
        assert _wait_pid_dead(escaped_pid), (
            f"setsid descendant {escaped_pid} of the timed-out cron "
            f"command survived the process-tree kill"
        )
        go_on.touch()
        time.sleep(1.0)
        assert not marker.exists(), (
            "the setsid descendant kept running and wrote after the timeout"
        )
    finally:
        # Never leak a detached sleeping tree out of the test run.
        kill_env_marked(mark)


def test_timed_out_command_reports_error_via_execute_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_execute_job`` records a timed-out command's error in the store.

    Drives the REAL production path — ``_execute_job`` →
    ``_run_command_job`` with the module timeout constant → ``_deliver``
    (local log) → persisted ``last_status``/``last_summary`` — against
    an isolated ``KISS_HOME`` job store, with the constant shortened so
    the command genuinely times out and its background child dies.
    """
    use_home(monkeypatch, tmp_path)
    monkeypatch.setattr(cron_agent, "COMMAND_TIMEOUT_SECONDS", _JOB_TIMEOUT)
    pid_file = tmp_path / "child.pid"
    mark = _test_mark()
    job = {
        "id": "t-exec",
        "name": "timeout-job",
        "command": f"export {mark}; (sleep 300) & echo {_BG_PID} > {_q(pid_file)}; sleep 300",
        "deliver": "local",
        "enabled": True,
        "schedule": "every 1h",
        "next_run_at": 0.0,
    }
    cron_agent.save_jobs([job])
    try:
        start = time.monotonic()
        cron_agent._execute_job(dict(job))
        assert time.monotonic() - start < 30
        stored = {j["id"]: j for j in cron_agent.load_jobs()}["t-exec"]
        assert stored["last_status"] == "error"
        assert f"timed out after {_JOB_TIMEOUT:g}s" in stored["last_summary"]
        # The error was delivered to the job's local output log.
        log = tmp_path / "cron" / "output" / "t-exec.md"
        assert log.exists() and f"timed out after {_JOB_TIMEOUT:g}s" in log.read_text()
        # And the command's background child died with the tree.
        (child_pid,) = _recorded_pids(pid_file, 1, timeout_s=0)
        assert _wait_pid_dead(child_pid)
    finally:
        kill_env_marked(mark)


@posix_only(
    "the /proc parent-chain walk, sh subshells and os.killpg; Windows kills the "
    "tree through the Job Object (covered by the timeout tests above)",
)
def test_proc_descendants_sees_multi_level_tree() -> None:
    """The /proc walk finds grandchildren, not only direct children.

    A real shell spawns a nested subshell tree; every level must appear
    in the descendant set used by the tree kill.
    """
    if not Path("/proc").exists():
        pytest.skip("/proc required")
    mark = f"KISS_CRON_RUN_{uuid.uuid4().hex}"
    proc = subprocess.Popen(
        "sh -c 'sh -c \"sleep 30\" & sleep 30' & sleep 30",
        shell=True,
        start_new_session=True,
        env={**os.environ, mark: "1"},
    )
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if len(cron_agent._proc_descendants(proc.pid)) >= 3:
                break
            time.sleep(0.05)
        descendants = cron_agent._proc_descendants(proc.pid)
        assert len(descendants) >= 3, descendants
        cron_agent._kill_command_tree(proc, mark)
        for pid in descendants:
            assert _wait_pid_dead(pid), f"descendant {pid} survived"
    finally:
        try:
            os.killpg(proc.pid, 9)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait(timeout=10)


@posix_only("the /proc parent-chain walk and setsid(1) are Linux's")
def test_the_tree_kill_ends_a_parent_before_its_child(tmp_path: Path) -> None:
    """A descendant shell is killed before the child it waits for, not after.

    The descendants that left the command's group were killed in the order a
    set of their pids yields them.  A ``setsid sh -c 'build; publish'`` whose
    ``build`` came first saw it end and started ``publish`` before its own
    signal arrived: one timed-out command in fifty on a loaded 80-core Linux
    (full suite of 2026-11-25, ``shell-waits`` above).  The tree is started
    here once, and the order in which the kill enters ``_kill_pinned`` for
    the two is recorded and checked.
    """
    if not Path("/usr/bin/setsid").exists() or not Path("/proc").exists():
        pytest.skip("POSIX setsid and /proc required")
    mark = f"KISS_CRON_RUN_{uuid.uuid4().hex}"
    pid_file = tmp_path / "pids"
    acted = tmp_path / "acted"
    inner = f"sleep 300 & echo $$ $! > {_q(pid_file)}; wait; touch {_q(acted)}"
    shell = subprocess.Popen(
        f"setsid sh -c {shlex.quote(inner)} & wait",
        shell=True, start_new_session=True, env={**os.environ, mark: "1"},
    )
    try:
        parent, child = _recorded_pids(pid_file, 2)
        order: list[int] = []
        with Pause(cron_agent._kill_pinned.__code__, functools.partial(_record_pid, order)):
            cron_agent._kill_command_tree(shell, mark)
        assert parent in order and child in order, order
        assert order.index(parent) < order.index(child), "the child was killed before its parent"
        for pid in (parent, child):
            assert _wait_pid_dead(pid), f"process {pid} of the tree survived its kill"
        assert not acted.exists(), "the parent outlived its child and ran its next command"
    finally:
        with contextlib.suppress(ProcessLookupError):  # the shell is not reaped yet
            os.killpg(shell.pid, signal.SIGKILL)
        kill_env_marked(f"{mark}=1")
        shell.wait(timeout=10)


# Runs a program as init of a pid namespace of its own, with a /proc of that namespace.
_PID_NAMESPACE = [
    "unshare", "--user", "--map-root-user", "--pid", "--fork", "--kill-child", "--mount-proc",
]
# Holds ``_kill_command_tree`` at the entry of the function named by its argument, ends a
# descendant there, lets the shell reap it and starts a stranger under the pid that freed.
_PID_REUSE_DRIVER = r"""
import os, subprocess, sys, threading, time
from pathlib import Path

from kiss.agents.sorcar import cron_agent
from kiss.tests.server.pause import Pause

mark = "KISS_CRON_RUN_pid_reuse"


def state(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0]
    except OSError:
        return ""


def recorded(name):
    return [int(pid) for pid in Path(name).read_text().split()] if Path(name).exists() else []


def until(condition):
    deadline = time.monotonic() + 30
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


# Descendants that left the shell's group: the one whose pid is reused, and a shell with
# a child, both without the run's mark, which only the parent chain leads to.
shell = subprocess.Popen(
    "setsid sh -c 'echo $$ > reused; exec sleep 300' & "
    "setsid env -i sh -c 'sleep 300 & echo $$ $! > unmarked; wait' & wait",
    shell=True, start_new_session=True, env={**os.environ, mark: "1"},
)
assert until(lambda: len(recorded("reused")) == 1 and len(recorded("unmarked")) == 2)
victim, unmarked = recorded("reused")[0], recorded("unmarked")
with Pause(getattr(cron_agent, sys.argv[1]).__code__, lambda frame_locals: True) as held:
    killer = threading.Thread(target=cron_agent._kill_command_tree, args=(shell, mark))
    killer.start()
    assert held.paused.wait(30), "the kill never reached the gate"
    os.kill(victim, 9)
    assert until(lambda: not state(victim)), "the shell never reaped its child"
    for _ in range(20):
        Path("/proc/sys/kernel/ns_last_pid").write_text(str(victim - 1))
        stranger = subprocess.Popen(["sleep", "300"], start_new_session=True)
        if stranger.pid == victim:
            break
        stranger.kill()
        stranger.wait()
    held.release()
    killer.join(30)
escapees_dead = until(lambda: all(state(pid) in ("", "Z") for pid in unmarked))
try:
    stranger.wait(timeout=1)
    stranger_alive = False
except subprocess.TimeoutExpired:
    stranger_alive = True
print(f"reused={stranger.pid == victim} escapees_dead={escapees_dead} alive={stranger_alive}")
"""


@posix_only("pid namespaces and the /proc parent-chain walk are Linux's")
@pytest.mark.parametrize(
    "gate", ["_pin_descendants", "_parent_pid", "kill_process_group"],
    ids=["before-the-pin", "pinned-unchecked", "after-the-pin"],
)
def test_the_tree_kill_spares_a_stranger_under_a_dead_descendants_pid(
    tmp_path: Path, gate: str,
) -> None:
    """The tree kill signals the descendants it found, not whoever has their pids by then.

    The descendants were a snapshot of pids, signalled after the kill of the
    shell's group, each with the group ``getpgid`` then named for its pid.  A
    descendant that ended and was reaped in between left its pid to the next
    process: a stranger under that pid was killed, and its whole process group
    with it (audit 2026-11-21, S3 F3).  Each descendant is held by its open
    ``/proc`` directory, through which it is checked and signalled.  The pid is
    reused for real, in a pid namespace of the driver's own (nothing of the host
    can get the pid or the signal), before the descendants are pinned, before
    their parents are read and after: the stranger lives, and the descendants
    that left the group and dropped the run's mark, which only the parent chain
    leads to, are killed all the same.
    """
    try:
        can_set_pid = subprocess.run(
            [*_PID_NAMESPACE, "sh", "-c", "echo 1 > /proc/sys/kernel/ns_last_pid"],
            capture_output=True, timeout=60,
        ).returncode == 0
    except OSError:
        can_set_pid = False
    if not can_set_pid:
        pytest.skip("no pid namespace of its own for this user (unshare, user namespaces)")
    driver = subprocess.run(
        [*_PID_NAMESPACE, sys.executable, "-c", _PID_REUSE_DRIVER, gate],
        cwd=tmp_path, capture_output=True, text=True, timeout=180, env=source_pinned_env(),
    )
    assert driver.returncode == 0, driver.stderr
    assert driver.stdout.strip() == "reused=True escapees_dead=True alive=True"


@posix_only("the shell's $$/$! are OS pids and the kill is a POSIX killpg")
@pytest.mark.parametrize(
    ("tail", "stop"),
    [
        ("while true; do echo tick; sleep 0.05; done", KeyboardInterrupt),
        ("wait", KeyboardInterrupt),
        ("exit", KeyboardInterrupt),
        ("exit", cron_agent._HostStopping),
    ],
    ids=["chatty", "quiet", "shell-exited", "shell-exited-as-the-host-stops"],
)
def test_interrupted_command_job_kills_tree(
    tmp_path: Path, tail: str, stop: type[KeyboardInterrupt],
) -> None:
    """A Stop landing in ``_run_command_job``'s wait must kill the command tree.

    ``cron_job("run_now")`` runs ``_execute_job`` on the cron agent's
    task thread, where the daemon's Stop arrives as the asynchronously
    injected ``KeyboardInterrupt`` (and ``kiss-cron --run`` gets Ctrl-C
    the same way).  Before the fix only a ``TimeoutExpired`` killed the
    tree: the interrupt propagated out of ``communicate`` and the
    command, in its own process group, ran on unattended.  The command
    here records the shell's and a background child's pids, then either
    prints a line every 50 ms, so ``communicate``'s selector loop keeps
    returning to Python bytecode where the interrupt can land, or sits
    quietly in ``wait``: a single ``communicate(timeout=300)`` then slept
    in its selector for the whole job timeout and the Stop stayed
    pending until then, so the wait must be taken in short slices.
    Or the shell exits at once and leaves the child the output pipes
    that keep the run open: ``communicate`` reaped that shell as the
    interrupt passed through it, and the group of a reaped shell was
    left alone.  The child, started without the run's mark (``env -i``),
    is in that group and nowhere else to be found; the stop of the
    scheduler's host looks nowhere else in any case.
    """
    pid_file = tmp_path / "pids"
    command = f"env -i sleep 300 & echo $$ $! > {_q(pid_file)}; {tail}"
    outcome: dict[str, Any] = {}
    worker = threading.Thread(target=_run_job_into, args=(command, tmp_path, outcome), daemon=True)
    pins: list[int | None] = []
    try:
        worker.start()
        shell_pid, child_pid = _recorded_pids(pid_file, 2)
        # Nothing was killed yet: both pids are still the command's own.
        pins = [_pin(shell_pid), _pin(child_pid)]
        deadline = time.monotonic() + 30.0
        while tail == "exit" and not _is_zombie(shell_pid):
            assert time.monotonic() < deadline, "the shell never exited"
            time.sleep(0.02)
        assert worker.ident is not None
        assert inject_async_exception(worker.ident, stop) == 1
        worker.join(timeout=10)
        assert not worker.is_alive(), "the interrupt never ended the wait"
        assert isinstance(outcome.get("exc"), stop), outcome
        for pid in (shell_pid, child_pid):
            assert _wait_pid_dead(pid), (
                f"process {pid} of the interrupted cron command survived (orphaned tree)"
            )
    finally:
        if worker.is_alive() and worker.ident is not None:
            inject_async_exception(worker.ident, KeyboardInterrupt)
            worker.join(timeout=30)
        for pin in pins:
            _kill_pin(pin)


# Hosts the scheduler as the kiss-web daemon does: starts it and, once its tick has the
# due job running, runs another on a thread of its own (as the cron agent's task does);
# stops the scheduler when the commands have recorded their pids in the files named.
_SCHEDULER_HOST = """
import contextlib, sys, threading, time
from pathlib import Path

from kiss.agents.sorcar import cron_agent
from kiss.core.processes import waitid_exited
from kiss.core.tool_interrupt import inject_async_exception


def run_now():
    with contextlib.suppress(KeyboardInterrupt):
        cron_agent.cron_job("run_now", job_id="t-called")


def recorded(names):
    while not all(Path(name).exists() and Path(name).read_text().split() for name in names):
        time.sleep(0.02)


group, called, session, shell = sys.argv[1:]
stop = cron_agent.start_scheduler_thread(interval=3600)
recorded([group, session])
caller = threading.Thread(target=run_now, daemon=True)
caller.start()
recorded([called])
# The shell that exits has exited (the host's child, not reaped) when the Stop arrives.
while shell == "exits" and waitid_exited(int(Path(group).read_text().split()[0])) is None:
    time.sleep(0.02)
cron_agent.stop_scheduler_thread(stop)
print(sorted(cron_agent.running_job_ids()))
inject_async_exception(caller.ident, KeyboardInterrupt)
caller.join(30)
"""


@posix_only("the shell's $$/$! are OS pids and the kill is a POSIX killpg")
@pytest.mark.parametrize(
    ("command", "shell"),
    [
        (
            "sleep 300 & echo $$ $! > {group}; {setsid} sh -c {inner} >/dev/null 2>&1 & wait",
            "waits",
        ),
        ("{setsid} sh -c {inner} & echo $$ > {group}", "exits"),
        ("sleep 300 & echo $$ $! > {group}; {setsid} sh -c {inner} >/dev/null 2>&1 &", "exits"),
    ],
    ids=["shell-waits", "shell-exited", "shell-exited-child-in-its-group"],
)
def test_a_stopped_scheduler_ends_the_command_jobs_it_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, shell: str,
) -> None:
    """The command jobs a scheduler has running end with it, not after its daemon.

    ``stop_scheduler_thread``, all the kiss-web daemon does about cron as it
    shuts down, ended the loop and left the runs to their daemon threads.  The
    daemon exited, and a command went on in its own session, with no timeout
    left to end it and no run lock to keep the next daemon from starting the
    job beside it (audit 2026-11-21, S3 F1).  The runs are stopped, without a
    traceback in the host's log: the command's process group is gone when the
    host has exited, and so is the run of a shell that had exited, kept open
    by the pipes its descendant holds.  So is the child such a shell left in
    its group: ``Popen.communicate`` reaped the shell as the Stop passed
    through it, the group of a reaped shell is not signalled (its id may be a
    stranger's), and the child ran on with the run over and its lock free
    (review of that fix).  What moved to a session of its own is
    left to carry on, unlike under a timeout or a Stop of the run:
    ``install.sh`` run by a job restarts this very daemon from one, and must
    outlive the daemon it stops.  A ``run_now`` is its caller's to stop, under
    the daemon the cron agent's task, which the daemon stops with its tasks: it
    is still running after the scheduler's stop, and ends on its caller's.
    """
    use_home(monkeypatch, tmp_path)
    group, called, session = tmp_path / "group", tmp_path / "called", tmp_path / "session"
    inner = shlex.quote(f"echo $$ > {_q(session)}; exec sleep 300")
    mark = _test_mark()
    job = {"deliver": "local", "enabled": True, "schedule": "every 1h"}
    cron_agent.save_jobs([
        {
            **job, "id": "t-stop", "name": "outlives-its-daemon", "next_run_at": time.time(),
            "command": command.format(group=_q(group), inner=inner, setsid=_SETSID),
        },
        {
            **job, "id": "t-called", "name": "run-now", "next_run_at": time.time() + 3600,
            "command": f"echo $$ > {_q(called)}; exec sleep 300",
        },
    ])
    names = (group, called, session)
    try:
        mark_name, mark_value = mark.split("=")
        host = subprocess.run(
            [sys.executable, "-c", _SCHEDULER_HOST, *map(str, names), shell],
            capture_output=True, text=True, timeout=120,
            env=source_pinned_env(**{mark_name: mark_value}),
        )
        pids = [int(pid) for name in names for pid in name.read_text().split()]
        assert host.returncode == 0 and "Traceback" not in host.stderr, host.stderr
        assert host.stdout.strip() == "['t-called']", "only the scheduler's own run is stopped"
        for pid in pids[:-1]:
            assert _wait_pid_dead(pid), f"process {pid} of a command outlived its daemon"
        assert pid_alive(pids[-1]) and not _is_zombie(pids[-1]), (
            "what left the command's session was killed with it"
        )
    finally:
        kill_env_marked(mark)


# Returns inside ``Popen.__init__`` once the child is forked.  What a handler does after a
# Stop raised there is in no coverage report: a trace function that raises ends the tracing.
_FORK = subprocess.Popen._execute_child  # type: ignore[attr-defined]


@posix_only("the command's pid is probed and killed as an OS process group")
@pytest.mark.parametrize(
    ("where", "when", "timeout", "stop"),
    [
        (start_process_group, "return", 300.0, KeyboardInterrupt),
        (_FORK, "return", 300.0, KeyboardInterrupt),
        (_FORK, "return", 300.0, cron_agent._HostStopping),
        (cron_agent._communicate, "call", 300.0, KeyboardInterrupt),
        (cron_agent._kill_command_tree, "call", _JOB_TIMEOUT, KeyboardInterrupt),
    ],
    ids=[
        "as-the-spawn-returns", "inside-the-spawn", "inside-the-spawn-as-the-host-stops",
        "as-the-wait-begins", "as-the-timeout-kill-begins",
    ],
)
def test_a_stop_at_the_edges_of_the_wait_kills_the_command(
    tmp_path: Path, where: Any, when: str, timeout: float, stop: type[KeyboardInterrupt],
) -> None:
    """A Stop raised just before, at the start of or after the wait must end the command.

    The injected ``KeyboardInterrupt`` is raised at the check that ends
    a call, before the caller binds its result.  ``_run_command_job``
    spawned the command ahead of its ``try``, so an interrupt landing
    there skipped the handler that kills the tree: the command, in its
    own session, ran on with nobody to stop it, from a scratch directory
    ``_execute_job`` then removed.  The trace function raises the
    interrupt on the return of the spawn itself.  Or inside the spawn,
    once the child is forked: the spawn kills and reaps the command
    itself, and the handlers of the run's Stop and of its host's find a
    shell whose pid is no longer theirs to signal.  Or as the wait
    begins: ``Popen.communicate``, which read the output then, marked
    the ``Popen`` as communicating before it had set that up, a later
    ``communicate`` failed on it, and the reap, which called one, raised
    that failure in place of the interrupt, so the Stop was lost.  Or as
    the kill of a timed-out command begins: that kill and the reap take
    seconds in the timeout's handler, and an interrupt raised there was
    not caught by the handler that kills an interrupted command, its
    sibling, so whatever was not killed yet ran on.
    """
    spawned: list[int] = []
    previous = sys.gettrace()

    def stop_there(frame: FrameType, event: str, arg: Any) -> Any:
        if frame.f_code is not where.__code__:
            return None
        if event == when:
            sys.settrace(previous)
            spawned.append((frame.f_locals.get("proc") or frame.f_locals["self"]).pid)
            raise stop
        return stop_there

    mark = _test_mark()
    try:
        sys.settrace(stop_there)
        try:
            with pytest.raises(stop):
                cron_agent._run_command_job(
                    {"id": "t-spawn", "command": f"export {mark}; sleep 300"}, tmp_path, timeout,
                )
        finally:
            sys.settrace(previous)
        (pid,) = spawned
        assert _wait_pid_dead(pid), "the command the Stop landed around ran on unattended"
    finally:
        kill_env_marked(mark)


def _read_to_eof(pipe: IO[str], buffer: list[str]) -> None:
    """The body of ``subprocess.Popen._readerthread``, which only Windows has."""
    buffer.append(pipe.read())
    pipe.close()


def _outliving(*workers: threading.Thread, timeout_s: float = 10.0) -> list[str]:
    """Join every started worker under one deadline and name those still alive."""
    deadline = time.monotonic() + timeout_s
    for worker in workers:
        if worker.ident is not None:
            worker.join(max(0.0, deadline - time.monotonic()))
    return [worker.name for worker in workers if worker.is_alive()]


@posix_only("the reader threads Windows starts by itself are set up on a POSIX Popen")
def test_the_reap_leaves_a_pipe_to_the_thread_still_reading_it(tmp_path: Path) -> None:
    """The reap must not wait for a process the kill missed that holds an output pipe.

    On Windows ``Popen.communicate`` reads each pipe in a thread of its
    own (``stdout_thread``, ``stderr_thread``), blocked in ``read()``
    until every process that holds the pipe has exited, and a
    ``close()`` of the pipe waits for that read to return.  The reap
    closed both pipes, so with such a process left (nothing is killed
    there once ``communicate`` has reaped the shell as a Stop passes
    through it) the Stop hung until that process exited.  The threads
    are set up here the way ``Popen._communicate`` sets them up on
    Windows; the shell has exited and left a child holding stdout.
    Stderr's thread has not run yet, as when a Stop cut its start
    short: such a thread is not alive, and reads all the same.  The
    reaper and both readers are joined under one deadline once the
    straggler is released, and one that is still alive or that raised
    fails the test.
    """
    pid_file, release = tmp_path / "pid", tmp_path / "release"
    mark = _test_mark()
    mark_name, mark_value = mark.split("=")
    # The straggler ends once *release* exists (or after 30 s): a mark in
    # the environment of a system binary may be unreadable (macOS SIP).
    holder = (
        f"(i=0; while [ ! -e {_q(release)} ] && [ $i -lt 600 ]; "
        "do sleep 0.05; i=$((i+1)); done)"
    )
    proc = subprocess.Popen(
        f"{holder} 2>/dev/null & echo $! > {_q(pid_file)}; echo out",
        shell=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env={**os.environ, mark_name: mark_value},
    )
    assert proc.stdout is not None and proc.stderr is not None
    stdout_fd, stderr_fd = proc.stdout.fileno(), proc.stderr.fileno()
    output: dict[str, list[str]] = {"stdout": [], "stderr": []}
    failures: list[BaseException] = []
    readers = {
        name: threading.Thread(
            target=run_recording,
            args=(functools.partial(_read_to_eof, getattr(proc, name), buffer), failures),
            name=f"{name}-reader", daemon=True,
        )
        for name, buffer in output.items()
    }
    reap = threading.Thread(
        target=run_recording,
        args=(functools.partial(cron_agent._reap_killed_command, proc), failures),
        name="reaper", daemon=True,
    )
    for name, reader in readers.items():
        setattr(proc, f"{name}_thread", reader)
    try:
        readers["stdout"].start()
        # Only the shell held stderr: it is at its end once the shell has exited.
        assert _readable(stderr_fd, 10.0), "the shell never exited"
        (straggler,) = _recorded_pids(pid_file, 1)
        # The shell's line no longer waits in the pipe: stdout's reader took
        # it, so it is inside the read that a close would wait for.
        deadline = time.monotonic() + 10.0
        while _readable(stdout_fd, 0):
            assert time.monotonic() < deadline, "stdout was never read"
            time.sleep(0.01)
        reap.start()
        reap.join(cron_agent._REAP_SECONDS + 5.0)
        assert not reap.is_alive(), "the reap waits for the process that holds the pipe"
        assert pid_alive(straggler) and readers["stdout"].is_alive() and not proc.stdout.closed
        assert not proc.stderr.closed, "closed under a thread that is about to read it"
        assert proc.returncode == 0, "the shell was not reaped"
        # Once that process is gone the readers end, and the reap waits for them.
        readers["stderr"].start()
        release.touch()
        cron_agent._reap_killed_command(proc)
        assert not any(reader.is_alive() for reader in readers.values())
        assert proc.stdout.closed and proc.stderr.closed
        assert output == {"stdout": ["out\n"], "stderr": [""]}
    finally:
        # The straggler is released, and found by its mark where readable,
        # whether or not its pid was read.
        release.touch()
        kill_env_marked(mark)
        leaked = _outliving(reap, *readers.values())
        proc.wait(timeout=10)
        assert not leaked, f"workers outlived the cleanup: {leaked}"
        assert not failures, f"a worker raised: {failures!r}"


@posix_only("the CLI is interrupted with SIGINT and the shell's $$/$! are OS pids")
@pytest.mark.parametrize(
    "mode", [["--tick"], ["--daemon", "--interval", "1"]], ids=["tick", "daemon"],
)
def test_interrupted_cli_scheduler_kills_its_running_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: list[str],
) -> None:
    """Ctrl-C on ``kiss-cron --tick`` / ``--daemon`` must not leave its running commands behind.

    The jobs run in daemon threads, which the exiting process abandoned: a
    command, in its own process group (out of the terminal's SIGINT), ran on
    unattended, past the timeout whose watchdog died with the process (audit
    2026-11-10, S3 F3).  The job's timeout here is far away, so only the
    interrupt can end the command, and the CLI still dies of its SIGINT.
    """
    use_home(monkeypatch, tmp_path)
    pid_pipe = tmp_path / "pids"
    os.mkfifo(pid_pipe)
    mark = _test_mark()
    mark_name, mark_value = mark.split("=")
    cron_agent.save_jobs([{
        "id": "t-cli", "name": "cli", "deliver": "none", "enabled": True,
        "schedule": "every 1h", "next_run_at": time.time(), "timeout": 300,
        "command": f"sleep 300 & echo $$ $! > {_q(pid_pipe)}; wait",
    }])
    # Read-write, so the pipe has a writer from the start: readable once the command wrote.
    pid_reader = os.open(pid_pipe, os.O_RDWR | os.O_NONBLOCK)
    cli: subprocess.Popen[bytes] | None = None
    try:
        cli = subprocess.Popen(
            [sys.executable, "-c", _CLI_WITH_INTERRUPT_HANDLER, *mode],
            env=source_pinned_env(
                HOME=str(tmp_path), USERPROFILE=str(tmp_path), **{mark_name: mark_value},
            ),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )
        record = os.read(pid_reader, 100) if _readable(pid_reader, 60.0) else b""
        assert record.endswith(b"\n"), f"the command never ran: {record!r}"
        pids = [int(p) for p in record.split()]
        assert len(pids) == 2, record
        cli.send_signal(signal.SIGINT)
        assert cli.wait(timeout=60) == -signal.SIGINT
        for pid in pids:
            assert _wait_pid_dead(pid), (
                f"process {pid} of the interrupted CLI's command outlived it (orphaned tree)"
            )
    finally:
        os.close(pid_reader)
        if cli is not None:
            cli.kill()
            cli.wait(timeout=10)
        kill_env_marked(mark)
