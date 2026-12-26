# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Process probes and process-group control that behave the same on POSIX and Windows.

The POSIX idioms these wrap are actively harmful on Windows rather than
merely missing: ``os.kill(pid, 0)`` there means ``CTRL_C_EVENT`` and
delivers Ctrl+C to every process on the console (the caller included),
and ``os.killpg`` / ``start_new_session`` do not exist.  Every liveness
probe and every "stop this child and its descendants" call in the
project goes through this module.

A command started here by code that runs for a guest of the machine
(:mod:`kiss.core.user_context`) starts in that guest's sandbox whether or
not the caller thought of it (:func:`start_process_group`).  The probes
of the machine this module runs itself (``ps``, ``taskkill``, Bash asked
for its version) are helpers of the daemon and stay outside it
(:func:`_run_helper`).
"""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import re
import selectors
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from functools import cache
from types import FrameType
from typing import IO, Any, Literal, overload

from kiss.core import user_context
from kiss.core.locked import locked_call
from kiss.core.tool_interrupt import call_without_injection

logger = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"

_WINDOWS_BASH_CANDIDATES = (
    r"C:\Program Files\Git\bin\bash.exe",
    r"C:\Program Files\Git\usr\bin\bash.exe",
    r"C:\Program Files (x86)\Git\bin\bash.exe",
)

#: Where a daemon publishes the workspace of its running channel task, for
#: the channel tools it builds itself (:mod:`kiss.agents.sorcar.channel_workspace`).
WORKSPACE_ENV_VAR = "KISS_CHANNEL_WORKSPACE"


def child_environ() -> dict[str, str]:
    """Return the environment of a process this one starts: a copy of its own to add to.

    Copied name by name: ``dict(os.environ)``, ``os.environ.copy()`` and
    ``{**os.environ}`` list the names and then look each one up, and
    raise ``KeyError`` for a variable another thread removed in between
    (a settings save that takes a key out, a channel task that leaves
    its workspace).

    Without :data:`WORKSPACE_ENV_VAR`: it is the choice of whatever
    channel task runs in this process, and nothing a child reads (a
    channel CLI is told its account).  A command of another task that
    was given it, a test session among them, found a workspace held
    that it had not entered, and a shell or a helper started meanwhile
    kept it for good.
    """
    env = {name: value for name in os.environ if (value := os.environ.get(name)) is not None}
    env.pop(WORKSPACE_ENV_VAR, None)
    return env


def suppress_error_dialogs() -> None:
    """Keep this process, and the children it starts, from blocking on a Windows error dialog.

    Unless a process has opted out, Windows answers some failed system
    calls with a modal dialog instead of an error code: ``CreateProcess``
    of a file that is not a valid executable, for one, shows "This
    version of %1 is not compatible with the version of Windows you're
    running" and returns only once somebody clicks it.  A process that
    was started with a hidden window or by a service has nobody to
    click, so the call blocks forever: a daemon starting a corrupt
    converter or CLI would hang instead of logging the ``OSError``.
    The opt-out is inherited by child processes, so one call at daemon
    start covers every agent and CLI it launches.  A no-op elsewhere.
    """
    if IS_WINDOWS:  # pragma: no cover — Windows-only branch
        import msvcrt

        msvcrt.SetErrorMode(  # type: ignore[attr-defined]
            msvcrt.GetErrorMode()  # type: ignore[attr-defined]
            | msvcrt.SEM_FAILCRITICALERRORS  # type: ignore[attr-defined]
            | msvcrt.SEM_NOOPENFILEERRORBOX  # type: ignore[attr-defined]
        )


def find_bash() -> str | None:
    """Return the ``bash`` executable to run shell scripts with, or ``None``.

    ``shutil.which("bash")`` on every platform; on Windows, where the Git
    for Windows installer adds only ``Git\\cmd`` to ``PATH`` and leaves
    ``bash.exe`` in ``Git\\bin``, the usual install locations are probed
    as well: Git for all users, and Git for this user alone in
    ``%LOCALAPPDATA%\\Programs\\Git`` (where the KISS Sorcar setup
    program also puts the Git it downloads).  The ``bash.exe`` of
    Windows itself (``System32``) is never the answer: it starts the
    Windows Subsystem for Linux, a different machine as far as paths
    and programs go, or just says that no distribution is installed.
    ``subprocess.Popen(["bash", ...])`` there fails with ``WinError 2``
    unless the caller passes the path this returns.

    Returns:
        Absolute path of the bash executable, or ``None`` when none is
        installed.
    """
    found = shutil.which("bash")
    if not IS_WINDOWS:
        return found
    system32 = os.path.join(  # pragma: no cover — Windows only
        os.environ.get("SystemRoot", r"C:\Windows"), "System32"
    )
    if found and os.path.normcase(os.path.dirname(found)) != os.path.normcase(
        system32
    ):  # pragma: no cover — Windows only
        return found
    user_git = os.path.join(  # pragma: no cover — Windows only
        os.environ.get("LOCALAPPDATA", ""), "Programs", "Git", "bin", "bash.exe"
    )
    for candidate in (*_WINDOWS_BASH_CANDIDATES, user_git):  # pragma: no cover — Windows only
        if os.path.exists(candidate):
            return candidate
    return None  # pragma: no cover — Windows without Git bash


def _run_helper(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
    """``subprocess.run`` of a probe of the machine, whoever the calling code runs for.

    The probes of this module (``ps``, ``taskkill``, Bash asked for its
    version) are programs and arguments the daemon chose, and what they
    print stays with the daemon.  In a guest context they start as
    helpers of the daemon (:func:`kiss.core.guest.helper`): the spawn
    guard would refuse them, and in the guest's sandbox ``taskkill`` and
    a signal to another sandbox's processes would not work.  A helper's
    environment is :func:`kiss.core.guest.helper_env`, without the
    machine's keys; no caller names one of its own.
    """
    if user_context.current() is None:
        return subprocess.run(argv, **kwargs)
    from kiss.core import guest

    with guest.helper():
        return subprocess.run(argv, env=guest.helper_env(), **kwargs)


def _in_sandbox(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Return the ``Popen`` arguments that start a guest's command in the guest's sandbox.

    Called in a guest context.  A command that is the sandbox
    launcher's already (the caller made it with
    :func:`kiss.core.guest.command`) and one started inside
    :func:`kiss.core.guest.helper` are left as they are.  Any other is
    wrapped here: the folder it starts in (``cwd``) is the work folder
    of its policy, and its environment is the policy's.  The caller's
    ``env`` is dropped: it is the daemon's environment, or made from it;
    a caller with variables for a guest's program wraps the command
    itself and names them (``extra_env``).  A ``shell=True`` command
    becomes the argument vector the shell would have got.  A command
    without a ``cwd`` starts in the guest's home: the folder the daemon
    runs in is not the guest's to see.

    Raises:
        kiss.core.guest.SpawnRefused: The command cannot be put in the
            sandbox (``executable=``, positional ``Popen`` arguments
            after the command, a folder the guest may not work in, a
            machine without a sandbox).  It is a ``PermissionError``:
            to the callers of this module's wrappers, a command that
            could not be started.
    """
    from kiss.core import guest

    command = args[0] if args else kwargs.get("args")
    ctx = user_context.current()
    if ctx is None or not guest.confined():
        return args, kwargs
    cwd = kwargs.get("cwd")
    start_in = cwd or os.path.realpath(ctx.home)
    if guest.sandboxed(command):
        return args, {**kwargs, "cwd": start_in}
    shell = kwargs.get("shell")
    if command is None or len(args) > 1 or (kwargs.get("executable") and not shell):
        raise guest.SpawnRefused(
            f"{command!r} was not started: this way of starting a program "
            "cannot be put in a guest's sandbox"
        )
    single = isinstance(command, (str, bytes, os.PathLike))
    words = [command] if single else list(command)
    if shell:
        words = [kwargs.get("executable") or "/bin/sh", "-c", *words]
    try:
        argv, env = guest.command(
            [os.fsdecode(word) for word in words], os.fspath(cwd) if cwd else ""
        )
    except guest.Refused as e:
        raise guest.SpawnRefused(str(e)) from e
    rest = {k: v for k, v in kwargs.items() if k not in ("args", "shell", "executable")}
    return (argv,), {**rest, "env": env, "cwd": start_in}


@cache
def bash_version(executable: str | None = None) -> tuple[int, int]:
    """Return the major and minor version of *executable*, or ``(0, 0)`` if unknown.

    The probe uses the same Bash path :func:`find_bash` gives shell-tool
    callers, including Git Bash outside Windows ``PATH``.  Its result is
    cached because shell scanning asks for it on every command.  An absent,
    unstartable or unparseable Bash is treated as the oldest version so
    safety checks take their conservative branch.

    Args:
        executable: Bash to probe; ``None`` uses :func:`find_bash`.

    Returns:
        ``(major, minor)``, or ``(0, 0)`` when no reliable answer is available.
    """
    path = executable or find_bash()
    if path is None:
        return (0, 0)
    try:
        result = _run_helper(
            [path, "--noprofile", "--norc", "-c",
             'printf "%s.%s" "${BASH_VERSINFO[0]}" "${BASH_VERSINFO[1]}"'],
            capture_output=True, text=True, timeout=5, check=False,
        )
        major, minor = result.stdout.split(".", 1)
        return int(major), int(minor)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return (0, 0)


# ``signal.SIGKILL`` does not exist on Windows.  Callers that want an
# unconditional kill pass this; :func:`kill_process_group` ignores the
# signal there anyway (``taskkill /F`` is the only option).
SIGKILL: int = getattr(signal, "SIGKILL", signal.SIGTERM)

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259
_ERROR_ACCESS_DENIED = 5
_MAX_WINDOWS_PID = 0xFFFFFFFF  # a Windows pid is a DWORD


def _windows_pid_alive(pid: int) -> bool:  # pragma: no cover — Windows-only branch
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        # Access denied means the process exists but belongs to someone else.
        last_error: int = ctypes.get_last_error()  # type: ignore[attr-defined]
        return last_error == _ERROR_ACCESS_DENIED
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == _STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def pid_alive(pid: int) -> bool:
    """Return whether the OS process *pid* currently exists.

    On POSIX this probes with ``os.kill(pid, 0)``, which sends no signal
    but performs the kernel's existence and permission checks; on
    Windows it opens the process handle and checks its exit status.

    Args:
        pid: The process id to probe.  ``pid <= 0`` never names a single
            process (``0`` is the caller's own process group, negative
            values address whole groups), so it is reported dead without
            signalling anything; so is a number beyond the OS's pid
            type (a corrupt pidfile's), which the probes refuse with
            an error that is no ``OSError``.

    Returns:
        True when the process exists (even if it belongs to another
        user), False when it does not.
    """
    if pid <= 0:
        return False
    if IS_WINDOWS:  # pragma: no cover — Windows-only branch
        return pid <= _MAX_WINDOWS_PID and _windows_pid_alive(pid)
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError):  # OverflowError: beyond ``pid_t``
        return False
    except PermissionError:
        return True
    except OSError:  # pragma: no cover — not reachable without doubles on Linux
        return False
    return True


# Windows: pid -> Job Object handle of a child started by
# :func:`popen_process_group`.  Windows only tracks parent pids, so a
# ``taskkill /T`` tree walk loses any descendant whose parent already
# exited (Git bash's fork+exec leaves exactly such orphans); a Job Object
# keeps every descendant, however re-parented, and terminates them all.
_WINDOWS_JOBS: dict[int, int] = {}
# Reentrant for ``locked_call``: both takers run on task threads (the
# Bash tool's spawn and its cleanup kill), where a Stop injection
# landing right after a plain ``with``'s ``__enter__`` would leak the
# lock for every later child of the daemon.
_WINDOWS_JOBS_LOCK = threading.RLock()
_JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION = 1
_JOB_OBJECT_BASIC_PROCESS_ID_LIST = 3
_CREATE_SUSPENDED = 0x00000004


def _windows_job_active_processes(job: int) -> int:  # pragma: no cover — Windows-only branch
    """Return how many processes are still alive in Job Object *job* (0 when unknown)."""
    import ctypes
    from ctypes import wintypes

    class _Accounting(ctypes.Structure):
        _fields_ = [
            ("TotalUserTime", wintypes.LARGE_INTEGER),
            ("TotalKernelTime", wintypes.LARGE_INTEGER),
            ("ThisPeriodTotalUserTime", wintypes.LARGE_INTEGER),
            ("ThisPeriodTotalKernelTime", wintypes.LARGE_INTEGER),
            ("TotalPageFaultCount", wintypes.DWORD),
            ("TotalProcesses", wintypes.DWORD),
            ("ActiveProcesses", wintypes.DWORD),
            ("TotalTerminatedProcesses", wintypes.DWORD),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    info = _Accounting()
    ok = kernel32.QueryInformationJobObject(
        ctypes.c_void_p(job),
        _JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION,
        ctypes.byref(info),
        ctypes.sizeof(info),
        None,
    )
    return int(info.ActiveProcesses) if ok else 0


def _windows_job_pids(kernel32: Any, job: int) -> list[int]:  # pragma: no cover — Windows-only
    """Return the pids of the processes in Job Object *job*.

    The job fills the buffer it is given and says how many processes
    it has: a list the buffer cut short is asked for again with room
    for twice that many, since the job may have taken more by then.
    """
    import ctypes
    from ctypes import wintypes

    room = 64
    while True:

        class _Pids(ctypes.Structure):
            _fields_ = [
                ("NumberOfAssignedProcesses", wintypes.DWORD),
                ("NumberOfProcessIdsInList", wintypes.DWORD),
                ("ProcessIdList", ctypes.c_size_t * room),
            ]

        pids = _Pids()
        kernel32.QueryInformationJobObject(
            ctypes.c_void_p(job),
            _JOB_OBJECT_BASIC_PROCESS_ID_LIST,
            ctypes.byref(pids),
            ctypes.sizeof(pids),
            None,
        )
        if pids.NumberOfAssignedProcesses <= room:
            return list(pids.ProcessIdList[: pids.NumberOfProcessIdsInList])
        room = 2 * pids.NumberOfAssignedProcesses


def _windows_pin_job_members(pid: int, pinned: list[int]) -> None:  # pragma: no cover — Windows
    """Add to *pinned* a handle on every process in the Job Object of *pid* but *pid* itself.

    The caller holds ``_WINDOWS_JOBS_LOCK``, keeps a Stop from being
    raised in here (between the opening of a handle and its entry in
    the list) and closes the handles (:func:`_windows_unpin_members`).
    They are what the end of the job's processes is waited for with
    (:func:`_windows_all_exited`): the job itself counts a process out
    as soon as it is terminated, and lists none from then on, while the
    process still holds its files.  The handles are therefore opened
    before the job is terminated, and a process the job starts between
    the two is not among them.
    """
    import ctypes
    from ctypes import wintypes

    job = _WINDOWS_JOBS.get(pid)
    if job is None:
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    in_job = wintypes.BOOL()
    for member in _windows_job_pids(kernel32, job):
        handle = _windows_pin_process(member) if member != pid else None
        if handle is None:
            continue
        # The number may be another process's by now: only a member is waited for.
        if (
            kernel32.IsProcessInJob(
                ctypes.c_void_p(handle), ctypes.c_void_p(job), ctypes.byref(in_job)
            )
            and in_job.value
        ):
            pinned.append(handle)
        else:
            unpin_process(handle)


def _windows_unpin_members(pinned: list[int]) -> None:  # pragma: no cover — Windows-only
    """Close the handles in *pinned* and empty it.

    The caller keeps a Stop from being raised in here, between two closings.
    """
    while pinned:
        unpin_process(pinned.pop())


def _windows_all_exited(pinned: list[int], deadline: float) -> bool:  # pragma: no cover — Windows
    """Wait until every process behind the handles *pinned* has exited, at most until *deadline*.

    A process that has exited has closed its files; one that is only
    terminated may not have yet.
    """
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    for handle in pinned:
        while kernel32.WaitForSingleObject(ctypes.c_void_p(handle), 0) != 0:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)
    return True


def _windows_enrol_in_job(proc: subprocess.Popen[Any]) -> None:  # pragma: no cover — Windows-only
    """Put the suspended child *proc* in a Job Object of its own, registered under its pid.

    A child whose job could not be created, or that could not be put in
    it, runs without one (a kill of its group then goes through
    ``taskkill``).  The job's handle is closed on the way out unless it
    was registered, whatever is raised once it exists.
    """
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p
    handle = getattr(proc, "_handle", None)
    if handle is None:
        return
    jobs: list[int | None] = []  # the new job's handle (None: not created), until registered
    try:
        # One C call creates and stores it, so that an exception raised as that
        # call returns finds it in the list (see :func:`_env_marked_pids`).
        jobs.extend(map(kernel32.CreateJobObjectW, (None,), (None,)))
        job = jobs[0]
        if job and kernel32.AssignProcessToJobObject(
            ctypes.c_void_p(job), ctypes.c_void_p(int(handle))
        ):
            locked_call(_WINDOWS_JOBS_LOCK, _windows_record_job, kernel32, proc.pid, job)
            jobs.clear()
    finally:
        # Still listed: not registered, unless what was raised came after
        # the registration.  A registered job is the registry's to close.
        for job in jobs:
            if job and _WINDOWS_JOBS.get(proc.pid) != job:
                kernel32.CloseHandle(ctypes.c_void_p(job))


def _windows_resume(proc: subprocess.Popen[Any]) -> None:  # pragma: no cover — Windows-only
    """Let the child that :func:`start_process_group` created suspended run.

    ``Popen`` has closed the handle of the child's one thread, so the
    process is resumed as a whole (``NtResumeProcess``).

    Raises:
        OSError: The child is alive and could not be resumed: it would never run.
    """
    import ctypes

    handle = getattr(proc, "_handle", None)
    if handle is None:
        return
    ntdll = ctypes.WinDLL("ntdll")  # type: ignore[attr-defined]
    status = ntdll.NtResumeProcess(ctypes.c_void_p(int(handle)))
    if status < 0 and proc.poll() is None:
        raise OSError(f"could not resume pid {proc.pid} (NTSTATUS {status & 0xFFFFFFFF:#010x})")


def _windows_record_job(kernel32: Any, pid: int, job: int) -> None:  # pragma: no cover — Windows
    """Register *job* for *pid*, dropping dead jobs; the caller holds ``_WINDOWS_JOBS_LOCK``."""
    import ctypes

    # A job stays reachable while ANY of its processes lives: the
    # leader may exit and leave grandchildren behind that a later
    # :func:`kill_process_group` must still be able to terminate.
    stale = [
        (p, h) for p, h in list(_WINDOWS_JOBS.items()) if _windows_job_active_processes(h) == 0
    ]
    for stale_pid, handle in stale:
        if _WINDOWS_JOBS.pop(stale_pid, None) is not None:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
    # Windows reuses the pid of an exited leader whose job still
    # holds grandchildren: that job's entry is replaced here, so its
    # handle must be closed rather than leaked (closing a job handle
    # does not terminate the job without KILL_ON_JOB_CLOSE).
    reused = _WINDOWS_JOBS.pop(pid, None)
    if reused is not None:
        kernel32.CloseHandle(ctypes.c_void_p(reused))
    _WINDOWS_JOBS[pid] = job


def popen_process_group(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
    """Start a child that :func:`kill_process_group` can stop with all its descendants.

    ``subprocess.Popen`` with the child in its own group
    (``start_new_session=True`` on POSIX, ``CREATE_NEW_PROCESS_GROUP`` on
    Windows); on Windows the child is additionally created suspended,
    placed in its own Job Object and only then resumed, so every
    descendant it starts is in the job (a child that ran before it was
    in the job could start one outside it, which no kill of the job
    reached).

    A caller whose cleanup must also cover an exception raised as this
    call itself returns to it (a Stop injected into its thread) makes
    the ``Popen`` first and has :func:`start_process_group` initialise
    it inside its own ``try``, as :func:`run_process_group` does.

    Args:
        *args: Positional arguments for :class:`subprocess.Popen`.
        **kwargs: Keyword arguments for :class:`subprocess.Popen`.

    Returns:
        The started process.
    """
    proc: subprocess.Popen[Any] = object.__new__(subprocess.Popen)
    start_process_group(proc, *args, **kwargs)
    return proc


def start_process_group(proc: subprocess.Popen[Any], *args: Any, **kwargs: Any) -> None:
    """Start *proc*, a ``Popen`` made with ``object.__new__``, as :func:`popen_process_group` would.

    The ``Popen`` exists before the spawn: a Stop injected into this
    thread is raised at the check that ends a call, before its result
    is bound to any name (or inside ``Popen.__init__`` once the child is
    forked), so a ``proc = Popen(...)`` lost the child it started.  Held
    from the start, the child this call started is killed and reaped on
    any exception raised here, with its pipes closed (a child whose exec
    failed, ``__init__`` reaped itself); and a caller holding *proc*
    across the call still has the child when the exception is raised as
    this call returns to it, so its own handler can act on it.

    ``Popen.__init__`` has the same gap inside, where no handler
    reaches: it stores the pid in the bytecode after the call that
    forks, and that call blocks until the child execs.  An exception
    set meanwhile was raised before the pid existed anywhere.  The
    spawn therefore runs through
    :func:`~kiss.core.tool_interrupt.call_without_injection`: the
    Stop's injector leaves the exception with this thread, which
    raises it once ``Popen.__init__`` has returned, here, where the
    child is killed.  On Windows the hold also covers the child's
    enrolment in its Job Object: an exception raised in there lost the
    handle of a job that no registry held yet.

    The hold keeps back the Stop alone.  The ``KeyboardInterrupt`` of a
    ``SIGINT`` is raised by the signal's handler, which Python calls on
    the main thread at its next check, in the same gap as anywhere
    else (on Windows, where the child is created suspended, the child
    it lost never ran and never ended).  On that thread the handler is
    therefore kept from running for the length of the spawn and called
    once it has ended (:func:`_spawn_holding_sigint`).

    In a guest context the command starts in the guest's sandbox
    (:func:`_in_sandbox`).

    Args:
        proc: ``object.__new__(subprocess.Popen)``, not yet initialised.
        *args: Positional arguments for :class:`subprocess.Popen`.
        **kwargs: Keyword arguments for :class:`subprocess.Popen`.

    Raises:
        OSError: When the command could not be started; in a guest
            context also when it cannot be put in the sandbox
            (:class:`kiss.core.guest.SpawnRefused`, a ``PermissionError``).
    """
    if user_context.current() is not None:
        args, kwargs = _in_sandbox(args, kwargs)
    if IS_WINDOWS:  # pragma: no cover — Windows-only branch
        # Suspended until it is in its Job Object (see :func:`popen_process_group`).
        kwargs["creationflags"] = (
            subprocess.CREATE_NEW_PROCESS_GROUP | _CREATE_SUSPENDED  # type: ignore[attr-defined]
        )
    else:
        kwargs["start_new_session"] = True
    # Python calls signal handlers on the main thread only.
    on_main = threading.get_ident() == threading.main_thread().ident
    sigint = signal.getsignal(signal.SIGINT) if on_main else None
    try:
        # A Stop held back for the spawn is raised as this call ends,
        # inside the ``try``: the child in hand.
        if callable(sigint):
            call_without_injection(_spawn_holding_sigint, proc, sigint, args, kwargs)
        else:
            call_without_injection(_spawn, proc, args, kwargs)
    except BaseException:
        if getattr(proc, "pid", None) is not None and proc.returncode is None:
            kill_process_tree(proc)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=_REAP_GRACE_SECONDS)
            # Nothing reads the pipes of a child that never reached its
            # caller; closed here, they do not live on with the error.
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    pipe.close()
        raise


def _spawn(proc: subprocess.Popen[Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    """Start the child of *proc*; on Windows, put it in its Job Object and let it run."""
    subprocess.Popen.__init__(proc, *args, **kwargs)
    if IS_WINDOWS:  # pragma: no cover — Windows-only branch
        _windows_enrol_in_job(proc)
        _windows_resume(proc)


def _spawn_holding_sigint(
    proc: subprocess.Popen[Any],
    handler: Callable[[int, FrameType | None], Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> None:
    """:func:`_spawn` on the main thread, a ``SIGINT`` that arrives meanwhile handled as it ends.

    *handler*, the signal's handler, is replaced for the length of the
    spawn by one that only notes the signal (:class:`_HeldSigint`), and
    called for a noted one once the spawn has ended: what it raises
    (``KeyboardInterrupt``, unless the program installed another
    handler) then finds the child where the caller can kill it, however
    long the spawn took.  ``SIGINT`` alone is held: it is the one signal
    whose handler Python installs by itself, and that handler raises.
    """
    held = _HeldSigint(handler)
    try:
        signal.signal(signal.SIGINT, held)
        _spawn(proc, args, kwargs)
    finally:
        # A store, first in the block: no check point precedes it, so the
        # hold never outlives the spawn, whatever keeps *handler* from being
        # put back.  (``signal.signal`` runs Python code of its own and the
        # handlers of pending signals before it installs anything: what one
        # of them raises ends it there.  Once more, then.)
        held.holding = False
        try:
            signal.signal(signal.SIGINT, handler)
        except BaseException:
            signal.signal(signal.SIGINT, handler)
            raise
        finally:
            if held.noted:  # taken out first: the frame it holds refers back to this one
                handler(*held.noted.popitem())


class _HeldSigint:
    """The ``SIGINT`` handler for the length of a spawn: it notes the signal instead of handling it.

    Once ``holding`` is cleared it hands the signal on to the handler it
    stands in for, which so loses nothing where this one is still
    installed (see :func:`_spawn_holding_sigint`).
    """

    def __init__(self, handler: Callable[[int, FrameType | None], Any]) -> None:
        self.handler = handler
        self.holding = True
        self.noted: dict[int, FrameType | None] = {}  # the signal -> the frame it interrupted

    def __call__(self, signum: int, frame: FrameType | None) -> None:
        """Note the signal while the spawn lasts; hand it on afterwards."""
        if self.holding:
            self.noted[signum] = frame
        else:
            self.handler(signum, frame)


def kill_process_group(pid: int, sig: int = signal.SIGTERM) -> None:
    """Signal the whole process group led by *pid*.

    POSIX sends *sig* with ``os.killpg``.  Windows has no signals: a
    child started by :func:`popen_process_group` is terminated with its
    whole Job Object (every descendant, even re-parented ones), any other
    pid with ``taskkill /F /T``, whatever *sig* is.

    Call this before the leader is reaped, or only while a member of its
    group is known to be alive: once the leader has been ``wait()``ed
    for and the group is empty, the kernel may hand *pid* to an
    unrelated session leader (every :func:`popen_process_group` child
    is one) and the signal would hit that stranger's group.  The
    helpers here do not check ``returncode`` themselves, because a
    reaped leader's grandchildren are exactly what a caller may still
    need to take down.

    Args:
        pid: The group leader (a child started with
            :func:`popen_process_group`).
        sig: The signal to send on POSIX; ignored on Windows.

    Raises:
        ProcessLookupError: When the group no longer exists, or *pid* is
            not a positive pid (``os.killpg(0, ...)`` would signal the
            caller's own group, i.e. the daemon and every test runner)
            or is beyond the OS's pid type (see :func:`pid_alive`).
        OSError: When Windows could not terminate the tree (``taskkill``
            missing, timed out, or refused) and *pid* is still alive, so
            callers fall back to ``proc.kill()`` exactly as after a
            failed ``os.killpg``.
    """
    if pid <= 0:
        raise ProcessLookupError(pid)
    if IS_WINDOWS:  # pragma: no cover — Windows-only branch
        # The job comes first, whatever the leader's state: a leader
        # that exited on its own (or on the first termination) may have
        # left grandchildren in the job, and those are exactly what the
        # caller's SIGKILL escalation must take down.
        # The handle is used under the lock: ``_windows_enrol_in_job``
        # closes (and may let the kernel reuse) the handle of a reused
        # pid under the same lock, so a snapshot taken here and used
        # after the release could terminate nothing, or another job.
        if locked_call(_WINDOWS_JOBS_LOCK, _windows_terminate_job, pid):
            return
        if not pid_alive(pid):
            raise ProcessLookupError(pid)
        try:
            result = _run_helper(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                check=False,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise OSError(f"taskkill failed for pid {pid}: {exc}") from exc
        if result.returncode != 0:
            if not pid_alive(pid):
                raise ProcessLookupError(pid)
            raise OSError(
                f"taskkill exited {result.returncode} for pid {pid}: "
                f"{result.stderr.decode(errors='replace').strip()}",
            )
        return
    try:
        os.killpg(pid, sig)
    except OverflowError:
        raise ProcessLookupError(pid) from None


def kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Kill *proc* and every process in its group, falling back to *proc* alone.

    ``SIGKILL`` to the group :func:`popen_process_group` gave the child
    (its Job Object on Windows), so a launcher's grandchild (the native
    binary behind an npm wrapper, the CLI behind a ``.cmd`` shim) dies
    with it instead of living on with the pipes.  When the group is
    already gone, or Windows could not end it, the child itself is
    killed.  Same precondition as :func:`kill_process_group`: call it
    before *proc* is reaped, or only while a group member is known to
    be alive.

    Args:
        proc: A child started with :func:`popen_process_group`.
    """
    try:
        kill_process_group(proc.pid, SIGKILL)
    except OSError:
        proc.kill()


def terminate_process_group(proc: subprocess.Popen[Any], grace: float = 5.0) -> None:
    """``SIGTERM`` *proc*'s group, escalate to ``SIGKILL`` after *grace* seconds, reap.

    The graceful first signal lets a child clean up (git removes its
    ``.lock`` files, Xvfb its socket); a group with any member still
    alive *grace* seconds later (the leader, or a descendant that
    ignored the signal after the leader honoured it) is killed with
    :func:`kill_process_tree` and given another *grace* seconds to be
    reaped.  The leader is reaped last, after the group's last signal:
    reaped earlier, its pid (the group id) could be a stranger's by the
    time that signal is sent (see :func:`kill_process_group`), so an
    exited leader waits as a zombie while its descendants run out their
    grace.  Windows has no ``SIGTERM``: both rounds terminate the Job
    Object, whose processes end one after another; each round's wait
    is for every process the job had when this was called, since a
    process holds its files until it has exited (a file they wrote to
    can be deleted once this returns, unless one of them outlived both
    waits).  Same precondition as :func:`kill_process_group`: a caller
    that has already ``poll()``ed *proc* as exited must skip this call
    (``if proc.poll() is None: terminate_process_group(proc)``) unless
    it knows a descendant is still running.

    Args:
        proc: A child started with :func:`popen_process_group`.
        grace: Seconds to wait after each signal.
    """
    members: list[int] = []  # Windows: handles on the other processes of the Job Object
    try:
        if IS_WINDOWS:  # pragma: no cover — Windows-only branch
            locked_call(
                _WINDOWS_JOBS_LOCK, call_without_injection,
                _windows_pin_job_members, proc.pid, members,
            )
        try:
            kill_process_group(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()
        if not _group_exited(proc, grace, members):
            kill_process_tree(proc)
        deadline = time.monotonic() + grace
        if members:  # pragma: no cover — Windows-only branch
            _windows_all_exited(members, deadline)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
    finally:
        if members:  # pragma: no cover — Windows-only branch
            # A Stop raised on the way into the first call, before that call holds
            # one off, has skipped the closing: the second call does it then.
            try:
                call_without_injection(_windows_unpin_members, members)
            finally:
                _windows_unpin_members(members)


def _group_exited(proc: subprocess.Popen[Any], grace: float, members: list[int]) -> bool:
    """Wait for *proc*'s whole group to be gone, at most *grace* seconds, without reaping *proc*.

    The leader is only watched (:func:`exited_unreaped`), never reaped
    here: a zombie leader keeps its pid, and with it the group id,
    reserved, so the ``SIGKILL`` the caller sends to the group when
    this returns False still names this group and not a stranger's (a
    later session leader's, which the kernel may hand the number to
    the moment the group's last member is gone).  The zombie is itself
    a member for ``killpg(pgid, 0)``, which could therefore never
    report the group empty: the other members are counted in the
    process table instead (:func:`_other_group_members`).  A leader
    the caller reaped already (against the precondition of
    :func:`terminate_process_group`) whose pid a stranger now holds
    has no group of ours left to wait for.  On Windows the first round
    terminated the whole Job Object, whose other processes may end
    after the leader: they are waited for through *members*, the
    handles the caller opened on them before that round
    (:func:`_windows_pin_job_members`).
    """
    deadline = time.monotonic() + grace
    if not _wait_exited(proc, deadline):
        return False
    if IS_WINDOWS:  # pragma: no cover — Windows-only branch
        return _windows_all_exited(members, deadline)
    if proc.returncode is not None and pid_alive(proc.pid):  # pragma: no cover — pid recycled
        return True
    while _other_group_members(proc.pid):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


def _other_group_members(pid: int) -> bool:
    """Whether the process table lists a member of process group *pid* other than *pid* itself.

    Read with ``ps`` (POSIX): the group's leader, kept as a zombie so
    that the group id stays reserved, is a member too, which is why
    ``killpg(pgid, 0)`` cannot answer this.  A ``ps`` that is missing
    or fails counts as members present: the caller then waits out its
    grace and kills the group it still owns, the harmless side.
    """
    try:
        result = _run_helper(
            ["ps", "-A", "-o", "pid=,pgid="], capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):  # pragma: no cover — ps missing/unresponsive
        return True
    if result.returncode != 0:  # pragma: no cover — ps failing
        return True
    group = str(pid)
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1] == group and fields[0] != group:
            return True
    return False


#: Seconds :func:`kill_env_marked` waits for the processes it signalled to leave the table.
_SWEEP_SECONDS = 5.0


def kill_env_marked(mark: str) -> None:
    """``SIGKILL`` every process started with the environment entry *mark*, or ``mark/...``.

    *mark* is ``NAME=folder``, an entry the caller put in the environment
    of every command it started (a sub-agent's private folder; a folder
    nested in it marks the commands of a daemon one of those commands
    started).  A process keeps the entry through ``fork``, ``setsid`` and
    ``nohup``, so the ones that left their process group are found too;
    one started with a scrubbed environment (``env -i``) is not.  The
    sweep is repeated until two in a row find nothing, so a process
    forked while a sweep ran does not survive, and given up after
    :data:`_SWEEP_SECONDS`.  One empty sweep is not enough: a marked
    process that forks after the sweep listed the processes and exits
    before its environment is read (a zombie's is empty) leaves a child
    that sweep never saw.  A sweep that signalled a process for the
    first time is not charged to those seconds: however long it took,
    another follows it.  On Linux a process is held by a pidfd from
    before its environment is read and signalled through it: the signal
    reaches that process or none, whatever becomes of its pid.  Where there is
    no pidfd (an older kernel, a sandbox that refuses the call, macOS,
    BSD) the pid is signalled right after its environment was read, which
    shortens the time in which the number could pass to a stranger and
    does not end it.  Windows has no such process table and is skipped.

    Args:
        mark: The environment entry, ``NAME=folder``.
    """
    if IS_WINDOWS:  # pragma: no cover — Windows-only branch
        return
    killed: set[int] = set()
    deadline = time.monotonic() + _SWEEP_SECONDS
    empty_sweeps = 0
    while True:
        began = time.monotonic()
        pids = _env_marked_pids(mark)
        if not pids:
            empty_sweeps += 1
            if empty_sweeps == 2:
                break
        else:
            empty_sweeps = 0
            if not killed.issuperset(pids):
                # The seconds are for the wait on processes that outlive their SIGKILL.
                # Charged for its own work, the first sweep of a loaded Mac (``ps`` twice
                # for each of 264 processes) used them up and was not repeated: what was
                # forked during it lived on.
                killed.update(pids)
                deadline += time.monotonic() - began
            if time.monotonic() >= deadline:  # pragma: no cover — processes outliving SIGKILL
                logger.warning("Processes carrying %s are still listed: %s", mark, pids)
                break
        time.sleep(0.05)
    if killed:
        logger.info("Killed %d processes carrying %s", len(killed), mark)


def _env_marked_pids(mark: str) -> list[int]:
    """``SIGKILL`` the processes, this one aside, whose environment holds *mark* or ``mark/...``.

    The environment is read from ``/proc/<pid>/environ``, which holds the
    one the process was started with (this user's processes only; a
    zombie's is empty), or from ``ps eww`` where there is no ``/proc``
    (macOS, BSD).  A process is signalled as soon as its environment was
    read: through a pidfd opened before the reading, or by its pid where
    none can be opened (no ``os.pidfd_open``, a kernel or seccomp profile
    without the call, no descriptor left); on the ``ps`` path by its pid,
    after its environment was read once more, alone (the listing of the
    whole table took its time).

    Returns:
        The pids found, one whose process ended before the signal included.
    """
    own = os.getpid()
    pids = []
    if os.path.exists("/proc/self/environ"):
        entry = os.fsencode(mark)
        pidfd_open = getattr(os, "pidfd_open", None)
        for name in os.listdir("/proc"):
            if not name.isdigit() or int(name) == own:
                continue
            pid = int(name)
            pidfds: list[int] = []  # the pidfd of *pid* once it is open, closed below
            try:
                if pidfd_open is not None:
                    try:
                        # Opened and stored by one C call (``extend`` runs the ``map``): no
                        # bytecode runs while the descriptor is in no list.  A Stop injected
                        # into this thread is raised between two bytecodes; raised as
                        # ``pidfd = pidfd_open(pid)`` returned, it found the descriptor
                        # bound to no name, and it stayed open for the life of the daemon.
                        pidfds.extend(map(pidfd_open, (pid,)))
                    except ProcessLookupError:  # it ended meanwhile
                        continue
                    except OSError:  # no pidfd: the pid is signalled below
                        pass
                with open(f"/proc/{name}/environ", "rb") as environ:
                    entries = environ.read().split(b"\0")
                if any(e == entry or e.startswith(entry + b"/") for e in entries):
                    pids.append(pid)
                    if pidfds and sys.platform == "linux":
                        signal.pidfd_send_signal(pidfds[0], SIGKILL)
                    else:
                        os.kill(pid, SIGKILL)
            except OSError:  # another user's process, or one that ended meanwhile
                continue
            finally:
                for pidfd in pidfds:
                    os.close(pidfd)
        return pids
    for pid in _env_marked_pids_ps(mark, own):  # pragma: no cover — no /proc: macOS, BSD
        # Read once more, alone: the listing of the whole table took its time.
        if _env_marked_pids_ps(mark, own, pid):
            pids.append(pid)
            with contextlib.suppress(OSError):  # it ended meanwhile
                os.kill(pid, SIGKILL)
    return pids


#: Times :func:`_env_marked_pids_ps` reads the processes while one replaces its command.
_PS_READINGS = 3


def _env_marked_pids_ps(mark: str, own: int, only: int | None = None) -> list[int]:
    """The pids, *own* aside, whose environment holds *mark* or ``mark/...``, from ``ps``.

    ``ps eww`` prints the environment on the line of the command, after
    it (FreeBSD's ``ps``: before it): of every process, or of the process
    with the pid *only* alone.  The command as ``ps ww`` prints it is
    taken off that line: a mark among the arguments of a command (``grep
    NAME=folder``) is no entry of its environment.  The two listings are
    not one instant.  A line its command cannot be taken off, of a
    process that replaced the command between them, names no process:
    the listings are read again, :data:`_PS_READINGS` times at most.
    """
    which = ["-A"] if only is None else ["-p", str(only)]
    marked = re.compile(rf"(?:^|\s){re.escape(mark)}(?:[/\s]|$)")
    environs: dict[int, str | None] = {}
    for _ in range(_PS_READINGS):
        lines = {
            pid: line
            for pid, line in _ps_commands(["eww", *which]).items()
            if pid != own and marked.search(line)
        }
        commands = _ps_commands(["ww", *which]) if lines else {}
        environs = {pid: _without_command(line, commands.get(pid)) for pid, line in lines.items()}
        if None not in environs.values():
            break
    return [pid for pid, environ in environs.items() if environ and marked.search(environ)]


def _without_command(line: str, command: str | None) -> str | None:
    """The environment on a process's ``ps eww`` *line*: the line without its ``ps ww`` *command*.

    Returns:
        ``""`` for a process that ended between the two listings (no
        *command*); ``None`` for one that replaced its command between them.
    """
    if not command:
        return ""
    if line.startswith(command):
        return line[len(command):]
    if line.endswith(command):
        return line[: len(line) - len(command)]
    return None


def _ps_commands(options: list[str]) -> dict[int, str]:
    """The command column of ``ps`` run with *options*, by pid."""
    try:
        listing = _run_helper(
            ["ps", *options, "-o", "pid=,command="], capture_output=True, timeout=15,
        ).stdout.decode(errors="replace")
    except (OSError, subprocess.TimeoutExpired):  # pragma: no cover — ps missing/unresponsive
        return {}
    commands = {}
    for line in listing.splitlines():
        pid, _, command = line.strip().partition(" ")
        if pid.isdigit():
            commands[int(pid)] = command
    return commands


# Seconds a killed child is given to exit before the caller stops waiting
# for it.
_REAP_GRACE_SECONDS = 2.0


@overload
def run_process_group(
    args: list[str],
    timeout: float,
    env: dict[str, str] | None = None,
    between_slices: Callable[[], None] | None = None,
    cwd: str | None = None,
    graceful: bool = False,
    text: Literal[True] = True,
    *,
    stdin: int | None = subprocess.DEVNULL,
) -> subprocess.CompletedProcess[str]: ...


@overload
def run_process_group(
    args: list[str],
    timeout: float,
    env: dict[str, str] | None = None,
    between_slices: Callable[[], None] | None = None,
    cwd: str | None = None,
    graceful: bool = False,
    *,
    text: Literal[False],
    stdin: int | None = subprocess.DEVNULL,
) -> subprocess.CompletedProcess[bytes]: ...


def run_process_group(
    args: list[str],
    timeout: float,
    env: dict[str, str] | None = None,
    between_slices: Callable[[], None] | None = None,
    cwd: str | None = None,
    graceful: bool = False,
    text: bool = True,
    *,
    stdin: int | None = subprocess.DEVNULL,
) -> subprocess.CompletedProcess[Any]:
    """Run *args* to completion in its own process group, bounded by *timeout*.

    Like ``subprocess.run(args, capture_output=True, text=True,
    timeout=timeout)`` with stdin closed (unless *stdin* says
    otherwise), but a child that outlives *timeout* is killed with its
    whole group (:func:`kill_process_tree`) rather than alone, and so is
    a child whose wait any other exception cuts short (a Stop landing as
    ``KeyboardInterrupt`` or an injected exception), which
    ``subprocess.run`` would leave running.  The wait is taken in slices
    of :data:`_STOP_POLL_SECONDS`, between which an injected Stop is
    raised (never inside a blocking wait) and *between_slices* is
    called: what it raises ends the run the same way, for a caller whose
    Stop is an event it has to look at.  The pipes are read and the exit
    watched without reaping the child (:func:`_read_until_exit`), so its
    group id stays its own for the handler's kill: ``Popen.communicate``
    reaped an exited leader as a ``KeyboardInterrupt`` passed through
    it, and a Stop raised as its ``waitpid`` returned left
    ``returncode`` unset on a pid the kernel was free to hand on.  The
    child is reaped once no group signal can follow.  The reap after the
    kill waits for the child itself, at most :data:`_REAP_GRACE_SECONDS`,
    never for its pipes: a grandchild that outlived the kill in its own
    session (or on Windows without ``taskkill``) is left behind instead
    of parking the caller until it exits.

    Args:
        args: The command line.
        timeout: Seconds the child may run.
        env: The child environment, or ``None`` to inherit.
        between_slices: Called after each slice the child is still
            running at, or ``None``; it raises to end the run.
        cwd: The child's working directory, or ``None`` to inherit.
        graceful: End a child that is cut short with ``SIGTERM`` first
            (:func:`terminate_process_group`, each of its two waits
            :data:`_REAP_GRACE_SECONDS`), not with ``SIGKILL`` at once:
            for a child that cleans up after itself, as git removes the
            ``.lock`` files it holds.
        text: Decode the output as UTF-8 text, a byte that is not UTF-8
            replaced and line ends translated (the default); ``False``
            returns the bytes the child wrote, for output that must be
            read exactly (the file names ``git -z`` prints).
        stdin: The child's stdin: closed (the default), or ``None`` to
            inherit the caller's, for a command that may ask there.

    Returns:
        The completed process with its output, decoded unless *text* is false.

    Raises:
        OSError: When the command could not be started.
        subprocess.TimeoutExpired: When the child did not exit within
            *timeout*; it and its group have been killed and reaped.
        BaseException: What *between_slices* raised; the child and its
            group have been killed and reaped.
    """
    # The Popen is held from before the spawn, which runs inside the
    # ``try``: a Stop raised as the spawning call returns reaches the
    # handler with the child in hand (see :func:`start_process_group`).
    proc: subprocess.Popen[bytes] = object.__new__(subprocess.Popen)
    try:
        start_process_group(
            proc,
            args,
            stdin=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=cwd,
        )
        stdout, stderr = _read_until_exit(proc, timeout, between_slices)
    except BaseException:
        if getattr(proc, "pid", None) is None:
            raise  # never spawned; ``Popen.__init__`` closed what it had opened
        # The leader is unreaped here unless :func:`start_process_group`
        # killed and reaped it (a Stop raised as the spawn returned): only
        # a group whose id is still the child's is signalled (see
        # :func:`pid_handed_on`).
        if not pid_handed_on(proc) and graceful:
            terminate_process_group(proc, _REAP_GRACE_SECONDS)
        elif not pid_handed_on(proc):
            kill_process_tree(proc)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=_REAP_GRACE_SECONDS)
        # The pipes go with the child: left open, they lived as long as
        # the Popen, which the raised error's traceback keeps alive for
        # as long as the caller keeps the error.
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                pipe.close()
        raise
    try:
        returncode = proc.wait()
    except BaseException:
        proc.poll()  # it has exited: a Stop landing in the wait must not leave a zombie
        raise
    if text:
        return subprocess.CompletedProcess(
            args, returncode, _decoded_text(stdout), _decoded_text(stderr)
        )
    return subprocess.CompletedProcess(args, returncode, stdout, stderr)


def _decoded_text(data: bytes) -> str:
    """*data* as ``Popen`` text mode reads it: UTF-8, bad bytes replaced, line ends ``\\n``."""
    return data.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")


def _read_until_exit(
    proc: subprocess.Popen[bytes], timeout: float, between_slices: Callable[[], None] | None,
) -> tuple[bytes, bytes]:
    """Read *proc*'s stdout and stderr to EOF and wait for its exit, never reaping it.

    Each wait is at most :data:`_STOP_POLL_SECONDS`, so an injected Stop
    is raised within that long; *between_slices* is called once per
    :data:`_STOP_POLL_SECONDS` while the child runs or a pipe is open,
    never once it is done or past the timeout.  A pipe is closed at its
    EOF.  The exit is watched with :func:`exited_unreaped`: the leader
    stays a zombie, so its group id cannot pass to a stranger before the
    caller's last group signal.

    Args:
        proc: A child started with :func:`start_process_group`, both
            pipes binary.
        timeout: Seconds from now the child may run.
        between_slices: Called once per slice while the child is pending,
            or ``None``.

    Returns:
        Everything the child wrote to stdout and to stderr.

    Raises:
        subprocess.TimeoutExpired: When the child had not exited within
            *timeout*; it is left to the caller to kill.
    """
    assert proc.stdout is not None and proc.stderr is not None
    chunks: dict[IO[bytes], list[bytes]] = {proc.stdout: [], proc.stderr: []}
    pipes = list(chunks)
    deadline = time.monotonic() + timeout
    slice_end = time.monotonic() + _STOP_POLL_SECONDS
    while True:
        now = time.monotonic()
        if now >= deadline:  # before the exit check: an exit seen late is not in time
            raise subprocess.TimeoutExpired(
                proc.args, timeout, b"".join(chunks[proc.stdout]), b"".join(chunks[proc.stderr])
            )
        if not pipes and exited_unreaped(proc):
            break
        if now >= slice_end:
            if between_slices is not None:
                between_slices()
            slice_end = time.monotonic() + _STOP_POLL_SECONDS
            continue  # the callback may have used up the time: check it again
        wait = min(deadline, slice_end) - now
        if not pipes:
            # Halving near the deadline keeps the last exit check just before it.
            time.sleep(min((deadline - now) / 2, slice_end - now, 0.01))
            continue
        for pipe in _readable_pipes(pipes, wait):
            chunk = os.read(pipe.fileno(), 65536)
            if chunk:
                chunks[pipe].append(chunk)
            else:
                pipes.remove(pipe)
                pipe.close()
    return b"".join(chunks[proc.stdout]), b"".join(chunks[proc.stderr])


#: How long :func:`run_capped` keeps reading a command's pipes after the
#: timeout watchdog killed its process group.
PIPE_GIVE_UP_SECONDS = 5.0

# Longest single wait on a child's pipe, so that a Stop injected into
# the waiting thread is raised within this long (see _read_some).
_STOP_POLL_SECONDS = 0.1


class CappedOutput:
    """Result of :func:`run_capped`.

    Attributes:
        returncode: The exit status, ``-1`` when the command never exited.
        stdout: At most ``limit`` bytes of stdout (cut back to the last
            complete line when ``last_full_line`` was asked and the
            output is incomplete).
        stderr: The first ``keep_stderr`` bytes of stderr, decoded.
        truncated: More stdout existed than was kept.
        timed_out: The command outlived ``timeout`` and was killed.
            Never set together with *truncated*.
    """

    def __init__(self) -> None:
        self.returncode = -1
        self.stdout = b""
        self.stderr = ""
        self.truncated = False
        self.timed_out = False
        # Set (under ``_guard``) once the result is decided: the cap was
        # hit or the process exited.  Stdout EOF alone does not decide
        # it (a process may close stdout and run on), so the timer can
        # tell a slow command from a finished one.  No kill of the
        # process group happens after it is set, and the leader is
        # reaped only after it (see :func:`run_capped`).
        self._finished = False
        # Reentrant and taken only through ``locked_call``: the reader
        # takes it on a task thread, where a Stop injected right after a
        # plain ``with``'s ``__enter__`` would leave it held and the
        # ``except`` handler of :func:`run_capped` would wait on it forever.
        self._guard = threading.RLock()


def _mark_capped(out: CappedOutput) -> None:
    """Label *out* capped and final unless the timer labelled it timed out; guard held."""
    if not out.timed_out:
        out.truncated = out._finished = True


def _mark_finished(out: CappedOutput) -> None:
    """Mark *out*'s result final, so the timer kills nothing more; guard held."""
    out._finished = True


def _capped_timeout(proc: subprocess.Popen[bytes], out: CappedOutput) -> None:
    """Flag the timeout and kill the tree unless the result is already decided.

    Decided on ``out._finished`` rather than ``proc.poll()``: the leader
    may have exited while a descendant still holds the stdout pipe, and
    that read would otherwise block for as long as the descendant lives.
    Runs from the timer (the reader is blocked on the pipe) and from
    the reader itself when the process outlives stdout EOF.  The kill
    happens under the guard, and the reader sets ``_finished`` under it
    before reaping the leader, so the kill can never hit a reaped pid
    (see :func:`kill_process_group`); a leader found reaped anyway
    (``returncode`` set) is left alone for the same reason.
    """
    locked_call(out._guard, _time_out_unless_finished, proc, out)


def _time_out_unless_finished(proc: subprocess.Popen[bytes], out: CappedOutput) -> None:
    """Body of :func:`_capped_timeout`; the caller holds ``out._guard``."""
    if out._finished or proc.returncode is not None:
        return
    out.timed_out = True
    kill_process_tree(proc)


def waitid_exited(pid: int) -> os.waitid_result | None:
    """Return the exit of this process's child *pid* without reaping it, or None.

    ``waitid(WEXITED | WNOHANG | WNOWAIT)``, except that a report of a
    child that has not exited is None too: macOS answers that call for a
    STOPPED child as well (``si_code`` ``CLD_STOPPED``), as if it had
    exited.  POSIX only.

    Args:
        pid: A child of this process.

    Returns:
        The ``waitid`` result once *pid* has exited (``si_code``
        ``CLD_EXITED``, ``CLD_KILLED`` or ``CLD_DUMPED``), else None.

    Raises:
        ChildProcessError: *pid* is no unreaped child of this process.
    """
    info = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    if info is None or info.si_code not in (os.CLD_EXITED, os.CLD_KILLED, os.CLD_DUMPED):
        return None
    return info


def exited_unreaped(proc: subprocess.Popen[Any]) -> bool:
    """Whether *proc* has exited, without reaping it.

    The leader stays a zombie, so its pid (and process group) cannot be
    handed to a stranger before the caller's last group kill (that of
    :func:`run_capped`, or :func:`terminate_process_group` after a
    service exited); POSIX asks with ``waitid(WNOWAIT)``.  On Windows
    the ``Popen`` handle keeps the pid reserved, so ``poll`` is as good.

    Args:
        proc: A child started with :func:`popen_process_group`.

    Returns:
        True once *proc* has exited, reaped or not.
    """
    return exit_status_unreaped(proc) is not None


def exit_status_unreaped(proc: subprocess.Popen[Any]) -> int | None:
    """Return *proc*'s exit status without reaping it, or ``None`` while it runs.

    :func:`exited_unreaped` with the status: what ``Popen.poll`` would
    report (negative for a death by signal), for a caller that must act
    on the exit but keep the leader a zombie through its last group
    signal (the CLI supervisor of :mod:`kiss.core.models.model`).  A
    child already reaped reports its ``returncode``.

    Args:
        proc: A child started with :func:`popen_process_group`.

    Returns:
        The exit status, or ``None`` while *proc* is running.
    """
    if proc.returncode is not None:
        return proc.returncode
    if IS_WINDOWS:  # pragma: no cover — Windows-only branch
        return proc.poll()
    try:
        info = waitid_exited(proc.pid)
    except ChildProcessError:  # reaped by another thread, or by the kernel (SIGCHLD ignored)
        return proc.poll()
    if info is None:
        return None
    return info.si_status if info.si_code == os.CLD_EXITED else -info.si_status


def pid_handed_on(proc: subprocess.Popen[Any]) -> bool:
    """Whether *proc*'s pid, and so its group's id, may already belong to a stranger.

    A POSIX child's pid is free once it is reaped (``returncode`` set by
    a ``wait``): every :func:`popen_process_group` child is a session
    leader, so the kernel may hand the id to another one, whose group a
    signal would then hit (see :func:`kill_process_group`).  Windows
    never reaps: the ``Popen`` handle keeps the pid reserved, and the
    status :func:`exit_status_unreaped` reads there with ``poll`` says
    nothing about the descendants a leader left in its Job Object,
    which the group kill must still end.  A handler deciding whether to
    kill the group of a child it may no longer own asks this rather
    than ``returncode``.

    Args:
        proc: A child started with :func:`popen_process_group`.

    Returns:
        True when a group signal to *proc*'s pid could hit a stranger.
    """
    return proc.returncode is not None and not IS_WINDOWS


def signal_unreaped_child(pid: int, sig: int) -> bool:
    """Send *sig* to this process's child *pid* unless it has exited or been reaped.

    A pid is signalled only while it is this process's unreaped child
    (``waitid`` without reaping, as :func:`exit_status_unreaped` asks),
    so a pid that another thread's wait has reaped and the kernel has
    handed to a stranger is left alone.  Where the kernel has pidfds
    (Linux) the signal goes through one opened before the check: it
    names that process and no later holder of the pid, which closes the
    window between the check and the signal that ``os.kill`` leaves
    open (and ``Popen.send_signal`` accepts).  The bare pid is signalled
    only where pidfds do not exist (no ``os.pidfd_open``, a kernel or
    seccomp profile without the call); a pidfd that cannot be opened
    for another reason (no descriptor left) raises instead.  POSIX only.

    Args:
        pid: A child of this process.
        sig: The signal to send.

    Returns:
        True while *pid* is this process's unreaped child (signalled
        now, or exited and waiting to be reaped), False once reaped.

    Raises:
        OSError: The pidfd could not be opened although the kernel has
            pidfds (``EMFILE`` and the like); nothing was signalled.
    """
    pidfd_open = getattr(os, "pidfd_open", None)
    pidfds: list[int] = []  # the pidfd once it is open, closed below
    try:
        if pidfd_open is not None:
            try:
                # One C call opens and stores it, so that a Stop raised as that call
                # returns finds it in the list (see :func:`_env_marked_pids`).
                pidfds.extend(map(pidfd_open, (pid,)))
            except ProcessLookupError:
                return False
            except OSError as exc:
                # Without pidfds the pid is signalled below.  Not logged: callers signal under a
                # lock of their own (the browser watchdog's), which a blocked log sink would hold.
                if exc.errno not in (errno.ENOSYS, errno.EPERM):
                    raise
        try:
            exited = waitid_exited(pid)
        except ChildProcessError:
            return False
        if exited is not None:
            return True
        try:
            if pidfds and sys.platform == "linux":
                signal.pidfd_send_signal(pidfds[0], sig)
            else:
                os.kill(pid, sig)
        except ProcessLookupError:  # pragma: no cover — reaped between the check and the signal
            return False
        return True
    finally:
        for pidfd in pidfds:
            os.close(pidfd)


def _wait_exited(proc: subprocess.Popen[bytes], deadline: float) -> bool:
    """Poll :func:`exited_unreaped` until it holds or ``time.monotonic()`` passes *deadline*."""
    while not exited_unreaped(proc):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    return True


def _drain_stderr(
    stream: IO[bytes], out: CappedOutput, keep: int, give_up: float, stop: threading.Event,
) -> None:
    """Read *stream* (stderr) to the end, *give_up* or *stop*, publishing its first *keep* bytes.

    ``out.stderr`` is updated after every chunk (an atomic reference
    store), so a caller that stops waiting for this thread while a
    stray group member still holds the pipe gets the stderr read so far.
    *stop* is that caller giving the pipe up: the read ends within a
    poll slice, so the thread neither keeps the pipe open nor rewrites
    ``out.stderr`` after the result was returned.  The pipe is closed
    here, by its only reader; found set before the first read, *stop*
    says the caller closed the pipe itself, so it is not read (see
    :func:`run_capped`; closing it once more does nothing).
    """
    kept = b""
    try:
        while not stop.is_set():
            chunk = _read_some(stream, 65536, give_up, stop)
            if not chunk:
                break
            if len(kept) < keep:
                kept = (kept + chunk)[:keep]
                out.stderr = kept.decode("utf-8", "replace")
    finally:
        stream.close()


def _windows_pipe_ready(handle: int) -> bool:  # pragma: no cover — Windows
    """Whether the pipe behind *handle* has bytes waiting, or is at EOF or dead."""
    import _winapi

    try:
        return bool(_winapi.PeekNamedPipe(handle)[0])  # type: ignore[attr-defined]
    except OSError:
        return True  # EOF or a dead handle: the read reports which (b"" or the error)


def _windows_readable_pipes(  # pragma: no cover — Windows
    streams: list[IO[bytes]], seconds: float,
) -> list[IO[bytes]]:
    """:func:`_readable_pipes` for Windows, where no readiness API works on a pipe.

    ``PeekNamedPipe`` is polled instead, 1 ms apart at first and twice
    as long after every miss: it reports the bytes waiting, and fails
    (a broken pipe) once the pipe is empty and every writer is gone.
    """
    import msvcrt

    handles = [msvcrt.get_osfhandle(s.fileno()) for s in streams]  # type: ignore[attr-defined]
    deadline = time.monotonic() + seconds
    pause = 0.001
    while True:
        pairs = zip(streams, handles, strict=True)
        ready = [s for s, handle in pairs if _windows_pipe_ready(handle)]
        left = deadline - time.monotonic()
        if ready or left <= 0:
            return ready
        time.sleep(min(pause, left))
        pause *= 2


def _readable_pipes(streams: list[IO[bytes]], seconds: float) -> list[IO[bytes]]:
    """Those of *streams* (at least one) with bytes to read or at EOF, waiting at most *seconds*."""
    if IS_WINDOWS:  # pragma: no cover — Windows-only branch
        return _windows_readable_pipes(streams, seconds)
    with selectors.DefaultSelector() as ready:
        for stream in streams:
            ready.register(stream, selectors.EVENT_READ)
        return [key.fileobj for key, _ in ready.select(seconds)]  # type: ignore[misc]


def _pipe_readable(stream: IO[bytes], seconds: float) -> bool:
    """Whether *stream* has bytes to read or is at EOF, waiting at most *seconds* for either."""
    return bool(_readable_pipes([stream], seconds))


def _read_some(
    stream: IO[bytes], limit: int, give_up: float, stop: threading.Event | None = None,
) -> bytes:
    """Read up to *limit* bytes of a child's pipe; ``b""`` at EOF, past *give_up* or on *stop*.

    A plain ``read`` would stay blocked for as long as ANY process
    holds the pipe's write end: a hook git ran that started a daemon
    in its own session (``setsid``) survives the watchdog's
    process-group kill with the pipe inherited, and the caller (the
    merge thread, which holds the tab's ``is_merging`` claim) would
    sit in ``read`` until that daemon exits — or, if that daemon keeps
    writing, keep reading its output for as long as it runs.  The read
    therefore waits for the pipe only until *give_up*, one deadline
    shared by every read of the command, and returns nothing once it
    has passed even when output is ready.  The wait uses the
    platform's readiness API (``epoll``/``kqueue``), not ``select``,
    whose ``FD_SETSIZE`` limit rejects a pipe numbered 1024 or higher
    in a daemon with that many sockets and files open.  It is taken in
    slices of :data:`_STOP_POLL_SECONDS`: a Stop is an exception
    injected into the task thread (see :func:`run_capped`), raised
    between bytecodes and never inside the blocking wait, so one wait
    for the whole remaining time would hold it, and the child, back
    that long.  Windows polls the pipe for the same slices
    (:func:`_windows_readable_pipes`): a plain read there was deaf to
    the Stop, and held open by a descendant outside the Job Object.

    Args:
        stream: The child's stdout or stderr pipe.
        limit: The most bytes to return.
        give_up: ``time.monotonic()`` deadline, :data:`PIPE_GIVE_UP_SECONDS`
            past the watchdog's timeout.
        stop: Set by the caller that no longer wants the pipe read (the
            stderr drain, once the command's result was returned);
            checked once per slice.

    Returns:
        The bytes read, possibly fewer than *limit*; ``b""`` at EOF,
        once *give_up* has passed, or once *stop* is set.
    """
    remaining = give_up - time.monotonic()
    while remaining > 0:
        if stop is not None and stop.is_set():
            return b""
        if _pipe_readable(stream, min(remaining, _STOP_POLL_SECONDS)):
            return os.read(stream.fileno(), limit)
        remaining = give_up - time.monotonic()
    logger.warning(
        "child pipe still open %ss after the kill; giving up", PIPE_GIVE_UP_SECONDS,
    )
    return b""


def run_capped(
    cmd: list[str],
    *,
    limit: int,
    timeout: float,
    cwd: str | os.PathLike[str] | None = None,
    env: dict[str, str] | None = None,
    keep_stderr: int = 0,
    merge_stderr: bool = False,
    last_full_line: bool = False,
) -> CappedOutput:
    """Run *cmd*, keeping at most *limit* bytes of its stdout.

    Unlike ``subprocess.run(capture_output=True)`` the whole output is
    never held in memory: stdout is read in chunks and the process
    group is killed as soon as the cap is exceeded (``truncated``) or
    *timeout* seconds pass (``timed_out``), so a search over a huge
    tree or a diff of a huge worktree costs the daemon at most *limit*
    bytes; an exception that cuts the wait short (``KeyboardInterrupt``)
    kills the group and reaps the child before propagating.  The
    command runs in its own process group with stdin
    closed: ``read`` returns EOF only once every writer of the pipe is
    gone, so a grandchild that inherited stdout (an external diff
    tool, a pager) must die with the command or the timeout could
    never be enforced; one that escaped into its own session is given
    up on :data:`PIPE_GIVE_UP_SECONDS` after the kill.

    Args:
        cmd: The command line.
        limit: Most stdout bytes to keep.
        timeout: Seconds the command may run before it is killed.
        cwd: Working directory, or ``None`` for the caller's.
        env: The child environment, or ``None`` to inherit.
        keep_stderr: Stderr bytes to keep in ``stderr``; ``0`` discards
            stderr without reading it.
        merge_stderr: Send stderr down the stdout pipe instead: the two
            are one stream in ``stdout``, in the order written and under
            the one *limit* (a build log whose errors are on stderr).
        last_full_line: Cut an incomplete ``stdout`` (capped or timed
            out) back to its last complete line, dropping that newline;
            a head without any newline is kept as is.

    Returns:
        The :class:`CappedOutput`.

    Raises:
        OSError: When the command could not be started.
    """
    out = CappedOutput()
    drain_stop = threading.Event()
    proc: subprocess.Popen[Any] = object.__new__(subprocess.Popen)
    err_thread = None
    timer = None
    chunks: list[bytes] = []
    size = 0
    try:
        # Every call from the spawn on is inside the ``try``, the spawn
        # included (the Popen is held from before it, see
        # :func:`start_process_group`): an injected Stop is raised at the
        # check point that ends a call (and the thread starts block on
        # the new thread's bootstrap, so one is likely delivered right
        # there), and the handler kills and reaps the child, which
        # nothing else would once the timer is dead.
        if merge_stderr:
            stderr = subprocess.STDOUT
        else:
            stderr = subprocess.PIPE if keep_stderr else subprocess.DEVNULL
        start_process_group(
            proc, cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=stderr,
        )
        stdout = proc.stdout
        assert stdout is not None
        deadline = time.monotonic() + timeout
        give_up = deadline + PIPE_GIVE_UP_SECONDS
        timer = threading.Timer(timeout, _capped_timeout, args=(proc, out))
        timer.daemon = True
        if proc.stderr is not None:
            err_thread = threading.Thread(
                target=_drain_stderr,
                args=(proc.stderr, out, keep_stderr, give_up, drain_stop),
                daemon=True,
            )
            call_without_injection(err_thread.start)
        call_without_injection(timer.start)
        while size < limit:
            chunk = _read_some(stdout, min(65536, limit - size), give_up)
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
        else:
            # Exactly *limit* bytes read: one more byte tells a longer
            # output from one that ends here.  Decided under the guard,
            # before the kill: a timer firing meanwhile must not relabel
            # the capped result as timed out, and a timer that already
            # did wins.
            if _read_some(stdout, 1, give_up):
                locked_call(out._guard, _mark_capped, out)
        if out.truncated:
            kill_process_tree(proc)
        stdout.close()
        # Stdout EOF is not exit: the deadline stays armed until the
        # process is gone (the timer may fire meanwhile and kill it).
        # The leader is only watched, not reaped, until every group
        # kill is behind us: a reaped leader's pid may already be a
        # stranger's (see :func:`kill_process_group`).
        if not _wait_exited(proc, deadline):
            _capped_timeout(proc, out)
            # A SIGKILLed process that still does not exit is stuck in
            # the kernel; report it (returncode -1) rather than wait.
            _wait_exited(proc, time.monotonic() + 5)
        locked_call(out._guard, _mark_finished, out)
        if err_thread is not None:
            err_thread.join(timeout=1)
            if err_thread.is_alive():
                # The command is done but a stray group member still
                # holds the stderr pipe: it has nothing left to say.
                kill_process_tree(proc)
                err_thread.join(timeout=PIPE_GIVE_UP_SECONDS)
                # A holder outside the group (its own session) survived
                # the kill: stop reading rather than leave the thread,
                # the pipe and ``out.stderr`` to it until ``give_up``.
                drain_stop.set()
                err_thread.join(timeout=1)
    except BaseException:
        if getattr(proc, "pid", None) is None:
            raise  # never spawned; ``Popen.__init__`` closed what it had opened
        # A wait cut short (a Stop landing as ``KeyboardInterrupt``, an
        # injected exception) must not leave the child running with
        # its stdout open; the reap is bounded as in
        # :func:`run_process_group`.  Stderr is its drain thread's once
        # that runs: told to stop, it closes the pipe within a poll
        # slice (closing it under its read would only turn that into an
        # error).  Until the drain runs (the exception landed in the
        # setup, or the thread could not start) the pipe is still this
        # thread's to close; a drain that starts after the check below
        # finds ``drain_stop`` set and leaves the pipe alone.  The
        # leader is unreaped here unless :func:`start_process_group`
        # already killed and reaped it (a Stop raised as the spawn
        # returned) or the exec failed (``Popen.__init__`` reaped it):
        # a reaped one's group id could be a stranger's, so the group is
        # signalled only while the pid is still ours (:func:`pid_handed_on`:
        # on Windows the ``poll`` behind :func:`_wait_exited` set
        # ``returncode`` while the Job Object, descendants included, is
        # still ours to end) and only a live child is waited for; the
        # timer must not kill again after the reap below either.
        locked_call(out._guard, _mark_finished, out)
        if not pid_handed_on(proc):
            kill_process_tree(proc)
        drain_stop.set()
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None and (err_thread is None or not err_thread.is_alive()):
            proc.stderr.close()
        if proc.returncode is None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=_REAP_GRACE_SECONDS)
        raise
    finally:
        if timer is not None:
            timer.cancel()
    if exited_unreaped(proc):
        out.returncode = proc.wait()
    data = b"".join(chunks)
    if last_full_line and (out.truncated or out.timed_out) and b"\n" in data:
        data = data[: data.rfind(b"\n")]
    out.stdout = data
    return out


def _windows_terminate_job(pid: int) -> bool:  # pragma: no cover — Windows-only branch
    """Terminate the Job Object of *pid*, if any; the caller holds ``_WINDOWS_JOBS_LOCK``."""
    job = _WINDOWS_JOBS.get(pid)
    if job is None:
        return False
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    return bool(kernel32.TerminateJobObject(ctypes.c_void_p(job), 1))


def _windows_process_identity(pid: int) -> str | None:  # pragma: no cover — Windows-only branch
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            return None
        created = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        size = wintypes.DWORD(32768)
        image = ctypes.create_unicode_buffer(size.value)
        if not kernel32.QueryFullProcessImageNameW(handle, 0, image, ctypes.byref(size)):
            return None
        return f"{created} {image.value}"
    finally:
        kernel32.CloseHandle(handle)


def process_identity(pid: int, *, utc: bool = False) -> str | None:
    """Return a fingerprint of *pid* (start time + executable) that a recycled pid cannot share.

    Callers record it when they capture a pid and compare before every
    signal, so a process that exited and had its pid reassigned to a
    stranger is never killed.  POSIX reads ``ps -o lstart= -o command=``;
    Windows reads the process creation time and full image path through
    ``kernel32`` (there is no ``ps``).

    Args:
        pid: Process id to fingerprint.
        utc: Have ``ps`` print the start time in UTC and the C locale.
            It prints the time zone and locale of whoever asks
            otherwise, so an identity that another process compares
            with its own reading (a stamp stored on disk) needs this
            on both sides.  The Windows reading depends on neither.

    Returns:
        The identity string, or ``None`` when the process is gone or
        could not be inspected.
    """
    if IS_WINDOWS:  # pragma: no cover — Windows-only branch
        return _windows_process_identity(pid) if pid <= _MAX_WINDOWS_PID else None
    ps = ["ps", "-ww", "-p", str(pid), "-o", "lstart=", "-o", "command="]
    try:
        result = _run_helper(
            ["env", "TZ=UTC0", "LC_ALL=C", *ps] if utc else ps,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):  # pragma: no cover — ps missing/unresponsive
        return None
    return result.stdout.strip() or None


_PROCESS_TERMINATE = 0x0001
_SYNCHRONIZE = 0x00100000
_TH32CS_SNAPPROCESS = 0x00000002


def pin_process(pid: int) -> int | None:
    """Open a handle on *pid* that keeps its number from being reused (Windows only).

    Windows hands a process number to a new process only once every
    handle on the old one is closed, so while the handle is open the
    number keeps naming the same process, alive or exited: a check of
    *pid* and a signal sent after it reach the same process, and a
    process whose parent number is *pid* and that started after it is
    its child (see :func:`end_pinned_descendants`).  Close it with
    :func:`unpin_process`.

    Args:
        pid: Process id to pin.

    Returns:
        The handle, or ``None`` off Windows or when the process is gone
        or cannot be opened.
    """
    if IS_WINDOWS:  # pragma: no cover — Windows-only branch
        return _windows_pin_process(pid) if pid <= _MAX_WINDOWS_PID else None
    return None


def _windows_pin_process(pid: int) -> int | None:  # pragma: no cover — Windows-only
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    handle: int | None = kernel32.OpenProcess(
        _SYNCHRONIZE | _PROCESS_QUERY_LIMITED_INFORMATION, False, pid
    )
    return handle or None


def unpin_process(handle: int) -> None:  # pragma: no cover — Windows-only
    """Close a handle :func:`pin_process` returned.

    Args:
        handle: The handle to close.
    """
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.CloseHandle(ctypes.c_void_p(handle))


def _windows_created(kernel32: Any, handle: int) -> int:  # pragma: no cover — Windows-only
    """Return the creation time of the process behind *handle* (FILETIME ticks; 0 if unknown)."""
    import ctypes

    times = [ctypes.c_uint64() for _ in range(4)]
    if not kernel32.GetProcessTimes(ctypes.c_void_p(handle), *(ctypes.byref(t) for t in times)):
        return 0
    return times[0].value


def _windows_parent_pid(ntdll: Any, handle: int) -> int | None:  # pragma: no cover — Windows-only
    """Return the parent process number recorded in the process behind *handle*."""
    import ctypes

    class _BasicInformation(ctypes.Structure):
        _fields_ = [
            ("ExitStatus", ctypes.c_int32),
            ("PebBaseAddress", ctypes.c_void_p),
            ("AffinityMask", ctypes.c_size_t),
            ("BasePriority", ctypes.c_int32),
            ("UniqueProcessId", ctypes.c_size_t),
            ("InheritedFromUniqueProcessId", ctypes.c_size_t),
        ]

    info = _BasicInformation()
    status = ntdll.NtQueryInformationProcess(
        ctypes.c_void_p(handle), 0, ctypes.byref(info), ctypes.sizeof(info), None
    )
    return None if status != 0 else int(info.InheritedFromUniqueProcessId)


def _windows_children_by_parent() -> dict[int, list[int]]:  # pragma: no cover — Windows-only
    """Return a snapshot of every process number, grouped by the parent number it records."""
    import ctypes

    class _Entry(ctypes.Structure):
        _fields_ = [
            ("dwSize", ctypes.c_uint32),
            ("cntUsage", ctypes.c_uint32),
            ("th32ProcessID", ctypes.c_uint32),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", ctypes.c_uint32),
            ("cntThreads", ctypes.c_uint32),
            ("th32ParentProcessID", ctypes.c_uint32),
            ("pcPriClassBase", ctypes.c_int32),
            ("dwFlags", ctypes.c_uint32),
            ("szExeFile", ctypes.c_wchar * 260),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    snapshot = kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    children: dict[int, list[int]] = {}
    if snapshot is None or snapshot == ctypes.c_void_p(-1).value:
        return children
    try:
        entry = _Entry()
        entry.dwSize = ctypes.sizeof(_Entry)
        found = kernel32.Process32FirstW(ctypes.c_void_p(snapshot), ctypes.byref(entry))
        while found:
            children.setdefault(entry.th32ParentProcessID, []).append(entry.th32ProcessID)
            found = kernel32.Process32NextW(ctypes.c_void_p(snapshot), ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(snapshot))
    return children


#: Seconds :func:`end_pinned_descendants` goes on taking snapshots that find new descendants.
_DESCENDANT_SWEEP_SECONDS = 5.0


def end_pinned_descendants(handle: int) -> int:  # pragma: no cover — Windows-only
    """Terminate every descendant of the process behind a :func:`pin_process` handle.

    Ending a process on Windows does not end its children (a killed
    Chromium leaves its renderer, GPU and utility processes running),
    and Windows keeps only each process's parent *number*, which may be
    left over from an earlier process that had the number.  A process
    counts as a child here only when, read through a handle opened on
    it (so its own number cannot change hands meanwhile), it records the
    parent's number and started no earlier than the parent: the pinned
    parent's number belongs to no other process now, and any earlier
    holder of it ended before the parent started.  Every child found is
    terminated at once and held open the same way while its own
    children are looked up.  The snapshot of the process table is taken
    again until one finds no new descendant (for at most
    :data:`_DESCENDANT_SWEEP_SECONDS`): a parent still running (the
    browser of a driver not killed yet) starts children after a
    snapshot, and once that parent is terminated nothing ends them.

    Args:
        handle: A :func:`pin_process` handle on the parent, which may
            already have exited.

    Returns:
        How many descendants were terminated.
    """
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    ntdll = ctypes.WinDLL("ntdll")  # type: ignore[attr-defined]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    root = kernel32.GetProcessId(ctypes.c_void_p(handle))
    # Number -> creation time of the root and of every descendant held open in *found*.
    tree = {root: _windows_created(kernel32, handle)}
    found: list[int] = []
    ended = 0
    deadline = time.monotonic() + _DESCENDANT_SWEEP_SECONDS
    try:
        while True:
            by_parent = _windows_children_by_parent()
            pending = list(tree.items())
            grown = False
            while pending:
                parent, parent_created = pending.pop()
                for pid in by_parent.get(parent, []):
                    if pid in tree:
                        continue
                    child = kernel32.OpenProcess(
                        _PROCESS_TERMINATE | _SYNCHRONIZE | _PROCESS_QUERY_LIMITED_INFORMATION,
                        False,
                        pid,
                    )
                    if not child:
                        continue
                    created = _windows_created(kernel32, child)
                    if (
                        parent_created
                        and created >= parent_created
                        and _windows_parent_pid(ntdll, child) == parent
                    ):
                        found.append(child)
                        ended += bool(kernel32.TerminateProcess(ctypes.c_void_p(child), 1))
                        tree[pid] = created
                        pending.append((pid, created))
                        grown = True
                    else:
                        kernel32.CloseHandle(ctypes.c_void_p(child))
            if not grown or time.monotonic() >= deadline:
                return ended
    finally:
        for child in found:
            kernel32.CloseHandle(ctypes.c_void_p(child))
