# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""What ``install.sh`` needs from Windows: the kiss-web daemon and the user's ``PATH``.

macOS hands kiss-web to launchd and Linux to systemd.  Windows has no
service manager a user can register a program with unless they are an
administrator, so ``install.sh`` (run by Git Bash) calls this module
with the interpreter of the app it installed:

* ``restart-daemon`` stops the kiss-web that holds the port, registers
  kiss-web to start at every logon of the user and starts the new one;
* ``start-daemon`` is the command registered for the logon;
* ``stop-daemon`` stops the kiss-web of one app directory, before an
  update replaces its files (Windows keeps the files of a running
  program locked);
* ``daemon-home`` prints the state directory of the kiss-web that
  starts at logon: ``install.sh`` asks the daemon of that directory
  for tasks in flight before it replaces it;
* ``uninstall`` stops the daemon and its public tunnel and removes the
  logon start and the Start Menu shortcut (the setup program's
  uninstaller runs it); when the daemon does not stop it removes
  nothing, unless ``--force`` is given;
* ``add-path`` puts directories on the user's ``PATH``.

The logon start is a value under the per-user ``Run`` registry key.  The
daemon runs without a console window, in the environment a fresh logon
of the user would have (so it is the same daemon whether Git Bash, the
setup program, an ssh session or the logon started it), with its output
appended to ``kiss-web-stdout.log`` and ``kiss-web-stderr.log`` in the
state directory, where launchd and systemd put it too.

The functions that call Windows are excluded from coverage on the
other platforms; ``kiss/tests/server/test_windows_install.py`` runs
them on Windows, and the rest everywhere.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import ntpath
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path, PureWindowsPath
from typing import Any

from kiss.core.brand import HOME_DIR
from kiss.core.processes import pid_alive, pin_process, unpin_process
from kiss.core.utils import atomic_write_text, read_bytes_waiting_for_writer

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
"""The per-user registry key whose values Windows runs at every logon."""
RUN_VALUE = "kiss-web"
ENVIRONMENT_KEY = "Environment"
"""The per-user registry key that holds the user's environment variables."""
SERVICE_FILE = "kiss-web-service.json"
"""In the state directory: the directory the daemon is started in."""
RUN_COMMAND_LIMIT = 260
"""Windows ignores a ``Run`` value whose command line is longer."""
STOP_TIMEOUT_SECS = 20.0
LISTINGS = 5
"""How often :func:`stop_daemon` asks what listens on a port while new listeners keep appearing."""
DAEMON_PROGRAMS = ("kiss-web.exe", "kiss-web", "kiss-web-script.py")
"""The files a kiss-web daemon is run from, in lower case."""
PYTHON_PROGRAM = re.compile(r"pythonw?(\d+(\.\d+)*)?t?(_d)?(\.exe)?")
"""The file name of a Python interpreter, in lower case (``python.exe``, ``pythonw3.15.exe``)."""


def venv_program(name: str) -> Path:
    """Return the path of program *name* next to the running interpreter (in ``Scripts``)."""
    return Path(sys.executable).with_name(name)


def registry() -> Any:  # pragma: no cover — Windows only
    """Return the ``winreg`` module, untyped: type checkers know its contents on Windows only."""
    import winreg

    return winreg


def system_library(name: str) -> Any:  # pragma: no cover — Windows only
    """Load the Windows library *name* (``kernel32``), untyped for the same reason."""
    assert sys.platform == "win32"
    return ctypes.WinDLL(name, use_last_error=True)  # type: ignore[attr-defined]


def utf16_units(text: str) -> int:
    """Return the length of *text* as Windows counts it: in UTF-16 code units.

    A character outside the Basic Multilingual Plane (𠮷, an emoji) is
    one character to Python and two units to Windows.
    """
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def text_of_units(numbers: str) -> str:
    """Return the text whose UTF-16 code units are the decimal *numbers*, separated by spaces.

    Raises:
        ValueError: *numbers* holds something that is not a number.
    """
    text = "".join(chr(int(number)) for number in numbers.split())
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def command_words(line: str) -> list[str]:
    """Split the Windows command line *line* into its words, without their quotes.

    Words are separated by a space or a tab, the only two separators
    Windows honours: any other whitespace (a no-break space) is part of
    a file name, and a quote left open runs to the end of the line.
    Enough for the file names, options and module names a
    command line starts with: a ``\\"`` (a quote inside a word) is not
    undone, and no file name has one.
    """
    return [word.replace('"', "") for word in re.findall(r'(?:"[^"]*"?|[^ \t"])+', line)]


def state_directory(home: Path | None) -> Path:
    """Return the state directory of a daemon registered with *home*: *home*, or its app's default.

    The default is the one the daemon finds by itself when it is started
    without ``KISS_HOME`` (:func:`daemon_environment`), whatever the
    environment of this process names.
    """
    return home or Path.home() / HOME_DIR


def run_command(home: Path | None) -> str:  # pragma: no cover — Windows only
    """Return the command line the logon runs: this module's ``start-daemon``.

    ``pythonw.exe`` runs it, so that no console window opens at logon.
    *home* is the state directory when the installer was given one
    (``KISS_HOME``); without it the daemon uses the app's default.
    """
    python = venv_program("pythonw.exe")
    if not python.exists():
        python = Path(sys.executable)
    parts = [str(python), "-m", "kiss.server.windows_install", "start-daemon"]
    if home is not None:
        parts += ["--home", str(home)]
    return subprocess.list2cmdline(parts)


def logon_command(home: Path | None) -> str:
    """Return :func:`run_command` of *home*, the command line to register for the logon.

    Raises:
        OSError: It is longer than Windows runs.
    """
    command = run_command(home)
    length = utf16_units(command)
    if length > RUN_COMMAND_LIMIT:
        raise OSError(
            f"the logon command is {length} characters, over the "
            f"{RUN_COMMAND_LIMIT} Windows runs: {command}"
        )
    return command


@contextlib.contextmanager
def registering(
    workdir: Path, home: Path | None, run_key: str = RUN_KEY
) -> Iterator[str]:  # pragma: no cover — Windows only
    """Register kiss-web to start at every logon, in *workdir*, once the ``with`` block has run.

    Yields the command line.  The block is where ``restart-daemon``
    stops the daemon it replaces.  What refuses the registration does
    so before the block, with that daemon still running; a block that
    raises leaves the logon start as it was, and through it the next
    install asks that daemon for its tasks (``daemon-home``).  The work
    directory is recorded before the block: it names no daemon, only
    where the next one of the state directory starts.

    Args:
        workdir: The directory the daemon is started in (its process's
            current directory; its tasks run in the ``work_dir`` of
            its settings).
        home: The state directory the installer was given, or ``None``
            for the app's default.
        run_key: The registry key under ``HKEY_CURRENT_USER`` to write
            the value to (the tests name a key of their own).

    Raises:
        OSError: The command line is longer than Windows accepts, or
            the registry or the state directory cannot be written.
    """
    winreg = registry()
    command = logon_command(home)
    # Opened to set a value: a key that can only be read is refused here.
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, run_key, 0, winreg.KEY_SET_VALUE) as key:
        # Replaced whole: a logon that starts the daemon meanwhile reads the
        # directory recorded before or this one, never half a file.
        atomic_write_text(
            state_directory(home) / SERVICE_FILE, json.dumps({"workdir": str(workdir)})
        )
        yield command
        winreg.SetValueEx(key, RUN_VALUE, 0, winreg.REG_SZ, command)


def unregister(run_key: str = RUN_KEY) -> bool:  # pragma: no cover — Windows only
    """Remove the logon start :func:`registering` wrote; True when there was one."""
    winreg = registry()
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, run_key, 0, winreg.KEY_SET_VALUE) as key:
            winreg.DeleteValue(key, RUN_VALUE)
    except FileNotFoundError:
        return False
    return True


def registered_command(run_key: str = RUN_KEY) -> str:  # pragma: no cover — Windows only
    """Return the logon's command line :func:`registering` wrote; ``""`` when there is none."""
    winreg = registry()
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, run_key) as key:
            return str(winreg.QueryValueEx(key, RUN_VALUE)[0])
    except FileNotFoundError:
        return ""


def daemon_home(command: str) -> PureWindowsPath | None:
    """Return the state directory of the daemon the logon command *command* starts.

    The ``--home`` it names.  Without one the daemon uses the default of
    its app, and ``install.sh`` puts an app in a directory of its state
    directory: the one three above the ``Scripts`` directory of the
    ``.venv`` whose interpreter the command runs.  ``None`` without a
    command: nothing starts at logon.

    Raises:
        OSError: *command* is not :func:`run_command`'s word for word
            (a ``--home=`` joined to its directory, a second ``--home``
            or one without a directory start the daemon of another
            home, or none), or its interpreter is not the one of an
            app's environment: the daemon it starts cannot be told,
            which is not to be taken for none.
    """
    words = command_words(command)
    if not words:
        return None
    if words[1:4] == ["-m", "kiss.server.windows_install", "start-daemon"]:
        rest = words[4:]
        if len(rest) == 2 and rest[0] == "--home":
            return PureWindowsPath(rest[1])
        python = PureWindowsPath(words[0])
        in_app = [part.lower() for part in python.parts[-3:-1]] == [".venv", "scripts"]
        if not rest and in_app and python.is_absolute() and len(python.parents) > 3:
            return python.parents[3]
    raise OSError(
        f"the logon start of kiss-web is not this installer's ({command}), so the kiss-web "
        f"it starts cannot be told: remove the value {RUN_VALUE} under "
        f"HKEY_CURRENT_USER\\{RUN_KEY}"
    )


def service_workdir(state: Path) -> Path:  # pragma: no cover — Windows only
    """Return the directory :func:`registering` recorded in *state*, else the home directory."""
    try:
        # Waited for while the file is replaced: Windows opens it for no one then.
        workdir = json.loads(read_bytes_waiting_for_writer(state / SERVICE_FILE))["workdir"]
    except (OSError, ValueError, KeyError, TypeError):
        return Path.home()
    return Path(workdir) if isinstance(workdir, str) and os.path.isdir(workdir) else Path.home()


def logon_environment() -> dict[str, str]:  # pragma: no cover — Windows only
    """Return the environment a fresh logon of this user starts programs with.

    Windows builds it from the registry (``CreateEnvironmentBlock``),
    so it has the ``PATH`` the installer just extended and none of what
    the calling shell added (Git Bash's ``MSYSTEM`` and ``/usr/bin``, an
    ssh session's variables).  This process's own environment when
    Windows does not answer.
    """
    from ctypes import wintypes

    advapi32 = system_library("advapi32")
    userenv = system_library("userenv")
    kernel32 = system_library("kernel32")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    token = wintypes.HANDLE()
    token_query = 0x0008
    if not advapi32.OpenProcessToken(
        wintypes.HANDLE(kernel32.GetCurrentProcess()), token_query, ctypes.byref(token)
    ):
        return dict(os.environ)
    block = ctypes.c_void_p()
    try:
        if not userenv.CreateEnvironmentBlock(ctypes.byref(block), token, False):
            return dict(os.environ)
    finally:
        kernel32.CloseHandle(token)
    try:
        environment: dict[str, str] = {}
        offset = 0
        while True:
            entry = ctypes.wstring_at((block.value or 0) + offset)
            if not entry:
                return environment
            offset += (utf16_units(entry) + 1) * ctypes.sizeof(ctypes.c_wchar)
            name, _, value = entry.partition("=")
            if name:  # "=C:=C:\dir" entries (per-drive directories) have none
                environment[name] = value
    finally:
        userenv.DestroyEnvironmentBlock(block)


def start_detached(
    command: list[str],
    cwd: Path,
    environment: dict[str, str],
    stdout: Path,
    stderr: Path,
) -> subprocess.Popen[bytes]:  # pragma: no cover — Windows only
    """Start *command* so that it outlives the caller and shows no window.

    The child gets a hidden console of its own (the console programs it
    starts in turn, git and bash, then open no window either), no
    stdin, and its output appended to *stdout* and *stderr*.  It leaves
    the caller's job object when that job allows it: an ssh session
    ends every process of its job when it closes.

    Raises:
        OSError: *command* cannot be started or a log cannot be opened.
    """
    assert sys.platform == "win32"
    hidden = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
    group = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
    leave_job = subprocess.CREATE_BREAKAWAY_FROM_JOB  # type: ignore[attr-defined]
    with open(stdout, "ab") as out, open(stderr, "ab") as err:
        for breakaway in (leave_job, 0):
            try:
                return subprocess.Popen(
                    command,
                    cwd=cwd,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    creationflags=hidden | group | breakaway,
                )
            except PermissionError:  # the caller's job does not let a process leave it
                if not breakaway:
                    raise
    raise AssertionError("unreachable")


def daemon_environment(logon: dict[str, str], home: Path | None) -> dict[str, str]:
    """Return the environment to start the daemon in: *logon*, with ``KISS_HOME`` naming *home*.

    Without *home* it has no ``KISS_HOME``, in any of the spellings
    Windows reads as that name: the daemon then uses the default of its
    app (:func:`state_directory`), not what the user's environment names.
    """
    environment = {name: value for name, value in logon.items() if name.upper() != "KISS_HOME"}
    if home is not None:
        environment["KISS_HOME"] = str(home)
    return environment


def start_daemon(home: Path | None) -> int:  # pragma: no cover — Windows only
    """Start kiss-web from this interpreter's venv; return its process id.

    Args:
        home: The state directory to run it for (its ``KISS_HOME``), or
            ``None`` for the app's default.

    Raises:
        OSError: kiss-web cannot be started or its logs cannot be opened.
    """
    state = state_directory(home)
    state.mkdir(parents=True, exist_ok=True)
    return start_detached(
        [str(venv_program("kiss-web.exe"))],
        service_workdir(state),
        daemon_environment(logon_environment(), home),
        state / "kiss-web-stdout.log",
        state / "kiss-web-stderr.log",
    ).pid


def listeners(port: int) -> list[int]:  # pragma: no cover — Windows only
    """Return the ids of the processes listening on TCP *port*, on any address.

    Read from ``netstat -ano``: a listening socket is the row whose
    remote address is ``0.0.0.0:0`` or ``[::]:0`` (the state column is
    translated on a non-English Windows).

    Raises:
        OSError: ``netstat`` does not answer, so that a port nothing is
            found on is not taken for a free one.
    """
    try:
        result = subprocess.run(
            ["netstat", "-ano", "-p", "TCP"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            stdin=subprocess.DEVNULL,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise OSError(f"netstat does not tell what listens on port {port}: {exc}") from exc
    found: list[int] = []
    for line in result.stdout.splitlines():
        parts = line.split()
        if (
            len(parts) == 5
            and parts[0] == "TCP"
            and parts[1].rpartition(":")[2] == str(port)
            and parts[2] in ("0.0.0.0:0", "[::]:0")
            and parts[4].isdigit()
            and int(parts[4]) not in found
        ):
            found.append(int(parts[4]))
    return found


def command_line(pid: int) -> str:  # pragma: no cover — Windows only
    """Return the command line process *pid* was started with.

    ``""`` for a process that is gone, or whose command line is not
    this user's to read.  PowerShell writes text in the code page of the
    console, in which a directory outside ASCII (``José``) reads as
    another one, so it prints the command line as the numbers of its
    UTF-16 code units (:func:`text_of_units`).

    Raises:
        OSError: PowerShell does not answer.
    """
    try:
        result = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "[int[]][char[]][string](Get-CimInstance Win32_Process"
                f" -Filter 'ProcessId={pid}' -ErrorAction Stop).CommandLine -join ' '",
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
            stdin=subprocess.DEVNULL,
            check=True,
        )
        return text_of_units(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise OSError(f"PowerShell does not tell the command line of process {pid}: {exc}") from exc


def is_kiss_web(line: str, app: Path | None) -> bool:
    """Whether the command line *line* is a kiss-web daemon's, of app directory *app* if given.

    A daemon is the program ``kiss-web.exe``, a Python that runs that
    program (what the program itself starts) or its
    ``kiss-web-script.py``, or a Python that runs the module
    ``kiss.server.web_server``.  Its app directory is the one that
    program, or for the module that Python, is in.  No other command
    line is a daemon's, whatever its arguments name.
    """
    # Windows names files in either case and with either slash.
    words = [ntpath.normcase(word) for word in command_words(line)]
    python = bool(words) and PYTHON_PROGRAM.fullmatch(ntpath.basename(words[0])) is not None
    module = python and words[1:3] == ["-m", "kiss.server.web_server"]
    if python and not module:
        del words[0]
    if not words or not (module or ntpath.basename(words[0]) in DAEMON_PROGRAMS):
        return False
    # A ``..`` in the path leads out of the directory it is written after.
    return app is None or PureWindowsPath(ntpath.normpath(words[0])).is_relative_to(
        ntpath.normpath(str(app))
    )


def end_processes(pids: list[int], timeout: float) -> None:
    """End the processes *pids*; return once they are gone.

    Raises:
        OSError: One of them is still running *timeout* seconds later:
            it is not this user's to end, or it does not end.
    """
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:  # it exited meanwhile, or is not ours to end: the wait tells which
            pass
    deadline = time.monotonic() + timeout
    while running := [pid for pid in pids if pid_alive(pid)]:
        if time.monotonic() >= deadline:
            raise OSError(
                f"kiss-web (process {', '.join(map(str, running))}) is still running, "
                f"{timeout:g} seconds after it was told to end"
            )
        time.sleep(0.2)


def stop_daemon(
    port: int, app: Path | None = None, timeout: float = STOP_TIMEOUT_SECS
) -> list[int]:  # pragma: no cover — Windows only
    """End every kiss-web listening on *port*; return the process ids ended.

    Only the daemon itself is ended, not the processes it started: the
    installer the daemon's Update button runs is one of them.  A
    listener that is not kiss-web, or with *app* one that does not run
    from that app directory, is left alone.  Returns once the ended
    processes are gone.

    Raises:
        OSError: ``netstat`` or PowerShell does not tell what listens on
            the port (each has its own time to answer), a listener
            cannot be opened or does not show its command line (it runs
            as another user or as administrator and may be a kiss-web:
            nothing is ended then), new listeners keep appearing, or a
            kiss-web is still running *timeout* seconds after it was
            told to end.
    """
    # A number that is pinned names one process, running or not, until
    # it is unpinned.  The listeners are asked for until each of them
    # is pinned (one may have exited before its number was pinned,
    # another may have started since): the command line read, the
    # signal and the wait then reach the listeners of that last answer,
    # never a process that was given the number of one.
    pinned: dict[int, int | None] = {}
    try:
        for _ in range(LISTINGS):
            listening = [pid for pid in listeners(port) if pid != os.getpid()]
            new = [pid for pid in listening if pid not in pinned]
            if not new:
                break
            pinned.update((pid, pin_process(pid)) for pid in new)
        else:
            raise OSError(
                f"new processes keep listening on port {port}, so the ones to end "
                "cannot be told: run this again"
            )
        ended: list[int] = []
        for pid in listening:
            # A number that could not be pinned is not read: it may name another process.
            line = command_line(pid) if pinned[pid] else ""
            if is_kiss_web(line, app):
                ended.append(pid)
            elif not line and pid_alive(pid):  # no command line, and not because it exited
                raise OSError(
                    f"process {pid} listens on port {port} and does not show its command "
                    "line (it runs as administrator or as another user), so it may be a "
                    "kiss-web: end it, or run this as administrator"
                )
        end_processes(ended, timeout)
        return ended
    finally:
        for handle in pinned.values():
            if handle:
                unpin_process(handle)


def add_to_user_path(
    directory: Path, key_name: str = ENVIRONMENT_KEY
) -> bool:  # pragma: no cover — Windows only
    """Append *directory* to the user's ``PATH``; False when it is there already.

    There already means in the user's value or in the ``PATH`` a logon
    gets (which starts with the machine's, where a Git installed for
    all users is).  The value is edited in the registry as it is stored
    (its ``%USERPROFILE%`` references are kept), and running programs
    are told that the environment changed, so a terminal opened
    afterwards has the new ``PATH`` without a new logon.

    Args:
        directory: The directory to add.
        key_name: The registry key under ``HKEY_CURRENT_USER`` that
            holds the ``Path`` value (the tests name a key of their own).

    Raises:
        OSError: The registry cannot be read or written.
    """
    winreg = registry()
    wanted = os.path.normcase(os.path.normpath(str(directory)))
    # Windows spells the variable ``Path`` or ``PATH``.  Asked for before
    # the stored value is read: Windows has no lock on that value, so
    # what another program adds to it between the read and the write
    # below is lost, and nothing slow is left between the two.
    logon = [
        entry
        for name, value in logon_environment().items()
        if name.upper() == "PATH"
        for entry in value.split(";")
    ]
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key_name) as key:
        try:
            value, kind = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            value, kind = "", winreg.REG_EXPAND_SZ
        entries = [entry for entry in str(value).split(";") if entry]
        for entry in [*entries, *logon]:
            if os.path.normcase(os.path.normpath(os.path.expandvars(entry))) == wanted:
                return False
        winreg.SetValueEx(key, "Path", 0, kind, ";".join([*entries, str(directory)]))
    hwnd_broadcast, wm_settingchange, smto_abortifhung = 0xFFFF, 0x001A, 0x0002
    system_library("user32").SendMessageTimeoutW(
        hwnd_broadcast, wm_settingchange, 0, "Environment", smto_abortifhung, 5000, None
    )
    return True


def run(args: argparse.Namespace) -> None:  # pragma: no cover — Windows only
    """Carry out the parsed command line *args* of :func:`main`.

    Raises:
        OSError: The command failed; the text says why.
    """
    if args.command == "restart-daemon":
        # KISS_HOME of the installer, as it writes it into the launchd
        # plist and the systemd unit: only when it was given one.
        env_home = os.environ.get("KISS_HOME")
        home = Path(env_home) if env_home else None
        workdir = args.workdir.resolve()
        if os.environ.get("KISS_SETUP_SCRIPT"):
            # The Windows setup program (setup.ps1) chose the workdir from
            # the record before install.sh took its update lock; read the
            # record again under that lock, so another install's newer
            # choice is kept, not overwritten with a stale one.
            workdir = service_workdir(state_directory(home))
        # The daemon to replace is stopped once the new logon start is
        # known to be writable, and that start is written once the
        # daemon is stopped (registering).
        with registering(workdir, home):
            for pid in stop_daemon(args.port):
                print(f"   Stopped kiss-web (process {pid}).")
        print(f"   Started kiss-web (process {start_daemon(home)}).")
    elif args.command == "start-daemon":
        start_daemon(args.home)
    elif args.command == "stop-daemon":
        for pid in stop_daemon(args.port, args.app.resolve()):
            print(f"   Stopped kiss-web (process {pid}).")
    elif args.command == "daemon-home":
        state = daemon_home(registered_command())
        if state is not None:
            print(state)
    elif args.command == "uninstall":
        # Imported here: the logon's start-daemon needs neither module.
        from kiss.server.standalone_app import uninstall_launcher
        from kiss.server.web_server import _terminate_orphan_cloudflared

        try:
            for pid in stop_daemon(args.port):
                print(f"Stopped kiss-web (process {pid}).")
        except OSError as exc:
            # Nothing is removed from an app whose kiss-web may still
            # run: it stays whole, with its logon start and its
            # shortcut, unless it is to be removed all the same.
            if not args.force:
                raise
            print(f"kiss-web was not stopped: {exc}")
        # The daemon leaves its tunnel running for the next daemon to adopt.
        _terminate_orphan_cloudflared()
        if unregister():
            print("Removed the start of kiss-web at logon.")
        shortcut = uninstall_launcher()
        if shortcut:
            print(f"Removed {shortcut}.")
    else:
        for directory in args.directories:
            if add_to_user_path(directory.resolve()):
                print(f"   Added {directory} to your PATH (new terminals have it).")


def main(argv: list[str] | None = None) -> int:
    """Run the command line (see the module documentation); return the exit status.

    2 on any platform but Windows, 1 when the command failed.
    """
    parser = argparse.ArgumentParser(prog="python -m kiss.server.windows_install")
    commands = parser.add_subparsers(dest="command", required=True)
    restart = commands.add_parser("restart-daemon", help="stop, register and start kiss-web")
    restart.add_argument("--workdir", type=Path, required=True)
    restart.add_argument("--port", type=int, required=True)
    start = commands.add_parser("start-daemon", help="start kiss-web (the logon command)")
    start.add_argument("--home", type=Path, default=None)
    stop = commands.add_parser("stop-daemon", help="stop the kiss-web of one app directory")
    stop.add_argument("--port", type=int, required=True)
    stop.add_argument("--app", type=Path, required=True)
    commands.add_parser("daemon-home", help="print the state directory of the logon's kiss-web")
    uninstall = commands.add_parser(
        "uninstall", help="stop kiss-web; remove its logon start and the Start Menu shortcut"
    )
    uninstall.add_argument("--port", type=int, required=True)
    uninstall.add_argument(
        "--force", action="store_true", help="remove them also when kiss-web does not stop"
    )
    path = commands.add_parser("add-path", help="add directories to the user's PATH")
    path.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if sys.platform != "win32":
        print("kiss.server.windows_install runs on Windows only.", file=sys.stderr)
        return 2
    try:  # pragma: no cover — Windows only
        run(args)
    except OSError as exc:  # pragma: no cover — Windows only
        print(f"{args.command} failed: {exc}", file=sys.stderr)
        return 1
    return 0  # pragma: no cover — Windows only


if __name__ == "__main__":  # pragma: no cover — command line entry
    sys.exit(main())
