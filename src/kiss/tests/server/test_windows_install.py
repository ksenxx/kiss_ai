# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of what ``install.sh`` needs from Windows.

:mod:`kiss.server.windows_install` starts kiss-web at logon through the
per-user ``Run`` registry key, starts and stops the daemon and edits the
user's ``PATH``; :mod:`kiss.server.standalone_app` writes the Start Menu
shortcut and :func:`kiss.core.processes.find_bash` finds Git Bash.

The Windows tests use the real thing: registry keys of their own under
``HKEY_CURRENT_USER\\Software\\KissSorcarTests`` (deleted afterwards),
real processes and listening sockets, ``netstat`` and PowerShell.  None
of them touches the user's ``Run`` key, ``PATH`` or Start Menu.  What
does not depend on Windows (which command line is a kiss-web daemon's,
what a logon command and the daemon's environment are made of, ending
processes, the command line's refusals) runs everywhere.

Not run here: ``restart-daemon``, ``start-daemon``, ``daemon-home`` and
``uninstall`` as commands.  They act on the user's own logon start and
on the daemon of port 8787; the functions they are made of are tested
one by one.  Nor what takes another program to go wrong at one moment,
which no test can arrange without replacing Windows: ``netstat`` or
PowerShell not answering (``listeners`` and ``command_line`` raise),
a listener's process number given to another process while it is read
(``stop_daemon`` pins the numbers), a listener that starts while the
others are read (it asks again until each is pinned), a listener that
runs as administrator or as another user and so does not show its
command line or cannot be opened (``stop_daemon`` raises, and
``uninstall`` then removes nothing unless it is forced), a ``Run`` key
that may be read but not written (``registering`` opens it for writing
before its block), and another program writing the user's ``PATH``
between the read and the write of ``add_to_user_path``.
Nor a character like 𠮷 in a variable of the user's own environment,
which ``logon_environment`` steps over by its length in UTF-16 units:
the variable would have to be written to that environment.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path, PureWindowsPath

import pytest

from kiss.core.config import machine_home
from kiss.core.processes import find_bash, pid_alive
from kiss.server import standalone_app, windows_install
from kiss.tests.conftest import find_free_port, posix_only

windows_only = pytest.mark.skipif(
    sys.platform != "win32", reason="Windows only: the registry, netstat, the logon environment"
)

_TESTS_KEY = r"Software\KissSorcarTests"
# A stand-in daemon: listens on the address and port given, then writes the file named and stays.
_LISTENER = """\
import pathlib, socket, sys, time
server = socket.socket()
server.bind((sys.argv[1], int(sys.argv[2])))
server.listen()
pathlib.Path(sys.argv[3]).touch()
time.sleep(600)
"""
# A process that the request to end leaves running; it writes the file named once that is so.
_STAYS = """\
import pathlib, signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
pathlib.Path(sys.argv[1]).touch()
time.sleep(600)
"""


def _command(*args: str, **env: str) -> subprocess.CompletedProcess[str]:
    """Run ``python -m kiss.server.windows_install`` with *args*."""
    return subprocess.run(
        [sys.executable, "-m", "kiss.server.windows_install", *args],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, **env},
        check=False,
    )


@pytest.fixture
def scratch_key() -> Iterator[str]:
    """A registry key of this test under ``HKEY_CURRENT_USER``, deleted afterwards."""
    assert sys.platform == "win32"
    winreg = windows_install.registry()

    name = rf"{_TESTS_KEY}\{uuid.uuid4().hex}"
    try:
        yield name
    finally:
        for key in (name, _TESTS_KEY):  # the parent goes with its last test
            with contextlib.suppress(OSError):
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, key)


@pytest.fixture
def children() -> Iterator[list[subprocess.Popen[bytes]]]:
    """The child processes of a test (:func:`_spawn` adds them), ended and reaped after it."""
    started: list[subprocess.Popen[bytes]] = []
    try:
        yield started
    finally:
        for child in started:
            child.kill()
        for child in started:
            with contextlib.suppress(subprocess.TimeoutExpired):
                child.wait(timeout=60)


def _spawn(children: list[subprocess.Popen[bytes]], *args: str) -> subprocess.Popen[bytes]:
    """Start Python with *args* as a child process that the ``children`` fixture ends.

    The interpreter itself, not ``sys.executable``: a venv's python.exe
    may be only a launcher, whose end leaves the interpreter it started
    (the listener) running.  The child scripts need no package of the venv.
    """
    python = getattr(sys, "_base_executable", "") or sys.executable
    children.append(subprocess.Popen([python, *args]))
    return children[-1]


def _wait_for_file(ready: Path, child: subprocess.Popen[bytes]) -> None:
    """Wait until *child* has written the file *ready*: two minutes at most, not past its end."""
    deadline = time.monotonic() + 120
    while not ready.exists():
        assert child.poll() is None, f"the child ended (status {child.returncode}) before {ready}"
        assert time.monotonic() < deadline, f"the child has not written {ready} in two minutes"
        time.sleep(0.05)


# --- everywhere ---------------------------------------------------------------


def test_is_kiss_web_tells_the_daemon_of_an_app(tmp_path: Path) -> None:
    """A kiss-web command line is the program's or the module's, of the app directory asked for."""
    app = tmp_path / "kiss app"  # a space: Windows writes such a path in quotes
    scripts = app / ".venv" / "Scripts"
    line_of = subprocess.list2cmdline
    program = line_of([str(scripts / "kiss-web.exe")])
    module = line_of([str(scripts / "python.exe"), "-m", "kiss.server.web_server"])
    # What the program starts: a Python of no app directory, with the program's own path.
    started = rf'"C:\Python\python.exe" {program}'
    script = line_of(["pythonw3.15.exe", str(app / "kiss-web-script.py"), "8787"])
    for line in (program, module, started, script):
        assert windows_install.is_kiss_web(line, None)
        assert windows_install.is_kiss_web(line, app)
        assert not windows_install.is_kiss_web(line, tmp_path / "other")
        # A directory whose name only starts like the app's is another app.
        assert not windows_install.is_kiss_web(line, tmp_path / "kiss")
        # Windows spells one directory in any case.
        assert windows_install.is_kiss_web(line, Path(str(app).upper()))
    # A program reached through ``..`` is of the directory that leads to.
    elsewhere = line_of([str(app / ".." / "other" / "kiss-web.exe")])
    assert windows_install.is_kiss_web(elsewhere, tmp_path / "other")
    assert not windows_install.is_kiss_web(elsewhere, app)
    # Windows separates words at a space or a tab only: a no-break space is part of a name.
    unbroken = line_of([str(tmp_path / "no\u00a0break" / "kiss-web.exe")])
    assert windows_install.is_kiss_web(unbroken, tmp_path / "no\u00a0break")
    for line in (
        "",
        r"C:\Windows\System32\svchost.exe -k netsvcs",
        line_of([str(app / "other-server.exe")]),
        # Arguments that name kiss-web and the app directory do not make a daemon.
        line_of(["python.exe", "-m", "http.server", "--directory", str(app / "docs" / "kiss-web")]),
        line_of(["notepad.exe", str(scripts / "kiss-web.exe")]),
        # Nor does another module of the server: this one is the logon's launcher.
        line_of([str(scripts / "pythonw.exe"), "-m", "kiss.server.windows_install"]),
        # Nor is a program a Python for a name that starts like one, or for its ``-m``.
        line_of(["python-editor.exe", str(app / "kiss-web-script.py")]),
        line_of([str(scripts / "worker.exe"), "-m", "kiss.server.web_server"]),
        # An unclosed quote runs to the end of the line, in the same word.
        f'python.exe {tmp_path / "kiss-web"}"hook.py',
    ):
        assert not windows_install.is_kiss_web(line, None)
        assert not windows_install.is_kiss_web(line, app)
    assert windows_install.venv_program("kiss-web.exe") == Path(sys.executable).with_name(
        "kiss-web.exe"
    )


@posix_only("on Windows the commands act on the user's logon start, daemon and PATH")
def test_commands_refuse_to_run_off_windows(tmp_path: Path) -> None:
    """Every command ends with status 2 and one line on stderr, having done nothing."""
    home, work = tmp_path / "home", tmp_path / "work"
    work.mkdir()
    for args in (
        ["restart-daemon", "--workdir", str(work), "--port", "1"],
        ["start-daemon", "--home", str(home)],
        ["stop-daemon", "--port", "1", "--app", str(work)],
        ["daemon-home"],
        ["uninstall", "--port", "1"],
        ["uninstall", "--port", "1", "--force"],
        ["add-path", str(work)],
    ):
        result = _command(*args, KISS_HOME=str(home))
        assert result.returncode == 2, args
        assert result.stderr == "kiss.server.windows_install runs on Windows only.\n"
        assert result.stdout == ""
    assert list(work.iterdir()) == []
    # Importing the app writes its model list there; a daemon writes these.
    assert not list(home.glob("kiss-web-*"))


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["bogus"],
        ["add-path"],
        ["uninstall"],
        ["daemon-home", "extra"],
        ["stop-daemon", "--port", "x", "--app", "."],
    ],
)
def test_bad_command_line_is_refused(args: list[str]) -> None:
    """A command line the parser does not accept stops with the usage before anything runs."""
    result = _command(*args)
    assert result.returncode == 2
    assert "usage: python -m kiss.server.windows_install" in result.stderr
    assert result.stdout == ""


def test_text_is_counted_and_read_in_utf16_units() -> None:
    """Windows counts 𠮷 as two units; a command line PowerShell prints as numbers reads back.

    The length of the logon command is counted in those units too.
    """
    text = "C:\\Users\\Jos\u00e9 \U00020bb7\\.kiss"
    units = windows_install.utf16_units(text)
    assert units == len(text) + 1
    numbers = " ".join(map(str, struct.unpack(f"<{units}H", text.encode("utf-16-le"))))
    assert windows_install.text_of_units(numbers + "\r\n") == text
    assert windows_install.text_of_units("\r\n") == ""  # a process that is gone has none
    with pytest.raises(ValueError):
        windows_install.text_of_units("Get-CimInstance : Access denied")
    # The logon command is refused by its length in units: this one has 260 characters.
    command = windows_install.logon_command(Path("h"))
    assert command == windows_install.run_command(Path("h"))
    spare = windows_install.RUN_COMMAND_LIMIT - len(command)
    with pytest.raises(OSError, match="over the 260 Windows runs"):
        windows_install.logon_command(Path("h" + "\U00020bb7" * spare))


def test_daemon_home_is_the_state_directory_of_the_logon_command(tmp_path: Path) -> None:
    """The home the logon command names, else the directory its app is installed in.

    No command is no daemon.  A command that does not tell its daemon is
    an error: that daemon may run tasks, and is not to be taken for none.
    """
    home = tmp_path / "a home"
    assert windows_install.daemon_home(windows_install.run_command(home)) == PureWindowsPath(home)
    python = r"C:\Users\me\.s10s\s10s\.venv\Scripts\pythonw.exe"
    logon = f'"{python}" -m kiss.server.windows_install start-daemon'
    assert windows_install.daemon_home(logon) == PureWindowsPath(r"C:\Users\me\.s10s")
    unbroken = python.replace("me", "m\u00a0e")
    assert windows_install.daemon_home(
        subprocess.list2cmdline([unbroken, "-m", "kiss.server.windows_install", "start-daemon"])
    ) == PureWindowsPath("C:\\Users\\m\u00a0e\\.s10s")
    assert windows_install.daemon_home("") is None
    # Not a logon command, and one whose interpreter is not in an app's environment.
    # Nor one with other words after it than the installer writes: Windows starts the
    # daemon of a joined or a second ``--home`` for that home, and none for a bare one.
    for other in (
        f'"{python}" -m kiss.server.web_server',
        logon.replace(python, "python"),
        logon.replace(python, r"C:\Users\me\AppData\Local\Programs\Python\pythonw.exe"),
        logon.replace(python, r"s10s\.venv\Scripts\pythonw.exe"),
        logon.replace(python, r"C:\.venv\Scripts\pythonw.exe"),
        rf"{logon} --home=C:\a",
        rf"{logon} --home C:\b --home C:\a",
        f"{logon} --home",
        rf"{logon} --home C:\a --verbose",
    ):
        with pytest.raises(OSError, match="is not this installer's") as refused:
            windows_install.daemon_home(other)
        assert other in str(refused.value)


def test_daemon_runs_for_the_home_it_is_registered_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Registered without a home, the daemon and its logs use the app's default one.

    Whatever the user's environment names by then, in any spelling: the
    launcher drops it from the daemon's environment, and looks for the
    work directory and the logs where that daemon looks.
    """
    home = tmp_path / "home"
    logon = {"Path": r"C:\bin", "Kiss_Home": r"C:\elsewhere"}
    assert windows_install.daemon_environment(logon, None) == {"Path": r"C:\bin"}
    assert windows_install.daemon_environment(logon, home) == {
        "Path": r"C:\bin",
        "KISS_HOME": str(home),
    }
    monkeypatch.delenv("KISS_HOME", raising=False)
    default = machine_home()  # what a daemon started without KISS_HOME finds
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "of-the-logon"))
    assert windows_install.state_directory(None) == default
    assert windows_install.state_directory(home) == home


@posix_only("Windows ends a process whatever the process does")
def test_end_processes_tells_of_the_one_that_does_not_end(
    tmp_path: Path, children: list[subprocess.Popen[bytes]]
) -> None:
    """Processes that end are waited for; one still running after the time given is an error."""
    ends = _spawn(children, "-c", "import time; time.sleep(600)")
    stays = _spawn(children, "-c", _STAYS, str(tmp_path / "ready"))
    _wait_for_file(tmp_path / "ready", stays)
    # A child that ended is gone once it is waited for: this thread does, for two minutes.
    reaper = threading.Thread(target=ends.wait, kwargs={"timeout": 120}, daemon=True)
    reaper.start()
    windows_install.end_processes([ends.pid], timeout=60)
    reaper.join(timeout=60)
    assert ends.returncode == -signal.SIGTERM
    windows_install.end_processes([], timeout=0)  # nothing to end
    with pytest.raises(OSError, match=rf"process {stays.pid}\) is still running, 0\.3 seconds"):
        windows_install.end_processes([stays.pid], timeout=0.3)
    assert stays.poll() is None


# --- Windows ------------------------------------------------------------------


@windows_only
def test_register_writes_the_logon_start_and_the_work_directory(
    tmp_path: Path, scratch_key: str
) -> None:
    """The ``Run`` value runs ``start-daemon``; the state directory records the work directory."""
    assert sys.platform == "win32"
    winreg = windows_install.registry()

    home, workdir = tmp_path / "h", tmp_path / "w"
    workdir.mkdir()
    command = _register(workdir, home, scratch_key)
    assert command.endswith(
        subprocess.list2cmdline(
            ["-m", "kiss.server.windows_install", "start-daemon", "--home", str(home)]
        )
    )
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, scratch_key) as key:
        assert winreg.QueryValueEx(key, windows_install.RUN_VALUE) == (command, winreg.REG_SZ)
    assert windows_install.registered_command(scratch_key) == command
    assert windows_install.daemon_home(command) == PureWindowsPath(home)
    service = json.loads((home / windows_install.SERVICE_FILE).read_text(encoding="utf-8"))
    assert service == {"workdir": str(workdir)}
    assert windows_install.service_workdir(home) == workdir
    assert windows_install.service_workdir(tmp_path / "no-such-home") == Path.home()
    # Registered again, the record is replaced whole and nothing is left beside it.
    _register(tmp_path, home, scratch_key)
    assert windows_install.service_workdir(home) == tmp_path
    assert [path.name for path in home.iterdir()] == [windows_install.SERVICE_FILE]
    # The block is where restart-daemon stops the daemon it replaces.  One that raises
    # (that daemon does not stop) leaves the logon start as it was; a registration that
    # cannot be written (a directory where its record belongs) never reaches the block.
    other, blocked = tmp_path / "o", tmp_path / "b"  # short: a logon command is 260 at most
    (blocked / windows_install.SERVICE_FILE).mkdir(parents=True)
    reached: list[Path] = []
    for state in (other, blocked):
        with pytest.raises(OSError), windows_install.registering(workdir, state, scratch_key):
            reached.append(state)
            raise OSError("the daemon does not stop")
    assert reached == [other]
    assert windows_install.registered_command(scratch_key) == command
    assert windows_install.unregister(scratch_key) is True
    assert windows_install.unregister(scratch_key) is False
    assert windows_install.registered_command(scratch_key) == ""


def _register(workdir: Path, home: Path, run_key: str) -> str:
    """Register the logon start of *home* under *run_key* at once; return its command line."""
    with windows_install.registering(workdir, home, run_key) as command:
        return command


def _read_workdir_until(
    done: threading.Event, state: Path, seen: list[Path], reading: threading.Event,
) -> None:
    """Append to *seen* the work directory recorded in *state*, read again and again until *done*.

    *reading* is set once the first read is in.
    """
    while not done.is_set():
        seen.append(windows_install.service_workdir(state))
        reading.set()


@windows_only
def test_a_logon_reads_one_work_directory_while_it_is_registered_again(
    tmp_path: Path, scratch_key: str
) -> None:
    """A reader of the record gets the directory registered before or the new one.

    Never the home directory, which a record that is absent or half
    written reads as.
    """
    home, first, second = tmp_path / "h", tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    _register(first, home, scratch_key)
    done, reading, seen = threading.Event(), threading.Event(), list[Path]()
    reader = threading.Thread(target=_read_workdir_until, args=(done, home, seen, reading))
    reader.start()
    try:
        assert reading.wait(timeout=60), "the reader has not read the record in a minute"
        before = len(seen)
        for _ in range(100):
            for workdir in (second, first):
                _register(workdir, home, scratch_key)
        during = len(seen) - before
    finally:
        done.set()
        reader.join(timeout=60)
    assert not reader.is_alive()
    assert during > 0, "no read while the record was registered again"
    assert set(seen) <= {first, second}


@windows_only
def test_register_refuses_a_command_windows_would_not_run(tmp_path: Path, scratch_key: str) -> None:
    """A logon command over 260 characters is an error, and nothing is written.

    Characters as Windows counts them, in UTF-16 units: 𠮷 is two.  The
    second home is made of as many as bring the command to 260
    characters (where the test's own directory leaves that room), which
    is over in units.
    """
    spare = windows_install.RUN_COMMAND_LIMIT - len(windows_install.run_command(tmp_path / "x"))
    for name in ("x" * windows_install.RUN_COMMAND_LIMIT, "\U00020bb7" * max(1, spare + 1)):
        home = tmp_path / name
        with pytest.raises(OSError, match="over the 260 Windows runs"):
            _register(tmp_path, home, scratch_key)
        assert not home.exists()
    assert windows_install.unregister(scratch_key) is False


@windows_only
def test_logon_environment_is_the_users_not_this_process_s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It has what Windows gives a fresh logon and nothing this process added."""
    monkeypatch.setenv("KISS_TEST_ONLY", "1")
    environment = {
        name.upper(): value for name, value in windows_install.logon_environment().items()
    }
    assert {"SYSTEMROOT", "USERPROFILE", "PATH"} <= environment.keys()
    assert os.path.isdir(environment["SYSTEMROOT"])
    assert "KISS_TEST_ONLY" not in environment


@windows_only
def test_start_detached_runs_a_program_with_its_output_appended(tmp_path: Path) -> None:
    """The program gets the environment and directory given; its output is added to the logs."""
    out, err = tmp_path / "out.log", tmp_path / "err.log"
    out.write_text("earlier\n", encoding="utf-8")
    script = "import os, sys; print(os.environ['KISS_TEST_ONLY']); sys.stderr.write(os.getcwd())"
    child = windows_install.start_detached(
        [sys.executable, "-c", script],
        tmp_path,
        {**os.environ, "KISS_TEST_ONLY": "from-the-test"},
        out,
        err,
    )
    assert child.pid > 0
    assert child.wait(timeout=120) == 0
    assert out.read_text(encoding="utf-8").splitlines() == ["earlier", "from-the-test"]
    assert os.path.samefile(err.read_text(encoding="utf-8").strip(), tmp_path)


@windows_only
def test_listeners_names_the_process_listening_on_a_port() -> None:
    """The listener of a port is found through ``netstat``, and gone once the socket is closed."""
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        assert windows_install.listeners(port) == [os.getpid()]
    assert windows_install.listeners(port) == []


@windows_only
def test_stop_daemon_ends_only_the_kiss_web_of_the_app(
    tmp_path: Path, children: list[subprocess.Popen[bytes]]
) -> None:
    """The listener is ended when it is a kiss-web of the app directory named, not otherwise.

    The app directory has a name outside ASCII, which PowerShell prints
    in the console's code page.  A second listener on the port only
    names kiss-web and that directory in its arguments: it stays.
    """
    app = tmp_path / "Jos\u00e9 app"
    app.mkdir()
    script, other = app / "kiss-web-script.py", tmp_path / "serve.py"
    for path in (script, other):
        path.write_text(_LISTENER, encoding="utf-8")
    port = find_free_port()
    ready, named = tmp_path / "ready", app / "docs" / "kiss-web"
    named.parent.mkdir()
    daemon = _spawn(children, str(script), "127.0.0.1", str(port), str(ready))
    bystander = _spawn(children, str(other), "127.0.0.2", str(port), str(named))
    _wait_for_file(ready, daemon)
    _wait_for_file(named, bystander)
    assert len(windows_install.listeners(port)) == 2
    assert windows_install.stop_daemon(port, app=tmp_path / "other") == []
    assert daemon.poll() is None
    # The listener is the interpreter itself: a venv's python.exe may
    # only be the launcher that started it, so its id is not asked for.
    (pid,) = windows_install.stop_daemon(port, app=app)
    assert not pid_alive(pid)
    daemon.wait(timeout=60)
    assert len(windows_install.listeners(port)) == 1
    assert bystander.poll() is None


@windows_only
def test_add_to_user_path_appends_a_directory_once(tmp_path: Path, scratch_key: str) -> None:
    """A new directory goes to the end of the stored value; one a logon already has is left out."""
    assert sys.platform == "win32"
    winreg = windows_install.registry()

    first, second = tmp_path / "first", tmp_path / "second"
    assert windows_install.add_to_user_path(first, key_name=scratch_key) is True
    assert windows_install.add_to_user_path(first, key_name=scratch_key) is False
    assert windows_install.add_to_user_path(second, key_name=scratch_key) is True
    # On the PATH of every logon, through the machine's own value.
    system32 = Path(os.environ["SystemRoot"]) / "System32"
    assert windows_install.add_to_user_path(system32, key_name=scratch_key) is False
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, scratch_key) as key:
        assert winreg.QueryValueEx(key, "Path") == (f"{first};{second}", winreg.REG_EXPAND_SZ)


@windows_only
def test_find_bash_is_git_bash_not_the_wsl_launcher() -> None:
    """The bash found exists and is not the ``bash.exe`` of Windows, which starts WSL."""
    bash = find_bash()
    assert bash is not None and os.path.isfile(bash)
    system32 = os.path.join(os.environ["SystemRoot"], "System32")
    assert os.path.normcase(os.path.dirname(bash)) != os.path.normcase(system32)


@windows_only
def test_launcher_is_a_start_menu_shortcut(tmp_path: Path) -> None:
    """``install_launcher`` writes the shortcut with the state directory in its arguments."""
    state = tmp_path / "state"
    shortcut = standalone_app.install_launcher(
        system="Windows",
        home=tmp_path,
        state_dir=state,
        exe=Path(sys.executable).with_name("kiss-app.exe"),
    )
    assert shortcut is not None and shortcut == standalone_app.windows_launcher_path(tmp_path)
    assert shortcut.is_file()
    assert (state / f"{standalone_app.brand_slug()}.ico").is_file()
    arguments = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "(New-Object -ComObject WScript.Shell).CreateShortcut($env:KISS_SHORTCUT).Arguments",
        ],
        env={**os.environ, "KISS_SHORTCUT": str(shortcut)},
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    ).stdout.strip()
    assert arguments.endswith(subprocess.list2cmdline(["--home", str(state)]))
    assert standalone_app.uninstall_launcher(home=tmp_path, system="Windows") == shortcut
    assert not shortcut.exists()
    assert standalone_app.uninstall_launcher(home=tmp_path, system="Windows") is None
