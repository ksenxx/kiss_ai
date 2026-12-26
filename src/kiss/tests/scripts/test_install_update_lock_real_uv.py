# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The update lock of the root ``install.sh`` around an installation the real tools make.

``test_install_update_lock.py`` checks the order of the lock's events with
stand-ins for git, curl and uv.  Here the same lock is held around a real
installation: the real ``install.sh --non-interactive`` (the daemon's own
invocation) installs a small project from a checkout that the real git
made, the real uv builds its environment, and bash, perl, tar and the
kernel's ``flock(2)`` are the machine's.  ``PATH`` is a directory of links
to those programs and to nothing else, and ``HOME`` is a folder of the
test, so no run can reach a program, a service or a file of the user.

Nothing reaches the network.  The project has no dependency and its build
backend is in its own tree, so uv needs no download; ``UV_OFFLINE`` makes
uv fail rather than ask for one, and uv finds the CPython it already has
through ``UV_PYTHON_INSTALL_DIR`` (the tests are skipped where it has
none of the installer's range).  The real curl is sent to a proxy on a
loopback port that the test keeps bound and never listens on: its one
request, the cloudflared download, is refused at once.

The first run is held inside the real build: the project's backend
(:data:`GATED_BACKEND`) reports its pid on a named pipe and then waits
for the test's verdict on another, so uv is in the middle of ``uv sync``
while the second run is started.  No wait is a sleep: the test and the
backend wait in ``select`` with a deadline, and a backend whose test is
gone fails its build.

What an offline run cannot do, and the installer reports as a warning
while it carries on: Playwright's Chromium (the project has no
Playwright) and cloudflared are not downloaded, and the remote password
and the Chrome extension, which the real ``kiss`` package writes, are not
set.  ``KISS_SKIP_LAUNCH`` keeps the daemon out of the first two tests.
In the last one the installer starts the project's own ``kiss-web``
(:data:`DAEMON`, a listener on a loopback port of the test) the way it
does on a Linux without a service manager, as a detached process: the
run's ``PATH`` has no ``systemctl``.  That test is skipped elsewhere,
where the installer hands the daemon to launchd or to the logon start of
Windows, which are the user's.  No browser is opened in any test: the
runs have no ``DISPLAY``, so the installer prints the URL instead (the
stand-in suite covers the ``xdg-open`` child).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import psutil
import pytest

from kiss.core.processes import run_process_group
from kiss.tests.scripts.test_install_app_script import TIMEOUT, TINY_PROJECT
from kiss.tests.scripts.test_install_update_lock import (
    ACTIVE_TASKS_SCRIPT,
    REFUSED,
    SCRIPT,
    WHITELISTED_TOOLS,
    _alive,
    _lock_is_free,
    _parent_pid,
)

REAL_TOOLS = (*WHITELISTED_TOOLS, "nohup", "chmod", "id", "cp", "env", "mv", "git", "uv", "curl")
"""Every program a run finds on its ``PATH``: the machine's own, by a link."""

BUILD, FAIL = b"b", b"f"
"""The test's verdicts on a held build: make the wheel, or fail."""

GATED_BACKEND = '''\
import os
import select
import zipfile

WHEEL = "x-1-py3-none-any.whl"
HOLD_SECONDS = 300


def wait_for_verdict(gate):
    """Report this build on the pipe ``building`` of *gate* and wait for the test's verdict.

    Only while the pipe ``verdict`` is there: the build that took the
    verdict removes it, so no later build waits.  The test holds
    ``building`` open; once the test is gone the open fails, and so does
    the build.
    """
    if not os.path.exists(gate + "/verdict"):
        return
    verdict = os.open(gate + "/verdict", os.O_RDWR | os.O_NONBLOCK)
    building = os.open(gate + "/building", os.O_WRONLY | os.O_NONBLOCK)
    os.write(building, b"%d\\n" % os.getpid())
    os.close(building)
    ready, _, _ = select.select([verdict], [], [], HOLD_SECONDS)
    answer = os.read(verdict, 1) if ready else b"no verdict"
    os.close(verdict)
    os.unlink(gate + "/verdict")
    if answer != b"b":
        raise SystemExit("the test asked this build to fail: %r" % answer)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    if os.environ.get("KISS_TEST_GATE"):
        wait_for_verdict(os.environ["KISS_TEST_GATE"])
    with zipfile.ZipFile(os.path.join(wheel_directory, WHEEL), "w") as wheel:
        wheel.writestr("x-1.dist-info/METADATA", "Metadata-Version: 2.1\\nName: x\\nVersion: 1\\n")
        wheel.writestr(
            "x-1.dist-info/WHEEL",
            "Wheel-Version: 1.0\\nGenerator: test\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n",
        )
        wheel.writestr("x-1.dist-info/RECORD", "")
        wheel.writestr(
            "x-1.dist-info/entry_points.txt", "[console_scripts]\\nkiss-web = kiss.web:serve\\n"
        )
        wheel.writestr("x.pth", os.path.abspath("src") + "\\n")
    return WHEEL


build_wheel = build_editable
'''
"""The project's build backend (PEP 517/660), in its own tree.

Its wheel puts the project's ``src`` on the path and names the project's
``kiss-web``.  In a run that has ``KISS_TEST_GATE`` it first waits for
the test's verdict (see ``wait_for_verdict``), at most five minutes: an
installer runs in a session of its own and outlives a pytest that is
killed.
"""

DAEMON = '''\
import json
import os
import select
import socket

from kiss.core.config import kiss_home

LIFE_SECONDS = 300


def write_json(name, record):
    path = os.path.join(kiss_home(), name)
    with open(path + ".new", "w") as out:
        json.dump(record, out, indent=2)
    os.replace(path + ".new", path)


def serve():
    """Listen on the loopback port ``KISS_WEB_PORT`` while the test holds the lifeline.

    The endpoint file, which the installer waits for, is written last.
    The daemon ends once the test has closed the pipe ``lifeline`` of the
    gate, or when nobody has connected for five minutes.
    """
    port = int(os.environ["KISS_WEB_PORT"])
    lifeline = os.open(os.environ["KISS_TEST_GATE"] + "/lifeline", os.O_RDONLY | os.O_NONBLOCK)
    listener = socket.create_server(("127.0.0.1", port), reuse_port=True)
    write_json("remote-url.json", {"loopback": "http://127.0.0.1:%d" % port})
    write_json("sorcar-local.json", {"pid": os.getpid(), "port": port})
    while True:
        ready, _, _ = select.select([lifeline, listener], [], [], LIFE_SECONDS)
        if listener not in ready:
            return
        listener.accept()[0].close()
'''
"""The project's ``kiss-web``, the daemon a complete run of the installer leaves running."""

CONFIG = 'import os\n\n\ndef kiss_home():\n    return os.path.expanduser("~/.kiss")\n'
"""The project's ``kiss.core.config``: the installer asks it where the daemon's files go."""

BUILD_SYSTEM = (
    '[build-system]\nrequires = []\nbuild-backend = "kiss.gated_backend"\nbackend-path = ["src"]\n'
)
"""Names :data:`GATED_BACKEND`, under ``src/kiss`` so that the installer copies it into the app."""


class RealInstall:
    """A checkout of a small project, a home of its own, and the installers a test runs there."""

    def __init__(self, root: Path) -> None:
        """Lay out the checkout, the home, the ``PATH`` and the gate under *root*.

        Skips the test where a program of :data:`REAL_TOOLS` is missing or
        uv has no CPython of the installer's range on this machine.
        """
        self.root = root
        self.home = root / "home"
        self.home.mkdir()
        self.lock_file = self.home / ".kiss" / ".update.lock"
        self.app = self.home / ".kiss" / "kiss"
        self.started: list[subprocess.Popen[str]] = []
        tools = root / "tools"
        tools.mkdir()
        for name in REAL_TOOLS:
            real = shutil.which(name)
            if real is None:
                pytest.skip(f"{name} is not installed")
            os.symlink(real, tools / name)
        pythons = subprocess.run(
            ["uv", "python", "dir"],
            capture_output=True,
            text=True,
            check=True,
            timeout=TIMEOUT,
        ).stdout.strip()
        # Bound and never listening: a connection to it is refused.
        self.proxy = socket.socket()
        self.proxy.bind(("127.0.0.1", 0))
        # The daemon's port, kept by the test: the daemon binds it as well.
        self.port = socket.socket()
        self.port.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        self.port.bind(("127.0.0.1", 0))
        self.daemon: int | None = None
        self.env = {
            "PATH": str(tools),
            "HOME": str(self.home),
            "LANG": "C",
            "UV_OFFLINE": "1",
            "UV_PYTHON_INSTALL_DIR": pythons,
            "ALL_PROXY": f"http://127.0.0.1:{self.proxy.getsockname()[1]}",
            "KISS_HEARTBEAT_INTERVAL": "600",
            "KISS_SKIP_LAUNCH": "1",
            "KISS_WEB_PORT": str(self.port.getsockname()[1]),
        }
        self.gate = root / "gate"
        self.gate.mkdir()
        for pipe in ("building", "verdict", "lifeline"):
            os.mkfifo(self.gate / pipe)
        # Both ends, so the pipe is readable only when a build has reported.
        self.building = os.open(self.gate / "building", os.O_RDWR | os.O_NONBLOCK)
        # The write end the daemon's life hangs on.
        self.lifeline = os.open(self.gate / "lifeline", os.O_RDWR | os.O_NONBLOCK)
        try:
            self._skip_without_python()
            self._make_checkout()
        except BaseException:
            self.end()
            raise

    def _skip_without_python(self) -> None:
        """Skip the test where uv finds no CPython of the installer's range without the network."""
        python_range = re.search(r'^APP_PYTHON_RANGE="(.+)"$', SCRIPT.read_text(), re.MULTILINE)
        assert python_range, "install.sh names no APP_PYTHON_RANGE"
        found = subprocess.run(
            ["uv", "python", "find", "--no-project", python_range[1]],
            capture_output=True,
            env=self.env,
            cwd=self.root,
            timeout=TIMEOUT,
        )
        if found.returncode != 0:
            pytest.skip(f"uv has no CPython {python_range[1]} on this machine")

    def _make_checkout(self) -> None:
        """Commit the small project, with the real ``install.sh``, into a git checkout."""
        self.project = self.root / "project"
        files = {
            "pyproject.toml": TINY_PROJECT + BUILD_SYSTEM,
            "src/kiss/__init__.py": "",
            "src/kiss/gated_backend.py": GATED_BACKEND,
            "src/kiss/web.py": DAEMON,
            "src/kiss/core/__init__.py": "",
            "src/kiss/core/config.py": CONFIG,
            "src/kiss/webapp/media/index.html": "<html></html>\n",
        }
        for rel, text in files.items():
            path = self.project / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        (self.project / "scripts").mkdir()
        shutil.copy(SCRIPT, self.project / "install.sh")
        shutil.copy(ACTIVE_TASKS_SCRIPT, self.project / "scripts" / ACTIVE_TASKS_SCRIPT.name)
        identity = ["-c", "user.name=x", "-c", "user.email=x@x", "-c", "commit.gpgsign=false"]
        for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "x"]):
            subprocess.run(
                ["git", "-C", str(self.project), *identity, *args],
                check=True,
                capture_output=True,
                env=self.env,
                timeout=TIMEOUT,
            )

    def start(self, **changes: str) -> subprocess.Popen[str]:
        """Start an installer whose build waits for :meth:`give_verdict`.

        *changes* are variables of its environment that differ from the other runs'.
        """
        proc = subprocess.Popen(
            ["bash", str(self.project / "install.sh"), "--non-interactive"],
            cwd=self.root,
            env={**self.env, "KISS_TEST_GATE": str(self.gate), **changes},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.started.append(proc)
        return proc

    def run(self) -> subprocess.CompletedProcess[str]:
        """Run an installer, whose build does not wait, to its end."""
        return run_process_group(
            ["bash", str(self.project / "install.sh"), "--non-interactive"],
            TIMEOUT,
            env=self.env,
            cwd=str(self.root),
        )

    def build_under_way(self) -> int:
        """Wait until the real uv runs the project's build, and return the backend's pid."""
        ready, _, _ = select.select([self.building], [], [], TIMEOUT)
        assert ready, "uv did not start the build"
        return int(os.read(self.building, 32))

    def builds_reported(self) -> bool:
        """Whether a build has reported itself since the last :meth:`build_under_way`."""
        return bool(select.select([self.building], [], [], 0)[0])

    def give_verdict(self, verdict: bytes) -> None:
        """Let the build that :meth:`build_under_way` returned for go on: *verdict* says how."""
        pipe = os.open(self.gate / "verdict", os.O_WRONLY | os.O_NONBLOCK)
        try:
            os.write(pipe, verdict)
        finally:
            os.close(pipe)

    def lock_pid(self) -> int:
        """The pid the lock file names."""
        return int(self.lock_file.read_text())

    def daemon_pid(self) -> int:
        """The pid of the ``kiss-web`` an installer left running; :meth:`end` waits for its end."""
        pid = int(json.loads((self.home / ".kiss" / "sorcar-local.json").read_text())["pid"])
        self.daemon = os.pidfd_open(pid)
        return pid

    def home_state(self) -> dict[str, tuple[int, int]]:
        """Size and modification time of everything in the home but the install log.

        The log is left out: the lines uv wrote right before the build
        reach it through the installer's ``tee``, in its own time.
        """
        state = {}
        for folder, names, files in os.walk(self.home):
            for name in (*names, *files):
                path = Path(folder, name)
                status = path.lstat()
                state[str(path.relative_to(self.home))] = (status.st_size, status.st_mtime_ns)
        del state[".kiss/install.log"]
        return state

    def end(self) -> None:
        """Kill every installer that is still running, with all it started, and close the gate.

        Every step is taken whatever the one before it did, so a test
        that failed at any moment leaves no process, pipe or socket.
        """
        with contextlib.ExitStack() as steps:  # taken from the last line up
            steps.callback(self.port.close)
            steps.callback(self.proxy.close)
            steps.callback(self._end_daemon)
            # The daemon ends when the lifeline closes.
            steps.callback(os.close, self.lifeline)
            steps.callback(os.close, self.building)
            for proc in self.started:
                steps.callback(_end_installer, proc)

    def _end_daemon(self) -> None:
        """Wait for the end of the daemon whose lifeline closed, and kill one that stays."""
        if self.daemon is None:
            return
        try:
            if not select.select([self.daemon], [], [], TIMEOUT)[0]:
                signal.pidfd_send_signal(self.daemon, signal.SIGKILL)
        finally:
            os.close(self.daemon)


def _end_installer(proc: subprocess.Popen[str]) -> None:
    """Kill the installer *proc*, if it still runs, with every process that descends from it.

    The run that does the work is a child of *proc* in a session of its
    own, with uv, the build and the log's ``tee`` below it.  They are
    found through their parents while *proc* is this process's unreaped
    child, whether or not the lock file names the run yet, and psutil
    signals a process only while it is the one that was found.
    """
    if proc.poll() is None:
        with contextlib.suppress(psutil.NoSuchProcess):
            for process in psutil.Process(proc.pid).children(recursive=True):
                with contextlib.suppress(psutil.NoSuchProcess):
                    process.kill()
        proc.kill()
    proc.communicate(timeout=TIMEOUT)


@pytest.fixture
def install(tmp_path: Path) -> Iterator[RealInstall]:
    """A :class:`RealInstall` under the test's folder; nothing it started outlives the test."""
    real = RealInstall(tmp_path)
    try:
        yield real
    finally:
        real.end()


def test_a_second_run_is_refused_during_the_real_build_and_the_lock_goes_with_the_run(
    install: RealInstall,
) -> None:
    """While the real uv builds for one run, a second run is refused and changes nothing.

    When the first run has ended well, the lock is free and the next run
    installs.
    """
    first = install.start()
    backend = install.build_under_way()
    assert not _lock_is_free(install.lock_file), "lock not held while uv builds"
    holder = install.lock_pid()
    assert _alive(holder), "the lock names a dead pid"
    # The lock is owned by the re-exec'd (setsid) bash that does the work,
    # and the build is one of its session.
    assert _parent_pid(holder) == first.pid
    assert os.getsid(backend) == holder
    log = install.home / ".kiss" / "install.log"
    before = install.home_state()

    second = install.run()
    assert second.returncode == 1, second.stdout + second.stderr
    assert second.stdout + second.stderr == f"{REFUSED}{holder}); exiting.\n"
    assert install.home_state() == before, "the refused run changed the home"
    assert log.read_text().count("App Install ===") == 1, "the refused run wrote to the log"
    assert not _lock_is_free(install.lock_file), "the loser released the winner's lock"
    assert install.lock_pid() == holder
    assert first.poll() is None and _alive(backend), "the first run did not stay in its build"

    install.give_verdict(BUILD)
    out, _ = first.communicate(timeout=TIMEOUT)
    assert first.returncode == 0, out
    assert "=== App install complete ===" in out
    assert not install.builds_reported(), "a second build started under the lock"
    assert (install.app / ".venv" / "bin" / "python").exists(), out
    assert (install.app / "src" / "kiss" / "__init__.pyc").exists(), out
    assert _lock_is_free(install.lock_file), "lock survived the end of the install"

    third = install.run()
    assert third.returncode == 0, third.stdout + third.stderr
    assert REFUSED not in third.stdout + third.stderr
    assert "=== App install complete ===" in third.stdout
    assert _lock_is_free(install.lock_file)


def test_a_real_build_that_fails_releases_the_lock_for_the_next_run(install: RealInstall) -> None:
    """A run whose ``uv sync`` fails in the project's build ends with the lock free."""
    first = install.start()
    install.build_under_way()
    assert not _lock_is_free(install.lock_file), "lock not held while uv builds"
    install.give_verdict(FAIL)
    out, _ = first.communicate(timeout=TIMEOUT)
    assert first.returncode == 1, out
    assert "the test asked this build to fail" in out
    assert f"ERROR: uv sync failed in {install.app}" in out
    assert _lock_is_free(install.lock_file), "lock survived a failed build"

    following = install.run()
    assert following.returncode == 0, following.stdout + following.stderr
    assert REFUSED not in following.stdout + following.stderr
    assert "=== App install complete ===" in following.stdout
    assert _lock_is_free(install.lock_file)


def test_the_daemon_a_run_leaves_running_does_not_keep_the_lock(install: RealInstall) -> None:
    """The ``kiss-web`` a complete run starts lives on without the lock: the next run installs."""
    if sys.platform != "linux":
        pytest.skip("only on Linux does the installer start kiss-web itself, as a detached process")
    first = install.start(KISS_SKIP_LAUNCH="")
    install.build_under_way()
    assert not _lock_is_free(install.lock_file), "lock not held while uv builds"
    install.give_verdict(BUILD)
    out, _ = first.communicate(timeout=TIMEOUT)
    assert first.returncode == 0, out
    assert "=== App install complete ===" in out
    assert "Starting kiss-web as a detached background process" in out
    port = install.env["KISS_WEB_PORT"]
    assert re.search(rf"kiss-web is up \(\d+s\): http://localhost:{port}\n", out), out
    daemon = install.daemon_pid()
    assert _alive(daemon), "the daemon the installer started is gone"
    assert _lock_is_free(install.lock_file), "the running daemon kept the update lock"

    # And a new update may start right away.
    again = install.run()
    assert again.returncode == 0, again.stdout + again.stderr
    assert REFUSED not in again.stdout + again.stderr
    assert _alive(daemon)
