# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the ``kiss-runtime-setup`` block of ``install.sh``.

That block holds the installer's runtime helpers: uv, ``~/.local/bin``
on PATH, cloudflared, and the kiss-web daemon registered as the user's
service from the installed app directory and (re)started only when that
is safe.

Every test extracts the block verbatim from ``install.sh`` (between
``# BEGIN: kiss-runtime-setup`` and the matching END marker) and runs it
under a real bash with a sandboxed ``$HOME`` and a PATH made of stub
executables (``uv``, ``curl``, ``systemctl``, ``launchctl``, ``lsof``,
``fuser``, ``sudo``, ``uname``, ``cygpath``, ``powershell``) that record
their calls, plus symlinks to the real coreutils.  A ``uname`` stub that
reports Git Bash's ``MINGW64_NT-...`` runs the block's Windows branches.
The "daemon" started by the service stubs is a real process that writes
the endpoint file and listens on a port, exactly as kiss-web does, so the
block's "is it up" logic is exercised for real.  The active-task probe
talks to a real fake daemon over ``wss://``
(``kiss.tests.local_ws.fake_daemon``).

"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import textwrap
import threading
import time
from collections.abc import Awaitable, Callable
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from websockets.asyncio.server import ServerConnection

from kiss.core.processes import run_process_group
from kiss.tests.conftest import find_free_port, posix_only
from kiss.tests.local_ws import fake_daemon
from kiss.tests.test_install_open_webapp import install_sh_block

pytestmark = posix_only("runs the runtime-setup block of install.sh under bash")

REPO = Path(__file__).resolve().parents[3]
INSTALL = REPO / "install.sh"
# What ``uname -s`` prints in Git Bash on Windows.
_GIT_BASH = "MINGW64_NT-10.0-26100"
# ``cygpath -u -f -``: the Windows paths on stdin, as Git Bash spells them.
_CYGPATH_STUB = r"""
[ "$*" = "-u -f -" ] || exit 2
sed -e 's|\\|/|g' -e 's|^C:|/c|'
"""
# Real utilities the block needs; everything else on PATH is a stub.
_TOOLS = (
    "bash",
    "sh",
    "cat",
    "sleep",
    "ps",
    "id",
    "uname",
    "tr",
    "sed",
    "grep",
    "tail",
    "head",
    "mkdir",
    "mv",
    "rm",
    "chmod",
    "dirname",
    "nohup",
    "perl",
    "tar",
    "env",
    "sort",
    "touch",
    "gzip",
    "true",
    "false",
    "find",
    "mktemp",
)
# Host settings that change what the block does; a run never inherits them
# (nor any ``KISS_*`` / ``_KISS_*`` knob, nor a proxy setting: the downloads
# the tests serve are on loopback): a test that wants one sets it.
_HOST_SETTINGS = (
    "WGETRC", "CURL_HOME", "XDG_CONFIG_HOME", "BASH_ENV", "ENV",
    "VSCODE_IPC_HOOK_CLI", "VSCODE_GIT_IPC_HANDLE", "TERM_PROGRAM",
)


def _inherited(name: str) -> bool:
    """Whether a run of the block inherits the test's environment variable *name*."""
    return not (
        name.startswith(("KISS_", "_KISS_"))
        or name in _HOST_SETTINGS
        or name.lower().endswith("_proxy")
    )


def _runtime_block() -> str:
    """Return the verbatim ``kiss-runtime-setup`` block of ``install.sh``.

    Preceded by the ``kiss-install-problems`` block (``warn``, ``fail``,
    ``record_problem``), which the runtime block's restart logic calls.
    """
    return install_sh_block("kiss-install-problems") + install_sh_block("kiss-runtime-setup")


class Sandbox:
    """A fake ``$HOME``, a stub PATH and a bash runner for the block."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path
        self.home = tmp_path / "home"
        self.home.mkdir()
        self.stubs = tmp_path / "stubs"
        self.stubs.mkdir()
        self.tools = tmp_path / "tools"
        self.tools.mkdir()
        for tool in _TOOLS:
            real = shutil.which(tool)
            if real:
                (self.tools / tool).symlink_to(real)
        self.calls = tmp_path / "calls.log"
        # A stand-in daemon runs only while this file exists (see project()).
        self.keepalive = tmp_path / "daemon.keepalive"
        self.keepalive.touch()
        # Each stand-in daemon holds a shared lock on this file while it runs.
        self.daemons_lock = tmp_path / "daemons.lock"
        self.port = find_free_port()
        self.workdir = tmp_path / "work"
        self.workdir.mkdir()

    def stop_daemons(self, timeout: float = 10) -> None:
        """Remove the keepalive file and wait until every stand-in daemon has exited.

        A daemon exits within 0.1 s of the removal (2.5 s when it is
        stopping slowly), also while it backs off from a busy port; the
        exclusive lock on :attr:`daemons_lock` is granted once none holds
        its shared one, which the kernel drops when the process ends.
        """
        import fcntl  # POSIX-only: a module-level import breaks collection on Windows

        self.keepalive.unlink()
        deadline = time.monotonic() + timeout
        with open(self.daemons_lock, "a") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return
                except BlockingIOError:
                    assert time.monotonic() < deadline, "a stand-in daemon outlived its test"
                    time.sleep(0.05)

    def stub(self, name: str, body: str, log: bool = True) -> Path:
        """Install an executable bash stub; with *log* it records its argv in ``calls``."""
        path = self.stubs / name
        logline = f'echo "{name} $*" >> {shlex.quote(str(self.calls))}\n' if log else ""
        path.write_text("#!/bin/bash\n" + logline + textwrap.dedent(body), encoding="utf-8")
        path.chmod(0o755)
        return path

    def uname(self, system: str, machine: str = "x86_64") -> None:
        """Pin what ``uname -s`` / ``uname -m`` report (never the real host's)."""
        self.stub("uname", f"case $1 in -s) echo {system};; -m) echo {machine};; esac\n", log=False)

    def logged_calls(self) -> list[str]:
        if not self.calls.exists():
            return []
        return self.calls.read_text(encoding="utf-8").splitlines()

    def project(self, name: str = "kiss", venv: bool = True) -> Path:
        """Create an installed app directory ``~/.kiss/<name>`` (``$APP_DIR``).

        With *venv*, ``.venv/bin/python`` is the test's own interpreter
        (it imports ``kiss``) and ``.venv/bin/kiss-web`` is a stand-in
        daemon: it records its working directory, listens on
        ``$KISS_WEB_PORT`` and then writes the endpoint file (with its
        pid) under its home, by rename as the real one does.  It runs
        while the sandbox's keepalive file exists, which the fixture
        removes at the end of the test (:meth:`stop_daemons`).  Like the real daemon
        (``RemoteAccessServer._bind_listeners``) it retries a bind the
        port is still held for: a daemon a second install has just sent
        SIGTERM may not have died yet; one started while
        ``$home/kiss-web.slow-stop`` exists takes 2.5 s to die of SIGTERM,
        as on a loaded machine.  Like the real daemon it does not leave
        SIGHUP ignored (a hangup stops it) and its command line names
        the ``kiss-web`` launcher.
        """
        project = self.home / ".kiss" / name
        (project / "src" / "kiss").mkdir(parents=True)
        (project / "pyproject.toml").write_text("[project]\nname='kiss'\n", encoding="utf-8")
        (project / "src" / "kiss" / "a.py").write_text("x = 1\n", encoding="utf-8")
        if venv:
            bin_dir = project / ".venv" / "bin"
            bin_dir.mkdir(parents=True)
            python = bin_dir / "python"
            python.write_text(
                f'#!/bin/bash\nexec {shlex.quote(sys.executable)} "$@"\n', encoding="utf-8",
            )
            python.chmod(0o755)
            daemon = bin_dir / "kiss-web"
            daemon.write_text(
                textwrap.dedent(
                    f"""\
                    #!/bin/bash
                    home="${{KISS_HOME:-$HOME/.kiss}}"
                    mkdir -p "$home"
                    echo "$PWD" > "$home/kiss-web.cwd"
                    exec "$(dirname "$0")/python" -c 'import errno, fcntl, json, os, signal
                    import socket, sys, time
                    lifetime = open(sys.argv[5], "a")
                    fcntl.flock(lifetime, fcntl.LOCK_SH)
                    def stay(seconds):
                        end = time.monotonic() + seconds
                        while os.path.exists(sys.argv[4]):
                            if time.monotonic() >= end:
                                return
                            time.sleep(0.05)
                        sys.exit(0)
                    def stop_slowly(signum, frame):
                        time.sleep(2.5)
                        os._exit(0)
                    signal.signal(signal.SIGHUP, signal.SIG_DFL)
                    if os.path.exists(sys.argv[3]):
                        signal.signal(signal.SIGTERM, stop_slowly)
                    if not os.path.exists(sys.argv[4]):
                        sys.exit(0)
                    s = socket.socket()
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    for delay in (0.5, 1.0, 2.0, 4.0, 8.0, 0):
                        try:
                            s.bind(("127.0.0.1", int(os.environ["KISS_WEB_PORT"])))
                            break
                        except OSError as exc:
                            if exc.errno != errno.EADDRINUSE or not delay:
                                raise
                            stay(delay)
                    s.listen()
                    stay(0)
                    endpoint = {{"url": "wss://127.0.0.1:1/", "token": "t", "pid": os.getpid()}}
                    with open(sys.argv[2] + ".tmp", "w") as f:
                        json.dump(endpoint, f, indent=2)
                    os.replace(sys.argv[2] + ".tmp", sys.argv[2])
                    deadline = time.monotonic() + 120
                    while os.path.exists(sys.argv[4]) and time.monotonic() < deadline:
                        time.sleep(0.1)' "$0" "$home/sorcar-local.json" "$home/kiss-web.slow-stop" \
                        {shlex.quote(str(self.keepalive))} {shlex.quote(str(self.daemons_lock))}
                    """
                ),
                encoding="utf-8",
            )
            daemon.chmod(0o755)
        return project

    def run(
        self,
        commands: str,
        env: dict[str, str] | None = None,
        timeout: float = 120,
        terminal: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        """Run *commands* after the block, under bash, in the sandbox.

        With *terminal* the bash is the session leader of a new
        pseudo-terminal, which closes when the commands end.

        The block waits ``KISS_WEB_START_TIMEOUT`` seconds for the
        stand-in daemon to bind its port; 60 by default here because
        that daemon is a bash script that starts a Python interpreter,
        and on a machine running the whole suite it has missed a 20 s
        wait (tests that expect the wait to expire set a shorter one).
        The subprocess *timeout* stays above it; at the timeout the
        bash is killed with its whole process group.  The environment
        is the test's own minus the host settings the block reads
        (:func:`_inherited`), plus *env*.
        """
        script = (
            "set -eo pipefail\n"
            f"export HOME={shlex.quote(str(self.home))}\n"
            f"export PATH={shlex.quote(f'{self.stubs}:{self.tools}')}\n"
            f"PROJECT_DIR={shlex.quote(str(REPO))}\n"
            f"export KISS_WEB_PORT={self.port}\n"
            + _runtime_block()
            + "\n"
            + textwrap.dedent(commands)
        )
        full_env = {k: v for k, v in os.environ.items() if _inherited(k)}
        full_env.update(SHELL="/bin/bash", KISS_WEB_START_TIMEOUT="60")
        full_env.update(env or {})
        argv = ["bash", "-c", script]
        if terminal:
            argv = [sys.executable, "-c", "import pty, sys; pty.spawn(sys.argv[1:])", *argv]
        return run_process_group(argv, timeout, env=full_env)


@pytest.fixture
def sandbox(tmp_path: Path):
    box = Sandbox(tmp_path)
    try:
        yield box
    finally:
        box.stop_daemons()


def _wait_port(port: int, timeout: float = 10) -> bool:
    """Return whether a connect to *port* succeeds within *timeout* seconds.

    Each connect is bounded too: a listener whose accept queue is full
    leaves a connect hanging.
    """
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        with socket.socket() as s:
            s.settimeout(min(0.5, remaining))
            try:
                s.connect(("127.0.0.1", port))
                return True
            except OSError:  # refused, or timed out
                pass
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    return False


# --------------------------------------------------------------------------
# fetch
# --------------------------------------------------------------------------


@pytest.mark.parametrize("tool", ["curl", "wget"])
def test_fetch_downloads_with_curl_or_with_wget(sandbox: Sandbox, tool: str) -> None:
    """The real tool and a real web server: to stdout, into a file, and a 404 fails.

    Ubuntu's desktop ships wget and no curl.  The wget half needs wget
    installed, which a Mac has not: it is skipped there.
    """
    real = shutil.which(tool)
    if real is None:
        pytest.skip(f"{tool} is not installed")
    (sandbox.tools / tool).symlink_to(real)
    served = sandbox.root / "served"
    served.mkdir()
    (served / "file.txt").write_text("payload\n")
    # A client that stalls mid-request is dropped after 10 s, and the accept
    # has a deadline: a connection select announced may be gone by then.
    bounded = type("Bounded", (SimpleHTTPRequestHandler,), {"timeout": 10})
    handler = partial(bounded, directory=str(served))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        server.socket.settimeout(0.5)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            res = sandbox.run(
                f'fetch {url}/file.txt; fetch {url}/file.txt "$HOME/saved"; cat "$HOME/saved"; '
                f'fetch {url}/missing 2>/dev/null || echo "rc=$?"'
            )
        finally:
            server.shutdown()
            thread.join(10)
    assert not thread.is_alive(), "the fetch server's serving loop did not stop"
    failed = {"curl": "rc=22", "wget": "rc=8"}[tool]
    assert res.stdout == f"payload\npayload\n{failed}\n", res.stdout + res.stderr


# --------------------------------------------------------------------------
# ensure_uv
# --------------------------------------------------------------------------


def test_ensure_uv_prefers_the_uv_on_path(sandbox: Sandbox) -> None:
    uv = sandbox.stub("uv", "")
    res = sandbox.run("ensure_uv")
    assert res.stdout.strip() == str(uv)
    assert "Installing uv" not in res.stderr


def test_ensure_uv_finds_the_local_bin_copy(sandbox: Sandbox) -> None:
    local = sandbox.home / ".local" / "bin" / "uv"
    local.parent.mkdir(parents=True)
    local.write_text("#!/bin/bash\n", encoding="utf-8")
    local.chmod(0o755)
    res = sandbox.run("ensure_uv")
    assert res.stdout.strip() == str(local)


@pytest.mark.parametrize(
    "downloads", ["", "cpython-3.15.2-linux-x86_64-gnu    <download available>"],
)
def test_ensure_uv_takes_only_a_uv_that_has_a_python_of_the_range(
    sandbox: Sandbox, downloads: str
) -> None:
    """A uv released before the first CPython of ``APP_PYTHON_RANGE`` cannot build the venv.

    The stand-in uv finds no installed Python of the range.  One that
    lists a download of it is asked to read the checkout's lock file and
    taken; one that lists none (as uv 0.12.19 does for CPython 3.15) is
    passed over, and the installer puts the current uv into
    ``~/.local/bin``.
    """
    old = sandbox.stub(
        "uv",
        f"""
        case "$*" in
            "python find "*) exit 2 ;;
            "python list "*) printf '%s' {downloads!r} ;;
        esac
        """,
    )
    installer = sandbox.root / "installer.sh"
    installer.write_text(
        'mkdir -p "$HOME/.local/bin"\n'
        'printf "#!/bin/bash\\n" > "$HOME/.local/bin/uv"\n'
        'chmod 755 "$HOME/.local/bin/uv"\n',
        encoding="utf-8",
    )
    sandbox.stub("curl", f"cat {str(installer)!r}\n", log=False)
    lines = sandbox.run('echo "$APP_PYTHON_RANGE"').stdout.strip()
    assert lines
    res = sandbox.run("ensure_uv")
    taken = old if downloads else sandbox.home / ".local/bin/uv"
    assert res.stdout.strip() == str(taken), res.stdout + res.stderr
    assert ("Installing uv" in res.stderr) == (not downloads)
    assert sandbox.logged_calls() == [
        f"uv python find --no-project {lines}",
        f"uv python list --only-downloads {lines}",
        *([f"uv export --frozen --directory {REPO}"] if downloads else []),
    ]


@pytest.fixture(scope="module")
def old_uv(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The real uv 0.5.0 (November 2024), from astral's installer of that release.

    uv 0.5.18 and older do not read a lock file whose project has a
    dynamic version, as this repository's.  uv does not downgrade itself,
    so the release is downloaded: once for this module, into a directory
    of the run's own (``UV_UNMANAGED_INSTALL``: no receipt, no PATH edit).
    A test that asks for it is skipped where that fails (no network, no
    curl) or takes more than ten minutes.
    """
    directory = tmp_path_factory.mktemp("old-uv")
    download = (
        "set -o pipefail; curl --connect-timeout 30 --max-time 300 -LsSf "
        "https://astral.sh/uv/0.5.0/install.sh | sh"
    )
    env = {**os.environ, "UV_UNMANAGED_INSTALL": str(directory)}
    try:
        done = run_process_group(["bash", "-c", download], 600, env=env)
    except subprocess.TimeoutExpired:
        pytest.skip("uv 0.5.0 could not be downloaded in ten minutes")
    if done.returncode != 0:
        pytest.skip(f"uv 0.5.0 could not be downloaded: {done.stderr.strip()}")
    return directory / "uv"


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_ensure_uv_passes_over_a_uv_that_cannot_read_the_lock_file(
    sandbox: Sandbox, old_uv: Path
) -> None:
    """A uv that has a Python of the range but cannot read ``uv.lock`` builds no environment.

    Both uvs are real.  uv 0.5.0 is the first on PATH.  It finds the
    CPython of the range that the PATH holds, as it finds one that a newer
    uv has installed (all uvs keep theirs in one directory), and fails on
    the lock file of this checkout, whose project has a dynamic version.
    This machine's uv, in ``~/.cargo/bin``, reads the lock file and is
    taken: nothing is installed.  The caller's shell names a project of
    its own (``UV_PROJECT``, which uv takes over ``--directory``) and asks
    for ``--locked`` runs of it without its sources (``UV_LOCKED`` and
    ``UV_NO_SOURCES``, either of which uv refuses beside ``--frozen``):
    the lock file read is this checkout's, without any of them.
    A checkout without a lock file has none to read: there the first uv
    that has a Python is taken.
    """
    machines_uv = shutil.which("uv")
    assert machines_uv is not None
    newer = sandbox.home / ".cargo" / "bin" / "uv"
    newer.parent.mkdir(parents=True)
    newer.symlink_to(machines_uv)
    old = sandbox.stubs / "uv"
    old.symlink_to(old_uv)
    (sandbox.tools / "python3").symlink_to(Path(sys.executable).resolve())
    res = sandbox.run(
        f"""
        cd "$HOME"
        uv_has_app_python {str(old)!r} && echo "the old uv has a Python of the range"
        ensure_uv
        PROJECT_DIR="$HOME"
        ensure_uv
        """,
        env={"UV_LOCKED": "1", "UV_NO_SOURCES": "1", "UV_PROJECT": "/nowhere"},
    )
    assert res.stdout.splitlines() == [
        "the old uv has a Python of the range", str(newer), str(old),
    ], res.stdout + res.stderr
    assert "Installing uv" not in res.stderr


def test_ensure_uv_installs_with_the_official_installer(sandbox: Sandbox) -> None:
    """``curl … | sh`` runs the installer; its PATH edits are turned off."""
    installer = sandbox.root / "installer.sh"
    env_file = sandbox.root / "installer.env"
    installer.write_text(
        textwrap.dedent(
            f"""\
            mkdir -p "$HOME/.local/bin"
            printf '#!/bin/bash\\n' > "$HOME/.local/bin/uv"
            chmod 755 "$HOME/.local/bin/uv"
            echo "modify_path=${{UV_NO_MODIFY_PATH:-unset}}" > {str(env_file)!r}
            """
        ),
        encoding="utf-8",
    )
    sandbox.stub("curl", f"cat {str(installer)!r}\n")
    res = sandbox.run("ensure_uv")
    assert res.stdout.strip() == str(sandbox.home / ".local/bin/uv")
    assert "Installing uv" in res.stderr
    assert "curl -LsSf https://astral.sh/uv/install.sh" in sandbox.logged_calls()[0]
    assert (sandbox.root / "installer.env").read_text() == "modify_path=1\n"


@pytest.mark.parametrize("users_rc", [None, ".wgetrc", "my.wgetrc"])
def test_ensure_uv_keeps_the_wget_of_uvs_installer_quiet(
    sandbox: Sandbox, users_rc: str | None
) -> None:
    """Without curl, uv's installer downloads uv with a bare ``wget``.

    That wget prints a line of progress for every 50 KB, hundreds of
    lines in the install's output, so it runs with a wgetrc that says
    ``verbose = off`` after the user's own settings (a proxy, say):
    those of ``~/.wgetrc``, or of the file ``$WGETRC`` names.  The
    stand-in installer downloads as uv's does; the stand-in wget
    records the wgetrc it was given.
    """
    env = {}
    users_settings = ""
    if users_rc:
        users_settings = "https_proxy = http://proxy:3128/"  # no newline at its end
        (sandbox.home / users_rc).write_text(users_settings, encoding="utf-8")
    if users_rc == "my.wgetrc":
        env["WGETRC"] = str(sandbox.home / users_rc)
    installer = sandbox.root / "installer.sh"
    installer.write_text(
        'wget https://releases.astral.sh/uv.tar.gz -O "$HOME/uv.tar.gz"\n'
        'mkdir -p "$HOME/.local/bin"\n'
        'printf "#!/bin/bash\\n" > "$HOME/.local/bin/uv"\n'
        'chmod 755 "$HOME/.local/bin/uv"\n',
        encoding="utf-8",
    )
    seen = sandbox.root / "wgetrc.seen"
    sandbox.stub(
        "wget",
        f"""
        case "$1" in
            -q) cat {str(installer)!r} ;;
            *) {{ echo "$WGETRC"; cat "$WGETRC"; }} > {str(seen)!r} ;;
        esac
        """,
    )
    res = sandbox.run("ensure_uv", env=env)
    assert res.stdout.strip() == str(sandbox.home / ".local/bin/uv"), res.stdout + res.stderr
    assert sandbox.logged_calls()[0] == "wget -q -O - https://astral.sh/uv/install.sh"
    given, settings = seen.read_text(encoding="utf-8").split("\n", 1)
    assert settings == users_settings + "\nverbose = off\n"
    assert not Path(given).exists(), "the wgetrc of the install was left behind"


def test_ensure_uv_fails_when_the_download_fails(sandbox: Sandbox) -> None:
    sandbox.stub("curl", "exit 22\n")
    res = sandbox.run('ensure_uv || echo "rc=$?"')
    assert res.stdout == "rc=1\n"
    assert not (sandbox.home / ".local/bin/uv").exists()


def test_ensure_uv_fails_when_the_installer_leaves_no_binary(sandbox: Sandbox) -> None:
    sandbox.stub("curl", "echo 'true'\n")
    res = sandbox.run('ensure_uv || echo "rc=$?"')
    assert res.stdout == "rc=1\n"


def test_ensure_uv_on_windows_runs_the_powershell_installer(sandbox: Sandbox) -> None:
    """Git Bash gets astral's PowerShell installer; no uv after it is a failure."""
    sandbox.uname(_GIT_BASH)
    sandbox.stub(
        "powershell", f'echo "UV_NO_MODIFY_PATH=$UV_NO_MODIFY_PATH" >> {str(sandbox.calls)!r}\n'
    )
    res = sandbox.run('ensure_uv || echo "rc=$?"')
    assert res.stdout == "rc=1\n"
    assert "Installing uv" in res.stderr
    assert sandbox.logged_calls() == [
        "powershell -NoProfile -ExecutionPolicy Bypass "
        "-Command irm https://astral.sh/uv/install.ps1 | iex",
        "UV_NO_MODIFY_PATH=1",
    ]


# --------------------------------------------------------------------------
# on_windows / VENV_BIN / shell_path
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("system", "expected"),
    [
        (_GIT_BASH, "Scripts windows"),
        ("MSYS_NT-10.0-26100", "Scripts windows"),
        ("CYGWIN_NT-10.0-26100", "Scripts windows"),
        (None, "bin other"),  # the host's own uname: macOS or Linux
    ],
)
def test_venv_programs_are_in_scripts_on_windows(
    sandbox: Sandbox, system: str | None, expected: str
) -> None:
    if system:
        sandbox.uname(system)
    res = sandbox.run('on_windows && os=windows || os=other; echo "$VENV_BIN $os"')
    assert res.stdout == expected + "\n", res.stderr


def test_shell_path_reads_what_a_windows_program_printed(sandbox: Sandbox) -> None:
    """On Windows the CR goes and ``cygpath`` respells a path; elsewhere nothing changes."""
    commands = r"""
        printf 'C:\\Users\\me\r\n' | shell_path | tr '\r' '@'
        printf 'pass\\word\r\n' | shell_path text | tr '\r' '@'
    """
    assert sandbox.run(commands).stdout == "C:\\Users\\me@\npass\\word@\n"
    sandbox.uname(_GIT_BASH)
    sandbox.stub("cygpath", _CYGPATH_STUB)
    assert sandbox.run(commands).stdout == "/c/Users/me\npass\\word\n"
    assert sandbox.logged_calls() == ["cygpath -u -f -"]


# --------------------------------------------------------------------------
# add_local_bin_to_shell_rc
# --------------------------------------------------------------------------


def test_shell_rc_gets_local_bin_once(sandbox: Sandbox) -> None:
    rc = sandbox.home / ".bashrc"
    rc.write_text("alias ll='ls -l'", encoding="utf-8")  # no trailing newline
    res = sandbox.run("add_local_bin_to_shell_rc; add_local_bin_to_shell_rc")
    assert res.returncode == 0, res.stderr
    assert rc.read_text(encoding="utf-8") == (
        "alias ll='ls -l'\nexport PATH=\"$HOME/.local/bin:$PATH\"\n"
    )
    assert res.stdout.count("Added ~/.local/bin to PATH") == 1


def test_shell_rc_existing_tilde_entry_is_respected(sandbox: Sandbox) -> None:
    rc = sandbox.home / ".zshrc"
    rc.write_text('export PATH="~/.local/bin:$PATH"\n', encoding="utf-8")
    res = sandbox.run("add_local_bin_to_shell_rc", env={"SHELL": "/bin/zsh"})
    assert res.stdout == ""
    assert rc.read_text(encoding="utf-8") == 'export PATH="~/.local/bin:$PATH"\n'


def test_shell_rc_fish_uses_fish_add_path(sandbox: Sandbox) -> None:
    res = sandbox.run(
        "add_local_bin_to_shell_rc; add_local_bin_to_shell_rc", env={"SHELL": "/usr/bin/fish"}
    )
    rc = sandbox.home / ".config" / "fish" / "config.fish"
    assert rc.read_text(encoding="utf-8") == 'fish_add_path "$HOME/.local/bin"\n'
    assert res.stdout.count("Added ~/.local/bin to PATH") == 1


# --------------------------------------------------------------------------
# install_cloudflared
# --------------------------------------------------------------------------


def test_cloudflared_on_path_or_in_local_bin_is_kept(sandbox: Sandbox) -> None:
    sandbox.stub("cloudflared", "")
    assert sandbox.run("install_cloudflared").stdout == ""
    os.remove(sandbox.stubs / "cloudflared")
    local = sandbox.home / ".local/bin/cloudflared"
    local.parent.mkdir(parents=True)
    local.write_text("#!/bin/bash\n", encoding="utf-8")
    local.chmod(0o755)
    assert sandbox.run("install_cloudflared").stdout == ""
    assert "curl" not in "".join(sandbox.logged_calls())


@pytest.mark.parametrize(
    ("system", "machine", "asset", "program"),
    [
        ("Linux", "x86_64", "cloudflared-linux-amd64", "cloudflared"),
        ("Darwin", "x86_64", "cloudflared-darwin-amd64.tgz", "cloudflared"),
        (_GIT_BASH, "x86_64", "cloudflared-windows-amd64.exe", "cloudflared.exe"),
        (_GIT_BASH, "aarch64", "cloudflared-windows-amd64.exe", "cloudflared.exe"),
    ],
)
def test_cloudflared_is_the_release_of_the_platform(
    sandbox: Sandbox, system: str, machine: str, asset: str, program: str
) -> None:
    """Cloudflare's release: a tarball on macOS, the program on Linux and Windows (x64 only)."""
    sandbox.uname(system, machine)
    payload = sandbox.root / "cloudflared"
    payload.write_text("#!/bin/bash\n", encoding="utf-8")
    tgz = sandbox.root / "cloudflared.tgz"
    with tarfile.open(tgz, "w:gz") as tar:
        tar.add(payload, arcname="cloudflared")
    # ``curl -o FILE`` saves the program; without ``-o`` the tarball goes down the pipe.
    sandbox.stub(
        "curl",
        f"""\
        while [ $# -gt 1 ]; do [ "$1" = -o ] && {{ echo bin > "$2"; exit 0; }}; shift; done
        cat {str(tgz)!r}
        """,
    )
    res = sandbox.run("install_cloudflared")
    assert res.returncode == 0, res.stderr
    assert "Installing cloudflared" in res.stdout
    target = sandbox.home / ".local/bin" / program
    assert target.read_text() == ("#!/bin/bash\n" if system == "Darwin" else "bin\n")
    assert target.stat().st_mode & 0o777 == 0o755
    (call,) = sandbox.logged_calls()
    assert call.startswith("curl ") and call.endswith(f"/releases/latest/download/{asset}")


def test_cloudflared_linux_download_failure_is_a_warning(sandbox: Sandbox) -> None:
    sandbox.uname("Linux", "aarch64")
    sandbox.stub("curl", 'shift; : > "$2"; exit 22\n')  # curl -o leaves an empty file
    res = sandbox.run("install_cloudflared; echo rc=$?")
    assert "WARNING: cloudflared download failed" in res.stdout
    assert res.stdout.endswith("rc=0\n")
    assert any("cloudflared-linux-arm64" in c for c in sandbox.logged_calls())
    assert not (sandbox.home / ".local/bin/cloudflared").exists()


def test_cloudflared_unsupported_architecture(sandbox: Sandbox) -> None:
    sandbox.uname("Linux", "riscv64")
    res = sandbox.run("install_cloudflared")
    assert "unsupported architecture riscv64" in res.stdout
    assert not any(c.startswith("curl") for c in sandbox.logged_calls())


def test_cloudflared_macos_tarball_failure_is_a_warning(sandbox: Sandbox) -> None:
    sandbox.uname("Darwin", "arm64")
    sandbox.stub("curl", "exit 22\n")
    res = sandbox.run("install_cloudflared; echo rc=$?")
    assert "WARNING: cloudflared download failed" in res.stdout
    assert res.stdout.endswith("rc=0\n")


# --------------------------------------------------------------------------
# kiss_web_fingerprint
# --------------------------------------------------------------------------


def _touch(path: Path, seconds: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("", encoding="utf-8")
    os.utime(path, ns=(seconds * 1_000_000_000, seconds * 1_000_000_000))


def test_fingerprint_follows_the_launcher_the_work_dir_and_the_newest_module(
    sandbox: Sandbox,
) -> None:
    """The digest covers the launcher bytes, the work dir and the newest
    ``.py``/``.pyc`` under ``src/kiss`` outside ``tests`` and ``__pycache__``;
    nothing else moves it."""
    project = sandbox.project()
    src = project / "src" / "kiss"
    _touch(src / "a.py", 1_700_000_000)
    _touch(src / "sub" / "b.py", 1_800_000_000)
    base = sandbox.run(f'kiss_web_fingerprint "{project}" "/w"').stdout.strip()
    assert len(base) == 64
    # Newer files that are not modules, or sit in the excluded directories,
    # must not count.
    for ignored in (src / "tests" / "t.py", src / "__pycache__" / "c.py", src / "sub" / "data.txt"):
        _touch(ignored, 1_900_000_000)
    assert sandbox.run(f'kiss_web_fingerprint "{project}" "/w"').stdout.strip() == base
    # A rebuilt library (fresh .pyc) and a different work dir are different runtimes.
    _touch(src / "sub" / "b.cpython-313.pyc", 1_850_000_000)
    rebuilt = sandbox.run(f'kiss_web_fingerprint "{project}" "/w"').stdout.strip()
    assert rebuilt != base and len(rebuilt) == 64
    elsewhere = sandbox.run(f'kiss_web_fingerprint "{project}" "/elsewhere"').stdout.strip()
    assert elsewhere not in (base, rebuilt)
    (project / ".venv/bin/kiss-web").write_text("#!/bin/bash\n", encoding="utf-8")
    assert sandbox.run(f'kiss_web_fingerprint "{project}" "/w"').stdout.strip() not in (
        base,
        rebuilt,
    )


def test_fingerprint_ignores_symlinked_sources(sandbox: Sandbox) -> None:
    """Symlinked files and directories under ``src/kiss`` are not part of the
    installed library and do not move the digest."""
    project = sandbox.project()
    src = project / "src" / "kiss"
    _touch(src / "a.py", 1_700_000_000)
    base = sandbox.run(f'kiss_web_fingerprint "{project}" "/w"').stdout.strip()
    external = sandbox.root / "external.py"
    _touch(external, 1_900_000_000)
    (src / "link.py").symlink_to(external)
    (src / "linked_dir").symlink_to(sandbox.root)
    assert sandbox.run(f'kiss_web_fingerprint "{project}" "/w"').stdout.strip() == base


def test_fingerprint_fails_when_the_launcher_is_missing(sandbox: Sandbox) -> None:
    project = sandbox.project()
    (project / ".venv/bin/kiss-web").unlink()
    res = sandbox.run(f'kiss_web_fingerprint "{project}" "/w" || echo rc=$?')
    assert res.stdout.endswith("rc=1\n")


# --------------------------------------------------------------------------
# stop_stray_kiss_web
# --------------------------------------------------------------------------


def _spawn_named(name: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen(["bash", "-c", f"exec -a {name} sleep 60"])


def test_stop_stray_kills_only_kiss_web_listeners(sandbox: Sandbox) -> None:
    stray = _spawn_named("kiss-web")
    other = _spawn_named("not-a-daemon")
    try:
        sandbox.stub("lsof", f"echo {stray.pid}; echo {other.pid}\n")
        res = sandbox.run("stop_stray_kiss_web")
        assert res.returncode == 0, res.stderr
        assert stray.wait(timeout=10) != 0
        assert other.poll() is None
        assert f"lsof -t -iTCP:{sandbox.port} -sTCP:LISTEN" in sandbox.logged_calls()
    finally:
        other.kill()
        stray.kill()


def test_stop_stray_uses_fuser_without_lsof(sandbox: Sandbox) -> None:
    stray = _spawn_named("kiss-web")
    try:
        sandbox.stub("fuser", f"echo ' {stray.pid}'\n")
        res = sandbox.run("stop_stray_kiss_web")
        assert res.returncode == 0, res.stderr
        assert stray.wait(timeout=10) != 0
        assert f"fuser {sandbox.port}/tcp" in sandbox.logged_calls()
    finally:
        stray.kill()


def test_stop_stray_without_lsof_or_fuser_does_nothing(sandbox: Sandbox) -> None:
    res = sandbox.run("stop_stray_kiss_web; echo rc=$?")
    assert res.stdout == "rc=0\n"


# --------------------------------------------------------------------------
# kiss_web_is_idle / start_kiss_web_daemon
# --------------------------------------------------------------------------

_SYSTEMD_STUB = """\
case "$*" in
    "--user show-environment") exit 0 ;;
    "--user start kiss-web.service")
        unit="$HOME/.config/systemd/user/kiss-web.service"
        bin="$(sed -n 's/^ExecStart=//p' "$unit")"
        wd="$(sed -n 's/^WorkingDirectory=//p' "$unit")"
        kh="$(sed -n 's/^Environment=KISS_HOME=//p' "$unit")"
        [ -n "$kh" ] && export KISS_HOME="$kh"
        (cd "$wd" && exec nohup "$bin" > /dev/null 2>&1 < /dev/null) &
        ;;
esac
exit 0
"""


async def _tasks_handler(count: int, record: Path | None, ws: ServerConnection) -> None:
    """Answer the active-tasks probe like a daemon with *count* tasks running.

    The daemon finishes a deferred restart recorded in *record*; with
    ``None`` it names no ``restartPendingFile``: a daemon from before
    deferred restarts, which does not finish one by itself.
    """
    assert json.loads(await ws.recv())["type"] == "activeTasksQuery"
    reply: dict[str, object] = {
        "type": "activeTasksResponse", "count": count, "tabs": ["t"] * count,
    }
    if record is not None:
        reply["restartPendingFile"] = str(record)
    await ws.send(json.dumps(reply))


def as_process(endpoint: Path, pid: int | None) -> None:
    """Make the endpoint file *endpoint* name *pid* as its daemon's process, or none."""
    data = json.loads(endpoint.read_text(encoding="utf-8"))
    del data["pid"]
    if pid is not None:
        data["pid"] = pid
    endpoint.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


async def _ask_who_takes_an_update(
    sandbox: Sandbox, python: Path, record: Path,
) -> subprocess.CompletedProcess[str]:
    """Run ``kiss_web_for_update`` on stand-in daemons and print its answer or its status.

    One line per question: no daemon; an idle one naming *record*, asked
    through two endpoint files; a busy one; then the idle one beside
    another process: an idle daemon that names no file, a busy one that
    names none, one that names another file, one that names the same
    file; last a daemon whose endpoint file names no process.
    """
    daemons: tuple[tuple[str, Callable[[ServerConnection], Awaitable[None]]], ...] = (
        ("idle", partial(_tasks_handler, 0, record)),
        ("busy", partial(_tasks_handler, 1, record)),
        ("old", partial(_tasks_handler, 0, None)),
        ("old-busy", partial(_tasks_handler, 1, None)),
        ("second", partial(_tasks_handler, 0, record.with_name("second"))),
        ("twin", partial(_tasks_handler, 0, record)),
        ("nameless", partial(_tasks_handler, 0, record)),
    )
    async with contextlib.AsyncExitStack() as stack:
        endpoints = {"absent": sandbox.root / "absent.json"}
        for pid, (name, handler) in enumerate(daemons, start=11):
            (sandbox.root / name).mkdir()
            endpoints[name] = await stack.enter_async_context(
                fake_daemon(sandbox.root / name, handler),
            )
            as_process(endpoints[name], None if name == "nameless" else pid)
        questions = (
            ("absent",), ("absent", "idle", "idle"), ("busy",), ("idle", "old"),
            ("idle", "old-busy"), ("idle", "second"), ("idle", "twin"), ("nameless",),
        )
        return await asyncio.to_thread(sandbox.run, "".join(
            f'if kiss_web_for_update "{python}" '
            + " ".join(f'"{endpoints[name]}"' for name in question)
            + '; then echo "pid=$KISS_WEB_UPDATE_PID file=$KISS_WEB_UPDATE_RECORD";'
            ' else echo "rc=$?"; fi\n'
            for question in questions
        ))


async def _run_with_busy_daemon(
    sandbox: Sandbox,
    endpoint: Path,
    commands: str,
    env: dict[str, str] | None = None,
    handler: Callable[[ServerConnection], Awaitable[None]] = partial(_tasks_handler, 1, None),
) -> subprocess.CompletedProcess[str]:
    """Run *commands* while a busy fake daemon (*handler*) is reachable through *endpoint*.

    Once the daemon has stopped, every connection it was asked on must
    have run *handler* to its end: a handler that failed (a query of the
    wrong type, no reply sent) fails the test, which the shell's output
    alone would not show.
    """
    daemon_dir = sandbox.root / "busy"
    daemon_dir.mkdir()
    outcomes: list[BaseException | None] = []
    async with fake_daemon(
        daemon_dir, partial(_recorded, handler, outcomes), endpoint_file=endpoint,
    ):
        res = await asyncio.to_thread(sandbox.run, commands, env)
    assert outcomes, "the busy daemon was never asked"
    assert outcomes == [None] * len(outcomes), f"the busy daemon's handler failed: {outcomes!r}"
    return res


async def _recorded(
    handler: Callable[[ServerConnection], Awaitable[None]],
    outcomes: list[BaseException | None],
    ws: ServerConnection,
) -> None:
    """Run *handler* on *ws*; append ``None`` to *outcomes* when it ends, else its error."""
    try:
        await handler(ws)
    except BaseException as exc:
        outcomes.append(exc)
        raise
    outcomes.append(None)


def test_start_skips_when_kiss_web_is_not_built(sandbox: Sandbox) -> None:
    project = sandbox.project(venv=False)
    sandbox.uname("Linux")
    sandbox.stub("systemctl", _SYSTEMD_STUB)
    res = sandbox.run(f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"')
    assert "kiss-web not built" in res.stdout
    assert sandbox.logged_calls() == []


def test_start_gives_up_quietly_when_the_runtime_python_is_broken(sandbox: Sandbox) -> None:
    project = sandbox.project()
    python = project / ".venv/bin/python"
    python.unlink()
    python.write_text("#!/bin/bash\nexit 1\n", encoding="utf-8")
    python.chmod(0o755)
    sandbox.uname("Linux")
    sandbox.stub("systemctl", _SYSTEMD_STUB)
    res = sandbox.run(f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"; echo rc=$?')
    assert res.stdout == "rc=0\n"
    assert sandbox.logged_calls() == []


def test_start_leaves_a_healthy_daemon_with_the_same_fingerprint_alone(sandbox: Sandbox) -> None:
    project = sandbox.project()
    fp = sandbox.run(f'kiss_web_fingerprint "{project}" "{sandbox.workdir}"').stdout.strip()
    kiss_home = sandbox.home / ".kiss"
    (kiss_home / ".kiss-web.fingerprint").write_text(fp + "\n", encoding="utf-8")
    (kiss_home / "sorcar-local.json").write_text("{}", encoding="utf-8")
    sandbox.uname("Linux")
    sandbox.stub("systemctl", _SYSTEMD_STUB)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", sandbox.port))
        listener.listen()
        res = sandbox.run(f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"')
    assert "already serves this runtime; leaving it running" in res.stdout
    assert sandbox.logged_calls() == []


def test_start_defers_while_the_daemon_has_tasks_in_flight(sandbox: Sandbox) -> None:
    project = sandbox.project()
    sandbox.uname("Linux")
    sandbox.stub("systemctl", _SYSTEMD_STUB)
    endpoint = sandbox.home / ".kiss" / "sorcar-local.json"
    res = asyncio.run(
        _run_with_busy_daemon(
            sandbox, endpoint, f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"; echo rc=$?'
        )
    )
    assert (
        "kiss-web has tasks in flight; restart deferred (re-run this script once they finish)."
        in res.stdout
    )
    assert res.stdout.endswith("rc=0\n")
    assert sandbox.logged_calls() == []
    assert not (sandbox.home / ".config/systemd/user/kiss-web.service").exists()
    assert not (sandbox.home / ".kiss" / ".kiss-web.restart-pending").exists()


def test_start_records_the_deferred_restart_for_the_busy_daemon(sandbox: Sandbox) -> None:
    """A daemon that names its record file gets the restart to finish later."""
    project = sandbox.project()
    sandbox.uname("Linux")
    sandbox.stub("systemctl", _SYSTEMD_STUB)
    kiss_home = sandbox.home / ".kiss"
    record = kiss_home / ".kiss-web.restart-pending"
    res = asyncio.run(
        _run_with_busy_daemon(
            sandbox,
            kiss_home / "sorcar-local.json",
            f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"; echo rc=$?',
            handler=partial(_tasks_handler, 1, record),
        )
    )
    assert (
        "kiss-web has tasks in flight; restart deferred: kiss-web restarts itself"
        " onto this build once they finish." in res.stdout
    )
    assert res.stdout.endswith("rc=0\n")
    assert json.loads(record.read_text(encoding="utf-8")) == {
        "installer": str(REPO / "install.sh"),
        "home": str(kiss_home),
        "workdir": str(sandbox.workdir),
    }
    assert sorted(p.name for p in kiss_home.iterdir() if p.name.startswith(record.name)) == [
        record.name
    ]
    assert sandbox.logged_calls() == []


def test_a_restart_only_run_records_no_deferred_restart(sandbox: Sandbox) -> None:
    """The daemon's own --restart-only attempt must not make it retry in a loop."""
    project = sandbox.project()
    sandbox.uname("Linux")
    sandbox.stub("systemctl", _SYSTEMD_STUB)
    kiss_home = sandbox.home / ".kiss"
    record = kiss_home / ".kiss-web.restart-pending"
    res = asyncio.run(
        _run_with_busy_daemon(
            sandbox,
            kiss_home / "sorcar-local.json",
            f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"',
            env={"_KISS_RESTART_ONLY": "1"},
            handler=partial(_tasks_handler, 1, record),
        )
    )
    assert "restart deferred (re-run this script once they finish)." in res.stdout
    assert not record.exists()
    assert sandbox.logged_calls() == []


def test_a_record_that_cannot_be_written_falls_back_to_a_re_run(sandbox: Sandbox) -> None:
    project = sandbox.project()
    sandbox.uname("Linux")
    sandbox.stub("systemctl", _SYSTEMD_STUB)
    record = sandbox.root / "no-such-dir" / ".kiss-web.restart-pending"
    res = asyncio.run(
        _run_with_busy_daemon(
            sandbox,
            sandbox.home / ".kiss" / "sorcar-local.json",
            f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"; echo rc=$?',
            handler=partial(_tasks_handler, 1, record),
        )
    )
    assert "restart deferred (re-run this script once they finish)." in res.stdout
    assert res.stdout.endswith("rc=0\n")
    assert not record.parent.exists()
    assert sandbox.logged_calls() == []


def test_only_a_line_of_the_range_is_in_the_range(sandbox: Sandbox) -> None:
    """A CPython line is in the range; a patch version, the range itself and junk are not."""
    res = sandbox.run(
        'APP_PYTHON_RANGE=">=3.15,<3.17"\n'
        'for line in 3.14 3.15 3.16 3.17 3.15.2 2.7 3.x "" "$APP_PYTHON_RANGE"; do\n'
        '    if python_line_in_range "$line"; then echo "in:$line"; fi\n'
        "done\n"
    )
    assert res.stdout == "in:3.15\nin:3.16\n", res.stdout + res.stderr


def python_of_line(python: Path, line: str) -> None:
    """Make the app's *python* report CPython *line*; it runs everything else as before."""
    python.write_text(
        "#!/bin/bash\n"
        f'case "$2" in *version_info*) echo {line}; exit 0 ;; esac\n'
        f'exec {sys.executable!r} "$@"\n',
        encoding="utf-8",
    )
    python.chmod(0o755)


@pytest.mark.parametrize(
    ("line", "answer"),
    [("3.14", "leaves"), ("3.16", "leaves"), ("3.15", "stays"), ("", "stays")],
)
def test_an_app_on_a_line_the_range_does_not_have_leaves_its_python_line(
    sandbox: Sandbox, line: str, answer: str,
) -> None:
    """Only an environment on a line outside the range moves; an app without one stays."""
    project = sandbox.project(venv=bool(line))
    if line:
        python_of_line(project / ".venv/bin/python", line)
    res = sandbox.run(
        'APP_PYTHON_RANGE=">=3.15,<3.16"\n'
        f'if app_leaves_python_line "{project}"; then echo leaves; else echo stays; fi\n'
    )
    assert res.stdout == answer + "\n", res.stdout + res.stderr


def test_an_update_is_left_to_the_one_daemon_that_can_make_it(sandbox: Sandbox) -> None:
    """One daemon that names its record file, busy or idle, gets the update; none makes it free.

    The daemon is known by the process its endpoint file names.  One that
    names no file, idle or busy, cannot take the update, and with two
    daemons the barrier of one does not hold back the other's tasks,
    whatever file each names.
    """
    python = sandbox.project() / ".venv/bin/python"
    record = sandbox.home / ".kiss" / ".kiss-web.restart-pending"
    res = asyncio.run(_ask_who_takes_an_update(sandbox, python, record))
    assert res.stdout == (
        f"pid= file=\npid=11 file={record}\npid=12 file={record}\n"
        "rc=1\nrc=1\nrc=1\nrc=1\nrc=1\n"
    ), res.stdout + res.stderr


def test_an_update_left_to_kiss_web_is_on_record_for_one_home_at_a_time(sandbox: Sandbox) -> None:
    """The record names the script that makes the update and is not replaced while it does.

    A daemon reads one record.  While it leaves the whole update of a
    home to the daemon, a restart or an update of another home is not
    recorded over it; a restart of the same home, however the home is
    spelled, is, and so is anything once the script is gone: the update
    is made.  A directory where the script or the record belongs fails
    the hand-over: neither is put inside it.
    """
    python = sandbox.project() / ".venv/bin/python"
    kiss_home = sandbox.home / ".kiss"
    record = kiss_home / ".kiss-web.restart-pending"
    script = kiss_home / ".kiss-web.update-pending"
    brand = sandbox.home / ".brand"
    (brand / "record-dir").mkdir(parents=True)
    (brand / "third" / script.name).mkdir(parents=True)
    place = f'"{python}" "{brand}" "{sandbox.workdir}"'
    res = sandbox.run(
        f'leave_update_to_kiss_web "{record}" "{python}" "{kiss_home}/" "{sandbox.workdir}"\n'
        'echo "rc=$? of $(deferred_update_home '
        f'"{record}" "{python}")"\n'
        f'cat "{record}" > "{record}.first"\n'
        f'record_deferred_restart "{record}" {place} || echo rc=$?\n'
        f'leave_update_to_kiss_web "{record}" {place} || echo rc=$?\n'
        f'leave_update_to_kiss_web "{sandbox.root}/no-such-dir/record" {place} 2>/dev/null \\\n'
        '    || echo rc=$?\n'
        f'[ "$(cat "{record}")" = "$(cat "{record}.first")" ] && echo kept\n'
        f'record_deferred_restart "{record}" "{python}" "{kiss_home}/" "{sandbox.workdir}"\n'
        f'echo "restart of $(deferred_update_home "{record}" "{python}")"\n'
        f'cat "{record}.first" > "{record}"\n'
        f'rm "{script}"\n'
        f'echo "made of $(deferred_update_home "{record}" "{python}")"\n'
        f'record_deferred_restart "{record}" {place}\n'
        f'record_deferred_restart "{brand}/record-dir" {place} || echo rc=$?\n'
        f'leave_update_to_kiss_web "{brand}/third-record" "{python}" "{brand}/third" '
        f'"{sandbox.workdir}" || echo rc=$?\n'
    )
    assert res.stdout == (
        f"rc=0 of {kiss_home}\nrc=1\nrc=1\nrc=1\nkept\nrestart of \nmade of \nrc=1\nrc=1\n"
    ), res.stdout + res.stderr
    assert list((brand / "record-dir").iterdir()) == []
    assert list((brand / "third" / script.name).iterdir()) == []
    assert not (brand / "third-record").exists()
    first = json.loads((kiss_home / f"{record.name}.first").read_text(encoding="utf-8"))
    assert first == {
        "installer": str(script), "home": str(kiss_home), "workdir": str(sandbox.workdir),
    }
    assert json.loads(record.read_text(encoding="utf-8")) == {
        "installer": str(REPO / "install.sh"), "home": str(brand),
        "workdir": str(sandbox.workdir),
    }
    # The script of the home that was refused is there, and inert: no record names it.
    assert shlex.split((brand / script.name).read_text(encoding="utf-8").splitlines()[-1]) == [
        "exec", "$BASH", str(REPO / "install.sh"), "--non-interactive",
        "--deferred-update=$PPID",
    ]


def test_start_defers_for_a_busy_daemon_of_the_stock_home_after_a_brand_switch(
    sandbox: Sandbox,
) -> None:
    """The new runtime's home is empty, but ~/.kiss still owns a busy daemon.

    The restart is recorded where that daemon reads it, for the brand's home.
    """
    project = sandbox.project()
    sandbox.uname("Linux")
    sandbox.stub("systemctl", _SYSTEMD_STUB)
    endpoint = sandbox.home / ".kiss" / "sorcar-local.json"
    record = sandbox.home / ".kiss" / ".kiss-web.restart-pending"
    res = asyncio.run(
        _run_with_busy_daemon(
            sandbox,
            endpoint,
            f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"; echo rc=$?',
            env={"KISS_HOME": str(sandbox.home / ".brand")},
            handler=partial(_tasks_handler, 1, record),
        )
    )
    assert "restart deferred: kiss-web restarts itself" in res.stdout
    assert json.loads(record.read_text(encoding="utf-8"))["home"] == str(sandbox.home / ".brand")
    assert not (sandbox.home / ".brand" / ".kiss-web.restart-pending").exists()
    assert sandbox.logged_calls() == []


def test_start_registers_and_starts_the_systemd_user_service(sandbox: Sandbox) -> None:
    project = sandbox.project()
    sandbox.uname("Linux")
    sandbox.stub("systemctl", _SYSTEMD_STUB)
    sandbox.stub("loginctl", "")
    kiss_home = sandbox.home / ".kiss"
    (kiss_home / ".kiss-web.restart-pending").touch()
    res = sandbox.run(f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"')
    assert res.returncode == 0, res.stderr
    assert "Restarting the kiss-web systemd user service" in res.stdout
    assert "kiss-web is up" in res.stdout and f"http://localhost:{sandbox.port}" in res.stdout
    unit = (sandbox.home / ".config/systemd/user/kiss-web.service").read_text(encoding="utf-8")
    assert f"ExecStart={project}/.venv/bin/kiss-web\n" in unit
    assert f"WorkingDirectory={sandbox.workdir}\n" in unit
    assert "Description=KISS Sorcar Remote Web Server\n" in unit
    assert f"Environment=PATH={sandbox.home}/.local/bin:/usr/local/bin:/usr/bin:/bin\n" in unit
    assert "KISS_HOME" not in unit
    assert f"StandardOutput=append:{kiss_home}/kiss-web-stdout.log\n" in unit
    assert "WantedBy=default.target" in unit
    user = subprocess.run(["id", "-un"], capture_output=True, text=True, check=True).stdout.strip()
    assert sandbox.logged_calls() == [
        "systemctl --user show-environment",
        "systemctl --user daemon-reload",
        # Whose unit the manager runs kiss-web from is asked before the stop.
        "systemctl --user show --value -p FragmentPath kiss-web.service",
        "systemctl --user enable kiss-web.service",
        "systemctl --user stop kiss-web.service",
        "systemctl --user start kiss-web.service",
        f"loginctl enable-linger {user}",
    ]
    # The daemon really runs: in the work dir, with the endpoint rewritten.
    assert (kiss_home / "kiss-web.cwd").read_text().strip() == str(sandbox.workdir)
    assert _wait_port(sandbox.port)
    fp = sandbox.run(f'kiss_web_fingerprint "{project}" "{sandbox.workdir}"').stdout
    assert (kiss_home / ".kiss-web.fingerprint").read_text(encoding="utf-8") == fp
    assert not (kiss_home / ".kiss-web.restart-pending").exists()
    assert not (kiss_home / ".kiss-web.restart-stamp").exists()


def _account_daemon(sandbox: Sandbox, project: Path) -> tuple[Path, subprocess.Popen[bytes]]:
    """Start the account's kiss-web: a daemon whose home is not the sandbox's ``$HOME``.

    It holds the port and publishes its endpoint under its own home, where
    an install run with the sandbox's ``$HOME`` does not look for a daemon
    to ask.  Returns that home and the daemon (killed with the sandbox).
    """
    account = sandbox.root / "account-home"
    account.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("KISS_HOME", "KISS_SORCAR_LOCAL")}
    env.update(HOME=str(account), KISS_WEB_PORT=str(sandbox.port))
    daemon = subprocess.Popen(
        [str(project / ".venv" / "bin" / "kiss-web")],
        cwd=sandbox.workdir,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    assert _wait_port(sandbox.port), "the account's kiss-web did not start"
    return account, daemon


def test_start_leaves_the_systemd_service_of_another_home_alone(sandbox: Sandbox) -> None:
    """An install run with another ``$HOME`` does not stop the account's kiss-web.

    demo2, 2026-12-21: the script ran with ``HOME`` set to a scratch
    directory.  No daemon publishes an endpoint there, so nothing was busy;
    the unit it wrote there is one the user's systemd never reads; and its
    ``systemctl --user stop kiss-web.service`` reached the manager of the
    account, which stopped the real daemon with every task it ran.
    Nothing started in its place, and the machine was unreachable (its
    relay client went with the daemon).  The manager says which file it
    runs kiss-web from: one that is not this ``$HOME``'s is left alone.
    """
    project = sandbox.project()
    sandbox.uname("Linux")
    account, daemon = _account_daemon(sandbox, project)
    unit = account / ".config/systemd/user/kiss-web.service"
    unit.parent.mkdir(parents=True)
    unit.write_text("[Service]\nExecStart=/account/kiss-web\n", encoding="utf-8")
    # The account's manager: it stops the account's daemon when asked to.
    sandbox.stub(
        "systemctl",
        f"""
        case "$*" in
            "--user show --value -p FragmentPath kiss-web.service") echo {str(unit)!r} ;;
            "--user stop kiss-web.service") kill {daemon.pid} ;;
        esac
        exit 0
        """,
    )
    sandbox.stub("loginctl", "")
    res = sandbox.run(
        f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"; echo rc=$?',
        env={"KISS_WEB_START_TIMEOUT": "5"},
    )
    assert res.returncode == 0, res.stderr
    assert "rc=0" in res.stdout
    assert (
        "WARNING: kiss-web was not restarted: this account's kiss-web service is "
        f"registered from {unit}, not from {sandbox.home}/.config/systemd/user/kiss-web.service"
    ) in res.stdout
    assert "Restarting the kiss-web systemd user service" not in res.stdout
    assert "kiss-web is up" not in res.stdout
    # Nothing was enabled, stopped or started in the account's manager.
    assert sandbox.logged_calls() == [
        "systemctl --user show-environment",
        "systemctl --user daemon-reload",
        "systemctl --user show --value -p FragmentPath kiss-web.service",
    ]
    assert daemon.poll() is None, "the account's kiss-web was stopped"
    assert _wait_port(sandbox.port)
    assert not (sandbox.home / ".kiss" / ".kiss-web.restart-stamp").exists()
    assert not (sandbox.home / ".kiss" / ".kiss-web.fingerprint").exists()


def test_start_restarts_this_homes_systemd_service_under_another_spelling(
    sandbox: Sandbox,
) -> None:
    """The manager may name this ``$HOME``'s unit through a link: it is the same file."""
    project = sandbox.project()
    sandbox.uname("Linux")
    link = sandbox.root / "home-link"
    link.symlink_to(sandbox.home)
    shown = link / ".config/systemd/user/kiss-web.service"
    asked = "--user show --value -p FragmentPath kiss-web.service"
    sandbox.stub("systemctl", f'[ "$*" = "{asked}" ] && echo {str(shown)!r}\n' + _SYSTEMD_STUB)
    sandbox.stub("loginctl", "")
    res = sandbox.run(f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"')
    assert res.returncode == 0, res.stderr
    assert "WARNING" not in res.stdout
    assert "kiss-web is up" in res.stdout
    calls = sandbox.logged_calls()
    # The manager was asked, and its answer did not hold the restart back.
    stop = calls.index("systemctl --user stop kiss-web.service")
    assert f"systemctl {asked}" in calls[:stop]
    assert "systemctl --user start kiss-web.service" in calls[stop:]


def test_service_file_survives_a_long_launchctl_print(sandbox: Sandbox) -> None:
    """``sed`` quits at the plist's line: a writer piping the rest of a long
    ``launchctl print`` into it died of SIGPIPE, status 141 under pipefail."""
    sandbox.uname("Darwin", "arm64")
    sandbox.stub("launchctl", "printf '\\tpath = /account.plist\\n\\tother = %131072s\\n' x\n")
    res = sandbox.run('kiss_web_service_file gui/501/com.kiss.web-server; echo "rc=$?"')
    assert res.returncode == 0, res.stderr
    assert res.stdout == "/account.plist\nrc=0\n"


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"_KISS_HOST_SERVICE": "kiss-web.service", "_KISS_INTERACTIVE": "1"}, True),
        ({"_KISS_HOST_SERVICE": "kiss-web.service", "_KISS_INTERACTIVE": "0"}, False),
        ({"_KISS_INTERACTIVE": "1"}, False),
    ],
)
def test_start_warns_when_kiss_web_hosts_the_terminal(
    sandbox: Sandbox, env: dict[str, str], expected: bool
) -> None:
    """The webapp's Terminal tab is a shell kiss-web forks, so the restart
    hangs it up: a script that left the daemon's cgroup (see the
    ``kiss-service-cgroup-escape`` block) and talks to a human says so
    before stopping the daemon.  The Update button (non-interactive)
    and a plain terminal get no such notice."""
    project = sandbox.project()
    sandbox.uname("Linux")
    sandbox.stub("systemctl", _SYSTEMD_STUB)
    sandbox.stub("loginctl", "")
    log = sandbox.home / "install.log"
    res = sandbox.run(
        f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"',
        env={**env, "LOG_FILE": str(log)},
    )
    assert res.returncode == 0, res.stderr
    assert "kiss-web is up" in res.stdout
    notice = (
        "   kiss-web hosts this terminal, so it closes with the daemon;\n"
        f"   the install carries on and its remaining output is in {log}.\n"
    )
    assert (notice in res.stdout) is expected
    calls = sandbox.logged_calls()
    assert calls.index("systemctl --user stop kiss-web.service") < calls.index(
        "systemctl --user start kiss-web.service"
    )
    if expected:
        assert res.stdout.index(notice) < res.stdout.index("kiss-web is up")


def test_start_propagates_kiss_home_to_the_service(sandbox: Sandbox) -> None:
    project = sandbox.project()
    sandbox.uname("Linux")
    sandbox.stub("systemctl", _SYSTEMD_STUB)
    sandbox.stub("loginctl", "")
    custom = sandbox.home / "custom-home"
    res = sandbox.run(
        f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"', env={"KISS_HOME": str(custom)}
    )
    assert res.returncode == 0, res.stderr
    assert "kiss-web is up" in res.stdout
    unit = (sandbox.home / ".config/systemd/user/kiss-web.service").read_text(encoding="utf-8")
    assert (
        f"Environment=KISS_HOME={custom}\nStandardOutput=append:{custom}/kiss-web-stdout.log\n"
        in unit
    )
    assert (custom / ".kiss-web.fingerprint").exists()
    assert (custom / "sorcar-local.json").exists()


def test_start_falls_back_to_a_detached_process_without_systemd(sandbox: Sandbox) -> None:
    project = sandbox.project()
    sandbox.uname("Linux")
    sandbox.stub("systemctl", "exit 1\n")
    res = sandbox.run(f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"')
    assert res.returncode == 0, res.stderr
    assert "Starting kiss-web as a detached background process" in res.stdout
    assert "kiss-web is up" in res.stdout
    assert sandbox.logged_calls() == ["systemctl --user show-environment"]
    assert (sandbox.home / ".kiss" / "kiss-web.cwd").read_text().strip() == str(sandbox.workdir)
    assert (sandbox.home / ".kiss" / ".kiss-web.fingerprint").exists()


def test_detached_daemon_outlives_the_terminal_that_started_it(sandbox: Sandbox) -> None:
    """The daemon keeps serving after the terminal the install ran in has closed.

    The start is the session leader of a real pseudo-terminal, as an
    installer run by ``docker exec -t`` or ``ssh -t`` is.  When it ends,
    the kernel hangs up the terminal's foreground process group, and a
    daemon in that group shuts down on the SIGHUP.
    """
    project = sandbox.project()
    sandbox.uname("Linux")
    sandbox.stub("systemctl", "exit 1\n")
    res = sandbox.run(f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"', terminal=True)
    assert "kiss-web is up" in res.stdout, res.stdout + res.stderr
    time.sleep(0.5)  # longer than the hangup takes to stop a daemon it reaches
    assert _wait_port(sandbox.port, timeout=1), "the daemon stopped with the terminal"


def test_detached_start_replaces_the_daemon_of_an_earlier_install(sandbox: Sandbox) -> None:
    """A second install stops the first one's daemon, which holds the port.

    The machine has neither lsof nor fuser (a minimal container), so the
    pid comes from the endpoint file the daemon wrote.  The first daemon
    takes 2.5 s to die of SIGTERM, as on a loaded machine: the new one
    binds the port once it is free.
    """
    project = sandbox.project()
    sandbox.uname("Linux")
    sandbox.stub("systemctl", "exit 1\n")
    start = f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"'
    slow_stop = sandbox.home / ".kiss" / "kiss-web.slow-stop"
    slow_stop.write_text("", encoding="utf-8")
    assert "kiss-web is up" in sandbox.run(start).stdout
    slow_stop.unlink()
    endpoint = sandbox.home / ".kiss" / "sorcar-local.json"
    first = json.loads(endpoint.read_text(encoding="utf-8"))["pid"]
    # Another build of the app: the daemon no longer serves this runtime.
    (project / "src" / "kiss" / "a.py").write_text("x = 2\n", encoding="utf-8")
    res = sandbox.run(start)
    assert "kiss-web is up" in res.stdout, res.stdout + res.stderr
    # A daemon writes its endpoint only once it has bound the port: the
    # new one did, so the first one, which held it, is gone.
    assert json.loads(endpoint.read_text(encoding="utf-8"))["pid"] != first
    assert _wait_port(sandbox.port, timeout=1), "no daemon serves after the second install"


def test_detached_daemon_starts_where_perl_has_no_posix_module(sandbox: Sandbox) -> None:
    """A perl that cannot load POSIX (a minimal build) starts the daemon all the same."""
    project = sandbox.project()
    sandbox.uname("Linux")
    sandbox.stub("systemctl", "exit 1\n")
    lib = sandbox.root / "perl"
    lib.mkdir()
    (lib / "POSIX.pm").write_text('die "POSIX is not built\\n";\n', encoding="utf-8")
    res = sandbox.run(
        f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"', env={"PERL5LIB": str(lib)}
    )
    assert "kiss-web is up" in res.stdout, res.stdout + res.stderr


def _app_on_windows(sandbox: Sandbox, daemon_home: str = "") -> tuple[Path, Path]:
    """Make the sandbox Git Bash on Windows; return its app and the log of its Python's modules.

    The block looks for the venv's programs in ``Scripts`` (here a link
    to ``bin``, where this host's Python looks for the launcher it
    fingerprints).  The app's Python is the test's own and logs the
    modules it is asked to run (``-m``).  The installer's module is the
    real one, which refuses off Windows with status 2; the bash
    commands *daemon_home* answer its ``daemon-home`` in its place,
    which only the registry of Windows knows.
    """
    project = sandbox.project()
    scripts = project / ".venv" / "Scripts"
    scripts.symlink_to("bin")
    log = sandbox.root / "python.log"
    answer = f'[ "$3" != daemon-home ] || {{ {daemon_home}; }}\n' if daemon_home else ""
    (scripts / "python").write_text(
        f'#!/bin/bash\n[ "$1" = -m ] && echo "$*" >> {str(log)!r}\n{answer}'
        f'exec {sys.executable!r} "$@"\n',
        encoding="utf-8",
    )
    sandbox.uname(_GIT_BASH)
    sandbox.stub("cygpath", _CYGPATH_STUB, log=False)
    return project, log


def test_start_on_windows_hands_the_restart_to_the_app(sandbox: Sandbox) -> None:
    """Windows has no service manager: the app's ``windows_install`` module restarts kiss-web.

    Before the restart the module is asked for the state directory of
    the kiss-web that starts at logon, and answers that none does.  The
    module run for the restart is the real one, which refuses off
    Windows, so the restart ends in a warning.
    """
    project, log = _app_on_windows(sandbox, "exit 0")
    res = sandbox.run(
        f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"',
        env={"KISS_WEB_START_TIMEOUT": "1"},
    )
    assert res.returncode == 0, res.stderr
    assert "Restarting kiss-web (it also starts at every logon)" in res.stdout
    assert log.read_text(encoding="utf-8").splitlines() == [
        "-m kiss.server.windows_install daemon-home",
        "-m kiss.server.windows_install restart-daemon "
        f"--workdir {sandbox.workdir} --port {sandbox.port}",
    ]
    assert "kiss.server.windows_install runs on Windows only." in res.stderr
    assert "WARNING: kiss-web could not be started" in res.stdout
    assert "kiss-web did not come up within 1s" in res.stdout


def test_start_on_windows_asks_the_daemon_that_starts_at_logon(sandbox: Sandbox) -> None:
    """A busy daemon of the state directory registered for the logon defers the restart.

    Windows names that directory in its own spelling, with CR LF.  The
    app is installed for another one, and nothing is restarted.
    """
    old_home = sandbox.root / "old home"
    old_home.mkdir()
    windows = shlex.quote(str(old_home).replace("/", "\\"))
    project, log = _app_on_windows(sandbox, f"printf '%s\\r\\n' {windows}; exit 0")
    res = asyncio.run(
        _run_with_busy_daemon(
            sandbox,
            old_home / "sorcar-local.json",
            f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"',
        )
    )
    assert "kiss-web has tasks in flight; restart deferred" in res.stdout
    assert log.read_text(encoding="utf-8").splitlines() == [
        "-m kiss.server.windows_install daemon-home"
    ]


@pytest.mark.parametrize(
    ("daemon_home", "reason"),
    [
        (
            'echo "daemon-home failed: [WinError 5] Access is denied" >&2; exit 1',
            "daemon-home failed: [WinError 5] Access is denied",
        ),
        # Nothing answers in the module's place: the real one ends with status 2 here,
        # as the command line of an older app's module does, which has no daemon-home.
        ("", "kiss.server.windows_install runs on Windows only."),
    ],
    ids=["registry", "older-app"],
)
def test_start_on_windows_restarts_nothing_when_the_logon_start_cannot_be_read(
    sandbox: Sandbox, daemon_home: str, reason: str
) -> None:
    """A lookup that fails leaves the daemon alone: the one it does not find may run tasks.

    Whether the registry does not answer or the app's module does not
    know the question: only an answer tells that no kiss-web starts at
    logon.
    """
    project, log = _app_on_windows(sandbox, daemon_home)
    res = sandbox.run(f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"; echo rc=$?')
    assert res.stdout.endswith("rc=0\n")
    assert "WARNING: kiss-web was not restarted: Windows did not tell which kiss-web" in res.stdout
    assert reason in res.stderr
    assert log.read_text(encoding="utf-8").splitlines() == [
        "-m kiss.server.windows_install daemon-home"
    ]


def test_an_update_on_windows_ends_when_the_running_app_does_not_stop(sandbox: Sandbox) -> None:
    """``stop_running_app`` ends the install before the copy for a kiss-web that stays.

    One with tasks in flight is not told to stop.  An idle one is, by
    the app's module: the real one, which refuses off Windows, a stop
    that failed.  With nothing on the port there is nothing to stop.
    """
    project, log = _app_on_windows(sandbox)
    kiss_home = sandbox.home / ".kiss"
    commands = (
        install_sh_block("kiss-stop-running-app")
        + f'APP_DIR="{project}" KISS_HOME_DIR="{kiss_home}"\nstop_running_app\necho copying\n'
    )
    assert sandbox.run(commands).stdout == "copying\n"
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", sandbox.port))
        listener.listen()
        busy = asyncio.run(
            _run_with_busy_daemon(sandbox, kiss_home / "sorcar-local.json", commands)
        )
        assert not log.exists()
        stuck = sandbox.run(commands)
    assert busy.returncode == 1 and "copying" not in busy.stdout
    assert "is running tasks, and Windows cannot update a running app" in busy.stdout
    assert stuck.returncode == 1 and "copying" not in stuck.stdout
    assert "ERROR: kiss-web could not be stopped (the reason is above)" in stuck.stdout
    assert "kiss.server.windows_install runs on Windows only." in stuck.stderr
    assert log.read_text(encoding="utf-8").splitlines() == [
        f"-m kiss.server.windows_install stop-daemon --port {sandbox.port} --app {project}"
    ]


def _launchd_print(service: str, plist: Path) -> str:
    """The shell command that prints what ``launchctl print`` does of a service
    registered from *plist* (the head of a real one: macOS 27, 2026-12)."""
    head = f"{service} = {{\\n\\tactive count = 1\\n\\tpath = %s\\n\\ttype = LaunchAgent\\n"
    tail = "\\tstate = running\\n\\n\\tstdout path = /dev/null\\n}\\n"
    return f"printf '{head}{tail}' {str(plist)!r}"


def _launchctl_stub(
    sandbox: Sandbox,
    *,
    bootstrap_refusals: int = 0,
    drain_probes: int | None = 0,
    plist: Path | None = None,
) -> Path:
    """A ``launchctl`` with launchd's bookkeeping: a registration file that
    ``bootstrap`` / ``load -w`` create and ``bootout`` removes — only after
    *drain_probes* further ``print`` calls, the way launchd keeps the label
    registered while the old process exits (``None``: it never goes) —
    and that ``print`` reports (with *plist*, as registered from that
    file).  The first *bootstrap_refusals* bootstraps
    fail the way launchd refuses one right after a removal; a successful
    one starts the stand-in daemon (``RunAtLoad``).  ``kickstart -k`` on a
    registration restarts it."""
    reg = sandbox.root / "launchd.registered"
    refusals = sandbox.root / "launchd.refusals"
    refusals.write_text(str(bootstrap_refusals), encoding="utf-8")
    drain = "never" if drain_probes is None else str(drain_probes)
    shown = _launchd_print(f"gui/{os.getuid()}/com.kiss.web-server", plist) + ";" if plist else ""
    start = (
        f"(cd {str(sandbox.workdir)!r} && exec nohup "
        f"{str(sandbox.home)!r}/.kiss/kiss"
        "/.venv/bin/kiss-web > /dev/null 2>&1 < /dev/null) &"
    )
    return sandbox.stub(
        "launchctl",
        f"""
        reg={str(reg)!r}
        case "$1" in
            print)
                [ -f "$reg" ] || exit 113
                state=$(cat "$reg")
                case "$state" in
                    registered|never) {shown} exit 0 ;;
                    0) rm -f "$reg"; exit 113 ;;
                    *) echo $((state - 1)) > "$reg"; exit 0 ;;
                esac ;;
            bootout)
                [ -f "$reg" ] || {{ echo "Boot-out failed: 113" >&2; exit 113; }}
                echo {drain} > "$reg"
                exit 0 ;;
            bootstrap)
                if [ -f "$reg" ]; then
                    echo "Bootstrap failed: 37: Operation already in progress" >&2; exit 37
                fi
                left=$(cat {str(refusals)!r})
                if [ "$left" -gt 0 ]; then
                    echo $((left - 1)) > {str(refusals)!r}
                    echo "Bootstrap failed: 5: Input/output error" >&2; exit 5
                fi
                echo registered > "$reg"; {start} ;;
            load) echo registered > "$reg"; {start} ;;
            kickstart)
                [ -f "$reg" ] || {{ echo "Could not find service" >&2; exit 113; }}
                [ "$2" = -k ] && {{ {start} }} ;;
        esac
        exit 0
        """,
    )


def test_start_registers_the_launch_agent_on_macos(sandbox: Sandbox) -> None:
    project = sandbox.project()
    sandbox.uname("Darwin", "arm64")
    _launchctl_stub(sandbox)
    custom = sandbox.home / "custom-home"
    res = sandbox.run(
        f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"', env={"KISS_HOME": str(custom)}
    )
    assert res.returncode == 0, res.stderr
    assert "Restarting the kiss-web LaunchAgent" in res.stdout
    assert "kiss-web is up" in res.stdout
    assert "WARNING" not in res.stdout
    plist = (sandbox.home / "Library/LaunchAgents/com.kiss.web-server.plist").read_text(
        encoding="utf-8"
    )
    assert f"<string>{project}/.venv/bin/kiss-web</string>" in plist
    assert f"<key>WorkingDirectory</key>\n    <string>{sandbox.workdir}</string>" in plist
    assert f"<string>{custom}/kiss-web-stderr.log</string>" in plist
    assert (
        f"</string>\n        <key>KISS_HOME</key>\n        <string>{custom}</string>\n    </dict>"
        in plist
    )
    uid = os.getuid()
    service = f"gui/{uid}/com.kiss.web-server"
    # No registration yet: none of another home's to leave alone (the first
    # print), bootout fails, nothing to drain, one bootstrap.
    assert sandbox.logged_calls() == [
        f"launchctl print {service}",
        f"launchctl bootout {service}",
        f"launchctl print {service}",
        f"launchctl enable {service}",
        f"launchctl bootstrap gui/{uid} {sandbox.home}/Library/LaunchAgents/"
        "com.kiss.web-server.plist",
        f"launchctl print {service}",
        f"launchctl kickstart {service}",
    ]
    assert (custom / ".kiss-web.fingerprint").exists()


def test_start_leaves_the_launch_agent_of_another_home_alone(sandbox: Sandbox) -> None:
    """launchd is the account's too: an install run with another ``$HOME``
    would boot the account's kiss-web out and register its own plist in its
    place (see the systemd test).  Nothing is booted out, nor written."""
    project = sandbox.project()
    sandbox.uname("Darwin", "arm64")
    account, daemon = _account_daemon(sandbox, project)
    registered = account / "Library/LaunchAgents/com.kiss.web-server.plist"
    service = f"gui/{os.getuid()}/com.kiss.web-server"
    # The account's launchd: it ends the account's daemon when asked to.
    sandbox.stub(
        "launchctl",
        f"""
        case "$1" in
            print) {_launchd_print(service, registered)} ;;
            bootout) kill {daemon.pid} ;;
        esac
        exit 0
        """,
    )
    res = sandbox.run(
        f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"; echo rc=$?',
        env={"KISS_WEB_START_TIMEOUT": "5"},
    )
    assert res.returncode == 0, res.stderr
    assert "rc=0" in res.stdout
    plist = sandbox.home / "Library/LaunchAgents/com.kiss.web-server.plist"
    assert (
        "WARNING: kiss-web was not restarted: this account's kiss-web service is "
        f"registered from {registered}, not from {plist}"
    ) in res.stdout
    assert "Restarting the kiss-web LaunchAgent" not in res.stdout
    assert "kiss-web is up" not in res.stdout
    assert sandbox.logged_calls() == [f"launchctl print {service}"]
    assert not plist.exists()
    assert daemon.poll() is None, "the account's kiss-web was stopped"
    assert _wait_port(sandbox.port)
    assert not (sandbox.home / ".kiss" / ".kiss-web.restart-stamp").exists()


def test_start_restarts_this_homes_launch_agent_under_another_spelling(sandbox: Sandbox) -> None:
    """launchd may name this ``$HOME``'s plist through a link: it is the same file."""
    project = sandbox.project()
    sandbox.uname("Darwin", "arm64")
    link = sandbox.root / "home-link"
    link.symlink_to(sandbox.home)
    # An earlier install wrote the plist and registered it.
    plist = sandbox.home / "Library/LaunchAgents/com.kiss.web-server.plist"
    plist.parent.mkdir(parents=True)
    plist.write_text("<plist/>\n", encoding="utf-8")
    _launchctl_stub(sandbox, plist=link / "Library/LaunchAgents/com.kiss.web-server.plist")
    (sandbox.root / "launchd.registered").write_text("registered", encoding="utf-8")
    res = sandbox.run(f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"')
    assert res.returncode == 0, res.stderr
    assert "WARNING" not in res.stdout
    assert "kiss-web is up" in res.stdout
    service = f"gui/{os.getuid()}/com.kiss.web-server"
    calls = sandbox.logged_calls()
    assert calls[:2] == [f"launchctl print {service}", f"launchctl bootout {service}"]
    assert f"launchctl bootstrap gui/{os.getuid()} {plist}" in calls
    assert f"<string>{project}/.venv/bin/kiss-web</string>" in plist.read_text(encoding="utf-8")


def test_start_macos_waits_for_the_old_daemon_before_bootstrapping(sandbox: Sandbox) -> None:
    """``launchctl bootout`` returns while the old daemon is still exiting
    and the label stays registered until it is gone; a bootstrap in that
    window is refused and a kickstart after it finds no service — the
    daemon was booted out and never came back ("WARNING: launchctl
    kickstart failed", then the full start timeout).  The block waits for
    launchd to drop the registration first."""
    project = sandbox.project()
    sandbox.uname("Darwin", "arm64")
    _launchctl_stub(sandbox, drain_probes=2)
    (sandbox.root / "launchd.registered").write_text("registered", encoding="utf-8")
    res = sandbox.run(f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"')
    assert res.returncode == 0, res.stderr
    assert "Waiting for the old kiss-web to exit..." in res.stdout
    assert "kiss-web is up" in res.stdout
    assert "WARNING" not in res.stdout
    calls = sandbox.logged_calls()
    uid = os.getuid()
    service = f"gui/{uid}/com.kiss.web-server"
    bootstrap = next(i for i, c in enumerate(calls) if c.startswith("launchctl bootstrap "))
    # Asked whose plist is registered, then polled the registration until it
    # was gone (present, present, gone), then registered the new plist.
    assert calls[:bootstrap] == [
        f"launchctl print {service}",
        f"launchctl bootout {service}",
        f"launchctl print {service}",
        f"launchctl print {service}",
        f"launchctl print {service}",
        f"launchctl enable {service}",
    ]
    assert calls[-1] == f"launchctl kickstart {service}"
    assert "kickstart -k" not in res.stdout


def test_start_macos_retries_a_refused_bootstrap(sandbox: Sandbox) -> None:
    project = sandbox.project()
    sandbox.uname("Darwin", "arm64")
    _launchctl_stub(sandbox, bootstrap_refusals=2)
    res = sandbox.run(f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"')
    assert res.returncode == 0, res.stderr
    assert "kiss-web is up" in res.stdout
    assert "WARNING" not in res.stdout
    bootstraps = [c for c in sandbox.logged_calls() if c.startswith("launchctl bootstrap ")]
    assert len(bootstraps) == 3
    assert not [c for c in sandbox.logged_calls() if c.startswith("launchctl load ")]


def test_start_macos_falls_back_to_load_when_every_bootstrap_is_refused(sandbox: Sandbox) -> None:
    project = sandbox.project()
    sandbox.uname("Darwin", "arm64")
    _launchctl_stub(sandbox, bootstrap_refusals=99)
    res = sandbox.run(f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"')
    assert res.returncode == 0, res.stderr
    assert "kiss-web is up" in res.stdout
    calls = sandbox.logged_calls()
    assert len([c for c in calls if c.startswith("launchctl bootstrap ")]) == 4
    assert (
        f"launchctl load -w {sandbox.home}/Library/LaunchAgents/com.kiss.web-server.plist" in calls
    )
    assert calls[-1] == f"launchctl kickstart gui/{os.getuid()}/com.kiss.web-server"


def test_start_macos_kickstarts_in_place_when_the_old_daemon_never_exits(
    sandbox: Sandbox,
) -> None:
    """Fail closed: a registration launchd will not drop
    is restarted (``kickstart -k``) rather than left booted out.  That
    restarts the OLD program, so the daemon is not confirmed to run from
    *project* (``KISS_WEB_SERVES`` stays empty: the old app directory
    must not be retired)."""
    project = sandbox.project()
    sandbox.uname("Darwin", "arm64")
    _launchctl_stub(sandbox, drain_probes=None)
    (sandbox.root / "launchd.registered").write_text("registered", encoding="utf-8")
    res = sandbox.run(
        f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"\n'
        'echo "serves=[$KISS_WEB_SERVES]"',
        env={"KISS_WEB_DRAIN_TIMEOUT": "2"},
    )
    assert res.returncode == 0, res.stderr
    assert (
        "WARNING: the old kiss-web has not exited after 2s; restarting it in place." in res.stdout
    )
    assert "kiss-web is up" in res.stdout
    assert "serves=[]" in res.stdout
    calls = sandbox.logged_calls()
    assert calls[-1] == f"launchctl kickstart -k gui/{os.getuid()}/com.kiss.web-server"
    assert not [c for c in calls if c.startswith("launchctl bootstrap ")]


def test_start_confirms_the_app_the_daemon_runs_from(sandbox: Sandbox) -> None:
    """A daemon that came up from *project* is confirmed (``KISS_WEB_SERVES``),
    and so is one already serving that exact runtime."""
    project = sandbox.project()
    sandbox.uname("Darwin", "arm64")
    _launchctl_stub(sandbox)
    res = sandbox.run(
        f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"\n'
        'echo "serves=[$KISS_WEB_SERVES]"\n'
        'KISS_WEB_SERVES=""\n'
        f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"\n'
        'echo "serves=[$KISS_WEB_SERVES]"'
    )
    assert res.returncode == 0, res.stderr
    assert "kiss-web is up" in res.stdout
    assert "kiss-web already serves this runtime; leaving it running." in res.stdout
    assert res.stdout.count(f"serves=[{project}]") == 2


def test_start_macos_without_kiss_home_omits_the_env_entry(sandbox: Sandbox) -> None:
    project = sandbox.project()
    sandbox.uname("Darwin", "arm64")
    sandbox.stub(
        "launchctl", '[ "$1" = kickstart ] && exit 1\n[ "$1" = print ] && exit 1\nexit 0\n'
    )
    res = sandbox.run(
        f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"',
        env={"KISS_WEB_START_TIMEOUT": "2"},
    )
    assert "WARNING: launchctl could not register" in res.stdout
    plist = (sandbox.home / "Library/LaunchAgents/com.kiss.web-server.plist").read_text(
        encoding="utf-8"
    )
    assert "KISS_HOME" not in plist
    assert "<string>/opt/homebrew/bin:" in plist


def test_start_macos_reports_a_failed_kickstart(sandbox: Sandbox) -> None:
    project = sandbox.project()
    sandbox.uname("Darwin", "arm64")
    # Registered after the bootstrap, but kickstart refuses.
    sandbox.stub(
        "launchctl",
        'case "$1" in print) [ -f "$HOME/reg" ]; exit $? ;; bootstrap) touch "$HOME/reg" ;; '
        "kickstart) exit 1 ;; esac\nexit 0\n",
    )
    res = sandbox.run(
        f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"',
        env={"KISS_WEB_START_TIMEOUT": "2"},
    )
    assert "WARNING: launchctl kickstart failed" in res.stdout
    assert "did not come up" in res.stdout
    calls = sandbox.logged_calls()
    assert [c for c in calls if c.startswith("launchctl bootstrap ")]
    assert calls[-1] == f"launchctl kickstart gui/{os.getuid()}/com.kiss.web-server"


@pytest.mark.parametrize("interactive", ["1", "0"])
def test_start_macos_warns_when_kiss_web_hosts_the_shell(
    sandbox: Sandbox, interactive: str
) -> None:
    """launchd keeps no record of which service forked a shell, so on macOS
    the parent chain is walked; a kiss-web ancestor and a human at the
    terminal get the closing-terminal notice."""
    project = sandbox.project()
    sandbox.uname("Darwin", "arm64")
    _launchctl_stub(sandbox)
    # A ``ps`` that reports kiss-web two hops up from any pid asked about.
    sandbox.stub(
        "ps",
        'case "$4" in 4242) [ "$2" = command= ] && echo "/x/.venv/bin/kiss-web" || echo 1 ;; '
        '*) [ "$2" = command= ] && echo bash || echo 4242 ;; esac\n',
        log=False,
    )
    log = sandbox.home / "install.log"
    res = sandbox.run(
        f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"',
        env={"_KISS_INTERACTIVE": interactive, "LOG_FILE": str(log)},
    )
    assert res.returncode == 0, res.stderr
    assert "kiss-web is up" in res.stdout
    notice = (
        "   kiss-web hosts this terminal, so it closes with the daemon;\n"
        f"   the install carries on and its remaining output is in {log}.\n"
    )
    assert (notice in res.stdout) is (interactive == "1")


def test_start_reports_a_daemon_that_never_comes_up(sandbox: Sandbox) -> None:
    project = sandbox.project()
    sandbox.uname("Linux")
    sandbox.stub("systemctl", '[ "$*" = "--user start kiss-web.service" ] && exit 1\nexit 0\n')
    sandbox.stub("loginctl", "")
    kiss_home = sandbox.home / ".kiss"
    (kiss_home / "sorcar-local.json").write_text("{}", encoding="utf-8")
    res = sandbox.run(
        f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"; echo rc=$?',
        env={"KISS_WEB_START_TIMEOUT": "2"},
    )
    assert "WARNING: systemctl start failed" in res.stdout
    assert "WARNING: kiss-web did not come up within 2s" in res.stdout
    assert res.stdout.endswith("rc=0\n")
    assert not (kiss_home / ".kiss-web.fingerprint").exists()
    assert not (kiss_home / ".kiss-web.restart-stamp").exists()
    # The stale endpoint file of the old daemon is left in place.
    assert (kiss_home / "sorcar-local.json").read_text() == "{}"


# --------------------------------------------------------------------------
# write_kiss_web_plist / write_kiss_web_unit: escaping
# --------------------------------------------------------------------------


def test_plist_escapes_xml_special_characters(sandbox: Sandbox) -> None:
    plist = sandbox.root / "agent.plist"
    res = sandbox.run(
        f'write_kiss_web_plist "{plist}" "/opt/a&b/kiss-web" "/work/<dir>" "/home/\\"q\\""',
        env={"KISS_HOME": "/home/it's"},
    )
    assert res.returncode == 0, res.stderr
    text = plist.read_text(encoding="utf-8")
    assert "<string>/opt/a&amp;b/kiss-web</string>" in text
    assert "<string>/work/&lt;dir&gt;</string>" in text
    assert "<string>/home/&quot;q&quot;/kiss-web-stdout.log</string>" in text
    assert "<key>KISS_HOME</key>\n        <string>/home/it&apos;s</string>" in text
    # launchd coalesces the timers of a job that is not Interactive.
    assert "<key>ProcessType</key>\n    <string>Interactive</string>" in text
    if shutil.which("plutil"):
        lint = subprocess.run(["plutil", "-lint", str(plist)], capture_output=True, text=True)
        assert lint.returncode == 0, lint.stdout + lint.stderr


def test_unit_escapes_percent_and_backslash(sandbox: Sandbox) -> None:
    unit = sandbox.root / "kiss-web.service"
    res = sandbox.run(
        f'write_kiss_web_unit "{unit}" "/opt/100%/kiss-web" "/work/back\\\\slash" "/home/x"',
        env={"KISS_HOME": "/home/50%"},
    )
    assert res.returncode == 0, res.stderr
    text = unit.read_text(encoding="utf-8")
    assert "ExecStart=/opt/100%%/kiss-web\n" in text
    assert "WorkingDirectory=/work/back\\\\slash\n" in text
    assert (
        "Environment=KISS_HOME=/home/50%%\nStandardOutput=append:/home/x/kiss-web-stdout.log\n"
        in text
    )


def test_unit_escapes_newlines(sandbox: Sandbox) -> None:
    unit = sandbox.root / "kiss-web.service"
    res = sandbox.run(
        f'write_kiss_web_unit "{unit}" "/opt/kiss-web" "$(printf \'/work/two\\nlines\')" "/home/x"'
    )
    assert res.returncode == 0, res.stderr
    assert "WorkingDirectory=/work/two\\nlines\n" in unit.read_text(encoding="utf-8")


# --------------------------------------------------------------------------
# Review-driven cases: the restart lock, previous homes, old
# daemons, best-effort failures
# --------------------------------------------------------------------------



def test_start_yields_to_a_live_restart_lock_holder(sandbox: Sandbox) -> None:
    """A ``.kiss-web.restart.lock`` with a live owner (another installer) wins."""
    project = sandbox.project()
    sandbox.uname("Linux")
    sandbox.stub("systemctl", _SYSTEMD_STUB)
    holder = subprocess.Popen(["sleep", "60"])
    kiss_home = sandbox.home / ".kiss"
    lock = kiss_home / ".kiss-web.restart.lock"
    lock.write_text(json.dumps({"pid": holder.pid, "token": "window"}), encoding="utf-8")
    try:
        res = sandbox.run(f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"')
    finally:
        holder.kill()
    assert "Another installer is restarting kiss-web" in res.stdout
    assert sandbox.logged_calls() == []
    assert json.loads(lock.read_text(encoding="utf-8"))["token"] == "window"


def test_start_breaks_a_lock_left_by_a_dead_process_and_releases_its_own(sandbox: Sandbox) -> None:
    project = sandbox.project()
    sandbox.uname("Linux")
    sandbox.stub("systemctl", _SYSTEMD_STUB)
    sandbox.stub("loginctl", "")
    dead = subprocess.Popen(["true"])
    dead.wait()
    kiss_home = sandbox.home / ".kiss"
    lock = kiss_home / ".kiss-web.restart.lock"
    lock.write_text(json.dumps({"pid": dead.pid, "token": "gone"}), encoding="utf-8")
    res = sandbox.run(f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"')
    assert "kiss-web is up" in res.stdout, res.stdout
    assert not lock.exists()
    # A lock without a readable owner may be one another installer has just
    # created and not yet written: it is respected for two minutes.
    lock.write_text("", encoding="utf-8")
    res = sandbox.run(f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"')
    assert "Another installer is restarting kiss-web" in res.stdout
    assert lock.exists()
    stale = time.time() - 3 * 60
    os.utime(lock, (stale, stale))
    res = sandbox.run(f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"')
    assert "already serves this runtime" in res.stdout
    assert not lock.exists()


def test_start_asks_the_daemon_of_the_previous_service_home(sandbox: Sandbox) -> None:
    """A busy daemon that an earlier install ran under another KISS_HOME is probed."""
    project = sandbox.project()
    sandbox.uname("Linux")
    sandbox.stub("systemctl", _SYSTEMD_STUB)
    old_home = sandbox.home / "old%home"
    old_home.mkdir()
    unit = sandbox.home / ".config/systemd/user/kiss-web.service"
    unit.parent.mkdir(parents=True)
    # An argument after the launcher (older units) and a %-containing
    # home escaped as %%.
    unit.write_text(
        f"[Service]\nExecStart=/nowhere/kiss-web --workdir /x\n"
        f"Environment=KISS_HOME={str(old_home).replace('%', '%%')}\n",
        encoding="utf-8",
    )
    res = asyncio.run(
        _run_with_busy_daemon(
            sandbox,
            old_home / "sorcar-local.json",
            f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"',
        )
    )
    assert "restart deferred" in res.stdout
    assert sandbox.logged_calls() == []


def test_start_asks_the_daemon_of_the_previous_runtime_brand_home(sandbox: Sandbox) -> None:
    """The old service's runtime resolves its own home (a brand's, say) — probed too."""
    project = sandbox.project()
    old_project = sandbox.project("kiss&old")
    sandbox.uname("Darwin")
    sandbox.stub("launchctl", "")
    brand_home = sandbox.home / ".oldbrand"
    brand_home.mkdir()
    # The old runtime's python reports the brand home when KISS_HOME is unset.
    python = old_project / ".venv/bin/python"
    python.write_text(f"#!/bin/bash\necho {str(brand_home)!r}\n", encoding="utf-8")
    plist = sandbox.home / "Library/LaunchAgents/com.kiss.web-server.plist"
    plist.parent.mkdir(parents=True)
    plist.write_text(
        "<plist><dict>\n    <key>ProgramArguments</key>\n    <array>\n"
        f"        <string>{str(old_project).replace('&', '&amp;')}/.venv/bin/kiss-web</string>\n"
        "    </array>\n</dict></plist>\n",
        encoding="utf-8",
    )
    res = asyncio.run(
        _run_with_busy_daemon(
            sandbox,
            brand_home / "sorcar-local.json",
            f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"',
        )
    )
    assert "restart deferred" in res.stdout
    assert sandbox.logged_calls() == []


async def _old_daemon_handler(ws: ServerConnection) -> None:
    assert json.loads(await ws.recv())["type"] == "activeTasksQuery"
    await ws.send(json.dumps({"type": "error", "text": "Unknown command: activeTasksQuery"}))


def test_start_defers_for_a_daemon_too_old_to_report_its_tasks(sandbox: Sandbox) -> None:
    project = sandbox.project()
    sandbox.uname("Linux")
    sandbox.stub("systemctl", _SYSTEMD_STUB)
    res = asyncio.run(_run_with_busy_daemon(
        sandbox, sandbox.home / ".kiss" / "sorcar-local.json",
        f'start_kiss_web_daemon "{project}" "{sandbox.workdir}"', handler=_old_daemon_handler,
    ))
    assert "restart deferred" in res.stdout
    assert sandbox.logged_calls() == []



def test_unit_escapes_a_trailing_newline(sandbox: Sandbox) -> None:
    res = sandbox.run("printf '[%s]' \"$(unit_escape $'/work/end\\n')\"")
    assert res.stdout == "[/work/end\\n]"


def test_restart_lock_is_released_by_the_exit_trap_on_abort(sandbox: Sandbox) -> None:
    """``install.sh``'s EXIT trap releases a held lock (Ctrl-C twice exits 130).

    The abort is also recorded for the web app's notice, with the step
    it happened in.
    """
    trap_block = install_sh_block("kiss-exit-trap")
    lock = sandbox.home / ".kiss-web.restart.lock"
    problems = sandbox.root / "problems"
    res = sandbox.run(
        f'PROGRESS_FILE="{sandbox.root}/progress"\nPROBLEMS_FILE="{problems}"\n'
        f'CURRENT_STEP="[2/5] Building"\n{trap_block}\n'
        f'acquire_kiss_web_restart_lock "{lock}"\n'
        '[ -f "$KISS_WEB_RESTART_LOCK_HELD" ] && echo held\nexit 130\n'
    )
    assert res.returncode == 130
    assert res.stdout == "held\n"
    assert not lock.exists()
    assert problems.read_text() == (
        "ERROR: the install stopped with status 130 during: [2/5] Building\n"
    )
