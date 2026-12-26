# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the Windows setup program.

``scripts/build-windows-exe.sh`` is run for real against this checkout
(it builds on macOS and Linux too, with NSIS's ``makensis``) and the
setup program it writes is unpacked with 7-Zip, which reads what the
program would write into ``%USERPROFILE%\\.kiss\\kiss_pkg``: the payload
and the uninstaller.  The payload must be the one the Mac package
carries, as ``scripts/installer-payload.sh`` stages it.

The tests that build are skipped where ``makensis`` or 7-Zip (``7zz``
or ``7z``) is not installed.

Not run here: the setup program itself.  It needs Windows, downloads
Git, uv, Python and Chromium and replaces the user's kiss-web daemon.
Its ``setup.ps1`` is run with PowerShell (``pwsh``, skipped without it)
against a stand-in install.sh, this machine's bash as the Git found and
a local server as Git's releases.
"""

from __future__ import annotations

import http.server
import json
import os
import shlex
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import NamedTuple

import pytest

from kiss import __version__
from kiss.tests.conftest import posix_only

pytestmark = posix_only("runs the bash build script and installer-payload.sh")

REPO = Path(__file__).resolve().parents[4]
BUILD = REPO / "scripts" / "build-windows-exe.sh"
SEVEN_ZIP = shutil.which("7zz") or shutil.which("7z")


class Setup(NamedTuple):
    """A built setup program: the file, what 7-Zip unpacked from it, the build's output."""

    file: Path
    unpacked: Path
    output: str


def build(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    """Run the build script with *args*."""
    bash = shutil.which("bash") or "bash"
    return subprocess.run(
        [bash, str(BUILD), *args], capture_output=True, text=True, timeout=300, env=env, check=False
    )


def files(root: Path) -> dict[str, int]:
    """The files under *root* by relative path, with their sizes; no ``$PLUGINSDIR`` of 7-Zip."""
    return {
        path.relative_to(root).as_posix(): path.stat().st_size
        for path in root.rglob("*")
        if path.is_file() and not path.relative_to(root).parts[0].startswith("$")
    }


@pytest.fixture(scope="module")
def setup_program(tmp_path_factory: pytest.TempPathFactory) -> Setup:
    """The setup program of this checkout, built and unpacked once per module."""
    if not (shutil.which("makensis") and SEVEN_ZIP):
        pytest.skip("building and unpacking the setup program needs makensis (NSIS) and 7-Zip")
    root = tmp_path_factory.mktemp("windows-exe")
    file = root / "out" / "setup.exe"
    result = build("-o", str(file))
    assert result.returncode == 0, result.stdout + result.stderr
    subprocess.run(
        [SEVEN_ZIP, "x", "-y", f"-o{root / 'unpacked'}", str(file)], check=True, capture_output=True
    )
    return Setup(file, root / "unpacked", result.stdout)


def test_setup_program_holds_the_app_with_its_installer(setup_program: Setup) -> None:
    """It is a Windows program that unpacks what install.sh installs, install.sh and the commit."""
    assert setup_program.file.read_bytes()[:2] == b"MZ"
    assert f"KISS Sorcar {__version__}" in setup_program.output
    assert "It is not signed" in setup_program.output
    root = setup_program.unpacked
    for name in (
        "install.sh",
        "scripts/install.sh",
        "scripts/windows-exe/setup.ps1",
        "pyproject.toml",
        "uv.lock",
        "src/kiss/__init__.py",
    ):
        assert (root / name).is_file(), name
    for name in ("install.sh", "src/kiss/core/_version.py"):
        assert (root / name).read_bytes() == (REPO / name).read_bytes(), name
    assert (root / "uninstall.exe").read_bytes()[:2] == b"MZ"
    if (REPO / ".git").exists():
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True
        ).stdout.strip()
        assert (root / "src/kiss/core/_commit.txt").read_text().strip() == head != ""
    assert not (root / "src/kiss/tests").exists()
    assert sorted(p.name for p in (root / "src/kiss/webapp").iterdir()) == ["media"]
    assert sorted(p.name for p in root.iterdir() if not p.name.startswith("$")) == [
        "Dockerfile",
        "LICENSE",
        "README.md",
        "install.sh",
        "pyproject.toml",
        "rsorcar",
        "scripts",
        "sorcar-docker",
        "src",
        "uninstall.exe",
        "uv.lock",
    ]
    for excluded in ("installers", ".git", "node_modules", "__pycache__"):
        assert not list(root.rglob(excluded)), excluded


def test_payload_is_the_one_the_mac_package_carries(setup_program: Setup, tmp_path: Path) -> None:
    """The setup program unpacks the files ``stage_payload`` stages, and its uninstaller."""
    staged = tmp_path / "staged"
    script = (
        f"PROJECT_DIR={shlex.quote(str(REPO))}\n"
        'die() { echo "$*" >&2; exit 1; }\n'
        '. "$PROJECT_DIR/scripts/installer-payload.sh"\n'
        f"stage_payload {shlex.quote(str(staged))}\n"
    )
    subprocess.run(["bash", "-c", script], check=True, capture_output=True, timeout=120)
    unpacked = files(setup_program.unpacked)
    assert unpacked.pop("uninstall.exe") > 0
    assert unpacked == files(staged)
    assert not Path(f"{staged}.files").exists()


def test_help_prints_the_usage() -> None:
    """``-h`` prints the options and builds nothing."""
    result = build("-h")
    assert result.returncode == 0
    assert result.stdout.startswith("Build the Windows setup program of KISS Sorcar.")
    for option in ("scripts/build-windows-exe.sh [-o EXE]", "--output", "--help"):
        assert option in result.stdout
    assert result.stdout.rstrip().endswith("print this text")


@pytest.mark.parametrize(
    ("args", "message"),
    [(["--bogus"], "unknown argument: --bogus"), (["-o"], "-o needs a value")],
)
def test_bad_arguments_are_refused(args: list[str], message: str) -> None:
    """A wrong command line stops with its reason before anything is built."""
    result = build(*args)
    assert result.returncode == 1
    assert f"build-windows-exe.sh: {message}" in result.stderr
    assert "Built" not in result.stdout


def test_build_without_makensis_says_what_to_install(tmp_path: Path) -> None:
    """Without NSIS the build stops at once and names the package to install."""
    # A PATH of the two programs the script runs before it looks for makensis.
    tools = tmp_path / "tools"
    tools.mkdir()
    for tool in ("dirname", "sed"):
        (tools / tool).symlink_to(shutil.which(tool) or tool)
    output = tmp_path / "out" / "setup.exe"
    result = build("-o", str(output), env={"PATH": str(tools), "HOME": str(tmp_path)})
    assert result.returncode == 1
    assert "build-windows-exe.sh: makensis not found: install NSIS" in result.stderr
    assert "Built" not in result.stdout
    assert not output.parent.exists()


PWSH = shutil.which("pwsh") or shutil.which("powershell")
needs_pwsh = pytest.mark.skipif(PWSH is None, reason="runs setup.ps1 with PowerShell")


def run_setup(
    root: Path,
    install_sh: str,
    git_bash: bool = True,
    args: tuple[str, ...] = (),
    cwd: Path | None = None,
    prelude: str = "",
    **env: str,
) -> subprocess.Popen[str]:
    """Start a copy of ``setup.ps1`` with *args* in *cwd*; its payload is under *root*.

    The payload's install.sh is *install_sh*.  The Git it finds is
    *root*/git, with this machine's bash as its ``bin/bash.exe`` when
    *git_bash*; the profile is *root*/profile and TEMP is *root*/temp.
    *env* adds to this process's environment, which has no ``KISS_HOME`` unless *env* names one.
    *prelude*, when given, is PowerShell run first in the same session
    (``$setup`` is the script's path), e.g. a breakpoint on it.
    """
    script = root / "payload" / "scripts" / "windows-exe" / "setup.ps1"
    script.parent.mkdir(parents=True)
    shutil.copy(REPO / "scripts" / "windows-exe" / "setup.ps1", script)
    (root / "payload" / "install.sh").write_text(install_sh)
    (root / "git").mkdir()
    if git_bash:
        (root / "git" / "bin").mkdir()
        (root / "git" / "bin" / "bash.exe").symlink_to(shutil.which("bash") or "/bin/bash")
    for name in ("profile", "temp"):
        (root / name).mkdir(exist_ok=True)
    base = {"USERPROFILE": str(root / "profile"), "TEMP": str(root / "temp")}
    start = script
    if prelude:
        start = root / "payload" / "run.ps1"
        start.write_text(f"$setup = '{script}'\n{prelude}\n& $setup @args\nexit $LASTEXITCODE\n")
    return subprocess.Popen(
        [str(PWSH), "-NoProfile", "-NonInteractive", "-File", str(start)]
        + ["-GitDir", str(root / "git"), *args],
        env={**{k: v for k, v in os.environ.items() if k != "KISS_HOME"}, **base, **env},
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


@needs_pwsh
def test_setup_runs_install_sh_in_the_workdir_of_the_home_it_restarts(tmp_path: Path) -> None:
    """The record of KISS_HOME (else of the profile) names the directory, read literally."""
    stock, custom = tmp_path / "stock", tmp_path / "proj[1]"
    stock.mkdir()
    custom.mkdir()
    state = tmp_path / "profile" / ".kiss"
    state.mkdir(parents=True)
    # The record is being replaced as the setup starts: its staged copy
    # stands beside it and is published a moment later.
    staged = state / ".kiss-web-service.json-0123456789abcdef0123456789abcdef"
    staged.write_text(json.dumps({"workdir": str(stock)}))
    install = 'echo "workdir=$PWD home=$KISS_HOME"; printf "caf\\303\\251\\n"; exit 7\n'
    setup = run_setup(tmp_path / "a", install, USERPROFILE=str(tmp_path / "profile"))
    time.sleep(0.8)
    staged.replace(state / "kiss-web-service.json")
    output = setup.communicate(timeout=60)[0]
    assert setup.returncode == 7, output
    assert f"workdir={stock} home=\ncaf\n" in output
    # A relative KISS_HOME is one of the directory the setup starts in,
    # for the setup and for install.sh, which starts elsewhere.
    home = tmp_path / "home"
    home.mkdir()
    (home / "kiss-web-service.json").write_text(json.dumps({"workdir": str(custom)}))
    setup = run_setup(
        tmp_path / "b", install, cwd=tmp_path, USERPROFILE=str(state.parent), KISS_HOME="home"
    )
    output = setup.communicate(timeout=60)[0]
    assert f"workdir={custom} home={home}\n" in output, output


@needs_pwsh
def test_setup_returns_when_install_sh_exits_leaving_its_output_open(tmp_path: Path) -> None:
    """A process install.sh leaves running with its output does not keep the setup waiting."""
    pid = tmp_path / "pid"
    install = f'sleep 300 & echo $! > "{pid}"; echo installed; exit 0\n'
    started = time.monotonic()
    setup = run_setup(tmp_path, install)
    try:
        output = setup.communicate(timeout=60)[0]
    finally:
        setup.kill()
        os.kill(int(pid.read_text()), signal.SIGKILL)
    assert setup.returncode == 0, output
    assert "installed" in output
    assert time.monotonic() - started < 45


class _GitReleases(http.server.BaseHTTPRequestHandler):
    """Git for Windows' releases: the latest is a tag whose archive is no program.

    Under ``/slow`` the archive's body comes a byte every 0.2 s, for a minute;
    under ``/hang`` it is a script that records its pid and sleeps; under
    ``/unpack`` one that unpacks a Git (this machine's bash) and, as a
    concurrent setup may, removes the empty directory in its way.
    """

    def do_GET(self) -> None:
        """Redirect ``latest`` to the tag; serve the tag page and the archive."""
        prefix = "/" + self.path.split("/")[1]
        prefix = prefix if prefix in ("/slow", "/hang", "/unpack") else ""
        if self.path == f"{prefix}/latest":
            self.send_response(302)
            tag = f"http://{self.headers['Host']}{prefix}/tag/v2.52.0.windows.2"
            self.send_header("Location", tag)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        slow = prefix == "/slow" and "/download/" in self.path
        body = b"not a program"
        if prefix == "/hang" and "/download/" in self.path:
            body = b'#!/bin/sh\necho $$ > "$USERPROFILE/unpack.pid"\nexec sleep 60\n'
        if prefix == "/unpack" and "/download/" in self.path:
            bash = (shutil.which("bash") or "/bin/bash").encode()
            body = (
                b'#!/bin/sh\nd="${1#-o}"\nmkdir -p "$d/bin"\n'
                b"ln -s " + bash + b' "$d/bin/bash.exe"\nrmdir "${d%.partial-*}"\n'
            )
        self.send_response(200)
        self.send_header("Content-Length", "300" if slow else str(len(body)))
        self.end_headers()
        if not slow:
            self.wfile.write(body)
            return
        for _ in range(300):
            try:
                self.wfile.write(b"x")
                self.wfile.flush()
            except OSError:
                return
            time.sleep(0.2)

    def log_message(self, format: str, *args: object) -> None:
        """Log nothing."""


@needs_pwsh
def test_setup_without_git_leaves_no_download_when_unpacking_fails(tmp_path: Path) -> None:
    """The archive is the run's own and removed, no partial Git is left, both steps are bounded.

    The extractor that never ends is a script the server sends; a
    breakpoint makes it executable (Windows runs a downloaded .exe as
    it is).  Unpacking a real archive needs Windows: not run here.
    """
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _GitReleases)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    # Another setup's download, under the name every run once shared.
    other = tmp_path / "a" / "temp" / "kiss-portable-git.7z.exe"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"theirs")
    try:
        setup = run_setup(tmp_path / "a", "exit 0\n", git_bash=False, args=("-GitReleases", base))
        output = setup.communicate(timeout=120)[0]
        started = time.monotonic()
        slow = run_setup(
            tmp_path / "b",
            "exit 0\n",
            git_bash=False,
            args=("-GitReleases", f"{base}/slow", "-DownloadSeconds", "2"),
        )
        slow_output = slow.communicate(timeout=60)[0]
        # Makes the downloaded archive executable just before it is run.
        executable = (
            "Set-PSBreakpoint -Script $setup -Command New-Object -Action {"
            " if ($archive -and (Test-Path -LiteralPath $archive)) { chmod u+x $archive } }"
            " | Out-Null"
        )
        hang_started = time.monotonic()
        hang = run_setup(
            tmp_path / "c",
            "exit 0\n",
            git_bash=False,
            args=("-GitReleases", f"{base}/hang", "-UnpackSeconds", "1"),
            prelude=executable,
        )
        hang_output = hang.communicate(timeout=60)[0]
        unpack = run_setup(
            tmp_path / "d",
            'echo "installed with $BASH"\n',
            git_bash=False,
            args=("-GitReleases", f"{base}/unpack"),
            prelude=executable,
        )
        unpack_output = unpack.communicate(timeout=60)[0]
    finally:
        server.shutdown()
    assert setup.returncode == 1, output
    archive = f"{base}/download/v2.52.0.windows.2/PortableGit-2.52.0.2-64-bit.7z.exe"
    assert f"Downloading Git for Windows from {archive}" in output
    assert "ERROR: Git for Windows could not be installed" in output
    assert list(other.parent.iterdir()) == [other] and other.read_bytes() == b"theirs"
    names = sorted(p.name for p in other.parent.parent.iterdir())
    assert names == ["git", "payload", "profile", "temp"]
    assert slow.returncode == 1, slow_output
    assert "the download did not finish within 2 seconds" in slow_output
    assert time.monotonic() - started < 30
    assert list((tmp_path / "b" / "temp").iterdir()) == []
    assert hang.returncode == 1, hang_output
    assert "unpacking Git for Windows took longer than 1 seconds" in hang_output
    assert time.monotonic() - hang_started < 30
    pid = int((tmp_path / "c" / "profile" / "unpack.pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert list((tmp_path / "c" / "temp").iterdir()) == []
    assert list((tmp_path / "c" / "git").iterdir()) == []
    assert sorted(p.name for p in (tmp_path / "c").iterdir()) == names
    # The Git unpacked is published although the directory it replaces
    # vanished meanwhile, and install.sh runs with it.
    assert unpack.returncode == 0, unpack_output
    assert "installed with " in unpack_output
    assert (tmp_path / "d" / "git" / "bin" / "bash.exe").exists()
    assert list((tmp_path / "d" / "temp").iterdir()) == []
    assert sorted(p.name for p in (tmp_path / "d").iterdir()) == names
