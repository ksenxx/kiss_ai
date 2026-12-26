# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The curl bootstrap on a machine that has no git.

On a Mac with neither Xcode nor the Command Line Tools ``/usr/bin/git``
is a stub.  ``scripts/install.sh`` has to get KISS Sorcar onto such a
Mac without bringing up the installer of Apple's developer tools: no
``xcode-select --install`` and no Homebrew bootstrap, whose installer
installs them too.  It downloads the repository as a zip archive and
hands over to the ``install.sh`` in it.

The test runs the real ``scripts/install.sh`` with a home directory of
its own and, first on ``PATH``, the commands of such a Mac: a ``git``
that fails the way the stub does once ``DEVELOPER_DIR`` is set, an
``xcode-select`` that knows no developer directory, and no ``brew``.
``curl`` is a script that delivers an archive the test prepared, not
GitHub's (the tests use no network); it and ``xcode-select`` record how
they were called.

An Ubuntu desktop ships neither git nor curl, and the daemon's Update
button, which runs the bootstrap there, has no terminal for ``sudo`` to
ask a password in: the second test runs the bootstrap on a ``PATH`` of
such a machine, where ``wget`` delivers the archive.
"""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from kiss.core.macos_developer_tools import COMMAND_LINE_TOOLS_DIR
from kiss.tests.conftest import posix_only

BOOTSTRAP = Path(__file__).resolve().parents[4] / "scripts" / "install.sh"
ARCHIVE_URL = "https://github.com/ksenxx/kiss_ai/archive/refs/heads/main.zip"

# What the bootstrap runs on Linux besides the commands a test stands in for.
LINUX_TOOLS = ("bash", "cat", "head", "mkdir", "mv", "perl", "rm", "sed", "sleep", "unzip", "wc")

pytestmark = [
    posix_only("runs the real bash bootstrap scripts/install.sh"),
    pytest.mark.skipif(shutil.which("unzip") is None, reason="the bootstrap unpacks with unzip"),
]


def write_command(bin_dir: Path, name: str, script: str) -> None:
    """Write the command *name* running *script* into *bin_dir*."""
    command = bin_dir / name
    command.write_text(f"#!/bin/bash\n{script}\n")
    command.chmod(0o755)


def test_mac_without_git_installs_from_the_zip_archive(tmp_path: Path) -> None:
    """No git: the archive is downloaded, and nothing that installs developer tools is run."""
    home = tmp_path / "home"
    bin_dir = tmp_path / "bin"
    home.mkdir()
    bin_dir.mkdir()
    calls = tmp_path / "calls.txt"
    archive = tmp_path / "prepared.zip"
    with zipfile.ZipFile(archive, "w") as prepared:
        prepared.writestr(
            "kiss_ai-main/install.sh",
            '#!/bin/bash\necho "DEVELOPER_DIR=${DEVELOPER_DIR:-}" > "$HOME/handed-over.txt"\n',
        )
    write_command(bin_dir, "uname", "echo Darwin")
    write_command(bin_dir, "git", 'echo "xcrun: error: missing DEVELOPER_DIR path" >&2\nexit 1')
    write_command(
        bin_dir, "xcode-select", f'echo "xcode-select $*" >> "{calls}"\n[ "$1" != -p ] || exit 2'
    )
    write_command(
        bin_dir, "curl", f'echo "curl $*" >> "{calls}"\n[ "$2" != -o ] || cp "{archive}" "$3"'
    )
    run = ["bash", str(BOOTSTRAP)]
    env = {"HOME": str(home), "PATH": f"{bin_dir}:/usr/bin:/bin:/usr/sbin:/sbin"}
    result = subprocess.run(
        run, cwd=tmp_path, env=env, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=120, check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Continuing without git: KISS Sorcar is downloaded as a zip archive instead." in output
    # The installer from the archive ran, with the developer-tool stubs silenced.
    handed_over = (home / "handed-over.txt").read_text()
    assert handed_over == f"DEVELOPER_DIR={COMMAND_LINE_TOOLS_DIR}\n"
    assert (home / ".kiss" / "kiss_ai" / "install.sh").is_file()
    assert not (home / ".kiss" / "main.zip").exists()
    # One question to xcode-select (is there a developer directory?) and
    # one download: no ``xcode-select --install``, no Homebrew installer.
    assert calls.read_text().splitlines() == [
        "xcode-select -p",
        "curl -L -o main.zip -f --connect-timeout 30 --speed-limit 1024 --speed-time 60"
        f" --retry 2 {ARCHIVE_URL}",
    ]
    # A download that fails (an HTTP error, a stall) leaves the copy that is
    # installed as it was, and nothing of its own behind.
    write_command(bin_dir, "curl", "exit 22")
    result = subprocess.run(
        run, cwd=tmp_path, env=env, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert (home / ".kiss" / "kiss_ai" / "install.sh").is_file()
    assert sorted(p.name for p in (home / ".kiss").iterdir()) == [".update.lock", "kiss_ai"]


def test_linux_without_git_and_curl_downloads_the_archive_with_wget(tmp_path: Path) -> None:
    """No git, no curl, no package manager to ask: wget downloads the archive."""
    home = tmp_path / "home"
    bin_dir = tmp_path / "bin"
    home.mkdir()
    bin_dir.mkdir()
    calls = tmp_path / "calls.txt"
    archive = tmp_path / "prepared.zip"
    with zipfile.ZipFile(archive, "w") as prepared:
        prepared.writestr(
            "kiss_ai-main/install.sh", '#!/bin/bash\necho ran > "$HOME/handed-over.txt"\n'
        )
    for tool in LINUX_TOOLS:
        (bin_dir / tool).symlink_to(shutil.which(tool) or tool)
    write_command(bin_dir, "uname", "echo Linux")
    write_command(bin_dir, "wget", f'echo "wget $*" >> "{calls}"\ncat "{archive}" > "$3"')
    # What a run that was interrupted left is removed; a directory of the
    # user's that merely has a name like it, or an old unpacked tree, stays.
    (home / ".kiss" / "kiss_ai-main").mkdir(parents=True)
    (home / ".kiss" / "kiss_ai-main" / "install.sh").write_text("stale\n")
    (home / ".kiss" / "kiss_ai.new.1" / "kiss_ai").mkdir(parents=True)
    (home / ".kiss" / "kiss_ai.new.1" / ".kiss-install-staging").touch()
    (home / ".kiss" / "kiss_ai.new.backup").mkdir()
    (home / ".kiss" / "kiss_ai.new.backup" / "draft.txt").write_text("mine\n")
    run = ["bash", str(BOOTSTRAP)]
    env = {"HOME": str(home), "PATH": str(bin_dir), "KISS_DOWNLOAD_STALL_SECONDS": "2"}
    result = subprocess.run(
        run, cwd=tmp_path, env=env, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=120, check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "No supported package manager found; cannot install git automatically." in output
    assert (home / "handed-over.txt").read_text() == "ran\n"
    assert not (home / ".kiss" / "main.zip").exists()
    assert calls.read_text().splitlines() == [
        f"wget -q -O main.zip --tries=3 --timeout=60 {ARCHIVE_URL}"
    ]
    kept = [".update.lock", "kiss_ai", "kiss_ai-main", "kiss_ai.new.backup"]
    assert sorted(p.name for p in (home / ".kiss").iterdir()) == kept
    assert (home / ".kiss" / "kiss_ai.new.backup" / "draft.txt").read_text() == "mine\n"
    # A download that trickles in (a byte a second, never ending: wget's own
    # --timeout never fires) is ended, and the copy installed stays.
    write_command(bin_dir, "wget", 'while :; do printf x >> "$3"; sleep 1; done')
    result = subprocess.run(
        run, cwd=tmp_path, env=env, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert "The download is slower than 1 KiB/s; giving up." in result.stderr
    assert (home / ".kiss" / "kiss_ai" / "install.sh").is_file()
    assert sorted(p.name for p in (home / ".kiss").iterdir()) == kept
