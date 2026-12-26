# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``install.sh`` must install ``rsorcar`` and ``sorcar-docker`` launchers
into ``$BIN_DIR`` the same way it installs the ``sorcar`` CLI: a thin
wrapper script that ``exec``s the real command.

The critical semantic: both repo-root scripts locate their own directory
(``dirname "$0"`` / ``BASH_SOURCE``) and treat it as the KISS Sorcar
checkout — ``rsorcar`` deploys the folder in which the script is actually
present, and ``sorcar-docker`` builds the Docker image from that folder.  A
symlink or a copy placed in ``~/.local/bin`` would make them resolve
``~/.local/bin`` instead of the checkout.  The launcher must therefore be a
wrapper that invokes the *real* script inside the checkout, so the script's
self-resolved directory stays the checkout.

The tests below extract the ``kiss-repo-launchers`` block verbatim from
``install.sh`` and run it for real in a sandbox: they install a launcher
for a fake checkout script, execute the launcher from an unrelated
working directory, and assert the script resolves its own directory to
the checkout (never the bin dir) and receives its arguments unchanged.
``PROJECT_DIR``, ``BIN_DIR`` and the kind of install reach the harness
through the environment, never spliced into its text, so any path is safe.

The launchers are a developer's (``install.sh --dev``): a customer's
install has no checkout for them to start, and removes the ones an
earlier install left.
"""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest

from kiss.tests.conftest import posix_only
from kiss.tests.scripts.test_install_app_script import extract_block

# install.sh refuses every OS but Darwin/Linux, and the launchers it installs
# are executable shebang wrappers.
pytestmark = posix_only("install.sh bash launcher wrappers (shebang + chmod +x)")

REPO = Path(__file__).resolve().parents[4]

FAKE_SCRIPT = """\
#!/bin/bash
# Mimics ./rsorcar: resolves and reports the folder the script is actually in.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "SCRIPT_DIR=$SCRIPT_DIR"
echo "ARGC=$#"
for arg in "$@"; do echo "ARG=<$arg>"; done
"""


def extract_launcher_function() -> str:
    """Return the ``kiss-repo-launchers`` block of install.sh after the blocks it uses.

    Those are ``kiss-install-problems`` (its ``warn``) and
    ``kiss-install-mode`` (``dev_install``).
    """
    return "".join(
        extract_block(name)
        for name in ("kiss-install-problems", "kiss-install-mode", "kiss-repo-launchers")
    )


def run_harness(
    project_dir: Path, bin_dir: Path, commands: str, mode: str = ""
) -> subprocess.CompletedProcess[str]:
    """Run *commands* after the extracted blocks with the installer's variables set.

    *mode* is the kind of install (``_KISS_MODE``): ``--dev`` or empty (a customer's).
    """
    return subprocess.run(
        ["bash", "-c", f"{extract_launcher_function()}\n{commands}\n"],
        env={
            **os.environ,
            "PROJECT_DIR": str(project_dir),
            "BIN_DIR": str(bin_dir),
            "_KISS_MODE": mode,
        },
        capture_output=True,
        text=True,
        timeout=30,
    )


def run_launcher_install(tmp_path: Path, name: str) -> tuple[Path, Path, str]:
    """Run the extracted function in a sandbox; return (bin_dir, project_dir, output).

    The checkout sits in a folder whose name has an apostrophe, spaces and
    a literal ``$work``: the launcher must not re-expand its path.
    """
    project_dir = tmp_path / "John's $work dir" / "checkout"
    bin_dir = tmp_path / "bin"
    project_dir.mkdir(parents=True, exist_ok=True)
    bin_dir.mkdir(exist_ok=True)
    script = project_dir / name
    script.write_text(FAKE_SCRIPT)
    script.chmod(0o755)

    proc = run_harness(project_dir, bin_dir, f"install_repo_script_launcher {name}")
    assert proc.returncode == 0, proc.stderr
    return bin_dir, project_dir, proc.stdout


@pytest.mark.parametrize("name", ["rsorcar", "sorcar-docker"])
def test_launcher_is_installed_executable_wrapper(tmp_path: Path, name: str) -> None:
    """The launcher is created in BIN_DIR, executable, and is not a symlink/copy."""
    bin_dir, project_dir, output = run_launcher_install(tmp_path, name)
    launcher = bin_dir / name
    assert launcher.is_file()
    assert not launcher.is_symlink()
    assert launcher.stat().st_mode & stat.S_IXUSR
    assert launcher.read_text() != FAKE_SCRIPT, "launcher must not be a copy"
    assert str(project_dir / name) in launcher.read_text()
    assert f"Installed {launcher}" in output


@pytest.mark.parametrize("name", ["rsorcar", "sorcar-docker"])
def test_launcher_resolves_checkout_not_bin_dir(tmp_path: Path, name: str) -> None:
    """Running the launcher from elsewhere, the real script must still resolve
    its own directory to the checkout (rsorcar deploys that folder)."""
    bin_dir, project_dir, _ = run_launcher_install(tmp_path, name)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    proc = subprocess.run(
        [str(bin_dir / name), "user@host", "", "--flag", "value with space"],
        capture_output=True,
        text=True,
        cwd=elsewhere,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert f"SCRIPT_DIR={project_dir}" in proc.stdout
    assert str(bin_dir) not in proc.stdout
    assert proc.stdout.splitlines()[1:] == [
        "ARGC=4", "ARG=<user@host>", "ARG=<>", "ARG=<--flag>", "ARG=<value with space>",
    ]


def test_missing_script_warns_and_does_not_fail(tmp_path: Path) -> None:
    """A checkout without the script warns and returns success (no launcher)."""
    project_dir = tmp_path / "checkout"
    bin_dir = tmp_path / "bin"
    project_dir.mkdir()
    bin_dir.mkdir()
    proc = run_harness(project_dir, bin_dir, "install_repo_script_launcher rsorcar")
    assert proc.returncode == 0, proc.stderr
    assert "WARNING" in proc.stdout
    assert not (bin_dir / "rsorcar").exists()


def run_launcher_step(bin_dir: Path, mode: str) -> str:
    """Run the launcher step of install.sh for this checkout; return what it printed.

    *mode* is the kind of install: ``--dev`` or empty (a customer's).
    """
    proc = run_harness(REPO, bin_dir, "update_repo_script_launchers", mode)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_install_sh_installs_both_launchers(tmp_path: Path) -> None:
    """A developer's install has launchers for both repo scripts; a customer's removes them.

    The launcher step of install.sh runs against the real repo-root
    scripts with a sandbox BIN_DIR.  With ``--dev`` both launchers exist
    and point at this checkout's scripts.  A customer's install after it
    removes them, and leaves a file of such a name that is no launcher.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    run_launcher_step(bin_dir, "--dev")
    for name in ("rsorcar", "sorcar-docker"):
        launcher = bin_dir / name
        assert launcher.is_file(), f"{name} launcher missing"
        assert str(REPO / name) in launcher.read_text()
        assert os.access(launcher, os.X_OK)

    (bin_dir / "sorcar-docker").write_text("#!/bin/bash\necho mine\n")
    output = run_launcher_step(bin_dir, "")
    assert f"Removed {bin_dir / 'rsorcar'}" in output
    assert not (bin_dir / "rsorcar").exists()
    assert (bin_dir / "sorcar-docker").read_text() == "#!/bin/bash\necho mine\n"
