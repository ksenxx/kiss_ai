# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``install.sh`` publishes its current step while it runs.

While it runs, install.sh writes ``"<pid>\\n<step>\\n"`` to
``$KISS_HOME/.install-progress`` at every ``>>>`` banner and removes the
file when it exits, so anything watching an install (a detached run
started by the daemon's Update button, say) can tell where it is.  The
file must:

* honour ``$KISS_HOME``,
* name the live install.sh pid on line 1 and the step text on line 2,
* follow the steps as the run progresses,
* be gone once install.sh has exited, whether it succeeded or failed.

The real Git and the real uv work on an offline checkout whose project is
invalid (it has no version), so uv rejects it in step [2/5].  Bash's DEBUG
trap pauses install.sh before the copy and before the build until the test
has read the progress file and checked the pid.  No command and no function
of the installer is replaced: the trap only decides when the run goes on.
No privileged command is on PATH, and curl accepts only file URLs.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from kiss.core.processes import exited_unreaped, kill_process_tree
from kiss.tests.conftest import posix_only
from kiss.tests.webapp.test_install_script_asks_nothing import seed_checkout

pytestmark = posix_only("install.sh runs under bash")

# A bounded debugger checkpoint before each real operation. The parent reads
# .install-progress itself, then releases the shell through its standard input.
_CHECKPOINTS = r"""
progress_checkpoint() {
    case "$1" in
        copy_app_files|'build_app_venv "$UV"')
            printf '%s\n' "$1" > "$PROGRESS_GATE"
            IFS= read -r -t 30 progress_release || exit 97
            ;;
    esac
}
trap 'progress_checkpoint "$BASH_COMMAND"' DEBUG
"""


# Only real, unprivileged tools. No brew, sudo, launchctl or systemctl can be
# found; the required curl is confined to file URLs by the private .curlrc.
_TOOLS = (
    "bash",
    "git",
    "uv",
    "perl",
    "curl",
    "dirname",
    "basename",
    "uname",
    "date",
    "id",
    "mkdir",
    "env",
    "rm",
    "mv",
    "cat",
    "wc",
    "tr",
    "tar",
    "tee",
    "sleep",
    "grep",
    "sed",
    "awk",
    "head",
    "tail",
    "cut",
    "find",
    "chmod",
    "readlink",
    "pwd",
    "sort",
    "touch",
    "mktemp",
)


def run_sandboxed_install(
    tmp_path: Path,
) -> tuple[subprocess.CompletedProcess[str], Path, list[list[str]]]:
    """Run the offline installer, observing and releasing its two progress checkpoints."""
    home = tmp_path / "home"
    kiss_home = tmp_path / "custom-kiss-home"
    home.mkdir()
    (home / ".curlrc").write_text('proto = "=file"\nmax-time = 5\n', encoding="utf-8")
    script = seed_checkout(tmp_path / "checkout")
    (script.parent / "src/kiss/core").mkdir()
    (script.parent / "src/kiss/core/__init__.py").touch()
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in _TOOLS:
        executable = shutil.which(name)
        if executable is None:
            pytest.skip(f"the offline install needs real {name}")
        (tools / name).symlink_to(executable)
    interpreter = Path(getattr(sys, "_base_executable", sys.executable))
    for name in ("python", "python3", f"python{sys.version_info.major}.{sys.version_info.minor}"):
        (tools / name).symlink_to(interpreter)
    gate = tmp_path / "checkpoint"
    debug = tmp_path / "debug-checkpoints.sh"
    debug.write_text(_CHECKPOINTS, encoding="utf-8")
    env = {
        "HOME": str(home),
        "PATH": str(tools),
        "KISS_HOME": str(kiss_home),
        "KISS_NONINTERACTIVE": "1",
        "KISS_SKIP_LAUNCH": "1",
        # Popen already starts a session: keep its pid and debugger input pipe.
        "_KISS_NEW_SESSION": "1",
        "UV_OFFLINE": "1",
        "UV_PYTHON_DOWNLOADS": "never",
        "UV_NO_CONFIG": "1",
        "UV_CACHE_DIR": str(tmp_path / "uv-cache"),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "BASH_ENV": str(debug),
        "PROGRESS_GATE": str(gate),
    }
    python_range = re.search(r'^APP_PYTHON_RANGE="([^"]+)"', script.read_text(), re.MULTILINE)
    assert python_range is not None
    found = subprocess.run(
        [str(tools / "uv"), "python", "find", "--no-project", python_range[1]],
        env=env,
        cwd=home,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if found.returncode:
        pytest.skip(f"no offline Python {python_range[1]}: {found.stderr}")
    for args in (("init", "--quiet"), ("add", ".")):
        subprocess.run(
            [str(tools / "git"), *args],
            cwd=script.parent,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    snapshots: list[list[str]] = []
    log_path = tmp_path / "install.log"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [str(tools / "bash"), str(script)],
            cwd=home,
            env=env,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=log,
            text=True,
            start_new_session=True,
        )
        try:
            assert proc.stdin is not None
            for checkpoint in ("copy_app_files", 'build_app_venv "$UV"'):
                deadline = time.monotonic() + 30
                while True:
                    if gate.exists() and gate.read_text().strip() == checkpoint:
                        break
                    assert not exited_unreaped(proc), log_path.read_text()
                    assert time.monotonic() < deadline, log_path.read_text()
                    time.sleep(0.01)
                snapshot = (kiss_home / ".install-progress").read_text().splitlines()
                assert snapshot[0] == str(proc.pid), snapshot
                os.kill(proc.pid, 0)
                snapshots.append(snapshot)
                proc.stdin.write("continue\n")
                proc.stdin.flush()
            proc.stdin.close()
            deadline = time.monotonic() + 60
            while not exited_unreaped(proc):
                assert time.monotonic() < deadline, log_path.read_text()
                time.sleep(0.01)
        finally:
            # Bash, its heartbeat and its tee share one process group.  It is
            # killed while bash is still unreaped (the group's id is bash's
            # pid, which the kernel hands to nobody else until then), also
            # when an assertion failed or the installer stalled.
            kill_process_tree(proc)
            proc.wait(timeout=10)
            if proc.stdin is not None:
                proc.stdin.close()
    result = subprocess.CompletedProcess(proc.args, proc.returncode, log_path.read_text(), "")
    return result, kiss_home, snapshots


def test_install_publishes_live_step_to_kiss_home_and_removes_it_on_exit(tmp_path: Path) -> None:
    """Real copy/build steps publish a live pid; a real invalid-project failure cleans up."""
    proc, kiss_home, snapshots = run_sandboxed_install(tmp_path)
    out = proc.stdout
    assert proc.returncode != 0, out
    assert "uv sync failed" in out, out
    assert "pyproject.toml" in out and "version" in out, out
    assert ">>> [2/5] Building the Python environment..." in out
    assert len(snapshots) == 2
    git_snapshot, uv_snapshot = snapshots
    assert git_snapshot[1:] == [f"[1/5] Copying KISS Sorcar to {kiss_home}/kiss..."], git_snapshot
    assert uv_snapshot[1:] == ["[2/5] Building the Python environment..."], uv_snapshot
    assert git_snapshot[0].isdigit(), "line 1 is install.sh's pid"
    assert git_snapshot[0] == uv_snapshot[0], "the same live pid through both steps"
    assert (kiss_home / "kiss/src/kiss/webapp/media/chat.html").read_text() == "<html></html>\n"
    assert not (kiss_home / ".install-progress").exists(), out
    assert not (kiss_home / ".install-progress.tmp").exists(), out
    assert not (tmp_path / "home/.kiss/.install-progress").exists()
