# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for ``install.sh``'s post-install hooks (step [5/5]).

Every executable in ``$KISS_HOME/post-install.d/`` runs once the app is
on disk and before the daemon restart, in name order, with ``KISS_HOME``
and ``KISS_APP_DIR`` set and no stdin.  A white-label layer
(SeamlessLabs' s10s) patches the installed files from such a hook, so
the daemon serves the brand from its first start.  A hook that fails is
reported as a warning and the install still completes; a file without
the executable bit is skipped; a missing hook directory is fine.

Each test runs the hook loop verbatim from ``install.sh``, with the
functions it calls (``warn``, ``update_brand_checkout``), under real
bash with the installer's ``set -eo pipefail`` in a sandboxed
``$KISS_HOME`` -- no mocks, no patches.  Where step [5/5] runs the hooks
in a full install (after the step starts, before the daemon restart) is
checked by ``tests/scripts/test_install_brand_applied.py``.
"""

from __future__ import annotations

import shlex
import subprocess
import textwrap
from pathlib import Path

import pytest

from kiss.tests.conftest import posix_only
from kiss.tests.scripts.test_install_app_script import extract_block

pytestmark = posix_only("install.sh is a bash script run under real bash")

_PARENT_STDIN = "PARENT-STDIN-SENTINEL"

_HOOK_HARNESS = (
    "set -eo pipefail\n"
    + extract_block("kiss-install-problems")
    + extract_block("kiss-brand-checkout")
    + textwrap.dedent(extract_block("kiss-post-install-hooks"))
    + 'read -r parent_line\necho "HOOKS-DONE $parent_line"\n'
)
"""The installer's hook loop and the functions it calls; the parent then
reads its own stdin, which the hooks must not have consumed."""


def _run_hooks(kiss_home: Path, app_dir: Path) -> subprocess.CompletedProcess[str]:
    """Run the hook loop for *kiss_home*/*app_dir* with a sentinel line on stdin."""
    return subprocess.run(
        ["bash", "-c", _HOOK_HARNESS],
        input=_PARENT_STDIN + "\n",
        capture_output=True,
        text=True,
        timeout=60,
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": kiss_home.parent.as_posix(),
            "KISS_HOME_DIR": kiss_home.as_posix(),
            "APP_DIR": app_dir.as_posix(),
        },
        check=False,
    )


def test_hooks_run_in_order_with_env_no_stdin_and_tolerate_failure(
    tmp_path: Path,
) -> None:
    kiss_home = tmp_path / "custom-kiss-home"
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    hooks = kiss_home / "post-install.d"
    hooks.mkdir(parents=True)
    record = tmp_path / "hook-record.txt"
    for name in ("10-brand", "30-second"):
        (hooks / name).write_text(
            textwrap.dedent(
                f"""\
                #!/bin/bash
                stdin=closed
                read -r -t 1 _line && stdin=open
                printf '%s KISS_HOME=%s KISS_APP_DIR=%s stdin=%s\\n' \\
                    {name} "$KISS_HOME" "$KISS_APP_DIR" "$stdin" >> {shlex.quote(record.as_posix())}
                """
            ),
            encoding="utf-8",
        )
        (hooks / name).chmod(0o755)
    (hooks / "20-broken").write_text("#!/bin/bash\nexit 3\n", encoding="utf-8")
    (hooks / "20-broken").chmod(0o755)
    (hooks / "README").write_text("#!/bin/bash\nexit 7\n", encoding="utf-8")

    result = _run_hooks(kiss_home, app_dir)

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stderr == "", result.stderr
    assert result.stdout.endswith(f"HOOKS-DONE {_PARENT_STDIN}\n"), (
        "a failing hook must not stop the install, and no hook may read the installer's stdin"
    )
    assert record.read_text(encoding="utf-8") == (
        f"10-brand KISS_HOME={kiss_home.as_posix()} "
        f"KISS_APP_DIR={app_dir.as_posix()} stdin=closed\n"
        f"30-second KISS_HOME={kiss_home.as_posix()} "
        f"KISS_APP_DIR={app_dir.as_posix()} stdin=closed\n"
    ), "hooks run in name order, see $KISS_HOME / $KISS_APP_DIR and get no stdin"
    assert (
        f"WARNING: post-install hook {hooks.as_posix()}/20-broken exited with status 3"
        in result.stdout
    )
    assert result.stdout.index("Running post-install hook") < result.stdout.index(
        "20-broken exited"
    )
    assert "README" not in result.stdout, "a file without the executable bit is not a hook"


def test_missing_hook_directory_is_not_an_error(tmp_path: Path) -> None:
    kiss_home = tmp_path / "home-without-hooks"
    kiss_home.mkdir()
    result = _run_hooks(kiss_home, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stderr == "", result.stderr
    assert result.stdout == f"HOOKS-DONE {_PARENT_STDIN}\n"


if __name__ == "__main__":
    pytest.main([__file__])
