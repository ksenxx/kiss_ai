# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression: ``install.sh`` must keep its SIGINT/SIGTERM trap effective for
the entire install body, and must survive the teardown of the terminal it
runs in (SIGINT then SIGHUP), as when the daemon it restarts in step
[5/5] hosted that terminal (the webapp's Terminal tab).

Background — the bug
====================
When the user clicked the Update button, ``install.sh`` ran inside a
terminal hosted by the daemon it was updating.  Its last step restarted
that daemon, which disposed the terminal — first injecting ``\\x03``
(SIGINT) into the PTY and then closing it (SIGHUP).

``install.sh`` had ``trap handle_interrupt INT TERM`` at the top, but the
entire install body was wrapped in ``{ ... } 2>&1 | tee "$LOG_FILE"`` — a
pipeline subshell.  POSIX bash specifies::

    Trapped signals that are not being ignored are reset to their original
    values in a subshell or subshell environment when one is created.

So the trap was completely ineffective inside the pipeline.  When the
terminal injected ``\\x03``, default SIGINT terminated the subshell
instantly with a bare ``^C``, leaving kiss-web alive on the old code
path — exactly the symptom users saw.

Fix
===
1. Replace the ``{ ... } | tee`` wrapper with
   ``exec > >(trap '' INT TERM HUP; exec 9>&-; exec tee -a "$LOG_FILE") 2>&1``
   so the install body runs in the OUTER (trap-handled) shell and the
   tee child ignores the process-group SIGINT/SIGTERM (otherwise tee
   dies with the group signal and the outer shell's next write is killed
   by SIGPIPE).
2. Add ``handle_hup`` + ``trap handle_hup HUP`` to re-route stdout/stderr
   to the log file when the controlling terminal closes — so PTY closure
   no longer kills bash mid-step.

The tests run install.sh's own signal helpers and its ``kiss-log-tee``
block, both extracted verbatim, in a harness bash of a session of its
own with the signals at their defaults (as from a terminal).  The body
logs a startup line through the tee, then holds in ``run_with_heartbeat``
on a release gate.  Once the startup line is in the log (so tee has set
its signal dispositions and runs), the test signals the harness, waits
for the handler's diagnostic in the log while the body is still held,
releases the body and checks that it completed, that its later output
still reached the log and that nothing of the harness outlived it.
"""

from __future__ import annotations

import contextlib
import os
import shlex
import signal
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from kiss.core.processes import exit_status_unreaped
from kiss.tests.conftest import posix_only
from kiss.tests.scripts.test_install_app_script import extract_block
from kiss.tests.scripts.test_install_script_heartbeat import (
    INSTALL_SCRIPT,
    _exit_status,
    _extract_signal_helpers,
    _gated,
    _log,
    _survivors,
    _wait_until,
)

pytestmark = posix_only("bash install.sh with POSIX signals")

TEE_UP = "TEE-UP"
BODY_DONE = "BODY-DONE"

SIGNAL_DEFAULTS = (
    sys.executable, "-c",
    "import os, signal, sys\n"
    "for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGPIPE, signal.SIGXFSZ):\n"
    "    signal.signal(s, signal.SIG_DFL)\n"
    "os.execvp(sys.argv[1], sys.argv[1:])\n",
)
"""Prefix of an argv that runs it with its signals at their defaults, as from a terminal.

The reset runs after exec (no ``preexec_fn``) in this Python, so the
suite needs no perl.  PIPE and XFSZ are reset too: Python ignores them
at startup and an ignore survives the ``execvp``.
"""


def _install_log(tmp_path: Path) -> str:
    """What has reached the install log through the tee so far."""
    path = tmp_path / "install.log"
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


@contextlib.contextmanager
def _tee_harness(tmp_path: Path) -> Iterator[subprocess.Popen[bytes]]:
    """Run the installer's signal helpers and log tee around a gated step.

    The harness's terminal output goes to ``harness.log``, the tee's
    copy to ``install.log``.  Yields once the startup line is in the
    install log and the gated step holds.  On the way out the step is
    released and the harness's group killed while its leader is
    unreaped (so the group is still this test's); the leader is then
    reaped, also when the harness never started.
    """
    harness = tmp_path / "harness.sh"
    harness.write_text(
        "#!/bin/bash\nset -eo pipefail\n"
        f"LOG_FILE={shlex.quote(str(tmp_path / 'install.log'))}\n"
        + _extract_signal_helpers(INSTALL_SCRIPT)
        + extract_block("kiss-log-tee")
        + f"echo {TEE_UP}\n"
        + f'run_with_heartbeat "gated" {_gated(tmp_path)}\n'
        + f"echo {BODY_DONE}\n: > {shlex.quote(str(tmp_path / 'after'))}\n",
        encoding="utf-8",
    )
    env = {**os.environ, "KISS_HEARTBEAT_INTERVAL": "60"}
    env.pop("_KISS_BRAND_PASS", None)
    with open(tmp_path / "harness.log", "wb") as out:
        proc = subprocess.Popen(
            [*SIGNAL_DEFAULTS, "bash", str(harness)],
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=str(tmp_path),
            env=env,
        )
    try:
        _wait_until(
            lambda: TEE_UP in _install_log(tmp_path) and (tmp_path / "ready").exists(),
            f"the harness to start; output:\n{_log(tmp_path)}",
        )
        yield proc
    finally:
        (tmp_path / "release").touch()
        # macOS refuses a group that holds only zombies (a harness that has exited).
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)


def _assert_held_then_completes(proc: subprocess.Popen[bytes], tmp_path: Path) -> None:
    """The signalled harness still holds; released, it completes cleanly."""
    assert exit_status_unreaped(proc) is None, _log(tmp_path)
    (tmp_path / "release").touch()
    assert _exit_status(proc, tmp_path) == 0, _log(tmp_path) + _install_log(tmp_path)
    assert (tmp_path / "after").exists(), _log(tmp_path)
    _wait_until(lambda: BODY_DONE in _install_log(tmp_path), "the body's last line in the log")
    survivors = _survivors(proc)
    assert not survivors, f"left in the harness's group: {survivors}"


@pytest.mark.process_killer
def test_install_sh_outer_trap_survives_sigint(tmp_path: Path) -> None:
    """A SIGINT to the whole group fires the outer trap; tee and the body survive it.

    With the ``{ ... } | tee`` wrapper the body ran in a pipeline
    subshell with the trap reset and died at once with a bare ``^C``.
    Now the outer shell's ``handle_interrupt`` logs its diagnostic
    through the tee, which ignores the group signal, and the body goes
    on to log its last line.
    """
    with _tee_harness(tmp_path) as proc:
        os.killpg(proc.pid, signal.SIGINT)
        _wait_until(
            lambda: "Interrupt received but ignored" in _install_log(tmp_path),
            f"the trap's diagnostic in the log; output:\n{_log(tmp_path)}",
        )
        _assert_held_then_completes(proc, tmp_path)


@pytest.mark.process_killer
def test_install_sh_outer_trap_survives_sighup(tmp_path: Path) -> None:
    """A SIGHUP (the terminal closing) runs ``handle_hup`` and the install goes on.

    ``handle_hup`` moves stdout/stderr onto the log file and returns;
    the remaining steps keep running, writing into the log only.
    """
    with _tee_harness(tmp_path) as proc:
        os.kill(proc.pid, signal.SIGHUP)
        _wait_until(
            lambda: "Controlling terminal closed (SIGHUP)" in _install_log(tmp_path),
            f"handle_hup's diagnostic in the log; output:\n{_log(tmp_path)}",
        )
        _assert_held_then_completes(proc, tmp_path)
        assert BODY_DONE not in _log(tmp_path), "output after SIGHUP must go to the log only"
