# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression: ``install.sh`` must run its install body inside a brand-new
POSIX session (no controlling terminal) so terminal-driven signals
(SIGINT from ``\\x03``, SIGHUP from PTY close, SIGTERM from a stray kill
of the foreground process group) cannot reach it from the original
terminal (the webapp's Terminal tab, an SSH session, a terminal the user
closes mid-install).

Background — the bug
====================
The Update button ran ``bash install.sh`` in a terminal hosted by the
tool being updated.  The script ran through Homebrew / git / uv, then
died in the middle of a long step::

    ^C
       ⚠ Interrupt received but ignored — long uv/git steps can sit
          silent for 30-60 s while they download or extract.  Press
          Ctrl+C again within 3 s to really abort.
    ksen@Mac kiss_ai %

The user did NOT press Ctrl-C — something delivered SIGINT (or
``\\x03``) into the PTY.  The outer ``handle_interrupt`` trap fired
(the diagnostic printed) but the script STILL exited.

Why traps and ``run_with_heartbeat``'s SIG_IGN subshell were not enough
======================================================================
* SIGINT delivered to the terminal foreground process group is delivered
  to EVERY process in that group — git, uv, python — simultaneously.
* A child that installs its own SIGINT handling does not always honour
  an inherited SIG_IGN, so it can still die on a stray SIGINT even when
  bash's wrapper exec'd it with ``trap '' INT TERM``.
* Several install steps (``python3 scripts/check-kiss-web-active-tasks.py``,
  the daemon restart, ``git ls-files``) are NOT wrapped in
  ``run_with_heartbeat`` at all and are therefore unprotected by it.

The fix
=======
At the top of ``install.sh`` (before any other work) the script
re-execs itself into a brand-new session via ``perl + POSIX::setsid``.
The kernel only delivers terminal-driven signals to the process
group(s) of the controlling terminal's session — so a session with no
controlling TTY cannot receive SIGINT/SIGHUP from any terminal at all.

The re-exec uses ``perl`` because:

* ``setsid(2)`` fails with EPERM when called by a process-group leader
  (which bash on ``install.sh`` is); we therefore must ``fork`` first
  and call ``setsid`` in the child.  ``exec setsid bash install.sh``
  would EPERM on the spot.
* ``perl`` is at ``/usr/bin/perl`` on every macOS release and every
  standard Linux distro the install supports, with ``POSIX::setsid``
  in core (no CPAN deps).

Sentinel ``_KISS_NEW_SESSION=1`` is exported before the re-exec so the
re-execd child does not fork again (no infinite loop).

If perl is missing, the script falls through and continues with the
trap-only behaviour (graceful fallback).

What these tests assert
=======================
Each test runs a real bash harness: the verbatim ``kiss-new-session-reexec``
block of ``install.sh``, then a body that records its PID and holds on a
release gate.  While the detached body is held, the test compares
session ids or sends SIGINT / SIGHUP / SIGTERM bursts to the harness's
original process group, then releases the body and checks that it ran to
completion.  No step depends on the runner's scheduling: the test waits
on files the harness writes, never on fixed sleeps.  The harness starts
with the installer's sentinels removed from its environment and, where
signals are sent, with those signals at their defaults, so neither an
inherited ``_KISS_NEW_SESSION`` nor a ``nohup`` runner turns the checks
vacuous.
"""

from __future__ import annotations

import contextlib
import os
import shlex
import shutil
import signal
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from kiss.core.processes import exit_status_unreaped
from kiss.tests.conftest import posix_only
from kiss.tests.scripts.test_install_app_script import extract_block
from kiss.tests.scripts.test_install_script_heartbeat import (
    _exit_status,
    _gated,
    _log,
    _wait_until,
)
from kiss.tests.scripts.test_install_update_lock import SIGNAL_DEFAULTS

pytestmark = posix_only("bash install.sh")

_REEXEC_BLOCK = extract_block("kiss-new-session-reexec")

_needs_perl = pytest.mark.skipif(
    shutil.which("perl") is None, reason="perl not available; new-session detachment cannot run"
)


def _harness_env() -> dict[str, str]:
    """This process's environment without the installer's re-exec sentinels."""
    env = os.environ.copy()
    env.pop("_KISS_NEW_SESSION", None)
    env.pop("_KISS_INTERACTIVE", None)
    return env


def _write_harness(tmp_path: Path, before: str = "", after: str = "") -> Path:
    """Write the re-exec block plus a gated body; return the harness path.

    The block runs between the commands *before* and *after*; then the
    body writes its PID to ``child.pid``, marks ``ready`` and holds
    until ``release`` (see :func:`_gated`), then marks ``done``.
    """
    harness = tmp_path / "harness.sh"
    harness.write_text(
        "#!/bin/bash\n"
        + before
        + _REEXEC_BLOCK
        + after
        + f"echo $$ > {shlex.quote(str(tmp_path / 'child.pid'))}\n"
        + _gated(tmp_path)
        + f"\n: > {shlex.quote(str(tmp_path / 'done'))}\n",
        encoding="utf-8",
    )
    return harness


def _child_pid(tmp_path: Path) -> int:
    """Wait until the detached body is held on its gate; return its PID."""
    _wait_until((tmp_path / "ready").exists, f"the detached body; output:\n{_log(tmp_path)}")
    return int((tmp_path / "child.pid").read_text())


def _body_ended(tmp_path: Path) -> bool:
    """Whether the detached body has finished: marked ``done``, or held once and gone."""
    if (tmp_path / "done").exists():
        return True
    if not (tmp_path / "ready").exists():
        return False
    try:
        os.kill(int((tmp_path / "child.pid").read_text()), 0)
    except ProcessLookupError:
        return True
    return False


@contextlib.contextmanager
def _detached(tmp_path: Path, argv: list[str]) -> Iterator[subprocess.Popen[bytes]]:
    """Run *argv* in a session of its own, output to ``harness.log``.

    On the way out the gated body is released and the harness and the
    body (which outlives a parent perl that died early) given 10 s to
    end.  A body still running then has its group killed if it still
    leads its own session (its pid not reused), and the harness's group
    is killed while its leader is unreaped (so the group is still this
    test's); the leader is then reaped.
    """
    with open(tmp_path / "harness.log", "wb") as out:
        proc = subprocess.Popen(
            argv,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=_harness_env(),
        )
    try:
        yield proc
    finally:
        (tmp_path / "release").touch()
        with contextlib.suppress(AssertionError):
            _wait_until(
                lambda: exit_status_unreaped(proc) is not None and _body_ended(tmp_path),
                "the harness and its body",
                10.0,
            )
        if not _body_ended(tmp_path) and (tmp_path / "ready").exists():
            body = int((tmp_path / "child.pid").read_text())
            with contextlib.suppress(ProcessLookupError):
                if os.getsid(body) == body:
                    os.killpg(body, signal.SIGKILL)
        # macOS refuses a group that holds only zombies (a harness that has exited).
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)


@_needs_perl
def test_install_sh_perl_reexec_creates_new_session_id_for_child(tmp_path: Path) -> None:
    """The re-exec child must lead a NEW POSIX session.

    While the body is held, ``os.getsid`` of the parent perl (the
    harness's PID) and of the body must differ, and the body must be
    its session's leader.
    """
    with _detached(tmp_path, ["bash", str(_write_harness(tmp_path))]) as proc:
        child_pid = _child_pid(tmp_path)
        assert exit_status_unreaped(proc) is None, _log(tmp_path)
        parent_sid, child_sid = os.getsid(proc.pid), os.getsid(child_pid)
        assert parent_sid != child_sid, (
            "POSIX::setsid did not create a new session for the install body: "
            f"parent perl SID={parent_sid}, child bash SID={child_sid}"
        )
        assert child_sid == child_pid, f"child_pid={child_pid}, child_sid={child_sid}"
        (tmp_path / "release").touch()
        assert _exit_status(proc, tmp_path) == 0, _log(tmp_path)
        assert (tmp_path / "done").exists(), _log(tmp_path)


@pytest.mark.process_killer
@_needs_perl
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGHUP, signal.SIGTERM])
def test_install_sh_survives_signal_burst_during_long_running_child(
    tmp_path: Path, sig: signal.Signals
) -> None:
    """A SIGINT, SIGHUP or SIGTERM burst must NOT abort the install body.

    SIGINT is the failure the user reported (``\\x03`` injected into the
    PTY during a long step); SIGHUP is the PTY closing when the terminal
    that hosted the Update is disposed; SIGTERM is a stray kill of the
    foreground process group.  Three of each go to the harness's
    original group while the detached body is held: the parent perl
    must survive them and the body must still complete with status 0.
    """
    argv = [*SIGNAL_DEFAULTS, "bash", str(_write_harness(tmp_path))]
    with _detached(tmp_path, argv) as proc:
        _child_pid(tmp_path)
        for _ in range(3):
            os.killpg(proc.pid, sig)
        assert exit_status_unreaped(proc) is None, (
            f"the parent perl died of a {sig.name} burst:\n{_log(tmp_path)}"
        )
        (tmp_path / "release").touch()
        assert _exit_status(proc, tmp_path) == 0, _log(tmp_path)
        assert (tmp_path / "done").exists(), _log(tmp_path)


def _ignores_term_as_perl(pid: int) -> bool:
    """Whether *pid* runs perl with SIGTERM ignored (read from ``/proc``)."""
    with contextlib.suppress(OSError):
        status = Path(f"/proc/{pid}/status").read_text()
        mask = next(line.split()[1] for line in status.splitlines() if line.startswith("SigIgn"))
        return Path(f"/proc/{pid}/comm").read_text().strip() == "perl" and bool(
            int(mask, 16) & (1 << (signal.SIGTERM - 1))
        )
    return False


@pytest.mark.process_killer
@_needs_perl
@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="reads signal masks in /proc")
def test_install_sh_child_ignores_signals_until_detached(tmp_path: Path) -> None:
    """The forked child keeps the parent's ignores until it has its own session.

    SIGTERMs go to the original group without a pause from the moment the
    parent perl ignores SIGTERM until the body is held.  A child that
    restored its defaults before ``setsid`` died of them (status 143)
    nearly every run; the child must survive and the body complete.
    """
    argv = [*SIGNAL_DEFAULTS, "bash", str(_write_harness(tmp_path))]
    with _detached(tmp_path, argv) as proc:
        deadline = time.monotonic() + 30
        while not _ignores_term_as_perl(proc.pid):
            assert time.monotonic() < deadline, f"no perl parent ignoring TERM:\n{_log(tmp_path)}"
        while not (tmp_path / "ready").exists() and exit_status_unreaped(proc) is None:
            assert time.monotonic() < deadline, f"the body never got ready:\n{_log(tmp_path)}"
            os.killpg(proc.pid, signal.SIGTERM)
        (tmp_path / "release").touch()
        assert _exit_status(proc, tmp_path) == 0, _log(tmp_path)
        assert (tmp_path / "done").exists(), _log(tmp_path)


@_needs_perl
def test_detached_awaits_body_after_parent_perl_dies(tmp_path: Path) -> None:
    """When the parent perl dies early, leaving the harness still ends the body.

    The parent perl is killed while the detached body is held; on the
    way out of :func:`_detached` the orphaned body is released and
    awaited, so it has completed (not still sleeping) when the context
    returns.
    """
    with _detached(tmp_path, ["bash", str(_write_harness(tmp_path))]) as proc:
        _child_pid(tmp_path)
        os.kill(proc.pid, signal.SIGKILL)
        assert _exit_status(proc, tmp_path) == -signal.SIGKILL
        assert not (tmp_path / "done").exists()
    assert (tmp_path / "done").exists(), _log(tmp_path)


def test_install_sh_perl_fallback_when_unavailable(tmp_path: Path) -> None:
    """When perl is missing the script must continue gracefully.

    With an empty ``PATH`` inside the harness ``command -v perl`` fails,
    so the block must fall through (no re-exec, no loop, no abort under
    ``set -eo pipefail``) and the body must run in the harness itself.
    """
    empty_dir = tmp_path / "empty_path"
    empty_dir.mkdir()
    harness = _write_harness(
        tmp_path,
        before=f'set -eo pipefail\nreal_path="$PATH"\nexport PATH={shlex.quote(str(empty_dir))}\n',
        after='export PATH="$real_path"\n',
    )
    with _detached(tmp_path, ["bash", str(harness)]) as proc:
        assert _child_pid(tmp_path) == proc.pid, "the block re-executed without perl"
        (tmp_path / "release").touch()
        assert _exit_status(proc, tmp_path) == 0, _log(tmp_path)
        assert (tmp_path / "done").exists(), _log(tmp_path)
