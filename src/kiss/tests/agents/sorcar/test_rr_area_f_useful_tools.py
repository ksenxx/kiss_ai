# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the area-F ``useful_tools`` fixes.

Covers:

* F-RC2 — ``_kill_process_group`` returns without signalling when the
  subprocess is already reaped.  The hazardous interleaving itself is
  unreachable without test doubles: it needs (1) the shell to exit and
  be reaped by ``Popen.wait``, (2) the OS to recycle the shell's PID as
  a NEW process-group leader, and (3) ``_stop_monitor`` to fire inside
  that window (its post-``stop_event`` grace is <=0.2s) — PID recycling
  cannot be forced deterministically from user space.  Per the testing
  policy the guard is therefore tested directly: a reaped shell's group
  (a descendant it left running) must not be signalled, while a live
  process group must still be killed.
* F-R1 — ``Bash`` has one uniform error contract whether or not a
  ``stream_callback`` is installed (the redundant pre-``try`` branch
  that bypassed the ``except`` is gone).
* F-R4 — ``kiss.core.file_lock.exclusive_file_lock`` (which replaced
  the ``useful_tools._file_lock`` copy) supports ``blocking=False``
  (yields ``False`` when the lock is held elsewhere, ``True`` when
  acquired) and creates the lock file mode ``0600``; ``flock`` treats separate
  descriptors of one file as independent lockers, so contention is
  exercised for real without a second process.
"""

from __future__ import annotations

import os
import shlex
import signal
import stat
import subprocess
from pathlib import Path

import pytest

from kiss.agents.sorcar.useful_tools import (
    UsefulTools,
    _kill_process_group,
    _popen_kwargs,
)
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.processes import popen_process_group
from kiss.tests.conftest import IS_WINDOWS, posix_only, wait_for


def _reap(process: subprocess.Popen) -> None:
    """Kill the group of *process* if a failed test left the shell running, and reap it."""
    if process.poll() is None:
        if IS_WINDOWS:
            process.kill()
        else:  # unreaped, so the group named after the pid is still the shell's
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


class TestKillProcessGroupReapedGuard:
    """F-RC2: no ``killpg`` after the shell has been reaped."""

    @posix_only("a descendant left behind in the reaped shell's process group")
    def test_reaped_process_is_left_alone(self, tmp_path: Path) -> None:
        # After wait() the PID/PGID may already belong to an unrelated
        # process; _kill_process_group must not signal it.  The shell
        # leaves a descendant in its group that answers once released:
        # a group signal after the reap would kill it before it answers.
        release, ack = tmp_path / "release", tmp_path / "ack"
        released = f"[ -e {shlex.quote(str(release))} ]"
        descendant = (
            f"i=0; while ! {released} && [ $i -lt 600 ]; do sleep 0.05; i=$((i+1)); done;"
            f" {released} && echo ok > {shlex.quote(str(ack))}"
        )
        process = popen_process_group(
            **_popen_kwargs(f"({descendant}) </dev/null >/dev/null 2>&1 & exit 0"),
        )
        try:
            assert process.wait(timeout=10) == 0
            _kill_process_group(process)  # must leave the reaped shell's group alone
        finally:
            try:
                release.touch()  # the descendant ends on its own
            finally:
                _reap(process)  # a shell that never exited; a reaped one is left alone
        assert wait_for(ack.exists, timeout=30), "the reaped shell's group was signalled"

    def test_live_process_group_is_still_killed(self) -> None:
        process = popen_process_group(**_popen_kwargs("sleep 300"))
        try:
            assert process.poll() is None
            _kill_process_group(process)
            if IS_WINDOWS:  # taskkill /F reports no signal, only a non-zero exit
                assert process.wait(timeout=10) != 0
            else:
                assert process.wait(timeout=10) == -signal.SIGKILL
        finally:
            _reap(process)


class TestBashUniformErrorContract:
    """F-R1: streaming and non-streaming Bash behave identically."""

    def test_output_parity_with_and_without_stream_callback(
        self, tmp_path: Path,
    ) -> None:
        streamed: list[str] = []
        with_cb = UsefulTools(
            work_dir=str(tmp_path), stream_callback=streamed.append,
        )
        without_cb = UsefulTools(work_dir=str(tmp_path))
        cmd = "echo out-line; echo err-line >&2; exit 3"
        out_a = with_cb.Bash(cmd, "probe")
        out_b = without_cb.Bash(cmd, "probe")
        assert out_a == out_b
        assert out_a.startswith("Error (exit code 3):")
        assert "out-line" in out_a and "err-line" in out_a
        assert any("out-line" in chunk for chunk in streamed)

    def test_a_long_command_runs_whole(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A command past 8,186 characters runs to its end: on Windows Git bash cut such an
        argument and ran what was left, here the `echo` without its pipe and last line."""
        # The variable is the Windows transport of a long command; one
        # inherited from the caller's environment would show up below.
        monkeypatch.delenv("KISS_BASH_COMMAND", raising=False)
        tools = UsefulTools(work_dir=str(tmp_path))
        out = tools.Bash(
            "echo " + "x" * 20000 + " | wc -c\necho \"$KISS_BASH_COMMAND\" end", "long",
        )
        assert out.split() == ["20001", "end"], out[:200]

    def test_launch_failure_is_the_same_error_result_with_a_stream_callback(
        self, tmp_path: Path,
    ) -> None:
        """A shell that cannot be launched (its directory cannot be entered)
        is the same ``Error:`` result with a stream callback as without
        it: only an exception of the callback itself propagates (A10-2)."""
        if IS_WINDOWS or os.geteuid() == 0:
            pytest.skip("needs a directory the test user may not enter")
        locked = tmp_path / "locked"
        locked.mkdir()
        locked.chmod(0)
        try:
            streamed: list[str] = []
            with_cb = UsefulTools(work_dir=str(locked), stream_callback=streamed.append)
            without_cb = UsefulTools(work_dir=str(locked))
            out_b = without_cb.Bash("echo hi", "probe", timeout_seconds=10)
            out_a = with_cb.Bash("echo hi", "probe", timeout_seconds=10)
        finally:
            locked.chmod(0o700)
        assert out_b.startswith("Error:") and "Permission denied" in out_b, out_b
        assert out_a == out_b
        assert streamed == []


class TestFileLockNonBlocking:
    """F-R4: ``exclusive_file_lock``'s non-blocking mode and lock-file mode."""

    def test_blocking_acquire_yields_truthy_and_sets_mode(
        self, tmp_path: Path,
    ) -> None:
        lock_path = tmp_path / "locks" / "probe.lock"
        with exclusive_file_lock(lock_path) as held:
            assert held is True
        if not IS_WINDOWS:  # Windows has no POSIX mode bits to tighten
            assert stat.S_IMODE(os.stat(lock_path).st_mode) == 0o600

    def test_nonblocking_yields_false_while_held_elsewhere(
        self, tmp_path: Path,
    ) -> None:
        lock_path = tmp_path / "probe.lock"
        with exclusive_file_lock(lock_path) as outer:
            assert outer is True
            # A second descriptor of the same file is an independent
            # flock holder: this is real contention, not a double.
            with exclusive_file_lock(lock_path, blocking=False) as inner:
                assert inner is False, (
                    "non-blocking acquire must report contention, "
                    "not wait"
                )
        # Released: the non-blocking path must acquire immediately.
        with exclusive_file_lock(lock_path, blocking=False) as held:
            assert held is True
