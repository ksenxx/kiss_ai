"""E2E tests: Bash must neither hang on nor kill pipe-holding background jobs.

Covers two historical bugs around background children that inherit the
tool's stdout pipe:

* The frozen sub-agent bug: a command like ``(sleep 30) & echo go`` exits
  immediately, but the backgrounded subshell inherits the stdout pipe.
  The old ``_bash_streaming`` timer callback saw ``process.poll() is not
  None`` and returned without unblocking anything, so ``readline()``
  blocked until every background child exited — 94 minutes in the
  observed incident.  The tool must return at the deadline instead.
* The silent background-job kill: the first fix unblocked the call by
  SIGKILLing the WHOLE process group at the deadline even when the shell
  itself had already exited successfully.  A deliberately detached job —
  ``cd d && nohup job > log 2>&1 < /dev/null &`` — wraps ``job`` in a
  pipe-holding ``&&``-subshell, so minutes after Bash returned
  success-looking output the framework SIGKILLed the user's nohup'd job
  (observed as whole pytest runs dying ~300 s after launch).  The group
  may be killed only on a GENUINE timeout (shell still running at the
  deadline); children of an exited shell must be left running.
"""

from __future__ import annotations

import os
import selectors
import shlex
import sys
import time
from pathlib import Path

import pytest

from kiss.agents.sorcar.useful_tools import UsefulTools

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX shell/process-group semantics"
)


def _readable(fd: int, timeout: float) -> bool:
    """Whether *fd* turns readable within *timeout* seconds (no select() fd limit)."""
    with selectors.DefaultSelector() as sel:
        sel.register(fd, selectors.EVENT_READ)
        return bool(sel.select(timeout))


def _at_eof(fd: int, timeout: float) -> bool:
    """Whether the non-blocking FIFO *fd* reads as closed by its writers within *timeout* seconds.

    Polled with reads: neither kqueue nor poll of macOS wakes for a FIFO
    whose last writer closed before the wait began.
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            return os.read(fd, 1) == b""
        except BlockingIOError:  # a writer still holds the FIFO open
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)


def _appears(path: Path, timeout: float) -> bool:
    """Whether *path* exists within *timeout* seconds."""
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)
    return True


def _background_job_command(control: Path) -> str:
    """Shell snippet of a job controlled through files in the folder *control*.

    It answers a ``ping`` file with a ``pong`` file, exits once a
    ``release`` file appears and touches ``gone`` on its way out.  It
    gives up on its own after 60 s, so a test that failed before
    releasing it leaks nothing for long.  No pid is ever signalled: a
    pid read from a file may name a stranger once the job is reaped.
    """
    return (
        f"cd {shlex.quote(str(control))} || exit 1; n=0; "
        "while [ ! -f release ] && [ $n -lt 1200 ]; do "
        "if [ -f ping ]; then touch pong; fi; n=$((n+1)); sleep 0.05; done; touch gone"
    )


def _assert_alive_then_release(control: Path) -> None:
    """Assert the job of :func:`_background_job_command` still answers, then end it.

    Used by the background-job survival tests: the ping is sent after
    Bash returned, so the pong proves the job outlived the call (the old
    deadline group-kill SIGKILLed it before Bash returned; a zombie does
    not answer).
    """
    (control / "ping").touch()
    try:
        assert _appears(control / "pong", 10), "background child was killed by the Bash deadline"
    finally:
        (control / "release").touch()
    assert _appears(control / "gone", 10), "background child did not exit on release"


def test_background_child_in_group_does_not_block_past_timeout(
    tmp_path: Path,
) -> None:
    """Shell exits fast, in-group background child holds the pipe.

    The tool must return at the deadline with the completed command's
    real output (not a timeout error, since the command itself finished
    successfully), and the background child must be LEFT RUNNING — the
    shell exited on time, so nothing timed out and nothing may be
    killed.
    """
    lines: list[str] = []
    tools = UsefulTools(stream_callback=lines.append, work_dir=str(tmp_path))
    start = time.monotonic()
    try:
        out = tools.Bash(
            f"sh -c {shlex.quote(_background_job_command(tmp_path))} & echo launched",
            "background child holds pipe",
            timeout_seconds=2,
        )
        elapsed = time.monotonic() - start
        assert elapsed < 15, f"Bash blocked for {elapsed:.1f}s on background child"
        assert "launched" in out
        assert "timeout" not in out.lower()
        _assert_alive_then_release(tmp_path)
    finally:
        (tmp_path / "release").touch()


def test_cd_prefixed_nohup_background_job_survives_deadline(
    tmp_path: Path,
) -> None:
    """The exact silent-kill incident: ``cd d && nohup job … & echo ok``.

    ``&`` backgrounds the whole ``&&`` list, so an intermediate subshell
    keeps the tool's stdout pipe open even though the job's own stdio is
    fully redirected.  The shell exits instantly, Bash returns "ok" at
    the deadline — and the nohup'd job must still be alive afterwards.
    The pre-fix code SIGKILLed the job's process group at the deadline
    while returning this very success-looking output (observed killing
    whole background pytest runs ~300 s after launch).
    """
    job = _background_job_command(tmp_path)
    log = tmp_path / "job.log"
    lines: list[str] = []
    tools = UsefulTools(stream_callback=lines.append, work_dir=str(tmp_path))
    start = time.monotonic()
    try:
        out = tools.Bash(
            f"cd {shlex.quote(str(tmp_path))} && "
            f"nohup sh -c {shlex.quote(job)} > {shlex.quote(str(log))} 2>&1 "
            "< /dev/null & echo ok",
            "cd && nohup launch",
            timeout_seconds=2,
        )
        elapsed = time.monotonic() - start
        assert elapsed < 15, f"Bash blocked for {elapsed:.1f}s on nohup launch"
        assert "ok" in out
        assert "timeout" not in out.lower()
        _assert_alive_then_release(tmp_path)
    finally:
        (tmp_path / "release").touch()


def test_non_streaming_cd_prefixed_nohup_job_survives_deadline(
    tmp_path: Path,
) -> None:
    """Non-streaming path of the same incident: the job must survive."""
    job = _background_job_command(tmp_path)
    tools = UsefulTools(work_dir=str(tmp_path))
    start = time.monotonic()
    try:
        out = tools.Bash(
            f"cd {shlex.quote(str(tmp_path))} && "
            f"nohup sh -c {shlex.quote(job)} > /dev/null 2>&1 "
            "< /dev/null & echo ok",
            "non-streaming cd && nohup launch",
            timeout_seconds=2,
        )
        elapsed = time.monotonic() - start
        assert elapsed < 15, f"Bash blocked for {elapsed:.1f}s on nohup launch"
        assert "ok" in out
        assert "timeout" not in out.lower()
        _assert_alive_then_release(tmp_path)
    finally:
        (tmp_path / "release").touch()


@pytest.mark.slow
def test_out_of_group_child_does_not_block_forever(tmp_path: Path) -> None:
    """A descendant that escapes the process group survives the group kill.

    ``os.setsid()`` is used (the ``setsid`` binary does not exist on macOS)
    so the child genuinely leaves the process group while inheriting the
    stdout pipe.  The tool must still return within timeout + grace instead
    of blocking until the escaped child exits, and the output streamed
    before the deadline must be preserved.
    """
    job = _background_job_command(tmp_path)
    escaper = f"import os; os.setsid(); os.execvp('sh', ['sh', '-c', {job!r}])"
    escape = (
        f"{shlex.quote(sys.executable)} -c {shlex.quote(escaper)} & echo escaped"
    )
    lines: list[str] = []
    tools = UsefulTools(stream_callback=lines.append, work_dir=str(tmp_path))
    start = time.monotonic()
    try:
        out = tools.Bash(escape, "escaped child holds pipe", timeout_seconds=2)
        elapsed = time.monotonic() - start
        assert elapsed < 20, f"Bash blocked for {elapsed:.1f}s on escaped child"
        assert "escaped" in out
        # Prove the scenario was real: the escaped child outlived the call.
        _assert_alive_then_release(tmp_path)
    finally:
        (tmp_path / "release").touch()


def test_non_streaming_background_child_returns_real_output(
    tmp_path: Path,
) -> None:
    """Non-streaming path: background child holds the pipe past the deadline.

    ``communicate(timeout=...)`` unblocks bounded either way, but the
    completed command's real output must be returned — not misreported
    as ``Error: Command execution timeout`` — matching the streaming path.
    """
    tools = UsefulTools(work_dir=str(tmp_path))
    start = time.monotonic()
    try:
        out = tools.Bash(
            f"sh -c {shlex.quote(_background_job_command(tmp_path))} & echo launched",
            "non-streaming background child",
            timeout_seconds=2,
        )
        elapsed = time.monotonic() - start
        assert elapsed < 15, f"Bash blocked for {elapsed:.1f}s on background child"
        assert "launched" in out
        assert "timeout" not in out.lower()
        _assert_alive_then_release(tmp_path)
    finally:
        (tmp_path / "release").touch()


def test_non_streaming_genuine_timeout_still_reported(tmp_path: Path) -> None:
    """Non-streaming path: a still-running command reports the timeout."""
    tools = UsefulTools(work_dir=str(tmp_path))
    start = time.monotonic()
    out = tools.Bash("sleep 30", "non-streaming timeout", timeout_seconds=1)
    elapsed = time.monotonic() - start
    assert elapsed < 12, f"timeout kill took {elapsed:.1f}s"
    assert out == "Error: Command execution timeout"


def test_genuine_timeout_of_running_command_still_reported(
    tmp_path: Path,
) -> None:
    """A command whose shell is still running at the deadline reports timeout."""
    lines: list[str] = []
    tools = UsefulTools(stream_callback=lines.append, work_dir=str(tmp_path))
    start = time.monotonic()
    out = tools.Bash(
        "echo started; sleep 30",
        "genuine timeout",
        timeout_seconds=1,
    )
    elapsed = time.monotonic() - start
    assert elapsed < 12, f"timeout kill took {elapsed:.1f}s"
    assert out.startswith("Error: Command execution timeout after 1s. Output before the timeout:")
    assert "started" in out


def test_fast_command_streams_and_returns_output(tmp_path: Path) -> None:
    """The happy path is unaffected: full output streamed and returned."""
    lines: list[str] = []
    tools = UsefulTools(stream_callback=lines.append, work_dir=str(tmp_path))
    out = tools.Bash("echo one; echo two", "fast path", timeout_seconds=10)
    assert "one\n" in lines
    assert "two\n" in lines
    assert "one" in out
    assert "two" in out


def test_raising_stream_callback_propagates_and_kills_command(
    tmp_path: Path,
) -> None:
    """A raising stream callback aborts the command and propagates.

    Pre-existing semantics (callback ran on the tool's calling thread):
    the exception escapes ``Bash`` and the process group is killed.  The
    reader-thread rewrite must preserve both.  Before its first line the
    shell opens a separate FIFO and writes a marker; it holds the writer
    until it exits.  EOF after the marker positively proves termination,
    unlike a missing ping response from a live but descheduled shell.
    """

    def boom(_line: str) -> None:
        raise RuntimeError("callback exploded")

    tools = UsefulTools(stream_callback=boom, work_dir=str(tmp_path))
    lifecycle = tmp_path / "lifecycle.fifo"
    os.mkfifo(lifecycle)
    reader = os.open(lifecycle, os.O_RDONLY | os.O_NONBLOCK)
    start = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="callback exploded"):
            tools.Bash(
                f"exec 9>{shlex.quote(str(lifecycle))}; printf 'ready\\n' >&9; "
                f"echo first; {_background_job_command(tmp_path)}",
                "callback failure",
                timeout_seconds=60,
            )
        elapsed = time.monotonic() - start
        assert elapsed < 15, f"Bash blocked for {elapsed:.1f}s after callback error"
        assert _readable(reader, 10), "command never opened its lifecycle pipe"
        assert os.read(reader, 6) == b"ready\n", "command never published its lifecycle"
        assert _at_eof(reader, 10), "command survived the callback failure"
    finally:
        try:
            (tmp_path / "release").touch()
        finally:
            os.close(reader)
