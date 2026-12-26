# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests for ``Bash(background=True)`` and the ``bash_job`` primitive.

A background job is started detached (own session, stdin from
``/dev/null``, stdout and stderr into ``bash_jobs/<id>.log`` of the
agent's scratch dir, never of its work dir) and ``Bash`` returns at once
with a job id.  ``bash_job`` then reports the
job's status and log tail (``tail``), blocks until it exits (``wait``), or
kills its whole process group (``kill``).  Every test drives the real
tool objects against real shell processes; nothing is mocked.

A Stop or a failure landing between the job's spawn and its
registration is covered by ``test_concaudit_f2_bash_setup_failure.py``.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import threading
import time
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.sorcar_agent import SorcarAgent
from kiss.agents.sorcar.useful_tools import JOB_LOG_DIR, UsefulTools
from kiss.core.kiss_tmp import kiss_tmp_dir
from kiss.core.processes import exited_unreaped, kill_process_tree, pid_alive
from kiss.core.secret_redaction import add_secrets
from kiss.core.tool_interrupt import (
    ToolCallInterrupted,
    end_tool_call,
    interrupt_tool_call,
    new_tool_call,
    register_tool_call,
    unregister_tool_call,
)
from kiss.tests.conftest import source_pinned_env
from kiss.tests.server.pause import Pause, noted

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX shell/process-group semantics"
)

_JOB_ID_RE = re.compile(r"Started background job (j[0-9a-f]{8}) \(pid (\d+)\)")
_RELEASE_GATE = (
    "n=0; while [ ! -f go ]; do "
    "[ $n -lt 1200 ] || { echo 'release gate timed out' >&2; exit 1; }; "
    "n=$((n+1)); sleep 0.05; done"
)


def _start(tools: UsefulTools, command: str) -> tuple[str, int, Path]:
    """Start *command* in the background and return ``(job_id, pid, log_path)``."""
    result = tools.Bash(command, "start a background job", background=True)
    match = _JOB_ID_RE.search(result)
    assert match, result
    log_line = next(line for line in result.splitlines() if line.startswith("Log: "))
    return match.group(1), int(match.group(2)), Path(log_line[len("Log: "):])


def _shown_tail(tools: UsefulTools, directory: Path, name: str, end: str, chars: int) -> str:
    """Return the *chars* characters ``bash_job`` shows of a one-line log that ends with *end*."""
    marker = "--- last 3 log lines ---\n"
    (directory / name).write_text("p" * 5000 + end, encoding="utf-8")
    job_id, _pid, _log = _start(tools, f"cat {name}")
    tools.bash_job(job_id, action="wait", timeout_seconds=20)
    header = tools.bash_job(job_id, tail_lines=3).index(marker) + len(marker)
    return tools.bash_job(job_id, tail_lines=3, max_output_chars=header + chars)[header:]


def _check_tail_secret_windows(tmp_path: Path) -> None:
    """Exercise the tail windows in a fresh interpreter with an empty key store."""
    secret, packed = "S16-tail-credential-0123456789abcdefghij", "s16-tail-packed-0123456789"
    add_secrets({"S16_TAIL_KEY": secret, "KEY": packed})
    tools = UsefulTools(work_dir=str(tmp_path))
    shown = _shown_tail(tools, tmp_path, "ascii", secret + "TRAILER", 30)
    assert shown == "p" * 11 + "S16_TAIL_KEY" + "TRAILER"
    shown = _shown_tail(tools, tmp_path, "wide", secret + "\U0001f600" * 25, 30)
    assert shown == "L_KEY" + "\U0001f600" * 25
    shown = _shown_tail(tools, tmp_path, "packed", packed * 60 + "x" * 20, 100)
    assert re.fullmatch("[KEY]+x{20}", shown), shown
    parted = "\U0001f600" + "w" * 297 + "YZ"
    add_secrets({"KEY": parted})
    shown = _shown_tail(tools, tmp_path, "parted", parted * 10 + "x" * 20, 162)
    assert re.fullmatch("[KEY]+x{20}", shown), shown


def _wait_pid_dead(pid: int, timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not pid_alive(pid), f"pid {pid} still alive"


def _wait_for_text(path: Path, text: str, timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and text in path.read_text():
            return
        time.sleep(0.05)
    pytest.fail(f"{text!r} never appeared in {path}")


def _set_once(first: threading.Event, then: threading.Event) -> None:
    """Set *then* once *first* is set (given up after 10 s)."""
    if first.wait(10):
        then.set()


class TestStart:
    def test_returns_at_once_with_job_id_and_log_in_the_scratch_dir(self, tmp_path: Path) -> None:
        work, scratch = tmp_path / "work", tmp_path / "scratch"
        work.mkdir()
        tools = UsefulTools(work_dir=str(work), scratch_dir=str(scratch))
        started = time.monotonic()
        job_id, pid, log_path = _start(tools, "echo begin; sleep 20; echo never")
        assert time.monotonic() - started < 5
        assert log_path == scratch / JOB_LOG_DIR / f"{job_id}.log"  # shown by its absolute path
        assert pid_alive(pid)
        _wait_for_text(log_path, "begin")
        # The job runs in the agent's work_dir with a cleaned environment
        # and leaves nothing there: no ``tmp`` folder, no log.
        tools.bash_job(job_id, action="kill")
        _wait_pid_dead(pid)
        assert os.listdir(work) == []

    def test_job_runs_in_work_dir_and_survives_the_call(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        job_id, _pid, _log = _start(tools, "sleep 0.5; pwd > where.txt; echo done")
        report = tools.bash_job(job_id, action="wait", timeout_seconds=20)
        assert "exited with code 0" in report
        assert (tmp_path / "where.txt").read_text().strip() == str(tmp_path.resolve())

    def test_stderr_and_stdout_share_the_log(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        job_id, _pid, log_path = _start(tools, "echo out; echo err >&2; exit 3")
        report = tools.bash_job(job_id, action="wait", timeout_seconds=20)
        assert "exited with code 3" in report
        assert "out\n" in report and "err\n" in report
        assert log_path.read_text() == "out\nerr\n"

    def test_stdin_is_devnull(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        job_id, _pid, _log = _start(tools, "cat; echo eof-reached")
        report = tools.bash_job(job_id, action="wait", timeout_seconds=20)
        assert "exited with code 0" in report and "eof-reached" in report

    def test_timeout_seconds_does_not_apply_to_background(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        result = tools.Bash("sleep 2; echo late", "bg", timeout_seconds=0.1, background=True)
        job_id = _JOB_ID_RE.search(result).group(1)  # type: ignore[union-attr]
        report = tools.bash_job(job_id, action="wait", timeout_seconds=20)
        assert "exited with code 0" in report and "late" in report

    def test_without_a_scratch_dir_logs_in_the_agents_temp_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Tools built without a scratch dir (and without a work dir) keep the
        # log in the agents' temp directory itself, not where the job runs.
        monkeypatch.chdir(tmp_path)
        tools = UsefulTools()
        job_id, _pid, log_path = _start(tools, "pwd")
        assert log_path == kiss_tmp_dir() / JOB_LOG_DIR / f"{job_id}.log"
        assert "exited with code 0" in tools.bash_job(job_id, action="wait", timeout_seconds=20)
        assert log_path.read_text().strip() == str(tmp_path.resolve())
        assert os.listdir(tmp_path) == []

    @pytest.mark.parametrize("blocker", ["bash_jobs is a file", "the scratch dir is read-only"])
    def test_unwritable_log_dir_is_an_error(self, tmp_path: Path, blocker: str) -> None:
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        if blocker == "bash_jobs is a file":
            (scratch / JOB_LOG_DIR).write_text("a file where the log dir should be")
        else:
            if os.geteuid() == 0:
                pytest.skip("root writes into a read-only directory")
            scratch.chmod(0o500)
        tools = UsefulTools(work_dir=str(tmp_path), scratch_dir=str(scratch))
        try:
            result = tools.Bash("echo hi", "bg", background=True)
        finally:
            scratch.chmod(0o700)
        assert result.startswith("Error: could not start background job"), result
        assert tools._jobs == {}
        assert sorted(os.listdir(tmp_path)) == ["scratch"]

    def test_worktree_guard_runs_before_the_job_starts(self, tmp_path: Path) -> None:
        # A command that names the parent checkout of a worktree is refused
        # by the same guard as a foreground command, so nothing is launched.
        parent = tmp_path / "repo"
        worktree = parent / ".kiss-worktrees" / "kiss_wt-1-abc"
        worktree.mkdir(parents=True)
        marker = parent / "leaked"
        tools = UsefulTools(work_dir=str(worktree))
        result = tools.Bash(f"touch {shlex.quote(str(marker))}", "escape", background=True)
        assert result.startswith("Error:"), result
        assert tools._jobs == {}
        time.sleep(0.3)
        assert not marker.exists()


class TestBashJob:
    def test_tail_while_running_then_wait(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        job_id, pid, log_path = _start(
            tools,
            "for i in 1 2 3; do echo line$i; done; "
            f"{_RELEASE_GATE}; echo final",
        )
        try:
            _wait_for_text(log_path, "line3")
            tail = tools.bash_job(job_id)  # default action is "tail"
            assert f"Job {job_id}: running (pid {pid}, " in tail
            assert "Command: for i in 1 2 3" in tail
            assert f"Log: {log_path}" in tail
            assert tail.endswith("--- last 50 log lines ---\nline1\nline2\nline3\n")

            (tmp_path / "go").touch()
            started = time.monotonic()
            report = tools.bash_job(job_id, action="wait", timeout_seconds=30)
            assert time.monotonic() - started < 15
            assert f"Job {job_id}: exited with code 0" in report
            assert report.endswith("line1\nline2\nline3\nfinal\n")
        finally:
            try:
                (tmp_path / "go").touch()
            finally:
                tools.bash_job(job_id, action="kill")
                tools._jobs[job_id].ended.result(timeout=10)

    def test_wait_on_finished_job_returns_immediately(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        job_id, pid, _log = _start(tools, "echo quick")
        _wait_pid_dead(pid)
        started = time.monotonic()
        report = tools.bash_job(job_id, action="wait", timeout_seconds=60)
        assert time.monotonic() - started < 2
        assert "exited with code 0" in report

    def test_wait_times_out_and_leaves_the_job_running(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        job_id, pid, _log = _start(tools, "sleep 30")
        started = time.monotonic()
        report = tools.bash_job(job_id, action="wait", timeout_seconds=1)
        elapsed = time.monotonic() - started
        assert 0.9 <= elapsed < 5, elapsed
        assert "running (pid" in report
        assert pid_alive(pid)
        tools.bash_job(job_id, action="kill")
        _wait_pid_dead(pid)

    def test_kill_takes_the_whole_process_group(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        child_pid_file = tmp_path / "child.pid"
        job_id, pid, _log = _start(
            tools, "sleep 60 & echo $! > child.pid; wait",
        )
        _wait_for_text(child_pid_file, "\n")
        child_pid = int(child_pid_file.read_text().strip())
        assert pid_alive(child_pid)
        report = tools.bash_job(job_id, action="kill")
        assert f"Job {job_id}: killed by signal 9" in report
        _wait_pid_dead(pid)
        _wait_pid_dead(child_pid)
        # Killing again is a no-op that still reports the final status.
        assert "killed by signal 9" in tools.bash_job(job_id, action="kill")

    def test_kill_reaches_daemonized_descendants_of_an_exited_shell(
        self, tmp_path: Path,
    ) -> None:
        # ``sh -c "server &"`` exits at once and leaves the server in the
        # job's process group; kill must still reach it.
        tools = UsefulTools(work_dir=str(tmp_path))
        child_pid_file = tmp_path / "daemon.pid"
        job_id, pid, _log = _start(tools, "sleep 60 & echo $! > daemon.pid")
        _wait_for_text(child_pid_file, "\n")
        assert "exited with code 0" in tools.bash_job(job_id, action="wait", timeout_seconds=10)
        child_pid = int(child_pid_file.read_text().strip())
        assert pid_alive(child_pid)
        report = tools.bash_job(job_id, action="kill")
        assert "exited with code 0" in report
        _wait_pid_dead(child_pid)
        # With the whole group gone, a second kill finds nothing (ESRCH).
        assert "exited with code 0" in tools.bash_job(job_id, action="kill")

    def test_kill_reaches_descendants_of_a_shell_that_exits_during_the_kill(
        self, tmp_path: Path,
    ) -> None:
        # The kill finds the shell running, then the shell exits before
        # the group is signalled: the daemonized child is still in the
        # group named after the shell's pid and must not outlive the kill.
        # Nothing reaps the shell meanwhile: reaped (as the watcher did
        # while the calling thread was about to signal), its pid may name
        # a stranger's group by the time of the signal (B/S13-F5).
        tools = UsefulTools(work_dir=str(tmp_path))
        child_pid_file = tmp_path / "daemon.pid"
        killer: threading.Thread | None = None
        job_id, pid, _log = _start(
            tools, f"sleep 60 & echo $! > daemon.pid; {_RELEASE_GATE}",
        )
        try:
            _wait_for_text(child_pid_file, "\n")
            child_pid = int(child_pid_file.read_text().strip())
            report: list[str] = []
            shell = tools._jobs[job_id].process
            with Pause(kill_process_tree.__code__, lambda f: f["proc"] is shell) as pause:
                killer = threading.Thread(
                    target=lambda: report.append(tools.bash_job(job_id, action="kill")), daemon=True
                )
                killer.start()
                assert pause.paused.wait(10), "the kill never reached the group signal"
                (tmp_path / "go").touch()  # the shell exits only now, inside the kill
                deadline = time.monotonic() + 10
                while not exited_unreaped(shell) and time.monotonic() < deadline:
                    time.sleep(0.05)
                assert exited_unreaped(shell), "the released shell never exited"
                time.sleep(0.5)  # allow a competing reaper to run while the signal is pending
                assert shell.returncode is None, "the shell was reaped under a pending group signal"
                assert pid_alive(child_pid)
                pause.release()
                killer.join(20)
                assert not killer.is_alive(), "the kill did not finish"
            assert report and "exited with code 0" in report[0], report
            _wait_pid_dead(child_pid)
        finally:
            # Pause.__exit__ releases a held owner before any cleanup waits for it.
            try:
                (tmp_path / "go").touch()
            finally:
                try:
                    tools.bash_job(job_id, action="kill")
                    tools._jobs[job_id].ended.result(timeout=10)
                finally:
                    if killer is not None and killer.ident is not None:
                        killer.join(20)
                        assert not killer.is_alive(), "the killer thread survived cleanup"

    def test_a_status_read_during_the_reap_reports_the_exit(self, tmp_path: Path) -> None:
        # The watcher is held inside its reap, after ``waitpid`` and before
        # ``Popen`` records the status: the shell is no child to ask about
        # any more, and the status the watcher published first is the
        # answer (the job read as "running" there).
        tools = UsefulTools(work_dir=str(tmp_path))
        job_id, _pid, _log = _start(tools, "while [ ! -f go ]; do sleep 0.05; done; exit 3")
        shell = tools._jobs[job_id].process
        recording = subprocess.Popen._handle_exitstatus.__code__  # type: ignore[attr-defined]
        with Pause(recording, lambda f: f["self"] is shell) as pause:
            (tmp_path / "go").touch()
            assert pause.paused.wait(10), "the watcher never reaped the shell"
            assert shell.returncode is None
            assert "exited with code 3" in tools.bash_job(job_id)

    def test_tail_reads_only_the_end_of_a_large_log(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        job_id, _pid, log_path = _start(tools, "seq 1 200000")
        tools.bash_job(job_id, action="wait", timeout_seconds=30)
        assert log_path.stat().st_size > 1_000_000
        report = tools.bash_job(job_id, tail_lines=3, max_output_chars=300)
        assert report.endswith("199998\n199999\n200000\n"), report
        assert len(report) <= 300
        # The partial line at the read boundary is dropped, never shown.
        wide = tools.bash_job(job_id, tail_lines=1000, max_output_chars=600)
        assert len(wide) <= 600 and "truncated" not in wide
        lines = wide.split("--- last 1000 log lines ---\n", 1)[1].splitlines()
        assert lines and all(line.isdigit() for line in lines), lines
        assert int(lines[0]) == 200000 - len(lines) + 1

    def test_tail_window_on_a_line_boundary_keeps_the_whole_line(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        job_id, _pid, _log = _start(tools, "printf 'x\\nabc\\n'")
        tools.bash_job(job_id, action="wait", timeout_seconds=20)
        marker = "--- last 10 log lines ---\n"
        full = tools.bash_job(job_id, tail_lines=10)
        header_len = full.index(marker) + len(marker)
        assert full == full[:header_len] + "x\nabc\n"
        # A 4-byte window starts right after the first "\n": "abc\n" is whole.
        aligned = tools.bash_job(job_id, tail_lines=10, max_output_chars=header_len + 4)
        assert aligned.endswith(marker + "abc\n"), aligned
        # A 3-byte window starts inside "abc": the cut line is dropped.
        cut = tools.bash_job(job_id, tail_lines=10, max_output_chars=header_len + 3)
        assert cut.endswith(marker), cut

    def test_tail_of_a_progress_bar_log_shows_its_last_updates(self, tmp_path: Path) -> None:
        """A log rewriting one line with ``\\r`` (pip, docker pull, tqdm) has a tail.

        The tail window started mid-line and dropped everything up to
        the first ``\\n``, so a log of one long ``\\r``-rewritten line was
        reported as empty while it grew (A14-2 claude).
        """
        tools = UsefulTools(work_dir=str(tmp_path))
        job_id, _pid, log_path = _start(
            tools, "for i in $(seq 1 3000); do printf 'progress %04d\\r' $i; done; echo done",
        )
        tools.bash_job(job_id, action="wait", timeout_seconds=30)
        assert log_path.stat().st_size > 40_000 and log_path.read_bytes().count(b"\n") == 1
        report = tools.bash_job(job_id, tail_lines=3, max_output_chars=400)
        assert report.endswith("progress 2999\rprogress 3000\rdone\n"), report
        # One line without any line break in the window is shown from the window's start.
        # paste, not ``seq -s,``: BSD seq (macOS) ends its list with the separator
        job_id, _pid, _log = _start(tools, "seq 1 20000 | paste -sd, - | tr -d '\\n'")
        tools.bash_job(job_id, action="wait", timeout_seconds=30)
        report = tools.bash_job(job_id, tail_lines=3, max_output_chars=400)
        assert report.endswith(",19998,19999,20000") and len(report) <= 400, report

    def test_tail_of_one_long_line_is_cut_after_its_secrets_are_replaced(
        self, tmp_path: Path,
    ) -> None:
        """The end shown of a one-line log holds no part of a secret, wherever the cuts fall.

        S16/F6: the line's end was cut to the budget before the secrets
        of the result were replaced, so a secret the cut parted left
        its end in the report (``ascii``), as did one parted by the
        start of the bytes read from the log (``wide``: 30 characters
        are 120 bytes, which begin 20 bytes into the secret).  The
        bytes read before those, to hold such a secret whole, begin
        inside a secret themselves (``packed``: so many secrets that
        their names leave room for all that was read): its end stays
        out, and nothing but names and the ``x`` after them is shown.
        So it is when they begin inside the first character of the
        longest secret (``parted``: its 300 characters make them 2,400
        bytes, and the three bytes left of that character count as
        three more characters).
        """
        # add_secrets deliberately lasts for the interpreter's lifetime.  Keep
        # these longest-secret assumptions (and additions) out of the test worker.
        result = subprocess.run(
            [
                sys.executable, "-c",
                "import sys; from pathlib import Path; "
                "from kiss.tests.agents.sorcar.test_bash_background_jobs "
                "import _check_tail_secret_windows; "
                "_check_tail_secret_windows(Path(sys.argv[1]))",
                str(tmp_path),
            ],
            env=source_pinned_env(KISS_HOME=str(tmp_path / "kiss-home")),
            capture_output=True, text=True, timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    def test_tail_of_one_long_line_tells_nothing_of_somebody_elses_secret(
        self, tmp_path: Path,
    ) -> None:
        """How much of a one-line log is shown does not follow a secret that is not the caller's.

        The lead read before the line's end was twice the longest secret
        of anyone, so the length of the tail a user was shown told them
        how long the machine's key or another user's project key is: a
        log of the caller's own secret back to back is replaced by names
        far shorter than the budget, so what is shown is what was read.
        The lead now follows the caller's own secrets: a secret of
        somebody else is only in the log if the caller's program printed
        it, so the caller knew it already.
        """
        own = "x16-own-" + "0123456789" * 4
        add_secrets({"A": own})
        tools = UsefulTools(work_dir=str(tmp_path))
        before = _shown_tail(tools, tmp_path, "other-before", own * 2000, 1000)
        # Longer than every secret the tests of this module register as the caller's own
        # (300 characters, in the test above): the registry is the process's, so a shorter
        # one would change nothing in a run of the whole module, with the lead as it was.
        add_secrets({"X16_OTHER_KEY": "o" * 900}, own=False)
        after = _shown_tail(tools, tmp_path, "other-after", own * 2000, 1000)
        assert set(after) <= set("A") and len(after) == len(before), (before, after)

    def test_tail_budget_counts_characters_not_bytes(self, tmp_path: Path) -> None:
        """A UTF-8 line that fits ``max_output_chars`` is shown, not lost to its byte count.

        The character budget left after the header was read as a byte
        budget, so a line of 31 characters and 91 bytes started the
        window mid-line and was dropped although it fit (A14-4 fable).
        """
        tools = UsefulTools(work_dir=str(tmp_path))
        line = "\u754c" * 30
        job_id, _pid, _log = _start(tools, f"printf '%s\\n' {line}")
        tools.bash_job(job_id, action="wait", timeout_seconds=20)
        full = tools.bash_job(job_id, tail_lines=50)
        assert full.endswith("--- last 50 log lines ---\n" + line + "\n"), full
        assert tools.bash_job(job_id, tail_lines=50, max_output_chars=len(full)) == full
        # One character short: the line does not fit, and nothing of it is shown.
        assert tools.bash_job(job_id, tail_lines=50, max_output_chars=len(full) - 1).endswith(
            "--- last 50 log lines ---\n"
        )

    def test_tail_lines_and_truncation(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        job_id, _pid, log_path = _start(tools, "seq 1 100")
        tools.bash_job(job_id, action="wait", timeout_seconds=20)
        report = tools.bash_job(job_id, tail_lines=3)
        assert report.endswith("--- last 3 log lines ---\n98\n99\n100\n")
        assert "\n97\n" not in report
        assert tools.bash_job(job_id, tail_lines=0).endswith("--- last 0 log lines ---\n")
        # The tail is cut to what fits under max_output_chars, whole lines only.
        narrow = tools.bash_job(job_id, tail_lines=100, max_output_chars=400)
        assert len(narrow) <= 400 and narrow.endswith("\n99\n100\n") and "\n1\n" not in narrow
        # A cap smaller than the header cuts what follows the status line, never the status:
        # the coding SEA's gate reads the job's exit from it (the Bash result's defect of the
        # cross finding of B2 and B4, 2026-11-12, in the job report).
        status = f"Job {job_id}: exited with code 0\n"
        tiny = tools.bash_job(job_id, tail_lines=100, max_output_chars=60)
        assert len(tiny) == 60 and tiny.startswith(status + "Command: seq 1 100\n"), tiny
        assert tools.bash_job(job_id, tail_lines=100, max_output_chars=1) == status
        log_path.unlink()
        assert "(log unreadable:" in tools.bash_job(job_id)

    def test_unknown_job_and_bad_action(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        assert tools.bash_job("j00000000") == (
            "Error: unknown job id 'j00000000'. Known jobs: none."
        )
        job_id, _pid, _log = _start(tools, "echo hi")
        assert tools.bash_job("nope") == f"Error: unknown job id 'nope'. Known jobs: {job_id}."
        assert tools.bash_job(job_id, action="restart") == (
            "Error: action must be one of wait, tail, kill; got 'restart'."
        )
        tools.bash_job(job_id, action="wait", timeout_seconds=20)


class TestStop:
    def test_task_stop_kills_running_jobs(self, tmp_path: Path) -> None:
        stop = threading.Event()
        tools = UsefulTools(stop_event=stop, work_dir=str(tmp_path))
        job_id, pid, _log = _start(tools, "sleep 60")
        finished_id, finished_pid, _log = _start(tools, "echo done")
        _wait_pid_dead(finished_pid)
        stop.set()
        _wait_pid_dead(pid)
        assert "killed by signal 9" in tools.bash_job(job_id)
        assert "exited with code 0" in tools.bash_job(finished_id)

    def test_wait_ends_early_on_task_stop(self, tmp_path: Path) -> None:
        stop = threading.Event()
        tools = UsefulTools(stop_event=stop, work_dir=str(tmp_path))
        job_id, pid, _log = _start(tools, "sleep 60")
        waiting = threading.Event()
        stopper = threading.Thread(target=_set_once, args=(waiting, stop), daemon=True)
        stopper.start()
        try:
            started = time.monotonic()
            with Pause(UsefulTools._wait_for_job.__code__, partial(noted, waiting)):
                tools.bash_job(job_id, action="wait", timeout_seconds=60)
            assert waiting.is_set(), "the Stop landed before the wait began"
            assert time.monotonic() - started < 10
            _wait_pid_dead(pid)
        finally:
            stop.set()
            stopper.join(timeout=10)

    def test_tool_panel_interrupt_raises_from_wait(self, tmp_path: Path) -> None:
        tools = UsefulTools(work_dir=str(tmp_path))
        job_id, pid, _log = _start(tools, "sleep 60")
        outcome: dict[str, Any] = {}

        def run() -> None:
            token = new_tool_call("bash_job")
            register_tool_call(token)
            try:
                try:
                    outcome["result"] = tools.bash_job(job_id, action="wait", timeout_seconds=60)
                    end_tool_call(token)
                except ToolCallInterrupted:
                    outcome["interrupted"] = True
            finally:
                unregister_tool_call(token)

        thread = threading.Thread(target=run, daemon=True)
        waiting = threading.Event()
        try:
            with Pause(UsefulTools._wait_for_job.__code__, partial(noted, waiting)):
                thread.start()
                assert waiting.wait(10), "bash_job never began its wait"
            assert thread.ident is not None
            assert interrupt_tool_call(thread.ident, "bash_job") is True
            thread.join(timeout=30)
            assert not thread.is_alive()
            assert outcome == {"interrupted": True}, outcome
            # Interrupting the WAIT does not kill the job itself.
            assert pid_alive(pid)
        finally:
            tools.bash_job(job_id, action="kill")
        _wait_pid_dead(pid)


class TestRegistration:
    def test_bash_job_is_offered_next_to_bash(self, tmp_path: Path) -> None:
        agent = SorcarAgent("bg-tool-list")
        agent.work_dir = str(tmp_path)
        agent._use_web_tools = False
        tools = agent._get_tools()
        names = [t.__name__ for t in tools]
        assert names.index("Bash") + 1 == names.index("bash_job")
        bash = tools[names.index("Bash")]
        assert "background" in bash.__code__.co_varnames  # part of the model's schema
        job_id, _pid, log = _start(bash.__self__, "echo via-agent")  # type: ignore[attr-defined]
        report = tools[names.index("bash_job")](job_id, action="wait", timeout_seconds=20)
        assert "exited with code 0" in report and "via-agent" in report
        # The agent's tools log in the agent's scratch dir (the agents' temp
        # directory itself for a run with no task id), not in its work dir.
        assert Path(agent._host_scratch_dir()) == kiss_tmp_dir()
        assert log == kiss_tmp_dir() / JOB_LOG_DIR / f"{job_id}.log" and log.is_file()
        assert os.listdir(tmp_path) == []

    def test_jobs_survive_a_rebuilt_tool_list(self, tmp_path: Path) -> None:
        # The server reuses one agent per chat tab, and every prompt
        # rebuilds the tool list: a job started by the previous prompt
        # must still be addressable from the next one.
        agent = SorcarAgent("bg-registry")
        agent.work_dir = str(tmp_path)
        agent._use_web_tools = False
        first = {t.__name__: t for t in agent._get_tools()}
        job_id, pid, _log = _start(first["Bash"].__self__, "sleep 30")  # type: ignore[attr-defined]
        second = {t.__name__: t for t in agent._get_tools()}
        assert second["bash_job"] is not first["bash_job"]
        assert "running (pid" in second["bash_job"](job_id)
        assert "killed by signal 9" in second["bash_job"](job_id, action="kill")
        _wait_pid_dead(pid)

    def test_private_registry_without_a_host_agent(self, tmp_path: Path) -> None:
        a, b = UsefulTools(work_dir=str(tmp_path)), UsefulTools(work_dir=str(tmp_path))
        job_id, _pid, _log = _start(a, "echo private")
        assert b.bash_job(job_id).startswith("Error: unknown job id")
        assert "exited with code 0" in a.bash_job(job_id, action="wait", timeout_seconds=20)
