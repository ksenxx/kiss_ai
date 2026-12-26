# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The staged diff handed to the commit-message LLM is bounded.

Field incident (``~/.kiss/kiss-web-stderr.log``, 2026-09-23 15:11 UTC):
a task had copied 38,081 benchmark result files (38.5 million lines)
into its worktree.  "Auto-commit and merge" ran ``git diff --cached``
over all of it and read the whole patch into one Python string for
the commit-message prompt; the daemon grew to 45 GB and the merge
thread, which held the tab's ``is_merging`` claim, never finished, so
every main-tree task was refused with "A worktree merge is in
progress" until the daemon was restarted.

Everything here runs against real git repositories; the watchdog case
uses a real ``diff.external`` helper that hangs.
"""

from __future__ import annotations

import errno
import logging
import os
import re
import shlex
import sys
import threading
import time
from pathlib import Path

import pytest

from kiss.agents.sorcar import git_worktree
from kiss.agents.sorcar.git_worktree import (
    COMMIT_MESSAGE_DIFF_LIMIT_BYTES,
    GitWorktreeOps,
    _git_stdout_head,
)
from kiss.agents.sorcar.sorcar_agent import auto_commit_changes
from kiss.core.processes import IS_WINDOWS, PIPE_GIVE_UP_SECONDS, run_process_group
from kiss.tests.agents.sorcar.conftest import make_repo

# The git watchdog of the hang tests: seconds of margin for a busy machine
# to fork git and its helper and let the helper print before it is due.
_WATCHDOG_SECONDS = 3.0


def _git(cwd: Path, *args: str) -> str:
    """Run git in *cwd* (bounded at 60 s) and return its stdout, byte for byte.

    Decoded from bytes rather than read in text mode: the product
    returns git's output verbatim, and on Windows the files written
    here contain ``\\r\\n`` (text-mode writes), so a reference read
    with universal newlines would drop the ``\\r`` the patch contains.
    The environment is the product's own, so the reference patch is
    formatted by the same git config as the one under test.
    """
    result = run_process_group(["git", *args], 60, cwd=str(cwd), text=False)
    result.check_returncode()
    return result.stdout.decode("utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository with one commit."""
    return make_repo(tmp_path, {"README.md": "hello\n"})


def _stage_big_file(repo: Path, name: str, lines: int) -> None:
    """Stage a generated file of *lines* distinct lines."""
    (repo / name).write_text(
        "".join(f"result line {i} " + "x" * 40 + "\n" for i in range(lines)),
        encoding="utf-8",
    )
    _git(repo, "add", name)


def test_no_staged_changes(repo: Path) -> None:
    assert GitWorktreeOps.has_staged_changes(repo) is False
    assert GitWorktreeOps.staged_diff(repo) == ""


def test_small_diff_is_returned_whole(repo: Path) -> None:
    (repo / "README.md").write_text("hello\nworld\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    assert GitWorktreeOps.has_staged_changes(repo) is True
    expected = _git(repo, "diff", "--cached").strip()
    assert GitWorktreeOps.staged_diff(repo) == expected
    assert "[Patch truncated" not in expected


def test_huge_diff_is_capped_and_summarised(repo: Path) -> None:
    """A multi-megabyte patch yields a bounded prompt that still names
    every file and the totals."""
    _stage_big_file(repo, "results.txt", 60_000)  # ~3.5 MB
    (repo / "note.txt").write_text("small\n", encoding="utf-8")
    _git(repo, "add", "note.txt")
    full_size = len(_git(repo, "diff", "--cached").encode())
    assert full_size > COMMIT_MESSAGE_DIFF_LIMIT_BYTES

    text = GitWorktreeOps.staged_diff(repo)

    assert len(text.encode()) < 2 * COMMIT_MESSAGE_DIFF_LIMIT_BYTES
    assert text.startswith(
        f"[Patch truncated to its first {COMMIT_MESSAGE_DIFF_LIMIT_BYTES:,} bytes; "
    )
    assert "2 files changed, 60001 insertions(+)" in text
    # The --stat head names both files even though the patch head only
    # reaches the first one.
    assert re.search(r"note\.txt\s+\|\s+1 \+", text)
    assert re.search(r"results\.txt\s+\|\s+60000 \+", text)
    assert "diff --git a/note.txt b/note.txt" in text
    # The patch head ends on a complete line, not mid-way through one.
    assert re.fullmatch(r"\+result line \d+ x{40}", text.rsplit("\n", 1)[-1])
    assert text.count("\n+result line") < 60_000


def test_stdout_head_without_newline_keeps_the_bytes(repo: Path) -> None:
    """A cap smaller than the first line cannot cut back to a line
    boundary and returns the raw head."""
    (repo / "README.md").write_text("hello\nworld\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    text, truncated = _git_stdout_head("diff", "--cached", cwd=repo, max_bytes=4)
    assert (text, truncated) == ("diff", True)
    text, truncated = _git_stdout_head("diff", "--cached", cwd=repo, max_bytes=1_000_000)
    assert truncated is False
    assert text.strip() == _git(repo, "diff", "--cached").strip()


def test_stdout_head_watchdog_kills_a_hung_git_and_reports_truncation(
    repo: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A git that stops producing output is killed at the timeout and
    its partial output is flagged incomplete, never returned as whole."""
    (repo / "README.md").write_text("hello\nworld\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    hang = tmp_path / "hang.sh"
    hang.write_text(
        '#!/bin/sh\n[ -n "$HANG_WARM_UP" ] && exit 0\n'
        "echo PARTIAL-LINE\necho more\nsleep 30\n",
        encoding="utf-8",
        newline="\n",
    )
    hang.chmod(0o755)
    # git hands diff.external to its POSIX shell (Git bash on Windows), where
    # a native ``C:\...`` path loses its backslashes (use forward slashes)
    # and a space splits the path into words (quote it).
    external = f"diff.external={shlex.quote(hang.as_posix())}"
    # Run the helper once before timing: macOS assesses a freshly written
    # executable on its first exec (0.1-0.7 s measured).  The watchdog
    # still leaves a busy machine seconds to fork git and its shell.
    run_process_group(
        ["git", "-c", external, "diff", "--cached"], 60,
        env={**os.environ, "HANG_WARM_UP": "1"}, cwd=str(repo), text=False,
    ).check_returncode()
    monkeypatch.setattr(git_worktree, "_GIT_TIMEOUT_SECONDS", _WATCHDOG_SECONDS)
    started = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="kiss.agents.sorcar.git_worktree"):
        text, truncated = _git_stdout_head(
            "-c", external, "diff", "--cached", cwd=repo, max_bytes=10_000,
        )
    elapsed = time.monotonic() - started
    assert _WATCHDOG_SECONDS <= elapsed < _WATCHDOG_SECONDS + PIPE_GIVE_UP_SECONDS + 5
    assert truncated is True
    assert text == "PARTIAL-LINE\nmore"  # the helper printed, then hung
    # The message names the bound in force for the call, read when it ran.
    message = f"timed out after {_WATCHDOG_SECONDS}s"
    assert any(message in r.getMessage() for r in caplog.records), [
        r.getMessage() for r in caplog.records
    ]


# Writes until the release file appears or its own deadline passes, so it
# never needs a signal by PID (a PID that may have been reused by then).
_SPEWING_CHILD = """
import os, sys, time
os.setsid()
release, deadline = sys.argv[1], time.monotonic() + float(sys.argv[2])
try:
    while not os.path.exists(release) and time.monotonic() < deadline:
        sys.stdout.write("x" * 100 + "\\n")
        sys.stdout.flush()
        time.sleep(0.2)
except BrokenPipeError:  # the reader gave up and closed the pipe
    pass
os._exit(0)
"""


def _read_head_in_thread(
    args: tuple[str, ...], cwd: Path, max_bytes: int,
) -> tuple[threading.Thread, list[tuple[str, bool]]]:
    """Start ``_git_stdout_head`` on a daemon thread; its result lands in the list."""
    results: list[tuple[str, bool]] = []

    def run() -> None:
        results.append(_git_stdout_head(*args, cwd=cwd, max_bytes=max_bytes))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, results


@pytest.mark.skipif(IS_WINDOWS, reason="a Job Object kills every descendant on Windows")
def test_stdout_head_gives_up_on_an_escaped_child_that_keeps_writing(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A descendant git left in its own session that keeps the pipe busy
    cannot hold the reader past the grace after the watchdog: the give-up
    deadline is absolute, not reset by every chunk."""
    spew = tmp_path / "spew.py"
    spew.write_text(_SPEWING_CHILD, encoding="utf-8")
    release = tmp_path / "release"
    limit = _WATCHDOG_SECONDS + PIPE_GIVE_UP_SECONDS + 3.0
    argv = [sys.executable, str(spew), str(release), str(limit + 10)]
    monkeypatch.setattr(git_worktree, "_GIT_TIMEOUT_SECONDS", _WATCHDOG_SECONDS)
    started = time.monotonic()
    thread, results = _read_head_in_thread(
        ("-c", f"alias.spew=!{shlex.join(argv)}", "spew"), repo, max_bytes=1_000_000,
    )
    thread.join(limit)
    elapsed = time.monotonic() - started
    try:
        assert not thread.is_alive(), f"still reading the pipe after {limit}s"
    finally:
        release.touch()  # the writer stops, which also ends a reader still on its pipe
        thread.join(10)
    assert _WATCHDOG_SECONDS + PIPE_GIVE_UP_SECONDS <= elapsed < limit
    text, truncated = results[0]
    assert truncated is True
    assert text.startswith("x" * 100)


@pytest.mark.skipif(IS_WINDOWS, reason="POSIX descriptor limit")
def test_stdout_head_reads_a_pipe_above_the_select_limit(repo: Path) -> None:
    """A daemon with more than ``FD_SETSIZE`` descriptors open still reads git's stdout."""
    reserve = 16  # descriptors git's spawn needs (pipes, exec-error pipe), freed again below
    held: list[int] = []
    spare: list[int] = []
    try:
        try:
            # Descriptors are handed out lowest first, so once the newest is past
            # FD_SETSIZE (1024), every lower number is taken and the spares are above it.
            while not held or held[-1] < 1024:
                held.append(os.open(os.devnull, os.O_RDONLY))
            while len(spare) < reserve:
                spare.append(os.open(os.devnull, os.O_RDONLY))
        except OSError as exc:
            if exc.errno != errno.EMFILE:
                raise
            pytest.skip(f"the descriptor limit stops at {len(held) + len(spare)} more open files")
        while spare:  # git's pipes now get numbers above 1024
            os.close(spare.pop())
        text, truncated = _git_stdout_head("--version", cwd=repo, max_bytes=1000)
    finally:
        for fd in held + spare:
            os.close(fd)
    assert text.startswith("git version")
    assert truncated is False


def test_has_staged_changes_reports_git_failures(
    repo: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """A git failure (rc > 1) is logged and treated as staged so the
    following commit attempt surfaces git's own error."""
    (repo / ".git" / "index").write_bytes(b"DIRC garbage")
    with caplog.at_level(logging.WARNING, logger="kiss.agents.sorcar.git_worktree"):
        assert GitWorktreeOps.has_staged_changes(repo) is True
    assert any(
        "git diff --cached --quiet failed" in r.getMessage() and "rc=128" in r.getMessage()
        for r in caplog.records
    ), [r.getMessage() for r in caplog.records]


def test_unborn_head_repository(tmp_path: Path) -> None:
    """A repository without any commit compares the index to the empty tree."""
    _git(tmp_path, "init", "-q")
    assert GitWorktreeOps.has_staged_changes(tmp_path) is False
    (tmp_path / "a.txt").write_text("a\n", encoding="utf-8")
    _git(tmp_path, "add", "a.txt")
    assert GitWorktreeOps.has_staged_changes(tmp_path) is True
    assert "diff --git a/a.txt b/a.txt" in GitWorktreeOps.staged_diff(tmp_path)


def test_auto_commit_hands_a_bounded_diff_to_the_message_generator(repo: Path) -> None:
    """The auto-commit path (worktree merge, task end) must never build
    the whole patch: the message generator sees the capped text."""
    (repo / "results.txt").write_text(
        "".join(f"line {i}\n" for i in range(200_000)), encoding="utf-8",
    )
    seen: list[str] = []

    def message_fn(commit_dir: Path, user_prompt: str | None, task_result: str | None) -> str:
        seen.append(GitWorktreeOps.staged_diff(commit_dir))
        return "test: capped commit"

    assert auto_commit_changes(repo, None, message_fn) is True
    assert len(seen) == 1
    assert seen[0].startswith("[Patch truncated")
    assert len(seen[0].encode()) < 2 * COMMIT_MESSAGE_DIFF_LIMIT_BYTES
    assert _git(repo, "log", "-1", "--format=%s").strip() == "test: capped commit"
    assert GitWorktreeOps.has_staged_changes(repo) is False
    # Nothing staged: the emptiness check runs without reading a patch.
    assert auto_commit_changes(repo, None, message_fn) is False
    assert len(seen) == 1
