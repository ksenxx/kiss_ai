# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Cross-process reclaim must never destroy a LIVE process's worktree.

Race reproduced here (audit 2026-09-02, sorcar-infra):

``GitWorktreeOps.reclaim_orphaned_worktrees`` runs in every Sorcar
process (a ``kiss-web`` daemon and a ``kiss`` CLI run share the same
repository).  It protects live worktrees of *other* processes only via
the ``branch.<name>.kiss-owner-pid`` config — but

* ``GitWorktreeOps.create`` never recorded that owner pid: it was
  written later by ``ChatSorcarAgent._try_setup_worktree``, so a
  worktree that another process had just created (and was about to
  run a task in) looked like a legacy orphan and was squash-merged
  (a no-op) and DELETED under its owner;
* the owner check must run BEFORE every destructive branch, so a
  worktree whose recorded owner is another LIVE process is skipped
  until that process exits (and a recycled pid is not mistaken for
  the owner).

Every test drives real git repositories and a real second Python
process; nothing is mocked.
"""

from __future__ import annotations

import functools
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
from pathlib import Path
from typing import IO

import pytest

from kiss.agents.sorcar import git_worktree
from kiss.agents.sorcar.git_worktree import (
    _WORKTREE_SUBDIR,
    GitDirUnwritableError,
    GitWorktreeOps,
)
from kiss.core.file_lock import lock_exclusive
from kiss.core.kiss_error import KISSError
from kiss.core.processes import pid_alive, process_identity
from kiss.tests.conftest import posix_only, wait_for
from kiss.tests.lock_injection import inject


def _open_files() -> set[str]:
    """The paths this process holds open (Linux: the links of ``/proc/self/fd``)."""
    paths = set()
    for fd in os.listdir("/proc/self/fd"):
        try:
            paths.add(os.readlink(f"/proc/self/fd/{fd}"))
        except OSError:  # the descriptor of the listing itself, closed since
            continue
    return paths


class _StopOnceOpen:
    """A ``sys.monitoring`` line callback: the runner's Stop, on the first line with *path* open."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.stopped = False

    def __call__(self, _code: object, _line: int) -> None:
        if not self.stopped and self.path in _open_files():
            self.stopped = True  # first: the Stop may be raised before ``inject`` returns
            inject(threading.current_thread())


def _make_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", "-b", "main", str(path)], capture_output=True, check=True,
    )
    subprocess.run(
        ["git", "-C", str(path), "config", "user.email", "t@t.com"],
        capture_output=True, check=True,
    )
    subprocess.run(
        ["git", "-C", str(path), "config", "user.name", "T"],
        capture_output=True, check=True,
    )
    (path / "README.md").write_text("# repo\n")
    subprocess.run(["git", "-C", str(path), "add", "."], capture_output=True, check=True)
    subprocess.run(
        ["git", "-C", str(path), "commit", "-m", "initial"],
        capture_output=True, check=True,
    )
    return path


def _run_in_other_process(code: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run *code* in a fresh interpreter (a second Sorcar process)."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True, text=True, check=True, cwd=str(cwd), timeout=120,
    )


#: A process that creates the worktree ``argv[3]`` on branch ``argv[2]`` of
#: the repo ``argv[1]``, prints whether it did, and stays alive as its owner
#: until its stdin closes.
_CREATE_AND_STAY = (
    "import sys; from pathlib import Path\n"
    "from kiss.agents.sorcar.git_worktree import GitWorktreeOps\n"
    "repo, branch, wt_dir = sys.argv[1:4]\n"
    "print(GitWorktreeOps.create(Path(repo), branch, Path(wt_dir)), flush=True)\n"
    "sys.stdin.read()\n"
)

#: A process that holds the reclaim lock of the repo ``argv[1]``, says so,
#: and lets go when its stdin closes.
_HOLD_RECLAIM_LOCK = (
    "import sys; from pathlib import Path\n"
    "from kiss.agents.sorcar.git_worktree import _reclaim_process_lock\n"
    "with _reclaim_process_lock(Path(sys.argv[1])):\n"
    "    print('held', flush=True)\n"
    "    sys.stdin.read()\n"
)


def _append_line(stream: IO[str], lines: list[str]) -> None:
    lines.append(stream.readline())


def _printed_line(proc: subprocess.Popen[str], timeout: float = 60.0) -> str:
    """The next line *proc* prints, stripped; ``''`` when none comes within *timeout* seconds.

    The read is made on a thread of its own: the caller ends *proc* in its
    ``finally``, and with it a read that is still waiting.
    """
    assert proc.stdout is not None
    lines: list[str] = []
    reader = threading.Thread(target=_append_line, args=(proc.stdout, lines), daemon=True)
    reader.start()
    reader.join(timeout)
    return lines[0].strip() if lines else ""


def _create_into(created: list[bool], repo: Path, branch: str, wt_dir: Path) -> None:
    created.append(GitWorktreeOps.create(repo, branch, wt_dir))


def _ended_or_waits_for_a_file_lock(thread: threading.Thread) -> bool:
    """Whether *thread* ended, or is inside :func:`kiss.core.file_lock.lock_exclusive`."""
    frame = sys._current_frames().get(thread.ident or 0)
    while frame is not None and frame.f_code is not lock_exclusive.__code__:
        frame = frame.f_back
    return frame is not None or not thread.is_alive()


def _orphan_of_a_dead_process(repo: Path) -> tuple[str, Path]:
    """The branch and the folder of a worktree of *repo* whose owner, another process, exited."""
    proc = _run_in_other_process(
        f"""
        from pathlib import Path
        from kiss.agents.sorcar.git_worktree import _WORKTREE_SUBDIR, GitWorktreeOps
        repo = Path({str(repo)!r})
        branch = GitWorktreeOps.new_task_branch(repo)
        wt_dir = repo / _WORKTREE_SUBDIR / branch.replace("/", "_")
        assert GitWorktreeOps.create(repo, branch, wt_dir)
        print(branch)
        print(wt_dir)
        """,
        repo,
    )
    branch, wt_dir = proc.stdout.strip().splitlines()[-2:]
    return branch, Path(wt_dir)


_RECLAIM_IN_OTHER_PROCESS = """
    from pathlib import Path
    from kiss.agents.sorcar.git_worktree import GitWorktreeOps
    print(GitWorktreeOps.reclaim_orphaned_worktrees(Path({repo!r})))
"""


class TestCreateRecordsOwner:
    def setup_method(self) -> None:
        self.tmp = tempfile.mkdtemp()
        self.repo = _make_repo(Path(self.tmp) / "repo")

    def teardown_method(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_create_stamps_this_process_as_owner(self) -> None:
        branch = GitWorktreeOps.new_task_branch(self.repo)
        wt_dir = self.repo / _WORKTREE_SUBDIR / branch.replace("/", "_")
        assert GitWorktreeOps.create(self.repo, branch, wt_dir)
        assert GitWorktreeOps.load_owner_pid(self.repo, branch) == os.getpid()

    def test_failed_create_stamps_nothing(self) -> None:
        """``git worktree add`` refusing (branch already exists) returns
        False and leaves no owner-pid config behind for the branch."""
        assert not GitWorktreeOps.create(
            self.repo, "main", self.repo / _WORKTREE_SUBDIR / "dup",
        )
        assert GitWorktreeOps.load_owner_pid(self.repo, "main") is None
        assert not (self.repo / _WORKTREE_SUBDIR / "dup").exists()

    def test_other_process_does_not_reclaim_fresh_worktree(self) -> None:
        """The window between ``create`` and the agent's own owner-pid
        write must not let a second process merge-and-delete the
        worktree the first process is about to run a task in."""
        branch = GitWorktreeOps.new_task_branch(self.repo)
        wt_dir = self.repo / _WORKTREE_SUBDIR / branch.replace("/", "_")
        assert GitWorktreeOps.create(self.repo, branch, wt_dir)

        proc = _run_in_other_process(
            _RECLAIM_IN_OTHER_PROCESS.format(repo=str(self.repo)), self.repo,
        )

        assert proc.stdout.strip() == "0", proc.stdout + proc.stderr
        assert wt_dir.is_dir()
        assert GitWorktreeOps.branch_exists(self.repo, branch)

    @pytest.mark.parametrize(
        "lock_mode",
        [
            pytest.param(0o644, id="writable"),
            pytest.param(
                0o444, id="read-only", marks=posix_only("flock takes a file opened for reading"),
            ),
        ],
    )
    def test_create_waits_for_another_process_reclaim(self, lock_mode: int) -> None:
        """``create`` runs under the cross-process reclaim lock, so it can
        never interleave with a reclaim sweep that is already enumerating
        worktrees in another process.  A lock file this process may only
        read (another user created it) is the same lock: ``create`` went
        ahead without it while the other process held it."""
        branch = GitWorktreeOps.new_task_branch(self.repo)
        wt_dir = self.repo / _WORKTREE_SUBDIR / branch.replace("/", "_")
        created: list[bool] = []
        contender = threading.Thread(
            target=_create_into, args=(created, self.repo, branch, wt_dir), daemon=True,
        )
        holder = subprocess.Popen(
            [sys.executable, "-c", _HOLD_RECLAIM_LOCK, str(self.repo)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=str(self.repo),
        )
        try:
            assert _printed_line(holder) == "held"
            (self.repo / ".git" / "kiss-reclaim.lock").chmod(lock_mode)
            contender.start()
            assert wait_for(functools.partial(_ended_or_waits_for_a_file_lock, contender))
            # The other process holds the lock: ``create`` waits for it, and has made nothing.
            assert contender.is_alive() and not created and not wt_dir.exists()
            holder.communicate(timeout=60)  # closes its stdin: the holder lets go
            contender.join(60)
        finally:
            holder.kill()
            holder.wait(timeout=30)
        assert created == [True]
        assert wt_dir.is_dir()

    @posix_only("modes that deny the file's owner, and a FIFO")
    def test_nothing_runs_when_the_lock_cannot_be_taken(self) -> None:
        """A lock file that does not open or cannot be made, or a git dir git
        failed to name, is no leave to go on unlocked: another process may
        hold the lock, and the git dir's own folders may take what the git
        dir does not (the orphan's work was committed there, unlocked).
        Nor is the open held by a FIFO put where the lock file goes."""
        stale = Path(self.tmp) / "stale"  # a linked checkout whose repository is gone
        stale.mkdir()
        (stale / ".git").write_text(f"gitdir: {self.tmp}/gone/.git/worktrees/stale\n")
        with pytest.raises(KISSError, match="cannot be locked"):
            GitWorktreeOps.create(stale, "kiss/wt-unlocked", stale / "kiss_wt-unlocked")

        _branch, wt_dir = _orphan_of_a_dead_process(self.repo)
        (wt_dir / "notes").write_text("the orphan's work\n")
        tip = GitWorktreeOps.head_sha(wt_dir)
        git_dir = self.repo / ".git"
        lock = git_dir / "kiss-reclaim.lock"
        lock.chmod(0)
        if os.access(lock, os.R_OK):
            pytest.skip("this user (root) opens a file of any mode")
        with pytest.raises(KISSError, match="cannot open the repository lock"):
            GitWorktreeOps.reclaim_orphaned_worktrees(self.repo)

        lock.unlink()
        os.mkfifo(lock)
        reclaim = subprocess.run(  # an open that waits for the FIFO's other end ends with it
            [sys.executable, "-c",
             textwrap.dedent(_RECLAIM_IN_OTHER_PROCESS.format(repo=str(self.repo)))],
            capture_output=True, text=True, timeout=60,
        )
        assert "is not a regular file" in reclaim.stderr, reclaim.stderr

        lock.unlink()
        git_dir.chmod(0o555)
        try:
            with pytest.raises(GitDirUnwritableError, match="cannot create the repository lock"):
                GitWorktreeOps.reclaim_orphaned_worktrees(self.repo)
        finally:
            git_dir.chmod(0o755)
        assert GitWorktreeOps.head_sha(wt_dir) == tip
        assert GitWorktreeOps.status_porcelain(wt_dir).split() == ["??", "notes"]
        assert GitWorktreeOps.reclaim_orphaned_worktrees(self.repo) == 1
        assert (self.repo / "notes").read_text() == "the orphan's work\n"

    @pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="open files are read from /proc")
    def test_a_stop_as_the_lock_file_is_looked_at_closes_it(self) -> None:
        """A Stop between the open of the lock file and the look at what was
        opened left its descriptor open for good: the opener held it as a
        bare number, which no file object owned yet."""
        git_dir = self.repo / ".git"
        lock = str(git_dir / "kiss-reclaim.lock")
        Path(lock).touch()
        stop = _StopOnceOpen(lock)
        monitoring, tool = sys.monitoring, 4  # 3 is ``kiss.tests.server.pause``
        opening = [  # the functions between the open and the look, whatever they are called
            function.__code__ for name, function in vars(git_worktree).items()
            if name in ("_open_lock_fd", "_open_lock_file")
        ]
        monitoring.use_tool_id(tool, "lock-file-stop")
        monitoring.register_callback(tool, monitoring.events.LINE, stop)
        for code in opening:
            monitoring.set_local_events(tool, code, monitoring.events.LINE)
        try:
            with pytest.raises(KeyboardInterrupt):
                git_worktree._open_reclaim_lock(lock, git_dir)
        finally:
            for code in opening:
                monitoring.set_local_events(tool, code, 0)
            monitoring.register_callback(tool, monitoring.events.LINE, None)
            monitoring.free_tool_id(tool)
        assert stop.stopped
        assert lock not in _open_files()


class TestOwnerLiveness:
    def setup_method(self) -> None:
        self.tmp = tempfile.mkdtemp()
        self.repo = _make_repo(Path(self.tmp) / "repo")

    def teardown_method(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _create_worktree(self) -> tuple[str, Path]:
        branch = GitWorktreeOps.new_task_branch(self.repo)
        wt_dir = self.repo / _WORKTREE_SUBDIR / branch.replace("/", "_")
        assert GitWorktreeOps.create(self.repo, branch, wt_dir)
        return branch, wt_dir

    def test_other_process_keeps_live_worktree(self) -> None:
        """A worktree owned by THIS live process survives another
        process's reclaim pass."""
        branch, wt_dir = self._create_worktree()
        assert GitWorktreeOps.load_owner_pid(self.repo, branch) == os.getpid()

        proc = _run_in_other_process(
            _RECLAIM_IN_OTHER_PROCESS.format(repo=str(self.repo)), self.repo,
        )

        assert proc.stdout.strip() == "0", proc.stdout + proc.stderr
        assert wt_dir.is_dir()
        assert GitWorktreeOps.branch_exists(self.repo, branch)

    def test_worktree_of_dead_process_is_reclaimed(
        self, caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A worktree whose owning process has exited is an orphan and
        is reclaimed by the next pass."""
        branch, wt_dir = _orphan_of_a_dead_process(self.repo)
        assert wt_dir.is_dir()
        dead_pid = GitWorktreeOps.load_owner_pid(self.repo, branch)
        assert dead_pid is not None and dead_pid != os.getpid()
        assert not pid_alive(dead_pid)

        with caplog.at_level(logging.INFO, logger="kiss.agents.sorcar.git_worktree"):
            reclaimed = GitWorktreeOps.reclaim_orphaned_worktrees(self.repo)
        assert reclaimed == 1, (
            f"reclaim skipped the dead owner's worktree; main status="
            f"{GitWorktreeOps.status_porcelain(self.repo)!r} worktree status="
            f"{GitWorktreeOps.status_porcelain(wt_dir)!r} log="
            f"{[r.getMessage() for r in caplog.records]}"
        )
        assert not wt_dir.exists()
        assert not GitWorktreeOps.branch_exists(self.repo, branch)

    def test_worktree_owned_by_live_foreign_pid_is_skipped_until_it_dies(self) -> None:
        """In-process view of the same rule: a worktree whose recorded
        owner is another LIVE process is skipped; once that process
        exits the very same worktree is reclaimed."""
        branch, wt_dir = self._create_worktree()
        owner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            subprocess.run(
                ["git", "-C", str(self.repo), "config",
                 f"branch.{branch}.kiss-owner-pid", str(owner.pid)],
                capture_output=True, check=True,
            )
            assert GitWorktreeOps.reclaim_orphaned_worktrees(self.repo) == 0
            assert wt_dir.is_dir()
            assert GitWorktreeOps.branch_exists(self.repo, branch)
        finally:
            owner.kill()
            owner.wait(timeout=30)
        assert GitWorktreeOps.reclaim_orphaned_worktrees(self.repo) == 1
        assert not wt_dir.exists()
        assert not GitWorktreeOps.branch_exists(self.repo, branch)

    def test_recycled_owner_pid_is_not_mistaken_for_the_owner(self) -> None:
        """A live pid whose process is NOT the stamping process is a
        recycled pid: the worktree's owner is dead and it is reclaimed.

        The OS recycling of a dead owner's pid cannot be forced, so the
        stamp is built the way a recycled pid presents itself: the pid of
        a live stranger, with the identity of the real (other) owner, in
        the bounded form the product stores (this process's command line
        is longer than one argument may be when the run names a thousand
        test ids).
        """
        branch, wt_dir = self._create_worktree()
        stranger = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            real_owner_identity = process_identity(os.getpid(), utc=True)
            assert real_owner_identity is not None
            assert real_owner_identity != process_identity(stranger.pid, utc=True)
            stamp = f"{stranger.pid}:{GitWorktreeOps._bounded_identity(real_owner_identity)}"
            for key, value, reclaimed in (
                ("kiss-owner-pid", str(stranger.pid), 0),
                # The stamp of an earlier version holds a start time in a
                # zone nobody recorded: it cannot show the pid recycled.
                ("kiss-owner-identity", stamp, 0),
                ("kiss-owner-process", stamp, 1),
            ):
                subprocess.run(
                    ["git", "-C", str(self.repo), "config",
                     f"branch.{branch}.{key}", value],
                    capture_output=True, check=True,
                )
                assert GitWorktreeOps.reclaim_orphaned_worktrees(self.repo) == reclaimed
            assert not wt_dir.exists()
            assert not GitWorktreeOps.branch_exists(self.repo, branch)
        finally:
            stranger.kill()
            stranger.wait(timeout=30)

    def test_matching_owner_identity_keeps_the_worktree(self) -> None:
        """The stamp written by ``save_owner_pid`` (pid + identity of the
        live stamping process) protects the worktree while that process
        runs."""
        branch, wt_dir = self._create_worktree()
        owner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            identity = process_identity(owner.pid, utc=True)
            assert identity is not None
            for key, value in (
                ("kiss-owner-pid", str(owner.pid)),
                ("kiss-owner-process", f"{owner.pid}:{identity}"),
            ):
                subprocess.run(
                    ["git", "-C", str(self.repo), "config",
                     f"branch.{branch}.{key}", value],
                    capture_output=True, check=True,
                )
            assert GitWorktreeOps.reclaim_orphaned_worktrees(self.repo) == 0
            assert wt_dir.is_dir()
        finally:
            owner.kill()
            owner.wait(timeout=30)
        assert GitWorktreeOps.reclaim_orphaned_worktrees(self.repo) == 1

    @posix_only("`ps` prints the start time in the asker's time zone; Windows reads kernel32")
    def test_an_owner_in_another_time_zone_keeps_its_worktree(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The owner's stamp and a reader's probe agree whatever ``TZ`` each runs under.

        ``ps`` prints a start time in the time zone of whoever asks, so a
        daemon and a CLI run with different ``TZ`` read two start times
        for one process: the live owner looked like a recycled pid and
        its worktree was merged and deleted under it.
        """
        branch = GitWorktreeOps.new_task_branch(self.repo)
        wt_dir = self.repo / _WORKTREE_SUBDIR / branch.replace("/", "_")
        command = [sys.executable, "-c", _CREATE_AND_STAY, str(self.repo), branch, str(wt_dir)]
        with subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            env={**os.environ, "TZ": "IST-5:30"},
        ) as owner:
            try:
                assert _printed_line(owner) == "True"
                monkeypatch.setenv("TZ", "PST8")
                assert GitWorktreeOps.reclaim_orphaned_worktrees(self.repo) == 0
                assert wt_dir.is_dir()
            finally:
                owner.kill()
        assert GitWorktreeOps.reclaim_orphaned_worktrees(self.repo) == 1

    @posix_only("the limit on one argument is the POSIX kernel's")
    def test_owner_with_a_long_command_line_is_stamped_and_recognised(self) -> None:
        """A process with a command line above 128 KB still owns the worktree it creates.

        The stamp held the whole command line as one ``git config``
        argument: past the kernel's limit for one argument git could
        not start, the owner was not recorded and ``create`` failed.
        The stamp is bounded now, and the live owner still matches it.
        """
        branch = GitWorktreeOps.new_task_branch(self.repo)
        wt_dir = self.repo / _WORKTREE_SUBDIR / branch.replace("/", "_")
        command = [sys.executable, "-c", _CREATE_AND_STAY, str(self.repo), branch, str(wt_dir)]
        command += ["x" * 1000] * 200  # 200 KB of arguments, each one small
        with subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        ) as owner:
            try:
                assert _printed_line(owner) == "True"
                stamp = subprocess.run(
                    ["git", "-C", str(self.repo), "config",
                     f"branch.{branch}.kiss-owner-process"],
                    capture_output=True, text=True, check=True,
                ).stdout
                assert stamp.startswith(f"{owner.pid}:") and len(stamp) < 8192
                assert GitWorktreeOps.reclaim_orphaned_worktrees(self.repo) == 0
                assert wt_dir.is_dir()
            finally:
                owner.kill()
        assert GitWorktreeOps.reclaim_orphaned_worktrees(self.repo) == 1

    @posix_only("the identity probe is `ps`, which the test shims; Windows reads kernel32")
    def test_unavailable_identity_probe_keeps_the_live_owner(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A stamped owner whose pid is alive but whose identity cannot be
        read right now (``ps`` failing) is still the owner: a missing
        fingerprint is not evidence of a recycled pid (audit A09)."""
        branch, wt_dir = self._create_worktree()
        owner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            identity = process_identity(owner.pid, utc=True)
            assert identity is not None
            for key, value in (
                ("kiss-owner-pid", str(owner.pid)),
                ("kiss-owner-process", f"{owner.pid}:{identity}"),
            ):
                subprocess.run(
                    ["git", "-C", str(self.repo), "config",
                     f"branch.{branch}.{key}", value],
                    capture_output=True, check=True,
                )
            shim = Path(self.tmp) / "bin"
            shim.mkdir()
            (shim / "ps").write_text("#!/bin/sh\nexit 1\n")
            (shim / "ps").chmod(0o755)
            monkeypatch.setenv("PATH", f"{shim}{os.pathsep}{os.environ['PATH']}")
            assert process_identity(owner.pid, utc=True) is None
            assert GitWorktreeOps.reclaim_orphaned_worktrees(self.repo) == 0
            assert wt_dir.is_dir()
            assert GitWorktreeOps.branch_exists(self.repo, branch)
        finally:
            owner.kill()
            owner.wait(timeout=30)

    def test_own_worktree_without_exclusion_is_still_reclaimed(self) -> None:
        """Within one process the exclusion set is authoritative: a
        worktree this process created but no longer tracks (agent state
        dropped) is reclaimed by its own reclaim pass."""
        branch, wt_dir = self._create_worktree()
        assert GitWorktreeOps.reclaim_orphaned_worktrees(self.repo) == 1
        assert not wt_dir.exists()
        assert not GitWorktreeOps.branch_exists(self.repo, branch)
