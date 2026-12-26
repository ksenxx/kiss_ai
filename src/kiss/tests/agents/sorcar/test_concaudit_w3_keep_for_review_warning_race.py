# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``_keep_for_review`` must append to the pending merge warning atomically.

``ChatSorcarAgent._keep_for_review`` (sorcar_agent.py)
used to read ``_merge_conflict_warning`` under ``_warning_lock``,
RELEASE the lock, and then write the concatenation back through
a locked setter — two separate lock holds around one
read-modify-write.  A ``_flush_warnings`` landing in between (a server
teardown flushing while the agent thread parks a worktree) took and
broadcast the old warning, after which the write put it back, so the
same warning reached the user twice.

``_keep_for_review`` now appends through ``add_warning``, whose single
lock hold is raced against concurrent flushes in
``test_concaudit_f2_warning_races.py``.  This test drives the real
failure path with a real git repository — a file where the marker
directory goes makes ``save_preserve_marker`` fail — and holds the
keep inside its append, the lock taken, until a concurrent flush has
asked ``locked_call`` for that same lock: the flush delivers nothing
while the keep is held, and afterwards delivers the pending warning
and the keep's as one message, once.
"""

from __future__ import annotations

import functools
import threading
from pathlib import Path

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktree
from kiss.core.locked import locked_call
from kiss.tests.agents.sorcar.conftest import git
from kiss.tests.agents.sorcar.test_concaudit_f2_warning_races import _RecordingPrinter
from kiss.tests.server.conftest import run_recording
from kiss.tests.server.pause import Pause, Pauses, noted_taking, on_thread


def _keep_into(agent: ChatSorcarAgent, wt: GitWorktree, kept: list[bool]) -> None:
    """Run ``_keep_for_review`` on *wt* and record what it returned."""
    kept.append(agent._keep_for_review(wt))


def _init_repo(path: Path) -> None:
    """Create a repository at *path* with one empty commit on ``main``."""
    git(path, "init", "-q", "--template=", "-b", "main")
    git(path, "config", "commit.gpgsign", "false")
    git(path, "config", "core.hooksPath", str(path / ".git" / "hooks"))
    git(
        path, "-c", "user.name=t", "-c", "user.email=t@t",
        "commit", "-q", "--allow-empty", "-m", "init",
    )


def test_failed_keep_appends_its_warning_after_the_pending_one(tmp_path: Path) -> None:
    """A marker write failure keeps the claim and appends to the pending warning.

    The keep is held inside ``_add_warning_locked``, so with the warning
    lock taken, until a flush on another thread has asked for that lock.
    The flush must still be waiting half a second later with nothing
    delivered; once the keep goes on, the one message the flush delivers
    is the pending warning followed by the keep's.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    # A file where the marker directory goes: makes the marker write fail.
    (repo / ".git" / "kiss-preserve").write_text("")

    wt = GitWorktree(
        repo_root=repo,
        branch="kiss/wt-test",
        original_branch="main",
        wt_dir=repo / ".kiss-worktrees" / "kiss_wt-test",
        baseline_commit=None,
        work_dir=None,
    )
    agent = ChatSorcarAgent("keep-for-review-race")
    prior = "PRIOR-WARNING"
    agent.add_warning(prior)
    printer = _RecordingPrinter()
    kept: list[bool] = []
    errors: list[BaseException] = []
    keeper = threading.Thread(
        target=run_recording,
        args=(functools.partial(_keep_into, agent, wt, kept), errors),
        daemon=True,
    )
    flusher = threading.Thread(
        target=run_recording,
        args=(functools.partial(agent._flush_warnings, printer), errors),
        daemon=True,
    )
    flush_asked = threading.Event()
    appending = Pause(
        ChatSorcarAgent._add_warning_locked.__code__, functools.partial(on_thread, keeper),
    )
    asking = Pause(
        locked_call.__code__,
        functools.partial(noted_taking, flusher, agent._warning_lock, flush_asked),
    )
    with Pauses(appending, asking):
        try:
            keeper.start()
            assert appending.paused.wait(30), "the keep never appended through add_warning"
            flusher.start()
            assert flush_asked.wait(30), "the flush never asked for the warning lock"
            # The keep holds the lock: the flush waits and delivers nothing yet.
            flusher.join(0.5)
            assert flusher.is_alive(), "a flush ran while the keep held the warning lock"
            assert printer.messages == []
        finally:
            appending.release()
            keeper.join(30)
            if flusher.ident is not None:
                flusher.join(30)
    assert not keeper.is_alive() and not flusher.is_alive()
    assert not appending.expired
    assert kept == [False] and errors == [], (kept, errors)
    agent._flush_warnings(printer)

    (delivered,) = printer.messages
    first, rest = delivered.split("\n", 1)
    assert first == prior
    assert prior not in rest
    assert "could not be recorded in git config" in rest
    assert agent._merge_conflict_warning is None
