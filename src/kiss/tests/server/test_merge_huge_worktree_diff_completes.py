# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
""""Auto-commit and merge" of a huge worktree finishes and frees the daemon.

Field incident (``~/.kiss/kiss-web-stderr.log``, 2026-09-23 15:11 UTC):
a task had copied 38,081 benchmark result files (38.5 million lines)
into its worktree and then failed on budget.  Clicking "Auto-commit and
merge" ran the commit-message step, which read the entire
``git diff --cached`` into memory (the daemon reached 45 GB) and never
returned.  The merge thread held the tab's ``is_merging`` claim, so
the tab refused every new prompt with "A worktree merge is in
progress. Wait for it to finish before starting a task." and the claim
could not self-heal because its thread was alive.

This drives the real ``worktreeAction`` command against a real
repository whose worktree stages several megabytes of generated
content, with the commit-message model unreachable
(:class:`OfflineFastModel`), and checks that the merge lands, the claim
is released, and the merge is logged.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import (
    COMMIT_MESSAGE_DIFF_LIMIT_BYTES,
    GitWorktree,
    GitWorktreeOps,
    _git,
)
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.conftest import (
    nproc_limit_lowered_to_one,
    seed_worktree,
    thread_start_can_be_starved,
)
from kiss.tests.persistence_helpers import keep_leftover_worker, retire_when_drained
from kiss.tests.server.parallel_agent_harness import IsolatedKissHome, OfflineFastModel

_TAB = "huge-merge-tab"
_RESULTS_DIR = "results"
_FILES = 40
_LINES_PER_FILE = 5_000


class _Env:
    """A repo of an isolated KISS_HOME with a pending huge worktree, and a server."""

    def __init__(self, isolated: IsolatedKissHome) -> None:
        self.repo: Path = isolated.repo
        self.worker: threading.Thread | None = None
        self.server = AgentServer()
        self.server.work_dir = str(self.repo)
        self.events: list[dict[str, Any]] = []
        self.server.printer.broadcast = self.events.append  # type: ignore[assignment]
        self.state = agent_state.AgentState(
            "task-huge-merge", tab_id=_TAB, server_owned=True,
        )
        self.state.agent = self._pending_worktree_agent()
        agent_state.register(self.state)
        self.server.tab_registry.open_tab(_TAB, "huge")

    def _pending_worktree_agent(self) -> ChatSorcarAgent:
        branch = "kiss/wt-huge-merge"
        original = GitWorktreeOps.current_branch(self.repo)
        assert original is not None
        wt_dir = self.repo / ".kiss-worktrees" / branch.replace("/", "_")
        assert GitWorktreeOps.create(self.repo, branch, wt_dir)
        assert GitWorktreeOps.save_original_branch(self.repo, branch, original)
        out = wt_dir / _RESULTS_DIR
        out.mkdir()
        for i in range(_FILES):
            (out / f"run-{i:03d}.log").write_text(
                "".join(f"file {i} line {j} " + "x" * 40 + "\n" for j in range(_LINES_PER_FILE)),
                encoding="utf-8",
            )
        agent = ChatSorcarAgent("Sorcar")
        seed_worktree(agent, GitWorktree(
            repo_root=self.repo, branch=branch, original_branch=original, wt_dir=wt_dir,
        ))
        return agent

    def merge_in_background(self) -> threading.Thread:
        """Press "Auto-commit and merge" on a daemon thread and return it.

        A daemon thread: a merge that never returns fails the test's
        bounded join instead of keeping the test process from exiting.
        It is published only once started, so a start that fails leaves
        nothing for :meth:`join_worker` to join.
        """
        worker = threading.Thread(
            target=self.server._handle_command,
            args=({
                "type": "worktreeAction",
                "action": "merge",
                "tabId": _TAB,
                "workDir": str(self.repo),
            },),
            name="interactive-merge",
            daemon=True,
        )
        worker.start()
        self.worker = worker
        return worker

    def join_worker(self) -> None:
        """Give a merge still running (a failed test) a bounded time to end.

        One that outlives the join is kept as a leftover worker, so the
        offline model and the home it runs in are restored only once it
        (and the Git command it waits on) has ended.
        """
        if self.worker is not None:
            self.worker.join(timeout=60)
            if self.worker.is_alive():
                keep_leftover_worker(self.worker)


@pytest.fixture
def env() -> Iterator[_Env]:
    with contextlib.ExitStack() as stack:
        # Undone last to first: the merge ends, the model comes back,
        # then the home (and with it the registry) is restored; the
        # last two wait for a merge that outlived its join (the home's
        # whole cleanup: its registry is emptied only after the merge).
        isolated = IsolatedKissHome("kiss-huge-merge-")
        stack.callback(retire_when_drained, isolated.cleanup)
        offline = OfflineFastModel().__enter__()
        stack.callback(retire_when_drained, offline.__exit__)
        e = _Env(isolated)
        stack.callback(e.join_worker)
        yield e


def test_merge_of_a_huge_worktree_lands_and_releases_the_claim(
    env: _Env, caplog: pytest.LogCaptureFixture,
) -> None:
    wt_dir = env.state.agent._wt.wt_dir  # type: ignore[union-attr]
    GitWorktreeOps.stage_all(wt_dir)
    full_patch = _git("diff", "--cached", "--shortstat", cwd=wt_dir).stdout
    assert f"{_FILES} files changed, {_FILES * _LINES_PER_FILE} insertions" in full_patch
    # ~60 bytes per generated line: well past the commit-message cap.
    assert _FILES * _LINES_PER_FILE * 60 > 10 * COMMIT_MESSAGE_DIFF_LIMIT_BYTES

    with caplog.at_level(logging.INFO, logger="kiss.server.merge_flow"):
        thread = env.merge_in_background()
        thread.join(timeout=180)
        assert not thread.is_alive(), "the merge did not finish"

    result_events = [e for e in env.events if e.get("type") == "worktree_result"]
    assert result_events, [e.get("type") for e in env.events]
    result = result_events[-1]
    assert result.get("success") is True, result
    assert "Successfully merged" in str(result.get("message")), result

    with env.server._state_lock:
        assert env.state.is_merging is False
        assert env.state.merge_thread is None

    head_files = _git("ls-tree", "-r", "--name-only", "HEAD", cwd=env.repo)
    assert head_files.stdout.count(f"{_RESULTS_DIR}/run-") == _FILES
    # The commit-message step ran (and, with no model reachable, used
    # its documented fallback) rather than being skipped.
    subject = _git("log", "-1", "--format=%s", cwd=env.repo).stdout.strip()
    assert subject == "kiss: auto-commit agent work", subject

    messages = [r.getMessage() for r in caplog.records]
    assert any(
        m.startswith(f"Worktree merge started: tab={_TAB} worktree=") for m in messages
    ), messages
    assert any(
        m.startswith(f"Worktree merge finished: tab={_TAB} success=True elapsed=")
        for m in messages
    ), messages


@pytest.mark.skipif(
    not thread_start_can_be_starved(), reason="Thread.start cannot be starved on this host",
)
def test_a_merge_thread_that_cannot_start_leaves_nothing_to_join(env: _Env) -> None:
    with nproc_limit_lowered_to_one(), pytest.raises(RuntimeError, match="thread"):
        env.merge_in_background()
    assert env.worker is None
    # The fixture's cleanup must not mask the start failure with
    # "cannot join thread before it is started".
    env.join_worker()
