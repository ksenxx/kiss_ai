# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""FINDINGS-4 regression tests for merge_flow.py.

Covers (real :class:`AgentServer`, real :class:`ChatSorcarAgent`,
real on-disk git repos and worktrees — no mocks):

- F4-20: a session replay (``_emit_pending_worktree``) while a merge
  or discard owns the tab must not re-present the worktree.
- F4-21: when the recorded original branch no longer resolves, a
  worktree holding COMMITTED work must not be reported as "no
  changes" (which callers auto-discard).
- F4-22: committed agent changes in a clean worktree must reach the
  ``worktree_done`` prompt (fork-point base, not ``HEAD``).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.server.conftest import init_repo, run_git_checked
from kiss.tests.server.worktree_helpers import worktree_changed_files

from ._memory_printer import MemoryPrinter


def _make_repo(path: Path) -> Path:
    """Return *path*, made a repository on ``main`` with one commit."""
    init_repo(path)
    return path


@contextmanager
def _wt_tab(
    repo: Path, tab_id: str,
) -> Iterator[tuple[agent_state.AgentState, ChatSorcarAgent, Path]]:
    """Yield a worktree agent of *repo* whose tab's agent state is registered.

    On exit the worktree is discarded and that state unregistered, the
    latter even when the discard raises.
    """
    wt_agent = ChatSorcarAgent("wt")
    wt_agent._chat_id = tab_id
    wt_work = wt_agent._try_setup_worktree(repo, str(repo))
    assert wt_work is not None
    state = agent_state.AgentState(
        f"{tab_id}-key",
        agent=wt_agent,
        tab_id=tab_id,
        server_owned=True,
    )
    agent_state.register(state)
    try:
        yield state, wt_agent, Path(wt_work)
    finally:
        try:
            wt_agent.discard()
        finally:
            agent_state.unregister(state.task_id, state)


def _commit_in_worktree(wt_dir: Path, fname: str, content: str) -> None:
    (wt_dir / fname).write_text(content)
    run_git_checked(wt_dir, "add", ".")
    run_git_checked(wt_dir, "commit", "-m", f"agent: add {fname}")
    status = run_git_checked(wt_dir, "status", "--porcelain")
    assert status.strip() == "", f"worktree not clean after commit: {status!r}"


class TestF420ReplayDoesNotResetActiveReview:
    """Session replay must no-op while a merge/discard owns the tab."""

    def test_emit_pending_worktree_noops_while_merging(
        self, tmp_path: Path,
    ) -> None:
        repo = _make_repo(tmp_path / "repo")
        printer = MemoryPrinter()
        server = AgentServer(printer=printer)
        server.work_dir = str(repo)

        with _wt_tab(repo, "wt-420") as (tab, _wt_agent, wt_dir):
            _commit_in_worktree(wt_dir, "work.txt", "agent work\n")
            tab.is_merging = True
            printer.emitted.clear()

            server._emit_pending_worktree("wt-420")

            replayed_types = [e.get("type") for e in printer.emitted]
            assert "merge_data" not in replayed_types, (
                "replay during an active merge review regenerated the "
                "review, erasing accepted/rejected hunk resolutions"
            )
            assert "worktree_done" not in replayed_types
            tab.is_merging = False


class TestF421GitFailureNotMistakenForClean:
    """A failed diff query must not report committed work as clean."""

    def test_committed_work_listed_when_original_branch_gone(
        self, tmp_path: Path,
    ) -> None:
        repo = _make_repo(tmp_path / "repo")
        server = AgentServer(printer=MemoryPrinter())
        server.work_dir = str(repo)

        with _wt_tab(repo, "wt-421") as (_tab, _wt_agent, wt_dir):
            _commit_in_worktree(wt_dir, "committed.txt", "agent work\n")

            # The user renames the original branch while the task runs;
            # the recorded original branch name no longer resolves.
            run_git_checked(repo, "branch", "-m", "main", "renamed")
            try:
                changed = worktree_changed_files(server, "wt-421")
                assert "committed.txt" in changed, (
                    "a worktree with COMMITTED task work was reported as "
                    f"clean ({changed!r}); automatic finalization would "
                    "discard the branch and delete the work"
                )
            finally:
                run_git_checked(repo, "branch", "-m", "renamed", "main")


class TestF422CommittedChangesReachWorktreePrompt:
    """The changed-files base must be the fork point, not worktree HEAD."""

    def test_present_pending_worktree_lists_committed_changes(
        self, tmp_path: Path,
    ) -> None:
        repo = _make_repo(tmp_path / "repo")
        printer = MemoryPrinter()
        server = AgentServer(printer=printer)
        server.work_dir = str(repo)

        with _wt_tab(repo, "wt-422") as (tab, wt_agent, wt_dir):
            # The agent COMMITS its work: the worktree status is clean,
            # so a "HEAD" diff base sees nothing.
            _commit_in_worktree(wt_dir, "committed.txt", "agent work\n")
            printer.emitted.clear()
            server._present_pending_worktree("wt-422")

            done_events = [
                e for e in printer.emitted
                if e.get("type") == "worktree_done"
            ]
            assert done_events, (
                "no worktree_done prompt was broadcast for committed "
                "worktree changes; an empty changed-files answer would "
                "let callers auto-discard the branch (events: "
                f"{[e.get('type') for e in printer.emitted]})"
            )
            assert "committed.txt" in worktree_changed_files(server, "wt-422")
            assert wt_agent._wt_pending, (
                "presenting must not finalize or discard the branch"
            )
            with server._state_lock:
                tab.is_merging = False
