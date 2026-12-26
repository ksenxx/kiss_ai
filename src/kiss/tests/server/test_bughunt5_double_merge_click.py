# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt 5: double Merge click runs the worktree merge twice (BUG-5E-1).

``_handle_worktree_action`` guards a worktree merge/discard with
``_check_worktree_busy`` and then sets ``tab.is_merging = True`` under
``_state_lock``.  But the busy check inspects only
``tab.is_task_active`` — it never checks
``tab.is_merging`` itself.  So a second ``worktreeAction`` command that
arrives while the first merge is still in flight (a double click on the
Merge button, or one click from each of two connected clients) passes
the guard, queues behind ``repo_lock``, and re-runs ``wt.merge()`` /
``wt.discard()`` on the already-merged worktree.  Additionally,
whichever thread finishes first clears ``is_merging`` in its ``finally``
while the other thread is still merging.

The test makes the race deterministic by blocking the agent's
``merge()`` until the second command has been issued.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktree
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.conftest import seed_worktree
from kiss.tests.server.conftest import clear_agent_states


class _BlockingMergeAgent(ChatSorcarAgent):
    """Real agent whose merge() blocks until released and counts calls."""

    def __init__(self, repo_root: Path) -> None:
        super().__init__("Bughunt5 blocking-merge agent")
        seed_worktree(self, GitWorktree(
            repo_root=repo_root,
            branch="kiss/wt-bughunt5",
            original_branch="main",
            wt_dir=repo_root / "wt",
            baseline_commit=None,
        ))
        self.merge_entered = threading.Event()
        self.merge_release = threading.Event()
        self.merge_calls = 0
        self._calls_lock = threading.Lock()

    def merge(self, conflict_resolver: Any = None) -> str:
        """Simulate a slow merge (LLM commit-message + git squash-merge)."""
        with self._calls_lock:
            self.merge_calls += 1
        self.merge_entered.set()
        # A failsafe beyond the caller's whole wait budget (60 s): the
        # held merge never ends on its own before the second click.
        if not self.merge_release.wait(timeout=120):
            return "merge gate expired before its release"
        self._wts = {}
        return "Successfully merged worktree branch."


class TestDoubleMergeClick(unittest.TestCase):
    """A second merge click during an in-flight merge must be refused."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-bughunt5-dblmerge-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(clear_agent_states)
        self.server = AgentServer()

    def _click(self, name: str, tab_id: str, results: dict[str, dict[str, Any]]) -> None:
        """Press Merge on *tab_id*; the result is kept under *name*."""
        results[name] = self.server._handle_worktree_action("merge", tab_id)

    def _register_tab_state(
        self, tab_id: str, agent: ChatSorcarAgent,
    ) -> agent_state.AgentState:
        """Register a server-owned worktree state for *tab_id*."""
        with self.server._state_lock:
            state = agent_state.AgentState(
                f"task-for-{tab_id}",
                tab_id=tab_id,
                server_owned=True,
                agent=agent,
            )
            agent_state.register(state)
        return state

    def test_second_concurrent_merge_click_is_refused(self) -> None:
        tab_id = "wt-tab"
        agent = _BlockingMergeAgent(Path(self.tmpdir))
        self._register_tab_state(tab_id, agent)

        results: dict[str, dict[str, Any]] = {}
        t1 = threading.Thread(target=self._click, args=("first", tab_id, results), daemon=True)
        t2 = threading.Thread(target=self._click, args=("second", tab_id, results), daemon=True)
        t1.start()
        try:
            assert agent.merge_entered.wait(timeout=30), "first merge never started"
            # A refusal returns at once; a click that queues behind the
            # held merge is still waiting when this generous join ends.
            t2.start()
            t2.join(timeout=30)
            was_queued = t2.is_alive()
        finally:
            agent.merge_release.set()
            for click in (t1, t2):
                if click.ident is not None:
                    click.join(timeout=30)
        assert not t1.is_alive() and not t2.is_alive(), "a merge click never returned"
        assert results["first"]["success"] is True, results["first"]

        assert not was_queued, (
            "BUG: the second merge click passed _check_worktree_busy "
            "(is_merging is never checked) and queued behind the "
            "in-flight merge instead of being refused"
        )
        assert agent.merge_calls == 1, (
            f"BUG: wt.merge() ran {agent.merge_calls} times — the second "
            "click re-merged the already-merged worktree"
        )
        assert results["second"]["success"] is False, (
            f"second click reported {results['second']!r} instead of a "
            "busy refusal"
        )
        # The refusal is broadcast to every page, and a page drops its
        # Merge / Discard bar on a result that is not ``retryable``: the
        # in-flight merge may still end with the worktree pending, and
        # the bar is then the only way to retry or discard.
        assert results["second"].get("retryable") is True, (
            f"busy refusal {results['second']!r} would strip the bar"
        )

    def test_merge_click_during_hunk_review_is_refused(self) -> None:
        """While ``is_merging`` is held by a merge review session, a
        ``worktreeAction`` must be refused instead of mutating git
        state under the open review."""
        tab_id = "wt-tab-2"
        agent = _BlockingMergeAgent(Path(self.tmpdir))
        state = self._register_tab_state(tab_id, agent)
        with self.server._state_lock:
            state.is_merging = True

        result = self.server._handle_worktree_action("merge", tab_id)

        assert result["success"] is False, (
            "BUG: worktreeAction ran during an open merge review "
            f"(result={result!r})"
        )
        assert agent.merge_calls == 0, (
            "BUG: wt.merge() mutated git state while the merge review "
            "was still open"
        )


if __name__ == "__main__":
    unittest.main()
