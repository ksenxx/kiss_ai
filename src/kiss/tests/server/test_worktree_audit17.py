# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 17: Integration tests for race conditions in worktree mode.

BUG-71: ``AgentServer._new_chat`` did not check whether a worktree
    task was running on the same tab.  When the user triggered
    "new chat" while the agent was writing files into the worktree
    directory, the server called ``tab.agent.new_chat()``, which
    invoked ``_release_worktree() -> _finalize_worktree()``.  The
    latter force-removed ``wt_dir`` mid-write, corrupting the agent's
    in-progress edits and the baseline commit, and produced a garbage
    squash-merge into the original branch.  ``_new_chat`` no longer
    touches the tab's agent: ``newChat`` always names a freshly minted
    tab id, so it only records the tab's model, forgets the tab's view
    state and broadcasts ``showWelcome``.

    The existing BUG-44 / BUG-35 checks only guarded against concurrent
    *non-worktree* tasks (via the since-removed ``_any_non_wt_running``);
    they did not protect the tab's own running worktree task.

BUG-72: ``AgentServer._handle_worktree_action("merge"/"discard")``
    only guarded against concurrent non-worktree tasks via the
    since-removed ``_any_non_wt_running``, and did NOT check whether the tab's own
    worktree task is still running.  A misbehaving client (or a race
    between ``worktree_done`` broadcast and ``task_thread`` cleanup)
    can trigger ``agent.merge()`` or ``agent.discard()`` while the
    agent thread is still writing to ``wt_dir`` — same destruction
    pattern as BUG-71.

Both bugs have a common root cause: there is no per-tab "a task is
actively executing ``agent.run()``" flag.  The fix adds
``AgentState.is_task_active`` (set True immediately before the
``agent.run()`` loop and cleared in the post-task ``finally`` block
BEFORE ``worktree_done`` is broadcast), and wires it into the
``_handle_worktree_action`` guard (``_check_worktree_busy``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.server import agent_state
from kiss.tests.agents.sorcar.conftest import make_repo
from kiss.tests.conftest import seed_worktree
from kiss.tests.server.conftest import make_capturing_server
from kiss.tests.server.worktree_helpers import seed_pending_worktree

pytestmark = pytest.mark.usefixtures("clean_registry")


def _register_state(
    task_id: str, tab_id: str, agent: ChatSorcarAgent, *, is_task_active: bool = False,
) -> None:
    """Register a server-owned AgentState for *tab_id* running *agent*."""
    agent_state.register(
        agent_state.AgentState(
            task_id,
            agent=agent,
            tab_id=tab_id,
            server_owned=True,
            is_task_active=is_task_active,
        ),
    )


def test_new_chat_broadcasts_welcome_without_touching_the_agent(tmp_path: Path) -> None:
    """``_new_chat`` on a fresh tab id broadcasts ``showWelcome`` without
    touching the tab's agent.  (Earlier "refuse while a task is running"
    guards were removed because the frontend always mints a new tab id
    per ``newChat`` command, so the backend never observes a tab whose
    previous run is still active.)
    """
    server, events = make_capturing_server()
    server.work_dir = str(make_repo(tmp_path / "repo", {"init.txt": "init\n"}))
    tab_id = "tab-bug71-ok"
    agent = ChatSorcarAgent("Sorcar")
    seed_worktree(agent, None)
    _register_state("task-bug71-ok", tab_id, agent)

    server._new_chat(tab_id)

    assert [e.get("tabId") for e in events if e.get("type") == "showWelcome"] == [tab_id], (
        f"Regression: showWelcome must be broadcast when no task is active.  Events: {events}"
    )


@pytest.mark.parametrize(
    ("action", "verb", "committed"),
    [
        ("merge", "merging", False),
        ("discard", "discarding", False),
        ("discard", "discarding", True),
    ],
    ids=["merge-uncommitted", "discard-uncommitted", "discard-committed"],
)
def test_worktree_action_refused_while_task_active(
    tmp_path: Path, action: str, verb: str, committed: bool,
) -> None:
    """BUG-72 / RACE-3: merge or discard is refused while the tab's own task still runs.

    The task thread keeps ``is_task_active`` set through its whole
    post-task cleanup, so a click arriving then must leave the
    worktree, its directory and the agent's reference to it alone.
    """
    repo = make_repo(tmp_path / "repo", {"init.txt": "init\n"})
    server, _events = make_capturing_server()
    server.work_dir = str(repo)
    tab_id = f"tab-bug72-{action}"
    agent = ChatSorcarAgent("Sorcar")
    wt = seed_pending_worktree(repo, f"kiss/wt-bug72-{action}", agent, commit=committed)
    _register_state(f"task-bug72-{action}", tab_id, agent, is_task_active=True)

    result = server._handle_worktree_action(action, tab_id)

    assert result == {
        "success": False,
        "message": (
            "A task is still running on this tab. "
            f"Wait for it to finish (or stop it) before {verb}."
        ),
    }
    assert agent._wt is wt, f"BUG-72: {action} replaced the worktree despite the refusal"
    assert wt.wt_dir.is_dir(), f"BUG-72: wt_dir was removed by {action} mid-write"
