# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 18: Race-condition integration tests for worktree mode.

The daemon coordinates three concurrent actors:

1. A worktree task running on tab A.
2. Another tab's task operating on the same repository.
3. User-triggered UI actions (merge / discard / newChat).

Before the fixes documented in this file, the server's
``is_merging`` / ``is_task_active`` flags were inspected under
``_state_lock`` but the slow bodies that follow (``wt.merge()``,
``tab.agent.run()``, ``_do_merge``) ran without re-checking the flags
or holding any serializing lock against the other actor's mutations.
This created three races; each is now plugged.

RACE-1 (merge guard TOCTOU)
    ``_handle_worktree_action("merge")`` returned success even when
    another tab's repository operation started *after* the guard
    check and *before* ``wt.merge()`` ran ``stash_if_dirty``.

    **Fix**: ``_handle_worktree_action`` now (a) holds the per-repo
    re-entrant ``repo_lock`` for the entire body, and (b) sets
    ``tab.is_merging = True`` under ``_state_lock`` atomically with
    the guard check.

RACE-2 (setup release TOCTOU)
    ``_try_setup_worktree`` released ``repo_lock`` after the
    ``current_branch`` read and ran the slow setup
    (``GitWorktreeOps.create``, ``copy_dirty_state``, baseline commit)
    unlocked.  A concurrent ``_do_merge`` on another tab could
    interleave with ``copy_dirty_state``.

    **Fix**: ``_try_setup_worktree`` now wraps the entire release +
    create + copy-dirty-state + baseline-commit sequence in
    ``repo_lock(repo)``.  The lock is an :class:`threading.RLock` so
    an inner ``_do_merge`` re-acquires it on the same thread without
    deadlock.

RACE-3 (post-task vs user-action on ``_wt``)
    In ``_run_task_inner`` 's finally block, ``tab.is_task_active``
    was cleared BEFORE ``_present_pending_worktree`` ran.  Once the
    flag was False, a concurrent user click on the discard / merge
    button passed the ``_handle_worktree_action`` guards and mutated
    ``tab.agent._wt`` while the task thread was still reading it.

    **Fix**: ``tab.is_task_active = False`` is now assigned AFTER the
    worktree-presentation block completes.  The flag remains True for
    the entire post-task cleanup, so ``_check_worktree_busy`` refuses
    concurrent merge / discard clicks until the task thread is done
    reading ``tab.agent._wt``.  The refusal is tested in
    ``test_worktree_audit17.py``.

Each race test holds ``repo_lock(repo)`` in the test thread as the
interleaving point: the server code runs in a worker thread, the test
waits until that thread's innermost frame is the real lock acquisition
(:func:`wait_for_frame`), checks what must already or must not yet
have happened, and leaves the ``with`` block to let the worker go.
No mocks, no monkey-patches.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any, cast

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import repo_lock
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.tests.agents.sorcar.conftest import git, make_repo, wait_for_frame
from kiss.tests.server.conftest import make_capturing_server
from kiss.tests.server.worktree_helpers import seed_pending_worktree

pytestmark = pytest.mark.usefixtures("clean_registry")


def _append_result(results: list[Any], fn: Callable[..., Any], *args: Any) -> None:
    """Thread target: append ``fn(*args)`` to *results*."""
    results.append(fn(*args))


def _merge_waits_on_repo_lock(frame: FrameType) -> bool:
    """The merge handler is entering a repository lock (``locks.enter_context(lock)``)."""
    caller = frame.f_back
    return (
        frame.f_code.co_name == "enter_context"
        and caller is not None
        and caller.f_code.co_name == "_handle_worktree_action"
    )


def _setup_waits_on_repo_lock(frame: FrameType) -> bool:
    """The worktree setup is in ``locked_call``'s sliced acquire of ``repo_lock``."""
    caller = frame.f_back
    return (
        frame.f_code.co_name == "locked_call"
        and caller is not None
        and caller.f_code.co_name == "_try_setup_worktree"
    )


def test_merge_claims_the_tab_then_waits_for_repo_lock(tmp_path: Path) -> None:
    """RACE-1: the merge claims ``is_merging`` first, and its body waits for ``repo_lock``.

    While another owner holds the repository's lock the merge handler
    must already have set ``is_merging`` (so a task admission on the
    tab refuses) and must not have touched the worktree; once the lock
    is released it merges.
    """
    repo = make_repo(tmp_path / "repo", {"init.txt": "init\n"})
    server, _events = make_capturing_server()
    server.work_dir = str(repo)
    state = AgentState(
        "task-a", agent=ChatSorcarAgent("Sorcar"), tab_id="a", server_owned=True,
    )
    agent_state.register(state)
    wt = seed_pending_worktree(
        repo, "kiss/wt-race1-1", cast(ChatSorcarAgent, state.agent), commit=True,
    )
    results: list[dict[str, Any]] = []
    merger = threading.Thread(
        target=_append_result,
        args=(results, server._handle_worktree_action, "merge", "a"),
        daemon=True,
    )
    try:
        with repo_lock(repo):
            merger.start()
            assert wait_for_frame(merger, _merge_waits_on_repo_lock), "the merge ended early"
            with server._state_lock:
                assert state.is_merging, (
                    "RACE-1: the merge handler did not claim is_merging before "
                    "waiting for repo_lock"
                )
            assert wt.wt_dir.is_dir(), "RACE-1: the merge body ran while repo_lock was held"
            assert not results, "the merge returned while repo_lock was held"
    finally:
        merger.join(timeout=30)
    assert not merger.is_alive(), "the merge hung after repo_lock was released"
    assert results and results[0].get("success") is True, results
    with server._state_lock:
        assert not state.is_merging, "is_merging must be cleared post-merge"
    assert git(repo, "show", "main:agent.txt") == "agent work\n", "main missing the squash commit"


def test_setup_waits_for_repo_lock(tmp_path: Path) -> None:
    """RACE-2: ``_try_setup_worktree`` cannot start while another thread holds ``repo_lock``.

    Once the lock is released the setup completes and registers the
    worktree.
    """
    repo = make_repo(tmp_path / "repo", {"init.txt": "init\n"})
    agent = ChatSorcarAgent("Sorcar")
    agent.work_dir = str(repo)
    results: list[Path | None] = []
    setup = threading.Thread(
        target=_append_result,
        args=(results, agent._try_setup_worktree, repo, str(repo)),
        daemon=True,
    )
    try:
        with repo_lock(repo):
            setup.start()
            assert wait_for_frame(setup, _setup_waits_on_repo_lock), "the setup ended early"
            assert not results and not agent._wts, "setup ran while another thread held repo_lock"
    finally:
        setup.join(timeout=30)
    assert not setup.is_alive(), "the setup hung after repo_lock was released"
    assert results and results[0] is not None and agent._wts


def test_repo_lock_is_reentrant(tmp_path: Path) -> None:
    """``repo_lock`` returns an RLock so a nested ``_do_merge``
    re-acquisition does not deadlock on the same thread.
    """
    lock = repo_lock(tmp_path)
    with lock:
        assert lock.acquire(blocking=False), (
            "RACE-2 regression: repo_lock must be re-entrant "
            "(threading.RLock) — got a non-re-entrant Lock."
        )
        lock.release()
