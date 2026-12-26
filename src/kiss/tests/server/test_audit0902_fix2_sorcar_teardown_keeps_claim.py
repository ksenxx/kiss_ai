# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Review-2 #1: a tab close whose preserve marker cannot be written must
keep the worktree protected from a same-daemon reclaim.

``ChatSorcarAgent._keep_for_review`` fails closed — when the
preserve marker cannot be written (a file sits where its directory goes)
the agent keeps ``self._wt`` — but the tab-teardown paths in
:class:`AgentServer` (``_drop_tab_state`` / ``_dispose_if_closed``)
used to unregister the :class:`AgentState` BEFORE running that
preserve step.  ``JsonPrinter.live_worktree_branches`` derives the
reclaim exclusion set from registered states only, and
``reclaim_orphaned_worktrees`` exempts its own pid from the owner
protection, so the retained claim was invisible: the next task in the
same daemon squash-merged the unaccepted work into the user's branch
and deleted the worktree.

Everything here is real: a real git repository whose ``pre-commit``
hook refuses every commit (so the parked work is genuinely
uncommittable and the preserve step keeps the worktree directory), a
real unwritable marker directory during the close, the real server teardown,
the real reclaim pass with the exclusion set a second agent in the same
process would build, and a real retry once the lock is gone.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktreeOps
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.server.conftest import kiss_wt_branches
from kiss.tests.server.parallel_agent_harness import IsolatedKissHome, OfflineFastModel


class _Env:
    """Isolated KISS_HOME + repo + a real server with captured broadcasts."""

    def __init__(self) -> None:
        self.isolated = IsolatedKissHome("kiss-audit0902-fix2-teardown-")
        self.repo: Path = self.isolated.repo
        # The preserve step commits the pending work to its branch; a
        # refusing pre-commit hook makes that commit fail so the work
        # stays uncommitted and the worktree directory is kept.
        hook = self.repo / ".git" / "hooks" / "pre-commit"
        hook.parent.mkdir(parents=True, exist_ok=True)
        hook.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        hook.chmod(0o755)
        # The commit-message generator must not leave the machine.
        self.offline = OfflineFastModel()
        self.offline.__enter__()
        self.server = AgentServer()
        self.events: list[dict[str, Any]] = []
        self._events_lock = threading.Lock()
        self.server.printer.broadcast = self._capture  # type: ignore[assignment]

    def _capture(self, event: dict[str, Any]) -> None:
        with self._events_lock:
            self.events.append(event)

    def cleanup(self) -> None:
        with agent_state.STATE_LOCK:
            agent_state.agent_states.clear()
        self.offline.__exit__(None, None, None)
        self.isolated.cleanup()

    def park_unaccepted_work(self, tab_id: str, *, active: bool = False) -> ChatSorcarAgent:
        """Register a tab whose agent holds a stopped task's uncommittable work."""
        agent = ChatSorcarAgent(f"audit0902-fix2-{tab_id}")
        # An uncommitted file the pre-commit hook refuses: the preserve
        # step must keep the worktree directory instead of removing it.
        assert agent._try_setup_worktree(self.repo, str(self.repo)) is not None
        wt = agent._wt
        assert wt is not None
        (wt.wt_dir / "agent.txt").write_text("unaccepted work\n", encoding="utf-8")
        agent.printer = self.server.printer  # type: ignore[attr-defined]
        with self.server._state_lock:
            state = agent_state.AgentState(
                f"task-for-{tab_id}", tab_id=tab_id, server_owned=True, agent=agent,
                is_task_active=active,
            )
            agent_state.register(state)
        self.server.tab_registry.open_tab(tab_id, "audit")
        return agent

    def warnings(self) -> list[str]:
        with self._events_lock:
            return [
                str(e.get("message", "")) for e in self.events if e.get("type") == "warning"
            ]


@pytest.fixture
def env() -> Iterator[_Env]:
    e = _Env()
    try:
        yield e
    finally:
        e.cleanup()


def _same_daemon_reclaim(env: _Env) -> int:
    """Run the reclaim exactly as another task in this daemon would.

    ``_try_setup_worktree`` of a second agent builds its exclusion set
    through the printer's ``live_worktree_branches`` bridge (registered
    states only); this reproduces that wiring without a second LLM run.
    """
    other = ChatSorcarAgent("audit0902-fix2-other-tab")
    other.printer = env.server.printer  # type: ignore[attr-defined]
    return GitWorktreeOps.reclaim_orphaned_worktrees(
        env.repo, exclude_branches=other._live_worktree_branches(),
    )


def _close_recording(server: AgentServer, tab_id: str, errors: list[BaseException]) -> None:
    """Close *tab_id* on a worker thread, recording what it raises for the test."""
    try:
        server._close_tab(tab_id)
    except BaseException as exc:
        errors.append(exc)


def _assert_untouched(env: _Env, wt_dir: Path, branch: str) -> None:
    assert wt_dir.is_dir(), "the kept worktree directory was deleted"
    assert branch in kiss_wt_branches(env.repo), "the kept branch was deleted"
    assert not (env.repo / "agent.txt").exists(), "unaccepted work was published to main"
    assert (wt_dir / "agent.txt").is_file()


def test_close_tab_with_marker_failure_survives_same_daemon_reclaim(env: _Env) -> None:
    """closeTab while the marker cannot be written: the state stays registered,
    the live exclusion still names the branch, a same-process reclaim leaves
    the worktree alone, and the retry after the lock is gone writes the marker."""
    tab_id = "audit0902-fix2-close"
    agent = env.park_unaccepted_work(tab_id)
    wt = agent._wt
    assert wt is not None
    wt_dir, branch = wt.wt_dir, wt.branch

    lock = env.repo / ".git" / "kiss-preserve"
    lock.rmdir()  # empty: the worktree setup removed its own marker
    lock.write_text("")
    try:
        env.server._close_tab(tab_id)

        # (a) the agent kept its claim and the decision is not durable yet.
        assert agent._wt is wt, "the in-memory claim was dropped"
        assert agent._wt_pending
        assert not GitWorktreeOps._preserve_marker_on_disk(env.repo, branch)
        # (b) the state is still registered, so the live exclusion sees it.
        state = agent_state.find_by_tab(tab_id)
        assert state is not None and state.agent is agent, (
            "teardown unregistered the state although the keep decision is not durable"
        )
        assert state.busy() is False
        assert branch in env.server.printer.live_worktree_branches()
        # The user was told why the worktree is still pending.
        assert any("still pending" in w for w in env.warnings()), env.warnings()

        # A second task in the same daemon runs its reclaim pass now.
        assert _same_daemon_reclaim(env) == 0
        _assert_untouched(env, wt_dir, branch)
        # (c) even a reclaim that sees NO live exclusion (the own-pid
        # exemption is what made this destructive) respects the claim.
        assert GitWorktreeOps.reclaim_orphaned_worktrees(env.repo, exclude_branches=set()) == 0
        _assert_untouched(env, wt_dir, branch)
        # Still not on disk: only the process-local claim protected it.
        assert not GitWorktreeOps._preserve_marker_on_disk(env.repo, branch)
    finally:
        if lock.exists():
            lock.unlink()

    # git config is writable again: the next disposal attempt for this
    # tab (the user closes it again / its chat is rebound to another
    # tab) makes the decision durable and only then drops the state.
    env.server._close_tab(tab_id)
    assert GitWorktreeOps.load_preserve_marker(env.repo, branch)
    assert agent._wt is None
    assert not agent._wt_pending
    assert agent_state.find_by_tab(tab_id) is None
    _assert_untouched(env, wt_dir, branch)
    # With the marker durable the process-local claim is gone: a reclaim
    # in a fresh process would now rely on the marker alone.
    marker = GitWorktreeOps._preserve_marker_path(env.repo, branch)
    assert marker is not None
    marker.unlink()
    assert not GitWorktreeOps.load_preserve_marker(env.repo, branch)
    GitWorktreeOps.save_preserve_marker(env.repo, branch)
    assert GitWorktreeOps.reclaim_orphaned_worktrees(env.repo, exclude_branches=set()) == 0
    _assert_untouched(env, wt_dir, branch)


def test_deferred_disposal_with_marker_failure_keeps_state(env: _Env) -> None:
    """The deferred path (tab closed while its task ran; disposal at task
    end) must obey the same rule as the immediate path."""
    tab_id = "audit0902-fix2-deferred"
    agent = env.park_unaccepted_work(tab_id, active=True)
    wt = agent._wt
    assert wt is not None
    wt_dir, branch = wt.wt_dir, wt.branch

    # Closing a busy tab only marks it; the state stays.
    env.server._close_tab(tab_id)
    state = agent_state.find_by_tab(tab_id)
    assert state is not None and state.frontend_closed is True
    assert agent._wt is wt

    lock = env.repo / ".git" / "kiss-preserve"
    lock.rmdir()  # empty: the worktree setup removed its own marker
    lock.write_text("")
    try:
        # The task ends: the runner drops the lifecycle flag and disposes.
        with env.server._state_lock:
            state.is_task_active = False
        env.server._dispose_if_closed(tab_id)

        assert agent._wt is wt
        assert agent_state.find_by_tab(tab_id) is state
        assert state.busy() is False
        assert branch in env.server.printer.live_worktree_branches()
        assert _same_daemon_reclaim(env) == 0
        assert GitWorktreeOps.reclaim_orphaned_worktrees(env.repo, exclude_branches=set()) == 0
        _assert_untouched(env, wt_dir, branch)
    finally:
        if lock.exists():
            lock.unlink()

    # A later lifecycle transition retries the deferred disposal.
    env.server._dispose_if_closed(tab_id)
    assert GitWorktreeOps.load_preserve_marker(env.repo, branch)
    assert agent._wt is None
    assert agent_state.find_by_tab(tab_id) is None
    _assert_untouched(env, wt_dir, branch)


def test_concurrent_close_during_teardown_is_deferred_not_duplicated(env: _Env) -> None:
    """Two closes racing: the second must neither retire the worktree a
    second time nor drop the state the first one decided to keep."""
    tab_id = "audit0902-fix2-double"
    agent = env.park_unaccepted_work(tab_id)
    wt = agent._wt
    assert wt is not None
    wt_dir, branch = wt.wt_dir, wt.branch

    entered = threading.Event()
    release = threading.Event()
    calls = {"n": 0}
    calls_lock = threading.Lock()
    original = agent._retire_previous_worktree

    def blocking_preserve() -> bool:
        with calls_lock:
            calls["n"] += 1
        entered.set()
        # Longer than every wait the test spends before it releases the gate.
        if not release.wait(timeout=120):
            raise AssertionError("the parked close was never released")
        return original()

    # Real agent, real preserve — only its entry is gated so the second
    # close provably arrives while the first teardown is in flight.
    agent._retire_previous_worktree = blocking_preserve  # type: ignore[method-assign]

    lock = env.repo / ".git" / "kiss-preserve"
    lock.rmdir()  # empty: the worktree setup removed its own marker
    lock.write_text("")
    errors: list[BaseException] = []
    first, second = (
        threading.Thread(target=_close_recording, args=(env.server, tab_id, errors), daemon=True)
        for _ in range(2)
    )
    try:
        first.start()
        assert entered.wait(timeout=30)
        second.start()
        second.join(timeout=30)
        assert not second.is_alive(), "the second close blocked behind the first teardown"
        state = agent_state.find_by_tab(tab_id)
        assert state is not None and state.frontend_closed is True
    finally:
        # Release and join before the blocker goes: the parked close must
        # finish while the marker still cannot be written.
        release.set()
        for worker in (first, second):
            if worker.ident is not None:
                worker.join(timeout=60)
        if lock.exists() and not (first.is_alive() or second.is_alive()):
            lock.unlink()
    assert not first.is_alive() and not second.is_alive(), "a close never finished"
    assert errors == []

    assert calls["n"] == 1, "the worktree was retired more than once"
    assert agent._wt is wt
    assert agent_state.find_by_tab(tab_id) is not None
    _assert_untouched(env, wt_dir, branch)

    env.server._close_tab(tab_id)
    assert calls["n"] == 2
    assert agent._wt is None
    assert agent_state.find_by_tab(tab_id) is None
    assert GitWorktreeOps.load_preserve_marker(env.repo, branch)


def test_close_tab_without_pending_worktree_unregisters(env: _Env) -> None:
    """Regression guard: a tab whose agent holds no worktree is still
    unregistered by the close, and a durable preserve still unregisters."""
    tab_id = "audit0902-fix2-plain"
    with env.server._state_lock:
        agent_state.register(
            agent_state.AgentState(f"task-for-{tab_id}", tab_id=tab_id, server_owned=True),
        )
    env.server.tab_registry.open_tab(tab_id, "audit")
    env.server._close_tab(tab_id)
    assert agent_state.find_by_tab(tab_id) is None

    tab_id = "audit0902-fix2-durable"
    agent = env.park_unaccepted_work(tab_id)
    wt = agent._wt
    assert wt is not None
    state = agent_state.find_by_tab(tab_id)
    assert state is not None
    # Deferred-disposal no-ops: nothing to dispose, tab still shown, tab busy.
    env.server._dispose_if_closed("")
    env.server._dispose_if_closed(tab_id)
    assert agent_state.find_by_tab(tab_id) is state and agent._wt is wt
    with env.server._state_lock:
        state.frontend_closed = True
        state.is_task_active = True
    env.server._dispose_if_closed(tab_id)
    assert agent_state.find_by_tab(tab_id) is state and agent._wt is wt
    with env.server._state_lock:
        state.frontend_closed = False
        state.is_task_active = False

    env.server._close_tab(tab_id)
    assert agent._wt is None
    assert agent_state.find_by_tab(tab_id) is None
    assert GitWorktreeOps.load_preserve_marker(env.repo, wt.branch)
    assert wt.wt_dir.is_dir()
    # Closing a tab that never had a state is still harmless.
    env.server._close_tab("audit0902-fix2-unknown")
    assert agent_state.find_by_tab("audit0902-fix2-unknown") is None
