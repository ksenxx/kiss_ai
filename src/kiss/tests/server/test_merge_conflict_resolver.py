# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the merge SEA resolving a ``commit_and_merge`` conflict.

Two layers are exercised with real git repositories and no test
doubles:

* :func:`kiss.agents.sorcar.merge_conflict_resolver.resolve_merge_conflict`
  through :meth:`ChatSorcarAgent.merge`, with the merge agent
  replaced by plain Python runners that resolve, ignore, or fail —
  the runner is an injection point of the function under test, not a
  patch — and the message / branch / stash outcomes of each.
* A whole run through the real task runner: a stand-in OpenAI endpoint
  scripts the task agent (``create_worktree``, edit a line in the
  worktree, ``commit_and_merge``), the test commits a competing edit
  on the user's branch meanwhile, and the same endpoint then scripts
  the merge SEA (resolve and ``git add``).  The task's persisted
  tokens / cost / steps must include the merge agent's, and the tab
  must receive the new totals.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import shlex
import threading
import unittest
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.seas.base.base_sea import WorkerSea
from kiss.agents.seas.merge import merge_sea
from kiss.agents.sorcar import persistence, sea_commands
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktreeOps, MergeResult, _git
from kiss.agents.sorcar.merge_conflict_resolver import resolve_merge_conflict
from kiss.agents.sorcar.persistence import _add_task
from kiss.agents.sorcar.sea_commands import base_settings
from kiss.agents.sorcar.sea_settings import resolve_settings
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.agents.sorcar.conftest import reset_sea_registry
from kiss.tests.conftest import posix_only
from kiss.tests.server.conftest import assert_repo_root, run_git, run_git_checked
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    CapturePrinter,
    IsolatedKissHome,
    OfflineFastModel,
    StandInModelServer,
    finish_response,
    request_text,
    tool_call_response,
)
from kiss.tests.server.test_merge_usage_policy_wave2 import CapturingMergeFlow

RESOLVED = "a\nB-both\nc\n"


def _usage_rows() -> list[dict[str, Any]]:
    """Return every ``task_history`` row of the isolated DB with its usage."""
    cursor = persistence._get_db().execute(
        "SELECT id, parent_task_id, task, tokens, cost, steps, is_side_channel "
        "FROM task_history"
    )
    keys = (
        "id", "parent_task_id", "task", "tokens", "cost", "steps",
        "is_side_channel",
    )
    return [dict(zip(keys, row, strict=True)) for row in cursor.fetchall()]


def _make_repo(path: Path) -> Path:
    path.mkdir(parents=True)
    run_git_checked(path, "init", "-q", "-b", "main")
    assert_repo_root(path)
    for key, value in (
        ("user.email", "t@t.com"), ("user.name", "T"), ("commit.gpgsign", "false"),
    ):
        run_git_checked(path, "config", key, value)
    (path / "f.txt").write_text("a\nb\nc\n")
    (path / "user.txt").write_text("a file no task touches\n")
    run_git_checked(path, "add", ".")
    run_git_checked(path, "commit", "-qm", "initial")
    return path


def _reflog(repo: Path) -> list[str]:
    """The subjects of *repo*'s ``HEAD`` reflog, newest first."""
    return run_git_checked(repo, "reflog", "--format=%gs", "HEAD").splitlines()


def _resolving_runner(parent_agent: Any, prompt: str, repo: Path) -> None:
    """Stand-in for the merge agent: resolve ``f.txt`` and stage it."""
    assert "Incoming task branch (theirs)" in prompt
    (repo / "f.txt").write_text(RESOLVED)
    _git("add", "f.txt", cwd=repo)


def _idle_runner(parent_agent: Any, prompt: str, repo: Path) -> None:
    """Stand-in for a merge agent that gives up without touching anything."""


def _raising_runner(parent_agent: Any, prompt: str, repo: Path) -> None:
    raise RuntimeError("model endpoint down")


def _interrupted_runner(parent_agent: Any, prompt: str, repo: Path) -> None:
    raise KeyboardInterrupt


def _idle_runner_beside_an_editor(parent_agent: Any, prompt: str, repo: Path) -> None:
    """The user's editor saves a new file and a tracked one while the merge agent gives up."""
    for name in ("new-user-notes.txt", "user.txt"):
        (repo / name).write_text("saved during the resolution\n")


def _interrupted_runner_beside_an_editor(parent_agent: Any, prompt: str, repo: Path) -> None:
    """The same files are saved, then the merge agent is stopped."""
    _idle_runner_beside_an_editor(parent_agent, prompt, repo)
    raise KeyboardInterrupt


def _rejected_runner_beside_an_editor(parent_agent: Any, prompt: str, repo: Path) -> None:
    """The same files are saved; a hook then rejects the commit of the agent's resolution."""
    _idle_runner_beside_an_editor(parent_agent, prompt, repo)
    _resolving_runner(parent_agent, prompt, repo)
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.parent.mkdir(exist_ok=True)
    marker = shlex.quote(str(repo / ".git" / _HOOK_MARKER))
    hook.write_text(f"#!/bin/sh\n: > {marker}\nexit 1\n")
    hook.chmod(0o755)


#: The file the rejecting hook leaves in ``.git`` when it runs.
_HOOK_MARKER = "pre-commit-rejected"


def _committing_runner_beside_an_editor(parent_agent: Any, prompt: str, repo: Path) -> None:
    """The same files are saved; the agent then commits all there is on its own."""
    _idle_runner_beside_an_editor(parent_agent, prompt, repo)
    _git("add", "-A", cwd=repo)
    _git("commit", "-qm", "rogue commit", cwd=repo)


def _fifo_leaving_runner(parent_agent: Any, prompt: str, repo: Path) -> None:
    """The agent leaves a FIFO where the conflicted file was: nothing git takes for a file."""
    (repo / "f.txt").unlink()
    os.mkfifo(repo / "f.txt")


def _stash_dropping_interrupted_runner(parent_agent: Any, prompt: str, repo: Path) -> None:
    """A runner that destroys the user's stash entry, then is stopped."""
    assert _git("stash", "drop", cwd=repo).returncode == 0
    raise KeyboardInterrupt


def _rogue_committing_runner(parent_agent: Any, prompt: str, repo: Path) -> None:
    """A runner that ignores the rules: drops the merge and commits junk."""
    _git("reset", "--hard", "HEAD", cwd=repo)
    (repo / "f.txt").write_text("junk\n")
    _git("commit", "-qam", "rogue commit", cwd=repo)


class TestResolveMergeConflictThroughMerge:
    """``ChatSorcarAgent.merge(conflict_resolver=...)`` with real git."""

    @pytest.fixture(autouse=True)
    def _conflicting_worktree(self, tmp_path: Path) -> Iterator[None]:
        """A task worktree whose edit of line b conflicts with the user's."""
        self.repo = _make_repo(tmp_path / "repo")
        self.agent = ChatSorcarAgent("test")
        self.agent.work_dir = str(self.repo)
        try:
            assert self.agent.create_worktree().startswith("Created worktree ")
            wt = self.agent._wt
            assert wt is not None
            self.wt = wt
            (wt.wt_dir / "f.txt").write_text("a\nB-agent\nc\n")
            assert GitWorktreeOps.commit_all(wt.wt_dir, "agent work")
            (self.repo / "f.txt").write_text("a\nB-user\nc\n")
            run_git_checked(self.repo, "commit", "-qam", "user work")
            self.agent._last_user_prompt = "change line b"
            self.agent._last_result_summary = "changed line b"
            yield
        finally:
            if self.agent._wt is not None:
                with contextlib.suppress(Exception):
                    self.agent.discard()

    def _resolver(self, runner: Any) -> Any:
        def resolver(agent: Any, wt: Any, user_prompt: Any, task_result: Any) -> MergeResult:
            return resolve_merge_conflict(
                agent, wt, user_prompt, task_result, run_agent=runner,
            )
        return resolver

    def _branch_exists(self) -> bool:
        return _git("rev-parse", "--verify", self.wt.branch, cwd=self.repo).returncode == 0

    def test_without_resolver_conflict_is_reported_for_manual_fix(self) -> None:
        msg = self.agent.merge()
        assert "Merge conflict detected" in msg
        assert self._branch_exists()
        assert "The merge agent resolved the conflicts." not in msg

    def test_resolving_runner_completes_the_merge(self) -> None:
        msg = self.agent.merge(conflict_resolver=self._resolver(_resolving_runner))

        assert msg.startswith("Successfully merged")
        assert "The merge agent resolved the conflicts." in msg
        assert self.agent._wt is None
        assert not self._branch_exists()
        assert (self.repo / "f.txt").read_text() == RESOLVED
        assert GitWorktreeOps.status_porcelain(self.repo) == ""
        message = _git("log", "-1", "--format=%B", cwd=self.repo).stdout
        assert "change line b" in message and "changed line b" in message

    def test_resolving_runner_restores_the_users_stash(self) -> None:
        (self.repo / "notes.txt").write_text("uncommitted user notes\n")

        msg = self.agent.merge(conflict_resolver=self._resolver(_resolving_runner))

        assert msg.startswith("Successfully merged")
        assert (self.repo / "notes.txt").read_text() == "uncommitted user notes\n"
        assert (self.repo / "f.txt").read_text() == RESOLVED

    def test_idle_runner_keeps_branch_and_clean_tree(self) -> None:
        head = _git("rev-parse", "HEAD", cwd=self.repo).stdout.strip()

        msg = self.agent.merge(conflict_resolver=self._resolver(_idle_runner))

        assert "Merge conflict detected" in msg
        assert self._branch_exists()
        assert self.agent._wt is not None
        assert _git("rev-parse", "HEAD", cwd=self.repo).stdout.strip() == head
        assert GitWorktreeOps.status_porcelain(self.repo) == ""
        assert (self.repo / "f.txt").read_text() == "a\nB-user\nc\n"
        assert "The merge agent resolved the conflicts." not in msg

    def test_raising_runner_is_a_plain_conflict(self) -> None:
        msg = self.agent.merge(conflict_resolver=self._resolver(_raising_runner))

        assert "Merge conflict detected" in msg
        assert self._branch_exists()
        assert GitWorktreeOps.status_porcelain(self.repo) == ""

    def test_interrupted_runner_propagates_after_restoring_the_tree(self) -> None:
        # The user's uncommitted edit is stashed for the merge; a stop
        # during the resolution must still give it back.
        (self.repo / "notes.txt").write_text("uncommitted user notes\n")

        with pytest.raises(KeyboardInterrupt):
            self.agent.merge(conflict_resolver=self._resolver(_interrupted_runner))

        assert self._branch_exists()
        assert (self.repo / "notes.txt").read_text() == "uncommitted user notes\n"
        assert GitWorktreeOps.status_porcelain(self.repo).strip() == "?? notes.txt"
        assert (self.repo / "f.txt").read_text() == "a\nB-user\nc\n"
        assert _git("stash", "list", cwd=self.repo).stdout == ""

    @pytest.mark.parametrize(
        ("runner", "ending"),
        [
            (_idle_runner_beside_an_editor, contextlib.nullcontext()),
            pytest.param(
                _rejected_runner_beside_an_editor, contextlib.nullcontext(),
                marks=posix_only("the hook is a sh script"),
            ),
            (_interrupted_runner_beside_an_editor, pytest.raises(KeyboardInterrupt)),
        ],
        ids=["unresolved", "rejected", "stopped"],
    )
    def test_a_file_the_user_saves_during_the_resolution_survives_its_abort(
        self, runner: Any, ending: Any,
    ) -> None:
        """C10-F8: the abort swept a tree that was clean before with ``git clean -fd``.

        An editor takes none of the merge's locks, and a file it saved
        while the agent ran was deleted as the resolver's; a tracked
        one the merge never wrote was reset with the merge's own."""
        with ending:
            self.agent.merge(conflict_resolver=self._resolver(runner))

        hook_ran = (self.repo / ".git" / _HOOK_MARKER).exists()
        assert hook_ran == (runner is _rejected_runner_beside_an_editor)
        for name in ("new-user-notes.txt", "user.txt"):
            assert (self.repo / name).read_text() == "saved during the resolution\n"
        assert GitWorktreeOps.status_porcelain(self.repo) == "M user.txt\n?? new-user-notes.txt"
        assert (self.repo / "f.txt").read_text() == "a\nB-user\nc\n"
        assert self._branch_exists()

    def test_interrupt_with_unrestorable_stash_records_a_warning(self) -> None:
        (self.repo / "notes.txt").write_text("uncommitted user notes\n")

        with pytest.raises(KeyboardInterrupt):
            self.agent.merge(
                conflict_resolver=self._resolver(_stash_dropping_interrupted_runner),
            )

        assert self._branch_exists()
        assert not (self.repo / "notes.txt").exists()
        warning = self.agent._merge_conflict_warning or ""
        assert "git stash pop" in warning and "interrupted merge" in warning

    def test_rogue_committing_runner_is_undone_and_branch_kept(self) -> None:
        head = _git("rev-parse", "HEAD", cwd=self.repo).stdout.strip()

        msg = self.agent.merge(conflict_resolver=self._resolver(_rogue_committing_runner))

        assert "commit: rogue commit" in _reflog(self.repo), "the rogue commit was never made"
        assert "Merge conflict detected" in msg
        assert self._branch_exists()
        assert _git("rev-parse", "HEAD", cwd=self.repo).stdout.strip() == head
        assert (self.repo / "f.txt").read_text() == "a\nB-user\nc\n"
        assert GitWorktreeOps.status_porcelain(self.repo) == ""
        assert _git("show", f"{self.wt.branch}:f.txt", cwd=self.repo).stdout == "a\nB-agent\nc\n"

    @pytest.mark.parametrize(
        ("runner", "status", "saved"),
        [
            (
                _idle_runner_beside_an_editor,
                "UU f.txt\nD  user.txt\n?? new-user-notes.txt\n?? user.txt",
                ["new-user-notes.txt", "user.txt"],
            ),
            (
                _committing_runner_beside_an_editor,
                "A  new-user-notes.txt\nM  user.txt",
                ["new-user-notes.txt", "user.txt"],
            ),
            pytest.param(
                _fifo_leaving_runner, "UU f.txt\nD  user.txt", [], marks=posix_only("a FIFO"),
            ),
        ],
        ids=["saved where the task deleted", "and committed by the agent", "a fifo"],
    )
    def test_a_merge_git_refuses_to_take_back_stays_for_the_user_to_settle(
        self, runner: Any, status: str, saved: list[str],
    ) -> None:
        """A file saved where the task deleted one is not the merge's to write over.

        Nor does git take a FIFO for the content of a file.  The merge
        then stays in the files and the index, on the commit it began
        on, and no save is lost.  A save that is in the index by then
        (the agent committed all there was) is no longer what the merge
        wrote there: the merge is taken back around it."""
        (self.wt.wt_dir / "user.txt").unlink()
        assert GitWorktreeOps.commit_all(self.wt.wt_dir, "agent deletes user.txt")
        head = _git("rev-parse", "HEAD", cwd=self.repo).stdout.strip()

        msg = self.agent.merge(conflict_resolver=self._resolver(runner))

        assert "Merge conflict detected" in msg
        made_rogue_commit = "commit: rogue commit" in _reflog(self.repo)
        assert made_rogue_commit == (runner is _committing_runner_beside_an_editor)
        assert self._branch_exists()
        assert _git("rev-parse", "HEAD", cwd=self.repo).stdout.strip() == head
        assert GitWorktreeOps.status_porcelain(self.repo) == status
        for name in saved:
            assert (self.repo / name).read_text() == "saved during the resolution\n"

    def test_unapplicable_branch_skips_the_runner(self) -> None:
        calls: list[str] = []

        def runner(parent_agent: Any, prompt: str, repo: Path) -> None:
            calls.append(prompt)

        broken = dataclasses.replace(self.wt, baseline_commit="0" * 40)
        result = resolve_merge_conflict(self.agent, broken, None, None, run_agent=runner)

        assert result == MergeResult.CONFLICT
        assert calls == []


class TestPersistMergeAgentUsage:
    def setup_method(self) -> None:
        self.home = IsolatedKissHome(prefix="kiss-merge-usage-")

    def teardown_method(self) -> None:
        self.home.cleanup()

    def test_delta_is_charged_to_the_task_and_announced(self) -> None:
        from kiss.agents.sorcar.persistence import _save_task_extra
        from kiss.agents.sorcar.sorcar_agent import _agent_usage, _attribute_sub_usage

        task_id, _ = _add_task("task that conflicted", "")
        # The task finished (its final save wrote ``endTs``) before the
        # user pressed Merge.
        _save_task_extra(
            {"tokens": 100, "cost": 0.5, "steps": 3, "endTs": 1}, task_id=task_id,
        )
        agent = ChatSorcarAgent("test")
        agent._last_task_id = task_id
        flow = CapturingMergeFlow()
        before = _agent_usage(agent)
        _attribute_sub_usage(agent, 0.25, 40, 2)
        # The tab that pressed Merge still shows the agent's task.
        state = agent_state.AgentState(task_id, agent=agent, tab_id="tab-7", server_owned=True)
        agent_state.register(state)
        try:
            flow._persist_merge_agent_usage(agent, before, "tab-7")
        finally:
            agent_state.unregister(state.task_id, state)

        (row,) = [r for r in _usage_rows() if r["id"] == task_id]
        assert (row["tokens"], row["cost"], row["steps"]) == (140, 0.75, 5)
        (usage,) = flow.capture.events_of_type("usage_info")
        assert usage["tabId"] == "tab-7"
        assert (usage["total_tokens"], usage["cost"], usage["total_steps"]) == (
            140, "$0.7500", 5,
        )
        assert flow.capture.events_of_type("tasks_updated")

    def test_no_spend_and_no_row_are_silent(self) -> None:
        from kiss.agents.sorcar.persistence import _save_task_extra
        from kiss.agents.sorcar.sorcar_agent import _agent_usage, _attribute_sub_usage

        # No spend on a finished row whose tab still shows it: nothing changes.
        task_id, _ = _add_task("task merged without a resolver", "")
        _save_task_extra(
            {"tokens": 100, "cost": 0.5, "steps": 3, "endTs": 1}, task_id=task_id,
        )
        agent = ChatSorcarAgent("test")
        agent._last_task_id = task_id
        flow = CapturingMergeFlow()
        state = agent_state.AgentState(task_id, agent=agent, tab_id="tab", server_owned=True)
        agent_state.register(state)
        try:
            flow._persist_merge_agent_usage(agent, _agent_usage(agent), "tab")
        finally:
            agent_state.unregister(state.task_id, state)
        (row,) = [r for r in _usage_rows() if r["id"] == task_id]
        assert (row["tokens"], row["cost"], row["steps"]) == (100, 0.5, 3)
        assert flow.capture.events_of_type("tasks_updated") == []
        # Spend without a persisted row (an agent that never ran).
        agent = ChatSorcarAgent("test")
        before = _agent_usage(agent)
        _attribute_sub_usage(agent, 0.1, 5, 1)
        flow._persist_merge_agent_usage(agent, before, "tab")
        # Spend charged to a row that does not exist.
        agent._last_task_id = "missing-row"
        flow._persist_merge_agent_usage(agent, before, "tab")
        assert flow.capture.events_of_type("usage_info") == []


class _StoppedDuringMergeAgent(ChatSorcarAgent):
    """A worktree agent whose merge agent spends, then is stopped by the user."""

    repo_root: Path

    @property
    def _wt_pending(self) -> bool:
        return True

    @property
    def _repo_root(self) -> Path | None:
        return self.repo_root

    def merge(self, conflict_resolver: Any = None) -> str:
        from kiss.agents.sorcar.sorcar_agent import _attribute_sub_usage

        assert conflict_resolver is not None
        _attribute_sub_usage(self, 0.25, 40, 2)
        raise KeyboardInterrupt


class TestMergeUsagePersistsWhenTheMergeIsStopped:
    """``_handle_worktree_action`` charges the spend even when the merge unwinds."""

    @pytest.fixture(autouse=True)
    def _server(self) -> Iterator[None]:
        """An isolated home and a daemon on its repository."""
        self.home = IsolatedKissHome(prefix="kiss-merge-stop-")
        try:
            self.printer = CapturePrinter()
            self.server = AgentServer(printer=self.printer)
            self.server.work_dir = str(self.home.repo)
            yield
        finally:
            self.home.cleanup()

    def test_delta_reaches_the_row_and_the_tab(self) -> None:
        from kiss.agents.sorcar.persistence import _save_task_extra

        task_id, _ = _add_task("stopped task", "")
        # The task's final save (``endTs``) precedes any Merge.
        _save_task_extra(
            {"tokens": 100, "cost": 0.5, "steps": 3, "endTs": 1}, task_id=task_id,
        )
        agent = _StoppedDuringMergeAgent("test")
        agent.repo_root = self.home.repo
        agent._last_task_id = task_id
        tab_id = "stop-tab"
        with self.server._state_lock:
            state = agent_state.AgentState(
                task_id, tab_id=tab_id, server_owned=True, agent=agent,
            )
            agent_state.register(state)

        with pytest.raises(KeyboardInterrupt):
            self.server._handle_worktree_action("merge", tab_id)

        (row,) = [r for r in _usage_rows() if r["id"] == task_id]
        assert (row["tokens"], row["cost"], row["steps"]) == (140, 0.75, 5)
        (usage,) = self.printer.events_of_type("usage_info")
        assert usage["total_tokens"] == 140 and usage["tabId"] == tab_id


class TestMergeSea:
    def test_settings_follow_the_sea_contract(self) -> None:
        # ``settings()`` is the one configuration getter: a ``WorkerSea``
        # (no web, memory or classification — a merge runs on the real
        # checkout) with the budget cap;
        # ``system_prompt()`` supplies the base prompt.
        sea = merge_sea.MergeSea()
        assert isinstance(sea, WorkerSea)
        assert sea.system_prompt("ASSEMBLED") == merge_sea.SYSTEM_PROMPT
        assert sea.settings({}) == {"max_budget": merge_sea.MAX_BUDGET_USD}
        resolved = resolve_settings(base_settings([sea]))
        assert resolved["use_web_tools"] is False
        assert resolved["use_memory"] is False
        assert resolved["auto_classify"] is False
        assert resolved["max_budget"] == merge_sea.MAX_BUDGET_USD
        for legacy in ("use_web_tools", "use_memory", "max_budget"):
            assert not hasattr(merge_sea, legacy), legacy

    def test_prompt_lists_files_and_task(self) -> None:
        # The prompt names the repo in the OS's native form (``/r`` on
        # POSIX, ``\r`` on Windows), as the agent's tools expect it.
        repo = Path("/r")
        task = merge_sea.conflict_task(
            repo, "kiss/wt-x", "main", ["a.py", "b.md"], "  do X  ",
        )
        assert f"Repository: {repo}\n" in task
        assert "(ours, HEAD): main" in task
        assert "(theirs): kiss/wt-x" in task
        assert "- a.py\n- b.md" in task
        assert "<task>\ndo X\n</task>" in task
        assert "<task>" not in merge_sea.conflict_task(Path("/r"), "b", "main", ["a.py"])
        # ``prompt(task)`` (the SEA method) adds the standing instructions
        # to the facts block and to a ``/merge <text>`` task alike.
        sea = merge_sea.MergeSea()
        prompt = sea.prompt(task)
        assert prompt.startswith(task) and prompt.endswith("Do not commit.")
        assert "stage the resolved files with `git add`" in sea.prompt("finish merge X")

    def test_merge_is_a_registered_slash_command(self) -> None:
        reset_sea_registry()
        try:
            sea_commands.refresh_registry()
            path = sea_commands.get_command("merge")
            assert path is not None and path.name == "merge_sea.py"
            assert path.parent.name == "merge"
            assert path.parents[1].name == "seas"
            # ``/merge <text>`` runs the merge SEA directly on ``<text>``.
            hit = sea_commands.slash_command_task("/merge finish the merge")
            assert hit == ("finish the merge", path)
        finally:
            reset_sea_registry()


#: Marks the task prompt so the stand-in endpoint recognises the task agent.
_TASK_MARKER = "MERGE-SEA-E2E-TASK"
#: Text only the merge SEA's prompt carries.
_MERGE_MARKER = "Incoming task branch (theirs)"


class TestCommitAndMergeConflictEndToEnd(unittest.TestCase):
    """A real run whose ``commit_and_merge`` conflicts, fixed by the merge SEA."""

    def setUp(self) -> None:
        self.home = IsolatedKissHome(prefix="kiss-merge-sea-e2e-")
        self.addCleanup(self.home.cleanup)
        self.repo = self.home.repo
        (self.repo / "f.txt").write_text("a\nb\nc\n")
        run_git_checked(self.repo, "add", "f.txt")
        run_git_checked(self.repo, "commit", "-qm", "add f")
        self.home.write_config(max_budget=5.0, use_web_browser=False)
        # The commit message and the follow-up suggestion are not routed
        # through the run's ``modelConfig``: with no provider at all they
        # take their fallbacks instead of trying a public endpoint.
        self.enterContext(OfflineFastModel())
        self.calls: list[str] = []
        self._calls_lock = threading.Lock()
        self.standin = StandInModelServer(self._respond)
        self.addCleanup(self.standin.stop)
        self.printer = CapturePrinter()
        self.server = AgentServer(printer=self.printer)
        self.server.work_dir = str(self.repo)
        self.addCleanup(self._discard_worktrees)

    def _discard_worktrees(self) -> None:
        """Discard a worktree the run of tab ``e2e-tab`` (or its merge tab) left."""
        for state in agent_state.snapshot():
            agent = state.agent
            if (
                (state.tab_id or "").startswith("e2e-tab")
                and agent is not None and getattr(agent, "_wt", None) is not None
            ):
                with contextlib.suppress(Exception):
                    agent.discard()

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        """Script both agents from the one endpoint.

        Task agent: ``create_worktree``, edit line ``b`` in the worktree,
        then — just before its ``commit_and_merge`` — the test commits a
        competing edit of the same line on the user's branch so the
        merge must conflict.  Merge agent: write the resolution and
        stage it, then finish.
        """
        text = request_text(request)
        with self._calls_lock:
            self.calls.append(text)
            merge_calls = sum(1 for t in self.calls if _MERGE_MARKER in t)
            task_calls = sum(1 for t in self.calls if _TASK_MARKER in t)
        if _MERGE_MARKER in text:
            if merge_calls == 1:
                return tool_call_response(
                    "Bash",
                    {
                        "command": "printf 'a\\nB-both\\nc\\n' > f.txt && git add f.txt",
                        "description": "resolve and stage f.txt",
                    },
                )
            return finish_response("conflict resolved")
        if task_calls == 1:
            return tool_call_response("create_worktree", {})
        if task_calls == 2:
            return tool_call_response(
                "Bash",
                {
                    "command": "printf 'a\\nB-agent\\nc\\n' > f.txt",
                    "description": "edit line b",
                },
            )
        if task_calls == 3:
            (self.repo / "f.txt").write_text("a\nB-user\nc\n")
            run_git_checked(self.repo, "commit", "-qam", "user edits line b meanwhile")
            return tool_call_response("commit_and_merge", {})
        return finish_response("task done")

    def test_merge_agent_completes_the_merge_and_is_charged_to_the_task(self) -> None:
        self.server._run_task(
            {
                "type": "run",
                "tabId": "e2e-tab",
                "prompt": f"{_TASK_MARKER}: change line b of f.txt",
                "model": STANDIN_MODEL,
                "workDir": str(self.repo),
                "isParallel": False,
                "useWebTools": False,
                "maxBudget": 5.0,
                "modelConfig": self.standin.model_config,
            },
        )

        (wt_result,) = self.printer.events_of_type("worktree_result")
        assert wt_result["success"] is True, wt_result
        assert "The merge agent resolved the conflicts." in wt_result["message"]
        assert (self.repo / "f.txt").read_text() == "a\nB-both\nc\n"
        assert run_git(self.repo, "branch", "--list", "kiss/wt-*").stdout.strip() == ""
        assert GitWorktreeOps.status_porcelain(self.repo) == ""
        assert any(_MERGE_MARKER in t for t in self.calls), "the merge SEA never ran"

        rows = {r["id"]: r for r in _usage_rows()}
        (task_row,) = [
            r for r in rows.values()
            if _TASK_MARKER in str(r["task"]) and not r["parent_task_id"]
        ]
        (merge_row,) = [
            r for r in rows.values() if r.get("parent_task_id") == task_row["id"]
        ]
        assert merge_row["tokens"] > 0 and merge_row["steps"] > 0
        # The merge agent runs inside the task's ``commit_and_merge``
        # call, so its result lands first and the task's own result
        # already carries the merge agent's spend on top of the task
        # agent's calls.
        merge_result, task_result = self.printer.events_of_type("result")
        assert (merge_result["total_tokens"], merge_result["step_count"]) == (
            merge_row["tokens"], merge_row["steps"],
        )
        # The merge SEA's prompt quotes the task, so its calls carry both markers.
        task_calls = sum(1 for t in self.calls if _MERGE_MARKER not in t)
        assert task_calls == 4, self.calls
        assert task_row["steps"] == task_result["step_count"] == task_calls + merge_row["steps"]
        assert task_row["tokens"] == task_result["total_tokens"] > merge_row["tokens"]
        assert task_row["cost"] == pytest.approx(
            float(task_result["cost"].lstrip("$")), abs=1e-4,
        )
        assert task_row["cost"] > merge_row["cost"]
        usage_events = [
            e for e in self.printer.events_of_type("usage_info")
            if e.get("total_tokens") == task_row["tokens"]
        ]
        assert usage_events, self.printer.events_of_type("usage_info")
        assert usage_events[-1]["total_steps"] == task_row["steps"]
        (merge_new_tab,) = [
            e for e in self.printer.captured
            if e.get("type") == "new_tab" and e.get("task_id") == merge_row["id"]
        ]
        # The resolver hangs off the tab the chat pages show its parent
        # under, and is a side channel: the daemon replays the finished
        # child as ``subagentDone`` instead of re-opening its tab on
        # every reconnect (no fan-out panel of the parent owns it).
        assert merge_new_tab["parent_tab_id"] == "e2e-tab"
        assert merge_row["is_side_channel"] == 1
        assert task_row["is_side_channel"] == 0
