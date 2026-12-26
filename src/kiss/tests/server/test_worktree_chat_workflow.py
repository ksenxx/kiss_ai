# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for the ChatSorcarAgent ↔ chat page worktree workflow.

Validates the full commit-and-merge / discard workflow as exercised by
the chat page: task execution → worktree_done broadcast → user action
(merge or discard) → worktree_result broadcast → git state cleanup.

Every test uses real git repos (no mocks); only the LLM loop of the
test's own agent class (:class:`_CannedLoop`, which sits between
``SorcarAgent`` and ``RelentlessAgent`` for that class alone) is
replaced by one that calls the agent's real ``create_worktree`` tool
and, when asked, writes a file into the worktree the way a tool call
would; the merge agent of its conflict resolver leaves a conflict as
it is.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from kiss.agents.sorcar import persistence
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import (
    GitWorktree,
    GitWorktreeOps,
    MergeConflictResolver,
    MergeResult,
)
from kiss.agents.sorcar.merge_conflict_resolver import resolve_merge_conflict
from kiss.agents.sorcar.relentless_agent import RelentlessAgent
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.agents.sorcar.conftest import git, make_repo
from kiss.tests.agents.sorcar.test_worktree_chat_workflow import _file_in_repo
from kiss.tests.server.conftest import kiss_wt_branches
from kiss.tests.server.test_worktree_tools_e2e import discard_pending_worktrees
from kiss.tests.server.worktree_helpers import worktree_changed_files


class _CannedLoop(RelentlessAgent):
    """The agent loop of :class:`_WorkflowAgent` only, in place of the model's.

    It does what the model does first in a run that edits tracked
    files: it calls the ``create_worktree`` tool.  It then writes
    :attr:`write_file` into the worktree when set, and raises
    :attr:`raise_exc` when set, else returns a canned success.
    """

    write_file: str | None = None
    raise_exc: BaseException | None = None

    def run(self, *args: Any, **kwargs: Any) -> str:
        """Create the worktree, then write / raise as configured; return a canned success."""
        agent = cast(ChatSorcarAgent, self)
        agent.work_dir = kwargs["work_dir"]
        agent.create_worktree()
        if self.write_file is not None:
            assert agent._wt_dir is not None
            (Path(agent._wt_dir) / self.write_file).write_text("agent output")
        if self.raise_exc is not None:
            raise self.raise_exc
        return "success: true\nsummary: test done\n"


def _idle_merge_agent(parent_agent: Any, prompt: str, repo: Path) -> None:
    """A merge agent (the model's too) that leaves the conflict unresolved."""


def _unresolving_resolver(
    agent: Any, wt: GitWorktree, user_prompt: str | None, task_result: str | None,
) -> MergeResult:
    """The server's real conflict resolver, its merge agent :func:`_idle_merge_agent`."""
    return resolve_merge_conflict(
        agent, wt, user_prompt, task_result, run_agent=_idle_merge_agent,
    )


class _WorkflowAgent(ChatSorcarAgent, _CannedLoop):
    """A chat agent whose ``ChatSorcarAgent`` and ``SorcarAgent`` runs are real."""

    def merge(self, conflict_resolver: MergeConflictResolver | None = None) -> str:
        """Merge as the server asks, with no model behind its conflict resolver."""
        return super().merge(
            conflict_resolver=_unresolving_resolver if conflict_resolver else None,
        )


def _agent(server: AgentServer, tab_id: str = "0") -> ChatSorcarAgent:
    """Return the tab's registered agent, asserting it exists for mypy."""
    state = agent_state.find_by_tab(tab_id)
    assert state is not None and state.agent is not None
    return state.agent


def _make_server(
    repo: Path, write_file: str | None = None, raise_exc: BaseException | None = None,
) -> tuple[AgentServer, list[dict]]:
    """A server on *repo* whose tab ``0`` has a :class:`_WorkflowAgent` with those settings."""
    server = AgentServer()
    server.work_dir = str(repo)
    agent = _WorkflowAgent("Sorcar")
    agent.write_file = write_file
    agent.raise_exc = raise_exc
    state = agent_state.AgentState(
        "task-0",
        agent=agent,
        tab_id="0",
        server_owned=True,
    )
    agent_state.register(state)
    events: list[dict] = []

    def capture(event: dict) -> None:
        events.append(event)

    server.printer.broadcast = capture  # type: ignore[assignment]
    return server, events


def _commits_ahead(repo: Path, original: str, branch: str) -> str:
    """The number of commits *branch* has that *original* has not."""
    return git(repo, "rev-list", "--count", f"{original}..{branch}").strip()


def _run_cmd(prompt: str, repo: Path) -> dict[str, Any]:
    return {"prompt": prompt, "workDir": str(repo), "tabId": "0", "model": ""}


@pytest.fixture
def workflow_repo(tmp_path: Path, clean_registry: None, history_db: Path) -> Iterator[Path]:
    """A repository under a private history database and an empty agent registry.

    Each is a fixture of its own, undone even when a later setup step
    (creating the repository) or another teardown fails: the pending
    worktrees are discarded first, then the database restored, then the
    registry emptied, before pytest removes *tmp_path*.
    """
    repo = make_repo(tmp_path / "repo")
    yield repo
    discard_pending_worktrees()


@pytest.fixture
def history_db_given_back() -> Iterator[None]:
    """Fail the teardown of a test that ends with the history database still redirected."""
    before = (persistence._KISS_DIR, persistence._DB_PATH)
    yield
    assert (persistence._KISS_DIR, persistence._DB_PATH) == before


def test_failed_repo_creation_gives_the_history_db_back(
    history_db_given_back: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """A set-up that cannot create its repository leaves no database redirected.

    With no ``git`` on ``PATH``, :func:`workflow_repo` fails after the
    database was redirected.  Pytest runs no teardown of a set-up that
    failed, so the redirection must be undone by its own fixture when
    this test ends: ``history_db_given_back``, set up first and so torn
    down last, checks that.  The folder is pytest's ``tmp_path``.
    """
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        request.getfixturevalue("workflow_repo")
    assert persistence._DB_PATH == tmp_path / ".kiss" / "history.db"


class TestServerWorktreeWorkflow:
    """Server-level tests mimicking the chat page's worktree flow."""

    @pytest.fixture(autouse=True)
    def _use_workflow_repo(self, workflow_repo: Path) -> None:
        """Run each test of the class on the repository of :func:`workflow_repo`."""
        self.repo = workflow_repo

    def _setup_pending_worktree(
        self, server: AgentServer, *, with_changes: bool = True,
    ) -> str:
        """Run a task to create a pending worktree, optionally with changes.

        Returns the task branch name.
        """
        _agent(server).run(
            prompt_template="task1", work_dir=str(self.repo)
        )
        branch = _agent(server)._wt_branch
        assert branch is not None

        if with_changes:
            wt_dir = _agent(server)._wt_dir
            assert wt_dir is not None
            (wt_dir / "changed.txt").write_text("task change")
            GitWorktreeOps.stage_all(wt_dir)
            GitWorktreeOps.commit_all(wt_dir, "task change")

        return branch

    def test_worktree_done_event_fields(self) -> None:
        """worktree_done broadcast has branch and worktreeDir."""
        server, events = _make_server(self.repo)
        branch = self._setup_pending_worktree(server)

        tab_agent = _agent(server)
        tab_agent._commit_worktree(tab_agent.worktrees[0])
        changed = worktree_changed_files(server, "0")
        assert len(changed) > 0

        assert server._present_pending_worktree("0") is True

        wt_events = [e for e in events if e["type"] == "worktree_done"]
        assert len(wt_events) == 1
        ev = wt_events[0]
        assert ev["branch"] == branch
        assert ev["worktreeDir"] == str(_agent(server)._wt_dir)

    @pytest.mark.parametrize(
        ("action", "message", "on_original_branch"),
        [("merge", "Successfully merged", True), ("discard", "Discarded", False)],
    )
    def test_server_action_result_state_and_files(
        self, action: str, message: str, on_original_branch: bool,
    ) -> None:
        """A server Merge / Discard succeeds, clears the agent's worktree
        state and leaves the task's file on the original branch only after
        a merge."""
        server, events = _make_server(self.repo)
        self._setup_pending_worktree(server)

        result = server._handle_worktree_action(action, "0")
        assert result["success"] is True
        assert message in result["message"]
        assert _agent(server)._wt_branch is None
        assert not _agent(server)._wt_pending
        assert _file_in_repo(self.repo, "changed.txt") is on_original_branch

    def test_server_do_nothing_rejected_as_unknown(self) -> None:
        """do_nothing action is rejected as unknown after simplification."""
        server, events = _make_server(self.repo)
        self._setup_pending_worktree(server)

        result = server._handle_worktree_action("do_nothing", "0")
        assert result["success"] is False
        assert "Unknown action" in result["message"]

    def test_worktree_action_command_broadcasts_result(self) -> None:
        """worktreeAction command broadcasts a worktree_result event."""
        server, events = _make_server(self.repo)
        self._setup_pending_worktree(server)

        server._handle_command(
            {"type": "worktreeAction", "action": "discard", "tabId": "0"}
        )
        wt_results = [e for e in events if e["type"] == "worktree_result"]
        assert len(wt_results) == 1
        assert wt_results[0]["success"] is True

    def test_no_changes_triggers_auto_discard(self) -> None:
        """Presenting an empty pending worktree discards it and its branch."""
        server, events = _make_server(self.repo)
        branch = self._setup_pending_worktree(server, with_changes=False)
        assert kiss_wt_branches(self.repo) == [branch]

        assert server._present_pending_worktree("0", announce_discard=True) is False

        (result,) = [e for e in events if e["type"] == "worktree_result"]
        assert (result["action"], result["success"], result["branch"]) == (
            "discard", True, branch,
        ), result
        assert [e for e in events if e["type"] == "worktree_done"] == []
        assert not _agent(server)._wt_pending
        assert kiss_wt_branches(self.repo) == []

    def test_server_merge_conflict_returns_failure(self) -> None:
        """Merge conflict via server returns success=False."""
        server, events = _make_server(self.repo)
        self._setup_pending_worktree(server)

        (self.repo / "changed.txt").write_text("conflicting content")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-m", "conflict on main")

        result = server._handle_worktree_action("merge", "0")
        assert result["success"] is False, result
        assert "conflict" in result["message"].lower()

        assert _agent(server)._wt_pending

    @pytest.mark.parametrize("action", ["merge", "discard"])
    def test_new_task_works_after_action(self, action: str) -> None:
        """After a Merge or Discard via server, a new task can run."""
        server, events = _make_server(self.repo)
        self._setup_pending_worktree(server)
        server._handle_worktree_action(action, "0")

        result = _agent(server).run(
            prompt_template="task2", work_dir=str(self.repo)
        )
        assert "test done" in result
        assert _agent(server)._wt_pending

    def test_run_task_inner_does_not_commit(self) -> None:
        """A finished task must NOT commit the worktree on its own.

        The task's tool writes a file during ``_run_task_inner``; after
        the run the branch has no commit of its own and the file is an
        uncommitted change for the user to review.  The commit happens
        when the agent calls ``commit_and_merge`` or the user clicks
        'Commit and Merge', not when the task finishes.
        """
        server, events = _make_server(self.repo, write_file="tool_output.txt")
        server._run_task_inner(_run_cmd("task1", self.repo))

        assert len([e for e in events if e["type"] == "worktree_done"]) == 1
        branch = _agent(server)._wt_branch
        original = _agent(server).worktrees[0].original_branch
        assert branch is not None and original is not None
        assert _commits_ahead(self.repo, original, branch) == "0", (
            "Worktree branch should have no new commits before user action"
        )
        assert "tool_output.txt" in worktree_changed_files(server, "0")

    @pytest.mark.slow
    def test_merge_commits_then_merges(self) -> None:
        """merge() should commit uncommitted changes, then merge."""
        server, events = _make_server(self.repo)
        _agent(server).run(
            prompt_template="task1", work_dir=str(self.repo)
        )

        wt_dir = _agent(server)._wt_dir
        assert wt_dir is not None
        (wt_dir / "agent_file.txt").write_text("agent wrote this")

        result = server._handle_worktree_action("merge", "0")
        assert result["success"] is True

        assert _file_in_repo(self.repo, "agent_file.txt")
        assert (self.repo / "agent_file.txt").read_text() == "agent wrote this"

    def test_discard_drops_uncommitted_changes(self) -> None:
        """discard() should throw away uncommitted worktree changes."""
        server, events = _make_server(self.repo)
        _agent(server).run(
            prompt_template="task1", work_dir=str(self.repo)
        )

        wt_dir = _agent(server)._wt_dir
        assert wt_dir is not None
        (wt_dir / "agent_file.txt").write_text("should be discarded")

        server._handle_worktree_action("discard", "0")
        assert not _file_in_repo(self.repo, "agent_file.txt")

    def test_get_worktree_changed_files_detects_uncommitted(self) -> None:
        """The changed-files listing must detect uncommitted changes."""
        server, events = _make_server(self.repo)
        _agent(server).run(
            prompt_template="task1", work_dir=str(self.repo)
        )

        wt_dir = _agent(server)._wt_dir
        assert wt_dir is not None
        (wt_dir / "new.txt").write_text("new file")
        (wt_dir / "README.md").write_text("modified\n")

        changed = worktree_changed_files(server, "0")
        assert "README.md" in changed
        assert "new.txt" in changed

    @pytest.mark.parametrize(
        ("exc_type", "end_event"),
        [(RuntimeError, "task_done"), (KeyboardInterrupt, "task_stopped")],
    )
    @pytest.mark.parametrize("with_changes", [False, True])
    def test_interrupted_run_presents_only_a_changed_worktree(
        self, exc_type: type[BaseException], end_event: str, with_changes: bool,
    ) -> None:
        """A run that fails or is stopped presents its worktree only if it holds work.

        With changes, ``worktree_done`` (the frontend's Merge / Discard
        bar) is broadcast in the finally block, so the user can still
        merge or discard partial work (previously it was shown only on
        success).  Without changes the empty worktree is discarded
        (``worktree_result``) and no meaningless prompt is shown.
        """
        server, events = _make_server(
            self.repo,
            write_file="agent_output.txt" if with_changes else None,
            raise_exc=exc_type("interrupted"),
        )
        server._run_task_inner(_run_cmd("interrupted task", self.repo))

        types = [e["type"] for e in events]
        assert types.count(end_event) == 1, types
        wt_done = [e for e in events if e["type"] == "worktree_done"]
        if with_changes:
            assert len(wt_done) == 1, types
            assert "agent_output.txt" in worktree_changed_files(server, "0")
            assert _agent(server)._wt_pending
        else:
            assert wt_done == [], types
            (result,) = [e for e in events if e["type"] == "worktree_result"]
            assert (result["action"], result["success"]) == ("discard", True), result
            assert not _agent(server)._wt_pending
            assert kiss_wt_branches(self.repo) == []
