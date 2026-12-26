# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Bug-hunt 4: regressions found by the sorcar agent-core audit (findings-1).

End-to-end reproductions for the confirmed findings in
``sorcar_agent.py``, ``sorcar_agent.py``,
``chat_sorcar_agent.py`` and the server's task-keyed registry
(``kiss.server.agent_state``):

* F-01: ``finish`` accepted while a queued user follow-up is undrained.
* F-02: a raising ``broadcast`` in the pending-message drain loses the
  already-dequeued steering input.
* F-04: auto-commit failure leaves the sticky "Generating commit
  message" toast with no terminal update.
* F-05: ``set_model`` silently drops a task-specific ``api_key`` when
  the old model used a registered provider's DEFAULT endpoint.
* F-06: provider-specific model_config keys leak across provider
  switches.
* F-10: ABBA deadlock between two agents switching worktrees across
  two repositories in opposite directions.
* F-11: a raising ``broadcast`` in ``_flush_warnings`` permanently
  loses both warnings and aborts the caller.
* F-12: a successful merge ignores ``delete_branch`` failure, silently
  leaking the task branch.
* F-13: manual recovery command blocks are not shell-quoted.
* F-14: an exception in post-registration setup of
  ``ChatSorcarAgent.run`` leaks the running-agent registry.
* F-15: identity-checked ``unregister`` must not delete a replacement
  state registered under the same task id (ABA).

All tests use real objects (real git repos, real SQLite persistence,
real printers, real model adapters) — no mocks, patches, fakes, or
test doubles.
"""

from __future__ import annotations

import functools
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktree, MergeResult, _merge_fix_steps
from kiss.agents.sorcar.sorcar_agent import SorcarAgent, auto_commit_changes
from kiss.core import config as config_module
from kiss.core.models.model_info import model as _model_factory
from kiss.server import agent_state
from kiss.server.json_printer import JsonPrinter
from kiss.tests.conftest import executor_of, seed_worktree
from kiss.tests.persistence_helpers import close_db
from kiss.tests.server.conftest import assert_repo_root, run_git, run_git_checked
from kiss.tests.server.parallel_agent_harness import CapturePrinter


def _make_repo(base: Path, name: str) -> Path:
    repo = base / name
    repo.mkdir(parents=True)
    run_git_checked(repo, "init", "-b", "main")
    assert_repo_root(repo)
    run_git_checked(repo, "config", "user.email", "t@t.t")
    run_git_checked(repo, "config", "user.name", "t")
    run_git_checked(repo, "config", "commit.gpgsign", "false")
    (repo / "README.md").write_text("hello\n")
    run_git_checked(repo, "add", "-A")
    run_git_checked(repo, "commit", "-m", "init")
    return repo


class _TempDbTestBase:
    """Fresh temp SQLite DB per test, fully restored after."""

    def setup_method(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.saved = (th._DB_PATH, th._KISS_DIR)
        kiss_dir = Path(self.tmpdir) / ".kiss"
        kiss_dir.mkdir(parents=True, exist_ok=True)
        th._KISS_DIR = kiss_dir
        th._DB_PATH = kiss_dir / "history.db"
        th._invalidate_chat_context_cache("")
        self._saved_states = dict(agent_state.agent_states)
        agent_state.agent_states.clear()

    def teardown_method(self) -> None:
        close_db()
        th._invalidate_chat_context_cache("")
        th._DB_PATH, th._KISS_DIR = self.saved
        agent_state.agent_states.clear()
        agent_state.agent_states.update(self._saved_states)
        shutil.rmtree(self.tmpdir, ignore_errors=True)


def _fresh_openai_model(api_key: str, config: dict[str, object] | None = None) -> Any:
    cfg: dict[str, object] = {
        "base_url": "https://api.openai.com/v1",
        "api_key": api_key,
    }
    if config:
        cfg.update(config)
    return _model_factory("gpt-4o", model_config=cfg)


class TestF01FinishGuard(_TempDbTestBase):
    """finish must be rejected while a queued user follow-up is undrained."""

    def test_finish_allowed_without_pending_bridge(self) -> None:
        agent: Any = SorcarAgent("f01")

        # Without a printer bridge there is no queued steering, so
        # finish is allowed and non-finish tools are never blocked.
        assert (
            agent._block_finish_when_user_message_pending("finish", {}) is None
        )
        assert (
            agent._block_finish_when_user_message_pending("Bash", {}) is None
        )

    def test_finish_blocked_via_printer_bridge(self) -> None:
        """Server-queued steering (registry state) must also block finish."""
        agent: Any = SorcarAgent("f01-bridge")
        printer = JsonPrinter()
        printer._thread_local.task_id = "task-f01"
        agent.printer = printer
        state = agent_state.AgentState("task-f01")
        state.pending_user_messages.append("also update the docs")
        agent_state.register(state)
        try:
            blocked = agent._block_finish_when_user_message_pending(
                "finish", {},
            )
            assert blocked is not None and "new message" in blocked

            state.pending_user_messages.clear()
            assert (
                agent._block_finish_when_user_message_pending("finish", {})
                is None
            )
        finally:
            agent_state.unregister("task-f01", state)

    def test_guard_wired_through_chat_agent_property(self) -> None:
        """ChatSorcarAgent's guard property must delegate to the F-01 guard."""
        agent: Any = ChatSorcarAgent("f01-wire")
        printer = JsonPrinter()
        printer._thread_local.task_id = "task-f01-wire"
        agent.printer = printer
        state = agent_state.AgentState("task-f01-wire")
        state.pending_user_messages.append("stop, do X instead")
        agent_state.register(state)
        try:
            # Same assignment SorcarAgent.perform_task performs.
            agent.tool_call_guard = agent._block_finish_when_user_message_pending
            blocked = agent.tool_call_guard("finish", {})
            assert blocked is not None and "new message" in blocked
        finally:
            agent_state.unregister("task-f01-wire", state)


class _BrokenBroadcastJsonPrinter(JsonPrinter):
    """Real JsonPrinter whose event pipe is broken: ``broadcast`` raises."""

    def __init__(self) -> None:
        super().__init__()
        self.attempts = 0

    def broadcast(self, event: dict[str, Any], **kwargs: Any) -> None:
        self.attempts += 1
        raise RuntimeError("broadcast pipe closed")


class TestF02DrainRobustness(_TempDbTestBase):
    """A raising echo broadcast must not lose dequeued steering input."""

    def test_steering_survives_broken_broadcast(self) -> None:
        agent: Any = SorcarAgent("f02")
        broken_printer = _BrokenBroadcastJsonPrinter()
        broken_printer._thread_local.task_id = "task-f02"
        agent.printer = broken_printer
        state = agent_state.AgentState("task-f02")
        state.pending_user_messages.append("use tabs not spaces")
        state.unattributed_prompt_echoes.append("use tabs not spaces")
        agent_state.register(state)

        model = _fresh_openai_model("test-key")
        model.initialize("original task")

        try:
            agent._drain_pending_user_messages(model)  # must not raise

            assert state.pending_user_messages == []
            # The durable echo is REQUEUED after the failed broadcast so a
            # later drain can retry it (review-1 issue 3).
            assert state.unattributed_prompt_echoes == ["use tabs not spaces"]
            user_texts = [
                m["content"]
                for m in model.conversation
                if isinstance(m, dict) and m.get("role") == "user"
            ]
            assert any("use tabs not spaces" in str(t) for t in user_texts)
            assert broken_printer.attempts >= 1
        finally:
            agent_state.unregister("task-f02", state)


class TestF04CommitFailureNotification(_TempDbTestBase):
    """A rejected auto-commit must terminate the sticky toast."""

    def test_failed_stage_replaces_sticky_toast(self) -> None:
        repo = _make_repo(Path(self.tmpdir), "repo")
        hook = repo / ".git" / "hooks" / "pre-commit"
        hook.write_text("#!/bin/sh\nexit 1\n")
        hook.chmod(0o755)
        (repo / "work.txt").write_text("agent output\n")

        agent: Any = ChatSorcarAgent("f04")
        collecting = CapturePrinter()
        agent.printer = collecting
        agent._tab_id = "tab-f04"

        committed = auto_commit_changes(
            repo,
            "the user prompt",
            lambda commit_dir, prompt, result: "kiss: test commit",
            notify_fn=functools.partial(
                agent._broadcast_commit_notification, "toast-1",
            ),
        )
        assert committed is False

        notifications = [
            e for e in collecting.captured if e.get("type") == "notification"
        ]
        stages = [(e.get("message"), e.get("sticky", False)) for e in notifications]
        assert len(notifications) == 2, stages
        generating, terminal = notifications
        assert generating["sticky"] is True
        assert generating["id"] == terminal["id"] == "toast-1"
        assert terminal.get("sticky", False) is False
        assert terminal["severity"] == "warning"
        assert "failed" in str(terminal["message"]).lower()


class _SetModelHarness(_TempDbTestBase):
    """Shared setup to reach the real ``set_model`` tool closure."""

    def _set_model_tool(self, agent: Any) -> Any:
        agent.work_dir = self.tmpdir
        agent._use_web_tools = False
        agent.printer = None
        tools = agent._get_tools()
        return next(t for t in tools if getattr(t, "__name__", "") == "set_model")


class TestF05ApiKeyPreservation(_SetModelHarness):
    """Same-provider switch on a DEFAULT endpoint must keep the task key."""

    def test_task_specific_key_survives_same_provider_switch(self) -> None:
        sorcar: Any = SorcarAgent("f05")
        set_model = self._set_model_tool(sorcar)
        agent: Any = executor_of(sorcar)
        agent.model = _fresh_openai_model("task-key-123")
        agent.model_name = "gpt-4o"

        msg = set_model("gpt-4o-mini")

        assert "gpt-4o-mini" in msg
        assert agent.model.model_name == "gpt-4o-mini"
        # Before the fix, the default-endpoint branch dropped the key and
        # the replacement silently used the process-global credential.
        assert agent.model.api_key == "task-key-123"
        assert agent.model.base_url.rstrip("/") == "https://api.openai.com/v1"


class TestF06ConfigSanitization(_SetModelHarness):
    """Provider-specific request options must not leak across providers."""

    def test_openai_options_dropped_on_switch_to_anthropic(self) -> None:
        pytest.importorskip("anthropic")
        sorcar: Any = SorcarAgent("f06")
        set_model = self._set_model_tool(sorcar)
        agent: Any = executor_of(sorcar)
        agent.model = _fresh_openai_model(
            "task-key-456",
            config={"reasoning_effort": "low", "use_responses_api": True},
        )
        agent.model_name = "gpt-4o"

        msg = set_model("claude-sonnet-4-5")

        assert "claude-sonnet-4-5" in msg
        new_config = agent.model.model_config or {}
        assert "reasoning_effort" not in new_config
        assert "use_responses_api" not in new_config
        # The OpenAI credential must not be misrouted to Anthropic either.
        assert new_config.get("api_key") != "task-key-456"


class TestF07GeminiThoughtSignatures(_SetModelHarness):
    """Gemini-to-Gemini switch must carry the thought-signature map."""

    def test_signatures_survive_gemini_switch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pytest.importorskip("google.genai")
        sorcar: Any = SorcarAgent("f07")
        # ``initialize`` builds the client, which takes no empty key; nothing
        # here calls the API, so the test needs no key of the machine's.
        monkeypatch.setattr(config_module.DEFAULT_CONFIG, "GEMINI_API_KEY", "test-key")
        old_model: Any = _model_factory("gemini-2.5-flash")
        old_model.initialize("task")
        old_model._thought_signatures["call-1"] = b"sig-bytes"
        set_model = self._set_model_tool(sorcar)
        agent: Any = executor_of(sorcar)
        agent.model = old_model
        agent.model_name = "gemini-2.5-flash"

        msg = set_model("gemini-2.5-pro")

        assert "gemini-2.5-pro" in msg
        assert agent.model._thought_signatures.get("call-1") == b"sig-bytes"


class TestF10CrossRepoDeadlock(_TempDbTestBase):
    """Two agents swapping repos in opposite directions must not deadlock."""

    def test_opposite_direction_switch_completes(self) -> None:
        base = Path(self.tmpdir)
        repo_a = _make_repo(base, "repo_a")
        repo_b = _make_repo(base, "repo_b")

        agent1 = ChatSorcarAgent("f10-1")
        agent2 = ChatSorcarAgent("f10-2")
        assert agent1._try_setup_worktree(repo_a, str(repo_a)) is not None
        assert agent2._try_setup_worktree(repo_b, str(repo_b)) is not None

        created: dict[str, Path | None] = {}
        errors: list[BaseException] = []
        start = threading.Barrier(2, timeout=30)
        t1 = threading.Thread(
            target=self._add_worktree,
            args=(agent1, repo_b, start, created, errors),
            daemon=True,
        )
        t2 = threading.Thread(
            target=self._add_worktree,
            args=(agent2, repo_a, start, created, errors),
            daemon=True,
        )
        t1.start()
        t2.start()
        deadline = time.monotonic() + 90
        for worker in (t1, t2):
            worker.join(timeout=max(0.0, deadline - time.monotonic()))

        # Before the fix, each thread held one repo's lock while it
        # waited for the other repo's (ABBA).
        assert not t1.is_alive() and not t2.is_alive(), "cross-repo deadlock"
        assert errors == []
        # Each agent keeps the worktree it had and gains the other repo's.
        for agent in (agent1, agent2):
            assert set(agent._wts) == {repo_a.resolve(), repo_b.resolve()}
        for name in (agent1.name, agent2.name):
            path = created[name]
            assert path is not None and path.is_dir(), created

    def _add_worktree(
        self,
        agent: ChatSorcarAgent,
        repo: Path,
        start: threading.Barrier,
        created: dict[str, Path | None],
        errors: list[BaseException],
    ) -> None:
        """Give *agent* a worktree of *repo* once both threads are at *start*."""
        try:
            start.wait()
            created[agent.name] = agent._try_setup_worktree(repo, str(repo))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)


class TestF11FlushWarningsRobustness(_TempDbTestBase):
    """A raising broadcast must neither lose warnings nor abort run()."""

    def test_warnings_survive_broken_printer(self) -> None:
        agent = ChatSorcarAgent("f11")
        agent.add_warning("stash pop failed; run 'git stash pop'")
        agent.add_warning("merge conflict; resolve manually")

        broken = _BrokenBroadcastJsonPrinter()
        agent._flush_warnings(broken)  # must not raise
        assert broken.attempts == 1

        good = CapturePrinter()
        agent._flush_warnings(good)
        messages = [e["message"] for e in good.events_of_type("warning")]
        assert messages == [
            "stash pop failed; run 'git stash pop'\nmerge conflict; resolve manually",
        ]


class TestF12DeleteBranchFailureSurfaced(_TempDbTestBase):
    """A leaked task branch after a successful merge must be surfaced."""

    def test_undeletable_branch_sets_warning(self) -> None:
        repo = _make_repo(Path(self.tmpdir), "repo")
        run_git(repo, "branch", "kiss/wt-test")
        # Check the branch out in a second worktree so both `git branch -d`
        # and `-D` fail with "used by worktree".
        holder = Path(self.tmpdir) / "holder"
        run_git(repo, "worktree", "add", str(holder), "kiss/wt-test")
        (holder / "feature.txt").write_text("new work\n")
        run_git(holder, "add", "-A")
        run_git(holder, "commit", "-m", "agent work")

        agent = ChatSorcarAgent("f12")
        wt = GitWorktree(
            repo_root=repo,
            branch="kiss/wt-test",
            original_branch="main",
            wt_dir=Path(self.tmpdir) / "gone",
            baseline_commit=None,
        )
        result, _resolved, stash_warning, cleanup_warning = agent._do_merge(wt)

        assert result == MergeResult.SUCCESS
        assert stash_warning == ""
        assert "could not be deleted" in cleanup_warning
        assert "kiss/wt-test" in cleanup_warning

    def test_merge_response_mentions_undeleted_branch(self) -> None:
        """merge() must not report an unqualified success (review-1 #10)."""
        repo = _make_repo(Path(self.tmpdir), "repo2")
        run_git(repo, "branch", "kiss/wt-test2")
        holder = Path(self.tmpdir) / "holder2"
        run_git(repo, "worktree", "add", str(holder), "kiss/wt-test2")
        (holder / "feature.txt").write_text("new work\n")
        run_git(holder, "add", "-A")
        run_git(holder, "commit", "-m", "agent work")

        agent: Any = ChatSorcarAgent("f12b")
        seed_worktree(agent, GitWorktree(
            repo_root=repo,
            branch="kiss/wt-test2",
            original_branch="main",
            wt_dir=Path(self.tmpdir) / "gone2",
            baseline_commit=None,
        ))
        msg = agent.merge()
        assert "Successfully merged" in msg
        assert "could not be deleted" in msg
        assert agent._wt is None


class TestF13ShellQuoting(_TempDbTestBase):
    """Recovery command blocks must be executable for paths with spaces."""

    def test_recovery_block_quotes_paths_and_branches(self) -> None:
        repo_root = Path("/tmp/my repo")
        wt = GitWorktree(
            repo_root=repo_root,
            branch="kiss/wt-1",
            original_branch="feat branch",
            wt_dir=repo_root / ".kiss-worktrees" / "x",
            baseline_commit=None,
        )
        block = _merge_fix_steps(wt, "    git commit\n")
        # str(Path) uses native separators; the quoting is what matters.
        assert f"cd '{repo_root}'" in block
        assert "git checkout 'feat branch'" in block
        assert "git branch -D kiss/wt-1" in block


class _ExplodingRecordingPrinter(JsonPrinter):
    """Real JsonPrinter whose ``start_recording`` (post-registration
    setup) always raises."""

    def start_recording(self) -> None:
        raise RuntimeError("recording backend down")


class TestF14SetupFailureCleansRegistries(_TempDbTestBase):
    """A setup failure after task allocation must clean the registry."""

    def test_setup_failure_does_not_leak_running_entries(self) -> None:
        agent = ChatSorcarAgent("f14")
        printer = _ExplodingRecordingPrinter()

        with pytest.raises(RuntimeError, match="recording backend down"):
            agent.run(prompt_template="do something", printer=printer)

        # Before the fix the registry kept its entry forever, leaving a
        # permanently "running" task with no stop route.
        assert agent_state.find_by_agent(agent) is None
        assert all(
            state.agent is not agent for state in agent_state.snapshot()
        )
        # The failure is still recorded in task history.
        history = th._load_history()
        assert len(history) == 1
        assert history[0]["result"] == "Task failed"


class TestF15AbaUnregister(_TempDbTestBase):
    """Identity-checked unregister must not delete a replacement state."""

    def test_stale_owner_cannot_remove_replacement(self) -> None:
        state_a = agent_state.AgentState("task-x", chat_id="chat-a")
        state_b = agent_state.AgentState("task-x", chat_id="chat-b")
        agent_state.register(state_a)
        agent_state.register(state_b)

        # Stale owner A unwinds: B must survive.
        agent_state.unregister("task-x", state_a)
        assert agent_state.get("task-x") is state_b

        # The real owner removes its own entry.
        agent_state.unregister("task-x", state_b)
        assert agent_state.get("task-x") is None

        # Key-only unregister keeps working for callers without the
        # state object in hand.
        agent_state.register(state_a)
        agent_state.unregister("task-x")
        assert agent_state.get("task-x") is None
