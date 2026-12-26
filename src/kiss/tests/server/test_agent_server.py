# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for the daemon's AgentServer backend.

Tests cover: model picker (vendor ordering, sorting, grouping, pricing),
file picker (sorting by usage/recency/end-distance, section grouping),
and worktree action handling (merge/discard routing, guards, exception
handling).  The tests that read the chat page's frontend source
(``media/main.js``) live in
``kiss.tests.webapp.test_agent_server``.
No mocks — uses real functions from the server module.
"""

import os
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktree
from kiss.core.models import model_info
from kiss.core.models.model_info import MODEL_INFO, get_model_provider
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.file_index import FileIndexRegistry
from kiss.server.helpers import model_vendor
from kiss.server.server import AgentServer
from kiss.tests.conftest import seed_worktree
from kiss.tests.server.conftest import init_repo, run_git_checked
from kiss.tests.server.parallel_agent_harness import (
    IsolatedKissHome,
    StandInModelServer,
    finish_response,
    restore_env,
)

pytestmark = pytest.mark.usefixtures("clean_registry")


def _register_wt_state(
    tab_id: str,
    *,
    agent: ChatSorcarAgent | None = None,
    is_merging: bool = False,
) -> AgentState:
    """Register a server-owned AgentState for *tab_id* and return it."""
    state = AgentState(
        f"task-{tab_id}",
        agent=agent,
        tab_id=tab_id,
        server_owned=True,
    )
    state.is_merging = is_merging
    agent_state.register(state)
    return state


def _set_agent_wt(agent: object, repo: Path, branch: str, original: str) -> None:
    """Helper to set agent._wt with a GitWorktree for testing."""
    slug = branch.replace("/", "_")
    seed_worktree(agent, GitWorktree(
        repo_root=repo,
        branch=branch,
        original_branch=original,
        wt_dir=repo / ".kiss-worktrees" / slug,
    ))


def _model_vendor_name(name: str) -> str:
    return model_vendor(name)[0]


def _model_vendor_order(name: str) -> int:
    return model_vendor(name)[1]


class TestModelVendorOrder(unittest.TestCase):
    """Test _model_vendor_order matches web Sorcar's modelVendor sorting."""

    def test_order_is_consistent(self) -> None:
        names = [
            "unknown-model",
            "gemini-2.0-flash",
            "claude-opus-4-6",
            "gpt-4o",
            "openrouter/x",
            "cc/opus",
        ]
        sorted_names = sorted(names, key=_model_vendor_order)
        assert sorted_names[0] == "claude-opus-4-6"
        assert sorted_names[1] == "cc/opus"
        assert sorted_names[2] == "gpt-4o"
        assert sorted_names[3] == "gemini-2.0-flash"
        assert sorted_names[-1] == "unknown-model"

    def test_vendor_is_the_provider_that_serves_the_model(self) -> None:
        """The picker groups every catalog model under the provider its requests go to.

        ``openrouter/openai/gpt-oss-*`` is OpenAI's open-weight family
        served by OpenRouter (an ``OPENROUTER_API_KEY`` runs it), so it
        belongs to the "OpenRouter" group like the other maker-prefixed
        OpenRouter models (``openrouter/google/gemma-*``,
        ``openrouter/moonshotai/*``), not to "OpenAI".
        """
        group = {
            "Anthropic": "Anthropic",
            "Claude Code CLI": "Anthropic",
            "Bedrock": "Bedrock",
            "OpenAI": "OpenAI",
            "Codex CLI": "OpenAI",
            "Gemini": "Gemini",
            "OpenRouter": "OpenRouter",
        }
        # A user's endpoint models route to no provider ("Unknown") and
        # are listed from MY_MODELS.json, never through model_vendor.
        served = {name: get_model_provider(name) for name in MODEL_INFO}
        misfiled = {
            name: (provider, _model_vendor_name(name))
            for name, provider in served.items()
            if provider in group and group[provider] != _model_vendor_name(name)
        }
        assert not misfiled, misfiled
        assert model_vendor("openrouter/openai/gpt-oss-120b") == ("OpenRouter", 4)
        assert model_vendor("openai/gpt-4o") == ("OpenAI", 2)


class TestGetFiles(unittest.TestCase):
    """Test AgentServer._get_files produces correct sections and sorting."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.server = AgentServer()
        self.server.work_dir = self.tmpdir
        self.events: list[dict] = []

        def capture_broadcast(event: dict) -> None:
            self.events.append(event)

        self.server.printer.broadcast = capture_broadcast  # type: ignore[assignment]

        for name in ["src/main.py", "src/util.py", "README.md", "test/test_main.py"]:
            path = Path(self.tmpdir) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"# {name}")

        # A private registry whose home is an empty directory: the work
        # dir is a root of its own and nothing outside it is scanned.
        # Build the index up front so ``_get_files`` answers synchronously.
        self.server._file_index.stop()
        home = Path(self.tmpdir) / ".home"
        home.mkdir()
        self.server._file_index = FileIndexRegistry(
            home=str(home), cache_dir=home / "cache",
        )
        indexed = threading.Event()
        self.server._file_index.ensure(self.tmpdir, indexed.set)
        assert indexed.wait(10.0), "file index was never built"

    def tearDown(self) -> None:
        self.server._file_index.stop()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_files_filtered_by_prefix(self) -> None:
        self.server._get_files("main")
        assert len(self.events) == 1 and "loading" not in self.events[0]
        files = [f["text"] for f in self.events[0]["files"]]
        assert sorted(files) == ["./src/main.py", "./test/test_main.py"]
        for f in files:
            assert "main" in f.lower()


class TestNewChatBroadcastsShowWelcome(unittest.TestCase):
    """_new_chat must broadcast a showWelcome event to the tab."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.server = AgentServer()
        self.server.work_dir = self.tmpdir
        self.events: list[dict] = []

        def capture_broadcast(event: dict) -> None:
            self.events.append(event)

        self.server.printer.broadcast = capture_broadcast  # type: ignore[assignment]

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_new_chat_broadcasts_show_welcome(self) -> None:
        self.server._new_chat("tab-1")
        welcome_events = [e for e in self.events if e["type"] == "showWelcome"]
        assert len(welcome_events) == 1
        assert welcome_events[0]["tabId"] == "tab-1"


class _RepoServerCase(unittest.TestCase):
    """An ``AgentServer`` working in a fresh git repository on ``main``."""

    def _git(self, *args: str) -> None:
        run_git_checked(self.repo, *args)

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.repo = Path(self.tmpdir) / "repo"
        init_repo(self.repo)

        self.server = AgentServer()
        self.server.work_dir = str(self.repo)
        self.events: list[dict] = []

        def capture_broadcast(event: dict) -> None:
            self.events.append(event)

        self.server.printer.broadcast = capture_broadcast  # type: ignore[assignment]


class TestWorktreeServerIntegration(_RepoServerCase):
    """Integration tests for worktree support in AgentServer."""

    def test_handle_worktree_action_merge(self) -> None:
        """Merge action calls agent.merge() and returns result."""
        self._git("checkout", "-b", "kiss/merge-test")
        (self.repo / "merged.txt").write_text("merged content")
        self._git("add", ".")
        self._git("commit", "-m", "add merged")
        self._git("checkout", "main")

        state = _register_wt_state(
            "0", agent=ChatSorcarAgent("Sorcar"),
        )
        _set_agent_wt(state.agent, self.repo, "kiss/merge-test", "main")

        result = self.server._handle_worktree_action("merge", "0")
        assert result["success"] is True
        assert "Successfully merged" in result["message"]
        after_agent = state.agent
        assert after_agent is not None
        assert after_agent._wt_branch is None

    def test_handle_worktree_action_discard(self) -> None:
        """Discard action removes worktree branch."""
        self._git("checkout", "-b", "kiss/discard-test")
        self._git("checkout", "main")

        state = _register_wt_state(
            "0", agent=ChatSorcarAgent("Sorcar"),
        )
        _set_agent_wt(state.agent, self.repo, "kiss/discard-test", "main")

        result = self.server._handle_worktree_action("discard", "0")
        assert result["success"] is True
        assert "Discarded" in result["message"]
        after_agent = state.agent
        assert after_agent is not None
        assert after_agent._wt_branch is None

    def test_worktree_action_command_routing(self) -> None:
        """worktreeAction merge broadcasts worktree_progress, then one successful result."""
        self._git("checkout", "-b", "kiss/route-test")
        (self.repo / "route.txt").write_text("route content")
        self._git("add", ".")
        self._git("commit", "-m", "add route")
        self._git("checkout", "main")

        state = _register_wt_state(
            "0", agent=ChatSorcarAgent("Sorcar"),
        )
        _set_agent_wt(state.agent, self.repo, "kiss/route-test", "main")

        self.server._handle_command({"type": "worktreeAction", "action": "merge", "tabId": "0"})
        wt_events = [e for e in self.events if e["type"] == "worktree_result"]
        assert len(wt_events) == 1
        assert wt_events[0]["success"] is True
        assert "Successfully merged" in wt_events[0]["message"]
        assert (self.repo / "route.txt").read_text() == "route content"
        progress_events = [e for e in self.events if e["type"] == "worktree_progress"]
        assert len(progress_events) == 1
        assert "Generating commit message" in progress_events[0]["message"]
        relevant = ("worktree_progress", "worktree_result")
        types = [e["type"] for e in self.events if e["type"] in relevant]
        assert types == ["worktree_progress", "worktree_result"]

    def test_discard_does_not_broadcast_progress(self) -> None:
        """Discard action does not broadcast worktree_progress."""
        self._git("checkout", "-b", "kiss/no-progress-test")
        self._git("checkout", "main")

        state = _register_wt_state(
            "0", agent=ChatSorcarAgent("Sorcar"),
        )
        _set_agent_wt(state.agent, self.repo, "kiss/no-progress-test", "main")

        self.server._handle_command({"type": "worktreeAction", "action": "discard", "tabId": "0"})
        progress_events = [e for e in self.events if e["type"] == "worktree_progress"]
        assert len(progress_events) == 0


class TestMergeGuard(unittest.TestCase):
    """The per-tab ``is_merging`` flag guards task starts on that tab."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.server = AgentServer()
        self.server.work_dir = self.tmpdir
        self.events: list[dict] = []

        def capture_broadcast(event: dict) -> None:
            self.events.append(event)

        self.server.printer.broadcast = capture_broadcast  # type: ignore[assignment]

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_merging_blocks_same_tab(self) -> None:
        """Cannot start a task on the same tab that has a merge in progress."""
        _register_wt_state("5", is_merging=True)
        self.server._run_task_inner({"prompt": "test", "model": "", "tabId": "5"})
        errors = [e for e in self.events if e["type"] == "error"]
        assert any("merge is in progress" in e["text"] for e in errors)

    def _local_model(self) -> tuple[str, Path, list[dict[str, Any]]]:
        """Register a ``MY_MODELS`` entry served by a stand-in endpoint answering ``finish``.

        Returns the model name, the isolated scratch repository and the
        list the endpoint records every request it receives into.
        """
        home = IsolatedKissHome("kiss-merge-guard-")
        self.addCleanup(home.cleanup)
        home.write_config()
        self.addCleanup(
            restore_env, "KISS_DISABLE_TASK_CLASSIFIER",
            os.environ.get("KISS_DISABLE_TASK_CLASSIFIER"),
        )
        os.environ["KISS_DISABLE_TASK_CLASSIFIER"] = "1"
        self.addCleanup(setattr, model_info, "USER_MY_MODELS_PATH", model_info.USER_MY_MODELS_PATH)
        model_info.USER_MY_MODELS_PATH = home.kiss_home / "MY_MODELS.json"
        requests: list[dict[str, Any]] = []

        def respond(request: dict[str, Any]) -> dict[str, Any]:
            requests.append(request)
            return finish_response("<p>OK</p>")

        endpoint = StandInModelServer(respond)
        self.addCleanup(endpoint.stop)
        name = "merge-guard-local-model"
        assert model_info.save_custom_model(
            name, endpoint=endpoint.url, api_key="kiss-test-key",
        ) is None
        self.addCleanup(model_info.delete_custom_model, name)
        return name, home.repo, requests

    def test_merging_does_not_block_other_tabs(self) -> None:
        """A merge on one tab does not block tasks on other tabs.

        The admitted task runs at a local stand-in endpoint that answers
        ``finish`` at once, so no live account is needed.
        """
        model, repo, requests = self._local_model()
        _register_wt_state("5", is_merging=True)
        self.events.clear()
        self.server._run_task_inner({
            "prompt": "merge guard other tab", "model": model, "tabId": "99",
            "workDir": str(repo), "useWorktree": False, "useWebTools": False,
        })
        assert [r.get("model") for r in requests] == [model], requests
        errors = [e for e in self.events if e["type"] == "error"]
        assert not any(
            "merge is in progress" in e.get("text", "") for e in errors
        )
        # The task must actually have been admitted and run to completion
        # on tab 99: a failed result (e.g. "No model available") is
        # emitted before the merge guard and would pass the check above.
        done = [
            e for e in self.events
            if e["type"] == "task_done" and e.get("tabId") == "99"
        ]
        assert done and done[-1].get("success") is True, self.events


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="a read-only .git directory needs POSIX permissions and a non-root user",
)
class TestWorktreeActionExceptionHandling(_RepoServerCase):
    """Regression: worktree actions must always broadcast worktree_result,
    even when the action raises an exception.

    Root cause: _handle_worktree_action was called without try/except in
    _handle_command, so an exception from the merge or discard would
    prevent the worktree_result broadcast, causing the chat page to hang
    for the 120s timeout.

    The pending worktree here is real, and the repository's ``.git``
    directory is read-only, so the action raises
    ``GitDirUnwritableError`` when it takes the repository's reclaim
    lock: the raise reaches the catch of ``_cmd_worktree_action``.
    """

    def _act_on_readonly_git(self, action: str) -> list[dict]:
        """Run *action* on a pending worktree of a repository whose ``.git`` is read-only."""
        branch = f"kiss/exc-{action}"
        self._git("branch", branch)
        state = _register_wt_state("0", agent=ChatSorcarAgent("Sorcar"))
        _set_agent_wt(state.agent, self.repo, branch, "main")
        git_dir = self.repo / ".git"
        git_dir.chmod(0o555)
        try:
            self.server._handle_command({"type": "worktreeAction", "action": action, "tabId": "0"})
        finally:
            git_dir.chmod(0o755)
        return [e for e in self.events if e["type"] == "worktree_result"]

    def test_merge_exception_still_broadcasts_result(self) -> None:
        """worktree_result is broadcast even when merge raises."""
        results = self._act_on_readonly_git("merge")
        assert len(results) == 1
        assert results[0]["success"] is False
        assert "cannot create the repository lock" in results[0]["message"]

    def test_discard_exception_still_broadcasts_result(self) -> None:
        """worktree_result is broadcast even when discard raises."""
        results = self._act_on_readonly_git("discard")
        assert len(results) == 1
        assert results[0]["success"] is False
        assert "cannot create the repository lock" in results[0]["message"]


if __name__ == "__main__":
    unittest.main()
