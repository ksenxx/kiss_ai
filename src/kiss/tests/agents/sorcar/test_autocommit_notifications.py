# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the auto-commit lifecycle notifications.

When the agent's ``commit_and_merge`` tool commits the worktree, the
chat page should receive two ``notification`` toasts:

* ``"Generating commit message"`` immediately before the (typically
  slow) LLM call that generates the commit message — so the user
  sees that something is happening during the wait.
* ``"Committed <subject>"`` immediately after the commit lands in
  git, where ``<subject>`` is the first non-empty line of the
  committed message — so the user sees the LLM-generated subject
  the moment the commit is created.

These tests drive the real
:meth:`~kiss.agents.sorcar.sorcar_agent.SorcarAgent._commit_worktree`
path against on-disk git repositories with the real web printer, observing
notification broadcasts without replacing its methods.  The commit-message
helper runs unmodified too: its model call goes to a loopback Anthropic
endpoint that either answers a scripted message or refuses every
connection, which sends the helper through its ``except Exception``
fallback.

The "generating" notification must arrive BEFORE the commit lands;
the "committed" notification must arrive AFTER.  Both invariants
are asserted via ``git rev-parse HEAD`` snapshots taken from inside
the nonholding broadcast-entry observer.
"""

from __future__ import annotations

import json
import socket
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktree, GitWorktreeOps
from kiss.agents.sorcar.sorcar_agent import auto_commit_changes
from kiss.core import config as config_module
from kiss.core.print_to_console import ConsolePrinter
from kiss.server.web_server import WebPrinter
from kiss.tests.agents.sorcar.conftest import git, make_repo
from kiss.tests.conftest import seed_worktree
from kiss.tests.core.models.anthropic_sse_harness import (
    ScriptedAnthropicServer,
    text_message_stream,
)
from kiss.tests.server.pause import Pause


def _head_sha(repo: Path) -> str:
    """Return HEAD's SHA in *repo*."""
    return git(repo, "rev-parse", "HEAD").strip()


def _head_message(repo: Path) -> str:
    """Return HEAD's full commit message in *repo*."""
    return git(repo, "log", "-1", "--format=%B", "HEAD").rstrip()


def _route_commit_model(patch: pytest.MonkeyPatch, base_url: str) -> None:
    """Send the model call of the real commit-message generator to *base_url*.

    An Anthropic key makes the generator's fast model Anthropic's, whose
    client reads its endpoint from ``ANTHROPIC_BASE_URL``.

    Args:
        patch: The patcher that restores the key and the variable.
        base_url: The root URL of the endpoint to call.
    """
    patch.setattr(config_module.DEFAULT_CONFIG, "ANTHROPIC_API_KEY", "sk-test")
    patch.setenv("ANTHROPIC_BASE_URL", base_url)


class _LLMUnavailable:
    """Run the real commit-message generator against a model endpoint that is down.

    The endpoint is a loopback port that is bound but never listens, so
    every connection is refused: the real ``KISSAgent.run`` raises and
    ``generate_commit_message_from_diff`` returns its fallback subject.
    The port and the routing are released on exit.
    """

    def __enter__(self) -> _LLMUnavailable:
        """Hold the refusing port and route the generator to it."""
        self._held = socket.socket()
        self._held.bind(("127.0.0.1", 0))
        self._patch = pytest.MonkeyPatch()
        _route_commit_model(self._patch, f"http://127.0.0.1:{self._held.getsockname()[1]}")
        return self

    def __exit__(self, *_exc: object) -> None:
        """Restore the routing and free the port."""
        self._patch.undo()
        self._held.close()


@contextmanager
def _commit_model_replying(text: str) -> Iterator[ScriptedAnthropicServer]:
    """Serve the real commit-message generator from a loopback Anthropic endpoint.

    Args:
        text: The commit message the endpoint answers every request with.

    Yields:
        The server, whose ``requests`` hold what the generator sent.
    """
    with (
        ScriptedAnthropicServer(text_message_stream(text)) as server,
        pytest.MonkeyPatch.context() as patch,
    ):
        _route_commit_model(patch, server.base_url)
        yield server


@contextmanager
def _notification_events(
    agent: ChatSorcarAgent, repo: Path,
) -> Iterator[list[tuple[dict[str, Any], str]]]:
    """Observe the real printer, scoped to this agent, without replacing its methods."""
    printer = WebPrinter()
    agent.printer = printer
    events: list[tuple[dict[str, Any], str]] = []

    def observe(frame: dict[str, Any]) -> bool:
        if frame["self"] is printer:
            event = frame["event"]
            if event.get("type") == "notification":
                events.append((dict(event), _head_sha(repo)))
        return False

    with Pause(WebPrinter.broadcast.__code__, observe):
        yield events


def _setup_worktree_agent(tmp: Path, branch_slug: str) -> tuple[
    ChatSorcarAgent, Path, Path
]:
    """Build a real on-disk worktree backed by a ``ChatSorcarAgent``.

    Returns ``(agent, repo, wt_dir)``.  The agent's ``_wt`` is
    populated so ``_commit_worktree`` can run end-to-end.
    """
    repo = make_repo(tmp / "repo")
    branch = f"kiss/wt-test-{branch_slug}"
    slug = branch.replace("/", "_")
    wt_dir = repo / ".kiss-worktrees" / slug
    assert GitWorktreeOps.create(repo, branch, wt_dir)

    agent = ChatSorcarAgent("test")
    seed_worktree(agent, GitWorktree(
        repo_root=repo,
        branch=branch,
        original_branch="main",
        wt_dir=wt_dir,
        baseline_commit=None,
    ))
    agent._tab_id = "tab-xyz"
    return agent, repo, wt_dir


class TestAutoCommitChangesNotifyFn:
    """``auto_commit_changes`` invokes ``notify_fn`` at the two
    documented life-cycle points and never raises when the hook does.
    """

    def test_generating_fires_before_commit_and_committed_after(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            repo = make_repo(tmp / "repo")
            head_before = _head_sha(repo)
            (repo / "f.txt").write_text("hi\n")

            calls: list[tuple[str, str, str]] = []

            def notify(stage: str, subject: str) -> None:
                calls.append((stage, subject, _head_sha(repo)))

            created = auto_commit_changes(
                repo,
                user_prompt="add f.txt",
                message_fn=lambda d, p, r: "feat: add f.txt\n\ndetails",
                notify_fn=notify,
            )

            assert created is True
            assert [c[0] for c in calls] == ["generating", "committed"]
            assert calls[0][2] == head_before
            assert calls[1][1] == "feat: add f.txt"
            head_after = _head_sha(repo)
            assert calls[1][2] == head_after
            assert head_after != head_before

    def test_no_commit_skips_message_fn_and_notifications(self) -> None:
        """Bug 1 (gpt-5.5 review): when nothing is staged, do NOT fire
        the misleading "Generating commit message" toast and do NOT
        invoke the (slow, token-costing) ``message_fn``.  The whole
        auto-commit short-circuits silently.
        """
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            repo = make_repo(tmp / "repo")
            head_before = _head_sha(repo)

            calls: list[tuple[str, str]] = []

            def notify(stage: str, subject: str) -> None:
                calls.append((stage, subject))

            msg_fn_called = []

            def message_fn(
                _d: Path, _p: str | None, _r: str | None = None,
            ) -> str:
                msg_fn_called.append(True)
                return "feat: noop"

            created = auto_commit_changes(
                repo,
                user_prompt=None,
                message_fn=message_fn,
                notify_fn=notify,
            )

            assert created is False
            assert calls == []
            assert msg_fn_called == []
            assert _head_sha(repo) == head_before

    def test_notify_fn_none_does_not_break_flow(self) -> None:
        """Callers may pass no ``notify_fn``
        — the commit must still happen."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            repo = make_repo(tmp / "repo")
            (repo / "f.txt").write_text("hello\n")

            created = auto_commit_changes(
                repo,
                user_prompt=None,
                message_fn=lambda d, p, r: "feat: hello",
            )

            assert created is True
            assert _head_message(repo) == "feat: hello"

    def test_notify_fn_exception_is_swallowed(self) -> None:
        """A buggy UI hook must not block or rollback the commit."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            repo = make_repo(tmp / "repo")
            (repo / "f.txt").write_text("hi\n")

            def notify(_stage: str, _subject: str) -> None:
                raise RuntimeError("buggy UI hook")

            created = auto_commit_changes(
                repo,
                user_prompt=None,
                message_fn=lambda d, p, r: "feat: ok",
                notify_fn=notify,
            )

            assert created is True
            assert _head_message(repo) == "feat: ok"

    def test_committed_subject_is_first_nonempty_line(self) -> None:
        """The "committed" toast carries only the subject line of the
        multi-line commit message — not the body."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            repo = make_repo(tmp / "repo")
            (repo / "f.txt").write_text("hi\n")

            calls: list[tuple[str, str]] = []

            def notify(stage: str, subject: str) -> None:
                calls.append((stage, subject))

            message = "\n\nfeat: real subject\n\nbody line 1\nbody line 2\n"
            created = auto_commit_changes(
                repo,
                user_prompt=None,
                message_fn=lambda d, p, r: message,
                notify_fn=notify,
            )

            assert created is True
            committed = [s for stage, s in calls if stage == "committed"]
            assert committed == ["feat: real subject"]

    def test_empty_tree_does_not_invoke_message_fn(self) -> None:
        """Bug 1 (gpt-5.5 review): an empty tree must short-circuit
        BEFORE the (slow, token-costing) ``message_fn`` call.  Otherwise
        we burn LLM tokens on a commit that will never happen and the
        user sees a misleading "Generating commit message" toast.
        """
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            repo = make_repo(tmp / "repo")

            invocations: list[str] = []

            def message_fn(
                _d: Path, _p: str | None, _r: str | None = None,
            ) -> str:
                invocations.append("called")
                return "feat: should not happen"

            created = auto_commit_changes(
                repo,
                user_prompt=None,
                message_fn=message_fn,
            )

            assert created is False
            assert invocations == []


class TestWorktreeCommitBroadcasts:
    """``ChatSorcarAgent._commit_worktree`` routes the two
    life-cycle notifications through ``self.printer.broadcast`` with
    the payload shape the chat page expects.
    """

    def test_worktree_emits_generating_then_committed_with_tab_id(
        self,
    ) -> None:
        """The two toasts frame the commit and the second carries the model's subject.

        The real generator asks its model once, about this worktree's
        diff, and the subject the model answers is both the first line of
        the commit and the text of the "Committed" toast.
        """
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            agent, repo, wt_dir = _setup_worktree_agent(tmp, "notif-happy")
            head_before = _head_sha(wt_dir)
            (wt_dir / "new.txt").write_text("hello world\n")

            with (
                _notification_events(agent, wt_dir) as notifs,
                _commit_model_replying("feat: greet the world\n\n- add new.txt") as model,
            ):
                assert agent._commit_worktree(agent.worktrees[0]) is True
            assert len(notifs) == 2
            assert len(model.requests) == 1
            assert "new.txt" in json.dumps(model.requests[0]["messages"])

            gen_ev, gen_head = notifs[0]
            committed_ev, committed_head = notifs[1]

            for ev in (gen_ev, committed_ev):
                assert ev["type"] == "notification"
                assert ev["severity"] == "info"
                assert ev["tabId"] == "tab-xyz"
                assert isinstance(ev["id"], str) and ev["id"]
            assert gen_ev["id"] == committed_ev["id"]

            assert gen_ev["message"] == "Generating commit message"
            assert gen_head == head_before
            assert gen_ev.get("sticky") is True
            assert "sticky" not in committed_ev
            assert committed_ev["message"].startswith("Committed ")
            assert "new.txt" in git(wt_dir, "ls-files").split()
            head_after = _head_sha(wt_dir)
            assert committed_head == head_after
            assert head_after != head_before
            subject = _head_message(wt_dir).splitlines()[0].strip()
            assert subject == "feat: greet the world"
            assert committed_ev["message"] == f"Committed {subject}"

    def test_worktree_no_printer_does_not_crash(self) -> None:
        """When no printer is attached (e.g. ``--no-printer`` CLI
        invocations) the auto-commit must still succeed and silently
        skip the broadcasts."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            agent, _repo, wt_dir = _setup_worktree_agent(tmp, "notif-noprn")
            (wt_dir / "new.txt").write_text("hi\n")
            agent.printer = None  # type: ignore[assignment]

            with _LLMUnavailable():
                assert agent._commit_worktree(agent.worktrees[0]) is True

            assert _head_message(wt_dir).startswith(
                "kiss: auto-commit agent work"
            )

    def test_worktree_printer_without_broadcast_does_not_crash(self) -> None:
        """A printer object that lacks ``broadcast`` (e.g. plain
        terminal printer) must not raise."""
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            agent, _repo, wt_dir = _setup_worktree_agent(tmp, "notif-nobcast")
            (wt_dir / "new.txt").write_text("hi\n")

            agent.printer = ConsolePrinter()

            with _LLMUnavailable():
                assert agent._commit_worktree(agent.worktrees[0]) is True

    def test_worktree_generating_and_committed_share_id(self) -> None:
        """Bug 2 (gpt-5.5 review): the "generating" and "committed"
        toast events must share the same notification id so
        ``media/main.js`` updates the existing toast in place instead of
        stacking two notifications.  Otherwise the misleading
        "Generating commit message" lingers next to the new
        "Committed <subject>" toast until its own auto-dismiss timer.
        """
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            agent, _repo, wt_dir = _setup_worktree_agent(tmp, "notif-sameid")
            (wt_dir / "new.txt").write_text("hi\n")

            with _notification_events(agent, wt_dir) as notifs, _LLMUnavailable():
                assert agent._commit_worktree(agent.worktrees[0]) is True
            assert len(notifs) == 2
            assert notifs[0][0]["id"] == notifs[1][0]["id"]
            assert notifs[0][0]["message"] == "Generating commit message"
            assert notifs[1][0]["message"].startswith("Committed ")

    def test_worktree_no_commit_does_not_call_llm(self) -> None:
        """Bug 1 (gpt-5.5 review) — worktree integration check: when
        nothing is staged the worktree path must NOT invoke the
        LLM-backed commit-message generator (it costs tokens for
        nothing), must NOT broadcast the "Generating commit message"
        toast (it would never resolve to a "Committed" one) and must
        leave HEAD alone.  A dirty worktree is the positive control:
        the observer sees entry to the unmodified production function there.
        """
        import kiss.agents.sorcar.sorcar_agent as sa

        calls: list[Path] = []

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            agent, _repo, wt_dir = _setup_worktree_agent(tmp, "notif-llmskip")
            head_before = _head_sha(wt_dir)

            with _notification_events(agent, wt_dir) as notifs:
                assert agent._commit_worktree(agent.worktrees[0]) is False
            assert notifs == []

            def observe(frame: dict[str, Any]) -> bool:
                if frame.get("bill_to") is agent and frame["commit_dir"] == wt_dir:
                    calls.append(frame["commit_dir"])
                return False

            with Pause(sa._generate_commit_message.__code__, observe), _LLMUnavailable():
                assert agent._commit_worktree(agent.worktrees[0]) is False
                assert calls == []
                assert _head_sha(wt_dir) == head_before

                (wt_dir / "new.txt").write_text("hi\n")
                assert agent._commit_worktree(agent.worktrees[0]) is True
            assert calls == [wt_dir]
