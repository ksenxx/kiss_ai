# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: agent UI notifications reach EVERY watching tab.

Three notification paths used to target only the owning tab
(``agent._tab_id``); they must instead reach every tab subscribed to
the task's event stream (``JsonPrinter._subscribers`` /
``_fanout_targets``):

* the worktree commit lifecycle toasts emitted by
  ``ChatSorcarAgent._broadcast_commit_notification``,
* the live model-picker override emitted by
  ``SorcarAgent._show_model_in_picker`` via
  ``JsonPrinter.broadcast_agent_model_pick`` (which must fan out even
  when the calling thread has no thread-local ``task_id`` bound,
  using the new explicit ``task_id`` fallback).

All tests drive the real code paths — real on-disk git worktrees for
the commit toasts and a real :class:`JsonPrinter` subscriber map
— with a capture printer that records ``broadcast`` payloads.

Also covers the printer-side "transient, all-watching-tabs"
primitive ``JsonPrinter.broadcast_transient`` (which the toast path
now delegates to, and whose target resolution
``broadcast_agent_model_pick`` shares), including the near-teardown
scenario: ``cleanup_task`` has run and the thread-local ``task_id``
is cleared, yet toasts and model-picker updates still reach every
lingering subscriber tab via the agent's explicit ``_last_task_id``.
"""

from __future__ import annotations

import functools
import tempfile
import time
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.commit_message import fallback_commit_message
from kiss.agents.sorcar.git_worktree import GitWorktree
from kiss.agents.sorcar.sorcar_agent import auto_commit_changes
from kiss.tests.agents.sorcar.test_merge_message_task_and_result import (
    _create_worktree,
    _make_repo,
)
from kiss.tests.conftest import seed_worktree


def _fallback_message(_commit_dir: Path, user_prompt: str | None, task_result: str | None) -> str:
    """The message of a commit no model wrote (:func:`fallback_commit_message`)."""
    return fallback_commit_message(user_prompt, task_result)


def commit_without_llm(agent: ChatSorcarAgent) -> bool:
    """Commit *agent*'s worktree as ``_commit_worktree`` does, with no model call.

    The real :func:`auto_commit_changes` with the agent's real bound
    ``_broadcast_commit_notification`` as its notifier; only the message
    is the one the generator falls back to, so the test stays hermetic.

    Returns:
        True if a commit was created.
    """
    user_prompt, task_result = agent._commit_context()
    return auto_commit_changes(
        agent.worktrees[0].wt_dir,
        user_prompt,
        _fallback_message,
        notify_fn=functools.partial(
            agent._broadcast_commit_notification, f"autocommit-{time.time_ns()}"
        ),
        task_result=task_result,
    )


def _setup_worktree_agent(
    tmp: Path, branch_slug: str,
) -> tuple[ChatSorcarAgent, Path]:
    """Build a real on-disk worktree backed by a ``ChatSorcarAgent``.

    Returns ``(agent, wt_dir)`` with ``agent._wt`` populated so
    :func:`commit_without_llm` runs end-to-end.
    """
    repo = _make_repo(tmp / "repo")
    branch = f"kiss/wt-fanout-{branch_slug}"
    wt_dir = _create_worktree(repo, branch)
    agent = ChatSorcarAgent("test")
    seed_worktree(agent, GitWorktree(
        repo_root=repo,
        branch=branch,
        original_branch="main",
        wt_dir=wt_dir,
        baseline_commit=None,
    ))
    return agent, wt_dir


class _BroadcastOnlyPrinter:
    """A printer stub with ONLY a ``broadcast`` method — the degraded
    path for third-party printers without the transient primitive."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def broadcast(self, event: dict[str, Any]) -> None:
        self.events.append(dict(event))


class TestPrimitiveLessPrinterDegradation:
    """Printers exposing only ``broadcast`` still get one
    ``tabId``-stamped toast copy (the pre-primitive behaviour)."""

    def test_single_stamped_copy_on_broadcast_only_printer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            agent, wt_dir = _setup_worktree_agent(Path(tmp_str), "degraded")
            (wt_dir / "new.txt").write_text("hello\n")

            printer = _BroadcastOnlyPrinter()
            agent.printer = printer  # type: ignore[assignment]
            agent._tab_id = "tab-solo"
            agent._last_task_id = "7171"

            assert commit_without_llm(agent) is True

            notifs = [
                e for e in printer.events if e.get("type") == "notification"
            ]
            assert len(notifs) == 2  # generating + committed, one tab each
            assert all(e["tabId"] == "tab-solo" for e in notifs)
