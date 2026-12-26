# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the manual Git Commit button flow.

When the user presses the settings panel's Git Commit button, the
daemon runs ``_cmd_autocommit_action`` → ``_commit_main_tree``.  The
commit must:

- Generate the commit message from the staged diff ALONE: no
  ``User prompt:`` / ``Result:`` sections, even when the tab has a
  recorded last prompt and result summary.
- Report progress and outcome through toast ``notification`` events
  ("Auto-generating commit message…" first, then "Committed: <subject>"
  on success or the failure reason with ``severity: "error"``).
- Emit NO ``autocommit_progress`` transcript events, and mark its
  ``autocommit_done`` event ``manual: True`` so a SUCCESS adds no
  transcript text (the chat page suppresses it) while a FAILURE still
  shows its reason in the chat.

These tests drive the real ``AgentServer._cmd_autocommit_action``
against on-disk git repositories with no model provider reachable
(the harness of ``test_merge_autocommit_lifecycle.py``), so the commit
message is the generator's own offline fallback (no mocks).
"""

from __future__ import annotations

import contextlib
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.commit_message import FALLBACK_SUBJECT
from kiss.server import agent_state
from kiss.tests.conftest import nproc_limit_lowered_to_one, thread_start_can_be_starved
from kiss.tests.persistence_helpers import (
    drain_leftover_workers,
    keep_leftover_worker,
    retire_when_drained,
)
from kiss.tests.server.conftest import run_git
from kiss.tests.server.test_merge_autocommit_lifecycle import ManualCommitHarness


class _CommandHarness(ManualCommitHarness):
    """The shared harness, pressing the button through the daemon command."""

    def setUp(self) -> None:
        super().setUp()
        # Runs before the offline model is left and the folders go: a
        # press still running (a failed or timed-out test) ends first.
        self.addCleanup(self._drain_presses)

    def _presses_ended(self) -> bool:
        with self.server._state_lock:
            return not self.server._autocommit_tabs

    def _press_in_flight(self) -> bool:
        return not self._presses_ended()

    def _wait_for_presses(self, timeout: float = 30.0) -> None:
        """Wait until every Git Commit press of this test's daemon has ended."""
        deadline = time.monotonic() + timeout
        while not self._presses_ended():
            if time.monotonic() > deadline:
                raise AssertionError(f"a Git Commit press did not end within {timeout} s")
            time.sleep(0.02)

    def _drain_presses(self, timeout: float = 30.0) -> None:
        """Wait for the presses; one that outlives the wait defers the harness's restores.

        The press itself is kept as a leftover worker (an unstarted
        thread whose pending start is the press in flight: no thread has
        to start, which may fail), so the offline model and the folders
        (restored through ``retire_when_drained``) stay until it has ended.
        """
        try:
            self._wait_for_presses(timeout)
        except AssertionError:
            press = threading.Thread(name="manual-commit-press")
            keep_leftover_worker(press, self._press_in_flight)
            raise

    def _register_tab_with_history(self, tab_id: str) -> None:
        """Register a tab whose agent state carries a prompt, for this test only."""
        state = agent_state.AgentState(
            f"task-{tab_id}", tab_id=tab_id, server_owned=True,
        )
        state.last_user_prompt = "please update the readme"
        agent_state.register(state)
        self.addCleanup(agent_state.unregister, state.task_id, state)

    def _manual_commit(self, tab_id: str, work_dir: str) -> dict[str, Any]:
        """Press the Git Commit button; return its autocommit_done once the press ended."""
        self.server._cmd_autocommit_action({
            "tabId": tab_id, "workDir": work_dir,
        })
        self._wait_for_presses()
        for e in list(self.events):
            if e.get("type") == "autocommit_done":
                return e
        raise AssertionError(
            f"No autocommit_done event: {[e.get('type') for e in self.events]}"
        )

    def _notifications(self) -> list[dict[str, Any]]:
        return [e for e in self.events if e.get("type") == "notification"]


class TestManualCommitMessageIsDiffOnly(_CommandHarness):
    """Manual commit: message from the diff, no prompt/result sections."""

    def test_no_user_prompt_or_result_in_message(self) -> None:
        """The tab's recorded prompt stays out of the message git log shows."""
        tab_id = "tab-manual-1"
        self._register_tab_with_history(tab_id)
        Path(self.repo, "README.md").write_text("# Hello\n\nEdited\n")

        done = self._manual_commit(tab_id, self.repo)

        assert done["success"] is True
        assert done["committed"] is True
        assert done["manual"] is True
        assert done["tabId"] == tab_id

        show = run_git(self.repo, "show", "--name-only", "--pretty=", "HEAD").stdout
        assert show.split() == ["README.md"]
        body = run_git(self.repo, "log", "-1", "--pretty=%B").stdout
        assert "User prompt:" not in body
        assert "Result:" not in body
        assert "please update the readme" not in body
        assert body.strip() == FALLBACK_SUBJECT

    def test_notifications_replace_transcript_text(self) -> None:
        """Generating + committed toasts, no transcript progress events."""
        tab_id = "tab-manual-2"
        Path(self.repo, "README.md").write_text("# Hello\n\nEdited again\n")

        done = self._manual_commit(tab_id, self.repo)

        types = [e.get("type") for e in self.events]
        assert "autocommit_progress" not in types, types

        notes = self._notifications()
        assert len(notes) == 2, notes
        generating, committed = notes
        assert generating["message"] == "Auto-generating commit message…"
        assert generating["severity"] == "info"
        assert generating["tabId"] == tab_id
        assert committed["message"] == f"Committed: {FALLBACK_SUBJECT}"
        assert committed["severity"] == "info"
        # Same stable id so the outcome toast replaces the generating
        # toast in place instead of stacking a second one.
        assert generating["id"] == committed["id"] == f"manual-commit:{tab_id}"
        # The generating toast must precede the terminal event.
        assert self.events.index(generating) < self.events.index(done)

    def test_nothing_to_commit_is_a_silent_success_toast(self) -> None:
        """A clean tree yields an info toast and a silent manual done."""
        tab_id = "tab-manual-3"

        done = self._manual_commit(tab_id, self.repo)

        assert done["success"] is True
        assert done["committed"] is False
        assert done["manual"] is True
        notes = self._notifications()
        assert len(notes) == 1, notes
        assert notes[0]["message"] == "Nothing to commit."
        assert notes[0]["severity"] == "info"


class TestManualCommitFailure(_CommandHarness):
    """Manual commit failures toast an error AND stay in the chat."""

    def test_non_git_folder_fails_with_error_toast(self) -> None:
        """A non-git workDir reports failure via an error notification."""
        done = self._manual_commit("tab-manual-fail", self.nongit)

        assert done["success"] is False
        assert done["committed"] is False
        # A failed manual commit is NOT silent: the chat page renders the
        # reason of any non-successful manual event in the chat, so the
        # event must still carry the reason alongside the manual flag.
        assert done["manual"] is True
        assert done["message"] == "Not a git repository."
        notes = self._notifications()
        assert len(notes) == 1, notes
        assert notes[0]["severity"] == "error"
        assert notes[0]["message"] == "Not a git repository."

    def test_commit_hook_failure_reports_reason(self) -> None:
        """A pre-commit hook rejection surfaces its ACTUAL output.

        The user must see WHY the commit failed — the hook's own
        message, not a generic "pre-commit hook?" guess.
        """
        tab_id = "tab-manual-hook"
        hooks = Path(self.repo, ".git", "hooks")
        hooks.mkdir(parents=True, exist_ok=True)
        hook = hooks / "pre-commit"
        hook.write_text(
            "#!/bin/sh\necho 'lint check failed: bad style' >&2\nexit 1\n"
        )
        hook.chmod(0o755)
        Path(self.repo, "README.md").write_text("# Hook fail\n")

        done = self._manual_commit(tab_id, self.repo)

        assert done["success"] is False
        assert done["manual"] is True
        assert done["message"] == (
            "git commit failed: lint check failed: bad style"
        )
        errors = [n for n in self._notifications() if n["severity"] == "error"]
        assert len(errors) == 1
        assert errors[0]["message"] == done["message"]

    def test_a_press_outliving_its_wait_defers_the_restores(self) -> None:
        """A press held in a real pre-commit hook keeps the harness's restores waiting."""
        release, entered = Path(self.nongit, "release"), Path(self.nongit, "entered")
        hook = Path(self.repo, ".git", "hooks", "pre-commit")
        hook.parent.mkdir(parents=True, exist_ok=True)
        hook.write_text(
            f"#!/bin/sh\n: > '{entered}'\nwhile [ ! -e '{release}' ]; do sleep 0.05; done\n",
        )
        hook.chmod(0o755)
        Path(self.repo, "README.md").write_text("# Held\n")
        # Under thread exhaustion where the host can make one: the guard starts no thread.
        # Asked before the press starts: the probe lowers the process limit for a moment,
        # and a press that spawns its git meanwhile fails to start it.
        starved = thread_start_can_be_starved()
        self.server._cmd_autocommit_action({"tabId": "tab-manual-held", "workDir": self.repo})
        restored: list[bool] = []
        try:
            deadline = time.monotonic() + 30
            while not entered.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert entered.exists(), "the press never reached its hook"
            with nproc_limit_lowered_to_one() if starved else contextlib.nullcontext():
                with self.assertRaises(AssertionError):
                    self._drain_presses(timeout=0.5)
            retire_when_drained(lambda: restored.append(True))
            assert restored == [], "restored while the press still runs"
        finally:
            release.touch()
        drain_leftover_workers(30.0)
        assert restored == [True]
        done = [e for e in self.events if e.get("type") == "autocommit_done"]
        assert done and done[-1]["committed"] is True, done


if __name__ == "__main__":
    unittest.main()
