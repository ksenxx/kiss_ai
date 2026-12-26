# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for the manual "Git Commit" of the main tree.

:meth:`_MergeFlowMixin._commit_main_tree` stages everything, generates
a commit message and commits to the current branch, reporting a
``notification`` while the message is generated and the result
through ``autocommit_done``.  The old ``autocommit_prompt`` event and
the ``mergeAction`` command no longer exist; ``autocommitAction`` is
the settings panel's manual "Git Commit" command and runs
``_commit_main_tree`` directly (see
``test_settings_git_commit_button.py``).

These tests drive :class:`AgentServer` with real ``git`` state and a
real (capturing) printer — no mocks, no test doubles.  The real
commit-message generator runs with every provider hidden
(:class:`OfflineFastModel`), so it takes its documented fallback
subject without leaving the machine.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from kiss.agents.sorcar.commit_message import FALLBACK_SUBJECT
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.conftest import wait_for
from kiss.tests.server.conftest import init_repo, run_git
from kiss.tests.server.parallel_agent_harness import CapturePrinter, OfflineFastModel


class _ServerHarness(unittest.TestCase):
    """Shared setUp/tearDown — real git repo + event capture."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        init_repo(self.tmpdir)
        self.enterContext(OfflineFastModel())
        self.printer = CapturePrinter()
        self.server = AgentServer(self.printer)
        self.server.work_dir = self.tmpdir
        self.addCleanup(agent_state.agent_states.clear)

    def _types(self) -> list[str]:
        with self.printer._capture_lock:
            return [e["type"] for e in self.printer.captured]

    def _event(self, type_: str) -> dict:
        events = self.printer.events_of_type(type_)
        if not events:
            raise AssertionError(f"No event of type {type_!r}: {self._types()}")
        return events[0]


class TestAutocommitChanges(_ServerHarness):
    """``_commit_main_tree`` stages everything (including untracked),
    generates a commit message, and commits to the current branch."""

    def test_commit_stages_and_commits_tracked_and_untracked(self) -> None:
        Path(self.tmpdir, "seed.txt").write_text("updated seed\n")
        Path(self.tmpdir, "new.txt").write_text("brand new\n")

        before = run_git(self.tmpdir, "rev-parse", "HEAD").stdout.strip()
        self.server._commit_main_tree("t1")
        after = run_git(self.tmpdir, "rev-parse", "HEAD").stdout.strip()

        assert before != after
        status = run_git(self.tmpdir, "status", "--porcelain").stdout.strip()
        assert status == ""
        log = run_git(self.tmpdir, "log", "-1", "--pretty=%s").stdout.strip()
        assert log == FALLBACK_SUBJECT
        show = run_git(
            self.tmpdir, "show", "--name-only", "--pretty=", "HEAD",
        ).stdout
        assert "seed.txt" in show
        assert "new.txt" in show

        evt = self._event("autocommit_done")
        assert evt["success"] is True
        assert evt["committed"] is True
        assert evt["tabId"] == "t1"

    def test_progress_notification_precedes_done(self) -> None:
        """The chat page shows a progress toast before the result."""
        Path(self.tmpdir, "seed.txt").write_text("progress\n")

        self.server._commit_main_tree("t1")

        types = self._types()
        assert "notification" in types
        assert types.index("notification") < types.index("autocommit_done")
        assert self._event("notification")["tabId"] == "t1"

    def test_commit_with_only_untracked(self) -> None:
        """Commit handles the case with only untracked files."""
        Path(self.tmpdir, "only_new.txt").write_text("hi\n")

        self.server._commit_main_tree("t1")

        status = run_git(self.tmpdir, "status", "--porcelain").stdout.strip()
        assert status == ""
        show = run_git(
            self.tmpdir, "show", "--name-only", "--pretty=", "HEAD",
        ).stdout
        assert "only_new.txt" in show
        evt = self._event("autocommit_done")
        assert evt["success"] is True
        assert evt["committed"] is True

    def test_commit_when_nothing_to_commit(self) -> None:
        """If there's nothing to commit (race), broadcast success with
        ``committed: False`` instead of failing."""
        before = run_git(self.tmpdir, "rev-parse", "HEAD").stdout.strip()

        self.server._commit_main_tree("t1")

        after = run_git(self.tmpdir, "rev-parse", "HEAD").stdout.strip()
        assert before == after
        evt = self._event("autocommit_done")
        assert evt["success"] is True
        assert evt["committed"] is False

    def test_commit_in_non_git_dir_reports_failure(self) -> None:
        non_git = tempfile.mkdtemp()
        try:
            self.server.work_dir = non_git
            self.server._commit_main_tree("t1")
            evt = self._event("autocommit_done")
            assert evt["success"] is False
            assert evt["committed"] is False
        finally:
            shutil.rmtree(non_git, ignore_errors=True)

    def test_explicit_work_dir_preferred_over_server_work_dir(self) -> None:
        """The ``work_dir`` keyword wins over the daemon-wide folder."""
        non_git = tempfile.mkdtemp()
        try:
            self.server.work_dir = non_git
            Path(self.tmpdir, "seed.txt").write_text("via keyword\n")
            self.server._commit_main_tree("t1", work_dir=self.tmpdir)
            evt = self._event("autocommit_done")
            assert evt["success"] is True
            assert evt["committed"] is True
            status = run_git(
                self.tmpdir, "status", "--porcelain",
            ).stdout.strip()
            assert status == ""
        finally:
            shutil.rmtree(non_git, ignore_errors=True)


class TestRemovedCommandsAreUnknown(_ServerHarness):
    """The retired review commands are plain unknown commands now."""

    def test_autocommit_action_is_known_again(self) -> None:
        """``autocommitAction`` is live again (the settings panel's
        manual "Git Commit" button) and must not be rejected as an
        unknown command."""
        before = run_git(self.tmpdir, "rev-parse", "HEAD").stdout.strip()
        self.server._handle_command(
            {"type": "autocommitAction", "tabId": "t1",
             "workDir": self.tmpdir},
        )
        assert wait_for(lambda: bool(self.printer.events_of_type("autocommit_done")), 30.0)
        assert "error" not in self._types(), self.printer.captured
        evt = self._event("autocommit_done")
        assert evt["success"] is True
        assert evt["committed"] is False
        assert evt["message"] == "Nothing to commit."
        after = run_git(self.tmpdir, "rev-parse", "HEAD").stdout.strip()
        assert before == after, "a clean tree must not gain a commit"

    def test_merge_action_is_unknown(self) -> None:
        self.server._handle_command(
            {"type": "mergeAction", "action": "all-done", "tabId": "t1"},
        )
        evt = self._event("error")
        assert "Unknown command" in evt["text"]

    def test_unknown_cmd_still_rejected(self) -> None:
        """Safety check: other unknown command types still broadcast
        the generic unknown-command error."""
        self.server._handle_command({"type": "nosuchcmd"})
        evt = self._event("error")
        assert "Unknown command" in evt["text"]


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
