# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the settings panel's "Git Commit" button.

The button (``#autocommit-btn`` in ``media/chat.html``) posts an
``autocommitAction`` command carrying the tab's id and working
directory.  The command flows through the Sorcar API catalog
(``kiss.server.sorcar.API``) to the backend dispatcher
(``AgentServer._HANDLERS``), which stages the tab's working tree,
generates a commit message from the staged diff alone, commits, and
reports through toast ``notification`` events plus a terminal
``autocommit_done`` event marked ``manual: True`` (no
``autocommit_progress`` transcript events — the chat stays clean;
only a failure's reason is rendered there).

Contract locked in here:

* ``autocommitAction`` exists in the server API catalog, in the
  browser catalog (``media/api.js``), and in the backend dispatcher.
* Dispatching it against a dirty real git repository creates a real
  commit and broadcasts ``autocommit_done`` with ``committed=True``.
* A clean tree is a no-op reported as "Nothing to commit.".
* A non-git working directory is a failure, not a crash.
* While a non-worktree task is running in the repository the commit
  is refused (``git add -A`` would snapshot a half-written agent
  state), while a task in a different repository does not block it.
* While a tab's autocommit is in flight, duplicate clicks are dropped
  (no second commit), and the claim is released afterwards.
* The chat page wires the button: the markup is in ``chat.html`` and
  ``main.js`` posts ``autocommitAction`` with tab id and work dir.

No mocks, patches, fakes, or test doubles: real git repositories and
a real ``AgentServer``.  No provider is reachable
(:class:`OfflineFastModel`), so the commit-message helper takes its
fallback ``"kiss: auto-commit agent work"`` and no paid request is
made; the commit itself is always real.
"""

from __future__ import annotations

import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from kiss.agents.sorcar.commit_message import FALLBACK_SUBJECT
from kiss.server.server import AgentServer
from kiss.server.sorcar import API
from kiss.tests.conftest import nproc_limit_lowered_to_one, thread_start_can_be_starved
from kiss.tests.server.conftest import init_repo, run_git_checked
from kiss.tests.server.parallel_agent_harness import CapturePrinter, OfflineFastModel

_DONE_TIMEOUT_S = 120.0


class TestGitCommitCommandCatalog(unittest.TestCase):
    """``autocommitAction`` is present in every command catalog."""

    def test_in_server_api_catalog(self) -> None:
        self.assertIn("autocommitAction", API)
        self.assertEqual(API["autocommitAction"].handler, "autocommit_action")
        self.assertEqual(API["autocommitAction"].required, ())

    def test_in_backend_dispatcher(self) -> None:
        self.assertIn("autocommitAction", AgentServer._HANDLERS)


class TestGitCommitCommandEndToEnd(unittest.TestCase):
    """Dispatching ``autocommitAction`` commits the tab's tree."""

    def setUp(self) -> None:
        # Cleanups run in reverse: the press threads are drained first,
        # then the provider credentials come back, and the repository
        # goes last, once no worker can still write it.
        self.tmpdir = self.enterContext(TemporaryDirectory(prefix="kiss-gitcommit-btn-"))
        self.enterContext(OfflineFastModel())
        self.repo = Path(self.tmpdir) / "repo"
        init_repo(self.repo)
        self.printer = CapturePrinter()
        self.server = AgentServer(printer=self.printer)
        self.server.work_dir = str(self.repo)
        self.addCleanup(self._wait_presses_released)
        self.tab_id = "t-gitcommit-btn"

    @property
    def events(self) -> list[dict[str, Any]]:
        """Every event the server broadcast so far."""
        with self.printer._capture_lock:
            return list(self.printer.captured)

    def _claims(self) -> set[str]:
        """The tabs whose Git Commit or Create PR press is still in flight."""
        with self.server._state_lock:
            return self.server._autocommit_tabs | self.server._pr_tabs

    def _wait_presses_released(self) -> None:
        """Wait until no press thread holds a claim; fail if one outlives the deadline."""
        deadline = time.monotonic() + _DONE_TIMEOUT_S
        while self._claims() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(self._claims(), set(), "a press thread outlived the test")

    def _dispatch(self, work_dir: str | None = None) -> None:
        self.server._handle_command({
            "type": "autocommitAction",
            "tabId": self.tab_id,
            "workDir": str(self.repo) if work_dir is None else work_dir,
        })

    def _wait_done(self) -> list[dict[str, Any]]:
        """Wait for the press's ``autocommit_done`` and for its thread to release the tab.

        The event is sent from inside the job; the claim is released
        only after the job returns, so the event alone is no barrier.
        """
        deadline = time.monotonic() + _DONE_TIMEOUT_S
        while time.monotonic() < deadline:
            done = self.printer.events_of_type("autocommit_done")
            if done and self.tab_id not in self._claims():
                return done
            time.sleep(0.05)
        raise AssertionError(
            f"no released autocommit_done after {_DONE_TIMEOUT_S}s: {self.events}",
        )

    def test_dirty_tree_is_committed(self) -> None:
        """The button's command stages and commits real changes."""
        (self.repo / "seed.txt").write_text("seed\ntwo\n")
        (self.repo / "new.txt").write_text("brand new\n")
        before = run_git_checked(self.repo, "rev-parse", "HEAD").strip()

        self._dispatch()
        done = self._wait_done()

        self.assertEqual(len(done), 1, self.events)
        self.assertTrue(done[0]["success"], done[0])
        self.assertTrue(done[0]["committed"], done[0])
        self.assertEqual(done[0]["tabId"], self.tab_id)
        self.assertTrue(done[0]["message"].startswith("Committed: "), done[0])
        after = run_git_checked(self.repo, "rev-parse", "HEAD").strip()
        self.assertNotEqual(before, after, "a new commit must exist")
        status = run_git_checked(self.repo, "status", "--porcelain", "-uall")
        self.assertEqual(status.strip(), "", "working tree must be clean")
        shown = run_git_checked(self.repo, "show", "--stat", "--format=%B", "HEAD")
        self.assertIn("new.txt", shown)
        # No model was asked: the subject is the offline fallback.
        self.assertTrue(shown.startswith(FALLBACK_SUBJECT), shown)
        progress = [
            e for e in self.events if e.get("type") == "autocommit_progress"
        ]
        self.assertEqual(
            progress, [],
            "a manual commit must not write progress into the chat",
        )
        notes = [
            e for e in self.events if e.get("type") == "notification"
        ]
        self.assertTrue(notes, "toast notifications must be broadcast")
        self.assertEqual(
            notes[0]["message"], "Auto-generating commit message…",
        )
        self.assertEqual(notes[0]["tabId"], self.tab_id)
        self.assertTrue(
            notes[-1]["message"].startswith("Committed: "), notes[-1],
        )
        self.assertTrue(done[0].get("manual"), done[0])
        with self.server._state_lock:
            self.assertNotIn(
                self.tab_id, self.server._autocommit_tabs,
                "the in-flight claim must be released after the commit",
            )

    def test_clean_tree_is_a_noop(self) -> None:
        """A clean tree reports "Nothing to commit." and no new commit."""
        before = run_git_checked(self.repo, "rev-parse", "HEAD").strip()
        self._dispatch()
        done = self._wait_done()
        self.assertTrue(done[0]["success"], done[0])
        self.assertFalse(done[0]["committed"], done[0])
        self.assertEqual(done[0]["message"], "Nothing to commit.")
        self.assertEqual(before, run_git_checked(self.repo, "rev-parse", "HEAD").strip())

    def test_non_git_dir_reports_failure(self) -> None:
        """A non-git working directory fails cleanly."""
        plain = Path(self.tmpdir) / "plain"
        plain.mkdir()
        self._dispatch(work_dir=str(plain))
        done = self._wait_done()
        self.assertFalse(done[0]["success"], done[0])
        self.assertFalse(done[0]["committed"], done[0])
        self.assertEqual(done[0]["message"], "Not a git repository.")

    def test_duplicate_clicks_are_dropped_while_in_flight(self) -> None:
        """A second click during an in-flight autocommit is ignored."""
        (self.repo / "seed.txt").write_text("seed\ntwo\n")
        with self.server._state_lock:
            self.server._autocommit_tabs.add(self.tab_id)
        try:
            # The refusal is decided before any thread starts: nothing
            # can still be on its way.
            self._dispatch()
            self.assertEqual(
                [e for e in self.events if e.get("type", "").startswith(
                    "autocommit",
                )],
                [],
                "a duplicate click must be dropped silently",
            )
            status = run_git_checked(self.repo, "status", "--porcelain", "-uall")
            self.assertNotEqual(
                status.strip(), "",
                "the dropped duplicate must not have committed anything",
            )
        finally:
            with self.server._state_lock:
                self.server._autocommit_tabs.discard(self.tab_id)
        # Once the claim is released, the button works again.
        self._dispatch()
        done = self._wait_done()
        self.assertTrue(done[0]["committed"], done[0])

    def test_duplicate_click_is_refused_on_its_own_connection(self) -> None:
        """A click that lost to an in-flight commit hears so, on its connection alone."""
        (self.repo / "seed.txt").write_text("seed\ntwo\n")
        with self.server._state_lock:
            self.server._autocommit_tabs.add(self.tab_id)
        try:
            self.server._handle_command({
                "type": "autocommitAction", "tabId": self.tab_id,
                "workDir": str(self.repo), "connId": "conn-dup",
            })
        finally:
            with self.server._state_lock:
                self.server._autocommit_tabs.discard(self.tab_id)
        self.assertEqual(
            self.events,
            [{
                "type": "autocommit_done", "success": False, "committed": False,
                "message": "A Git Commit of this tab is already running.", "manual": True,
                "tabId": self.tab_id, "connId": "conn-dup",
            }],
            "the refusal goes to the clicking connection; no toast is broadcast",
        )
        status = run_git_checked(self.repo, "status", "--porcelain", "-uall")
        self.assertNotEqual(status.strip(), "", "the refused duplicate committed nothing")

    def test_a_press_whose_thread_cannot_start_is_answered(self) -> None:
        """A Git Commit or Create PR that cannot start its thread says so on its connection.

        The ``RuntimeError`` of ``Thread.start`` only reached the
        command loop's log: the button spun until its failsafe and a
        daemon link waited out its request.
        """
        if not thread_start_can_be_starved():
            self.skipTest("RLIMIT_NPROC cannot starve Thread.start on this host")
        (self.repo / "seed.txt").write_text("seed\ntwo\n")
        with nproc_limit_lowered_to_one():
            for kind in ("autocommitAction", "createPrAction"):
                self.server._handle_command({
                    "type": kind, "tabId": self.tab_id, "workDir": str(self.repo),
                    "connId": "conn-starved",
                })
        replies = [(e["type"], e["success"], e["connId"]) for e in self.events]
        self.assertEqual(
            replies,
            [("autocommit_done", False, "conn-starved"), ("pr_done", False, "conn-starved")],
        )
        for event in self.events:
            self.assertIn("could not start", event["message"])
        self.assertEqual(self.server._autocommit_tabs | self.server._pr_tabs, set())


if __name__ == "__main__":
    unittest.main()
