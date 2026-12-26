# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for the manual Git Commit flow of the daemon.

The settings panel's Git Commit button runs
:meth:`AgentServer._commit_main_tree`:

  git add -A → generate_commit_message_from_diff(staged diff)
  → git commit → notification + autocommit_done (manual=True).

A clean tree reports "Nothing to commit." without committing.  The
tests drive the real handler against on-disk git repositories with
no model provider reachable (:class:`OfflineFastModel`), so the commit
message is the generator's own offline fallback (no mocks).

Also covers the work-dir plumbing bug of the shared ``kiss-web``
daemon: ``_commit_main_tree`` must act on the work dir carried by
the command / caller (the tab's own folder), not the daemon-wide
``self.work_dir``.

:class:`ManualCommitHarness` is shared with
``test_manual_commit_notifications.py``.
"""

from __future__ import annotations

import functools
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.commit_message import FALLBACK_SUBJECT
from kiss.tests.persistence_helpers import retire_when_drained
from kiss.tests.server.conftest import (
    assert_repo_root,
    make_capturing_server,
    run_git,
    run_git_checked,
)
from kiss.tests.server.parallel_agent_harness import OfflineFastModel


def _init_repo(repo: str) -> None:
    """Create a git repo with one committed ``README.md`` so HEAD exists.

    Raises ``RuntimeError`` when a git step fails or *repo* is not the
    root of its own repository (see ``assert_repo_root``).
    """
    run_git_checked(repo, "init", "-q")
    assert_repo_root(repo)
    run_git_checked(repo, "config", "user.email", "test@example.com")
    run_git_checked(repo, "config", "user.name", "Test User")
    run_git_checked(repo, "config", "commit.gpgsign", "false")
    Path(repo, "README.md").write_text("# Hello\n\nSome content\n")
    run_git_checked(repo, "add", "README.md")
    run_git_checked(repo, "commit", "-q", "-m", "initial commit")


def _event_types(events: list[dict[str, Any]]) -> list[str]:
    return [e["type"] for e in events]


def _find_event(events: list[dict[str, Any]], type_: str) -> dict[str, Any]:
    for e in events:
        if e["type"] == type_:
            return e
    raise AssertionError(f"No event of type {type_!r}: {_event_types(events)}")


class ManualCommitHarness(unittest.TestCase):
    """Real git repo + non-git daemon work dir + offline commit messages."""

    def setUp(self) -> None:
        self.repo = self._temp_dir()
        _init_repo(self.repo)
        self.nongit = self._temp_dir()
        if run_git(self.nongit, "rev-parse", "--is-inside-work-tree").returncode == 0:
            # Run outside pytest's git ceiling with TMPDIR in a checkout:
            # the handler would stage and commit that checkout.
            self.skipTest(f"{self.nongit} is inside a git repo")
        offline = OfflineFastModel()
        offline.__enter__()
        # Deferred, like the folders, while a press outlives its wait.
        self.addCleanup(retire_when_drained, offline.__exit__)
        self.server, self.events = make_capturing_server()
        self.server.work_dir = self.nongit

    def _temp_dir(self) -> str:
        """A fresh temp folder, deleted when the test ends."""
        path = tempfile.mkdtemp()
        self.addCleanup(
            retire_when_drained, functools.partial(shutil.rmtree, path, ignore_errors=True),
        )
        return path


class TestManualCommitCommitsDirtyTree(ManualCommitHarness):
    """The Git Commit button stages and commits everything dirty."""

    def test_modification_is_committed(self) -> None:
        """Modifying README.md yields a progress toast → done event."""
        tab_id = "test-tab-1"
        pre_head = run_git(self.repo, "rev-parse", "HEAD").stdout.strip()
        Path(self.repo, "README.md").write_text("# Hello\n\nUpdated by the user\n")

        self.server._commit_main_tree(tab_id, work_dir=self.repo)

        types = _event_types(self.events)
        assert "notification" in types, types
        done = _find_event(self.events, "autocommit_done")
        assert done["success"] is True, done
        assert done["committed"] is True, done
        assert done["manual"] is True, done
        assert done["tabId"] == tab_id
        assert done["workDir"] == self.repo
        assert done["commitMessage"] == FALLBACK_SUBJECT
        assert types.index("notification") < types.index("autocommit_done")

        post_head = run_git(self.repo, "rev-parse", "HEAD").stdout.strip()
        assert pre_head != post_head, "the commit must land on the branch"
        status = run_git(self.repo, "status", "--porcelain").stdout.strip()
        assert status == "", f"Expected clean working tree, got: {status}"
        log = run_git(self.repo, "log", "-1", "--pretty=%s").stdout.strip()
        assert log == FALLBACK_SUBJECT

    def test_new_untracked_file_is_committed(self) -> None:
        """A new file in the caller's ``work_dir`` is committed; ``self.work_dir`` is not git.

        The shared ``kiss-web`` daemon may be launched from (or synced
        to) a non-git folder; the commit must act on the tab's own
        folder the command carries, not report "Not a git repository."
        """
        Path(self.repo, "new_file.txt").write_text("brand new file\n")

        self.server._commit_main_tree("test-tab-2", work_dir=self.repo)

        done = _find_event(self.events, "autocommit_done")
        assert done["success"] is True, done
        assert done["committed"] is True, done
        show = run_git(self.repo, "show", "--name-only", "--pretty=", "HEAD").stdout
        assert "new_file.txt" in show
        status = run_git(self.repo, "status", "--porcelain").stdout.strip()
        assert status == "", f"Expected clean tree, got: {status}"

    def test_pre_dirty_file_committed_with_new_file(self) -> None:
        """``git add -A`` stages the whole tree: every dirty file lands."""
        Path(self.repo, "README.md").write_text("# Pre-existing dirty\n")
        Path(self.repo, "new_agent_file.py").write_text("print('hello')\n")

        self.server._commit_main_tree("test-tab-predirty", work_dir=self.repo)

        done = _find_event(self.events, "autocommit_done")
        assert done["committed"] is True, done
        show = run_git(self.repo, "show", "--name-only", "--pretty=", "HEAD").stdout
        assert "new_agent_file.py" in show
        assert "README.md" in show


class TestManualCommitNothingToCommit(ManualCommitHarness):
    """A clean tree is a cheap no-op and a non-git folder is an error."""

    def test_clean_tree_reports_nothing_to_commit(self) -> None:
        pre_head = run_git(self.repo, "rev-parse", "HEAD").stdout.strip()

        self.server._commit_main_tree("test-tab-noop", work_dir=self.repo)

        done = _find_event(self.events, "autocommit_done")
        assert done["success"] is True, done
        assert done["committed"] is False, done
        assert done["message"] == "Nothing to commit.", done
        assert "commitMessage" not in done, done
        assert pre_head == run_git(self.repo, "rev-parse", "HEAD").stdout.strip()

    def test_non_git_dir_reports_failure(self) -> None:
        """A non-git work dir reports "Not a git repository." (error toast)."""
        Path(self.nongit, "loose.txt").write_text("not tracked by anything\n")

        self.server._commit_main_tree("test-tab-nongit", work_dir=self.nongit)

        toast = _find_event(self.events, "notification")
        assert toast["severity"] == "error", toast
        done = _find_event(self.events, "autocommit_done")
        assert done["success"] is False, done
        assert done["committed"] is False, done
        assert done["message"] == "Not a git repository.", done
        assert Path(self.nongit, "loose.txt").exists()

    def test_commit_without_work_dir_still_fails_on_nongit(self) -> None:
        """Without a ``work_dir`` the handler falls back to the non-git
        ``self.work_dir`` and reports the original failure."""
        self.server._commit_main_tree("t-nowd")
        done = _find_event(self.events, "autocommit_done")
        assert done["success"] is False, done
        assert done["message"] == "Not a git repository.", done
        assert done["workDir"] == self.nongit, done


if __name__ == "__main__":
    unittest.main()
