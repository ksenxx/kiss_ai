# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests for Wave-2 findings (tmp/findings-2.md F5, F8, F15).

Each test drives the real agent classes against a fresh git repo with an
isolated persistence DB.  No mocking libraries are used; the one full
``run`` talks to the local :class:`StandInModelServer`, and the commit
message generator runs with no provider configured
(:class:`OfflineFastModel`) so it takes its real fallback path.

Covered findings:

* F5 — ``_flush_warnings`` performed an unlocked check-then-clear on
  ``_merge_conflict_warning``: two concurrent
  flushes could broadcast the same warning twice, and a warning written
  while a flush was broadcasting was wiped by the flush's ``= None``.
* F8 — ``ChatSorcarAgent.run`` minted ``chat_id`` with an inline
  ``uuid.uuid4().hex`` while ``ChatSorcarAgent.run`` (whose comment
  claimed the mintings were identical) routes through
  ``persistence._allocate_chat_id``.
* F15 — ``new_chat()`` dropped the warning set when it parked the
  pending worktree on its branch (which branch holds the work, and
  that it was not merged): it was only surfaced by a *later*
  ``run()``; a user who opened a new chat and never ran another task
  lost it silently.
"""

from __future__ import annotations

import functools
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import FrameType
from typing import Any

import kiss.agents.sorcar.persistence as _persistence
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.git_worktree import GitWorktreeOps
from kiss.server import agent_state
from kiss.server.json_printer import JsonPrinter
from kiss.tests.server.conftest import (
    init_repo,
    redirect_persistence,
    restore_persistence,
    run_git,
)
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    OfflineFastModel,
    StandInModelServer,
    finish_response,
)


class _RecordingPrinter(JsonPrinter):
    """JsonPrinter whose ``broadcast`` records events thread-safely.

    With ``hold_first`` the first broadcast sets ``in_broadcast`` and
    waits for ``release`` (bounded; ``timed_out`` records an expiry),
    so the F5 tests run a second flush or writer while that broadcast
    is deterministically in progress.
    """

    def __init__(self, hold_first: bool = False) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []
        self._events_lock = threading.Lock()
        self.in_broadcast = threading.Event()
        self.release = threading.Event()
        self.timed_out = False
        self._hold = hold_first

    def broadcast(self, event: dict[str, Any]) -> None:  # type: ignore[override]
        with self._events_lock:
            hold, self._hold = self._hold, False
        if hold:
            self.in_broadcast.set()
            self.timed_out = not self.release.wait(30)
        with self._events_lock:
            self.events.append(dict(event))

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        with self._events_lock:
            return [e for e in self.events if e.get("type") == event_type]


class _Base(unittest.TestCase):
    """Fresh git repo + isolated persistence DB per test."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-wave2-test-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.repo = str(Path(self.tmpdir) / "repo")
        Path(self.repo).mkdir(parents=True, exist_ok=True)
        init_repo(self.repo)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        self.errors: list[BaseException] = []
        self.offline = OfflineFastModel()
        self.offline.__enter__()
        self.addCleanup(self.offline.__exit__, None, None, None)
        self.addCleanup(self._clear_agent_states)

    def _clear_agent_states(self) -> None:
        with agent_state.STATE_LOCK:
            agent_state.agent_states.clear()

    def _call(self, flush: Any, printer: _RecordingPrinter) -> None:
        """Run ``flush(printer)``, recording what it raises in ``self.errors``."""
        try:
            flush(printer)
        except BaseException as exc:  # pragma: no cover - reported by _assert_clean
            self.errors.append(exc)

    def _start(self, flush: Any, printer: _RecordingPrinter) -> threading.Thread:
        """Run ``flush(printer)`` on a daemon thread released and joined at cleanup."""
        thread = threading.Thread(target=self._call, args=(flush, printer), daemon=True)
        thread.start()
        self.addCleanup(self._release_and_join, printer, thread)
        return thread

    def _release_and_join(self, printer: _RecordingPrinter, thread: threading.Thread) -> None:
        printer.release.set()
        thread.join(30)

    def _join(self, thread: threading.Thread) -> None:
        thread.join(30)
        self.assertFalse(thread.is_alive(), "flush did not finish")

    def _assert_clean(self, printer: _RecordingPrinter) -> None:
        """Fail when a worker raised or the held broadcast's gate expired."""
        self.assertEqual(self.errors, [])
        self.assertFalse(printer.timed_out, "held broadcast expired before its release")

    def _setup_worktree_agent(self) -> ChatSorcarAgent:
        """Real worktree on a fresh branch with one uncommitted file."""
        agent = ChatSorcarAgent("wave2-wt")
        wt_work = agent._try_setup_worktree(Path(self.repo), self.repo)
        assert wt_work is not None, "worktree setup failed"
        assert agent._wt is not None
        Path(agent._wt.wt_dir, "uncommitted.txt").write_text("pending work\n")
        return agent


class TestF5ConcurrentFlushBroadcastsOnce(_Base):
    """F5: two concurrent flushes must not broadcast a warning twice."""

    def test_concurrent_flushes_emit_exactly_one_warning(self) -> None:
        agent = ChatSorcarAgent("wave2-f5-double")
        agent._merge_conflict_warning = "only-once warning"
        printer = _RecordingPrinter(hold_first=True)
        first = self._start(agent._flush_warnings, printer)
        self.assertTrue(printer.in_broadcast.wait(30), "first broadcast never started")
        second = self._start(agent._flush_warnings, printer)
        self._join(second)
        self.assertTrue(first.is_alive(), "second flush did not run while the first was held")
        printer.release.set()
        self._join(first)
        self._assert_clean(printer)

        warnings = printer.by_type("warning")
        self.assertEqual(
            len(warnings), 1,
            f"warning broadcast {len(warnings)} times, expected exactly "
            f"once: {warnings!r}",
        )
        self.assertIsNone(agent._merge_conflict_warning)

    def test_warning_set_during_flush_is_not_lost(self) -> None:
        """A warning written mid-broadcast must survive to the next flush.

        Mirrors the real interleaving: ``_release_worktree`` (or the
        daemon's ``task_runner``) sets a NEW warning while a starting
        ``run()`` is still broadcasting the previous one.  The old
        code cleared the attribute *after* the broadcast, wiping the
        new warning.
        """
        agent = ChatSorcarAgent("wave2-f5-lost")
        agent._merge_conflict_warning = "first warning"
        printer = _RecordingPrinter(hold_first=True)
        flusher = self._start(agent._flush_warnings, printer)
        self.assertTrue(printer.in_broadcast.wait(30), "first broadcast never started")
        agent.add_warning("second warning")
        self.assertTrue(flusher.is_alive(), "warning was added after the flush ended")
        printer.release.set()
        self._join(flusher)
        self._assert_clean(printer)

        agent._flush_warnings(printer)
        messages = [e.get("message") for e in printer.by_type("warning")]
        self.assertIn("first warning", messages)
        self.assertIn(
            "second warning", messages,
            "warning set during a concurrent flush was silently lost",
        )


def _record_allocation(minted: list[str], frame: FrameType, event: str, arg: Any) -> None:
    """``sys.setprofile`` hook: append each value ``_allocate_chat_id`` returns."""
    if event == "return" and frame.f_code is _persistence._allocate_chat_id.__code__:
        minted.append(arg)


class TestF8ChatIdMintingIsShared(_Base):
    """F8: ChatSorcarAgent.run must mint via persistence._allocate_chat_id."""

    def test_chat_run_mints_through_allocate_chat_id(self) -> None:
        server = StandInModelServer(lambda _request: finish_response("wave2 done"))
        self.addCleanup(server.stop)
        agent = ChatSorcarAgent("wave2-f8")
        minted: list[str] = []
        previous = sys.getprofile()
        sys.setprofile(functools.partial(_record_allocation, minted))
        try:
            result = agent.run(
                prompt_template="trivial task",
                model_name=STANDIN_MODEL,
                model_config=server.model_config,
                work_dir=self.repo,
                max_steps=5,
                max_sub_sessions=1,
                web_tools=False,
                use_memory=False,
                verbose=False,
            )
        finally:
            sys.setprofile(previous)

        self.assertIn("success: true", result)
        self.assertEqual(len(minted), 1, f"expected one real allocation, saw {minted!r}")
        self.assertEqual(agent.chat_id, minted[0])
        conn = _persistence._get_db()
        rows = conn.execute("SELECT chat_id FROM task_history").fetchall()
        self.assertEqual([row[0] for row in rows], [minted[0]])


class TestF15NewChatSurfacesReleaseWarnings(_Base):
    """F15: new_chat must flush the parked-worktree warning to the printer."""

    def test_new_chat_broadcasts_parked_worktree_warning(self) -> None:
        agent = self._setup_worktree_agent()
        assert agent._wt is not None
        wt_dir = agent._wt.wt_dir
        branch = agent._wt.branch
        printer = _RecordingPrinter()
        agent.printer = printer
        agent._chat_id = "wave2-f15-chat"

        agent.new_chat()

        warnings = printer.by_type("warning")
        self.assertTrue(
            warnings,
            "new_chat() dropped the parked-worktree warning instead of "
            "broadcasting it to the attached printer",
        )
        message = warnings[0].get("message") or ""
        self.assertIn(f"committed to branch '{branch}'", message)
        self.assertIn("not merged into 'main'", message)
        self.assertIsNone(agent._merge_conflict_warning)
        self.assertEqual(agent.chat_id, "")
        self.assertIsNone(agent._wt)
        self.assertFalse(wt_dir.exists())
        files = run_git(
            self.repo, "show", "--name-only", "--pretty=format:", branch,
        ).stdout.split()
        self.assertIn("uncommitted.txt", files)
        self.assertTrue(
            GitWorktreeOps.load_preserve_marker(Path(self.repo), branch),
        )
        self.assertEqual(
            run_git(self.repo, "rev-parse", "--abbrev-ref", "HEAD")
            .stdout.strip(),
            "main",
        )
        self.assertFalse(Path(self.repo, "uncommitted.txt").exists())

    def test_new_chat_without_printer_retains_warning(self) -> None:
        """Without a printer the warning must survive for the next run."""
        agent = self._setup_worktree_agent()
        assert agent._wt is not None
        branch = agent._wt.branch

        agent.new_chat()

        warning = agent._merge_conflict_warning or ""
        self.assertIn(
            f"committed to branch '{branch}'", warning,
            "with no broadcast-capable printer attached, new_chat() "
            "must retain the warning for the next run()'s flush",
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
