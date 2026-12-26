# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""History sidebar items must carry the full task text so the
``.running-item > .sidebar-item-text`` line-clamp (3 lines) in ``main.css``
can actually wrap multiple lines.

The backend previously truncated ``title`` to 50 characters with an
ellipsis, which restricted every history-panel row to a single visible
line regardless of how much CSS box space was available.  This test
locks in the fix: ``title`` carries the full task text untouched, up
to ``HISTORY_TITLE_CHARS``.  A pasted prompt of tens of kilobytes is
cut there (head and tail kept, a note in between), so one such task
does not make every CHATS page a long wait on a slow network: its
whole text is in the transcript's ``prompt`` event once it is opened.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import unittest
from typing import Any

from kiss.agents.sorcar import persistence as th
from kiss.server.server import HISTORY_TITLE_CHARS, AgentServer
from kiss.tests.server.conftest import redirect_persistence, restore_persistence

_LONG_TASK = (
    "This is a deliberately very long task description that comfortably "
    "exceeds the previous 50 character truncation threshold and should "
    "wrap across multiple lines in the history sidebar so the user can "
    "skim the first three lines of context before clicking in."
)


class HistoryServerCase(unittest.TestCase):
    """A real ``AgentServer`` over a private history database, its broadcasts kept.

    Shared by the history suites that ask ``getHistory`` for the rows of
    tasks they persisted (this one, the failed flag's and the cron
    flag's).  The database is redirected with the task-owner state
    (:func:`redirect_persistence`), and each cleanup is registered as its
    resource is acquired.
    """

    def setUp(self) -> None:
        self._tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self._tmp, ignore_errors=True)
        self.addCleanup(restore_persistence, redirect_persistence(self._tmp))
        self.server = AgentServer()
        self.server.work_dir = self._tmp
        self._events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._forward = self.server.printer.broadcast
        self.server.printer.broadcast = self._capture  # type: ignore[assignment]

    def _capture(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._events.append(dict(event))
        self._forward(event)

    def _history(self) -> list[dict[str, Any]]:
        """Send ``getHistory`` and return the sessions of the one frame it answers with."""
        with self._lock:
            cursor = len(self._events)
        self.server._handle_command({"type": "getHistory"})
        with self._lock:
            pages = [e for e in self._events[cursor:] if e["type"] == "history"]
        self.assertEqual(len(pages), 1, "getHistory sends exactly one history frame")
        return list(pages[0]["sessions"])


class TestHistoryTitleFullText(HistoryServerCase):
    """``getHistory`` returns the full task text in the ``title`` field."""

    def test_long_task_title_is_not_truncated(self) -> None:
        task_id, _ = th._add_task(_LONG_TASK)
        th._save_task_result(result="done", task_id=task_id)

        sessions = self._history()

        self.assertEqual(len(sessions), 1)
        s = sessions[0]
        self.assertEqual(s["title"], _LONG_TASK)
        self.assertNotIn("preview", s)  # the text travels once, as title
        self.assertNotIn("...", s["title"])
        self.assertGreater(len(s["title"]), 50)
        self.assertLess(len(_LONG_TASK), HISTORY_TITLE_CHARS)

    def test_short_task_title_unchanged(self) -> None:
        short = "short task"
        task_id, _ = th._add_task(short)
        th._save_task_result(result="done", task_id=task_id)

        sessions = self._history()

        self.assertEqual(len(sessions), 1)
        self.assertEqual(sessions[0]["title"], short)

    def test_huge_task_title_is_cut_head_and_tail(self) -> None:
        """A prompt far above the cap travels as its head, a note and its tail."""
        head = "HEAD " + "h" * 3_000
        tail = "t" * 3_000 + " TAIL"
        huge = head + "\nmiddle that the page does not carry\n" + tail
        task_id, _ = th._add_task(huge, chat_id="chat-huge")
        th._save_task_result(result="done", task_id=task_id)

        sessions = self._history()

        self.assertEqual(len(sessions), 1)
        text = sessions[0]["title"]
        self.assertLess(len(text), HISTORY_TITLE_CHARS + 100)
        self.assertTrue(text.startswith(huge[: HISTORY_TITLE_CHARS // 2]))
        self.assertTrue(text.endswith(huge[-(HISTORY_TITLE_CHARS // 2):]))
        omitted = len(huge) - 2 * (HISTORY_TITLE_CHARS // 2)
        self.assertIn(f"[{omitted} characters omitted from this row]", text)
        self.assertNotIn("middle that the page does not carry", text)
        # The chat header's text comes from its loader cut to 1000.
        self.assertEqual(sessions[0]["chat_first_task"], huge[:1000])


if __name__ == "__main__":
    unittest.main()
