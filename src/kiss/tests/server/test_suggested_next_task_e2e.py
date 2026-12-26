# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: the "Suggested next" bar comes from ``finish()`` itself.

The agent proposes its own follow-up through the 4th ``finish``
parameter, ``suggested_next_task``.  ``_run_task`` reads it from the
result YAML the agent returns and, after the ``task_done`` event,
emits ONE ``followup_suggestion`` event per watching tab and persists it
exactly once — no separate follow-up LLM call is made any more.

Each test is a real ``ChatSorcarAgent`` run of a real
:class:`AgentServer` against the loopback stand-in model, whose
``finish`` call carries the follow-up (or the failure) the prompt's
marker names, with the real SQLite persistence layer.  A result that is
not ``finish`` YAML proposes nothing; a real agent cannot return one, so
that case is covered with the verdict's
(``test_task_done_success_verdict.py``).
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import persistence
from kiss.tests.server.conftest import row_result, stop_task
from kiss.tests.server.parallel_agent_harness import (
    request_text,
    tool_call_response,
    wait_for,
)
from kiss.tests.server.test_chat_viewer_fanout_sweep1030 import _rows_of, _RunHarness

# A marker in a run's prompt -> the run's ``finish`` (success, suggestion).
# A later ``<task>`` block's request also shows the earlier block's
# prompt, so the later blocks' markers come first.
_SCRIPT = {
    "SNT-SECOND": (True, "next after second"),
    "SNT-QUIET": (True, ""),
    "SNT-FIRST": (True, "next after first"),
}


def _followup_rows(task_id: str) -> list[dict[str, Any]]:
    """Return the persisted ``followup_suggestion`` events of *task_id*."""
    persistence._flush_chat_events()
    rows = (
        persistence._get_db()
        .execute("SELECT event_json FROM events WHERE task_id = ? ORDER BY rowid", (task_id,))
        .fetchall()
    )
    events = [json.loads(r[0]) for r in rows]
    return [e for e in events if e.get("type") == "followup_suggestion"]


class _GatedRunHarness(_RunHarness):
    """A ``_RunHarness`` whose model answers nothing until ``_start`` has the worker.

    The worker clears its slot as it ends, so ``_start`` must read it
    before the run can end: a subclass's ``_respond`` first waits on
    :attr:`started`, set once ``_start`` has returned (or failed).
    """

    def setUp(self) -> None:
        super().setUp()
        self.started = threading.Event()
        self.addCleanup(self.started.set)

    def _start(self, *args: Any, **kwargs: Any) -> threading.Thread:
        try:
            return super()._start(*args, **kwargs)
        finally:
            self.started.set()


class TestSuggestedNextTask(_GatedRunHarness):
    """The follow-up ``finish`` proposes reaches the tabs once and is persisted once."""

    def setUp(self) -> None:
        super().setUp()
        self.entered = self.home.tmpdir / "snt-hold.entered"
        self.unhold = self.home.tmpdir / "snt-hold.release"
        self.addCleanup(Path.touch, self.unhold)
        self.held = False

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        self.started.wait(30)
        text = request_text(request)
        if "SNT-HOLD" in text:
            if self.held:
                return tool_call_response(
                    "finish", {"success": "false", "summary_in_html": "<p>snt</p>"}
                )
            # One bounded Bash call that stays in the tool until released.
            self.held = True
            wait = f"for i in $(seq 300); do [ -e '{self.unhold}' ] && break; sleep 0.1; done"
            return tool_call_response(
                "Bash", {"command": f"touch '{self.entered}'; {wait}", "description": "hold"}
            )
        success, suggestion = next(
            (reply for marker, reply in _SCRIPT.items() if marker in text),
            (True, "next after snt"),
        )
        return tool_call_response(
            "finish",
            {
                "success": str(success).lower(),
                "summary_in_html": "<p>snt</p>",
                "suggested_next_task": suggestion,
            },
        )

    def _run(self, tab_id: str, prompt: str) -> str:
        """Run *prompt* on *tab_id* in its own chat; return the chat's last row id."""
        chat_id = f"chat-{tab_id}"
        self._finish(self._start(tab_id, chat_id, prompt))
        return _rows_of(chat_id)[-1]

    def _broadcasts(self) -> list[dict[str, Any]]:
        return self.printer.events_of_type("followup_suggestion")

    def test_suggestion_is_broadcast_after_task_done_and_persisted_once(self) -> None:
        tab_id = "snt-basic-tab"
        task_id = self._run(tab_id, "snt basic")
        (ev,) = self._broadcasts()
        self.assertEqual(ev["text"], "next after snt")
        self.assertEqual(ev["tabId"], tab_id)
        self.assertGreater(ev["ts"], 0)
        types = [e.get("type") for e in self.printer.captured]
        self.assertLess(types.index("task_done"), types.index("followup_suggestion"))
        rows = _followup_rows(task_id)
        self.assertEqual([r["text"] for r in rows], ["next after snt"])
        self.assertEqual(rows[0]["ts"], ev["ts"])
        self.assertNotIn("tabId", rows[0])

    def test_suggestion_reaches_every_watching_tab(self) -> None:
        tab_id, viewer = "snt-fanout-tab", "snt-viewer-tab"
        # A second tab views the chat (a history resume): the run
        # subscribes it once the run's row exists.
        with self.server._state_lock:
            self.server._tab_chat_views[viewer] = f"chat-{tab_id}"
        task_id = self._run(tab_id, "snt fanout")
        self.assertEqual(sorted(e["tabId"] for e in self._broadcasts()), [tab_id, viewer])
        self.assertEqual(len(_followup_rows(task_id)), 1)

    def test_no_suggestion_means_no_event_and_no_row(self) -> None:
        task_id = self._run("snt-none-tab", "snt SNT-QUIET")
        self.assertEqual(self._broadcasts(), [])
        self.assertEqual(_followup_rows(task_id), [])
        self.assertEqual(len(self.printer.events_of_type("task_done")), 1)

    def test_multi_subtask_run_uses_last_subtasks_suggestion(self) -> None:
        task_id = self._run(
            "snt-multi-tab",
            "<task>snt SNT-FIRST</task>\n<task>snt SNT-SECOND</task>",
        )
        self.assertEqual([e["text"] for e in self._broadcasts()], ["next after second"])
        self.assertEqual([r["text"] for r in _followup_rows(task_id)], ["next after second"])

    def test_stopped_later_subtask_does_not_republish_earlier_suggestion(self) -> None:
        tab_id, chat_id = "snt-stale-tab", "chat-snt-stale-tab"
        worker = self._start(
            tab_id, chat_id, "<task>snt SNT-FIRST</task>\n<task>snt SNT-HOLD</task>"
        )
        # The first block finished with its suggestion; the second is
        # inside its tool call when it is stopped, so it never finishes.
        self.assertTrue(wait_for(self.entered.exists, 60), "block two never ran its tool")
        self.assertTrue(wait_for(lambda: len(_rows_of(chat_id)) == 2, 30))
        stop_task(self.server, tab_id)
        self._finish(worker)
        results = self.printer.events_of_type("result")
        self.assertEqual([e.get("success") for e in results], [True, False])
        rows = _rows_of(chat_id)
        self.assertEqual(row_result(rows[1]), "Task stopped by user")
        self.assertEqual(self._broadcasts(), [])
        self.assertEqual([_followup_rows(row) for row in rows], [[], []])
