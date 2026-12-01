# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of ``getTaskResult``: what a task said and the task it suggested next."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import kiss.agents.sorcar.persistence as th
from kiss.tests.server.conftest import (
    make_capturing_server,
    redirect_persistence,
    restore_persistence,
)


def _answer(task_id: str, **fields: Any) -> dict[str, Any]:
    """The ``taskResult`` the daemon sends connection ``c1`` for *task_id*."""
    return {
        "type": "taskResult", "taskId": task_id, "result": "", "suggested": "",
        **fields, "connId": "c1",
    }


class TestTaskResult:
    """The command's answers, on a scratch database."""

    def setup_method(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.saved = redirect_persistence(self.tmpdir)

    def teardown_method(self) -> None:
        th._close_thread_db()
        restore_persistence(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_the_result_and_the_last_suggestion_are_answered_to_the_asker(self) -> None:
        done, _ = th._add_task("Bake the bread")
        th._save_task_result("<p>The bread is baked.</p>", task_id=done)
        # A task of several sub-tasks suggests after each; the last one stands.
        for text in ("Knead more dough", "Slice the bread"):
            th._append_chat_event({"type": "followup_suggestion", "text": text}, task_id=done)
            th._append_chat_event({"type": "text_delta", "text": "more work"}, task_id=done)
        # A row holds this placeholder until its task ends.
        unfinished = "Agent Failed Abruptly"
        silent, _ = th._add_task("Still thinking")
        # A suggestion cut short by a crash mid-write is read as none.
        torn, _ = th._add_task("Interrupted")
        th._flush_chat_events(torn)
        db = th._get_db()
        db.execute(
            "INSERT INTO events (task_id, seq, event_json, timestamp) VALUES (?, 0, ?, 1.0)",
            (torn, '{"type": "followup_suggestion", "text": "Sweep the fl'),
        )
        db.commit()

        server, events = make_capturing_server()
        for task_id in (done, silent, torn, "no-such-task", None):
            server._handle_command({"type": "getTaskResult", "taskId": task_id, "connId": "c1"})
        assert events == [
            _answer(done, result="<p>The bread is baked.</p>", suggested="Slice the bread"),
            _answer(silent, result=unfinished),
            _answer(torn, result=unfinished),
            _answer("no-such-task"),
            _answer(""),
        ]

    def test_a_history_that_cannot_be_opened_is_answered_with_the_failure(self) -> None:
        """A directory stands where ``history.db`` was: the asker is not left waiting."""
        server, events = make_capturing_server()
        db_file = Path(th._DB_PATH)
        blocked = db_file.with_name("history.db.blocked")
        blocked.mkdir()
        th._close_thread_db()
        th._DB_PATH = blocked
        try:
            server._handle_command({"type": "getTaskResult", "taskId": "any", "connId": "c1"})
        finally:
            th._close_thread_db()
            th._DB_PATH = db_file
            blocked.rmdir()
        failure = "Could not read the task's result: unable to open database file."
        assert events == [_answer("any", error=failure)]
