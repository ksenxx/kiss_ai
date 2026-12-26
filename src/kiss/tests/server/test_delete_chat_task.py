# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""The CHATS panel's delete buttons: ``deleteTask`` / ``deleteChat``.

End-to-end over a real history.db (redirected to a temp dir): the
persistence helpers remove the task rows, their sub-tasks and events
(a chat delete also drops its ``chat_summaries`` row); the command
handlers refuse a live task with a notice and nudge every page with
``tasks_updated`` once the rows are gone.  A task is live in this
process (its agent state) or in another one on the same history (a
``kiss`` CLI run, a second daemon: a real child process here), which is
known by its row alone.  A task or a chat that lies in the archive of
the history (``kiss.agents.sorcar.history_archive``) is deleted there too.
"""

from __future__ import annotations

import multiprocessing
import shutil
import tempfile
import threading
from functools import partial
from pathlib import Path
from typing import Any

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import db_files
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.tests.server.conftest import (
    clear_agent_states,
    make_capturing_server,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.pause import Pause, on_thread
from kiss.tests.server.test_history_scroll_to_task import archive_chat, live_events


def _count(sql: str, *params: object) -> int:
    db = th._get_db()
    row = db.execute(sql, params).fetchone()
    return int(row[0])


def _add_events(task_id: str, n: int) -> None:
    for i in range(n):
        th._queue_chat_event({"type": "system_output", "text": f"line {i}"}, task_id)
    th._flush_chat_events(task_id)


class _DbTest:
    def setup_method(self) -> None:
        clear_agent_states()
        self.tmpdir = tempfile.mkdtemp()
        self.saved = redirect_persistence(self.tmpdir)

    def teardown_method(self) -> None:
        clear_agent_states()
        th._close_thread_db()
        restore_persistence(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)


class TestDeleteTaskPersistence(_DbTest):
    def test_task_events_and_subtasks_go_other_rows_stay(self) -> None:
        task_id, chat_id = th._add_task("parent")
        child, _ = th._add_task(
            "child", chat_id, extra={"subagent": {"parent_task_id": task_id}},
        )
        grandchild, _ = th._add_task(
            "grandchild", chat_id, extra={"subagent": {"parent_task_id": child}},
        )
        other, _ = th._add_task("other", chat_id)
        for tid in (task_id, child, grandchild, other):
            _add_events(tid, 2)
        assert _count("SELECT COUNT(*) FROM task_history") == 4
        assert _count("SELECT COUNT(*) FROM events") == 8

        assert th._delete_task(task_id) == 3

        ids = {r[0] for r in th._get_db().execute("SELECT id FROM task_history")}
        assert ids == {other}
        assert _count("SELECT COUNT(*) FROM events WHERE task_id = ?", other) == 2
        assert _count("SELECT COUNT(*) FROM events") == 2
        # The chat lives on with its remaining task.
        th._set_chat_summary(chat_id, "My chat")
        assert _count("SELECT COUNT(*) FROM chat_summaries WHERE chat_id = ?", chat_id) == 1
        assert _count("SELECT COUNT(*) FROM deleted_chats WHERE chat_id = ?", chat_id) == 0

        # Deleting its last task deletes the chat as deleteChat would.
        assert th._delete_task(other) == 1
        assert _count("SELECT COUNT(*) FROM task_history") == 0
        assert _count("SELECT COUNT(*) FROM chat_summaries WHERE chat_id = ?", chat_id) == 0
        assert _count("SELECT COUNT(*) FROM deleted_chats WHERE chat_id = ?", chat_id) == 1

    def test_unknown_or_empty_task_is_a_noop(self) -> None:
        th._add_task("keep")
        assert th._delete_task("no-such-task") == 0
        assert th._delete_task("") == 0
        assert _count("SELECT COUNT(*) FROM task_history") == 1

    def test_deleted_task_can_be_recreated_with_fresh_events(self) -> None:
        """The per-task seq cache is dropped with the rows."""
        task_id, _ = th._add_task("again")
        _add_events(task_id, 3)
        th._delete_task(task_id)
        db = th._get_db()
        db.execute(
            "INSERT INTO task_history (id, task, chat_id, timestamp) VALUES (?, ?, ?, 1.0)",
            (task_id, "again", "c"),
        )
        _add_events(task_id, 1)
        seqs = [r[0] for r in db.execute("SELECT seq FROM events WHERE task_id = ?", (task_id,))]
        assert seqs == [0]


class TestDeleteChatPersistence(_DbTest):
    def test_every_task_of_the_chat_and_its_summary_go(self) -> None:
        t1, chat_id = th._add_task("first")
        t2, _ = th._add_task("second", chat_id)
        sub, _ = th._add_task("sub", chat_id, extra={"subagent": {"parent_task_id": t2}})
        keep, other_chat = th._add_task("elsewhere")
        for tid in (t1, t2, sub, keep):
            _add_events(tid, 1)
        th._set_chat_summary(chat_id, "My chat")
        th._set_chat_summary(other_chat, "Other chat")

        assert th._delete_chat(chat_id) == 3

        ids = {r[0] for r in th._get_db().execute("SELECT id FROM task_history")}
        assert ids == {keep}
        assert _count("SELECT COUNT(*) FROM events") == 1
        assert _count("SELECT COUNT(*) FROM chat_summaries WHERE chat_id = ?", chat_id) == 0
        assert _count("SELECT COUNT(*) FROM chat_summaries WHERE chat_id = ?", other_chat) == 1

    def test_unknown_or_empty_chat_is_a_noop(self) -> None:
        th._add_task("keep")
        assert th._delete_chat("no-such-chat") == 0
        assert th._delete_chat("") == 0
        assert _count("SELECT COUNT(*) FROM task_history") == 1

    def test_delete_is_visible_to_history(self) -> None:
        _, chat_id = th._add_task("gone")
        th._add_task("stays")
        th._delete_chat(chat_id)
        server, events = make_capturing_server()
        server._get_history(query=None)
        sessions = [e for e in events if e.get("type") == "history"][0]["sessions"]
        assert [s["title"] for s in sessions] == ["stays"]


def _notices(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e.get("type") == "notice"]


def _interrupt() -> int:
    """A SQLite progress handler that interrupts the statement it is asked about."""
    return 1


class TestDeleteCommands(_DbTest):
    def test_delete_task_command_removes_the_row_and_nudges(self) -> None:
        task_id, _ = th._add_task("doomed")
        th._add_task("spared")
        server, events = make_capturing_server()

        server._cmd_delete_task({"taskId": task_id, "tabId": "tab-1", "connId": "c1"})

        assert _count("SELECT COUNT(*) FROM task_history WHERE id = ?", task_id) == 0
        assert _count("SELECT COUNT(*) FROM task_history") == 1
        assert {"type": "tasks_updated"} in events
        assert _notices(events) == []

    def test_delete_chat_command_removes_the_chat_and_nudges(self) -> None:
        _, chat_id = th._add_task("doomed")
        th._add_task("doomed too", chat_id)
        th._add_task("spared")
        server, events = make_capturing_server()

        server._cmd_delete_chat({"chatId": chat_id, "tabId": "tab-1", "connId": "c1"})

        assert _count("SELECT COUNT(*) FROM task_history WHERE chat_id = ?", chat_id) == 0
        assert _count("SELECT COUNT(*) FROM task_history") == 1
        assert {"type": "tasks_updated"} in events

    def test_an_archived_task_or_chat_is_deleted_from_the_archive(self) -> None:
        """A search of both databases no longer finds it; the rest of the task's chat is live."""
        chat_id, (doomed, _spared) = archive_chat("doomed needle", "spared needle")
        gone_chat, _ = archive_chat("doomed needle too")
        server, events = make_capturing_server()

        server._handle_command({"type": "deleteTask", "taskId": doomed, "tabId": "tab-1"})
        server._handle_command({"type": "deleteChat", "chatId": gone_chat, "tabId": "tab-1"})

        assert live_events(chat_id) == {"spared needle": 2}
        assert _count("SELECT COUNT(*) FROM task_history") == 1
        assert _count("SELECT COUNT(*) FROM events") == 2
        assert _notices(events) == [] and events.count({"type": "tasks_updated"}) == 2
        events.clear()
        server._get_history(query="needle")
        sessions = [e for e in events if e.get("type") == "history"][0]["sessions"]
        assert [(s["title"], s.get("archived", False)) for s in sessions] == [
            ("spared needle", False),
        ]

    def test_a_delete_that_was_done_is_not_answered_as_refused(self) -> None:
        """Nothing of the history is read once the delete is committed.

        The chat a deleted last task empties was looked up after the
        commit.  A read that failed there (here the statement after the
        COMMIT is interrupted) answered a delete that was done as
        refused, and no page was told that the rows went.
        """
        task_id, _ = th._add_task("the last of its chat")
        server, events = make_capturing_server()
        db = th._get_db()

        def interrupt_after_commit(statement: str) -> None:
            if statement.startswith("COMMIT"):
                db.set_progress_handler(_interrupt, 1)

        db.set_trace_callback(interrupt_after_commit)
        try:
            server._cmd_delete_task(
                {"taskId": task_id, "tabId": "tab-1", "connId": "c1", "generation": 3},
            )
        finally:
            db.set_trace_callback(None)
            db.set_progress_handler(None, 1)
        assert _notices(events) == []
        assert {"type": "tasks_updated"} in events
        assert next(e for e in events if e["type"] == "historyDeleted")["refused"] == ""
        assert _count("SELECT COUNT(*) FROM task_history") == 0

    def test_missing_ids_do_nothing(self) -> None:
        th._add_task("stays")
        server, events = make_capturing_server()
        server._cmd_delete_task({"taskId": ""})
        server._cmd_delete_task({})
        server._cmd_delete_chat({"chatId": ""})
        server._cmd_delete_chat({})
        assert _count("SELECT COUNT(*) FROM task_history") == 1
        assert events == []

    def test_running_task_is_refused_with_a_notice(self) -> None:
        task_id, chat_id = th._add_task("live")
        st = AgentState(task_id, tab_id="tab-live", chat_id=chat_id, server_owned=True)
        st.is_task_active = True
        agent_state.register(st)
        server, events = make_capturing_server()

        server._cmd_delete_task({"taskId": task_id, "tabId": "tab-x", "connId": "c9"})
        server._cmd_delete_chat({"chatId": chat_id, "tabId": "tab-x", "connId": "c9"})

        assert _count("SELECT COUNT(*) FROM task_history WHERE id = ?", task_id) == 1
        notices = _notices(events)
        assert [n["text"] for n in notices] == [
            "Cannot delete the task: its task is still running. Stop it first.",
            "Cannot delete the chat: its task is still running. Stop it first.",
        ]
        assert all(n["connId"] == "c9" and n["tabId"] == "tab-x" for n in notices)
        assert {"type": "tasks_updated"} not in events

    def test_history_that_cannot_be_opened_is_answered_with_the_failure(self) -> None:
        """A directory stands where ``history.db`` was: the delete and the spend read fail.

        Neither used to be answered: the page kept its row without a
        word, and a daemon asking over a link (the ``generation``)
        waited out its timeout.  Nobody is told that the rows went.
        """
        task_id, _ = th._add_task("kept")
        server, events = make_capturing_server()
        db_file = Path(th._DB_PATH)
        blocked = db_file.with_name("history.db.blocked")
        blocked.mkdir()
        th._close_thread_db()
        th._DB_PATH = blocked
        try:
            server._cmd_delete_task(
                {"taskId": task_id, "tabId": "tab-1", "connId": "c1", "generation": 7},
            )
            server._cmd_get_task_usage({"taskIds": [task_id], "connId": "c1"})
        finally:
            th._close_thread_db()
            th._DB_PATH = db_file
            blocked.rmdir()

        refusal = "Cannot delete the task: unable to open database file"
        assert [n["text"] for n in _notices(events)] == [refusal]
        deleted = next(e for e in events if e["type"] == "historyDeleted")
        assert (deleted["generation"], deleted["refused"], deleted["connId"]) == (7, refusal, "c1")
        usage = next(e for e in events if e["type"] == "taskUsage")
        assert usage["error"] == "unable to open database file" and "tasks" not in usage
        assert {"type": "tasks_updated"} not in events
        assert server._history_deletes == 0
        assert _count("SELECT COUNT(*) FROM task_history WHERE id = ?", task_id) == 1
        server._cmd_get_task_usage({"taskIds": [task_id], "connId": "c1"})
        assert task_id in next(e for e in reversed(events) if e["type"] == "taskUsage")["tasks"]

    def test_finished_parent_of_a_running_subtask_is_refused(self) -> None:
        """The sub-task's rows would go with the parent's while its worker still writes them."""
        parent, chat_id = th._add_task("parent done")
        child, _ = th._add_task(
            "child running", chat_id, extra={"subagent": {"parent_task_id": parent}},
        )
        st = AgentState(child, tab_id="tab-sub", chat_id=chat_id, server_owned=True)
        st.is_task_active = True
        agent_state.register(st)
        server, events = make_capturing_server()

        server._cmd_delete_task({"taskId": parent, "tabId": "tab-x", "connId": "c9"})
        server._cmd_delete_chat({"chatId": chat_id, "tabId": "tab-x", "connId": "c9"})

        assert _count("SELECT COUNT(*) FROM task_history") == 2
        assert len(_notices(events)) == 2
        assert {"type": "tasks_updated"} not in events

        # Once the sub-task ends, the parent (and the sub-task) go.
        st.is_task_active = False
        server._cmd_delete_task({"taskId": parent, "tabId": "tab-x", "connId": "c9"})
        assert _count("SELECT COUNT(*) FROM task_history") == 0
        assert {"type": "tasks_updated"} in events

    def test_parent_of_a_starting_subtask_without_a_row_is_refused(self) -> None:
        """A sub-task that has no history row yet is known by its parent id alone."""
        parent, chat_id = th._add_task("parent done")
        st = AgentState(
            "api-temp-child", tab_id="tab-sub", chat_id="", server_owned=True,
            parent_task_id=parent,
        )
        st.is_task_active = True
        agent_state.register(st)
        server, events = make_capturing_server()

        server._cmd_delete_task({"taskId": parent, "tabId": "tab-x", "connId": "c9"})

        assert _count("SELECT COUNT(*) FROM task_history WHERE id = ?", parent) == 1
        assert len(_notices(events)) == 1
        assert {"type": "tasks_updated"} not in events

    def test_finished_task_with_a_stale_state_is_deleted(self) -> None:
        """A registered but idle state (the run ended) does not block the delete."""
        task_id, chat_id = th._add_task("done")
        st = AgentState(task_id, tab_id="tab-done", chat_id=chat_id, server_owned=True)
        st.is_task_active = False
        agent_state.register(st)
        server, events = make_capturing_server()
        server._cmd_delete_chat({"chatId": chat_id})
        assert _count("SELECT COUNT(*) FROM task_history") == 0
        assert {"type": "tasks_updated"} in events

    def test_delete_commands_are_in_the_api_catalog(self) -> None:
        from kiss.server.sorcar import API

        assert API["deleteTask"].required == ("taskId",)
        assert API["deleteChat"].required == ("chatId",)
        assert API["openExternal"].required == ("url",)


def _peer(home: str, link: Any) -> None:
    """Another Sorcar process on the same history: it makes the persistence calls it is sent.

    A request is the name of a ``persistence`` function and its
    arguments; the answer is what the call returned.  The process runs
    until its link closes.
    """
    redirect_persistence(home)
    try:
        while True:
            name, args, kwargs = link.recv()
            link.send(getattr(th, name)(*args, **kwargs))
    except EOFError:
        pass


class TestTaskOfAnotherProcess(_DbTest):
    """A task another process runs has no agent state here: its unfinished row tells.

    The delete took the row of such a task, and the rows of a sub-task
    its process started under a finished task while the delete waited
    for the database: the events, the result and the end the task then
    saved went nowhere.
    """

    def setup_method(self) -> None:
        super().setup_method()
        spawn = multiprocessing.get_context("spawn")
        self.link, theirs = spawn.Pipe()
        self.peer = spawn.Process(target=_peer, args=(self.tmpdir, theirs), daemon=True)
        try:
            self.peer.start()
        except BaseException:
            self.link.close()
            super().teardown_method()
            raise
        finally:
            theirs.close()

    def teardown_method(self) -> None:
        try:
            self._end_peer()
        finally:
            super().teardown_method()

    def _end_peer(self) -> None:
        """Close the link (the peer ends at its next read), reap the peer, kill it if it stays."""
        self.link.close()
        self.peer.join(30)
        if self.peer.exitcode is None:
            self.peer.kill()
            self.peer.join(30)
        assert self.peer.exitcode is not None, "the peer outlived its kill"
        self.peer.close()

    def _in_peer(
        self, name: str, *args: Any, answer_within: float = 120, **kwargs: Any,
    ) -> Any:
        """Return what ``persistence.<name>(*args, **kwargs)`` returned in the peer.

        The first request waits for the spawned peer's start-up too.
        """
        self.link.send((name, args, kwargs))
        assert self.link.poll(answer_within), f"the peer never answered {name}"
        return self.link.recv()

    def test_a_task_running_in_another_process_is_refused(self) -> None:
        task_id, chat_id = self._in_peer("_add_task", "peer task")
        server, events = make_capturing_server()

        server._cmd_delete_task({"taskId": task_id, "tabId": "tab-x", "connId": "c9"})
        server._cmd_delete_chat({"chatId": chat_id, "tabId": "tab-x", "connId": "c9"})

        assert [n["text"] for n in _notices(events)] == [
            "Cannot delete the task: its task is still running. Stop it first.",
            "Cannot delete the chat: its task is still running. Stop it first.",
        ]
        assert {"type": "tasks_updated"} not in events
        assert _count("SELECT COUNT(*) FROM deleted_tasks") == 0
        assert _count("SELECT COUNT(*) FROM deleted_chats") == 0
        # The task goes on: its last event, its result and its end are stored.
        self._in_peer("_queue_chat_event", {"type": "system_output", "text": "last"}, task_id)
        self._in_peer("_flush_chat_events", task_id)
        self._in_peer("_save_task_result", "Done", task_id, success=True)
        self._in_peer("_save_task_extra", {"endTs": 5}, task_id)
        row = th._get_db().execute(
            "SELECT result, success, end_ts FROM task_history WHERE id = ?", (task_id,),
        ).fetchone()
        assert tuple(row) == ("Done", 1, 5)
        assert _count("SELECT COUNT(*) FROM events WHERE task_id = ?", task_id) == 1
        # Ended, it is deleted, though the process that ran it lives on.
        server._cmd_delete_chat({"chatId": chat_id, "tabId": "tab-x", "connId": "c9"})
        assert _count("SELECT COUNT(*) FROM task_history") == 0
        assert {"type": "tasks_updated"} in events

    def test_a_sub_task_another_process_starts_meanwhile_keeps_its_tree(self) -> None:
        """The delete is parked at the database: its checks of what runs are behind it."""
        parent, chat_id = th._add_task("parent done")
        assert self._in_peer("_task_tree", parent) == [parent]  # the peer is up
        server, events = make_capturing_server()
        cmd = {"taskId": parent, "tabId": "tab-x", "connId": "c9"}
        deleter = threading.Thread(target=server._cmd_delete_task, args=(cmd,), daemon=True)
        with Pause(th._delete_task_rows.__code__, partial(on_thread, deleter)) as held:
            deleter.start()
            try:
                assert held.paused.wait(10), "the delete never reached the database"
                child = {"subagent": {"parent_task_id": parent}}
                self._in_peer("_add_task", "console child", chat_id, child, answer_within=30)
            finally:
                held.release()
                deleter.join(timeout=10)
        assert not deleter.is_alive()
        assert not held.expired, "the delete went on before the sub-task was added"

        assert _count("SELECT COUNT(*) FROM task_history") == 2
        assert _count("SELECT COUNT(*) FROM deleted_tasks") == 0
        assert [n["text"] for n in _notices(events)] == [
            "Cannot delete the task: its task is still running. Stop it first.",
        ]
        assert {"type": "tasks_updated"} not in events
        # Its process killed, nothing runs the sub-task: the tree goes.
        self.peer.kill()
        self.peer.join(30)
        assert self.peer.exitcode is not None, "the peer outlived its kill"
        server._cmd_delete_task(cmd)
        assert _count("SELECT COUNT(*) FROM task_history") == 0
        assert {"type": "tasks_updated"} in events


def test_sqlite_rows_are_really_gone_on_disk(tmp_path: Any) -> None:
    """A second connection (another process, say) sees the deletion."""
    saved = redirect_persistence(str(tmp_path))
    try:
        task_id, chat_id = th._add_task("on disk")
        _add_events(task_id, 2)
        th._delete_chat(chat_id)
        other = db_files.connect(str(th._DB_PATH))
        try:
            assert other.execute("SELECT COUNT(*) FROM task_history").fetchone()[0] == 0
            assert other.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0
        finally:
            other.close()
    finally:
        th._close_thread_db()
        restore_persistence(saved)
