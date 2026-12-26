# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Test that resumeSession with a taskId loads the specific task, not the latest.

When a user clicks a specific task in the history panel, the backend should
load that task's events (not the most recent task in the chat session) so
the frontend can scroll to the clicked task.

The task clicked may be a match of a prompt search that lies in the archive
of the history (``history.old.db``, ``kiss.agents.sorcar.history_archive``).
The command that names such a task or its chat finds the chat in the live
database with all its events: it is brought back before the handler runs
(``AgentServer._bring_back_named``), as it is before a new task is added to
it (``persistence._add_task``), and it then stays for 30 days.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import db_files, history_archive
from kiss.agents.sorcar import persistence as th
from kiss.server.server import AgentServer
from kiss.tests.server.conftest import make_capturing_server

_DAY = 86400.0


class _Recorder:
    """A real ``AgentServer`` whose broadcasts are also kept, under a lock."""

    def __init__(self) -> None:
        self.server = AgentServer()
        self._events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._forward = self.server.printer.broadcast
        self.server.printer.broadcast = self._capture  # type: ignore[assignment]

    def _capture(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._events.append(event)
        self._forward(event)

    def task_events(self) -> list[dict[str, Any]]:
        """Return the ``task_events`` frames broadcast since the last call."""
        with self._lock:
            frames = [e for e in self._events if e.get("type") == "task_events"]
            self._events.clear()
        return frames


@pytest.fixture
def recorder(history_db: Path) -> _Recorder:
    """A recording server over the private history database of ``history_db``."""
    return _Recorder()


def _append_reply(task_id: str, word: str) -> None:
    """Persist a ``<word> response`` delta and a ``<word> done`` result for *task_id*."""
    th._append_chat_event({"type": "text_delta", "text": f"{word} response"}, task_id=task_id)
    th._append_chat_event({"type": "result", "summary": f"{word} done"}, task_id=task_id)


def _two_task_chat() -> tuple[str, str, str]:
    """Persist an older and a newer task in one chat; return (older id, newer id, chat id)."""
    older_id, chat_id = th._add_task("task alpha", chat_id="0")
    _append_reply(older_id, "alpha")
    newer_id, _ = th._add_task("task beta", chat_id=chat_id)
    _append_reply(newer_id, "beta")
    return older_id, newer_id, chat_id


def _assert_alpha_replay(frame: dict[str, Any], older_id: str, chat_id: str) -> None:
    """Check *frame* is the older task's replay, its events included."""
    assert frame["task"] == "task alpha"
    assert frame["task_id"] == older_id
    assert frame["chat_id"] == chat_id
    events = frame.get("events", [])
    assert isinstance(events, list)
    # The synthesized task_settings event leads the replay.
    assert len(events) == 3
    assert events[0]["type"] == "task_settings"
    assert events[1]["text"] == "alpha response"


class TestResumeSessionWithTaskId:
    """resumeSession with taskId loads the specific task, not the latest."""

    def test_replay_session_loads_specific_task(self, recorder: _Recorder) -> None:
        """When taskId is provided, _replay_session loads that task's events.

        Reproduces the bug: a chat session has two tasks (task_a older,
        task_b newer).  Without the fix, clicking task_a in the history
        would load task_b (the latest) and scroll to the end.  With the
        fix, task_a's events are loaded so the frontend shows the
        correct task.
        """
        older_id, _, chat_id = _two_task_chat()
        recorder.server._replay_session(chat_id, tab_id="tab-latest")
        latest = recorder.task_events()
        assert len(latest) == 1
        assert latest[0]["task"] == "task beta"

        recorder.server._replay_session(chat_id, tab_id="tab-specific", task_id=older_id)
        specific = recorder.task_events()
        assert len(specific) == 1
        _assert_alpha_replay(specific[0], older_id, chat_id)

    def test_cmd_resume_session_forwards_task_id(self, recorder: _Recorder) -> None:
        """The ``resumeSession`` command honours taskId; without one it shows the latest."""
        older_id, newer_id, chat_id = _two_task_chat()
        recorder.server._handle_command({
            "type": "resumeSession", "chatId": chat_id, "taskId": older_id,
            "tabId": "tab-cmd",
        })
        specific = recorder.task_events()
        assert len(specific) == 1
        _assert_alpha_replay(specific[0], older_id, chat_id)

        recorder.server._handle_command({
            "type": "resumeSession", "chatId": chat_id, "tabId": "tab-cmd-latest",
        })
        latest = recorder.task_events()
        assert len(latest) == 1
        assert latest[0]["task"] == "task beta"
        assert latest[0]["task_id"] == newer_id

    def test_replay_session_falls_back_without_task_id(self, recorder: _Recorder) -> None:
        """When taskId is None, _replay_session loads the latest task."""
        _, _, chat_id = _two_task_chat()
        recorder.server._replay_session(chat_id, tab_id="tab-fb", task_id=None)
        frames = recorder.task_events()
        assert len(frames) == 1
        assert frames[0]["task"] == "task beta"

    def test_replay_session_invalid_task_id_falls_back(self, recorder: _Recorder) -> None:
        """When taskId doesn't exist, falls back to loading the latest task."""
        task_id, chat_id = th._add_task("only task", chat_id="0")
        th._append_chat_event({"type": "result", "summary": "done"}, task_id=task_id)
        recorder.server._replay_session(chat_id, tab_id="tab-inv", task_id="999999")
        frames = recorder.task_events()
        assert len(frames) == 1
        assert frames[0]["task"] == "only task"


def live_events(chat_id: str) -> dict[str, int]:
    """Return the tasks chat *chat_id* has in the live database: text and number of events."""
    rows = th._get_db().execute(
        "SELECT task, (SELECT count(*) FROM events WHERE task_id = task_history.id) "
        "FROM task_history WHERE chat_id = ? ORDER BY timestamp, rowid",
        (chat_id,),
    ).fetchall()
    return {str(task): int(count) for task, count in rows}


def archive_chat(*prompts: str, days: float = 45.0, summary: str = "") -> tuple[str, list[str]]:
    """Make a finished chat of *prompts* that was last used *days* ago, and archive it.

    Every task gets two events and a result through ``persistence``.
    Its row is then dated *days* back, and ``history_archive.run()``
    moves the chat out of the live database.

    Args:
        prompts: The task texts, oldest first.
        days: The age of the chat's tasks.
        summary: The title the user gave the chat, if any.

    Returns:
        The chat's id and the ids of its tasks, oldest first.
    """
    chat_id = ""
    task_ids = []
    for prompt in prompts:
        task_id, chat_id = th._add_task(prompt, chat_id=chat_id)
        th._append_chat_event({"type": "text_delta", "text": f"answer to {prompt}"}, task_id)
        th._append_chat_event({"type": "result", "summary": f"{prompt} done"}, task_id)
        th._save_task_result("done", task_id, success=True)
        task_ids.append(task_id)
    if summary:
        th._set_chat_summary(chat_id, summary)
    then = time.time() - days * _DAY
    with th._rw_lock.write_lock():
        db = th._get_db()
        for second, task_id in enumerate(task_ids):
            db.execute(
                "UPDATE task_history SET timestamp = ?, start_ts = ?, end_ts = ? WHERE id = ?",
                (then + second, int((then + second) * 1000), int((then + second) * 1000), task_id),
            )
        db.commit()
    history_archive.run()
    assert live_events(chat_id) == {}, "the chat was not archived"
    return chat_id, task_ids


def _texts(events: list[dict[str, Any]]) -> list[str]:
    """Return what the events of a replayed task say, without its leading ``task_settings``."""
    return [str(ev.get("text") or ev.get("summary")) for ev in events[1:]]


@pytest.mark.usefixtures("history_db")
class TestArchivedChat:
    """What names a chat of the archive finds it in the live database."""

    def test_resume_replays_every_event_of_an_archived_task(self) -> None:
        """The click on a match of the archive opens it; so does the next command of its tab."""
        chat_id, (first, second) = archive_chat("first prompt", "second prompt")
        server, events = make_capturing_server()

        server._handle_command(
            {"type": "resumeSession", "chatId": chat_id, "taskId": first, "tabId": "tab-1"},
        )

        (replay,) = [e for e in events if e.get("type") == "task_events"]
        assert (replay["task"], replay["task_id"], replay["chat_id"]) == (
            "first prompt", first, chat_id,
        )
        assert _texts(replay["events"]) == ["answer to first prompt", "first prompt done"]
        both = {"first prompt": 2, "second prompt": 2}
        assert live_events(chat_id) == both

        # The tab stays open for a month, and the chat it shows is archived again.
        history_archive.run(now=time.time() + 31 * _DAY)
        assert live_events(chat_id) == {}
        events.clear()
        server._handle_command(
            {"type": "getAdjacentTask", "taskId": first, "direction": "next", "tabId": "tab-1"},
        )
        (neighbour,) = [e for e in events if e.get("type") == "adjacent_task_events"]
        assert (neighbour["task"], neighbour["task_id"]) == ("second prompt", second)
        assert _texts(neighbour["events"]) == ["answer to second prompt", "second prompt done"]
        assert live_events(chat_id) == both

    @pytest.mark.parametrize(
        "command",
        [
            {"type": "resumeSession", "taskId": "<second>", "tabId": "tab-1"},
            {"type": "setChatFavorite", "chatId": "<chat>", "isFavorite": True},
            {"type": "setPinned", "taskId": "<first>", "isPinned": True},
            # A run that names no tab starts nothing.
            {"type": "run", "continueTaskId": "<second>", "prompt": "go on"},
        ],
    )
    def test_a_command_brings_back_the_chat_it_names(self, command: dict[str, Any]) -> None:
        """Named by ``chatId``, ``taskId`` or ``continueTaskId``, the chat comes back whole."""
        chat_id, (first, second) = archive_chat("first prompt", "second prompt")
        names = {"<chat>": chat_id, "<first>": first, "<second>": second}
        server, _events = make_capturing_server()

        server._handle_command({key: names.get(value, value) for key, value in command.items()})

        assert live_events(chat_id) == {"first prompt": 2, "second prompt": 2}
        starred = th._chat_summaries([chat_id]).get(chat_id, {}).get("is_favorite", False)
        pinned = th._get_db().execute(
            "SELECT is_pinned FROM task_history WHERE id = ?", (first,)
        ).fetchone()[0]
        assert (starred, bool(pinned)) == (
            command.get("isFavorite", False), command.get("isPinned", False),
        )

    def test_an_archive_that_cannot_be_read_blocks_no_command(self) -> None:
        """Every look into the damaged archive fails, and each handler runs all the same."""
        gone_chat, _ = archive_chat("archived prompt")
        task_id, chat_id = th._add_task("live prompt")
        th._append_chat_event({"type": "result", "summary": "ok"}, task_id)
        Path(db_files.archive_db_path(str(th._DB_PATH))).write_bytes(b"not a database")
        server, events = make_capturing_server()

        server._handle_command({"type": "resumeSession", "chatId": chat_id, "tabId": "tab-1"})
        server._handle_command({"type": "resumeSession", "chatId": gone_chat, "tabId": "tab-2"})

        # The live chat is replayed; the other is answered as a chat that is not there.
        assert [e["task"] for e in events if e.get("type") == "task_events"] == ["live prompt"]
        assert [e.get("tabId") for e in events if e.get("type") == "status"] == ["tab-1", "tab-2"]
        # A search is answered too, with the matches of the live database.
        events.clear()
        server._get_history(query="prompt")
        (reply,) = [e for e in events if e.get("type") == "history"]
        assert [s["title"] for s in reply["sessions"]] == ["live prompt"]

    def test_a_new_task_continues_an_archived_chat(self) -> None:
        """``_add_task`` brings the chat back first: the new task follows its last one."""
        chat_id, (_first, second) = archive_chat("first prompt", "second prompt")

        new_task, new_chat = th._add_task("third prompt", chat_id=chat_id)

        assert new_chat == chat_id
        assert live_events(chat_id) == {"first prompt": 2, "second prompt": 2, "third prompt": 0}
        parent = th._get_db().execute(
            "SELECT chat_parent_id FROM task_history WHERE id = ?", (new_task,)
        ).fetchone()[0]
        assert parent == second

    def test_a_chat_brought_back_stays_for_thirty_days(self) -> None:
        """The passes of the next 30 days leave it in the live database; a later one does not."""
        chat_id, _ = archive_chat("first prompt", "second prompt")
        server, events = make_capturing_server()
        server._handle_command({"type": "resumeSession", "chatId": chat_id, "tabId": "tab-1"})
        both = {"first prompt": 2, "second prompt": 2}

        history_archive.run()
        assert live_events(chat_id) == both
        history_archive.run(now=time.time() + 29 * _DAY)
        assert live_events(chat_id) == both
        history_archive.run(now=time.time() + 31 * _DAY)
        assert live_events(chat_id) == {}

        events.clear()
        server._get_history(query="second")
        sessions = [e for e in events if e.get("type") == "history"][0]["sessions"]
        # The chat's name ("second prompt", its latest task) matches too, so
        # the search lists every task of the chat, each from the archive.
        found = {s["title"]: s["archived"] for s in sessions}
        assert found == {"first prompt": True, "second prompt": True}
