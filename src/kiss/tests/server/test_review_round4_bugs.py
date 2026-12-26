# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end reproducing tests for Phase-5 ROUND 4 review bugs.

r4-vscode-H1 and H2: a database written before the UUID ids holds
integer ``task_history`` ids.  Replaying such a chat must name its task
(``rebound_task_id``) and attach the tab to its run, and the history
page must match such a row against the running tasks (``entry_id``).

Such a database never reaches the server as integers: opening it
renumbers every row to a UUID (``_migrate_old_schema_locked``) and the
``id`` column is ``TEXT`` from then on.  So these tests start from a
real pre-UUID file and check the server's view of the migrated ids.
The ``_coerce_id`` contract itself is pinned in
``test_review_round1_bugs.py``.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import kiss.agents.sorcar.persistence as persistence
from kiss.server import agent_state
from kiss.server.json_printer import JsonPrinter
from kiss.server.server import AgentServer

_LEGACY_ID = 4242
_CHAT = "legacy-chat"


class _CapturePrinter(JsonPrinter):
    """Real printer that records what it broadcasts."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []

    def broadcast(self, event: dict[str, Any]) -> None:
        """Record *event* instead of sending it."""
        self.events.append(event)


def _legacy_database(kiss_dir: Path, text: str) -> str:
    """Write a pre-UUID ``history.db`` with task *text* as integer row 4242; open it.

    Returns the id the migration gave the row.
    """
    conn = sqlite3.connect(str(kiss_dir / "history.db"))
    conn.executescript("""
        CREATE TABLE task_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp REAL NOT NULL,
            task TEXT NOT NULL, has_events INTEGER DEFAULT 0,
            result TEXT DEFAULT '', chat_id CHAR(32) DEFAULT '', extra TEXT DEFAULT ''
        );
        CREATE TABLE events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, task_id INTEGER NOT NULL,
            seq INTEGER NOT NULL, event_json TEXT NOT NULL, timestamp REAL NOT NULL
        );
    """)
    now = time.time()
    conn.execute(
        "INSERT INTO task_history (id, timestamp, task, has_events, chat_id) "
        "VALUES (?, ?, ?, 1, ?)",
        (_LEGACY_ID, now, text, _CHAT),
    )
    conn.execute(
        "INSERT INTO events (task_id, seq, event_json, timestamp) VALUES (?, 0, ?, ?)",
        (_LEGACY_ID, '{"type": "text_delta", "text": "hi"}', now),
    )
    conn.commit()
    conn.close()
    (row,) = persistence._get_db().execute("SELECT id, typeof(id) FROM task_history")
    assert row[1] == "text" and row[0] != str(_LEGACY_ID), row
    return str(row[0])


def _running(task_id: str, tab_id: str) -> None:
    """Register a running task *task_id* of the legacy chat, shown in *tab_id*."""
    worker = threading.Thread()  # created, not started: counts as running
    agent_state.register(
        agent_state.AgentState(task_id, chat_id=_CHAT, tab_id=tab_id, task_thread=worker),
    )


def _server(tmp_path: Path) -> tuple[AgentServer, _CapturePrinter]:
    printer = _CapturePrinter()
    server = AgentServer(printer=printer)
    server.use_private_tab_registry(tmp_path / "tabs.json")
    return server, printer


@pytest.mark.usefixtures("clean_registry")
def test_replay_of_a_legacy_int_task_names_it(history_db: Path) -> None:
    """r4-vscode-H1: the replay names the migrated task and attaches the tab to its run.

    Another run of the same chat is registered first: only the row's id
    tells the replay which of the two the tab shows.
    """
    task_id = _legacy_database(history_db / ".kiss", "legacy replay")
    _running("other-run-of-the-chat", "tab-other")
    _running(task_id, "tab-run")
    server, printer = _server(history_db)
    server._replay_session(_CHAT, "tab-legacy")
    replays = [e for e in printer.events if e.get("type") == "task_events"]
    assert replays, [e.get("type") for e in printer.events]
    assert replays[-1]["task_id"] == task_id
    assert printer._subscribed_keys("tab-legacy") == [task_id]


@pytest.mark.usefixtures("clean_registry")
def test_history_matches_a_running_legacy_int_task(history_db: Path) -> None:
    """r4-vscode-H2: a running task of a pre-UUID row is shown running in the history."""
    task_id = _legacy_database(history_db / ".kiss", "legacy running")
    _running(task_id, "tab-run")
    server, printer = _server(history_db)
    server._get_history(None, conn_id="h1")
    (history,) = [e for e in printer.events if e["type"] == "history"]
    (session,) = [s for s in history["sessions"] if s["title"] == "legacy running"]
    assert session["task_id"] == task_id
    assert session["is_running"] is True
