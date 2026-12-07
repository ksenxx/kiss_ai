# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A column and its backfill land together, or not at all (audit 2026-10-18).

``persistence._add_missing_columns`` runs on whichever thread opens the
database first, which may be a task thread: a Stop injected there, or
a crash, between the ``ALTER TABLE ... ADD COLUMN is_cron`` and the
``UPDATE`` that flags the older cron rows left the column in place
with every row at 0.  The next open found the column present, so the
backfill never ran again and the history's cron runs stayed unflagged
for good.  Both statements now run inside one ``BEGIN IMMEDIATE``, so
an interruption rolls the column back and the next open redoes both.

The interruption is SQLite's own: a progress handler on the opening
connection aborts the backfill's ``UPDATE`` (``OperationalError:
interrupted``), exactly where the lost-work window was.

Also here: the ``settled`` column of ``remote_charges`` was added outside
that transaction, so two processes opening an older database both found
it missing and the second ``ALTER TABLE`` failed its open (``duplicate
column name: settled``).  The second process is a real one, started from
the opening connection's trace callback right after its check.

Sharing came the same way: the ``user`` column of ``projects`` and the
table ``chat_owners``, whose rows say whose each chat already there is,
arrive in that one transaction.
"""

from __future__ import annotations

import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from kiss.agents.sorcar import persistence
from kiss.agents.sorcar.history_columns import CRON_TASK_MARKER


class AbortBackfill:
    """Interrupt one backfill statement of *conn* (the ``is_cron`` ``UPDATE``), and only it."""

    def __init__(
        self, conn: sqlite3.Connection, backfill: str = "UPDATE task_history SET is_cron = 1"
    ) -> None:
        self.backfill = backfill
        self.aborting = False
        conn.set_trace_callback(self.statement_started)
        conn.set_progress_handler(self.progress, 1)

    def statement_started(self, sql: str) -> None:
        """Arm the abort for the backfill; every other statement (the ROLLBACK too) runs."""
        self.aborting = sql.startswith(self.backfill)

    def progress(self) -> int:
        """SQLite's progress callback: a non-zero return aborts the running statement."""
        return 1 if self.aborting else 0


# Another process opens the database at argv[1] the way the daemon does.
_OPEN_SCRIPT = """
import sys
from pathlib import Path

from kiss.agents.sorcar import persistence

persistence._DB_PATH = Path(sys.argv[1])
persistence._get_db()
"""


class PeerOpensAfterTheCheck:
    """Have another process open the database once *conn* has found a column missing.

    The column is one of *table*, the last table the check looks at
    before it takes the write lock (``settled`` of ``remote_charges``).
    """

    def __init__(
        self, conn: sqlite3.Connection, path: Path, table: str = "remote_charges"
    ) -> None:
        self.conn = conn
        self.path = path
        self.table = table
        self.checked = False
        self.peer: subprocess.CompletedProcess[str] | None = None
        conn.set_trace_callback(self.statement_started)

    def statement_started(self, sql: str) -> None:
        """Run the peer before the first statement after the check of the table."""
        if self.checked:
            self.conn.set_trace_callback(None)
            self.peer = subprocess.run(
                [sys.executable, "-c", _OPEN_SCRIPT, str(self.path)],
                env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
                capture_output=True,
                text=True,
                timeout=120,
            )
        self.checked = sql == f"PRAGMA table_info({self.table})"


def pre_is_cron_db(path: Path) -> None:
    """Create a database the current daemon wrote, minus ``is_cron``, holding one cron row.

    The table is recreated from its own ``CREATE TABLE`` text with the
    ``is_cron`` definition (and the comment lines above it) cut out:
    SQLite's ``DROP COLUMN`` of the last column looks back for the
    preceding comma and trips over the comma inside that comment
    ("incomplete input").
    """
    conn = sqlite3.connect(path, isolation_level=None)
    persistence._init_tables(conn)
    (sql,) = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'task_history'").fetchone()
    without_is_cron = re.sub(r",\s*(?:--[^\n]*\n\s*)*is_cron INTEGER DEFAULT 0", "", sql)
    assert "is_cron" not in without_is_cron
    conn.execute("DROP TABLE task_history")
    conn.execute(without_is_cron)
    conn.execute(
        "INSERT INTO task_history (id, timestamp, task, work_dir) VALUES ('cron', 1.0, ?, '/p')",
        (CRON_TASK_MARKER + " Check the mail.",),
    )
    conn.close()


def pre_sharing_db(path: Path) -> None:
    """Create a database the current daemon wrote, minus what sharing added, holding four chats.

    Ann's chat, which Bob wrote into later; a chat from before users
    were recorded whose oldest row is a sub-agent's; a chat of sub-agent
    rows alone; and a row in no chat.
    """
    conn = sqlite3.connect(path, isolation_level=None)
    persistence._init_tables(conn)
    conn.execute("ALTER TABLE projects DROP COLUMN user")
    conn.execute("DROP TABLE chat_owners")
    conn.execute("DROP TABLE shares")
    conn.executemany(
        "INSERT INTO task_history (id, timestamp, task, chat_id, user, parent_task_id)"
        " VALUES (?, ?, 'task', ?, ?, ?)",
        [
            ("reply", 2.0, "anns", "bob@example.org", ""),
            ("first", 1.0, "anns", "ann@example.org", ""),
            ("helper", 3.0, "old", "ann@example.org", "elsewhere"),
            ("nobodys", 4.0, "old", None, ""),
            ("lone-helper", 5.0, "helpers", "ann@example.org", "elsewhere"),
            ("chatless", 6.0, "", "ann@example.org", ""),
        ],
    )
    conn.execute("INSERT INTO projects (id, name) VALUES ('paper', 'Paper')")
    conn.close()


def columns(path: Path, table: str) -> set[str]:
    """The column names of *table* in the database at *path*; none for a table it lacks."""
    conn = sqlite3.connect(path)
    try:
        return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    finally:
        conn.close()


def test_an_interrupted_backfill_takes_its_column_with_it(tmp_path: Path) -> None:
    """An open cut off between the ALTER and the UPDATE leaves no trace; the next flags the row."""
    path = tmp_path / "history.db"
    pre_is_cron_db(path)
    assert "is_cron" not in columns(path, "task_history")

    conn = sqlite3.connect(path, isolation_level=None)  # autocommit, as the daemon opens it
    AbortBackfill(conn)
    with pytest.raises(sqlite3.OperationalError, match="interrupted"):
        persistence._init_tables(conn)
    assert not conn.in_transaction
    conn.close()
    # The column did not outlive its backfill.
    assert "is_cron" not in columns(path, "task_history")

    conn = sqlite3.connect(path, isolation_level=None)
    persistence._init_tables(conn)
    assert conn.execute("SELECT is_cron FROM task_history WHERE id = 'cron'").fetchone() == (1,)
    conn.close()


def test_a_caller_owning_a_transaction_keeps_it(tmp_path: Path) -> None:
    """The migration joins a transaction its caller already opened instead of nesting one."""
    path = tmp_path / "history.db"
    pre_is_cron_db(path)
    conn = sqlite3.connect(path)
    conn.execute("BEGIN")
    persistence._add_missing_columns(conn)
    assert conn.in_transaction
    conn.rollback()
    assert "is_cron" not in columns(path, "task_history")
    with conn:  # ``backfill_task_metadata``'s style, on a non-autocommit connection
        persistence._init_tables(conn)
    conn.close()
    assert {"is_cron"} <= columns(path, "task_history")
    assert {"user_summary", "last_finished"} <= columns(path, "chat_summaries")


def test_two_processes_that_both_find_a_charge_column_missing_add_it_once(tmp_path: Path) -> None:
    """An open that found ``settled`` missing and lost the race to add it adds nothing."""
    path = tmp_path / "history.db"
    conn = sqlite3.connect(path, isolation_level=None)  # autocommit, as the daemon opens it
    persistence._init_tables(conn)
    conn.execute("ALTER TABLE remote_charges DROP COLUMN settled")
    race = PeerOpensAfterTheCheck(conn, path)
    persistence._init_tables(conn)
    declared = [
        row[1:5] for row in conn.execute("PRAGMA table_info(remote_charges)") if row[1] == "settled"
    ]
    conn.close()
    assert race.peer is not None and race.peer.returncode == 0, race.peer
    assert declared == [("settled", "INTEGER", 1, "0")]


def test_a_database_from_before_sharing_learns_whose_each_chat_is(tmp_path: Path) -> None:
    """``projects.user``, ``shares`` and ``chat_owners`` with its rows: whole, once, or not yet."""
    path = tmp_path / "history.db"
    pre_sharing_db(path)

    # Cut off while the owners are worked out, the table and the column go too.
    conn = sqlite3.connect(path, isolation_level=None)
    AbortBackfill(conn, "INSERT OR IGNORE INTO chat_owners")
    with pytest.raises(sqlite3.OperationalError, match="interrupted"):
        persistence._init_tables(conn)
    assert not conn.in_transaction
    conn.close()
    assert columns(path, "chat_owners") == set() and "user" not in columns(path, "projects")

    # The next open does it all, also when another process got there first.
    conn = sqlite3.connect(path, isolation_level=None)
    race = PeerOpensAfterTheCheck(conn, path, "projects")
    persistence._init_tables(conn)
    owners = conn.execute("SELECT chat_id, user FROM chat_owners ORDER BY chat_id").fetchall()
    projects = conn.execute("SELECT id, user FROM projects").fetchall()
    conn.close()
    assert race.peer is not None and race.peer.returncode == 0, race.peer
    # A chat is its oldest task's user, a sub-agent's row aside; nobody is the owner.
    assert owners == [("anns", "ann@example.org"), ("old", "")]
    assert projects == [("paper", "")]
    assert columns(path, "shares") == {
        "kind", "object_id", "grantee", "mode", "granted_by", "created_at",
    }


if __name__ == "__main__":
    pytest.main([__file__])
