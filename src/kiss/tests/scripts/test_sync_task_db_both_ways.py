# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the two-way half of ``scripts/sync-task-db.sh``.

A deploy used to push ``~/.kiss/history.db`` one way only, so every task an
agent ran *on the server* stayed there: it showed up in the deployment's
History panel and nowhere else, and the moment the push had to fall back to
replacing the remote database wholesale it was gone for good.

These tests run the real script against a sandbox "remote": a fake ``ssh``
on ``PATH`` executes the remote half locally with ``HOME`` pointed at
another directory.  It understands the options ``sync_db.py`` passes
(``-o BatchMode=yes``), so the delta merge — the path a real deploy takes —
is what is exercised here, in both directions, over databases with the real
schema.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing
from pathlib import Path

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import cron_agent, db_files, events_split, history_archive
from kiss.agents.sorcar.history_columns import OWNER_DDL
from kiss.tests.conftest import posix_only
from kiss.tests.persistence_helpers import redirect_db, restore_db
from kiss.tests.scripts.ssh_stand_in import FAKE_SSH
from kiss.tests.scripts.sync_task_db_sandbox import SyncTaskDbSandbox

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
_RELOCATE = _SCRIPTS / "relocate_work_dir.py"
_FINGERPRINT = _SCRIPTS / "db_fingerprint.py"

_LAPTOP = "/Users/me/work/kiss"
_SERVER = "/home/ubuntu/kiss"


def _make_db(
    path: Path,
    task_ids: list[str],
    work_dir: str = "",
    steps: int = 0,
    events: int = 0,
    chat_id: str = "",
) -> None:
    """Create a task database with the real schema and some tasks in it.

    Args:
        path: Database file to create.
        task_ids: Identifier of each task to insert.
        work_dir: Directory every task is recorded as having run in.
        steps: Step count of every task.
        events: Number of event rows to add per task.
        chat_id: Chat every task is recorded as belonging to.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as con:
        th._init_tables(con)
        for task_id in task_ids:
            con.execute(
                "INSERT INTO task_history(id, timestamp, task, work_dir, steps,"
                " has_events, chat_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (task_id, 1.0, f"task {task_id}", work_dir, steps, int(events > 0), chat_id),
            )
            for seq in range(events):
                con.execute(
                    "INSERT INTO events(task_id, seq, event_json, timestamp)"
                    " VALUES (?, ?, ?, ?)",
                    (task_id, seq, json.dumps({"task": task_id, "seq": seq}), 1.0),
                )
        con.commit()


def _open_read_only(path: Path) -> sqlite3.Connection:
    """Open *path* read-only, by a URI in which a ``#``, ``?`` or ``%`` is escaped."""
    return sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro", uri=True)


def _connect(
    case: unittest.TestCase, path: Path, read_only: bool = False, events: bool = False
) -> sqlite3.Connection:
    """Open *path*; the connection is closed when *case* ends, whether it passed or not.

    With *events* the database's events file is attached, for SQL that names ``events``.
    """
    if events:
        con = db_files.connect_read_only(path) if read_only else db_files.connect(path)
    else:
        con = _open_read_only(path) if read_only else sqlite3.connect(path)
    case.addCleanup(con.close)
    return con


def _tasks(path: Path) -> dict[str, str]:
    """Return every task's id mapped to its recorded work directory."""
    con = _open_read_only(path)
    try:
        return {
            str(task_id): str(work_dir)
            for task_id, work_dir in con.execute(
                "SELECT id, work_dir FROM task_history"
            )
        }
    finally:
        con.close()


def _costs(path: Path) -> dict[str, float]:
    """Return what each task of a database cost, by the task's text."""
    con = _open_read_only(path)
    try:
        return {
            str(task): float(cost)
            for task, cost in con.execute("SELECT task, cost FROM task_history")
        }
    finally:
        con.close()


def _chat_summaries(path: Path) -> list[tuple[str, str, int]]:
    """Return every ``(chat_id, summary, last_launched)`` row, ordered by chat id."""
    con = _open_read_only(path)
    try:
        return [
            (str(c), str(s), int(n))
            for c, s, n in con.execute(
                "SELECT chat_id, summary, last_launched FROM chat_summaries ORDER BY chat_id"
            )
        ]
    finally:
        con.close()


_PROJECT_KEY = "sk-ant-stays-at-home-0123456789abcdef"


def _add_project(path: Path, chat_id: str) -> None:
    """Give a database a project with an API key of its own and put *chat_id* in it."""
    with closing(sqlite3.connect(path)) as con:
        con.execute(
            "INSERT INTO projects(id, name, settings) VALUES ('P1', 'Paper', ?)",
            (json.dumps({"api_keys": {"ANTHROPIC_API_KEY": _PROJECT_KEY}}),),
        )
        con.execute(
            "INSERT INTO chat_summaries(chat_id, summary, project_id) VALUES (?, 'about', 'P1')",
            (chat_id,),
        )
        con.commit()


def _projects(path: Path) -> tuple[list[str], list[str]]:
    """Return the ids of a database's projects and the chats it has in one."""
    con = _open_read_only(path)
    try:
        return (
            [str(row[0]) for row in con.execute("SELECT id FROM projects")],
            [str(row[0]) for row in con.execute(
                "SELECT chat_id FROM chat_summaries WHERE project_id != ''")],
        )
    finally:
        con.close()


_GUEST = "guest-who-stays-at-home@example.org"


def _add_share(path: Path, chat_id: str) -> None:
    """Make *chat_id* a guest's chat in a database, shared by the guest with the owner."""
    with closing(sqlite3.connect(path)) as con:
        con.execute(OWNER_DDL)
        con.execute("INSERT INTO chat_owners(chat_id, user) VALUES (?, ?)", (chat_id, _GUEST))
        con.execute(
            "INSERT INTO shares(kind, object_id, grantee, mode, granted_by, created_at)"
            " VALUES ('chat', ?, 'owner@example.org', 'full', ?, 1.0)",
            (chat_id, _GUEST),
        )
        con.commit()


def _shares(path: Path) -> tuple[list[str], list[str]]:
    """Return the chats a database's shares name and the chats it says the owner of."""
    con = _open_read_only(path)
    try:
        owned: list[str] = []
        if con.execute("PRAGMA table_info(chat_owners)").fetchall():
            owned = [str(row[0]) for row in con.execute("SELECT chat_id FROM chat_owners")]
        return [str(row[0]) for row in con.execute("SELECT object_id FROM shares")], owned
    finally:
        con.close()


_JOB_PROMPT = "prompt-of-a-job-that-stays-at-home"


def _add_job(path: Path, job_id: str) -> None:
    """Give a database a scheduled job, a row of ``cron`` as ``cron_agent.save_jobs`` writes it."""
    with closing(sqlite3.connect(path)) as con:
        con.execute(
            "INSERT INTO cron(id, job) VALUES (?, ?)",
            (job_id, json.dumps({"id": job_id, "name": "nightly", "prompt": _JOB_PROMPT})),
        )
        con.commit()


def _jobs(path: Path) -> list[str]:
    """Return the ids of a database's scheduled jobs."""
    con = _open_read_only(path)
    try:
        return [str(row[0]) for row in con.execute("SELECT id FROM cron")]
    finally:
        con.close()


_WAITING = "message-that-waits-at-home"


def _add_waiting_message(path: Path, chat_id: str) -> None:
    """Have a message of the machine's owner wait in *chat_id* for its owner's answer."""
    with closing(sqlite3.connect(path)) as con:
        con.execute(
            "INSERT INTO write_requests(chat_id, user, by_owner, peer, id, command, created_at)"
            " VALUES (?, '', 1, 0, 'W1', ?, 1.0)",
            (chat_id, json.dumps({"type": "run", "prompt": _WAITING})),
        )
        con.commit()


def _waiting(path: Path) -> list[str]:
    """Return the chats of a database that a message waits in."""
    con = _open_read_only(path)
    try:
        return [str(row[0]) for row in con.execute("SELECT chat_id FROM write_requests")]
    finally:
        con.close()


def _files_holding(directory: Path, text: str) -> list[str]:
    """Return the names of the files under *directory* that have *text* in their bytes."""
    return sorted(
        p.name for p in directory.rglob("*") if p.is_file() and text.encode() in p.read_bytes()
    )


def _backups(kiss_dir: Path) -> list[Path]:
    """Return the databases a wholesale replacement moved aside, oldest first.

    Not the -wal kept beside one, nor the -shm that reading the database
    through that -wal leaves with it.
    """
    return sorted(
        p for p in kiss_dir.glob("history.db.replaced-*")
        if not p.name.endswith(("-wal", "-shm"))
    )


def _finish_tasks(path: Path) -> None:
    """Give every task of a database the row of a finished task.

    ``th._add_task`` writes the row of a task that has just started, with
    the placeholder result the sync holds back; this is what the web app
    writes when the task ends.
    """
    with closing(sqlite3.connect(path)) as con:
        con.execute("UPDATE task_history SET result = 'done', end_ts = ?", (time.time(),))
        con.commit()


def _delete_task(path: Path, task_id: str, chat_id: str = "") -> None:
    """Delete a task from a database as the web app's History panel does."""
    con = db_files.connect(path)
    try:
        th._delete_task_rows(con, [task_id], chat_id)
    finally:
        con.close()


def _deleted(path: Path) -> list[str]:
    """Return the ids of the tasks a database records as deleted, sorted."""
    con = _open_read_only(path)
    try:
        return sorted(str(r[0]) for r in con.execute("SELECT id FROM deleted_tasks"))
    finally:
        con.close()


def _steps(path: Path, task_id: str) -> int:
    """Return the step count recorded for *task_id*."""
    con = _open_read_only(path)
    try:
        return int(
            con.execute(
                "SELECT steps FROM task_history WHERE id = ?", (task_id,)
            ).fetchone()[0]
        )
    finally:
        con.close()


def _event_seqs(path: Path, task_id: str) -> list[int]:
    """Return the sequence numbers of *task_id*'s events, in order."""
    con = db_files.connect_read_only(path)
    try:
        return [
            int(row[0])
            for row in con.execute(
                "SELECT seq FROM events WHERE task_id = ? ORDER BY seq", (task_id,)
            )
        ]
    finally:
        con.close()


def _event_rows(path: Path) -> list[tuple[int, str, int]]:
    """Return ``(id, task_id, seq)`` of every event of a database, wherever it keeps them."""
    con = db_files.connect_read_only(path)
    try:
        return [
            (int(row[0]), str(row[1]), int(row[2]))
            for row in con.execute("SELECT id, task_id, seq FROM events ORDER BY id")
        ]
    finally:
        con.close()


def _event_fields(path: Path) -> list[str]:
    """Return what ``db_fingerprint.py`` says of the events of the database at *path*."""
    line = subprocess.run(
        [sys.executable, str(_FINGERPRINT), str(path)],
        capture_output=True, text=True, check=True, timeout=60,
    ).stdout
    return line.split()[3:6]


def _holds_tasks(path: Path) -> bool:
    """Tell whether the tasks of the database at *path* can be read now."""
    try:
        return bool(_tasks(path))
    except sqlite3.Error:
        return False


# Not staged here: the web app giving a database of one file its events file between
# the two looks a snapshot has at it (the copy would be the history file alone, and the
# script stops: "the database became two files while it was copied").  Nothing outside
# the snapshot's process shows the instant between those two statements.
def _replay_once_the_history_is_copied(history: Path, holding: threading.Event) -> None:
    """Rewrite the events of task R1 and its row in one transaction, as a journal replay does.

    The transaction has the write locks of both files before the snapshot
    starts, which a snapshot shows by deleting what an earlier run left of its
    target.  It is committed once the history file is copied -- a snapshot that
    asked for no lock before that let it through there -- and after 1.5 s where
    the snapshot waits for the locks before it copies anything.
    """
    target = history.with_name("history.db.outgoing")
    with closing(db_files.connect(history, isolation_level=None)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        holding.set()
        limit = time.monotonic() + 120
        while os.path.exists(f"{target}-shm") and time.monotonic() < limit:
            time.sleep(0.01)
        limit = time.monotonic() + 1.5
        while not _holds_tasks(target) and time.monotonic() < limit:
            time.sleep(0.01)
        writer.execute("DELETE FROM events WHERE task_id = 'R1'")
        writer.executemany(
            "INSERT INTO events(task_id, seq, event_json, timestamp) VALUES ('R1', ?, '{}', 1.0)",
            [(0,), (1,), (2,)],
        )
        writer.execute("UPDATE task_history SET steps = 7 WHERE id = 'R1'")
        writer.execute("COMMIT")


def _declared(path: Path) -> dict[str, str]:
    """Return what the one file *path* declares, by name: ``<type> <sql>``."""
    con = _open_read_only(path)
    try:
        return {
            str(name): f"{kind} {sql}"
            for kind, name, sql in con.execute(
                "SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL"
            )
        }
    finally:
        con.close()


@posix_only("drives the bash sync-task-db.sh with a bash ssh stand-in")
class SyncTaskDbBothWaysTest(SyncTaskDbSandbox):
    """A deploy must leave both machines holding both machines' tasks."""

    def setUp(self) -> None:
        super().setUp()
        self.local_db = self.local_kiss / "history.db"
        self.remote_db = self.remote_kiss / "history.db"

    def test_tasks_from_both_machines_end_up_on_both(self) -> None:
        """The point of the exercise: neither side loses, both sides gain."""
        _make_db(self.local_db, ["L1", "L2"])
        _make_db(self.remote_db, ["R1", "R2"])

        result = self._sync(_LAPTOP, _SERVER)
        self.assertEqual(result.returncode, 0, result.stderr)

        self.assertEqual(sorted(_tasks(self.local_db)), ["L1", "L2", "R1", "R2"])
        self.assertEqual(sorted(_tasks(self.remote_db)), ["L1", "L2", "R1", "R2"])
        # Merged in place, so no database was replaced wholesale.
        self.assertEqual(_backups(self.remote_kiss), [])

    def test_uri_syntax_in_a_path_is_part_of_its_name(self) -> None:
        """A ``#``, ``?`` or ``%41`` in the homes or the temp dir is not SQLite URI syntax.

        The script's read-only probes name their database in a ``file:`` URI.
        Built from the raw path, it made SQLite look for ``…/o`` instead of
        the database under ``…/o#dd?%41``.  The three ways a database travels
        are run: the merge in place, then (with no database here) the download
        of the remote's snapshot, then (with none there) the upload of this
        machine's.
        """
        odd = Path(self.tmp) / "o#dd?%41"
        local_db = odd / "laptop" / ".kiss" / "history.db"
        remote_db = odd / "server" / ".kiss" / "history.db"
        for directory in (local_db.parent, remote_db.parent, odd / "tmp"):
            directory.mkdir(parents=True)
        self.env.update(
            KISS_HOME=str(local_db.parent), REMOTE_HOME=str(odd / "server"), TMPDIR=str(odd / "tmp")
        )
        _make_db(local_db, ["L1"])
        _make_db(remote_db, ["R1"])

        for whole in (None, local_db, remote_db):
            with self.subTest(sent_whole_to=whole and whole.parent.parent.name):
                for trio in whole.parent.glob("history.db*") if whole else ():
                    trio.unlink()
                result = self._sync(_LAPTOP, _SERVER)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(sorted(_tasks(local_db)), ["L1", "R1"])
                self.assertEqual(sorted(_tasks(remote_db)), ["L1", "R1"])

    def test_a_live_local_task_is_not_mistaken_for_remote_work(self) -> None:
        """The deploy task itself must not make the final restart refuse.

        ``rsorcar`` can be launched by a Sorcar task.  Its database sync runs
        while that task is still writing events.  Shipping the unfinished row
        to the server makes the final remote safety probe report a new live
        *remote* task, even though the task is running on this machine, and
        every such deployment aborts just before restarting the service.
        Finished work should travel now; live work can travel on the next run.
        """
        _make_db(self.local_db, ["DONE"], work_dir=_LAPTOP, events=1)
        con = _connect(self, self.local_db, events=True)
        con.execute("UPDATE task_history SET end_ts = ? WHERE id = 'DONE'", (time.time(),))
        con.execute(
            "INSERT INTO task_history(id, timestamp, task, work_dir, has_events)"
            " VALUES ('LIVE', ?, 'the deploy itself', ?, 1)",
            (time.time(), _LAPTOP),
        )
        con.execute(
            "INSERT INTO events(task_id, seq, event_json, timestamp)"
            " VALUES ('LIVE', 0, '{}', ?)",
            (time.time(),),
        )
        con.commit()
        con.close()
        _make_db(self.remote_db, ["REMOTE"], work_dir=_SERVER)

        result = self._sync(_LAPTOP, _SERVER)

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(sorted(_tasks(self.remote_db)), ["DONE", "REMOTE"])
        self.assertEqual(sorted(_tasks(self.local_db)), ["DONE", "LIVE", "REMOTE"])
        self.assertIn("Held back 1 task(s) still in flight", result.stdout)

    def test_the_remotes_tasks_arrive_pointing_at_this_checkout(self) -> None:
        """Imported tasks must point at a directory that exists here.

        Both machines have the project at their own path, so each side's
        tasks have to be translated on the way in — the checkout itself
        and everything under it (the agent does most of its work in
        ``.kiss-worktrees/``), while directories outside the project are
        left alone.  Neither live database may be rewritten in the
        process: each keeps recording its own paths.
        """
        _make_db(self.local_db, ["L1"], work_dir=f"{_LAPTOP}/.kiss-worktrees/w")
        _make_db(self.remote_db, ["R1"], work_dir=_SERVER)
        con = _connect(self, self.remote_db)
        con.execute(
            "INSERT INTO task_history(id, timestamp, task, work_dir)"
            " VALUES ('R2', 1.0, 'elsewhere', '/home/ubuntu/other')"
        )
        con.execute(
            "INSERT INTO task_history(id, timestamp, task, work_dir)"
            " VALUES ('R3', 1.0, 'lookalike', '/home/ubuntu/kiss_ai')"
        )
        con.commit()
        con.close()

        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)

        here = _tasks(self.local_db)
        self.assertEqual(here["R1"], _LAPTOP)
        self.assertEqual(here["R2"], "/home/ubuntu/other")
        self.assertEqual(here["R3"], "/home/ubuntu/kiss_ai")
        self.assertEqual(here["L1"], f"{_LAPTOP}/.kiss-worktrees/w")
        there = _tasks(self.remote_db)
        self.assertEqual(there["L1"], f"{_SERVER}/.kiss-worktrees/w")
        self.assertEqual(there["R1"], _SERVER, "the remote's own row was rewritten")

    def test_project_paths_with_an_apostrophe_are_relocated_both_ways(
        self,
    ) -> None:
        """A user name such as ``o'brien`` puts an apostrophe into the path.

        The remote's rows are re-pointed on the remote, so both project
        directories travel there as arguments on an ssh command line.
        Quoted wrongly, the apostrophe ends the quoting early: the remote
        shell chokes on the rest of the path (or runs it), the relocation
        is skipped, and the remote's tasks never arrive here.
        """
        laptop = "/Users/o'brien/ksen's work/kiss"
        server = "/home/o'brien/kiss"
        _make_db(self.local_db, ["L1"], work_dir=f"{laptop}/.kiss-worktrees/w")
        _make_db(self.remote_db, ["R1"], work_dir=server)
        con = _connect(self, self.remote_db)
        con.execute(
            "INSERT INTO task_history(id, timestamp, task, work_dir)"
            " VALUES ('R2', 1.0, 'elsewhere', ?)",
            ("/home/o'brien/other",),
        )
        con.commit()
        con.close()

        result = self._sync(laptop, server)

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("Could not re-point", result.stdout + result.stderr)
        here = _tasks(self.local_db)
        self.assertEqual(here["R1"], laptop)
        self.assertEqual(here["R2"], "/home/o'brien/other")
        self.assertEqual(here["L1"], f"{laptop}/.kiss-worktrees/w")
        there = _tasks(self.remote_db)
        self.assertEqual(there["L1"], f"{server}/.kiss-worktrees/w")
        self.assertEqual(there["R1"], server, "the remote's own row was rewritten")

    def test_the_events_of_the_remotes_tasks_travel_back(self) -> None:
        """A task without its events replays as an empty transcript."""
        _make_db(self.local_db, ["L1"], events=2)
        _make_db(self.remote_db, ["R1"], events=5)

        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)

        self.assertEqual(_event_seqs(self.local_db, "R1"), [0, 1, 2, 3, 4])
        self.assertEqual(_event_seqs(self.local_db, "L1"), [0, 1])
        self.assertEqual(_event_seqs(self.remote_db, "L1"), [0, 1])
        self.assertEqual(_event_seqs(self.remote_db, "R1"), [0, 1, 2, 3, 4])

    def test_a_second_sync_moves_nothing(self) -> None:
        """Re-pointed paths must not make every row look new every time."""
        _make_db(self.local_db, ["L1"], work_dir=_LAPTOP, events=3)
        _make_db(self.remote_db, ["R1"], work_dir=_SERVER, events=3)

        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)
        again = self._sync(_LAPTOP, _SERVER)
        self.assertEqual(again.returncode, 0, again.stderr)

        idle = "0 task row(s) added, 0 event row(s) added"
        self.assertEqual(again.stdout.count(idle), 2, again.stdout)
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1", "R1"])
        self.assertEqual(sorted(_tasks(self.remote_db)), ["L1", "R1"])

    def test_a_task_known_to_both_sides_is_never_rewritten(self) -> None:
        """Task rows are immutable: each machine keeps its own copy.

        Ids are unique and a task row is never modified after creation,
        so two copies of one id are the same task; nothing has to travel
        and neither database's row is touched.
        """
        _make_db(self.local_db, ["T"], steps=3)
        _make_db(self.remote_db, ["T"], steps=17)

        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)

        self.assertEqual(_steps(self.local_db, "T"), 3)
        self.assertEqual(_steps(self.remote_db, "T"), 17)

    def test_a_favourite_marked_here_survives_the_sync(self) -> None:
        """A flag set on a row this machine already has is never reverted."""
        _make_db(self.local_db, ["T"], steps=5)
        _make_db(self.remote_db, ["T"], steps=5)
        con = _connect(self, self.local_db)
        con.execute("UPDATE task_history SET is_favorite = 1 WHERE id = 'T'")
        con.commit()
        con.close()

        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)

        con = _connect(self, self.local_db, read_only=True)
        favourite = con.execute(
            "SELECT is_favorite FROM task_history WHERE id = 'T'"
        ).fetchone()[0]
        con.close()
        self.assertEqual(favourite, 1)

    def test_neither_side_overwrites_the_other_at_equal_progress(self) -> None:
        """Two copies of one task that differ without either being ahead.

        Whatever each machine last recorded about the task stays there:
        a sync that cannot tell which version is newer must not pick one
        and destroy the other.
        """
        _make_db(self.local_db, ["T"], steps=4)
        _make_db(self.remote_db, ["T"], steps=4)
        for database, note in ((self.local_db, "here"), (self.remote_db, "there")):
            con = _connect(self, database)
            con.execute("UPDATE task_history SET result = ? WHERE id = 'T'", (note,))
            con.commit()
            con.close()

        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)

        for database, note in ((self.local_db, "here"), (self.remote_db, "there")):
            con = _connect(self, database, read_only=True)
            kept = con.execute(
                "SELECT result FROM task_history WHERE id = 'T'"
            ).fetchone()[0]
            con.close()
            self.assertEqual(kept, note, database)

    def test_a_failed_pull_stops_the_sync_instead_of_replacing_anything(
        self,
    ) -> None:
        """The remote's rows must be here before its database is replaced.

        The remote's ``events`` table lacks the ``seq`` column the sync
        orders events by, so the pull cannot read what the remote has
        and nothing comes back.  A run that reported success and pushed
        on would leave the server's tasks nowhere but on the server — and
        the next fallback would bury them.
        """
        _make_db(self.local_db, ["L1"])
        con = _connect(self, self.remote_db)
        con.executescript(
            "CREATE TABLE task_history(id TEXT PRIMARY KEY, work_dir TEXT);"
            "CREATE TABLE events(task_id TEXT, event_json TEXT);"
            f"INSERT INTO task_history VALUES ('R1', '{_SERVER}');"
        )
        con.commit()
        con.close()

        result = self._sync(_LAPTOP, _SERVER)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Could not merge", result.stdout)
        self.assertIn("Refusing to replace", result.stdout)
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1"])
        self.assertEqual(sorted(_tasks(self.remote_db)), ["R1"])
        self.assertEqual(_backups(self.remote_kiss), [])

    def test_a_first_sync_that_cannot_snapshot_the_remote_brings_nothing(
        self,
    ) -> None:
        """With no database here, the remote's is downloaded whole from a snapshot.

        The snapshot cannot be written (a directory sits in its place), so
        nothing comes back, and the remote's database -- the only copy of
        its tasks -- is not replaced by this machine's.
        """
        _make_db(self.remote_db, ["R1"])
        (self.remote_kiss / "history.db.outgoing").mkdir()

        result = self._sync(_LAPTOP, _SERVER)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Could not snapshot", result.stdout)
        self.assertFalse(self.local_db.exists())
        self.assertEqual(sorted(_tasks(self.remote_db)), ["R1"])
        self.assertEqual(_backups(self.remote_kiss), [])

    def test_an_unreachable_remote_is_not_reported_as_synced(self) -> None:
        """Not knowing what is there is not the same as there being nothing.

        The probe cannot run, so the remote may well hold tasks this run
        should have brought back — including when this machine has no
        database of its own to show for the failure.
        """
        broken = Path(self.tmp) / "bin" / "ssh"
        broken.write_text("#!/bin/bash\nexit 255\n")
        broken.chmod(0o755)

        result = self._sync(_LAPTOP, _SERVER)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not in sync yet", result.stderr)
        self.assertFalse(self.local_db.exists())

    def test_a_sync_of_another_deploy_holds_the_remote_off(self) -> None:
        """Two deploys to one machine share its scratch files: one waits.

        Pass 1 leaves the remote's snapshot in ~/.kiss/history.db.outgoing and
        the full upload lands in ~/.kiss/history.db.incoming, at fixed names,
        and the disk check of another deploy removed them mid-transfer.  A
        sync holds ~/.kiss/history.db.sync.lock on the remote for its whole
        run; one that cannot take it in time changes nothing.
        """
        import fcntl  # POSIX-only, as the whole class

        _make_db(self.remote_db, ["R1"])
        lock_path = self.remote_kiss / "history.db.sync.lock"
        with open(lock_path, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.env["KISS_SYNC_LOCK_WAIT_TENTHS"] = "5"
            busy = self._sync(_LAPTOP, _SERVER)
        # A free lock may still take a loaded machine seconds to start holding.
        self.env["KISS_SYNC_LOCK_WAIT_TENTHS"] = "600"
        self.assertNotEqual(busy.returncode, 0)
        self.assertIn("Another deploy has been syncing the task database", busy.stdout)
        self.assertIn("not in sync yet", busy.stderr)
        self.assertFalse(self.local_db.exists())

        done = self._sync(_LAPTOP, _SERVER)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(sorted(_tasks(self.local_db)), ["R1"])
        # The sync let go of the lock when it ended.
        with open(lock_path, "a") as lock:
            deadline = time.monotonic() + 10
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    self.assertLess(time.monotonic(), deadline, "the sync kept its lock")
                    time.sleep(0.05)

    def test_a_sync_that_lost_the_remote_lock_leaves_the_scratch_files_alone(self) -> None:
        """Another taker of the lock writes over its token: the run stops touching the files.

        The lock's own connection can drop while the run's other commands
        still get through; whoever takes the lock then (a second sync, the
        disk check) owns the scratch files.  The fake ssh hands the lock
        over right before the download, and before the swap of an upload:
        it kills the run's lock holder and a second holder, a child of the
        test, takes the lock.  The second holder lets go once the run's
        restart of the web app is blocked waiting for the lock, which Linux
        shows in /proc/locks, or once the test opens its gate after the run.
        The run neither downloads, nor swaps, nor removes the files, and the
        web app it stopped is started only once the lock is free.
        """
        tmp = Path(self.tmp)
        ssh = tmp / "bin" / "ssh"
        lock = self.remote_kiss / "history.db.sync.lock"
        go, ready, released = tmp / "go", tmp / "ready", tmp / "released"
        gate, starts = tmp / "gate", tmp / "starts"
        # A restart blocked on the lock for longer than this gives up.
        self.env["KISS_SYNC_LOCK_WAIT_TENTHS"] = "600"
        # Linux lists a process blocked in flock(2) in /proc/locks as
        # "-> FLOCK ... maj:min:inode".  Elsewhere the wait cannot be seen:
        # the holder lets go at once and the order of the start is not checked.
        observable = Path("/proc/locks").exists()
        takeover = tmp / "takeover.py"
        # It marks its release while still holding the lock, so a start that
        # finds no mark ran under the second holder's lock.  A lock it cannot
        # take in 10 s makes it give up with status 1.
        takeover.write_text(
            "import fcntl, os, sys, time\n"
            "lock, go, ready, gate, released, observable = sys.argv[1:]\n"
            "def waited_on(ino):\n"
            "    with open('/proc/locks') as locks:\n"
            "        return any(l.split()[1] == '->' and f':{ino} ' in l for l in locks)\n"
            "while not os.path.exists(go):\n"
            "    if os.path.exists(gate):\n"
            "        sys.exit(2)\n"
            "    time.sleep(0.05)\n"
            "deadline = time.monotonic() + 10\n"
            "with open(lock, 'a') as f:\n"
            "    while True:\n"
            "        try:\n"
            "            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "            break\n"
            "        except BlockingIOError:\n"
            "            if time.monotonic() > deadline:\n"
            "                sys.exit(1)\n"
            "            time.sleep(0.05)\n"
            "    f.truncate(0); f.write('taken'); f.flush()\n"
            "    open(ready, 'w').close()\n"
            "    ino = os.fstat(f.fileno()).st_ino\n"
            "    while observable == '1' and not (os.path.exists(gate) or waited_on(ino)):\n"
            "        time.sleep(0.05)\n"
            "    open(released, 'w').close()\n"
        )
        systemctl = tmp / "bin" / "systemctl"
        # Decided on entry: "during" is a start that did not wait for the lock.
        systemctl.write_text(
            f'#!/bin/bash\n[ "$2" = start ] || exit 0\n'
            f'{{ [ -e "{released}" ] && echo after || echo during; }} >> "{starts}"\n'
        )
        pid = tmp / "holder.pid"
        for trigger in ("gzip -1 -c", "EXPECTED="):
            for marker in (go, ready, released, gate):
                marker.unlink(missing_ok=True)
            ssh.write_text(FAKE_SSH.replace("exec bash", f"""\
case "$*" in *token_hex*) echo $$ > "{pid}" ;; esac
case "$*" in *"{trigger}"*)
    pkill -9 -P "$(cat "{pid}")"; kill -9 "$(cat "{pid}")"
    touch "{go}"
    for _ in $(seq 300); do [ -e "{ready}" ] && break; sleep 0.05; done
    [ -e "{ready}" ] || exit 1 ;;
esac
exec bash"""))
            if trigger == "EXPECTED=":
                self.remote_db.unlink()
                _make_db(self.local_db, ["L1"])
            else:
                _make_db(self.remote_db, ["R1"])
            taker = subprocess.Popen(
                [sys.executable, str(takeover), str(lock), str(go), str(ready),
                 str(gate), str(released), "1" if observable else "0"],
                stdin=subprocess.DEVNULL,
            )
            try:
                result = self._sync(_LAPTOP, _SERVER)
                # The second holder lets go before the next round starts.
                gate.touch()
                self.assertEqual(taker.wait(timeout=30), 0, "the second holder failed")
            finally:
                if taker.poll() is None:
                    taker.kill()
                taker.wait()
            self.assertTrue(ready.exists() and released.exists())
            self.assertNotEqual(result.returncode, 0, result.stdout)
            if trigger == "EXPECTED=":
                self.assertIn("The upload did not verify", result.stderr)
                self.assertFalse(self.remote_db.exists())
                self.assertTrue((self.remote_kiss / "history.db.incoming").exists())
                # One start, and only once the restart's wait made the holder let go.
                recorded = starts.read_text().split()
                self.assertEqual(len(recorded), 1, recorded)
                if observable:
                    self.assertEqual(recorded, ["after"])
            else:
                self.assertIn("Downloading the task database from", result.stdout)
                self.assertFalse(self.local_db.exists())
                self.assertTrue((self.remote_kiss / "history.db.outgoing").exists())

    def test_a_half_answered_probe_counts_as_no_answer(self) -> None:
        """A connection that dies mid-command must not look like a reply.

        ssh can print a line and then fail, which used to leave the
        probe's answer and the failure marker concatenated — a value no
        branch recognised, and so one that quietly meant "nothing to
        bring back".
        """
        _make_db(self.remote_db, ["R1"])
        probed = Path(self.tmp) / "probed"
        # Only the database probe half-answers; the lock and the adoption go through.
        (Path(self.tmp) / "bin" / "ssh").write_text(FAKE_SSH.replace("exec bash", f"""\
if [ "$*" = "python3 -" ]; then
    touch {shlex.quote(str(probed))}; echo ok; exit 255
fi
exec bash"""))

        result = self._sync(_LAPTOP, _SERVER)

        self.assertTrue(probed.exists(), result.stdout + result.stderr)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Could not read the task database", result.stdout)
        self.assertEqual(sorted(_tasks(self.remote_db)), ["R1"])

    def test_a_shape_the_relocation_cannot_read_changes_nothing(self) -> None:
        """A translation that fails must not let raw paths through.

        ``WITHOUT ROWID`` leaves ``task_history`` with no rowid to
        address rows by, so the relocation fails on both machines.
        Merging the untranslated snapshots would write each machine's
        paths over the other's; the sync stops with both databases as
        they were.
        """
        for database, task_id, work_dir in (
            (self.local_db, "L1", _LAPTOP), (self.remote_db, "R1", _SERVER)
        ):
            con = _connect(self, database)
            con.execute(
                "CREATE TABLE task_history(id TEXT PRIMARY KEY, work_dir TEXT)"
                " WITHOUT ROWID"
            )
            con.execute("CREATE TABLE events(task_id TEXT, seq INTEGER)")
            con.execute(
                "INSERT INTO task_history(id, work_dir) VALUES (?, ?)",
                (task_id, work_dir),
            )
            con.commit()
            con.close()

        result = self._sync(_LAPTOP, _SERVER)

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(_tasks(self.local_db), {"L1": _LAPTOP})
        self.assertEqual(_tasks(self.remote_db), {"R1": _SERVER})
        self.assertEqual(_backups(self.remote_kiss), [])

    def test_this_machines_database_is_never_replaced(self) -> None:
        """The pull merges in place, so a local web app keeps its file."""
        _make_db(self.local_db, ["L1"])
        _make_db(self.remote_db, ["R1"])
        inode = self.local_db.stat().st_ino

        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)

        self.assertEqual(self.local_db.stat().st_ino, inode)

    def test_no_snapshot_is_left_behind_on_the_remote(self) -> None:
        """A second copy of the database must not squat on the server."""
        _make_db(self.local_db, ["L1"])
        _make_db(self.remote_db, ["R1"])

        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)

        self.assertFalse((self.remote_kiss / "history.db.outgoing").exists())
        self.assertFalse((self.remote_kiss / "history.db.incoming").exists())

    def test_a_first_sync_here_downloads_the_remotes_database(self) -> None:
        """A machine with no history yet still ends up with the server's."""
        _make_db(self.remote_db, [f"R{i}" for i in range(30)], work_dir=_SERVER)
        self.assertFalse(self.local_db.exists())

        result = self._sync(_LAPTOP, _SERVER)
        self.assertEqual(result.returncode, 0, result.stderr)

        here = _tasks(self.local_db)
        self.assertEqual(len(here), 30)
        self.assertEqual(here["R7"], _LAPTOP)
        self.assertEqual(len(_tasks(self.remote_db)), 30)
        self.assertEqual(_backups(self.remote_kiss), [])

    def test_a_remote_without_a_database_gets_this_machines(self) -> None:
        """First deploy: there is nothing to bring back, only to send."""
        _make_db(self.local_db, ["L1", "L2"], work_dir=_LAPTOP)

        result = self._sync(_LAPTOP, _SERVER)
        self.assertEqual(result.returncode, 0, result.stderr)

        self.assertEqual(_tasks(self.remote_db), {"L1": _SERVER, "L2": _SERVER})
        self.assertEqual(_backups(self.remote_kiss), [])

    def test_machines_of_one_user_are_never_asked_whose_the_tasks_are(self) -> None:
        """Neither a whole download nor a whole upload has sync_db.py look for other users.

        That question is for a machine that keeps ``own-rows.json``
        beside its history; without the file the remote gets the
        commands it got before there was one to look for.
        """
        log = Path(self.tmp) / "ssh.log"
        (Path(self.tmp) / "bin" / "ssh").write_text(
            FAKE_SSH.replace(
                "exec bash", f'printf "%s\\n" "$*" >> {shlex.quote(str(log))}\nexec bash')
        )
        _make_db(self.remote_db, ["R1"], work_dir=_SERVER)

        download = self._sync(_LAPTOP, _SERVER)
        self.remote_db.unlink()
        upload = self._sync(_LAPTOP, _SERVER)

        for result in (download, upload):
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertNotIn("other people", result.stdout)
        self.assertIn("Task database created at", download.stdout)
        self.assertIn("Task database replaced on", upload.stdout)
        asked = log.read_text()
        self.assertIn("systemctl --user stop kiss-web.service", asked)
        self.assertNotIn("_own_rows", asked)
        self.assertEqual(_tasks(self.remote_db), {"R1": _SERVER})

    def test_a_remote_that_cannot_be_made_ready_for_the_upload_stops_the_run(self) -> None:
        """What is left of an earlier upload cannot be removed: nothing is uploaded over it."""
        _make_db(self.local_db, ["L1"], work_dir=_LAPTOP)
        stuck = self.remote_kiss / "history.db.incoming"
        stuck.mkdir()
        (stuck / "kept").touch()

        result = self._sync(_LAPTOP, _SERVER)

        self.assertEqual(result.returncode, 1)
        self.assertIn("Could not prepare user@example.com for the upload.", result.stderr)
        self.assertFalse(self.remote_db.exists())
        self.assertTrue((stuck / "kept").exists())

    def test_a_machines_projects_stay_on_it_when_its_whole_database_travels(self) -> None:
        """Projects are a machine's own, and their settings can hold API keys.

        A first sync moves a whole database, to the server or from it.
        The copy that leaves has no project in it, no chat marked as in
        one, and the key nowhere in its bytes; the machine it left keeps
        all three.

        So are what its guests share and whose each chat is: the copy
        that leaves holds no share, no word on the owner of a chat (the
        other machine works that out from the chat's tasks) and the
        guest's address nowhere in its bytes.

        So are its scheduled jobs (the ``cron`` table): one that
        travelled would fire on both machines.  The copy that leaves
        holds no job and its prompt nowhere in its bytes.

        So are the messages that wait in a chat for its owner's answer
        (audit K1-2: the owner's travelled, and waited on the other
        machine as its owner's).
        """
        _make_db(self.local_db, ["L1"], work_dir=_LAPTOP, chat_id="C")
        _add_project(self.local_db, "C")
        _add_share(self.local_db, "C")
        _add_job(self.local_db, "J1")
        _add_waiting_message(self.local_db, "C")
        result = self._sync(_LAPTOP, _SERVER)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(_tasks(self.remote_db), {"L1": _SERVER})
        self.assertEqual(_waiting(self.remote_db), [])
        self.assertEqual(_files_holding(self.remote_kiss, _WAITING), [])
        self.assertEqual(_waiting(self.local_db), ["C"])
        self.assertEqual(_projects(self.remote_db), ([], []))
        self.assertEqual(_files_holding(self.remote_kiss, _PROJECT_KEY), [])
        self.assertEqual(_projects(self.local_db), (["P1"], ["C"]))
        self.assertEqual(_shares(self.remote_db), ([], []))
        self.assertEqual(_files_holding(self.remote_kiss, _GUEST), [])
        self.assertEqual(_shares(self.local_db), (["C"], ["C"]))
        self.assertEqual(_jobs(self.remote_db), [])
        self.assertEqual(_files_holding(self.remote_kiss, _JOB_PROMPT), [])
        self.assertEqual(_jobs(self.local_db), ["J1"])

        # The other way: the server has the project, this machine no database.
        shutil.rmtree(self.local_kiss)
        self.local_kiss.mkdir()
        _add_project(self.remote_db, "D")
        _add_share(self.remote_db, "D")
        _add_job(self.remote_db, "J2")
        _add_waiting_message(self.remote_db, "D")
        result = self._sync(_LAPTOP, _SERVER)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(_tasks(self.local_db), {"L1": _LAPTOP})
        self.assertEqual(_waiting(self.local_db), [])
        self.assertEqual(_files_holding(self.local_kiss, _WAITING), [])
        self.assertEqual(_waiting(self.remote_db), ["D"])
        self.assertEqual(_projects(self.local_db), ([], []))
        self.assertEqual(_files_holding(self.local_kiss, _PROJECT_KEY), [])
        self.assertEqual(_projects(self.remote_db), (["P1"], ["D"]))
        self.assertEqual(_shares(self.local_db), ([], []))
        self.assertEqual(_files_holding(self.local_kiss, _GUEST), [])
        self.assertEqual(_shares(self.remote_db), (["D"], ["D"]))
        self.assertEqual(_jobs(self.local_db), [])
        self.assertEqual(_files_holding(self.local_kiss, _JOB_PROMPT), [])
        self.assertEqual(_jobs(self.remote_db), ["J2"])

    def test_a_database_whose_projects_cannot_be_taken_out_does_not_travel(self) -> None:
        """A copy that may still hold a project's API keys is not sent, either way."""
        _make_db(self.remote_db, ["R1"])
        con = _connect(self, self.remote_db)
        con.execute("DROP TABLE projects")
        con.execute("CREATE VIEW projects AS SELECT 'P1' AS id")  # rows cannot be deleted from it
        con.commit()
        con.close()
        result = self._sync(_LAPTOP, _SERVER)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("projects out of its snapshot", result.stdout)
        self.assertFalse(self.local_db.exists())

        shutil.move(self.remote_db, self.local_db)
        result = self._sync(_LAPTOP, _SERVER)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Could not snapshot", result.stderr)
        self.assertFalse(self.remote_db.exists())

    def test_neither_machine_having_a_database_is_not_an_error(self) -> None:
        """Nothing to sync is a fine outcome, not a failed deploy."""
        result = self._sync(_LAPTOP, _SERVER)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("nothing to send", result.stdout)
        self.assertFalse(self.remote_db.exists())

    def test_an_unreadable_remote_database_still_receives_this_machines(
        self,
    ) -> None:
        """There is nothing to pull from a corrupt file, but plenty to push."""
        self.remote_db.write_bytes(b"this is not a database")
        _make_db(self.local_db, ["L1"])

        result = self._sync(_LAPTOP, _SERVER)
        self.assertEqual(result.returncode, 0, result.stderr)

        self.assertEqual(sorted(_tasks(self.remote_db)), ["L1"])
        # The unreadable file was moved aside, never deleted.
        kept = _backups(self.remote_kiss)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].read_bytes(), b"this is not a database")

    def test_a_second_replacement_keeps_the_first_backup_too(self) -> None:
        """A backup may be the only copy left, so it is never written over."""
        _make_db(self.local_db, ["L1"])
        self.remote_db.write_bytes(b"corrupt one")
        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)
        self.remote_db.write_bytes(b"corrupt two")

        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)

        self.assertEqual(
            sorted(p.read_bytes() for p in _backups(self.remote_kiss)),
            [b"corrupt one", b"corrupt two"],
        )

    def test_a_remote_database_that_is_locked_is_not_an_unreadable_one(self) -> None:
        """What SQLite cannot get into may hold every task: the sync stops and says why.

        Any error of the probe used to mean ``unreadable``: a history that a
        writer kept locked for longer than SQLite waits was set aside and
        replaced by this machine's, and the sync reported success.
        """
        _make_db(self.remote_db, ["R1"], work_dir=_SERVER)
        _make_db(self.local_db, ["L1"], work_dir=_LAPTOP)
        writer = _connect(self, self.remote_db)
        writer.execute("BEGIN EXCLUSIVE")

        result = self._sync(_LAPTOP, _SERVER)
        writer.rollback()

        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(
            f"Could not read the task database on user@example.com"
            f" ({self.remote_db}: database is locked).",
            result.stderr,
        )
        self.assertEqual(sorted(_tasks(self.remote_db)), ["R1"])
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1"])
        self.assertEqual(_backups(self.remote_kiss), [])

    def test_a_history_behind_a_link_that_cannot_be_followed_is_not_a_missing_one(self) -> None:
        """A link to a disk that is not there is not "no history yet", on either machine.

        ``missing`` had the upload take the name from the history the link
        leads to, with no copy kept; here the download took it the same way.
        """
        _make_db(self.local_db, ["L1"], work_dir=_LAPTOP)
        self.remote_db.symlink_to(self.remote_home / "unmounted" / "history.db")

        result = self._sync(_LAPTOP, _SERVER)

        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(f"({self.remote_db}: No such file or directory).", result.stderr)
        self.assertTrue(self.remote_db.is_symlink())

        self.remote_db.unlink()
        _make_db(self.remote_db, ["R1"], work_dir=_SERVER)
        self.local_db.unlink()
        self.local_db.symlink_to(self.local_kiss / "unmounted" / "history.db")

        result = self._sync(_LAPTOP, _SERVER)

        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(f"{self.local_db} is a link that leads to no file", result.stderr)
        self.assertTrue(self.local_db.is_symlink())
        self.assertEqual(sorted(_tasks(self.remote_db)), ["R1"])

    def test_histories_no_program_has_open_are_read_by_the_computers_own_python3(self) -> None:
        """A closed WAL database has no ``-wal`` file, which a Mac's own python3 does not create.

        Its read-only connection failed with "unable to open database file".
        The renaming of the laptop's ``sorcar.db`` died of it, and the
        server's history was taken for an unreadable one: set aside and
        replaced by the laptop's, with the sync reporting success.  Run
        under that python3 whichever ``python3`` is first on ``PATH``;
        elsewhere the computer's own creates the file, and this is one more
        sync that has to merge.
        """
        self._use_system_python3()
        legacy = self.local_kiss / "sorcar.db"
        _make_db(legacy, ["L1"], work_dir=_LAPTOP)
        _make_db(self.remote_db, ["R1", "R2"], work_dir=_SERVER)
        for database in (legacy, self.remote_db):
            with closing(db_files.connect(database)) as con:
                con.execute("PRAGMA journal_mode=WAL")  # of the history file and its events file
            for file in (database, Path(db_files.events_db_path(database))):
                self.assertEqual(file.read_bytes()[18:20], b"\x02\x02", file)  # a WAL database
                self.assertFalse(file.with_name(file.name + "-wal").exists(), file)

        result = self._sync(_LAPTOP, _SERVER)

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(os.readlink(legacy), "history.db")
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1", "R1", "R2"])
        self.assertEqual(sorted(_tasks(self.remote_db)), ["L1", "R1", "R2"])
        self.assertEqual(_backups(self.remote_kiss), [])

    def test_a_replacement_keeps_the_previous_databases_wal_as_well(self) -> None:
        """The -wal holds committed pages the main file does not have yet."""
        _make_db(self.local_db, ["L1"])
        _make_db(self.remote_db, [], work_dir=_SERVER)
        # A web app on the server, holding the database open — which is why
        # the -wal is there at all: SQLite folds it away on the last close.
        # Dropping ``events`` makes the remote unmergeable, which is what
        # sends the push down its wholesale path.
        live = _connect(self, self.remote_db, events=True)
        live.execute("PRAGMA journal_mode=WAL")
        live.execute("DROP TABLE events")
        live.execute(
            "INSERT INTO task_history(id, timestamp, task, work_dir)"
            " VALUES ('R1', 1.0, 'only in the wal', ?)",
            (_SERVER,),
        )
        live.commit()
        self.assertTrue((self.remote_kiss / "history.db-wal").exists())

        try:
            result = self._sync(_LAPTOP, _SERVER)
            self.assertEqual(result.returncode, 0, result.stderr)
        finally:
            live.close()

        self.assertEqual(sorted(_tasks(self.remote_db)), ["L1"])
        kept = _backups(self.remote_kiss)
        self.assertEqual(len(kept), 1)
        self.assertEqual(sorted(_tasks(kept[0])), ["R1"])
        self.assertFalse((self.remote_kiss / "history.db-wal").exists())

    def test_a_database_of_two_files_is_replaced_and_kept_as_the_pair_it_is(self) -> None:
        """The upload is one file that holds its events; what it replaces is kept as both files.

        Dropping ``events`` from the remote's events file makes the remote
        unmergeable, which is what sends the push down its wholesale path;
        the file still holds a row of another of its tables.
        """
        _make_db(self.local_db, ["L1"], work_dir=_LAPTOP, events=3)
        _make_db(self.remote_db, ["R1"], work_dir=_SERVER)
        for path in (self.local_db, self.remote_db):
            _finish_tasks(path)
        con = _connect(self, self.remote_db, events=True)
        con.execute("INSERT INTO stub_transcripts VALUES ('R1', 0, 1)")
        con.execute("DROP TABLE events")
        con.commit()
        con.close()
        archive = [self.remote_kiss / "history.old.db", self.remote_kiss / "events.old.db"]
        for path in archive:
            path.write_bytes(b"the archive: " + path.name.encode())
        sent = _event_rows(self.local_db)

        result = self._sync(_LAPTOP, _SERVER)

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # The snapshot of the two files here is one database, complete in itself ...
        declared = _declared(self.remote_db)
        self.assertTrue(declared["events"].startswith("table "), declared["events"])
        self.assertIn("task_id TEXT NOT NULL REFERENCES task_history(id)", declared["events"])
        self.assertLessEqual(
            {"idx_ev_task_id", "idx_ev_task_seq", "replayed_journals", "stub_transcripts"},
            set(declared),
        )
        self.assertFalse((self.remote_kiss / "events.db").exists())
        self.assertEqual(_event_rows(self.remote_db), sent)
        # ... and the pair it replaced is kept under one stamp, a database still.
        (kept,) = _backups(self.remote_kiss)
        events_kept = Path(db_files.events_db_path(kept))
        self.assertEqual(events_kept.name, kept.name.replace("history", "events", 1))
        self.assertIn(f"~/.kiss/{kept.name} and ~/.kiss/{events_kept.name}", result.stdout)
        self.assertEqual(sorted(_tasks(kept)), ["R1"])
        con = _connect(self, kept, read_only=True, events=True)
        self.assertEqual(con.execute("SELECT task_id FROM stub_transcripts").fetchall(), [("R1",)])
        con.close()
        for path in archive:
            self.assertEqual(path.read_bytes(), b"the archive: " + path.name.encode())

    def test_a_first_download_brings_the_events_of_a_remote_that_keeps_two_files(self) -> None:
        """The snapshot is one file with the events of its tasks in it, and of no other task.

        Its tasks and their events are of one moment, whatever is committed
        there while it is made.  What is here without a history file is kept
        under names of its own: an events file, and the -wal and -shm of a
        history file that is gone, which SQLite would read into the one arriving.
        """
        _make_db(self.remote_db, ["R1"], work_dir=_SERVER, events=2)
        _finish_tasks(self.remote_db)
        con = _connect(self, self.remote_db, events=True)
        con.execute(
            "INSERT INTO events(task_id, seq, event_json, timestamp)"
            " VALUES ('NO-ROW', 0, '{}', 1.0)"
        )
        con.commit()
        con.close()
        orphans = {
            name: f"{name}, left here without its history".encode()
            for name in ("events.db", "events.db-wal", "history.db-wal", "history.db-shm")
        }
        for name, left in orphans.items():
            (self.local_kiss / name).write_bytes(left)
        # Names of the next minutes that an earlier run kept something under.
        earlier = [
            self.local_kiss / time.strftime(
                "history.db.replaced-%Y%m%dT%H%M%SZ-wal", time.gmtime(time.time() + ahead)
            )
            for ahead in range(-2, 300)
        ]
        for path in earlier:
            path.write_bytes(b"kept by an earlier run")
        (self.remote_kiss / "history.db.outgoing-shm").write_bytes(b"left by a run that died")
        holding = threading.Event()
        replay = threading.Thread(
            target=_replay_once_the_history_is_copied, args=(self.remote_db, holding)
        )
        replay.start()
        self.assertTrue(holding.wait(60))

        result = self._sync(_LAPTOP, _SERVER)
        replay.join(120)

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # The snapshot waited for the transaction that held the locks: all of it arrived,
        # the row and the events it rewrote, and not the row of before it with them.
        after = (7, [("R1", 0), ("R1", 1), ("R1", 2)])
        for path in (self.remote_db, self.local_db):
            rows = [row[1:] for row in _event_rows(path) if row[1] != "NO-ROW"]
            self.assertEqual((_steps(path, "R1"), rows), after, path)
        self.assertEqual(len(_event_rows(self.local_db)), 3)
        self.assertEqual(len(_event_rows(self.remote_db)), 4)
        # A database and its own snapshot are summarised alike: by the events of their tasks.
        self.assertEqual(_event_fields(self.local_db), _event_fields(self.remote_db))
        self.assertEqual({path.read_bytes() for path in earlier}, {b"kept by an earlier run"})
        kept = {
            re.sub(r"\.replaced-\w+\+", "", path.name): path
            for path in set(self.local_kiss.glob("*.replaced-*")) - set(earlier)
        }
        self.assertEqual({name: path.read_bytes() for name, path in kept.items()}, orphans)
        for path in kept.values():
            self.assertIn(f"kept: {path}.", result.stdout)
        self.assertFalse((self.remote_kiss / "history.db.outgoing").exists())

    def test_a_first_download_that_cannot_be_put_in_place_moves_nothing_aside(self) -> None:
        """A rename that fails, of what is here or of the file arriving, undoes the ones made.

        Left half-done, an events file stood there without the -wal that holds its rows.
        """
        _make_db(self.remote_db, ["R1"], work_dir=_SERVER)
        _finish_tasks(self.remote_db)
        orphans = {
            name: f"{name}, left here without its history".encode()
            for name in ("events.db", "events.db-wal", "events.db-shm", "history.db-wal")
        }
        for name, left in orphans.items():
            (self.local_kiss / name).write_bytes(left)
        mv = Path(self.tmp) / "bin" / "mv"
        for refused in ("events.db-shm", "incoming.db"):
            with self.subTest(refused=refused):
                mv.write_text(
                    "#!/bin/bash\n"
                    f'if [[ "$1" == */{refused} ]]; then echo "mv: refused" >&2; exit 1; fi\n'
                    'exec /usr/bin/env PATH=/usr/bin:/bin mv "$@"\n'
                )
                mv.chmod(0o755)

                result = self._sync(_LAPTOP, _SERVER)

                self.assertNotEqual(result.returncode, 0)
                self.assertIn("mv: refused", result.stderr)
                self.assertIn("were left there", result.stdout)
                self.assertEqual(
                    {path.name: path.read_bytes() for path in self.local_kiss.iterdir()}, orphans
                )

    def test_a_replacement_that_fails_leaves_the_remote_its_events_file(self) -> None:
        """The step before the last cannot be taken: the pair there is under its names, whole.

        The script ended there with the events file renamed away from the
        history file it belongs to.
        """
        _make_db(self.local_db, ["L1"], work_dir=_LAPTOP)
        _make_db(self.remote_db, ["R1"], work_dir=_SERVER)
        for path in (self.local_db, self.remote_db):
            _finish_tasks(path)
        con = _connect(self, self.remote_db, events=True)
        con.execute("INSERT INTO stub_transcripts VALUES ('R1', 0, 1)")
        con.execute("DROP TABLE events")  # unmergeable: the push replaces the pair
        con.commit()
        con.close()
        events = (self.remote_kiss / "events.db").read_bytes()
        (self.remote_kiss / "sorcar-local.json").mkdir()  # what ``rm -f`` cannot remove

        result = self._sync(_LAPTOP, _SERVER)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("the previous one is still here", result.stderr)
        self.assertEqual(sorted(_tasks(self.remote_db)), ["R1"])
        self.assertEqual((self.remote_kiss / "events.db").read_bytes(), events)
        self.assertEqual(list(self.remote_kiss.glob("events.db.replaced-*")), [])

    def test_a_remote_events_file_that_cannot_be_read_is_reported_as_the_history_file_is(
        self,
    ) -> None:
        """``unreadable``, not ``incompatible``: the pair is replaced, and kept as it was."""
        _make_db(self.remote_db, ["R1"], work_dir=_SERVER)
        (self.remote_kiss / "events.db").write_bytes(b"this is not a database")
        _make_db(self.local_db, ["L1"], work_dir=_LAPTOP)
        _finish_tasks(self.local_db)

        result = self._sync(_LAPTOP, _SERVER)

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("The database on user@example.com is unreadable", result.stdout)
        self.assertEqual(sorted(_tasks(self.remote_db)), ["L1"])
        (kept,) = _backups(self.remote_kiss)
        self.assertEqual(sorted(_tasks(kept)), ["R1"])
        self.assertEqual(
            Path(db_files.events_db_path(kept)).read_bytes(), b"this is not a database"
        )

    def test_a_remote_history_whose_events_file_is_gone_is_left_as_it_is(self) -> None:
        """Its history file holds every task of that machine and what each cost.

        The web app there makes the events file again when it starts, so
        the database is not one to replace by this machine's: the sync
        ends with both as they were.  A history of an earlier release,
        which never had such a file, is merged into as before.
        """
        _make_db(self.remote_db, ["R1"], work_dir=_SERVER, steps=7)
        _make_db(self.local_db, ["L1"], work_dir=_LAPTOP)
        for path in (self.local_db, self.remote_db):
            _finish_tasks(path)
        (self.remote_kiss / "events.db").unlink()
        history = self.remote_db.read_bytes()

        result = self._sync(_LAPTOP, _SERVER)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("the history beside it keeps its events in this file", result.stderr)
        self.assertIn("nothing was synced", result.stderr)
        self.assertEqual(self.remote_db.read_bytes(), history)
        self.assertFalse((self.remote_kiss / "events.db").exists())
        self.assertEqual(_backups(self.remote_kiss), [])
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1"])

        # The web app starts there: the file is back, and the two are merged.
        with closing(sqlite3.connect(self.remote_db)) as con:
            th._init_tables(con)
        result = self._sync(_LAPTOP, _SERVER)

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(sorted(_tasks(self.remote_db)), ["L1", "R1"])
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1", "R1"])
        self.assertEqual(_backups(self.remote_kiss), [])

    def _sync_with_an_older_release(self, older: Path, newer: Path) -> None:
        """Sync a database that is one file (*older*) with one that is two (*newer*)."""
        _make_db(self.local_db, ["L1"], work_dir=_LAPTOP, events=2)
        _make_db(self.remote_db, ["R1"], work_dir=_SERVER, events=3)
        for path in (self.local_db, self.remote_db):
            _finish_tasks(path)
        events_split.join_events_file(str(older))
        self.assertFalse(Path(db_files.events_db_path(older)).exists())

        result = self._sync(_LAPTOP, _SERVER)

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for path in (older, newer):
            self.assertEqual(_event_seqs(path, "L1"), [0, 1])
            self.assertEqual(_event_seqs(path, "R1"), [0, 1, 2])
        # Each is still what its release reads: the events in the one file, or beside it.
        self.assertTrue(_declared(older)["events"].startswith("table "))
        self.assertFalse(Path(db_files.events_db_path(older)).exists())
        self.assertTrue(_declared(newer)["events"].startswith("index "))

    def test_a_remote_of_an_older_release_is_one_file_and_stays_one(self) -> None:
        """Its events are in history.db itself; the rows travel both ways all the same."""
        self._sync_with_an_older_release(older=self.remote_db, newer=self.local_db)

    def test_this_machine_on_an_older_release_is_one_file_and_stays_one(self) -> None:
        """The same with the releases the other way round."""
        self._sync_with_an_older_release(older=self.local_db, newer=self.remote_db)

    def test_a_remote_one_release_behind_is_merged_both_ways(self) -> None:
        """The deploy syncs before it upgrades the remote, so the remote's
        table is routinely a column or two behind this machine's.  Neither
        pass refuses: the pull takes the remote's rows (the newer columns
        take their defaults, ``is_cron`` worked out from the rows' traces),
        and the push gives the remote the missing columns before adding
        the rows -- the same ``ALTER TABLE`` the upgraded web app would run.
        """
        _make_db(self.local_db, ["L1"])
        _make_db(self.remote_db, ["R1"])
        con = _connect(self, self.remote_db)
        (ddl,) = con.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'task_history'"
        ).fetchone()
        # Drop the column wherever it sits (later releases append columns after it).
        legacy_ddl = re.sub(r",\s*(?:--[^\n]*\n\s*)*is_cron INTEGER DEFAULT 0(?=\s*[,)])", "", ddl)
        self.assertNotIn("is_cron", legacy_ddl)
        con.executescript(f"DROP TABLE task_history; {legacy_ddl};")
        con.execute(
            "INSERT INTO task_history(id, timestamp, task, work_dir) VALUES"
            " ('R1', 1.0, 'task R1', ''),"
            " ('R-cron', 1.0, ?, '')",
            (cron_agent.PROMPT_PREAMBLE + "check the mail",),
        )
        con.commit()
        con.close()

        result = self._sync(_LAPTOP, _SERVER)

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("WARN", result.stdout)
        self.assertEqual(_backups(self.remote_kiss), [])
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1", "R-cron", "R1"])
        self.assertEqual(sorted(_tasks(self.remote_db)), ["L1", "R-cron", "R1"])
        for path in (self.local_db, self.remote_db):
            with closing(_open_read_only(path)) as con:
                self.assertEqual(
                    dict(con.execute("SELECT id, is_cron FROM task_history").fetchall()),
                    {"L1": 0, "R1": 0, "R-cron": 1},
                    path,
                )

    def test_a_remote_whose_rows_cannot_be_taken_is_left_alone(self) -> None:
        """Refusing beats replacing: the rows are still only on the server.

        A remote whose ``task_history`` has a column that cannot be added
        to this machine's table (``NOT NULL`` without a default -- no
        release adds such a column, so this is a database somebody
        changed by hand) can be neither pulled from nor merged into.
        Replacing it would leave its tasks in a backup file and in
        neither History panel, so the sync stops instead, changes
        nothing, and says so.
        """
        _make_db(self.local_db, ["L1"])
        _make_db(self.remote_db, [])
        con = _connect(self, self.remote_db)
        (ddl,) = con.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'task_history'"
        ).fetchone()
        drifted_ddl = ddl.rstrip().rstrip(")") + ",\n    drifted TEXT NOT NULL\n)"
        con.executescript(f"DROP TABLE task_history; {drifted_ddl};")
        con.execute(
            "INSERT INTO task_history(id, timestamp, task, drifted)"
            " VALUES ('R1', 1.0, 'task R1', 'x')"
        )
        con.commit()
        con.close()

        result = self._sync(_LAPTOP, _SERVER)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("NOT NULL column 'drifted' without a default", result.stderr)
        self.assertIn("Refusing to replace", result.stdout)
        self.assertEqual(sorted(_tasks(self.remote_db)), ["R1"])
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1"])
        self.assertEqual(_backups(self.remote_kiss), [])

    def test_the_history_panel_here_lists_the_remotes_tasks(self) -> None:
        """The pulled database is what this machine's History panel reads."""
        saved = redirect_db(self.remote_kiss)
        try:
            for i in range(7):
                th._add_task(f"server task {i}", "", {"work_dir": _SERVER})
        finally:
            restore_db(saved)
        saved = redirect_db(self.local_kiss)
        try:
            th._add_task("laptop task", "", {"work_dir": _LAPTOP})
        finally:
            restore_db(saved)
        # A task that has only started is held back; these have ended.
        _finish_tasks(self.remote_db)
        _finish_tasks(self.local_db)

        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)

        saved = redirect_db(self.local_kiss)
        try:
            listed = {str(e["task"]): str(e["work_dir"]) for e in th._load_history()}
        finally:
            restore_db(saved)
        self.assertEqual(len(listed), 8)
        self.assertEqual(listed["server task 3"], _LAPTOP)
        self.assertEqual(listed["laptop task"], _LAPTOP)

    def _run_two_tasks_and_archive_the_first(self, kiss_dir: Path, name: str) -> None:
        """Have the web app of *kiss_dir* run two tasks and archive the first, of $2.50."""
        saved = redirect_db(kiss_dir)
        try:
            for text in (f"{name} archived", f"{name} live"):
                task_id, _ = th._add_task(text)
                th._append_chat_event({"type": "text", "text": text}, task_id=task_id)
                th._save_task_result("done", task_id, success=True)
                th._save_task_extra({"endTs": int(time.time() * 1000)}, task_id=task_id)
                th._flush_chat_events()
                if text.endswith("archived"):
                    db = th._get_db()
                    db.execute("UPDATE task_history SET cost = 2.5 WHERE id = ?", (task_id,))
                    db.commit()
                    self.assertEqual(history_archive.run(now=time.time() + 45 * 86400).tasks, 1)
        finally:
            restore_db(saved)

    def test_a_first_sync_brings_what_the_remote_archived(self) -> None:
        """The whole copy a first sync downloads holds the remote's live files alone.

        The tasks of the chats that machine archived, and what they cost,
        come in the same run, by the merge that follows the copy.
        """
        self._run_two_tasks_and_archive_the_first(self.remote_kiss, "server")

        result = self._sync()

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Merging what user@example.com keeps in its archive", result.stdout)
        self.assertEqual(_costs(self.local_db), {"server archived": 2.5, "server live": 0.0})

    def test_a_first_upload_sends_what_this_machine_archived(self) -> None:
        """So does the whole copy sent to a machine that has no database."""
        self._run_two_tasks_and_archive_the_first(self.local_kiss, "laptop")

        result = self._sync()

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Merging what this machine keeps in its archive", result.stdout)
        self.assertEqual(_costs(self.remote_db), {"laptop archived": 2.5, "laptop live": 0.0})

    def test_an_archive_that_cannot_be_merged_is_said_and_the_copy_stays(self) -> None:
        """The whole copy is in place, and the run says that the machines are not in sync yet."""
        _make_db(self.remote_db, ["R1"])
        _finish_tasks(self.remote_db)
        (self.remote_kiss / "history.old.db").write_bytes(b"this is not a database")

        result = self._sync()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Could not bring here what user@example.com keeps", result.stdout)
        self.assertEqual(sorted(_tasks(self.local_db)), ["R1"])

        # The same for the copy this machine sends to a server that has no database.
        shutil.rmtree(self.remote_kiss)
        self.remote_kiss.mkdir()
        (self.local_kiss / "history.old.db").write_bytes(b"this is not a database")

        result = self._sync()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Could not send user@example.com what this machine keeps", result.stdout)
        self.assertEqual(sorted(_tasks(self.remote_db)), ["R1"])

    def test_both_machines_summarise_a_shared_chat_from_all_its_tasks(self) -> None:
        """A chat continued on both machines gets, on both, a summary covering both halves.

        ``chat_summaries`` is a cache neither machine maintained for the
        other's tasks (each holds a stale row), so the sync rebuilds the
        row from the merged tasks on each side -- on the server through the
        ssh bootstrap that ships the summary code along with the script.
        """
        _make_db(self.local_db, ["L1", "L2"], chat_id="shared")
        _make_db(self.remote_db, ["R1"], chat_id="shared")
        texts = {
            "L1": ("Write the introduction of the paper", 100.0, 100500),
            "R1": ("Then add the related work section", 200.0, 0),
            "L2": ("run the tests", 300.0, 300500),
        }
        for db in (self.local_db, self.remote_db):
            con = _connect(self, db)
            for task_id, (text, timestamp, start_ts) in texts.items():
                con.execute(
                    "UPDATE task_history SET task = ?, timestamp = ?, start_ts = ? WHERE id = ?",
                    (text, timestamp, start_ts, task_id),
                )
            con.execute(
                "INSERT INTO chat_summaries (chat_id, summary, last_launched) "
                "VALUES ('shared', 'stale', 1)"
            )
            con.commit()
            con.close()

        result = self._sync(_LAPTOP, _SERVER)
        self.assertEqual(result.returncode, 0, result.stderr)

        expected = [("shared", "Write the introduction of the paper", 300500)]
        self.assertEqual(_chat_summaries(self.local_db), expected)
        self.assertEqual(_chat_summaries(self.remote_db), expected)

    def test_a_task_deleted_here_is_deleted_there_and_stays_deleted(self) -> None:
        """A deletion travels; the deleted task does not come back.

        The user deletes a task from this machine's History panel after a
        sync has put it on both machines.  The next sync must carry the
        deletion to the server instead of bringing the task back from it,
        and a third sync must not resurrect it either.
        """
        _make_db(self.local_db, ["L1", "GONE"], events=2)
        _make_db(self.remote_db, ["R1"])
        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)
        self.assertEqual(sorted(_tasks(self.remote_db)), ["GONE", "L1", "R1"])

        _delete_task(self.local_db, "GONE")
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1", "R1"])

        result = self._sync(_LAPTOP, _SERVER)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("1 task row(s) deleted", result.stdout)
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1", "R1"])
        self.assertEqual(sorted(_tasks(self.remote_db)), ["L1", "R1"])
        self.assertEqual(_deleted(self.remote_db), ["GONE"])
        con = _connect(self, self.remote_db, read_only=True, events=True)
        self.assertEqual(
            con.execute("SELECT count(*) FROM events WHERE task_id = 'GONE'").fetchone()[0], 0
        )
        con.close()

        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1", "R1"])
        self.assertEqual(sorted(_tasks(self.remote_db)), ["L1", "R1"])

    def test_a_chat_deleted_there_disappears_here_summary_and_all(self) -> None:
        """A chat deleted on the server loses its tasks and its summary row here."""
        _make_db(self.local_db, ["L1"], chat_id="keep")
        _make_db(self.remote_db, ["R1", "R2"], chat_id="doomed")
        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1", "R1", "R2"])
        # The sync summarised the chat it brought here; "keep" gained no
        # task here, so it has the row the web app would give it: none yet.
        self.assertEqual([c for c, _, _ in _chat_summaries(self.local_db)], ["doomed"])
        self.assertEqual([c for c, _, _ in _chat_summaries(self.remote_db)], ["keep"])

        for task_id in ("R1", "R2"):
            _delete_task(self.remote_db, task_id, chat_id="doomed")
        self.assertEqual(sorted(_tasks(self.remote_db)), ["L1"])

        result = self._sync(_LAPTOP, _SERVER)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1"])
        self.assertEqual(_chat_summaries(self.local_db), [])
        self.assertEqual([c for c, _, _ in _chat_summaries(self.remote_db)], ["keep"])
        self.assertEqual(_deleted(self.local_db), ["R1", "R2"])
        self.assertEqual(sorted(_tasks(self.remote_db)), ["L1"])

    def test_deleting_one_task_of_a_chat_keeps_the_chats_title_there(self) -> None:
        """A task deletion is not a chat deletion: the renamed chat keeps its row."""
        _make_db(self.local_db, ["L1", "L2"], chat_id="paper")
        _make_db(self.remote_db, [], chat_id="paper")
        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)
        con = _connect(self, self.remote_db)
        con.execute("UPDATE chat_summaries SET user_summary = 'My paper' WHERE chat_id = 'paper'")
        con.commit()
        con.close()

        _delete_task(self.local_db, "L2")
        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)

        self.assertEqual(sorted(_tasks(self.remote_db)), ["L1"])
        con = _connect(self, self.remote_db, read_only=True)
        self.assertEqual(
            con.execute("SELECT chat_id, user_summary FROM chat_summaries").fetchall(),
            [("paper", "My paper")],
        )
        con.close()

        # Deleting the chat itself (its last task with it) takes the row too.
        _delete_task(self.local_db, "L1", chat_id="paper")
        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)
        self.assertEqual(_tasks(self.remote_db), {})
        self.assertEqual(_chat_summaries(self.remote_db), [])

    def test_a_deletion_never_removes_a_task_still_running(self) -> None:
        """A deletion of a task that is running on the other machine waits.

        Before tasks in flight were held back, an unfinished row could
        travel; if the user then deletes it where it arrived, the machine
        running it must keep its row until the task has ended -- deleting
        it under the running agent would lose what the agent writes next.
        The deletion is recorded there all the same and carried out by a
        later sync, once the row is final.
        """
        _make_db(self.local_db, ["L1"])
        _make_db(self.remote_db, ["RUNNING"])
        con = _connect(self, self.remote_db)
        con.execute("UPDATE task_history SET result = 'Agent Failed Abruptly', timestamp = 1.0")
        con.commit()
        con.close()
        # The row had travelled here earlier (held back today, but not then).
        _make_db(self.local_db, ["RUNNING"])
        _delete_task(self.local_db, "RUNNING")

        result = self._sync(_LAPTOP, _SERVER)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(sorted(_tasks(self.remote_db)), ["L1", "RUNNING"])
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1"])
        self.assertEqual(_deleted(self.remote_db), ["RUNNING"])

        _finish_tasks(self.remote_db)
        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)
        self.assertEqual(sorted(_tasks(self.remote_db)), ["L1"])
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1"])

    def test_a_task_in_flight_on_the_server_stays_there_until_it_ends(self) -> None:
        """The server's running task is not copied here with its unfinished row.

        The merge only adds rows, so a row copied while its task runs
        would stay unfinished here for good.  A task that has started
        (the web app's placeholder result), or is writing events now, is
        held back; it comes over, finished, on the next sync.
        """
        _make_db(self.local_db, ["L1"])
        _make_db(self.remote_db, ["R_DONE", "R_STARTED", "R_BUSY"], events=1)
        con = _connect(self, self.remote_db, events=True)
        con.execute(
            "UPDATE task_history SET result = 'Agent Failed Abruptly' WHERE id = 'R_STARTED'"
        )
        con.execute("UPDATE events SET timestamp = ? WHERE task_id = 'R_BUSY'", (time.time(),))
        con.commit()
        con.close()

        result = self._sync(_LAPTOP, _SERVER)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Held back 2 task(s) still in flight", result.stdout)
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1", "R_DONE"])
        self.assertEqual(sorted(_tasks(self.remote_db)), ["L1", "R_BUSY", "R_DONE", "R_STARTED"])

        _finish_tasks(self.remote_db)
        con = _connect(self, self.remote_db, events=True)
        con.execute("UPDATE events SET timestamp = 1.0")
        con.commit()
        con.close()
        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1", "R_BUSY", "R_DONE", "R_STARTED"])

    def test_a_first_download_leaves_the_servers_running_task_behind(self) -> None:
        """No database here yet: the server's copy arrives without its running task.

        Nor does what the server's daemon recorded for that task come: the
        charge the running row holds, and its record of a sub-agent on a
        third machine whose parent ("R_UNDER") is under the running task.
        The record is the baseline of what the daemon charges next, to the
        parent and to the rows above it, and the running task arrives later
        with that charge in it: this machine's daemon would add it again.
        The record of a finished task with nothing held back above it comes.
        """
        _make_db(self.remote_db, ["R_DONE", "R_STARTED", "R_UNDER"], work_dir=_SERVER)
        con = _connect(self, self.remote_db)
        con.execute(
            "UPDATE task_history SET result = 'Agent Failed Abruptly' WHERE id = 'R_STARTED'"
        )
        con.execute("UPDATE task_history SET parent_task_id = 'R_STARTED' WHERE id = 'R_UNDER'")
        con.executemany(
            "INSERT INTO remote_subtasks(task_id, parent_task_id, machine, cost, timestamp)"
            " VALUES (?, ?, 'gpu', 2, 1.0)", [("X", "R_UNDER"), ("Y", "R_DONE")])
        con.executemany(
            "INSERT INTO remote_charges(task_id, parent_task_id, cost, tokens, steps)"
            " VALUES (?, ?, 1, 100, 1)", [("X", "R_STARTED"), ("Y", "R_DONE")])
        con.commit()
        con.close()

        result = self._sync(_LAPTOP, _SERVER)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Held back 1 task(s) still in flight", result.stdout)
        self.assertEqual(_tasks(self.local_db), {"R_DONE": _LAPTOP, "R_UNDER": _LAPTOP})
        self.assertEqual(sorted(_tasks(self.remote_db)), ["R_DONE", "R_STARTED", "R_UNDER"])
        con = _connect(self, self.local_db, read_only=True)
        self.assertEqual(
            con.execute("SELECT task_id, parent_task_id FROM remote_subtasks").fetchall(),
            [("Y", "R_DONE")])
        self.assertEqual(
            con.execute("SELECT task_id, parent_task_id FROM remote_charges").fetchall(),
            [("Y", "R_DONE")])
        con.close()
        con = _connect(self, self.remote_db, read_only=True)
        self.assertEqual(con.execute("SELECT COUNT(*) FROM remote_subtasks").fetchone(), (2,))
        con.close()


class RelocateWorkDirTest(unittest.TestCase):
    """The path translation both directions of the sync depend on."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()
        self.db = Path(self.tmp) / "history.db"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        """Run the relocation script as the sync script runs it."""
        return subprocess.run(
            [sys.executable, str(_RELOCATE), *args],
            capture_output=True, text=True, timeout=120,
        )

    def test_relocating_onto_the_same_directory_changes_nothing(self) -> None:
        """A deployment at the same path as this checkout is a no-op."""
        _make_db(self.db, ["T"], work_dir=_LAPTOP)

        result = self._run(str(self.db), _LAPTOP, _LAPTOP + "/")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "0")
        self.assertEqual(_tasks(self.db)["T"], _LAPTOP)

    def test_metadata_that_is_not_an_object_is_left_alone(self) -> None:
        """The legacy ``extra`` column may hold anything at all."""
        con = _connect(self, self.db)
        con.execute("CREATE TABLE task_history(id INTEGER PRIMARY KEY, extra TEXT)")
        con.executemany(
            "INSERT INTO task_history(id, extra) VALUES (?, ?)",
            [(1, "[1, 2]"), (2, "{not json"), (3, json.dumps({"work_dir": _SERVER}))],
        )
        con.commit()
        con.close()

        result = self._run(str(self.db), _SERVER, _LAPTOP)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "1")

        con = _connect(self, self.db)
        rows = dict(con.execute("SELECT id, extra FROM task_history"))
        con.close()
        self.assertEqual(rows[1], "[1, 2]")
        self.assertEqual(rows[2], "{not json")
        self.assertEqual(json.loads(rows[3])["work_dir"], _LAPTOP)

    def test_a_database_recording_no_work_directory_is_left_alone(self) -> None:
        """Neither column present: nothing to translate, no failure."""
        con = _connect(self, self.db)
        con.execute("CREATE TABLE task_history(id INTEGER PRIMARY KEY, task TEXT)")
        con.execute("INSERT INTO task_history(id, task) VALUES (1, 't')")
        con.commit()
        con.close()

        result = self._run(str(self.db), _SERVER, _LAPTOP)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "0")

    def test_a_file_that_is_not_a_database_fails_loudly(self) -> None:
        """A torn snapshot must be reported, not silently accepted."""
        self.db.write_bytes(b"not a database at all")

        result = self._run(str(self.db), _SERVER, _LAPTOP)
        self.assertEqual(result.returncode, 1)
        self.assertIn("relocate_work_dir", result.stderr)
        # Nor is a snapshot that is not there made up as an empty database.
        self.db.unlink()
        result = self._run(str(self.db), _SERVER, _LAPTOP)
        self.assertEqual((result.returncode, result.stdout), (1, ""))
        self.assertIn("relocate_work_dir", result.stderr)
        self.assertFalse(self.db.exists())

    def test_the_wrong_number_of_arguments_is_a_usage_error(self) -> None:
        """The script is called from shell code; misuse must not be quiet."""
        result = self._run(str(self.db), _SERVER)

        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)


if __name__ == "__main__":
    unittest.main()
