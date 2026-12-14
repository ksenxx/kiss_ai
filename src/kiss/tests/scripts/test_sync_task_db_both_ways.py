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
another directory.  Unlike the fake ssh of ``test_sync_task_db.py`` this one
understands the options ``sync_db.py`` passes (``-o BatchMode=yes``), so the
delta merge — the path a real deploy takes — is what is exercised here, in
both directions, over databases with the real schema.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import cron_agent
from kiss.agents.sorcar.history_columns import OWNER_DDL
from kiss.tests.conftest import posix_only
from kiss.tests.persistence_helpers import close_db

_ROOT = Path(__file__).resolve().parents[4]
_SCRIPT = _ROOT / "scripts" / "sync-task-db.sh"
_RELOCATE = _ROOT / "src" / "kiss" / "scripts" / "relocate_work_dir.py"

# ssh accepts its options before the destination; sync_db.py passes
# ``-o BatchMode=yes``, and a caller may add ``-p`` or ``-i``.
_FAKE_SSH = """#!/bin/bash
while [ $# -gt 0 ]; do
    case "$1" in
        -o|-p|-i|-l|-F|-c) shift 2 ;;
        -*) shift ;;
        *) break ;;
    esac
done
shift                       # drop the user@host argument
export HOME="$REMOTE_HOME"
exec bash -c "$*"
"""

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
    con = sqlite3.connect(path)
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
    con.close()


def _tasks(path: Path) -> dict[str, str]:
    """Return every task's id mapped to its recorded work directory."""
    con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        return {
            str(task_id): str(work_dir)
            for task_id, work_dir in con.execute(
                "SELECT id, work_dir FROM task_history"
            )
        }
    finally:
        con.close()


def _chat_summaries(path: Path) -> list[tuple[str, str, int]]:
    """Return every ``(chat_id, summary, last_launched)`` row, ordered by chat id."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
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
    con = sqlite3.connect(path)
    con.execute(
        "INSERT INTO projects(id, name, settings) VALUES ('P1', 'Paper', ?)",
        (json.dumps({"api_keys": {"ANTHROPIC_API_KEY": _PROJECT_KEY}}),),
    )
    con.execute(
        "INSERT INTO chat_summaries(chat_id, summary, project_id) VALUES (?, 'about', 'P1')",
        (chat_id,),
    )
    con.commit()
    con.close()


def _projects(path: Path) -> tuple[list[str], list[str]]:
    """Return the ids of a database's projects and the chats it has in one."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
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
    con = sqlite3.connect(path)
    con.execute(OWNER_DDL)
    con.execute("INSERT INTO chat_owners(chat_id, user) VALUES (?, ?)", (chat_id, _GUEST))
    con.execute(
        "INSERT INTO shares(kind, object_id, grantee, mode, granted_by, created_at)"
        " VALUES ('chat', ?, 'owner@example.org', 'full', ?, 1.0)",
        (chat_id, _GUEST),
    )
    con.commit()
    con.close()


def _shares(path: Path) -> tuple[list[str], list[str]]:
    """Return the chats a database's shares name and the chats it says the owner of."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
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
    con = sqlite3.connect(path)
    con.execute(
        "INSERT INTO cron(id, job) VALUES (?, ?)",
        (job_id, json.dumps({"id": job_id, "name": "nightly", "prompt": _JOB_PROMPT})),
    )
    con.commit()
    con.close()


def _jobs(path: Path) -> list[str]:
    """Return the ids of a database's scheduled jobs."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return [str(row[0]) for row in con.execute("SELECT id FROM cron")]
    finally:
        con.close()


_WAITING = "message-that-waits-at-home"


def _add_waiting_message(path: Path, chat_id: str) -> None:
    """Have a message of the machine's owner wait in *chat_id* for its owner's answer."""
    con = sqlite3.connect(path)
    con.execute(
        "INSERT INTO write_requests(chat_id, user, by_owner, peer, id, command, created_at)"
        " VALUES (?, '', 1, 0, 'W1', ?, 1.0)",
        (chat_id, json.dumps({"type": "run", "prompt": _WAITING})),
    )
    con.commit()
    con.close()


def _waiting(path: Path) -> list[str]:
    """Return the chats of a database that a message waits in."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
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
    con = sqlite3.connect(path)
    con.execute(
        "UPDATE task_history SET result = 'done', end_ts = ?", (time.time(),)
    )
    con.commit()
    con.close()


def _delete_task(path: Path, task_id: str, chat_id: str = "") -> None:
    """Delete a task from a database as the web app's History panel does."""
    con = sqlite3.connect(path)
    try:
        th._delete_task_rows(con, [task_id], chat_id)
    finally:
        con.close()


def _deleted(path: Path) -> list[str]:
    """Return the ids of the tasks a database records as deleted, sorted."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return sorted(str(r[0]) for r in con.execute("SELECT id FROM deleted_tasks"))
    finally:
        con.close()


def _steps(path: Path, task_id: str) -> int:
    """Return the step count recorded for *task_id*."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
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
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return [
            int(row[0])
            for row in con.execute(
                "SELECT seq FROM events WHERE task_id = ? ORDER BY seq", (task_id,)
            )
        ]
    finally:
        con.close()


@posix_only("drives the bash sync-task-db.sh with a bash ssh stand-in")
class SyncTaskDbBothWaysTest(unittest.TestCase):
    """A deploy must leave both machines holding both machines' tasks."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()
        self.local_kiss = Path(self.tmp) / "laptop" / ".kiss"
        self.remote_home = Path(self.tmp) / "server"
        self.remote_kiss = self.remote_home / ".kiss"
        self.remote_kiss.mkdir(parents=True)
        self.local_kiss.mkdir(parents=True)
        self.local_db = self.local_kiss / "history.db"
        self.remote_db = self.remote_kiss / "history.db"
        bindir = Path(self.tmp) / "bin"
        bindir.mkdir()
        fake_ssh = bindir / "ssh"
        fake_ssh.write_text(_FAKE_SSH)
        fake_ssh.chmod(0o755)
        # The fake ssh runs the "remote" half locally, and changing HOME does
        # not give it a private systemd — without this stand-in the tests
        # would stop and start the developer's own kiss-web service.
        systemctl = bindir / "systemctl"
        systemctl.write_text("#!/bin/bash\nexit 0\n")
        systemctl.chmod(0o755)
        self.env = dict(os.environ)
        self.env["PATH"] = f"{bindir}:{self.env['PATH']}"
        self.env["KISS_HOME"] = str(self.local_kiss)
        self.env["REMOTE_HOME"] = str(self.remote_home)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _sync(self, *dirs: str) -> subprocess.CompletedProcess[str]:
        """Run the real script against the sandbox remote."""
        return subprocess.run(
            ["bash", str(_SCRIPT), "user@example.com", *dirs],
            env=self.env, capture_output=True, text=True, timeout=300,
        )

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
        con = sqlite3.connect(self.local_db)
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
        con = sqlite3.connect(self.remote_db)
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
        con = sqlite3.connect(self.remote_db)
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
        con = sqlite3.connect(self.local_db)
        con.execute("UPDATE task_history SET is_favorite = 1 WHERE id = 'T'")
        con.commit()
        con.close()

        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)

        con = sqlite3.connect(f"file:{self.local_db}?mode=ro", uri=True)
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
            con = sqlite3.connect(database)
            con.execute("UPDATE task_history SET result = ? WHERE id = 'T'", (note,))
            con.commit()
            con.close()

        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)

        for database, note in ((self.local_db, "here"), (self.remote_db, "there")):
            con = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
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
        con = sqlite3.connect(self.remote_db)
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

    def test_a_half_answered_probe_counts_as_no_answer(self) -> None:
        """A connection that dies mid-command must not look like a reply.

        ssh can print a line and then fail, which used to leave the
        probe's answer and the failure marker concatenated — a value no
        branch recognised, and so one that quietly meant "nothing to
        bring back".
        """
        _make_db(self.remote_db, ["R1"])
        half = Path(self.tmp) / "bin" / "ssh"
        half.write_text("#!/bin/bash\necho ok\nexit 255\n")
        half.chmod(0o755)

        result = self._sync(_LAPTOP, _SERVER)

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
            con = sqlite3.connect(database)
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
        con = sqlite3.connect(self.remote_db)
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

    def test_a_replacement_keeps_the_previous_databases_wal_as_well(self) -> None:
        """The -wal holds committed pages the main file does not have yet."""
        _make_db(self.local_db, ["L1"])
        _make_db(self.remote_db, [], work_dir=_SERVER)
        # A web app on the server, holding the database open — which is why
        # the -wal is there at all: SQLite folds it away on the last close.
        # Dropping ``events`` makes the remote unmergeable, which is what
        # sends the push down its wholesale path.
        live = sqlite3.connect(self.remote_db)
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
        con = sqlite3.connect(self.remote_db)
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
            con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            self.assertEqual(
                dict(con.execute("SELECT id, is_cron FROM task_history").fetchall()),
                {"L1": 0, "R1": 0, "R-cron": 1},
                path,
            )
            con.close()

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
        con = sqlite3.connect(self.remote_db)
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
        saved = (th._KISS_DIR, th._DB_PATH)
        try:
            th._KISS_DIR = self.remote_kiss
            th._DB_PATH = self.remote_db
            close_db()
            for i in range(7):
                th._add_task(f"server task {i}", "", {"work_dir": _SERVER})

            th._KISS_DIR = self.local_kiss
            th._DB_PATH = self.local_db
            close_db()
            th._add_task("laptop task", "", {"work_dir": _LAPTOP})
            close_db()
            # A task that has only started is held back; these have ended.
            _finish_tasks(self.remote_db)
            _finish_tasks(self.local_db)

            self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)

            close_db()
            listed = {str(e["task"]): str(e["work_dir"]) for e in th._load_history()}
        finally:
            th._KISS_DIR, th._DB_PATH = saved
            close_db()
        self.assertEqual(len(listed), 8)
        self.assertEqual(listed["server task 3"], _LAPTOP)
        self.assertEqual(listed["laptop task"], _LAPTOP)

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
            con = sqlite3.connect(db)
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
        con = sqlite3.connect(f"file:{self.remote_db}?mode=ro", uri=True)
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
        con = sqlite3.connect(self.remote_db)
        con.execute("UPDATE chat_summaries SET user_summary = 'My paper' WHERE chat_id = 'paper'")
        con.commit()
        con.close()

        _delete_task(self.local_db, "L2")
        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)

        self.assertEqual(sorted(_tasks(self.remote_db)), ["L1"])
        con = sqlite3.connect(f"file:{self.remote_db}?mode=ro", uri=True)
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
        con = sqlite3.connect(self.remote_db)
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
        con = sqlite3.connect(self.remote_db)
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
        con = sqlite3.connect(self.remote_db)
        con.execute("UPDATE events SET timestamp = 1.0")
        con.commit()
        con.close()
        self.assertEqual(self._sync(_LAPTOP, _SERVER).returncode, 0)
        self.assertEqual(sorted(_tasks(self.local_db)), ["L1", "R_BUSY", "R_DONE", "R_STARTED"])

    def test_a_first_download_leaves_the_servers_running_task_behind(self) -> None:
        """No database here yet: the server's copy arrives without its running task."""
        _make_db(self.remote_db, ["R_DONE", "R_STARTED"], work_dir=_SERVER)
        con = sqlite3.connect(self.remote_db)
        con.execute(
            "UPDATE task_history SET result = 'Agent Failed Abruptly' WHERE id = 'R_STARTED'"
        )
        con.commit()
        con.close()

        result = self._sync(_LAPTOP, _SERVER)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Held back 1 task(s) still in flight", result.stdout)
        self.assertEqual(_tasks(self.local_db), {"R_DONE": _LAPTOP})
        self.assertEqual(sorted(_tasks(self.remote_db)), ["R_DONE", "R_STARTED"])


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
        con = sqlite3.connect(self.db)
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

        con = sqlite3.connect(self.db)
        rows = dict(con.execute("SELECT id, extra FROM task_history"))
        con.close()
        self.assertEqual(rows[1], "[1, 2]")
        self.assertEqual(rows[2], "{not json")
        self.assertEqual(json.loads(rows[3])["work_dir"], _LAPTOP)

    def test_a_database_recording_no_work_directory_is_left_alone(self) -> None:
        """Neither column present: nothing to translate, no failure."""
        con = sqlite3.connect(self.db)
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
