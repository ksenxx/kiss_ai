# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for what a deploy must not destroy.

``./sorcar-cloud`` writes to a machine somebody else is using: it copies
ssh keys into a home directory that has keys of its own, edits a
``~/.bashrc`` that was written by hand, rewrites a ``config.json`` that
holds every setting the web app remembers, and -- when a merge is
impossible -- replaces the task database wholesale.  Each of those steps
used to have a way of taking something with it that nobody could get
back.  The tests here drive the real scripts over real files and real
databases and assert that nothing is lost:

* ``scripts/install-api-keys.sh``          -- ~/.bashrc is edited, not overwritten,
                                              and a sealed key store still
                                              reaches the shell;
* ``src/kiss/scripts/remote_config.py``    -- other settings survive, and a file
                                              json cannot read is kept;
* ``src/kiss/scripts/running_tasks.py``    -- a running task is recognised, so a
                                              deploy can refuse to kill it;
* ``src/kiss/scripts/carry_over_tables.py``-- the tables no sync moves come back
                                              from the database that was replaced;
* ``scripts/sync-task-db.sh``              -- a replacement never leaves the
                                              machine without a database, and
                                              never runs while a task does.
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import cron_agent, db_files
from kiss.core import key_store
from kiss.core.file_lock import lock_exclusive, unlock
from kiss.core.remote_password import password_accepted
from kiss.core.utils import atomic_write_text
from kiss.scripts import db_fingerprint, running_tasks
from kiss.tests.conftest import IS_WINDOWS, posix_only

_ROOT = Path(__file__).resolve().parents[4]
_INSTALL_KEYS = _ROOT / "scripts" / "install-api-keys.sh"
_SYNC_TASK_DB = _ROOT / "scripts" / "sync-task-db.sh"
_RUNNING_TASKS = _ROOT / "src" / "kiss" / "scripts" / "running_tasks.py"
_REMOTE_CONFIG = _ROOT / "src" / "kiss" / "scripts" / "remote_config.py"
_CARRY_OVER = _ROOT / "src" / "kiss" / "scripts" / "carry_over_tables.py"
_FINGERPRINT = _ROOT / "src" / "kiss" / "scripts" / "db_fingerprint.py"
# Everything scripts/sync-task-db.sh reaches for, so that a test can run it
# from a copy of the tree with one of them left out.
_HELPERS = ("sync_db.py", "relocate_work_dir.py", "carry_over_tables.py",
            "running_tasks.py", "db_fingerprint.py", "legacy_task_db.py")
_A_CLOSED_WAL_DATABASE = """import sqlite3, sys
con = sqlite3.connect(sys.argv[1])
con.execute("PRAGMA journal_mode=WAL")
con.execute("CREATE TABLE made (here)")
con.close()
"""

_FAKE_SSH = """#!/bin/bash
while [ $# -gt 0 ]; do
    case "$1" in
        -o|-p|-i|-l|-F|-c) shift 2 ;;
        -*) shift ;;
        *) break ;;
    esac
done
shift
export HOME="$REMOTE_HOME"
exec bash -c "$*"
"""

_LAPTOP = "/Users/me/work/kiss"
_SERVER = "/home/ubuntu/kiss"


def _run(
    *command: str, env: dict[str, str] | None = None, timeout: float = 300
) -> subprocess.CompletedProcess[str]:
    """Run a command and capture its output as text.

    Args:
        command: Program and arguments.
        env: Environment for the command; the caller's when None.
        timeout: Seconds after which the command is killed and
            :class:`subprocess.TimeoutExpired` raised.

    Returns:
        The completed process.
    """
    return subprocess.run(
        list(command), capture_output=True, text=True, timeout=timeout, env=env, check=False
    )


@posix_only("drives the bash install-api-keys.sh against a ~/.bashrc")
class InstallApiKeysTest(unittest.TestCase):
    """The remote's own ~/.bashrc has to survive being wired up."""

    def setUp(self) -> None:
        self.home = Path(tempfile.mkdtemp())
        self.kiss = self.home / ".kiss"
        self.kiss.mkdir()
        (self.kiss / "api_keys.env").write_text("export FOO_API_KEY=secret\n")
        self.rc = self.home / ".bashrc"
        self.env = {**os.environ, "HOME": str(self.home)}

    def tearDown(self) -> None:
        shutil.rmtree(self.home, ignore_errors=True)

    def _install(self) -> subprocess.CompletedProcess[str]:
        """Run the real script with HOME pointed at the sandbox."""
        done = _run("bash", str(_INSTALL_KEYS), env=self.env)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done

    def test_the_existing_bashrc_is_kept_and_extended(self) -> None:
        """Somebody wrote that file; a deploy adds to it and nothing more."""
        self.rc.write_text("export PS1='server$ '\nalias ll='ls -l'\n")

        self._install()

        text = self.rc.read_text()
        self.assertIn("export PS1='server$ '", text)
        self.assertIn("alias ll='ls -l'", text)
        self.assertIn(".kiss/api_keys.env", text)

    def test_the_file_as_it_was_is_kept_once(self) -> None:
        """A second deploy must not overwrite the pristine copy with an edited one."""
        self.rc.write_text("original\n")

        self._install()
        kept = list(self.kiss.glob("bashrc-before-sorcar-*"))
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].read_text(), "original\n")

        self._install()
        self.assertEqual([p.read_text() for p in
                          self.kiss.glob("bashrc-before-sorcar-*")], ["original\n"])

    def test_a_second_run_does_not_add_a_second_block(self) -> None:
        """Deploys are repeated; the block is replaced, not accumulated."""
        self.rc.write_text("original\n")

        self._install()
        self._install()
        self._install()

        text = self.rc.read_text()
        self.assertEqual(text.count("sorcar-cloud API keys >>>"), 1)
        self.assertEqual(text.count("sorcar-cloud API keys <<<"), 1)
        self.assertEqual(text.count('. "$HOME/.kiss/api_keys.env"'), 1)
        self.assertEqual(text.count("original"), 1)

    def test_nothing_is_left_behind_and_the_keys_are_private(self) -> None:
        """A temporary file beside ~/.bashrc is somebody's next surprise."""
        self._install()

        self.assertFalse((self.home / ".bashrc.sorcar-new").exists())
        self.assertFalse((self.home / ".bashrc.sorcar-tmp").exists())
        self.assertEqual(
            (self.kiss / "api_keys.env").stat().st_mode & 0o077, 0)

    def test_keys_the_daemon_has_sealed_reach_the_shell_through_the_loader(self) -> None:
        """Once sealed, api_keys.env holds no key: the line in ~/.bashrc must still load them."""
        key_store.write(self.kiss, "export FOO_API_KEY=secret\n")
        loader = (self.kiss / "api_keys.env").read_bytes()
        self.assertNotIn(b"secret", loader)

        self._install()

        self.assertEqual((self.kiss / "api_keys.env").read_bytes(), loader)
        shell = _run("bash", "-c", '. "$HOME/.bashrc"; printf %s "$FOO_API_KEY"', env=self.env)
        self.assertEqual((shell.returncode, shell.stdout, shell.stderr), (0, "secret", ""))

    def test_the_permissions_of_the_bashrc_are_preserved(self) -> None:
        """The rewrite goes through a copy, which must not change the mode."""
        self.rc.write_text("original\n")
        self.rc.chmod(0o600)

        self._install()

        self.assertEqual(self.rc.stat().st_mode & 0o777, 0o600)

    def test_an_unterminated_block_does_not_swallow_the_rest_of_the_file(self) -> None:
        """An interrupted earlier deploy must not cost somebody their shell.

        Skipping everything after the begin marker throws away the whole
        tail of the file when the end marker is missing -- and, because
        the marker is there, the file looks like one this script wrote,
        so no copy of it would be kept either.
        """
        self.rc.write_text(
            "export PS1='server$ '\n"
            "# >>> sorcar-cloud API keys >>>\n"
            "alias ll='ls -l'\n"
            "export EDITOR=vim\n"
        )

        done = self._install()

        text = self.rc.read_text()
        self.assertIn("alias ll='ls -l'", text)
        self.assertIn("export EDITOR=vim", text)
        self.assertIn("export PS1='server$ '", text)
        # And the file as it was is kept, because it is not one this script wrote.
        kept = list(self.kiss.glob("bashrc-before-sorcar-*"))
        self.assertEqual(len(kept), 1)
        self.assertIn("alias ll='ls -l'", kept[0].read_text())
        self.assertIn("begin and", done.stdout)

    def test_the_second_deploy_over_an_unterminated_block_keeps_them_too(self) -> None:
        """The first deploy is not the one that loses them.

        After the first deploy the file holds the stray begin marker and,
        further down, a complete block of its own.  Pairing that marker
        with the *later* block's end marker deletes everything between
        the two -- somebody's aliases, on the second deploy, in a file the
        first deploy handled correctly.
        """
        self.rc.write_text(
            "export PS1='server$ '\n"
            "# >>> sorcar-cloud API keys >>>\n"
            "alias ll='ls -l'\n"
            "export EDITOR=vim\n"
        )

        self._install()
        self._install()

        text = self.rc.read_text()
        self.assertIn("alias ll='ls -l'", text)
        self.assertIn("export EDITOR=vim", text)
        self.assertIn("export PS1='server$ '", text)
        # And still exactly one working block, not two.
        self.assertEqual(text.count('. "$HOME/.kiss/api_keys.env"'), 1)

    def test_a_bashrc_that_is_a_link_is_edited_where_it_lives(self) -> None:
        """Replacing the link would disconnect a dotfiles repository."""
        real = self.home / "dotfiles" / "bashrc"
        real.parent.mkdir()
        real.write_text("from the dotfiles repo\n")
        self.rc.unlink(missing_ok=True)
        self.rc.symlink_to(real)

        self._install()

        self.assertTrue(self.rc.is_symlink())
        self.assertEqual(self.rc.resolve(), real.resolve())
        self.assertIn("from the dotfiles repo", real.read_text())
        self.assertIn(".kiss/api_keys.env", real.read_text())
        self.assertFalse((real.parent / "bashrc.sorcar-new").exists())

    def test_the_bashrc_is_not_touched_while_the_daemon_holds_its_lock(self) -> None:
        """kiss-web edits ~/.bashrc under ``<file>.kiss.lock``; the deploy waits for it.

        Without the lock, a key line the daemon added between the script's
        read and its rename was lost.
        """
        self.rc.write_text("original\n")
        with open(self.home / ".bashrc.kiss.lock", "a+b") as held:
            lock_exclusive(held)
            script = subprocess.Popen(
                ["bash", str(_INSTALL_KEYS)], env=self.env,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            time.sleep(1.5)
            self.assertIsNone(script.poll(), "the script went on while the lock was held")
            # What the daemon writes under its lock.
            self.rc.write_text("original\nexport NEW_API_KEY=x\n")
            unlock(held)
            out, err = script.communicate(timeout=60)
        self.assertEqual(script.returncode, 0, err)
        text = self.rc.read_text()
        self.assertIn("export NEW_API_KEY=x", text)
        self.assertIn(".kiss/api_keys.env", text)


class RemoteConfigTest(unittest.TestCase):
    """config.json holds everything the web app remembers between runs."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.config = self.tmp / "config.json"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _configure(self, *args: str) -> subprocess.CompletedProcess[str]:
        """Run the real script over the sandbox configuration file."""
        done = _run(sys.executable, str(_REMOTE_CONFIG), str(self.config), *args)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done

    def test_every_other_setting_survives(self) -> None:
        """A deploy sets two keys; the rest is not its business.

        The password is one of the two, and a deploy that gives none
        keeps the configured one (printing it back).
        """
        self.config.write_text(json.dumps(
            {"last_model": "claude-opus-5", "notify": {"ntfy": True},
             "remote_password": "previous"}))

        done = self._configure(_SERVER)

        saved = json.loads(self.config.read_text())
        self.assertEqual(saved["last_model"], "claude-opus-5")
        self.assertEqual(saved["notify"], {"ntfy": True})
        self.assertEqual(saved["work_dir"], _SERVER)
        self.assertEqual(done.stdout.strip(), "SORCAR_PASSWORD=previous")
        self.assertEqual(saved["remote_password"], "previous")

    def test_a_file_json_cannot_read_is_kept(self) -> None:
        """It may be the only copy of settings that took a while to get right."""
        self.config.write_text('{"last_model": "claude-opus-5",')

        done = self._configure(_SERVER)

        kept = list(self.tmp.glob("config.json.unreadable-*"))
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].read_text(), '{"last_model": "claude-opus-5",')
        self.assertIn("kept the previous", done.stderr)
        self.assertEqual(json.loads(self.config.read_text())["work_dir"], _SERVER)

    def test_json_that_is_not_an_object_is_kept_too(self) -> None:
        """It parses, but it is no more usable -- and no less somebody's file."""
        self.config.write_text('["a list nobody expected"]')

        self._configure(_SERVER)

        kept = list(self.tmp.glob("config.json.unreadable-*"))
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].read_text(), '["a list nobody expected"]')

    def test_a_config_that_is_a_link_is_written_where_it_lives(self) -> None:
        """Renaming over the link would leave the real file behind.

        A ``~/.kiss/config.json`` that points into a dotfiles repository
        is followed by the web app, so a deploy that replaces the link
        with a regular file leaves the maintained file holding the old
        settings and the web app reading a copy nobody maintains.
        """
        real = self.tmp / "dotfiles" / "config.json"
        real.parent.mkdir()
        real.write_text(json.dumps({"last_model": "claude-opus-5"}))
        self.config.symlink_to(real)

        self._configure(_SERVER, "chosen")

        self.assertTrue(self.config.is_symlink())
        self.assertEqual(self.config.resolve(), real.resolve())
        saved = json.loads(real.read_text())
        self.assertEqual(saved["last_model"], "claude-opus-5")
        self.assertEqual(saved["remote_password"], "chosen")
        self.assertEqual(saved["work_dir"], _SERVER)
        self.assertFalse((real.parent / "config.json.sorcar-new").exists())

    @posix_only("a directory mode of 0o500 does not block file creation on Windows")
    def test_a_file_that_cannot_be_kept_is_not_replaced_either(self) -> None:
        """Stopping the deploy beats destroying the only copy of the settings."""
        self.config.write_text("{not json")
        self.tmp.chmod(0o500)                      # nothing new can be created here
        try:
            done = _run(sys.executable, str(_REMOTE_CONFIG), str(self.config), _SERVER)
        finally:
            self.tmp.chmod(0o700)

        self.assertEqual(done.returncode, 1)
        self.assertEqual(self.config.read_text(), "{not json")

    def test_a_given_password_replaces_the_configured_one(self) -> None:
        """SORCAR_PASSWORD is how the password is set on purpose."""
        self.config.write_text(json.dumps({"remote_password": "old"}))

        done = self._configure(_SERVER, "new-one")

        self.assertIn("SORCAR_PASSWORD=new-one", done.stdout)
        saved = json.loads(self.config.read_text())
        self.assertEqual(saved["remote_password"], "new-one")
        self.assertFalse(password_accepted("old", saved["remote_password"]))

    def test_a_machine_without_a_password_gets_one(self) -> None:
        """The web app only opens a public tunnel when a password is set."""
        done = self._configure(_SERVER)

        password = done.stdout.strip().split("=", 1)[1]
        self.assertEqual(len(password), 20)
        self.assertTrue(password.isalnum())
        saved = json.loads(self.config.read_text())
        self.assertEqual(saved["remote_password"], password)
        self.assertTrue(password_accepted(password, saved["remote_password"]))
        if not IS_WINDOWS:  # Windows chmod carries no group/other bits
            self.assertEqual(self.config.stat().st_mode & 0o077, 0)

    def test_no_half_written_file_is_left_behind(self) -> None:
        """The new content is renamed over the old one, never poured into it.

        The ``.config.lock`` file is the cross-process flock the script
        shares with the web app's own config writer; it is empty,
        harmless, and deliberately left in place (unlinking a lock file
        another process may hold reintroduces the race it exists to
        close).
        """
        self._configure(_SERVER)
        self._configure(_SERVER)

        self.assertEqual(
            sorted(p.name for p in self.tmp.iterdir()),
            [".config.lock", "config.json"])

    @posix_only("the deploy reaching the lock is read from its emptying the flock-ed file")
    def test_a_link_the_web_app_repairs_meanwhile_is_not_written_through(self) -> None:
        """Which file holds the settings is decided under the lock, not before it.

        ``config.json`` is a link whose target is gone.  The web app's
        ``save_config`` replaces such a link with a regular file, holding
        ``.config.lock`` while it does.  A deploy that followed the link
        before it waited for that lock wrote into the file the link used to
        name, which nothing reads any more, and printed a password the web
        app never got.
        """
        orphan = self.tmp / "dotfiles" / "config.json"
        self.config.symlink_to(orphan)
        stored = {"last_model": "claude-opus-5", "remote_password": "the-web-apps"}
        with open(self.tmp / ".config.lock", "w", encoding="utf-8") as held:
            lock_exclusive(held)
            held.write("held")
            held.flush()
            deploy = subprocess.Popen(
                [sys.executable, str(_REMOTE_CONFIG), str(self.config), _SERVER],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                # Opening the lock file empties it, and is the last thing the
                # script does before it waits for the lock.
                deadline = time.monotonic() + 60
                while os.path.getsize(held.name) and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(os.path.getsize(held.name), 0)
                # What save_config does under its lock: a link to no file is replaced.
                atomic_write_text(self.config, json.dumps(stored), mode=0o600)
            finally:
                unlock(held)
                stdout, stderr = deploy.communicate(timeout=120)

        self.assertEqual(deploy.returncode, 0, stderr)
        self.assertEqual(stdout.strip(), "SORCAR_PASSWORD=the-web-apps")
        self.assertEqual(json.loads(self.config.read_text()), {**stored, "work_dir": _SERVER})
        self.assertFalse(orphan.exists())

    @posix_only("needs a named pipe")
    def test_a_named_pipe_at_the_config_path_stops_the_deploy_at_once(self) -> None:
        """Opening a pipe nobody writes to never returns, and the lock is held meanwhile."""
        os.mkfifo(self.config)

        try:
            done = _run(sys.executable, str(_REMOTE_CONFIG), str(self.config), _SERVER, timeout=30)
        except subprocess.TimeoutExpired:
            self.fail("remote_config.py blocked opening the pipe")

        self.assertEqual((done.returncode, done.stdout), (1, ""), done.stderr)
        self.assertIn("not a regular file", done.stderr)
        self.assertTrue(stat.S_ISFIFO(self.config.stat().st_mode))
        self.assertEqual(
            sorted(p.name for p in self.tmp.iterdir()),
            [".config.lock", "config.json"])

    @posix_only("needs a named pipe")
    def test_a_named_pipe_at_a_lock_path_stops_the_deploy_at_once(self) -> None:
        """Audit K1-11: a lock file is opened for writing, which waits on a pipe for a reader.

        Here the lock beside the file the link names, with the one beside the link
        held meanwhile, which the web app's saves then waited for in turn.
        """
        real = self.tmp / "dotfiles" / "config.json"
        real.parent.mkdir()
        real.write_text('{"last_model": "claude-opus-5"}')
        self.config.symlink_to(real)
        os.mkfifo(real.parent / ".config.lock")

        try:
            done = _run(sys.executable, str(_REMOTE_CONFIG), str(self.config), _SERVER, timeout=30)
        except subprocess.TimeoutExpired:
            self.fail("remote_config.py blocked opening the pipe")

        self.assertEqual((done.returncode, done.stdout), (1, ""), done.stderr)
        self.assertIn(os.path.join("dotfiles", ".config.lock"), done.stderr)
        self.assertEqual(real.read_text(), '{"last_model": "claude-opus-5"}')
        self.assertEqual(
            sorted(p.name for p in real.parent.iterdir()), [".config.lock", "config.json"])


def _bytes_read() -> int:
    """Return the bytes this process has read so far, from disk or cache (``rchar`` of /proc)."""
    fields = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
    return int(fields["rchar"])


def _swap_for_a_pipe_until(db: Path, stop: threading.Event) -> None:
    """Until *stop*: put a named pipe where the database *db* is, and the database back."""
    pipe, kept = db.with_name("pipe"), db.with_name("kept")
    while not stop.is_set():
        os.mkfifo(pipe)
        os.link(db, kept)
        os.replace(pipe, db)
        os.replace(kept, db)


class RunningTasksTest(unittest.TestCase):
    """A deploy restarts the web app, so it has to see a task running."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.db = self.tmp / "history.db"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _make(self, tasks: list[tuple[str, int, float | None]]) -> None:
        """Create a database of ``(task_id, end_ts, newest_event_age)`` tasks.

        Args:
            tasks: One triple per task; an age of None means the task has
                no events at all.
        """
        con = sqlite3.connect(self.db)
        th._init_tables(con)
        now = time.time()
        for task_id, end_ts, age in tasks:
            con.execute(
                "INSERT INTO task_history(id, timestamp, task, end_ts)"
                " VALUES (?, ?, ?, ?)", (task_id, now, f"task {task_id}", end_ts))
            if age is not None:
                con.execute(
                    "INSERT INTO events(task_id, seq, event_json, timestamp)"
                    " VALUES (?, 0, '{}', ?)", (task_id, now - age))
        con.commit()
        con.close()

    def _count(self, *args: str) -> tuple[int, str]:
        """Run the real script and return the count it printed and its output."""
        done = _run(sys.executable, str(_RUNNING_TASKS), str(self.db), *args)
        self.assertEqual(done.returncode, 0, done.stderr)
        return int(done.stdout.splitlines()[0]), done.stdout

    def test_a_task_writing_events_now_is_running(self) -> None:
        """That is the one a deploy would kill."""
        self._make([("LIVE", 0, 2.0)])

        count, output = self._count("300")

        self.assertEqual(count, 1)
        self.assertIn("LIVE", output)

    def test_the_rows_old_crashes_left_are_not_running(self) -> None:
        """A database holds thousands of those; refusing on them is refusing always."""
        self._make([("CRASHED", 0, 90000.0), ("NO_EVENTS", 0, None),
                    ("FINISHED", int(time.time()), 1.0)])

        self.assertEqual(self._count("300")[0], 0)

    def test_the_window_is_what_decides(self) -> None:
        """An event two minutes old is a heartbeat for one deploy, not another."""
        self._make([("RECENT", 0, 120.0)])

        self.assertEqual(self._count("300")[0], 1)
        self.assertEqual(self._count("60")[0], 0)
        self.assertEqual(self._count("0")[0], 0)

    def test_an_older_event_stored_last_does_not_hide_the_heartbeat(self) -> None:
        """A task's newest event is the one stamped last, not the one stored last.

        An event is stamped when the agent queues it.  A batch the database refused waits
        in the journal and is stored behind events queued after it, so the last row of a
        task can be twenty minutes old while the task is writing.  Read as the heartbeat,
        that row said nothing was running, and the deploy restarted the web app under it.
        """
        self._make([("LIVE", 0, 2.0)])
        con = db_files.connect(self.db)
        con.execute(
            "INSERT INTO events(task_id, seq, event_json, timestamp)"
            " VALUES ('LIVE', 1, '{}', ?)", (time.time() - 1200,))
        con.commit()
        con.close()

        for mode in ((), ("--unfinished",)):
            count, output = self._count("300", *mode)
            self.assertEqual(count, 1, mode)
            self.assertLess(int(output.splitlines()[1].split()[1]), 60, mode)

    @unittest.skipUnless(os.path.exists("/proc/self/io"), "counts the bytes this process reads")
    def test_the_events_of_finished_tasks_are_not_read(self) -> None:
        """The probe reads the events of the tasks without an end time, nothing more.

        Joined with every event ever written it read the whole history -- an event's
        timestamp sits behind its payload -- and was still at it after five minutes on
        a 15 GB database, which is no answer for a deploy.  The finished task here
        holds 16 MiB of events; both answers come after reading less than one.
        """
        self._make([("LIVE", 0, 2.0), ("CRASHED", 0, 90000.0), ("FINISHED", 1700000000, 9.0)])
        con = db_files.connect(self.db)
        con.execute(
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 64)"
            " INSERT INTO events(task_id, seq, event_json, timestamp)"
            " SELECT 'FINISHED', i, hex(zeroblob(131072)), i + 0.5 FROM n")
        con.execute("UPDATE task_history SET result = 'done'")
        con.commit()
        con.close()

        before = _bytes_read()
        for probe in (running_tasks.running_tasks, running_tasks.unfinished_tasks):
            answer = probe(str(self.db), 300)
            assert answer is not None
            self.assertEqual([task for task, _ in answer], ["LIVE"])
        self.assertLess(_bytes_read() - before, 1 << 20)

    def test_a_machine_with_no_history_has_nothing_running(self) -> None:
        """A first deploy: no database, and therefore nothing to lose."""
        self.assertEqual(self._count("300")[0], 0)

    def test_a_file_that_is_not_a_database_stops_nothing(self) -> None:
        """It cannot be holding a running task, whatever else is wrong with it."""
        self.db.write_bytes(b"not a database")

        self.assertEqual(self._count("300")[0], 0)

    def test_a_path_that_reads_as_uri_syntax_names_the_database(self) -> None:
        """URI punctuation in a legal host path never changes which database is opened.

        Cut at the ``#``, the script answered for another file (``0`` for a
        database holding a running task) and created it when it was missing.
        """
        name = "kiss#home %41" if os.name == "nt" else "kiss#home ?mode=rw %41"
        home = self.tmp / name
        home.mkdir()
        self.db = home / "history.db"
        self._make([("BUSY", 0, 2.0)])

        self.assertEqual(self._count("300")[0], 1)
        self.assertEqual(self._count("300", "--unfinished")[0], 1)
        self.assertEqual([p.name for p in self.tmp.iterdir()], [home.name])

    def test_a_database_that_cannot_be_read_is_not_reported_as_idle(self) -> None:
        """"I could not look" must not read as "nothing is running"."""
        # An SQLite file whose content is unusable: it opens, and then every
        # query fails -- so nothing can be said about what runs out of it.
        self.db.write_bytes(b"SQLite format 3\x00" + b"\x00" * 512)

        done = _run(sys.executable, str(_RUNNING_TASKS), str(self.db), "300")

        self.assertEqual(done.returncode, 1)
        self.assertEqual(done.stdout.splitlines()[0], "unknown")

    @unittest.skipIf(
        IS_WINDOWS or getattr(os, "geteuid", lambda: 1)() == 0, "needs an unreadable file"
    )
    def test_a_database_whose_header_cannot_be_read_is_not_idle_either(self) -> None:
        """A live task behind a permission denial is still a live task.

        Reading as "nothing is running" what was a failure to open the
        file is how a deploy kills the task it was told to look for.
        """
        self._make([("LIVE", 0, 2.0)])
        self.assertEqual(self._count("300")[0], 1)
        self.db.chmod(0)
        try:
            for mode in ((), ("--unfinished",)):
                done = _run(sys.executable, str(_RUNNING_TASKS), str(self.db), "300", *mode)
                self.assertEqual(done.returncode, 1, mode)
                self.assertEqual(done.stdout.splitlines()[0], "unknown", mode)
        finally:
            self.db.chmod(0o644)
        self.assertEqual(self._count("300")[0], 1)

    @posix_only("needs a named pipe")
    def test_a_named_pipe_at_the_database_path_is_not_a_database(self) -> None:
        """Only a regular file can be a database; a pipe is not read at all.

        Opening a named pipe for reading waits for a writer that never
        comes, and a deploy guard that waits forever is no guard.
        """
        os.mkfifo(self.db)
        for mode in ((), ("--unfinished",)):
            try:
                done = _run(
                    sys.executable, str(_RUNNING_TASKS), str(self.db), "300", *mode, timeout=30
                )
            except subprocess.TimeoutExpired:
                self.fail(f"running_tasks.py {' '.join(mode)} blocked opening the pipe")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(done.stdout.splitlines()[0], "0", mode)

    @posix_only("needs a named pipe")
    def test_a_named_pipe_put_at_the_path_meanwhile_is_not_waited_on(self) -> None:
        """Audit K1-11: the path was looked at, then opened; a pipe put there in between was
        opened for a writer that never comes."""
        self._make([("LIVE", 0, 2.0)])
        looks = (
            "import sys; from kiss.scripts import running_tasks; "
            "print({running_tasks.is_sqlite_file(sys.argv[1]) for _ in range(30000)})"
        )
        stop = threading.Event()
        swapper = threading.Thread(target=_swap_for_a_pipe_until, args=(self.db, stop))
        swapper.start()
        try:
            done = _run(sys.executable, "-c", looks, str(self.db), timeout=60)
        except subprocess.TimeoutExpired:
            self.fail("is_sqlite_file blocked opening the pipe")
        finally:
            stop.set()
            swapper.join()

        self.assertEqual((done.returncode, done.stdout), (0, "{False, True}\n"), done.stderr)

    @posix_only("needs a named pipe")
    def test_a_named_pipe_put_at_the_path_before_sqlite_opens_it_is_not_waited_on(self) -> None:
        """Audit P186-1: after the look at the header, SQLite opened the path by name again,
        and a pipe put there in between was opened for a writer that never comes."""
        swap = (
            "import os, sys\n"
            "def swap(event, args):\n"
            "    if event == 'sqlite3.connect':\n"
            "        os.mkfifo(sys.argv[1] + '.pipe')\n"
            "        os.replace(sys.argv[1] + '.pipe', sys.argv[1])\n"
            "sys.addaudithook(swap)\n"
            "from kiss.scripts import running_tasks\n"
            "sys.exit(running_tasks.main(sys.argv[1:]))\n"
        )
        events = Path(db_files.events_db_path(self.db))
        for mode in ((), ("--unfinished",)):
            self.db.unlink(missing_ok=True)
            events.unlink(missing_ok=True)  # _make puts the events in the file beside
            self._make([("LIVE", 0, 2.0)])
            try:
                done = _run(sys.executable, "-c", swap, str(self.db), "300", *mode, timeout=60)
            except subprocess.TimeoutExpired:
                self.fail(f"running_tasks.py {' '.join(mode)} blocked opening the pipe")
            self.assertEqual((done.returncode, done.stdout), (1, "unknown\n"), mode)
            self.assertTrue(stat.S_ISFIFO(self.db.stat().st_mode))

    @posix_only("needs a named pipe")
    def test_a_named_pipe_put_at_the_events_file_before_sqlite_attaches_it_is_not_waited_on(
        self,
    ) -> None:
        """Audit P186-1 for the events file: SQLite opens it by name after the look at its
        header, and a pipe put there in between was attached for a writer that never comes."""
        events = Path(db_files.events_db_path(self.db))
        # The authorizer of the script's connection runs between the look and the ATTACH.
        swap = (
            "import os, sqlite3, sys, threading\n"
            "events = sys.argv[1]\n"
            "opened = []\n"
            "def put_a_pipe(action, *names):\n"
            "    if action == sqlite3.SQLITE_ATTACH:\n"
            "        os.mkfifo(events + '.pipe')\n"
            "        os.replace(events + '.pipe', events)\n"
            "    return sqlite3.SQLITE_OK\n"
            "def watch(event, args):\n"
            "    here = threading.get_ident()\n"
            "    if event == 'sqlite3.connect/handle':\n"
            "        opened.append((args[0], here))\n"
            "    elif event == 'open' and args[0] == events and opened and opened[-1][1] == here:\n"
            "        opened.pop()[0].set_authorizer(put_a_pipe)\n"
            "sys.addaudithook(watch)\n"
            "from kiss.scripts import running_tasks\n"
            "sys.exit(running_tasks.main(sys.argv[2:]))\n"
        )
        for mode in ((), ("--unfinished",)):
            self.db.unlink(missing_ok=True)
            events.unlink(missing_ok=True)
            self._make([("LIVE", 0, 2.0)])
            command = (sys.executable, "-c", swap, str(events), str(self.db), "300", *mode)
            try:
                done = _run(*command, timeout=60)
            except subprocess.TimeoutExpired:
                self.fail(f"running_tasks.py {' '.join(mode)} blocked attaching the pipe")
            self.assertEqual((done.returncode, done.stdout), (1, "unknown\n"), mode)
            self.assertTrue(stat.S_ISFIFO(events.stat().st_mode))

    def test_the_wrong_number_of_arguments_is_a_usage_error(self) -> None:
        """A silent 0 would read as "nothing is running"."""
        done = _run(sys.executable, str(_RUNNING_TASKS))
        self.assertEqual(done.returncode, 2)
        done = _run(sys.executable, str(_RUNNING_TASKS), str(self.db), "soon")
        self.assertEqual(done.returncode, 2)
        done = _run(sys.executable, str(_RUNNING_TASKS), str(self.db), "300", "1", "--unfinished")
        self.assertEqual(done.returncode, 2)

    def test_unfinished_means_started_or_still_writing(self) -> None:
        """The sync asks a wider question than the restart: which rows will change?

        A row still carrying the placeholder the web app writes at a
        task's start is not final, however old its newest event -- an
        agent can sit in a ten-minute tool call without writing one --
        and neither is a row without the placeholder whose task is
        writing events now (written by a version before the placeholder).
        A finished row, and the row of a crash the web app has already
        rewritten, are final.
        """
        self._make([("STARTED_QUIET", 0, 900.0), ("STARTED_MUTE", 0, None),
                    ("BUSY", 0, 2.0), ("CRASH_REWRITTEN", 0, 90000.0),
                    ("FINISHED", int(time.time()), 1.0)])
        con = sqlite3.connect(self.db)
        con.execute("UPDATE task_history SET result = 'done'")
        con.execute(
            "UPDATE task_history SET result = 'Agent Failed Abruptly'"
            " WHERE id IN ('STARTED_QUIET', 'STARTED_MUTE')")
        con.commit()
        con.close()

        count, output = self._count("300", "--unfinished")
        self.assertEqual(count, 3)
        age = {line.split()[0]: int(line.split()[1]) for line in output.splitlines()[1:]}
        self.assertEqual(sorted(age), ["BUSY", "STARTED_MUTE", "STARTED_QUIET"])
        # A row without events is as old as itself.
        self.assertLess(age["STARTED_MUTE"], 60)
        self.assertGreaterEqual(age["STARTED_QUIET"], 899)
        # The restart's question is unchanged: only the heartbeat counts.
        self.assertEqual(self._count("300")[0], 1)
        # No heartbeat window at all still holds back the rows that will change.
        self.assertEqual(self._count("0", "--unfinished")[0], 2)

    def test_the_question_is_asked_of_what_the_database_has(self) -> None:
        """A history without the ``result`` column, then without events, still answers.

        The query names only the columns and tables that are there, and is given
        only the values it names: the heartbeat alone decides on a history from
        before the placeholder, and nothing can be running without events.
        """
        now = time.time()
        con = sqlite3.connect(self.db)
        con.executescript(
            "CREATE TABLE task_history (id TEXT PRIMARY KEY, timestamp REAL, end_ts INTEGER);"
            "CREATE TABLE events (task_id TEXT, seq INTEGER, event_json TEXT, timestamp REAL);"
        )
        con.executemany(
            "INSERT INTO task_history VALUES (?, ?, ?)",
            [("LIVE", now, 0), ("CRASHED", now, 0), ("FINISHED", now, 1700000000)])
        con.executemany(
            "INSERT INTO events VALUES (?, 0, '{}', ?)",
            [("LIVE", now - 2), ("CRASHED", now - 90000), ("FINISHED", now - 1)])
        con.commit()

        for mode in ((), ("--unfinished",)):
            count, output = self._count("300", *mode)
            self.assertEqual((count, output.splitlines()[1].split()[0]), (1, "LIVE"), mode)

        con.execute("DROP TABLE events")
        con.commit()
        con.close()
        for mode in ((), ("--unfinished",)):
            self.assertEqual(self._count("300", *mode)[0], 0, mode)


def _take_a_step(con: sqlite3.Connection) -> None:
    """Commit one more step of task ``T1`` together with its tokens and its event."""
    with con:
        con.execute(
            "UPDATE task_history SET steps = steps + 1, tokens = tokens + 10 WHERE id = 'T1'")
        con.execute(
            "INSERT INTO events(task_id, seq, event_json, timestamp)"
            " SELECT 'T1', steps, '{}', steps FROM task_history WHERE id = 'T1'")


def _step_until(db: Path, stop: threading.Event) -> None:
    """Until *stop*: commit step after step of task ``T1``, as fast as SQLite takes them."""
    con = db_files.connect(db, timeout=60)
    con.execute("PRAGMA synchronous = OFF")
    while not stop.is_set():
        _take_a_step(con)
    con.close()


class FingerprintTest(unittest.TestCase):
    """Counting tasks does not notice a task getting further along."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.db = self.tmp / "history.db"
        con = sqlite3.connect(self.db)
        th._init_tables(con)
        con.execute(
            "INSERT INTO task_history(id, timestamp, task, steps, tokens)"
            " VALUES ('T1', 1.0, 'a task', 3, 100)")
        con.execute(
            "INSERT INTO events(task_id, seq, event_json, timestamp)"
            " VALUES ('T1', 0, '{}', 1.0)")
        con.commit()
        con.close()

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _fingerprint(self) -> str:
        """Return the fingerprint the real script prints."""
        done = _run(sys.executable, str(_FINGERPRINT), str(self.db))
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.strip()

    def _execute(self, sql: str) -> None:
        """Run one statement against the database."""
        con = db_files.connect(self.db)
        con.execute(sql)
        con.commit()
        con.close()

    def test_the_same_database_gives_the_same_answer(self) -> None:
        """Otherwise every comparison would look like a change."""
        self.assertEqual(self._fingerprint(), self._fingerprint())

    def test_an_event_written_by_a_task_changes_it(self) -> None:
        """The task count would not have moved at all."""
        before = self._fingerprint()
        self._execute(
            "INSERT INTO events(task_id, seq, event_json, timestamp)"
            " VALUES ('T1', 1, '{}', 2.0)")
        after = self._fingerprint()

        self.assertNotEqual(after, before)
        self.assertTrue(before.startswith("1 "))
        # An event of a task the database has no row for is not one a sync moves
        # or a snapshot holds: neither the count nor the newest row is its.
        self._execute(
            "INSERT INTO events(task_id, seq, event_json, timestamp)"
            " VALUES ('NO ROW', 0, '{}', 3.0)")
        self.assertEqual(self._fingerprint(), after)
        # ... nor the timestamp, where no task has an event and such a row has rowid 0.
        self._execute("DELETE FROM events WHERE task_id = 'T1'")
        self._execute("UPDATE events SET id = 0")
        self.assertEqual(self._fingerprint().split()[3:6], ["0", "0", "0"])

    def test_a_task_getting_further_along_changes_it(self) -> None:
        """A step or a token spent on a task nobody here knows about."""
        before = self._fingerprint()
        self._execute("UPDATE task_history SET steps = 4 WHERE id = 'T1'")
        after = self._fingerprint()

        self.assertNotEqual(after, before)
        # Same number of tasks in both, which is the whole point.
        self.assertEqual(after.split()[0], before.split()[0])

    def test_a_task_finishing_changes_it(self) -> None:
        """A task can end without any count moving at all.

        No task is added, no step is taken and no event is written when a
        task records the moment it finished -- and a fingerprint that does
        not notice would let an older copy of that task be written over
        it.
        """
        before = self._fingerprint()
        self._execute("UPDATE task_history SET end_ts = 1700000000 WHERE id = 'T1'")
        after = self._fingerprint()

        self.assertNotEqual(after, before)
        self.assertEqual(after.split()[:6], before.split()[:6])

    def test_what_a_task_cost_changes_it(self) -> None:
        """Cost is money spent on the server that this machine never saw."""
        before = self._fingerprint()
        self._execute("UPDATE task_history SET cost = 0.42 WHERE id = 'T1'")

        self.assertNotEqual(self._fingerprint(), before)

    def test_a_favourite_marked_there_changes_it(self) -> None:
        """Somebody starred a task on the server between the two passes."""
        before = self._fingerprint()
        self._execute("UPDATE task_history SET is_favorite = 1 WHERE id = 'T1'")

        self.assertNotEqual(self._fingerprint(), before)

    def test_a_result_written_there_changes_it(self) -> None:
        """The summary of a task is the whole point of having run it."""
        before = self._fingerprint()
        self._execute("UPDATE task_history SET result = 'what it found' WHERE id = 'T1'")

        self.assertNotEqual(self._fingerprint(), before)

    def test_a_new_task_changes_it(self) -> None:
        """The obvious case still has to work."""
        before = self._fingerprint()
        self._execute(
            "INSERT INTO task_history(id, timestamp, task) VALUES ('T2', 2.0, 'x')")

        self.assertNotEqual(self._fingerprint(), before)

    def test_a_path_that_reads_as_uri_syntax_names_the_database(self) -> None:
        """URI punctuation in a legal host path never changes which database is opened."""
        before = self._fingerprint()
        name = "kiss#home %41" if os.name == "nt" else "kiss#home ?mode=rw %41"
        home = self.tmp / name
        home.mkdir()
        events = Path(db_files.events_db_path(self.db))  # the database is both files
        self.db = self.db.rename(home / "history.db")
        events.rename(db_files.events_db_path(self.db))

        self.assertEqual(self._fingerprint(), before)
        self.assertEqual([p.name for p in self.tmp.iterdir()], [home.name])

    def test_a_database_it_cannot_read_is_not_an_answer(self) -> None:
        """An empty answer must never read as "nothing changed"."""
        self.db.write_bytes(b"not a database")

        done = _run(sys.executable, str(_FINGERPRINT), str(self.db))

        self.assertEqual(done.returncode, 1)
        self.assertEqual(done.stdout.strip(), "")

    @posix_only("a named pipe is made with mkfifo")
    def test_a_named_pipe_is_not_waited_on(self) -> None:
        """Audit K1-11: SQLite opened the pipe for reading and waited for a writer, for good."""
        self.db.unlink()
        os.mkfifo(self.db)

        done = _run(sys.executable, str(_FINGERPRINT), str(self.db), timeout=60)

        self.assertEqual((done.returncode, done.stdout), (1, ""))
        self.assertIn("not a regular file", done.stderr)

    def test_a_database_in_use_is_summarised_as_of_one_moment(self) -> None:
        """Audit K1-6: each statement read a snapshot of its own, with commits in between.

        The answer then described a database that never was: the steps of one moment
        beside the events or the digest of a later one.
        """
        con = db_files.connect(self.db)
        con.execute("PRAGMA journal_mode=WAL")  # the app's mode: a reader does not block it
        con.close()
        quiet = self.tmp / "quiet.db"
        shutil.copy(self.db, quiet)
        shutil.copy(db_files.events_db_path(self.db), db_files.events_db_path(quiet))
        stop = threading.Event()
        writer = threading.Thread(target=_step_until, args=(self.db, stop))
        writer.start()
        seen: list[str] = []
        deadline = time.monotonic() + 60
        try:
            while len(seen) < 300 or seen[-1] == seen[0]:
                self.assertLess(time.monotonic(), deadline, "the writer never committed")
                seen.append(db_fingerprint.fingerprint(str(self.db)))
        finally:
            stop.set()
            writer.join()
        # Every answer is what a copy nobody else writes to says after as many commits.
        con = db_files.connect(quiet)
        con.execute("PRAGMA synchronous = OFF")
        steps = 3
        for answer in dict.fromkeys(seen):
            for _ in range(int(answer.split()[1]) - steps):
                _take_a_step(con)
            steps = max(steps, int(answer.split()[1]))
            self.assertEqual(answer, db_fingerprint.fingerprint(str(quiet)))
        con.close()

    def test_a_writer_in_a_transaction_is_waited_for_but_not_for_ever(self) -> None:
        """A database of two files is read at an instant at which no writer has a transaction open.

        Its files are committed one after the other, so the line of any other instant may
        hold the task rows of after a transaction beside the events of before it.
        """
        before = self._fingerprint()
        writer = db_files.connect(self.db, isolation_level=None, check_same_thread=False)
        self.addCleanup(writer.close)
        writer.execute("BEGIN IMMEDIATE")
        ends = threading.Timer(0.3, writer.execute, ["ROLLBACK"])
        ends.start()
        self.assertEqual(db_fingerprint.fingerprint(str(self.db)), before)
        ends.join()

        # A transaction that outlasts the wait is "I could not look", not a line.
        writer.execute("BEGIN IMMEDIATE")
        self.addCleanup(setattr, db_fingerprint, "LOCK_WAIT_S", db_fingerprint.LOCK_WAIT_S)
        db_fingerprint.LOCK_WAIT_S = 0.2
        with self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
            db_fingerprint.fingerprint(str(self.db))

    @posix_only("a file is made read-only with chmod")
    def test_files_that_may_only_be_read_are_summarised_as_a_reader_sees_them(self) -> None:
        """No write lock can be had on them, and none is needed to read them."""
        before = self._fingerprint()
        for file in (self.db, Path(db_files.events_db_path(self.db))):
            file.chmod(0o444)

        self.assertEqual(self._fingerprint(), before)

    @posix_only("a file is made read-only with chmod")
    def test_a_log_index_that_may_only_be_read_costs_the_lock_not_the_answer(self) -> None:
        """SQLite refuses the write lock of a file whose ``-shm`` may only be read."""
        self._execute("PRAGMA main.journal_mode=WAL")
        self._execute("PRAGMA evdb.journal_mode=WAL")
        before = self._fingerprint()
        keeper = db_files.connect(self.db)  # while it is open the two -shm files are there
        self.addCleanup(keeper.close)
        keeper.execute("SELECT count(*) FROM task_history, events").fetchall()
        Path(db_files.events_db_path(self.db) + "-shm").chmod(0o444)

        self.assertEqual(self._fingerprint(), before)

    def test_a_database_without_a_column_it_reads_is_not_an_answer(self) -> None:
        """A missing column is not the text of its own name.

        SQLite reads a double-quoted name that matches no column as a
        string, so the sums came back 0 and the newest moment
        ``timestamp``: an answer, from a database no sync can use.
        """
        for missing in ("id", "steps", "tokens", "timestamp"):
            with self.subTest(missing=missing):
                self.db.unlink()
                con = sqlite3.connect(self.db)
                for table, columns in (("task_history", ("id", "steps", "tokens", "task")),
                                       ("events", ("task_id", "timestamp"))):
                    kept = ", ".join(c for c in columns if c != missing)
                    con.execute(f"CREATE TABLE {table} ({kept})")
                con.execute("INSERT INTO task_history(task) VALUES ('a task')")
                con.execute("INSERT INTO events(task_id) VALUES ('T1')")
                con.commit()
                con.close()

                done = _run(sys.executable, str(_FINGERPRINT), str(self.db))

                self.assertEqual(done.returncode, 1, done.stdout)
                self.assertEqual(done.stdout.strip(), "")
                self.assertIn(f"no such column: {missing}", done.stderr)

    def test_the_wrong_number_of_arguments_is_a_usage_error(self) -> None:
        """A blank line would compare equal to another blank line."""
        self.assertEqual(_run(sys.executable, str(_FINGERPRINT)).returncode, 2)


class CarryOverTablesTest(unittest.TestCase):
    """What a wholesale replacement would otherwise take with it."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.old = self.tmp / "old.db"
        self.new = self.tmp / "new.db"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _make(self, path: Path, models: dict[str, int],
              files: dict[str, int] | None = None) -> None:
        """Create a database whose usage counters hold the given tallies.

        Args:
            path: Database file to create.
            models: How often each model was chosen.
            files: How often each file was opened.
        """
        con = sqlite3.connect(path)
        th._init_tables(con)
        for model, count in models.items():
            con.execute(
                "INSERT INTO model_usage(model, count) VALUES (?, ?)", (model, count))
        for name, count in (files or {}).items():
            con.execute(
                "INSERT INTO file_usage(path, count, last_used)"
                " VALUES (?, ?, ?)", (name, count, float(count)))
        con.commit()
        con.close()

    def _carry(self) -> subprocess.CompletedProcess[str]:
        """Run the real script and require it to succeed."""
        done = _run(sys.executable, str(_CARRY_OVER), str(self.old), str(self.new))
        self.assertEqual(done.returncode, 0, done.stderr)
        return done

    def _models(self, path: Path) -> dict[str, int]:
        """Return the model tallies of a database."""
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            return {str(m): int(c) for m, c in
                    con.execute("SELECT model, count FROM model_usage")}
        finally:
            con.close()

    def test_the_tallies_only_the_replaced_database_had_come_back(self) -> None:
        """They are the deployment's own; nothing else records them."""
        self._make(self.old, {"claude-opus-5": 40, "gpt-5.6-sol": 7},
                   files={"server.py": 3})
        self._make(self.new, {"claude-opus-5": 2})
        os.chmod(self.new, 0o644)
        mode = stat.S_IMODE(os.stat(self.new).st_mode)  # 0o666 on Windows: no group/other bits

        self._carry()

        self.assertEqual(self._models(self.new),
                         {"claude-opus-5": 40, "gpt-5.6-sol": 7})
        # No API key of a project came with them: the file's mode is as it was.
        self.assertEqual(stat.S_IMODE(os.stat(self.new).st_mode), mode)
        con = sqlite3.connect(f"file:{self.new}?mode=ro", uri=True)
        self.assertEqual(
            con.execute("SELECT path, count FROM file_usage").fetchall(),
            [("server.py", 3)])
        con.close()

    def test_a_larger_tally_in_the_new_database_is_not_lowered(self) -> None:
        """Counters are raised, never copied: neither side loses a count."""
        self._make(self.old, {"claude-opus-5": 3})
        self._make(self.new, {"claude-opus-5": 90})

        self._carry()

        self.assertEqual(self._models(self.new), {"claude-opus-5": 90})

    def test_running_it_twice_changes_nothing_the_second_time(self) -> None:
        """A deploy is repeated; a counter must not creep."""
        self._make(self.old, {"claude-opus-5": 40})
        self._make(self.new, {})

        self._carry()
        first = self._models(self.new)
        self._carry()

        self.assertEqual(self._models(self.new), first)

    def test_a_replaced_file_that_cannot_be_read_changes_nothing(self) -> None:
        """Being unreadable is exactly why such a file was replaced."""
        self.old.write_bytes(b"not a database")
        self._make(self.new, {"claude-opus-5": 5})

        self._carry()

        self.assertEqual(self._models(self.new), {"claude-opus-5": 5})

    def test_a_path_that_reads_as_uri_syntax_names_the_replaced_database(self) -> None:
        """Cut at the ``#``, the backup could not be opened and its tallies were dropped."""
        name = "kiss#home %41" if os.name == "nt" else "kiss#home ?mode=rw %41"
        home = self.tmp / name
        home.mkdir()
        self.old = home / "old.db"
        self._make(self.old, {"claude-opus-5": 40})
        self._make(self.new, {})

        self._carry()

        self.assertEqual(self._models(self.new), {"claude-opus-5": 40})

    def test_a_missing_file_changes_nothing(self) -> None:
        """The remote may have had no database at all."""
        self._make(self.new, {"claude-opus-5": 5})

        self._carry()

        self.assertEqual(self._models(self.new), {"claude-opus-5": 5})

    def test_steer_inputs_come_back_with_the_newer_timestamp(self) -> None:
        """Messages typed into running tasks feed autocomplete; no sync moves them.

        Who typed a message comes back with it: a guest's is not the
        owner's in the replacement.  A message both databases hold is
        whose it was typed by last (audit K1-7: the later time came back
        alone, and gave the old machine's use to whoever typed the text
        on the new one); typed in the same second, it stays whose it is.
        """
        self._make(self.old, {})
        self._make(self.new, {})
        con = sqlite3.connect(self.old)
        con.executemany(
            "INSERT INTO steer_inputs(text, timestamp, user) VALUES (?, ?, ?)",
            [("focus on the tests", 10.0, "ann@example.org"), ("skip the docs", 20.0, ""),
             ("rerun the suite", 200.0, "ann@example.org"), ("same second", 50.0, "")],
        )
        con.commit()
        con.close()
        con = sqlite3.connect(self.new)
        con.executemany(
            "INSERT INTO steer_inputs(text, timestamp, user) VALUES (?, ?, 'bob@example.org')",
            [("skip the docs", 30.0), ("rerun the suite", 100.0), ("same second", 50.0)],
        )
        con.commit()
        con.close()
        carried = [
            ("focus on the tests", 10.0, "ann@example.org"),
            ("rerun the suite", 200.0, "ann@example.org"),
            ("same second", 50.0, "bob@example.org"),
            ("skip the docs", 30.0, "bob@example.org"),
        ]

        self.assertIn("1 row(s) restored, 1 counter(s) raised", self._carry().stdout)
        self.assertEqual(self._steer_inputs(), carried)
        self.assertIn("0 row(s) restored, 0 counter(s) raised", self._carry().stdout)
        self.assertEqual(self._steer_inputs(), carried)

        # An old database from before messages recorded who typed them: its owner did.
        con = sqlite3.connect(self.old)
        con.execute("ALTER TABLE steer_inputs DROP COLUMN user")
        con.execute("UPDATE steer_inputs SET timestamp = 300.0 WHERE text = 'skip the docs'")
        con.commit()
        con.close()
        self._carry()
        self.assertEqual(self._steer_inputs(), [*carried[:3], ("skip the docs", 300.0, "")])

    def _steer_inputs(self) -> list[tuple[object, ...]]:
        """Return the new database's ``(text, timestamp, user)`` messages, by text."""
        con = sqlite3.connect(f"file:{self.new}?mode=ro", uri=True)
        try:
            return con.execute(
                "SELECT text, timestamp, user FROM steer_inputs ORDER BY text"
            ).fetchall()
        finally:
            con.close()

    def test_a_tally_of_nothing_is_left_where_it_is(self) -> None:
        """A NULL key matches nothing, so copying it would repeat for ever.

        Today's schema forbids it, an older one did not, and the file
        being carried over is by definition an older machine's.
        """
        self._make(self.old, {})
        self._make(self.new, {"claude-opus-5": 1})
        con = sqlite3.connect(self.old)
        con.execute("DROP TABLE model_usage")
        con.execute(
            "CREATE TABLE model_usage (id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " model TEXT UNIQUE, count INTEGER DEFAULT 0, is_last INTEGER DEFAULT 0)")
        con.execute("INSERT INTO model_usage(model, count) VALUES (NULL, 7)")
        con.commit()
        con.close()

        self._carry()
        first = self._models(self.new)
        self._carry()

        self.assertEqual(first, {"claude-opus-5": 1})
        self.assertEqual(self._models(self.new), first)

    def test_the_deletions_of_the_replaced_database_are_kept_and_carried_out(self) -> None:
        """A task deleted on the server does not come back with the replacement.

        The old database recorded the deletion (``deleted_tasks``) but
        could not be merged from, so the sync never carried the deletion
        here; the replacement would otherwise bring the task back from
        this machine's copy.  The record comes over with the other
        unsynced tables, and is carried out on the new database -- on
        what the server never saw as well: a task of the deleted chat
        older than the deletion, and the sub-tasks of a deleted task.
        One of those that began after the deletion is recorded as
        deleted a millisecond after it began, whatever this machine's
        clock says (one began an hour from now).  What a chat's row said
        of a deleted task goes with it; the title the user typed stays.
        What the replacement says is shared of a deleted task goes too,
        and so do the shares and the owner of a deleted chat that has no
        task left (S): a chat still in use (C) keeps both, as the
        replacement has them, whatever the old database says of them.
        """
        self._make(self.old, {})
        self._make(self.new, {})
        ahead = time.time() + 3600
        con = sqlite3.connect(self.old)
        con.execute("INSERT INTO deleted_tasks VALUES ('T', 2000.0)")
        con.execute("INSERT INTO deleted_tasks VALUES ('E1', 2000.0)")
        con.execute("INSERT INTO deleted_chats VALUES ('C', 2000.0)")
        con.execute("INSERT INTO deleted_chats VALUES ('S', 2000.0)")
        con.execute("INSERT INTO shares VALUES ('task', 'NEW', 'bob@example.org', 'full', '', 0.5)")
        con.execute("INSERT INTO chat_owners VALUES ('C', 'ann@example.org')")
        con.commit()
        con.close()
        con = db_files.connect(self.new)
        tasks = (("T", "C", 1000.0, ""), ("UNSEEN", "C", 1500.0, ""),
                 ("SUB", "S", 1600.0, "UNSEEN"), ("NEW", "C", 3000.0, ""),
                 ("LATE", "L", 2500.0, "T"), ("LATE-SUB", "L", 2600.0, "LATE"),
                 ("AHEAD", "L", ahead, "E1"), ("AHEAD-SUB", "L", ahead + 1, "AHEAD"),
                 ("E1", "E", 1000.0, ""), ("K", "", 1.0, ""))
        for task_id, chat_id, timestamp, parent in tasks:
            con.execute(
                "INSERT INTO task_history(id, timestamp, task, chat_id, parent_task_id)"
                " VALUES (?, ?, ?, ?, ?)",
                (task_id, timestamp, f"task {task_id}", chat_id, parent))
            con.execute(
                "INSERT INTO events(task_id, seq, event_json, timestamp)"
                " VALUES (?, 0, '{}', ?)", (task_id, timestamp))
        con.executemany(
            "INSERT INTO chat_summaries(chat_id, summary, last_launched, last_finished,"
            " user_summary) VALUES (?, 's', 1000000, 1100000, ?)", [("C", ""), ("E", "Mine")])
        con.executemany(
            "INSERT INTO shares VALUES (?, ?, 'bob@example.org', 'read', '', 1.0)",
            [("task", "T"), ("task", "SUB"), ("task", "NEW"), ("chat", "C"), ("chat", "S"),
             ("project", "S")])
        con.executemany("INSERT INTO chat_owners VALUES (?, '')", [("C",), ("S",), ("E",)])
        con.commit()
        con.close()

        done = self._carry()

        self.assertIn("8 deleted task(s) removed", done.stdout)
        con = db_files.connect_read_only(self.new)
        try:
            self.assertEqual(
                [r[0] for r in con.execute("SELECT id FROM task_history ORDER BY id")],
                ["K", "NEW"])
            self.assertEqual(
                [r[0] for r in con.execute("SELECT task_id FROM events ORDER BY task_id")],
                ["K", "NEW"])
            self.assertEqual(
                con.execute("SELECT id, deleted_ts FROM deleted_tasks ORDER BY id").fetchall(),
                [("AHEAD", ahead + 0.001), ("AHEAD-SUB", ahead + 1 + 0.001), ("E1", 2000.0),
                 ("LATE", 2500.0 + 0.001), ("LATE-SUB", 2600.0 + 0.001), ("SUB", 2000.0),
                 ("T", 2000.0), ("UNSEEN", 2000.0)])
            # The chat is still in use (NEW is younger than the deletion): its row stays.
            self.assertEqual(
                con.execute(
                    "SELECT chat_id, summary, last_launched, last_finished, user_summary"
                    " FROM chat_summaries ORDER BY chat_id").fetchall(),
                [("C", "", 0, 0, ""), ("E", "", 0, 0, "Mine")])
            self.assertEqual(
                con.execute(
                    "SELECT kind, object_id, mode FROM shares ORDER BY kind, object_id").fetchall(),
                [("chat", "C", "read"), ("project", "S", "read"), ("task", "NEW", "read")])
            self.assertEqual(
                con.execute("SELECT chat_id, user FROM chat_owners ORDER BY chat_id").fetchall(),
                [("C", ""), ("E", "")])
        finally:
            con.close()
        # A second run changes nothing.
        self.assertIn("0 row(s) restored, 0 counter(s) raised", self._carry().stdout)

    def test_the_titles_typed_over_the_chats_come_back(self) -> None:
        """A title is the user's own words: no sync moves it, nothing recomputes it.

        It goes back over the chat's row (the generated summary stays), or
        into a row of its own for a chat whose tasks have not written one
        yet -- and nowhere for a chat the new database no longer has.
        """
        self._make(self.old, {})
        self._make(self.new, {})
        con = sqlite3.connect(self.old)
        con.executemany(
            "INSERT INTO chat_summaries(chat_id, summary, user_summary) VALUES (?, 'old', ?)",
            [("EMPTY", "typed here"), ("OTHER", "typed here too"), ("ROWLESS", "no row yet"),
             ("DELETED", "of a deleted chat"), ("UNTITLED", "")])
        con.commit()
        con.close()
        con = sqlite3.connect(self.new)
        con.executemany(
            "INSERT INTO task_history(id, timestamp, task, chat_id) VALUES (?, 1.0, 't', ?)",
            [(chat, chat) for chat in ("EMPTY", "OTHER", "ROWLESS", "UNTITLED")])
        con.executemany(
            "INSERT INTO chat_summaries(chat_id, summary, user_summary) VALUES (?, 'new', ?)",
            [("EMPTY", ""), ("OTHER", "typed elsewhere"), ("UNTITLED", "typed elsewhere")])
        con.execute("INSERT INTO deleted_chats VALUES ('DELETED', 2000.0)")
        con.commit()
        con.close()

        self.assertIn("3 row(s) restored, 0 counter(s) raised", self._carry().stdout)

        con = sqlite3.connect(f"file:{self.new}?mode=ro", uri=True)
        try:
            rows = con.execute(
                "SELECT chat_id, summary, user_summary FROM chat_summaries ORDER BY chat_id"
            ).fetchall()
        finally:
            con.close()
        self.assertEqual(rows, [
            ("EMPTY", "new", "typed here"), ("OTHER", "new", "typed here too"),
            ("ROWLESS", "", "no row yet"), ("UNTITLED", "new", "typed elsewhere")])
        self.assertIn("0 row(s) restored, 0 counter(s) raised", self._carry().stdout)

    def test_the_stars_and_pins_given_to_the_chats_come_back(self) -> None:
        """A star and a pin are the user's own marks, as a title is, and go back the same way.

        Each is put on the chat's row, or on the row its title just made
        for a chat whose tasks have not written one yet; a mark given in
        the new database stays, and a deleted chat gets nothing.
        """
        self._make(self.old, {})
        self._make(self.new, {})
        con = sqlite3.connect(self.old)
        con.executemany(
            "INSERT INTO chat_summaries(chat_id, summary, user_summary, is_favorite, is_pinned)"
            " VALUES (?, 'old', ?, ?, ?)",
            [("STARRED", "", 1, 0), ("ROWLESS", "typed here", 1, 1), ("DELETED", "", 1, 1),
             ("PLAIN", "", 0, 0), ("BOTH", "", 1, 0), ("PINNED", "", 0, 1)])
        con.commit()
        con.close()
        con = sqlite3.connect(self.new)
        con.executemany(
            "INSERT INTO task_history(id, timestamp, task, chat_id) VALUES (?, 1.0, 't', ?)",
            [(chat, chat) for chat in ("STARRED", "ROWLESS", "PLAIN", "BOTH", "PINNED")])
        con.executemany(
            "INSERT INTO chat_summaries(chat_id, summary, is_favorite) VALUES (?, 'new', ?)",
            [("STARRED", 0), ("PLAIN", 1), ("BOTH", 1), ("PINNED", 0)])
        con.execute("INSERT INTO deleted_chats VALUES ('DELETED', 2000.0)")
        con.commit()
        con.close()

        # ROWLESS counts three times: its title made the row, its star and
        # its pin went on it.
        self.assertIn("5 row(s) restored, 0 counter(s) raised", self._carry().stdout)

        con = sqlite3.connect(f"file:{self.new}?mode=ro", uri=True)
        try:
            rows = con.execute(
                "SELECT chat_id, summary, user_summary, is_favorite, is_pinned"
                " FROM chat_summaries ORDER BY chat_id"
            ).fetchall()
        finally:
            con.close()
        self.assertEqual(rows, [
            ("BOTH", "new", "", 1, 0), ("PINNED", "new", "", 0, 1),
            ("PLAIN", "new", "", 1, 0), ("ROWLESS", "", "typed here", 1, 1),
            ("STARRED", "new", "", 1, 0)])
        self.assertIn("0 row(s) restored, 0 counter(s) raised", self._carry().stdout)

    def test_the_projects_and_the_chats_in_them_come_back(self) -> None:
        """Projects are the machine's own, as its tallies are, and so is which chat is in which.

        A replacement from before projects existed gets the table and the
        chats' column.  A project only the old database had is inserted
        with its settings and a chat goes back into its project; a project
        both have keeps the new database's text and the later of the two
        timestamps.  A project's settings may hold API keys, so the
        replacement is made its owner's alone before they are written.
        """
        with_key = '{"api_keys": {"ANTHROPIC_API_KEY": "sk-ant-carried"}, "max_budget": 7.0}'
        self._make(self.old, {})
        self._make(self.new, {})
        con = sqlite3.connect(self.old)
        con.executemany(
            "INSERT INTO projects(id, name, settings, is_pinned, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, 100.0, ?)",
            [("P1", "Paper", with_key, 1, 200.0), ("P2", "Thesis", "{}", 0, 300.0)])
        con.executemany(
            "INSERT INTO chat_summaries(chat_id, summary, project_id) VALUES (?, 'old', ?)",
            [("IN", "P1"), ("OUT", "")])
        con.commit()
        con.close()
        con = sqlite3.connect(self.new)
        con.execute("DROP TABLE projects")
        con.execute("ALTER TABLE chat_summaries DROP COLUMN project_id")
        con.executemany(
            "INSERT INTO task_history(id, timestamp, task, chat_id) VALUES (?, 1.0, 't', ?)",
            [("IN", "IN"), ("OUT", "OUT")])
        con.commit()
        con.close()
        os.chmod(self.new, 0o644)

        # Two projects and the chat's place in one of them.
        self.assertIn("3 row(s) restored, 0 counter(s) raised", self._carry().stdout)
        if not IS_WINDOWS:  # Windows chmod carries no group/other bits
            self.assertEqual(stat.S_IMODE(os.stat(self.new).st_mode), 0o600)
        con = sqlite3.connect(self.new)
        con.execute("UPDATE projects SET name = 'Renamed', updated_at = 250.0 WHERE id = 'P2'")
        con.commit()
        con.close()
        self.assertIn("0 row(s) restored, 1 counter(s) raised", self._carry().stdout)

        con = sqlite3.connect(f"file:{self.new}?mode=ro", uri=True)
        try:
            projects = con.execute(
                "SELECT id, name, settings, is_pinned, updated_at FROM projects ORDER BY id"
            ).fetchall()
            chats = con.execute(
                "SELECT chat_id, project_id FROM chat_summaries ORDER BY chat_id").fetchall()
        finally:
            con.close()
        self.assertEqual(projects, [
            ("P1", "Paper", with_key, 1, 200.0), ("P2", "Renamed", "{}", 0, 300.0)])
        self.assertEqual(chats, [("IN", "P1")])

    def _jobs(self, path: Path) -> list[tuple[str, str]]:
        """Return the scheduled jobs of a database: its ``(id, job)`` rows in list order."""
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            return con.execute("SELECT id, job FROM cron ORDER BY rowid").fetchall()
        finally:
            con.close()

    def test_the_scheduled_jobs_come_back(self) -> None:
        """The jobs of ``kiss-cron`` are the machine's own: the rows of ``cron``.

        No snapshot carries a job to another machine (it would fire on
        both), so a replacement has none, and it may be from before the
        jobs were kept in the database.  It gets the table and every job
        of the replaced database in list order, two under one id
        included.  A job holds a prompt or a command, so the replacement
        is made its owner's alone before they are written.  Repeating
        the carry-over adds nothing, nor does a replaced database from
        before the table.
        """
        jobs = [
            ("a1", '{"id": "a1", "name": "nightly", "prompt": "summarize the mail"}'),
            ("b2", '{"id": "b2", "name": "one of a hand-made pair"}'),
            ("b2", '{"id": "b2", "name": "the other of the pair"}'),
        ]
        self._make(self.old, {})
        self._make(self.new, {})
        con = sqlite3.connect(self.old)
        con.executemany("INSERT INTO cron(id, job) VALUES (?, ?)", jobs)
        con.commit()
        con.close()
        con = sqlite3.connect(self.new)
        con.execute("DROP TABLE cron")
        con.commit()
        con.close()
        os.chmod(self.new, 0o644)

        self.assertIn("3 row(s) restored, 0 counter(s) raised", self._carry().stdout)
        self.assertEqual(self._jobs(self.new), jobs)
        if not IS_WINDOWS:  # Windows chmod carries no group/other bits
            self.assertEqual(stat.S_IMODE(os.stat(self.new).st_mode), 0o600)
        self.assertIn("0 row(s) restored, 0 counter(s) raised", self._carry().stdout)
        con = sqlite3.connect(self.old)
        con.execute("DROP TABLE cron")
        con.commit()
        con.close()
        self.assertIn("0 row(s) restored, 0 counter(s) raised", self._carry().stdout)
        self.assertEqual(self._jobs(self.new), jobs)
        # The table the script made is the scheduler's: it lists the jobs.
        home = self.tmp / "home"
        home.mkdir()
        os.replace(self.new, home / "history.db")
        self.assertEqual(
            [job["name"] for job in cron_agent.load_jobs(strict=True, home=home)],
            ["nightly", "one of a hand-made pair", "the other of the pair"],
        )

    def _columns(self, path: Path, table: str) -> list[tuple[object, ...]]:
        """Return the declaration of every column of a table (``PRAGMA table_info``)."""
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            return con.execute(f"PRAGMA table_info({table})").fetchall()
        finally:
            con.close()

    def _shared(self, columns: str = "object_id, grantee") -> list[tuple[object, ...]]:
        """Return what the new database shares with whom: ``(object_id, grantee)`` rows.

        Args:
            columns: The columns of ``shares`` to return instead.
        """
        con = sqlite3.connect(f"file:{self.new}?mode=ro", uri=True)
        try:
            return con.execute(
                f"SELECT {columns} FROM shares ORDER BY object_id, grantee").fetchall()
        finally:
            con.close()

    def test_what_is_shared_and_whose_each_chat_is_come_back(self) -> None:
        """Shares and the owners of chats are the machine's own, as its projects are.

        The replacement here is from before either existed: it gets both
        tables as the daemon declares them, and the creator of each
        project.  A share comes back when what it names is in the new
        database -- the project, carried over just before; a task and a
        chat that are there -- and not when a deletion took it or the
        replacement never had it.  Every chat gets its owner: the old
        database's word first, which remembers who began a chat whose
        first task is gone, else the user of the chat's oldest task that
        is no sub-agent's.
        """
        self._make(self.old, {})
        self._make(self.new, {})
        con = sqlite3.connect(self.old)
        con.execute(
            "INSERT INTO projects(id, name, user) VALUES ('P1', 'Paper', 'ann@example.org')")
        con.executemany(
            "INSERT INTO shares VALUES (?, ?, 'bob@example.org', 'read', 'ann@example.org', 9.0)",
            [("chat", "KEPT"), ("task", "k1"), ("project", "P1"), ("chat", "GONE"),
             ("task", "g1"), ("chat", "NEVER-HERE"), ("folder", "k1")])
        con.executemany(
            "INSERT INTO chat_owners VALUES (?, ?)",
            [("KEPT", "ann@example.org"), ("GONE", "ann@example.org"),
             ("FIRST-GONE", "bob@example.org"), ("NEVER-HERE", "bob@example.org")])
        con.execute("INSERT INTO deleted_chats VALUES ('GONE', 5000.0)")
        con.commit()
        con.close()
        con = sqlite3.connect(self.new)
        con.execute("DROP TABLE shares")
        con.execute("DROP TABLE chat_owners")
        con.execute("ALTER TABLE projects DROP COLUMN user")
        con.executemany(
            "INSERT INTO task_history(id, timestamp, task, chat_id, parent_task_id, user)"
            " VALUES (?, ?, 't', ?, ?, ?)",
            [("k1", 1.0, "KEPT", "", "ann@example.org"),
             ("g1", 1.0, "GONE", "", "ann@example.org"),
             ("f2", 2.0, "FIRST-GONE", "", "ann@example.org"),
             ("n2", 2.0, "NEW-ONLY", "", "ann@example.org"),
             ("n1", 1.0, "NEW-ONLY", "", "cy@example.org"),
             ("n0", 0.5, "NEW-ONLY", "n1", "bob@example.org"),
             ("s1", 1.0, "SUB-ONLY", "elsewhere", "bob@example.org")])
        con.commit()
        con.close()

        done = self._carry()

        # The project, the deletion of a chat and three shares.
        self.assertIn(
            "5 row(s) restored, 0 counter(s) raised, 1 deleted task(s) removed", done.stdout)
        con = sqlite3.connect(f"file:{self.new}?mode=ro", uri=True)
        try:
            self.assertEqual(
                con.execute("SELECT * FROM shares ORDER BY kind, object_id").fetchall(),
                [(kind, object_id, "bob@example.org", "read", "ann@example.org", 9.0)
                 for kind, object_id in (("chat", "KEPT"), ("project", "P1"), ("task", "k1"))])
            self.assertEqual(
                con.execute("SELECT chat_id, user FROM chat_owners ORDER BY chat_id").fetchall(),
                [("FIRST-GONE", "bob@example.org"), ("KEPT", "ann@example.org"),
                 ("NEW-ONLY", "cy@example.org")])
            self.assertEqual(
                con.execute("SELECT id, user FROM projects").fetchall(),
                [("P1", "ann@example.org")])
            self.assertEqual(
                con.execute(
                    "SELECT tbl_name FROM sqlite_master WHERE name = 'idx_shares_grantee'"
                ).fetchall(), [("shares",)])
        finally:
            con.close()
        for table in ("shares", "chat_owners", "projects"):
            self.assertEqual(self._columns(self.new, table), self._columns(self.old, table))
        self.assertIn("0 row(s) restored, 0 counter(s) raised", self._carry().stdout)

    def test_the_messages_that_wait_for_an_owner_come_back(self) -> None:
        """Audit K1-2: a message written with ask starts no task, so its row is its only copy.

        The rows of ``write_requests`` went with the replaced database.  Each comes
        back whole for a chat that is there, not for one a deletion took, and not
        over the message its sender has waiting in the replacement by then.  The
        replacement here is from before the table existed.
        """
        self._make(self.old, {})
        self._make(self.new, {})
        waiting = [
            ("KEPT", "bob@example.org", 0, 1, "r1", '{"prompt": "a guest asks"}', 7.0),
            ("KEPT", "", 1, 0, "r2", '{"prompt": "the owner asks"}', 8.0),
            ("GONE", "bob@example.org", 0, 0, "r3", '{"prompt": "of a deleted chat"}', 9.0),
        ]
        con = sqlite3.connect(self.old)
        con.executemany("INSERT INTO write_requests VALUES (?, ?, ?, ?, ?, ?, ?)", waiting)
        con.execute("INSERT INTO deleted_chats VALUES ('GONE', 5000.0)")
        con.commit()
        con.close()
        con = sqlite3.connect(self.new)
        con.execute("DROP TABLE write_requests")
        con.executemany(
            "INSERT INTO task_history(id, timestamp, task, chat_id) VALUES (?, 1.0, 't', ?)",
            [("k1", "KEPT"), ("g1", "GONE")])
        con.commit()
        con.close()

        done = self._carry()

        # The deletion of a chat and the two messages of the chat that is there.
        self.assertIn(
            "3 row(s) restored, 0 counter(s) raised, 1 deleted task(s) removed", done.stdout)
        self.assertEqual(self._waiting(), waiting[:2])
        self.assertEqual(
            self._columns(self.new, "write_requests"), self._columns(self.old, "write_requests"))
        # The guest's message was answered and they wrote another: a repeat leaves it whole.
        another = ("KEPT", "bob@example.org", 0, 0, "r9", '{"prompt": "another"}', 1.0)
        con = sqlite3.connect(self.new)
        con.execute("DELETE FROM write_requests WHERE id = 'r1'")
        con.execute("INSERT INTO write_requests VALUES (?, ?, ?, ?, ?, ?, ?)", another)
        con.commit()
        con.close()
        self.assertIn("0 row(s) restored, 0 counter(s) raised", self._carry().stdout)
        self.assertEqual(self._waiting(), [waiting[1], another])

    def _waiting(self) -> list[tuple[object, ...]]:
        """Return the messages that wait in the new database for an owner, by id."""
        con = sqlite3.connect(f"file:{self.new}?mode=ro", uri=True)
        try:
            return con.execute("SELECT * FROM write_requests ORDER BY id").fetchall()
        finally:
            con.close()

    def test_a_share_that_does_not_come_back_ends_what_it_allowed(self) -> None:
        """What was added after a task shared in full mode is not shared once that task is gone.

        Whoever was shared a task in full mode got a share in full mode
        of each task they added to its chat after it, and a daemon that
        serves several users ends those with the share.
        The replacement shares T1 with Bob, which a deletion the old
        database records takes; the old database shares T2 with him,
        which the replacement does not hold.  Bob's shares of what he
        added after either are gone: the replacement's own (F1, F2B) and
        the old database's (F1, F1B, F2), which are not counted as
        restored and do not come back on a second run either.  Ann's
        share of F2 comes back, and Bob's of his task in a chat where
        nothing of his ended.  Only that old database is kept from
        giving what ended, and only that: another database that holds
        the very share of F2 gives it back, and the first one gives its
        share of F2 once it is one to read and its share of F1B once it
        was made at another moment, while its share of F1 leaves the
        one that came back since as it is.
        """
        self._make(self.old, {})
        self._make(self.new, {})
        tasks = (
            "INSERT INTO task_history(id, timestamp, task, chat_id, user)"
            " VALUES (?, 1.0, 't', ?, ?)")
        shares = "INSERT INTO shares VALUES ('task', ?, ?, 'full', 'cy@example.org', 1.0)"
        con = sqlite3.connect(self.old)
        con.execute("INSERT INTO deleted_tasks VALUES ('T1', 2000.0)")
        con.executemany(
            tasks, [("T2", "C2", "cy@example.org"), ("F2", "C2", "bob@example.org"),
                    ("F1", "C1", "bob@example.org")])
        con.executemany(
            shares, [("T2", "bob@example.org"), ("F2", "bob@example.org"),
                     ("F2", "ann@example.org"), ("K", "bob@example.org"),
                     ("F1", "bob@example.org"), ("F1B", "bob@example.org")])
        con.commit()
        con.close()
        con = sqlite3.connect(self.new)
        con.executemany(
            tasks, [("T1", "C1", "cy@example.org"), ("F1", "C1", "bob@example.org"),
                    ("F1B", "C1", "bob@example.org"), ("F2", "C2", "bob@example.org"),
                    ("F2B", "C2", "bob@example.org"), ("K", "C3", "bob@example.org")])
        con.executemany(
            shares, [("T1", "bob@example.org"), ("F1", "bob@example.org"),
                     ("F2B", "bob@example.org")])
        con.commit()
        con.close()

        done = self._carry()

        # The deletion of T1 and two shares.
        self.assertIn(
            "3 row(s) restored, 0 counter(s) raised, 1 deleted task(s) removed", done.stdout)
        con = sqlite3.connect(f"file:{self.new}?mode=ro", uri=True)
        try:
            self.assertEqual(
                [r[0] for r in con.execute("SELECT id FROM task_history ORDER BY id")],
                ["F1", "F1B", "F2", "F2B", "K"])
        finally:
            con.close()
        left = [("F2", "ann@example.org"), ("K", "bob@example.org")]
        self.assertEqual(self._shared(), left)
        self.assertIn("0 row(s) restored, 0 counter(s) raised", self._carry().stdout)
        self.assertEqual(self._shared(), left)
        first, self.old = self.old, self.tmp / "later.db"
        self._make(self.old, {})
        con = sqlite3.connect(self.old)
        con.execute(
            "INSERT INTO shares VALUES"
            " ('task', 'F1', 'bob@example.org', 'full', 'cy@example.org', 0.5),"
            " ('task', 'F2', 'bob@example.org', 'full', 'cy@example.org', 1.0)")
        con.commit()
        con.close()
        self.assertIn("2 row(s) restored, 0 counter(s) raised", self._carry().stdout)
        self.old = first
        con = sqlite3.connect(self.old)
        con.execute("UPDATE shares SET mode = 'read' WHERE object_id = 'F2' AND mode = 'full'"
                    " AND grantee = 'bob@example.org'")
        con.execute("UPDATE shares SET created_at = 3.0 WHERE object_id = 'F1B'")
        con.commit()
        con.close()
        self.assertIn("2 row(s) restored, 0 counter(s) raised", self._carry().stdout)
        self.assertEqual(
            self._shared("object_id, grantee, mode, created_at"),
            [("F1", "bob@example.org", "full", 0.5), ("F1B", "bob@example.org", "full", 3.0),
             ("F2", "ann@example.org", "full", 1.0), ("F2", "bob@example.org", "read", 1.0),
             ("K", "bob@example.org", "full", 1.0)])

    def test_either_database_may_be_from_before_tasks_recorded_their_user(self) -> None:
        """Each database is asked only for what is read from it.

        The old database shares T with Bob in full mode, and F, which he
        added to its chat after it; the replacement holds F alone, so
        the share of T stays behind and takes the one of F with it.
        That takes the chat of T, which the old database's row says
        whatever else it records, and whose F is: the replacement's
        word, or the old database's when the replacement is from before
        tasks recorded their user.  When neither records it, nobody can
        say that F is Bob's, and his share of it comes back.  The chat
        of F is the replacement's word in every case: in another chat
        there, F was not added after T, and its share comes back.  And
        the old database speaks for its own F only: what the
        replacement began under that id after a deletion it records
        took the old database's F -- with F itself, with its chat or
        with the task it was a sub-task of -- is another task, and the
        share of it stays.

        All of it holds for T and F shared with everybody to write with
        ask: F is not their sharer's (Cy's), so it was added through
        the share of T as well.
        """
        legacy = (
            "CREATE TABLE task_history (id TEXT PRIMARY KEY, timestamp REAL NOT NULL,"
            " task TEXT NOT NULL, chat_id TEXT)")
        back = [("F", "bob@example.org")]
        moved = ["UPDATE task_history SET chat_id = 'D'"]
        later = [
            "UPDATE task_history SET timestamp = 200.0",
            "INSERT INTO shares VALUES"
            " ('task', 'F', 'bob@example.org', 'full', 'cy@example.org', 201.0)"]
        deletions = (
            ["INSERT INTO deleted_tasks VALUES ('F', 100.0)"],
            ["INSERT INTO deleted_chats VALUES ('C', 100.0)"],
            ["INSERT INTO deleted_tasks VALUES ('P', 100.0)",
             "UPDATE old.task_history SET parent_task_id = 'P' WHERE id = 'F'"])
        cases = (
            (False, True, [], 0, []), (True, False, [], 0, []), (False, False, [], 1, back),
            (True, False, moved, 1, back),
            *((True, False, later + deletion, 0, back) for deletion in deletions))
        whom = (("bob@example.org", "full"), ("*", "ask"))
        for case, ((old_says, new_says, changes, restored, bobs), (grantee, mode)) in enumerate(
            itertools.product(cases, whom)
        ):
            shared = [(task_id, grantee) for task_id, _ in bobs]
            with self.subTest(
                old_says=old_says, new_says=new_says, changes=changes, grantee=grantee,
            ):
                self.old, self.new = self.tmp / f"old{case}.db", self.tmp / f"new{case}.db"
                for path, says, users in (
                    (self.old, old_says, {"T": "cy@example.org", "F": "bob@example.org"}),
                    (self.new, new_says, {"F": "bob@example.org"}),
                ):
                    self._make(path, {})
                    con = sqlite3.connect(path)
                    if not says:
                        con.execute("DROP TABLE task_history")
                        con.execute(legacy)
                    con.executemany(
                        "INSERT INTO task_history(id, timestamp, task, chat_id)"
                        " VALUES (?, 1.0, 't', 'C')", [(task_id,) for task_id in users])
                    if says:
                        con.executemany(
                            "UPDATE task_history SET user = ? WHERE id = ?",
                            [(user, task_id) for task_id, user in users.items()])
                    con.commit()
                    con.close()
                con = sqlite3.connect(self.new)
                con.execute("ATTACH DATABASE ? AS old", (str(self.old),))
                for change in changes:
                    con.execute(
                        change.replace("'bob@example.org', 'full'", f"'{grantee}', '{mode}'"),
                    )
                con.commit()
                con.close()
                con = sqlite3.connect(self.old)
                con.executemany(
                    "INSERT INTO shares VALUES ('task', ?, ?, ?, 'cy@example.org', 1.0)",
                    [("T", grantee, mode), ("F", grantee, mode)])
                con.commit()
                con.close()

                done = self._carry()

                self.assertIn(f"{restored} row(s) restored, 0 counter(s) raised", done.stdout)
                self.assertEqual(self._shared(), shared)

    def test_a_replaced_database_from_before_sharing_still_gives_its_projects(self) -> None:
        """Its projects name no creator and come back as the machine owner's; it has no shares.

        What the replacement itself says is shared stays; a chat it has
        an owner row for keeps that row, and one it has none for gets
        the user of its first task.
        """
        self._make(self.old, {})
        self._make(self.new, {})
        con = sqlite3.connect(self.old)
        con.execute("DROP TABLE shares")
        con.execute("DROP TABLE chat_owners")
        con.execute("ALTER TABLE projects DROP COLUMN user")
        con.execute("INSERT INTO projects(id, name) VALUES ('P1', 'Paper')")
        con.commit()
        con.close()
        con = sqlite3.connect(self.new)
        con.executemany(
            "INSERT INTO task_history(id, timestamp, task, chat_id, user)"
            " VALUES (?, 1.0, 't', ?, ?)",
            [("c1", "C", "ann@example.org"), ("d1", "D", "bob@example.org")])
        con.execute("INSERT INTO shares VALUES ('chat', 'C', 'bob@example.org', 'read', '', 5.0)")
        con.execute("INSERT INTO chat_owners VALUES ('C', 'cy@example.org')")
        con.commit()
        con.close()

        self.assertIn("1 row(s) restored, 0 counter(s) raised", self._carry().stdout)

        con = sqlite3.connect(f"file:{self.new}?mode=ro", uri=True)
        try:
            self.assertEqual(
                con.execute("SELECT id, name, user FROM projects").fetchall(),
                [("P1", "Paper", "")])
            self.assertEqual(
                con.execute("SELECT kind, object_id, mode FROM shares").fetchall(),
                [("chat", "C", "read")])
            self.assertEqual(
                con.execute("SELECT * FROM chat_owners ORDER BY chat_id").fetchall(),
                [("C", "cy@example.org"), ("D", "bob@example.org")])
        finally:
            con.close()

    def test_a_replacement_from_before_chats_gets_no_shares_and_no_owners(self) -> None:
        """A task table without chat ids cannot say what a share or an owner row is about.

        The deletions are carried out all the same, and the share of a
        deleted task goes with it.  The web app gives such a database
        its columns, and the owners of its chats, when it opens it.
        """
        self._make(self.old, {})
        self._make(self.new, {})
        con = sqlite3.connect(self.old)
        con.execute("INSERT INTO shares VALUES ('task', 'k1', 'bob@example.org', 'read', '', 1.0)")
        con.execute("INSERT INTO chat_owners VALUES ('C', 'ann@example.org')")
        con.execute("INSERT INTO deleted_tasks VALUES ('g1', 2000.0)")
        con.commit()
        con.close()
        con = sqlite3.connect(self.new)
        con.execute("DROP TABLE task_history")
        con.execute("DROP TABLE chat_owners")
        con.execute(
            "CREATE TABLE task_history"
            " (id TEXT PRIMARY KEY, timestamp REAL NOT NULL, task TEXT NOT NULL)")
        con.executemany("INSERT INTO task_history VALUES (?, 1000.0, 't')", [("k1",), ("g1",)])
        con.execute("INSERT INTO shares VALUES ('task', 'g1', 'bob@example.org', 'read', '', 1.0)")
        con.commit()
        con.close()

        done = self._carry()

        # The record of the deletion came over and was carried out.
        self.assertIn(
            "1 row(s) restored, 0 counter(s) raised, 1 deleted task(s) removed", done.stdout)
        con = sqlite3.connect(f"file:{self.new}?mode=ro", uri=True)
        try:
            self.assertEqual(con.execute("SELECT id FROM task_history").fetchall(), [("k1",)])
            self.assertEqual(con.execute("SELECT * FROM shares").fetchall(), [])
            self.assertEqual(
                con.execute("SELECT 1 FROM sqlite_master WHERE name = 'chat_owners'").fetchall(),
                [])
        finally:
            con.close()

    def test_a_table_that_does_not_fit_the_new_one_is_left_alone(self) -> None:
        """A table is carried whole or not at all.

        One the old database has a column of that the new one lacks
        cannot be copied whole, and one keyed by its row number has no
        key that names the same row in both files.
        """
        self._make(self.old, {"claude-opus-5": 3})
        self._make(self.new, {})
        for path in (self.old, self.new):
            con = sqlite3.connect(path)
            con.execute("DROP TABLE frequent_tasks")
            con.execute("CREATE TABLE frequent_tasks (task INTEGER PRIMARY KEY, count INTEGER)")
            con.commit()
            con.close()
        con = sqlite3.connect(self.old)
        con.execute("ALTER TABLE model_usage ADD COLUMN mood TEXT")
        con.execute("INSERT INTO frequent_tasks VALUES (7, 3)")
        con.commit()
        con.close()

        self.assertIn("0 row(s) restored, 0 counter(s) raised", self._carry().stdout)

        self.assertEqual(self._models(self.new), {})
        con = sqlite3.connect(f"file:{self.new}?mode=ro", uri=True)
        try:
            self.assertEqual(con.execute("SELECT * FROM frequent_tasks").fetchall(), [])
        finally:
            con.close()

    def test_a_database_from_before_titles_has_none_to_give(self) -> None:
        """Its older schema is skipped, not tripped over: the tallies still come back."""
        self._make(self.old, {"claude-opus-5": 3})
        self._make(self.new, {})
        con = sqlite3.connect(self.old)
        con.execute("DROP TABLE chat_summaries")
        con.execute("CREATE TABLE chat_summaries (chat_id TEXT PRIMARY KEY, summary TEXT)")
        con.commit()
        con.close()

        self._carry()

        self.assertEqual(self._models(self.new), {"claude-opus-5": 3})

    def test_reading_the_replaced_database_leaves_no_debris_and_loses_no_wal_row(self) -> None:
        """The empty -wal and the -shm a reader makes are debris; a -wal with rows is not.

        ``history.db`` is in WAL mode.  The second carry-over is held at
        its first write, the old database attached, while a writer commits
        to it: the row is in a -wal that was not there when it started, and
        is folded into the database before that -wal goes.
        """
        self._make(self.old, {})
        self._make(self.new, {})
        con = sqlite3.connect(self.old)
        con.execute("PRAGMA journal_mode=WAL")
        con.close()
        # Each database is its history file and its events file.
        made = sorted(os.listdir(self.tmp))
        self.assertEqual(made, ["new.db", "new.db.events", "old.db", "old.db.events"])
        self._carry()
        self.assertEqual(sorted(os.listdir(self.tmp)), made)
        lock = sqlite3.connect(self.new, isolation_level=None)
        lock.execute("BEGIN IMMEDIATE")
        with ThreadPoolExecutor(max_workers=1) as pool:
            carrying = pool.submit(self._carry)
            try:
                deadline = time.monotonic() + 60
                while not os.path.exists(f"{self.old}-wal") and time.monotonic() < deadline:
                    time.sleep(0.01)
                con = sqlite3.connect(self.old)
                con.execute("INSERT INTO model_usage(model, count) VALUES ('gpt-5.6-sol', 7)")
                con.commit()
                con.close()
            finally:
                lock.close()
        carrying.result()
        self.assertEqual(sorted(os.listdir(self.tmp)), made)
        self.assertEqual(self._models(self.old), {"gpt-5.6-sol": 7})
        self.assertEqual(self._models(self.new), {"gpt-5.6-sol": 7})

    def test_a_connection_still_open_on_the_replaced_database_keeps_its_index(self) -> None:
        """The -shm is where the connections of a WAL database see each other's locks.

        A writer opens the replaced database while the carry-over reads it
        and is still connected when the carry-over is done.  With the -shm
        unlinked under it -- "the reader made it" -- the next process to
        open the database makes an index of its own: the two write at once,
        and a row one of them committed is gone.  That next writer has to
        be another process: the connections of one share one mapping.
        """
        self._make(self.old, {})
        self._make(self.new, {})
        con = sqlite3.connect(self.old)
        con.execute("PRAGMA journal_mode=WAL")
        con.close()
        lock = sqlite3.connect(self.new, isolation_level=None)
        lock.execute("BEGIN IMMEDIATE")
        with ThreadPoolExecutor(max_workers=1) as pool:
            carrying = pool.submit(self._carry)
            try:
                deadline = time.monotonic() + 60
                while not os.path.exists(f"{self.old}-shm") and time.monotonic() < deadline:
                    time.sleep(0.01)
                writer = sqlite3.connect(self.old, isolation_level=None)
                writer.execute("INSERT INTO model_usage(model, count) VALUES ('first', 1)")
            finally:
                lock.close()
        carrying.result()
        second = (
            "import sqlite3, sys\n"
            "con = sqlite3.connect(sys.argv[1], timeout=0.2, isolation_level=None)\n"
            "con.execute('BEGIN IMMEDIATE')\n"
            "con.execute(\"INSERT INTO model_usage(model, count) VALUES ('second', 2)\")\n"
            "con.execute('COMMIT')\n"
        )
        try:
            writer.execute("BEGIN IMMEDIATE")
            shut_out = _run(sys.executable, "-c", second, str(self.old))
            self.assertEqual(shut_out.returncode, 1, "two write transactions at once")
            self.assertIn("database is locked", shut_out.stderr)
            writer.execute("INSERT INTO model_usage(model, count) VALUES ('held', 3)")
            writer.execute("COMMIT")
        finally:
            writer.close()
        done = _run(sys.executable, "-c", second, str(self.old))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self._models(self.old), {"first": 1, "held": 3, "second": 2})

    def test_a_wal_kept_beside_the_replaced_database_is_read_and_left_as_it_is(self) -> None:
        """The swap keeps a -wal it could not fold in as a copy beside the file."""
        self._make(self.old, {})
        self._make(self.new, {})
        kept = self.tmp / "kept.db"
        writer = sqlite3.connect(self.old)
        try:
            writer.execute("PRAGMA journal_mode=WAL")
            writer.execute("INSERT INTO model_usage(model, count) VALUES ('gpt-5.6-sol', 7)")
            writer.commit()
            shutil.copy(self.old, kept)
            shutil.copy(f"{self.old}-wal", f"{kept}-wal")
        finally:
            writer.close()
        self.old = kept
        wal = Path(f"{kept}-wal").read_bytes()

        self._carry()

        self.assertEqual(Path(f"{kept}-wal").read_bytes(), wal)
        self.assertEqual(self._models(self.new), {"gpt-5.6-sol": 7})

    def _add_tasks(self, path: Path, tasks: list[tuple[object, ...]]) -> None:
        """Add task rows ``(id, timestamp, cost, tokens, steps, model_costs)`` to a database."""
        con = sqlite3.connect(path)
        con.executemany(
            "INSERT INTO task_history(id, timestamp, task, cost, tokens, steps, model_costs)"
            " VALUES (?, ?, 't', ?, ?, ?, ?)", tasks)
        con.commit()
        con.close()

    def _rows(self, table: str, columns: str) -> list[tuple[object, ...]]:
        """Return *columns* of every row of a table of the new database, in their order."""
        con = sqlite3.connect(f"file:{self.new}?mode=ro", uri=True)
        try:
            return con.execute(f"SELECT {columns} FROM {table} ORDER BY {columns}").fetchall()
        finally:
            con.close()

    def test_what_a_task_cost_is_never_lowered_by_the_replacement(self) -> None:
        """The new database's copy of a task says what it cost when the copy was made.

        The replaced database went on charging its row (a side call that
        ended after the task): each of the three sums is raised to the
        larger one, and the split by model comes with them from a row that
        is behind in none.  A row that began at another moment is another
        task under a reused id, and no task comes back by being carried.
        A sum that is not behind stays as it is stored, whatever a foreign
        tool stored ("odd": counts that are no whole numbers), and such a
        count is not taken for the whole number below it: the row that
        says 1 token is behind the one that says 1.5, and so is its split.
        """
        self._make(self.old, {})
        self._make(self.new, {})
        self._add_tasks(self.old, [
            ("late", 1.0, 5.0, 500, 5, "of 5"), ("ahead", 1.0, 1.0, 100, 1, "of 1"),
            ("mixed", 1.0, 5.0, 100, 1, "of 5"), ("reused", 1.0, 9.0, 900, 9, "of 9"),
            ("only the old one's", 1.0, 7.0, 700, 7, "of 7"), ("odd", 1.0, 2.0, 1, 3, "of 2"),
        ])
        self._add_tasks(self.new, [
            ("late", 1.0, 1.0, 100, 1, "of 1"), ("ahead", 1.0, 3.0, 300, 3, "of 3"),
            ("mixed", 1.0, 1.0, 400, 4, "of 1"), ("reused", 2.0, 2.0, 200, 2, "of 2"),
            ("odd", 1.0, 1.0, 1.5, 2.75, "of 1"),
        ])

        first = self._carry()

        self.assertEqual(
            self._rows("task_history", "id, cost, tokens, steps, model_costs"),
            [("ahead", 3.0, 300, 3, "of 3"), ("late", 5.0, 500, 5, "of 5"),
             ("mixed", 5.0, 400, 4, "of 1"), ("odd", 2.0, 1.5, 3, "of 1"),
             ("reused", 2.0, 200, 2, "of 2")])
        self.assertIn("3 counter(s) raised", first.stdout)
        self.assertIn("0 counter(s) raised", self._carry().stdout)
        # A replaced database from before rows held their split still says what they cost.
        con = sqlite3.connect(self.old)
        con.execute("ALTER TABLE task_history DROP COLUMN model_costs")
        con.execute("UPDATE task_history SET cost = 9 WHERE id = 'ahead'")
        con.commit()
        con.close()
        self._carry()
        self.assertEqual(
            self._rows("task_history", "id, cost, model_costs")[0], ("ahead", 9.0, "of 3"))

    def test_the_account_of_sub_agents_on_other_machines_comes_back_whole(self) -> None:
        """What a task was charged for a sub-agent elsewhere is the replaced daemon's own record.

        Without the record a later charge to the sub-agent is never passed
        on to its parent, and the late charges a row holds are dropped by
        the next snapshot of its ledger.  A record is the baseline of what
        its daemon charges next, true beside that daemon's totals only: it
        comes back where the new database holds the same chain and says
        more of none of its rows ("p").  A task the new database's daemon
        keeps a record of is that daemon's, its totals and charges too
        ("q").  A task the new database says more of was charged since by
        somebody else, and the old baseline would charge it again
        ("ahead", which keeps its own list of charges, and "under", whose
        parent is); so would the baseline of a task whose parent is not
        there and may come later, charged ("orphan").  A task that began
        at another moment is another task under a reused id ("r"), and
        the account of a database whose rows do not say when they began
        is nobody's to give.
        """
        self._make(self.old, {})
        self._make(self.new, {})
        tasks: list[tuple[object, ...]] = [
            ("p", 1.0, 5.0, 500, 5, ""), ("under", 1.0, 1.0, 100, 1, ""),
            ("orphan", 1.0, 1.0, 100, 1, ""),
        ]
        self._add_tasks(self.old, [
            *tasks, ("q", 1.0, 6.0, 600, 6, ""), ("ahead", 1.0, 7.0, 700, 7, ""),
            ("top", 1.0, 3.0, 300, 3, ""), ("gone", 1.0, 1.0, 100, 1, ""),
            ("r", 1.0, 1.0, 100, 1, ""),
        ])
        self._add_tasks(self.new, [
            *tasks, ("q", 1.0, 2.0, 200, 2, ""), ("ahead", 1.0, 9.0, 700, 7, ""),
            ("top", 1.0, 3.0, 300, 4, ""), ("r", 2.0, 1.0, 100, 1, ""),
        ])
        for path in (self.old, self.new):
            con = sqlite3.connect(path)
            con.execute("UPDATE task_history SET parent_task_id = 'top' WHERE id = 'under'")
            con.execute("UPDATE task_history SET parent_task_id = 'away' WHERE id = 'orphan'")
            con.commit()
            con.close()
        record = (
            "INSERT INTO remote_subtasks(task_id, parent_task_id, machine, model, cost, tokens,"
            " steps, timestamp) VALUES (?, ?, 'gpu', 'm', ?, ?, ?, 1.0)"
        )
        charge = (
            "INSERT INTO remote_charges(task_id, parent_task_id, cost, tokens, steps, settled)"
            " VALUES (?, ?, ?, 100, 1, 1)"
        )
        con = sqlite3.connect(self.old)
        con.executemany(record, [
            ("x", "p", 3.0, 300, 3), ("y", "q", 4.0, 400, 4), ("z", "gone", 1.0, 100, 1),
            ("w", "r", 1.0, 100, 1), ("u", "ahead", 2.0, 200, 2), ("v", "under", 1.0, 100, 1),
            ("s", "orphan", 1.0, 100, 1),
        ])
        con.executemany(charge, [
            ("x", "p", 1.0), ("x", "p", 0.5), ("y", "q", 2.0), ("z", "gone", 1.0),
            ("w", "r", 1.0), ("u", "ahead", 1.5),
        ])
        con.commit()
        con.close()
        con = sqlite3.connect(self.new)
        con.execute(record, ("y", "q", 2.0, 200, 2))
        con.execute(charge, ("other", "ahead", 0.25))
        con.commit()
        con.close()

        self._carry()
        self._carry()

        records = [("x", "p", 3.0, 300, 3), ("y", "q", 2.0, 200, 2)]
        self.assertEqual(
            self._rows("remote_subtasks", "task_id, parent_task_id, cost, tokens, steps"), records)
        self.assertEqual(
            self._rows("remote_charges", "parent_task_id, cost, task_id, settled"),
            [("ahead", 0.25, "other", 1), ("p", 0.5, "x", 1), ("p", 1.0, "x", 1)])
        self.assertEqual(
            self._rows("task_history", "id, cost, steps"),
            [("ahead", 9.0, 7), ("orphan", 1.0, 1), ("p", 5.0, 5), ("q", 2.0, 2), ("r", 1.0, 1),
             ("top", 3.0, 4), ("under", 1.0, 1)])
        con = sqlite3.connect(self.old)
        con.execute("ALTER TABLE task_history RENAME COLUMN timestamp TO began")
        con.execute(record, ("late", "p", 1.0, 100, 1))
        con.commit()
        con.close()
        self._carry()
        self.assertEqual(
            self._rows("remote_subtasks", "task_id, parent_task_id, cost, tokens, steps"), records)

    def test_a_carry_over_that_fails_says_so(self) -> None:
        """Reporting success would leave the counters only in the backup."""
        self._make(self.old, {"claude-opus-5": 40})
        self._make(self.new, {})
        self.new.chmod(0o444)
        try:
            done = _run(sys.executable, str(_CARRY_OVER), str(self.old), str(self.new))
        finally:
            self.new.chmod(0o644)

        self.assertEqual(done.returncode, 1)
        # A new database that is not there is not one to make up.
        missing = self.tmp / "missing.db"
        for arguments in ((str(self.old), str(missing)), ("--apply-deletions", str(missing))):
            done = _run(sys.executable, str(_CARRY_OVER), *arguments)
            self.assertEqual(done.returncode, 1, arguments)
            self.assertFalse(missing.exists(), arguments)
        # Nor is a new database that is no database the old one's fault, and a success.
        self.new.write_text("not a database, however long the text of the file may be")
        done = _run(sys.executable, str(_CARRY_OVER), str(self.old), str(self.new))
        self.assertEqual((done.returncode, done.stdout), (1, ""))
        self.assertIn(f"carry_over_tables: {self.new}: file is not a database", done.stderr)

    def test_the_wrong_number_of_arguments_is_a_usage_error(self) -> None:
        """Silence would look like a successful carry-over."""
        self.assertEqual(_run(sys.executable, str(_CARRY_OVER)).returncode, 2)
        # One database named twice has nothing to carry into itself, and would
        # wait a minute for the lock its own read-only attachment holds.
        self._make(self.old, {})
        started = time.monotonic()
        done = _run(sys.executable, str(_CARRY_OVER), str(self.old), str(self.old))
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertIn("are the same file", done.stderr)
        self.assertLess(time.monotonic() - started, 30)


@posix_only("drives the bash sync-task-db.sh with a bash ssh stand-in")
class ReplacementNeverLosesTest(unittest.TestCase):
    """The one destructive step of a deploy, held to its promise."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.local_kiss = Path(self.tmp) / "laptop" / ".kiss"
        self.remote_home = Path(self.tmp) / "server"
        self.remote_kiss = self.remote_home / ".kiss"
        self.local_kiss.mkdir(parents=True)
        self.remote_kiss.mkdir(parents=True)
        self.local_db = self.local_kiss / "history.db"
        self.remote_db = self.remote_kiss / "history.db"
        bindir = Path(self.tmp) / "bin"
        bindir.mkdir()
        (bindir / "ssh").write_text(_FAKE_SSH)
        (bindir / "ssh").chmod(0o755)
        # HOME does not give the fake remote a systemd of its own, and these
        # tests must not stop the developer's own kiss-web service.
        (bindir / "systemctl").write_text("#!/bin/bash\nexit 0\n")
        (bindir / "systemctl").chmod(0o755)
        self.env = dict(os.environ)
        self.env["PATH"] = f"{bindir}:{self.env['PATH']}"
        self.env["KISS_HOME"] = str(self.local_kiss)
        self.env["REMOTE_HOME"] = str(self.remote_home)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _make_db(self, path: Path, task_ids: list[str], *, work_dir: str = "",
                 models: dict[str, int] | None = None,
                 running: str = "", drop_events: bool = False) -> None:
        """Create a task database the way a machine that has run tasks has one.

        Args:
            path: Database file to create.
            task_ids: Identifier of each finished task to insert.
            work_dir: Directory every task is recorded as having run in.
            models: How often each model was chosen.
            running: Identifier of a task that is running right now, if any.
            drop_events: Drop the ``events`` table, which is what makes a
                database unmergeable and sends a push down its wholesale path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(path)
        th._init_tables(con)
        now = time.time()
        for task_id in task_ids:
            con.execute(
                "INSERT INTO task_history(id, timestamp, task, work_dir, end_ts)"
                " VALUES (?, ?, ?, ?, ?)",
                (task_id, now, f"task {task_id}", work_dir, int(now)))
        if running:
            con.execute(
                "INSERT INTO task_history(id, timestamp, task, work_dir, end_ts,"
                " has_events) VALUES (?, ?, ?, ?, 0, 1)",
                (running, now, "running right now", work_dir))
            con.execute(
                "INSERT INTO events(task_id, seq, event_json, timestamp)"
                " VALUES (?, 0, '{}', ?)", (running, now))
        for model, count in (models or {}).items():
            con.execute(
                "INSERT INTO model_usage(model, count) VALUES (?, ?)", (model, count))
        if drop_events:
            con.execute("DROP TABLE events")
        con.commit()
        con.close()

    def _insert_task(self, con: sqlite3.Connection, task_id: str) -> None:
        """Add one finished task over an open connection.

        Args:
            con: Connection to insert through; committed before returning.
            task_id: Identifier of the task to add.
        """
        now = time.time()
        con.execute(
            "INSERT INTO task_history(id, timestamp, task, work_dir, end_ts)"
            " VALUES (?, ?, ?, ?, ?)",
            (task_id, now, f"task {task_id}", _SERVER, int(now)))
        con.commit()

    def _leave_rows_in_the_wal(self, path: Path, task_id: str) -> None:
        """Commit a task and leave it where only a checkpoint will find it.

        The pages of a committed transaction sit in the ``-wal`` until a
        checkpoint folds them into the database, and closing the last
        connection folds them in -- so the pair is copied into place while
        a connection still holds it open.  This is the state a database
        that was being written up to the moment the web app stopped is
        actually in.

        Args:
            path: Database to add the task to.
            task_id: Identifier of the task that will live in the -wal.
        """
        staging = Path(self.tmp) / "staging" / "history.db"
        staging.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, staging)
        con = sqlite3.connect(staging)
        try:
            con.execute("PRAGMA journal_mode=WAL")
            now = time.time()
            con.execute(
                "INSERT INTO task_history(id, timestamp, task, work_dir, end_ts)"
                " VALUES (?, ?, ?, ?, ?)",
                (task_id, now, f"task {task_id}", _SERVER, int(now)))
            con.commit()
            for suffix in ("", "-wal"):
                shutil.copy(f"{staging}{suffix}", f"{path}{suffix}")
        finally:
            con.close()
        shutil.rmtree(staging.parent, ignore_errors=True)
        # The main file on its own does not have the task: that is the point.
        con = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
        try:
            alone = [str(row[0]) for row in con.execute("SELECT id FROM task_history")]
        finally:
            con.close()
        self.assertNotIn(task_id, alone)

    def _sync(self, **overrides: str) -> subprocess.CompletedProcess[str]:
        """Run the real script against the sandbox remote."""
        return _run("bash", str(_SYNC_TASK_DB), "user@example.com", _LAPTOP, _SERVER,
                    env={**self.env, **overrides})

    def _tasks(self, path: Path) -> list[str]:
        """Return the sorted task ids a database holds."""
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            return sorted(str(row[0]) for row in
                          con.execute("SELECT id FROM task_history"))
        finally:
            con.close()

    def _backups(self) -> list[Path]:
        """Return the databases a replacement moved aside, oldest first.

        Not the -wal kept beside one, nor the -shm that reading the
        database through that -wal leaves with it.
        """
        return sorted(p for p in self.remote_kiss.glob("history.db.replaced-*")
                      if not p.name.endswith(("-wal", "-shm")))

    def _sqlite_keeps_its_files(self) -> bool:
        """Whether the ``python3`` the script runs keeps the files of a database it has closed.

        SQLite deletes the ``-wal`` and ``-shm`` of a database when the
        last connection to it closes.  The one in the ``python3`` a Mac
        comes with keeps both, the ``-wal`` empty, beside every database
        it has read, and nothing a script does there has it remove them.
        """
        probe = Path(self.tmp) / "probe.db"
        _run("python3", "-c", _A_CLOSED_WAL_DATABASE, str(probe), env=self.env)
        return Path(f"{probe}-wal").exists()

    def test_the_replaced_database_stays_readable_all_along(self) -> None:
        """It is kept as a second link, so there is never a moment without one."""
        self._make_db(self.local_db, ["L1"])
        self._make_db(self.remote_db, ["R1"], work_dir=_SERVER, drop_events=True)

        result = self._sync()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        self.assertTrue(self.remote_db.is_file())
        self.assertEqual(self._tasks(self.remote_db), ["L1"])
        kept = self._backups()
        self.assertEqual(len(kept), 1)
        self.assertEqual(self._tasks(kept[0]), ["R1"])
        # Nothing of the old database's own journal is left beside the new one.
        self.assertFalse((self.remote_kiss / "history.db-wal").exists())
        self.assertFalse((self.remote_kiss / "history.db-shm").exists())

    def test_the_backup_holds_what_was_only_in_the_wal(self) -> None:
        """The last thing the server did is the likeliest to be only there.

        A copy of the main file taken while committed pages are still out
        in the -wal is a copy of an older database than the one being
        replaced, and the -wal is deleted a moment later -- so those rows
        would survive in neither the backup nor the replacement.
        """
        self._make_db(self.local_db, ["L1"])
        self._make_db(self.remote_db, ["R1"], work_dir=_SERVER, drop_events=True)
        self._leave_rows_in_the_wal(self.remote_db, "RWAL")

        result = self._sync()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        kept = self._backups()
        self.assertEqual(len(kept), 1)
        # The -wal was folded in: none is kept, and reading the backup left
        # none but what its SQLite keeps beside every database it has closed.
        left = sorted(set(self.remote_kiss.glob("history.db.replaced-*")) - set(kept))
        if self._sqlite_keeps_its_files():
            self.assertEqual([p.name for p in left],
                             [f"{kept[0].name}-shm", f"{kept[0].name}-wal"])
            self.assertEqual(left[1].stat().st_size, 0)
        else:
            self.assertEqual(left, [])
        self.assertEqual(self._tasks(kept[0]), ["R1", "RWAL"])
        self.assertEqual(self._tasks(self.remote_db), ["L1"])
        self.assertFalse((self.remote_kiss / "history.db-wal").exists())
        self.assertFalse((self.remote_kiss / "history.db-shm").exists())

    def test_a_wal_a_reader_holds_open_is_kept_beside_the_backup(self) -> None:
        """A checkpoint can run without error and fold nothing in.

        Something else on the machine -- a reader that opened the database
        before the last commits and has not finished -- keeps the
        checkpoint from truncating the log, and SQLite reports that by
        returning "busy", not by failing.  A caller that only asks whether
        the checkpoint raised deletes a -wal holding rows that are in no
        other file.
        """
        self._make_db(self.local_db, ["L1"])
        self._make_db(self.remote_db, ["R1"], work_dir=_SERVER, drop_events=True)
        writer = sqlite3.connect(self.remote_db, isolation_level=None)
        reader = sqlite3.connect(self.remote_db)
        try:
            writer.execute("PRAGMA journal_mode=WAL")
            self._insert_task(writer, "RPRE")
            # Read here, so this connection is looking at the database as it
            # was before the commit below: the checkpointer may not copy past
            # what a reader can still see.
            reader.execute("BEGIN")
            reader.execute("SELECT count(*) FROM task_history").fetchone()
            self._insert_task(writer, "RWAL")
            writer.close()

            result = self._sync()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        finally:
            reader.close()

        kept = self._backups()
        self.assertEqual(len(kept), 1)
        self.assertTrue(Path(f"{kept[0]}-wal").is_file())
        self.assertEqual(self._tasks(kept[0]), ["R1", "RPRE", "RWAL"])
        self.assertEqual(self._tasks(self.remote_db), ["L1"])
        self.assertFalse((self.remote_kiss / "history.db-wal").exists())

    def test_the_usage_counters_of_the_replaced_database_come_back(self) -> None:
        """No sync moves them, so a replacement has to carry them over.

        Nor does one move the scheduled jobs: the server keeps its own
        and gets none of this machine's, which would fire on both.
        """
        self._make_db(self.local_db, ["L1"], models={"gpt-5.6-sol": 2})
        self._make_db(self.remote_db, ["R1"], work_dir=_SERVER, drop_events=True,
                      models={"claude-opus-5": 40, "gpt-5.6-sol": 1})
        for path, job_id in ((self.local_db, "laptop-job"), (self.remote_db, "server-job")):
            con = sqlite3.connect(path)
            con.execute(
                "INSERT INTO cron(id, job) VALUES (?, ?)", (job_id, json.dumps({"id": job_id})))
            con.commit()
            con.close()

        result = self._sync()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        con = sqlite3.connect(f"file:{self.remote_db}?mode=ro", uri=True)
        tallies = {str(m): int(c) for m, c in
                   con.execute("SELECT model, count FROM model_usage")}
        server_jobs = [str(row[0]) for row in con.execute("SELECT id FROM cron")]
        con.close()
        con = sqlite3.connect(f"file:{self.local_db}?mode=ro", uri=True)
        laptop_jobs = [str(row[0]) for row in con.execute("SELECT id FROM cron")]
        con.close()
        self.assertEqual(tallies, {"claude-opus-5": 40, "gpt-5.6-sol": 2})
        self.assertEqual((laptop_jobs, server_jobs), (["laptop-job"], ["server-job"]))

    def test_what_the_servers_tasks_cost_is_not_rolled_back(self) -> None:
        """This machine's copy of a server task says what it cost when it was brought here.

        The server went on charging the task's row, and its database then
        could not be merged into: it is replaced by this machine's, which
        holds the earlier sum.  What the replaced database said of the
        task comes back over it, with the server's record of the task's
        sub-agent on a third machine and the late charge the row holds.
        """
        self._make_db(self.local_db, ["L1"])
        self._make_db(self.remote_db, ["R1"], work_dir=_SERVER)
        first = self._sync()
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        con = sqlite3.connect(self.remote_db)
        con.execute(
            "UPDATE task_history SET cost = 5, tokens = 500, steps = 5, model_costs = 'of 5'"
            " WHERE id = 'R1'")
        con.execute(
            "INSERT INTO remote_subtasks(task_id, parent_task_id, machine, cost, timestamp)"
            " VALUES ('X', 'R1', 'gpu', 3, 1.0)")
        con.execute(
            "INSERT INTO remote_charges(task_id, parent_task_id, cost, tokens, steps, settled)"
            " VALUES ('X', 'R1', 1, 100, 1, 1)")
        con.commit()
        con.close()
        self.remote_db.chmod(0o444)

        result = self._sync()

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(self._backups()), 1)
        con = sqlite3.connect(f"file:{self.remote_db}?mode=ro", uri=True)
        spent = con.execute(
            "SELECT id, cost, tokens, steps, model_costs FROM task_history ORDER BY id").fetchall()
        account = con.execute(
            "SELECT r.task_id, r.cost, c.cost FROM remote_subtasks r"
            " JOIN remote_charges c ON c.parent_task_id = r.parent_task_id").fetchall()
        con.close()
        self.assertEqual(spent, [("L1", 0.0, 0, 0, ""), ("R1", 5.0, 500, 5, "of 5")])
        self.assertEqual(account, [("X", 3.0, 1.0)])

    def test_a_running_task_stops_the_replacement(self) -> None:
        """Stopping the web app for the swap would kill it mid-step.

        The remote's database is readable -- so its tasks come back here --
        but cannot be written, which is what sends the push down the
        wholesale path.  That path stops the web app, so it must not run
        while a task is writing events.
        """
        self._make_db(self.local_db, ["L1"])
        self._make_db(self.remote_db, ["R1"], work_dir=_SERVER, running="LIVE")
        self.remote_db.chmod(0o444)

        result = self._sync()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("running on", result.stdout)
        self.assertEqual(self._backups(), [])
        self.assertEqual(self._tasks(self.remote_db), ["LIVE", "R1"])
        # Pass 1 still did its job: the server's finished tasks are here; the
        # running one stays there until it ends (its row is still changing).
        self.assertEqual(self._tasks(self.local_db), ["L1", "R1"])

    def _tree_without(self, helper: str) -> Path:
        """Copy the script and its helpers, leaving one of them out.

        Args:
            helper: File name under ``src/kiss/scripts`` to omit.

        Returns:
            The path of the copied ``sync-task-db.sh``.
        """
        root = Path(self.tmp) / "checkout"
        (root / "scripts").mkdir(parents=True)
        (root / "src" / "kiss" / "scripts").mkdir(parents=True)
        shutil.copy(_SYNC_TASK_DB, root / "scripts" / "sync-task-db.sh")
        # The web-app code sync_db.py runs on the target: the chat-summary
        # module, the task-column module and the one that names a database's files.
        (root / "src" / "kiss" / "agents" / "sorcar").mkdir(parents=True)
        for module in ("chat_summary.py", "history_columns.py", "db_files.py"):
            shutil.copy(_ROOT / "src" / "kiss" / "agents" / "sorcar" / module,
                        root / "src" / "kiss" / "agents" / "sorcar" / module)
        for name in _HELPERS:
            if name != helper:
                shutil.copy(_ROOT / "src" / "kiss" / "scripts" / name,
                            root / "src" / "kiss" / "scripts" / name)
        return root / "scripts" / "sync-task-db.sh"

    def test_a_replacement_it_cannot_vouch_for_does_not_happen(self) -> None:
        """Not knowing what the server held is not the same as it holding nothing.

        The remote's database is readable but not writable, which is what
        sends the push down its wholesale path.  Without a way to check
        that the server has not moved on since its rows were brought
        here, replacing its database could throw away whatever it did in
        the meantime -- so it is left exactly as it is.
        """
        self._make_db(self.local_db, ["L1"])
        self._make_db(self.remote_db, ["R1"], work_dir=_SERVER)
        self.remote_db.chmod(0o444)
        script = self._tree_without("db_fingerprint.py")

        result = _run("bash", str(script), "user@example.com", _LAPTOP, _SERVER,
                      env=self.env)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("left as it is", result.stdout)
        self.assertEqual(self._backups(), [])
        self.assertEqual(self._tasks(self.remote_db), ["R1"])
        # Pass 1 still brought the server's task here.
        self.assertEqual(self._tasks(self.local_db), ["L1", "R1"])

    def test_the_replacement_can_be_forced_when_the_task_can_wait(self) -> None:
        """The refusal is a default, not a wall.

        The running task's row stayed behind in pass 1 (it was still
        changing); the forced replacement kills the task, but must not
        lose its history: once the web app is stopped the row is brought
        into the upload, so the replaced database still holds it.
        """
        self._make_db(self.local_db, ["L1"])
        self._make_db(self.remote_db, ["R1"], work_dir=_SERVER, running="LIVE")
        self.remote_db.chmod(0o444)

        result = self._sync(SORCAR_FORCE_RESTART="1")

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Bringing the tasks that were in flight", result.stdout)
        self.assertEqual(len(self._backups()), 1)
        self.assertEqual(self._tasks(self.remote_db), ["L1", "LIVE", "R1"])
        self.assertEqual(self._tasks(self.local_db), ["L1", "R1"])

    def test_a_forced_replacement_that_cannot_carry_the_running_task_is_refused(
        self,
    ) -> None:
        """Without sync_db.py the running task's row cannot be brought into the upload.

        A first sync downloads the server's database without its running
        task, so the pull counts as complete; the forced replacement would
        then bury that task's only row.  It is refused instead.
        """
        self._make_db(self.remote_db, ["R1"], work_dir=_SERVER, running="LIVE")
        self.remote_db.chmod(0o444)
        script = self._tree_without("sync_db.py")

        result = _run("bash", str(script), "user@example.com", _LAPTOP, _SERVER,
                      env={**self.env, "SORCAR_FORCE_RESTART": "1"})

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("left as it is", result.stdout)
        self.assertEqual(self._backups(), [])
        self.assertEqual(self._tasks(self.remote_db), ["LIVE", "R1"])
        self.assertEqual(self._tasks(self.local_db), ["R1"])

    def test_a_first_download_carries_out_the_deletions_the_server_had_put_off(
        self,
    ) -> None:
        """A task deleted while it ran there is gone here, not shown until the next sync."""
        self._make_db(self.remote_db, ["KEEP", "T"], work_dir=_SERVER)
        con = sqlite3.connect(self.remote_db)
        con.execute("INSERT INTO deleted_tasks VALUES ('T', ?)", (time.time() + 1,))
        con.commit()
        con.close()

        result = self._sync()

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self._tasks(self.local_db), ["KEEP"])
        self.assertEqual(self._tasks(self.remote_db), ["KEEP"])


if __name__ == "__main__":
    unittest.main()
