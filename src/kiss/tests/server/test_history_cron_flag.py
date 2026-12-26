# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The history marks automatic tasks (``is_cron``).

The Chats panel's Cron chip (off by default) hides those rows. The
daemon distinguishes a user's own prompt from a programmatic root
and still recognizes scheduled jobs by their wire flag or unattended
task text. The column is backfilled once for rows older releases
wrote and reported as ``is_cron`` on every ``history`` session.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import unittest
import uuid
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import cron_agent, local_endpoint
from kiss.agents.sorcar import persistence as th
from kiss.tests.persistence_helpers import close_db
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    OfflineFastModel,
    StandInModelServer,
    finish_response,
)
from kiss.tests.server.test_append_basic_tools import DaemonRunApiHarness
from kiss.tests.server.test_history_title_full_text import HistoryServerCase


class TestHistoryCronFlag(HistoryServerCase):
    """``getHistory`` reports ``is_cron`` from the persisted column."""

    def _sessions(self) -> dict[str, dict[str, Any]]:
        """Return this call's ``getHistory`` rows by title."""
        return {s["title"]: s for s in self._history()}

    def test_persisted_flag_reaches_the_history_rows(self) -> None:
        cron_id, _ = th._add_task("cron task", extra={"is_cron": True})
        th._save_task_result(result="done", task_id=cron_id)
        plain_id, _ = th._add_task("plain task", extra={"is_cron": False})
        th._save_task_result(result="done", task_id=plain_id)
        bare_id, _ = th._add_task("bare task")
        th._save_task_result(result="done", task_id=bare_id)
        # The final save of a run (``_save_task_extra``) keeps the flag
        # through its typed-column map.
        th._save_task_extra({"is_cron": True, "steps": 3}, task_id=bare_id)

        by_task = self._sessions()
        self.assertTrue(by_task["cron task"]["is_cron"])
        self.assertFalse(by_task["plain task"]["is_cron"])
        self.assertTrue(by_task["bare task"]["is_cron"])
        self.assertEqual(by_task["bare task"]["steps"], 3)

    def test_rows_of_older_releases_are_backfilled_once(self) -> None:
        """A database without the column gets it, and the rows a cron
        launch left recognisable traces on are stamped: a task text
        that starts with the prompt-job preamble, or a run directory
        under ``cron/runs``.  Anything else stays a plain row."""
        th._get_db()  # create the current schema, copied below without the column
        close_db()
        # The legacy database is built at a path no connection opens, and
        # only then made the history database: a thread that opened the
        # live path meanwhile would migrate (and backfill) a table not
        # yet seeded.
        legacy_path = Path(self._tmp) / "legacy-history.db"
        with contextlib.closing(sqlite3.connect(str(th._DB_PATH))) as current, \
                contextlib.closing(sqlite3.connect(str(legacy_path))) as conn:
            current.backup(conn)
            self._seed_legacy_rows(conn)
        th._DB_PATH = legacy_path

        by_task = self._sessions()
        self.assertTrue(by_task[cron_agent.PROMPT_PREAMBLE + "check the mail"]["is_cron"])
        self.assertTrue(by_task["/good_morning now"]["is_cron"])
        quoted = "Explain why '" + cron_agent.PROMPT_PREAMBLE.strip() + "' is used"
        self.assertFalse(by_task[quoted]["is_cron"])
        self.assertFalse(by_task["a plain task"]["is_cron"])
        # Sub-task rows are not history sessions: read their column.
        with contextlib.closing(sqlite3.connect(str(th._DB_PATH))) as conn:
            flags = dict(conn.execute(
                "SELECT id, is_cron FROM task_history WHERE parent_task_id != ''"
            ))
        self.assertEqual(flags, {"child": 1, "grandchild": 1, "plainchild": 0})
        # Re-opening the database leaves the stamps alone (no second
        # backfill, no column error).
        close_db()
        by_task = self._sessions()
        self.assertTrue(by_task["/good_morning now"]["is_cron"])
        self.assertFalse(by_task["a plain task"]["is_cron"])

    def _seed_legacy_rows(self, conn: sqlite3.Connection) -> None:
        """Recreate ``task_history`` in *conn* without ``is_cron`` and fill it."""
        # Not ``ALTER TABLE ... DROP COLUMN``: SQLite rewrites the stored
        # DDL textually, and with the comment lines that precede the
        # column some versions (3.46) leave a dangling comma behind.  The
        # column is dropped wherever it sits: later releases append
        # columns after it.
        (ddl,) = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'task_history'"
        ).fetchone()
        legacy_ddl = re.sub(
            r",\s*(?:--[^\n]*\n\s*)*is_cron INTEGER DEFAULT 0(?=\s*[,)])", "", ddl,
        )
        self.assertNotIn("is_cron", legacy_ddl)
        conn.executescript(f"DROP TABLE task_history; {legacy_ddl};")
        rows = [
            ("preamble", cron_agent.PROMPT_PREAMBLE + "check the mail", "/home/u/proj"),
            ("rundir", "/good_morning now", "/home/u/.kiss/cron/runs/good-abc"),
            ("quoted", "Explain why '" + cron_agent.PROMPT_PREAMBLE.strip() + "' is used", "/x"),
            ("plain", "a plain task", "/home/u/proj"),
        ]
        for tid, task, work_dir in rows:
            conn.execute(
                "INSERT INTO task_history (id, timestamp, task, work_dir, result) "
                "VALUES (?, 1.0, ?, ?, 'done')",
                (tid, task, work_dir),
            )
        # Sub-tasks of a cron run carry no trace of their own: they are
        # stamped through the parent chain, however deep; a sub-task of
        # a plain run is not.
        for tid, parent, task in [
            ("child", "preamble", "child of the prompt job"),
            ("grandchild", "child", "grandchild of the prompt job"),
            ("plainchild", "plain", "child of the plain task"),
        ]:
            conn.execute(
                "INSERT INTO task_history (id, timestamp, task, work_dir, result, "
                "parent_task_id) VALUES (?, 1.0, ?, '/project', 'done', ?)",
                (tid, task, parent),
            )
        conn.commit()


class DaemonStampsCronRuns(DaemonRunApiHarness):
    """A real daemon stamps ``is_cron`` on automatic launches.

    Every run talks to a loopback stand-in model that finishes at once.
    """

    def setUp(self) -> None:
        # Started before the daemon, so their cleanups run after its task
        # threads were joined.
        self.model_requests: list[dict[str, Any]] = []
        offline = OfflineFastModel().__enter__()
        self.addCleanup(offline.__exit__, None, None, None)
        self.model = StandInModelServer(self._answer)
        self.addCleanup(self.model.stop)
        super().setUp()

    def _answer(self, request: dict[str, Any]) -> dict[str, Any]:
        """Stand-in model: record the request and finish the task."""
        self.model_requests.append(request)
        return finish_response("done")

    def _run_raw(self, extra_cmd: dict[str, Any]) -> dict[str, Any]:
        """Send a ``run`` or ``submit`` command, wait for its end and return its end event."""
        tab_id = f"raw-{uuid.uuid4().hex}"
        ws = local_endpoint.connect(Path(self.endpoint_file), open_timeout=60)
        try:
            ws.send(json.dumps({
                "type": "run",
                "prompt": "raw task",
                "tabId": tab_id,
                "taskId": uuid.uuid4().hex,
                "workDir": self.repo,
                "model": STANDIN_MODEL,
                "modelConfig": self.model.model_config,
                "useWebTools": False,
                "classifyTasks": False,
                **extra_cmd,
            }))
            started = False
            end_event: dict[str, Any] = {}
            while True:
                event = json.loads(ws.recv(timeout=60))
                if event.get("tabId") != tab_id:
                    continue
                if event.get("type") == "task_done":
                    end_event = event
                if event.get("type") != "status":
                    continue
                if event.get("running"):
                    started = True
                elif started:
                    return end_event
        finally:
            ws.close()

    def _is_cron_by_task(self) -> dict[str, int]:
        conn = sqlite3.connect(str(th._DB_PATH))
        try:
            return {
                task: is_cron
                for task, is_cron in conn.execute(
                    "SELECT task, is_cron FROM task_history"
                )
            }
        finally:
            conn.close()

    def test_local_api_submit_and_child_and_direct_cli_prompt(self) -> None:
        """Even the model-free help path stores the origin; a local child is unchanged."""
        from kiss.server import sorcar

        self._run_raw({"type": "submit", "prompt": "/sh help"})
        parent = sorcar.run(
            "/sh HELP", work_dir=self.repo, endpoint_file=self.endpoint_file,
            user_initiated=True, timeout=60,
        )
        self.assertTrue(parent.success, parent)
        self.assertTrue(parent.task_id)
        child = sorcar.run(
            "/sh Help", work_dir=self.repo, endpoint_file=self.endpoint_file,
            parent_task_id=parent.task_id, timeout=60,
        )
        self.assertTrue(child.success, child)
        self.assertEqual(
            self._is_cron_by_task(), {"/sh help": 1, "/sh HELP": 0, "/sh Help": 0},
        )

    def test_wire_flag_and_unattended_text_mark_the_row(self) -> None:
        # The end event says ``cron`` so the pages play no "received" sound.
        self.assertIs(
            self._run_raw({"prompt": "in-chat job", "cronJob": True})["cron"], True,
        )
        self.assertIs(
            self._run_raw({"prompt": cron_agent.PROMPT_PREAMBLE + "prompt job"})["cron"],
            True,
        )
        self._run_raw({
            "prompt": "child of a prompt job",
            "appendToPrompt": cron_agent.unattended_child_suffix(""),
        })
        self.assertIs(
            self._run_raw({
                "prompt": "a user's own task", "cronJob": False, "userInitiated": True,
            })["cron"],
            False,
        )
        self._run_raw({"prompt": "a task without the field"})
        flags = self._is_cron_by_task()
        self.assertEqual(
            {k: v for k, v in flags.items() if k in (
                "in-chat job", "a user's own task", "a task without the field",
            )},
            {"in-chat job": 1, "a user's own task": 0, "a task without the field": 1},
        )
        self.assertEqual(
            [v for k, v in flags.items() if k.endswith("prompt job")], [1],
        )
        self.assertEqual(
            [v for k, v in flags.items() if k.startswith("child of a prompt job")],
            [1],
        )
        self.assertGreaterEqual(len(self.model_requests), 5)

    def test_a_sea_that_replaces_the_prompt_keeps_the_mark(self) -> None:
        """A scheduled slash command runs an SEA that may drop the task
        text (``/recommendations now`` does): the mark is decided on the
        text as submitted, so the row is still a cron row."""
        sea_path = self._write_py(
            "replaces_prompt_sea.py",
            '''
            """SEA that ignores the task text."""

            from kiss.agents.seas.base.base_sea import BaseSea


            class Sea(BaseSea):
                def prompt(self, task: str) -> str:
                    """Replace the task, keeping its last word to tell runs apart."""
                    return "fresh text, no preamble: " + task.rsplit(" ", 1)[-1]
            ''',
        )
        self._run_raw({
            "prompt": cron_agent.PROMPT_PREAMBLE + "/replaces_prompt_sea scheduled",
            "seaPath": sea_path,
        })
        self._run_raw({
            "prompt": "a user's own slash run: typed", "seaPath": sea_path, "userInitiated": True,
        })
        flags = self._is_cron_by_task()
        self.assertEqual(
            {k: v for k, v in flags.items() if k.startswith("fresh text")},
            {"fresh text, no preamble: scheduled": 1, "fresh text, no preamble: typed": 0},
        )
        self.assertGreaterEqual(len(self.model_requests), 2)

    def test_a_task_a_command_job_starts_is_a_cron_row(self) -> None:
        """A command job runs a shell command, and the command may start
        a task itself (a script calling ``sorcar.run``).  The scheduler
        tells the command it is a cron run (``KISS_CRON_JOB=1``) and the
        client passes that on. Even when the script says otherwise or
        runs outside a job, its programmatic roots are automatic."""
        script = self._write_py(
            "starts_tasks.py",
            '''
            """Start two tasks on the daemon: one says nothing, one says it is no cron run."""

            import json
            import sys

            from kiss.server import sorcar

            endpoint_file, work_dir, model, model_config, who = sys.argv[1:]
            common = {
                "work_dir": work_dir, "use_web_tools": False,
                "endpoint_file": endpoint_file, "timeout": 120,
                "model": model, "model_config": json.loads(model_config),
            }
            sorcar.run(who + ": says nothing", **common)
            sorcar.run(who + ": says cron_job=False", cron_job=False, **common)
            ''',
        )
        argv = [
            sys.executable, script, self.endpoint_file, self.repo,
            STANDIN_MODEL, json.dumps(self.model.model_config),
        ]
        outcome = cron_agent._run_command_job(
            {"id": "starts-tasks", "command": shlex.join([*argv, "command job"])},
            Path(self.tmpdir), 300.0,
        )
        self.assertEqual(outcome, ("silent", None))
        by_hand = {k: v for k, v in os.environ.items() if k != "KISS_CRON_JOB"}
        subprocess.run([*argv, "by hand"], env=by_hand, check=True, timeout=300)
        self.assertEqual(
            self._is_cron_by_task(),
            {
                "command job: says nothing": 1,
                "command job: says cron_job=False": 1,
                "by hand: says nothing": 1,
                "by hand: says cron_job=False": 1,
            },
        )
        self.assertGreaterEqual(len(self.model_requests), 4)


if __name__ == "__main__":
    unittest.main()
