# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Runs that return before their subtask loop end like every other run.

``_run_task_inner`` answers ``/xxx help`` (and refuses a run with no
model, or during a merge) before its subtask loop starts, so the
loop's ``finally`` — ``_end_agent_loop`` — never ran for them:

* ``<task>`` follow-ups the user typed while the SEA's ``description()``
  ran (untrusted code, unbounded) were queued on the state, echoed as
  accepted, and then silently cleared by ``_release_run_state``, while
  a plain prompt typed in the same window is re-run as the tab's next
  run;
* a Stop clicked while the help row was being persisted was never
  acknowledged, so the Stop watchdog injected ``KeyboardInterrupt``
  into the SQLite write and the run ended as "Task stopped by user",
  although nothing was left to stop;
* the re-run joined the plain prompt and the re-tagged follow-ups
  into one prompt, which ``parse_task_tags`` reduced to the tagged
  blocks (the plain prompt vanished), and pooled every follow-up's
  files, so each block got the union of the files;
* a ``<task>`` message typed once the follow-up queue was closed (the
  help row was still being persisted) took the steering path and sat
  beside the plain prompt in ``pending_user_messages``; the re-run
  joined them all into one prompt with the union of their files, so
  the plain prompt vanished again and every task got every file.

All runs are real: a ``RemoteAccessServer`` on its local endpoint,
a registered user SEA whose ``description()`` blocks until the test
releases it, the real worker thread and the real watchdog; the
re-runs that need a model are served by a local stand-in endpoint
recording what each one received.  The persistence window is held
open by write-locking ``history.db`` from a second connection, which
parks the help row's insert in SQLite's busy wait.
"""

from __future__ import annotations

import asyncio
import base64
import functools
import json
import os
import shutil
import sqlite3
import tempfile
import textwrap
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any
from unittest import TestCase

from websockets.exceptions import ConnectionClosed

from kiss.agents.sorcar import local_endpoint, persistence, sea_commands
from kiss.core.config import kiss_home
from kiss.server import agent_state
from kiss.server.task_runner import _TaskRunnerMixin
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.agents.sorcar.conftest import reset_sea_registry
from kiss.tests.conftest import in_call, wait_for
from kiss.tests.persistence_helpers import retire_when_drained
from kiss.tests.server.conftest import clear_agent_states, join_run_workers
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    StandInModelServer,
    finish_response,
    join_task_threads,
    shutdown_server,
    stop_loop,
)
from kiss.tests.server.pause import Pause, noted

_HELP_TEXT = "slowhelp: the help text"

_BLOCKING_DESCRIPTION = textwrap.dedent(
    f"""
    import pathlib
    import time

    from kiss.agents.seas.base.base_sea import BaseSea

    _DIR = pathlib.Path(__file__).resolve().parent


    class Sea(BaseSea):
        def description(self):
            \"\"\"Block until released, then answer.\"\"\"
            (_DIR / "entered").write_text("1", encoding="utf-8")
            deadline = time.time() + 60
            while time.time() < deadline:
                if (_DIR / "release").exists():
                    return {_HELP_TEXT!r}
                time.sleep(0.02)
            raise RuntimeError("timed out waiting for the release")
    """
)


class _LocalClient:
    """JSON client of the server's local endpoint, reading on a thread."""

    def __init__(self, endpoint_file: Path) -> None:
        self.ws = local_endpoint.connect(endpoint_file)
        self.events: list[dict[str, Any]] = []
        self._cond = threading.Condition()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        while True:
            try:
                message = self.ws.recv()
            except (ConnectionClosed, OSError):
                return
            with self._cond:
                self.events.append(json.loads(message))
                self._cond.notify_all()

    def send(self, cmd: dict[str, Any]) -> None:
        self.ws.send(json.dumps(cmd))

    def matching(self, event_type: str, tab_id: str) -> list[dict[str, Any]]:
        """Return every *event_type* event received for *tab_id* so far."""
        with self._cond:
            return [
                ev for ev in self.events
                if ev.get("type") == event_type and ev.get("tabId") == tab_id
            ]

    def wait_for(
        self, event_type: str, tab_id: str, timeout: float = 30.0, **fields: Any,
    ) -> dict[str, Any]:
        """Return the first *event_type* event for *tab_id* matching *fields*."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                for ev in self.events:
                    if (
                        ev.get("type") == event_type
                        and ev.get("tabId") == tab_id
                        and all(ev.get(k) == v for k, v in fields.items())
                    ):
                        return ev
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AssertionError(
                        f"no {event_type!r} for {tab_id!r} matching {fields}; got "
                        f"{[e.get('type') for e in self.events]}",
                    )
                self._cond.wait(remaining)

    def close(self) -> None:
        """Close the connection and join the reader thread, failing if it does not end."""
        self.ws.close()
        self._thread.join(timeout=10)
        assert not self._thread.is_alive(), "the client's reader outlived its connection"


def _retire(tmp: Path) -> None:
    """Empty the task registry and delete the test's directory *tmp*."""
    clear_agent_states()
    shutil.rmtree(tmp, ignore_errors=True)


def _help_results() -> Counter[str]:
    """How many persisted ``/slowhelp help`` rows end in each result text."""
    return Counter(
        str(e.get("result"))
        for e in persistence._load_history()
        if e.get("task") == "/slowhelp help"
    )


def _last_user_message(request: dict[str, Any]) -> tuple[str, list[bytes]]:
    """Return the text and the decoded image bytes of *request*'s last user message."""
    message = [m for m in request["messages"] if m.get("role") == "user"][-1]
    content = message["content"]
    if isinstance(content, str):
        return content, []
    texts = [part["text"] for part in content if part.get("type") == "text"]
    images = [
        base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
        for part in content
        if part.get("type") == "image_url"
    ]
    return "\n".join(texts), images


class _RecordingEndpoint:
    """A stand-in model endpoint that finishes every run and keeps each request."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.server = StandInModelServer(self._respond)

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.requests.append(request)
        return finish_response("<p>done</p>")

    def user_messages(self) -> list[tuple[str, list[bytes]]]:
        """The last user message of every request so far, oldest first."""
        with self._lock:
            return [_last_user_message(r) for r in self.requests]


def _png(name: str) -> dict[str, Any]:
    """A wire attachment entry whose bytes name the message it belongs to."""
    return {
        "name": f"{name}.png",
        "mimeType": "image/png",
        "data": base64.b64encode(f"png-of-{name}".encode()).decode("ascii"),
    }


class TestEarlyReturnRuns(TestCase):
    """``/slowhelp help`` runs end like a run whose subtask loop finished."""

    def setUp(self) -> None:
        # Each cleanup is registered as what it undoes is set up; they run
        # in reverse: the task workers end first, the registry is cleared
        # and the directory removed last, once every worker has ended.
        os.environ.setdefault("KISS_WORKDIR", "/tmp")
        clear_agent_states()
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss-early-return-"))
        self.addCleanup(retire_when_drained, functools.partial(_retire, self.tmp))
        self.work_dir = self.tmp / "wd"
        self.work_dir.mkdir()
        sea = self.tmp / "seas" / "slowhelp" / "slowhelp_sea.py"
        sea.parent.mkdir(parents=True)
        sea.write_text(_BLOCKING_DESCRIPTION, encoding="utf-8")
        self.sea_dir = sea.parent
        home = kiss_home()
        home.mkdir(parents=True, exist_ok=True)
        seas_md = home / "SEAS.md"
        seas_md.write_text(str(self.tmp / "seas") + "\n", encoding="utf-8")
        self.addCleanup(reset_sea_registry)
        self.addCleanup(seas_md.unlink)
        sea_commands.refresh_registry()
        assert sea_commands.get_command("slowhelp") == sea.resolve()
        self.loop = asyncio.new_event_loop()
        loop_thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        loop_thread.start()
        self.addCleanup(stop_loop, self.loop, loop_thread)
        self.remote = RemoteAccessServer(
            local_endpoint_file=self.tmp / "sorcar-local.json",
            work_dir=str(self.work_dir),
        )
        self.addCleanup(shutdown_server, self.remote, self.loop)
        asyncio.run_coroutine_threadsafe(
            self.remote.start_private_async(), self.loop,
        ).result(timeout=30)
        self.client = _LocalClient(self.tmp / "sorcar-local.json")
        self.addCleanup(self.client.close)
        self.earlier = set(threading.enumerate())
        self.addCleanup(self._release_and_join_workers)

    def _release_and_join_workers(self) -> None:
        """Release ``description()`` and join every task worker, failing on a straggler.

        The registered threads are joined first (one still to start is
        waited for), then every ``_run_task`` worker this test started,
        so a finishing run whose slot is cleared and the re-run it
        dispatches are joined too.  A straggler is kept as a leftover:
        the registry and the directory are then retired once it ends.
        """
        (self.sea_dir / "release").write_text("1", encoding="utf-8")
        stragglers = join_task_threads(30)
        join_run_workers(self.earlier)
        self.assertEqual(stragglers, [], "a task thread outlived its 30 s join")

    def _wait_runs_ended(self, tab_id: str, runs: int) -> None:
        """Wait until *tab_id* has been reported not running *runs* times."""
        wait_for(
            lambda: sum(not e["running"] for e in self.client.matching("status", tab_id)) >= runs,
            timeout=60,
        )

    def _assert_each_message_ran_with_its_file(
        self,
        endpoint: _RecordingEndpoint,
        tab_id: str,
        expected: list[tuple[str, list[bytes]]],
    ) -> None:
        """Once the re-run has ended, check it asked the model once per message, in order.

        A subtask's prompt recaps the earlier ones, so the message a
        request is for is the marker present that appears last in it; a
        request carrying none of the markers fails rather than being
        taken for the first one.  The help answer and the three
        subtasks all succeed, the tab running twice.
        """
        self._wait_runs_ended(tab_id, 2)
        self.assertEqual(
            [e["running"] for e in self.client.matching("status", tab_id)],
            [True, False, True, False],
        )
        self.assertEqual(
            [e["success"] for e in self.client.matching("result", tab_id)],
            [True, True, True, True],
        )
        markers = [text for text, _images in expected]
        received = []
        for text, images in endpoint.user_messages():
            present = [marker for marker in markers if marker in text]
            self.assertTrue(present, f"a request carries none of the messages: {text!r}")
            received.append((max(present, key=text.rfind), images))
        self.assertEqual(
            received, expected,
            "BUG: a message typed during the help run was dropped or got another's file",
        )

    def _run_help(self, tab_id: str, **overrides: Any) -> None:
        """Send a real ``/slowhelp help`` run and park it in ``description()``.

        The run's settings are what the re-run of a leftover inherits;
        *overrides* replace them (a model served by a stand-in endpoint).
        """
        self.client.send({
            "type": "run",
            "prompt": "/slowhelp help",
            "tabId": tab_id,
            "taskId": f"tok-{tab_id}",
            # Unknown to every provider: a run of the follow-up below
            # is refused with "No model available" instead of calling
            # a model.  The help answer itself needs no model.
            "model": "no-such-model-early-return",
            "workDir": str(self.work_dir),
            "useWorktree": False,
            "isParallel": False,
            "autoCommit": False,
            **overrides,
        })
        entered = self.sea_dir / "entered"
        self.assertTrue(wait_for(entered.exists, timeout=30), "description() never ran")

    def test_task_followup_typed_during_help_runs_next(self) -> None:
        """A ``<task>`` message typed while ``description()`` runs becomes the tab's next run."""
        tab_id = "help-followup-tab"
        self._run_help(tab_id)
        followup = "<task>follow-up typed during help</task>"
        self.client.send({
            "type": "run",
            "prompt": followup,
            "tabId": tab_id,
            "workDir": str(self.work_dir),
        })
        # The follow-up is accepted (echoed as a steering prompt) and
        # queued on the run.
        self.client.wait_for("prompt", tab_id, text=followup)
        (self.sea_dir / "release").write_text("1", encoding="utf-8")
        result = self.client.wait_for("result", tab_id)
        self.assertEqual(result["text"], _HELP_TEXT)
        self.assertTrue(result["success"])
        # The queued follow-up is re-run as the tab's next run (its
        # unknown model makes that run end at once), exactly like a
        # plain prompt typed in the same window.
        rerun = self.client.wait_for("result", tab_id, timeout=30.0, success=False)
        self.assertIn(
            "No model available", rerun["text"],
            "BUG: the <task> follow-up accepted during the help run was dropped",
        )
        self._wait_runs_ended(tab_id, 2)
        self.assertEqual(
            [e["running"] for e in self.client.matching("status", tab_id)],
            [True, False, True, False],
        )
        self.assertEqual(len(self.client.matching("result", tab_id)), 2)

    def test_plain_and_tagged_followups_typed_during_help_each_run_with_own_file(self) -> None:
        """Plain and ``<task>`` messages typed during the help all run, each with its own file."""
        endpoint = _RecordingEndpoint()
        self.addCleanup(endpoint.server.stop)
        tab_id = "help-mixed-followups-tab"
        self._run_help(
            tab_id,
            model=STANDIN_MODEL,
            modelConfig=endpoint.server.model_config,
            classifyTasks=False,
            useWebTools=False,
        )
        plain = "plain prompt typed during help"
        task_a = "tagged follow-up A typed during help"
        task_b = "tagged follow-up B typed during help"
        for prompt, name in (
            (plain, "plain"),
            (f"<task>{task_a}</task>", "a"),
            (f"<task>{task_b}</task>", "b"),
        ):
            self.client.send({
                "type": "run",
                "prompt": prompt,
                "tabId": tab_id,
                "workDir": str(self.work_dir),
                "attachments": [_png(name)],
            })
            # Accepted and echoed before the next one is typed.
            self.client.wait_for("prompt", tab_id, text=prompt)
        (self.sea_dir / "release").write_text("1", encoding="utf-8")
        result = self.client.wait_for("result", tab_id)
        self.assertEqual(result["text"], _HELP_TEXT)
        # The plain prompt is re-run as the tab's next run and the two
        # follow-ups queue on it in order, each with its own file: the
        # endpoint sees three model calls, one per message.
        self._assert_each_message_ran_with_its_file(endpoint, tab_id, [
            (plain, [b"png-of-plain"]),
            (task_a, [b"png-of-a"]),
            (task_b, [b"png-of-b"]),
        ])

    def test_followups_typed_after_queue_closed_each_run_with_own_file(self) -> None:
        """A plain prompt and ``<task>`` messages typed after closure all run with their own files.

        The plain prompt is typed during ``description()``; the two
        tagged ones while the help row's insert waits on a write-locked
        ``history.db``, when the follow-up queue is already closed, so
        they are queued as steering messages next to the plain one.
        """
        endpoint = _RecordingEndpoint()
        self.addCleanup(endpoint.server.stop)
        tab_id = "help-late-followups-tab"
        self._run_help(
            tab_id,
            model=STANDIN_MODEL,
            modelConfig=endpoint.server.model_config,
            classifyTasks=False,
            useWebTools=False,
        )
        plain = "plain prompt typed during help"
        task_a = "tagged follow-up A typed after closure"
        task_b = "tagged follow-up B typed after closure"
        self.client.send({
            "type": "run",
            "prompt": plain,
            "tabId": tab_id,
            "workDir": str(self.work_dir),
            "attachments": [_png("plain")],
        })
        self.client.wait_for("prompt", tab_id, text=plain)
        state = agent_state.find_by_tab(tab_id)
        assert state is not None
        blocker = sqlite3.connect(str(persistence._DB_PATH), timeout=30)
        blocker.execute("BEGIN IMMEDIATE")
        try:
            (self.sea_dir / "release").write_text("1", encoding="utf-8")
            # The queue closes before the help row's insert, which
            # then parks on the lock with the run still active.
            self.assertTrue(
                wait_for(lambda: state.followup_queue_closed, timeout=30),
                "the follow-up queue never closed",
            )
            for prompt, name in ((f"<task>{task_a}</task>", "a"), (f"<task>{task_b}</task>", "b")):
                self.client.send({
                    "type": "run",
                    "prompt": prompt,
                    "tabId": tab_id,
                    "workDir": str(self.work_dir),
                    "attachments": [_png(name)],
                })
                # A late message gets no steering echo (its re-run
                # echoes it); the submit acknowledgment shows it was
                # received before the next one is typed.
                self.client.wait_for("setTaskText", tab_id, text=prompt)
            # The acknowledgment is sent on receipt, before the message
            # is queued: wait for the queue itself.
            queued = [plain, f"<task>{task_a}</task>", f"<task>{task_b}</task>"]
            wait_for(lambda: state.pending_user_messages == queued, timeout=30)
            self.assertEqual(state.pending_user_messages, queued)
            self.assertEqual(state.queued_followup_tasks, [])
        finally:
            blocker.rollback()
            blocker.close()
        result = self.client.wait_for("result", tab_id)
        self.assertEqual(result["text"], _HELP_TEXT)
        # The plain prompt is re-run as the tab's next run and the two
        # tagged messages queue on it in order, each with its own file.
        self._assert_each_message_ran_with_its_file(endpoint, tab_id, [
            (plain, [b"png-of-plain"]),
            (task_a, [b"png-of-a"]),
            (task_b, [b"png-of-b"]),
        ])

    def test_stop_during_help_persistence_is_not_injected(self) -> None:
        """A Stop while the help row is written yields the help answer, not a second result."""
        tab_id = "help-persist-stop-tab"
        results_before = _help_results()
        self._run_help(tab_id)
        # A tagged follow-up with a file, typed during ``description()``.
        followup = "<task>follow-up with a file</task>"
        self.client.send({
            "type": "run",
            "prompt": followup,
            "tabId": tab_id,
            "workDir": str(self.work_dir),
            "attachments": [{
                "name": "note.txt",
                "mimeType": "text/plain",
                "data": base64.b64encode(b"hello").decode("ascii"),
            }],
        })
        # Queued and echoed (its autocomplete record is a database write
        # of its own, which must not meet the lock below).
        self.client.wait_for("prompt", tab_id, text=followup)
        state = agent_state.find_by_tab(tab_id)
        assert state is not None
        worker = state.task_thread
        assert worker is not None
        # Park the help row's insert in SQLite's busy wait: a second
        # connection holds the database's write lock.
        blocker = sqlite3.connect(str(persistence._DB_PATH), timeout=30)
        blocker.execute("BEGIN IMMEDIATE")
        watchdog_entered = threading.Event()
        try:
            (self.sea_dir / "release").write_text("1", encoding="utf-8")
            # The Stop lands while the worker's help-row insert waits on the lock.
            self.assertTrue(
                wait_for(lambda: in_call(worker, "_add_task"), timeout=30),
                "the help row's insert never started",
            )
            with Pause(
                _TaskRunnerMixin._force_stop_thread.__code__,
                functools.partial(noted, watchdog_entered),
            ):
                self.client.send({"type": "stop", "tabId": tab_id, "taskId": f"tok-{tab_id}"})
                ack = self.client.wait_for("stop_ack", tab_id)
                self.assertTrue(ack["accepted"])
                # The watchdog joins the worker for 1 s, then injects
                # unless the stop was acknowledged: it has made that
                # check once it has returned, the lock still held.
                self.assertTrue(watchdog_entered.wait(30), "no Stop watchdog was started")
            self.assertTrue(
                wait_for(
                    lambda: not any(
                        in_call(t, "_force_stop_thread") for t in threading.enumerate()
                    ),
                    timeout=30,
                ),
                "the Stop watchdog never returned",
            )
            self.assertTrue(worker.is_alive(), "the worker ended before the lock was released")
            # With the answer complete, the follow-up stays queued with
            # its file for the leftover re-dispatch (the stop then drops
            # it, as it drops a plain leftover prompt).
            self.assertTrue(state.stop_acknowledged)
            self.assertTrue(state.followup_queue_closed)
            self.assertEqual(state.queued_followup_tasks, ["follow-up with a file"])
            self.assertEqual(
                [[(a.mime_type, a.data) for a in files] for files in state.queued_followup_files],
                [[("text/plain", b"hello")]],
            )
            self.assertEqual(state.pending_user_messages, [])
        finally:
            blocker.rollback()
            blocker.close()
        result = self.client.wait_for("result", tab_id)
        self.assertEqual(
            result["text"], _HELP_TEXT,
            "BUG: the Stop was injected into the help row's persistence",
        )
        self.client.wait_for("status", tab_id, running=False)
        self.assertEqual(len(self.client.matching("result", tab_id)), 1)
        self.assertEqual(_help_results() - results_before, Counter({_HELP_TEXT: 1}))
