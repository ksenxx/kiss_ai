# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end reproduction: "Reset Server" + OK must stop running agents.

User-visible flow under test: the settings-panel "Reset Server" button
posts ``{type:'serverReset'}`` (after the OK confirmation), the daemon's
``RemoteAccessServer._handle_server_reset`` schedules a self-``SIGTERM``,
and the daemon's shutdown path (``start()``'s ``finally`` →
``_stop_active_agent_tasks``) must cooperatively stop every in-flight
agent worker thread before the process exits — persisting
``"Task interrupted by server restart/shutdown"`` rather than abandoning
the task.

Unlike the in-process tests in ``test_server_reset.py`` (which replace
the self-``SIGTERM`` with a recorder), this test spawns a **real**
``RemoteAccessServer.start()`` daemon in a child process, starts a real
in-flight agent worker thread inside it, drives the very same
``serverReset`` command a chat-page OK click produces over the real local
WSS endpoint, and lets the real ``SIGTERM`` → graceful loop-shutdown →
shutdown-``finally`` machinery run to completion.

Assertions:
  1. the daemon process actually exits, with status 0 (the restart half
     of the reset);
  2. the agent worker was STOPPED: its loop recorded the interrupt that
     ended it (a worker that no stop reaches leaves the sweep's
     timeout and the forced exit in the log instead);
  3. the task row is persisted as interrupted-by-restart, not left
     running or at the "Agent Failed Abruptly" sentinel.

The child imports this checkout's ``kiss`` (``source_pinned_env``),
keeps its home and work directory in the test's directory
(``KISS_HOME``, ``KISS_WORKDIR``), binds an OS-picked port, and runs on
a catalog model routed at a loopback endpoint the replaced ``run``
never calls, so no API key is needed.

A worker that no stop reaches (it waits outside Python) must not keep
the daemon from exiting either: the interpreter's exit joins the pool
threads such a worker waits for, with no bound and with SIGTERM ignored
by then, so ``start()`` force-exits once its cleanup is done.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest import TestCase

import pytest
from websockets.exceptions import ConnectionClosed

from kiss.agents.sorcar import local_endpoint
from kiss.tests.conftest import source_pinned_env

_CHILD_SCRIPT = r"""
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

tmp = Path(sys.argv[1])
MODE = sys.argv[2] if len(sys.argv) > 2 else ""
# "busy": also run an event-loop task that swallows every exception —
# the production failure mode (see kiss-web-stderr.log pid=71720): with
# many agents active the main thread spends its time inside coroutine /
# callback code, and the KeyboardInterrupt raised by the SIGTERM signal
# handler lands inside frames whose broad except/finally clauses swallow
# it, so the shutdown never begins and later SIGTERMs are ignored.
BUSY_LOOP = MODE == "busy"
# "wedged": the agent's worker waits for a pool thread that waits outside
# Python (2026-11-22: a sync whose ssh never returned; here a read of the
# test's pipe).  Neither wait runs Python, so neither the stop event nor
# an injected interrupt ends the worker, and the interpreter's exit joins
# the pool thread for as long as the read blocks.
WEDGED = MODE == "wedged"

import kiss.agents.sorcar.persistence as th
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import _generate_self_signed_cert
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent

certfile = tmp / "cert.pem"
keyfile = tmp / "key.pem"
_generate_self_signed_cert(certfile, keyfile)

server = RemoteAccessServer(
    host="127.0.0.1",
    port=0,
    certfile=str(certfile),
    keyfile=str(keyfile),
    use_tunnel=False,
    url_file=tmp / "remote-url.json",
    local_endpoint_file=tmp / "sorcar-local.json",
)

from kiss.server import agent_state

agent_server = server._agent_server
tab_id = "reset-e2e-tab"
agent = ChatSorcarAgent("Sorcar")
agent_state.register(
    agent_state.AgentState(
        "reset-e2e-prekey",
        agent=agent,
        tab_id=tab_id,
        server_owned=True,
    )
)

heartbeat = tmp / "heartbeat.txt"
marker = tmp / "agent_exit.txt"
task_id_file = tmp / "task_id.txt"


def wedge(waited: list) -> None:
    # Tell the test the wedge is in place only once the worker waits in
    # ``result()`` (a waiter is queued on the future's condition), then
    # block in a read no stop reaches.
    while not (waited and waited[0]._condition._waiters):
        time.sleep(0.01)
    (tmp / "wedge_ready.txt").write_text("ready", encoding="utf-8")
    # Standard input is a pipe the test holds the write end of: EOF once
    # the test ends, whatever happened to this process.
    os.read(sys.stdin.fileno(), 1)


def fake_run(**kwargs):
    # Register a real task_history row exactly like ChatSorcarAgent.run
    # does early on, then block WITHOUT polling the cooperative stop
    # event — mimicking an agent wedged inside a blocking LLM API call.
    agent.total_tokens_used = 1
    agent.budget_used = 0.0
    agent.step_count = 1
    agent._chat_id = agent._chat_id or "reset-e2e-chat"
    task_id, _ = th._add_task(
        kwargs.get("prompt_template", ""),
        chat_id=agent._chat_id,
        extra={
            "model": kwargs.get("model_name", ""),
            "work_dir": kwargs.get("work_dir", ""),
            "version": "test",
            "is_parallel": False,
            "is_worktree": False,
        },
    )
    agent._last_task_id = task_id
    # Mirror printer.agent_task_allocated: re-key the registry entry to
    # the persisted task id so shutdown persistence finds the DB row.
    st = agent_state.find_by_agent(agent)
    if st is not None:
        agent_state.rekey(st, str(task_id))
    task_id_file.write_text(str(task_id), encoding="utf-8")
    if WEDGED:
        waited = []
        waited.append(ThreadPoolExecutor(max_workers=1).submit(wedge, waited))
        waited[0].result()
    try:
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            heartbeat.write_text(repr(time.time()), encoding="utf-8")
            time.sleep(0.05)
        marker.write_text("TIMEOUT", encoding="utf-8")
    except BaseException as exc:  # noqa: BLE001 — record how we were stopped
        marker.write_text("INTERRUPTED:" + type(exc).__name__, encoding="utf-8")
        raise


agent.run = fake_run
if WEDGED:
    # The sweep gives the workers 12 s, and one it cannot stop takes them all.
    server._stop_active_agent_tasks = partial(server._stop_active_agent_tasks, timeout=2.0)

# _resolve_run_state finds the pre-registered state via find_by_tab and
# installs stop_event / user_answer_queue / task_thread itself.
worker = threading.Thread(
    target=agent_server._run_task,
    args=({
        "type": "run",
        "prompt": "reset-server-e2e",
        "tabId": tab_id,
        "workDir": os.environ["KISS_WORKDIR"],
        # A catalog model routed at a loopback endpoint passes the
        # no-model guard on a machine with no API key; the replaced
        # ``run`` never calls it.
        "model": "gpt-4o-mini",
        "modelConfig": {"base_url": "http://127.0.0.1:9/v1", "api_key": "kiss-test-key"},
        "classifyTasks": False,
        "isParallel": False,
        "useWorktree": False,
        "autoCommit": False,
    },),
    daemon=True,
)
worker.start()

if BUSY_LOOP:
    import asyncio

    import kiss.server.web_server as web_server_mod

    # Keep the shutdown failsafe short so the test does not wait the
    # full production window when the loop is wedged.
    if hasattr(web_server_mod, "_SHUTDOWN_EXIT_FAILSAFE"):
        web_server_mod._SHUTDOWN_EXIT_FAILSAFE = 5.0

    async def _swallow_everything_forever():
        # Stand-in for the busy-daemon coroutine mix that ate the
        # signal handler's KeyboardInterrupt in production; also
        # swallows CancelledError so asyncio.run's task-cancellation
        # phase can never finish.
        (tmp / "busy_ready.txt").write_text("ready", encoding="utf-8")
        while True:
            try:
                await asyncio.sleep(0)
            except BaseException:
                pass

    def _inject_busy_task():
        while server._loop is None:
            time.sleep(0.05)
        server._loop.call_soon_threadsafe(
            lambda: asyncio.ensure_future(_swallow_everything_forever()),
        )

    threading.Thread(target=_inject_busy_task, daemon=True).start()

# Blocks until the serverReset-triggered SIGTERM unwinds asyncio.run;
# the shutdown finally must stop the worker before this returns.
server.start()
"""


class TestServerResetStopsRunningAgents(TestCase):
    """The reset must stop in-flight agents before the daemon exits."""

    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="kiss-reset-e2e-"))
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.child_script = self.tmpdir / "child_daemon.py"
        self.child_script.write_text(_CHILD_SCRIPT, encoding="utf-8")
        self.child_log = self.tmpdir / "child.log"
        self.proc: subprocess.Popen[bytes] | None = None

    def _log(self) -> str:
        """The child's output so far."""
        if not self.child_log.exists():
            return ""
        return self.child_log.read_text(encoding="utf-8", errors="replace")

    def _wait_for(self, path: Path, timeout: float, what: str) -> None:
        """Wait until the child creates *path*; fail at once if it exits first."""
        assert self.proc is not None
        deadline = time.monotonic() + timeout
        while not path.exists():
            if self.proc.poll() is not None:
                raise AssertionError(
                    f"the child exited ({self.proc.returncode}) before {what}\n"
                    f"child log:\n{self._log()}",
                )
            if time.monotonic() >= deadline:
                raise AssertionError(f"timed out waiting for {what}\nchild log:\n{self._log()}")
            time.sleep(0.1)

    def _kill_child(self) -> None:
        """Kill the child daemon if it is still running and reap it."""
        assert self.proc is not None
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=10)

    def _launch_child(self, mode: str = "") -> None:
        """Start the child daemon and wait for the agent to be in flight.

        Args:
            mode: ``"busy"``: the child also schedules an event-loop
                task that swallows every exception (including
                CancelledError), reproducing the busy-daemon state in
                which the production reset failed to stop agents.
                ``"wedged"``: the agent's worker waits where no stop
                reaches it, for a pool thread that waits for a child
                process.
        """
        # The wedged worker's pool thread reads this pipe: it returns at
        # EOF, when the write end closes (at the latest when this test
        # process ends), so nothing outlives the test and no pid is kept.
        # The child gets it as its standard input: Windows hands a child
        # no descriptor of another number.
        wedge_read, wedge_write = os.pipe()
        self.addCleanup(os.close, wedge_write)
        work_dir = self.tmpdir / "work"
        work_dir.mkdir()
        argv = [sys.executable, str(self.child_script), str(self.tmpdir)]
        if mode:
            argv.append(mode)
        try:
            with self.child_log.open("wb") as log:
                self.proc = subprocess.Popen(
                    argv,
                    stdin=wedge_read,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=str(self.tmpdir),
                    env=source_pinned_env(
                        PYTHONUNBUFFERED="1",
                        KISS_HOME=str(self.tmpdir / ".kiss"),
                        KISS_WORKDIR=str(work_dir),
                    ),
                )
        finally:
            os.close(wedge_read)
        self.addCleanup(self._kill_child)

        self._wait_for(self.tmpdir / "sorcar-local.json", 30.0, "the local endpoint file")
        self._wait_for(self.tmpdir / "task_id.txt", 30.0, "the task row")
        # Mode-specific: the condition under test is in place.
        if mode == "wedged":
            self._wait_for(self.tmpdir / "wedge_ready.txt", 30.0, "the worker to wait in the wedge")
            return
        self._wait_for(self.tmpdir / "heartbeat.txt", 30.0, "the agent loop to run")
        if mode == "busy":
            self._wait_for(self.tmpdir / "busy_ready.txt", 30.0, "the swallowing coroutine to run")

    def _send_server_reset(self) -> None:
        """Drive EXACTLY what the chat page's OK button produces.

        Sends a ``serverReset`` command on the daemon's local WSS endpoint
        and waits for the ``server-reset-restarting`` acknowledgement.
        """
        client = local_endpoint.connect(self.tmpdir / "sorcar-local.json")
        try:
            client.send(json.dumps({"type": "serverReset"}))
            deadline = time.monotonic() + 10.0
            acked = False
            while time.monotonic() < deadline and not acked:
                try:
                    msg = json.loads(client.recv(timeout=deadline - time.monotonic()))
                except (TimeoutError, ConnectionClosed):
                    break
                if (
                    msg.get("type") == "notification"
                    and msg.get("id") == "server-reset-restarting"
                ):
                    acked = True
            self.assertTrue(acked, "serverReset was never acknowledged")
        finally:
            client.close()

    def _assert_agent_stopped_and_daemon_exited(self, *, stoppable: bool = True) -> None:
        """Assert the reset exited the daemon and persisted the task as interrupted.

        Args:
            stoppable: Whether the worker can be stopped: then its loop
                must have recorded the interrupt that ended it.  One
                that cannot never reaches the loop; the caller checks
                the log for the sweep's timeout and the forced exit.
        """
        assert self.proc is not None
        try:
            self.proc.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            self.fail(
                "regression: daemon process did not exit after serverReset; "
                "the reset never actually restarts the server\n"
                f"child log:\n{self._log()}"
            )
        self.assertEqual(self.proc.returncode, 0, self._log())

        marker = self.tmpdir / "agent_exit.txt"
        if stoppable:
            self.assertTrue(
                marker.exists()
                and marker.read_text(encoding="utf-8").startswith("INTERRUPTED:"),
                "regression: the running agent was not stopped before the daemon "
                f"exited\nchild log:\n{self._log()}",
            )
        else:
            self.assertFalse(marker.exists(), "the wedged worker reached its loop")

        task_id = (self.tmpdir / "task_id.txt").read_text(encoding="utf-8").strip()
        db = sqlite3.connect(str(self.tmpdir / ".kiss" / "history.db"))
        db.row_factory = sqlite3.Row
        row = db.execute(
            "SELECT result FROM task_history WHERE id = ?", (task_id,),
        ).fetchone()
        db.close()
        self.assertIsNotNone(row, "task row vanished")
        self.assertEqual(
            row["result"],
            "Task interrupted by server restart/shutdown",
            "regression: serverReset did not stop the running agent "
            f"gracefully; persisted result={row['result']!r}\nchild log:\n{self._log()}",
        )

    def test_server_reset_stops_running_agent(self) -> None:
        """serverReset (the OK click) stops the agent and exits the daemon."""
        self._launch_child()
        self._send_server_reset()
        self._assert_agent_stopped_and_daemon_exited()

    def test_server_reset_exits_when_the_agent_worker_cannot_be_stopped(self) -> None:
        """A worker no stop reaches must not keep the daemon from exiting.

        Production repro (``kiss-web-stderr.log`` pid=29121, 2026-11-22):
        a sync's worker waited for a pool thread that waited for an ssh
        that never returned.  The sweep gave up on it ("did not stop
        within timeout"), the cleanup ran to ``Server stopped``, and the
        interpreter's exit then joined that pool thread for good while
        every further SIGTERM was ignored: the daemon neither served
        nor exited, its supervisor could not respawn it, and the
        machine was rebooted.
        """
        self._launch_child("wedged")
        self._send_server_reset()
        self._assert_agent_stopped_and_daemon_exited(stoppable=False)
        log = self._log()
        self.assertIn("did not stop within timeout", log)
        self.assertIn("is still running; forcing exit", log)

    @pytest.mark.slow
    def test_server_reset_stops_agent_when_loop_swallows_interrupts(
        self,
    ) -> None:
        """The reset must work even when the event loop is busy/wedged.

        Production repro (``kiss-web-stderr.log`` pid=71720, pid=1194):
        with many agents active, the ``KeyboardInterrupt`` raised by the
        SIGTERM signal handler landed inside coroutine/callback frames
        whose broad ``except``/``finally`` clauses swallowed it — the
        shutdown never began, every later SIGTERM (i.e. every further
        "Reset Server" click) was ignored because
        ``_shutdown_initiated`` had latched, and the running agents
        kept going until the daemon was SIGKILLed.

        The child daemon runs an event-loop task that swallows every
        exception (including ``CancelledError``).  The reset must STILL
        stop the in-flight agent, persist the interrupted result, and
        exit the process.
        """
        self._launch_child("busy")
        self._send_server_reset()
        self._assert_agent_stopped_and_daemon_exited()
