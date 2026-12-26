# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A stopped/failed task's terminal ``result`` event must be persisted.

Reproduces the "no Result panel in the last task" bug: task_runner's
failure/stop paths broadcast their terminal ``{"type": "result"}``
event stamped with an explicit ``tabId``.  ``WebPrinter.broadcast``
treats every ``tabId``-stamped event as a transient targeted system
event — sent to connected clients but never recorded or persisted.
The Result panel therefore shows up live but VANISHES from the task's
persisted event stream: reloading the chat page, loading the task from
history, or scrolling to it as an adjacent task shows no Result panel
at all (observed in ``~/.kiss/history.db``: a user-stopped task's
stream ends ``tool_call -> task_stopped -> followup_suggestion`` with
no ``result`` row).

Fix (two layers, both tested here):

* task_runner broadcasts its terminal failure result ``taskId``-only
  whenever the task row id is known, so it takes the standard
  record -> persist -> per-subscriber fan-out path a SUCCESS result
  takes (``TestTaskRunnerFailureResultPersistedE2E`` drives the REAL
  ``_run_task_inner``); with no row id it falls back to the transient
  ``tabId``-scoped broadcast.
* ``WebPrinter.broadcast`` keeps a defensive net mirroring the
  injected-prompt exception: a ``tabId``-stamped ``result`` event that
  ALSO carries a ``taskId`` gets a tabId-stripped copy recorded +
  persisted under that task (``TestFailedTaskResultEventPersisted``).

``TestStoppedTaskResultOverRealDaemon`` runs the normal case with
nothing replaced: a real daemon, a task blocked in a scripted local
model, a Stop sent on the launcher's own socket, and a second
connection that reads the result back through ``resumeSession``.
"""

import contextlib
import queue
import threading
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.server import AgentServer
from kiss.tests.server.conftest import (
    clear_agent_states,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    LocalJsonClient,
    OfflineFastModel,
    StandInModelServer,
    drop_task_work,
    finish_response,
    queue_task_work,
    serve_local_daemon,
    task_work_reply,
    task_work_sea,
)
from kiss.tests.server.wire_printer import WirePrinter


@pytest.fixture(autouse=True)
def private_db(tmp_path: Path) -> Iterator[Path]:
    """Point the history database into *tmp_path* for one test; undo it whatever happens."""
    th._flush_chat_events()
    saved = redirect_persistence(tmp_path)
    try:
        yield tmp_path
    finally:
        try:
            clear_agent_states()
        finally:
            restore_persistence(saved)


class TestFailedTaskResultEventPersisted:
    @pytest.fixture(autouse=True)
    def _printer(self, private_db: Path) -> None:
        self.printer = WirePrinter()

    def _register_task(self, task: str) -> str:
        """Create a task row and register its agent in the state registry."""
        task_id, _ = th._add_task(task, chat_id="chat-1")
        th._flush_chat_events()
        agent = ChatSorcarAgent("Sorcar")
        agent._last_task_id = task_id
        agent_state.register(AgentState(str(task_id), agent=agent))
        return str(task_id)

    def _persisted_events(self, task_id: str) -> list:
        th._flush_chat_events()
        loaded = th._load_chat_events_by_task_id(task_id)
        if not loaded:
            return []
        events = loaded["events"]
        assert isinstance(events, list)
        return events

    def _stop_result_event(self, task_id: str) -> dict[str, Any]:
        """The exact terminal event task_runner broadcasts on user stop."""
        return {
            "type": "result",
            "text": "Task stopped by user",
            "success": False,
            "total_tokens": 0,
            "cost": "$0.0000",
            "step_count": 0,
            "tabId": "tab-1",
            "taskId": task_id,
        }

    def test_stopped_task_result_event_is_persisted(self):
        """A tabId+taskId terminal result must survive into the DB."""
        task_id = self._register_task("stopped task")
        self.printer.broadcast(self._stop_result_event(task_id))
        events = self._persisted_events(task_id)
        results = [e for e in events if e.get("type") == "result"]
        assert results, (
            "terminal result event of a stopped/failed task was not "
            "persisted — the task's replay shows no Result panel"
        )
        rec = results[0]
        assert rec["text"] == "Task stopped by user"
        assert rec["success"] is False
        assert "tabId" not in rec
        assert rec.get("taskId") == task_id

    def test_stopped_task_result_event_still_sent_live(self):
        """The live wire copy must keep its tabId stamp (unchanged)."""
        task_id = self._register_task("stopped task live")
        self.printer.broadcast(self._stop_result_event(task_id))
        sent = [e for e in self.printer.wire if e.get("type") == "result"]
        assert len(sent) == 1
        assert sent[0]["tabId"] == "tab-1"
        assert sent[0]["text"] == "Task stopped by user"

    def test_tabid_result_without_taskid_stays_transient(self):
        """No resolvable task row -> nothing to persist (e.g. the
        no-model failure fires before any task row exists)."""
        task_id = self._register_task("unrelated task")
        ev = self._stop_result_event(task_id)
        del ev["taskId"]
        self.printer.broadcast(ev)
        events = self._persisted_events(task_id)
        assert [e for e in events if e.get("type") == "result"] == []
        sent = [e for e in self.printer.wire if e.get("type") == "result"]
        assert len(sent) == 1

    def test_recorded_transcript_includes_failure_result(self):
        """The in-memory recording (tab-restore transcript) gets the
        tabId-stripped copy too, mirroring the prompt-echo contract.

        Note: in the production stop path the recording has already
        been popped by ``ChatSorcarAgent.run``'s ``stop_recording`` by
        the time task_runner broadcasts the terminal result, so there
        this is a no-op — this asserts the recording contract for
        emitters that broadcast a tab-stamped result WHILE recording
        is live.  Recording is keyed by the printer's thread-local
        ``task_id`` (set by the agent thread at task allocation), so
        this test stamps it exactly as ``ChatSorcarAgent.run`` does.
        """
        task_id = self._register_task("recorded stop")
        self.printer._thread_local.task_id = task_id
        try:
            self.printer.start_recording()
            self.printer.broadcast(self._stop_result_event(task_id))
            recorded = self.printer.stop_recording()
        finally:
            self.printer._thread_local.task_id = None
        results = [e for e in recorded if e.get("type") == "result"]
        assert results and "tabId" not in results[0]


def _raise(exc: BaseException) -> None:
    """The work of a task's one tool call: raise *exc*."""
    raise exc


class _NonExceptionBase(BaseException):
    """A ``BaseException`` that is neither ``Exception`` nor
    ``KeyboardInterrupt`` — lands in ``_run_task_inner``'s outer
    ``except BaseException`` block (like ``SystemExit`` /
    ``asyncio.CancelledError``) without killing the test runner."""


class TestTaskRunnerFailureResultPersistedE2E:
    """Drive the REAL ``_run_task_inner`` failure/stop paths end-to-end.

    Every run is the real one, on a local stand-in for the model.  With
    a task row, the REAL ``ChatSorcarAgent.run`` allocates it in a temp
    sqlite DB and wires it to the REAL ``WebPrinter`` (persist-agent
    map, launcher-tab subscription through ``_on_task_id_allocated``);
    the model loop under it then makes a real tool call that raises
    (the ``task_work`` tool of :func:`task_work_sea`).  Without one,
    the run fails before any row exists: its setup refuses an unknown
    tool profile, or the history database refuses the row.  The tests
    assert the terminal ``result`` event of a stopped / failed task:

    * is persisted under the task (survives replay — THE bug), and
    * is fanned out live to the subscribed launcher tab, and
    * falls back to a transient tabId-scoped broadcast when the
      failure happened before any task row existed.
    """

    @pytest.fixture(autouse=True)
    def _server(self, private_db: Path) -> Iterator[None]:
        self.work_dir = str(private_db / "wd")
        Path(self.work_dir).mkdir()
        printer = WirePrinter()
        self.server = AgentServer(printer=printer)
        self.wire = printer.wire
        with OfflineFastModel():
            self.model = StandInModelServer(task_work_reply)
            try:
                yield
            finally:
                self.model.stop()

    def _run_failing_task(self, tab_id: str, **fields: Any) -> str | None:
        """Run a task that fails, to its end, on this thread; return its row id.

        Args:
            tab_id: The launcher tab.
            fields: What makes the run fail: more fields of its ``run``
                command.
        """
        agent = ChatSorcarAgent("Sorcar")
        state = AgentState(
            f"pre-{tab_id}",
            agent=agent,
            tab_id=tab_id,
            server_owned=True,
            stop_event=threading.Event(),
        )
        state.user_answer_queue = queue.Queue()
        agent_state.register(state)
        self.server._run_task({
            "type": "run",
            "prompt": "failing task",
            "tabId": tab_id,
            "workDir": self.work_dir,
            "useWorktree": False,
            "autoCommit": False,
            "model": STANDIN_MODEL,
            "modelConfig": self.model.model_config,
            "classifyTasks": False,
            **fields,
        })
        task_id = agent._last_task_id
        return str(task_id) if task_id is not None else None

    def _run_raising_in_a_tool(self, tab_id: str, exc: BaseException) -> str | None:
        """Run a task whose one tool call raises *exc*; return its row id.

        The real ``ChatSorcarAgent.run`` allocates and wires the row,
        and the real loop under it calls the tool the stand-in model
        asks for, on this thread: *exc* leaves the run from there.
        """
        sea = Path(self.work_dir).parent / "task_work_sea.py"
        sea.write_text(task_work_sea(self.model.model_config, tool_profile="none"))
        marker, raised = queue_task_work(partial(_raise, exc))
        try:
            task_id = self._run_failing_task(
                tab_id, prompt=f"failing task {marker}", seaPath=str(sea),
            )
            assert raised.done(), "the run never made its tool call"
        finally:
            drop_task_work(marker)
        assert raised.exception(timeout=0) is exc
        return task_id

    def _persisted_results(self, task_id: str) -> list[dict[str, Any]]:
        th._flush_chat_events()
        loaded = th._load_chat_events_by_task_id(task_id)
        events = loaded["events"] if loaded else []
        assert isinstance(events, list)
        return [e for e in events if e.get("type") == "result"]

    def _wire_results(self) -> list[dict[str, Any]]:
        return [e for e in self.wire if e.get("type") == "result"]

    def test_user_stop_result_persisted_and_fanned_out(self):
        """Inner ``KeyboardInterrupt`` path with a task row: the
        terminal result must be persisted AND reach the subscribed
        launcher tab live (the exact "no Result panel in the last
        task" bug)."""
        task_id = self._run_raising_in_a_tool(
            "e2e-stop-1", KeyboardInterrupt("Stopped by user"),
        )
        assert task_id is not None
        persisted = self._persisted_results(task_id)
        assert persisted, (
            "stopped task's terminal result was not persisted — its "
            "replay shows no Result panel"
        )
        assert persisted[0]["text"] == "Task stopped by user"
        assert persisted[0]["success"] is False
        assert "tabId" not in persisted[0]
        live = self._wire_results()
        assert any(
            e.get("tabId") == "e2e-stop-1"
            and e.get("taskId") == task_id
            and e.get("text") == "Task stopped by user"
            for e in live
        ), f"no live fan-out copy reached the launcher tab: {live}"
        # A client reopening the chat gets the result through the real
        # resumeSession command, not only from the database.
        mark = len(self.wire)
        self.server._handle_command({
            "type": "resumeSession", "chatId": th.task_chat_id(task_id),
            "taskId": task_id, "tabId": "e2e-stop-viewer",
        })
        replayed = [
            e for frame in self.wire[mark:]
            if frame.get("type") == "task_events" and frame.get("tabId") == "e2e-stop-viewer"
            for e in frame["events"]
        ]
        assert any(
            e.get("type") == "result" and e.get("text") == "Task stopped by user"
            for e in replayed
        ), f"resumeSession did not replay the stopped task's result: {replayed}"

    def test_outer_baseexception_result_persisted(self):
        """Outer ``except BaseException`` path with a task row: same
        durability guarantee."""
        task_id = self._run_raising_in_a_tool(
            "e2e-outer-1", _NonExceptionBase("simulated cancel"),
        )
        assert task_id is not None
        persisted = self._persisted_results(task_id)
        assert persisted, (
            "outer-BaseException task's terminal result was not persisted"
        )
        assert "_NonExceptionBase" in persisted[0]["text"]
        assert persisted[0]["success"] is False
        assert "tabId" not in persisted[0]

    def test_inner_failure_without_row_falls_back_to_tab_scoped(self):
        """Inner ``Exception`` path with NO task row: nothing to
        persist under — the result must still reach the launcher tab
        as a transient tabId-scoped broadcast without a taskId.

        The real ``ChatSorcarAgent.run`` raises where it allocates the
        row: the history database refuses the insert."""
        th._get_db().execute(
            "CREATE TRIGGER refuse_new_tasks BEFORE INSERT ON task_history "
            "BEGIN SELECT RAISE(ABORT, 'boom before row'); END"
        )
        task_id = self._run_failing_task("e2e-norow-1")
        assert task_id is None
        live = self._wire_results()
        assert any(
            e.get("tabId") == "e2e-norow-1"
            and "taskId" not in e
            and "boom before row" in e.get("text", "")
            for e in live
        ), f"no tab-scoped fallback result reached the launcher: {live}"

    def test_outer_baseexception_without_row_falls_back_to_tab_scoped(self):
        """Outer ``except BaseException`` path with NO task row: same
        transient tabId-scoped fallback.

        The run's setup raises before the first ``agent.run``: it
        refuses a tool profile nobody knows (a ``ValueError``).  What
        is no ``Exception`` gets here before a row only as a stop
        injected into that setup: what a user's SEA raises there the
        SEA loader hands on as its ``SeaError``, under a task id."""
        task_id = self._run_failing_task("e2e-norow-2", toolProfile="no-such-profile")
        assert task_id is None
        live = self._wire_results()
        assert any(
            e.get("tabId") == "e2e-norow-2"
            and "taskId" not in e
            and "ValueError" in e.get("text", "")
            and "no-such-profile" in e.get("text", "")
            for e in live
        ), f"no tab-scoped fallback result reached the launcher: {live}"


class _BlockedModel:
    """A scripted model whose answer waits until the test has stopped the task."""

    def __init__(self) -> None:
        self.called = threading.Event()
        self.stopped = threading.Event()

    def respond(self, _request: dict[str, Any]) -> dict[str, Any]:
        """Report the call, wait (at most 60 s) for the Stop, then answer ``finish``."""
        self.called.set()
        self.stopped.wait(60)
        return finish_response("finished although stopped")


class TestStoppedTaskResultOverRealDaemon:
    """The normal case end to end: a real daemon and a Stop on the launcher's socket.

    The task is blocked in a call to a scripted local model.  The
    connection that launched it sends Stop and reads the terminal
    result live; a second connection, opened once the first is closed,
    reads the same result through ``resumeSession``.  A Stop that is
    not routed, a result that is not sent to the subscribed socket or
    a resume that leaves the result out fails it.
    """

    def test_stop_result_reaches_the_launcher_and_a_reconnected_client(
        self, private_db: Path,
    ) -> None:
        work_dir = private_db / "wd"
        work_dir.mkdir()
        endpoint = private_db / "sorcar-local.json"
        model = _BlockedModel()
        tab_id, run_token, viewer_tab = "daemon-stop-1", "tok-daemon-stop-1", "daemon-stop-viewer"
        # Undone last first: the connections close, the model is released,
        # the daemon joins its task thread, the model server stops.
        with contextlib.ExitStack() as stack:
            stack.enter_context(OfflineFastModel())
            standin = StandInModelServer(model.respond)
            stack.callback(standin.stop)
            stack.enter_context(serve_local_daemon(str(endpoint), str(work_dir)))
            stack.callback(model.stopped.set)
            launcher = LocalJsonClient(endpoint)
            stack.callback(launcher.close)
            launcher.send({
                "type": "run",
                "prompt": "a task the user stops",
                "tabId": tab_id,
                "taskId": run_token,
                "workDir": str(work_dir),
                "model": STANDIN_MODEL,
                "modelConfig": standin.model_config,
                "useWorktree": False,
                "isParallel": False,
                "autoCommit": False,
                "useWebTools": False,
                "classifyTasks": False,
                "maxBudget": 5.0,
            })
            assert model.called.wait(30), "the task never called the model"
            launcher.send({"type": "stop", "tabId": tab_id, "taskId": run_token})
            assert launcher.wait_for("stop_ack", tab_id)["accepted"]
            model.stopped.set()
            live = launcher.wait_for("result", tab_id)
            assert live["text"] == "Task stopped by user", live
            assert live["success"] is False, live
            launcher.wait_for("status", tab_id, running=False)
            task_id = str(live["taskId"])
            launcher.close()

            viewer = LocalJsonClient(endpoint)
            stack.callback(viewer.close)
            viewer.send({
                "type": "resumeSession",
                "chatId": th.task_chat_id(task_id),
                "taskId": task_id,
                "tabId": viewer_tab,
            })
            replay = viewer.wait_for("task_events", viewer_tab)
            results = [e for e in replay["events"] if e.get("type") == "result"]
            assert [(e.get("text"), e.get("success")) for e in results] == [
                ("Task stopped by user", False),
            ], f"resumeSession did not replay the stopped task's result: {replay['events']}"
