# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Audit 2026-11-01 (S4): ``daemon_client.run`` under a caller's timeout, a Stop and a handoff.

* F3 — ``run`` checked its *timeout* only in its receive loop.  A
  connection drop sent it into ``_Inbox.reconnect``, whose retries and
  backoff knew only the reconnect window: a 1 s timeout stayed blocked
  for the whole window and ended with ``ConnectionLostError`` instead
  of the documented ``TimeoutError``.  The reconnect now stops at the
  caller's deadline and hands the wait back to ``run``.
* F4 — ``_connect_and_resume`` cleaned the replacement connection up
  only when the daemon closed it.  A Stop (``KeyboardInterrupt``)
  landing in the ``resumeSession`` send left the opened, authenticated
  socket and its reader thread alive for good.  It is closed now, and
  the inbox has it before ``_connect_and_resume`` returns (audit S3-5):
  handed back for ``reconnect`` to store, it was nobody's to close on
  the way.
* F5 — ``_run_ended`` took any ``result`` as proof the task was over,
  so a timeout after a session handoff (``finish(success=False,
  is_continue=True)``) closed the tab of a task still running.  A
  continuation result no longer counts (nor does any ``result`` since
  audit 2026-11-10, S3-F2: only the task's terminal status does).
* F1 — a reconnect before the run's first stamped event sent a
  ``resumeSession`` with an empty ``taskId``, which the daemon answered
  with the chat's latest row (another task's transcript).  The resume
  now names the run by its run token, the one id the daemon knows it
  by in its setup window (``test_audit1101_s4_resume_by_run_token``
  covers the daemon's side).
* Audit 2026-11-12 (B4) — every send starts a writer thread, and the
  ``RuntimeError`` of one that cannot start (out of threads) was none
  of the errors the stop paths expect: a timed-out run ended with it,
  its task never stopped and reported as plainly failed, and the stop
  of the abort cascade replaced the caller's own Stop with it.

The daemon is a real local-WSS stand-in (:func:`kiss.tests.local_ws.fake_daemon`)
on its own event-loop thread; nothing of the client is mocked.  The
Stop of F4 is injected the way the daemon injects one — a
``KeyboardInterrupt`` raised between two bytecodes of the client's
thread, here by a trace function at the send's line.
"""

from __future__ import annotations

import asyncio
import dis
import json
import sys
import threading
import time
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosed
from websockets.protocol import State

from kiss.agents.sorcar import daemon_client, local_endpoint
from kiss.core.tool_interrupt import inject_async_exception
from kiss.tests.agents.sorcar.test_daemon_client_tab_close_wave3 import (
    LOST,
    RUN_TOKEN,
    RUNNING,
    SPEND,
    _ScriptedDaemon,
)
from kiss.tests.conftest import nproc_limit_lowered_to_one, thread_start_can_be_starved
from kiss.tests.local_ws import fake_daemon

CLEAR = {"type": "clear", "chat_id": "chat-audit1101"}
CONTINUATION = {
    "type": "result", "success": False, "is_continue": True,
    "summary": "<p>Continue the unfinished task in the next session.</p>",
    "text": "success: false\nis_continue: true\nsummary: keep going\n",
    "cost": "$0.0200", "total_tokens": 7, "step_count": 2,
}
FAILED = {
    "type": "result", "success": False, "is_continue": False,
    "summary": "<p>Task failed after 2 sub-sessions</p>", "cost": "$0.0300",
    "total_tokens": 9, "step_count": 3,
}
CONTINUED_AND_DONE = {**CONTINUATION, "success": True}


class _Daemon:
    """A daemon stand-in on its own loop thread that drops the run and shapes every reconnect.

    The first connection is the run: its ``run`` is answered with a
    ``clear`` naming a chat and a ``status running=true`` (the client
    then holds a resumable run), after which the connection is closed —
    the drop.  Every later connection is a reconnect attempt, handled
    per *later*: ``"refuse"`` closes it before its ``auth`` is answered
    (a daemon that is down), ``"hang"`` never answers the ``auth`` (a
    daemon that accepts but is wedged), ``"accept"`` authenticates it,
    answers its ``resumeSession`` with the ``replayDone`` the daemon
    sends, confirms a ``stop`` with the terminal status and keeps the
    connection until the client closes it.  ``refuse_first`` refuses
    that many reconnects before *later* applies.
    """

    def __init__(self, tmp: Path, later: str, refuse_first: int = 0) -> None:
        self.endpoint_file = tmp / "sorcar-local.json"
        self.later = later
        self.refuse_first = refuse_first
        self.connections = 0
        self.run_cmd: dict[str, Any] = {}
        self.resumes: list[dict[str, Any]] = []
        self.stops: list[dict[str, Any]] = []
        #: Set once a reconnect connection the daemon authenticated has ended.
        self.reconnect_closed = threading.Event()
        self._loop = asyncio.new_event_loop()
        self._closed = asyncio.Event()
        self._ready = threading.Event()
        self._thread = threading.Thread(
            target=self._loop.run_until_complete, args=(self._serve(tmp),), daemon=True,
        )
        self._thread.start()
        if not self._ready.wait(10):
            self.close()
            raise AssertionError("the stand-in daemon never came up")

    async def _serve(self, tmp: Path) -> None:
        async with fake_daemon(
            tmp, self._handle, answer_auth=False, endpoint_file=self.endpoint_file,
        ):
            self._ready.set()
            await self._closed.wait()

    async def _handle(self, ws: ServerConnection) -> None:
        self.connections += 1
        number = self.connections
        kept = False
        try:
            if number > 1 and (number - 1 <= self.refuse_first or self.later == "refuse"):
                return  # closed before the auth is answered, like a daemon that is down
            auth = json.loads(await ws.recv())
            if number > 1 and self.later == "hang":
                await ws.wait_closed()
                return
            local = auth.get("token") == "test-token"
            await ws.send(json.dumps({"type": "auth_ok", "local": local}))
            kept = number > 1
            if number == 1:
                self.run_cmd = json.loads(await ws.recv())
                tab_id = self.run_cmd["tabId"]
                for event in (CLEAR, RUNNING):
                    await ws.send(json.dumps({**event, "tabId": tab_id}))
                return  # the drop
            resume = json.loads(await ws.recv())
            self.resumes.append(resume)
            await ws.send(json.dumps({"type": "replayDone", "replayId": resume.get("replayId")}))
            async for message in ws:
                cmd = json.loads(message)
                if cmd.get("type") == "stop":
                    self.stops.append(cmd)
                    await ws.send(json.dumps(
                        {"type": "status", "running": False, "tabId": cmd.get("tabId")},
                    ))
        except ConnectionClosed:
            pass
        finally:
            if kept:
                self.reconnect_closed.set()

    def close(self) -> None:
        """Stop serving, wait for the loop thread to end and close its loop."""
        self._loop.call_soon_threadsafe(self._closed.set)
        self._thread.join(10)
        assert not self._thread.is_alive(), "the stand-in daemon never stopped"
        self._loop.close()


def _run(
    daemon: _Daemon | _ScriptedDaemon, trace: Any = None, **kwargs: Any,
) -> tuple[BaseException | None, float]:
    """Run a task against *daemon* on a worker thread; return its error and the seconds it took."""
    out: dict[str, Any] = {}

    def body() -> None:
        if trace is not None:
            sys.settrace(trace)
        try:
            out["result"] = daemon_client.run(
                "audit1101 task", endpoint_file=daemon.endpoint_file, **kwargs,
            )
        except BaseException as exc:  # reported by the test
            out["error"] = exc
        finally:
            sys.settrace(None)

    started = time.monotonic()
    worker = threading.Thread(target=body, name="audit1101-run", daemon=True)
    worker.start()
    worker.join(60)
    assert not worker.is_alive(), "daemon_client.run did not return"
    return out.get("error"), time.monotonic() - started


def _line_of(function: Any, anchor: tuple[str, str]) -> int:
    """The line of *function*'s first ``(opname, name)`` instruction, e.g. an attribute store.

    Found in the compiled code, so docstrings, comments and reformatting
    do not move it; a missing anchor fails here, not as a Stop that never lands.
    """
    opname, name = anchor
    for instruction in dis.get_instructions(function):
        if instruction.opname == opname and instruction.argval == name and instruction.line_number:
            return instruction.line_number
    raise AssertionError(f"{function.__qualname__} has no {opname} {name!r}")


class _RaiseAt:
    """Trace function: raise *error* at the statement of *function* holding *anchor*.

    With *command*, only in a frame whose ``cmd`` is of that type.  The
    frame's connection (its ``ws``, or the one its inbox has) is kept in
    :attr:`ws` for the test to inspect (and close, should the client not).
    """

    def __init__(
        self, function: Any, anchor: tuple[str, str], error: BaseException, command: str = "",
    ) -> None:
        self.code = function.__code__
        self.line = _line_of(function, anchor)
        self.error, self.command = error, command
        self.ws: Any = None

    def __call__(self, frame: FrameType, event: str, arg: Any) -> Any:
        if frame.f_code is not self.code:
            return None
        if (
            event == "line" and frame.f_lineno == self.line
            and frame.f_locals.get("cmd", {}).get("type", "") == self.command
        ):
            names = frame.f_locals
            self.ws = names["ws"] if "ws" in names else names["self"].ws
            sys.settrace(None)
            raise self.error
        return self


@pytest.mark.parametrize("later", ["refuse", "hang"])
def test_a_timeout_expiring_during_the_reconnect_ends_the_wait_on_time(
    tmp_path: Path, later: str,
) -> None:
    """F3: the daemon drops the run and stays down; a 1 s timeout raises ``TimeoutError`` at 1 s.

    Before: the reconnect's backoff (``refuse``) or its opening
    handshake (``hang``) ran on for the whole 6 s window and raised
    ``ConnectionLostError``.
    """
    daemon = _Daemon(tmp_path, later)
    try:
        error, elapsed = _run(daemon, timeout=1.0, reconnect_seconds=6.0)
    finally:
        daemon.close()
    assert type(error) is TimeoutError, repr(error)
    assert str(error) == "Task did not finish within 1.0 seconds"
    assert 1.0 <= elapsed < 4.0, elapsed
    assert daemon.connections >= 2, "no reconnect was attempted"
    # No reconnect was authenticated, so none counts as a kept connection that ended.
    assert not daemon.reconnect_closed.is_set()


def test_stop_on_timeout_after_the_reconnect_was_cut_short_still_stops_the_task(
    tmp_path: Path,
) -> None:
    """The timeout wins over a failing reconnect, and the stop path reconnects once to send it.

    The first reconnect is refused; the deadline passes during its
    backoff.  ``stop_on_timeout`` then reconnects (the daemon is back),
    sends the stop and gets its confirmation: ``StoppedOnTimeoutError``.
    """
    daemon = _Daemon(tmp_path, "accept", refuse_first=1)
    try:
        error, elapsed = _run(
            daemon, timeout=1.0, reconnect_seconds=30.0, stop_on_timeout=True,
        )
    finally:
        daemon.close()
    assert isinstance(error, daemon_client.StoppedOnTimeoutError), repr(error)
    assert elapsed < 10.0, elapsed
    assert len(daemon.resumes) == 1 and len(daemon.stops) == 1, (daemon.resumes, daemon.stops)
    assert daemon.stops[0]["tabId"] == daemon.resumes[0]["tabId"]
    assert error.result.reconnects == 1


def test_a_reconnect_before_the_first_stamped_event_names_the_run_by_its_token(
    tmp_path: Path,
) -> None:
    """F1: the resume of a run with no persisted id yet carries the run token as ``taskId``.

    The stand-in daemon drops the run after ``clear`` and ``status``
    (neither stamps a task id) and answers the reconnect's resume with a
    bare ``replayDone``, so the run ends as lost.  Before: ``taskId``
    was ``""``.
    """
    daemon = _Daemon(tmp_path, "accept")
    try:
        error, _elapsed = _run(daemon, timeout=10.0, reconnect_seconds=30.0)
    finally:
        daemon.close()
    assert type(error) is daemon_client.ConnectionLostError, repr(error)
    token = daemon.run_cmd["taskId"]
    assert token and [r["taskId"] for r in daemon.resumes] == [token], (daemon.resumes, token)


@pytest.mark.parametrize(
    ("script", "task_id"),
    [
        pytest.param([FAILED | {"taskId": RUN_TOKEN}], "", id="never-started"),
        pytest.param([RUNNING, FAILED | {"taskId": "row-7"}], "row-7", id="started"),
    ],
)
def test_the_run_token_echoed_on_a_result_is_no_task_id(
    script: list[dict[str, Any]], task_id: str,
) -> None:
    """A run that never started reports no history row id; one that did reports its row's.

    A run whose worker thread cannot start has no row: the daemon
    (``_report_run_start_failure``) stamps the client's own run token as
    ``taskId`` on the failure ``result`` and on the terminal status.
    Before: ``TaskResult.task_id`` was that token instead of ``""``.
    """
    daemon = _ScriptedDaemon([*script, {"type": "status", "running": False, "taskId": RUN_TOKEN}])
    try:
        result = daemon_client.run(
            "audit1101 task", endpoint_file=daemon.endpoint_file, timeout=30.0,
        )
    finally:
        daemon.close()
    assert not result.success and result.task_id == task_id, result


@pytest.mark.parametrize(
    ("function", "anchor", "resumes", "stops"),
    [
        # opened and authenticated, the resume not sent yet
        pytest.param(daemon_client._Inbox._connect_and_resume, ("LOAD_ATTR", "send"), 0, 0,
                     id="resume-send"),
        # resumed and being read, the inbox not given it yet
        pytest.param(daemon_client._Inbox._connect_and_resume, ("STORE_ATTR", "ws"), 1, 0,
                     id="handoff"),
        # the inbox's: the stop of the abort goes out on it
        pytest.param(daemon_client._Inbox.reconnect, ("STORE_ATTR", "_joiner"), 1, 1,
                     id="handed-over"),
    ],
)
def test_a_stop_while_the_connection_is_replaced_closes_the_replacement(
    tmp_path: Path, function: Any, anchor: tuple[str, str], resumes: int, stops: int,
) -> None:
    """F4, S3-5: a Stop anywhere between opening the replacement connection and using it closes it.

    Before: ``run`` raised the ``KeyboardInterrupt`` but the opened
    socket (and its reader threads) stayed alive; the daemon never saw
    the connection end.
    """
    daemon = _Daemon(tmp_path, "accept")
    stop = _RaiseAt(function, anchor, KeyboardInterrupt("Stop"))
    before = set(threading.enumerate())
    try:
        error, _ = _run(daemon, stop, timeout=30.0, reconnect_seconds=30.0)
        assert isinstance(error, KeyboardInterrupt), repr(error)
        assert stop.ws is not None, "the Stop did not land"
        assert daemon.reconnect_closed.wait(5), "the replacement connection was left open"
        assert (len(daemon.resumes), len(daemon.stops)) == (resumes, stops)
        assert stop.ws.state is State.CLOSED
        assert not stop.ws.recv_events_thread.is_alive()
        for helper in set(threading.enumerate()) - before:
            if helper.name == "sorcar-local-recv":
                helper.join(5)
                assert not helper.is_alive()
    finally:
        if stop.ws is not None:
            stop.ws.close()
        daemon.close()


@pytest.mark.parametrize(
    ("function", "anchor", "command", "error", "script"),
    [
        pytest.param(daemon_client._Inbox.__init__, ("STORE_ATTR", "_joiner"), "",
                     KeyboardInterrupt("Stop"), [], id="inbox-construction"),
        pytest.param(daemon_client._read_frames, ("LOAD_ATTR", "Thread"), "",
                     RuntimeError("can't start new thread"), [], id="reader-thread-start"),
        pytest.param(daemon_client._send, ("LOAD_ATTR", "send"), "closeTab",
                     KeyboardInterrupt("Stop"),
                     [RUNNING, FAILED, {"type": "status", "running": False}], id="closeTab-send"),
        pytest.param(daemon_client._send, ("LOAD_ATTR", "send"), "stop",
                     KeyboardInterrupt("Stop"), [RUNNING, LOST], id="stop-send"),
    ],
)
def test_an_abort_while_run_owns_its_connection_closes_it(
    function: Any, anchor: tuple[str, str], command: str, error: BaseException,
    script: list[dict[str, Any]],
) -> None:
    """B/S3-F2: a Stop, or a reader thread that cannot start, never leaves ``run``'s socket open.

    Before: one landing while the inbox was built, or at the last
    ``stop`` / ``closeTab`` send, skipped the close: the socket and its
    reader threads outlived the call and the daemon never saw it end.
    """
    daemon = _ScriptedDaemon(script)
    stop = _RaiseAt(function, anchor, error, command)
    before = set(threading.enumerate())
    try:
        raised, _ = _run(daemon, stop, timeout=30.0)
        assert raised is error, repr(raised)
        assert stop.ws is not None, "the abort did not land"
        assert daemon.disconnected.wait(5), "the connection was left open"
        assert stop.ws.state is State.CLOSED
        stop.ws.recv_events_thread.join(5)
        assert not stop.ws.recv_events_thread.is_alive()
        for helper in set(threading.enumerate()) - before:
            if helper.name == "sorcar-local-recv":
                helper.join(5)
                assert not helper.is_alive()
    finally:
        if stop.ws is not None:
            stop.ws.close()
        daemon.close()


@pytest.mark.parametrize(
    "script",
    [
        pytest.param([RUNNING, SPEND, CONTINUATION], id="continuation"),
        pytest.param([RUNNING, SPEND, CONTINUATION, FAILED], id="then-failed"),
        pytest.param([RUNNING, SPEND, CONTINUED_AND_DONE], id="continue-and-success"),
    ],
)
def test_a_timeout_after_a_continuation_result_keeps_the_running_tasks_tab(
    script: list[dict[str, Any]],
) -> None:
    """F5: a session handoff's ``result`` is no proof the task is over.

    Before: the ``closeTab`` went out after the continuation too, hiding
    a task that was still running on every surface.  Nor is a terminal
    ``result`` before the task's terminal status (S3-F2): the daemon
    still persists and cleans up, so the tab stays in all three.
    """
    daemon = _ScriptedDaemon(script)
    try:
        with pytest.raises(TimeoutError):
            daemon_client.run("continuing task", endpoint_file=daemon.endpoint_file, timeout=0.3)
        assert daemon.sent() == []
    finally:
        daemon.close()


def _run_into(out: dict[str, Any], daemon: _ScriptedDaemon, kwargs: dict[str, Any]) -> None:
    """Thread body: run a task against *daemon*; its result or its error goes to *out*."""
    try:
        out["result"] = daemon_client.run(
            "audit1112 task", endpoint_file=daemon.endpoint_file, **kwargs,
        )
    except BaseException as exc:  # reported by the test
        out["error"] = exc


#: A tab id that makes the run's ``stop`` too long for its caller to
#: write itself: ``local_endpoint.send`` needs its writer thread for it.
_LONG_TAB = "t" * local_endpoint._AT_ONCE_CHARS


@pytest.mark.skipif(not thread_start_can_be_starved(), reason="Thread.start cannot be starved")
@pytest.mark.parametrize(
    ("script", "timeout", "tab_id", "expected"),
    [
        pytest.param([RUNNING], 1.5, _LONG_TAB, daemon_client.ConnectionLostError, id="timeout"),
        pytest.param(
            [CLEAR, RUNNING], 1.5, _LONG_TAB, daemon_client.ConnectionLostError,
            id="timeout-resumable",
        ),
        pytest.param([RUNNING], None, _LONG_TAB, KeyboardInterrupt, id="caller-stop"),
        pytest.param(
            [RUNNING], 1.5, "", daemon_client.StopUnconfirmedTimeoutError, id="short-stop",
        ),
    ],
)
def test_a_stop_no_thread_is_left_to_send_is_a_lost_connection(
    script: list[dict[str, Any]], timeout: float | None, tab_id: str,
    expected: type[BaseException],
) -> None:
    """Out of threads, a stop that needs a writer thread cannot be written: the task may still run.

    A timed-out run ends with ``ConnectionLostError`` (before: the
    writer thread's ``RuntimeError``), also when its run can be resumed:
    a reconnect attempt that finds no thread is a failed attempt of its
    window, as one that finds no daemon is.  A caller's Stop stays the
    error of the run (before: the ``RuntimeError`` of the stop the
    abort cascade sends replaced it).

    The stop of a run with a tab id of the usual length is a short
    frame, which the caller writes itself: it reaches the daemon
    without a thread, and the run ends as any run whose stop the
    daemon does not confirm.
    """
    daemon = _ScriptedDaemon(script)
    started = threading.Event()
    out: dict[str, Any] = {}
    kwargs = {
        "timeout": timeout, "stop_on_timeout": True, "reconnect_seconds": 1.0,
        "running": started, "cancel": threading.Event(),  # a cancel: the wait wakes every 0.5 s
        "tab_id": tab_id,
    }
    worker = threading.Thread(target=_run_into, args=(out, daemon, kwargs), daemon=True)
    worker.start()
    try:
        assert started.wait(10), "the task never started"
        with nproc_limit_lowered_to_one():
            if timeout is None:
                assert inject_async_exception(worker.ident or 0, KeyboardInterrupt) == 1
            worker.join(30)
        assert not worker.is_alive(), "daemon_client.run did not return"
        assert isinstance(out.get("error"), expected), repr(out)
        if not tab_id:
            assert daemon.sent() == ["stop"]
            return
        if timeout is not None:
            assert "can't start new thread" in str(out["error"])
        assert daemon.sent() == []  # no stop reached the daemon: the task runs on
    finally:
        daemon.close()


def _old(event: dict[str, Any]) -> dict[str, Any]:
    """*event* of the run's own task, row ``old``."""
    return {**event, "taskId": "old"}


OLD_EVENTS = [
    _old({"type": "task_settings", "settings": {"model": "m-old"}}),
    _old({"type": "usage_info", "cost": "$0.0100", "total_tokens": 1, "step_count": 1}),
]
FOREIGN_EVENTS: list[dict[str, Any]] = [
    RUNNING,
    {"type": "task_settings", "taskId": "foreign", "settings": {"model": "m-new"}},
    {"type": "result", "taskId": "foreign", "success": True, "text": "foreign result",
     "cost": "$0.1100", "total_tokens": 50, "step_count": 5},
    {"type": "status", "running": False},
]


class _TabTakenDaemon(_Daemon):
    """A daemon whose tab runs a newer run while the dropped run's replays are due.

    Connection 1 is the run: ``clear``, ``running=true`` and the spend
    of its row ``old``, then the drop.  Connection 2 is the reconnect:
    the replay of ``old`` (its result ``authentic``), then the live
    events of a newer run another client started in the tab, and no
    ``replayDone``; a stop sent there is never answered.  Connection 3
    is :func:`daemon_client.outcome_of`'s: more events of the newer run
    when *streams*, then a replay of ``old`` with the result ``late``
    and ``replayDone``.
    """

    def __init__(self, tmp: Path, streams: bool = True) -> None:
        super().__init__(tmp, "accept")
        self.streams = streams

    async def _send_all(self, ws: ServerConnection, events: list[dict[str, Any]]) -> None:
        for event in events:
            await ws.send(json.dumps({**event, "tabId": self.run_cmd["tabId"]}))

    async def _replay(self, ws: ServerConnection, resume: dict[str, Any], text: str) -> None:
        result = _old({"type": "result", "success": True, "text": text,
                       "cost": "$0.0200", "total_tokens": 3, "step_count": 2})
        await self._send_all(ws, [{
            "type": "task_events", "replayId": resume["replayId"], "task_id": "old",
            "events": [*OLD_EVENTS, result],
        }])

    async def _handle(self, ws: ServerConnection) -> None:
        self.connections += 1
        number = self.connections
        try:
            await ws.recv()
            await ws.send(json.dumps({"type": "auth_ok", "local": True}))
            if number == 1:
                self.run_cmd = json.loads(await ws.recv())
                await self._send_all(ws, [CLEAR, RUNNING, *OLD_EVENTS])
                return  # the drop
            resume = json.loads(await ws.recv())
            self.resumes.append(resume)
            if number == 2:
                await self._replay(ws, resume, "authentic")
                await self._send_all(ws, FOREIGN_EVENTS)
                await ws.wait_closed()
                return
            await self._send_all(ws, FOREIGN_EVENTS if self.streams else [])
            await self._replay(ws, resume, "late")
            await ws.send(json.dumps(
                {"type": "replayDone", "replayId": resume["replayId"], "attached": False},
            ))
            await ws.wait_closed()
        except ConnectionClosed:
            pass


class _HoldReceive:
    """Trace function: hold call *number* of ``recv_event`` in ``outcome_of`` past its deadline.

    Released once the deadline has passed and the last of the daemon's
    *frames* frames is queued: the answer came after the deadline.  It
    then gives the thread back the trace function it had before
    (*previous*, a coverage or debugger hook).
    """

    def __init__(self, number: int, frames: int, previous: Any) -> None:
        self.number, self.frames, self.previous = number, frames, previous

    def __call__(self, frame: FrameType, event: str, arg: Any) -> Any:
        if event != "call" or frame.f_code is not daemon_client._Inbox.recv_event.__code__:
            return None
        self.number -= 1
        if self.number:
            return None
        sys.settrace(self.previous)
        inbox = frame.f_locals["self"]
        deadline = frame.f_back.f_locals["deadline"] if frame.f_back else 0.0
        give_up = time.monotonic() + 30
        while time.monotonic() < give_up and (
            time.monotonic() <= deadline or inbox._frames.qsize() < self.frames
        ):
            time.sleep(0.01)
        return None


@pytest.mark.parametrize(
    ("streams", "number", "frames"),
    [
        # The tab streams: the first receive returns, past the deadline, a
        # frame of the newer run with the replay queued behind it.
        pytest.param(True, 1, len(FOREIGN_EVENTS) + 2, id="streaming-tab"),
        # The replay came in time, its replayDone after the deadline.
        pytest.param(False, 2, 1, id="late-replay-done"),
    ],
)
def test_a_window_spent_while_a_newer_run_streams_reports_the_runs_own_events(
    tmp_path: Path, streams: bool, number: int, frames: int,
) -> None:
    """The reconnect window ends while the run's replay is due and a newer run streams in its tab.

    Before: the error's result, spend and row were the newer run's
    (``foreign result``, $0.13, row ``foreign``), and the lost run named
    that row to :func:`daemon_client.outcome_of`.  A tab that kept
    streaming also held ``outcome_of`` past its timeout, and an answer
    that came after it was returned.
    """
    daemon = _TabTakenDaemon(tmp_path, streams)
    try:
        error, elapsed = _run(daemon, timeout=30.0, reconnect_seconds=1.0)
        assert type(error) is daemon_client.ConnectionLostError, repr(error)
        assert elapsed < 10.0, elapsed
        result = error.task_result  # type: ignore[attr-defined]
        assert (result.text, result.task_id, result.cost) == ("authentic", "old", 0.02), result
        assert [task.task_id for task in result.tasks] == ["old"]
        lost = error.lost_run  # type: ignore[attr-defined]
        assert lost.seen.task_id == "old" and lost.seen.reconnects == 1
        previous = sys.gettrace()
        sys.settrace(_HoldReceive(number, frames, previous))
        try:
            assert daemon_client.outcome_of(lost, timeout=1.0) is None
        finally:
            sys.settrace(previous)
        assert [resume["taskId"] for resume in daemon.resumes] == ["old", "old"]
    finally:
        daemon.close()


def test_an_unconfirmed_stop_while_a_newer_run_streams_reports_the_runs_own_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The timeout's stop goes unanswered while the run's replay is due and a newer run streams.

    Before: the :class:`StopUnconfirmedTimeoutError`'s result was the
    newer run's (``foreign result``, row ``foreign``).
    """
    monkeypatch.setattr(daemon_client, "_STOP_CONFIRM_GRACE_SECONDS", 0.5)
    daemon = _TabTakenDaemon(tmp_path)
    try:
        error, _ = _run(daemon, timeout=2.0, reconnect_seconds=30.0, stop_on_timeout=True)
        assert type(error) is daemon_client.StopUnconfirmedTimeoutError, repr(error)
        result = error.result
        assert (result.text, result.task_id, result.cost) == ("authentic", "old", 0.02), result
    finally:
        daemon.close()
