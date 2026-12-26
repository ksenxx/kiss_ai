# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""``deleteTask`` / ``deleteChat`` versus a run starting in the same chat.

Audit 2026-10-20 (findings B1-N1 / C4-F8): the liveness check used to
run lock-free, so a ``run`` registering its state and inserting its
``task_history`` row between the check and the delete lost that row.
The check moved under ``STATE_LOCK`` — and the delete with it, which
made every command of every connection wait behind the history
delete's event-writer flush, reader drain and SQLite busy timeout
(audit 2026-10-25, server-main).  Now only the liveness check holds
``STATE_LOCK``; the database delete runs outside it while a counter
(``_history_deletes``) keeps ``_cmd_run`` from admitting a fresh task
until the delete is over, so the run's row is never swept away.

The run side is the real ``_cmd_run`` with a ``/ask help`` prompt: it
registers its state, starts its worker and inserts its row without
ever calling a model.  The delete handler is parked INSIDE the
database delete (``persistence._delete_chat`` / ``_delete_task``) by
a :class:`~kiss.tests.server.pause.Pause` (a ``sys.monitoring`` hook;
nothing is replaced), so the run provably arrives while the delete is
in flight: ``STATE_LOCK`` must be free, the run must wait on
``_history_delete_done``, and its row must survive.  No sleep decides
the interleaving.
"""

from __future__ import annotations

import functools
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import sea_commands
from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.commands import _CommandsMixin
from kiss.tests.persistence_helpers import keep_leftover_worker, retire_when_drained
from kiss.tests.server.conftest import (
    EntryGate,
    clear_agent_states,
    make_capturing_server,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.parallel_agent_harness import join_task_threads
from kiss.tests.server.pause import CallSeen, Pause, Pauses, any_call

TAB = "tab-a1020-late"


def _count(sql: str, *params: object) -> int:
    row = th._get_db().execute(sql, params).fetchone()
    return int(row[0])


class _AfterClock(EntryGate):
    """An :class:`EntryGate` that parks the thread once ``time.time()`` returned in the function.

    ``expired`` is set once a hold ended after 30 seconds without a release.
    """

    expired = False

    def __call__(self, frame: Any, event: str, arg: Any) -> None:
        if event == "c_return" and arg is time.time and frame.f_code is self.code:
            self.reached.set()
            self.expired = not self.release.wait(30)

    def run(self, target: Any, *args: Any) -> None:
        """Call ``target(*args)`` with the gate as this thread's profile hook alone."""
        previous = sys.getprofile()
        sys.setprofile(self)
        try:
            target(*args)
        finally:
            sys.setprofile(previous)


def _waits_on(
    condition: threading.Condition, waited: threading.Event, frame_locals: dict[str, Any]
) -> bool:
    """Note a wait on *condition* and let it go on: a *matching* of :class:`Pause`."""
    if frame_locals.get("self") is condition:
        waited.set()
    return False


def _join_started(threads: list[threading.Thread], timeout: float) -> None:
    """Join each of *threads* that was started, for up to *timeout* seconds each."""
    for thread in threads:
        if thread.ident is not None:
            thread.join(timeout=timeout)


def _recording(errors: list[BaseException], target: Any, *args: Any) -> None:
    """Call ``target(*args)``, keeping what it raised in *errors* for the test thread."""
    try:
        target(*args)
    except BaseException as exc:
        errors.append(exc)
        raise


def _retire(saved: Any, tmpdir: str) -> None:
    """Point persistence back at the previous history and remove the test's own."""
    restore_persistence(saved)
    shutil.rmtree(tmpdir, ignore_errors=True)


def _clean_up(handlers: list[threading.Thread], saved: Any, tmpdir: str) -> list[Any]:
    """Once every one of *handlers* ended, join the task workers, clear the states, retire.

    A handler that outlived its join may still admit a worker, so the
    worker scan waits for it.  One alive after 300 seconds is kept as a
    leftover worker and nothing is retired: the home stays in place.

    Returns:
        The task workers still alive after their join.
    """
    for handler in handlers:
        handler.join(timeout=300)
    if late := [handler for handler in handlers if handler.is_alive()]:
        for handler in late:
            keep_leftover_worker(handler)
        return []
    stragglers = join_task_threads(10)
    clear_agent_states()
    retire_when_drained(functools.partial(_retire, saved, tmpdir))
    return stragglers


def _next_tick() -> float:
    """A wall-clock reading strictly later than the one taken on entry."""
    start, deadline = time.time(), time.monotonic() + 5
    while (now := time.time()) <= start:
        assert time.monotonic() < deadline, "the wall clock does not advance"
    return now


class TestDeleteVersusStartingRun:
    @pytest.fixture(autouse=True)
    def _isolated_history(self) -> Iterator[None]:
        """A history of the test's own, restored even when the setup fails half-way.

        Every thread of :meth:`_thread` and every task worker is joined
        first; one still alive keeps the history in place (it is retired
        once the thread ends, before the next test redirects it), and an
        exception a thread raised fails the test.
        """
        clear_agent_states()
        self.tmpdir = tempfile.mkdtemp()
        self.saved = redirect_persistence(self.tmpdir)
        self.threads: list[threading.Thread] = []
        self.errors: list[BaseException] = []
        try:
            sea_commands.refresh_registry()
            yield
        finally:
            _join_started(self.threads, timeout=10)
            alive = [thread for thread in self.threads if thread.is_alive()]
            th._close_thread_db()
            if alive:  # cleaned up by a thread of its own once they ended
                finisher = threading.Thread(
                    target=_clean_up, args=(alive, self.saved, self.tmpdir), daemon=True,
                )
                finisher.start()
                keep_leftover_worker(finisher)  # its retirement waits for it to end
                stragglers = []
            else:
                stragglers = _clean_up([], self.saved, self.tmpdir)
        assert not alive and not stragglers, f"threads still alive: {alive}, {stragglers}"
        assert not self.errors, f"a thread of the test raised: {self.errors!r}"

    def _thread(self, target: Any, *args: Any) -> threading.Thread:
        """An unstarted daemon thread running ``target(*args)``, which the fixture joins."""
        thread = threading.Thread(
            target=_recording, args=(self.errors, target, *args), daemon=True,
        )
        self.threads.append(thread)
        return thread

    def _run_cmd(self, chat_id: str) -> dict[str, Any]:
        return {
            "type": "run",
            "tabId": TAB,
            "prompt": "/ask help",
            "chatId": chat_id,
            "workDir": self.tmpdir,
            "useWorktree": False,
            "autoCommit": False,
            "classifyTasks": False,
        }

    def _run_arrives_during_the_delete(
        self,
        server: Any,
        delete: Any,
        cmd: dict[str, Any],
        gated: Any,
        chat_id: str,
    ) -> None:
        """Park *delete* inside the database delete *gated*, then submit a run.

        Returns once the delete, the run's handler and its worker have
        all finished.
        """
        in_delete = Pause(gated.__code__, any_call)
        waited = threading.Event()
        run_waits = Pause(
            threading.Condition.wait.__code__,
            functools.partial(_waits_on, server._history_delete_done, waited),
        )
        deleter = self._thread(delete, cmd)
        runner = self._thread(server._cmd_run, self._run_cmd(chat_id))
        try:
            with Pauses(in_delete, run_waits):
                deleter.start()
                assert in_delete.paused.wait(10), "the delete never reached the database"
                # The database delete runs OUTSIDE ``STATE_LOCK``: every other
                # command keeps going while it waits on the event writer, the
                # readers and SQLite.
                assert agent_state.STATE_LOCK.acquire(timeout=1), (
                    "BUG: the history delete holds STATE_LOCK across the database write"
                )
                agent_state.STATE_LOCK.release()
                runner.start()
                # The run is held back until the delete is over: it waits
                # for it, nothing is registered for its tab and no row is
                # inserted meanwhile.
                assert waited.wait(10), "BUG: the run was admitted while the delete was in flight"
                assert runner.is_alive()
                with agent_state.STATE_LOCK:
                    assert agent_state.find_by_tab(TAB) is None
        finally:
            _join_started([deleter, runner], timeout=10)
            stragglers = join_task_threads(10)
        assert not deleter.is_alive() and not runner.is_alive() and not stragglers
        assert not in_delete.expired
        th._flush_chat_events()

    def test_delete_chat_does_not_drop_a_run_that_starts_meanwhile(self) -> None:
        _, chat_id = th._add_task("finished")
        server, events = make_capturing_server()

        self._run_arrives_during_the_delete(
            server,
            server._cmd_delete_chat,
            {"chatId": chat_id, "tabId": "tab-1", "connId": "c1"},
            th._delete_chat,
            chat_id,
        )

        # The finished task went; the run that started meanwhile kept its row.
        assert _count("SELECT COUNT(*) FROM task_history WHERE task = 'finished'") == 0
        assert (
            _count("SELECT COUNT(*) FROM task_history WHERE chat_id = ? AND task = ?",
                   chat_id, "/ask help") == 1
        )
        assert _count("SELECT COUNT(*) FROM task_history") == 1
        assert {"type": "tasks_updated"} in events
        assert server._history_deletes == 0

    def test_delete_task_does_not_drop_a_run_that_starts_meanwhile(self) -> None:
        parent, chat_id = th._add_task("parent done")
        server, events = make_capturing_server()

        self._run_arrives_during_the_delete(
            server,
            server._cmd_delete_task,
            {"taskId": parent, "tabId": "tab-1", "connId": "c1"},
            th._delete_task,
            chat_id,
        )

        assert _count("SELECT COUNT(*) FROM task_history WHERE id = ?", parent) == 0
        assert (
            _count("SELECT COUNT(*) FROM task_history WHERE chat_id = ? AND task = ?",
                   chat_id, "/ask help") == 1
        )
        assert {"type": "tasks_updated"} in events
        assert server._history_deletes == 0

    def test_run_registered_before_the_check_is_still_refused(self) -> None:
        """The liveness check (still under ``STATE_LOCK``) refuses as before."""
        _, chat_id = th._add_task("finished")
        live = AgentState("live-run", tab_id="tab-live", chat_id=chat_id, server_owned=True)
        live.is_task_active = True
        with agent_state.STATE_LOCK:
            agent_state.register(live)
        server, events = make_capturing_server()

        server._cmd_delete_chat({"chatId": chat_id, "tabId": "tab-1", "connId": "c1"})

        assert _count("SELECT COUNT(*) FROM task_history") == 1
        assert [e["type"] for e in events] == ["notice"]
        assert server._history_deletes == 0

    def test_an_earlier_delete_storing_last_does_not_move_the_cut_back(self) -> None:
        """The first delete has read the clock; the second must not get its cut in before it."""
        older, _ = th._add_task("older prompt")
        newer, _ = th._add_task("newer prompt")
        th._add_task("kept prompt")
        server, events = make_capturing_server()
        gate = _AfterClock(_CommandsMixin._delete_history.__code__)
        first = self._thread(gate.run, server._cmd_delete_task, {"taskId": older})
        second = self._thread(server._cmd_delete_task, {"taskId": newer})
        lock = agent_state.STATE_LOCK
        try:
            first.start()
            assert gate.reached.wait(30), "the first delete never read the clock"
            locked = agent_state.STATE_LOCK.acquire(blocking=False)
            if locked:
                agent_state.STATE_LOCK.release()
            assert not locked, "BUG: the cut's clock is read outside the lock that stores it"
            held = _next_tick()  # a page's watermark: after the first delete's time ...
            _next_tick()  # ... and before the second's
            # The first delete is parked inside its lock hold, so the only
            # thread asking for the lock in ``_delete_history`` meanwhile is
            # the second one: it waits there until the first has stored its cut.
            asks = CallSeen(_CommandsMixin._delete_history.__code__, type(lock).__enter__, lock)
            with asks:
                second.start()
                assert asks.seen.wait(10), "the second delete never asked for the state lock"
        finally:
            gate.release.set()
            _join_started([first, second], timeout=30)
        assert not first.is_alive() and not second.is_alive()
        assert not gate.expired, "the first delete was let go by a timeout, not the test"

        server._get_input_history("c1", since=held)

        reply = [e for e in events if e["type"] == "inputHistory"][-1]
        assert "since" not in reply and reply["tasks"] == ["kept prompt"], (
            f"BUG: a list older than the last deletion was refreshed with a delta: {reply}"
        )
