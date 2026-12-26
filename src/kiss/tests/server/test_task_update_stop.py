# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end: Stop on a task's tab also stops its running update child.

The Task Info line's update is a ``/ask`` child
(:func:`kiss.server.task_update.run_task_update_sea`) run on its own
thread.  ``AgentServer._signal_stop`` sets the stop event of the task
that owns the tab; the child used to run on a thread with no stop
event bound at all, so a Stop ended the task while its update child
kept calling the model until its budget cap.  The child now shares
the parent's stop event, the way a ``run_parallel`` child does.

Real pieces throughout: a ``TaskUpdateRunner`` running the production
child against a scripted local model endpoint whose one scripted reply
repeats forever (the child would call ``task_context`` until its
budget ran out), the real agent-state registry and the production
``AgentServer._signal_stop``.
"""

from __future__ import annotations

import contextlib
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.persistence import (
    _add_task,
    _get_db,
    _task_tree,
    task_end_ms,
)
from kiss.agents.sorcar.sorcar_agent import _agent_usage
from kiss.core.locked import locked_call
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.server.task_update import TaskUpdateRunner, _ChildStopEvent
from kiss.tests.agents.sorcar.local_model_server import MODEL, serve, tool_call_body
from kiss.tests.conftest import wait_for
from kiss.tests.lock_injection import stop_as_it_takes_its_lock
from kiss.tests.server.conftest import stop_task
from kiss.tests.server.pause import Pause, any_call

#: Longest the child may outlive the Stop click: one in-flight model
#: call to the local endpoint plus the cooperative check after it.
STOP_DEADLINE_S = 15.0


def join_update_threads(timeout: float) -> None:
    """Wait (*timeout* seconds in all) for every task-update thread to end; fail naming any left."""
    deadline = time.monotonic() + timeout
    workers = [t for t in threading.enumerate() if t.name.startswith("task-update-")]
    for worker in workers:
        worker.join(max(0.0, deadline - time.monotonic()))
    alive = [worker.name for worker in workers if worker.is_alive()]
    assert not alive, f"update threads still running after {timeout:g} s: {alive}"


@contextlib.contextmanager
def stopped_on_exit(stop_event: threading.Event) -> Iterator[None]:
    """On leaving the block, however it ends, set *stop_event* and wait for the updates to end.

    Entered inside the model endpoint's ``serve`` block, so a failed
    wait or assertion still stops a child whose scripted reply repeats
    forever, before its endpoint closes and its task is unregistered.
    """
    try:
        yield
    finally:
        stop_event.set()
        join_update_threads(STOP_DEADLINE_S)


def test_stop_on_the_parent_tab_ends_its_running_update(tmp_path: Path) -> None:
    """Stop pressed while the update child runs: the child ends within a bound.

    The parent is left the way the task runner leaves a running task:
    a persisted row, exposed through ``last_task_id``, registered in
    the agent-state registry under its tab with its stop event.
    """
    server = AgentServer()
    events: list[dict[str, Any]] = []
    server.printer.broadcast = events.append  # type: ignore[assignment]
    tab_id = "tab-update-stop"
    parent = ChatSorcarAgent("task-update-stop-parent")
    parent.work_dir = str(tmp_path)
    task_id, chat_id = _add_task(
        "Parent task prompt", chat_id="",
        extra={
            "model": MODEL, "work_dir": str(tmp_path),
            "startTs": int(time.time() * 1000),
        },
    )
    parent.resume_chat_by_id(chat_id)
    with parent._task_id_lock:
        parent._last_task_id = task_id
    stop_event = threading.Event()
    state = agent_state.AgentState(
        task_id, agent=parent, tab_id=tab_id, server_owned=True,
        stop_event=stop_event, is_task_active=True,
    )
    agent_state.register(state)
    # The last scripted body repeats: the child calls ``task_context``
    # on every step until something stops it.
    script = [
        tool_call_body(
            "task_context", {"task_id": task_id}, prompt_tokens=1, completion_tokens=1,
        ),
    ]
    runner = TaskUpdateRunner()
    try:
        with serve(script) as (url, requests), stopped_on_exit(stop_event):
            parent.model_name = MODEL
            parent.model_config = {"base_url": url, "api_key": "local"}
            assert runner.poll(task_id, parent, force=True).running
            # The child is well into its loop before the click.
            assert wait_for(lambda: len(requests) >= 3, STOP_DEADLINE_S), "the child never looped"

            stop_task(server, tab_id)

            assert stop_event.is_set()
            assert [e["type"] for e in events] == ["stop_ack"]
            assert events[0]["accepted"] is True
            assert wait_for(
                lambda: not runner.poll(task_id, parent).running, STOP_DEADLINE_S,
            ), "the stopped update kept running"
            # Its thread has ended: the stopped child calls the model no more.
            join_update_threads(STOP_DEADLINE_S)
            # The stop is the update's quiet end, not a failure the
            # thread dies of: the panel is told the task was stopped.
            upd = runner.poll(task_id, parent)
            assert upd.error == "The task was stopped before this update finished."
            assert upd.text == ""
    finally:
        agent_state.unregister(task_id, state)


def _next_run(state: agent_state.AgentState, parent: ChatSorcarAgent, task_id: str) -> None:
    """Under ``STATE_LOCK``: put *state* and *parent* on the tab's next run, of row *task_id*."""
    agent_state.rekey(state, task_id)
    state.agent = parent
    state.stop_event = threading.Event()
    state.is_task_active = True


@pytest.mark.parametrize(
    ("ending", "agent_reused"),
    [
        ("stop", False), ("stop", True), ("end", False), ("end", True), ("next block", True),
        ("block over", True),
    ],
)
def test_an_update_scheduled_before_the_stop_starts_nothing_after_it(
    tmp_path: Path, ending: str, agent_reused: bool,
) -> None:
    """An update whose thread starts once its task's run is over runs nothing.

    The update's thread looked its task up when it started: a task
    stopped and released by then had no stop event left to observe (and
    no state, once the tab's next run had re-keyed it), so the child ran
    unbound and called the model for a stopped task, on the usage of
    whatever its agent ran by then.  The thread is held at its entry
    while the production Stop and ``_release_run_state`` end
    the task; with *agent_reused* the tab's next run then takes the
    state and the agent over.  A task that ends by itself (*ending*
    ``end``) or goes on under its next block's row (``next block``)
    sets no stop event: the thread tells from the registry that the
    run it was started for is over, before it reads the agent.  A block
    that is over while the prompt goes on (``block over``) keeps its
    state, event and agent until the next block has its row: the
    thread tells from the end on the block's row.
    """
    server = AgentServer()
    tab_id = f"tab-update-late-{ending}-{agent_reused}"
    parent = ChatSorcarAgent("task-update-late-parent")
    parent.work_dir = str(tmp_path)
    extra = {"model": MODEL, "work_dir": str(tmp_path), "startTs": int(time.time() * 1000)}
    task_id, chat_id = _add_task("Parent task prompt", chat_id="", extra=dict(extra))
    parent.resume_chat_by_id(chat_id)
    with parent._task_id_lock:
        parent._last_task_id = task_id
    stop_event = threading.Event()
    state = agent_state.AgentState(
        task_id, agent=parent, tab_id=tab_id, server_owned=True,
        stop_event=stop_event, is_task_active=True,
    )
    agent_state.register(state)
    script = [
        tool_call_body(
            "task_context", {"task_id": task_id}, prompt_tokens=1, completion_tokens=1,
        ),
    ]
    runner = TaskUpdateRunner()
    try:
        with (
            serve(script) as (url, requests),
            stopped_on_exit(stop_event),
            Pause(TaskUpdateRunner._run.__code__, any_call) as gate,
        ):
            parent.model_name = MODEL
            parent.model_config = {"base_url": url, "api_key": "local"}
            assert runner.poll(task_id, parent, force=True).running
            assert gate.paused.wait(STOP_DEADLINE_S), "the update's thread never started"

            next_id, _ = _add_task("Next task prompt", chat_id=chat_id, extra=dict(extra))
            if ending == "block over":
                # The block's final save: its row has an end, its state is still the tab's.
                db = _get_db()
                db.execute(
                    "UPDATE task_history SET end_ts = CAST(strftime('%s', 'now') AS INTEGER) * 1000"
                    " WHERE id = ?",
                    (task_id,),
                )
                db.commit()
                assert task_end_ms(task_id) and state.running()
                assert state.stop_event is stop_event
            elif ending == "next block":
                locked_call(agent_state.STATE_LOCK, agent_state.rekey, state, next_id)
                assert state.stop_event is stop_event
            else:
                if ending == "stop":
                    stop_task(server, tab_id)
                locked_call(
                    agent_state.STATE_LOCK, server._release_run_state, state, {}, tab_id, "", "",
                )
                assert state.stop_event is None
                if agent_reused:
                    locked_call(agent_state.STATE_LOCK, _next_run, state, parent, next_id)
            assert stop_event.is_set() == (ending == "stop")
            usage = _agent_usage(parent)
            gate.release()

            assert wait_for(
                lambda: bool(requests) or not runner.poll(task_id, parent).running,
                STOP_DEADLINE_S,
            ), "the update of a task whose run is over never ended"
            assert not gate.expired, "the update's thread was held past the window"
            # Nor does a poll that finds the task's run over start one.
            late = runner.poll(task_id, parent, force=True)
            assert not late.running
            assert list(requests) == [], "the update of a task whose run is over called the model"
            assert late.error == "The task was stopped before this update finished."
            assert (late.text, late.cost) == ("", 0.0)
            assert _task_tree(task_id) == [task_id], "the update made a child of the stopped task"
            assert _agent_usage(parent) == usage
            if agent_reused:
                assert state.stop_event is not None and not state.stop_event.is_set()
    finally:
        agent_state.unregister(state.task_id, state)


def _wait_under_profile(
    event: threading.Event, profile: Any, raised: list[BaseException],
) -> None:
    """Thread body: wait for *event* under the profile hook, noting what the wait raises."""
    sys.setprofile(profile)
    try:
        event.wait(30)
    except BaseException as exc:  # noqa: BLE001 — the injected Stop is expected
        raised.append(exc)
    finally:
        sys.setprofile(None)


def test_a_stop_as_the_childs_wait_takes_its_lock_leaves_the_event_settable() -> None:
    """The forced Stop landing where a slice of the child's wait has taken its lock leaves it free.

    The update's thread waits on its stop event in slices of
    ``Event.wait``, which enters a ``threading.Condition``: the Stop
    raised as its ``__enter__`` returns left the lock held (gh-74174),
    and the Stop click on the child's tab, which sets that event from a
    command handler, blocked on it for good.
    """
    event = _ChildStopEvent(threading.Event())
    raised: list[BaseException] = []
    profile = stop_as_it_takes_its_lock(threading.Event.wait, _ChildStopEvent.wait)
    waiter = threading.Thread(
        target=_wait_under_profile, args=(event, profile, raised), daemon=True,
    )
    waiter.start()
    waiter.join(20)
    assert not waiter.is_alive()
    assert [type(exc) for exc in raised] == [KeyboardInterrupt]
    setter = threading.Thread(target=event.set, daemon=True)
    setter.start()
    setter.join(5)
    assert not setter.is_alive(), "the Stop left the child's stop event locked"
