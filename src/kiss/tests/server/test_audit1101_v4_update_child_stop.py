# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end: Stop on a task-update child's nested tab stops ONLY the child.

The Task Info line's update is a ``/ask`` child
(:func:`kiss.server.task_update.run_task_update_sea`) run on its own
thread.  The child's thread used to be bound to the parent task's very
own stop event, so the registry state the printer bridge created for
the child carried that same object: a Stop on the child's nested tab
(``AgentServer._signal_stop`` resolves the viewer tab to the child's
state and sets its event) cancelled the parent task too.  A
``run_parallel`` child has an event of its own
(``test_subagent_only_stop_and_inject.py``); so has the update child
now, observing the parent's event one way only.

Real pieces throughout: a ``TaskUpdateRunner`` running the production
child under the server's printer (which registers the child's state
and streams its model calls) against a local OpenAI-compatible endpoint
whose streamed reply is always one more ``task_context`` call, the real
agent-state registry, the real subscriber mapping and the production
``AgentServer._signal_stop``.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.persistence import _add_task
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.server.task_update import TaskUpdateRunner
from kiss.tests.agents.sorcar.local_model_server import (
    MODEL,
    StreamingHandler,
    serve,
    tool_call_body,
)
from kiss.tests.conftest import wait_for
from kiss.tests.server.conftest import stop_task

#: Longest the child may outlive the Stop click: one in-flight model
#: call to the local endpoint plus the cooperative check after it.
STOP_DEADLINE_S = 15.0


@contextmanager
def _serve_forever_task_context(
    task_id: str, parent_stop: threading.Event, runner: TaskUpdateRunner,
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Serve a local model whose every reply calls ``task_context`` for *task_id*.

    The child calls the tool on every step until something stops it;
    the yielded list fills with one entry per request served.  On the
    way out (a failed assertion included) the parent's Stop is set and
    the update run is waited for before the endpoint goes away, so no
    update outlives the test.
    """
    body = tool_call_body("task_context", {"task_id": task_id}, prompt_tokens=1)
    with serve([body], StreamingHandler) as (url, requests):
        try:
            yield url, requests
        finally:
            parent_stop.set()
            assert wait_for(lambda: not _running(runner, task_id), STOP_DEADLINE_S), (
                "the update run outlived the test"
            )


def _running(runner: TaskUpdateRunner, task_id: str) -> bool:
    """Return whether *task_id*'s update run is in flight (a read that starts none)."""
    upd = runner.kept(task_id)
    return upd is not None and upd.running


def _in_child_wait(thread: threading.Thread, event: threading.Event) -> bool:
    """Return whether *thread* is blocked inside ``wait`` of the child's stop *event*.

    The frame looked for is the base ``threading.Event.wait`` of *event*
    (a slice of its own wait), entered only after the outer wait checked
    the flags, not the outer ``wait`` that may not have checked yet.
    """
    frame = sys._current_frames().get(thread.ident or 0)
    while frame is not None:
        if frame.f_code is threading.Event.wait.__code__ and frame.f_locals.get("self") is event:
            return True
        frame = frame.f_back
    return False


def _child_state_of(task_id: str) -> agent_state.AgentState | None:
    """Return the registered active update child of task *task_id*, if any."""
    with agent_state.STATE_LOCK:
        children = [
            s for s in agent_state.agent_states.values()
            if s.parent_task_id == task_id and s.is_task_active
        ]
    return children[0] if children else None


def _running_parent(
    tmp_path: Path, tab_id: str, server: AgentServer,
) -> tuple[ChatSorcarAgent, str, threading.Event, agent_state.AgentState]:
    """Leave a parent the way the task runner leaves a running task.

    A persisted row exposed through ``last_task_id``, the server's
    printer (the child runs under it, as in the daemon) and a
    registration in the agent-state registry under *tab_id* with a
    stop event of its own.

    Returns:
        ``(parent, task_id, parent_stop, state)``; the caller
        unregisters *state*.
    """
    parent = ChatSorcarAgent("task-update-child-stop-parent")
    parent.work_dir = str(tmp_path)
    parent.printer = server.printer
    parent._tab_id = tab_id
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
    parent_stop = threading.Event()
    state = agent_state.AgentState(
        task_id, agent=parent, tab_id=tab_id, server_owned=True,
        stop_event=parent_stop, is_task_active=True,
    )
    agent_state.register(state)
    return parent, task_id, parent_stop, state


@pytest.mark.usefixtures("history_db")
def test_stop_on_the_update_childs_tab_leaves_the_parent_running(tmp_path: Path) -> None:
    """Stop pressed on the child's nested tab: the child ends, the parent's event stays clear."""
    server = AgentServer()
    events: list[dict[str, Any]] = []
    server.printer.broadcast = events.append  # type: ignore[assignment]
    tab_id = "tab-update-child-stop"
    parent, task_id, parent_stop, state = _running_parent(tmp_path, tab_id, server)
    runner = TaskUpdateRunner()
    try:
        with _serve_forever_task_context(task_id, parent_stop, runner) as (url, requests):
            parent.model_name = MODEL
            parent.model_config = {"base_url": url, "api_key": "local"}
            assert runner.poll(task_id, parent, force=True).running
            # The child is registered and well into its loop before the click.
            assert wait_for(lambda: len(requests) >= 3, STOP_DEADLINE_S)
            assert wait_for(lambda: _child_state_of(task_id) is not None, STOP_DEADLINE_S)
            child = _child_state_of(task_id)
            assert child is not None
            assert child.stop_event is not None
            # A frontend tab viewing the child's transcript, as the
            # server subscribes it when the nested tab opens.
            viewer = f"{tab_id}__sub_{child.task_id}"
            server.printer.subscribe_tab(child.task_id, viewer)

            stop_task(server, viewer)

            acks = [e for e in events if e["type"] == "stop_ack"]
            assert [(a["tabId"], a["accepted"]) for a in acks] == [(viewer, True)]
            assert not parent_stop.is_set(), "stopping the child cancelled the parent"
            assert child.stop_event is not parent_stop, "the child must own its stop event"
            assert wait_for(lambda: not _running(runner, task_id), STOP_DEADLINE_S)
            served = len(requests)
            upd = runner.kept(task_id)
            assert upd is not None
            assert upd.error == "The task was stopped before this update finished."
            assert upd.text == ""
            # The parent is untouched: still registered, active, not stopped.
            assert not parent_stop.is_set()
            assert agent_state.get(task_id) is state
            assert state.is_task_active
            # The child's state is gone with its run.
            assert _child_state_of(task_id) is None
        # The server's teardown joined every handler it accepted: none
        # recorded a request after the run ended.
        assert len(requests) == served, "the stopped child kept calling the model"
    finally:
        agent_state.unregister(task_id, state)


@pytest.mark.usefixtures("history_db")
def test_stop_on_the_parent_tab_still_reaches_the_update_child(tmp_path: Path) -> None:
    """The child's own event observes the parent's: a parent Stop still ends the child.

    Complements the test above (and ``test_task_update_stop.py``):
    giving the child an event of its own must not break the one-way
    inheritance, including for a child that is blocked in a wait on its
    event rather than polling ``is_set``.
    """
    server = AgentServer()
    events: list[dict[str, Any]] = []
    server.printer.broadcast = events.append  # type: ignore[assignment]
    tab_id = "tab-update-parent-stop"
    parent, task_id, parent_stop, state = _running_parent(tmp_path, tab_id, server)
    runner = TaskUpdateRunner()
    try:
        with _serve_forever_task_context(task_id, parent_stop, runner) as (url, requests):
            parent.model_name = MODEL
            parent.model_config = {"base_url": url, "api_key": "local"}
            assert runner.poll(task_id, parent, force=True).running
            assert wait_for(lambda: len(requests) >= 3, STOP_DEADLINE_S)
            assert wait_for(lambda: _child_state_of(task_id) is not None, STOP_DEADLINE_S)
            child = _child_state_of(task_id)
            assert child is not None and child.stop_event is not None
            child_event = child.stop_event
            # A blocking wait on the child's event (the way a model
            # adapter or a shell tool waits) returns once the PARENT's
            # event is set, within its timeout.
            waiter_result: list[bool] = []
            waiter = threading.Thread(
                target=lambda: waiter_result.append(child_event.wait(STOP_DEADLINE_S)),
                daemon=True,
            )
            waiter.start()
            try:
                assert not child_event.wait(0.2)
                # The Stop arrives while the waiter is blocked in the event's wait.
                assert wait_for(lambda: _in_child_wait(waiter, child_event), STOP_DEADLINE_S)

                stop_task(server, tab_id)

                assert parent_stop.is_set()
                assert child_event.is_set()
            finally:
                # Joined on a failure too: the waiter must not outlive the test.
                parent_stop.set()
                waiter.join(timeout=STOP_DEADLINE_S)
            assert not waiter.is_alive()
            assert waiter_result == [True]
            assert wait_for(lambda: not _running(runner, task_id), STOP_DEADLINE_S)
            served = len(requests)
            upd = runner.kept(task_id)
            assert upd is not None
            assert upd.error == "The task was stopped before this update finished."
            acks = [e for e in events if e["type"] == "stop_ack"]
            assert [(a["tabId"], a["accepted"]) for a in acks] == [(tab_id, True)]
        # The server's teardown joined every handler it accepted: none
        # recorded a request after the run ended.
        assert len(requests) == served, "the stopped child kept calling the model"
    finally:
        agent_state.unregister(task_id, state)
