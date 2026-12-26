# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test for a user-answer race condition in the daemon.

Two concurrent ``userAnswer`` commands on one tab used to drain and fill
its ``maxsize=1`` answer queue outside ``_state_lock``: both could see
it empty and both ``put``, the second blocking its handler thread
forever.  ``_cmd_user_answer`` now resolves the owner and delivers the
answer (drain, then ``put_nowait``) in one critical section.  The test
holds the first delivery inside that section (a :class:`Pause` at the
drain, nothing replaced) until the second answer asks for the lock, and
logs whether each delivery ran holding ``STATE_LOCK``.
"""

from __future__ import annotations

import queue
import threading
from functools import partial
from typing import Any

from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.server.pause import CallSeen, Pause, Pauses, on_thread


def _answer(server: AgentServer, cmd: dict[str, Any], errors: list[BaseException]) -> None:
    """Run ``_cmd_user_answer(cmd)``, recording what it raised."""
    try:
        server._cmd_user_answer(cmd)
    except BaseException as exc:  # noqa: BLE001 - reported by the test
        errors.append(exc)


def _logs_delivery(
    deliveries: list[tuple[threading.Thread, bool]], state_lock: Any, _locals: dict[str, Any]
) -> bool:
    """Log who delivers, and whether it holds *state_lock*; let it go on."""
    deliveries.append((threading.current_thread(), state_lock._is_owned()))
    return False


def test_concurrent_user_answers_are_delivered_one_at_a_time() -> None:
    """The second answer waits for the first delivery, then replaces it; nobody blocks."""
    server = AgentServer()
    tab_id = "race-uans"
    state = agent_state.AgentState(
        "task-for-race-uans", tab_id=tab_id, server_owned=True, is_task_active=True,
    )
    q: queue.Queue[str] = queue.Queue(maxsize=1)
    state.user_answer_queue = q
    agent_state.register(state)
    errors: list[BaseException] = []
    first = threading.Thread(
        target=_answer, args=(server, {"tabId": tab_id, "answer": "A"}, errors), daemon=True,
    )
    second = threading.Thread(
        target=_answer, args=(server, {"tabId": tab_id, "answer": "B"}, errors), daemon=True,
    )
    started: list[threading.Thread] = []
    deliveries: list[tuple[threading.Thread, bool]] = []
    hold = Pause(agent_state.drain_queue.__code__, partial(on_thread, first))
    lock = agent_state.STATE_LOCK
    try:
        with Pauses(
            hold,
            Pause(
                AgentServer._deliver_user_answer.__code__,
                partial(_logs_delivery, deliveries, lock),
            ),
        ):
            first.start()
            started.append(first)
            assert hold.paused.wait(10), "the first answer never reached its delivery"
            # The first thread already took the lock: only the second asks now.
            with CallSeen(AgentServer._warm.__code__, type(lock).__enter__, lock) as asking:
                second.start()
                started.append(second)
                assert asking.seen.wait(10), "the second answer never asked for the lock"
            hold.release()
            for thread in started:
                thread.join(10)
        assert not hold.expired
        assert not first.is_alive() and not second.is_alive(), "an answer handler wedged"
        assert errors == []
        assert deliveries == [(first, True), (second, True)]
        assert q.get_nowait() == "B"
        assert q.empty()
    finally:
        try:
            hold.release()
            for thread in started:
                thread.join(10)
        finally:
            agent_state.unregister(state.task_id, state)
