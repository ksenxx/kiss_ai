# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here


"""Server-only tests extracted from ``kiss.tests.webapp.test_history_running_spinner``.

Moved here because their full dependency closure touches only
kiss.core, kiss.agents.sorcar and kiss.server (task: relocate
core+sorcar+server-only test methods to tests/server).
"""


from __future__ import annotations

import shutil
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import persistence as th
from kiss.server import agent_state
from kiss.server.server import AgentServer
from kiss.tests.persistence_helpers import close_db


@contextmanager
def _running_task(
    title: str, result: str = "",
) -> Iterator[tuple[AgentServer, str, threading.Event, threading.Thread]]:
    """Persist one task whose registered worker thread is alive.

    Yields ``(server, task_id, stop, worker)`` against a private history
    database: an :class:`agent_state.AgentState` keyed by the persisted
    row id, whose ``task_thread`` blocks on *stop*, is registered, so the
    real :meth:`AgentServer._get_running_task_ids` flags the row as
    running.  On exit the worker is released and joined, and the
    registry, the database connection and ``_DB_PATH`` are restored.
    """
    tmp = tempfile.mkdtemp(prefix="kiss-history-running-test-")
    orig_db_path = th._DB_PATH  # type: ignore[attr-defined]
    close_db()
    th._DB_PATH = Path(tmp) / "history.db"  # type: ignore[attr-defined]
    stop = threading.Event()
    worker = threading.Thread(
        target=stop.wait, name="kiss-test-fake-worker", daemon=True,
    )
    try:
        server = AgentServer()
        server.work_dir = tmp
        task_id, _ = th._add_task(title)
        if result:
            th._save_task_result(result=result, task_id=task_id)
        state = agent_state.AgentState(
            str(task_id), tab_id="__test_running_tab__", server_owned=True,
        )
        worker.start()
        state.task_thread = worker
        agent_state.register(state)
        yield server, str(task_id), stop, worker
    finally:
        stop.set()
        if worker.ident is not None:
            worker.join(timeout=10.0)
        agent_state.agent_states.clear()
        close_db()
        th._DB_PATH = orig_db_path  # type: ignore[attr-defined]
        shutil.rmtree(tmp, ignore_errors=True)
    assert not worker.is_alive(), "test worker must have stopped"


def _history_event_from_real_backend(*, result: str = "") -> dict[str, Any]:
    """Persist one running task and return the real ``getHistory`` broadcast.

    The row is titled ``"running task from real backend"`` and is flagged
    running by an alive registered worker (see :func:`_running_task`),
    proving the backend → ``is_running`` plumbing against a real DB row
    instead of fabricating ``is_running`` in the browser-side test.
    """
    with _running_task("running task from real backend", result) as (server, _, _, _):
        events: list[dict[str, Any]] = []
        lock = threading.Lock()
        orig_broadcast = server.printer.broadcast

        def capture(event: dict[str, Any]) -> None:
            with lock:
                events.append(dict(event))
            orig_broadcast(event)

        server.printer.broadcast = capture  # type: ignore[assignment]
        server._handle_command({"type": "getHistory"})
        with lock:
            history = [e for e in events if e.get("type") == "history"]
    assert history, "getHistory did not broadcast a history event"
    return dict(history[-1])


def test_backend_marks_alive_thread_as_running() -> None:
    """Backend ``_get_running_task_ids`` flags a task whose worker
    thread is alive, and ``_get_history`` surfaces ``is_running=True``
    on its row."""
    with _running_task("alive thread task") as (server, task_id, stop, worker):
        running = server._get_running_task_ids()
        assert task_id in running, (
            f"backend must flag alive-thread row {task_id} as running; "
            f"got: {running}"
        )

        stop.set()
        worker.join(timeout=10.0)
        assert not worker.is_alive(), "test worker must have stopped"
        running_after = server._get_running_task_ids()
        assert task_id not in running_after, (
            f"backend must drop row {task_id} once its thread dies; "
            f"got: {running_after}"
        )


def test_backend_overrides_failed_sentinel_for_running_task() -> None:
    """A row whose persisted result is ``"Agent Failed Abruptly"`` but
    whose worker thread is still alive must broadcast as
    ``is_running=True, failed=False``.

    This is the "crash-then-resume" path: the previous run left a
    failure sentinel in ``task_history.result``, but the agent has
    been reattached and is now actively running.  The History row
    must show the spinner, NOT the red cross.
    """
    event = _history_event_from_real_backend(result="Agent Failed Abruptly")
    sessions = event["sessions"]
    row = next(
        s for s in sessions
        if s["title"] == "running task from real backend"
    )
    assert row["is_running"] is True, (
        "alive-thread row must broadcast is_running=True even when the "
        "persisted result is a failed sentinel; got: "
        f"{row}"
    )
    assert row["failed"] is False, (
        "alive-thread row must NOT broadcast failed=True; got: "
        f"{row}"
    )
