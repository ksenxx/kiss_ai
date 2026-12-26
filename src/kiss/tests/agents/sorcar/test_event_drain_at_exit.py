# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The exit's event drain ends, and writes what can be written (T212-50).

``persistence._drain_events_at_exit`` waited for the writer thread for as
long as events were queued: behind a writer that wrote no more, the
interpreter never exited.  Real child interpreters, real database.
"""

import contextlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from kiss.agents.sorcar import db_files
from kiss.core.processes import run_process_group
from kiss.tests.conftest import source_pinned_env, thread_start_can_be_starved

_EVENTS = 300

# Queue events for one task and exit without flushing them: the exit's drain is
# all that is left to write them.  Exit hooks run last in, first out, so the one
# registered before ``persistence`` is imported runs after the drain, and the
# one registered after it runs before the drain.
#   stuck:   a thread holds the database's write lock for good, so the writer
#            writes no more.
#   starved: the process can start no thread from the drain on.
_QUEUE_AND_EXIT = """\
import atexit, json, sys, threading


def report_whether_a_thread_starts():
    try:
        threading.Thread(target=int, daemon=True).start()
    except RuntimeError:
        print(json.dumps({"thread_starts": False}))
    else:
        print(json.dumps({"thread_starts": True}))


atexit.register(report_whether_a_thread_starts)
from kiss.agents.sorcar import persistence as th


def leave_no_thread_to_start():
    import resource  # POSIX only, as is the mode that calls this

    resource.setrlimit(resource.RLIMIT_NPROC, (1, resource.getrlimit(resource.RLIMIT_NPROC)[1]))


def hold_the_write_lock(held):
    with th._rw_lock.write_lock():
        held.set()
        threading.Event().wait()


mode, task_id = sys.argv[1], th._add_task("exiting", "")[0]
if mode == "starved":
    atexit.register(leave_no_thread_to_start)
if mode == "stuck":
    th._EXIT_DRAIN_STALL_S = 1.0
    held = threading.Event()
    threading.Thread(target=hold_the_write_lock, args=(held,), daemon=True).start()
    assert held.wait(60), "the write lock was never taken"
for n in range(int(sys.argv[2])):
    th._queue_chat_event({"type": "text_delta", "content": str(n)}, task_id=task_id)
print(json.dumps({"db": th._current_db_path(), "task": task_id}))
"""


def _exit_with_queued_events(
    tmp_path: Path, mode: str
) -> tuple[subprocess.CompletedProcess[str], bool, list[str]]:
    """Run the scenario to its exit.

    Returns:
        The ended child, whether it could start a thread after its drain,
        and the contents of the task's events in the events file of its
        database, in order.
    """
    script = tmp_path / "scenario.py"
    script.write_text(_QUEUE_AND_EXIT)
    child = run_process_group(
        [sys.executable, str(script), mode, str(_EVENTS)],
        timeout=120,
        env=source_pinned_env(KISS_HOME=str(tmp_path / "home")),
    )
    assert child.returncode == 0, child.stdout + child.stderr
    queued, after_the_drain = (json.loads(line) for line in child.stdout.splitlines())
    with contextlib.closing(sqlite3.connect(db_files.events_db_path(queued["db"]))) as db:
        rows = db.execute(
            "SELECT event_json FROM events WHERE task_id = ? ORDER BY seq", (queued["task"],)
        ).fetchall()
    return child, after_the_drain["thread_starts"], [json.loads(row[0])["content"] for row in rows]


@pytest.mark.parametrize("mode", ["threaded", "starved"])
def test_the_exit_writes_the_queued_events(tmp_path: Path, mode: str) -> None:
    """With a thread for the drain, and inline where the process can start none."""
    if mode == "starved" and not thread_start_can_be_starved():
        pytest.skip("this host starts a thread whatever RLIMIT_NPROC says")
    _child, thread_starts, written = _exit_with_queued_events(tmp_path, mode)
    assert thread_starts == (mode == "threaded")
    assert written == [str(n) for n in range(_EVENTS)]


def test_an_exit_behind_a_writer_that_writes_no_more_ends(tmp_path: Path) -> None:
    """Before the fix the child never exited: ``run_process_group`` killed it at its timeout."""
    child, _thread_starts, written = _exit_with_queued_events(tmp_path, "stuck")
    assert written == []
    assert f"exiting with {_EVENTS} event(s) unwritten" in child.stderr, child.stderr
