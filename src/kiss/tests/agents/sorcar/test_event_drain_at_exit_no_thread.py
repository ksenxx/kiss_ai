# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The exit's event drain ends where the process can start no thread, too (T212-50, rest).

Where the exiting process cannot start the drain's thread (its thread limit is reached), the
drain runs on the exiting thread itself.  It waited there without a bound: behind a writer
that wrote no more, the interpreter never exited.  ``test_event_drain_at_exit`` has each of
the two conditions alone.  A real child interpreter, a real database.
"""

import json
import sys
from pathlib import Path

import pytest

from kiss.core.processes import run_process_group
from kiss.tests.conftest import source_pinned_env, thread_start_can_be_starved

_EVENTS = 300

# Queue events behind a thread that holds the database's write lock for good, and exit where
# no thread can be started.  Exit hooks run last in, first out: the one registered before
# ``persistence`` is imported runs after the drain, the one registered after it before.
_STUCK_AND_STARVED = """\
import atexit, json, resource, sys, threading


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
    resource.setrlimit(resource.RLIMIT_NPROC, (1, resource.getrlimit(resource.RLIMIT_NPROC)[1]))


def hold_the_write_lock(held):
    with th._rw_lock.write_lock():
        held.set()
        threading.Event().wait()


task_id = th._add_task("exiting", "")[0]
atexit.register(leave_no_thread_to_start)
th._EXIT_DRAIN_STALL_S = 1.0
held = threading.Event()
threading.Thread(target=hold_the_write_lock, args=(held,), daemon=True).start()
assert held.wait(60), "the write lock was never taken"
for n in range(int(sys.argv[1])):
    th._queue_chat_event({"type": "text_delta", "content": str(n)}, task_id=task_id)
"""


def test_an_exit_that_can_start_no_thread_ends_behind_a_writer_that_writes_no_more(
    tmp_path: Path,
) -> None:
    """Before the fix the child never exited: ``run_process_group`` killed it at its timeout."""
    if not thread_start_can_be_starved():
        pytest.skip("this host starts a thread whatever RLIMIT_NPROC says")
    script = tmp_path / "scenario.py"
    script.write_text(_STUCK_AND_STARVED)
    child = run_process_group(
        [sys.executable, str(script), str(_EVENTS)],
        timeout=120,
        env=source_pinned_env(KISS_HOME=str(tmp_path / "home")),
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert json.loads(child.stdout) == {"thread_starts": False}  # the drain ran on this thread
    assert f"exiting with {_EVENTS} event(s) unwritten" in child.stderr, child.stderr
