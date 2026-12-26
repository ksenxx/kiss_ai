# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The exit's event drain leaves the journal alone where no thread watches it (T212-50, review).

Where the exiting process can start no thread, the drain runs on the exiting thread itself and
keeps the exit's stall bound in its wait for the writer.  With nothing queued it went on to
replay the journal of events that an earlier write had failed, and the replay waits for the
database's locks without that bound: behind a thread that holds the write lock for good, the
interpreter never exited.  The journal is durable, so the exit leaves it for the next start.

Real child interpreters, a real database and a journal written by the product's own function.
"""

import json
import sys
from pathlib import Path

import pytest

from kiss.core.processes import run_process_group
from kiss.tests.conftest import source_pinned_env, thread_start_can_be_starved

# Journal one event, as a write that failed leaves it, and exit behind a thread that holds the
# database's write lock for good, where no thread can be started.  Exit hooks run last in,
# first out: the one registered before ``persistence`` is imported runs after the drain, the
# one registered after it before.
_JOURNALLED_AND_STARVED = """\
import atexit, json, resource, threading, time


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
event = json.dumps({"type": "text_delta", "content": "journalled"})
assert th._journal_failed_events([(task_id, event, time.time(), th._current_db_path())], 4) == []
atexit.register(leave_no_thread_to_start)
held = threading.Event()
threading.Thread(target=hold_the_write_lock, args=(held,), daemon=True).start()
assert held.wait(60), "the write lock was never taken"
print(json.dumps({"task": task_id}))
"""

# The next start: a flush replays what the journal holds, and the task's events are printed.
_NEXT_START = """\
import json, sys

from kiss.agents.sorcar import persistence as th

th._flush_chat_events()
loaded = th._load_chat_events_by_task_id(sys.argv[1])
print(json.dumps([event.get("content") for event in loaded["events"]]))
"""


def test_an_exit_that_can_start_no_thread_leaves_the_journal_for_the_next_start(
    tmp_path: Path,
) -> None:
    """Before the fix the child never exited: ``run_process_group`` killed it at its timeout."""
    if not thread_start_can_be_starved():
        pytest.skip("this host starts a thread whatever RLIMIT_NPROC says")
    env = source_pinned_env(KISS_HOME=str(tmp_path / "home"))
    exiting = tmp_path / "exiting.py"
    exiting.write_text(_JOURNALLED_AND_STARVED)
    child = run_process_group([sys.executable, str(exiting)], timeout=60, env=env)
    assert child.returncode == 0, child.stdout + child.stderr
    task, starts = (json.loads(line) for line in child.stdout.splitlines())
    assert starts == {"thread_starts": False}  # the drain ran on the exiting thread
    following = tmp_path / "following.py"
    following.write_text(_NEXT_START)
    after = run_process_group([sys.executable, str(following), task["task"]], timeout=120, env=env)
    assert after.returncode == 0, after.stdout + after.stderr
    assert json.loads(after.stdout) == ["journalled"]
