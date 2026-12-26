# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A Stop reaches a task thread waiting for ``WebUseTool._profile_lock``.

``_launch_browser`` takes ``<profile>.lock`` on the task thread.  An
unbounded ``exclusive_file_lock`` sits in one kernel ``flock(LOCK_EX)``
call, which neither the cooperative stop nor the daemon's forced Stop
(``PyThreadState_SetAsyncExc``) can interrupt: a Stop injected while
another kiss process held the lock landed only when that holder let go
(audit 10-17, F1).  With ``timeout=_PROFILE_LOCK_TIMEOUT_SECS`` the wait
polls the non-blocking lock in Python, where the injection lands within
one poll interval.

Both tests use a real second OS process holding the real lock file
until the test releases it, and act once the waiter's stack shows it
polling that lock; no mocks, patches or fakes.
"""

from __future__ import annotations

import functools
import threading
import time
from pathlib import Path

from kiss.agents.sorcar.web_use_tool import WebUseTool
from kiss.core.file_lock import lock_exclusive
from kiss.core.tool_interrupt import inject_async_exception
from kiss.tests.agents.sorcar.test_audit1019_f4_interruptible_locks import (
    flock_held_by_child,
    probing,
    waits_in,
)
from kiss.tests.conftest import posix_only, wait_for

pytestmark = posix_only("fcntl.flock and PyThreadState_SetAsyncExc on a thread")


def _wait_for_lock(tool: WebUseTool, result: dict[str, float | str]) -> None:
    """Enter ``tool._profile_lock()``; record when and how the wait ended."""
    try:
        with tool._profile_lock():
            result["outcome"] = "acquired"
    except KeyboardInterrupt:
        result["outcome"] = "interrupted"
    result["ended"] = time.monotonic()


def _waiter_polling(lock_path: Path, result: dict[str, float | str]) -> threading.Thread:
    """Start a thread waiting for the profile lock; return once it polls *lock_path*."""
    tool = WebUseTool(user_data_dir=str(lock_path.with_suffix("")), headless=True)
    waiter = threading.Thread(target=_wait_for_lock, args=(tool, result), daemon=True)
    waiter.start()
    polling = functools.partial(
        waits_in, waiter, lock_exclusive.__code__, functools.partial(probing, lock_path),
    )
    assert wait_for(polling, 30), f"the waiter never polled the held lock: {result}"
    return waiter


def test_stop_lands_while_other_process_holds_profile_lock(tmp_path) -> None:
    """An injected Stop interrupts the wait while the holder still holds the lock."""
    lock_path = tmp_path / "browser_profile.lock"
    result: dict[str, float | str] = {}
    with flock_held_by_child(lock_path):
        waiter = _waiter_polling(lock_path, result)
        injected = time.monotonic()
        assert waiter.ident is not None
        assert inject_async_exception(waiter.ident, KeyboardInterrupt) == 1
        waiter.join(timeout=3.0)
        assert not waiter.is_alive(), "Stop did not reach the thread waiting for the lock"
    assert result["outcome"] == "interrupted"
    assert float(result["ended"]) - injected < 2.0, result


def test_waiter_gets_profile_lock_once_holder_releases(tmp_path) -> None:
    """The bounded wait still admits the waiter after a legitimate hold."""
    lock_path = tmp_path / "browser_profile.lock"
    result: dict[str, float | str] = {}
    with flock_held_by_child(lock_path) as release:
        waiter = _waiter_polling(lock_path, result)
        assert "outcome" not in result
        released = time.monotonic()
        release()
        waiter.join(timeout=10)
    assert not waiter.is_alive()
    assert result["outcome"] == "acquired"
    assert float(result["ended"]) - released < 5.0, result
