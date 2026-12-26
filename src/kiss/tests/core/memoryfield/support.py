# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Helpers shared by the MemoryField tests."""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

from kiss.core.memoryfield.index import hashed_embedding
from kiss.core.memoryfield.pages import MemoryDir
from kiss.core.memoryfield.tools import MemoryTools


def make_tools(root: Path) -> MemoryTools:
    """Return memory tools on *root* that embed offline, with the hashed embedder."""
    return MemoryTools(root, embed=hashed_embedding)


def set_stamp(memory: MemoryDir, name: str, key: str, value: str) -> None:
    """Rewrite frontmatter line *key* of page *name* by hand, as an editor would.

    That line alone: every other byte stays, the line endings too (Windows would
    write each of them as CRLF).
    """
    path = memory.page_path(name)
    text = path.read_text(encoding="utf-8")
    start = text.index(f"{key}:")
    path.write_text(text[:start] + f"{key}: {value!r}" + text[text.index("\n", start):],
                    encoding="utf-8", newline="\n")


@contextlib.contextmanager
def profiled(hook: Callable[[FrameType, str, Any], object]) -> Iterator[None]:
    """Install the profile hook *hook* on this thread for the block, then the one it replaced."""
    previous = sys.getprofile()
    sys.setprofile(hook)
    try:
        yield
    finally:
        sys.setprofile(previous)


class CallCount:
    """Profile hook: counts the calls of *code* made while it is installed."""

    def __init__(self, code: CodeType) -> None:
        self.code = code
        self.count = 0

    def __call__(self, frame: FrameType, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is self.code:
            self.count += 1


class Worker(threading.Thread):
    """A started daemon thread that keeps what ``target(*args)`` returned or raised.

    Unlike a ``ThreadPoolExecutor`` block, nothing waits on it without a bound: a
    stuck call fails the test in :meth:`result` and the thread dies with the process.
    """

    def __init__(self, target: Callable[..., Any], *args: Any) -> None:
        super().__init__(daemon=True)
        self._call = target
        self._args = args
        self.value: Any = None
        self.error: BaseException | None = None
        self.start()

    def run(self) -> None:
        """Run the call, keeping its return value or its exception."""
        try:
            self.value = self._call(*self._args)
        except BaseException as error:  # noqa: BLE001 - re-raised on the test's thread
            self.error = error

    def result(self, timeout: float) -> Any:
        """Return what the call returned within *timeout* seconds, or raise what it raised.

        Raises:
            AssertionError: If the call is still running after *timeout* seconds.
        """
        self.join(timeout)
        assert not self.is_alive(), f"{self._call.__qualname__} still runs after {timeout} s"
        if self.error is not None:
            raise self.error
        return self.value


def assert_not_waited_on(caller: threading.Thread, pipe: Path) -> None:
    """Assert that the started *caller* ends on its own, never waiting on the named pipe *pipe*.

    A caller still running after 30 s is given ends of file on *pipe* for up to 10 s,
    which end any wait of it there, so a failing test leaves no thread behind.
    """
    caller.join(30)
    waited = caller.is_alive()
    cleanup_ends = time.monotonic() + 10
    while caller.is_alive() and time.monotonic() < cleanup_ends:
        with contextlib.suppress(OSError):  # ENXIO: nobody waits on the pipe right now
            os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
        caller.join(0.05)
    assert not waited, f"waited on the pipe; still stuck after the cleanup: {caller.is_alive()}"


def start_racers(
    calls: Iterable[Callable[[], object]], barrier: threading.Barrier,
) -> tuple[list[threading.Thread], list[BaseException]]:
    """Start one daemon thread per call that waits at *barrier* and then makes the call.

    The racers are daemon threads, so one stuck for good in the code under test
    fails its test (:func:`join_racers`) without blocking the interpreter's exit.
    A thread that cannot be started aborts *barrier*, so the ones already waiting
    at it end (with ``BrokenBarrierError``) instead of waiting for good.

    Args:
        calls: The calls to race.
        barrier: Has a party per call (plus any other thread that waits
            at it) and a timeout.

    Returns:
        The started threads, and the list each appends its exception to
        (a broken or timed-out barrier included).
    """
    threads: list[threading.Thread] = []
    errors: list[BaseException] = []
    try:
        for call in calls:
            thread = threading.Thread(target=_race, args=(barrier, call, errors), daemon=True)
            thread.start()
            threads.append(thread)
    except BaseException:
        barrier.abort()
        raise
    return threads, errors


def join_racers(
    threads: list[threading.Thread], errors: list[BaseException], timeout: float = 30.0,
) -> None:
    """Join *threads* within *timeout* seconds in all, then re-raise the first error of theirs.

    Args:
        threads: The racers, from :func:`start_racers`.
        errors: Their exceptions, from :func:`start_racers`.
        timeout: Seconds all the joins may take together.

    Raises:
        AssertionError: A racer is still running at the deadline.
    """
    deadline = time.monotonic() + timeout
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    stuck = [thread.name for thread in threads if thread.is_alive()]
    assert not stuck, f"still running after {timeout} s: {stuck}"
    if errors:
        raise errors[0]


def race(*calls: Callable[[], object], timeout: float = 30.0) -> None:
    """Make every call at once, each on its own thread; re-raise the first failure.

    Args:
        calls: The calls to race.
        timeout: Bounds the barrier wait and, separately, all the joins.
    """
    barrier = threading.Barrier(len(calls), timeout=timeout)
    join_racers(*start_racers(calls, barrier), timeout=timeout)


def _race(
    barrier: threading.Barrier, call: Callable[[], object], errors: list[BaseException],
) -> None:
    try:
        barrier.wait()
        call()
    except BaseException as exc:  # noqa: BLE001 - re-raised on the test's thread
        errors.append(exc)
