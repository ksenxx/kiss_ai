# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Shared fixtures of the Inject promptlet panel's end-to-end tests.

A temp brand home holding a bundled promptlet file and the user's
``MY_INJECTION.md`` (:class:`TricksHome`), the same home served by a
real daemon over a local endpoint (:class:`TricksEndpoint`), and a
wait for a thread to queue on the promptlet publication lock.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import json
import os
import shutil
import stat
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Callable, Coroutine, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import open_local_connection
from kiss.tests.persistence_helpers import keep_leftover_worker, retire_when_drained
from kiss.tests.server.conftest import make_capturing_server
from kiss.tests.server.parallel_agent_harness import restore_env

BUNDLED = "## Trick\n\nBundled promptlet one.\n\n## Trick\n\nBundled two.\n"
USER = (
    "Notes the user typed above the first heading.\n\n"
    "## Trick\n\nFirst mine.\n\n"
    "## Other\n\nNot a trick, stays put.\n\n"
    "## Trick\n\nSecond mine.\n\n"
    "## Trick\n\nThird mine.\n"
)


class TricksHome(unittest.TestCase):
    """Pin ``KISS_HOME`` and ``KISS_INJECTIONS_PATH`` to temp files.

    Every restoration is a cleanup registered as soon as there is
    something to restore, so a ``setUp`` of a subclass that fails
    afterwards still leaves the environment as it found it.  While a
    thread that outlived its join is still running
    (:func:`~kiss.tests.persistence_helpers.keep_leftover_worker`) the
    restorations wait for it: such a thread resolves the brand home
    when it gets there, and must find this one.
    """

    def setUp(self) -> None:
        self.home = Path(tempfile.mkdtemp(prefix="kiss_trick_"))
        self.addCleanup(
            retire_when_drained, functools.partial(shutil.rmtree, self.home, ignore_errors=True),
        )
        self.kiss_dir = self.home / ".kiss"
        self.kiss_dir.mkdir(parents=True)
        bundled = self.kiss_dir / "bundled_INJECTIONS.md"
        bundled.write_text(BUNDLED, encoding="utf-8")
        for name, value in (("KISS_HOME", self.kiss_dir), ("KISS_INJECTIONS_PATH", bundled)):
            self.addCleanup(
                retire_when_drained, functools.partial(restore_env, name, os.environ.get(name)),
            )
            os.environ[name] = str(value)
        self.user_file = self.kiss_dir / "MY_INJECTION.md"

    def user_text(self) -> str:
        """Return ``MY_INJECTION.md`` as text (universal newlines)."""
        return self.user_file.read_text(encoding="utf-8")

    @contextlib.contextmanager
    def read_only_home(self) -> Iterator[None]:
        """Make the brand home unwritable for the block, its lock file already made.

        The editors take ``MY_INJECTION.lock`` before they read the file:
        made here while the directory is writable, the lock is taken, and
        what fails is the atomic rewrite staging its temp file beside it.
        """
        self.user_file.with_suffix(".lock").touch()
        self.kiss_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            yield
        finally:
            self.kiss_dir.chmod(stat.S_IRWXU)


class TricksCommandHome(TricksHome):
    """A :class:`TricksHome` with a real command server whose broadcasts are recorded."""

    def setUp(self) -> None:
        super().setUp()
        self.server, self.events = make_capturing_server()

    def last(self, event_type: str) -> dict[str, Any] | None:
        """Return the last recorded event of *event_type*, or ``None``."""
        for msg in reversed(self.events):
            if msg.get("type") == event_type:
                found: dict[str, Any] = msg
                return found
        return None


class TricksEndpoint(TricksHome):
    """A :class:`TricksHome` served by a real daemon over a temporary local endpoint.

    ``user_seed``, when set, is written to ``MY_INJECTION.md`` before the
    daemon starts.  The loop's stop and the server's shutdown are
    cleanups registered before the start is awaited, so a start that
    fails or times out is still shut down, and a shutdown that overruns
    or raises fails the test rather than closing a running loop.  The
    daemon's files live in the temp home and the loop's ``to_thread``
    workers are the fixture's own, joined before the loop is closed: a
    start cancelled at ``start_timeout`` seconds leaves its worker
    running, and one still running ``join_timeout`` seconds after the
    loop stopped fails the test and keeps the home and the environment
    as they are until it has ended.
    """

    user_seed: str | None = None
    start_timeout: float = 30
    join_timeout: float = 30

    def setUp(self) -> None:
        super().setUp()
        if self.user_seed is not None:
            self.user_file.write_text(self.user_seed, encoding="utf-8")
        self.loop = asyncio.new_event_loop()
        self.executor = ThreadPoolExecutor(thread_name_prefix="tricks-daemon")
        self.loop.set_default_executor(self.executor)
        self.loop_thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.loop_thread.start()
        self.addCleanup(self._stop_loop)
        self.server = RemoteAccessServer(
            local_endpoint_file=str(self.home / "sorcar-local.json"),
            url_file=str(self.home / "remote-url.json"),
        )
        self.addCleanup(self._run_on_loop, self.server.stop_async, 30)
        self._run_on_loop(self.server.start_private_async, self.start_timeout)

    def roundtrip(self, cmd: dict[str, Any], want_type: str) -> dict[str, Any]:
        """Send *cmd* over a fresh local connection; return the first *want_type* event."""
        result: dict[str, Any] = self._run_on_loop(
            functools.partial(_first_event, self.server, cmd, want_type), 15,
        )
        return result

    def _run_on_loop(self, make: Callable[[], Coroutine[Any, Any, Any]], timeout: float) -> Any:
        # Takes a coroutine function so a cleanup builds its coroutine only when it runs.
        # wait_for cancels an overrunning coroutine on the loop and waits for its
        # rollback, so nothing of it still runs when the test goes on to tear down.
        future = asyncio.run_coroutine_threadsafe(asyncio.wait_for(make(), timeout), self.loop)
        try:
            return future.result(timeout=timeout + 10)
        finally:
            future.cancel()  # a no-op unless the rollback itself overran

    def _stop_loop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        closer = threading.Thread(target=self._close_loop_when_ended, daemon=True)
        closer.start()
        closer.join(timeout=self.join_timeout)
        if closer.is_alive():
            keep_leftover_worker(closer)
            raise AssertionError(
                "the daemon's loop thread or one of its workers is still running; "
                "its loop is closed, and its home removed, once it has ended"
            )

    def _close_loop_when_ended(self) -> None:
        self.loop_thread.join()
        self.executor.shutdown()
        self.loop.close()


async def _first_event(
    server: RemoteAccessServer, cmd: dict[str, Any], want_type: str,
) -> dict[str, Any]:
    reader, writer = await open_local_connection(server)
    try:
        writer.write(json.dumps(cmd).encode() + b"\n")
        await writer.drain()
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=10)
            if not line:
                raise AssertionError(f"connection closed before a {want_type!r} event")
            event: dict[str, Any] = json.loads(line)
            if event.get("type") == want_type:
                return event
    finally:
        writer.close()
        await writer.wait_closed()


def queued_on_publish_lock(
    thread: threading.Thread, func: Callable[..., Any], timeout: float = 30,
) -> bool:
    """Wait until *thread* waits for the promptlet publication lock in *func*.

    The thread is seen waiting when its innermost frame is *func*'s, on
    the line of its ``with _TRICKS_PUBLISH_LOCK:``.  Returns ``False``
    as soon as the thread has ended instead (it was never held there).

    Raises:
        AssertionError: Neither happened within *timeout* seconds.
    """
    lines, first = inspect.getsourcelines(func)
    lock_line = first + next(
        i for i, line in enumerate(lines) if "with _TRICKS_PUBLISH_LOCK" in line
    )
    deadline = time.monotonic() + timeout
    while thread.is_alive():
        frame = sys._current_frames().get(thread.ident or 0)
        if frame is not None and frame.f_code is func.__code__ and frame.f_lineno == lock_line:
            return True
        if time.monotonic() > deadline:
            raise AssertionError(f"{thread.name} neither ended nor queued on the lock")
        time.sleep(0.005)
    return False
