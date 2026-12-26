# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""V5-5: an ``open_for_agent`` racing ``shutdown`` must not wait out its timeout.

``open_for_agent`` used to take the loop from ``_ensure_loop`` and hand
its coroutine over with ``run_coroutine_threadsafe`` outside the lock.
A ``shutdown`` landing between the two stopped the loop; a hand-over
that then arrived before ``loop.close()`` queued a callback nobody ever
ran, and the opener sat in ``future.result`` for the full 120 s.  The
hand-over and the shutdown check are now one critical section under
``_lock``, so the coroutine either lands on a loop that will run it
(refused under ``_launch_lock`` when the shutdown has flipped ``_closed``
by then, else opened and torn down by the shutdown) or is refused at
once.  Every outcome arrives within seconds; which one (an error, or a
tab the shutdown closes right after) depends on which thread wins, so
the timing is what the test asserts.

Pinned with ``tests/server/pause.py`` pauses: the opener is held where
it queues its request on the loop (``call_soon_threadsafe``), and the
loop's own thread at its ``loop.close``, the step after the stop that a
hand-over must not land behind.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
import threading
import time
import unittest
from functools import partial
from pathlib import Path
from typing import Any

from kiss.agents.sorcar import web_stealth
from kiss.server.browser_tab import BrowserTabService
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.pause import Pause, Pauses, noted_on

_OPENER = "v5-opener"


def _on_opener(_locals: dict[str, Any]) -> bool:
    return threading.current_thread().name == _OPENER


def _on_loop_thread(_locals: dict[str, Any]) -> bool:
    """Match the service's loop thread, which closes its stopped loop (``_run_loop``)."""
    return threading.current_thread().name == "kiss-browser-tab"


def _loop_close_code() -> Any:
    loop = asyncio.new_event_loop()
    try:
        return type(loop).close.__code__
    finally:
        loop.close()


def _in_shutdown(thread: threading.Thread) -> bool:
    """Whether *thread*'s innermost Python frame is ``BrowserTabService.shutdown``."""
    frame = sys._current_frames().get(thread.ident or -1)
    return frame is not None and frame.f_code is BrowserTabService.shutdown.__code__


class TestOpenRacingShutdown(unittest.TestCase):
    """The opener returns (with an error) within seconds, never 120 s."""

    def test_open_handed_over_during_shutdown_fails_fast(self) -> None:
        self.addCleanup(web_stealth.stop_virtual_display)  # the Xvfb an opened tab started
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        service = BrowserTabService(MemoryPrinter(), Path(tmp.name) / "profile")
        self.addCleanup(service.shutdown)
        outcome: list[BaseException | str] = []
        closer_errors: list[BaseException] = []

        def open_tab() -> None:
            try:
                outcome.append(str(service.open_for_agent()))
            except BaseException as exc:  # noqa: BLE001 — recorded for the assertion
                outcome.append(exc)

        def shut_down() -> None:
            try:
                service.shutdown()
            except BaseException as exc:  # noqa: BLE001 — asserted empty below
                closer_errors.append(exc)

        opener = threading.Thread(target=open_tab, name=_OPENER, daemon=True)
        closer = threading.Thread(target=shut_down, daemon=True)
        shutting_down = threading.Event()
        hold_opener = Pause(asyncio.BaseEventLoop.call_soon_threadsafe.__code__, _on_opener)
        hold_close = Pause(_loop_close_code(), _on_loop_thread)
        noted_shutdown = Pause(
            BrowserTabService.shutdown.__code__, partial(noted_on, closer, shutting_down)
        )
        started = time.monotonic()
        with Pauses(hold_opener, hold_close, noted_shutdown):
            opener.start()
            self.addCleanup(opener.join, 30)
            self.assertTrue(hold_opener.paused.wait(10), "opener never reached the hand-over")
            # The held hand-over owns ``_lock``: a probe from here fails.
            probe = service._lock.acquire(blocking=False)
            if probe:
                service._lock.release()
            self.assertFalse(probe, "the hand-over to the loop runs outside _lock")
            closer.start()
            self.addCleanup(closer.join, 30)
            self.assertTrue(shutting_down.wait(10), "shutdown never started")
            # Unfixed: shutdown stops the loop, whose thread is held at
            # ``loop.close``, while the opener still waits; the hand-over
            # then lands on a stopped loop.  Fixed: shutdown blocks on
            # ``_lock`` until the hand-over is done, so it cannot get there.
            self.assertFalse(
                hold_close.paused.wait(2), "the loop stopped during the hand-over"
            )
            # Still inside ``shutdown``, waiting for ``_lock`` before it flips ``_closed``.
            self.assertTrue(_in_shutdown(closer), "shutdown left before the hand-over ended")
            self.assertFalse(service._closed)
            hold_opener.release()
            opener.join(30)
            self.assertFalse(opener.is_alive(), "open_for_agent hung on the stopped loop")
            # The shutdown then stops the loop, whose thread closes it.
            self.assertTrue(hold_close.paused.wait(30), "shutdown never stopped the loop")
            hold_close.release()
        closer.join(30)
        self.assertFalse(closer.is_alive())
        self.assertEqual(closer_errors, [])
        self.assertTrue(service._closed)
        self.assertIsNone(service._loop)
        self.assertLess(time.monotonic() - started, 60)
        self.assertEqual(len(outcome), 1)
        # Refused (RuntimeError) when the shutdown flipped ``_closed``
        # before the handed-over coroutine checked it, else opened (the
        # tab's description) and torn down by the shutdown right after.
        self.assertIsInstance(outcome[0], (RuntimeError, str), repr(outcome[0]))


if __name__ == "__main__":
    unittest.main()
