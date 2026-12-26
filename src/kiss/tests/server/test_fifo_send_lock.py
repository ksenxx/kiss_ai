# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""End-to-end behaviour of :class:`kiss.server.web_server.FifoSendLock`.

The lock replaced ``asyncio.Lock`` as the per-endpoint send lock after a
benchmark daemon with 60 streaming tasks wedged in ``deque.remove`` inside
``asyncio.Lock.acquire`` (O(n) per woken waiter, O(n^2) per backlog).
"""

import asyncio
import time
import unittest
from collections.abc import Coroutine
from typing import Any

from kiss.server.web_server import FifoSendLock, WebPrinter


async def _bounded[T](scenario: Coroutine[Any, Any, T]) -> T:
    """Await *scenario*, failing it after 30 s."""
    try:
        async with asyncio.timeout(30):
            return await scenario
    except TimeoutError:
        raise AssertionError("a waiter never got the lock: the hand-off was lost") from None


def _run[T](scenario: Coroutine[Any, Any, T]) -> T:
    """Run *scenario* on a new loop, failing it after 30 s.

    A lost hand-off leaves a waiter awaiting ``acquire`` for good: the
    deadline turns that regression into a failure instead of a hang.
    """
    return asyncio.run(_bounded(scenario))


class FifoSendLockTests(unittest.TestCase):
    """FIFO order, cancellation safety and linear cost of the send lock."""

    def test_waiters_run_in_fifo_order(self) -> None:
        """Contenders acquire the lock in the order they started waiting."""

        async def scenario() -> list[int]:
            lock = FifoSendLock()
            order: list[int] = []

            async def contender(i: int) -> None:
                await lock.acquire()
                order.append(i)
                await asyncio.sleep(0)
                lock.release()

            await lock.acquire()
            self.assertTrue(lock._locked)
            tasks = [asyncio.create_task(contender(i)) for i in range(50)]
            await asyncio.sleep(0)  # every contender is now queued
            lock.release()
            await asyncio.gather(*tasks)
            self.assertFalse(lock._locked)
            return order

        self.assertEqual(_run(scenario()), list(range(50)))

    def test_cancelled_waiter_is_skipped_and_handed_over_lock_is_passed_on(self) -> None:
        """Cancelling a queued waiter, or one already handed the lock, never loses the lock."""

        async def scenario() -> list[str]:
            lock = FifoSendLock()
            log: list[str] = []

            async def contender(name: str) -> None:
                await lock.acquire()
                log.append(name)
                lock.release()

            await lock.acquire()
            queued = asyncio.create_task(contender("queued-cancelled"))
            handed = asyncio.create_task(contender("handed-cancelled"))
            survivor = asyncio.create_task(contender("survivor"))
            await asyncio.sleep(0)
            queued.cancel()  # cancelled while still waiting in the deque
            await asyncio.sleep(0)
            lock.release()  # ownership goes to ``handed``, which has not resumed yet
            handed.cancel()  # cancelled after the hand-over, before it runs
            await asyncio.gather(queued, handed, return_exceptions=True)
            await survivor
            self.assertTrue(queued.cancelled())
            self.assertTrue(handed.cancelled())
            self.assertFalse(lock._locked)
            return log

        self.assertEqual(_run(scenario()), ["survivor"])

    def test_large_backlog_drains_in_linear_time(self) -> None:
        """A backlog of 20k queued sends drains in well under a second of loop CPU time.

        The cost is measured with ``time.thread_time`` (CPU time of the
        thread running the event loop), not wall-clock time: the bound
        guards against per-waiter work that grows with the queue length,
        and a wall-clock bound failed spuriously at 2.24 s when the whole
        suite ran in eight concurrent processes while the drain took
        0.33 s in isolation.
        """

        async def scenario() -> float:
            lock = FifoSendLock()
            done = 0

            async def contender() -> None:
                nonlocal done
                await lock.acquire()
                done += 1
                lock.release()

            await lock.acquire()
            tasks = [asyncio.create_task(contender()) for _ in range(20_000)]
            await asyncio.sleep(0)
            started = time.thread_time()
            lock.release()
            await asyncio.gather(*tasks)
            self.assertEqual(done, 20_000)
            return time.thread_time() - started

        self.assertLess(_run(scenario()), 2.0)

    def test_printer_send_lock_is_fifo_lock_per_tracked_endpoint(self) -> None:
        """``WebPrinter.send_lock`` returns one stored FifoSendLock per pending-send endpoint."""

        async def scenario() -> None:
            printer = WebPrinter()
            endpoint = object()
            untracked = printer.send_lock(endpoint)
            self.assertIsInstance(untracked, FifoSendLock)
            self.assertNotIn(endpoint, printer._send_locks)
            printer._pending_sends[endpoint] = set()
            lock = printer.send_lock(endpoint)
            self.assertIs(lock, printer.send_lock(endpoint))
            await lock.acquire()
            self.assertTrue(lock._locked)
            lock.release()
            self.assertFalse(lock._locked)

        _run(scenario())


if __name__ == "__main__":
    unittest.main()
