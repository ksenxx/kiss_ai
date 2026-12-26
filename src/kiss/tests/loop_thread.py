# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""An asyncio loop on a daemon thread, shared by the exec-bridge tests.

Harbor runs its agent on an event loop of its own and the exec bridge
server hands each bridged command to that loop from its HTTP threads; the
tests stand that loop up with :class:`LoopThread`.
"""

from __future__ import annotations

import asyncio
import threading


class LoopThread:
    """An asyncio loop running forever on a daemon thread, as Harbor's agent loop is to the bridge.

    ``loop`` is the loop; :meth:`close` ends it.
    """

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        """Cancel the loop's tasks still running, stop the loop, join its thread and close it.

        A task left pending (a command a failed test never released) is
        cancelled and awaited first, so its cleanup runs instead of being
        dropped with the loop.

        Raises:
            TimeoutError: When the cancelled tasks do not end within 30 s.
            AssertionError: When the thread does not end within 30 s; the
                loop is then left open, since closing a running loop raises.
        """
        asyncio.run_coroutine_threadsafe(_cancel_tasks(), self.loop).result(timeout=30)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=30)
        assert not self.thread.is_alive(), "the event loop thread did not stop"
        self.loop.close()


async def _cancel_tasks() -> None:
    """Cancel every task of the running loop but the calling one and wait for them to end."""
    tasks = asyncio.all_tasks() - {asyncio.current_task()}
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
