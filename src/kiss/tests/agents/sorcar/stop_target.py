# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A worker thread that a test stops by injection, and only while it runs its call."""

from __future__ import annotations

import threading
from collections.abc import Callable

from kiss.core.locked import locked_call


class StopTarget(threading.Thread):
    """A daemon thread that runs *call* and takes one injected exception while it runs it.

    ``PyThreadState_SetAsyncExc`` names its thread by ident, and the ident
    of a thread that has ended can be a new thread's: an injection made
    then raises the exception in a stranger.  The thread therefore leaves
    its call under the lock :meth:`deliver` injects under, so an injection
    is made into this thread alone, and before its call ended.  ``result``
    is what *call* returned and ``raised`` what it raised, the injected
    exception included.
    """

    def __init__(self, call: Callable[[], object]) -> None:
        super().__init__(daemon=True)
        self._call = call
        self._gate = threading.RLock()  # reentrant: ``locked_call`` checks its owner
        self._in_call = False
        self.result: object = None
        self.raised: BaseException | None = None

    def run(self) -> None:
        """Run the call, keeping its outcome."""
        try:
            try:
                self._in_call = True
                self.result = self._call()
            finally:
                # An injection made while this waits for the gate is raised here.
                locked_call(self._gate, self._leave_call)
        except BaseException as exc:  # noqa: BLE001 -- the test asserts on it
            self.raised = exc

    def _leave_call(self) -> None:
        self._in_call = False

    def deliver(self, inject: Callable[[int], int]) -> int:
        """Inject into the thread while it runs its call, once.

        Args:
            inject: Raises an exception asynchronously in the thread of
                the ident it is given, and returns the number of
                threads it reached.

        Returns:
            What *inject* returned, or 0 when no injection was made: the
            call has not started, has ended, or already took one.
        """
        with self._gate:
            if not self._in_call:
                return 0
            self._in_call = False
            assert self.ident is not None
            return inject(self.ident)
