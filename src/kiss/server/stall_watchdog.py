# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""GIL-independent stall detector for long-running server processes.

When one thread keeps the GIL inside a long C-level call (a regex with
super-linear backtracking, for instance), every other Python thread
freezes: nothing is logged, the asyncio loop stops answering
websockets, and the process looks dead while one core runs at 100%.
That is exactly what the ``kiss-web`` outage of 2026-09-12 looked like
— 83 minutes of silence in the log with nothing to point at the
culprit — and this module exists so the next stall leaves a trace.

:func:`faulthandler.dump_traceback_later` runs a C watchdog thread that
does not need the GIL.  A small Python heartbeat thread re-arms it
every *interval* seconds; when the heartbeat itself cannot get the GIL
for *timeout* seconds, the watchdog dumps every thread's stack to the
process's stderr (the systemd-appended ``kiss-web-stderr.log``),
naming the frame that is stuck.

faulthandler has ONE such timer per process, so the running watchdogs
share it: it is armed for the one with the shortest timeout, and a
watchdog that ends hands it to those still running (:func:`_arm`).
"""

import faulthandler
import logging
import sys
import threading
from operator import attrgetter
from typing import TextIO

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_SECS = 60.0
_DEFAULT_INTERVAL_SECS = 5.0

# The running watchdogs, which share the process's one timer; both are
# read and written only under ``_lock``.
_lock = threading.Lock()
_live: list["StallWatchdog"] = []


def _arm() -> None:
    """Arm the process's timer for the running watchdog with the shortest timeout.

    One ``dump_traceback_later`` call does it: it replaces the running
    timer, so no stall can begin while the timer is off or on a longer
    timeout, and it leaves that timer alone when it refuses a target.
    A watchdog whose target was closed under it (a test harness closing
    its captured stderr) has nothing left to dump into: its heartbeat
    is ended, whether the timer was its own or not.  The timer is
    cancelled only when there is no watchdog left to arm it for.  The
    caller holds ``_lock``.
    """
    armed = False
    for watchdog in sorted(_live, key=attrgetter("_timeout")):
        try:
            if armed:
                watchdog._target.fileno()
            else:
                faulthandler.dump_traceback_later(
                    watchdog._timeout, repeat=True, file=watchdog._target
                )
                armed = True
        except ValueError:
            watchdog._stopped.set()
    if not armed:
        faulthandler.cancel_dump_traceback_later()


class StallWatchdog:
    """A running stall watchdog: the heartbeat thread plus its off switch.

    Attributes:
        thread: The daemon heartbeat thread.
    """

    def __init__(self, timeout: float, interval: float, target: TextIO) -> None:
        self._timeout = timeout
        self._interval = interval
        self._target = target
        self._stopped = threading.Event()
        self.thread = threading.Thread(
            target=self._heartbeat, name="stall-watchdog", daemon=True,
        )

    def _heartbeat(self) -> None:
        try:
            while not self._stopped.wait(self._interval):
                with _lock:
                    _arm()
        finally:
            # Also when the arming raised (no thread left for the timer):
            # a watchdog without a heartbeat does not stay listed.
            with _lock:
                _live.remove(self)
                _arm()

    def stop(self) -> None:
        """Disarm the watchdog: cancel the pending dump and end the heartbeat.

        The process's timer then serves the watchdogs still running, if
        any.  Blocks until the heartbeat thread has exited (at most about one
        heartbeat interval).  Calling it more than once is harmless.
        """
        self._stopped.set()
        self.thread.join(timeout=self._interval + 5.0)


def start_stall_watchdog(
    timeout: float = _DEFAULT_TIMEOUT_SECS,
    interval: float = _DEFAULT_INTERVAL_SECS,
    file: TextIO | None = None,
) -> StallWatchdog | None:
    """Arm a watchdog that dumps all thread stacks when Python stalls.

    Args:
        timeout: Seconds the heartbeat may be starved before the C
            watchdog dumps every thread's traceback.  Dumps repeat
            every *timeout* seconds for as long as the stall lasts,
            so a log reader can tell a spinning frame from a slowly
            progressing one.
        interval: Heartbeat period; must be well below *timeout*.
        file: Destination for the dumps.  Defaults to ``sys.stderr``.
            It must be backed by a real file descriptor: faulthandler
            writes with ``write(2)``, bypassing Python-level buffering
            (and the GIL).

    Returns:
        The armed :class:`StallWatchdog` (call :meth:`StallWatchdog.stop`
        to disarm it), or ``None`` when *file* has no usable file
        descriptor (e.g. stderr replaced by a ``StringIO`` under some
        test harnesses), in which case nothing is armed.
    """
    target = sys.stderr if file is None else file
    try:
        target.fileno()
    except (AttributeError, OSError, ValueError):
        logger.info("Stall watchdog not armed: output has no file descriptor")
        return None

    watchdog = StallWatchdog(timeout, interval, target)
    watchdog.thread.start()
    # Armed here, not by the heartbeat thread once it gets to run: a stall,
    # or the end of another watchdog, may come right after this returns.
    try:
        with _lock:
            _live.append(watchdog)
            _arm()
    except BaseException:
        # The caller is handed no watchdog to stop when the timer could not
        # be armed: the heartbeat is ended here, which unlists the watchdog.
        watchdog.stop()
        raise
    logger.info(
        "Stall watchdog armed: all thread stacks are dumped to stderr if the "
        "interpreter is unresponsive for %.0fs",
        timeout,
    )
    return watchdog
