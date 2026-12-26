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

An event loop can also fall behind alone, while every other thread
runs on: its thread waits for a lock that a worker holds or for a
busy database, or it gets the GIL too seldom (every system call of
the loop gives the GIL up, and the loop's thread may get it back
only after each busy worker has had a turn of one switch interval).
The daemon then answers no page and no other machine (it is shown
there as unreachable), its workers go on logging, and the watchdog
above sees nothing, since the GIL changes hands.  A
:class:`LoopWatchdog` asks the loop to run a callback every second
and logs where the loop's thread is when the callback has not run
for *timeout* seconds, then how long the answer took.  A stack that
ends in a call that cannot wait (the ``send`` of a non-blocking
socket) points to a thread that waits for the GIL.
"""

import asyncio
import faulthandler
import logging
import sys
import threading
import time
import traceback
from operator import attrgetter
from typing import TextIO

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_SECS = 60.0
_DEFAULT_INTERVAL_SECS = 5.0

# Below the 8 s another machine waits for an answer before it shows
# this one as unreachable (``machines.REQUEST_TIMEOUT``).
_LOOP_TIMEOUT_SECS = 5.0
_LOOP_INTERVAL_SECS = 1.0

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


class LoopWatchdog:
    """A running watch of one event loop: the thread that asks the loop to answer.

    Made on the loop's thread, which is the thread it watches.

    Attributes:
        thread: The daemon thread that asks.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, timeout: float, interval: float) -> None:
        self._loop = loop
        self._loop_thread = threading.current_thread()
        self._loop_thread_id = threading.get_ident()
        self._timeout = timeout
        self._interval = interval
        self._stopped = threading.Event()
        self.thread = threading.Thread(target=self._watch, name="loop-watchdog", daemon=True)

    def _watch(self) -> None:
        while not self._stopped.wait(self._interval):
            answered = threading.Event()
            asked_at = time.monotonic()
            try:
                self._loop.call_soon_threadsafe(answered.set)
            except RuntimeError:  # the loop is closed
                return
            stalled = False
            while not answered.wait(self._interval):
                if self._stopped.is_set() or self._loop.is_closed():
                    return
                # The frame is read before the thread is asked whether
                # it lives: one that has ended may have left its
                # number to another thread.
                frame = sys._current_frames().get(self._loop_thread_id)
                if frame is None or not self._loop_thread.is_alive():
                    return
                if not stalled and time.monotonic() - asked_at >= self._timeout:
                    stalled = True
                    logger.warning(
                        "The event loop has not answered for %.1fs; its thread is at:\n%s",
                        self._timeout, "".join(traceback.format_stack(frame)),
                    )
                # Not kept until the next look, which may never come: it
                # holds the locals of every call the loop's thread is in.
                del frame
            if stalled:
                logger.warning(
                    "The event loop answers again: it took %.1fs", time.monotonic() - asked_at,
                )

    def stop(self) -> None:
        """Tell the watch to end, without waiting for it.

        Its thread ends at its next look: at once when the loop has
        answered, else within one interval, after the warning it may
        be writing.  Any thread may call this, the loop's included,
        and more than once.
        """
        self._stopped.set()


def start_loop_watchdog(
    timeout: float = _LOOP_TIMEOUT_SECS, interval: float = _LOOP_INTERVAL_SECS,
) -> LoopWatchdog:
    """Watch the running event loop: log its thread's stack when it does not answer for *timeout* s.

    Called on the loop's thread (in a coroutine or a callback of the
    loop), which is the thread whose stack is logged.  One warning
    names the frame that thread is in when the stall is seen, and one
    says how long the answer took once it has come.  A loop that is
    closed, or whose thread has ended, ends the watch.

    Args:
        timeout: Seconds without an answer after which the loop's
            thread is logged.
        interval: Seconds between two questions, and between two
            looks at a loop that does not answer.

    Returns:
        The running :class:`LoopWatchdog`; :meth:`LoopWatchdog.stop`
        ends it.
    """
    watchdog = LoopWatchdog(asyncio.get_running_loop(), timeout, interval)
    watchdog.thread.start()
    logger.info(
        "Loop watchdog started: the stack of the event loop's thread is logged when the "
        "loop does not answer for %.0fs",
        timeout,
    )
    return watchdog
