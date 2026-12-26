# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for :mod:`kiss.server.stall_watchdog`.

Each test runs a real child interpreter: the watchdog is armed, then a
regex with quadratic backtracking (the shape of the 2026-09-12 outage)
holds the GIL for a few seconds.  Only a GIL-independent watchdog can
report anything while that happens, so the child's stderr is the
observable: it must contain faulthandler's ``Timeout`` header and the
stuck frame when the stall exceeds the timeout, and nothing when the
heartbeat keeps running.

The watch of an event loop (:class:`~kiss.server.stall_watchdog.LoopWatchdog`)
is tested in this process, on real loops that run on threads of their
own: a callback that waits for an event on the loop's thread is the
stall, and the log is the observable.
"""

import asyncio
import contextlib
import functools
import gc
import logging
import re
import subprocess
import sys
import threading
import time
import weakref
from typing import Any

import pytest

from kiss.server import stall_watchdog
from kiss.server.stall_watchdog import LoopWatchdog, start_loop_watchdog
from kiss.tests.server.pause import Pause

# Bare token of this length takes several seconds under the quadratic
# pattern (measured 2.4 s for 20k chars on a 2026 server core).
_HOG_TOKEN_CHARS = 20_000

_HOG_PRELUDE = """
import re, sys
from kiss.server.stall_watchdog import start_stall_watchdog

def hog_the_gil():
    # The pre-fix _IMAGE_PATH_RE: a match attempt at every offset of the
    # token, each backtracking to its end.  Never releases the GIL.
    quadratic = re.compile(r"[^\\s\\"'`<>|:;,()\\[\\]{{}}]+\\.(?:png|jpe?g)")
    quadratic.search("A" * {chars})
"""

# The stall begins once the heartbeat thread runs ``_heartbeat``, so the
# dump must show that frame: a thread still in its bootstrap would not.
_HOG_SCRIPT = _HOG_PRELUDE + """
import functools, threading
from kiss.server.stall_watchdog import StallWatchdog
from kiss.tests.server.pause import Pause, noted
beating = threading.Event()
with Pause(StallWatchdog._heartbeat.__code__, functools.partial(noted, beating)):
    watchdog = start_stall_watchdog(timeout={timeout}, interval=0.05)
    assert watchdog is not None and watchdog.thread.daemon
    assert beating.wait(30), "the heartbeat never started"
hog_the_gil()
print("done", flush=True)
"""

# Same stall, but the watchdog is disarmed first: ``stop()`` must cancel
# the pending C-level dump, not just end the heartbeat thread.
_STOP_SCRIPT = _HOG_SCRIPT.replace(
    "hog_the_gil()\n",
    "watchdog.stop()\nassert not watchdog.thread.is_alive()\nhog_the_gil()\n",
)

# The dump target is closed while the watchdog is armed (pytest closes
# its captured stderr at session end while in-process servers' watchdogs
# are still running).  The heartbeat must end quietly instead of dying
# with "ValueError: I/O operation on closed file" on the real stderr,
# whether the timer is on the other watch ({timeout} is the longer
# timeout) or on the one whose target is closed.
_CLOSED_TARGET_SCRIPT = """
import sys, tempfile, time
from kiss.server.stall_watchdog import start_stall_watchdog

target = tempfile.TemporaryFile("w+")
watchdog = start_stall_watchdog(timeout=0.3, interval=0.05)
closed = start_stall_watchdog(timeout={timeout}, interval=0.05, file=target)
assert watchdog is not None and closed is not None
time.sleep(0.2)
target.close()
closed.thread.join(timeout=5)
print("alive" if closed.thread.is_alive() else "ended", flush=True)
watchdog.stop()
"""

# faulthandler has one timer per process.  The watch with the long
# timeout ends ({end_long}) right before the stall: the timer must be
# back on the short one at once, whose own heartbeat cannot run before
# the stall is over.  It has not run at all (its thread is held before
# its first step): a watch is armed by its start, not some time after
# it.  Stopping that last watch disarms the timer.
_HANDOFF_SCRIPT = (
    _HOG_PRELUDE
    + """
import tempfile
from kiss.server.stall_watchdog import StallWatchdog
from kiss.tests.server.pause import Pause
short_log = tempfile.TemporaryFile("w+")
long_log = tempfile.TemporaryFile("w+")
with Pause(StallWatchdog._heartbeat.__code__, lambda local: True) as heartbeat:
    short = start_stall_watchdog(timeout=0.5, interval=0.4, file=short_log)
    assert heartbeat.paused.wait(30)
    long = start_stall_watchdog(timeout=600, interval=0.05, file=long_log)
    {end_long}
    assert not long.thread.is_alive()
    hog_the_gil()
short.stop()
short_log.seek(0)
dumps = short_log.read()
hog_the_gil()
short_log.seek(0)
assert short_log.read() == dumps, "a dump was pending after the last stop()"
print(dumps, flush=True)
"""
)

# A stall that begins while the timer is being re-armed, by a heartbeat
# or by a watch that ends and hands it over ({then}), is dumped too:
# the timer is neither off nor on the long timeout meanwhile.  The
# thread ({who}) is held where faulthandler asks the short watch's file
# for its descriptor: that file is an object written in Python.
_REARM_SCRIPT = (
    _HOG_PRELUDE
    + """
import _pyio, functools, tempfile, threading
from kiss.tests.server.pause import Pause, on_thread
dumps = tempfile.TemporaryFile("w+")
short_log = _pyio.open(dumps.fileno(), "w", closefd=False)
short = start_stall_watchdog(timeout=0.5, interval=0.05, file=short_log)
long = start_stall_watchdog(timeout=600, interval=30, file=tempfile.TemporaryFile("w+"))
stop_long = threading.Thread(target=long.stop)
with Pause(_pyio.TextIOWrapper.fileno.__code__, {who}) as arming:
    {then}
    assert arming.paused.wait(30)
    hog_the_gil()
long.stop()
short.stop()
dumps.seek(0)
print(dumps.read(), flush=True)
"""
)

# A watch that cannot be armed leaves nothing behind.  faulthandler takes
# no timeout as long as that of ``huge`` (it raises the same way when the
# process has no thread left for its timer); the arming that raises is the
# start's or a heartbeat's ({arm}).  Afterwards no heartbeat is running
# and the timer is off: it is not left on a watch that was stopped.
_UNARMABLE_SCRIPT = """
import tempfile, threading, time
from kiss.server.stall_watchdog import start_stall_watchdog

log = tempfile.TemporaryFile("w+")
{arm}
time.sleep(2.5)
log.seek(0)
print([t.name for t in threading.enumerate() if t.name == "stall-watchdog"], log.read())
"""

_UNARMABLE_START = """
try:
    start_stall_watchdog(timeout=1e300, interval=30, file=log)
except OverflowError:
    print("refused")
start_stall_watchdog(timeout=1, interval=0.05, file=log).stop()
"""

# ``huge`` starts while the timer is on ``short``, so its first arming is
# the handoff of ``short``, and its second its own heartbeat.
_UNARMABLE_HEARTBEAT = """
short = start_stall_watchdog(timeout=1, interval=0.05, file=log)
huge = start_stall_watchdog(timeout=1e300, interval=0.05, file=log)
short.stop()
huge.thread.join(30)
"""

_NO_FD_SCRIPT = """
import io, logging, sys
from kiss.server.stall_watchdog import start_stall_watchdog
logging.basicConfig(level=logging.INFO, stream=sys.stdout)
assert start_stall_watchdog(file=io.StringIO()) is None
print("unarmed", flush=True)
"""


def _run(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def test_gil_stall_dumps_all_thread_stacks_to_stderr():
    """A stall longer than the timeout names the stuck frame on stderr."""
    proc = _run(_HOG_SCRIPT.format(chars=_HOG_TOKEN_CHARS, timeout=0.5))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "done"
    assert "Timeout (0:00:00.500000)!" in proc.stderr
    assert "most recent call first" in proc.stderr
    assert "hog_the_gil" in proc.stderr
    # The heartbeat thread is listed too, proving the dump covers every
    # thread, not just the one holding the GIL.  (Thread names in the
    # header are a Python 3.14 addition, so match the frame instead.)
    assert "in _heartbeat" in proc.stderr


def test_short_gil_stall_below_timeout_stays_silent():
    """A stall shorter than the timeout produces no dump."""
    proc = _run(_HOG_SCRIPT.format(chars=_HOG_TOKEN_CHARS, timeout=600))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "done"
    assert "Timeout (" not in proc.stderr


def test_stop_cancels_the_pending_dump():
    """After ``stop()`` a stall longer than the old timeout stays silent."""
    proc = _run(_STOP_SCRIPT.format(chars=_HOG_TOKEN_CHARS, timeout=0.5))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "done"
    assert "Timeout (" not in proc.stderr


@pytest.mark.parametrize("timeout", [600, 0.2])
def test_closed_target_ends_the_heartbeat_quietly(timeout):
    """Closing the dump target stops that heartbeat without a traceback."""
    proc = _run(_CLOSED_TARGET_SCRIPT.format(timeout=timeout))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ended"
    assert "Exception in thread stall-watchdog" not in proc.stderr
    assert "closed file" not in proc.stderr


@pytest.mark.parametrize("end_long", ["long.stop()", "long_log.close(); long.thread.join(5)"])
def test_a_watch_that_ends_hands_the_timer_to_the_one_still_running(end_long):
    """Another watch's stop, or closed target, does not cost a running watch its dump."""
    proc = _run(_HANDOFF_SCRIPT.format(chars=_HOG_TOKEN_CHARS, end_long=end_long))
    assert proc.returncode == 0, proc.stderr
    assert "Timeout (0:00:00.500000)!" in proc.stdout
    assert "hog_the_gil" in proc.stdout
    assert "Exception in thread stall-watchdog" not in proc.stderr


@pytest.mark.parametrize(
    ("who", "then"),
    [
        ("lambda local: True", "pass"),  # the next heartbeat
        ("functools.partial(on_thread, long.thread)", "stop_long.start()"),  # the handoff
    ],
)
def test_a_stall_that_begins_while_the_timer_is_rearmed_is_dumped(who, then):
    """A heartbeat, or a handoff, leaves the timer neither off nor on a longer timeout."""
    proc = _run(_REARM_SCRIPT.format(chars=_HOG_TOKEN_CHARS, who=who, then=then))
    assert proc.returncode == 0, proc.stderr
    assert "Timeout (0:00:00.500000)!" in proc.stdout
    assert "hog_the_gil" in proc.stdout


@pytest.mark.parametrize(
    ("arm", "stdout"),
    [(_UNARMABLE_START, "refused\n[] \n"), (_UNARMABLE_HEARTBEAT, "[] \n")],
    ids=["the start's", "a heartbeat's"],
)
def test_a_watch_that_cannot_be_armed_leaves_no_heartbeat_and_no_timer(arm, stdout):
    """A start, or a heartbeat, whose arming raises ends that watch for good."""
    proc = _run(_UNARMABLE_SCRIPT.format(arm=arm))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == stdout


def test_output_without_file_descriptor_is_not_armed():
    """faulthandler needs a real fd; a StringIO leaves the watchdog off."""
    proc = _run(_NO_FD_SCRIPT)
    assert proc.returncode == 0, proc.stderr
    assert "Stall watchdog not armed" in proc.stdout
    assert proc.stdout.rstrip().endswith("unarmed")


class _Local:
    """What the callback that waits on the loop holds in a local variable, and nothing else."""


class _LoopOnAThread:
    """An event loop that runs on a thread of its own until :meth:`end`.

    Attributes:
        release: Set to let the thread go on after :meth:`block`.
        linger: With *close*, the thread closes the loop it has left
            and lives on until this is set.
        local: The :class:`_Local` of the last :meth:`block`: dead
            once nothing holds the frame of that callback any more.
    """

    local: weakref.ref[_Local]

    def __init__(self, close: bool = False) -> None:
        self.loop = asyncio.new_event_loop()
        self._close = close
        self.release = threading.Event()
        self.linger = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        with contextlib.suppress(SystemExit):
            self.loop.run_forever()
        if self._close:
            self.loop.close()
            self.linger.wait(60)

    def watch(self, timeout: float, interval: float = 0.05) -> LoopWatchdog:
        """Start a watch of the loop on the loop's thread, as the daemon does."""
        return asyncio.run_coroutine_threadsafe(_watch(timeout, interval), self.loop).result(60)

    def block(self, leave: bool = False) -> None:
        """Make the loop's thread wait for ``release``: the loop runs nothing meanwhile.

        With *leave* the thread then leaves the loop at once: what the
        loop was asked while it waited is never answered.
        """
        self.loop.call_soon_threadsafe(self._wait_on_the_loop, leave)

    def _wait_on_the_loop(self, leave: bool) -> None:
        local = _Local()
        self.local = weakref.ref(local)
        self.release.wait(60)
        if leave:
            # Ends ``run_forever`` here: a ``loop.stop()`` would still run
            # the callbacks that were queued together with this one.
            raise SystemExit

    def end(self) -> None:
        """Let the thread go on, stop the loop and wait for the thread; the loop stays open."""
        self.release.set()
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=60)


async def _watch(timeout: float, interval: float) -> LoopWatchdog:
    return start_loop_watchdog(timeout=timeout, interval=interval)


def _warnings(caplog: pytest.LogCaptureFixture, at_least: int = 0) -> list[str]:
    """Return the watch's warnings so far, once there are *at_least* of them (or 60 s passed)."""
    deadline = time.monotonic() + 60
    while True:
        said = [
            record.getMessage()
            for record in caplog.records
            if record.name == stall_watchdog.logger.name and record.levelname == "WARNING"
        ]
        if len(said) >= at_least or time.monotonic() > deadline:
            return said
        time.sleep(0.02)


def _is(event: threading.Event, local: dict[str, Any]) -> bool:
    """Match a call of a method of *event*: a *matching* of ``Pause``, bound with ``partial``."""
    return local["self"] is event


def _stand_in(done: threading.Event) -> None:
    done.wait(60)


def _stand_in_numbered(number: int | None) -> threading.Event | None:
    """Start a thread that got *number* and waits for the event returned.

    A thread that has ended leaves its number to a later one: to the
    next one on Linux, to one of the next few on macOS as a rule.  None
    when fifty threads in a row got other numbers.
    """
    for _ in range(50):
        done = threading.Event()
        thread = threading.Thread(target=_stand_in, args=(done,), daemon=True)
        thread.start()
        if thread.ident == number:
            return done
        done.set()
        thread.join()
    return None


def test_a_loop_that_does_not_answer_is_logged_with_the_frame_it_is_in(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A loop that answers is not mentioned; a stall is logged with its frame, then its end."""
    caplog.set_level(logging.WARNING, logger=stall_watchdog.logger.name)
    running = _LoopOnAThread()
    watchdog = running.watch(timeout=1.0)
    try:
        time.sleep(0.3)  # a few questions, each answered at once
        assert _warnings(caplog) == []
        running.block()
        assert len(_warnings(caplog, at_least=1)) == 1
        running.release.set()
        said = _warnings(caplog, at_least=2)
        gc.collect()
        local = running.local()  # while the watch goes on
    finally:
        watchdog.stop()
        running.end()
        running.loop.close()
    watchdog.thread.join(timeout=60)
    assert not watchdog.thread.is_alive()
    assert local is None, "the watch kept the frame it had looked at, and so its locals"
    assert len(said) == 2
    assert said[0].startswith("The event loop has not answered for 1.0s; its thread is at:\n")
    assert "in _wait_on_the_loop" in said[0]
    answered = re.fullmatch(r"The event loop answers again: it took (\d+\.\d)s", said[1])
    assert answered is not None
    # The stall is logged once the question is as old as the timeout; the answer came later.
    assert float(answered[1]) >= 1.0


def test_a_watch_stopped_during_a_stall_does_not_wait_for_its_end(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The frame is named, and the watch ends while the loop's thread still waits."""
    caplog.set_level(logging.WARNING, logger=stall_watchdog.logger.name)
    running = _LoopOnAThread()
    watchdog = running.watch(timeout=0.2)
    try:
        running.block()
        said = _warnings(caplog, at_least=1)
        watchdog.stop()
        watchdog.thread.join(timeout=60)
        assert not watchdog.thread.is_alive()
    finally:
        running.end()
        running.loop.close()
    assert len(said) == 1
    assert "in _wait_on_the_loop" in said[0]
    assert _warnings(caplog) == said


@pytest.mark.parametrize("close", [False, True], ids=["its thread ended", "it was closed"])
def test_a_loop_that_is_gone_with_a_question_unanswered_ends_its_watch(
    caplog: pytest.LogCaptureFixture, close: bool,
) -> None:
    """The loop's thread leaves the loop during a stall, then ends or closes the loop."""
    caplog.set_level(logging.WARNING, logger=stall_watchdog.logger.name)
    gone = _LoopOnAThread(close=close)
    watchdog = gone.watch(timeout=0.2)
    try:
        gone.block(leave=True)
        said = _warnings(caplog, at_least=1)
        gone.release.set()
        watchdog.thread.join(timeout=60)
        assert not watchdog.thread.is_alive()
        # With *close* the thread lives on until ``linger``: the closed loop ended the
        # watch.  Without, the loop is still open: the end of its thread did.
        assert gone.loop.is_closed() == close
    finally:
        gone.release.set()
        gone.linger.set()
        gone.thread.join(timeout=60)
        gone.loop.close()
    assert len(said) == 1
    assert "in _wait_on_the_loop" in said[0]
    assert _warnings(caplog) == said


def test_a_loop_closed_before_the_first_question_ends_its_watch(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A closed loop takes no question: the watch ends when it comes to ask."""
    caplog.set_level(logging.WARNING, logger=stall_watchdog.logger.name)
    closed = _LoopOnAThread()
    watchdog = closed.watch(timeout=0.2, interval=2.0)
    closed.end()
    closed.loop.close()
    watchdog.thread.join(timeout=60)
    assert not watchdog.thread.is_alive()
    assert _warnings(caplog) == []


def test_a_thread_that_got_the_number_of_the_loops_thread_is_not_taken_for_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The loop's thread has ended and a stand-in has its number: the watch ends, silent."""
    caplog.set_level(logging.WARNING, logger=stall_watchdog.logger.name)
    gone = _LoopOnAThread()
    watchdog = gone.watch(timeout=0.01)
    gone.block(leave=True)
    # The watch is held at the start of a look at its unanswered question (older than
    # the timeout by then); meanwhile the loop's thread ends and a stand-in gets its number.
    its_look = functools.partial(_is, watchdog._stopped)
    with Pause(threading.Event.is_set.__code__, its_look) as look:
        assert look.paused.wait(60)
        gone.release.set()
        gone.thread.join(timeout=60)
        done = _stand_in_numbered(gone.thread.ident)
    watchdog.thread.join(timeout=60)
    ended = not watchdog.thread.is_alive()
    gone.loop.close()
    if done is None:
        pytest.skip("no later thread got the number of the loop's thread")
    done.set()
    assert ended
    assert "in _stand_in" not in "\n".join(_warnings(caplog))
