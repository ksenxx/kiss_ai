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
"""

import subprocess
import sys

import pytest

# Bare token of this length takes several seconds under the quadratic
# pattern (measured 2.4 s for 20k chars on a 2026 server core).
_HOG_TOKEN_CHARS = 20_000

_HOG_SCRIPT = """
import re, sys, time
from kiss.server.stall_watchdog import start_stall_watchdog

def hog_the_gil():
    # The pre-fix _IMAGE_PATH_RE: a match attempt at every offset of the
    # token, each backtracking to its end.  Never releases the GIL.
    quadratic = re.compile(r"[^\\s\\"'`<>|:;,()\\[\\]{{}}]+\\.(?:png|jpe?g)")
    quadratic.search("A" * {chars})

watchdog = start_stall_watchdog(timeout={timeout}, interval=0.05)
assert watchdog is not None and watchdog.thread.daemon
time.sleep(0.2)  # the start armed the watchdog; a few heartbeats re-arm it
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
    _HOG_SCRIPT.partition("watchdog = ")[0]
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
    _HOG_SCRIPT.partition("watchdog = ")[0]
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
