# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a terminal tab's grace timer dies with the re-attach, not 60 s later.

:meth:`kiss.server.terminal_tab.TerminalService.viewer_gone` arms one
``threading.Timer`` (``GRACE_SECONDS``, 60 s) per shell the dropped
connection owned.  Before the fix the timer was never stored, so a page
that re-attached at once (``open`` with the same tab id) left the timer
thread sleeping until its 60 s ran out; a flaky connection reconnecting
every second piled up ~60 live threads per terminal tab, and ``shutdown``
left them all behind.  Now the session keeps its timer and cancels it
on re-attach and on hang-up, and a cancelled ``Timer`` exits at once.

Both tests fail on the old code: twenty disconnect/re-attach cycles
leave twenty extra threads alive, and a shut-down service with one
detached shell leaves one.

Two sibling fixes in ``browser_tab.py`` have no practical e2e test and
are recorded here instead:

* ``BrowserTabService.shutdown`` no longer calls ``loop.close()`` when
  the loop thread survived ``join(timeout=10)`` (``loop.close()`` raises
  ``RuntimeError: Cannot close a running event loop`` and aborted the
  rest of the daemon's ``stop_async``).  Reaching it needs a callback
  wedged for 10 s on the service's private loop, which only a test
  double could inject.
* ``open_for_agent`` / ``open_for_user`` wrap their coroutine in
  ``asyncio.wait_for(_OPEN_TIMEOUT)``, so a launch that outlives the 90 s
  the caller waits is cancelled instead of announcing a tab nobody asked
  for any more.  Demonstrating it needs a browser launch slower than
  90 s.
"""

from __future__ import annotations

import shlex
import sys
import threading
import time
from pathlib import Path

import pytest

from kiss.server.terminal_tab import TerminalService
from kiss.tests.server.test_terminal_tab_service import (  # noqa: F401 (autouse fixture)
    ConnPrinter,
    _bash_without_dotfiles,
    session_count,
)

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="terminal tabs need a pty",
)

_CYCLES = 20


def _timers_of(svc: TerminalService) -> list[threading.Timer]:
    """The live ``threading.Timer`` threads that will call back into *svc*."""
    return [
        t
        for t in threading.enumerate()
        if isinstance(t, threading.Timer) and getattr(t.function, "__self__", None) is svc
    ]


def _settled_timers(svc: TerminalService, timeout: float = 5.0) -> list[threading.Timer]:
    """Return *svc*'s live timers once there are none, or those left after *timeout*."""
    deadline = time.monotonic() + timeout
    while _timers_of(svc) and time.monotonic() < deadline:
        time.sleep(0.02)
    return _timers_of(svc)


def test_reattach_cancels_the_grace_timer_instead_of_leaking_its_thread(
    tmp_path: Path,
) -> None:
    printer = ConnPrinter()
    svc = TerminalService(printer)
    try:
        svc.open("tab-flaky", "conn-0", str(tmp_path), 80, 24)
        svc.input("tab-flaky", "conn-0", "echo ready-$((1+1))\n")
        printer.wait_for(lambda: "ready-2" in printer.output("tab-flaky"))

        for i in range(_CYCLES):
            svc.viewer_gone(f"conn-{i}")
            svc.open("tab-flaky", f"conn-{i + 1}", str(tmp_path), 80, 24)
        # One shell throughout: the re-attaches were all accepted.
        assert session_count(svc) == 1
        attached = [e for e in printer.of_type("terminalOpened") if e["attached"]]
        assert len(attached) == _CYCLES

        # A cancelled timer thread exits at once; a leaked one sleeps for
        # its 60 s (twenty of them before the fix).
        assert _settled_timers(svc) == []

        # The shell is still live and owned by the final connection.
        svc.input("tab-flaky", f"conn-{_CYCLES}", "echo still-$((20+2))\n")
        printer.wait_for(lambda: "still-22" in printer.output("tab-flaky"))
    finally:
        svc.shutdown()


def test_shutdown_cancels_the_grace_timer_of_a_detached_shell(tmp_path: Path) -> None:
    printer = ConnPrinter()
    svc = TerminalService(printer)
    try:
        svc.open("tab-gone", "conn-1", str(tmp_path), 80, 24)
        printer.wait_for(lambda: printer.of_type("terminalOpened", "conn-1"))
        svc.viewer_gone("conn-1")
    finally:
        svc.shutdown()
    assert session_count(svc) == 0
    printer.wait_for(lambda: printer.of_type("terminalExit"))
    # The 2 s hang-up kill timer runs out; the 60 s grace timer was
    # cancelled by the hang-up (before the fix it slept on for a minute).
    assert _settled_timers(svc) == []


def test_a_detached_shell_that_exits_takes_its_grace_timer_along(tmp_path: Path) -> None:
    """The pump's pop of an exited detached session cancels its grace timer (F11).

    A page that typed ``exit`` and went away before the shell was gone
    left the 60 s grace timer armed on a session nobody held any more.
    """
    printer = ConnPrinter()
    svc = TerminalService(printer)
    release = tmp_path / "release-exit"
    try:
        svc.open("tab-exit", "conn-1", str(tmp_path), 80, 24)
        printer.wait_for(lambda: printer.of_type("terminalOpened", "conn-1"))
        # The shell exits only once the test has seen the detach's timer
        # (or after a 30 s failsafe).
        marker = shlex.quote(str(release))
        svc.input(
            "tab-exit", "conn-1",
            f"for _ in $(seq 1500); do [ -e {marker} ] && break; sleep 0.02; done; exit\n",
        )
        svc.viewer_gone("conn-1")
        with svc._lock:
            grace = svc._sessions["tab-exit"].grace_timer
        assert grace is not None and _timers_of(svc) == [grace], "the detach armed the timer"
        release.touch()
        printer.wait_for(lambda: printer.of_type("terminalExit"))
        with svc._lock:
            assert "tab-exit" not in svc._sessions
        # No hang-up ran (the shell left on its own), so the grace timer
        # was the only one; the pump's pop cancelled it.
        assert _settled_timers(svc) == []
    finally:
        release.touch()
        svc.shutdown()


def test_stale_timer_firing_after_reattach_does_not_hang_up_a_later_disconnect(
    tmp_path: Path,
) -> None:
    """A timer already past ``cancel()`` must not expire a NEWER disconnect.

    ``Timer.cancel`` cannot stop a timer whose wait has elapsed and
    which is blocked on the service lock.  If the page re-attaches and
    drops again in that window, the stale timer finds ``detached_at``
    set once more; guarding on ``detached_at`` alone (as the first
    version of this fix did) then hung the shell up at once instead of
    ``GRACE_SECONDS`` after the second disconnect.  The stale timer's
    callback is run here directly, in the state it would observe.
    """
    printer = ConnPrinter()
    svc = TerminalService(printer)
    try:
        svc.open("tab-stale", "conn-1", str(tmp_path), 80, 24)
        printer.wait_for(lambda: printer.of_type("terminalOpened", "conn-1"))
        svc.viewer_gone("conn-1")
        with svc._lock:
            session = svc._sessions["tab-stale"]
            stale = session.grace_timer
        assert stale is not None
        svc.open("tab-stale", "conn-2", str(tmp_path), 80, 24)
        svc.viewer_gone("conn-2")
        with svc._lock:
            assert session.grace_timer is not stale
        # The stale timer's body, exactly as its thread would run it
        # once it gets the lock (this thread is not the session's
        # current grace timer either): it must stand down.
        svc._expire_detached(session)
        assert session_count(svc) == 1
        assert not session.hung_up
        # The shell is still live for the next re-attach.
        svc.open("tab-stale", "conn-3", str(tmp_path), 80, 24)
        svc.input("tab-stale", "conn-3", "echo alive-$((40+2))\n")
        printer.wait_for(lambda: "alive-42" in printer.output("tab-stale"))
    finally:
        svc.shutdown()
