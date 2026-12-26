# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `daemon` / `page_server` fixtures are imported from
# the service test module and re-exported for pytest)
"""A browser that does not exit on ``Browser.close`` must not wedge the service.

Closing the last Browser tab tears the browser down under the lifecycle
lock (``_launch_lock``): ``_on_page_closed`` -> ``_teardown_locked`` ->
``context.close()``.  For a persistent context Playwright's driver answers
that by sending ``Browser.close`` and then waiting for the browser
*process* to exit, with no deadline of its own.  That await used to be
unbounded, so a Chromium that never exits (here: ``SIGSTOP`` just after it
closed the page) kept the lock forever: every later open queued behind it
and failed after ``_OPEN_TIMEOUT``, and the feature was dead until the
daemon restarted.

The test does exactly that to a real Chromium, held (:class:`Pause`) at
the entry of the teardown's ``_end_browser`` while it freezes it, and
checks that the lock is released within the teardown bounds (the browser close gives up, the
driver stop kills the frozen browser) and that a new tab opens in a fresh
browser afterwards.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import os
import select
import signal
from typing import Any

import pytest

from kiss.server.browser_tab import _TEARDOWN_TIMEOUT, _end_browser
from kiss.tests.server.pause import Pause, on_thread
from kiss.tests.server.test_browser_tab_service import (
    _PLAYWRIGHT_CACHE,
    _events,
    _wait,
    daemon,  # noqa: F401 - pytest fixture
    page_server,  # noqa: F401 - pytest fixture
)

PINNABLE = hasattr(os, "pidfd_open") and os.path.isdir("/proc/self")
"""Whether a browser can be pinned (:class:`PinnedBrowser`): Linux pidfds and procfs."""


class PinnedBrowser:
    """The Chromium browser process behind a service's context, pinned by a pidfd.

    Every signal goes through the pidfd: once the browser is reaped it
    fails (``ProcessLookupError``) instead of reaching a process that
    reused the pid.  The pidfd turns readable once the browser exited.
    """

    def __init__(self, pid: int, fd: int) -> None:
        self.pid = pid
        self.fd = fd

    def send(self, sig: signal.Signals) -> None:
        """Send *sig* to the pinned browser."""
        signal.pidfd_send_signal(self.fd, sig)

    def exited(self) -> bool:
        """Whether the pinned browser has exited (a zombie or reaped)."""
        poller = select.poll()  # not ``select.select``: it refuses descriptors past 1023
        poller.register(self.fd, select.POLLIN)
        return bool(poller.poll(0))

    def stopped(self) -> bool:
        """Whether the pinned browser is in the stopped (``T``) state.

        ``/proc/<pid>`` is the pinned browser's as long as the pidfd shows
        it alive after the read: its pid cannot be reused before it exits.
        """
        try:
            with open(f"/proc/{self.pid}/stat") as f:
                state = f.read().rsplit(")", 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError):  # reaped between open and read
            return False
        return state == "T" and not self.exited()

    def end(self) -> None:
        """Kill the browser unless it exited, and close the pidfd."""
        try:
            if not self.exited():
                self.send(signal.SIGKILL)
        except ProcessLookupError:
            pass
        finally:
            os.close(self.fd)


async def _browser_pid(session: Any) -> int:
    info = await session.send("SystemInfo.getProcessInfo")
    return next(int(p["id"]) for p in info["processInfo"] if p["type"] == "browser")


async def _pin(service: Any) -> PinnedBrowser:
    with contextlib.ExitStack() as on_failure:
        session = await service._context.browser.new_browser_cdp_session()
        try:
            pid = await _browser_pid(session)
            fd = os.pidfd_open(pid)
            on_failure.callback(os.close, fd)
            # The live session still names *pid* with the pidfd open: the
            # pidfd is that browser's, not a process that reused its pid.
            assert await _browser_pid(session) == pid, "the browser changed while being pinned"
        finally:
            await session.detach()
        on_failure.pop_all()
    return PinnedBrowser(pid, fd)


def pin_browser(service: Any) -> PinnedBrowser:
    """Pin the Chromium browser behind *service*'s context; :meth:`PinnedBrowser.end` it."""
    return asyncio.run_coroutine_threadsafe(_pin(service), service._loop).result(30)


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
@pytest.mark.skipif(not PINNABLE, reason="needs Linux pidfds and procfs")
def test_browser_that_never_exits_releases_the_lifecycle_lock(
    daemon: Any, page_server: str
) -> None:
    server, printer = daemon
    service = server.browser_tabs
    server._handle_command({"type": "browserOpen", "url": page_server, "connId": "c1"})
    tab_id = _wait(lambda: _events(printer, "openBrowserTab"), "tab opened", 90)[-1]["tab_id"]
    browser = pin_browser(service)
    try:
        # Close the only tab.  The page closes; its close event starts the
        # teardown, held at the entry of ``_end_browser`` (under the
        # lifecycle lock, before the context close) while the browser is
        # frozen: its exit on the Browser.close sent next never comes.
        with Pause(_end_browser.__code__, functools.partial(on_thread, service._thread)) as end:
            service.close(tab_id)
            assert end.paused.wait(30), "the teardown never reached _end_browser"
            assert _events(printer, "closeBrowserTab", tab_id=tab_id), "tab not withdrawn"
            assert service._context is None and service._launch_lock.locked()
            browser.send(signal.SIGSTOP)
            _wait(browser.stopped, "browser frozen", 10)

        # The lock is released without the browser's cooperation: the
        # browser close gives up after its bound, and stopping the driver
        # makes it kill the browser whose close is still pending.
        _wait(
            lambda: not service._launch_lock.locked(),
            "lifecycle lock released",
            2 * _TEARDOWN_TIMEOUT + 5,
        )
        assert service._playwright is None and not service._pages
        _wait(browser.exited, "frozen browser killed", 5)
    finally:
        # Only alive here when the fix regressed: do not leave it behind.
        browser.end()

    # A new open launches a fresh browser instead of queueing behind the lock.
    printer.emitted.clear()
    server._handle_command({"type": "browserOpen", "url": page_server, "connId": "c2"})
    answered = _wait(
        lambda: _events(printer, "openBrowserTab") or _events(printer, "browserError", connId="c2"),
        "reopen answered",
        90,
    )
    assert answered[-1]["type"] == "openBrowserTab", answered[-1]
    assert answered[-1]["tab_id"] != tab_id
    new_browser = pin_browser(service)
    os.close(new_browser.fd)  # only its pid is looked at: it stays the service's browser
    assert new_browser.pid != browser.pid
    assert not service._launch_lock.locked()
