# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `daemon` / `page_server` fixtures are imported from
# the service test module and re-exported for pytest)
"""A browser open cancelled during the user-agent mask leaves no browser behind.

``BrowserTabService._launch_new`` records the Playwright driver in
``self._playwright`` before the launch, and ``_launch`` records the
context only once ``_launch_new`` returns.  Between the two the
user-agent mask (``_mask_headless_user_agent``) awaits the browser
several times.  An abandoned open (``asyncio.wait_for(..., _OPEN_TIMEOUT)``)
whose cancellation landed on one of those awaits used to escape the
cleanup ``try`` around the launch: the driver stayed in
``self._playwright`` with its browser holding the profile directory and
no ``_context`` to close it.  The next open then replaced
``self._playwright`` with a second driver (the first one leaked for the
daemon's lifetime) and its launch failed on the profile the leaked
browser still held.

The test drives the service's private loop directly: it starts the real
launch, cancels it from the loop as the launch enters
``_mask_headless_user_agent`` (observed with :class:`Pause`, no test
double; the cancel lands at the mask's first suspension) and checks
that the driver is gone and a following open works.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import signal
import sys
import threading
from typing import Any

import pytest

from kiss.server.browser_tab import BrowserTabService
from kiss.tests.server.conftest import ensure_loop
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_audit1005_browser_tab_lifecycle import (
    _driver_processes,
    _suspended_in,  # noqa: F401 - re-exported for test_browser_tab_sweep1026
)
from kiss.tests.server.test_browser_tab_service import (
    _PLAYWRIGHT_CACHE,
    _events,
    _wait,
    daemon,  # noqa: F401 - pytest fixture
    page_server,  # noqa: F401 - pytest fixture
)


class _CancelInMask:
    """One real launch, cancelled from the loop the first time it enters the user-agent mask.

    The *matching* of a :class:`Pause` on ``_mask_headless_user_agent``:
    it runs on the service's loop thread as the mask starts, schedules
    the launch task's cancellation for the moment the mask's step
    suspends (and, with *stall*, stops the driver through its process
    handle first), and lets the mask go on.
    """

    def __init__(self, service: Any, stall: bool) -> None:
        self.service = service
        self.stall = stall
        self.task: asyncio.Task[Any] | None = None
        self.driver: asyncio.subprocess.Process | None = None
        self.fired = threading.Event()

    async def run(self) -> Any:
        """Launch on the service's loop and return the launch's result."""
        task = self.task = asyncio.ensure_future(self.service._launch())
        return await task

    def __call__(self, _frame_locals: dict[str, Any]) -> bool:
        if self.task is None or self.fired.is_set():
            return False
        if self.stall:
            driver = self.driver = self.service._playwright._impl_obj._connection._transport._proc
            driver.send_signal(signal.SIGSTOP)
        self.task.get_loop().call_soon(self.task.cancel)
        self.fired.set()
        return False


def _kill_if_running(proc: asyncio.subprocess.Process) -> None:
    """Kill *proc* unless it has exited (on its loop, which reaps it)."""
    if proc.returncode is None:
        proc.kill()


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
@pytest.mark.parametrize(
    "stalled",
    [False, pytest.param(True, marks=pytest.mark.skipif(sys.platform == "win32", reason="POSIX"))],
)
def test_an_open_cancelled_in_the_user_agent_mask_stops_the_driver_and_frees_the_profile(
    daemon: Any, page_server: str, stalled: bool
) -> None:
    """The abandoned launch leaves no driver, one that answers no more (*stalled*) included.

    Such a driver's stop was waited for and then given up: it stayed,
    with the browser it had launched and the profile that browser held.
    It is killed now, and the browser exits with it.
    """
    server, printer = daemon
    service = server.browser_tabs
    drivers_before = _driver_processes()
    loop = ensure_loop(service)
    cancel = _CancelInMask(service, stalled)
    try:
        with Pause(BrowserTabService._mask_headless_user_agent.__code__, cancel):
            with pytest.raises(concurrent.futures.CancelledError):
                asyncio.run_coroutine_threadsafe(cancel.run(), loop).result(60)
        assert cancel.fired.is_set(), "the launch ended without reaching the user-agent mask"

        # The abandoned launch took its driver (and the browser it launched) with it.
        assert service._context is None
        assert service._playwright is None
        _wait(lambda: _driver_processes() == drivers_before, "driver exit")
    finally:
        # Only alive when the fix regressed: a stopped driver must not outlive the test.
        if cancel.driver is not None:
            loop.call_soon_threadsafe(_kill_if_running, cancel.driver)

    # The profile is free again: the next open launches and streams a tab.
    server._handle_command({"type": "browserOpen", "url": page_server, "connId": "c1"})
    opened = _wait(lambda: _events(printer, "openBrowserTab"), "tab opened", 90)
    assert opened and not _events(printer, "browserError", connId="c1")
    assert service._playwright is not None and service._context is not None
