# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `daemon` / `page_server` fixtures are imported from
# test_browser_tab_service and re-bound as test parameters)
"""E2E: browser-tab lifecycle races (audit 2026-10-05, scope H).

Two races in :class:`kiss.server.browser_tab.BrowserTabService`:

* A browser that fails to launch used to leave the Playwright driver
  (a ``node`` child process) running: ``_launch_new`` started the
  driver before the launch and never stopped it on failure, and the
  next open started another one.  The service must stop the driver
  with the failed launch, so retries do not pile drivers up.
* Closing the last tab while another tab is being created tore the
  browser down under the ``new_page()`` call, which then failed and
  the user saw a ``browserError`` instead of the tab.  The teardown
  must wait while a page is being created.  Headed Chromium also
  drops the close of a window's only tab sent while another tab is
  being created (``page.close()`` never returned, the old tab stayed):
  the service sends the close only once the creation settled.
* A tab closed while its page was still loading reported the aborted
  navigation as a ``browserError``; a close is no error.

All run a real browser (or a real "browser" that exits at once)
through the daemon's command catalog, as ``test_browser_tab_service``
does.
"""

from __future__ import annotations

import asyncio
import http.server
import os
import shutil
import stat
import subprocess
import threading
from pathlib import Path
from typing import Any, cast

import pytest

from kiss.tests.server.test_browser_tab_service import (
    _PLAYWRIGHT_CACHE,
    _events,
    _wait,
    daemon,  # noqa: F401 - pytest fixture
    page_server,  # noqa: F401 - pytest fixture
)


def _driver_processes() -> int | None:
    """Count this process's Playwright driver children; ``None`` without ``ps``.

    ``-ww``: procps ``ps`` honours the ``COLUMNS=80`` that GNU readline
    exports into a terminal-less pytest session and would cut
    ``run-driver`` off the driver's long command line.  A ``ps`` that
    fails or hangs fails the census (and the test) rather than count 0.
    """
    ps = shutil.which("ps")
    if os.name != "posix" or ps is None:
        return None
    listing = subprocess.run(
        [ps, "-A", "-ww", "-o", "ppid=,args="],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout
    me = str(os.getpid())
    return sum(
        1 for line in listing.splitlines() if line.split(None, 1)[0] == me and "run-driver" in line
    )


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_a_failed_launch_stops_the_playwright_driver(
    daemon: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, printer = daemon
    service = server.browser_tabs
    fake = tmp_path / "not-a-browser"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("KISS_BROWSER", str(fake))
    monkeypatch.setenv("KISS_HEADLESS", "1")
    # No bundled Chromium to fall back to either: the launch fails for good.
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "no-browsers"))
    drivers_before = _driver_processes()

    for conn_id in ("c1", "c2"):
        server._handle_command({"type": "browserOpen", "url": "", "connId": conn_id})
        _wait(lambda: _events(printer, "browserError", connId=conn_id), "launch error", 60)
        # The driver started for the failed launch is stopped with it ...
        assert service._playwright is None
        # ... so no driver process is left behind for the next attempt.
        _wait(lambda: _driver_processes() == drivers_before, "driver exit")
    assert not _events(printer, "openBrowserTab")


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_a_shutdown_during_the_launch_keeps_the_launch_error(
    daemon: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A teardown during the launch waits for it; the launch's own error is reported.

    Launch and teardown share the lifecycle lock (audit 2026-10-12), so
    the teardown runs once the launch has failed and finds nothing to
    stop; before, it stopped the driver under the launch and the error
    said "closed".
    """
    server, printer = daemon
    service = server.browser_tabs
    slow = tmp_path / "slow-browser"
    slow.write_text("#!/bin/sh\nsleep 5\nexit 1\n")
    slow.chmod(slow.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("KISS_BROWSER", str(slow))
    monkeypatch.setenv("KISS_HEADLESS", "1")
    # The bundled Chromium the service falls back to is missing as well.
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "no-browsers"))
    # Relative, as in the test above: the count is of every driver child of
    # this pytest process, not only the service's.
    drivers_before = _driver_processes()
    server._handle_command({"type": "browserOpen", "url": "", "connId": "c1"})
    _wait(lambda: service._playwright is not None, "driver started")
    assert service._loop is not None
    asyncio.run_coroutine_threadsafe(service._teardown(announce=True), service._loop).result(30)
    err = _wait(lambda: _events(printer, "browserError", connId="c1"), "launch error")[0]
    assert "Executable doesn't exist" in err["text"] and "NoneType" not in err["text"]
    assert service._playwright is None
    _wait(lambda: _driver_processes() == drivers_before, "driver exit")


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
@pytest.mark.parametrize("close_first", [False, True], ids=["open-then-close", "close-then-open"])
def test_closing_the_last_tab_next_to_another_open_keeps_the_new_tab(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch, close_first: bool
) -> None:
    """Open the next tab and close the current one back to back, in either order.

    Opened first, the close lands while the new page is still being
    created; closed first (*close_first*, once the first tab has loaded),
    the open lands right behind the close.
    """
    server, printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server._handle_command({"type": "browserOpen", "url": page_server, "connId": "c1"})
    current = _wait(lambda: _events(printer, "openBrowserTab"), "first tab", 90)[0]["tab_id"]
    if close_first:
        _wait(lambda: _events(printer, "browserState", tab_id=current, title="Tall"), "loaded")
    seen = {current}
    for _ in range(6):
        open_cmd = {"type": "browserOpen", "url": page_server, "connId": "c1"}
        close_cmd = {"type": "browserClose", "tab_id": current, "connId": "c1"}
        for cmd in (close_cmd, open_cmd) if close_first else (open_cmd, close_cmd):
            server._handle_command(cmd)
        _wait(lambda: _events(printer, "closeBrowserTab", tab_id=current), "old tab closed")
        # The event log is cumulative: the new tab is the one not announced before.
        opened = _wait(
            lambda: [e for e in _events(printer, "openBrowserTab") if e["tab_id"] not in seen],
            "new tab",
        )
        current = opened[-1]["tab_id"]
        seen.add(current)
        _wait(lambda: _events(printer, "browserState", tab_id=current, title="Tall"), "state")
        assert not _events(printer, "browserError")
        assert set(service._pages) == {current}


def _suspended_in(task: asyncio.Task[Any], name: str) -> bool:
    """Return True when *task*'s coroutine chain is awaiting inside the coroutine *name*."""
    coro: Any = task.get_coro()
    while coro is not None:
        code = getattr(coro, "cr_code", None)
        if code is not None and code.co_name == name:
            return True
        coro = getattr(coro, "cr_await", None)
    return False


async def _opening() -> bool:
    """Whether a task of the running loop is still inside ``BrowserTabService._open``."""
    return any(_suspended_in(task, "_open") for task in asyncio.all_tasks())


class _StallingServer(http.server.ThreadingHTTPServer):
    """Pages whose response never comes: their navigation only ends by a close.

    ``arrived[path]`` is set once a request for *path* reached the server;
    every response is held until ``release`` (set by the fixture's cleanup).
    """

    def __init__(self, paths: tuple[str, ...]) -> None:
        super().__init__(("127.0.0.1", 0), _StallingPage)
        self.arrived = {path: threading.Event() for path in paths}
        self.release = threading.Event()

    def url(self, path: str) -> str:
        """The address of the stalling page *path*."""
        return f"http://127.0.0.1:{self.server_address[1]}{path}"


class _StallingPage(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - http.server API
        server = cast(_StallingServer, self.server)
        arrived = server.arrived.get(self.path)
        if arrived is not None:
            arrived.set()
        server.release.wait(20)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        return


@pytest.fixture
def stalling_server() -> Any:
    httpd = _StallingServer(("/closed", "/shutdown"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.release.set()
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_closing_a_tab_still_loading_is_no_error(
    daemon: Any, page_server: str, stalling_server: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The aborted navigation of a tab closed mid-load is not reported, whoever closes it."""
    server, printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server._handle_command({"type": "browserOpen", "url": page_server, "connId": "c1"})
    first = _wait(lambda: _events(printer, "openBrowserTab"), "first tab", 90)[0]["tab_id"]
    _wait(lambda: _events(printer, "browserState", tab_id=first, title="Tall"), "loaded")
    # The second tab's navigation stalls in the server; closing the tab
    # aborts it (Playwright: "frame was detached").
    server._handle_command(
        {"type": "browserOpen", "url": stalling_server.url("/closed"), "connId": "c1"}
    )
    stalled = _wait(
        lambda: [e for e in _events(printer, "openBrowserTab") if e["tab_id"] != first],
        "stalled tab",
    )[0]["tab_id"]
    assert stalling_server.arrived["/closed"].wait(30), "the stalled load never started"
    server._handle_command({"type": "browserClose", "tab_id": stalled, "connId": "c1"})
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=stalled), "closed")
    # The aborted goto has surfaced once its open has ended.
    assert service._loop is not None
    _wait(
        lambda: not asyncio.run_coroutine_threadsafe(_opening(), service._loop).result(10),
        "aborted open ended",
    )
    assert not _events(printer, "browserError")
    assert set(service._pages) == {first}
    # A stopping daemon closes every tab too: it tells the surfaces,
    # then has the browser exit, which aborts a load the same way.
    server._handle_command(
        {"type": "browserOpen", "url": stalling_server.url("/shutdown"), "connId": "c1"}
    )
    assert stalling_server.arrived["/shutdown"].wait(30), "the second stalled load never started"
    service.shutdown()
    assert not _events(printer, "browserError")
    opened = {e["tab_id"] for e in _events(printer, "openBrowserTab")}
    assert {e["tab_id"] for e in _events(printer, "closeBrowserTab")} == opened
