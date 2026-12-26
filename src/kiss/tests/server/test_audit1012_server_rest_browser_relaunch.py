# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `daemon` / `page_server` fixtures are imported from
# the service test module and re-exported for pytest)
"""Closing a browser tab right after it opened, with or without a reopen.

Two things used to go wrong in ``BrowserTabService``:

* Chromium now and then swallows the close of a page whose navigation is
  committing (a tab closed right after it was announced): Playwright's
  ``page.close()`` never returned, ``_on_page_closed`` never ran, the
  page stayed in ``_pages`` unseen by every surface (the client drops a
  tab it closed at once) and kept the browser alive for good.  The
  service now bounds the close and closes such a page through the
  DevTools ``Page.close`` command.

* A reopen racing the teardown of the last tab launched a second
  browser on the profile the first one still held, and the first
  context's ``close`` event then tore down what the second launch had
  stored.  Launch, page creation, page close and teardown now share one
  lock on the private loop, and a stale context-close event is ignored.

Both are timing-dependent in the browser (the swallowed close hits
roughly one close in ten here), so each test repeats its round.
"""

from __future__ import annotations

import asyncio
import functools
from typing import Any

import pytest

from kiss.tests.server.test_browser_tab_service import (
    _PLAYWRIGHT_CACHE,
    _events,
    _wait,
    daemon,  # noqa: F401 - pytest fixture
    page_server,  # noqa: F401 - pytest fixture
)


def _open(server: Any, printer: Any, url: str, conn: str, open_id: str) -> dict[str, Any]:
    """Open *url* for *conn* and return the answer to this open (the focused announcement)."""
    server._handle_command({"type": "browserOpen", "url": url, "connId": conn, "openId": open_id})
    answered = _wait(
        lambda: (
            _events(printer, "openBrowserTab", openId=open_id)
            or _events(printer, "browserError", connId=conn)
        ),
        f"open {open_id} answered",
        90,
    )
    answer: dict[str, Any] = answered[-1]
    assert answer["type"] == "openBrowserTab", answer
    return answer


async def _lifecycle_step(service: Any) -> None:
    async with service._launch_lock:
        pass


def _settle(service: Any) -> None:
    """Wait until every lifecycle step queued on the service's lock so far has run.

    ``asyncio.Lock`` is first come, first served: a step taken after
    them runs once they have ended (a late close event's teardown too).
    """
    assert service._loop is not None
    asyncio.run_coroutine_threadsafe(_lifecycle_step(service), service._loop).result(60)


def _teardown_tasks(service: Any) -> list[asyncio.Task[Any]]:
    """The context-close teardowns of *service* not ended yet (call on its loop)."""
    code = type(service)._teardown.__code__
    return [t for t in asyncio.all_tasks() if getattr(t.get_coro(), "cr_code", None) is code]


def _note_pages(service: Any, seen: list[set[str]], _task: asyncio.Task[Any]) -> None:
    seen.append(set(service._pages))


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_closing_a_tab_right_after_it_opened_always_closes_it(
    daemon: Any, page_server: str
) -> None:
    server, printer = daemon
    service = server.browser_tabs
    for round_no in range(10):
        conn = f"c{round_no}"
        printer.emitted.clear()
        tab_id = _open(server, printer, page_server, conn, f"open-{round_no}")["tab_id"]
        # The navigation is still committing: the close may be swallowed.
        server._handle_command({"type": "browserClose", "tab_id": tab_id, "connId": conn})
        _wait(
            lambda: _events(printer, "closeBrowserTab", tab_id=tab_id),
            f"round {round_no}: tab {tab_id} closed",
            15,
        )
        # Its page is gone, so the last tab's close tears the browser down.
        _wait(lambda: service._playwright is None, f"round {round_no}: browser torn down", 15)
        assert not service._pages


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_reopening_right_after_the_last_tab_closed_opens_a_tab_that_stays(
    daemon: Any, page_server: str
) -> None:
    server, printer = daemon
    service = server.browser_tabs
    for round_no in range(4):
        conn = f"c{round_no}"
        tab_id = _open(server, printer, page_server, conn, f"open-{round_no}")["tab_id"]
        # Close the last tab and reopen at once, before the teardown is done.
        server._handle_command({"type": "browserClose", "tab_id": tab_id, "connId": conn})
        new_tab = _open(server, printer, page_server, conn, f"reopen-{round_no}")["tab_id"]
        assert new_tab != tab_id
        # The new tab is not withdrawn by the old browser's close event.
        _settle(service)
        assert not _events(printer, "closeBrowserTab", tab_id=new_tab)
        assert not _events(printer, "browserError", connId=conn)
        printer.emitted.clear()
        server._handle_command({"type": "browserClose", "tab_id": new_tab, "connId": conn})
        # Closing it tears the browser down: no page the surfaces do not
        # show is left behind keeping it alive.
        _wait(lambda: service._playwright is None, f"round {round_no}: browser torn down", 30)
        assert not service._pages


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed")
def test_a_context_close_queued_behind_a_reopen_leaves_the_new_browser_alone(
    daemon: Any, page_server: str
) -> None:
    """A context-close teardown that runs after a reopen's launch must find its context gone.

    The browser exits on its own while a lifecycle step holds the lock
    (the close of a last tab, which makes a headed browser exit): its
    page-close event, the reopen the user clicks right then, and its
    context-close event queue behind the lock in that order.  The page
    close tears the old browser down and the reopen launches a new one;
    the context-close teardown, scheduled while its context was still
    current, used to tear that new browser down (V9).
    """
    server, printer = daemon
    service = server.browser_tabs
    tab_id = _open(server, printer, page_server, "c1", "first")["tab_id"]
    _wait(lambda: _events(printer, "browserState", tab_id=tab_id, title="Tall"), "loaded")
    printer.emitted.clear()
    seen: list[set[str]] = []  # the tabs open when the context-close teardown ended

    async def exit_behind_the_lock() -> None:
        context, page = service._context, service._pages[tab_id].page
        assert context is not None
        page.on("close", lambda _page: service.open(page_server, "c2", "reopen"))
        lock = service._launch_lock
        async with lock:
            await context.close()
            # The page close, the reopen and the context-close teardown
            # reach the lock while this step holds it.
            async with asyncio.timeout(30):
                while not _teardown_tasks(service) or len(lock._waiters or ()) < 3:
                    await asyncio.sleep(0.02)
            [teardown] = _teardown_tasks(service)
            teardown.add_done_callback(functools.partial(_note_pages, service, seen))

    assert service._loop is not None
    asyncio.run_coroutine_threadsafe(exit_behind_the_lock(), service._loop).result(60)
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "old tab withdrawn")
    answered = _wait(
        lambda: (
            _events(printer, "openBrowserTab", openId="reopen")
            or _events(printer, "browserError", connId="c2")
        ),
        "reopen answered",
        90,
    )
    assert answered[-1]["type"] == "openBrowserTab", answered[-1]
    new_tab = answered[-1]["tab_id"]
    _wait(lambda: _events(printer, "browserState", tab_id=new_tab, title="Tall"), "reloaded")
    # The queued teardown ran after the reopen's launch and left its tab alone.
    _wait(lambda: seen, "the context-close teardown ended", 60)
    assert seen == [{new_tab}], seen
    assert not _events(printer, "closeBrowserTab", tab_id=new_tab)
    assert not _events(printer, "browserError")
    assert set(service._pages) == {new_tab} and service._context is not None
