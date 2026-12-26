# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a page that closes while being attached never becomes a ghost browser tab.

``BrowserTabService._register`` attaches a CDP session to a new page,
asks ``Target.getTargetInfo`` for its target id and only then wires the
page's ``close`` listener.  Playwright's pipe transport dispatches every
message it has buffered without yielding, so the page's ``close`` can be
delivered, with no listener yet, between the ``getTargetInfo`` reply and
the attach coroutine resuming.  Before the fix the service then completed
and announced a record for a page that was already gone: ``_pages`` kept
it forever, every connecting client was told about it, and nothing could
close it (``page.close()`` on a closed page returns silently), so the
"last tab closes the browser" rule never fired either.

The test drives a REAL headless Chromium through the real service.  It
forces the race instead of hoping for it: the service loop is held
(``kiss.tests.server.pause``) as it starts to dispatch the driver's
reply to the service's ``getTargetInfo`` for the popup, and only then is
the popup closed (its opener closes it when a request to a local server
is answered).  Once the close has had time to reach the pipe the loop
goes on: the reply is dispatched, and the ``close`` event behind it
before the attach coroutine resumes.

A round counts as a hit only when the service drops the popup at the
check after its attach (it logs "page closed while attaching"); a popup
that closed before its ``getTargetInfo`` was answered fails the attach
instead and proves nothing.  Every round checks that no tab is left open,
which catches a ghost whether or not that round hit.  A host too loaded
for any of ``_MAX_ROUNDS`` rounds to hit skips the test: the window was
not observed, which is not a regression.
"""

from __future__ import annotations

import asyncio
import functools
import http.server
import logging
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from playwright._impl._connection import Connection
from playwright.async_api import Page

from kiss.agents.sorcar import web_stealth
from kiss.server.browser_tab import BrowserTabService
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.conftest import ensure_loop
from kiss.tests.server.pause import Pause

_PLAYWRIGHT_CACHE = Path.home() / ".cache" / "ms-playwright"
_MAX_ROUNDS = 10
# How long the held loop waits after the popup's close was asked for:
# time for the browser and the driver to put the ``close`` in the pipe.
_CLOSE_SETTLE_S = 0.5


class _Printer(MemoryPrinter):
    """A real printer that also keeps every event the service broadcasts, in order."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []
        self.lock = threading.Lock()

    def broadcast(self, event: dict[str, Any]) -> None:
        with self.lock:
            self.events.append(dict(event))
        super().broadcast(event)

    def of_type(self, kind: str) -> list[dict[str, Any]]:
        with self.lock:
            return [e for e in self.events if e["type"] == kind]


def _wait_for(predicate: Any, timeout: float = 60.0, what: str = "the browser") -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


class _Gate(http.server.ThreadingHTTPServer):
    """A local site: ``/close`` is answered once :attr:`release` is set, ``/closed`` sets
    :attr:`closed`."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _GateHandler)
        self.release = threading.Event()
        self.closed = threading.Event()
        self.url = f"http://127.0.0.1:{self.server_address[1]}"


class _GateHandler(http.server.BaseHTTPRequestHandler):
    server: _Gate  # pyright: ignore[reportIncompatibleVariableOverride]

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if self.path == "/close":
            self.server.release.wait(30)
        elif self.path == "/closed":
            self.server.closed.set()
        data = b"<html><body>opener</body></html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        return


def _popup_info_reply(opener_target: str, frame_locals: dict[str, Any]) -> bool:
    """Match the reply to ``Target.getTargetInfo`` for a page *opener_target* opened.

    A *matching* of :class:`Pause` on ``Connection.dispatch``, bound with ``partial``.
    """
    reply = frame_locals["msg"].get("result")
    result = reply.get("result") if isinstance(reply, dict) else None
    info = result.get("targetInfo") if isinstance(result, dict) else None
    return isinstance(info, dict) and info.get("openerId") == opener_target


async def _open_popup(opener: Page, gate: _Gate) -> None:
    """Open a popup from *opener* that closes once *gate* is released."""
    await opener.evaluate(
        """url => {
            const w = window.open('about:blank');
            fetch(url + '/close').then(() => { w.close(); fetch(url + '/closed'); });
        }""",
        gate.url,
    )


def _attachments_settled(svc: BrowserTabService) -> bool:
    """Whether every page the service reserved a record for is attached or forgotten."""
    with svc._lock:
        return all(rec.attached.is_set() for rec in svc._by_page.values())


def _popup_closed_at_its_attach(
    svc: BrowserTabService, loop: asyncio.AbstractEventLoop, opener: Any, gate: _Gate
) -> None:
    """Open a popup from *opener* and close it while its ``getTargetInfo`` reply is held.

    Returns once the service has settled the popup's attachment.
    """
    gate.release.clear()
    gate.closed.clear()
    matching = functools.partial(_popup_info_reply, opener.target_id)
    with Pause(Connection.dispatch.__code__, matching) as held:
        opened = asyncio.run_coroutine_threadsafe(_open_popup(opener.page, gate), loop)
        held.paused.wait(30)
        gate.release.set()
        gate.closed.wait(30)
        time.sleep(_CLOSE_SETTLE_S)
        held.release()
        opened.result(30)
    _wait_for(functools.partial(_attachments_settled, svc), what="the popup's attachment")


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    if not _PLAYWRIGHT_CACHE.is_dir():
        pytest.skip("Playwright browsers are not installed")
    monkeypatch.setenv("KISS_HEADLESS", "1")
    printer = _Printer()
    svc = BrowserTabService(printer, tmp_path / "profile")
    try:
        yield svc, printer
    finally:
        svc.shutdown()
        web_stealth.stop_virtual_display()


@pytest.fixture
def gate() -> Any:
    server = _Gate()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server
    finally:
        server.release.set()
        server.shutdown()
        server.server_close()


def _open_opener(
    svc: BrowserTabService, url: str = "about:blank"
) -> tuple[Any, asyncio.AbstractEventLoop]:
    """Open the opener tab and return its record once its navigation has committed.

    ``svc.open()`` returns at once and announces the tab *before* the
    initial ``goto``; evaluating in the page at that point can be cut
    short by the pending navigation ("Execution context was destroyed"),
    which actually happens on a single CPU.  Awaiting ``_open`` itself
    keeps the real announcements and waits for the committed navigation.
    """
    loop = ensure_loop(svc)
    asyncio.run_coroutine_threadsafe(svc._open(url, "c1"), loop).result(60)
    with svc._lock:
        (opener_rec,) = svc._pages.values()
    return opener_rec, loop


def test_popup_closed_during_attach_is_not_announced_and_not_kept(
    service: Any, gate: _Gate, caplog: pytest.LogCaptureFixture
) -> None:
    svc, printer = service
    caplog.set_level(logging.DEBUG, logger="kiss.server.browser_tab")
    opener_rec, loop = _open_opener(svc, gate.url + "/")
    for _ in range(_MAX_ROUNDS):
        _popup_closed_at_its_attach(svc, loop, opener_rec, gate)
        # Nothing but the opener is kept, whether the popup closed during
        # its attach (never announced) or outlived it (announced, then
        # closed normally): no client is left with a tab it cannot close.
        _wait_for(
            functools.partial(_only_kept, svc, printer, opener_rec.tab_id),
            timeout=10,
            what="every popup to be forgotten or closed (a ghost tab is never closed)",
        )
        assert [e["tab_id"] for e in svc.open_events()] == [opener_rec.tab_id]
        if any("page closed while attaching" in r.getMessage() for r in caplog.records):
            return
    pytest.skip("no round closed the popup between its getTargetInfo reply and the check")


def _only_kept(svc: BrowserTabService, printer: _Printer, tab_id: str) -> bool:
    """Whether *tab_id* is the only tab the service keeps and the surfaces were told of.

    The registry first: a popup is in it from its reservation until it
    is forgotten or closed, and announced (then closed) only while there,
    so once it has left the registry the surfaces have heard the last of
    it as soon as they show it closed.
    """
    with svc._lock:
        if list(svc._pages) != [tab_id]:
            return False
    return _left_open(printer) == {tab_id}


def _left_open(printer: _Printer) -> set[str]:
    """The tabs the surfaces were last told are open."""
    left: set[str] = set()
    with printer.lock:
        for event in printer.events:
            if event["type"] == "openBrowserTab":
                left.add(event["tab_id"])
            elif event["type"] == "closeBrowserTab":
                left.discard(event["tab_id"])
    return left


async def _attach_in_flight(_svc: BrowserTabService, page: Page) -> None:
    """Return while the service's attachment of *page* waits for its last reply.

    The CDP session attached here is queued right behind the service's
    own, so when it is there the service's ``Target.getTargetInfo`` is
    on its way.
    """
    await page.context.new_cdp_session(page)


async def _attach_complete(svc: BrowserTabService, page: Page) -> None:
    """Return in the step the service's attachment of *page* completes.

    Started from the ``page`` event, this waits for the attachment ahead
    of the open that created the page, so it resumes before that open.
    """
    await svc._by_page[id(page)].attached.wait()


async def _tear_down_at(moment: Any, svc: BrowserTabService, page: Page) -> None:
    """Tear the browser down at *moment* of *page*'s attachment, as a daemon shutdown does."""
    await moment(svc, page)
    await svc._teardown(announce=True)


async def _open_torn_down_at(moment: Any, svc: BrowserTabService, opener: Page) -> None:
    """Have surface ``c2`` open a tab whose browser is torn down at *moment* of its attachment."""
    teardowns: list[asyncio.Future[None]] = []

    def tear_down(page: Page) -> None:
        teardowns.append(asyncio.ensure_future(_tear_down_at(moment, svc, page)))

    opener.context.once("page", tear_down)
    await svc._open_reporting("about:blank", "c2")
    await teardowns[0]


@pytest.mark.parametrize("moment", [_attach_in_flight, _attach_complete])
def test_tab_torn_down_around_its_attach_is_not_left_open(service: Any, moment: Any) -> None:
    """A teardown that withdraws a tab is the last the surfaces hear of it.

    A daemon shutdown withdraws every tab, tells every surface it is
    closed and only then has the browser exit, so a page stays open for
    a moment after its tab is gone.  An attachment that completes in
    that moment, or an open resuming behind one that completed just
    before it, must not announce the tab: nothing would close it again.
    The open is refused instead.  A round whose open is answered (and
    its tab then closed by the teardown) before the teardown starts
    proves nothing, hence the rounds; an open answered neither way fails.
    """
    svc, printer = service
    for _ in range(_MAX_ROUNDS):
        opener_rec, loop = _open_opener(svc)
        with printer.lock:
            start = len(printer.events)
        asyncio.run_coroutine_threadsafe(
            _open_torn_down_at(moment, svc, opener_rec.page), loop
        ).result(120)
        assert _left_open(printer) == set()
        assert svc.open_events() == []
        with printer.lock:
            added = printer.events[start:]
        answers = [e for e in added if e.get("connId") == "c2"]
        if any(e["type"] == "browserError" for e in added):
            # The teardown overlapped the open: refused once, to its surface.
            assert [(e["type"], e["tab_id"]) for e in answers] == [("browserError", "")]
            assert [e for e in added if e["type"] == "browserError"] == answers
            return
        # Missed: the open was answered with its tab before the teardown closed it.
        assert [(e["type"], e["focus"]) for e in answers] == [("openBrowserTab", True)], added
        later = added[added.index(answers[0]) :]
        closed = [e["tab_id"] for e in later if e["type"] == "closeBrowserTab"]
        assert answers[0]["tab_id"] in closed
    pytest.skip("no round's teardown overlapped the attach of its open")


def test_closing_the_only_tab_still_shuts_the_browser_down(service: Any) -> None:
    """The control: a popup that lives long enough is announced and closed normally."""
    svc, printer = service
    opener_rec, loop = _open_opener(svc)
    asyncio.run_coroutine_threadsafe(
        opener_rec.page.evaluate("() => { window.open('about:blank'); }"), loop
    ).result(30)
    _wait_for(lambda: len(printer.of_type("openBrowserTab")) >= 3)
    with svc._lock:
        popup_id = next(t for t in svc._pages if t != opener_rec.tab_id)
    svc.close(popup_id)
    _wait_for(lambda: [e["tab_id"] for e in printer.of_type("closeBrowserTab")] == [popup_id])
    svc.close(opener_rec.tab_id)
    _wait_for(lambda: len(printer.of_type("closeBrowserTab")) == 2)
    _wait_for(lambda: svc._context is None)
    assert svc.open_events() == []
