# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.server.test_scm_worktrees_and_actions are intentionally
#   shadowed by test parameters of the same name)
"""The PDF viewer gives up on a pdf.js download that stalls.

A CDN connection that neither answers nor drops used to leave the
viewer tab on "Loading…" until the browser's own network timeout,
minutes later; pdfView.js now aborts the load after 15 s and shows
its failure note, the way terminalTab.js already did for xterm.js.
A stall is produced with a ``page.route`` handler that never
fulfils the request (the real pdf.js module and worker URLs on
``cdn.jsdelivr.net``), and the OTHER pdf.js file is answered at once
from an inert stand-in (see ``_STAND_IN``: the load is lost to the
timeout, so its exports are never consumed and no worker is started;
the viewer retries once when a download DROPS, so a CDN blip in that
other download would change the request count under test);
everything else is a REAL headless Chromium
against a REAL :class:`RemoteAccessServer` — no mocks, and the
recovery after the stall downloads the real pdf.js.

A load that pdf.js itself refuses (the file is no PDF) fails with the
viewer's worker already running: the last test opens such a file with
nothing routed and watches the worker through Chromium's own worker
events.
"""

from __future__ import annotations

import time
from functools import partial

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from kiss.tests.server.test_scm_worktrees_and_actions import (
    harness,  # noqa: F401  (module fixture used by param name)
    worktree,  # noqa: F401
)
from kiss.tests.webapp.test_sidebar_menus import (
    _PDF_VIEWER,
    _PDFJS_BUILD_GLOB,
    _explorer_row,
    _inject_file_link,
    _open_explorer,
    _open_page,
    _open_report_pdf,
    _pdf_note,
    _route_pdfjs,
    _wait_pdf_rendered,
    browser,  # noqa: F401
)

# The viewer's own limit is 15 s; Chromium's network stack would wait
# far longer (its idle-connection timeout is measured in minutes).
_TIMEOUT_NOTE = "Cannot display report.pdf: Error: pdf.js did not load within 15 s"
_MAX_WAIT_S = 25

# What the page shows of its PDF viewers and which tab is on screen, for
# the report of a note that did not come (see ``_note_or_report``).
_VIEWERS_JS = """() => ({
  viewers: [...document.querySelectorAll('.pdf-viewer')].map(viewer => ({
    onScreen: viewer.getClientRects().length > 0,
    text: viewer.innerText.slice(0, 200),
  })),
  tabs: [...document.querySelectorAll('.chat-tab')].map(
    tab => tab.className + ': ' + tab.innerText.slice(0, 40)),
})"""


# Stand-ins for the pdf.js file that is NOT stalled.  The load is lost
# to the timeout, so nothing is done with either: the viewer consumes
# the module's exports and starts the worker only once both have
# arrived (a dynamic import() does evaluate the stand-in module, which
# has no side effects).  Answering at once
# from here keeps a dropped CDN connection (which Chromium reports under
# load whenever a Docker container's veth comes or goes) from triggering
# the viewer's one retry of a dropped download, which would add a second
# request for the stalled file and so fail the "asked for once" checks
# for a reason that is neither a stall nor a timeout.
_STAND_IN = {
    "pdf.min.mjs": "export default {};\n",
    "pdf.worker.min.mjs": "// pdf.js worker stand-in: never started\n",
}


def _file_name(route) -> str:
    """The pdf.js file a request is for (a retried import carries a
    ``?retry=N`` query, dropped here)."""
    return str(route.request.url).rsplit("/", 1)[1].split("?")[0]


def _answer_stand_in(route) -> None:
    route.fulfill(body=_STAND_IN[_file_name(route)], content_type="text/javascript")


def _stall_file(name: str, held: list):
    """A ``_route_pdfjs`` decision that never answers requests for
    *name*, keeping their routes in *held* (see ``_abort_held``), and
    answers the other pdf.js file from its stand-in."""

    def decide(route, n):
        if _file_name(route) == name:
            held.append(route)
        else:
            _answer_stand_in(route)

    return decide


def _abort_held(held: list) -> None:
    """Abort the routes a test held unanswered: neither unrouting nor
    closing the context settles them, and each would stay a pending
    Playwright route-handler task of the module's browser.  A route the
    test answered, or one whose page is gone, is left as it is."""
    for route in held:
        try:
            route.abort()
        except PlaywrightError:
            pass


def _note_or_report(page, requests: list[str]):
    """Wait for the viewer's note, up to the limit; the note's locator.

    A wait that runs out says what was asked of the CDN and what the
    page shows: a second request for the stalled file means a download
    dropped and was retried (with 15 s of its own), a viewer that is
    not on screen means the note had nowhere to show.
    """
    note = page.locator(_PDF_VIEWER + " div.content-binary-note")
    try:
        note.wait_for(timeout=_MAX_WAIT_S * 1000)
    except PlaywrightTimeoutError as timed_out:
        timed_out.add_note(
            f"pdf.js requests: {requests}; the page: {page.evaluate(_VIEWERS_JS)}"
        )
        raise
    return note


def _check_stall_reported_then_recovers(browser, harness, stalled: str) -> None:
    """Open report.pdf while *stalled* never downloads: the note names
    the timeout within the limit and the stalled file was asked for
    once (a timeout is not a dropped connection, so no retry; the other
    file arrived at once, so nothing else could have caused one).  Once
    the CDN answers again the next viewer draws the page: a timed-out
    load is forgotten like any other failure."""
    context, page, frames = _open_page(browser, harness)
    held: list = []
    requests = _route_pdfjs(context, _stall_file(stalled, held))
    try:
        t0 = time.monotonic()
        _open_report_pdf(page)
        note = _note_or_report(page, requests)
        assert time.monotonic() - t0 < _MAX_WAIT_S
        assert _pdf_note(page) == _TIMEOUT_NOTE
        assert requests.count(stalled) == 1
        context.unroute(_PDFJS_BUILD_GLOB)
        _open_explorer(page)
        _explorer_row(page, "report.pdf").click()
        note.wait_for(state="detached", timeout=15000)
        _wait_pdf_rendered(page)
        assert page.locator(_PDF_VIEWER + " div.content-binary-note").count() == 0
    finally:
        _abort_held(held)
        context.close()


def test_pdf_viewer_gives_up_on_a_stalled_worker_download(browser, harness, worktree):
    """The worker script never arrives (the module did)."""
    _check_stall_reported_then_recovers(browser, harness, "pdf.worker.min.mjs")


def test_pdf_viewer_gives_up_on_a_stalled_module_import(browser, harness, worktree):
    """The module import never settles (the worker arrived); a dynamic
    import() cannot be aborted, so the viewer stops waiting for it."""
    _check_stall_reported_then_recovers(browser, harness, "pdf.min.mjs")


# Records the MIME type of every blob: URL the page allocates from now
# on (the worker script's is text/javascript; pdf.js makes others of
# its own while drawing).
_RECORD_OBJECT_URLS = """() => {
  window.__objectUrls = [];
  const create = URL.createObjectURL.bind(URL);
  URL.createObjectURL = blob => { window.__objectUrls.push(blob.type); return create(blob); };
}"""


def test_pdf_viewer_timed_out_import_that_later_succeeds_allocates_no_worker_url(
    browser, harness, worktree
):
    """The module import of a timed-out load is held, not dropped, and
    released after the viewer gave up: the worker body had arrived in
    time, and the late import must not turn it into a blob: URL that
    no viewer will ever use or revoke (it would stay allocated for the
    life of the page, once per failed open).  The next open allocates
    exactly the one URL its viewer uses.  The worker and the released
    module are stand-ins (``_STAND_IN``): the load was lost to the
    timeout before either could be used, so the inert module's exports
    are never consumed and the worker body is never started."""
    context, page, _frames = _open_page(browser, harness)
    held: list = []

    def hold_module(route, n):
        if _file_name(route) == "pdf.min.mjs":
            held.append(route)
        else:
            _answer_stand_in(route)

    _route_pdfjs(context, hold_module)
    try:
        _open_report_pdf(page)
        note = page.locator(_PDF_VIEWER + " div.content-binary-note")
        note.wait_for(timeout=_MAX_WAIT_S * 1000)
        assert _pdf_note(page) == _TIMEOUT_NOTE
        assert len(held) == 1
        page.evaluate(_RECORD_OBJECT_URLS)
        late = held[0]
        late.fulfill(
            body="globalThis.__lateImport = true;\n" + _STAND_IN["pdf.min.mjs"],
            content_type="text/javascript",
        )
        # The released module has run; the viewer's import() of it
        # settled before a second import() of the same URL does, so a
        # task after that one its continuation has run too.
        page.wait_for_function("() => globalThis.__lateImport === true", timeout=30000)
        page.evaluate(
            "url => import(url).then(() => new Promise(r => setTimeout(r, 0)))",
            late.request.url,
        )
        assert page.evaluate("window.__objectUrls") == []
        context.unroute(_PDFJS_BUILD_GLOB)
        _open_explorer(page)
        _explorer_row(page, "report.pdf").click()
        note.wait_for(state="detached", timeout=15000)
        _wait_pdf_rendered(page)
        urls = page.evaluate("window.__objectUrls")
        assert urls.count("text/javascript") == 1, urls
    finally:
        _abort_held(held)
        context.close()


def test_pdf_viewer_stops_its_worker_when_the_file_is_no_pdf(browser, harness, worktree):
    """pdf.js refuses a file that is no PDF after the viewer started its
    worker.  Nothing of that file will be drawn, so the worker ends with
    the load, under the note of the tab that stays open: it used to run
    until the tab was closed, one more for every such file opened.
    Closing the tab afterwards, which stops the worker once more, raises
    nothing."""
    broken = harness.work_dir / "broken.pdf"
    broken.write_bytes(b"not a pdf " * 40)
    context, page, _frames = _open_page(browser, harness)
    started: list = []
    closed: list = []
    errors: list = []

    def on_worker(worker) -> None:
        started.append(worker)
        worker.on("close", partial(closed.append))

    page.on("worker", on_worker)
    page.on("pageerror", partial(errors.append))
    try:
        _inject_file_link(page, str(broken), "lnk-broken")
        page.click("#lnk-broken")
        note = page.locator(_PDF_VIEWER + " div.content-binary-note")
        note.wait_for(timeout=_MAX_WAIT_S * 1000)
        if "InvalidPDFException" not in _pdf_note(page):
            # pdf.js itself did not arrive: skips when the CDN is
            # unreachable from this browser, fails otherwise.
            _wait_pdf_rendered(page)
        assert _pdf_note(page).startswith("Cannot display broken.pdf: InvalidPDFException")
        for _ in range(150):
            if closed:
                break
            page.wait_for_timeout(100)
        assert len(started) == 1, started
        assert closed == started, "the worker of the refused file is still running"
        assert note.count() == 1, "the tab still shows why"
        page.locator("#content-tab-list .chat-tab.active .chat-tab-close").click()
        page.locator(_PDF_VIEWER).wait_for(state="detached", timeout=15000)
        assert not errors
    finally:
        context.close()
