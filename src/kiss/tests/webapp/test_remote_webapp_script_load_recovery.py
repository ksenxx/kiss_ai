# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` module fixture is imported from
#   kiss.tests.server.test_explorer_scm_commands and is intentionally
#   shadowed by test parameters of the same name)
"""E2E: the remote webapp recovers from a page asset that failed to load.

Chromium aborts every in-flight request with ``ERR_NETWORK_CHANGED``
when the network path changes during a page load (a phone's
Wi-Fi/cellular hand-over; on a busy CI host, container network churn).
Before the fix a page whose ``api.js`` never arrived stayed at the
"Server is starting" overlay for good: ``main.js`` threw
``createSorcarApi is not defined`` while the WebSocket shim happily
authenticated; a page whose ``remote-codex.css`` never arrived came up
with the history panel as main.css's 90vw drawer, open on top of the
chat, for its whole lifetime.  The asset-load guard
(``media/assetLoadGuard.js``, inlined by ``_build_html`` as the first script of
``<head>`` so it is installed before any stylesheet fetch can fail)
now reloads the page when a same-origin ``<script src>`` or
``<link rel=stylesheet>`` fails to load while the document is still
parsing: up to three times in a row (the network change can outlast
the first reload; full-suite run of 2026-10-11, where the reload's
``remote-codex.css`` was aborted too).  Then a script's document,
which cannot boot, is given up with a Reload button.

Driven against the production ``RemoteAccessServer`` + daemon of
``test_explorer_scm_commands.harness`` and a real headless Chromium.
The failing load is injected with ``page.route`` (the asset's requests
of the first one or two documents aborted, or every request for the
loop-guard test).  A tab whose ``sessionStorage`` takes no more is
one at its quota, filled before the page's first script runs.
"""

from __future__ import annotations

import functools
import time

import pytest
from playwright.sync_api import Browser, BrowserContext, Locator, Page, sync_playwright
from playwright.sync_api import Error as PlaywrightError

from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    harness,  # noqa: F401  (module fixture)
)

RELOADS_KEY = "sorcar-asset-reloads"
# Reloads in a row the guard allows for a failed asset (``_MAX_RELOADS``).
RELOAD_BUDGET = 3
STALLS_KEY = "sorcar-asset-stalls"
# How long the guard waits for an asset (``_STALL_MS``), and its reloads
# in a row for one that does not arrive (``_MAX_STALLS``).
STALL_MS = 60_000
STALL_BUDGET = 2
# Request failures the host, not the injected fault, causes (``_Loads.on_request_failed``).
HOST_FAILURES = ("ERR_NETWORK_CHANGED", "ERR_TOO_MANY_RETRIES")


@pytest.fixture(scope="module")
def browser():
    """One shared headless Chromium for every test in this module.

    ``--ignore-certificate-errors`` accepts the daemon's self-signed
    certificate in the network stack.  With a context's
    ``ignore_https_errors`` alone each new connection fails on it
    first and its request is restarted, and a reload's document
    request ran out of restarts (``ERR_TOO_MANY_RETRIES``, Chromium's
    error page): on Windows in the first attempt of the
    ``highlight.min.js`` scenario of every module run, and in all
    three of the full-suite run of 2026-11-29.
    """
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--ignore-certificate-errors"])
        yield b
        b.close()


class _Loads:
    """Counts document navigations and the aborted asset's requests.

    With ``storage_full`` the tab's ``sessionStorage`` is at its quota
    before the page's first script runs: the browser's own refusal of
    one more item, not a stand-in for the storage.
    """

    def __init__(self, asset: str, abort_first_n: int, storage_full: bool = False) -> None:
        self.asset = asset
        self.abort_first_n = abort_first_n
        self.storage_full = storage_full
        self.reset()

    def reset(self) -> None:
        """Forget every request seen so far (used when a navigation is retried)."""
        self.documents = 0
        self.commits = 0
        self.asset_requests = 0
        self.aborted = 0
        self.host_failures: list[str] = []
        self.asset_log: list[str] = []
        self.asset_documents: list[int] = []

    def on_request(self, request) -> None:
        if request.is_navigation_request() and request.resource_type == "document":
            self.documents += 1

    def on_frame_navigated(self, frame) -> None:
        """Count the main frame's committed navigations: ``documents`` grows
        at the request, while the previous document is still the one
        ``page.evaluate`` runs in."""
        if frame.parent_frame is None:
            self.commits += 1

    def on_request_failed(self, request) -> None:
        """Record requests the host, not the injected failure, made fail.

        ``ERR_NETWORK_CHANGED`` is the host's interface churn.
        ``ERR_TOO_MANY_RETRIES`` hit the reload's document request or
        one of the reloaded page's assets about once in five module runs
        on an idle box: Chromium's socket pool restarts a request whose
        connection reported the self-signed certificate
        (``ignore_https_errors``) and gives up after a few restarts
        (crbug "Socket pools should be aware of HTTPS certificate
        errors"); the burst of fresh connections after a reload makes it
        likely.  The guard's next reload recovers the asset case.  The
        ``browser`` fixture's switch takes the restarts away; one that
        still happens is retried like the churn.
        """
        failure = request.failure or ""
        if any(reason in failure for reason in HOST_FAILURES):
            self.host_failures.append(f"{request.url}: {failure}")

    def route(self, route) -> None:
        """Fail the asset in the first ``abort_first_n`` documents, however often they ask.

        A document can ask twice for a stylesheet that failed.  When
        the page arrives in pieces (a busy host), Chromium's preload
        scanner is behind the parser: the ``<link>`` asks for the
        sheet, the failure lands, and the scanner, catching up when the
        parser stops at the first script, finds the same ``<link>`` and
        asks again, the failed sheet being out of the memory cache by
        then.  Nothing uses that second, speculative request, and the
        page reloads once all the same.  Counted by request it was a
        third request of ``main.css`` (full-suite run of 2026-12-15, 1
        run in 300 under 90 parallel ones), and it would have used up
        the failure meant for the second document.  A script is asked
        for once: the parser waits at it, so the scanner's request
        joins the one in flight.
        """
        self.asset_requests += 1
        self.asset_documents.append(self.documents)
        self.asset_log.append(f"document {self.documents}: {route.request.url}")
        if self.documents <= self.abort_first_n:
            self.aborted += 1
            route.abort("connectionaborted")
        else:
            route.continue_()


class _Held(_Loads):
    """Leaves the asset's requests unanswered while ``hold`` is set: no error, no end."""

    def __init__(self, asset: str, storage_full: bool = False) -> None:
        super().__init__(asset, abort_first_n=0, storage_full=storage_full)

    def reset(self) -> None:
        """Forget every request seen so far and hold the asset again."""
        super().reset()
        self.hold = True

    def route(self, route) -> None:
        self.asset_requests += 1
        if not self.hold:
            route.continue_()


def _open(context: BrowserContext, harness: ExplorerHarness, loads: _Loads) -> Page:
    """Open the webapp in *context* with *loads* watching and routing; return the page."""
    page = context.new_page()
    if isinstance(loads, _Held):
        # The guard's wait for a stalled asset is a minute of the page's clock.
        page.clock.install()
    if loads.storage_full:
        page.add_init_script(_FILL_STORAGE_JS)
    page.on("request", loads.on_request)
    page.on("requestfailed", loads.on_request_failed)
    page.on("framenavigated", loads.on_frame_navigated)
    page.route(f"**/media/{loads.asset}*", loads.route)
    # The self-reload interrupts the first navigation's ``load`` event,
    # so wait for the commit only and let the assertions drive the rest.
    # A host failure of this document request is retried by the caller.
    page.goto(harness.base_url + "/", wait_until="commit")
    return page


# Items of every size down to one character, until none fits.
_FILL_STORAGE_JS = """
for (let size = 1 << 22; size >= 1; size >>= 1) {
  try {
    for (let n = 0; ; n++) sessionStorage.setItem(`full-${size}-${n}`, 'x'.repeat(size));
  } catch (_e) {}
}
"""


def _reload_count(page: Page) -> str | None:
    """The guard's count of reloads in a row, kept in the tab's sessionStorage."""
    count: str | None = page.evaluate(f"sessionStorage.getItem('{RELOADS_KEY}')")
    return count


_CHAT_CLEAR_OF_SIDEBAR_JS = """
() => {
  const chat = document.getElementById('output').getBoundingClientRect();
  const sidebar = document.getElementById('sidebar').getBoundingClientRect();
  return chat.width > 0 && chat.left >= sidebar.right && sidebar.width > 0;
}
"""


@pytest.mark.parametrize(
    ("asset", "failing_loads"),
    [
        ("api.js", 1),
        ("highlight.min.js", 1),
        ("remote-codex.css", 1),
        ("main.css", 1),
        # The network change outlasts the first reload: the reloaded
        # page's asset fails too, and the second reload recovers.
        ("api.js", 2),
        ("remote-codex.css", 2),
    ],
)
def test_page_reloads_itself_when_an_asset_fails_to_load(
    browser, harness, asset, failing_loads,
):
    _run_unless_network_churn(
        browser, harness, _Loads(asset, abort_first_n=failing_loads), _check_recovered,
    )


def _run_unless_network_churn(
    browser: Browser, harness: ExplorerHarness, loads: _Loads, check,
) -> None:
    """Run ``check(page, loads)`` on a fresh page; retry when the host's network churn interfered.

    The guard reloads at most three times in a row, so when the host
    fails one of a *reloaded* page's own assets, or a reload's document
    request itself (``_Loads.on_request_failed`` lists the two ways), the
    counts asserted below are off by that extra reload, the reload budget
    is spent, or the page is Chromium's error page; the first
    navigation itself can fail that way too.  That uninjected failure is
    not what is under test: when one was seen the scenario is retried,
    up to three times, in a fresh context (fresh ``sessionStorage``, and
    no page of a failed attempt left to commit an error document into
    the reset counts).  Any other failure propagates.
    """
    for attempt in range(3):
        loads.reset()
        # Service workers are blocked so every ``/media/`` request reaches
        # the route handler (a worker installed by the first load would
        # otherwise answer the reload from its cache and bypass ``route``).
        context = browser.new_context(
            ignore_https_errors=True,
            viewport={"width": 1400, "height": 900},
            service_workers="block",
        )
        try:
            check(_open(context, harness, loads), loads)
            return
        except (AssertionError, PlaywrightError) as exc:
            host_failed = loads.host_failures or any(r in str(exc) for r in HOST_FAILURES)
            if not host_failed or attempt == 2:
                raise
        finally:
            context.close()


def _wait_for_commits(page: Page, loads: _Loads, count: int) -> None:
    """Wait until *count* documents have committed in the main frame.

    ``wait_for_timeout`` (not ``time.sleep``): the sync API runs route
    handlers and delivers events only while a Playwright call is in
    progress.
    """
    deadline = time.monotonic() + 30
    while loads.commits < count and time.monotonic() < deadline:
        page.wait_for_timeout(50)
    assert loads.commits == count, loads.commits


def _check_recovered(page: Page, loads: _Loads) -> None:
    """The page booted after one reload per aborted load (and no more)."""
    _wait_for_commits(page, loads, loads.abort_first_n + 1)
    page.wait_for_selector("#task-input", state="visible", timeout=30000)
    page.wait_for_selector("body.remote-desktop", state="attached")
    # Every document asked for the asset once; one whose stylesheet
    # failed may have asked a second time (``_Loads.route``).
    failing = loads.abort_first_n
    allowed = 2 if loads.asset.endswith(".css") else 1
    per_document = [loads.asset_documents.count(d) for d in range(1, failing + 2)]
    assert all(1 <= n <= allowed for n in per_document[:failing]), loads.asset_log
    assert per_document[failing] == 1, loads.asset_log
    assert len(loads.asset_documents) == sum(per_document), loads.asset_log
    assert loads.documents == loads.abort_first_n + 1, loads.documents
    # The document that parsed gave the reloads back.
    page.wait_for_load_state("domcontentloaded")
    assert _reload_count(page) is None
    # The recovered page is fully live: the config reply landed.
    page.wait_for_function(
        "document.getElementById('meta-workdir').textContent.length > 1",
        timeout=30000,
    )
    # ... and styled: the docked history panel sits beside the chat
    # (without remote-codex.css it is a 90vw drawer over the chat,
    # and every click on the chat lands on the history list).
    page.wait_for_function(_CHAT_CLEAR_OF_SIDEBAR_JS, timeout=10000)


@pytest.mark.parametrize("storage_full", [False, True])
def test_a_script_that_keeps_failing_reloads_three_times_then_is_given_up(
    browser, harness, storage_full,
):
    """A really broken asset (every fetch fails) must not put the page in
    a reload loop: three reloads in a row, then the document, which
    cannot boot, says so with a Reload button.  A tab whose storage
    keeps no count gives the first document up."""
    _run_unless_network_churn(
        browser, harness,
        _Loads("api.js", abort_first_n=10**6, storage_full=storage_full),
        _check_reloaded_thrice_then_given_up,
    )


def test_a_script_that_never_arrives_reloads_twice_then_stays(browser, harness):
    """A script whose response neither ends nor fails fires no event: the
    guard reloads after a minute of the page's clock, twice in a row at
    most.  The third document is given up: it says so, keeps nothing of
    what the daemon goes on sending, and reloads at the user's word.  A
    page that parses has its two reloads back."""
    _run_unless_network_churn(
        browser, harness, _Held("api.js"),
        functools.partial(_check_stalled_then_recovered, harness),
    )


def test_a_script_that_never_arrives_is_given_up_at_once_without_storage(browser, harness):
    """The guard counts its reloads in the tab's storage: when that takes
    no more, the first document whose script does not arrive is the one
    given up."""
    _run_unless_network_churn(
        browser, harness, _Held("api.js", storage_full=True), _check_given_up_at_once,
    )


def _reload_button(page: Page) -> Locator:
    """The button of a document the guard gave up."""
    return page.locator("#kiss-server-loading").get_by_role("button", name="Reload", exact=True)


# Whether the parser waits for the script *asset*: the script it stopped
# at is the document's last, and every one before it has run.
_PARSER_AWAITS_JS = """
asset => {
  const last = document.scripts[document.scripts.length - 1];
  return document.readyState === 'loading' && !!last && last.src.includes('/media/' + asset);
}
"""


# Whether the guard still waits for the script *asset* as it did when its
# count of stalls was *stalls*: the parser still awaits the script and no
# reload has been counted since.
_GUARD_WAITS_JS = f"""
([asset, stalls]) =>
  ({_PARSER_AWAITS_JS})(asset) && sessionStorage.getItem('{STALLS_KEY}') === stalls
"""


# How many assets the document has seen arrive since it was first asked:
# their ``load`` events, taken on their way down as the guard takes them
# (assetLoadGuard.js ``_awaitAsset``), each of which begins its wait again.
_ARRIVALS_JS = """
() => {
  if (window.__arrivals === undefined) {
    window.__arrivals = 0;
    document.addEventListener('load', () => { window.__arrivals += 1; }, true);
  }
  return window.__arrivals;
}
"""


def _guard_waits(page: Page, loads: _Held, stalls: str | None) -> bool:
    """Whether the guard still waits for the held script, no reload counted since *stalls*.

    A reload that commits while the page is asked takes away the
    document the question ran in: the guard has reloaded.
    """
    try:
        waits: bool = page.evaluate(_GUARD_WAITS_JS, [loads.asset, stalls])
    except PlaywrightError as exc:
        if "Execution context was destroyed" not in str(exc):
            raise
        return False
    return waits


def _stall_a_minute(page: Page, loads: _Held) -> None:
    """Let the guard's minute pass on the page's clock once the parser waits for the held script.

    Not before, as in a browser that waited a minute: the scripts ahead
    of the held one, the transport among them, have run by then.  A
    minute made to pass every 200 ms landed, on a busy machine, in a
    document a few milliseconds old: the guard gave one up that had no
    socket yet, or had not asked for the script.

    One jump of the clock is not one moment.  The clock calls the timers
    that are due one by one, the page's event loop taking a turn after
    each, and the transport's check of its socket is due before the
    guard's timer.  An asset that arrives in that turn begins the
    guard's wait again from the time the jump ends at, and the jump is
    over with no reload (the page's last image, 3 runs in 180 under 30
    parallel ones; full-suite run of 2026-12-28).  So the minute passes
    again while the page says that its guard still waits, in the same
    document, never in one a reload has just committed: and only for
    an asset that the document saw arrive since the jump began.  A
    guard that lets a minute pass in which nothing arrived is one whose
    minute is longer than a minute.
    """
    page.wait_for_function(_PARSER_AWAITS_JS, arg=loads.asset, timeout=30000)
    stalls: str | None = page.evaluate(f"sessionStorage.getItem('{STALLS_KEY}')")
    deadline = time.monotonic() + 30
    while True:
        arrived: int = page.evaluate(_ARRIVALS_JS)
        page.clock.fast_forward(STALL_MS)
        if not _guard_waits(page, loads, stalls):
            return
        assert page.evaluate(_ARRIVALS_JS) > arrived, (
            "the guard let its minute pass, and no asset had arrived to begin it again"
        )
        assert time.monotonic() < deadline, "the guard still waits for the script"


def _check_given_up(page: Page) -> None:
    """The guard gave the document up; check its word.

    Not reached here: a document that stalled before its loading
    overlay was parsed, where the guard has nowhere to say it (the
    document's own response would have to stall half-way, which
    ``page.route`` cannot do).
    """
    overlay = page.locator("#kiss-server-loading")
    # The overlay is the guard's from then on: its word and its button,
    # no spinner, and nothing the transport writes its own state to (a
    # minute without a frame is a dead link to it: "Retry now").
    assert overlay.locator("button").all_inner_texts() == ["Reload"]
    said = overlay.locator(".kiss-server-loading-msg")
    assert said.all_inner_texts() == ["The page did not finish loading."]
    assert overlay.locator(".kiss-server-loading-spinner, #kiss-server-loading-msg").count() == 0
    # The document was stopped: the browser no longer waits for the script.
    assert page.evaluate("document.readyState") != "loading"


def _check_given_up_at_once(page: Page, loads: _Held) -> None:
    _stall_a_minute(page, loads)
    _check_given_up(page)
    assert (loads.commits, loads.asset_requests) == (1, 1)
    assert page.evaluate(f"sessionStorage.getItem('{STALLS_KEY}')") is None


def _got_tasks_updated(received: list[dict]) -> bool:
    """Whether a ``tasks_updated`` frame is among the socket frames CDP reported."""
    return any("tasks_updated" in frame["response"]["payloadData"] for frame in received)


def _check_stalled_then_recovered(harness: ExplorerHarness, page: Page, loads: _Held) -> None:
    for document in range(1, STALL_BUDGET + 1):
        _stall_a_minute(page, loads)
        _wait_for_commits(page, loads, document + 1)
    # The third document is given up, the count kept for the next one.
    _stall_a_minute(page, loads)
    _check_given_up(page)
    assert (loads.commits, loads.asset_requests) == (STALL_BUDGET + 1, STALL_BUDGET + 1)
    assert page.evaluate(f"sessionStorage.getItem('{STALLS_KEY}')") == str(STALL_BUDGET)
    # What the daemon sends from then on reaches the socket (CDP reports
    # the frame) and nobody on the page: a main.js that ran before the
    # script that stalls would take a later frame for word that the
    # page is up, and uncover it.
    page.evaluate(_COUNT_FRAMES_JS)
    received: list[dict] = []

    def on_frame(frame: dict) -> None:
        received.append(frame)

    cdp = page.context.new_cdp_session(page)
    cdp.on("Network.webSocketFrameReceived", on_frame)
    cdp.send("Network.enable")
    deadline = time.monotonic() + 30
    while not _got_tasks_updated(received) and time.monotonic() < deadline:
        harness.server._printer.broadcast({"type": "tasks_updated"})
        page.wait_for_timeout(200)
    assert _got_tasks_updated(received)
    page.wait_for_timeout(200)
    assert page.evaluate("window.__framesSeen") == 0
    cdp.detach()
    _check_given_up(page)
    # The link is back and the user presses Reload: the page boots, and stays.
    loads.hold = False
    _reload_button(page).click()
    page.wait_for_selector("#task-input", state="visible", timeout=30000)
    assert page.evaluate(f"sessionStorage.getItem('{STALLS_KEY}')") is None
    page.clock.fast_forward(STALL_MS)
    page.wait_for_timeout(1000)
    assert loads.commits == STALL_BUDGET + 2, loads.commits


_COUNT_FRAMES_JS = """
() => {
  window.__framesSeen = 0;
  window.addEventListener('message', e => {
    if (e.data && e.data.type === 'tasks_updated') window.__framesSeen++;
  });
}
"""


def _check_reloaded_thrice_then_given_up(page: Page, loads: _Loads) -> None:
    # Three reloads plus their page loads (none with no storage).
    reloads = 0 if loads.storage_full else RELOAD_BUDGET
    _wait_for_commits(page, loads, reloads + 1)
    assert loads.documents == reloads + 1, loads.documents
    _reload_button(page).wait_for(timeout=30000)
    page.wait_for_timeout(2000)
    assert loads.documents == reloads + 1, loads.documents
    assert loads.aborted == reloads + 1, loads.aborted
    assert _reload_count(page) == (None if loads.storage_full else str(RELOAD_BUDGET))
    # The failure is said, with the Reload button, instead of a spinner
    # that would turn for good or a blank flicker loop.
    _check_given_up(page)
    assert page.evaluate(
        "getComputedStyle(document.getElementById('app')).display"
    ) == "none"

