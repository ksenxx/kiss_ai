# Author: Koushik Sen (ksen@berkeley.edu)
"""Appearance in the apps, in real windows of the daemon and of its Office.

Watch the painted canvas and the text, not just the theme name. The second
window is there before the theme is picked. Loading it again after a pick
also checks the appearance of an app opened later. The browser's clock is
local to this context; no app has a special clock for a test.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Locator, Page, expect

from kiss.agents.sorcar import web_stealth
from kiss.core import singularity
from kiss.server import web_server
from kiss.server.office import office_link
from kiss.tests.server.conftest import write_trajectory
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    harness,  # noqa: F401
)
from kiss.tests.server.test_scm_worktrees_and_actions import _PDF_BYTES
from kiss.tests.webapp.test_content_tab_file_links import _explorer_file_row
from kiss.tests.webapp.test_office_tab import BIN, USER, login, office  # noqa: F401
from kiss.tests.webapp.test_remote_terminal_tab import browser  # noqa: F401
from kiss.tests.webapp.test_workspace_sections import _show_view

KISS = ("#f8fafc", "#0b0f14", "#0b0f14", "#e7edf3")
SURFACE = ("#f1f5f9", "#0b0f14", "#121820", "#e7edf3")
DOCUMENT = ("#f4f5f9", "#1b1c22", "#0a0b0f", "#e8e9ee")
SDLC = ("#faf9f6", "#27272a", "#121214", "#e4e4e7")
HIGH = ("#ffffff", "#000000", "#000000", "#ffffff")
PRIVATE = pytest.mark.skipif(not singularity.installed(), reason="needs the private apps")
_JOB = "job_2026_03_11_06_58_00_1"
# Every look a page of the context applies, from its first paint on (theme.js
# dispatches kiss-theme after each), so a look that was repaired later is seen.
_RECORD = """
window.__looks = [];
window.addEventListener('kiss-theme', () => window.__looks.push(
  (document.documentElement.dataset.theme + ' ' + document.documentElement.className).trim()));
"""
# A promise that settles when another window of the context writes the storage.
_TOLD = """() => {
  window.__told = new Promise(done => addEventListener('storage', done, {once: true}));
}"""


@pytest.fixture(scope="module", autouse=True)
def jobs(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """The daemons of this module list the jobs of a directory of its own: one job.

    ``/trajectories/`` asks its daemon for the jobs at each load, and the daemon's are
    those of the checkout the suite runs from, with all that earlier runs left there:
    240,362 directories on one machine.  Four loads then had four threads of the daemon
    listing them for a minute and more after the tests, longer than the harness waits
    for the daemon's threads when it stops.
    """
    root = tmp_path_factory.mktemp("jobs")
    write_trajectory(root, _JOB, "Agent A")
    with pytest.MonkeyPatch.context() as patch:
        # ``resolve``: called with no argument, as the daemon calls it, it gives the directory.
        patch.setattr(web_server, "get_jobs_root", root.resolve)
        yield root


def _colours(body: Locator, palette: tuple[str, ...], light: bool) -> None:
    """Check the canvas, text and the colour scheme the browser uses for its controls."""
    start = 0 if light else 2
    for prop, colour in zip(("background-color", "color"), palette[start : start + 2], strict=True):
        rgb = tuple(bytes.fromhex(colour[1:]))
        expect(body).to_have_css(prop, f"rgb{rgb}")
    expect(body).to_have_css("color-scheme", "light" if light else "dark")


def _picked(main: Page, app: Page, palette: tuple[str, ...]) -> None:
    """Pick the two fixed palettes and contrast in the main window and watch the other."""
    body = app.locator("body")
    main.click("#theme-btn")
    _colours(body, palette, False)
    app.reload(wait_until="domcontentloaded")
    _colours(body, palette, False)
    main.click("#contrast-btn")
    _colours(body, HIGH, False)
    main.click("#theme-btn")
    _colours(body, HIGH, True)
    main.click("#contrast-btn")
    _colours(body, palette, True)
    app.reload(wait_until="domcontentloaded")
    _colours(body, palette, True)


@pytest.mark.parametrize(
    ("path", "palette"),
    [
        ("/media/appStart.html", KISS),
        ("/media/appWindow.html", KISS),
        ("/trajectories/", KISS),
        pytest.param("/simpleapp/", ("#e9efff", "#20283d", "#0b0f14", "#e7edf3"), marks=PRIVATE),
        pytest.param("/sdlc/", SDLC, marks=PRIVATE),
        pytest.param("/sdlc/guest", SDLC, marks=PRIVATE),
        pytest.param(
            "/sdlc/static/uat-code.html", ("#faf9f6", "#18181b", "#121214", "#f4f4f5"),
            marks=PRIVATE,
        ),
    ],
)
def test_daemon_app_theme(
    browser: Browser, harness: ExplorerHarness, path: str, palette: tuple[str, ...],  # noqa: F811
) -> None:
    """The app follows the system, live choices, saved choices and both local hour changes."""
    context = browser.new_context(
        ignore_https_errors=True, timezone_id="UTC", color_scheme="light",
        reduced_motion="reduce", viewport={"width": 1350, "height": 820},
    )
    try:
        main = context.new_page()
        main.clock.install(time="2026-03-11T06:58:00Z")
        main.goto(harness.base_url + "/")
        main.locator("#task-input").wait_for()
        app = context.new_page()
        app.emulate_media(color_scheme="dark")
        app.goto(harness.base_url + path, wait_until="domcontentloaded")
        body = app.locator("body")
        _colours(body, palette, False)
        if path == "/simpleapp/":
            _colours(
                app.locator("#stage > .screen"),
                ("#ffffff", "#20283d", "#1a212b", "#e7edf3"), False,
            )
        app.emulate_media(color_scheme="light")
        _colours(body, palette, True)
        _picked(main, app, palette)
        main.click("#theme-auto-btn")
        _colours(body, palette, False)
        app.reload(wait_until="domcontentloaded")
        _colours(body, palette, False)
        app.clock.fast_forward("02:05")
        _colours(body, palette, True)
        app.clock.fast_forward("12:00:00")
        _colours(body, palette, False)
        main.evaluate("localStorage.clear()")
        _colours(body, palette, True)
    finally:
        context.close()


def test_the_trajectory_viewer_lists_the_jobs_of_this_module(
    browser: Browser, harness: ExplorerHarness,  # noqa: F811
) -> None:
    """The daemon shows the job of :func:`jobs`, and none of the checkout the suite runs from."""
    page = browser.new_page(ignore_https_errors=True)
    try:
        page.goto(harness.base_url + "/trajectories/")
        expect(page.locator("#jobs-list .list-item-title")).to_have_text([_JOB])
    finally:
        page.close()


@PRIVATE
def test_sdlc_follows_only_its_window(
    browser: Browser, harness: ExplorerHarness,  # noqa: F811
) -> None:
    """Two windows share storage, but each SDLC tab belongs to just one of them."""
    context = browser.new_context(
        ignore_https_errors=True, color_scheme="light", reduced_motion="reduce",
        viewport={"width": 1900, "height": 910},
    )
    context.add_init_script(_RECORD)
    try:
        first, second = context.new_page(), context.new_page()
        for page in (first, second):
            page.goto(harness.base_url + "/")
            page.locator("#task-input").wait_for()
            _show_view(page, "launcher")
        # Even at first paint the windows disagree about contrast.
        second.click("#contrast-btn")
        first.click("#sdlc-btn")
        second.click("#sdlc-btn")
        one = first.frame_locator(".sdlc-frame").locator("body")
        two = second.frame_locator(".sdlc-frame").locator("body")
        _colours(one, SDLC, True)
        _colours(two, HIGH, True)
        first.evaluate(_TOLD)
        second.locator("#theme-btn").dispatch_event("click")
        _colours(two, HIGH, False)
        first.evaluate("window.__told.then(() => true)")
        _colours(one, SDLC, True)
        # A palette message from the first window must not pick up the second's contrast.
        first.locator("#theme-btn").dispatch_event("click")
        _colours(one, SDLC, False)
        _colours(two, HIGH, False)
        # No look of the other window ever reached a frame, not even for a moment.
        mine = one.evaluate("() => window.__looks")
        theirs = two.evaluate("() => window.__looks")
        assert mine and mine == sorted(mine, reverse=True) and set(mine) <= {"light", "dark"}, mine
        assert theirs and all(look.endswith("high-contrast") for look in theirs), theirs
    finally:
        context.close()


def _launcher(browser: Browser, harness: ExplorerHarness, mode: str) -> Page:  # noqa: F811
    """Open the main app with a real stored choice, or no choice for system."""
    page = browser.new_page(
        ignore_https_errors=True, timezone_id="UTC", color_scheme="dark",
        reduced_motion="reduce", viewport={"width": 1900, "height": 910},
    )
    page.clock.install(time="2026-03-11T18:59:10Z")
    if mode != "system":
        page.goto(harness.base_url + "/media/theme.js")
        page.evaluate("mode => localStorage.setItem('kissRemoteTheme', mode)", mode)
    page.goto(harness.base_url + "/")
    page.locator("#task-input").wait_for()
    _show_view(page, "launcher")
    return page


def _switch(page: Page, mode: str, views: Sequence[tuple[Locator, tuple[str, ...]]]) -> None:
    """All open views follow the hour or system, then an explicit choice and contrast."""
    light = mode == "light"
    if mode == "auto":
        # It is night, but less than a minute since the launcher opened.
        page.clock.pause_at("2026-03-11T19:00:05Z")
        expect(page.locator("body")).to_have_css("color-scheme", "light")
        for view, palette in views:
            _colours(view, palette, True)
        page.clock.fast_forward("01:00")
        expect(page.locator("body")).to_have_css("color-scheme", "dark")
    if mode == "system":
        page.emulate_media(color_scheme="light")
        light = True
    for view, palette in views:
        _colours(view, palette, light)
    page.locator("#theme-btn").dispatch_event("click")
    for view, palette in views:
        _colours(view, palette, not light)
    page.locator("#contrast-btn").dispatch_event("click")
    for view, _ in views:
        _colours(view, HIGH, not light)


@pytest.mark.parametrize("mode", ["dark", "light", "auto", "system"])
def test_native_views(browser: Browser, mode: str) -> None:  # noqa: F811
    """Assert the actual native app surfaces, not the contents of a browser or a PDF."""
    # Browser tabs survive a page closing, so each mode needs a daemon of its own.
    machine = ExplorerHarness()
    try:
        (machine.work_dir / "view.pdf").write_bytes(_PDF_BYTES)
        page = _launcher(browser, machine, mode)
        views = []
        light = mode in ("light", "auto")
        for tile, selector in (("terminal", ".terminal-view"), ("browser", ".browser-toolbar")):
            page.click(f"#{tile}-btn")
            view = page.locator(selector)
            # The daemon may take many seconds to start the machine's browser.
            view.wait_for(timeout=60000)
            _colours(view, KISS, light)
            views.append((view, KISS))
        for name, selector, palette in (
            ("README.md", ".content-save-bar", KISS), ("view.pdf", ".pdf-toolbar", SURFACE),
        ):
            # Opening a file switches the content pane from Explorer to the file's tab.
            _show_view(page, "explorer")
            page.locator(_explorer_file_row(name)).click()
            view = page.locator(selector)
            _colours(view, palette, light)
            views.append((view, palette))
        if singularity.installed():
            _show_view(page, "launcher")
            view = page.locator(".meetings-tab-view .mt-app")
            for tile in ("meetings", "calendar", "chat"):
                page.locator(f"#{tile}-btn").dispatch_event("click")
                expect(view).to_be_visible()
                _colours(view, KISS, light)
            views.append((view, KISS))
            page.locator("#sdlc-btn").dispatch_event("click")
            board = page.frame_locator(".sdlc-frame").locator("body")
            _colours(board, SDLC, light)
            views.append((board, SDLC))
        _switch(page, mode, views)
        page.close()
    finally:
        try:
            machine.stop()
        finally:
            # The Browser tile's browser drew on the process's Xvfb, which no daemon stops.
            web_stealth.stop_virtual_display()


@PRIVATE
@pytest.mark.skipif(not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries")
@pytest.mark.parametrize("mode", ["dark", "light", "auto", "system"])
def test_office_frames_follow_the_launcher(
    browser: Browser, harness: ExplorerHarness, office: str, mode: str,  # noqa: F811
) -> None:
    """The signed Office editors and Drive, including hidden tabs, follow the outer page."""
    main = _launcher(browser, harness, mode)
    try:
        light = mode in ("light", "auto")
        bodies = []
        for name in ("Documents", "Spreadsheets", "Presentations", "Drive"):
            main.click(f"#{name.lower()}-btn")
            frame = main.frame_locator(f'iframe.office-frame[title="KISS {name}"]')
            body = frame.locator("body[data-status='online']")
            body.wait_for(timeout=30000)
            palette = DOCUMENT if name == "Documents" else KISS
            _colours(body, palette, light)
            bodies.append((body, palette))
        _switch(main, mode, bodies)
        if mode == "dark":
            # Contrast is already on when another editor starts on the other origin.
            main.click("#documents-btn")
            second = main.frame_locator('iframe[title="KISS Documents"]').nth(1)
            _colours(second.locator("body[data-status='online']"), HIGH, True)
    finally:
        main.close()


@PRIVATE
@pytest.mark.skipif(not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries")
def test_standalone_docs_appearance(browser: Browser, office: str) -> None:  # noqa: F811
    """The editor's own menu also changes the browser controls until the editor closes."""
    page = browser.new_page(color_scheme="light")
    try:
        page.goto(office_link(USER, "Ada", "light", home="doc") + "&new=doc")
        body = page.locator("body[data-status='online']")
        _colours(body, DOCUMENT, True)
        page.get_by_role("menubar", name="Menus").get_by_role("menuitem", name="View").click()
        view = page.get_by_role("menu", name="View", exact=True)
        view.locator('[aria-label="Appearance"]').click()
        page.get_by_role("menuitemcheckbox", name="Dark", exact=True).click()
        _colours(body, DOCUMENT, False)
        page.get_by_role("button", name="Back", exact=True).click()
        _colours(body, KISS, True)
    finally:
        page.close()


@PRIVATE
def test_brand_guide_appearance(browser: Browser) -> None:  # noqa: F811
    """SeFion's guide also opens as a file, outside the daemon."""
    url = (Path(__file__).resolve().parents[4] / "singularity/sefion/index.html").as_uri()
    _standalone(browser, url, ("#ffffff", "#0d1020", "#070914", "#eef2ff"))


@PRIVATE
@pytest.mark.skipif(not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries")
@pytest.mark.parametrize("name", ["ask.html", "cast.html"])
def test_office_standalone(
    browser: Browser, office: str, name: str,  # noqa: F811
) -> None:
    """The presentation audience and the receiver standby screen have their own URLs."""
    _standalone(browser, f"{office}/{name}", KISS)


def _standalone(browser: Browser, url: str, palette: tuple[str, ...]) -> None:  # noqa: F811
    """A separate origin with its own storage also resolves all four modes."""
    page = browser.new_page(color_scheme="dark", timezone_id="UTC", ignore_https_errors=True)
    try:
        page.clock.install(time="2026-03-11T18:58:00Z")
        page.goto(url)
        body = page.locator("body")
        _colours(body, palette, False)
        for mode in ("light", "dark", "auto"):
            page.evaluate("mode => localStorage.setItem('kissRemoteTheme', mode)", mode)
            page.reload()
            _colours(body, palette, mode != "dark")
        page.clock.fast_forward("02:05")
        _colours(body, palette, False)
        page.evaluate("localStorage.setItem('kissRemoteContrast', 'high')")
        page.reload()
        _colours(body, HIGH, False)
    finally:
        page.close()
