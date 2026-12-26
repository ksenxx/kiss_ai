# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The webapp under its loading cover (``#kiss-server-loading`` of ``chat.html``).

The cover is what the page shows from its first frame until its socket
is connected; the app is revealed in its place.  Each test opens the
real page in Chromium against a stand-in daemon that serves it
(``test_app_start_page._Webapp``) and gives it no socket, so the cover
stays.

* The cover has the app's backdrop: with the cover's block (the ring
  and the line) and the app's content out of the picture, the window
  under the cover and the window of the revealed app are the same
  pixels.  The aurora (``#app::before`` of ``main.css``) neither goes
  off for the cover's time nor changes at the reveal, in the dark and
  the light palette, where no motion is asked for and in high contrast,
  which has no aurora.  The bar the cover shrinks to once the app is on
  screen has none either.
* What the page's transport (``transport.js``) adds to the cover after
  eight seconds without the server, a longer line and a "Retry now"
  button, moves neither the ring nor the line, and the button is in
  reach: a short window has the room for it, a shorter one scrolls.
* The cover is in the stored appearance (theme, contrast, text size)
  from its first frame: the script in the page's ``<head>`` applies it
  before anything is painted, and ``main.js`` finds it applied.  A
  page with no theme stored, or without storage, is in the system's
  colour scheme from that frame on and follows the system when it
  switches; a stored theme stays.  The script waits for a ``<body>``
  that is not there yet when it is called.
* The cover leaves an app that is there at once: in the task of the
  news that the socket is connected the app is displayed and has the
  presses, and the cover's picture fades over it and leaves nothing.
  A server lost meanwhile has the one cover again at once, opaque.
"""

from __future__ import annotations

import functools
import io
import json
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import pytest
from PIL import Image, ImageChops
from playwright.sync_api import Browser, Error, Page

from kiss.server import web_server
from kiss.tests.webapp.test_app_start_page import _Patient, _Webapp
from kiss.tests.webapp.test_workspace_sections import (
    browser,  # noqa: F401  (module fixture used by param name)
)

# The window, in CSS pixels.
_WINDOW = {"width": 1280, "height": 800}

# Takes the cover's block (the ring and the line) out of the picture.
_NO_BLOCK_CSS = ".kiss-server-loading-inner { visibility: hidden !important; }"

# What the page does once its socket is connected (setServerLoading in main.js), and the
# app's content out of the picture: what is left of the app is its backdrop.
_REVEAL_THE_BACKDROP_JS = """
() => {
  document.getElementById('kiss-server-loading').style.display = 'none';
  document.getElementById('app').style.display = '';
  const style = document.createElement('style');
  style.textContent = '#app > * { display: none !important; }';
  document.head.appendChild(style);
}
"""

# The transport's news of a socket lost after the app was on screen: the cover becomes a bar
# over the app.  Returns whether the bar has an aurora of its own.
_BAR_HAS_AN_AURORA_JS = """
() => {
  window.dispatchEvent(new MessageEvent('message', {
    data: {type: 'daemonStatus', connected: false, reconnecting: true},
  }));
  const cover = document.getElementById('kiss-server-loading');
  if (!cover.classList.contains('kiss-server-loading--banner')) throw new Error('no bar');
  return getComputedStyle(cover, '::before').content !== 'none';
}
"""

# Where the cover's block (its middle), its ring (its centre: it turns), its line and its
# button are, in CSS pixels.
_BLOCK_JS = """
() => {
  const block = document.querySelector('.kiss-server-loading-inner').getBoundingClientRect();
  const ring = document.querySelector('.kiss-server-loading-spinner').getBoundingClientRect();
  const line = document.querySelector('.kiss-server-loading-msg').getBoundingClientRect();
  const button = document.getElementById('kiss-server-loading-action');
  const box = button && button.getBoundingClientRect();
  return {
    blockY: block.y + block.height / 2,
    ringX: ring.x + ring.width / 2,
    ringY: ring.y + ring.height / 2,
    lineTop: line.top,
    lineBottom: line.bottom,
    button: box && {left: box.left, top: box.top, right: box.right, bottom: box.bottom},
  };
}
"""

# Notes the transport's word to the app that the server is out of reach: the outage, whose
# seconds the cover counts, has begun by then.
_NOTE_THE_OUTAGE_JS = """
addEventListener('message', event => {
  const news = event.data;
  if (news && news.type === 'daemonStatus' && !news.connected) window.kissOutage = true;
});
"""

# Whether the cover's button lies inside the window, top and bottom.
_BUTTON_IN_THE_WINDOW_JS = """
() => {
  const box = document.getElementById('kiss-server-loading-action').getBoundingClientRect();
  return box.top >= 0 && box.bottom <= innerHeight;
}
"""

# Notes what the cover shows at every frame, from the page's first on: its canvas, the ink
# of its line and the size of its text.
_NOTE_FRAMES_JS = """
window.kissFrames = [];
requestAnimationFrame(function note() {
  const cover = document.getElementById('kiss-server-loading');
  const line = cover && getComputedStyle(cover.querySelector('.kiss-server-loading-msg'));
  if (line) {
    const shown = [getComputedStyle(cover).backgroundColor, line.color, line.fontSize];
    window.kissFrames.push(shown.join(' '));
  }
  requestAnimationFrame(note);
});
"""

# The frames noted up to the next one, and the look the page has by then: whether it is in
# the light palette, whether in high contrast, and the size of the line's text.
_FRAMES_AND_LOOK_JS = """
() => new Promise(done => requestAnimationFrame(() => done({
  frames: window.kissFrames,
  look: [
    document.body.classList.contains('light-theme'),
    document.body.classList.contains('high-contrast'),
    getComputedStyle(document.querySelector('.kiss-server-loading-msg')).fontSize,
  ],
})))
"""


# Makes the browser refuse to read the storage keys that stand in place of KEYS, and no other.
_REFUSE_READS_JS = """
(() => {
  const read = Storage.prototype.getItem;
  Storage.prototype.getItem = function (key) {
    if (KEYS.includes(key)) throw new DOMException('This key cannot be read.', 'SecurityError');
    return read.call(this, key);
  };
})();
"""


class _Refusing(_Webapp):
    """The stand-in daemon, refusing the page's socket instead of holding it."""

    def do_GET(self) -> None:  # noqa: N802
        """Answer the socket's request with a 404 and any other as the stand-in does."""
        if self.path.partition("?")[0] == "/ws":
            self.send_error(404)
            return
        super().do_GET()


class _Sandboxed(_Webapp):
    """The stand-in daemon, serving a sandboxed page: one whose ``localStorage`` throws."""

    def end_headers(self) -> None:
        """Add the header that sandboxes a document, as the server's staged documents have."""
        self.send_header("Content-Security-Policy", "sandbox allow-scripts")
        super().end_headers()


class _BodyLater(_Webapp):
    """The stand-in daemon on a slow line: it sends the page's ``<body>`` once ``go`` is set."""

    go: threading.Event

    def do_GET(self) -> None:  # noqa: N802
        """Send the page in two pieces and any other answer as the stand-in does."""
        if self.path != "/":
            super().do_GET()
            return
        page = web_server._build_html().encode()
        body_at = page.index(b"</head>") + len(b"</head>")
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page[:body_at])
        self.go.wait(30)
        self.wfile.write(page[body_at:])


@contextmanager
def _window(
    browser,  # noqa: F811
    handler: type[_Webapp] = _Webapp,
    chosen: Mapping[str, str | None] | None = None,
    **options: Any,
) -> Iterator[tuple[Page, str]]:
    """Yield a page in a new window and the address of a stand-in daemon started for it.

    *chosen* is in the page's ``localStorage`` before any of its scripts
    runs, and a key chosen as None is one that the browser refuses to
    read; *options* are the window's (its size, the motion asked for).
    """
    stored = {key: value for key, value in (chosen or {}).items() if value is not None}
    unread = sorted(set(chosen or {}) - set(stored))
    httpd = _Patient(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    context = browser.new_context(**{"viewport": _WINDOW, **options})
    try:
        context.add_init_script(
            f"try {{ Object.assign(localStorage, {json.dumps(stored)}); }} catch (e) {{}}"
        )
        if unread:
            context.add_init_script(_REFUSE_READS_JS.replace("KEYS", json.dumps(unread)))
        yield context.new_page(), f"http://127.0.0.1:{httpd.server_address[1]}/"
    finally:
        context.close()
        httpd.shutdown()


def _picture(page: Page) -> Image.Image:
    """Return what the window shows."""
    return Image.open(io.BytesIO(page.screenshot())).convert("RGB")


def _differing_pixels(one: Image.Image, other: Image.Image) -> int:
    """Return in how many pixels two pictures of one size differ."""
    red, green, blue = ImageChops.difference(one, other).split()
    most = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    return one.width * one.height - most.histogram()[0]


@pytest.mark.parametrize(
    ("chosen", "motion"),
    [
        ({"kissRemoteTheme": "dark"}, "no-preference"),
        ({"kissRemoteTheme": "light"}, "no-preference"),
        ({"kissRemoteTheme": "dark"}, "reduce"),
        ({"kissRemoteTheme": "dark", "kissRemoteContrast": "high"}, "no-preference"),
    ],
)
def test_the_cover_has_the_apps_backdrop(
    browser, chosen: dict[str, str], motion: str,  # noqa: F811
) -> None:
    """The window under the cover and the window of the revealed app are the same pixels.

    The cover's block and the app's content are taken out of both
    pictures; what is left is the canvas and the aurora.  A cover
    without the aurora differs from the app in over half of the window
    (by up to 32 levels in the dark palette), and an aurora that is not
    a layer of its own, as the app's is, in as many by one or two.
    """
    with _window(browser, chosen=chosen, reduced_motion=motion) as (page, url):
        page.goto(url)
        page.add_style_tag(content=_NO_BLOCK_CSS)
        cover = _picture(page)
        page.evaluate(_REVEAL_THE_BACKDROP_JS)
        assert _differing_pixels(cover, _picture(page)) == 0


def test_the_bar_of_a_lost_socket_has_no_aurora(browser) -> None:  # noqa: F811
    """The cover has an aurora while it covers the window and none as the bar over the app."""
    with _window(browser) as (page, url):
        page.goto(url)
        covering = "getComputedStyle(document.getElementById('kiss-server-loading'), '::before')"
        assert page.evaluate(f"{covering}.content") != "none"
        assert not page.evaluate(_BAR_HAS_AN_AURORA_JS)


@pytest.fixture(scope="module")
def browser_with_bars(browser: Browser) -> Iterator[Browser]:  # noqa: F811
    """A Chromium that draws its scrollbars, as a desktop browser does: Playwright's has none."""
    # macOS normally overlays a bar instead of taking space from the page.
    drawing = browser.browser_type.launch(
        ignore_default_args=["--hide-scrollbars"], args=["--disable-features=OverlayScrollbar"]
    )
    page = drawing.new_page()
    page.set_content("<body style='height: 200vh'>")
    assert page.evaluate("innerWidth > document.documentElement.clientWidth"), "no bar is drawn"
    page.close()
    yield drawing
    drawing.close()


@pytest.mark.parametrize(
    ("window", "size", "centred", "fits"),
    [
        (_WINDOW, "13", True, True),
        ({"width": 390, "height": 844}, "13", True, True),
        ({"width": 320, "height": 240}, "20", False, True),
        ({"width": 1280, "height": 150}, "13", False, True),
        ({"width": 320, "height": 160}, "20", False, False),
    ],
)
def test_the_retry_button_arrives_without_moving_the_ring_or_the_line(
    browser_with_bars: Browser, window: dict[str, int], size: str, centred: bool, fits: bool,
) -> None:
    """Eight seconds without the server: the cover says more and offers "Retry now" in place.

    The longer line takes two lines in a phone's window and four in a
    window 320px wide at the largest text.  The ring and the line's
    first line stay where they were, and the button is 24px under the
    line, centred under the ring, inside the window: in a short window
    too, where the block stands above the window's middle from the
    start instead of in it.  A window too short for the line and the
    button scrolls, and a turn of the wheel brings the button in; it
    scrolls without a bar, which in a browser that draws its bars
    would come with the button and push the ring 3px aside.  The
    wall clock is moved instead of waited for: the page's own tick,
    once a second, then finds the eight seconds gone.  They count
    from the transport's word to the app that the server is out of
    reach, which the test waits for: the refused socket itself ends
    in an error, sooner or later than the page's load.
    """
    noon = datetime(2026, 12, 22, 12)
    stored = {"kissRemoteFontSize": size}
    with _window(browser_with_bars, _Refusing, stored, viewport=window) as (page, url):
        page.add_init_script(_NOTE_THE_OUTAGE_JS)
        page.clock.set_fixed_time(noon)
        page.goto(url)
        page.wait_for_function("window.kissOutage")
        early = page.evaluate(_BLOCK_JS)
        assert early["button"] is None
        assert (abs(early["blockY"] - window["height"] / 2) <= 0.5) is centred, early
        page.clock.set_fixed_time(noon + timedelta(seconds=9))
        page.wait_for_selector("#kiss-server-loading-action")
        late = page.evaluate(_BLOCK_JS)
        moved = {key: late[key] - early[key] for key in ("ringX", "ringY", "lineTop")}
        assert all(abs(by) <= 0.5 for by in moved.values()), moved
        button = late["button"]
        assert abs(button["top"] - late["lineBottom"] - 24) <= 0.5, late
        assert abs((button["left"] + button["right"]) / 2 - late["ringX"]) <= 0.5, late
        assert 0 <= button["left"] < button["right"] <= window["width"], button
        assert (button["bottom"] <= window["height"]) is fits, button
        page.mouse.move(window["width"] / 2, window["height"] / 2)
        page.mouse.wheel(0, window["height"])
        page.wait_for_function(_BUTTON_IN_THE_WINDOW_JS, timeout=5000)
        scrolled = page.evaluate("document.getElementById('kiss-server-loading').scrollTop")
        assert (scrolled == 0) is fits, scrolled


# A choice stored under each key; a case names the one that the browser refuses to read.
_ALL_THREE = {"kissRemoteTheme": "dark", "kissRemoteContrast": "high", "kissRemoteFontSize": "18"}


@pytest.mark.parametrize(
    ("served", "chosen", "hour", "scheme", "look"),
    [
        (_Webapp, {"kissRemoteTheme": "dark"}, 12, "light", [False, False, "13px"]),
        (_Webapp, {"kissRemoteTheme": "auto"}, 22, "light", [False, False, "13px"]),
        (_Webapp, {"kissRemoteTheme": "auto"}, 3, "light", [False, False, "13px"]),
        (_Webapp, {"kissRemoteTheme": "auto"}, 12, "dark", [True, False, "13px"]),
        (_Webapp, {"kissRemoteTheme": "light"}, 12, "dark", [True, False, "13px"]),
        (
            _Webapp,
            {"kissRemoteContrast": "high", "kissRemoteFontSize": "18"},
            12,
            "light",
            [True, True, "18px"],
        ),
        (_Webapp, {"kissRemoteFontSize": "21"}, 12, "light", [True, False, "13px"]),
        (_Webapp, {}, 12, "light", [True, False, "13px"]),
        (_Webapp, {}, 12, "dark", [False, False, "13px"]),
        (_Webapp, {"kissRemoteTheme": "night"}, 12, "dark", [False, False, "13px"]),
        (_Sandboxed, {}, 12, "light", [True, False, "13px"]),
        (_Sandboxed, {}, 12, "dark", [False, False, "13px"]),
        (_Webapp, {**_ALL_THREE, "kissRemoteTheme": None}, 12, "dark", [False, True, "18px"]),
        (_Webapp, {**_ALL_THREE, "kissRemoteContrast": None}, 12, "light", [False, False, "18px"]),
        (_Webapp, {**_ALL_THREE, "kissRemoteFontSize": None}, 12, "light", [False, True, "13px"]),
    ],
)
def test_the_cover_is_in_the_stored_appearance_from_its_first_frame(
    browser,  # noqa: F811
    served: type[_Webapp],
    chosen: dict[str, str | None],
    hour: int,
    scheme: str,
    look: list[bool | str],
) -> None:
    """Every frame of the page shows the look ``main.js`` settles on once it has started.

    The server renders the light palette at the default text size.  A
    page that applies the stored choices only when ``main.js`` starts
    paints its first frames light and at that size: a white flash on
    every load in the dark theme, and a line that changes size.  Auto
    is dark from 7 pm to 7 am on the device's clock.  With no theme
    stored (none, or a word that names none) and in a page without
    storage the system's colour scheme decides, which a stored theme
    overrules.  A size outside 10 to 20 leaves the text as the server
    renders it, and no script of the page's own fails.  A choice that
    the browser refuses to read (None) is as if not stored, and the
    two beside it are worn all the same: each is read apart.
    """
    window = _window(browser, served, chosen, timezone_id="UTC", color_scheme=scheme)
    with window as (page, url):
        errors: list[Error] = []
        page.on("pageerror", functools.partial(errors.append))
        page.add_init_script(_NOTE_FRAMES_JS)
        page.clock.set_fixed_time(datetime(2026, 12, 22, hour, tzinfo=UTC))
        page.goto(url)
        noted = page.evaluate(_FRAMES_AND_LOOK_JS)
        assert noted["look"] == look
        assert set(noted["frames"]) == {noted["frames"][-1]}
        assert not [error.stack for error in errors if f"{url}:" in (error.stack or "")]


# Waits for the next switch of the system's colour scheme; the page, which asked to hear of
# it first, has heard by then.
_HEAR_THE_SWITCH_JS = """
() => {
  window.kissHeard = new Promise(done => matchMedia('(prefers-color-scheme: dark)')
    .addEventListener('change', done, {once: true}));
}
"""

_IS_LIGHT_JS = "document.body.classList.contains('light-theme')"


def _light_after_switch(page: Page, scheme: Literal["dark", "light"]) -> bool:
    """Switch the system to *scheme*; return whether the page is light once it heard of it."""
    page.evaluate(_HEAR_THE_SWITCH_JS)
    page.emulate_media(color_scheme=scheme)
    page.evaluate("window.kissHeard")
    return bool(page.evaluate(_IS_LIGHT_JS))


def test_the_page_follows_the_system_until_a_theme_is_chosen(browser) -> None:  # noqa: F811
    """With no theme stored the page changes palette when the system does; a chosen one stays.

    The theme button pins the palette opposite to the one on screen,
    as it always did: from then on a theme is stored, and the system's
    switches move the page no more.
    """
    with _window(browser, color_scheme="dark") as (page, url):
        page.goto(url)
        assert not page.evaluate(_IS_LIGHT_JS)
        assert _light_after_switch(page, "light")
        assert not _light_after_switch(page, "dark")
        page.evaluate("document.getElementById('theme-btn').click()")
        page.wait_for_function(_IS_LIGHT_JS)
        assert page.evaluate("localStorage.getItem('kissRemoteTheme')") == "light"
        assert _light_after_switch(page, "light")
        assert _light_after_switch(page, "dark")


def test_the_stored_appearance_waits_for_a_body_that_comes_late(browser) -> None:  # noqa: F811
    """A node added to ``<html>`` ahead of the page's ``<body>`` does not derail the stored look.

    The page comes over a slow line, its ``<body>`` after a pause, and
    meanwhile a node is added to ``<html>``, as a browser extension
    adds its own: the script in ``<head>`` is called back with no
    ``<body>`` to dress, waits, and dresses the one that comes.
    """
    _BodyLater.go = threading.Event()
    with _window(browser, _BodyLater, {"kissRemoteTheme": "dark"}) as (page, url):
        page.add_init_script(_NOTE_FRAMES_JS)
        page.goto(url, wait_until="commit")
        # Asked on a timer: a page without a <body> has no frames to ask on.
        page.wait_for_function("document.querySelector('link[rel=manifest]')", polling=50)
        page.evaluate("document.documentElement.append(document.createComment('an extension'))")
        _BodyLater.go.set()
        page.wait_for_load_state()
        noted = page.evaluate(_FRAMES_AND_LOOK_JS)
        assert noted["look"] == [False, False, "13px"]
        assert set(noted["frames"]) == {noted["frames"][-1]}


# How far the cover's ring has turned beyond where the clock has it, in degrees (-180 to
# 180): a turn takes a second and begins with one.  A ring that does not turn has no
# angle (NaN).  Beside it, the number of animations that turn the ring.
_RING_OFF_THE_CLOCK_JS = """
() => {
  const ring = document.querySelector('.kiss-server-loading-spinner');
  const second = (performance.timeOrigin + document.timeline.currentTime) % 1000 / 1000;
  const off = parseFloat(getComputedStyle(ring).rotate) / 360 - second;
  return {off: 360 * (off - Math.round(off)), turns: ring.getAnimations().length};
}
"""


@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
def test_the_covers_ring_turns_with_the_clock(browser, motion: str) -> None:  # noqa: F811
    """A turn of the cover's ring begins with each second, as in the app's start pages.

    The cover replaces the start page of the app (``appStart.html``,
    ``appWindow.html``), whose ring turns with the clock: the cover's
    ring then goes on from the angle that one was at, instead of a ring
    that starts over.  A ring that stands still, as no motion is asked
    for, is left alone, and the page reports no error.
    """
    with _window(browser, reduced_motion=motion) as (page, url):
        errors: list[Error] = []
        page.on("pageerror", functools.partial(errors.append))
        page.goto(url)
        ring = page.evaluate(_RING_OFF_THE_CLOCK_JS)
        if motion == "reduce":
            assert ring["turns"] == 0, ring
        else:
            assert ring["turns"] == 1 and abs(ring["off"]) < 1, ring
        assert not errors, errors


# The windows the cover leaves: a desktop's, and a phone's as main.js reads the browser.
_SCREENS: dict[str, dict[str, Any]] = {
    "desktop": {},
    "phone": {"viewport": {"width": 390, "height": 844}, "has_touch": True, "is_mobile": True,
              "user_agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) Mobile/15E148"},
}

# The transport's news that the socket is connected, then lost and connected again, and
# lost once more a frame later.  Tells how the page is in the task of the first news
# (`revealed`), a frame later (`next`), in the first frame without the cover (`gone`, with
# the milliseconds since the news), a frame after the second connection (`leaving`) and in
# the task of the loss that follows (`back`).  `input` is the control of the composer that
# the window shows: its text box, or on a phone, which starts without its composer
# (main.js collapseMobileInputDrawer), the button that brings it.
_LEAVE_JS = """
async () => {
  const cover = document.getElementById('kiss-server-loading');
  const app = document.getElementById('app');
  const input = document.getElementById(
    document.body.classList.contains('remote-mobile') ? 'input-drawer-btn' : 'task-input');
  const had = cover.getAttributeNames().concat('style');
  const tell = connected => window.dispatchEvent(
    new MessageEvent('message', {data: {type: 'daemonStatus', connected}}));
  const frame = () => new Promise(done => requestAnimationFrame(done));
  const look = () => {
    const box = input.getBoundingClientRect();
    const [style, animations] = [getComputedStyle(cover), cover.getAnimations()];
    return {
      app: getComputedStyle(app).display !== 'none',
      input: input.contains(
        document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2)),
      drawn: style.display !== 'none',
      opacity: Number(style.opacity),
      animations: animations.length,
      fades: animations.filter(one => 'opacity' in one.effect.getKeyframes()[0]).length,
      added: cover.getAttributeNames().filter(name => !had.includes(name)),
      style: cover.getAttribute('style'),
      covers: document.querySelectorAll('.kiss-server-loading-inner').length,
    };
  };
  const [seen, from] = [{}, performance.now()];
  tell(true);
  seen.revealed = look();
  await frame();
  seen.next = look();
  while (getComputedStyle(cover).display !== 'none') await frame();
  seen.gone = {...look(), ms: performance.now() - from};
  tell(false);
  tell(true);
  await frame();
  seen.leaving = look();
  tell(false);
  seen.back = look();
  return seen;
}
"""


@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
@pytest.mark.parametrize("screen", sorted(_SCREENS))
def test_the_cover_fades_over_an_app_that_is_there_at_once(
    browser, screen: str, motion: str,  # noqa: F811
) -> None:
    """The app has the presses in the task that ends the loading; the cover's picture fades.

    A cover that is cut to the app is not drawn in the frame after the
    news.  Where no motion is wanted it is gone in the task of the news.
    """
    with _window(browser, reduced_motion=motion, **_SCREENS[screen]) as (page, url):
        page.goto(url)
        seen = page.evaluate(_LEAVE_JS)
        phone = page.evaluate("document.body.classList.contains('remote-mobile')")
    assert phone == (screen == "phone")
    fades = motion == "no-preference"
    revealed, following, gone = seen["revealed"], seen["next"], seen["gone"]
    leaving, back = seen["leaving"], seen["back"]
    # In the task of the news the app is displayed, the text box (a phone's button that
    # brings it) has its presses, and the page's scripts read the cover as hidden.
    assert (revealed["app"], revealed["input"], revealed["style"]) == (True, True, "display: none;")
    # A frame later the cover is still drawn, fading, and the press is still that control's.
    assert (revealed["drawn"], following["drawn"], following["fades"]) == (fades, fades, int(fades))
    assert following["input"] and 0 < following["opacity"] <= 1
    # It is gone within 300ms and nothing of the fade is left on it.
    assert gone["ms"] <= 300
    assert (gone["drawn"], gone["animations"], gone["added"]) == (False, 0, [])
    assert gone["style"] == "display: none;"
    # A server lost while the cover leaves: the one cover, over a hidden app, back from
    # the opacity it was seen at (at once and whole where nothing fades).
    assert (leaving["drawn"], leaving["fades"]) == (fades, int(fades))
    assert (back["drawn"], back["fades"], back["added"]) == (True, int(fades), [])
    assert back["opacity"] == (leaving["opacity"] if fades else 1), (leaving, back)
    assert (back["animations"], back["covers"], back["app"]) == (int(fades), 1, False)
