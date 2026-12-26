# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The film of the showcase: the stage page, driven and photographed frame by frame.

The stage (``stage.html``) shows the real chat page in a desktop window
on a backdrop, under a caption band.  ``Film`` moves a pointer over it,
clicks and types as a user would, and photographs every frame.

The film has a clock of its own, so that a slow machine photographs the
same film as a fast one:

- the page's JavaScript clock (Playwright's fake clock) stands still and
  is moved on by one frame's worth of time per photograph;
- endless CSS animations (spinners) are set to the film's time by the stage;
- waits for the network (the editor's code comes from a CDN) happen in
  ``Film.settle``, off the film.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from playwright.sync_api import BrowserContext, Frame, Locator, Page
from showcase import app_page, world

HERE = Path(__file__).resolve().parent

FPS = 20
FRAME_MS = 1000 // FPS
# Frames a caption takes to fade out, and to fade in again.
FADE_FRAMES = 3
# Frames the ring of a click takes to spread and vanish.
RIPPLE_FRAMES = 6
# Characters typed in one frame: a fast typist.
KEYS_PER_FRAME = 2
# Seconds of real time a pane has to follow a turn of the wheel (``Film.scroll``).
SCROLL_TIMEOUT_S = 5
# True in the chat page while it blends no two pictures of itself (a view transition,
# with which it puts a panel over the window or back in its place): during a blend
# the pointer hits the page's root, and a click or a turn of the wheel is lost.
BLEND_OVER = "!document.documentElement.matches(':active-view-transition')"
# The film starts this long after ``world.NOW``, when the page was
# loaded (the clock stands still while it loads): the timers the page
# started at load have fired, and the 30 seconds after which it first
# turns its Recommendations card over and asks for its side panels
# again (main.js, RECOMMENDATIONS_CYCLE_MS) end 10 seconds into the
# film, so the still picture and the tour's first scenes show the card
# at rest.
PREROLL = timedelta(seconds=20)


@dataclass(frozen=True)
class Layout:
    """The stage's sizes in CSS pixels.

    Attributes:
        width: Width of the picture.
        height: Height of the picture.
        caption_h: Height of the caption band above the window (the top
            margin of a picture without captions).
        side: Margin left and right of the window.
        bottom: Margin under the window.
        sidebar_w: Width the user gave the Chats panel of the chat page.
        meta_w: Width the user gave the panel on its right.
        titlebar_h: Height of the window's title bar.
    """

    width: int
    height: int
    caption_h: int
    side: int
    bottom: int
    sidebar_w: int
    meta_w: int
    titlebar_h: int = 34

    @property
    def window_w(self) -> int:
        """Width of the window."""
        return self.width - 2 * self.side

    @property
    def window_h(self) -> int:
        """Height of the window, title bar included."""
        return self.height - self.caption_h - self.bottom

    def css(self) -> dict[str, int]:
        """Return the sizes under the names ``stage.html`` reads them by."""
        return {
            "caption-h": self.caption_h,
            "window-w": self.window_w,
            "window-h": self.window_h,
            "titlebar-h": self.titlebar_h,
            "side": self.side,
        }


@dataclass(frozen=True)
class Camera:
    """Where the window stands under the caption band, and how enlarged.

    Attributes:
        x: Left edge of the window in stage pixels.
        y: Top edge of the window, measured from the caption band's bottom.
        scale: Enlargement of the window (1 = life size).
    """

    x: float
    y: float
    scale: float


def home(layout: Layout) -> Camera:
    """Return the camera that shows the whole window at life size."""
    return Camera(layout.side, 0, 1)


def close_up(layout: Layout, scale: float) -> Camera:
    """Return a camera on the window's top right corner.

    The corner keeps its place in the picture and the window grows away
    from it, past the picture's left and bottom edges.

    Args:
        layout: The stage's layout.
        scale: Enlargement of the window.
    """
    return Camera(layout.side + layout.window_w * (1 - scale), 0, scale)


def ease(k: float) -> float:
    """Return the eased position (slow start, slow stop) of ``k`` in 0..1."""
    return k * k * (3 - 2 * k)


def frames_in(ms: int) -> int:
    """Return the number of frames that ``ms`` of film takes (at least one)."""
    return max(1, round(ms / FRAME_MS))


def glide_ms(distance: float) -> int:
    """Return the film time a hand takes to move the pointer ``distance`` stage pixels.

    A short move is quick and a long one slower, from 200 ms up to 500 ms.
    """
    return round(min(500, 200 + 0.4 * distance))


def stage_url(base: str) -> str:
    """Return the stage page's address on the media server at ``base``."""
    return f"{base}/__showcase__/stage"


def open_stage(
    context: BrowserContext, base: str, layout: Layout, theme: str, scenes: int, bare: bool
) -> tuple[Page, Frame]:
    """Open the stage with the chat page in its window.

    Args:
        context: A context of ``app_page.new_context`` sized ``layout.width``
            by ``layout.height``.
        base: The media server's base URL.
        layout: The stage's layout.
        theme: The chat page's theme, ``"dark"`` or ``"light"``.
        scenes: Number of chapter dots in the caption band.
        bare: True for a picture of the window alone, without caption band.

    Returns:
        The stage page and the chat page's frame in it, loaded and ready.
    """
    app_page.prepare_context(context, base, theme, layout.sidebar_w, layout.meta_w)
    page, app = open_window(context, base, layout, scenes, bare, app_page.app_url(base))
    app_page.wait_until_ready(app)
    return page, app


def open_window(
    context: BrowserContext, base: str, layout: Layout, scenes: int, bare: bool, url: str
) -> tuple[Page, Frame]:
    """Open the stage with the page at ``url`` in its window.

    Args:
        context: A context of ``app_page.new_context`` sized ``layout.width``
            by ``layout.height``, which serves the page at ``url``.
        base: The media server's base URL.
        layout: The stage's layout.
        scenes: Number of chapter dots in the caption band.
        bare: True for a picture of the window alone, without caption band.
        url: The address of the page the window shows.

    Returns:
        The stage page and the window's frame, its page loaded.
    """
    app_page.route_html(context, stage_url(base), (HERE / "stage.html").read_text())
    page = context.new_page()
    page.goto(stage_url(base), wait_until="load")
    page.evaluate(
        "([layout, scenes, bare, url]) => window.stage.configure(layout, scenes, bare, url)",
        [layout.css(), scenes, bare, url],
    )
    app = page.locator("#app").element_handle().content_frame()
    assert app is not None, "the stage has no window"
    app.wait_for_url(url)
    return page, app


class Film:
    """A film of the stage: a user's pointer and keyboard, photographed frame by frame.

    Every method that takes film time photographs the frames it lasts
    into ``frames_dir`` as ``00000.png``, ``00001.png`` and so on.  A
    film without a ``frames_dir`` is a rehearsal: everything happens,
    but its frames are not photographed.  (A page that the Browser tab
    shows live still is, for the tab: ``remote_browser.RemotePage``.)
    """

    def __init__(self, page: Page, app: Frame, layout: Layout, frames_dir: Path | None) -> None:
        """Start a film on a stage opened with ``open_stage``.

        Args:
            page: The stage page.
            app: The chat page's frame.
            layout: The stage's layout.
            frames_dir: Existing folder the frames are written to, or
                None to rehearse.
        """
        self.page = page
        self.app = app
        self.layout = layout
        self.frames_dir = frames_dir
        self.frames = 0
        self.title = ""
        self.sub = ""
        self.caption_opacity = 0.0
        self.scene = 0
        self.camera = home(layout)
        self.cursor_x = layout.width / 2
        self.cursor_y = layout.height / 2
        self.cursor_shown = False
        self.ripple_x = 0.0
        self.ripple_y = 0.0
        self.ripple_phase = 1.0
        # Where the browser's own pointer is: it follows the drawn one.
        self.mouse = (-1.0, -1.0)
        # What else moves on with every frame, called once the page's clock has
        # moved and before the picture is taken (``remote_browser.RemotePage``).
        self.each_frame: Callable[[], None] | None = None
        # What collects the errors of a browser context's pages, set by the script
        # that collects those of the stage's context; called with every context the
        # film opens besides (``remote_browser.RemotePage``).
        self.watch: Callable[[BrowserContext], None] | None = None
        page.context.clock.pause_at(world.NOW + PREROLL)

    def draw(self) -> None:
        """Set the stage to the film's present picture.

        The browser's own pointer is moved under the drawn one, so the
        page shows its hover states.
        """
        shot = {
            "ms": self.frames * FRAME_MS,
            "title": self.title,
            "sub": self.sub,
            "captionOpacity": self.caption_opacity,
            "scene": self.scene,
            "camera": {"x": self.camera.x, "y": self.camera.y, "scale": self.camera.scale},
            "cursor": {"x": self.cursor_x, "y": self.cursor_y, "shown": self.cursor_shown},
            "ripple": {"x": self.ripple_x, "y": self.ripple_y, "phase": self.ripple_phase},
        }
        self.page.evaluate("shot => window.stage.frame(shot)", shot)
        if self.cursor_shown and self.mouse != (self.cursor_x, self.cursor_y):
            self.mouse = (self.cursor_x, self.cursor_y)
            self.page.mouse.move(self.cursor_x, self.cursor_y)

    def frame(self) -> None:
        """Move the film on by one frame and photograph it."""
        self.page.context.clock.run_for(FRAME_MS)
        if self.each_frame is not None:
            self.each_frame()
        self.draw()
        if self.frames_dir is not None:
            self.page.screenshot(path=str(self.frames_dir / f"{self.frames:05d}.png"))
        self.frames += 1

    def still(self, path: Path) -> None:
        """Photograph the film's present picture into the PNG file ``path``."""
        self.draw()
        self.page.screenshot(path=str(path))

    def hold(self, ms: int) -> None:
        """Let ``ms`` of film pass."""
        for _ in range(frames_in(ms)):
            self.frame()

    def skip(self, ms: int) -> None:
        """Let ``ms`` pass in the chat page off the film: a cut in a time lapse.

        The page's clock jumps ahead, so its timers, elapsed times and
        "minutes ago" lines go on as if the film had waited.
        """
        if ms > 0:
            self.page.context.clock.fast_forward(ms)

    def settle(self, condition: str, timeout_s: float = 30) -> None:
        """Wait, off the film, until ``condition`` holds in the chat page.

        Args:
            condition: A JavaScript expression, evaluated in the chat page.
            timeout_s: Seconds of real time to wait at most.

        Raises:
            TimeoutError: ``condition`` did not hold in time.
        """
        deadline = time.monotonic() + timeout_s
        while not self.app.evaluate(condition):
            if time.monotonic() > deadline:
                raise TimeoutError(f"the chat page never reached: {condition}")
            self.page.context.clock.run_for(FRAME_MS)
            self.page.wait_for_timeout(30)

    def emit(self, event: dict[str, object]) -> None:
        """Deliver one daemon event to the chat page."""
        self.app.evaluate("event => window.__daemon.emit(event)", event)

    def caption(self, scene: int, title: str, sub: str) -> None:
        """Fade the caption band over to a new chapter.

        The film's first caption is there at once: the first frame is
        the picture of a viewer who has animations turned off.

        Args:
            scene: The chapter dot to light (0-based).
            title: The caption's headline.
            sub: The line under it.
        """
        fade = FADE_FRAMES if self.title else 0
        for step in range(fade):
            self.caption_opacity = 1 - (step + 1) / fade
            self.frame()
        self.scene, self.title, self.sub = scene, title, sub
        for step in range(fade):
            self.caption_opacity = (step + 1) / fade
            self.frame()
        self.caption_opacity = 1.0

    def glide(self, x: float, y: float, ms: int) -> None:
        """Move the pointer to a point of the picture.

        Args:
            x: Target in stage pixels from the left.
            y: Target in stage pixels from the top.
            ms: Film time the move takes.
        """
        x0, y0 = self.cursor_x, self.cursor_y
        self.cursor_shown = True
        steps = frames_in(ms)
        for step in range(1, steps + 1):
            k = ease(step / steps)
            self.cursor_x = x0 + (x - x0) * k
            self.cursor_y = y0 + (y - y0) * k
            self.frame()

    def point(self, target: Locator, ms: int | None = None) -> None:
        """Move the pointer to the middle of an element of the chat page.

        Args:
            target: The element.
            ms: Film time the move takes; None: what its length asks for (``glide_ms``).
        """
        target.scroll_into_view_if_needed()
        box = target.bounding_box()
        assert box is not None, f"not on the page: {target}"
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        if ms is None:
            ms = glide_ms(math.hypot(x - self.cursor_x, y - self.cursor_y))
        self.glide(x, y, ms)

    def click(self, target: Locator) -> None:
        """Move the pointer to an element of the chat page and click it.

        The click's ring follows the move.

        Args:
            target: The element; it must be what the pointer hits there.
        """
        self.point(target)
        target.click(trial=True)
        self.tap()

    def tap(self) -> None:
        """Click where the pointer is; the click's ring spreads from there."""
        self.ripple_x, self.ripple_y = self.cursor_x, self.cursor_y
        self.page.mouse.down()
        self.page.mouse.up()
        for step in range(RIPPLE_FRAMES):
            self.ripple_phase = step / RIPPLE_FRAMES
            self.frame()
        self.ripple_phase = 1.0

    def type(self, text: str, keys: int = KEYS_PER_FRAME) -> None:
        """Type ``text`` into the focused element.

        Args:
            text: What is typed.
            keys: Characters typed in one frame; more than ``KEYS_PER_FRAME``
                is a time lapse of a long text being typed.
        """
        for start in range(0, len(text), keys):
            self.page.keyboard.type(text[start : start + keys])
            self.frame()

    def press(self, key: str) -> None:
        """Press one key (Playwright's key names) and photograph the frame after."""
        self.page.keyboard.press(key)
        self.frame()

    def scroll(self, pane: Locator, pixels: int, ms: int) -> None:
        """Turn the mouse wheel over the pointer until ``pane`` has scrolled by ``pixels``.

        Every frame turns the wheel a little further and is photographed
        once the pane has followed, which it does a moment after the
        wheel's event: that wait is off the film.  So is the wait for a
        blend of the page to end (``BLEND_OVER``), before the first turn.

        Args:
            pane: The element of the chat page that scrolls, under the
                pointer, with at least ``pixels`` left to scroll.
            pixels: How far it scrolls: down if positive, up if negative.
            ms: Film time the scroll takes.

        Raises:
            TimeoutError: The pane did not follow the wheel.
        """
        self.settle(BLEND_OVER)
        top: float = pane.evaluate("pane => pane.scrollTop")
        steps = frames_in(ms)
        turned = 0
        for step in range(1, steps + 1):
            turn = round(pixels * ease(step / steps)) - turned
            turned += turn
            self.page.mouse.wheel(0, turn)
            deadline = time.monotonic() + SCROLL_TIMEOUT_S
            while abs(pane.evaluate("pane => pane.scrollTop") - top - turned) >= 1:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"the wheel did not scroll {pane} by {turned} pixels")
                self.page.wait_for_timeout(10)
            self.frame()

    def zoom(self, camera: Camera, ms: int) -> None:
        """Move the camera; the pointer stays on the spot of the window it is on.

        Args:
            camera: Where the camera ends.
            ms: Film time the move takes.
        """
        start = self.camera
        top = self.layout.caption_h
        spot_x = (self.cursor_x - start.x) / start.scale
        spot_y = (self.cursor_y - top - start.y) / start.scale
        steps = frames_in(ms)
        for step in range(1, steps + 1):
            k = ease(step / steps)
            self.camera = Camera(
                start.x + (camera.x - start.x) * k,
                start.y + (camera.y - start.y) * k,
                start.scale + (camera.scale - start.scale) * k,
            )
            self.cursor_x = self.camera.x + spot_x * self.camera.scale
            self.cursor_y = top + self.camera.y + spot_y * self.camera.scale
            self.frame()
