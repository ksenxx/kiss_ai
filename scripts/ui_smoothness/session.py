# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The chat page of one source tree in headless Chromium, ready to be measured.

``serve_page`` serves the real page of a tree (``chat.html`` filled in by
``kiss.server.web_server._build_html`` and its ``/media`` files) with the
fake daemon of ``daemon.js`` in place of the WebSocket transport.
``Session`` opens that page in a browser of its own with the probes of
``probes.js`` in it and gives the scenarios what a user has: a mouse or a
finger, a keyboard, and time.  Animations stay as the page has them.
"""

from __future__ import annotations

import atexit
import collections
import http.server
import json
import mimetypes
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, cast

from playwright.sync_api import Playwright

HERE = Path(__file__).resolve().parent

IPHONE_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
)

# Browser contexts of the two profiles (playwright ``new_context`` arguments).
PROFILES: dict[str, dict[str, Any]] = {
    "desktop": {"viewport": {"width": 1440, "height": 900}},
    "phone": {
        "viewport": {"width": 390, "height": 844},
        "user_agent": IPHONE_UA,
        "has_touch": True,
        "is_mobile": True,
    },
}

# What a returning user's browser already holds: the tips window and the
# swipe hint were dismissed, so neither opens over the scenario.
STORAGE_JS = """
try {
  localStorage.setItem('kissTipsOptOut', '1');
  localStorage.setItem('kiss-swipe-hint-dismissed', '1');
} catch {}
"""

# CDP Performance.getMetrics name -> metric of the report and its scale.
WORK = {
    "LayoutCount": ("layouts", 1),
    "RecalcStyleCount": ("style_recalcs", 1),
    "LayoutDuration": ("layout_ms", 1000),
    "RecalcStyleDuration": ("style_ms", 1000),
    "ScriptDuration": ("script_ms", 1000),
    "TaskDuration": ("task_ms", 1000),
}

# Milliseconds between two steps of a drag: one per frame at 60 Hz.
DRAG_STEP_MS = 16
# A finger has to move further than this before the browser scrolls
# (Chromium takes the first 15px of a stroke); pixels.
TOUCH_SLOP = 20

# Begin a phase of the scenario once the next frame was drawn and sampled.
MARK_JS = """async ([name, options]) => {
  await window.__smooth.settle();
  window.__smooth.mark(name, options);
}"""

# Resolve once the scroll position of an element has rested for six
# frames: the wheel's smooth scroll or the finger's stroke is over.  A
# page that keeps moving it is not waited for longer than 600 ms: what
# it does from there on is for the next phase to report.
REST_JS = """el => new Promise(resolve => {
  const deadline = performance.now() + 600;
  let last = el.scrollTop;
  let still = 0;
  (function check() {
    still = el.scrollTop === last ? still + 1 : 0;
    last = el.scrollTop;
    if (still >= 6 || performance.now() >= deadline) resolve();
    else requestAnimationFrame(check);
  })();
})"""

# The scroll position of an element and the largest it can have.
SCROLL_JS = "el => [el.scrollTop, el.scrollHeight - el.clientHeight]"


def _displaced(before: dict[str, Any] | None, after: dict[str, Any] | None) -> bool:
    """Return whether an anchor is not back where it was (``__smooth.boxes()`` records).

    An anchor the user could see neither before nor after has not moved
    for them; one that came or went, is another element now, or has
    another box, has.
    """
    if before is None or after is None:
        return bool((before or after or {}).get("seen"))
    if not (before["seen"] or after["seen"]):
        return False
    return bool(
        before["seen"] != after["seen"]
        or before["element"] != after["element"]
        or max(abs(a - b) for a, b in zip(before["box"], after["box"])) > 1
    )


class _PageServer(http.server.ThreadingHTTPServer):
    """A loopback server for the chat page and its media files.

    The page asks for some forty files at once; with the default queue
    of five pending connections the kernel resets the rest on a busy
    machine, so the queue is as long as the burst.
    """

    request_queue_size = 128
    page_html = b""
    media: Any = None


class _Handler(http.server.BaseHTTPRequestHandler):
    """Answer ``/`` with the chat page and ``/media/<name>`` as the daemon does."""

    def do_GET(self) -> None:  # noqa: N802
        """Serve the page or one media file; anything else is a 404."""
        server = cast(_PageServer, self.server)
        path = self.path.split("?", 1)[0]
        if path == "/":
            body, kind = server.page_html, "text/html; charset=utf-8"
        else:
            name = path.rsplit("/", 1)[-1]
            try:
                body = server.media(name)
            except OSError:
                self.send_error(404)
                return
            kind = mimetypes.guess_type(name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Log nothing."""


def serve_page(tree: Path) -> tuple[http.server.ThreadingHTTPServer, str]:
    """Serve the chat page of the source tree *tree* on a free loopback port.

    The page and its files are built by the tree's own ``kiss`` package,
    so *tree* is put first on ``sys.path``; a process that already
    imported ``kiss`` from elsewhere is refused.  The user's KISS home
    is kept out of the page (tips, tricks, saved settings): unless
    ``KISS_HOME`` names one, an empty home is made and deleted when the
    process exits.

    Returns:
        The running server (``shutdown()`` stops it) and the page's URL.
    """
    tree = tree.resolve()
    if "KISS_HOME" not in os.environ:
        os.environ["KISS_HOME"] = tempfile.mkdtemp(prefix="ui-smoothness-home-")
        atexit.register(shutil.rmtree, os.environ["KISS_HOME"], ignore_errors=True)
    for folder in ("projects", "src"):
        if str(tree / folder) not in sys.path:
            sys.path.insert(0, str(tree / folder))
    from kiss.server import helpers, web_server

    origin = Path(web_server.__file__).resolve()
    if not origin.is_relative_to(tree):
        raise SystemExit(
            f"kiss is already imported from {origin}, not from {tree}: "
            f"run with PYTHONPATH={tree}/src:{tree}/projects"
        )
    page = web_server._build_html()
    tags = re.findall(r'<script src="[^"]*transport\.js[^"]*"></script>', page)
    assert len(tags) == 1, "the chat page no longer loads media/transport.js"
    daemon = (HERE / "daemon.js").read_text(encoding="utf-8")
    server = _PageServer(("127.0.0.1", 0), _Handler)
    server.page_html = page.replace(tags[0], "<script>" + daemon + "</script>").encode("utf-8")
    server.media = helpers.media_bytes
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/"


class Session:
    """One chat page under measurement, in a browser of its own.

    A scenario drives the page through ``press``, ``drag``, ``scroll``,
    ``type`` and ``key`` and tells the probes what it is doing with
    ``phase``.  ``begin`` and ``end`` bracket the measured part; a
    session opened with ``from_load`` measures from the first byte of
    the page instead, with no ``begin``.
    """

    def __init__(
        self,
        playwright: Playwright,
        url: str,
        profile: str,
        from_load: bool = False,
        storage: dict[str, str] | None = None,
        slowdown: float = 1,
    ) -> None:
        """Open the page at *url* in the browser context of *profile*.

        Args:
            playwright: The running Playwright.
            url: The page (``serve_page``).
            profile: ``"desktop"`` or ``"phone"`` (``PROFILES``).
            from_load: Measure from the first byte of the page on.
            storage: ``localStorage`` items the browser holds before the page loads.
            slowdown: How many times slower the page's processor is than
                this machine's (a phone is several times slower than a
                server; CDP ``Emulation.setCPUThrottlingRate``).
        """
        self.profile = profile
        self.touch = bool(PROFILES[profile].get("has_touch"))
        self.errors: list[str] = []
        self.browser = playwright.chromium.launch(headless=True)
        self.context = self.browser.new_context(**PROFILES[profile])
        self.context.add_init_script(STORAGE_JS)
        for key, value in (storage or {}).items():
            item = f"{json.dumps(key)}, {json.dumps(value)}"
            self.context.add_init_script(f"try {{ localStorage.setItem({item}); }} catch {{}}")
        if from_load:
            self.context.add_init_script("window.__smoothFromLoad = true;")
        self.context.add_init_script(path=str(HERE / "probes.js"))
        self.page = self.context.new_page()
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.cdp = self.context.new_cdp_session(self.page)
        self.cdp.send("Performance.enable")
        if slowdown != 1:
            self.cdp.send("Emulation.setCPUThrottlingRate", {"rate": slowdown})
        self._work = self.work()
        self._boxes: dict[str, Any] = {}
        self.page.goto(url, wait_until="load")
        self.page.wait_for_function("() => window.__daemon && window.__daemon.booted")

    def close(self) -> None:
        """Close the browser."""
        self.browser.close()

    # -- measuring --------------------------------------------------------

    def work(self) -> dict[str, float]:
        """Return the main thread's counters so far (``WORK``), times in milliseconds."""
        metrics = self.cdp.send("Performance.getMetrics")["metrics"]
        values = {metric["name"]: metric["value"] for metric in metrics}
        return {name: values[key] * scale for key, (name, scale) in WORK.items()}

    def begin(self) -> None:
        """Begin the measured part of a scenario: start the probes now."""
        self._work = self.work()
        self._boxes = self.page.evaluate(
            "() => { window.__smooth.start(); return window.__smooth.boxes(); }"
        )

    def phase(
        self, name: str, moves: tuple[str, ...] | str = (), follow: bool = False,
        reader: bool = False, layout_width: int = 0,
    ) -> None:
        """Begin phase *name* of the scenario.

        The phase begins once the next frame was drawn, so what the
        page drew in answer to the input sent so far belongs to the
        phase before.

        Args:
            name: Shown with every shift and jump of the phase.
            moves: The anchors (``probes.js``) the scenario itself moves in
                this phase; or ``"pointer"`` in a phase in which the
                pointer is held down and drags: an anchor may then move
                with it, along each axis no further in total than the
                pointer has travelled since it went down.
            follow: The reader is at the newest line and is kept there.
            reader: The reader scrolled up; the line under their eye must stay.
            layout_width: The width of the window at which the page changes
                its layout, in a phase that drags the window's edge over
                it: in the frame in which the width goes over it (and in
                the next, in which the page's script answers), the fixed
                anchors may move across the page as far as the other
                layout has them.  0: the phase resizes over no such width.
        """
        options = {"moves": moves if moves == "pointer" else list(moves), "follow": follow,
                   "reader": reader, "layout_width": layout_width}
        self.page.evaluate(MARK_JS, [name, options])

    def end(self, round_trip: bool) -> tuple[dict[str, Any], dict[str, float], Any]:
        """End the measured part.

        Args:
            round_trip: The scenario undid everything it did, so every
                anchor must be back in the box it had at ``begin``.

        Returns:
            The probes' raw records, the main thread's work during the
            measured part (``WORK``), and the anchors that are not back in
            place (None unless *round_trip*).
        """
        raw, boxes = self.page.evaluate("() => [window.__smooth.stop(), window.__smooth.boxes()]")
        now = self.work()
        work = {name: round(now[name] - self._work[name], 2) for name in now}
        residue = None
        if round_trip:
            residue = [
                {"anchor": name, "before": self._boxes.get(name), "after": boxes.get(name)}
                for name in sorted(self._boxes.keys() | boxes.keys())
                if _displaced(self._boxes.get(name), boxes.get(name))
            ]
        return raw, work, residue

    def idle(self, seconds: float = 3.0) -> dict[str, float]:
        """Measure the work of the page while nothing happens for *seconds*.

        The probes must be stopped: their frame loop is work.

        Returns:
            ``idle_frames`` (frames the compositor drew), ``idle_main_frames``
            (frames the main thread took part in), ``idle_layouts``,
            ``idle_style_recalcs`` and ``idle_script_ms``.
        """
        before = self.work()
        self.browser.start_tracing(
            page=self.page, categories=["-*", "disabled-by-default-devtools.timeline.frame"]
        )
        time.sleep(seconds)
        events = json.loads(self.browser.stop_tracing())["traceEvents"]
        after = self.work()
        names = collections.Counter(event["name"] for event in events)
        return {
            "idle_frames": names["DrawFrame"],
            "idle_main_frames": names["BeginMainThreadFrame"],
            "idle_layouts": after["layouts"] - before["layouts"],
            "idle_style_recalcs": after["style_recalcs"] - before["style_recalcs"],
            "idle_script_ms": round(after["script_ms"] - before["script_ms"], 2),
        }

    # -- the user ---------------------------------------------------------

    def wait(self, ms: float) -> None:
        """Let *ms* milliseconds pass."""
        time.sleep(ms / 1000)

    def box(self, selector: str) -> tuple[float, float, float, float]:
        """Return left, top, width and height of the element *selector* in the viewport."""
        rect = self.page.evaluate(
            """selector => {
              const el = document.querySelector(selector);
              if (!el || !el.getClientRects().length) return null;
              const r = el.getBoundingClientRect();
              return [r.left, r.top, r.width, r.height];
            }""",
            selector,
        )
        if rect is None:
            raise LookupError(f"{selector} is not on the page ({self.profile})")
        return cast(tuple[float, float, float, float], tuple(rect))

    def center(self, selector: str) -> tuple[float, float]:
        """Return the viewport point at the middle of the element *selector*."""
        left, top, width, height = self.box(selector)
        return left + width / 2, top + height / 2

    def press_at(self, x: float, y: float) -> None:
        """Click (mouse) or tap (touch) the viewport point (*x*, *y*)."""
        if self.touch:
            self.page.touchscreen.tap(x, y)
        else:
            self.page.mouse.click(x, y)

    def press(self, selector: str) -> None:
        """Click or tap the middle of the element *selector*, as it lies now.

        Unlike Playwright's ``click`` this neither scrolls the element
        into view nor waits for it to stop moving: the user does not.
        """
        self.press_at(*self.center(selector))

    def drag(
        self, x0: float, y0: float, x1: float, y1: float, ms: float,
        then: str | None = None, hold_ms: float = 0,
    ) -> None:
        """Drag from (*x0*, *y0*) to (*x1*, *y1*) in about *ms* milliseconds.

        The mouse drags with its button held; a finger drags with real
        touch events (CDP ``Input.dispatchTouchEvent``).  The pointer
        moves once per frame and is released at the end point.

        Args:
            x0: Where the pointer goes down.
            y0: Where the pointer goes down.
            x1: Where it is released.
            y1: Where it is released.
            ms: The time the move takes.
            then: The phase that begins when the pointer is released: what
                the page does from there on is its own doing, not the
                drag's.  The pointer rests for a frame first, so that its
                last move is on screen.  None keeps the phase of the drag.
            hold_ms: Rest so long at the end point before the release (a
                finger that rests does not fling).
        """
        # Chromium answers a touch move when its frame is done, a mouse
        # move at once: only the mouse has to be paced here.  Press and
        # release take a frame each.
        steps = max(1, round(ms / DRAG_STEP_MS) - (2 if self.touch else 0))
        self._pointer("down", x0, y0)
        for step in range(1, steps + 1):
            if not self.touch:
                time.sleep(DRAG_STEP_MS / 1000)
            share = step / steps
            self._pointer("move", x0 + (x1 - x0) * share, y0 + (y1 - y0) * share)
        if hold_ms:
            time.sleep(hold_ms / 1000)
            self._pointer("move", x1, y1)
        if then is not None:
            self.phase(then)
        self._pointer("up", x1, y1)

    def _pointer(self, action: str, x: float, y: float) -> None:
        """Press, move or release the mouse button or the finger at (*x*, *y*)."""
        if self.touch:
            kind = {"down": "touchStart", "move": "touchMove", "up": "touchEnd"}[action]
            points = [] if action == "up" else [{"x": x, "y": y, "id": 0}]
            self.cdp.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": points})
        elif action == "move":
            self.page.mouse.move(x, y)
        else:
            self.page.mouse.move(x, y)
            getattr(self.page.mouse, action)()

    def scroll(self, selector: str, dy: float) -> None:
        """Scroll the element *selector* by *dy* pixels (positive: towards its end).

        The mouse turns its wheel over the element, 100px per notch; a
        finger drags the content the other way, at most two thirds of
        the element's height per stroke, and rests before it lifts (a
        finger that rests does not fling).  The gesture can fall short:
        the browser takes the first pixels of a stroke (``TOUCH_SLOP``)
        for telling a drag from a tap, and a page that keeps its reader
        at the newest line pulls back at first.  So the user looks
        where the list has come to rest and goes on, until it is *dy*
        away from where it was (a finger: within the slop of that), at
        its end, or does not move any more, and gives up after eight
        tries.
        """
        x, y = self.center(selector)
        reach = self.box(selector)[3] * 2 / 3 if self.touch else 100.0
        close = TOUCH_SLOP if self.touch else 2
        goal = self.page.eval_on_selector(selector, SCROLL_JS)[0] + dy
        if not self.touch:
            self.page.mouse.move(x, y)
        for _ in range(8):
            start, end = self.page.eval_on_selector(selector, SCROLL_JS)
            left = max(0.0, min(end, goal)) - start
            while abs(left) >= close:
                stroke = max(-reach, min(reach, left))
                if self.touch:
                    self.drag(x, y + stroke / 2, x, y - stroke / 2, 150, hold_ms=120)
                else:
                    self.page.mouse.wheel(0, stroke)
                    time.sleep(DRAG_STEP_MS / 1000)
                left -= stroke
            self.page.eval_on_selector(selector, REST_JS)
            now, end = self.page.eval_on_selector(selector, SCROLL_JS)
            if abs(max(0.0, min(end, goal)) - now) < close or abs(now - start) < 1:
                return

    def resize(self, width: int, height: int) -> None:
        """Give the window the size *width* x *height* and wait for a frame drawn at it.

        A window dragged by its edge has one size per frame.  Without
        the wait, two or three sizes of a quick resize land in one
        frame, another number of them in every run, and what an anchor
        moves in that frame changes with it.
        """
        self.page.set_viewport_size({"width": width, "height": height})
        self.page.evaluate("() => window.__smooth.settle()")

    def type(self, text: str, delay_ms: float = 0) -> None:
        """Type *text* on the keyboard into the focused element, a key per frame at most.

        A person's next key comes when the page has drawn the last one.
        Keys that come faster than the page draws (a slowed processor)
        queue up, and the browser serves keys and frames before every
        other task: the task that samples a frame (``probes.js``) then
        waits until the typing is over, and finds what faded in or
        slid meanwhile in its place all at once.
        """
        for key in text:
            self.page.keyboard.type(key, delay=delay_ms)
            self.page.evaluate("() => window.__smooth.settle()")

    def key(self, name: str) -> None:
        """Press and release the key *name* (``"Escape"``, ``"Control+a"``)."""
        self.page.keyboard.press(name)

    def daemon(self, call: str, *args: Any) -> Any:
        """Call ``window.__daemon.<call>(*args)``, the fake daemon of ``daemon.js``."""
        return self.page.evaluate(
            "([call, args]) => window.__daemon[call](...args)", [call, list(args)]
        )
