# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A web page an agent shows the user: live, in the chat page's Browser tab.

In the product an agent that needs the user on a web page calls
``show_browser``.  The page comes up in a Browser tab as a stream of
pictures of the browser that runs on the daemon's machine, and what the
user does on the picture is done on the page (``kiss/server/browser_tab.py``
and ``media/browserTab.js``).

Here the daemon machine's browser is a second page of the film's own
browser.  ``RemotePage`` has the fake daemon open the tab
(``daemon_content.js``: ``showPage``) and then, with every frame of the
film, keeps the page as large as the tab's screen, does on the page what
the tab's viewer did on its picture and sends the tab the page's picture
when it changed.
"""

from __future__ import annotations

import base64
import math
from typing import Any

from showcase import app_page, data_content, stage

# The quality of the pictures, as ``data_content.render_browser_frames`` takes them.
JPEG_QUALITY = 92
# Paint a picture into the tab and wait until the tab shows it: the page handles
# the event and decodes the picture off the film's clock.
PAINT = """async picture => {
  window.__daemon.content.streamFrame(picture);
  await window.__daemon.settled();
  await document.querySelector('img.browser-frame').decode();
}"""


# The Browser tab's screen as its last ``browserViewport`` command reported it.
VIEWPORT = "window.__daemon.content.viewport"


class RemotePage:
    """A page of a machine's browser while an agent shows it to the user.

    Attributes:
        page: The page itself.  What the agent does on it (a click, a
            typed text) is done here; the tab shows it with the next frame.
    """

    def __init__(self, film: stage.Film, name: str, detail: float, machine: str = "") -> None:
        """Show the page ``name`` in a Browser tab that opens by itself.

        The page is as large as the tab's screen.  Until ``hide`` it moves
        on with the film: its clock, its size, the viewer's input and its
        picture.

        Args:
            film: The film whose chat page shows the tab.
            name: The page, a key of ``data_content.BROWSER_URLS``.
            detail: How many times finer than the tab asks for the
                pictures are: the enlargement of the film's closest
                close-up on the tab, which then shows them sharp.
            machine: The registered machine whose browser has the page:
                the one the task that shows it runs on.  Empty for the
                daemon's own machine.
        """
        self.film = film
        app = film.app
        app.evaluate(
            "([name, machine]) => window.__daemon.content.showPage(name, machine)",
            [name, machine],
        )
        film.settle(f"!!{VIEWPORT}")
        view = app.evaluate(f"() => {VIEWPORT}")
        browser = film.page.context.browser
        assert browser is not None, "the film's page has no browser"
        self.context = app_page.new_context(
            browser, view["width"], view["height"], view["scale"] * detail
        )
        if film.watch is not None:
            film.watch(self.context)
        source = data_content.browser_page(name)
        app_page.route_html(self.context, source["url"], source["html"])
        self.page = self.context.new_page()
        self.page.goto(source["url"])
        self.sent = b""
        self.stream()
        film.each_frame = self.frame

    def frame(self) -> None:
        """Move the page on by one frame of the film.

        Its clock moves on, it takes the size of the tab's screen, what
        the viewer did on its picture since the frame before is done on
        it, and the tab gets its new picture.
        """
        self.context.clock.run_for(stage.FRAME_MS)
        self.fit()
        for event in self.film.app.evaluate("() => window.__daemon.content.takeInputs()"):
            self.replay(event)
        self.stream()

    def fit(self) -> None:
        """Give the page the size of the tab's screen, if the screen has another one now.

        The tab reports its screen's size when it changes (the pane that
        holds it filling the window, or going back beside the chat), and
        the daemon resizes its page to it (``browser_tab.py``: ``set_viewport``).
        """
        view = self.film.app.evaluate(f"() => {VIEWPORT}")
        size = {"width": view["width"], "height": view["height"]}
        if self.page.viewport_size != size:
            self.page.set_viewport_size(size)

    def replay(self, event: dict[str, Any]) -> None:
        """Do on the page what the viewer did on its picture.

        The film's viewer moves the pointer, clicks with the left button
        and presses keys; ``event`` is one of those, as ``browserTab.js``
        reports it in a ``browserInput`` command.
        """
        if event["kind"] == "key":
            if event["action"] == "down":
                self.page.keyboard.down(event["key"])
            else:
                self.page.keyboard.up(event["key"])
            return
        self.page.mouse.move(event["x"], event["y"])
        if event["action"] == "mousePressed":
            self.page.mouse.down()
        elif event["action"] == "mouseReleased":
            self.page.mouse.up()

    def stream(self) -> None:
        """Send the tab the page's picture if it is not the one the tab shows."""
        picture = self.page.screenshot(type="jpeg", quality=JPEG_QUALITY)
        if picture != self.sent:
            self.sent = picture
            self.film.app.evaluate(PAINT, base64.b64encode(picture).decode("ascii"))

    def point(self, selector: str) -> None:
        """Move the film's pointer to the picture of the page's element ``selector``."""
        film = self.film
        screen = film.app.locator(".browser-screen").bounding_box()
        box = self.page.locator(selector).bounding_box()
        size = self.page.viewport_size
        assert screen is not None and box is not None and size is not None, selector
        x = screen["x"] + (box["x"] + box["width"] / 2) / size["width"] * screen["width"]
        y = screen["y"] + (box["y"] + box["height"] / 2) / size["height"] * screen["height"]
        film.glide(x, y, stage.glide_ms(math.hypot(x - film.cursor_x, y - film.cursor_y)))

    def click(self, selector: str) -> None:
        """Click, as the tab's viewer, on the picture of the page's element ``selector``.

        The film's pointer moves to the element's picture and clicks
        there, once the chat page takes a click (``stage.BLEND_OVER``);
        the page gets the click with the next frame.
        """
        self.point(selector)
        self.film.settle(stage.BLEND_OVER)
        self.film.tap()

    def hide(self) -> None:
        """Close the tab, as the agent that has no more need of the user does; the page ends."""
        self.film.each_frame = None
        self.film.app.evaluate("() => window.__daemon.content.hidePage()")
        self.context.close()
