# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The chat page of the showcase: the real page over a fake daemon.

``app_html`` is the product's chat page (``web_server._build_html``)
with ``daemon.js`` and the ``daemon_<area>.js`` handlers in place of
``media/transport.js``; the handlers answer the page's commands from the
data that the ``data_<area>.py`` modules build.  An installation with
private features (:mod:`kiss.core.singularity`) has the areas that show
them, which follow the released ones.  ``new_context`` opens the browser
context the page is shown in, whose clock, time zone and language are
fixed, so every run shows the same times and dates.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import ui_theme_screenshots as shots
from playwright.sync_api import Browser, BrowserContext, Frame, Route
from showcase import (
    data_composer,
    data_content,
    data_history,
    data_panels,
    data_run,
    world,
)

from kiss.core import singularity

HERE = Path(__file__).resolve().parent

# The areas of the page, each with a handler script.  All but ``share``, which
# answers from what the page sends, have a data module too.
AREAS = ("history", "composer", "panels", "content", "run", "share")

private_areas = singularity.module("showcase")
"""The areas of the private features (:mod:`kiss.core.singularity`); None in a release."""


def showcase_data() -> dict[str, Any]:
    """Return the made-up data of every area that has any, keyed by area name.

    The handler scripts read it as ``window.__daemon.data.<area>``.
    """
    data: dict[str, Any] = {
        "history": data_history.build(),
        "composer": data_composer.build(),
        "panels": data_panels.build(),
        "content": data_content.build(),
        "run": data_run.build(),
    }
    if private_areas is not None:
        data.update(private_areas.showcase_data(world.NOW_MS))
    return data


# What the page has that the tour leaves out, of the Apps grid: the tiles that open the apps
# of KISS Office's own page (Documents, Presentations, Spreadsheets, Drive), a private feature
# (singularity/office) that the public repository lacks, and the tiles that a release has
# in the place of the enterprise version's apps (the seven of KISS Office, KISS Connect,
# SDLC, Baby TV), which open nothing (``data-enterprise`` in ``chat.html``).  They are hidden
# as the page hides a tile of its own, so that the page alone judges what is on show
# (``filterLauncherTiles`` in ``main.js``): the search finds no tile that is left out, and
# says that no app is found where it leaves none of the others.
# The page hears of a change to its grid, so they are hidden once its scripts have run.
LEFT_OUT = """<script>
document.addEventListener('DOMContentLoaded', () => {
  const tiles = '.launcher-tile[data-office-app], .launcher-tile[data-enterprise]';
  for (const tile of document.querySelectorAll(tiles)) tile.hidden = true;
});
</script>"""


def app_html() -> str:
    """Return the chat page with the fake daemon in place of its transport, less ``LEFT_OUT``."""
    # "</" would end the inline script element.
    data = json.dumps(showcase_data()).replace("</", "<\\/")
    scripts = [f"window.__SHOWCASE_DATA__ = {data};", (HERE / "daemon.js").read_text()]
    scripts += [(HERE / f"daemon_{area}.js").read_text() for area in AREAS]
    if private_areas is not None:
        scripts += private_areas.handler_scripts()
    page = shots.remote_page_html("\n".join(scripts))
    assert page.count("</head>") == 1, "the chat page has no single </head>"
    return page.replace("</head>", LEFT_OUT + "</head>")


def new_context(browser: Browser, width: int, height: int, scale: float) -> BrowserContext:
    """Open a browser context with the showcase's clock, time zone and language.

    Args:
        browser: The Playwright browser.
        width: Viewport width in CSS pixels.
        height: Viewport height in CSS pixels.
        scale: Device pixels per CSS pixel (2 for a print-quality capture).

    Returns:
        The context; its clock stands at ``world.NOW`` until a film
        moves it on (``stage.Film``).
    """
    context = browser.new_context(
        viewport={"width": width, "height": height},
        device_scale_factor=scale,
        timezone_id=world.TIMEZONE,
        locale="en-US",
    )
    context.clock.install(time=world.NOW)
    # The clock stands still while a page loads, however long that takes:
    # every timer the page starts at load counts from world.NOW.
    context.clock.pause_at(world.NOW)
    return context


def route_html(context: BrowserContext, url: str, html: str) -> None:
    """Serve ``html`` at ``url`` to every page and frame of ``context``."""
    context.route(url, _HtmlAnswer(html).fulfil)


class _HtmlAnswer:
    """A routed request's answer: one HTML document."""

    def __init__(self, html: str) -> None:
        self.html = html

    def fulfil(self, route: Route) -> None:
        """Answer ``route`` with the document."""
        route.fulfill(status=200, content_type="text/html", body=self.html)


def app_url(base: str) -> str:
    """Return the chat page's address on the media server at ``base``."""
    return f"{base}/__showcase__/app"


def prepare_context(
    context: BrowserContext, base: str, theme: str, sidebar_w: int, meta_w: int
) -> None:
    """Make ``context`` serve the chat page at ``app_url(base)`` as its user left it.

    What a user's browser remembers of the page is put into its
    ``localStorage``: the theme (``applyRemoteTheme`` in ``main.js``),
    "Don't show tips automatically", and the widths the user dragged
    the two side panels to (``loadPaneLayout``).

    Args:
        context: A context of ``new_context``.
        base: The media server's base URL (``shots.start_media_server``).
        theme: ``"dark"`` or ``"light"``.
        sidebar_w: Width of the Chats panel in CSS pixels.
        meta_w: The same for the panel on the right.
    """
    stored = {
        "kissTipsOptOut": "1",
        "kissRemoteTheme": theme,
        "kiss-sidebar-w": str(sidebar_w),
        "kiss-meta-w": str(meta_w),
    }
    # The script runs in every document of the context; the blank one a
    # frame starts with has no storage and throws on the attempt.
    context.add_init_script(
        f"try {{ for (const [key, value] of Object.entries({json.dumps(stored)}))"
        " localStorage.setItem(key, value); } catch {}"
    )
    route_html(context, app_url(base), app_html())


def wait_until_ready(frame: Frame) -> None:
    """Wait until the chat page in ``frame`` shows its app, at rest.

    The page un-hides ``#app`` when the daemon reports itself connected,
    which the fake daemon does in its answer to ``ready``.  It is at rest
    once it has handled the answers to everything it asked at load.
    """
    frame.wait_for_function(
        "() => !!window._testApi && document.getElementById('app').style.display !== 'none'",
        timeout=15000,
    )
    frame.evaluate("() => window.__daemon.idle()")
