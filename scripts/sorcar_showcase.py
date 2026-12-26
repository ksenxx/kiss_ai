#!/usr/bin/env python3
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Render the marketing pictures of KISS Sorcar from the real chat page.

The page is the product's own (``kiss.server.web_server._build_html``)
over a fake daemon that answers from made-up data (``scripts/showcase/``),
so the pictures show the product as it is today and nobody's private work.

Written to ``OUT_DIR``:

* ``KISS-Sorcar-showcase.png`` - the welcome page in the dark theme
* ``KISS-Sorcar-showcase-light.png`` - the same in the light theme
* ``KISS-Sorcar-tour.gif`` - a tour of the features, looping
* ``KISS-Sorcar-tour.mp4`` - the same tour as a video

Usage::

    uv run python scripts/sorcar_showcase.py [OUT_DIR] [--scale N] [--scenes N] [--rehearse]

The GIF and the MP4 need ``ffmpeg``, and the tour's editor scene loads
the editor's code from its CDN, as the product does.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import ui_theme_screenshots as shots
from playwright.sync_api import Browser, BrowserContext, ConsoleMessage, WebError, sync_playwright
from showcase import app_page, encode, stage, storyboard

from kiss.core.kiss_tmp import kiss_tmp_dir

STILLS = (("dark", "KISS-Sorcar-showcase.png"), ("light", "KISS-Sorcar-showcase-light.png"))
# Device pixels per CSS pixel of the still pictures.
STILL_SCALE = 2
TOUR_GIF = "KISS-Sorcar-tour.gif"
TOUR_MP4 = "KISS-Sorcar-tour.mp4"


def report(path: Path) -> None:
    """Print the name and the size of a picture just written."""
    print(f"wrote {path} ({path.stat().st_size / 2**20:.2f} MiB)")


class Complaints:
    """The errors the chat page reported while it was photographed."""

    def __init__(self) -> None:
        """Start with nothing reported."""
        self.found: list[str] = []

    def watch(self, context: BrowserContext) -> None:
        """Collect the uncaught exceptions and console errors of ``context``'s pages."""
        context.on("weberror", self.uncaught)
        context.on("console", self.console)

    def uncaught(self, error: WebError) -> None:
        """Note an exception nothing in the page caught."""
        self.found.append(f"uncaught: {error.error}")

    def console(self, message: ConsoleMessage) -> None:
        """Note a console message of type ``error``, with the address it came from.

        For a resource that failed to load that is the resource's address.
        """
        if message.type == "error":
            self.found.append(f"console: {message.text} ({message.location['url']})")


def shoot_still(
    browser: Browser, base: str, theme: str, path: Path | None, complaints: Complaints
) -> None:
    """Photograph the welcome page in ``theme`` into ``path`` (None: rehearse only)."""
    layout = storyboard.STILL
    context = app_page.new_context(browser, layout.width, layout.height, STILL_SCALE)
    try:
        complaints.watch(context)
        page, app = stage.open_stage(context, base, layout, theme, 0, True)
        film = stage.Film(page, app, layout, None)
        storyboard.pose(film)
        if path is not None:
            film.still(path)
            report(path)
    finally:
        context.close()


def shoot_tour(
    browser: Browser,
    base: str,
    scale: float,
    scenes: int,
    frames_dir: Path | None,
    complaints: Complaints,
) -> int:
    """Play the tour's first ``scenes`` scenes and photograph their frames into ``frames_dir``.

    A ``frames_dir`` of None rehearses: nothing is photographed.

    Returns:
        The number of frames the scenes last.
    """
    layout = storyboard.FILM
    context = app_page.new_context(browser, layout.width, layout.height, scale)
    try:
        complaints.watch(context)
        page, app = stage.open_stage(context, base, layout, "dark", scenes, False)
        film = stage.Film(page, app, layout, frames_dir)
        # The page of the long build, which the Browser tab shows, has a context of its own.
        film.watch = complaints.watch
        storyboard.play(film, scenes)
        return film.frames
    finally:
        context.close()


def render(browser: Browser, base: str, out: Path | None, scale: float, scenes: int) -> list[str]:
    """Shoot the stills and the tour's first ``scenes`` scenes into ``out``.

    An ``out`` of None rehearses: everything is played, nothing is written.

    Returns:
        The errors the chat page reported; none when all went well.
    """
    complaints = Complaints()
    for theme, name in STILLS:
        shoot_still(browser, base, theme, out and out / name, complaints)
    if out is None:
        frames = shoot_tour(browser, base, scale, scenes, None, complaints)
    else:
        with tempfile.TemporaryDirectory(dir=kiss_tmp_dir(), prefix="showcase-frames-") as tmp:
            frames = shoot_tour(browser, base, scale, scenes, Path(tmp), complaints)
            encode.gif(Path(tmp), out / TOUR_GIF, storyboard.FILM.width)
            report(out / TOUR_GIF)
            encode.mp4(Path(tmp), out / TOUR_MP4)
            report(out / TOUR_MP4)
    total = len(storyboard.TOUR)
    print(f"tour: {scenes} of {total} scenes, {frames} frames, {frames / stage.FPS:.1f} s")
    return complaints.found


def main() -> int:
    """Render the pictures named on the command line; return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "out_dir", nargs="?", type=Path, default=kiss_tmp_dir() / "sorcar-showcase",
        help="folder the pictures are written to (default: %(default)s)",
    )
    parser.add_argument(
        "--scale", type=float, default=1,
        help="device pixels per CSS pixel of the tour's video (default: %(default)s)",
    )
    parser.add_argument(
        "--scenes", type=int, default=len(storyboard.TOUR), metavar="N",
        choices=range(1, len(storyboard.TOUR) + 1),
        help="play only the tour's first N scenes (default: all %(default)s)",
    )
    parser.add_argument(
        "--rehearse", action="store_true",
        help="play everything against the page and write no picture",
    )
    args = parser.parse_args()
    return run_film(parser, args, "the page", (), render, args.scale, args.scenes)


def run_film(
    parser: argparse.ArgumentParser, args: argparse.Namespace, pages: str,
    browser_args: Sequence[str], render: Callable[..., list[str]], *render_args: Any,
) -> int:
    """Render a film into ``args.out_dir``, or rehearse it; return the exit status.

    Without ``args.rehearse``, ffmpeg must be installed (else ``parser``
    stops the script) and the output folder is made, both before the
    minutes of photographing.  The media server and Chromium run while
    ``render(browser, base, out, *render_args)`` plays the film, and stop
    after it even when it fails; it returns the errors the pages
    reported, which are printed to stderr.

    Args:
        parser: The command line's parser.
        args: Its parsed arguments: ``rehearse`` and ``out_dir``.
        pages: What the rehearsal's verdict names ("the page", "the pages").
        browser_args: The command-line switches Chromium is launched with.
        render: Plays the film; an ``out`` of None rehearses only.
        *render_args: Passed to ``render`` after ``out``.

    Returns:
        1 when a page reported an error, else 0.
    """
    out = None if args.rehearse else args.out_dir
    if out is not None:
        if shutil.which("ffmpeg") is None:
            parser.error("ffmpeg is not installed (macOS: brew install ffmpeg)")
        out.mkdir(parents=True, exist_ok=True)
    server, base = shots.start_media_server()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(args=list(browser_args))
            try:
                complaints = render(browser, base, out, *render_args)
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
    for complaint in complaints:
        print(complaint, file=sys.stderr)
    if complaints:
        return 1
    if out is None:
        print(f"rehearsed: {pages} reported no error")
    return 0


if __name__ == "__main__":
    sys.exit(main())
