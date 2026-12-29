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

A picture whose page lost a request because the machine's network
changed meanwhile (``NETWORK_CHANGED``) is shot again; stderr says so.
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
from playwright.sync_api import (
    Browser,
    BrowserContext,
    ConsoleMessage,
    Request,
    WebError,
    sync_playwright,
)
from showcase import app_page, encode, stage, storyboard

from kiss.core.kiss_tmp import kiss_tmp_dir

STILLS = (("dark", "KISS-Sorcar-showcase.png"), ("light", "KISS-Sorcar-showcase-light.png"))
# Device pixels per CSS pixel of the still pictures.
STILL_SCALE = 2
TOUR_GIF = "KISS-Sorcar-tour.gif"
TOUR_MP4 = "KISS-Sorcar-tour.mp4"
# How Chromium fails a request that it ended because a network link of the machine came
# or went (Wi-Fi, a VPN, a container of another program): the requests that wait for a
# connection and those that share one end so then, whichever server they asked.
NETWORK_CHANGED = "net::ERR_NETWORK_CHANGED"
# Takes of one picture at most.  Only a take that the network cut is shot again.  Beside
# containers that changed the machine's addresses 86 times a minute, as those of a full
# test run do at their peak, one take in seven was cut, and three in a row in one run of 60.
TAKES = 5


def report(path: Path) -> None:
    """Print the name and the size of a picture just written."""
    print(f"wrote {path} ({path.stat().st_size / 2**20:.2f} MiB)")


class NetworkChangeError(Exception):
    """A take lost requests of its pages to a change of the machine's network."""


class Complaints:
    """The errors the chat page reported while it was photographed."""

    def __init__(self) -> None:
        """Start with nothing reported."""
        self.found: list[str] = []
        # The addresses of the requests that a change of the machine's network ended.
        self.cut: list[str] = []
        # The contexts watched, in the order they came: ``retake`` closes those of a take
        # that it does not keep.
        self.watched: list[BrowserContext] = []

    def watch(self, context: BrowserContext) -> None:
        """Collect the uncaught exceptions, console errors and cut requests of ``context``."""
        self.watched.append(context)
        context.on("weberror", self.uncaught)
        context.on("console", self.console)
        context.on("requestfailed", self.failed)

    def uncaught(self, error: WebError) -> None:
        """Note an exception nothing in the page caught."""
        self.found.append(f"uncaught: {error.error}")

    def console(self, message: ConsoleMessage) -> None:
        """Note a console message of type ``error``, with the address it came from.

        For a resource that failed to load that is the resource's address.
        """
        if message.type == "error":
            self.found.append(f"console: {message.text} ({message.location['url']})")

    def failed(self, request: Request) -> None:
        """Note a request that Chromium ended because the machine's network changed."""
        if request.failure == NETWORK_CHANGED:
            self.cut.append(request.url)

    def raise_if_cut(self) -> None:
        """Raise ``NetworkChangeError`` when the machine's network ended a request of the pages."""
        if self.cut:
            raise NetworkChangeError(
                f"requests that ended with {NETWORK_CHANGED}: {len(self.cut)}, first {self.cut[0]}"
            )


def retake[T](complaints: Complaints, what: str, take: Callable[..., T], *args: Any) -> T:
    """Shoot ``what`` with ``take(*args, complaints)``, again when the network cut the take.

    Chromium ends every request that waits for a connection when a network
    link of the machine comes or goes (``NETWORK_CHANGED``).  The page then
    lacks a file: a stylesheet or a script of its load, for which it loads
    itself again (``media/assetLoadGuard.js``) while the browser's line
    about the file stays; or the editor's code, without which it shows
    plain text.  That is the machine's doing, not the page's, and such a
    take shows nothing about the page: stderr names it, it is thrown away
    with everything its pages reported, and ``what`` is shot again, up to
    ``TAKES`` times in all.  A take that the network did not cut is final,
    whatever went wrong in it.

    A take that is not kept, because it failed or the network cut it,
    leaves no page behind: the contexts that ``complaints`` came to watch
    during it and that it left open are closed here, so that nothing they
    report later is taken for the next take's.

    Args:
        complaints: Collects what the pages report; a take that is thrown
            away leaves nothing in it.
        what: The picture's name in the line that stderr gets.
        take: Shoots the picture in browser contexts of its own, each of
            which ``complaints``, its last argument, watches.  It writes
            and reports a picture only once they are closed and the
            network cut none of their requests.
        *args: The arguments of ``take`` before ``complaints``.

    Returns:
        What the take that was kept returned.

    Raises:
        NetworkChangeError: The network cut the last take too.  When that
            take failed with an error of its own, that error is raised.
    """
    takes = 0
    while True:
        takes += 1
        reported = len(complaints.found)
        watched = len(complaints.watched)
        try:
            shot = take(*args, complaints)
            complaints.raise_if_cut()
            return shot
        except Exception:
            # What the pages report as they close is still this take's.
            for context in complaints.watched[watched:]:
                context.close()
            if not complaints.cut:
                raise
            then = "shooting it again" if takes < TAKES else f"giving up after {TAKES} takes"
            print(
                f"{what}: the network of this machine changed under the take ({NETWORK_CHANGED},"
                f" requests it ended: {len(complaints.cut)}): {then}",
                file=sys.stderr,
            )
            if takes == TAKES:
                raise
        del complaints.found[reported:]
        complaints.cut.clear()


def shoot_still(
    browser: Browser, base: str, theme: str, path: Path | None, complaints: Complaints
) -> None:
    """Photograph the welcome page in ``theme`` into ``path`` (None: rehearse only).

    The picture is written once the page is closed and the network cut none
    of its requests.

    Raises:
        NetworkChangeError: The network cut a request of the page: nothing was written.
    """
    layout = storyboard.STILL
    context = app_page.new_context(browser, layout.width, layout.height, STILL_SCALE)
    try:
        complaints.watch(context)
        page, app = stage.open_stage(context, base, layout, theme, 0, True)
        film = stage.Film(page, app, layout, None)
        storyboard.pose(film)
        # A rehearsal takes no picture.
        picture = b"" if path is None else film.still()
    finally:
        context.close()
    complaints.raise_if_cut()
    if path is not None:
        path.write_bytes(picture)
        report(path)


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

    Raises:
        NetworkChangeError: The network cut a request of the page's load: no scene was played.
    """
    layout = storyboard.FILM
    context = app_page.new_context(browser, layout.width, layout.height, scale)
    try:
        complaints.watch(context)
        page, app = stage.open_stage(context, base, layout, "dark", scenes, False)
        complaints.raise_if_cut()
        film = stage.Film(page, app, layout, frames_dir)
        # The page of the long build, which the Browser tab shows, has a context of its own.
        film.watch = complaints.watch
        storyboard.play(film, scenes)
        return film.frames
    finally:
        context.close()


def record_tour(
    browser: Browser, base: str, scale: float, scenes: int, out: Path, complaints: Complaints
) -> int:
    """Shoot the tour's first ``scenes`` scenes and encode them into ``out`` as GIF and video.

    The frames are photographed into a folder that this take alone has.

    Returns:
        The number of frames the scenes last.

    Raises:
        NetworkChangeError: The network cut a request of the page: nothing was encoded.
    """
    with tempfile.TemporaryDirectory(dir=kiss_tmp_dir(), prefix="showcase-frames-") as tmp:
        frames = shoot_tour(browser, base, scale, scenes, Path(tmp), complaints)
        complaints.raise_if_cut()
        encode.gif(Path(tmp), out / TOUR_GIF, storyboard.FILM.width)
        report(out / TOUR_GIF)
        encode.mp4(Path(tmp), out / TOUR_MP4)
        report(out / TOUR_MP4)
    return frames


def render(browser: Browser, base: str, out: Path | None, scale: float, scenes: int) -> list[str]:
    """Shoot the stills and the tour's first ``scenes`` scenes into ``out``.

    An ``out`` of None rehearses: everything is played, nothing is written.
    A picture that the machine's network cut is shot again (``retake``).

    Returns:
        The errors the chat page reported; none when all went well.
    """
    complaints = Complaints()
    for theme, name in STILLS:
        path = out and out / name
        retake(complaints, f"the {theme} still", shoot_still, browser, base, theme, path)
    if out is None:
        frames = retake(complaints, "the tour", shoot_tour, browser, base, scale, scenes, None)
    else:
        frames = retake(complaints, "the tour", record_tour, browser, base, scale, scenes, out)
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
