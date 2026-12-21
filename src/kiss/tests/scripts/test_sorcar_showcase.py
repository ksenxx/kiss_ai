# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of ``scripts/sorcar_showcase.py``, which renders the marketing pictures.

The real script runs as a child process: it loads the product's chat page
in Playwright's Chromium over the fake daemon of ``scripts/showcase/`` and
plays the still pictures' pose and the tour on it.  A tour scene that
presses something the page no longer has fails here.

Not reachable without a chat page that misbehaves: the exit status 1 of
``main`` when the page reported an error while it was photographed.  What
makes a complaint is tested on a real page of its own below.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from kiss.core import singularity

SCRIPTS = Path(__file__).resolve().parents[4] / "scripts"
PICTURES = (
    "KISS-Sorcar-showcase.png",
    "KISS-Sorcar-showcase-light.png",
    "KISS-Sorcar-tour.gif",
    "KISS-Sorcar-tour.mp4",
)
# A page that logs, logs an error, throws and shows a picture its server does not have.
BROKEN_URL = "http://showcase.test/page"
MISSING_URL = "http://showcase.test/gone.png"
BROKEN_PAGE = (
    "<script>console.log('fine'); console.error('broken'); throw new Error('lost')</script>"
    "<img src='/gone.png'>"
)
# The areas of the fake daemon that a release has data of.
RELEASED_AREAS = ["composer", "content", "history", "panels", "run"]
# The tiles of the Apps grid that the tour shows: of a release, and of the page with the
# private features, which has the tiles of their apps after them.
RELEASED_TILES = ["terminal-btn", "browser-btn"]
PRIVATE_TILES = [*RELEASED_TILES, "connect-btn", "sdlc-btn", "simpleapp-btn"]
# Prints the areas that the fake daemon behind the showcase's chat page has data of,
# then the tiles that the page's Apps grid shows.
ASK_THE_PAGE_FOR_ITS_AREAS_AND_TILES = (
    "from kiss.tests.scripts.test_sorcar_showcase import _rehearsal, _shown_tiles\n"
    "with _rehearsal() as film:\n"
    "    print(sorted(film.app.evaluate('() => Object.keys(window.__daemon.data)')))\n"
    "    print(_shown_tiles(film))\n"
)


def _run(tmp_path: Path, *args: str, path: str | None = None) -> subprocess.CompletedProcess[str]:
    """Run the script in the empty folder ``cwd`` of *tmp_path*, with a temp directory of its own.

    *path* replaces the child's ``PATH``.  Where Playwright has no browser
    installed there is nothing to run, and the calling test is skipped.
    """
    temp, cwd = tmp_path / "temp", tmp_path / "cwd"
    temp.mkdir(exist_ok=True)
    cwd.mkdir(exist_ok=True)
    env = {**os.environ, "TMPDIR": str(temp), "TEMP": str(temp), "TMP": str(temp), "COLUMNS": "500"}
    if path is not None:
        env["PATH"] = path
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / "sorcar_showcase.py"), *args], cwd=cwd, env=env,
        capture_output=True, text=True, timeout=900, check=False,
    )
    if "Executable doesn't exist" in done.stderr:
        pytest.skip("Playwright's Chromium is not installed")
    return done


def _script_module(name: str) -> ModuleType:
    """Import a module of ``scripts/`` the way the script itself finds it."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    return importlib.import_module(name)


def _launch(playwright: Any) -> Any:
    """Launch Chromium, or skip the calling test where it is not installed."""
    try:
        return playwright.chromium.launch()
    except Exception as error:
        if "Executable doesn't exist" in str(error):
            pytest.skip("Playwright's Chromium is not installed")
        raise


@contextlib.contextmanager
def _rehearsal() -> Iterator[Any]:
    """Open the showcase's chat page on the tour's stage and yield a film of it that rehearses.

    The page must not report an error while the calling test drives it.  The
    test is skipped where Playwright or its Chromium is not installed.
    """
    sync_api = pytest.importorskip("playwright.sync_api")
    show = _script_module("sorcar_showcase")
    shots = _script_module("ui_theme_screenshots")
    app_page = _script_module("showcase.app_page")
    stage = _script_module("showcase.stage")
    layout = _script_module("showcase.storyboard").FILM
    complaints = show.Complaints()
    server, base = shots.start_media_server()
    try:
        with sync_api.sync_playwright() as playwright:
            browser = _launch(playwright)
            context = app_page.new_context(browser, layout.width, layout.height, 1)
            complaints.watch(context)
            page, app = stage.open_stage(context, base, layout, "dark", 1, False)
            yield stage.Film(page, app, layout, None)
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
    assert complaints.found == []


def _shown_tiles(film: Any) -> list[str]:
    """Bring the Apps grid of *film*'s chat page on show and return the ids of its visible tiles."""
    grid = _script_module("showcase.storyboard").show_view(film, "launcher")
    return [tile.get_attribute("id") for tile in grid.locator(".launcher-tile:visible").all()]


def _editor_cdn_answers() -> bool:
    """Whether the CDN answers that the chat page loads its editor from (``main.js``)."""
    try:
        with urllib.request.urlopen(
            "https://cdn.jsdelivr.net/npm/monaco-editor/package.json", timeout=15
        ) as answer:
            return bool(answer.status == 200)
    except OSError:
        return False


def _brightness(picture: Path) -> int:
    """Return the mean brightness (0 to 255) of *picture*, as ``ffmpeg`` measures it."""
    gray = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(picture), "-vf", "scale=1:1", "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True, check=True,
    ).stdout
    return gray[0]


def _fetch(url: str, together: threading.Barrier, failures: list[str]) -> None:
    """Read *url* at the moment every thread of *together* is ready; note a failure."""
    together.wait()
    try:
        with urllib.request.urlopen(url, timeout=30) as answer:
            answer.read()
    except OSError as error:
        failures.append(repr(error))


def _serve_broken_page(route: Any) -> None:
    """Answer ``BROKEN_URL`` with the broken page and everything else with a 404."""
    if route.request.url == BROKEN_URL:
        route.fulfill(content_type="text/html", body=BROKEN_PAGE)
    else:
        route.fulfill(status=404)


def _is_about_the_missing_picture(message: Any) -> bool:
    """Whether a console message comes from ``MISSING_URL``."""
    return bool(message.location["url"] == MISSING_URL)


def test_the_rehearsal_plays_the_stills_and_the_whole_tour_and_writes_nothing(
    tmp_path: Path,
) -> None:
    pytest.importorskip("playwright.sync_api")
    if not _editor_cdn_answers():
        pytest.skip("the tour's editor scene needs the editor's CDN")
    done = _run(tmp_path, "--rehearse")
    if done.returncode != 0 and _script_module("showcase.storyboard").NO_EDITOR in done.stderr:
        # The CDN answered above and not the chat page since: a busy machine's
        # network changes (containers coming and going) abort the page's requests.
        pytest.skip("the editor's CDN stopped answering during the tour")
    assert done.returncode == 0, done.stderr
    tour, verdict = done.stdout.splitlines()
    assert re.fullmatch(r"tour: (\d+) of \1 scenes, \d+ frames, \d+\.\d s", tour)
    assert verdict == "rehearsed: the page reported no error"
    assert list((tmp_path / "cwd").iterdir()) == []
    assert not (tmp_path / "temp").resolve().joinpath("kiss-tmp", "sorcar-showcase").exists()


def test_the_first_scene_is_rendered_as_two_stills_a_gif_and_a_video(tmp_path: Path) -> None:
    """Without a folder the pictures go to ``sorcar-showcase`` in the agents' temp directory.

    The stills are print size, the GIF is the film's size at any
    ``--scale``, the video scales, and the film's frames are deleted.
    A scale of 1.01 makes frames 1293 pixels wide: the video, whose pixel
    format takes even sizes only, used to fail on them.
    """
    pytest.importorskip("playwright.sync_api")
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg is not installed")
    kiss_tmp = (tmp_path / "temp").resolve() / "kiss-tmp"
    out = kiss_tmp / "sorcar-showcase"
    done = _run(tmp_path, "--scenes", "1", "--scale", "1.01")
    assert done.returncode == 0, done.stderr
    assert sorted(path.name for path in out.iterdir()) == sorted(PICTURES)
    assert list(kiss_tmp.glob("showcase-frames-*")) == []
    *wrote, tour = done.stdout.splitlines()
    assert [line.split(" (")[0] for line in wrote] == [f"wrote {out / name}" for name in PICTURES]
    assert re.fullmatch(r"tour: 1 of \d+ scenes, \d+ frames, \d+\.\d s", tour)
    dark, light, gif, video = (out / name for name in PICTURES)
    for still in (dark, light):
        assert struct.unpack(">II", still.read_bytes()[16:24]) == (2880, 1800)
    assert _brightness(dark) + 60 < _brightness(light)
    header = gif.read_bytes()[:10]
    assert header[:6] == b"GIF89a"
    assert struct.unpack("<HH", header[6:]) == (1280, 800)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,width,height", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    )
    assert probe.stdout.strip() == "h264,1292,808"
    assert list((tmp_path / "cwd").iterdir()) == []


def test_it_refuses_what_it_cannot_do_before_it_photographs_anything(tmp_path: Path) -> None:
    """Without ``ffmpeg`` no picture is started; a scene count outside the tour is an error."""
    without_ffmpeg = tmp_path / "bin"
    without_ffmpeg.mkdir()
    out = tmp_path / "new" / "pictures"
    done = _run(tmp_path, str(out), path=str(without_ffmpeg))
    assert done.returncode == 2
    assert "error: ffmpeg is not installed" in done.stderr
    assert not out.exists()
    done = _run(tmp_path, "--rehearse", "--scenes", "0")
    assert done.returncode == 2
    assert "argument --scenes: invalid choice" in done.stderr


def test_what_a_page_reports_as_an_error_is_a_complaint() -> None:
    """A console error, a file that did not load and an uncaught exception are complaints.

    Each console complaint names the address it came from; other console
    output is not a complaint.
    """
    sync_api = pytest.importorskip("playwright.sync_api")
    show = _script_module("sorcar_showcase")
    complaints = show.Complaints()
    with sync_api.sync_playwright() as playwright:
        browser = _launch(playwright)
        context = browser.new_context()
        context.route("**/*", _serve_broken_page)
        complaints.watch(context)
        page = context.new_page()
        with (
            context.expect_event("weberror"),
            context.expect_console_message(_is_about_the_missing_picture),
        ):
            page.goto(BROKEN_URL)
        browser.close()
    missing, broken, uncaught = sorted(complaints.found)
    assert missing.startswith("console: Failed to load resource: ")
    assert missing.endswith(f"({MISSING_URL})")
    assert broken == f"console: broken ({BROKEN_URL})"
    assert uncaught == "uncaught: lost"


def test_the_media_server_answers_a_burst_of_simultaneous_requests() -> None:
    """Sixty connections made at once are all answered.

    The chat page asks for some forty files at once.  With five pending
    connections at most, the kernel reset the ones over that on a busy
    machine (macOS resets fifty of these sixty), and a render lost a
    script or a picture to ``net::ERR_CONNECTION_RESET``.
    """
    shots = _script_module("ui_theme_screenshots")
    server, base = shots.start_media_server()
    try:
        together = threading.Barrier(60)
        failures: list[str] = []
        threads = [
            threading.Thread(target=_fetch, args=(f"{base}/media/brand.json", together, failures))
            for _ in range(60)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        server.shutdown()
        server.server_close()
    assert failures == []


def test_a_wait_for_what_never_comes_ends_in_a_timeout() -> None:
    """``Film.settle`` gives up after its timeout and names what it waited for."""
    with (
        _rehearsal() as film,
        pytest.raises(TimeoutError, match="the chat page never reached: false"),
    ):
        film.settle("false", timeout_s=0.3)


def test_a_scene_whose_editor_never_comes_stops_and_says_why() -> None:
    """Without the editor's CDN the chat page shows a file plain: the scene says so, at once.

    The wait for the editor's coloured code would else last its whole
    timeout and name a selector, not the cause.
    """
    sync_api = pytest.importorskip("playwright.sync_api")
    shots = _script_module("ui_theme_screenshots")
    app_page = _script_module("showcase.app_page")
    stage = _script_module("showcase.stage")
    storyboard = _script_module("showcase.storyboard")
    layout = storyboard.FILM
    server, base = shots.start_media_server()
    try:
        with sync_api.sync_playwright() as playwright:
            browser = _launch(playwright)
            context = app_page.new_context(browser, layout.width, layout.height, 1)
            page, app = stage.open_stage(context, base, layout, "dark", 1, False)
            context.route("https://cdn.jsdelivr.net/**", lambda route: route.abort())
            film = stage.Film(page, app, layout, None)
            with pytest.raises(RuntimeError, match=re.escape(storyboard.NO_EDITOR)):
                storyboard.code(film)
            assert app.evaluate(storyboard.EDITOR_MISSING)
            assert not app.evaluate(storyboard.EDITOR_PAINTED)
            browser.close()
    finally:
        server.shutdown()
        server.server_close()


def test_the_share_button_saves_the_chat_on_show_as_a_page() -> None:
    """The fake daemon keeps the page that Share sends, and the chat links the file it names.

    The Share button, its two commands and their answers are the product's in every
    installation (``web_server.py: _handle_share_chat_tasks, _handle_share_chat``).
    """
    storyboard = _script_module("showcase.storyboard")
    world = _script_module("showcase.world")
    saved = f"reports/chat-{world.CHECKOUT_CHAT_ID[:8]}.html"
    with _rehearsal() as film:
        storyboard.fix(film)
        film.click(film.app.locator("#more-btn"))
        film.click(film.app.locator("#share-btn"))
        film.settle(f"!!document.querySelector('#output [data-path=\"{saved}\"]')")
        page = film.app.evaluate(
            "path => window.__daemon.files[path]", f"{world.STOREFRONT}/{saved}"
        )
    assert world.CHECKOUT_TASK in page


def test_the_page_of_a_release_gets_its_own_areas_and_shows_its_own_apps_alone() -> None:
    """In a process started as a release is (``KISS_SINGULARITY=0``) the page gets no private area.

    An installation with private features (``kiss.core.singularity``) adds the
    areas that show them; a release has neither those features nor their areas.
    Its Apps grid has a tile in the place of each app of those features, which
    opens nothing: the tour leaves these tiles out (``app_page.LEFT_OUT``).
    """
    pytest.importorskip("playwright.sync_api")
    done = subprocess.run(
        [sys.executable, "-c", ASK_THE_PAGE_FOR_ITS_AREAS_AND_TILES],
        env={**os.environ, "KISS_SINGULARITY": "0"},
        capture_output=True, text=True, timeout=300, check=False,
    )
    if "Chromium is not installed" in done.stderr:
        pytest.skip("Playwright's Chromium is not installed")
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [str(RELEASED_AREAS), str(RELEASED_TILES)]


@pytest.mark.skipif(not singularity.installed(), reason="a release has no private features")
def test_the_page_with_the_private_features_shows_their_apps_but_not_the_office() -> None:
    """Its Apps grid shows Terminal, Browser and the private apps' tiles, and no Office tile."""
    with _rehearsal() as film:
        shown = _shown_tiles(film)
    assert shown == PRIVATE_TILES
