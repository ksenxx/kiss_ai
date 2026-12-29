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

A take that ``retake`` throws away lost a request to a change of the
machine's network.  No abort code of Playwright or of the DevTools
protocol ends a request with ``net::ERR_NETWORK_CHANGED``, and a test that
changed the machine's links would cut the requests of every other test's
browser.  Chromium's own page of that error does: a navigation to it ends
so (``_cut_a_request``).  Not reachable is the moment of a real change:
where a take must be cut as its page closes, which only a listener sees, a
request that was cut so is reported once more
(``_complaints_cut_at_the_close``).
"""

from __future__ import annotations

import contextlib
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.core import singularity
from kiss.core.processes import run_process_group
from kiss.tests.conftest import source_pinned_env
from kiss.tests.scripts.render_harness import PROBE_TIMEOUT, rehearse, render, script_module

SCRIPT = "sorcar_showcase.py"
RENDER_TIMEOUT = 900
# The connections of the media server burst test, and how long all of them may take.
BURST = 60
BURST_SECONDS = 120
# Where the chat page loads its editor from (``main.js``).
EDITOR_CDN = "https://cdn.jsdelivr.net"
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
# Chromium's own page of the error that ends the requests which a change of the machine's
# network cut: a navigation to it ends with that error, and no network link has to change.
NETWORK_CHANGED_URL = "chrome://network-error/-21"
# The areas of the fake daemon that a release has data of.
RELEASED_AREAS = ["composer", "content", "history", "panels", "run"]
# The tiles of the Apps grid that the tour shows, in the grid's order.  The free apps come
# first, by the name under the icon (Browser, the apps of src/kiss/apps, Terminal): they are
# all that a release shows.  The page with the private features has the tiles of their apps
# after them, by name too (``simpleapp-btn`` is Baby TV; Calendar, Chat and Meetings are the
# apps of KISS Office that the page shows itself, Calendar and Chat as places of the
# Meetings app).
RELEASED_TILES = [
    "browser-btn", "connectors-app-btn", "explorer-app-btn", "extensions-app-btn",
    "machines-app-btn", "plugins-app-btn", "schedule-app-btn", "skills-app-btn",
    "source-control-app-btn", "spend-app-btn", "terminal-btn",
]
PRIVATE_TILES = [
    *RELEASED_TILES, "simpleapp-btn", "calendar-btn", "chat-btn", "connect-btn",
    "meetings-btn", "sdlc-btn",
]
# Prints the areas that the fake daemon behind the showcase's chat page has data of,
# then the tiles that the page's Apps grid shows.
ASK_THE_PAGE_FOR_ITS_AREAS_AND_TILES = (
    "from kiss.tests.scripts.test_sorcar_showcase import _rehearsal, _shown_tiles\n"
    "with _rehearsal() as film:\n"
    "    print(sorted(film.app.evaluate('() => Object.keys(window.__daemon.data)')))\n"
    "    print(_shown_tiles(film))\n"
)


# How long each endless animation of the chat page has played, by the animation's name.
ENDLESS_ANIMATIONS = (
    "() => document.getAnimations()"
    ".filter(animation => animation.effect.getComputedTiming().iterations === Infinity)"
    ".map(animation => [animation.animationName, animation.currentTime])"
)
# An element that lists one keyframe name twice, the first playing and the second held;
# and how long each of its two animations has played.
TWO_OF_A_NAME = """() => {
  const twins = document.body.appendChild(document.createElement('i'));
  twins.id = 'twins';
  twins.style.position = 'fixed';
  twins.style.animation = 'status-spin 1s linear infinite, status-spin 1s linear infinite';
  twins.style.animationPlayState = 'running, paused';
}"""
TWINS_PLAYED = (
    "() => document.getElementById('twins').getAnimations()"
    ".map(animation => animation.currentTime)"
)
# What the chat page shows of the long build once its scenes are over: Task Info's rows,
# the strip along the window's bottom edge, the count in the chart's caption, the tabs
# beside the chat, whether the chat still fills the window, and how many views on show
# wait for a machine's answer.
THE_BUILD_ON_SHOW = """() => {
  const text = selector => document.querySelector(selector).textContent;
  const chart = document.querySelector('#output .compact-timeline-img').src;
  return {
    time: text('#meta-time'),
    machine: text('#meta-machine'),
    folder: text('#meta-workdir'),
    // The strip sets a path between left-to-right marks.
    strip: [text('#chat-machine-wrap .strip-select-label'),
            text('#chat-workdir-wrap .strip-select-label').replace(/\\u200e/g, '')],
    chart: atob(chart.slice(chart.indexOf(',') + 1)).match(/\\d+ sub-agents/)[0],
    tabs: [...document.querySelectorAll('#content-tab-list .content-tab')]
      .map(tab => tab.textContent.trim()),
    filling: !!document.querySelector('.kiss-expanded'),
    waiting: [...document.querySelectorAll('.is-held')].filter(view => view.offsetParent).length,
  };
}"""


def _launch(playwright: Any) -> Any:
    """Launch Chromium, or skip the calling test where it is not installed."""
    try:
        return playwright.chromium.launch()
    except Exception as error:
        if "Executable doesn't exist" in str(error):
            pytest.skip("Playwright's Chromium is not installed")
        raise


def _open_stage(browser: Any, base: str, complaints: Any) -> Any:
    """Open the showcase's chat page on the tour's stage in *browser* and return a film of it.

    Chromium ends every request that waits for a connection with
    ``net::ERR_NETWORK_CHANGED`` when a network link of the machine comes or
    goes, as the links of other tests' containers do.  A load that loses a
    file that way is the machine's, not the page's: the stage is opened anew,
    as the script shoots a picture again (``retake``).
    """
    retake = script_module("sorcar_showcase").retake
    return retake(complaints, "the stage", _film_of_the_stage, browser, base)


def _film_of_the_stage(browser: Any, base: str, complaints: Any) -> Any:
    """One take of the tour's stage with the chat page on it: a film of it that rehearses.

    The film's browser context stays open.  ``retake`` closes it when the
    take fails or the network cut it, whenever that happened.
    """
    app_page = script_module("showcase.app_page")
    stage = script_module("showcase.stage")
    layout = script_module("showcase.storyboard").FILM
    context = app_page.new_context(browser, layout.width, layout.height, 1)
    complaints.watch(context)
    page, app = stage.open_stage(context, base, layout, "dark", 1, False)
    film = stage.Film(page, app, layout, None)
    # The page a Browser tab shows has a context of its own (``remote_browser.py``).
    film.watch = complaints.watch
    return film


@contextlib.contextmanager
def _studio() -> Iterator[tuple[Any, str]]:
    """Yield a browser and the base URL of a media server that has the showcase's pages.

    The calling test is skipped where Playwright or its Chromium is not installed.
    """
    sync_api = pytest.importorskip("playwright.sync_api")
    shots = script_module("ui_theme_screenshots")
    server, base = shots.start_media_server()
    try:
        with (
            sync_api.sync_playwright() as playwright,
            contextlib.closing(_launch(playwright)) as browser,
        ):
            yield browser, base
    finally:
        server.shutdown()
        server.server_close()


@contextlib.contextmanager
def _rehearsal(*, without_editor_cdn: bool = False) -> Iterator[Any]:
    """Open the showcase's chat page on the tour's stage and yield a film of it that rehearses.

    The page must not report an error while the calling test drives it.  The
    test is skipped where Playwright or its Chromium is not installed.
    *without_editor_cdn* fails every request to the editor's CDN once the
    page is open; the console errors of those requests are then expected.
    """
    with _studio() as (browser, base):
        complaints = script_module("sorcar_showcase").Complaints()
        film = _open_stage(browser, base, complaints)
        if without_editor_cdn:
            film.page.context.route(f"{EDITOR_CDN}/**", _abort)
        yield film
    if without_editor_cdn:
        complaints.found = [found for found in complaints.found if EDITOR_CDN not in found]
    assert complaints.found == []


def _abort(route: Any) -> None:
    """Fail the request of *route* as a network outage does."""
    route.abort()


def _shown_tiles(film: Any) -> list[str]:
    """Return the ids of the visible tiles of the Apps grid of *film*'s chat page, in its order."""
    grid = script_module("showcase.storyboard").show_view(film, "launcher")
    return [tile.get_attribute("id") for tile in grid.locator(".launcher-tile:visible").all()]


def _brightness(picture: Path) -> int:
    """Return the mean brightness (0 to 255) of *picture*, as ``ffmpeg`` measures it."""
    gray = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(picture), "-vf", "scale=1:1", "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True, check=True, timeout=PROBE_TIMEOUT,
    ).stdout
    return gray[0]


def _fetch(url: str, together: threading.Barrier, outcomes: list[object]) -> None:
    """Read *url* whole at the moment every thread of *together* is ready.

    Notes the body read, or whatever stopped it (a broken barrier, a reset,
    a truncated body), for the test thread to assert on.
    """
    try:
        together.wait()
        with urllib.request.urlopen(url, timeout=30) as answer:
            outcomes.append(answer.read())
    except Exception as error:  # noqa: BLE001 - every failure must reach the test's assertion
        outcomes.append(error)


def _serve_broken_page(route: Any) -> None:
    """Answer ``BROKEN_URL`` with the broken page and everything else with a 404."""
    if route.request.url == BROKEN_URL:
        route.fulfill(content_type="text/html", body=BROKEN_PAGE)
    else:
        route.fulfill(status=404)


def _serve_broken_page_and_reset_the_rest(route: Any) -> None:
    """Answer ``BROKEN_URL`` with the broken page and reset the connection of everything else."""
    if route.request.url == BROKEN_URL:
        route.fulfill(content_type="text/html", body=BROKEN_PAGE)
    else:
        route.abort("connectionreset")


def _take_of_the_broken_page(browser: Any, takes: list[str], outcome: str, complaints: Any) -> str:
    """One take of the broken page, whose picture's connection is reset; ``fails`` raises.

    Notes itself in *takes*, and returns *outcome* once the page reported everything.
    """
    takes.append(outcome)
    context = browser.new_context()
    try:
        context.route("**/*", _serve_broken_page_and_reset_the_rest)
        complaints.watch(context)
        page = context.new_page()
        with (
            context.expect_event("weberror"),
            context.expect_event("requestfailed"),
            context.expect_console_message(_is_about_the_missing_picture),
        ):
            page.goto(BROKEN_URL)
    finally:
        context.close()
    if outcome == "fails":
        raise RuntimeError("the take failed")
    return outcome


def _is_about_the_missing_picture(message: Any) -> bool:
    """Whether a console message comes from ``MISSING_URL``."""
    return bool(message.location["url"] == MISSING_URL)


def _cut_a_request(context: Any) -> Any:
    """Have Chromium end a request of *context* with ``net::ERR_NETWORK_CHANGED``; return it.

    The request is the navigation of a new page to ``NETWORK_CHANGED_URL``.
    """
    page = context.new_page()
    with (
        context.expect_event("requestfailed") as failed,
        pytest.raises(Exception, match="net::ERR_NETWORK_CHANGED"),
    ):
        page.goto(NETWORK_CHANGED_URL)
    page.close()
    return failed.value


def _complaints_cut_at_the_close(request: Any) -> Any:
    """Return complaints under whose takes the network changes as each of their pages closes.

    They stand in for the machine's network at a moment that no test can make
    it change at: *request*, which Chromium ended with
    ``net::ERR_NETWORK_CHANGED``, is reported once more as every context they
    watch closes, after the take's last look at its page.
    """
    show = script_module("sorcar_showcase")

    class CutAtTheClose(show.Complaints):  # type: ignore[misc, name-defined]
        """Complaints that get the cut request again as a context they watch closes."""

        def __init__(self, request: Any) -> None:
            """Start with nothing reported."""
            super().__init__()
            self.request = request

        def watch(self, context: Any) -> None:
            """Watch *context*, and its end."""
            super().watch(context)
            context.on("close", self.cut_again)

        def cut_again(self, context: Any) -> None:
            """Report the cut request, as Chromium did."""
            self.failed(self.request)

    return CutAtTheClose(request)


def _film_that_fails_with_a_page_on_show(
    browser: Any, base: str, films: list[Any], complaints: Any
) -> Any:
    """One take of a film that shows a page in a Browser tab and puts it away again.

    The first take fails with the page on show: the network cuts a navigation
    of that page, which ends with ``net::ERR_NETWORK_CHANGED``.  Notes its
    film in *films*.
    """
    film = _film_of_the_stage(browser, base, complaints)
    films.append(film)
    page = script_module("showcase.remote_browser").RemotePage(film, "admin", 1)
    if len(films) == 1:
        page.page.goto(NETWORK_CHANGED_URL)
    page.hide()
    return film


def _film_that_the_network_cut_once_made(
    browser: Any, base: str, films: list[Any], complaints: Any
) -> Any:
    """One take of the stage's film; the network cuts a request of the first one once it is made.

    Notes its film in *films*.
    """
    film = _film_of_the_stage(browser, base, complaints)
    films.append(film)
    if len(films) == 1:
        _cut_a_request(film.page.context)
    return film


def _thrown_away(what: str, then: str) -> str:
    """A pattern of the line stderr gets about a take of *what* that the network cut.

    The number of requests is left open: a real change of the machine's
    network, as the containers of other tests bring about, adds to it.
    """
    return (
        rf"{what}: the network of this machine changed under the take"
        rf" \(net::ERR_NETWORK_CHANGED, requests it ended: \d+\): {then}\n"
    )


def test_the_rehearsal_plays_the_stills_and_the_whole_tour_and_writes_nothing(
    tmp_path: Path,
) -> None:
    done = rehearse(tmp_path, SCRIPT, RENDER_TIMEOUT)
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
    done = render(tmp_path, SCRIPT, "--scenes", "1", "--scale", "1.01", timeout=RENDER_TIMEOUT)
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
        capture_output=True, text=True, check=True, timeout=PROBE_TIMEOUT,
    )
    assert probe.stdout.strip() == "h264,1292,808"
    assert list((tmp_path / "cwd").iterdir()) == []


def test_it_refuses_what_it_cannot_do_before_it_photographs_anything(tmp_path: Path) -> None:
    """Without ``ffmpeg`` no picture is started; a scene count outside the tour is an error."""
    without_ffmpeg = tmp_path / "bin"
    without_ffmpeg.mkdir()
    out = tmp_path / "new" / "pictures"
    done = render(tmp_path, SCRIPT, str(out), timeout=RENDER_TIMEOUT, path=str(without_ffmpeg))
    assert done.returncode == 2
    assert "error: ffmpeg is not installed" in done.stderr
    assert not out.exists()
    done = render(tmp_path, SCRIPT, "--rehearse", "--scenes", "0", timeout=RENDER_TIMEOUT)
    assert done.returncode == 2
    assert "argument --scenes: invalid choice" in done.stderr


def test_what_a_page_reports_as_an_error_is_a_complaint() -> None:
    """A console error, a file that did not load and an uncaught exception are complaints.

    Each console complaint names the address it came from; other console
    output is not a complaint.
    """
    sync_api = pytest.importorskip("playwright.sync_api")
    show = script_module("sorcar_showcase")
    complaints = show.Complaints()
    with (
        sync_api.sync_playwright() as playwright,
        contextlib.closing(_launch(playwright)) as browser,
    ):
        context = browser.new_context()
        context.route("**/*", _serve_broken_page)
        complaints.watch(context)
        page = context.new_page()
        with (
            context.expect_event("weberror"),
            context.expect_console_message(_is_about_the_missing_picture),
        ):
            page.goto(BROKEN_URL)
    missing, broken, uncaught = sorted(complaints.found)
    assert missing.startswith("console: Failed to load resource: ")
    assert missing.endswith(f"({MISSING_URL})")
    assert broken == f"console: broken ({BROKEN_URL})"
    assert uncaught == "uncaught: lost"


def test_a_take_that_the_network_did_not_cut_is_final(capsys: pytest.CaptureFixture[str]) -> None:
    """A picture is shot once when none of its requests ended with ``net::ERR_NETWORK_CHANGED``.

    The page of these takes loses its picture to a reset connection, logs an
    error and throws: all three stay complaints, the take that raises is not
    shot again, and stderr gets no line about a new take.
    """
    sync_api = pytest.importorskip("playwright.sync_api")
    show = script_module("sorcar_showcase")
    complaints = show.Complaints()
    takes: list[str] = []
    with (
        sync_api.sync_playwright() as playwright,
        contextlib.closing(_launch(playwright)) as browser,
    ):
        shot = show.retake(complaints, "the page", _take_of_the_broken_page, browser, takes, "shot")
        with pytest.raises(RuntimeError, match="the take failed"):
            show.retake(complaints, "the page", _take_of_the_broken_page, browser, takes, "fails")
    assert shot == "shot"
    assert takes == ["shot", "fails"]
    assert complaints.cut == []
    reset = f"console: Failed to load resource: net::ERR_CONNECTION_RESET ({MISSING_URL})"
    assert sorted(complaints.found) == sorted(
        [reset, f"console: broken ({BROKEN_URL})", "uncaught: lost"] * 2
    )
    assert capsys.readouterr().err == ""


def test_a_still_that_the_network_cut_as_its_page_closed_is_not_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A still whose take is thrown away is neither written nor reported as written.

    The network cuts every take here as its page closes, when the picture is
    taken.  The script used to write the file and print its line before the
    page closed: five takes that it gave up on left a picture and five lines.
    """
    path = tmp_path / "still.png"
    with _studio() as (browser, base):
        show = script_module("sorcar_showcase")
        with contextlib.closing(browser.new_context()) as scratch:
            complaints = _complaints_cut_at_the_close(_cut_a_request(scratch))
        with pytest.raises(show.NetworkChangeError):
            show.retake(complaints, "the still", show.shoot_still, browser, base, "dark", path)
        assert browser.contexts == []
    assert not path.exists()
    said = capsys.readouterr()
    assert said.out == ""
    again = _thrown_away("the still", "shooting it again")
    gave_up = _thrown_away("the still", f"giving up after {show.TAKES} takes")
    assert re.fullmatch(f"({again}){{{show.TAKES - 1}}}{gave_up}", said.err)


@pytest.mark.parametrize(
    "take", [_film_that_fails_with_a_page_on_show, _film_that_the_network_cut_once_made]
)
def test_a_take_that_is_thrown_away_leaves_no_page_open(
    take: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """``retake`` closes the browser contexts that a take it throws away left open.

    A take that fails with a page on show in a Browser tab leaves that page's
    context open, and a take that hands back its film the film's.  Such a page
    went on reporting: its errors were taken for the next take's.  Afterwards
    the film that is kept has the only context.  A real change of the
    machine's network under a later take costs one more take, no more.
    """
    films: list[Any] = []
    with _studio() as (browser, base):
        show = script_module("sorcar_showcase")
        complaints = show.Complaints()
        kept = show.retake(complaints, "the film", take, browser, base, films)
        assert browser.contexts == [kept.page.context]
    assert len(films) > 1 and films[-1] is kept
    assert complaints.found == []
    assert complaints.cut == []
    again = _thrown_away("the film", "shooting it again")
    assert re.fullmatch(f"({again})+", capsys.readouterr().err)


def test_the_media_server_answers_a_burst_of_simultaneous_requests() -> None:
    """Sixty connections made at once are all answered, each with the whole file.

    The chat page asks for some forty files at once.  With five pending
    connections at most, the kernel reset the ones over that on a busy
    machine (macOS resets fifty of these sixty), and a render lost a
    script or a picture to ``net::ERR_CONNECTION_RESET``.
    """
    shots = script_module("ui_theme_screenshots")
    server, base = shots.start_media_server()
    together = threading.Barrier(BURST, timeout=BURST_SECONDS)
    outcomes: list[object] = []
    threads: list[threading.Thread] = []
    try:
        for _ in range(BURST):
            thread = threading.Thread(
                target=_fetch, args=(f"{base}/media/brand.json", together, outcomes), daemon=True
            )
            thread.start()
            threads.append(thread)
    finally:
        if len(threads) < BURST:
            together.abort()  # the clients started wait for no one else
        deadline = time.monotonic() + BURST_SECONDS
        for thread in threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        server.shutdown()
        server.server_close()
    assert not [thread for thread in threads if thread.is_alive()]
    assert outcomes == [shots.media_bytes("brand.json")] * BURST


def test_a_wait_for_what_never_comes_ends_in_a_timeout() -> None:
    """``Film.settle`` gives up after its timeout and names what it waited for."""
    with (
        _rehearsal() as film,
        pytest.raises(TimeoutError, match="the chat page never reached: false"),
    ):
        film.settle("false", timeout_s=0.3)


def test_the_film_moves_a_running_animation_and_leaves_a_paused_one_where_it_is() -> None:
    """A hold moves a spinner on by its film time; the backdrop the page holds paused stays.

    The product lets the backdrop drift only while a task runs.  The film
    used to move every endless animation with its clock, so the backdrop
    drifted through the whole tour and every frame of the GIF differed
    from the one before it.  The tour holds the backdrop also while a
    task runs (``storyboard.NO_DRIFT``).  Of a name that an element
    lists twice, each animation has the play state of its own place.
    """
    storyboard = script_module("showcase.storyboard")
    with _rehearsal() as film:
        # From its first frame on the film holds the animations at its own time.
        film.hold(100)
        before = dict(film.app.evaluate(ENDLESS_ANIMATIONS))
        film.hold(500)
        after = dict(film.app.evaluate(ENDLESS_ANIMATIONS))
        # The tour's third scene sends a task.
        storyboard.play(film, 3)
        running = film.app.evaluate("() => document.body.classList.contains('task-running')")
        sent = dict(film.app.evaluate(ENDLESS_ANIMATIONS))
        film.hold(500)
        later = dict(film.app.evaluate(ENDLESS_ANIMATIONS))
        film.app.evaluate(TWO_OF_A_NAME)
        film.hold(100)
        twins = film.app.evaluate(TWINS_PLAYED)
        film.hold(500)
        twins_later = film.app.evaluate(TWINS_PLAYED)
    assert twins_later == [twins[0] + 500, twins[1]]
    assert after["status-spin"] == before["status-spin"] + 500
    assert after["aurora-drift"] == before["aurora-drift"]
    assert running
    assert later["aurora-drift"] == sent["aurora-drift"]


def test_the_wheel_scrolls_the_chat_frame_by_frame_and_gives_up_at_its_end() -> None:
    """``Film.scroll`` photographs each frame once the chat has followed the wheel's turn.

    A chat with less left to scroll than the wheel is turned never gets
    there: the scroll gives up after ``SCROLL_TIMEOUT_S`` and says so.
    """
    storyboard = script_module("showcase.storyboard")
    with _rehearsal() as film:
        # A chat taller than its pane, turned back to its top.
        storyboard.fix(film)
        pane = film.app.locator("#output")
        pane.evaluate("pane => { pane.scrollTop = 0; }")
        film.point(pane)
        frames = film.frames
        film.scroll(pane, 150, 250)
        assert pane.evaluate("pane => pane.scrollTop") == 150
        assert film.frames == frames + 5
        film.scroll(pane, -150, 50)
        assert pane.evaluate("pane => pane.scrollTop") == 0
        with pytest.raises(TimeoutError, match="the wheel did not scroll .* by 9000 pixels"):
            film.scroll(pane, 9000, 50)


def test_the_long_build_is_sent_to_a_machine_and_ends_with_its_days_on_record() -> None:
    """The two scenes of the build that one prompt starts: what the chat page shows after them.

    The prompt is sent to a registered machine: the page is told so, as the
    real daemon tells it, and names that machine and its folder; the views
    beside the chat get that machine's answers and none is left waiting.
    The film cuts through the build's days, so Task Info tells the run's own
    time to the minute, and the chart counts the sub-agents that the caption
    and the task's result name.  The page the task served is put away and
    the chat is back beside its panels for the next scene.
    """
    stage = script_module("showcase.stage")
    storyboard = script_module("showcase.storyboard")
    world = script_module("showcase.world")
    data_build = script_module("showcase.data_build")
    count = f"{len(data_build.AGENTS)} sub-agents"
    scene = next(scene for scene in storyboard.TOUR if scene.play is storyboard.shipped)
    with _rehearsal() as film:
        storyboard.build(film)
        caption = film.sub
        storyboard.shipped(film)
        shown = film.app.evaluate(THE_BUILD_ON_SHOW)
        camera = film.camera
    assert shown == {
        "time": "4d 20h 12m",
        "machine": world.BUILD_MACHINE,
        "folder": world.LINUX_STOREFRONT,
        "strip": [world.BUILD_MACHINE, world.LINUX_STOREFRONT],
        "chart": count,
        "tabs": [],
        "filling": False,
        "waiting": 0,
    }
    assert count in scene.sub and count in data_build.RESULT
    assert caption == storyboard.BUILT_LINE
    assert f"{data_build.DAYS} days {data_build.HOURS} hours" in caption
    assert camera == stage.home(storyboard.FILM)


def test_a_sub_agent_of_a_task_on_a_machine_has_its_tab_on_that_machine_too() -> None:
    """Half a day into the long build, the tab of a sub-agent at work is the build machine's.

    The real daemon tells the page that a sub-agent's tab is bound to the
    machine of its task before it replays the sub-agent's transcript; the
    strip along the window's bottom edge then names that machine for the
    tab, as it does for the task's own.
    """
    storyboard = script_module("showcase.storyboard")
    world = script_module("showcase.world")
    with _rehearsal() as film:
        app = film.app
        storyboard.pick_machine(film, world.BUILD_MACHINE)
        film.click(app.locator("#task-input"))
        film.type(world.ADMIN_TASK, len(world.ADMIN_TASK))
        film.click(app.locator("#send-btn"))
        storyboard.look(film, storyboard.FIRST_LOOK)
        film.hold(300)
        film.click(app.locator("#tab-bar .chat-tab.subagent-tab").first)
        film.hold(300)
        strip = app.locator("#chat-machine-wrap .strip-select-label").inner_text()
    assert strip == world.BUILD_MACHINE


def test_the_long_builds_spending_and_reports_follow_its_schedule() -> None:
    """What the build's script says of itself while it is played: its spending and its reports.

    The task's totals are never behind what the sub-agents that have
    reported so far spent, and stay within those of its result.  A
    progress report tells the stage the schedule is in at its hour:
    planning before the first sub-agent, then the sub-agents at work by
    then, and after the last of them the suite, the merge, the suite on
    the merged branch and the pull request, none of them before its time.
    """
    data_build = script_module("showcase.data_build")
    data_run = script_module("showcase.data_run")
    world = script_module("showcase.world")
    script = data_run.build()["scripts"][world.ADMIN_TASK]
    steps = script["steps"]
    reported, usage, behind = [0, 0.0, 0], [0, 0.0, 0], []
    for step in steps:
        for event in step["events"]:
            if step["tab"] != "main" and event["type"] == "result":
                spent = (event["total_tokens"], event["cost_usd"], event["step_count"])
                reported = [had + more for had, more in zip(reported, spent, strict=True)]
            elif step["tab"] == "main" and event["type"] == "usage_info":
                usage = [event["total_tokens"], event["cost_usd"], event["total_steps"]]
                if any(own < theirs - 1e-6 for own, theirs in zip(usage, reported, strict=True)):
                    behind.append(step["at"])
    assert behind == []
    totals = (data_build.TOKENS, data_build.COST, data_build.STEPS)
    assert all(own <= total for own, total in zip(usage, totals, strict=True))
    reports = [(steps[report["fromStep"] + 1], report["content"]) for report in script["updates"]]
    merged = max(step["at"] for step in steps if step["phase"] == "merge")
    assert "Planning" in data_build.progress(0)
    assert "1 sub-agent at work" in reports[0][1]
    assert not [content for step, content in reports if step["at"] < merged and "merged" in content]
    assert "merged branch" in reports[-1][1] and "pull request" in reports[-1][1]


def test_the_page_of_a_machines_browser_follows_its_tab_and_goes_with_it() -> None:
    """The page that a task on a registered machine shows, in the Browser tab it opens.

    The tab names the page and the machine whose browser has it.  The page
    is as large as the tab's screen, also once the tab's pane fills the
    window; a click on its picture reaches it; and when the task puts the
    page away the tab closes.
    """
    remote_browser = script_module("showcase.remote_browser")
    storyboard = script_module("showcase.storyboard")
    world = script_module("showcase.world")
    data_build = script_module("showcase.data_build")
    tabs = "#content-tab-list .content-tab"
    with _rehearsal() as film:
        app = film.app
        storyboard.pick_machine(film, world.BUILD_MACHINE)
        admin = remote_browser.RemotePage(film, "admin", 1, world.BUILD_MACHINE)
        admin.page.evaluate("areas => window.admin.show(areas)", data_build.built(48))
        film.hold(200)
        title = app.locator(tabs).inner_text()
        beside_chat = admin.page.viewport_size
        film.click(app.locator("#content-tab-bar .kiss-expand-btn"))
        film.settle(f"{remote_browser.VIEWPORT}.width !== {beside_chat['width']}")
        film.hold(200)
        screen = app.evaluate(f"() => {remote_browser.VIEWPORT}")
        filling = admin.page.viewport_size
        admin.click('nav [data-area="orders"]')
        film.hold(200)
        heading = admin.page.locator("main h1").inner_text()
        admin.hide()
        film.hold(200)
        left = app.locator(tabs).count()
    assert "Storefront Admin" in title and world.BUILD_MACHINE in title
    assert filling == {"width": screen["width"], "height": screen["height"]}
    assert filling["width"] > beside_chat["width"]
    assert heading.startswith("Orders")
    assert left == 0


def test_a_scene_whose_editor_never_comes_stops_and_says_why() -> None:
    """Without the editor's CDN the chat page shows a file plain: the scene says so, at once.

    The wait for the editor's coloured code would else last its whole
    timeout and name a selector, not the cause.
    """
    storyboard = script_module("showcase.storyboard")
    with _rehearsal(without_editor_cdn=True) as film:
        with pytest.raises(RuntimeError, match=re.escape(storyboard.NO_EDITOR)):
            storyboard.code(film)
        assert film.app.evaluate(storyboard.EDITOR_MISSING)
        assert not film.app.evaluate(storyboard.EDITOR_PAINTED)


def test_the_share_button_saves_the_chat_on_show_as_a_page() -> None:
    """The fake daemon keeps the page that Share sends, and the chat links the file it names.

    The Share button, its two commands and their answers are the product's in every
    installation (``web_server.py: _handle_share_chat_tasks, _handle_share_chat``).
    """
    storyboard = script_module("showcase.storyboard")
    world = script_module("showcase.world")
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
    done = run_process_group(
        [sys.executable, "-c", ASK_THE_PAGE_FOR_ITS_AREAS_AND_TILES],
        300,
        env=source_pinned_env(KISS_SINGULARITY="0"),
    )
    if "Chromium is not installed" in done.stderr:
        pytest.skip("Playwright's Chromium is not installed")
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [str(RELEASED_AREAS), str(RELEASED_TILES)]


@pytest.mark.skipif(not singularity.installed(), reason="a release has no private features")
def test_the_page_with_the_private_features_shows_their_apps_but_not_the_office() -> None:
    """Its Apps grid shows the free apps, then the private apps' tiles, none of KISS Office's.

    Of the seven apps of KISS Office the three that the page shows itself stay,
    each where its name puts it; the four that KISS Office's own page shows
    are left out, and the search finds none of them.
    """
    with _rehearsal() as film:
        shown = _shown_tiles(film)
        # What the search leaves on show, and what the line under its box says: a tile
        # that is left out is never found, and "office" asks for the apps of that suite.
        app, found = film.app, {}
        for query in ("Documents", "Drive", "no such app", "Calendar", "office", ""):
            app.locator("#meta-launcher-query").fill(query)
            found[query] = (
                [
                    tile.get_attribute("id")
                    for tile in app.locator("#meta-launcher .launcher-tile:visible").all()
                ],
                app.locator("#meta-launcher-status").text_content(),
            )
    assert shown == PRIVATE_TILES
    nothing: tuple[list[str], str] = ([], "No apps found")
    assert found == {
        "Documents": nothing, "Drive": nothing, "no such app": nothing,
        "Calendar": (["calendar-btn"], ""),
        "office": (["calendar-btn", "chat-btn", "meetings-btn"], ""),
        "": (PRIVATE_TILES, ""),
    }


def test_the_offsite_task_counts_every_step_its_sub_agents_spent() -> None:
    """The offsite task's totals, live and stored, are its own steps' plus its sub-agents' ends.

    A sub-agent's last step is reported only by its ``result``; the task's
    totals take it in as the product charges a sub-task's spend to its parent.
    """
    data_run = script_module("showcase.data_run")
    world = script_module("showcase.world")
    tokens = sum(step[0] for step in data_run.MAIN_STEPS)
    cost = sum(step[1] for step in data_run.MAIN_STEPS)
    steps = len(data_run.MAIN_STEPS)
    for usage in data_run.SUBAGENT_USAGE.values():
        tokens, cost, steps = tokens + usage[-1][0], cost + usage[-1][1], steps + len(usage)
    expected = {"tokens": tokens, "cost": round(cost, 4), "steps": steps}
    data = data_run.build()
    ended = data["live"]["listing"]["ended"]
    assert {key: ended[key] for key in expected} == expected
    assert data["stored"][str(world.OFFSITE_TASK_ID)]["usage"] == expected
    result = next(e for step in data["live"]["steps"] if step["tab"] == "main"
                  for e in step["events"] if e["type"] == "result")
    assert (result["total_tokens"], result["cost_usd"], result["step_count"]) == (
        tokens, round(cost, 4), steps)
