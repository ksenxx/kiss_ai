# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The chat page of an installation without the private features.

A release has no ``singularity`` package, and a daemon started with
``KISS_SINGULARITY=0`` runs as a release does: it serves the web app's
media files as they are released, where a comment line stands for each
part of a private feature.  The page must be a whole program without
those parts.  The first test opens it in a browser: it loads without an
error, shows the composer and opens the Machines app of a machine with
one user, has the tiles of a release in its Apps section and no element
of a private panel, and asks the daemon for no file but the released
ones.  The free apps come first, by name; the ten tiles after them,
by name too, stand for features only the enterprise version has.
The second test presses each on a phone, where the side panel is a
card that fills the window: a notice over the card says that the
feature is of the enterprise version and where to ask, and the card
stays.

Not driven by a test: what is not counted as the page's error when a
network link of the machine comes or goes during the load (the
``NETWORK_CHANGED`` branches of ``note_console_error``,
``note_lost_request`` and ``forget_replaced_document``).  Only Chromium's
network stack ends a request that way, for a change of the host's own
interfaces; no abort code of Playwright produces it.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import (
    Browser,
    ConsoleMessage,
    Frame,
    Page,
    Request,
    Response,
    ViewportSize,
    sync_playwright,
)

from kiss.apps import media_names
from kiss.server.helpers import MEDIA_DIR
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.remote_daemon import RemoteDaemon, start_remote_daemon

# The daemon has answered the page: the name of its model stands where
# the page showed "loading..." until then (between two marks that keep
# the name in reading order, which are no part of it).
MODEL_NAMED = """
() => document.getElementById('model-name').textContent.replace(/\\u200e/g, '') !== 'loading...'
"""

# The Machines pane lists this machine.
MACHINES_LISTED = """
() => document.getElementById('meta-machines-pane').childElementCount > 0
"""

# What only an installation with the private features shows: the lists
# of the people and the groups, which wait in a template for its
# Meetings app, and the count of what is unread on that app's tile;
# the people who can sign in and the note for guests, the box of
# "Notifications" that is for the chats between users, what shares a
# chat, and the tile of an app that leaves the page for another view
# of the daemon.
PRIVATE_ELEMENTS = (
    "#meetings-side", "#meetings-unread", "#allowed-users",
    "#tunnel-guest-note", "#cfg-notify-show", "#share-notice", "#fg-sharing",
    ".fg-share-row", "[data-href]",
)

# The lists themselves, which that installation's page has in its
# document once its Meetings app shows them: a release has them nowhere,
# in no template and loose in no panel.
PRIVATE_LISTS = ("#meta-users-list", "#meta-groups-list")

# Those of the selectors given that match an element of the page.
PRESENT = "selectors => selectors.filter(selector => document.querySelector(selector))"

# The tiles of the Apps section of a release, in the grid's order (the
# free apps by the name under the icon, then those of the enterprise
# version by that name: Baby TV, Calendar, Chat, Connect, Documents,
# Drive, Meetings, Presentations, SDLC, Spreadsheets), each with the name
# it gives the feature of the enterprise version it stands for.
APP_TILES = [
    ["browser-btn", ""], ["connectors-app-btn", ""], ["explorer-app-btn", ""],
    ["extensions-app-btn", ""], ["machines-app-btn", ""], ["plugins-app-btn", ""],
    ["schedule-app-btn", ""], ["skills-app-btn", ""], ["source-control-app-btn", ""],
    ["spend-app-btn", ""], ["terminal-btn", ""],
    ["simpleapp-btn", "Baby TV"], ["calendar-btn", "KISS Calendar"],
    ["chat-btn", "KISS Chat"],
    ["connect-btn", "KISS Connect"], ["documents-btn", "KISS Documents"],
    ["drive-btn", "KISS Drive"], ["meetings-btn", "KISS Meetings"],
    ["presentations-btn", "KISS Presentations"], ["sdlc-btn", "SDLC"],
    ["spreadsheets-btn", "KISS Spreadsheets"],
]

# The seven of them that stand for the apps of KISS Office, which each
# says in ``data-suite``: tiles of the grid like the others, in its order.
OFFICE_TILES = [
    "calendar-btn", "chat-btn", "documents-btn", "drive-btn", "meetings-btn",
    "presentations-btn", "spreadsheets-btn",
]

# The window of a phone, where the side panel is a card that fills it.
PHONE: ViewportSize = {"width": 390, "height": 844}

# What the page shows after a press of such a tile: the one notice,
# once it has come in (its kind, its text, and whether it can be read:
# all of it in the window, with nothing over its middle), whether the
# side panel's card is still open under it, and the frames.
PRESSED = """
() => {
  const [notice] = document.querySelectorAll('.kiss-notification');
  notice.getAnimations().forEach(animation => animation.finish());
  const box = notice.getBoundingClientRect();
  const middle = document.elementFromPoint(
    box.left + box.width / 2, box.top + box.height / 2);
  return {
    notices: document.querySelectorAll('.kiss-notification').length,
    kind: notice.className,
    text: notice.querySelector('.kiss-notification-message').textContent,
    readable: box.left >= 0 && box.top >= 0 && box.right <= innerWidth &&
      box.bottom <= innerHeight && notice.contains(middle),
    card: document.getElementById('meta-panel').classList.contains('open'),
    frames: document.querySelectorAll('iframe').length,
  };
}
"""

# The settings of the Chats panel's Filter and group menu: of its rows,
# top to bottom, and of its submenus.
FILTER_SETTINGS = """
() => {
  const settings = selector => Array.from(
    document.querySelectorAll('#history-filter-menu ' + selector), el => el.dataset.fg);
  return {rows: settings('> .fg-row'), submenus: settings('.fg-submenu')};
}
"""

# The settings a release filters and groups the chats by.
RELEASED_SETTINGS = [
    "status", "favorites", "cron", "date", "sea", "tag", "machine", "workdir", "group",
]


# How Chromium ends every request it has under way when a network link of the machine
# comes or goes, as the links of other tests' containers do (``goto_retrying_network_change``).
NETWORK_CHANGED = "net::ERR_NETWORK_CHANGED"


def note_console_error(problems: list[str], message: ConsoleMessage) -> None:
    """Add to *problems* an error the page logged.

    Not the browser's own line for a request that a change of the
    machine's network ended: that is no error of the page.
    """
    if message.type == "error" and NETWORK_CHANGED not in message.text:
        problems.append(f"logged: {message.text}")


def note_lost_request(lost: list[str], request: Request) -> None:
    """Add to *lost* the address of a request that a change of the machine's network ended."""
    if NETWORK_CHANGED in str(request.failure):
        lost.append(request.url)


def forget_replaced_document(problems: list[str], lost: list[str], frame: Frame) -> None:
    """Drop the *problems* of a document that *lost* a request, once another replaced it.

    The page loads itself again when a file of its own did not arrive
    (``media/assetLoadGuard.js``).  What the document before threw for
    want of that file is the machine's doing, not the page's: the
    document on show is the one a test is about.
    """
    if frame.parent_frame is None and lost:
        problems.clear()
        lost.clear()


def note_page_error(problems: list[str], error: Exception) -> None:
    """Add to *problems* an error a script of the page threw."""
    problems.append(f"thrown: {error}")


def note_answer(answers: list[tuple[int, str]], response: Response) -> None:
    """Add to *answers* the status and the path of an answer to a request of the page."""
    answers.append((response.status, urlsplit(response.url).path))


def open_chat_page(
    browser: Browser, daemon: RemoteDaemon, viewport: ViewportSize | None = None,
) -> tuple[Page, list[str], list[tuple[int, str]]]:
    """Open *daemon*'s chat page in *browser* and wait until the daemon has answered it.

    Args:
        browser: The browser to open the page in.
        daemon: The daemon whose page it is.
        viewport: The size of the page's window; the browser's own when not given.

    Returns:
        The page, with the composer on show, the daemon's model named
        and this machine listed; the errors the page logged or threw
        (the list grows while the page lives); and the status and path
        of every answer to a request of the page.
    """
    page = browser.new_context(ignore_https_errors=True, viewport=viewport).new_page()
    problems: list[str] = []
    answers: list[tuple[int, str]] = []
    lost: list[str] = []
    page.on("console", partial(note_console_error, problems))
    page.on("pageerror", partial(note_page_error, problems))
    page.on("response", partial(note_answer, answers))
    page.on("requestfailed", partial(note_lost_request, lost))
    page.on("framenavigated", partial(forget_replaced_document, problems, lost))
    goto_retrying_network_change(page, daemon.url + "/")
    page.wait_for_selector("#task-input", state="visible", timeout=30000)
    page.wait_for_function(MODEL_NAMED, timeout=30000)
    page.wait_for_function(MACHINES_LISTED, timeout=30000)
    return page, problems, answers


@pytest.fixture
def browser() -> Iterator[Browser]:
    """A headless Chromium that takes a test daemon's own certificate."""
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch(
            headless=True, args=["--ignore-certificate-errors"],
        )
        yield chromium
        chromium.close()


@pytest.fixture
def released_daemon(tmp_path: Path) -> Iterator[RemoteDaemon]:
    """A daemon in its own process that runs as a release does."""
    home = tmp_path / "released-home"
    daemon = start_remote_daemon(home, env={"HOME": str(home), "KISS_SINGULARITY": "0"})
    yield daemon
    daemon.stop()


def test_the_page_without_the_private_features_is_whole(
    browser: Browser, released_daemon: RemoteDaemon,
) -> None:
    """The released page loads clean, serves its one user and holds no private part."""
    page, problems, answers = open_chat_page(browser, released_daemon)
    # Machines opens in the side panel, in the place of the Apps grid,
    # with this machine listed and no private user or group tabs
    # beside the list.
    page.click("#machines-app-btn")
    machines = page.locator("#meta-app-host #machines-app")
    machines.locator("#meta-machines-pane .machines-row[data-machine='']").wait_for()
    assert machines.locator(".kapp-title").inner_text() == "Machines"
    assert machines.get_by_role("tab").count() == 0
    assert page.evaluate(PRESENT, list(PRIVATE_ELEMENTS + PRIVATE_LISTS)) == []
    # The Apps section holds the apps of a release, a tile each: the
    # free ones, then the ten that stand for a feature of the
    # enterprise version.
    assert page.eval_on_selector_all(
        "#meta-launcher .launcher-tile",
        "tiles => tiles.map(tile => [tile.id, tile.dataset.enterprise || ''])",
    ) == APP_TILES
    assert page.eval_on_selector_all(
        "#meta-launcher > .launcher-tile[data-suite]",
        "tiles => tiles.map(tile => [tile.id, tile.dataset.suite])",
    ) == [[tile, "KISS Office"] for tile in OFFICE_TILES]
    # The Filter and group menu has the rows of a release, each with its submenu.
    assert page.evaluate(FILTER_SETTINGS) == {
        "rows": RELEASED_SETTINGS, "submenus": RELEASED_SETTINGS,
    }
    # No placeholder of the page's template is left for a private part to fill.
    assert re.findall(r"\{\{[A-Z_]+\}\}", page.content()) == []
    assert problems == []
    assert [answer for answer in answers if answer[0] >= 400] == []
    media = {path.removeprefix("/media/") for _, path in answers if path.startswith("/media/")}
    app_media = set(media_names("styles") + media_names("scripts"))
    assert {"main.js", "main.css"} | app_media <= media
    assert sorted(name for name in media - app_media if not (MEDIA_DIR / name).is_file()) == []


def test_a_tile_of_an_enterprise_feature_says_so_over_the_card_of_a_phone(
    browser: Browser, released_daemon: RemoteDaemon,
) -> None:
    """A press of each such tile shows the notice over the side panel's card and opens nothing."""
    page, problems, _ = open_chat_page(browser, released_daemon, PHONE)
    page.click("#meta-drawer-btn")
    page.wait_for_selector("#meta-panel.open")
    for tile, feature in APP_TILES:
        if not feature:
            continue
        page.click(f"#{tile}")
        assert page.evaluate(PRESSED) == {
            "notices": 1,
            "kind": "kiss-notification kiss-notification-info",
            "text": (
                f"{feature} is available in the enterprise version of KISS Sorcar. "
                "For details, contact kisssorcar@gmail.com."
            ),
            "readable": True, "card": True, "frames": 0,
        }, tile
        # The notice can cover the next row of the scrollable Apps grid.
        page.click(".kiss-notification-close")
        page.wait_for_selector(".kiss-notification", state="detached")
    assert problems == []
