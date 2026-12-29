# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the browser fixture imported from
#   kiss.tests.webapp.remote_static_page is used by param name)
"""Browser tests for the Apps and Recommendations sidebar and the apps it opens.

Chromium drives a RemoteAccessServer backed by a real repository for the
sidebar's geometry, persistence and app lifecycles. The message-driven
checks below serve the released page over HTTP, record its outgoing posts
and deliver reports for Task Info, Recommendations and the individual apps.
"""

from __future__ import annotations

import datetime
import functools
import io
import json
import math
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from PIL import Image
from playwright.sync_api import Browser, FloatRect, Locator, Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from kiss.agents.seas.recommendations.recommendations_sea import recommendations_file
from kiss.agents.sorcar.task_metadata import ALL_TAGS
from kiss.agents.third_party_agents import auth_status
from kiss.apps import media_folders
from kiss.core.utils import unlink_waiting_for_holders
from kiss.server.web_server import MEDIA_DIR
from kiss.tests.conftest import (
    goto_retrying_network_change,
    mark_version_seen,
    reload_retrying_network_change,
    source_pinned_env,
    wait_two_frames,
)
from kiss.tests.server.test_explorer_scm_commands import ExplorerHarness
from kiss.tests.webapp.remote_static_page import browser  # noqa: F401
from kiss.tests.webapp.remote_static_page import serve_directory as _serve

# main.js only reveals #app once the websocket handshake succeeds,
# which never happens against a static server; an !important rule
# beats the inline re-hiding (see test_remote_desktop_layout.py).
# The rule names the display the stylesheet gives #app: a column,
# and on the desktop page the grid of panes (remote-codex.css), in
# which the side panel is a column of its own.
_PREPARE_JS = """
() => {
  const style = document.createElement('style');
  style.textContent = `
    #app { display: flex !important; }
    @media (width >= 900px) {
      body.remote-chat.remote-desktop #app { display: grid !important; }
    }
    #kiss-server-loading { display: none !important; }
    #auth-modal { display: none !important; }
  `;
  document.head.appendChild(style);
}
"""

# Runs before any page script: records every message main.js posts
# through the remote shim's acquireTransport() in window.__posted.
_RECORD_POSTS_JS = """
(() => {
  window.__posted = [];
  let real;
  Object.defineProperty(window, 'acquireTransport', {
    configurable: true,
    get() {
      if (!real) return undefined;
      return function () {
        const api = real();
        const post = api.postMessage;
        api.postMessage = msg => { window.__posted.push(msg); return post.call(api, msg); };
        return api;
      };
    },
    set(fn) { real = fn; },
  });
})();
"""

# Runs before any page script, so its listener hears a message before
# main.js's does: while window.__daemonHeldUp is set (see
# _hold_the_daemon_up), a report that the daemon is down goes no further.
_HOLD_DAEMON_UP_JS = """
window.addEventListener('message', ev => {
  const data = ev.data;
  if (window.__daemonHeldUp && data && data.type === 'daemonStatus' && !data.connected)
    ev.stopImmediatePropagation();
}, true);
"""

# A report long enough to overflow any window used below.
_LONG_REPORT = "".join(
    f"<p>Step {i}: read the data, ran the baseline and recorded the metrics.</p>" for i in range(80)
)

# The machines this daemon lists: this one and so many registered ones
# that their rows overflow any panel used below.
_MANY_MACHINES: dict[str, object] = {
    "type": "machines", "checkedAt": 1,
    "machines": [{"name": "this-machine", "local": True, "status": "reachable"}] + [
        {"name": f"build-{i}", "address": f"ksen@build-{i}.example", "status": "reachable"}
        for i in range(40)
    ],
}


# Where the strip along the side panel's bottom (#meta-footer: the
# button that reloads the app, the appearance and text size buttons)
# stands: `last` says whether it is the last item of the panel's
# column, `over` how far under the lowest of the items before it its
# top edge is, and `under` how far over the panel's bottom edge its
# bottom edge.  The items before it are the sections' top rows, bodies
# and separators: a section is `display: contents`.
_STRIP_PLACE_JS = """function stripPlace() {
  const bottom = item => {
    if (getComputedStyle(item).display === 'contents')
      return Math.max(-Infinity, ...Array.from(item.children, bottom));
    const box = item.getBoundingClientRect();
    return box.width || box.height ? box.bottom : -Infinity;
  };
  const panel = document.getElementById('meta-panel');
  const strip = document.getElementById('meta-footer');
  const box = strip.getBoundingClientRect();
  const before = Array.from(panel.children).filter(item => item !== strip);
  return {
    last: panel.lastElementChild === strip,
    over: box.top - Math.max(...before.map(bottom)),
    under: panel.getBoundingClientRect().bottom - box.bottom,
  };
}"""

# The top of the side panel: its first section and that section's
# first row, what the row shows, how many header bars and fold toggles
# the section has, how far under the panel's top padding the row
# starts (`gap`), what the panel shows that starts above the row, how
# far short of the row's right edge the last thing it shows ends
# (`room`), and the box of the drawer's close button where the panel
# has one, with whether it stands in the row's line and how far right
# of what the row shows it starts.
_PANEL_TOP_JS = """() => {
  const panel = document.getElementById('meta-panel');
  const section = panel.querySelector(':scope > .meta-section');
  const row = section.firstElementChild;
  const shown = el =>
    el.getClientRects().length > 0 && getComputedStyle(el).visibility === 'visible';
  const line = row.getBoundingClientRect();
  const held = Array.from(row.children).filter(shown);
  const ends = Math.max(...held.map(el => el.getBoundingClientRect().right));
  const close = document.getElementById('meta-close');
  const button = close.getBoundingClientRect();
  return {
    section: section.id,
    row: row.className,
    holds: held.map(el => el.id || el.classList[0]),
    bars: section.querySelectorAll('.meta-section-hdr, .meta-section-toggle').length,
    gap: line.top - panel.getBoundingClientRect().top - panel.clientTop
      - parseFloat(getComputedStyle(panel).paddingTop),
    above: Array.from(panel.querySelectorAll('*'))
      .filter(el => shown(el) && el.getBoundingClientRect().top < line.top - 0.5)
      .map(el => el.id || el.className),
    room: line.right - ends,
    close: shown(close) ? {
      inLine: button.top < line.bottom && button.bottom > line.top,
      clear: button.left - ends,
    } : null,
  };
}"""

_APPS_BODY = "#meta-launcher"
# A button in the Apps section's first row that would have the section
# fill the window: the row has none.
_APPS_ROW_EXPAND = "#meta-launcher-section > .meta-section-top .kiss-expand-btn"
_RECOMMENDATIONS_BODY = "#meta-recommendations-body"
_APPS_HEIGHT = "kiss-meta-section-h:meta-launcher-section"
# What a page that could fold the Apps kept in the browser of one who did.
_APPS_FOLDED = "kiss-meta-section-collapsed:meta-launcher-section"
_SECTION_VERSION = "kiss-meta-sections-version"
# The space a body keeps over and under what it shows: flex divides
# the height that is left between that body and the other.
_BLOCK_PADDING_JS = """el => {
  const style = getComputedStyle(el);
  return parseFloat(style.paddingTop) + parseFloat(style.paddingBottom);
}"""


# What a child Python runs to print the remote HTML page it builds.
_PRINT_PAGE = (
    "import sys; from kiss.server.web_server import _build_html; "
    "sys.stdout.buffer.write(_build_html().encode('utf-8'))"
)


def _released_html() -> str:
    """Return the remote HTML page as a release builds it.

    The installation these tests run in may hold more than a release
    does, and its ``_build_html()`` then builds a page with more in it.
    A child process told to run as a release does
    (``KISS_SINGULARITY=0``) builds the released page in every
    installation."""
    child = subprocess.run(
        [sys.executable, "-c", _PRINT_PAGE],
        env=source_pinned_env(KISS_SINGULARITY="0"), stdout=subprocess.PIPE, check=True,
        timeout=60,
    )
    return child.stdout.decode("utf-8")


def _write_pages(root: Path, html: str) -> None:
    """Write the server-rendered page shared with the private installation's suite."""
    (root / "index.html").write_text(html, encoding="utf-8")


@pytest.fixture(scope="module")
def remote_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """Serve the released remote HTML page plus the released media
    assets, each file as it is."""
    root = tmp_path_factory.mktemp("remote-webapp")
    _write_pages(root, _released_html())
    media = root / "media"
    media.mkdir()
    for folder in (MEDIA_DIR, *media_folders()):
        for source in folder.iterdir():
            (media / source.name).symlink_to(source)
    yield from _serve(root)


@pytest.fixture(scope="module")
def first_title() -> str:
    """The name of the first section of the side panel on the page
    that ``remote_url`` serves: the one it has for assistive
    technology, as the section has no header to show a title in."""
    return "Apps"


@pytest.fixture(scope="module")
def first_rows() -> dict[str, object]:
    """Machine rows shared with the private installation's sidebar suite."""
    return _MANY_MACHINES


@pytest.fixture(scope="module")
def two_sections_url() -> Iterator[str]:
    """Serve the complete app with live workspace data from a repository with four changes."""
    server = ExplorerHarness()
    try:
        yield server.base_url + "/"
    finally:
        server.stop()


# Wait for the panel's layout animations, not hover transitions or spinners.
_PANEL_AT_REST_JS = """() => !document.querySelector('#meta-panel').getAnimations({subtree: true})
  .some(animation =>
    !(animation instanceof CSSTransition) && !(animation instanceof CSSAnimation))"""


# Resolves once the animations that end, of an element and of what
# holds it, are over: its entry and the slide of a phone's card.
_ENTERED_JS = """async el => {
  const entering = [];
  for (let node = el; node; node = node.parentElement) {
    for (const animation of node.getAnimations()) {
      if (animation.effect.getComputedTiming().endTime < Infinity) {
        entering.push(animation.finished);
      }
    }
  }
  await Promise.allSettled(entering);
}"""


def _open_app(page: Page, app: str) -> None:
    """Open an app from its tile, bringing the sidebar back first on narrow screens.

    The app's window takes the place of the Apps grid in the sidebar;
    the back button of an app that is open brings the grid back first.
    """
    if not page.locator("body.remote-desktop, #meta-panel.open").count():
        page.locator('.phone-nav-btn[data-screen="info"]').click()
        page.wait_for_selector("#meta-panel.open")
    window = page.locator(f"#meta-app-host #{app}-app")
    if not window.is_visible():
        back = page.locator("#meta-app-back")
        if back.is_visible():
            back.click()
        page.locator(f"#meta-launcher #{app}-app-btn").click()
    expect(window).to_be_in_viewport()
    # Measure the window after its entry animation and the phone's card slide.
    window.evaluate(_ENTERED_JS)


# The page takes the browser for a phone by this (body.remote-mobile).
_IPHONE_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Mobile/15E148 "
    "Safari/604.1"
)


def _open_page(
    browser: Browser,
    url: str,
    width: int,
    height: int = 900,
    storage: dict[str, str] | None = None,
    touch: bool = False,
    user_agent: str | None = None,
) -> Page:
    """Open the released page at the given viewport with post recording."""
    page = browser.new_page(
        viewport={"width": width, "height": height}, has_touch=touch, is_mobile=touch,
        user_agent=user_agent,
    )
    try:
        page.add_init_script(_RECORD_POSTS_JS)
        page.add_init_script(_HOLD_DAEMON_UP_JS)
        mark_version_seen(page)
        if storage:
            page.add_init_script(
                f"for (const [k, v] of Object.entries({json.dumps(storage)})) "
                "localStorage.setItem(k, v);"
            )
        goto_retrying_network_change(page, url)
        page.wait_for_selector("body.remote-chat", state="attached")
        page.evaluate(_PREPARE_JS)
    except BaseException:
        page.close()
        raise
    return page


def _deliver(page: Page, data: dict[str, object]) -> None:
    """Deliver a daemon message to main.js the way the shim does."""
    page.evaluate(
        "data => window.dispatchEvent(new MessageEvent('message', {data}))",
        data,
    )


# The task the daemon of a page suggests once a test asks for one
# (``_suggest_a_task``), in a sentence that no task of the tests asks
# for: the daemon drops a suggestion that the user ran.
_SUGGESTED = "Run the fold check"


def _suggest_a_task(page: Page) -> None:
    """Have the daemon of *page* suggest a task until the page closes,
    and wait for the task's card in the Recommendations.  The two
    buttons over the card's corner come with the card: the one that
    folds it and the one that has the section fill the window.

    The task is in the daemon's store, so every answer the daemon
    gives from here on lists it.  A card that only the test handed to
    the page went with the daemon's next answer, which listed no task:
    the page asks when it connects, again at the news of a task that
    ends the daemon's answer to its ``ready``, at every later news of
    a task and every half minute.  The news delivered here has the
    page ask now, and the daemon answers a page in the order it was
    asked: no answer made before the task was stored comes after the
    answer to this ask."""
    recommendations_file().write_text(
        json.dumps({"generatedAt": 5.0, "tasks": [_SUGGESTED]}), encoding="utf-8",
    )
    page.once("close", _suggest_nothing)
    _deliver(page, {"type": "tasks_updated"})
    page.wait_for_selector("#meta-recommendations .meta-section-toggle", state="visible")


def _suggest_nothing(page: Page) -> None:
    """Take the task of ``_suggest_a_task`` out of the store of the
    daemon of *page*, which has none to suggest from its next answer
    on.  The tests of a process share that store.  The daemon may be
    reading it that moment, and Windows unlinks no file that is open:
    the unlink waits for the reader."""
    unlink_waiting_for_holders(recommendations_file())


def _hold_the_daemon_up(page: Page) -> None:
    """Report the daemon up and keep the shim from saying otherwise.

    The page has no daemon behind it, so the shim reports it down after
    every failed attempt to reach one, and a page that believes its
    daemon down launches no task (``sendMessage`` holds the prompt
    back) and asks for no task's progress.  A test that does either
    over several round trips holds the daemon up first: from here on
    the listener of ``_HOLD_DAEMON_UP_JS`` drops the shim's reports.
    The flag and the ``connected`` report are set in ONE evaluate so no
    report can land between them."""
    page.evaluate(
        """() => {
          window.__daemonHeldUp = true;
          window.dispatchEvent(
            new MessageEvent('message', {data: {type: 'daemonStatus', connected: true}}),
          );
        }"""
    )


def _start_running_task(page: Page) -> dict[str, Any]:
    """Put a running task on screen, open its Task Info line and return
    the ``getTaskUpdate`` poll that the open line starts.

    The daemon echoes the task's text and the run's ``clear`` opens the
    transcript with it; the Task Info line follows that text, folded
    as a run's transcript always brings it, and a folded line asks for
    no progress.  A click on the line's header opens it.

    The page has no WebSocket server behind it, so the shim keeps
    reporting ``daemonStatus connected:false`` on every failed attempt
    and main.js holds its pollers back while the daemon is down.  The
    connected report, the task's events and the click are dispatched in
    ONE evaluate so no shim report can land between them.

    A phone-sized window starts a task in compact mode, where the Live
    card of the transcript tells the progress and asks for it; the
    reader takes the task out of the mode first, so the line does.

    The page's word that the chat of a running task is on its screen is
    a ``getTaskUpdate`` too, told by its ``visible``, and no poll."""
    asked = page.evaluate(
        """() => {
          const deliver = data =>
            window.dispatchEvent(new MessageEvent('message', {data}));
          const polls = () => window.__posted.filter(
            m => m.type === 'getTaskUpdate' && m.visible === undefined);
          deliver({type: 'daemonStatus', connected: true});
          deliver({type: 'setTaskText', text: 'Compare the two parsers'});
          deliver({type: 'clear'});
          const compact = document.getElementById('compact-btn');
          if (compact.getAttribute('aria-checked') === 'true') compact.click();
          const before = polls().length;
          deliver({type: 'status', running: true});
          const header = document.querySelector('#output > .task-panel + #task-info > .tc-h');
          const folded = header.getAttribute('aria-expanded') === 'false';
          const quiet = polls().length === before;
          header.click();
          return {folded, quiet, poll: polls().slice(before).pop() || null};
        }"""
    )
    assert asked["folded"], "the Task Info line of a task that starts must come folded"
    assert asked["quiet"], "a folded Task Info line must not ask for the task's progress"
    assert asked["poll"] is not None, (
        "the open Task Info line of a running task must start the getTaskUpdate poll"
    )
    return cast(dict[str, Any], asked["poll"])


def _search_skills(page: Page) -> None:
    """Search the registry from the Skills app and answer the search.

    The page shows a ``skillSearch`` only when it echoes the
    ``generation`` of the search it awaits, so the search is made the
    way a user makes it and the reply carries the stamp of the posted
    ``searchSkills``.  The connected report, the click and the reply
    are dispatched in ONE evaluate, for the reason
    ``_start_running_task`` gives: a search is neither sent nor awaited
    while the daemon is down."""
    asked = page.evaluate(
        """reply => {
          const deliver = data =>
            window.dispatchEvent(new MessageEvent('message', {data}));
          deliver({type: 'daemonStatus', connected: true});
          document.getElementById('meta-skills-query').value = reply.query;
          document.getElementById('meta-skills-search-btn').click();
          const asked = window.__posted.filter(m => m.type === 'searchSkills').pop() || null;
          if (asked) deliver({...reply, generation: asked.generation});
          return asked;
        }""",
        _SKILL_SEARCH,
    )
    assert asked is not None and asked["query"] == _SKILL_SEARCH["query"], asked


def _show_task_update(page: Page, html: str, **fields: object) -> None:
    """Run a task, open its Task Info line and answer the line's
    getTaskUpdate poll with ``html``; ``fields`` set the reply's other
    fields."""
    _deliver(page, {"type": "configData", "config": {}, "apiKeys": {}})
    poll = _start_running_task(page)
    _deliver(
        page,
        {
            "type": "taskUpdate",
            "tabId": poll["tabId"],
            "token": poll["token"],
            "taskId": "task-1",
            "exists": True,
            "sig": "sig-1",
            "content": html,
            "error": "",
            "running": False,
            "cost": 0,
            "updatedAt": 0,
            **fields,
        },
    )
    page.wait_for_selector("#meta-info.visible", state="attached")


def _open_sidebar(browser: Browser, url: str, width: int = 1440, height: int = 900) -> Page:
    """Wait for the live page to connect before measuring its two sections."""
    page = browser.new_page(viewport={"width": width, "height": height})
    try:
        goto_retrying_network_change(page, url)
        page.wait_for_function("document.getElementById('meta-workdir').textContent.length > 1")
        if width < 900:
            page.click('.phone-nav-btn[data-screen="info"]')
            page.wait_for_selector("#meta-panel.open")
        page.wait_for_selector("#meta-launcher")
        page.wait_for_function(_PANEL_AT_REST_JS)
    except BaseException:
        page.close()
        raise
    return page


def _box(page: Page, selector: str) -> FloatRect:
    """Return a visible element's box in viewport pixels."""
    box = page.locator(selector).bounding_box()
    assert box is not None, selector
    return box


def _body_heights(page: Page) -> tuple[float, float]:
    """The two bodies split the space left by the sections' top rows, divider and footer."""
    return _box(page, _APPS_BODY)["height"], _box(page, _RECOMMENDATIONS_BODY)["height"]


def _check_the_strip_ends_the_panel(page: Page) -> None:
    """Check that the strip ends the side panel's column while a section
    is open: it is the panel's last item, it starts where the last
    section ends, with no gap and no overlap, and it ends at the
    panel's bottom edge; see ``_STRIP_PLACE_JS``."""
    place = page.evaluate(f"() => {{ {_STRIP_PLACE_JS} return stripPlace(); }}")
    assert place["last"], place
    assert [place["over"], place["under"]] == pytest.approx([0, 0], abs=0.5), place


def _check_the_search_box_heads_the_panel(page: Page) -> None:
    """Check that the side panel starts with the Apps search box: the
    Apps, its first section, have no header bar, no fold toggle and no
    button that would have them fill the window; their first row shows
    the search box and, on the desktop page, the "_" that collapses
    the panel, which ends it; the row starts where the panel's top
    padding ends, and nothing the panel shows starts above it; see
    ``_PANEL_TOP_JS``.  A drawer's close button stands in the row's
    line, right of what the row shows, and the row keeps that room for
    it and for nothing else.  Each of them takes a press."""
    controls = [page.get_by_role("textbox", name="Search apps by name", exact=True)]
    holds = ["meta-launcher-search"]
    collapse = page.get_by_role("button", name="Collapse the side panel", exact=True)
    if page.locator("body.remote-desktop").count():
        holds.append("meta-collapse-btn")
        controls.append(collapse)
    else:
        expect(collapse).to_have_count(0)
    expect(page.locator(_APPS_ROW_EXPAND)).to_have_count(0)
    top = page.evaluate(_PANEL_TOP_JS)
    assert [top["section"], top["row"]] == ["meta-launcher-section", "meta-section-top"], top
    assert [top["bars"], top["above"]] == [0, []], top
    assert top["holds"] == holds, top
    assert top["gap"] == pytest.approx(0, abs=0.5), top
    beside = top["close"] is not None
    if beside:
        assert top["close"]["inLine"] and 0 <= top["close"]["clear"] <= top["room"], top
        controls.append(page.locator("#meta-close"))
    assert (top["room"] > 0.5) == beside, top
    for control in controls:
        expect(control).to_be_in_viewport(ratio=1)
        control.click(trial=True)


def _section_resizer(page: Page) -> Locator:
    """The boundary between the launcher grid and Recommendations."""
    return page.locator("#meta-launcher-section + .meta-section-resizer")


def _drag_separator_by(page: Page, dy: float) -> None:
    """Move the Apps boundary vertically by *dy* pixels."""
    box = _section_resizer(page).bounding_box()
    assert box is not None
    x = box["x"] + box["width"] / 2
    y = box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x, y + dy, steps=8)
    page.mouse.up()


def _toggle(page: Page, section_id: str) -> None:
    page.locator(f"#{section_id} .meta-section-toggle").click()
    page.wait_for_function(_PANEL_AT_REST_JS)


def _let_the_composer_take_the_keyboard(page: Page) -> None:
    """Wait until the composer of a page ``_open_sidebar`` opened has
    stopped asking for the keyboard.

    The daemon ends its answer to the page's ``ready`` with
    ``focusInput``, after the settings ``_open_sidebar`` waits for:
    the page puts the keyboard into the composer at once and again
    100 and 300 ms later (``focusInputWithRetry`` in main.js), which
    takes it from a button or a boundary pressed meanwhile.  So the
    composer is waited for, and after it a timer of the page's own
    that ends after those two."""
    page.wait_for_function(
        "document.activeElement === document.getElementById('task-input')"
    )
    page.evaluate("() => new Promise(resolve => setTimeout(resolve, 400))")


@pytest.mark.parametrize("width, height", [(1440, 900), (1200, 480), (390, 844)])
def test_apps_take_three_quarters_above_recommendations(
    browser: Browser, two_sections_url: str, width: int, height: int,
) -> None:
    """Both sections are open, including before the first
    recommendations arrive.  Neither has a header: the search box of
    the Apps is the first thing in the panel, and the body of the
    Recommendations starts at the separator.  The one fold toggle is
    the Recommendations', which keep it in their card: it is away
    until a task is suggested."""
    page = _open_sidebar(browser, two_sections_url, width, height)
    try:
        sections = page.locator("#meta-panel > .meta-section")
        expect(sections).to_have_count(2)
        expect(page.locator("#meta-panel :is(.meta-section-hdr, .sidebar-hdr)")).to_have_count(0)
        toggle = sections.locator(".meta-section-toggle")
        expect(toggle).to_have_count(1)
        expect(toggle).to_have_attribute("aria-expanded", "true")
        expect(toggle).to_be_hidden()
        expect(page.locator("#meta-panel > .meta-section.collapsed")).to_have_count(0)
        _check_the_search_box_heads_the_panel(page)
        apps = _box(page, _APPS_BODY)
        recommendations = _box(page, _RECOMMENDATIONS_BODY)
        separator = _section_resizer(page).bounding_box()
        assert separator is not None
        assert apps["y"] + apps["height"] <= separator["y"] + 1
        # Nothing stands between the separator and the body but what
        # the separator keeps clear under it: a pixel, and the 2px it
        # has on either side in a window too short for more.
        clear = recommendations["y"] - separator["y"] - separator["height"]
        assert clear == pytest.approx(2 if height < 600 else 1, abs=0.5)
        # The grid has fixed space above and below the icons. Flex divides
        # the remaining height between the grid content and Recommendations.
        padding = page.locator(_APPS_BODY).evaluate(_BLOCK_PADDING_JS)
        available = apps["height"] - padding + recommendations["height"]
        assert available > height / 2
        assert apps["height"] - padding == pytest.approx(3 * available / 4, abs=2)
        assert recommendations["height"] == pytest.approx(available / 4, abs=2)
        if height >= 844:
            # A full-height panel shows every tile without a scroll.
            assert page.locator(_APPS_BODY).evaluate(
                "el => el.scrollHeight <= el.clientHeight + 1"
            )
        _check_the_strip_ends_the_panel(page)
    finally:
        page.close()


def test_folding_and_unfolding_only_changes_its_own_section(
    browser: Browser, two_sections_url: str,
) -> None:
    """The Recommendations' card folds to one line and unfolds again:
    the folded body stays on show, as high as that line.  The Apps
    have no toggle and stay open: they take the room the folded card
    gives up and give it back."""
    page = _open_sidebar(browser, two_sections_url)
    try:
        _suggest_a_task(page)
        before = _body_heights(page)
        apps = page.locator("#meta-launcher-section")
        toggle = page.locator(".meta-section-toggle")
        card = page.locator(f"{_RECOMMENDATIONS_LIST} > .recommendation-row:not([inert])")
        expect(toggle).to_have_count(1)
        expect(toggle).to_have_attribute("aria-controls", _RECOMMENDATIONS_LIST[1:])
        for expanded in (False, True):
            _toggle(page, "meta-recommendations")
            expect(page.locator(_RECOMMENDATIONS_BODY)).to_be_visible()
            expect(toggle).to_be_visible()
            expect(toggle).to_have_attribute("aria-expanded", str(expanded).lower())
            expect(page.locator("#meta-panel > .meta-section.collapsed")).to_have_count(
                0 if expanded else 1
            )
            expect(apps).not_to_contain_class("collapsed")
            expect(page.locator(_APPS_BODY)).to_be_visible()
            if not expanded:
                folded = _body_heights(page)
                # The sentence is lower than two lines of its text are.
                sentence = card.locator(".sidebar-panel-name").evaluate(
                    "el => [el.getBoundingClientRect().height,"
                    " 2 * parseFloat(getComputedStyle(el).fontSize)]"
                )
                assert 0 < sentence[0] < sentence[1], sentence
                box = card.bounding_box()
                assert box is not None
                assert folded[1] == pytest.approx(box["height"], abs=0.5), (folded, box)
                assert folded[0] == pytest.approx(sum(before) - folded[1], abs=1)
        assert _body_heights(page) == pytest.approx(before, abs=1)
    finally:
        page.close()


def test_drag_keyboard_resize_reload_and_version_reset(
    browser: Browser, two_sections_url: str,
) -> None:
    """An ordinary reload keeps the split and the fold of
    Recommendations; the Apps, which no page folds any more, are open
    after it whatever an older page kept of them.  A new version
    resets the split and the fold."""
    page = _open_sidebar(browser, two_sections_url)
    try:
        apps, recommendations = _body_heights(page)
        separator = _section_resizer(page)
        expect(separator).to_have_css("cursor", "row-resize")
        _drag_separator_by(page, 90)
        assert _body_heights(page) == pytest.approx((apps + 90, recommendations - 90), abs=1)
        separator.press("ArrowUp")
        assert _body_heights(page) == pytest.approx((apps + 74, recommendations - 74), abs=1)
        separator.press("ArrowDown")
        reload_retrying_network_change(page)
        page.wait_for_selector(_APPS_BODY)
        assert _body_heights(page) == pytest.approx((apps + 90, recommendations - 90), abs=1)
        separator.dblclick()
        assert _body_heights(page) == pytest.approx((apps, recommendations), abs=1)
        assert page.evaluate("key => localStorage.getItem(key)", _APPS_HEIGHT) is None

        _drag_separator_by(page, 64)
        _suggest_a_task(page)
        _toggle(page, "meta-recommendations")
        page.evaluate("key => localStorage.setItem(key, '1')", _APPS_FOLDED)
        reload_retrying_network_change(page)
        # The sections are set up in the panel's order: once
        # Recommendations are folded again the Apps have been looked at.
        expect(page.locator("#meta-recommendations")).to_contain_class("collapsed")
        expect(page.locator("#meta-panel > .meta-section.collapsed")).to_have_count(1)
        expect(page.locator(_APPS_BODY)).to_be_visible()
        _check_the_search_box_heads_the_panel(page)
        assert page.evaluate("key => localStorage.getItem(key)", _APPS_HEIGHT)
        version = page.evaluate("key => localStorage.getItem(key)", _SECTION_VERSION)
        assert version
        page.evaluate("key => localStorage.setItem(key, 'previous-version')", _SECTION_VERSION)
        reload_retrying_network_change(page)
        page.wait_for_selector(_APPS_BODY)
        assert _body_heights(page) == pytest.approx((apps, recommendations), abs=1)
        assert page.evaluate("key => localStorage.getItem(key)", _APPS_HEIGHT) is None
        assert page.evaluate("key => localStorage.getItem(key)", _SECTION_VERSION) == version
    finally:
        page.close()


# The Apps section while the app *app* is open: what its first row
# holds, the back button there (how far right of the row's left edge
# it starts, its height and that of the tallest button beside it,
# whether it is filled, and whether its name stands inside it), the
# box of the body that holds the windows, and the app's window (its
# box, and how far inside the side panel's box the nearest of its
# edges is).
_OPEN_APP_JS = """app => {
  const box = r => ({x: r.x, y: r.y, width: r.width, height: r.height});
  const back = document.getElementById('meta-app-back');
  const row = back.parentElement;
  const held = Array.from(row.children).filter(el => el.getClientRects().length > 0);
  const button = back.getBoundingClientRect();
  const name = back.querySelector('.meta-app-back-name').getBoundingClientRect();
  const view = document.getElementById(app + '-app').getBoundingClientRect();
  const panel = document.getElementById('meta-panel').getBoundingClientRect();
  return {
    holds: held.map(el => el.id || el.classList[0]),
    indent: button.left - row.getBoundingClientRect().left,
    height: button.height,
    beside: Math.max(...held.slice(1).map(el => el.getBoundingClientRect().height)),
    filled: getComputedStyle(back).backgroundImage !== 'none',
    named: name.width > 0 && name.left >= button.left && name.right <= button.right,
    host: box(document.getElementById('meta-app-host').getBoundingClientRect()),
    window: box(view),
    inside: Math.min(
      view.left - panel.left, view.top - panel.top,
      panel.right - view.right, panel.bottom - view.bottom,
    ),
  };
}"""


def _check_the_grid_shows(page: Page, app: str, grid: FloatRect) -> None:
    """Check that the Apps section shows its grid, in the box *grid*,
    and no app: the search box and the tile of *app* show; the back
    button, the body that holds the windows and the window of *app*,
    which waits in it, are hidden."""
    expect(page.locator("#meta-launcher-search")).to_be_visible()
    expect(page.locator(f"#meta-launcher #{app}-app-btn")).to_be_visible()
    for away in ("#meta-app-back", "#meta-app-host", f"#meta-app-host > #{app}-app"):
        expect(page.locator(away)).to_have_count(1)
        expect(page.locator(away)).to_be_hidden()
    assert _box(page, _APPS_BODY) == pytest.approx(grid, abs=0.5)


def _check_the_app_shows(page: Page, app: str, grid: FloatRect) -> None:
    """Check that the Apps section shows the window of *app*, and no
    other, in the place of its grid, whose box was *grid*: the search
    box, the line under it and the grid are hidden; the back button
    has the keyboard and begins the first row, before the "_" that
    ends it, filled, named and taller than the "_"; the body
    that holds the windows has the grid's box, so the boundary to
    Recommendations is where it was, and the window stands in it, as
    wide, and inside the side panel; no content tab was opened for it,
    nothing fills the window and the section has no button that would
    have it fill it; see ``_OPEN_APP_JS``."""
    expect(page.locator(f"#meta-app-host > #{app}-app")).to_be_visible()
    expect(page.locator("#meta-app-host > .kapp:visible")).to_have_count(1)
    for away in ("#meta-launcher-search", "#meta-launcher-status", "#meta-launcher"):
        expect(page.locator(away)).to_be_hidden()
    back = page.get_by_role("button", name="Back to the apps", exact=True)
    expect(back).to_have_text("Apps")
    expect(back).to_be_focused()
    shown = page.evaluate(_OPEN_APP_JS, app)
    assert shown["holds"] == ["meta-app-back", "meta-collapse-btn"], shown
    assert shown["indent"] == pytest.approx(0, abs=0.5), shown
    assert shown["filled"] and shown["named"], shown
    assert shown["height"] >= 28 and shown["height"] > shown["beside"], shown
    assert shown["host"] == pytest.approx(grid, abs=0.5), shown
    place = shown["window"]
    assert [place["x"], place["width"]] == pytest.approx([grid["x"], grid["width"]], abs=0.5), shown
    assert place["height"] > 0 and place["y"] >= grid["y"] - 0.5, shown
    assert place["y"] + place["height"] <= grid["y"] + grid["height"] + 0.5, shown
    assert shown["inside"] >= -0.5, shown
    expect(page.locator("#content-tab-list .chat-tab.content-tab")).to_have_count(0)
    expect(page.locator(
        "body.content-pane-open, body.kiss-panel-expanded, .kiss-expanded, " + _APPS_ROW_EXPAND
    )).to_have_count(0)


@pytest.mark.parametrize("app", [
    "explorer", "source-control", "machines", "skills", "extensions", "plugins",
    "connectors", "schedule", "spend",
])
def test_app_tile_opens_its_app_in_place_of_the_grid_and_back_returns_the_grid(
    browser: Browser, two_sections_url: str, app: str,
) -> None:
    """The windows of the nine apps wait hidden in the Apps section.  A
    press of an app's tile shows its window in the place of the grid,
    with the back button over it, which has the keyboard; the back
    button brings the grid back and gives the keyboard to the app's
    tile.  No content tab opens on the way.  The Enter key does both
    from where the presses leave the keyboard.  A double click does
    each once: its second press is not one on what the first put
    under the pointer."""
    page = _open_sidebar(browser, two_sections_url)
    try:
        tile = page.locator(f"#meta-launcher #{app}-app-btn")
        window = page.locator(f"#meta-app-host > #{app}-app")
        expect(page.locator("#meta-app-host > .kapp")).to_have_count(9)
        expect(page.locator("#content-tab-list .chat-tab.content-tab")).to_have_count(0)
        grid = _box(page, _APPS_BODY)
        _check_the_grid_shows(page, app, grid)
        _let_the_composer_take_the_keyboard(page)
        tile.click()
        window.evaluate(_ENTERED_JS)
        _check_the_app_shows(page, app, grid)
        if app == "source-control":
            # The server's repo has two unstaged changes, one staged and one untracked.
            expect(page.locator("#scm-changes-count")).to_have_text("4")
        page.locator("#meta-app-back").click()
        _check_the_grid_shows(page, app, grid)
        expect(tile).to_be_focused()
        if app == "source-control":
            expect(tile.locator(".kapp-badge")).to_be_visible()
            expect(tile.locator(".kapp-badge")).to_have_text("4")
        page.keyboard.press("Enter")
        window.evaluate(_ENTERED_JS)
        _check_the_app_shows(page, app, grid)
        page.keyboard.press("Enter")
        _check_the_grid_shows(page, app, grid)
        expect(tile).to_be_focused()
        tile.dblclick()
        window.evaluate(_ENTERED_JS)
        _check_the_app_shows(page, app, grid)
        page.locator("#meta-app-back").dblclick()
        _check_the_grid_shows(page, app, grid)
        expect(tile).to_be_focused()
    finally:
        page.close()


# The first tile the Apps grid shows.
_FIRST_TILE_JS = """() => Array.from(document.querySelectorAll('#meta-launcher .launcher-tile'))
  .find(tile => tile.getClientRects().length).id"""

# Where the tile *id* stands in the Apps grid: how far the grid is
# scrolled, what has the keyboard, and the tile's top and bottom edge
# from the top edge of the grid's box, which is `height` tall.
_TILE_IN_GRID_JS = """id => {
  const grid = document.getElementById('meta-launcher');
  const box = grid.getBoundingClientRect();
  const tile = document.getElementById(id).getBoundingClientRect();
  return {
    scrolled: grid.scrollTop,
    keyboard: document.activeElement.id,
    top: tile.top - box.top,
    bottom: tile.bottom - box.top,
    height: box.height,
  };
}"""


def test_back_returns_the_grid_scrolled_as_it_was(browser: Browser, remote_url: str) -> None:
    """The grid that comes back from an app is scrolled as far as it
    was when the app took its place, and the app's tile has the
    keyboard where it stands, cut by the grid's edge or not.  A tile
    no part of which shows is brought into view, so the keyboard is
    never on what is not seen: the first tile a search leaves, opened
    by Enter from a grid scrolled past it."""
    page = _open_page(browser, remote_url, 1000, 600)
    try:
        grid = page.locator(_APPS_BODY)
        tile = "explorer-app-btn"
        expect(page.locator(f"#{tile}")).to_be_visible()
        # The grid's top edge cuts the Explorer's tile in two.
        at = page.evaluate(_TILE_IN_GRID_JS, tile)
        cut = round((at["top"] + at["bottom"]) / 2)
        grid.evaluate("(grid, top) => { grid.scrollTop = top; }", cut)
        box = page.locator(f"#{tile}").bounding_box()
        assert box is not None
        page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] - 4)
        expect(page.locator("#meta-app-host > #explorer-app")).to_be_visible()
        page.locator("#meta-app-back").click()
        back = page.evaluate(_TILE_IN_GRID_JS, tile)
        assert [back["scrolled"], back["keyboard"]] == [cut, tile], back
        assert back["top"] < 0 < back["bottom"], back

        # The first tile a search leaves is above a grid scrolled to its end.
        page.fill("#meta-launcher-query", "n")
        first = page.evaluate(_FIRST_TILE_JS)
        grid.evaluate("grid => { grid.scrollTop = grid.scrollHeight; }")
        away = page.evaluate(_TILE_IN_GRID_JS, first)
        assert away["bottom"] < 0 and away["keyboard"] == "meta-launcher-query", away
        page.keyboard.press("Enter")
        expect(page.locator("#meta-app-back")).to_be_focused()
        page.keyboard.press("Enter")
        back = page.evaluate(_TILE_IN_GRID_JS, first)
        assert back["keyboard"] == first and back["scrolled"] < away["scrolled"], back
        assert 0 <= back["top"] and back["bottom"] <= back["height"], back
    finally:
        page.close()


_APPS_SEARCH = "#meta-launcher-search"
_APPS_QUERY_CLEAR = "#meta-launcher-query-clear"
_APPS_STATUS = "#meta-launcher-status"

# The tiles of the Apps grid that have a box, as the grid shows them,
# row after row and each row from its left: the name each shows, the
# name it has for assistive technology, whether its app is one of the
# free version, its box, and its place among the tiles of the page.
_TILES_ON_SHOW_JS = """() => Array.from(document.querySelectorAll('#meta-launcher .launcher-tile'))
  .filter(tile => tile.getClientRects().length)
  .map((tile, place) => {
    const box = tile.getBoundingClientRect();
    return {
      name: tile.querySelector('.launcher-tile-name').textContent.trim(),
      label: tile.getAttribute('aria-label') || '',
      free: 'free' in tile.dataset,
      box: {x: box.x, y: box.y, width: box.width, height: box.height},
      place,
    };
  })
  .sort((a, b) => Math.round(a.box.y) - Math.round(b.box.y) || a.box.x - b.box.x)"""

# What has the keyboard: the name a tile shows, or the name anything
# else has for assistive technology.
_KEYBOARD_STOP_JS = """() => {
  const at = document.activeElement;
  const name = at.querySelector('.launcher-tile-name');
  return name ? name.textContent.trim() : at.getAttribute('aria-label');
}"""

# A tile the page gets after its load, as an app defined late would add it.
_ADD_LATE_TILE_JS = """() => {
  const tile = document.getElementById('terminal-btn').cloneNode(true);
  tile.id = 'late-btn';
  tile.setAttribute('aria-label', 'Open the late one');
  tile.querySelector('.launcher-tile-name').textContent = 'Zzz later';
  document.getElementById('meta-launcher').appendChild(tile);
}"""


def _tiles_on_show(page: Page) -> list[str]:
    """The names the Apps tiles on show carry, as the grid shows them."""
    return [tile["name"] for tile in page.evaluate(_TILES_ON_SHOW_JS)]


@pytest.mark.parametrize("phone", [False, True], ids=["docked", "phone"])
def test_the_apps_search_box_leaves_the_tiles_whose_name_has_the_text(
    browser: Browser, remote_url: str, phone: bool,
) -> None:
    """The search box at the top of the Apps sub panel, in the side
    panel and on a phone's Apps screen (an iPhone's, where the box is
    a row to press): it is the first thing there, with no header over
    it; the tiles under it are the apps of the free version by name,
    then the others by name;
    typing leaves the tiles whose shown name or accessible name (less
    the verb "Open" of the button) holds the text, whatever the case
    and the blanks around it; the tiles left close ranks and are the
    Tab key's stops after the buttons of the box's row; a tile
    that comes late is asked the same; "No apps found" stands when
    none is left; the x, Escape and deleting the text bring every tile
    back and close nothing; a tile hidden for another reason stays
    hidden; Enter opens the first tile left, in the place of the box
    and the tiles, which the back button brings back as they were;
    and nothing is sent to the daemon."""
    page = _open_page(
        browser, remote_url, 390 if phone else 1200, 844 if phone else 900, touch=phone,
        user_agent=_IPHONE_UA if phone else None,
    )
    try:
        if phone:
            expect(page.locator("body.remote-mobile")).to_have_count(1)
            page.locator('.phone-nav-btn[data-screen="info"]').tap()
            page.wait_for_selector("#meta-panel.open")
        page.wait_for_function(_PANEL_AT_REST_JS)
        page.locator(_APPS_BODY).evaluate(_ENTERED_JS)
        query = page.get_by_role("textbox", name="Search apps by name", exact=True)
        clear = page.locator(_APPS_QUERY_CLEAR)
        status = page.locator(_APPS_STATUS)
        expect(query).to_be_in_viewport(ratio=1)
        expect(query).to_have_value("")
        expect(clear).to_be_hidden()
        expect(status).to_be_hidden()
        # No header stands over the box: it is the first thing of the
        # side panel.
        row = _box(page, _APPS_SEARCH)
        grid = _box(page, _APPS_BODY)
        _check_the_search_box_heads_the_panel(page)
        assert row["y"] + row["height"] <= grid["y"] + 0.5, (row, grid)
        assert row["x"] >= grid["x"] - 0.5, (row, grid)
        assert row["x"] + row["width"] <= grid["x"] + grid["width"] + 0.5, (row, grid)
        assert row["height"] >= (44 if phone else 0), row

        tiles = page.evaluate(_TILES_ON_SHOW_JS)
        every = [tile["name"] for tile in tiles]
        assert len(every) >= 12, every
        # The apps of the free version come first, then the others,
        # each group in the alphabetical order of the names shown; the
        # page holds the tiles in the order the grid shows them.
        free = [tile["name"] for tile in tiles if tile["free"]]
        others = [tile["name"] for tile in tiles if not tile["free"]]
        assert len(free) >= 2 and len(others) >= 2, tiles
        assert every == sorted(free, key=str.casefold) + sorted(others, key=str.casefold), every
        assert [tile["place"] for tile in tiles] == list(range(len(tiles))), tiles
        first_cell = tiles[0]["box"]
        posted = page.evaluate("window.__posted.length")

        def asked(text: str) -> list[str]:
            """The tiles whose shown or accessible name holds *text*."""
            return [
                tile["name"] for tile in tiles
                if text in tile["name"].lower()
                or text in tile["label"].lower().removeprefix("open ")
            ]

        query.fill("  SOURCE  ")
        assert _tiles_on_show(page) == ["Source Control"]
        expect(clear).to_be_visible()
        expect(status).to_be_hidden()
        assert _box(page, "#source-control-app-btn") == pytest.approx(first_cell, abs=0.5)
        # The name for assistive technology where the tile shows a shorter one.
        query.fill("kiss sp")
        assert _tiles_on_show(page) == ["Spreadsheets"]
        # "Open", the verb of most tiles' accessible name, is in no app's name.
        query.fill("pe")
        assert _tiles_on_show(page) == asked("pe") == ["Spend"]
        query.fill("s")
        left = _tiles_on_show(page)
        assert left == asked("s") and 3 <= len(left) < len(every), left
        # The Tab key goes from the box over the buttons of its row
        # (its x and, in the docked panel, the "_") to the tiles left,
        # in their order, and stops at no other.
        buttons = ["Clear search"] if phone else ["Clear search", "Collapse the side panel"]
        query.focus()
        stops: list[str] = []
        for _ in range(len(buttons) + len(left)):
            page.keyboard.press("Tab")
            stops.append(page.evaluate(_KEYBOARD_STOP_JS))
        assert stops == [*buttons, *left]

        query.fill("zzz")
        assert _tiles_on_show(page) == []
        expect(status).to_have_text("No apps found")
        expect(status).to_be_in_viewport(ratio=1)
        page.evaluate(_ADD_LATE_TILE_JS)
        expect(status).to_be_hidden()
        assert _tiles_on_show(page) == ["Zzz later"]
        page.evaluate("document.getElementById('late-btn').remove()")
        expect(status).to_have_text("No apps found")

        clear.click()
        expect(query).to_have_value("")
        expect(query).to_be_focused()
        expect(clear).to_be_hidden()
        expect(status).to_be_hidden()
        assert _tiles_on_show(page) == every
        query.fill("zzz")
        query.press("Escape")
        expect(query).to_have_value("")
        assert _tiles_on_show(page) == every
        expect(query).to_be_in_viewport(ratio=1)
        query.fill("x")
        query.press("Backspace")
        expect(clear).to_be_hidden()
        assert _tiles_on_show(page) == every

        # A tile that is hidden for a reason of its own stays hidden.
        page.evaluate("document.getElementById('browser-btn').hidden = true")
        others = [name for name in every if name != "Browser"]
        assert _tiles_on_show(page) == others
        query.fill("brows")
        assert _tiles_on_show(page) == []
        expect(status).to_have_text("No apps found")
        query.press("Enter")
        query.press("Escape")
        assert _tiles_on_show(page) == others
        opened = page.locator("#meta-app-host > .kapp:visible")
        expect(opened).to_have_count(0)
        assert page.evaluate("window.__posted.length") == posted

        query.fill("spen")
        assert _tiles_on_show(page) == ["Spend"]
        query.press("Enter")
        expect(page.locator("#meta-app-host > #spend-app")).to_be_in_viewport()
        expect(opened).to_have_count(1)
        expect(query).to_be_hidden()
        page.get_by_role("button", name="Back to the apps", exact=True).click()
        expect(opened).to_have_count(0)
        expect(query).to_have_value("spen")
        assert _tiles_on_show(page) == ["Spend"]
    finally:
        page.close()


# What is wrong with what a Recommendations card shows, a line for
# each fault; none when the card shows the icon of its task's kind,
# the kind's name, the arrow and the task's sentence, each with a box
# of its own inside the card's, the two texts whole, and none of the
# four under the two buttons that lie over the corner of the card in
# the sidebar (the one that folds it and the one that has the section
# fill the window; the list that fills the window has neither).
_CARD_FAULTS_JS = """function cardFaults(row) {
  const parts = {
    icon: row.querySelector(':scope > .recommendation-icon[aria-hidden="true"]'),
    kind: row.querySelector(':scope > .recommendation-kind'),
    arrow: row.querySelector(':scope > svg.recommendation-go[aria-hidden="true"]'),
    sentence: row.querySelector(':scope > .sidebar-panel-name'),
  };
  const card = row.getBoundingClientRect();
  const faults = [];
  const boxes = [];
  const tools = document.querySelector('#meta-recommendations .recommendation-tools');
  if (tools.getClientRects().length) boxes.push(['buttons', tools.getBoundingClientRect()]);
  for (const [name, part] of Object.entries(parts)) {
    const style = part && getComputedStyle(part);
    if (!part || !part.getClientRects().length || style.visibility !== 'visible'
        || style.opacity !== '1') {
      faults.push('no ' + name);
      continue;
    }
    const box = part.getBoundingClientRect();
    if (box.left < card.left - 0.5 || box.right > card.right + 0.5
        || box.top < card.top - 0.5 || box.bottom > card.bottom + 0.5)
      faults.push(name + ' out of the card');
    for (const [other, at] of boxes)
      if (box.left < at.right - 0.5 && at.left < box.right - 0.5
          && box.top < at.bottom - 0.5 && at.top < box.bottom - 0.5)
        faults.push(name + ' on the ' + other);
    boxes.push([name, box]);
  }
  const {icon, kind, sentence} = parts;
  if (icon && !icon.querySelector('svg').getClientRects().length) faults.push('icon not drawn');
  if (!row.dataset.kind || !kind || !kind.textContent.trim()) faults.push('kind not named');
  if (kind && kind.scrollWidth > kind.clientWidth) faults.push('kind cut');
  if (sentence && sentence.textContent !== row.dataset.task) faults.push('not the task');
  if (sentence && (sentence.scrollWidth > sentence.clientWidth + 1
      || sentence.scrollHeight > sentence.clientHeight + 1)) faults.push('sentence cut');
  return faults;
}"""

# What a card paints, each with the least WCAG 2 contrast it has with
# what is behind it: 4.5:1 for a text, 3:1 for a drawing.  The icon's
# drawing is looked at inside its square, whose round corners show
# the card behind.
_CARD_PARTS = {
    ".recommendation-icon > svg": 3, ".recommendation-kind": 4.5,
    ".recommendation-go": 3, ".sidebar-panel-name": 4.5,
}


def _luminance(colour: tuple[int, ...]) -> float:
    """The WCAG 2 relative luminance of a colour (its red, green and blue)."""
    red, green, blue = (
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        for c in (value / 255 for value in colour)
    )
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _ink_contrast(png: bytes) -> float:
    """The WCAG 2 contrast of a picture's most common colour, its
    ground, with the colour it holds that stands farthest from that
    one: the ink of what is painted on the ground."""
    picture = Image.open(io.BytesIO(png)).convert("RGB")
    # Each colour of an RGB picture with how often it occurs: there
    # are no more colours than pixels, so the count is never refused.
    colours = cast(
        "list[tuple[int, tuple[int, ...]]]", picture.getcolors(picture.width * picture.height)
    )
    ground = _luminance(max(colours)[1])
    return max(
        (max(ink, ground) + 0.05) / (min(ink, ground) + 0.05)
        for ink in (_luminance(colour) for _, colour in colours)
    )


def _check_the_card(card: Locator, task: str, kind: str) -> None:
    """Check that *card*, a row of the Recommendations at rest, is the
    card of *task*: it shows the icon and, in capitals, the name of the
    task's *kind*, the arrow and the sentence, each whole, in sight, inside
    the card and clear of the others (``_CARD_FAULTS_JS``), and each
    painted so that it stands out from what is behind it
    (``_CARD_PARTS``), in whichever theme the page has."""
    expect(card.locator(".sidebar-panel-name")).to_have_text(task)
    expect(card.locator(".recommendation-kind")).to_have_text(kind.upper(), use_inner_text=True)
    card.locator(".recommendation-icon").evaluate(_ENTERED_JS)
    assert card.evaluate(f"row => {{ {_CARD_FAULTS_JS} return cardFaults(row); }}") == []
    for selector, least in _CARD_PARTS.items():
        part = card.locator(selector)
        expect(part).to_be_in_viewport(ratio=1)
        contrast = _ink_contrast(part.screenshot(animations="disabled"))
        assert contrast >= least, (selector, contrast)


_TWO_TASKS: dict[str, object] = {
    "type": "recommendations", "generatedAt": 1, "tasks": ["Fix the parser", "Run the tests"],
}


def test_recommendations_replace_the_empty_message_without_moving_the_apps_grid(
    browser: Browser, remote_url: str,
) -> None:
    """Recommendations keep their space both before and after a reply.
    The first task of a reply is a card with nothing to go back to:
    the < button is away and keeps its room, so the card stands in the
    panel's column, under the search box of the Apps."""
    page = _open_page(browser, remote_url, 1200)
    try:
        before = _body_heights(page)
        _deliver(page, {"type": "recommendations", "generatedAt": 0, "tasks": []})
        note = page.locator("#meta-recommendations-empty")
        expect(note).to_be_in_viewport(ratio=1)
        expect(note).to_have_text(
            "No recommendations yet. Sorcar suggests tasks every six hours."
            " To get some now, send /recommendations now"
        )
        assert _body_heights(page) == pytest.approx(before, abs=1)
        # The section's buttons are the card's: none shows without one.
        section = page.locator("#meta-recommendations")
        expect(section.locator("button:visible")).to_have_count(0)
        _deliver(page, _TWO_TASKS)
        expect(note).to_be_hidden()
        page.wait_for_function(_PANEL_AT_REST_JS)
        on_show = ".recommendation-row:not([inert])"
        _check_the_card(page.locator(on_show), "Fix the parser", "Bug fix")
        assert _body_heights(page) == pytest.approx(before, abs=1)
        shown = ("Collapse the recommendation", "Expand Recommendations", "Next recommendation")
        expect(section.locator("button:visible")).to_have_count(len(shown))
        for name in shown:
            expect(section.get_by_role("button", name=name, exact=True)).to_be_visible()
        back = section.locator(".recommendation-step[data-step='-1']")
        expect(back).to_be_disabled()
        expect(back).to_have_css("visibility", "hidden")
        card = _box(page, on_show)
        column = _box(page, "#meta-launcher-section > .meta-section-top")
        assert [card["x"], card["width"]] == pytest.approx([column["x"], column["width"]], abs=0.5)
        _check_the_strip_ends_the_panel(page)
    finally:
        page.close()


# Forty tasks, more than a window shows at once; the third is longer
# than a line of any window used below.
_MANY_TASKS = [
    "Fix the parser of the config file",
    "Run the tests of the web app",
    " ".join(["Compare the two parsers on the benchmark and write down which is faster."] * 5),
    *(f"Review pull request {number}" for number in range(1, 38)),
]

_RECOMMENDATIONS_FILL = "#meta-recommendations.kiss-expanded"
_RECOMMENDATIONS_LIST = "#meta-recommendations-list"
_NO_RECOMMENDATIONS = (
    "No recommendations yet. Sorcar suggests tasks every six hours."
    " To get some now, send /recommendations now"
)

# The Recommendations sub panel as a list: the tasks of the rows in
# sight and in reach, in the list's order, and the kinds their cards
# name; the rows whose text is cut or that reach out of the list
# sideways, and what is wrong with what a row shows (`_CARD_FAULTS_JS`,
# after the row's task); the rows' top edges, the left and right edges
# they have (one pair when they stand in one column) and the height of
# the lowest; whether the list scrolls and how far it is scrolled; how
# many step buttons are in sight; how many rows slide; what has the
# keyboard; and what the search box and the message box hold.
_ALL_RECOMMENDATIONS_JS = """() => {
  CARD_FAULTS
  const list = document.getElementById('meta-recommendations-list');
  const seen = el =>
    el.getClientRects().length > 0 && getComputedStyle(el).visibility === 'visible';
  const rows = Array.from(list.children).filter(seen);
  const view = list.getBoundingClientRect();
  const cut = row => {
    const box = row.getBoundingClientRect();
    return row.scrollHeight > row.clientHeight + 1 || row.scrollWidth > row.clientWidth + 1
      || box.left < view.left - 1 || box.right > view.right + 1;
  };
  const at = document.activeElement;
  return {
    rows: rows.filter(row => !row.inert).map(row => row.dataset.task),
    kinds: rows.filter(row => !row.inert)
      .map(row => row.querySelector('.recommendation-kind').textContent),
    cut: rows.filter(cut).map(row => row.dataset.task),
    faults: rows.flatMap(row => cardFaults(row).map(fault => row.dataset.task + ': ' + fault)),
    tops: rows.map(row => row.getBoundingClientRect().top),
    sides: Array.from(new Set(rows.map(row => {
      const box = row.getBoundingClientRect();
      return JSON.stringify([Math.round(box.left), Math.round(box.right)]);
    })), JSON.parse),
    low: Math.min(...rows.map(row => row.getBoundingClientRect().height)),
    scrolls: list.scrollHeight > list.clientHeight + 1,
    scrollTop: list.scrollTop,
    steps: Array.from(document.querySelectorAll('.recommendation-step')).filter(seen).length,
    sliding: document.querySelectorAll('.recommendation-in, .recommendation-out').length,
    focused: at.dataset.task || at.id || at.getAttribute('aria-label'),
    query: document.getElementById('meta-recommendations-query').value,
    composer: document.getElementById('task-input').value,
  };
}""".replace("CARD_FAULTS", _CARD_FAULTS_JS)

# The kinds the cards of ``_MANY_TASKS`` name, by the verb each task
# opens with.
_MANY_KINDS = ["Bug fix", "Operations", "Analysis", *["Review"] * 37]


def _recommendations_page(
    browser: Browser, url: str, phone: bool, theme: str | None = None,
) -> Page:
    """Open the released page, on an iPhone for *phone* and in *theme*
    when one is given, with ``_MANY_TASKS`` recommended.  The page's
    clock is the test's from here on, so the rotation's 30 seconds
    pass when the test says."""
    page = _open_page(
        browser, url, 390 if phone else 1200, 844 if phone else 900, touch=phone,
        user_agent=_IPHONE_UA if phone else None,
        storage={"kissRemoteTheme": theme} if theme else None,
    )
    page.clock.install()
    _deliver(page, {"type": "recommendations", "generatedAt": 1, "tasks": _MANY_TASKS})
    return page


def _fill_the_window_with_recommendations(page: Page) -> None:
    """Have the Recommendations sub panel fill the window, from a
    phone's Apps screen where the page has one, unless it does."""
    if page.locator(_RECOMMENDATIONS_FILL).count():
        return
    if not page.locator("body.remote-desktop, #meta-panel.open").count():
        # A phone's switcher is away while a text box has the keyboard
        # (the message box, after a row was opened): put it away first.
        page.evaluate("document.activeElement.blur()")
        page.locator('.phone-nav-btn[data-screen="info"]').click()
        page.wait_for_selector("#meta-panel.open")
    page.get_by_role("button", name="Expand Recommendations", exact=True).click()
    expect(page.locator(_RECOMMENDATIONS_FILL)).to_have_count(1)


def _asked(tasks: list[str], text: str) -> list[str]:
    """The tasks that hold every word of *text*, whatever the case."""
    words = text.lower().split()
    return [task for task in tasks if all(word in task.lower() for word in words)]


@pytest.mark.parametrize("theme", ["dark", "light"])
@pytest.mark.parametrize("phone", [False, True], ids=["desktop", "phone"])
def test_recommendations_that_fill_the_window_are_all_listed_under_a_search_box(
    browser: Browser, remote_url: str, phone: bool, theme: str,
) -> None:
    """At its size among the others the sub panel is the card: one
    task, the step buttons, no search box.  The card shows the icon
    and the name of its task's kind, the arrow and the sentence, in
    the dark theme and in the light one.  Filling the window it lists
    every task, in the reply's order, each a card with its whole
    text, in a list that scrolls; the step buttons are away and the
    rotation rests.  The search box over the list leaves the rows that
    hold every word typed, whatever the case; a line says when none
    does; the x, Escape and deleting the text bring every row back and
    close nothing.  Back at its size the card is on the task it was
    on, the rotation goes on, and the next list starts whole."""
    page = _recommendations_page(browser, remote_url, phone, theme)

    def look() -> dict[str, Any]:
        return cast(dict[str, Any], page.evaluate(_ALL_RECOMMENDATIONS_JS))

    try:
        light = page.evaluate("document.body.classList.contains('light-theme')")
        assert light == (theme == "light")
        query = page.get_by_role("textbox", name="Search recommendations", exact=True)
        none = page.locator("#meta-recommendations-none")
        step = page.get_by_role("button", name="Next recommendation", exact=True)
        card = page.locator(f"{_RECOMMENDATIONS_LIST} > .recommendation-row:not([inert])")
        on_show = card.locator(".sidebar-panel-name")
        filling = page.locator(_RECOMMENDATIONS_FILL)
        if phone:
            page.locator('.phone-nav-btn[data-screen="info"]').click()
            page.wait_for_selector("#meta-panel.open")
        _check_the_card(card, _MANY_TASKS[0], _MANY_KINDS[0])
        expect(query).to_be_hidden()
        step.click()
        _check_the_card(card, _MANY_TASKS[1], _MANY_KINDS[1])

        _fill_the_window_with_recommendations(page)
        expect(query).to_be_in_viewport(ratio=1)
        expect(query).to_have_value("")
        expect(step).to_be_hidden()
        listed = look()
        assert [listed["rows"], listed["kinds"]] == [_MANY_TASKS, _MANY_KINDS], listed
        assert listed["tops"] == sorted(set(listed["tops"])), listed
        assert [listed["cut"], listed["faults"]] == [[], []], listed
        assert [listed["steps"], listed["scrollTop"]] == [0, 0], listed
        assert listed["scrolls"], listed
        _check_the_card(card.first, _MANY_TASKS[0], _MANY_KINDS[0])
        search = _box(page, "#meta-recommendations-search")
        close = _box(page, "#meta-recommendations .kiss-expand-btn")
        rows = _box(page, _RECOMMENDATIONS_LIST)
        assert search["y"] + search["height"] <= rows["y"] + 0.5, (search, rows)
        # The cards stand in the column of the row over them, which is
        # the search box and, at its end, the button that gives the
        # window back; they are clear of the window's edges, and on a
        # phone each is a row to press.
        assert search["x"] + search["width"] <= close["x"], (search, close)
        column = [round(search["x"]), round(close["x"] + close["width"])]
        assert listed["sides"] == [column] and column[0] > 0, (listed["sides"], column)
        assert listed["low"] >= (44 if phone else 0), listed["low"]
        # A minute on, no card has slid: the rotation rests.
        page.clock.fast_forward(60_000)
        assert look()["sliding"] == 0

        query.fill("PULL 1")
        assert look()["rows"] == _asked(_MANY_TASKS, "pull 1")
        assert len(_asked(_MANY_TASKS, "pull 1")) == 13
        query.fill("  request   37 ")
        assert look()["rows"] == ["Review pull request 37"]
        expect(none).to_be_hidden()
        query.fill("parser zzz")
        assert look()["rows"] == []
        expect(none).to_have_text("No recommendations found")
        expect(none).to_be_in_viewport(ratio=1)

        page.locator("#meta-recommendations-query-clear").click()
        expect(query).to_have_value("")
        expect(query).to_be_focused()
        expect(none).to_be_hidden()
        assert look()["rows"] == _MANY_TASKS
        query.fill("zzz")
        query.press("Escape")
        expect(query).to_have_value("")
        expect(filling).to_have_count(1)
        assert look()["rows"] == _MANY_TASKS
        query.fill("x")
        query.press("Backspace")
        assert look()["rows"] == _MANY_TASKS

        query.fill("parser")
        page.get_by_role("button", name="Close expanded Recommendations", exact=True).click()
        expect(filling).to_have_count(0)
        expect(query).to_be_hidden()
        expect(step).to_be_visible()
        assert look()["rows"] == _MANY_TASKS[1:2]
        page.clock.fast_forward(30_000)
        expect(on_show).to_have_text(_MANY_TASKS[2])
        _fill_the_window_with_recommendations(page)
        expect(query).to_have_value("")
        assert look()["rows"] == _MANY_TASKS
        # In an empty box Escape is the panel's: the window is given back.
        query.press("Escape")
        expect(filling).to_have_count(0)
    finally:
        page.close()


# Deliver the reply *data* and say, in that step, how many boxes the
# line that says a search found no task has left and whether it is
# out of reach.
_NO_MATCH_LINE_AFTER_JS = """data => {
  window.dispatchEvent(new MessageEvent('message', {data}));
  const line = document.getElementById('meta-recommendations-none');
  return [line.getClientRects().length, line.inert];
}"""


@pytest.mark.parametrize("phone", [False, True], ids=["desktop", "phone"])
def test_a_reply_changes_the_list_of_all_recommendations_in_place_and_a_row_opens_its_task(
    browser: Browser, remote_url: str, phone: bool,
) -> None:
    """A reply that arrives while the sub panel fills the window
    changes the list and keeps the search text, the scroll position
    and the keyboard: on the row that had it, also where that row
    moves in the list, and in the search box when the row is gone.  A
    click, Enter or Space on a row tells the daemon the row's place in
    the whole list and the whole list's length, whatever the search
    left, opens a new chat with the task in its message box and gives
    the window back: to the card, which is on the task it was on,
    wherever the replies put that task.  Without a task the panel says
    what the card says; the search box stays, and the keyboard in it,
    and the tasks that come next are listed from where the reader was
    in the list, unless the search was changed meanwhile."""
    page = _recommendations_page(browser, remote_url, phone)

    def look() -> dict[str, Any]:
        return cast(dict[str, Any], page.evaluate(_ALL_RECOMMENDATIONS_JS))

    def reply(tasks: list[str]) -> dict[str, Any]:
        _deliver(page, {"type": "recommendations", "generatedAt": 2, "tasks": tasks})
        return look()

    def row(task: str) -> Locator:
        """The row of *task* in the list (a row that left fades out as a copy beside it)."""
        return page.locator(f'{_RECOMMENDATIONS_LIST} > .recommendation-row[data-task="{task}"]')

    try:
        query = page.get_by_role("textbox", name="Search recommendations", exact=True)
        filling = page.locator(_RECOMMENDATIONS_FILL)
        on_show = page.locator(
            f"{_RECOMMENDATIONS_LIST} > .recommendation-row:not([inert]) > .sidebar-panel-name"
        )
        # The card is on its second task when the sub panel takes the window.
        page.clock.fast_forward(30_000)
        expect(on_show).to_have_text(_MANY_TASKS[1])
        _fill_the_window_with_recommendations(page)
        query.fill("review")
        assert len(look()["rows"]) == 37
        page.evaluate(f"document.querySelector('{_RECOMMENDATIONS_LIST}').scrollTop = 300")
        held = "Review pull request 20"
        row(held).evaluate("row => row.focus({preventScroll: true})")
        assert [look()["scrollTop"], look()["focused"]] == [300, held]

        # A task under the rows in view left, and one more ends the list.
        tasks = [task for task in _MANY_TASKS if task != "Review pull request 36"]
        tasks.append("Review the notes")
        after = reply(tasks)
        assert after["rows"] == _asked(tasks, "review"), after
        assert [after["query"], after["focused"], after["scrollTop"]] == ["review", held, 300]
        # A task over the row with the keyboard left: the row moves up.
        tasks.remove("Review pull request 5")
        after = reply(tasks)
        assert after["rows"] == _asked(tasks, "review"), after
        assert [after["query"], after["focused"]] == ["review", held], after
        assert 0 < after["scrollTop"] <= 300, after
        # The row with the keyboard left.
        tasks.remove(held)
        after = reply(tasks)
        assert after["rows"] == _asked(tasks, "review"), after
        assert [after["query"], after["focused"]] == ["review", "meta-recommendations-query"]
        # A task came first: the card's task is the third now.
        tasks.insert(0, "Write the release notes")
        assert reply(tasks)["rows"] == _asked(tasks, "review")

        presses: list[tuple[str, Callable[[Locator], None]]] = [
            ("Review pull request 37", lambda target: target.click()),
            ("Review pull request 3", lambda target: target.press("Enter")),
            (tasks[0], lambda target: target.press("Space")),
        ]
        for task, press in presses:
            _fill_the_window_with_recommendations(page)
            query.fill(task)
            left = look()["rows"]
            assert left == _asked(tasks, task) and task in left and len(left) < len(tasks), left
            posted = page.evaluate("window.__posted.length")
            press(row(task))
            expect(filling).to_have_count(0)
            expect(on_show).to_have_text(_MANY_TASKS[1])
            expect(page.locator("#task-input")).to_have_value(task)
            assert page.evaluate(
                "from => window.__posted.slice(from)"
                ".filter(m => m.type === 'recommendationClicked')",
                posted,
            ) == [{
                "type": "recommendationClicked", "task": task,
                "position": tasks.index(task) + 1, "shown": len(tasks),
            }]
            # The message box asks for the keyboard again 100 and 300ms
            # after its chat opened (focusInputWithRetry), which takes
            # it from a row: that time is over before the sub panel
            # fills the window again.
            page.clock.fast_forward(1_000)

        # A reply without a task leaves the keyboard in the search box,
        # with what was typed; one with the machine's error, which
        # takes the row that has the keyboard, hands it to the box.
        _fill_the_window_with_recommendations(page)
        query.fill("review")
        page.evaluate(f"document.querySelector('{_RECOMMENDATIONS_LIST}').scrollTop = 300")
        without = {"type": "recommendations", "generatedAt": 0, "tasks": []}
        _deliver(page, without)
        empty = page.locator("#meta-recommendations-empty")
        expect(empty).to_have_text(_NO_RECOMMENDATIONS)
        expect(empty).to_be_in_viewport(ratio=1)
        expect(query).to_be_focused()
        expect(query).to_have_value("review")
        expect(page.locator("#meta-recommendations-none")).to_be_hidden()
        assert reply(tasks)["scrollTop"] == 300
        row(tasks[-1]).focus()
        end = look()["scrollTop"]
        assert end > 300, end
        _deliver(page, {"type": "recommendations", "tasks": tasks, "error": "The machine is away"})
        failed = page.locator("#meta-recommendations-status")
        expect(failed).to_have_text("The machine is away")
        expect(failed).to_be_in_viewport(ratio=1)
        expect(query).to_be_focused()
        expect(filling).to_have_count(1)
        after = reply(tasks)
        assert [after["scrollTop"], after["query"]] == [end, "review"], after
        _deliver(page, without)
        query.fill("pull")
        assert reply(tasks)["scrollTop"] == 0

        # A search that finds no task says so in a line over the list.
        # The reply that brings a task for it takes the line in its
        # step: nothing of the line is in the way of the row it brings.
        query.fill("zzz")
        none = page.locator("#meta-recommendations-none")
        expect(none).to_have_text("No recommendations found")
        tasks.append("Fix the zzz parser")
        gone = page.evaluate(
            _NO_MATCH_LINE_AFTER_JS, {"type": "recommendations", "generatedAt": 2, "tasks": tasks}
        )
        assert gone == [0, False], gone
        assert look()["rows"] == ["Fix the zzz parser"]
    finally:
        page.close()


# The Recommendations body: the tasks whose cards show (a card sliding
# out is visible only while it slides, so it does not count), the
# tasks of all the cards, in the list's order, and of those the <
# button brought back although the list holds them no more; for the <
# and the > button whether it is disabled, its visibility and its
# width; the animation each card runs, the body's middle and height,
# the cards' heights and how many different tops they have (one: they
# fill a grid cell), and what the message box and the keyboard focus
# hold.
_RECOMMENDATIONS_JS = """
() => {
  const panel = document.getElementById('meta-panel');
  const list = document.getElementById('meta-recommendations-list');
  const rows = Array.from(list.children);
  const box = list.getBoundingClientRect();
  return {
    shown: rows.filter(r => getComputedStyle(r).visibility === 'visible'
                            && !r.classList.contains('recommendation-out'))
      .map(r => r.dataset.task),
    tasks: rows.map(r => r.dataset.task),
    past: rows.filter(r => r.classList.contains('recommendation-past')).map(r => r.dataset.task),
    steps: Array.from(document.querySelectorAll('.recommendation-step'), step =>
      [step.disabled, getComputedStyle(step).visibility, step.getBoundingClientRect().width]),
    slides: rows.map(r => getComputedStyle(r).animationName),
    middle: [box.left + box.width / 2, box.top + box.height / 2],
    bodyHeight: box.height,
    cardHeights: rows.map(r => r.getBoundingClientRect().height),
    tops: new Set(rows.map(r => Math.round(r.getBoundingClientRect().top))).size,
    scrolls: list.scrollHeight > list.clientHeight + 1,
    sectionHeight:
      document.getElementById('meta-recommendations-body').getBoundingClientRect().height,
    panelOverflows: panel.scrollHeight > panel.clientHeight,
    focused: document.activeElement.dataset.task || document.activeElement.id
      || document.activeElement.getAttribute('aria-label'),
    composer: document.getElementById('task-input').value,
  };
}
"""

# The slide of the card with the given task, held a tenth of the way
# in: whether the card is in sight and how far it is off its place
# (px; to the right is positive).
_HOLD_SLIDE_JS = """
task => {
  const row = Array.from(document.querySelectorAll('.recommendation-row'))
    .find(r => r.dataset.task === task);
  const [slide] = row.getAnimations();
  slide.pause();
  slide.currentTime = slide.effect.getComputedTiming().duration / 10;
  const style = getComputedStyle(row);
  return {visible: style.visibility === 'visible',
          shift: new DOMMatrix(style.transform).m41};
}
"""

# The slides under way, held at every hundredth of their time one
# after the other: how many they are, what of the cards is painted
# under the two buttons of the card's corner at any of them (the
# hundredth and the part's class, for the icon, the kind's name, the
# arrow and the sentence of every card), and the farthest a card is
# off its place (px).  The slides are left held, not ended.
_SLIDES_UNDER_THE_BUTTONS_JS = """
() => {
  const list = document.getElementById('meta-recommendations-list');
  const tools = document.querySelector('#meta-recommendations .recommendation-tools')
    .getBoundingClientRect();
  const clip = list.getBoundingClientRect();
  const slides = list.getAnimations({subtree: true});
  const under = [];
  let travel = 0;
  for (let share = 0; share < 100; share++) {
    for (const slide of slides) {
      slide.pause();
      slide.currentTime = slide.effect.getComputedTiming().duration * share / 100;
    }
    for (const row of list.children) {
      const card = getComputedStyle(row);
      travel = Math.max(travel, Math.abs(new DOMMatrix(card.transform).m41));
      for (const part of row.querySelectorAll('.recommendation-icon, .recommendation-kind,'
          + ' .recommendation-go, .sidebar-panel-name')) {
        const box = part.getBoundingClientRect();
        const style = getComputedStyle(part);
        if (style.visibility === 'visible' && card.opacity * style.opacity > 0
            && Math.max(box.left, clip.left) < tools.right
            && tools.left < Math.min(box.right, clip.right)
            && box.top < tools.bottom && tools.top < box.bottom) {
          under.push([share, part.className]);
        }
      }
    }
  }
  return {slides: slides.length, under, travel};
}
"""

# End the slides of the Recommendations cards: the tasks of the cards
# in sight afterwards, and how many cards are off their place.
_END_SLIDES_JS = """
() => {
  const list = document.getElementById('meta-recommendations-list');
  for (const slide of list.getAnimations({subtree: true})) slide.finish();
  const rows = Array.from(list.children);
  return {
    visible: rows.filter(r => getComputedStyle(r).visibility === 'visible')
      .map(r => r.dataset.task),
    moved: rows.filter(r => getComputedStyle(r).transform !== 'none').length,
  };
}
"""


def test_recommendations_show_one_card_at_a_time_and_the_next_every_30_seconds(
    browser: Browser, remote_url: str
) -> None:
    """Every task's card fills the one cell of the Recommendations body,
    which keeps its share however long the task. The next card
    slides in every 30 seconds as the one before slides out, unless
    the pointer is over the card or a step button, or the keyboard
    focus on one of them.  The < button brings back the task that was
    on show before the one on show, sliding the other way, also one
    the list holds no more, and is away, in the room it keeps, while
    there is none; the > button shows the next and is away while the
    task on show is the last there is.  A task the rotation took
    off show is kept one turn and then leaves the list.  The list clips the sliding
    cards at its sides, and under prefers-reduced-motion the slide
    takes no time.  A card off show takes neither the focus nor a
    click. A task taller than its share scrolls within the list, and
    a card that is no taller than the list may be shows whole in a
    window too short for a quarter of the panel to hold it."""
    short, long = "Fix the parser", ("Review the open pull requests and " * 6).strip()
    words, more = ("word " * 900).strip(), ("more " * 900).strip()
    page = _open_page(browser, remote_url, 1400)

    def look() -> dict[str, Any]:
        return cast(dict[str, Any], page.evaluate(_RECOMMENDATIONS_JS))

    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        # From here on only run_for moves the page's time.
        page.clock.install(time=0)
        page.clock.pause_at(60)
        _deliver(page, {"type": "recommendations", "generatedAt": 1, "tasks": [short, long]})
        first = look()
        assert [first["shown"], first["tops"]] == [[short], 1], first
        assert first["slides"] == ["none", "none"], first
        # No task was on show before the first: the < button is away,
        # in the room it has when it is there, as the > button is.
        room = first["steps"][0][2]
        away, there = [True, "hidden", room], [False, "visible", room]
        assert first["steps"] == [away, there] and room > 0, first
        # Both cards fit the same body, despite the different text lengths.
        assert first["cardHeights"] == [first["bodyHeight"]] * 2 and first["bodyHeight"] > 100
        assert page.evaluate(
            "getComputedStyle(document.getElementById('meta-recommendations-list')).overflowX"
        ) == "hidden"
        # A slide takes 0.36 s of real time, which the page's clock does
        # not hold; a minute here, so the test can look at one under way.
        duration = "getComputedStyle(document.documentElement).getPropertyValue('--dur-slide')"
        assert page.evaluate(duration).strip() == "0.36s"
        page.evaluate("document.documentElement.style.setProperty('--dur-slide', '60s')")
        page.clock.run_for(29_999)
        assert look()["shown"] == [short]
        page.clock.run_for(1)
        second = look()
        assert second["shown"] == [long], second
        assert second["slides"] == [
            "recommendation-slide-out", "recommendation-slide-in",
        ], second
        assert second["steps"] == [there, there], second
        assert second["bodyHeight"] == first["bodyHeight"], (first, second)
        # The two buttons in the card's corner stay where they are, and
        # at no time of the slide is anything of a card painted under
        # them: what heads the card that comes from their side shows
        # once it is past them.
        walked = page.evaluate(_SLIDES_UNDER_THE_BUTTONS_JS)
        assert walked["under"] == [] and walked["travel"] > 100, walked
        # Under way, both cards are in sight: the old one on its way out
        # to the left, the new one coming from the right.  At the end
        # the new one is alone, in its place.
        leaving = page.evaluate(_HOLD_SLIDE_JS, short)
        coming = page.evaluate(_HOLD_SLIDE_JS, long)
        assert leaving["visible"] and leaving["shift"] < -10, leaving
        assert coming["visible"] and coming["shift"] > 10, coming
        assert page.evaluate(_END_SLIDES_JS) == {"visible": [long], "moved": 0}
        # The < button brings the task before back: it comes from the
        # left as the one on show leaves to the right.  The > button
        # steps forward the way the rotation does.
        page.locator(".recommendation-step[data-step='-1']").click()
        stepped = look()
        assert [stepped["shown"], stepped["steps"]] == [[short], [away, there]], stepped
        # What heads the card that leaves towards the two buttons is
        # gone at once: nothing passes under them this way either.
        walked = page.evaluate(_SLIDES_UNDER_THE_BUTTONS_JS)
        assert walked["under"] == [] and walked["travel"] > 100, walked
        back, gone = page.evaluate(_HOLD_SLIDE_JS, short), page.evaluate(_HOLD_SLIDE_JS, long)
        assert back["visible"] and back["shift"] < -10, back
        assert gone["visible"] and gone["shift"] > 10, gone
        assert page.evaluate(_END_SLIDES_JS) == {"visible": [short], "moved": 0}
        page.locator(".recommendation-step[data-step='1']").click()
        assert look()["shown"] == [long]
        assert page.evaluate(_HOLD_SLIDE_JS, long)["shift"] > 10
        assert page.evaluate(_END_SLIDES_JS) == {"visible": [long], "moved": 0}
        # A folded card, whose one line is its sentence, does not
        # travel: the card before shows up where the other goes, and
        # nothing is under the buttons then either.  Unfolded again,
        # the next card slides in as it did.
        fold = page.locator("#meta-recommendations .meta-section-toggle")
        for folded, step, shown in ((True, -1, short), (False, 1, long)):
            fold.click()
            page.clock.run_for(100)
            page.wait_for_function(_PANEL_AT_REST_JS, polling=30)
            page.locator(f".recommendation-step[data-step='{step}']").click()
            walked = page.evaluate(_SLIDES_UNDER_THE_BUTTONS_JS)
            assert walked["under"] == [] and walked["slides"], walked
            assert (walked["travel"] == 0) == folded, walked
            assert page.evaluate(_END_SLIDES_JS) == {"visible": [shown], "moved": 0}
        # The pointer over the body (it is on the > button, then on the
        # card) keeps the task; so does the keyboard focus on the card
        # or on a step button.  Tab takes it from the card over the two
        # buttons in the card's corner (the one that folds the card,
        # the one that has the section fill the window) to the >
        # button, not to the card off show, and then out of the body,
        # to the first button of the strip under the sections (the one
        # that reloads the app).
        page.clock.run_for(30_000)
        assert look()["shown"] == [long]
        page.mouse.move(*first["middle"])
        page.clock.run_for(30_000)
        assert look()["shown"] == [long]
        page.mouse.move(10, 10)
        page.locator(".recommendation-row:not([inert])").focus()
        page.clock.run_for(30_000)
        held = look()
        assert [held["shown"], held["focused"]] == [[long], long], held
        for corner_button in ("Collapse the recommendation", "Expand Recommendations"):
            page.keyboard.press("Tab")
            assert look()["focused"] == corner_button
        page.keyboard.press("Tab")
        page.clock.run_for(30_000)
        held = look()
        assert [held["shown"], held["focused"]] == [[long], "Next recommendation"], held
        page.keyboard.press("Tab")
        assert look()["focused"] == "app-refresh-btn"
        # The short task, which the first turn took off show, was kept
        # for one turn (the turns held above were none) and now leaves
        # the list: the long one stays, alone, and nothing turns more.
        page.clock.run_for(30_000)
        alone = look()
        assert [alone["shown"], alone["tops"]] == [[long], 1], alone
        assert [alone["tasks"], alone["steps"]] == [[long], [there, away]], alone
        page.clock.run_for(60_000)
        assert look()["shown"] == [long]
        # The < button still leads to the short task, which was on show
        # before the long one: it has a card again, the list's last, with
        # nothing to go back to.  Pressed with the keyboard, the button
        # goes with the keyboard on it, which the card gets.  The >
        # button leads forth to the long task, the last there is, and
        # goes the same way.
        page.locator(".recommendation-step[data-step='-1']").press("Enter")
        past = look()
        assert [past["shown"], past["tasks"]] == [[short], [long, short]], past
        assert [past["past"], past["steps"], past["focused"]] == [[short], [away, there], short]
        assert page.evaluate(_HOLD_SLIDE_JS, short)["shift"] < -10
        assert page.evaluate(_END_SLIDES_JS) == {"visible": [short], "moved": 0}
        # The list that fills the window holds the tasks listed, not
        # the one brought back; back at its size the sub panel is on
        # the card it was on, which takes a press once the window has
        # changed hands.
        _fill_the_window_with_recommendations(page)
        assert page.evaluate(_ALL_RECOMMENDATIONS_JS)["rows"] == [long]
        page.get_by_role("button", name="Close expanded Recommendations", exact=True).click()
        expect(page.locator(_RECOMMENDATIONS_FILL)).to_have_count(0)
        page.locator(".recommendation-row:not([inert])").click(trial=True)
        back_small = look()
        assert [back_small["shown"], back_small["steps"]] == [[short], [away, there]], back_small
        page.locator(".recommendation-step[data-step='1']").press("Enter")
        again = look()
        assert [again["shown"], again["steps"], again["focused"]] == [[long], [there, away], long]
        assert page.evaluate(_END_SLIDES_JS) == {"visible": [long], "moved": 0}
        # A reply that lists the short task again, twice: the task has
        # one card, a card of the list, the first, which comes on show.
        _deliver(
            page, {"type": "recommendations", "generatedAt": 2, "tasks": [short, long, short]}
        )
        listed = look()
        assert [listed["shown"], listed["tasks"], listed["past"]] == [[short], [short, long], []]
        # Once the slide is over the long card lies over the short one,
        # hidden: a click there opens the one on show.
        assert page.evaluate(_END_SLIDES_JS) == {"visible": [short], "moved": 0}
        page.mouse.click(*first["middle"])
        assert look()["composer"] == short
        # A long task scrolls within its section, capped at 33vh even after resizing.
        _deliver(page, {"type": "recommendations", "generatedAt": 1, "tasks": [words, more]})
        capped = look()
        assert capped["scrolls"] and not capped["panelOverflows"], capped
        assert capped["bodyHeight"] == pytest.approx(
            min(capped["sectionHeight"], 900 * 0.33), abs=0.5
        ), capped
        page.set_viewport_size({"width": 1400, "height": 400})
        # Let the resize observer and its layout frames run on the paused clock.
        page.clock.run_for(100)
        page.wait_for_function(_PANEL_AT_REST_JS, polling=30)
        cut = look()
        assert cut["scrolls"] and not cut["panelOverflows"], cut
        assert cut["bodyHeight"] == pytest.approx(
            min(cut["sectionHeight"], 400 * 0.33), abs=0.5
        ), cut
        # The two buttons in the card's corner stand on the card.  The
        # text of a card that is scrolled passes under them: they have
        # a ground of their own for as long as it does.
        tools = page.locator("#meta-recommendations .recommendation-tools")
        ground = "el => getComputedStyle(el).backgroundColor"
        expect(tools).not_to_contain_class("over-text")
        bare = tools.evaluate(ground)
        scroll_top = "document.getElementById('meta-recommendations-list').scrollTop"
        assert page.evaluate(f"{scroll_top} = 300, {scroll_top}") == 300
        expect(tools).to_contain_class("over-text")
        grounds = [bare, tools.evaluate(ground)]
        assert grounds[0] == "rgba(0, 0, 0, 0)" and grounds[1].startswith("rgb("), grounds
        page.clock.run_for(30_000)
        assert page.evaluate(scroll_top) == 0 and look()["shown"] == [more]
        expect(tools).not_to_contain_class("over-text")
        page.evaluate("document.documentElement.style.removeProperty('--dur-slide')")
        page.emulate_media(reduced_motion="reduce")
        assert page.evaluate(duration).strip() == "0s"
        # Two one-line tasks in a window that is 340px high: their
        # card needs more than the quarter of the panel the section
        # has there, and shows whole all the same.  The Apps over it
        # give the difference up and scroll.
        page.set_viewport_size({"width": 1400, "height": 340})
        _deliver(
            page, {"type": "recommendations", "generatedAt": 3, "tasks": [short, "Check the logs"]}
        )
        page.clock.run_for(100)
        page.wait_for_function(_PANEL_AT_REST_JS, polling=30)
        whole = look()
        assert not whole["scrolls"] and not whole["panelOverflows"], whole
        assert whole["cardHeights"] == [whole["bodyHeight"]] * 2, whole
        apps = _box(page, _APPS_BODY)
        assert whole["sectionHeight"] > (apps["height"] + whole["sectionHeight"]) / 4 + 2, whole
    finally:
        page.close()


# The Task Info line of the chat: where it stands (its parent's id and
# whether the box before it is the task's text), whether it is open,
# where its header, its body, the progress and its parts (the refresh
# button, the status line, the time left, the report) and the list
# under them lie (null for one that has no box), where the body's
# content starts and ends (inside its padding), where the chat lies
# and which of the two scrolls, and of the side panel: the sections
# that show something (a section is `display: contents`), each by the
# name it has for assistive technology, the header bars it shows
# (none: no section has one), its separators and its open sections.
_PROGRESS_JS = """
() => {
  const box = selector => {
    const el = document.querySelector(selector);
    if (!el.getClientRects().length) return null;
    const r = el.getBoundingClientRect();
    return {top: r.top, bottom: r.bottom, left: r.left, right: r.right};
  };
  const shown = el => el.getClientRects().length > 0;
  const scrolls = el => el.scrollHeight > el.clientHeight + 1;
  const line = document.getElementById('task-info');
  const body = document.getElementById('task-info-body');
  const before = line.previousElementSibling;
  const padding = getComputedStyle(body);
  return {
    parent: line.parentElement.id,
    afterTaskText: !!before && before.classList.contains('task-panel'),
    expanded: line.querySelector('.tc-h').getAttribute('aria-expanded'),
    header: box('#task-info > .tc-h'),
    refresh: box('#meta-info-refresh'),
    body: box('#task-info-body'),
    contentTop: body.getBoundingClientRect().top + parseFloat(padding.paddingTop),
    contentBottom: body.getBoundingClientRect().bottom - parseFloat(padding.paddingBottom),
    progress: box('#meta-info'),
    status: box('#meta-info-status'),
    eta: box('#meta-info-eta'),
    report: box('#meta-info-content'),
    list: box('#meta-list'),
    chat: box('#output'),
    bodyScrolls: scrolls(body),
    chatScrolls: scrolls(document.getElementById('output')),
    sections: Array.from(document.querySelectorAll('#meta-panel > .meta-section'))
      .filter(s => Array.from(s.children).some(shown)).map(s => s.getAttribute('aria-label')),
    headers: Array.from(document.querySelectorAll(
      '#meta-panel :is(.meta-section-hdr, .sidebar-hdr)'))
      .filter(shown).map(h => h.textContent.trim()),
    separators: Array.from(document.querySelectorAll('#meta-panel > .meta-section-resizer'))
      .filter(shown).length,
    open: Array.from(
      document.querySelectorAll('#meta-panel > .meta-section:not(.collapsed)'), s => s.id),
  };
}
"""

# The task's refresh button in the Task Info line: whether a tap on
# each edge of its face lands on it.
_REFRESH_TAKES_TAP_JS = """
() => {
  const refresh = document.getElementById('meta-info-refresh');
  const r = refresh.getBoundingClientRect();
  const hits = (x, y) => refresh.contains(document.elementFromPoint(x, y));
  return r.width > 0
    && hits(r.left + 1, r.top + r.height / 2) && hits(r.right - 1, r.top + r.height / 2)
    && hits(r.left + r.width / 2, r.top + 1) && hits(r.left + r.width / 2, r.bottom - 1);
}
"""


def test_the_task_progress_sits_over_the_list_in_the_task_info_body(
    browser: Browser, remote_url: str, first_title: str
) -> None:
    """The running task's progress is in the chat, not in the side
    panel: its status line, the time left and the report are the first
    things in the body of the task's Task Info line, the list of the
    task's properties follows them, and the chat scrolls all of it
    with the rest of the transcript.  Its refresh button stands at the
    progress's top right corner.  The task that starts leaves the side
    panel as it was.  Compact mode leaves the progress to its Live
    card, and once the task is over the line stays, open to the list
    alone.  A chat with no task yet has the line folded at the head
    of its welcome page."""
    page = _open_page(browser, remote_url, 1200)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        # Without a task the line heads the welcome page, folded, and
        # both side panel sections are open, neither under a header:
        # the separator is all that stands between them.
        idle = page.evaluate(_PROGRESS_JS)
        assert [idle["parent"], idle["expanded"]] == ["welcome", "false"], idle
        assert idle["header"] is not None and idle["body"] is None, idle
        assert idle["sections"] == [first_title, "Recommendations"], idle
        assert [idle["headers"], idle["separators"]] == [[], 1], idle
        assert idle["open"] == ["meta-launcher-section", "meta-recommendations"], idle

        now = int(datetime.datetime.now().timestamp() * 1000)
        _show_task_update(
            page, _LONG_REPORT, updatedAt=now, etaAt=now + 720_000,
            etaLowAt=now + 480_000, etaHighAt=now + 1_200_000,
        )
        geo = page.evaluate(_PROGRESS_JS)
        # The line stands in the chat right after the task's text,
        # open, its header over its body.
        assert [geo["parent"], geo["afterTaskText"], geo["expanded"]] == [
            "output", True, "true",
        ], geo
        assert geo["header"]["bottom"] <= geo["body"]["top"], geo
        # The side panel is as it was: no section of the task's, none
        # opened or folded for it.
        side = ("sections", "headers", "separators", "open")
        assert [geo[key] for key in side] == [idle[key] for key in side], (idle, geo)
        # Status, time left, report and list, in that order from the
        # top of the body's content; the list starts a gap under the
        # report.
        assert geo["status"]["top"] == pytest.approx(geo["contentTop"], abs=1), geo
        assert geo["status"]["bottom"] <= geo["eta"]["top"], geo
        assert geo["eta"]["bottom"] <= geo["report"]["top"], geo
        assert 0 < geo["list"]["top"] - geo["report"]["bottom"] <= 24, geo
        # The body is as tall as its content and the chat scrolls it:
        # the long report puts the list under the chat's lower edge.
        assert geo["list"]["bottom"] == pytest.approx(geo["contentBottom"], abs=1), geo
        assert not geo["bodyScrolls"] and geo["chatScrolls"], geo
        assert geo["list"]["top"] > geo["chat"]["bottom"], geo
        # The refresh button stands at the progress's top right
        # corner, the status line ending short of it.
        assert geo["refresh"]["top"] == pytest.approx(geo["progress"]["top"], abs=1), geo
        assert geo["refresh"]["right"] == pytest.approx(geo["progress"]["right"], abs=1), geo
        assert 0 < geo["refresh"]["left"] - geo["status"]["right"] <= 12, geo
        assert page.evaluate(_REFRESH_TAKES_TAP_JS), "the button's whole face takes the tap"

        # Scrolled to its end the chat shows the list's last row, the
        # progress gone over its upper edge.
        page.evaluate(
            "() => { const chat = document.getElementById('output');"
            " chat.scrollTop = chat.scrollHeight; }"
        )
        end = page.evaluate(_PROGRESS_JS)
        assert end["chat"]["top"] < end["list"]["bottom"] <= end["chat"]["bottom"], end
        assert end["status"]["bottom"] < end["chat"]["top"], end

        # The line's header folds the progress with the list.
        header = page.locator("#task-info > .tc-h")
        header.click()
        folded = page.evaluate(_PROGRESS_JS)
        assert [folded["expanded"], folded["progress"], folded["list"]] == [
            "false", None, None,
        ], folded
        assert folded["header"] is not None and not folded["chatScrolls"], folded
        header.click()
        assert page.evaluate(_PROGRESS_JS)["progress"] is not None

        # In compact mode the Live card of the chat tells the progress:
        # the open line shows the list alone, until the mode is off.
        toggle_compact = "() => document.getElementById('compact-btn').click()"
        page.evaluate(toggle_compact)
        compact = page.evaluate(_PROGRESS_JS)
        assert compact["expanded"] == "true" and compact["progress"] is None, compact
        assert compact["list"]["top"] == pytest.approx(compact["contentTop"], abs=1), compact
        page.evaluate(toggle_compact)
        assert page.evaluate(_PROGRESS_JS)["progress"] is not None

        # The task ends: the progress and its button go, and the line
        # stays where it stood, open, the list at the body's top.
        _deliver(page, {"type": "status", "running": False})
        ended = page.evaluate(_PROGRESS_JS)
        assert [ended["parent"], ended["afterTaskText"], ended["expanded"]] == [
            "output", True, "true",
        ], ended
        assert ended["progress"] is None and ended["refresh"] is None, ended
        assert ended["list"]["top"] == pytest.approx(ended["contentTop"], abs=1), ended
    finally:
        page.close()


# Switch to the tab *id* and say, before any reply can arrive, what the
# progress block shows and the token of the poll the switch sent.
_SWITCH_AND_LOOK_JS = """id => {
  window._testApi.switchToTab(id);
  const poll = window.__posted.filter(m => m.type === 'getTaskUpdate').pop();
  return {
    report: document.getElementById('meta-info-content').textContent,
    status: document.getElementById('meta-info-status').textContent,
    token: poll && poll.token,
  };
}"""


def test_a_switch_back_to_a_running_task_shows_its_progress_at_once(
    browser: Browser, remote_url: str
) -> None:
    """The page keeps the last progress report of each running task: a
    switch back to its tab shows how far the task got the moment the
    tab is on screen, while the poll the switch sends is on its way,
    instead of a block that waits for the task's first report.  A report
    the daemon says no longer exists is forgotten."""
    page = _open_page(browser, remote_url, 1200)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        # Held up: the shim's next failed attempt to reach a daemon would
        # report it down, and a page whose daemon is down asks for no
        # task's progress (requestTaskUpdate, sayTaskSeen): a switch
        # below would then send no poll, and the answer delivered after
        # it would be to an earlier one.
        _hold_the_daemon_up(page)
        now = int(datetime.datetime.now().timestamp() * 1000)
        _show_task_update(page, "<p>Parser audited, fixing the lexer</p>", updatedAt=now)
        running = page.evaluate("() => window._testApi.getActiveTabId()")
        # The tab learns its task from the task's events.
        _deliver(page, {"type": "tool_call", "name": "Read", "path": "/w/a.py",
                        "taskId": "task-1", "tabId": running})
        page.evaluate("() => window._testApi.createNewTab()")
        idle = page.evaluate("() => window._testApi.getActiveTabId()")
        assert idle != running
        assert page.evaluate(
            "() => document.getElementById('meta-info-content').textContent"
        ) == ""

        back = page.evaluate(_SWITCH_AND_LOOK_JS, running)
        assert "Parser audited, fixing the lexer" in back["report"], back
        assert back["status"].startswith("Updated "), back
        # The daemon is still asked: its reply has the last word.
        _deliver(page, {
            "type": "taskUpdate", "tabId": running, "token": back["token"],
            "taskId": "", "exists": False, "sig": "",
        })
        assert page.evaluate(
            "() => document.getElementById('meta-info-content').textContent"
        ) == ""
        page.evaluate("id => window._testApi.switchToTab(id)", idle)
        gone = page.evaluate(_SWITCH_AND_LOOK_JS, running)
        assert gone["report"] == "" and gone["token"] != back["token"], gone
    finally:
        page.close()


def test_oversized_drag_keeps_both_sections_accessible_in_a_short_window(
    browser: Browser, two_sections_url: str,
) -> None:
    """Even a persisted drag cannot hide the Recommendations body, nor
    the two buttons in the corner of its card."""
    page = _open_sidebar(browser, two_sections_url, 1280, 900)
    try:
        _drag_separator_by(page, 2000)
        divider = _section_resizer(page)
        assert divider.get_attribute("aria-valuenow") == divider.get_attribute("aria-valuemax")
        assert _body_heights(page)[1] > 40
        page.set_viewport_size({"width": 1200, "height": 360})
        reload_retrying_network_change(page)
        _suggest_a_task(page)
        for name in ("Collapse the recommendation", "Expand Recommendations"):
            expect(page.get_by_role("button", name=name, exact=True)).to_be_in_viewport(ratio=1)
        apps, recommendations = _body_heights(page)
        assert min(apps, recommendations) > 40
        assert page.locator(_APPS_BODY).evaluate("grid => grid.scrollHeight > grid.clientHeight")
        _check_the_strip_ends_the_panel(page)
    finally:
        page.close()


def test_phone_drawer_controls_clear_the_close_and_refresh_buttons(
    browser: Browser, remote_url: str,
) -> None:
    """In the drawer of a narrow window the Apps search box, the
    panel's first row, ends short of the drawer's close button and each
    takes its own press.  The close button closes the drawer, and the
    refresh button of a task's progress takes a tap on its whole face."""
    page = _open_page(browser, remote_url, 500)
    try:
        page.locator("#meta-drawer-btn").click()
        expect(page.locator("#meta-panel.open")).to_be_in_viewport(ratio=1)
        page.wait_for_function(_PANEL_AT_REST_JS)
        expect(page.locator("#meta-close")).to_be_visible()
        _check_the_search_box_heads_the_panel(page)
        page.locator("#meta-close").click()
        expect(page.locator("#meta-panel")).not_to_be_in_viewport()
        _show_task_update(page, _LONG_REPORT)
        assert page.evaluate(_REFRESH_TAKES_TAP_JS)
    finally:
        page.close()


def test_long_error_status_scrolls_instead_of_pushing_the_report_out(
    browser: Browser, remote_url: str
) -> None:
    """A long agent error fills the status line of the task's progress;
    the status is capped and scrolls, so in a short window the report
    under it still starts inside the chat once the Task Info line that
    holds the two is scrolled to the chat's top."""
    page = _open_page(browser, remote_url, 1200, height=400)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        _show_task_update(page, _LONG_REPORT, error="task-update agent failed: " + "x" * 800)
        state = page.evaluate(
            """
            () => {
              const box = sel => document.querySelector(sel).getBoundingClientRect();
              document.querySelector('#task-info > .tc-h').scrollIntoView({block: 'start'});
              const status = document.getElementById('meta-info-status');
              const body = document.getElementById('task-info-body');
              return {
                statusScrolls: status.scrollHeight > status.clientHeight + 1,
                statusTop: box('#meta-info-status').top,
                reportTop: box('#meta-info-content').top,
                contentTop: box('#task-info-body').top
                  + parseFloat(getComputedStyle(body).paddingTop),
                headerTop: box('#task-info > .tc-h').top,
                chatTop: box('#output').top,
                chatBottom: box('#output').bottom,
              };
            }
            """
        )
        assert state["statusScrolls"] is True, state
        assert state["statusTop"] == pytest.approx(state["contentTop"], abs=1), state
        # The line's header is in the chat, the capped status under it,
        # and the chat shows two lines of the report at least.
        assert state["chatTop"] <= state["headerTop"] < state["statusTop"], state
        assert state["reportTop"] < state["chatBottom"] - 30, state
    finally:
        page.close()


# Forty apps (one connected, one whose check failed): more rows than
# the panel can show, so the Apps body must scroll.
_APPS = [
    {"name": f"app{i:02d}", "label": f"App {i:02d}", "authenticated": i == 7, "error": ""}
    for i in range(38)
] + [
    {"name": "slack", "label": "Slack", "authenticated": False, "error": ""},
    {"name": "matrix", "label": "Matrix", "authenticated": None, "error": "TimeoutError: slow"},
]


# The Skills app's three replies: the skills the agent can use
# (`skills`), a search of the registry (`skillSearch`: one skill to add,
# one already there) and a check that asks for a person's review
# (`skillInstall`).
_SKILLS: dict[str, object] = {
    "type": "skills", "error": "",
    "skills": [
        {"name": "pdf", "description": "Read, fill and write PDF files.", "source": "bundled"},
        {
            "name": "web-design", "source": "user",
            "description": "Guidelines for the layout, type and colour of a web page. " * 4,
        },
    ],
}
_SKILL_SEARCH: dict[str, object] = {
    "type": "skillSearch", "query": "design", "error": "",
    "results": [
        {
            "id": "acme/skills/frontend-design", "name": "frontend-design",
            "source": "acme/skills", "installs": 233480, "installed": False,
            "url": "https://skills.example/acme/skills/frontend-design",
        },
        {
            "id": "acme/skills/pdf", "name": "pdf", "source": "acme/skills",
            "installs": 1200, "installed": True,
            "url": "https://skills.example/acme/skills/pdf",
        },
    ],
}
_SKILL_REVIEW: dict[str, object] = {
    "type": "skillInstall", "id": "acme/skills/frontend-design", "status": "review",
    "name": "frontend-design", "message": "The check found something to look at first.",
    "findings": [{
        "severity": "medium", "rule": "network", "file": "scripts/setup.sh", "line": 12,
        "message": "Downloads and runs a script.",
    }],
}


# The newest day of every spend report here: tomorrow, as a daemon
# ahead of the viewer reports it.  The grid ends on the later of it and
# the viewer's today, so a test that runs across midnight still ends
# its grid on this one day.
_REPORT_DAY = datetime.date.today() + datetime.timedelta(days=1)


def _day_key(days_ago: int) -> str:
    """The calendar day *days_ago* days before ``_REPORT_DAY``, as the reply keys it."""
    return (_REPORT_DAY - datetime.timedelta(days=days_ago)).isoformat()


def _spend_report() -> dict[str, Any]:
    """A ``spendReport`` reply: a cheap day 300 days back and today's dear one."""
    old, today = _day_key(300), _day_key(0)
    return {
        "type": "spendReport",
        "total": {"cost": 12.1, "tokens": 300000, "tasks": 3},
        "days": [
            {"date": old, "cost": 0.1, "tokens": 1000, "tasks": 1},
            {"date": today, "cost": 12.0, "tokens": 299000, "tasks": 2},
        ],
        "totalByModel": [
            {"model": "claude-fable-5-1", "cost": 9.0, "tokens": 200000, "tasks": 2},
            {"model": "gpt-6-astra", "cost": 3.1, "tokens": 100000, "tasks": 1},
        ],
        "daysByModel": {
            old: [{"model": "gpt-6-astra", "cost": 0.1, "tokens": 1000, "tasks": 1}],
            today: [
                {"model": "claude-fable-5-1", "cost": 9.0, "tokens": 200000, "tasks": 2},
                {"model": "gpt-6-astra", "cost": 3.0, "tokens": 99000, "tasks": 1},
            ],
        },
    }


_SPEND_GEOMETRY_JS = """
() => {
  const graph = document.getElementById('meta-spend-graph');
  const viewport = graph.querySelector('.spend-viewport');
  const cols = Array.from(graph.querySelectorAll('.spend-col'));
  const cell = graph.querySelector('.spend-cell[data-spend-date]');
  const cellRect = cell.getBoundingClientRect();
  const vp = viewport.getBoundingClientRect();
  const nav = dir => {
    const b = graph.querySelector('.spend-nav.' + dir);
    return {hidden: b.classList.contains('nav-hidden'),
            opacity: getComputedStyle(b).opacity};
  };
  const bars = Array.from(graph.querySelectorAll('.spend-model-row')).map(r => ({
    model: r.dataset.spendModel,
    bar: r.querySelector('.spend-model-bar').getBoundingClientRect().width,
    track: r.querySelector('.spend-model-track').getBoundingClientRect().width,
    level: r.querySelector('.spend-model-bar').className,
  }));
  const dated = graph.querySelectorAll('.spend-cell[data-spend-date]');
  return {
    graphWidth: graph.clientWidth,
    viewportWidth: viewport.clientWidth,
    cellWidth: cellRect.width,
    cellHeight: cellRect.height,
    columns: cols.length,
    columnWidth: cols[0].getBoundingClientRect().width,
    gap: cols[1].getBoundingClientRect().left - cols[0].getBoundingClientRect().right,
    days: dated.length,
    firstDay: dated[0].dataset.spendDate,
    lastDay: dated[dated.length - 1].dataset.spendDate,
    scrollLeft: viewport.scrollLeft,
    scrollMax: viewport.scrollWidth - viewport.clientWidth,
    lastCellRight: dated[dated.length - 1].getBoundingClientRect().right,
    firstCellRight: dated[0].getBoundingClientRect().right,
    viewportLeft: vp.left,
    viewportRight: vp.right,
    total: graph.querySelector('.spend-total').textContent,
    left: nav('left'),
    right: nav('right'),
    bars,
  };
}
"""


# The Spend heatmap shows its latest week at the right edge of its
# viewport, the weeks before it scrolled out to the left.
_SPEND_PINNED_JS = """
() => {
  const v = document.querySelector('.spend-viewport');
  return v.clientWidth > 0 && v.scrollLeft > 0
    && Math.abs(v.scrollWidth - v.clientWidth - v.scrollLeft) <= 1;
}
"""


def test_spend_heatmap_fills_the_panel_pinned_to_the_latest_week(
    browser: Browser, remote_url: str
) -> None:
    """The Spend heatmap lays its week columns out to the panel's width,
    reaches back to the oldest day, scrolls with its pagers and tells
    the hovered day's cost.  The report arrives while the Spend app is
    behind the Apps grid: its heatmap is fitted when the app opens, and
    comes back showing the weeks it was left on after another app was
    open in its place."""
    page = _open_page(browser, remote_url, 1200, height=900)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        _deliver(page, {"type": "cronJobs", "jobs": []})
        _deliver(page, {"type": "appsStatus", "apps": _APPS, "checkedAt": 1})
        report = _spend_report()
        _deliver(page, report)
        _open_app(page, "spend")
        # The app took the grid's place, so the pointer that pressed its
        # tile rests over the graph, which shows its pagers to it: the
        # pointer leaves, and the pagers fade out.
        page.mouse.move(1, 1)
        page.wait_for_function(_SPEND_PINNED_JS)
        page.wait_for_function(
            "() => getComputedStyle(document.querySelector('.spend-nav.left')).opacity === '0'"
        )
        geo = page.evaluate(_SPEND_GEOMETRY_JS)
        assert geo["total"] == "All time \u00b7 $12.10 \u00b7 300K tok \u00b7 3 tasks"
        assert (geo["cellWidth"], geo["cellHeight"]) == (11, 11), geo
        assert geo["gap"] == pytest.approx(3, abs=0.5), geo
        # 300 days back to the oldest day: more week columns than fit
        # the panel, each column a Monday-first week.
        assert geo["days"] == 301, geo
        assert geo["firstDay"] == _day_key(300) and geo["lastDay"] == _day_key(0), geo
        first = datetime.date.fromisoformat(geo["firstDay"])
        assert geo["columns"] == math.ceil((first.weekday() + 301) / 7), geo
        fits = (geo["graphWidth"] + 3) // 14
        assert geo["columns"] > fits > 10, geo
        # Pinned to the right: the latest week hugs the viewport's right
        # edge and the oldest one is scrolled out of view to the left.
        assert geo["scrollLeft"] == pytest.approx(geo["scrollMax"], abs=1), geo
        assert geo["lastCellRight"] == pytest.approx(geo["viewportRight"], abs=1), geo
        assert geo["firstCellRight"] < geo["viewportLeft"], geo
        assert not geo["left"]["hidden"] and geo["right"]["hidden"], geo
        # The pagers are invisible until the graph is hovered.
        assert geo["left"]["opacity"] == "0", geo
        page.hover("#meta-spend-graph .spend-total")
        page.wait_for_function(
            "() => getComputedStyle(document.querySelector('.spend-nav.left')).opacity > 0.5"
        )
        # Shading: today's $12 is the dearest day (l4), the 10-cent day l1.
        levels = page.evaluate(
            "keys => keys.map(k => document.querySelector("
            "`.spend-cell[data-spend-date=\"${k}\"]`).className)",
            [_day_key(0), _day_key(300), _day_key(1)],
        )
        assert levels == ["spend-cell l4", "spend-cell l1", "spend-cell"], levels
        # Model bars: the dearest model's bar is its share of the track.
        assert [b["model"] for b in geo["bars"]] == ["claude-fable-5-1", "gpt-6-astra"]
        assert geo["bars"][0]["bar"] == pytest.approx(
            geo["bars"][0]["track"] * 9.0 / 12.1, abs=1
        ), geo
        assert geo["bars"][0]["level"] == "spend-model-bar l4", geo
        assert geo["bars"][1]["level"] == "spend-model-bar l2", geo

        # Hovering today's cell shows the tooltip right above it.
        today_cell = page.locator(f'.spend-cell[data-spend-date="{_day_key(0)}"]')
        today_cell.hover()
        tip = page.locator("#meta-spend-graph .spend-tip")
        assert tip.is_visible()
        text = tip.inner_text()
        assert text.splitlines() == [
            f"{_REPORT_DAY:%b} {_REPORT_DAY.day} · $12.00 · 299K tok · 2 tasks",
            "claude-fable-5-1 · $9.00 · 200K tok · 2 tasks · 75%",
            "gpt-6-astra · $3.00 · 99.0K tok · 1 task · 25%",
        ], text
        tip_box = tip.bounding_box()
        cell_box = today_cell.bounding_box()
        graph_box = page.locator("#meta-spend-graph").bounding_box()
        assert tip_box is not None and cell_box is not None and graph_box is not None
        # Above the cell, or below it when the cell is in the top rows;
        # never over it, and never wider than the graph.
        assert (
            tip_box["y"] + tip_box["height"] <= cell_box["y"]
            or tip_box["y"] >= cell_box["y"] + cell_box["height"]
        ), (tip_box, cell_box)
        assert tip_box["x"] >= graph_box["x"] - 1, (tip_box, graph_box)
        assert tip_box["x"] + tip_box["width"] <= graph_box["x"] + graph_box["width"] + 1, (
            tip_box,
            graph_box,
        )
        page.hover("#meta-spend-graph .spend-total")
        assert not tip.is_visible()
        # Hovering cells at the right edge, then the left edge, then the
        # bottom row: the tooltip keeps one width per text (it is
        # measured at the left edge, not where the last hover left it)
        # and stays inside the graph both ways, whichever row the cell
        # is in.
        widths: dict[str, set[float]] = {}
        for days_ago in (0, 1, 2, 3, 6, 5, 4, 200, 0):
            cell = page.locator(f'.spend-cell[data-spend-date="{_day_key(days_ago)}"]')
            # The oldest cell is scrolled out of the viewport: bring it
            # in.  With three sections sharing the panel the Spend body
            # scrolls vertically too, which moves the graph: measure it
            # again where the scroll left it.
            cell.scroll_into_view_if_needed()
            cell.hover()
            box = tip.bounding_box()
            cell_box = cell.bounding_box()
            graph_box = page.locator("#meta-spend-graph").bounding_box()
            assert box is not None and cell_box is not None and graph_box is not None
            widths.setdefault(tip.inner_text(), set()).add(round(box["width"], 1))
            assert box["x"] >= graph_box["x"] - 1, (days_ago, box, graph_box)
            assert box["x"] + box["width"] <= graph_box["x"] + graph_box["width"] + 1, (
                days_ago, box, graph_box,
            )
            assert box["y"] >= graph_box["y"] - 1, (days_ago, box, graph_box)
            assert box["y"] + box["height"] <= graph_box["y"] + graph_box["height"] + 1, (
                days_ago, box, graph_box,
            )
            assert (
                box["y"] + box["height"] <= cell_box["y"]
                or box["y"] >= cell_box["y"] + cell_box["height"]
            ), (days_ago, box, cell_box)
        # One width per distinct text, not per position: today's cell is
        # hovered first after a right-edge tooltip and again after a
        # left-edge one, and must measure the same both times.  The seven
        # empty days each read "<date> · no usage", and in a proportional
        # font every date has a width of its own (Sep 21 is narrower than
        # Sep 26), so distinct texts are not expected to share widths.
        assert len(widths) == 8, widths
        assert all(len(seen) == 1 for seen in widths.values()), widths
        assert page.evaluate(
            "() => { const b = document.getElementById('meta-spend-body');"
            " return b.scrollWidth <= b.clientWidth; }"
        ), "no horizontal overflow"
        page.hover("#meta-spend-graph .spend-total")
        # The pagers sit over the heatmap itself, not over the model bars.
        heatmap_box = page.locator("#meta-spend-graph .spend-heatmap").bounding_box()
        nav_box = page.locator(".spend-nav.left").bounding_box()
        assert heatmap_box is not None and nav_box is not None
        assert nav_box["y"] >= heatmap_box["y"], (nav_box, heatmap_box)
        assert nav_box["y"] + nav_box["height"] <= heatmap_box["y"] + heatmap_box["height"], (
            nav_box,
            heatmap_box,
        )

        # The left pager scrolls back towards the oldest week; enough
        # clicks reach it, hiding the pager.
        page.evaluate(
            "() => { const v = document.querySelector('.spend-viewport');"
            " v.scrollLeft = v.scrollWidth; }"
        )
        before = page.evaluate("() => document.querySelector('.spend-viewport').scrollLeft")
        page.locator(".spend-nav.left").click()
        after = page.evaluate("() => document.querySelector('.spend-viewport').scrollLeft")
        assert after < before, (before, after)
        for _ in range(30):
            if page.evaluate("() => document.querySelector('.spend-viewport').scrollLeft") == 0:
                break
            page.locator(".spend-nav.left").click()
        assert page.evaluate("() => document.querySelector('.spend-viewport').scrollLeft") == 0
        page.hover("#meta-spend-graph .spend-total")
        assert page.evaluate(
            "() => document.querySelector('.spend-nav.left').classList.contains('nav-hidden')"
        )
        assert not page.evaluate(
            "() => document.querySelector('.spend-nav.right').classList.contains('nav-hidden')"
        )
        # A fresh reply redraws where the user left off (the oldest week).
        _deliver(page, report)
        assert page.evaluate("() => document.querySelector('.spend-viewport').scrollLeft") == 0
        # So does the app when it is opened again: behind another app
        # the heatmap has no width to be scrolled in.  One pager
        # click on from the oldest week, here.
        page.locator(".spend-nav.right").click()
        scroll_left = "() => document.querySelector('.spend-viewport').scrollLeft"
        left_on = page.evaluate(scroll_left)
        assert left_on > 0
        _open_app(page, "connectors")
        assert page.locator("#meta-spend-graph").is_hidden()
        _open_app(page, "spend")
        expect(page.locator("#meta-app-host > #spend-app")).to_be_in_viewport()
        page.wait_for_function(
            "left => document.querySelector('.spend-viewport').scrollLeft === left", arg=left_on,
        )
    finally:
        page.close()


def test_spend_heatmap_draws_only_the_columns_the_viewport_fits(
    browser: Browser, remote_url: str
) -> None:
    """A history no longer than the panel is wide draws exactly the week
    columns the heatmap's viewport fits: the graph's own padding is no
    room for a column (review 2026-11-08, W2), so nothing scrolls and no
    pager shows.  The panel is one the user widened on an earlier visit
    so that the fitting columns outnumber the 98-day minimum, and its
    viewport is 4 px short of one more column: measured on the padded
    graph instead, that column is drawn and sticks out."""
    page = _open_page(
        browser,
        remote_url,
        1200,
        height=900,
        storage={"kiss-meta-w": "254"},
    )
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        _deliver(page, {"type": "cronJobs", "jobs": []})
        _deliver(page, {"type": "appsStatus", "apps": _APPS, "checkedAt": 1})
        report = _spend_report()
        report["days"] = [d for d in report["days"] if d["date"] == _day_key(0)]
        report["daysByModel"] = {_day_key(0): report["daysByModel"][_day_key(0)]}
        _deliver(page, report)
        # Drawn behind the Apps grid, where it has no width, the heatmap
        # has the 98-day minimum.  Opening the Spend app gives it its
        # width, and the graph's ResizeObserver, which runs before the
        # next frame is painted, fits the columns to it.
        _open_app(page, "spend")
        wait_two_frames(page)
        geo = page.evaluate(_SPEND_GEOMETRY_JS)
        fits = (geo["viewportWidth"] + 3) // 14
        assert fits >= 15, ("setup: the widened panel fits more than the minimum", geo)
        assert geo["columns"] == fits, geo
        assert geo["scrollMax"] == 0, ("the drawn weeks stick out of the viewport", geo)
        assert geo["left"]["hidden"] and geo["right"]["hidden"], geo
        assert geo["lastDay"] == _day_key(0), geo
    finally:
        page.close()


# The element that has the keyboard focus: its class, whether it is in
# the Spend app, and its computed opacity.
_ACTIVE_ELEMENT_JS = """
() => {
  const a = document.activeElement;
  return {
    cls: a.className,
    inSpend: document.getElementById('spend-app').contains(a),
    opacity: getComputedStyle(a).opacity,
  };
}
"""


def _spend_tab_order(page: Page) -> list[dict[str, Any]]:
    """Tab from the header's Spend refresh button until the focus leaves
    the app and record the elements focused on the way. A
    pager's opacity is read once its reveal transition has had time to
    settle."""
    page.focus("#meta-spend-refresh")
    order: list[dict[str, Any]] = []
    for _ in range(8):
        page.keyboard.press("Tab")
        active = page.evaluate(_ACTIVE_ELEMENT_JS)
        if not active["inSpend"]:
            break
        if "spend-nav" in active["cls"]:
            try:
                page.wait_for_function(
                    "() => getComputedStyle(document.activeElement).opacity === '1'",
                    timeout=2000,
                )
            except PlaywrightTimeoutError:
                pass
            active = page.evaluate(_ACTIVE_ELEMENT_JS)
        order.append(active)
    return order


def _spend_navs(order: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """The pagers in a Tab order, each with its opacity when focused."""
    return [(o["cls"], o["opacity"]) for o in order if "spend-nav" in o["cls"]]


def test_spend_pagers_are_keyboard_reachable_only_when_available(
    browser: Browser, remote_url: str
) -> None:
    """With the pointer away from the graph, Tab reaches the pager that
    can still scroll and shows it (a focused control the user cannot
    see is no control), and skips the pager at the end the heatmap has
    reached, as the mouse does.  Both ends, and a heatmap that fits
    without scrolling (the panel is resized to 250px so the columns
    drawn to fit the graph's width also fit its 4px-narrower viewport)."""
    page = _open_page(
        browser,
        remote_url,
        1200,
        height=900,
        storage={"kiss-meta-w": "250"},
    )
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        _deliver(page, {"type": "cronJobs", "jobs": []})
        _deliver(page, {"type": "appsStatus", "apps": _APPS, "checkedAt": 1})
        report = _spend_report()
        _deliver(page, report)
        _open_app(page, "spend")
        page.wait_for_function(_SPEND_PINNED_JS)
        page.mouse.move(1, 1)
        # Pinned to the latest week: Earlier is available, Later is not.
        order = _spend_tab_order(page)
        assert _spend_navs(order) == [("spend-nav left", "1")], order
        # Scrolled back to the oldest week: the other way round.
        page.evaluate("() => { document.querySelector('.spend-viewport').scrollLeft = 0; }")
        page.wait_for_function(
            "() => document.querySelector('.spend-nav.left').classList.contains('nav-hidden')"
        )
        order = _spend_tab_order(page)
        assert _spend_navs(order) == [("spend-nav right", "1")], order
        # Today alone fits the panel: nothing to scroll, no pager to tab to.
        today = _day_key(0)
        report["days"] = [d for d in report["days"] if d["date"] == today]
        report["daysByModel"] = {today: report["daysByModel"][today]}
        _deliver(page, report)
        assert page.evaluate("() => document.querySelectorAll('.spend-nav.nav-hidden').length") == 2
        order = _spend_tab_order(page)
        assert _spend_navs(order) == [], order
    finally:
        page.close()


def test_open_apps_show_their_reports_and_launch_a_connect_task(
    browser: Browser, remote_url: str
) -> None:
    page = _open_page(browser, remote_url, 1200, height=700)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        # The subpanels are asked for once the daemon is up (the shim's
        # `daemonStatus connected`), not by the boot itself.  What a
        # daemon answers them and the launch of a connect task there
        # are checked against a daemon in test_meta_panel_round_trips.py.
        posted = page.evaluate("() => window.__posted.map(m => m.type)")
        assert "getCronJobs" not in posted and "getAppsStatus" not in posted
        _deliver(page, {"type": "daemonStatus", "connected": True})
        posted = page.evaluate("() => window.__posted.map(m => m.type)")
        assert posted.count("getCronJobs") == 1 and posted.count("getAppsStatus") == 1
        assert posted.count("getSpendReport") == 1 and posted.count("getMachines") == 1
        assert posted.count("getSkills") == 1
        _deliver(page, {
            "type": "cronJobs",
            "jobs": [{
                "id": "j1", "name": "Morning email digest", "schedule": "0 9 * * *",
                "kind": "prompt", "what": "summarize my email", "enabled": True,
                "running": False, "nextRunAt": "2099-01-01T09:00:00", "lastRunAt": "",
                "lastStatus": "", "workDir": "",
            }],
        })
        _deliver(page, {"type": "appsStatus", "apps": _APPS, "checkedAt": "2026-09-26T11:00:00"})
        _deliver(page, _SKILLS)
        _deliver(page, _spend_report())
        _deliver(page, _TWO_TASKS)
        heights = _body_heights(page)
        _open_app(page, "skills")
        expect(
            page.locator("#meta-skills-list .sidebar-panel-name")
        ).to_have_text(["pdf", "web-design"])
        expect(page.locator("#meta-skills-status")).to_have_text("2 skills available")
        _open_app(page, "schedule")
        expect(page.locator("#meta-schedule-list")).to_contain_text("Morning email digest")
        _open_app(page, "spend")
        expect(page.locator("#meta-spend-graph")).to_be_visible()
        _open_app(page, "connectors")
        expect(page.locator("#meta-apps-status")).to_have_text("1 of 40 connected")
        expect(page.locator(".app-tile").first).to_have_attribute("data-app", "app07")
        expect(page.locator("button.app-tile-main")).to_have_count(40)
        expect(page.locator("#meta-recommendations-list .sidebar-panel-name")).to_have_text(
            ["Fix the parser", "Run the tests"]
        )
        # Each app took the grid's place, and the last one has it now:
        # the body that holds its window is as tall as the grid's body
        # was, and the Recommendations' kept its height.
        assert [
            _box(page, body)["height"] for body in ("#meta-app-host", _RECOMMENDATIONS_BODY)
        ] == pytest.approx(list(heights), abs=1)

        # The static server never completes the websocket handshake, so
        # the page believes the daemon is down (sends are held back).
        # A repeated `connected` with no outage in between (the shim sends
        # one on `auth_required` and another on `auth_ok`) asks nothing.
        # The pages of test_meta_panel_round_trips.py send their daemon's
        # password unasked and get no `auth_required`, so that pair is
        # delivered here; what a page asks again after an outage is
        # counted there, on a daemon.
        # The page's own shim keeps retrying that handshake and reports
        # an outage of its own each time one fails, at any moment on a
        # slow run: the pair of `connected` is delivered in one page
        # turn (the first settles such an outage), so none comes between.
        page.evaluate(
            """() => {
              const connected = () => window.dispatchEvent(new MessageEvent(
                'message', {data: {type: 'daemonStatus', connected: true}}));
              connected();
              window.__posted.length = 0;
              connected();
            }"""
        )
        posted = page.evaluate("() => window.__posted.map(m => m.type)")
        assert "getCronJobs" not in posted and "getAppsStatus" not in posted

        # "Add account" in the window of an app as a daemon older than
        # accounts reports it (no `accounts`: the page gives such an app
        # the one account `default` and asks for no name) submits the
        # connect task of that account at once, in a NEW chat, which
        # takes the screen; the idle chat left behind (no task, no draft)
        # is retired, so the open-tab records end up with the new root
        # chat in place of the old one, and nothing beside it: the four
        # apps opened above showed in the side panel, and none made a
        # content tab.  No daemon of test_meta_panel_round_trips.py
        # answers in that shape, so these apps are delivered and the
        # submit is read from the page here; the task as a daemon runs
        # it is checked there.
        tabs_before = page.evaluate("() => window._testApi.openTabs()")
        chat_before = page.evaluate("() => window._testApi.getActiveTabId()")
        assert [t["id"] for t in tabs_before if not t["isContentTab"]] == [chat_before], tabs_before
        assert not [t["id"] for t in tabs_before if t["isContentTab"]], tabs_before
        # The shim keeps retrying the websocket and reports the daemon
        # down again after every failed attempt (sendMessage then holds
        # the prompt back), so the "connected" report and the clicks run
        # in one JS turn where no retry can interleave.
        submit = page.evaluate(
            """() => {
              window.dispatchEvent(new MessageEvent('message', {
                data: {type: 'daemonStatus', connected: true},
              }));
              document.querySelector('.app-tile[data-app="slack"] button').click();
              document.querySelector('.app-accounts-add').click();
              return window.__posted.filter(m => m.type === 'submit').pop() || null;
            }"""
        )
        assert submit is not None
        assert submit["prompt"].startswith('Connect my Slack app: authenticate the "slack"')
        assert 'run_agent with agent "slack"' in submit["prompt"]
        chat_after = page.evaluate("() => window._testApi.getActiveTabId()")
        assert chat_after != chat_before, "the connect task runs in a new chat"
        tabs_after = page.evaluate("() => window._testApi.openTabs()")
        chats = [t for t in tabs_after if not t["isContentTab"]]
        assert [t["id"] for t in chats] == [chat_after], tabs_after
        assert not chats[0]["isSubagentTab"]
        assert not [t["id"] for t in tabs_after if t["isContentTab"]], tabs_after
    finally:
        page.close()


def test_a_long_task_update_leaves_the_apps_grid_in_place(
    browser: Browser, remote_url: str, first_rows: dict[str, object]
) -> None:
    """A long report in chat and a long machine list leave both sections alone."""
    page = _open_page(browser, remote_url, 1200, height=700)
    try:
        before = _body_heights(page)
        _deliver(page, first_rows)
        _show_task_update(page, _LONG_REPORT)
        expect(page.locator("#meta-launcher .launcher-tile").first).to_be_in_viewport(ratio=1)
        assert _body_heights(page) == before
        assert page.locator(_APPS_BODY).evaluate("grid => grid.scrollHeight > grid.clientHeight")
    finally:
        page.close()


# The Connectors tiles as the browser paints them: what each shows (its
# glyph's path or its monogram), its fill, how far the fill and what
# it shows are from grey (the widest gap between two of red, green and
# blue), and two WCAG 2 contrasts: of what it shows against the fill,
# and of the tile against the panel behind it, by its fill or by the
# hairline around the fill.  A canvas reads any CSS colour as red,
# green, blue and alpha.
_APP_TILES_JS = """
() => {
  const rgba = css => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 1;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = css;
    ctx.fillRect(0, 0, 1, 1);
    return Array.from(ctx.getImageData(0, 0, 1, 1).data);
  };
  const over = (top, under) =>
    [0, 1, 2].map(i => (top[i] * top[3] + under[i] * (255 - top[3])) / 255);
  const luminance = colour => {
    const [r, g, b] = colour.map(v =>
      v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  const contrast = (a, b) => {
    const [dark, light] = [luminance(a), luminance(b)].sort((x, y) => x - y);
    return (light + 0.05) / (dark + 0.05);
  };
  const spread = colour => Math.max(...colour) - Math.min(...colour);
  const panel = rgba(getComputedStyle(document.getElementById('meta-panel')).backgroundColor);
  return Array.from(document.querySelectorAll('#meta-apps-list .app-tile'), tile => {
    const logo = tile.querySelector('.app-logo');
    const style = getComputedStyle(logo);
    const path = logo.querySelector('svg path');
    const fill = over(rgba(style.backgroundColor), panel);
    const shown = over(rgba(path ? getComputedStyle(path).fill : style.color), fill);
    return {
      name: tile.dataset.app,
      glyph: path ? path.getAttribute('d') : '',
      monogram: logo.textContent,
      fill: fill.map(Math.round),
      colour: Math.max(spread(fill), spread(shown)),
      reads: contrast(shown, fill),
      stands: Math.max(
        contrast(fill, panel), contrast(over(rgba(style.borderTopColor), fill), panel)),
    };
  });
}
"""


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_every_connector_is_a_logo_in_colour_when_connected_and_grey_when_not(
    browser: Browser, remote_url: str, theme: str
) -> None:
    """Every connector the daemon reports has a tile that shows its
    brand's glyph or, for want of one, a monogram of its label that no
    other tile has.  Connected, the tile is filled (a brand's with the
    brand's colour) and stands out from the panel by that fill or by
    the hairline around it; not connected, it is grey.  Either way what
    it shows has WCAG 2's 3:1 for a graphic against the fill, in the
    dark theme and in the light one."""
    statuses = auth_status.all_channel_statuses()
    page = _open_page(
        browser, remote_url, 1200, storage={"kissRemoteTheme": theme},
    )
    try:
        light = page.evaluate("() => document.body.classList.contains('light-theme')")
        assert light == (theme == "light")
        _open_app(page, "connectors")
        for connected in (True, False):
            _deliver(page, {
                "type": "appsStatus", "checkedAt": 1,
                "apps": [dict(status, authenticated=connected, error="") for status in statuses],
            })
            tiles = {tile["name"]: tile for tile in page.evaluate(_APP_TILES_JS)}
            assert sorted(tiles) == sorted(status["name"] for status in statuses) != []
            for tile in tiles.values():
                assert bool(tile["glyph"]) != bool(tile["monogram"]), tile
                assert tile["reads"] >= 3, tile
                if connected:
                    assert tile["stands"] >= 3, tile
                else:
                    # Grey here is the palette's slate: its faint text
                    # (#8391a0 dark, #5b6778 light) is 29 from grey.
                    assert tile["colour"] <= 30, tile
            monograms = [tile["monogram"] for tile in tiles.values() if tile["monogram"]]
            assert len(set(monograms)) == len(monograms), monograms
            assert all(len(monogram) == 2 for monogram in monograms), monograms
            # A service that is no brand's is a pictogram, not letters.
            assert all(tiles[name]["glyph"] for name in ("email", "irc", "phone", "sms", "webhook"))
            if connected:
                # Slack's aubergine and WhatsApp's green.
                assert tiles["slack"]["fill"] == [74, 21, 75], tiles["slack"]
                assert tiles["whatsapp"]["fill"] == [37, 211, 102], tiles["whatsapp"]
    finally:
        page.close()


# The Connectors grid's boxes: how many tiles the first row holds, a
# cell's width, whether every cell has one size, every logo is square
# and the cells of a row touch, how far the row's first and last logos
# are from the ends of the Apps section's first row (the back button
# that begins it, and where the row ends: the panel's column), how far
# past that end the row's last button ends (`rowEnd`), and whether the
# grid overflows sideways.
_APP_GRID_JS = """
() => {
  const list = document.getElementById('meta-apps-list');
  const box = el => el.getBoundingClientRect();
  const cells = Array.from(list.querySelectorAll('.app-tile'), box);
  const logos = Array.from(list.querySelectorAll('.app-logo'), box);
  const perRow = cells.filter(cell => cell.top === cells[0].top).length;
  const top = document.querySelector('#meta-launcher-section > .meta-section-top');
  const shown = Array.from(top.children).filter(el => el.getClientRects().length > 0);
  return {
    perRow,
    cell: cells[0].width,
    sizes: new Set(cells.map(c => c.width.toFixed(1) + ' x ' + c.height.toFixed(1))).size,
    square: logos.every(logo => Math.abs(logo.width - logo.height) < 0.5),
    touching: cells.every(
      (cell, i) => i % perRow === 0 || Math.abs(cell.left - cells[i - 1].right) < 0.5),
    left: logos[0].left - box(document.getElementById('meta-app-back')).left,
    right: box(top).right - logos[perRow - 1].right,
    rowEnd: box(shown[shown.length - 1]).right - box(top).right,
    overflows: list.scrollWidth > list.clientWidth,
  };
}
"""

# The boxes of the Connectors grid's tiles and of the window of an
# app's accounts (null when none is open), in the grid's own
# coordinates (a scroll and a drawer that is still sliding in move none
# of them), and whether the grid overflows sideways.
_APP_BOXES_JS = """
() => {
  const list = document.getElementById('meta-apps-list');
  const origin = list.getBoundingClientRect();
  const rect = el => {
    const r = el.getBoundingClientRect();
    const x = -origin.left;
    const y = list.scrollTop - origin.top;
    return {left: r.left + x, right: r.right + x, top: r.top + y, bottom: r.bottom + y};
  };
  const pane = list.querySelector('.app-accounts');
  return {
    tiles: Array.from(list.querySelectorAll('.app-tile'), rect),
    window: pane && rect(pane),
    overflows: list.scrollWidth > list.clientWidth,
  };
}
"""

# Whether the open window of an app's accounts fits: `out` names what
# of it sticks out of its box sideways or is cut short on its line,
# `cut` is how much the panel, which does not scroll, cuts off, in the
# whole pixels a browser counts, and `gap` how far under the last
# section the bottom strip begins and how far over the panel's bottom
# edge it ends (`_STRIP_PLACE_JS`), in hundredths of a pixel: half a
# pixel of the strip under the edge is nothing to `cut`.
_APP_WINDOW_FIT_JS = """
() => {
  STRIP_PLACE
  const panel = document.getElementById('meta-panel');
  const place = stripPlace();
  const hundredths = px => Math.round(100 * px) / 100;
  const pane = document.querySelector('#meta-apps-list .app-accounts-window');
  const box = pane.getBoundingClientRect();
  const out = [];
  for (const el of pane.querySelectorAll('button, span, input, div, li, label')) {
    if (!el.getClientRects().length) continue;
    const b = el.getBoundingClientRect();
    if (b.left < box.left - 0.5 || b.right > box.right + 0.5 ||
        (el.tagName !== 'INPUT' && el.scrollWidth > el.clientWidth + 1))
      out.push((el.textContent || el.getAttribute('aria-label')).slice(0, 30));
  }
  return {
    out,
    cut: panel.scrollHeight - panel.clientHeight,
    gap: [hundredths(place.over), hundredths(place.under)],
  };
}
""".replace("STRIP_PLACE", _STRIP_PLACE_JS)


def _apps_with_accounts(accounts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``_APPS`` as a daemon that knows of accounts reports them: the
    connected app, whose tile is the grid's first, has *accounts*."""
    return [
        {**app, "gateway": True, "oneAccount": "",
         "accounts": accounts if app["authenticated"] else []}
        for app in _APPS
    ]


def _app_window(page: Page) -> Locator:
    """The window of an app's accounts: its box in the Connectors grid."""
    return page.locator("#meta-apps-list > .app-accounts")


def _press(target: Locator, touch: bool) -> None:
    """Tap *target* with a finger, or click it with the mouse."""
    if touch:
        target.tap()
    else:
        target.click()


@pytest.mark.parametrize(
    ("width", "touch", "panel_width", "per_row", "cell"),
    [(1200, False, None, 6, 28), (1200, False, 120, 2, 28), (390, True, None, 6, 40)],
    ids=["desktop dock", "narrow dock", "phone drawer"],
)
def test_the_connectors_grid_fills_the_panel_column_with_square_tiles(
    browser: Browser, remote_url: str, width: int, touch: bool, panel_width: int | None,
    per_row: int, cell: int,
) -> None:
    """The Connectors tiles are equal cells that touch, each a square
    logo, as many to a row as the panel's column fits: the row starts
    under the back button that begins the section's first row and ends
    where that row does, as the row's last button does, and nothing
    overflows sideways, in a panel dragged narrow too.  A finger's
    tile is larger than a mouse's.  The window of an app's
    accounts is a box of the grid under its tile's row; nothing sticks
    out of it, and the panel cuts none of it off: with more accounts
    than the panel has room for, the grid's body scrolls to the rest,
    and the bottom strip still ends at the panel's edge, in a panel
    whose rows are not whole pixels tall too."""
    storage = {"kiss-meta-w": str(panel_width)} if panel_width else None
    page = _open_page(
        browser, remote_url, width, storage=storage, touch=touch,
    )
    try:
        _open_app(page, "connectors")
        _deliver(page, {"type": "appsStatus", "apps": _APPS, "checkedAt": 1})
        grid = page.evaluate(_APP_GRID_JS)
        assert grid["sizes"] == 1 and grid["square"] and grid["touching"], grid
        assert grid["left"] == pytest.approx(0, abs=0.5), grid
        assert grid["right"] == pytest.approx(0, abs=0.5), grid
        assert not grid["overflows"], grid
        assert grid["perRow"] >= per_row and cell <= grid["cell"] < 1.5 * cell, grid
        expect(page.locator("#meta-app-host > #connectors-app")).to_be_in_viewport()

        # The window of the accounts of the connected app, whose tile is
        # the first, opens in the grid: a box under the first row and as
        # wide as the grid.  The row's tiles stay where they are, the rows
        # after it move down by one height, and nothing overflows
        # sideways.  One account takes tasks from two chats, the other
        # has the longest name a machine accepts.
        two: list[dict[str, Any]] = [
            {"name": "default", "channel": {"chats": ["#general", "#eng"], "error": ""}},
            {"name": "the_longest_name_a_machine_takes", "channel": None},
        ]
        _deliver(page, {"type": "appsStatus", "apps": _apps_with_accounts(two), "checkedAt": 2})
        before = page.evaluate(_APP_BOXES_JS)["tiles"]
        _press(page.locator(".app-tile").first, touch)
        opened = page.evaluate(_APP_BOXES_JS)
        pane, after = opened["window"], opened["tiles"]
        row = grid["perRow"]
        lefts, tops = ([tile[side] for tile in before] for side in ("left", "top"))
        assert [tile["left"] for tile in after] == pytest.approx(lefts, abs=0.5)
        assert [tile["top"] for tile in after[:row]] == pytest.approx(tops[:row], abs=0.5)
        moved = [now["top"] - was for was, now in zip(tops[row:], after[row:], strict=True)]
        assert moved == pytest.approx([moved[0]] * len(moved), abs=0.5), moved
        assert moved[0] >= pane["bottom"] - pane["top"] > 0, (moved, pane)
        assert before[0]["bottom"] - 0.5 <= pane["top"], opened
        assert pane["bottom"] <= after[row]["top"] + 0.5, opened
        assert after[0]["left"] - 0.5 <= pane["left"], opened
        assert pane["right"] <= after[row - 1]["right"] + 0.5, opened
        assert not opened["overflows"], opened
        assert page.locator(".kiss-notification").count() == 0

        # Nothing sticks out of the window and the panel cuts nothing
        # off: as it opened, with the question of an account's trash,
        # and with the form that adds an account.
        window = _app_window(page)
        fits = {"out": [], "cut": 0, "gap": [0, 0]}
        assert page.evaluate(_APP_WINDOW_FIT_JS) == fits
        _press(window.locator(".sidebar-item-delete").first, touch)
        assert page.evaluate(_APP_WINDOW_FIT_JS) == fits
        _press(window.locator(".app-accounts-add"), touch)
        assert page.evaluate(_APP_WINDOW_FIT_JS) == fits

        # More accounts than the panel has room for: the grid must
        # scroll, preserve its position on resize, and reach the last row.
        many = [{"name": f"account_{i:02d}", "channel": None} for i in range(50)]
        _deliver(page, {"type": "appsStatus", "apps": _apps_with_accounts(many), "checkedAt": 3})
        assert page.evaluate(_APP_WINDOW_FIT_JS) == fits
        body = page.locator("#meta-apps-list")
        assert body.evaluate("list => list.scrollHeight - list.clientHeight") > 120
        body.evaluate("list => { list.scrollTop = 120; }")
        page.set_viewport_size({"width": width, "height": 634})
        wait_two_frames(page)
        assert page.evaluate(_APP_WINDOW_FIT_JS) == fits
        assert body.evaluate("list => list.scrollTop") == 120
        last = window.locator(".app-account").last
        _press(last.locator(".sidebar-item-delete"), touch)
        asking = ["Use for tasks", "Delete", "Cancel"]
        assert last.locator("button:visible").all_text_contents() == asking

        # Fractional heights above the grid must not clip its last row.
        page.add_style_tag(content="#meta-apps-status { margin-bottom: 6.3px; }")
        _deliver(page, {"type": "appsStatus", "apps": _apps_with_accounts(many), "checkedAt": 4})
        assert page.evaluate(_APP_WINDOW_FIT_JS) == fits

        # No button of the section's first row was pushed out of the
        # panel when the app opened: the last one, the button that fills
        # the window with the section, ends where the row does (in a
        # phone's drawer it leaves the row's end to the drawer's close
        # button).
        assert grid["rowEnd"] <= 0.5 and (touch or grid["rowEnd"] >= -0.5), grid
    finally:
        page.close()


# Why an app has one account on a machine: a sentence like the one
# WhatsApp's agent has.
_ONE_PHONE = "WhatsApp has one account on this machine: its bridge is paired with one phone."

# Two connected apps (GitHub with two accounts and no gateway mode,
# WhatsApp with the one account it can have), two that are not (one of
# them without a logo) and one whose check failed.  The grid shows
# GitHub, WhatsApp, IRC, Matrix, Slack.
_FEW_APPS: list[dict[str, Any]] = [
    {"name": "slack", "label": "Slack", "authenticated": False, "error": "", "gateway": True,
     "oneAccount": "", "accounts": []},
    {"name": "whatsapp", "label": "WhatsApp", "authenticated": True, "error": "", "gateway": True,
     "oneAccount": _ONE_PHONE, "accounts": [{"name": "default", "channel": None}]},
    {"name": "matrix", "label": "Matrix", "authenticated": None, "error": "TimeoutError: slow",
     "gateway": True, "oneAccount": "", "accounts": []},
    {"name": "github", "label": "GitHub", "authenticated": True, "error": "", "gateway": False,
     "oneAccount": "",
     "accounts": [{"name": "default", "channel": None}, {"name": "work", "channel": None}]},
    {"name": "irc", "label": "IRC", "authenticated": False, "error": "", "gateway": True,
     "oneAccount": "", "accounts": []},
]

# The outline around the logo of the app with the given name, and the
# animation of the logo.
_APP_LOGO_JS = """
name => {
  const cs = getComputedStyle(
    document.querySelector(`.app-tile[data-app="${name}"] .app-logo`));
  return [cs.outlineStyle, cs.outlineWidth, cs.animationName];
}
"""


def _connect_submits(page: Page) -> list[dict[str, Any]]:
    """Return the prompts the page has submitted."""
    submits: list[dict[str, Any]] = page.evaluate(
        "() => window.__posted.filter(m => m.type === 'submit')"
    )
    return submits


def _connect_with_the_daemon_up(page: Page, activate: Callable[[], None]) -> dict[str, Any]:
    """Launch a task from the window of an app's accounts while the
    page believes the daemon is up.

    The caller has held the daemon up (``_hold_the_daemon_up``), so the
    one activation submits at once.

    Args:
        activate: Presses or taps the control that launches the task
            ("Add account", the Add of its form).

    Returns:
        The one prompt the activation submitted.
    """
    before = _connect_submits(page)
    activate()
    (submit,) = _connect_submits(page)[len(before):]
    return submit


# The window of an app's accounts as it reads (null when none is open):
# its title; of each account its name, the line under it and its
# buttons that show (their text, else their label, and whether one is
# disabled); the line that tells there is none; whether "Add account"
# shows; why the app has one account; and of the form that adds one
# its field's value, its hint and whether its Add is disabled.
_APP_WINDOW_JS = """
() => {
  const pane = document.querySelector('#meta-apps-list > .app-accounts');
  if (!pane) return null;
  const shown = el => el.getClientRects().length > 0;
  const text = el => (shown(el) ? el.textContent : null);
  const form = pane.querySelector('form');
  return {
    title: pane.querySelector('.app-accounts-title').textContent,
    rows: Array.from(pane.querySelectorAll('.app-account'), row => [
      row.dataset.rowKey,
      (row.querySelector('.sidebar-panel-sub') || {textContent: ''}).textContent,
      Array.from(row.querySelectorAll('button')).filter(shown).map(
        b => (b.textContent || b.getAttribute('aria-label')) + (b.disabled ? ' (disabled)' : '')),
    ]),
    empty: text(pane.querySelector('.app-accounts-empty')),
    add: shown(pane.querySelector('.app-accounts-add')),
    reason: text(pane.querySelector('.app-accounts-reason')),
    form: form && [
      form.elements.account.value,
      form.querySelector('.app-account-hint').textContent,
      form.querySelector('.sidebar-inline-form-save').disabled,
    ],
  };
}
"""

# The accessible name of the control that has the keyboard.
_FOCUSED_LABEL_JS = "() => document.activeElement.getAttribute('aria-label')"


# The app whose tile has the keyboard, ringed (false when another
# control has it).
_FOCUSED_TILE_JS = (
    "() => document.activeElement.matches('.app-tile-main:focus-visible') && "
    "document.activeElement.parentElement.dataset.app"
)


def test_a_connector_is_named_by_the_pointer_and_the_keyboard_and_enter_opens_its_accounts(
    browser: Browser, remote_url: str
) -> None:
    """A tile shows no name, so the status line says it: the name and
    state of the tile under the pointer, else of the tile the keyboard
    focused, else the count.  The text keeps to the line it has, so the
    grid stays where the pointer is.  Tab reaches every tile, ringed, a
    connected app's too (its logo is all it shows of the app); Enter
    opens the window of the app's accounts, a named group whose close
    button gets the keyboard, and Escape closes it and gives the focus
    back to the tile.  In the window Tab goes over an account's
    buttons, each named with the account and the app; Enter on the
    trash asks Delete or Cancel, the safe answer focused (what Delete
    sends a daemon, and what the line and the row show until and after
    its answer, is checked against a daemon in
    test_meta_panel_round_trips.py).  Enter on "Add account" asks the
    account's name, and Enter in that form launches the task that
    connects it: the account is listed as being connected and the tile
    pulses in the working colour, unless the user asked for less
    motion."""
    page = _open_page(browser, remote_url, 1200)
    try:
        _open_app(page, "connectors")
        _deliver(page, {"type": "appsStatus", "apps": _FEW_APPS, "checkedAt": 1})
        status = page.locator("#meta-apps-status")
        slack = page.locator('.app-tile[data-app="slack"]')
        count = "2 of 5 connected"
        off = ": not connected. Click to add an account"
        assert status.text_content() == count
        line, tile = status.bounding_box(), slack.bounding_box()
        assert line is not None and tile is not None

        slack.hover()
        assert status.text_content() == "Slack" + off
        assert slack.locator("button").get_attribute("title") == "Slack" + off
        # The app status stays on one line, even if its text is too wide.
        assert status.evaluate("line => getComputedStyle(line).whiteSpace") == "nowrap"
        assert status.bounding_box() == line and slack.bounding_box() == tile
        github = "GitHub: 2 accounts connected. Click to manage its accounts"
        whatsapp = "WhatsApp: connected. Click to manage its accounts"
        page.locator('.app-tile[data-app="github"]').hover()
        assert status.text_content() == github
        page.locator("#task-input").hover()
        assert status.text_content() == count

        # From the app toolbar, Tab stops at the search box and then
        # reaches connected apps first.
        page.locator("#meta-apps-refresh").focus()
        page.keyboard.press("Tab")
        assert page.evaluate("document.activeElement.id") == "meta-apps-query"
        for name, text in (("github", github), ("whatsapp", whatsapp)):
            page.keyboard.press("Tab")
            assert page.evaluate(_FOCUSED_TILE_JS) == name
            assert page.evaluate(_APP_LOGO_JS, name)[:2] == ["solid", "1px"]
            assert status.text_content() == text
        # Enter opens the window of the app's accounts and launches
        # nothing: its close button has the focus, and Escape closes the
        # window and gives the focus back to the tile.  WhatsApp has the
        # one account it can have: the window says why none can be added.
        page.keyboard.press("Enter")
        trash = "Delete the account default of WhatsApp"
        assert page.evaluate(_APP_WINDOW_JS) == {
            "title": "WhatsApp accounts", "rows": [["default", "", ["Use for tasks", trash]]],
            "empty": None, "add": False, "reason": _ONE_PHONE, "form": None,
        }
        assert page.get_by_role("group", name="WhatsApp accounts").count() == 1
        assert page.evaluate(_FOCUSED_LABEL_JS) == "Close WhatsApp accounts"
        assert page.evaluate(_APP_LOGO_JS, "whatsapp")[:2] == ["solid", "2px"]
        assert status.text_content() == count
        page.keyboard.press("Escape")
        assert _app_window(page).count() == 0
        assert page.evaluate(_FOCUSED_TILE_JS) == "whatsapp"
        # Escape closes it from the tile too, a Shift+Tab back from the
        # close button.
        page.keyboard.press("Enter")
        page.keyboard.press("Shift+Tab")
        assert page.evaluate(_FOCUSED_TILE_JS) == "whatsapp"
        page.keyboard.press("Escape")
        assert _app_window(page).count() == 0
        assert page.evaluate(_FOCUSED_TILE_JS) == "whatsapp"
        assert _connect_submits(page) == []
        # In the window Tab goes over the account's buttons.  Enter on
        # its trash asks: Cancel has the focus, and Shift+Tab goes back
        # to Delete.  Enter there is pressed against a daemon, which
        # answers it, in test_the_daemon_answers_the_buttons_of_an_accounts_row
        # of test_meta_panel_round_trips.py.  The daemon is held up for
        # the task launched further down.
        _hold_the_daemon_up(page)
        page.keyboard.press("Enter")
        page.keyboard.press("Tab")
        assert page.evaluate(_FOCUSED_LABEL_JS) == "Use the account default of WhatsApp for tasks"
        page.keyboard.press("Tab")
        assert page.evaluate(_FOCUSED_LABEL_JS) == trash
        page.keyboard.press("Enter")
        assert page.evaluate(_FOCUSED_LABEL_JS) == "Keep the account default of WhatsApp"
        page.keyboard.press("Shift+Tab")
        assert page.evaluate(_FOCUSED_LABEL_JS) == trash
        # Escape takes the question back, and a second one closes the
        # window.
        asking = ["default", "", ["Use for tasks", "Delete", "Cancel"]]
        assert page.evaluate(_APP_WINDOW_JS)["rows"] == [asking]
        page.keyboard.press("Escape")
        assert page.evaluate(_FOCUSED_LABEL_JS) == trash
        page.keyboard.press("Escape")
        assert _app_window(page).count() == 0
        page.keyboard.press("Tab")
        assert page.evaluate(_FOCUSED_TILE_JS) == "irc"
        assert page.evaluate(_APP_LOGO_JS, "irc")[:2] == ["solid", "1px"]
        assert status.text_content() == "IRC" + off
        # The pointer's tile comes first; the keyboard's is back once it leaves.
        slack.hover()
        assert status.text_content() == "Slack" + off
        page.locator("#task-input").hover()
        assert status.text_content() == "IRC" + off
        page.keyboard.press("Tab")
        assert status.text_content() == (
            "Matrix: status unknown (TimeoutError: slow). Click to add an account"
        )

        # The window of an app with no account says so (here: why its
        # accounts are not known) and offers to add one.  Enter on "Add
        # account" asks the account's name, `default` while no account
        # has it; what is typed is told as the name it makes, and Enter
        # launches the task that connects that account.
        page.keyboard.press("Enter")
        page.keyboard.press("Tab")
        assert page.evaluate(_FOCUSED_LABEL_JS) == "Add a Matrix account"
        page.keyboard.press("Enter")
        assert page.evaluate(_APP_WINDOW_JS) == {
            "title": "Matrix accounts", "rows": [],
            "empty": "The accounts could not be checked (TimeoutError: slow).",
            "add": False, "reason": None,
            "form": ["default", 'It will be called "default".', False],
        }
        assert page.evaluate(_FOCUSED_LABEL_JS) == "Name of the new Matrix account"
        page.keyboard.type("Work Bot")
        named = ["Work Bot", 'It will be called "work_bot".', False]
        assert page.evaluate(_APP_WINDOW_JS)["form"] == named
        submit = _connect_with_the_daemon_up(page, functools.partial(page.keyboard.press, "Enter"))
        assert submit["prompt"].startswith(
            'Connect the account "work_bot" of my Matrix app: authenticate the "matrix" '
            'third-party agent (run_agent with agent "matrix" and options '
            '{"workspace": "work_bot"}).'
        )
        assert page.evaluate(_APP_WINDOW_JS) == {
            "title": "Matrix accounts",
            "rows": [["work_bot", "A task is connecting this account\u2026", []]],
            "empty": None, "add": True, "reason": None, "form": None,
        }
        # The tile says so too, and stays a button: its window is where
        # the task's account is.
        connecting = "A task is connecting Matrix. Click to add an account"
        matrix = page.locator('.app-tile[data-app="matrix"] button')
        assert matrix.is_enabled() and matrix.get_attribute("aria-label") == connecting
        _open_app(page, "connectors")
        spot = matrix.bounding_box()
        assert spot is not None
        page.mouse.move(spot["x"] + spot["width"] / 2, spot["y"] + spot["height"] / 2)
        expect(status).to_have_text(connecting)
        assert page.evaluate(_APP_LOGO_JS, "matrix")[2] == "blink-pending"
        page.emulate_media(reduced_motion="reduce")
        assert page.evaluate(_APP_LOGO_JS, "matrix")[2] == "none"
    finally:
        page.close()


def test_on_a_phone_a_tap_opens_the_window_of_a_connectors_accounts(
    browser: Browser, remote_url: str
) -> None:
    """A finger cannot hover and a tile shows no name: a tap opens the
    window of the app's accounts, which names the app and launches
    nothing; its tile is ringed, a tap on another tile moves the window
    there, and the status line names no tile for a finger.  The window
    is in the grid, under the row of its app's tile and inside the
    screen even on a short phone (700px). An account's trash
    asks Delete or Cancel.  The logo of an app that takes tasks carries
    a badge, and its account's row offers "Stop channel" (what that
    sends a daemon and what the daemon's answer leaves of the badge is
    checked against a daemon in test_meta_panel_round_trips.py).
    "Add account" asks the account's name, and its Add launches the
    task that connects it."""
    page = _open_page(browser, remote_url, 390, 700, touch=True)
    try:
        _open_app(page, "connectors")
        _deliver(page, {"type": "appsStatus", "apps": _FEW_APPS, "checkedAt": 1})
        status = page.locator("#meta-apps-status")
        slack = page.locator('.app-tile[data-app="slack"]')
        github = page.locator('.app-tile[data-app="github"]')
        body = page.locator("#meta-apps-list")
        window = _app_window(page)
        count = "2 of 5 connected"
        share = body.bounding_box()

        slack.tap()
        assert page.evaluate(_APP_WINDOW_JS) == {
            "title": "Slack accounts", "rows": [], "empty": "No account is connected yet.",
            "add": True, "reason": None, "form": None,
        }
        assert status.text_content() == count
        assert page.evaluate(_APP_LOGO_JS, "slack")[:2] == ["solid", "2px"]
        github.tap()
        assert page.evaluate(_APP_WINDOW_JS)["rows"] == [
            ["default", "", ["Delete the account default of GitHub"]],
            ["work", "", ["Delete the account work of GitHub"]],
        ]
        assert status.text_content() == count
        assert page.evaluate(_APP_LOGO_JS, "slack")[0] == "none"
        assert page.evaluate(_APP_LOGO_JS, "github")[:2] == ["solid", "2px"]
        # The accounts open beneath the tile, in the app's own grid.
        # The grid keeps its height and both controls fit on screen.
        box, tile, grid = window.bounding_box(), github.bounding_box(), body.bounding_box()
        assert box is not None and tile is not None and grid is not None and share is not None
        assert box["x"] >= 0 and box["x"] + box["width"] <= 390, box
        assert box["y"] >= tile["y"] + tile["height"], (box, tile)
        assert share["height"] == pytest.approx(grid["height"], abs=0.5), (share, grid)
        assert tile["y"] >= grid["y"] - 0.5, (tile, grid)
        assert box["y"] + box["height"] <= grid["y"] + grid["height"] + 0.5, (box, grid)
        assert page.locator(".kiss-notification").count() == 0
        # The trash of an account asks, and Cancel takes the question
        # back; the close button closes the window.
        work = window.locator('.app-account[data-row-key="work"]')
        work.locator(".sidebar-item-delete").tap()
        assert work.locator("button:visible").all_text_contents() == ["Delete", "Cancel"]
        work.locator(".sidebar-confirm-no").tap()
        assert work.locator("button:visible").count() == 1
        window.locator(".app-accounts-close").tap()
        assert window.count() == 0
        assert body.bounding_box() == pytest.approx(share, abs=0.5), "the body has its share again"
        assert page.evaluate(_APP_LOGO_JS, "github")[0] == "none"

        # The logo of an app with an account that takes tasks carries a
        # badge on its corner, and that account's row offers "Stop
        # channel": the button is pressed against a daemon, which
        # answers it, in test_the_daemon_answers_the_buttons_of_an_accounts_row
        # of test_meta_panel_round_trips.py.
        taking = [{"name": "default", "channel": {"chats": ["#eng"], "error": ""}}]
        apps = [
            {**app, "accounts": taking} if app["name"] == "whatsapp" else app for app in _FEW_APPS
        ]
        _deliver(page, {"type": "appsStatus", "apps": apps, "checkedAt": 2})
        whatsapp = page.locator('.app-tile[data-app="whatsapp"]')
        tile, badge = whatsapp.bounding_box(), whatsapp.locator(".app-channel-badge").bounding_box()
        assert tile is not None and badge is not None
        assert badge["x"] + badge["width"] / 2 > tile["x"] + tile["width"] / 2
        assert badge["y"] + badge["height"] / 2 < tile["y"] + tile["height"] / 2
        whatsapp.tap()
        trash = "Delete the account default of WhatsApp"
        assert page.evaluate(_APP_WINDOW_JS)["rows"] == [
            ["default", "takes tasks from #eng", ["Stop channel", trash]],
        ]

        # "Add account" asks the account's name, `default` while no
        # account has it, and the form's Add launches the task that
        # connects it: the daemon is held up for that launch (see
        # _hold_the_daemon_up).
        _hold_the_daemon_up(page)
        slack.tap()
        assert _connect_submits(page) == [], "no tap on a tile launches a task"
        window.locator(".app-accounts-add").tap()
        assert page.evaluate(_APP_WINDOW_JS)["form"] == [
            "default", 'It will be called "default".', False,
        ]
        submit = _connect_with_the_daemon_up(page, window.locator(".sidebar-inline-form-save").tap)
        assert submit["prompt"].startswith('Connect my Slack app: authenticate the "slack"')
        assert page.evaluate(_APP_WINDOW_JS)["rows"] == [
            ["default", "A task is connecting this account\u2026", []],
        ]
    finally:
        page.close()


_NEXT_CLICK_JS = """
() => {
  window.__clicked = false;
  document.addEventListener(
    'click', () => { window.__clicked = true; }, {capture: true, once: true});
}
"""


def _touch(page: Page, target: Locator) -> None:
    """Tap *target* with a finger on a page that has a mouse, and wait
    for the click the browser makes of the tap.

    The touch is sent to the browser itself: Playwright's ``tap`` needs
    a context made for touch, and the primary pointer of such a page
    cannot hover.
    """
    box = target.bounding_box()
    assert box is not None
    point = {"x": box["x"] + box["width"] / 2, "y": box["y"] + box["height"] / 2}
    page.evaluate(_NEXT_CLICK_JS)
    cdp = page.context.new_cdp_session(page)
    try:
        cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [point]})
        cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    finally:
        cdp.detach()
    page.wait_for_function("() => window.__clicked", timeout=10_000)


def test_a_finger_on_a_laptops_touch_screen_opens_a_connectors_accounts_and_launches_nothing(
    browser: Browser, remote_url: str
) -> None:
    """Review 2026-11-29: on a laptop with a touch screen the first
    touch of a grey logo launched its task.  No touch of a tile
    launches a task: a finger's tap opens the window of the app's
    accounts, which names the app, as a mouse's click does, and a
    second one closes it.  Only the mouse names a tile in the status
    line, by being over it."""
    page = _open_page(browser, remote_url, 1200)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        assert page.evaluate("() => matchMedia('(hover: hover)').matches")
        _open_app(page, "connectors")
        _deliver(page, {"type": "appsStatus", "apps": _FEW_APPS, "checkedAt": 1})
        status = page.locator("#meta-apps-status")
        slack = page.locator('.app-tile[data-app="slack"]')
        irc = page.locator('.app-tile[data-app="irc"]')

        _touch(page, slack)
        assert page.evaluate(_APP_WINDOW_JS)["title"] == "Slack accounts"
        assert status.text_content() == "2 of 5 connected"
        assert page.evaluate(_APP_LOGO_JS, "slack")[:2] == ["solid", "2px"]
        # The mouse over the tile names it; a tap there closes the window.
        slack.hover()
        assert status.text_content() == "Slack: not connected. Click to add an account"
        _touch(page, slack)
        assert _app_window(page).count() == 0
        # The mouse opens a window with one click too.
        irc.hover()
        assert status.text_content() == "IRC: not connected. Click to add an account"
        irc.click()
        assert page.evaluate(_APP_WINDOW_JS)["title"] == "IRC accounts"
        assert _connect_submits(page) == [], "opening a window launches no task"
    finally:
        page.close()


_SKILLS_CHROME_JS = """
() => {
  const shown = id => document.getElementById(id).getClientRects().length > 0;
  const rect = id => document.getElementById(id).getBoundingClientRect();
  return {
    header: shown('meta-skills-refresh'),
    search: shown('meta-skills-search'),
    body: shown('meta-skills-pane'),
    searchBottom: rect('meta-skills-search').bottom,
    bodyTop: rect('meta-skills-pane').top,
    resultsTop: rect('meta-skills-results').top,
    statusTop: rect('meta-skills-status').top,
  };
}
"""


def test_the_skills_search_row_is_part_of_its_app_window(browser: Browser, remote_url: str) -> None:
    """The search row sits above results and leaves and returns with Skills."""
    page = _open_page(browser, remote_url, 1200)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        _open_app(page, "skills")
        _deliver(page, _SKILLS)
        _search_skills(page)
        opened = page.evaluate(_SKILLS_CHROME_JS)
        assert opened["header"] and opened["search"] and opened["body"], opened
        assert opened["searchBottom"] <= opened["bodyTop"] + 0.5, opened
        assert opened["bodyTop"] <= opened["resultsTop"] < opened["statusTop"], opened
        _open_app(page, "schedule")
        hidden = page.evaluate(_SKILLS_CHROME_JS)
        assert not hidden["header"] and not hidden["search"] and not hidden["body"], hidden
        _open_app(page, "skills")
        page.fill("#meta-skills-query", "pdf")
        assert page.evaluate(_SKILLS_CHROME_JS)["search"] is True
    finally:
        page.close()


# The verdict of the skill under review: its buttons as [text, left,
# top, right, bottom], the verdict's own [left, right], whether a row's
# + has the keyboard, and how many installs were asked for.
_SKILL_VERDICT_JS = """
() => {
  const verdict = document.querySelector('#meta-skills-results .skill-verdict');
  const box = el => el.getBoundingClientRect();
  return {
    buttons: verdict ? Array.from(verdict.querySelectorAll('button'), b =>
      [b.textContent, box(b).left, box(b).top, box(b).right, box(b).bottom]) : null,
    room: verdict ? [box(verdict).left, box(verdict).right] : null,
    addFocused: document.activeElement.classList.contains('skill-add'),
    installs: window.__posted.filter(m => m.type === 'installSkill').length,
  };
}
"""


def test_a_skill_to_review_offers_add_anyway_and_cancel_side_by_side(
    browser: Browser, remote_url: str
) -> None:
    """Under a skill whose check asks for a review, "Add anyway" and
    "Cancel" stand on one line inside the verdict's box.  Cancel takes
    the verdict away and hands the keyboard to the row's +; nothing is
    sent."""
    page = _open_page(browser, remote_url, 1200)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        _open_app(page, "skills")
        _deliver(page, _SKILLS)
        _search_skills(page)
        _deliver(page, _SKILL_REVIEW)
        shown = page.evaluate(_SKILL_VERDICT_JS)
        (add, a_left, a_top, a_right, a_bottom), (cancel, c_left, c_top, c_right, c_bottom) = (
            shown["buttons"]
        )
        assert [add, cancel] == ["Add anyway", "Cancel"], shown
        assert [a_top, a_bottom] == [c_top, c_bottom] and a_right < c_left, shown
        assert shown["room"][0] < a_left and c_right < shown["room"][1], shown
        page.click(".skill-cancel")
        gone = page.evaluate(_SKILL_VERDICT_JS)
        assert gone == {
            "buttons": None, "room": None, "addFocused": True, "installs": 0,
        }, gone
    finally:
        page.close()


# The example line of the Schedule app: whether it shows,
# its text, how many lines its
# command takes, whether it is cut, the edges met going down the
# section (the header's bottom, the status line's top, the body's top,
# the line's bottom, the list's top), how far under the body's top the
# line and the first row start, the command's outline with the room
# left over it under the body's top edge, and what the message box and
# the keyboard hold.
_EXAMPLE_JS = """
id => {
  const pane = document.getElementById(id);
  const section = document.getElementById('schedule-app');
  const body = pane.querySelector('.kapp-scroll');
  const line = body.firstElementChild;
  const row = body.querySelector('li');
  const top = sel => pane.querySelector(sel).getBoundingClientRect().top;
  const box = line.getBoundingClientRect();
  const cmd = line.querySelector('.meta-example-cmd');
  const ring = getComputedStyle(cmd);
  return {
    shown: line.getClientRects().length > 0,
    text: line.textContent,
    lines: cmd.getClientRects().length,
    cut: line.scrollWidth > line.clientWidth,
    order: [section.querySelector('.kapp-heading').getBoundingClientRect().bottom,
            top('.meta-info-status'), top('.kapp-scroll'), box.bottom,
            top('.sidebar-panel-list')],
    offset: box.top - top('.kapp-scroll'),
    rowOffset: row && row.getBoundingClientRect().top - top('.kapp-scroll'),
    ring: [ring.outlineStyle, cmd.getBoundingClientRect().top - top('.kapp-scroll')
      - parseFloat(ring.outlineWidth) - parseFloat(ring.outlineOffset)],
    composer: document.getElementById('task-input').value,
    focused: document.activeElement.id,
  };
}
"""


def test_the_schedule_example_wraps_scrolls_and_inserts_its_command(
    browser: Browser, remote_url: str
) -> None:
    """The example scrolls with the jobs. Click or Enter inserts the command."""
    cron = "/cron every weekday at 9am summarize my unread email"
    # The panel of a 1400px window has 248px for a line: not enough for
    # the Schedule line (380px to 400px), which takes two.
    width = 1400
    page = _open_page(browser, remote_url, width)

    def example() -> dict[str, Any]:
        return cast(dict[str, Any], page.evaluate(_EXAMPLE_JS, "meta-schedule-pane"))

    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        _open_app(page, "schedule")
        # Before the daemon answers, the status line reads that it is
        # loading.
        shown = example()
        assert [shown["shown"], shown["text"]] == [True, "Example: " + cron], shown
        assert [shown["lines"], shown["cut"]] == [2, False], shown
        assert shown["order"] == sorted(shown["order"]) and shown["order"][0] > 0, shown
        assert shown["offset"] == pytest.approx(0, abs=0.5), shown
        # More jobs than the Schedule body shows: the line scrolls out
        # of it with the rows, and back.
        _deliver(page, _cron_jobs(40))
        height = example()["order"][3] - example()["order"][2]
        scroll_top = "document.getElementById('meta-schedule-body').scrollTop"
        scrolled = page.evaluate(f"{scroll_top} = 1e6, {scroll_top}")
        assert scrolled > height > 0, (scrolled, height)
        assert example()["offset"] == pytest.approx(-scrolled, abs=0.5)
        page.evaluate(f"{scroll_top} = 0")
        # The app's body in a short window still has room for the
        # example and a job under it.
        page.set_viewport_size({"width": width, "height": 420})
        expect(page.locator("#meta-schedule-pane .meta-section-example")).to_be_in_viewport()
        assert example()["rowOffset"] > height
        page.click("#meta-schedule-pane .meta-example-cmd")
        clicked = example()
        assert [clicked["composer"], clicked["focused"]] == [cron, "task-input"], clicked
        page.fill("#task-input", "")
        page.focus("#meta-schedule-pane .meta-example-cmd")
        # The keyboard's ring is drawn outside the command's box: the
        # line keeps room for it under the body's top edge, which clips.
        ring = example()["ring"]
        assert ring[0] == "solid" and ring[1] >= 0, ring
        page.keyboard.press("Enter")
        assert example()["composer"] == cron
        _open_app(page, "spend")
        assert example()["shown"] is False
    finally:
        page.close()


# Each surface that shows the side panel, as (viewport width, JS
# run after boot).  The remote page boots as the desktop dock (wide) or
# the mobile drawer (narrow, opened from its footer button).
_SURFACES = {
    "remote desktop": (1200, ""),
    "remote mobile drawer": (500, "document.getElementById('meta-drawer-btn').click();"),
}


# Lists one chat in the Chats sidebar: the answer to the page's own
# getHistory request.
_LIST_ONE_CHAT_JS = """
() => {
  const asked = window.__posted.filter(m => m.type === 'getHistory').pop();
  window.dispatchEvent(new MessageEvent('message', {data: {
    type: 'history', offset: 0, generation: asked ? asked.generation : 0,
    sessions: [{id: 'c1', task_id: 1, title: 'Fix the flaky search test',
                preview: 'Fix the flaky search test', has_events: true,
                failed: false, is_running: false, timestamp: 1790440000}]}}));
}
"""

# The two kinds of text of the Chats sidebar: a chat's summary and the
# day label over a day's chats.
_CHAT_SUMMARY = "#history-list .history-chat-title"
_DAY_LABEL = "#history-list .history-day-sep"

# Reads the font of the elements at two selectors (a chat's summary and
# a day label), of each kind of row and of each kind of detail in the
# side panel and in the chat's Task Info line, and of the Chats search
# field and the fields of an inline form.
_FONTS_JS = """
([summary, label]) => {
  const font = selector => {
    const cs = getComputedStyle(document.querySelector(selector));
    return [cs.fontFamily, cs.fontSize, cs.fontWeight, cs.fontStyle, cs.lineHeight];
  };
  const fonts = selectors => Object.fromEntries(selectors.map(s => [s, font(s)]));
  return {
    summary: font(summary),
    label: font(label),
    rows: fonts([
      '#meta-list .meta-item', '#meta-list .meta-label', '#meta-list .meta-value',
      '#meta-info-status', '#meta-info-content', '#meta-info-content p',
      '#meta-info-content li', '#meta-info-content td',
      '#meta-schedule-pane .meta-section-example', '#meta-schedule-pane .meta-example-cmd',
      '#meta-schedule-list .sidebar-panel-name',
      '#meta-skills-status', '#meta-skills-list .sidebar-panel-name',
      '#meta-skills-results a.sidebar-panel-name',
      '#meta-apps-status',
      '.spend-total', '.spend-model-name', '.spend-model-value',
      '#meta-recommendations-list .sidebar-panel-name',
    ]),
    details: fonts([
      '.sidebar-panel-sub', '.sidebar-panel-badge', '.spend-models-title',
      '.sidebar-inline-form-label',
      '#meta-skills-found-title', '.skills-clear', '.skill-state', '.skill-verdict-message',
      '.skill-severity', '.skill-finding-text', '.skill-finding-where', '.skill-add-anyway',
      '.skill-cancel',
      '#meta-info-content h1', '#meta-info-content h2', '#meta-info-content h4',
    ]),
    fields: fonts([
      '#history-search', '.sidebar-inline-form input', '.sidebar-inline-form textarea',
      '#meta-skills-query',
    ]),
  };
}
"""

# Reads the font ("family | size | weight | style") of the elements at
# two selectors and of every element that shows text inside the one at
# a third (the side panel, the chat's Task Info line), each named by
# its class, id or tag; the code a report quotes is kept apart.  The
# drawer's close button is a glyph, not text.
_SHOWN_FONTS_JS = """
([row, label, root]) => {
  const font = el => {
    const cs = getComputedStyle(el);
    return [cs.fontFamily, cs.fontSize, cs.fontWeight, cs.fontStyle].join(' | ');
  };
  const shown = {};
  const code = {};
  const walker = document.createTreeWalker(
    document.querySelector(root), NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const el = node.parentElement;
    if (!node.nodeValue.trim() || el.id === 'meta-close') continue;
    if (el.getClientRects().length === 0) continue;
    const fonts = el.closest('code') ? code : shown;
    const key = font(el);
    (fonts[key] = fonts[key] || []).push(el.getAttribute('class') || el.id || el.tagName);
  }
  return {
    row: font(document.querySelector(row)),
    label: font(document.querySelector(label)),
    shown,
    code,
  };
}
"""


def shown_panel_fonts(
    page: Page, row_selector: str, label_selector: str, root: str = "#meta-panel"
) -> str:
    """Check the font of every text the side panel shows, or of every
    text inside the element at ``root`` when another is named (the
    chat's Task Info line).

    All of it is in the family and style of the element at
    ``row_selector``, at that element's size or at the size of the
    element at ``label_selector``, in the regular or the medium weight;
    the title of a step (``.tc-h-name``, the Task Info line's) is
    semibold, as every step title of the transcript is. Launcher captions
    are one pixel smaller than the chat's day labels, and so is the
    name of its kind on a Recommendations card
    (``.recommendation-kind``), which is semibold.
    Code is the one other face: regular, at the label's size.

    Returns:
        The classes (or id, or tag) of the elements showing text, joined
        by spaces, for the caller to check that the text it is about was
        on screen.
    """
    fonts = page.evaluate(_SHOWN_FONTS_JS, [row_selector, label_selector, root])
    family, row_size, _, style = fonts["row"].split(" | ")
    label_size = fonts["label"].split(" | ")[1]
    assert row_size.endswith("px") and label_size != row_size, fonts
    names: list[str] = []
    for key, elements in fonts["shown"].items():
        shown_family, size, weight, shown_style = key.split(" | ")
        assert [shown_family, shown_style] == [family, style], (key, elements)
        shown = set(elements)
        if shown in ({"launcher-tile-name"}, {"recommendation-kind"}):
            # Captions under the icons and the name of a card's kind
            # are one pixel smaller than day labels.
            assert float(size.removesuffix("px")) == pytest.approx(
                float(label_size.removesuffix("px")) - 1, abs=0.01
            ), key
        else:
            assert size in (row_size, label_size), (key, elements)
        if shown == {"launcher-tile-name"}:
            assert weight == "500"
        semibold = shown in ({"tc-h-name"}, {"recommendation-kind"})
        assert weight in (("600",) if semibold else ("400", "500")), (key, elements)
        names += elements
    for key, elements in fonts["code"].items():
        code_family, size, weight, code_style = key.split(" | ")
        assert code_family != family, (key, elements)
        assert [size, weight, code_style] == [label_size, "400", style], (key, elements)
        names += elements
    return " ".join(names)


def _unfold_and_edit_the_jobs(page: Page) -> None:
    """Bring on show every text the Schedule's rows have: the last
    job's row is unfolded (its prompt and its next run are behind the
    fold), and the first job's editor is open in its row, from the
    Edit button in the menu that the row's "…" button opens."""
    rows = page.locator(".sched-row")
    rows.last.locator("button[aria-label='Details']").click()
    rows.first.locator("button[aria-label='Job actions']").click()
    rows.first.locator("button[aria-label='Edit the job']").click()


def _deliver_global_sections(page: Page) -> None:
    """Fill Schedule, Skills (with a search and a skill whose check
    asks for a review), Apps, Spend and Recommendations."""
    _deliver(page, _cron_jobs(2))
    _deliver(page, _SKILLS)
    _search_skills(page)
    _deliver(page, _SKILL_REVIEW)
    _deliver(page, {"type": "appsStatus", "apps": _APPS, "checkedAt": "2026-09-26T11:00:00"})
    _deliver(page, _spend_report())
    _deliver(page, {
        "type": "recommendations", "generatedAt": 1,
        "tasks": ["Fix the parser", "Run the tests"],
    })


# A task update with what a report is written in: headings, bold text,
# a table, and code inline and in a block.
_REPORT = (
    "<h1>Progress</h1><p>Read the <strong>data</strong>, <b>ran</b> <code>make test</code>.</p>"
    "<h2>Results</h2><table><thead><tr><th>Model</th></tr></thead>"
    "<tbody><tr><td>baseline</td></tr></tbody></table>"
    "<h4>Next</h4><ul><li>Train the model.</li></ul><pre><code>uv run pytest</code></pre>"
)


@pytest.mark.parametrize("surface", list(_SURFACES))
def test_the_panel_text_is_set_like_the_chats_sidebar(
    browser: Browser, remote_url: str, surface: str
) -> None:
    """The side panel has the Chats sidebar's two fonts and no other,
    and so has the Task Info line of the chat.  A row's text (a Task
    Info row, the status line and report of the task's progress, the
    name of a job or a model, a recommendation, a skill, a section's
    status line or its example line) has the font of a chat's summary:
    the same family, size, weight, style and line height.
    What is secondary to a row (the outcome of a job's last run, a
    badge, a group label, a form's label, what a skill's check found)
    has the family and size of a day label, and a form's field
    and the Skills search field are set as the Chats search field.
    Every other piece of text in the panel and in the line is in that
    family at one of those two sizes, at the regular or the medium
    weight, but the captions: the names under the Apps icons and, on
    a recommendation's card, the name of the task's kind, a pixel
    smaller than a label, the kind's name semibold.  The report keeps
    to it whatever it is written in: a heading is a label over its
    part, bold text and a table's header are the medium weight, and
    code is the code face at the label's size."""
    width, setup = _SURFACES[surface]
    page = _open_page(browser, remote_url, width)
    try:
        page.evaluate(f"() => {{ {setup} }}")
        page.evaluate(_LIST_ONE_CHAT_JS)
        _deliver(page, _TWO_TASKS)
        # Check the sidebar and each app while its text is actually painted.
        visible = [shown_panel_fonts(page, _CHAT_SUMMARY, _DAY_LABEL)]
        assert page.locator(".recommendation-row:not([inert])").is_visible()
        _open_app(page, "skills")
        _deliver_global_sections(page)
        for app in ("skills", "connectors", "spend", "schedule"):
            _open_app(page, app)
            if app == "schedule":
                _unfold_and_edit_the_jobs(page)
            visible.append(shown_panel_fonts(
                page, _CHAT_SUMMARY, _DAY_LABEL, root=f"#{app}-app .kapp-main"
            ))
        idle = " ".join(visible)
        for name in (
            "sidebar-panel-name", "sidebar-panel-sub", "app-monogram", "spend-model-name",
            "sidebar-inline-form-label", "skill-state review", "skill-state added",
            "skill-severity medium", "skill-finding-where", "skill-add-anyway", "skill-cancel",
            "meta-section-example", "meta-example-cmd", "launcher-tile-name", "sched-what",
            "sched-last", "recommendation-kind",
        ):
            assert name in idle, (name, idle)
        # The four apps showed in the side panel (in the drawer of a
        # narrow page, which stays open over the chat): none made a tab.
        tabs = page.evaluate("() => window._testApi.openTabs()")
        assert not [tab["id"] for tab in tabs if tab["isContentTab"]], tabs
        # The texts of a running task's Task Info line, open in the
        # chat: its header, its progress (the status line of a dated
        # update, the report), its rows.
        now = int(datetime.datetime.now().timestamp() * 1000)
        _show_task_update(page, _REPORT, updatedAt=now)
        running = shown_panel_fonts(page, _CHAT_SUMMARY, _DAY_LABEL, root="#task-info")
        assert "meta-info-status" in running and "meta-value" in running, running
        assert {"H1", "H2", "H4", "STRONG", "B", "TH", "TD", "CODE"} <= set(running.split())
        fonts = page.evaluate(_FONTS_JS, [_CHAT_SUMMARY, _DAY_LABEL])
        summary, label = fonts["summary"], fonts["label"]
        for selector, font in fonts["rows"].items():
            assert font == summary, (selector, fonts)
        for selector, font in fonts["details"].items():
            assert [font[0], font[1], font[3]] == [label[0], label[1], label[3]], (
                selector, fonts,
            )
        for selector, font in fonts["fields"].items():
            assert font[:4] == summary[:4], (selector, fonts)
    finally:
        page.close()


# The Tags row of the Task Info list: its chips' names and how many
# lines they take, each remove button's box, whether the list overflows
# sideways, and the add select's options and state.
_TAGS_ROW_JS = """
() => {
  const row = document.getElementById('meta-tags');
  const list = document.getElementById('meta-list');
  const chips = [...row.querySelectorAll('.meta-tag')];
  const add = row.querySelector('.meta-tag-add');
  return {
    chips: chips.map(c => c.firstChild.data),
    lines: new Set(chips.map(c => Math.round(c.getBoundingClientRect().top))).size,
    removes: [...row.querySelectorAll('.meta-tag-remove')].map(b => {
      const r = b.getBoundingClientRect();
      return Math.min(r.width, r.height);
    }),
    overflows: list.scrollWidth > list.clientWidth,
    options: add ? [...add.options].map(o => o.textContent) : null,
    locked: add ? add.disabled : null,
  };
}
"""

_FOCUS_RING_JS = """
() => {
  const cs = getComputedStyle(document.activeElement);
  return [document.activeElement.className, cs.outlineStyle, cs.outlineWidth];
}
"""


@pytest.mark.parametrize("touch", [False, True], ids=["desktop", "phone"])
def test_the_tags_row_lays_out_the_tags_of_the_task(
    browser: Browser, remote_url: str, touch: bool
) -> None:
    """The Tags row in a real browser, in the open Task Info line of
    the chat's task, painted with three tags, one tag, and every tag
    at once.  The chips and their buttons are set in the side panel's
    fonts; the chips wrap inside the line; a remove button takes a
    finger on a phone (24px at least) and shows the keyboard focus;
    the lone tag of a task cannot be removed.  What the row asks the
    daemon and what an edit does there is checked against a daemon, in
    test_meta_panel_round_trips.py."""
    page = _open_page(browser, remote_url, *((390, 844) if touch else (1400, 900)), touch=touch)
    task_id = "a" * 32

    def tags(names: list[str]) -> dict[str, Any]:
        _deliver(page, {
            "type": "taskTags", "taskId": task_id, "tags": names,
            "allTags": list(ALL_TAGS), "editable": True,
        })
        return cast(dict[str, Any], page.evaluate(_TAGS_ROW_JS))

    try:
        # The task's text opens the transcript; the Task Info line
        # follows it, folded, and the reader opens it.
        _deliver(page, {"type": "setTaskText", "text": "Compare the two parsers"})
        _deliver(page, {"type": "clear"})
        header = page.locator("#output > .task-panel + #task-info > .tc-h")
        if touch:
            header.tap()
        else:
            header.click()
        page.evaluate(_LIST_ONE_CHAT_JS)
        _deliver(page, {"type": "task_settings", "settings": {"task_id": task_id}})

        row = tags(["work", "coding", "testing"])
        assert row["chips"] == ["work", "coding", "testing"] and len(row["removes"]) == 3
        rest = [name for name in ALL_TAGS if name not in row["chips"]]
        assert row["options"] == ["+ Add tag", *rest] and row["overflows"] is False
        shown = shown_panel_fonts(page, _CHAT_SUMMARY, _DAY_LABEL, root="#task-info").split()
        assert {"meta-tag", "meta-tag-remove"} <= set(shown), shown
        if touch:
            assert min(row["removes"]) >= 24, row
        else:
            # Tab from the Task id reaches the first chip's button, ringed.
            page.locator("#meta-task-id").focus()
            page.keyboard.press("Tab")
            assert page.evaluate(_FOCUS_RING_JS) == ["meta-tag-remove", "solid", "1px"]

        row = tags(["work"])
        assert (row["chips"], row["removes"], len(row["options"])) == (["work"], [], len(ALL_TAGS))
        row = tags(list(ALL_TAGS))
        assert row["lines"] > 1 and row["overflows"] is False and row["options"] is None, row
    finally:
        page.close()


# The room left and right of the first element at each selector inside
# the padding box of the panel with the given id.
_INSETS_JS = """
([panelId, selectors]) => {
  const panel = document.getElementById(panelId);
  const left = panel.getBoundingClientRect().left + panel.clientLeft;
  return Object.fromEntries(selectors.map(selector => {
    const rect = document.querySelector(selector).getBoundingClientRect();
    return [selector, [rect.left - left, left + panel.clientWidth - rect.right]];
  }));
}
"""


def panel_insets(page: Page, panel_id: str, selectors: list[str]) -> dict[str, list[float]]:
    """Measure how far inside a side panel its elements start and end.

    Returns:
        For the first element at each of ``selectors``, the room left
        and right of it inside the padding box of the panel ``panel_id``.
    """
    insets: dict[str, list[float]] = page.evaluate(_INSETS_JS, [panel_id, selectors])
    return insets


# The corner and the vertical padding of the first element at each
# selector.
_SHAPES_JS = """
selectors => selectors.map(selector => {
  const cs = getComputedStyle(document.querySelector(selector));
  return [cs.borderTopLeftRadius, cs.paddingTop, cs.paddingBottom];
})
"""

_CHAT_ROW = "#history-list .history-chat-header"
_BOXED_ROWS = [".sched-row", ".skill-row", ".skill-found-row"]


@pytest.mark.parametrize("surface", list(_SURFACES))
def test_a_panel_row_is_boxed_like_a_chat_row(
    browser: Browser, remote_url: str, surface: str
) -> None:
    """Skills, Schedule and Spend share a row inset. Scrollers extend to
    the app edges while the text sits inside the fill, and a job or skill
    keeps the rounded corners and vertical padding of a Chats row."""
    width, setup = _SURFACES[surface]
    page = _open_page(browser, remote_url, width, height=500)
    try:
        page.evaluate(f"() => {{ {setup} }}")
        page.evaluate(_LIST_ONE_CHAT_JS)
        _open_app(page, "skills")
        _deliver_global_sections(page)
        insets = panel_insets(page, "skills-app", [".skill-row", ".skill-found-row"])
        _open_app(page, "connectors")
        grid = "#meta-apps-list"
        assert panel_insets(page, "connectors-app", [grid])[grid] == pytest.approx([0, 0], abs=0.5)
        _open_app(page, "schedule")
        name = ".sched-row .sidebar-panel-name"
        insets |= panel_insets(page, "schedule-app", [".sched-row", name])
        _open_app(page, "spend")
        insets |= panel_insets(page, "spend-app", [".spend-model-row"])
        row = insets[".sched-row"]
        assert min(row) > 0 and insets[name][0] > row[0], insets
        for selector in (".skill-row", ".skill-found-row", ".spend-model-row"):
            assert insets[selector] == pytest.approx(row, abs=0.5), (selector, insets)
        shapes = page.evaluate(_SHAPES_JS, [_CHAT_ROW, *_BOXED_ROWS])
        assert shapes.count(shapes[0]) == len(shapes), shapes
    finally:
        page.close()


def _cron_jobs(count: int) -> dict[str, object]:
    """``count`` jobs that have not run yet, as the daemon lists them:
    a job's times are epoch milliseconds, 0 where it has none."""
    next_run = int(datetime.datetime(2099, 1, 1, 9, tzinfo=datetime.UTC).timestamp() * 1000)
    return {
        "type": "cronJobs",
        "jobs": [
            {
                "id": f"j{i}", "name": f"Job {i}", "schedule": "0 9 * * *",
                "kind": "prompt", "what": f"task {i}", "enabled": True,
                "running": False, "nextRunAt": next_run, "lastRunAt": 0,
                "lastStatus": "", "lastEndedAt": 0, "lastTaskId": "", "lastChatId": "",
                "workDir": "",
            }
            for i in range(count)
        ],
    }


def test_keyboard_and_pointer_resize_stop_at_the_announced_limits(
    browser: Browser, two_sections_url: str,
) -> None:
    """A drag that turns back from the maximum tracks its original starting point."""
    page = _open_sidebar(browser, two_sections_url)
    try:
        # The composer would take the keyboard from the boundary between
        # two presses.
        _let_the_composer_take_the_keyboard(page)
        resizer = _section_resizer(page)
        resizer.focus()
        for _ in range(50):
            page.keyboard.press("ArrowUp")
        floor, _ = _body_heights(page)
        stored = page.evaluate("key => localStorage.getItem(key)", _APPS_HEIGHT)
        assert stored == str(round(floor))
        assert resizer.get_attribute("aria-valuenow") == stored
        minimum = page.locator(_APPS_BODY).evaluate(
            "el => parseFloat(getComputedStyle(el).minHeight)"
        )
        assert floor == pytest.approx(minimum, abs=1)
        resizer.press("ArrowDown")
        start, _ = _body_heights(page)
        assert start == pytest.approx(floor + 16, abs=1), resizer.get_attribute("aria-valuenow")
        box = resizer.bounding_box()
        assert box is not None
        x = box["x"] + box["width"] / 2
        y = box["y"] + box["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x, 895, steps=8)
        capped, remaining = _body_heights(page)
        assert start + 50 < capped < 895 - y and remaining > 0
        assert resizer.get_attribute("aria-valuemax") == str(math.floor(capped + 0.5))
        page.mouse.move(x, y + 50, steps=4)
        page.mouse.up()
        assert _body_heights(page)[0] == pytest.approx(start + 50, abs=2)
    finally:
        page.close()
