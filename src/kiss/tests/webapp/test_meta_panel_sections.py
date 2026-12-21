# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end geometry tests for the side panel's sections and for the
Task Info line of the chat.

The right-hand side panel stacks SECTIONS (``.meta-section`` in
``chat.html``, the ``metasections`` block of ``main.js``): Machines
and the sections after it.  Each one is collapsible from its header
chevron, scrolls inside its share of the panel, and the separator
between two of them (``.meta-section-resizer``) drags the boundary.
Task Info is no section of the panel: it is a line of the chat, after
the task's text, whose body shows the running task's progress (its
task update) over the list of the task's properties.
These checks need a layout engine, so they run the released remote
webapp page (``_build_html()`` as a release runs it, plus the released
media assets) in headless Chromium and measure:

* the task's progress is the first thing in the body of the open Task
  Info line, the list right under it, and the chat scrolls the two
  with the rest of the transcript; its refresh button stands at the
  progress's top right corner; the progress goes when the task ends
  and the line stays; a task that starts leaves the panel as it is;
* two expanded sections (Machines and a panel added the way
  chat.html documents it) share the panel equally, whatever their
  content; the last body reaches the strip that ends the panel (its
  buttons reload the app and set its appearance and text size) and
  scrolls;
* on every surface (remote desktop and mobile drawer) all expanded
  bodies are equally tall, the strip is the panel's last item, right
  under the last section and down to the panel's bottom edge, and a
  drag leaves the bodies above the moved boundary alone;
* the Spend section's heatmap fills the panel's width with 11px week
  columns, pinned to the latest week, scrolls back to the oldest day
  with its pager, shades the cells by cost and shows a tooltip above
  the hovered cell;
* dragging the separator down grows the body above and shrinks the one
  below by the same amount, the height persists across a reload, and a
  double-click restores the equal share; the arrow keys resize too;
* collapsing a section hides its body (the header stays) and the
  remaining expanded section fills the panel down to the strip;
  collapsing both leaves two headers and no separator handle;
* on a short window both headers stay visible and the bodies scroll;
* the mobile drawer shows the same sections, its close button clear of
  the first header; the task's refresh button, which that header once
  held, takes the tap in the chat's Task Info line.

No mocks, patches or fakes: a real HTTP server serves the real assets
to a real browser.  The page's outgoing ``postMessage`` calls are
recorded (the same observation the jsdom suites make) so the test can
answer the ``getTaskUpdate`` poll, which the open Task Info line of a
running task starts, with the token the page chose.
"""

from __future__ import annotations

import datetime
import functools
import http.server
import json
import math
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from playwright.sync_api import Browser, Locator, Page, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from kiss.agents.sorcar.task_metadata import ALL_TAGS
from kiss.agents.third_party_agents import auth_status
from kiss.server.web_server import MEDIA_DIR
from kiss.tests.conftest import (
    PageServer,
    goto_retrying_network_change,
    mark_version_seen,
    reload_retrying_network_change,
)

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


def _extra_section(name: str) -> str:
    """A panel added the way chat.html documents it: one more section
    (a header with a toggle, a body of forty lines) plus its resizer."""
    key = name.lower()
    return (
        f'<section class="meta-section" id="meta-section-{key}">'
        '<div class="sidebar-hdr meta-section-hdr">'
        '<button type="button" class="meta-section-toggle" aria-expanded="true" '
        f'aria-controls="meta-{key}-body"><span>{name}</span></button></div>'
        f'<div id="meta-{key}-body" class="meta-section-body">'
        + "".join(f"<p>{key} line {i}</p>" for i in range(40))
        + "</div></section>"
        '<div class="meta-section-resizer" role="separator" aria-orientation="horizontal" '
        f'aria-label="Resize the {name} section" tabindex="0"></div>'
    )


# Where the strip along the side panel's bottom (#meta-footer: the
# button that reloads the app, the appearance and text size buttons)
# stands: `last` says whether it is the last item of the panel's
# column, `over` how far under the lowest of the items before it its
# top edge is, and `under` how far over the panel's bottom edge its
# bottom edge.  The items before it are the sections' headers, bodies
# and separators: a section is `display: contents`, and so is the
# pane of a tabbed one.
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

# The body on show of the side panel's first section (the one with the
# id ``meta-users``): its one body where the section has no tabs, the
# body of the picked tab where it has, and the first of its bodies
# while the section is folded and none shows.
_FIRST_BODY_JS = """function firstBody() {
  const bodies = Array.from(document.querySelectorAll('#meta-users .meta-section-body'));
  return bodies.find(body => body.getClientRects().length > 0) || bodies[0];
}"""


_GEOMETRY_JS = """
() => {
  FIRST_BODY
  const rect = id => document.getElementById(id).getBoundingClientRect();
  const shown = el => el.getClientRects().length > 0;
  const panel = document.getElementById('meta-panel');
  const pr = panel.getBoundingClientRect();
  // The body of Machines, the first section of the stack, and the
  // body of the Extra panel after it (a page without that panel
  // measures none).
  const machines = firstBody();
  const extra = document.getElementById('meta-extra-body');
  const extraRect = extra ? extra.getBoundingClientRect() : {height: 0, bottom: 0};
  // Machines and the added panels only: the workspace (Apps ·
  // Explorer · Source Control) and the other global (Skills ·
  // Extensions · Plugins, Connectors · Schedule · Spend,
  // Recommendations) sections (hidden by _open_page unless asked
  // for) are measured separately.
  const isGlobal = el =>
    el && ['meta-explorer', 'meta-skills', 'meta-apps',
           'meta-recommendations'].includes(el.id);
  const resizers = Array.from(
    document.querySelectorAll('#meta-panel > .meta-section-resizer'))
    .filter(r => !isGlobal(r.previousElementSibling));
  const hdrs = Array.from(document.querySelectorAll('#meta-panel .meta-section-hdr'))
    .filter(h => !isGlobal(h.parentElement));
  return {
    // The sections end where the strip along the panel's bottom begins.
    sectionsBottom: rect('meta-footer').top,
    panelTop: pr.top,
    machinesShown: shown(machines),
    machinesTop: machines.getBoundingClientRect().top,
    machinesHeight: machines.getBoundingClientRect().height,
    machinesBottom: machines.getBoundingClientRect().bottom,
    machinesScrolls: machines.scrollHeight > machines.clientHeight + 1,
    extraShown: !!extra && shown(extra),
    extraHeight: extraRect.height,
    extraBottom: extraRect.bottom,
    extraScrolls: !!extra && extra.scrollHeight > extra.clientHeight + 1,
    headers: hdrs.map(h => {
      const r = h.getBoundingClientRect();
      const toggle = h.querySelector('.meta-section-toggle');
      return {text: toggle.textContent,
              top: r.top, bottom: r.bottom,
              toggleRight: toggle.getBoundingClientRect().right,
              expanded: toggle.getAttribute('aria-expanded')};
    }),
    resizers: resizers.map(r => ({
      shown: shown(r), handle: !r.hidden && !r.classList.contains('static'),
      cursor: shown(r) ? getComputedStyle(r).cursor : null,
      top: r.getBoundingClientRect().top,
      height: r.getBoundingClientRect().height,
    })),
    storedH: localStorage.getItem('kiss-meta-section-h:meta-users'),
    storedCollapsed: {
      machines: localStorage.getItem('kiss-meta-section-collapsed:meta-users'),
      extra: localStorage.getItem('kiss-meta-section-collapsed:meta-section-extra'),
    },
  };
}
""".replace("FIRST_BODY", _FIRST_BODY_JS)


def _serve(directory: Path) -> Iterator[str]:
    """Serve ``directory`` over HTTP on an ephemeral port; yield its URL."""
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler,
        directory=str(directory),
    )
    httpd = PageServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}/index.html"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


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
        env=dict(os.environ, KISS_SINGULARITY="0"), stdout=subprocess.PIPE, check=True,
    )
    return child.stdout.decode("utf-8")


def _write_pages(root: Path, html: str) -> None:
    """Write the remote page *html* into *root* as ``index.html``.

    ``two.html`` and ``three.html`` beside it are the same page with
    one and two sections appended after the page's own (see
    ``two_sections_url`` and ``three_sections_url``)."""
    (root / "index.html").write_text(html, encoding="utf-8")
    # The sections go where chat.html says a new one does: after the
    # page's own, before the strip that ends the panel.
    marker = '<div id="meta-footer"'
    assert html.count(marker) == 1
    extra, more = _extra_section("Extra"), _extra_section("More")
    (root / "two.html").write_text(html.replace(marker, extra + marker), encoding="utf-8")
    (root / "three.html").write_text(
        html.replace(marker, extra + more + marker), encoding="utf-8"
    )


@pytest.fixture(scope="module")
def remote_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """Serve the released remote HTML page plus the released media
    assets, each file as it is."""
    root = tmp_path_factory.mktemp("remote-webapp")
    _write_pages(root, _released_html())
    (root / "media").symlink_to(MEDIA_DIR, target_is_directory=True)
    yield from _serve(root)


@pytest.fixture(scope="module")
def first_title() -> str:
    """The title of the first section of the side panel on the page
    that ``remote_url`` serves."""
    return "Machines"


@pytest.fixture(scope="module")
def first_rows() -> dict[str, object]:
    """A message of the daemon that gives that section's body more
    rows than any panel used here holds."""
    return _MANY_MACHINES


@pytest.fixture(scope="module")
def two_sections_url(remote_url: str) -> str:
    """The remote page with a panel (Extra) added per the chat.html recipe."""
    return remote_url.replace("index.html", "two.html")


@pytest.fixture(scope="module")
def three_sections_url(remote_url: str) -> str:
    """The remote page with two panels (Extra, More) added that way."""
    return remote_url.replace("index.html", "three.html")


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    """Launch one headless Chromium for the whole module."""
    with sync_playwright() as pw:
        chromium = pw.chromium.launch()
        try:
            yield chromium
        finally:
            chromium.close()


# Takes the workspace (Apps · Explorer · Source Control) and, of the
# global ones, the Skills · Extensions · Plugins and Connectors ·
# Schedule · Spend sections out of the stack (the `hidden` attribute;
# the panel watches it and re-applies the layout), leaving Machines and
# the panels a test page adds, which these geometry tests measure: the
# page itself keeps Recommendations hidden until a machine answers,
# and none answers these pages.
_HIDE_WORKSPACE_SECTIONS_JS = """
() => {
  document.getElementById('meta-explorer').hidden = true;
}
"""

_HIDE_GLOBAL_SECTIONS_JS = """
() => {
  for (const id of ['meta-explorer', 'meta-skills', 'meta-apps'])
    document.getElementById(id).hidden = true;
}
"""


# Resolves once two frames have been painted: every ResizeObserver of
# the page has then seen the layout the caller left.
_TWO_FRAMES_JS = "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"


def _pick_tab(page: Page, tab_id: str) -> None:
    """Pick the tab *tab_id* of a tabbed section (Connectors · Schedule ·
    Spend: ``meta-apps-tab``, ``meta-schedule-tab``, ``meta-spend-tab``),
    which shows the tab's pane in the place of the one on show."""
    page.click(f"#{tab_id}")
    pane = page.get_attribute(f"#{tab_id}", "aria-controls")
    page.wait_for_selector(f"#{pane}:not([hidden])", state="attached")


def _open_page(
    browser: Browser,
    url: str,
    width: int,
    height: int = 900,
    global_sections: bool = False,
    storage: dict[str, str] | None = None,
    fresh_profile: bool = False,
    touch: bool = False,
) -> Page:
    """Open the remote page at the given viewport with post recording.

    The workspace section (Apps · Explorer · Source Control) is always
    hidden: its apps open on, and its two views browse, a daemon this
    page has none of.  Unless
    ``global_sections``, the Skills · Extensions · Plugins and
    Connectors · Schedule · Spend sections are hidden too
    (Recommendations stays hidden: no machine answers this page), so only
    Machines and the panels the page adds share the panel.
    ``storage`` entries land in localStorage before the page's scripts
    run, the way a previous visit would have left them.  The profile
    has already seen the running version unless ``fresh_profile``: the
    first load of a version folds every section that folds, which
    leaves Recommendations alone open.  ``touch`` makes the page a
    phone's: a finger and no pointer to hover with."""
    page = browser.new_page(
        viewport={"width": width, "height": height}, has_touch=touch, is_mobile=touch,
    )
    page.add_init_script(_RECORD_POSTS_JS)
    page.add_init_script(_HOLD_DAEMON_UP_JS)
    if not fresh_profile:
        mark_version_seen(page)
    if storage:
        page.add_init_script(
            f"for (const [k, v] of Object.entries({json.dumps(storage)})) "
            "localStorage.setItem(k, v);"
        )
    goto_retrying_network_change(page, url)
    page.wait_for_selector("body.remote-chat", state="attached")
    page.evaluate(_PREPARE_JS)
    page.evaluate(
        _HIDE_GLOBAL_SECTIONS_JS if not global_sections else _HIDE_WORKSPACE_SECTIONS_JS
    )
    return page


def _deliver(page: Page, data: dict[str, object]) -> None:
    """Deliver a daemon message to main.js the way the shim does."""
    page.evaluate(
        "data => window.dispatchEvent(new MessageEvent('message', {data}))",
        data,
    )


def _hold_the_daemon_up(page: Page) -> None:
    """Report the daemon up and keep the shim from saying otherwise.

    The page has no daemon behind it, so the shim reports it down after
    every failed attempt to reach one.  Such a report ends an app
    action under way for the page (``abandonAppAction`` in main.js): the
    next repaint of the status line names the focused tile again.  A
    test that follows an action from its start to the daemon's answer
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
    """Search the registry from the Skills section and answer the search.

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


def _geometry(page: Page) -> dict[str, Any]:
    """Measure the panel's sections; see ``_GEOMETRY_JS``."""
    geo: dict[str, Any] = page.evaluate(_GEOMETRY_JS)
    return geo


def _check_the_strip_ends_the_panel(page: Page) -> None:
    """Check that the strip ends the side panel's column while a section
    is open: it is the panel's last item, it starts where the last
    section ends, with no gap and no overlap, and it ends at the
    panel's bottom edge; see ``_STRIP_PLACE_JS``."""
    place = page.evaluate(f"() => {{ {_STRIP_PLACE_JS} return stripPlace(); }}")
    assert place["last"], place
    assert [place["over"], place["under"]] == pytest.approx([0, 0], abs=0.5), place


def _section_resizer(page: Page) -> Locator:
    """The separator after Machines, the first section of the stack."""
    return page.locator("#meta-users + .meta-section-resizer")


def _drag_separator_by(page: Page, dy: float, after: str = "meta-users") -> None:
    """Drag the separator after the section with the id *after* (Machines,
    the first of the stack, unless another is named) down by *dy* pixels."""
    box = page.locator(f"#{after} + .meta-section-resizer").bounding_box()
    assert box is not None
    x = box["x"] + box["width"] / 2
    y = box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x, y + dy, steps=8)
    page.mouse.up()


def _toggle(page: Page, section_id: str) -> None:
    page.locator(f"#{section_id} .meta-section-toggle").click()


# The ids of the sections that are open, what the pinned Recommendations
# section shows (its buttons by name, its text), where its header lies
# under the separator over it (the one after the section with the
# given id) and over the bottom strip, where its body (the cards) lies
# between that header and the strip and between the two step buttons
# (each as [how far it ends from the cards' side, its height]), the
# free height over that separator, and how far that separator's end is
# under its section's header (next to the same of the folded Skills
# section, whose separator holds no free height).  A folded body has
# no box: its figures are 0.
_OPEN_SECTIONS_JS = """
above => {
  FIRST_BODY
  const rect = sel => document.querySelector(sel).getBoundingClientRect();
  const panel = document.getElementById('meta-panel');
  const section = document.getElementById('meta-recommendations');
  const body = rect('#meta-recommendations-list');
  const header = rect('#meta-recommendations .meta-section-hdr');
  const separator = rect('#' + above + ' + .meta-section-resizer');
  const [prev, next] = Array.from(
    section.querySelectorAll('.recommendation-step'), s => s.getBoundingClientRect());
  const under = id => rect('#' + id + ' + .meta-section-resizer').bottom
    - rect('#' + id + ' .meta-section-hdr').bottom;
  return {
    open: Array.from(document.querySelectorAll('#meta-panel > .meta-section:not(.collapsed)'),
                     s => s.id),
    buttons: Array.from(section.querySelectorAll('button'),
                        b => b.getAttribute('aria-label') || b.textContent),
    text: section.innerText.trim().split(/\\s*\\n\\s*/),
    stored: localStorage.getItem('kiss-meta-section-collapsed:meta-recommendations'),
    headerGap: header.top - separator.bottom,
    headerOverStrip: rect('#meta-footer').top - header.bottom,
    toggleLeft: rect('#meta-recommendations .meta-section-toggle').left - header.left,
    column: [body.left - header.left, body.right - header.right],
    steps: [[body.left - prev.right, prev.height], [next.left - body.right, next.height]],
    stepsInPanel: prev.left >= panel.getBoundingClientRect().left
      && next.right <= panel.getBoundingClientRect().right,
    bodyHeight: body.height,
    cardHeight: rect('.recommendation-row:not([inert])').height,
    gapAbove: body.top - header.bottom,
    gapBelow: rect('#meta-footer').top - body.bottom,
    freeAbove: separator.top - rect('#' + above + ' .meta-section-hdr').bottom,
    separatorUnder: [under(above), under('meta-skills')],
    machinesHeight: firstBody().getBoundingClientRect().height,
    share: parseFloat(panel.style.getPropertyValue('--meta-body-share')),
    panelOverflows: panel.scrollHeight > panel.clientHeight,
  };
}
""".replace("FIRST_BODY", _FIRST_BODY_JS)

_TWO_TASKS: dict[str, object] = {
    "type": "recommendations", "generatedAt": 1, "tasks": ["Fix the parser", "Run the tests"],
}


def test_a_fresh_profile_shows_only_the_pinned_recommendations(
    browser: Browser, remote_url: str
) -> None:
    """The first load after an install or an update folds every section
    of the stack and opens Recommendations, whatever the profile
    stored: Recommendations (its header, whose chevron at the top left
    folds it, over its card between the < and > buttons; hidden until
    the machine has answered) is alone with the folded headers, as tall as its
    card and pinned to the bottom strip, the free height over it and
    over the separator of the section shown above it.  It stays there
    when another section opens; its chevron folds it down to its header
    over the strip, and the next load of the same version keeps the
    user's choices."""
    page = _open_page(
        browser, remote_url, 1200, global_sections=True, fresh_profile=True,
        storage={"kiss-meta-section-collapsed:meta-recommendations": "1"},
    )
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        # Before the machine answers the section is not on screen.  An
        # answer without a task brings it on show over the strip: its
        # body says that there is none yet, with the command that
        # suggests some, and the panel holds all of it.
        assert page.locator("#meta-recommendations").is_hidden()
        _deliver(page, {"type": "recommendations", "generatedAt": 0, "tasks": []})
        note = page.locator("#meta-recommendations-empty")
        assert " ".join(note.inner_text().split()) == (
            "No recommendations yet. Sorcar suggests tasks every six hours."
            " To get some now, send /recommendations now"
        )
        waiting = page.evaluate("""() => {
          const panel = document.getElementById('meta-panel');
          const box = panel.getBoundingClientRect();
          const note = document.getElementById('meta-recommendations-empty')
            .getBoundingClientRect();
          return {
            noteHeight: note.height,
            inPanel: note.left >= box.left && note.right <= box.right
              && note.bottom <= box.bottom,
            overflow: panel.scrollHeight - panel.clientHeight,
          };
        }""")
        assert waiting["noteHeight"] > 10 and waiting["inPanel"], waiting
        assert waiting["overflow"] == 0, waiting
        _deliver(page, _TWO_TASKS)
        assert note.is_hidden()
        fresh = page.evaluate(_OPEN_SECTIONS_JS, "meta-apps")
        assert fresh["open"] == ["meta-recommendations"], fresh
        # The section's name, on the chevron that folds it, and the task
        # on show are all its text, and its controls are that chevron,
        # the button that fills the window with the section and the two
        # step buttons: no position counter, no status line.
        assert [fresh["buttons"], fresh["text"], fresh["stored"]] == [
            ["Recommendations", "Expand Recommendations",
             "Previous recommendation", "Next recommendation"],
            ["Recommendations", "Fix the parser"], None,
        ], fresh
        assert page.evaluate("localStorage.getItem('kiss-meta-sections-version')")
        # The header is right under the separator (whose 2px margin
        # parts them), its chevron at its left end: the top left of the
        # section.  The body is its card, 4px under the header and right
        # over the strip (no gap under the card), in the panel's column:
        # the step buttons stand in the panel's padding beside it, as
        # tall as the card.  The
        # panel is empty from the folded headers down to the separator,
        # and that counts as free height.
        assert [fresh["headerGap"], fresh["toggleLeft"]] == pytest.approx([2, 0], abs=0.5), fresh
        assert fresh["column"] == pytest.approx([0, 0], abs=0.5), fresh
        assert [*fresh["steps"][0], *fresh["steps"][1]] == pytest.approx(
            [0, fresh["cardHeight"]] * 2, abs=0.5,
        ), fresh
        assert fresh["stepsInPanel"], fresh
        assert fresh["bodyHeight"] == pytest.approx(fresh["cardHeight"], abs=0.5), fresh
        assert 20 < fresh["cardHeight"] < 60, fresh
        assert fresh["gapAbove"] == pytest.approx(4, abs=0.5), fresh
        assert fresh["gapBelow"] == pytest.approx(0, abs=0.5), fresh
        assert fresh["freeAbove"] > 300, fresh
        assert fresh["share"] == pytest.approx(fresh["bodyHeight"] + fresh["freeAbove"], abs=0.5)
        # With Connectors · Schedule · Spend out of the panel the
        # separator over the card is the one of Skills · Extensions ·
        # Plugins, and the free height is over that one.
        page.evaluate("document.getElementById('meta-apps').hidden = true")
        _deliver(page, _TWO_TASKS)
        moved = page.evaluate(_OPEN_SECTIONS_JS, "meta-skills")
        assert [moved["headerGap"], moved["gapBelow"]] == pytest.approx([2, 0], abs=0.5), moved
        assert moved["freeAbove"] > 300, moved
        page.evaluate("document.getElementById('meta-apps').hidden = false")
        _deliver(page, _TWO_TASKS)
        # The user opens Machines: it fills the panel down to the
        # card, which stays right over the strip, its separator as far
        # under the header of Connectors · Schedule · Spend as any
        # other is under its own ...
        _toggle(page, "meta-users")
        opened = page.evaluate(_OPEN_SECTIONS_JS, "meta-apps")
        assert opened["open"] == ["meta-users", "meta-recommendations"], opened
        assert opened["bodyHeight"] == pytest.approx(fresh["bodyHeight"], abs=0.5), opened
        assert [opened["headerGap"], opened["gapBelow"]] == pytest.approx([2, 0], abs=0.5), opened
        assert opened["freeAbove"] == pytest.approx(0, abs=0.5), opened
        assert opened["separatorUnder"] == pytest.approx([11, 11], abs=0.5), opened
        assert opened["machinesHeight"] > 300 and not opened["panelOverflows"], opened
        # The chevron of Recommendations folds it alone: its header
        # stays, as far over the strip's line (6px) as a folded header
        # is over a separator's, and Machines takes the card's room
        # (the card and the 4px over it, less those 6px).
        _toggle(page, "meta-recommendations")
        folded = page.evaluate(_OPEN_SECTIONS_JS, "meta-apps")
        assert [folded["open"], folded["stored"]] == [["meta-users"], "1"], folded
        assert [folded["bodyHeight"], folded["text"]] == [0, ["Recommendations"]], folded
        assert folded["headerOverStrip"] == pytest.approx(6, abs=0.5), folded
        assert folded["machinesHeight"] == pytest.approx(
            opened["machinesHeight"] + opened["bodyHeight"] - 2, abs=1,
        ), folded
        assert not folded["panelOverflows"], folded
        open_ids = (
            "() => Array.from(document.querySelectorAll("
            "'#meta-panel > .meta-section:not(.collapsed)'), s => s.id)"
        )
        reload_retrying_network_change(page)
        page.wait_for_selector("body.remote-chat", state="attached")
        # ... and a reload of the same version keeps both choices: the
        # tasks that arrive find the section folded, until its chevron
        # opens it again.
        page.evaluate(_PREPARE_JS)
        _deliver(page, _TWO_TASKS)
        assert page.evaluate(open_ids) == ["meta-users"]
        assert page.locator("#meta-recommendations-list").is_hidden()
        _toggle(page, "meta-recommendations")
        assert page.evaluate(open_ids) == ["meta-users", "meta-recommendations"]
        assert page.locator(".recommendation-row:not([inert])").is_visible()
    finally:
        page.close()


# The Recommendations body: the tasks whose cards show (a card sliding
# out is visible only while it slides, so it does not count), the
# animation each card runs, the body's middle and height, the cards'
# heights and how many different tops they have (one: they fill a grid
# cell), and what the message box and the keyboard focus hold.
_RECOMMENDATIONS_JS = """
() => {
  FIRST_BODY
  const panel = document.getElementById('meta-panel');
  const list = document.getElementById('meta-recommendations-list');
  const rows = Array.from(list.children);
  const box = list.getBoundingClientRect();
  return {
    shown: rows.filter(r => getComputedStyle(r).visibility === 'visible'
                            && !r.classList.contains('recommendation-out'))
      .map(r => r.dataset.task),
    slides: rows.map(r => getComputedStyle(r).animationName),
    middle: [box.left + box.width / 2, box.top + box.height / 2],
    bodyHeight: box.height,
    cardHeights: rows.map(r => r.getBoundingClientRect().height),
    tops: new Set(rows.map(r => Math.round(r.getBoundingClientRect().top))).size,
    scrolls: list.scrollHeight > list.clientHeight + 1,
    share: parseFloat(panel.style.getPropertyValue('--meta-body-share')),
    machinesHeight: firstBody().getBoundingClientRect().height,
    panelOverflows: panel.scrollHeight > panel.clientHeight,
    focused: document.activeElement.dataset.task || document.activeElement.id
      || document.activeElement.getAttribute('aria-label'),
    composer: document.getElementById('task-input').value,
  };
}
""".replace("FIRST_BODY", _FIRST_BODY_JS)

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
    as tall as the longest task needs, and one of them shows: the next
    slides in every 30 seconds as the one before slides out, unless
    the pointer is over the card or a step button, or the keyboard
    focus on one of them.  The < button brings the task before back,
    sliding the other way, and > the next.  The list clips the sliding
    cards at its sides, and under prefers-reduced-motion the slide
    takes no time.  A card off show takes neither the focus nor a
    click.  A task taller than a third of the window, or than an equal
    share of the panel when that is less, is cut there and scrolls."""
    short, long = "Fix the parser", ("Review the open pull requests and " * 6).strip()
    words, more = ("word " * 900).strip(), ("more " * 900).strip()
    page = _open_page(browser, remote_url, 1400, global_sections=True, fresh_profile=True)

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
        # Six lines of text and the card's padding.
        assert first["cardHeights"] == [first["bodyHeight"]] * 2 and first["bodyHeight"] > 100
        assert page.evaluate(
            "getComputedStyle(document.getElementById('meta-recommendations-list')).overflowX"
        ) == "hidden"
        # A slide takes 0.45 s of real time, which the page's clock does
        # not hold; a minute here, so the test can look at one under way.
        duration = "getComputedStyle(document.documentElement).getPropertyValue('--dur-slide')"
        assert page.evaluate(duration).strip() == "0.45s"
        page.evaluate("document.documentElement.style.setProperty('--dur-slide', '60s')")
        page.clock.run_for(29_999)
        assert look()["shown"] == [short]
        page.clock.run_for(1)
        second = look()
        assert second["shown"] == [long], second
        assert second["slides"] == [
            "recommendation-slide-out", "recommendation-slide-in",
        ], second
        assert second["bodyHeight"] == first["bodyHeight"], (first, second)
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
        assert look()["shown"] == [short]
        back, gone = page.evaluate(_HOLD_SLIDE_JS, short), page.evaluate(_HOLD_SLIDE_JS, long)
        assert back["visible"] and back["shift"] < -10, back
        assert gone["visible"] and gone["shift"] > 10, gone
        assert page.evaluate(_END_SLIDES_JS) == {"visible": [short], "moved": 0}
        page.locator(".recommendation-step[data-step='1']").click()
        assert look()["shown"] == [long]
        assert page.evaluate(_HOLD_SLIDE_JS, long)["shift"] > 10
        assert page.evaluate(_END_SLIDES_JS) == {"visible": [long], "moved": 0}
        # The pointer over the body (it is on the > button, then on the
        # card) keeps the task; so does the keyboard focus, which Tab
        # takes from the card to the > button, not to the card off
        # show, and then out of the body, to the first button of the
        # strip under the sections (the one that reloads the app).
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
        page.keyboard.press("Tab")
        page.clock.run_for(30_000)
        held = look()
        assert [held["shown"], held["focused"]] == [[long], "Next recommendation"], held
        page.keyboard.press("Tab")
        assert look()["focused"] == "app-refresh-btn"
        page.clock.run_for(30_000)
        assert look()["shown"] == [short]
        # Once the slide is over the long card lies over the short one,
        # hidden: a click there opens the one on show.
        assert page.evaluate(_END_SLIDES_JS) == {"visible": [short], "moved": 0}
        page.mouse.click(*first["middle"])
        assert look()["composer"] == short
        # A task taller than a third of the window (33vh of 900px) is
        # cut there and scrolls, though the folded panel has more room.
        # In a 400px window an equal share is less than its third (132px)
        # once Machines, open above the card, has the other share: the
        # task is cut at the share.  The next card shows from its top.
        _deliver(page, {"type": "recommendations", "generatedAt": 1, "tasks": [words, more]})
        capped = look()
        assert capped["scrolls"] and not capped["panelOverflows"], capped
        assert capped["share"] > 297, capped
        assert capped["bodyHeight"] == pytest.approx(297, abs=0.5), capped
        page.set_viewport_size({"width": 1400, "height": 400})
        _toggle(page, "meta-users")
        cut = look()
        assert cut["scrolls"] and not cut["panelOverflows"], cut
        assert cut["share"] < 132, cut
        assert cut["bodyHeight"] == pytest.approx(cut["share"], abs=0.5), cut
        assert cut["machinesHeight"] == pytest.approx(cut["share"], abs=0.5), cut
        scroll_top = "document.getElementById('meta-recommendations-list').scrollTop"
        assert page.evaluate(f"{scroll_top} = 300, {scroll_top}") == 300
        page.clock.run_for(30_000)
        assert page.evaluate(scroll_top) == 0 and look()["shown"] == [more]
        page.evaluate("document.documentElement.style.removeProperty('--dur-slide')")
        page.emulate_media(reduced_motion="reduce")
        assert page.evaluate(duration).strip() == "0s"
    finally:
        page.close()


# The Task Info line of the chat: where it stands (its parent's id and
# whether the box before it is the task's text), whether it is open,
# where its header, its body, the progress and its parts (the refresh
# button, the status line, the time left, the report) and the list
# under them lie (null for one that has no box), where the body's
# content starts and ends (inside its padding), where the chat lies
# and which of the two scrolls, and the side panel's headers, its
# separators and its open sections.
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
    headers: Array.from(document.querySelectorAll('#meta-panel .meta-section-hdr'))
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
        # the side panel's one section here is Machines.
        idle = page.evaluate(_PROGRESS_JS)
        assert [idle["parent"], idle["expanded"]] == ["welcome", "false"], idle
        assert idle["header"] is not None and idle["body"] is None, idle
        assert idle["headers"] == [first_title] and idle["separators"] == 0, idle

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
        assert [geo["headers"], geo["separators"], geo["open"]] == [
            idle["headers"], idle["separators"], idle["open"],
        ], (idle, geo)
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


def test_two_expanded_sections_share_the_panel_equally(
    browser: Browser, two_sections_url: str, first_title: str, first_rows: dict[str, object]
) -> None:
    page = _open_page(browser, two_sections_url, 1200)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        geo = _geometry(page)
        assert [h["text"] for h in geo["headers"]] == [first_title, "Extra"]
        assert [h["expanded"] for h in geo["headers"]] == ["true", "true"]
        # The two bodies are equally tall, whatever their content.
        assert geo["machinesShown"] and geo["extraShown"], geo
        assert geo["machinesHeight"] == pytest.approx(geo["extraHeight"], abs=1), geo
        # The last one reaches the strip at the panel's bottom and scrolls.
        assert geo["extraBottom"] == pytest.approx(geo["sectionsBottom"], abs=2), geo
        assert geo["extraScrolls"], geo
        # One separator between them, a real handle; none after the last.
        assert [r["shown"] for r in geo["resizers"]] == [True, False]
        assert geo["resizers"][0]["handle"] is True
        assert geo["resizers"][0]["cursor"] == "row-resize"
        assert geo["machinesTop"] < geo["resizers"][0]["top"] < geo["headers"][1]["top"]

        # More machines than the first body holds: the two bodies stay
        # equally tall, and the body of Machines scrolls.
        _deliver(page, first_rows)
        full = _geometry(page)
        assert full["machinesHeight"] == pytest.approx(full["extraHeight"], abs=1), full
        assert full["machinesScrolls"], full
        assert [r["shown"] for r in full["resizers"]] == [True, False]

        # A task's progress is content of the chat: a task that runs,
        # its report a long one, moves nothing in the panel.
        _show_task_update(page, _LONG_REPORT)
        assert _geometry(page) == full
    finally:
        page.close()


def test_drag_moves_the_boundary_persists_and_dblclick_restores(
    browser: Browser, two_sections_url: str, first_rows: dict[str, object]
) -> None:
    page = _open_page(browser, two_sections_url, 1200)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        _deliver(page, first_rows)
        before = _geometry(page)
        _drag_separator_by(page, 150)
        after = _geometry(page)
        assert after["machinesHeight"] == pytest.approx(before["machinesHeight"] + 150, abs=2), (
            before,
            after,
        )
        assert after["extraHeight"] == pytest.approx(before["extraHeight"] - 150, abs=2), (
            before,
            after,
        )
        assert after["extraBottom"] == pytest.approx(after["sectionsBottom"], abs=2)
        assert after["storedH"] == str(round(after["machinesHeight"]))
        assert _section_resizer(page).get_attribute("aria-valuenow") == after["storedH"]

        # Dragged up, the body of Machines is shorter than before and
        # scrolls its rows.
        _drag_separator_by(page, -400)
        shrunk = _geometry(page)
        assert shrunk["machinesHeight"] < before["machinesHeight"], (before, shrunk)
        assert shrunk["machinesScrolls"] is True, shrunk
        assert shrunk["extraBottom"] == pytest.approx(shrunk["sectionsBottom"], abs=2)

        # The height survives a reload.
        reload_retrying_network_change(page)
        page.wait_for_selector("body.remote-desktop", state="attached")
        page.evaluate(_PREPARE_JS)
        page.evaluate(_HIDE_GLOBAL_SECTIONS_JS)
        reloaded = _geometry(page)
        assert reloaded["machinesHeight"] == pytest.approx(shrunk["machinesHeight"], abs=2), (
            shrunk,
            reloaded,
        )

        # Double-click restores the equal share.
        _section_resizer(page).dblclick()
        restored = _geometry(page)
        assert restored["machinesHeight"] == pytest.approx(before["machinesHeight"], abs=2)
        assert restored["storedH"] is None

        # Arrow keys move the boundary by 16px steps.
        _section_resizer(page).focus()
        page.keyboard.press("ArrowDown")
        page.keyboard.press("ArrowDown")
        keyed = _geometry(page)
        assert keyed["machinesHeight"] == pytest.approx(before["machinesHeight"] + 32, abs=2)
        page.keyboard.press("ArrowUp")
        keyed = _geometry(page)
        assert keyed["machinesHeight"] == pytest.approx(before["machinesHeight"] + 16, abs=2)
    finally:
        page.close()


def test_collapsing_hides_the_body_and_the_other_section_fills(
    browser: Browser, two_sections_url: str
) -> None:
    page = _open_page(browser, two_sections_url, 1200)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")

        _toggle(page, "meta-section-extra")
        geo = _geometry(page)
        assert geo["headers"][1]["expanded"] == "false"
        assert geo["extraShown"] is False
        assert geo["storedCollapsed"]["extra"] == "1"
        # The header is still there, and the separator stays as a
        # divider but is no longer a handle.
        assert geo["headers"][1]["bottom"] > geo["headers"][1]["top"]
        assert geo["resizers"][0]["shown"] is True
        assert geo["resizers"][0]["handle"] is False
        assert geo["resizers"][0]["cursor"] != "row-resize"
        # Machines now fills the panel: the separator and the Extra
        # header sit at the bottom.
        assert geo["headers"][1]["bottom"] == pytest.approx(geo["sectionsBottom"], abs=12)

        _toggle(page, "meta-users")
        geo = _geometry(page)
        assert geo["machinesShown"] is False
        assert geo["extraShown"] is False
        assert [h["expanded"] for h in geo["headers"]] == ["false", "false"]
        # Two headers stacked at the top, nothing else.
        assert geo["headers"][0]["top"] < geo["headers"][1]["top"] < geo["panelTop"] + 120

        # A click on a collapsed header opens that section alone: the
        # other folds (one section at a time), so the opened body fills
        # the panel and the separator is a divider again.
        _toggle(page, "meta-users")
        geo = _geometry(page)
        assert [h["expanded"] for h in geo["headers"]] == ["true", "false"]
        assert geo["storedCollapsed"] == {"machines": None, "extra": "1"}
        assert geo["machinesShown"] and not geo["extraShown"]
        _toggle(page, "meta-section-extra")
        geo = _geometry(page)
        assert [h["expanded"] for h in geo["headers"]] == ["false", "true"]
        assert geo["storedCollapsed"] == {"machines": "1", "extra": None}
        assert geo["extraShown"] and not geo["machinesShown"]
        assert geo["resizers"][0]["handle"] is False
        assert geo["extraBottom"] == pytest.approx(geo["sectionsBottom"], abs=2)
    finally:
        page.close()


def test_short_window_keeps_both_headers_and_scrolls_the_bodies(
    browser: Browser, two_sections_url: str, first_rows: dict[str, object]
) -> None:
    page = _open_page(browser, two_sections_url, 1200, height=320)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        _deliver(page, first_rows)
        geo = _geometry(page)
        # The machines' rows are taller than the window on their own;
        # Machines scrolls, and the Extra header still fits inside the
        # viewport.
        assert geo["machinesScrolls"] is True, geo
        for hdr in geo["headers"]:
            assert 0 <= hdr["top"] < hdr["bottom"] <= 320, geo
        assert geo["resizers"][0]["shown"] is True
        # Give Extra some room: dragging the separator up shrinks
        # Machines and Extra scrolls in the space it gains.
        _drag_separator_by(page, -100)
        geo = _geometry(page)
        assert geo["extraHeight"] > 50, geo
        assert geo["extraScrolls"] is True, geo
        assert geo["extraBottom"] == pytest.approx(geo["sectionsBottom"], abs=2), geo
    finally:
        page.close()


def test_mobile_drawer_has_the_same_sections_clear_of_the_close_button(
    browser: Browser, two_sections_url: str, first_title: str
) -> None:
    page = _open_page(browser, two_sections_url, 500)
    try:
        assert page.locator("body.remote-desktop").count() == 0
        page.locator("#meta-drawer-btn").click()
        page.wait_for_selector("#meta-panel.open", state="attached")
        # Let the drawer's slide-in transition finish before measuring.
        page.wait_for_function(
            "() => Math.abs(document.getElementById('meta-panel')"
            ".getBoundingClientRect().right - innerWidth) < 1"
        )
        geo = _geometry(page)
        assert [h["text"] for h in geo["headers"]] == [first_title, "Extra"]
        assert [h["expanded"] for h in geo["headers"]] == ["true", "true"]
        close = page.locator("#meta-close").bounding_box()
        assert close is not None
        # The first header's toggle ends before the close button starts.
        assert geo["headers"][0]["toggleRight"] <= close["x"] + 1, (geo["headers"][0], close)
        assert geo["extraScrolls"] is True
        assert geo["resizers"][0]["handle"] is True

        _toggle(page, "meta-users")
        geo = _geometry(page)
        assert geo["machinesShown"] is False
        assert geo["headers"][0]["expanded"] == "false"
        assert geo["extraBottom"] == pytest.approx(geo["sectionsBottom"], abs=2)

        # The task's refresh button left the drawer's first header
        # with the task's progress: once the drawer is closed it shows
        # in the chat, in the open Task Info line of the running task,
        # and its whole face takes the tap there.
        page.locator("#meta-close").click()
        page.wait_for_function(
            "() => { const panel = document.getElementById('meta-panel');"
            " return panel.getAnimations().length === 0"
            " && panel.getBoundingClientRect().left >= innerWidth - 1; }"
        )
        _show_task_update(page, _LONG_REPORT)
        assert page.evaluate(_REFRESH_TAKES_TAP_JS)
    finally:
        page.close()


_THREE_GEOMETRY_JS = """
() => {
  FIRST_BODY
  const height = id => document.getElementById(id).getBoundingClientRect().height;
  const more = document.getElementById('meta-more-body');
  const hdr = document.querySelector('#meta-section-more .meta-section-hdr');
  const resizer = document.querySelector('#meta-users + .meta-section-resizer');
  return {
    moreShown: hdr.getClientRects().length > 0 || more.getClientRects().length > 0,
    moreHeight: height('meta-more-body'),
    moreBottom: more.getBoundingClientRect().bottom,
    machinesHeight: firstBody().getBoundingClientRect().height,
    extraHeight: height('meta-extra-body'),
    valueNow: resizer.getAttribute('aria-valuenow'),
    valueMax: resizer.getAttribute('aria-valuemax'),
  };
}
""".replace("FIRST_BODY", _FIRST_BODY_JS)


def _page_round(height: float) -> int:
    """*height* rounded as the page rounds what it stores (``Math.round``):
    a half goes up, where ``round`` takes it to the even side.  A body
    that takes what the bodies below leave it ends on a half pixel, as
    the strip under the panels does."""
    return math.floor(height + 0.5)


def test_a_third_section_stacks_resizes_and_hides(
    browser: Browser, three_sections_url: str, first_title: str
) -> None:
    """Panels added per the chat.html recipe take part in the stack:
    each takes an equal share, gets its own separator, yields its share
    before a dragged neighbour does when the panel is short, and leaves
    the stack when its owner sets ``hidden``."""
    page = _open_page(browser, three_sections_url, 1200, height=700)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        geo = _geometry(page)
        assert [h["text"] for h in geo["headers"]] == [first_title, "Extra", "More"]
        assert [h["expanded"] for h in geo["headers"]] == ["true", "true", "true"]
        # The three bodies share the panel equally; More, last, reaches
        # the bottom.
        assert [r["shown"] for r in geo["resizers"]] == [True, True, False]
        assert [r["handle"] for r in geo["resizers"]] == [True, True, False]
        before = page.evaluate(_THREE_GEOMETRY_JS)
        assert before["moreBottom"] == pytest.approx(geo["sectionsBottom"], abs=2), before
        assert before["extraHeight"] == pytest.approx(before["machinesHeight"], abs=1), before
        assert before["moreHeight"] == pytest.approx(before["machinesHeight"], abs=1), before

        # Dragging the separator under Machines down grows its body by
        # the full 100px, taken equally from the two bodies below; the
        # requested height is the rendered height, and aria-valuenow
        # reports it.
        _drag_separator_by(page, 100)
        after = page.evaluate(_THREE_GEOMETRY_JS)
        assert after["machinesHeight"] == pytest.approx(before["machinesHeight"] + 100, abs=2), (
            before,
            after,
        )
        assert after["extraHeight"] == pytest.approx(before["extraHeight"] - 50, abs=2)
        assert after["moreHeight"] == pytest.approx(before["moreHeight"] - 50, abs=2)
        assert after["valueNow"] == str(round(after["machinesHeight"]))

        # A drag further than the space below can give stops where the
        # space ends: every body below keeps the minimum height
        # .meta-section-body has in main.css (the same for both, a
        # couple of rows), so no expanded section is left as a header
        # over an empty body; the stored value and aria-valuemax match
        # what shows.
        _drag_separator_by(page, 2000)
        capped = page.evaluate(_THREE_GEOMETRY_JS)
        assert capped["valueNow"] == str(_page_round(capped["machinesHeight"])), capped
        assert capped["valueMax"] == capped["valueNow"], capped
        assert capped["extraHeight"] > 40, capped
        assert capped["moreHeight"] == pytest.approx(capped["extraHeight"], abs=1), capped
        for hdr in _geometry(page)["headers"]:
            assert 0 <= hdr["top"] < hdr["bottom"] <= 700, hdr

        # The owner hides its section with `hidden` (the panel watches
        # the attribute and re-applies the layout): the section is
        # gone, Extra is last again and fills, its separator hides.
        _section_resizer(page).dblclick()
        page.evaluate("() => { document.getElementById('meta-section-more').hidden = true; }")
        geo = _geometry(page)
        assert page.evaluate(_THREE_GEOMETRY_JS)["moreShown"] is False
        assert [r["shown"] for r in geo["resizers"]] == [True, False, False]
        assert geo["extraBottom"] == pytest.approx(geo["sectionsBottom"], abs=2), geo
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


# The Skills section's three replies: the skills the agent can use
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


def _day_key(days_ago: int) -> str:
    """The local calendar day *days_ago* days back, as the reply keys it."""
    return (datetime.date.today() - datetime.timedelta(days=days_ago)).isoformat()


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
    the hovered day's cost.  The report arrives while the Spend pane is
    behind the Connectors tab: the heatmap is fitted when its tab is
    picked, and comes back showing the weeks it was left on."""
    page = _open_page(browser, remote_url, 1200, height=900, global_sections=True)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        _deliver(page, {"type": "cronJobs", "jobs": []})
        _deliver(page, {"type": "appsStatus", "apps": _APPS, "checkedAt": 1})
        report = _spend_report()
        _deliver(page, report)
        _pick_tab(page, "meta-spend-tab")
        page.wait_for_function(_SPEND_PINNED_JS)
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
            f"{datetime.date.today():%b} {datetime.date.today().day} · $12.00 · 299K tok · 2 tasks",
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
        # So does the pane when its tab is picked again: behind another
        # tab the heatmap has no width to be scrolled in.  One pager
        # click on from the oldest week, here.
        page.locator(".spend-nav.right").click()
        scroll_left = "() => document.querySelector('.spend-viewport').scrollLeft"
        left_on = page.evaluate(scroll_left)
        assert left_on > 0
        _pick_tab(page, "meta-apps-tab")
        assert page.locator("#meta-spend-graph").is_hidden()
        _pick_tab(page, "meta-spend-tab")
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
        global_sections=True,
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
        # Drawn behind the Connectors tab, where it has no width, the
        # heatmap has the 98-day minimum.  Picking its tab gives it its
        # width, and the graph's ResizeObserver, which runs before the
        # next frame is painted, fits the columns to it.
        _pick_tab(page, "meta-spend-tab")
        page.evaluate(_TWO_FRAMES_JS)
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
# the Connectors · Schedule · Spend section, and its computed opacity.
_ACTIVE_ELEMENT_JS = """
() => {
  const a = document.activeElement;
  return {
    cls: a.className,
    inSpend: document.getElementById('meta-apps').contains(a),
    opacity: getComputedStyle(a).opacity,
  };
}
"""


def _spend_tab_order(page: Page) -> list[dict[str, Any]]:
    """Tab from the header's Spend refresh button until the focus leaves
    the section, which shows the Spend pane; the elements focused on
    the way (the picked tab of the strip, then what the pane holds).  A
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
        global_sections=True,
        storage={"kiss-meta-w": "250"},
    )
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        _deliver(page, {"type": "cronJobs", "jobs": []})
        _deliver(page, {"type": "appsStatus", "apps": _APPS, "checkedAt": 1})
        report = _spend_report()
        _deliver(page, report)
        _pick_tab(page, "meta-spend-tab")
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


_GLOBAL_GEOMETRY_JS = """
() => {
  const rect = id => document.getElementById(id).getBoundingClientRect();
  const apps = document.getElementById('meta-apps-list');
  return {
    // The sections end where the strip along the panel's bottom begins.
    sectionsBottom: rect('meta-footer').top,
    scheduleTop: rect('meta-schedule-body').top,
    scheduleHeight: rect('meta-schedule-body').height,
    machinesTop: rect('meta-machines-pane').top,
    machinesHeight: rect('meta-machines-pane').height,
    skillsTop: rect('meta-skills-body').top,
    skillsHeight: rect('meta-skills-body').height,
    skills: Array.from(document.querySelectorAll(
      '#meta-skills-list .sidebar-panel-name')).map(e => e.textContent),
    skillsStatus: document.getElementById('meta-skills-status').textContent,
    appsTop: rect('meta-apps-list').top,
    appsBottom: rect('meta-apps-list').bottom,
    appsHeight: rect('meta-apps-list').height,
    spendBottom: rect('meta-spend-body').bottom,
    spendHeight: rect('meta-spend-body').height,
    recommendationsBottom: rect('meta-recommendations-list').bottom,
    recommendationsHeight: rect('meta-recommendations-list').height,
    recommendations: Array.from(document.querySelectorAll(
      '#meta-recommendations-list .sidebar-panel-name')).map(e => e.textContent),
    share: parseFloat(document.getElementById('meta-panel').style.getPropertyValue(
      '--meta-body-share')),
    appsScrolls: apps.scrollHeight > apps.clientHeight + 1,
    headers: Array.from(document.querySelectorAll('#meta-panel .meta-section-hdr'))
      .filter(h => h.getClientRects().length > 0)
      .map(h => h.querySelector('.meta-section-toggle').textContent),
    appsStatus: document.getElementById('meta-apps-status').textContent,
    firstApp: apps.querySelector('.app-tile').dataset.app,
    buttons: apps.querySelectorAll('button.app-tile-main').length,
  };
}
"""


def test_schedule_and_apps_sections_fill_scroll_and_launch_a_connect_task(
    browser: Browser, remote_url: str
) -> None:
    page = _open_page(browser, remote_url, 1200, height=700, global_sections=True)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        # The subpanels are asked for once the daemon is up (the shim's
        # `daemonStatus connected`), not by the boot itself.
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
        geo = page.evaluate(_GLOBAL_GEOMETRY_JS)
        # Machines, Skills · Extensions · Plugins, Connectors · Schedule
        # · Spend (the Apps section) and, last, the pinned
        # Recommendations are on screen under their headers.
        assert geo["headers"] == [
            "Machines", "Skills · Extensions · Plugins",
            "Connectors · Schedule · Spend", "Recommendations",
        ], geo
        # The three bodies that share are equally tall (of the Apps
        # section's three, the one of the tab that is picked: the
        # Connectors grid) and Apps scrolls; the pinned Recommendations
        # body, last, is its card (cut at an equal share on this
        # crowded panel), right over the strip.
        assert geo["machinesTop"] < geo["skillsTop"] < geo["appsTop"], geo
        assert [geo["scheduleHeight"], geo["spendHeight"]] == [0, 0], geo
        assert geo["machinesHeight"] == pytest.approx(geo["appsHeight"], abs=1), geo
        assert geo["skillsHeight"] == pytest.approx(geo["appsHeight"], abs=1), geo
        assert geo["skills"] == ["pdf", "web-design"], geo
        assert geo["skillsStatus"] == "2 skills available"
        assert 0 < geo["recommendationsHeight"] <= geo["share"] + 0.5 <= geo["appsHeight"] + 1, geo
        assert geo["recommendations"] == ["Fix the parser", "Run the tests"], geo
        assert geo["appsBottom"] < geo["recommendationsBottom"], geo
        assert geo["recommendationsBottom"] == pytest.approx(geo["sectionsBottom"], abs=1), geo
        assert geo["appsScrolls"], geo
        assert geo["appsStatus"] == "1 of 40 connected"
        assert geo["firstApp"] == "app07", "connected apps are listed first"
        assert geo["buttons"] == 40, "every app is a button: it opens the window of its accounts"
        # The Schedule and the Spend body take that share in turn, each
        # when its tab is picked, in the place the grid had.
        for tab, body in (("schedule", "scheduleHeight"), ("spend", "spendHeight")):
            _pick_tab(page, f"meta-{tab}-tab")
            picked = page.evaluate(_GLOBAL_GEOMETRY_JS)
            assert picked["appsHeight"] == 0, (tab, picked)
            assert picked[body] == pytest.approx(picked["machinesHeight"], abs=1), (tab, picked)
            assert picked[body] > 0 and picked["headers"] == geo["headers"], (tab, picked)
            assert picked["recommendationsBottom"] == pytest.approx(
                geo["sectionsBottom"], abs=1,
            ), (tab, picked)
        _pick_tab(page, "meta-apps-tab")

        # The static server never completes the websocket handshake, so
        # the page believes the daemon is down (sends are held back).
        # A reconnect after an outage re-requests the subpanels' data; a
        # repeated `connected` with no outage in between (the shim sends
        # one on `auth_required` and another on `auth_ok`) asks nothing.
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
        _deliver(page, {"type": "daemonStatus", "connected": False, "reconnecting": True})
        _deliver(page, {"type": "daemonStatus", "connected": True})
        posted = page.evaluate("() => window.__posted.map(m => m.type)")
        assert posted.count("getCronJobs") == 1 and posted.count("getAppsStatus") == 1
        assert posted.count("getSpendReport") == 1 and posted.count("getMachines") == 1
        assert posted.count("getRecommendations") == 1 and posted.count("getSkills") == 1

        # "Add account" in the window of an app that is not connected
        # submits a connect task in a NEW chat, which takes the screen
        # (these apps are as a daemon older than accounts reports them:
        # one account each, so no name is asked for); the idle chat
        # left behind (no task, no draft) is retired, so the open-tab
        # records end up with the new root chat in place of the old one.
        tabs_before = page.evaluate("() => window._testApi.openTabs()")
        chat_before = page.evaluate("() => window._testApi.getActiveTabId()")
        assert [t["id"] for t in tabs_before] == [chat_before], tabs_before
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
        assert [t["id"] for t in tabs_after] == [chat_after], (
            f"the new root chat replaces the retired idle one: {tabs_after}"
        )
        assert not tabs_after[0]["isSubagentTab"] and not tabs_after[0]["isContentTab"]
    finally:
        page.close()


def test_a_long_task_update_leaves_the_apps_list_a_usable_share(
    browser: Browser, remote_url: str, first_rows: dict[str, object]
) -> None:
    """A long task update is the chat's to show: the side panel's
    sections are as tall with it as without.  A long body above the
    Apps grid (Machines, with more rows than fit) keeps its equal
    share and scrolls instead of squeezing the grid, whose first row
    of tiles stays in view."""
    page = _open_page(browser, remote_url, 1200, height=700, global_sections=True)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        _deliver(page, {"type": "cronJobs", "jobs": []})
        _deliver(page, {"type": "appsStatus", "apps": _APPS, "checkedAt": 1})
        _deliver(page, first_rows)
        look = """() => {
          FIRST_BODY
          const r = id => document.getElementById(id).getBoundingClientRect();
          const c = firstBody();
          const tile = document.querySelector('#meta-apps-list .app-tile');
          return {apps: r('meta-apps-list').height,
                  machines: c.getBoundingClientRect().height,
                  panel: r('meta-panel').height,
                  tileBottom: tile.getBoundingClientRect().bottom - r('meta-apps-list').top,
                  machinesScrolls: c.scrollHeight > c.clientHeight + 1};
        }""".replace("FIRST_BODY", _FIRST_BODY_JS)
        before = page.evaluate(look)
        _show_task_update(page, _LONG_REPORT)
        geo = page.evaluate(look)
        assert geo == before, (before, geo)
        # Three equal shares of a 700px panel after the headers, status
        # lines, the Skills search row, the separators and the bottom
        # strip leave the Apps grid about 128px at the 13px root size
        # (Recommendations, with no reply, is hidden): its first row of
        # 30px tiles is in view whole.
        assert geo["apps"] >= 24, geo
        assert geo["tileBottom"] <= geo["apps"], geo
        assert geo["machines"] == pytest.approx(geo["apps"], abs=1), geo
        assert geo["machinesScrolls"], geo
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
        browser, remote_url, 1200, global_sections=True, storage={"kissRemoteTheme": theme},
    )
    try:
        light = page.evaluate("() => document.body.classList.contains('light-theme')")
        assert light == (theme == "light")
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
# are from the section header's ends (its title and its last button,
# the one that fills the window with the section), and whether the
# grid overflows sideways.
_APP_GRID_JS = """
() => {
  const list = document.getElementById('meta-apps-list');
  const box = el => el.getBoundingClientRect();
  const cells = Array.from(list.querySelectorAll('.app-tile'), box);
  const logos = Array.from(list.querySelectorAll('.app-logo'), box);
  const perRow = cells.filter(cell => cell.top === cells[0].top).length;
  return {
    perRow,
    cell: cells[0].width,
    sizes: new Set(cells.map(c => c.width.toFixed(1) + ' x ' + c.height.toFixed(1))).size,
    square: logos.every(logo => Math.abs(logo.width - logo.height) < 0.5),
    touching: cells.every(
      (cell, i) => i % perRow === 0 || Math.abs(cell.left - cells[i - 1].right) < 0.5),
    left: logos[0].left - box(document.querySelector('#meta-apps .meta-section-toggle')).left,
    right: box(document.querySelector('#meta-apps > .meta-section-hdr > .kiss-expand-btn')).right
      - logos[perRow - 1].right,
    overflows: list.scrollWidth > list.clientWidth,
  };
}
"""

# The phone's drawer is open and at rest: its slide-in is over (a box
# read during the slide's last frames is a fraction of a pixel off).
_DRAWER_OPEN_JS = (
    "() => { const panel = document.getElementById('meta-panel');"
    " return panel.getAnimations().length === 0"
    " && Math.abs(panel.getBoundingClientRect().right - innerWidth) < 1; }"
)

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
    under the section's title and ends under its header's last button, and
    nothing overflows sideways, in a panel dragged narrow too.  A
    finger's tile is larger than a mouse's.  The window of an app's
    accounts is a box of the grid under its tile's row; nothing sticks
    out of it, and the panel cuts none of it off: with more accounts
    than the panel has room for, the grid's body scrolls to the rest,
    and the bottom strip still ends at the panel's edge, in a panel
    whose rows are not whole pixels tall too."""
    storage = {"kiss-meta-w": str(panel_width)} if panel_width else None
    page = _open_page(
        browser, remote_url, width, global_sections=True, storage=storage, touch=touch,
    )
    try:
        if touch:
            page.locator("#meta-drawer-btn").tap()
            page.wait_for_function(_DRAWER_OPEN_JS)
        _deliver(page, {"type": "appsStatus", "apps": _APPS, "checkedAt": 1})
        grid = page.evaluate(_APP_GRID_JS)
        assert grid["sizes"] == 1 and grid["square"] and grid["touching"], grid
        assert grid["left"] == pytest.approx(0, abs=0.5), grid
        assert grid["right"] == pytest.approx(0, abs=0.5), grid
        assert not grid["overflows"], grid
        assert grid["perRow"] >= per_row and cell <= grid["cell"] < 1.5 * cell, grid
        # The grid's body, the last of the panel, ends where the strip
        # begins, and the strip at the panel's bottom edge.
        _check_the_strip_ends_the_panel(page)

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

        # More accounts than the panel has room for: the grid's body
        # scrolls to the rest of the window, and stays where it was
        # scrolled to when the viewport gets shorter; the last account
        # can be reached.  634px leave the bodies of the 120px panel
        # about 50px each: its strip wraps its six buttons onto three
        # rows there (105px).
        many = [{"name": f"account_{i:02d}", "channel": None} for i in range(12)]
        _deliver(page, {"type": "appsStatus", "apps": _apps_with_accounts(many), "checkedAt": 3})
        assert page.evaluate(_APP_WINDOW_FIT_JS) == fits
        body = page.locator("#meta-apps-list")
        assert body.evaluate("list => list.scrollHeight - list.clientHeight") > 120
        body.evaluate("list => { list.scrollTop = 120; }")
        page.set_viewport_size({"width": width, "height": 634})
        page.evaluate(_TWO_FRAMES_JS)
        assert page.evaluate(_APP_WINDOW_FIT_JS) == fits
        assert body.evaluate("list => list.scrollTop") == 120
        last = window.locator(".app-account").last
        _press(last.locator(".sidebar-item-delete"), touch)
        asking = ["Use for tasks", "Delete", "Cancel"]
        assert last.locator("button:visible").all_text_contents() == asking

        # Rows that are not whole pixels tall, as the fonts of Windows
        # make them and a margin does here: the body gets what the panel
        # has to the fraction of a pixel.  Sized in the whole pixels of
        # the panel's scrollHeight it left up to half a pixel of the
        # strip cut off, and the equal share measured from that grew
        # the half into more.
        page.add_style_tag(content="#meta-apps-tabs { margin-bottom: 6.3px; }")
        _deliver(page, {"type": "appsStatus", "apps": _apps_with_accounts(many), "checkedAt": 4})
        assert page.evaluate(_APP_WINDOW_FIT_JS) == fits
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

    The shim reports the daemon down after every failed attempt to
    reach it, and the page holds a prompt back while it is down.  A
    report that lands between the ``connected`` delivered here and the
    activation leaves the window as it was, so both are done again.

    Args:
        activate: Presses or taps the control that launches the task
            ("Add account", the Add of its form).

    Returns:
        The one prompt the activation submitted.
    """
    before = _connect_submits(page)
    for _ in range(3):
        _deliver(page, {"type": "daemonStatus", "connected": True})
        activate()
        if _connect_submits(page) != before:
            break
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
    trash asks Delete or Cancel, the safe answer focused; Enter on
    Delete disconnects that account, and the line tells of the action
    and of what went wrong with it, the refresh button turning and the
    account's buttons disabled until the action is answered, whatever
    a regular check answers meanwhile.  Enter on "Add account" asks the
    account's name, and Enter in that form launches the task that
    connects it: the account is listed as being connected and the tile
    pulses in the working colour, unless the user asked for less
    motion."""
    page = _open_page(browser, remote_url, 1200, global_sections=True)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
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
        # The text is longer than the panel is wide: it is cut, on its line.
        assert status.evaluate("line => line.scrollWidth > line.clientWidth")
        assert status.bounding_box() == line and slack.bounding_box() == tile
        github = "GitHub: 2 accounts connected. Click to manage its accounts"
        whatsapp = "WhatsApp: connected. Click to manage its accounts"
        page.locator('.app-tile[data-app="github"]').hover()
        assert status.text_content() == github
        page.locator("#task-input").hover()
        assert status.text_content() == count

        # From the picked tab of the strip, Tab stops at the search box,
        # then at the connected apps first.
        page.locator("#meta-apps-tab").focus()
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
        # its trash asks: Cancel has the focus.  Enter on Delete: the
        # line says what is under way, then what the daemon answered, in
        # the error colour.  The action is followed until that answer:
        # no report of the shim, which has no daemon to reach, may end
        # it meanwhile.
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
        page.keyboard.press("Enter")
        sent: list[dict[str, Any]] = page.evaluate(
            "() => window.__posted.filter(m => m.type === 'appAction')"
        )
        assert sent == [
            {"type": "appAction", "action": "disconnect", "app": "whatsapp", "account": "default"},
        ]
        busy = ["default", "", ["Use for tasks (disabled)", "Delete (disabled)", "Cancel"]]
        assert page.evaluate(_APP_WINDOW_JS)["rows"] == [busy]
        assert status.text_content() == "Disconnecting WhatsApp\u2026"
        # A regular check that answers meanwhile leaves the line, the
        # turning refresh button and the account's row to the action.
        turning = (
            "() => getComputedStyle("
            "document.querySelector('#meta-apps-refresh svg')).animationName"
        )
        _deliver(page, {"type": "appsStatus", "apps": _FEW_APPS, "checkedAt": 2})
        assert status.text_content() == "Disconnecting WhatsApp\u2026"
        assert page.evaluate(turning) != "none"
        assert page.evaluate(_APP_WINDOW_JS)["rows"] == [busy]
        kept = 'The account "default" of WhatsApp still shows as connected after the disconnect.'
        _deliver(page, {
            "type": "appsStatus", "apps": _FEW_APPS, "action": "disconnect",
            "app": "whatsapp", "account": "default", "error": kept,
        })
        assert status.text_content() == kept
        assert status.evaluate("line => line.classList.contains('is-error')")
        assert page.evaluate(turning) == "none"
        # Delete can be pressed again.  Escape takes the question back,
        # and a second one closes the window.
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
        page.locator('.app-tile[data-app="matrix"]').hover()
        assert status.text_content() == connecting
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
    screen.  The phone is a short one (667px), where the grid's share
    of the drawer is too short for a row of tiles and the window under
    it: the grid's body is as tall as the two while the window is open
    and has its share again once it is closed.  An account's trash
    asks Delete or Cancel.  The logo of an app that takes tasks carries
    a badge, and "Stop channel" in the window says so to the daemon.
    "Add account" asks the account's name, and its Add launches the
    task that connects it."""
    page = _open_page(browser, remote_url, 390, 667, global_sections=True, touch=True)
    try:
        page.locator("#meta-drawer-btn").tap()
        page.wait_for_function(_DRAWER_OPEN_JS)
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
        # The window is in the Connectors subpanel, under the row of the
        # app's tile and inside the screen; no notification shows it.  The
        # subpanel's body, a share of the drawer too short for the two, is
        # as tall as they are while it is open: both are in view.
        box, tile, grid = window.bounding_box(), github.bounding_box(), body.bounding_box()
        assert box is not None and tile is not None and grid is not None and share is not None
        assert box["x"] >= 0 and box["x"] + box["width"] <= 390, box
        assert box["y"] >= tile["y"] + tile["height"], (box, tile)
        assert share["height"] < tile["height"] + box["height"], (share, tile, box)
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
        # badge on its corner; "Stop channel" on that account's row says
        # so to the daemon.  The action is followed until its answer (see
        # _hold_the_daemon_up).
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
        _hold_the_daemon_up(page)
        window.locator(".app-account-channel").tap()
        sent: list[dict[str, Any]] = page.evaluate(
            "() => window.__posted.filter(m => m.type === 'appAction')"
        )
        assert sent == [
            {"type": "appAction", "action": "stopChannel", "app": "whatsapp", "account": "default"},
        ]
        assert status.text_content() == "Stopping the task channel of WhatsApp\u2026"
        # The daemon's answer: the channel is gone, and the badge with
        # it; the account can be set up for tasks again.
        _deliver(page, {
            "type": "appsStatus", "apps": _FEW_APPS, "action": "stopChannel",
            "app": "whatsapp", "account": "default", "error": "",
        })
        assert whatsapp.locator(".app-channel-badge").count() == 0
        assert status.text_content() == count
        assert page.evaluate(_APP_WINDOW_JS)["rows"] == [["default", "", ["Use for tasks", trash]]]

        # "Add account" asks the account's name, `default` while no
        # account has it, and the form's Add launches the task that
        # connects it.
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
  window.__nextClick = new Promise(resolve => document.addEventListener(
    'click', () => resolve(true), {capture: true, once: true}));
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
    cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [point]})
    cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    cdp.detach()
    assert page.evaluate("() => window.__nextClick")


def test_a_finger_on_a_laptops_touch_screen_opens_a_connectors_accounts_and_launches_nothing(
    browser: Browser, remote_url: str
) -> None:
    """Review 2026-11-29: on a laptop with a touch screen the first
    touch of a grey logo launched its task.  No touch of a tile
    launches a task: a finger's tap opens the window of the app's
    accounts, which names the app, as a mouse's click does, and a
    second one closes it.  Only the mouse names a tile in the status
    line, by being over it."""
    page = _open_page(browser, remote_url, 1200, global_sections=True)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        assert page.evaluate("() => matchMedia('(hover: hover)').matches")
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
    body: shown('meta-skills-body'),
    searchBottom: rect('meta-skills-search').bottom,
    bodyTop: rect('meta-skills-body').top,
    resultsTop: rect('meta-skills-results').top,
    statusTop: rect('meta-skills-status').top,
  };
}
"""


def test_a_folded_skills_section_hides_its_search_row(browser: Browser, remote_url: str) -> None:
    """The Skills search field sits between the header and the scrolling
    body, with the found skills above the available ones.  Folding the
    section takes the field away with the body, so a folded section is
    its header alone; unfolding brings it back, ready for typing."""
    page = _open_page(browser, remote_url, 1200, global_sections=True)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        _deliver(page, _SKILLS)
        _search_skills(page)
        opened = page.evaluate(_SKILLS_CHROME_JS)
        assert opened["header"] and opened["search"] and opened["body"], opened
        assert opened["searchBottom"] <= opened["bodyTop"] + 0.5, opened
        assert opened["bodyTop"] <= opened["resultsTop"] < opened["statusTop"], opened
        _toggle(page, "meta-skills")
        folded = page.evaluate(_SKILLS_CHROME_JS)
        assert folded["header"] is True, folded
        assert folded["search"] is False and folded["body"] is False, folded
        _toggle(page, "meta-skills")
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
    page = _open_page(browser, remote_url, 1200, global_sections=True)
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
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


# The example line of the pane with the given id, the one on show of
# its tabbed section: whether it shows, its text, how many lines its
# command takes, whether it is cut, the edges met going down the
# section (the header's bottom, the status line's top, the body's top,
# the line's bottom, the list's top), how far under the body's top the
# line and the first row start, the command's outline with the room
# left over it under the body's top edge, and what the message box and
# the keyboard hold.
_EXAMPLE_JS = """
id => {
  const pane = document.getElementById(id);
  const section = pane.closest('.meta-section');
  const body = pane.querySelector('.meta-section-body');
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
    order: [section.querySelector('.meta-section-hdr').getBoundingClientRect().bottom,
            top('.meta-info-status'), top('.meta-section-body'), box.bottom,
            top('.sidebar-panel-list')],
    offset: box.top - top('.meta-section-body'),
    rowOffset: row && row.getBoundingClientRect().top - top('.meta-section-body'),
    ring: [ring.outlineStyle, cmd.getBoundingClientRect().top - top('.meta-section-body')
      - parseFloat(ring.outlineWidth) - parseFloat(ring.outlineOffset)],
    composer: document.getElementById('task-input').value,
    focused: document.activeElement.id,
  };
}
"""


def test_the_example_line_wraps_folds_with_its_section_and_inserts_its_command(
    browser: Browser, remote_url: str
) -> None:
    """The Schedule tab shows an example of its slash command as the
    first line of its body, under the status line and over the list: it
    scrolls away with the rows, and a body with no more than a row's
    room shows its rows instead.  A command too long for the panel
    wraps instead of being cut.  A click on the command, or Enter on
    it, puts it in the message box; folding the tab's section
    (Connectors · Schedule · Spend) takes the line away."""
    cron = "/cron every weekday at 9am summarize my unread email"
    # The panel of a 1400px window has 247px for a line: not enough for
    # the Schedule line (380px to 400px), which takes two.
    width = 1400
    page = _open_page(browser, remote_url, width, global_sections=True)

    def example() -> dict[str, Any]:
        return cast(dict[str, Any], page.evaluate(_EXAMPLE_JS, "meta-schedule-pane"))

    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        _pick_tab(page, "meta-schedule-tab")
        # Before the daemon answers, the status line reads that it is
        # loading.
        shown = example()
        assert [shown["shown"], shown["text"]] == [True, "Example: " + cron], shown
        assert [shown["lines"], shown["cut"]] == [2, False], shown
        assert shown["order"] == sorted(shown["order"]) and shown["order"][0] > 0, shown
        assert shown["offset"] == pytest.approx(0, abs=0.5), shown
        # More jobs than the Schedule body shows: the line scrolls out
        # of it with the rows, and back.
        _deliver(page, _cron_jobs(12))
        height = example()["order"][3] - example()["order"][2]
        scroll_top = "document.getElementById('meta-schedule-body').scrollTop"
        scrolled = page.evaluate(f"{scroll_top} = 1e6, {scroll_top}")
        assert scrolled > height > 0, (scrolled, height)
        assert example()["offset"] == pytest.approx(-scrolled, abs=0.5)
        page.evaluate(f"{scroll_top} = 0")
        # A window so short that a body has no more than a row's room:
        # the line gives that room to the rows, and a tall window brings
        # it back.
        page.set_viewport_size({"width": width, "height": 420})
        page.locator("#meta-schedule-pane .meta-section-example").wait_for(state="hidden")
        assert example()["rowOffset"] == pytest.approx(0, abs=0.5)
        page.set_viewport_size({"width": width, "height": 900})
        page.locator("#meta-schedule-pane .meta-section-example").wait_for(state="visible")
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
        _toggle(page, "meta-apps")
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

# The heights of the three bodies that share the panel, the last of
# them the body with the given id (that of the pane which Connectors ·
# Schedule · Spend shows), then that of the pinned Recommendations
# body.
_BODY_HEIGHTS_JS = """
shown => {
  FIRST_BODY
  const others = ['meta-skills-body', shown, 'meta-recommendations-list'];
  return [firstBody(), ...others.map(id => document.getElementById(id))]
    .map(body => body.getBoundingClientRect().height);
}
""".replace("FIRST_BODY", _FIRST_BODY_JS)

# The tabs of Connectors · Schedule · Spend, each with its pane's body.
_APPS_TABS = [
    ("meta-apps-tab", "meta-apps-list"),
    ("meta-schedule-tab", "meta-schedule-body"),
    ("meta-spend-tab", "meta-spend-body"),
]


@pytest.mark.parametrize("surface", list(_SURFACES))
def test_every_surface_gives_the_expanded_sections_equal_heights(
    browser: Browser, remote_url: str, first_rows: dict[str, object], surface: str
) -> None:
    """All four sections of this page expanded (it has no workspace to
    browse): the bodies of the three that fold are equally tall by
    default on every surface, whatever their content and whichever tab
    Connectors · Schedule · Spend shows, and the pinned Recommendations
    body is its card, right over the strip that ends the panel.
    Dragging the Machines / Skills boundary moves only that boundary:
    the two bodies below it absorb the loss between them, and the card
    and the strip stay as they are.  Dragging the next boundary, under
    Skills, leaves the body of Machines, above it, as it is."""
    width, setup = _SURFACES[surface]
    page = _open_page(browser, remote_url, width, height=900, global_sections=True)
    try:
        page.evaluate(f"() => {{ {setup} }}")
        # Let a drawer's slide-in transition finish before measuring.
        page.wait_for_function(
            "() => { const r = document.getElementById('meta-panel').getBoundingClientRect();"
            " return r.width > 0 && Math.abs(r.right - innerWidth) < 1; }"
        )
        _deliver(page, {"type": "cronJobs", "jobs": []})
        _deliver(page, _SKILLS)
        _deliver(page, {"type": "appsStatus", "apps": _APPS, "checkedAt": 1})
        _deliver(page, _spend_report())
        _deliver(page, _TWO_TASKS)
        # More machines than fit, so Machines has more than its share
        # to show.
        _deliver(page, first_rows)
        for tab, body in _APPS_TABS:
            _pick_tab(page, tab)
            *heights, card = page.evaluate(_BODY_HEIGHTS_JS, body)
            assert min(heights) > 40, (tab, heights)
            assert max(heights) - min(heights) <= 1, (tab, heights)
            assert 20 < card < min(heights), (tab, card, heights)
            _check_the_strip_ends_the_panel(page)
        # The last tab stays picked for the drag.
        shown = _APPS_TABS[-1][1]
        *heights, card = page.evaluate(_BODY_HEIGHTS_JS, shown)

        _drag_separator_by(page, 30)
        *dragged, dragged_card = page.evaluate(_BODY_HEIGHTS_JS, shown)
        assert dragged_card == card, (card, dragged_card)
        assert dragged[0] == pytest.approx(heights[0] + 30, abs=2), (heights, dragged)
        assert all(d < h for d, h in zip(dragged[1:], heights[1:], strict=True)), (
            heights, dragged,
        )
        assert sum(dragged[1:]) == pytest.approx(sum(heights[1:]) - 30, abs=2), (
            heights, dragged,
        )

        _drag_separator_by(page, 20, after="meta-skills")
        *again, again_card = page.evaluate(_BODY_HEIGHTS_JS, shown)
        assert again_card == card, (card, again_card)
        assert again[0] == pytest.approx(dragged[0], abs=1), (dragged, again)
        assert again[1] == pytest.approx(dragged[1] + 20, abs=2), (dragged, again)
        assert again[2] == pytest.approx(dragged[2] - 20, abs=2), (dragged, again)
        # The drags moved the sections' boundaries, not the strip.
        _check_the_strip_ends_the_panel(page)
    finally:
        page.close()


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
    element at ``label_selector``, in the regular or the medium weight.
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
        assert size in (row_size, label_size), (key, elements)
        assert weight in ("400", "500"), (key, elements)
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
    weight.  The report keeps to it whatever it is written in: a
    heading is a label over its part, bold text and a table's header
    are the medium weight, and code is the code face at the label's
    size."""
    width, setup = _SURFACES[surface]
    page = _open_page(browser, remote_url, width, global_sections=True)
    try:
        page.evaluate(f"() => {{ {setup} }}")
        page.evaluate(_LIST_ONE_CHAT_JS)
        _deliver_global_sections(page)
        # Every section is expanded.  Connectors · Schedule · Spend
        # shows one pane at a time: the panel's texts are checked
        # behind each of its tabs, the Schedule's with a job's row
        # unfolded and another job's editor open, the panel's one
        # inline form.
        behind_tabs = [shown_panel_fonts(page, _CHAT_SUMMARY, _DAY_LABEL)]
        _pick_tab(page, "meta-schedule-tab")
        _unfold_and_edit_the_jobs(page)
        behind_tabs.append(shown_panel_fonts(page, _CHAT_SUMMARY, _DAY_LABEL))
        _pick_tab(page, "meta-spend-tab")
        behind_tabs.append(shown_panel_fonts(page, _CHAT_SUMMARY, _DAY_LABEL))
        idle = " ".join(behind_tabs)
        for name in (
            "sidebar-panel-name", "sidebar-panel-sub", "app-monogram", "spend-model-name",
            "sidebar-inline-form-label", "skill-state review", "skill-state added",
            "skill-severity medium", "skill-finding-where", "skill-add-anyway", "skill-cancel",
            "meta-section-example", "meta-example-cmd", "meta-tab", "sched-what", "sched-last",
        ):
            assert name in idle, (name, idle)
        # The recommendation on show was among the texts checked.
        assert page.locator(".recommendation-row:not([inert])").is_visible()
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
def test_the_tags_row_shows_and_edits_the_tags_of_the_task(
    browser: Browser, remote_url: str, touch: bool
) -> None:
    """The Tags row in a real browser, in the open Task Info line of
    the chat's task: three tags, an edit by pointer and by keyboard,
    one tag, and every tag at once.  The chips and their buttons are
    set in the side panel's fonts; the chips wrap inside the line; a
    remove button takes a finger on a phone (24px at least) and shows
    the keyboard focus; the lone tag of a task cannot be removed."""
    page = _open_page(browser, remote_url, *((390, 844) if touch else (1400, 900)), touch=touch)
    task_id = "a" * 32

    def tags(names: list[str]) -> dict[str, Any]:
        _deliver(page, {
            "type": "taskTags", "taskId": task_id, "tags": names,
            "allTags": list(ALL_TAGS), "editable": True,
        })
        return cast(dict[str, Any], page.evaluate(_TAGS_ROW_JS))

    def edits() -> list[list[str]]:
        posted = page.evaluate("window.__posted.filter(m => m.type === 'setTaskTags')")
        assert all(m["taskId"] == task_id for m in posted), posted
        return [m["tags"] for m in posted]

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
        # Held up: the shim's next failed attempt to reach a daemon would
        # report it down, which releases an edit that awaits its answer
        # (releaseMetaTagsSave) and unlocks the row under the checks below.
        _hold_the_daemon_up(page)
        _deliver(page, {"type": "task_settings", "settings": {"task_id": task_id}})
        asked = page.evaluate("window.__posted.filter(m => m.type === 'getTaskTags')")
        assert asked == [{"type": "getTaskTags", "taskId": task_id}]

        row = tags(["work", "coding", "testing"])
        assert row["chips"] == ["work", "coding", "testing"] and len(row["removes"]) == 3
        rest = [name for name in ALL_TAGS if name not in row["chips"]]
        assert row["options"] == ["+ Add tag", *rest] and row["overflows"] is False
        shown = shown_panel_fonts(page, _CHAT_SUMMARY, _DAY_LABEL, root="#task-info").split()
        assert {"meta-tag", "meta-tag-remove"} <= set(shown), shown
        if touch:
            assert min(row["removes"]) >= 24, row
            page.locator(".meta-tag-remove[data-tag='coding']").tap()
        else:
            # Tab from the Task id reaches the first chip's button, ringed.
            page.locator("#meta-task-id").focus()
            page.keyboard.press("Tab")
            assert page.evaluate(_FOCUS_RING_JS) == ["meta-tag-remove", "solid", "1px"]
            page.keyboard.press("Tab")
            page.keyboard.press("Enter")
        assert edits() == [["work", "testing"]]
        assert page.evaluate(_TAGS_ROW_JS)["locked"] is True

        assert tags(["work", "testing"])["locked"] is False
        # The keyboard edit gets the focus back, on the select; a tap leaves none there.
        assert page.evaluate("document.activeElement.tagName") == ("BODY" if touch else "SELECT")
        page.select_option("#meta-tags .meta-tag-add", "review")
        assert edits()[1] == ["work", "testing", "review"]
        assert tags(edits()[1])["chips"] == ["work", "testing", "review"]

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
    """A Schedule or Skills row is a chat row's box: its
    corner, its vertical padding, and a fill that ends as far inside the
    panel as a chat row's fill does inside the Chats sidebar (a model row
    of Spend, a denser list, has the fill's reach).  The fill reaches out of
    the panel's column while the row's content stays in it: a job's name
    starts where the section header does.  A body spans the panel, so a
    list that overflows scrolls at the panel's edge, and its rows are as
    wide as the rows of a list that does not overflow.  The rows of a
    pane of Connectors · Schedule · Spend are measured behind its tab,
    in a window short enough (500px) for the 40 connectors to overflow
    their body on either surface: the drawer's three rows of them need
    88px, and a 600px window gives each of the three bodies that share
    it 93px."""
    width, setup = _SURFACES[surface]
    page = _open_page(browser, remote_url, width, height=500, global_sections=True)
    try:
        page.evaluate(f"() => {{ {setup} }}")
        page.evaluate(_LIST_ONE_CHAT_JS)
        _deliver_global_sections(page)
        chat = panel_insets(page, "sidebar", [_CHAT_ROW])[_CHAT_ROW]
        assert min(chat) > 0, chat
        name = ".sched-row .sidebar-panel-name"
        header, apps = "#meta-apps .meta-section-hdr", "#meta-apps-list"
        insets = panel_insets(
            page, "meta-panel", [".skill-row", ".skill-found-row", header, apps],
        )
        # The 40 apps overflow their body, which scrolls at the panel's edges.
        assert page.evaluate(
            "() => { const list = document.getElementById('meta-apps-list');"
            " return list.scrollHeight > list.clientHeight; }"
        )
        assert insets[apps] == pytest.approx([0, 0], abs=0.5), insets
        _pick_tab(page, "meta-schedule-tab")
        insets |= panel_insets(page, "meta-panel", [".sched-row", name])
        _pick_tab(page, "meta-spend-tab")
        insets |= panel_insets(page, "meta-panel", [".spend-model-row"])
        for selector in (*_BOXED_ROWS, ".spend-model-row"):
            assert insets[selector] == pytest.approx(chat, abs=0.5), (selector, insets)
        shapes = page.evaluate(_SHAPES_JS, [_CHAT_ROW, *_BOXED_ROWS])
        assert shapes.count(shapes[0]) == len(shapes), shapes
        assert insets[header][0] > chat[0], insets
        assert insets[name][0] == pytest.approx(insets[header][0], abs=0.5), insets
    finally:
        page.close()


_MINIMUM_GEOMETRY_JS = """
() => {
  FIRST_BODY
  STRIP_PLACE
  const place = stripPlace();
  const panel = document.getElementById('meta-panel');
  const rect = id => document.getElementById(id).getBoundingClientRect();
  const list = document.getElementById('meta-schedule-body');
  const row = list.querySelector('li');
  const share = parseFloat(getComputedStyle(panel).getPropertyValue('--meta-body-share'));
  const rem = parseFloat(getComputedStyle(document.documentElement).fontSize);
  return {
    share,
    minimum: Math.min(5 * rem, share / 2),
    machinesHeight: firstBody().getBoundingClientRect().height,
    skillsHeight: rect('meta-skills-body').height,
    scheduleHeight: rect('meta-schedule-body').height,
    recommendationsHeight: rect('meta-recommendations-list').height,
    scheduleScrolls: list.scrollHeight > list.clientHeight + 1,
    firstRowInside: row !== null
      && row.getBoundingClientRect().top >= list.getBoundingClientRect().top - 0.5
      && row.getBoundingClientRect().bottom <= list.getBoundingClientRect().bottom + 0.5,
    panelOverflows: panel.scrollHeight > panel.clientHeight + 1,
    // By how much the panel's content is taller than the panel, and
    // how far under the last section the bottom strip begins and how
    // far over the panel's bottom edge it ends.
    overflow: panel.scrollHeight - panel.clientHeight,
    stripGap: [place.over, place.under],
    // The shown sections' headers (the hidden workspace section has
    // none on screen).
    headerBottoms: Array.from(document.querySelectorAll(
        '#meta-panel > .meta-section:not([hidden]) > .meta-section-hdr'))
      .map(h => h.getBoundingClientRect().bottom),
  };
}
""".replace("FIRST_BODY", _FIRST_BODY_JS).replace("STRIP_PLACE", _STRIP_PLACE_JS)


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


def test_a_persisted_drag_cannot_hide_the_schedule(
    browser: Browser, remote_url: str
) -> None:
    """The report behind this test: the Schedule, then a section of its
    own, stood as a header over an empty body on every page load and
    "showed no scheduled tasks".  The separator of the panel's first
    section (Task Info then, Machines now) had once been dragged far
    down; that height persists, and a body under it used to have no
    minimum, so the dragged body took its whole share.
    Every expanded body now keeps half of an equal share (at most
    5rem): the jobs (the Schedule is the tab of Connectors · Schedule ·
    Spend that this visitor left picked) stay on screen and scroll, the
    dragged body yields instead, and because the minimum follows the
    panel's height a short window never makes the panel itself
    overflow.  A double-click on the separator still restores the equal
    shares.

    The short window is also where the example lines of Schedule and
    of the Machines section once cost the panel its bottom strip: as
    rows of their own (61px together) they left the bodies nothing,
    the panel overflowed and the strip was clipped.  An example line
    lies in its body now, and a body down to its minimum shows its
    rows instead."""
    page = _open_page(
        browser,
        remote_url,
        1200,
        height=1300,
        global_sections=True,
        storage={
            "kiss-meta-section-h:meta-users": "2000",
            "kiss-meta-section-tab:meta-apps": "meta-schedule-tab",
        },
    )
    try:
        page.wait_for_selector("body.remote-desktop", state="attached")
        _deliver(page, _cron_jobs(12))
        _deliver(page, _SKILLS)
        apps_status: dict[str, object] = {
            "type": "appsStatus", "apps": _APPS, "checkedAt": "2026-09-26T11:00:00",
        }
        _deliver(page, apps_status)
        _deliver(page, _spend_report())
        geo = page.evaluate(_MINIMUM_GEOMETRY_JS)
        # Three equal shares of a 1300px panel (the three bodies that
        # fold; Recommendations, with no reply, is hidden): over 130px
        # each, so the minimum, half a share, is the 5rem cap, taller
        # than a Schedule row (47px: a job's name over the outcome of
        # its last run).
        assert geo["share"] > 130, geo
        assert geo["minimum"] == pytest.approx(65, abs=0.5), geo
        # Skills and the Schedule each keep the minimum and
        # Recommendations, hidden, takes no room;
        # Machines has the rest, far less than the 2000px it asked for.
        for key in ("skillsHeight", "scheduleHeight"):
            assert geo[key] == pytest.approx(geo["minimum"], abs=1), (key, geo)
        assert geo["recommendationsHeight"] == 0, geo
        assert geo["machinesHeight"] == pytest.approx(
            3 * geo["share"] - 2 * geo["minimum"], abs=2,
        ), geo
        assert geo["firstRowInside"] is True and geo["scheduleScrolls"] is True, geo
        assert geo["panelOverflows"] is False, geo

        # Measuring the share touches nothing: a scrolled body keeps its
        # position through the sidebar's periodic refresh (here of the
        # Connectors, a pane behind the Schedule's).
        page.evaluate(
            "() => { const l = document.getElementById('meta-schedule-body');"
            " l.scrollTop = l.scrollHeight; }"
        )
        scrolled = page.evaluate("() => document.getElementById('meta-schedule-body').scrollTop")
        assert scrolled > 0
        _deliver(page, apps_status)
        assert page.evaluate(
            "() => document.getElementById('meta-schedule-body').scrollTop"
        ) == scrolled

        # A much shorter window: the share and the minimums shrink with
        # it (ResizeObserver), every header stays on screen, the bodies
        # still show something, and the panel still does not overflow.
        # 400px: the parts that do not shrink (three header rows, two
        # tab strips, the status lines, the Skills search row, the
        # separators and the bottom strip, about 260px in all) leave
        # the bodies about 47px each, never none.
        page.set_viewport_size({"width": 1200, "height": 400})
        page.wait_for_function(
            "() => parseFloat(getComputedStyle(document.getElementById('meta-panel'))"
            ".getPropertyValue('--meta-body-share')) < 100"
        )
        short = page.evaluate(_MINIMUM_GEOMETRY_JS)
        assert 0 < short["minimum"] < geo["minimum"], short
        assert short["scheduleHeight"] == pytest.approx(short["minimum"], abs=1), short
        assert short["panelOverflows"] is False, short
        assert short["overflow"] == 0, short
        assert short["stripGap"] == pytest.approx([0, 0], abs=0.5), short
        assert all(bottom <= 400 for bottom in short["headerBottoms"]), short

        # A task update with a long error then shows in the chat, in
        # the task's Task Info line: the panel's three headers, the
        # share and the minimums stay as they are, and the panel still
        # does not overflow.
        _show_task_update(page, _LONG_REPORT, error="task-update agent failed: " + "x" * 800)
        crowded = page.evaluate(_MINIMUM_GEOMETRY_JS)
        assert len(crowded["headerBottoms"]) == 3, crowded
        assert crowded["headerBottoms"] == short["headerBottoms"], (short, crowded)
        assert crowded["minimum"] == pytest.approx(short["minimum"], abs=0.5), (short, crowded)
        assert crowded["panelOverflows"] is False, crowded
        assert crowded["overflow"] == 0, crowded
        assert crowded["stripGap"] == pytest.approx([0, 0], abs=0.5), crowded
        assert all(bottom <= 400 for bottom in crowded["headerBottoms"]), crowded
        # Two recommendations on top of that (their card comes on
        # show, a fourth section), the fullest this panel gets: the
        # bodies still have a share and the strip still ends, whole, at
        # the panel's bottom edge.
        _deliver(page, _TWO_TASKS)
        full = page.evaluate(_MINIMUM_GEOMETRY_JS)
        assert 0 < full["recommendationsHeight"] <= full["share"] + 0.5, full
        assert 0 < full["minimum"] < crowded["minimum"], (crowded, full)
        assert full["overflow"] == 0, full
        assert full["stripGap"] == pytest.approx([0, 0], abs=0.5), full
        # Without a task again the section stays, with the line that
        # says so in the card's place, and the strip still ends at the
        # panel's bottom edge.
        _deliver(page, {"type": "recommendations", "generatedAt": 1, "tasks": []})
        assert page.locator("#meta-recommendations-empty").is_visible()
        noted = page.evaluate(_MINIMUM_GEOMETRY_JS)
        assert noted["overflow"] == 0, noted
        assert noted["stripGap"] == pytest.approx([0, 0], abs=0.5), noted

        # Double-clicking the separator forgets the dragged height:
        # the bodies have equal parts of the panel again, a share each
        # (Recommendations is taken out of the panel for it).
        page.evaluate("document.getElementById('meta-recommendations').hidden = true")
        # (The share with three sections in 1000px is about 247px: the
        # tall window is back once it is above 100px, which the short
        # window's 47px is well under.)
        page.set_viewport_size({"width": 1200, "height": 1000})
        page.wait_for_function(
            "() => parseFloat(getComputedStyle(document.getElementById('meta-panel'))"
            ".getPropertyValue('--meta-body-share')) > 100"
        )
        _section_resizer(page).dblclick()
        reset = page.evaluate(_MINIMUM_GEOMETRY_JS)
        assert reset["scheduleHeight"] == pytest.approx(reset["machinesHeight"], abs=1), reset
        assert reset["machinesHeight"] == pytest.approx(reset["share"], abs=1), reset
        assert page.evaluate(
            "() => localStorage.getItem('kiss-meta-section-h:meta-users')"
        ) is None

        # The dragged body has the same minimum: Arrow Up past it leaves
        # the body at the minimum, and the stored height and
        # aria-valuenow say what shows; Arrow Down then moves it again.
        resizer = _section_resizer(page)
        resizer.focus()
        for _ in range(30):
            page.keyboard.press("ArrowUp")
        floor = page.evaluate(_MINIMUM_GEOMETRY_JS)
        stored = page.evaluate(
            "() => localStorage.getItem('kiss-meta-section-h:meta-users')"
        )
        assert floor["machinesHeight"] == pytest.approx(floor["minimum"], abs=1), floor
        assert stored == str(round(floor["machinesHeight"])), (stored, floor)
        assert resizer.get_attribute("aria-valuenow") == stored
        page.keyboard.press("ArrowDown")
        assert page.evaluate(_MINIMUM_GEOMETRY_JS)["machinesHeight"] == pytest.approx(
            floor["machinesHeight"] + 16, abs=1
        )

        # A pointer drag to the bottom of the window (past the cap) stops
        # where the bodies below reach their minimum; moving back to 50px
        # below the start in the same drag leaves the body 50px taller
        # than it began (both moves stay inside the viewport so the
        # pointer events reach the page).
        start = page.evaluate(_MINIMUM_GEOMETRY_JS)["machinesHeight"]
        box = resizer.bounding_box()
        assert box is not None
        x = box["x"] + box["width"] / 2
        y = box["y"] + box["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x, 950, steps=8)
        capped = page.evaluate(_MINIMUM_GEOMETRY_JS)
        assert capped["scheduleHeight"] == pytest.approx(capped["minimum"], abs=1), capped
        assert start + 50 < capped["machinesHeight"] < 950 - y - 50, (start, y, capped)
        assert resizer.get_attribute("aria-valuemax") == str(_page_round(capped["machinesHeight"]))
        page.mouse.move(x, y + 50, steps=4)
        page.mouse.up()
        back = page.evaluate(_MINIMUM_GEOMETRY_JS)
        assert back["machinesHeight"] == pytest.approx(start + 50, abs=2), (start, capped, back)
    finally:
        page.close()
