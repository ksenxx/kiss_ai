# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for web_use_tool.py module."""

import functools
import os
import re
import signal
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import web_use_tool as wut
from kiss.agents.sorcar.decide_tool import DEFAULT_DECISIONS_MODEL
from kiss.agents.sorcar.web_use_tool import (
    _ACCOUNTS_GOOGLE_URL_RE,
    _SCROLL_AT_POINT_JS,
    _SINGLETON_FILES,
    WebUseTool,
    _activate_app,
    _get_frontmost_app,
    _kill_driver_process,
)
from kiss.core.models.model_info import model
from kiss.core.processes import signal_unreaped_child
from kiss.tests.conftest import posix_only
from kiss.tests.server.pause import Pause, logged

# Without pidfds (macOS) asyncio's _ThreadedChildWatcher reaps the driver
# from its own thread the moment it dies, parked loop or not: the dead
# driver is never left as this process's unreaped child.
needs_pidfd_child_watcher = pytest.mark.skipif(
    not hasattr(os, "pidfd_open"),
    reason="only asyncio's pidfd child watcher leaves a dead driver unreaped",
)


FORM_PAGE = b"""<!DOCTYPE html>
<html><head><title>Test Form</title></head>
<body>
  <h1>Test Form Page</h1>
  <a href="/second">Go to second page</a>
  <form>
    <label for="username">Username</label>
    <input type="text" id="username" name="username" placeholder="Enter username">
    <label for="password">Password</label>
    <input type="password" id="password" name="password" placeholder="Enter password">
    <label for="color">Color</label>
    <select id="color" name="color">
      <option value="red">Red</option>
      <option value="green">Green</option>
      <option value="blue">Blue</option>
    </select>
    <label for="bio">Bio</label>
    <textarea id="bio" name="bio" placeholder="Bio"></textarea>
    <button type="submit">Submit</button>
  </form>
  <button id="action-btn" onclick="document.title='Clicked!'">Action</button>
  <div id="hover-target" onmouseover="this.textContent='Hovered!'"
       style="padding:20px;background:#eee;" role="button" tabindex="0">Hover me</div>
</body></html>"""

SECOND_PAGE = b"""<!DOCTYPE html>
<html><head><title>Second Page</title></head>
<body>
  <h1>Second Page</h1>
  <a href="/">Back to form</a>
  <p>Content on second page.</p>
</body></html>"""

LONG_PAGE = b"""<!DOCTYPE html>
<html><head><title>Long Page</title></head>
<body style="height: 5000px;">
  <h1>Top of page</h1>
  <div style="position: absolute; top: 3000px;">
    <p>Bottom content</p>
  </div>
</body></html>"""

ROLE_PAGE = b"""<!DOCTYPE html>
<html><head><title>Role Page</title></head>
<body>
  <div role="button" tabindex="0">Role Button</div>
  <div role="link" tabindex="0">Role Link</div>
  <div contenteditable="true" role="textbox" aria-label="Editable div">Editable div</div>
</body></html>"""

EMPTY_PAGE = b"""<!DOCTYPE html>
<html><head><title>Empty</title></head>
<body></body></html>"""

NEW_TAB_PAGE = b"""<!DOCTYPE html>
<html><head><title>New Tab Page</title></head>
<body>
  <a href="/second" target="_blank" id="newtab-link">Open in new tab</a>
</body></html>"""

KEY_PAGE = b"""<!DOCTYPE html>
<html><head><title>Key Test</title></head>
<body>
  <input type="text" id="key-input" onkeydown="this.value=event.key">
  <div id="key-result"></div>
</body></html>"""

# Rows with a "Delete" button and an unlabelled text field each; a click
# or a keystroke is logged in the title.  "Decor" is hidden from the
# accessibility tree but visible on screen, as is all the last list item
# holds, and the "Ghost" buttons take no pointer events: Playwright hands
# out no element reference for those.
ROWS_PAGE = b"""<!DOCTYPE html>
<html><head><title>Rows</title></head>
<body>
  <div aria-hidden="true"><button>Decor</button> art</div>
  <ul>
    <li>one <button onclick="document.title += ' one'">Delete</button>
      <input oninput="document.title += ' 1'"></li>
    <li>two <button onclick="document.title += ' two'">Delete</button>
      <input oninput="document.title += ' 2'"></li>
    <li>three <button onclick="document.title += ' three'">Delete</button>
      <input oninput="document.title += ' 3'"></li>
  </ul>
  <button id="g1" style="pointer-events:none">Ghost</button>
  <button id="g2" style="pointer-events:none">Ghost</button>
  <ol><li><div aria-hidden="true">bullet</div></li></ol>
</body></html>"""

# Two cards that are links of one name, next to a link hidden from the
# accessibility tree but visible on screen.  The snapshot the ids come from
# leaves a card's name to the heading inside it.  Below them: text in a
# plain container, a container that is nothing but its label (on screen,
# then without a box), an iframe, a link that says more than a name holds,
# a link named by some of what it contains, and two links the pointer
# reaches only through what they hold (one takes no pointer events, the
# other has no box of its own).
CARDS_PAGE = b"""<!DOCTYPE html>
<html><head><title>Cards</title></head>
<body><main>
  <a id="one" href="#" onclick="document.title='first';return false"><h2>Open</h2></a>
  <a id="two" href="#" onclick="document.title='second';return false"><h2>Open</h2></a>
  <a aria-hidden="true" href="#">decorative</a>
  <div>plain words</div>
  <div aria-label="Price: it's 5" style="width:9px;height:9px"></div>
  <span title="unseen"></span>
  <iframe srcdoc="<button>Inner</button>"></iframe>
  <a href="#"><p>%s</p></a>
</main>
<a href="#" onclick="document.title='rich';return false"><h3>It's: 5</h3><p>stars <b>now</b></p>
  <figure><img alt="Photo" src="data:image/gif;base64,R0lGODlhAQABAAAAACw=" width="9"
    height="9"></figure>
  <div aria-hidden="true">unsaid <i>words</i></div><ul><li>item</li></ul></a>
<a href="#" aria-label="Swatch" style="pointer-events:none"
  onclick="document.title='swatch';return false"><span
  style="display:inline-block;width:9px;height:9px;pointer-events:auto"></span></a>
<div style="position:relative;height:9px"><a href="#" aria-label="Badge"
  onclick="document.title='badge';return false"><span
  style="position:absolute;width:9px;height:9px"></span></a></div>
</body></html>""" % (b"word " * 190)

# Its tree: what Playwright's plain ARIA snapshot of the page says, with an id
# on each link and the label of the container that is on screen as its text.
CARDS_TREE = f"""\
- main:
  - [1] link "Open":
    - /url: "#"
    - heading "Open" [level=2]
  - [2] link "Open":
    - /url: "#"
    - heading "Open" [level=2]
  - text: plain words
  - text: "Price: it's 5"
  - iframe
  - [3] link:
    - /url: "#"
    - paragraph: {('word ' * 190).strip()}
- [4] 'link "It''s: 5 stars now item"':
  - /url: "#"
  - 'heading "It''s: 5" [level=3]'
  - paragraph: stars now
  - figure:
    - img "Photo"
  - list:
    - listitem: item
- [5] link "Swatch":
  - /url: "#"
- [6] link "Badge":
  - /url: "#\""""

# A button next to an iframe of another site (``localhost``, so a renderer of
# its own) whose script never returns: the iframe is wedged, the page is not.
FRAMED_PAGE = b"""<!DOCTYPE html>
<html><head><title>Framed</title></head>
<body>
  <button onclick="document.title = 'Pressed'">Press</button>
  <iframe src="http://localhost:%s/spin"></iframe>
</body></html>"""
SPIN_PAGE = b"<!DOCTYPE html><html><body><script>while (true) {}</script></body></html>"
# An iframe's page that answers until the pointer comes: what never returns
# is its own ``mousemove`` handler.
TRAP_PAGE = (
    b"<!DOCTYPE html><html><body><script>"
    b'addEventListener("mousemove", function () { while (true) {} });'
    b"</script></body></html>"
)
# Two buttons with an iframe of the other site between them that loads that
# page, all three as wide as the window, the iframe most of its height: the
# pointer goes from the middle of Start to the middle of Press, and its curved
# path, which stays far from the window's edges, has waypoints over the iframe.
STRIP_PAGE = b"""<!DOCTYPE html>
<html><head><title>Strip</title></head>
<body style="margin: 0">
  <button style="display: block; width: 100vw; height: 10vh">Start</button>
  <iframe style="display: block; width: 100vw; height: 60vh; border: 0"
          src="http://localhost:%s/trap"></iframe>
  <button style="display: block; width: 100vw; height: 10vh"
          onclick="document.title = 'Pressed'">Press</button>
</body></html>"""
# A page five screens long whose first screen is such an iframe: wherever the
# pointer comes to rest in the middle of the window, it is over the iframe.
COVERED_PAGE = b"""<!DOCTYPE html>
<html><head><title>Covered</title></head>
<body style="height: 500vh">
  <iframe style="width: 90vw; height: 90vh" src="http://localhost:%s/spin"></iframe>
</body></html>"""
# The same iframe in a page that does not scroll: its content does, in a box
# (``outer``), and the iframe sits in a box of that box which has more than it
# shows and scrolls for no wheel (``clip``, ``overflow: hidden``).  Both boxes
# are in a shadow tree, which shows the iframe through a slot: no parent of
# the iframe in the document is one of them.
BOXED_PAGE = b"""<!DOCTYPE html>
<html><head><title>Boxed</title></head>
<body style="margin: 0">
  <div id="host">
    <template shadowrootmode="open">
      <div id="outer" style="height: 100vh; overflow: auto">
        <div id="clip" style="height: 95vh; overflow: hidden">
          <slot></slot>
          <div style="height: 100vh"></div>
        </div>
        <div style="height: 400vh"></div>
      </div>
    </template>
    <iframe style="display: block; width: 90vw; height: 90vh"
            src="http://localhost:%s/spin"></iframe>
  </div>
</body></html>"""
# Boxes that scroll, each where a wheel finds it through something else: one
# on the page (``plain``), one in a shadow tree around slotted content that
# has a shadow tree of its own (``shadowed``), one in the corner of a frame of
# the page's own site that has a border and padding (``corner``), that frame's
# document, and the page, three screens long.  Below them, what a wheel does
# not scroll and does not look beyond (``overscroll-behavior``): a box at its
# end (``held``), one with nothing to scroll (``idle``), one that hides what
# it does not show (``shut``) and a frame whose document is at its end
# (``sealed``); and a frame whose document hides what it does not show
# (``blind``), which a wheel looks beyond.  Below those, boxes whose content
# is in a wrapper that would keep the scrolling to itself and has no box that
# scrolls (``through``: no box at all, ``lined``: an inline one, ``rowed``: a
# table row), which a wheel does not stop at; and a frame drawn at twice its
# size (``scaled``) with a box in its corner (``nook``).  ``sentinel`` stays
# in its corner of the window wherever the page is.
SCROLLERS_PAGE = b"""<!DOCTYPE html>
<html><head><title>Scrollers</title>
<style>
  .below { position: absolute; top: 300px; width: 150px; height: 150px; border: 0 }
  .last { top: 500px }
  .kept { overscroll-behavior: contain }
</style></head>
<body style="margin: 0; height: 300vh">
  <div id="plain" style="position: absolute; left: 0; top: 0; width: 200px; height: 200px;
                         overflow: auto">
    <div style="height: 1000px"></div>
  </div>
  <div id="host" style="position: absolute; left: 300px; top: 0; width: 200px; height: 200px">
    <template shadowrootmode="open">
      <div id="shadowed" style="height: 200px; overflow: auto">
        <slot></slot>
        <div style="height: 1000px"></div>
      </div>
    </template>
    <div>
      <template shadowrootmode="open"><div style="height: 150px"></div></template>
    </div>
  </div>
  <iframe id="frame" style="position: absolute; left: 600px; top: 0; width: 300px; height: 200px;
                            border: 10px solid; padding: 5px"
          srcdoc='<body style="margin: 0; height: 1000px"><div id="corner" style="width: 100px;
                  height: 100px; overflow: auto"><div style="height: 500px"></div></div></body>'>
  </iframe>
  <div id="held" class="below kept" style="left: 0; overflow: auto">
    <div style="height: 1000px"></div>
  </div>
  <div id="idle" class="below kept" style="left: 200px; overflow: auto"></div>
  <div id="shut" class="below kept" style="left: 400px; overflow: hidden">
    <div style="height: 1000px"></div>
  </div>
  <iframe id="sealed" class="below" style="left: 600px"
          srcdoc='<html style="overscroll-behavior: contain">
                  <body style="margin: 0; height: 1000px"></body></html>'></iframe>
  <iframe id="blind" class="below" style="left: 800px"
          srcdoc='<html style="overflow: hidden">
                  <body style="margin: 0; height: 1000px"></body></html>'></iframe>
  <div id="through" class="below last" style="left: 0; overflow: auto">
    <div class="kept" style="display: contents; overflow: auto">
      <div style="height: 1000px"></div>
    </div>
  </div>
  <div id="lined" class="below last" style="left: 200px; overflow: auto">
    <span class="kept" style="overflow: auto">
      <span style="display: inline-block; width: 100px; height: 1000px"></span>
    </span>
  </div>
  <div id="rowed" class="below last" style="left: 400px; overflow: auto">
    <div style="display: table">
      <div class="kept" style="display: table-row; overflow: auto">
        <div style="display: table-cell; width: 100px; height: 1000px"></div>
      </div>
    </div>
  </div>
  <iframe id="scaled" style="position: absolute; left: 600px; top: 500px; width: 150px;
                             height: 60px; border: 5px solid; padding: 5px;
                             transform: scale(2); transform-origin: 0 0"
          srcdoc='<body style="margin: 0; height: 1000px"><div id="nook" style="width: 50px;
                  height: 50px; overflow: auto"><div style="height: 500px"></div></div></body>'>
  </iframe>
  <div id="sentinel" style="position: fixed; right: 0; bottom: 0; width: 150px; height: 150px;
                            overflow: auto">
    <div style="height: 1000px"></div>
  </div>
</body></html>"""
# How far each of them is scrolled, and all of them back to where they
# start: ``held`` and the document of ``sealed`` at their ends, the others at
# their beginnings (``plain`` at its end, and a page that hides what it does
# not show, when told so).  A wheel is turned on what the compositor has of
# the page, which it has two frames later.
SCROLLERS_OFFSETS_JS = """() => ({
  plain: plain.scrollTop,
  shadowed: host.shadowRoot.getElementById("shadowed").scrollTop,
  corner: frame.contentDocument.getElementById("corner").scrollTop,
  frame: frame.contentWindow.scrollY,
  held: held.scrollTop,
  idle: idle.scrollTop,
  shut: shut.scrollTop,
  sealed: sealed.contentWindow.scrollY,
  blind: blind.contentWindow.scrollY,
  through: through.scrollTop,
  lined: lined.scrollTop,
  rowed: rowed.scrollTop,
  nook: scaled.contentDocument.getElementById("nook").scrollTop,
  scaled: scaled.contentWindow.scrollY,
  sentinel: sentinel.scrollTop,
  page: scrollY,
})"""
SCROLLERS_RESET_JS = """async ({plainAtItsEnd, pageShut}) => {
  document.documentElement.style.overflow = pageShut ? "hidden" : "";
  plain.scrollTop = plainAtItsEnd ? plain.scrollHeight : 0;
  host.shadowRoot.getElementById("shadowed").scrollTop = 0;
  frame.contentDocument.getElementById("corner").scrollTop = 0;
  frame.contentWindow.scrollTo(0, 0);
  held.scrollTop = held.scrollHeight;
  shut.scrollTop = 0;
  sealed.contentWindow.scrollTo(0, sealed.contentDocument.documentElement.scrollHeight);
  blind.contentWindow.scrollTo(0, 0);
  through.scrollTop = lined.scrollTop = rowed.scrollTop = 0;
  scaled.contentDocument.getElementById("nook").scrollTop = 0;
  scaled.contentWindow.scrollTo(0, 0);
  sentinel.scrollTop = 0;
  scrollTo(0, 0);
  await new Promise((drawn) => requestAnimationFrame(() => requestAnimationFrame(drawn)));
}"""
# A page whose root element and body each say what they keep to themselves.
# A body hands its scrolling over to the window unless one of the two is
# contained; it then scrolls by itself.
CONTAINED_PAGE = b"""<!DOCTYPE html>
<html style="%s"><head><title>Contained</title></head>
<body style="margin: 0; height: 100vh; overflow: auto; %s">
  <div style="height: 300vh"></div>
</body></html>"""
# The pages under ``/contained/``: what the root says, what the body says,
# and how far a wheel turned by 100 leaves the body and the window.  A
# container that answers scroll-state queries only is not contained.
CONTAINED = {
    "painted": (b"", b"contain: paint", [100, 0]),
    "anchored": (b"", b"container-type: anchored", [100, 0]),
    "asked": (b"", b"container-type: scroll-state; overscroll-behavior: contain", [0, 100]),
    "root-asked": (b"container-type: scroll-state", b"overscroll-behavior: contain", [0, 100]),
}
DRAWN_JS = "() => new Promise((drawn) => requestAnimationFrame(() => requestAnimationFrame(drawn)))"

# A form whose submission the server answers only after SLOW_POST_SECS,
# longer than the 5 s that ``_human_click`` gives the glided point to be hittable.
SLOW_FORM_PAGE = b"""<!DOCTYPE html>
<html><head><title>Slow Form</title></head>
<body>
  <form method="post" action="/slowform">
    <button type="submit">Submit slowly</button>
  </form>
</body></html>"""
SLOW_POST_SECS = 7.0
SLOW_POSTS: list[str] = []

# ``document.title`` answers at once with an object whose own getter never
# returns: the title's bounded wait passes and its serialization wedges.
HOSTILE_TITLE_PAGE = (
    b"<!DOCTYPE html><html><head><title>Hostile</title></head><body><p>hostile</p><script>"
    b'Object.defineProperty(document, "title", {get() { return {get x() { while (true) {} }}; }});'
    b"</script></body></html>"
)


@pytest.fixture(scope="module")
def http_server():
    class Handler(BaseHTTPRequestHandler):
        # A browser's idle preconnect ends after this, not at interpreter exit.
        timeout = 30

        def do_GET(self) -> None:  # noqa: N802
            port = self.headers.get("Host", "").rsplit(":", 1)[-1].encode()
            pages = {
                "/": FORM_PAGE,
                "/second": SECOND_PAGE,
                "/long": LONG_PAGE,
                "/roles": ROLE_PAGE,
                "/empty": EMPTY_PAGE,
                "/newtab": NEW_TAB_PAGE,
                "/keytest": KEY_PAGE,
                "/rows": ROWS_PAGE,
                "/cards": CARDS_PAGE,
                "/framed": FRAMED_PAGE % port,
                "/strip": STRIP_PAGE % port,
                "/covered": COVERED_PAGE % port,
                "/boxed": BOXED_PAGE % port,
                "/scrollers": SCROLLERS_PAGE,
                "/spin": SPIN_PAGE,
                "/trap": TRAP_PAGE,
                "/slowform": SLOW_FORM_PAGE,
                "/hostile-title": HOSTILE_TITLE_PAGE,
            }
            for name, says in CONTAINED.items():
                pages[f"/contained/{name}"] = CONTAINED_PAGE % says[:2]
            content = pages.get(self.path, FORM_PAGE)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(content)

        def do_POST(self) -> None:  # noqa: N802
            SLOW_POSTS.append(self.path)
            time.sleep(SLOW_POST_SECS)
            self.do_GET()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.fixture(scope="module")
def web_tool():
    tool = WebUseTool(user_data_dir=None, headless=True)
    yield tool
    tool.close()


def _in_own_thread(body: Any, timeout: float = 100) -> None:
    """Run *body* in a fresh thread, as every real task has, and re-raise its failure.

    A sync Playwright is one per thread and the module's ``web_tool``
    already owns this one; a body that hangs fails instead of hanging
    the session (the thread is a daemon).
    """
    errors: list[BaseException] = []

    def _run() -> None:
        try:
            body()
        except BaseException as exc:  # noqa: BLE001 - reported in the test thread
            errors.append(exc)

    thread = threading.Thread(target=_run, name="web-tool-under-test", daemon=True)
    thread.start()
    thread.join(timeout)
    assert not thread.is_alive(), "the browser tool hung"
    if errors:
        raise errors[0]


def _hold_profile(
    profile_dir: str,
    url: str,
    opened: threading.Event,
    release: threading.Event,
    tools: list[WebUseTool],
    errors: dict[str, BaseException],
) -> None:
    """Open *url* in a tool on *profile_dir*, set *opened* and keep it open until *release*.

    The tool is added to *tools* before it launches, so the test can
    close the browser of a worker that hangs.  A failure, one of the
    close included, is stored in *errors* under the thread's name, and
    *opened* is set on every way out so the test never waits for a
    worker that failed.
    """
    try:
        tool = WebUseTool(user_data_dir=profile_dir, headless=True)
        tools.append(tool)
        try:
            assert "Test Form" in tool.go_to_url(url)
            opened.set()
            assert release.wait(timeout=660), "the test never released the profile"
        finally:
            tool.close()
    except BaseException as exc:  # noqa: BLE001 - reported in the test thread
        errors[threading.current_thread().name] = exc
    finally:
        opened.set()


def _is_over(box: dict[str, float], move: dict[str, Any]) -> bool:
    """Whether the point a pointer *move* goes to lies in *box* (a Playwright bounding box)."""
    return bool(
        box["x"] <= move["x"] <= box["x"] + box["width"]
        and box["y"] <= move["y"] <= box["y"] + box["height"]
    )


def _join_all(threads: list[threading.Thread], timeout: float) -> list[str]:
    """Join *threads* within *timeout* seconds in all; return the names of those still running."""
    deadline = time.monotonic() + timeout
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    return [thread.name for thread in threads if thread.is_alive()]


def _kill_driver(tool: WebUseTool) -> int:
    """SIGKILL the Node driver behind *tool*'s Playwright (a driver crash); return its pid."""
    pid: int = tool._playwright._impl_obj._connection._transport._proc.pid
    os.kill(pid, signal.SIGKILL)
    return pid


def _wait_until_exited(pid: int, timeout: float = 10) -> None:
    """Wait for the child *pid* to exit without reaping it.

    Without pidfds asyncio's thread-based child watcher may have reaped
    it already, which ``waitid`` reports as ``ChildProcessError``.
    """
    deadline = time.monotonic() + timeout
    try:
        while os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
            assert time.monotonic() < deadline, f"pid {pid} did not exit"
            time.sleep(0.05)
    except ChildProcessError:
        pass


def _assert_process_gone(pid: int, what: str, timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    pytest.fail(f"{what} (pid {pid}) survived")


def _tool_started_on_a_worker_thread(http_server: str) -> tuple[WebUseTool, int]:
    """Create a tool and load a page on a worker thread; return it with its driver's pid.

    The worker has exited when this returns, so the sync API's greenlet
    is unreachable: a later call from the test thread is the daemon's
    atexit hook closing a tool a pool worker created.
    """
    box: dict[str, Any] = {}

    def body() -> None:
        tool = WebUseTool(user_data_dir=None, headless=True)
        try:
            assert "Test Form" in tool.go_to_url(http_server + "/")
        except BaseException:
            tool.close()
            raise
        box["tool"] = tool
        box["pid"] = tool._playwright._impl_obj._connection._transport._proc.pid

    _in_own_thread(body)
    return box["tool"], box["pid"]


class TestNavigation:

    def test_go_to_invalid_url(self, web_tool):
        result = web_tool.go_to_url("http://localhost:99999/nonexistent")
        assert "Error" in result

    def test_tab_list_shows_a_tab_whose_title_cannot_be_serialized_as_unresponsive(
        self, web_tool, http_server
    ):
        """One tab whose title read times out must not abort the whole listing.

        ``_read_page`` raises the built-in ``TimeoutError`` when the page's
        answer cannot be serialized; the per-tab recovery of ``tab:list``
        caught only Playwright's unrelated ``TimeoutError`` class, so the
        healthy tabs were lost with the listing.  The hostile page is
        served from another site (``localhost``) so the renderer it
        wedges is not the healthy tab's.
        """
        assert "Second Page" in web_tool.go_to_url(f"{http_server}/second")
        healthy = web_tool._page
        hostile_url = f"{http_server.replace('127.0.0.1', 'localhost')}/hostile-title"
        hostile = web_tool._context.new_page()
        try:
            hostile.goto(hostile_url, wait_until="domcontentloaded")
            listing = web_tool.go_to_url("tab:list")
        finally:
            hostile.close()
        assert listing.startswith("Open tabs ("), listing
        assert f"Second Page - {http_server}/second (active)" in listing
        assert f"(unresponsive) - {hostile_url}" in listing
        assert web_tool._page is healthy
        assert "Second Page" in web_tool.go_to_url(f"{http_server}/second")


class TestScreenshot:

    def test_a_described_screenshot_is_saved_and_the_schema_offers_the_description(
        self, web_tool, http_server, tmp_path
    ):
        """``description`` says what the picture shows, for the chat to
        caption the picture with.  The tool saves the picture and answers
        with its path as it does without one, and the schema the model
        gets offers the argument, optional, with its docstring text."""
        assert "Second Page" in web_tool.go_to_url(f"{http_server}/second")
        plain, described = tmp_path / "plain.png", tmp_path / "described.png"
        assert web_tool.screenshot(str(plain)) == f"Screenshot saved to {plain}"
        said = web_tool.screenshot(str(described), description="The second page")
        assert said == f"Screenshot saved to {described}"
        png = b"\x89PNG\r\n\x1a\n"
        assert described.read_bytes().startswith(png)
        # The same picture: the PNG header states the same width and height.
        assert described.read_bytes()[:24] == plain.read_bytes()[:24]

        schema = model(DEFAULT_DECISIONS_MODEL)._function_to_openai_tool(web_tool.screenshot)
        params = schema["function"]["parameters"]
        assert list(params["properties"]) == ["file_path", "description"]
        offered = params["properties"]["description"]
        assert offered["type"] == "string"
        assert offered["description"].startswith("What the screenshot shows")
        assert "description" not in params["required"]


class TestClick:
    def test_slow_form_submission_is_posted_once(self, web_tool, http_server):
        """A click whose navigation outlives the 5 s positioned-click bound is not repeated.

        Playwright's click timeout also covers the navigation the click
        started; ``_human_click`` took every timeout for "point not
        hittable" and clicked again at the centre, submitting a form the
        server answers slowly a second time.
        """
        del SLOW_POSTS[:]
        tree = web_tool.go_to_url(f"{http_server}/slowform")
        match = re.search(r'\[(\d+)\] button "Submit slowly"', tree)
        assert match, tree
        result = web_tool.click(int(match.group(1)))
        assert result.startswith("Page: Slow Form"), result
        assert SLOW_POSTS == ["/slowform"]

    def test_an_id_names_its_element_whatever_the_page_does_meanwhile(self, web_tool, http_server):
        """An id acts on the element it was shown next to, or on nothing.

        Ids were looked up again by role, name and position on every use.
        After the page changed under the agent, the id of a removed row's
        button clicked the next row's (the positions shift), the last
        row's id clicked the first row's (the "only match" and "first
        visible" fallbacks), and an id the tree never had was numbered
        against a snapshot the agent had not seen.  Pinning the ids to
        element references read before and after the tree left the ones
        that could not be matched to be found by position still: of two
        cards of one name that had traded places, the first id pressed
        the second.  The tree and the reference behind each id are now
        one snapshot of the page.
        """

        def rows(role: str) -> list[int]:
            tree = web_tool.go_to_url(f"{http_server}/rows")
            return [int(i) for i in re.findall(rf"\[(\d+)\] {role}", tree)]

        def title() -> str:
            return str(web_tool.evaluate_script("() => document.title"))

        def refused(result: str, element_id: int) -> bool:
            return f"element {element_id}: " in result and "get_page_content()" in result

        # A row inserted above moves every position; the ids stay on their elements.
        insert_row = (
            "() => document.querySelector('ul').insertAdjacentHTML('afterbegin',"
            " '<li>zero <button onclick=\"document.title += \\' zero\\'\">Delete</button>"
            "<input oninput=\"document.title += \\' 0\\'\"></li>')"
        )
        arrive_for_a_while = (
            "() => { window.busy = true; const until = performance.now() + 300;"
            f" const add = {insert_row};"
            " (function tick() { add();"
            " if (performance.now() < until) setTimeout(tick, 0); else window.busy = false; })(); }"
        )
        deletes = rows('button "Delete"')
        assert len(deletes) == 3
        web_tool.evaluate_script(insert_row)
        assert web_tool.click(deletes[1]).startswith("Page: Rows two")
        fields = rows("textbox")
        web_tool.evaluate_script(insert_row)
        assert web_tool.type_text(fields[2], "x").startswith("Page: Rows 3")

        # A removed element's id is refused: the next row's button is not clicked...
        deletes = rows('button "Delete"')
        web_tool.evaluate_script("() => document.querySelectorAll('li')[1].remove()")
        assert refused(web_tool.click(deletes[1]), deletes[1])
        # ...nor the first row's for the last one's...
        web_tool.evaluate_script("() => document.querySelectorAll('li')[1].remove()")
        assert refused(web_tool.click(deletes[2]), deletes[2])
        # ...and an element swapped for a look-alike is not the one the agent saw.
        web_tool.evaluate_script(
            "() => { const li = document.querySelector('li'); li.replaceWith(li.cloneNode(true)); }"
        )
        assert refused(web_tool.click(deletes[0]), deletes[0])
        assert refused(web_tool.click(len(web_tool._elements) + 1), len(web_tool._elements) + 1)
        assert title() == "Rows"
        # An id of a document the tab has left is refused the same way, on the
        # document it went back to as well (Playwright's own error named a frame).
        web_tool.go_to_url(f"{http_server}/keytest")
        deletes = rows('button "Delete"')
        web_tool.evaluate_script("() => history.back()")
        deadline = time.monotonic() + 10
        while title() != "Key Test" and time.monotonic() < deadline:
            time.sleep(0.1)
        assert refused(web_tool.click(deletes[0]), deletes[0])
        assert title() == "Key Test"

        # Two cards of one name trade places: the id presses the card it was shown
        # next to.  A card's name, which the snapshot leaves to the heading inside
        # it, is shown; the link hidden from the accessibility tree is not, nor is
        # what the iframe holds.
        tree = web_tool.go_to_url(f"{http_server}/cards")
        assert tree.split("\n\n", 1)[1] == CARDS_TREE
        web_tool.evaluate_script(
            "() => { const two = document.getElementById('two'); two.parentNode.prepend(two); }"
        )
        assert web_tool.click(1).startswith("Page: first")
        assert web_tool.click(4).startswith("Page: rich")
        # A link the pointer cannot reach itself is pressed through the node
        # inside it that it can reach.
        assert web_tool.click(5).startswith("Page: swatch")
        assert web_tool.click(6).startswith("Page: badge")

        # An element the pointer cannot reach, nor anything inside it (a button
        # that takes no pointer events, an option of a closed list), has no
        # reference to pin an id to: it is shown without one.  What is hidden from
        # the accessibility tree is not shown at all.
        rows("button")
        tree = web_tool.get_page_content()
        assert tree.endswith('- button "Ghost"\n- button "Ghost"\n- list:\n  - listitem'), tree
        assert "Decor" not in tree
        tree = web_tool.go_to_url(http_server)
        assert '- option "Red" [selected]' in tree and "] option" not in tree, tree

        # Rows arriving while the page is being read: the tree and its ids are one
        # snapshot, so the id next to row two's button presses that button.
        rows("button")
        for pressed in range(1, 4):
            web_tool.evaluate_script(arrive_for_a_while)
            tree = web_tool.get_page_content()
            deadline = time.monotonic() + 30
            while web_tool.evaluate_script("() => String(window.busy)") == "true":
                assert time.monotonic() < deadline
                time.sleep(0.05)
            match = re.search(r'text: two\n\s+- \[(\d+)\] button "Delete"', tree)
            assert match, tree
            assert web_tool.click(int(match.group(1))).startswith("Page: Rows" + " two" * pressed)

    def test_ids_work_on_a_page_whose_iframe_does_not_answer(self, web_tool, http_server):
        """An iframe that never answers holds the tree up for seconds, and breaks nothing.

        The snapshot the tree and its ids come from reads the page's iframes too.
        One wedged in a renderer of its own keeps it waiting until its deadline
        for them (2 s), when the page's own part comes back.
        """
        try:
            started = time.monotonic()
            tree = web_tool.go_to_url(f"{http_server}/framed")
            match = re.search(r'\[(\d+)\] button "Press"', tree)
            assert match, tree
            assert web_tool.click(int(match.group(1))).startswith("Page: Pressed")
            assert time.monotonic() - started < 60
        finally:
            web_tool.go_to_url("about:blank")

    def test_a_pointer_path_over_an_iframe_that_does_not_answer_ends_there(self, http_server):
        """The pointer's way to an element may cross an iframe that never answers.

        A move is acknowledged by the renderer of the frame under the
        pointer, and the wedged iframe has one of its own: a path over it
        held the move until the input watchdog killed the browser (15 s),
        under a page that was answering all along.  The hover, the click
        or the scroll then failed with "Target page, context or browser
        has been closed"; with the random point the tool starts the
        pointer at, that was about one run in three of the test above.
        Here the iframe lies across the window between the button the
        pointer rests on and the one it goes to, so the tool's own path
        has waypoints over it.  The first move that the frame holds is
        given up, and one more move puts the pointer on the button.

        The browser is the test's own, and the iframe answers until the
        pointer comes: what never returns is its own ``mousemove``
        handler.  An iframe whose first script never returns held a
        move only in a browser that had shown no such frame before, and
        not in every run there (Chromium 156, with other tests running).
        Otherwise the browser sent the moves over the iframe to the page
        around it, which answered them (the page's own ``mousemove``
        listener saw them on the iframe element, 22 Dec 2026), and no
        path was cut short.
        """

        tool = WebUseTool(user_data_dir=None, headless=True)

        def body() -> None:
            try:
                tree = tool.go_to_url(f"{http_server}/strip")
                buttons = re.findall(r'\[(\d+)\] button "(\w+)"', tree)
                ids = {name: int(ref) for ref, name in buttons}
                assert set(ids) == {"Start", "Press"}, tree
                page, browser = tool._page, tool._browser_pid
                strip = page.locator("iframe").bounding_box()
                button = page.get_by_role("button", name="Press").bounding_box()
                assert tool.click(ids["Start"], "hover").startswith("Page: Strip")
                moves: list[dict[str, Any]] = []
                with Pause(WebUseTool._pointer_step.__code__, functools.partial(logged, moves)):
                    assert tool.click(ids["Press"], "hover").startswith("Page: Strip")
                    glide, rest = list(moves), tool._mouse_xy
                    assert tool.click(ids["Press"]).startswith("Page: Pressed")
                    assert tool.scroll("down", 1).startswith("Page: Pressed")
                # A glide is made of moves of two events each.  The first one
                # over the iframe is held and is the last of them: a single
                # event then puts the pointer on the button, where it stays.
                over_the_iframe = [move for move in glide if _is_over(strip, move)]
                steps = [move["steps"] for move in glide]
                assert steps == [2] * (len(glide) - 1) + [1], glide
                assert over_the_iframe == [glide[-2]], glide
                assert _is_over(button, glide[-1]) and rest == (glide[-1]["x"], glide[-1]["y"])
                # The page is the one it was, in the browser it was in.
                assert tool._page is page and not page.is_closed()
                assert tool._browser_pid == browser
            finally:
                tool.close()

        try:
            _in_own_thread(body)
        finally:
            # A body that hung never reached its close: this one, from the
            # test's thread, reaps its browser.  After a body that ended
            # there is nothing left to close.
            tool.close()

    def test_scroll_with_the_pointer_over_an_iframe_that_does_not_answer(
        self, web_tool, http_server
    ):
        """The page scrolls although the wheel would be turned over a wedged iframe.

        The wheel is turned where the pointer comes to rest, somewhere in
        the middle of the window, and here that is over the iframe, which
        holds a wheel as it holds the pointer: the scroll ended with the
        browser killed ("Error scrolling down: Mouse.wheel: Target page,
        context or browser has been closed").  The page is scrolled as far
        as two notches of the wheel go, 240 to 360 pixels each, and again
        from where that left the pointer.
        """
        try:
            assert web_tool.go_to_url(f"{http_server}/covered").startswith("Page: Covered")
            page, browser = web_tool._page, web_tool._browser_pid
            assert web_tool.scroll("down", 2).startswith("Page: Covered")
            scrolled = page.evaluate("scrollY")
            assert 480 <= scrolled <= 720
            assert web_tool.scroll("down", 1).startswith("Page: Covered")
            assert page.evaluate("scrollY") > scrolled
            assert web_tool._page is page and not page.is_closed()
            assert web_tool._browser_pid == browser
        finally:
            web_tool.go_to_url("about:blank")

    def test_scroll_over_an_iframe_that_does_not_answer_turns_the_box_around_it(
        self, web_tool, http_server
    ):
        """What scrolls is what a wheel turned at that point scrolls.

        Not the page, which has nothing to scroll here, nor the nearest
        box with more than it shows, which no wheel scrolls
        (``overflow: hidden``): the first box around the iframe that
        scrolls for a wheel.  It is in a shadow tree, and it was not
        looked for there: the scroll returned the page as if it had
        scrolled, and nothing had.
        """
        try:
            assert web_tool.go_to_url(f"{http_server}/boxed").startswith("Page: Boxed")
            page, browser = web_tool._page, web_tool._browser_pid
            assert web_tool.scroll("down", 2).startswith("Page: Boxed")
            tops = page.evaluate(
                "[...['outer', 'clip'].map((id) => host.shadowRoot.getElementById(id).scrollTop),"
                " scrollY]"
            )
            assert 480 <= tops[0] <= 720 and tops[1:] == [0, 0]
            assert web_tool._page is page and not page.is_closed()
            assert web_tool._browser_pid == browser
        finally:
            web_tool.go_to_url("about:blank")

    def test_the_scroll_for_a_held_wheel_turns_what_a_wheel_turns(self, web_tool, http_server):
        """``_SCROLL_AT_POINT_JS`` scrolls what a wheel turned at the same point scrolls.

        Each point is tried with the wheel and then with the script, on
        frames that all answer: a box on the page, one in a shadow tree,
        one in a frame of the page's own site (the point is 5 px inside
        it, less than the frame's border and padding), that frame's
        document, the page, and the page again for a box that is at its
        end and for a frame whose document hides what it does not show.
        Then the boxes around a wrapper that has no box to keep the
        scrolling in, and a frame drawn at twice its size: the box in it
        and its document, at points that are neither's in pixels of the
        page, one of them at the frame's own scroll bar, where no
        element is.  Then what a wheel scrolls nothing for: the boxes and the
        frame that keep their scrolling to themselves, and a page that
        hides what it does not show, which a script can scroll all the
        same.
        """
        try:
            assert web_tool.go_to_url(f"{http_server}/scrollers").startswith("Page: Scrollers")
            page = web_tool._page
            width, height = page.evaluate("[innerWidth, innerHeight]")

            def wheel(x: float, y: float) -> None:
                page.mouse.move(x, y)
                page.mouse.wheel(0, 100)

            def script(x: float, y: float) -> None:
                page.evaluate(_SCROLL_AT_POINT_JS, [x, y, 0, 100])

            for x, y, state, scrolled in (
                (100, 100, {}, "plain"),
                (400, 100, {}, "shadowed"),
                (710, 110, {}, "corner"),
                (815, 115, {}, "frame"),
                (1000, 400, {}, "page"),
                (100, 100, {"plainAtItsEnd": True}, "page"),
                (875, 375, {}, "page"),  # over ``blind``
                (75, 575, {}, "through"),
                (250, 575, {}, "lined"),
                (450, 575, {}, "rowed"),
                (700, 600, {}, "nook"),
                (820, 540, {}, "scaled"),
                (900, 540, {}, "scaled"),  # where the frame shows a scroll bar, if it shows one
                (75, 375, {}, None),  # over ``held``
                (275, 375, {}, None),  # over ``idle``
                (475, 375, {}, None),  # over ``shut``
                (675, 375, {}, None),  # over ``sealed``
                (1000, 400, {"pageShut": True}, None),
                (100, 100, {"plainAtItsEnd": True, "pageShut": True}, None),
            ):
                for turn in (wheel, script):
                    page.evaluate(SCROLLERS_RESET_JS, state)
                    expected = page.evaluate(SCROLLERS_OFFSETS_JS)
                    if scrolled:
                        expected[scrolled] += 100
                    turn(x, y)
                    # That nothing else moved shows in what moves next.
                    wheel(width - 75, height - 75)
                    expected["sentinel"] += 100
                    deadline = time.monotonic() + 10
                    while (tops := page.evaluate(SCROLLERS_OFFSETS_JS)) != expected:
                        assert time.monotonic() < deadline, (turn.__name__, x, y, tops, expected)
                        time.sleep(0.05)
        finally:
            web_tool.go_to_url("about:blank")

    @pytest.mark.parametrize("name", CONTAINED)
    def test_the_scroll_for_a_held_wheel_turns_a_contained_body_and_no_other(
        self, web_tool, http_server, name
    ):
        """A contained body scrolls as a box of the page does, for a wheel and for the script.

        The window scrolls as the body says only when neither the body nor
        the root element is contained.  The script took every body for the
        window's, found nothing there for the window to scroll, and
        scrolled nothing.  It then took every query container for a
        contained one: where the body or the root answered scroll-state
        queries, which contains nothing, it tried the body, which had
        handed its scrolling over, and left the window where it was.
        """
        expected = CONTAINED[name][2]
        try:
            for turn in ("wheel", "script"):
                url = f"{http_server}/contained/{name}"
                assert web_tool.go_to_url(url).startswith("Page: Contained")
                page = web_tool._page
                page.evaluate(DRAWN_JS)
                if turn == "wheel":
                    page.mouse.move(200, 200)
                    page.mouse.wheel(0, 100)
                else:
                    page.evaluate(_SCROLL_AT_POINT_JS, [200, 200, 0, 100])
                deadline = time.monotonic() + 10
                while (tops := page.evaluate("[document.body.scrollTop, scrollY]")) != expected:
                    assert time.monotonic() < deadline, (turn, tops)
                    time.sleep(0.05)
        finally:
            web_tool.go_to_url("about:blank")

    def test_click_does_not_adopt_a_tab_another_task_opened(self, web_tool, http_server):
        """A tab that appears during the click but was not opened by the page stays alone.

        Tools driving the daemon's Browser tab share one context with the
        tabs of every other task; ``_adopt_new_tab`` compared page counts
        and switched to the newest page of the context whatever opened
        it.  The other task's tab is opened at the real synchronisation
        point: while the clicked link's request is being routed.
        """
        tree = web_tool.go_to_url(f"{http_server}/")
        page = web_tool._page
        match = re.search(r'\[(\d+)\] link "Go to second page"', tree)
        assert match, tree
        opened: list[Any] = []

        def open_another_tab(route: Any) -> None:
            try:
                opened.append(web_tool._context.new_page())
                opened[-1].goto(f"{http_server}/long", wait_until="domcontentloaded")
            finally:
                route.continue_()

        page.route("**/second", open_another_tab)
        try:
            result = web_tool.click(int(match.group(1)))
        finally:
            page.unroute("**/second")
            for other in opened:
                other.close()
        assert len(opened) == 1
        assert result.startswith("Page: Second Page"), result
        assert web_tool._page is page

    def test_click_adopts_the_tab_the_page_opened(self, web_tool, http_server):
        """A ``target=_blank`` link's tab, opened by the clicked page, is adopted."""
        tree = web_tool.go_to_url(f"{http_server}/newtab")
        page = web_tool._page
        match = re.search(r'\[(\d+)\] link "Open in new tab"', tree)
        assert match, tree
        with web_tool._context.expect_page() as opened:
            result = web_tool.click(int(match.group(1)))
        popup = opened.value
        try:
            assert result.startswith("Page: Second Page"), result
            assert web_tool._page is popup and popup.opener() is page
        finally:
            popup.close()
            web_tool._adopt_page(page)

    @posix_only("the driver is frozen with SIGSTOP")
    def test_the_wait_for_a_tab_ends_a_round_trip_past_its_time_at_most(
        self, http_server, monkeypatch
    ):
        """A driver that stands still holds the wait for a new tab by one cancelled call.

        The page opens a tab whose site never answers: the browser lists
        the tab at once, and the driver hands none over.  The driver is
        stopped as the browser is asked about the tab half a second
        before the wait's time is up.  The question is cancelled when
        that time is up, and the driver, which takes no cancellation
        back, is killed a round trip later (``_cdp_call``): the wait
        ends then.  A question that had a round trip of its own for each
        of its calls, whatever was left of the wait, ended five and a
        half seconds past it.

        The browser is the test's own, and so is the thread it is driven
        from: the module's ``web_tool`` owns the Playwright of this one.
        """
        monkeypatch.setattr(wut, "_LIVE_PAGE_TIMEOUT", 5.0)
        tool = WebUseTool(user_data_dir=None, headless=True)
        held: list[Any] = []
        stopped: list[float] = []
        seen: dict[str, Any] = {}

        def body() -> None:
            rescue: threading.Timer | None = None
            driver = None
            try:
                tool.go_to_url(f"{http_server}/newtab")
                driver = tool._playwright._impl_obj._connection._transport._proc.pid
                seen.update(driver=driver, browser=tool._browser_pid)
                page = tool._page
                pages_before = list(tool._context.pages)
                popups_before = tool._popups()
                assert popups_before == set()

                def hold(route: Any) -> None:
                    """Leave the request for the tab's page unanswered: its site is silent."""
                    held.append(route)

                tool._context.route("**/second", hold)
                page.click("#newtab-link")
                listed = time.monotonic() + 30
                while not tool._popup_pending(popups_before, listed):
                    assert time.monotonic() < listed, "the browser never listed the tab"
                    time.sleep(0.05)
                assert tool._context.pages == pages_before, "the driver handed the tab over"

                def stop_late(started: float, _frame_locals: dict[str, Any]) -> bool:
                    """Stop the driver as the browser is asked late in the wait; hold nobody."""
                    late = time.monotonic() - started >= wut._LIVE_PAGE_TIMEOUT - 0.5
                    if not stopped and late:
                        assert signal_unreaped_child(driver, signal.SIGSTOP), "the driver was gone"
                        stopped.append(time.monotonic() - started)
                    return False

                # Should the wait hang on the stopped driver, the driver goes on after a minute.
                rescue = threading.Timer(60, signal_unreaped_child, (driver, signal.SIGCONT))
                rescue.daemon = True
                rescue.start()
                started = time.monotonic()
                with Pause(WebUseTool._popups.__code__, functools.partial(stop_late, started)):
                    tool._adopt_new_tab(pages_before, popups_before)
                seen["elapsed"] = time.monotonic() - started
                assert tool._page is page, "a tab was adopted"
            finally:
                if rescue is not None:
                    rescue.cancel()
                    rescue.join(10)
                if driver is not None:
                    signal_unreaped_child(driver, signal.SIGCONT)
                tool.close()

        _in_own_thread(body, timeout=200)
        driver, browser, elapsed = seen["driver"], seen["browser"], seen["elapsed"]
        assert stopped, "the browser was not asked about the tab late in the wait"
        bound = wut._LIVE_PAGE_TIMEOUT + wut._CDP_CALL_TIMEOUT_SECS
        assert wut._LIVE_PAGE_TIMEOUT <= elapsed < bound + 1.25, (
            f"the wait took {elapsed:.1f}s (the driver stood still from {stopped[0]:.1f}s on)"
        )
        assert held, "the tab's site was never asked for"
        _assert_process_gone(driver, "the Playwright driver")
        assert browser is not None
        _assert_process_gone(browser, "Chromium")


class TestCrashRecovery:
    """Verify the tool auto-recovers after Chromium/context dies unexpectedly.

    Simulates the "Google Chrome for Testing quit unexpectedly" scenario by
    closing the browser context out from under the tool.
    """

    def test_auto_relaunch_after_context_close(self, web_tool, http_server):
        web_tool.go_to_url(http_server + "/")
        assert web_tool._is_alive()
        web_tool._context.close()
        assert not web_tool._is_alive()
        result = web_tool.go_to_url(http_server + "/")
        assert "Test" in result
        assert web_tool._is_alive()

    def test_on_page_crash_preserves_context(self, web_tool, http_server):
        """_on_page_crash must keep _context alive for cleanup.

        Before the fix, both page crash and browser close used the same
        _on_browser_lost handler which cleared _context, making the main
        browser process unreachable and leaking it.
        """
        web_tool.go_to_url(http_server + "/")
        assert web_tool._is_alive()
        ctx = web_tool._context
        brw = web_tool._browser

        web_tool._on_page_crash()

        assert web_tool._page is None
        assert web_tool._context is ctx
        assert web_tool._browser is brw
        assert not web_tool._is_alive()

    def test_page_crash_closes_old_browser(self, web_tool, http_server):
        """After a page renderer crash, recovery must close the old browser.

        Reproduces the root cause of "Google Chrome for Testing quit
        unexpectedly": when only the renderer crashes, the old browser
        process must be terminated during recovery.  Before the fix,
        _on_browser_lost cleared the context reference, leaking the
        main browser process.
        """
        web_tool.go_to_url(http_server + "/")
        assert web_tool._is_alive()

        old_browser = web_tool._browser
        assert old_browser is not None

        web_tool._on_page_crash()
        assert not web_tool._is_alive()
        assert old_browser.is_connected()

        result = web_tool.go_to_url(http_server + "/")
        assert "Test Form" in result
        assert web_tool._is_alive()

        assert not old_browser.is_connected()

    @posix_only("SIGKILL of the driver process")
    @pytest.mark.timeout(120)
    def test_driver_crash_relaunches_instead_of_hanging(self, http_server):
        """A dead Playwright driver must not wedge the tool; the next call relaunches.

        Reproduces the hang seen when the Node driver crashed on an internal
        assertion: ``_is_alive`` trusted ``page.is_closed()``, local state
        the dead driver never updated, and the recovery's graceful
        ``context.close()`` waited forever for a close event nobody sends
        (the watchdog's kill of Chromium unwedges nothing without a
        driver to observe it).  The tool must detect the dead driver,
        discard it and come back with a fresh driver and browser.
        """

        def body() -> None:
            tool = WebUseTool(user_data_dir=None, headless=True)
            try:
                assert "Test Form" in tool.go_to_url(http_server + "/")
                old_playwright = tool._playwright
                old_browser_pid = tool._browser_pid
                assert old_browser_pid is not None
                _kill_driver(tool)
                # The call during which the driver dies may fail (like the
                # one during a renderer crash); the one after it must succeed.
                results = [tool.go_to_url(http_server + "/")]
                if "Test Form" not in results[0]:
                    results.append(tool.go_to_url(http_server + "/"))
                assert "Test Form" in results[-1], results
                assert tool._is_alive()
                assert tool._playwright is not None
                assert tool._playwright is not old_playwright
                assert tool._browser_pid not in (None, old_browser_pid)
                # The old Chromium (a child of the dead driver, reaped by
                # init, never a zombie of this process) must be gone too.
                _assert_process_gone(old_browser_pid, "old Chromium")
            finally:
                tool.close()

        _in_own_thread(body)

    @posix_only("SIGKILL of the driver process")
    @pytest.mark.timeout(120)
    def test_close_after_driver_died_while_idle_returns(self, http_server):
        """``close()`` after a driver death nobody has observed yet must return.

        The first close is what learns of the death (it fails); the second
        object's close would never return.  Chromium must be gone after.
        """

        def body() -> None:
            tool = WebUseTool(user_data_dir=None, headless=True)
            try:
                assert "Test Form" in tool.go_to_url(http_server + "/")
                browser_pid = tool._browser_pid
                assert browser_pid is not None
                _wait_until_exited(_kill_driver(tool))
                started = time.monotonic()
                assert tool.close() == "Browser closed."
                assert time.monotonic() - started < 30
                assert tool._playwright is None and tool._page is None
                _assert_process_gone(browser_pid, "Chromium")
                # And the tool is usable again afterwards.
                assert "Test Form" in tool.go_to_url(http_server + "/")
            finally:
                tool.close()

        _in_own_thread(body)

    @needs_pidfd_child_watcher
    @pytest.mark.timeout(120)
    def test_off_thread_close_reaps_a_driver_that_died_unobserved(self, http_server):
        """A driver dead under a parked loop stays a zombie until ``close()`` reaps it.

        Off the thread that started Playwright, ``stop()`` cannot run and
        the loop whose child watcher would reap the driver is parked with
        that thread's greenlet.  The close must reap the zombie without
        signalling it (``waitid`` reports the exit first) and leave no
        driver or Chromium behind.
        """
        tool, driver_pid = _tool_started_on_a_worker_thread(http_server)
        try:
            browser_pid = tool._browser_pid
            assert browser_pid is not None
            os.kill(driver_pid, signal.SIGKILL)
            _wait_until_exited(driver_pid)
            assert tool.close() == "Browser closed."
            assert tool._playwright is None
            # A zombie still answers kill(pid, 0): gone means reaped.
            _assert_process_gone(driver_pid, "Playwright driver")
            _assert_process_gone(browser_pid, "Chromium")
        finally:
            tool.close()

    @needs_pidfd_child_watcher
    @pytest.mark.timeout(120)
    def test_a_reaped_driver_is_not_signalled_again(self, http_server):
        """Once the driver is reaped its pid is nobody's to signal.

        The loop's child watcher can reap the driver before the transport
        records the exit (``returncode`` still unset), and the pid may
        belong to another process by then.  The test reaps it the way the
        watcher would; the kill helper must find nothing to signal or
        reap, and the close must still complete.
        """
        tool, driver_pid = _tool_started_on_a_worker_thread(http_server)
        try:
            os.kill(driver_pid, signal.SIGKILL)
            assert os.waitpid(driver_pid, 0)[0] == driver_pid
            assert tool._playwright._impl_obj._connection._transport._proc.returncode is None
            assert _kill_driver_process(tool._playwright) is None
            assert tool.close() == "Browser closed."
            assert tool._playwright is None
        finally:
            tool.close()


class TestSingletonLockCleanup:
    """Stale Singleton{Lock,Cookie,Socket} from a previously crashed Chromium
    must be removed before launching a persistent context."""

    def test_cleans_stale_singleton_files(self, tmp_path):
        (tmp_path / _SINGLETON_FILES[0]).symlink_to("stale-host-99999")
        (tmp_path / _SINGLETON_FILES[1]).write_text("stale")
        tool = WebUseTool(user_data_dir=str(tmp_path), headless=True)
        try:
            tool._clean_singleton_locks(str(tmp_path))
            for name in _SINGLETON_FILES:
                assert not (tmp_path / name).exists()
                assert not (tmp_path / name).is_symlink()
        finally:
            tool.close()


def _system_events_answers() -> bool:
    """Whether macOS lets this process ask System Events a question, within 3 s.

    The program that runs the tests needs the user's Automation consent for
    that: without it the question is refused, or waits for a consent dialog
    that no one answers.
    """
    try:
        asked = subprocess.run(
            ["osascript", "-e", 'tell application "System Events" to count application processes'],
            capture_output=True,
            timeout=3,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False
    return asked.returncode == 0


class TestFocusHelpers:
    """Tests for _get_frontmost_app and _activate_app focus management."""

    def test_get_frontmost_app_returns_string_on_macos(self):
        """On macOS, _get_frontmost_app should return the current app name."""
        result = _get_frontmost_app()
        if sys.platform == "darwin":
            if result is None and not _system_events_answers():
                pytest.skip("this process has no macOS Automation consent to ask System Events")
            assert isinstance(result, str)
            assert len(result) > 0
        else:
            assert result is None

    def test_activate_app_none_is_noop(self):
        """_activate_app(None) should silently do nothing."""
        _activate_app(None)

    @pytest.mark.skipif(sys.platform != "darwin", reason="Finder is a macOS app")
    def test_activate_app_with_valid_app(self):
        """_activate_app with a real app should not raise."""
        _activate_app("Finder")

    def test_activate_app_with_nonexistent_app(self):
        """_activate_app with a bogus name should not raise (best-effort)."""
        _activate_app("NonExistentApp12345")


class TestConcurrentProfileAccess:
    """Two WebUseTool instances sharing the same user_data_dir must not collide.

    Reproduces the "Something went wrong when opening your profile" error that
    occurs when multiple tasks (e.g. local extension + remote web server) try to
    use Chromium with the same profile directory simultaneously.
    """

    def test_second_instance_uses_different_profile(self, http_server, tmp_path):
        """When the profile is locked by one instance, a second must auto-select a variant.

        Each tool runs in its own thread (realistic: real tasks come from
        separate extension/web-server threads). Thread A locks the profile
        and signals readiness, then thread B launches and must detect the
        lock and use a numbered variant instead of crashing with the
        Chromium profile error.  Both keep their browser open until the
        test has looked, and both have exited (a hung one after its
        browser was closed from here) before the profile directory is
        given back.
        """
        profile_dir = str(tmp_path / "shared_profile")
        url = http_server + "/"
        a_ready, b_ready, release = threading.Event(), threading.Event(), threading.Event()
        tools: list[WebUseTool] = []
        errors: dict[str, BaseException] = {}
        holder = threading.Thread(
            target=_hold_profile,
            args=(profile_dir, url, a_ready, release, tools, errors),
            name="first-instance",
            daemon=True,
        )
        second = threading.Thread(
            target=_hold_profile,
            args=(profile_dir, url, b_ready, release, tools, errors),
            name="second-instance",
            daemon=True,
        )
        started: list[threading.Thread] = []
        try:
            holder.start()
            started.append(holder)
            # B's budget starts once A holds the profile, not with A's launch.
            assert a_ready.wait(timeout=300), "the first instance never opened its profile"
            assert not errors, errors
            second.start()
            started.append(second)
            assert b_ready.wait(timeout=300), "the second instance never opened a profile"
            assert not errors, errors
            assert os.path.isdir(f"{profile_dir}_1"), "B did not take a numbered variant"
        finally:
            release.set()
            hung = _join_all(started, 60)
            if hung:
                for tool in list(tools):
                    tool.close()  # ends the browser a hung worker is waiting on
                still_running = _join_all(started, 60)
                assert not still_running, f"{still_running} outlived their browsers"
        assert not hung, f"{hung} hung until their browsers were closed"
        assert not errors, errors

    @posix_only("Chromium's SingletonLock symlink is the POSIX profile lock")

    def test_resolve_skips_locked_profiles(self, tmp_path):
        """_resolve_user_data_dir skips the configured dir when it's locked."""
        import os

        profile = str(tmp_path / "profile")
        Path(profile).mkdir()
        (Path(profile) / "SingletonLock").symlink_to(f"hostname-{os.getpid()}")

        tool = WebUseTool(user_data_dir=profile, headless=True)
        try:
            resolved = tool._resolve_user_data_dir(ExitStack())
            assert resolved == f"{profile}_1"
        finally:
            tool.close()

    @posix_only("Chromium's SingletonLock symlink is the POSIX profile lock")

    def test_resolve_skips_multiple_locked(self, tmp_path):
        """_resolve_user_data_dir skips numbered variants that are also locked."""
        import os

        profile = str(tmp_path / "profile")
        for suffix in ["", "_1", "_2"]:
            d = Path(f"{profile}{suffix}")
            d.mkdir(parents=True)
            (d / "SingletonLock").symlink_to(f"hostname-{os.getpid()}")

        tool = WebUseTool(user_data_dir=profile, headless=True)
        try:
            resolved = tool._resolve_user_data_dir(ExitStack())
            assert resolved == f"{profile}_3"
        finally:
            tool.close()

    def test_resolve_returns_none_for_no_dir(self):
        """_resolve_user_data_dir returns None when user_data_dir is None."""
        tool = WebUseTool(user_data_dir=None, headless=True)
        try:
            assert tool._resolve_user_data_dir(ExitStack()) is None
        finally:
            tool.close()


class TestAccountsGoogleUrlRegex:
    """Pure unit tests for the accounts.google.com URL regex."""

    def test_matches_https_root(self):
        assert _ACCOUNTS_GOOGLE_URL_RE.match("https://accounts.google.com/")

    def test_matches_http_root(self):
        assert _ACCOUNTS_GOOGLE_URL_RE.match("http://accounts.google.com/")

    def test_matches_signin_path(self):
        assert _ACCOUNTS_GOOGLE_URL_RE.match(
            "https://accounts.google.com/signin/v2/identifier"
        )

    def test_matches_oauth_path(self):
        assert _ACCOUNTS_GOOGLE_URL_RE.match(
            "https://accounts.google.com/o/oauth2/v2/auth?foo=bar"
        )

    def test_rejects_other_google_host(self):
        assert not _ACCOUNTS_GOOGLE_URL_RE.match("https://www.google.com/")

    def test_rejects_subdomain_prefix(self):
        assert not _ACCOUNTS_GOOGLE_URL_RE.match("https://myaccounts.google.com/")

    def test_rejects_homograph_suffix(self):
        assert not _ACCOUNTS_GOOGLE_URL_RE.match(
            "https://accounts.google.com.evil.com/"
        )

    def test_rejects_ftp_scheme(self):
        assert not _ACCOUNTS_GOOGLE_URL_RE.match("ftp://accounts.google.com/")


def _is_accounts_google(request: Any) -> bool:
    return "accounts.google.com" in request.url


class TestAccountsGoogleRouteBlocking:
    """Verify the route registered in _launch_browser blocks accounts.google.com.

    These integration tests launch a real persistent-context browser
    (the only path where the route is currently registered) and confirm
    that any request to accounts.google.com is aborted before it leaves
    the browser.

    They run in a worker thread because the module-scoped ``web_tool``
    fixture leaves a Playwright greenlet parked on the main thread, which
    makes the next ``sync_playwright().start()`` on that thread raise.
    """

    def test_request_to_accounts_google_is_aborted(self, tmp_path, http_server):
        """The navigation fails with an aborted request; other hosts still load."""

        def body() -> None:
            tool = WebUseTool(user_data_dir=str(tmp_path / "profile"), headless=True)
            try:
                assert "Test Form" in tool.go_to_url(http_server + "/")
                url = "https://accounts.google.com/signin"
                with tool._context.expect_event(
                    "requestfailed", predicate=_is_accounts_google
                ) as failed:
                    result = tool.go_to_url(url)
                error = failed.value.failure
                assert error and ("ERR_FAILED" in error or "ABORTED" in error), error
                assert result.startswith(f"Error navigating to {url}"), result
            finally:
                tool.close()

        _in_own_thread(body, timeout=300)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
