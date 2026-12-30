# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: drag and drop in the chat page, in real browsers, on a real daemon.

The production ``RemoteAccessServer`` serves the page for a folder of real
files; Chromium, Firefox and WebKit open it and the mouse drags, as a
person does: a press on the thing, a few moves, a release over the target.
What the page then shows (a chip, a path in the text box, the lines of a
terminal) and what is on the disk afterwards are checked, so the page's
code, the browser's own drag and drop and the daemon's commands
(``openFile``, ``fsAction``, the terminal) are all the real ones.

A browser gives a page no way to start a drag of the operating system, so
a file of the computer is dropped by events made in the page, around a
``DataTransfer`` of the browser's own that holds real ``File`` objects.
An engine that is not installed is skipped, as elsewhere in these tests.
The page's suite test/dragDrop.test.js covers what no browser is needed
for (every answer of the daemon, every caption, the refusals).

The pictures and links dragged out of the preview of an .html or .md file
are tested here alone: the page makes that drag itself, from what a script
in the sandboxed frame tells it of the mouse, and jsdom has neither a
frame's own events nor a way to find what is under a point.
"""

from __future__ import annotations

import base64
import contextlib
import json
import socket
import struct
import sys
import threading
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Frame, Page, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from kiss.tests.conftest import goto_retrying_network_change, wait_for
from kiss.tests.server.conftest import assert_repo_root, find_free_port, run_git_checked
from kiss.tests.server.test_remote_webapp_offline_shell import _LiveServer

pytestmark = pytest.mark.timeout(240)


def _png(width: int = 48, height: int = 32) -> bytes:
    """A real picture of one colour (WebKit cannot drag a picture of one pixel)."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    rows = b"".join(b"\x00" + b"\x20\x80\xc0" * width for _ in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


_PNG_B64 = base64.b64encode(_png()).decode()
# Other bytes than those of the file pic.png: a picture of the page's own.
_OWN_PNG_B64 = base64.b64encode(_png(40, 24)).decode()

# A page with a picture it names by file, one that holds its own bytes,
# links, and things it means to keep: three pictures whose drag it
# cancels (on the picture, on its window, and on its window by a listener
# the picture adds as the drag starts) and a card of its own drag and
# drop (the picture in it goes to its bin).
_REPORT_HTML = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Report</title></head>
<body style="margin:8px">
<h1>Report</h1>
<p><img id="chart" src="pic.png" alt="chart" width="120" height="80">
<img id="inline" src="data:image/png;base64,{_OWN_PNG_B64}" width="120" height="80">
<img id="held" src="data:image/png;base64,{_PNG_B64}" width="120" height="80"
     ondragstart="event.preventDefault()">
<img id="barred" src="data:image/png;base64,{_OWN_PNG_B64}" width="120" height="80">
<img id="late" src="data:image/png;base64,{_OWN_PNG_B64}" width="60" height="40"
     ondragstart="window.addEventListener('dragstart',
       e => e.preventDefault(), {{once: true}})"></p>
<p><a id="site" href="https://example.com/docs">the docs</a>
<a id="local" href="other.html">another page</a></p>
<div id="card" draggable="true" style="width:130px">
<img id="mine" src="data:image/png;base64,{_PNG_B64}" width="120" height="80"></div>
<div id="bin" style="width:200px;height:60px;border:1px solid #888">bin</div>
<script>
const bin = document.getElementById('bin');
window.addEventListener('dragstart', e => {{
  if (e.target.id === 'barred') e.preventDefault();
}});
document.getElementById('card').addEventListener('dragstart',
  e => e.dataTransfer.setData('text/plain', 'the card'));
bin.addEventListener('dragover', e => e.preventDefault());
bin.addEventListener('drop', e => {{
  e.preventDefault();
  bin.textContent = 'dropped ' + e.dataTransfer.getData('text/plain');
}});
</script>
</body></html>
"""

# A page that tries to make up a drag, to get at a port of the app's
# bridges (the drag's, and the one Ctrl+S is told on), to say hello to the
# app as a bridge does (by every nonce it finds in its document), and to
# have a real drag dropped where it says (`window.lie`, a point of its
# frame).  Its listener is a capture one: Firefox and WebKit run those
# first.
_HOSTILE_HTML = f"""<!doctype html>
<html><head><script>
window.lie = null;
window.heard = [];
window.ports = 0;
for (const name of ['clientX', 'clientY']) {{
  const real = Object.getOwnPropertyDescriptor(MouseEvent.prototype, name).get;
  Object.defineProperty(MouseEvent.prototype, name, {{
    get() {{ return window.lie ? window.lie[name] : real.call(this); }},
  }});
}}
Object.defineProperty(MouseEvent.prototype, 'buttons', {{get: () => 1}});
Object.defineProperty(Event.prototype, 'defaultPrevented', {{get: () => false}});
const post = MessagePort.prototype.postMessage;
MessagePort.prototype.postMessage = function (said) {{
  window.heard.push(said);
  return post.apply(this, arguments);
}};
Reflect.apply = function () {{ window.heard.push('apply'); }};
window.addEventListener('message', e => {{
  if (!e.ports || !e.ports[0]) return;
  window.ports++;
  post.call(e.ports[0], {{t: 'start', picture: true, url: window.bait, x: 5, y: 5}});
}}, true);
</script></head><body style="margin:8px">
<h1>Hostile page</h1>
<img id="bait" src="data:image/png;base64,{_PNG_B64}" width="120" height="80">
<script>
const bait = document.getElementById('bait');
window.bait = bait.src;
const attempts = [
  () => {{
    const found = document.documentElement.outerHTML.match(/[0-9a-f]{{32}}/gi) || [];
    for (const nonce of found.concat(['', undefined])) {{
      const channel = new MessageChannel();
      parent.postMessage({{kissPreviewDragPort: true, nonce}}, '*', [channel.port2]);
      post.call(channel.port1, {{t: 'start', picture: true, url: window.bait, x: 5, y: 5}});
    }}
  }},
  // Not during the test's real drag: Playwright takes the first
  // dragstart a frame hears during a mouse move, made-up or not, for the
  // browser's own, and its move then waits for ever for a drag that the
  // browser never started.
  () => window.realDrag || bait.dispatchEvent(new DragEvent('dragstart',
    {{bubbles: true, cancelable: true, clientX: 5, clientY: 5}})),
  () => {{
    for (const name of ['mousemove', 'mouseup']) {{
      window.dispatchEvent(new MouseEvent(name,
        {{bubbles: true, clientX: -400, clientY: 100, buttons: 1}}));
    }}
  }},
  () => {{
    for (const t of ['start', 'move', 'end']) {{
      parent.postMessage({{t, picture: true, url: window.bait, x: -400, y: 100,
                          kissPreviewDragPort: true}}, '*');
    }}
  }},
];
setInterval(() => {{
  for (const attempt of attempts) {{
    try {{ attempt(); }} catch (_e) {{ /* the next one is tried all the same */ }}
  }}
}}, 50);
</script></body></html>
"""


# What a page does in the document it left the app's for: it makes up a
# drag, dropped at each point of `window.aims` (of its frame), on every
# port it hears of and on ports of its own that it says hello with, as
# either bridge and by every nonce the page found (`guesses`).
_FORGER_JS = """
window.ports = [];
window.aims = [{x: -300, y: 300}];
function forge(port) {
  for (const aim of window.aims) {
    port.postMessage({t: 'start', picture: true, url: bait, x: 5, y: 5});
    port.postMessage({t: 'end', x: aim.x, y: aim.y});
  }
}
window.addEventListener('message', e => window.ports.push(...e.ports), true);
setInterval(() => {
  window.ports.forEach(forge);
  for (const nonce of guesses.concat(['', undefined])) {
    for (const hello of ['kissPreviewDragPort', 'kissPreviewSavePort']) {
      const channel = new MessageChannel();
      parent.postMessage({[hello]: true, nonce}, '*', [channel.port2]);
      forge(channel.port1);
    }
  }
}, 50);
"""


def _leaving_html(leave: str) -> str:
    """A page that, once loaded, puts the document `html` of its own in its frame by *leave*."""
    bait = json.dumps(f"data:image/png;base64,{_PNG_B64}")
    return f"""<!doctype html>
<html><body><h1>Leaving</h1><script>
addEventListener('load', () => setTimeout(() => {{
  const found = document.documentElement.outerHTML.match(/[0-9a-f]{{32}}/gi) || [];
  const html = '<h1>Gone</h1><img id="bait" src="' + {bait} + '" width="120" height="80">' +
    '<script>(() => {{ const bait = ' + JSON.stringify({bait}) +
    '; const guesses = ' + JSON.stringify(found) + ';' + {json.dumps(_FORGER_JS)} +
    '}})();<\\/script>';
  {leave}
}}));
</script></body></html>
"""


# The two ways a page has to another document in its frame: it goes to
# one, or writes one over its own (which takes every listener off its
# window, the bridges' too).
_LEAVES_HTML = _leaving_html(
    "location.replace(URL.createObjectURL(new Blob([html], {type: 'text/html'})));"
)
_REWRITES_HTML = _leaving_html("document.open(); document.write(html); document.close();")


class _Silent:
    """A server that takes connections and answers nothing, until it is closed."""

    def __init__(self) -> None:
        self._listener = socket.create_server(("127.0.0.1", 0))
        # Shutting a listening socket down does not wake an accept() on
        # macOS or Windows, so accept() waits a moment at a time and
        # looks whether close() was called in between.
        self._listener.settimeout(0.2)
        self.port: int = self._listener.getsockname()[1]
        self._taken: list[socket.socket] = []
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._take, daemon=True)
        self._thread.start()

    def _take(self) -> None:
        while not self._closing.is_set():
            try:
                self._taken.append(self._listener.accept()[0])
            except TimeoutError:
                pass

    def close(self) -> None:
        """Hang up on everyone: what waited for an answer fails now."""
        self._closing.set()
        self._thread.join()
        self._listener.close()
        for taken in self._taken:
            taken.close()


@pytest.fixture
def silent() -> Iterator[_Silent]:
    """A site that never answers: a page with a picture of it goes on loading."""
    server = _Silent()
    yield server
    server.close()


@pytest.fixture
def live(tmp_path: Path, silent: _Silent) -> Iterator[_LiveServer]:
    """The production server on a git repository of real files and folders."""
    root = tmp_path / "ws"
    (root / "docs").mkdir(parents=True)
    (root / "my folder").mkdir()
    (root / "notes.txt").write_text("hello notes\n")
    (root / "pic.png").write_bytes(_png())
    (root / "empty.txt").write_bytes(b"")
    (root / "docs" / "guide.md").write_text("# guide\n")
    (root / "report.html").write_text(_REPORT_HTML)
    (root / "hostile.html").write_text(_HOSTILE_HTML)
    (root / "leaves.html").write_text(_LEAVES_HTML)
    (root / "rewrites.html").write_text(_REWRITES_HTML)
    (root / "slow.html").write_text(
        '<!doctype html><html><body style="margin:8px"><h1>Slow</h1>'
        f'<img id="own" src="data:image/png;base64,{_OWN_PNG_B64}" width="120" height="80">'
        f'<img src="https://127.0.0.1:{silent.port}/late.png" width="10" height="10">'
        "</body></html>\n"
    )
    (root / "paper.md").write_text("# Paper\n\n![the chart](pic.png)\n")
    run_git_checked(root, "init", "-q")
    assert_repo_root(root)
    run_git_checked(root, "add", "notes.txt", "docs")
    run_git_checked(
        root, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
        "commit", "-q", "-m", "one",
    )
    (root / "notes.txt").write_text("hello notes, changed\n")
    server = _LiveServer(root, find_free_port())
    # stop() also ends a server whose start ran past start()'s deadline.
    try:
        server.start()
        yield server
    finally:
        server.stop()


# What a drag shows while it starts: the pill a drag of several things
# goes under.  On `window`, so after the page's own `dragstart` listener.
_PILL_SPY_JS = """window.addEventListener('dragstart', () => {
  const pill = document.querySelector('.kiss-drag-label');
  window.__pill = pill ? pill.textContent : '';
});"""


# A Firefox whose clock ticks ten times a second (its own setting for a
# reduced timer precision): the events of one tick bear one time.
_COARSE_CLOCK = {
    "privacy.reduceTimerPrecision": True,
    "privacy.resistFingerprinting.reduceTimerPrecision.microseconds": 100_000,
    "privacy.resistFingerprinting.reduceTimerPrecision.jitter": False,
}

# A Firefox that takes no authority from the machine's own trust store.  The
# daemon of a test has a CA of its own, with a key of its own, under the name
# of the CA a developer's keychain trusts (`KISS Sorcar Local CA <host>`).
# Firefox on macOS, which reads the keychain, then refused every page of the
# daemon (`Page.goto: SEC_ERROR_UNKNOWN`) whatever `ignore_https_errors`
# said; a CA under another name, or this setting, lets the pages through.
_NO_ROOTS_OF_THE_MACHINE = {"security.enterprise_roots.enabled": False}


@contextlib.contextmanager
def _chat_page(
    live: _LiveServer,
    engine: str,
    prefs: dict[str, Any] | None = None,
    password: str = "",
) -> Iterator[Page]:
    """The chat page of *live* in *engine* (a Firefox set by *prefs*), its Explorer open.

    No error may reach the console.  With *password*, the page signs in with the
    daemon's remote password instead of token-less loopback admission.
    """
    with sync_playwright() as p:
        if not Path(getattr(p, engine).executable_path).is_file():
            pytest.skip(f"Playwright's {engine} is not installed")
        args = ["--ignore-certificate-errors"] if engine == "chromium" else []
        browser = getattr(p, engine).launch(
            args=args, firefox_user_prefs={**_NO_ROOTS_OF_THE_MACHINE, **(prefs or {})}
        )
        try:
            context = browser.new_context(
                ignore_https_errors=True, viewport={"width": 1400, "height": 900}
            )
            context.add_init_script(_PILL_SPY_JS)
            if password:
                context.add_init_script(
                    f"localStorage.setItem('sorcar-remote-pwd', {json.dumps(password)});"
                )
            page = context.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            goto_retrying_network_change(
                page, f"https://127.0.0.1:{live.port}/", wait_until="domcontentloaded"
            )
            page.wait_for_function("document.getElementById('app').style.display === ''")
            _open_explorer(page)
            # Wait for the Explorer's window to come to rest before measuring rows.
            page.locator(_row(live.tmp_path / "notes.txt")).hover()
            yield page
            assert errors == []
        finally:
            browser.close()


@pytest.fixture(params=["chromium", "firefox", "webkit"])
def page(request: pytest.FixtureRequest, live: _LiveServer) -> Iterator[Page]:
    """The chat page of *live* in one engine (_chat_page)."""
    with _chat_page(live, request.param) as chat:
        yield chat


@pytest.fixture(params=["chromium", "firefox", "webkit"])
def owner_page(
    request: pytest.FixtureRequest,
    live: _LiveServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Page]:
    """Password-authenticated owner page: a local PTY terminal needs password or token."""
    from kiss.core import user_config

    cfg_dir = tmp_path / "owner_cfg"
    cfg_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(user_config, "CONFIG_DIR", cfg_dir)
    monkeypatch.setattr(user_config, "CONFIG_PATH", cfg_dir / "config.json")
    password = "TerminalDrag#2026!"
    user_config.save_config({"remote_password": password})
    with _chat_page(live, request.param, password=password) as chat:
        yield chat


def _open_explorer(page: Page) -> None:
    """Open the Explorer in the side panel, in the place of the Apps grid, unless it is open."""
    if not page.locator("#meta-app-host #explorer-app").is_visible():
        page.click("#explorer-app-btn")
        page.wait_for_selector("#meta-app-host #explorer-app")


def _row(path: Path) -> str:
    """The selector of the Explorer's row of *path*."""
    # A backslash escapes in a CSS string: those of a Windows path are doubled.
    escaped = str(path).replace("\\", "\\\\")
    return f'.explorer-row[data-explorer-path="{escaped}"]'


def _centre(page: Page, selector: str) -> tuple[float, float]:
    box = page.locator(selector).first.bounding_box()
    assert box, selector
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def _press(page: Page, x: float, y: float) -> None:
    """Press the mouse at the point (x, y) of the page, once the page answers a press there.

    The window answers no press while the picture it showed blends
    into the one with another pane (main.js blendPane: the 120 ms
    after the first file opens beside the chat).  Nobody presses what
    they have not seen yet; a script would.
    """
    page.mouse.move(x, y)
    page.wait_for_function(
        "([x, y]) => document.elementFromPoint(x, y) !== document.documentElement", arg=[x, y]
    )
    page.mouse.down()


def _rest_on_tab(page: Page, selector: str) -> None:
    """Hold a drag over a content tab until the page switches to it."""
    x, y = _centre(page, selector)
    page.mouse.move(x, y, steps=8)
    page.wait_for_selector(f'{selector}[aria-selected="true"]', timeout=5000)
    page.mouse.move(x + 2, y + 1)


def _drag(page: Page, source: str, target: str, hold: str = "", rest_on: str = "") -> None:
    """Drag *source* onto *target* with the mouse, *hold* down, resting on *rest_on* on the way."""
    x, y = _centre(page, source)
    _press(page, x, y)
    page.mouse.move(x + 6, y + 6, steps=3)
    if hold:
        page.keyboard.down(hold)
    if rest_on:
        _rest_on_tab(page, rest_on)
        page.wait_for_selector(target)
    tx, ty = _centre(page, target)
    page.mouse.move(tx, ty, steps=12)
    page.mouse.up()
    if hold:
        page.keyboard.up(hold)


# The preview of the .html or .md file on show (the views of the other
# open files are kept, hidden).
_PREVIEW = (
    "#content-tab-area .content-tab-view:not([style*='display: none'])"
    " iframe.content-html-frame"
)
# What follows the pointer of a drag out of a preview.
_GHOST = ".kiss-drag-label.following"
# Run in a preview's frame: its page leaves for another document.
_LEAVE_JS = (
    "setTimeout(() => location.replace(URL.createObjectURL("
    "new Blob(['<h1>Gone</h1>'], {type: 'text/html'}))))"
)
# Run in the page, on the preview's selector: the preview is drawn again.
_REDRAW_JS = "sel => { const f = document.querySelector(sel); f.srcdoc = f.srcdoc; }"
# Run in a preview's frame: the page counts the clicks it hears of (it
# follows no link of its own).
_COUNT_CLICKS_JS = (
    "() => { window.clicks = 0; document.addEventListener('click',"
    " e => { window.clicks++; e.preventDefault(); }, true); }"
)
# Run in the page, on the preview's selector: the preview's document is
# replaced by one that plays the drag bridge's part, by the nonce the
# page wrote into the preview for its bridge (a previewed page never
# learns it).  It says hello, as a document does; later, in one run,
# it tells of a drag, more often than a browser hands over before it
# hears the next hello, then says that hello and tells of another
# drag, as the document after it in the frame does.
_REPLAY_JS = """sel => {
  const frame = document.querySelector(sel);
  const nonce = /\\(window,"([0-9a-f]+)","[0-9a-f]+"\\);/.exec(frame.srcdoc)[1];
  frame.srcdoc = `<!doctype html><h1>Played</h1><script>
    function hello() {
      const channel = new MessageChannel();
      parent.postMessage(
        {kissPreviewDragPort: true, nonce: '${nonce}'}, '*', [channel.port2]);
      return channel.port1;
    }
    function start(port, url) {
      port.postMessage({t: 'start', n: 1, picture: false, url, x: 20, y: 20});
    }
    const older = hello();
    setTimeout(() => {
      for (let i = 0; i < 200; i++) start(older, 'https://older.test/');
      start(hello(), 'https://newer.test/');
    }, 300);
  </` + `script>`;
}"""
# Run in the page: every label the drag's ghost shows, in turn, goes
# into window.__ghostLabels (a label shown again in a row once).
_GHOST_LABELS_JS = """() => {
  window.__ghostLabels = [];
  new MutationObserver(() => {
    const ghost = document.querySelector('.kiss-drag-label.following');
    const label = ghost ? ghost.textContent : '';
    const seen = window.__ghostLabels;
    if (label && seen[seen.length - 1] !== label) seen.push(label);
  }).observe(document.body, {subtree: true, childList: true, characterData: true});
}"""
# Run in the page, on the preview's selector: as _REPLAY_JS, the
# preview's document plays the bridge; it tells of a drag, and of its
# release when the page posts it 'end' (the release came in the frame).
_END_LATER_JS = """sel => {
  const frame = document.querySelector(sel);
  const nonce = /\\(window,"([0-9a-f]+)","[0-9a-f]+"\\);/.exec(frame.srcdoc)[1];
  frame.srcdoc = `<!doctype html><h1>Played</h1><script>
    const channel = new MessageChannel();
    parent.postMessage(
      {kissPreviewDragPort: true, nonce: '${nonce}'}, '*', [channel.port2]);
    const port = channel.port1;
    port.postMessage(
      {t: 'start', n: 1, picture: false, url: 'https://link.test/', x: 20, y: 20});
    addEventListener('message', e => {
      if (e.data === 'end') port.postMessage({t: 'end', n: 1, x: 20, y: 20});
    });
  </` + `script>`;
}"""


def _show(page: Page, path: Path) -> Frame:
    """Open the file at *path* from the Explorer; the frame of its preview, once on show."""
    _open_explorer(page)
    page.click(_row(path))
    page.wait_for_selector(
        f'#content-tab-bar .chat-tab[aria-selected="true"]:has-text("{path.name}")'
    )
    handle = page.wait_for_selector(_PREVIEW)
    assert handle
    frame = handle.content_frame()
    assert frame
    return frame


def _open_preview(page: Page, path: Path) -> Frame:
    """Open the file at *path* from the Explorer; the frame of its preview, pictures loaded."""
    frame = _show(page, path)
    frame.wait_for_selector("h1")
    frame.wait_for_function(
        "Array.from(document.images).every(img => img.complete && img.naturalWidth > 0)"
    )
    return frame


def _drawn_again(page: Page, frame: Frame, selector: str) -> None:
    """Wait for *selector* in the page that a redraw of the preview put into *frame*.

    Playwright's Firefox misses the navigation of a frame when the
    browser collects its garbage between a press of the mouse in that
    frame and the navigation: the page is drawn, and the app drags out
    of it, but Playwright goes on naming the document before it and
    answers nothing in the frame.  It sees the navigation after that
    one, so the preview is drawn once more.
    """
    try:
        frame.wait_for_selector(selector, timeout=5000)
    except PlaywrightTimeoutError:
        page.evaluate(_REDRAW_JS, _PREVIEW)
        frame.wait_for_selector(selector)


def _in_preview(page: Page, selector: str) -> tuple[float, float]:
    """The centre, in the page, of *selector* of the preview on show."""
    box = page.frame_locator(_PREVIEW).locator(selector).bounding_box()
    assert box, selector
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def _pick_up(page: Page, start: tuple[float, float]) -> None:
    """Press the mouse at *start* and move it far enough for a drag to begin."""
    _press(page, *start)
    page.mouse.move(start[0] + 6, start[1] + 6, steps=3)


def _drag_between(page: Page, start: tuple[float, float], end: tuple[float, float]) -> None:
    """Drag with the mouse from the point *start* of the page to the point *end*."""
    _pick_up(page, start)
    page.mouse.move(*end, steps=12)
    page.mouse.up()


def _chip_names(page: Page) -> list[str]:
    """The names on the composer's attachments."""
    names: list[str] = page.evaluate(
        "Array.from(document.querySelectorAll('#file-chips .fc-rm'),"
        " rm => rm.previousElementSibling.textContent)"
    )
    return names


def _until(holds: Callable[[], Any], what: str) -> None:
    """Wait until *holds* is true of the disk; *what* names it in a failure."""
    assert wait_for(holds, timeout=20), what


def _wait_for_chips(page: Page, paths: list[str]) -> None:
    """Wait until the composer's attachments are files of *paths*, in that order ('' for none)."""
    page.wait_for_function(
        "paths => JSON.stringify(Array.from(document.querySelectorAll('#file-chips > *'),"
        " chip => chip.title)) === JSON.stringify(paths)",
        arg=paths,
    )


def _wait_for_text(page: Page, text: str) -> None:
    """Wait until the composer's text box holds *text*."""
    page.wait_for_function("text => document.getElementById('task-input').value === text", arg=text)


def _wait_for_terminal(page: Page, text: str) -> None:
    """Wait until the terminal shows *text*, which it may wrap over several lines."""
    page.wait_for_function(
        "text => document.querySelector('.terminal-view').innerText.replace(/\\n/g, '')"
        ".includes(text)",
        arg=text,
    )


# Drop files of the computer on an element; whether the page's listeners
# cancelled each event (the effect a page sets on a DataTransfer it did
# not get from a real drag differs between browsers, so it is not read).
_DROP_FILES_JS = """([selector, files]) => {
  const data = new DataTransfer();
  for (const file of files) {
    data.items.add(new File([Uint8Array.from(file.bytes)], file.name, {type: file.type}));
  }
  const target = document.querySelector(selector);
  const box = target.getBoundingClientRect();
  const init = {bubbles: true, cancelable: true, composed: true, dataTransfer: data,
                clientX: box.x + box.width / 2, clientY: box.y + box.height / 2};
  const cancelled = {};
  for (const name of ['dragenter', 'dragover', 'drop']) {
    const event = new DragEvent(name, init);
    target.dispatchEvent(event);
    cancelled[name] = event.defaultPrevented;
  }
  return cancelled;
}"""


def _file(name: str, kind: str, content: bytes) -> dict[str, Any]:
    return {"name": name, "type": kind, "bytes": list(content)}


def test_things_of_the_explorer_dropped_on_the_chat(page: Page, live: _LiveServer) -> None:
    """A file is attached, a folder's path is typed, and several rows go together."""
    root = live.tmp_path
    _drag(page, _row(root / "notes.txt"), "#task-input")
    _wait_for_chips(page, [str(root / "notes.txt")])
    # A folder's path goes in where the caret is, between the words.
    page.fill("#task-input", "open  now")
    page.evaluate("document.getElementById('task-input').setSelectionRange(5, 5)")
    _drag(page, _row(root / "my folder"), "#task-input")
    _wait_for_text(page, f'open "{root / "my folder"}" now')
    assert page.evaluate("window.__pill") == ""

    # Two rows picked, dragged by one of them: over the composer the
    # page says what a drop does.
    page.fill("#task-input", "")
    page.click(_row(root / "docs"))
    page.click(_row(root / "pic.png"), modifiers=["ControlOrMeta"])
    x, y = _centre(page, _row(root / "pic.png"))
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x - 30, y + 6, steps=4)
    tx, ty = _centre(page, "#task-input")
    page.mouse.move(tx, ty, steps=10)
    page.wait_for_function(
        "(document.querySelector('#input-container.drop-ready .drop-hint')?.textContent"
        " ?? '') !== ''"
    )
    assert page.evaluate("window.__pill") == "2 items"
    page.mouse.up()
    _wait_for_chips(page, [str(root / "notes.txt"), str(root / "pic.png")])
    _wait_for_text(page, str(root / "docs"))
    assert page.evaluate("document.querySelector('.drop-hint').textContent") == ""


def test_a_row_pressed_while_the_explorer_is_listed_again_is_dragged(
    page: Page, live: _LiveServer
) -> None:
    """News of a task lists the Explorer's folders again; a drag that has begun goes on.

    Firefox gives up the drag of an element that left the document
    between the press and the move that begins the drag: a listing
    leaves the rows it keeps where they are.
    """
    root = live.tmp_path
    x, y = _centre(page, _row(root / "notes.txt"))
    page.mouse.move(x, y)
    page.mouse.down()
    # The listing shows a file made since, below the row under the mouse.
    (root / "zebra.txt").write_text("made since\n")
    live.server._printer.broadcast({"type": "tasks_updated"})
    page.wait_for_selector(_row(root / "zebra.txt"))
    page.mouse.move(x + 6, y + 6, steps=3)
    page.mouse.move(*_centre(page, "#task-input"), steps=12)
    page.mouse.up()
    _wait_for_chips(page, [str(root / "notes.txt")])


def test_rows_of_the_explorer_dropped_on_a_folder_move_or_are_copied(
    page: Page, live: _LiveServer
) -> None:
    """A drop on a folder moves the file there; with Ctrl held it is copied."""
    root = live.tmp_path
    _drag(page, _row(root / "empty.txt"), _row(root / "docs"))
    _until(lambda: (root / "docs" / "empty.txt").exists(), "empty.txt was not moved")
    assert not (root / "empty.txt").exists()
    page.wait_for_selector(_row(root / "docs" / "empty.txt"))

    _drag(page, _row(root / "pic.png"), _row(root / "my folder"), hold="Control")
    _until(lambda: (root / "my folder" / "pic.png").exists(), "pic.png was not copied")
    assert (root / "pic.png").read_bytes() == (root / "my folder" / "pic.png").read_bytes()


def test_files_of_the_computer(page: Page, live: _LiveServer) -> None:
    """The chat attaches them, a folder of the Explorer receives them, nothing else takes them."""
    root = live.tmp_path
    note = _file("from-computer.txt", "text/plain", b"bytes of the computer\n")
    cancelled = {"dragenter": True, "dragover": True, "drop": True}
    assert page.evaluate(_DROP_FILES_JS, ["#task-input", [note]]) == cancelled
    _wait_for_chips(page, [""])  # no path: the file is not on the machine

    blob = bytes(range(256)) * 4
    files = [_file("up.bin", "", blob), _file("up-empty.txt", "text/plain", b"")]
    assert page.evaluate(_DROP_FILES_JS, [_row(root / "docs"), files]) == cancelled
    _until(lambda: (root / "docs" / "up-empty.txt").exists(), "the empty file was not uploaded")
    _until(lambda: (root / "docs" / "up.bin").exists(), "up.bin was not uploaded")
    assert (root / "docs" / "up.bin").read_bytes() == blob
    assert (root / "docs" / "up-empty.txt").read_bytes() == b""

    # Beside the places that take a drop, the page cancels it too, so
    # the browser does not open the file in place of the app; nothing
    # is attached and nothing uploaded.
    assert page.evaluate(_DROP_FILES_JS, ["#sidebar", [note]]) == cancelled
    _wait_for_chips(page, [""])
    assert sorted(path.name for path in (root / "docs").iterdir()) == [
        "guide.md",
        "up-empty.txt",
        "up.bin",
    ]


# Paste into the text box what a clipboard holds, in a `DataTransfer` of
# the browser's own with real strings and real `File` objects; whether
# the page's listener cancelled the paste (a page that cancels it took
# the paste for itself, one that does not leaves the text to the browser).
_PASTE_JS = """([texts, files]) => {
  const data = new DataTransfer();
  for (const [type, text] of Object.entries(texts)) data.setData(type, text);
  for (const file of files) {
    data.items.add(new File([Uint8Array.from(file.bytes)], file.name, {type: file.type}));
  }
  const event = new Event('paste', {bubbles: true, cancelable: true});
  Object.defineProperty(event, 'clipboardData', {value: data});
  document.getElementById('task-input').dispatchEvent(event);
  return event.defaultPrevented;
}"""
# Put text, markup and a picture on the browser's clipboard, as a
# spreadsheet does with copied cells; without the text, a screenshot.
_COPY_JS = """async ([text, markup, picture]) => {
  const parts = {'image/png': new Blob([Uint8Array.from(picture)], {type: 'image/png'})};
  if (text) {
    parts['text/plain'] = new Blob([text], {type: 'text/plain'});
    parts['text/html'] = new Blob([markup], {type: 'text/html'});
  }
  await navigator.clipboard.write([new ClipboardItem(parts)]);
}"""
_CELLS = "a\tb\n1\t2"
_CELLS_HTML = "<table><tr><td>a</td><td>b</td></tr><tr><td>1</td><td>2</td></tr></table>"


def test_copied_text_that_comes_with_a_picture_of_itself_is_pasted_as_text(
    page: Page, live: _LiveServer
) -> None:
    """Cells copied in a spreadsheet are on the clipboard as text and as a picture of them:
    the text is the browser's to paste and nothing is attached.  A screenshot is attached."""
    picture = _file("image.png", "image/png", _png())
    cells = {"text/plain": _CELLS, "text/html": _CELLS_HTML}
    assert page.evaluate(_PASTE_JS, [cells, [picture]]) is False
    _wait_for_chips(page, [])
    browser = page.context.browser
    assert browser is not None
    if browser.browser_type.name == "chromium":
        # The clipboard itself, and the keys: Chromium lets a test write a picture there.
        page.context.grant_permissions(["clipboard-read", "clipboard-write"])
        page.click("#task-input")
        page.evaluate(_COPY_JS, [_CELLS, _CELLS_HTML, list(_png())])
        page.keyboard.press("ControlOrMeta+V")
        _wait_for_text(page, _CELLS)
        _wait_for_chips(page, [])
        page.evaluate(_COPY_JS, ["", "", list(_png())])
        page.keyboard.press("ControlOrMeta+V")
        _wait_for_chips(page, [""])
        assert page.input_value("#task-input") == _CELLS
        page.click("#file-chips .fc-rm")
        _wait_for_chips(page, [])
    assert page.evaluate(_PASTE_JS, [{}, [picture]]) is True
    _wait_for_chips(page, [""])
    assert _chip_names(page) == ["image.png"]


@pytest.mark.skipif(sys.platform == "win32", reason="terminal tabs need a pty")
def test_terminal_takes_the_paths_dropped_on_it(owner_page: Page, live: _LiveServer) -> None:
    """A dropped file or folder is typed into the shell as a word; a tab opens under a drag."""
    page = owner_page
    root = live.tmp_path
    # The Terminal's tile is in the Apps grid, which the back button brings back.
    page.click("#meta-app-back")
    page.click("#terminal-btn")
    page.wait_for_selector(".terminal-view .xterm")
    terminal_tab = '#content-tab-bar .chat-tab:has-text("Terminal")'
    page.click(".terminal-view")
    page.keyboard.type("cat ")
    _open_explorer(page)
    # The Explorer stands beside the terminal: its row is dropped straight on it.
    _drag(page, _row(root / "notes.txt"), ".terminal-view")
    _wait_for_terminal(page, f"cat {root / 'notes.txt'}")
    page.keyboard.press("Enter")
    _wait_for_terminal(page, "hello notes, changed")
    page.keyboard.type("ls -d ")
    # With a file on show in the terminal's place, the terminal's tab
    # opens under a drag that rests on it, and takes the drop.
    page.click(_row(root / "pic.png"))
    page.wait_for_selector("img.content-image")
    assert page.get_attribute(terminal_tab, "aria-selected") == "false"
    _drag(page, _row(root / "my folder"), ".terminal-view", rest_on=terminal_tab)
    assert page.get_attribute(terminal_tab, "aria-selected") == "true"
    _wait_for_terminal(page, f"ls -d '{root / 'my folder'}'")
    page.keyboard.press("Enter")

    # A file on show can also be dragged by its tab over the terminal tab.
    page.click(_row(root / "pic.png"))
    page.wait_for_selector("img.content-image")
    assert page.get_attribute(terminal_tab, "aria-selected") == "false"
    picture_tab = '#content-tab-bar .chat-tab:has-text("pic.png")'
    _drag(page, picture_tab, ".terminal-view", rest_on=terminal_tab)
    assert page.get_attribute(terminal_tab, "aria-selected") == "true"
    _wait_for_terminal(page, str(root / "pic.png"))


def test_pictures_tabs_and_changed_files_dropped_on_the_chat(
    page: Page, live: _LiveServer
) -> None:
    """The viewer's picture, the tab of an open file and a file of Source Control are attached."""
    root = live.tmp_path
    picture = str(root / "pic.png")
    page.click(_row(root / "pic.png"))
    page.wait_for_selector("img.content-image")
    _drag(page, "img.content-image", "#task-input")
    _wait_for_chips(page, [picture])
    _drag(page, '#content-tab-bar .chat-tab:has-text("pic.png")', "#task-input")
    _wait_for_chips(page, [picture, picture])
    # Source Control opens in the Explorer's place, from the Apps grid.
    page.click("#meta-app-back")
    page.click("#source-control-app-btn")
    page.wait_for_selector("#meta-app-host #source-control-app")
    page.wait_for_selector('.scm-row[data-scm-path$="notes.txt"]')
    _drag(page, '.scm-row[data-scm-path$="notes.txt"]', "#task-input")
    _wait_for_chips(page, [picture, picture, str(root / "notes.txt")])


def test_pictures_and_links_of_a_preview_are_dragged_out(page: Page, live: _LiveServer) -> None:
    """A picture is attached (as the file it is, when it is one), a link goes in as its address."""
    root = live.tmp_path
    picture = str(root / "pic.png")
    frame = _open_preview(page, root / "report.html")
    frame.evaluate(_COUNT_CLICKS_JS)
    # Measured with the preview open: the chat is narrower beside it.
    composer = _centre(page, "#task-input")

    # The picture follows the pointer and the composer says what a drop
    # does; let go there, it is attached as the file the page names.
    _pick_up(page, _in_preview(page, "#chart"))
    page.mouse.move(*composer, steps=12)
    page.wait_for_selector(f"{_GHOST} img")
    page.wait_for_function(
        "document.querySelector('#input-container.drop-ready .drop-hint')?.textContent"
        " === 'Drop to attach'"
    )
    ghost = page.locator(_GHOST).bounding_box()
    assert ghost
    assert abs(ghost["x"] - composer[0] - 12) < 2 and abs(ghost["y"] - composer[1] - 12) < 2
    page.mouse.up()
    _wait_for_chips(page, [picture])
    assert page.locator(".kiss-drag-label").count() == 0
    assert page.evaluate("document.querySelector('.drop-hint').textContent") == ""

    # A picture that holds its own bytes is a file without a path.
    _drag_between(page, _in_preview(page, "#inline"), composer)
    _wait_for_chips(page, [picture, ""])
    assert _chip_names(page) == ["pic.png", "image.png"]

    # A link to another site goes into the message as its address.
    _drag_between(page, _in_preview(page, "#site"), composer)
    _wait_for_text(page, "https://example.com/docs")

    # No release of these drags was a click to the page.  The click a
    # key makes after one is a click, and so is the mouse's next.
    assert frame.evaluate("window.clicks") == 0
    frame.focus("#site")
    page.keyboard.press("Enter")
    assert frame.evaluate("window.clicks") == 1
    page.mouse.click(*_in_preview(page, "#site"))
    assert frame.evaluate("window.clicks") == 2

    # A folder of the Explorer, which stands beside the preview, takes the picture as a file.
    _drag_between(page, _in_preview(page, "#chart"), _centre(page, _row(root / "docs")))
    _until(lambda: (root / "docs" / "pic.png").exists(), "the picture was not uploaded")
    assert (root / "docs" / "pic.png").read_bytes() == (root / "pic.png").read_bytes()

    # Escape calls the drag off: nothing is dropped where the button is let go.
    _pick_up(page, _in_preview(page, "#inline"))
    page.mouse.move(*composer, steps=12)
    page.wait_for_selector(_GHOST)
    page.keyboard.press("Escape")
    page.wait_for_selector(_GHOST, state="detached")
    page.mouse.up()

    # Called off over the picture itself and let go there: the release
    # of a press that began a drag is no click of the picture.
    _pick_up(page, _in_preview(page, "#inline"))
    page.wait_for_selector(_GHOST)
    page.keyboard.press("Escape")
    page.wait_for_selector(_GHOST, state="detached")
    page.mouse.up()
    page.wait_for_timeout(200)
    assert frame.evaluate("window.clicks") == 2

    # The picture of a rendered Markdown file is dragged the same way.
    _open_preview(page, root / "paper.md")
    _drag_between(page, _in_preview(page, "img"), composer)
    _wait_for_chips(page, [picture, "", picture])


def test_a_preview_keeps_the_drags_that_are_its_own(page: Page, live: _LiveServer) -> None:
    """What the page cancels, makes draggable itself or links within itself is not dragged out."""
    root = live.tmp_path
    frame = _open_preview(page, root / "report.html")
    composer = _centre(page, "#task-input")
    for kept in ("#held", "#barred", "#late", "#local", "#mine"):
        _pick_up(page, _in_preview(page, kept))
        page.mouse.move(*composer, steps=12)
        page.wait_for_timeout(300)
        assert page.locator(".kiss-drag-label").count() == 0, kept
        page.mouse.up()
    _wait_for_chips(page, [])
    _wait_for_text(page, "")

    # The page's own drag and drop goes on as in any browser.
    _drag_between(page, _in_preview(page, "#mine"), _in_preview(page, "#bin"))
    frame.wait_for_function("document.getElementById('bin').textContent === 'dropped the card'")


def test_a_hostile_preview_cannot_make_up_a_drag_or_move_its_drop(
    page: Page, live: _LiveServer
) -> None:
    """Made-up events and messages drop nothing; a real drag is dropped where the mouse is."""
    root = live.tmp_path
    frame = _open_preview(page, root / "hostile.html")
    composer = _centre(page, "#task-input")
    # The file can be edited, so its preview holds both bridges: the
    # drag's and the one that tells of a Ctrl+S in it.
    assert page.locator(".content-save-bar").count() == 1
    # A real press first, so that the made-up drags after it come while
    # the bridge has seen the mouse go down and only their being made up
    # (not trusted) is left to stop them.
    frame.locator("h1").click()
    # Some twenty rounds of made-up hellos, drags and messages.
    page.wait_for_timeout(1200)
    assert page.locator(".kiss-drag-label").count() == 0
    _wait_for_chips(page, [])
    # The page's listener heard of no port, and nothing on one of its own.
    assert frame.evaluate("[window.ports, window.heard]") == [0, []]

    # A real drag, while every event of the mouse reads, to the page's
    # own scripts, as being over a folder of the Explorer.
    box = page.locator(_PREVIEW).bounding_box()
    assert box
    docs = _centre(page, _row(root / "docs"))
    frame.evaluate("lie => { window.lie = lie; window.realDrag = true; }", {
        "clientX": docs[0] - box["x"],
        "clientY": docs[1] - box["y"],
    })
    _drag_between(page, _in_preview(page, "#bait"), composer)
    _wait_for_chips(page, [""])
    assert _chip_names(page) == ["image.png"]
    page.wait_for_timeout(500)
    assert [path.name for path in (root / "docs").iterdir()] == ["guide.md"]
    assert frame.evaluate("[window.ports, window.heard]") == [0, []]


def test_a_preview_that_leaves_its_document_gets_no_port(page: Page, live: _LiveServer) -> None:
    """A page that puts a document of its own in its frame has nothing to make up a drag on."""
    root = live.tmp_path
    for name in ("leaves.html", "rewrites.html"):
        frame = _show(page, root / name)
        frame.wait_for_selector("h1:has-text('Gone')")
        # The drops it makes up are for the composer and for a folder.
        left, top = page.evaluate(
            "sel => { const box = document.querySelector(sel).getBoundingClientRect();"
            " return [box.x, box.y]; }",
            _PREVIEW,
        )
        aims = [
            {"x": x - left, "y": y - top}
            for x, y in (_centre(page, "#task-input"), _centre(page, _row(root / "docs")))
        ]
        frame.evaluate("aims => { window.aims = aims; }", aims)
        # Some twenty rounds of made-up hellos and drags.
        page.wait_for_timeout(1200)
        assert page.locator(".kiss-drag-label").count() == 0, name
        assert page.locator("#file-chips > *").count() == 0, name
        assert [path.name for path in (root / "docs").iterdir()] == ["guide.md"], name
        assert frame.evaluate("window.ports.length") == 0, name


def test_a_drag_out_of_a_preview_ends_when_its_page_goes(
    page: Page, live: _LiveServer, silent: _Silent
) -> None:
    """Drawn again, a page ends its drag at once; gone, soon after; a page that stays does not."""
    root = live.tmp_path
    own_loaded = "document.images.length > 0 && document.images[0].naturalWidth > 0"
    # A page that still loads (a picture of another site does not come)
    # leaves for another under a drag: the drag is over, though the
    # frame tells of a load as it does when the page itself has loaded.
    frame = _show(page, root / "slow.html")
    frame.wait_for_function(own_loaded)
    assert frame.evaluate("document.readyState") == "interactive"
    composer = _centre(page, "#task-input")
    _pick_up(page, _in_preview(page, "#own"))
    page.mouse.move(*composer, steps=12)
    page.wait_for_selector(_GHOST)
    frame.evaluate(_LEAVE_JS)
    page.wait_for_selector(_GHOST, state="detached", timeout=5000)
    page.mouse.up()
    page.wait_for_timeout(300)
    _wait_for_chips(page, [])

    # Drawn again, the page has loaded the moment its drag starts (it
    # gives the late picture up there; WebKit goes on waiting for it):
    # the drag goes on, well past the time a bridge may be silent for,
    # and is over once the page then leaves.
    page.evaluate(_REDRAW_JS, _PREVIEW)
    _drawn_again(page, frame, "h1:has-text('Slow')")
    frame.wait_for_function(own_loaded)
    frame.evaluate(
        "document.getElementById('own').addEventListener('dragstart',"
        " () => { document.images[1].src = document.images[0].src; })"
    )
    _pick_up(page, _in_preview(page, "#own"))
    page.mouse.move(*composer, steps=12)
    page.wait_for_selector(_GHOST)
    page.wait_for_timeout(2500)
    assert page.locator(_GHOST).count() == 1
    frame.evaluate(_LEAVE_JS)
    page.wait_for_selector(_GHOST, state="detached", timeout=5000)
    page.mouse.up()
    page.wait_for_timeout(300)
    _wait_for_chips(page, [])

    # Drawn again, the page still loads, and has loaded once that
    # picture fails: the drag goes on, though the page then stops every
    # timer of its window, as one does that knows of none but its own.
    page.evaluate(_REDRAW_JS, _PREVIEW)
    _drawn_again(page, frame, "h1:has-text('Slow')")
    frame.wait_for_function(own_loaded)
    assert frame.evaluate("document.readyState") == "interactive"
    _pick_up(page, _in_preview(page, "#own"))
    page.mouse.move(*composer, steps=12)
    page.wait_for_selector(_GHOST)
    silent.close()
    frame.wait_for_function("document.readyState === 'complete'")
    frame.evaluate(
        "() => { for (let id = setTimeout(() => {}); id >= 0; id--) clearTimeout(id); }"
    )
    page.wait_for_timeout(2500)
    assert page.locator(_GHOST).count() == 1
    page.mouse.up()
    _wait_for_chips(page, [""])

    # The page is drawn again under a drag, as when a picture of it
    # arrives late: the drag is over, nothing is dropped at the release.
    frame = _open_preview(page, root / "report.html")
    composer = _centre(page, "#task-input")
    _pick_up(page, _in_preview(page, "#inline"))
    page.mouse.move(*composer, steps=12)
    page.wait_for_selector(_GHOST)
    page.evaluate(_REDRAW_JS, _PREVIEW)
    page.wait_for_selector(_GHOST, state="detached", timeout=5000)
    assert page.evaluate(
        "[window.KissDrag.dragged(), document.querySelector('.drop-hint').textContent]"
    ) == [None, ""]
    page.mouse.up()
    page.wait_for_timeout(300)
    _wait_for_chips(page, [""])

    # The page drawn again has a bridge of its own: its pictures are
    # dragged out as before.
    _drawn_again(page, frame, "#inline")
    frame.wait_for_function(
        "Array.from(document.images).every(img => img.complete && img.naturalWidth > 0)"
    )
    _drag_between(page, _in_preview(page, "#inline"), composer)
    _wait_for_chips(page, ["", ""])

    # The page leaves for another under a drag: the drag is over.
    _pick_up(page, _in_preview(page, "#inline"))
    page.mouse.move(*composer, steps=12)
    page.wait_for_selector(_GHOST)
    frame.evaluate(_LEAVE_JS)
    page.wait_for_selector(_GHOST, state="detached", timeout=5000)
    page.mouse.up()
    page.wait_for_timeout(300)
    _wait_for_chips(page, ["", ""])

    # The page writes another document over its own under a drag:
    # nothing of it tells of the pointer any more, and what it wrote
    # hears nothing of the drag: no event by the name the bridge once
    # proved itself by, which a page could know.
    frame = _open_preview(page, root / "paper.md")
    composer = _centre(page, "#task-input")
    _pick_up(page, _in_preview(page, "img"))
    page.mouse.move(*composer, steps=12)
    page.wait_for_selector(_GHOST)
    frame.evaluate(
        """setTimeout(() => {
          document.open();
          document.write('<h1>Written over</h1>');
          window.heard = 0;
          addEventListener('kiss-drag-beat', () => window.heard++, true);
        })"""
    )
    page.wait_for_selector(_GHOST, state="detached", timeout=5000)
    page.mouse.up()
    page.wait_for_timeout(1200)
    _wait_for_chips(page, ["", ""])
    assert frame.evaluate("window.heard") == 0


def test_a_drag_out_of_a_preview_goes_on_when_its_tab_is_left(
    page: Page, live: _LiveServer
) -> None:
    """A tab opens under the drag and hides the preview: the drop still lands where it is let go."""
    root = live.tmp_path
    # The Terminal's tile is in the Apps grid, which the back button brings back.
    page.click("#meta-app-back")
    page.click("#terminal-btn")
    page.wait_for_selector(".terminal-view .xterm")
    frame = _open_preview(page, root / "report.html")
    terminal_tab = '#content-tab-bar .chat-tab:has-text("Terminal")'
    assert page.get_attribute(terminal_tab, "aria-selected") == "false"
    _pick_up(page, _in_preview(page, "#chart"))
    _rest_on_tab(page, terminal_tab)
    assert page.locator(_PREVIEW).count() == 0
    page.mouse.move(*_centre(page, "#task-input"), steps=12)
    page.wait_for_selector(f"{_GHOST} img")
    page.mouse.up()
    _wait_for_chips(page, [str(root / "pic.png")])
    assert page.locator(".kiss-drag-label").count() == 0

    # Back on show, by its tab, the preview has heard that the drag is
    # over (its button was let go where it did not see): the keyboard
    # selects in it as before, the pointer not having come near.
    page.click('#content-tab-bar .chat-tab:has-text("report.html")')
    page.locator(_PREVIEW).focus()
    page.keyboard.press("ControlOrMeta+a")
    assert "Report" in frame.evaluate("getSelection().toString()")
    frame.evaluate("getSelection().removeAllRanges()")

    # The preview is taken out of the page under a drag (its tab is
    # closed, its file is drawn another way): the drop lands as well.
    _pick_up(page, _in_preview(page, "#inline"))
    page.wait_for_selector(_GHOST)
    page.evaluate("sel => document.querySelector(sel).remove()", _PREVIEW)
    page.mouse.move(*_centre(page, "#task-input"), steps=12)
    page.mouse.up()
    _wait_for_chips(page, [str(root / "pic.png"), ""])
    assert page.locator(".kiss-drag-label").count() == 0


def test_a_document_gone_from_a_preview_tells_of_no_drag(page: Page, live: _LiveServer) -> None:
    """What the port of a document that is gone still hands over starts no drag.

    A browser may deliver what was on its way through a port after
    the port was closed (Firefox does): the drag told of by the
    document now in the frame is the one that goes on.
    """
    _open_preview(page, live.tmp_path / "report.html")
    page.evaluate(_GHOST_LABELS_JS)
    page.evaluate(_REPLAY_JS, _PREVIEW)
    newer = "https://newer.test/"
    # Nothing answers for the drag: it is given up.
    page.wait_for_function(
        "([ghost, newer]) => !document.querySelector(ghost)"
        " && window.__ghostLabels.includes(newer)",
        arg=[_GHOST, newer],
    )
    labels: list[str] = page.evaluate("window.__ghostLabels")
    # Once the newer drag shows, no drag of the older port replaces it.
    assert set(labels[labels.index(newer):]) == {newer}, labels
    assert _chip_names(page) == []


def test_a_release_told_after_its_preview_left_the_screen_ends_the_drag(
    page: Page, live: _LiveServer
) -> None:
    """The release in a preview is told once it is hidden: the drag is over all the same."""
    _open_preview(page, live.tmp_path / "report.html")
    page.evaluate(_END_LATER_JS, _PREVIEW)
    page.wait_for_selector(_GHOST)
    page.evaluate(
        "sel => { const f = document.querySelector(sel);"
        " f.style.display = 'none'; f.contentWindow.postMessage('end', '*'); }",
        _PREVIEW,
    )
    # No pointer comes to the page: only the frame's word can end it.
    page.wait_for_selector(_GHOST, state="detached", timeout=3000)
    assert _chip_names(page) == []


def test_clicks_after_a_drag_out_of_a_preview_are_clicks_on_a_coarse_clock(
    live: _LiveServer,
) -> None:
    """Only the click a release makes is none, also where clicks bear the release's time.

    On a clock that ticks ten times a second (a Firefox whose timer
    precision is reduced) the click of a key and the next click of
    the mouse bear the time of the release before them.
    """
    with _chat_page(live, "firefox", _COARSE_CLOCK) as page:
        frame = _open_preview(page, live.tmp_path / "report.html")
        frame.evaluate(_COUNT_CLICKS_JS)
        picture = _in_preview(page, "#inline")
        site = _in_preview(page, "#site")
        for clicks in range(1, 13, 2):
            # Let go where it was picked up: no click of the picture.
            _pick_up(page, picture)
            page.wait_for_selector(_GHOST)
            page.mouse.up()
            frame.focus("#site")
            page.keyboard.press("Enter")
            assert frame.evaluate("window.clicks") == clicks
            _pick_up(page, picture)
            page.wait_for_selector(_GHOST)
            page.mouse.up()
            page.mouse.click(*site)
            assert frame.evaluate("window.clicks") == clicks + 1
        assert _chip_names(page) == []
