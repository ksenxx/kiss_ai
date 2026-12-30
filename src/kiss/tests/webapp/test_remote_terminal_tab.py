# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the remote webapp's terminal tab, in a real browser.

The Apps tab of the task-info panel has a "Terminal" tile (remote
webapp only).  It opens a content tab holding an xterm.js terminal
(``media/terminalTab.js``) whose shell runs on the daemon's machine
(``kiss/server/terminal_tab.py``): typed commands run in the chat's
work dir, the pty follows the terminal's size, a second terminal gets
its own tab and shell, closing the tab hangs the shell up, an exited
shell can be restarted with Enter, a dropped WebSocket re-attaches the
same shell, and a theme switch recolours the terminal.

Driven against the production ``RemoteAccessServer`` + daemon of
``ExplorerHarness`` with headless Chromium; xterm.js is downloaded from
jsDelivr as in production.  The daemon has a remote password and the
pages sign in with it: a page the daemon admits with no credential is
refused a shell (``ServerApi.terminal_open``).  The shell is the dotfile-free bash of
``tests/server/test_terminal_tab_service.py`` (``hermetic_shell``), so
the ``pwd`` and ``$``-prompt assertions do not depend on the
developer's own shell and rc files.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import threading
import time
from collections.abc import Iterator

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

from kiss.core.user_config import save_config
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.server.test_explorer_scm_commands import ExplorerHarness
from kiss.tests.server.test_terminal_tab_service import hermetic_shell, session_count
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_workspace_sections import _set_work_dir, _show_view

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="terminal tabs need a pty",
)


@pytest.fixture(scope="module", autouse=True)
def bash_without_dotfiles(tmp_path_factory: pytest.TempPathFactory):
    """Every shell the in-process daemon spawns is a dotfile-free bash
    with a home and history of its own (also imported, for its terminal
    tiles, by ``test_sidebar_footer_strip.py``)."""
    if sys.platform == "win32":  # no pty, no POSIX wrapper
        yield
        return
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SHELL", str(hermetic_shell(tmp_path_factory.mktemp("shell"))))
        yield

_PASSWORD = "terminal-tab-tests"
_XTERM = ".terminal-tab-view .xterm"
_SCREEN_TEXT = (
    "Array.from(document.querySelectorAll('.terminal-tab-view'))"
    ".map(v => v.style.display === 'none' ? '' : v.innerText).join('')"
)


@pytest.fixture(scope="module")
def browser():
    """One shared headless Chromium for every test in this module."""
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, args=["--ignore-certificate-errors"])
        yield b
        b.close()


@pytest.fixture(scope="module")
def harness() -> Iterator[ExplorerHarness]:
    """One shared real server + git repo, whose daemon has a remote password.

    The harness's ``config.json`` is its own and is discarded with it.
    """
    h = ExplorerHarness()
    try:
        save_config({"remote_password": _PASSWORD})
        yield h
    finally:
        h.stop()


@pytest.fixture(autouse=True)
def no_leftover_shells(harness: ExplorerHarness):
    """A closed page keeps its shells for the grace period; hang them
    up before and after every test so each starts from zero shells and
    none outlives the module.

    Tab by tab, not with ``shutdown``: a service shut down starts no
    more shells, and the tests share the module's daemon.
    """
    _hang_up_all(harness)
    yield
    _hang_up_all(harness)


def _hang_up_all(harness: ExplorerHarness) -> None:
    terminals = harness.server._agent_server.terminals
    with terminals._lock:
        leftover = list(terminals._sessions)
    for tab_id in leftover:
        terminals.close(tab_id)
    deadline = time.monotonic() + 5.0
    while session_count(terminals) and time.monotonic() < deadline:
        time.sleep(0.05)


def _open_page(browser, harness: ExplorerHarness, password: str = ""):
    """Open the daemon's page in a context of its own.

    With *password* the page signs in with it, as a browser that kept
    the daemon's remote password does (``transport.js``).
    """
    context = browser.new_context(
        ignore_https_errors=True, viewport={"width": 1300, "height": 800},
    )
    try:
        if password:
            context.add_init_script(
                f"localStorage.setItem('sorcar-remote-pwd', {json.dumps(password)})",
            )
        page = context.new_page()
        for attempt in range(3):
            goto_retrying_network_change(page, harness.base_url + "/")
            try:
                page.wait_for_selector("#task-input", state="visible", timeout=30000)
                break
            except PlaywrightTimeoutError:
                if attempt == 2:
                    raise
        page.wait_for_function(
            "document.getElementById('meta-workdir').textContent.length > 1",
            timeout=30000,
        )
        _dismiss_toasts(page)
    except BaseException:
        # The caller gets no context to close: a live page left on the
        # module's browser would keep acting on the shared daemon.
        context.close()
        raise
    return context, page


def _open_terminal(page) -> None:
    """Open a terminal with the Terminal tile of the task-info panel and
    wait for its prompt.  The tile's tab, Apps, is brought on show
    before the press: a fresh profile has the tab's section folded.

    xterm.js is downloaded from jsDelivr when the first terminal opens
    (15 s budget in ``terminalTab.js``); when that download fails the
    tab shows ``.terminal-load-error`` instead of a terminal (full-suite
    run of 2026-10-11, with twenty Chromiums fetching from the CDN at
    once).  Such a tab is closed and the terminal opened again, three
    attempts in all.
    """
    before = page.locator(_XTERM).count()
    for attempt in range(3):
        _show_view(page, "launcher")
        page.click("#terminal-btn")
        page.wait_for_function(
            f"document.querySelectorAll('{_XTERM}').length === {before + 1}"
            " || !!document.querySelector('.terminal-load-error')",
            timeout=60000,
        )
        if page.locator(_XTERM).count() == before + 1:
            break
        load_error = page.locator(".terminal-load-error").first.inner_text()
        assert attempt < 2, f"xterm.js failed to download three times: {load_error}"
        _close_active_tab(page)
        page.wait_for_selector(".terminal-load-error", state="detached")
    # The shell's first prompt proves the pty round trip works.
    page.wait_for_function(f"({_SCREEN_TEXT}).includes('$')", timeout=30000)


def _screen(page) -> str:
    return str(page.evaluate(_SCREEN_TEXT))


def _wait_for_output(page, needle: str, timeout: int = 20000) -> str:
    page.wait_for_function(
        "needle => (" + _SCREEN_TEXT + ").includes(needle)",
        arg=needle, timeout=timeout,
    )
    return _screen(page)


def _wait_for_match(page, pattern: str) -> str:
    """Wait until the screen matches the regex *pattern* and return its
    first group (a ``$$`` expansion, which the pty's echo of the typed
    command never contains)."""
    page.wait_for_function(
        "p => new RegExp(p).test(" + _SCREEN_TEXT + ")", arg=pattern, timeout=20000,
    )
    match = re.search(pattern, _screen(page))
    assert match is not None
    return match.group(1)


def _unwrapped(text: str) -> str:
    """*text* without line breaks: a path longer than the pane's columns
    (a macOS ``/private/var/folders/...`` temp dir in a 60-column pane)
    shows as two xterm rows."""
    return text.replace("\n", "")


def _wait_for_sizes(page, count: int) -> None:
    """Wait until the screen shows *count* ``rows cols`` lines (``stty size`` answers)."""
    page.wait_for_function(
        "n => ((" + _SCREEN_TEXT + ").match(/^\\d+ \\d+$/gm) || []).length >= n",
        arg=count, timeout=20000,
    )


def _sessions(harness: ExplorerHarness) -> int:
    return session_count(harness.server._agent_server.terminals)


def _wait_sessions(harness: ExplorerHarness, want: int, timeout: float = 15) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _sessions(harness) == want:
            return
        time.sleep(0.05)
    raise AssertionError(f"expected {want} shells, found {_sessions(harness)}")


def _close_active_tab(page) -> None:
    """Close the content pane's shown tab (the desktop page is the split
    layout: terminal tabs live on ``#content-tab-list``)."""
    page.click("#content-tab-list .active .chat-tab-close")


def _go_offline(context, page, harness: ExplorerHarness) -> None:
    """Take the page's network down and have the daemon close its socket;
    return once the page shows the reconnect banner (it heard of the
    drop).  Offline first, so the reconnect cannot land before whatever
    the test types while the page is down.

    The daemon's loop is held from before the page goes offline until
    the Close frame is written, so the daemon sends the page nothing in
    between.  Chromium's emulated offline holds back a data frame that
    arrives on an open WebSocket, and every frame behind it: a frame
    the daemon sent after the page went offline (the ``appsStatus``
    answer to the page's start-up request, which a background task
    takes seconds to build; the shell's next prompt; a heartbeat) kept
    the Close frame from the page for as long as it was offline, and
    the banner never showed (full-suite run of 2026-12-22)."""
    server = harness.server
    held = threading.Event()
    offline = threading.Event()

    async def _drop() -> None:
        held.set()
        offline.wait()  # blocks the daemon's loop, on purpose
        for ws in list(server._printer._remote_clients):
            await ws.close()

    dropped = asyncio.run_coroutine_threadsafe(_drop(), harness.loop)
    try:
        assert held.wait(60), "the daemon's loop did not run the drop"
        context.set_offline(True)
    finally:
        offline.set()
    dropped.result(60)
    page.wait_for_function(
        "document.getElementById('kiss-server-loading')"
        ".classList.contains('kiss-server-loading--banner')",
        timeout=20000,
    )


def test_terminal_tile_opens_a_shell_in_the_work_dir(browser, harness):
    """The Terminal tile of the Apps tab opens a tab titled "Terminal"
    whose shell runs in the chat's work dir and whose pty is sized by
    xterm's fit."""
    context, page = _open_page(browser, harness, _PASSWORD)
    try:
        _open_terminal(page)
        tab = page.locator("#content-tab-list .active")
        assert tab.inner_text().startswith(">_")
        assert "Terminal" in tab.inner_text()
        page.keyboard.type("echo marker-$((40+2)); pwd; stty size\n")
        _wait_for_output(page, "marker-42")
        # The marker lands before pwd and stty answer: wait for the
        # ``rows cols`` line too before reading the screen.
        _wait_for_sizes(page, 1)
        text = _screen(page)
        assert str(harness.work_dir) in _unwrapped(text)
        size = re.search(r"(?m)^(\d+) (\d+)$", text)
        assert size is not None
        rows, cols = (int(x) for x in size.groups())
        assert rows > 10 and cols > 40
        # Split layout: the chat and composer stay visible beside the
        # terminal pane; the stacked page's content-tab-open mode is
        # never entered.
        assert page.locator("#output").is_visible()
        assert page.locator("#task-input").is_visible()
        assert page.locator(".terminal-tab-view").first.is_visible()
        assert not page.evaluate("document.body.classList.contains('content-tab-open')")
        assert page.evaluate("window._testApi.getActiveTabId()") == page.evaluate(
            "window._testApi.openTabs().find(t => !t.isContentTab).id"
        )
        assert _sessions(harness) == 1
        _close_active_tab(page)
        _wait_sessions(harness, 0)
        assert page.locator(_XTERM).count() == 0
    finally:
        context.close()


def test_shell_starts_in_the_workspace_the_page_browses(browser, harness):
    """After the chat header's working directory drop-down points the
    page at another folder, a new terminal starts there (and the daemon's own folder is
    restored afterwards for the module's other tests).  The folder is
    one inside the daemon's: a page that signed in with the password
    narrows its folder within the daemon's workspace and is kept in it
    (``_cmd_work_dir``)."""
    folder = harness.work_dir / "dir"
    context, page = _open_page(browser, harness, _PASSWORD)
    # The restore covers the pick itself: the daemon may have persisted
    # it before one of _set_work_dir's own waits fails.
    try:
        _set_work_dir(page, str(folder))
        _open_terminal(page)
        page.keyboard.type("pwd; echo marker-$((40+2))\n")
        text = _unwrapped(_wait_for_output(page, "marker-42"))
        # What ``pwd`` printed ends at the marker: the folder, not the daemon's above it.
        assert re.search(re.escape(str(folder)) + r"\s*marker-42", text), text
        _close_active_tab(page)
        _wait_sessions(harness, 0)
    finally:
        _restore_work_dir(browser, harness, context, page)


def _restore_work_dir(browser, harness: ExplorerHarness, context, page) -> None:
    """Give the chat back the harness's work dir and close *context*.

    The pick lives in the daemon's tab registry, so closing the context
    does not undo it.  When *page* can no longer make the pick (a
    timeout, a lost page), a fresh page, which adopts the same chat,
    makes it instead."""
    try:
        _set_work_dir(page, str(harness.work_dir))
        restored = True
    except Exception:  # the page is unusable: retry on a fresh one below
        restored = False
    finally:
        context.close()
    if restored:
        return
    context, page = _open_page(browser, harness, _PASSWORD)
    try:
        _set_work_dir(page, str(harness.work_dir))
    finally:
        context.close()


def test_resizing_the_window_resizes_the_pty(browser, harness):
    context, page = _open_page(browser, harness, _PASSWORD)
    try:
        _open_terminal(page)
        page.keyboard.type("stty size\n")
        _wait_for_sizes(page, 1)
        rows, cols = (
            int(x) for x in re.findall(r"(?m)^(\d+) (\d+)$", _screen(page))[-1]
        )
        page.set_viewport_size({"width": 900, "height": 500})
        # The resize reaches the pty asynchronously (ResizeObserver,
        # debounced fit, WebSocket frame): the shell polls its size until
        # its rows and its columns have both changed (20 s of sleeps at
        # most, more on a loaded machine)
        # and then prints it behind a marker (the first answer may have
        # scrolled out of the smaller screen); the wait outlasts that loop
        # so a slow resize fails on the size check, not on a wait racing it.
        # Both, because the pty may get a size in between: the page lays
        # its panes out in its ``resize`` handler, and a fit that runs
        # after the browser took the new size and before that event (the
        # debounced fit of the terminal's first layout, 100 ms after its
        # start) sees the new height with the panes' old widths.
        page.keyboard.type(
            'for i in $(seq 200); do set -- $(stty size);'
            f' [ "$1" != "{rows}" ] && [ "$2" != "{cols}" ] && break;'
            ' sleep 0.1; done; echo "pty-size=$(stty size)"\n'
        )
        pattern = r"pty-size=(\d+) (\d+)"
        try:
            page.wait_for_function(
                "p => new RegExp(p).test(" + _SCREEN_TEXT + ")",
                arg=pattern, timeout=60000,
            )
        except PlaywrightTimeoutError as exc:
            raise AssertionError(f"no resized size on screen:\n{_screen(page)}") from exc
        match = re.search(pattern, _screen(page))
        assert match is not None
        rows2, cols2 = int(match.group(1)), int(match.group(2))
        assert rows2 < rows and cols2 < cols, (rows, cols, rows2, cols2)
        _close_active_tab(page)
        _wait_sessions(harness, 0)
    finally:
        context.close()


# The shown tab's "Loading the terminal..." line is drawn and its fade
# in has ended.
_LINE_SETTLED_JS = """(() => {
  const line = document.querySelector('.terminal-loading');
  return line && line.offsetWidth && !line.parentElement.getAnimations().length;
})()"""

# Start recording, as ``window.gaveWay``, what that line does in the
# task that puts the terminal, or the note that it could not load, into
# its surface: whether it is on its way out, whether a fade runs on it,
# how far its box is from where it stood, and the top of what came.
_WATCH_LINE_LEAVE_JS = """() => {
  const line = document.querySelector('.terminal-loading');
  const stood = line.getBoundingClientRect();
  new MutationObserver(() => {
    const came = document.querySelector('.terminal-surface > :is(.xterm, .terminal-load-error)');
    if (!came || window.gaveWay) return;
    const box = line.getBoundingClientRect();
    window.gaveWay = [
      'leaving' in line.dataset, line.getAnimations().length > 0,
      [box.x - stood.x, box.y - stood.y, box.width - stood.width, box.height - stood.height],
      came.getBoundingClientRect().top,
    ];
  }).observe(document, {childList: true, subtree: true});
}"""


def test_a_slow_xterm_download_says_that_the_terminal_is_loading(browser, harness):
    """While xterm.js downloads, the tab is not an empty box: once the
    download has taken 300 ms it says "Loading the terminal..." as a
    note of the page.  When the terminal is there the line fades out
    where it stood, over the terminal that fades in with its room taken
    at once (the line went in one frame, before the terminal showed)."""
    context, page = _open_page(browser, harness, _PASSWORD)
    held: list = []  # the download, kept waiting until the line was seen
    context.route("**/lib/xterm.js", lambda route: held.append(route))
    try:
        _show_view(page, "launcher")
        page.click("#terminal-btn")
        line = page.locator(".terminal-tab-view .terminal-loading")
        line.wait_for(timeout=30000)
        assert line.inner_text() == "Loading the terminal\u2026"
        assert line.evaluate(
            "l => getComputedStyle(l).color !== getComputedStyle(l.parentElement).color"
        ), "the line is drawn in the ink of running text, not as a note"
        page.wait_for_function(_LINE_SETTLED_JS)
        page.evaluate(_WATCH_LINE_LEAVE_JS)
        held[0].continue_()
        came = page.locator(_XTERM + ", .terminal-load-error")
        came.wait_for(timeout=60000)
        line.wait_for(state="detached")
        top = came.evaluate("c => c.getBoundingClientRect().top")
        assert page.evaluate("window.gaveWay") == [True, True, [0, 0, 0, 0], top]
    finally:
        context.close()


def test_a_failed_download_blends_into_its_note_and_leaves_a_closed_tab_alone(browser, harness):
    """xterm.js cannot be downloaded.  In a tab that says "Loading the
    terminal..." the line fades out where it stood, over the note of
    the failure that fades in with its room taken at once (the line
    went in one frame and the note came on an empty tab).  A tab that
    was closed before the downloads failed is left as it was (the note
    was written into it)."""
    context, page = _open_page(browser, harness, _PASSWORD)
    held: list = []  # the downloads both tabs wait for
    context.route("**/npm/@xterm/**", lambda route: held.append(route))
    try:
        for _ in range(2):
            _show_view(page, "launcher")
            page.click("#terminal-btn")
        page.wait_for_function("document.querySelectorAll('.terminal-loading').length === 2")
        page.evaluate("window.shut = [...document.querySelectorAll('.terminal-surface')].at(-1)")
        _close_active_tab(page)
        page.locator("#content-tab-list .chat-tab").first.click()
        page.wait_for_function(_LINE_SETTLED_JS)
        page.evaluate(_WATCH_LINE_LEAVE_JS)
        for route in held:
            route.abort()
        note = page.locator(".terminal-tab-view .terminal-load-error")
        note.wait_for(timeout=30000)
        page.locator(".terminal-loading").wait_for(state="detached")
        top = note.evaluate("n => n.getBoundingClientRect().top")
        seen = page.evaluate("[window.gaveWay, window.shut.isConnected, window.shut.textContent]")
        assert seen == [[True, True, [0, 0, 0, 0], top], False, "Loading the terminal\u2026"]
    finally:
        context.close()


# Start recording, as ``window.cameWith``, how many fades ran on a
# terminal's surface in the task that put its xterm into it.
_WATCH_XTERMS_JS = """() => {
  window.cameWith = [];
  new MutationObserver(records => {
    for (const record of records) for (const node of record.addedNodes) {
      if (node.nodeType === 1 && node.matches('.terminal-surface > .xterm')) {
        window.cameWith.push(node.parentElement.getAnimations().length);
      }
    }
  }).observe(document, {childList: true, subtree: true});
}"""


def test_second_terminal_gets_its_own_tab_and_shell(browser, harness):
    context, page = _open_page(browser, harness, _PASSWORD)
    try:
        page.evaluate(_WATCH_XTERMS_JS)
        _open_terminal(page)
        page.keyboard.type("echo first-shell-pid=$$\n")
        first_pid = _wait_for_match(page, r"first-shell-pid=(\d+)")
        # xterm arrives a moment after its tab: the terminal fades in
        # and nothing of the fade stays; where motion is unwanted it is
        # there at once.
        page.wait_for_function(
            "!document.querySelector('.terminal-surface').getAnimations().length"
        )
        page.emulate_media(reduced_motion="reduce")
        _open_terminal(page)
        page.emulate_media(reduced_motion="no-preference")
        assert page.evaluate("window.cameWith") == [1, 0]
        _wait_sessions(harness, 2)
        titles = page.locator("#content-tab-list .chat-tab").all_inner_texts()
        assert any(t.strip().endswith("Terminal 2") or "Terminal 2" in t for t in titles)
        page.keyboard.type("echo second-shell-pid=$$\n")
        assert _wait_for_match(page, r"second-shell-pid=(\d+)") != first_pid
        assert "first-shell-" not in _screen(page)
        # Back to the first tab: its screen is intact and its own shell
        # still answers.  Content tabs: "Terminal", "Terminal 2" (the
        # chat is not on that row).
        page.locator("#content-tab-list .chat-tab").nth(0).click()
        page.wait_for_function(f"({_SCREEN_TEXT}).includes('first-shell-')")
        page.keyboard.type("echo again-pid=$$\n")
        assert _wait_for_match(page, r"again-pid=(\d+)") == first_pid
        # Closing one tab leaves the other shell running.
        _close_active_tab(page)
        _wait_sessions(harness, 1)
        assert page.locator(_XTERM).count() == 1
        _close_active_tab(page)
        _wait_sessions(harness, 0)
    finally:
        context.close()


def test_exited_shell_is_reported_and_enter_starts_a_new_one(browser, harness):
    context, page = _open_page(browser, harness, _PASSWORD)
    try:
        _open_terminal(page)
        page.keyboard.type("exit 7\n")
        text = _wait_for_output(page, "exited with code 7")
        assert "press Enter" in text
        _wait_sessions(harness, 0)
        # Keystrokes other than Enter go nowhere on an ended shell.
        page.keyboard.type("x")
        page.wait_for_timeout(200)
        assert _sessions(harness) == 0
        page.keyboard.press("Enter")
        _wait_sessions(harness, 1)
        page.keyboard.type("echo reborn-$((1+1))\n")
        text = _wait_for_output(page, "reborn-2")
        assert "while this page was disconnected" not in text
        _close_active_tab(page)
        _wait_sessions(harness, 0)
    finally:
        context.close()


def test_dropped_websocket_reattaches_the_same_shell(browser, harness):
    """The daemon closes the page's socket; the page reconnects, sends
    ``ready`` and claims its shell back: a variable set before the drop
    is still there, and no "new shell" note is printed.  A command typed
    while the page was offline runs once, after the re-attach (sent
    with the reconnect's batch it reached the daemon ahead of the
    ``terminalOpen``, from a connection that did not own the shell yet,
    and was dropped)."""
    context, page = _open_page(browser, harness, _PASSWORD)
    try:
        _open_terminal(page)
        page.keyboard.type("KEEP=alive-$$; echo set-$KEEP\n")
        _wait_for_output(page, "set-alive-")
        _go_offline(context, page, harness)
        page.keyboard.type("echo typed-$KEEP\n")
        # The re-attached shell's answer below proves the reconnect.
        context.set_offline(False)
        _wait_for_output(page, "typed-alive-")
        page.keyboard.type("echo still-$KEEP\n")
        text = _wait_for_output(page, "still-alive-")
        assert text.count("typed-alive-") == 1, text
        assert "while this page was disconnected" not in text
        assert _sessions(harness) == 1
        _close_active_tab(page)
        _wait_sessions(harness, 0)
    finally:
        context.close()


def test_enter_during_an_outage_starts_a_shell_that_runs_the_command_typed_for_it(
    browser,
    harness,
):
    """Enter on an ended shell while the page is offline asks for a new
    shell, and the command typed right after it, before the daemon can
    have answered the ``terminalOpen`` (nothing reaches it until the
    page is back online), runs once in that shell.  The view holds
    keystrokes while the tab is detached (from the drop until a
    ``terminalOpened`` on the new connection) and used to throw them
    away with the ``attached: false`` reply of the shell Enter asked
    for, taking it for a shell the daemon replaced behind the page's
    back, so the command was lost (W9 F2).  What is typed for the ended
    shell before that Enter goes nowhere, as on a connected page."""
    context, page = _open_page(browser, harness, _PASSWORD)
    try:
        _open_terminal(page)
        page.keyboard.type("exit 7\n")
        _wait_for_output(page, "exited with code 7")
        _wait_sessions(harness, 0)
        _go_offline(context, page, harness)
        page.keyboard.type("echo stale")
        page.keyboard.press("Enter")
        page.keyboard.type("echo reborn-$((40+2))\n")
        page.wait_for_timeout(300)
        # Offline: the daemon has heard nothing of the Enter or the command.
        assert _sessions(harness) == 0
        context.set_offline(False)
        _wait_for_output(page, "reborn-42")
        page.keyboard.type("echo then-$((1+1))\n")
        text = _wait_for_output(page, "then-2")
        assert text.count("reborn-42") == 1, text
        assert "stale" not in text, text
        assert "while this page was disconnected" not in text, text
        assert _sessions(harness) == 1
        _close_active_tab(page)
        _wait_sessions(harness, 0)
    finally:
        context.close()


def test_theme_switch_recolours_the_terminal(browser, harness):
    context, page = _open_page(browser, harness, _PASSWORD)
    try:
        _open_terminal(page)
        colour = "getComputedStyle(document.querySelector('.terminal-tab-view .xterm-rows')).color"
        before = page.evaluate(colour)
        page.click("#theme-btn")
        page.wait_for_function(f"{colour} !== {before!r}", timeout=10000)
        after = page.evaluate(colour)
        assert after != before
        # Switch back so the module's other tests see the default theme.
        page.click("#theme-btn")
        page.wait_for_function(f"{colour} === {before!r}", timeout=10000)
        _close_active_tab(page)
        _wait_sessions(harness, 0)
    finally:
        context.close()


def test_closing_the_page_keeps_the_shell_for_the_grace_period(browser, harness):
    """A closed page does not hang its shell up at once: the shell is
    detached with the real ``GRACE_SECONDS`` timer armed.  The expiry
    itself is covered by ``test_terminal_tab_service.py``;
    ``no_leftover_shells`` hangs this shell up."""
    from kiss.server.terminal_tab import GRACE_SECONDS

    terminals = harness.server._agent_server.terminals
    context, page = _open_page(browser, harness, _PASSWORD)
    try:
        _open_terminal(page)
        assert _sessions(harness) == 1
    finally:
        context.close()
    deadline = time.monotonic() + 20
    while True:  # until the daemon hears of the closed socket
        with terminals._lock:
            timers = [s.grace_timer for s in terminals._sessions.values()]
        if (timers and timers[0] is not None) or time.monotonic() > deadline:
            break
        time.sleep(0.05)
    assert len(timers) == 1 and timers[0] is not None, timers
    assert timers[0].interval == GRACE_SECONDS and timers[0].is_alive()
