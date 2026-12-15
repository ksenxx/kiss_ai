# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `harness` module fixture is imported from
#   kiss.tests.server.test_explorer_scm_commands and is intentionally
#   shadowed by test parameters of the same name)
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
jsDelivr as in production.  The shell is the dotfile-free bash of
``tests/server/test_terminal_tab_service.py`` (``hermetic_shell``), so
the ``pwd`` and ``$``-prompt assertions do not depend on the
developer's own shell and rc files.
"""

from __future__ import annotations

import re
import sys
import time

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.server.test_terminal_tab_service import hermetic_shell, session_count
from kiss.tests.webapp.test_content_tab_editing import _dismiss_toasts
from kiss.tests.webapp.test_workspace_sections import _set_work_dir, _show_view

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="terminal tabs need a pty",
)


@pytest.fixture(scope="module", autouse=True)
def _bash_without_dotfiles(tmp_path_factory: pytest.TempPathFactory):
    """Every shell the in-process daemon spawns is a dotfile-free bash."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SHELL", str(hermetic_shell(tmp_path_factory.mktemp("shell"))))
        yield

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


@pytest.fixture(autouse=True)
def no_leftover_shells(harness: ExplorerHarness):
    """A page a failed test left behind keeps its shells for the grace
    period; hang them up so every test starts from zero shells.

    Tab by tab, not with ``shutdown``: a service shut down starts no
    more shells, and the tests share the module's daemon.
    """
    terminals = harness.server._agent_server.terminals
    with terminals._lock:
        leftover = list(terminals._sessions)
    for tab_id in leftover:
        terminals.close(tab_id)
    deadline = time.monotonic() + 5.0
    while session_count(terminals) and time.monotonic() < deadline:
        time.sleep(0.05)
    yield


def _open_page(browser, harness: ExplorerHarness):
    context = browser.new_context(
        ignore_https_errors=True, viewport={"width": 1300, "height": 800},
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
    deadline = time.time() + timeout
    while time.time() < deadline:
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
    the test types while the page is down."""
    server = harness.server

    async def _drop() -> None:
        for ws in list(server._printer._remote_clients):
            await ws.close()

    context.set_offline(True)
    harness.run(_drop())
    page.wait_for_function(
        "document.getElementById('kiss-server-loading')"
        ".classList.contains('kiss-server-loading--banner')",
        timeout=20000,
    )


def _back_online(context, harness: ExplorerHarness) -> None:
    """Restore the page's network and wait until the daemon has exactly
    one open remote client again (the reconnect's ``ready`` re-opens the
    tab's shell on that connection)."""
    context.set_offline(False)
    server = harness.server
    deadline = time.time() + 20
    while time.time() < deadline and not (
        server._printer._remote_clients
        and all(w.state.name == "OPEN" for w in server._printer._remote_clients)
    ):
        time.sleep(0.05)


def test_terminal_tile_opens_a_shell_in_the_work_dir(browser, harness):
    """The Terminal tile of the Apps tab opens a tab titled "Terminal"
    whose shell runs in the chat's work dir and whose pty is sized by
    xterm's fit."""
    context, page = _open_page(browser, harness)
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
    restored afterwards for the module's other tests)."""
    context, page = _open_page(browser, harness)
    try:
        _set_work_dir(page, str(harness.plain_dir))
        _open_terminal(page)
        page.keyboard.type("pwd; echo marker-$((40+2))\n")
        text = _unwrapped(_wait_for_output(page, "marker-42"))
        assert str(harness.plain_dir) in text
        assert str(harness.work_dir) not in text
        _close_active_tab(page)
        _wait_sessions(harness, 0)
        _set_work_dir(page, str(harness.work_dir))
    finally:
        context.close()


def test_resizing_the_window_resizes_the_pty(browser, harness):
    context, page = _open_page(browser, harness)
    try:
        _open_terminal(page)
        page.keyboard.type("stty size\n")
        _wait_for_sizes(page, 1)
        rows, cols = (
            int(x) for x in re.findall(r"(?m)^(\d+) (\d+)$", _screen(page))[-1]
        )
        page.set_viewport_size({"width": 900, "height": 500})
        page.wait_for_timeout(600)
        page.keyboard.type("stty size\n")
        _wait_for_sizes(page, 2)
        rows2, cols2 = (
            int(x) for x in re.findall(r"(?m)^(\d+) (\d+)$", _screen(page))[-1]
        )
        assert rows2 < rows and cols2 < cols
        _close_active_tab(page)
        _wait_sessions(harness, 0)
    finally:
        context.close()


def test_second_terminal_gets_its_own_tab_and_shell(browser, harness):
    context, page = _open_page(browser, harness)
    try:
        _open_terminal(page)
        page.keyboard.type("echo first-shell-$$\n")
        _wait_for_output(page, "first-shell-")
        _open_terminal(page)
        _wait_sessions(harness, 2)
        titles = page.locator("#content-tab-list .chat-tab").all_inner_texts()
        assert any(t.strip().endswith("Terminal 2") or "Terminal 2" in t for t in titles)
        page.keyboard.type("echo second-shell-$$\n")
        text = _wait_for_output(page, "second-shell-")
        assert "first-shell-" not in text
        # Back to the first tab: its screen is intact and still typeable.
        # Content tabs: "Terminal", "Terminal 2" (the chat is not on
        # that row).
        page.locator("#content-tab-list .chat-tab").nth(0).click()
        page.wait_for_function(f"({_SCREEN_TEXT}).includes('first-shell-')")
        page.keyboard.type("echo again-here\n")
        _wait_for_output(page, "again-here")
        # Closing one tab leaves the other shell running.
        _close_active_tab(page)
        _wait_sessions(harness, 1)
        assert page.locator(_XTERM).count() == 1
        _close_active_tab(page)
        _wait_sessions(harness, 0)
    finally:
        context.close()


def test_exited_shell_is_reported_and_enter_starts_a_new_one(browser, harness):
    context, page = _open_page(browser, harness)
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
    context, page = _open_page(browser, harness)
    try:
        _open_terminal(page)
        page.keyboard.type("KEEP=alive-$$; echo set-$KEEP\n")
        _wait_for_output(page, "set-alive-")
        _go_offline(context, page, harness)
        page.keyboard.type("echo typed-$KEEP\n")
        _back_online(context, harness)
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
    context, page = _open_page(browser, harness)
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
        _back_online(context, harness)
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
    context, page = _open_page(browser, harness)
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


def test_closing_the_page_hangs_the_shell_up_after_the_grace_period(
    browser, harness, monkeypatch,
):
    from kiss.server import terminal_tab

    monkeypatch.setattr(terminal_tab, "GRACE_SECONDS", 0.5)
    context, page = _open_page(browser, harness)
    _open_terminal(page)
    assert _sessions(harness) == 1
    context.close()
    _wait_sessions(harness, 0, timeout=20)
