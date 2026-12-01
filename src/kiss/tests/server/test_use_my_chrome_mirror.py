# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (the `chrome`, `site`, `daemon` and `box` fixtures are
#   imported from the test modules that own them and intentionally
#   shadowed by test parameters of the same name)
"""E2E: a tab ``use_my_chrome`` works in, shown as a Browser tab (the two halves joined).

``test_chrome_extension_e2e.py`` shows that the Bridge extension tunnels
a tab's DevTools protocol, ``test_browser_mirror.py`` that the Browser
tab service streams a tab it is handed a session for.  Here the two
meet, and everything between them is real: Playwright's Chromium with
the extension of this checkout loaded unpacked, the process-wide
``ChromeBridge`` the extension connects to, ``my_chrome.call_here``
(where the ``use_my_chrome`` tool and the relay of ``user_browser.py``
end), and the ``BrowserTabService`` of an ``AgentServer``, registered
with ``tab_mirror`` as a serving daemon registers its own.  In the last
test a serving daemon does register its own, and the call comes over a
socket from the stand-in for another machine that
``test_user_browser_relay.py`` has.

A test sees what every surface is sent (the events the daemon's
printer gets; in the last test the frames a connected page gets) and
sends what a surface sends.  What happened in the Chrome is asked of
the Chrome: of the page (its title, its log, its size), of the
extension's service worker (the tabs it tunnels) and of Chrome's
debugger, which takes no second attachment to a tab.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from kiss.agents.sorcar import my_chrome, tab_mirror
from kiss.agents.sorcar.chrome_bridge import ChromeBridge, ChromeBridgeError
from kiss.server.server import AgentServer
from kiss.tests.agents.sorcar.test_chrome_extension_e2e import (
    _Chrome,
    _debugger_refusal,
    _uid,
    chrome,  # noqa: F401  (module fixture used by param name)
    chromium,  # noqa: F401  (module fixture the one above asks for)
)
from kiss.tests.conftest import posix_only
from kiss.tests.server.frame_picture import picture
from kiss.tests.server.test_browser_mirror import (
    _SIZE_JS,
    _block,
    _closed,
    _frame_of,
    _input,
    _is_green,
    _opened,
    _state,
    _tabs_shown,
    site,  # noqa: F401  (fixture used by param name)
)
from kiss.tests.server.test_browser_tab_service import (
    _PLAYWRIGHT_CACHE,
    ConnPrinter,
    _click,
    _events,
    _Viewer,
    _wait,
)
from kiss.tests.server.test_user_browser_relay import (
    Daemon,
    StandIn,
    bind,
    box,  # noqa: F401  (fixture used by param name)
    daemon,  # noqa: F401  (fixture used by param name)
)

pytestmark = pytest.mark.skipif(
    not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers not installed"
)


@pytest.fixture(autouse=True)
def _extension_on_the_process_bridge(chrome: _Chrome) -> Iterator[None]:
    """Connect the extension of *chrome* to the bridge ``call_here`` uses: the process's own.

    That bridge is new in every test (the session's ``_stopped_chrome_bridge``
    stops it after each one), so the extension is woken to find it, as a
    user wakes it; ``call_here`` alone would wait for the extension's
    next try.  The test's tabs are closed while the bridge still listens.
    """
    bridge = ChromeBridge.instance()
    chrome.browser.click_toolbar_icon()
    assert bridge.wait_for_extension(30), "the extension never connected"
    yield
    chrome.browser.close_pages()


@pytest.fixture
def serving() -> Iterator[tuple[AgentServer, ConnPrinter]]:
    """A daemon whose Browser tab service takes the tabs, registered as a serving daemon's is."""
    printer = ConnPrinter()
    server = AgentServer(printer)
    tab_mirror.set_mirrors(server.browser_tabs)
    yield server, printer
    tab_mirror.unset_mirrors(server.browser_tabs)
    server.browser_tabs.shutdown()


def _do(action: str, **args: Any) -> Any:
    """Run a ``use_my_chrome`` action where the tool and the relay end: in this machine's Chrome."""
    return my_chrome.call_here(action, args, 20)


def _debugged(chrome: _Chrome, tab: int) -> bool:
    """Whether the extension's debugger is on *tab*, as its Chrome says: it takes no second one."""
    refusal = _debugger_refusal(chrome, tab)
    assert not refusal or "Another debugger is already attached" in refusal, refusal
    return bool(refusal)


def test_the_tab_of_an_action_is_announced_once_and_takes_the_address_of_each_answer(
    serving: tuple[AgentServer, ConnPrinter], chrome: _Chrome
) -> None:
    """``open_tab`` announces its tab like ``attach_to_chrome`` does; nothing else announces one.

    Not another action on the tab, not a list of the tabs, not an
    action that fails.  The tab, which nobody watches, takes the
    address of each answer that has one (``activate_tab``,
    ``navigate``); none of this attaches a debugger.
    """
    server, printer = serving
    url, blank, red = (chrome.site + path for path in ("/controls", "/blank", "/red"))
    tab = _do("open_tab", url=url)["id"]
    assert _opened(printer) == {
        "type": "openBrowserTab",
        "tab_id": "browser__1",
        "url": url,
        "title": "Controls",
        "browser": "Your Chrome",
        "isDefaultBrowser": False,
        "note": "",
        "focus": True,
        "popup": False,
        "canGoBack": False,
        "canGoForward": False,
        "tabId": "",
    }
    assert _do("evaluate", tabId=tab, script="document.title") == "Controls"
    save = _uid(str(_do("snapshot", tabId=tab)).split("\n"), '<button> "Save"')
    _do("click", tabId=tab, uid=save)
    assert "click:save" in chrome.browser.page_eval(url, "log")
    assert url in [listed["url"] for listed in _do("list_tabs")]
    with pytest.raises(ChromeBridgeError, match="No tab with id"):
        _do("evaluate", tabId=tab + 1000, script="1")
    assert _tabs_shown(server, printer) == ["browser__1"]
    assert len(_events(printer, "openBrowserTab")) == 1
    assert not _events(printer, "browserState")

    # The page goes elsewhere by itself: the next answer with the tab's address says where.
    _do("evaluate", tabId=tab, script="location.href = '/blank'; 1")
    there = f"chrome.tabs.get({tab}).then((t) => t.url === '{blank}' && t.status === 'complete')"
    _wait(lambda: chrome.browser.worker_eval(there), "the page to get there")
    assert _do("activate_tab", tabId=tab)["title"] == "Blank"
    _state(printer, "browser__1", 0, url=blank, title="Blank")
    assert _do("navigate", tabId=tab, url=red)["title"] == "Red"
    _state(printer, "browser__1", 1, url=red, title="Red")
    assert _tabs_shown(server, printer) == ["browser__1"]
    assert len(_events(printer, "browserState")) == 2
    assert not _events(printer, "closeBrowserTab") and not _events(printer, "browserFrame")
    assert chrome.browser.worker_eval("tunnels.size") == 0 and not _debugged(chrome, tab)


def test_a_viewer_gets_the_picture_and_acts_in_the_tab_which_is_debugged_only_meanwhile(
    serving: tuple[AgentServer, ConnPrinter], chrome: _Chrome, site: str
) -> None:
    """The extension's debugger is on the tab only while a viewer shows it.

    Meanwhile the viewer gets pictures no larger than its surface, a
    press at a point of the picture lands on what the page has there
    and typed text in the field with the focus; the page keeps its
    size.  What the page does unwatched is in the pictures of the next
    show.
    """
    server, printer = serving
    board = site + "/board"
    tab = _do("open_tab", url=board)["id"]
    shown = _opened(printer)["tab_id"]
    size = chrome.browser.page_eval(board, _SIZE_JS)
    width, height = (int(side) for side in size.split(",")[:2])
    assert chrome.browser.worker_eval("tunnels.size") == 0 and not _debugged(chrome, tab)
    assert not _events(printer, "browserFrame")

    viewer = _Viewer(server, printer, shown, "c1")
    viewer.show(500, 400)
    frame = _frame_of(viewer, 0, (width, height), 500)
    assert chrome.browser.worker_eval(f"tunnels.has({tab})") and _debugged(chrome, tab)
    _state(printer, shown, 0, url=board, title="Board")
    # The button, found in the picture and pressed where the page has that point.
    left, top, right, bottom = _block(picture(frame), 2)
    scale = frame["width"] / picture(frame).size[0]
    _click(server, shown, (left + right) / 2 * scale, (top + bottom) / 2 * scale)
    _wait(lambda: chrome.browser.page_eval(board, "document.title") == "pressed", "the press")
    _click(server, shown, 140, 55)
    _input(server, shown, kind="text", text="héllo ")
    for action in ("down", "up"):
        _input(server, shown, kind="key", action=action, key="w", code="KeyW", keyCode=87)
    _wait(lambda: chrome.browser.page_eval(board, "document.title") == "typed:héllo w", "the text")
    assert chrome.browser.page_eval(board, _SIZE_JS) == size

    viewer.hide()
    _wait(lambda: not _debugged(chrome, tab), "the debugger to be detached")
    assert chrome.browser.worker_eval("tunnels.size") == 0
    seen = len(viewer.frames())
    _do("evaluate", tabId=tab, script="document.body.style.background = '#0f0'")
    assert len(viewer.frames()) == seen and not _debugged(chrome, tab)
    viewer.show(500, 400)
    _wait(lambda: any(_is_green(new) for new in viewer.frames()[seen:]), "the page as it is")
    assert chrome.browser.worker_eval(f"tunnels.has({tab})") and _debugged(chrome, tab)
    assert chrome.browser.page_eval(board, _SIZE_JS) == size
    assert len(_events(printer, "openBrowserTab")) == 1 and not _events(printer, "closeBrowserTab")


def test_a_closed_chrome_tab_closes_its_browser_tab_and_a_closed_browser_tab_stays_closed(
    serving: tuple[AgentServer, ConnPrinter], chrome: _Chrome
) -> None:
    """The Browser tab ends with its Chrome tab, however that closes; the reverse does not hold.

    ``close_tab`` closes it, and so does a tab the Chrome closes by
    itself, watched or not.  A Browser tab the user closes leaves its
    Chrome tab open, without a debugger, and the next action in that
    tab does not bring the Browser tab back.
    """
    server, printer = serving
    browser = chrome.browser
    red, blue, blink, blank = (chrome.site + path for path in ("/red", "/blue", "/blink", "/blank"))
    _do("close_tab", tabId=_do("open_tab", url=red)["id"])
    _closed(printer, _opened(printer)["tab_id"])

    _do("open_tab", url=blue)
    unwatched = _opened(printer, 2)["tab_id"]
    browser.close_page(browser.pages()[blue])
    _closed(printer, unwatched)

    _do("open_tab", url=blink)
    watched = _opened(printer, 3)["tab_id"]
    viewer = _Viewer(server, printer, watched, "c1")
    viewer.show(500, 400)
    _wait(viewer.frames, "a frame")
    browser.close_page(browser.pages()[blink])
    _closed(printer, watched)

    tab = _do("open_tab", url=blank)["id"]
    kept = _opened(printer, 4)["tab_id"]
    viewer = _Viewer(server, printer, kept, "c1")
    viewer.show(500, 400)
    _wait(viewer.frames, "a frame")
    server._handle_command({"type": "browserClose", "tab_id": kept})
    _closed(printer, kept)
    _wait(lambda: not _debugged(chrome, tab), "the debugger to be detached")
    assert _do("evaluate", tabId=tab, script="document.title") == "Blank"
    assert _do("navigate", tabId=tab, url=red)["title"] == "Red"
    assert _tabs_shown(server, printer) == []
    assert len(_events(printer, "openBrowserTab")) == 4
    assert browser.worker_eval("tunnels.size") == 0 and red in browser.pages()


def test_an_extension_switched_off_ends_the_watched_tab_and_a_stale_one_ends_when_shown(
    serving: tuple[AgentServer, ConnPrinter], chrome: _Chrome
) -> None:
    """The extension switched off closes the Browser tab somebody watches, not its Chrome tab.

    Nobody closed that Browser tab, so once the extension is back the
    next action in its Chrome tab shows it again.  A tab nobody watches
    stays; if its Chrome tab closed while no extension could say so, it
    closes when somebody looks at it.
    """
    server, printer = serving
    browser = chrome.browser
    blank, blink = chrome.site + "/blank", chrome.site + "/blink"
    _do("open_tab", url=blank)
    tab = _do("open_tab", url=blink)["id"]
    stale, watched = (_opened(printer, count)["tab_id"] for count in (1, 2))
    viewer = _Viewer(server, printer, watched, "c1")
    viewer.show(500, 400)
    _wait(viewer.frames, "a frame")
    with browser.switched_off():  # as by the extension's switch on chrome://extensions
        _closed(printer, watched)
        browser.close_page(browser.pages()[blank])
        _wait(lambda: blank not in browser.pages(), "the Chrome to close the tab")
    assert ChromeBridge.instance().wait_for_extension(30), "the extension did not come back"
    assert _tabs_shown(server, printer) == [stale] and not _debugged(chrome, tab)
    _Viewer(server, printer, stale, "c2").show(500, 400)
    _closed(printer, stale)
    assert _do("evaluate", tabId=tab, script="document.title") == "Blink"
    assert _opened(printer, 3)["tab_id"] == "browser__3"
    assert _tabs_shown(server, printer) == ["browser__3"]


@posix_only("the relay harness of test_user_browser_relay.py runs there only")
def test_a_call_relayed_from_another_machine_is_shown_by_the_daemon_of_the_chrome(
    daemon: Daemon, box: StandIn, chrome: _Chrome
) -> None:
    """A ``userChromeCall`` of the machine that runs the task is shown where the Chrome is.

    The daemon is a serving one: its web server registered its own
    Browser tab service, and a page connected to it is told of the tab.
    """
    page = daemon.page()
    stream = bind(daemon, box, page)
    url = chrome.site + "/blank"
    answer, _ = box.chrome(stream, "open_tab", {"url": url}, 20)
    shown = page.wait("openBrowserTab", url=url, title="Blank", browser="Your Chrome")
    box.chrome(stream, "close_tab", {"tabId": answer["result"]["id"]}, 20)
    page.wait("closeBrowserTab", tab_id=shown["tab_id"])
