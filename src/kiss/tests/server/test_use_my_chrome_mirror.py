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
extension's service worker (the tabs it tunnels, the room a tab has in
its window) and of Chrome's debugger, which takes no second attachment
to a tab.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial
from typing import Any

import pytest

from kiss.agents.sorcar import my_chrome, tab_mirror
from kiss.agents.sorcar.chrome_bridge import ChromeBridge, ChromeBridgeError
from kiss.agents.sorcar.chrome_mirror import _in_plain_words
from kiss.server.browser_mirror import MirroredTab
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
from kiss.tests.server.pause import Pause, Pauses, any_call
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
    Peer,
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


# While an extension debugs a tab, and for five seconds more, Chrome shows its "debugging
# this browser" bar over every tab, and takes the bar's height off the page a moment after
# the debugger came.  A page a viewer watches is lower by that much than it was before: by
# Chrome's doing, not the mirror's.  What tells the two apart is the room the tab has in
# its window, which only Chrome sets: a page fills it unless something has given the page
# a size of its own.


def _picture_of_the_page(chrome: _Chrome, viewer: _Viewer, url: str, wide: int) -> dict[str, Any]:
    """Wait for a picture, *wide* pixels across, of the page showing *url* as large as it is.

    The pictures follow the page as Chrome's bar comes: the one returned
    is of a page of the size it has when asked, the newest such.
    """

    def pictured() -> tuple[int, int] | None:
        width, height = chrome.browser.page_eval(url, "[innerWidth, innerHeight]")
        newest = viewer.frames()[-1:]
        size_shown = newest and (newest[0]["width"], newest[0]["height"]) == (width, height)
        return (width, height) if size_shown else None

    size = _wait(pictured, "a picture of the page as large as it is", 60)
    return _frame_of(viewer, 0, size, wide)


def _sized_by_its_chrome_alone(chrome: _Chrome, tab: int, url: str, size: str) -> None:
    """The page showing *url* in *tab* has the size its Chrome gives it, as when *size* was taken.

    It is as large as the room its tab has in the window (waited for:
    a page takes a new height a moment after its tab), and its width,
    its scale and its window's size are those of *size*, which is what
    ``_SIZE_JS`` was then.
    """
    room = f"chrome.tabs.get({tab}).then((t) => [t.width, t.height])"
    _wait(
        lambda: (
            chrome.browser.page_eval(url, "[innerWidth, innerHeight]")
            == chrome.browser.worker_eval(room)
        ),
        "the page to be as large as the room its tab has",
    )
    width, _, *scale_and_window = size.split(",")
    now_width, _, *now_scale_and_window = str(chrome.browser.page_eval(url, _SIZE_JS)).split(",")
    assert (now_width, now_scale_and_window) == (width, scale_and_window)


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
    and typed text in the field with the focus; the page keeps the
    size its Chrome gives it.  What the page does unwatched is in the
    pictures of the next show.
    """
    server, printer = serving
    board = site + "/board"
    tab = _do("open_tab", url=board)["id"]
    shown = _opened(printer)["tab_id"]
    size = chrome.browser.page_eval(board, _SIZE_JS)
    assert chrome.browser.worker_eval("tunnels.size") == 0 and not _debugged(chrome, tab)
    assert not _events(printer, "browserFrame")

    viewer = _Viewer(server, printer, shown, "c1")
    viewer.show(500, 400)
    frame = _picture_of_the_page(chrome, viewer, board, 500)
    assert chrome.browser.worker_eval(f"tunnels.has({tab})") and _debugged(chrome, tab)
    _state(printer, shown, 0, url=board, title="Board")
    # The button, found in the picture and pressed where the page has that point.
    shot = picture(frame)
    left, top, right, bottom = _block(shot, 2)
    scale = frame["width"] / shot.size[0]
    _click(server, shown, (left + right) / 2 * scale, (top + bottom) / 2 * scale)
    _wait(lambda: chrome.browser.page_eval(board, "document.title") == "pressed", "the press")
    _click(server, shown, 140, 55)
    _input(server, shown, kind="text", text="héllo ")
    for action in ("down", "up"):
        _input(server, shown, kind="key", action=action, key="w", code="KeyW", keyCode=87)
    _wait(lambda: chrome.browser.page_eval(board, "document.title") == "typed:héllo w", "the text")
    _sized_by_its_chrome_alone(chrome, tab, board, size)

    viewer.hide()
    _wait(lambda: not _debugged(chrome, tab), "the debugger to be detached")
    assert chrome.browser.worker_eval("tunnels.size") == 0
    seen = len(viewer.frames())
    _do("evaluate", tabId=tab, script="document.body.style.background = '#0f0'")
    assert len(viewer.frames()) == seen and not _debugged(chrome, tab)
    viewer.show(500, 400)
    _wait(lambda: any(_is_green(new) for new in viewer.frames()[seen:]), "the page as it is")
    assert chrome.browser.worker_eval(f"tunnels.has({tab})") and _debugged(chrome, tab)
    _sized_by_its_chrome_alone(chrome, tab, board, size)
    assert len(_events(printer, "openBrowserTab")) == 1 and not _events(printer, "closeBrowserTab")


def test_a_tab_that_holds_a_frame_of_another_extension_says_why_it_has_no_picture(
    serving: tuple[AgentServer, ConnPrinter], chrome: _Chrome
) -> None:
    """Chrome gives no extension the debugger of a tab whose page holds a frame of another one.

    A password manager's pop-up over a sign-in form is such a frame.
    Chrome's words for it tell a user neither what is in the way nor
    that it ends by itself, so the Browser tab says both before them.
    An action that needs no debugger (the page allows eval) runs in the
    tab meanwhile, and the picture comes once the frame is gone.
    """
    server, printer = serving
    tab = _do("open_tab", url=chrome.site + "/blank")["id"]
    shown = _opened(printer)["tab_id"]
    chromes = "Cannot access a chrome-extension:// URL of different extension"
    # No such extension is installed: Chrome takes the frame for one of another all the same.
    theirs = "chrome-extension://" + "a" * 32 + "/menu.html"
    add = f"document.body.appendChild(document.createElement('iframe')).src = '{theirs}'; 1"
    assert _do("evaluate", tabId=tab, script=add) == 1
    _wait(lambda: _debugger_refusal(chrome, tab) == chromes, "Chrome to see the frame")
    viewer = _Viewer(server, printer, shown, "c1")
    viewer.show(500, 400)
    told = _wait(lambda: _events(printer, "browserError", tab_id=shown), "the refusal")[0]["text"]
    assert told.startswith("No live picture for now") and "frame of another extension" in told
    assert "comes by itself once that frame is gone. (Chrome: " in told
    assert told.endswith(f"(Chrome: {chromes})") and not viewer.frames()
    green = "document.querySelector('iframe').remove(); document.body.style.background = '#0f0'; 1"
    assert _do("evaluate", tabId=tab, script=green) == 1
    _wait(lambda: any(map(_is_green, viewer.frames())), "the page")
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


def _about(page: Peer, tab_id: str) -> list[dict[str, Any]]:
    """What *page* was told about the Browser tab *tab_id* so far, in order."""
    return [frame for frame in list(page.frames) if frame.get("tab_id") == tab_id]


def _after(page: Peer, tab_id: str, since: int, kind: str) -> dict[str, Any]:
    """Wait for *page* to be told a *kind* about the Browser tab *tab_id*, the first *since* aside.

    Returns:
        The first such frame.
    """
    found: list[dict[str, Any]] = _wait(
        lambda: [frame for frame in _about(page, tab_id)[since:] if frame["type"] == kind],
        f"a {kind} about {tab_id}",
    )
    return found[0]


def _pictures(page: Peer, tab_id: str) -> list[dict[str, Any]]:
    """The pictures of the Browser tab *tab_id* that *page* has got, each acknowledged once.

    As a page does: one that owes two acknowledgements is sent no
    picture.  A picture's frame says that it was acknowledged.
    """
    got = page.of_kind("browserFrame", tab_id=tab_id)
    for frame in got:
        if "acknowledged" not in frame:
            frame["acknowledged"] = True
            page.send({"type": "browserFrameAck", "tab_id": tab_id})
    return got


# The methods of a mirror a test notes the calls of: what it tells, and the timer of its next try.
_NOTED = ("_tell_state", "_tell", "_sync", "_attach_later", "_attach_again", "_cancel_attach_later")
# What a try of a mirror waits at the least, in seconds of its loop's clock: this test's own
# floor, just under the two seconds a user is to wait for a tab that Chrome refuses.
_LEAST_WAIT = 1.95

_Calls = list[tuple[str, Any, float, Any]]


def _noted(calls: _Calls, name: str, frame_locals: dict[str, Any]) -> bool:
    """Note that a mirror enters, or goes on in, its method *name*, and let it.

    A *matching* of :class:`Pause`, bound with ``partial``, which runs
    on the mirror's loop: noted in *calls* are the name, the type of
    the event the method was given (``_tell`` is), the time of the loop
    and the timer of the mirror's next try as the method finds it.
    """
    mirror = frame_locals["self"]
    event = frame_locals.get("event") or {}
    calls.append((name, event.get("type"), mirror._loop.time(), mirror._attach_handle))
    return False


def _noting(calls: _Calls) -> list[Pause]:
    """The hooks of a :class:`Pauses` that note in *calls* what a mirror does (:func:`_noted`)."""
    return [
        Pause(getattr(MirroredTab, name).__code__, partial(_noted, calls, name)) for name in _NOTED
    ]


def _first(calls: _Calls, name: str, since: int) -> int:
    """Where in *calls* the mirror first entered, or went on in, *name*, the first *since* aside."""
    found = [at for at in range(since, len(calls)) if calls[at][0] == name]
    assert found, f"the mirror did not enter {name}"
    return found[0]


def _tries(calls: _Calls) -> list[tuple[float, Any, float]]:
    """The tries a timer of the mirror made: when it set out to wait, the timer, when it tried.

    It set out when it entered ``_attach_later`` with no timer, and
    tried when it entered ``_attach_again``, both by the time of its
    loop.  A try whose wait began before *calls* did is left out.
    """
    tries, since = [], None
    for name, _, at, timer in calls:
        if name == "_attach_later" and timer is None:
            since = at
        elif name == "_attach_again" and since is not None:
            tries.append((since, timer, at))
    return tries


def _paced(calls: _Calls) -> list[Any]:
    """The timers of the tries noted in *calls*, none of which came sooner than the pace.

    Neither as the timer was set nor as the try was made, by the
    loop's clock: :data:`_LEAST_WAIT` after the mirror set out to wait.
    """
    tries = _tries(calls)
    for since, timer, at in tries:
        assert timer.when() - since >= _LEAST_WAIT and at - since >= _LEAST_WAIT, (since, at)
    return [timer for _, timer, _ in tries]


@posix_only("the relay harness of test_user_browser_relay.py runs there only")
def test_a_tab_chrome_takes_its_debugger_from_keeps_its_browser_tab(
    daemon: Daemon, box: StandIn, chrome: _Chrome
) -> None:
    """Chrome ends the debugger of a tab that goes to a page no extension may debug; the tab lives.

    So its Browser tab stays.  While Chrome refuses the debugger the
    page that shows the tab is told so in Chrome's words, and again at
    once after the address an action answers with: a page takes an
    address for the end of an error.  Back on a page that can be shown
    the tab is shown again, as it is after the next action in it, which
    opens no second Browser tab.  What Chrome refuses is tried again at
    a pace, and not sooner for a try that was due when a viewer's
    report got the tab shown: the timer of that try is cancelled, and
    the wait that begins when Chrome takes the debugger next has a
    timer of its own.  The Browser tab closes with its Chrome tab, also
    while Chrome refuses.

    Not reachable at will, in ``MirroredTab``: an end worded "the tab
    closed" for a mirror that has ended (``_on_ended``), and a refusal
    that arrives once it has (``_attach_later``).  The end of a tab
    that did close, Chrome's "tab removed" and its answer to an attach
    reach the daemon on threads of their own, in any order.
    """
    page = daemon.page()
    stream = bind(daemon, box, page)
    url, away = chrome.site + "/blank", "chrome://version/"
    refusal = "Cannot access a chrome:// URL"
    tab = box.chrome(stream, "open_tab", {"url": url}, 20)[0]["result"]["id"]
    shown = page.wait("openBrowserTab", url=url)["tab_id"]
    show = {"type": "browserViewport", "tab_id": shown, "width": 500, "height": 400}
    page.send(show)
    _wait(lambda: _pictures(page, shown), "the page")
    target = chrome.browser.pages()[url]

    heard = len(_about(page, shown))
    chrome.browser.navigate_page(target, away)
    assert refusal in _after(page, shown, heard, "browserError")["text"]
    heard = len(_about(page, shown))
    page.send({**show, "width": 400})  # reported while the next try is waited for: tried at once
    assert refusal in _after(page, shown, heard, "browserError")["text"]
    # From here on the mirror's own calls are noted, in the order its loop makes them: what
    # it says and when its tries are due is read there, not off the clock of the page's frames.
    calls: _Calls = []
    with Pauses(*_noting(calls)):
        heard = len(_about(page, shown))
        assert box.chrome(stream, "activate_tab", {"tabId": tab}, 20)[0]["result"]["url"] == away
        state = _after(page, shown, heard, "browserState")
        again = _after(page, shown, _about(page, shown).index(state) + 1, "browserError")
        assert state["url"] == away and refusal in again["text"]
        # Told with the address by the one call: the refusal of a try is told by ``_sync``,
        # which the loop would have to go on in first.
        noted = list(calls)
        said = [call[:2] for call in noted]
        at = said.index(("_tell_state", None))
        assert said[at + 1 : at + 3] == [("_tell", "browserState"), ("_tell", "browserError")]
        # With the address, not by the next try seconds later: by the loop's clock.
        assert noted[at + 2][2] - noted[at][2] < 0.5, noted[at : at + 3]

        heard, seen = len(_about(page, shown)), len(_pictures(page, shown))
        chrome.browser.navigate_page(target, url)
        assert _after(page, shown, heard, "browserState")["url"] == url
        _wait(lambda: len(_pictures(page, shown)) > seen, "the page again")
        paint = {"tabId": tab, "script": "document.body.style.background = '#0f0'; 1"}
        assert box.chrome(stream, "evaluate", paint, 20)[0] == {"result": 1}
        _wait(lambda: any(map(_is_green, _pictures(page, shown))), "the page now")
        assert len(page.of_kind("openBrowserTab")) == 1 and not page.of_kind("closeBrowserTab")

        heard = len(_about(page, shown))
        chrome.browser.navigate_page(target, away)
        first = _after(page, shown, heard, "browserError")
        _after(page, shown, _about(page, shown).index(first) + 1, "browserError")
        assert refusal in first["text"]
    assert len(_paced(calls)) >= 2  # the two tries Chrome refused last, at the least

    for _ in range(3):
        # Chrome refuses the next try too, and its refusal is held on the mirror's thread, on
        # its way to the loop.  No timer waits until it is there, so the tab goes back at
        # leisure and the viewer's report queues behind the try.  Let go, the refusal sets
        # the timer of the next try, and the report, next on the loop, gets the tab shown
        # while that very timer waits.
        calls, held = [], Pause(_in_plain_words.__code__, any_call)
        with Pauses(held, *_noting(calls)):
            assert held.paused.wait(30), "Chrome refused no try"
            seen, queued = len(_pictures(page, shown)), len(calls)
            chrome.browser.navigate_page(target, url)
            page.send(show)
            _wait(lambda: len(calls) > queued, "the viewer's report")
            held.release()
            _wait(lambda: len(_pictures(page, shown)) > seen, "the page, on the viewer's word")
            heard, shown_again = len(_about(page, shown)), len(calls)
            chrome.browser.navigate_page(target, away)
            _after(page, shown, heard, "browserError")
        assert not held.expired and calls[queued][0] == "_sync"
        set_at = _first(calls, "_attach_later", queued)
        found_at = _first(calls, "_cancel_attach_later", set_at)
        waiting, found = calls[set_at + 1][3], calls[found_at][3]
        assert calls[set_at][3] is None and waiting is not None  # set by the refusal let go
        if found is waiting:
            break
        # A go for nothing: Chrome's answer to the report took the timer's whole wait, so the
        # timer made its try, and nothing waited any more when the tab was shown.
        tried = [call[3] for call in calls[set_at:found_at] if call[0] == "_attach_again"]
        assert found is None and tried == [waiting]
    else:
        pytest.fail("three times over, Chrome took a timer's whole wait to answer a report")
    # The timer that waited is cancelled, so it makes no try, and none is left when Chrome
    # takes the debugger next: that wait has a timer of its own, and is as long as any.
    taken = calls[_first(calls, "_attach_later", shown_again)]
    tries = _tries(calls)
    (own,) = [timer for since, timer, _ in tries if since == taken[2]]
    assert waiting.cancelled() and taken[3] is None and own is not waiting
    assert waiting not in _paced(calls)
    chrome.browser.close_page(target)
    page.wait("closeBrowserTab", tab_id=shown)
