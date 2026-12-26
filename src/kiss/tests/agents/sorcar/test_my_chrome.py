# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the user's own Chrome as agents reach it (``my_chrome``).

The real bridge server runs in this process and a real WebSocket peer
plays the extension (``ExtensionPeer``, the protocol side that
``background.js`` implements), so every call below travels the socket
the product uses.  Covered here:

* a sign-in page goes to the user's Chrome only where an extension is
  connected, and nothing is started or waited for otherwise;
* the hand-off then names the tab, and the agent works the page with the
  ``use_my_chrome`` tool a channel agent holds while it is not signed in;
* the daemon's relay (the Chrome of the machine the user sits at) is
  asked before this machine's bridge.

The tool's argument checks and its result formatting are covered through
``WebUseTool`` in ``test_chrome_bridge.py``.
"""

from __future__ import annotations

import base64
import functools
import json
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

from kiss.agents.sorcar import chrome_mirror, my_chrome, tab_mirror
from kiss.agents.sorcar.chrome_bridge import (
    CONFIG_FILE_NAME,
    ChromeBridge,
    ChromeBridgeError,
    connected_bridge,
    extension_dir,
)
from kiss.core.browser_handoff import (
    MY_CHROME,
    NOT_OPENED,
    browser_handoff_note,
    my_chrome_tab,
    open_for_user,
    set_user_browser_opener,
)
from kiss.core.kiss_tmp import kiss_tmp_dir
from kiss.server.browser_tab import BrowserTabService
from kiss.tests.agents.sorcar.test_chrome_bridge import _TINY_PNG_B64, ExtensionPeer
from kiss.tests.conftest import wait_for
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.pause import Pause, Pauses, on_thread


@pytest.fixture(autouse=True)
def _fresh_state() -> Iterator[None]:
    """No bridge, config file, relay or opener before or after any test."""
    ChromeBridge.shutdown()
    (extension_dir() / CONFIG_FILE_NAME).unlink(missing_ok=True)
    yield
    my_chrome.set_relay(None)
    set_user_browser_opener(None)
    ChromeBridge.shutdown()
    (extension_dir() / CONFIG_FILE_NAME).unlink(missing_ok=True)


class _Chrome:
    """The extension's answers, scripted, and the commands it was sent."""

    def __init__(self) -> None:
        self.commands: list[dict[str, Any]] = []
        self.refuse_tabs = False
        self.closes_tabs = False
        self.tab_id = 73  # of the tab it opens
        self.shot = f"data:image/png;base64,{_TINY_PNG_B64}"

    def __call__(self, cmd: dict[str, Any]) -> Any:
        self.commands.append({"cmd": cmd["cmd"], "args": cmd["args"]})
        if cmd["cmd"] == "open_tab" and not self.refuse_tabs:
            tab = {"id": self.tab_id, "title": "Sign in", "active": True}
            return tab | {"url": cmd["args"]["url"]}
        if cmd["cmd"] == "snapshot":
            return '[1] <a> "Cancel"\n[2] <button> "Allow"'
        if cmd["cmd"] == "click":
            return f'clicked [{cmd["args"]["uid"]}] <button> "Allow"'
        if cmd["cmd"] == "list_tabs":
            url = "http://localhost:53682/callback?code=c0de"
            return [{"id": 73, "title": "Done", "url": url, "active": True}]
        if cmd["cmd"] == "screenshot":
            return self.shot
        if cmd["cmd"] == "close_tab" and self.closes_tabs:
            return {"closed": cmd["args"]["tabId"]}
        raise ChromeBridgeError(f"Chrome refused {cmd['cmd']}")


def _connect(chrome: _Chrome) -> ExtensionPeer:
    """Connect *chrome* as the extension of this process's bridge."""
    bridge = ChromeBridge.instance()
    return ExtensionPeer(bridge.port, bridge.token, chrome)


def _sign_in_url() -> str:
    """A sign-in URL no other test opened (the hand-off remembers recent pages)."""
    return f"https://service.test/authorize?state={uuid.uuid4().hex}"


def test_a_sign_in_page_goes_to_chrome_only_where_an_extension_is_connected() -> None:
    """open_here starts nothing and waits for nothing; it takes web pages only."""
    url = _sign_in_url()
    watch = _ShutDownOnceConnected()  # never fires here: no extension connects
    open_url = functools.partial(my_chrome.open_here, url)
    assert _traced(watch, open_url) == (NOT_OPENED, 0)  # no bridge is serving
    assert ChromeBridge._instance is None  # and none was started
    ChromeBridge.instance()
    assert _traced(watch, open_url) == (NOT_OPENED, 0)  # a bridge, but no extension
    # The first use_my_chrome call waits 5 s for an extension; a sign-in page does not.
    assert (watch.waited, watch.fired) == (False, False)
    chrome = _Chrome()
    peer = _connect(chrome)
    try:
        assert my_chrome.open_here(url) == (MY_CHROME, 73)
        assert chrome.commands == [{"cmd": "open_tab", "args": {"url": url}}]
        # A file of this machine (a QR page) and a URL that is none: not Chrome's.
        assert my_chrome.open_here("file:///tmp/link-qr.html") == (NOT_OPENED, 0)
        assert my_chrome.open_here("http://[::1/broken") == (NOT_OPENED, 0)
        assert len(chrome.commands) == 1
        chrome.refuse_tabs = True  # the tab did not open: the page goes elsewhere
        assert my_chrome.open_here(url) == (NOT_OPENED, 0)
        assert len(chrome.commands) == 2
    finally:
        peer.close()


class _ShutDownOnceConnected:
    """``sys.settrace`` hook: the daemon's shutdown, once, as a bridge says it has an extension.

    It notes whether a bridge is waited on for an extension, then or before.
    """

    _connected = vars(ChromeBridge)["extension_connected"].fget.__code__

    def __init__(self) -> None:
        self.fired = False
        self.waited = False

    def __call__(self, frame: FrameType, event: str, arg: Any) -> _ShutDownOnceConnected | None:
        if frame.f_code is ChromeBridge.wait_for_extension.__code__:
            self.waited = True
        if frame.f_code is not self._connected:
            return None
        if event == "return" and arg and not self.fired:
            self.fired = True
            ChromeBridge.shutdown()
        return self


def _traced(hook: _ShutDownOnceConnected, call: Callable[[], Any]) -> Any:
    """Return what *call* returns, run with *hook* as this thread's trace function."""
    previous = sys.gettrace()  # coverage's tracer, when measuring
    sys.settrace(hook)
    try:
        return call()
    finally:
        sys.settrace(previous)


@pytest.fixture()
def mirrored(tmp_path: Path) -> Iterator[tuple[MemoryPrinter, BrowserTabService]]:
    """A Browser service Chrome's tabs are mirrored to, unregistered and shut down after."""
    printer = MemoryPrinter()
    service = BrowserTabService(printer, tmp_path / "profile")
    tab_mirror.set_mirrors(service)
    yield printer, service
    tab_mirror.unset_mirrors(service)
    service.shutdown()


def _shown_tabs(printer: MemoryPrinter) -> list[tuple[str, str]]:
    """The address and the browser of every Browser tab *printer*'s surfaces were told to open."""
    return [(e["url"], e["browser"]) for e in printer.emitted if e["type"] == "openBrowserTab"]


def test_the_opener_uses_only_the_bridge_it_found_connected(
    mirrored: tuple[MemoryPrinter, BrowserTabService],
) -> None:
    """Sweep 2026-12-13, S7-5: a bridge shut down under the opener was started again and waited on.

    The tab of a page it does open is shown as the tab of a ``use_my_chrome`` action is.
    """
    printer, _service = mirrored
    chrome = _Chrome()
    peer = _connect(chrome)
    url = _sign_in_url()
    shutdown = _ShutDownOnceConnected()
    previous = sys.gettrace()  # coverage's tracer, when measuring
    try:
        assert my_chrome.open_here(url) == (MY_CHROME, 73)
        deadline = time.monotonic() + 30
        while not _shown_tabs(printer) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert _shown_tabs(printer) == [(url, "Your Chrome")]
        sys.settrace(shutdown)
        assert my_chrome.open_here(_sign_in_url()) == (NOT_OPENED, 0)
    finally:
        sys.settrace(previous)
        peer.close()
    # The opener neither started a bridge nor waited for an extension to find one.
    assert (shutdown.fired, ChromeBridge._instance, shutdown.waited) == (True, None, False)
    assert len(chrome.commands) == 1


def test_the_agent_completes_a_sign_in_page_opened_in_the_users_chrome() -> None:
    """The hand-off puts the page in Chrome and names its tab; the channel tool works it."""
    set_user_browser_opener(my_chrome.open_here)  # as the kiss-web daemon registers it
    chrome = _Chrome()
    peer = _connect(chrome)
    try:
        url = _sign_in_url()
        assert open_for_user(url) == MY_CHROME and my_chrome_tab(url) == 73
        note = browser_handoff_note(url, MY_CHROME)
        assert note.startswith(f"{url} is now open in the user's own Chrome (tab id 73)")
        tool = my_chrome.use_my_chrome  # what a channel agent holds while not signed in
        assert tool("snapshot", tab_id=73) == '[1] <a> "Cancel"\n[2] <button> "Allow"'
        assert tool("click", tab_id=73, uid=2) == 'clicked [2] <button> "Allow"'
        # The redirect of a loopback sign-in is read off the tab, not pasted by the user.
        assert "http://localhost:53682/callback?code=c0de" in tool("list_tabs")
        assert [c["cmd"] for c in chrome.commands] == ["open_tab", "snapshot", "click", "list_tabs"]
        assert tool("close_tab", tab_id=73) == "Error using my Chrome: Chrome refused close_tab"
        # A screenshot lands in the agents' temp directory, never in a work tree.
        out = tool("screenshot", tab_id=73)
        shot = Path(out.removeprefix("Screenshot saved to ").partition(" (")[0])
        assert shot.parent == kiss_tmp_dir() and shot.name.startswith("chrome-shot-")
        assert base64.b64encode(shot.read_bytes()).decode() == _TINY_PNG_B64
        chrome.shot = "data:image/png;base64,@@not-base64@@"
        assert "undecodable screenshot payload" in tool("screenshot", tab_id=73)
    finally:
        peer.close()


class _SameTick:
    """``sys.settrace`` hook: another save of the same clock tick, as a save opens its file.

    Two saves that read one tick choose one name: the other's file is put there first, once.
    """

    def __init__(self, png: bytes) -> None:
        self._png = png
        self.path: Path | None = None

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        if event == "call" and frame.f_code is Path.open.__code__ and self.path is None:
            path = frame.f_locals["self"]
            if path.name.startswith("chrome-shot-"):
                self.path = path
                path.write_bytes(self._png)


def test_two_screenshots_of_one_clock_tick_are_two_files(tmp_path: Path) -> None:
    """Sweep 2026-12-13, S7-12: a save took the name, and the file, of another of its tick."""
    other = _SameTick(b"the other screenshot")
    previous = sys.gettrace()  # coverage's tracer, when measuring
    sys.settrace(other)
    try:
        out = my_chrome.save_shot(f"data:image/png;base64,{_TINY_PNG_B64}", str(tmp_path))
    finally:
        sys.settrace(previous)
    shot = Path(out.removeprefix("Screenshot saved to ").partition(" (")[0])
    assert other.path is not None and other.path.read_bytes() == b"the other screenshot"
    assert shot != other.path and shot.match("chrome-shot-*.png")
    assert base64.b64encode(shot.read_bytes()).decode() == _TINY_PNG_B64
    assert len(list(tmp_path.iterdir())) == 2


class _Relay:
    """Recording stand-in for the daemon's relay, registered through ``set_relay``."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any], float]] = []
        self.answer: Any = [
            {"id": 5, "title": "Mac tab", "url": "https://mac.test/", "active": True}
        ]

    def __call__(self, action: str, args: dict[str, Any], timeout: float) -> Any:
        self.calls.append((action, args, timeout))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_the_relay_is_asked_before_this_machines_bridge() -> None:
    """A task of another machine reaches the user's Chrome there; one of this machine, here."""
    chrome = _Chrome()
    peer = _connect(chrome)
    relay = _Relay()
    my_chrome.set_relay(relay)
    try:
        tool = my_chrome.use_my_chrome
        assert tool("list_tabs") == "id=5 [active] Mac tab — https://mac.test/"
        assert chrome.commands == []  # this machine's Chrome was not asked
        # The agent's timeout is bounded on the way: no hours-long park, no dead deadline.
        tool("list_tabs", timeout=5000)
        tool("list_tabs", timeout=0)
        assert relay.calls == [("list_tabs", {}, seconds) for seconds in (30.0, 120.0, 1.0)]
        relay.answer = ChromeBridgeError("no Chrome is connected on the user's machine")
        assert tool("list_tabs") == (
            "Error using my Chrome: no Chrome is connected on the user's machine"
        )
        relay.answer = my_chrome.NotRelayed()  # the task's user sits at this machine
        assert "http://localhost:53682/callback?code=c0de" in tool("list_tabs")
        assert chrome.commands == [{"cmd": "list_tabs", "args": {}}]
        my_chrome.set_relay(None)
        assert "http://localhost:53682/callback?code=c0de" in tool("list_tabs")
        assert len(relay.calls) == 5 and len(chrome.commands) == 2
    finally:
        peer.close()


class _Waits:
    """``sys.settrace`` hook: how long each call of a bridge is told to wait for its answer."""

    def __init__(self) -> None:
        self.seconds: list[float] = []

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        if event == "call" and frame.f_code is ChromeBridge.call_from.__code__:
            self.seconds.append(frame.f_locals["timeout"])


def test_a_timeout_is_bounded_or_refused_before_chrome_is_asked() -> None:
    """Sweep 2026-12-13, S7-7: an integer no float holds raised, and NaN was sent as the wait."""
    chrome = _Chrome()
    peer = _connect(chrome)
    waits = _Waits()
    tool = my_chrome.use_my_chrome
    previous = sys.gettrace()  # coverage's tracer, when measuring
    sys.settrace(waits)
    try:
        # A model's numeric text counts; the shortest wait last, whose answer may come late.
        for timeout in (10**310, "45"):
            assert "callback?code=c0de" in tool("list_tabs", timeout=timeout)  # type: ignore[arg-type]
        tool("list_tabs", timeout=-(10**310))
        assert waits.seconds == [120.0, 45.0, 1.0]
        # What is no number of seconds (NaN is one no wait takes) is answered, and nothing sent.
        for no_number in (float("nan"), "NaN", "soon", None):
            assert tool("list_tabs", timeout=no_number) == (  # type: ignore[arg-type]
                f"Error: the timeout must be a number of seconds, not {no_number!r}."
            )
    finally:
        sys.settrace(previous)
        peer.close()
    # No bridge was called for them, and Chrome was sent the three commands at most.
    assert len(waits.seconds) == 3 and len(chrome.commands) <= 3


async def _nothing() -> None:
    """A request of the Browser service: once it ends, what was asked before it has been done."""


def _acted_on(service: BrowserTabService) -> None:
    """Return once every removal read so far has closed its Browser tab, or left it open."""
    for thread in threading.enumerate():
        if thread.name == chrome_mirror.REMOVAL_THREAD:
            thread.join(10)
            assert not thread.is_alive(), "a removal is still being acted on"
    service._run_threadsafe(_nothing).result(10)


def _close_tab(peer: ExtensionPeer, tab_id: int, service: BrowserTabService) -> None:
    """Chrome closes the tab *tab_id*; return once the bridge has read that and acted on it."""
    peer.ws.send(json.dumps({"type": "tab_removed", "tabId": tab_id}))
    peer.ws.send(json.dumps({"type": "ping"}))  # read after the removal
    assert peer.next_command() == {"type": "pong"}
    _acted_on(service)


class _Once:
    """A :class:`Pause` matcher that never holds: run *step* at the first entry."""

    def __init__(self, step: Callable[[], object]) -> None:
        self.step: Callable[[], object] | None = step

    def __call__(self, frame_locals: dict[str, Any]) -> bool:
        step, self.step = self.step, None
        if step is not None:
            step()
        return False


class _RemovalThread:
    """A :class:`Pause` matcher that never holds: ``entered`` is set by a removal's own thread."""

    def __init__(self) -> None:
        self.entered = threading.Event()

    def __call__(self, frame_locals: dict[str, Any]) -> bool:
        if threading.current_thread().name == chrome_mirror.REMOVAL_THREAD:
            self.entered.set()
        return False


def _mirrors(printer: MemoryPrinter) -> tuple[int, int]:
    """How many Browser tabs *printer*'s surfaces were told to open, and how many are open."""
    opened = [e["tab_id"] for e in printer.emitted if e["type"] == "openBrowserTab"]
    closed = {e["tab_id"] for e in printer.emitted if e["type"] == "closeBrowserTab"}
    return len(opened), len(set(opened) - closed)


def _removal(frame_locals: dict[str, Any]) -> bool:
    return bool(frame_locals["msg"].get("type") == "tab_removed")


def _any(frame_locals: dict[str, Any]) -> bool:
    return True


def _held(lock: Any) -> bool:
    """Whether another thread holds *lock*."""
    if lock.acquire(blocking=False):
        lock.release()
        return False
    return True


def test_a_browser_tab_is_shown_only_while_the_connected_chrome_has_its_tab(
    mirrored: tuple[MemoryPrinter, BrowserTabService],
) -> None:
    """Audit 2026-12-13 (S1-6, S1-7): a removal was acted on as it was read, whoever sent it.

    The bridge's reader wakes an action's caller and reads on: a tab Chrome closed before
    the caller showed it had no Browser tab to close yet (and, before the first tab was
    shown, nobody to tell), so the Browser tab of a closed tab stayed.  And a removal a
    replaced Chrome had sent closed the Browser tab of the new profile's tab of that id.

    Rounds 2 and 3 (S1-R3, S1-R4, S1-RR5): a removal counts for the connection it came
    from, gone or not, unless a later one showed a tab of that id, and is acted on in one
    step with that.  A tab closed before its action's answer is shown is not shown at all.
    Every wait below is for the removal's own thread and then for the Browser service: no
    sleep stands for either.
    """
    printer, service = mirrored
    chrome, second = _Chrome(), _Chrome()
    peers = [_connect(chrome)]
    try:
        # Nobody is told of a removal before the first tab is shown; then one is.
        for chrome.tab_id in (73, 74):
            closing = _Once(functools.partial(_close_tab, peers[0], chrome.tab_id, service))
            with Pause(chrome_mirror.show.__code__, closing):
                assert my_chrome.open_here(_sign_in_url()) == (MY_CHROME, chrome.tab_id)
            _acted_on(service)
            assert _mirrors(printer) == (0, 0)
        # The first Chrome's removal of its tab 75 is read after another profile took over.
        worker = _RemovalThread()
        frame = Pause(ChromeBridge._on_message.__code__, _removal)
        with Pauses(frame, Pause(chrome_mirror._unmirror_removed.__code__, worker)):
            peers[0].ws.send(json.dumps({"type": "tab_removed", "tabId": 75}))
            assert frame.paused.wait(10)
            chrome.tab_id = 75
            peers.append(_connect(chrome))
            assert my_chrome.open_here(_sign_in_url()) == (MY_CHROME, 75)
            frame.release()
            assert worker.entered.wait(10)
        _acted_on(service)
        assert _mirrors(printer) == (1, 1), "a replaced Chrome closed the new profile's tab"
        # S1-R4: that profile closes its tab 75 and is gone before the removal is acted on.
        with Pause(chrome_mirror._unmirror_removed.__code__, _any) as held:
            peers[1].ws.send(json.dumps({"type": "tab_removed", "tabId": 75}))
            assert held.paused.wait(10)
            peers[1].close()
            assert wait_for(lambda: connected_bridge() is None)
        _acted_on(service)
        assert _mirrors(printer) == (1, 0), "the removal of a Chrome that left was dropped"
        # S1-R3: the first Chrome is back and closes its tab 76.  The Browser tab of that one
        # is closed under the lock another profile connects, and shows its own tab 76, under.
        peers.append(_connect(chrome))
        chrome.tab_id = second.tab_id = 76
        assert my_chrome.open_here(_sign_in_url()) == (MY_CHROME, 76)
        _acted_on(service)
        assert _mirrors(printer) == (2, 1)
        with Pause(tab_mirror.unmirror.__code__, _any) as held:
            peers[2].ws.send(json.dumps({"type": "tab_removed", "tabId": 76}))
            assert held.paused.wait(10)
            assert _held(ChromeBridge.instance()._conn_lock)
        _acted_on(service)
        assert _mirrors(printer) == (2, 0)
        peers.append(_connect(second))
        assert my_chrome.open_here(_sign_in_url()) == (MY_CHROME, 76)
        _acted_on(service)
        assert _mirrors(printer) == (3, 1)
        _close_tab(peers[3], 76, service)  # the new profile's own removal still closes it
        assert _mirrors(printer) == (3, 0)
    finally:
        for peer in peers:
            peer.close()


def _urls(printer: MemoryPrinter) -> list[str]:
    """The addresses of the Browser tabs *printer*'s surfaces have open, as they were told last."""
    urls: dict[str, str] = {}
    for event in printer.emitted:
        if event["type"] in ("openBrowserTab", "browserState"):
            urls[event["tab_id"]] = event["url"]
        elif event["type"] == "closeBrowserTab":
            urls.pop(event["tab_id"], None)
    return list(urls.values())


def _open(chrome: _Chrome) -> str:
    """The agent opens a page in *chrome*, the Chrome that is connected; return its address."""
    url = _sign_in_url()
    assert my_chrome.open_here(url) == (MY_CHROME, chrome.tab_id)
    return url


def test_what_a_replaced_chrome_said_acts_on_its_own_tabs_only(
    mirrored: tuple[MemoryPrinter, BrowserTabService],
) -> None:
    """Review 2026-12-13 (S1-RR3, S1-RR4): what a Chrome said counted for the last one connected.

    A removal read before another Chrome connected was dropped once that one had, and the
    Browser tab of the closed tab stayed.  An action's answer shown after another Chrome
    connected closed, or renamed, the Browser tab of that Chrome's tab of the same id.  A
    removal and an answer are now acted on for the connection they came from.
    """
    printer, service = mirrored
    first, second = _Chrome(), _Chrome()
    first.tab_id = 77
    peers = [_connect(first)]
    try:
        _open(first)
        # A removal is read, and its Chrome replaced before it is acted on: it closes that
        # Chrome's tab (77, then 78) and not the next one's, of another id (78) or the same.
        for chrome, other in ((first, second), (second, first)):
            other.tab_id = 78
            with Pause(chrome_mirror._unmirror_removed.__code__, _any) as held:
                peers[-1].ws.send(json.dumps({"type": "tab_removed", "tabId": chrome.tab_id}))
                assert held.paused.wait(10)
                peers[-1].close()
                assert wait_for(lambda: connected_bridge() is None)
                peers.append(_connect(other))
                shown = _open(other)
            _acted_on(service)
            assert _urls(printer) == [shown]
        # The answer to a close_tab is held before it is shown; its tab is removed, and the
        # next Chrome shows its own tab 78, which that answer does not close.
        first.closes_tabs = True
        closing = threading.Thread(
            target=my_chrome.call_here, args=("close_tab", {"tabId": 78}, 10), daemon=True
        )
        with Pause(chrome_mirror.show.__code__, functools.partial(on_thread, closing)) as held:
            closing.start()
            assert held.paused.wait(10)
            _close_tab(peers[-1], 78, service)
            assert _urls(printer) == []
            peers.append(_connect(second))
            shown = _open(second)
        closing.join(10)
        _acted_on(service)
        assert not closing.is_alive() and _urls(printer) == [shown]
        # Nor does the answer to an open_tab, held likewise, rename the next Chrome's tab 80.
        first.tab_id = second.tab_id = 80
        late = threading.Thread(target=my_chrome.open_here, args=(_sign_in_url(),), daemon=True)
        with Pause(chrome_mirror.show.__code__, functools.partial(on_thread, late)) as held:
            late.start()
            assert held.paused.wait(10)
            peers.append(_connect(first))
            both = [shown, _open(first)]
        late.join(10)
        _acted_on(service)
        assert not late.is_alive() and _urls(printer) == both
    finally:
        for peer in peers:
            peer.close()
