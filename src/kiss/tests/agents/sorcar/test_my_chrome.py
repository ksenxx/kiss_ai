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
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import my_chrome
from kiss.agents.sorcar.chrome_bridge import (
    CONFIG_FILE_NAME,
    ChromeBridge,
    ChromeBridgeError,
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
from kiss.tests.agents.sorcar.test_chrome_bridge import _TINY_PNG_B64, ExtensionPeer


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
        self.shot = f"data:image/png;base64,{_TINY_PNG_B64}"

    def __call__(self, cmd: dict[str, Any]) -> Any:
        self.commands.append({"cmd": cmd["cmd"], "args": cmd["args"]})
        if cmd["cmd"] == "open_tab" and not self.refuse_tabs:
            return {"id": 73, "title": "Sign in", "url": cmd["args"]["url"], "active": True}
        if cmd["cmd"] == "snapshot":
            return '[1] <a> "Cancel"\n[2] <button> "Allow"'
        if cmd["cmd"] == "click":
            return f'clicked [{cmd["args"]["uid"]}] <button> "Allow"'
        if cmd["cmd"] == "list_tabs":
            url = "http://localhost:53682/callback?code=c0de"
            return [{"id": 73, "title": "Done", "url": url, "active": True}]
        if cmd["cmd"] == "screenshot":
            return self.shot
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
    started = time.monotonic()
    assert my_chrome.open_here(url) == (NOT_OPENED, 0)  # no bridge is serving
    ChromeBridge.instance()
    assert my_chrome.open_here(url) == (NOT_OPENED, 0)  # a bridge, but no extension
    # The first use_my_chrome call waits 5 s for an extension; a sign-in page does not.
    assert time.monotonic() - started < 3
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
