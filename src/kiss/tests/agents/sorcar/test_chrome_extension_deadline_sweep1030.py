# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Sweep 2026-10-30 (S11): the extension's command deadline is the caller's ``timeout``.

The shipped extension (``chrome_extension/``, installed by
``ChromeBridge.start``) runs in a real headless Chromium against a real
bridge and a real loopback HTTP page; no part of either side is replaced.

The extension used to fail every command after a fixed 30 s, counted from
the moment the command's queue slot started:

* a ``timeout`` above 30 s could not lengthen it (an ``evaluate`` that
  needs 31 s failed with "command exceeded its 30s deadline");
* at or below 30 s the bridge's own clock (started before the send) always
  ran out first, and ``call()``'s timeout path drops the whole connection,
  failing every other command in flight and forcing a reconnect.

``call()`` now sends ``timeout_ms`` (its remaining wait less a small
margin) and the extension answers by that deadline, counted from the
command's arrival, queued or running, so the connection survives an
overrun.

The last three tests are of the audit of 2026-11-10 (B/S2-F2, F3, F5): the
snapshot handles and the connection's life, in the same setting.
"""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest
from patchright.sync_api import BrowserContext, Page, Playwright, sync_playwright
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import ServerConnection, serve

from kiss.agents.sorcar.chrome_bridge import (
    CONFIG_FILE_NAME,
    ChromeBridge,
    ChromeBridgeError,
    _release_server,
    extension_dir,
    install_extension,
)
from kiss.tests.agents.sorcar.chrome_extension_harness import serving_http
from kiss.tests.conftest import goto_retrying_network_change, stops_after_stale_readiness

_PAGE = b"<!doctype html><title>deadline page</title><p>deadline page</p>"


class _PageHandler(BaseHTTPRequestHandler):
    """Serves the one test page."""

    timeout = 10  # an idle (preconnect) connection's thread ends instead of reading forever

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(_PAGE)))
        self.end_headers()
        self.wfile.write(_PAGE)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the test output quiet."""


def test_an_idle_connection_does_not_hold_up_the_page() -> None:
    """A connection that never sends a request (a preconnect) leaves the page served."""
    with serving_http(_PageHandler) as httpd:
        port = httpd.server_address[1]
        with socket.create_connection(("127.0.0.1", port), timeout=5):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as page:
                assert page.read() == _PAGE


def test_a_connection_gone_before_its_accept_does_not_hold_up_the_end_of_the_server() -> None:
    """The page server stops although the connection its loop was about to accept is gone.

    The loop accepts with a deadline: with none, it would wait in that
    accept for the next client, and the end of the block for the loop.
    """
    with ExitStack() as block:
        httpd = block.enter_context(serving_http(_PageHandler))
        assert stops_after_stale_readiness(httpd.server_address[1], block.close)


@dataclass
class _Chrome:
    bridge: ChromeBridge
    tab_id: int
    page: Page  # the same tab, driven over CDP by the test (outside the extension)


@pytest.fixture(scope="module")
def launcher() -> Iterator[Playwright]:
    """What launches this module's Chromiums (a thread runs one ``sync_playwright()`` at a time)."""
    with sync_playwright() as p:
        yield p


@contextmanager
def _chromium(launcher: Playwright, profile: Path) -> Iterator[BrowserContext]:
    """Chromium running the extension installed in ``$KISS_HOME``, on the profile dir *profile*."""
    ext = str(extension_dir())
    context = launcher.chromium.launch_persistent_context(
        str(profile),
        channel="chromium",
        headless=True,
        args=[f"--disable-extensions-except={ext}", f"--load-extension={ext}"],
    )
    try:
        yield context
    finally:
        context.close()


@pytest.fixture(scope="module")
def chrome(tmp_path_factory: pytest.TempPathFactory, launcher: Playwright) -> Iterator[_Chrome]:
    """A bridge, and Chromium running the installed extension connected to it."""
    with pytest.MonkeyPatch.context() as mp, serving_http(_PageHandler) as httpd:
        mp.setenv("KISS_HOME", str(tmp_path_factory.mktemp("kiss_home")))
        url = f"http://127.0.0.1:{httpd.server_address[1]}/"
        bridge = ChromeBridge(write_config=True)
        try:
            bridge.start(takeover=True)
            with _chromium(launcher, tmp_path_factory.mktemp("chrome_profile")) as context:
                page = context.new_page()
                goto_retrying_network_change(page, url)
                assert bridge.wait_for_extension(30), "the extension never connected"
                tabs = bridge.call("list_tabs", timeout=10)
                tab_id = next(tab["id"] for tab in tabs if tab["url"] == url)
                yield _Chrome(bridge, tab_id, page)
        finally:
            bridge.stop()


def _evaluate(chrome: _Chrome, script: str, timeout: float) -> object:
    return chrome.bridge.call("evaluate", {"tabId": chrome.tab_id, "script": script}, timeout)


def _run_into(outcome: Future, work: Callable[[], object]) -> None:
    """Thread body: run *work* and settle *outcome* with its result or its exception."""
    try:
        outcome.set_result(work())
    except BaseException as e:  # noqa: BLE001 - re-raised by outcome.result()
        outcome.set_exception(e)


def test_an_overrun_is_answered_and_the_connection_stays(chrome: _Chrome) -> None:
    """A 15 s script with ``timeout=10`` fails with the extension's reply; the socket lives on.

    ``timeout=10`` leaves the reply the full 1 s margin (``timeout=2`` left
    0.2 s, which a loaded machine's Chromium missed).
    """
    with pytest.raises(ChromeBridgeError, match=r"command exceeded its (8\.\d+|9)s deadline"):
        _evaluate(chrome, "new Promise(r => setTimeout(() => r(1), 15000))", timeout=10)
    assert chrome.bridge.extension_connected
    assert _evaluate(chrome, "6 * 7", timeout=10) == 42


#: In the extension's service worker: once a page's title says that it runs a command's
#: script, the worker is kept busy for 10.5 s, as a machine short of CPU keeps it waiting.
#: The command's deadline passes meanwhile, and its answer leaves when the worker runs again.
_HOLD_WORKER = """() => {
  const hold = (_tabId, change) => {
    if (change.title !== 'held') return;
    chrome.tabs.onUpdated.removeListener(hold);
    const end = Date.now() + 10500;
    while (Date.now() < end) {}
  };
  chrome.tabs.onUpdated.addListener(hold);
}"""


def test_an_answer_that_comes_after_the_timeout_is_taken(chrome: _Chrome) -> None:
    """The extension answers a deadline 0.5 s after ``timeout=10`` ran out; the socket lives on.

    Its answer leaves a process that Chromium keeps at background priority.  On a Mac with
    every core busy (load average 16 to 41) the answer came more than the reply margin
    (1 s at most) after the extension's deadline in 24 rounds of 200: ``call()`` failed
    with "did not answer" and dropped the connection of an extension that was alive, with
    every other command in flight.

    The worker is held from the moment the command's own script runs, so the answer is
    late however long this process took to send the command.
    """
    chrome.page.context.service_workers[0].evaluate(_HOLD_WORKER)
    began = time.monotonic()
    with pytest.raises(ChromeBridgeError, match=r"command exceeded its (8\.\d+|9)s deadline"):
        _evaluate(chrome, "(document.title = 'held', new Promise(() => {}))", timeout=10)
    assert time.monotonic() - began > 10  # the answer was late: not the case of the test above
    assert chrome.bridge.extension_connected
    assert _evaluate(chrome, "document.title = 'deadline page'", timeout=10) == "deadline page"


def test_a_command_queued_past_its_deadline_is_answered_and_never_runs(chrome: _Chrome) -> None:
    """Queued behind a 12 s script on its tab, a 10 s command is refused in time, unrun.

    ``timeout=10`` leaves the reply the full 1 s margin, as in the test
    above (``timeout=1.5`` left 0.15 s: beside 24 busy loops the reply
    came up to 0.55 s after the extension's deadline, and 36 of 72 rounds
    ended with the bridge's own timeout and a dropped connection).
    """
    chrome.page.evaluate("delete window.__slow_started; delete window.__queued_ran")
    slow: Future = Future()
    # Pending until the test lets it go (the page's __release_slow), after the
    # queued command's deadline; its own timer is only the safety bound.
    script = (
        "window.__slow_started = true; new Promise(r => {"
        " window.__release_slow = () => r(3); setTimeout(() => r(3), 25000); })"
    )
    worker = threading.Thread(
        target=_run_into, args=(slow, partial(_evaluate, chrome, script, 30)), daemon=True
    )
    worker.start()
    try:
        chrome.page.wait_for_function("window.__slow_started === true", timeout=5000)
        with pytest.raises(ChromeBridgeError, match=r"command exceeded its (8\.\d+|9)s deadline"):
            _evaluate(chrome, "window.__queued_ran = true", timeout=10)
        assert chrome.bridge.extension_connected
    finally:
        chrome.page.evaluate("window.__release_slow && window.__release_slow()")
        worker.join(30)
    assert not worker.is_alive(), "the slow command never returned"
    assert slow.result(0) == 3
    assert _evaluate(chrome, "window.__queued_ran === undefined", timeout=10) is True


@pytest.mark.slow
def test_a_command_without_timeout_ms_keeps_the_30s_deadline(chrome: _Chrome) -> None:
    """An older KISS sends no ``timeout_ms``: its command gets the fixed 30 s deadline.

    ``call()`` always sends the field, so the frame is written on the
    bridge's live connection by hand, its reply collected the way
    ``call()`` collects one.  The script stays pending past 30 s (until
    the test lets it go), so the reply is the extension's deadline.
    """
    conn = chrome.bridge._conn
    assert conn is not None
    reply: Future = Future()
    with conn.pending_lock:
        conn.pending[10**9] = reply
    script = "new Promise(r => { window.__release_old = () => r('old'); })"
    try:
        with conn.lock:
            conn.ws.send(json.dumps({
                "id": 10**9, "cmd": "evaluate", "args": {"tabId": chrome.tab_id, "script": script},
            }))
        with pytest.raises(ChromeBridgeError, match=r"command exceeded its 30s deadline"):
            reply.result(45)
    finally:
        with conn.pending_lock:
            conn.pending.pop(10**9, None)
        chrome.page.evaluate("window.__release_old && window.__release_old()")
    assert chrome.bridge.extension_connected
    assert _evaluate(chrome, "6 * 7", timeout=10) == 42


@pytest.mark.slow
def test_a_timeout_above_30s_lengthens_the_deadline(chrome: _Chrome) -> None:
    """A 31 s script succeeds with ``timeout=40`` (the old fixed deadline was 30 s)."""
    script = "new Promise(r => setTimeout(() => r('done'), 31000))"
    assert _evaluate(chrome, script, timeout=40) == "done"


#: Makes a button that marks the page when clicked, and a text field, the page's content.
_CONTROLS = (
    "document.body.innerHTML = '<button onclick=\"document.title = `hit`\">%s</button>"
    "<input placeholder=Field>'"
)
#: A little over the extension's PING_INTERVAL_MS: a live connection ran a keepalive meanwhile.
_KEEPALIVE_SECS = 27.0


def _uid(snapshot: str, label: str) -> int:
    """The handle *snapshot* gives the element labelled *label*."""
    line = next(ln for ln in snapshot.splitlines() if f'"{label}"' in ln)
    return int(line[1:line.index("]")])


def _assert_stale(bridge: ChromeBridge, tab_id: int, *uids: int) -> None:
    """``click`` and ``type_text`` with each of the handles *uids* fail as stale."""
    for uid in uids:
        for cmd in ("click", "type_text"):
            with pytest.raises(ChromeBridgeError, match="no longer exists"):
                bridge.call(cmd, {"tabId": tab_id, "uid": uid, "text": "x"}, 30)


def test_a_handle_of_an_earlier_document_is_stale_in_the_next(chrome: _Chrome) -> None:
    """B/S2-F5: once the tab shows another document, the old one's handles name nothing.

    Agent A snapshots "Save draft"; agent B navigates the tab and snapshots
    "Delete account".  The uids counted from 1 in every document, so A's
    saved uid clicked B's button and typed into B's field.  A fresh uid now
    comes from the block of the snapshot command's id, which the bridge
    never repeats.
    """
    tab = {"tabId": chrome.tab_id}
    _evaluate(chrome, _CONTROLS % "Save draft", 30)
    first = chrome.bridge.call("snapshot", tab, 30)
    stale = (_uid(first, "Save draft"), _uid(first, "Field"))
    goto_retrying_network_change(chrome.page, chrome.page.url + "next")
    _evaluate(chrome, _CONTROLS % "Delete account", 30)
    _assert_stale(chrome.bridge, chrome.tab_id, *stale)  # no snapshot has seen this document
    later = chrome.bridge.call("snapshot", tab, 30)
    _assert_stale(chrome.bridge, chrome.tab_id, *stale)  # it has handles of its own now
    state = "[document.title, document.querySelector('input').value]"
    assert _evaluate(chrome, state, 30) == ["deadline page", ""]
    own = {**tab, "uid": _uid(later, "Delete account")}
    assert chrome.bridge.call("click", own, 30).startswith("clicked")
    assert _evaluate(chrome, "document.title", 30) == "hit"


def _say_nothing(accepted: threading.Event, left: threading.Event, ws: ServerConnection) -> None:
    """An unrelated listener: takes the connection, sends no challenge, keeps it open."""
    accepted.set()
    try:
        ws.recv()
    except ConnectionClosed:
        left.set()


@contextmanager
def _silent_listener(accepted: threading.Event, left: threading.Event) -> Iterator[int]:
    """An unrelated listener on a loopback port, which the block gets: see :func:`_say_nothing`.

    *accepted* is set when it has taken a connection, *left* when the
    other side has closed one.  Leaving the block closes its socket,
    stops and joins its serving loop and closes the loop's wake-up
    channel, also when the loop never started.
    """
    listener = serve(partial(_say_nothing, accepted, left), "127.0.0.1", 0)
    serving = threading.Thread(target=listener.serve_forever, daemon=True)
    try:
        serving.start()
        yield listener.socket.getsockname()[1]
    finally:
        listener.socket.close()
        _release_server(listener, serving)
        assert not serving.is_alive(), "the listener's serving loop never stopped"


def test_a_handshake_that_never_completes_is_given_up_and_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launcher: Playwright
) -> None:
    """B/S2-F3: an open socket that never authenticates does not hold the connection for good.

    A stale ``bridge-config.json`` names a port where an unrelated listener
    accepts the connection and sends no challenge.  ``connect()`` leaves an
    open socket alone and only a close scheduled a retry, so the extension
    stayed there whatever KISS published later.  A socket now has a
    handshake deadline, after which it is closed and the usual retry
    re-reads the config.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "kiss_home"))
    accepted, left = threading.Event(), threading.Event()
    with _silent_listener(accepted, left) as port:
        stale = {"port": port, "token": "stale"}
        (install_extension() / CONFIG_FILE_NAME).write_text(json.dumps(stale), encoding="utf-8")
        bridge = ChromeBridge(write_config=True)
        try:
            with _chromium(launcher, tmp_path / "profile"):
                assert accepted.wait(60), "the extension never reached the stale listener"
                bridge.start(takeover=True)  # KISS publishes; the listener still holds the socket
                assert bridge.wait_for_extension(120), "the extension stayed with the listener"
                assert left.wait(30), "the stalled socket was left open"
        finally:
            bridge.stop()


@pytest.mark.slow
def test_a_live_connection_follows_the_bridge_the_config_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launcher: Playwright
) -> None:
    """B/S2-F2: a daemon that takes the config over gets the browser from a live CLI bridge.

    The config was read on connection attempts only, and an authenticated
    socket makes none: the extension stayed with the CLI run's bridge for
    as long as that process ran.  The keepalive now re-reads the file and
    gives the socket up when its token is another bridge's.  The handles
    of the old connection die with it: the next bridge numbers its
    commands from 1 again.
    """
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "kiss_home"))
    cli, daemon = ChromeBridge(write_config=True), ChromeBridge(write_config=True)
    # Chrome is up first, with the config of a bridge that is gone: the deadline of that
    # refused attempt comes due on the CLI run's live connection, which is not its to close.
    with socket.socket() as gone:
        gone.bind(("127.0.0.1", 0))
        stale = {"port": gone.getsockname()[1], "token": "gone"}
    (install_extension() / CONFIG_FILE_NAME).write_text(json.dumps(stale), encoding="utf-8")
    with serving_http(_PageHandler) as httpd:
        url = f"http://127.0.0.1:{httpd.server_address[1]}/"
        try:
            with _chromium(launcher, tmp_path / "profile") as context:
                cli.start(takeover=True)
                assert cli.wait_for_extension(60), "the extension never connected"
                goto_retrying_network_change(context.new_page(), url)
                tab = next(t["id"] for t in cli.call("list_tabs", timeout=30) if t["url"] == url)
                cli.call("evaluate", {"tabId": tab, "script": _CONTROLS % "Save draft"}, 30)
                uid = _uid(cli.call("snapshot", {"tabId": tab}, 30), "Save draft")
                # The file's publisher withdrew it: the bridge this socket has is the only one.
                # A keepalive later the same connection (its handle holds) still serves it.
                (extension_dir() / CONFIG_FILE_NAME).unlink()
                time.sleep(_KEEPALIVE_SECS)
                assert cli.call("click", {"tabId": tab, "uid": uid}, 30).startswith("clicked")
                daemon.start(takeover=True)  # the CLI run stays up and keeps its socket open
                assert daemon.wait_for_extension(120), "the daemon never got the browser"
                closed_by = time.monotonic() + 30
                while cli.extension_connected and time.monotonic() < closed_by:
                    time.sleep(0.1)
                assert not cli.extension_connected, "the CLI run's socket was left open"
                _assert_stale(daemon, tab, uid)
                # The daemon's own snapshot starts the document's handles over.
                own = _uid(daemon.call("snapshot", {"tabId": tab}, 30), "Save draft")
                assert daemon.call("click", {"tabId": tab, "uid": own}, 30).startswith("clicked")
        finally:
            daemon.stop()
            cli.stop()
