# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E test: the daemon knows whether the standalone app's popup window is connected.

The macOS ``kiss-app`` window (``kiss.server.standalone_app``) connects
to the daemon as ``/ws?appWindow=1``.  The daemon counts those
connections and answers ``GET /api/app-window`` with ``{"open": ...}``,
which ``kiss-app`` asks before it sends a running browser a reopen (a
browser without a window would answer that with an empty browser
window).  Other clients do not count, and a reconnect that overlaps
the old connection (a new one opens before the old one closes) never
makes the daemon believe the window is gone.  On macOS the last
connection closing with the page gone (close code 1001) also arms the
quit check for the brand browser under HOME, which the quit test here
exercises with a stand-in browser under a temp HOME; a connection
closing any other way (the daemon's keepalive timed out) does not arm
it, as the page is still there.  A popup that names its window's bounds
(``&bounds=...``) has that window found on the window server's list,
here a stub ``osascript``; once it is off that list the browser is quit
at once, however the connection ended.  The browser a popup runs in is
the one that holds the app's profile as the popup connects (Chromium's
``SingletonLock``, which the stand-in is given here): only that one is
quit for the popup's close, not one started since, whether that one's
own popup has connected or not.  While one popup of a browser is still
being looked up, the windows found for the others are not all it has:
nothing is made of their being closed.

The popup also asks the daemon where the window server has its window
(``GET /api/app-window-position``), to move there when the browser has
lost it.  The daemon tells a page on this machine alone, from the same
stub list, with whether a window larger than its display is to be
fitted (AppKit's word on the displays' desktops, the stub's again).

Not exercised: a thread the daemon cannot start for the lookup or the
quit (``standalone_app._start``).  Only macOS starts them, and there
``RLIMIT_NPROC`` does not starve ``Thread.start``
(``thread_start_can_be_starved``), so no test could bring it about
without a test double.  Nor a requester on another machine that
reaches the daemon directly: the tests have one machine, whose
requests all come over loopback; the visitor a tunnel relays is
refused by the same rule (``RemoteAccessServer._on_this_machine``).
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

import pytest
from websockets.asyncio.client import ClientConnection, connect

import kiss.core.user_config as vc
from kiss.core.config import machine_home
from kiss.server import standalone_app, web_server
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import (
    nproc_limit_lowered_to_one,
    posix_only,
    thread_start_can_be_starved,
    write_sh_stub,
)
from kiss.tests.local_ws import _generate_self_signed_cert
from kiss.tests.server.conftest import (
    find_free_port,
    no_verify_ssl,
    redirect_persistence,
    restore_config_attr,
    restore_persistence,
)
from kiss.tests.server.parallel_agent_harness import restore_env

# The macOS quit of a windowless browser, stood in for with what Linux has as well:
# a shebang script ``ps`` lists under the bundle's path, quit with SIGTERM.
_WINDOWLESS_QUIT = posix_only("a stand-in browser ps lists by its bundle path, quit with SIGTERM")


class TestAppWindowConnection(IsolatedAsyncioTestCase):
    """``/api/app-window`` follows the popup's WebSocket connections."""

    async def asyncSetUp(self) -> None:
        # Each override is undone by a cleanup registered as it is made:
        # unittest runs the cleanups when this setup fails part way, too.
        self.tmpdir = tempfile.mkdtemp(prefix="kiss-app-window-")
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)
        self.addCleanup(restore_persistence, redirect_persistence(self.tmpdir))
        for name in ("CONFIG_DIR", "CONFIG_PATH"):
            self.addCleanup(restore_config_attr, name, vars(vc).get(name))
        vc.CONFIG_DIR = Path(self.tmpdir) / "config"
        vc.CONFIG_PATH = vc.CONFIG_DIR / "config.json"
        self.addCleanup(restore_env, "HOME", os.environ.get("HOME"))
        os.environ["HOME"] = self.tmpdir
        # After the daemon stopped, so its last connections' events are counted.
        self.addCleanup(setattr, standalone_app, "_app_windows", 0)

        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)
        self.port = find_free_port()
        self.ctx = no_verify_ssl()
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=self.port,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    async def _connect(self, query: str = "", path: str = "/ws") -> ClientConnection:
        """Open and authenticate a WebSocket connection to *path* + *query*.

        The connection is closed at the test's end (before the daemon
        stops), whatever the test did with it.
        """
        ws = await connect(f"wss://127.0.0.1:{self.port}{path}{query}", ssl=self.ctx)
        self.addAsyncCleanup(ws.close)
        await ws.send(json.dumps({"type": "auth", "password": ""}))
        resp = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
        self.assertEqual(resp["type"], "auth_ok")
        return ws

    async def _open(self) -> bool | None:
        """What kiss-app learns: :func:`standalone_app.ask_app_window_open` on the daemon.

        Asked at the daemon's plain-HTTP loopback URL from its URL file,
        as kiss-app does (it opens the probe itself, bypassing any proxy).
        """
        url = standalone_app.read_loopback_url(Path(self.tmpdir) / "remote-url.json")
        self.assertIsNotNone(url)
        return await asyncio.to_thread(standalone_app.ask_app_window_open, str(url))

    async def test_popup_connections_are_counted(self) -> None:
        """Open while a marked connection lives; other clients do not count, nor an overlap."""
        self.assertIs(await self._open(), False)
        other = await self._connect()
        self.assertIs(await self._open(), False, "an ordinary client is not the popup")
        popup = await self._connect("?appWindow=1")
        await self._popups(1)
        self.assertIs(await self._open(), True)
        # A reconnect whose new connection opens before the old closes.
        popup2 = await self._connect("?appWindow=1")
        await self._popups(2)
        await popup.close()
        await self._popups(1)
        self.assertIs(await self._open(), True, "the popup is still connected")
        await popup2.close()
        await self._popups(0)
        self.assertIs(await self._open(), False)
        await other.close()
        self.assertIs(await self._open(), False)

    async def _popups(self, count: int) -> None:
        """Wait, at most ten seconds, for the daemon to count *count* popup connections."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 10
        while standalone_app._app_windows != count and loop.time() < deadline:
            await asyncio.sleep(0.02)
        self.assertEqual(standalone_app._app_windows, count)

    async def test_only_a_close_the_page_started_is_the_page_going_away(self) -> None:
        """Code 1001 arms the quit when the page sent it, not when it answers the daemon's close."""
        popup = await self._connect("?appWindow=1")
        await self._popups(1)
        armed = standalone_app._quit_armings
        await popup.close(code=standalone_app.APP_WINDOW_GONE_CLOSE_CODE)
        await self._popups(0)
        self.assertEqual(standalone_app._quit_armings, armed + 1, "the page went away")
        await self._connect("?appWindow=1")
        await self._popups(1)
        armed = standalone_app._quit_armings
        self.server._close_ws_listeners()
        await self._popups(0)
        self.assertEqual(standalone_app._quit_armings, armed, "the daemon closed it: a drop")

    @unittest.skipUnless(web_server.simpleapp, "this release has no Baby TV app")
    async def test_the_popup_showing_baby_tv_is_counted_too(self) -> None:
        """The popup that moved to the Baby TV page holds ``/simpleapp/ws?appWindow=1``."""
        popup = await self._connect("?appWindow=1", "/simpleapp/ws")
        await self._popups(1)
        # What the page sends on it is dropped: it is no call, and gets no answer.
        await popup.send(json.dumps({"method": "screens", "params": {}}))
        with self.assertRaises(TimeoutError):
            await asyncio.wait_for(popup.recv(), timeout=0.5)
        self.assertIs(await self._open(), True)
        armed = standalone_app._quit_armings
        await popup.close(code=standalone_app.APP_WINDOW_GONE_CLOSE_CODE)
        await self._popups(0)
        self.assertEqual(standalone_app._quit_armings, armed + 1, "the page went away")
        # A connection that breaks leaves the page there, connecting again.
        popup = await self._connect("?appWindow=1", "/simpleapp/ws")
        await self._popups(1)
        armed = standalone_app._quit_armings
        popup.transport.abort()
        await self._popups(0)
        self.assertEqual(standalone_app._quit_armings, armed, "a drop")

    async def test_a_failed_service_teardown_still_releases_the_popup(self) -> None:
        """A teardown step that raises (remote views cannot start their thread)
        skips neither the printer's unbinding nor the popup count."""
        if not thread_start_can_be_starved():
            pytest.skip("RLIMIT_NPROC cannot starve Thread.start on this host")
        popup = await self._connect("?appWindow=1")
        await self._popups(1)
        printer = self.server._printer
        with nproc_limit_lowered_to_one():
            await popup.close()
            await self._popups(0)
        self.assertEqual((printer._conn_endpoints, printer._remote_clients), ({}, set()))

    @unittest.skipUnless(platform.system() == "Darwin", "the daemon quits the browser on macOS")
    async def test_the_popup_going_away_quits_the_windowless_browser(self) -> None:
        """The page gone (close code 1001) quits a windowless browser; a drop does not.

        The browser is a stand-in running from the brand bundle under
        this test's HOME (it has no window, like a real one whose popup
        closed).  The popup's connection closing with any other code
        (the daemon's keepalive timed out) leaves it alone: the page is
        still there, maybe minimized, and connects again.  A page gone
        gets a grace period, by when a reloaded one has connected again.
        """
        grace = standalone_app.APP_WINDOW_QUIT_GRACE_SECS
        browser = await self._standin_browser()
        popup = await self._popup()
        await popup.close(code=1000)
        await asyncio.sleep(grace + 1)
        self.assertIsNone(browser.poll(), "a dropped connection quits nothing")
        self.assertIs(await self._open(), False)
        popup = await self._popup()
        # The daemon arms its timer once it has the close, after this moment;
        # the stand-in stamps when the SIGTERM reached it, however late this
        # test sees it gone.
        closing = time.monotonic()
        await popup.close(code=standalone_app.APP_WINDOW_GONE_CLOSE_CODE)
        self.assertEqual(await self._quit(browser, grace + 10), -signal.SIGTERM)
        self.assertGreaterEqual(
            _quit_stamp(browser) - closing, grace, "the page that went away got no grace period",
        )

    @unittest.skipUnless(platform.system() == "Darwin", "the daemon quits the browser on macOS")
    async def test_a_closed_window_quits_the_browser_however_its_connection_ended(self) -> None:
        """The popup's window, found by the bounds it named, is seen to close: no grace, no sweeps.

        A window closed while the daemon was sending to it leaves a
        broken connection, not a page's "going away" (the browser resets
        the connection): a click on the app's icon would open an empty
        browser window for as long as the browser then lived on.  The
        window server is a stub ``osascript`` listing what the test
        writes; the browser a stand-in.  A connection that breaks while
        the window is still listed (minimized: off screen) quits nothing,
        though a second popup was closed before it: one that opened
        while the first, its connection broken, was connecting again,
        both windows being looked up at once (the window server held
        back) and found in whatever order.  Nor is the browser quit
        when the windows found so far are closed, the last one with its
        page going away, while another popup, minimized with its
        connection broken, is still being looked up.
        """
        grace = standalone_app.APP_WINDOW_QUIT_GRACE_SECS
        listing = _stub_window_server(Path(self.tmpdir))
        hold = Path(self.tmpdir) / "hold"
        self.addCleanup(os.environ.__setitem__, "PATH", os.environ["PATH"])
        os.environ["PATH"] = f"{self.tmpdir}{os.pathsep}{os.environ['PATH']}"
        browser = await self._standin_browser()
        minimized = {"11": [0, 0, 1920, 38, 0], "12": [123, 77, 640, 480, 0]}
        listing.write_text(json.dumps(minimized))
        popup = await self._popup(query="&bounds=123,77,640,480")
        await self._found(browser.pid, 12)
        hold.touch()
        popup.transport.abort()
        await self._popups(0)
        listing.write_text(json.dumps(minimized | {"13": [200, 100, 800, 600, 0]}))
        popup = await self._popup(query="&bounds=123,77,640,480")
        second = await self._popup(query="&bounds=200,100,800,600", count=2)
        self.assertEqual(standalone_app._app_browser, (browser.pid, frozenset({12}), 2))
        hold.unlink()
        await self._found(browser.pid, 12, 13)
        listing.write_text(json.dumps(minimized))
        await second.close(code=standalone_app.APP_WINDOW_GONE_CLOSE_CODE)
        await self._popups(1)
        popup.transport.abort()
        await asyncio.sleep(grace + 1)
        self.assertIsNone(browser.poll(), "the first window is still there, minimized")
        popup = await self._popup(query="&bounds=123,77,640,480")
        await self._found(browser.pid, 12, 13)
        third = {"11": minimized["11"], "14": [200, 100, 800, 600, 0]}
        listing.write_text(json.dumps(minimized | third))
        (Path(self.tmpdir) / f"hold-{browser.pid}").touch()
        second = await self._popup(query="&bounds=200,100,800,600", count=2)
        held = await asyncio.to_thread(_held, Path(self.tmpdir))
        self.assertEqual(standalone_app._app_browser, (browser.pid, frozenset({12, 13}), 1))
        second.transport.abort()
        await self._popups(1)
        listing.write_text(json.dumps(third))
        await popup.close(code=standalone_app.APP_WINDOW_GONE_CLOSE_CODE)
        await asyncio.sleep(grace + 1)
        self.assertIsNone(browser.poll(), "a minimized popup was still being looked up")
        held.unlink()
        await self._found(browser.pid, 12, 13, 14)
        popup = await self._popup(query="&bounds=200,100,800,600")
        await self._found(browser.pid, 12, 13, 14)
        listing.write_text(json.dumps({"11": minimized["11"]}))
        aborted = time.monotonic()
        popup.transport.abort()
        # A broken connection has no grace-period quit (that is for a page
        # gone), and the sweeps need strikes many check intervals apart: a
        # SIGTERM within the grace period is the closed window's.
        self.assertEqual(await self._quit(browser, grace + 5), -signal.SIGTERM)
        self.assertLess(
            _quit_stamp(browser) - aborted, grace, "the closed window was not seen closed",
        )

    @unittest.skipUnless(platform.system() == "Darwin", "the daemon quits the browser on macOS")
    async def test_a_browser_started_since_the_popup_connected_is_not_quit_for_its_close(
        self,
    ) -> None:
        """The close of a popup quits the browser that popup ran in, never one started since.

        The user quits the app and starts it again.  By the time the
        daemon gets to the old popup's close, the new browser runs from
        the bundle and holds the profile, with no window on screen and
        its popup not connected yet: it is not the one whose window
        closed, and lives on.  So does one whose popup has connected
        by then and is minimized, its connection broken.  The close of
        its own popup quits it.
        """
        grace = standalone_app.APP_WINDOW_QUIT_GRACE_SECS
        first = await self._standin_browser()
        popup = await self._popup()
        _end(first)
        second = await self._standin_browser()
        await popup.close(code=standalone_app.APP_WINDOW_GONE_CLOSE_CODE)
        await asyncio.sleep(grace + 1.5)
        self.assertIsNone(second.poll(), "quit for the close of another browser's popup")
        old = await self._popup()
        _end(second)
        third = await self._standin_browser()
        popup = await self._popup(count=2)
        popup.transport.abort()
        await self._popups(1)
        await old.close(code=standalone_app.APP_WINDOW_GONE_CLOSE_CODE)
        await asyncio.sleep(grace + 1.5)
        self.assertIsNone(third.poll(), "quit for the close of the popup of the browser before it")
        popup = await self._popup()
        await popup.close(code=standalone_app.APP_WINDOW_GONE_CLOSE_CODE)
        self.assertEqual(await self._quit(third, grace + 5), -signal.SIGTERM)

    @posix_only("a stub osascript under sh, and the profile's SingletonLock link")
    async def test_only_a_page_on_this_machine_is_told_where_its_window_is(self) -> None:
        """``/api/app-window-position`` answers the app's own page, from the window server.

        The page asks at the daemon's loopback URL, the origin it was
        loaded from; this test's process holds the app's profile, as
        the browser does.  A page of another site in a browser here
        (its ``Origin``; after a DNS rebinding its ``Host``) and a
        visitor a tunnel relays are refused before the window server
        is asked: the listing held back for them is still to be taken.
        The window server is asked off the daemon's event loop: while
        a listing is held back the daemon answers another request.
        """
        listing = _stub_window_server(Path(self.tmpdir))
        self.addCleanup(os.environ.__setitem__, "PATH", os.environ["PATH"])
        os.environ["PATH"] = f"{self.tmpdir}{os.pathsep}{os.environ['PATH']}"
        told = standalone_app._separate_spaces
        self.addCleanup(setattr, standalone_app, "_separate_spaces", told)
        standalone_app._separate_spaces = None
        self.addCleanup(_hold_profile(os.getpid()).unlink, missing_ok=True)
        (Path(self.tmpdir) / "spaces").write_text("true")
        listing.write_text(json.dumps({"12": [2414, 235, 640, 480, 1]}))
        url = str(standalone_app.read_loopback_url(Path(self.tmpdir) / "remote-url.json"))
        page = {"Origin": url, "Sec-Fetch-Site": "same-origin"}
        there = {"position": [2414, 235], "fit": True}
        for query in ("?bounds=1447,188,640,480", "?bounds=2414,235,640,480"):
            self.assertEqual(await self._position(url, query, page), (200, there), query)
        nowhere = (200, {"position": None, "fit": False})
        self.assertEqual(await self._position(url, "", page), nowhere, "no bounds named")
        hold = Path(self.tmpdir) / f"hold-{os.getpid()}"
        hold.touch()
        asking = asyncio.create_task(self._position(url, "?bounds=1447,188,640,480", page))
        held = await asyncio.to_thread(_held, Path(self.tmpdir))
        state = urllib.request.Request(f"{url}{standalone_app.APP_WINDOW_API}")
        self.assertEqual((await asyncio.to_thread(_json_answer, state))[0], 200)
        held.unlink()
        self.assertEqual(await asking, (200, there))
        hold.touch()
        for headers in (
            {"Origin": "https://evil.example"},
            {"Host": "evil.example"},
            {"X-Forwarded-For": "203.0.113.9"},
        ):
            status, body = await self._position(url, "?bounds=1447,188,640,480", headers)
            self.assertEqual((status, "position" in body), (403, False), headers)
        self.assertTrue(hold.exists(), "a refused request had the window server asked")

    async def _position(self, url: str, query: str, headers: dict[str, str]) -> tuple[int, Any]:
        """Ask the daemon at *url* where the popup's window is; the status and the JSON answer."""
        request = urllib.request.Request(
            f"{url}{standalone_app.APP_WINDOW_POSITION_API}{query}", headers=headers
        )
        return await asyncio.to_thread(_json_answer, request)

    async def _found(self, pid: int, *numbers: int) -> None:
        """Wait, at most ten seconds, until the daemon found the popups of *pid* in *numbers*."""
        known = (pid, frozenset(numbers), 0)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 10
        while standalone_app._app_browser != known and loop.time() < deadline:
            await asyncio.sleep(0.02)
        self.assertEqual(standalone_app._app_browser, known)

    async def _popup(self, path: str = "/ws", query: str = "", count: int = 1) -> ClientConnection:
        """Connect as the app's popup window at *path*, for the test to close.

        The daemon has counted it (*count* popups by now), and so taken
        its window for not found until it has looked it up.
        """
        popup = await self._connect("?appWindow=1" + query, path)
        await self._popups(count)
        return popup

    async def _standin_browser(self) -> subprocess.Popen[bytes]:
        """Start a stand-in browser from the brand bundle under this test's HOME, without window.

        It holds the app's profile, as a browser does that ``kiss-app`` started.
        """
        bundle = standalone_app.macos_bundle_path()
        exe = bundle / "Contents" / "MacOS" / "Chromium"
        exe.parent.mkdir(parents=True, exist_ok=True)
        _write_standin_browser(exe)
        browser = subprocess.Popen([str(exe)])
        self.addCleanup(_end, browser)
        # First: only the holder of the profile is this home's browser to ``macos_bundle_pid``.
        self.addCleanup(_hold_profile(browser.pid).unlink, missing_ok=True)
        for _ in range(50):
            if standalone_app.macos_bundle_pid(bundle) == browser.pid:
                break
            await asyncio.sleep(0.1)
        self.assertEqual(standalone_app.macos_bundle_pid(bundle), browser.pid)
        self.addCleanup(setattr, standalone_app, "_app_browser", None)
        return browser

    async def _quit(self, browser: subprocess.Popen[bytes], within: float) -> int | None:
        """Wait up to *within* seconds for *browser* to exit; its return code (None: alive)."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + within
        while browser.poll() is None and loop.time() < deadline:
            await asyncio.sleep(0.05)
        return browser.returncode


class _NotTheStateHandler(BaseHTTPRequestHandler):
    """Answer every GET with a 200 whose body is not the app-window state."""

    timeout = 10

    def do_GET(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        """Send a plain-text body."""
        body = b"no state here"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Silence the default per-request stderr logging."""


def test_a_peer_that_does_not_answer_gives_no_verdict() -> None:
    """kiss-app gets None (not False) from a peer that answers nothing, or no JSON state."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as silent:
        # Listening, never accepting: the connect completes, no answer comes.
        silent.bind(("127.0.0.1", 0))
        silent.listen(1)
        url = f"http://127.0.0.1:{silent.getsockname()[1]}/"
        started = time.monotonic()
        assert standalone_app.ask_app_window_open(url, timeout=1) is None
        assert time.monotonic() - started < 30, "the probe's deadline did not hold"
    with ThreadingHTTPServer(("127.0.0.1", 0), _NotTheStateHandler) as peer:
        peer.socket.settimeout(0.5)
        thread = threading.Thread(target=peer.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{peer.server_port}/"
            assert standalone_app.ask_app_window_open(url, timeout=5) is None
        finally:
            peer.shutdown()
            thread.join(timeout=5)


def _json_answer(request: urllib.request.Request) -> tuple[int, Any]:
    """Send *request* past any proxy; return the status and the JSON body of the answer."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=10) as answer:
            return answer.status, json.loads(answer.read())
    except urllib.error.HTTPError as refusal:
        with refusal:
            return refusal.code, json.loads(refusal.read())


def _end(browser: subprocess.Popen[bytes]) -> None:
    """Kill *browser* if it still runs, and reap it."""
    if browser.poll() is None:
        browser.kill()
    browser.wait()


def _app_browser_command(exe: Path | str) -> str:
    """The command line ``ps`` lists for the app's browser run from *exe*.

    The executable's path, then the profile it runs on as ``kiss-app``
    names it, which is how the daemon tells its own browser from the
    one another home started from the same bundle.
    """
    profile = machine_home() / standalone_app.PROFILE_DIR_NAME
    return f"{exe} --user-data-dir={profile} --profile-directory=app"


# The stand-in browser: it sleeps, and on SIGTERM writes ``time.monotonic()``
# (one clock for every process of the machine) to the file $KISS_QUIT_STAMP
# names, then dies of the signal.
_STANDIN_BROWSER = """
import os, signal, time
def stamp_and_die(number, frame):
    with open(os.environ["KISS_QUIT_STAMP"], "w") as stamp:
        stamp.write(repr(time.monotonic()))
    signal.signal(number, signal.SIG_DFL)
    os.kill(os.getpid(), number)
signal.signal(signal.SIGTERM, stamp_and_die)
time.sleep(300)
"""


def _write_standin_browser(exe: Path) -> None:
    """Write a script to *exe* that runs under the command line of the app's browser.

    It is this test's Python reading :data:`_STANDIN_BROWSER` from its
    stdin, so ``ps`` lists the browser's command line and nothing
    after it; ``PYTHONHOME`` finds the standard library, which the
    browser's argv[0] does not lead to.  It stamps ``<exe>.quit``
    (:func:`_quit_stamp`).
    """
    Path(f"{exe}.py").write_text(_STANDIN_BROWSER)
    exe.write_text(
        "#!/bin/bash\n"
        f'export PYTHONHOME={shlex.quote(sys.base_prefix)} KISS_QUIT_STAMP="$0.quit"\n'
        f'exec -a "{_app_browser_command("$0")}" {shlex.quote(os.path.realpath(sys.executable))}'
        ' < "$0.py"\n'
    )
    exe.chmod(0o755)


def _quit_stamp(browser: subprocess.Popen[bytes]) -> float:
    """Return the ``time.monotonic()`` at which the stand-in *browser* got its SIGTERM."""
    args = browser.args
    assert isinstance(args, list), args  # started as ``[exe]``
    return float(Path(f"{args[0]}.quit").read_text())


def _hold_profile(pid: int) -> Path:
    """Make *pid* the browser of the app's profile; return the ``SingletonLock`` that names it."""
    lock = machine_home() / standalone_app.PROFILE_DIR_NAME / "SingletonLock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.unlink(missing_ok=True)
    lock.symlink_to(f"testhost-{pid}")
    return lock


def _stub_window_server(bin_dir: Path) -> Path:
    """Put a stub ``osascript`` into *bin_dir*; return the file it lists a browser's windows from.

    The stub answers :func:`standalone_app.macos_windows` with the
    file's content (JSON: window number to bounds and on-screen flag),
    once no file ``hold`` is in *bin_dir*, and the count of windows on
    screen with 0.  A file ``hold-<pid>`` there holds back one listing
    alone, the next of that browser's windows (not one still under
    way for another browser): that one renames the file ``held`` and
    answers once it is gone (:func:`_held`).  Whether each display has
    its own desktops (:func:`standalone_app.macos_separate_spaces`) it
    answers with the content of the file ``spaces`` there, and fails
    without one.
    """
    listing = bin_dir / "windows.json"
    hold, held, spaces = (
        shlex.quote(str(bin_dir / name)) for name in ("hold", "held", "spaces")
    )
    answer = (
        f'case "$4" in *OptionAll*) while [ -e {hold} ]; do sleep 0.05; done; '
        f'if mv {hold}-"$5" {held} 2>/dev/null; then while [ -e {held} ]; do sleep 0.05; done; fi; '
        f"cat {shlex.quote(str(listing))} ;; "
        f"*SeparateSpaces*) cat {spaces} ;; *) echo 0 ;; esac\n"
    )
    write_sh_stub(bin_dir / "osascript", answer)
    return listing


def _held(bin_dir: Path) -> Path:
    """Wait, at most ten seconds, until the stub in *bin_dir* holds a listing back; its file."""
    held = bin_dir / "held"
    deadline = time.monotonic() + 10
    while not held.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert held.exists(), "no listing took the hold"
    return held


@pytest.fixture
def windowless_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Path, subprocess.Popen[bytes]]]:
    """A stand-in browser running from a bundle under ``tmp_path``, with no window on screen.

    Its argv[0] is the bundle's executable, as ``ps`` shows a real
    one; a stub ``osascript`` first on ``PATH`` answers the window
    count with 0.  It holds the app's profile.  The popup count is
    left at 0 afterwards, and no browser known.  HOME is the test's:
    what a popup's event arms on macOS looks for the brand bundle
    there, not for the user's app.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "osascript").write_text("#!/bin/sh\necho 0\n")
    (bin_dir / "osascript").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path))
    bundle = tmp_path / "Brand.app"
    exe = bundle / "Contents" / "MacOS" / "Chromium"
    exe.parent.mkdir(parents=True)
    _write_standin_browser(exe)
    browser = subprocess.Popen([str(exe)])
    lock = _hold_profile(browser.pid)
    try:
        deadline = time.monotonic() + 10
        while standalone_app.macos_bundle_pid(bundle) != browser.pid:
            assert time.monotonic() < deadline, "ps never listed the stand-in browser"
            time.sleep(0.1)
        yield bundle, browser
    finally:
        if browser.poll() is None:
            browser.kill()
        browser.wait()
        lock.unlink(missing_ok=True)
        standalone_app._app_windows = 0
        standalone_app._app_browser = None


@_WINDOWLESS_QUIT
def test_a_popup_connecting_after_the_windowless_check_is_not_quit(
    windowless_browser: tuple[Path, subprocess.Popen[bytes]],
) -> None:
    """The quit decides against the popup count under the lock the connections update.

    The quit (the timer's :func:`standalone_app.quit_closed_app`) is
    held, by a profile hook, once ``windowless_app_pid`` has named the
    browser; the popup connects meanwhile; the browser must live on.
    """
    bundle, browser = windowless_browser
    named = threading.Event()
    popup_connected = threading.Event()
    outcome: list[bool] = []

    def hold_once_named(frame: Any, event: str, arg: Any) -> None:
        if event == "return" and frame.f_code is standalone_app.windowless_app_pid.__code__:
            named.set()
            popup_connected.wait(10)

    def quit_from_the_timer() -> None:
        sys.setprofile(hold_once_named)
        outcome.append(standalone_app.quit_closed_app(bundle))

    timer = threading.Thread(target=quit_from_the_timer)
    timer.start()
    assert named.wait(10)
    assert standalone_app.app_window_event("open")  # the popup connects (a reload came back)
    popup_connected.set()
    timer.join(10)
    assert outcome == [False]
    assert browser.poll() is None, "the browser was quit with its popup connected"
    assert standalone_app.app_window_event("closing")
    assert standalone_app.quit_closed_app(bundle)  # no popup any more: quit
    browser.wait(10)
    assert browser.returncode == -signal.SIGTERM


@_WINDOWLESS_QUIT
def test_a_quit_timer_armed_before_a_later_close_does_not_act(
    windowless_browser: tuple[Path, subprocess.Popen[bytes]],
) -> None:
    """Only the latest close's timer may quit: an older one would cut a later reload's grace short.

    Two reloads in a row arm two timers; the first one's deadline
    falls inside the second reload's grace period, with the popup
    between connections (and off screen when minimized).  Nor may a
    timer act once the popup connected again: that connection dropped
    (the keepalive timed out), the page is still there, minimized.
    """
    bundle, browser = windowless_browser
    assert standalone_app.app_window_event("open")
    assert standalone_app.app_window_event("closing")  # reload 1: the first timer is armed
    first = standalone_app._quit_armings
    assert standalone_app.app_window_event("open")
    assert standalone_app.app_window_event("dropped")
    assert not standalone_app.quit_closed_app(bundle, armed=first)
    assert browser.poll() is None, "the first timer quit a browser whose page was still there"
    assert standalone_app.app_window_event("open")
    assert standalone_app.app_window_event("closing")  # reload 2: a second timer
    assert not standalone_app.quit_closed_app(bundle, armed=first)
    assert browser.poll() is None, "the first timer quit the browser inside the second grace"
    assert standalone_app.quit_closed_app(bundle, armed=standalone_app._quit_armings)
    browser.wait(10)
    assert browser.returncode == -signal.SIGTERM


def _popup_connects(bounds: tuple[int, int, int, int] | None) -> None:
    """The ``open`` event of a popup of the browser that holds the app's profile now.

    What macOS alone adds to the event is done here on other systems.
    """
    browser = standalone_app.app_browser_pid()
    assert standalone_app.app_window_event("open", bounds, browser)
    if platform.system() != "Darwin" and browser is not None:
        with standalone_app._app_lock:
            standalone_app._note_popup(browser, bounds)


def _known(pid: int, numbers: frozenset[int] | None) -> None:
    """Wait, at most ten seconds, until every popup of *pid* is looked up, with *numbers* known."""
    deadline = time.monotonic() + 10
    while standalone_app._app_browser != (pid, numbers, 0) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert standalone_app._app_browser == (pid, numbers, 0)


@_WINDOWLESS_QUIT
def test_the_windows_found_for_the_popups_keep_the_browser_until_they_are_closed(
    windowless_browser: tuple[Path, subprocess.Popen[bytes]], tmp_path: Path
) -> None:
    """A popup's window is known by its number: found by its bounds, closed once not listed.

    The window server (a stub) lists one of Chromium's helper windows
    and whatever else the test writes.  No window is found by bounds
    that none or two have, nor in a list that is not one.  A popup
    connecting while no browser holds the app's profile tells nothing.
    One popup of the profile's browser that is not found, or named no
    bounds, leaves that browser's windows unknown, whatever was or is
    found for its other popups: nothing is seen to close.  The windows
    of the next browser (here the same one, after this test's own
    process held the profile) add up over its popups, and a lookup for
    the browser before it changes nothing.  The browser lives on while
    a popup is connected or being looked up (though the windows found
    for its others are closed, the last with its page going away),
    while a window found is listed (minimized: off screen; neither its
    page going away nor any number of sweeps counts against it), while
    another window is on screen and while the window server gives no
    list; then the first sweep quits it, but not a quit armed for
    another browser.
    """
    bundle, browser = windowless_browser
    listing = _stub_window_server(tmp_path / "bin")
    hold = tmp_path / "bin" / "hold"
    helper = {"11": [0, 0, 1920, 38, 0]}
    bounds, other = (123, 77, 640, 480), (200, 100, 800, 600)
    minimized = json.dumps(helper | {"12": [*bounds, 0]})
    second = helper | {"13": [*other, 0]}
    twice = helper | {"12": [*bounds, 1], "13": [*bounds, 0]}
    for listed in ("", "0", '{"12": 5}', '{"12": []}', json.dumps(helper), json.dumps(twice)):
        listing.write_text(listed)
        assert standalone_app.find_app_window(browser.pid, bounds) is None, listed
    listing.write_text(json.dumps(helper | {"12": [123.5, 77, 640, 480, 0]}))  # on a half point
    assert standalone_app.find_app_window(browser.pid, bounds) == 12
    _hold_profile(browser.pid).unlink()
    _popup_connects(bounds)
    assert standalone_app._app_browser is None, "the popup of some other browser"
    assert not standalone_app.quit_closed_window(bundle), "no browser known"
    assert standalone_app.app_window_event("dropped")
    # A popup that is not found: the window server answers once its window has moved.
    _hold_profile(browser.pid)
    hold.touch()
    _popup_connects(bounds)
    assert standalone_app._app_browser == (browser.pid, frozenset(), 1)
    listing.write_text(json.dumps(helper | {"12": [*other, 0]}))
    hold.unlink()
    _known(browser.pid, None)
    listing.write_text(minimized)
    _popup_connects(bounds)
    _known(browser.pid, None)  # found, but the first popup's window is not known
    assert standalone_app.app_window_event("dropped")
    assert standalone_app.app_window_event("dropped")
    listing.write_text(json.dumps(helper))
    assert not standalone_app.quit_closed_window(bundle), "its windows are not known"
    # Another browser held the profile (this test's own process stands in for it).  The window
    # found for its popup was not all it had once another one connected that named no bounds.
    # A third popup of its is still being looked up as this browser's connects.
    listing.write_text(json.dumps(second | {"12": [*bounds, 0]}))
    _hold_profile(os.getpid())
    _popup_connects(other)
    _known(os.getpid(), frozenset({13}))
    _popup_connects(None)
    assert standalone_app._app_browser == (os.getpid(), None, 0), "it named no bounds"
    hold.touch()
    _popup_connects(other)
    assert standalone_app._app_browser == (os.getpid(), None, 1)
    _hold_profile(browser.pid)
    _popup_connects(bounds)
    assert standalone_app._app_browser == (browser.pid, frozenset(), 1)
    for _ in range(3):  # the popups of the browser before
        assert standalone_app.app_window_event("dropped")
    hold.unlink()
    _known(browser.pid, frozenset({12}))
    # Its second popup, opened while the first was minimized, is still being looked up (the
    # window server slow to answer) when its connection breaks and the first one closes with
    # its page: the first one's window is gone, but the windows found are not all there are.
    (tmp_path / "bin" / f"hold-{browser.pid}").touch()
    _popup_connects(other)
    held = _held(tmp_path / "bin")
    assert standalone_app._app_browser == (browser.pid, frozenset({12}), 1)
    listing.write_text(json.dumps(second))
    assert not standalone_app.quit_closed_window(bundle), "the popups are connected"
    assert standalone_app.app_window_event("dropped")
    assert standalone_app.app_window_event("closing")
    assert not standalone_app.quit_closed_window(bundle), "a popup is still being looked up"
    assert not standalone_app.quit_closed_app(bundle), "a popup is still being looked up"
    held.unlink()
    _known(browser.pid, frozenset({12, 13}))
    on_screen = json.dumps(helper | {"14": [0, 0, 800, 600, 1]})
    for listed in (minimized, on_screen, ""):
        listing.write_text(listed)
        assert not standalone_app.quit_closed_window(bundle), listed
    listing.write_text(minimized)
    assert not standalone_app.quit_closed_app(bundle), "its page gone, slow to connect again"
    for _ in range(standalone_app.APP_WINDOW_SWEEP_STRIKES + 1):
        assert not standalone_app.sweep_windowless_app(bundle), "the window is there"
    listing.write_text(json.dumps(helper))
    assert not standalone_app.quit_closed_window(tmp_path / "Other.app"), "not that browser's"
    earlier = standalone_app._quit_armings - 1
    assert not standalone_app.quit_closed_window(bundle, earlier), "an earlier arming"
    assert not standalone_app.quit_closed_window(bundle, pid=browser.pid + 1), "started since"
    assert not standalone_app.quit_closed_app(bundle, pid=browser.pid + 1), "started since"
    assert browser.poll() is None
    assert standalone_app.sweep_windowless_app(bundle)
    browser.wait(10)
    assert browser.returncode == -signal.SIGTERM


@_WINDOWLESS_QUIT
def test_the_popup_is_told_where_the_window_server_has_its_window(
    windowless_browser: tuple[Path, subprocess.Popen[bytes]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The popup's place is that of the one window on screen with the size its page reads.

    The window server (a stub) lists one of Chromium's helper windows
    and what the test writes.  A window where the page reads it is not
    lost: the answer is the page's own position, whatever else has the
    size.  A window off screen (minimized, on another desktop), one
    shown smaller (Mission Control) and one of two of the size tell
    nothing; nor does a window server that gives no list, or a profile
    no browser holds.  With the position goes whether a window larger
    than its display is to be fitted into it: where each display has
    its own desktops, which AppKit (the stub's file ``spaces``) is
    asked until it has told once.  A query that names no bounds, or
    bounds no window has, gets no position and nothing to fit.
    """
    _bundle, browser = windowless_browser
    listing = _stub_window_server(tmp_path / "bin")
    monkeypatch.setattr(standalone_app, "_separate_spaces", None)
    helper: dict[str, list[float]] = {"11": [0, 0, 1920, 38, 0]}
    read = (1447, 188, 640, 480)
    there: list[float] = [2414, 235, 640, 480, 1]
    places: list[tuple[dict[str, list[float]], tuple[int, int] | None]] = [
        ({"12": there}, (2414, 235)),
        ({"12": [2414.5, 235, 641, 479, 1]}, (2414, 235)),  # each edge within a point
        ({"12": [1446.5, 187, 640, 480, 1]}, (1447, 188)),  # where the page reads it
        ({"12": [*read, 1], "13": there}, (1447, 188)),
        ({}, None),
        ({"12": [2414, 235, 640, 480, 0]}, None),
        ({"12": [2414, 235, 480, 360, 1]}, None),
        ({"12": [2414, 235, 642, 480, 1]}, None),
        ({"12": there, "13": [300, 300, 640, 480, 1]}, None),
    ]
    for listed, place in places:
        listing.write_text(json.dumps(helper | listed))
        assert standalone_app.app_window_position(read) == place, listed
    listing.write_text("")
    assert standalone_app.app_window_position(read) is None, "the window server gives no list"
    listing.write_text(json.dumps(helper | {"12": there}))
    query = "bounds=1447,188,640,480"
    spaces = tmp_path / "bin" / "spaces"
    lost = {"position": (2414, 235), "fit": False}
    assert standalone_app.app_window_position_answer(query) == lost, "AppKit does not tell"
    spaces.write_text("neither")
    assert not standalone_app.macos_separate_spaces()
    spaces.write_text("true\n")
    assert standalone_app.app_window_position_answer(query) == lost | {"fit": True}
    spaces.write_text("false\n")
    assert standalone_app.macos_separate_spaces(), "told once: the setting changes at a login"
    monkeypatch.setattr(standalone_app, "_separate_spaces", None)
    assert standalone_app.app_window_position_answer(query) == lost, "shared desktops"
    spaces.write_text("true\n")
    assert not standalone_app.macos_separate_spaces(), "told once"
    monkeypatch.setattr(standalone_app, "_separate_spaces", True)
    for unknown in ("", "bounds=1447,188,640", "bounds=a,b,c,d", "bounds=9,9,9,9"):
        told = standalone_app.app_window_position_answer(unknown)
        assert told == {"position": None, "fit": False}, unknown
    _hold_profile(browser.pid).unlink()
    assert standalone_app.app_window_position(read) is None, "no browser holds the profile"
