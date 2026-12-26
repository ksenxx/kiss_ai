# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: the browser-tab service and default-browser resolution.

This module exercises the daemon-side pieces: address-bar normalisation,
resolving the machine's default browser from real ``.desktop`` files and
``$BROWSER``/``$KISS_BROWSER``, the ``browser*`` daemon commands driving
a real browser through :class:`AgentServer`, the error paths
(unreachable URL, a "browser" that exits at once), wheel/paste input,
what a finger's drag would scroll, hiding a viewer, a viewer
disconnecting, shutdown with pages still open, the tab of a page handed
to the user and its take-over by an agent, and the scale of the
picture: frames with the pixels of the viewer's screen, from a browser
nobody can look at (headed on Xvfb, headless) and from one on a
desktop.  The DevTools endpoint an agent drives such a page through
has a module of its own, ``test_cdp_relay``.

The macOS (``NSWorkspace``) and Windows (registry) probes cannot run on
a Linux CI host; they are exercised only through their shared helpers.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import contextlib
import ctypes
import errno
import functools
import gc
import http.server
import io
import json
import os
import select
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.request
import weakref
from collections.abc import Callable, Coroutine, Iterable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from PIL import Image, ImageChops, ImageStat
from playwright._impl._transport import PipeTransport
from playwright.async_api import CDPSession

from kiss.agents.sorcar import web_stealth
from kiss.core import default_browser as db
from kiss.core.browser_handoff import (
    BROWSER_TAB,
    is_headless_environment,
    open_for_user,
    set_browser_tab_opener,
)
from kiss.core.processes import kill_process_tree, popen_process_group, run_process_group
from kiss.core.tool_interrupt import ToolCallInterrupted
from kiss.server.browser_tab import (
    _ATTACH_TIMEOUT,
    _CALL_TIMEOUT,
    _CAST_RETRY_MAX,
    _CLOSE_TIMEOUT,
    _INTERRUPT_PROBE_TIMEOUT,
    _MAX_VIEWPORT_SIDE,
    _MIN_FRAME_INTERVAL,
    _OPEN_TIMEOUT,
    _TEARDOWN_TIMEOUT,
    _VIEW_RESTORES,
    BrowserTabService,
    _attach_cdp,
    _dispatch,
    _is_picture_of,
    _key_params,
    _mouse_params,
    _stop_driver,
    home_url,
    launch_failure_summary,
    normalize_url,
)
from kiss.server.cdp_relay import CdpRelay
from kiss.server.server import AgentServer
from kiss.server.standalone_app import (
    _PLAYWRIGHT_LOOKUP,
    PLAYWRIGHT_TIMEOUT_SECS,
    playwright_chromium,
)
from kiss.tests.conftest import (
    no_descriptor_left,
    nproc_limit_lowered_to_one,
    thread_start_can_be_starved,
    wait_for,
)
from kiss.tests.server._memory_printer import MemoryPrinter
from kiss.tests.server.conftest import wait_value as _wait  # the name its importers use
from kiss.tests.server.frame_picture import picture
from kiss.tests.server.pause import Pause, Pauses, any_call, noted_on, stop_once
from kiss.tests.server.two_client_harness import TwoClientHarness

# The Chromium of the revision the installed playwright package runs, wherever
# PLAYWRIGHT_BROWSERS_PATH puts it (None when it is not installed).
_PLAYWRIGHT_CHROMIUM = playwright_chromium()
# Still imported by the browser suites that skip on the default cache folder.
_PLAYWRIGHT_CACHE = Path.home() / ".cache" / "ms-playwright"


class ConnPrinter(MemoryPrinter):
    """A :class:`MemoryPrinter` that also keeps per-connection (``connId``) events."""

    def broadcast(self, event: dict[str, Any]) -> None:
        if event.get("connId"):
            self.emitted.append(event)
            return
        super().broadcast(event)


def _events(printer: MemoryPrinter, kind: str, **match: Any) -> list[dict[str, Any]]:
    return [
        e
        for e in list(printer.emitted)
        if e["type"] == kind and all(e.get(k) == v for k, v in match.items())
    ]


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_normalize_url_and_home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KISS_BROWSER_HOME", raising=False)
    assert home_url() == "https://www.google.com"
    assert normalize_url("") == "https://www.google.com"
    monkeypatch.setenv("KISS_BROWSER_HOME", "http://intranet/")
    assert normalize_url("   ") == "http://intranet/"
    assert normalize_url("https://example.com/x?y=1") == "https://example.com/x?y=1"
    assert normalize_url("about:blank") == "about:blank"
    assert normalize_url("example.com") == "https://example.com"
    assert normalize_url("docs.python.org/3/") == "https://docs.python.org/3/"
    # A local server has no certificate, like a LAN address.
    assert normalize_url("localhost:8080/app") == "http://localhost:8080/app"
    assert normalize_url("localhost") == "http://localhost"
    assert normalize_url("192.168.1.10:3000") == "http://192.168.1.10:3000"
    assert normalize_url("localhost.example.com") == "https://localhost.example.com"
    assert normalize_url("kiss sorcar agent") == (
        "https://www.google.com/search?q=kiss%20sorcar%20agent"
    )
    assert normalize_url("what is cdp") == "https://www.google.com/search?q=what%20is%20cdp"
    # A query or a fragment can follow the host directly, a port too.
    assert normalize_url("example.com?x=1") == "https://example.com?x=1"
    assert normalize_url("example.com#section") == "https://example.com#section"
    assert normalize_url("example.com:443?token=s") == "https://example.com:443?token=s"
    # A scheme is one only where the text starts: not a URL in a query, nor one among words.
    assert normalize_url("example.com/?next=https://other.example") == (
        "https://example.com/?next=https://other.example"
    )
    assert normalize_url("how to use https://example.com") == (
        "https://www.google.com/search?q=how%20to%20use%20https%3A//example.com"
    )
    assert normalize_url("HTTP://Example.com") == "HTTP://Example.com"
    assert normalize_url("view-source:https://example.com") == "view-source:https://example.com"


def test_key_and_mouse_translation() -> None:
    down = _key_params({"action": "down", "key": "a", "code": "KeyA", "keyCode": 65})
    assert down["type"] == "keyDown" and down["text"] == "a" and down["unmodifiedText"] == "a"
    assert down["windowsVirtualKeyCode"] == 65 and down["modifiers"] == 0
    enter = _key_params({"action": "down", "key": "Enter", "code": "Enter", "keyCode": 13})
    assert enter["type"] == "keyDown" and enter["text"] == "\r"
    arrow = _key_params({"action": "down", "key": "ArrowLeft", "code": "ArrowLeft", "keyCode": 37})
    assert arrow["type"] == "rawKeyDown" and "text" not in arrow
    # A shortcut sends no text (Ctrl+A must select all, not type "a").
    ctrl_a = _key_params(
        {"action": "down", "key": "a", "code": "KeyA", "keyCode": 65, "ctrl": True}
    )
    assert ctrl_a["type"] == "rawKeyDown" and ctrl_a["modifiers"] == 2
    up = _key_params({"action": "up", "key": "a", "keyCode": 65, "shift": True, "repeat": True})
    assert up["type"] == "keyUp" and up["modifiers"] == 8 and up["autoRepeat"] is True
    assert (
        _key_params({"action": "down", "key": "b", "keyCode": None})["windowsVirtualKeyCode"] == 0
    )

    press = _mouse_params(
        {
            "action": "mousePressed",
            "x": 10.5,
            "y": 20,
            "button": "left",
            "buttons": 1,
            "clickCount": 2,
            "alt": True,
            "meta": True,
        }
    )
    assert press == {
        "type": "mousePressed",
        "x": 10.5,
        "y": 20.0,
        "button": "left",
        "buttons": 1,
        "clickCount": 2,
        "modifiers": 5,
    }
    wheel = _mouse_params({"action": "mouseWheel", "x": 1, "y": 2, "deltaY": 120})
    assert wheel["deltaX"] == 0.0 and wheel["deltaY"] == 120.0 and wheel["button"] == "none"
    assert "deltaX" not in _mouse_params({})
    # A page drawn enlarged takes the position in the pixels of its picture,
    # the distance a wheel scrolls in CSS pixels as ever.
    wheel = _mouse_params({"action": "mouseWheel", "x": 1, "y": 2, "deltaY": 120}, 2.5)
    assert (wheel["x"], wheel["y"], wheel["deltaY"]) == (2.5, 5.0, 120.0)


def _jpeg(width: int, height: int, **how: Any) -> str:
    """A JPEG picture of *width* x *height* pixels, in base64 as a screencast frame carries it."""
    encoded = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(encoded, "JPEG", **how)
    return base64.b64encode(encoded.getvalue()).decode()


def test_a_picture_is_told_from_one_of_another_view() -> None:
    # A view of 948x1644, and its picture as Chrome scales it down for a smaller viewer.
    assert _is_picture_of(_jpeg(948, 1644), (948, 1644))
    assert _is_picture_of(_jpeg(474, 822, progressive=True), (948, 1644))
    assert _is_picture_of(_jpeg(547, 949), (948, 1644))
    # Pictures of the view before, which Chrome sent as that view's and as one of 554x735
    # (Chrome 158 on a Mac, 30 Nov 2026).
    assert not _is_picture_of(_jpeg(948, 1394), (948, 1644))
    assert not _is_picture_of(_jpeg(495, 735), (554, 735))
    # A picture that tells its size after its first 3 kB is taken for the view's.
    assert _is_picture_of(_jpeg(948, 1394, comment=b"c" * 5000), (948, 1644))


# Playwright's message for a Chrome whose update left no framework to load
# (kiss-web-stderr.log, 2026-11-03), command line shortened.
_FRAMEWORK = (
    "/Applications/Google Chrome.app/Contents/MacOS/../Frameworks/"
    "Google Chrome Framework.framework/Versions/156.0.8078.80/Google Chrome Framework"
)
_LAUNCH_LINE = "<launching> /Applications/Google Chrome.app/Contents/MacOS/Google Chrome --headless"
_CHROME_ABORT_MESSAGE = "\n".join(
    [
        "BrowserType.launch_persistent_context: Failed to launch the browser process.",
        "Browser logs:",
        "",
        _LAUNCH_LINE,
        "<launched> pid=83207",
        f"[pid=83207][err] dlopen {_FRAMEWORK}: dlopen({_FRAMEWORK}, 0x0105): tried: "
        f"'{_FRAMEWORK}' (no such file), '/System/Volumes/Preboot/Cryptexes/OS{_FRAMEWORK}' "
        "(no such file)",
        "[pid=83207] <process did exit: exitCode=null, signal=SIGABRT>",
        "[pid=83207] starting temporary directories cleanup",
        "Call log:",
        f"  - {_LAUNCH_LINE}",
        "  - <launched> pid=83207",
        f"  - [pid=83207][err] dlopen {_FRAMEWORK} (no such file)",
        "  - [pid=83207] <process did exit: exitCode=null, signal=SIGABRT>",
        "  - [pid=83207] <gracefully close end>",
        "",
    ]
)


def test_launch_failure_summary() -> None:
    """The headline, the browser's own complaint and its exit; no command line, no call log."""
    lines = launch_failure_summary(Exception(_CHROME_ABORT_MESSAGE)).split("\n")
    assert lines[0] == "Failed to launch the browser process."
    assert lines[1].startswith("dlopen /Applications/Google Chrome.app") and len(lines[1]) <= 300
    assert lines[2] == "<process did exit: exitCode=null, signal=SIGABRT>"
    assert len(lines) == 3
    # A message without browser output keeps its headline only; no message, no text.
    missing = RuntimeError("BrowserType.launch: Executable doesn't exist at /x\nCall log:\n  - a")
    assert launch_failure_summary(missing) == "Executable doesn't exist at /x"
    assert launch_failure_summary(TimeoutError()) == ""
    # Only Playwright's ``Class.method: `` prefix goes; a file name stays.
    denied = RuntimeError("chrome.exe: Access is denied.")
    assert launch_failure_summary(denied) == "chrome.exe: Access is denied."


# ---------------------------------------------------------------------------
# Default-browser resolution (Linux probes with real files and scripts)
# ---------------------------------------------------------------------------


def _fake_binary(directory: Path, name: str, body: str = "#!/bin/sh\nexit 0\n") -> Path:
    path = directory / name
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _desktop_quoted(path: Path) -> str:
    """*path* as one argument of a desktop entry's ``Exec=`` line: quoted, with its escapes."""
    escaped = "".join("\\" + char if char in '"`$\\' else char for char in str(path))
    return f'"{escaped}"'


@pytest.mark.skipif(sys.platform != "linux", reason="Linux .desktop / xdg probes")
def test_default_browser_resolution_linux(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Under a directory with a space in its name, as a temp root may have:
    # each path below is quoted for what reads it.
    tmp_path = tmp_path / "KISS builds"
    tmp_path.mkdir()
    bindir = tmp_path / "bin"
    bindir.mkdir()
    chromium = _fake_binary(bindir, "fake-chromium")
    firefox = _fake_binary(bindir, "firefox")
    apps = tmp_path / "share" / "applications"
    apps.mkdir(parents=True)
    (apps / "my-browser.desktop").write_text(
        "[Desktop Entry]\nName=My Browser\n"
        f"Exec=env GTK_USE_PORTAL=1 {_desktop_quoted(chromium)} --profile-directory=Default %U\n"
    )
    (apps / "ff.desktop").write_text(f"[Desktop Entry]\nExec={_desktop_quoted(firefox)} %u\n")
    # A fake xdg-settings names the .desktop file, as the real one does.
    desktop_choice = tmp_path / "choice.txt"
    # (shell builtins only: PATH holds nothing but this directory)
    choice = shlex.quote(str(desktop_choice))
    _fake_binary(bindir, "xdg-settings", f'#!/bin/sh\nread line < {choice}; echo "$line"\n')
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.setenv("XDG_DATA_DIRS", str(tmp_path / "nowhere"))
    monkeypatch.delenv("BROWSER", raising=False)
    monkeypatch.delenv("KISS_BROWSER", raising=False)

    # Chromium-family default: streamed directly, marked as the default.
    desktop_choice.write_text("my-browser.desktop\n")
    assert db.default_browser_executable() == str(chromium)
    resolved = db.resolve_browser()
    assert resolved == db.ResolvedBrowser("Chromium", str(chromium), True)

    # Firefox default: not streamable; no Chromium-family browser on PATH
    # (the fake one is not under a well-known name) -> bundled Chromium.
    desktop_choice.write_text("ff.desktop\n")
    assert db.default_browser_executable() == str(firefox)
    resolved = db.resolve_browser()
    assert resolved.executable is None and resolved.is_default is False
    assert "firefox" in resolved.note and "cannot be streamed" in resolved.note
    # The directories above the binary do not name the browser: Firefox in the
    # home of a user called ``operator`` is not Opera, and is not streamed.
    operator_home = tmp_path / "operator"
    operator_home.mkdir()
    (apps / "ff-home.desktop").write_text(
        f"[Desktop Entry]\nExec={_desktop_quoted(_fake_binary(operator_home, 'firefox'))} %u\n"
    )
    desktop_choice.write_text("ff-home.desktop\n")
    resolved = db.resolve_browser()
    assert resolved.executable is None and resolved.is_default is False
    assert "cannot be streamed" in resolved.note
    desktop_choice.write_text("ff.desktop\n")
    # ... unless a well-known Chromium-family binary is installed.
    brave = _fake_binary(bindir, "brave-browser")
    resolved = db.resolve_browser()
    assert resolved == db.ResolvedBrowser("Brave", str(brave), False, resolved.note)
    brave.unlink()

    # A .desktop name with no file falls back to a binary of that name.
    desktop_choice.write_text("firefox.desktop\n")
    assert db.default_browser_executable() == str(firefox)
    # A broken Exec line (unresolvable binary) yields nothing.
    (apps / "broken.desktop").write_text("[Desktop Entry]\nExec=/no/such/browser %U\n")
    desktop_choice.write_text("broken.desktop\n")
    assert db.default_browser_executable() is None
    assert "No default browser" in db.resolve_browser().note

    # $BROWSER wins over xdg; $KISS_BROWSER wins over everything.
    monkeypatch.setenv("BROWSER", f"{shlex.quote(str(chromium))} --new-window %s")
    assert db.default_browser_executable() == str(chromium)
    monkeypatch.setenv("BROWSER", "")
    monkeypatch.setenv("KISS_BROWSER", str(firefox))
    assert db.resolve_browser() == db.ResolvedBrowser("firefox", str(firefox), False)
    monkeypatch.setenv("KISS_BROWSER", "/no/such/binary")
    assert db.resolve_browser().executable is None

    # xdg-settings failing -> xdg-mime is asked next.
    _fake_binary(bindir, "xdg-settings", "#!/bin/sh\nexit 1\n")
    _fake_binary(bindir, "xdg-mime", "#!/bin/sh\necho my-browser.desktop\n")
    monkeypatch.delenv("KISS_BROWSER", raising=False)
    assert db.default_browser_executable() == str(chromium)
    _fake_binary(bindir, "xdg-mime", "#!/bin/sh\nexit 1\n")
    assert db.default_browser_executable() is None


def test_family_name_and_mac_bundle_helper(tmp_path: Path) -> None:
    assert db.family_name("/usr/bin/google-chrome-stable") == "Google Chrome"
    assert db.family_name("/Applications/Brave Browser.app") == "Brave"
    assert (
        db.family_name(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")
        == "Microsoft Edge"
    )
    assert db.family_name("/usr/bin/firefox") is None
    # Only the last component names the browser, whichever separator the path uses.
    for firefox in (
        "/home/operator/firefox/firefox",
        r"C:\Users\operator\AppData\Local\Mozilla Firefox\firefox.exe",
        "/home/brave/chrome/firefox",
    ):
        assert db.family_name(firefox) is None, firefox
    # A minimal .app bundle: Info.plist names the executable.
    app = tmp_path / "Fake.app"
    (app / "Contents" / "MacOS").mkdir(parents=True)
    (app / "Contents" / "Info.plist").write_bytes(
        b'<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><dict>'
        b"<key>CFBundleExecutable</key><string>Fake</string></dict></plist>"
    )
    assert db._mac_app_executable(str(app)) is None  # binary missing
    # The binary is found as Popen would run it: on Windows that is never an
    # extensionless file (``shutil.which`` with ``PATHEXT``), so the stand-in is a ``.cmd``.
    binary = "Fake.cmd" if sys.platform == "win32" else "Fake"
    exe = _fake_binary(app / "Contents" / "MacOS", binary)
    found = db._mac_app_executable(str(app))
    assert found is not None and Path(found).resolve() == exe.resolve()
    # An unreadable bundle is skipped: garbage, XML cut short by an update, a non-dict root.
    xml = b'<?xml version="1.0"?><plist version="1.0">'
    for unreadable in (b"not a plist", xml + b"<dict>", xml + b"<array/></plist>"):
        (app / "Contents" / "Info.plist").write_bytes(unreadable)
        assert db._mac_app_executable(str(app)) is None
    assert db._mac_app_executable(str(tmp_path / "Missing.app")) is None


# ---------------------------------------------------------------------------
# The daemon commands against a real browser
# ---------------------------------------------------------------------------


# A sign-in page shaped like Duo's "Use your security key" prompt: on load
# it asks the browser for a security key and offers an "Other options"
# button at a fixed position.  The button retitles the page when clicked.
_SECURITY_KEY_PAGE = b"""<html><head><title>Login</title></head>
<body style='margin:0'>
<script>
if (window.PublicKeyCredential) {
  const challenge = new Uint8Array(32);
  navigator.credentials.get({publicKey: {challenge, timeout: 60000,
    allowCredentials: [{type: 'public-key', id: new Uint8Array(16)}]}})
    .catch(() => {});
}
</script>
<button style='position:absolute;left:100px;top:100px;width:200px;height:50px'
  onclick="document.title = 'Other options'">Other options</button>
</body></html>"""

# A sign-in page that hands its visitor to a desktop app, as Slack's does
# once the visitor is signed in: on load it opens ``slack://``.  Its
# button (where ``_click_other_options`` clicks) counts its clicks in the
# title.
_APP_LINK_PAGE = b"""<html><head><title>Clicks: 0</title></head>
<body style='margin:0'>
<script>
let clicks = 0;
addEventListener('load', () => { location.href = 'slack://T123/magic-login/abc'; });
</script>
<button style='position:absolute;left:100px;top:100px;width:200px;height:50px'
  onclick="document.title = 'Clicks: ' + ++clicks">Open in the browser</button>
</body></html>"""


def _strip(name: str, top: int, left: int, style: str = "overflow-x:auto") -> str:
    """A 300px box *top* px down the page: a 1200px line in it, scrolled *left* px sideways."""
    return (
        f"<div id='{name}' style='position:absolute;left:0;top:{top}px;width:300px;height:40px;"
        f"{style}'><div style='width:1200px;height:20px'></div></div>"
        f"<script>document.getElementById('{name}').scrollLeft = {left};</script>"
    )


# What the page below embeds: one box.  The test scrolls it sideways in
# the two frames (/strip) and leaves it alone where a plugin embeds it
# (/still).  A script of the embedded page cannot scroll it as the page
# loads: a frame of another site is rendered by a process of its own
# and is told its size after its page was parsed; until then its boxes
# may have no layout, and a box without one does not scroll.
_BOX_PAGE = "<!doctype html><body style='margin:0'>" + _strip("inner", 0, 0) + "</body>"
# Scrolls that box 80px sideways; where it stands then.
_SCROLL_BOX_JS = (
    "(() => { const box = document.getElementById('inner'); box.scrollLeft = 80;"
    " return box.scrollLeft; })()"
)


# A page to look at closely: a pattern as fine as the pixels of a screen
# with two of them per CSS pixel (lines half a CSS pixel wide, in the
# 200x100 CSS px at its top left), a field to type in, a button that
# records where it is clicked, a box scrolled 60px sideways and enough
# height to scroll.
_SHARP_PAGE = (
    "<!doctype html><html><head><title>Sharp</title></head>"
    "<body style='margin:0;height:5000px'>"
    "<div style='position:absolute;left:0;top:0;width:200px;height:100px;"
    "background:repeating-linear-gradient(90deg,#000 0 0.5px,#fff 0.5px 1px)'></div>"
    "<input id='field' style='position:absolute;left:300px;top:120px;width:160px;height:30px'>"
    "<button id='target' style='position:absolute;left:300px;top:200px;width:200px;height:60px'>"
    "Press</button>"
    + _strip("sideways", 300, 60)
    + "<script>window.hits = []; window.touches = [];"
    "document.getElementById('target').onclick = e => hits.push([e.clientX, e.clientY]);"
    "addEventListener('touchstart', e => touches.push("
    "[Math.round(e.touches[0].clientX), Math.round(e.touches[0].clientY)]));"
    "</script></body></html>"
)


def _wide(name: str, root: str, body: str) -> str:
    """A document 3000px wide titled *name*; *root* and *body* style its two outer elements."""
    return (
        f"<!doctype html><html style='{root}'><head><title>{name}</title></head>"
        f"<body style='margin:0;{body}'><div style='width:3000px;height:20px'></div></body></html>"
    )


_DOCUMENTS = {
    "/sharp": _SHARP_PAGE,
    "/strip": _BOX_PAGE,
    "/still": _BOX_PAGE,
    # Black all over, where the pages above are white: told from them by its picture.
    "/dark": "<!doctype html><title>Dark</title><body style='margin:0;background:#000'></body>",
    # Moves on to "/dark" by itself once the server has answered for "/held.css".
    "/leaving": "<!doctype html><title>Leaving</title><script>"
    "fetch('/held.css').then(() => { location.href = '/dark' })</script>",
    # Black too, and not painted before its stylesheet came, which the server holds back.
    "/late": "<!doctype html><link rel=stylesheet href=/held.css><title>Late</title>"
    "<body style='margin:0;background:#000'></body>",
    # Reads right to left, as its body says; the body always shows a scrollbar.
    "/rtl": _wide("rtl", "", "direction:rtl;overflow-y:scroll"),
    # Its body forbids sideways scrolling; so does the root of the next one.
    "/hidden": _wide("hidden", "", "overflow-x:hidden"),
    "/clip": _wide("clip", "overflow-x:clip", "direction:rtl"),
    # Its body is what scrolls, in a window that has nothing to scroll.
    "/own": _wide("own", "overflow-y:clip", "overflow:auto;width:300px;height:100px"),
    # An old page: without a doctype the body stands for the window, and
    # its sizes are the window's (the root of the second, a table, is as
    # wide as the document).
    "/old": _wide("old", "", "direction:rtl").removeprefix("<!doctype html>"),
    "/old-table": _wide("old-table", "display:table", "direction:rtl").removeprefix(
        "<!doctype html>"
    ),
    # Containment keeps what the body says from the window: this body
    # scrolls on its own, and so does the next one, a size container.
    "/contained": _wide("contained", "contain:paint", "overflow-x:auto;width:300px;height:100px"),
    "/container": _wide(
        "container", "", "container-type:inline-size;overflow-x:auto;width:300px;height:100px",
    ),
    # Its window reads from right to left, as its root says: the body
    # (2500px of it left of the window) is not heard.
    "/contained-rtl": _wide(
        "contained-rtl", "contain:style;direction:rtl", "direction:ltr;margin-left:-2500px",
    ),
    # Size containment has no effect on a table: this body is heard.
    "/table": _wide("table", "", "display:table;contain:size;direction:rtl"),
    # A body without a box is not heard: nothing forbids the scrolling.
    "/boxless": _wide("boxless", "", "display:contents;overflow-x:hidden"),
    # The rows of a table scroll nothing, whatever their overflow says.
    "/rows": (
        "<!doctype html><title>rows</title><body style='margin:0'>"
        "<table style='direction:rtl;border-spacing:0'>"
        "<tbody style='overflow-y:auto;border:7px solid'><tr><td style='padding:0'>"
        "<div style='width:300px;height:100px'></div></td></tr></tbody></table></body>"
    ),
}

# Things a finger can land on, 50px apart down the left side of a
# document 3000px wide: boxes scrolled sideways or not, one that reads
# right to left at each of its ends, one that only a script scrolls, one
# whose lines run from right to left, one whose text runs upwards, one
# of a fractional width, one in a shadow root, one in a shadow root
# around a child of the page, one around a shadow root, a shadow root
# with nothing in it, the box above in a frame of this site (whose
# border and padding move its page 8px in) and in a frame of another
# site ({other}: this server under its other name), that box as a
# plugin embeds it, a text field, and frames the page draws at twice
# their size, at half of it, zoomed, and from inside a shadow root.
_FRAME = (
    "<iframe src='/strip' style='display:block;border:0;width:300px;height:{height}px;{style}'>"
    "</iframe>"
)
_SCROLLERS_PAGE = (
    "<!doctype html><html><head><title>Scrollers</title></head><body style='margin:0'>"
    + _strip("scrolled", 0, 100)
    + _strip("edge", 50, 0)
    + _strip("rtl-start", 100, 0, "overflow-x:auto;direction:rtl")
    + _strip("rtl-end", 150, -900, "overflow-x:auto;direction:rtl")
    + _strip("clipped", 200, 100, "overflow-x:hidden")
    + _strip("vertical", 650, 0, "overflow-x:auto;writing-mode:vertical-rl")
    + _strip("upwards", 700, 0, "overflow-x:auto;writing-mode:vertical-lr;direction:rtl")
    + _strip("fraction", 750, -2000, "overflow-x:auto;direction:rtl;width:300.3px")
    + _strip("around", 900, 60)
    + "<div id='empty' style='position:absolute;left:0;top:850px;width:300px;height:40px'></div>"
    "<script>document.getElementById('empty').attachShadow({{mode: 'open'}});</script>"
    + "<input id='field' style='position:absolute;left:0;top:800px;width:300px;height:30px'"
    " value='" + "word " * 200 + "'>"
    "<script>document.getElementById('field').scrollLeft = 300;</script>"
    + "<div id='host' style='position:absolute;left:0;top:250px;width:300px;height:40px'></div>"
    "<div id='slotted' style='position:absolute;left:0;top:300px;width:300px;height:40px'>"
    "<div style='width:1200px;height:20px'></div></div>"
    "<script>"
    "const box = \"<div id='s' style='width:300px;height:40px;overflow-x:auto'>\";"
    "const host = document.getElementById('host').attachShadow({{mode: 'open'}});"
    "host.innerHTML = box + \"<div style='width:1200px;height:20px'></div></div>\";"
    "host.getElementById('s').scrollLeft = 60;"
    "const slotted = document.getElementById('slotted').attachShadow({{mode: 'open'}});"
    "slotted.innerHTML = box + '<slot></slot></div>';"
    "slotted.getElementById('s').scrollLeft = 60;"
    "const within = document.querySelector('#around > div').attachShadow({{mode: 'open'}});"
    "within.innerHTML = \"<div style='width:1200px;height:20px'></div>\";"
    "</script>"
    "<div style='position:absolute;left:0;top:950px'>"
    + _FRAME.format(height=40, style="transform:scale(2);transform-origin:0 0")
    + "</div><div style='position:absolute;left:0;top:1050px'>"
    + _FRAME.format(height=80, style="transform:scale(.5);transform-origin:0 0")
    + "</div><div style='position:absolute;left:0;top:1100px'>"
    + _FRAME.format(height=40, style="zoom:2")
    + "</div><div id='framed' style='position:absolute;left:0;top:1200px'></div>"
    "<script>document.getElementById('framed').attachShadow({{mode: 'open'}}).innerHTML = \""
    + _FRAME.format(height=40, style="")
    + "\";</script>"
    "<iframe src='/strip' style='position:absolute;left:0;top:350px;width:300px;height:60px;"
    "border:5px solid;padding:3px'></iframe>"
    "<iframe src='http://{other}/strip' style='position:absolute;left:0;top:450px;width:300px;"
    "height:40px;border:0'></iframe>"
    "<object data='/still' type='text/html' style='position:absolute;left:0;top:500px;"
    "width:300px;height:40px'></object>"
    "<embed src='/still' type='text/html' style='position:absolute;left:0;top:550px;"
    "width:300px;height:40px'>"
    "<div style='width:3000px;height:20px'></div></body></html>"
)


class _PageServer(http.server.ThreadingHTTPServer):
    """The test pages of one test, with the gate of their stylesheet "/held.css"."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Page)
        self.style_sent = threading.Event()  # set to let it answer for "/held.css"
        self.style_timed_out = False


# The style gate of each running page_server, by its URL.
_STYLE_GATES: dict[str, threading.Event] = {}


class _Page(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - http.server API
        body = (
            b"<html><head><title>Tall</title></head><body style='margin:0'>"
            b"<input id='q' autofocus><div style='height:5000px'></div></body></html>"
        )
        kind = "text/html"
        if self.path == "/held.css":
            assert isinstance(self.server, _PageServer)
            if not self.server.style_sent.wait(60):
                self.server.style_timed_out = True  # failed by page_server, not served
                self.send_error(503)
                return
            body, kind = b"", "text/css"
        elif self.path == "/security-key":
            body = _SECURITY_KEY_PAGE
        elif self.path == "/app-link":
            body = _APP_LINK_PAGE
        elif self.path in _DOCUMENTS:
            body = _DOCUMENTS[self.path].encode()
        elif self.path == "/scrollers":
            other = self.headers["Host"].replace("127.0.0.1", "localhost")
            body = _SCROLLERS_PAGE.format(other=other).encode()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        return


@pytest.fixture
def page_server() -> Any:
    # Threaded with daemon handler threads: Chromium opens speculative
    # connections it never writes to, and a single-threaded server would
    # sit in that handler's readline while shutdown() waited for it.
    httpd = _PageServer()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    _STYLE_GATES[url] = httpd.style_sent
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield url
    finally:
        httpd.style_sent.set()  # a test that failed holding /held.css leaves no handler waiting
        del _STYLE_GATES[url]
        httpd.shutdown()
        httpd.server_close()
    assert not httpd.style_timed_out, "/held.css was held past its 60 s safety deadline"


@pytest.fixture
def daemon(tmp_path: Path) -> Any:
    printer = ConnPrinter()
    server = AgentServer(printer)
    server.browser_tabs = BrowserTabService(printer, tmp_path / "profile")
    yield server, printer
    try:
        server.browser_tabs.shutdown()  # the service a test may have put in its place
    finally:
        web_stealth.stop_virtual_display()


def _cleanups_pass(harness: TwoClientHarness) -> None:
    """Run the cleanups *harness* registered; fail if one of them raised."""
    # CPython returns whether every cleanup passed; typeshed has it return None.
    passed = harness.doCleanups()  # type: ignore[func-returns-value]
    assert passed, "a cleanup of the live harness failed"


@pytest.fixture
def live_daemon() -> Any:
    """The tree's live harness: a real daemon on its local endpoint, for real clients."""
    harness = TwoClientHarness()
    with contextlib.ExitStack() as cleanups:  # each step runs even when one before it fails
        # Last: the daemon, loop and home the harness registered with addCleanup,
        # also when setUp fails part way.
        cleanups.callback(_cleanups_pass, harness)
        harness.setUp()
        cleanups.callback(harness.tearDown)
        cleanups.callback(web_stealth.stop_virtual_display)
        cleanups.callback(harness.server._agent_server.browser_tabs.shutdown)
        yield harness


def _evaluate(service: BrowserTabService, tab_id: str, expression: str, frame: Any = None) -> Any:
    """Read something from the real page, or from *frame* of it (white-box check of an effect)."""
    import asyncio  # noqa: PLC0415

    target = frame or service._pages[tab_id].page
    assert service._loop is not None
    return asyncio.run_coroutine_threadsafe(target.evaluate(expression), service._loop).result(10)


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_browser_commands_end_to_end(daemon: Any, page_server: str) -> None:
    server, printer = daemon
    service = server.browser_tabs

    # An unreachable URL still opens the tab and reports the failure on it.
    server._handle_command({"type": "browserOpen", "url": "http://127.0.0.1:9/", "connId": "c1"})
    opened = _wait(lambda: _events(printer, "openBrowserTab"), "openBrowserTab", timeout=60)[0]
    tab_id = opened["tab_id"]
    # Announced to everyone unfocused, plus a focused copy for the requester.
    assert opened["tabId"] == "" and opened["focus"] is False and opened["browser"]
    assert opened["popup"] is False
    focused = _wait(lambda: _events(printer, "openBrowserTab", connId="c1"), "focus copy")[0]
    assert focused["tab_id"] == tab_id and focused["focus"] is True
    err = _wait(lambda: _events(printer, "browserError", tab_id=tab_id), "browserError")[0]
    assert "127.0.0.1:9" in err["text"] or "ERR_" in err["text"]

    # Navigate to the real page; state follows.
    server._handle_command(
        {"type": "browserNavigate", "tab_id": tab_id, "action": "go", "url": page_server}
    )
    state = _wait(lambda: _events(printer, "browserState", tab_id=tab_id, title="Tall"), "state")[0]
    # The failed navigation left an error page in history: back is real.
    assert state["url"] == page_server and state["canGoForward"] is False

    # No viewer -> no frames.  A visible viewer -> frames sized to it.
    time.sleep(0.5)
    assert not _events(printer, "browserFrame")
    server._handle_command(
        {
            "type": "browserViewport",
            "tab_id": tab_id,
            "width": 500,
            "height": 400,
            "visible": True,
            "connId": "c1",
        }
    )
    frame = _wait(lambda: _events(printer, "browserFrame", tab_id=tab_id), "frame")[0]
    assert frame["connId"] == "c1" and (frame["width"], frame["height"]) == (500, 400)
    assert base64.b64decode(frame["data"])[:3] == b"\xff\xd8\xff"  # JPEG magic

    # Wheel scrolls the real page; pasted text lands in the focused input.
    server._handle_command(
        {
            "type": "browserInput",
            "tab_id": tab_id,
            "event": {"kind": "mouse", "action": "mouseWheel", "x": 100, "y": 100, "deltaY": 600},
        }
    )
    _wait(lambda: _evaluate(service, tab_id, "window.scrollY") > 0, "page scrolled")
    server._handle_command(
        {"type": "browserInput", "tab_id": tab_id, "event": {"kind": "text", "text": "pasted"}}
    )
    _wait(
        lambda: _evaluate(service, tab_id, "document.getElementById('q').value") == "pasted",
        "paste",
    )
    # Unknown kinds and malformed events are ignored, not fatal.
    server._handle_command({"type": "browserInput", "tab_id": tab_id, "event": {"kind": "nope"}})
    server._handle_command({"type": "browserInput", "tab_id": tab_id, "event": "not-a-dict"})
    server._handle_command(
        {"type": "browserInput", "tab_id": "browser__404", "event": {"kind": "text", "text": "x"}}
    )

    # Reload keeps streaming: the page gets a new document, and its viewer
    # (which takes its frames, so that the next may come) a frame after it.
    viewer = _Viewer(server, printer, tab_id, "c1")
    sent_before: list[int] = []
    noting = functools.partial(_document_noted, service._pages[tab_id], printer, "c1", sent_before)
    with Pause(BrowserTabService._on_new_document.__code__, noting):
        server._handle_command({"type": "browserNavigate", "tab_id": tab_id, "action": "reload"})
        _wait(lambda: sent_before, "the reloaded document")
    _wait(lambda: len(viewer.frames()) > sent_before[0], "a frame of the reloaded page")
    # Hiding the only viewer stops frames.
    viewer.hide()
    _wait(lambda: _cast(service, tab_id) == (set(), False), "the screencast to stop")

    # A second viewer whose connection drops: frames stop again.
    server._handle_command(
        {
            "type": "browserViewport",
            "tab_id": tab_id,
            "width": 300,
            "height": 300,
            "visible": True,
            "connId": "c2",
        }
    )
    _wait(lambda: _events(printer, "browserFrame", connId="c2"), "frame for c2")
    service.viewer_gone("c2")
    _wait(lambda: _cast(service, tab_id) == (set(), False), "the screencast to stop")

    # Commands for unknown tabs are harmless.
    server._handle_command({"type": "browserNavigate", "tab_id": "browser__404", "action": "back"})
    server._handle_command({"type": "browserClose", "tab_id": "browser__404"})
    server._handle_command(
        {
            "type": "browserViewport",
            "tab_id": "browser__404",
            "width": 1,
            "height": 1,
            "connId": "c1",
        }
    )

    # Shutdown with a live page: announced closed everywhere, browser gone,
    # and later opens are refused quietly.
    assert [e["tab_id"] for e in service.open_events()] == [tab_id]
    service.shutdown()
    assert _events(printer, "closeBrowserTab", tab_id=tab_id)
    assert service._context is None and service.open_events() == []
    errors = len(_events(printer, "browserError"))
    service.open("http://127.0.0.1:9/", "c1")
    service.viewer_gone("c1")
    time.sleep(0.2)
    assert len(_events(printer, "openBrowserTab")) == 2  # the pair from the first open only
    assert len(_events(printer, "browserError")) == errors  # quietly: no error for it either


def _document_noted(
    rec: Any,
    printer: MemoryPrinter,
    conn_id: str,
    sent_before: list[int],
    frame_locals: dict[str, Any],
) -> bool:
    """Note a new document of *rec*'s page, with the frames *conn_id* was sent before it.

    A *matching* of :class:`Pause` on ``_on_new_document``, bound with
    ``partial``: the hook runs on the service's loop, which sends the
    frames, so a frame sent after the count is one cast since.
    """
    if frame_locals["rec"] is rec and "parentId" not in frame_locals["params"]["frame"]:
        sent = _events(printer, "browserFrame", tab_id=rec.tab_id, connId=conn_id)
        sent_before.append(len(sent))
    return False


async def _viewers_and_casting(rec: Any) -> tuple[set[str], bool]:
    async with rec.cast_lock:
        return set(rec.viewers), rec.casting


def _cast(service: BrowserTabService, tab_id: str) -> tuple[set[str], bool]:
    """Who the page of *tab_id* is shown to, and whether Chrome casts it.

    Read on the service's loop, under the lock its screencast is changed
    under: no change is half made, and ``casting`` is what Chrome did.
    """
    assert service._loop is not None
    reading = _viewers_and_casting(service._pages[tab_id])
    return asyncio.run_coroutine_threadsafe(reading, service._loop).result(30)


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_a_finger_is_told_whether_a_drag_to_the_right_would_scroll_the_page(
    daemon: Any, page_server: str,
) -> None:
    """A ``touch`` input event asks what is under a finger; the page's viewers get the answer.

    ``scrollsLeft`` says that something under the point (the element,
    an ancestor, a frame around it or the document) scrolls sideways
    and is not at its left end, or that a plugin draws there, which
    cannot be asked: a drag to the right there is the page's, not a
    swipe of the surface showing it.
    """
    server, printer = daemon
    service = server.browser_tabs
    server._handle_command(
        {"type": "browserOpen", "url": page_server + "scrollers", "connId": "c1"}
    )
    tab_id = _wait(lambda: _events(printer, "openBrowserTab"), "the tab", timeout=60)[0]["tab_id"]

    def show(conn_id: str, visible: bool) -> None:
        server._handle_command({
            "type": "browserViewport", "tab_id": tab_id, "width": 500, "height": 1300,
            "visible": visible, "connId": conn_id,
        })

    def loaded(title: str) -> None:
        """Wait for the page titled *title* (the blank one a tab starts on is
        "complete" too) and its frames: the one of another site loads last."""
        _wait(lambda: _events(printer, "browserState", tab_id=tab_id, title=title), title)
        _wait(
            lambda: _evaluate(service, tab_id, "document.readyState") == "complete",
            f"the frames of {title}",
        )

    def touch(y: int) -> str:
        """Put a finger down 100px in and *y* px down; the id its answer carries."""
        touch_id = f"touch-{y}-{len(_events(printer, 'browserTouch'))}"
        server._handle_command({
            "type": "browserInput", "tab_id": tab_id,
            "event": {"kind": "touch", "id": touch_id, "x": 100, "y": y},
        })
        return touch_id

    def scrolls_left(y: int) -> bool:
        """What both viewers are told about a finger put down *y* px down."""
        touch_id = touch(y)
        told = _wait(
            lambda: len(found := _events(printer, "browserTouch", id=touch_id)) == 2 and found,
            f"both viewers told about y={y}",
        )
        assert {(e["connId"], e["tab_id"]) for e in told} == {("c1", tab_id), ("c2", tab_id)}
        answer = told[0]["scrollsLeft"]
        assert isinstance(answer, bool) and told[1]["scrollsLeft"] is answer
        return answer

    show("c1", True)
    show("c2", True)
    loaded("Scrollers")
    frames = [f for f in service._pages[tab_id].page.frames if f.url.endswith("/strip")]
    _wait(
        lambda: [_evaluate(service, tab_id, _SCROLL_BOX_JS, frame) for frame in frames] == [80] * 6,
        "the box of each frame scrolled",
    )
    # What is under the finger: how far down the page it is (a point on
    # a box is on the 20px line inside it, 10px down it) and the answer.
    under_the_finger = {
        "a box scrolled sideways": (10, True),
        "a box at its left end": (60, False),
        "a right-to-left box at its start": (110, True),
        "a right-to-left box at its left end": (160, False),
        "a box only a script scrolls": (210, False),
        "a box in a shadow root": (260, True),
        "a child of the page in a shadow root's box": (310, True),
        "the border of a frame": (352, False),
        "a box in a frame of this site": (368, True),
        "the last lines of that box": (396, True),
        "that frame's page under the box": (400, False),
        "a box in a frame of another site": (460, True),
        "a page embedded as an object": (510, True),
        "a page embedded as a plugin": (560, True),
        "the document at its left end": (600, False),
        "a box whose lines run from right to left, at its start": (660, True),
        "a box whose text runs upwards, at its left end": (710, False),
        "a right-to-left box of a fractional width at its left end": (760, False),
        "a text field whose text is scrolled": (810, True),
        "an empty shadow root": (860, False),
        "a shadow root in a box scrolled sideways": (910, True),
        "a box in a frame drawn at twice its size": (1010, True),
        "under the box, in a frame drawn at half its size": (1075, False),
        "a box in a frame zoomed to twice its size": (1160, True),
        "a box in a frame in a shadow root": (1210, True),
        "nothing: a point off the page": (5000, False),
    }
    assert {what: scrolls_left(y) for what, (y, _) in under_the_finger.items()} == {
        what: expected for what, (_, expected) in under_the_finger.items()
    }
    # The document scrolled sideways: whatever the finger lands on, a
    # drag to the right scrolls the page back.
    server._handle_command({
        "type": "browserInput", "tab_id": tab_id,
        "event": {"kind": "mouse", "action": "mouseWheel", "x": 100, "y": 600, "deltaX": 100},
    })
    _wait(lambda: _evaluate(service, tab_id, "window.scrollX") == 100, "the document scrolled")
    assert scrolls_left(600) and scrolls_left(60)
    # Other documents, each after the script that scrolls it: one that
    # reads right to left starts at its right end, one that forbids
    # sideways scrolling moves under no finger, and in one the body is
    # what scrolls, as it is where containment is in effect on the root
    # or the body: the window then reads as the root does, and scrolls
    # as the root says, as it does past a body without a box.
    left_end = "scrollTo(-100000, 0)"
    from_right = {"0": True, left_end: False}
    own_body = {"document.body.scrollLeft = 300": True, "document.body.scrollLeft = 0": False}
    documents = {
        "rtl": from_right,
        "hidden": {"scrollTo(300, 0)": False},
        "clip": {"0": False},
        "own": own_body,
        "old": from_right,
        "old-table": from_right,
        "contained": own_body,
        "container": own_body,
        "contained-rtl": from_right,
        "table": from_right,
        "boxless": {"scrollTo(300, 0)": True, "scrollTo(0, 0)": False},
        "rows": {"0": False},
    }
    for name, scripts in documents.items():
        server._handle_command({
            "type": "browserNavigate", "tab_id": tab_id, "action": "go", "url": page_server + name,
        })
        loaded(name)
        for script, expected in scripts.items():
            _evaluate(service, tab_id, script)
            assert scrolls_left(10) is expected, (name, script)
    # Nobody showing the page: nobody to tell.
    show("c1", False)
    show("c2", False)
    told = len(_events(printer, "browserTouch"))
    hidden = {"kind": "touch", "id": f"touch-10-{told}", "x": 100, "y": 10}
    asking: list[asyncio.Task[Any]] = []
    noting = functools.partial(_task_noted, asking, "ev", hidden)
    with Pause(BrowserTabService._input.__code__, noting):
        assert touch(10) == hidden["id"]
        _wait(lambda: asking, "the touch to reach the service")
    # Answered, to nobody, by the time its task has ended.
    assert service._loop is not None
    ended = asyncio.run_coroutine_threadsafe(_cancelled(asking[0]), service._loop)
    assert ended.result(30) is False
    assert len(_events(printer, "browserTouch")) == told


def _task_noted(
    tasks: list[asyncio.Task[Any]], name: str, value: object, frame_locals: dict[str, Any]
) -> bool:
    """Note the task of the request whose argument *name* is *value*, and let it go on.

    A *matching* of :class:`Pause` on a request of the service (``_navigate``,
    ``_input``), bound with ``partial``: the hook runs on the service's loop,
    in the task of that request.
    """
    task = asyncio.current_task()
    if frame_locals.get(name) == value and task is not None and task not in tasks:
        tasks.append(task)
    return False


def _hold_request(
    listener: socket.socket, held: list[socket.socket], timeout: float = 30.0
) -> None:
    """Accept *listener*'s connections into *held* until one of them has asked for ``/``.

    A browser also connects ahead of a request, and such a connection carries
    nothing: only the request shows that the navigation reached the server.
    """
    deadline = time.monotonic() + timeout
    sent: dict[socket.socket, bytes] = {}
    while True:
        left = max(0.0, deadline - time.monotonic())
        ready, _, _ = select.select([listener, *sent], [], [], left)
        assert ready, "no HTTP request reached the server"
        for sock in ready:
            if sock is listener:
                held.append(listener.accept()[0])
                sent[held[-1]] = b""
                continue
            data = sock.recv(65536)
            sent[sock] += data
            if sent[sock].startswith(b"GET / HTTP/1.1\r\n"):
                return
            if not data:
                del sent[sock]  # closed with nothing asked: made ahead of the request


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_closing_a_tab_whose_address_bar_navigation_is_in_flight_reports_no_error(
    daemon: Any, page_server: str,
) -> None:
    """The navigation a close aborts is no failure: no surface gets an error for the gone tab."""
    server, printer = daemon
    # Accepts and never answers: a navigation to it stays in flight.
    hung = socket.socket()
    hung.bind(("127.0.0.1", 0))
    hung.listen(8)
    hung.settimeout(30)
    held: list[socket.socket] = []
    try:
        server._handle_command({"type": "browserOpen", "url": page_server, "connId": "c1"})
        loaded = _wait(lambda: _events(printer, "browserState", title="Tall"), "page", timeout=60)
        tab_id = loaded[0]["tab_id"]
        loop = server.browser_tabs._loop
        assert loop is not None
        url = f"http://127.0.0.1:{hung.getsockname()[1]}/"
        navigating: list[asyncio.Task[Any]] = []
        noting = functools.partial(_task_noted, navigating, "url", url)
        with Pause(BrowserTabService._navigate.__code__, noting):
            server._handle_command(
                {"type": "browserNavigate", "tab_id": tab_id, "action": "go", "url": url}
            )
            _hold_request(hung, held)  # the navigation reached the server
        (navigation,) = navigating
        server._handle_command({"type": "browserClose", "tab_id": tab_id})
        _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "close")
        # The aborted navigation fails as the page closes: its task ends by
        # itself, and what it had to tell the surfaces is told by then.
        assert asyncio.run_coroutine_threadsafe(_cancelled(navigation), loop).result(30) is False
        assert _events(printer, "browserError") == []
    finally:
        for conn in held:
            conn.close()
        hung.close()


def _unclosed_event_loops() -> list[Any]:
    """Every event loop object alive in this process that is not closed."""
    return [
        obj for obj in gc.get_objects()
        if issubclass(type(obj), asyncio.AbstractEventLoop) and not obj.is_closed()
    ]


@pytest.mark.skipif(not thread_start_can_be_starved(), reason="requires enforced RLIMIT_NPROC")
def test_an_open_whose_loop_thread_cannot_start_is_refused_to_its_asker(daemon: Any) -> None:
    """No thread for the private loop: the asker is told (its ``openId`` echoed), no loop leaks."""
    server, printer = daemon
    service = server.browser_tabs
    before = _unclosed_event_loops()
    with nproc_limit_lowered_to_one():
        server._handle_command({
            "type": "browserOpen", "url": "http://127.0.0.1:9/", "connId": "c1", "openId": "o1",
        })
    refusals = _events(printer, "browserError", connId="c1")
    assert [(e["tab_id"], e["openId"]) for e in refusals] == [("", "o1")]
    assert "thread" in refusals[0]["text"]
    assert service._loop is None and service._thread is None
    # The loop no thread will ever run is closed there and then: left
    # open, its selector and self-pipe stay until a collection finds it.
    leaked = [loop for loop in _unclosed_event_loops() if not any(loop is b for b in before)]
    assert leaked == []


def test_commands_for_no_tab_start_no_browser_loop(daemon: Any) -> None:
    """Only an open starts the service's thread: nothing else has a tab to act on before it."""
    server, _printer = daemon
    service = server.browser_tabs
    for cmd in (
        {"type": "browserViewport", "tab_id": "browser__1", "visible": False, "connId": "c1"},
        {"type": "browserFrameAck", "tab_id": "browser__1", "connId": "c1"},
        {"type": "browserNavigate", "tab_id": "browser__1", "action": "reload"},
        {"type": "browserInput", "tab_id": "browser__1", "event": {"kind": "text", "text": "x"}},
        {"type": "browserClose", "tab_id": "browser__1"},
    ):
        server._handle_command(cmd)
    service.interrupt("browser__1")
    service.viewer_gone("c1")
    assert service._loop is None and service._thread is None


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_browser_that_cannot_launch_falls_back_to_bundled_chromium(
    daemon: Any, monkeypatch: pytest.MonkeyPatch, page_server: str, tmp_path: Path
) -> None:
    """A default browser that dies on start (a half-updated Chrome) still shows the page."""
    server, printer = daemon
    # A "browser" that exits immediately: Playwright fails to launch it.  Its driver starts
    # a browser without a shell, which on Windows runs no script: there the stand-in is a
    # program, ``whoami``, which refuses Chromium's switches.
    if sys.platform == "win32":
        fake = Path(os.environ["SystemRoot"], "System32", "whoami.exe")
    else:
        fake = _fake_binary(tmp_path, "not-a-browser")
    monkeypatch.setenv("KISS_BROWSER", str(fake))
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server._handle_command({"type": "browserOpen", "url": page_server, "connId": "c9"})
    opened = _wait(
        lambda: _events(printer, "openBrowserTab", connId="c9"), "openBrowserTab", timeout=90
    )[0]
    assert opened["browser"] == "Chromium (bundled)" and opened["isDefaultBrowser"] is False
    # The badge's tooltip names the browser that failed and Playwright's
    # headline, not its command line or call log.
    assert opened["note"].startswith(f"{fake.name} could not be started: ")
    assert "Failed to launch the browser process" in opened["note"]
    assert "<launching>" not in opened["note"] and "Call log" not in opened["note"]
    assert not _events(printer, "browserError")
    _wait(lambda: _events(printer, "browserState", tab_id=opened["tab_id"], title="Tall"), "state")
    server.browser_tabs.shutdown()

    # Without the bundled Chromium either, the requester gets a short error
    # (the headline, not the call log) and no tab.
    server.browser_tabs = BrowserTabService(printer, tmp_path / "profile2")
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "no-browsers"))
    server._handle_command({"type": "browserOpen", "url": "", "connId": "c10"})
    err = _wait(lambda: _events(printer, "browserError", connId="c10"), "launch error", timeout=60)[
        0
    ]
    assert err["tab_id"] == "" and err["text"]
    assert "Call log" not in err["text"] and len(err["text"]) < 1000
    assert not _events(printer, "openBrowserTab", connId="c10")


def _launch_started(launches: list[bool], local: dict[str, Any]) -> bool:
    """Log *headless* of each start of ``_launch_context`` (only its arguments are bound yet)."""
    if local.keys() == {"self", "playwright", "headless", "display"}:
        launches.append(local["headless"])
    return False


def _desktop_without_a_window_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """A desktop session (even in a container) whose display nothing listens on."""
    monkeypatch.setenv("KISS_HEADLESS", "0")
    monkeypatch.setenv("DISPLAY", ":64999")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.skipif(
    sys.platform != "linux",
    reason="a display that nothing listens on is X11's: elsewhere the headed browser starts",
)
def test_headed_launch_falls_back_to_headless(
    daemon: Any, monkeypatch: pytest.MonkeyPatch, page_server: str
) -> None:
    """A desktop session without a reachable window server still streams."""
    server, printer = daemon
    _desktop_without_a_window_server(monkeypatch)
    for var in ("KISS_BROWSER", "BROWSER"):
        monkeypatch.delenv(var, raising=False)
    launches: list[bool] = []
    with Pause(
        BrowserTabService._launch_context.__code__, functools.partial(_launch_started, launches)
    ):
        server._handle_command({"type": "browserOpen", "url": page_server, "connId": "c1"})
        opened = _wait(lambda: _events(printer, "openBrowserTab"), "openBrowserTab", timeout=90)[0]
    assert launches == [False, True]  # the headed start failed, the headless one came up
    _wait(lambda: _events(printer, "browserState", tab_id=opened["tab_id"], title="Tall"), "state")


#: A browser that loses its window server while it writes a new profile's first
#: ``Local State`` and leaves that file empty; told to run headless, it is
#: Playwright's own headless shell.
_DIES_HEADED = """#!/bin/sh
for arg in "$@"; do
  case "$arg" in
    --headless*) exec "%s" "$@" ;;
    --user-data-dir=*) profile="${arg#--user-data-dir=}" ;;
  esac
done
: > "$profile/Local State"
exit 1
"""


def _playwright_headless_shell() -> Path | None:
    """Return the headless shell of the revision the installed playwright package runs, or None.

    Found from the headed Chromium's path, which Playwright reports
    (honoring ``PLAYWRIGHT_BROWSERS_PATH``) whether that browser is
    installed or not: a shell-only installation still has its shell.
    """
    try:
        result = run_process_group(
            [sys.executable, "-P", "-c", _PLAYWRIGHT_LOOKUP], PLAYWRIGHT_TIMEOUT_SECS
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    chromium = Path(result.stdout.strip())  # <browsers>/chromium-<revision>/<platform>/chrome
    revision = chromium.parents[1].name.replace("chromium-", "chromium_headless_shell-", 1)
    return min(chromium.parents[2].glob(f"{revision}/*/chrome-headless-shell"), default=None)


def test_headless_fallback_starts_on_a_profile_the_headed_browser_left_half_written(
    daemon: Any, monkeypatch: pytest.MonkeyPatch, page_server: str, tmp_path: Path
) -> None:
    """The headless start that finds an empty ``Local State`` is tried again.

    Chromium's headless shell moves an unreadable ``Local State`` aside and
    exits instead of starting.  With every core busy, the headed Chromium of
    the test above left one behind in 94 of 960 runs (its exit killed the
    thread that had just created the file), and the tab failed with "Target
    page, context or browser has been closed".
    """
    server, printer = daemon
    shell = _playwright_headless_shell()
    if shell is None:
        pytest.skip("Playwright's headless shell is not installed")
    browser = _fake_binary(tmp_path, "dies-headed", _DIES_HEADED % shell)
    _desktop_without_a_window_server(monkeypatch)  # the headed start comes first
    monkeypatch.setenv("KISS_BROWSER", str(browser))
    launches: list[bool] = []
    with Pause(
        BrowserTabService._launch_context.__code__, functools.partial(_launch_started, launches)
    ):
        server._handle_command({"type": "browserOpen", "url": page_server, "connId": "c1"})
        opened = _wait(lambda: _events(printer, "openBrowserTab"), "openBrowserTab", timeout=90)[0]
    # Headed, then headless on the half-written profile, then headless again.
    assert launches == [False, True, True]
    # This browser came up, headless: nothing fell back to the bundled Chromium.
    assert opened["browser"] == "dies-headed" and opened["note"] == ""
    _wait(lambda: _events(printer, "browserState", tab_id=opened["tab_id"], title="Tall"), "state")


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.skipif(shutil.which("Xvfb") is None, reason="Xvfb not installed")
def test_headless_environment_runs_a_headed_browser_on_xvfb(
    daemon: Any, monkeypatch: pytest.MonkeyPatch, page_server: str
) -> None:
    """Without a display the tab still shows no headless or automation tell.

    Google's sign-in answers a ``HeadlessChrome`` client-hint brand or
    ``navigator.webdriver`` with "Couldn't sign you in", which would
    break every OAuth hand-off streamed through the tab.
    """
    server, printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    web_stealth.stop_virtual_display()
    assert service.open_for_user(page_server) is True
    tab_id = _events(printer, "openBrowserTab")[0]["tab_id"]
    _wait(lambda: _events(printer, "browserState", tab_id=tab_id, title="Tall"), "state")
    brands = _evaluate(service, tab_id, "navigator.userAgentData.brands.map(b => b.brand).join()")
    assert "HeadlessChrome" not in brands and "Chrom" in brands
    assert "HeadlessChrome" not in _evaluate(service, tab_id, "navigator.userAgent")
    assert _evaluate(service, tab_id, "navigator.webdriver") is False
    assert web_stealth.virtual_display() is not None, "the browser runs on the shared Xvfb"


def _click(server: AgentServer, tab_id: str, x: float, y: float) -> None:
    """Click (*x*, *y*) of the page, in CSS pixels, through the streamed tab's input path."""
    for action in ("mousePressed", "mouseReleased"):
        server._handle_command(
            {
                "type": "browserInput",
                "tab_id": tab_id,
                "event": {
                    "kind": "mouse",
                    "action": action,
                    "x": x,
                    "y": y,
                    "button": "left",
                    "buttons": 1 if action == "mousePressed" else 0,
                    "clickCount": 1,
                },
            }
        )


def _run_the_browser(monkeypatch: pytest.MonkeyPatch, desktop: bool) -> None:
    """Have the tab's browser run on a machine without a desktop, or on a *desktop*.

    Without one it runs headed on the shared Xvfb.  On a desktop it gets
    a window of its own on the desktop's window server, which the shared
    Xvfb stands in for.
    """
    web_stealth.stop_virtual_display()
    monkeypatch.setenv("KISS_HEADLESS", "0" if desktop else "1")
    if desktop:
        display = web_stealth.virtual_display()
        assert display is not None
        monkeypatch.setenv("DISPLAY", display)


_ON_XVFB_AND_ON_A_DESKTOP = pytest.mark.parametrize(
    "desktop", [False, True], ids=["xvfb", "desktop"]
)


def _click_other_options(server: AgentServer, tab_id: str) -> None:
    """Click the (100..300, 100..150) button through the streamed tab's input path."""
    _click(server, tab_id, 200, 125)


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.skipif(shutil.which("Xvfb") is None, reason="Xvfb not installed")
@_ON_XVFB_AND_ON_A_DESKTOP
def test_security_key_prompt_does_not_wedge_the_streamed_tab(
    daemon: Any, monkeypatch: pytest.MonkeyPatch, page_server: str, desktop: bool
) -> None:
    """A page asking for a security key stays clickable in the Browser tab.

    Chrome answers ``navigator.credentials.get`` with a native modal
    "Use your security key" dialog.  On an Xvfb display nobody sees it,
    the screencast does not carry it, and it swallows every click on the
    page underneath, so Duo's "Other options" button could not be
    pressed.  On a desktop the dialog comes up in the browser's own
    window, which whoever uses the tab does not watch either: Duo's
    "Use Touch ID" wedged a sign-in on a Mac that way (29 Nov 2026).
    The tab's browser therefore exposes no WebAuthn API, wherever it
    runs: the page skips the request and the click lands.
    """
    server, printer = daemon
    service = server.browser_tabs
    _run_the_browser(monkeypatch, desktop)
    # By name: Chrome refuses a security-key request from an IP address
    # at once ("This is an invalid domain") and raises no dialog for it.
    site = page_server.replace("127.0.0.1", "localhost")
    assert service.open_for_user(site + "security-key") is True
    tab_id = _events(printer, "openBrowserTab")[0]["tab_id"]
    _wait(lambda: _events(printer, "browserState", tab_id=tab_id, title="Login"), "state")
    assert web_stealth.virtual_display() is not None, "the browser runs headed on Xvfb"
    assert _evaluate(service, tab_id, "typeof window.PublicKeyCredential") == "undefined"
    _click_other_options(server, tab_id)
    _wait(
        lambda: _evaluate(service, tab_id, "document.title") == "Other options",
        "the click to reach the page",
    )


def _machine_xdg_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Put an ``xdg-settings`` that logs its calls first on PATH, as the machine's own.

    It answers like a machine on which no application handles the
    scheme asked about.  Returns the log.
    """
    log = tmp_path / "xdg-settings.log"
    (tmp_path / "xdg").mkdir()
    script = f'#!/bin/sh\necho "$*" >> {shlex.quote(str(log))}\n[ "$1" != check ] || echo no\n'
    _fake_binary(tmp_path / "xdg", "xdg-settings", script)
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path / "xdg"), os.environ["PATH"]]))
    return log


def _xdg_calls(log: Path) -> str:
    """The calls in the *log* of :func:`_machine_xdg_settings` so far, a line each."""
    return log.read_text() if log.exists() else ""


def _asked_about_slack(calls: str) -> bool:
    """Whether *calls* have a whole line of ``get default-url-scheme-handler slack``.

    Whole: its newline is written.  Chrome names its desktop file after
    the scheme, and its ``check`` about the same scheme is no ``get``.
    """
    get = ["get", "default-url-scheme-handler", "slack"]
    return any(line.split()[:3] == get for line in calls.split("\n")[:-1])


def _called_since(log: Path, calls: str) -> bool:
    """Whether the *log* of :func:`_machine_xdg_settings` has changed since it read *calls*."""
    return _xdg_calls(log) != calls


def _assert_app_link_page_stays_clickable(
    server: AgentServer, printer: MemoryPrinter, tab_id: str, url: str, asked: Path
) -> None:
    """Open the page at *url*, which opens ``slack://``, and click its button until Chrome decided.

    Chrome decides what to do with the link on another thread, running
    ``xdg-settings``, so its dialog would come up some time after the
    page has loaded.  *asked* is the log of :func:`_machine_xdg_settings`:
    Chrome's last call about the scheme (``get``) comes right before it
    decides, so two clicks in a row that were made after it, with no
    call since, show that no dialog came.  The clicks are counted
    against one state of the log, which has that call: a call between
    two clicks or during one makes another state, and the count starts
    over.  Half a second goes before each click, or less when a call
    is logged in it, which starts the count over at once.  A browser
    that asks nothing (the bundled Chromium) has no dialog and gets
    three seconds of clicks.  Whether Chrome handles the scheme must
    never reach the machine's tool, the stand-in answers that: the
    state the clicks were counted against is the one read last, and
    has no such call.
    """
    service = server.browser_tabs
    go = {"type": "browserNavigate", "tab_id": tab_id, "action": "go", "url": url}
    server._handle_command(go)
    _wait(lambda: _events(printer, "browserState", tab_id=tab_id, url=url), "state")
    clicks = counted = 0
    calls = _xdg_calls(asked)  # the state of the log the clicks are counted against
    while counted < 2 and (clicks < 6 or _asked_about_slack(calls)):
        clicks += 1
        assert clicks <= 20, f"Chrome never stopped asking: {calls}"
        # A call logged before the click ends the wait for it: the count starts over.
        wait_for(functools.partial(_called_since, asked, calls), 0.5)
        _click_other_options(server, tab_id)
        title = f"Clicks: {clicks}"
        _wait(
            lambda: _evaluate(service, tab_id, "document.title") == title,
            f"click {clicks} to reach the page",
            timeout=10,
        )
        # Read once a click: the log is as the click before left it, or
        # there was a call between the two clicks or during this one.
        since = _xdg_calls(asked)
        counted = counted + 1 if since == calls and _asked_about_slack(calls) else 0
        calls = since
    # The state the clicks were counted against, read after the last: none is read after it.
    assert "check default-url-scheme-handler" not in calls, calls


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.skipif(shutil.which("Xvfb") is None, reason="Xvfb not installed")
@_ON_XVFB_AND_ON_A_DESKTOP
def test_a_link_to_a_desktop_app_does_not_wedge_the_streamed_tab(
    daemon: Any, monkeypatch: pytest.MonkeyPatch, page_server: str, tmp_path: Path, desktop: bool
) -> None:
    """A page that opens a desktop app's link stays clickable in the Browser tab.

    Slack's sign-in page opens ``slack://`` once its visitor is signed
    in.  Chrome asks first ("Open xdg-open?"), in a native dialog tied
    to the tab: the screencast does not carry it, nobody sees it on an
    Xvfb display or watches the browser's own window on a desktop, and
    until it is answered Chrome gives the page no click and no key,
    there and on every same-site page after it.  Slack's "Allow" button
    could not be pressed that way.  The tab's browser therefore drops
    such a link without asking, wherever it runs.
    """
    server, printer = daemon
    _run_the_browser(monkeypatch, desktop)
    asked = _machine_xdg_settings(monkeypatch, tmp_path)
    assert server.browser_tabs.open_for_user(page_server) is True
    tab_id = _events(printer, "openBrowserTab")[0]["tab_id"]
    assert web_stealth.virtual_display() is not None, "the browser runs headed on Xvfb"
    _assert_app_link_page_stays_clickable(server, printer, tab_id, page_server + "app-link", asked)


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_a_tab_shown_while_its_page_navigates_still_gets_frames(
    daemon: Any, page_server: str
) -> None:
    """A viewer that turns up in the middle of a navigation is not left with a blank tab.

    Chrome refuses ``Page.startScreencast`` ("Not attached to an active
    page") for the moment in which a navigation swaps the page's
    renderer.  The refused start used to count as done, so no frame
    came until the viewer resized the tab or hid and showed it again.

    The page gone to is black, under an address of its round's own: a
    frame of it is told from one of the blank page it replaces by its
    picture, and what the surfaces are told of the page by its address.
    The viewer is owed that frame, at the size it reported, within the
    15 seconds any frame at all used to be given: a frame of the blank
    page, cast before the navigation, no longer passes for it.
    """
    server, printer = daemon
    assert server.browser_tabs.open_for_user("about:blank") is True
    tab_id = _events(printer, "openBrowserTab")[0]["tab_id"]
    viewer = _Viewer(server, printer, tab_id, "c1")
    go = {"type": "browserNavigate", "tab_id": tab_id, "action": "go"}
    # A size the page does not have yet: resizing it is what lets the
    # navigation overtake the start of the screencast.
    for size in ((965, 989), (800, 600), (640, 480)):
        dark = f"{page_server}dark#{size[0]}"
        viewer.show(*size)
        server._handle_command({**go, "url": dark})
        _wait(
            functools.partial(_shows_the_dark_page, viewer, size),
            f"a frame of the dark page for the {size[0]}px viewer",
            timeout=15,
        )
        _wait(lambda: _events(printer, "browserState", tab_id=tab_id, url=dark), "the dark page")
        viewer.hide()
        # A read of the blank page's state that was under way is over by
        # now, told or dropped: the next one told is of the page come back.
        blank = len(_events(printer, "browserState", tab_id=tab_id, url="about:blank"))
        server._handle_command({**go, "url": "about:blank"})
        _wait(
            lambda: len(_events(printer, "browserState", tab_id=tab_id, url="about:blank")) > blank,
            "the blank page",
        )


def _shows_the_dark_page(viewer: _Viewer, size: tuple[int, int]) -> bool:
    """Whether the newest frame *viewer* got since its report, *size* large, is of the black page.

    Asked without waiting: the wait, and its one deadline, are the caller's.
    """
    frame = viewer.newest(size, size)
    return frame is not None and _lightness(frame, (size[0] // 2, size[1] // 2)) < 50


def _reads_history(session: CDPSession, url: str, frame_locals: dict[str, Any]) -> bool:
    """*session* is asked for its page's history by the read of the page's state at *url*.

    A *matching* of :class:`Pause` on ``CDPSession.send``, bound with
    ``partial``.  The read is ``_emit_state``, the coroutine of the task
    the hook runs in, and ``url`` there is the address it started from: a
    read of the address before, still under way, is let go on.
    """
    if frame_locals["self"] is not session or frame_locals["method"] != "Page.getNavigationHistory":
        return False
    task = asyncio.current_task()
    reading = getattr(task.get_coro() if task is not None else None, "cr_frame", None)
    return reading is not None and reading.f_locals.get("url") == url


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_a_page_that_moves_on_while_its_state_is_read_is_not_told_under_the_title_it_left(
    daemon: Any, page_server: str
) -> None:
    """The address of a page is never told with the title of the page before it.

    A page's title and its history are asked for one after the other.
    One that moved on in between used to be told as the new address
    under the old title.
    """
    server, printer = daemon
    service = server.browser_tabs
    style_sent = _STYLE_GATES[page_server]
    leaving, dark = page_server + "leaving", page_server + "dark"
    assert service.open_for_user(leaving) is True
    tab_id = _events(printer, "openBrowserTab")[0]["tab_id"]
    _wait(lambda: _events(printer, "browserState", tab_id=tab_id, title="Leaving"), "the page")
    session = service._pages[tab_id].cdp
    assert session is not None
    asked = Pause(
        CDPSession.send.__code__, functools.partial(_reads_history, session, leaving + "#on")
    )
    with asked:
        # Within the document: its state is read again, the title first.
        go = {"type": "browserNavigate", "tab_id": tab_id, "action": "go"}
        server._handle_command({**go, "url": leaving + "#on"})
        assert asked.paused.wait(30), "the history of the page was never asked for"
        style_sent.set()
        # The page moves on; the daemon's loop is held and hears of it later.
        # The browser says so itself, on its DevTools port.
        _wait(lambda: dark in _browser_page_urls(service._profile_dir), "the page to move on")
        assert not asked.expired, "the read went on before the page had moved on"
    _wait(lambda: _events(printer, "browserState", tab_id=tab_id, title="Dark"), "the next page")
    assert not _events(printer, "browserState", tab_id=tab_id, url=dark, title="Leaving")


def _retry_logged(
    rec: Any, retries: list[tuple[float, float]], frame_locals: dict[str, Any]
) -> bool:
    """Log when *rec*'s refused screencast change is tried again, and the wait it hands on.

    A *matching* of :class:`Pause` on ``_retry_cast``, bound with ``partial``:
    the hook runs on the service's loop, as the timer of the retry fires.
    """
    if frame_locals["rec"] is rec:
        retries.append((time.monotonic(), frame_locals["retry_in"]))
    return False


def _last_at_slowest_pace(retries: list[tuple[float, float]], count: int) -> list[float]:
    """When the last *count* of *retries* came, once each of them handed on the longest wait."""
    last = retries[-count:]
    if len(last) == count and all(retry_in == _CAST_RETRY_MAX for _, retry_in in last):
        return [at for at, _ in last]
    return []


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_a_screencast_chrome_will_not_change_is_tried_again_at_one_pace_however_often_it_was_asked(
    daemon: Any, page_server: str
) -> None:
    """The changes Chrome refused are not tried again each for itself.

    The page's DevTools session is gone though the page is open, so
    Chrome refuses every change of its screencast.  Each of the five
    sizes its viewer reported meanwhile used to be tried again for as
    long as the page was open, five times as often as one.

    The retries are logged on the service's loop as their timers fire.
    Once the last size is the one the service holds, four in a row at
    the slowest pace are waited for: one change tried again comes no
    sooner than ``_CAST_RETRY_MAX`` after its last try, whatever the
    load, and five would come five to that time.
    """
    server, printer = daemon
    service = server.browser_tabs
    assert service.open_for_user(page_server) is True
    tab_id = _events(printer, "openBrowserTab")[0]["tab_id"]
    viewer = _Viewer(server, printer, tab_id, "c1")
    viewer.show(500, 400)
    _wait(viewer.frames, "a frame of the page")
    rec = service._pages[tab_id]
    session = rec.cdp
    assert service._loop is not None and session is not None
    asyncio.run_coroutine_threadsafe(session.detach(), service._loop).result(10)
    retries: list[tuple[float, float]] = []
    logging_retries = functools.partial(_retry_logged, rec, retries)
    with Pause(BrowserTabService._retry_cast.__code__, logging_retries):
        for width in range(510, 560, 10):
            viewer.show(width, 400)
        _wait(lambda: rec.viewers["c1"][:2] == (550, 400), "the last size to be taken")
        asked = len(retries)
        tried_at = _wait(
            lambda: _last_at_slowest_pace(retries[asked:], 4),
            "the change to be tried again at the slowest pace",
            timeout=60,
        )
    paces = [later - earlier for earlier, later in zip(tried_at, tried_at[1:])]
    assert min(paces) >= _CAST_RETRY_MAX, paces


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_a_viewer_larger_than_any_screen_is_shown_the_largest_page_there_is(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A size the browser takes for no page is cut to the largest it is given.

    Chrome refuses a viewport of more than 10,000,000 pixels a side.
    The page then kept the size it had while the service took it for
    the size reported, and no frame of that size ever came.
    """
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server, printer = daemon
    assert server.browser_tabs.open_for_user(page_server) is True
    viewer = _Viewer(server, printer, _events(printer, "openBrowserTab")[0]["tab_id"], "c1")
    viewer.show(20_000_000, 400)
    viewer.frame((_MAX_VIEWPORT_SIDE, 400), (_MAX_VIEWPORT_SIDE, 400))
    viewer.show(500, 400)
    viewer.frame((500, 400), (500, 400))


def _hide_xvfb(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Leave the daemon no Xvfb to start: its browser then runs headless.

    A PATH with every current executable except Xvfb, so browser
    discovery (KISS_BROWSER, installed browsers) keeps working.
    """
    web_stealth.stop_virtual_display()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for entry in os.environ["PATH"].split(os.pathsep):
        for exe in Path(entry).glob("*") if Path(entry).is_dir() else ():
            if exe.name != "Xvfb" and not (bin_dir / exe.name).is_symlink():
                (bin_dir / exe.name).symlink_to(exe)
    monkeypatch.setenv("PATH", str(bin_dir))
    assert shutil.which("Xvfb") is None


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_without_xvfb_the_tab_falls_back_to_masked_headless(
    daemon: Any, monkeypatch: pytest.MonkeyPatch, page_server: str, tmp_path: Path
) -> None:
    """No Xvfb binary: real headless mode, with the HeadlessChrome UA token masked."""
    server, printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    _hide_xvfb(monkeypatch, tmp_path)
    asked = _machine_xdg_settings(monkeypatch, tmp_path)
    assert service.open_for_user(page_server) is True
    tab_id = _events(printer, "openBrowserTab")[0]["tab_id"]
    _wait(lambda: _events(printer, "browserState", tab_id=tab_id, title="Tall"), "state")
    assert web_stealth.virtual_display() is None
    assert "HeadlessChrome" not in _evaluate(service, tab_id, "navigator.userAgent")
    assert _evaluate(service, tab_id, "navigator.webdriver") is False
    # Headless Chrome shows the same invisible security-key dialog.
    assert _evaluate(service, tab_id, "typeof window.PublicKeyCredential") == "undefined"
    # And the same invisible question before it opens a desktop app.
    try:
        _assert_app_link_page_stays_clickable(
            server, printer, tab_id, page_server + "app-link", asked
        )
    except AssertionError as lost:
        # Only a click that never reached the page: a page that did not load is no dialog.
        if sys.platform != "darwin" or "to reach the page" not in str(lost):
            raise
        pytest.xfail(
            "open defect of web_stealth.external_app_guard: it keeps Chrome from asking only "
            "on Linux, so on a Mac where an application handles slack:// (Slack.app) headless "
            "Chrome asks unseen and the page takes no click after it opened the link"
        )


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_open_for_user_focuses_every_surface_and_reports_failures(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sign-in hand-off opens a focused tab everywhere and blocks until it loads."""
    server, printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")

    assert service.open_for_user(page_server) is True
    # Announced to every surface (tabId ""), then focused everywhere: the
    # user has to act on the page, so no surface stays on another tab.
    opened = _events(printer, "openBrowserTab")
    assert [event["focus"] for event in opened] == [False, True]
    assert {event["tabId"] for event in opened} == {""}
    tab_id = opened[0]["tab_id"]
    assert opened[1]["tab_id"] == tab_id
    _wait(lambda: _events(printer, "browserState", tab_id=tab_id, title="Tall"), "state")
    assert _evaluate(service, tab_id, "location.href") == page_server

    # A page that cannot load is no hand-off: the blank tab is closed again.
    assert service.open_for_user("http://127.0.0.1:9/") is False
    _wait(lambda: len(_events(printer, "closeBrowserTab")) == 1 or None, "tab closed")
    assert set(service._pages) == {tab_id}

    # After shutdown nothing can be opened, and the failure is reported, not raised.
    service.shutdown()
    assert service.open_for_user(page_server) is False


def _handed_over(service: BrowserTabService, printer: MemoryPrinter, url: str) -> str:
    """Hand *url* to the user in a new tab (KISS_HEADLESS set by the caller); the tab's id."""
    assert service.open_for_user(url) is True
    return str(_events(printer, "openBrowserTab", focus=True)[-1]["tab_id"])


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_an_agent_takes_the_tab_of_a_hand_off_once_and_by_its_exact_url(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tab a page was handed to the user in is an agent's to take: once, by that exact URL.

    Never a tab a surface opened itself.  The take announces nothing
    (every surface shows the tab already) and names the endpoint an
    agent's own tab is driven through.
    """
    server, printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    url = page_server + "sign-in?state=1"
    # Nothing was handed over: no browser is launched to find that out.
    assert service.take_for_agent(url) is None
    assert service._context is None

    tab_id = _handed_over(service, printer, url)
    own = page_server + "own"
    server._handle_command({"type": "browserOpen", "url": own, "connId": "c1"})
    _wait(lambda: _events(printer, "browserState", url=own), "the tab a surface opened")
    assert service.take_for_agent(own) is None and service.take_for_agent("") is None
    assert service.take_for_agent(page_server) is None  # not the URL that was handed over

    opened = len(_events(printer, "openBrowserTab"))
    tab = service.take_for_agent(url)
    assert tab is not None
    assert (tab.tab_id, tab.target_id) == (tab_id, service._pages[tab_id].target_id)
    assert service.take_for_agent(url) is None  # handed out once
    assert len(_events(printer, "openBrowserTab")) == opened
    assert not _events(printer, "closeBrowserTab")
    assert _evaluate(service, tab_id, "location.href") == url
    relay = service._relay  # a browser nobody sits at is driven through the relay
    assert relay is not None and tab.cdp_url == relay.url == service.open_for_agent().cdp_url

    # A page handed over twice: the tab every surface switched to last goes first,
    # and the page waits for the user as long as one of its tabs does.
    twice = page_server + "sign-in?state=2"
    older, newer = (_handed_over(service, printer, twice) for _ in range(2))
    first = service.take_for_agent(twice)
    assert service.waits_for_user(twice)
    second = service.take_for_agent(twice)
    assert first is not None and second is not None
    assert (first.tab_id, second.tab_id) == (newer, older)
    assert not service.waits_for_user(twice)


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_a_hand_off_tab_that_is_closing_is_not_taken(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tab on its way out is nobody's to take, nor is anything left to take once it is gone."""
    server, printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    tab_id = _handed_over(service, printer, page_server)

    # A page that closed by itself is gone before the service has dropped its tab.
    # It closes once it has loaded: Chromium swallows a close that reaches it within
    # some 10 ms of the navigation's commit (see _close_page), where a machine with
    # three times as much work as cores put this one in 8 of 40 runs, and nothing
    # closes this page through DevTools then, as the service does for its own closes.
    gone = page_server + "?gone"
    gone_id = _handed_over(service, printer, gone)
    _wait(lambda: _events(printer, "browserState", tab_id=gone_id, title="Tall"), "the page")
    page = service._pages[gone_id].page
    loop = service._loop
    assert loop is not None
    with Pause(BrowserTabService._on_page_closed.__code__, lambda local: True) as dropping:
        asyncio.run_coroutine_threadsafe(page.close(), loop)
        assert dropping.paused.wait(10)
        assert service.take_for_agent(gone) is None and not service.waits_for_user(gone)

    # The service's loop is held between its decision to close and the close itself.
    with Pause(_dispatch.__code__, lambda local: True) as closing:
        service.close(tab_id)
        assert closing.paused.wait(10)
        assert service.take_for_agent(page_server) is None
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "the tab closed")
    assert service.take_for_agent(page_server) is None


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_a_stop_while_a_hand_off_tab_is_taken_closes_the_tab(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Stop landing as the tab is handed out closes it: taken already, it would be nobody's."""
    server, printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    tab_id = _handed_over(service, printer, page_server)
    fired = threading.Event()

    with (
        Pause(
            BrowserTabService._agent_endpoint.__code__,
            functools.partial(stop_once, fired),
        ),
        pytest.raises(ToolCallInterrupted),
    ):
        service.take_for_agent(page_server)

    assert fired.is_set()
    _wait(lambda: _events(printer, "closeBrowserTab", tab_id=tab_id), "the tab closed")
    assert service.take_for_agent(page_server) is None


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_a_sign_in_started_again_opens_a_fresh_tab_once_none_waits_for_it(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hand-off repeated at once opens the page again when no tab of it waits any more.

    The service is registered as the daemon registers it.  While a tab
    of the page waits, the reopen guard of ``kiss.core.browser_handoff``
    answers with it (no further tab).  A tab an agent took over, or one
    that was closed (here by the Stop that lands in its take), no longer
    counts: the sign-in that is started again gets a fresh tab, which
    the agent can take.
    """
    service = daemon[0].browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    url = page_server + "sign-in?again=1"
    set_browser_tab_opener(service.open_for_user, service.waits_for_user)
    try:
        assert open_for_user(url) == BROWSER_TAB and open_for_user(url) == BROWSER_TAB
        (first,) = service._pages
        taken = service.take_for_agent(url)
        assert taken is not None and taken.tab_id == first

        assert open_for_user(url) == BROWSER_TAB
        (second,) = set(service._pages) - {first}
        # Handed over once more by another caller of the service: two tabs of the page wait.
        assert service.open_for_user(url) is True
        (third,) = set(service._pages) - {first, second}
        service.close(second)
        _wait(lambda: second not in service._pages, "the tab closed")
        assert open_for_user(url) == BROWSER_TAB and set(service._pages) == {first, third}

        fired = threading.Event()
        with (
            Pause(
                BrowserTabService._agent_endpoint.__code__,
                functools.partial(stop_once, fired),
            ),
            pytest.raises(ToolCallInterrupted),
        ):
            service.take_for_agent(url)
        _wait(lambda: third not in service._pages, "the tab closed")
        assert open_for_user(url) == BROWSER_TAB
        (fourth,) = set(service._pages) - {first}
        again = service.take_for_agent(url)
        assert again is not None and again.tab_id == fourth
    finally:
        set_browser_tab_opener(None)


def _task_on(loop: asyncio.AbstractEventLoop, coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
    """Start *coro* as a task on the service's loop (what ``wait_for`` cancels on a timeout)."""
    started: concurrent.futures.Future[asyncio.Task[Any]] = concurrent.futures.Future()
    loop.call_soon_threadsafe(lambda: started.set_result(loop.create_task(coro)))
    return started.result(5)


async def _cancelled(task: asyncio.Task[Any]) -> bool:
    await asyncio.wait({task})
    return task.cancelled()


def _attach_noted(attaches: dict[int, asyncio.Task[Any]], local: dict[str, Any]) -> bool:
    """Note the task that attaches a page, by the page, and let it go on.

    A *matching* of :class:`Pause` on ``_attach_cdp``, bound with ``partial``.
    """
    task = asyncio.current_task()
    if task is not None:
        attaches.setdefault(id(local["page"]), task)
    return False


def _attached_new_page(attaches: dict[int, asyncio.Task[Any]], local: dict[str, Any]) -> bool:
    """A new page's ``_register`` resumed with its CDP session: the attach of the page has ended.

    It resumes before that too (the page's opener is asked for first, and
    the attach takes several answers of the browser), and is let go on then.
    """
    attach = attaches.get(id(local.get("page")))
    return (
        local.get("is_new") is True and "cdp" not in local and attach is not None and attach.done()
    )


def _coroutine_name(task: asyncio.Task[Any] | None) -> str:
    """The qualified name of the coroutine *task* runs (``""`` for no task)."""
    return getattr(task.get_coro() if task is not None else None, "__qualname__", "")


def _entered_by_page_event(local: dict[str, Any]) -> bool:
    """``_register`` entered by the context's own ``page`` registration (a task of its own)."""
    return _coroutine_name(asyncio.current_task()).endswith("._register")


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.parametrize("held_at", [_attached_new_page, _entered_by_page_event])
def test_an_open_cancelled_while_its_page_attaches_leaves_no_page_behind(
    live_daemon: TwoClientHarness, page_server: str, monkeypatch: pytest.MonkeyPatch,
    held_at: Callable[..., bool],
) -> None:
    """An open cancelled during the page's attach closes that page instead of losing it.

    ``asyncio.wait_for(_open, _OPEN_TIMEOUT)`` cancels the open's task;
    landing inside ``_register`` (a browser slow to answer CDP) it used
    to leave the page behind: attached by the context's own ``page``
    registration, it was announced as a blank tab nobody asked for,
    or, when the open's registration was the one cancelled, it stayed
    open in the browser with no record, so no surface showed it and
    nothing could close it.  The open's task is cancelled at exactly
    that point: the loop is held when the new page's ``_register``
    resumes with its CDP session, and the cancel is queued before it
    goes on.  Afterwards the browser holds the first tab alone.

    Held instead where the ``page`` event registers the new page, the
    cancel lands earlier, while the open still awaits ``new_page()``:
    the open then had no page to close, and the tab the page event
    announced stayed open on every surface.

    The surfaces are two real clients of a real daemon: what each was
    told to open and to close is read off its own connection.
    """
    service = live_daemon.server._agent_server.browser_tabs
    surfaces = [live_daemon.open_client(name) for name in ("a", "b")]
    monkeypatch.setenv("KISS_HEADLESS", "1")
    assert service.open_for_user(page_server) is True
    first = live_daemon.wait_event(surfaces[0], "openBrowserTab")["tab_id"]
    loop = service._loop
    context = service._context
    assert loop is not None and context is not None
    # The first tab, plus the blank page a persistent context starts with.
    pages_before = set(context.pages)

    # The attach of each page is a task of its own, noted as it starts: the
    # hold at the attached page is taken once that task has ended.
    attaches: dict[int, asyncio.Task[Any]] = {}
    attach_noted = Pause(_attach_cdp.__code__, functools.partial(_attach_noted, attaches))
    at_attached = held_at is _attached_new_page
    attaching = Pause(
        BrowserTabService._register.__code__,
        functools.partial(held_at, attaches) if at_attached else held_at,
    )
    with Pauses(attaching, attach_noted):
        task = _task_on(loop, service._open(page_server, ""))
        assert attaching.paused.wait(30), "the new page never reached its attach"
        loop.call_soon_threadsafe(task.cancel)
        assert not attaching.expired, "the page went on before the cancel was queued"
        attaching.release()
    assert asyncio.run_coroutine_threadsafe(_cancelled(task), loop).result(30) is True

    _wait(lambda: set(context.pages) == pages_before or None, "the unwanted page to close")
    _wait(lambda: set(service._pages) == {first} or None, "the unwanted page to be forgotten")
    with service._lock:
        assert set(service._by_page) == {id(service._pages[first].page)}
    # The browser is intact: the next open lands in it.
    assert service.open_for_user(page_server) is True
    assert service._context is context and len(context.pages) == len(pages_before) + 1
    (second,) = set(service._pages) - {first}
    # A connection gets its frames in the daemon's order: once it is
    # told to focus the new tab, a blank tab the page event's
    # registration announced meanwhile was closed again there, and
    # the first tab was not.
    for surface in surfaces:
        live_daemon.wait_event(surface, "openBrowserTab", tab_id=second, focus=True)
        opened = {e["tab_id"] for e in surface.of_type("openBrowserTab")}
        closed = {e["tab_id"] for e in surface.of_type("closeBrowserTab")}
        assert opened - closed == {first, second}, (surface.name, opened, closed)


def _options(cmdline: bytes) -> list[bytes]:
    """The arguments of a process, from its ``/proc`` *cmdline*, with the spaces they have.

    Each is ended by a NUL.  Chromium rewrites its own process title, after
    which ``cmdline`` is one piece, the arguments joined by spaces: that
    piece is cut where an option begins (`` --``), so the value of an
    option keeps its spaces.
    """
    pieces = cmdline.rstrip(b"\0").split(b"\0")
    if len(pieces) > 1:
        return pieces
    first, *options = pieces[0].split(b" --")
    return [first, *(b"--" + option for option in options)]


class _Identity(NamedTuple):
    """What a scan reads of a process in ``/proc``, by which the process is known again.

    The start time names the process with its pid: a later owner of the
    pid started later.  The parent and the command line are what a scan
    matches a process on; one that has exec'd another program keeps its
    pid and its start time, and has another command line.
    """

    started: int
    parent: int
    cmdline: bytes


class _Found(int):
    """The pid of a process a scan found, with the :class:`_Identity` the scan read of it.

    :func:`_pin` takes no other pid, and keeps here the pidfd that pins
    the process until :func:`_unpin`; :func:`_stop`, whether it is stopped.
    """

    identity: _Identity
    pidfd: int | None
    stopped: bool

    def __new__(cls, pid: int, identity: _Identity) -> _Found:
        found = super().__new__(cls, pid)
        found.identity = identity
        found.pidfd = None
        found.stopped = False
        return found


def _read(pid: int | str) -> tuple[bytes, _Identity]:
    """The state process *pid* is in now, and its :class:`_Identity`.

    The fields of its ``/proc`` stat are counted after its name, which
    may be any bytes at all: 0 is the state, 1 the parent, 19 the start
    time.  The command line is read after them: it is that process's if
    the process still runs afterwards, for its pid was its own until then.
    """
    fields = Path(f"/proc/{pid}/stat").read_bytes().rpartition(b")")[2].split()
    cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    return fields[0], _Identity(int(fields[19]), int(fields[1]), cmdline)


def _processes() -> Iterator[_Found]:
    """Every process that runs, as a scan of ``/proc`` finds it: a zombie has exited."""
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            state, identity = _read(entry.name)
        except (FileNotFoundError, ProcessLookupError):
            continue  # it has exited since it was listed; no other failure to read it says so
        if state != b"Z":
            yield _Found(int(entry.name), identity)


def _found_in(scan: Iterable[_Found], pid: int) -> _Found:
    """Process *pid* as *scan* found it: the pid :func:`_stop` takes."""
    (found,) = [process for process in scan if process == pid]
    return found


def _browser_pid(profile_dir: Path) -> _Found:
    """The browser process of *profile_dir*: the profile on its command line, no ``--type``."""
    own = f"--user-data-dir={profile_dir}".encode()
    browsers = []
    for process in _processes():
        options = _options(process.identity.cmdline)
        if own in options and not any(option.startswith(b"--type=") for option in options):
            browsers.append(process)
    assert len(browsers) == 1, browsers
    return browsers[0]


@pytest.mark.skipif(sys.platform != "linux", reason="/proc")
@pytest.mark.parametrize("retitled", [False, True], ids=["arguments", "title"])
def test_the_browser_of_a_profile_whose_path_has_a_space_is_found(
    tmp_path: Path, retitled: bool
) -> None:
    """The profile is one whole option of its browser, in its arguments or its rewritten title.

    A temp root named "KISS builds" used to name no browser: the option
    was cut at its space.  A process of the browser's own (``--type``) is
    not the browser, nor is the browser of a profile whose path begins alike.
    """
    profile = tmp_path / "KISS builds" / "profile"
    option = f"--user-data-dir={profile}"
    cat = shutil.which("cat")
    assert cat is not None
    sleeper = ["python", "-c", "import time; time.sleep(60)"]
    processes = ([option, "--flag"], ["--type=renderer", option], [option + " 2", "--flag"])
    started: list[subprocess.Popen[bytes]] = []
    try:
        for arguments in processes:
            if retitled:
                # A title is the arguments joined by spaces, in one piece.
                argv, program = [" ".join(["chrome", *arguments])], cat
            else:
                argv, program = [*sleeper, *arguments], sys.executable
            started.append(subprocess.Popen(argv, executable=program, stdin=subprocess.PIPE))
        assert _browser_pid(profile) == started[0].pid
    finally:
        for proc in started:
            proc.kill()
            proc.communicate()


def _entered_by_open(local: dict[str, Any]) -> bool:
    """``_register`` entered by the open's ``_new_tab`` (inside the open's task)."""
    return _coroutine_name(asyncio.current_task()).endswith("._open")


async def _tasks_running(name: str) -> int:
    return len([task for task in asyncio.all_tasks() if _coroutine_name(task).endswith(name)])


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.skipif(sys.platform != "linux", reason="SIGSTOP and /proc")
def test_a_cancelled_open_whose_browser_stops_answering_settles_within_the_bound(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cleanup of a cancelled open does not wait for an attachment that never comes.

    The context's ``page`` event registers a new page first (its task
    is queued before the ``new_page`` reply wakes the open), so the
    open's own registration is the second one, waiting on
    ``attached``; the open's cancel hits that wait and leaves the
    page event's attach running.  A browser that stops answering
    (here: SIGSTOP, sent while the loop is held at the page event's
    ``_register`` entry) never completes that attach: the attach is
    bounded (``_ATTACH_TIMEOUT``), so the registration forgets the
    page and the cleanup takes the bounded close path instead of
    waiting on ``attached`` for good with the record and the page
    behind it.  Once the browser answers again the queued close takes
    the page down, and the next open lands in the same browser.
    """
    server, printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    assert service.open_for_user(page_server) is True
    first = _events(printer, "openBrowserTab")[0]["tab_id"]
    loop = service._loop
    context = service._context
    assert loop is not None and context is not None
    pages_before = set(context.pages)
    pid = _browser_pid(service._profile_dir)

    page_event = Pause(BrowserTabService._register.__code__, _entered_by_page_event)
    open_side = Pause(BrowserTabService._register.__code__, _entered_by_open)
    stopped = False
    try:
        with Pauses(page_event, open_side):
            task = _task_on(loop, service._open(page_server, ""))
            assert page_event.paused.wait(30), "the page event never registered the new page"
            _stop(pid)
            stopped = True
            page_event.release()
            assert open_side.paused.wait(30), "the open never reached its own registration"
            # Queued behind the held step: the cancel lands once the
            # open waits on ``attached``.
            loop.call_soon_threadsafe(task.cancel)
            open_side.release()
        assert asyncio.run_coroutine_threadsafe(_cancelled(task), loop).result(30) is True

        def settled() -> bool:
            with service._lock:
                forgotten = set(service._pages) == {first}
            cleanups = asyncio.run_coroutine_threadsafe(
                _tasks_running("._close_unwanted"), loop,
            ).result(10)
            return forgotten and cleanups == 0

        _wait(
            settled,
            "the cancelled open's page to be forgotten and its cleanup to end",
            timeout=_ATTACH_TIMEOUT + _CLOSE_TIMEOUT + 10,
        )
        # Never attached, never announced.
        assert {e["tab_id"] for e in _events(printer, "openBrowserTab")} == {first}
    finally:
        if stopped:
            _unpin(pid)
    # The close sent to the stopped browser takes the page down once it answers again.
    _wait(lambda: set(context.pages) == pages_before or None, "the unwanted page to close")
    with service._lock:
        assert set(service._by_page) == {id(service._pages[first].page)}
    assert not _events(printer, "closeBrowserTab", tab_id=first)
    assert service.open_for_user(page_server) is True
    assert service._context is context and len(context.pages) == len(pages_before) + 1


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.skipif(sys.platform != "linux", reason="SIGSTOP and /proc")
def test_an_open_whose_browser_stops_answering_fails_and_closes_its_page(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An open whose attach reaches its bound fails, and its page is closed, not left behind.

    Nobody cancels this open: an agent thread's ``open_for_user`` just
    waits it out.  The browser stops answering (SIGSTOP, sent while the
    loop is held at the page event's ``_register`` entry) once the page
    exists, so the attach reaches ``_ATTACH_TIMEOUT``, both
    registrations forget the page and the open fails within that bound.
    The page used to be the failed open's only loose end: alive in the
    browser once it answered again, with no record, so no surface showed
    it and nothing could close it.  The failed open closes it like a
    cancelled one does, and the next open lands in the same browser.
    """
    server, printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    assert service.open_for_user(page_server) is True
    first = _events(printer, "openBrowserTab")[0]["tab_id"]
    context = service._context
    assert context is not None
    pages_before = set(context.pages)
    pid = _browser_pid(service._profile_dir)

    page_event = Pause(BrowserTabService._register.__code__, _entered_by_page_event)
    agent_thread = concurrent.futures.ThreadPoolExecutor(1)
    stopped = False
    try:
        with page_event:
            opening = agent_thread.submit(service.open_for_user, page_server)
            assert page_event.paused.wait(30), "the page event never registered the new page"
            _stop(pid)
            stopped = True
            page_event.release()
        # Settled by the attach bound, not by the open's own (longer) one.
        assert opening.result(_ATTACH_TIMEOUT + 10) is False
        # Never attached, never announced.
        with service._lock:
            assert set(service._pages) == {first}
            assert set(service._by_page) == {id(service._pages[first].page)}
        assert {e["tab_id"] for e in _events(printer, "openBrowserTab")} == {first}
    finally:
        if stopped:
            _unpin(pid)
        agent_thread.shutdown()
    # The close sent to the stopped browser takes the page down once it answers again.
    _wait(lambda: set(context.pages) == pages_before or None, "the failed open's page to close")
    assert not _events(printer, "closeBrowserTab", tab_id=first)
    assert service.open_for_user(page_server) is True
    assert service._context is context and len(context.pages) == len(pages_before) + 1


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.skipif(sys.platform != "linux", reason="SIGSTOP")
def test_an_open_whose_driver_stops_answering_fails_within_the_attach_bound(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As above, with the driver stopped instead of the browser: the attach is bounded all the same.

    A Playwright call that is cancelled waits for the driver to say it
    is aborted, which a stopped driver never says: the attach's own
    timeout used to wait on it, and the open with it, for ``_OPEN_TIMEOUT``.
    """
    server, printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    assert service.open_for_user(page_server) is True
    assert service._playwright is not None
    # As a scan finds it: _stop checks that it is that process still.
    driver = _found_in(_drivers(), service._playwright._impl_obj._connection._transport._proc.pid)
    page_event = Pause(BrowserTabService._register.__code__, _entered_by_page_event)
    agent_thread = concurrent.futures.ThreadPoolExecutor(1)
    stopped = False
    try:
        with page_event:
            opening = agent_thread.submit(service.open_for_user, page_server)
            assert page_event.paused.wait(30), "the page event never registered the new page"
            _stop(driver)
            stopped = True
            page_event.release()
        assert opening.result(_ATTACH_TIMEOUT + _CLOSE_TIMEOUT + 10) is False
        assert {e["tab_id"] for e in _events(printer, "openBrowserTab")} == {"browser__1"}
    finally:
        if stopped:
            _unpin(driver)
        agent_thread.shutdown()
    assert service.open_for_user(page_server) is True


def _children(parent: int) -> dict[_Found, bytes]:
    """The live child processes of *parent*, each with its command line (NULs as spaces)."""
    return {
        process: process.identity.cmdline.replace(b"\0", b" ")
        for process in _processes()
        if process.identity.parent == parent
    }


def _drivers() -> set[_Found]:
    """The Playwright drivers (``node ... run-driver``) this test process runs."""
    return {pid for pid, args in _children(os.getpid()).items() if b"run-driver" in args}


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.skipif(sys.platform != "linux", reason="/proc")
def test_an_open_cancelled_while_its_driver_starts_leaves_no_driver_behind(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The driver a cancelled first open was starting is stopped once it has started.

    The cancel used to end the wait for the driver's hello and leave
    the driver running, nobody's to stop, until the daemon exited.
    """
    server, _printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    before = _drivers()
    with service._lock:
        loop = service._ensure_loop_locked()
    spawned = Pause(PipeTransport.run.__code__, any_call)  # the driver runs, before its hello
    with spawned:
        task = _task_on(loop, service._open(page_server, ""))
        assert spawned.paused.wait(90), "the open never started a driver"
        driver = _drivers() - before
        assert driver
        loop.call_soon_threadsafe(task.cancel)
    assert not spawned.expired
    assert asyncio.run_coroutine_threadsafe(_cancelled(task), loop).result(30) is True
    _wait(lambda: not any(map(_runs, driver)), "the driver to be stopped", _TEARDOWN_TIMEOUT + 10)
    assert _drivers() == before
    assert service._playwright is None
    assert service.open_for_user(page_server) is True


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.skipif(sys.platform != "linux", reason="SIGSTOP and /proc")
def test_a_shutdown_while_the_driver_has_not_said_hello_ends_the_driver(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A driver stopped (SIGSTOP) before its hello is killed by the shutdown of its first open.

    Its start was only waited for: the shutdown cancelled the wait and
    the start, and the driver lived on, nobody's, once let go on.
    """
    server, _printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    before = _drivers()
    spawned = Pause(PipeTransport.run.__code__, any_call)
    agent_thread = concurrent.futures.ThreadPoolExecutor(1)
    stopped: set[_Found] = set()
    try:
        with spawned:
            opening = agent_thread.submit(service.open_for_user, page_server)
            assert spawned.paused.wait(90), "the open never spawned a driver"
            stopped = _drivers() - before
            assert stopped
            for pid in stopped:
                _stop(pid)
        started = time.monotonic()
        service.shutdown()
        assert time.monotonic() - started < _CLOSE_TIMEOUT + 2 * _TEARDOWN_TIMEOUT + 5
        assert opening.result(10) is False
        _wait(lambda: _drivers() == before, "the driver to be killed", 5)
    finally:
        for pid in stopped:
            _unpin(pid)
        agent_thread.shutdown()


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.skipif(sys.platform != "linux", reason="SIGSTOP and /proc")
def test_a_shutdown_while_a_failed_launch_stops_its_driver_ends_the_driver(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The driver of a launch that failed is ended, though the shutdown cancels the open.

    The open had taken the driver from the service and stopped it
    itself: cancelled, it left a driver that did not exit running.
    """
    server, _printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    monkeypatch.setenv("KISS_BROWSER", str(_fake_binary(tmp_path, "not-a-browser")))
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "no-browsers"))
    before = _drivers()
    stopping = Pause(_stop_driver.__code__, any_call)
    agent_thread = concurrent.futures.ThreadPoolExecutor(1)
    stopped: set[_Found] = set()
    try:
        with stopping:
            opening = agent_thread.submit(service.open_for_user, page_server)
            assert stopping.paused.wait(90), "the launch did not fail"
            stopped = _drivers() - before
            assert stopped
            for pid in stopped:
                _stop(pid)
        service.shutdown()
        assert opening.result(10) is False
        _wait(lambda: _drivers() == before, "the driver to be killed", 5)
    finally:
        for pid in stopped:
            _unpin(pid)
        agent_thread.shutdown()


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.skipif(sys.platform != "linux", reason="SIGSTOP and /proc")
def test_a_shutdown_while_an_open_ends_its_silent_browser_ends_it_all_the_same(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The teardown an open has begun is finished, though the shutdown cancels that open.

    The open finds the browser silent (its driver is stopped) and takes
    the browser and the driver to end them; the shutdown lands while it
    closes the relay.  Cancelled there, the open used to leave both
    running, and the shutdown's own teardown found nothing to end.
    """
    server, _printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    before = _drivers()
    assert service.open_for_user(page_server) is True
    browser = _browser_pid(service._profile_dir)
    drivers = _drivers() - before
    assert drivers and service._relay is not None
    closing = Pause(CdpRelay.close.__code__, any_call)
    agent_thread = concurrent.futures.ThreadPoolExecutor(2)
    failures: list[BaseException] = []
    stopping = threading.Thread(target=_shut_down, args=(service, failures))
    try:
        _pin(browser)  # held until it is seen gone
        for pid in drivers:
            _stop(pid)
        queued = threading.Event()  # set as it waits for the stop it put on the held loop
        waits = Pause(
            concurrent.futures.Future.result.__code__,
            functools.partial(noted_on, stopping, queued),
        )
        with Pauses(closing, waits):
            opening = agent_thread.submit(service.open_for_user, page_server)
            assert closing.paused.wait(_OPEN_TIMEOUT), "the open never ended the silent browser"
            stopping.start()
            assert queued.wait(10), "the shutdown never queued its stop"
        stopping.join(_CALL_TIMEOUT + 15)
        assert not stopping.is_alive()
        assert not failures, failures
        assert opening.result(10) is False
        _wait(lambda: not _runs(browser), "the browser to exit", 15)
        _wait(lambda: not any(map(_runs, drivers)), "the driver to exit", 15)
    finally:
        for pid in (browser, *drivers):
            _unpin(pid)
        if stopping.ident is not None:
            stopping.join(_CALL_TIMEOUT + 15)
        agent_thread.shutdown()
    assert not stopping.is_alive()


def _awaits_its_page(
    service: BrowserTabService,
    held: list[tuple[int, bool]],
    reached: threading.Event,
    frame_locals: dict[str, Any],
) -> bool:
    """Note an open that goes on to wait for the page it asked for, and what it holds there.

    A *matching* of :class:`Pause` on ``asyncio.shield``, bound with
    ``partial``.  ``_new_tab`` shields the creation of its page when
    the page has come, or is overdue and the browser, asked, has
    answered: *held* gets the creations outstanding at that point and
    whether the browser's lifecycle lock is taken, read on the loop.
    """
    creation = frame_locals.get("arg")
    if isinstance(creation, asyncio.Task) and _coroutine_name(creation).endswith("._create_page"):
        held.append((service._creating, service._launch_lock.locked()))
        reached.set()
    return False


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.skipif(sys.platform != "linux", reason="SIGSTOP and /proc")
def test_a_shutdown_behind_an_open_whose_page_is_slow_to_come_closes_the_browser(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shutdown does not wait behind an open whose browser answers but makes no page.

    Its renderers are stopped (SIGSTOP): the browser process answers,
    so the open waits for the page, holding the lock the teardown
    takes, for ``_OPEN_TIMEOUT``.  The shutdown used to give up after
    ``_CALL_TIMEOUT``, cancel the teardown with the open, and leave the
    browser and its driver running until the daemon exited.
    """
    server, _printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    before = _drivers()
    assert service.open_for_user(page_server) is True
    browser = _browser_pid(service._profile_dir)
    drivers = _drivers() - before
    renderers = [
        pid
        for zygote in _children(browser)
        for pid, args in _children(zygote).items()
        if b"--type=renderer" in args
    ]
    assert renderers
    agent_thread = concurrent.futures.ThreadPoolExecutor(1)
    try:
        for pid in (browser, *drivers):
            _pin(pid)  # held until each is seen gone
        for pid in renderers:
            _stop(pid)
        held: list[tuple[int, bool]] = []
        answered = threading.Event()
        awaiting = functools.partial(_awaits_its_page, service, held, answered)
        with Pause(asyncio.shield.__code__, awaiting):
            opening = agent_thread.submit(service.open_for_user, page_server)
            # Past the probe of the browser, which answered: the open waits on.
            assert answered.wait(_OPEN_TIMEOUT), "the open never waited on for its page"
        assert held == [(1, True)] and not opening.done()
        started = time.monotonic()
        service.shutdown()
        assert time.monotonic() - started < _CLOSE_TIMEOUT + 2 * _TEARDOWN_TIMEOUT + 5
        assert opening.result(10) is False
        _wait(lambda: not _runs(browser), "the browser to exit", 10)
        _wait(lambda: not any(map(_runs, drivers)), "the driver to exit", 10)
    finally:
        for pid in (browser, *drivers, *renderers):
            _unpin(pid)
        agent_thread.shutdown()


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.skipif(sys.platform != "linux", reason="SIGSTOP and /proc")
def test_a_first_open_whose_browser_stops_answering_leaves_no_browser_behind(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The browser a failed first open launched is closed with the page nobody wanted.

    As above, but the open is the service's first: its page was the
    only tab the browser would have had.  The failed open closed the
    page directly (it had no record, so no close listener), and nothing
    then noticed that the browser was left with no tab: it and its
    driver ran on, shown by no surface, where no last tab could be
    closed to end them.  The page's cleanup now closes a browser it
    leaves empty, which frees the profile for the next open.
    """
    server, printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    page_event = Pause(BrowserTabService._register.__code__, _entered_by_page_event)
    agent_thread = concurrent.futures.ThreadPoolExecutor(1)
    pid = 0
    try:
        with page_event:
            opening = agent_thread.submit(service.open_for_user, page_server)
            assert page_event.paused.wait(90), "the page event never registered the new page"
            pid = _browser_pid(service._profile_dir)
            _stop(pid)
            page_event.release()
        # Settled by the attach bound, not by the open's own (longer) one.
        assert opening.result(_ATTACH_TIMEOUT + 10) is False
        _resume(pid)  # it goes on, and stays pinned until it is seen gone
        _wait(
            lambda: service._context is None and service._playwright is None,
            "the browser left with no tab to be closed",
        )
        _wait(lambda: not _runs(pid), "the browser process to exit")
    finally:
        if pid:
            _unpin(pid)
        agent_thread.shutdown()
    # Never attached, never announced: no surface has a tab to drop.
    assert not _events(printer, "openBrowserTab") and not _events(printer, "closeBrowserTab")
    # The profile is free: the next open launches a browser of its own.
    assert service.open_for_user(page_server) is True
    assert len(service._pages) == 1 and _browser_pid(service._profile_dir) != pid


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.skipif(sys.platform != "linux", reason="SIGSTOP and /proc")
def test_an_interrupt_the_browser_does_not_answer_settles_and_closes_the_tab(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The input watchdog's recovery gives up within its bound on a browser that stops answering.

    ``interrupt`` first asks the page's CDP session to terminate the
    running script, then probes the page, and closes the tab when it
    still does not answer.  A browser that has stopped answering
    (SIGSTOP) answers neither request: the terminate request used to
    be unbounded, so the recovery never reached its probe nor the
    close fallback, and the wedged tab (and the agent's blocked input
    call behind the watchdog) stayed that way.  Both requests are
    bounded by ``_INTERRUPT_PROBE_TIMEOUT`` now, so the recovery falls
    through to the bounded close.  That close used to leave the tab to
    a browser that might answer again; one that answers a question
    needing no page no more than the page's is ended now, with its tab
    (``test_a_browser_that_answers_no_more_is_ended_with_its_driver``).
    """
    server, printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    assert service.open_for_user(page_server) is True
    tab_id = _events(printer, "openBrowserTab")[0]["tab_id"]
    loop = service._loop
    assert loop is not None
    pid = _browser_pid(service._profile_dir)
    _stop(pid)
    try:
        recovery = asyncio.run_coroutine_threadsafe(service._interrupt(tab_id), loop)
        # Settled by the probe, close and teardown bounds, not by the test's patience.
        bounds = _INTERRUPT_PROBE_TIMEOUT + 3 * _CLOSE_TIMEOUT + 2 * _TEARDOWN_TIMEOUT
        recovery.result(bounds + 10)
        # The browser never answered again: it is gone, and so is its tab on every surface.
        assert _events(printer, "closeBrowserTab", tab_id=tab_id) and not service._pages
        _wait(lambda: not _runs(pid), "the browser that answers no more to be ended")
    finally:
        _unpin(pid)


def test_shutdown_settles_an_outstanding_submission(daemon: Any) -> None:
    """Closing the private loop cancels outstanding futures and runs their finalizers.

    The request waits on an event nothing else refers to, and an event
    loop refers to its tasks weakly: a garbage collection while it
    waits must not take the request, whose future would then never end
    (seen on Windows, where a collection fell before the shutdown).
    """
    server, _printer = daemon
    service = server.browser_tabs
    waiting = threading.Event()
    finalized = threading.Event()

    async def pending_operation() -> None:
        # Run by the loop after this step, which ends at the wait below.
        asyncio.get_running_loop().call_soon(waiting.set)
        try:
            await asyncio.Event().wait()
        finally:
            finalized.set()

    future = service._run_threadsafe(pending_operation)
    assert waiting.wait(10)
    gc.collect()
    assert not finalized.is_set(), "a garbage collection took the waiting request"
    service.shutdown()
    assert future.done(), "shutdown abandoned the submitted future"
    assert future.cancelled()
    assert finalized.is_set(), "the pending operation's finalizer never ran"


@pytest.mark.parametrize("holds_the_loop", [False, True], ids=["past the drain", "past the join"])
def test_a_request_its_loop_did_not_end_is_let_go_with_the_loop(
    daemon: Any, holds_the_loop: bool
) -> None:
    """A request still cleaning up when its loop closes is not kept for good.

    Its task can never end on a closed loop, so what held it while it
    ran lets it go when the loop's thread ends (reviews 2026-11-30: a
    registry that only a finished task left kept it, its frames and
    the loop; one the shutdown emptied kept it when the shutdown had
    given up on a thread that ended later).  The cleanup either only
    outlasts the shutdown's wait for the requests, or holds the loop's
    thread itself until the shutdown has stopped waiting for it.
    """
    server, _printer = daemon
    service = server.browser_tabs
    waiting = threading.Event()
    release = threading.Event()
    requests: list[weakref.ref[asyncio.Task[Any]]] = []

    async def outlasts_the_shutdown() -> None:
        task = asyncio.current_task()
        assert task is not None
        requests.append(weakref.ref(task))
        asyncio.get_running_loop().call_soon(waiting.set)
        try:
            await asyncio.Event().wait()
        finally:
            if holds_the_loop:
                release.wait(60)
            await asyncio.sleep(60)

    service._run_threadsafe(outlasts_the_shutdown)
    thread = service._thread
    assert thread is not None
    try:
        assert waiting.wait(10)
        service.shutdown()
        assert thread.is_alive() is holds_the_loop
    finally:
        release.set()
        try:
            service.shutdown()  # a no-op past the one above; stops the loop if that never ran
        finally:
            thread.join(10)
            assert not thread.is_alive()
    gc.collect()
    assert requests[0]() is None, "the closed loop's request is still held"


def _registering_popup(local: dict[str, Any]) -> bool:
    """``_register`` entered for a page the browser opened itself."""
    return local.get("popup") is True


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.skipif(sys.platform != "linux", reason="SIGSTOP and /proc")
def test_a_popup_whose_attach_fails_is_closed_not_left_behind(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A popup the service cannot attach is closed like a failed open's page.

    A ``window.open`` page is registered by the context's ``page``
    event alone: no open waits for it, so when its attach reaches
    ``_ATTACH_TIMEOUT`` (the browser stops answering, SIGSTOP, once
    the popup exists) nothing used to close it.  The page lived on
    with no record: no surface showed it, nothing could close it, and
    it kept the browser alive.  The registration now closes a popup
    it gave up on, and the close lands once the browser answers.
    """
    server, printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    assert service.open_for_user(page_server) is True
    first = _events(printer, "openBrowserTab")[0]["tab_id"]
    loop = service._loop
    context = service._context
    assert loop is not None and context is not None
    pages_before = set(context.pages)
    pid = _browser_pid(service._profile_dir)

    popup_event = Pause(BrowserTabService._register.__code__, _registering_popup)
    stopped = False
    try:
        with popup_event:
            opening = asyncio.run_coroutine_threadsafe(
                service._pages[first].page.evaluate("void window.open('about:blank')"), loop,
            )
            assert popup_event.paused.wait(30), "the page event never registered the popup"
            _stop(pid)
            stopped = True
            popup_event.release()
        assert len(context.pages) == len(pages_before) + 1
        _wait(lambda: len(service._pages) == 2 or None, "the popup to be reserved")
        # Never attached, never announced: the registration forgets the popup within the bound.
        _wait(
            lambda: set(service._pages) == {first} or None,
            "the popup to be forgotten",
            timeout=_ATTACH_TIMEOUT + 10,
        )
    finally:
        if stopped:
            _unpin(pid)
    # The browser answers the ``window.open`` only now, and the close sent
    # to it meanwhile takes the popup down.
    opening.result(30)
    _wait(lambda: set(context.pages) == pages_before or None, "the popup to close")
    assert {e["tab_id"] for e in _events(printer, "openBrowserTab")} == {first}
    assert not _events(printer, "closeBrowserTab")


def _browser_page_urls(profile_dir: Path) -> list[str]:
    """The address of every page of *profile_dir*'s browser, as its DevTools port lists them."""
    port = (profile_dir / "DevToolsActivePort").read_text().split()[0]
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5) as answer:
        return [target["url"] for target in json.load(answer)]


def _arrival_noted(
    service: BrowserTabService, arrivals: list[tuple[Any, int]], local: dict[str, Any]
) -> bool:
    """Note a page the browser reports, with the creations the service has outstanding then.

    A *matching* of :class:`Pause` on ``_on_page``, bound with ``partial``.
    """
    arrivals.append((local["page"], service._creating))
    return False


def _unread_driver_output(service: BrowserTabService) -> bytes:
    """What the driver has written that the service's loop, held, has yet to read.

    Copied with ``tee(2)``, which leaves it in the pipe for the loop.
    """
    assert service._playwright is not None
    transport: Any = service._playwright._impl_obj._connection._transport
    proc = transport._proc
    pipe = proc.stdout._transport.get_extra_info("pipe")
    tee = ctypes.CDLL(None, use_errno=True).tee
    tee.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_size_t, ctypes.c_uint]
    tee.restype = ctypes.c_ssize_t
    out, into = os.pipe()
    try:
        copied = tee(pipe.fileno(), into, 1 << 16, 2)  # SPLICE_F_NONBLOCK: an empty pipe is no wait
        return os.read(out, copied) if copied > 0 else b""
    finally:
        os.close(out)
        os.close(into)


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.skipif(sys.platform != "linux", reason="tee(2) on the driver's pipe")
def test_a_popup_that_arrives_while_a_tab_is_being_opened_is_announced_as_a_popup(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A page's popup asks for the focus even when a surface opens a tab at that moment.

    The ``page`` event of a popup that arrived while an open was
    creating its own page was taken for that page: announced with
    ``popup: false, focus: false``, so no surface showing the browser
    followed it and a sign-in or consent window stayed in the
    background.  The open is held where it starts, and the service's
    loop with it, until the driver has reported the popup: the popup's
    page event then waits in the driver's pipe (where it is seen, and
    left), and is read once the open's page creation is in flight.
    The page opens its popup when the server answers for "/held.css":
    once the loop is held, with no call through it.
    """
    server, printer = daemon
    service = server.browser_tabs
    monkeypatch.setenv("KISS_HEADLESS", "1")
    assert service.open_for_user(page_server) is True
    first = _events(printer, "openBrowserTab")[0]["tab_id"]
    _wait(lambda: _events(printer, "browserState", tab_id=first, title="Tall"), "the page")
    _evaluate(
        service, first, "void fetch('/held.css').then(() => window.open('about:blank#popup'))"
    )
    arrivals: list[tuple[Any, int]] = []
    opening = Pause(BrowserTabService._new_tab.__code__, any_call)
    arriving = Pause(
        BrowserTabService._on_page.__code__, functools.partial(_arrival_noted, service, arrivals)
    )
    with Pauses(opening, arriving):
        server._handle_command({"type": "browserOpen", "url": "about:blank", "connId": "c1"})
        assert opening.paused.wait(30), "the open never started"
        _STYLE_GATES[page_server].set()
        _wait(
            lambda: b'"method":"page"' in _unread_driver_output(service),
            "the driver to report the popup",
        )
        assert not opening.expired, "the open went on before the popup was reported"
        opening.release()
        asked = _wait(
            lambda: _events(printer, "openBrowserTab", connId="c1"), "the tab asked for"
        )[0]
        announced = _wait(
            lambda: [
                e for e in _events(printer, "openBrowserTab")
                if e["tab_id"] not in (first, asked["tab_id"])
            ],
            "the popup announced",
        )
    # The popup came while the open's page was being created: taken for
    # that page when it came, and known for a popup by its opener.
    popup_page = service._pages[announced[0]["tab_id"]].page
    assert [creating for page, creating in arrivals if page is popup_page] == [1]
    assert [(e["popup"], e["focus"]) for e in announced] == [(True, True)]
    # The tab the surface asked for is no popup: everyone gets it unfocused, its asker focused.
    assert [
        (e["popup"], e["focus"]) for e in _events(printer, "openBrowserTab", tab_id=asked["tab_id"])
    ] == [(False, False), (False, True)]


def _exited(pidfd: int) -> bool:
    """Whether the process *pidfd* pins has exited, reaped or not: its pidfd is readable then."""
    poller = select.poll()  # not select.select, which takes no descriptor past 1023
    poller.register(pidfd, select.POLLIN)
    # Readable, and nothing else: a descriptor that is not open tells of no exit.
    return any(event & select.POLLIN for _fd, event in poller.poll(0))


def _pin(pid: int) -> None:
    """Pin the process a scan found as *pid* by a pidfd, held until :func:`_unpin`.

    The pidfd pins whatever has the pid now.  That is the process found
    if it has the start time found: the pid was its own from the scan
    on.  It is pinned only as what the scan found it as, with that
    parent and that command line, which a process that has exec'd
    another program has no more.  What is compared was read of the
    process pinned: it still runs after the read.  Pinned before what
    ends it, the process is seen gone by its pidfd (:func:`_runs`),
    whoever has its pid by then.
    """
    assert isinstance(pid, _Found), f"no scan found process {pid}"
    assert pid.pidfd is None, f"process {pid} is pinned already"
    try:
        fd = os.pidfd_open(pid)
    except OSError as error:
        if error.errno != errno.ENOSYS:
            raise
        # Not reached where these tests run: Linux has pidfds since 5.3.
        pytest.skip("no pidfd on this kernel: no process is stopped that cannot be told apart")
    try:
        now = _read(pid)[1]
        assert not _exited(fd), f"process {pid} has exited"
        assert now == pid.identity, (
            f"pid {pid} is not the process found: it is {now}, found as {pid.identity}"
        )
    except BaseException:
        os.close(fd)  # nothing was pinned: nothing for _unpin to find
        raise
    pid.pidfd = fd


def _stop(pid: int) -> None:
    """Stop (SIGSTOP) the process a scan found as *pid*, until :func:`_resume` or :func:`_unpin`.

    It is stopped through the pidfd that pins it: :func:`_pin`'s, taken
    here unless the test has pinned the process already.
    """
    assert isinstance(pid, _Found), f"no scan found process {pid}"
    assert not pid.stopped, f"process {pid} is stopped already"
    pinned = pid.pidfd is not None
    if not pinned:
        _pin(pid)
    assert pid.pidfd is not None
    try:
        signal.pidfd_send_signal(pid.pidfd, signal.SIGSTOP)
    except BaseException:
        if not pinned:
            _unpin(pid)  # nothing was stopped: nothing is left pinned for it
        raise
    pid.stopped = True


def _resume(pid: int) -> None:
    """Let the process :func:`_stop` stopped as *pid* go on, if it still runs: it stays pinned.

    Its pid may belong to another process by now: once the daemon has
    ended and reaped it, the pid is free for reuse, and the pidfd still
    names the process stopped.
    """
    if not isinstance(pid, _Found) or not pid.stopped:
        return  # _stop has not stopped it
    assert pid.pidfd is not None
    pid.stopped = False
    try:
        signal.pidfd_send_signal(pid.pidfd, signal.SIGCONT)
    except ProcessLookupError:
        pass  # it has exited


def _unpin(pid: int) -> None:
    """Let go of the process pinned as *pid*: it goes on if stopped, and its pidfd is closed."""
    if not isinstance(pid, _Found) or pid.pidfd is None:
        return  # nothing has pinned it
    try:
        _resume(pid)
    finally:
        os.close(pid.pidfd)
        pid.pidfd = None


def _runs(pid: int) -> bool:
    """Whether the process a scan found as *pid* still runs: not once it has exited, reaped or not.

    A pinned process is asked by its pidfd, whoever owns its pid by
    then; another, by the start time it was found with, which a later
    owner of its pid has not.  That one has gone when ``/proc`` has no
    entry of its pid to open or to read; a read that fails for another
    reason (no descriptor left, say) tells nothing of it and is raised.
    """
    assert isinstance(pid, _Found), f"no scan found process {pid}"
    if pid.pidfd is not None:
        return not _exited(pid.pidfd)
    try:
        state, now = _read(pid)
    except (FileNotFoundError, ProcessLookupError):
        return False  # reaped
    return state != b"Z" and now.started == pid.identity.started


@pytest.mark.skipif(sys.platform != "linux", reason="SIGSTOP, pidfd and /proc")
def test_only_the_process_a_scan_found_is_stopped() -> None:
    """``_stop`` stops the process a scan found, while it is what the scan found it as.

    A bare pid names whatever has it.  An earlier owner of the pid
    started earlier, and a process something else started has another
    parent: one is made of the shell here by a start time a tick off,
    the other by another parent.  The shell then execs ``cat``, which
    has its pid and its start time, and another command line.  Each is
    refused and left running: the shell goes on to exec, and ``cat``
    answers.  Found again, as what it runs now, it is stopped, let go
    on, stopped again and, killed, seen gone by its pidfd.  What has
    exited is not stopped either, a zombie or reaped.  With no
    descriptor left to read ``/proc`` with, a process that is not
    pinned is not taken for gone (the failed read is raised), and a
    pinned one still answers; let go on, it stays pinned.
    """
    command = ["sh", "-c", "read line; exec cat"]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0
    ) as shell:
        assert shell.stdin is not None and shell.stdout is not None
        os.set_blocking(shell.stdout.fileno(), False)
        for refusing in (_pin, _stop, _runs):
            with pytest.raises(AssertionError, match="no scan found"):
                refusing(shell.pid)
        _resume(shell.pid)  # nothing to let go on
        _unpin(shell.pid)  # nor to let go of
        found = as_shell = _found_in(_children(os.getpid()), shell.pid)
        try:
            earlier = as_shell.identity._replace(started=as_shell.identity.started - 1)
            adopted = as_shell.identity._replace(parent=os.getppid())
            for other in (earlier, adopted):
                with pytest.raises(AssertionError, match="not the process found"):
                    _stop(_Found(shell.pid, other))
            assert _runs(as_shell) and not _runs(_Found(shell.pid, earlier))
            with no_descriptor_left(), pytest.raises(OSError, match="Too many open files"):
                _runs(as_shell)  # unread is not gone
            shell.stdin.write(b"exec\n")
            _wait(lambda: _read(shell.pid)[1].cmdline == b"cat\0", "the shell to exec cat")
            with pytest.raises(AssertionError, match="not the process found"):
                _stop(as_shell)
            shell.stdin.write(b"on\n")
            assert _wait(shell.stdout.read, "cat to answer: it was left running") == b"on\n"
            assert as_shell.pidfd is None and _runs(as_shell)
            found = _found_in(_children(os.getpid()), shell.pid)
            _stop(found)
            _wait(lambda: _read(found)[0] == b"T", "the process to be stopped")
            with pytest.raises(AssertionError, match="stopped already"):
                _stop(found)
            with no_descriptor_left():
                assert _runs(found)  # asked by its pidfd, which takes no descriptor
            _resume(found)
            _wait(lambda: _read(found)[0] != b"T", "the process to go on")
            with pytest.raises(AssertionError, match="pinned already"):
                _pin(found)  # let go on, it stays pinned
            _stop(found)
            shell.kill()
            _wait(lambda: not _runs(found), "the stopped process to be seen gone by its pidfd")
            assert not _runs(as_shell)  # a zombie, by its state
            with pytest.raises(AssertionError, match="has exited"):
                _stop(as_shell)
            shell.wait()
        finally:
            _unpin(found)
            shell.kill()
    assert found.pidfd is None and not _runs(found)  # reaped: nothing has its start time
    with pytest.raises((ProcessLookupError, AssertionError)):  # no such pid, or another's by now
        _stop(found)


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
@pytest.mark.skipif(sys.platform != "linux", reason="SIGSTOP and /proc")
@pytest.mark.parametrize(
    ("silent", "then"),
    [
        ("driver", "close"),
        ("driver", "close and shutdown"),
        ("driver", "open"),
        ("driver", "open and shutdown"),
        ("browser", "close"),
    ],
)
def test_a_browser_that_answers_no_more_is_ended_with_its_driver(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch, silent: str, then: str
) -> None:
    """The next open launches a browser of its own; the stopped process is never resumed.

    Playwright ends a call that is cancelled once its driver has
    answered that it is aborted.  The overdue close of a tab waited for
    that answer with the browser's lifecycle lock held, and a shutdown
    for the lock.  Bounded, the close still left the page, the browser
    and the driver the service's: the next open waited for that driver
    to create its page with the lock held, the open's 90 s and longer
    than a shutdown waits, and so did every open after it.  A driver
    whose stop was overdue was left as it was: it kept its browser, and
    the browser the profile, from any other launch.  Now the call to a
    page that is overdue (the close of a tab, or an open's new page)
    has the browser asked a question that needs no page; unanswered,
    the browser is withdrawn with every tab, its driver killed, and the
    browser exits with it, or (the one stopped itself) is killed too.
    """
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server, printer = daemon
    service = server.browser_tabs
    assert service.open_for_user(page_server) is True
    assert service.open_for_user(page_server) is True
    tabs = {event["tab_id"] for event in _events(printer, "openBrowserTab")}
    browser = _browser_pid(service._profile_dir)
    assert service._process is not None and service._process[0] == browser
    # As a scan finds it: _stop checks that it is that process still.
    driver = _found_in(_drivers(), service._playwright._impl_obj._connection._transport._proc.pid)
    agent_thread = concurrent.futures.ThreadPoolExecutor(1)
    stopped = driver if silent == "driver" else browser
    try:
        for pid in (driver, browser):
            _pin(pid)  # held until both are seen gone
        _stop(stopped)
        started = time.monotonic()
        opening = None
        if then.startswith("close"):
            server._handle_command({"type": "browserClose", "tab_id": min(tabs)})
        else:
            opening = agent_thread.submit(service.open_for_user, page_server)
            _wait(lambda: service._creating, "the open to ask the driver for its page")
        if then.endswith("shutdown"):
            service.shutdown()
        if opening is not None:
            assert opening.result(_OPEN_TIMEOUT / 2) is False
        _wait(lambda: not _runs(driver) and not _runs(browser), "the driver and its browser to go")
        assert time.monotonic() - started < _OPEN_TIMEOUT / 2
        # Both tabs are gone from every surface, the one not touched included.
        assert {event["tab_id"] for event in _events(printer, "closeBrowserTab")} == tabs
        assert service._context is None and not service._pages
        if not then.endswith("shutdown"):
            assert service.open_for_user(page_server) is True
            assert len(service._pages) == 1 and _browser_pid(service._profile_dir) != browser
    finally:
        for pid in (driver, browser):
            _unpin(pid)
        agent_thread.shutdown()


# ---------------------------------------------------------------------------
# Sharpness: a frame has the pixels of its viewer's screen
# ---------------------------------------------------------------------------


class _Viewer:
    """A surface that shows a tab: it reports its viewport and acknowledges its frames."""

    def __init__(
        self, server: AgentServer, printer: MemoryPrinter, tab_id: str, conn_id: str
    ) -> None:
        self._server = server
        self._printer = printer
        self._tab_id = tab_id
        self._conn_id = conn_id
        self._acked = 0
        self._reported_at = 0

    def _send(self, kind: str, **fields: Any) -> None:
        self._server._handle_command(
            {"type": kind, "tab_id": self._tab_id, "connId": self._conn_id, **fields}
        )

    def frames(self) -> list[dict[str, Any]]:
        """Every frame the surface got so far, acknowledged."""
        frames = _events(self._printer, "browserFrame", tab_id=self._tab_id, connId=self._conn_id)
        for _ in frames[self._acked :]:
            self._send("browserFrameAck")
        self._acked = len(frames)
        return frames

    def show(self, width: int, height: int, **more: Any) -> None:
        """Report that the surface shows the tab *width* x *height* CSS px large (*more*: scale)."""
        self._reported_at = len(self.frames())
        self._send("browserViewport", width=width, height=height, visible=True, **more)

    def hide(self) -> None:
        """Report that the surface no longer shows the tab."""
        self._send("browserViewport", visible=False)

    def newest(self, pixels: tuple[int, int], page: tuple[int, int]) -> dict[str, Any] | None:
        """The newest frame so far of those :meth:`frame` waits for, or None; it does not wait."""
        newest_first: Iterator[dict[str, Any]] = reversed(self.frames()[self._reported_at :])
        for frame in newest_first:
            if picture(frame).size == pixels and (frame["width"], frame["height"]) == page:
                return frame
        return None

    def frame(self, pixels: tuple[int, int], page: tuple[int, int]) -> dict[str, Any]:
        """Wait for a frame sent since the last report: *pixels* large, of a page of *page* CSS px.

        The newest such frame so far.  What it shows is waited for by
        asking again: the first frame of a page Chrome draws at a new
        scale is the page as it was painted before, stretched, and the
        first of a new document may be blank.

        A wait that runs out names the frames that did come since the
        report: none at all (the screencast cast nothing, or its frames
        were held back) is another failure than frames of another size.
        """
        try:
            found: dict[str, Any] = _wait(
                lambda: self.newest(pixels, page),
                f"a frame of {pixels} pixels showing a page of {page} CSS px",
                timeout=60,
            )
        except AssertionError as timed_out:
            came = [
                (picture(frame).size, (frame["width"], frame["height"]))
                for frame in self.frames()[self._reported_at :]
            ]
            timed_out.add_note(f"frames since the report, as (pixels, page): {came}")
            raise
        return found


def _open_sharp(server: AgentServer, printer: MemoryPrinter, page_server: str) -> str:
    """Open the page to look at closely in the daemon's first tab; the tab's id."""
    server._handle_command({"type": "browserOpen", "url": page_server + "sharp", "connId": "c1"})
    tab_id: str = _wait(lambda: _events(printer, "openBrowserTab"), "the tab", timeout=60)[0][
        "tab_id"
    ]
    _wait(lambda: _events(printer, "browserState", tab_id=tab_id, title="Sharp"), "the page")
    return tab_id


def _page_metrics(service: BrowserTabService, tab_id: str) -> list[float]:
    """The page's layout viewport in CSS pixels and the device pixels it counts per CSS pixel."""
    metrics: list[float] = _evaluate(
        service, tab_id, "[innerWidth, innerHeight, devicePixelRatio]"
    )
    return metrics


def _hairline_contrast(frame: dict[str, Any], zoom: int) -> float:
    """How far apart neighbouring pixels of the page's hairlines are in *frame*, from 0 to 255.

    The hairlines are half a CSS pixel wide, black and white in turn.
    Painted with *zoom* = 2 pixels per CSS pixel each is one pixel
    wide; painted with one they run into grey.
    """
    lines = picture(frame).convert("L").crop((0, 0, 200 * zoom, 100 * zoom))
    apart = ImageChops.difference(lines, ImageChops.offset(lines, 1, 0))
    contrast: float = ImageStat.Stat(apart).mean[0]
    return contrast


def _shows_its_page(frame: dict[str, Any]) -> bool:
    """Whether *frame*'s picture has the proportions of the page it came as, to a pixel."""
    wide, high = picture(frame).size
    width, height = frame["width"], frame["height"]
    return bool(abs(wide * height - high * width) <= width + height)


def _lightness(frame: dict[str, Any], at: tuple[int, int]) -> int:
    """How light the pixel of *frame*'s picture at *at* is, from 0 (black) to 255 (white)."""
    light = picture(frame).convert("L").getpixel(at)
    assert isinstance(light, int)
    return light


@pytest.fixture(params=["on Xvfb", "headless"])
def unattended(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The daemon's browser where nobody can look at it: headed on Xvfb, then headless."""
    monkeypatch.setenv("KISS_HEADLESS", "1")
    if request.param == "headless":
        _hide_xvfb(monkeypatch, tmp_path)
    elif shutil.which("Xvfb") is None:
        pytest.skip("Xvfb not installed")


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_a_page_is_streamed_at_the_scale_of_its_viewers_screen(
    daemon: Any, page_server: str, unattended: None
) -> None:
    """A frame has the pixels of the viewer's screen; the page keeps its CSS size and its input.

    A viewer reports the device pixels its screen has per CSS pixel
    with its size (``browserViewport``'s ``scale``).  A frame of one
    pixel per CSS pixel is stretched over 2x2 device pixels on a HiDPI
    screen and looks grainy there; the page is now painted at the
    viewer's scale.
    """
    server, printer = daemon
    service = server.browser_tabs
    tab_id = _open_sharp(server, printer, page_server)
    viewer = _Viewer(server, printer, tab_id, "c1")

    # No scale (an older page): one pixel per CSS pixel as before, the hairlines a grey.
    viewer.show(500, 400)
    assert _hairline_contrast(viewer.frame((500, 400), (500, 400)), 1) < 20
    assert _page_metrics(service, tab_id) == [500, 400, 1]

    # Two device pixels per CSS pixel: twice the pixels each way, each
    # hairline one of them, and the layout the viewer's CSS size.
    viewer.show(500, 400, scale=2)
    _wait(
        lambda: _hairline_contrast(viewer.frame((1000, 800), (500, 400)), 2) > 100,
        "a frame that resolves the hairlines",
    )
    assert _page_metrics(service, tab_id) == [500, 400, 2]

    # Input lands where it does at scale 1: a click on the button
    # (300..500 x 200..260), a key in the field a click focused, a
    # finger on the box scrolled sideways and under it, a wheel turn.
    _click(server, tab_id, 400, 230)
    _wait(lambda: _evaluate(service, tab_id, "hits.length") == 1, "the click")
    assert _evaluate(service, tab_id, "hits") == [[400, 230]]
    _click(server, tab_id, 380, 135)
    for action in ("down", "up"):
        key = {"kind": "key", "action": action, "key": "a", "code": "KeyA", "keyCode": 65}
        server._handle_command({"type": "browserInput", "tab_id": tab_id, "event": key})
    _wait(
        lambda: _evaluate(service, tab_id, "document.getElementById('field').value") == "a",
        "the key",
    )
    for y, scrolls_left in ((310, True), (360, False)):
        finger = {"kind": "touch", "id": f"finger-{y}", "x": 100, "y": y}
        server._handle_command({"type": "browserInput", "tab_id": tab_id, "event": finger})
        told = _wait(lambda: _events(printer, "browserTouch", id=finger["id"]), "the answer")
        assert told[0]["scrollsLeft"] is scrolls_left
    wheel = {"kind": "mouse", "action": "mouseWheel", "x": 400, "y": 230, "deltaY": 120}
    server._handle_command({"type": "browserInput", "tab_id": tab_id, "event": wheel})
    _wait(lambda: _evaluate(service, tab_id, "scrollY") == 120, "the wheel")

    # On another site, which another process of the browser draws, the
    # page is as large.
    other = page_server.replace("127.0.0.1", "localhost") + "sharp"
    go = {"type": "browserNavigate", "tab_id": tab_id, "action": "go"}
    server._handle_command({**go, "url": other})
    _wait(lambda: _events(printer, "browserState", tab_id=tab_id, url=other), "the other site")
    viewer.show(500, 400, scale=2)
    _wait(
        lambda: _hairline_contrast(viewer.frame((1000, 800), (500, 400)), 2) > 100,
        "a frame of the other site that resolves the hairlines",
    )
    assert _page_metrics(service, tab_id) == [500, 400, 2]

    # Three pixels per CSS pixel at most, whatever a screen claims.  The
    # picture is taller than the 1920x1080 display the browser may be on,
    # and whole: its last corner shows the page.
    viewer.show(500, 400, scale=7)
    _wait(
        lambda: _lightness(viewer.frame((1500, 1200), (500, 400)), (1400, 1190)) > 200,
        "the page in the last corner of the picture",
    )
    assert _page_metrics(service, tab_id) == [500, 400, 3]

    # Nor more pixels than a 4K screen has: a larger picture is streamed
    # at the scale that fits, a viewer of that size at 1 as it always was.
    viewer.show(3000, 2000, scale=2)
    _wait(
        lambda: _lightness(viewer.frame((3527, 2351), (3000, 2000)), (3400, 2340)) > 200,
        "the page in the last corner of the fitted picture",
    )
    assert _page_metrics(service, tab_id)[2] == pytest.approx(1.17576, abs=1e-5)
    viewer.show(3840, 2160, scale=2)
    viewer.frame((3840, 2160), (3840, 2160))
    assert _page_metrics(service, tab_id) == [3840, 2160, 1]

    # A scale that is no number of at least 1 counts as 1.
    for nonsense in ("wide", None, 0, -2, 0.5, float("nan"), float("inf"), 10**400, [2]):
        viewer.show(500, 400, scale=nonsense)
        viewer.frame((500, 400), (500, 400))
    assert _page_metrics(service, tab_id) == [500, 400, 1]
    # And the page stays so on the next site: no scale it once had comes back.
    server._handle_command({**go, "url": page_server + "strip"})
    _wait(
        lambda: _events(printer, "browserState", tab_id=tab_id, url=page_server + "strip"),
        "the first site",
    )
    assert _page_metrics(service, tab_id) == [500, 400, 1]

    # A fraction (a display set to 125%): whole pixels, rounded down.
    viewer.show(501, 401, scale=1.25)
    viewer.frame((626, 501), (501, 401))
    assert _page_metrics(service, tab_id) == [501, 401, 1.25]

    # A window the page opens is a tab of its own, streamed at the scale
    # its viewer reports; the page that opened it stays as it is.
    _evaluate(service, tab_id, f"void window.open('{page_server}sharp')")
    popup_id = _wait(lambda: _events(printer, "openBrowserTab", popup=True), "the popup")[0][
        "tab_id"
    ]
    popup = _Viewer(server, printer, popup_id, "c1")
    popup.show(400, 300, scale=2)
    popup.frame((800, 600), (400, 300))
    assert _page_metrics(service, popup_id) == [400, 300, 2]
    assert _page_metrics(service, tab_id) == [501, 401, 1.25]

    # Each frame is a picture of the page it came as.  The first one Chrome
    # casts of a view that just got its size may be a picture of the view
    # before: 458x400 pixels as the view of 500x400 on Xvfb, 500x313 headless.
    misshapen = [
        (picture(frame).size, (frame["width"], frame["height"]))
        for frame in viewer.frames() + popup.frames()
        if not _shows_its_page(frame)
    ]
    assert not misshapen


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_two_viewers_of_a_page_get_the_size_and_the_scale_reported_last(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One page has one size and one scale: those of the viewer whose report came last.

    The rule the size always followed now covers the scale too.  Both
    viewers get the same frames, and a frame is never larger than the
    largest viewer's screen in either dimension.
    """
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server, printer = daemon
    service = server.browser_tabs
    tab_id = _open_sharp(server, printer, page_server)
    retina = _Viewer(server, printer, tab_id, "c1")
    plain = _Viewer(server, printer, tab_id, "c2")
    retina.show(500, 400, scale=2)
    retina.frame((1000, 800), (500, 400))

    plain.show(800, 600)
    for viewer in (plain, retina):
        viewer.frame((800, 600), (800, 600))
    assert _page_metrics(service, tab_id) == [800, 600, 1]

    retina.show(500, 400, scale=2)
    for viewer in (retina, plain):
        viewer.frame((1000, 800), (500, 400))

    # The viewer that is left sees the page as it is (nobody reported
    # since), in no more pixels than its own 800x600.
    retina.hide()
    plain.frame((750, 600), (500, 400))
    assert _page_metrics(service, tab_id) == [500, 400, 2]


def _quiet(viewer: _Viewer) -> int:
    """Wait (30 s at most) until *viewer* got no frame for half a second; how many it has then."""
    deadline = time.monotonic() + 30
    seen = -1
    while (count := len(viewer.frames())) != seen:
        assert time.monotonic() < deadline, f"frames kept coming: {count} so far"
        seen = count
        time.sleep(0.5)
    return seen


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_a_new_document_is_cast_from_its_first_picture(
    daemon: Any, page_server: str, unattended: None
) -> None:
    """A viewer that reports nothing new gets the picture of the page its tab went to.

    Neither page repaints by itself.  Google Chrome 158, headless on a
    Mac, cast no frame of the second after most such navigations (30
    Nov 2026), and the tab went on showing the first: the screencast is
    started over for a new document.  Not for a navigation within the
    document, which brings an address and no picture.
    """
    server, printer = daemon
    service = server.browser_tabs
    tab_id = _open_sharp(server, printer, page_server)
    viewer = _Viewer(server, printer, tab_id, "c1")
    viewer.show(500, 400)
    # White near its last corner, where the page it goes to is black.
    _wait(lambda: _lightness(viewer.frame((500, 400), (500, 400)), (450, 380)) > 200, "the page")

    go = {"type": "browserNavigate", "tab_id": tab_id, "action": "go"}
    server._handle_command({**go, "url": page_server + "dark"})
    _wait(
        lambda: _lightness(viewer.frame((500, 400), (500, 400)), (450, 380)) < 50,
        "the picture of the new page",
    )

    seen = _quiet(viewer)
    _evaluate(service, tab_id, "history.pushState({}, '', '#there')")
    there = page_server + "dark#there"
    _wait(lambda: _events(printer, "browserState", tab_id=tab_id, url=there), "the address")
    assert _quiet(viewer) == seen


async def _cast_around_a_stall(
    service: BrowserTabService, viewer: _Viewer, tab_id: str, frame: dict[str, Any]
) -> int:
    """Hand the service *frame* of its page as Chrome does while the loop falls behind.

    One frame is sent on and acknowledged, the next comes too early and
    is kept, and the loop is then busy past the time that one was due
    and reads two more in one go.  How many frames the viewer was sent
    in the half frame interval after those two.
    """
    rec = service._pages[tab_id]
    service._on_frame(rec, frame)
    await asyncio.sleep(0.01)
    viewer.frames()
    await asyncio.sleep(0.01)
    service._on_frame(rec, frame)
    time.sleep(_MIN_FRAME_INTERVAL)
    sent = len(viewer.frames())
    service._on_frame(rec, frame)
    service._on_frame(rec, frame)
    await asyncio.sleep(_MIN_FRAME_INTERVAL / 2)
    return len(viewer.frames()) - sent


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_frames_read_late_are_sent_a_frame_interval_apart(daemon: Any, page_server: str) -> None:
    """Of two frames a busy loop reads after a kept one was due, one is sent on at once.

    The frames are the picture of the page, handed to the service
    again: a still page casts it once, and three frames within one
    frame interval are not Chrome's to be asked for.
    """
    server, printer = daemon
    service = server.browser_tabs
    tab_id = _open_sharp(server, printer, page_server)
    cdp = service._pages[tab_id].cdp
    assert cdp is not None and service._loop is not None
    cast: list[dict[str, Any]] = []
    service._loop.call_soon_threadsafe(
        cdp.on, "Page.screencastFrame", lambda frame: cast.append(frame)
    )
    viewer = _Viewer(server, printer, tab_id, "c1")
    viewer.show(500, 400)
    shown = viewer.frame((500, 400), (500, 400))["data"]
    _quiet(viewer)
    frame = next(frame for frame in reversed(cast) if frame["data"] == shown)
    late = asyncio.run_coroutine_threadsafe(
        _cast_around_a_stall(service, viewer, tab_id, frame), service._loop
    )
    assert late.result(30) == 1


def _casts_started(service: BrowserTabService, tab_id: str) -> list[dict[str, Any]]:
    """The screencasts of the tab's page that start from now on, as Chrome reports them.

    Chrome says whether the page is visible each time one starts: the
    list grows by that report.
    """
    cdp = service._pages[tab_id].cdp
    assert cdp is not None and service._loop is not None
    started: list[dict[str, Any]] = []
    # Playwright keeps a note on a listener, which a list's method cannot take.
    service._loop.call_soon_threadsafe(
        cdp.on, "Page.screencastVisibilityChanged", lambda report: started.append(report)
    )
    return started


def _stall(loop: asyncio.AbstractEventLoop, done: threading.Event) -> None:
    """Hold up each turn of *loop* for 50 ms until *done* is set: its input comes in batches."""
    if not done.is_set():
        time.sleep(0.05)
        loop.call_soon(_stall, loop, done)


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_a_screencast_that_casts_no_frame_is_started_over(
    daemon: Any, page_server: str, unattended: None
) -> None:
    """A tab shown before its page paints gets the page's picture, and one screencast from then on.

    Chrome casts the first frame of a screencast once the page has
    something to show.  Google Chrome 158, headless on a Mac, cast none
    at all for one screencast in ten that was started while a new
    document had yet to paint, right after the page was given its
    viewer's size (30 Nov 2026), and the tab stayed blank.  A
    screencast is started over for as long as it casts nothing, and
    left alone from its first frame on.
    """
    server, printer = daemon
    service = server.browser_tabs
    style_sent = _STYLE_GATES[page_server]
    late = page_server + "late"
    server._handle_command({"type": "browserOpen", "url": late, "connId": "c1"})
    tab_id = _wait(lambda: _events(printer, "openBrowserTab"), "the tab", timeout=60)[0]["tab_id"]
    _wait(lambda: _events(printer, "browserState", tab_id=tab_id, url=late), "the page")
    started = _casts_started(service, tab_id)
    viewer = _Viewer(server, printer, tab_id, "c1")
    viewer.show(500, 400)
    _wait(lambda: len(started) >= 3, "the screencast to be started over twice")
    assert not viewer.frames()

    style_sent.set()
    _wait(
        lambda: _lightness(viewer.frame((500, 400), (500, 400)), (450, 380)) < 50,
        "the picture of the page",
    )
    # One started over as the frame came has cast its own by then.
    time.sleep(0.5)
    seen = len(started)
    time.sleep(_CAST_RETRY_MAX + 0.5)
    assert len(started) == seen

    # A frame may be handled before the command that started its
    # screencast returns: a busy loop reads Chrome's answer and the frame
    # in one go.  That screencast has cast its frame as well.
    loop = service._loop
    assert loop is not None
    busy = threading.Event()
    loop.call_soon_threadsafe(_stall, loop, busy)
    try:
        viewer.show(501, 401)
        viewer.frame((501, 401), (501, 401))
        seen = len(started)
        time.sleep(2 * _CAST_RETRY_MAX)
        assert len(started) == seen
    finally:
        busy.set()


def _lose_view(service: BrowserTabService, viewer: _Viewer, tab_id: str, scale: int) -> None:
    """Resize the tab's view through DevTools, as Chrome's window does when it is laid out.

    To 400x300, once the frames of the view as it was have all come.
    Chrome does not always cast a frame for that, so *viewer* reports
    once more what it shows, 500x400 CSS px at *scale*: the page's fit
    is the same, and the screencast starts over with a frame of the
    view as it is.
    """
    _quiet(viewer)
    cdp = service._pages[tab_id].cdp
    assert cdp is not None and service._loop is not None
    resized = cdp.send("Emulation.setVisibleSize", {"width": 400, "height": 300})
    asyncio.run_coroutine_threadsafe(resized, service._loop).result(10)
    viewer.show(500, 400, scale=scale)


def _pages_shown(viewer: _Viewer) -> set[tuple[int, int]]:
    """The CSS sizes of the pages in the frames *viewer* got since its last report."""
    return {(frame["width"], frame["height"]) for frame in viewer.frames()[viewer._reported_at :]}


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_a_view_that_lost_its_size_is_given_it_again(
    daemon: Any, page_server: str, unattended: None
) -> None:
    """A page is streamed at the size it was fitted to, whatever took that size from its view.

    Google Chrome's headless window gives the view the room its toolbar
    leaves when it is laid out, after the fit (Chrome 158 on a Mac, 30
    Nov 2026: the frames were 87 pixels short, and at scale 2 half as
    large as asked).  The service gives the view its size again when a
    frame shows another, and does not send that frame on, where a press
    would land beside what it shows.  ``_VIEW_RESTORES`` times at most
    for one fit: a view that goes on losing its size is left as it is,
    until the next fit, and its frames are sent on.
    """
    server, printer = daemon
    service = server.browser_tabs
    tab_id = _open_sharp(server, printer, page_server)
    viewer = _Viewer(server, printer, tab_id, "c1")

    # A page that was never enlarged has Playwright's override alone.
    viewer.show(500, 400)
    viewer.frame((500, 400), (500, 400))
    _lose_view(service, viewer, tab_id, scale=1)
    viewer.frame((500, 400), (500, 400))
    assert _pages_shown(viewer) == {(500, 400)}

    viewer.show(500, 400, scale=2)
    viewer.frame((1000, 800), (500, 400))
    _lose_view(service, viewer, tab_id, scale=2)
    viewer.frame((1000, 800), (500, 400))
    assert _pages_shown(viewer) == {(500, 400)}

    # Twice as many losses as it takes: a late frame of the view as it
    # was counts as one more.
    for _ in range(2 * _VIEW_RESTORES):
        _lose_view(service, viewer, tab_id, scale=2)
        _wait(lambda: viewer.frames()[viewer._reported_at :], "a frame of the view as it is")
    viewer.frame((400, 300), (400, 300))
    seen = _quiet(viewer)
    newest = viewer.frames()[seen - 1]
    assert (newest["width"], newest["height"]) == (400, 300)


def _shown_enlarged(
    server: AgentServer, printer: MemoryPrinter, page_server: str, name: str, title: str
) -> tuple[Any, _Viewer]:
    """An agent's tab on the test page *name*, shown 500x600 CSS px at scale 2; and its viewer."""
    tab = server.browser_tabs.open_for_agent()
    server._handle_command({
        "type": "browserNavigate", "tab_id": tab.tab_id, "action": "go", "url": page_server + name,
    })
    _wait(lambda: _events(printer, "browserState", tab_id=tab.tab_id, title=title), "the page")
    viewer = _Viewer(server, printer, tab.tab_id, "c1")
    viewer.show(500, 600, scale=2)
    viewer.frame((1000, 1200), (500, 600))
    return tab, viewer


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_a_daemon_that_stops_as_a_page_changes_its_zoom_stops_all_the_same(
    daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A change of a page's zoom that the shutdown overtakes goes on without the agents' endpoint.

    The viewer's report is held at the screencast's stop until the
    shutdown is in line behind it: the shutdown then takes the relay
    while the stop is answered, and the page is fitted with none.
    """
    monkeypatch.setenv("KISS_HEADLESS", "1")
    server, printer = daemon
    service = server.browser_tabs
    tab, viewer = _shown_enlarged(server, printer, page_server, "sharp", "Sharp")
    rec = service._pages[tab.tab_id]
    failures: list[BaseException] = []
    stopping = threading.Thread(target=_shut_down, args=(service, failures))
    changing = Pause(
        BrowserTabService._sync_cast.__code__,
        functools.partial(_casting_a_new_view, rec, rec.viewers.get("c1")),
    )
    queued = threading.Event()  # set as it waits for the teardown it put on the held loop
    waits = Pause(
        concurrent.futures.Future.result.__code__, functools.partial(noted_on, stopping, queued)
    )
    try:
        with Pauses(changing, waits):
            viewer.show(500, 600, scale=3)
            assert changing.paused.wait(30), "the report never reached the screencast"
            stopping.start()
            assert queued.wait(10), "the shutdown never queued its teardown"
    finally:
        if stopping.ident is not None:
            stopping.join(60)
    assert not stopping.is_alive()
    assert not changing.expired, "the screencast was let go by the safety deadline"
    assert not failures, failures
    assert service._relay is None


def _shut_down(service: BrowserTabService, failures: list[BaseException]) -> None:
    """Shut *service* down, keeping what it raised in *failures* for the test to fail on."""
    try:
        service.shutdown()
    except BaseException as exc:  # noqa: BLE001 - reported by the test thread
        failures.append(exc)


def _casting_a_new_view(rec: Any, before: Any, frame_locals: dict[str, Any]) -> bool:
    """``_sync_cast`` entered for *rec* once its viewer reported a view other than *before*."""
    return rec.viewers.get("c1") != before and frame_locals.get("rec") is rec


@pytest.fixture
def desktop(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A desktop for the daemon's browser: an X display of its own, as a user's session has."""
    if shutil.which("Xvfb") is None:
        pytest.skip("Xvfb not installed")
    monkeypatch.delenv("KISS_HEADLESS", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    read_fd, write_fd = os.pipe()
    try:
        xvfb = popen_process_group(
            ["Xvfb", "-displayfd", str(write_fd), "-screen", "0", "1920x1080x24", "-ac"],
            pass_fds=[write_fd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except BaseException:
        os.close(read_fd)
        raise
    finally:
        os.close(write_fd)
    try:
        # Read whole under a deadline, as test_browser_mirror's display does.
        number = web_stealth._read_display_number(read_fd, xvfb, threading.Event())
        assert number, "Xvfb did not start"
        monkeypatch.setenv("DISPLAY", number)
        yield
    finally:
        os.close(read_fd)
        kill_process_tree(xvfb)
        xvfb.wait(timeout=30)


@pytest.mark.skipif(_PLAYWRIGHT_CHROMIUM is None, reason="Playwright browsers not installed")
def test_a_browser_on_a_desktop_is_streamed_in_the_pixels_its_display_gives_it(
    desktop: None, daemon: Any, page_server: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A browser the user can look at is left as its display draws it.

    On a HiDPI display it paints two pixels per CSS pixel itself.  A
    viewer whose screen has that many gets them all (they used to be
    scaled down to one per CSS pixel for every viewer); the page is
    never drawn larger than its display draws it (it counts one device
    pixel per CSS pixel, as Playwright has it do), and an agent attaches
    to the browser's own endpoint.
    """
    if is_headless_environment():
        pytest.skip("this host counts as headless even with a display (a container)")
    chromium = playwright_chromium()
    if chromium is None:
        pytest.skip("Playwright's Chromium is not installed")
    # A display of two device pixels per CSS pixel, as the browser sees it.
    hidpi = f'#!/bin/sh\nexec "{chromium}" --force-device-scale-factor=2 "$@"\n'
    monkeypatch.setenv("KISS_BROWSER", str(_fake_binary(tmp_path, "chromium", hidpi)))
    server, printer = daemon
    service = server.browser_tabs
    tab_id = _open_sharp(server, printer, page_server)
    viewer = _Viewer(server, printer, tab_id, "c1")

    viewer.show(500, 400, scale=2)
    _wait(
        lambda: _hairline_contrast(viewer.frame((1000, 800), (500, 400)), 2) > 100,
        "a frame that resolves the hairlines",
    )
    assert _page_metrics(service, tab_id) == [500, 400, 1]
    _click(server, tab_id, 400, 230)
    _wait(lambda: _evaluate(service, tab_id, "hits.length") == 1, "the click")
    assert _evaluate(service, tab_id, "hits") == [[400, 230]]

    viewer.show(500, 400, scale=3)
    viewer.frame((1000, 800), (500, 400))
    assert _page_metrics(service, tab_id) == [500, 400, 1]
    viewer.show(500, 400)
    viewer.frame((500, 400), (500, 400))

    port = (service._profile_dir / "DevToolsActivePort").read_text().split()[0]
    assert service.open_for_agent().cdp_url.startswith(f"ws://127.0.0.1:{port}/devtools/browser/")
