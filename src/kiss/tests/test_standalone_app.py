# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: ``kiss-app`` opens the webapp as a standalone app.

:mod:`kiss.server.standalone_app` waits for the daemon's loopback URL,
picks a Chromium-family browser and starts it in app mode under the
brand home's own profile directory; ``--install-launcher`` registers a
brand-named desktop launcher.  The command line is exercised through
the real ``kiss-app`` console script of this checkout's venv, with a
stub "browser" that records its arguments, and (where an X server can
be started) with a real browser against a local HTTP server.  The
branded cases run the same code from a re-branded copy of the package
(:mod:`kiss.tests.branded_package`).
"""

from __future__ import annotations

import contextlib
import errno
import http.server
import json
import os
import platform
import plistlib
import shlex
import shutil
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
from collections.abc import Iterator
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
from PIL import Image

from kiss.agents.sorcar import web_stealth
from kiss.core.brand import BRAND
from kiss.core.processes import kill_process_tree, popen_process_group
from kiss.server import standalone_app
from kiss.tests.branded_package import BRAND_ICON_PNG, SEAMLESS_LOOP, make_branded_package
from kiss.tests.conftest import (
    find_free_port,
    posix_only,
    source_pinned_env,
    stops_after_stale_readiness,
    wait_for,
    write_sh_stub,
)

pytestmark = posix_only("runs the kiss-app console script and stub browsers under sh")

_KISS_APP = Path(sys.executable).parent / "kiss-app"
_LOOPBACK = "http://127.0.0.1:8787"
_MACOS = platform.system() == "Darwin"


def _app_flag(url: str, product_name: str = BRAND["product_name"]) -> str:
    """The ``--app=`` argument kiss-app passes for *url* on this platform.

    macOS: the daemon's ``media/appWindow.html`` page, which opens *url*
    as a popup window (the Dock-click fix, see the module); elsewhere
    *url* itself.
    """
    if not _MACOS:
        return f"--app={url}"
    query = urllib.parse.urlencode({"url": url, "title": product_name})
    return f"--app={urllib.parse.urljoin(url, '/media/appWindow.html')}?{query}"


# The flags that follow the common ones on this platform: macOS lets the
# appWindow.html page open its popup without a click.
_PLATFORM_FLAGS = ["--disable-popup-blocking"] if _MACOS else []


def _write_stub_browser(
    path: Path, log: Path, *, exit_code: int = 0, stderr: str = ""
) -> Path:
    """A fake browser: logs its arguments one per line, prints *stderr*, exits.

    It has run once when this returns (``write_sh_stub``).  macOS holds
    up the first run of a new script, for some 12 s while it checks a
    browser bundle that another test has just cloned and launched: a
    stub that had to start within the app's two seconds did not.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_sh_stub(
        path,
        f'printf "%s\\n" "$@" >> "{log}"\n'
        f"[ -z '{stderr}' ] || echo '{stderr}' >&2\nexit {exit_code}\n",
    )


def _write_unrunnable(path: Path) -> Path:
    """An executable file that cannot be executed: its ``#!`` line names a missing interpreter."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/nonexistent/interpreter\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _stub_calls(log: Path) -> list[str]:
    """The arguments a stub logged, one per line; ``[]`` when it logs none within a minute.

    A stub the app has copied into its bundle is a new script again,
    which no test can run beforehand: its first run may be held up as
    ``_write_stub_browser`` describes.
    """
    for _ in range(600):
        if log.exists() and log.stat().st_size:
            return log.read_text(encoding="utf-8").splitlines()
        time.sleep(0.1)
    return []


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    """A clean environment: temp HOME and KISS_HOME, no browser override, no XDG dirs.

    Its ``PYTHONPATH`` names this checkout's sources first, so the
    child runs the ``kiss`` this test imported, not another checkout's.
    """
    env = {
        k: v
        for k, v in source_pinned_env().items()
        if k not in ("KISS_HOME", "KISS_APP_BROWSER", "XDG_DATA_HOME")
    }
    env["HOME"] = str(tmp_path / "home")
    env["KISS_HOME"] = str(tmp_path / "kiss-home")
    env.update(extra)
    return env


def _browser_env(tmp_path: Path, browser: Path, **extra: str) -> dict[str, str]:
    """``_env`` naming *browser*, with Playwright's browsers directory still known.

    Playwright looks for its browsers under HOME unless
    ``PLAYWRIGHT_BROWSERS_PATH`` names the directory, and the app asks
    it whether *browser* is the bundled Chromium (``sandboxed``).
    """
    registry = next((p.parent for p in browser.parents if p.name.startswith("chromium-")), None)
    if registry is not None:
        extra["PLAYWRIGHT_BROWSERS_PATH"] = str(registry)
    return _env(tmp_path, KISS_APP_BROWSER=str(browser), **extra)


def _run(
    args: list[str], env: dict[str, str], exe: Path = _KISS_APP
) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(exe), *args], capture_output=True, text=True, env=env, timeout=120)


class _Site(http.server.ThreadingHTTPServer):
    """A :class:`_Hits` site (a stand-in daemon) serving each connection on its own thread.

    Like the daemon it lets no connection hold up the others: under
    load Chromium opens a spare connection it may never send a request
    on.  Closed, it also drops the connections it accepted, as a daemon
    going down does, so a spare one answers nothing while it is down,
    and joins their handlers: none records a request in the next site's
    :class:`_Hits` log.
    """

    daemon_threads = False

    def __init__(self, port: int) -> None:
        # Set first: a failed bind calls server_close from the constructor.
        self.connections: list[socket.socket] = []
        super().__init__(("127.0.0.1", port), _Hits)

    def get_request(self) -> tuple[socket.socket, Any]:
        """Accept a connection and keep it for :meth:`server_close`."""
        conn, addr = super().get_request()
        self.connections.append(conn)
        return conn, addr

    def server_close(self) -> None:
        """Drop every connection still open, close the listening socket and join the handlers."""
        for conn in self.connections:
            with contextlib.suppress(OSError):  # its handler closed it already
                conn.shutdown(socket.SHUT_RDWR)
        # ThreadingMixIn lists a handler thread before starting it: one
        # whose start failed would make the join raise over that error.
        threads = vars(self).get("_threads")
        if threads is not None:
            threads.reap()
        super().server_close()


def _site(port: int = 0) -> tuple[_Site, str]:
    """Start a :class:`_Site` on *port* with a fresh path log; return it and its URL."""
    _Hits.paths = []
    _Hits.app_window_open = False
    _Hits.close = False
    _Hits.saved = None
    _Hits.positions = None
    _Hits.elsewhere = None
    httpd = _Site(port)
    # An accept with a deadline: the connection `select` announced may be
    # gone by then, and an accept without one would block `_stop`.
    httpd.socket.settimeout(0.5)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_port}/"


def _stop(server: socketserver.BaseServer) -> None:
    """Stop *server* serving and close it: its listener, and a :class:`_Site`'s connections."""
    server.shutdown()
    server.server_close()


def _reserve_port(port: int) -> socket.socket:
    """A socket bound to *port*, not listening: a daemon that is down, whose port no one takes.

    ``SO_REUSEADDR`` lets it bind while the connections of a site that
    was on the port linger in ``TIME_WAIT``.
    """
    reserved = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    reserved.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    reserved.bind(("127.0.0.1", port))
    return reserved


@contextlib.contextmanager
def _no_daemon_port() -> Iterator[int]:
    """Hold a loopback port that refuses every connection, for a daemon that is not up yet.

    ``find_free_port`` only says that a port is free now.  While a test
    waits on one as the port no daemon answers on yet, another test
    process of the parallel run can start a site on it (one did, in the
    full run of 2026-11-15: it answered the start page's probe, and the
    page moved on).  So the port is held for the block: it is the local
    end of an established loopback connection, as in the third-party
    agents' ``refusing_port`` fixture.  Being in use, it is no port
    ``find_free_port`` returns to another process (its probe, a socket
    without ``SO_REUSEADDR``, cannot bind it) nor one the kernel hands
    out; a socket that sets ``SO_REUSEADDR`` and names the port itself
    can still bind it on macOS.  A connection to it is refused at once,
    on macOS too (where one to a socket that is merely bound times out
    instead).

    The connection is closed with a reset (``SO_LINGER`` 0), which
    frees the port as the block ends: the test's own site can start on
    it then.  The port is ``find_free_port``'s, below the range the
    kernel assigns other processes' connections from, for that later
    bind.
    """
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as anchor,
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder,
    ):
        anchor.bind(("127.0.0.1", 0))
        anchor.listen(1)
        holder.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        holder.bind(("127.0.0.1", find_free_port()))
        holder.connect(anchor.getsockname())
        yield int(holder.getsockname()[1])


@pytest.fixture
def display_on() -> Iterator[None]:
    """Turn the display on and keep it on while the test places windows.

    With the display asleep (the user away for ten minutes) the window
    server has no display, and Chrome puts a popup at default bounds,
    ignores the page's ``moveTo`` / ``resizeTo`` and leaves the opener
    window open: both macOS browser tests failed so on an unattended
    Mac (2026-11-01) and passed as soon as the display was on.
    ``caffeinate -u`` turns the display on, ``-d`` holds it until the
    test is over.
    """
    keeper = subprocess.Popen(["caffeinate", "-d", "-u"])
    try:
        yield
    finally:
        keeper.terminate()
        keeper.wait(timeout=10)


def _console_locked() -> bool:
    """Report whether the Mac's console is locked, which no test can undo.

    Behind the lock screen every page is hidden, with the display on
    too, and a popup whose page is hidden leaves its window where it is
    (``media/appWindow.js``).  Only ``ioreg`` saying so counts: where it
    is missing, fails or prints no property list, the console counts as
    unlocked and the test asserts everything.
    """
    try:
        root = subprocess.run(["ioreg", "-n", "Root", "-d1", "-a"], capture_output=True, check=True)
        return bool(plistlib.loads(root.stdout).get("IOConsoleLocked"))
    except (OSError, subprocess.CalledProcessError, plistlib.InvalidFileException):
        return False


def _page_requests() -> list[str]:
    """The startup requests, apart from the favicon and the shared palette script.

    The site serves each connection on its own thread, so the favicon
    request a page load brings may be logged before the page's own.
    """
    return [p for p in _Hits.paths if p not in ("/favicon.ico", "/media/theme.js")]


def _start_page_handoff(requests: list[str]) -> int:
    """The index of the popup opener's request in *requests*, after the start page's probes.

    The start page asks the site every half second and gives a probe up
    after two seconds, so under load more than one probe can reach the
    site before the first answer moves the page on (two did, under the
    full run).  Everything before the opener must be such a probe.
    """
    pages = [i for i, p in enumerate(requests) if p.startswith("/media/appWindow.html?url=")]
    assert pages, requests
    assert pages[0] >= 1, requests
    assert set(requests[: pages[0]]) == {standalone_app.APP_WINDOW_API}, requests
    return pages[0]


# --- the daemon's URL -------------------------------------------------------


def test_loopback_url_prefers_loopback_then_rewrites_local(tmp_path: Path) -> None:
    """``loopback`` wins; an old file with only ``local`` is rewritten to 127.0.0.1."""
    url_file = tmp_path / "remote-url.json"
    url_file.write_text(json.dumps({"local": "http://localhost:8787", "loopback": _LOOPBACK}))
    assert standalone_app.read_loopback_url(url_file) == _LOOPBACK
    url_file.write_text(
        json.dumps({"local": "http://localhost:9999", "tunnel": "https://t.example"})
    )
    assert standalone_app.read_loopback_url(url_file) == "http://127.0.0.1:9999"


@pytest.mark.parametrize(
    "content", ["", "not json", "[1, 2]", '{"tunnel": "https://t.example"}', '{"loopback": 5}']
)
def test_unusable_url_file_yields_no_url(tmp_path: Path, content: str) -> None:
    """Missing, malformed, non-object or URL-less files all mean "no daemon URL"."""
    url_file = tmp_path / "remote-url.json"
    assert standalone_app.read_loopback_url(url_file) is None
    url_file.write_text(content)
    assert standalone_app.read_loopback_url(url_file) is None


def test_wait_picks_up_a_url_file_written_late(tmp_path: Path) -> None:
    """The daemon's file appearing after a second is found; a never-written one times out.

    Only the file is waited for: the daemon answering at the URL is not
    (the window opens on the start page meanwhile).
    """
    url = f"http://127.0.0.1:{find_free_port()}/"
    url_file = tmp_path / "remote-url.json"

    def write_late() -> None:
        time.sleep(1.0)
        url_file.write_text(json.dumps({"loopback": url}))

    writer = threading.Thread(target=write_late)
    started = time.monotonic()
    writer.start()
    try:
        assert not standalone_app.daemon_answers(url)
        assert standalone_app.wait_for_url(url_file, None, 10) == url
        assert 1.0 <= time.monotonic() - started < 8
    finally:
        writer.join()
    started = time.monotonic()
    assert standalone_app.wait_for_url(tmp_path / "never.json", None, 0.6) is None
    assert 0.6 <= time.monotonic() - started < 4
    # --url skips the file.
    assert standalone_app.wait_for_url(tmp_path / "never.json", url, 0) == url


def test_daemon_answers_with_any_http_status() -> None:
    """Any HTTP answer counts, a 404 from a daemon without the app-window route too."""
    port = find_free_port()
    url = f"http://127.0.0.1:{port}/"
    assert not standalone_app.daemon_answers(url)
    httpd = _site(port)[0]
    try:
        assert standalone_app.daemon_answers(url)
    finally:
        _stop(httpd)

    class _NotFound(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server API
            self.send_error(404)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - http.server API
            pass

    not_found = http.server.HTTPServer(("127.0.0.1", 0), _NotFound)
    threading.Thread(target=not_found.serve_forever, daemon=True).start()
    try:
        assert standalone_app.daemon_answers(f"http://127.0.0.1:{not_found.server_port}/")
    finally:
        _stop(not_found)


def test_an_answer_that_is_not_http_or_is_cut_short_is_no_crash() -> None:
    """Another server on the daemon's port, or a daemon going down mid-answer, is "cannot tell".

    The URL file outlives the daemon, so something that does not speak
    HTTP (a TLS or raw TCP server) may hold its port; ``kiss-app`` then
    shows the start page instead of dying with a traceback.
    """

    class _Canned(socketserver.BaseRequestHandler):
        answer = b""

        def handle(self) -> None:
            self.request.recv(4096)
            self.request.sendall(self.answer)

    class _NotHttp(_Canned):
        answer = b"\x15\x03\x01\x00\x02\x02\x16 not http\r\n\r\n"

    class _CutShort(_Canned):
        answer = b'HTTP/1.1 200 OK\r\nContent-Length: 64\r\n\r\n{"open": tr'

    for handler, answers in ((_NotHttp, False), (_CutShort, True)):
        server = socketserver.TCPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        try:
            assert standalone_app.daemon_answers(url) is answers
            assert standalone_app.ask_app_window_open(url) is None
        finally:
            _stop(server)


def test_a_closed_site_answers_nothing_on_a_connection_it_accepted() -> None:
    """A closed :class:`_Site` drops the connections it accepted, an idle one too.

    The macOS start-page test takes the site down and up again as a
    daemon restart: a spare connection the browser opened before must
    not answer the start page's probe while the site is down.
    """
    httpd, _ = _site()
    spare = socket.create_connection(("127.0.0.1", httpd.server_port), timeout=10)
    try:
        assert wait_for(lambda: bool(httpd.connections))
        _stop(httpd)
        try:
            spare.sendall(f"GET {standalone_app.APP_WINDOW_API} HTTP/1.0\r\n\r\n".encode())
            answer = spare.recv(1024)
        except ConnectionError:  # the dropped connection was reset
            answer = b""
        assert answer == b""
    finally:
        spare.close()


def test_a_no_daemon_port_refuses_connections_until_the_site_starts_on_it() -> None:
    """A :func:`_no_daemon_port` refuses, is not free to a port probe, and is the site's after.

    The start-page tests count on all three: a connection that timed
    out instead would leave the page without a failed probe, a test
    process that ``find_free_port`` gave the port would start a site
    that answers the probe, and the test's own site starts on the port
    as the block ends.
    """
    with _no_daemon_port() as port:
        with pytest.raises(ConnectionRefusedError):
            socket.create_connection(("127.0.0.1", port), timeout=5)
        assert not standalone_app.daemon_answers(f"http://127.0.0.1:{port}/")
        # As find_free_port probes a port: a socket without SO_REUSEADDR.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            with pytest.raises(OSError) as in_use:
                probe.bind(("127.0.0.1", port))
        assert in_use.value.errno == errno.EADDRINUSE
    httpd, url = _site(port)
    try:
        assert standalone_app.daemon_answers(url)
    finally:
        _stop(httpd)


def test_start_page_url_names_the_app_and_the_daemon_probe() -> None:
    """The start page is the packaged file, told what to probe and where to go next."""
    url = standalone_app.start_page_url("http://127.0.0.1:8787/x", "http://127.0.0.1:8787")
    page, _sep, query = url.partition("?")
    assert page == standalone_app.APP_START_PAGE.as_uri()
    assert standalone_app.APP_START_PAGE.is_file()
    assert urllib.parse.parse_qs(query) == {
        "next": ["http://127.0.0.1:8787/x"],
        "probe": ["http://127.0.0.1:8787/api/app-window"],
        "title": [BRAND["product_name"]],
    }
    branded = urllib.parse.parse_qs(
        standalone_app.start_page_url("http://h/", "http://h/", SEAMLESS_LOOP, popup=True)
        .partition("?")[2]
    )
    assert (branded["title"], branded["popup"]) == ([SEAMLESS_LOOP["product_name"]], ["1"])


def test_print_command_does_not_wait_for_the_daemon(tmp_path: Path) -> None:
    """``--print-command`` shows the command for the URL (given, or the file's) at once."""
    stub = _write_stub_browser(tmp_path / "bin" / "chrome", tmp_path / "browser.log")
    env = _env(tmp_path, KISS_APP_BROWSER=str(stub))
    url = f"http://127.0.0.1:{find_free_port()}"
    url_file = Path(env["KISS_HOME"]) / "remote-url.json"
    url_file.parent.mkdir(parents=True)
    url_file.write_text(json.dumps({"loopback": url}))
    started = time.monotonic()
    proc = _run(["--print-command"], env)
    assert proc.returncode == 0, proc.stderr
    assert shlex.split(proc.stdout)[:2] == [str(stub), _app_flag(url)]
    proc = _run(["--print-command", "--url", _LOOPBACK], env)
    assert proc.returncode == 0, proc.stderr
    assert shlex.split(proc.stdout)[:2] == [str(stub), _app_flag(_LOOPBACK)]
    # Two starts of the interpreter: 1.3 to 2.5 s run alone, 6.8 s under
    # the full run (2026-11-26, load 43).  The bound is for a start that
    # waits, as one without --print-command does for a missing URL file
    # (--wait, 120 s).
    assert time.monotonic() - started < 60
    assert not (tmp_path / "browser.log").exists()


# --- choosing the browser ---------------------------------------------------


def test_browser_override_wins_and_must_exist(tmp_path: Path) -> None:
    """``KISS_APP_BROWSER`` names the engine; an unresolvable one means no browser at all."""
    stub = _write_stub_browser(tmp_path / "bin" / "mybrowser", tmp_path / "log")
    env = _env(tmp_path, KISS_APP_BROWSER=str(stub))
    proc = _run(["--print-command", "--url", _LOOPBACK], env)
    assert proc.returncode == 0, proc.stderr
    assert shlex.split(proc.stdout) == [
        str(stub),
        _app_flag(_LOOPBACK),
        f"--user-data-dir={tmp_path / 'kiss-home' / 'webapp-profile'}",
        f"--profile-directory={standalone_app.brand_slug()}",
        f"--class={standalone_app.brand_slug()}",
        "--no-first-run",
        "--no-default-browser-check",
        "--password-store=basic",
        "--use-mock-keychain",
        *_PLATFORM_FLAGS,
    ]
    proc = _run(
        ["--print-command", "--url", _LOOPBACK],
        _env(tmp_path, KISS_APP_BROWSER="no-such-browser-xyz"),
    )
    assert proc.returncode == 1
    assert "No Chromium-family browser found" in proc.stderr
    assert _LOOPBACK in proc.stderr


def test_without_override_a_real_browser_is_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A system Chromium-family browser, else the Playwright Chromium, is used."""
    monkeypatch.delenv("KISS_APP_BROWSER", raising=False)
    bundled = standalone_app.playwright_chromium()
    found = standalone_app.find_browser()
    assert found is not None and found.is_file() and os.access(found, os.X_OK)
    # An unknown platform has no system candidates: only the bundled browser remains.
    assert standalone_app.find_browser(system="Plan9") == bundled
    assert bundled is None or (bundled.is_file() and os.access(bundled, os.X_OK))
    # A browsers directory Playwright has not downloaded into holds no bundled browser.
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "empty"))
    standalone_app.playwright_chromium.cache_clear()
    try:
        assert standalone_app.playwright_chromium() is None
    finally:
        standalone_app.playwright_chromium.cache_clear()


def test_the_playwright_lookup_takes_no_module_from_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lookup asks the installed Playwright, not a ``playwright`` in the working directory.

    ``python -c`` imports from the working directory first, and
    ``kiss-app`` may start in a folder another user of the machine
    writes to.
    """
    standalone_app.playwright_chromium.cache_clear()
    marker = tmp_path / "imported"
    planted = tmp_path / "shared" / "playwright"
    planted.mkdir(parents=True)
    (planted / "__init__.py").write_text(f"open({str(marker)!r}, 'w').close()\n")
    try:
        expected = standalone_app.playwright_chromium()
        standalone_app.playwright_chromium.cache_clear()
        monkeypatch.chdir(planted.parent)
        found = standalone_app.playwright_chromium()
    finally:
        standalone_app.playwright_chromium.cache_clear()
    assert not marker.exists(), "the lookup imported the planted playwright package"
    assert found == expected


def test_the_bundled_chromium_runs_unsandboxed_on_linux(tmp_path: Path) -> None:
    """On Linux the Playwright Chromium gets ``--no-sandbox``; a system browser never does.

    The bundled browser has no setuid sandbox helper, so a distribution
    that restricts unprivileged user namespaces refuses to start it
    sandboxed ("No usable sandbox!"); other platforms keep the sandbox.
    """
    bundled = standalone_app.playwright_chromium()
    if bundled is None:
        pytest.skip("needs the Playwright Chromium")
    on_linux = platform.system() == "Linux"
    proc = _run(["--print-command", "--url", _LOOPBACK], _browser_env(tmp_path, bundled))
    assert proc.returncode == 0, proc.stderr
    assert ("--no-sandbox" in proc.stdout.split()) is on_linux, proc.stdout
    # A browser outside Playwright's browsers directory is a system browser.
    stub = _write_stub_browser(tmp_path / "bin" / "chromium", tmp_path / "log")
    proc = _run(["--print-command", "--url", _LOOPBACK], _env(tmp_path, KISS_APP_BROWSER=str(stub)))
    assert proc.returncode == 0, proc.stderr
    assert "--no-sandbox" not in proc.stdout.split(), proc.stdout
    assert standalone_app.sandboxed(bundled, system="Linux") is False
    assert standalone_app.sandboxed(stub, system="Linux") is True
    assert standalone_app.sandboxed(bundled, system="Darwin") is True


def test_system_candidates_per_platform(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """macOS and Windows look in their stock install locations before the bundled browser."""
    monkeypatch.delenv("KISS_APP_BROWSER", raising=False)
    bundled = standalone_app.playwright_chromium()
    # macOS: the first browser installed under /Applications, else the bundled one.
    mac = next((Path(c) for c in standalone_app._MACOS_BROWSERS if Path(c).is_file()), bundled)
    assert standalone_app.find_browser(system="Darwin") == mac
    # Windows candidates are joined under the Program Files roots; a file at
    # that (literal, backslash-named) path is found like any executable.
    chrome = _write_stub_browser(
        tmp_path / r"Google\Chrome\Application\chrome.exe", tmp_path / "log"
    )
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    assert standalone_app.find_browser(system="Windows") == chrome
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "empty"))
    assert standalone_app.find_browser(system="Windows") == bundled


def test_a_site_stops_when_the_connection_it_was_told_of_is_gone() -> None:
    """A :class:`_Site` stops although a connection ``select`` announced was gone at its accept."""
    httpd, _ = _site()
    try:
        assert stops_after_stale_readiness(httpd.server_port, httpd.shutdown)
    finally:
        _stop(httpd)


# --- opening the window -----------------------------------------------------


def test_opens_the_daemon_url_detached(tmp_path: Path) -> None:
    """Without ``--url`` the daemon's loopback URL is awaited, then the browser starts detached.

    Detached is the browser still running as ``kiss-app`` returns: the
    stub runs until the test releases it (or a minute has passed) and
    then marks its exit.  The release is a file, so a stub that starts
    only after it exits at once.
    """
    log, release, exited = tmp_path / "browser.log", tmp_path / "release", tmp_path / "exited"
    stub = tmp_path / "bin" / "chrome"
    stub.parent.mkdir()
    write_sh_stub(
        stub,
        f'printf "%s\\n" "$@" >> "{log}"\ni=0\n'
        f'while [ ! -e "{release}" ] && [ $i -lt 600 ]; do sleep 0.1; i=$((i + 1)); done\n'
        f': > "{exited}"\n',
    )
    env = _env(tmp_path, KISS_APP_BROWSER=str(stub))
    url_file = Path(env["KISS_HOME"]) / "remote-url.json"
    httpd, url = _site()
    url = url.rstrip("/")
    # Two profiles: a window the browser opens on its own would show its profile picker.
    profiles = {"profiles_order": [standalone_app.brand_slug(), "another"]}
    local_state = Path(env["KISS_HOME"]) / "webapp-profile" / "Local State"
    local_state.parent.mkdir(parents=True)
    local_state.write_text(json.dumps({"profile": profiles, "browser": {}}))

    def write_late() -> None:
        time.sleep(1.0)
        url_file.parent.mkdir(parents=True, exist_ok=True)
        url_file.write_text(json.dumps({"local": "http://localhost:8787", "loopback": url}))

    writer = threading.Thread(target=write_late)
    started = time.monotonic()
    writer.start()
    try:
        proc = _run(["--wait", "15"], env)
        elapsed = time.monotonic() - started
        # kiss-app returned once the browser had survived its startup grace
        # period, while the browser was still running: detached.
        assert not exited.exists(), "kiss-app waited for the browser to exit"
    finally:
        release.touch()  # first: whatever fails below, the stub then exits
        writer.join()
        _stop(httpd)
    assert proc.returncode == 0, proc.stderr
    assert standalone_app.STARTUP_GRACE_SECS < elapsed, elapsed
    # The browser kiss-app left running started, and ends once released.
    assert wait_for(log.exists, 10), "the browser never started"
    assert wait_for(exited.exists, 10), "the released browser did not exit"
    assert _stub_calls(log) == [
        _app_flag(url),
        f"--user-data-dir={env['KISS_HOME']}/webapp-profile",
        f"--profile-directory={standalone_app.brand_slug()}",
        f"--class={standalone_app.brand_slug()}",
        "--no-first-run",
        "--no-default-browser-check",
        "--password-store=basic",
        "--use-mock-keychain",
        *_PLATFORM_FLAGS,
    ]
    # Only macOS needs the picker off: there the browser outlives its window.
    picker = {"show_picker_on_startup": False} if _MACOS else {}
    assert json.loads(local_state.read_text()) == {"profile": profiles | picker, "browser": {}}
    # And only there may the daemon's pages move their window to any display: the popup's
    # way back to a window the browser lost.  The site is the one the window shows.
    preferences = local_state.parent / standalone_app.brand_slug() / "Preferences"
    if _MACOS:
        assert _window_management(preferences) == {f"{url},*": {"setting": 1}}
    else:
        assert not preferences.exists()


def test_a_local_state_that_cannot_take_the_picker_setting_is_left_alone(tmp_path: Path) -> None:
    """No ``Local State``, one that is no JSON object, or already set: nothing is written."""
    local_state = tmp_path / "Local State"
    assert not standalone_app.disable_profile_picker(tmp_path)
    assert not local_state.exists()
    for content in ("{not JSON", "[]", '{"profile": []}'):
        local_state.write_text(content)
        assert not standalone_app.disable_profile_picker(tmp_path)
        assert local_state.read_text() == content
    local_state.write_text('{"profile": {}}')
    assert standalone_app.disable_profile_picker(tmp_path)
    written = local_state.read_text()
    assert json.loads(written) == {"profile": {"show_picker_on_startup": False}}
    assert not standalone_app.disable_profile_picker(tmp_path)  # already off
    assert local_state.read_text() == written


@posix_only("a directory without write permission")
def test_a_local_state_that_cannot_be_written_does_not_stop_the_app(tmp_path: Path) -> None:
    """A profile directory kiss-app cannot write to leaves the browser's setting as it is."""
    if os.geteuid() == 0:
        pytest.skip("root writes into a read-only directory")
    (tmp_path / "Local State").write_text('{"profile": {}}')
    tmp_path.chmod(0o500)
    try:
        assert not standalone_app.disable_profile_picker(tmp_path)
    finally:
        tmp_path.chmod(0o700)
    assert (tmp_path / "Local State").read_text() == '{"profile": {}}'


@posix_only("Chromium's SingletonLock is a symbolic link")
def test_the_picker_setting_is_not_written_under_a_running_browser(tmp_path: Path) -> None:
    """``Local State`` is written for the next browser only: never while one holds the directory.

    Chromium's ``SingletonLock`` names the holder, whatever executable
    it runs from: a start that is handed to that browser (a second
    kiss-app) leaves its file alone.  A lock that a browser left
    behind when it died, or that names no process, holds nothing.
    """
    local_state = tmp_path / "Local State"
    local_state.write_text('{"profile": {}}')
    lock = tmp_path / "SingletonLock"
    lock.symlink_to(f"host-{os.getpid()}")
    assert standalone_app.profile_browser_pid(tmp_path) == os.getpid()
    assert not standalone_app.disable_profile_picker(tmp_path)
    assert local_state.read_text() == '{"profile": {}}'
    gone = subprocess.Popen([sys.executable, "-c", ""])
    gone.wait()
    for target in (f"host-{gone.pid}", "host-", "no pid"):
        lock.unlink()
        lock.symlink_to(target)
        assert standalone_app.profile_browser_pid(tmp_path) is None, target
    assert standalone_app.disable_profile_picker(tmp_path)
    assert json.loads(local_state.read_text()) == {"profile": {"show_picker_on_startup": False}}


def _window_management(preferences: Path) -> Any:
    """The sites the profile's file *preferences* lets manage their windows, as it names them."""
    exceptions = json.loads(preferences.read_text())["profile"]["content_settings"]["exceptions"]
    return exceptions["window_placement"]


def test_the_app_profile_lets_the_daemons_pages_manage_their_window(tmp_path: Path) -> None:
    """The daemon's site gets Chromium's window-management permission in the app's profile.

    A profile that never ran gets a ``Preferences`` with the grant
    alone; one the browser wrote keeps everything else, and an entry
    of the site that is no grant becomes one.  The site is named as
    Chromium names an origin: scheme, host and port (the scheme's own
    when the URL names none, an IPv6 host in brackets).
    """
    preferences = tmp_path / "app" / "Preferences"
    assert standalone_app.allow_window_management(tmp_path, "app", "http://127.0.0.1:8787/x?y")
    written = preferences.read_text()
    assert json.loads(written) == {
        "profile": {"content_settings": {"exceptions": {
            "window_placement": {"http://127.0.0.1:8787,*": {"setting": 1}},
        }}},
    }
    assert not standalone_app.allow_window_management(tmp_path, "app", _LOOPBACK)  # granted
    assert preferences.read_text() == written
    theirs = {"https://example.com:443,*": {"last_modified": "1", "setting": 1}}
    refused = {"https://localhost:443,*": {"last_modified": "2", "setting": 2}}
    exceptions: dict[str, Any] = {"geolocation": {}, "window_placement": theirs | refused}
    others = {
        "browser": {"window_placement": {}},
        "profile": {"name": "app", "content_settings": {"exceptions": exceptions}},
    }
    preferences.write_text(json.dumps(others))
    for url in ("https://LOCALHOST/", "http://[::1]:8787/"):
        assert standalone_app.allow_window_management(tmp_path, "app", url), url
    exceptions["window_placement"] = theirs | {
        "https://localhost:443,*": {"setting": 1},
        "http://[::1]:8787,*": {"setting": 1},
    }
    assert json.loads(preferences.read_text()) == others, "the grants, and nothing else, changed"


@posix_only("Chromium's SingletonLock is a symbolic link")
def test_a_profile_that_cannot_take_the_window_grant_is_left_alone(tmp_path: Path) -> None:
    """No web site to name, a file that is not the browser's, a browser on the profile: no write.

    Nor is the file written that a browser has made since this launch
    looked for it (that browser's, started by a launch that did not
    wait for the lock), nor one that cannot be.
    """
    preferences = tmp_path / "app" / "Preferences"
    no_sites = (
        "", "file:///x", "ftp://localhost:123/", "http://", "http://127.0.0.1:port/",
        "http://127.0.0.1:0/", "http://[::1/", "http://bad host:88/", "http://bücher.example/",
    )
    for url in no_sites:
        assert not standalone_app.allow_window_management(tmp_path, "app", url), url
    assert not preferences.parent.exists()
    preferences.mkdir(parents=True)  # no regular file
    assert not standalone_app.allow_window_management(tmp_path, "app", _LOOPBACK)
    preferences.rmdir()
    nowhere = '{"profile": {"content_settings": {"exceptions": {"window_placement": 5}}}}'
    for content in ("{not JSON", "[]", '{"profile": []}', nowhere):
        preferences.write_text(content)
        assert not standalone_app.allow_window_management(tmp_path, "app", _LOOPBACK)
        assert preferences.read_text() == content
    preferences.write_text("{}")
    lock = tmp_path / "SingletonLock"
    lock.symlink_to(f"host-{os.getpid()}")
    assert not standalone_app.allow_window_management(tmp_path, "app", _LOOPBACK)
    lock.unlink()
    if os.geteuid():  # root writes into a read-only directory
        preferences.parent.chmod(0o500)
        try:
            assert not standalone_app.allow_window_management(tmp_path, "app", _LOOPBACK)
        finally:
            preferences.parent.chmod(0o700)
        assert preferences.read_text() == "{}"
    preferences.unlink()
    profiler = sys.getprofile()  # a profiler of the test run's, given back after

    def browser_starts(frame: FrameType, event: str, arg: object) -> None:
        if event == "call" and frame.f_code is standalone_app.atomic_write_text.__code__:
            sys.setprofile(profiler)
            preferences.write_text('{"profile": {"name": "its own"}}')

    sys.setprofile(browser_starts)
    try:
        assert not standalone_app.allow_window_management(tmp_path, "app", _LOOPBACK)
    finally:
        sys.setprofile(profiler)
    assert preferences.read_text() == '{"profile": {"name": "its own"}}'
    assert os.listdir(preferences.parent) == ["Preferences"], "the file written out is removed"


def test_without_a_daemon_url_fails_with_a_message(tmp_path: Path) -> None:
    """No URL file within ``--wait`` seconds: exit 1, nothing launched."""
    log = tmp_path / "browser.log"
    stub = _write_stub_browser(tmp_path / "bin" / "chrome", log)
    env = _env(tmp_path, KISS_APP_BROWSER=str(stub))
    proc = _run(["--wait", "0"], env)
    assert proc.returncode == 1
    assert f"{BRAND['product_name']} is not running" in proc.stderr
    assert "remote-url.json" in proc.stderr
    assert not log.exists()


def test_foreground_runs_the_browser_in_place(tmp_path: Path) -> None:
    """``--foreground`` execs the browser: its exit status is kiss-app's."""
    log = tmp_path / "browser.log"
    stub = _write_stub_browser(tmp_path / "bin" / "chrome", log, exit_code=7)
    httpd, url = _site()
    try:
        proc = _run(
            ["--foreground", "--url", url, "--wait", "0"],
            _env(tmp_path, KISS_APP_BROWSER=str(stub)),
        )
    finally:
        _stop(httpd)
    assert proc.returncode == 7
    assert _stub_calls(log)[0] == _app_flag(url)


def test_a_daemon_not_answering_yet_gets_the_start_page(tmp_path: Path) -> None:
    """The window opens at once on the packaged start page, set to move on to the app.

    After a reboot the app is relaunched before the daemon is spawned:
    the URL file is there, nothing answers at its URL yet.  The browser
    is started anyway, on ``media/appStart.html`` (a file:// page)
    told to probe the daemon and then show the app's page (on macOS
    the popup-opening page).
    """
    log = tmp_path / "browser.log"
    stub = _write_stub_browser(tmp_path / "bin" / "chrome", log, exit_code=0)
    with _no_daemon_port() as port:
        url = f"http://127.0.0.1:{port}"
        started = time.monotonic()
        proc = _run(["--url", url, "--wait", "0"], _env(tmp_path, KISS_APP_BROWSER=str(stub)))
    assert proc.returncode == 0, proc.stderr
    # Not the daemon's to wait for: two seconds of grace and an
    # interpreter's start, which takes seconds under the full run.
    assert time.monotonic() - started < 60
    flag = _stub_calls(log)[0]
    page, _sep, query = flag.partition("?")
    assert page == f"--app={standalone_app.APP_START_PAGE.as_uri()}"
    assert urllib.parse.parse_qs(query) == {
        "next": [_app_flag(url).removeprefix("--app=")],
        "probe": [f"{url}/api/app-window"],
        "title": [BRAND["product_name"]],
        **({"popup": ["1"]} if _MACOS else {}),
    }
    # --print-command names the app itself: it does not ask the daemon.
    proc = _run(
        ["--print-command", "--url", url], _env(tmp_path, KISS_APP_BROWSER=str(stub)),
    )
    assert shlex.split(proc.stdout)[1] == _app_flag(url)


def test_the_start_page_waits_for_the_daemon_and_then_shows_the_app() -> None:
    """In a real Chromium the start page probes until the daemon answers, then navigates.

    The page is a file:// origin asking an http://127.0.0.1 port: the
    probe must be allowed from there (a no-cors fetch) and a refused
    connection must keep the page waiting rather than fail it.
    """
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page()
            with _no_daemon_port() as port:
                daemon = f"http://127.0.0.1:{port}"
                url = standalone_app.start_page_url(f"{daemon}/landing", daemon)
                page.goto(url)
                assert page.title() == BRAND["product_name"]
                assert page.text_content("#name") == BRAND["product_name"]
                # The dots show that a probe failed: the page went on waiting.
                page.wait_for_function(
                    "document.querySelector('#dots').textContent", timeout=60000
                )
                assert page.url == url, "the page moved on without a daemon"
            httpd, _ = _site(port)
            try:
                page.wait_for_url(f"{daemon}/landing", timeout=60000)
            finally:
                _stop(httpd)
            assert "/landing" in _Hits.paths
        finally:
            browser.close()


class _StallingDaemon(http.server.BaseHTTPRequestHandler):
    """A stand-in daemon, down until told ``stops``, processes it stops before its first answer.

    Down, it drops every request unanswered, which fails the start
    page's probe at once.  ``stops`` and ``held`` are pidfds (process
    handles that keep naming their process after it exits, so no
    signal reaches a process that reused its number); the ones it
    stopped are in ``held`` until :func:`_resume` resumes them.
    """

    paths: list[str] = []
    stops: list[int] = []
    held: list[int] = []
    stopped = threading.Event()
    lock = threading.Lock()
    """Held to stop the processes once, and by :func:`_resume` as it disarms."""

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if not self.stops:
            self.close_connection = True
            return
        self.paths.append(self.path)
        with self.lock:
            if not self.stopped.is_set():
                try:
                    for pidfd in self.stops:
                        signal.pidfd_send_signal(pidfd, signal.SIGSTOP)
                        self.held.append(pidfd)
                finally:  # once: a failed stop shows in `held`, not as a retry
                    self.stopped.set()
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - http.server API
        pass


def _resume(pidfds: list[int]) -> None:
    """Disarm :class:`_StallingDaemon` and resume those of *pidfds* it stopped and holds."""
    with _StallingDaemon.lock:
        _StallingDaemon.stopped.set()
        for pidfd in pidfds:
            if pidfd in _StallingDaemon.held:
                _StallingDaemon.held.remove(pidfd)
                with contextlib.suppress(ProcessLookupError):  # its browser killed it
                    signal.pidfd_send_signal(pidfd, signal.SIGCONT)


def test_the_start_page_takes_an_answer_that_came_while_its_process_did_not_run() -> None:
    """A probe the daemon answered is not given up for the time the page itself did not run.

    The page gives a probe two seconds.  By the clock they also pass
    while its own process does not run: Chrome runs a hidden page's
    (the Mac locked) at background priority, and under the full run it
    got the CPU for moments 3 to 20 s apart.  The page then gave up
    every probe the daemon had answered at once before it looked at
    the answer (2026-11-26: the site asked twice in 30 s, the app never
    shown).  Here the daemon stops the processes the page needs as it
    answers, and they run again after those two seconds, the page's
    own a moment before the network process that holds the answer (so
    the deadline is what the page sees first): the page takes the
    answer and does not ask again.
    """
    if not hasattr(os, "pidfd_open"):
        pytest.skip("no pidfd to pin the browser's processes while they are stopped")
    _StallingDaemon.paths = []
    _StallingDaemon.stops = []
    _StallingDaemon.held = []
    _StallingDaemon.stopped.clear()
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StallingDaemon)
    httpd.socket.settimeout(0.5)  # as in `_site`
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        _run_stalled_start_page(f"http://127.0.0.1:{httpd.server_port}")
    finally:
        _stop(httpd)


def _run_stalled_start_page(daemon: str) -> None:
    """The browser side of the test above, against the :class:`_StallingDaemon` at *daemon*."""
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    renderers: list[int] = []  # pidfds of the browser's processes
    network: list[int] = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page()
            page.goto(standalone_app.start_page_url(f"{daemon}/landing", daemon))
            cdp = browser.new_browser_cdp_session()
            processes = cdp.send("SystemInfo.getProcessInfo")["processInfo"]
            pids = set()
            for x in processes:
                if x["type"] == "renderer":
                    renderers.append(os.pidfd_open(x["id"]))
                elif x["type"].endswith("NetworkService"):
                    network.append(os.pidfd_open(x["id"]))
                else:
                    continue
                pids.add(x["id"])
            # Pinned, a number the browser still lists names its own process:
            # one that exited before its pidfd was opened is not listed.
            listed = {x["id"] for x in cdp.send("SystemInfo.getProcessInfo")["processInfo"]}
            assert pids <= listed, "a process of the browser exited"
            _StallingDaemon.stops = renderers + network
            assert _StallingDaemon.stopped.wait(30)
            assert _StallingDaemon.held == renderers + network
            time.sleep(2.5)  # the page's two seconds pass with the answer waiting
            resumed = time.monotonic()
            _resume(renderers)
            time.sleep(0.2)
            _resume(network)
            if time.monotonic() - resumed > 1:
                # The page gives its answer 1.5 s more of its own running, and
                # ran that long without one: asking again is then right.
                pytest.skip("this process was held up between resuming the page and its answer")
            try:
                page.wait_for_url(f"{daemon}/landing", timeout=30000)
            except PlaywrightError as exc:
                # The page did leave for the app, which is what taking the answer is.
                # Chromium dropped that navigation: a network link of the host had changed
                # (the containers of other tests), of which its network process, stopped
                # until a moment ago, heard just then.
                if "net::ERR_NETWORK_CHANGED" not in str(exc):
                    raise
            asked = _StallingDaemon.paths.count(standalone_app.APP_WINDOW_API)
            assert asked == 1, _StallingDaemon.paths
        finally:
            _resume(renderers + network)  # no request stops them after this
            for pidfd in renderers + network:
                os.close(pidfd)
            browser.close()


def test_browser_dying_at_once_is_a_failure_with_its_stderr(tmp_path: Path) -> None:
    """A browser that exits non-zero within the grace period means no window: exit 1."""
    log = tmp_path / "browser.log"
    stub = _write_stub_browser(
        tmp_path / "bin" / "chrome", log, exit_code=3, stderr="Missing X server or $DISPLAY"
    )
    env = _env(tmp_path, KISS_APP_BROWSER=str(stub))
    proc = _run(["--url", _LOOPBACK, "--wait", "0"], env)
    assert proc.returncode == 1
    app_log = Path(env["KISS_HOME"]) / "kiss-app.log"
    assert f"The browser exited at once ({stub}); its stderr is in {app_log}:" in proc.stderr
    assert "    Missing X server or $DISPLAY" in proc.stderr
    assert app_log.read_text(encoding="utf-8") == "Missing X server or $DISPLAY\n"


def test_a_launch_that_cannot_happen_is_one_line_not_a_traceback(tmp_path: Path) -> None:
    """An ``OSError`` of the launch itself (the browser, its log) is a diagnostic and exit 1."""
    broken = _write_unrunnable(tmp_path / "bin" / "chrome")
    env = _env(tmp_path, KISS_APP_BROWSER=str(broken))
    for mode in ([], ["--foreground"]):
        proc = _run([*mode, "--url", _LOOPBACK, "--wait", "0"], env)
        assert proc.returncode == 1
        assert proc.stderr.startswith(f"Could not start {broken}: "), proc.stderr
        assert len(proc.stderr.splitlines()) == 1, proc.stderr
    # A log that cannot be written (a directory in its place): the browser is not started.
    calls = tmp_path / "browser.log"
    stub = _write_stub_browser(tmp_path / "bin" / "dies", calls, exit_code=3)
    app_log = tmp_path / "other-home" / "kiss-app.log"
    app_log.mkdir(parents=True)
    env = _env(tmp_path, KISS_APP_BROWSER=str(stub), KISS_HOME=str(app_log.parent))
    proc = _run(["--url", _LOOPBACK, "--wait", "0"], env)
    assert proc.returncode == 1
    assert proc.stderr.startswith(f"Could not start {stub}: "), proc.stderr
    assert str(app_log) in proc.stderr and len(proc.stderr.splitlines()) == 1, proc.stderr
    assert not calls.exists()
    # Nor is a log the dead browser's last words cannot be read back from (root reads any file).
    if os.geteuid() != 0:
        app_log.rmdir()
        app_log.touch(mode=0o200)
        proc = _run(["--url", _LOOPBACK, "--wait", "0"], env)
        assert proc.returncode == 1
        assert proc.stderr.startswith(f"Could not start {stub}: "), proc.stderr
        assert str(app_log) in proc.stderr and len(proc.stderr.splitlines()) == 1, proc.stderr
        assert calls.exists()


def test_browser_handing_off_to_a_running_instance_is_a_success(tmp_path: Path) -> None:
    """A browser that exits 0 at once (the URL went to an already-open instance): exit 0 at once.

    That kiss-app returns when the browser exits rather than after the
    grace period is checked without a stopwatch (on a loaded machine
    the test process itself can be held up for seconds, which a
    stopwatch would charge to kiss-app): a child running the real
    ``start_detached`` with an hour's grace must be back within 30 s,
    which it can only be by returning on the browser's exit.
    """
    log = tmp_path / "browser.log"
    stub = _write_stub_browser(tmp_path / "bin" / "chrome", log, exit_code=0)
    proc = _run(["--url", _LOOPBACK, "--wait", "0"], _env(tmp_path, KISS_APP_BROWSER=str(stub)))
    assert proc.returncode == 0, proc.stderr
    an_hours_grace = (
        "import subprocess, sys\n"
        "from kiss.server import standalone_app\n"
        "standalone_app.STARTUP_GRACE_SECS = 3600\n"
        "print(standalone_app.start_detached([sys.argv[1]], subprocess.DEVNULL))\n"
    )
    early = subprocess.run(  # killed and reaped by ``run`` should it sit out the hour
        [sys.executable, "-c", an_hours_grace, str(stub)],
        capture_output=True, text=True, timeout=30, env=source_pinned_env(),
    )
    assert (early.returncode, early.stdout) == (0, "True\n"), early.stderr


# --- a real browser window --------------------------------------------------


_MOVED_BOUNDS = (123, 77, 640, 480)
"""Where ``_Hits``'s page moves the macOS popup window to: left, top, width, height."""

_TRUE_PLACE = (163, 107)
"""Where a test has ``_Hits`` say the window server has a popup that reads another place."""


class _Hits(http.server.BaseHTTPRequestHandler):
    """A one-page site that records every request path.

    Like the daemon it serves the packaged ``media/appWindow.html`` and
    ``media/appWindow.js`` (the macOS popup window, its bounds keeper
    and its open/closing reports), and its page loads that script, so
    the window kiss-app opens on macOS is the real popup.  The page
    also moves and resizes a popup once to ``_MOVED_BOUNDS`` (a popup
    may move itself; an app window may not), so a relaunch shows
    whether the bounds were kept, and closes itself once ``close`` is
    set (it asks ``/close`` every 200 ms, sending what its bounds keeper
    saved last, which the site keeps in ``saved``).  Like the daemon,
    the site answers kiss-app's question whether the popup is open
    (``/api/app-window``) with ``app_window_open``, which the test sets:
    the daemon learns it from the popup's WebSocket connection, which
    this page does not make.  The popup's question where the window
    server has its window (``/api/app-window-position``) is answered
    as the daemon answers it, and kept with its answer, once the test
    has set ``positions`` to a list: the app's browser is looked up
    under ``KISS_HOME``, which must be the test's by then.  Until
    then the site cannot tell.  A popup that reads another place than
    ``elsewhere``, once a test has set that, is told that the window
    server has its window there: what the window server says of a
    window the browser lost, which takes a second display to bring
    about.
    """

    paths: list[str] = []
    app_window_open = False
    close = False
    saved: tuple[int, int, int, int] | None = None
    positions: list[tuple[str, dict[str, object]]] | None = None
    elsewhere: tuple[int, int] | None = None

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        self.paths.append(self.path)
        path, _, query = self.path.partition("?")
        media = Path(path).name
        ctype = "text/html"
        if path.startswith("/media/") and media in ("appWindow.html", "appWindow.js", "theme.js"):
            body = (standalone_app.MEDIA_DIR / media).read_bytes()
            ctype = "text/javascript" if media.endswith(".js") else ctype
        elif path == standalone_app.APP_WINDOW_API:
            body = json.dumps({"open": self.app_window_open}).encode()
            ctype = "application/json"
        elif path == standalone_app.APP_WINDOW_POSITION_API:
            answer: dict[str, object] = {"position": None, "fit": False}
            if _Hits.positions is not None:
                asked = standalone_app.app_window_bounds(query)
                place = _Hits.elsewhere
                if place and asked and not _fits([asked[:2]], [place], _BOUNDS_SLACK):
                    answer = {"position": place, "fit": False}
                else:
                    answer = standalone_app.app_window_position_answer(query)
                _Hits.positions.append((query, answer))
            body = json.dumps(answer).encode()
            ctype = "application/json"
        elif path == "/close":
            saved = json.loads(urllib.parse.parse_qs(query).get("saved", ["null"])[0])
            if saved:
                _Hits.saved = (saved["left"], saved["top"], saved["width"], saved["height"])
            body = b"1" if _Hits.close else b"0"
            ctype = "text/plain"
        else:
            body = (
                b"<title>Standalone window test</title><h1>standalone ok</h1>"
                b'<script src="/media/appWindow.js"></script><script>'
                b"if (window.name === 'kiss-app-window' && !localStorage.getItem('moved')) {"
                b"  localStorage.setItem('moved', '1');"
                + f"  window.moveTo({_MOVED_BOUNDS[0]}, {_MOVED_BOUNDS[1]});"
                f"  window.resizeTo({_MOVED_BOUNDS[2]}, {_MOVED_BOUNDS[3]});".encode()
                + b"}"
                b"setInterval(function () {"
                b"  fetch('/close?saved=' +"
                b"    encodeURIComponent(localStorage.getItem('kissAppWindowBounds')))"
                b"    .then(r => r.text())"
                b"    .then(t => { if (t === '1') window.close(); });"
                b"}, 200);</script>"
            )
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - http.server API
        pass


def test_real_browser_opens_the_page_in_app_mode(tmp_path: Path) -> None:
    """The chosen browser really starts in ``--app`` mode and loads the URL.

    Needs an X server (``Xvfb``, the process-wide display of
    :func:`web_stealth.virtual_display`, up when it is returned) and a
    Chromium-family browser; the window's WM_CLASS is checked when
    ``xwininfo`` is available.
    """
    browser = standalone_app.find_browser()
    display = web_stealth.virtual_display() if browser is not None else None
    if browser is None or display is None:
        pytest.skip("needs Xvfb and a Chromium-family browser")
    httpd, url = _site()  # a connection of its own for the browser's idle spare one
    # The child's HOME is a temp dir: name the browser found with the real one.
    env = _browser_env(tmp_path, browser, DISPLAY=display)
    profile = Path(env["KISS_HOME"]) / "webapp-profile"
    try:
        proc = _run(["--url", url], env)
        assert proc.returncode == 0, proc.stderr
        assert wait_for(lambda: "/" in _Hits.paths), _Hits.paths
        # Chromium honoured --profile-directory: the profile is the brand
        # slug, which its Wayland app id ends in, not "Default".
        assert wait_for(lambda: (profile / standalone_app.brand_slug()).is_dir()), list(
            profile.iterdir()
        )
        assert not (profile / "Default").exists()
        xwininfo = shutil.which("xwininfo")
        if xwininfo:
            # The window carries the page title as its name and, as its
            # WM_CLASS, the URL-derived instance Chromium gives app
            # windows plus the brand slug as its class (the --class
            # flag), which the launcher's file name matches; a cold
            # profile can take a while to map it.
            wanted = (
                "Standalone window test",
                f'("127.0.0.1" "{standalone_app.brand_slug()}")',
            )
            tree = ""
            deadline = time.monotonic() + 60
            while not all(w in tree for w in wanted) and time.monotonic() < deadline:
                tree = subprocess.run(
                    [xwininfo, "-root", "-tree", "-display", display],
                    capture_output=True,
                    text=True,
                    timeout=30,
                ).stdout
                time.sleep(0.1)
            assert all(w in tree for w in wanted), tree
    finally:
        try:
            # (no leading dashes: pkill would read them as its own options)
            subprocess.run(["pkill", "-f", f"user-data-dir={profile}"], check=False, timeout=30)
        finally:
            _stop(httpd)
            web_stealth.stop_virtual_display()


def _ioreg_printing(root: dict[str, Any]) -> str:
    """The body of a stand-in ``ioreg`` that prints *root* as its property list."""
    return f"printf %s {shlex.quote(plistlib.dumps(root).decode())}\n"


@pytest.mark.parametrize(
    ("ioreg", "locked"),
    [
        (_ioreg_printing({"IOConsoleLocked": True}), True),
        (_ioreg_printing({"IOKitBuildVersion": "x"}), False),
        ("exit 1\n", False),
        ("exit 0\n", False),
        (None, False),
    ],
    ids=["locked", "no word of a lock", "fails", "prints nothing", "missing"],
)
def test_a_console_is_locked_only_when_ioreg_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ioreg: str | None, locked: bool
) -> None:
    """The window-move part of the macOS test is left out for a locked console alone.

    An ``ioreg`` that cannot say (missing, failed, nothing printed) once
    ended the test before it had started the browser.
    """
    if ioreg is not None:
        write_sh_stub(tmp_path / "ioreg", ioreg)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert _console_locked() is locked


@pytest.mark.skipif(platform.system() != "Darwin", reason="checks the macOS brand bundle")
def test_macos_real_browser_runs_from_the_brand_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, display_on: None
) -> None:
    """On macOS the real browser starts from the brand bundle's clone and loads the page.

    The clone is built under the child's temp HOME.  Its helpers (GPU,
    renderer, network) run under Chromium's sandbox, which only lets
    them read the bundle they were started from: a clone made of
    symlinks dies at once with "GPU process isn't usable", so the page
    loading proves the copies and the re-signed executable work.

    The window is the popup ``media/appWindow.html`` opens.  It asks
    where the window server has its window and, told twice that this
    is not where its page reads it (as of a window the browser lost),
    moves there.  A reopen
    (``open -a``, a second kiss-app) brings it to the front, also
    while the popup is between connections (the daemon restarted): a
    second kiss-app waits for it to connect again rather than opening
    a second popup, and a start handed to the running browser while
    the popup is connected opens none either.  Once the user closes
    the popup the browser lives on without a window: a second kiss-app,
    told so by the site (as the daemon would, from the popup's
    WebSocket connection), hands it the command line for a new popup
    instead of a reopen (which would open an empty browser window).
    The daemon quits the browser that has no window left, so the next
    start is a fresh one, with the popup's bounds kept: after a few
    sweeps (:func:`standalone_app.sweep_windowless_app`) when the
    popup's connection merely dropped and its window is not known; at
    once when the window is, found by the bounds the popup named
    (:func:`standalone_app.find_app_window`) and seen to close
    (:func:`standalone_app.quit_closed_window`), however the
    connection ended.
    """
    browser = standalone_app.find_browser()
    if browser is None or standalone_app.macos_browser_bundle(browser) is None:
        pytest.skip("needs a Chromium-family browser in an application bundle")
    httpd, url = _site()
    env = _browser_env(tmp_path, browser)
    # The daemon-side check looks for the brand bundle under HOME when it
    # is armed, and for the browser that holds the app's profile under
    # KISS_HOME as a popup connects: the child's.
    monkeypatch.setenv("HOME", env["HOME"])
    monkeypatch.setenv("KISS_HOME", env["KISS_HOME"])
    monkeypatch.setattr(standalone_app, "_app_browser", None)
    monkeypatch.setattr(standalone_app, "_separate_spaces", None)
    _Hits.positions = []
    # The move is driven with the console unlocked only: a locked one hides the popup's page.
    locked = _console_locked()
    _Hits.elsewhere = None if locked else _TRUE_PLACE
    profile = Path(env["KISS_HOME"]) / "webapp-profile"
    bundle = tmp_path / "home" / "Applications" / f"{BRAND['product_name']}.app"
    exe_copy = bundle / "Contents" / "MacOS" / browser.name

    def popup_connects_late(asked: int, cancel: threading.Event) -> None:
        # Reconnects 3 s after kiss-app has asked whether the popup is open;
        # never when it does not ask, nor once the test is done with kiss-app.
        if wait_for(
            lambda: cancel.is_set() or _Hits.paths.count(standalone_app.APP_WINDOW_API) > asked
        ) and not cancel.wait(3.0):
            _Hits.app_window_open = True

    try:
        proc = _run(["--url", url], env)
        assert proc.returncode == 0, proc.stderr
        assert standalone_app.macos_bundle_browser(bundle, browser) == exe_copy
        assert wait_for(lambda: "/" in _Hits.paths), (
            _Hits.paths, (Path(env["KISS_HOME"]) / "kiss-app.log").read_text(),
        )
        # The window and its helpers run from the clone, not the browser's own bundle.
        assert standalone_app.macos_bundle_in_use(bundle)
        # kiss-app made sure the site answers before it started the
        # browser.  The --app page was the popup opener, which asked the
        # site whether the popup was open already, then closed itself:
        # one window, the popup, showing the page.
        requests = _page_requests()
        assert requests[0] == standalone_app.APP_WINDOW_API, _Hits.paths
        assert requests[1].startswith("/media/appWindow.html?url="), _Hits.paths
        assert requests[2] == standalone_app.APP_WINDOW_API, _Hits.paths
        assert "/media/theme.js" in _Hits.paths
        _Hits.app_window_open = True
        pid = _macos_engine_pid(exe_copy, profile)
        assert standalone_app.macos_bundle_pid(bundle) == pid
        # The browser the daemon takes a popup that connects now to run in.
        assert standalone_app.app_browser_pid() == pid
        # The popup may move its window to any display (kiss-app allowed
        # its site that before this browser started), so it asks the
        # daemon where the window server has the window.  Of the window
        # at the place its page moved it to, the site says what the
        # window server says of a window the browser lost: that it is
        # elsewhere.  Told so twice of the same bounds, the popup moves
        # there, and is then told (by the window server itself) that
        # its window is where its page reads it.
        there = (*(_MOVED_BOUNDS[:2] if locked else _TRUE_PLACE), *_MOVED_BOUNDS[2:])
        placed = _macos_windows(pid, [there], _BOUNDS_SLACK)
        assert _fits(placed, [there], _BOUNDS_SLACK), (placed, _Hits.positions, _Hits.paths)
        if not locked:
            assert wait_for(_popup_told_its_place), (_Hits.positions, _Hits.paths)
            asked = [query for query, _ in _Hits.positions or []]
            lost = asked[: asked.index("bounds=" + ",".join(map(str, placed[0])))]
            assert len(lost) >= 2 and lost[-1] == lost[-2], _Hits.positions
        # A click on the running app's icon (what `open -a` sends: a
        # reopen event) brings that window to the front and opens no
        # other, which it would for an app window (Chromium opens a new
        # browser window when it finds no window of its own to focus).
        subprocess.run(["open", "-a", str(bundle)], check=True, timeout=60)
        time.sleep(3)
        assert _macos_windows(pid, placed) == placed
        # A second kiss-app while the window is open does the same.
        proc = _run(["--url", url], env)
        assert proc.returncode == 0, proc.stderr
        assert "already open" in proc.stdout
        time.sleep(3)
        assert _macos_windows(pid, placed) == placed
        assert _Hits.paths.count("/") == 1, _Hits.paths
        # The popup between connections (the daemon restarted; the
        # reconnect is due within seconds): a second kiss-app waits for
        # it rather than handing the browser a start for a second popup.
        _Hits.app_window_open = False
        cancel = threading.Event()
        late = threading.Thread(
            target=popup_connects_late,
            args=(_Hits.paths.count(standalone_app.APP_WINDOW_API), cancel),
        )
        started = time.monotonic()
        late.start()
        try:
            proc = _run(["--url", url], env)
        finally:
            cancel.set()
            late.join()
        assert proc.returncode == 0, proc.stderr
        assert "already open" in proc.stdout
        assert 3 <= time.monotonic() - started < standalone_app.APP_WINDOW_SETTLE_SECS
        assert _Hits.app_window_open
        time.sleep(3)
        assert _macos_windows(pid, placed) == placed
        assert _Hits.paths.count("/") == 1, _Hits.paths
        # A start handed to the running browser while the popup is
        # connected (two kiss-app at once): the --app page learns so
        # from the site and closes without opening another popup.
        command = standalone_app.app_command(
            exe_copy,
            standalone_app.app_window_url(url),
            profile,
            standalone_app.brand_slug(),
            sandbox=standalone_app.sandboxed(browser),
            popups=True,
        )
        pages = len(_Hits.paths)
        assert subprocess.run(command, env=env, timeout=60).returncode == 0
        assert wait_for(
            lambda: any(p.startswith("/media/appWindow.html?url=") for p in _Hits.paths[pages:])
        ), _Hits.paths[pages:]
        time.sleep(3)
        assert _Hits.paths.count("/") == 1, _Hits.paths
        assert _macos_windows(pid, placed) == placed
        # The daemon's check leaves a browser alone whose popup is
        # connected, and one that still has a window on screen after
        # the popup's page went away (a reload).
        assert standalone_app.app_window_event("open", browser=pid)
        assert not standalone_app.quit_closed_app(bundle)
        assert not standalone_app.sweep_windowless_app(bundle)
        assert standalone_app.app_window_event("closing", browser=pid)
        time.sleep(standalone_app.APP_WINDOW_QUIT_GRACE_SECS + 1)
        assert standalone_app.macos_bundle_in_use(bundle)
        assert _macos_windows(pid, placed) == placed
        # The user closes the window: the browser lives on without one.
        # kiss-app, told by the site that the popup is gone (and stays
        # so for the settling time: a minimized popup between
        # connections looks the same from outside), hands its command
        # line to the running browser, which opens a new popup where
        # the old one was, instead of sending a reopen.
        _Hits.close = True
        assert _macos_windows(pid, []) == []
        assert standalone_app.macos_bundle_in_use(bundle)
        _Hits.close = False
        _Hits.app_window_open = False
        started = time.monotonic()
        proc = _run(["--url", url], env)
        assert proc.returncode == 0, proc.stderr
        assert "already open" not in proc.stdout
        assert time.monotonic() - started >= standalone_app.APP_WINDOW_SETTLE_SECS
        # (The profile picker's setting is for a browser about to start:
        # this one has read the file, and writes it.)
        assert "show_picker_on_startup" not in (profile / "Local State").read_text()
        assert wait_for(lambda: _Hits.paths.count("/") == 2), _Hits.paths
        assert _macos_windows(pid, placed) == placed
        # Closed again, with the popup's connection merely dropped (the
        # daemon's keepalive timed out): no quit at once (the window
        # may be minimized), but the sweeps that find the browser
        # without popup and window several times in a row quit it.
        _Hits.close = True
        assert _macos_windows(pid, []) == []
        assert standalone_app.app_window_event("open", browser=pid)
        assert standalone_app.app_window_event("dropped", browser=pid)
        time.sleep(standalone_app.APP_WINDOW_QUIT_GRACE_SECS + 1)
        assert standalone_app.macos_bundle_in_use(bundle)
        sweeps = [
            standalone_app.sweep_windowless_app(bundle)
            for _ in range(standalone_app.APP_WINDOW_SWEEP_STRIKES)
        ]
        assert sweeps == [False] * (standalone_app.APP_WINDOW_SWEEP_STRIKES - 1) + [True]
        assert wait_for(lambda: not standalone_app.macos_bundle_in_use(bundle))
        assert standalone_app.macos_bundle_pid(bundle) is None
        assert not standalone_app.quit_closed_app(bundle)
        assert not standalone_app.sweep_windowless_app(bundle)
        # The popup's bounds (moved once by the page) survive a relaunch:
        # the browser forgets a popup's bounds, appWindow.js keeps them.
        _Hits.close = False
        proc = _run(["--url", url], env)
        assert proc.returncode == 0, proc.stderr
        assert wait_for(lambda: _Hits.paths.count("/") == 3), _Hits.paths
        pid = _macos_engine_pid(exe_copy, profile)
        assert _macos_windows(pid, placed) == placed, _Hits.paths
        # For this fresh start kiss-app turned the browser's profile picker off.
        local_state = json.loads((profile / "Local State").read_text())
        assert local_state["profile"]["show_picker_on_startup"] is False
        # The popup names its window's bounds as it connects (what its
        # bounds keeper saves), and the daemon finds the window by them.
        # A connection that breaks while the window is there quits
        # nothing ...
        assert wait_for(lambda: [_Hits.saved] == placed), (_Hits.saved, placed)
        assert standalone_app.app_window_event("open", _Hits.saved, pid)
        assert wait_for(lambda: _popup_found(pid)), standalone_app._app_browser
        assert standalone_app.app_window_event("dropped", browser=pid)
        time.sleep(standalone_app.APP_WINDOW_QUIT_GRACE_SECS + 1)
        assert standalone_app.macos_bundle_pid(bundle) == pid
        # ... and the window closed quits the browser at once, though
        # the connection merely broke (the daemon was sending to the
        # window): no page going away, no sweeps.
        assert standalone_app.app_window_event("open", _Hits.saved, pid)
        assert wait_for(lambda: _popup_found(pid)), standalone_app._app_browser
        _Hits.close = True
        assert _macos_windows(pid, []) == []
        assert standalone_app.app_window_event("dropped", browser=pid)
        assert wait_for(lambda: not standalone_app.macos_bundle_in_use(bundle))
        assert standalone_app.macos_bundle_pid(bundle) is None
        # A popup that named no bounds (a page of an older release),
        # closed with its page going away: the daemon's check quits the
        # browser without a window after the grace period.
        _Hits.close = False
        proc = _run(["--url", url], env)
        assert proc.returncode == 0, proc.stderr
        assert wait_for(lambda: _Hits.paths.count("/") == 4), _Hits.paths
        pid = _macos_engine_pid(exe_copy, profile)
        assert _macos_windows(pid, placed) == placed, _Hits.paths
        _Hits.close = True
        assert _macos_windows(pid, []) == []
        assert standalone_app.app_window_event("open", browser=pid)
        assert standalone_app.app_window_event("closing", browser=pid)
        assert wait_for(lambda: not standalone_app.macos_bundle_in_use(bundle))
        assert standalone_app.macos_bundle_pid(bundle) is None
    finally:
        try:
            subprocess.run(["pkill", "-f", f"user-data-dir={profile}"], check=False, timeout=30)
        finally:
            _stop(httpd)


_HANDOFF_SECS = 180
"""How long the start page gets from the site's start to its request for the app.

A watchdog: a healthy handoff takes 0.1 to 1.7 s, and a page that does
not hand over never asks for the app.  Every step of it needs the
page's process to run, which Chrome runs at background priority while
the window is hidden (the Mac locked): under the full run it got the
CPU for moments 3 to 20 s apart (2026-11-26), and a handoff measured
with the Mac locked took 30 s, all of the 30 s it had before.
"""


@pytest.mark.skipif(not _MACOS, reason="the brand bundle is macOS-only")
def test_macos_real_browser_started_before_the_daemon_shows_the_start_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, display_on: None
) -> None:
    """After a reboot the app is relaunched before the daemon: a window at once, the app later.

    kiss-app starts the browser on the packaged start page while
    nothing answers at the daemon's URL (the file survived the reboot):
    a window is on screen within seconds, titled after the app.  Once
    the site answers, the page moves on to the popup opener, which
    opens the popup with the app and closes itself: one window, the
    popup, as on a start with the daemon up.  A second kiss-app
    meanwhile brings the waiting window to the front (the site cannot
    be asked, so the window on screen decides) instead of opening
    another.  Chrome 156 gives the popup the start page opens no
    geometry, so ``appWindow.html`` hands the app on to a popup it
    opens itself, which can be placed: the bounds asserts below fail
    without that.  Its fallback for a blocked popup is not driven here:
    kiss-app lets the macOS pages open popups without a click.
    """
    browser = standalone_app.find_browser()
    if browser is None or standalone_app.macos_browser_bundle(browser) is None:
        pytest.skip("needs a Chromium-family browser in an application bundle")
    port = find_free_port()
    url = f"http://127.0.0.1:{port}/"
    env = _browser_env(tmp_path, browser)
    monkeypatch.setenv("HOME", env["HOME"])
    profile = Path(env["KISS_HOME"]) / "webapp-profile"
    bundle = tmp_path / "home" / "Applications" / f"{BRAND['product_name']}.app"
    exe_copy = bundle / "Contents" / "MacOS" / browser.name
    _Hits.paths = []
    _Hits.app_window_open = False
    _Hits.close = False
    # Bound, not listening, while the daemon is "down": the probe gets
    # no answer (macOS neither accepts nor refuses a connection to such
    # a port, so the page gives each probe up after its two seconds),
    # and no other test process can take the port meanwhile (one did,
    # under the full run: its site answered the probe and served the
    # app, whose popup then retried its WebSocket against the site
    # below).
    reserved = _reserve_port(port)
    try:
        started = time.monotonic()
        proc = _run(["--url", url], env)
        assert proc.returncode == 0, proc.stderr
        assert time.monotonic() - started < 15, "kiss-app waited for the daemon"
        pid = _macos_engine_pid(exe_copy, profile)
        assert wait_for(lambda: bool(standalone_app.macos_windows_on_screen(pid))), (
            (Path(env["KISS_HOME"]) / "kiss-app.log").read_text()
        )
        assert _Hits.paths == [], "nothing served the site yet"
        # The page moves itself into a popup right after its first
        # paint (a reopen counts popups, not app windows): let the move
        # settle (two windows for a moment on a slow first start of the
        # clone) before a click on the icon, which brings the waiting
        # window to the front and opens no second window.
        time.sleep(3)
        assert wait_for(lambda: standalone_app.macos_windows_on_screen(pid) == 1)
        proc = _run(["--url", url], env)
        assert proc.returncode == 0, proc.stderr
        assert "already open" in proc.stdout
        time.sleep(3)
        assert standalone_app.macos_windows_on_screen(pid) == 1
        reserved.close()
        httpd, _ = _site(port)
        try:
            assert wait_for(lambda: "/" in _Hits.paths, _HANDOFF_SECS), _Hits.paths
            requests = _page_requests()
            page = _start_page_handoff(requests)
            assert requests[page + 1] == standalone_app.APP_WINDOW_API, _Hits.paths
            _Hits.app_window_open = True
            placed = _macos_windows(pid, [_MOVED_BOUNDS], _BOUNDS_SLACK)
            assert _fits(placed, [_MOVED_BOUNDS], _BOUNDS_SLACK), (placed, _Hits.paths)
            assert _Hits.paths.count("/") == 1, _Hits.paths
            # The user closes the window and the daemon goes down (a
            # restart).  The browser lives on without a window (no
            # daemon sweeps it here), so the next kiss-app hands it the
            # start page; once the daemon is back the popup shows the
            # app where it was: the opener restores the bounds the
            # page saved, the page itself moves only once per profile.
            # The bounds keeper saves what the page sees, which under
            # load can lag behind the window server: the user closes
            # the window once the moved bounds are saved.
            assert wait_for(lambda: [_Hits.saved] == placed), (_Hits.saved, placed)
            _Hits.close = True
            assert _macos_windows(pid, []) == []
            _Hits.close = False
            _Hits.app_window_open = False
        finally:
            _stop(httpd)
            reserved = _reserve_port(port)  # the daemon's port, down again
        proc = _run(["--url", url], env)
        assert proc.returncode == 0, proc.stderr
        assert "already open" not in proc.stdout
        assert wait_for(lambda: bool(standalone_app.macos_windows_on_screen(pid)))
        time.sleep(3)
        assert wait_for(lambda: standalone_app.macos_windows_on_screen(pid) == 1)
        reserved.close()
        httpd, _ = _site(port)  # starts a fresh path log
        try:
            assert wait_for(lambda: "/" in _Hits.paths, _HANDOFF_SECS), _Hits.paths
            _start_page_handoff(_page_requests())
            assert _macos_windows(pid, placed) == placed, _Hits.paths
            assert _Hits.paths.count("/") == 1, _Hits.paths
        finally:
            _stop(httpd)
    finally:
        reserved.close()
        subprocess.run(["pkill", "-f", f"user-data-dir={profile}"], check=False, timeout=30)


def _popup_told_its_place() -> bool:
    """Whether the site told the popup at ``_TRUE_PLACE`` that its window is where it reads it."""
    there = (*_TRUE_PLACE, *_MOVED_BOUNDS[2:])
    fit = standalone_app.macos_separate_spaces()
    for query, answer in list(_Hits.positions or []):
        bounds = standalone_app.app_window_bounds(query)
        if (
            bounds is not None
            and _fits([bounds], [there], _BOUNDS_SLACK)
            and answer == {"position": bounds[:2], "fit": fit}
        ):
            return True
    return False


def _popup_found(pid: int) -> bool:
    """Whether the daemon has found the window of every popup that connected from browser *pid*."""
    known = standalone_app._app_browser
    return known is not None and known[0] == pid and bool(known[1]) and known[2] == 0


def _macos_engine_pid(exe: Path, profile: Path) -> int:
    """The pid of the browser process *exe* running with *profile* as its user data dir."""
    listing = subprocess.run(
        ["ps", "-axo", "pid=,command="], capture_output=True, text=True, timeout=30
    )
    for line in listing.stdout.splitlines():
        pid, _, command = line.strip().partition(" ")
        if command.startswith(f"{exe} ") and f"--user-data-dir={profile} " in command:
            return int(pid)
    raise AssertionError(f"no {exe} with --user-data-dir={profile} in\n{listing.stdout}")


_WINDOWS_JXA = """
ObjC.import('CoreGraphics');
function run(argv) {
  var ref = $.CGWindowListCopyWindowInfo(
    $.kCGWindowListOptionOnScreenOnly | $.kCGWindowListExcludeDesktopElements,
    $.kCGNullWindowID);
  var list = ObjC.deepUnwrap(ObjC.castRefToObject(ref));
  var out = [];
  for (var i = 0; i < list.length; i++) {
    var w = list[i];
    if (w.kCGWindowOwnerPID === parseInt(argv[0], 10) && w.kCGWindowLayer === 0) {
      var b = w.kCGWindowBounds;
      out.push([b.X, b.Y, b.Width, b.Height]);
    }
  }
  return JSON.stringify(out);
}
"""


_BOUNDS_SLACK = 4
"""How many points the window server may nudge a window from where its page put it.

On a Mac whose main display is an external one (lid closed), the page's
``window.moveTo(123, 77)`` lands at top 74.  Only that first placement
gets the slack: the tests then expect every later window at exactly the
bounds first seen, so a drift across relaunches still fails.
"""


def _fits(windows: list[tuple[int, ...]], expected: list[tuple[int, ...]], slack: int) -> bool:
    """Whether *windows* are *expected*, each edge within *slack* points."""
    return len(windows) == len(expected) and all(
        abs(a - b) <= slack
        for window, want in zip(windows, expected)
        for a, b in zip(window, want)
    )


def _macos_windows(
    pid: int, expected: list[tuple[int, ...]], slack: int = 0
) -> list[tuple[int, ...]]:
    """The on-screen windows of process *pid* as (left, top, width, height), front to back.

    Waits up to 30 s for them to be *expected*, each edge within *slack*
    points, then returns whatever is there.  The list comes from the
    window server (JXA over CoreGraphics), which needs no accessibility
    permission; a minimized window is off screen and not listed.
    """
    deadline = time.monotonic() + 30
    while True:
        out = subprocess.run(
            ["osascript", "-l", "JavaScript", "-e", _WINDOWS_JXA, str(pid)],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
        windows = [tuple(int(v) for v in w) for w in json.loads(out)]
        if _fits(windows, expected, slack) or time.monotonic() >= deadline:
            return windows
        time.sleep(0.1)


# --- desktop launchers ------------------------------------------------------


def _desktop_fields(entry: Path) -> dict[str, str]:
    lines = entry.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "[Desktop Entry]"
    return dict(line.split("=", 1) for line in lines[1:])


def test_linux_launcher_carries_the_brand(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``.desktop`` entry named after the product, with its icon, exec and window class."""
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    icon, exe, state = tmp_path / "icon.png", tmp_path / "kiss-app", tmp_path / "state"
    # Written for Chrome, whatever browser this machine (or KISS_APP_BROWSER) has.
    chrome = Path("chrome")
    entry = standalone_app.install_launcher(
        BRAND, icon, exe, home=tmp_path, system="Linux", state_dir=state, browser=chrome
    )
    assert (
        entry
        == tmp_path / ".local" / "share" / "applications" / f"{standalone_app.brand_slug()}.desktop"
    )
    assert entry is not None and os.access(entry, os.X_OK)
    fields = _desktop_fields(entry)
    assert fields["Name"] == BRAND["product_name"]
    assert fields["Comment"] == BRAND["tagline"]
    assert fields["Exec"] == f'env KISS_HOME="{state}" "{exe}"'
    assert fields["Icon"] == str(icon)
    # The Wayland app id of the window (X11 matches the file name).
    assert fields["StartupWMClass"] == "chrome-127.0.0.1__-kiss-sorcar"
    assert fields["Type"] == "Application" and fields["Terminal"] == "false"

    branded = standalone_app.install_launcher(
        SEAMLESS_LOOP, icon, exe, home=tmp_path, system="Linux", browser=chrome
    )
    assert branded is not None and branded.name == "seamless-loop.desktop"
    fields = _desktop_fields(branded)
    assert fields["Name"] == "Seamless Loop"
    assert fields["Comment"] == SEAMLESS_LOOP["tagline"]
    assert fields["StartupWMClass"] == "chrome-127.0.0.1__-seamless-loop"

    # An absolute XDG_DATA_HOME relocates the entry; uninstall removes exactly it.
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    moved = standalone_app.install_launcher(BRAND, icon, exe, home=tmp_path, system="Linux")
    assert moved == tmp_path / "xdg" / "applications" / entry.name
    assert moved is not None
    assert standalone_app.uninstall_launcher(BRAND, home=tmp_path, system="Linux") == moved
    assert not moved.exists() and entry.exists()
    assert standalone_app.uninstall_launcher(BRAND, home=tmp_path, system="Linux") is None
    # A relative XDG_DATA_HOME is ignored, as the XDG spec says.  The
    # reinstall (for another state directory) replaces the entry: a
    # desktop reading it meanwhile, held open here, keeps the complete
    # old entry, never a cut-short one, and no staging file is left.
    monkeypatch.setenv("XDG_DATA_HOME", "relative/data")
    old = entry.read_bytes()
    with entry.open("rb") as held:
        assert (
            standalone_app.install_launcher(BRAND, icon, exe, home=tmp_path, system="Linux")
            == entry
        )
        assert held.read() == old
    assert entry.read_bytes() != old and _desktop_fields(entry)["Name"] == BRAND["product_name"]
    assert os.access(entry, os.X_OK)
    assert set(entry.parent.iterdir()) == {entry, branded}
    assert standalone_app.uninstall_launcher(BRAND, home=tmp_path, system="Linux") == entry


def _key_file_string(raw: str) -> str:
    """Decode a desktop entry string value: ``\\s`` ``\\n`` ``\\t`` ``\\r`` ``\\\\`` sequences."""
    out, i = "", 0
    while i < len(raw):
        if raw[i] == "\\" and i + 1 < len(raw):
            out += {"s": " ", "n": "\n", "t": "\t", "r": "\r", "\\": "\\"}[raw[i + 1]]
            i += 2
        else:
            out += raw[i]
            i += 1
    return out


def _parse_desktop_exec(raw: str) -> list[str]:
    """Split a raw ``Exec`` line as the desktop entry spec prescribes.

    The key-file layer decodes its escape sequences first; then arguments
    are separated by spaces, a double-quoted argument may hold spaces
    with backslash escaping the next character, and after unquoting
    ``%%`` is a literal percent sign (other ``%x`` are field codes).
    """
    args: list[str] = []
    current, quoted, escaped = "", False, False
    for ch in _key_file_string(raw) + " ":
        if escaped:
            current, escaped = current + ch, False
        elif quoted and ch == "\\":
            escaped = True
        elif ch == '"':
            quoted = not quoted
        elif ch == " " and not quoted:
            args.append(current.replace("%%", "%"))
            current = ""
        else:
            current += ch
    return [a for a in args if a]


def test_launcher_paths_are_escaped_for_their_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Desktop-entry field codes and quoting, and shell metacharacters, cannot break the launchers.

    The desktop entry's ``Exec`` is parsed the way the spec and GLib do
    (key-file escapes, then quoted arguments with backslash escapes, then
    ``%%`` -> ``%``), and, where GLib's own launcher is importable by the
    system ``python3`` (``python3-gi``), launched by it for real; the
    macOS launcher is run by ``sh``.  Both run a kiss-app stub in the
    odd path, which records the ``KISS_HOME`` and arguments it got.
    """
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)  # the entry goes under tmp_path
    odd = tmp_path / 'we%ird $dir "q" `b` \\s %f'
    exe, state = odd / "kiss-app", odd / "state"
    log = tmp_path / "log"
    _write_stub_browser(exe, log)
    exe.write_text(
        exe.read_text(encoding="utf-8").replace('"$@"', '"$KISS_HOME" "$@"'), encoding="utf-8"
    )
    entry = standalone_app.install_launcher(
        BRAND, tmp_path / "i.png", exe, home=tmp_path, system="Linux", state_dir=state
    )
    assert entry is not None and entry.is_relative_to(tmp_path)
    raw_exec = _desktop_fields(entry)["Exec"]
    assert _parse_desktop_exec(raw_exec) == ["env", f"KISS_HOME={state}", str(exe)]
    assert "%%f" in raw_exec and '\\\\"' in raw_exec and "\\\\$" in raw_exec and "\\\\`" in raw_exec
    system_python = shutil.which("python3", path="/usr/bin:/bin")
    gio_launch = (
        "import sys, gi; gi.require_version('Gio', '2.0'); from gi.repository import Gio; "
        "sys.exit(0 if Gio.DesktopAppInfo.new_from_filename(sys.argv[1]).launch([], None) else 2)"
    )
    if (
        system_python
        and subprocess.run(
            [system_python, "-c", "import gi"], capture_output=True, timeout=60
        ).returncode
        == 0
    ):
        proc = subprocess.run(
            [system_python, "-c", gio_launch, str(entry)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        assert _stub_calls(log) == [str(state)]
        log.unlink()

    script = tmp_path / "launcher"
    script.write_text(standalone_app.macos_launcher_script(exe, state), encoding="utf-8")
    script.chmod(0o755)
    proc = subprocess.run(["sh", str(script)], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert _stub_calls(log) == [str(state), "--foreground"]


def test_macos_launcher_is_an_app_bundle(tmp_path: Path) -> None:
    """``~/Applications/<Product Name>.app`` with Info.plist and a launcher that execs kiss-app.

    Run on any platform: the icon conversion needs macOS' ``sips`` and
    ``iconutil``, so the bundle has an icon only where they exist.
    """
    icon, exe = tmp_path / "icon.png", tmp_path / "kiss-app"
    icon.write_bytes(BRAND_ICON_PNG)
    state = tmp_path / "state dir"
    # A bare browser binary: the plain bundle, whatever browsers the host has.
    bare = _write_stub_browser(tmp_path / "bin" / "chrome", tmp_path / "log")
    bundle = standalone_app.install_launcher(
        SEAMLESS_LOOP, icon, exe, home=tmp_path, system="Darwin", state_dir=state, browser=bare
    )
    assert bundle == tmp_path / "Applications" / "Seamless Loop.app"
    assert bundle is not None
    with (bundle / "Contents" / "Info.plist").open("rb") as f:
        info = plistlib.load(f)
    assert info["CFBundleName"] == "Seamless Loop"
    assert info["CFBundleDisplayName"] == "Seamless Loop"
    assert info["CFBundleIdentifier"] == "org.kiss-sorcar.seamless-loop"
    assert info["CFBundleExecutable"] == "launcher"
    launcher = bundle / "Contents" / "MacOS" / "launcher"
    assert os.access(launcher, os.X_OK)
    assert launcher.read_text(encoding="utf-8") == (
        f"#!/bin/sh\nKISS_HOME='{state}'\nexport KISS_HOME\nexec {exe} --foreground\n"
    )
    icns = bundle / "Contents" / "Resources" / "AppIcon.icns"
    has_tools = shutil.which("sips") and shutil.which("iconutil")
    assert icns.is_file() == bool(has_tools)
    assert ("CFBundleIconFile" in info) == bool(has_tools)
    assert not (bundle / "Contents" / "Resources" / "AppIcon.iconset").exists()

    # Re-installing replaces the plain bundle; uninstall removes it.
    (bundle / "stale").write_text("x")
    assert (
        standalone_app.install_launcher(
            SEAMLESS_LOOP, icon, exe, home=tmp_path, system="Darwin", browser=bare
        )
        == bundle
    )
    assert not (bundle / "stale").exists()
    assert (
        standalone_app.uninstall_launcher(SEAMLESS_LOOP, home=tmp_path, system="Darwin") == bundle
    )
    assert not bundle.exists()
    assert standalone_app.uninstall_launcher(SEAMLESS_LOOP, home=tmp_path, system="Darwin") is None


def test_other_platforms_have_no_launcher(tmp_path: Path) -> None:
    """A platform that is not Linux, macOS or Windows gets no launcher file."""
    assert (
        standalone_app.install_launcher(
            BRAND, tmp_path / "i.png", tmp_path / "x", home=tmp_path, system="FreeBSD"
        )
        is None
    )
    assert standalone_app.uninstall_launcher(BRAND, home=tmp_path, system="FreeBSD") is None
    assert list(tmp_path.iterdir()) == []


def test_windows_launcher_is_a_start_menu_shortcut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Windows launcher is ``<Product Name>.lnk`` in the Start Menu of the profile.

    Writing it takes Windows (``kiss/tests/server/test_windows_install.py``);
    where it goes is the same answer everywhere.
    """
    programs = Path("Microsoft", "Windows", "Start Menu", "Programs")
    shortcut = tmp_path / "AppData" / "Roaming" / programs / f"{BRAND['product_name']}.lnk"
    assert standalone_app.windows_launcher_path(tmp_path) == shortcut
    assert standalone_app.launcher_path(home=tmp_path, system="Windows") == shortcut
    branded = standalone_app.launcher_path(SEAMLESS_LOOP, tmp_path, "Windows")
    assert branded == shortcut.with_name(f"{SEAMLESS_LOOP['product_name']}.lnk")
    # Without a home it is the user's own: %APPDATA%, else the profile's AppData.
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    assert standalone_app.windows_launcher_path() == tmp_path / "roaming" / programs / shortcut.name
    monkeypatch.delenv("APPDATA")
    assert standalone_app.windows_launcher_path() == (
        Path.home() / "AppData" / "Roaming" / programs / shortcut.name
    )
    assert list(tmp_path.iterdir()) == []


def test_write_ico_converts_the_app_icon(tmp_path: Path) -> None:
    """The app's PNG becomes a Windows icon up to 256 pixels; what is no image leaves no file."""
    ico = tmp_path / "icons" / "app.ico"
    assert standalone_app.write_ico(standalone_app.ICON_FILE, ico) is True
    with Image.open(ico) as image:
        assert image.format == "ICO"
        assert image.size == (256, 256)
        assert {(16, 16), (48, 48), (256, 256)} <= image.info["sizes"]
    text = tmp_path / "text.png"
    text.write_text("not an image", encoding="utf-8")
    assert standalone_app.write_ico(text, tmp_path / "text.ico") is False
    assert not (tmp_path / "text.ico").exists()
    # A conversion that fails removes no icon of another install: its shortcut names that file.
    assert standalone_app.write_ico(text, ico) is False
    with Image.open(ico) as image:
        assert image.size == (256, 256)
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["app.ico", "icons", "text.png"]


def test_home_option_names_the_state_directory(tmp_path: Path) -> None:
    """``--home DIR`` is ``KISS_HOME=DIR`` for the run: the daemon's URL file is read there."""
    home = tmp_path / "given home"
    proc = _run(["--home", str(home), "--print-command"], _env(tmp_path))
    assert proc.returncode == 1
    assert f"no URL in {home / 'remote-url.json'} after" in proc.stderr


def _expected_launcher(tmp_path: Path, product_name: str, slug: str) -> Path:
    """Where the CLI puts the launcher on this platform (see ``_env``: HOME, XDG_DATA_HOME)."""
    if platform.system() == "Darwin":
        return tmp_path / "home" / "Applications" / f"{product_name}.app"
    return tmp_path / "xdg" / "applications" / f"{slug}.desktop"


def test_launcher_command_line(tmp_path: Path) -> None:
    """``--install-launcher`` / ``--uninstall-launcher`` report what they did."""
    env = _env(tmp_path, XDG_DATA_HOME=str(tmp_path / "xdg"))
    proc = _run(["--install-launcher"], env)
    assert proc.returncode == 0, proc.stderr
    entry = _expected_launcher(tmp_path, BRAND["product_name"], standalone_app.brand_slug())
    assert proc.stdout.strip() == f"Installed {entry}"
    if entry.suffix == ".desktop":
        fields = _desktop_fields(entry)
        assert fields["Exec"] == f'env KISS_HOME="{env["KISS_HOME"]}" "{_KISS_APP.resolve()}"'
        assert fields["Icon"] == str(standalone_app.ICON_FILE)
        assert Path(fields["Icon"]).is_file()
    else:
        script = (entry / "Contents" / "MacOS" / "launcher").read_text(encoding="utf-8")
        assert f"KISS_HOME={env['KISS_HOME']}\n" in script
    proc = _run(["--uninstall-launcher"], env)
    assert proc.stdout.strip() == f"Removed {entry}"
    assert not entry.exists()
    proc = _run(["--uninstall-launcher"], env)
    assert proc.stdout.strip() == "No launcher to remove."
    # A launcher that cannot be written is one line on stderr, like a failed removal.
    blocker = tmp_path / "blocker"
    blocker.write_text("")
    proc = _run(
        ["--install-launcher"],
        _env(tmp_path, HOME=str(blocker / "home"), XDG_DATA_HOME=str(blocker / "xdg")),
    )
    assert proc.returncode == 1
    assert "Could not install the launcher: " in proc.stderr
    assert "Traceback" not in proc.stderr


def _stub_file_managers(tmp_path: Path) -> tuple[Path, Path]:
    """Stub ``xdg-open`` and ``open`` in a bin directory; return it and their shared log."""
    log = tmp_path / "opener.log"
    bin_dir = tmp_path / "bin"
    _write_stub_browser(bin_dir / "xdg-open", log)
    _write_stub_browser(bin_dir / "open", log)
    return bin_dir, log


def test_reveal_launcher_shows_its_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The launcher's folder goes to ``xdg-open`` (Linux) or Finder selects the bundle (macOS)."""
    bin_dir, log = _stub_file_managers(tmp_path)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)  # the entry goes under home
    home = tmp_path / "home"
    # Nothing installed yet: nothing to show, nothing opened.
    assert standalone_app.reveal_launcher(BRAND, home=home, system="Linux") is None
    assert standalone_app.reveal_launcher(BRAND, home=home, system="Darwin") is None
    assert standalone_app.reveal_launcher(BRAND, home=home, system="Windows") is None
    assert standalone_app.launcher_path(BRAND, home=home, system="FreeBSD") is None
    assert standalone_app.reveal_launcher(BRAND, home=home, system="FreeBSD") is None
    assert not log.exists()

    entry = standalone_app.install_launcher(
        BRAND, tmp_path / "i.png", tmp_path / "kiss-app", home=home, system="Linux"
    )
    assert entry is not None and entry.is_relative_to(home)
    assert entry == standalone_app.launcher_path(BRAND, home=home, system="Linux")
    assert standalone_app.reveal_launcher(BRAND, home=home, system="Linux") == entry
    assert _stub_calls(log) == [str(entry.parent)]

    log.unlink()
    bundle = home / "Applications" / f"{BRAND['product_name']}.app"
    bundle.mkdir(parents=True)
    assert standalone_app.reveal_launcher(BRAND, home=home, system="Darwin") == bundle
    assert _stub_calls(log) == ["-R", str(bundle)]

    # An opener that fails at once (no desktop to open a window on) is
    # no reveal either.
    log.unlink()
    _write_stub_browser(tmp_path / "broken" / "xdg-open", log, exit_code=4)
    monkeypatch.setenv("PATH", str(tmp_path / "broken"))
    assert standalone_app.reveal_launcher(BRAND, home=home, system="Linux") is None
    assert _stub_calls(log) == [str(entry.parent)]

    # Linux without xdg-open: nothing to open it with.
    log.unlink()
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert standalone_app.reveal_launcher(BRAND, home=home, system="Linux") is None
    assert not log.exists()

    # Nor is an opener that cannot be executed one: xdg-open's interpreter
    # is gone, and this PATH has no ``open`` at all.
    unrunnable = _write_unrunnable(tmp_path / "unrunnable" / "xdg-open")
    monkeypatch.setenv("PATH", str(unrunnable.parent))
    assert standalone_app.reveal_launcher(BRAND, home=home, system="Linux") is None
    assert standalone_app.reveal_launcher(BRAND, home=home, system="Darwin") is None


def test_reveal_launcher_command_line(tmp_path: Path) -> None:
    """``--reveal-launcher`` fails before the launcher exists and shows it after."""
    bin_dir, log = _stub_file_managers(tmp_path)
    env = _env(
        tmp_path, XDG_DATA_HOME=str(tmp_path / "xdg"), PATH=f"{bin_dir}:{os.environ['PATH']}"
    )
    proc = _run(["--reveal-launcher"], env)
    assert proc.returncode == 1
    assert proc.stderr.strip() == "No launcher to show: none installed, or no file manager opened."
    assert not log.exists()

    assert _run(["--install-launcher"], env).returncode == 0
    entry = _expected_launcher(tmp_path, BRAND["product_name"], standalone_app.brand_slug())
    proc = _run(["--reveal-launcher"], env)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == f"Showing {entry.name} in {entry.parent}"
    if entry.suffix == ".desktop":
        assert _stub_calls(log) == [str(entry.parent)]
    else:
        assert _stub_calls(log) == ["-R", str(entry)]


# --- a branded install ------------------------------------------------------


@pytest.fixture(scope="module")
def branded_src(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The ``src`` directory of a Seamless Loop-branded copy of the package."""
    return make_branded_package(tmp_path_factory.mktemp("branded"))


def _run_branded(
    branded_src: Path, args: list[str], env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    env = dict(env, PYTHONPATH=str(branded_src))
    return subprocess.run(
        [sys.executable, "-m", "kiss.server.standalone_app", *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def test_branded_app_uses_the_brand_home_and_window_class(
    branded_src: Path, tmp_path: Path
) -> None:
    """A Seamless Loop install keeps its profile under ``~/.s10s`` and uses its own class."""
    stub = _write_stub_browser(tmp_path / "bin" / "chrome", tmp_path / "log")
    env = _env(tmp_path, KISS_APP_BROWSER=str(stub))
    del env["KISS_HOME"]  # the brand's own default home decides
    proc = _run_branded(branded_src, ["--print-command", "--url", _LOOPBACK], env)
    assert proc.returncode == 0, proc.stderr
    assert shlex.split(proc.stdout) == [
        str(stub),
        _app_flag(_LOOPBACK, "Seamless Loop"),
        f"--user-data-dir={tmp_path / 'home' / '.s10s' / 'webapp-profile'}",
        "--profile-directory=seamless-loop",
        "--class=seamless-loop",
        "--no-first-run",
        "--no-default-browser-check",
        "--password-store=basic",
        "--use-mock-keychain",
        *_PLATFORM_FLAGS,
    ]
    proc = _run_branded(branded_src, ["--wait", "0"], env)
    assert proc.returncode == 1
    assert "Seamless Loop is not running" in proc.stderr
    assert str(tmp_path / "home" / ".s10s" / "remote-url.json") in proc.stderr
    assert "Seamless Loop webapp" in _run_branded(branded_src, ["--help"], env).stdout


def test_branded_launcher_names_and_icon(branded_src: Path, tmp_path: Path) -> None:
    """The launcher of a branded install is Seamless Loop's, for its home, with its icon."""
    env = _env(tmp_path, XDG_DATA_HOME=str(tmp_path / "xdg"))
    del env["KISS_HOME"]  # the brand's own default home decides
    proc = _run_branded(branded_src, ["--install-launcher"], env)
    assert proc.returncode == 0, proc.stderr
    entry = _expected_launcher(tmp_path, "Seamless Loop", "seamless-loop")
    assert proc.stdout.strip() == f"Installed {entry}"
    brand_home = tmp_path / "home" / ".s10s"
    brand_icon = branded_src / "kiss" / "webapp" / "media" / "kiss-icon.png"
    if entry.suffix == ".desktop":
        fields = _desktop_fields(entry)
        assert fields["Name"] == "Seamless Loop"
        assert fields["Comment"] == SEAMLESS_LOOP["tagline"]
        # The brand's own profile name keeps its windows apart from stock's.
        assert fields["StartupWMClass"] == "chrome-127.0.0.1__-seamless-loop"
        assert fields["Exec"].startswith(f'env KISS_HOME="{brand_home}" ')
        assert Path(fields["Icon"]) == brand_icon
    else:
        script = (entry / "Contents" / "MacOS" / "launcher").read_text(encoding="utf-8")
        assert f"KISS_HOME={brand_home}\n" in script
    assert brand_icon.read_bytes() == BRAND_ICON_PNG
    assert brand_icon.read_bytes() != standalone_app.ICON_FILE.read_bytes()
    # The stock launcher is untouched by the brand's.
    assert not _expected_launcher(
        tmp_path, BRAND["product_name"], standalone_app.brand_slug()
    ).exists()
    assert (
        _run_branded(branded_src, ["--uninstall-launcher"], env).stdout.strip()
        == f"Removed {entry}"
    )


# --- the command line, in process -------------------------------------------
#
# The same paths the subprocess tests take, run in this interpreter so
# coverage sees them.  Not reachable here without test doubles, hence
# untested: an interpreter that cannot be started for the Playwright
# lookup (``playwright_chromium`` returning None from its OSError branch),
# the ``.icns`` conversion (needs macOS' ``sips`` and ``iconutil``) and the
# ``--foreground`` exec, which would replace this interpreter (the
# subprocess test above covers it).


@pytest.mark.skipif(platform.system() != "Linux", reason="checks the Linux .desktop launcher")
def test_main_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``main()`` end to end: print, no daemon, launch, launcher install/remove, no browser."""
    log, udd_log = tmp_path / "browser.log", tmp_path / "udd.log"
    stub = _write_stub_browser(tmp_path / "bin" / "chrome", log)
    _write_stub_browser(tmp_path / "bin" / "update-desktop-database", udd_log)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "kiss-home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("KISS_APP_BROWSER", str(stub))

    assert standalone_app.main(["--print-command", "--url", _LOOPBACK]) == 0
    assert capsys.readouterr().out.split()[:2] == [str(stub), f"--app={_LOOPBACK}"]

    assert standalone_app.main(["--wait", "0"]) == 1
    assert f"{BRAND['product_name']} is not running" in capsys.readouterr().err

    url_file = tmp_path / "kiss-home" / "remote-url.json"
    url_file.parent.mkdir()
    httpd, url = _site()
    url_file.write_text(json.dumps({"loopback": url}))
    try:
        assert standalone_app.main([]) == 0
    finally:
        httpd.shutdown()
    assert _stub_calls(log)[:2] == [
        f"--app={url}",
        f"--user-data-dir={tmp_path / 'kiss-home' / 'webapp-profile'}",
    ]

    assert standalone_app.main(["--install-launcher"]) == 0
    entry = tmp_path / "xdg" / "applications" / f"{standalone_app.brand_slug()}.desktop"
    assert capsys.readouterr().out.strip() == f"Installed {entry}"
    assert _stub_calls(udd_log) == [str(entry.parent)]
    if os.geteuid():  # root unlinks from a read-only directory too
        entry.parent.chmod(0o500)
        try:
            assert standalone_app.main(["--uninstall-launcher"]) == 1
        finally:
            entry.parent.chmod(0o700)
        assert "Could not remove the launcher" in capsys.readouterr().err
    assert standalone_app.main(["--uninstall-launcher"]) == 0
    assert capsys.readouterr().out.strip() == f"Removed {entry}"
    assert standalone_app.main(["--uninstall-launcher"]) == 0
    assert capsys.readouterr().out.strip() == "No launcher to remove."

    monkeypatch.setenv("KISS_APP_BROWSER", "no-such-browser-xyz")
    assert standalone_app.find_browser() is None
    assert standalone_app.main(["--print-command", "--url", _LOOPBACK]) == 1
    assert "No Chromium-family browser found" in capsys.readouterr().err


# --- The window's icon: Wayland app id and the macOS clone bundle ------------


@pytest.mark.parametrize(
    ("browser", "url", "expected"),
    [
        ("/usr/bin/google-chrome", "http://127.0.0.1:8787", "chrome-127.0.0.1__-kiss-sorcar"),
        ("/usr/bin/chromium", "http://127.0.0.1/", "chrome-127.0.0.1__-kiss-sorcar"),
        ("/opt/pw/chrome-linux/chrome", "http://localhost:1/", "chrome-localhost__-kiss-sorcar"),
        ("/usr/bin/brave-browser", "http://127.0.0.1:8787/", "brave-127.0.0.1__-kiss-sorcar"),
        ("/usr/bin/microsoft-edge", "http://127.0.0.1:8787/", "msedge-127.0.0.1__-kiss-sorcar"),
        ("/usr/bin/chrome", "http://127.0.0.1:1/a/b?x=1", "chrome-127.0.0.1__a_b-kiss-sorcar"),
    ],
)
def test_wayland_app_id_follows_chromium(browser: str, url: str, expected: str) -> None:
    """``<executable>-<host>_<path>-<profile>`` with path separators as ``_``."""
    assert standalone_app.wayland_app_id(Path(browser), "kiss-sorcar", url) == expected
    # The port is not part of the id; the profile (brand slug) is.
    assert standalone_app.wayland_app_id(Path(browser), "kiss-sorcar") == (
        standalone_app.wayland_app_id(Path(browser), "kiss-sorcar", "http://127.0.0.1:65000/")
    )
    assert standalone_app.wayland_app_id(Path(browser), "seamless-loop", url) == expected.replace(
        "-kiss-sorcar", "-seamless-loop"
    )


def test_linux_launcher_names_the_window_of_the_browser_it_finds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``StartupWMClass`` is the Wayland id for the browser the launcher will run."""
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    brave = _write_stub_browser(tmp_path / "bin" / "brave-browser", tmp_path / "log")
    monkeypatch.setenv("KISS_APP_BROWSER", str(brave))
    entry = standalone_app.install_launcher(
        BRAND, tmp_path / "icon.png", tmp_path / "kiss-app", home=tmp_path, system="Linux"
    )
    assert entry is not None
    assert _desktop_fields(entry)["StartupWMClass"] == "brave-127.0.0.1__-kiss-sorcar"
    # The entry's file name is the X11 class kiss-app passes.
    assert entry.stem == standalone_app.brand_slug()
    # Without any browser the entry still assumes Chrome's prefix.
    monkeypatch.setenv("KISS_APP_BROWSER", "no-such-browser-xyz")
    entry = standalone_app.install_launcher(
        BRAND, tmp_path / "icon.png", tmp_path / "kiss-app", home=tmp_path, system="Linux"
    )
    assert entry is not None
    assert _desktop_fields(entry)["StartupWMClass"] == "chrome-127.0.0.1__-kiss-sorcar"


_BROWSER_PLIST: dict[str, Any] = {
    "CFBundleName": "Chromium",
    "CFBundleDisplayName": "Chromium",
    "CFBundleIdentifier": "org.chromium.Chromium",
    "CFBundleExecutable": "Chromium",
    "CFBundleIconFile": "app.icns",
    "CFBundleIconName": "AppIcon",
    "CFBundleShortVersionString": "140.0.7339.16",
    "CFBundleVersion": "7339.16",
    "CFBundlePackageType": "APPL",
    "LSMinimumSystemVersion": "11.0",
    "NSHighResolutionCapable": True,
    "NSSupportsAutomaticGraphicsSwitching": True,
    "NSMicrophoneUsageDescription": "Chromium needs the microphone for sites that ask.",
    "NSCameraUsageDescription": "Chromium needs the camera for sites that ask.",
    "CFBundleURLTypes": [{"CFBundleURLSchemes": ["http", "https"]}],
    "CFBundleDocumentTypes": [{"CFBundleTypeExtensions": ["html"]}],
    "UTExportedTypeDeclarations": [{"UTTypeIdentifier": "org.chromium.extension"}],
    "NSUserActivityTypes": ["NSUserActivityTypeBrowsingWeb"],
    "NSServices": [{"NSMenuItem": {"default": "Search"}}],
    "ASWebAuthenticationSessionWebBrowserSupportCapabilities": {"IsSupported": True},
    "NSAppleScriptEnabled": True,
    "OSAScriptingDefinition": "scripting.sdef",
    "LSHasLocalizedDisplayName": "1",
    "LSEnvironment": {"MallocNanoZone": "0"},
    "NSPrincipalClass": "BrowserCrApplication",
    "KSProductID": "org.chromium.Chromium",
    "KSUpdateURL": "https://example.invalid/update",
}


def _fake_browser_app(root: Path, name: str = "Chromium", version: str = "140.0.7339.16") -> Path:
    """A ``.app`` bundle shaped like Chromium's; returns its main executable.

    The framework directory holds a file (``Resources/chrome.pak``) and
    a relative symlink (``Versions/Current``), as Chromium's does, so a
    clone of it can be checked for both.
    """
    contents = root / f"{name}.app" / "Contents"
    (contents / "MacOS").mkdir(parents=True)
    framework = contents / "Frameworks" / f"{name} Framework.framework"
    (framework / "Versions" / version / "Resources").mkdir(parents=True)
    (framework / "Versions" / version / "Resources" / "chrome.pak").write_bytes(b"pak")
    (framework / "Versions" / "Current").symlink_to(version)
    with (contents / "Info.plist").open("wb") as f:
        plistlib.dump({**_BROWSER_PLIST, "CFBundleShortVersionString": version}, f)
    return _write_stub_browser(contents / "MacOS" / name, root / "browser.log")


def _bundle_plist(bundle: Path) -> dict[str, Any]:
    with (bundle / "Contents" / "Info.plist").open("rb") as f:
        return dict(plistlib.load(f))


def _signed_identifier(exe: Path) -> str | None:
    """The code-signing identifier of *exe* on macOS; None elsewhere (no ``codesign``)."""
    if platform.system() != "Darwin":
        return None
    out = subprocess.run(
        ["codesign", "-dv", str(exe)], capture_output=True, text=True, timeout=60
    ).stderr
    for line in out.splitlines():
        if line.startswith("Identifier="):
            return line.removeprefix("Identifier=")
    return None


def test_macos_bundle_is_a_clone_of_the_browser(tmp_path: Path) -> None:
    """The brand bundle runs the browser's binary under the brand's identity.

    Its executable and Frameworks are real copies of the browser's
    (symlinks would put the framework outside the bundle path that
    Chromium's sandbox lets its helpers read), the copied binary is
    re-signed as the brand on macOS, and its Info.plist is the
    browser's minus the handler registrations and updater keys, renamed
    after the brand.
    """
    browser = _fake_browser_app(tmp_path / "apps")
    icon, exe, state = tmp_path / "icon.png", tmp_path / "kiss-app", tmp_path / "state"
    icon.write_bytes(BRAND_ICON_PNG)
    bundle = standalone_app.install_launcher(
        SEAMLESS_LOOP, icon, exe, home=tmp_path, system="Darwin", state_dir=state, browser=browser
    )
    assert bundle == tmp_path / "Applications" / "Seamless Loop.app"
    assert bundle is not None
    exe_copy = bundle / "Contents" / "MacOS" / "Chromium"
    frameworks = bundle / "Contents" / "Frameworks"
    assert exe_copy.is_file() and not exe_copy.is_symlink()
    assert os.access(exe_copy, os.X_OK)
    assert exe_copy.read_bytes() == browser.read_bytes()
    assert frameworks.is_dir() and not frameworks.is_symlink()
    framework = frameworks / "Chromium Framework.framework"
    pak = framework / "Versions" / "140.0.7339.16" / "Resources" / "chrome.pak"
    assert pak.read_bytes() == b"pak" and not pak.is_symlink()
    current = framework / "Versions" / "Current"
    assert current.is_symlink() and os.readlink(current) == "140.0.7339.16"
    if platform.system() == "Darwin":
        assert _signed_identifier(exe_copy) == "org.kiss-sorcar.seamless-loop"
    # The launcher script is still the bundle's executable.
    assert os.access(bundle / "Contents" / "MacOS" / "launcher", os.X_OK)

    info = _bundle_plist(bundle)
    assert info["CFBundleName"] == info["CFBundleDisplayName"] == "Seamless Loop"
    assert info["CFBundleIdentifier"] == "org.kiss-sorcar.seamless-loop"
    assert info["CFBundleExecutable"] == "launcher"
    assert info["LSUIElement"] is False
    # Carried over from the browser: what Chromium needs at run time.
    for key in (
        "CFBundleShortVersionString",
        "CFBundleVersion",
        "LSMinimumSystemVersion",
        "NSHighResolutionCapable",
        "NSSupportsAutomaticGraphicsSwitching",
        "NSMicrophoneUsageDescription",
        "NSCameraUsageDescription",
        "LSEnvironment",
        "NSPrincipalClass",
    ):
        assert info[key] == _BROWSER_PLIST[key], key
    # Dropped: handler registrations, the asset-catalog icon, Keystone.
    for key in standalone_app._MACOS_PLIST_DROPPED_KEYS + ("KSProductID", "KSUpdateURL"):
        assert key not in info, key
    has_tools = shutil.which("sips") and shutil.which("iconutil")
    assert ("CFBundleIconFile" in info) == bool(has_tools)
    if has_tools:
        assert info["CFBundleIconFile"] == "AppIcon"

    # The clone is current for that browser version, and only for it:
    # not for another version of it, another browser, or no bundle.
    assert standalone_app.macos_bundle_browser(bundle, browser) == exe_copy
    newer = _fake_browser_app(tmp_path / "newer", version="141.0.7400.1")
    assert standalone_app.macos_bundle_browser(bundle, newer) is None
    edge = _fake_browser_app(tmp_path / "edge", name="Microsoft Edge")
    assert standalone_app.macos_bundle_browser(bundle, edge) is None
    assert standalone_app.macos_bundle_browser(tmp_path / "none.app", browser) is None

    # Reinstalling for the same browser keeps the clone (a reinstall
    # must not pull the helpers out from under a running window) and
    # rewrites the launcher; a newer browser replaces it.
    marker = frameworks / "marker"
    marker.write_text("kept")
    launcher = bundle / "Contents" / "MacOS" / "launcher"
    launcher.write_text("stale")
    plist = bundle / "Contents" / "Info.plist"
    with launcher.open("rb") as held_launcher, plist.open("rb") as held_plist:
        assert standalone_app.install_launcher(
            SEAMLESS_LOOP, icon, exe, home=tmp_path, system="Darwin", state_dir=state,
            browser=browser,
        )
        # Both are replaced, not rewritten in place: a shell running the
        # launcher or Launch Services reading the plist meanwhile keeps
        # the complete old file, never a cut-short one.
        assert held_launcher.read() == b"stale"
        assert os.fstat(held_plist.fileno()).st_ino != plist.stat().st_ino
    assert marker.read_text() == "kept"
    assert "--foreground" in launcher.read_text() and os.access(launcher, os.X_OK)
    assert set((bundle / "Contents" / "MacOS").iterdir()) == {exe_copy, launcher}
    assert _bundle_plist(bundle) == info
    assert standalone_app.install_launcher(
        SEAMLESS_LOOP, icon, exe, home=tmp_path, system="Darwin", state_dir=state, browser=newer
    )
    assert not marker.exists()
    assert exe_copy.read_bytes() == newer.read_bytes()
    assert _bundle_plist(bundle)["CFBundleShortVersionString"] == "141.0.7400.1"
    assert standalone_app.macos_bundle_browser(bundle, newer) == exe_copy
    assert standalone_app.macos_bundle_browser(bundle, browser) is None


def test_macos_stale_clone_in_use_is_left_alone(tmp_path: Path) -> None:
    """A stale clone a window still runs from is kept until a later launch.

    Replacing it would delete the executables the running browser
    starts its helpers from; the launch falls back to the browser
    itself, which hands the URL to the running instance.
    """
    browser = _fake_browser_app(tmp_path / "apps")
    icon, exe = tmp_path / "icon.png", tmp_path / "kiss-app"
    icon.write_bytes(BRAND_ICON_PNG)
    bundle = standalone_app.install_launcher(
        BRAND, icon, exe, home=tmp_path, system="Darwin", browser=browser
    )
    assert bundle is not None
    exe_copy = bundle / "Contents" / "MacOS" / "Chromium"
    assert not standalone_app.macos_bundle_in_use(bundle)
    # A "window": the clone's own executable, kept running until the test
    # closes its stdin (or ends).
    write_sh_stub(exe_copy, "read _\n")
    window = popen_process_group(
        [str(exe_copy), "--app=http://127.0.0.1:1/"], stdin=subprocess.PIPE
    )
    try:
        # Popen returns once the child has exec'd, but the kernel publishes
        # the new command line a moment later; `ps` can still miss it.
        assert wait_for(lambda: standalone_app.macos_bundle_in_use(bundle) is True)
        newer = _fake_browser_app(tmp_path / "newer", version="141.0.7400.1")
        launcher_before = (bundle / "Contents" / "MacOS" / "launcher").read_text()
        assert standalone_app.macos_launch_browser(newer, home=tmp_path) == newer
        assert (bundle / "Contents" / "MacOS" / "launcher").read_text() == launcher_before
        assert _bundle_plist(bundle)["CFBundleShortVersionString"] == "140.0.7339.16"
        assert exe_copy.exists()
        # Nor is it replaced by the plain bundle: a browser whose plist
        # cannot be read, or a bare binary, waits as well.
        unreadable = _fake_browser_app(tmp_path / "unreadable")
        (tmp_path / "unreadable" / "Chromium.app" / "Contents" / "Info.plist").unlink()
        bare = _write_stub_browser(tmp_path / "bin" / "chrome", tmp_path / "log")
        for browser in (unreadable, bare):
            assert (
                standalone_app.write_macos_launcher(
                    tmp_path / "Applications", BRAND, icon, exe, tmp_path / "state", browser
                )
                is None
            )
            assert exe_copy.exists() and (bundle / "Contents" / "Frameworks").is_dir()
    finally:
        kill_process_tree(window)
        window.communicate(timeout=30)
    assert not standalone_app.macos_bundle_in_use(bundle)
    assert standalone_app.macos_launch_browser(newer, home=tmp_path) == exe_copy
    assert _bundle_plist(bundle)["CFBundleShortVersionString"] == "141.0.7400.1"


def test_macos_app_page_opens_the_webapp_as_a_popup_of_its_origin() -> None:
    """The macOS ``--app`` page is ``media/appWindow.html`` on the webapp's origin.

    Its query names the webapp URL and the brand (the page's title);
    the command line lets that page open its popup without a click.
    """
    title = urllib.parse.quote_plus(BRAND["product_name"])
    assert standalone_app.app_window_url(_LOOPBACK) == (
        f"{_LOOPBACK}/media/appWindow.html?url=http%3A%2F%2F127.0.0.1%3A8787&title={title}"
    )
    assert standalone_app.app_window_url("https://t.trycloudflare.com/", SEAMLESS_LOOP) == (
        "https://t.trycloudflare.com/media/appWindow.html"
        "?url=https%3A%2F%2Ft.trycloudflare.com%2F&title=Seamless+Loop"
    )
    command = standalone_app.app_command(Path("chrome"), _LOOPBACK, Path("p"), "s", popups=True)
    assert command[-1] == "--disable-popup-blocking"
    assert "--disable-popup-blocking" not in standalone_app.app_command(
        Path("chrome"), _LOOPBACK, Path("p"), "s"
    )


@pytest.mark.skipif(not _MACOS, reason="`open -a` is macOS' Launch Services")
def test_macos_activate_running_needs_a_window_open_can_reach(tmp_path: Path) -> None:
    """A bundle ``open`` cannot launch: False.

    (The real-browser test above covers the window being brought to
    the front.)
    """
    bundle = tmp_path / "Applications" / f"{BRAND['product_name']}.app"
    # A "window" running from what is not an application bundle (no
    # Info.plist, no launcher): ``open -a`` refuses it.
    exe = bundle / "Contents" / "MacOS" / "Chromium"
    exe.parent.mkdir(parents=True)
    write_sh_stub(exe, "read _\n")  # runs until the test closes its stdin
    window = popen_process_group([str(exe), "--app=http://127.0.0.1:1/"], stdin=subprocess.PIPE)
    try:
        assert wait_for(lambda: standalone_app.macos_bundle_in_use(bundle) is True)
        assert not standalone_app.macos_activate_running(bundle)
    finally:
        kill_process_tree(window)
        window.communicate(timeout=30)


def test_macos_clone_failure_leaves_the_launcher_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A browser bundle without Frameworks cannot be cloned: the plain bundle, no leftovers."""
    browser = _fake_browser_app(tmp_path / "apps")
    shutil.rmtree(tmp_path / "apps" / "Chromium.app" / "Contents" / "Frameworks")
    icon, exe = tmp_path / "icon.png", tmp_path / "kiss-app"
    icon.write_bytes(BRAND_ICON_PNG)
    bundle = standalone_app.install_launcher(
        BRAND, icon, exe, home=tmp_path, system="Darwin", browser=browser
    )
    assert bundle is not None
    assert [p.name for p in (bundle / "Contents" / "MacOS").iterdir()] == ["launcher"]
    assert not (bundle / "Contents" / "Frameworks").exists()
    assert "NSMicrophoneUsageDescription" not in _bundle_plist(bundle)
    err = capsys.readouterr().err
    assert "Could not clone" in err and "cp -R" in err
    assert standalone_app.macos_launch_browser(browser, home=tmp_path) == browser


@pytest.mark.skipif(platform.system() != "Darwin", reason="codesign and xattr are macOS tools")
def test_macos_clone_of_a_browser_with_finder_info_is_signed(tmp_path: Path) -> None:
    """A browser binary carrying Finder information still gets a signed clone.

    A Chrome downloaded with Safari is a Mach-O binary with a non-empty
    ``com.apple.FinderInfo`` (these bytes are that Chrome's), and
    codesign refuses such a file ("resource fork, Finder information,
    or similar detritus not allowed"); the brand bundle was then the
    launcher alone and the real-browser tests failed on that Mac.
    """
    browser = _fake_browser_app(tmp_path / "apps")
    shutil.copyfile("/usr/bin/true", browser)
    finder_info = "00" * 10 + "FF" * 4 + "00" * 18
    subprocess.run(
        ["xattr", "-wx", "com.apple.FinderInfo", finder_info, str(browser)], check=True, timeout=60
    )
    icon, exe = tmp_path / "icon.png", tmp_path / "kiss-app"
    icon.write_bytes(BRAND_ICON_PNG)
    bundle = standalone_app.install_launcher(
        SEAMLESS_LOOP, icon, exe, home=tmp_path, system="Darwin", browser=browser
    )
    assert bundle is not None
    exe_copy = bundle / "Contents" / "MacOS" / "Chromium"
    assert standalone_app.macos_bundle_browser(bundle, browser) == exe_copy
    assert _signed_identifier(exe_copy) == "org.kiss-sorcar.seamless-loop"


def test_macos_bundle_without_a_browser_bundle_is_the_launcher_alone(tmp_path: Path) -> None:
    """A bare binary (or no browser) gives the plain wrapper bundle of before."""
    bare = _write_stub_browser(tmp_path / "bin" / "chrome", tmp_path / "log")
    icon, exe = tmp_path / "icon.png", tmp_path / "kiss-app"
    icon.write_bytes(BRAND_ICON_PNG)
    has_tools = bool(shutil.which("sips") and shutil.which("iconutil"))
    bundle = standalone_app.macos_bundle_path(tmp_path)
    for browser in (bare, None):
        # (write_macos_launcher directly: install_launcher would look
        # the host's browsers up in place of None)
        assert standalone_app.write_macos_launcher(
            tmp_path / "Applications", BRAND, icon, exe, tmp_path / "state", browser
        ) is None, "a plain bundle has no clone"
        assert not (bundle / "Contents" / "Frameworks").exists()
        assert [p.name for p in (bundle / "Contents" / "MacOS").iterdir()] == ["launcher"]
        info = _bundle_plist(bundle)
        assert info["CFBundleName"] == BRAND["product_name"]
        assert "NSMicrophoneUsageDescription" not in info
        # The plain bundle still names its icon (Finder, the applications
        # menu) wherever the icon could be converted.
        assert info.get("CFBundleIconFile") == ("AppIcon" if has_tools else None)
        assert (bundle / "Contents" / "Resources" / "AppIcon.icns").is_file() == has_tools
        assert standalone_app.macos_bundle_browser(bundle, bare) is None
    # A bundle whose Info.plist cannot be read is treated like a bare binary.
    broken = _fake_browser_app(tmp_path / "broken")
    (tmp_path / "broken" / "Chromium.app" / "Contents" / "Info.plist").write_bytes(b"not a plist")
    assert standalone_app.write_macos_launcher(
        tmp_path / "Applications", BRAND, icon, exe, tmp_path / "state", broken
    ) is None
    assert not (bundle / "Contents" / "Frameworks").exists()
    assert standalone_app.macos_browser_bundle(broken) is not None
    assert standalone_app.macos_browser_bundle(bare) is None


def test_macos_launch_goes_through_the_bundle_and_repairs_a_stale_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``kiss-app`` starts the browser by the bundle's copy, rebuilding it when stale."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "kiss-home"))
    browser = _fake_browser_app(tmp_path / "apps")
    monkeypatch.setenv("KISS_APP_BROWSER", str(browser))
    bundle = tmp_path / "Applications" / f"{BRAND['product_name']}.app"
    exe_copy = bundle / "Contents" / "MacOS" / "Chromium"
    # No bundle yet: launching builds it and uses the copy.
    assert standalone_app.macos_launch_browser(browser, home=tmp_path) == exe_copy
    assert exe_copy.is_file() and _bundle_plist(bundle)["CFBundleName"] == BRAND["product_name"]
    # The same browser version at another path (Playwright re-downloaded
    # the same revision) keeps the clone; a new revision rebuilds it.
    moved = _fake_browser_app(tmp_path / "apps-moved")
    shutil.rmtree(tmp_path / "apps")
    assert standalone_app.macos_launch_browser(moved, home=tmp_path) == exe_copy
    assert _bundle_plist(bundle)["CFBundleShortVersionString"] == "140.0.7339.16"
    newer = _fake_browser_app(tmp_path / "apps2", version="141.0.7400.1")
    assert standalone_app.macos_launch_browser(newer, home=tmp_path) == exe_copy
    assert _bundle_plist(bundle)["CFBundleShortVersionString"] == "141.0.7400.1"
    # A clone whose plist was cut short (an interrupted write), holds a
    # value that is none or is no dictionary is stale too, and rebuilt
    # rather than tripping over.
    for damaged in (
        b'<?xml version="1.0"?><plist><dict>',
        b"<plist><dict><key>CFBundleVersion</key><integer>one</integer></dict></plist>",
        b"<plist><dict><key>CFBundleVersion</key></dict></plist>",
        b"<plist><dict><key>Built</key><date>yesterday</date></dict></plist>",
        b"<plist><array><string>141.0.7400.1</string></array></plist>",
    ):
        (bundle / "Contents" / "Info.plist").write_bytes(damaged)
        assert standalone_app.macos_bundle_browser(bundle, newer) is None, damaged
        assert standalone_app.macos_launch_browser(newer, home=tmp_path) == exe_copy
        assert _bundle_plist(bundle)["CFBundleShortVersionString"] == "141.0.7400.1"
    # A bare binary is launched directly.
    bare = _write_stub_browser(tmp_path / "bin" / "chrome", tmp_path / "log")
    assert standalone_app.macos_launch_browser(bare, home=tmp_path) == bare
    # The launched command really runs the browser through the copy
    # (the stub behind it logs its arguments).
    log = tmp_path / "apps2" / "browser.log"
    command = standalone_app.app_command(exe_copy, _LOOPBACK, tmp_path / "profile", "kiss-sorcar")
    assert standalone_app.launch(command, tmp_path / "launch.log", foreground=False)
    assert _stub_calls(log)[0] == f"--app={_LOOPBACK}"


@posix_only("directory permissions")
def test_macos_launch_falls_back_to_the_browser_when_the_bundle_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unwritable ``~/Applications`` costs the icon, not the window."""
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    monkeypatch.setenv("KISS_HOME", str(tmp_path / "kiss-home"))
    browser = _fake_browser_app(tmp_path / "apps")
    apps = tmp_path / "Applications"
    apps.mkdir()
    apps.chmod(0o555)
    try:
        assert standalone_app.macos_launch_browser(browser, home=tmp_path) == browser
    finally:
        apps.chmod(0o755)
    assert not any(apps.iterdir())
    err = capsys.readouterr().err
    assert "Could not write" in err and "Permission denied" in err
