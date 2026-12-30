# Author: Koushik Sen (ksen@berkeley.edu)
"""The tiles of KISS Office in the Apps tab on the real page of a live daemon.

Documents, Presentations and Spreadsheets each open an untitled file in a
new tab, which is no file of the Drive until its user changes it. Drive
shows the files. The Office switcher navigates between apps
without creating files, and the Meetings entry opens the page's own app.
A document of the workspace opens in KISS Office from the Explorer (a
click, or the row's menu for a text), and a file dragged from the
Explorer onto the Drive is stored there: the page hands the file to the
frame over the files bridge (``kiss-office-files``).
Without a tunnel sign-in, the daemon reports an error and no tab opens.
An office served under the page's own origin is not framed.
The signed-in tests run a real ``kiss-relay`` and ``kiss-office``. They need
the two binaries (``OFFICE_BIN_DIR``: a directory holding ``kiss-relay``
and ``kiss-office``, as the tests of ``singularity/office`` take it) and
are skipped without them.  The daemon asks the office for one connection
at a time and for eight in all: an office that does not answer shows it.
The office also serves KISS Connect, where a user signs the connectors
in: its token endpoint is one a sign-in may renew at, and a release,
which has no KISS Connect, says so to the commands of its tab; it has
no sync with Google either (``googleSync``), and says so too.
The tests that press a tile need the whole product's: a release has
one in its place that asks the daemon for nothing
(``test_released_page.py``).  Nothing is mocked.

One branch is not reached: the daemon's thread for an ``officeOpen`` that
cannot start (``RuntimeError`` when the process is out of threads), which
gives the connection its place back.  Only a process that is really out of
threads takes it, and then the test's own threads would not start either.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import functools
import http.server
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit

import psutil
import pytest
from playwright.sync_api import expect
from websockets.asyncio.client import ClientConnection, connect

from kiss.agents.third_party_agents.muse_auth._common import valid_token_endpoint
from kiss.core import singularity
from kiss.core.config import machine_home
from kiss.core.file_lock import lock_exclusive
from kiss.core.utils import atomic_write_text
from kiss.server.office import OfficeError, _pin, is_connect_token_endpoint, pins_path
from kiss.tests.conftest import find_free_port, wait_for
from kiss.tests.server.conftest import no_verify_ssl
from kiss.tests.server.pause import Pause
from kiss.tests.server.test_explorer_scm_commands import (
    ExplorerHarness,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.server.test_office_convert import (  # noqa: F401  (two fixtures)
    legacy,
    soffice,
)
from kiss.tests.webapp.test_remote_terminal_tab import (
    _open_page,
    browser,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_workspace_sections import _show_view

BIN = os.environ.get("OFFICE_BIN_DIR", "")
# On the tests that press a tile of the office: it is the working one.
the_tile_opens_the_office = pytest.mark.skipif(
    not singularity.installed(), reason="the office tiles of a release ask the daemon for nothing",
)
WEB = Path(__file__).resolve().parents[4] / "singularity" / "office" / "web"
# Real documents, as the tests of the office read them.
DOCX = WEB.parent / "tests" / "fixtures" / "docx"
USER = "ada@example.com"
SANDBOX = (
    "allow-scripts allow-same-origin allow-downloads allow-popups allow-forms allow-modals "
    "allow-presentation"
)
ALLOW = "clipboard-write; fullscreen; camera; microphone; screen-wake-lock"
COPY = "navigator.clipboard.writeText('copied').then(() => 'written', (error) => error.message)"
OPEN = json.dumps({"type": "officeOpen", "theme": "dark", "app": "sheet", "request": "click-1"})
REFUSAL = ".kiss-notification[data-notification-id='office-open-error-doc']"
A_RELEASE_IS_ASKED = """
import json, threading
from kiss.core import singularity
from kiss.server.json_printer import JsonPrinter
from kiss.server.server import AgentServer


class Told(JsonPrinter):
    def __init__(self):
        super().__init__()
        self.events = []

    def broadcast(self, event):
        self.events.append(dict(event))
        super().broadcast(event)


assert not singularity.installed()
printer = Told()
server = AgentServer(printer=printer)
server._cmd_connect_open(
    {"type": "connectOpen", "connId": "page-1", "theme": "dark", "request": "click-1"},
)
server._cmd_connect_sync({"type": "connectSync", "connId": "page-2"})
server._cmd_google_sync({"type": "googleSync", "connId": "page-3", "app": "drive"})
server._cmd_google_sync_note(
    {"type": "googleSyncNote", "connId": "page-3", "app": "doc", "natives": {"file": "node"}})
for thread in threading.enumerate():
    if thread.name in ("connect", "google-sync"):
        thread.join(60)
told = [event for event in printer.events if event["type"].startswith(("connect", "google"))]
print(json.dumps(sorted(
    [event["type"], event["connId"], event["error"], event.get("request")] for event in told
)))
"""
"""What a daemon without the private package answers to the commands of the Connect tab and of
the sync with Google."""


def _relay_admin(data: Path, *command: str) -> str:
    """Run ``kiss-relay admin`` *command* on the tunnel server's *data*; what it prints."""
    return subprocess.run(
        [str(Path(BIN) / "kiss-relay"), "admin", "-data", str(data), *command],
        capture_output=True, text=True, check=True, timeout=60,
    ).stdout.strip()


def _end(proc: subprocess.Popen[bytes]) -> None:
    """Stop *proc* and reap it: killed when it has not ended ten seconds after it was asked."""
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _listens(proc: subprocess.Popen[bytes], ports: list[int]) -> bool:
    """Whether *proc* itself listens on every one of *ports*."""
    try:
        held = psutil.Process(proc.pid).net_connections("tcp")
    except (psutil.NoSuchProcess, psutil.AccessDenied):  # ended; denied while not waited for
        return False
    mine = {one.laddr.port for one in held if one.status == psutil.CONN_LISTEN}
    return set(ports) <= mine


def _wait_for_office(url: str, owned: list[tuple[subprocess.Popen[bytes], list[int]]]) -> bool:
    """Wait until the office answers at *url*; ``False`` as soon as a child ended.

    Each child of *owned* has to listen on its ports itself: a child that ended (one whose
    port was taken) or not bound yet is not stood in for by another listener.
    """
    deadline = time.monotonic() + 20
    while True:
        if any(proc.poll() is not None for proc, _ in owned):
            return False
        try:
            if all(_listens(proc, ports) for proc, ports in owned):
                urllib.request.urlopen(url + "/healthz", timeout=5).close()
                return True
        except OSError:
            pass
        assert time.monotonic() < deadline, "kiss-office did not start behind kiss-relay"
        time.sleep(0.05)


@pytest.fixture
def login() -> Iterator[Path]:
    """The file of this machine's sign-in to a tunnel server: absent before the test and after."""
    path = machine_home() / "relay" / "credentials.json"
    # The suite's own KISS home, never the user's: a real sign-in is not written over.
    assert os.environ.get("KISS_HOME") == str(machine_home()) and not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    yield path
    path.unlink(missing_ok=True)
    pins_path().unlink(missing_ok=True)


def _sign_in(login: Path, monkeypatch: pytest.MonkeyPatch, relay: str, token: str) -> None:
    """Save a sign-in of this machine to *relay* in *login*; its office is ``<relay>/office``."""
    login.write_text(json.dumps({"relay": relay, "name": "alpha", "email": USER, "token": token}))
    monkeypatch.setenv("KISS_RELAY_URL", relay)
    monkeypatch.delenv("KISS_RELAY_NAME", raising=False)
    monkeypatch.delenv("KISS_OFFICE_URL", raising=False)


@contextlib.contextmanager
def office_behind_relay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, login: Path, *more: str
) -> Iterator[str]:
    """Sign this machine in to a real relay that fronts a real office; the office's URL.

    *more* are further arguments of ``kiss-office``: ``--capture`` for an office whose
    pages may hear the microphone.
    """
    data = tmp_path / "relay"
    # The machine is its user's at the relay: the office opens on a machine's word for its
    # owner alone, and a machine that is added without one has none.
    token = _relay_admin(data, "add", "alpha", USER)
    env = {**os.environ, "CLOUDFLARE_DNS_API_TOKEN": "none", "CLOUDFLARE_DNS_ZONE_ID": "none"}
    for _attempt in range(3):  # a port taken by another process: the pair starts anew
        # Leased ports (find_free_port): no other test process is handed one meanwhile.
        api, sni, backend = find_free_port(), find_free_port(), find_free_port()
        url = f"http://127.0.0.1:{api}"
        relay_args = [
            "server", "-zone", "office.test", "-api-listen", f"127.0.0.1:{api}",
            "-sni-listen", f"127.0.0.1:{sni}", "-frps-vhost", "", "-data", str(data),
            "-allowed-users", str(data / "none"), "-office", f"http://127.0.0.1:{backend}",
        ]
        office_args = [
            "--listen", f"127.0.0.1:{backend}", "--relay", url,
            "--data", str(tmp_path / "office"), *more,
        ]
        commands = [
            ([str(Path(BIN) / "kiss-relay"), *relay_args], env, [api, sni]),
            ([str(Path(BIN) / "kiss-office"), *office_args, "--web", str(WEB)], None, [backend]),
        ]
        with contextlib.ExitStack() as running:  # each child started is ended, whatever fails
            owned = []
            for command, its_env, ports in commands:
                quiet = subprocess.DEVNULL
                proc = subprocess.Popen(command, env=its_env, stdout=quiet, stderr=quiet)
                running.callback(_end, proc)
                owned.append((proc, ports))
            if _wait_for_office(url + "/office", owned):
                _sign_in(login, monkeypatch, url, token)
                yield url + "/office"
                return
    raise AssertionError("kiss-relay or kiss-office ended at its start three times")


def hand_over(tmp_path: Path, login: Path, user: str) -> None:
    """The machine of ``office_behind_relay(tmp_path, ...)`` changes hands: sign it in as *user*.

    As after a new sign-in under the machine's name, the relay knows the machine as *user*'s
    and by a new token, which *login* names from then on; the token before is nobody's.
    """
    _relay_admin(tmp_path / "relay", "remove", "alpha")
    token = _relay_admin(tmp_path / "relay", "add", "alpha", user)
    saved = json.loads(login.read_text())
    login.write_text(json.dumps({**saved, "email": user, "token": token}))


@pytest.fixture
def office(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, login: Path) -> Iterator[str]:
    """Sign this machine in to a real relay that fronts a real office; the office's URL."""
    with office_behind_relay(tmp_path, monkeypatch, login) as url:
        yield url


def _saving_the_pins(held: dict[str, object]) -> bool:
    return held["target"] == pins_path()


def _locking_or_ended(worker: threading.Thread) -> bool:
    """Whether *worker* ended or waits in the file lock of the office keys."""
    frame = sys._current_frames().get(worker.ident or 0)
    while frame is not None and frame.f_code is not lock_exclusive.__code__:
        frame = frame.f_back
    return frame is not None or not worker.is_alive()


def test_keys_of_two_offices_saved_at_once_are_both_kept() -> None:
    """An office's key saved while another worker saves the key of another office is not lost."""
    assert os.environ.get("KISS_HOME") == str(machine_home()) and not pins_path().exists()
    pins = {f"https://{name}.example/office": name * 96 for name in "ab"}
    workers = [threading.Thread(target=_pin, args=pin) for pin in pins.items()]
    try:
        try:
            with Pause(atomic_write_text.__code__, _saving_the_pins) as first_save:
                workers[0].start()
                assert first_save.paused.wait(30)
                workers[1].start()
                # It waits for the first at the lock, or ends at once where nothing makes it wait.
                assert wait_for(functools.partial(_locking_or_ended, workers[1]))
        finally:  # the hold is released (Pause's exit) before the joins
            for worker in workers:
                if worker.ident is not None:
                    worker.join(30)
            assert not any(worker.is_alive() for worker in workers)
        assert json.loads(pins_path().read_text()) == pins
        # Keys that cannot be read are not replaced: the office is refused and the file kept.
        for unreadable in ("{", "[" * 100_000 + "]" * 100_000):  # the last: nested too deep
            pins_path().write_text(unreadable)
            with pytest.raises(OfficeError, match="cannot be read or saved; repair or delete"):
                _pin("https://c.example/office", "c" * 96)
            assert pins_path().read_text() == unreadable
    finally:  # whatever failed: the file is gone once no worker can write it any more
        if not any(worker.is_alive() for worker in workers):
            pins_path().unlink(missing_ok=True)


class _Healthy(http.server.BaseHTTPRequestHandler):
    """Answers every GET with 200, as any web server's health page does."""

    def do_GET(self) -> None:  # noqa: N802
        """Answer 200 with no body."""
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - http.server API
        """Log nothing."""


@pytest.mark.skipif(not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries")
def test_another_listener_on_the_port_of_the_office_does_not_stand_in_for_it(
    tmp_path: Path,
) -> None:
    """Another process's web server answers health on the port the office is started on: the
    office, whose port is taken, ends, and that answer is not taken for the office's."""
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Healthy) as other:
        threading.Thread(target=other.serve_forever, daemon=True).start()
        port = other.server_address[1]
        office = [
            str(Path(BIN) / "kiss-office"), "--listen", f"127.0.0.1:{port}",
            "--relay", "http://127.0.0.1:9", "--data", str(tmp_path), "--web", str(WEB),
        ]
        quiet = subprocess.DEVNULL
        proc = subprocess.Popen(office, stdout=quiet, stderr=quiet)
        try:
            assert _wait_for_office(f"http://127.0.0.1:{port}", [(proc, [port])]) is False
        finally:
            _end(proc)
            other.shutdown()


def test_the_kiss_connect_of_this_machines_office_is_a_token_endpoint(
    login: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sign-in made at the office's KISS Connect renews there, and at no address like it."""
    endpoint = "https://relay.example/office/connect/oauth/token"
    # A machine that is signed in to no tunnel server has no office.
    assert not is_connect_token_endpoint(endpoint)
    assert not valid_token_endpoint("github", endpoint)
    _sign_in(login, monkeypatch, "https://relay.example", "kr_none")
    for spelled in (endpoint, "HTTPS://RELAY.example:443/office/connect/oauth/token"):
        assert is_connect_token_endpoint(spelled)
        assert valid_token_endpoint("github", spelled) and valid_token_endpoint("gmail", spelled)
    for other in (
        "https://relay.example/office/oauth/token",
        "https://relay.example/connect/oauth/token",
        "https://elsewhere.example/office/connect/oauth/token",
        "http://relay.example/office/connect/oauth/token",
    ):
        assert not is_connect_token_endpoint(other)
        assert not valid_token_endpoint("github", other), other
    # The hosts a service pins are endpoints as before.
    assert valid_token_endpoint("msteams", "https://login.microsoftonline.com/t/x")
    # An office this machine is told of by its address is the one.
    monkeypatch.setenv("KISS_OFFICE_URL", "https://files.example/office")
    assert valid_token_endpoint("github", "https://files.example/office/connect/oauth/token")
    assert not valid_token_endpoint("github", endpoint)


def test_a_release_has_no_kiss_connect_and_says_so(tmp_path: Path) -> None:
    """Without the private package the commands of the Connect tab are answered with why not.

    So is a sync with Google; what a page notes of one is taken and answered with nothing.
    """
    env = {
        **os.environ, "KISS_SINGULARITY": "0", "KISS_HOME": str(tmp_path),
        "PYTHONPATH": str(Path(singularity.__file__).parents[2]),
    }
    done = subprocess.run(
        [sys.executable, "-c", A_RELEASE_IS_ASKED], env=env, capture_output=True, text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
    why = "This installation has no KISS Connect."
    assert json.loads(done.stdout.splitlines()[-1]) == [
        # The link echoes the click's token, for the page to open it in that click's chat.
        ["connectLink", "page-1", why, "click-1"], ["connectSynced", "page-2", why, None],
        ["googleSynced", "page-3", "This installation has no sync with Google.", None],
    ]


@the_tile_opens_the_office
def test_office_button_without_a_sign_in_says_why(browser, harness: ExplorerHarness) -> None:  # noqa: F811
    context, page = _open_page(browser, harness)
    try:
        _show_view(page, "launcher")
        page.click("#documents-btn")
        toast = page.locator(REFUSAL)
        toast.wait_for(timeout=30000)
        assert "Documents: " in toast.inner_text()
        assert "needs this machine to be signed in to a KISS tunnel server" in toast.inner_text()
        assert page.locator("iframe.office-frame").count() == 0
    finally:
        context.close()


@the_tile_opens_the_office
@pytest.mark.skipif(not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries")
def test_office_button_opens_the_office_in_a_sandboxed_frame(
    browser, harness: ExplorerHarness, office: str,  # noqa: F811
) -> None:
    context, page = _open_page(browser, harness)
    try:
        light = page.evaluate("document.body.classList.contains('light-theme')")
        _show_view(page, "launcher")
        page.click("#documents-btn")
        frame = page.locator("#content-tab-area .office-tab-view > iframe.office-frame")
        frame.wait_for(state="visible", timeout=30000)
        assert "Documents" in page.locator("#content-tab-list .active").inner_text()
        assert frame.get_attribute("title") == "KISS Documents"
        assert frame.get_attribute("sandbox") == SANDBOX
        assert frame.get_attribute("allow") == ALLOW
        assert frame.get_attribute("referrerpolicy") == "no-referrer"
        # The daemon's link, and the nonce of the AI bridge the page adds (test_office_ai.py).
        link = re.escape(office) + r"/#t=[\w-]+&k=[0-9a-f]{96}&theme="
        link += ("light" if light else "dark") + "&home=doc&new=doc&ai=[0-9a-f]{32}"
        assert re.fullmatch(link, frame.get_attribute("src") or "")
        # The frame fills the tab's view.
        view = page.locator("#content-tab-area .office-tab-view").bounding_box()
        assert frame.bounding_box() == view and view["width"] > 300 and view["height"] > 300
        # The office's own page redeemed the ticket: it names the daemon's user and the machine.
        inside = page.frame_locator("iframe.office-frame")
        inside.locator("body[data-status='online']").wait_for(timeout=30000)
        assert f"ada <{USER}> on alpha" in inside.locator("#status").inner_text()
        # What the office does for its user works inside the frame: after a click of the user
        # it writes to the clipboard (Copy as Markdown), and its Print is not ignored.  A
        # browser lets a page that its user clicked write; this one has to be told so.  The
        # frame is another matter: without its `allow` the page's policy refuses the write.
        context.grant_permissions(["clipboard-write"])
        said: list[str] = []
        page.on("console", lambda message: said.append(message.text))
        inside.get_by_role("button", name="Back", exact=True).click()
        inside.get_by_label("Search documents").click()
        framed = next(one for one in page.frames if one.url.startswith(office))
        assert framed.evaluate(COPY) == "written"
        framed.evaluate("window.print()")
        page.evaluate("() => new Promise(requestAnimationFrame)")
        assert [text for text in said if "print()" in text] == []
    finally:
        context.close()


def _office_app(page, name: str):
    """The frame of the office app *name* ("Documents") on *page*, once its tab is the one on
    show and the office inside it is that app, online."""
    frame = page.locator(f"#content-tab-area iframe.office-frame[title='KISS {name}']")
    frame.wait_for(state="visible", timeout=30000)
    assert name in page.locator("#content-tab-list .active").inner_text()
    inside = page.frame_locator(f"iframe.office-frame[title='KISS {name}']")
    inside.locator("body[data-status='online']").wait_for(timeout=30000)
    assert inside.locator(".brand-name").inner_text() == f"KISS {name}"
    return inside


def _apps_menu(inside):
    """Open the switcher of the office *inside* a frame and give its menu.  The frame of this
    page is less than 1240px wide, where the switcher is the one button "Apps".  Calendar,
    Chat and Meetings are on offer once the page around the frame has answered the office's
    hello."""
    apps = inside.get_by_role("navigation", name="Apps")
    apps.locator("[data-app=meetings]:not([hidden])").wait_for(state="attached", timeout=30000)
    apps.get_by_role("button", name="Apps", exact=True).click()
    return inside.get_by_role("menu", name="Apps", exact=True)


def _switch(inside, name: str) -> None:
    """Choose the app *name* in the switcher of the office *inside* a frame."""
    _apps_menu(inside).get_by_role("menuitem", name=name, exact=True).click()


@the_tile_opens_the_office
@pytest.mark.skipif(not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries")
def test_app_tiles_open_new_files_and_drive_lists_the_changed_one(
    browser, harness: ExplorerHarness, office: str,  # noqa: F811
) -> None:
    """Every press opens a new file in its editor, keeping previous editors open. None of them
    is in the Drive until its user changes it: the document that gets a line is the one file
    that the Drive lists, under the name that the line gave it. Drive only lists files."""
    context, page = _open_page(browser, harness)
    try:
        _show_view(page, "launcher")
        current = page.frame_locator("iframe.office-frame:visible")
        for app, kind in [("Documents", "document"), ("Presentations", "presentation"),
                          ("Spreadsheets", "spreadsheet"), ("Documents", "document")]:
            page.click(f"#{app.lower()}-btn")
            editor = page.locator(f"iframe.office-frame[title='KISS {app}']:visible")
            expect(editor).to_have_count(1, timeout=15000)
            title = "Name of the presentation" if app == "Presentations" else "Title"
            expect(current.get_by_role("textbox", name=title, exact=True)).to_have_value(
                f"Untitled {kind}", timeout=15000,
            )
            back = "Back" if app == "Documents" else "Back to Drive"
            expect(current.get_by_role("button", name=back, exact=True)).to_be_visible()
        assert page.locator("iframe.office-frame[title='KISS Documents']").count() == 2
        current.get_by_role("textbox", name="Document").click()
        page.keyboard.type("Minutes")
        expect(current.get_by_role("textbox", name="Title", exact=True)).to_have_value(
            "Minutes", timeout=15000,
        )
        page.click("#drive-btn")
        files = current.get_by_role("grid", name="Files")
        expect(files.locator(".name > .text")).to_have_text(["Minutes"], timeout=15000)
        page.click("#drive-btn")
        expect(files).to_be_visible()
        assert page.locator("iframe.office-frame").count() == 5
    finally:
        context.close()


@the_tile_opens_the_office
@pytest.mark.skipif(not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries")
def test_the_office_switcher_reuses_open_apps_without_creating_files(
    browser, harness: ExplorerHarness, office: str,  # noqa: F811
) -> None:
    context, page = _open_page(browser, harness)
    try:
        frames = page.locator("#content-tab-area iframe.office-frame")
        _show_view(page, "launcher")
        page.click("#documents-btn")
        documents = _office_app(page, "Documents")
        documents.get_by_role("button", name="Back", exact=True).click()
        page.click("#spreadsheets-btn")
        spreadsheets = _office_app(page, "Spreadsheets")
        assert "&home=sheet&new=sheet&ai=" in (frames.last.get_attribute("src") or "")
        spreadsheets.get_by_role("button", name="Back to Drive", exact=True).click()
        _switch(spreadsheets, "Documents")
        _office_app(page, "Documents")
        # The switcher in the office's header marks its app and asks the page for another:
        # the tab of an app that has one is shown, and the frame that asked stays what it is.
        marked = documents.get_by_role("navigation", name="Apps").locator("[aria-current=page]")
        assert marked.get_attribute("aria-label") == "Documents"
        _switch(documents, "Spreadsheets")
        _office_app(page, "Spreadsheets")
        assert documents.locator(".brand-name").inner_text() == "KISS Documents"
        assert frames.count() == 2
        # The switcher opens an app without a tab at its home, not a new file.
        _switch(spreadsheets, "Presentations")
        presentations = _office_app(page, "Presentations")
        expect(presentations.get_by_label("Search presentations")).to_be_visible()
        assert "&new=" not in (frames.last.get_attribute("src") or "")
        assert frames.count() == 3
        # The switcher lists the apps of KISS Office in its own order (the grid of the page
        # shows their tiles by name) and marks the one that the frame is.
        listed = _apps_menu(presentations)
        expect(listed.get_by_role("menuitem")).to_have_text([
            "Documents", "Presentations", "Spreadsheets", "Drive", "Calendar", "Chat", "Meetings",
        ])
        expect(listed.locator("[aria-current=page]")).to_have_text("Presentations")
        # The Drive is the whole office, in a tab of its own.
        listed.get_by_role("menuitem", name="Drive", exact=True).click()
        drive = page.frame_locator("iframe.office-frame[title='KISS Drive']")
        expect(drive.locator(".brand-name")).to_have_text("KISS Office", timeout=30000)
        assert "Drive" in page.locator("#content-tab-list .active").inner_text()
        marked = drive.get_by_role("navigation", name="Apps").locator("[aria-current=page]")
        expect(marked).to_have_attribute("aria-label", "Drive")
        assert "&new=" not in (frames.last.get_attribute("src") or "")
        assert frames.count() == 4
        # Calendar, Chat and Meetings are the page's own apps: their tiles are pressed.
        page.evaluate("""() => {
          window.pressed = [];
          for (const app of ['calendar', 'chat', 'meetings']) {
            const tile = document.getElementById(`${app}-btn`);
            tile.addEventListener('click', () => pressed.push(app));
          }
        }""")
        for count, name in enumerate(["Calendar", "Chat", "Meetings"], 1):
            page.locator("#content-tab-list .chat-tab", has_text="Presentations").first.click()
            _switch(presentations, name)
            page.wait_for_function("(count) => pressed.length === count", arg=count)
        assert page.evaluate("pressed") == ["calendar", "chat", "meetings"]
        assert frames.count() == 4
    finally:
        context.close()


def _row(name: str) -> str:
    """The Explorer's row of the file *name* of the workspace."""
    sep = os.sep.replace("\\", "\\\\")
    return f".explorer-row.is-file[data-explorer-path$='{sep}{name}']"


def _a_document(work_dir: Path, name: str) -> Path:
    """Put a real .docx, a list of two fruits, into the workspace *work_dir* as *name*; its path."""
    path = work_dir / name
    path.write_bytes((DOCX / "mammoth-simple-list.docx").read_bytes())
    return path


def _the_drive(page):
    """Open the Drive of the office in a tab of *page*; its frame, once the page has answered
    the frame's hello: the frame hears what it is handed."""
    _show_view(page, "launcher")
    page.click("#drive-btn")
    drive = page.frame_locator("iframe.office-frame[title='KISS Drive']")
    expect(drive.locator(".brand-name")).to_have_text("KISS Office", timeout=30000)
    apps = drive.get_by_role("navigation", name="Apps")
    apps.locator("[data-app=meetings]:not([hidden])").wait_for(state="attached", timeout=30000)
    return drive


def _carry_to_the_drive(page, name: str) -> None:
    """Drag the Explorer's row of the file *name* to the middle of the office's frame, the
    button held: ``page.mouse.up()`` drops it there."""
    _show_view(page, "explorer")
    row = page.locator(_row(name)).bounding_box()
    frame = page.locator("iframe.office-frame").bounding_box()
    assert row and frame
    x, y = row["x"] + row["width"] / 2, row["y"] + row["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 6, y + 6, steps=3)
    page.mouse.move(frame["x"] + frame["width"] / 2, frame["y"] + frame["height"] / 2, steps=12)


@the_tile_opens_the_office
@pytest.mark.skipif(not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries")
def test_a_file_of_the_explorer_opens_in_kiss_office(
    browser, harness: ExplorerHarness, office: str,  # noqa: F811
) -> None:
    """A click on a document in the Explorer opens it in KISS Documents, in a tab of its own:
    the page reads the file, opens the app and hands the file to its frame, which makes a
    document of it in the Drive and says so.  A text opens in the page's own editor at a click,
    as ever, and in KISS Documents from the menu of its row."""
    fruit = _a_document(harness.work_dir, "fruit.docx")
    minutes = harness.work_dir / "minutes.md"
    minutes.write_text("# Minutes\n\nBring the cake.\n")
    context, page = _open_page(browser, harness)
    try:
        frames = page.locator("#content-tab-area iframe.office-frame")
        tabs = page.locator("#content-tab-list .chat-tab")
        _show_view(page, "explorer")
        page.click(_row("fruit.docx"))
        documents = _office_app(page, "Documents")
        made = 'Made from "fruit.docx". The file itself is unchanged.'
        expect(documents.get_by_text(made)).to_be_visible(timeout=30000)
        body = documents.get_by_role("textbox", name="Document")
        expect(body).to_contain_text("Apple")
        expect(body).to_contain_text("Banana")
        expect(documents.get_by_role("textbox", name="Title", exact=True)).to_have_value("fruit")
        # The file went to the office: the page shows no tab of the file itself.
        assert frames.count() == 1 and tabs.filter(has_text="fruit.docx").count() == 0
        _show_view(page, "explorer")
        page.click(_row("minutes.md"))
        expect(page.locator("#content-tab-list .active")).to_contain_text("minutes.md")
        assert frames.count() == 1
        _show_view(page, "explorer")
        page.click(_row("minutes.md"), button="right")
        menu = page.locator("#sidebar-context-menu .tree-ctx-item")
        menu.filter(has_text="Open in KISS Office").click()
        expect(frames).to_have_count(2, timeout=30000)
        shown = page.frame_locator("iframe.office-frame:visible")
        text = shown.get_by_role("textbox", name="Document")
        expect(text).to_contain_text("Bring the cake.", timeout=30000)
    finally:
        context.close()
        fruit.unlink()
        minutes.unlink()


@the_tile_opens_the_office
@pytest.mark.skipif(not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries")
def test_a_file_in_a_format_of_old_opens_in_kiss_office_once_the_daemon_converted_it(
    browser, harness: ExplorerHarness, office: str, legacy: dict[str, bytes],  # noqa: F811
) -> None:
    """A .doc, an .xls and a .ppt open at a click as their formats of today do, each in its
    app: the page has the daemon make that format of the file (with LibreOffice) and hands what
    the daemon made to the frame, which says what it made a document of.  The text of the .doc
    is in the document."""
    files = {"old.doc": "Documents", "sums.xls": "Spreadsheets", "talk.ppt": "Presentations"}
    for name in files:
        (harness.work_dir / name).write_bytes(legacy[name.rpartition(".")[2]])
    context, page = _open_page(browser, harness)
    try:
        for name, app in files.items():
            _show_view(page, "explorer")
            page.click(_row(name))
            shown = _office_app(page, app)
            made = f'Made from "{name}x". The file itself is unchanged.'
            expect(shown.get_by_text(made)).to_be_visible(timeout=60000)
            if app == "Documents":
                body = shown.get_by_role("textbox", name="Document")
                expect(body).to_contain_text("TextSentinel4f2a")
    finally:
        context.close()
        for name in files:
            (harness.work_dir / name).unlink()


@the_tile_opens_the_office
@pytest.mark.skipif(not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries")
def test_a_file_dragged_from_the_explorer_onto_the_drive_is_stored_there(
    browser, harness: ExplorerHarness, office: str,  # noqa: F811
) -> None:
    """While a file of the page is dragged, the frame of the office gives the pointer to the
    page, so the drop on the Drive is the page's: it reads the file and hands it to the frame,
    which stores it in the folder shown.  After the drag the frame takes the pointer again.
    A link of the office to the stored file, clicked in the page, opens the Drive in a tab of
    its own, at that file."""
    fruit = _a_document(harness.work_dir, "fruit.docx")
    context, page = _open_page(browser, harness)
    try:
        drive = _the_drive(page)
        files = drive.get_by_role("grid", name="Files")
        expect(files.locator(".name > .text")).to_have_count(0)
        pointer = "getComputedStyle(document.querySelector('iframe.office-frame')).pointerEvents"
        assert page.evaluate(pointer) == "auto"
        _carry_to_the_drive(page, "fruit.docx")
        expect(page.locator(".office-tab-view.drop-target")).to_have_count(1)
        assert page.evaluate(pointer) == "none"
        page.mouse.up()
        expect(files.locator(".name > .text")).to_have_text(["fruit.docx"], timeout=30000)
        expect(page.locator(".office-tab-view.drop-target")).to_have_count(0)
        assert page.evaluate(pointer) == "auto"
        # The address a chat sends in place of a file too large for a message.
        item = files.locator(".row[data-id]").get_attribute("data-id")
        page.evaluate(
            """(href) => {
              const link = document.createElement('a');
              link.id = 'drive-link';
              link.href = href;
              document.getElementById('output').appendChild(link);
            }""",
            f"{office}/#open={item}",
        )
        page.locator("#drive-link").dispatch_event("click")
        frames = page.locator("#content-tab-area iframe.office-frame")
        expect(frames).to_have_count(2, timeout=30000)
        assert f"&open={item}&ai=" in (frames.last.get_attribute("src") or "")
        at_file = page.frame_locator("iframe.office-frame:visible")
        shown = at_file.get_by_role("dialog", name="Preview of fruit.docx")
        expect(shown.get_by_role("button", name="Download")).to_be_visible(timeout=30000)
    finally:
        context.close()
        fruit.unlink()


@the_tile_opens_the_office
@pytest.mark.skipif(not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries")
def test_a_file_of_the_drive_in_a_format_of_old_opens_once_the_page_had_it_converted(
    browser, harness: ExplorerHarness, office: str, legacy: dict[str, bytes],  # noqa: F811
) -> None:
    """A .doc that is stored in the Drive opens there at a double click: no editor of the office
    reads it, so the frame asks the page around it for the file in the format of today, the page
    has the daemon make that (with LibreOffice) and answers, and the office opens the document
    it makes of the answer, with the text of the .doc."""
    old = harness.work_dir / "old.doc"
    old.write_bytes(legacy["doc"])
    context, page = _open_page(browser, harness)
    try:
        stored = _the_drive(page).get_by_role("grid", name="Files").locator(".row[data-id]")
        _carry_to_the_drive(page, "old.doc")
        page.mouse.up()
        expect(stored.locator(".name > .text")).to_have_text(["old.doc"], timeout=30000)
        stored.dblclick()
        shown = page.frame_locator("iframe.office-frame:visible")
        made = 'Made from "old.doc". The file itself is unchanged.'
        expect(shown.get_by_text(made)).to_be_visible(timeout=60000)
        expect(shown.get_by_role("textbox", name="Document")).to_contain_text("TextSentinel4f2a")
    finally:
        context.close()
        old.unlink()


async def _carry(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Hand *writer* what *reader* gets until one of the two ends."""
    with contextlib.suppress(OSError):
        while data := await reader.read(1 << 16):
            writer.write(data)
            await writer.drain()
    writer.close()


async def _front(
    relay: int,
    daemon: int,
    handlers: set[asyncio.Task[None]],
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
) -> None:
    """Serve a browser's connection: ``/office`` from the port *relay*, the rest from *daemon*.

    What a reverse proxy does that gives a self-hosted office and the Sorcar page one origin.
    A request that is no WebSocket handshake goes on with ``Connection: close``: a connection
    then carries one request, and one of the two serves it.  The task serving it is in
    *handlers* while it runs, for `_shut` to end.
    """
    task = asyncio.current_task()
    assert task is not None
    handlers.add(task)
    task.add_done_callback(handlers.discard)
    try:
        with contextlib.suppress(asyncio.IncompleteReadError):  # a connection not used
            head = await reader.readuntil(b"\r\n\r\n")
            if b"\r\nupgrade: websocket" not in head.lower():
                head = re.sub(rb"(?i)\r\nconnection:[^\r]*", b"", head)
                head = head.replace(b"\r\n\r\n", b"\r\nConnection: close\r\n\r\n")
            port = relay if head.split(b" ")[1].startswith(b"/office") else daemon
            back_reader, back_writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                back_writer.write(head)
                await asyncio.gather(_carry(reader, back_writer), _carry(back_reader, writer))
            finally:  # a cancel at the gather skips the closes of _carry
                back_writer.transport.abort()  # a backend that reads nothing never drains
    finally:
        writer.close()


async def _shut(front: asyncio.Server, handlers: set[asyncio.Task[None]]) -> None:
    """Stop *front*: no new connection, the open ones dropped, and their *handlers* ended."""
    front.close()
    front.abort_clients()
    for task in handlers:
        task.cancel()
    if handlers:
        _, pending = await asyncio.wait(handlers, timeout=10)
        assert not pending, pending
    await asyncio.wait_for(front.wait_closed(), 10)


async def _shut_a_front_whose_backend_reads_nothing() -> bytes:
    """Shut a `_front` while a large request is stuck on its backend; return what it got."""
    loop = asyncio.get_running_loop()
    with socket.create_server(("127.0.0.1", 0)) as back:
        back.setblocking(False)
        port = back.getsockname()[1]
        handlers: set[asyncio.Task[None]] = set()
        serve = functools.partial(_front, port, port, handlers)
        front = await asyncio.start_server(serve, "127.0.0.1", 0)
        _, writer = await asyncio.open_connection("127.0.0.1", front.sockets[0].getsockname()[1])
        writer.write(b"POST / HTTP/1.1\r\nContent-Length: 67108864\r\n\r\n")
        held, _ = await asyncio.wait_for(loop.sock_accept(back), 10)
        with held:
            got = await asyncio.wait_for(loop.sock_recv(held, 1 << 10), 10)  # then reads no more
            # The client sends its body in pieces until one is not taken: the front is stuck
            # on the backend and reads no more.  (The bytes a client has not sent yet do not
            # tell: Windows takes a write of any size from the program at once.)
            stuck = False
            for _ in range(1 << 10):
                writer.write(bytes(1 << 16))
                try:
                    await asyncio.wait_for(writer.drain(), 1)
                except TimeoutError:
                    stuck = True
                    break
            assert stuck and handlers
            await _shut(front, handlers)
            assert not handlers
            writer.transport.abort()
            while data := await asyncio.wait_for(loop.sock_recv(held, 1 << 20), 10):
                got += data  # the front's end of the connection closed: what it sent, then EOF
        return got


def test_a_front_whose_backend_reads_nothing_is_shut_with_its_handlers() -> None:
    """A front that the client floods while the backend reads nothing is stuck writing to the
    backend; ``_shut`` still ends its handlers, and the backend sees its connection close.
    (On a thread of its own: Playwright's sync API keeps a loop running on this one.)"""
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        got = pool.submit(asyncio.run, _shut_a_front_whose_backend_reads_nothing()).result(60)
    assert got.startswith(b"POST / HTTP/1.1\r\nContent-Length: 67108864\r\nConnection: close")
    assert len(got) < (1 << 26)


@the_tile_opens_the_office
@pytest.mark.skipif(not BIN, reason="needs OFFICE_BIN_DIR: the kiss-relay and kiss-office binaries")
def test_an_office_of_the_pages_own_origin_is_not_framed(
    browser, harness: ExplorerHarness, office: str, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    relay = urlsplit(office).port
    assert relay is not None
    handlers: set[asyncio.Task[None]] = set()
    serve = functools.partial(_front, relay, harness.port, handlers)
    front = harness.run(asyncio.start_server(serve, "127.0.0.1", 0))
    try:
        origin = f"http://127.0.0.1:{front.sockets[0].getsockname()[1]}"
        monkeypatch.setenv("KISS_OFFICE_URL", origin + "/office")
        context = browser.new_context(viewport={"width": 1300, "height": 800})
        try:
            page = context.new_page()
            page.goto(origin + "/")
            page.wait_for_selector("#task-input", state="visible", timeout=30000)
            _show_view(page, "launcher")
            page.click("#documents-btn")
            page.locator(f"iframe.office-frame, {REFUSAL}").first.wait_for(timeout=30000)
            assert page.locator("iframe.office-frame").count() == 0
            assert "must be served from another origin" in page.locator(REFUSAL).inner_text()
        finally:
            context.close()
    finally:
        harness.run(_shut(front, handlers))


async def _heard(page: ClientConnection) -> str:
    """Return the error of the daemon's next answer to an ``officeOpen`` of *page*.

    Every answer, refusals included, names the app the page asked for and echoes the
    click's ``request`` token.
    """
    while True:
        event = json.loads(await asyncio.wait_for(page.recv(), 10))
        if event.get("type") == "officeLink":
            assert event["app"] == "sheet", event
            assert event.get("request") == "click-1", event
            return str(event.get("error"))


async def _crowd(ws_url: str, silent: socket.socket) -> list[str]:
    """Open the office of *silent* from nine pages; return what they hear, in order."""
    async with contextlib.AsyncExitStack() as stack:
        pages = [
            await stack.enter_async_context(connect(ws_url, ssl=no_verify_ssl())) for _ in range(9)
        ]
        heard = []
        for page in pages[:8]:  # two clicks each: one waits for the office, the other is told so
            await page.send(json.dumps({"type": "auth", "password": ""}))
            await page.send(OPEN)
            await page.send(OPEN)
            heard.append(await _heard(page))
        await pages[8].send(json.dumps({"type": "auth", "password": ""}))
        await pages[8].send(OPEN)  # a ninth page at the same time
        heard.append(await _heard(pages[8]))
        silent.close()  # the office hangs up: the eight that wait hear of it
        heard += [await _heard(page) for page in pages[:8]]
        await pages[0].send(OPEN)  # their places are free again
        heard.append(await _heard(pages[0]))
        return heard


def test_the_daemon_asks_the_office_for_one_page_at_a_time_and_eight_in_all(
    harness: ExplorerHarness, login: Path, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    _sign_in(login, monkeypatch, "http://127.0.0.1:1", "kr_none")
    with socket.create_server(("127.0.0.1", 0)) as silent:  # takes connections, never answers
        office = f"http://127.0.0.1:{silent.getsockname()[1]}/office"
        monkeypatch.setenv("KISS_OFFICE_URL", office)
        heard = harness.run(_crowd(harness.ws_url, silent))
    assert heard[:8] == ["KISS Office is already opening"] * 8
    assert heard[8] == "KISS Office is opening in too many windows; try again in a moment"
    assert [answer.partition(": ")[0] for answer in heard[9:]] == [
        f"KISS Office at {office} cannot be reached"
    ] * 9
